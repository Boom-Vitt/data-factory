use crate::config::truncate_chars;
use crate::types::{FinetuneParadigm, PostprocessConfig};
use serde_json::{Map, Value};

const TRAILING_SPECIAL_TOKENS: &[&str] = &[
    "<|endoftext|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<end_of_turn>",
    "</s>",
];

const VALID_CHAT_ROLES: &[&str] = &["system", "user", "assistant", "tool"];
const VALID_GRPO_VERIFIERS: &[&str] = &["math", "code", "json_schema", "regex", "exact"];

#[derive(Debug, Clone)]
pub struct ValidationOutcome {
    pub record: Option<Value>,
    pub repaired: bool,
    pub error: Option<String>,
}

impl ValidationOutcome {
    fn ok(record: Value, repaired: bool) -> Self {
        Self {
            record: Some(record),
            repaired,
            error: None,
        }
    }

    fn err(msg: impl Into<String>) -> Self {
        Self {
            record: None,
            repaired: false,
            error: Some(msg.into()),
        }
    }
}

fn is_broken_trailing_char(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\0' | '\u{200B}' | '\u{FEFF}')
}

/// Strip stray trailing LLM special tokens (`<|endoftext|>`, `<|im_end|>`, `<|eot_id|>`,
/// `<end_of_turn>`, `</s>`) and trailing broken whitespace.
pub fn strip_trailing_artifacts(s: &str) -> (String, bool) {
    let mut cur = s;
    loop {
        let trimmed = cur.trim_end_matches(is_broken_trailing_char);
        let mut stripped = trimmed;
        for token in TRAILING_SPECIAL_TOKENS {
            if let Some(rest) = stripped.strip_suffix(token) {
                stripped = rest;
                break;
            }
        }
        if stripped.len() == cur.len() {
            break;
        }
        cur = stripped;
    }
    let changed = cur.len() != s.len();
    (cur.to_string(), changed)
}

/// Count lines starting with triple backticks; if odd, close the unclosed code fence.
pub fn fix_unclosed_code_fences(s: &str) -> (String, bool) {
    let fence_lines = s
        .lines()
        .filter(|line| line.trim_start().starts_with("```"))
        .count();
    if !fence_lines.is_multiple_of(2) {
        let mut out = String::with_capacity(s.len() + 4);
        out.push_str(s);
        if !s.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("```");
        (out, true)
    } else {
        (s.to_string(), false)
    }
}

/// Apply trailing artifact stripping, code fence balancing, and UTF-8 safe `truncate_chars`
/// when `cfg.max_output_chars > 0`.
pub fn clean_text_field(s: &str, cfg: &PostprocessConfig) -> (String, bool) {
    let mut out = s.to_string();
    let mut changed = false;

    if cfg.strip_trailing_artifacts {
        let (cleaned, c) = strip_trailing_artifacts(&out);
        if c {
            out = cleaned;
            changed = true;
        }
    }

    if cfg.max_output_chars > 0 && out.chars().count() > cfg.max_output_chars {
        out = truncate_chars(&out, cfg.max_output_chars);
        changed = true;
        if cfg.strip_trailing_artifacts {
            let (cleaned, _) = strip_trailing_artifacts(&out);
            out = cleaned;
        }
    }

    if cfg.fix_code_fences {
        let (fixed, c) = fix_unclosed_code_fences(&out);
        if c {
            if cfg.max_output_chars > 0 && fixed.chars().count() > cfg.max_output_chars {
                if cfg.max_output_chars >= 4 {
                    let trimmed = truncate_chars(&out, cfg.max_output_chars - 4);
                    let (rebalanced, _) = fix_unclosed_code_fences(&trimmed);
                    out = truncate_chars(&rebalanced, cfg.max_output_chars);
                }
            } else {
                out = fixed;
            }
            changed = true;
        }
    }

    (out, changed)
}

fn clean_required_string(
    obj: &mut Map<String, Value>,
    key: &str,
    cfg: &PostprocessConfig,
    repaired: &mut bool,
) -> Result<String, String> {
    let raw = obj
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing or non-string field '{key}'"))?;
    let (cleaned, changed) = clean_text_field(raw, cfg);
    if cleaned.trim().is_empty() {
        return Err(format!("field '{key}' is empty"));
    }
    if changed {
        obj.insert(key.to_string(), Value::String(cleaned.clone()));
        *repaired = true;
    }
    Ok(cleaned)
}

fn clean_optional_string(
    obj: &mut Map<String, Value>,
    key: &str,
    cfg: &PostprocessConfig,
    repaired: &mut bool,
) -> Result<Option<String>, String> {
    match obj.get_mut(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) => {
            let (cleaned, changed) = clean_text_field(raw, cfg);
            if changed {
                *raw = cleaned.clone();
                *repaired = true;
            }
            Ok(Some(cleaned))
        }
        Some(_) => Err(format!("field '{key}' must be a string")),
    }
}

fn validate_media_path(path: &str, field: &str) -> Result<(), String> {
    if path.trim().is_empty() {
        return Err(format!("{field} is empty"));
    }
    if path.contains('\0') || path.chars().any(char::is_control) {
        return Err(format!(
            "{field} contains invalid null byte or control character"
        ));
    }
    Ok(())
}

fn validate_optional_duration(obj: &Map<String, Value>, key: &str) -> Result<(), String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Number(n)) => match n.as_f64() {
            Some(d) if d.is_finite() && d >= 0.0 => Ok(()),
            _ => Err(format!(
                "field '{key}' must be a finite non-negative number"
            )),
        },
        Some(Value::String(s)) if s.trim().eq_ignore_ascii_case("nan") => {
            Err(format!("field '{key}' must not be NaN"))
        }
        Some(_) => Err(format!(
            "field '{key}' must be a finite non-negative number"
        )),
    }
}

fn is_valid_tool_def(tool: &Value) -> bool {
    let Some(obj) = tool.as_object() else {
        return false;
    };
    match obj.get("type") {
        None => {}
        Some(Value::String(s)) if !s.trim().is_empty() => {}
        Some(_) => return false,
    }
    if let Some(func_val) = obj.get("function") {
        let Some(func) = func_val.as_object() else {
            return false;
        };
        if !matches!(
            func.get("parameters"),
            None | Some(Value::Null | Value::Object(_))
        ) {
            return false;
        }
        return func
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| !name.trim().is_empty());
    }
    if !matches!(
        obj.get("parameters"),
        None | Some(Value::Null | Value::Object(_))
    ) {
        return false;
    }
    obj.get("name")
        .and_then(Value::as_str)
        .is_some_and(|name| !name.trim().is_empty())
}

fn validate_multimodal_part(
    part: &mut Value,
    msg_idx: usize,
    part_idx: usize,
    cfg: &PostprocessConfig,
    repaired: &mut bool,
) -> Result<(), String> {
    let part_obj = part
        .as_object_mut()
        .ok_or_else(|| format!("messages[{msg_idx}].content[{part_idx}] must be an object"))?;
    if part_obj.is_empty() {
        return Err(format!(
            "messages[{msg_idx}].content[{part_idx}] must not be empty"
        ));
    }

    let part_type = match part_obj.get("type") {
        None => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => {
            return Err(format!(
                "messages[{msg_idx}].content[{part_idx}].type must be a non-empty string"
            ));
        }
    };

    match part_type.as_deref() {
        Some("text") | None => {
            clean_required_string(part_obj, "text", cfg, repaired)
                .map_err(|e| format!("messages[{msg_idx}].content[{part_idx}]: {e}"))?;
        }
        Some("image") => {
            if let Some(img_val) = part_obj.get("image") {
                match img_val {
                    Value::Null => {}
                    Value::String(s) => {
                        validate_media_path(
                            s,
                            &format!("messages[{msg_idx}].content[{part_idx}].image"),
                        )?;
                    }
                    _ => {
                        return Err(format!(
                            "messages[{msg_idx}].content[{part_idx}].image must be a non-empty string"
                        ));
                    }
                }
            }
        }
        Some("image_url") => {
            let url = match part_obj.get("image_url") {
                Some(Value::String(s)) => Some(s.as_str()),
                Some(Value::Object(url_obj)) => url_obj.get("url").and_then(Value::as_str),
                _ => None,
            };
            let Some(u) = url else {
                return Err(format!(
                    "messages[{msg_idx}].content[{part_idx}].image_url must be a non-empty string or object with non-empty 'url'"
                ));
            };
            validate_media_path(
                u,
                &format!("messages[{msg_idx}].content[{part_idx}].image_url"),
            )?;
        }
        Some(_) => {
            if part_obj.contains_key("text") {
                clean_required_string(part_obj, "text", cfg, repaired)
                    .map_err(|e| format!("messages[{msg_idx}].content[{part_idx}]: {e}"))?;
            }
        }
    }

    Ok(())
}

fn validate_messages_field(
    obj: &mut Map<String, Value>,
    cfg: &PostprocessConfig,
    min_len: usize,
    require_end_assistant: bool,
    allow_multimodal_content: bool,
    allow_tool_call_empty_content: bool,
    repaired: &mut bool,
) -> Result<(), String> {
    let messages = obj
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "missing or non-array field 'messages'".to_string())?;

    if messages.is_empty() {
        return Err("'messages' must not be empty".to_string());
    }

    // Normalize roles first when repair_invalid is enabled so role checks work reliably.
    for (idx, msg) in messages.iter_mut().enumerate() {
        let msg_obj = msg
            .as_object_mut()
            .ok_or_else(|| format!("messages[{idx}] must be an object"))?;
        let raw_role = msg_obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("messages[{idx}].role must be a string"))?;
        if cfg.repair_invalid {
            let norm = raw_role.trim().to_ascii_lowercase();
            if norm != raw_role {
                msg_obj.insert("role".to_string(), Value::String(norm));
                *repaired = true;
            }
        }
    }

    if messages
        .iter()
        .all(|m| m.get("role").and_then(Value::as_str) == Some("system"))
    {
        return Err("'messages' must not contain only 'system' turns".to_string());
    }
    for (idx, msg) in messages.iter().enumerate().skip(1) {
        if msg.get("role").and_then(Value::as_str) == Some("system") {
            return Err(format!(
                "messages[{idx}] has role 'system', which is only allowed at index 0"
            ));
        }
    }

    if require_end_assistant
        && !messages
            .iter()
            .any(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
    {
        return Err("'messages' must contain at least one 'assistant' turn".to_string());
    }

    if require_end_assistant && cfg.repair_invalid {
        while messages
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("user")
        {
            messages.pop();
            *repaired = true;
        }
    }

    if messages.len() < min_len {
        return Err(format!(
            "'messages' must contain at least {min_len} turn(s), got {}",
            messages.len()
        ));
    }

    if require_end_assistant {
        let last_role = messages
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str);
        if last_role != Some("assistant") {
            return Err(format!(
                "'messages' must end with an 'assistant' turn, got {last_role:?}"
            ));
        }
    }

    for (idx, msg) in messages.iter_mut().enumerate() {
        let msg_obj = msg
            .as_object_mut()
            .ok_or_else(|| format!("messages[{idx}] must be an object"))?;
        let role = msg_obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("messages[{idx}].role must be a string"))?
            .to_string();
        if !VALID_CHAT_ROLES.contains(&role.as_str()) {
            return Err(format!("messages[{idx}] has invalid role '{role}'"));
        }

        let has_tool_calls = match msg_obj.get("tool_calls") {
            None | Some(Value::Null) => false,
            Some(Value::Array(arr)) => {
                if let Some((tc_idx, _)) = arr.iter().enumerate().find(|(_, tc)| !tc.is_object()) {
                    return Err(format!(
                        "messages[{idx}].tool_calls[{tc_idx}] must be an object"
                    ));
                }
                allow_tool_call_empty_content && role == "assistant" && !arr.is_empty()
            }
            Some(_) => {
                return Err(format!(
                    "messages[{idx}].tool_calls must be an array of objects"
                ));
            }
        };

        match msg_obj.get_mut("content") {
            Some(Value::String(raw_content)) => {
                let (cleaned, changed) = clean_text_field(raw_content, cfg);
                if cleaned.trim().is_empty() && !has_tool_calls {
                    return Err(format!("messages[{idx}].content is empty"));
                }
                if changed {
                    *raw_content = cleaned;
                    *repaired = true;
                }
            }
            Some(Value::Array(parts)) if allow_multimodal_content => {
                if parts.is_empty() {
                    return Err(format!("messages[{idx}].content array is empty"));
                }
                for (part_idx, part) in parts.iter_mut().enumerate() {
                    validate_multimodal_part(part, idx, part_idx, cfg, repaired)?;
                }
            }
            None | Some(Value::Null) if has_tool_calls => {}
            _ => {
                if allow_multimodal_content {
                    return Err(format!(
                        "messages[{idx}].content must be a non-empty string or multimodal content array"
                    ));
                }
                return Err(format!(
                    "messages[{idx}].content must be a non-empty string"
                ));
            }
        }
    }

    Ok(())
}

/// Validate and optionally repair a single JSONL record according to `cfg.paradigm`.
pub fn validate_and_repair_record(val: Value, cfg: &PostprocessConfig) -> ValidationOutcome {
    let mut obj = match val {
        Value::Object(map) => map,
        _ => return ValidationOutcome::err("record must be a JSON object"),
    };
    let mut repaired = false;

    let result: Result<(), String> = match cfg.paradigm {
        FinetuneParadigm::SftChatml => {
            validate_messages_field(&mut obj, cfg, 2, true, false, false, &mut repaired)
        }

        FinetuneParadigm::SftSharegpt => (|| {
            let convs = obj
                .get_mut("conversations")
                .and_then(Value::as_array_mut)
                .ok_or_else(|| "missing or non-array field 'conversations'".to_string())?;
            if convs.len() < 2 {
                return Err(format!(
                    "'conversations' must contain at least 2 turns, got {}",
                    convs.len()
                ));
            }
            for (idx, turn) in convs.iter_mut().enumerate() {
                let turn_obj = turn
                    .as_object_mut()
                    .ok_or_else(|| format!("conversations[{idx}] must be an object"))?;
                let from_raw = turn_obj
                    .get("from")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("conversations[{idx}].from must be a string"))?
                    .to_string();
                let from_trimmed = from_raw.trim();
                if from_trimmed.is_empty() {
                    return Err(format!("conversations[{idx}].from is empty"));
                }
                if cfg.repair_invalid && from_trimmed.len() != from_raw.len() {
                    turn_obj.insert("from".to_string(), Value::String(from_trimmed.to_string()));
                    repaired = true;
                }
                let val_raw = turn_obj
                    .get("value")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("conversations[{idx}].value must be a string"))?;
                let (cleaned, changed) = clean_text_field(val_raw, cfg);
                if cleaned.trim().is_empty() {
                    return Err(format!("conversations[{idx}].value is empty"));
                }
                if changed {
                    turn_obj.insert("value".to_string(), Value::String(cleaned));
                    repaired = true;
                }
            }
            Ok(())
        })(),

        FinetuneParadigm::SftAlpaca => (|| {
            clean_required_string(&mut obj, "instruction", cfg, &mut repaired)?;
            clean_required_string(&mut obj, "output", cfg, &mut repaired)?;
            clean_optional_string(&mut obj, "input", cfg, &mut repaired)?;
            Ok(())
        })(),

        FinetuneParadigm::SftCompletions => (|| {
            clean_required_string(&mut obj, "prompt", cfg, &mut repaired)?;
            clean_required_string(&mut obj, "completion", cfg, &mut repaired)?;
            Ok(())
        })(),

        FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => (|| {
            clean_required_string(&mut obj, "prompt", cfg, &mut repaired)?;
            let chosen = clean_required_string(&mut obj, "chosen", cfg, &mut repaired)?;
            let rejected = clean_required_string(&mut obj, "rejected", cfg, &mut repaired)?;
            if chosen.trim() == rejected.trim() {
                return Err(
                    "preference invariant violated: 'chosen' and 'rejected' must differ"
                        .to_string(),
                );
            }
            Ok(())
        })(),

        FinetuneParadigm::Kto => (|| {
            clean_required_string(&mut obj, "prompt", cfg, &mut repaired)?;
            clean_required_string(&mut obj, "completion", cfg, &mut repaired)?;
            if !matches!(obj.get("label"), Some(Value::Bool(_))) {
                return Err("missing or non-boolean field 'label'".to_string());
            }
            Ok(())
        })(),

        FinetuneParadigm::Grpo => (|| {
            clean_required_string(&mut obj, "prompt", cfg, &mut repaired)?;
            clean_required_string(&mut obj, "ground_truth", cfg, &mut repaired)?;
            let repaired_verifier: Option<String> = match obj.get("verifier") {
                None | Some(Value::Null) => {
                    if cfg.repair_invalid {
                        Some("exact".to_string())
                    } else {
                        return Err("missing field 'verifier'".to_string());
                    }
                }
                Some(Value::String(raw)) => {
                    if cfg.repair_invalid {
                        let norm = raw.trim().to_ascii_lowercase();
                        if norm.is_empty() {
                            Some("exact".to_string())
                        } else if !VALID_GRPO_VERIFIERS.contains(&norm.as_str()) {
                            return Err(format!(
                                "invalid GRPO verifier '{norm}'; expected one of {}",
                                VALID_GRPO_VERIFIERS.join(", ")
                            ));
                        } else if norm != *raw {
                            Some(norm)
                        } else {
                            None
                        }
                    } else if !VALID_GRPO_VERIFIERS.contains(&raw.as_str()) {
                        return Err(format!(
                            "invalid GRPO verifier '{raw}'; expected one of {}",
                            VALID_GRPO_VERIFIERS.join(", ")
                        ));
                    } else {
                        None
                    }
                }
                Some(_) => {
                    return Err("field 'verifier' must be a string".to_string());
                }
            };
            if let Some(v) = repaired_verifier {
                obj.insert("verifier".to_string(), Value::String(v));
                repaired = true;
            }
            Ok(())
        })(),

        FinetuneParadigm::Cpt => {
            clean_required_string(&mut obj, "text", cfg, &mut repaired).map(|_| ())
        }

        FinetuneParadigm::ToolCalling => (|| {
            validate_messages_field(&mut obj, cfg, 1, false, false, true, &mut repaired)?;
            let tools = obj
                .get("tools")
                .and_then(Value::as_array)
                .ok_or_else(|| "missing or non-array field 'tools'".to_string())?;
            if tools.is_empty() {
                return Err("'tools' array must not be empty".to_string());
            }
            for (idx, tool) in tools.iter().enumerate() {
                if !tool.is_object() {
                    return Err(format!("tools[{idx}] must be a JSON object"));
                }
                if !is_valid_tool_def(tool) {
                    return Err(format!(
                        "tools[{idx}] is not a valid tool definition object (invalid 'type'/'parameters' or missing non-empty 'name' or 'function.name')"
                    ));
                }
            }
            Ok(())
        })(),

        FinetuneParadigm::Router => (|| {
            clean_required_string(&mut obj, "text", cfg, &mut repaired)?;
            let label_raw = obj
                .get("label")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing or non-string field 'label'".to_string())?
                .to_string();
            let label_trimmed = label_raw.trim();
            if label_trimmed.is_empty() {
                return Err("field 'label' is empty".to_string());
            }
            if cfg.repair_invalid && label_trimmed.len() != label_raw.len() {
                obj.insert("label".to_string(), Value::String(label_trimmed.to_string()));
                repaired = true;
            }
            Ok(())
        })(),

        FinetuneParadigm::Embeddings => (|| {
            let query = clean_required_string(&mut obj, "query", cfg, &mut repaired)?;
            let positive = clean_required_string(&mut obj, "positive", cfg, &mut repaired)?;
            if let Some(negative) = clean_optional_string(&mut obj, "negative", cfg, &mut repaired)?
            {
                let neg = negative.trim();
                if neg.is_empty() {
                    return Err("field 'negative' is empty".to_string());
                }
                if neg == positive.trim() {
                    return Err("embeddings 'negative' must differ from 'positive'".to_string());
                }
                if neg == query.trim() {
                    return Err("embeddings 'negative' must differ from 'query'".to_string());
                }
            }
            Ok(())
        })(),

        FinetuneParadigm::VisionOcr => (|| {
            let images = obj
                .get("images")
                .and_then(Value::as_array)
                .ok_or_else(|| "missing or non-array field 'images'".to_string())?;
            if images.is_empty() {
                return Err("'images' array must not be empty".to_string());
            }
            for (idx, img) in images.iter().enumerate() {
                let s = img
                    .as_str()
                    .ok_or_else(|| format!("images[{idx}] must be a string"))?;
                validate_media_path(s, &format!("images[{idx}]"))?;
            }
            validate_messages_field(&mut obj, cfg, 2, true, true, false, &mut repaired)
        })(),

        FinetuneParadigm::SpeechAsr => (|| {
            let audio = obj
                .get("audio")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing or non-string field 'audio'".to_string())?;
            validate_media_path(audio, "field 'audio'")?;
            clean_required_string(&mut obj, "text", cfg, &mut repaired)?;
            validate_optional_duration(&obj, "duration")?;
            validate_optional_duration(&obj, "duration_sec")?;
            Ok(())
        })(),
    };

    match result {
        Ok(()) => ValidationOutcome::ok(Value::Object(obj), repaired),
        Err(err) => ValidationOutcome::err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg_for(paradigm: FinetuneParadigm) -> PostprocessConfig {
        PostprocessConfig {
            paradigm,
            ..PostprocessConfig::default()
        }
    }

    #[test]
    fn test_strip_trailing_artifacts_special_tokens_and_whitespace() {
        let (out, changed) = strip_trailing_artifacts("Hello world<|im_end|>   \n\t");
        assert_eq!(out, "Hello world");
        assert!(changed);

        let (out2, changed2) =
            strip_trailing_artifacts("Done</s> <|endoftext|><|eot_id|><end_of_turn>\u{200B} ");
        assert_eq!(out2, "Done");
        assert!(changed2);

        let (out3, changed3) = strip_trailing_artifacts("Clean response");
        assert_eq!(out3, "Clean response");
        assert!(!changed3);
    }

    #[test]
    fn test_fix_unclosed_code_fences() {
        let (out, changed) = fix_unclosed_code_fences("Here is code:\n```rust\nfn main() {}");
        assert!(changed);
        assert_eq!(out, "Here is code:\n```rust\nfn main() {}\n```");

        let (balanced, changed2) = fix_unclosed_code_fences("```python\nprint(1)\n```");
        assert!(!changed2);
        assert_eq!(balanced, "```python\nprint(1)\n```");
    }

    #[test]
    fn test_clean_text_field_thai_utf8_truncation() {
        let cfg = PostprocessConfig {
            max_output_chars: 6,
            ..cfg_for(FinetuneParadigm::Cpt)
        };
        let (out, changed) = clean_text_field("สวัสดีครับโรงงานปัญญา<|im_end|>", &cfg);
        assert!(changed);
        assert_eq!(out, "สวัสดี");
        assert_eq!(out.chars().count(), 6);
    }

    #[test]
    fn test_sft_chatml_valid_repair_and_invalid() {
        let cfg = cfg_for(FinetuneParadigm::SftChatml);

        // Valid record with trailing unanswered user turn + artifact gets repaired
        let rec = json!({
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Explain Rust."},
                {"role": "assistant", "content": "```rust\nlet x = 1;<|im_end|>"},
                {"role": "user", "content": "Follow-up without answer"}
            ]
        });
        let outcome = validate_and_repair_record(rec, &cfg);
        assert!(outcome.error.is_none());
        assert!(outcome.repaired);
        let cleaned = outcome.record.unwrap();
        let msgs = cleaned["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["content"], "```rust\nlet x = 1;\n```");

        // Strict mode without repair rejects trailing user turn
        let strict_cfg = PostprocessConfig {
            repair_invalid: false,
            ..cfg_for(FinetuneParadigm::SftChatml)
        };
        let trailing_user = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Unanswered"}
            ]
        });
        assert!(validate_and_repair_record(trailing_user, &strict_cfg)
            .record
            .is_none());

        // Invalid role rejected
        let bad_role = json!({
            "messages": [
                {"role": "human", "content": "Hi"},
                {"role": "assistant", "content": "Hello"}
            ]
        });
        assert!(validate_and_repair_record(bad_role, &cfg).record.is_none());

        // Empty messages array rejected
        let empty_msgs = json!({"messages": []});
        let empty_out = validate_and_repair_record(empty_msgs, &cfg);
        assert!(empty_out.record.is_none());
        assert!(empty_out.error.unwrap().contains("must not be empty"));

        // All-system messages rejected (single or multiple)
        for all_sys in [
            json!({"messages": [{"role": "system", "content": "You are helpful."}]}),
            json!({
                "messages": [
                    {"role": "system", "content": "System 1"},
                    {"role": "system", "content": "System 2"}
                ]
            }),
        ] {
            let out = validate_and_repair_record(all_sys, &cfg);
            assert!(out.record.is_none());
            assert!(out.error.unwrap().contains("system"));
        }

        // System message at index > 0 rejected
        for misplaced_sys in [
            json!({
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "system", "content": "Injected system"},
                    {"role": "assistant", "content": "Hello"}
                ]
            }),
            json!({
                "messages": [
                    {"role": "system", "content": "System 0"},
                    {"role": "system", "content": "System 1"},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"}
                ]
            }),
            json!({
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                    {"role": "system", "content": "Trailing system"}
                ]
            }),
        ] {
            let out = validate_and_repair_record(misplaced_sys.clone(), &cfg);
            assert!(out.record.is_none());
            assert!(out.error.unwrap().contains("only allowed at index 0"));
            assert!(validate_and_repair_record(misplaced_sys, &strict_cfg)
                .record
                .is_none());
        }
    }

    #[test]
    fn test_sft_sharegpt() {
        let cfg = cfg_for(FinetuneParadigm::SftSharegpt);
        let ok = json!({
            "conversations": [
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello!<|im_end|>"}
            ]
        });
        let out = validate_and_repair_record(ok, &cfg);
        assert!(out.error.is_none());
        assert!(out.repaired);
        assert_eq!(out.record.unwrap()["conversations"][1]["value"], "Hello!");

        let bad = json!({"conversations": [{"from": "human", "value": "Only one"}]});
        assert!(validate_and_repair_record(bad, &cfg).record.is_none());
    }

    #[test]
    fn test_sft_alpaca() {
        let cfg = cfg_for(FinetuneParadigm::SftAlpaca);
        let ok = json!({
            "instruction": "Translate to Thai",
            "input": "",
            "output": "สวัสดี"
        });
        let out = validate_and_repair_record(ok, &cfg);
        assert!(out.error.is_none());
        assert!(!out.repaired);

        let bad = json!({"instruction": "Do X", "output": "   "});
        assert!(validate_and_repair_record(bad, &cfg).record.is_none());
    }

    #[test]
    fn test_sft_completions() {
        let cfg = cfg_for(FinetuneParadigm::SftCompletions);
        let ok = json!({"prompt": "2 + 2 =", "completion": " 4"});
        assert!(validate_and_repair_record(ok, &cfg).record.is_some());

        let bad = json!({"prompt": "", "completion": "4"});
        assert!(validate_and_repair_record(bad, &cfg).record.is_none());
    }

    #[test]
    fn test_dpo_orpo_simpo_and_identical_chosen_rejected_rejection() {
        for paradigm in [
            FinetuneParadigm::Dpo,
            FinetuneParadigm::Orpo,
            FinetuneParadigm::Simpo,
        ] {
            let cfg = cfg_for(paradigm);
            let ok = json!({
                "prompt": "Write a greeting",
                "chosen": "Hello! How can I help?",
                "rejected": "yo"
            });
            assert!(
                validate_and_repair_record(ok, &cfg).record.is_some(),
                "expected valid record for {paradigm:?}"
            );

            // Identical after trimming / artifact stripping MUST be rejected
            let identical = json!({
                "prompt": "Write a greeting",
                "chosen": "Same answer<|im_end|>",
                "rejected": "  Same answer  "
            });
            let out = validate_and_repair_record(identical, &cfg);
            assert!(out.record.is_none());
            assert!(out.error.unwrap().contains("differ"));
        }
    }

    #[test]
    fn test_kto() {
        let cfg = cfg_for(FinetuneParadigm::Kto);
        let ok = json!({
            "prompt": "Summarize this",
            "completion": "Short summary.",
            "label": true
        });
        assert!(validate_and_repair_record(ok, &cfg).record.is_some());

        let bad_label = json!({
            "prompt": "Summarize this",
            "completion": "Short summary.",
            "label": "true"
        });
        assert!(validate_and_repair_record(bad_label, &cfg).record.is_none());
    }

    #[test]
    fn test_grpo() {
        let cfg = cfg_for(FinetuneParadigm::Grpo);
        for verifier in ["math", "code", "json_schema", "regex", "exact"] {
            let ok = json!({
                "prompt": "Solve 3*7",
                "ground_truth": "21",
                "verifier": verifier
            });
            assert!(validate_and_repair_record(ok, &cfg).record.is_some());
        }

        // Unknown verifier must be rejected even when repair_invalid is enabled
        let bad_verifier = json!({
            "prompt": "Solve 3*7",
            "ground_truth": "21",
            "verifier": "llm_judge"
        });
        let bad_out = validate_and_repair_record(bad_verifier, &cfg);
        assert!(bad_out.record.is_none());
        assert!(bad_out.error.unwrap().contains("invalid GRPO verifier"));

        // Non-string verifier must be rejected
        let non_str_verifier = json!({
            "prompt": "Solve 3*7",
            "ground_truth": "21",
            "verifier": 42
        });
        assert!(validate_and_repair_record(non_str_verifier, &cfg)
            .record
            .is_none());

        // Missing or blank verifier is repaired to "exact" when repair_invalid is true
        for missing_or_blank in [
            json!({"prompt": "Solve 3*7", "ground_truth": "21"}),
            json!({"prompt": "Solve 3*7", "ground_truth": "21", "verifier": null}),
            json!({"prompt": "Solve 3*7", "ground_truth": "21", "verifier": "   "}),
        ] {
            let out = validate_and_repair_record(missing_or_blank, &cfg);
            assert!(out.error.is_none());
            assert!(out.repaired);
            assert_eq!(out.record.unwrap()["verifier"], "exact");
        }

        // Strict mode rejects missing or blank verifier
        let strict_cfg = PostprocessConfig {
            repair_invalid: false,
            ..cfg_for(FinetuneParadigm::Grpo)
        };
        for missing_or_blank in [
            json!({"prompt": "Solve 3*7", "ground_truth": "21"}),
            json!({"prompt": "Solve 3*7", "ground_truth": "21", "verifier": ""}),
        ] {
            assert!(validate_and_repair_record(missing_or_blank, &strict_cfg)
                .record
                .is_none());
        }
    }

    #[test]
    fn test_cpt() {
        let cfg = cfg_for(FinetuneParadigm::Cpt);
        let ok = json!({"text": "บทความภาษาไทยสำหรับการเทรนต่อ<|endoftext|>"});
        let out = validate_and_repair_record(ok, &cfg);
        assert!(out.repaired);
        assert_eq!(out.record.unwrap()["text"], "บทความภาษาไทยสำหรับการเทรนต่อ");

        let bad = json!({"text": "   "});
        assert!(validate_and_repair_record(bad, &cfg).record.is_none());
    }

    #[test]
    fn test_tool_calling() {
        let cfg = cfg_for(FinetuneParadigm::ToolCalling);
        let ok = json!({
            "messages": [
                {"role": "user", "content": "What is the weather in Bangkok?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": "get_weather", "arguments": "{\"city\":\"Bangkok\"}"}]
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object"}
                    }
                }
            ]
        });
        assert!(validate_and_repair_record(ok, &cfg).record.is_some());

        // Missing name in tool object rejected
        let bad_tools = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"description": "missing name"}]
        });
        assert!(validate_and_repair_record(bad_tools, &cfg).record.is_none());

        // Non-object entries in tools array rejected
        for invalid_entry in [json!("get_weather"), json!(123), json!(null), json!([])] {
            let rec = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [invalid_entry]
            });
            let out = validate_and_repair_record(rec, &cfg);
            assert!(out.record.is_none());
            assert!(out.error.unwrap().contains("must be a JSON object"));
        }

        // Malformed function field in tool object rejected
        let bad_func = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": "not_an_object"}]
        });
        assert!(validate_and_repair_record(bad_func, &cfg).record.is_none());
    }

    #[test]
    fn test_router() {
        let cfg = cfg_for(FinetuneParadigm::Router);
        let ok = json!({"text": "Reset my password", "label": "support"});
        assert!(validate_and_repair_record(ok, &cfg).record.is_some());

        let bad = json!({"text": "Reset my password", "label": ""});
        assert!(validate_and_repair_record(bad, &cfg).record.is_none());
    }

    #[test]
    fn test_embeddings() {
        let cfg = cfg_for(FinetuneParadigm::Embeddings);
        let ok_pair = json!({"query": "rust ownership", "positive": "Rust memory safety guide"});
        assert!(validate_and_repair_record(ok_pair, &cfg).record.is_some());

        let ok_null_neg = json!({
            "query": "rust ownership",
            "positive": "Rust memory safety guide",
            "negative": null
        });
        assert!(validate_and_repair_record(ok_null_neg, &cfg)
            .record
            .is_some());

        let ok_triplet = json!({
            "query": "rust ownership",
            "positive": "Rust memory safety guide",
            "negative": "Thai curry recipe"
        });
        assert!(validate_and_repair_record(ok_triplet, &cfg)
            .record
            .is_some());

        // Empty or whitespace-only negative rejected
        for empty_neg in ["", "   ", "<|im_end|>"] {
            let rec = json!({
                "query": "rust ownership",
                "positive": "Rust memory safety guide",
                "negative": empty_neg
            });
            let out = validate_and_repair_record(rec, &cfg);
            assert!(out.record.is_none());
            assert!(out.error.unwrap().contains("empty"));
        }

        // Negative equal to positive (after trim/cleaning) rejected
        let bad_neg_pos = json!({
            "query": "rust ownership",
            "positive": "Rust memory safety guide",
            "negative": "  Rust memory safety guide<|im_end|>  "
        });
        let out_pos = validate_and_repair_record(bad_neg_pos, &cfg);
        assert!(out_pos.record.is_none());
        assert!(out_pos.error.unwrap().contains("positive"));

        // Negative equal to query (after trim/cleaning) rejected
        let bad_neg_query = json!({
            "query": "rust ownership",
            "positive": "Rust memory safety guide",
            "negative": "  rust ownership<|endoftext|> "
        });
        let out_query = validate_and_repair_record(bad_neg_query, &cfg);
        assert!(out_query.record.is_none());
        assert!(out_query.error.unwrap().contains("query"));
    }

    #[test]
    fn test_vision_ocr() {
        let cfg = cfg_for(FinetuneParadigm::VisionOcr);

        // String content format
        let ok = json!({
            "images": ["ocr/page_001.png"],
            "messages": [
                {"role": "user", "content": "Transcribe this receipt."},
                {"role": "assistant", "content": "ยอดรวม 120 บาท"}
            ]
        });
        assert!(validate_and_repair_record(ok, &cfg).record.is_some());

        // Multimodal content array blocks (image placeholder + image_url + text repair)
        let ok_multimodal = json!({
            "images": ["ocr/page_001.png"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image_url", "image_url": {"url": "file:///ocr/page_001.png"}},
                        {"type": "text", "text": "Transcribe this receipt.<|im_end|>"}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "ยอดรวม 120 บาท<|eot_id|>"}
                    ]
                }
            ]
        });
        let mm_out = validate_and_repair_record(ok_multimodal, &cfg);
        assert!(mm_out.error.is_none());
        assert!(mm_out.repaired);
        let mm_rec = mm_out.record.unwrap();
        assert_eq!(
            mm_rec["messages"][0]["content"][2]["text"],
            "Transcribe this receipt."
        );
        assert_eq!(
            mm_rec["messages"][1]["content"][0]["text"],
            "ยอดรวม 120 บาท"
        );

        // Empty or invalid images array rejected
        for bad_imgs in [
            json!({
                "images": [],
                "messages": [
                    {"role": "user", "content": "Transcribe"},
                    {"role": "assistant", "content": "Text"}
                ]
            }),
            json!({
                "images": ["   "],
                "messages": [
                    {"role": "user", "content": "Transcribe"},
                    {"role": "assistant", "content": "Text"}
                ]
            }),
            json!({
                "messages": [
                    {"role": "user", "content": "Transcribe"},
                    {"role": "assistant", "content": "Text"}
                ]
            }),
        ] {
            assert!(validate_and_repair_record(bad_imgs, &cfg).record.is_none());
        }

        // Invalid multimodal content blocks rejected
        for bad_content in [
            json!([]),
            json!(["raw string"]),
            json!([{}]),
            json!([{"type": "text", "text": "   "}]),
            json!([{"type": "image_url", "image_url": {"url": ""}}]),
            json!([{"type": "image", "image": "ocr/bad\0.png"}]),
            json!([{"type": "image_url", "image_url": {"url": "file:///ocr/bad\n.png"}}]),
        ] {
            let rec = json!({
                "images": ["ocr/page_001.png"],
                "messages": [
                    {"role": "user", "content": bad_content},
                    {"role": "assistant", "content": "Text"}
                ]
            });
            assert!(validate_and_repair_record(rec, &cfg).record.is_none());
        }

        // Image paths containing null bytes or control characters rejected
        for bad_path in [
            "ocr/page\0_001.png",
            "ocr/page\n001.png",
            "ocr/page\r001.png",
            "ocr/page\x1b[31m.png",
            "ocr/page\x07.png",
        ] {
            let rec = json!({
                "images": [bad_path],
                "messages": [
                    {"role": "user", "content": "Transcribe"},
                    {"role": "assistant", "content": "Text"}
                ]
            });
            let out = validate_and_repair_record(rec, &cfg);
            assert!(out.record.is_none());
            assert!(out.error.unwrap().contains("control character"));
        }

        // Must contain at least one assistant turn
        for no_assistant in [
            json!({
                "images": ["ocr/page_001.png"],
                "messages": [
                    {"role": "user", "content": "Transcribe"}
                ]
            }),
            json!({
                "images": ["ocr/page_001.png"],
                "messages": [
                    {"role": "user", "content": "Transcribe"},
                    {"role": "user", "content": "Please hurry"}
                ]
            }),
            json!({
                "images": ["ocr/page_001.png"],
                "messages": [
                    {"role": "system", "content": "You are an OCR assistant."},
                    {"role": "user", "content": "Transcribe"}
                ]
            }),
        ] {
            let out = validate_and_repair_record(no_assistant, &cfg);
            assert!(out.record.is_none());
            assert!(out.error.unwrap().contains("at least one 'assistant' turn"));
        }
    }

    #[test]
    fn test_speech_asr() {
        let cfg = cfg_for(FinetuneParadigm::SpeechAsr);
        let ok = json!({
            "audio": "asr/clip_001.wav",
            "text": "สวัสดีครับ ยินดีต้อนรับ<|im_end|>"
        });
        let out = validate_and_repair_record(ok, &cfg);
        assert!(out.repaired);
        assert_eq!(out.record.unwrap()["text"], "สวัสดีครับ ยินดีต้อนรับ");

        // Valid non-negative or null durations accepted
        for valid_dur in [
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": 4.2}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": 0.0}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": null}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration_sec": 2.5}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration_sec": 0}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration_sec": null}),
        ] {
            assert!(validate_and_repair_record(valid_dur, &cfg)
                .record
                .is_some());
        }

        // Negative, NaN, or non-numeric duration / duration_sec rejected
        for bad_dur in [
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": -0.1}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": -5}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": "NaN"}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": "Infinity"}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": true}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration_sec": -1.5}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration_sec": -1}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration_sec": "nan"}),
            json!({"audio": "asr/clip_001.wav", "text": "hello", "duration_sec": "abc"}),
        ] {
            assert!(validate_and_repair_record(bad_dur, &cfg).record.is_none());
        }

        // Empty or control-char audio paths rejected
        for bad_audio in ["", "   ", "asr/clip\0.wav", "asr/clip\n.wav"] {
            let bad = json!({"audio": bad_audio, "text": "hello"});
            assert!(validate_and_repair_record(bad, &cfg).record.is_none());
        }
    }

    fn wrong_type_cases_for(paradigm: FinetuneParadigm) -> Vec<(&'static str, Value)> {
        let bad_str = [json!(42), json!(true), json!(null), json!([]), json!({})];
        let bad_opt_str = [json!(42), json!(true), json!([]), json!({})];
        let bad_arr = [json!(42), json!(true), json!(null), json!("str"), json!({})];
        let bad_obj = [json!(42), json!(true), json!(null), json!("str"), json!([])];
        let bad_bool = [
            json!(42),
            json!(0),
            json!(1),
            json!(null),
            json!("true"),
            json!([]),
            json!({}),
        ];
        let bad_opt_num = [
            json!(true),
            json!(false),
            json!("4.2"),
            json!("NaN"),
            json!([]),
            json!({}),
        ];
        let bad_tool_calls = [
            json!(42),
            json!(true),
            json!("get_weather"),
            json!({}),
            json!([42]),
            json!([null]),
            json!(["get_weather"]),
        ];

        let mut cases = Vec::new();
        match paradigm {
            FinetuneParadigm::SftChatml => {
                for v in &bad_arr {
                    cases.push(("messages non-array", json!({"messages": v})));
                }
                for v in &bad_obj {
                    cases.push((
                        "messages[0] non-object",
                        json!({"messages": [v, {"role": "assistant", "content": "ok"}]}),
                    ));
                }
                for v in &bad_str {
                    cases.push((
                        "messages[0].role non-string",
                        json!({"messages": [{"role": v, "content": "hi"}, {"role": "assistant", "content": "ok"}]}),
                    ));
                    cases.push((
                        "messages[0].content non-string",
                        json!({"messages": [{"role": "user", "content": v}, {"role": "assistant", "content": "ok"}]}),
                    ));
                    cases.push((
                        "messages[1].content non-string",
                        json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": v}]}),
                    ));
                }
                for v in &bad_tool_calls {
                    cases.push((
                        "messages[1].tool_calls wrong type",
                        json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok", "tool_calls": v}]}),
                    ));
                }
            }
            FinetuneParadigm::SftSharegpt => {
                for v in &bad_arr {
                    cases.push(("conversations non-array", json!({"conversations": v})));
                }
                for v in &bad_obj {
                    cases.push((
                        "conversations[0] non-object",
                        json!({"conversations": [v, {"from": "gpt", "value": "ok"}]}),
                    ));
                }
                for v in &bad_str {
                    cases.push((
                        "conversations[0].from non-string",
                        json!({"conversations": [{"from": v, "value": "hi"}, {"from": "gpt", "value": "ok"}]}),
                    ));
                    cases.push((
                        "conversations[0].value non-string",
                        json!({"conversations": [{"from": "human", "value": v}, {"from": "gpt", "value": "ok"}]}),
                    ));
                    cases.push((
                        "conversations[1].value non-string",
                        json!({"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": v}]}),
                    ));
                }
            }
            FinetuneParadigm::SftAlpaca => {
                for v in &bad_str {
                    cases.push((
                        "instruction non-string",
                        json!({"instruction": v, "output": "ok"}),
                    ));
                    cases.push((
                        "output non-string",
                        json!({"instruction": "do x", "output": v}),
                    ));
                }
                for v in &bad_opt_str {
                    cases.push((
                        "input non-string",
                        json!({"instruction": "do x", "input": v, "output": "ok"}),
                    ));
                }
            }
            FinetuneParadigm::SftCompletions => {
                for v in &bad_str {
                    cases.push(("prompt non-string", json!({"prompt": v, "completion": "ok"})));
                    cases.push((
                        "completion non-string",
                        json!({"prompt": "hi", "completion": v}),
                    ));
                }
            }
            FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => {
                for v in &bad_str {
                    cases.push((
                        "prompt non-string",
                        json!({"prompt": v, "chosen": "good", "rejected": "bad"}),
                    ));
                    cases.push((
                        "chosen non-string",
                        json!({"prompt": "q", "chosen": v, "rejected": "bad"}),
                    ));
                    cases.push((
                        "rejected non-string",
                        json!({"prompt": "q", "chosen": "good", "rejected": v}),
                    ));
                }
            }
            FinetuneParadigm::Kto => {
                for v in &bad_str {
                    cases.push((
                        "prompt non-string",
                        json!({"prompt": v, "completion": "ok", "label": true}),
                    ));
                    cases.push((
                        "completion non-string",
                        json!({"prompt": "q", "completion": v, "label": true}),
                    ));
                }
                for v in &bad_bool {
                    cases.push((
                        "label non-boolean",
                        json!({"prompt": "q", "completion": "ok", "label": v}),
                    ));
                }
            }
            FinetuneParadigm::Grpo => {
                for v in &bad_str {
                    cases.push((
                        "prompt non-string",
                        json!({"prompt": v, "ground_truth": "42", "verifier": "exact"}),
                    ));
                    cases.push((
                        "ground_truth non-string",
                        json!({"prompt": "6*7", "ground_truth": v, "verifier": "exact"}),
                    ));
                }
                for v in &bad_opt_str {
                    cases.push((
                        "verifier non-string",
                        json!({"prompt": "6*7", "ground_truth": "42", "verifier": v}),
                    ));
                }
            }
            FinetuneParadigm::Cpt => {
                for v in &bad_str {
                    cases.push(("text non-string", json!({"text": v})));
                }
            }
            FinetuneParadigm::ToolCalling => {
                let ok_tools = json!([{"type": "function", "function": {"name": "search"}}]);
                let ok_msgs = json!([{"role": "user", "content": "find docs"}]);
                for v in &bad_arr {
                    cases.push((
                        "messages non-array",
                        json!({"messages": v, "tools": &ok_tools}),
                    ));
                    cases.push((
                        "tools non-array",
                        json!({"messages": &ok_msgs, "tools": v}),
                    ));
                }
                for v in &bad_obj {
                    cases.push((
                        "messages[0] non-object",
                        json!({"messages": [v], "tools": &ok_tools}),
                    ));
                    cases.push((
                        "tools[0] non-object",
                        json!({"messages": &ok_msgs, "tools": [v]}),
                    ));
                    cases.push((
                        "tools[0].function non-object",
                        json!({"messages": &ok_msgs, "tools": [{"type": "function", "function": v}]}),
                    ));
                }
                for v in &bad_str {
                    cases.push((
                        "messages[0].role non-string",
                        json!({"messages": [{"role": v, "content": "hi"}], "tools": &ok_tools}),
                    ));
                    cases.push((
                        "messages[0].content non-string",
                        json!({"messages": [{"role": "user", "content": v}], "tools": &ok_tools}),
                    ));
                    cases.push((
                        "tools[0].name non-string",
                        json!({"messages": &ok_msgs, "tools": [{"name": v}]}),
                    ));
                    cases.push((
                        "tools[0].type non-string",
                        json!({"messages": &ok_msgs, "tools": [{"type": v, "function": {"name": "search"}}]}),
                    ));
                    cases.push((
                        "tools[0].function.name non-string",
                        json!({"messages": &ok_msgs, "tools": [{"type": "function", "function": {"name": v}}]}),
                    ));
                }
                for v in [json!(42), json!(true), json!("schema"), json!([])] {
                    cases.push((
                        "tools[0].function.parameters non-object",
                        json!({"messages": &ok_msgs, "tools": [{"type": "function", "function": {"name": "search", "parameters": v}}]}),
                    ));
                }
                for v in &bad_tool_calls {
                    cases.push((
                        "messages[1].tool_calls wrong type",
                        json!({
                            "messages": [
                                {"role": "user", "content": "hi"},
                                {"role": "assistant", "content": "calling", "tool_calls": v}
                            ],
                            "tools": &ok_tools
                        }),
                    ));
                }
            }
            FinetuneParadigm::Router => {
                for v in &bad_str {
                    cases.push(("text non-string", json!({"text": v, "label": "support"})));
                    cases.push(("label non-string", json!({"text": "help", "label": v})));
                }
            }
            FinetuneParadigm::Embeddings => {
                for v in &bad_str {
                    cases.push(("query non-string", json!({"query": v, "positive": "doc"})));
                    cases.push(("positive non-string", json!({"query": "q", "positive": v})));
                }
                for v in &bad_opt_str {
                    cases.push((
                        "negative non-string",
                        json!({"query": "q", "positive": "doc", "negative": v}),
                    ));
                }
            }
            FinetuneParadigm::VisionOcr => {
                let ok_imgs = json!(["ocr/page_001.png"]);
                let ok_msgs = json!([
                    {"role": "user", "content": "Transcribe"},
                    {"role": "assistant", "content": "Text"}
                ]);
                for v in &bad_arr {
                    cases.push((
                        "images non-array",
                        json!({"images": v, "messages": &ok_msgs}),
                    ));
                    cases.push((
                        "messages non-array",
                        json!({"images": &ok_imgs, "messages": v}),
                    ));
                }
                for v in &bad_str {
                    cases.push((
                        "images[0] non-string",
                        json!({"images": [v], "messages": &ok_msgs}),
                    ));
                    cases.push((
                        "messages[0].role non-string",
                        json!({"images": &ok_imgs, "messages": [{"role": v, "content": "ocr"}, {"role": "assistant", "content": "ok"}]}),
                    ));
                    cases.push((
                        "content[0].type non-string",
                        json!({"images": &ok_imgs, "messages": [{"role": "user", "content": [{"type": v, "text": "ocr"}]}, {"role": "assistant", "content": "ok"}]}),
                    ));
                    cases.push((
                        "content[0].text non-string",
                        json!({"images": &ok_imgs, "messages": [{"role": "user", "content": [{"type": "text", "text": v}]}, {"role": "assistant", "content": "ok"}]}),
                    ));
                    cases.push((
                        "content[0].image_url.url non-string",
                        json!({"images": &ok_imgs, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": v}}]}, {"role": "assistant", "content": "ok"}]}),
                    ));
                }
                for v in &bad_obj {
                    cases.push((
                        "messages[0] non-object",
                        json!({"images": &ok_imgs, "messages": [v, {"role": "assistant", "content": "ok"}]}),
                    ));
                    cases.push((
                        "content[0] non-object",
                        json!({"images": &ok_imgs, "messages": [{"role": "user", "content": [v]}, {"role": "assistant", "content": "ok"}]}),
                    ));
                }
                for v in [json!(42), json!(true), json!(null), json!({})] {
                    cases.push((
                        "messages[0].content scalar/object wrong type",
                        json!({"images": &ok_imgs, "messages": [{"role": "user", "content": v}, {"role": "assistant", "content": "ok"}]}),
                    ));
                }
                for v in &bad_opt_str {
                    cases.push((
                        "content[0].image non-string",
                        json!({"images": &ok_imgs, "messages": [{"role": "user", "content": [{"type": "image", "image": v}]}, {"role": "assistant", "content": "ok"}]}),
                    ));
                }
                for v in [json!(42), json!(true), json!(null), json!([])] {
                    cases.push((
                        "content[0].image_url wrong type",
                        json!({"images": &ok_imgs, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": v}]}, {"role": "assistant", "content": "ok"}]}),
                    ));
                }
            }
            FinetuneParadigm::SpeechAsr => {
                for v in &bad_str {
                    cases.push(("audio non-string", json!({"audio": v, "text": "hello"})));
                    cases.push((
                        "text non-string",
                        json!({"audio": "asr/clip_001.wav", "text": v}),
                    ));
                }
                for v in &bad_opt_num {
                    cases.push((
                        "duration wrong type",
                        json!({"audio": "asr/clip_001.wav", "text": "hello", "duration": v}),
                    ));
                    cases.push((
                        "duration_sec wrong type",
                        json!({"audio": "asr/clip_001.wav", "text": "hello", "duration_sec": v}),
                    ));
                }
            }
        }
        cases
    }

    #[test]
    fn test_adversarial_wrong_types_across_all_15_paradigms() {
        let paradigms = FinetuneParadigm::all();
        assert_eq!(paradigms.len(), 15);

        let common_bad = [
            ("null", json!(null)),
            ("number", json!(42)),
            ("float", json!(-3.5)),
            ("bool true", json!(true)),
            ("bool false", json!(false)),
            ("string", json!("str")),
            ("empty array", json!([])),
            ("array of object", json!([{"text": "hi"}])),
            ("empty object", json!({})),
        ];

        for &paradigm in paradigms {
            let paradigm_cases = wrong_type_cases_for(paradigm);
            assert!(
                !paradigm_cases.is_empty(),
                "expected wrong-type cases for {paradigm:?}"
            );

            for repair_invalid in [false, true] {
                let cfg = PostprocessConfig {
                    repair_invalid,
                    ..cfg_for(paradigm)
                };

                for (label, input) in common_bad.iter().chain(paradigm_cases.iter()) {
                    let outcome = validate_and_repair_record(input.clone(), &cfg);
                    assert!(
                        outcome.record.is_none(),
                        "expected record.is_none() for {paradigm:?} (repair_invalid={repair_invalid}) on {label}: {input}"
                    );
                    assert!(
                        !outcome.repaired,
                        "expected repaired=false for {paradigm:?} (repair_invalid={repair_invalid}) on {label}: {input}"
                    );
                    let Some(err) = outcome.error.as_deref() else {
                        panic!(
                            "expected error.is_some() for {paradigm:?} (repair_invalid={repair_invalid}) on {label}: {input}"
                        );
                    };
                    assert!(
                        !err.trim().is_empty(),
                        "expected non-empty descriptive error for {paradigm:?} (repair_invalid={repair_invalid}) on {label}: {input}"
                    );
                }
            }
        }
    }
}
