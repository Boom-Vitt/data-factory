use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use regex::Regex;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, ErrorKind, Read};
use std::path::Path;
use std::sync::OnceLock;
use zip::ZipArchive;

use crate::config::StorePaths;
use crate::types::{ImportStats, MessageRecord};

const MAX_ZIP_ENTRY_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ZIP_TOTAL_BYTES: u64 = 512 * 1024 * 1024;
const MAX_IMPORT_FILE_BYTES: u64 = 512 * 1024 * 1024;

type ParsedConversation = (String, String, Vec<MessageRecord>);

fn strip_utf8_bom(s: &str) -> &str {
    s.trim_start_matches('\u{feff}')
}

fn conversations_json_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(^|/)conversations[^/]*\.json$").expect("valid conversations json regex")
    })
}

fn iso_from_epoch(epoch: Option<f64>) -> Option<String> {
    let e = epoch?;
    if !e.is_finite() || e == 0.0 || e.abs() > 1e15 {
        return None;
    }
    let floored = e.floor();
    let mut secs = floored as i64;
    let mut nanos = ((e - floored) * 1_000_000_000.0).round() as u32;
    if nanos >= 1_000_000_000 {
        secs += 1;
        nanos -= 1_000_000_000;
    }
    DateTime::<Utc>::from_timestamp(secs, nanos).map(|dt| dt.to_rfc3339())
}

fn text_of(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut parts = Vec::new();
            for item in items {
                match item {
                    Value::String(s) => parts.push(s.as_str()),
                    Value::Object(map) => {
                        let block_type = map
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("text");
                        if matches!(block_type, "text" | "input_text" | "output_text") {
                            if let Some(t) = map.get("text").and_then(Value::as_str) {
                                parts.push(t);
                            }
                        }
                    }
                    _ => {}
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn value_to_id(val: Option<&Value>) -> Option<String> {
    match val {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

fn fallback_session_id_bytes(prefix: &str, bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hex::encode(hasher.finalize());
    format!("{}-{}", prefix, &digest[..16])
}

fn fallback_session_id(prefix: &str, conv: &Value) -> String {
    fallback_session_id_bytes(prefix, conv.to_string().as_bytes())
}

fn make_message(
    source: &str,
    session: &str,
    role: &str,
    text: String,
    ts: Option<String>,
    model: Option<String>,
) -> MessageRecord {
    MessageRecord {
        source: source.to_string(),
        session: session.to_string(),
        role: role.to_string(),
        text,
        ts,
        model,
        cwd: None,
        tool_calls: Vec::new(),
    }
}

fn normalize_sharegpt_role(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "human" | "user" => "user".to_string(),
        "gpt" | "assistant" | "model" | "chatgpt" => "assistant".to_string(),
        "system" => "system".to_string(),
        other => other.to_string(),
    }
}

fn normalize_chatml_role(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "human" | "user" => "user".to_string(),
        "gpt" | "assistant" | "model" => "assistant".to_string(),
        "system" => "system".to_string(),
        other => other.to_string(),
    }
}

fn extract_dpo_text(val: Option<&Value>, target_role: &str, allow_plain: bool) -> String {
    match val {
        Some(Value::String(s)) if allow_plain => s.trim().to_string(),
        Some(Value::Array(items)) => {
            let has_role_objs = items.iter().any(|item| {
                item.as_object()
                    .is_some_and(|obj| obj.contains_key("role") || obj.contains_key("from"))
            });
            if has_role_objs {
                let mut parts = Vec::new();
                for item in items {
                    let Some(obj) = item.as_object() else {
                        continue;
                    };
                    let raw_role = obj
                        .get("role")
                        .or_else(|| obj.get("from"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if normalize_sharegpt_role(raw_role) == target_role {
                        let t = text_of(obj.get("content").or_else(|| obj.get("value")));
                        let trimmed = t.trim();
                        if !trimmed.is_empty() {
                            parts.push(trimmed.to_string());
                        }
                    }
                }
                parts.join("\n\n")
            } else if allow_plain {
                text_of(val).trim().to_string()
            } else {
                String::new()
            }
        }
        _ => String::new(),
    }
}

/// Parse one conversation object from supported web export and dataset formats
/// into `(source, session, messages)`.
pub fn parse_web_conversation(conv: &Value) -> Option<(String, String, Vec<MessageRecord>)> {
    if !conv.is_object() {
        return None;
    }

    // 1. ChatGPT export (`mapping` object)
    if let Some(mapping) = conv.get("mapping").and_then(Value::as_object) {
        let source = "chatgpt";
        let session = value_to_id(conv.get("conversation_id"))
            .or_else(|| value_to_id(conv.get("id")))
            .unwrap_or_else(|| fallback_session_id(source, conv));

        // Flatten the reply tree by create_time so regenerated answers appear in order.
        let mut nodes: Vec<&Value> = mapping
            .values()
            .filter_map(|n| n.get("message").filter(|m| m.is_object()))
            .collect();
        nodes.sort_by(|a, b| {
            let ta = a.get("create_time").and_then(Value::as_f64).unwrap_or(0.0);
            let tb = b.get("create_time").and_then(Value::as_f64).unwrap_or(0.0);
            ta.total_cmp(&tb)
        });

        let mut msgs = Vec::with_capacity(nodes.len());
        for m in nodes {
            let role = m
                .get("author")
                .and_then(|a| a.get("role"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let content = m.get("content");
            let text = if let Some(parts) = content
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                parts
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                content
                    .and_then(|c| c.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string()
            };

            if role.is_empty() || text.trim().is_empty() {
                continue;
            }
            let ts = iso_from_epoch(m.get("create_time").and_then(Value::as_f64));
            let model = m
                .get("metadata")
                .and_then(|md| md.get("model_slug"))
                .and_then(Value::as_str)
                .map(String::from);
            msgs.push(make_message(source, &session, role, text, ts, model));
        }
        return Some((source.to_string(), session, msgs));
    }

    // 2. Claude.ai export (`chat_messages` array)
    if let Some(chat_messages) = conv.get("chat_messages").and_then(Value::as_array) {
        let source = "claude-chat";
        let session = value_to_id(conv.get("uuid"))
            .or_else(|| value_to_id(conv.get("id")))
            .unwrap_or_else(|| fallback_session_id(source, conv));

        let mut msgs = Vec::with_capacity(chat_messages.len());
        for m in chat_messages {
            let sender = m.get("sender").and_then(Value::as_str).unwrap_or("");
            let role = if sender == "human" { "user" } else { sender };
            let text = m
                .get("text")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(String::from)
                .unwrap_or_else(|| text_of(m.get("content")));
            if role.is_empty() || text.trim().is_empty() {
                continue;
            }
            let ts = m
                .get("created_at")
                .and_then(Value::as_str)
                .map(String::from);
            let model = m.get("model").and_then(Value::as_str).map(String::from);
            msgs.push(make_message(source, &session, role, text, ts, model));
        }
        return Some((source.to_string(), session, msgs));
    }

    // 3. ShareGPT format (`conversations` array with `from`/`value`)
    if let Some(conversations) = conv.get("conversations").and_then(Value::as_array) {
        let source = "sharegpt";
        let session = value_to_id(conv.get("id"))
            .or_else(|| value_to_id(conv.get("session")))
            .unwrap_or_else(|| fallback_session_id(source, conv));
        let conv_model = conv.get("model").and_then(Value::as_str).map(String::from);

        let mut msgs = Vec::with_capacity(conversations.len());
        for m in conversations {
            let Some(raw_role) = m.get("from").and_then(Value::as_str) else {
                continue;
            };
            let role = normalize_sharegpt_role(raw_role);
            let text = text_of(m.get("value"));
            if role.is_empty() || text.trim().is_empty() {
                continue;
            }
            let ts = m
                .get("ts")
                .or_else(|| m.get("timestamp"))
                .and_then(Value::as_str)
                .map(String::from);
            let model = m
                .get("model")
                .and_then(Value::as_str)
                .map(String::from)
                .or_else(|| conv_model.clone());
            msgs.push(make_message(source, &session, &role, text, ts, model));
        }
        if !msgs.is_empty() {
            return Some((source.to_string(), session, msgs));
        }
    }

    // 4. OpenAI / ChatML format (`messages` array with `role`/`content`)
    if let Some(messages) = conv.get("messages").and_then(Value::as_array) {
        let source = "imported-chatml";
        let session = value_to_id(conv.get("id"))
            .or_else(|| value_to_id(conv.get("session")))
            .or_else(|| value_to_id(conv.get("conversation_id")))
            .unwrap_or_else(|| fallback_session_id("chatml", conv));
        let conv_model = conv.get("model").and_then(Value::as_str).map(String::from);

        let mut msgs = Vec::with_capacity(messages.len());
        for m in messages {
            let Some(raw_role) = m.get("role").and_then(Value::as_str) else {
                continue;
            };
            let role = normalize_chatml_role(raw_role);
            let text = text_of(m.get("content"));
            if role.is_empty() || text.trim().is_empty() {
                continue;
            }
            let ts = m
                .get("ts")
                .or_else(|| m.get("timestamp"))
                .or_else(|| m.get("created_at"))
                .and_then(Value::as_str)
                .map(String::from);
            let model = m
                .get("model")
                .and_then(Value::as_str)
                .map(String::from)
                .or_else(|| conv_model.clone());
            msgs.push(make_message(source, &session, &role, text, ts, model));
        }
        if !msgs.is_empty() {
            return Some((source.to_string(), session, msgs));
        }
    }

    // 5. Alpaca format (`instruction` + `output`, optional `input`)
    if let (Some(instruction), Some(output)) = (
        conv.get("instruction").and_then(Value::as_str),
        conv.get("output").and_then(Value::as_str),
    ) {
        let instruction_trimmed = instruction.trim();
        let output_trimmed = output.trim();
        if !instruction_trimmed.is_empty() && !output_trimmed.is_empty() {
            let source = "imported-alpaca";
            let session = value_to_id(conv.get("id"))
                .or_else(|| value_to_id(conv.get("session")))
                .unwrap_or_else(|| fallback_session_id("alpaca", conv));
            let ts = conv
                .get("ts")
                .or_else(|| conv.get("timestamp"))
                .and_then(Value::as_str)
                .map(String::from);
            let model = conv.get("model").and_then(Value::as_str).map(String::from);

            let user_text = match conv
                .get("input")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(inp) => format!("{}\n\n{}", instruction_trimmed, inp),
                None => instruction_trimmed.to_string(),
            };

            let mut msgs = Vec::with_capacity(3);
            if let Some(sys) = conv
                .get("system")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                msgs.push(make_message(
                    source,
                    &session,
                    "system",
                    sys.to_string(),
                    ts.clone(),
                    model.clone(),
                ));
            }
            msgs.push(make_message(
                source,
                &session,
                "user",
                user_text,
                ts.clone(),
                model.clone(),
            ));
            msgs.push(make_message(
                source,
                &session,
                "assistant",
                output_trimmed.to_string(),
                ts,
                model,
            ));
            return Some((source.to_string(), session, msgs));
        }
    }

    // 6. DPO / Preference format (`chosen` + optional `rejected`, with `prompt` or conversational arrays)
    if let Some(chosen_val) = conv.get("chosen") {
        let chosen_text = extract_dpo_text(Some(chosen_val), "assistant", true);
        let top_prompt = conv
            .get("prompt")
            .or_else(|| conv.get("question"))
            .or_else(|| conv.get("instruction"));
        let prompt_text = {
            let p = extract_dpo_text(top_prompt, "user", true);
            if !p.is_empty() {
                p
            } else {
                let from_chosen = extract_dpo_text(Some(chosen_val), "user", false);
                if !from_chosen.is_empty() {
                    from_chosen
                } else {
                    extract_dpo_text(conv.get("rejected"), "user", false)
                }
            }
        };

        if !prompt_text.is_empty() && !chosen_text.is_empty() {
            let source = "imported-dpo";
            let session = value_to_id(conv.get("id"))
                .or_else(|| value_to_id(conv.get("session")))
                .unwrap_or_else(|| fallback_session_id("dpo", conv));
            let ts = conv
                .get("ts")
                .or_else(|| conv.get("timestamp"))
                .and_then(Value::as_str)
                .map(String::from);
            let base_model = conv.get("model").and_then(Value::as_str).map(String::from);
            let chosen_model = conv
                .get("chosen_model")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(String::from)
                .or_else(|| base_model.clone());
            let rejected_model = conv
                .get("rejected_model")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(String::from)
                .or_else(|| base_model.clone());

            let rejected_text = extract_dpo_text(conv.get("rejected"), "assistant", true);
            let system_text = conv
                .get("system")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .or_else(|| {
                    Some(extract_dpo_text(Some(chosen_val), "system", false))
                        .filter(|s| !s.is_empty())
                });

            let mut msgs = Vec::with_capacity(5);
            if let Some(sys) = system_text {
                msgs.push(make_message(
                    source,
                    &session,
                    "system",
                    sys,
                    ts.clone(),
                    base_model,
                ));
            }
            msgs.push(make_message(
                source,
                &session,
                "user",
                prompt_text.clone(),
                ts.clone(),
                chosen_model.clone(),
            ));
            msgs.push(make_message(
                source,
                &session,
                "assistant",
                chosen_text.clone(),
                ts.clone(),
                chosen_model,
            ));
            if !rejected_text.is_empty() && rejected_text != chosen_text {
                msgs.push(make_message(
                    source,
                    &session,
                    "user",
                    prompt_text,
                    ts.clone(),
                    rejected_model.clone(),
                ));
                msgs.push(make_message(
                    source,
                    &session,
                    "assistant",
                    rejected_text,
                    ts,
                    rejected_model,
                ));
            }
            return Some((source.to_string(), session, msgs));
        }
    }

    // 7. Generic pair (`prompt` + `response` or `question` + `answer`)
    let pair = conv
        .get("prompt")
        .and_then(Value::as_str)
        .and_then(|p| {
            conv.get("response")
                .or_else(|| conv.get("answer"))
                .or_else(|| conv.get("completion"))
                .and_then(Value::as_str)
                .map(|r| (p, r))
        })
        .or_else(|| {
            conv.get("question")
                .and_then(Value::as_str)
                .and_then(|q| {
                    conv.get("answer")
                        .or_else(|| conv.get("response"))
                        .and_then(Value::as_str)
                        .map(|a| (q, a))
                })
        });

    if let Some((prompt, response)) = pair {
        let prompt_trimmed = prompt.trim();
        let response_trimmed = response.trim();
        if !prompt_trimmed.is_empty() && !response_trimmed.is_empty() {
            let source = "imported-jsonl";
            let session = value_to_id(conv.get("id"))
                .or_else(|| value_to_id(conv.get("session")))
                .unwrap_or_else(|| fallback_session_id("jsonl", conv));
            let ts = conv
                .get("ts")
                .or_else(|| conv.get("timestamp"))
                .and_then(Value::as_str)
                .map(String::from);
            let model = conv.get("model").and_then(Value::as_str).map(String::from);

            let msgs = vec![
                make_message(
                    source,
                    &session,
                    "user",
                    prompt_trimmed.to_string(),
                    ts.clone(),
                    model.clone(),
                ),
                make_message(
                    source,
                    &session,
                    "assistant",
                    response_trimmed.to_string(),
                    ts,
                    model,
                ),
            ];
            return Some((source.to_string(), session, msgs));
        }
    }

    None
}

fn is_zip_file(path: &Path) -> Result<bool> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        return Ok(true);
    }
    let mut file = File::open(path)
        .with_context(|| format!("failed to open import file {}", path.display()))?;
    let mut magic = [0u8; 4];
    let n = file.read(&mut magic)?;
    Ok(n == 4 && matches!(&magic, b"PK\x03\x04" | b"PK\x05\x06" | b"PK\x07\x08"))
}

fn is_safe_zip_entry(name: &str, enclosed_ok: bool) -> bool {
    if !enclosed_ok || name.is_empty() || name.starts_with('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    !name.split('/').any(|seg| seg == "..")
}

fn push_json_value(convs: &mut Vec<Value>, val: Value) {
    match val {
        Value::Array(items) => convs.extend(items),
        Value::Object(_) => convs.push(val),
        _ => {}
    }
}

fn read_bounded_utf8<R: Read>(reader: R, max_bytes: u64, label: &str) -> Result<String> {
    let mut buf = Vec::new();
    reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {}", label))?;
    if buf.len() as u64 > max_bytes {
        bail!(
            "{} exceeds maximum allowed size of {} bytes",
            label,
            max_bytes
        );
    }
    String::from_utf8(buf).with_context(|| format!("{} is not valid UTF-8", label))
}

fn read_zip_entry_bounded<R: Read>(
    reader: R,
    declared_size: u64,
    max_bytes: u64,
    label: &str,
) -> Result<String> {
    if declared_size > max_bytes {
        bail!(
            "{} declares uncompressed size {} bytes, exceeding maximum allowed size of {} bytes",
            label,
            declared_size,
            max_bytes
        );
    }
    read_bounded_utf8(reader, max_bytes, label)
}

fn validate_import_file(file_path: &Path) -> Result<()> {
    let meta = match fs::metadata(file_path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            bail!("import file not found: {}", file_path.display());
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!("failed to read import file metadata: {}", file_path.display())
            });
        }
    };
    if meta.is_dir() {
        bail!(
            "import path is a directory, expected a file: {}",
            file_path.display()
        );
    }
    if !meta.is_file() {
        bail!(
            "import path is not a regular file: {}",
            file_path.display()
        );
    }
    if meta.len() > MAX_IMPORT_FILE_BYTES {
        bail!(
            "import file {} is {} bytes, exceeding maximum allowed size of {} bytes",
            file_path.display(),
            meta.len(),
            MAX_IMPORT_FILE_BYTES
        );
    }
    File::open(file_path)
        .with_context(|| format!("import file is not readable: {}", file_path.display()))?;
    Ok(())
}

fn load_conversations_from_zip(path: &Path) -> Result<Vec<Value>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open zip archive {}", path.display()))?;
    let mut archive = ZipArchive::new(file)
        .with_context(|| format!("failed to read zip archive {}", path.display()))?;
    let re = conversations_json_regex();
    let mut convs = Vec::new();
    let mut total_uncompressed: u64 = 0;

    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .with_context(|| format!("failed to open zip entry #{} in {}", i, path.display()))?;
        let name = entry
            .name()
            .with_context(|| format!("invalid zip entry name #{} in {}", i, path.display()))?
            .into_owned();
        let enclosed_ok = entry.enclosed_name().is_some();
        if !is_safe_zip_entry(&name, enclosed_ok) {
            bail!(
                "unsafe zip entry path rejected in {}: {:?}",
                path.display(),
                name
            );
        }
        if entry.is_dir() || !re.is_match(&name) {
            continue;
        }
        let declared_size = entry.size();
        let remaining_budget = MAX_ZIP_TOTAL_BYTES.saturating_sub(total_uncompressed);
        let entry_limit = MAX_ZIP_ENTRY_BYTES.min(remaining_budget);
        let label = format!("zip entry {} in {}", name, path.display());
        let raw = read_zip_entry_bounded(entry, declared_size, entry_limit, &label)?;
        total_uncompressed = total_uncompressed.saturating_add(raw.len() as u64);
        let trimmed = strip_utf8_bom(&raw).trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("failed to parse JSON from zip entry {}", name))?;
        push_json_value(&mut convs, val);
    }

    Ok(convs)
}

fn parse_jsonl_reader<R: BufRead>(
    mut reader: R,
    max_bytes: u64,
    label: &str,
) -> Result<Vec<Value>> {
    let mut convs = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut buf = Vec::new();
    let mut line_num: usize = 0;

    loop {
        buf.clear();
        let read = reader
            .read_until(b'\n', &mut buf)
            .with_context(|| format!("failed to read line {} of {}", line_num + 1, label))?;
        if read == 0 {
            break;
        }
        line_num += 1;
        total_bytes = total_bytes.saturating_add(read as u64);
        if total_bytes > max_bytes {
            bail!(
                "{} exceeds maximum allowed size of {} bytes",
                label,
                max_bytes
            );
        }
        let line = std::str::from_utf8(&buf)
            .with_context(|| format!("invalid UTF-8 on line {} of {}", line_num, label))?;
        let trimmed = strip_utf8_bom(line).trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSON on line {} of {}", line_num, label))?;
        convs.push(val);
    }
    Ok(convs)
}

fn load_conversations_from_text_file(path: &Path) -> Result<Vec<Value>> {
    let label = path.display().to_string();
    let is_jsonl_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl") || e.eq_ignore_ascii_case("ndjson"));

    if is_jsonl_ext {
        let file = File::open(path)
            .with_context(|| format!("failed to open JSONL file {}", label))?;
        let limited = file.take(MAX_IMPORT_FILE_BYTES.saturating_add(1));
        return parse_jsonl_reader(BufReader::new(limited), MAX_IMPORT_FILE_BYTES, &label);
    }

    let file = File::open(path)
        .with_context(|| format!("failed to open import file {}", label))?;
    let raw = read_bounded_utf8(file, MAX_IMPORT_FILE_BYTES, &label)?;
    let trimmed = strip_utf8_bom(&raw).trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    match serde_json::from_str::<Value>(trimmed) {
        Ok(val) => {
            let mut convs = Vec::new();
            push_json_value(&mut convs, val);
            Ok(convs)
        }
        Err(json_err) => {
            // Fall back to newline-delimited JSON if a .json file holds JSONL rows.
            if let Ok(rows) =
                parse_jsonl_reader(trimmed.as_bytes(), MAX_IMPORT_FILE_BYTES, &label)
            {
                if !rows.is_empty() {
                    return Ok(rows);
                }
            }
            Err(json_err).with_context(|| format!("failed to parse JSON from {}", label))
        }
    }
}

fn is_delimited_file(path: &Path) -> Option<char> {
    let ext = path.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case("csv") {
        Some(',')
    } else if ext.eq_ignore_ascii_case("tsv") {
        Some('\t')
    } else {
        None
    }
}

fn parse_rfc4180_rows(input: &str, delimiter: char, label: &str) -> Result<Vec<Vec<String>>> {
    let content = strip_utf8_bom(input);
    if content.is_empty() {
        return Ok(Vec::new());
    }

    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut at_field_start = true;

    let mut chars = content.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else if at_field_start && ch == '"' {
            in_quotes = true;
            at_field_start = false;
        } else if ch == delimiter {
            row.push(std::mem::take(&mut field));
            at_field_start = true;
        } else if ch == '\r' || ch == '\n' {
            if ch == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            if !row.is_empty() || !field.is_empty() || !at_field_start {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            at_field_start = true;
        } else {
            field.push(ch);
            at_field_start = false;
        }
    }

    if in_quotes {
        bail!("unterminated quoted field in {}", label);
    }

    if !row.is_empty() || !field.is_empty() || !at_field_start {
        row.push(field);
        rows.push(row);
    }

    Ok(rows)
}

fn find_header_col(headers: &[String], candidates: &[&str]) -> Option<usize> {
    for &candidate in candidates {
        if let Some(idx) = headers.iter().position(|h| h.as_str() == candidate) {
            return Some(idx);
        }
    }
    None
}

fn load_conversations_from_delimited_file(
    path: &Path,
    delimiter: char,
) -> Result<(usize, Vec<ParsedConversation>)> {
    let label = path.display().to_string();
    let file = File::open(path)
        .with_context(|| format!("failed to open delimited file {}", label))?;
    let raw = read_bounded_utf8(file, MAX_IMPORT_FILE_BYTES, &label)?;
    let rows = parse_rfc4180_rows(&raw, delimiter, &label)?;
    if rows.is_empty() {
        return Ok((0, Vec::new()));
    }

    let headers: Vec<String> = rows[0]
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();

    let prompt_idx = find_header_col(
        &headers,
        &["prompt", "question", "instruction", "user", "input"],
    );
    let response_idx = find_header_col(
        &headers,
        &["response", "answer", "output", "completion", "assistant"],
    );

    let (Some(prompt_idx), Some(response_idx)) = (prompt_idx, response_idx) else {
        bail!(
            "missing required header columns in {} (expected one of prompt|question|instruction|input|user and one of response|answer|output|completion|assistant)",
            path.display()
        );
    };

    let extra_input_idx = if headers[prompt_idx] == "instruction" {
        headers
            .iter()
            .position(|h| h == "input")
            .filter(|&i| i != prompt_idx && i != response_idx)
    } else {
        None
    };

    let id_idx = find_header_col(&headers, &["id", "session"]);
    let system_idx = find_header_col(&headers, &["system"]);
    let model_idx = find_header_col(&headers, &["model"]);
    let ts_idx = find_header_col(&headers, &["ts", "timestamp"]);

    let source = if delimiter == '\t' {
        "imported-tsv"
    } else {
        "imported-csv"
    };
    let id_prefix = if delimiter == '\t' { "tsv" } else { "csv" };

    let mut total_rows = 0usize;
    let mut parsed = Vec::new();

    for row in &rows[1..] {
        if row.iter().all(|c| c.trim().is_empty()) {
            continue;
        }
        total_rows += 1;

        let cell = |idx: usize| -> Option<&str> {
            row.get(idx)
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        };

        let Some(prompt_base) = cell(prompt_idx) else {
            continue;
        };
        let Some(response) = cell(response_idx) else {
            continue;
        };

        let prompt = match extra_input_idx.and_then(cell) {
            Some(inp) => format!("{}\n\n{}", prompt_base, inp),
            None => prompt_base.to_string(),
        };

        let system = system_idx.and_then(cell).map(String::from);
        let ts = ts_idx.and_then(cell).map(String::from);
        let model = model_idx.and_then(cell).map(String::from);
        let session = id_idx
            .and_then(cell)
            .map(String::from)
            .unwrap_or_else(|| {
                let key = format!("{}\0{}", prompt, response);
                fallback_session_id_bytes(id_prefix, key.as_bytes())
            });

        let mut msgs = Vec::with_capacity(3);
        if let Some(sys) = system {
            msgs.push(make_message(
                source,
                &session,
                "system",
                sys,
                ts.clone(),
                model.clone(),
            ));
        }
        msgs.push(make_message(
            source,
            &session,
            "user",
            prompt,
            ts.clone(),
            model.clone(),
        ));
        msgs.push(make_message(
            source,
            &session,
            "assistant",
            response.to_string(),
            ts,
            model,
        ));
        parsed.push((source.to_string(), session, msgs));
    }

    Ok((total_rows, parsed))
}

/// Import conversations from a ChatGPT/Claude.ai `.zip` archive, `.json` file
/// (array or single object), `.jsonl` dataset (including DPO preference pairs),
/// or RFC 4180 `.csv`/`.tsv` file into the session store.
pub fn import_export(paths: &StorePaths, file_path: &Path) -> Result<ImportStats> {
    validate_import_file(file_path)?;

    let (total_conversations, parsed_convs) = if is_zip_file(file_path)? {
        let convs = load_conversations_from_zip(file_path)?;
        let total = convs.len();
        let parsed = convs.iter().filter_map(parse_web_conversation).collect();
        (total, parsed)
    } else if let Some(delimiter) = is_delimited_file(file_path) {
        load_conversations_from_delimited_file(file_path, delimiter)?
    } else {
        let convs = load_conversations_from_text_file(file_path)?;
        let total = convs.len();
        let parsed = convs.iter().filter_map(parse_web_conversation).collect();
        (total, parsed)
    };

    let mut imported_conversations = 0usize;
    let mut messages_written = 0usize;
    let mut detected_formats = BTreeSet::new();

    for (source, session, msgs) in parsed_convs {
        let written = crate::collect::save_session(paths, &source, &session, msgs)?;
        if written > 0 {
            imported_conversations += 1;
            messages_written += written;
            detected_formats.insert(source);
        }
    }

    if total_conversations > 0 && imported_conversations == 0 {
        bail!(
            "no conversation matched a known format in {} ({} conversations found; expected ChatGPT, Claude.ai, ShareGPT, OpenAI/ChatML, Alpaca, DPO preference, prompt/response JSONL, or CSV/TSV)",
            file_path.display(),
            total_conversations
        );
    }

    let format_detected = if detected_formats.is_empty() {
        "unknown".to_string()
    } else {
        detected_formats.into_iter().collect::<Vec<_>>().join(",")
    };

    Ok(ImportStats {
        total_conversations,
        imported_conversations,
        messages_written,
        format_detected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use tempfile::tempdir;
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    #[test]
    fn test_parse_chatgpt_format() {
        let conv = json!({
            "conversation_id": "cgpt-001",
            "mapping": {
                "root": {
                    "message": {
                        "author": { "role": "system" },
                        "create_time": null,
                        "content": { "parts": [""] },
                        "metadata": {}
                    }
                },
                "b": {
                    "message": {
                        "author": { "role": "assistant" },
                        "create_time": 1700000010.0,
                        "content": {
                            "parts": ["Line one", {"asset_pointer": "file://img"}, "Line two"]
                        },
                        "metadata": { "model_slug": "gpt-4o" }
                    }
                },
                "a": {
                    "message": {
                        "author": { "role": "user" },
                        "create_time": 1700000000.0,
                        "content": { "parts": ["Hello ChatGPT"] },
                        "metadata": {}
                    }
                }
            }
        });

        let (source, session, msgs) = parse_web_conversation(&conv).expect("should parse ChatGPT");
        assert_eq!(source, "chatgpt");
        assert_eq!(session, "cgpt-001");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "Hello ChatGPT");
        assert_eq!(msgs[0].ts.as_deref(), Some("2023-11-14T22:13:20+00:00"));
        assert_eq!(msgs[0].model, None);

        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "Line one\nLine two");
        assert_eq!(msgs[1].ts.as_deref(), Some("2023-11-14T22:13:30+00:00"));
        assert_eq!(msgs[1].model.as_deref(), Some("gpt-4o"));
    }

    #[test]
    fn test_parse_claude_ai_format() {
        let conv = json!({
            "uuid": "claude-uuid-99",
            "chat_messages": [
                {
                    "sender": "human",
                    "text": "สวัสดีครับ",
                    "created_at": "2026-02-01T10:00:00Z"
                },
                {
                    "sender": "assistant",
                    "text": "",
                    "content": [
                        { "type": "thinking", "text": "hidden" },
                        { "type": "text", "text": "สวัสดีครับ มีอะไรให้ช่วยไหม" }
                    ],
                    "created_at": "2026-02-01T10:00:05Z"
                }
            ]
        });

        let (source, session, msgs) = parse_web_conversation(&conv).expect("should parse Claude.ai");
        assert_eq!(source, "claude-chat");
        assert_eq!(session, "claude-uuid-99");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "สวัสดีครับ");
        assert_eq!(msgs[0].ts.as_deref(), Some("2026-02-01T10:00:00Z"));
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "สวัสดีครับ มีอะไรให้ช่วยไหม");
    }

    #[test]
    fn test_parse_sharegpt_format() {
        let conv = json!({
            "id": "sg-7",
            "conversations": [
                { "from": "human", "value": "What is Rust?" },
                { "from": "gpt", "value": "A systems language." },
                { "from": "user", "value": "Any alternative?" },
                { "from": "model", "value": "Zig or C++." }
            ]
        });

        let (source, session, msgs) = parse_web_conversation(&conv).expect("should parse ShareGPT");
        assert_eq!(source, "sharegpt");
        assert_eq!(session, "sg-7");
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[3].role, "assistant");
        assert_eq!(msgs[3].text, "Zig or C++.");
    }

    #[test]
    fn test_parse_chatml_format() {
        let conv = json!({
            "id": "ml-42",
            "model": "qwen2.5-7b",
            "messages": [
                { "role": "user", "content": "Write a haiku" },
                {
                    "role": "assistant",
                    "content": [{ "type": "text", "text": "Silent rust compiles\nBorrow checker guards the heap\nZero leaks remain" }]
                }
            ]
        });

        let (source, session, msgs) = parse_web_conversation(&conv).expect("should parse ChatML");
        assert_eq!(source, "imported-chatml");
        assert_eq!(session, "ml-42");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].model.as_deref(), Some("qwen2.5-7b"));
        assert_eq!(msgs[1].role, "assistant");
        assert!(msgs[1].text.contains("Borrow checker"));
    }

    #[test]
    fn test_parse_alpaca_format() {
        let with_input = json!({
            "instruction": "Translate to Thai",
            "input": "Good morning",
            "output": "อรุณสวัสดิ์"
        });
        let (source, session, msgs) =
            parse_web_conversation(&with_input).expect("should parse Alpaca with input");
        assert_eq!(source, "imported-alpaca");
        assert!(session.starts_with("alpaca-"));
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "Translate to Thai\n\nGood morning");
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "อรุณสวัสดิ์");

        let without_input = json!({
            "instruction": "Say hi",
            "input": "",
            "output": "Hi!"
        });
        let (_, _, msgs2) =
            parse_web_conversation(&without_input).expect("should parse Alpaca without input");
        assert_eq!(msgs2[0].text, "Say hi");
        assert_eq!(msgs2[1].text, "Hi!");
    }

    #[test]
    fn test_parse_generic_pair_formats() {
        let pr = json!({ "prompt": "2 + 2?", "response": "4" });
        let (source, _, msgs) = parse_web_conversation(&pr).expect("should parse prompt/response");
        assert_eq!(source, "imported-jsonl");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "2 + 2?");
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "4");

        let qa = json!({ "id": "qa-1", "question": "Capital of Thailand?", "answer": "Bangkok" });
        let (source2, session2, msgs2) =
            parse_web_conversation(&qa).expect("should parse question/answer");
        assert_eq!(source2, "imported-jsonl");
        assert_eq!(session2, "qa-1");
        assert_eq!(msgs2[0].text, "Capital of Thailand?");
        assert_eq!(msgs2[1].text, "Bangkok");

        let unknown = json!({ "foo": "bar" });
        assert!(parse_web_conversation(&unknown).is_none());
    }

    #[test]
    fn test_zip_and_text_loaders_and_zip_slip_guard() {
        assert!(is_safe_zip_entry("conversations.json", true));
        assert!(is_safe_zip_entry("export/conversations-01.json", true));
        assert!(!is_safe_zip_entry("../conversations.json", false));
        assert!(!is_safe_zip_entry("a/../../conversations.json", true));
        assert!(!is_safe_zip_entry("/etc/conversations.json", true));
        assert!(!is_safe_zip_entry("sub\\conversations.json", true));

        let dir = tempdir().unwrap();

        // Test JSONL loader
        let jsonl_path = dir.path().join("pairs.jsonl");
        fs::write(
            &jsonl_path,
            "{\"prompt\":\"hi\",\"response\":\"hello\"}\n\n{\"question\":\"q\",\"answer\":\"a\"}\n",
        )
        .unwrap();
        let jsonl_convs = load_conversations_from_text_file(&jsonl_path).unwrap();
        assert_eq!(jsonl_convs.len(), 2);

        // Test single-object JSON loader
        let single_path = dir.path().join("single.json");
        fs::write(
            &single_path,
            r#"{"instruction":"Ping","output":"Pong"}"#,
        )
        .unwrap();
        let single_convs = load_conversations_from_text_file(&single_path).unwrap();
        assert_eq!(single_convs.len(), 1);

        // Test ZIP loader matching (^|/)conversations[^/]*\.json$
        let zip_path = dir.path().join("export.zip");
        {
            let file = File::create(&zip_path).unwrap();
            let mut writer = ZipWriter::new(file);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            writer.start_file("nested/conversations_part1.json", opts).unwrap();
            writer
                .write_all(br#"[{"prompt":"from zip","response":"ok"}]"#)
                .unwrap();
            writer.start_file("nested/ignored.json", opts).unwrap();
            writer.write_all(br#"[{"prompt":"nope","response":"nope"}]"#).unwrap();
            writer.finish().unwrap();
        }
        assert!(is_zip_file(&zip_path).unwrap());
        let zip_convs = load_conversations_from_zip(&zip_path).unwrap();
        assert_eq!(zip_convs.len(), 1);
        let (src, _, msgs) = parse_web_conversation(&zip_convs[0]).unwrap();
        assert_eq!(src, "imported-jsonl");
        assert_eq!(msgs[0].text, "from zip");
    }

    fn read_saved_messages(path: &Path) -> Vec<MessageRecord> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str::<MessageRecord>(l).unwrap())
            .collect()
    }

    #[test]
    fn test_import_thai_csv_with_quoted_commas_newlines_and_bom() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        let csv_path = dir.path().join("thai_dataset.csv");
        let csv_content = concat!(
            "\u{feff}\"id\",\"Prompt\",\"Response\"\r\n",
            "\"th-1\",\"ช่วยสรุปเรื่อง Rust, ownership, และ \"\"borrowing\"\" หน่อย\",\"ข้อ 1: ทุกค่ามีเจ้าของชัดเจน\nข้อ 2: ยืมค่าได้โดยไม่คัดลอก, ปลอดภัยตอนคอมไพล์\"\r\n",
            "\"th-2\",\"สวัสดีครับ\",\"สวัสดีครับ มีอะไรให้ช่วยไหม\"\r\n",
        );
        fs::write(&csv_path, csv_content).unwrap();

        let stats = import_export(&paths, &csv_path).unwrap();
        assert_eq!(stats.total_conversations, 2);
        assert_eq!(stats.imported_conversations, 2);
        assert_eq!(stats.messages_written, 4);
        assert_eq!(stats.format_detected, "imported-csv");

        let saved_path = paths.sessions.join("imported-csv").join("th-1.jsonl");
        let recs = read_saved_messages(&saved_path);
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].role, "user");
        assert_eq!(
            recs[0].text,
            "ช่วยสรุปเรื่อง Rust, ownership, และ \"borrowing\" หน่อย"
        );
        assert_eq!(recs[1].role, "assistant");
        assert_eq!(
            recs[1].text,
            "ข้อ 1: ทุกค่ามีเจ้าของชัดเจน\nข้อ 2: ยืมค่าได้โดยไม่คัดลอก, ปลอดภัยตอนคอมไพล์"
        );

        // Alpaca-style instruction + input + output CSV
        let alpaca_csv = dir.path().join("alpaca.csv");
        fs::write(
            &alpaca_csv,
            "instruction,input,output\n\"แปลเป็นไทย\",\"Hello, world!\",\"สวัสดี, โลก!\"\n",
        )
        .unwrap();
        let (total, parsed) = load_conversations_from_delimited_file(&alpaca_csv, ',').unwrap();
        assert_eq!(total, 1);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].2[0].text, "แปลเป็นไทย\n\nHello, world!");
        assert_eq!(parsed[0].2[1].text, "สวัสดี, โลก!");

        // Missing required header columns must fail clearly
        let bad_header = dir.path().join("bad.csv");
        fs::write(&bad_header, "foo,bar\n1,2\n").unwrap();
        assert!(import_export(&paths, &bad_header).is_err());

        // Unterminated quoted field must fail clearly
        let bad_quote = dir.path().join("unclosed.csv");
        fs::write(&bad_quote, "prompt,response\n\"unterminated,ok\n").unwrap();
        assert!(import_export(&paths, &bad_quote).is_err());
    }

    #[test]
    fn test_import_tsv_file() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        let tsv_path = dir.path().join("qa_pairs.tsv");
        let tsv_content = concat!(
            "\u{feff}id\tquestion\tanswer\tmodel\n",
            "tsv-1\t\"คอลัมน์แรก\tมีแท็บ\nและขึ้นบรรทัดใหม่\"\t\"คำตอบภาษาไทย\nครบถ้วน\"\ttyphoon-2.1\n",
            "tsv-2\tWhat does \"RFC 4180\" define?\tThe CSV format specification.\t\n",
        );
        fs::write(&tsv_path, tsv_content).unwrap();

        let stats = import_export(&paths, &tsv_path).unwrap();
        assert_eq!(stats.total_conversations, 2);
        assert_eq!(stats.imported_conversations, 2);
        assert_eq!(stats.messages_written, 4);
        assert_eq!(stats.format_detected, "imported-tsv");

        let recs1 = read_saved_messages(&paths.sessions.join("imported-tsv").join("tsv-1.jsonl"));
        assert_eq!(recs1.len(), 2);
        assert_eq!(recs1[0].text, "คอลัมน์แรก\tมีแท็บ\nและขึ้นบรรทัดใหม่");
        assert_eq!(recs1[1].text, "คำตอบภาษาไทย\nครบถ้วน");
        assert_eq!(recs1[1].model.as_deref(), Some("typhoon-2.1"));

        let recs2 = read_saved_messages(&paths.sessions.join("imported-tsv").join("tsv-2.jsonl"));
        assert_eq!(recs2.len(), 2);
        assert_eq!(recs2[0].text, "What does \"RFC 4180\" define?");
        assert_eq!(recs2[1].text, "The CSV format specification.");
        assert_eq!(recs2[1].model, None);
    }

    #[test]
    fn test_import_dpo_preference_jsonl_and_bom() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Conversational HF TRL DPO object without top-level prompt
        let conv_dpo = json!({
            "id": "dpo-conv-1",
            "chosen": [
                { "role": "user", "content": "อธิบาย DPO สั้นๆ" },
                { "role": "assistant", "content": "DPO ปรับโมเดลจากคู่คำตอบที่เลือกและไม่เลือกโดยตรงโดยไม่ต้องเทรน Reward Model แยก" }
            ],
            "rejected": [
                { "role": "user", "content": "อธิบาย DPO สั้นๆ" },
                { "role": "assistant", "content": "ไม่ทราบครับ" }
            ]
        });
        let (src, sess, msgs) = parse_web_conversation(&conv_dpo).expect("should parse chat DPO");
        assert_eq!(src, "imported-dpo");
        assert_eq!(sess, "dpo-conv-1");
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "อธิบาย DPO สั้นๆ");
        assert_eq!(msgs[1].role, "assistant");
        assert!(msgs[1].text.contains("Reward Model"));
        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[2].text, "อธิบาย DPO สั้นๆ");
        assert_eq!(msgs[3].role, "assistant");
        assert_eq!(msgs[3].text, "ไม่ทราบครับ");

        // Identical chosen and rejected should not emit duplicate turns
        let dup_dpo = json!({
            "id": "dpo-dup",
            "prompt": "2 + 2?",
            "chosen": "4",
            "rejected": "  4  "
        });
        let (_, _, dup_msgs) = parse_web_conversation(&dup_dpo).expect("should parse dup DPO");
        assert_eq!(dup_msgs.len(), 2);
        assert_eq!(dup_msgs[0].role, "user");
        assert_eq!(dup_msgs[0].text, "2 + 2?");
        assert_eq!(dup_msgs[1].role, "assistant");
        assert_eq!(dup_msgs[1].text, "4");

        // End-to-end UTF-8 BOM-prefixed DPO JSONL import
        let dpo_path = dir.path().join("prefs.jsonl");
        let dpo_content = concat!(
            "\u{feff}{\"id\":\"dpo-th-1\",\"prompt\":\"วิธีกัน data leakage ระหว่าง train กับ test?\",\"chosen\":\"แบ่ง split ที่ระดับ session ด้วย hash seed คงที่\",\"rejected\":\"แค่สุ่มสลับบรรทัดก็พอ\"}\n",
            "{\"id\":\"dpo-en-2\",\"prompt\":\"Why strip UTF-8 BOM?\",\"chosen\":\"So JSON and CSV parsers do not fail on leading EF BB BF bytes.\",\"rejected\":\"No reason.\"}\n",
        );
        fs::write(&dpo_path, dpo_content).unwrap();

        let stats = import_export(&paths, &dpo_path).unwrap();
        assert_eq!(stats.total_conversations, 2);
        assert_eq!(stats.imported_conversations, 2);
        assert_eq!(stats.messages_written, 8);
        assert_eq!(stats.format_detected, "imported-dpo");

        // Verify saved session yields both chosen and rejected TurnPairs for preference mining
        let saved = read_saved_messages(&paths.sessions.join("imported-dpo").join("dpo-th-1.jsonl"));
        assert_eq!(saved.len(), 4);
        let pairs = crate::collect::extract_pairs(&saved);
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].prompt, "วิธีกัน data leakage ระหว่าง train กับ test?");
        assert_eq!(pairs[0].answer, "แบ่ง split ที่ระดับ session ด้วย hash seed คงที่");
        assert_eq!(pairs[1].prompt, "วิธีกัน data leakage ระหว่าง train กับ test?");
        assert_eq!(pairs[1].answer, "แค่สุ่มสลับบรรทัดก็พอ");

        // Also verify UTF-8 BOM-prefixed .json array imports cleanly
        let bom_json = dir.path().join("bom.json");
        fs::write(
            &bom_json,
            "\u{feff}[{\"id\":\"bom-1\",\"prompt\":\"Hello\",\"response\":\"World\"}]",
        )
        .unwrap();
        let bom_stats = import_export(&paths, &bom_json).unwrap();
        assert_eq!(bom_stats.imported_conversations, 1);
        assert_eq!(bom_stats.format_detected, "imported-jsonl");
    }

    #[test]
    fn test_bounded_zip_reader_and_directory_rejection() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Directory path passed to import_export must fail cleanly
        let dir_err = import_export(&paths, dir.path())
            .expect_err("import_export must reject directory path");
        assert!(
            dir_err.to_string().contains("directory"),
            "unexpected error for directory path: {}",
            dir_err
        );

        // Missing path passed to import_export must fail cleanly
        let missing = dir.path().join("does-not-exist.json");
        let missing_err = import_export(&paths, &missing)
            .expect_err("import_export must reject missing file");
        assert!(
            missing_err.to_string().contains("not found"),
            "unexpected error for missing file: {}",
            missing_err
        );

        // Build a deflated ZIP entry to verify both declared-size and Read::take guards
        let zip_path = dir.path().join("bomb_test.zip");
        let payload = "A".repeat(256);
        {
            let file = File::create(&zip_path).unwrap();
            let mut writer = ZipWriter::new(file);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            writer.start_file("conversations.json", opts).unwrap();
            writer.write_all(payload.as_bytes()).unwrap();
            writer.finish().unwrap();
        }

        let file = File::open(&zip_path).unwrap();
        let mut archive = ZipArchive::new(file).unwrap();

        // Exact limit succeeds
        {
            let entry = archive.by_index(0).unwrap();
            let declared = entry.size();
            let text = read_zip_entry_bounded(entry, declared, 256, "conversations.json")
                .expect("entry at exact limit should succeed");
            assert_eq!(text.len(), 256);
        }

        // Declared size above test limit is rejected before reading
        {
            let entry = archive.by_index(0).unwrap();
            let declared = entry.size();
            let err = read_zip_entry_bounded(entry, declared, 64, "conversations.json")
                .expect_err("declared size exceeding limit must fail");
            assert!(
                err.to_string().contains("exceeding maximum allowed size"),
                "unexpected declared-size error: {}",
                err
            );
        }

        // Spoofed declared size (0) is still rejected by Read::take(limit + 1)
        {
            let entry = archive.by_index(0).unwrap();
            let err = read_zip_entry_bounded(entry, 0, 64, "conversations.json")
                .expect_err("stream exceeding limit despite spoofed declared size must fail");
            assert!(
                err.to_string().contains("exceeds maximum allowed size"),
                "unexpected bounded-read error: {}",
                err
            );
        }

        // Multi-byte UTF-8 boundary split at limit + 1 still reports size exceeded cleanly
        let thai_payload = "ก".repeat(30); // 90 UTF-8 bytes
        let utf8_err = read_bounded_utf8(thai_payload.as_bytes(), 64, "thai.json")
            .expect_err("multi-byte UTF-8 stream exceeding limit must report size error");
        assert!(
            utf8_err.to_string().contains("exceeds maximum allowed size"),
            "unexpected UTF-8 boundary error: {}",
            utf8_err
        );
    }
}
