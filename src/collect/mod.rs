pub mod agents;
pub mod claude;
pub mod codex;

use crate::config::{atomic_write, clean_name, StorePaths};
use crate::redact::{is_harness_chatter, redact};
use crate::types::{CollectStats, MessageRecord, ToolCallRecord, TurnPair};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;
use walkdir::WalkDir;

pub(crate) const MAX_JSONL_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_RETAINED_LINE_CAPACITY: usize = 64 * 1024;

pub(crate) enum BoundedLineRead {
    Eof,
    Line,
    TooLong,
}

/// Read one newline-delimited raw byte line up to `max_bytes`.
/// Oversized lines clear and shrink `buf`, draining until `\n` or EOF in bounded memory.
pub(crate) fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<BoundedLineRead> {
    buf.clear();
    let mut saw_any = false;
    let mut too_long = false;

    loop {
        let available = match reader.fill_buf() {
            Ok(chunk) => chunk,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        if available.is_empty() {
            return Ok(if !saw_any {
                BoundedLineRead::Eof
            } else if too_long {
                BoundedLineRead::TooLong
            } else {
                BoundedLineRead::Line
            });
        }
        saw_any = true;

        let (take, found_newline) = match available.iter().position(|&b| b == b'\n') {
            Some(idx) => (idx + 1, true),
            None => (available.len(), false),
        };

        if !too_long {
            if buf.len().saturating_add(take) > max_bytes {
                too_long = true;
                buf.clear();
                buf.shrink_to(MAX_RETAINED_LINE_CAPACITY);
            } else {
                buf.extend_from_slice(&available[..take]);
            }
        }

        reader.consume(take);
        if found_newline {
            return Ok(if too_long {
                BoundedLineRead::TooLong
            } else {
                BoundedLineRead::Line
            });
        }
    }
}

/// Read a session JSONL file lossily line-by-line (bounded to 16 MiB per line), stripping any
/// leading UTF-8 BOM, parsing valid `MessageRecord` lines, and cleanly skipping malformed or oversized lines.
pub fn read_jsonl_records(path: &Path) -> Vec<MessageRecord> {
    if !fs::metadata(path).is_ok_and(|m| m.is_file()) {
        return Vec::new();
    }
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut reader = BufReader::new(file);
    let mut records = Vec::new();
    let mut buf = Vec::new();

    loop {
        match read_bounded_line(&mut reader, &mut buf, MAX_JSONL_LINE_BYTES) {
            Ok(BoundedLineRead::Eof) | Err(_) => break,
            Ok(BoundedLineRead::TooLong) => continue,
            Ok(BoundedLineRead::Line) => {
                let line = String::from_utf8_lossy(&buf);
                let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(rec) = serde_json::from_str::<MessageRecord>(trimmed) {
                    records.push(rec);
                }
            }
        }
    }

    records
}

fn session_output_path(paths: &StorePaths, source: &str, session: &str) -> PathBuf {
    paths
        .sessions
        .join(clean_name(source))
        .join(format!("{}.jsonl", clean_name(session)))
}

/// Filter, redact (both message text and tool-call arguments/results), and
/// atomically write a session JSONL file under `paths.sessions/<source>/<session>.jsonl`.
/// Returns the number of messages kept.
pub fn save_session(
    paths: &StorePaths,
    source: &str,
    session: &str,
    msgs: Vec<MessageRecord>,
) -> Result<usize> {
    let mut kept = Vec::with_capacity(msgs.len());
    for m in msgs {
        if m.role != "user" && m.role != "assistant" {
            continue;
        }
        if m.text.trim().is_empty() && m.tool_calls.is_empty() {
            continue;
        }
        if m.role == "user" && is_harness_chatter(&m.text) {
            continue;
        }

        let tool_calls = m
            .tool_calls
            .into_iter()
            .map(|tc| ToolCallRecord {
                name: tc.name,
                arguments: redact(&tc.arguments),
                result: tc.result.as_deref().map(redact),
            })
            .collect();

        kept.push(MessageRecord {
            source: source.to_string(),
            session: session.to_string(),
            role: m.role,
            text: redact(&m.text),
            ts: m.ts,
            model: m.model,
            cwd: non_empty_opt(m.cwd.as_deref()),
            tool_calls,
        });
    }

    if kept.is_empty() {
        return Ok(0);
    }

    let mut out_buf = String::new();
    for rec in &kept {
        out_buf.push_str(
            &serde_json::to_string(rec).context("failed to serialize MessageRecord")?,
        );
        out_buf.push('\n');
    }

    let out = session_output_path(paths, source, session);
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    atomic_write(&out, out_buf.as_bytes())?;
    Ok(kept.len())
}

/// Append a redacted user + assistant pair to the daily MCP log file:
/// `paths.sessions/<clean_source>/mcp-YYYY-MM-DD.jsonl`.
pub fn append_log(
    paths: &StorePaths,
    source: &str,
    prompt: &str,
    response: &str,
    model: Option<&str>,
) -> Result<PathBuf> {
    let now = Utc::now();
    let clean_src = clean_name(&source.to_lowercase());
    let session_name = format!("mcp-{}", now.format("%Y-%m-%d"));
    let out = paths
        .sessions
        .join(&clean_src)
        .join(format!("{session_name}.jsonl"));

    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let ts = Some(now.to_rfc3339());
    let model_owned = model
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(String::from);

    let pair = [
        MessageRecord {
            source: clean_src.clone(),
            session: session_name.clone(),
            role: "user".to_string(),
            text: redact(prompt),
            ts: ts.clone(),
            model: model_owned.clone(),
            cwd: None,
            tool_calls: Vec::new(),
        },
        MessageRecord {
            source: clean_src,
            session: session_name,
            role: "assistant".to_string(),
            text: redact(response),
            ts,
            model: model_owned,
            cwd: None,
            tool_calls: Vec::new(),
        },
    ];

    let mut buf = String::new();
    for rec in &pair {
        buf.push_str(&serde_json::to_string(rec).context("failed to serialize log record")?);
        buf.push('\n');
    }

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out)
        .with_context(|| format!("failed to open {} for append", out.display()))?;
    file.write_all(buf.as_bytes())
        .with_context(|| format!("failed to append to {}", out.display()))?;

    Ok(out)
}

fn non_empty_opt(opt: Option<&str>) -> Option<String> {
    opt.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

#[derive(Default)]
struct TurnAccum {
    source: String,
    session: String,
    prompt: Option<String>,
    answers: Vec<String>,
    tool_calls: Vec<ToolCallRecord>,
    model: Option<String>,
    ts: Option<String>,
}

impl TurnAccum {
    fn flush(&mut self, pairs: &mut Vec<TurnPair>) {
        let has_response = !self.answers.is_empty() || !self.tool_calls.is_empty();
        if let Some(prompt) = self
            .prompt
            .take()
            .filter(|p| has_response && !p.trim().is_empty())
        {
            pairs.push(TurnPair {
                source: std::mem::take(&mut self.source),
                session: std::mem::take(&mut self.session),
                prompt,
                answer: self.answers.join("\n\n"),
                model: self.model.take(),
                ts: self.ts.take(),
                tool_calls: std::mem::take(&mut self.tool_calls),
            });
        }
        *self = Self::default();
    }
}

/// Group consecutive conversation records into `(prompt, answer)` `TurnPair`s:
/// one `user` message plus every following `assistant` message until the next `user`
/// message, joining non-empty assistant texts with `"\n\n"`, merging `tool_calls`,
/// and keeping the first non-empty `model` and `ts` strictly isolated per turn.
pub fn extract_pairs(records: &[MessageRecord]) -> Vec<TurnPair> {
    let mut pairs = Vec::new();
    let mut cur = TurnAccum::default();

    for rec in records {
        match rec.role.as_str() {
            "user" => {
                cur.flush(&mut pairs);
                cur = TurnAccum {
                    source: rec.source.clone(),
                    session: rec.session.clone(),
                    prompt: Some(rec.text.clone()),
                    answers: Vec::new(),
                    tool_calls: Vec::new(),
                    model: non_empty_opt(rec.model.as_deref()),
                    ts: non_empty_opt(rec.ts.as_deref()),
                };
            }
            "assistant" => {
                if cur.prompt.is_none() {
                    continue;
                }
                if cur.source.is_empty() {
                    cur.source.clone_from(&rec.source);
                }
                if cur.session.is_empty() {
                    cur.session.clone_from(&rec.session);
                }
                if !rec.text.trim().is_empty() {
                    cur.answers.push(rec.text.clone());
                }
                if !rec.tool_calls.is_empty() {
                    cur.tool_calls.extend_from_slice(&rec.tool_calls);
                }
                if cur.model.is_none() {
                    cur.model = non_empty_opt(rec.model.as_deref());
                }
                if cur.ts.is_none() {
                    cur.ts = non_empty_opt(rec.ts.as_deref());
                }
            }
            _ => {}
        }
    }

    cur.flush(&mut pairs);
    pairs
}

fn has_ext(path: &Path, ext: &str) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some(ext)
}

fn walk_ext(root: &Path, ext: &str) -> Vec<PathBuf> {
    if !root.is_dir() {
        return Vec::new();
    }
    WalkDir::new(root)
        .into_iter()
        .filter_map(Result::ok)
        .map(walkdir::DirEntry::into_path)
        .filter(|p| p.is_file() && has_ext(p, ext))
        .collect()
}

fn discover_gemini(home: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let tmp_dir = home.join(".gemini").join("tmp");
    let Ok(entries) = fs::read_dir(&tmp_dir) else {
        return files;
    };
    for entry in entries.flatten() {
        let chats_dir = entry.path().join("chats");
        let Ok(chat_entries) = fs::read_dir(&chats_dir) else {
            continue;
        };
        for chat in chat_entries.flatten() {
            let p = chat.path();
            if p.is_file() && has_ext(&p, "jsonl") {
                files.push(p);
            }
        }
    }
    files
}

fn discover_antigravity_brain_root(root: &Path, prefer_compact: bool, out: &mut Vec<PathBuf>) {
    if !root.is_dir() {
        return;
    }
    for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
        if !entry.file_type().is_dir() {
            continue;
        }
        if entry.file_name().to_str() != Some("logs") {
            continue;
        }
        let logs_dir = entry.path();
        let parent_is_sysgen = logs_dir
            .parent()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
            == Some(".system_generated");
        if !parent_is_sysgen {
            continue;
        }

        let (primary, fallback) = if prefer_compact {
            ("transcript.jsonl", "transcript_full.jsonl")
        } else {
            ("transcript_full.jsonl", "transcript.jsonl")
        };

        let primary_path = logs_dir.join(primary);
        if primary_path.is_file() {
            out.push(primary_path);
        } else {
            let fallback_path = logs_dir.join(fallback);
            if fallback_path.is_file() {
                out.push(fallback_path);
            }
        }
    }
}

/// Discover Antigravity IDE (`~/.gemini/antigravity/brain/...`) and Antigravity Cloud / Jetski
/// (`~/.gemini/jetski/brain/**/.system_generated/logs/transcript.jsonl`, falling back to
/// `transcript_full.jsonl` only when `transcript.jsonl` is absent in the same log directory).
pub fn discover_antigravity(home: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let legacy_brain = home.join(".gemini").join("antigravity").join("brain");
    discover_antigravity_brain_root(&legacy_brain, false, &mut files);

    let jetski_brain = home.join(".gemini").join("jetski").join("brain");
    discover_antigravity_brain_root(&jetski_brain, true, &mut files);

    files.sort();
    files.dedup();
    files
}

fn discover_opencode(home: &Path) -> Vec<PathBuf> {
    let mut files = walk_ext(
        &home
            .join(".local")
            .join("share")
            .join("opencode")
            .join("storage"),
        "json",
    );
    files.extend(walk_ext(&home.join(".opencode"), "jsonl"));
    files
}

fn session_id_from_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_string()
}

fn is_valid_antigravity_conv_id(candidate: &str) -> bool {
    let trimmed = candidate.trim();
    !trimmed.is_empty()
        && !matches!(
            trimmed,
            "logs" | ".system_generated" | "brain" | "jetski" | "antigravity" | ".gemini"
        )
}

/// Extract the clean conversation ID (`<conv_id>`, parent of `.system_generated`) from either
/// legacy Antigravity (`.../.gemini/antigravity/brain/<conv_id>/.system_generated/logs/...`)
/// or nested Jetski Cloud (`.../.gemini/jetski/brain/v1/default/<env>/<conv_id>/.system_generated/logs/...`)
/// transcript paths without colliding with `"logs"` or `".system_generated"`.
pub fn session_id_antigravity(path: &Path) -> String {
    for ancestor in path.ancestors() {
        if ancestor.file_name().and_then(|s| s.to_str()) == Some(".system_generated") {
            if let Some(conv_id) = ancestor
                .parent()
                .and_then(Path::file_name)
                .and_then(|s| s.to_str())
                .filter(|s| is_valid_antigravity_conv_id(s))
            {
                return conv_id.trim().to_string();
            }
            return "unknown".to_string();
        }
    }

    path.ancestors()
        .nth(3)
        .and_then(Path::file_name)
        .and_then(|s| s.to_str())
        .filter(|s| is_valid_antigravity_conv_id(s))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn classify_antigravity_role(raw: &str) -> Option<&'static str> {
    let upper = raw.trim().to_ascii_uppercase();
    if upper == "USER" || upper == "HUMAN" || upper.starts_with("USER_") {
        Some("user")
    } else if upper == "MODEL"
        || upper == "ASSISTANT"
        || upper.starts_with("MODEL_")
        || upper.starts_with("ASSISTANT_")
    {
        Some("assistant")
    } else {
        None
    }
}

fn extract_ag_role(obj: &serde_json::Map<String, serde_json::Value>) -> Option<&'static str> {
    for key in ["source", "role", "author", "sender", "type"] {
        if let Some(raw) = obj.get(key).and_then(serde_json::Value::as_str) {
            if let Some(role) = classify_antigravity_role(raw) {
                return Some(role);
            }
        }
    }
    None
}

fn extract_ag_ts(obj: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    for key in ["created_at", "timestamp", "createdAt", "ts"] {
        if let Some(val) = obj.get(key) {
            match val {
                serde_json::Value::String(s) if !s.trim().is_empty() => return Some(s.clone()),
                serde_json::Value::Number(n) => return Some(n.to_string()),
                _ => {}
            }
        }
    }
    None
}

fn extract_ag_model(obj: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    if let Some(val) = obj.get("model") {
        if let Some(s) = val
            .as_str()
            .filter(|s| !s.trim().is_empty())
        {
            return Some(s.to_string());
        }
        if let Some(map) = val.as_object() {
            for k in ["id", "modelID", "model_id", "name", "modelName"] {
                if let Some(s) = map.get(k).and_then(serde_json::Value::as_str) {
                    if !s.trim().is_empty() {
                        return Some(s.to_string());
                    }
                }
            }
        }
    }
    for k in ["modelID", "model_id", "modelType"] {
        if let Some(s) = obj.get(k).and_then(serde_json::Value::as_str) {
            if !s.trim().is_empty() {
                return Some(s.to_string());
            }
        }
    }
    obj.get("modelInfo")
        .and_then(serde_json::Value::as_object)
        .and_then(|info| info.get("modelName"))
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned)
}

fn extract_ag_cwd(obj: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    const KEYS: &[&str] = &[
        "cwd",
        "projectRoot",
        "project_root",
        "workspacePath",
        "workspace_path",
        "workingDirectory",
        "working_directory",
        "workspaceDirectory",
        "workspace_directory",
        "workspaceFolder",
        "workspace_folder",
    ];
    for key in KEYS {
        if let Some(s) = non_empty_opt(obj.get(*key).and_then(serde_json::Value::as_str)) {
            return Some(s);
        }
    }
    for container in ["metadata", "context", "session", "workspace"] {
        if let Some(nested) = obj.get(container).and_then(serde_json::Value::as_object) {
            for key in KEYS {
                if let Some(s) = non_empty_opt(nested.get(*key).and_then(serde_json::Value::as_str))
                {
                    return Some(s);
                }
            }
            if container == "workspace" {
                for key in ["path", "root", "folder"] {
                    if let Some(s) =
                        non_empty_opt(nested.get(key).and_then(serde_json::Value::as_str))
                    {
                        return Some(s);
                    }
                }
            }
        }
    }
    None
}

fn serialize_json_arg(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => String::new(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn extract_ag_tool_call_from_obj(
    item: &serde_json::Map<String, serde_json::Value>,
) -> Option<ToolCallRecord> {
    if let Some(fc) = item
        .get("functionCall")
        .or_else(|| item.get("function_call"))
        .or_else(|| item.get("function"))
        .and_then(serde_json::Value::as_object)
    {
        let name = fc
            .get("name")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        let arguments = fc
            .get("args")
            .or_else(|| fc.get("arguments"))
            .or_else(|| fc.get("input"))
            .map(serialize_json_arg)
            .unwrap_or_default();
        return Some(ToolCallRecord {
            name: name.to_string(),
            arguments,
            result: None,
        });
    }

    let name = item
        .get("name")
        .or_else(|| item.get("tool_name"))
        .or_else(|| item.get("toolName"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let arguments = item
        .get("arguments")
        .or_else(|| item.get("args"))
        .or_else(|| item.get("input"))
        .or_else(|| item.get("parameters"))
        .map(serialize_json_arg)
        .unwrap_or_default();
    let result = item
        .get("result")
        .or_else(|| item.get("output"))
        .map(serialize_json_arg)
        .filter(|s| !s.trim().is_empty());

    Some(ToolCallRecord {
        name: name.to_string(),
        arguments,
        result,
    })
}

fn collect_ag_tool_calls(
    obj: &serde_json::Map<String, serde_json::Value>,
    out: &mut Vec<ToolCallRecord>,
) {
    for key in ["tool_calls", "toolCalls"] {
        if let Some(arr) = obj.get(key).and_then(serde_json::Value::as_array) {
            for item in arr.iter().filter_map(serde_json::Value::as_object) {
                if let Some(tc) = extract_ag_tool_call_from_obj(item) {
                    out.push(tc);
                }
            }
        }
    }
    for key in ["content", "parts", "blocks"] {
        if let Some(arr) = obj.get(key).and_then(serde_json::Value::as_array) {
            for item in arr.iter().filter_map(serde_json::Value::as_object) {
                let block_type = item
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase());
                let is_call = matches!(
                    block_type.as_deref(),
                    Some("tool_use" | "tool_call" | "function_call")
                ) || item.contains_key("functionCall")
                    || item.contains_key("function_call");
                if is_call {
                    if let Some(tc) = extract_ag_tool_call_from_obj(item) {
                        out.push(tc);
                    }
                }
            }
        }
    }
}

fn extract_ag_text(obj: &serde_json::Map<String, serde_json::Value>) -> String {
    for key in ["content", "parts", "blocks", "text", "body"] {
        if let Some(val) = obj.get(key) {
            let candidate = agents::extract_plain_text(val);
            if !candidate.trim().is_empty() {
                return candidate;
            }
        }
    }
    String::new()
}

/// Parse Antigravity IDE and Antigravity Cloud / Jetski transcript JSONL files cleanly,
/// supporting both legacy `{"source": "USER_EXPLICIT"|"MODEL", "content": ...}` lines and
/// Jetski `{"role": ..., "content": ...}`, nested `{"message": {...}}`, and tool-call entries.
pub fn parse_antigravity_transcript(path: &Path, session_id: &str) -> Vec<MessageRecord> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut records = Vec::new();
    let mut active_cwd: Option<String> = None;
    let mut first_cwd: Option<String> = None;

    loop {
        match read_bounded_line(&mut reader, &mut buf, MAX_JSONL_LINE_BYTES) {
            Ok(BoundedLineRead::Eof) | Err(_) => break,
            Ok(BoundedLineRead::TooLong) => continue,
            Ok(BoundedLineRead::Line) => {
                let line = String::from_utf8_lossy(&buf);
                let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(serde_json::Value::Object(obj)) = serde_json::from_str(trimmed) else {
                    continue;
                };

                if let Some(cwd) = extract_ag_cwd(&obj) {
                    if first_cwd.is_none() {
                        first_cwd = Some(cwd.clone());
                    }
                    active_cwd = Some(cwd);
                }

                let inner = obj.get("message").and_then(serde_json::Value::as_object);
                if let Some(msg_obj) = inner {
                    if let Some(cwd) = extract_ag_cwd(msg_obj) {
                        if first_cwd.is_none() {
                            first_cwd = Some(cwd.clone());
                        }
                        active_cwd = Some(cwd);
                    }
                }

                let target = inner.unwrap_or(&obj);
                let role = extract_ag_role(target).or_else(|| extract_ag_role(&obj));

                let Some(role) = role else {
                    // Handle standalone Jetski tool-call events without an explicit role wrapper.
                    let event_type = obj
                        .get("type")
                        .and_then(serde_json::Value::as_str)
                        .map(|s| s.trim().to_ascii_lowercase());
                    if matches!(
                        event_type.as_deref(),
                        Some("tool_use" | "tool_call" | "function_call")
                    ) {
                        if let Some(tc) = extract_ag_tool_call_from_obj(&obj) {
                            records.push(MessageRecord {
                                source: "antigravity".to_string(),
                                session: session_id.to_string(),
                                role: "assistant".to_string(),
                                text: String::new(),
                                ts: extract_ag_ts(&obj),
                                model: extract_ag_model(&obj),
                                cwd: active_cwd.clone(),
                                tool_calls: vec![tc],
                            });
                        }
                    }
                    continue;
                };

                let mut text = extract_ag_text(target);
                if text.trim().is_empty() && inner.is_some() {
                    text = extract_ag_text(&obj);
                }

                let mut tool_calls = Vec::new();
                if role == "assistant" {
                    collect_ag_tool_calls(target, &mut tool_calls);
                    if tool_calls.is_empty() && inner.is_some() {
                        collect_ag_tool_calls(&obj, &mut tool_calls);
                    }
                }

                if text.trim().is_empty() && tool_calls.is_empty() {
                    continue;
                }

                records.push(MessageRecord {
                    source: "antigravity".to_string(),
                    session: session_id.to_string(),
                    role: role.to_string(),
                    text,
                    ts: extract_ag_ts(target).or_else(|| extract_ag_ts(&obj)),
                    model: extract_ag_model(target).or_else(|| extract_ag_model(&obj)),
                    cwd: active_cwd.clone(),
                    tool_calls,
                });
            }
        }
    }

    // Propagate session CWD to leading records that preceded the first observed CWD.
    let mut propagated = first_cwd.or_else(|| {
        records
            .iter()
            .find_map(|r| non_empty_opt(r.cwd.as_deref()))
    });
    for rec in &mut records {
        if let Some(cwd) = non_empty_opt(rec.cwd.as_deref()) {
            rec.cwd = Some(cwd.clone());
            propagated = Some(cwd);
        } else {
            rec.cwd.clone_from(&propagated);
        }
    }

    records
}

type ParserFn = fn(&Path, &str) -> Vec<MessageRecord>;
type SessionIdFn = fn(&Path) -> String;

struct SourceSpec {
    name: &'static str,
    files: Vec<PathBuf>,
    parser: ParserFn,
    session_id: SessionIdFn,
}

fn expand_tilde_path(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    let trimmed = raw.trim();
    if trimmed == "~" {
        return dirs::home_dir().unwrap_or_else(|| PathBuf::from(trimmed));
    }
    if let Some((home, rest)) = trimmed
        .strip_prefix("~/")
        .or_else(|| trimmed.strip_prefix("~\\"))
        .and_then(|rest| dirs::home_dir().map(|home| (home, rest)))
    {
        return home.join(rest);
    }
    PathBuf::from(trimmed)
}

fn normalize_path_for_exclude(path: &Path) -> PathBuf {
    let expanded = expand_tilde_path(path);
    let mut normalized = PathBuf::new();
    let mut has_root = false;
    let mut normal_depth = 0usize;

    for comp in expanded.components() {
        match comp {
            Component::Prefix(p) => {
                if cfg!(any(target_os = "macos", target_os = "windows")) {
                    normalized.push(p.as_os_str().to_string_lossy().to_lowercase());
                } else {
                    normalized.push(p.as_os_str());
                }
            }
            Component::RootDir => {
                normalized.push(comp.as_os_str());
                has_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if normal_depth > 0 {
                    normalized.pop();
                    normal_depth -= 1;
                } else if !has_root {
                    normalized.push(comp.as_os_str());
                }
            }
            Component::Normal(seg) => {
                if cfg!(any(target_os = "macos", target_os = "windows")) {
                    normalized.push(seg.to_string_lossy().to_lowercase());
                } else {
                    normalized.push(seg);
                }
                normal_depth += 1;
            }
        }
    }

    // Normalize macOS /private/{var,tmp,etc} aliases so /var <-> /private/var match consistently.
    for (private_prefix, canonical_prefix) in [
        ("/private/var", "/var"),
        ("/private/tmp", "/tmp"),
        ("/private/etc", "/etc"),
    ] {
        if let Ok(rest) = normalized.strip_prefix(private_prefix) {
            let canonical = Path::new(canonical_prefix);
            return if rest.as_os_str().is_empty() {
                canonical.to_path_buf()
            } else {
                canonical.join(rest)
            };
        }
    }

    normalized
}

fn push_excluded_folder(out: &mut Vec<PathBuf>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let path = expand_tilde_path(Path::new(trimmed));
    if !path.as_os_str().is_empty() && !out.contains(&path) {
        out.push(path);
    }
}

fn load_exclude_json_folders(path: &Path, out: &mut Vec<PathBuf>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    let trimmed = raw.trim_start_matches('\u{feff}');
    let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return;
    };
    let Some(arr) = val.get("folders").and_then(serde_json::Value::as_array) else {
        return;
    };
    for item in arr {
        if let Some(s) = item.as_str() {
            push_excluded_folder(out, s);
        }
    }
}

fn load_exclude_txt_folders(path: &Path, out: &mut Vec<PathBuf>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    for line in raw.trim_start_matches('\u{feff}').lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        push_excluded_folder(out, trimmed);
    }
}

/// Load excluded folder paths for collection from `<paths.brain>/exclude.json`
/// (`{"folders": [...]}`) and `<paths.root>/exclude.txt` (newline-delimited).
/// Missing or malformed files degrade gracefully to an empty list.
pub fn load_excluded_folders_for_collect(paths: &StorePaths) -> Vec<PathBuf> {
    let mut folders = Vec::new();
    load_exclude_json_folders(&paths.brain.join("exclude.json"), &mut folders);
    load_exclude_txt_folders(&paths.root.join("exclude.txt"), &mut folders);
    folders
}

/// Return `true` when `cwd` is equal to or nested inside any folder in `excluded`.
///
/// Uses component-wise `Path::starts_with` after lexical normalization, macOS
/// `/var` <-> `/private/var` canonicalization, and case-insensitive folding on
/// macOS and Windows, so `/work/app` excludes `/work/app/sub` but not `/work/app2`.
pub fn is_cwd_excluded(cwd: &str, excluded: &[PathBuf]) -> bool {
    let trimmed = cwd.trim();
    if trimmed.is_empty() || excluded.is_empty() {
        return false;
    }
    let cwd_norm = normalize_path_for_exclude(Path::new(trimmed));
    if cwd_norm.as_os_str().is_empty() {
        return false;
    }
    excluded.iter().any(|folder| {
        let ex_norm = normalize_path_for_exclude(folder);
        !ex_norm.as_os_str().is_empty() && cwd_norm.starts_with(&ex_norm)
    })
}

fn filter_excluded_messages(
    msgs: Vec<MessageRecord>,
    excluded: &[PathBuf],
) -> Vec<MessageRecord> {
    if excluded.is_empty() {
        return msgs;
    }

    let mut active_cwd = msgs
        .iter()
        .find_map(|m| non_empty_opt(m.cwd.as_deref()));

    let mut kept = Vec::with_capacity(msgs.len());
    for msg in msgs {
        if let Some(cwd) = non_empty_opt(msg.cwd.as_deref()) {
            active_cwd = Some(cwd);
        }
        if active_cwd
            .as_deref()
            .is_some_and(|cwd| is_cwd_excluded(cwd, excluded))
        {
            continue;
        }
        kept.push(msg);
    }
    kept
}

fn collect_source(paths: &StorePaths, spec: SourceSpec, excluded: &[PathBuf]) -> CollectStats {
    let SourceSpec {
        name: source,
        mut files,
        parser,
        session_id: session_fn,
    } = spec;
    files.sort();
    files.dedup();
    let sessions_found = files.len();

    let (sessions_updated, messages_written) = files
        .par_iter()
        .map(|src| {
            let meta = match fs::metadata(src) {
                Ok(m) if m.is_file() => m,
                Ok(_) => return (0usize, 0usize),
                Err(err) => {
                    eprintln!("  skip {}: {err}", src.display());
                    return (0usize, 0usize);
                }
            };

            let session = session_fn(src);
            let out = session_output_path(paths, source, &session);
            let src_mtime = meta.modified().ok();
            let is_up_to_date = src_mtime.is_some_and(|src_mt| {
                fs::metadata(&out)
                    .and_then(|m| m.modified())
                    .is_ok_and(|out_mt| out_mt >= src_mt)
            });
            if is_up_to_date {
                return (0usize, 0usize);
            }

            if let Err(err) = File::open(src) {
                eprintln!("  skip {}: {err}", src.display());
                return (0usize, 0usize);
            }

            let msgs = filter_excluded_messages(parser(src, &session), excluded);
            if msgs.is_empty() {
                return (0usize, 0usize);
            }
            match save_session(paths, source, &session, msgs) {
                Ok(n) if n > 0 => {
                    if let Some(src_mt) = src_mtime {
                        let _ = OpenOptions::new()
                            .write(true)
                            .open(&out)
                            .and_then(|f| f.set_modified(src_mt));
                    }
                    (1usize, n)
                }
                Ok(_) => (0usize, 0usize),
                Err(err) => {
                    eprintln!("  skip {}: {err}", src.display());
                    (0usize, 0usize)
                }
            }
        })
        .reduce(|| (0usize, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));

    CollectStats {
        source: source.to_string(),
        sessions_found,
        sessions_updated,
        messages_written,
    }
}

/// Discover and incrementally collect local AI coding agent transcripts under `home`
/// (defaulting to `dirs::home_dir()`) into `paths.sessions`, using Rayon parallelism
/// per source and skipping files whose stored copy already has `mtime >= source_mtime`.
pub fn collect_all(paths: &StorePaths, home_override: Option<&Path>) -> Result<Vec<CollectStats>> {
    fs::create_dir_all(&paths.sessions).with_context(|| {
        format!(
            "failed to create sessions directory {}",
            paths.sessions.display()
        )
    })?;

    let home = home_override
        .map(Path::to_path_buf)
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    let excluded = load_excluded_folders_for_collect(paths);

    let sources = [
        SourceSpec {
            name: "claude-code",
            files: walk_ext(&home.join(".claude").join("projects"), "jsonl"),
            parser: claude::parse_claude_file,
            session_id: session_id_from_stem,
        },
        SourceSpec {
            name: "codex",
            files: walk_ext(&home.join(".codex").join("sessions"), "jsonl"),
            parser: codex::parse_codex_file,
            session_id: session_id_from_stem,
        },
        SourceSpec {
            name: "gemini",
            files: discover_gemini(&home),
            parser: agents::parse_gemini_file,
            session_id: session_id_from_stem,
        },
        SourceSpec {
            name: "antigravity",
            files: discover_antigravity(&home),
            parser: parse_antigravity_transcript,
            session_id: session_id_antigravity,
        },
        SourceSpec {
            name: "opencode",
            files: discover_opencode(&home),
            parser: agents::parse_opencode_file,
            session_id: session_id_from_stem,
        },
        SourceSpec {
            name: "cursor",
            files: walk_ext(&home.join(".cursor").join("chats"), "json"),
            parser: agents::parse_cursor_file,
            session_id: session_id_from_stem,
        },
    ];

    Ok(sources
        .into_iter()
        .map(|spec| collect_source(paths, spec, &excluded))
        .collect())
}

fn is_session_jsonl(path: &Path) -> bool {
    path.is_file()
        && has_ext(path, "jsonl")
        && !path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with('.'))
}

fn session_source_name<'a>(sessions_root: &Path, path: &'a Path) -> Option<Cow<'a, str>> {
    let rel = path.strip_prefix(sessions_root).ok()?;
    let mut comps = rel.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(dir)), Some(_)) => {
            let name = dir.to_string_lossy();
            if name.starts_with('.') {
                return None;
            }
            Some(name)
        }
        (Some(Component::Normal(_)), None) => Some(Cow::Borrowed("unknown")),
        _ => None,
    }
}

/// List all stored session `.jsonl` files under `paths.sessions`, sorted by mtime descending.
pub fn list_session_files(paths: &StorePaths) -> Vec<PathBuf> {
    if !paths.sessions.is_dir() {
        return Vec::new();
    }
    let mut entries: Vec<(SystemTime, PathBuf)> = WalkDir::new(&paths.sessions)
        .min_depth(1)
        .max_depth(2)
        .into_iter()
        .filter_map(Result::ok)
        .map(walkdir::DirEntry::into_path)
        .filter(|p| is_session_jsonl(p))
        .map(|p| {
            let mtime = fs::metadata(&p)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            (mtime, p)
        })
        .collect();

    entries.sort_by(|(mt_a, p_a), (mt_b, p_b)| mt_b.cmp(mt_a).then_with(|| p_a.cmp(p_b)));
    entries.into_iter().map(|(_, p)| p).collect()
}

/// Scan `paths.sessions` and return sorted `(source_name, session_file_count)` pairs
/// across all collected AI sources with at least one `.jsonl` session file.
pub fn list_collected_sources(paths: &StorePaths) -> Vec<(String, usize)> {
    if !paths.sessions.is_dir() {
        return Vec::new();
    }

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for entry in WalkDir::new(&paths.sessions)
        .min_depth(1)
        .max_depth(2)
        .into_iter()
        .filter_map(Result::ok)
    {
        let path = entry.path();
        if !is_session_jsonl(path) {
            continue;
        }
        if let Some(source) = session_source_name(&paths.sessions, path) {
            *counts.entry(source.into_owned()).or_insert(0) += 1;
        }
    }

    counts.into_iter().collect()
}

/// Return the newest RFC-3339 (UTC) modification timestamp across all stored session
/// `.jsonl` files under `paths.sessions`, or `None` if no session files exist.
pub fn latest_session_mtime_rfc3339(paths: &StorePaths) -> Option<String> {
    if !paths.sessions.is_dir() {
        return None;
    }

    let newest = WalkDir::new(&paths.sessions)
        .min_depth(1)
        .max_depth(2)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| {
            let p = e.path();
            is_session_jsonl(p) && session_source_name(&paths.sessions, p).is_some()
        })
        .filter_map(|e| fs::metadata(e.path()).and_then(|m| m.modified()).ok())
        .max()?;

    Some(DateTime::<Utc>::from(newest).to_rfc3339())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::Duration;
    use tempfile::tempdir;

    fn make_msg(role: &str, text: &str) -> MessageRecord {
        MessageRecord {
            source: "test".to_string(),
            session: "s1".to_string(),
            role: role.to_string(),
            text: text.to_string(),
            ts: None,
            model: None,
            cwd: None,
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn test_save_session_redacts_drops_harness_and_blocks_traversal() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let msgs = vec![
            MessageRecord {
                source: "raw".to_string(),
                session: "raw".to_string(),
                role: "system".to_string(),
                text: "system prompt should drop".to_string(),
                ts: None,
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            make_msg("user", "<system-reminder>harness noise</system-reminder>"),
            make_msg("user", "   \n\t  "),
            make_msg(
                "user",
                concat!("Check key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456 and <div>html ok</div>"),
            ),
            MessageRecord {
                source: "raw".to_string(),
                session: "raw".to_string(),
                role: "assistant".to_string(),
                text: String::new(),
                ts: Some("2026-06-01T00:00:00Z".to_string()),
                model: Some("claude-sonnet-4-6".to_string()),
                cwd: Some("/work".to_string()),
                tool_calls: vec![ToolCallRecord {
                    name: "Bash".to_string(),
                    arguments: concat!(r#"{"token":"ghp"#, r#"_1234567890abcdefghijklmnopqrstuvwxyz"}"#).to_string(),
                    result: Some(
                        concat!("Authorization: Bearer abcdefghij0123456789._~+/- and AK", "IAIOSFODNN7EXAMPLE")
                            .to_string(),
                    ),
                }],
            },
        ];

        let count = save_session(&paths, "../../evil-src", "../escape-sess", msgs).unwrap();
        assert_eq!(count, 2);

        let expected = paths
            .sessions
            .join("evil-src")
            .join("escape-sess.jsonl");
        assert!(expected.is_file());
        assert!(expected.starts_with(&paths.sessions));

        // Append corrupted line and invalid UTF-8 bytes to verify read_jsonl_records resilience.
        {
            let mut f = OpenOptions::new().append(true).open(&expected).unwrap();
            f.write_all(b"not valid json\n\xff\xfe bad utf8\n").unwrap();
        }

        let loaded = read_jsonl_records(&expected);
        assert_eq!(loaded.len(), 2);

        assert_eq!(loaded[0].role, "user");
        assert_eq!(
            loaded[0].text,
            "Check key [REDACTED] and <div>html ok</div>"
        );
        assert!(!loaded[0].text.contains("sk-proj-"));

        assert_eq!(loaded[1].role, "assistant");
        assert_eq!(loaded[1].text, "");
        assert_eq!(loaded[1].tool_calls.len(), 1);
        assert_eq!(loaded[1].tool_calls[0].arguments, r#"{"token":"[REDACTED]"}"#);
        assert_eq!(
            loaded[1].tool_calls[0].result.as_deref(),
            Some("Authorization: Bearer [REDACTED] and [REDACTED]")
        );
    }

    #[test]
    fn test_extract_pairs_groups_turns_and_merges_tool_calls() {
        let records = vec![
            // Leading orphan assistant must be skipped
            make_msg("assistant", "orphan"),
            // Unanswered user followed by another user must be skipped
            make_msg("user", "unanswered"),
            // Multi-assistant turn with tool calls and metadata spread across messages
            MessageRecord {
                source: "claude-code".to_string(),
                session: "s1".to_string(),
                role: "user".to_string(),
                text: "ช่วยตรวจโค้ดให้หน่อย".to_string(),
                ts: Some("t1".to_string()),
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: "s1".to_string(),
                role: "assistant".to_string(),
                text: String::new(),
                ts: Some("t2".to_string()),
                model: Some("model-first".to_string()),
                cwd: None,
                tool_calls: vec![ToolCallRecord {
                    name: "Read".to_string(),
                    arguments: r#"{"path":"src/lib.rs"}"#.to_string(),
                    result: Some("ok".to_string()),
                }],
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: "s1".to_string(),
                role: "assistant".to_string(),
                text: "ส่วนแรกครับ".to_string(),
                ts: Some("t3".to_string()),
                model: Some("model-second".to_string()),
                cwd: None,
                tool_calls: vec![ToolCallRecord {
                    name: "Bash".to_string(),
                    arguments: r#"{"cmd":"cargo test"}"#.to_string(),
                    result: None,
                }],
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: "s1".to_string(),
                role: "assistant".to_string(),
                text: "ส่วนที่สองครับ".to_string(),
                ts: None,
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            // Tool-call-only turn (no assistant prose)
            make_msg("user", "run check"),
            MessageRecord {
                source: "test".to_string(),
                session: "s1".to_string(),
                role: "assistant".to_string(),
                text: String::new(),
                ts: Some("t4".to_string()),
                model: Some("m2".to_string()),
                cwd: None,
                tool_calls: vec![ToolCallRecord {
                    name: "Check".to_string(),
                    arguments: "{}".to_string(),
                    result: Some("pass".to_string()),
                }],
            },
            // Trailing unanswered user must not produce a pair
            make_msg("user", "trailing"),
        ];

        let pairs = extract_pairs(&records);
        assert_eq!(pairs.len(), 2);

        assert_eq!(pairs[0].source, "claude-code");
        assert_eq!(pairs[0].session, "s1");
        assert_eq!(pairs[0].prompt, "ช่วยตรวจโค้ดให้หน่อย");
        assert_eq!(pairs[0].answer, "ส่วนแรกครับ\n\nส่วนที่สองครับ");
        assert_eq!(pairs[0].model.as_deref(), Some("model-first"));
        assert_eq!(pairs[0].ts.as_deref(), Some("t1"));
        assert_eq!(pairs[0].tool_calls.len(), 2);
        assert_eq!(pairs[0].tool_calls[0].name, "Read");
        assert_eq!(pairs[0].tool_calls[1].name, "Bash");

        assert_eq!(pairs[1].prompt, "run check");
        assert_eq!(pairs[1].answer, "");
        assert_eq!(pairs[1].model.as_deref(), Some("m2"));
        assert_eq!(pairs[1].ts.as_deref(), Some("t4"));
        assert_eq!(pairs[1].tool_calls.len(), 1);
    }

    #[test]
    fn test_append_log_redacts_and_appends_daily_file() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let p1 = append_log(
            &paths,
            "../Grok",
            concat!("use key sk-", "123456789012345678901234"),
            concat!("ok hf", "_abcdefghijklmnopqrstuvwxyz1234"),
            Some("grok-3"),
        )
        .unwrap();
        let p2 = append_log(&paths, "GROK", "second prompt", "second reply", None).unwrap();

        assert_eq!(p1, p2);
        assert!(p1.starts_with(paths.sessions.join("grok")));
        assert!(p1
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap()
            .starts_with("mcp-"));

        let recs = read_jsonl_records(&p1);
        assert_eq!(recs.len(), 4);
        assert_eq!(recs[0].source, "grok");
        assert_eq!(recs[0].role, "user");
        assert_eq!(recs[0].text, "use key [REDACTED]");
        assert_eq!(recs[0].model.as_deref(), Some("grok-3"));
        assert!(recs[0].ts.is_some());

        assert_eq!(recs[1].role, "assistant");
        assert_eq!(recs[1].text, "ok [REDACTED]");

        assert_eq!(recs[2].text, "second prompt");
        assert_eq!(recs[3].text, "second reply");
        assert_eq!(recs[3].model, None);
    }

    #[test]
    fn test_save_session_and_append_log_create_dirs_and_handle_empty_inputs() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("fresh-store"));

        assert_eq!(save_session(&paths, "", "   ", Vec::new()).unwrap(), 0);
        assert_eq!(
            save_session(
                &paths,
                "   ",
                "",
                vec![make_msg("user", "   \n\t "), make_msg("", "hello")],
            )
            .unwrap(),
            0
        );
        assert!(!paths.sessions.exists());

        let count = save_session(&paths, "   ", "", vec![make_msg("user", "hi")]).unwrap();
        assert_eq!(count, 1);
        assert!(paths.sessions.join("unknown").join("unknown.jsonl").is_file());

        let log_paths = StorePaths::from_root(dir.path().join("fresh-log-store"));
        let log_file = append_log(&log_paths, "   ", "", "   ", Some("   ")).unwrap();
        assert!(log_file.is_file());
        assert!(log_file.starts_with(log_paths.sessions.join("unknown")));
        let recs = read_jsonl_records(&log_file);
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].source, "unknown");
        assert_eq!(recs[0].text, "");
        assert_eq!(recs[0].model, None);
        assert_eq!(recs[1].text, "   ");
        assert_eq!(recs[1].model, None);
    }

    fn set_mtime(path: &Path, t: SystemTime) {
        let f = OpenOptions::new().write(true).open(path).unwrap();
        f.set_modified(t).unwrap();
    }

    #[test]
    fn test_collect_all_incremental_mtime_skip_and_list_order() {
        let dir = tempdir().unwrap();
        let fake_home = dir.path().join("home");
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let base_time = SystemTime::now() - Duration::from_secs(3600);

        // 1. Claude Code
        let claude_file = fake_home.join(".claude/projects/p1/claude-s1.jsonl");
        fs::create_dir_all(claude_file.parent().unwrap()).unwrap();
        fs::write(
            &claude_file,
            format!(
                "{}\n{}\n",
                json!({"type":"user","timestamp":"t1","message":{"role":"user","content":"hello claude"}}),
                json!({"type":"assistant","message":{"role":"assistant","model":"claude-sonnet","content":"hi from claude"}}),
            ),
        )
        .unwrap();
        set_mtime(&claude_file, base_time + Duration::from_secs(10));

        // 2. Codex
        let codex_file = fake_home.join(".codex/sessions/2026/06/codex-s1.jsonl");
        fs::create_dir_all(codex_file.parent().unwrap()).unwrap();
        fs::write(
            &codex_file,
            format!(
                "{}\n{}\n",
                json!({"type":"response_item","payload":{"type":"message","role":"user","content":"q codex"}}),
                json!({"type":"response_item","payload":{"type":"message","role":"assistant","content":"a codex"}}),
            ),
        )
        .unwrap();
        set_mtime(&codex_file, base_time + Duration::from_secs(20));

        // 3. Gemini
        let gemini_file = fake_home.join(".gemini/tmp/hash1/chats/gem-s1.jsonl");
        fs::create_dir_all(gemini_file.parent().unwrap()).unwrap();
        fs::write(
            &gemini_file,
            format!(
                "{}\n{}\n",
                json!({"type":"user","content":"q gemini"}),
                json!({"type":"gemini","content":"a gemini"}),
            ),
        )
        .unwrap();
        set_mtime(&gemini_file, base_time + Duration::from_secs(30));

        // 4. Antigravity (session = parent[2] = conv-42)
        let ag_file = fake_home
            .join(".gemini/antigravity/brain/conv-42/.system_generated/logs/transcript_full.jsonl");
        fs::create_dir_all(ag_file.parent().unwrap()).unwrap();
        fs::write(
            &ag_file,
            format!(
                "{}\n{}\n",
                json!({"source":"USER_EXPLICIT","content":"q ag"}),
                json!({"source":"MODEL","content":"a ag"}),
            ),
        )
        .unwrap();
        set_mtime(&ag_file, base_time + Duration::from_secs(60));

        // 5. OpenCode (both .local/share/opencode/storage/**/*.json and .opencode/**/*.jsonl)
        let oc_json = fake_home.join(".local/share/opencode/storage/oc-a.json");
        fs::create_dir_all(oc_json.parent().unwrap()).unwrap();
        fs::write(
            &oc_json,
            json!({"messages":[{"role":"user","content":"q oc1"},{"role":"assistant","content":"a oc1"}]}).to_string(),
        )
        .unwrap();
        set_mtime(&oc_json, base_time + Duration::from_secs(40));

        let oc_jsonl = fake_home.join(".opencode/logs/oc-b.jsonl");
        fs::create_dir_all(oc_jsonl.parent().unwrap()).unwrap();
        fs::write(
            &oc_jsonl,
            format!(
                "{}\n{}\n",
                json!({"role":"user","content":"q oc2"}),
                json!({"role":"assistant","content":"a oc2"}),
            ),
        )
        .unwrap();
        set_mtime(&oc_jsonl, base_time + Duration::from_secs(45));

        // 6. Cursor
        let cursor_file = fake_home.join(".cursor/chats/w1/cur-1.json");
        fs::create_dir_all(cursor_file.parent().unwrap()).unwrap();
        fs::write(
            &cursor_file,
            json!({"conversation":[{"type":1,"text":"q cursor"},{"type":2,"text":"a cursor"}]}).to_string(),
        )
        .unwrap();
        set_mtime(&cursor_file, base_time + Duration::from_secs(50));

        // First collect: all 6 sources collected
        let stats1 = collect_all(&paths, Some(&fake_home)).unwrap();
        assert_eq!(stats1.len(), 6);
        let by_src = |name: &str, list: &[CollectStats]| -> CollectStats {
            list.iter().find(|s| s.source == name).unwrap().clone()
        };

        assert_eq!(by_src("claude-code", &stats1).sessions_updated, 1);
        assert_eq!(by_src("claude-code", &stats1).messages_written, 2);
        assert_eq!(by_src("codex", &stats1).sessions_updated, 1);
        assert_eq!(by_src("gemini", &stats1).sessions_updated, 1);
        assert_eq!(by_src("antigravity", &stats1).sessions_updated, 1);
        assert_eq!(by_src("opencode", &stats1).sessions_found, 2);
        assert_eq!(by_src("opencode", &stats1).sessions_updated, 2);
        assert_eq!(by_src("opencode", &stats1).messages_written, 4);
        assert_eq!(by_src("cursor", &stats1).sessions_updated, 1);

        // Verify antigravity session name derived from parent[2]
        let ag_out = paths.sessions.join("antigravity/conv-42.jsonl");
        assert!(ag_out.is_file());

        // Verify source mtime was preserved and list_session_files is sorted newest-first
        let listed = list_session_files(&paths);
        assert_eq!(listed.len(), 7);
        assert_eq!(listed[0], ag_out); // base_time + 60s
        assert_eq!(
            listed.last().unwrap(),
            &paths.sessions.join("claude-code/claude-s1.jsonl")
        ); // base_time + 10s

        // Second collect without changes: every file skipped via mtime check
        let stats2 = collect_all(&paths, Some(&fake_home)).unwrap();
        for s in &stats2 {
            assert_eq!(s.sessions_updated, 0, "source {} should be skipped", s.source);
            assert_eq!(s.messages_written, 0, "source {} should write 0", s.source);
        }
        assert_eq!(by_src("opencode", &stats2).sessions_found, 2);

        // Modify claude-code transcript with newer mtime -> only claude-code updates
        {
            let mut f = OpenOptions::new().append(true).open(&claude_file).unwrap();
            writeln!(
                f,
                "{}",
                json!({"type":"user","message":{"role":"user","content":"follow-up"}})
            )
            .unwrap();
        }
        set_mtime(&claude_file, SystemTime::now() + Duration::from_secs(10));

        let stats3 = collect_all(&paths, Some(&fake_home)).unwrap();
        assert_eq!(by_src("claude-code", &stats3).sessions_updated, 1);
        assert_eq!(by_src("claude-code", &stats3).messages_written, 3);
        for other in ["codex", "gemini", "antigravity", "opencode", "cursor"] {
            assert_eq!(by_src(other, &stats3).sessions_updated, 0);
        }

        // Now claude-s1.jsonl should be the newest file in list_session_files
        let listed_after = list_session_files(&paths);
        assert_eq!(
            listed_after[0],
            paths.sessions.join("claude-code/claude-s1.jsonl")
        );
    }

    #[test]
    fn test_read_jsonl_records_strips_utf8_bom() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bom.jsonl");

        let r1 = MessageRecord {
            source: "claude-code".to_string(),
            session: "bom-s1".to_string(),
            role: "user".to_string(),
            text: "สวัสดี BOM".to_string(),
            ts: Some("2026-06-01T00:00:00Z".to_string()),
            model: None,
            cwd: None,
            tool_calls: Vec::new(),
        };
        let r2 = MessageRecord {
            source: "claude-code".to_string(),
            session: "bom-s1".to_string(),
            role: "assistant".to_string(),
            text: "ตอบกลับ".to_string(),
            ts: Some("2026-06-01T00:00:05Z".to_string()),
            model: Some("claude-sonnet-4-6".to_string()),
            cwd: None,
            tool_calls: Vec::new(),
        };
        let r3 = make_msg("user", "no bom line");

        let content = format!(
            "\u{feff}{}\n  \u{feff} {}\n\u{feff}\n{}\n",
            serde_json::to_string(&r1).unwrap(),
            serde_json::to_string(&r2).unwrap(),
            serde_json::to_string(&r3).unwrap(),
        );
        fs::write(&path, content.as_bytes()).unwrap();

        let loaded = read_jsonl_records(&path);
        assert_eq!(loaded, vec![r1, r2, r3]);
    }

    #[test]
    fn test_extract_pairs_multiturn_timestamp_and_model_isolation() {
        let make_turn_msg = |role: &str, text: &str, ts: Option<&str>, model: Option<&str>| {
            MessageRecord {
                source: "claude-code".to_string(),
                session: "multi-5".to_string(),
                role: role.to_string(),
                text: text.to_string(),
                ts: ts.map(str::to_string),
                model: model.map(str::to_string),
                cwd: None,
                tool_calls: Vec::new(),
            }
        };

        let records = vec![
            // Turn 1: user has ts, assistant supplies model
            make_turn_msg("user", "turn 1 prompt", Some("2026-06-01T00:01:00Z"), None),
            make_turn_msg(
                "assistant",
                "turn 1 answer",
                Some("2026-06-01T00:01:05Z"),
                Some("model-turn-1"),
            ),
            // Turn 2: user has whitespace-only model, assistant supplies real model
            make_turn_msg(
                "user",
                "turn 2 prompt",
                Some("2026-06-01T00:02:00Z"),
                Some("   "),
            ),
            make_turn_msg(
                "assistant",
                "turn 2 answer",
                Some("2026-06-01T00:02:05Z"),
                Some("model-turn-2"),
            ),
            // Turn 3: user has no ts/model, assistant supplies both
            make_turn_msg("user", "turn 3 prompt", None, None),
            make_turn_msg(
                "assistant",
                "turn 3 answer",
                Some("2026-06-01T00:03:05Z"),
                Some("model-turn-3"),
            ),
            // Turn 4: neither side has ts/model -> must stay None (no leak from prior turns)
            make_turn_msg("user", "turn 4 prompt", None, None),
            make_turn_msg("assistant", "turn 4 answer", None, None),
            // Turn 5: distinct ts/model -> must not inherit Turn 1's timestamp or model
            make_turn_msg(
                "user",
                "turn 5 prompt",
                Some("2026-06-01T00:05:00Z"),
                Some("model-turn-5"),
            ),
            make_turn_msg(
                "assistant",
                "turn 5 answer",
                Some("2026-06-01T00:05:05Z"),
                Some("model-turn-5-asst"),
            ),
        ];

        let pairs = extract_pairs(&records);
        assert_eq!(pairs.len(), 5);

        let expected: [(&str, &str, Option<&str>, Option<&str>); 5] = [
            (
                "turn 1 prompt",
                "turn 1 answer",
                Some("2026-06-01T00:01:00Z"),
                Some("model-turn-1"),
            ),
            (
                "turn 2 prompt",
                "turn 2 answer",
                Some("2026-06-01T00:02:00Z"),
                Some("model-turn-2"),
            ),
            (
                "turn 3 prompt",
                "turn 3 answer",
                Some("2026-06-01T00:03:05Z"),
                Some("model-turn-3"),
            ),
            ("turn 4 prompt", "turn 4 answer", None, None),
            (
                "turn 5 prompt",
                "turn 5 answer",
                Some("2026-06-01T00:05:00Z"),
                Some("model-turn-5"),
            ),
        ];

        for (pair, (prompt, answer, ts, model)) in pairs.iter().zip(expected) {
            assert_eq!(pair.source, "claude-code");
            assert_eq!(pair.session, "multi-5");
            assert_eq!(pair.prompt, prompt);
            assert_eq!(pair.answer, answer);
            assert_eq!(pair.ts.as_deref(), ts);
            assert_eq!(pair.model.as_deref(), model);
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_collect_all_tolerates_broken_symlinks_and_unreadable_files() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let dir = tempdir().unwrap();
        let fake_home = dir.path().join("home");
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let claude_dir = fake_home.join(".claude/projects/p1");
        fs::create_dir_all(&claude_dir).unwrap();

        let good_claude = claude_dir.join("good-session.jsonl");
        fs::write(
            &good_claude,
            format!(
                "{}\n{}\n",
                json!({"type":"user","timestamp":"t1","message":{"role":"user","content":"hello valid"}}),
                json!({"type":"assistant","message":{"role":"assistant","model":"claude-sonnet","content":"reply valid"}}),
            ),
        )
        .unwrap();

        let broken_claude = claude_dir.join("broken-link.jsonl");
        symlink(dir.path().join("nonexistent-claude.jsonl"), &broken_claude).unwrap();

        let unreadable_claude = claude_dir.join("unreadable.jsonl");
        fs::write(
            &unreadable_claude,
            format!(
                "{}\n{}\n",
                json!({"type":"user","message":{"role":"user","content":"secret"}}),
                json!({"type":"assistant","message":{"role":"assistant","content":"hidden"}}),
            ),
        )
        .unwrap();
        fs::set_permissions(&unreadable_claude, fs::Permissions::from_mode(0o000)).unwrap();
        let unreadable_blocked = File::open(&unreadable_claude).is_err();

        let gemini_dir = fake_home.join(".gemini/tmp/hash1/chats");
        fs::create_dir_all(&gemini_dir).unwrap();
        let good_gemini = gemini_dir.join("good-gem.jsonl");
        fs::write(
            &good_gemini,
            format!(
                "{}\n{}\n",
                json!({"type":"user","content":"q gem"}),
                json!({"type":"gemini","content":"a gem"}),
            ),
        )
        .unwrap();
        let broken_gemini = gemini_dir.join("broken-gem.jsonl");
        symlink(dir.path().join("nonexistent-gem.jsonl"), &broken_gemini).unwrap();

        let stats = collect_all(&paths, Some(&fake_home)).unwrap();
        // Restore permissions immediately so tempdir cleanup succeeds even on assertion failure.
        let _ = fs::set_permissions(&unreadable_claude, fs::Permissions::from_mode(0o644));

        let claude_stats = stats.iter().find(|s| s.source == "claude-code").unwrap();
        assert!(paths
            .sessions
            .join("claude-code/good-session.jsonl")
            .is_file());
        assert!(!paths
            .sessions
            .join("claude-code/broken-link.jsonl")
            .exists());
        if unreadable_blocked {
            assert_eq!(claude_stats.sessions_updated, 1);
            assert_eq!(claude_stats.messages_written, 2);
            assert!(!paths
                .sessions
                .join("claude-code/unreadable.jsonl")
                .exists());
        } else {
            assert!(claude_stats.sessions_updated >= 1);
        }

        let gemini_stats = stats.iter().find(|s| s.source == "gemini").unwrap();
        assert_eq!(gemini_stats.sessions_updated, 1);
        assert_eq!(gemini_stats.messages_written, 2);
        assert!(paths.sessions.join("gemini/good-gem.jsonl").is_file());
        assert!(!paths.sessions.join("gemini/broken-gem.jsonl").exists());

        // Also verify collect_source directly skips a broken symlink without aborting siblings.
        let direct_paths = StorePaths::from_root(dir.path().join("direct-store"));
        direct_paths.ensure_dirs().unwrap();
        let direct_stats = collect_source(
            &direct_paths,
            SourceSpec {
                name: "claude-code",
                files: vec![broken_claude, good_claude],
                parser: claude::parse_claude_file,
                session_id: session_id_from_stem,
            },
            &[],
        );
        assert_eq!(direct_stats.sessions_found, 2);
        assert_eq!(direct_stats.sessions_updated, 1);
        assert_eq!(direct_stats.messages_written, 2);
        assert!(direct_paths
            .sessions
            .join("claude-code/good-session.jsonl")
            .is_file());
    }

    #[test]
    fn test_list_collected_sources_counts_and_sorts_across_agents() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Non-existent sessions directory returns empty.
        assert!(list_collected_sources(&paths).is_empty());

        paths.ensure_dirs().unwrap();
        assert!(list_collected_sources(&paths).is_empty());

        // Populate sessions across multiple AI sources and an MCP log source.
        save_session(&paths, "claude-code", "s1", vec![make_msg("user", "hi")]).unwrap();
        save_session(&paths, "claude-code", "s2", vec![make_msg("user", "hello")]).unwrap();
        save_session(&paths, "codex", "c1", vec![make_msg("user", "q")]).unwrap();
        save_session(&paths, "antigravity", "conv-1", vec![make_msg("user", "a")]).unwrap();
        save_session(&paths, "windsurf", "w1", vec![make_msg("user", "w")]).unwrap();
        append_log(&paths, "grok", "prompt", "reply", Some("grok-3")).unwrap();

        // Noise that must be ignored: empty dir, dotfile, non-jsonl file, hidden dir.
        fs::create_dir_all(paths.sessions.join("empty-agent")).unwrap();
        fs::write(paths.sessions.join("claude-code/.tmp.jsonl"), "{}\n").unwrap();
        fs::write(paths.sessions.join("claude-code/notes.txt"), "ignore").unwrap();
        fs::create_dir_all(paths.sessions.join(".hidden-src")).unwrap();
        fs::write(paths.sessions.join(".hidden-src/s.jsonl"), "{}\n").unwrap();

        assert_eq!(
            list_collected_sources(&paths),
            vec![
                ("antigravity".to_string(), 1),
                ("claude-code".to_string(), 2),
                ("codex".to_string(), 1),
                ("grok".to_string(), 1),
                ("windsurf".to_string(), 1),
            ]
        );
    }

    #[test]
    fn test_latest_session_mtime_rfc3339_tracks_newest_session() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Missing or empty sessions directory returns None.
        assert_eq!(latest_session_mtime_rfc3339(&paths), None);
        paths.ensure_dirs().unwrap();
        assert_eq!(latest_session_mtime_rfc3339(&paths), None);

        // Non-jsonl and hidden files alone must still yield None.
        fs::create_dir_all(paths.sessions.join("claude-code")).unwrap();
        let ignored_txt = paths.sessions.join("claude-code/notes.txt");
        let ignored_dot = paths.sessions.join("claude-code/.draft.jsonl");
        fs::write(&ignored_txt, "not a session").unwrap();
        fs::write(&ignored_dot, "{}\n").unwrap();
        let future_ignored = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_009_999);
        set_mtime(&ignored_txt, future_ignored);
        set_mtime(&ignored_dot, future_ignored);
        assert_eq!(latest_session_mtime_rfc3339(&paths), None);

        // Add sessions across multiple sources with explicit mtimes.
        save_session(&paths, "claude-code", "s1", vec![make_msg("user", "q1")]).unwrap();
        save_session(&paths, "codex", "s2", vec![make_msg("user", "q2")]).unwrap();
        save_session(&paths, "cursor", "s3", vec![make_msg("user", "q3")]).unwrap();

        let p_claude = paths.sessions.join("claude-code/s1.jsonl");
        let p_codex = paths.sessions.join("codex/s2.jsonl");
        let p_cursor = paths.sessions.join("cursor/s3.jsonl");

        set_mtime(
            &p_claude,
            SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_100),
        );
        set_mtime(
            &p_codex,
            SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_500),
        );
        set_mtime(
            &p_cursor,
            SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_300),
        );

        let ts1 = latest_session_mtime_rfc3339(&paths).unwrap();
        let parsed1 = DateTime::parse_from_rfc3339(&ts1).unwrap();
        assert_eq!(parsed1.timestamp(), 1_700_000_500);

        // Updating another session to a newer mtime advances the latest RFC-3339 timestamp.
        set_mtime(
            &p_claude,
            SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_900),
        );
        let ts2 = latest_session_mtime_rfc3339(&paths).unwrap();
        let parsed2 = DateTime::parse_from_rfc3339(&ts2).unwrap();
        assert_eq!(parsed2.timestamp(), 1_700_000_900);
        assert!(ts2 > ts1);
    }

    #[test]
    fn test_is_cwd_excluded_strict_prefix_macos_var_and_case_rules() {
        let excluded = [
            PathBuf::from("/work/app"),
            PathBuf::from("/var/folders/demo/secret"),
            PathBuf::from("/งาน/ลับ"),
        ];

        assert!(is_cwd_excluded("/work/app", &excluded));
        assert!(is_cwd_excluded("/work/app/", &excluded));
        assert!(is_cwd_excluded("/work/app/sub", &excluded));
        assert!(is_cwd_excluded("/work/app/sub/deep", &excluded));
        assert!(is_cwd_excluded("/work/app/./sub", &excluded));
        assert!(is_cwd_excluded("/work/other/../app/sub", &excluded));

        // Sibling folders sharing a string prefix must NOT be excluded.
        assert!(!is_cwd_excluded("/work/app2", &excluded));
        assert!(!is_cwd_excluded("/work/app2/sub", &excluded));
        assert!(!is_cwd_excluded("/work/app-extra", &excluded));
        assert!(!is_cwd_excluded("/work/app/../app2", &excluded));

        // macOS /var <-> /private/var normalization in both directions.
        assert!(is_cwd_excluded("/private/var/folders/demo/secret", &excluded));
        assert!(is_cwd_excluded("/private/var/folders/demo/secret/nested", &excluded));
        assert!(!is_cwd_excluded("/private/var/folders/demo/secret2", &excluded));
        assert!(!is_cwd_excluded("/private/var2/folders/demo/secret", &excluded));
        assert!(is_cwd_excluded(
            "/var/folders/demo/priv/sub",
            &[PathBuf::from("/private/var/folders/demo/priv")]
        ));

        // Case-insensitive matching on macOS/Windows; case-sensitive on other Unix targets.
        let expected_case_match = cfg!(any(target_os = "macos", target_os = "windows"));
        assert_eq!(
            is_cwd_excluded("/Work/APP/Sub", &excluded),
            expected_case_match
        );
        assert!(!is_cwd_excluded("/Work/APP2", &excluded));

        // Unicode/Thai folder boundaries.
        assert!(is_cwd_excluded("/งาน/ลับ/ย่อย", &excluded));
        assert!(!is_cwd_excluded("/งาน/ลับ2", &excluded));

        // Empty inputs or blank excluded entries never exclude anything.
        assert!(!is_cwd_excluded("", &excluded));
        assert!(!is_cwd_excluded("   ", &excluded));
        assert!(!is_cwd_excluded("/work/app", &[]));
        assert!(!is_cwd_excluded(
            "/work/app",
            &[PathBuf::from(""), PathBuf::from("   "), PathBuf::from(".")]
        ));
    }

    #[test]
    fn test_load_excluded_folders_for_collect_reads_json_and_txt_and_degrades_safely() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        // Missing files degrade to empty list.
        assert!(load_excluded_folders_for_collect(&paths).is_empty());

        // Malformed exclude.json degrades safely to empty list.
        fs::write(paths.brain.join("exclude.json"), "{not valid json").unwrap();
        assert!(load_excluded_folders_for_collect(&paths).is_empty());

        // Valid exclude.json + exclude.txt combine and deduplicate entries.
        fs::write(
            paths.brain.join("exclude.json"),
            json!({
                "folders": ["/work/app", "   ", "/work/secret", 42, null]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            paths.root.join("exclude.txt"),
            "# comment line\n\n/work/app\n/work/from-txt\n",
        )
        .unwrap();

        let loaded = load_excluded_folders_for_collect(&paths);
        assert_eq!(
            loaded,
            vec![
                PathBuf::from("/work/app"),
                PathBuf::from("/work/secret"),
                PathBuf::from("/work/from-txt"),
            ]
        );
    }

    #[test]
    fn test_collect_all_skips_excluded_folder_and_subfolder_but_keeps_sibling() {
        let dir = tempdir().unwrap();
        let fake_home = dir.path().join("home");
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        fs::write(
            paths.brain.join("exclude.json"),
            json!({ "folders": ["/work/app"] }).to_string(),
        )
        .unwrap();
        fs::write(paths.root.join("exclude.txt"), "/work/secret-txt\n").unwrap();

        // Claude Code: exact excluded folder (assistant omits cwd, must still skip entire session).
        let claude_dir = fake_home.join(".claude/projects/p1");
        fs::create_dir_all(&claude_dir).unwrap();
        fs::write(
            claude_dir.join("excl-exact.jsonl"),
            format!(
                "{}\n{}\n",
                json!({"type":"user","cwd":"/work/app","message":{"role":"user","content":"secret root"}}),
                json!({"type":"assistant","message":{"role":"assistant","content":"secret reply"}}),
            ),
        )
        .unwrap();

        // Claude Code: nested subfolder inside excluded folder -> must skip.
        fs::write(
            claude_dir.join("excl-sub.jsonl"),
            format!(
                "{}\n{}\n",
                json!({"type":"user","cwd":"/work/app/sub/deep","message":{"role":"user","content":"secret sub"}}),
                json!({"type":"assistant","cwd":"/work/app/sub/deep","message":{"role":"assistant","content":"secret sub reply"}}),
            ),
        )
        .unwrap();

        // Claude Code: sibling /work/app2 -> must NOT skip, and preserves cwd.
        fs::write(
            claude_dir.join("keep-sibling.jsonl"),
            format!(
                "{}\n{}\n",
                json!({"type":"user","cwd":"/work/app2","message":{"role":"user","content":"keep sibling"}}),
                json!({"type":"assistant","cwd":"/work/app2","message":{"role":"assistant","content":"kept reply"}}),
            ),
        )
        .unwrap();

        // Codex: excluded via exclude.txt subfolder vs allowed folder.
        let codex_dir = fake_home.join(".codex/sessions/2026/06");
        fs::create_dir_all(&codex_dir).unwrap();
        fs::write(
            codex_dir.join("codex-excl.jsonl"),
            format!(
                "{}\n{}\n{}\n",
                json!({"type":"session_meta","payload":{"cwd":"/work/secret-txt/nested"}}),
                json!({"type":"response_item","payload":{"type":"message","role":"user","content":"hidden codex"}}),
                json!({"type":"response_item","payload":{"type":"message","role":"assistant","content":"hidden reply"}}),
            ),
        )
        .unwrap();
        fs::write(
            codex_dir.join("codex-keep.jsonl"),
            format!(
                "{}\n{}\n{}\n",
                json!({"type":"session_meta","payload":{"cwd":"/work/app2/service"}}),
                json!({"type":"response_item","payload":{"type":"message","role":"user","content":"visible codex"}}),
                json!({"type":"response_item","payload":{"type":"message","role":"assistant","content":"visible reply"}}),
            ),
        )
        .unwrap();

        // OpenCode: excluded subfolder vs kept sibling.
        let oc_dir = fake_home.join(".local/share/opencode/storage");
        fs::create_dir_all(&oc_dir).unwrap();
        fs::write(
            oc_dir.join("oc-excl.json"),
            json!({
                "cwd": "/work/app/sub",
                "messages": [
                    {"role": "user", "content": "hidden oc"},
                    {"role": "assistant", "content": "hidden oc reply"}
                ]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            oc_dir.join("oc-keep.json"),
            json!({
                "cwd": "/work/app2/ui",
                "messages": [
                    {"role": "user", "content": "keep oc"},
                    {"role": "assistant", "content": "keep oc reply"}
                ]
            })
            .to_string(),
        )
        .unwrap();

        // Cursor: excluded folder vs kept sibling.
        let cursor_dir = fake_home.join(".cursor/chats/w1");
        fs::create_dir_all(&cursor_dir).unwrap();
        fs::write(
            cursor_dir.join("cur-excl.json"),
            json!({
                "cwd": "/work/app",
                "conversation": [
                    {"type": 1, "text": "hidden cursor"},
                    {"type": 2, "text": "hidden cursor reply"}
                ]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            cursor_dir.join("cur-keep.json"),
            json!({
                "cwd": "/work/app2",
                "conversation": [
                    {"type": 1, "text": "keep cursor"},
                    {"type": 2, "text": "keep cursor reply"}
                ]
            })
            .to_string(),
        )
        .unwrap();

        let stats = collect_all(&paths, Some(&fake_home)).unwrap();
        let by_src = |name: &str| -> CollectStats {
            stats.iter().find(|s| s.source == name).unwrap().clone()
        };

        assert_eq!(by_src("claude-code").sessions_updated, 1);
        assert_eq!(by_src("claude-code").messages_written, 2);
        assert!(!paths.sessions.join("claude-code/excl-exact.jsonl").exists());
        assert!(!paths.sessions.join("claude-code/excl-sub.jsonl").exists());
        let claude_kept = paths.sessions.join("claude-code/keep-sibling.jsonl");
        assert!(claude_kept.is_file());
        let claude_recs = read_jsonl_records(&claude_kept);
        assert_eq!(claude_recs.len(), 2);
        assert_eq!(claude_recs[0].cwd.as_deref(), Some("/work/app2"));

        assert_eq!(by_src("codex").sessions_updated, 1);
        assert!(!paths.sessions.join("codex/codex-excl.jsonl").exists());
        let codex_kept = paths.sessions.join("codex/codex-keep.jsonl");
        assert!(codex_kept.is_file());
        assert_eq!(
            read_jsonl_records(&codex_kept)[0].cwd.as_deref(),
            Some("/work/app2/service")
        );

        assert_eq!(by_src("opencode").sessions_updated, 1);
        assert!(!paths.sessions.join("opencode/oc-excl.jsonl").exists());
        let oc_kept = paths.sessions.join("opencode/oc-keep.jsonl");
        assert!(oc_kept.is_file());
        assert_eq!(
            read_jsonl_records(&oc_kept)[0].cwd.as_deref(),
            Some("/work/app2/ui")
        );

        assert_eq!(by_src("cursor").sessions_updated, 1);
        assert!(!paths.sessions.join("cursor/cur-excl.jsonl").exists());
        let cur_kept = paths.sessions.join("cursor/cur-keep.jsonl");
        assert!(cur_kept.is_file());
        assert_eq!(
            read_jsonl_records(&cur_kept)[0].cwd.as_deref(),
            Some("/work/app2")
        );
    }

    #[test]
    fn test_collect_all_empty_or_missing_exclude_json_keeps_default_collection() {
        let dir = tempdir().unwrap();
        let fake_home = dir.path().join("home");

        let claude_dir = fake_home.join(".claude/projects/p1");
        fs::create_dir_all(&claude_dir).unwrap();
        fs::write(
            claude_dir.join("s-app.jsonl"),
            format!(
                "{}\n{}\n",
                json!({"type":"user","cwd":"/work/app","message":{"role":"user","content":"hello app"}}),
                json!({"type":"assistant","cwd":"/work/app","message":{"role":"assistant","content":"hi app"}}),
            ),
        )
        .unwrap();
        fs::write(
            claude_dir.join("s-app2.jsonl"),
            format!(
                "{}\n{}\n",
                json!({"type":"user","cwd":"/work/app2","message":{"role":"user","content":"hello app2"}}),
                json!({"type":"assistant","cwd":"/work/app2","message":{"role":"assistant","content":"hi app2"}}),
            ),
        )
        .unwrap();

        // 1. Missing exclude.json -> both sessions collected.
        let paths_missing = StorePaths::from_root(dir.path().join("store-missing"));
        paths_missing.ensure_dirs().unwrap();
        let stats_missing = collect_all(&paths_missing, Some(&fake_home)).unwrap();
        let claude_missing = stats_missing
            .iter()
            .find(|s| s.source == "claude-code")
            .unwrap();
        assert_eq!(claude_missing.sessions_updated, 2);
        assert_eq!(claude_missing.messages_written, 4);
        assert!(paths_missing.sessions.join("claude-code/s-app.jsonl").is_file());
        assert!(paths_missing.sessions.join("claude-code/s-app2.jsonl").is_file());

        // 2. Empty exclude.json (`{"folders": []}`) -> both sessions collected identically.
        let paths_empty = StorePaths::from_root(dir.path().join("store-empty"));
        paths_empty.ensure_dirs().unwrap();
        fs::write(
            paths_empty.brain.join("exclude.json"),
            json!({ "folders": [] }).to_string(),
        )
        .unwrap();
        let stats_empty = collect_all(&paths_empty, Some(&fake_home)).unwrap();
        let claude_empty = stats_empty
            .iter()
            .find(|s| s.source == "claude-code")
            .unwrap();
        assert_eq!(claude_empty.sessions_updated, 2);
        assert_eq!(claude_empty.messages_written, 4);
        assert!(paths_empty.sessions.join("claude-code/s-app.jsonl").is_file());
        assert!(paths_empty.sessions.join("claude-code/s-app2.jsonl").is_file());

        // 3. Invalid exclude.json -> degrades safely and keeps default collection unchanged.
        let paths_invalid = StorePaths::from_root(dir.path().join("store-invalid"));
        paths_invalid.ensure_dirs().unwrap();
        fs::write(paths_invalid.brain.join("exclude.json"), "{broken json").unwrap();
        let stats_invalid = collect_all(&paths_invalid, Some(&fake_home)).unwrap();
        let claude_invalid = stats_invalid
            .iter()
            .find(|s| s.source == "claude-code")
            .unwrap();
        assert_eq!(claude_invalid.sessions_updated, 2);
        assert_eq!(claude_invalid.messages_written, 4);
    }
}
