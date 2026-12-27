use crate::types::MessageRecord;
use serde_json::{Map, Value};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

const MAX_WHOLE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PROJECT_ROOT_BYTES: u64 = 64 * 1024;

const CWD_KEYS: &[&str] = &[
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
    "projectPath",
    "project_path",
    "projectDir",
    "project_dir",
    "rootPath",
    "root_path",
    "directory",
];

fn is_excluded_block_type(block_type: &str) -> bool {
    matches!(
        block_type,
        "tool_use"
            | "tool_result"
            | "tool_call"
            | "function_call"
            | "function_response"
            | "image"
            | "image_url"
            | "audio"
            | "video"
            | "thinking"
            | "thought"
            | "redacted_thinking"
    )
}

fn collect_plain_text(content: &Value, parts: &mut Vec<String>) {
    match content {
        Value::String(s) => {
            if !s.trim().is_empty() {
                parts.push(s.clone());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_plain_text(item, parts);
            }
        }
        Value::Object(obj) => {
            let block_type = obj
                .get("type")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase());
            let bt = block_type.as_deref().unwrap_or("text");
            if is_excluded_block_type(bt) {
                return;
            }
            let mut found_text = false;
            if matches!(bt, "text" | "input_text" | "output_text") {
                if let Some(text) = obj.get("text").and_then(Value::as_str) {
                    found_text = true;
                    if !text.trim().is_empty() {
                        parts.push(text.to_string());
                    }
                }
            }
            if !found_text && matches!(bt, "text" | "input_text" | "output_text" | "message") {
                if let Some(nested) = obj.get("content") {
                    collect_plain_text(nested, parts);
                }
            }
            for key in ["parts", "blocks"] {
                if let Some(nested) = obj.get(key) {
                    collect_plain_text(nested, parts);
                }
            }
        }
        _ => {}
    }
}

/// Extract plain text from a message content value (string, object, or array of text/nested `parts`/`blocks`).
/// Non-text blocks such as tool calls, tool results, thinking blocks, and images are dropped.
pub fn extract_plain_text(content: &Value) -> String {
    if let Value::String(s) = content {
        return s.clone();
    }
    let mut parts = Vec::new();
    collect_plain_text(content, &mut parts);
    parts.join("\n")
}

fn extract_message_text(obj: &Map<String, Value>, keys: &[&str]) -> String {
    for key in keys {
        if let Some(val) = obj.get(*key) {
            let candidate = extract_plain_text(val);
            if !candidate.trim().is_empty() {
                return candidate;
            }
        }
    }
    String::new()
}

fn extract_nonempty_str(val: Option<&Value>) -> Option<String> {
    val.and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned)
}

fn normalize_cwd(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn extract_cwd_from_keys(obj: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(s) = normalize_cwd(obj.get(*key).and_then(Value::as_str)) {
            return Some(s);
        }
    }
    None
}

fn extract_cwd(obj: &Map<String, Value>) -> Option<String> {
    if let Some(cwd) = extract_cwd_from_keys(obj, CWD_KEYS) {
        return Some(cwd);
    }
    for container in ["metadata", "context", "session"] {
        if let Some(cwd) = obj
            .get(container)
            .and_then(Value::as_object)
            .and_then(|nested| extract_cwd_from_keys(nested, CWD_KEYS))
        {
            return Some(cwd);
        }
    }
    if let Some(cwd) = obj
        .get("workspace")
        .and_then(Value::as_object)
        .and_then(|ws| {
            extract_cwd_from_keys(ws, CWD_KEYS)
                .or_else(|| extract_cwd_from_keys(ws, &["path", "root", "folder"]))
        })
    {
        return Some(cwd);
    }
    obj.get("path")
        .and_then(Value::as_object)
        .and_then(|path_obj| extract_cwd_from_keys(path_obj, &["cwd", "root"]))
}

fn propagate_session_cwd(records: &mut [MessageRecord], fallback_cwd: Option<&str>) {
    let mut active = normalize_cwd(fallback_cwd).or_else(|| {
        records
            .iter()
            .find_map(|rec| normalize_cwd(rec.cwd.as_deref()))
    });
    for rec in records {
        if let Some(cwd) = normalize_cwd(rec.cwd.as_deref()) {
            rec.cwd = Some(cwd.clone());
            active = Some(cwd);
        } else {
            rec.cwd.clone_from(&active);
        }
    }
}

#[derive(Default)]
struct CwdTracker {
    active: Option<String>,
    first: Option<String>,
}

impl CwdTracker {
    fn with_initial(initial: Option<String>) -> Self {
        let mut tracker = Self::default();
        tracker.observe(initial);
        tracker
    }

    fn observe(&mut self, cwd: Option<String>) {
        let Some(clean) = cwd.and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else if trimmed.len() == s.len() {
                Some(s)
            } else {
                Some(trimmed.to_owned())
            }
        }) else {
            return;
        };
        if self.first.is_none() {
            self.first = Some(clean.clone());
        }
        self.active = Some(clean);
    }

    fn current(&self) -> Option<&str> {
        self.active.as_deref()
    }

    fn propagate(&self, records: &mut [MessageRecord]) {
        propagate_session_cwd(records, self.first.as_deref());
    }
}

fn extract_ts(obj: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(val) = obj.get(*key) {
            match val {
                Value::String(s) if !s.trim().is_empty() => return Some(s.clone()),
                Value::Number(n) => return Some(n.to_string()),
                _ => {}
            }
        }
    }
    None
}

fn extract_model(obj: &Map<String, Value>) -> Option<String> {
    if let Some(val) = obj.get("model") {
        if let Some(s) = extract_nonempty_str(Some(val)) {
            return Some(s);
        }
        if let Some(map) = val.as_object() {
            for k in ["id", "modelID", "model_id", "name", "modelName"] {
                if let Some(s) = extract_nonempty_str(map.get(k)) {
                    return Some(s);
                }
            }
        }
    }
    for k in ["modelID", "model_id", "modelType"] {
        if let Some(s) = extract_nonempty_str(obj.get(k)) {
            return Some(s);
        }
    }
    obj.get("modelInfo")
        .and_then(Value::as_object)
        .and_then(|info| extract_nonempty_str(info.get("modelName")))
}

fn for_each_jsonl_object(path: &Path, mut f: impl FnMut(&Map<String, Value>)) {
    let Ok(file) = File::open(path) else {
        return;
    };
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    loop {
        match super::read_bounded_line(&mut reader, &mut buf, super::MAX_JSONL_LINE_BYTES) {
            Ok(super::BoundedLineRead::Eof) | Err(_) => break,
            Ok(super::BoundedLineRead::TooLong) => continue,
            Ok(super::BoundedLineRead::Line) => {
                let line = String::from_utf8_lossy(&buf);
                let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
                    f(&obj);
                }
            }
        }
    }
}

fn read_lossy_text(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
    Some(String::from_utf8_lossy(bytes).into_owned())
}

fn read_project_root_file(candidate: &Path) -> Option<String> {
    let meta = std::fs::metadata(candidate).ok()?;
    if !meta.is_file() || meta.len() > MAX_PROJECT_ROOT_BYTES {
        return None;
    }
    let raw = read_lossy_text(candidate)?;
    raw.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(ToOwned::to_owned)
}

fn read_gemini_project_root(path: &Path) -> Option<String> {
    let parent = path.parent()?;
    if let Some(root) = read_project_root_file(&parent.join(".project_root")) {
        return Some(root);
    }
    parent
        .parent()
        .and_then(|grandparent| read_project_root_file(&grandparent.join(".project_root")))
}

fn parse_gemini_object(
    obj: &Map<String, Value>,
    session_id: &str,
    default_model: Option<&str>,
    cwd: Option<&str>,
) -> Option<MessageRecord> {
    let role = match obj.get("type").and_then(Value::as_str)? {
        "user" => "user",
        "gemini" | "model" | "assistant" => "assistant",
        _ => return None,
    };
    let text = extract_message_text(obj, &["content", "parts", "text"]);
    if text.trim().is_empty() {
        return None;
    }
    Some(MessageRecord {
        source: "gemini".to_string(),
        session: session_id.to_string(),
        role: role.to_string(),
        text,
        ts: extract_ts(obj, &["timestamp", "created_at", "createdAt"]),
        model: extract_model(obj).or_else(|| default_model.map(ToOwned::to_owned)),
        cwd: cwd.map(ToOwned::to_owned),
        tool_calls: Vec::new(),
    })
}

fn parse_gemini_container(
    obj: &Map<String, Value>,
    session_id: &str,
    cwd: &mut CwdTracker,
    out: &mut Vec<MessageRecord>,
) {
    cwd.observe(extract_cwd(obj));
    let container_model = extract_model(obj);
    if let Some(messages) = obj.get("messages").and_then(Value::as_array) {
        for msg_obj in messages.iter().filter_map(Value::as_object) {
            cwd.observe(extract_cwd(msg_obj));
            if let Some(rec) = parse_gemini_object(
                msg_obj,
                session_id,
                container_model.as_deref(),
                cwd.current(),
            ) {
                out.push(rec);
            }
        }
    } else if let Some(rec) = parse_gemini_object(obj, session_id, None, cwd.current()) {
        out.push(rec);
    }
}

/// Parse Gemini CLI chat JSONL (or single JSON session with `messages`) into normalized records.
pub fn parse_gemini_file(path: &Path, session_id: &str) -> Vec<MessageRecord> {
    let mut records = Vec::new();
    let Ok(meta) = std::fs::metadata(path) else {
        return records;
    };
    let mut cwd = CwdTracker::with_initial(read_gemini_project_root(path));

    if meta.len() <= MAX_WHOLE_FILE_BYTES {
        if let Some(raw) = read_lossy_text(path) {
            match serde_json::from_str::<Value>(raw.trim()) {
                Ok(Value::Object(obj)) => {
                    parse_gemini_container(&obj, session_id, &mut cwd, &mut records);
                    cwd.propagate(&mut records);
                    return records;
                }
                Ok(Value::Array(items)) => {
                    for obj in items.iter().filter_map(Value::as_object) {
                        parse_gemini_container(obj, session_id, &mut cwd, &mut records);
                    }
                    cwd.propagate(&mut records);
                    return records;
                }
                _ => {}
            }
        }
    }

    for_each_jsonl_object(path, |obj| {
        parse_gemini_container(obj, session_id, &mut cwd, &mut records);
    });
    cwd.propagate(&mut records);
    records
}

/// Parse Antigravity transcript JSONL into normalized records.
pub fn parse_antigravity_file(path: &Path, session_id: &str) -> Vec<MessageRecord> {
    let mut records = Vec::new();
    let mut cwd = CwdTracker::default();
    for_each_jsonl_object(path, |obj| {
        cwd.observe(extract_cwd(obj));
        let Some(src) = obj
            .get("source")
            .or_else(|| obj.get("role"))
            .and_then(Value::as_str)
        else {
            return;
        };
        let src_upper = src.trim().to_ascii_uppercase();
        let role = if src_upper == "USER" || src_upper.starts_with("USER_") {
            "user"
        } else if src_upper == "MODEL"
            || src_upper == "ASSISTANT"
            || src_upper.starts_with("MODEL_")
            || src_upper.starts_with("ASSISTANT_")
        {
            "assistant"
        } else {
            // Ignore SYSTEM and other non-conversational entries.
            return;
        };
        let text = extract_message_text(obj, &["content", "parts", "blocks", "text"]);
        if text.trim().is_empty() {
            return;
        }
        records.push(MessageRecord {
            source: "antigravity".to_string(),
            session: session_id.to_string(),
            role: role.to_string(),
            text,
            ts: extract_ts(obj, &["created_at", "timestamp", "createdAt"]),
            model: extract_model(obj),
            cwd: cwd.current().map(ToOwned::to_owned),
            tool_calls: Vec::new(),
        });
    });
    cwd.propagate(&mut records);
    records
}

#[derive(Clone, Copy)]
struct ChatContext<'a> {
    source: &'a str,
    session_id: &'a str,
    model: Option<&'a str>,
    ts: Option<&'a str>,
}

fn parse_generic_chat_message(
    obj: &Map<String, Value>,
    ctx: ChatContext<'_>,
    cwd: Option<&str>,
) -> Option<MessageRecord> {
    let role_raw = obj.get("role").and_then(Value::as_str)?;
    let role = match role_raw.trim().to_ascii_lowercase().as_str() {
        "user" | "human" => "user",
        "assistant" | "model" | "ai" | "bot" => "assistant",
        _ => return None,
    };

    let text = extract_message_text(obj, &["content", "text", "parts", "blocks", "message"]);
    if text.trim().is_empty() {
        return None;
    }

    let model = extract_model(obj).or_else(|| ctx.model.map(ToOwned::to_owned));
    let ts = extract_ts(obj, &["timestamp", "created_at", "createdAt", "ts"])
        .or_else(|| ctx.ts.map(ToOwned::to_owned));

    Some(MessageRecord {
        source: ctx.source.to_string(),
        session: ctx.session_id.to_string(),
        role: role.to_string(),
        text,
        ts,
        model,
        cwd: cwd.map(ToOwned::to_owned),
        tool_calls: Vec::new(),
    })
}

fn parse_generic_chat_object(
    obj: &Map<String, Value>,
    ctx: ChatContext<'_>,
    cwd: &mut CwdTracker,
    out: &mut Vec<MessageRecord>,
) {
    let model_owned = extract_model(obj);
    cwd.observe(extract_cwd(obj));
    let next_ctx = ChatContext {
        source: ctx.source,
        session_id: ctx.session_id,
        model: model_owned.as_deref().or(ctx.model),
        ts: ctx.ts,
    };

    if let Some(messages) = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .or_else(|| {
            obj.get("history")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
        })
    {
        let child_ctx = ChatContext {
            ts: None,
            ..next_ctx
        };
        for msg_obj in messages.iter().filter_map(Value::as_object) {
            parse_generic_chat_object(msg_obj, child_ctx, cwd, out);
        }
        return;
    }

    if let Some(msg_obj) = obj.get("message").and_then(Value::as_object) {
        let ts_owned = extract_ts(obj, &["timestamp", "created_at", "createdAt", "ts"]);
        let child_ctx = ChatContext {
            ts: ts_owned.as_deref().or(next_ctx.ts),
            ..next_ctx
        };
        parse_generic_chat_object(msg_obj, child_ctx, cwd, out);
        return;
    }

    if let Some(rec) = parse_generic_chat_message(obj, next_ctx, cwd.current()) {
        out.push(rec);
    }
}

/// Parse standard `{role, content}` or `{messages: [...]}` chat transcripts
/// (useful for Windsurf, Continue, Ollama, OpenCode, and generic JSON/JSONL logs).
pub fn parse_generic_chat_file(
    path: &Path,
    source: &str,
    session_id: &str,
) -> Vec<MessageRecord> {
    let mut records = Vec::new();
    let mut cwd = CwdTracker::default();
    let ctx = ChatContext {
        source,
        session_id,
        model: None,
        ts: None,
    };

    let Ok(meta) = std::fs::metadata(path) else {
        return records;
    };
    if meta.len() <= MAX_WHOLE_FILE_BYTES {
        if let Some(raw) = read_lossy_text(path) {
            match serde_json::from_str::<Value>(raw.trim()) {
                Ok(Value::Object(obj)) => {
                    parse_generic_chat_object(&obj, ctx, &mut cwd, &mut records);
                    cwd.propagate(&mut records);
                    return records;
                }
                Ok(Value::Array(items)) => {
                    for obj in items.iter().filter_map(Value::as_object) {
                        parse_generic_chat_object(obj, ctx, &mut cwd, &mut records);
                    }
                    cwd.propagate(&mut records);
                    return records;
                }
                _ => {}
            }
        }
    }

    for_each_jsonl_object(path, |obj| {
        parse_generic_chat_object(obj, ctx, &mut cwd, &mut records);
    });
    cwd.propagate(&mut records);
    records
}

/// Parse OpenCode JSONL message logs or single JSON session objects containing `messages`.
pub fn parse_opencode_file(path: &Path, session_id: &str) -> Vec<MessageRecord> {
    parse_generic_chat_file(path, "opencode", session_id)
}

fn parse_cursor_bubble(
    obj: &Map<String, Value>,
    session_id: &str,
    default_model: Option<&str>,
    cwd: Option<&str>,
) -> Option<MessageRecord> {
    let role = match obj.get("type") {
        Some(Value::Number(n)) => match n.as_u64() {
            Some(1) => "user",
            Some(2) => "assistant",
            _ => return None,
        },
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "1" | "user" | "human" => "user",
            "2" | "assistant" | "ai" | "model" => "assistant",
            _ => return None,
        },
        _ => match obj
            .get("role")
            .and_then(Value::as_str)?
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "user" | "human" => "user",
            "assistant" | "ai" | "model" => "assistant",
            _ => return None,
        },
    };

    let text = extract_message_text(obj, &["text", "rawText", "content"]);
    if text.trim().is_empty() {
        return None;
    }

    let model = extract_model(obj).or_else(|| default_model.map(ToOwned::to_owned));
    let ts = extract_ts(obj, &["timestamp", "createdAt", "created_at"]);

    Some(MessageRecord {
        source: "cursor".to_string(),
        session: session_id.to_string(),
        role: role.to_string(),
        text,
        ts,
        model,
        cwd: cwd.map(ToOwned::to_owned),
        tool_calls: Vec::new(),
    })
}

fn parse_cursor_object(
    obj: &Map<String, Value>,
    session_id: &str,
    default_model: Option<&str>,
    cwd: &mut CwdTracker,
    out: &mut Vec<MessageRecord>,
) {
    let model_owned = extract_model(obj);
    let model = model_owned.as_deref().or(default_model);
    cwd.observe(extract_cwd(obj));

    if let Some(items) = obj
        .get("conversation")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .or_else(|| {
            obj.get("bubbles")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
        })
    {
        for bubble in items.iter().filter_map(Value::as_object) {
            cwd.observe(extract_cwd(bubble));
            if let Some(rec) = parse_cursor_bubble(bubble, session_id, model, cwd.current()) {
                out.push(rec);
            }
        }
        return;
    }

    if let Some(tabs) = obj.get("tabs").and_then(Value::as_array) {
        for tab_obj in tabs.iter().filter_map(Value::as_object) {
            parse_cursor_object(tab_obj, session_id, model, cwd, out);
        }
        return;
    }

    if let Some(rec) = parse_cursor_bubble(obj, session_id, model, cwd.current()) {
        out.push(rec);
    }
}

/// Parse Cursor JSON or JSONL chat exports containing `conversation` or `bubbles`.
pub fn parse_cursor_file(path: &Path, session_id: &str) -> Vec<MessageRecord> {
    let mut records = Vec::new();
    let mut cwd = CwdTracker::default();
    let Ok(meta) = std::fs::metadata(path) else {
        return records;
    };
    if meta.len() <= MAX_WHOLE_FILE_BYTES {
        if let Some(raw) = read_lossy_text(path) {
            match serde_json::from_str::<Value>(raw.trim()) {
                Ok(Value::Object(obj)) => {
                    parse_cursor_object(&obj, session_id, None, &mut cwd, &mut records);
                    cwd.propagate(&mut records);
                    return records;
                }
                Ok(Value::Array(items)) => {
                    for obj in items.iter().filter_map(Value::as_object) {
                        parse_cursor_object(obj, session_id, None, &mut cwd, &mut records);
                    }
                    cwd.propagate(&mut records);
                    return records;
                }
                _ => {}
            }
        }
    }
    for_each_jsonl_object(path, |obj| {
        parse_cursor_object(obj, session_id, None, &mut cwd, &mut records);
    });
    cwd.propagate(&mut records);
    records
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn test_extract_plain_text() {
        assert_eq!(extract_plain_text(&json!("สวัสดี PanyaForge")), "สวัสดี PanyaForge");

        let blocks = json!([
            {"type": "text", "text": "บรรทัดแรก"},
            {"type": "tool_use", "name": "bash", "text": "ignored"},
            {"type": "input_text", "text": "บรรทัดสอง"},
            {"type": "output_text", "text": "line three"},
            {"text": "default type text"},
            {"type": "image", "url": "https://example.com/a.png"}
        ]);
        assert_eq!(
            extract_plain_text(&blocks),
            "บรรทัดแรก\nบรรทัดสอง\nline three\ndefault type text"
        );

        assert_eq!(extract_plain_text(&json!(null)), "");
        assert_eq!(extract_plain_text(&json!(42)), "");
    }

    #[test]
    fn test_parse_gemini_file() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("chat.jsonl");
        let mut raw = Vec::new();
        raw.extend_from_slice(
            r#"{"type":"user","content":"ช่วยสรุปโค้ดนี้เป็นภาษาไทย","timestamp":"2026-05-01T10:00:00Z","model":"gemini-2.5-pro"}"#
                .as_bytes(),
        );
        raw.push(b'\n');
        raw.extend_from_slice(b"{not valid json\n");
        raw.extend_from_slice(
            r#"{"type":"gemini","content":[{"type":"text","text":"ได้ครับ สรุปดังนี้"}],"timestamp":"2026-05-01T10:00:05Z","model":"gemini-2.5-pro"}"#
                .as_bytes(),
        );
        raw.push(b'\n');
        raw.extend_from_slice(
            br#"{"type":"model","content":"Model reply with bad bytes "#,
        );
        raw.extend_from_slice(&[0xff, 0xfe]);
        raw.extend_from_slice(br#" ok","timestamp":"2026-05-01T10:00:06Z"}"#);
        raw.push(b'\n');
        raw.extend_from_slice(
            br#"{"type":"assistant","content":"Assistant reply","model":"gemini-2.5-flash"}"#,
        );
        raw.push(b'\n');
        raw.extend_from_slice(br#"{"type":"system","content":"should be ignored"}"#);
        raw.push(b'\n');

        fs::write(&file_path, raw).unwrap();

        let recs = parse_gemini_file(&file_path, "gem-sess-1");
        assert_eq!(recs.len(), 4);

        assert_eq!(recs[0].source, "gemini");
        assert_eq!(recs[0].session, "gem-sess-1");
        assert_eq!(recs[0].role, "user");
        assert_eq!(recs[0].text, "ช่วยสรุปโค้ดนี้เป็นภาษาไทย");
        assert_eq!(recs[0].ts.as_deref(), Some("2026-05-01T10:00:00Z"));
        assert_eq!(recs[0].model.as_deref(), Some("gemini-2.5-pro"));

        assert_eq!(recs[1].role, "assistant");
        assert_eq!(recs[1].text, "ได้ครับ สรุปดังนี้");

        assert_eq!(recs[2].role, "assistant");
        assert!(recs[2].text.contains("Model reply with bad bytes"));
        assert!(recs[2].text.contains('\u{FFFD}'));

        assert_eq!(recs[3].role, "assistant");
        assert_eq!(recs[3].text, "Assistant reply");
        assert_eq!(recs[3].model.as_deref(), Some("gemini-2.5-flash"));
    }

    #[test]
    fn test_parse_antigravity_file() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("transcript_full.jsonl");
        let content = concat!(
            r#"{"source":"SYSTEM","content":"system prompt","created_at":"2026-05-01T09:00:00Z"}"#,
            "\n",
            r#"{"source":"USER_EXPLICIT","content":"แก้บั๊กไฟล์นี้ให้หน่อยครับ","created_at":"2026-05-01T09:01:00Z","model":"gemini-3-pro"}"#,
            "\n",
            "corrupted line without braces\n",
            r#"{"source":"MODEL","content":[{"type":"text","text":"กำลังตรวจสอบไฟล์ให้ครับ"},{"type":"tool_use","text":"skip"}],"created_at":"2026-05-01T09:01:05Z","model":"gemini-3-pro"}"#,
            "\n",
            r#"{"source":"USER","content":"   ","created_at":"2026-05-01T09:02:00Z"}"#,
            "\n"
        );
        fs::write(&file_path, content).unwrap();

        let recs = parse_antigravity_file(&file_path, "ag-brain-42");
        assert_eq!(recs.len(), 2);

        assert_eq!(recs[0].source, "antigravity");
        assert_eq!(recs[0].session, "ag-brain-42");
        assert_eq!(recs[0].role, "user");
        assert_eq!(recs[0].text, "แก้บั๊กไฟล์นี้ให้หน่อยครับ");
        assert_eq!(recs[0].ts.as_deref(), Some("2026-05-01T09:01:00Z"));
        assert_eq!(recs[0].model.as_deref(), Some("gemini-3-pro"));

        assert_eq!(recs[1].role, "assistant");
        assert_eq!(recs[1].text, "กำลังตรวจสอบไฟล์ให้ครับ");
        assert_eq!(recs[1].ts.as_deref(), Some("2026-05-01T09:01:05Z"));
    }

    #[test]
    fn test_parse_opencode_file_jsonl_and_json_session() {
        let dir = tempdir().unwrap();

        // 1. JSONL format with content, text, and parts
        let jsonl_path = dir.path().join("opencode.jsonl");
        let jsonl = concat!(
            r#"{"role":"user","content":"เขียน Rust parser ให้หน่อย","timestamp":"2026-05-02T01:00:00Z","model":"claude-sonnet-4"}"#,
            "\n",
            "malformed {\n",
            r#"{"role":"assistant","parts":[{"type":"text","text":"นี่คือโค้ด Rust ครับ"},{"type":"tool_result","text":"hidden"}],"timestamp":1777683605,"model":"claude-sonnet-4"}"#,
            "\n",
            r#"{"role":"user","text":"ขอบคุณครับ","timestamp":"2026-05-02T01:01:00Z"}"#,
            "\n",
            r#"{"role":"system","content":"ignored system"}"#,
            "\n"
        );
        fs::write(&jsonl_path, jsonl).unwrap();

        let recs = parse_opencode_file(&jsonl_path, "oc-jsonl");
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].source, "opencode");
        assert_eq!(recs[0].role, "user");
        assert_eq!(recs[0].text, "เขียน Rust parser ให้หน่อย");
        assert_eq!(recs[0].model.as_deref(), Some("claude-sonnet-4"));

        assert_eq!(recs[1].role, "assistant");
        assert_eq!(recs[1].text, "นี่คือโค้ด Rust ครับ");
        assert_eq!(recs[1].ts.as_deref(), Some("1777683605"));

        assert_eq!(recs[2].role, "user");
        assert_eq!(recs[2].text, "ขอบคุณครับ");

        // 2. Single JSON session object containing `messages: [...]`
        let session_path = dir.path().join("session.json");
        let session_json = serde_json::to_string_pretty(&json!({
            "id": "ses-99",
            "model": "qwen2.5-coder-32b",
            "cwd": "/Users/dev/project",
            "messages": [
                {
                    "role": "user",
                    "content": "อธิบาย borrowing ใน Rust",
                    "timestamp": "2026-05-02T02:00:00Z"
                },
                {
                    "role": "assistant",
                    "parts": [{"type": "text", "text": "Borrowing ช่วยให้ยืมค่าโดยไม่ย้าย ownership"}],
                    "timestamp": "2026-05-02T02:00:10Z"
                }
            ]
        }))
        .unwrap();
        fs::write(&session_path, session_json).unwrap();

        let sess_recs = parse_opencode_file(&session_path, "oc-sess-99");
        assert_eq!(sess_recs.len(), 2);
        assert_eq!(sess_recs[0].session, "oc-sess-99");
        assert_eq!(sess_recs[0].role, "user");
        assert_eq!(sess_recs[0].text, "อธิบาย borrowing ใน Rust");
        assert_eq!(sess_recs[0].model.as_deref(), Some("qwen2.5-coder-32b"));
        assert_eq!(sess_recs[0].cwd.as_deref(), Some("/Users/dev/project"));
        assert_eq!(sess_recs[1].role, "assistant");
        assert_eq!(
            sess_recs[1].text,
            "Borrowing ช่วยให้ยืมค่าโดยไม่ย้าย ownership"
        );
    }

    #[test]
    fn test_parse_cursor_file_json_and_jsonl() {
        let dir = tempdir().unwrap();

        // 1. JSON export with `conversation`
        let json_path = dir.path().join("cursor_conv.json");
        let conv_json = serde_json::to_string_pretty(&json!({
            "model": "claude-3.7-sonnet",
            "conversation": [
                {"type": 1, "text": "ช่วยรีแฟกเตอร์ฟังก์ชันนี้", "timestamp": "2026-05-03T08:00:00Z"},
                {"type": 2, "text": "ปรับโครงสร้างให้เรียบร้อยแล้วครับ", "timestamp": "2026-05-03T08:00:12Z"},
                {"type": 3, "text": "unknown bubble type"},
                {"type": 1, "text": "   "}
            ]
        }))
        .unwrap();
        fs::write(&json_path, conv_json).unwrap();

        let recs = parse_cursor_file(&json_path, "cur-1");
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].source, "cursor");
        assert_eq!(recs[0].session, "cur-1");
        assert_eq!(recs[0].role, "user");
        assert_eq!(recs[0].text, "ช่วยรีแฟกเตอร์ฟังก์ชันนี้");
        assert_eq!(recs[0].model.as_deref(), Some("claude-3.7-sonnet"));

        assert_eq!(recs[1].role, "assistant");
        assert_eq!(recs[1].text, "ปรับโครงสร้างให้เรียบร้อยแล้วครับ");

        // 2. JSONL export with `bubbles` + direct bubble + bad UTF-8 + malformed line
        let jsonl_path = dir.path().join("cursor_bubbles.jsonl");
        let mut raw = Vec::new();
        raw.extend_from_slice(
            r#"{"bubbles":[{"type":1,"text":"ถามเรื่องภาษาไทย"},{"type":2,"text":"ตอบเป็นภาษาไทยครับ"}]}"#
                .as_bytes(),
        );
        raw.push(b'\n');
        raw.extend_from_slice(b"broken json line\n");
        raw.extend_from_slice(br#"{"type":1,"text":"direct bubble "#);
        raw.extend_from_slice(&[0xfe, 0xff]);
        raw.extend_from_slice(br#""}"#);
        raw.push(b'\n');
        fs::write(&jsonl_path, raw).unwrap();

        let recs2 = parse_cursor_file(&jsonl_path, "cur-2");
        assert_eq!(recs2.len(), 3);
        assert_eq!(recs2[0].role, "user");
        assert_eq!(recs2[0].text, "ถามเรื่องภาษาไทย");
        assert_eq!(recs2[1].role, "assistant");
        assert_eq!(recs2[1].text, "ตอบเป็นภาษาไทยครับ");
        assert_eq!(recs2[2].role, "user");
        assert!(recs2[2].text.contains("direct bubble"));
        assert!(recs2[2].text.contains('\u{FFFD}'));
    }

    #[test]
    fn test_missing_file_returns_empty() {
        let dir = tempdir().unwrap();
        let missing = dir.path().join("does_not_exist.jsonl");
        assert!(parse_gemini_file(&missing, "s").is_empty());
        assert!(parse_antigravity_file(&missing, "s").is_empty());
        assert!(parse_opencode_file(&missing, "s").is_empty());
        assert!(parse_cursor_file(&missing, "s").is_empty());
        assert!(parse_generic_chat_file(&missing, "ollama", "s").is_empty());
    }

    #[test]
    fn test_empty_and_bom_only_files_return_empty() {
        let dir = tempdir().unwrap();
        for (name, bytes) in [
            ("empty.jsonl", b"".as_slice()),
            ("whitespace.jsonl", b"  \r\n\t\n".as_slice()),
            ("bom_only.jsonl", b"\xEF\xBB\xBF".as_slice()),
        ] {
            let path = dir.path().join(name);
            fs::write(&path, bytes).unwrap();
            assert!(parse_gemini_file(&path, "s").is_empty(), "gemini: {name}");
            assert!(
                parse_antigravity_file(&path, "s").is_empty(),
                "antigravity: {name}"
            );
            assert!(
                parse_opencode_file(&path, "s").is_empty(),
                "opencode: {name}"
            );
            assert!(parse_cursor_file(&path, "s").is_empty(), "cursor: {name}");
            assert!(
                parse_generic_chat_file(&path, "windsurf", "s").is_empty(),
                "generic: {name}"
            );
        }
    }

    #[test]
    fn test_utf8_bom_and_thai_content_all_parsers() {
        const BOM: &[u8] = b"\xEF\xBB\xBF";
        let dir = tempdir().unwrap();

        let write_with_bom = |name: &str, body: &str| {
            let path = dir.path().join(name);
            let mut bytes = Vec::with_capacity(BOM.len() + body.len());
            bytes.extend_from_slice(BOM);
            bytes.extend_from_slice(body.as_bytes());
            fs::write(&path, bytes).unwrap();
            path
        };

        // 1. Gemini (JSONL + pretty-printed single JSON)
        let gem_jsonl = write_with_bom(
            "gem_bom.jsonl",
            concat!(
                r#"{"type":"user","content":"สวัสดีครับ ช่วยตรวจโค้ดภาษาไทยหน่อย"}"#,
                "\n",
                r#"{"type":"gemini","content":"เรียบร้อยครับ ตัวอย่าง: ปัญญาฟอร์จ"}"#,
                "\n"
            ),
        );
        let gem_recs = parse_gemini_file(&gem_jsonl, "gem-bom");
        assert_eq!(gem_recs.len(), 2);
        assert_eq!(gem_recs[0].text, "สวัสดีครับ ช่วยตรวจโค้ดภาษาไทยหน่อย");
        assert_eq!(gem_recs[1].text, "เรียบร้อยครับ ตัวอย่าง: ปัญญาฟอร์จ");

        let gem_pretty = write_with_bom(
            "gem_bom.json",
            &serde_json::to_string_pretty(&json!({
                "messages": [
                    {"type": "user", "content": "ถามแบบ JSON สวยงาม"},
                    {"type": "model", "content": "ตอบกลับเป็นภาษาไทยชัดเจน"}
                ]
            }))
            .unwrap(),
        );
        let gem_pretty_recs = parse_gemini_file(&gem_pretty, "gem-pretty-bom");
        assert_eq!(gem_pretty_recs.len(), 2);
        assert_eq!(gem_pretty_recs[0].text, "ถามแบบ JSON สวยงาม");
        assert_eq!(gem_pretty_recs[1].text, "ตอบกลับเป็นภาษาไทยชัดเจน");

        // 2. Antigravity (JSONL)
        let ag_path = write_with_bom(
            "ag_bom.jsonl",
            concat!(
                r#"{"source":"USER_EXPLICIT","content":"เช็คไฟล์ BOM ภาษาไทยให้ที"}"#,
                "\n",
                r#"{"source":"MODEL","content":"รองรับ UTF-8 BOM แล้วครับ"}"#,
                "\n"
            ),
        );
        let ag_recs = parse_antigravity_file(&ag_path, "ag-bom");
        assert_eq!(ag_recs.len(), 2);
        assert_eq!(ag_recs[0].text, "เช็คไฟล์ BOM ภาษาไทยให้ที");
        assert_eq!(ag_recs[1].text, "รองรับ UTF-8 BOM แล้วครับ");

        // 3. OpenCode (single JSON session + JSONL)
        let oc_json = write_with_bom(
            "oc_bom.json",
            &serde_json::to_string_pretty(&json!({
                "messages": [
                    {"role": "user", "content": "อธิบาย Ownership เป็นภาษาไทย"},
                    {"role": "assistant", "parts": [{"type": "text", "text": "ค่าแต่ละตัวมีเจ้าของเพียงหนึ่งเดียว"}]}
                ]
            }))
            .unwrap(),
        );
        let oc_recs = parse_opencode_file(&oc_json, "oc-bom");
        assert_eq!(oc_recs.len(), 2);
        assert_eq!(oc_recs[0].text, "อธิบาย Ownership เป็นภาษาไทย");
        assert_eq!(oc_recs[1].text, "ค่าแต่ละตัวมีเจ้าของเพียงหนึ่งเดียว");

        let oc_jsonl = write_with_bom(
            "oc_bom.jsonl",
            "{\"role\":\"user\",\"content\":\"ทดสอบ JSONL มี BOM\"}\n",
        );
        let oc_jsonl_recs = parse_opencode_file(&oc_jsonl, "oc-jsonl-bom");
        assert_eq!(oc_jsonl_recs.len(), 1);
        assert_eq!(oc_jsonl_recs[0].text, "ทดสอบ JSONL มี BOM");

        // 4. Cursor (single JSON with `type` + `role` fallback, and JSONL)
        let cur_json = write_with_bom(
            "cur_bom.json",
            &serde_json::to_string_pretty(&json!({
                "conversation": [
                    {"type": 1, "text": "ช่วยแก้ warning ของ clippy"},
                    {"role": "assistant", "text": "เปลี่ยน match เป็น ? เรียบร้อยครับ"}
                ]
            }))
            .unwrap(),
        );
        let cur_recs = parse_cursor_file(&cur_json, "cur-bom");
        assert_eq!(cur_recs.len(), 2);
        assert_eq!(cur_recs[0].role, "user");
        assert_eq!(cur_recs[0].text, "ช่วยแก้ warning ของ clippy");
        assert_eq!(cur_recs[1].role, "assistant");
        assert_eq!(cur_recs[1].text, "เปลี่ยน match เป็น ? เรียบร้อยครับ");

        let cur_jsonl = write_with_bom(
            "cur_bom.jsonl",
            "{\"type\":1,\"text\":\"ข้อความ Cursor JSONL ภาษาไทย\"}\n",
        );
        let cur_jsonl_recs = parse_cursor_file(&cur_jsonl, "cur-jsonl-bom");
        assert_eq!(cur_jsonl_recs.len(), 1);
        assert_eq!(cur_jsonl_recs[0].text, "ข้อความ Cursor JSONL ภาษาไทย");
    }

    #[test]
    fn test_parse_antigravity_roles_and_nested_parts_blocks_thai() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("antigravity_nested.jsonl");
        let lines = [
            json!({
                "source": "SYSTEM",
                "content": "คำสั่งระบบที่ต้องข้าม"
            }),
            json!({
                "source": "USER_EXPLICIT",
                "content": [
                    {"type": "text", "text": "ช่วยวิเคราะห์ข้อมูลชุดนี้หน่อยครับ"},
                    {"parts": [{"type": "text", "text": "เน้นความแม่นยำภาษาไทยเป็นหลัก"}]}
                ],
                "created_at": "2026-06-01T10:00:00Z",
                "model": "gemini-3-pro"
            }),
            json!({
                "source": "MODEL",
                "content": [
                    {"type": "thinking", "text": "กำลังคิดในใจ (ต้องไม่ถูกดึง)"},
                    {"parts": [
                        {"type": "text", "text": "ส่วนที่หนึ่งจาก parts"},
                        {"type": "tool_use", "name": "read_file", "text": "ignored"}
                    ]},
                    {"type": "message", "blocks": [
                        {"text": "ส่วนที่สองจาก blocks"},
                        {"type": "output_text", "text": "สรุปผลเป็นภาษาไทยครบถ้วนครับ"},
                        {"type": "tool_result", "content": "hidden tool output"}
                    ]}
                ],
                "created_at": "2026-06-01T10:00:05Z",
                "model": "gemini-3-pro"
            }),
            json!({
                "source": "USER",
                "content": "ขอตัวอย่างเพิ่มอีกหนึ่งข้อครับ",
                "created_at": "2026-06-01T10:01:00Z"
            }),
            json!({
                "source": "ASSISTANT",
                "content": [
                    {"blocks": [
                        {"type": "text", "text": "ตัวอย่างเพิ่มเติมจาก ASSISTANT"},
                        {"type": "image", "url": "https://example.com/chart.png"}
                    ]}
                ],
                "timestamp": "2026-06-01T10:01:04Z",
                "model": {"name": "gemini-3-flash"}
            }),
        ];
        let body = lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&file_path, format!("{body}\n")).unwrap();

        let recs = parse_antigravity_file(&file_path, "ag-thai-nested");
        assert_eq!(recs.len(), 4);

        assert_eq!(recs[0].source, "antigravity");
        assert_eq!(recs[0].session, "ag-thai-nested");
        assert_eq!(recs[0].role, "user");
        assert_eq!(
            recs[0].text,
            "ช่วยวิเคราะห์ข้อมูลชุดนี้หน่อยครับ\nเน้นความแม่นยำภาษาไทยเป็นหลัก"
        );
        assert_eq!(recs[0].ts.as_deref(), Some("2026-06-01T10:00:00Z"));
        assert_eq!(recs[0].model.as_deref(), Some("gemini-3-pro"));

        assert_eq!(recs[1].role, "assistant");
        assert_eq!(
            recs[1].text,
            "ส่วนที่หนึ่งจาก parts\nส่วนที่สองจาก blocks\nสรุปผลเป็นภาษาไทยครบถ้วนครับ"
        );
        assert_eq!(recs[1].ts.as_deref(), Some("2026-06-01T10:00:05Z"));

        assert_eq!(recs[2].role, "user");
        assert_eq!(recs[2].text, "ขอตัวอย่างเพิ่มอีกหนึ่งข้อครับ");

        assert_eq!(recs[3].role, "assistant");
        assert_eq!(recs[3].text, "ตัวอย่างเพิ่มเติมจาก ASSISTANT");
        assert_eq!(recs[3].ts.as_deref(), Some("2026-06-01T10:01:04Z"));
        assert_eq!(recs[3].model.as_deref(), Some("gemini-3-flash"));
    }

    #[test]
    fn test_parse_generic_chat_file_formats_and_thai() {
        let dir = tempdir().unwrap();

        // 1. Generic / Ollama JSONL with BOM, direct `{role, content}`, Ollama `{message: {...}}`,
        //    nested `parts`, malformed line, and invalid UTF-8 bytes.
        let jsonl_path = dir.path().join("ollama_chat.jsonl");
        let mut raw = Vec::new();
        raw.extend_from_slice(b"\xEF\xBB\xBF");
        raw.extend_from_slice(
            r#"{"role":"system","content":"ซ่อนคำสั่งระบบ"}"#.as_bytes(),
        );
        raw.push(b'\n');
        raw.extend_from_slice(
            r#"{"role":"user","content":"ช่วยอธิบาย LoRA เป็นภาษาไทยแบบสั้นๆ","timestamp":"2026-06-02T08:00:00Z","model":"typhoon2.1-gemma3-12b"}"#
                .as_bytes(),
        );
        raw.push(b'\n');
        raw.extend_from_slice(b"{broken json\n");
        raw.extend_from_slice(
            r#"{"model":"typhoon2.1-gemma3-12b","created_at":"2026-06-02T08:00:03Z","message":{"role":"assistant","content":[{"parts":[{"type":"text","text":"LoRA คือการปรับแต่งน้ำหนักขนาดเล็กเพื่อลดการใช้ VRAM"}]}]}}"#
                .as_bytes(),
        );
        raw.push(b'\n');
        raw.extend_from_slice(r#"{"role":"human","content":"ขอบคุณครับ "#.as_bytes());
        raw.extend_from_slice(&[0xff, 0xfe]);
        raw.extend_from_slice(r#" ดีมาก"}"#.as_bytes());
        raw.push(b'\n');
        fs::write(&jsonl_path, raw).unwrap();

        let ollama_recs = parse_generic_chat_file(&jsonl_path, "ollama", "ol-thai-1");
        assert_eq!(ollama_recs.len(), 3);
        assert_eq!(ollama_recs[0].source, "ollama");
        assert_eq!(ollama_recs[0].session, "ol-thai-1");
        assert_eq!(ollama_recs[0].role, "user");
        assert_eq!(
            ollama_recs[0].text,
            "ช่วยอธิบาย LoRA เป็นภาษาไทยแบบสั้นๆ"
        );
        assert_eq!(
            ollama_recs[0].model.as_deref(),
            Some("typhoon2.1-gemma3-12b")
        );
        assert_eq!(ollama_recs[1].role, "assistant");
        assert_eq!(
            ollama_recs[1].text,
            "LoRA คือการปรับแต่งน้ำหนักขนาดเล็กเพื่อลดการใช้ VRAM"
        );
        assert_eq!(ollama_recs[1].ts.as_deref(), Some("2026-06-02T08:00:03Z"));
        assert_eq!(
            ollama_recs[1].model.as_deref(),
            Some("typhoon2.1-gemma3-12b")
        );
        assert_eq!(ollama_recs[2].role, "user");
        assert!(ollama_recs[2].text.contains("ขอบคุณครับ"));
        assert!(ollama_recs[2].text.contains('\u{FFFD}'));

        // 2. Windsurf-style single JSON object with `{messages: [...]}`
        let windsurf_path = dir.path().join("windsurf_session.json");
        let windsurf_json = serde_json::to_string_pretty(&json!({
            "model": "claude-sonnet-4",
            "cwd": "/Users/dev/panyaforge",
            "messages": [
                {"role": "user", "content": "สร้างเทสต์สำหรับตัวเก็บข้อมูลภาษาไทย"},
                {"role": "assistant", "content": "เพิ่มยูนิตเทสต์เรียบร้อยแล้วครับ", "timestamp": "2026-06-02T09:00:00Z"}
            ]
        }))
        .unwrap();
        fs::write(&windsurf_path, windsurf_json).unwrap();

        let ws_recs = parse_generic_chat_file(&windsurf_path, "windsurf", "ws-1");
        assert_eq!(ws_recs.len(), 2);
        assert_eq!(ws_recs[0].source, "windsurf");
        assert_eq!(ws_recs[0].session, "ws-1");
        assert_eq!(ws_recs[0].role, "user");
        assert_eq!(ws_recs[0].text, "สร้างเทสต์สำหรับตัวเก็บข้อมูลภาษาไทย");
        assert_eq!(ws_recs[0].model.as_deref(), Some("claude-sonnet-4"));
        assert_eq!(ws_recs[0].cwd.as_deref(), Some("/Users/dev/panyaforge"));
        assert_eq!(ws_recs[1].role, "assistant");
        assert_eq!(ws_recs[1].text, "เพิ่มยูนิตเทสต์เรียบร้อยแล้วครับ");
        assert_eq!(ws_recs[1].ts.as_deref(), Some("2026-06-02T09:00:00Z"));

        // 3. Continue-style single JSON object with `{workspaceDirectory, history: [{message: ...}]}`
        let continue_path = dir.path().join("continue_session.json");
        let continue_json = serde_json::to_string_pretty(&json!({
            "workspaceDirectory": "/Users/dev/thai-llm",
            "history": [
                {"message": {"role": "user", "content": "ตรวจสอบฟังก์ชันนี้ให้หน่อย"}},
                {"message": {"role": "assistant", "content": [{"blocks": [{"type": "text", "text": "โค้ดสะอาดและรองรับภาษาไทยครับ"}]}]}}
            ]
        }))
        .unwrap();
        fs::write(&continue_path, continue_json).unwrap();

        let cont_recs = parse_generic_chat_file(&continue_path, "continue", "cont-1");
        assert_eq!(cont_recs.len(), 2);
        assert_eq!(cont_recs[0].source, "continue");
        assert_eq!(cont_recs[0].cwd.as_deref(), Some("/Users/dev/thai-llm"));
        assert_eq!(cont_recs[0].text, "ตรวจสอบฟังก์ชันนี้ให้หน่อย");
        assert_eq!(cont_recs[1].role, "assistant");
        assert_eq!(cont_recs[1].text, "โค้ดสะอาดและรองรับภาษาไทยครับ");

        // 4. Top-level JSON array of `{role, content}` entries
        let array_path = dir.path().join("array_chat.json");
        let array_json = serde_json::to_string_pretty(&json!([
            {"role": "user", "content": "สวัสดีจากอาเรย์"},
            {"role": "ai", "content": "สวัสดีครับ ยินดีช่วยเหลือ"}
        ]))
        .unwrap();
        fs::write(&array_path, array_json).unwrap();

        let arr_recs = parse_generic_chat_file(&array_path, "generic", "arr-1");
        assert_eq!(arr_recs.len(), 2);
        assert_eq!(arr_recs[0].source, "generic");
        assert_eq!(arr_recs[0].role, "user");
        assert_eq!(arr_recs[0].text, "สวัสดีจากอาเรย์");
        assert_eq!(arr_recs[1].role, "assistant");
        assert_eq!(arr_recs[1].text, "สวัสดีครับ ยินดีช่วยเหลือ");
    }

    #[test]
    fn test_parse_gemini_preserves_cwd_from_project_root_and_json_fields() {
        let dir = tempdir().unwrap();

        // 1. Standard Gemini CLI layout: .gemini/tmp/<hash>/.project_root + chats/<session>.jsonl
        let hash_dir = dir.path().join(".gemini").join("tmp").join("proj_hash_th");
        let chats_dir = hash_dir.join("chats");
        fs::create_dir_all(&chats_dir).unwrap();
        let thai_root = "/Users/dev/โปรเจกต์ลับ/ลูกค้า-ก";
        let mut dot_root = b"\xEF\xBB\xBF".to_vec();
        dot_root.extend_from_slice(format!("  {thai_root}  \r\n").as_bytes());
        fs::write(hash_dir.join(".project_root"), dot_root).unwrap();

        let chat_jsonl = chats_dir.join("session-th.jsonl");
        fs::write(
            &chat_jsonl,
            concat!(
                r#"{"type":"user","content":"สรุปงานโปรเจกต์ลับให้หน่อยครับ"}"#,
                "\n",
                r#"{"type":"gemini","content":"เรียบร้อยครับ นี่คือสรุป"}"#,
                "\n"
            ),
        )
        .unwrap();

        let recs = parse_gemini_file(&chat_jsonl, "gem-dotroot");
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].cwd.as_deref(), Some(thai_root));
        assert_eq!(recs[1].cwd.as_deref(), Some(thai_root));
        assert!(crate::collect::is_cwd_excluded(
            recs[0].cwd.as_deref().unwrap(),
            &[std::path::PathBuf::from("/Users/dev/โปรเจกต์ลับ")]
        ));

        // 2. Single JSON session with explicit `projectRoot` overriding sibling `.project_root`,
        //    formatted with one-line message objects and an empty-whitespace `cwd` on assistant.
        let json_dir = dir.path().join("gemini_json_override");
        fs::create_dir_all(&json_dir).unwrap();
        fs::write(json_dir.join(".project_root"), "/Users/dev/fallback-root\n").unwrap();
        let json_path = json_dir.join("session.json");
        let json_body = concat!(
            "{\n",
            "  \"projectRoot\": \"/Users/dev/งานลูกค้า/โฟลเดอร์หลัก\",\n",
            "  \"model\": \"gemini-2.5-pro\",\n",
            "  \"messages\": [\n",
            "    {\"type\":\"user\",\"content\":\"เช็คเส้นทางโฟลเดอร์\"},\n",
            "    {\"type\":\"gemini\",\"cwd\":\"   \",\"content\":\"ยังคงโฟลเดอร์เดิมไว้ครบ\"}\n",
            "  ]\n",
            "}\n"
        );
        fs::write(&json_path, json_body).unwrap();

        let json_recs = parse_gemini_file(&json_path, "gem-json-override");
        assert_eq!(json_recs.len(), 2);
        assert_eq!(
            json_recs[0].cwd.as_deref(),
            Some("/Users/dev/งานลูกค้า/โฟลเดอร์หลัก")
        );
        assert_eq!(
            json_recs[1].cwd.as_deref(),
            Some("/Users/dev/งานลูกค้า/โฟลเดอร์หลัก")
        );
        assert_eq!(json_recs[0].model.as_deref(), Some("gemini-2.5-pro"));
        assert_eq!(json_recs[1].model.as_deref(), Some("gemini-2.5-pro"));

        // 3. JSONL without `.project_root`: header `workingDirectory` + mid-session `workspacePath`
        //    and backfill when only a later message carries `cwd`.
        let plain_dir = dir.path().join("gemini_plain");
        fs::create_dir_all(&plain_dir).unwrap();
        let header_jsonl = plain_dir.join("header_and_switch.jsonl");
        fs::write(
            &header_jsonl,
            concat!(
                r#"{"type":"session","workingDirectory":"/Users/dev/งานแรก"}"#,
                "\n",
                r#"{"type":"user","content":"คำถามหนึ่ง"}"#,
                "\n",
                r#"{"type":"gemini","content":"คำตอบหนึ่ง"}"#,
                "\n",
                r#"{"type":"user","workspacePath":"/Users/dev/งานสอง","content":"สลับโฟลเดอร์"}"#,
                "\n",
                r#"{"type":"gemini","content":"รับทราบครับ"}"#,
                "\n"
            ),
        )
        .unwrap();

        let switch_recs = parse_gemini_file(&header_jsonl, "gem-switch");
        assert_eq!(switch_recs.len(), 4);
        assert_eq!(switch_recs[0].cwd.as_deref(), Some("/Users/dev/งานแรก"));
        assert_eq!(switch_recs[1].cwd.as_deref(), Some("/Users/dev/งานแรก"));
        assert_eq!(switch_recs[2].cwd.as_deref(), Some("/Users/dev/งานสอง"));
        assert_eq!(switch_recs[3].cwd.as_deref(), Some("/Users/dev/งานสอง"));

        let backfill_jsonl = plain_dir.join("backfill.jsonl");
        fs::write(
            &backfill_jsonl,
            concat!(
                r#"{"type":"user","content":"เริ่มก่อนมี cwd"}"#,
                "\n",
                r#"{"type":"gemini","cwd":"/Users/dev/ย้อนหลัง","content":"มี cwd ตอนตอบ"}"#,
                "\n"
            ),
        )
        .unwrap();
        let backfill_recs = parse_gemini_file(&backfill_jsonl, "gem-backfill");
        assert_eq!(backfill_recs.len(), 2);
        assert_eq!(backfill_recs[0].cwd.as_deref(), Some("/Users/dev/ย้อนหลัง"));
        assert_eq!(backfill_recs[1].cwd.as_deref(), Some("/Users/dev/ย้อนหลัง"));
    }

    #[test]
    fn test_parse_antigravity_propagates_cwd_across_session_including_thai() {
        let dir = tempdir().unwrap();

        // 1. SYSTEM header sets workspacePath; blank cwd on MODEL must not wipe it;
        //    later USER message switches workingDirectory and propagates to ASSISTANT.
        let path = dir.path().join("ag_cwd.jsonl");
        let lines = [
            json!({
                "source": "SYSTEM",
                "workspacePath": "/Users/dev/งานวิจัย/ข้อมูลลับ",
                "content": "system context"
            }),
            json!({
                "source": "USER_EXPLICIT",
                "content": "ช่วยตรวจสโคปโฟลเดอร์ภาษาไทยครับ"
            }),
            json!({
                "source": "MODEL",
                "cwd": "  ",
                "content": "ตรวจสอบเรียบร้อยครับ"
            }),
            json!({
                "source": "USER",
                "workingDirectory": "/Users/dev/งานวิจัย/สาขาใหม่",
                "content": "ย้ายมาอีกโฟลเดอร์แล้วครับ"
            }),
            json!({
                "source": "ASSISTANT",
                "content": "อัปเดตโฟลเดอร์ใหม่เรียบร้อยครับ"
            }),
        ];
        let body = lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&path, format!("{body}\n")).unwrap();

        let recs = parse_antigravity_file(&path, "ag-cwd-1");
        assert_eq!(recs.len(), 4);
        assert_eq!(recs[0].cwd.as_deref(), Some("/Users/dev/งานวิจัย/ข้อมูลลับ"));
        assert_eq!(recs[1].cwd.as_deref(), Some("/Users/dev/งานวิจัย/ข้อมูลลับ"));
        assert_eq!(recs[2].cwd.as_deref(), Some("/Users/dev/งานวิจัย/สาขาใหม่"));
        assert_eq!(recs[3].cwd.as_deref(), Some("/Users/dev/งานวิจัย/สาขาใหม่"));

        // 2. Backfill when only the assistant record carries `projectRoot`.
        let backfill_path = dir.path().join("ag_backfill.jsonl");
        fs::write(
            &backfill_path,
            concat!(
                r#"{"source":"USER","content":"ถามก่อน"}"#,
                "\n",
                r#"{"source":"MODEL","projectRoot":"/Users/dev/โปรเจกต์ไทย","content":"ตอบพร้อมโฟลเดอร์"}"#,
                "\n"
            ),
        )
        .unwrap();
        let backfilled = parse_antigravity_file(&backfill_path, "ag-cwd-2");
        assert_eq!(backfilled.len(), 2);
        assert_eq!(backfilled[0].cwd.as_deref(), Some("/Users/dev/โปรเจกต์ไทย"));
        assert_eq!(backfilled[1].cwd.as_deref(), Some("/Users/dev/โปรเจกต์ไทย"));
    }

    #[test]
    fn test_parse_opencode_windsurf_continue_cursor_propagate_cwd_thai() {
        let dir = tempdir().unwrap();

        // 1. OpenCode JSONL: first user carries `directory`, assistant omits it.
        let oc_jsonl = dir.path().join("opencode_cwd.jsonl");
        fs::write(
            &oc_jsonl,
            concat!(
                r#"{"role":"user","directory":"/Users/dev/คลังโค้ด/opencode-ไทย","content":"ตรวจไฟล์นี้"}"#,
                "\n",
                r#"{"role":"assistant","content":"เรียบร้อยครับ"}"#,
                "\n"
            ),
        )
        .unwrap();
        let oc_recs = parse_opencode_file(&oc_jsonl, "oc-cwd-jsonl");
        assert_eq!(oc_recs.len(), 2);
        assert_eq!(
            oc_recs[0].cwd.as_deref(),
            Some("/Users/dev/คลังโค้ด/opencode-ไทย")
        );
        assert_eq!(
            oc_recs[1].cwd.as_deref(),
            Some("/Users/dev/คลังโค้ด/opencode-ไทย")
        );

        // 2. OpenCode JSON session: nested `path.cwd`.
        let oc_json = dir.path().join("opencode_nested.json");
        fs::write(
            &oc_json,
            serde_json::to_string_pretty(&json!({
                "path": {"cwd": "/Users/dev/คลังโค้ด/ซ้อน"},
                "messages": [
                    {"role": "user", "content": "ถาม"},
                    {"role": "assistant", "content": "ตอบ"}
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let oc_nested = parse_opencode_file(&oc_json, "oc-cwd-nested");
        assert_eq!(oc_nested.len(), 2);
        assert_eq!(
            oc_nested[0].cwd.as_deref(),
            Some("/Users/dev/คลังโค้ด/ซ้อน")
        );
        assert_eq!(
            oc_nested[1].cwd.as_deref(),
            Some("/Users/dev/คลังโค้ด/ซ้อน")
        );

        // 3. Windsurf JSONL: system header carries `workspacePath`, messages omit it.
        let ws_jsonl = dir.path().join("windsurf_cwd.jsonl");
        fs::write(
            &ws_jsonl,
            concat!(
                r#"{"role":"system","workspacePath":"/Users/dev/เวิร์กสเปซ/windsurf","content":"sys"}"#,
                "\n",
                r#"{"role":"user","content":"เริ่มงาน"}"#,
                "\n",
                r#"{"role":"assistant","cwd":"","content":"พร้อมแล้วครับ"}"#,
                "\n"
            ),
        )
        .unwrap();
        let ws_recs = parse_generic_chat_file(&ws_jsonl, "windsurf", "ws-cwd");
        assert_eq!(ws_recs.len(), 2);
        assert_eq!(
            ws_recs[0].cwd.as_deref(),
            Some("/Users/dev/เวิร์กสเปซ/windsurf")
        );
        assert_eq!(
            ws_recs[1].cwd.as_deref(),
            Some("/Users/dev/เวิร์กสเปซ/windsurf")
        );

        // 4. Continue JSON array: backfill from second item's `workspaceDirectory`.
        let cont_arr = dir.path().join("continue_arr.json");
        fs::write(
            &cont_arr,
            serde_json::to_string_pretty(&json!([
                {"role": "user", "content": "คำถามก่อนมีโฟลเดอร์"},
                {
                    "role": "assistant",
                    "workspaceDirectory": "/Users/dev/เวิร์กสเปซ/continue",
                    "content": "คำตอบที่มีโฟลเดอร์"
                }
            ]))
            .unwrap(),
        )
        .unwrap();
        let cont_recs = parse_generic_chat_file(&cont_arr, "continue", "cont-arr");
        assert_eq!(cont_recs.len(), 2);
        assert_eq!(
            cont_recs[0].cwd.as_deref(),
            Some("/Users/dev/เวิร์กสเปซ/continue")
        );
        assert_eq!(
            cont_recs[1].cwd.as_deref(),
            Some("/Users/dev/เวิร์กสเปซ/continue")
        );

        // 5. Cursor JSON tabs & JSONL: propagate `workspacePath` and `cwd` across bubbles.
        let cur_json = dir.path().join("cursor_tabs.json");
        fs::write(
            &cur_json,
            serde_json::to_string_pretty(&json!({
                "tabs": [
                    {
                        "bubbles": [
                            {"type": 1, "workspacePath": "/Users/dev/เคอร์เซอร์/โปรเจกต์", "text": "ถามในแท็บ"},
                            {"type": 2, "cwd": "   ", "text": "ตอบในแท็บ"}
                        ]
                    }
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let cur_recs = parse_cursor_file(&cur_json, "cur-tabs");
        assert_eq!(cur_recs.len(), 2);
        assert_eq!(
            cur_recs[0].cwd.as_deref(),
            Some("/Users/dev/เคอร์เซอร์/โปรเจกต์")
        );
        assert_eq!(
            cur_recs[1].cwd.as_deref(),
            Some("/Users/dev/เคอร์เซอร์/โปรเจกต์")
        );

        let cur_jsonl = dir.path().join("cursor_lines.jsonl");
        fs::write(
            &cur_jsonl,
            concat!(
                r#"{"type":1,"cwd":"/Users/dev/เคอร์เซอร์/งาน","text":"ถามบรรทัดแรก"}"#,
                "\n",
                r#"{"type":2,"text":"ตอบบรรทัดสอง"}"#,
                "\n"
            ),
        )
        .unwrap();
        let cur_line_recs = parse_cursor_file(&cur_jsonl, "cur-lines");
        assert_eq!(cur_line_recs.len(), 2);
        assert_eq!(
            cur_line_recs[0].cwd.as_deref(),
            Some("/Users/dev/เคอร์เซอร์/งาน")
        );
        assert_eq!(
            cur_line_recs[1].cwd.as_deref(),
            Some("/Users/dev/เคอร์เซอร์/งาน")
        );
    }
}
