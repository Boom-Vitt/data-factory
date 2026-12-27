use crate::types::{MessageRecord, ToolCallRecord};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

const SOURCE_NAME: &str = "claude-code";
const MAX_TOOL_RESULT_CHARS: usize = 2000;
const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
const LINE_BUF_SHRINK_THRESHOLD: usize = 256 * 1024;
const LINE_BUF_KEEP_CAPACITY: usize = 64 * 1024;

/// Extract plain text from a Claude/Anthropic message `content` field.
///
/// Handles either a raw string or an array of content blocks where `type` is
/// absent or one of `"text"`, `"input_text"`, or `"output_text"`, joining
/// matched blocks with `"\n"`. Tool calls, tool results, thinking blocks, and
/// images are ignored.
pub fn extract_text_from_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let type_ok = match obj.get("type") {
                    None => true,
                    Some(v) => matches!(v.as_str(), Some("text" | "input_text" | "output_text")),
                };
                if type_ok {
                    if let Some(text) = obj.get("text").and_then(Value::as_str) {
                        parts.push(text);
                    }
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn extract_tool_calls_with_ids(content: &Value) -> Vec<(Option<String>, ToolCallRecord)> {
    let Some(items) = content.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj.get("type").and_then(Value::as_str) != Some("tool_use") {
            continue;
        }
        let Some(name) = obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let arguments = match obj.get("input") {
            Some(input) => serde_json::to_string(input).unwrap_or_else(|_| "{}".to_string()),
            None => "{}".to_string(),
        };
        out.push((
            id,
            ToolCallRecord {
                name: name.to_string(),
                arguments,
                result: None,
            },
        ));
    }
    out
}

/// Extract Anthropic `{"type": "tool_use", "name": ..., "input": ...}` blocks
/// from a message `content` value, serializing `input` as compact JSON.
pub fn extract_tool_calls_from_content(content: &Value) -> Vec<ToolCallRecord> {
    extract_tool_calls_with_ids(content)
        .into_iter()
        .map(|(_, tc)| tc)
        .collect()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => {
            let mut out = String::with_capacity(byte_idx + 3);
            out.push_str(&s[..byte_idx]);
            out.push_str("...");
            out
        }
        None => s.to_string(),
    }
}

fn is_text_block_obj(obj: &serde_json::Map<String, Value>) -> bool {
    match obj.get("type") {
        None => obj.len() == 1 && obj.contains_key("text"),
        Some(v) => matches!(v.as_str(), Some("text" | "input_text" | "output_text")),
    }
}

struct BoundedJsonWriter {
    buf: Vec<u8>,
    max_chars: usize,
    char_count: usize,
    truncated: bool,
}

impl BoundedJsonWriter {
    fn new(max_chars: usize) -> Self {
        Self {
            buf: Vec::new(),
            max_chars,
            char_count: 0,
            truncated: false,
        }
    }

    fn into_string(self) -> String {
        String::from_utf8(self.buf)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }
}

impl Write for BoundedJsonWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.truncated {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "limit reached"));
        }
        for &b in data {
            // In valid UTF-8, a byte starts a new char iff it is not a continuation byte (10xxxxxx).
            if (b & 0xC0) != 0x80 {
                if self.char_count == self.max_chars {
                    self.truncated = true;
                    return Err(io::Error::new(io::ErrorKind::WriteZero, "limit reached"));
                }
                self.char_count += 1;
            }
            self.buf.push(b);
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn serialize_json_bounded(
    obj: &serde_json::Map<String, Value>,
    max_chars: usize,
) -> (String, bool) {
    let mut writer = BoundedJsonWriter::new(max_chars);
    if serde_json::to_writer(&mut writer, obj).is_err() && !writer.truncated {
        return (String::new(), false);
    }
    let truncated = writer.truncated;
    (writer.into_string(), truncated)
}

struct ToolResultCollector {
    out: String,
    max_chars: usize,
    char_count: usize,
    truncated: bool,
}

impl ToolResultCollector {
    fn new(max_chars: usize) -> Self {
        Self {
            out: String::new(),
            max_chars,
            char_count: 0,
            truncated: false,
        }
    }

    fn push_str_part(&mut self, part: &str) {
        if self.truncated || part.trim().is_empty() {
            return;
        }
        if !self.out.is_empty() {
            if self.char_count == self.max_chars {
                self.truncated = true;
                return;
            }
            self.out.push('\n');
            self.char_count += 1;
        }
        let slice = if self.out.is_empty() {
            part.trim_start()
        } else {
            part
        };
        let rem = self.max_chars - self.char_count;
        match slice.char_indices().nth(rem) {
            Some((byte_idx, _)) => {
                let will_truncate = !slice[byte_idx..].trim().is_empty();
                let reserve_len = if will_truncate {
                    byte_idx + 3
                } else {
                    byte_idx
                };
                self.out.reserve(reserve_len);
                self.out.push_str(&slice[..byte_idx]);
                self.char_count = self.max_chars;
                if will_truncate {
                    self.truncated = true;
                }
            }
            None => {
                self.out.push_str(slice);
                self.char_count += slice.chars().count();
            }
        }
    }

    fn push_value(&mut self, value: &Value) {
        if self.truncated {
            return;
        }
        match value {
            Value::Null => {}
            Value::String(s) => self.push_str_part(s),
            Value::Bool(b) => self.push_str_part(if *b { "true" } else { "false" }),
            Value::Number(n) => {
                let s = n.to_string();
                self.push_str_part(&s);
            }
            Value::Object(obj) => {
                if obj.is_empty() || obj.get("type").and_then(Value::as_str) == Some("image") {
                    return;
                }
                if is_text_block_obj(obj) {
                    if let Some(text) = obj.get("text").and_then(Value::as_str) {
                        self.push_str_part(text);
                        return;
                    }
                }
                if !self.out.is_empty() {
                    if self.char_count == self.max_chars {
                        self.truncated = true;
                        return;
                    }
                    self.out.push('\n');
                    self.char_count += 1;
                }
                let rem = self.max_chars - self.char_count;
                let (json_part, was_truncated) = serialize_json_bounded(obj, rem);
                if json_part.is_empty() && !was_truncated {
                    if self.out.ends_with('\n') && self.char_count > 0 {
                        self.out.pop();
                        self.char_count -= 1;
                    }
                    return;
                }
                self.char_count += json_part.chars().count();
                self.out.push_str(&json_part);
                if was_truncated {
                    self.truncated = true;
                }
            }
            Value::Array(items) => {
                for item in items {
                    if self.truncated {
                        break;
                    }
                    self.push_value(item);
                }
            }
        }
    }

    fn finish(mut self) -> Option<String> {
        if self.truncated {
            self.out.push_str("...");
            return Some(self.out);
        }
        let trimmed_len = self.out.trim_end().len();
        self.out.truncate(trimmed_len);
        if self.out.is_empty() {
            None
        } else {
            Some(self.out)
        }
    }
}

fn extract_tool_result_snippet(value: &Value, max_chars: usize) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(truncate_chars(trimmed, max_chars))
            }
        }
        Value::Bool(b) => Some(truncate_chars(if *b { "true" } else { "false" }, max_chars)),
        Value::Number(n) => Some(truncate_chars(&n.to_string(), max_chars)),
        Value::Object(obj) => {
            if obj.is_empty() || obj.get("type").and_then(Value::as_str) == Some("image") {
                return None;
            }
            if is_text_block_obj(obj) {
                if let Some(text) = obj.get("text").and_then(Value::as_str) {
                    let trimmed = text.trim();
                    return if trimmed.is_empty() {
                        None
                    } else {
                        Some(truncate_chars(trimmed, max_chars))
                    };
                }
            }
            let (mut text, truncated) = serialize_json_bounded(obj, max_chars);
            if text.is_empty() && !truncated {
                return None;
            }
            if truncated {
                text.push_str("...");
            }
            Some(text)
        }
        Value::Array(_) => {
            let mut collector = ToolResultCollector::new(max_chars);
            collector.push_value(value);
            collector.finish()
        }
    }
}

fn attach_tool_results(
    content: &Value,
    records: &mut [MessageRecord],
    pending_tool_ids: &mut HashMap<String, (usize, usize)>,
) {
    let items: &[Value] = match content {
        Value::Array(arr) => arr.as_slice(),
        Value::Object(_) => std::slice::from_ref(content),
        _ => return,
    };
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj.get("type").and_then(Value::as_str) != Some("tool_result") {
            continue;
        }
        let Some(snippet) = obj
            .get("content")
            .and_then(|v| extract_tool_result_snippet(v, MAX_TOOL_RESULT_CHARS))
            .or_else(|| {
                obj.get("error")
                    .and_then(|v| extract_tool_result_snippet(v, MAX_TOOL_RESULT_CHARS))
            })
        else {
            continue;
        };

        if let Some(tool_use_id) = obj
            .get("tool_use_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            if let Some((rec_idx, tc_idx)) = pending_tool_ids.remove(tool_use_id) {
                if let Some(tc) = records
                    .get_mut(rec_idx)
                    .and_then(|r| r.tool_calls.get_mut(tc_idx))
                {
                    tc.result = Some(snippet);
                }
            }
            continue;
        }

        // Fallback when tool_use_id is absent: attach to the first unfilled tool_call
        // in the immediately preceding assistant turn(s), stopping at any prior user turn.
        for rec in records.iter_mut().rev() {
            if rec.role == "user" {
                break;
            }
            if rec.role == "assistant" {
                if let Some(tc) = rec.tool_calls.iter_mut().find(|tc| tc.result.is_none()) {
                    tc.result = Some(snippet);
                    break;
                }
            }
        }
    }
}

enum LineRead {
    Eof,
    Ok,
    Oversized,
}

fn read_bounded_line<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>, max_bytes: usize) -> LineRead {
    buf.clear();
    if buf.capacity() > LINE_BUF_SHRINK_THRESHOLD {
        buf.shrink_to(LINE_BUF_KEEP_CAPACITY);
    }

    let mut read_any = false;
    let mut oversized = false;

    loop {
        let available = match reader.fill_buf() {
            Ok([]) => {
                if !read_any {
                    return LineRead::Eof;
                }
                return if oversized {
                    LineRead::Oversized
                } else {
                    LineRead::Ok
                };
            }
            Ok(chunk) => chunk,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return LineRead::Eof,
        };

        read_any = true;
        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take_len = newline_pos.map_or(available.len(), |pos| pos + 1);

        if !oversized {
            if buf.len().saturating_add(take_len) > max_bytes {
                oversized = true;
                buf.clear();
                if buf.capacity() > LINE_BUF_SHRINK_THRESHOLD {
                    buf.shrink_to(LINE_BUF_KEEP_CAPACITY);
                }
            } else {
                buf.extend_from_slice(&available[..take_len]);
            }
        }

        reader.consume(take_len);

        if newline_pos.is_some() {
            return if oversized {
                LineRead::Oversized
            } else {
                LineRead::Ok
            };
        }
    }
}

fn parse_claude_reader<R: BufRead>(
    mut reader: R,
    session_id: &str,
    max_line_bytes: usize,
) -> Vec<MessageRecord> {
    let mut records: Vec<MessageRecord> = Vec::new();
    let mut pending_tool_ids: HashMap<String, (usize, usize)> = HashMap::new();
    let mut buf = Vec::new();

    loop {
        match read_bounded_line(&mut reader, &mut buf, max_line_bytes) {
            LineRead::Eof => break,
            LineRead::Oversized => continue,
            LineRead::Ok => {}
        }

        let line = String::from_utf8_lossy(&buf);
        let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };

        let rec_type = obj.get("type").and_then(Value::as_str);
        if !matches!(rec_type, Some("user" | "assistant")) {
            continue;
        }
        if obj.get("isMeta").and_then(Value::as_bool).unwrap_or(false) {
            continue;
        }
        let Some(msg) = obj.get("message").and_then(Value::as_object) else {
            continue;
        };
        let Some(role) = msg
            .get("role")
            .and_then(Value::as_str)
            .filter(|r| matches!(*r, "user" | "assistant"))
        else {
            continue;
        };

        let content = msg.get("content").unwrap_or(&Value::Null);
        let text = extract_text_from_content(content);
        let ts = obj
            .get("timestamp")
            .and_then(Value::as_str)
            .map(String::from);
        let model = msg.get("model").and_then(Value::as_str).map(String::from);
        let cwd = obj.get("cwd").and_then(Value::as_str).map(String::from);

        if role == "user" {
            attach_tool_results(content, &mut records, &mut pending_tool_ids);
            if text.trim().is_empty() {
                continue;
            }
            records.push(MessageRecord {
                source: SOURCE_NAME.to_string(),
                session: session_id.to_string(),
                role: "user".to_string(),
                text,
                ts,
                model,
                cwd,
                tool_calls: Vec::new(),
            });
        } else {
            let extracted = extract_tool_calls_with_ids(content);
            if text.trim().is_empty() && extracted.is_empty() {
                continue;
            }
            let rec_idx = records.len();
            let mut tool_calls = Vec::with_capacity(extracted.len());
            for (tc_idx, (maybe_id, tc)) in extracted.into_iter().enumerate() {
                if let Some(id) = maybe_id {
                    pending_tool_ids.insert(id, (rec_idx, tc_idx));
                }
                tool_calls.push(tc);
            }
            records.push(MessageRecord {
                source: SOURCE_NAME.to_string(),
                session: session_id.to_string(),
                role: "assistant".to_string(),
                text,
                ts,
                model,
                cwd,
                tool_calls,
            });
        }
    }

    records
}

/// Parse a Claude Code JSONL transcript file into `MessageRecord`s.
///
/// Reads line-by-line via raw bytes bounded to `MAX_LINE_BYTES` (16 MiB) and
/// `String::from_utf8_lossy` (stripping leading UTF-8 BOM `\u{feff}` on each
/// line) so oversized blobs (e.g., pasted base64 images), BOM-prefixed files,
/// invalid UTF-8, or malformed JSON lines never exhaust memory or abort
/// parsing. Attaches user `tool_result` snippets (including nested JSON or
/// error objects) back onto the matching preceding assistant
/// `ToolCallRecord.result` without emitting empty user prompts.
pub fn parse_claude_file(path: &Path, session_id: &str) -> Vec<MessageRecord> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    parse_claude_reader(BufReader::new(file), session_id, MAX_LINE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn test_extract_text_from_content_variants() {
        assert_eq!(extract_text_from_content(&json!("hello")), "hello");
        assert_eq!(extract_text_from_content(&json!(null)), "");
        assert_eq!(extract_text_from_content(&json!(42)), "");

        let blocks = json!([
            {"text": "no type"},
            {"type": "text", "text": "plain"},
            {"type": "input_text", "text": "in"},
            {"type": "output_text", "text": "out"},
            {"type": "thinking", "thinking": "secret"},
            {"type": "tool_use", "name": "Read", "input": {"path": "a"}},
            {"type": "tool_result", "content": "ignored"},
            {"type": "image", "source": {}},
            {"type": null, "text": "null type ignored"}
        ]);
        assert_eq!(
            extract_text_from_content(&blocks),
            "no type\nplain\nin\nout"
        );
    }

    #[test]
    fn test_extract_tool_calls_from_content() {
        let blocks = json!([
            {"type": "text", "text": "running"},
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"cmd": "ls -la"}},
            {"type": "tool_use", "id": "t2", "name": "Ping"},
            {"type": "tool_use", "name": "", "input": {"x": 1}},
            {"type": "tool_result", "content": "ok"}
        ]);
        let calls = extract_tool_calls_from_content(&blocks);
        assert_eq!(
            calls,
            vec![
                ToolCallRecord {
                    name: "Bash".to_string(),
                    arguments: r#"{"cmd":"ls -la"}"#.to_string(),
                    result: None,
                },
                ToolCallRecord {
                    name: "Ping".to_string(),
                    arguments: "{}".to_string(),
                    result: None,
                },
            ]
        );
    }

    #[test]
    fn test_claude_fixture_parity() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("s1.jsonl");
        let rows = [
            json!({"type": "user", "timestamp": "t1", "cwd": "/w", "message": {"role": "user", "content": concat!("hi sk-", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")}}),
            json!({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}}),
            json!({"type": "user", "message": {"role": "user", "content": "<task-notification>done</task-notification>"}}),
            json!({"type": "user", "isMeta": true, "message": {"role": "user", "content": "injected"}}),
            json!({"type": "assistant", "message": {"role": "assistant", "model": "m", "content": [
                {"type": "thinking", "thinking": "hm"},
                {"type": "text", "text": "hello"}
            ]}}),
            json!({"type": "api-request-blob", "message": {"role": "user", "content": "noise"}}),
        ];
        let mut content = rows
            .iter()
            .map(|r| format!("{}\n", serde_json::to_string(r).unwrap()))
            .collect::<String>();
        content.push_str("not json\n");
        fs::write(&path, content).unwrap();

        let recs = parse_claude_file(&path, "s1");
        assert_eq!(recs.len(), 3);

        // Record 0: normal user message
        assert_eq!(recs[0].source, "claude-code");
        assert_eq!(recs[0].session, "s1");
        assert_eq!(recs[0].role, "user");
        assert_eq!(recs[0].text, concat!("hi sk-", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"));
        assert_eq!(recs[0].ts.as_deref(), Some("t1"));
        assert_eq!(recs[0].cwd.as_deref(), Some("/w"));

        // Record 1: harness tag preserved at parser layer (pure tool_result & isMeta dropped)
        assert_eq!(recs[1].role, "user");
        assert_eq!(recs[1].text, "<task-notification>done</task-notification>");

        // Record 2: assistant message with thinking stripped and model preserved
        assert_eq!(recs[2].role, "assistant");
        assert_eq!(recs[2].text, "hello");
        assert_eq!(recs[2].model.as_deref(), Some("m"));
    }

    #[test]
    fn test_tool_use_and_tool_result_capture() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("tools.jsonl");
        let rows = [
            json!({
                "type": "user",
                "timestamp": "2026-01-01T00:00:00Z",
                "cwd": "/repo",
                "message": {"role": "user", "content": "check Cargo.toml and src/lib.rs"}
            }),
            json!({
                "type": "assistant",
                "timestamp": "2026-01-01T00:00:01Z",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": "Inspecting both files."},
                        {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "Cargo.toml"}},
                        {"type": "tool_use", "id": "toolu_2", "name": "Read", "input": {"path": "src/lib.rs"}}
                    ]
                }
            }),
            // Pure tool_result user message (out-of-order IDs + array content) must NOT emit an empty user record
            json!({
                "type": "user",
                "timestamp": "2026-01-01T00:00:02Z",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_2", "content": [{"type": "text", "text": "pub mod types;"}]},
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "[package]\nname = \"panyaforge\""}
                    ]
                }
            }),
            // Assistant with tool_use only (no text) and no id -> fallback matching
            json!({
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "tool_use", "name": "Bash", "input": {"cmd": "echo ok"}}
                    ]
                }
            }),
            // User message with both tool_result (no id) and real follow-up text
            json!({
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "content": "ok"},
                        {"type": "text", "text": "Great, thanks!"}
                    ]
                }
            }),
        ];
        let body = rows
            .iter()
            .map(|r| format!("{}\n", serde_json::to_string(r).unwrap()))
            .collect::<String>();
        fs::write(&path, body).unwrap();

        let recs = parse_claude_file(&path, "tools");
        assert_eq!(recs.len(), 4);

        assert_eq!(recs[0].role, "user");
        assert_eq!(recs[0].text, "check Cargo.toml and src/lib.rs");

        assert_eq!(recs[1].role, "assistant");
        assert_eq!(recs[1].text, "Inspecting both files.");
        assert_eq!(recs[1].tool_calls.len(), 2);
        assert_eq!(recs[1].tool_calls[0].name, "Read");
        assert_eq!(recs[1].tool_calls[0].arguments, r#"{"path":"Cargo.toml"}"#);
        assert_eq!(
            recs[1].tool_calls[0].result.as_deref(),
            Some("[package]\nname = \"panyaforge\"")
        );
        assert_eq!(recs[1].tool_calls[1].name, "Read");
        assert_eq!(
            recs[1].tool_calls[1].result.as_deref(),
            Some("pub mod types;")
        );

        assert_eq!(recs[2].role, "assistant");
        assert_eq!(recs[2].text, "");
        assert_eq!(recs[2].tool_calls.len(), 1);
        assert_eq!(recs[2].tool_calls[0].name, "Bash");
        assert_eq!(recs[2].tool_calls[0].result.as_deref(), Some("ok"));

        assert_eq!(recs[3].role, "user");
        assert_eq!(recs[3].text, "Great, thanks!");
    }

    #[test]
    fn test_thai_utf8_and_malformed_json_resilience() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("thai.jsonl");

        let long_thai = "ก".repeat(MAX_TOOL_RESULT_CHARS + 50);
        let mut raw: Vec<u8> = Vec::new();
        raw.extend_from_slice(b"not valid json at all\n");
        raw.extend_from_slice(b"\xff\xfe\xfd broken utf8 garbage\n");
        raw.extend_from_slice(b"[\"array\", \"not\", \"object\"]\n");
        raw.extend_from_slice(
            format!(
                "{}\n",
                json!({
                    "type": "user",
                    "timestamp": "2026-02-01T10:00:00Z",
                    "cwd": "/งาน/ปัญญาฟอร์จ",
                    "message": {"role": "user", "content": "สวัสดีครับ ช่วยสรุปรายงานภาษาไทยให้หน่อย"}
                })
            )
            .as_bytes(),
        );
        // Valid JSON structure containing raw invalid UTF-8 bytes inside content
        raw.extend_from_slice(
            b"{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"raw \xff\xfe bytes\"}}\n",
        );
        raw.extend_from_slice(
            format!(
                "{}\n",
                json!({
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "model": "claude-opus-4-6",
                        "content": [
                            {"type": "text", "text": "ได้เลยครับ กำลังอ่านไฟล์"},
                            {"type": "tool_use", "id": "th_1", "name": "Read", "input": {"file": "รายงาน.md"}}
                        ]
                    }
                })
            )
            .as_bytes(),
        );
        raw.extend_from_slice(
            format!(
                "{}\n",
                json!({
                    "type": "user",
                    "message": {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "th_1", "content": long_thai}
                        ]
                    }
                })
            )
            .as_bytes(),
        );
        raw.extend_from_slice(b"{truncated json line");
        fs::write(&path, raw).unwrap();

        let recs = parse_claude_file(&path, "thai-session");
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].text, "สวัสดีครับ ช่วยสรุปรายงานภาษาไทยให้หน่อย");
        assert_eq!(recs[0].cwd.as_deref(), Some("/งาน/ปัญญาฟอร์จ"));
        assert!(recs[1].text.contains("raw "));
        assert!(recs[1].text.contains('\u{FFFD}'));
        assert_eq!(recs[2].role, "assistant");
        assert_eq!(recs[2].text, "ได้เลยครับ กำลังอ่านไฟล์");
        let attached = recs[2].tool_calls[0].result.as_deref().unwrap();
        assert!(attached.ends_with("..."));
        assert_eq!(attached.chars().count(), MAX_TOOL_RESULT_CHARS + 3);
    }

    #[test]
    fn test_missing_file_returns_empty() {
        let dir = tempdir().unwrap();
        let missing = dir.path().join("does_not_exist.jsonl");
        assert!(parse_claude_file(&missing, "none").is_empty());
    }

    #[test]
    fn test_utf8_bom_and_parallel_thai_tool_matching() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bom_parallel_thai.jsonl");

        let long_thai_value = "ราคาทอง".repeat(400);
        let rows = [
            json!({
                "type": "user",
                "timestamp": "2026-03-01T08:00:00Z",
                "cwd": "/งาน/คลังข้อมูล",
                "message": {"role": "user", "content": "ช่วยอ่านไฟล์ สรุปยอด และเช็คสถานะเซิร์ฟเวอร์พร้อมกัน"}
            }),
            json!({
                "type": "assistant",
                "timestamp": "2026-03-01T08:00:01Z",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": "กำลังเรียกเครื่องมือทั้ง 3 ตัวพร้อมกันครับ"},
                        {"type": "tool_use", "id": "toolu_th_1", "name": "Read", "input": {"path": "ข้อมูล/สรุป.md"}},
                        {"type": "tool_use", "id": "toolu_th_2", "name": "Fetch", "input": {"topic": "ราคาทองวันนี้"}},
                        {"type": "tool_use", "id": "toolu_th_3", "name": "HealthCheck", "input": {"host": "ฐานข้อมูลหลัก"}}
                    ]
                }
            }),
            // Out-of-order parallel tool_results with mixed Thai text, nested JSON, and error object
            json!({
                "type": "user",
                "timestamp": "2026-03-01T08:00:02Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_th_3",
                            "is_error": true,
                            "content": {"error": {"code": "E_TIMEOUT", "message": "หมดเวลาเชื่อมต่อฐานข้อมูล"}}
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_th_1",
                            "content": [
                                {"type": "text", "text": "อ่านไฟล์สำเร็จ"},
                                {"type": "json", "rows": [{"ชื่อ": "สมชาย", "คะแนน": 98}]}
                            ]
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_th_2",
                            "content": {"status": "ok", "payload": long_thai_value}
                        }
                    ]
                }
            }),
        ];

        // Prefix line 1 (and a subsequent line) with raw UTF-8 BOM bytes + CRLF endings.
        let mut raw: Vec<u8> = Vec::new();
        raw.extend_from_slice(b"\xEF\xBB\xBF");
        raw.extend_from_slice(serde_json::to_string(&rows[0]).unwrap().as_bytes());
        raw.extend_from_slice(b"\r\n");
        raw.extend_from_slice(b"\xEF\xBB\xBF");
        raw.extend_from_slice(serde_json::to_string(&rows[1]).unwrap().as_bytes());
        raw.extend_from_slice(b"\n");
        raw.extend_from_slice(serde_json::to_string(&rows[2]).unwrap().as_bytes());
        raw.extend_from_slice(b"\n");
        fs::write(&path, raw).unwrap();

        let recs = parse_claude_file(&path, "bom-thai");
        // Line 1 must NOT be dropped, and pure tool_result line must NOT emit an empty user prompt.
        assert_eq!(recs.len(), 2);

        assert_eq!(recs[0].role, "user");
        assert_eq!(
            recs[0].text,
            "ช่วยอ่านไฟล์ สรุปยอด และเช็คสถานะเซิร์ฟเวอร์พร้อมกัน"
        );
        assert_eq!(recs[0].cwd.as_deref(), Some("/งาน/คลังข้อมูล"));

        assert_eq!(recs[1].role, "assistant");
        assert_eq!(recs[1].text, "กำลังเรียกเครื่องมือทั้ง 3 ตัวพร้อมกันครับ");
        assert_eq!(recs[1].tool_calls.len(), 3);

        // toolu_th_1: text block + nested JSON object block
        let res0 = recs[1].tool_calls[0].result.as_deref().unwrap();
        let mut lines0 = res0.lines();
        assert_eq!(lines0.next(), Some("อ่านไฟล์สำเร็จ"));
        let row_json: Value = serde_json::from_str(lines0.next().unwrap()).unwrap();
        assert_eq!(row_json["type"], "json");
        assert_eq!(row_json["rows"][0]["ชื่อ"], "สมชาย");
        assert_eq!(row_json["rows"][0]["คะแนน"], 98);
        assert_eq!(lines0.next(), None);

        // toolu_th_2: long Thai nested JSON truncated cleanly by char boundary
        let res1 = recs[1].tool_calls[1].result.as_deref().unwrap();
        assert!(res1.starts_with('{'));
        assert!(res1.contains("ราคาทอง"));
        assert!(res1.ends_with("..."));
        assert_eq!(res1.chars().count(), MAX_TOOL_RESULT_CHARS + 3);

        // toolu_th_3: nested error object preserved cleanly
        let parsed_err: Value =
            serde_json::from_str(recs[1].tool_calls[2].result.as_deref().unwrap()).unwrap();
        assert_eq!(parsed_err["error"]["code"], "E_TIMEOUT");
        assert_eq!(parsed_err["error"]["message"], "หมดเวลาเชื่อมต่อฐานข้อมูล");
    }

    #[test]
    fn test_tool_result_nested_json_and_error_objects_no_empty_prompts() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("tool_result_objects.jsonl");

        let rows = [
            json!({
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "tool_use", "id": "t_obj", "name": "Query", "input": {"sql": "SELECT 1"}},
                        {"type": "tool_use", "id": "t_err", "name": "Write", "input": {"file": "ลับ.txt"}},
                        {"type": "tool_use", "id": "t_empty", "name": "Screenshot", "input": {}}
                    ]
                }
            }),
            // Bare tool_result object (not wrapped in an array) with nested error object
            json!({
                "type": "user",
                "message": {
                    "role": "user",
                    "content": {
                        "type": "tool_result",
                        "tool_use_id": "t_obj",
                        "is_error": true,
                        "content": {"code": 403, "error": "สิทธิ์ไม่เพียงพอ"}
                    }
                }
            }),
            // Unknown/stale tool_use_id must not hijack t_err; null content falls back to `error` field;
            // image-only / empty tool_results must not panic or emit empty user prompts.
            json!({
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t_unknown", "content": {"noise": true}},
                        {"type": "tool_result", "tool_use_id": "t_err", "is_error": true, "content": null, "error": {"code": 500, "detail": "เซิร์ฟเวอร์ขัดข้อง"}},
                        {"type": "tool_result", "tool_use_id": "t_empty", "content": [{"type": "image", "source": {"data": "abc"}}, {}]}
                    ]
                }
            }),
            // Follow-up real Thai user prompt must still be emitted normally
            json!({
                "type": "user",
                "message": {"role": "user", "content": "ลองใหม่อีกครั้งด้วยสิทธิ์ผู้ดูแลครับ"}
            }),
        ];

        let body = rows
            .iter()
            .map(|r| format!("{}\n", serde_json::to_string(r).unwrap()))
            .collect::<String>();
        fs::write(&path, body).unwrap();

        let recs = parse_claude_file(&path, "nested-err");
        assert_eq!(recs.len(), 2);

        assert_eq!(recs[0].role, "assistant");
        assert_eq!(recs[0].tool_calls.len(), 3);

        let obj_val: Value =
            serde_json::from_str(recs[0].tool_calls[0].result.as_deref().unwrap()).unwrap();
        assert_eq!(obj_val["code"], 403);
        assert_eq!(obj_val["error"], "สิทธิ์ไม่เพียงพอ");

        let err_val: Value =
            serde_json::from_str(recs[0].tool_calls[1].result.as_deref().unwrap()).unwrap();
        assert_eq!(err_val["code"], 500);
        assert_eq!(err_val["detail"], "เซิร์ฟเวอร์ขัดข้อง");

        assert_eq!(recs[0].tool_calls[2].result, None);

        assert_eq!(recs[1].role, "user");
        assert_eq!(recs[1].text, "ลองใหม่อีกครั้งด้วยสิทธิ์ผู้ดูแลครับ");
    }

    #[test]
    fn test_huge_thai_tool_result_truncates_char_safely() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("huge_thai_tool_result.jsonl");

        // Multi-byte Thai text (>120KB, well above 50KB and 100KB) with vowels & tone marks.
        let chunk = "ภาษาไทยทดสอบระบบปัญญาฟอร์จสำหรับข้อมูลขนาดใหญ่และอักขระสระวรรณยุกต์ ";
        let huge_thai = chunk.repeat(700);
        assert!(huge_thai.len() > 100 * 1024);

        let rows = [
            json!({
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": "กำลังดึงข้อมูลภาษาไทยขนาดใหญ่"},
                        {"type": "tool_use", "id": "th_str", "name": "Read", "input": {"path": "ใหญ่.txt"}},
                        {"type": "tool_use", "id": "th_arr", "name": "Read", "input": {"path": "บล็อก.txt"}},
                        {"type": "tool_use", "id": "th_obj", "name": "Query", "input": {"table": "เอกสาร"}}
                    ]
                }
            }),
            json!({
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "th_str", "content": format!("  {huge_thai}  ")},
                        {"type": "tool_result", "tool_use_id": "th_arr", "content": [
                            {"type": "text", "text": format!("  {huge_thai}")},
                            {"type": "text", "text": "ส่วนท้ายที่ต้องไม่ถูกอ่านเพิ่ม"}
                        ]},
                        {"type": "tool_result", "tool_use_id": "th_obj", "content": {"status": "ok", "body": huge_thai}}
                    ]
                }
            }),
        ];

        let body = rows
            .iter()
            .map(|r| format!("{}\n", serde_json::to_string(r).unwrap()))
            .collect::<String>();
        fs::write(&path, body).unwrap();

        let recs = parse_claude_file(&path, "huge-thai");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].tool_calls.len(), 3);

        for (idx, tc) in recs[0].tool_calls.iter().enumerate() {
            let res = tc
                .result
                .as_deref()
                .unwrap_or_else(|| panic!("tool_call[{idx}] missing result"));
            let prefix = res
                .strip_suffix("...")
                .unwrap_or_else(|| panic!("tool_call[{idx}] expected '...' suffix"));
            assert!(
                prefix.chars().count() <= MAX_TOOL_RESULT_CHARS,
                "tool_call[{idx}] prefix exceeded limit"
            );
            assert_eq!(prefix.chars().count(), MAX_TOOL_RESULT_CHARS);
            assert!(prefix.contains("ภาษาไทยทดสอบระบบปัญญาฟอร์จ"));
        }
    }

    #[test]
    fn test_oversized_jsonl_line_is_safely_skipped() {
        let valid_user = serde_json::to_string(&json!({
            "type": "user",
            "message": {"role": "user", "content": "ก่อนบรรทัดขนาดใหญ่"}
        }))
        .unwrap();
        let oversized_blob = serde_json::to_string(&json!({
            "type": "user",
            "message": {"role": "user", "content": "A".repeat(4096)}
        }))
        .unwrap();
        let valid_assistant = serde_json::to_string(&json!({
            "type": "assistant",
            "message": {"role": "assistant", "model": "claude-sonnet-4-6", "content": [
                {"type": "text", "text": "หลังบรรทัดขนาดใหญ่"}
            ]}
        }))
        .unwrap();
        let oversized_eof_no_newline = serde_json::to_string(&json!({
            "type": "user",
            "message": {"role": "user", "content": "B".repeat(4096)}
        }))
        .unwrap();

        let payload = format!(
            "{valid_user}\n{oversized_blob}\n{valid_assistant}\n{oversized_eof_no_newline}"
        );
        let reader = BufReader::new(io::Cursor::new(payload.into_bytes()));
        let recs = parse_claude_reader(reader, "bounded", 512);

        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].role, "user");
        assert_eq!(recs[0].text, "ก่อนบรรทัดขนาดใหญ่");
        assert_eq!(recs[1].role, "assistant");
        assert_eq!(recs[1].text, "หลังบรรทัดขนาดใหญ่");
    }
}
