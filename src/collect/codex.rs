use crate::types::{MessageRecord, ToolCallRecord};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

const SOURCE_CODEX: &str = "codex";
const MAX_TOOL_OUTPUT_CHARS: usize = 4_000;
const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_RETAINED_LINE_CAPACITY: usize = 64 * 1024;

enum LineRead {
    Eof,
    Line,
    TooLong,
}

/// Read one newline-delimited raw byte line up to `max_bytes`.
///
/// Oversized lines clear and shrink `buf`, then drain remaining bytes until the
/// next `\n` (or EOF) in bounded memory so later valid JSONL lines still parse.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<LineRead> {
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
                LineRead::Eof
            } else if too_long {
                LineRead::TooLong
            } else {
                LineRead::Line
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
                LineRead::TooLong
            } else {
                LineRead::Line
            });
        }
    }
}

/// Parse a Codex CLI session JSONL file into normalized `MessageRecord`s.
///
/// Mirrors `factory.py`'s `codex()` parser (lossy UTF-8 line reading, stripping
/// leading UTF-8 BOMs, skipping malformed JSON, propagating `payload.cwd` and
/// `payload.model`, keeping only `user`/`assistant` messages) while also
/// capturing `function_call`, `custom_tool_call`, and `function_call_output`
/// items, bounding individual JSONL lines to `MAX_LINE_BYTES`, and falling back
/// to newer `event_msg` (`user_message`/`agent_message`) records when the file
/// contains no `response_item` messages.
pub fn parse_codex_file(path: &Path, session_id: &str) -> Vec<MessageRecord> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    parse_codex_reader(BufReader::new(file), session_id, MAX_LINE_BYTES)
}

fn parse_codex_reader<R: BufRead>(
    mut reader: R,
    session_id: &str,
    max_line_bytes: usize,
) -> Vec<MessageRecord> {
    let mut raw_line = Vec::new();

    let mut records: Vec<MessageRecord> = Vec::new();
    let mut event_records: Vec<MessageRecord> = Vec::new();
    let mut has_response_messages = false;
    let mut call_index: HashMap<String, (usize, usize)> = HashMap::new();
    let mut cwd: Option<String> = None;
    let mut model: Option<String> = None;

    loop {
        match read_bounded_line(&mut reader, &mut raw_line, max_line_bytes) {
            Ok(LineRead::Eof) | Err(_) => break,
            Ok(LineRead::TooLong) => continue,
            Ok(LineRead::Line) => {}
        }

        if !raw_line.contains(&b'{') {
            continue;
        }

        let line = String::from_utf8_lossy(&raw_line);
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

        let payload = obj.get("payload").and_then(Value::as_object);
        if let Some(p) = payload {
            if let Some(c) = p
                .get("cwd")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                cwd = Some(c.to_string());
            }
            if let Some(m) = p
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                model = Some(m.to_string());
            }
        }

        let Some(p) = payload else {
            continue;
        };

        let ts = extract_timestamp(obj.get("timestamp"))
            .or_else(|| extract_timestamp(p.get("timestamp")));

        match obj.get("type").and_then(Value::as_str) {
            Some("response_item") => match p.get("type").and_then(Value::as_str) {
                Some("message") => {
                    let Some(role) = p.get("role").and_then(Value::as_str) else {
                        continue;
                    };
                    if role != "user" && role != "assistant" {
                        continue;
                    }
                    let text = extract_text(p.get("content"));
                    if text.trim().is_empty() {
                        continue;
                    }
                    if !has_response_messages {
                        has_response_messages = true;
                        event_records.clear();
                        event_records.shrink_to_fit();
                    }
                    records.push(MessageRecord {
                        source: SOURCE_CODEX.to_string(),
                        session: session_id.to_string(),
                        role: role.to_string(),
                        text,
                        ts,
                        model: model.clone(),
                        cwd: cwd.clone(),
                        tool_calls: Vec::new(),
                    });
                }
                Some("function_call" | "custom_tool_call") => {
                    let Some(name) = p
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    else {
                        continue;
                    };
                    let arguments = value_to_string(p.get("arguments").or_else(|| p.get("input")));
                    let call_id = p
                        .get("call_id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    let tool_call = ToolCallRecord {
                        name: name.to_string(),
                        arguments,
                        result: None,
                    };

                    let (rec_idx, tc_idx) =
                        if records.last().is_some_and(|r| r.role == "assistant") {
                            let rec_idx = records.len() - 1;
                            let rec = &mut records[rec_idx];
                            rec.tool_calls.push(tool_call);
                            (rec_idx, rec.tool_calls.len() - 1)
                        } else {
                            records.push(MessageRecord {
                                source: SOURCE_CODEX.to_string(),
                                session: session_id.to_string(),
                                role: "assistant".to_string(),
                                text: String::new(),
                                ts,
                                model: model.clone(),
                                cwd: cwd.clone(),
                                tool_calls: vec![tool_call],
                            });
                            (records.len() - 1, 0)
                        };

                    if let Some(id) = call_id {
                        call_index.insert(id, (rec_idx, tc_idx));
                    }
                }
                Some("function_call_output" | "custom_tool_call_output") => {
                    let raw_output = value_to_string(p.get("output"));
                    if raw_output.is_empty() {
                        continue;
                    }
                    let truncated = truncate_output(&raw_output, MAX_TOOL_OUTPUT_CHARS);
                    let call_id = p
                        .get("call_id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    attach_tool_output(&mut records, &call_index, call_id, truncated);
                }
                _ => {}
            },
            Some("event_msg") => {
                if has_response_messages {
                    continue;
                }
                let role = match p.get("type").and_then(Value::as_str) {
                    Some("user_message") => "user",
                    Some("agent_message") => "assistant",
                    _ => continue,
                };
                let text = extract_event_text(p);
                if text.trim().is_empty() {
                    continue;
                }
                event_records.push(MessageRecord {
                    source: SOURCE_CODEX.to_string(),
                    session: session_id.to_string(),
                    role: role.to_string(),
                    text,
                    ts,
                    model: model.clone(),
                    cwd: cwd.clone(),
                    tool_calls: Vec::new(),
                });
            }
            _ => {}
        }
    }

    if !has_response_messages && !event_records.is_empty() {
        event_records
    } else {
        records
    }
}

fn extract_event_text(payload: &Map<String, Value>) -> String {
    for key in ["message", "content", "text"] {
        let text = extract_text(payload.get(key));
        if !text.trim().is_empty() {
            return text;
        }
    }
    String::new()
}

fn extract_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut parts: Vec<&str> = Vec::new();
            for item in items {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let block_type = obj.get("type").and_then(Value::as_str).unwrap_or("text");
                if !matches!(block_type, "text" | "input_text" | "output_text") {
                    continue;
                }
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    parts.push(t);
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn extract_timestamp(val: Option<&Value>) -> Option<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

fn value_to_string(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(arr @ Value::Array(_)) => {
            let text = extract_text(Some(arr));
            if text.is_empty() {
                arr.to_string()
            } else {
                text
            }
        }
        Some(other) => other.to_string(),
    }
}

fn truncate_output(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}…[truncated]")
    } else {
        prefix
    }
}

fn attach_tool_output(
    records: &mut [MessageRecord],
    call_index: &HashMap<String, (usize, usize)>,
    call_id: Option<&str>,
    output: String,
) {
    if let Some(tc) = call_id
        .and_then(|id| call_index.get(id).copied())
        .and_then(|(rec_idx, tc_idx)| {
            records
                .get_mut(rec_idx)
                .and_then(|r| r.tool_calls.get_mut(tc_idx))
        })
    {
        tc.result = Some(output);
        return;
    }

    for rec in records.iter_mut().rev() {
        for tc in rec.tool_calls.iter_mut().rev() {
            if tc.result.is_none() {
                tc.result = Some(output);
                return;
            }
        }
    }

    for rec in records.iter_mut().rev() {
        if let Some(tc) = rec.tool_calls.last_mut() {
            tc.result = Some(output);
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use tempfile::tempdir;

    fn write_jsonl(path: &Path, rows: &[Value], trailing: &str) {
        let mut f = File::create(path).expect("create fixture");
        for row in rows {
            writeln!(f, "{}", serde_json::to_string(row).unwrap()).unwrap();
        }
        if !trailing.is_empty() {
            write!(f, "{trailing}").unwrap();
        }
    }

    #[test]
    fn codex_fixture_parity_cwd_and_developer_filtered() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("r1.jsonl");
        write_jsonl(
            &file,
            &[
                json!({"type": "session_meta", "payload": {"cwd": "/c"}}),
                json!({"type": "response_item", "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "sys"}]}}),
                json!({"type": "response_item", "timestamp": "t", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]}}),
                json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a"}]}}),
            ],
            "not json\n",
        );

        let msgs = parse_codex_file(&file, "r1");
        assert_eq!(msgs.len(), 2);

        assert_eq!(msgs[0].source, "codex");
        assert_eq!(msgs[0].session, "r1");
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "q");
        assert_eq!(msgs[0].ts.as_deref(), Some("t"));
        assert_eq!(msgs[0].cwd.as_deref(), Some("/c"));
        assert_eq!(msgs[0].model, None);

        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "a");
        assert_eq!(msgs[1].ts, None);
        assert_eq!(msgs[1].cwd.as_deref(), Some("/c"));
    }

    #[test]
    fn model_propagation_and_lossy_utf8_recovery() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("r2.jsonl");
        {
            let mut f = File::create(&file).unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "turn_context", "payload": {"cwd": "/work/app", "model": "gpt-5-codex"}})
            )
            .unwrap();
            f.write_all(b"\xff\xfe invalid utf8 line\n").unwrap();
            writeln!(f, "{{broken json").unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "timestamp": "2026-01-01T00:00:00Z", "payload": {"type": "message", "role": "user", "content": "plain string prompt"}})
            )
            .unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "payload": {"type": "message", "role": "system", "content": "ignored system"}})
            )
            .unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "line1"}, {"type": "output_text", "text": "line2"}]}})
            )
            .unwrap();
        }

        let msgs = parse_codex_file(&file, "r2");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].text, "plain string prompt");
        assert_eq!(msgs[0].model.as_deref(), Some("gpt-5-codex"));
        assert_eq!(msgs[0].cwd.as_deref(), Some("/work/app"));
        assert_eq!(msgs[1].text, "line1\nline2");
        assert_eq!(msgs[1].model.as_deref(), Some("gpt-5-codex"));
    }

    #[test]
    fn function_call_and_custom_tool_call_capture() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("tools.jsonl");
        write_jsonl(
            &file,
            &[
                json!({"type": "session_meta", "payload": {"cwd": "/repo", "model": "o4-mini"}}),
                json!({"type": "response_item", "payload": {"type": "message", "role": "user", "content": "check files"}}),
                // Tool call directly after user creates an assistant tool-call record.
                json!({"type": "response_item", "timestamp": "t1", "payload": {"type": "function_call", "name": "shell", "arguments": "{\"cmd\":\"ls\"}", "call_id": "c1"}}),
                // Second tool call attaches to the same assistant record.
                json!({"type": "response_item", "timestamp": "t2", "payload": {"type": "custom_tool_call", "name": "apply_patch", "input": "*** Begin Patch", "call_id": "c2"}}),
                // Outputs arriving out of order still match by call_id.
                json!({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c2", "output": "patched ok"}}),
                json!({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "Cargo.toml\nsrc/"}}),
                // Follow-up assistant text message plus an un-keyed function_call.
                json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": "Found files."}}),
                json!({"type": "response_item", "payload": {"type": "function_call", "name": "read_file", "arguments": {"path": "Cargo.toml"}}}),
                json!({"type": "response_item", "payload": {"type": "function_call_output", "output": "name = panyaforge"}}),
            ],
            "",
        );

        let msgs = parse_codex_file(&file, "tools");
        assert_eq!(msgs.len(), 3);

        assert_eq!(msgs[0].role, "user");
        assert!(msgs[0].tool_calls.is_empty());

        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "");
        assert_eq!(msgs[1].cwd.as_deref(), Some("/repo"));
        assert_eq!(msgs[1].model.as_deref(), Some("o4-mini"));
        assert_eq!(msgs[1].tool_calls.len(), 2);
        assert_eq!(msgs[1].tool_calls[0].name, "shell");
        assert_eq!(msgs[1].tool_calls[0].arguments, "{\"cmd\":\"ls\"}");
        assert_eq!(
            msgs[1].tool_calls[0].result.as_deref(),
            Some("Cargo.toml\nsrc/")
        );
        assert_eq!(msgs[1].tool_calls[1].name, "apply_patch");
        assert_eq!(msgs[1].tool_calls[1].arguments, "*** Begin Patch");
        assert_eq!(msgs[1].tool_calls[1].result.as_deref(), Some("patched ok"));

        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].text, "Found files.");
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[2].tool_calls[0].name, "read_file");
        assert_eq!(
            msgs[2].tool_calls[0].result.as_deref(),
            Some("name = panyaforge")
        );
    }

    #[test]
    fn thai_text_and_output_truncation() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("thai.jsonl");
        let long_thai = "ก".repeat(MAX_TOOL_OUTPUT_CHARS + 50);
        write_jsonl(
            &file,
            &[
                json!({"type": "session_meta", "payload": {"cwd": "/งาน/ปัญญาฟอร์จ"}}),
                json!({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "ช่วยสรุปรายงานภาษาไทยให้หน่อย"}]}}),
                json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ได้ครับ กำลังตรวจสอบเอกสาร"}]}}),
                json!({"type": "response_item", "payload": {"type": "function_call", "name": "read_doc", "arguments": "{\"lang\":\"th\"}", "call_id": "th1"}}),
                json!({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "th1", "output": long_thai}}),
            ],
            "",
        );

        let msgs = parse_codex_file(&file, "thai");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].cwd.as_deref(), Some("/งาน/ปัญญาฟอร์จ"));
        assert_eq!(msgs[0].text, "ช่วยสรุปรายงานภาษาไทยให้หน่อย");
        assert_eq!(msgs[1].text, "ได้ครับ กำลังตรวจสอบเอกสาร");
        assert_eq!(msgs[1].tool_calls.len(), 1);

        let result = msgs[1].tool_calls[0].result.as_deref().unwrap();
        assert!(result.ends_with("…[truncated]"));
        assert_eq!(
            result.chars().count(),
            MAX_TOOL_OUTPUT_CHARS + "…[truncated]".chars().count()
        );
    }

    #[test]
    fn bom_prefixed_jsonl_lines_are_parsed() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("bom.jsonl");
        {
            let mut f = File::create(&file).unwrap();
            f.write_all(b"\xef\xbb\xbf").unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "session_meta", "payload": {"cwd": "/bom/repo", "model": "gpt-5.3-codex"}})
            )
            .unwrap();
            // BOM-only line should be skipped without affecting subsequent records.
            f.write_all(b"\xef\xbb\xbf\n").unwrap();
            f.write_all(b"\xef\xbb\xbf").unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "timestamp": "2026-02-01T00:00:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "สวัสดี BOM"}]}})
            )
            .unwrap();
            f.write_all(b"  \xef\xbb\xbf  ").unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "parsed cleanly"}]}})
            )
            .unwrap();
        }

        let msgs = parse_codex_file(&file, "bom");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "สวัสดี BOM");
        assert_eq!(msgs[0].ts.as_deref(), Some("2026-02-01T00:00:00Z"));
        assert_eq!(msgs[0].cwd.as_deref(), Some("/bom/repo"));
        assert_eq!(msgs[0].model.as_deref(), Some("gpt-5.3-codex"));
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "parsed cleanly");
        assert_eq!(msgs[1].cwd.as_deref(), Some("/bom/repo"));
        assert_eq!(msgs[1].model.as_deref(), Some("gpt-5.3-codex"));
    }

    #[test]
    fn event_msg_only_codex_log() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("events_only.jsonl");
        write_jsonl(
            &file,
            &[
                json!({"type": "session_meta", "payload": {"cwd": "/work/codex"}}),
                json!({"type": "turn_context", "payload": {"model": "gpt-5.4-codex"}}),
                // Filtered developer message does not suppress event_msg fallback.
                json!({"type": "response_item", "payload": {"type": "message", "role": "developer", "content": "sys"}}),
                // Non-message event_msg records and blank messages are ignored.
                json!({"type": "event_msg", "payload": {"type": "agent_reasoning", "text": "thinking..."}}),
                json!({"type": "event_msg", "payload": {"type": "token_count", "info": {}}}),
                json!({"type": "event_msg", "payload": {"type": "user_message", "message": "   "}}),
                json!({"type": "event_msg", "timestamp": "2026-03-01T10:00:00Z", "payload": {"type": "user_message", "message": "ช่วยอธิบาย async Rust"}}),
                json!({"type": "event_msg", "timestamp": "2026-03-01T10:00:05Z", "payload": {"type": "agent_message", "message": "async ใช้ Future และ runtime อย่าง tokio"}}),
                json!({"type": "event_msg", "payload": {"type": "user_message", "text": "short follow-up"}}),
                json!({"type": "event_msg", "payload": {"type": "agent_message", "content": [{"type": "output_text", "text": "follow-up answer"}]}}),
            ],
            "",
        );

        let msgs = parse_codex_file(&file, "events_only");
        assert_eq!(msgs.len(), 4);

        assert_eq!(msgs[0].source, "codex");
        assert_eq!(msgs[0].session, "events_only");
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "ช่วยอธิบาย async Rust");
        assert_eq!(msgs[0].ts.as_deref(), Some("2026-03-01T10:00:00Z"));
        assert_eq!(msgs[0].cwd.as_deref(), Some("/work/codex"));
        assert_eq!(msgs[0].model.as_deref(), Some("gpt-5.4-codex"));
        assert!(msgs[0].tool_calls.is_empty());

        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "async ใช้ Future และ runtime อย่าง tokio");
        assert_eq!(msgs[1].ts.as_deref(), Some("2026-03-01T10:00:05Z"));

        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[2].text, "short follow-up");

        assert_eq!(msgs[3].role, "assistant");
        assert_eq!(msgs[3].text, "follow-up answer");
    }

    #[test]
    fn no_duplicate_records_when_response_item_and_event_msg_both_appear() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("both.jsonl");
        write_jsonl(
            &file,
            &[
                json!({"type": "session_meta", "payload": {"cwd": "/repo", "model": "gpt-5.4-codex"}}),
                // event_msg appears before its response_item counterpart.
                json!({"type": "event_msg", "timestamp": "t0", "payload": {"type": "user_message", "message": "Explain borrow checker"}}),
                json!({"type": "response_item", "timestamp": "t1", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Explain borrow checker"}]}}),
                json!({"type": "response_item", "timestamp": "t2", "payload": {"type": "function_call", "name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}", "call_id": "c1"}}),
                json!({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "pub mod collect;"}}),
                json!({"type": "event_msg", "timestamp": "t3", "payload": {"type": "agent_message", "message": "Ownership prevents data races."}}),
                json!({"type": "response_item", "timestamp": "t4", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Ownership prevents data races."}]}}),
                json!({"type": "event_msg", "timestamp": "t5", "payload": {"type": "agent_message", "message": "Final summary event"}}),
            ],
            "",
        );

        let msgs = parse_codex_file(&file, "both");
        assert_eq!(msgs.len(), 3);

        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "Explain borrow checker");
        assert_eq!(msgs[0].ts.as_deref(), Some("t1"));

        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "");
        assert_eq!(msgs[1].tool_calls.len(), 1);
        assert_eq!(msgs[1].tool_calls[0].name, "read_file");
        assert_eq!(
            msgs[1].tool_calls[0].result.as_deref(),
            Some("pub mod collect;")
        );

        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].text, "Ownership prevents data races.");
        assert_eq!(msgs[2].ts.as_deref(), Some("t4"));
    }

    #[test]
    fn binary_garbage_between_valid_thai_codex_messages() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("thai_binary.jsonl");
        {
            let mut f = File::create(&file).unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "session_meta", "payload": {"cwd": "/งาน/ปัญญาฟอร์จ", "model": "gpt-5.4-codex"}})
            )
            .unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "timestamp": "2026-04-01T00:00:01Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "ก่อนไบนารี: ช่วยตรวจสอบไฟล์บันทึกภาษาไทย"}]}})
            )
            .unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "timestamp": "2026-04-01T00:00:02Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "รับทราบครับ กำลังเริ่มวิเคราะห์ข้อมูล"}]}})
            )
            .unwrap();

            // Interspersed raw invalid binary bytes: PNG header, NULs, lone surrogates,
            // truncated Thai UTF-8 sequences, BOM + binary, binary inside partial JSON,
            // and every non-LF byte value.
            f.write_all(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe\xfd\n")
                .unwrap();
            f.write_all(b"\xed\xa0\x80\xe0\xb8\x00\x01\x02\x7f\x80\xbf\n")
                .unwrap();
            f.write_all(b"\xef\xbb\xbf\xff\xfe\x00\x81\n").unwrap();
            f.write_all(b"{\"type\":\"response_item\",\"payload\":\x00\xff\xfe\x80}\n")
                .unwrap();
            let all_non_lf: Vec<u8> = (0..=u8::MAX).filter(|&b| b != b'\n').collect();
            f.write_all(&all_non_lf).unwrap();
            f.write_all(b"\n").unwrap();

            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "timestamp": "2026-04-01T00:00:03Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "หลังไบนารี: ข้อมูลยังครบถ้วนไหมครับ"}]}})
            )
            .unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "timestamp": "2026-04-01T00:00:04Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ครบถ้วนครับ ข้อความภาษาไทยก่อนและหลังถูกเก็บไว้ทั้งหมด"}]}})
            )
            .unwrap();

            // Trailing raw binary bytes without a final newline.
            f.write_all(b"\x00\xff\xfe\xe0\xb8\xed\xbf\xbf").unwrap();
        }

        let msgs = parse_codex_file(&file, "thai_binary");
        assert_eq!(msgs.len(), 4);

        assert_eq!(msgs[0].source, "codex");
        assert_eq!(msgs[0].session, "thai_binary");
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "ก่อนไบนารี: ช่วยตรวจสอบไฟล์บันทึกภาษาไทย");
        assert_eq!(msgs[0].ts.as_deref(), Some("2026-04-01T00:00:01Z"));
        assert_eq!(msgs[0].cwd.as_deref(), Some("/งาน/ปัญญาฟอร์จ"));
        assert_eq!(msgs[0].model.as_deref(), Some("gpt-5.4-codex"));

        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "รับทราบครับ กำลังเริ่มวิเคราะห์ข้อมูล");
        assert_eq!(msgs[1].ts.as_deref(), Some("2026-04-01T00:00:02Z"));

        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[2].text, "หลังไบนารี: ข้อมูลยังครบถ้วนไหมครับ");
        assert_eq!(msgs[2].ts.as_deref(), Some("2026-04-01T00:00:03Z"));
        assert_eq!(msgs[2].cwd.as_deref(), Some("/งาน/ปัญญาฟอร์จ"));
        assert_eq!(msgs[2].model.as_deref(), Some("gpt-5.4-codex"));

        assert_eq!(msgs[3].role, "assistant");
        assert_eq!(
            msgs[3].text,
            "ครบถ้วนครับ ข้อความภาษาไทยก่อนและหลังถูกเก็บไว้ทั้งหมด"
        );
        assert_eq!(msgs[3].ts.as_deref(), Some("2026-04-01T00:00:04Z"));
    }

    #[test]
    fn oversized_jsonl_line_is_skipped_without_dropping_surrounding_messages() {
        let mut payload = Vec::new();
        writeln!(
            payload,
            "{}",
            json!({"type": "response_item", "payload": {"type": "message", "role": "user", "content": "ข้อความก่อนบรรทัดใหญ่"}})
        )
        .unwrap();
        writeln!(
            payload,
            "{}",
            json!({"type": "response_item", "payload": {"type": "message", "role": "user", "content": "x".repeat(1024)}})
        )
        .unwrap();
        writeln!(
            payload,
            "{}",
            json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": "ข้อความหลังบรรทัดใหญ่"}})
        )
        .unwrap();
        payload.resize(payload.len() + 1024, 0xff);

        let bounded = parse_codex_reader(io::Cursor::new(payload), "bounded", 512);
        assert_eq!(bounded.len(), 2);
        assert_eq!(bounded[0].role, "user");
        assert_eq!(bounded[0].text, "ข้อความก่อนบรรทัดใหญ่");
        assert_eq!(bounded[1].role, "assistant");
        assert_eq!(bounded[1].text, "ข้อความหลังบรรทัดใหญ่");

        // End-to-end file check exceeding the real MAX_LINE_BYTES (16 MiB) limit.
        let dir = tempdir().unwrap();
        let file = dir.path().join("oversized.jsonl");
        {
            let mut f = File::create(&file).unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "payload": {"type": "message", "role": "user", "content": "ก่อนบรรทัด 16MiB"}})
            )
            .unwrap();
            let chunk = vec![0xffu8; 64 * 1024];
            for _ in 0..=(MAX_LINE_BYTES / chunk.len()) {
                f.write_all(&chunk).unwrap();
            }
            f.write_all(b"\n").unwrap();
            writeln!(
                f,
                "{}",
                json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": "หลังบรรทัด 16MiB"}})
            )
            .unwrap();
        }

        let msgs = parse_codex_file(&file, "oversized");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].text, "ก่อนบรรทัด 16MiB");
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].text, "หลังบรรทัด 16MiB");
    }
}
