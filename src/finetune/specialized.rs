//! Specialized fine-tuning dataset formatters for PanyaForge:
//! - Tool / Function Calling (OpenAI / Qwen / vLLM / SGLang / Hermes)
//! - Prompt Complexity & Domain Router (Classifier + Tiny LLM)
//! - Contrastive Embeddings / Reranker Triplets (BGE-M3 / SEA-Embedding / Sentence-Transformers)
//! - Vision / Document OCR VLM (Qwen-VL / Typhoon-OCR / LLaVA)
//! - Speech-to-Text ASR (Whisper / Typhoon ASR)

use crate::profile::has_thai;
use crate::types::{AsrRecord, OcrRecord, ToolCallRecord, TurnPair};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

const OCR_USER_PROMPT: &str = "<image>\nTranscribe all text from this image accurately.";

// ---------------------------------------------------------------------------
// 1. Tool / Function Calling Formatter
// ---------------------------------------------------------------------------

fn tool_call_tag_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)<tool_call>\s*(\{.*?\})\s*</tool_call>")
            .expect("valid tool_call tag regex")
    })
}

fn shell_fence_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)```(?:bash|sh|zsh|shell)\s*\n(.*?)```")
            .expect("valid shell fence regex")
    })
}

/// Normalizes a raw `arguments` string into a valid JSON object `Map` and its
/// serialized JSON string so emitted function calls always obey JSON Schema.
fn normalize_arguments(raw: &str) -> (Map<String, Value>, String) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (Map::new(), "{}".to_string());
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => {
            let serialized = Value::Object(map.clone()).to_string();
            (map, serialized)
        }
        Ok(other) => {
            let mut map = Map::new();
            map.insert("input".to_string(), other);
            let serialized = Value::Object(map.clone()).to_string();
            (map, serialized)
        }
        Err(_) => {
            let mut map = Map::new();
            map.insert("input".to_string(), Value::String(trimmed.to_string()));
            let serialized = Value::Object(map.clone()).to_string();
            (map, serialized)
        }
    }
}

/// Infers a valid JSON Schema snippet for a single observed JSON value.
fn infer_value_schema(val: &Value) -> Value {
    match val {
        Value::Null => json!({"type": "string"}),
        Value::Bool(_) => json!({"type": "boolean"}),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                json!({"type": "integer"})
            } else {
                json!({"type": "number"})
            }
        }
        Value::String(_) => json!({"type": "string"}),
        Value::Array(items) => {
            if let Some(first) = items.first() {
                json!({"type": "array", "items": infer_value_schema(first)})
            } else {
                json!({"type": "array", "items": {"type": "string"}})
            }
        }
        Value::Object(map) => {
            let mut props = Map::new();
            for (k, v) in map {
                props.insert(k.clone(), infer_value_schema(v));
            }
            json!({"type": "object", "properties": props})
        }
    }
}

/// Returns true when `name` is a strict OpenAI / Qwen / vLLM / SGLang function
/// identifier: non-empty, <= 64 ASCII chars in `[A-Za-z0-9_-]`, containing at
/// least one alphanumeric character.
fn is_valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        && name.bytes().any(|b| b.is_ascii_alphanumeric())
}

/// Normalizes a raw tool name into a strict `[A-Za-z0-9_-]` function identifier
/// accepted by OpenAI, Qwen, vLLM, and SGLang tool-calling APIs.
fn sanitize_tool_name(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if is_valid_tool_name(trimmed) {
        return Some(trimmed.to_string());
    }
    let mut out = String::with_capacity(trimmed.len().min(64));
    let mut prev_replaced = false;
    for c in trimmed.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c);
            prev_replaced = false;
        } else if !out.is_empty() && !out.ends_with('_') && !prev_replaced {
            out.push('_');
            prev_replaced = true;
        }
    }
    if prev_replaced {
        out.pop();
    }
    if out.len() > 64 {
        out.truncate(64);
        while out.ends_with('_') && !trimmed.ends_with('_') {
            out.pop();
        }
    }
    is_valid_tool_name(&out).then_some(out)
}

struct NormalizedCall {
    name: String,
    args_map: Map<String, Value>,
    args_json: String,
    result: Option<String>,
}

/// Builds deduplicated OpenAI / Qwen / vLLM / SGLang tool JSON schemas from observed calls.
fn infer_tool_schemas(calls: &[NormalizedCall]) -> Vec<Value> {
    struct ToolSpec {
        properties: BTreeMap<String, Value>,
        required: Option<BTreeSet<String>>,
    }

    let mut specs: BTreeMap<String, ToolSpec> = BTreeMap::new();
    for call in calls {
        if !is_valid_tool_name(&call.name) {
            continue;
        }
        let keys: BTreeSet<String> = call.args_map.keys().cloned().collect();
        let entry = specs.entry(call.name.clone()).or_insert_with(|| ToolSpec {
            properties: BTreeMap::new(),
            required: None,
        });
        for (k, v) in &call.args_map {
            entry
                .properties
                .entry(k.clone())
                .or_insert_with(|| infer_value_schema(v));
        }
        entry.required = Some(match entry.required.take() {
            None => keys,
            Some(prev) => prev.intersection(&keys).cloned().collect(),
        });
    }

    specs
        .into_iter()
        .map(|(name, spec)| {
            let props: Map<String, Value> = spec.properties.into_iter().collect();
            let required: Vec<Value> = spec
                .required
                .unwrap_or_default()
                .into_iter()
                .map(Value::String)
                .collect();
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": format!("Invoke the `{name}` tool."),
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": required,
                    }
                }
            })
        })
        .collect()
}

/// Extracts clearly formatted tool calls from an assistant answer when structured
/// `tool_calls` are absent:
/// 1. Explicit `<tool_call>{...}</tool_call>` Hermes/Qwen tags with a `"name"`.
/// 2. Fenced shell blocks (`bash`/`sh`/`zsh`/`shell`) with explicit `$ <cmd>` prompts.
fn extract_pattern_tool_calls(answer: &str) -> Option<(Vec<ToolCallRecord>, String)> {
    // 1. Explicit <tool_call>{...}</tool_call> JSON tags.
    let mut tag_calls = Vec::new();
    for cap in tool_call_tag_regex().captures_iter(answer) {
        let Some(body) = cap.get(1).map(|m| m.as_str()) else {
            continue;
        };
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(body) else {
            continue;
        };
        let Some(name) = obj
            .get("name")
            .and_then(Value::as_str)
            .and_then(sanitize_tool_name)
        else {
            continue;
        };
        let arguments = match obj.get("arguments").or_else(|| obj.get("parameters")) {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => "{}".to_string(),
        };
        let result = obj
            .get("result")
            .and_then(Value::as_str)
            .map(str::to_owned);
        tag_calls.push(ToolCallRecord {
            name,
            arguments,
            result,
        });
    }
    if !tag_calls.is_empty() {
        let cleaned = tool_call_tag_regex().replace_all(answer, "").trim().to_string();
        return Some((tag_calls, cleaned));
    }

    // 2. Clearly formatted shell transcript blocks with `$ <command>` lines.
    let mut shell_calls = Vec::new();
    let mut matched_ranges = Vec::new();
    for cap in shell_fence_regex().captures_iter(answer) {
        let Some(full) = cap.get(0) else {
            continue;
        };
        let Some(body) = cap.get(1).map(|m| m.as_str()) else {
            continue;
        };
        let mut block_calls: Vec<(String, Vec<String>)> = Vec::new();
        for line in body.lines() {
            let trimmed_start = line.trim_start();
            if let Some(cmd) = trimmed_start.strip_prefix("$ ") {
                let cmd = cmd.trim();
                if !cmd.is_empty() {
                    block_calls.push((cmd.to_string(), Vec::new()));
                }
            } else if let Some((_, out_lines)) = block_calls.last_mut() {
                if !line.trim().is_empty() {
                    out_lines.push(line.to_string());
                }
            }
        }
        if !block_calls.is_empty() {
            matched_ranges.push(full.range());
            for (cmd, out_lines) in block_calls {
                let result = if out_lines.is_empty() {
                    None
                } else {
                    Some(out_lines.join("\n"))
                };
                shell_calls.push(ToolCallRecord {
                    name: "run_shell".to_string(),
                    arguments: json!({"command": cmd}).to_string(),
                    result,
                });
            }
        }
    }

    if !shell_calls.is_empty() {
        let mut cleaned = String::with_capacity(answer.len());
        let mut cursor = 0usize;
        for range in matched_ranges {
            cleaned.push_str(&answer[cursor..range.start]);
            cursor = range.end;
        }
        cleaned.push_str(&answer[cursor..]);
        let cleaned = cleaned.trim().to_string();
        return Some((shell_calls, cleaned));
    }

    None
}

/// Strips trailing whitespace and leading blank lines from tool output while
/// preserving significant leading column indentation (e.g. `git status -s`
/// lines such as `" M src/lib.rs"`).
fn trim_tool_result(raw: &str) -> &str {
    let mut rest = raw.trim_end();
    while let Some((line, after)) = rest.split_once('\n') {
        if line.trim().is_empty() {
            rest = after;
        } else {
            break;
        }
    }
    rest
}

/// Formats turns with structured `tool_calls` (or clearly formatted tool/command
/// execution patterns) into OpenAI / Qwen / vLLM / SGLang function-calling training records.
pub fn format_tool_calling(pairs: &[TurnPair]) -> Vec<Value> {
    let mut out = Vec::new();

    for pair in pairs {
        let prompt = pair.prompt.trim();
        if prompt.is_empty() {
            continue;
        }

        let (raw_calls, final_answer): (Vec<ToolCallRecord>, String) =
            if !pair.tool_calls.is_empty() {
                (pair.tool_calls.clone(), pair.answer.trim().to_string())
            } else if let Some((extracted, cleaned)) = extract_pattern_tool_calls(&pair.answer) {
                let answer_text = if cleaned.is_empty() {
                    pair.answer.trim().to_string()
                } else {
                    cleaned
                };
                (extracted, answer_text)
            } else {
                continue;
            };

        let normalized: Vec<NormalizedCall> = raw_calls
            .into_iter()
            .filter_map(|tc| {
                let name = sanitize_tool_name(&tc.name)?;
                let (args_map, args_json) = normalize_arguments(&tc.arguments);
                Some(NormalizedCall {
                    name,
                    args_map,
                    args_json,
                    result: tc.result,
                })
            })
            .collect();

        if normalized.is_empty() {
            continue;
        }

        let tools = infer_tool_schemas(&normalized);

        let assistant_tool_calls: Vec<Value> = normalized
            .iter()
            .enumerate()
            .map(|(i, call)| {
                json!({
                    "id": format!("call_{}", i + 1),
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.args_json,
                    }
                })
            })
            .collect();

        let mut messages = Vec::with_capacity(3 + normalized.len());
        messages.push(json!({
            "role": "user",
            "content": prompt,
        }));
        messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": assistant_tool_calls,
        }));

        for (i, call) in normalized.iter().enumerate() {
            let content = call
                .result
                .as_deref()
                .map(trim_tool_result)
                .filter(|s| !s.is_empty())
                .unwrap_or("(ok)");
            messages.push(json!({
                "role": "tool",
                "tool_call_id": format!("call_{}", i + 1),
                "name": call.name,
                "content": content,
            }));
        }

        if !final_answer.is_empty() {
            messages.push(json!({
                "role": "assistant",
                "content": final_answer,
            }));
        }

        out.push(json!({
            "tools": tools,
            "messages": messages,
        }));
    }

    out
}

// ---------------------------------------------------------------------------
// 2. Prompt Complexity & Domain Router Formatter
// ---------------------------------------------------------------------------

fn review_domain_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:code\s+review|review|audit|pull\s+request|pr\s+#?\d+)\b|รีวิว|ตรวจสอบโค้ด|ตรวจโค้ด",
        )
        .expect("valid review domain regex")
    })
}

fn error_trace_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:traceback\s*\(|thread\s+'.+'\s+panicked|error\[e\d+\]|exception:|syntaxerror|typeerror|referenceerror|nullpointerexception|stack\s+trace|segmentation\s+fault)",
        )
        .expect("valid error trace regex")
    })
}

fn code_domain_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:```|\b(?:fn|def|class|async|await|impl|struct|enum|refactor|compile|debug|endpoint|regex|sql|cargo|pytest|npm|kubectl|docker)\b|\.(?:rs|py|ts|tsx|js|jsx|go|java|cpp|c|h|rb|php|sh|sql|toml|yaml|yml|json|css|html)\b|โค้ด|บั๊ก|ดีบัก)",
        )
        .expect("valid code domain regex")
    })
}

fn reasoning_domain_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:step[\s-]+by[\s-]+step|prove|derive|analyze|analysis|architecture|trade[\s-]?offs?|compare|root\s+cause|algorithm|time\s+complexity|explain\s+why|design\s+a)\b|วิเคราะห์|ออกแบบ|เปรียบเทียบ|ทีละขั้น|เหตุผล",
        )
        .expect("valid reasoning domain regex")
    })
}

fn multi_step_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?im)(?:^\s*\d+\.\s+|^\s*[-*]\s+|\b(?:step\s+\d+|first\b.*\bthen\b|finally|pipeline|workflow|multi[\s-]step|end[\s-]to[\s-]end)\b|ขั้นตอน|ทีละขั้น|เริ่มจาก|จากนั้น|ต่อด้วย|แล้วค่อย|ตั้งแต่ต้นจนจบ|ครบวงจร)",
        )
        .expect("valid multi-step regex")
    })
}

fn thai_engineering_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"ออกแบบระบบ|สถาปัตยกรรม|วิเคราะห์|แก้บั๊ก|เปรียบเทียบ|ปรับจูน|เทรนโมเดล|ปรับประสิทธิภาพ|คอขวด|วางระบบ|ย้ายข้อมูล|โครงสร้างระบบ|ดีบัก",
        )
        .expect("valid thai engineering regex")
    })
}

/// Counts ML / systems engineering terms across ASCII token runs so terms embedded
/// inside Thai text without spaces (e.g. `รันvLLMบนTensorRT-LLM`) are still matched.
fn count_ml_systems_cues(prompt: &str) -> usize {
    let mut hits = 0usize;
    let mut prev_token: Option<(String, usize)> = None;
    let mut start: Option<usize> = None;

    let mut flush = |token_start: usize, token_end: usize| {
        let tok = prompt[token_start..token_end]
            .trim_matches(['-', '_'])
            .to_ascii_lowercase();
        if tok.is_empty() {
            return;
        }
        let matched_single = matches!(
            tok.as_str(),
            "fine-tune"
                | "fine-tuning"
                | "finetune"
                | "finetuning"
                | "tensorrt"
                | "tensorrt-llm"
                | "tensorrt_llm"
                | "vllm"
                | "sglang"
                | "qlora"
                | "lora"
                | "dpo"
                | "grpo"
                | "orpo"
                | "simpo"
                | "rlhf"
                | "quantize"
                | "quantization"
                | "gguf"
                | "mlx"
                | "cuda"
                | "triton"
                | "onnx"
                | "kv-cache"
                | "kv_cache"
                | "flash-attention"
                | "flash_attention"
                | "kubernetes"
                | "k8s"
                | "microservice"
                | "microservices"
                | "benchmark"
                | "zero-downtime"
                | "deadlock"
        );
        if matched_single {
            hits += 1;
        } else if let Some((ref prev, prev_end)) = prev_token {
            let between = &prompt[prev_end..token_start];
            if !between.is_empty()
                && between.chars().all(char::is_whitespace)
                && matches!(
                    (prev.as_str(), tok.as_str()),
                    ("fine", "tune" | "tuning")
                        | ("kv", "cache")
                        | ("memory", "leak")
                        | ("race", "condition")
                        | ("flash", "attention")
                        | ("zero", "downtime")
                )
            {
                hits += 1;
            }
        }
        prev_token = Some((tok, token_end));
    };

    for (idx, ch) in prompt.char_indices() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            start.get_or_insert(idx);
        } else if let Some(s) = start.take() {
            flush(s, idx);
        }
    }
    if let Some(s) = start {
        flush(s, prompt.len());
    }
    hits
}

fn classify_domain(prompt: &str) -> &'static str {
    if review_domain_regex().is_match(prompt) {
        "review"
    } else if error_trace_regex().is_match(prompt) || code_domain_regex().is_match(prompt) {
        "code"
    } else if reasoning_domain_regex().is_match(prompt) {
        "reasoning"
    } else if has_thai(prompt) {
        "thai"
    } else {
        "general"
    }
}

fn classify_complexity(pair: &TurnPair) -> &'static str {
    let prompt = pair.prompt.trim();
    let answer = pair.answer.trim();
    let raw_prompt_chars = prompt.chars().count();
    // Thai script carries more words per character because it omits inter-word spaces.
    let eff_prompt_chars = if has_thai(prompt) {
        (raw_prompt_chars * 135) / 100
    } else {
        raw_prompt_chars
    };
    let answer_chars = answer.chars().count();

    let mut score: u32 = 0;

    // 1. Prompt length
    if eff_prompt_chars >= 400 {
        score += 3;
    } else if eff_prompt_chars >= 150 {
        score += 2;
    } else if eff_prompt_chars >= 60 {
        score += 1;
    }

    // 2. Multi-step cues (lists, step markers, multiple questions)
    let multi_hits = multi_step_regex().find_iter(prompt).count();
    let question_marks = prompt.chars().filter(|&c| c == '?').count();
    if multi_hits >= 2 || (multi_hits >= 1 && question_marks >= 2) {
        score += 2;
    } else if multi_hits == 1 || question_marks >= 2 {
        score += 1;
    }

    // 3. Code / error traces
    if error_trace_regex().is_match(prompt) || prompt.contains("```") {
        score += 2;
    } else if code_domain_regex().is_match(prompt) {
        score += 1;
    }

    // 4. Reasoning / review depth cue
    if reasoning_domain_regex().is_match(prompt) || review_domain_regex().is_match(prompt) {
        score += 1;
    }

    // 5. Observed tool calls
    if pair.tool_calls.len() >= 2 {
        score += 2;
    } else if pair.tool_calls.len() == 1 {
        score += 1;
    }

    // 6. Answer length
    if answer_chars >= 1500 {
        score += 2;
    } else if answer_chars >= 400 {
        score += 1;
    }

    // 7. Thai & ML/systems engineering complexity cues
    let eng_hits =
        thai_engineering_regex().find_iter(prompt).count() + count_ml_systems_cues(prompt);
    if eng_hits >= 2 {
        score += 2;
    } else if eng_hits == 1 {
        // Ensure concise Thai engineering prompts (e.g. `fine-tune`, `tensorrt`, `vllm`)
        // are not under-classified as `"easy"` when no other heuristic fired yet.
        score += if has_thai(prompt) && score == 0 { 2 } else { 1 };
    }

    if score >= 4 {
        "hard"
    } else if score >= 2 {
        "medium"
    } else {
        "easy"
    }
}

/// Auto-labels prompt complexity (`"easy"`, `"medium"`, `"hard"`) and domain
/// (`"code"`, `"thai"`, `"review"`, `"reasoning"`, `"general"`) and emits records
/// usable by both sequence classifiers and tiny LLM routers (e.g. Gemma 3 4B).
pub fn format_router(pairs: &[TurnPair]) -> Vec<Value> {
    let mut out = Vec::new();

    for pair in pairs {
        let prompt = pair.prompt.trim();
        if prompt.is_empty() {
            continue;
        }
        let complexity = classify_complexity(pair);
        let domain = classify_domain(prompt);

        let user_msg = format!(
            "Classify the complexity (easy, medium, hard) and domain (code, thai, review, reasoning, general) of the following prompt.\n\nPrompt:\n{prompt}"
        );
        let assistant_msg = json!({
            "label": complexity,
            "domain": domain,
        })
        .to_string();

        out.push(json!({
            "text": prompt,
            "label": complexity,
            "domain": domain,
            "messages": [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        }));
    }

    out
}

// ---------------------------------------------------------------------------
// 3. Contrastive Embeddings / Reranker Triplets Formatter
// ---------------------------------------------------------------------------

fn fnv1a64(parts: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &b in *part {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Builds contrastive `(query, positive, negative)` triplets for BGE-M3,
/// SEA-Embedding, and Sentence-Transformers.
///
/// Deterministically selects each `negative` from a **different** `session`
/// (and with text distinct from `positive`), returning an empty vec when fewer
/// than 2 valid pairs or fewer than 2 distinct sessions exist.
pub fn format_embeddings(pairs: &[TurnPair]) -> Vec<Value> {
    let valid: Vec<&TurnPair> = pairs
        .iter()
        .filter(|p| !p.prompt.trim().is_empty() && !p.answer.trim().is_empty())
        .collect();

    if valid.len() < 2 {
        return Vec::new();
    }

    // Group valid indices by session in deterministic sorted order.
    let mut by_session: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, p) in valid.iter().enumerate() {
        by_session.entry(p.session.as_str()).or_default().push(idx);
    }

    if by_session.len() < 2 {
        return Vec::new();
    }

    let sessions: Vec<(&str, Vec<usize>)> = by_session.into_iter().collect();
    let session_pos: HashMap<&str, usize> = sessions
        .iter()
        .enumerate()
        .map(|(pos, (s, _))| (*s, pos))
        .collect();
    let other_count = sessions.len() - 1;

    let mut out = Vec::with_capacity(valid.len());
    for (i, pair) in valid.iter().enumerate() {
        let query = pair.prompt.trim();
        let positive = pair.answer.trim();
        let my_s = session_pos[pair.session.as_str()];

        let idx_bytes = (i as u64).to_le_bytes();
        let h = fnv1a64(&[pair.session.as_bytes(), query.as_bytes(), &idx_bytes]);
        let start_slot = (h as usize) % other_count;
        let local_seed = (h >> 32) as usize;

        let mut chosen: Option<&TurnPair> = None;
        'outer: for s_off in 0..other_count {
            let slot = (start_slot + s_off) % other_count;
            let neg_s = if slot >= my_s { slot + 1 } else { slot };
            let bucket = &sessions[neg_s].1;
            let b_start = local_seed % bucket.len();
            for b_off in 0..bucket.len() {
                let cand = valid[bucket[(b_start + b_off) % bucket.len()]];
                if cand.answer.trim() != positive {
                    chosen = Some(cand);
                    break 'outer;
                }
            }
        }

        if let Some(neg) = chosen {
            out.push(json!({
                "query": query,
                "positive": positive,
                "negative": neg.answer.trim(),
                "session": pair.session,
                "negative_session": neg.session,
                "source": pair.source,
            }));
        }
    }

    out
}

// ---------------------------------------------------------------------------
// 4 & 5. Vision / OCR VLM & Speech / ASR Formatters (Strict Split Protection)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitBucket {
    Train,
    Val,
    Test,
}

/// Strictly classifies a dataset split string so `"test"` / holdout records
/// can **never** enter `train`.
fn classify_split(split: &str) -> SplitBucket {
    let norm = split.trim().to_ascii_lowercase();
    if norm == "train" {
        SplitBucket::Train
    } else if norm == "test"
        || norm == "eval"
        || norm == "holdout"
        || norm.contains("test")
    {
        SplitBucket::Test
    } else {
        // `val`, `valid`, `validation`, `dev`, or any unrecognized split safely
        // routes to `val` rather than leaking into `train`.
        SplitBucket::Val
    }
}

/// Formats OCR records into Qwen-VL / Typhoon-OCR / LLaVA compatible VLM JSON
/// values, split strictly into `(train, val, test)` by `r.split`.
///
/// **`test` records NEVER enter `train`.**
pub fn format_vision_ocr(records: &[OcrRecord]) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut test = Vec::new();

    for r in records {
        if r.image.trim().is_empty() || r.text.trim().is_empty() {
            continue;
        }
        let item = json!({
            "images": [r.image],
            "messages": [
                {"role": "user", "content": OCR_USER_PROMPT},
                {"role": "assistant", "content": r.text},
            ],
            "source": r.source,
        });
        match classify_split(&r.split) {
            SplitBucket::Train => train.push(item),
            SplitBucket::Val => val.push(item),
            SplitBucket::Test => test.push(item),
        }
    }

    (train, val, test)
}

/// Formats ASR records into Whisper / Typhoon ASR compatible JSON values,
/// split strictly into `(train, val, test)` by `r.split`.
///
/// **`test` records NEVER enter `train`.**
pub fn format_speech_asr(records: &[AsrRecord]) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut test = Vec::new();

    for r in records {
        if r.audio.trim().is_empty() || r.text.trim().is_empty() {
            continue;
        }
        let language = r
            .lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("th");
        let item = json!({
            "audio": r.audio,
            "text": r.text,
            "duration": r.duration_sec,
            "language": language,
            "source": r.source,
        });
        match classify_split(&r.split) {
            SplitBucket::Train => train.push(item),
            SplitBucket::Val => val.push(item),
            SplitBucket::Test => test.push(item),
        }
    }

    (train, val, test)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pair(session: &str, prompt: &str, answer: &str, tool_calls: Vec<ToolCallRecord>) -> TurnPair {
        TurnPair {
            source: "claude".to_string(),
            session: session.to_string(),
            prompt: prompt.to_string(),
            answer: answer.to_string(),
            model: Some("test-model".to_string()),
            ts: None,
            tool_calls,
        }
    }

    #[test]
    fn test_format_tool_calling_structured_and_schema_inference() {
        let pairs = vec![
            make_pair(
                "s1",
                "Read Cargo.toml and check line count.",
                "Cargo.toml has 41 lines.",
                vec![
                    ToolCallRecord {
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"Cargo.toml","start_line":1}"#.to_string(),
                        result: Some("[package]\nname = \"panyaforge\"".to_string()),
                    },
                    ToolCallRecord {
                        name: "read_file".to_string(),
                        arguments: r#"{"path":"src/lib.rs"}"#.to_string(),
                        result: Some("pub mod types;".to_string()),
                    },
                    ToolCallRecord {
                        name: "raw_tool".to_string(),
                        arguments: "not-json-arg".to_string(),
                        result: None,
                    },
                ],
            ),
            // Plain Q&A without tool calls or command execution patterns must be skipped.
            make_pair("s1", "What is Rust?", "A systems programming language.", vec![]),
        ];

        let out = format_tool_calling(&pairs);
        assert_eq!(out.len(), 1);

        let rec = &out[0];
        let tools = rec["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 2); // deduplicated: raw_tool, read_file

        // read_file schema has both properties, but only `path` is required (present in both calls).
        let read_schema = tools
            .iter()
            .find(|t| t["function"]["name"] == "read_file")
            .expect("read_file schema");
        assert_eq!(
            read_schema["function"]["parameters"]["properties"]["path"]["type"],
            "string"
        );
        assert_eq!(
            read_schema["function"]["parameters"]["properties"]["start_line"]["type"],
            "integer"
        );
        assert_eq!(
            read_schema["function"]["parameters"]["required"],
            json!(["path"])
        );

        // raw_tool non-JSON argument wrapped into valid JSON object schema.
        let raw_schema = tools
            .iter()
            .find(|t| t["function"]["name"] == "raw_tool")
            .expect("raw_tool schema");
        assert_eq!(
            raw_schema["function"]["parameters"]["properties"]["input"]["type"],
            "string"
        );

        let msgs = rec["messages"].as_array().expect("messages array");
        // user + assistant(tool_calls) + 3 tool responses + final assistant
        assert_eq!(msgs.len(), 6);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["content"], "");
        let calls = msgs[1]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 3);
        // Every emitted arguments string must parse as a JSON object.
        for c in calls {
            let arg_str = c["function"]["arguments"].as_str().unwrap();
            let parsed: Value = serde_json::from_str(arg_str).expect("valid json arguments");
            assert!(parsed.is_object());
        }
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["name"], "read_file");
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["content"], "(ok)");
        assert_eq!(msgs[5]["role"], "assistant");
        assert_eq!(msgs[5]["content"], "Cargo.toml has 41 lines.");
    }

    #[test]
    fn test_format_tool_calling_extracts_explicit_patterns_only() {
        let pairs = vec![
            // Explicit <tool_call> tag
            make_pair(
                "s1",
                "Search weather in Bangkok",
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Bangkok\"}}</tool_call>\nIt is 32C in Bangkok.",
                vec![],
            ),
            // Explicit shell command execution fence with `$ ` prompt
            make_pair(
                "s2",
                "Check git status",
                "```bash\n$ git status -s\n M src/lib.rs\n```\nThere is one modified file.",
                vec![],
            ),
            // Regular code snippet without `$ ` prompt must NOT be extracted
            make_pair(
                "s3",
                "Show a bash loop example",
                "```bash\nfor f in *.rs; do echo \"$f\"; done\n```",
                vec![],
            ),
        ];

        let out = format_tool_calling(&pairs);
        assert_eq!(out.len(), 2);

        assert_eq!(out[0]["tools"][0]["function"]["name"], "get_weather");
        assert_eq!(out[0]["messages"][3]["content"], "It is 32C in Bangkok.");

        assert_eq!(out[1]["tools"][0]["function"]["name"], "run_shell");
        assert_eq!(
            out[1]["messages"][1]["tool_calls"][0]["function"]["arguments"],
            r#"{"command":"git status -s"}"#
        );
        assert_eq!(out[1]["messages"][2]["content"], " M src/lib.rs");
        assert_eq!(out[1]["messages"][3]["content"], "There is one modified file.");
    }

    #[test]
    fn test_format_router_complexity_and_domains() {
        let pairs = vec![
            // Easy + general
            make_pair("s1", "What is the capital of Japan?", "Tokyo.", vec![]),
            // Easy + thai
            make_pair("s2", "สวัสดีครับ", "สวัสดีครับ มีอะไรให้ช่วยไหมครับ", vec![]),
            // Medium + reasoning
            make_pair(
                "s3",
                "Compare the main trade-offs between SQLite and PostgreSQL for a local desktop tool.",
                "SQLite runs embedded with zero setup while PostgreSQL adds concurrent multi-writer server features.",
                vec![],
            ),
            // Hard + code (error trace + multi-step + long answer)
            make_pair(
                "s4",
                "Diagnose this Rust failure:\n```text\nthread 'main' panicked at src/main.rs:42\n```\n1. Find the root cause.\n2. Propose a fix with tests.",
                &"Detailed debugging analysis and patch. ".repeat(60),
                vec![ToolCallRecord {
                    name: "read_file".to_string(),
                    arguments: r#"{"path":"src/main.rs"}"#.to_string(),
                    result: None,
                }],
            ),
            // Review domain
            make_pair(
                "s5",
                "ช่วยรีวิวและตรวจสอบโค้ด PR นี้ว่ามีจุดเสี่ยงด้านความปลอดภัยตรงไหนบ้าง",
                "พบจุดเสี่ยง 2 จุด...",
                vec![],
            ),
        ];

        let out = format_router(&pairs);
        assert_eq!(out.len(), 5);

        assert_eq!(out[0]["label"], "easy");
        assert_eq!(out[0]["domain"], "general");

        assert_eq!(out[1]["label"], "easy");
        assert_eq!(out[1]["domain"], "thai");

        assert_eq!(out[2]["label"], "medium");
        assert_eq!(out[2]["domain"], "reasoning");

        assert_eq!(out[3]["label"], "hard");
        assert_eq!(out[3]["domain"], "code");

        assert_eq!(out[4]["domain"], "review");

        // Verify dual compatibility: sequence classifier keys + tiny LLM router messages.
        for rec in &out {
            assert!(rec["text"].as_str().is_some());
            assert!(["easy", "medium", "hard"].contains(&rec["label"].as_str().unwrap()));
            assert!(["code", "thai", "review", "reasoning", "general"]
                .contains(&rec["domain"].as_str().unwrap()));
            let msgs = rec["messages"].as_array().unwrap();
            assert_eq!(msgs.len(), 2);
            assert_eq!(msgs[0]["role"], "user");
            assert_eq!(msgs[1]["role"], "assistant");
            let parsed: Value =
                serde_json::from_str(msgs[1]["content"].as_str().unwrap()).expect("valid JSON");
            assert_eq!(parsed["label"], rec["label"]);
            assert_eq!(parsed["domain"], rec["domain"]);
        }
    }

    #[test]
    fn test_format_embeddings_distinct_session_and_deterministic() {
        // Fewer than 2 pairs -> empty
        let single = vec![make_pair("s1", "q1", "a1", vec![])];
        assert!(format_embeddings(&single).is_empty());

        // Same session only -> never marks same-conversation text as negative
        let same_session = vec![
            make_pair("s1", "q1", "a1", vec![]),
            make_pair("s1", "q2", "a2", vec![]),
        ];
        assert!(format_embeddings(&same_session).is_empty());

        // Multiple sessions -> deterministic triplets with strictly distinct negative_session
        let multi = vec![
            make_pair("session_a", "How to install Rust?", "Use rustup from rustup.rs.", vec![]),
            make_pair("session_a", "What is cargo?", "Cargo is Rust's build and package manager.", vec![]),
            make_pair("session_b", "สวัสดีภาษาไทย", "สวัสดีครับ ยินดีที่ได้ช่วยครับ", vec![]),
            make_pair("session_c", "Explain LoRA rank", "Rank r controls low-rank adapter capacity.", vec![]),
        ];

        let run1 = format_embeddings(&multi);
        let run2 = format_embeddings(&multi);
        assert_eq!(run1, run2, "negative sampling must be deterministic");
        assert_eq!(run1.len(), 4);

        for rec in &run1 {
            let sess = rec["session"].as_str().unwrap();
            let neg_sess = rec["negative_session"].as_str().unwrap();
            assert_ne!(sess, neg_sess, "negative must come from a different session");
            assert_ne!(
                rec["positive"].as_str().unwrap(),
                rec["negative"].as_str().unwrap(),
                "negative text must differ from positive"
            );
            assert!(!rec["query"].as_str().unwrap().is_empty());
        }
    }

    #[test]
    fn test_format_vision_ocr_strict_test_holdout() {
        let records = vec![
            OcrRecord {
                image: "/data/img1.png".to_string(),
                text: "ใบเสร็จรับเงิน 100 บาท".to_string(),
                source: "receipts".to_string(),
                split: "train".to_string(),
            },
            OcrRecord {
                image: "/data/img2.png".to_string(),
                text: "รายงานประจำปี".to_string(),
                source: "reports".to_string(),
                split: "val".to_string(),
            },
            OcrRecord {
                image: "/data/img3_secret_test.png".to_string(),
                text: "ห้ามนำไปเทรน".to_string(),
                source: "receipts".to_string(),
                split: "test".to_string(),
            },
            OcrRecord {
                image: "/data/img4_test_upper.png".to_string(),
                text: "Holdout sample".to_string(),
                source: "receipts".to_string(),
                split: "TEST".to_string(),
            },
        ];

        let (train, val, test) = format_vision_ocr(&records);
        assert_eq!(train.len(), 1);
        assert_eq!(val.len(), 1);
        assert_eq!(test.len(), 2);

        // Verify schema on train item
        assert_eq!(train[0]["images"], json!(["/data/img1.png"]));
        assert_eq!(train[0]["messages"][0]["role"], "user");
        assert_eq!(
            train[0]["messages"][0]["content"],
            "<image>\nTranscribe all text from this image accurately."
        );
        assert_eq!(train[0]["messages"][1]["role"], "assistant");
        assert_eq!(train[0]["messages"][1]["content"], "ใบเสร็จรับเงิน 100 บาท");
        assert_eq!(train[0]["source"], "receipts");

        // Strict holdout protection: test images must NEVER appear in train or val
        for item in train.iter().chain(val.iter()) {
            let img = item["images"][0].as_str().unwrap();
            assert!(!img.contains("test"), "test record leaked into non-test split: {img}");
        }
    }

    #[test]
    fn test_format_speech_asr_strict_test_holdout_and_default_lang() {
        let records = vec![
            AsrRecord {
                audio: "/audio/a1.wav".to_string(),
                text: "สวัสดีตอนเช้า".to_string(),
                duration_sec: Some(2.4),
                lang: None, // defaults to "th"
                source: "meetings".to_string(),
                split: "train".to_string(),
            },
            AsrRecord {
                audio: "/audio/a2.wav".to_string(),
                text: "Hello world".to_string(),
                duration_sec: Some(1.5),
                lang: Some("en".to_string()),
                source: "podcast".to_string(),
                split: "validation".to_string(),
            },
            AsrRecord {
                audio: "/audio/a3_test.wav".to_string(),
                text: "ชุดทดสอบห้ามเทรน".to_string(),
                duration_sec: None,
                lang: Some("".to_string()), // blank lang defaults to "th"
                source: "meetings".to_string(),
                split: "test".to_string(),
            },
        ];

        let (train, val, test) = format_speech_asr(&records);
        assert_eq!(train.len(), 1);
        assert_eq!(val.len(), 1);
        assert_eq!(test.len(), 1);

        assert_eq!(train[0]["audio"], "/audio/a1.wav");
        assert_eq!(train[0]["text"], "สวัสดีตอนเช้า");
        assert_eq!(train[0]["duration"], 2.4);
        assert_eq!(train[0]["language"], "th");
        assert_eq!(train[0]["source"], "meetings");

        assert_eq!(val[0]["language"], "en");

        assert_eq!(test[0]["audio"], "/audio/a3_test.wav");
        assert_eq!(test[0]["duration"], Value::Null);
        assert_eq!(test[0]["language"], "th");

        // Strict holdout protection: test audio must NEVER enter train
        for item in &train {
            assert_ne!(item["audio"], "/audio/a3_test.wav");
        }
    }

    #[test]
    fn test_format_tool_calling_strict_openai_vllm_schema_and_name_sanitization() {
        let long_name = format!("mcp.provider/{}", "a".repeat(80));
        let pairs = vec![
            make_pair(
                "s1",
                "Inspect config and run query",
                "Done inspecting and querying.",
                vec![
                    ToolCallRecord {
                        name: "mcp.fs/read file".to_string(),
                        arguments: r#"{"path":"Cargo.toml","tags":[]}"#.to_string(),
                        result: Some("ok".to_string()),
                    },
                    ToolCallRecord {
                        name: "default_api:run-query (v2)".to_string(),
                        arguments: r#"{"sql":"SELECT 1","opts":{"timeout":30}}"#.to_string(),
                        result: Some("1".to_string()),
                    },
                    ToolCallRecord {
                        name: long_name,
                        arguments: r#"{"flag":true}"#.to_string(),
                        result: Some("ok".to_string()),
                    },
                    // Invalid / non-ASCII-only tool names must be filtered out cleanly.
                    ToolCallRecord {
                        name: "!!!".to_string(),
                        arguments: "{}".to_string(),
                        result: None,
                    },
                    ToolCallRecord {
                        name: "---".to_string(),
                        arguments: "{}".to_string(),
                        result: None,
                    },
                    ToolCallRecord {
                        name: "เครื่องมือ".to_string(),
                        arguments: "{}".to_string(),
                        result: None,
                    },
                ],
            ),
            // Record whose tool calls all have invalid names must be skipped entirely.
            make_pair(
                "s2",
                "Invalid tool only",
                "No valid tool.",
                vec![ToolCallRecord {
                    name: "   ...   ".to_string(),
                    arguments: "{}".to_string(),
                    result: None,
                }],
            ),
            // Tag-extracted tool call with invalid separator chars is also sanitized.
            make_pair(
                "s3",
                "Check service health",
                "<tool_call>{\"name\":\"ops.health/check\",\"arguments\":{\"host\":\"localhost\"}}</tool_call>\nHealthy.",
                vec![],
            ),
        ];

        let out = format_tool_calling(&pairs);
        assert_eq!(out.len(), 2);

        for rec in &out {
            let tools = rec["tools"].as_array().expect("tools must be an array");
            assert!(!tools.is_empty());

            let mut declared_names = BTreeSet::new();
            for tool in tools {
                assert_eq!(tool["type"], "function");
                let func = tool["function"].as_object().expect("function object");

                let name = func
                    .get("name")
                    .and_then(Value::as_str)
                    .expect("function.name string");
                assert!(!name.is_empty() && name.len() <= 64);
                assert!(
                    name.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
                    "invalid OpenAI/vLLM tool name: {name}"
                );
                assert!(name.bytes().any(|b| b.is_ascii_alphanumeric()));
                declared_names.insert(name.to_string());

                let desc = func
                    .get("description")
                    .and_then(Value::as_str)
                    .expect("function.description string");
                assert!(!desc.trim().is_empty());

                let params = func
                    .get("parameters")
                    .and_then(Value::as_object)
                    .expect("function.parameters object");
                assert_eq!(
                    params.get("type").and_then(Value::as_str),
                    Some("object")
                );
                let props = params
                    .get("properties")
                    .and_then(Value::as_object)
                    .expect("parameters.properties object");
                let required = params
                    .get("required")
                    .and_then(Value::as_array)
                    .expect("parameters.required array");
                for req_key in required {
                    let key = req_key.as_str().expect("required key string");
                    assert!(
                        props.contains_key(key),
                        "required key `{key}` missing from properties"
                    );
                }
            }

            let msgs = rec["messages"].as_array().expect("messages array");
            let calls = msgs[1]["tool_calls"]
                .as_array()
                .expect("assistant tool_calls");
            for call in calls {
                assert_eq!(call["type"], "function");
                let call_name = call["function"]["name"].as_str().expect("call name");
                assert!(declared_names.contains(call_name));
            }
        }

        // Verify sanitized names and strict array `items` schema on record 0.
        let rec0_tools = out[0]["tools"].as_array().unwrap();
        assert_eq!(rec0_tools.len(), 3);
        let fs_tool = rec0_tools
            .iter()
            .find(|t| t["function"]["name"] == "mcp_fs_read_file")
            .expect("sanitized mcp_fs_read_file");
        assert_eq!(
            fs_tool["function"]["parameters"]["properties"]["tags"]["type"],
            "array"
        );
        assert!(
            fs_tool["function"]["parameters"]["properties"]["tags"]["items"].is_object(),
            "empty array property must still include a valid items schema"
        );
        assert!(rec0_tools
            .iter()
            .any(|t| t["function"]["name"] == "default_api_run-query_v2"));

        // Verify tag-extracted tool call sanitization on record 1.
        assert_eq!(out[1]["tools"][0]["function"]["name"], "ops_health_check");
    }

    #[test]
    fn test_format_router_thai_engineering_complexity() {
        let pairs = vec![
            // Concise Thai engineering prompts must NOT be under-classified as "easy".
            make_pair(
                "t1",
                "ช่วยออกแบบระบบ RAG สำหรับเอกสารองค์กร",
                "ใช้ vector store ร่วมกับ reranker",
                vec![],
            ),
            make_pair(
                "t2",
                "ช่วยวิเคราะห์ปัญหาความหน่วงของ API",
                "ตรวจพบ N+1 query",
                vec![],
            ),
            make_pair(
                "t3",
                "ช่วยแก้บั๊ก memory leak ใน worker",
                "ปิด buffer หลังจบงาน",
                vec![],
            ),
            make_pair(
                "t4",
                "เปรียบเทียบ vLLM กับ TensorRT สำหรับโมเดล 7B",
                "vLLM ยืดหยุ่นกว่า ส่วน TensorRT-LLM เร็วบน NVIDIA",
                vec![],
            ),
            make_pair(
                "t5",
                "วิธี fine-tune โมเดลภาษาไทย",
                "ใช้ QLoRA 4-bit",
                vec![],
            ),
            make_pair(
                "t6",
                "ตั้งค่าTensorRTบนเครื่องGPU",
                "ติดตั้ง TensorRT-LLM และ build engine",
                vec![],
            ),
            make_pair(
                "t7",
                "ปรับแต่งvLLMให้รองรับผู้ใช้พร้อมกันเยอะขึ้น",
                "ปรับ max-num-seqs และ gpu-memory-utilization",
                vec![],
            ),
            // Thai multi-step engineering prompts must classify as "hard".
            make_pair(
                "t8",
                "ช่วยออกแบบระบบ fine-tune โมเดลภาษาไทย ตั้งแต่ต้นจนจบ เริ่มจากเตรียมข้อมูล จากนั้นเปรียบเทียบการเสิร์ฟบน vLLM กับ TensorRT",
                "ขั้นตอนที่ 1 เตรียมชุดข้อมูล...",
                vec![],
            ),
            make_pair(
                "t9",
                "ช่วยวิเคราะห์และแก้บั๊ก latency สูงตอนเสิร์ฟโมเดลด้วย vLLM เริ่มจากตรวจ KV cache จากนั้นปรับ batch size และเปรียบเทียบผล benchmark",
                "เริ่มจากตรวจสอบการใช้งาน KV cache...",
                vec![],
            ),
            // Simple Thai prompts must remain "easy".
            make_pair(
                "t10",
                "สวัสดีตอนเช้าครับ",
                "สวัสดีครับ มีอะไรให้ช่วยไหมครับ",
                vec![],
            ),
            make_pair(
                "t11",
                "ช่วยแปลคำว่าขอบคุณเป็นภาษาญี่ปุ่นหน่อย",
                "Arigatou gozaimasu ครับ",
                vec![],
            ),
        ];

        let out = format_router(&pairs);
        assert_eq!(out.len(), 11);

        // Concise Thai engineering prompts: never "easy"
        for (idx, rec) in out.iter().enumerate().take(7) {
            let label = rec["label"].as_str().unwrap();
            assert_ne!(
                label, "easy",
                "Thai engineering prompt #{idx} (`{}`) must not be under-classified as easy",
                rec["text"]
            );
        }

        // Thai multi-step engineering prompts: "hard"
        assert_eq!(out[7]["label"], "hard");
        assert_eq!(out[8]["label"], "hard");

        // Simple Thai prompts: stay "easy"
        assert_eq!(out[9]["label"], "easy");
        assert_eq!(out[10]["label"], "easy");
    }

    #[test]
    fn test_adversarial_specialized_exporters_edge_cases() {
        // 1. format_tool_calling: malformed tags, non-ASCII-only & empty tool names, huge nested args
        let depth_valid = 32;
        let mut nested_valid = String::with_capacity(20_000);
        for _ in 0..depth_valid {
            nested_valid.push_str(r#"{"nested":"#);
        }
        nested_valid.push_str(&format!(r#"{{"payload":"{}"}}"#, "x".repeat(16_384)));
        for _ in 0..depth_valid {
            nested_valid.push('}');
        }

        // Exceeds serde_json's default 128-level recursion limit; must fall back cleanly without panic.
        let depth_extreme = 200;
        let mut nested_extreme = String::with_capacity(depth_extreme * 6 + 4);
        for _ in 0..depth_extreme {
            nested_extreme.push_str(r#"{"a":"#);
        }
        nested_extreme.push('1');
        for _ in 0..depth_extreme {
            nested_extreme.push('}');
        }

        let tool_pairs = [
            // Malformed <tool_call> tag only -> dropped cleanly
            make_pair(
                "adv_tc_1",
                "Run broken tag",
                "<tool_call>{broken json}</tool_call>",
                Vec::new(),
            ),
            // Tag with non-ASCII-only tool name and empty tool name -> dropped cleanly
            make_pair(
                "adv_tc_2",
                "Run invalid tag names",
                "<tool_call>{\"name\":\"เครื่องมือ!!!\",\"arguments\":{}}</tool_call>\n<tool_call>{\"name\":\"\",\"arguments\":{}}</tool_call>",
                Vec::new(),
            ),
            // Structured calls with invalid names only -> dropped cleanly
            make_pair(
                "adv_tc_3",
                "Invalid structured tool names",
                "Nothing valid here.",
                vec![
                    ToolCallRecord {
                        name: "เครื่องมือ!!!".to_string(),
                        arguments: "{}".to_string(),
                        result: Some("ignored".to_string()),
                    },
                    ToolCallRecord {
                        name: String::new(),
                        arguments: "{}".to_string(),
                        result: None,
                    },
                ],
            ),
            // Mix of invalid calls + huge deeply nested arguments -> invalid dropped, valid preserved
            make_pair(
                "adv_tc_4",
                "Run huge nested tool",
                "Completed huge nested call.",
                vec![
                    ToolCallRecord {
                        name: "เครื่องมือ!!!".to_string(),
                        arguments: "{}".to_string(),
                        result: None,
                    },
                    ToolCallRecord {
                        name: String::new(),
                        arguments: "{}".to_string(),
                        result: None,
                    },
                    ToolCallRecord {
                        name: "deep_valid_tool".to_string(),
                        arguments: nested_valid,
                        result: Some("ok".to_string()),
                    },
                    ToolCallRecord {
                        name: "deep_extreme_tool".to_string(),
                        arguments: nested_extreme,
                        result: Some("fallback_ok".to_string()),
                    },
                ],
            ),
        ];

        let tool_out = format_tool_calling(&tool_pairs);
        assert_eq!(tool_out.len(), 1);
        let tools = tool_out[0]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 2);
        let emitted_names: Vec<&str> = tools
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert_eq!(emitted_names, ["deep_extreme_tool", "deep_valid_tool"]);
        let calls = tool_out[0]["messages"][1]["tool_calls"]
            .as_array()
            .expect("assistant tool_calls");
        assert_eq!(calls.len(), 2);
        for call in calls {
            let arg_str = call["function"]["arguments"]
                .as_str()
                .expect("arguments string");
            let parsed: Value = serde_json::from_str(arg_str).expect("valid JSON arguments");
            assert!(parsed.is_object());
        }

        // 2. format_embeddings: 10 turns all in the SAME session -> returns empty vec
        let same_session_pairs: Vec<TurnPair> = (0..10)
            .map(|i| {
                make_pair(
                    "single_session_only",
                    &format!("Question number {i} in the same conversation"),
                    &format!("Distinct answer number {i} in the same conversation"),
                    Vec::new(),
                )
            })
            .collect();
        assert!(
            format_embeddings(&same_session_pairs).is_empty(),
            "same-session turns must never be paired as negatives"
        );

        // 3. format_router: empty prompt, 20KB prompt, Thai+emoji prompt -> valid label & non-empty domain
        let empty_pair = make_pair("adv_r_empty", "", "ignored", Vec::new());
        assert!(["easy", "medium", "hard"].contains(&classify_complexity(&empty_pair)));
        assert!(!classify_domain(&empty_pair.prompt).is_empty());

        let prompt_20kb = "Analyze distributed system bottlenecks and latency spikes. ".repeat(360);
        assert!(prompt_20kb.len() >= 20_480);
        let thai_emoji_prompt = "สวัสดีครับ 🚀🔥🙏 ช่วยสรุปเนื้อหานี้แบบสั้นๆ ให้หน่อย 😊✨";
        let thai_emoji_eng_prompt = "ช่วยปรับจูน🚀vLLM🔥บนGPUให้รองรับโหลดสูงขึ้น🙏✨";

        let router_pairs = [
            empty_pair,
            make_pair("adv_r_ws", "   \n\t  ", "ignored", Vec::new()),
            make_pair("adv_r_20kb", &prompt_20kb, "Detailed analysis.", Vec::new()),
            make_pair(
                "adv_r_thai_emoji",
                thai_emoji_prompt,
                "สรุปสั้นๆ ครับ",
                Vec::new(),
            ),
            make_pair(
                "adv_r_thai_emoji_eng",
                thai_emoji_eng_prompt,
                "ปรับ batch size",
                Vec::new(),
            ),
        ];

        let router_out = format_router(&router_pairs);
        assert_eq!(router_out.len(), 3);
        assert_eq!(router_out[0]["label"], "hard");
        assert_eq!(router_out[1]["domain"], "thai");
        for rec in &router_out {
            let label = rec["label"].as_str().expect("router label");
            let domain = rec["domain"].as_str().expect("router domain");
            assert!(
                ["easy", "medium", "hard"].contains(&label),
                "unexpected router label: {label}"
            );
            assert!(!domain.is_empty(), "router domain must be non-empty");
        }

        // 4. format_vision_ocr & format_speech_asr: unknown/mixed-case splits
        let ocr_records = [
            OcrRecord {
                image: "/ocr/train_lower.png".to_string(),
                text: "train sample".to_string(),
                source: "s".to_string(),
                split: "train".to_string(),
            },
            OcrRecord {
                image: "/ocr/train_mixed.png".to_string(),
                text: "train mixed case".to_string(),
                source: "s".to_string(),
                split: "Train".to_string(),
            },
            OcrRecord {
                image: "/ocr/holdout_upper.png".to_string(),
                text: "must not enter train".to_string(),
                source: "s".to_string(),
                split: "TEST".to_string(),
            },
            OcrRecord {
                image: "/ocr/holdout_mixed.png".to_string(),
                text: "must not enter train".to_string(),
                source: "s".to_string(),
                split: "  TeSt  ".to_string(),
            },
            OcrRecord {
                image: "/ocr/holdout_sub.png".to_string(),
                text: "must not enter train".to_string(),
                source: "s".to_string(),
                split: "train_Test_v2".to_string(),
            },
            OcrRecord {
                image: "/ocr/val_mixed.png".to_string(),
                text: "val sample".to_string(),
                source: "s".to_string(),
                split: "Val".to_string(),
            },
            OcrRecord {
                image: "/ocr/custom_split.png".to_string(),
                text: "custom split sample".to_string(),
                source: "s".to_string(),
                split: "custom".to_string(),
            },
        ];

        let (ocr_train, ocr_val, ocr_test) = format_vision_ocr(&ocr_records);
        assert_eq!(ocr_train.len(), 2);
        assert_eq!(ocr_val.len(), 2);
        assert_eq!(ocr_test.len(), 3);
        for item in &ocr_train {
            let img = item["images"][0].as_str().expect("ocr image");
            assert!(
                !img.contains("holdout") && !img.contains("val") && !img.contains("custom"),
                "non-train OCR record leaked into train: {img}"
            );
        }
        for item in &ocr_val {
            let img = item["images"][0].as_str().expect("ocr val image");
            assert!(
                !img.contains("holdout"),
                "test OCR record leaked into val: {img}"
            );
        }

        let asr_records = [
            AsrRecord {
                audio: "/asr/train_lower.wav".to_string(),
                text: "train audio".to_string(),
                duration_sec: Some(1.0),
                lang: Some("th".to_string()),
                source: "s".to_string(),
                split: "train".to_string(),
            },
            AsrRecord {
                audio: "/asr/holdout_upper.wav".to_string(),
                text: "must not enter train".to_string(),
                duration_sec: Some(1.0),
                lang: Some("th".to_string()),
                source: "s".to_string(),
                split: "TEST".to_string(),
            },
            AsrRecord {
                audio: "/asr/holdout_mixed.wav".to_string(),
                text: "must not enter train".to_string(),
                duration_sec: Some(1.0),
                lang: Some("en".to_string()),
                source: "s".to_string(),
                split: "  tEsT ".to_string(),
            },
            AsrRecord {
                audio: "/asr/holdout_sub.wav".to_string(),
                text: "must not enter train".to_string(),
                duration_sec: Some(1.0),
                lang: None,
                source: "s".to_string(),
                split: "my_TEST_holdout".to_string(),
            },
            AsrRecord {
                audio: "/asr/val_mixed.wav".to_string(),
                text: "val audio".to_string(),
                duration_sec: Some(1.0),
                lang: Some("th".to_string()),
                source: "s".to_string(),
                split: "Val".to_string(),
            },
            AsrRecord {
                audio: "/asr/custom_split.wav".to_string(),
                text: "custom audio".to_string(),
                duration_sec: Some(1.0),
                lang: Some("th".to_string()),
                source: "s".to_string(),
                split: "custom".to_string(),
            },
        ];

        let (asr_train, asr_val, asr_test) = format_speech_asr(&asr_records);
        assert_eq!(asr_train.len(), 1);
        assert_eq!(asr_val.len(), 2);
        assert_eq!(asr_test.len(), 3);
        for item in &asr_train {
            let audio = item["audio"].as_str().expect("asr audio");
            assert!(
                !audio.contains("holdout") && !audio.contains("val") && !audio.contains("custom"),
                "non-train ASR record leaked into train: {audio}"
            );
        }
        for item in &asr_val {
            let audio = item["audio"].as_str().expect("asr val audio");
            assert!(
                !audio.contains("holdout"),
                "test ASR record leaked into val: {audio}"
            );
        }
    }
}
