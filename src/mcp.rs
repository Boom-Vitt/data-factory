//! Pure-Rust stdio newline-delimited JSON-RPC 2.0 MCP server for PanyaForge.
//!
//! Exposes both the canonical `panyaforge_*` tools and legacy `factory_*`
//! aliases (`factory_log`, `factory_search`, `factory_show`) for full backward
//! compatibility with existing Claude Code, Codex, and Gemini CLI integrations.

use crate::brain::tokens::AuthContext;
use crate::brand;
use crate::collect;
use crate::config::StorePaths;
use crate::deploy;
use crate::finetune;
use crate::hardware;
use crate::hf;
use crate::preprocess;
use crate::profile;
use crate::search;
use crate::types::{
    DeployConfig, DeployEngine, FinetuneBackend, FinetuneConfig, FinetuneMethod, FinetuneParadigm,
    HfModelSummary, LocalModelInfo, PreprocessConfig,
};
use anyhow::Result;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{self, BufRead, Write};

const DEFAULT_PROTOCOL_VERSION: &str = "2025-06-18";
const DEFAULT_SEARCH_LIMIT: usize = 20;
const MAX_MCP_LINE_BYTES: usize = 2 * 1024 * 1024;
const ERR_PARSE_ERROR: i64 = -32700;
const ERR_METHOD_NOT_FOUND: i64 = -32601;
const ERR_INVALID_PARAMS: i64 = -32602;
const ERR_INTERNAL_ERROR: i64 = -32603;

const MCP_INITIALIZE_INSTRUCTIONS: &str = concat!(
    "PanyaForge v5 Beyond-Paper Second Brain & Data Factory MCP server (62 tools, 31 resources, 19 prompts). ",
    "Call `panyaforge_brain_start` at session start to load standing rules, recent context, and relevant lessons for the current task. ",
    "Search shared memory with `panyaforge_rag_query` or `panyaforge_graph_query`, pack token-bounded evidence with `panyaforge_budget_pack`, ",
    "and persist durable decisions, preferences, or bug fixes via `panyaforge_brain_remember`. ",
    "Use `panyaforge_hippo_graph` for Neuro-Hippocampal Dual-Graph associative recall and `panyaforge_prospective_prefetch` for Prospective Next-Hop Prefetch. ",
    "For verification, code intelligence, sync, and continuous improvement, use `panyaforge_verify_answer`, `panyaforge_code_impact`, ",
    "`panyaforge_explain_why`, `panyaforge_sync_bundle`, `panyaforge_run_benchmark`, and `panyaforge_flywheel_run`. ",
    "Read `panyaforge://brain/gaps` for open knowledge gaps and `panyaforge://brain/workflows` for guided workflows and prompt entrypoints."
);

const HOST_LEVEL_CORE_TOOLS: &[&str] = &[
    "panyaforge_hf_download",
    "panyaforge_train_start",
    "panyaforge_deploy_start",
    "panyaforge_collect",
    "panyaforge_show",
    "factory_show",
    "panyaforge_status",
    "panyaforge_preprocess",
    "panyaforge_export",
    "panyaforge_local_models",
];

const MUTATING_CORE_TOOLS: &[&str] = &[
    "factory_log",
    "panyaforge_log",
    "panyaforge_collect",
    "panyaforge_hf_download",
    "panyaforge_train_start",
    "panyaforge_deploy_start",
    "panyaforge_show",
    "factory_show",
    "panyaforge_preprocess",
    "panyaforge_export",
];

enum RpcError {
    NotFound(String),
    InvalidOrRun(String),
    Forbidden(String),
}

fn map_scoped_error(message: String) -> RpcError {
    if message
        .trim_start()
        .as_bytes()
        .get(..9)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"forbidden"))
    {
        RpcError::Forbidden(message)
    } else {
        RpcError::InvalidOrRun(message)
    }
}

fn format_rpc_error(id: Value, code: i64, message: &str) -> Value {
    let (redacted_message, _) = crate::redact::redact_secrets(message);
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": redacted_message
        }
    })
}

fn check_guest_core_tool_access(
    tool_name: &str,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<(), RpcError> {
    let AuthContext::Guest { scopes, .. } = auth else {
        return Ok(());
    };

    // Fail closed if a guest token has an empty, blank, or invalid scope allowlist.
    crate::brain::tokens::narrow_scopes(None, Some(scopes.as_slice()))
        .map_err(|e| RpcError::Forbidden(e.to_string()))?;

    let is_host_level = HOST_LEVEL_CORE_TOOLS.contains(&tool_name)
        || (tool_name == "panyaforge_deploy_plan"
            && args
                .get("save_files")
                .and_then(Value::as_bool)
                .unwrap_or(false));
    if is_host_level {
        return Err(RpcError::Forbidden(format!(
            "forbidden: guest token cannot invoke host-level tool '{tool_name}'"
        )));
    }

    if !auth.can_write() && MUTATING_CORE_TOOLS.contains(&tool_name) {
        return Err(RpcError::Forbidden(format!(
            "forbidden: read-only guest token cannot invoke mutating tool '{tool_name}'"
        )));
    }

    Ok(())
}

fn log_tool_schema() -> Value {
    json!({
        "type": "object",
        "required": ["source", "prompt", "response"],
        "properties": {
            "source": {
                "type": "string",
                "description": "Agent or tool name, e.g. grok, cowork, chatgpt, claude-code"
            },
            "prompt": {
                "type": "string",
                "description": "User prompt text"
            },
            "response": {
                "type": "string",
                "description": "Final assistant response text"
            },
            "model": {
                "type": "string",
                "description": "Optional model identifier"
            }
        }
    })
}

fn search_tool_schema() -> Value {
    json!({
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {
                "type": "string",
                "description": "Phrase or keywords to search across past AI conversations"
            },
            "limit": {
                "type": "integer",
                "default": 20,
                "minimum": 1,
                "description": "Maximum number of matching hits to return"
            },
            "source": {
                "type": "string",
                "description": "Optional agent source filter (e.g. claude-code, codex, grok)"
            }
        }
    })
}

fn show_tool_schema() -> Value {
    json!({
        "type": "object",
        "properties": {}
    })
}

/// Returns the full MCP `tools` array with JSON schemas for `panyaforge_*`
/// Data Factory, Second Brain / Hybrid RAG / GraphRAG / Bridge, and legacy `factory_*` tools.
pub fn tools_list() -> Value {
    let mut base = json!([
        {
            "name": "panyaforge_log",
            "description": "Save a user prompt and your final response into PanyaForge with automatic secret redaction. Call once after answering if this agent is not already collected from disk.",
            "inputSchema": log_tool_schema()
        },
        {
            "name": "factory_log",
            "description": "Legacy alias for panyaforge_log. Save a user prompt and your final result into the data factory.",
            "inputSchema": log_tool_schema()
        },
        {
            "name": "panyaforge_search",
            "description": "Search every past AI conversation stored in PanyaForge for a phrase or keywords (supports Thai and English).",
            "inputSchema": search_tool_schema()
        },
        {
            "name": "factory_search",
            "description": "Legacy alias for panyaforge_search. Search every past AI conversation in the data factory for a phrase.",
            "inputSchema": search_tool_schema()
        },
        {
            "name": "panyaforge_show",
            "description": "Refresh and open the PanyaForge dashboard page in the user's browser showing totals per agent and latest sessions.",
            "inputSchema": show_tool_schema()
        },
        {
            "name": "factory_show",
            "description": "Legacy alias for panyaforge_show. Open the data factory page in the user's browser.",
            "inputSchema": show_tool_schema()
        },
        {
            "name": "panyaforge_status",
            "description": "Return PanyaForge store totals, dataset profile stats, detected hardware info, and ready model recommendations.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "panyaforge_preprocess",
            "description": "Run the pure-Rust preprocessing pipeline (dedup, Thai/Unicode normalization, secret/PII scrubbing, quality filtering, leakage-free train/val/test split) with optional config overrides and return the report JSON.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dedup_exact": { "type": "boolean" },
                    "dedup_near": { "type": "boolean" },
                    "near_threshold": { "type": "number" },
                    "min_chars": { "type": "integer", "minimum": 0 },
                    "max_chars": { "type": "integer", "minimum": 0 },
                    "min_quality_score": { "type": "number" },
                    "normalize_unicode": { "type": "boolean" },
                    "normalize_thai": { "type": "boolean" },
                    "strip_harness": { "type": "boolean" },
                    "redact_secrets": { "type": "boolean" },
                    "scrub_pii": { "type": "boolean" },
                    "drop_refusals": { "type": "boolean" },
                    "max_repetition_ratio": { "type": "number" },
                    "language_filter": {
                        "type": "string",
                        "description": "all, th, en, mixed, or code"
                    },
                    "chunk_max_tokens": { "type": "integer", "minimum": 0 },
                    "train_ratio": { "type": "number" },
                    "val_ratio": { "type": "number" },
                    "test_ratio": { "type": "number" },
                    "seed": { "type": "integer" }
                }
            }
        },
        {
            "name": "panyaforge_export",
            "description": "Export fine-tuning datasets and backend training configs/scripts for any of the 15 supported paradigms (SFT, DPO, ORPO, SimPO, KTO, GRPO, CPT, Tool Calling, Router, Embeddings, Vision OCR, Speech ASR).",
            "inputSchema": {
                "type": "object",
                "required": ["paradigm"],
                "properties": {
                    "paradigm": {
                        "type": "string",
                        "description": "Paradigm id: sft_chatml, sft_sharegpt, sft_alpaca, sft_completions, dpo, orpo, simpo, kto, grpo, cpt, tool_calling, router, embeddings, vision_ocr, speech_asr"
                    },
                    "backend": {
                        "type": "string",
                        "description": "Optional training backend: mlx, trl, unsloth, llama_factory, axolotl, torchtune, verl, deepspeed, ms_swift"
                    },
                    "method": {
                        "type": "string",
                        "description": "Optional fine-tuning method: qlora, lora, dora, full"
                    },
                    "base_model": {
                        "type": "string",
                        "description": "Optional base model HuggingFace repo id or local path"
                    }
                }
            }
        },
        {
            "name": "panyaforge_deploy_plan",
            "description": "Generate quantization, serving, Docker, and OpenAI-compatible deployment plans for vLLM, SGLang, TensorRT-LLM, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX GenAI, or OpenVINO.",
            "inputSchema": {
                "type": "object",
                "required": ["engine", "model_path"],
                "properties": {
                    "engine": {
                        "type": "string",
                        "enum": [
                            "vllm",
                            "sglang",
                            "tensorrt_llm",
                            "mlx",
                            "llama_cpp",
                            "ollama",
                            "exllama_v2",
                            "onnx_genai",
                            "openvino"
                        ],
                        "description": "Serving engine: vllm, sglang, tensorrt_llm, mlx, llama_cpp, ollama, exllama_v2, onnx_genai, openvino"
                    },
                    "model_path": {
                        "type": "string",
                        "description": "HuggingFace repo id or local model directory"
                    },
                    "gpu_profile": {
                        "type": "string",
                        "description": "Target GPU profile: auto, rtx_3060_12g, rtx_3090_24g, rtx_4070_12g, rtx_4090_24g, rtx_5090_32g, l40s_48g, h100_80g, apple_silicon, rocm, cpu"
                    },
                    "quantization": {
                        "type": "string",
                        "description": "Optional quantization preset: auto, none, fp8, awq, gptq, int4_awq, smoothquant, q4_k_m, q8_0, 4bit, exl2_4bpw, int4_ov"
                    },
                    "adapter_path": {
                        "type": "string",
                        "description": "Optional LoRA adapter path to hot-load or merge"
                    },
                    "served_model_name": {
                        "type": "string",
                        "description": "Optional OpenAI served model name"
                    },
                    "host": { "type": "string" },
                    "port": { "type": "integer", "minimum": 1, "maximum": 65535 },
                    "max_model_len": { "type": "integer", "minimum": 256 },
                    "tensor_parallel": { "type": "integer", "minimum": 1 },
                    "save_files": {
                        "type": "boolean",
                        "default": false,
                        "description": "If true, persist generated scripts and configs under deployments/"
                    }
                }
            }
        },
        {
            "name": "panyaforge_hf_catalog",
            "description": "List curated Thai & Global HuggingFace models with optional engine or query substring filters, enriched with local download status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "engine": {
                        "type": "string",
                        "enum": [
                            "vllm",
                            "sglang",
                            "tensorrt_llm",
                            "mlx",
                            "llama_cpp",
                            "ollama",
                            "exllama_v2",
                            "onnx_genai",
                            "openvino"
                        ],
                        "description": "Optional serving engine filter: vllm, sglang, tensorrt_llm, mlx, llama_cpp, ollama, exllama_v2, onnx_genai, openvino"
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional case-insensitive substring filter matching repo id, author, tags, descriptions, or recommended paradigms"
                    }
                }
            }
        },
        {
            "name": "panyaforge_local_models",
            "description": "List all locally downloaded models across PanyaForge storage, legacy MLX (~/.data-factory/mlx-models), and HuggingFace cache with detected formats and sizes.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }
    ]);
    if let Some(arr) = base.as_array_mut() {
        arr.extend(crate::mcp_brain::brain_tool_definitions());
    }
    base
}

fn require_string<'a>(args: &'a Map<String, Value>, key: &str) -> Result<&'a str, RpcError> {
    match args.get(key) {
        Some(Value::String(s)) => Ok(s.as_str()),
        None | Some(Value::Null) => Err(RpcError::InvalidOrRun(format!(
            "missing required argument: {key}"
        ))),
        Some(_) => Err(RpcError::InvalidOrRun(format!(
            "argument '{key}' must be a string"
        ))),
    }
}

fn require_non_empty_string<'a>(
    args: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a str, RpcError> {
    let val = require_string(args, key)?;
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Err(RpcError::InvalidOrRun(format!(
            "argument '{key}' must not be empty"
        )));
    }
    Ok(trimmed)
}

fn optional_string<'a>(
    args: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, RpcError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed))
            }
        }
        Some(_) => Err(RpcError::InvalidOrRun(format!(
            "argument '{key}' must be a string"
        ))),
    }
}

fn optional_usize(
    args: &Map<String, Value>,
    key: &str,
    default: usize,
) -> Result<usize, RpcError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => {
            let v = n.as_u64().ok_or_else(|| {
                RpcError::InvalidOrRun(format!("argument '{key}' must be a positive integer"))
            })?;
            Ok(usize::try_from(v).unwrap_or(usize::MAX).max(1))
        }
        Some(_) => Err(RpcError::InvalidOrRun(format!(
            "argument '{key}' must be an integer"
        ))),
    }
}

fn optional_bool(args: &Map<String, Value>, key: &str, default: bool) -> Result<bool, RpcError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(RpcError::InvalidOrRun(format!(
            "argument '{key}' must be a boolean"
        ))),
    }
}

fn tool_text_result(text: String) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": text
            }
        ]
    })
}

fn parse_deploy_engine(raw: &str) -> Result<DeployEngine, RpcError> {
    DeployEngine::parse_str(raw).ok_or_else(|| {
        let valid = DeployEngine::all()
            .iter()
            .map(DeployEngine::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        RpcError::InvalidOrRun(format!(
            "unknown deploy engine '{raw}'; valid engines: {valid}"
        ))
    })
}

fn catalog_model_matches_query(model: &HfModelSummary, needle_lower: &str) -> bool {
    model.id.to_lowercase().contains(needle_lower)
        || model.author.to_lowercase().contains(needle_lower)
        || model
            .pipeline_tag
            .as_deref()
            .is_some_and(|t| t.to_lowercase().contains(needle_lower))
        || model
            .tags
            .iter()
            .any(|t| t.to_lowercase().contains(needle_lower))
        || model.description_en.to_lowercase().contains(needle_lower)
        || model.description_th.to_lowercase().contains(needle_lower)
        || model
            .recommended_for
            .iter()
            .any(|r| r.to_lowercase().contains(needle_lower))
        || model.size_hint.to_lowercase().contains(needle_lower)
        || model
            .engines
            .iter()
            .any(|e| e.to_lowercase().contains(needle_lower))
}

fn handle_hf_catalog(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: Option<&AuthContext>,
) -> Result<Value, RpcError> {
    let engine_filter = match optional_string(args, "engine")? {
        Some(raw) => Some(parse_deploy_engine(raw)?.as_str()),
        None => None,
    };
    let query_raw = optional_string(args, "query")?;
    let query_lower = query_raw.map(str::to_lowercase);

    // Guests cannot inspect host-local model paths/sizes (matches admin-only panyaforge_local_models).
    let locals = if matches!(auth, Some(AuthContext::Guest { .. })) {
        Vec::new()
    } else {
        hf::local::list_local_models(paths)
    };
    // Preserve list_local_models priority (panyaforge > legacy_mlx > hf_cache).
    let mut local_by_repo: HashMap<String, &LocalModelInfo> = HashMap::with_capacity(locals.len());
    for local in &locals {
        local_by_repo
            .entry(local.repo_id.to_ascii_lowercase())
            .or_insert(local);
    }

    let curated = brand::curated_hf_models();
    let mut models = Vec::new();
    let mut downloaded_count = 0usize;

    for model in curated {
        if engine_filter.is_some_and(|target_engine| {
            !model
                .engines
                .iter()
                .any(|e| e.eq_ignore_ascii_case(target_engine))
        }) {
            continue;
        }
        if query_lower
            .as_deref()
            .is_some_and(|needle| !catalog_model_matches_query(&model, needle))
        {
            continue;
        }

        let local_match = local_by_repo.get(&model.id.to_ascii_lowercase()).copied();
        if local_match.is_some() {
            downloaded_count += 1;
        }

        let mut value = serde_json::to_value(&model)
            .map_err(|e| RpcError::InvalidOrRun(format!("serialize catalog entry failed: {e}")))?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert("downloaded".to_string(), Value::Bool(local_match.is_some()));
            obj.insert(
                "local_path".to_string(),
                local_match.map_or(Value::Null, |m| Value::String(m.path.clone())),
            );
            obj.insert(
                "local_source".to_string(),
                local_match.map_or(Value::Null, |m| Value::String(m.source.clone())),
            );
            obj.insert(
                "local_format".to_string(),
                local_match.map_or(Value::Null, |m| Value::String(m.format.clone())),
            );
            obj.insert(
                "local_size_bytes".to_string(),
                local_match.map_or(Value::Null, |m| Value::from(m.size_bytes)),
            );
        }
        models.push(value);
    }

    let payload = json!({
        "total": models.len(),
        "downloaded_count": downloaded_count,
        "filters": {
            "engine": engine_filter,
            "query": query_raw,
        },
        "models": models,
    });

    let text = serde_json::to_string_pretty(&payload)
        .map_err(|e| RpcError::InvalidOrRun(format!("serialize hf catalog failed: {e}")))?;
    Ok(tool_text_result(text))
}

fn handle_local_models(paths: &StorePaths) -> Result<Value, RpcError> {
    let models = hf::local::list_local_models(paths);
    let total_size_bytes: u64 = models
        .iter()
        .map(|m| m.size_bytes)
        .fold(0u64, u64::saturating_add);

    let mut sources: BTreeMap<String, usize> = BTreeMap::new();
    let mut formats: BTreeMap<String, usize> = BTreeMap::new();
    for model in &models {
        *sources.entry(model.source.clone()).or_insert(0) += 1;
        *formats.entry(model.format.clone()).or_insert(0) += 1;
    }

    let payload = json!({
        "total_models": models.len(),
        "total_size_bytes": total_size_bytes,
        "models_dir": paths.models.display().to_string(),
        "legacy_mlx_models_dir": paths.legacy_mlx_models.as_ref().map(|p| p.display().to_string()),
        "sources": sources,
        "formats": formats,
        "models": models,
    });

    let text = serde_json::to_string_pretty(&payload)
        .map_err(|e| RpcError::InvalidOrRun(format!("serialize local models failed: {e}")))?;
    Ok(tool_text_result(text))
}

fn refresh_dashboard<F>(
    explicit_show: bool,
    opened_once: &mut bool,
    on_show: &mut F,
) -> Result<(bool, String), RpcError>
where
    F: FnMut(bool) -> Result<String>,
{
    let want_open = explicit_show || !*opened_once;
    let open_browser = want_open && !StorePaths::should_suppress_browser_open();
    let msg = on_show(open_browser)
        .map_err(|e| RpcError::InvalidOrRun(format!("dashboard refresh failed: {e}")))?;
    *opened_once = true;
    Ok((open_browser, msg))
}

fn handle_tool_call<F>(
    paths: &StorePaths,
    params: &Map<String, Value>,
    opened_once: &mut bool,
    on_show: &mut F,
    auth: &AuthContext,
) -> Result<Value, RpcError>
where
    F: FnMut(bool) -> Result<String>,
{
    let tool_name = match params.get("name") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.as_str(),
        Some(Value::String(_)) | None | Some(Value::Null) => {
            return Err(RpcError::InvalidOrRun(
                "missing required parameter: name".to_string(),
            ));
        }
        Some(_) => {
            return Err(RpcError::InvalidOrRun(
                "parameter 'name' must be a string".to_string(),
            ));
        }
    };

    let empty_args = Map::new();
    let args = match params.get("arguments") {
        None => &empty_args,
        Some(Value::Object(map)) => map,
        Some(_) => {
            return Err(RpcError::InvalidOrRun(
                "arguments must be a JSON object".to_string(),
            ));
        }
    };

    check_guest_core_tool_access(tool_name, args, auth)?;

    match tool_name {
        "panyaforge_log" | "factory_log" => {
            let source = require_non_empty_string(args, "source")?;
            let prompt = require_string(args, "prompt")?;
            let response = require_string(args, "response")?;
            let model = optional_string(args, "model")?;

            if matches!(auth, AuthContext::Guest { .. }) && !auth.can_access_scope(source) {
                return Err(RpcError::Forbidden(format!(
                    "forbidden scope: source '{source}' is outside token allowlist"
                )));
            }

            let saved = collect::append_log(paths, source, prompt, response, model)
                .map_err(|e| RpcError::InvalidOrRun(format!("log failed: {e}")))?;
            if matches!(auth, AuthContext::Guest { .. }) {
                Ok(tool_text_result(format!(
                    "logged 2 messages for source {source}"
                )))
            } else {
                let (_, show_msg) = refresh_dashboard(false, opened_once, on_show)?;
                Ok(tool_text_result(format!(
                    "logged 2 messages to {}\n{}",
                    saved.display(),
                    show_msg
                )))
            }
        }

        "panyaforge_search" | "factory_search" => {
            let query = require_string(args, "query")?;
            let limit = optional_usize(args, "limit", DEFAULT_SEARCH_LIMIT)?;
            let source_filter = optional_string(args, "source")?;

            if let Some(allowed_scopes) = auth.allowed_scopes() {
                let mut scoped =
                    search::unified_search_scoped(paths, query, limit, Some(allowed_scopes))
                        .map_err(|e| {
                            let msg = e.to_string();
                            if msg
                                .trim_start()
                                .as_bytes()
                                .get(..9)
                                .is_some_and(|p| p.eq_ignore_ascii_case(b"forbidden"))
                            {
                                RpcError::Forbidden(msg)
                            } else {
                                RpcError::InvalidOrRun(format!("search failed: {msg}"))
                            }
                        })?;
                if let Some(filter) = source_filter.map(str::trim).filter(|s| !s.is_empty()) {
                    if let Some(sessions) =
                        scoped.get_mut("sessions").and_then(Value::as_array_mut)
                    {
                        sessions.retain(|hit| {
                            hit.get("source")
                                .and_then(Value::as_str)
                                .is_some_and(|src| src.eq_ignore_ascii_case(filter))
                        });
                    }
                    let total_hits = scoped
                        .get("sessions")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len)
                        + scoped
                            .get("memories")
                            .and_then(Value::as_array)
                            .map_or(0, Vec::len)
                        + scoped
                            .get("rag_hits")
                            .and_then(Value::as_array)
                            .map_or(0, Vec::len)
                        + scoped
                            .get("graph_entities")
                            .and_then(Value::as_array)
                            .map_or(0, Vec::len);
                    if let Some(obj) = scoped.as_object_mut() {
                        obj.insert("total_hits".to_string(), json!(total_hits));
                    }
                }
                let text = serde_json::to_string_pretty(&scoped)
                    .map_err(|e| RpcError::InvalidOrRun(format!("serialize search failed: {e}")))?;
                return Ok(json!({
                    "content": [
                        {
                            "type": "text",
                            "text": text
                        }
                    ],
                    "structuredContent": scoped
                }));
            }

            let hits = search::search_store(paths, query, source_filter, limit)
                .map_err(|e| RpcError::InvalidOrRun(format!("search failed: {e}")))?;
            let body = if hits.is_empty() {
                "no matches".to_string()
            } else {
                hits.iter()
                    .map(search::format_hit_line)
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            let (_, show_msg) = refresh_dashboard(false, opened_once, on_show)?;
            Ok(tool_text_result(format!("{body}\n{show_msg}")))
        }

        "panyaforge_show" | "factory_show" => {
            let (opened, show_msg) = refresh_dashboard(true, opened_once, on_show)?;
            let header = if opened {
                "opened in the browser"
            } else {
                "dashboard refreshed"
            };
            Ok(tool_text_result(format!("{header}\n{show_msg}")))
        }

        "panyaforge_status" => {
            let profile_stats = profile::compute_profile(paths)
                .map_err(|e| RpcError::InvalidOrRun(format!("profile failed: {e}")))?;
            let hw = hardware::detect_hardware(paths);
            let recs = profile::build_recommendations(&profile_stats);
            let ready_recommendations: Vec<_> = recs
                .iter()
                .filter(|r| r.status == "ready")
                .cloned()
                .collect();
            let prep_recommendations: Vec<_> = recs
                .iter()
                .filter(|r| r.status == "prep")
                .cloned()
                .collect();

            let mut sources: BTreeMap<String, usize> = BTreeMap::new();
            for path in collect::list_session_files(paths) {
                let src = path
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                *sources.entry(src).or_insert(0) += 1;
            }

            let payload = json!({
                "app": {
                    "name": brand::APP_NAME,
                    "slug": brand::APP_SLUG,
                    "version": brand::VERSION,
                },
                "store": {
                    "root": paths.root.display().to_string(),
                    "using_legacy_store": paths.using_legacy_store,
                    "total_sessions": profile_stats.total_sessions,
                    "total_messages": profile_stats.total_messages,
                    "total_pairs": profile_stats.total_pairs,
                    "ocr_pairs": profile_stats.ocr_pairs,
                    "asr_pairs": profile_stats.asr_pairs,
                    "sources": sources,
                },
                "profile": profile_stats,
                "hardware": hw,
                "ready_recommendations": ready_recommendations,
                "prep_recommendations": prep_recommendations,
                "total_recommendations": recs.len(),
            });

            let text = serde_json::to_string_pretty(&payload)
                .map_err(|e| RpcError::InvalidOrRun(format!("serialize status failed: {e}")))?;
            Ok(tool_text_result(text))
        }

        "panyaforge_preprocess" => {
            let cfg: PreprocessConfig = serde_json::from_value(Value::Object(args.clone()))
                .map_err(|e| RpcError::InvalidOrRun(format!("invalid preprocess config: {e}")))?;
            let report = preprocess::run_preprocess(paths, &cfg)
                .map_err(|e| RpcError::InvalidOrRun(format!("preprocess failed: {e}")))?;
            let text = serde_json::to_string_pretty(&report)
                .map_err(|e| RpcError::InvalidOrRun(format!("serialize report failed: {e}")))?;
            Ok(tool_text_result(text))
        }

        "panyaforge_export" => {
            let paradigm_raw = require_non_empty_string(args, "paradigm")?;
            let paradigm = FinetuneParadigm::parse_str(paradigm_raw).ok_or_else(|| {
                RpcError::InvalidOrRun(format!("unknown paradigm: {paradigm_raw}"))
            })?;

            let mut cfg = FinetuneConfig {
                paradigm,
                ..FinetuneConfig::default()
            };

            if let Some(backend_raw) = optional_string(args, "backend")? {
                cfg.backend = FinetuneBackend::parse_str(backend_raw).ok_or_else(|| {
                    RpcError::InvalidOrRun(format!("unknown backend: {backend_raw}"))
                })?;
            }
            if let Some(method_raw) = optional_string(args, "method")? {
                cfg.method = FinetuneMethod::parse_str(method_raw).ok_or_else(|| {
                    RpcError::InvalidOrRun(format!("unknown method: {method_raw}"))
                })?;
            }
            if let Some(base_model) = optional_string(args, "base_model")? {
                cfg.base_model = base_model.to_string();
            }

            let res = finetune::export_dataset(paths, &cfg)
                .map_err(|e| RpcError::InvalidOrRun(format!("export failed: {e}")))?;
            let text = serde_json::to_string_pretty(&res)
                .map_err(|e| RpcError::InvalidOrRun(format!("serialize export failed: {e}")))?;
            Ok(tool_text_result(text))
        }

        "panyaforge_deploy_plan" => {
            let engine_raw = require_non_empty_string(args, "engine")?;
            let engine = parse_deploy_engine(engine_raw)?;
            let model_path = require_non_empty_string(args, "model_path")?;

            let mut cfg = DeployConfig {
                engine,
                model_path: model_path.to_string(),
                ..DeployConfig::default()
            };

            if let Some(gpu_profile) = optional_string(args, "gpu_profile")? {
                cfg.gpu_profile = gpu_profile.to_string();
            }
            if let Some(quantization) = optional_string(args, "quantization")? {
                cfg.quantization = quantization.to_string();
            }
            if let Some(adapter_path) = optional_string(args, "adapter_path")? {
                cfg.adapter_path = Some(adapter_path.to_string());
            }
            if let Some(served_model_name) = optional_string(args, "served_model_name")? {
                cfg.served_model_name = served_model_name.to_string();
            }
            if let Some(host) = optional_string(args, "host")? {
                cfg.host = host.to_string();
            }
            if args.get("port").is_some_and(|v| !v.is_null()) {
                let port = optional_usize(args, "port", cfg.port as usize)?;
                cfg.port = u16::try_from(port).map_err(|_| {
                    RpcError::InvalidOrRun(
                        "argument 'port' must be between 1 and 65535".to_string(),
                    )
                })?;
            }
            if args.get("max_model_len").is_some_and(|v| !v.is_null()) {
                let len = optional_usize(args, "max_model_len", cfg.max_model_len as usize)?;
                cfg.max_model_len = u32::try_from(len).map_err(|_| {
                    RpcError::InvalidOrRun("argument 'max_model_len' is out of range".to_string())
                })?;
            }
            if args.get("tensor_parallel").is_some_and(|v| !v.is_null()) {
                let tp = optional_usize(args, "tensor_parallel", cfg.tensor_parallel as usize)?;
                cfg.tensor_parallel = u32::try_from(tp).map_err(|_| {
                    RpcError::InvalidOrRun(
                        "argument 'tensor_parallel' is out of range".to_string(),
                    )
                })?;
            }
            let save_files = optional_bool(args, "save_files", false)?;

            let hw = hardware::detect_hardware(paths);
            let plan = deploy::plan_deployment(paths, &cfg, &hw, save_files)
                .map_err(|e| RpcError::InvalidOrRun(format!("deploy plan failed: {e}")))?;
            let text = serde_json::to_string_pretty(&plan)
                .map_err(|e| RpcError::InvalidOrRun(format!("serialize deploy plan failed: {e}")))?;
            Ok(tool_text_result(text))
        }

        "panyaforge_hf_catalog" => handle_hf_catalog(paths, args, Some(auth)),

        "panyaforge_local_models" => handle_local_models(paths),

        other => {
            if let Some(res) =
                crate::mcp_brain::try_handle_brain_tool_scoped(paths, other, args, auth)
            {
                res.map_err(map_scoped_error)
            } else {
                Err(RpcError::NotFound(format!("unknown tool {other}")))
            }
        }
    }
}

/// Handle a single JSON-RPC 2.0 MCP request with unrestricted local-open access.
///
/// Delegates to [`handle_request_with_auth`] using [`AuthContext::LocalOpen`].
pub fn handle_request<F>(
    paths: &StorePaths,
    req: &Value,
    opened_once: &mut bool,
    on_show: &mut F,
) -> Option<Value>
where
    F: FnMut(bool) -> Result<String>,
{
    handle_request_with_auth(
        paths,
        req,
        opened_once,
        on_show,
        &crate::brain::tokens::AuthContext::LocalOpen,
    )
}

/// Handle a single JSON-RPC 2.0 MCP request under an explicit [`AuthContext`].
///
/// Notifications (objects missing `"id"`, or non-object JSON values) return `None`.
/// Standard requests return a complete JSON-RPC 2.0 response object containing either
/// `"result"` or `"error"` (`-32601` for unknown methods/tools, `-32602` for invalid
/// parameters or runtime errors, `-32603` for forbidden guest/scope operations).
pub fn handle_request_with_auth<F>(
    paths: &StorePaths,
    req: &Value,
    opened_once: &mut bool,
    on_show: &mut F,
    auth: &crate::brain::tokens::AuthContext,
) -> Option<Value>
where
    F: FnMut(bool) -> Result<String>,
{
    let obj = req.as_object()?;
    let id = obj.get("id")?.clone();

    let method = obj.get("method").and_then(Value::as_str).unwrap_or("");
    let empty_params = Map::new();
    let params = match obj.get("params") {
        None => Ok(&empty_params),
        Some(Value::Object(map)) => Ok(map),
        Some(_) => Err(RpcError::InvalidOrRun(
            "params must be a JSON object".to_string(),
        )),
    };

    let outcome = match (method, params) {
        ("initialize", Ok(params)) => {
            let protocol_version = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            Ok(json!({
                "protocolVersion": protocol_version,
                "capabilities": {
                    "tools": {},
                    "resources": {
                        "subscribe": false,
                        "listChanged": false
                    },
                    "prompts": {
                        "listChanged": false
                    }
                },
                "serverInfo": {
                    "name": brand::APP_SLUG,
                    "version": brand::VERSION
                },
                "instructions": MCP_INITIALIZE_INSTRUCTIONS
            }))
        }
        ("ping", Ok(_)) => Ok(json!({})),
        ("tools/list", Ok(_)) => Ok(json!({ "tools": tools_list() })),
        ("tools/call", Ok(params)) => handle_tool_call(paths, params, opened_once, on_show, auth),
        ("resources/list", Ok(_)) => Ok(crate::mcp_resources::resources_list()),
        ("resources/templates/list", Ok(_)) => Ok(crate::mcp_resources::resource_templates_list()),
        ("resources/read", Ok(params)) => require_non_empty_string(params, "uri")
            .and_then(|uri| {
                crate::mcp_resources::read_resource_scoped(paths, uri, auth)
                    .map_err(map_scoped_error)
            }),
        ("prompts/list", Ok(_)) => Ok(crate::mcp_prompts::prompts_list()),
        ("prompts/get", Ok(params)) => require_non_empty_string(params, "name").and_then(|name| {
            let empty_args = Map::new();
            let prompt_args = match params.get("arguments") {
                None | Some(Value::Null) => &empty_args,
                Some(Value::Object(map)) => map,
                Some(_) => {
                    return Err(RpcError::InvalidOrRun(
                        "arguments must be a JSON object".to_string(),
                    ));
                }
            };
            if let Some(allowed) = auth.allowed_scopes() {
                let requested_ns = prompt_args.get("namespace").and_then(Value::as_str);
                crate::brain::tokens::narrow_scopes(requested_ns, Some(allowed))
                    .map_err(|err| map_scoped_error(err.to_string()))?;
            }
            crate::mcp_prompts::get_prompt_scoped(paths, name, prompt_args, auth.allowed_scopes())
                .map_err(map_scoped_error)
        }),
        (
            "initialize"
            | "ping"
            | "tools/list"
            | "tools/call"
            | "resources/list"
            | "resources/templates/list"
            | "resources/read"
            | "prompts/list"
            | "prompts/get",
            Err(err),
        ) => Err(err),
        (other, _) => Err(RpcError::NotFound(format!("unknown method {other}"))),
    };

    Some(match outcome {
        Ok(result) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result
        }),
        Err(RpcError::NotFound(message)) => format_rpc_error(id, ERR_METHOD_NOT_FOUND, &message),
        Err(RpcError::InvalidOrRun(message)) => format_rpc_error(id, ERR_INVALID_PARAMS, &message),
        Err(RpcError::Forbidden(message)) => format_rpc_error(id, ERR_INTERNAL_ERROR, &message),
    })
}

fn run_mcp_io<R, W, F>(
    paths: &StorePaths,
    mut reader: R,
    mut writer: W,
    mut on_show: F,
) -> Result<()>
where
    R: BufRead,
    W: Write,
    F: FnMut(bool) -> Result<String>,
{
    let mut opened_once = false;
    let mut raw_line = Vec::new();

    loop {
        match collect::read_bounded_line(&mut reader, &mut raw_line, MAX_MCP_LINE_BYTES)? {
            collect::BoundedLineRead::Eof => break,
            collect::BoundedLineRead::TooLong => {
                let reply = format_rpc_error(
                    Value::Null,
                    ERR_PARSE_ERROR,
                    &format!(
                        "Parse error: JSON-RPC line exceeds maximum size of {MAX_MCP_LINE_BYTES} bytes"
                    ),
                );
                let encoded = serde_json::to_string(&reply)?;
                writeln!(writer, "{encoded}")?;
                writer.flush()?;
                continue;
            }
            collect::BoundedLineRead::Line => {}
        }

        let line = String::from_utf8_lossy(&raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => continue,
        };

        if let Some(reply) = handle_request(paths, &req, &mut opened_once, &mut on_show) {
            let encoded = serde_json::to_string(&reply)?;
            writeln!(writer, "{encoded}")?;
            writer.flush()?;
        }
    }

    Ok(())
}

/// Run the newline-delimited JSON-RPC 2.0 MCP server on `stdin` / `stdout`.
///
/// Invalid JSON lines and notifications are skipped safely; oversized lines exceeding
/// `MAX_MCP_LINE_BYTES` are drained in bounded memory and receive a `-32700` parse error;
/// every JSON-RPC reply is written as compact single-line JSON to `stdout` and flushed immediately.
pub fn run_mcp_stdio<F>(paths: &StorePaths, on_show: F) -> Result<()>
where
    F: FnMut(bool) -> Result<String>,
{
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_mcp_io(paths, stdin.lock(), stdout.lock(), on_show)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::fs;
    use std::io::Cursor;
    use tempfile::tempdir;

    fn dummy_show(paths: &StorePaths, log_calls: &mut Vec<bool>, open_browser: bool) -> Result<String> {
        log_calls.push(open_browser);
        Ok(format!("panyaforge page: {}", paths.index_html.display()))
    }

    #[test]
    fn test_initialize_ping_and_notification_ignored() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-06-18" }
        });
        let init_res = handle_request(&paths, &init_req, &mut opened_once, &mut on_show)
            .expect("initialize must reply");
        assert_eq!(init_res["jsonrpc"], "2.0");
        assert_eq!(init_res["id"], 1);
        assert_eq!(init_res["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(init_res["result"]["serverInfo"]["name"], "panyaforge");
        assert_eq!(init_res["result"]["serverInfo"]["version"], brand::VERSION);

        let ping_req = json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" });
        let ping_res = handle_request(&paths, &ping_req, &mut opened_once, &mut on_show)
            .expect("ping must reply");
        assert_eq!(ping_res["result"], json!({}));

        let notif = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        assert!(handle_request(&paths, &notif, &mut opened_once, &mut on_show).is_none());
        assert!(show_calls.is_empty());
    }

    #[test]
    fn test_tools_list_includes_new_and_legacy_tools() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        let direct = tools_list();
        assert!(direct.is_array());

        let req = json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" });
        let res = handle_request(&paths, &req, &mut opened_once, &mut on_show)
            .expect("tools/list must reply");
        let tools = res["result"]["tools"].as_array().expect("tools array");
        let names: HashSet<&str> = tools
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();

        for expected in [
            "panyaforge_log",
            "factory_log",
            "panyaforge_search",
            "factory_search",
            "panyaforge_show",
            "factory_show",
            "panyaforge_status",
            "panyaforge_preprocess",
            "panyaforge_export",
            "panyaforge_deploy_plan",
            "panyaforge_hf_catalog",
            "panyaforge_local_models",
        ] {
            assert!(names.contains(expected), "missing tool: {expected}");
        }

        for tool in tools {
            assert!(tool["description"].as_str().is_some_and(|s| !s.is_empty()));
            assert_eq!(tool["inputSchema"]["type"], "object");
        }
    }

    #[test]
    fn test_factory_log_hostile_source_redaction_search_and_show() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        let fake_key = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let log_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "factory_log",
                "arguments": {
                    "source": "../../Grok",
                    "prompt": "needle question <script>alert(1)</script> explaining Rust ownership",
                    "response": format!("Here is a clear technical answer with token {fake_key} and enough detail for preprocessing."),
                    "model": "grok-3"
                }
            }
        });

        let log_res = handle_request(&paths, &log_req, &mut opened_once, &mut on_show)
            .expect("factory_log must reply");
        let log_text = log_res["result"]["content"][0]["text"]
            .as_str()
            .expect("log text");
        assert!(log_text.contains("logged 2 messages"));
        assert!(log_text.contains("index.html"));
        assert!(opened_once);

        // Verify hostile source stayed inside store/sessions/grok and redacted secret
        let grok_dir = paths.sessions.join("grok");
        assert!(grok_dir.is_dir());
        let logged_files: Vec<_> = fs::read_dir(&grok_dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("mcp-") && n.ends_with(".jsonl"))
            })
            .collect();
        assert_eq!(logged_files.len(), 1);
        let raw_logged = fs::read_to_string(&logged_files[0]).unwrap();
        assert!(!raw_logged.contains(fake_key), "secret must be redacted");
        assert!(raw_logged.contains("[REDACTED]"));
        assert!(!dir.path().join("Grok").exists());

        // Search finds logged entry case-insensitively and does NOT re-pop browser
        let search_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "factory_search",
                "arguments": {
                    "query": "NEEDLE",
                    "limit": 10
                }
            }
        });
        let search_res = handle_request(&paths, &search_req, &mut opened_once, &mut on_show)
            .expect("factory_search must reply");
        let search_text = search_res["result"]["content"][0]["text"]
            .as_str()
            .expect("search text");
        assert!(search_text.contains("needle question"));
        assert!(search_text.contains("index.html"));

        // Explicit factory_show requests browser open (unless suppressed by env)
        let show_req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "factory_show"
            }
        });
        let show_res = handle_request(&paths, &show_req, &mut opened_once, &mut on_show)
            .expect("factory_show must reply");
        let show_text = show_res["result"]["content"][0]["text"]
            .as_str()
            .expect("show text");
        assert!(show_text.contains("index.html"));

        let suppressed = StorePaths::should_suppress_browser_open();
        assert_eq!(show_calls, vec![!suppressed, false, !suppressed]);
    }

    #[test]
    fn test_panyaforge_status_preprocess_export_and_deploy_plan() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        // Seed two quality turns via panyaforge_log
        let log1 = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_log",
                "arguments": {
                    "source": "claude-code",
                    "prompt": "Explain how QLoRA reduces GPU memory usage when fine-tuning a 7B model.",
                    "response": "QLoRA quantizes the frozen base model weights to 4-bit NormalFloat (NF4) and trains lightweight 16-bit LoRA adapters, cutting VRAM requirements dramatically while preserving quality."
                }
            }
        });
        let _ = handle_request(&paths, &log1, &mut opened_once, &mut on_show).unwrap();

        // 1. panyaforge_status
        let status_req = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": { "name": "panyaforge_status" }
        });
        let status_res = handle_request(&paths, &status_req, &mut opened_once, &mut on_show).unwrap();
        let status_json: Value =
            serde_json::from_str(status_res["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(status_json["app"]["slug"], "panyaforge");
        assert_eq!(status_json["store"]["total_sessions"], 1);
        assert_eq!(status_json["store"]["total_messages"], 2);
        assert!(status_json["hardware"]["cpu_cores"].as_u64().unwrap() >= 1);
        assert!(status_json["ready_recommendations"].is_array());

        // 2. panyaforge_preprocess with override
        let prep_req = json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_preprocess",
                "arguments": {
                    "min_chars": 10,
                    "language_filter": "all"
                }
            }
        });
        let prep_res = handle_request(&paths, &prep_req, &mut opened_once, &mut on_show).unwrap();
        let prep_json: Value =
            serde_json::from_str(prep_res["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(prep_json["input_records"], 1);
        assert_eq!(prep_json["output_records"], 1);

        // 3. panyaforge_export
        let export_req = json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_export",
                "arguments": {
                    "paradigm": "sft_chatml",
                    "backend": "trl",
                    "method": "qlora",
                    "base_model": "Qwen/Qwen2.5-7B-Instruct"
                }
            }
        });
        let export_res = handle_request(&paths, &export_req, &mut opened_once, &mut on_show).unwrap();
        let export_json: Value =
            serde_json::from_str(export_res["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(export_json["paradigm"], "sft_chatml");
        assert_eq!(export_json["backend"], "trl");
        assert_eq!(export_json["method"], "qlora");
        assert_eq!(export_json["train_count"], 1);
        assert!(std::path::Path::new(export_json["train_path"].as_str().unwrap()).is_file());

        // 4. panyaforge_deploy_plan (vLLM RTX 4090)
        let deploy_req = json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_deploy_plan",
                "arguments": {
                    "engine": "vllm",
                    "model_path": "Qwen/Qwen2.5-7B-Instruct",
                    "gpu_profile": "rtx_4090_24g",
                    "quantization": "fp8",
                    "adapter_path": "/tmp/adapters/qwen-lora"
                }
            }
        });
        let deploy_res = handle_request(&paths, &deploy_req, &mut opened_once, &mut on_show).unwrap();
        let deploy_json: Value =
            serde_json::from_str(deploy_res["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(deploy_json["engine"], "vllm");
        assert!(deploy_json["serve_command"]
            .as_str()
            .unwrap()
            .contains("vllm serve"));
        assert!(deploy_json["serve_command"]
            .as_str()
            .unwrap()
            .contains("Qwen/Qwen2.5-7B-Instruct"));
        assert!(deploy_json["target_hardware"]
            .as_str()
            .unwrap()
            .contains("4090"));
        assert!(deploy_json["docker_command"].is_string());
    }

    #[test]
    fn test_error_codes_and_stdio_loop_skips_garbage() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let lines = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "nope"}).to_string(),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "unknown_tool"}}).to_string(),
            json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "factory_log", "arguments": {}}}).to_string(),
            json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "panyaforge_export", "arguments": {"paradigm": "bogus"}}}).to_string(),
            json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "panyaforge_deploy_plan", "arguments": {"engine": "vllm"}}}).to_string(),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
            "garbage not json".to_string(),
            json!({"jsonrpc": "2.0", "id": 6, "method": "ping"}).to_string(),
        ];
        let input = format!("{}\n", lines.join("\n"));
        let mut output = Vec::new();

        run_mcp_io(&paths, Cursor::new(input.as_bytes()), &mut output, |_| {
            Ok("panyaforge page: index.html".to_string())
        })
        .unwrap();

        let out_str = String::from_utf8(output).unwrap();
        let replies: Vec<Value> = out_str
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        assert_eq!(replies.len(), 6, "notifications and garbage must be skipped");
        assert_eq!(replies[0]["id"], 1);
        assert_eq!(replies[0]["error"]["code"], -32601);
        assert_eq!(replies[1]["id"], 2);
        assert_eq!(replies[1]["error"]["code"], -32601);
        assert_eq!(replies[2]["id"], 3);
        assert_eq!(replies[2]["error"]["code"], -32602);
        assert_eq!(replies[3]["id"], 4);
        assert_eq!(replies[3]["error"]["code"], -32602);
        assert_eq!(replies[4]["id"], 5);
        assert_eq!(replies[4]["error"]["code"], -32602);
        assert_eq!(replies[5]["id"], 6);
        assert_eq!(replies[5]["result"], json!({}));
    }

    #[test]
    fn test_panyaforge_hf_catalog_filters_and_local_detection() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        // Seed a locally downloaded curated Typhoon model in the temp store.
        let local_typhoon = paths.models.join("scb10x--typhoon2.1-gemma3-4b");
        fs::create_dir_all(&local_typhoon).unwrap();
        fs::write(
            local_typhoon.join("panyaforge_meta.json"),
            r#"{"repo_id":"scb10x/typhoon2.1-gemma3-4b"}"#,
        )
        .unwrap();
        fs::write(local_typhoon.join("model.safetensors"), [0u8; 64]).unwrap();

        // 1. Unfiltered catalog lists curated entries and marks local model downloaded.
        let all_req = json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": { "name": "panyaforge_hf_catalog", "arguments": {} }
        });
        let all_res = handle_request(&paths, &all_req, &mut opened_once, &mut on_show)
            .expect("hf catalog must reply");
        let all_json: Value =
            serde_json::from_str(all_res["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        let all_models = all_json["models"].as_array().unwrap();
        assert_eq!(all_models.len(), brand::curated_hf_models().len());
        assert_eq!(all_json["total"].as_u64().unwrap() as usize, all_models.len());
        assert!(all_json["downloaded_count"].as_u64().unwrap() >= 1);

        let typhoon_4b = all_models
            .iter()
            .find(|m| m["id"] == "scb10x/typhoon2.1-gemma3-4b")
            .expect("curated catalog must include scb10x/typhoon2.1-gemma3-4b");
        assert_eq!(typhoon_4b["downloaded"], Value::Bool(true));
        assert_eq!(typhoon_4b["local_source"], "panyaforge");
        assert_eq!(typhoon_4b["local_format"], "Safetensors");
        assert!(typhoon_4b["local_size_bytes"].as_u64().unwrap() >= 64);
        assert_eq!(
            typhoon_4b["local_path"],
            local_typhoon.to_string_lossy().into_owned()
        );

        // 2. Filter by engine: "vllm".
        let vllm_req = json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_hf_catalog",
                "arguments": { "engine": "vllm" }
            }
        });
        let vllm_res = handle_request(&paths, &vllm_req, &mut opened_once, &mut on_show)
            .expect("vllm catalog filter must reply");
        let vllm_json: Value =
            serde_json::from_str(vllm_res["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        let vllm_models = vllm_json["models"].as_array().unwrap();
        assert!(!vllm_models.is_empty());
        assert_eq!(vllm_json["filters"]["engine"], "vllm");
        for model in vllm_models {
            let engines = model["engines"].as_array().unwrap();
            assert!(
                engines.iter().any(|e| e.as_str() == Some("vllm")),
                "model {} does not support vllm",
                model["id"]
            );
        }
        assert!(
            !vllm_models
                .iter()
                .any(|m| m["id"] == "mlx-community/Qwen2.5-7B-Instruct-4bit"),
            "mlx-only model must be filtered out for engine=vllm"
        );

        // 3. Filter by query: "typhoon" (case-insensitive substring).
        let typhoon_req = json!({
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_hf_catalog",
                "arguments": { "query": "typhoon" }
            }
        });
        let typhoon_res = handle_request(&paths, &typhoon_req, &mut opened_once, &mut on_show)
            .expect("typhoon catalog query must reply");
        let typhoon_json: Value =
            serde_json::from_str(typhoon_res["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        let typhoon_models = typhoon_json["models"].as_array().unwrap();
        assert!(!typhoon_models.is_empty());
        assert_eq!(typhoon_json["filters"]["query"], "typhoon");
        for model in typhoon_models {
            assert!(
                model["id"]
                    .as_str()
                    .unwrap()
                    .to_ascii_lowercase()
                    .contains("typhoon"),
                "unexpected non-typhoon model: {}",
                model["id"]
            );
        }
        assert!(typhoon_models.iter().any(|m| {
            m["id"] == "scb10x/typhoon2.1-gemma3-4b" && m["downloaded"] == Value::Bool(true)
        }));

        // 4. Combined filter: engine: "vllm" + query: "typhoon".
        let combined_req = json!({
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_hf_catalog",
                "arguments": { "engine": "vllm", "query": "typhoon" }
            }
        });
        let combined_res = handle_request(&paths, &combined_req, &mut opened_once, &mut on_show)
            .expect("combined filter must reply");
        let combined_json: Value =
            serde_json::from_str(combined_res["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        let combined_models = combined_json["models"].as_array().unwrap();
        assert!(!combined_models.is_empty());
        assert!(
            !combined_models
                .iter()
                .any(|m| m["id"] == "scb10x/typhoon-asr-realtime"),
            "typhoon-asr-realtime does not support vllm"
        );

        // 5. Invalid engine filter returns -32602.
        let bad_req = json!({
            "jsonrpc": "2.0",
            "id": 24,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_hf_catalog",
                "arguments": { "engine": "not_an_engine" }
            }
        });
        let bad_res = handle_request(&paths, &bad_req, &mut opened_once, &mut on_show)
            .expect("invalid engine filter must reply with error");
        assert_eq!(bad_res["error"]["code"], -32602);
    }

    #[test]
    fn test_panyaforge_local_models_temp_store() {
        let dir = tempdir().unwrap();
        let mut paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let legacy_mlx_dir = dir.path().join("legacy-mlx-models");
        fs::create_dir_all(&legacy_mlx_dir).unwrap();
        paths.legacy_mlx_models = Some(legacy_mlx_dir.clone());

        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        // Seed a PanyaForge-managed GGUF model.
        let gguf_dir = paths.models.join("bartowski--gemma-3-4b-it-GGUF");
        fs::create_dir_all(&gguf_dir).unwrap();
        let meta_bytes = br#"{"repo_id":"bartowski/gemma-3-4b-it-GGUF"}"#;
        fs::write(gguf_dir.join("panyaforge_meta.json"), meta_bytes).unwrap();
        fs::write(gguf_dir.join("gemma-3-4b-it-Q4_K_M.gguf"), [b'G'; 256]).unwrap();

        // Seed a legacy MLX model (~/.data-factory/mlx-models style).
        let mlx_dir = legacy_mlx_dir.join("mlx-community--Qwen2.5-7B-Instruct-4bit");
        fs::create_dir_all(&mlx_dir).unwrap();
        let cfg_bytes = br#"{"quantization":{"bits":4}}"#;
        fs::write(mlx_dir.join("config.json"), cfg_bytes).unwrap();
        fs::write(mlx_dir.join("weights.npz"), [b'M'; 128]).unwrap();

        let req = json!({
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": { "name": "panyaforge_local_models" }
        });
        let res = handle_request(&paths, &req, &mut opened_once, &mut on_show)
            .expect("panyaforge_local_models must reply");
        let payload: Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();

        let models = payload["models"].as_array().unwrap();
        assert!(payload["total_models"].as_u64().unwrap() >= 2);
        let expected_gguf_size = (meta_bytes.len() + 256) as u64;
        let expected_mlx_size = (cfg_bytes.len() + 128) as u64;
        assert!(
            payload["total_size_bytes"].as_u64().unwrap()
                >= expected_gguf_size + expected_mlx_size
        );

        let gguf = models
            .iter()
            .find(|m| m["repo_id"] == "bartowski/gemma-3-4b-it-GGUF" && m["source"] == "panyaforge")
            .expect("missing seeded panyaforge GGUF model");
        assert_eq!(gguf["format"], "GGUF");
        assert_eq!(gguf["size_bytes"], expected_gguf_size);
        assert_eq!(gguf["file_count"], 2);
        assert_eq!(gguf["deletable"], Value::Bool(true));

        let mlx = models
            .iter()
            .find(|m| {
                m["repo_id"] == "mlx-community/Qwen2.5-7B-Instruct-4bit"
                    && m["source"] == "legacy_mlx"
            })
            .expect("missing seeded legacy_mlx model");
        assert_eq!(mlx["format"], "MLX");
        assert_eq!(mlx["size_bytes"], expected_mlx_size);
        assert_eq!(mlx["file_count"], 2);
        assert_eq!(mlx["deletable"], Value::Bool(false));

        assert!(payload["sources"]["panyaforge"].as_u64().unwrap() >= 1);
        assert!(payload["sources"]["legacy_mlx"].as_u64().unwrap() >= 1);
        assert!(payload["formats"]["GGUF"].as_u64().unwrap() >= 1);
        assert!(payload["formats"]["MLX"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn test_panyaforge_deploy_plan_all_nine_engines_and_validation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        let all_engines = [
            "vllm",
            "sglang",
            "tensorrt_llm",
            "mlx",
            "llama_cpp",
            "ollama",
            "exllama_v2",
            "onnx_genai",
            "openvino",
        ];
        assert_eq!(all_engines.len(), DeployEngine::all().len());

        for (idx, &engine) in all_engines.iter().enumerate() {
            let req = json!({
                "jsonrpc": "2.0",
                "id": 40 + idx,
                "method": "tools/call",
                "params": {
                    "name": "panyaforge_deploy_plan",
                    "arguments": {
                        "engine": engine,
                        "model_path": "Qwen/Qwen2.5-7B-Instruct"
                    }
                }
            });
            let res = handle_request(&paths, &req, &mut opened_once, &mut on_show)
                .expect("deploy_plan must reply");
            assert!(
                res.get("error").is_none(),
                "engine '{engine}' failed: {res}"
            );
            let plan: Value =
                serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap())
                    .unwrap();
            assert_eq!(plan["engine"], engine);
            assert!(plan["serve_command"]
                .as_str()
                .is_some_and(|s| !s.is_empty()));
            assert!(plan["openai_endpoint"]
                .as_str()
                .is_some_and(|s| !s.is_empty()));
        }

        let bad_req = json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_deploy_plan",
                "arguments": {
                    "engine": "bogus_engine",
                    "model_path": "Qwen/Qwen2.5-7B-Instruct"
                }
            }
        });
        let bad_res = handle_request(&paths, &bad_req, &mut opened_once, &mut on_show)
            .expect("invalid engine must reply with error");
        assert_eq!(bad_res["error"]["code"], -32602);
        let msg = bad_res["error"]["message"].as_str().unwrap();
        assert!(msg.contains("unknown deploy engine"));
        assert!(msg.contains("vllm"));
        assert!(msg.contains("openvino"));
    }

    #[test]
    fn test_adversarial_mcp_malformed_params_and_id_types() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        // 1. String id "req-42" and numeric id 0 must be echoed back faithfully
        let str_id_res = handle_request(
            &paths,
            &json!({ "jsonrpc": "2.0", "id": "req-42", "method": "ping" }),
            &mut opened_once,
            &mut on_show,
        )
        .expect("string id ping must reply");
        assert_eq!(str_id_res["jsonrpc"], "2.0");
        assert_eq!(str_id_res["id"], json!("req-42"));
        assert_eq!(str_id_res["result"], json!({}));

        let zero_id_res = handle_request(
            &paths,
            &json!({ "jsonrpc": "2.0", "id": 0, "method": "ping" }),
            &mut opened_once,
            &mut on_show,
        )
        .expect("numeric zero id ping must reply");
        assert_eq!(zero_id_res["jsonrpc"], "2.0");
        assert_eq!(zero_id_res["id"], json!(0));
        assert_eq!(zero_id_res["id"].as_u64(), Some(0));
        assert_eq!(zero_id_res["result"], json!({}));

        // Non-object JSON values are safely ignored without panicking
        for non_obj in [json!(null), json!(42), json!("raw"), json!([1, 2, 3])] {
            assert!(handle_request(&paths, &non_obj, &mut opened_once, &mut on_show).is_none());
        }

        // 2. Malformed params / arguments / name / limit / engine -> clean -32602 or -32601
        let bad_cases = [
            (
                "params_null_tool_call",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-42",
                    "method": "tools/call",
                    "params": null
                }),
                json!("req-42"),
            ),
            (
                "params_null_ping",
                json!({
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "ping",
                    "params": null
                }),
                json!(0),
            ),
            (
                "params_bad_string_tool_call",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-42",
                    "method": "tools/call",
                    "params": "bad"
                }),
                json!("req-42"),
            ),
            (
                "params_bad_string_initialize",
                json!({
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "initialize",
                    "params": "bad"
                }),
                json!(0),
            ),
            (
                "arguments_null_search",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-args-null",
                    "method": "tools/call",
                    "params": {
                        "name": "factory_search",
                        "arguments": null
                    }
                }),
                json!("req-args-null"),
            ),
            (
                "arguments_null_show",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-show-args-null",
                    "method": "tools/call",
                    "params": {
                        "name": "factory_show",
                        "arguments": null
                    }
                }),
                json!("req-show-args-null"),
            ),
            (
                "arguments_number",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-args-123",
                    "method": "tools/call",
                    "params": {
                        "name": "factory_search",
                        "arguments": 123
                    }
                }),
                json!("req-args-123"),
            ),
            (
                "name_number",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-name-42",
                    "method": "tools/call",
                    "params": {
                        "name": 42,
                        "arguments": {}
                    }
                }),
                json!("req-name-42"),
            ),
            (
                "limit_negative",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-limit-neg",
                    "method": "tools/call",
                    "params": {
                        "name": "factory_search",
                        "arguments": {
                            "query": "rust",
                            "limit": -5
                        }
                    }
                }),
                json!("req-limit-neg"),
            ),
            (
                "limit_string",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-limit-str",
                    "method": "tools/call",
                    "params": {
                        "name": "factory_search",
                        "arguments": {
                            "query": "rust",
                            "limit": "abc"
                        }
                    }
                }),
                json!("req-limit-str"),
            ),
            (
                "deploy_engine_nonexistent",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-engine-deploy",
                    "method": "tools/call",
                    "params": {
                        "name": "panyaforge_deploy_plan",
                        "arguments": {
                            "engine": "nonexistent",
                            "model_path": "Qwen/Qwen2.5-7B-Instruct"
                        }
                    }
                }),
                json!("req-engine-deploy"),
            ),
            (
                "catalog_engine_nonexistent",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-engine-catalog",
                    "method": "tools/call",
                    "params": {
                        "name": "panyaforge_hf_catalog",
                        "arguments": {
                            "engine": "nonexistent"
                        }
                    }
                }),
                json!("req-engine-catalog"),
            ),
            (
                "deploy_max_model_len_overflow",
                json!({
                    "jsonrpc": "2.0",
                    "id": "req-len-overflow",
                    "method": "tools/call",
                    "params": {
                        "name": "panyaforge_deploy_plan",
                        "arguments": {
                            "engine": "vllm",
                            "model_path": "Qwen/Qwen2.5-7B-Instruct",
                            "max_model_len": 5_000_000_000_u64
                        }
                    }
                }),
                json!("req-len-overflow"),
            ),
        ];

        for (label, req, expected_id) in bad_cases {
            let res = handle_request(&paths, &req, &mut opened_once, &mut on_show)
                .unwrap_or_else(|| panic!("case '{label}' must return a JSON-RPC reply"));
            assert_eq!(res["jsonrpc"], "2.0", "case '{label}' jsonrpc version");
            assert_eq!(res["id"], expected_id, "case '{label}' id echo");
            assert!(
                res.get("result").is_none(),
                "case '{label}' must not return result: {res}"
            );
            let code = res["error"]["code"]
                .as_i64()
                .unwrap_or_else(|| panic!("case '{label}' missing error code: {res}"));
            assert!(
                code == ERR_INVALID_PARAMS || code == ERR_METHOD_NOT_FOUND,
                "case '{label}' expected -32602 or -32601, got {code}: {res}"
            );
            assert!(
                res["error"]["message"]
                    .as_str()
                    .is_some_and(|m| !m.is_empty()),
                "case '{label}' must include non-empty error message"
            );
        }

        // 3. Empty query "" to factory_search returns a clean result without panicking
        let empty_query_res = handle_request(
            &paths,
            &json!({
                "jsonrpc": "2.0",
                "id": "req-empty-query",
                "method": "tools/call",
                "params": {
                    "name": "factory_search",
                    "arguments": { "query": "" }
                }
            }),
            &mut opened_once,
            &mut on_show,
        )
        .expect("empty query search must reply");
        assert_eq!(empty_query_res["id"], json!("req-empty-query"));
        assert!(empty_query_res.get("error").is_none());
        let empty_text = empty_query_res["result"]["content"][0]["text"]
            .as_str()
            .expect("empty query search text");
        assert!(empty_text.contains("no matches"));

        // 4. Oversized prompt and oversized query are handled cleanly without panicking
        let oversized_prompt = format!("oversized-needle {}", "x".repeat(256 * 1024));
        let log_res = handle_request(
            &paths,
            &json!({
                "jsonrpc": "2.0",
                "id": "req-oversized-prompt",
                "method": "tools/call",
                "params": {
                    "name": "factory_log",
                    "arguments": {
                        "source": "claude-code",
                        "prompt": oversized_prompt,
                        "response": "Handled oversized prompt cleanly."
                    }
                }
            }),
            &mut opened_once,
            &mut on_show,
        )
        .expect("oversized prompt log must reply");
        assert_eq!(log_res["id"], json!("req-oversized-prompt"));
        assert!(
            log_res.get("error").is_none(),
            "oversized prompt log failed: {log_res}"
        );
        assert!(log_res["result"]["content"][0]["text"]
            .as_str()
            .is_some_and(|t| t.contains("logged 2 messages")));

        let oversized_query = "ทดสอบ ".repeat(20_000);
        let oversized_search_res = handle_request(
            &paths,
            &json!({
                "jsonrpc": "2.0",
                "id": 0,
                "method": "tools/call",
                "params": {
                    "name": "factory_search",
                    "arguments": { "query": oversized_query }
                }
            }),
            &mut opened_once,
            &mut on_show,
        )
        .expect("oversized query search must reply");
        assert_eq!(oversized_search_res["id"], json!(0));
        assert!(
            oversized_search_res.get("error").is_none(),
            "oversized query search failed: {oversized_search_res}"
        );
        assert!(oversized_search_res["result"]["content"][0]["text"]
            .as_str()
            .is_some_and(|t| t.contains("no matches")));

        // Verify the oversized logged record is still searchable afterwards
        let find_oversized_res = handle_request(
            &paths,
            &json!({
                "jsonrpc": "2.0",
                "id": "req-42",
                "method": "tools/call",
                "params": {
                    "name": "factory_search",
                    "arguments": { "query": "oversized-needle" }
                }
            }),
            &mut opened_once,
            &mut on_show,
        )
        .expect("needle search must reply");
        assert_eq!(find_oversized_res["id"], json!("req-42"));
        assert!(find_oversized_res.get("error").is_none());
        assert!(find_oversized_res["result"]["content"][0]["text"]
            .as_str()
            .is_some_and(|t| t.contains("oversized-needle")));
    }

    #[test]
    fn test_universal_mcp_initialize_capabilities_across_protocol_versions() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        for (idx, version) in ["2024-11-05", "2025-03-26"].iter().enumerate() {
            let req = json!({
                "jsonrpc": "2.0",
                "id": format!("init-{idx}"),
                "method": "initialize",
                "params": { "protocolVersion": version }
            });
            let res = handle_request(&paths, &req, &mut opened_once, &mut on_show)
                .unwrap_or_else(|| panic!("initialize for {version} must reply"));

            assert_eq!(res["jsonrpc"], "2.0");
            assert_eq!(res["id"], format!("init-{idx}"));
            assert!(res.get("error").is_none(), "initialize failed: {res}");
            assert_eq!(res["result"]["protocolVersion"], *version);
            assert_eq!(res["result"]["serverInfo"]["name"], brand::APP_SLUG);
            assert_eq!(res["result"]["serverInfo"]["version"], brand::VERSION);

            let caps = &res["result"]["capabilities"];
            assert!(caps["tools"].is_object(), "missing capabilities.tools");
            assert!(
                caps["resources"].is_object(),
                "missing capabilities.resources"
            );
            assert_eq!(caps["resources"]["subscribe"], Value::Bool(false));
            assert_eq!(caps["resources"]["listChanged"], Value::Bool(false));
            assert!(caps["prompts"].is_object(), "missing capabilities.prompts");
            assert_eq!(caps["prompts"]["listChanged"], Value::Bool(false));
        }
    }

    #[test]
    fn test_universal_mcp_tools_list_all_core_legacy_and_brain_tools() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        let req = json!({
            "jsonrpc": "2.0",
            "id": "tools-list-all",
            "method": "tools/list"
        });
        let res = handle_request(&paths, &req, &mut opened_once, &mut on_show)
            .expect("tools/list must reply");

        assert_eq!(res["jsonrpc"], "2.0");
        assert_eq!(res["id"], "tools-list-all");
        assert!(res.get("error").is_none(), "tools/list failed: {res}");

        let tools = res["result"]["tools"]
            .as_array()
            .expect("tools/list result.tools must be an array");
        assert_eq!(
            tools.len(),
            62,
            "expected exactly 62 universal MCP tools, got {}",
            tools.len()
        );

        let mut seen = HashSet::with_capacity(tools.len());
        for tool in tools {
            let name = tool["name"]
                .as_str()
                .expect("every tool must have a string name");
            assert!(!name.trim().is_empty(), "tool name must not be empty");
            assert!(seen.insert(name), "duplicate tool name in tools/list: {name}");

            assert!(
                tool["description"]
                    .as_str()
                    .is_some_and(|d| !d.trim().is_empty()),
                "tool '{name}' must have a non-empty description"
            );

            let schema = tool["inputSchema"]
                .as_object()
                .unwrap_or_else(|| panic!("tool '{name}' inputSchema must be a JSON object"));
            assert_eq!(
                schema.get("type").and_then(Value::as_str),
                Some("object"),
                "tool '{name}' inputSchema.type must be 'object'"
            );
            let props = schema
                .get("properties")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("tool '{name}' inputSchema.properties must be object"));

            if let Some(required) = schema.get("required").and_then(Value::as_array) {
                for req_key in required {
                    let key = req_key
                        .as_str()
                        .unwrap_or_else(|| panic!("tool '{name}' required entry must be string"));
                    assert!(
                        props.contains_key(key),
                        "tool '{name}' required field '{key}' missing from properties"
                    );
                }
            }
        }

        let expected_tools = [
            // Core & Legacy Data Factory tools
            "panyaforge_log",
            "factory_log",
            "panyaforge_search",
            "factory_search",
            "panyaforge_show",
            "factory_show",
            "panyaforge_status",
            "panyaforge_preprocess",
            "panyaforge_export",
            "panyaforge_deploy_plan",
            "panyaforge_hf_catalog",
            "panyaforge_local_models",
            // Second Brain tools
            "panyaforge_brain_remember",
            "panyaforge_brain_remember_batch",
            "panyaforge_brain_recall",
            "panyaforge_brain_forget",
            "panyaforge_brain_ingest",
            "panyaforge_brain_timeline",
            "panyaforge_brain_overview",
            "panyaforge_brain_conflicts",
            // Hybrid RAG tools
            "panyaforge_rag_index",
            "panyaforge_rag_query",
            "panyaforge_rag_pack",
            "panyaforge_rag_similar",
            // Knowledge Graph & GraphRAG tools
            "panyaforge_graph_build",
            "panyaforge_graph_query",
            "panyaforge_graph_neighbors",
            "panyaforge_graph_path",
            "panyaforge_graph_communities",
            "panyaforge_graph_bridges",
            // Brain-to-Factory Bridge tools
            "panyaforge_bridge_export_dataset",
            "panyaforge_bridge_export_mcp_sft",
            "panyaforge_bridge_eval",
            "panyaforge_bridge_compare_modes",
        ];

        for expected in expected_tools {
            assert!(
                seen.contains(expected),
                "tools/list missing expected tool: {expected}"
            );
        }
    }

    #[test]
    fn test_universal_mcp_resources_list_templates_read_and_errors() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        // Seed one pinned memory so panyaforge://brain/overview reflects live state.
        let seed_req = json!({
            "jsonrpc": "2.0",
            "id": "res-seed",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_remember",
                "arguments": {
                    "content": "PanyaForge exposes Second Brain over MCP resources.",
                    "title": "MCP Resources Architecture",
                    "kind": "project_fact",
                    "namespace": "panyaforge",
                    "pinned": true
                }
            }
        });
        let seed_res = handle_request(&paths, &seed_req, &mut opened_once, &mut on_show)
            .expect("seed remember must reply");
        assert!(seed_res.get("error").is_none(), "seed failed: {seed_res}");

        // 1. resources/list returns static panyaforge:// resources
        let list_req = json!({
            "jsonrpc": "2.0",
            "id": "res-list",
            "method": "resources/list"
        });
        let list_res = handle_request(&paths, &list_req, &mut opened_once, &mut on_show)
            .expect("resources/list must reply");
        assert!(list_res.get("error").is_none(), "resources/list failed: {list_res}");
        let resources = list_res["result"]["resources"]
            .as_array()
            .expect("resources must be an array");
        assert_eq!(
            resources.len(),
            31,
            "expected exactly 31 static MCP resources, got {}",
            resources.len()
        );

        let mut uris = HashSet::with_capacity(resources.len());
        for resource in resources {
            let uri = resource["uri"]
                .as_str()
                .expect("resource must have string uri");
            assert!(
                uri.starts_with("panyaforge://"),
                "resource URI must use panyaforge:// scheme: {uri}"
            );
            assert!(uris.insert(uri), "duplicate resource URI: {uri}");
            assert!(resource["name"].as_str().is_some_and(|s| !s.is_empty()));
            assert!(resource["mimeType"].as_str().is_some_and(|s| !s.is_empty()));
        }
        for expected_uri in [
            "panyaforge://brain/overview",
            "panyaforge://brain/profile",
            "panyaforge://brain/recent",
            "panyaforge://brain/graph/summary",
            "panyaforge://brain/graph/mermaid",
            "panyaforge://brain/memories",
            "panyaforge://brain/memory-stats",
            "panyaforge://brain/conflicts",
        ] {
            assert!(
                uris.contains(expected_uri),
                "resources/list missing expected URI: {expected_uri}"
            );
        }

        // 2. resources/templates/list returns dynamic panyaforge:// URI templates
        let tpl_req = json!({
            "jsonrpc": "2.0",
            "id": "res-templates",
            "method": "resources/templates/list"
        });
        let tpl_res = handle_request(&paths, &tpl_req, &mut opened_once, &mut on_show)
            .expect("resources/templates/list must reply");
        assert!(
            tpl_res.get("error").is_none(),
            "resources/templates/list failed: {tpl_res}"
        );
        let templates = tpl_res["result"]["resourceTemplates"]
            .as_array()
            .expect("resourceTemplates must be an array");
        assert_eq!(
            templates.len(),
            5,
            "expected exactly 5 MCP resource templates, got {}",
            templates.len()
        );
        let tpl_uris: HashSet<&str> = templates
            .iter()
            .filter_map(|t| t["uriTemplate"].as_str())
            .collect();
        for expected_tpl in [
            "panyaforge://brain/memories/{namespace}",
            "panyaforge://brain/entity/{key}",
            "panyaforge://brain/document/{id}",
            "panyaforge://brain/community/{id}",
        ] {
            assert!(
                tpl_uris.contains(expected_tpl),
                "resources/templates/list missing template: {expected_tpl}"
            );
        }

        // 3. resources/read reads panyaforge://brain/overview
        let read_req = json!({
            "jsonrpc": "2.0",
            "id": "res-read-overview",
            "method": "resources/read",
            "params": { "uri": "panyaforge://brain/overview" }
        });
        let read_res = handle_request(&paths, &read_req, &mut opened_once, &mut on_show)
            .expect("resources/read must reply");
        assert!(
            read_res.get("error").is_none(),
            "resources/read overview failed: {read_res}"
        );
        let contents = read_res["result"]["contents"]
            .as_array()
            .expect("resources/read contents must be an array");
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0]["uri"], "panyaforge://brain/overview");
        assert_eq!(contents[0]["mimeType"], "application/json");
        let overview_json: Value = serde_json::from_str(
            contents[0]["text"]
                .as_str()
                .expect("overview resource text"),
        )
        .expect("overview resource text must be valid JSON");
        assert_eq!(overview_json["memories_count"], 1);
        assert_eq!(overview_json["pinned_memories"], 1);
        assert!(overview_json["documents_count"].is_u64());
        assert!(overview_json["chunks_count"].is_u64());
        assert!(overview_json["graph_entities"].is_u64());

        // 4. resources/read rejects missing or invalid URIs with JSON-RPC error -32602
        let invalid_cases = [
            ("missing_uri", json!({})),
            ("empty_uri", json!({ "uri": "   " })),
            ("non_string_uri", json!({ "uri": 42 })),
            ("wrong_scheme", json!({ "uri": "https://example.com/brain/overview" })),
            ("path_traversal", json!({ "uri": "panyaforge://brain/../secret" })),
            ("unknown_uri", json!({ "uri": "panyaforge://brain/does-not-exist" })),
        ];
        for (label, params) in invalid_cases {
            let bad_req = json!({
                "jsonrpc": "2.0",
                "id": format!("res-bad-{label}"),
                "method": "resources/read",
                "params": params
            });
            let bad_res = handle_request(&paths, &bad_req, &mut opened_once, &mut on_show)
                .unwrap_or_else(|| panic!("invalid resources/read '{label}' must reply"));
            assert!(
                bad_res.get("result").is_none(),
                "invalid resources/read '{label}' must not return result: {bad_res}"
            );
            assert_eq!(
                bad_res["error"]["code"], ERR_INVALID_PARAMS,
                "invalid resources/read '{label}' must return -32602: {bad_res}"
            );
            assert!(
                bad_res["error"]["message"]
                    .as_str()
                    .is_some_and(|m| !m.is_empty()),
                "invalid resources/read '{label}' must include an error message"
            );
        }
    }

    #[test]
    fn test_universal_mcp_prompts_list_get_bilingual_and_errors() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        // Seed a pinned memory so hydrated briefing prompts include real Second Brain content.
        let seed_req = json!({
            "jsonrpc": "2.0",
            "id": "prompt-seed",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_remember",
                "arguments": {
                    "content": "Always serve Qwen2.5-7B-Instruct with vLLM on RTX 4090 and MLX on Apple Silicon.",
                    "title": "Pinned Serving Policy",
                    "kind": "decision",
                    "namespace": "panyaforge",
                    "pinned": true,
                    "source_agent": "claude-code"
                }
            }
        });
        let seed_res = handle_request(&paths, &seed_req, &mut opened_once, &mut on_show)
            .expect("seed remember must reply");
        assert!(seed_res.get("error").is_none(), "seed failed: {seed_res}");

        // 1. prompts/list advertises all Second Brain prompts
        let list_req = json!({
            "jsonrpc": "2.0",
            "id": "prompts-list",
            "method": "prompts/list"
        });
        let list_res = handle_request(&paths, &list_req, &mut opened_once, &mut on_show)
            .expect("prompts/list must reply");
        assert!(list_res.get("error").is_none(), "prompts/list failed: {list_res}");
        let prompts = list_res["result"]["prompts"]
            .as_array()
            .expect("prompts must be an array");
        assert_eq!(
            prompts.len(),
            19,
            "expected exactly 19 MCP prompts, got {}",
            prompts.len()
        );

        let mut prompt_names = HashSet::with_capacity(prompts.len());
        for prompt in prompts {
            let name = prompt["name"]
                .as_str()
                .expect("prompt must have string name");
            assert!(prompt_names.insert(name), "duplicate prompt name: {name}");
            assert!(
                prompt["description"]
                    .as_str()
                    .is_some_and(|d| !d.trim().is_empty()),
                "prompt '{name}' must have a non-empty description"
            );
            assert!(
                prompt["arguments"].is_array(),
                "prompt '{name}' must declare arguments array"
            );
        }
        for expected_prompt in [
            "second-brain-briefing",
            "graphrag-deep-dive",
            "rag-grounded-answer",
            "finetune-from-brain",
            "project-handoff",
            "daily-second-brain-digest",
            "debug-with-brain",
        ] {
            assert!(
                prompt_names.contains(expected_prompt),
                "prompts/list missing expected prompt: {expected_prompt}"
            );
        }

        // 2. prompts/get hydrates second-brain-briefing in English (EN)
        let en_req = json!({
            "jsonrpc": "2.0",
            "id": "prompt-en",
            "method": "prompts/get",
            "params": {
                "name": "second-brain-briefing",
                "arguments": {
                    "namespace": "panyaforge",
                    "topic": "vLLM",
                    "lang": "en"
                }
            }
        });
        let en_res = handle_request(&paths, &en_req, &mut opened_once, &mut on_show)
            .expect("prompts/get EN must reply");
        assert!(en_res.get("error").is_none(), "prompts/get EN failed: {en_res}");
        assert!(en_res["result"]["description"]
            .as_str()
            .is_some_and(|d| !d.is_empty()));
        let en_messages = en_res["result"]["messages"]
            .as_array()
            .expect("EN prompt messages array");
        assert!(!en_messages.is_empty());
        assert_eq!(en_messages[0]["role"], "user");
        assert_eq!(en_messages[0]["content"]["type"], "text");
        let en_text = en_messages[0]["content"]["text"]
            .as_str()
            .expect("EN prompt text");
        assert!(
            en_text.contains("# Second Brain Briefing (PanyaForge)"),
            "missing EN heading in briefing: {en_text}"
        );
        assert!(
            en_text.contains("Pinned Serving Policy") && en_text.contains("vLLM"),
            "EN briefing missing hydrated memory content: {en_text}"
        );

        // 3. prompts/get hydrates second-brain-briefing in Thai (TH)
        let th_req = json!({
            "jsonrpc": "2.0",
            "id": "prompt-th",
            "method": "prompts/get",
            "params": {
                "name": "second-brain-briefing",
                "arguments": {
                    "namespace": "panyaforge",
                    "topic": "vLLM",
                    "lang": "th"
                }
            }
        });
        let th_res = handle_request(&paths, &th_req, &mut opened_once, &mut on_show)
            .expect("prompts/get TH must reply");
        assert!(th_res.get("error").is_none(), "prompts/get TH failed: {th_res}");
        let th_messages = th_res["result"]["messages"]
            .as_array()
            .expect("TH prompt messages array");
        assert!(!th_messages.is_empty());
        assert_eq!(th_messages[0]["role"], "user");
        assert_eq!(th_messages[0]["content"]["type"], "text");
        let th_text = th_messages[0]["content"]["text"]
            .as_str()
            .expect("TH prompt text");
        assert!(
            th_text.contains("# สรุปบริบท Second Brain (PanyaForge)"),
            "missing TH heading in briefing: {th_text}"
        );
        assert!(
            th_text.contains("Pinned Serving Policy") && th_text.contains("vLLM"),
            "TH briefing missing hydrated memory content: {th_text}"
        );

        // 4. prompts/get rejects unknown prompt and non-object arguments with -32602
        let invalid_cases = [
            (
                "unknown_prompt",
                json!({ "name": "nonexistent-prompt", "arguments": {} }),
            ),
            ("missing_name", json!({ "arguments": {} })),
            (
                "array_arguments",
                json!({ "name": "second-brain-briefing", "arguments": ["en"] }),
            ),
            (
                "string_arguments",
                json!({ "name": "second-brain-briefing", "arguments": "en" }),
            ),
        ];
        for (label, params) in invalid_cases {
            let bad_req = json!({
                "jsonrpc": "2.0",
                "id": format!("prompt-bad-{label}"),
                "method": "prompts/get",
                "params": params
            });
            let bad_res = handle_request(&paths, &bad_req, &mut opened_once, &mut on_show)
                .unwrap_or_else(|| panic!("invalid prompts/get '{label}' must reply"));
            assert!(
                bad_res.get("result").is_none(),
                "invalid prompts/get '{label}' must not return result: {bad_res}"
            );
            assert_eq!(
                bad_res["error"]["code"], ERR_INVALID_PARAMS,
                "invalid prompts/get '{label}' must return -32602: {bad_res}"
            );
            assert!(
                bad_res["error"]["message"]
                    .as_str()
                    .is_some_and(|m| !m.is_empty()),
                "invalid prompts/get '{label}' must include an error message"
            );
        }
    }

    #[test]
    fn test_universal_mcp_brain_rag_graph_tools_call_end_to_end() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        // 1. panyaforge_brain_remember (EN + TH memories)
        let remember1_req = json!({
            "jsonrpc": "2.0",
            "id": "flow-remember-1",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_remember",
                "arguments": {
                    "content": "PanyaForge combines Hybrid RAG and GraphRAG to serve Qwen2.5-7B-Instruct via vLLM and MLX.",
                    "title": "PanyaForge Serving & GraphRAG Stack",
                    "kind": "decision",
                    "namespace": "panyaforge",
                    "tags": ["vllm", "mlx", "graphrag"],
                    "source_agent": "claude-code",
                    "importance": 0.95,
                    "pinned": true
                }
            }
        });
        let remember1_res = handle_request(&paths, &remember1_req, &mut opened_once, &mut on_show)
            .expect("panyaforge_brain_remember #1 must reply");
        assert_eq!(remember1_res["jsonrpc"], "2.0");
        assert_eq!(remember1_res["id"], "flow-remember-1");
        assert!(
            remember1_res.get("error").is_none(),
            "remember #1 failed: {remember1_res}"
        );
        assert_eq!(remember1_res["result"]["content"][0]["type"], "text");
        assert_eq!(
            remember1_res["result"]["structuredContent"]["saved"],
            Value::Bool(true)
        );
        let mem1_id = remember1_res["result"]["structuredContent"]["memory"]["id"]
            .as_str()
            .expect("remember #1 must return memory id")
            .to_string();
        assert!(!mem1_id.is_empty());

        let remember2_req = json!({
            "jsonrpc": "2.0",
            "id": "flow-remember-2",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_remember",
                "arguments": {
                    "content": "ระบบ PanyaForge ใช้ Rust และ MCP เพื่อเชื่อมต่อ Second Brain กับ vLLM และ MLX แบบออฟไลน์",
                    "title": "PanyaForge Rust MCP Offline Architecture",
                    "kind": "project_fact",
                    "namespace": "panyaforge",
                    "tags": ["rust", "mcp", "thai"],
                    "source_agent": "codex",
                    "importance": 0.85
                }
            }
        });
        let remember2_res = handle_request(&paths, &remember2_req, &mut opened_once, &mut on_show)
            .expect("panyaforge_brain_remember #2 must reply");
        assert!(
            remember2_res.get("error").is_none(),
            "remember #2 failed: {remember2_res}"
        );
        assert_eq!(
            remember2_res["result"]["structuredContent"]["saved"],
            Value::Bool(true)
        );

        // 2. panyaforge_brain_recall finds the remembered decision
        let recall_req = json!({
            "jsonrpc": "2.0",
            "id": "flow-recall",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_recall",
                "arguments": {
                    "query": "PanyaForge vLLM MLX GraphRAG",
                    "namespace": "panyaforge",
                    "top_k": 5
                }
            }
        });
        let recall_res = handle_request(&paths, &recall_req, &mut opened_once, &mut on_show)
            .expect("panyaforge_brain_recall must reply");
        assert!(recall_res.get("error").is_none(), "recall failed: {recall_res}");
        assert!(
            recall_res["result"]["structuredContent"]["total_hits"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );
        let recall_hits = recall_res["result"]["structuredContent"]["hits"]
            .as_array()
            .expect("recall hits array");
        assert!(
            recall_hits
                .iter()
                .any(|h| h["item"]["id"].as_str() == Some(mem1_id.as_str())),
            "recall hits must include remembered decision {mem1_id}: {recall_res}"
        );

        // Materialize explicit memories into Second Brain corpus documents/chunks so
        // RAG indexing and Knowledge Graph construction run against real corpus records.
        let ingest_req = json!({
            "jsonrpc": "2.0",
            "id": "flow-ingest",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_ingest",
                "arguments": {
                    "namespace": "panyaforge",
                    "include_sessions": false,
                    "include_memories": true,
                    "include_ocr_asr": false,
                    "auto_index_rag": false,
                    "auto_build_graph": false
                }
            }
        });
        let ingest_res = handle_request(&paths, &ingest_req, &mut opened_once, &mut on_show)
            .expect("panyaforge_brain_ingest must reply");
        assert!(ingest_res.get("error").is_none(), "ingest failed: {ingest_res}");
        assert!(
            ingest_res["result"]["structuredContent"]["ingest"]["chunks_total"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );

        // 3. panyaforge_rag_query runs Hybrid RAG over the corpus via JSON-RPC 2.0
        let rag_req = json!({
            "jsonrpc": "2.0",
            "id": "flow-rag-query",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_rag_query",
                "arguments": {
                    "query": "PanyaForge vLLM MLX",
                    "mode": "hybrid",
                    "namespace": "panyaforge",
                    "top_k": 5,
                    "max_context_tokens": 1024
                }
            }
        });
        let rag_res = handle_request(&paths, &rag_req, &mut opened_once, &mut on_show)
            .expect("panyaforge_rag_query must reply");
        assert!(rag_res.get("error").is_none(), "rag_query failed: {rag_res}");
        let rag_hits = rag_res["result"]["structuredContent"]["hits"]
            .as_array()
            .expect("rag_query hits array");
        assert!(
            !rag_hits.is_empty(),
            "panyaforge_rag_query must return hits: {rag_res}"
        );
        assert!(
            rag_res["result"]["structuredContent"]["packed_context"]["text"]
                .as_str()
                .is_some_and(|t| !t.trim().is_empty()),
            "panyaforge_rag_query must return non-empty packed context"
        );
        assert!(
            rag_res["result"]["structuredContent"]["packed_context"]["chunks_included"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );

        // 4. panyaforge_graph_build builds the Knowledge Graph & communities
        let graph_build_req = json!({
            "jsonrpc": "2.0",
            "id": "flow-graph-build",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_graph_build",
                "arguments": {}
            }
        });
        let graph_build_res =
            handle_request(&paths, &graph_build_req, &mut opened_once, &mut on_show)
                .expect("panyaforge_graph_build must reply");
        assert!(
            graph_build_res.get("error").is_none(),
            "graph_build failed: {graph_build_res}"
        );
        assert!(
            graph_build_res["result"]["structuredContent"]["docs_processed"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );
        assert!(
            graph_build_res["result"]["structuredContent"]["chunks_processed"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );
        assert!(
            graph_build_res["result"]["structuredContent"]["entities_count"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );
        assert!(graph_build_res["result"]["structuredContent"]["built_at"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));

        // 5. panyaforge_graph_query runs hybrid GraphRAG query and returns bilingual synthesis
        let graph_query_req = json!({
            "jsonrpc": "2.0",
            "id": "flow-graph-query",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_graph_query",
                "arguments": {
                    "query": "PanyaForge vLLM MLX",
                    "mode": "hybrid",
                    "namespace": "panyaforge",
                    "top_k": 5,
                    "max_hops": 2,
                    "max_context_tokens": 1024
                }
            }
        });
        let graph_query_res =
            handle_request(&paths, &graph_query_req, &mut opened_once, &mut on_show)
                .expect("panyaforge_graph_query must reply");
        assert!(
            graph_query_res.get("error").is_none(),
            "graph_query failed: {graph_query_res}"
        );
        let gq_sc = &graph_query_res["result"]["structuredContent"];
        assert_eq!(gq_sc["mode"], "hybrid");
        assert!(
            !gq_sc["matched_entities"]
                .as_array()
                .expect("matched_entities array")
                .is_empty(),
            "panyaforge_graph_query must match extracted entities: {graph_query_res}"
        );
        assert!(gq_sc["synthesis_en"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()));
        assert!(gq_sc["synthesis_th"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()));
        assert!(gq_sc["supporting_chunks"].is_array());
    }

    #[test]
    fn test_initialize_includes_brain_start_instructions() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        let guest = AuthContext::Guest {
            token_id: "tok-init".to_string(),
            label: "reader".to_string(),
            scopes: vec!["alpha".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadOnly,
        };

        for (id, auth) in [("init-local", &AuthContext::LocalOpen), ("init-guest", &guest)] {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "initialize",
                "params": { "protocolVersion": "2025-06-18" }
            });
            let res = handle_request_with_auth(&paths, &req, &mut opened_once, &mut on_show, auth)
                .expect("initialize must reply");
            assert!(res.get("error").is_none(), "initialize failed: {res}");
            let instructions = res["result"]["instructions"]
                .as_str()
                .expect("initialize result must contain string instructions");
            for expected in [
                "PanyaForge v5",
                "62 tools, 31 resources, 19 prompts",
                "panyaforge_brain_start",
                "panyaforge_rag_query",
                "panyaforge_graph_query",
                "panyaforge_hippo_graph",
                "Neuro-Hippocampal Dual-Graph",
                "panyaforge_prospective_prefetch",
                "Prospective Next-Hop Prefetch",
                "panyaforge_brain_remember",
                "panyaforge_verify_answer",
                "panyaforge_budget_pack",
                "panyaforge_sync_bundle",
                "panyaforge_code_impact",
                "panyaforge_explain_why",
                "panyaforge_run_benchmark",
                "panyaforge_flywheel_run",
                "panyaforge://brain/gaps",
                "panyaforge://brain/workflows",
            ] {
                assert!(
                    instructions.contains(expected),
                    "instructions must mention {expected}: {instructions}"
                );
            }
        }
        assert!(show_calls.is_empty());
    }

    #[test]
    fn test_handle_request_with_auth_blocks_guest_mutating_and_host_level_tools() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        let ro_guest = AuthContext::Guest {
            token_id: "tok-ro".to_string(),
            label: "readonly-guest".to_string(),
            scopes: vec!["alpha".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadOnly,
        };
        let rw_guest = AuthContext::Guest {
            token_id: "tok-rw".to_string(),
            label: "readwrite-guest".to_string(),
            scopes: vec!["alpha".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadWrite,
        };

        // 1. Read-only guest blocked from scoped mutating core tools with -32603
        for (tool, args) in [
            (
                "factory_log",
                json!({ "source": "alpha", "prompt": "hi", "response": "ok" }),
            ),
            (
                "panyaforge_log",
                json!({ "source": "alpha", "prompt": "hi", "response": "ok" }),
            ),
        ] {
            let req = json!({
                "jsonrpc": "2.0",
                "id": format!("ro-{tool}"),
                "method": "tools/call",
                "params": { "name": tool, "arguments": args }
            });
            let res =
                handle_request_with_auth(&paths, &req, &mut opened_once, &mut on_show, &ro_guest)
                    .expect("mutating tool call must reply");
            assert_eq!(
                res["error"]["code"], ERR_INTERNAL_ERROR,
                "read-only guest must get -32603 for {tool}: {res}"
            );
            let msg = res["error"]["message"].as_str().unwrap_or("");
            assert!(
                msg.contains("forbidden: read-only guest token cannot invoke mutating tool"),
                "unexpected message for {tool}: {msg}"
            );
        }

        // 2. ALL guests (read-only AND read-write) blocked from host-level/unscoped tools with -32603,
        //    including status, preprocess, export, local_models, and deploy_plan(save_files=true).
        for (tool, args) in HOST_LEVEL_CORE_TOOLS
            .iter()
            .map(|&t| (t, json!({})))
            .chain(std::iter::once((
                "panyaforge_deploy_plan",
                json!({
                    "engine": "vllm",
                    "model_path": "Qwen/Qwen2.5-7B-Instruct",
                    "save_files": true
                }),
            )))
        {
            for (label, auth) in [("ro", &ro_guest), ("rw", &rw_guest)] {
                let req = json!({
                    "jsonrpc": "2.0",
                    "id": format!("host-{label}-{tool}"),
                    "method": "tools/call",
                    "params": { "name": tool, "arguments": args.clone() }
                });
                let res =
                    handle_request_with_auth(&paths, &req, &mut opened_once, &mut on_show, auth)
                        .expect("host-level tool call must reply");
                assert_eq!(
                    res["error"]["code"], ERR_INTERNAL_ERROR,
                    "{label} guest must get -32603 for host tool {tool}: {res}"
                );
                let msg = res["error"]["message"].as_str().unwrap_or("");
                assert!(
                    msg.contains("forbidden: guest token cannot invoke host-level tool"),
                    "unexpected message for {label} guest on {tool}: {msg}"
                );
            }
        }

        // 2b. Validly scoped guests still retain read-only catalog & non-saving deploy plan access.
        for (tool, args) in [
            ("panyaforge_hf_catalog", json!({})),
            (
                "panyaforge_deploy_plan",
                json!({
                    "engine": "vllm",
                    "model_path": "Qwen/Qwen2.5-7B-Instruct",
                    "save_files": false
                }),
            ),
        ] {
            for (label, auth) in [("ro", &ro_guest), ("rw", &rw_guest)] {
                let req = json!({
                    "jsonrpc": "2.0",
                    "id": format!("ok-{label}-{tool}"),
                    "method": "tools/call",
                    "params": { "name": tool, "arguments": args.clone() }
                });
                let res =
                    handle_request_with_auth(&paths, &req, &mut opened_once, &mut on_show, auth)
                        .expect("allowed read-only core tool must reply");
                assert!(
                    res.get("error").is_none(),
                    "{label} validly scoped guest should access {tool}: {res}"
                );
            }
        }

        // 2c. Empty-scope and blank-scope guests fail closed on EVERY core tool.
        let empty_ro = AuthContext::Guest {
            token_id: "tok-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: crate::brain::tokens::TokenPermission::ReadOnly,
        };
        let blank_rw = AuthContext::Guest {
            token_id: "tok-blank-rw".to_string(),
            label: "blank-rw".to_string(),
            scopes: vec!["   ".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadWrite,
        };
        for (guest_label, auth) in [("empty-ro", &empty_ro), ("blank-rw", &blank_rw)] {
            for (tool, args) in [
                ("panyaforge_search", json!({ "query": "alpha" })),
                ("panyaforge_hf_catalog", json!({})),
                (
                    "panyaforge_deploy_plan",
                    json!({
                        "engine": "vllm",
                        "model_path": "Qwen/Qwen2.5-7B-Instruct",
                        "save_files": false
                    }),
                ),
                (
                    "panyaforge_log",
                    json!({ "source": "alpha", "prompt": "p", "response": "r" }),
                ),
            ] {
                let req = json!({
                    "jsonrpc": "2.0",
                    "id": format!("failclosed-{guest_label}-{tool}"),
                    "method": "tools/call",
                    "params": { "name": tool, "arguments": args }
                });
                let res =
                    handle_request_with_auth(&paths, &req, &mut opened_once, &mut on_show, auth)
                        .expect("empty/blank guest core tool call must reply");
                assert_eq!(
                    res["error"]["code"], ERR_INTERNAL_ERROR,
                    "{guest_label} must get -32603 on {tool}: {res}"
                );
                let msg = res["error"]["message"].as_str().unwrap_or("");
                assert!(
                    msg.to_ascii_lowercase().contains("forbidden"),
                    "{guest_label} must get forbidden error on {tool}: {msg}"
                );
            }
        }

        // 3. Read-write guest may log within allowed scope without invoking host browser callback,
        //    but is rejected for scopes outside its allowlist.
        let allowed_log = json!({
            "jsonrpc": "2.0",
            "id": "rw-log-alpha",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_log",
                "arguments": { "source": "alpha", "prompt": "p", "response": "r" }
            }
        });
        let allowed_res = handle_request_with_auth(
            &paths,
            &allowed_log,
            &mut opened_once,
            &mut on_show,
            &rw_guest,
        )
        .expect("allowed log must reply");
        assert!(
            allowed_res.get("error").is_none(),
            "read-write guest should log within allowed scope: {allowed_res}"
        );

        let forbidden_log = json!({
            "jsonrpc": "2.0",
            "id": "rw-log-beta",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_log",
                "arguments": { "source": "beta", "prompt": "p", "response": "r" }
            }
        });
        let forbidden_res = handle_request_with_auth(
            &paths,
            &forbidden_log,
            &mut opened_once,
            &mut on_show,
            &rw_guest,
        )
        .expect("forbidden log must reply");
        assert_eq!(forbidden_res["error"]["code"], ERR_INTERNAL_ERROR);
        assert!(forbidden_res["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("forbidden scope"));

        assert!(
            show_calls.is_empty(),
            "guest tool calls must never invoke host dashboard callback"
        );
    }

    #[test]
    fn test_handle_request_with_auth_scoped_guest_search_and_local_open_full_access() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        // Seed sessions in two distinct scopes using LocalOpen via handle_request.
        for (id, source, needle) in [
            ("seed-alpha", "alpha", "alpha-needle-777"),
            ("seed-beta", "beta", "beta-needle-888"),
        ] {
            let log_req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {
                    "name": "panyaforge_log",
                    "arguments": {
                        "source": source,
                        "prompt": format!("Question about {needle}"),
                        "response": format!("Answer discussing {needle}")
                    }
                }
            });
            let res = handle_request(&paths, &log_req, &mut opened_once, &mut on_show)
                .expect("seed log must reply");
            assert!(res.get("error").is_none(), "seed log failed: {res}");
        }

        // LocalOpen preserves full access to both scopes and host-level tools.
        let local_show = json!({
            "jsonrpc": "2.0",
            "id": "local-show",
            "method": "tools/call",
            "params": { "name": "factory_show", "arguments": {} }
        });
        let local_show_res = handle_request_with_auth(
            &paths,
            &local_show,
            &mut opened_once,
            &mut on_show,
            &AuthContext::LocalOpen,
        )
        .expect("LocalOpen factory_show must reply");
        assert!(
            local_show_res.get("error").is_none(),
            "LocalOpen factory_show failed: {local_show_res}"
        );

        let local_search_beta = json!({
            "jsonrpc": "2.0",
            "id": "local-search-beta",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_search",
                "arguments": { "query": "beta-needle-888" }
            }
        });
        let local_beta_res = handle_request_with_auth(
            &paths,
            &local_search_beta,
            &mut opened_once,
            &mut on_show,
            &AuthContext::LocalOpen,
        )
        .expect("LocalOpen search must reply");
        assert!(local_beta_res["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .contains("beta-needle-888"));

        // Scoped ReadOnly guest sees only its allowed scope ("alpha") and never triggers on_show.
        let show_count_before_guest = show_calls.len();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);
        let ro_alpha = AuthContext::Guest {
            token_id: "tok-alpha".to_string(),
            label: "alpha-reader".to_string(),
            scopes: vec!["alpha".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadOnly,
        };

        let guest_alpha_req = json!({
            "jsonrpc": "2.0",
            "id": "guest-search-alpha",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_search",
                "arguments": { "query": "alpha-needle-777" }
            }
        });
        let guest_alpha_res = handle_request_with_auth(
            &paths,
            &guest_alpha_req,
            &mut opened_once,
            &mut on_show,
            &ro_alpha,
        )
        .expect("guest alpha search must reply");
        assert!(
            guest_alpha_res.get("error").is_none(),
            "guest alpha search failed: {guest_alpha_res}"
        );
        let alpha_sc = &guest_alpha_res["result"]["structuredContent"];
        assert!(
            alpha_sc["total_hits"].as_u64().unwrap_or(0) >= 1,
            "guest alpha search must find alpha hit: {guest_alpha_res}"
        );
        assert!(guest_alpha_res["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .contains("alpha-needle-777"));

        let guest_beta_req = json!({
            "jsonrpc": "2.0",
            "id": "guest-search-beta",
            "method": "tools/call",
            "params": {
                "name": "factory_search",
                "arguments": { "query": "beta-needle-888" }
            }
        });
        let guest_beta_res = handle_request_with_auth(
            &paths,
            &guest_beta_req,
            &mut opened_once,
            &mut on_show,
            &ro_alpha,
        )
        .expect("guest beta search must reply");
        assert!(
            guest_beta_res.get("error").is_none(),
            "guest beta search failed: {guest_beta_res}"
        );
        assert_eq!(
            guest_beta_res["result"]["structuredContent"]["total_hits"], 0,
            "guest scoped to alpha must not see beta hits: {guest_beta_res}"
        );
        assert!(!guest_beta_res["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .contains("Answer discussing beta-needle-888"));

        // Source filter outside scope returns zero session hits.
        let guest_source_mismatch = json!({
            "jsonrpc": "2.0",
            "id": "guest-search-source-beta",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_search",
                "arguments": { "query": "alpha-needle-777", "source": "beta" }
            }
        });
        let mismatch_res = handle_request_with_auth(
            &paths,
            &guest_source_mismatch,
            &mut opened_once,
            &mut on_show,
            &ro_alpha,
        )
        .expect("guest source-filtered search must reply");
        assert_eq!(
            mismatch_res["result"]["structuredContent"]["sessions"]
                .as_array()
                .map_or(usize::MAX, Vec::len),
            0,
            "source=beta filter must exclude alpha sessions: {mismatch_res}"
        );

        assert_eq!(
            show_calls.len(),
            show_count_before_guest,
            "scoped guest search must not invoke host dashboard callback"
        );
    }

    #[test]
    fn test_phase38_mcp_jsonrpc_redacts_secrets_and_blocks_empty_scope_guest() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let mut opened_once = false;
        let mut show_calls = Vec::new();
        let mut on_show = |open| dummy_show(&paths, &mut show_calls, open);

        let openai_key = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let gh_token = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
        let aws_key = concat!("AK", "IAIOSFODNN7EXAMPLE");
        let stripe_key = concat!("sk_", "live_AbCdEfGh1234567890");

        // Seed a pinned memory so prompt blocking proves no private content leaks.
        let seed_req = json!({
            "jsonrpc": "2.0",
            "id": "p38-seed",
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_remember",
                "arguments": {
                    "content": "Confidential alpha deployment runbook marker-p38-secret",
                    "title": "Alpha Secret Runbook",
                    "kind": "decision",
                    "namespace": "alpha",
                    "pinned": true
                }
            }
        });
        let seed_res = handle_request(&paths, &seed_req, &mut opened_once, &mut on_show)
            .expect("seed remember must reply");
        assert!(seed_res.get("error").is_none(), "seed failed: {seed_res}");

        let rw_alpha_guest = AuthContext::Guest {
            token_id: "tok-rw-alpha".to_string(),
            label: "rw-alpha".to_string(),
            scopes: vec!["alpha".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadWrite,
        };

        // 1. Secret redaction across NotFound (-32601), InvalidOrRun (-32602), and Forbidden (-32603).
        let secret_cases: [(&str, Value, &AuthContext, i64, &str); 8] = [
            (
                "unknown_method",
                json!({
                    "jsonrpc": "2.0",
                    "id": "sec-method",
                    "method": format!("bogus/{openai_key}")
                }),
                &AuthContext::LocalOpen,
                ERR_METHOD_NOT_FOUND,
                openai_key,
            ),
            (
                "unknown_tool",
                json!({
                    "jsonrpc": "2.0",
                    "id": "sec-tool",
                    "method": "tools/call",
                    "params": {
                        "name": format!("unknown-{gh_token}"),
                        "arguments": {}
                    }
                }),
                &AuthContext::LocalOpen,
                ERR_METHOD_NOT_FOUND,
                gh_token,
            ),
            (
                "bad_deploy_engine",
                json!({
                    "jsonrpc": "2.0",
                    "id": "sec-engine",
                    "method": "tools/call",
                    "params": {
                        "name": "panyaforge_deploy_plan",
                        "arguments": {
                            "engine": format!("bad-{aws_key}"),
                            "model_path": "Qwen/Qwen2.5-7B-Instruct"
                        }
                    }
                }),
                &AuthContext::LocalOpen,
                ERR_INVALID_PARAMS,
                aws_key,
            ),
            (
                "bad_export_paradigm",
                json!({
                    "jsonrpc": "2.0",
                    "id": "sec-paradigm",
                    "method": "tools/call",
                    "params": {
                        "name": "panyaforge_export",
                        "arguments": { "paradigm": openai_key }
                    }
                }),
                &AuthContext::LocalOpen,
                ERR_INVALID_PARAMS,
                openai_key,
            ),
            (
                "bad_resource_uri",
                json!({
                    "jsonrpc": "2.0",
                    "id": "sec-uri",
                    "method": "resources/read",
                    "params": { "uri": format!("panyaforge://brain/missing/{stripe_key}") }
                }),
                &AuthContext::LocalOpen,
                ERR_INVALID_PARAMS,
                stripe_key,
            ),
            (
                "bad_prompt_name",
                json!({
                    "jsonrpc": "2.0",
                    "id": "sec-prompt",
                    "method": "prompts/get",
                    "params": {
                        "name": format!("missing-{gh_token}"),
                        "arguments": {}
                    }
                }),
                &AuthContext::LocalOpen,
                ERR_INVALID_PARAMS,
                gh_token,
            ),
            (
                "forbidden_log_source",
                json!({
                    "jsonrpc": "2.0",
                    "id": "sec-log-scope",
                    "method": "tools/call",
                    "params": {
                        "name": "panyaforge_log",
                        "arguments": {
                            "source": openai_key,
                            "prompt": "hi",
                            "response": "ok"
                        }
                    }
                }),
                &rw_alpha_guest,
                ERR_INTERNAL_ERROR,
                openai_key,
            ),
            (
                "forbidden_prompt_namespace",
                json!({
                    "jsonrpc": "2.0",
                    "id": "sec-prompt-ns",
                    "method": "prompts/get",
                    "params": {
                        "name": "second-brain-briefing",
                        "arguments": { "namespace": stripe_key }
                    }
                }),
                &rw_alpha_guest,
                ERR_INTERNAL_ERROR,
                stripe_key,
            ),
        ];

        for (label, req, auth, expected_code, raw_secret) in secret_cases {
            let res = handle_request_with_auth(&paths, &req, &mut opened_once, &mut on_show, auth)
                .unwrap_or_else(|| panic!("case '{label}' must reply"));
            assert!(
                res.get("result").is_none(),
                "case '{label}' must return an error, got: {res}"
            );
            assert_eq!(
                res["error"]["code"], expected_code,
                "case '{label}' unexpected error code: {res}"
            );
            let msg = res["error"]["message"]
                .as_str()
                .expect("error message must be string");
            assert!(
                !msg.contains(raw_secret),
                "case '{label}' echoed raw secret in JSON-RPC error: {msg}"
            );
            assert!(
                msg.contains("[REDACTED]"),
                "case '{label}' expected [REDACTED] marker in error message: {msg}"
            );
        }

        // 2. Empty-scope and blank-scope Guest AuthContexts are blocked cleanly on prompts/get.
        let empty_guest = AuthContext::Guest {
            token_id: "tok-empty".to_string(),
            label: "empty-guest".to_string(),
            scopes: vec![],
            permission: crate::brain::tokens::TokenPermission::ReadOnly,
        };
        let blank_guest = AuthContext::Guest {
            token_id: "tok-blank".to_string(),
            label: "blank-guest".to_string(),
            scopes: vec!["   ".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadWrite,
        };

        for (guest_label, guest_auth) in [("empty", &empty_guest), ("blank", &blank_guest)] {
            for prompt_name in ["second-brain-briefing", "close-feedback-flywheel"] {
                let req = json!({
                    "jsonrpc": "2.0",
                    "id": format!("guest-{guest_label}-{prompt_name}"),
                    "method": "prompts/get",
                    "params": {
                        "name": prompt_name,
                        "arguments": {}
                    }
                });
                let res = handle_request_with_auth(
                    &paths,
                    &req,
                    &mut opened_once,
                    &mut on_show,
                    guest_auth,
                )
                .expect("prompts/get must reply");
                assert!(
                    res.get("result").is_none(),
                    "{guest_label} guest must not receive prompt result for {prompt_name}: {res}"
                );
                assert_eq!(
                    res["error"]["code"], ERR_INTERNAL_ERROR,
                    "{guest_label} guest must receive -32603 forbidden error for {prompt_name}: {res}"
                );
                let msg = res["error"]["message"].as_str().unwrap_or("");
                assert!(
                    msg.to_ascii_lowercase().contains("forbidden"),
                    "{guest_label} guest error must mention forbidden for {prompt_name}: {msg}"
                );
                assert!(
                    !res.to_string().contains("marker-p38-secret"),
                    "{guest_label} guest response must not leak private memory: {res}"
                );
            }
        }

        // Valid scoped guest succeeds for in-scope namespace and is blocked for out-of-scope.
        let allowed_prompt = json!({
            "jsonrpc": "2.0",
            "id": "guest-alpha-ok",
            "method": "prompts/get",
            "params": {
                "name": "second-brain-briefing",
                "arguments": { "namespace": "alpha", "lang": "en" }
            }
        });
        let allowed_res = handle_request_with_auth(
            &paths,
            &allowed_prompt,
            &mut opened_once,
            &mut on_show,
            &rw_alpha_guest,
        )
        .expect("in-scope guest prompts/get must reply");
        assert!(
            allowed_res.get("error").is_none(),
            "in-scope guest prompts/get should succeed: {allowed_res}"
        );

        // 3. Oversized JSON-RPC line (> MAX_MCP_LINE_BYTES) is drained safely with -32700 error,
        //    never echoes secrets, and preserves stream framing for subsequent requests.
        let mut input = Vec::with_capacity(MAX_MCP_LINE_BYTES + 2048);
        input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"");
        input.extend_from_slice(openai_key.as_bytes());
        input.resize(MAX_MCP_LINE_BYTES + 1024, b'a');
        input.push(b'\n');
        input.extend_from_slice(
            br#"{"jsonrpc":"2.0","id":"after-oversized","method":"ping"}"#,
        );
        input.push(b'\n');

        let mut output = Vec::new();
        run_mcp_io(&paths, Cursor::new(input.as_slice()), &mut output, |_| {
            Ok("panyaforge page: index.html".to_string())
        })
        .unwrap();

        let out_str = String::from_utf8(output).unwrap();
        let replies: Vec<Value> = out_str
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(
            replies.len(),
            2,
            "expected oversized parse error + subsequent ping reply, got: {out_str}"
        );
        assert_eq!(replies[0]["jsonrpc"], "2.0");
        assert_eq!(replies[0]["id"], Value::Null);
        assert_eq!(replies[0]["error"]["code"], ERR_PARSE_ERROR);
        let over_msg = replies[0]["error"]["message"].as_str().unwrap_or("");
        assert!(
            over_msg.contains("exceeds maximum size"),
            "unexpected oversized line error message: {over_msg}"
        );
        assert!(
            !over_msg.contains(openai_key),
            "oversized line error must not echo raw secret: {over_msg}"
        );
        assert_eq!(replies[1]["id"], "after-oversized");
        assert_eq!(replies[1]["result"], json!({}));
    }
}
