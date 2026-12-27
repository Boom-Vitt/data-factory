//! End-to-end integration tests for PanyaForge Universal Second Brain MCP server:
//! 1. Full stdio MCP JSON-RPC 2.0 spec (60 tools, 27 static resources + 5 URI templates,
//!    19 pre-hydrated prompts, and end-to-end stateful Second Brain / Hybrid RAG / GraphRAG / Bridge workflow).
//! 2. Streamable HTTP MCP transport (`/mcp`, `/mcp/info`, CORS origin checks, SSE content negotiation,
//!    `Mcp-Session-Id` lifecycle, live SSE broadcasts, session teardown, and telemetry counters).
//! 3. Universal 12-client MCP configuration generator and safe file-based installers for
//!    Cursor, Windsurf, Zed, and OpenCode inside isolated fake home directories.

use panyaforge::config::StorePaths;
use panyaforge::install::{generate_mcp_client_configs, install_extended_mcp_clients_in_home};
use panyaforge::mcp;
use panyaforge::mcp_http::{
    mcp_router, McpHttpState, MCP_PROTOCOL_VERSION_HEADER, MCP_SESSION_ID_HEADER,
};
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Duration;
use tempfile::{tempdir, TempDir};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

fn rpc_ok(paths: &StorePaths, opened_once: &mut bool, id: u64, method: &str, params: Value) -> Value {
    let mut on_show = |_open: bool| -> anyhow::Result<String> { Ok(String::new()) };
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params
    });
    let reply = mcp::handle_request(paths, &req, opened_once, &mut on_show)
        .unwrap_or_else(|| panic!("expected JSON-RPC response for method '{method}'"));
    assert_eq!(reply["jsonrpc"], "2.0");
    assert_eq!(reply["id"], id);
    assert!(
        reply.get("error").is_none(),
        "unexpected JSON-RPC error for method '{method}': {reply}"
    );
    reply["result"].clone()
}

fn call_tool_structured(
    paths: &StorePaths,
    opened_once: &mut bool,
    id: u64,
    tool_name: &str,
    arguments: Value,
) -> Value {
    let result = rpc_ok(
        paths,
        opened_once,
        id,
        "tools/call",
        json!({
            "name": tool_name,
            "arguments": arguments
        }),
    );
    let text = result["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("tool '{tool_name}' missing text content: {result}"));
    assert!(
        !text.is_empty(),
        "tool '{tool_name}' returned empty text content"
    );
    let structured = result
        .get("structuredContent")
        .unwrap_or_else(|| panic!("tool '{tool_name}' missing structuredContent: {result}"));
    assert!(
        !structured.is_null(),
        "tool '{tool_name}' structuredContent must not be null"
    );
    structured.clone()
}

fn read_resource_ok(paths: &StorePaths, opened_once: &mut bool, id: u64, uri: &str) -> (String, String) {
    let result = rpc_ok(
        paths,
        opened_once,
        id,
        "resources/read",
        json!({ "uri": uri }),
    );
    let contents = result["contents"]
        .as_array()
        .unwrap_or_else(|| panic!("resources/read for '{uri}' missing contents array: {result}"));
    assert_eq!(
        contents.len(),
        1,
        "expected single content item for resource '{uri}'"
    );
    assert_eq!(contents[0]["uri"], uri);
    let mime = contents[0]["mimeType"]
        .as_str()
        .unwrap_or_else(|| panic!("resource '{uri}' missing mimeType"))
        .to_string();
    let text = contents[0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("resource '{uri}' missing text"))
        .to_string();
    assert!(!text.is_empty(), "resource '{uri}' text must not be empty");
    (mime, text)
}

fn percent_encode_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

fn extract_sse_data_json(raw_sse: &str) -> Value {
    let data_line = raw_sse
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap_or_else(|| panic!("missing 'data: ' line in SSE response:\n{raw_sse}"));
    serde_json::from_str(data_line)
        .unwrap_or_else(|err| panic!("failed to parse SSE JSON payload ({err}): {data_line}"))
}

fn build_feedback_log_args(
    schema: Option<&Value>,
    first_chunk_id: &str,
    second_chunk_id: Option<&str>,
    first_doc_id: &str,
) -> Value {
    const THAI_EN_QUERY: &str =
        "How does PanyaForge combine Hybrid RAG and GraphRAG in Rust? (สถาปัตยกรรม PanyaForge)";
    const THAI_EN_CORRECTION: &str = "PanyaForge fuses BM25F + Vector RRF Hybrid RAG with Knowledge Graph GraphRAG in pure Rust over Axum Streamable HTTP MCP (สถาปัตยกรรม PanyaForge รองรับภาษาไทยและภาษาอังกฤษแบบ Local-First).";
    const WRONG_ANSWER: &str =
        "PanyaForge only runs cloud keyword search without local GraphRAG.";

    let mut args = Map::new();
    args.insert("action".to_string(), json!("log"));

    let Some(props) = schema
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object)
    else {
        args.insert("query".to_string(), json!(THAI_EN_QUERY));
        args.insert("kind".to_string(), json!("correction"));
        args.insert("correction".to_string(), json!(THAI_EN_CORRECTION));
        args.insert("scope".to_string(), json!("alpha"));
        return Value::Object(args);
    };

    for (key, prop_schema) in props {
        if key == "action" {
            continue;
        }
        let prop_type = prop_schema
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("");
        let item_type = prop_schema
            .get("items")
            .and_then(|items| items.get("type"))
            .and_then(Value::as_str);
        let is_string_array = prop_type == "array" && matches!(item_type, None | Some("string"));

        match key.as_str() {
            "query" | "prompt" | "question" if prop_type == "string" => {
                args.insert(key.clone(), json!(THAI_EN_QUERY));
            }
            "kind" | "feedback_kind" | "feedback_type" | "signal" | "verdict"
                if prop_type == "string" =>
            {
                let chosen_kind = prop_schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .and_then(|variants| {
                        variants
                            .iter()
                            .filter_map(Value::as_str)
                            .find(|v| v.to_ascii_lowercase().contains("correct"))
                            .or_else(|| {
                                variants.iter().filter_map(Value::as_str).find(|v| {
                                    let lower = v.to_ascii_lowercase();
                                    lower.contains("neg")
                                        || lower.contains("wrong")
                                        || lower.contains("down")
                                })
                            })
                            .or_else(|| variants.first().and_then(Value::as_str))
                    })
                    .unwrap_or("correction");
                args.insert(key.clone(), json!(chosen_kind));
            }
            "correction"
            | "correct_answer"
            | "corrected_answer"
            | "expected_answer"
            | "expected_response"
            | "user_correction"
            | "correction_text"
            | "correction_note"
            | "chosen"
            | "chosen_answer"
            | "chosen_response"
            | "gold_answer"
            | "preferred_answer"
            | "note"
            | "notes"
            | "reason"
            | "comment"
            | "feedback"
                if prop_type == "string" =>
            {
                args.insert(key.clone(), json!(THAI_EN_CORRECTION));
            }
            "wrong_answer"
            | "incorrect_answer"
            | "bad_answer"
            | "rejected"
            | "rejected_answer"
            | "rejected_response"
            | "original_answer"
            | "original_response"
            | "actual_answer"
            | "model_answer"
            | "model_response"
            | "assistant_answer"
            | "assistant_response"
            | "retrieved_answer"
            | "given_answer"
            | "response"
            | "answer"
                if prop_type == "string" =>
            {
                args.insert(key.clone(), json!(WRONG_ANSWER));
            }
            "scope" | "namespace" if prop_type == "string" => {
                args.insert(key.clone(), json!("alpha"));
            }
            "source_agent" | "agent" | "source" if prop_type == "string" => {
                let chosen_source = prop_schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .and_then(|variants| {
                        variants
                            .iter()
                            .filter_map(Value::as_str)
                            .find(|v| {
                                v.eq_ignore_ascii_case("mcp")
                                    || v.eq_ignore_ascii_case("claude-code")
                            })
                            .or_else(|| variants.first().and_then(Value::as_str))
                    })
                    .unwrap_or("claude-code");
                args.insert(key.clone(), json!(chosen_source));
            }
            "mode" | "retrieval_mode" if prop_type == "string" => {
                let chosen_mode = prop_schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .and_then(|variants| {
                        variants
                            .iter()
                            .filter_map(Value::as_str)
                            .find(|v| v.eq_ignore_ascii_case("hybrid"))
                            .or_else(|| variants.first().and_then(Value::as_str))
                    })
                    .unwrap_or("hybrid");
                args.insert(key.clone(), json!(chosen_mode));
            }
            "retrieved_chunk_ids" | "cited_chunk_ids" | "chunk_ids" => {
                if is_string_array {
                    let mut ids = vec![first_chunk_id];
                    if let Some(second) = second_chunk_id {
                        ids.push(second);
                    }
                    args.insert(key.clone(), json!(ids));
                } else if prop_type == "string" {
                    args.insert(key.clone(), json!(first_chunk_id));
                }
            }
            "positive_chunk_ids"
            | "good_chunk_ids"
            | "relevant_chunk_ids"
            | "expected_chunk_ids"
            | "chosen_chunk_ids"
            | "helpful_chunk_ids" => {
                if is_string_array {
                    args.insert(key.clone(), json!([first_chunk_id]));
                } else if prop_type == "string" {
                    args.insert(key.clone(), json!(first_chunk_id));
                }
            }
            "positive_chunk_id"
            | "good_chunk_id"
            | "relevant_chunk_id"
            | "expected_chunk_id"
            | "chosen_chunk_id"
            | "chunk_id"
                if prop_type == "string" =>
            {
                args.insert(key.clone(), json!(first_chunk_id));
            }
            "negative_chunk_ids"
            | "bad_chunk_ids"
            | "irrelevant_chunk_ids"
            | "wrong_chunk_ids"
            | "rejected_chunk_ids"
            | "hard_negative_chunk_ids" => {
                if let Some(second) = second_chunk_id {
                    if is_string_array {
                        args.insert(key.clone(), json!([second]));
                    } else if prop_type == "string" {
                        args.insert(key.clone(), json!(second));
                    }
                }
            }
            "negative_chunk_id"
            | "bad_chunk_id"
            | "irrelevant_chunk_id"
            | "wrong_chunk_id"
            | "rejected_chunk_id"
                if prop_type == "string" =>
            {
                if let Some(second) = second_chunk_id {
                    args.insert(key.clone(), json!(second));
                }
            }
            "doc_id" | "document_id" if prop_type == "string" => {
                args.insert(key.clone(), json!(first_doc_id));
            }
            "doc_ids" | "document_ids" if is_string_array => {
                args.insert(key.clone(), json!([first_doc_id]));
            }
            _ => {}
        }
    }

    if let Some(required) = schema
        .and_then(|s| s.get("required"))
        .and_then(Value::as_array)
    {
        for req_key in required.iter().filter_map(Value::as_str) {
            if args.contains_key(req_key) {
                continue;
            }
            if let Some(prop_schema) = props.get(req_key) {
                match prop_schema.get("type").and_then(Value::as_str) {
                    Some("string") => {
                        let val = prop_schema
                            .get("enum")
                            .and_then(Value::as_array)
                            .and_then(|v| v.first())
                            .and_then(Value::as_str)
                            .unwrap_or(THAI_EN_CORRECTION);
                        args.insert(req_key.to_string(), json!(val));
                    }
                    Some("array") => {
                        args.insert(req_key.to_string(), json!([first_chunk_id]));
                    }
                    _ => {}
                }
            }
        }
    }

    Value::Object(args)
}

fn build_verify_answer_args(schema: Option<&Value>) -> Value {
    const GROUNDED_ANSWER: &str = "PanyaForge uses pure Rust and Axum to serve Hybrid RAG and GraphRAG over Streamable HTTP MCP [1]. Hybrid RAG fuses BM25F lexical search with dense vector embeddings using Reciprocal Rank Fusion [1].";
    const EVIDENCE_TEXT: &str = "PanyaForge uses pure Rust and Axum to serve Hybrid RAG and GraphRAG over Streamable HTTP MCP. Hybrid RAG fuses BM25F lexical search with dense vector embeddings using Reciprocal Rank Fusion.";
    const EVIDENCE_SOURCE: &str = "panyaforge_architecture.md";
    const EVIDENCE_TITLE: &str = "PanyaForge Architecture";
    const SAMPLE_QUERY: &str = "How does PanyaForge serve Hybrid RAG and GraphRAG?";

    let passage_item_schema = schema
        .and_then(|s| s.get("properties"))
        .and_then(|p| p.get("passages"))
        .and_then(|p| p.get("items"));

    let passage_val = if passage_item_schema
        .and_then(|i| i.get("type"))
        .and_then(Value::as_str)
        == Some("string")
    {
        json!(EVIDENCE_TEXT)
    } else if let Some(item_props) = passage_item_schema
        .and_then(|i| i.get("properties"))
        .and_then(Value::as_object)
    {
        let mut obj = Map::new();
        for (key, prop_schema) in item_props {
            let allows_string = match prop_schema.get("type") {
                None => true,
                Some(Value::String(t)) => t == "string",
                Some(Value::Array(arr)) => arr.iter().any(|v| v.as_str() == Some("string")),
                _ => false,
            };
            let allows_number = match prop_schema.get("type") {
                Some(Value::String(t)) => matches!(t.as_str(), "number" | "integer"),
                Some(Value::Array(arr)) => arr
                    .iter()
                    .any(|v| matches!(v.as_str(), Some("number" | "integer"))),
                _ => false,
            };
            match key.as_str() {
                "id" | "chunk_id" | "passage_id" | "citation_id" if allows_string => {
                    obj.insert(key.clone(), json!("1"));
                }
                "text" | "content" | "body" | "excerpt" if allows_string => {
                    obj.insert(key.clone(), json!(EVIDENCE_TEXT));
                }
                "source" | "source_path" | "doc_id" | "document_id" if allows_string => {
                    obj.insert(key.clone(), json!(EVIDENCE_SOURCE));
                }
                "title" if allows_string => {
                    obj.insert(key.clone(), json!(EVIDENCE_TITLE));
                }
                "score" if allows_number => {
                    obj.insert(key.clone(), json!(1.0));
                }
                _ => {}
            }
        }
        if obj.is_empty() {
            json!({
                "id": "1",
                "text": EVIDENCE_TEXT,
                "source": EVIDENCE_SOURCE,
                "title": EVIDENCE_TITLE
            })
        } else {
            Value::Object(obj)
        }
    } else {
        json!({
            "id": "1",
            "text": EVIDENCE_TEXT,
            "source": EVIDENCE_SOURCE,
            "title": EVIDENCE_TITLE
        })
    };

    let mut args = Map::new();
    args.insert("answer".to_string(), json!(GROUNDED_ANSWER));
    args.insert("passages".to_string(), json!([passage_val]));

    if let Some(props) = schema
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object)
    {
        if props.contains_key("query") {
            args.insert("query".to_string(), json!(SAMPLE_QUERY));
        }
        if let Some(required) = schema
            .and_then(|s| s.get("required"))
            .and_then(Value::as_array)
        {
            for req_key in required.iter().filter_map(Value::as_str) {
                if args.contains_key(req_key) {
                    continue;
                }
                if let Some(prop_schema) = props
                    .get(req_key)
                    .filter(|ps| ps.get("type").and_then(Value::as_str) == Some("string"))
                {
                    let val = prop_schema
                        .get("enum")
                        .and_then(Value::as_array)
                        .and_then(|v| v.first())
                        .and_then(Value::as_str)
                        .unwrap_or("alpha");
                    args.insert(req_key.to_string(), json!(val));
                }
            }
        }
    }

    Value::Object(args)
}

#[test]
fn e2e_mcp_stdio_full_spec_60_tools_27_resources_19_prompts() {
    let tmp = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure store directories");

    let mut opened_once = false;
    let mut next_id = 1u64;
    let mut alloc_id = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Notifications (no id) must return None.
    let mut on_show = |_open: bool| -> anyhow::Result<String> { Ok(String::new()) };
    assert!(mcp::handle_request(
        &paths,
        &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        &mut opened_once,
        &mut on_show,
    )
    .is_none());

    // 1. Initialize handshake (2025-03-26).
    let init = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "initialize",
        json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "panyaforge-integration-test", "version": "1.0.0" }
        }),
    );
    assert_eq!(init["protocolVersion"], "2025-03-26");
    assert_eq!(init["serverInfo"]["name"], "panyaforge");
    assert!(init["capabilities"]["tools"].is_object());
    assert!(init["capabilities"]["resources"].is_object());
    assert!(init["capabilities"]["prompts"].is_object());
    let init_instructions = init["instructions"]
        .as_str()
        .expect("initialize result must include instructions string");
    assert!(
        !init_instructions.trim().is_empty(),
        "initialize instructions must not be empty"
    );
    for capability in [
        "panyaforge_verify_answer",
        "panyaforge_budget_pack",
        "panyaforge_sync_bundle",
        "panyaforge_code_impact",
        "panyaforge_run_benchmark",
    ] {
        assert!(
            init_instructions.contains(capability),
            "initialize instructions must mention '{capability}': {init_instructions}"
        );
    }

    // 2. Verify tools/list advertises exactly 62 unique, schema-valid tools.
    let tools_res = rpc_ok(&paths, &mut opened_once, alloc_id(), "tools/list", json!({}));
    let tools = tools_res["tools"]
        .as_array()
        .expect("tools/list must return tools array");
    assert_eq!(tools.len(), 62, "expected exactly 62 MCP tools");

    let mut tool_names = HashSet::with_capacity(tools.len());
    let mut watch_sync_uses_singular_path = false;
    let mut feedback_log_schema: Option<Value> = None;
    let mut verify_answer_schema: Option<Value> = None;
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name string");
        assert!(tool_names.insert(name), "duplicate tool name: {name}");
        assert!(
            !tool["description"]
                .as_str()
                .expect("tool description string")
                .trim()
                .is_empty(),
            "tool '{name}' must have a non-empty description"
        );
        assert_eq!(
            tool["inputSchema"]["type"], "object",
            "tool '{name}' inputSchema.type must be object"
        );
        if name == "panyaforge_brain_watch_sync" {
            watch_sync_uses_singular_path = tool["inputSchema"]["properties"]
                .as_object()
                .is_some_and(|props| props.contains_key("path") && !props.contains_key("paths"));
        }
        if name == "panyaforge_feedback_log" {
            feedback_log_schema = Some(tool["inputSchema"].clone());
        }
        if name == "panyaforge_verify_answer" {
            verify_answer_schema = Some(tool["inputSchema"].clone());
        }
    }
    for required_tool in [
        "panyaforge_log",
        "factory_log",
        "panyaforge_brain_remember",
        "panyaforge_brain_remember_batch",
        "panyaforge_brain_update",
        "panyaforge_brain_ingest",
        "panyaforge_brain_start",
        "panyaforge_brain_learn",
        "panyaforge_brain_review",
        "panyaforge_brain_verify_quote",
        "panyaforge_brain_exclude",
        "panyaforge_token_manage",
        "panyaforge_corpus_catalog",
        "panyaforge_corpus_license_check",
        "panyaforge_blackboard_post",
        "panyaforge_blackboard_read",
        "panyaforge_brain_watch_sync",
        "panyaforge_rag_query",
        "panyaforge_rag_agentic",
        "panyaforge_raptor_query",
        "panyaforge_rag_pack",
        "panyaforge_rag_similar",
        "panyaforge_graph_build",
        "panyaforge_graph_query",
        "panyaforge_graph_bridges",
        "panyaforge_graph_time_travel",
        "panyaforge_brain_consolidate",
        "panyaforge_brain_skills",
        "panyaforge_code_impact",
        "panyaforge_explain_why",
        "panyaforge_feedback_log",
        "panyaforge_flywheel_run",
        "panyaforge_run_benchmark",
        "panyaforge_sync_bundle",
        "panyaforge_budget_pack",
        "panyaforge_verify_answer",
        "panyaforge_unified_search",
        "panyaforge_bridge_export_dataset",
        "panyaforge_bridge_compare_modes",
        "panyaforge_brain_forget",
        "panyaforge_prospective_prefetch",
    ] {
        assert!(
            tool_names.contains(required_tool),
            "missing expected tool '{required_tool}'"
        );
    }

    // 3. Verify resources/list (31 static) and resources/templates/list (5 dynamic).
    let res_list = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "resources/list",
        json!({}),
    );
    let static_resources = res_list["resources"]
        .as_array()
        .expect("resources/list must return resources array");
    assert_eq!(
        static_resources.len(),
        31,
        "expected exactly 31 static MCP resources"
    );
    let static_uris: Vec<&str> = static_resources
        .iter()
        .map(|r| r["uri"].as_str().expect("resource uri string"))
        .collect();
    let static_uri_set: HashSet<&str> = static_uris.iter().copied().collect();
    assert_eq!(
        static_uri_set.len(),
        31,
        "static resource URIs must be unique"
    );
    for required_resource in [
        "panyaforge://brain/start",
        "panyaforge://brain/drafts",
        "panyaforge://brain/blackboard",
        "panyaforge://brain/contradictions",
        "panyaforge://brain/skills",
        "panyaforge://brain/raptor/summary",
        "panyaforge://brain/decisions",
        "panyaforge://brain/flywheel/ledger",
        "panyaforge://brain/benchmark/latest",
        "panyaforge://brain/budget/profiles",
        "panyaforge://brain/code/hotspots",
        "panyaforge://brain/guardrails/rules",
        "panyaforge://brain/workflows",
        "panyaforge://brain/gaps",
        "panyaforge://brain/graph/predicted-links",
        "panyaforge://brain/graph/plasticity",
        "panyaforge://brain/rag/prospective-readiness",
        "panyaforge://corpus/catalog",
    ] {
        assert!(
            static_uri_set.contains(required_resource),
            "missing expected static resource '{required_resource}'"
        );
    }

    let tmpl_list = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "resources/templates/list",
        json!({}),
    );
    let templates = tmpl_list["resourceTemplates"]
        .as_array()
        .expect("resources/templates/list must return resourceTemplates array");
    assert_eq!(
        templates.len(),
        5,
        "expected exactly 5 dynamic MCP resource templates"
    );
    let template_uris: HashSet<&str> = templates
        .iter()
        .map(|t| t["uriTemplate"].as_str().expect("uriTemplate string"))
        .collect();
    for expected_tmpl in [
        "panyaforge://brain/memories/{namespace}",
        "panyaforge://brain/entity/{key}",
        "panyaforge://brain/document/{id}",
        "panyaforge://brain/community/{id}",
        "panyaforge://brain/similar/{chunk_id}",
    ] {
        assert!(
            template_uris.contains(expected_tmpl),
            "missing resource template '{expected_tmpl}'"
        );
    }

    // 4. Verify prompts/list advertises all 19 workflow prompts.
    let prompts_res = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/list",
        json!({}),
    );
    let prompts = prompts_res["prompts"]
        .as_array()
        .expect("prompts/list must return prompts array");
    assert_eq!(prompts.len(), 19, "expected exactly 19 MCP prompts");
    let prompt_names: HashSet<&str> = prompts
        .iter()
        .map(|p| p["name"].as_str().expect("prompt name string"))
        .collect();
    let close_flywheel_required_args: Vec<String> = prompts
        .iter()
        .find(|p| p["name"].as_str() == Some("close-feedback-flywheel"))
        .and_then(|p| p["arguments"].as_array())
        .map(|args| {
            args.iter()
                .filter(|arg| arg["required"].as_bool() == Some(true))
                .filter_map(|arg| arg["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let benchmark_prompt_required_args: Vec<String> = prompts
        .iter()
        .find(|p| p["name"].as_str() == Some("benchmark-beyond-paper"))
        .and_then(|p| p["arguments"].as_array())
        .map(|args| {
            args.iter()
                .filter(|arg| arg["required"].as_bool() == Some(true))
                .filter_map(|arg| arg["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let sync_bundle_prompt_required_args: Vec<String> = prompts
        .iter()
        .find(|p| p["name"].as_str() == Some("sync-brain-bundle"))
        .and_then(|p| p["arguments"].as_array())
        .map(|args| {
            args.iter()
                .filter(|arg| arg["required"].as_bool() == Some(true))
                .filter_map(|arg| arg["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let pr_change_risk_prompt_required_args: Vec<String> = prompts
        .iter()
        .find(|p| p["name"].as_str() == Some("pr-change-risk-and-tests"))
        .and_then(|p| p["arguments"].as_array())
        .map(|args| {
            args.iter()
                .filter(|arg| arg["required"].as_bool() == Some(true))
                .filter_map(|arg| arg["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let verify_claims_prompt_required_args: Vec<String> = prompts
        .iter()
        .find(|p| p["name"].as_str() == Some("verify-claims-and-citations"))
        .and_then(|p| p["arguments"].as_array())
        .map(|args| {
            args.iter()
                .filter(|arg| arg["required"].as_bool() == Some(true))
                .filter_map(|arg| arg["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let close_gaps_prompt_required_args: Vec<String> = prompts
        .iter()
        .find(|p| p["name"].as_str() == Some("close-knowledge-gaps"))
        .and_then(|p| p["arguments"].as_array())
        .map(|args| {
            args.iter()
                .filter(|arg| arg["required"].as_bool() == Some(true))
                .filter_map(|arg| arg["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    for expected_prompt in [
        "second-brain-briefing",
        "graphrag-deep-dive",
        "rag-grounded-answer",
        "finetune-from-brain",
        "project-handoff",
        "daily-second-brain-digest",
        "debug-with-brain",
        "obsidian-knowledge-synthesis",
        "session-start-briefing",
        "review-learned-rules",
        "resolve-belief-contradictions",
        "sleep-consolidation-review",
        "pre-edit-blast-radius",
        "close-feedback-flywheel",
        "benchmark-beyond-paper",
        "sync-brain-bundle",
        "pr-change-risk-and-tests",
        "verify-claims-and-citations",
        "close-knowledge-gaps",
    ] {
        assert!(
            prompt_names.contains(expected_prompt),
            "missing prompt '{expected_prompt}'"
        );
    }

    // Seed a local session and small Obsidian-style vault so ingest, RAG, GraphRAG,
    // unified_search, and dataset synthesis all operate over realistic Thai+English content.
    let _log_res = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "tools/call",
        json!({
            "name": "panyaforge_log",
            "arguments": {
                "source": "claude-code",
                "prompt": "How does PanyaForge combine Hybrid RAG and GraphRAG in Rust?",
                "response": "PanyaForge runs pure-Rust BM25F + Vector RRF Hybrid RAG together with Knowledge Graph GraphRAG served via Axum Streamable HTTP MCP."
            }
        }),
    );

    let vault_dir = tmp.path().join("vault");
    fs::create_dir_all(&vault_dir).expect("create vault dir");
    fs::write(
        vault_dir.join("panyaforge_architecture.md"),
        "# PanyaForge Second Brain Architecture\n\n\
         [[PanyaForge]] uses [[Rust]] and [[Axum]] to serve [[Hybrid RAG]] and [[GraphRAG]] over MCP.\n\
         [[Hybrid RAG]] fuses BM25F lexical search with dense vector embeddings using Reciprocal Rank Fusion.\n\
         [[GraphRAG]] connects [[PanyaForge]] entities to [[Axum]] handlers and [[Obsidian]] knowledge notes.\n\
         สถาปัตยกรรม PanyaForge รองรับภาษาไทยและภาษาอังกฤษแบบ Local-First โดยไม่ต้องพึ่งคลาวด์\n",
    )
    .expect("write architecture note");
    fs::write(
        vault_dir.join("mcp_transport_notes.md"),
        "# Streamable HTTP MCP and Serving Notes\n\n\
         [[Axum]] exposes `/mcp` for [[Claude Code]], [[Codex]], [[Cursor]], and [[Zed]].\n\
         [[GraphRAG]] builds communities across [[Rust]], [[Axum]], [[Obsidian]], and [[vLLM]] serving plans.\n\
         When local serving hits `ECONNREFUSED 127.0.0.1:7777`, restart `panyaforge serve` and check `/mcp/info`.\n",
    )
    .expect("write transport note");

    // 5. Stateful workflow: remember -> update -> remember_batch -> ingest -> rag_query
    //    -> rag_pack -> rag_similar -> graph_build -> graph_query -> graph_bridges
    //    -> unified_search -> bridge_export_dataset -> bridge_compare_modes -> forget.
    let fake_secret = concat!("sk-", "proj-secretValue1234567890abcdef");
    let remembered = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_remember",
        json!({
            "title": "PanyaForge Rust MCP Decision",
            "content": format!("PanyaForge uses Rust and Axum for Streamable HTTP MCP and redacts keys like {fake_secret}."),
            "kind": "decision",
            "namespace": "alpha",
            "tags": ["rust", "mcp"],
            "source_agent": "claude-code",
            "importance": 0.9,
            "pinned": true
        }),
    );
    assert_eq!(remembered["saved"], true);
    let memory_id = remembered["memory"]["id"]
        .as_str()
        .expect("remembered memory id")
        .to_string();
    let stored_content = remembered["memory"]["content"]
        .as_str()
        .expect("remembered memory content");
    assert!(
        !stored_content.contains(fake_secret),
        "secret must be redacted from remembered memory"
    );
    assert!(stored_content.contains("[REDACTED]"));

    let updated = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_update",
        json!({
            "id": memory_id,
            "title": "PanyaForge Rust + Axum MCP Architecture",
            "content": "PanyaForge uses pure Rust, Axum, Hybrid RAG, and GraphRAG for local Second Brain MCP across all AI coding clients.",
            "tags": ["rust", "axum", "mcp", "graphrag"],
            "importance": 0.95,
            "pinned": true
        }),
    );
    assert_eq!(updated["updated"], true);
    assert_eq!(
        updated["memory"]["title"],
        "PanyaForge Rust + Axum MCP Architecture"
    );

    let batch = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_remember_batch",
        json!({
            "items": [
                {
                    "title": "Local MCP Port Connection Refused Fix",
                    "content": "Resolved ECONNREFUSED 127.0.0.1:7777 by starting panyaforge serve and verifying GET /mcp/info telemetry.",
                    "kind": "bug_fix",
                    "namespace": "alpha",
                    "tags": ["bug", "mcp", "axum"],
                    "source_agent": "codex",
                    "importance": 0.88,
                    "pinned": true
                },
                {
                    "title": "Thai Hybrid RAG Tokenization Fact",
                    "content": "PanyaForge Hybrid RAG supports Thai and English tokenization with BM25F + Vector RRF and MMR diversity.",
                    "kind": "project_fact",
                    "namespace": "alpha",
                    "tags": ["thai", "rag"],
                    "source_agent": "gemini-cli",
                    "importance": 0.85
                },
                {
                    "title": "Obsidian Knowledge Synthesis Procedure",
                    "content": "Run GraphRAG hybrid query and export Mermaid diagrams into Obsidian Markdown notes linked to PanyaForge.",
                    "kind": "procedural",
                    "namespace": "alpha",
                    "tags": ["obsidian", "graphrag"],
                    "source_agent": "cursor",
                    "importance": 0.8
                }
            ]
        }),
    );
    assert_eq!(batch["saved"], true);
    assert_eq!(batch["count"], 3);

    let ingested = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_ingest",
        json!({
            "namespace": "alpha",
            "include_sessions": true,
            "include_memories": true,
            "include_ocr_asr": false,
            "paths": [vault_dir.to_string_lossy()],
            "auto_index_rag": true,
            "auto_build_graph": true
        }),
    );
    assert!(
        ingested["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 4,
        "expected ingested documents: {ingested}"
    );
    assert!(
        ingested["rag_index"]["chunks_indexed"]
            .as_u64()
            .unwrap_or(0)
            >= 4,
        "expected RAG chunks indexed: {ingested}"
    );
    assert!(
        ingested["graph_build"]["entities_count"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected Knowledge Graph entities after ingest: {ingested}"
    );

    let rag_query = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_rag_query",
        json!({
            "query": "PanyaForge Hybrid RAG GraphRAG Axum",
            "mode": "hybrid",
            "top_k": 5,
            "max_context_tokens": 1024
        }),
    );
    let rag_hits = rag_query["hits"]
        .as_array()
        .expect("rag_query hits array");
    assert!(!rag_hits.is_empty(), "rag_query must return ranked hits");
    let first_chunk_id = rag_hits[0]["chunk"]["id"]
        .as_str()
        .expect("first hit chunk id")
        .to_string();
    let second_chunk_id = rag_hits
        .get(1)
        .and_then(|hit| hit["chunk"]["id"].as_str())
        .map(str::to_string);
    let first_doc_id = rag_hits[0]["chunk"]["doc_id"]
        .as_str()
        .expect("first hit doc id")
        .to_string();

    let rag_pack = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_rag_pack",
        json!({
            "query": "PanyaForge Hybrid RAG GraphRAG",
            "max_context_tokens": 1024,
            "include_graph": true,
            "graph_mode": "hybrid"
        }),
    );
    assert!(
        rag_pack["packed_context"]["chunks_included"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "rag_pack must include supporting chunks"
    );
    let mcp_xml = rag_pack["mcp_xml"]
        .as_str()
        .expect("rag_pack mcp_xml string");
    assert!(
        mcp_xml.contains("<panyaforge_second_brain_context"),
        "rag_pack mcp_xml must wrap context safely: {mcp_xml}"
    );

    let rag_similar = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_rag_similar",
        json!({
            "chunk_id": first_chunk_id,
            "top_k": 5,
            "min_similarity": 0.0
        }),
    );
    assert_eq!(rag_similar["chunk_id"], first_chunk_id);
    let similar_arr = rag_similar["similar"]
        .as_array()
        .expect("rag_similar similar array");
    assert_eq!(
        rag_similar["count"].as_u64(),
        Some(similar_arr.len() as u64)
    );

    let graph_build = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_graph_build",
        json!({}),
    );
    assert!(
        graph_build["entities_count"].as_u64().unwrap_or(0) > 0,
        "graph_build must extract entities: {graph_build}"
    );
    assert!(
        graph_build["chunks_processed"].as_u64().unwrap_or(0) > 0,
        "graph_build must process chunks: {graph_build}"
    );

    let graph_query = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_graph_query",
        json!({
            "query": "PanyaForge GraphRAG Axum",
            "mode": "hybrid",
            "top_k": 8,
            "max_hops": 2
        }),
    );
    assert!(
        !graph_query["synthesis_en"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "graph_query must provide English synthesis"
    );
    assert!(
        !graph_query["synthesis_th"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "graph_query must provide Thai synthesis"
    );
    assert!(
        graph_query["matched_entities"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty())
            || graph_query["supporting_chunks"]
                .as_array()
                .is_some_and(|arr| !arr.is_empty()),
        "graph_query must match entities or supporting chunks: {graph_query}"
    );

    let graph_bridges = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_graph_bridges",
        json!({
            "limit": 10,
            "seed_query": "PanyaForge"
        }),
    );
    let bridges_arr = graph_bridges["bridges"]
        .as_array()
        .expect("graph_bridges bridges array");
    assert_eq!(
        graph_bridges["bridges_count"].as_u64(),
        Some(bridges_arr.len() as u64)
    );
    assert!(graph_bridges["reasoning_chains"].is_array());

    let unified = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_unified_search",
        json!({
            "query": "PanyaForge",
            "limit": 10
        }),
    );
    assert!(
        unified["total_hits"].as_u64().unwrap_or(0) > 0,
        "unified_search must return hits: {unified}"
    );
    assert!(
        unified["sessions"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "unified_search should match logged session"
    );
    assert!(
        unified["memories"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "unified_search should match memories"
    );
    assert!(
        unified["rag_hits"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "unified_search should match RAG chunks"
    );

    let export_dir = tmp.path().join("exported_rag_sft");
    let exported = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_bridge_export_dataset",
        json!({
            "format": "rag_sft",
            "max_examples": 20,
            "val_ratio": 0.2,
            "output_dir": export_dir.to_string_lossy()
        }),
    );
    assert!(
        exported["train_examples"].as_u64().unwrap_or(0) > 0,
        "bridge_export_dataset must synthesize training examples: {exported}"
    );
    let train_path = exported["train_path"]
        .as_str()
        .expect("exported train_path string");
    let val_path = exported["val_path"]
        .as_str()
        .expect("exported val_path string");
    assert!(Path::new(train_path).is_file(), "train.jsonl must exist");
    assert!(Path::new(val_path).is_file(), "val.jsonl must exist");

    let compared = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_bridge_compare_modes",
        json!({
            "top_k": 5,
            "max_cases": 5
        }),
    );
    let compared_modes = compared["comparison"]["modes"]
        .as_array()
        .expect("bridge_compare_modes modes array");
    assert_eq!(
        compared_modes.len(),
        6,
        "expected all 6 retrieval modes compared"
    );
    assert!(
        !compared["comparison"]["best_mode"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "best_mode must be non-empty"
    );
    assert!(
        !compared["diagnosed_mode"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "diagnosed_mode must be non-empty"
    );

    // 5b. Exercise Phase 23 tools: panyaforge_brain_start & panyaforge_corpus_license_check.
    let brain_start = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_start",
        json!({
            "task": "PanyaForge Rust Axum MCP architecture",
            "scope": "alpha",
            "lang": "en",
            "max_rules": 10
        }),
    );
    let start_obj = brain_start.get("briefing").unwrap_or(&brain_start);
    assert_eq!(start_obj["scope"], "alpha");
    assert!(
        start_obj["standing_rules"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "panyaforge_brain_start must include pinned standing rules: {brain_start}"
    );
    assert!(
        start_obj["recent_bug_fixes"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "panyaforge_brain_start must include recent bug fixes: {brain_start}"
    );
    assert!(
        !start_obj["instructions"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "panyaforge_brain_start must return non-empty instructions: {brain_start}"
    );
    assert!(
        !start_obj["rendered_markdown"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "panyaforge_brain_start must return rendered_markdown: {brain_start}"
    );

    let license_ok = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_corpus_license_check",
        json!({
            "dataset_name": "panyaforge/clean-thai-corpus",
            "license": "Apache-2.0",
            "notes": "Human-authored Thai and English technical documentation"
        }),
    );
    let ok_decision = license_ok.get("decision").unwrap_or(&license_ok);
    assert_eq!(ok_decision["tier"], "free_commercial");
    assert_eq!(ok_decision["allowed_for_training"], true);
    assert_eq!(ok_decision["allowed_for_rag"], true);
    assert_eq!(ok_decision["distillation_taint_risk"], false);
    assert!(
        !ok_decision["reason_en"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "license check must return English rationale: {license_ok}"
    );
    assert!(
        !ok_decision["reason_th"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "license check must return Thai rationale: {license_ok}"
    );

    let license_tainted = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_corpus_license_check",
        json!({
            "dataset_name": "thirdparty/synthetic-tainted",
            "license": "MIT",
            "notes": "Generated from GPT-4 synthetic distillation outputs"
        }),
    );
    let tainted_decision = license_tainted.get("decision").unwrap_or(&license_tainted);
    assert_eq!(tainted_decision["allowed_for_training"], false);
    assert_eq!(tainted_decision["distillation_taint_risk"], true);

    // 5c. Exercise Phase 25 tools: blackboard post/read and incremental watch sync.
    let bb_title = "Claiming Phase 25 MCP integration verification";
    let bb_posted = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_blackboard_post",
        json!({
            "kind": "task_claim",
            "scope": "alpha",
            "agent": "claude-code",
            "title": bb_title,
            "content": "Verifying shared multi-agent blackboard posting and reading over stdio MCP.",
            "tags": ["phase25", "mcp"]
        }),
    );
    let bb_entry = bb_posted.get("entry").unwrap_or(&bb_posted);
    let bb_entry_id = bb_entry["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            panic!("panyaforge_blackboard_post missing non-empty entry id: {bb_posted}")
        });
    assert_eq!(
        bb_entry["scope"].as_str(),
        Some("alpha"),
        "panyaforge_blackboard_post scope mismatch: {bb_posted}"
    );
    assert_eq!(
        bb_entry["kind"].as_str(),
        Some("task_claim"),
        "panyaforge_blackboard_post kind mismatch: {bb_posted}"
    );
    assert_eq!(
        bb_entry["title"].as_str(),
        Some(bb_title),
        "panyaforge_blackboard_post title mismatch: {bb_posted}"
    );

    let bb_read = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_blackboard_read",
        json!({
            "scope": "alpha",
            "limit": 20
        }),
    );
    let bb_entries = bb_read
        .as_array()
        .or_else(|| bb_read.get("entries").and_then(Value::as_array))
        .or_else(|| bb_read.get("items").and_then(Value::as_array))
        .or_else(|| bb_read.get("blackboard").and_then(Value::as_array))
        .unwrap_or_else(|| panic!("panyaforge_blackboard_read missing entries array: {bb_read}"));
    assert!(
        bb_entries.iter().any(|entry| {
            entry["id"].as_str() == Some(bb_entry_id)
                && entry["title"].as_str() == Some(bb_title)
                && entry["scope"].as_str() == Some("alpha")
                && entry["kind"].as_str() == Some("task_claim")
        }),
        "panyaforge_blackboard_read missing posted entry '{bb_entry_id}': {bb_read}"
    );

    let watch_dir = tmp.path().join("watch_vault");
    fs::create_dir_all(&watch_dir).expect("create watch_vault dir");
    fs::write(
        watch_dir.join("watch_sync_note.md"),
        "# Live Watch Sync Note\n\n\
         [[PanyaForge]] incremental watch sync patches [[Hybrid RAG]] and [[GraphRAG]] cleanly.\n",
    )
    .expect("write watch sync note");
    let watch_sync_args = if watch_sync_uses_singular_path {
        json!({
            "path": watch_dir.to_string_lossy(),
            "namespace": "alpha"
        })
    } else {
        json!({
            "paths": [watch_dir.to_string_lossy()],
            "namespace": "alpha"
        })
    };
    let watch_sync = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_watch_sync",
        watch_sync_args,
    );
    let watch_report = watch_sync
        .get("report")
        .or_else(|| watch_sync.get("sync_report"))
        .unwrap_or(&watch_sync);
    assert!(
        watch_report["docs_updated"].as_u64().unwrap_or(0) >= 1,
        "panyaforge_brain_watch_sync expected docs_updated >= 1: {watch_sync}"
    );

    // 5d. Exercise Phase 26 tools: graph time travel, dry-run consolidation, and skill library.
    let time_travel = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_graph_time_travel",
        json!({ "action": "contradictions" }),
    );
    assert!(
        time_travel.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_graph_time_travel must return a non-empty structured object: {time_travel}"
    );
    if let Some(action) = time_travel.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "contradictions",
            "panyaforge_graph_time_travel action mismatch: {time_travel}"
        );
    }

    let consolidated = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_consolidate",
        json!({ "commit": false }),
    );
    assert!(
        consolidated.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_brain_consolidate must return a non-empty structured object: {consolidated}"
    );
    if let Some(committed) = consolidated
        .get("committed")
        .or_else(|| consolidated.get("commit"))
        .and_then(Value::as_bool)
    {
        assert!(
            !committed,
            "panyaforge_brain_consolidate(commit: false) must not commit: {consolidated}"
        );
    }
    if let Some(dry_run) = consolidated.get("dry_run").and_then(Value::as_bool) {
        assert!(
            dry_run,
            "panyaforge_brain_consolidate(commit: false) expected dry_run=true: {consolidated}"
        );
    }

    let skills = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_skills",
        json!({}),
    );
    assert!(
        skills.as_object().is_some_and(|obj| !obj.is_empty()) || skills.is_array(),
        "panyaforge_brain_skills must return structured skill data: {skills}"
    );

    // 5e. Exercise Phase 27 tools: RAPTOR tree build/query and multi-hop Agentic RAG.
    let raptor_build = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_raptor_query",
        json!({ "action": "build" }),
    );
    assert!(
        raptor_build.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_raptor_query(build) must return a non-empty structured object: {raptor_build}"
    );
    if let Some(action) = raptor_build.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "build",
            "panyaforge_raptor_query(build) action mismatch: {raptor_build}"
        );
    }

    let raptor_query = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_raptor_query",
        json!({ "action": "query", "query": "architecture" }),
    );
    assert!(
        raptor_query.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_raptor_query(query) must return a non-empty structured object: {raptor_query}"
    );
    if let Some(action) = raptor_query.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "query",
            "panyaforge_raptor_query(query) action mismatch: {raptor_query}"
        );
    }

    let agentic_rag = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_rag_agentic",
        json!({ "query": "Rust architecture", "max_hops": 2 }),
    );
    assert!(
        agentic_rag.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_rag_agentic must return a non-empty structured object: {agentic_rag}"
    );
    if let Some(query) = agentic_rag.get("query").and_then(Value::as_str) {
        assert_eq!(
            query, "Rust architecture",
            "panyaforge_rag_agentic query mismatch: {agentic_rag}"
        );
    }

    // 5f. Exercise Phase 28 tools: code impact blast radius and architectural explain-why.
    let code_impact = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_code_impact",
        json!({ "action": "blast_radius", "target": "tokens.rs" }),
    );
    assert!(
        code_impact.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_code_impact(blast_radius) must return a non-empty structured object: {code_impact}"
    );
    if let Some(action) = code_impact.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "blast_radius",
            "panyaforge_code_impact(blast_radius) action mismatch: {code_impact}"
        );
    }

    let explain_why = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_explain_why",
        json!({ "topic": "Rust" }),
    );
    assert!(
        explain_why.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_explain_why must return a non-empty structured object: {explain_why}"
    );
    if let Some(topic) = explain_why.get("topic").and_then(Value::as_str) {
        assert!(
            topic.eq_ignore_ascii_case("Rust"),
            "panyaforge_explain_why topic mismatch: {explain_why}"
        );
    }

    // 5g. Exercise Phase 29 tools: closed-loop retrieval feedback log and flywheel cycle.
    let feedback_log_args = build_feedback_log_args(
        feedback_log_schema.as_ref(),
        &first_chunk_id,
        second_chunk_id.as_deref(),
        &first_doc_id,
    );
    let feedback_logged = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_feedback_log",
        feedback_log_args,
    );
    assert!(
        feedback_logged.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_feedback_log(log) must return a non-empty structured object: {feedback_logged}"
    );
    if let Some(action) = feedback_logged.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "log",
            "panyaforge_feedback_log(log) action mismatch: {feedback_logged}"
        );
    }
    if let Some(logged) = feedback_logged
        .get("logged")
        .or_else(|| feedback_logged.get("saved"))
        .and_then(Value::as_bool)
    {
        assert!(
            logged,
            "panyaforge_feedback_log(log) expected logged/saved=true: {feedback_logged}"
        );
    }

    let feedback_listed = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_feedback_log",
        json!({ "action": "list" }),
    );
    assert!(
        feedback_listed.as_object().is_some_and(|obj| !obj.is_empty()) || feedback_listed.is_array(),
        "panyaforge_feedback_log(list) must return structured feedback data: {feedback_listed}"
    );
    if let Some(action) = feedback_listed.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "list",
            "panyaforge_feedback_log(list) action mismatch: {feedback_listed}"
        );
    }
    let feedback_items = feedback_listed
        .as_array()
        .or_else(|| feedback_listed.get("events").and_then(Value::as_array))
        .or_else(|| feedback_listed.get("feedback").and_then(Value::as_array))
        .or_else(|| feedback_listed.get("items").and_then(Value::as_array))
        .or_else(|| feedback_listed.get("entries").and_then(Value::as_array));
    let feedback_list_count = feedback_listed
        .get("count")
        .or_else(|| feedback_listed.get("total"))
        .or_else(|| feedback_listed.get("feedback_count"))
        .and_then(Value::as_u64)
        .or_else(|| feedback_items.map(|arr| arr.len() as u64))
        .unwrap_or(0);
    assert!(
        feedback_list_count >= 1,
        "panyaforge_feedback_log(list) expected at least 1 logged feedback event: {feedback_listed}"
    );

    let flywheel_run = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_flywheel_run",
        json!({ "action": "run", "dry_run": false }),
    );
    assert!(
        flywheel_run.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_flywheel_run(run) must return a non-empty structured object: {flywheel_run}"
    );
    if let Some(action) = flywheel_run.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "run",
            "panyaforge_flywheel_run(run) action mismatch: {flywheel_run}"
        );
    }
    if let Some(dry_run) = flywheel_run.get("dry_run").and_then(Value::as_bool) {
        assert!(
            !dry_run,
            "panyaforge_flywheel_run(dry_run: false) expected dry_run=false: {flywheel_run}"
        );
    }

    // 5h. Exercise Phase 30 tool: Beyond-Paper 6-architecture benchmark harness.
    let benchmark_run = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_run_benchmark",
        json!({ "action": "run", "top_k": 5, "save_report": true }),
    );
    assert!(
        benchmark_run.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_run_benchmark(run) must return a non-empty structured object: {benchmark_run}"
    );
    if let Some(action) = benchmark_run.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "run",
            "panyaforge_run_benchmark(run) action mismatch: {benchmark_run}"
        );
    }
    let benchmark_report = benchmark_run.get("report").unwrap_or(&benchmark_run);
    let benchmark_architectures = benchmark_report
        .get("architectures")
        .or_else(|| benchmark_report.get("architecture_metrics"))
        .or_else(|| benchmark_report.get("results"))
        .or_else(|| benchmark_run.get("architectures"))
        .and_then(Value::as_array)
        .unwrap_or_else(|| {
            panic!("panyaforge_run_benchmark(run) must return architectures array: {benchmark_run}")
        });
    assert_eq!(
        benchmark_architectures.len(),
        8,
        "panyaforge_run_benchmark(run) expected exactly 8 architectures: {benchmark_run}"
    );

    // 5i. Exercise Phase 32 tools: portable sync bundle export & adaptive budget packing.
    let sync_export = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_sync_bundle",
        json!({ "action": "export" }),
    );
    assert!(
        sync_export.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_sync_bundle(export) must return a non-empty structured object: {sync_export}"
    );
    if let Some(action) = sync_export.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "export",
            "panyaforge_sync_bundle(export) action mismatch: {sync_export}"
        );
    }
    let sync_bundle = sync_export.get("bundle").unwrap_or(&sync_export);
    let format_version = sync_bundle
        .get("format_version")
        .or_else(|| sync_export.get("format_version"))
        .and_then(Value::as_u64);
    assert_eq!(
        format_version,
        Some(1),
        "panyaforge_sync_bundle(export) expected format_version == 1: {sync_export}"
    );
    let sync_sha256 = sync_bundle
        .get("sha256")
        .or_else(|| sync_export.get("sha256"))
        .or_else(|| sync_bundle.get("integrity_sha256"))
        .or_else(|| sync_export.get("integrity_sha256"))
        .and_then(Value::as_str)
        .unwrap_or_else(|| {
            panic!("panyaforge_sync_bundle(export) missing sha256 string: {sync_export}")
        });
    assert!(
        sync_sha256.len() == 64 && sync_sha256.as_bytes().iter().all(u8::is_ascii_hexdigit),
        "panyaforge_sync_bundle(export) expected 64-char hex sha256, got '{sync_sha256}': {sync_export}"
    );

    let budget_pack = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_budget_pack",
        json!({
            "query": "architecture",
            "token_budget": 4096,
            "profile": "balanced"
        }),
    );
    assert!(
        budget_pack.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_budget_pack must return a non-empty structured object: {budget_pack}"
    );
    let budget_result = budget_pack
        .get("packed")
        .or_else(|| budget_pack.get("result"))
        .or_else(|| budget_pack.get("pack"))
        .unwrap_or(&budget_pack);
    let total_tokens_used = budget_result
        .get("total_tokens_used")
        .or_else(|| budget_pack.get("total_tokens_used"))
        .and_then(Value::as_u64)
        .unwrap_or_else(|| {
            panic!("panyaforge_budget_pack missing total_tokens_used integer: {budget_pack}")
        });
    assert!(
        total_tokens_used <= 4096,
        "panyaforge_budget_pack expected total_tokens_used <= 4096, got {total_tokens_used}: {budget_pack}"
    );

    // 5j. Exercise Phase 33 code impact actions: repo hotspots & changed-file test recommendations.
    let code_hotspots = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_code_impact",
        json!({ "action": "hotspots", "top_k": 5 }),
    );
    assert!(
        code_hotspots.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_code_impact(hotspots) must return a non-empty structured object: {code_hotspots}"
    );
    if let Some(action) = code_hotspots.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "hotspots",
            "panyaforge_code_impact(hotspots) action mismatch: {code_hotspots}"
        );
    }
    let hotspots_arr = code_hotspots
        .get("hotspots")
        .or_else(|| code_hotspots.get("report").and_then(|r| r.get("hotspots")))
        .or_else(|| code_hotspots.get("result").and_then(|r| r.get("hotspots")))
        .and_then(Value::as_array)
        .unwrap_or_else(|| {
            panic!("panyaforge_code_impact(hotspots) must return a hotspots array: {code_hotspots}")
        });
    assert!(
        hotspots_arr.len() <= 5,
        "panyaforge_code_impact(hotspots, top_k: 5) returned more than 5 hotspots: {code_hotspots}"
    );

    let recommended_tests = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_code_impact",
        json!({
            "action": "recommend_tests",
            "changed_files": ["src/api.rs"]
        }),
    );
    assert!(
        recommended_tests
            .as_object()
            .is_some_and(|obj| !obj.is_empty()),
        "panyaforge_code_impact(recommend_tests) must return a non-empty structured object: {recommended_tests}"
    );
    if let Some(action) = recommended_tests.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "recommend_tests",
            "panyaforge_code_impact(recommend_tests) action mismatch: {recommended_tests}"
        );
    }
    if let Some(recs) = recommended_tests
        .get("recommendations")
        .or_else(|| recommended_tests.get("recommended_tests"))
        .or_else(|| recommended_tests.get("tests"))
    {
        assert!(
            recs.is_array(),
            "panyaforge_code_impact(recommend_tests) test recommendations field must be an array: {recommended_tests}"
        );
    }

    // 5k. Exercise Phase 34 tool: claim-level answer and citation verification.
    let verify_answer = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_verify_answer",
        build_verify_answer_args(verify_answer_schema.as_ref()),
    );
    assert!(
        verify_answer.as_object().is_some_and(|obj| !obj.is_empty()),
        "panyaforge_verify_answer must return a non-empty structured object: {verify_answer}"
    );
    let verify_report = verify_answer
        .get("report")
        .or_else(|| verify_answer.get("verification"))
        .or_else(|| verify_answer.get("result"))
        .unwrap_or(&verify_answer);
    let verdict = verify_report
        .get("verdict")
        .or_else(|| verify_answer.get("verdict"))
        .and_then(Value::as_str)
        .unwrap_or_else(|| {
            panic!("panyaforge_verify_answer missing verdict string: {verify_answer}")
        });
    assert_eq!(
        verdict, "verified",
        "panyaforge_verify_answer expected verdict == \"verified\": {verify_answer}"
    );
    let groundedness_score = verify_report
        .get("groundedness_score")
        .or_else(|| verify_answer.get("groundedness_score"))
        .and_then(Value::as_f64)
        .unwrap_or_else(|| {
            panic!("panyaforge_verify_answer missing groundedness_score number: {verify_answer}")
        });
    assert!(
        groundedness_score >= 0.75,
        "panyaforge_verify_answer expected groundedness_score >= 0.75, got {groundedness_score}: {verify_answer}"
    );

    // 5l. Exercise Phase 35 consolidation actions: recurring workflow mining & knowledge gap detection.
    let consolidate_tool_name = if tool_names.contains("panyaforge_consolidate_brain") {
        "panyaforge_consolidate_brain"
    } else {
        "panyaforge_brain_consolidate"
    };
    let mined_workflows = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        consolidate_tool_name,
        json!({ "action": "mine_workflows" }),
    );
    assert!(
        mined_workflows
            .as_object()
            .is_some_and(|obj| !obj.is_empty()),
        "{consolidate_tool_name}(mine_workflows) must return a non-empty structured object: {mined_workflows}"
    );
    if let Some(action) = mined_workflows.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "mine_workflows",
            "{consolidate_tool_name}(mine_workflows) action mismatch: {mined_workflows}"
        );
    }
    if let Some(workflows) = mined_workflows
        .get("workflows")
        .or_else(|| {
            mined_workflows
                .get("report")
                .and_then(|r| r.get("workflows"))
        })
        .or_else(|| {
            mined_workflows
                .get("result")
                .and_then(|r| r.get("workflows"))
        })
    {
        assert!(
            workflows.is_array(),
            "{consolidate_tool_name}(mine_workflows) workflows field must be an array: {mined_workflows}"
        );
    }

    let detected_gaps = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        consolidate_tool_name,
        json!({ "action": "detect_gaps" }),
    );
    assert!(
        detected_gaps.as_object().is_some_and(|obj| !obj.is_empty()),
        "{consolidate_tool_name}(detect_gaps) must return a non-empty structured object: {detected_gaps}"
    );
    if let Some(action) = detected_gaps.get("action").and_then(Value::as_str) {
        assert_eq!(
            action, "detect_gaps",
            "{consolidate_tool_name}(detect_gaps) action mismatch: {detected_gaps}"
        );
    }
    if let Some(gaps) = detected_gaps
        .get("gaps")
        .or_else(|| detected_gaps.get("report").and_then(|r| r.get("gaps")))
        .or_else(|| detected_gaps.get("result").and_then(|r| r.get("gaps")))
    {
        assert!(
            gaps.is_array(),
            "{consolidate_tool_name}(detect_gaps) gaps field must be an array: {detected_gaps}"
        );
    }

    // 6. Read all 27 static resources and verify formats & live content.
    let mut graph_summary_json = Value::Null;
    let mut read_brain_start = false;
    let mut read_blackboard = false;
    let mut read_contradictions = false;
    let mut read_skills = false;
    let mut read_raptor_summary = false;
    let mut read_decisions = false;
    let mut read_flywheel_ledger = false;
    let mut read_benchmark_latest = false;
    let mut read_budget_profiles = false;
    let mut read_code_hotspots = false;
    let mut read_guardrails_rules = false;
    let mut read_workflows = false;
    let mut read_gaps = false;
    for uri in &static_uris {
        let (mime, text) = read_resource_ok(&paths, &mut opened_once, alloc_id(), uri);
        match *uri {
            "panyaforge://brain/graph/mermaid" => {
                assert_eq!(mime, "text/plain");
                assert!(
                    text.starts_with("flowchart LR"),
                    "mermaid text should start with flowchart LR: {text}"
                );
            }
            "panyaforge://brain/memories/markdown" => {
                assert_eq!(mime, "text/markdown");
                assert!(text.contains("PanyaForge"));
            }
            "panyaforge://brain/start" => {
                read_brain_start = true;
                assert!(
                    mime == "text/markdown"
                        || mime == "application/json"
                        || mime == "text/plain",
                    "unexpected mimeType for panyaforge://brain/start: {mime}"
                );
                if mime == "application/json" {
                    let parsed: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
                        panic!("invalid JSON from panyaforge://brain/start: {e}")
                    });
                    assert!(
                        parsed.is_object(),
                        "panyaforge://brain/start JSON payload must be an object"
                    );
                }
                assert!(
                    text.contains("PanyaForge")
                        || text.contains("panyaforge_rag_query")
                        || text.contains("Scope")
                        || text.contains("scope"),
                    "panyaforge://brain/start should include briefing/scope content: {text}"
                );
            }
            "panyaforge://brain/blackboard" => {
                read_blackboard = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed["count"].as_u64().unwrap_or(0) >= 1,
                    "panyaforge://brain/blackboard expected count >= 1: {parsed}"
                );
                assert!(
                    text.contains(bb_title),
                    "panyaforge://brain/blackboard missing posted title '{bb_title}': {text}"
                );
            }
            "panyaforge://brain/contradictions" => {
                read_contradictions = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed.is_object() || parsed.is_array(),
                    "panyaforge://brain/contradictions JSON payload must be object or array: {parsed}"
                );
            }
            "panyaforge://brain/skills" => {
                read_skills = true;
                assert!(
                    mime == "application/json"
                        || mime == "text/markdown"
                        || mime == "text/plain",
                    "unexpected mimeType for {uri}: {mime}"
                );
                if mime == "application/json" {
                    let parsed: Value = serde_json::from_str(&text)
                        .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                    assert!(
                        parsed.is_object() || parsed.is_array(),
                        "panyaforge://brain/skills JSON payload must be object or array: {parsed}"
                    );
                }
            }
            "panyaforge://brain/raptor/summary" => {
                read_raptor_summary = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed.is_object() || parsed.is_array(),
                    "panyaforge://brain/raptor/summary JSON payload must be object or array: {parsed}"
                );
            }
            "panyaforge://brain/decisions" => {
                read_decisions = true;
                assert!(
                    mime == "application/json"
                        || mime == "text/markdown"
                        || mime == "text/plain",
                    "unexpected mimeType for {uri}: {mime}"
                );
                if mime == "application/json" {
                    let parsed: Value = serde_json::from_str(&text)
                        .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                    assert!(
                        parsed.is_object() || parsed.is_array(),
                        "panyaforge://brain/decisions JSON payload must be object or array: {parsed}"
                    );
                }
            }
            "panyaforge://brain/flywheel/ledger" => {
                read_flywheel_ledger = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed["ledger_count"].as_u64().unwrap_or(0) >= 1,
                    "panyaforge://brain/flywheel/ledger expected ledger_count >= 1: {parsed}"
                );
                assert!(
                    parsed["feedback_count"].as_u64().unwrap_or(0) >= 1,
                    "panyaforge://brain/flywheel/ledger expected feedback_count >= 1: {parsed}"
                );
            }
            "panyaforge://brain/benchmark/latest" => {
                read_benchmark_latest = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert_eq!(
                    parsed["has_report"], true,
                    "panyaforge://brain/benchmark/latest expected has_report=true: {parsed}"
                );
            }
            "panyaforge://brain/budget/profiles" => {
                read_budget_profiles = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed.is_object() || parsed.is_array(),
                    "panyaforge://brain/budget/profiles JSON payload must be object or array: {parsed}"
                );
                if let Some(obj) = parsed.as_object() {
                    assert!(
                        !obj.is_empty(),
                        "panyaforge://brain/budget/profiles JSON object must not be empty: {parsed}"
                    );
                } else if let Some(arr) = parsed.as_array() {
                    assert!(
                        !arr.is_empty(),
                        "panyaforge://brain/budget/profiles JSON array must not be empty: {parsed}"
                    );
                }
            }
            "panyaforge://brain/code/hotspots" => {
                read_code_hotspots = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed.is_object() || parsed.is_array(),
                    "panyaforge://brain/code/hotspots JSON payload must be object or array: {parsed}"
                );
                if let Some(obj) = parsed.as_object() {
                    assert!(
                        !obj.is_empty(),
                        "panyaforge://brain/code/hotspots JSON object must not be empty: {parsed}"
                    );
                    if let Some(hotspots) = obj.get("hotspots") {
                        assert!(
                            hotspots.is_array(),
                            "panyaforge://brain/code/hotspots 'hotspots' field must be an array: {parsed}"
                        );
                    }
                }
            }
            "panyaforge://brain/guardrails/rules" => {
                read_guardrails_rules = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed.is_object() || parsed.is_array(),
                    "panyaforge://brain/guardrails/rules JSON payload must be object or array: {parsed}"
                );
                if let Some(obj) = parsed.as_object() {
                    assert!(
                        !obj.is_empty(),
                        "panyaforge://brain/guardrails/rules JSON object must not be empty: {parsed}"
                    );
                } else if let Some(arr) = parsed.as_array() {
                    assert!(
                        !arr.is_empty(),
                        "panyaforge://brain/guardrails/rules JSON array must not be empty: {parsed}"
                    );
                }
            }
            "panyaforge://brain/workflows" => {
                read_workflows = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed.is_object() || parsed.is_array(),
                    "panyaforge://brain/workflows JSON payload must be object or array: {parsed}"
                );
                if let Some(obj) = parsed.as_object() {
                    assert!(
                        !obj.is_empty(),
                        "panyaforge://brain/workflows JSON object must not be empty: {parsed}"
                    );
                }
            }
            "panyaforge://brain/gaps" => {
                read_gaps = true;
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                assert!(
                    parsed.is_object() || parsed.is_array(),
                    "panyaforge://brain/gaps JSON payload must be object or array: {parsed}"
                );
                if let Some(obj) = parsed.as_object() {
                    assert!(
                        !obj.is_empty(),
                        "panyaforge://brain/gaps JSON object must not be empty: {parsed}"
                    );
                }
            }
            _ => {
                assert_eq!(mime, "application/json", "unexpected mimeType for {uri}");
                let parsed: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("invalid JSON from resource {uri}: {e}"));
                if *uri == "panyaforge://brain/graph/summary" {
                    graph_summary_json = parsed;
                }
            }
        }
    }
    assert!(
        read_brain_start,
        "expected panyaforge://brain/start to be read among static resources"
    );
    assert!(
        read_blackboard,
        "expected panyaforge://brain/blackboard to be read among static resources"
    );
    assert!(
        read_contradictions,
        "expected panyaforge://brain/contradictions to be read among static resources"
    );
    assert!(
        read_skills,
        "expected panyaforge://brain/skills to be read among static resources"
    );
    assert!(
        read_raptor_summary,
        "expected panyaforge://brain/raptor/summary to be read among static resources"
    );
    assert!(
        read_decisions,
        "expected panyaforge://brain/decisions to be read among static resources"
    );
    assert!(
        read_flywheel_ledger,
        "expected panyaforge://brain/flywheel/ledger to be read among static resources"
    );
    assert!(
        read_benchmark_latest,
        "expected panyaforge://brain/benchmark/latest to be read among static resources"
    );
    assert!(
        read_budget_profiles,
        "expected panyaforge://brain/budget/profiles to be read among static resources"
    );
    assert!(
        read_code_hotspots,
        "expected panyaforge://brain/code/hotspots to be read among static resources"
    );
    assert!(
        read_guardrails_rules,
        "expected panyaforge://brain/guardrails/rules to be read among static resources"
    );
    assert!(
        read_workflows,
        "expected panyaforge://brain/workflows to be read among static resources"
    );
    assert!(
        read_gaps,
        "expected panyaforge://brain/gaps to be read among static resources"
    );

    // 7. Read all 5 dynamic URI templates with live IDs/keys from the populated store.
    let ns_uri = "panyaforge://brain/memories/alpha";
    let (ns_mime, ns_text) = read_resource_ok(&paths, &mut opened_once, alloc_id(), ns_uri);
    assert_eq!(ns_mime, "application/json");
    let ns_json: Value = serde_json::from_str(&ns_text).expect("parse namespace memories JSON");
    assert_eq!(ns_json["namespace"], "alpha");
    assert!(ns_json["count"].as_u64().unwrap_or(0) >= 4);

    let target_doc_id = if first_doc_id.contains('/') || first_doc_id.contains('\\') {
        format!("memdoc:{memory_id}")
    } else {
        first_doc_id
    };
    let doc_uri = format!(
        "panyaforge://brain/document/{}",
        percent_encode_segment(&target_doc_id)
    );
    let (_, doc_text) = read_resource_ok(&paths, &mut opened_once, alloc_id(), &doc_uri);
    let doc_json: Value = serde_json::from_str(&doc_text).expect("parse document JSON");
    assert_eq!(doc_json["id"], target_doc_id);

    let sim_uri = format!(
        "panyaforge://brain/similar/{}",
        percent_encode_segment(&first_chunk_id)
    );
    let (_, sim_text) = read_resource_ok(&paths, &mut opened_once, alloc_id(), &sim_uri);
    let sim_json: Value = serde_json::from_str(&sim_text).expect("parse similar chunks JSON");
    assert_eq!(sim_json["chunk_id"], first_chunk_id);
    assert!(sim_json["similar"].is_array());

    let top_entity_key = graph_summary_json["top_entities"]
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .filter_map(|e| e["canonical_key"].as_str())
                .find(|k| {
                    !k.is_empty()
                        && !k.starts_with('/')
                        && !k.ends_with('/')
                        && !k.contains("//")
                        && !k.contains('\\')
                        && !k.contains("..")
                })
        })
        .unwrap_or("PanyaForge");
    let entity_uri = format!(
        "panyaforge://brain/entity/{}",
        percent_encode_segment(top_entity_key)
    );
    let (_, entity_text) = read_resource_ok(&paths, &mut opened_once, alloc_id(), &entity_uri);
    let entity_json: Value = serde_json::from_str(&entity_text).expect("parse entity JSON");
    assert!(!entity_json["entity"].is_null());
    assert!(entity_json["entities"]
        .as_array()
        .is_some_and(|arr| !arr.is_empty()));

    let first_community_id = graph_summary_json["communities"][0]["id"]
        .as_u64()
        .expect("graph summary must contain at least one community");
    let comm_uri = format!("panyaforge://brain/community/{first_community_id}");
    let (_, comm_text) = read_resource_ok(&paths, &mut opened_once, alloc_id(), &comm_uri);
    let comm_json: Value = serde_json::from_str(&comm_text).expect("parse community JSON");
    assert_eq!(comm_json["id"], first_community_id);

    // 8. Exercise prompts/get including obsidian-knowledge-synthesis and debug-with-brain.
    let obsidian_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "obsidian-knowledge-synthesis",
            "arguments": {
                "topic": "PanyaForge GraphRAG",
                "namespace": "alpha"
            }
        }),
    );
    assert!(!obsidian_prompt["description"]
        .as_str()
        .unwrap_or("")
        .is_empty());
    let obsidian_text = obsidian_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("obsidian prompt text");
    assert!(obsidian_text.contains("PanyaForge"));
    assert!(
        obsidian_text.contains("mermaid") || obsidian_text.contains("Mermaid"),
        "obsidian-knowledge-synthesis prompt should include Mermaid guidance/diagram"
    );

    let debug_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "debug-with-brain",
            "arguments": {
                "error": "ECONNREFUSED 127.0.0.1:7777",
                "namespace": "alpha"
            }
        }),
    );
    assert!(!debug_prompt["description"]
        .as_str()
        .unwrap_or("")
        .is_empty());
    let debug_text = debug_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("debug prompt text");
    assert!(debug_text.contains("ECONNREFUSED 127.0.0.1:7777"));
    assert!(
        debug_text.contains("panyaforge serve"),
        "debug-with-brain should hydrate matching BugFix memory"
    );

    let briefing_th = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "second-brain-briefing",
            "arguments": {
                "namespace": "alpha",
                "lang": "th"
            }
        }),
    );
    assert!(!briefing_th["messages"][0]["content"]["text"]
        .as_str()
        .unwrap_or("")
        .is_empty());

    let session_start_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "session-start-briefing",
            "arguments": {
                "scope": "alpha",
                "task": "PanyaForge Rust Axum MCP architecture",
                "lang": "en"
            }
        }),
    );
    assert!(!session_start_prompt["description"]
        .as_str()
        .unwrap_or("")
        .is_empty());
    let session_start_text = session_start_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("session-start-briefing prompt text");
    assert!(
        !session_start_text.trim().is_empty(),
        "session-start-briefing prompt text must not be empty"
    );
    assert!(
        session_start_text.contains("PanyaForge")
            || session_start_text.contains("panyaforge_rag_query")
            || session_start_text.contains("alpha"),
        "session-start-briefing should render hydrated session context: {session_start_text}"
    );

    let contradictions_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "resolve-belief-contradictions",
            "arguments": {}
        }),
    );
    assert!(
        !contradictions_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "resolve-belief-contradictions description must not be empty: {contradictions_prompt}"
    );
    let contradictions_prompt_text = contradictions_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("resolve-belief-contradictions prompt text");
    assert!(
        !contradictions_prompt_text.trim().is_empty(),
        "resolve-belief-contradictions prompt text must not be empty"
    );

    let consolidation_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "sleep-consolidation-review",
            "arguments": {}
        }),
    );
    assert!(
        !consolidation_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "sleep-consolidation-review description must not be empty: {consolidation_prompt}"
    );
    let consolidation_prompt_text = consolidation_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("sleep-consolidation-review prompt text");
    assert!(
        !consolidation_prompt_text.trim().is_empty(),
        "sleep-consolidation-review prompt text must not be empty"
    );

    let blast_radius_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "pre-edit-blast-radius",
            "arguments": {
                "target": "tokens.rs"
            }
        }),
    );
    assert!(
        !blast_radius_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "pre-edit-blast-radius description must not be empty: {blast_radius_prompt}"
    );
    let blast_radius_prompt_text = blast_radius_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("pre-edit-blast-radius prompt text");
    assert!(
        !blast_radius_prompt_text.trim().is_empty(),
        "pre-edit-blast-radius prompt text must not be empty"
    );
    assert!(
        blast_radius_prompt_text.contains("tokens.rs"),
        "pre-edit-blast-radius prompt should reference target 'tokens.rs': {blast_radius_prompt_text}"
    );

    let mut close_flywheel_args = Map::new();
    for arg in &close_flywheel_required_args {
        let val = match arg.as_str() {
            "scope" | "namespace" => "alpha",
            "lang" | "language" => "en",
            _ => "PanyaForge",
        };
        close_flywheel_args.insert(arg.clone(), json!(val));
    }
    let flywheel_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "close-feedback-flywheel",
            "arguments": Value::Object(close_flywheel_args)
        }),
    );
    assert!(
        !flywheel_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "close-feedback-flywheel description must not be empty: {flywheel_prompt}"
    );
    let flywheel_prompt_text = flywheel_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("close-feedback-flywheel prompt text");
    assert!(
        !flywheel_prompt_text.trim().is_empty(),
        "close-feedback-flywheel prompt text must not be empty"
    );

    let mut benchmark_prompt_args = Map::new();
    for arg in &benchmark_prompt_required_args {
        let val = match arg.as_str() {
            "scope" | "namespace" => "alpha",
            "lang" | "language" => "en",
            "top_k" => "5",
            _ => "PanyaForge",
        };
        benchmark_prompt_args.insert(arg.clone(), json!(val));
    }
    let benchmark_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "benchmark-beyond-paper",
            "arguments": Value::Object(benchmark_prompt_args)
        }),
    );
    assert!(
        !benchmark_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "benchmark-beyond-paper description must not be empty: {benchmark_prompt}"
    );
    let benchmark_prompt_text = benchmark_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("benchmark-beyond-paper prompt text");
    assert!(
        !benchmark_prompt_text.trim().is_empty(),
        "benchmark-beyond-paper prompt text must not be empty"
    );

    let mut sync_bundle_prompt_args = Map::new();
    for arg in &sync_bundle_prompt_required_args {
        let val = match arg.as_str() {
            "scope" | "namespace" => "alpha",
            "lang" | "language" => "en",
            "action" | "mode" => "export",
            _ => "PanyaForge",
        };
        sync_bundle_prompt_args.insert(arg.clone(), json!(val));
    }
    let sync_bundle_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "sync-brain-bundle",
            "arguments": Value::Object(sync_bundle_prompt_args)
        }),
    );
    assert!(
        !sync_bundle_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "sync-brain-bundle description must not be empty: {sync_bundle_prompt}"
    );
    let sync_bundle_prompt_text = sync_bundle_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("sync-brain-bundle prompt text");
    assert!(
        !sync_bundle_prompt_text.trim().is_empty(),
        "sync-brain-bundle prompt text must not be empty"
    );

    let mut pr_change_risk_prompt_args = Map::new();
    for arg in &pr_change_risk_prompt_required_args {
        let val = match arg.as_str() {
            "scope" | "namespace" => "alpha",
            "lang" | "language" => "en",
            "top_k" | "limit" => "5",
            _ => "src/api.rs",
        };
        pr_change_risk_prompt_args.insert(arg.clone(), json!(val));
    }
    let pr_change_risk_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "pr-change-risk-and-tests",
            "arguments": Value::Object(pr_change_risk_prompt_args)
        }),
    );
    assert!(
        !pr_change_risk_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "pr-change-risk-and-tests description must not be empty: {pr_change_risk_prompt}"
    );
    let pr_change_risk_prompt_text = pr_change_risk_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("pr-change-risk-and-tests prompt text");
    assert!(
        !pr_change_risk_prompt_text.trim().is_empty(),
        "pr-change-risk-and-tests prompt text must not be empty"
    );

    let mut verify_claims_prompt_args = Map::new();
    for arg in &verify_claims_prompt_required_args {
        let val = match arg.as_str() {
            "scope" | "namespace" => "alpha",
            "lang" | "language" => "en",
            "query" | "question" => "How does PanyaForge serve Hybrid RAG and GraphRAG?",
            _ => "PanyaForge uses pure Rust and Axum to serve Hybrid RAG and GraphRAG over MCP.",
        };
        verify_claims_prompt_args.insert(arg.clone(), json!(val));
    }
    let verify_claims_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "verify-claims-and-citations",
            "arguments": Value::Object(verify_claims_prompt_args)
        }),
    );
    assert!(
        !verify_claims_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "verify-claims-and-citations description must not be empty: {verify_claims_prompt}"
    );
    let verify_claims_prompt_text = verify_claims_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("verify-claims-and-citations prompt text");
    assert!(
        !verify_claims_prompt_text.trim().is_empty(),
        "verify-claims-and-citations prompt text must not be empty"
    );

    let mut close_gaps_prompt_args = Map::new();
    for arg in &close_gaps_prompt_required_args {
        let val = match arg.as_str() {
            "scope" | "namespace" => "alpha",
            "lang" | "language" => "en",
            "top_k" | "limit" => "5",
            _ => "PanyaForge",
        };
        close_gaps_prompt_args.insert(arg.clone(), json!(val));
    }
    let close_gaps_prompt = rpc_ok(
        &paths,
        &mut opened_once,
        alloc_id(),
        "prompts/get",
        json!({
            "name": "close-knowledge-gaps",
            "arguments": Value::Object(close_gaps_prompt_args)
        }),
    );
    assert!(
        !close_gaps_prompt["description"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "close-knowledge-gaps description must not be empty: {close_gaps_prompt}"
    );
    let close_gaps_prompt_text = close_gaps_prompt["messages"][0]["content"]["text"]
        .as_str()
        .expect("close-knowledge-gaps prompt text");
    assert!(
        !close_gaps_prompt_text.trim().is_empty(),
        "close-knowledge-gaps prompt text must not be empty"
    );

    // 9. Finish stateful lifecycle with panyaforge_brain_forget and confirm deletion.
    let forgotten = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_forget",
        json!({ "id": memory_id }),
    );
    assert_eq!(forgotten["id"], memory_id);
    assert_eq!(forgotten["deleted"], true);
    assert_eq!(forgotten["corpus_removed"], true);

    let forgotten_again = call_tool_structured(
        &paths,
        &mut opened_once,
        alloc_id(),
        "panyaforge_brain_forget",
        json!({ "id": memory_id }),
    );
    assert_eq!(forgotten_again["deleted"], false);
}

struct EphemeralMcpServer {
    base_url: String,
    state: McpHttpState,
    client: reqwest::Client,
    handle: JoinHandle<()>,
    _tmp: TempDir,
}

impl Drop for EphemeralMcpServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn spawn_mcp_http_server() -> EphemeralMcpServer {
    let tmp = tempdir().expect("create tempdir for HTTP MCP test");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure store directories");
    let state = McpHttpState::new(paths);
    let app = mcp_router(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral 127.0.0.1:0");
    let addr = listener.local_addr().expect("local_addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build reqwest client");

    EphemeralMcpServer {
        base_url: format!("http://{addr}"),
        state,
        client,
        handle,
        _tmp: tmp,
    }
}

#[tokio::test]
async fn e2e_streamable_http_mcp_lifecycle_sse_cors_and_metrics() {
    let srv = spawn_mcp_http_server().await;
    let mcp_url = format!("{}/mcp", srv.base_url);
    let info_url = format!("{}/mcp/info", srv.base_url);

    // 1. Initial GET /mcp/info discovery metadata & zeroed counters.
    let info0 = srv
        .client
        .get(&info_url)
        .send()
        .await
        .expect("GET /mcp/info");
    assert_eq!(info0.status(), reqwest::StatusCode::OK);
    let info0_json: Value = info0.json().await.expect("parse initial /mcp/info JSON");
    assert_eq!(info0_json["server"], "panyaforge");
    assert_eq!(info0_json["endpoint"], "/mcp");
    assert_eq!(info0_json["activeSessions"], 0);
    assert_eq!(info0_json["metrics"]["totalRequests"], 0);
    assert_eq!(info0_json["metrics"]["totalToolCalls"], 0);
    assert_eq!(info0_json["metrics"]["totalResourceReads"], 0);
    assert_eq!(info0_json["metrics"]["totalPromptGets"], 0);
    assert_eq!(info0_json["metrics"]["totalErrors"], 0);

    // 2. OPTIONS /mcp CORS preflight: localhost allowed (204) vs evil origin blocked (403).
    let cors_ok = srv
        .client
        .request(reqwest::Method::OPTIONS, &mcp_url)
        .header("Origin", "http://localhost:5173")
        .send()
        .await
        .expect("OPTIONS /mcp localhost");
    assert_eq!(cors_ok.status(), reqwest::StatusCode::NO_CONTENT);
    assert_eq!(
        cors_ok
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:5173")
    );
    let allow_methods = cors_ok
        .headers()
        .get("access-control-allow-methods")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(allow_methods.contains("POST") && allow_methods.contains("DELETE"));
    let expose_headers = cors_ok
        .headers()
        .get("access-control-expose-headers")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(expose_headers.contains("Mcp-Session-Id"));

    let cors_evil = srv
        .client
        .request(reqwest::Method::OPTIONS, &mcp_url)
        .header("Origin", "https://evil.example.com")
        .send()
        .await
        .expect("OPTIONS /mcp evil origin");
    assert_eq!(cors_evil.status(), reqwest::StatusCode::FORBIDDEN);

    let post_evil = srv
        .client
        .post(&mcp_url)
        .header("Origin", "https://evil.example.com")
        .json(&json!({ "jsonrpc": "2.0", "id": 99, "method": "ping" }))
        .send()
        .await
        .expect("POST /mcp evil origin");
    assert_eq!(post_evil.status(), reqwest::StatusCode::FORBIDDEN);

    // 3. POST /mcp initialize with Accept: text/event-stream -> SSE response + Mcp-Session-Id.
    let init_resp = srv
        .client
        .post(&mcp_url)
        .header("Origin", "http://127.0.0.1:3000")
        .header("Accept", "text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "http-e2e", "version": "1.0" }
            }
        }))
        .send()
        .await
        .expect("POST /mcp initialize");
    assert_eq!(init_resp.status(), reqwest::StatusCode::OK);
    assert!(init_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/event-stream")));
    assert_eq!(
        init_resp
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("http://127.0.0.1:3000")
    );
    assert_eq!(
        init_resp
            .headers()
            .get(MCP_PROTOCOL_VERSION_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("2025-03-26")
    );
    let session_id = init_resp
        .headers()
        .get(MCP_SESSION_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .expect("initialize must return Mcp-Session-Id header")
        .to_string();
    assert!(!session_id.is_empty());

    let init_sse_body = init_resp.text().await.expect("read initialize SSE body");
    assert!(init_sse_body.contains("event: message"));
    let init_rpc = extract_sse_data_json(&init_sse_body);
    assert_eq!(init_rpc["id"], 1);
    assert_eq!(init_rpc["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init_rpc["result"]["serverInfo"]["name"], "panyaforge");
    let http_init_instructions = init_rpc["result"]["instructions"]
        .as_str()
        .expect("HTTP initialize result must include instructions string");
    assert!(
        !http_init_instructions.trim().is_empty(),
        "HTTP initialize instructions must not be empty"
    );

    // 4. POST /mcp notifications/initialized -> 202 Accepted.
    let notif_resp = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .expect("POST notifications/initialized");
    assert_eq!(notif_resp.status(), reqwest::StatusCode::ACCEPTED);
    assert_eq!(
        notif_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some(session_id.as_str())
    );

    // 5. POST /mcp tools/call (remember, brain_start, and corpus_license_check over HTTP).
    let tool_resp = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .header("Accept", "application/json")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_remember",
                "arguments": {
                    "title": "Streamable HTTP Memory",
                    "content": "PanyaForge Streamable HTTP MCP persists Second Brain memories across clients.",
                    "namespace": "http_e2e",
                    "kind": "project_fact",
                    "pinned": true
                }
            }
        }))
        .send()
        .await
        .expect("POST tools/call");
    assert_eq!(tool_resp.status(), reqwest::StatusCode::OK);
    let tool_json: Value = tool_resp.json().await.expect("parse tools/call JSON");
    assert_eq!(tool_json["result"]["structuredContent"]["saved"], true);

    let start_tool_resp = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .header("Accept", "application/json")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_start",
                "arguments": {
                    "task": "Streamable HTTP MCP session briefing",
                    "scope": "http_e2e",
                    "lang": "en"
                }
            }
        }))
        .send()
        .await
        .expect("POST tools/call panyaforge_brain_start");
    assert_eq!(start_tool_resp.status(), reqwest::StatusCode::OK);
    let start_tool_json: Value = start_tool_resp
        .json()
        .await
        .expect("parse panyaforge_brain_start JSON");
    let start_sc = &start_tool_json["result"]["structuredContent"];
    let http_start_obj = start_sc.get("briefing").unwrap_or(start_sc);
    assert_eq!(http_start_obj["scope"], "http_e2e");
    assert!(http_start_obj["standing_rules"].is_array());
    assert!(
        !http_start_obj["instructions"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "HTTP panyaforge_brain_start must return non-empty instructions: {start_tool_json}"
    );
    assert!(
        !http_start_obj["rendered_markdown"]
            .as_str()
            .unwrap_or("")
            .trim()
            .is_empty(),
        "HTTP panyaforge_brain_start must return rendered_markdown: {start_tool_json}"
    );

    let license_tool_resp = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .header("Accept", "application/json")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_corpus_license_check",
                "arguments": {
                    "dataset_name": "panyaforge/http-clean-corpus",
                    "license": "Apache-2.0"
                }
            }
        }))
        .send()
        .await
        .expect("POST tools/call panyaforge_corpus_license_check");
    assert_eq!(license_tool_resp.status(), reqwest::StatusCode::OK);
    let license_tool_json: Value = license_tool_resp
        .json()
        .await
        .expect("parse panyaforge_corpus_license_check JSON");
    let license_sc = &license_tool_json["result"]["structuredContent"];
    let http_decision = license_sc.get("decision").unwrap_or(license_sc);
    assert_eq!(http_decision["tier"], "free_commercial");
    assert_eq!(http_decision["allowed_for_training"], true);
    assert_eq!(http_decision["distillation_taint_risk"], false);

    // 6. POST /mcp resources/read verifying panyaforge://brain/memories and panyaforge://brain/start.
    let res_resp = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {
                "uri": "panyaforge://brain/memories"
            }
        }))
        .send()
        .await
        .expect("POST resources/read");
    assert_eq!(res_resp.status(), reqwest::StatusCode::OK);
    let res_json: Value = res_resp.json().await.expect("parse resources/read JSON");
    let memories_text = res_json["result"]["contents"][0]["text"]
        .as_str()
        .expect("memories resource text");
    assert!(memories_text.contains("Streamable HTTP Memory"));

    let start_res_resp = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "resources/read",
            "params": {
                "uri": "panyaforge://brain/start"
            }
        }))
        .send()
        .await
        .expect("POST resources/read panyaforge://brain/start");
    assert_eq!(start_res_resp.status(), reqwest::StatusCode::OK);
    let start_res_json: Value = start_res_resp
        .json()
        .await
        .expect("parse panyaforge://brain/start JSON");
    assert_eq!(
        start_res_json["result"]["contents"][0]["uri"],
        "panyaforge://brain/start"
    );
    let start_res_text = start_res_json["result"]["contents"][0]["text"]
        .as_str()
        .expect("panyaforge://brain/start resource text");
    assert!(
        !start_res_text.trim().is_empty(),
        "HTTP panyaforge://brain/start resource text must not be empty"
    );

    // 7. POST /mcp prompts/get (second-brain-briefing and session-start-briefing).
    let prompt_resp = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "prompts/get",
            "params": {
                "name": "second-brain-briefing",
                "arguments": { "namespace": "http_e2e" }
            }
        }))
        .send()
        .await
        .expect("POST prompts/get");
    assert_eq!(prompt_resp.status(), reqwest::StatusCode::OK);
    let prompt_json: Value = prompt_resp.json().await.expect("parse prompts/get JSON");
    let prompt_text = prompt_json["result"]["messages"][0]["content"]["text"]
        .as_str()
        .expect("prompts/get text");
    assert!(prompt_text.contains("Streamable HTTP Memory"));

    let start_prompt_resp = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "prompts/get",
            "params": {
                "name": "session-start-briefing",
                "arguments": {
                    "scope": "http_e2e",
                    "task": "Streamable HTTP MCP session briefing",
                    "lang": "en"
                }
            }
        }))
        .send()
        .await
        .expect("POST prompts/get session-start-briefing");
    assert_eq!(start_prompt_resp.status(), reqwest::StatusCode::OK);
    let start_prompt_json: Value = start_prompt_resp
        .json()
        .await
        .expect("parse session-start-briefing JSON");
    let start_prompt_text = start_prompt_json["result"]["messages"][0]["content"]["text"]
        .as_str()
        .expect("session-start-briefing HTTP prompt text");
    assert!(
        !start_prompt_text.trim().is_empty(),
        "HTTP session-start-briefing text must not be empty"
    );

    // 8. GET /mcp SSE notification stream: endpoint + ready events + live broadcast message.
    let mut sse_resp = srv
        .client
        .get(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .send()
        .await
        .expect("GET /mcp SSE stream");
    assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
    assert!(sse_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/event-stream")));
    assert_eq!(
        sse_resp
            .headers()
            .get(MCP_SESSION_ID_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some(session_id.as_str())
    );

    let mut initial_events = String::new();
    for _ in 0..8 {
        let maybe_chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
            .await
            .expect("timed out waiting for initial SSE events")
            .expect("read initial SSE chunk");
        if let Some(bytes) = maybe_chunk {
            initial_events.push_str(&String::from_utf8_lossy(&bytes));
            if initial_events.contains("event: endpoint") && initial_events.contains("event: ready")
            {
                break;
            }
        }
    }
    assert!(
        initial_events.contains("event: endpoint") && initial_events.contains("data: /mcp"),
        "missing endpoint SSE event: {initial_events}"
    );
    assert!(
        initial_events.contains("event: ready") && initial_events.contains(&session_id),
        "missing ready SSE event with session ID: {initial_events}"
    );

    srv.state.notify(
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/resources/list_changed"
        })
        .to_string(),
    );

    let mut live_events = String::new();
    for _ in 0..8 {
        let maybe_chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
            .await
            .expect("timed out waiting for live SSE broadcast")
            .expect("read live SSE chunk");
        if let Some(bytes) = maybe_chunk {
            live_events.push_str(&String::from_utf8_lossy(&bytes));
            if live_events.contains("notifications/resources/list_changed") {
                break;
            }
        }
    }
    assert!(
        live_events.contains("event: message")
            && live_events.contains("notifications/resources/list_changed"),
        "missing live broadcast SSE event: {live_events}"
    );
    drop(sse_resp);

    // 9. Verify /mcp/info telemetry counters while session is active.
    let info_mid: Value = srv
        .client
        .get(&info_url)
        .send()
        .await
        .expect("GET /mcp/info mid")
        .json()
        .await
        .expect("parse mid /mcp/info JSON");
    assert_eq!(info_mid["activeSessions"], 1);
    assert_eq!(info_mid["metrics"]["totalRequests"], 8);
    assert_eq!(info_mid["metrics"]["totalToolCalls"], 3);
    assert_eq!(info_mid["metrics"]["totalResourceReads"], 2);
    assert_eq!(info_mid["metrics"]["totalPromptGets"], 2);
    assert_eq!(info_mid["metrics"]["totalErrors"], 0);

    // 10. DELETE /mcp tears down the session cleanly (204), and follow-ups return 404.
    let del_resp = srv
        .client
        .delete(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .send()
        .await
        .expect("DELETE /mcp");
    assert_eq!(del_resp.status(), reqwest::StatusCode::NO_CONTENT);

    let stale_post = srv
        .client
        .post(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .json(&json!({ "jsonrpc": "2.0", "id": 9, "method": "ping" }))
        .send()
        .await
        .expect("POST /mcp after DELETE");
    assert_eq!(stale_post.status(), reqwest::StatusCode::NOT_FOUND);

    let stale_del = srv
        .client
        .delete(&mcp_url)
        .header(MCP_SESSION_ID_HEADER, &session_id)
        .send()
        .await
        .expect("second DELETE /mcp");
    assert_eq!(stale_del.status(), reqwest::StatusCode::NOT_FOUND);

    // 11. Final /mcp/info reflects 0 active sessions and incremented error count from stale POST.
    let info_final: Value = srv
        .client
        .get(&info_url)
        .send()
        .await
        .expect("GET /mcp/info final")
        .json()
        .await
        .expect("parse final /mcp/info JSON");
    assert_eq!(info_final["activeSessions"], 0);
    assert_eq!(info_final["metrics"]["totalRequests"], 9);
    assert_eq!(info_final["metrics"]["totalToolCalls"], 3);
    assert_eq!(info_final["metrics"]["totalResourceReads"], 2);
    assert_eq!(info_final["metrics"]["totalPromptGets"], 2);
    assert_eq!(info_final["metrics"]["totalErrors"], 1);
}

#[test]
fn e2e_universal_12_client_mcp_config_and_safe_installers() {
    let bin_str = "/usr/local/bin/panyaforge";
    let http_port = 7777u16;
    let configs = generate_mcp_client_configs(bin_str, http_port);
    assert_eq!(configs.len(), 12, "expected exactly 12 MCP client configs");

    let expected_ids: HashSet<&str> = [
        "claude_desktop",
        "claude_code",
        "codex",
        "cursor",
        "windsurf",
        "antigravity",
        "cline",
        "roo_code",
        "zed",
        "vscode_copilot",
        "gemini_cli",
        "opencode",
    ]
    .into_iter()
    .collect();

    let mut seen_ids = HashSet::with_capacity(configs.len());
    for cfg in &configs {
        assert!(
            seen_ids.insert(cfg.client_id.as_str()),
            "duplicate client_id: {}",
            cfg.client_id
        );
        assert!(
            expected_ids.contains(cfg.client_id.as_str()),
            "unexpected client_id: {}",
            cfg.client_id
        );
        assert!(!cfg.name.trim().is_empty());
        assert!(!cfg.transport.trim().is_empty());
        assert!(!cfg.config_path_hint.trim().is_empty());
        assert!(!cfg.notes_en.trim().is_empty());
        assert!(!cfg.notes_th.trim().is_empty());
        assert!(
            cfg.snippet.contains(bin_str),
            "snippet for '{}' must embed binary path: {}",
            cfg.client_id,
            cfg.snippet
        );

        match cfg.config_format.as_str() {
            "json" => {
                let parsed: Value = serde_json::from_str(&cfg.snippet).unwrap_or_else(|err| {
                    panic!(
                        "snippet for '{}' must be valid JSON ({err}): {}",
                        cfg.client_id, cfg.snippet
                    )
                });
                assert!(parsed.is_object());
            }
            "toml" => {
                assert!(
                    cfg.snippet.contains("[mcp_servers.panyaforge]"),
                    "TOML snippet must define [mcp_servers.panyaforge]"
                );
            }
            "cli" => {
                assert!(cfg.snippet.contains("claude mcp add"));
                assert!(cfg.snippet.contains("http://127.0.0.1:7777/mcp"));
            }
            other => panic!("unexpected config_format '{other}' for '{}'", cfg.client_id),
        }

        if cfg.client_id == "antigravity" {
            assert_eq!(cfg.transport, "streamable_http");
            assert!(cfg.snippet.contains("http://127.0.0.1:7777/mcp"));
        }
    }
    assert_eq!(seen_ids.len(), expected_ids.len());

    // Safe upserts in a populated fake home: preserve unrelated servers, extra keys, and .bak files.
    let tmp = tempdir().expect("create tempdir for fake home");
    let fake_home = tmp.path().join("home");
    let fake_bin = tmp.path().join("bin").join("panyaforge");
    let fake_bin_str = fake_bin.to_string_lossy().into_owned();

    let cursor_cfg = fake_home.join(".cursor").join("mcp.json");
    let windsurf_cfg = fake_home
        .join(".codeium")
        .join("windsurf")
        .join("mcp_config.json");
    let zed_cfg = fake_home.join(".config").join("zed").join("settings.json");
    let opencode_cfg = fake_home
        .join(".config")
        .join("opencode")
        .join("opencode.json");

    for path in [&cursor_cfg, &windsurf_cfg, &zed_cfg, &opencode_cfg] {
        fs::create_dir_all(path.parent().expect("config parent dir"))
            .expect("create client config dir");
    }

    let orig_cursor = serde_json::to_string_pretty(&json!({
        "editorTheme": "nord",
        "mcpServers": {
            "existing_cursor_srv": { "command": "/opt/cursor-mcp", "args": ["--serve"] }
        }
    }))
    .expect("serialize cursor config");
    let orig_windsurf = serde_json::to_string_pretty(&json!({
        "cascadeMode": "fast",
        "mcpServers": {
            "existing_windsurf_srv": { "command": "/opt/windsurf-mcp", "args": [] }
        }
    }))
    .expect("serialize windsurf config");
    let orig_zed = serde_json::to_string_pretty(&json!({
        "theme": "One Dark",
        "context_servers": {
            "existing_zed_srv": {
                "command": { "path": "/opt/zed-mcp", "args": ["stdio"], "env": {} }
            }
        }
    }))
    .expect("serialize zed config");
    let orig_opencode = serde_json::to_string_pretty(&json!({
        "model": "local",
        "mcp": {
            "existing_opencode_srv": {
                "type": "local",
                "command": ["/opt/opencode-mcp"],
                "enabled": true
            }
        }
    }))
    .expect("serialize opencode config");

    fs::write(&cursor_cfg, &orig_cursor).expect("write cursor config");
    fs::write(&windsurf_cfg, &orig_windsurf).expect("write windsurf config");
    fs::write(&zed_cfg, &orig_zed).expect("write zed config");
    fs::write(&opencode_cfg, &orig_opencode).expect("write opencode config");

    let results =
        install_extended_mcp_clients_in_home(&fake_home, &fake_bin).expect("run extended installer");
    assert_eq!(results.len(), 4);
    let ids: Vec<&str> = results.iter().map(|r| r.client_id.as_str()).collect();
    assert_eq!(ids, ["cursor", "windsurf", "zed", "opencode"]);

    let originals = [orig_cursor, orig_windsurf, orig_zed, orig_opencode];
    for (res, orig) in results.iter().zip(&originals) {
        assert!(res.installed, "{} should be installed", res.client_id);
        assert!(res.updated, "{} should report updated=true", res.client_id);
        let bak = res
            .backup_path
            .as_ref()
            .unwrap_or_else(|| panic!("{} missing backup_path", res.client_id));
        assert!(bak.is_file(), "{} backup file must exist", res.client_id);
        assert_eq!(
            fs::read_to_string(bak).expect("read backup file"),
            *orig,
            "{} backup must match original content verbatim",
            res.client_id
        );
    }

    let cursor_after: Value =
        serde_json::from_str(&fs::read_to_string(&cursor_cfg).expect("read cursor"))
            .expect("parse cursor");
    assert_eq!(cursor_after["editorTheme"], "nord");
    assert_eq!(
        cursor_after["mcpServers"]["existing_cursor_srv"],
        json!({ "command": "/opt/cursor-mcp", "args": ["--serve"] })
    );
    assert_eq!(
        cursor_after["mcpServers"]["panyaforge"],
        json!({ "command": fake_bin_str, "args": ["mcp"] })
    );

    let windsurf_after: Value =
        serde_json::from_str(&fs::read_to_string(&windsurf_cfg).expect("read windsurf"))
            .expect("parse windsurf");
    assert_eq!(windsurf_after["cascadeMode"], "fast");
    assert_eq!(
        windsurf_after["mcpServers"]["existing_windsurf_srv"],
        json!({ "command": "/opt/windsurf-mcp", "args": [] })
    );
    assert_eq!(
        windsurf_after["mcpServers"]["panyaforge"],
        json!({ "command": fake_bin_str, "args": ["mcp"] })
    );

    let zed_after: Value =
        serde_json::from_str(&fs::read_to_string(&zed_cfg).expect("read zed")).expect("parse zed");
    assert_eq!(zed_after["theme"], "One Dark");
    assert_eq!(
        zed_after["context_servers"]["existing_zed_srv"],
        json!({ "command": { "path": "/opt/zed-mcp", "args": ["stdio"], "env": {} } })
    );
    assert_eq!(
        zed_after["context_servers"]["panyaforge"],
        json!({ "source": "custom", "command": fake_bin_str, "args": ["mcp"], "env": {} })
    );

    let opencode_after: Value =
        serde_json::from_str(&fs::read_to_string(&opencode_cfg).expect("read opencode"))
            .expect("parse opencode");
    assert_eq!(opencode_after["model"], "local");
    assert_eq!(
        opencode_after["mcp"]["existing_opencode_srv"],
        json!({ "type": "local", "command": ["/opt/opencode-mcp"], "enabled": true })
    );
    assert_eq!(
        opencode_after["mcp"]["panyaforge"],
        json!({ "type": "local", "command": [fake_bin_str, "mcp"], "enabled": true })
    );

    // Absent client directories must be cleanly skipped without creating stray files.
    let sparse_tmp = tempdir().expect("create sparse fake home");
    let sparse_home = sparse_tmp.path();
    fs::create_dir_all(sparse_home.join(".cursor")).expect("create only .cursor dir");

    let sparse_results = install_extended_mcp_clients_in_home(sparse_home, &fake_bin)
        .expect("run installer on sparse home");
    assert_eq!(sparse_results.len(), 4);
    assert!(sparse_results[0].installed);
    assert!(!sparse_results[0].updated);
    assert!(sparse_results[0].backup_path.is_none());
    assert!(sparse_home.join(".cursor").join("mcp.json").is_file());

    for skipped in &sparse_results[1..] {
        assert!(
            !skipped.installed,
            "{} should be skipped when directory is absent",
            skipped.client_id
        );
        assert!(!skipped.updated);
        assert!(skipped.backup_path.is_none());
        assert!(
            !skipped.config_path.exists(),
            "{} must not create config file when skipped",
            skipped.client_id
        );
    }
}
