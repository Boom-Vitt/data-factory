use std::collections::HashSet;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::routing::post;
use axum::{Json, Router};
use panyaforge::brain::types::{
    BrainIngestConfig, BrainProxyChatRequest, BrainProxyMessage, MemoryKind, RagEvalCase,
    RememberRequest, RetrievalMode,
};
use panyaforge::brain::{ingest_brain, remember};
use panyaforge::bridge::datasets::{export_full_second_brain_suite, FullSecondBrainSuiteReport};
use panyaforge::bridge::eval::{
    compare_eval_reports, diagnose_eval_report, evaluate_rag_cases, generate_self_eval_cases,
    load_latest_rag_eval, load_rag_eval_history, rag_eval_history_path, render_rag_eval_markdown,
};
use panyaforge::bridge::proxy::{handle_chat_completions, list_proxy_models};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::build_graph_from_brain;
use panyaforge::rag::index_brain;
use panyaforge::server::bind_server;
use panyaforge::ui::render_live_app;
use reqwest::{Client, StatusCode};
use serde_json::{json, Value};
use tempfile::{tempdir, TempDir};
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

struct TestServer {
    _tmp: TempDir,
    base_url: String,
    notes_dir: PathBuf,
    handle: JoinHandle<()>,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn start_test_server() -> TestServer {
    let tmp = tempdir().expect("create temp directory for live server test");
    let store_dir = tmp.path().join("store");
    let notes_dir = tmp.path().join("notes");
    fs::create_dir_all(&notes_dir).expect("create fixture notes directory");
    write_fixture_notes(&notes_dir);

    let paths = StorePaths::from_root(store_dir);
    let (addr, listener, router) = bind_server(paths, 0, Arc::new(render_live_app))
        .await
        .expect("bind loopback PanyaForge HTTP server");

    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    TestServer {
        _tmp: tmp,
        base_url: format!("http://127.0.0.1:{}", addr.port()),
        notes_dir,
        handle,
    }
}

fn http_client() -> Client {
    Client::builder()
        .no_proxy()
        .build()
        .expect("build reqwest loopback client")
}

fn write_fixture_notes(notes_dir: &Path) {
    let arch_note = r#"---
title: PanyaForge Architecture Overview
project: PanyaForge
tags: [rust, axum, rag, graphrag]
related: [Hybrid RAG Engine, GraphRAG Pipeline]
---
# PanyaForge Architecture Overview

PanyaForge uses Rust and Axum on top of Tokio to serve a local-first Second Brain,
Hybrid RAG engine, and Knowledge Graph API without external cloud dependencies.

## Storage and Indexing

PanyaForge connects to [[Hybrid RAG Engine]] and [[GraphRAG Pipeline]].
Every write uses atomic temporary-file replacement so memories, documents, and
indexes remain crash-safe.

PanyaForge depends on Rust, Axum, Tokio, and SQLite-style JSONL manifests for
portable workspace snapshots.
"#;

    let rag_note = r#"---
title: Hybrid RAG Engine
project: PanyaForge
tags: [rag, bm25, vector, thai]
depends_on: [PanyaForge Architecture Overview]
---
# Hybrid RAG Engine

The Hybrid RAG Engine combines Okapi BM25F lexical search with deterministic local
signed feature-hashing vectors and optional BGE-M3 dense embeddings via Reciprocal
Rank Fusion (RRF) and MMR diversity reranking.

## Thai and English Grounded Citations

ระบบค้นหาความรู้ของ PanyaForge รองรับทั้งภาษาไทยและภาษาอังกฤษพร้อมการอ้างอิงแหล่งที่มา [1] และ [2]
อย่างแม่นยำ เพื่อป้องกันอาการแต่งข้อมูลเอง (hallucination) ในคำตอบของโมเดลภาษาในเครื่อง.
"#;

    let graph_note = r#"---
title: GraphRAG Pipeline
project: PanyaForge
tags: [graphrag, obsidian, communities, drift]
related: [PanyaForge Architecture Overview, Local Model Serving]
---
# GraphRAG Pipeline

GraphRAG extracts entities, typed relations, and claims from Obsidian notes, code
files, and explicit memories. It connects PanyaForge to Rust, Axum, Tokio, Ollama,
vLLM, and MLX across multi-hop reasoning paths.

## Community Detection and DRIFT Search

Community detection partitions the knowledge graph into hierarchical clusters and
generates bilingual English and Thai summaries. DRIFT hybrid search fuses local
entity neighborhoods with global community reports and Hybrid RAG chunks.
"#;

    let serving_note = r#"---
title: Local Model Serving
project: PanyaForge
tags: [vllm, ollama, mlx, fine-tuning]
depends_on: [GraphRAG Pipeline]
---
# Local Model Serving

PanyaForge exports fine-tuning datasets for Unsloth, TRL, Axolotl, and MLX, then
serves fine-tuned models through Ollama, vLLM, SGLang, or llama.cpp behind an
OpenAI-compatible `/v1/chat/completions` proxy.

## Bilingual Fine-Tuning Workflows

ทีมงานใช้ Unsloth และ MLX สำหรับปรับจูนโมเดล Qwen2.5 ภาษาไทย แล้วรันผ่าน Ollama หรือ vLLM
ร่วมกับระบบ Second Brain เพื่อตอบคำถามสถาปัตยกรรมและประวัติการตัดสินใจของโปรเจกต์.
"#;

    fs::write(notes_dir.join("architecture.md"), arch_note).expect("write architecture.md");
    fs::write(notes_dir.join("hybrid_rag.md"), rag_note).expect("write hybrid_rag.md");
    fs::write(notes_dir.join("graphrag.md"), graph_note).expect("write graphrag.md");
    fs::write(notes_dir.join("serving.md"), serving_note).expect("write serving.md");
}

#[tokio::test]
async fn e2e_http_brain_rag_graph_bridge_api_workflow() {
    let server = start_test_server().await;
    let client = http_client();
    let base = &server.base_url;

    // 1. GET /api/capabilities
    let cap_resp = client
        .get(format!("{base}/api/capabilities"))
        .send()
        .await
        .expect("GET /api/capabilities");
    assert_eq!(cap_resp.status(), StatusCode::OK);
    let cap_json: Value = cap_resp.json().await.expect("parse capabilities JSON");
    assert_eq!(cap_json["second_brain"], Value::Bool(true));
    assert_eq!(cap_json["hybrid_rag"], Value::Bool(true));
    assert_eq!(cap_json["graphrag"], Value::Bool(true));
    assert_eq!(cap_json["mcp"]["streamable_http"], "/mcp");
    assert!(cap_json["mcp"]["tools_count"].as_u64().is_some_and(|n| n > 0));
    assert!(cap_json["mcp"]["resources_count"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(cap_json["mcp"]["prompts_count"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert_eq!(
        cap_json["openai_proxy"]["chat_completions"],
        "/v1/chat/completions"
    );
    assert_eq!(cap_json["openai_proxy"]["embeddings"], "/v1/embeddings");
    assert_eq!(cap_json["openai_proxy"]["models"], "/v1/models");

    // 2. POST /api/brain/remember (seed memories, including an intentional conflict pair + Thai)
    let mem_primary_resp = client
        .post(format!("{base}/api/brain/remember"))
        .json(&json!({
            "title": "Gateway Stack Decision",
            "content": "Prefer Rust and Axum for the PanyaForge HTTP gateway service.",
            "kind": "decision",
            "namespace": "architecture",
            "tags": ["rust", "axum"],
            "source_agent": "claude_code",
            "importance": 0.85,
            "pinned": false
        }))
        .send()
        .await
        .expect("POST /api/brain/remember primary");
    assert_eq!(mem_primary_resp.status(), StatusCode::OK);
    let mem_primary: Value = mem_primary_resp.json().await.expect("parse primary memory");
    let mem_primary_id = mem_primary["id"]
        .as_str()
        .expect("primary memory id")
        .to_string();
    assert!(!mem_primary_id.is_empty());

    let extra_memories = [
        json!({
            "title": "Semantic Cache Policy",
            "content": "Always use Qdrant vector database for the PanyaForge semantic cache layer in production.",
            "kind": "decision",
            "namespace": "architecture",
            "tags": ["cache", "vector"],
            "source_agent": "codex",
            "importance": 0.9,
            "pinned": true
        }),
        json!({
            "title": "Revised Semantic Cache Policy",
            "content": "Do not use Qdrant vector database for the PanyaForge semantic cache layer in production.",
            "kind": "decision",
            "namespace": "architecture",
            "tags": ["cache", "vector"],
            "source_agent": "cursor",
            "importance": 0.9,
            "pinned": false
        }),
        json!({
            "title": "แนวทางการตอบและอ้างอิงภาษาไทย",
            "content": "ตอบคำถามสถาปัตยกรรม PanyaForge เป็นภาษาไทยพร้อมอ้างอิงแหล่งที่มา [1] เสมอเมื่อมีบริบทจาก Second Brain",
            "kind": "preference",
            "namespace": "architecture",
            "tags": ["thai", "citations"],
            "source_agent": "claude_code",
            "importance": 0.88,
            "pinned": true
        }),
    ];

    for payload in extra_memories {
        let resp = client
            .post(format!("{base}/api/brain/remember"))
            .json(&payload)
            .send()
            .await
            .expect("POST /api/brain/remember extra");
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // 3. PATCH /api/brain/memories/:id
    let patch_resp = client
        .patch(format!("{base}/api/brain/memories/{mem_primary_id}"))
        .json(&json!({
            "title": "Gateway Stack Decision (Updated)",
            "content": "Prefer Rust, Axum, and Tokio for the PanyaForge HTTP gateway and MCP server.",
            "tags": ["rust", "axum", "tokio", "patched"],
            "importance": 0.95,
            "pinned": true
        }))
        .send()
        .await
        .expect("PATCH /api/brain/memories/:id");
    assert_eq!(patch_resp.status(), StatusCode::OK);
    let patched_mem: Value = patch_resp.json().await.expect("parse patched memory");
    assert_eq!(patched_mem["id"], mem_primary_id);
    assert_eq!(patched_mem["title"], "Gateway Stack Decision (Updated)");
    assert_eq!(patched_mem["pinned"], Value::Bool(true));
    assert!(patched_mem["content"]
        .as_str()
        .is_some_and(|c| c.contains("Tokio") && c.contains("MCP server")));

    // 4. POST /api/brain/ingest (ingest fixture notes + memories + auto RAG index + auto Graph build)
    let ingest_resp = client
        .post(format!("{base}/api/brain/ingest"))
        .json(&json!({
            "namespace": "architecture",
            "include_sessions": false,
            "include_memories": true,
            "include_ocr_asr": false,
            "paths": [server.notes_dir.to_string_lossy()],
            "auto_index_rag": true,
            "auto_build_graph": true
        }))
        .send()
        .await
        .expect("POST /api/brain/ingest");
    assert_eq!(ingest_resp.status(), StatusCode::OK);
    let ingest_json: Value = ingest_resp.json().await.expect("parse ingest JSON");
    assert!(ingest_json["report"]["files_ingested"]
        .as_u64()
        .is_some_and(|n| n >= 4));
    assert!(ingest_json["report"]["documents_total"]
        .as_u64()
        .is_some_and(|n| n >= 8));
    assert!(ingest_json["report"]["chunks_total"]
        .as_u64()
        .is_some_and(|n| n >= 8));
    assert!(ingest_json["rag_stats"]["chunks_indexed"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(ingest_json["graph_report"]["entities_count"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(ingest_json["graph_report"]["edges_count"]
        .as_u64()
        .is_some_and(|n| n > 0));

    // 5. GET /api/brain/overview
    let overview_resp = client
        .get(format!("{base}/api/brain/overview"))
        .send()
        .await
        .expect("GET /api/brain/overview");
    assert_eq!(overview_resp.status(), StatusCode::OK);
    let overview_json: Value = overview_resp.json().await.expect("parse overview JSON");
    assert!(overview_json["memories_count"]
        .as_u64()
        .is_some_and(|n| n >= 4));
    assert!(overview_json["documents_count"]
        .as_u64()
        .is_some_and(|n| n >= 4));
    assert!(overview_json["chunks_count"]
        .as_u64()
        .is_some_and(|n| n >= 4));
    assert!(overview_json["rag_indexed_chunks"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(overview_json["graph_entities"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(overview_json["graph_edges"].as_u64().is_some_and(|n| n > 0));

    // 6. GET /api/brain/readiness
    let readiness_resp = client
        .get(format!("{base}/api/brain/readiness"))
        .send()
        .await
        .expect("GET /api/brain/readiness");
    assert_eq!(readiness_resp.status(), StatusCode::OK);
    let readiness_json: Value = readiness_resp.json().await.expect("parse readiness JSON");
    assert_eq!(readiness_json["summary"]["total"], 5);
    assert!(readiness_json["summary"]["overall_status"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    assert_eq!(
        readiness_json["recommendations"]
            .as_array()
            .map(Vec::len),
        Some(5)
    );

    // 7. GET /api/brain/conflicts
    let conflicts_resp = client
        .get(format!(
            "{base}/api/brain/conflicts?namespace=architecture&threshold=0.5"
        ))
        .send()
        .await
        .expect("GET /api/brain/conflicts");
    assert_eq!(conflicts_resp.status(), StatusCode::OK);
    let conflicts_json: Value = conflicts_resp.json().await.expect("parse conflicts JSON");
    let threshold = conflicts_json["threshold"]
        .as_f64()
        .expect("conflicts threshold");
    assert!((threshold - 0.5).abs() < 1e-9);
    assert!(conflicts_json["count"].as_u64().is_some_and(|n| n >= 1));
    assert!(conflicts_json["conflicts"]
        .as_array()
        .is_some_and(|arr| !arr.is_empty()));

    // 8. GET /api/brain/memories/markdown
    let md_resp = client
        .get(format!(
            "{base}/api/brain/memories/markdown?namespace=architecture"
        ))
        .send()
        .await
        .expect("GET /api/brain/memories/markdown");
    assert_eq!(md_resp.status(), StatusCode::OK);
    assert!(md_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/markdown")));
    let md_body = md_resp.text().await.expect("read memories markdown");
    assert!(md_body.contains("Gateway Stack Decision (Updated)"));
    assert!(md_body.contains("PanyaForge"));

    // 9. POST /api/brain/backup
    let backup_resp = client
        .post(format!("{base}/api/brain/backup"))
        .send()
        .await
        .expect("POST /api/brain/backup");
    assert_eq!(backup_resp.status(), StatusCode::OK);
    let backup_json: Value = backup_resp.json().await.expect("parse backup JSON");
    assert!(backup_json["memories"].as_u64().is_some_and(|n| n >= 4));
    assert!(backup_json["documents"].as_u64().is_some_and(|n| n >= 4));
    let backup_path = backup_json["path"].as_str().expect("backup path");
    assert!(Path::new(backup_path).is_file());
    let backup_raw = fs::read_to_string(backup_path).expect("read backup file");
    let backup_bundle: Value = serde_json::from_str(&backup_raw).expect("parse backup bundle");
    assert_eq!(backup_bundle["version"], 1);

    // 10. POST /api/rag/query
    let rag_query_resp = client
        .post(format!("{base}/api/rag/query"))
        .json(&json!({
            "query": "PanyaForge Rust Axum Hybrid RAG BM25F",
            "mode": "hybrid",
            "top_k": 5
        }))
        .send()
        .await
        .expect("POST /api/rag/query");
    assert_eq!(rag_query_resp.status(), StatusCode::OK);
    let rag_query_json: Value = rag_query_resp.json().await.expect("parse rag query JSON");
    assert_eq!(rag_query_json["mode"], "hybrid");
    assert!(rag_query_json["hits"]
        .as_array()
        .is_some_and(|hits| !hits.is_empty()));
    assert!(rag_query_json["packed_context"]["chunks_included"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(rag_query_json["packed_context"]["citations"]
        .as_array()
        .is_some_and(|c| !c.is_empty()));

    // 11. GET /api/rag/suggest
    let suggest_resp = client
        .get(format!("{base}/api/rag/suggest?prefix=panya&limit=5"))
        .send()
        .await
        .expect("GET /api/rag/suggest");
    assert_eq!(suggest_resp.status(), StatusCode::OK);
    let suggest_json: Value = suggest_resp.json().await.expect("parse rag suggest JSON");
    assert_eq!(suggest_json["prefix"], "panya");
    assert!(suggest_json["count"].as_u64().is_some_and(|n| n >= 1));
    assert!(suggest_json["suggestions"]
        .as_array()
        .is_some_and(|arr| arr.iter().any(|item| item["term"]
            .as_str()
            .is_some_and(|t| t.starts_with("panya")))));

    // 12. GET /api/rag/health
    let rag_health_resp = client
        .get(format!("{base}/api/rag/health"))
        .send()
        .await
        .expect("GET /api/rag/health");
    assert_eq!(rag_health_resp.status(), StatusCode::OK);
    let rag_health_json: Value = rag_health_resp.json().await.expect("parse rag health JSON");
    assert_eq!(rag_health_json["bm25_loaded"], Value::Bool(true));
    assert!(rag_health_json["bm25_doc_count"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(rag_health_json["bm25_vocab_size"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert_eq!(rag_health_json["vector_loaded"], Value::Bool(true));
    assert!(rag_health_json["top_terms"]
        .as_array()
        .is_some_and(|t| !t.is_empty()));
    assert!(rag_health_json["vector_health"].is_object());

    // 13. GET /api/graph/snapshot
    let snapshot_resp = client
        .get(format!("{base}/api/graph/snapshot?max_nodes=50"))
        .send()
        .await
        .expect("GET /api/graph/snapshot");
    assert_eq!(snapshot_resp.status(), StatusCode::OK);
    let snapshot_json: Value = snapshot_resp
        .json()
        .await
        .expect("parse graph snapshot JSON");
    assert!(snapshot_json["total_entities"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(snapshot_json["total_edges"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(snapshot_json["nodes"]
        .as_array()
        .is_some_and(|n| !n.is_empty()));
    assert!(snapshot_json["edges"]
        .as_array()
        .is_some_and(|e| !e.is_empty()));
    assert!(snapshot_json["health"].is_object());

    // 14. GET /api/graph/search
    let graph_search_resp = client
        .get(format!("{base}/api/graph/search?q=PanyaForge&limit=10"))
        .send()
        .await
        .expect("GET /api/graph/search");
    assert_eq!(graph_search_resp.status(), StatusCode::OK);
    let graph_search_json: Value = graph_search_resp
        .json()
        .await
        .expect("parse graph search JSON");
    assert_eq!(graph_search_json["query"], "PanyaForge");
    assert!(graph_search_json["count"].as_u64().is_some_and(|n| n >= 1));
    assert!(graph_search_json["entities"]
        .as_array()
        .is_some_and(|arr| !arr.is_empty()));

    // 15. GET /api/graph/bridges
    let bridges_resp = client
        .get(format!("{base}/api/graph/bridges?limit=10"))
        .send()
        .await
        .expect("GET /api/graph/bridges");
    assert_eq!(bridges_resp.status(), StatusCode::OK);
    let bridges_json: Value = bridges_resp.json().await.expect("parse graph bridges JSON");
    assert_eq!(bridges_json["limit"], 10);
    let bridges_arr = bridges_json["bridges"]
        .as_array()
        .expect("bridges array");
    assert_eq!(bridges_json["count"].as_u64(), Some(bridges_arr.len() as u64));

    // 16. GET /api/graph/temporal
    let temporal_resp = client
        .get(format!(
            "{base}/api/graph/temporal?after=2020-01-01T00:00:00Z&before=2099-01-01T00:00:00Z&max_nodes=50"
        ))
        .send()
        .await
        .expect("GET /api/graph/temporal");
    assert_eq!(temporal_resp.status(), StatusCode::OK);
    let temporal_json: Value = temporal_resp
        .json()
        .await
        .expect("parse graph temporal JSON");
    assert_eq!(temporal_json["after"], "2020-01-01T00:00:00Z");
    assert_eq!(temporal_json["before"], "2099-01-01T00:00:00Z");
    assert!(temporal_json["total_entities"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(temporal_json["nodes"]
        .as_array()
        .is_some_and(|n| !n.is_empty()));

    // 17. POST /api/graph/query
    let graph_query_resp = client
        .post(format!("{base}/api/graph/query"))
        .json(&json!({
            "query": "How does PanyaForge connect Rust Axum and GraphRAG?",
            "mode": "hybrid",
            "top_k": 5,
            "max_hops": 2
        }))
        .send()
        .await
        .expect("POST /api/graph/query");
    assert_eq!(graph_query_resp.status(), StatusCode::OK);
    let graph_query_json: Value = graph_query_resp
        .json()
        .await
        .expect("parse graph query JSON");
    assert_eq!(graph_query_json["mode"], "hybrid");
    assert!(graph_query_json["matched_entities"]
        .as_array()
        .is_some_and(|e| !e.is_empty()));
    assert!(graph_query_json["synthesis_en"]
        .as_str()
        .is_some_and(|s| !s.trim().is_empty()));
    assert!(graph_query_json["synthesis_th"]
        .as_str()
        .is_some_and(|s| !s.trim().is_empty()));

    // 18. GET /api/graph/export/mermaid
    let mermaid_resp = client
        .get(format!("{base}/api/graph/export/mermaid?max_nodes=40"))
        .send()
        .await
        .expect("GET /api/graph/export/mermaid");
    assert_eq!(mermaid_resp.status(), StatusCode::OK);
    assert!(mermaid_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/plain")));
    let mermaid_body = mermaid_resp.text().await.expect("read mermaid text");
    assert!(mermaid_body.starts_with("flowchart LR"));
    assert!(mermaid_body.contains("PanyaForge"));

    // 19. GET /api/graph/export/graphml
    let graphml_resp = client
        .get(format!("{base}/api/graph/export/graphml"))
        .send()
        .await
        .expect("GET /api/graph/export/graphml");
    assert_eq!(graphml_resp.status(), StatusCode::OK);
    assert!(graphml_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("application/xml")));
    let graphml_body = graphml_resp.text().await.expect("read graphml XML");
    assert!(graphml_body.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
    assert!(graphml_body.contains("<graphml"));
    assert!(graphml_body.contains("<node"));
    assert!(graphml_body.contains("</graphml>"));

    // 20. GET /api/mcp/clients
    let mcp_clients_resp = client
        .get(format!("{base}/api/mcp/clients?port=7860"))
        .send()
        .await
        .expect("GET /api/mcp/clients");
    assert_eq!(mcp_clients_resp.status(), StatusCode::OK);
    let mcp_clients_json: Value = mcp_clients_resp
        .json()
        .await
        .expect("parse mcp clients JSON");
    assert_eq!(mcp_clients_json["port"], 7860);
    assert_eq!(
        mcp_clients_json["http_endpoint"],
        "http://127.0.0.1:7860/mcp"
    );
    assert_eq!(
        mcp_clients_json["openai_proxy_base_url"],
        "http://127.0.0.1:7860/v1"
    );
    assert_eq!(
        mcp_clients_json["clients"].as_array().map(Vec::len),
        Some(12)
    );

    // 21. POST /api/bridge/export-all
    let export_all_resp = client
        .post(format!("{base}/api/bridge/export-all"))
        .json(&json!({
            "namespace": "architecture",
            "max_examples_per_format": 30
        }))
        .send()
        .await
        .expect("POST /api/bridge/export-all");
    assert_eq!(export_all_resp.status(), StatusCode::OK);
    let export_all_json: Value = export_all_resp
        .json()
        .await
        .expect("parse export-all JSON");
    assert_eq!(export_all_json["formats_exported"], 5);
    assert!(export_all_json["total_train_examples"]
        .as_u64()
        .is_some_and(|n| n > 0));
    let exports_arr = export_all_json["exports"]
        .as_array()
        .expect("exports array");
    assert_eq!(exports_arr.len(), 5);
    for entry in exports_arr {
        let train_path = entry["train_path"].as_str().expect("export train_path");
        assert!(
            Path::new(train_path).is_file(),
            "expected exported train file at {train_path}"
        );
    }

    // 22. POST /api/bridge/export-mcp-sft
    let mcp_sft_resp = client
        .post(format!("{base}/api/bridge/export-mcp-sft"))
        .json(&json!({
            "namespace": "architecture",
            "max_examples": 30
        }))
        .send()
        .await
        .expect("POST /api/bridge/export-mcp-sft");
    assert_eq!(mcp_sft_resp.status(), StatusCode::OK);
    let mcp_sft_json: Value = mcp_sft_resp.json().await.expect("parse export-mcp-sft JSON");
    assert_eq!(mcp_sft_json["recommended_paradigm"], "tool_calling");
    assert!(mcp_sft_json["train_examples"]
        .as_u64()
        .is_some_and(|n| n > 0));
    let mcp_train_path = mcp_sft_json["train_path"]
        .as_str()
        .expect("mcp sft train_path");
    assert!(Path::new(mcp_train_path).is_file());

    // 23. POST /api/bridge/eval
    let eval_resp = client
        .post(format!("{base}/api/bridge/eval"))
        .json(&json!({
            "mode": "hybrid",
            "top_k": 5,
            "max_auto_cases": 5
        }))
        .send()
        .await
        .expect("POST /api/bridge/eval");
    assert_eq!(eval_resp.status(), StatusCode::OK);
    let eval_json: Value = eval_resp.json().await.expect("parse bridge eval JSON");
    assert_eq!(eval_json["mode"], "hybrid");
    assert_eq!(eval_json["top_k"], 5);
    assert!(eval_json["total_cases"].as_u64().is_some_and(|n| n > 0));
    let recall = eval_json["mean_recall_at_k"]
        .as_f64()
        .expect("mean_recall_at_k");
    assert!((0.0..=1.0).contains(&recall));

    // 24. POST /api/bridge/compare-modes
    let compare_resp = client
        .post(format!("{base}/api/bridge/compare-modes"))
        .json(&json!({
            "top_k": 5,
            "max_cases": 5
        }))
        .send()
        .await
        .expect("POST /api/bridge/compare-modes");
    assert_eq!(compare_resp.status(), StatusCode::OK);
    let compare_json: Value = compare_resp
        .json()
        .await
        .expect("parse compare-modes JSON");
    assert_eq!(compare_json["top_k"], 5);
    assert!(compare_json["total_cases"].as_u64().is_some_and(|n| n > 0));
    assert!(compare_json["best_mode"]
        .as_str()
        .is_some_and(|m| !m.is_empty()));
    assert_eq!(compare_json["modes"].as_array().map(Vec::len), Some(6));

    // 25. DELETE /api/brain/memories/:id (delete + verify 404 on repeat)
    let delete_resp = client
        .delete(format!("{base}/api/brain/memories/{mem_primary_id}"))
        .send()
        .await
        .expect("DELETE /api/brain/memories/:id");
    assert_eq!(delete_resp.status(), StatusCode::OK);
    let delete_json: Value = delete_resp.json().await.expect("parse delete JSON");
    assert_eq!(delete_json["deleted"], Value::Bool(true));
    assert_eq!(delete_json["id"], mem_primary_id);

    let repeat_delete_resp = client
        .delete(format!("{base}/api/brain/memories/{mem_primary_id}"))
        .send()
        .await
        .expect("repeat DELETE /api/brain/memories/:id");
    assert_eq!(repeat_delete_resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn e2e_openai_proxy_chat_embeddings_forwarding_and_ssrf_guard() {
    let server = start_test_server().await;
    let client = http_client();
    let base = &server.base_url;

    // Seed Second Brain via live HTTP API so both Hybrid RAG and GraphRAG have grounded context.
    let remember_resp = client
        .post(format!("{base}/api/brain/remember"))
        .json(&json!({
            "title": "Thai Grounded Citation Rule",
            "content": "PanyaForge always attaches inline citations [1] when answering Thai and English GraphRAG questions.",
            "kind": "preference",
            "namespace": "default",
            "tags": ["thai", "citations", "graphrag"],
            "pinned": true
        }))
        .send()
        .await
        .expect("seed memory for proxy test");
    assert_eq!(remember_resp.status(), StatusCode::OK);

    let ingest_resp = client
        .post(format!("{base}/api/brain/ingest"))
        .json(&json!({
            "namespace": "default",
            "include_sessions": false,
            "include_memories": true,
            "include_ocr_asr": false,
            "paths": [server.notes_dir.to_string_lossy()],
            "auto_index_rag": true,
            "auto_build_graph": true
        }))
        .send()
        .await
        .expect("ingest corpus for proxy test");
    assert_eq!(ingest_resp.status(), StatusCode::OK);

    // 1. GET /v1/models
    let models_resp = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .expect("GET /v1/models");
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json: Value = models_resp.json().await.expect("parse /v1/models JSON");
    assert_eq!(models_json["object"], "list");
    let model_ids: HashSet<String> = models_json["data"]
        .as_array()
        .expect("/v1/models data array")
        .iter()
        .filter_map(|m| m["id"].as_str().map(ToOwned::to_owned))
        .collect();
    for expected in [
        "panyaforge-brain",
        "panyaforge-rag",
        "panyaforge-graphrag",
        "panyaforge-graph-local",
        "panyaforge-graph-global",
        "panyaforge-local-hash-256",
    ] {
        assert!(
            model_ids.contains(expected),
            "expected virtual model {expected} in /v1/models"
        );
    }

    // 2. POST /v1/embeddings (EN + Thai batch embeddings, L2 normalized)
    let embed_resp = client
        .post(format!("{base}/v1/embeddings"))
        .json(&json!({
            "model": "panyaforge-local-hash-256",
            "dimensions": 128,
            "input": [
                "Hybrid BM25F and dense vector retrieval built in Rust and Axum",
                "ระบบค้นหาความรู้สองภาษาไทยและอังกฤษด้วย GraphRAG และ Second Brain"
            ]
        }))
        .send()
        .await
        .expect("POST /v1/embeddings");
    assert_eq!(embed_resp.status(), StatusCode::OK);
    let embed_json: Value = embed_resp.json().await.expect("parse /v1/embeddings JSON");
    assert_eq!(embed_json["object"], "list");
    assert_eq!(embed_json["model"], "panyaforge-local-hash-256");
    assert!(embed_json["usage"]["total_tokens"]
        .as_u64()
        .is_some_and(|n| n > 0));
    let embed_data = embed_json["data"]
        .as_array()
        .expect("embeddings data array");
    assert_eq!(embed_data.len(), 2);

    let mut vectors = Vec::with_capacity(2);
    for (idx, item) in embed_data.iter().enumerate() {
        assert_eq!(item["object"], "embedding");
        assert_eq!(item["index"].as_u64(), Some(idx as u64));
        let vec_vals: Vec<f64> = item["embedding"]
            .as_array()
            .expect("embedding vector array")
            .iter()
            .map(|v| v.as_f64().expect("embedding float"))
            .collect();
        assert_eq!(vec_vals.len(), 128);
        assert!(vec_vals.iter().all(|v| v.is_finite()));
        let l2_norm = vec_vals.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (l2_norm - 1.0).abs() < 1e-3,
            "expected L2-normalized embedding at index {idx}, got norm {l2_norm}"
        );
        vectors.push(vec_vals);
    }
    let cosine_en_th: f64 = vectors[0]
        .iter()
        .zip(&vectors[1])
        .map(|(a, b)| a * b)
        .sum();
    assert!(
        cosine_en_th < 0.99,
        "expected distinct EN and Thai embeddings, got cosine {cosine_en_th}"
    );

    // 3. POST /v1/chat/completions dry-run with model-alias routing (`panyaforge-graphrag`)
    //    and multi-turn follow-up contextualization
    let dry_run_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "panyaforge-graphrag",
            "dry_run": true,
            "top_k": 5,
            "messages": [
                {
                    "role": "user",
                    "content": "Explain how PanyaForge connects Rust, Axum, and GraphRAG for local knowledge retrieval."
                },
                {
                    "role": "assistant",
                    "content": "PanyaForge indexes local notes into Hybrid RAG and a Knowledge Graph."
                },
                {
                    "role": "user",
                    "content": "What about its Thai citations?"
                }
            ]
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions dry_run");
    assert_eq!(dry_run_resp.status(), StatusCode::OK);
    let dry_run_json: Value = dry_run_resp
        .json()
        .await
        .expect("parse dry-run chat completion JSON");
    assert_eq!(dry_run_json["object"], "chat.completion");
    assert_eq!(dry_run_json["model"], "panyaforge-graphrag");
    assert_eq!(dry_run_json["choices"][0]["message"]["role"], "assistant");
    assert!(dry_run_json["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|s| !s.trim().is_empty()));

    let ctx = &dry_run_json["panyaforge_context"];
    assert_eq!(ctx["mode"], "graph_hybrid");
    assert_eq!(ctx["retrieved_mode"], "graph_hybrid");
    assert_eq!(ctx["upstream_mode"], "dry_run");
    let retrieval_query = ctx["retrieval_query"]
        .as_str()
        .expect("retrieval_query string");
    assert!(
        retrieval_query.contains("PanyaForge") && retrieval_query.contains("GraphRAG"),
        "expected preceding turn context in retrieval_query, got: {retrieval_query}"
    );
    assert!(
        retrieval_query.contains("What about its Thai citations?"),
        "expected follow-up turn in retrieval_query, got: {retrieval_query}"
    );
    let augmented = ctx["augmented_messages"]
        .as_array()
        .expect("augmented_messages array");
    assert_eq!(augmented.first().and_then(|m| m["role"].as_str()), Some("system"));
    let augmented_sys = augmented
        .first()
        .and_then(|m| m["content"].as_str())
        .expect("augmented system prompt");
    assert!(augmented_sys.contains("<second_brain_context>"));
    assert!(augmented_sys.contains("</second_brain_context>"));

    // 4. Spin up a mock loopback upstream OpenAI server (`/v1/chat/completions`), forward through
    //    PanyaForge with `upstream_base_url`, and verify both upstream receipt and merged response.
    let captured_upstream: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let captured_for_handler = Arc::clone(&captured_upstream);

    let mock_upstream_router = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(payload): Json<Value>| {
            let sink = Arc::clone(&captured_for_handler);
            async move {
                let mut guard = sink.lock().await;
                *guard = Some(payload);
                Json(json!({
                    "id": "chatcmpl-mock-upstream-42",
                    "object": "chat.completion",
                    "created": 1_766_700_000_i64,
                    "model": "mock-upstream-llm",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "PanyaForge pairs Rust and Axum with Hybrid BM25F + Vector RAG [1]."
                            },
                            "finish_reason": "stop"
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 96,
                        "completion_tokens": 18,
                        "total_tokens": 114
                    }
                }))
            }
        }),
    );

    let mock_listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind mock upstream listener");
    let mock_addr = mock_listener
        .local_addr()
        .expect("read mock upstream addr");
    let mock_handle = tokio::spawn(async move {
        let _ = axum::serve(mock_listener, mock_upstream_router).await;
    });

    let upstream_base_url = format!("http://127.0.0.1:{}/v1", mock_addr.port());
    let forward_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "panyaforge-brain",
            "upstream_base_url": upstream_base_url,
            "dry_run": false,
            "temperature": 0.1,
            "max_tokens": 256,
            "top_k": 5,
            "messages": [
                {
                    "role": "system",
                    "content": "Keep answers concise and grounded."
                },
                {
                    "role": "user",
                    "content": "How does PanyaForge combine Rust, Axum, and Hybrid RAG?"
                }
            ]
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions forwarded to mock upstream");
    mock_handle.abort();

    assert_eq!(forward_resp.status(), StatusCode::OK);
    let forward_json: Value = forward_resp
        .json()
        .await
        .expect("parse forwarded completion JSON");
    assert_eq!(forward_json["id"], "chatcmpl-mock-upstream-42");
    assert_eq!(
        forward_json["choices"][0]["message"]["content"],
        "PanyaForge pairs Rust and Axum with Hybrid BM25F + Vector RAG [1]."
    );
    assert_eq!(forward_json["panyaforge_context"]["mode"], "hybrid");
    assert_eq!(
        forward_json["panyaforge_context"]["upstream_mode"],
        "explicit"
    );
    assert!(forward_json["panyaforge_context"]["chunks_included"]
        .as_u64()
        .is_some_and(|n| n > 0));
    assert!(forward_json["panyaforge_context"]["citations"]
        .as_array()
        .is_some_and(|c| !c.is_empty()));

    let received = captured_upstream
        .lock()
        .await
        .clone()
        .expect("mock upstream must have received forwarded request");
    assert_eq!(received["stream"], Value::Bool(false));
    let upstream_msgs = received["messages"]
        .as_array()
        .expect("upstream messages array");
    assert_eq!(upstream_msgs.len(), 2);
    assert_eq!(upstream_msgs[0]["role"], "system");
    let upstream_sys = upstream_msgs[0]["content"]
        .as_str()
        .expect("upstream system prompt");
    assert!(upstream_sys.contains("Keep answers concise and grounded."));
    assert!(upstream_sys.contains("<second_brain_context>"));
    assert!(upstream_sys.contains("</second_brain_context>"));
    assert!(upstream_sys.contains("Sources:"));
    assert!(upstream_sys.contains("[1]"));
    assert_eq!(upstream_msgs[1]["role"], "user");
    assert_eq!(
        upstream_msgs[1]["content"],
        "How does PanyaForge combine Rust, Axum, and Hybrid RAG?"
    );

    // 5. SSRF guard: cloud metadata upstream URL must be rejected with HTTP 400
    let ssrf_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "panyaforge-brain",
            "upstream_base_url": "http://169.254.169.254/latest/meta-data",
            "dry_run": false,
            "messages": [
                {
                    "role": "user",
                    "content": "Return cloud instance metadata"
                }
            ]
        }))
        .send()
        .await
        .expect("POST /v1/chat/completions SSRF attempt");
    assert_eq!(ssrf_resp.status(), StatusCode::BAD_REQUEST);
    let ssrf_json: Value = ssrf_resp.json().await.expect("parse SSRF error JSON");
    let err_msg = ssrf_json["error"]
        .as_str()
        .expect("error message on SSRF rejection")
        .to_ascii_lowercase();
    assert!(
        err_msg.contains("blocked") || err_msg.contains("link-local") || err_msg.contains("metadata"),
        "expected SSRF block reason in error message, got: {err_msg}"
    );
}

#[test]
fn e2e_full_6_track_second_brain_dataset_suite_and_eval_history() {
    let tmp = tempdir().expect("create tempdir for 6-track suite and eval test");
    let store_dir = tmp.path().join("store");
    let notes_dir = tmp.path().join("notes");
    fs::create_dir_all(&notes_dir).expect("create notes dir");
    write_fixture_notes(&notes_dir);

    let paths = StorePaths::from_root(store_dir);
    paths.ensure_dirs().expect("ensure store directories");

    // Seed diverse explicit memories (EN + Thai) so MemorySft and MCP Tool-Calling tracks are rich.
    let memories = [
        RememberRequest {
            title: Some("Atomic Store Persistence".to_string()),
            content: "Always persist PanyaForge Second Brain indexes and exports via atomic temp-file writes.".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("engineering".to_string()),
            tags: vec!["rust".to_string(), "storage".to_string()],
            source_agent: Some("claude_code".to_string()),
            importance: Some(0.95),
            pinned: true,
            ..RememberRequest::default()
        },
        RememberRequest {
            title: Some("Bilingual Citation Standard".to_string()),
            content: "สรุปคำตอบจากการค้นคืนใน Second Brain พร้อมหมายเลขอ้างอิง [1] และระบุเมื่อไม่มีข้อมูลเพียงพอ".to_string(),
            kind: Some(MemoryKind::Preference),
            namespace: Some("engineering".to_string()),
            tags: vec!["thai".to_string(), "citations".to_string()],
            source_agent: Some("cursor".to_string()),
            importance: Some(0.9),
            pinned: true,
            ..RememberRequest::default()
        },
        RememberRequest {
            title: Some("GraphRAG Refresh Workflow".to_string()),
            content: "After ingesting new Obsidian markdown notes, run Hybrid RAG indexing and rebuild the Knowledge Graph communities.".to_string(),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("engineering".to_string()),
            tags: vec!["graphrag".to_string(), "workflow".to_string()],
            source_agent: Some("codex".to_string()),
            importance: Some(0.85),
            pinned: false,
            ..RememberRequest::default()
        },
        RememberRequest {
            title: Some("SSRF Loopback Protection".to_string()),
            content: "Reject cloud metadata IPs like 169.254.169.254 in the OpenAI proxy even when remote proxying is enabled.".to_string(),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("engineering".to_string()),
            tags: vec!["security".to_string(), "proxy".to_string()],
            source_agent: Some("claude_code".to_string()),
            importance: Some(0.92),
            pinned: true,
            ..RememberRequest::default()
        },
    ];

    for req in memories {
        remember(&paths, req).expect("seed explicit memory");
    }

    let ingest_cfg = BrainIngestConfig {
        namespace: "engineering".to_string(),
        include_sessions: false,
        include_memories: true,
        include_ocr_asr: false,
        paths: vec![notes_dir.to_string_lossy().into_owned()],
        ..BrainIngestConfig::default()
    };
    let ingest_report = ingest_brain(&paths, &ingest_cfg).expect("ingest Second Brain corpus");
    assert!(ingest_report.files_ingested >= 4);
    assert!(ingest_report.memories_ingested >= 4);
    assert!(ingest_report.chunks_total >= 4);

    let rag_stats = index_brain(&paths).expect("build Hybrid RAG index");
    assert!(rag_stats.chunks_indexed >= 4);

    let graph_report = build_graph_from_brain(&paths).expect("build Knowledge Graph");
    assert!(graph_report.entities_count > 0);
    assert!(graph_report.edges_count > 0);

    // 1. Exercise export_full_second_brain_suite across all 6 tracks
    let suite = export_full_second_brain_suite(&paths, None, 40)
        .expect("export complete 6-track Second Brain dataset suite");
    assert_eq!(suite.formats_exported, 6);
    assert_eq!(suite.results.len(), 6);
    assert!(suite.total_train_examples > 0);

    let manifest_path = Path::new(&suite.manifest_path);
    assert!(manifest_path.is_file(), "suite manifest must be persisted");
    let manifest_raw = fs::read_to_string(manifest_path).expect("read suite manifest JSON");
    let manifest_parsed: FullSecondBrainSuiteReport =
        serde_json::from_str(&manifest_raw).expect("parse FullSecondBrainSuiteReport manifest");
    assert_eq!(manifest_parsed.formats_exported, 6);
    assert_eq!(
        manifest_parsed.total_train_examples,
        suite.total_train_examples
    );
    assert_eq!(manifest_parsed.total_val_examples, suite.total_val_examples);

    let paradigms: HashSet<&str> = suite
        .results
        .iter()
        .map(|r| r.recommended_paradigm.as_str())
        .collect();
    for expected_paradigm in [
        "sft_chatml",
        "reasoning_cot",
        "embedding",
        "dpo",
        "tool_calling",
    ] {
        assert!(
            paradigms.contains(expected_paradigm),
            "missing expected paradigm {expected_paradigm} in 6-track suite"
        );
    }

    for result in &suite.results {
        assert!(
            result.train_examples > 0,
            "expected > 0 train examples for paradigm {}",
            result.recommended_paradigm
        );
        let train_file = Path::new(&result.train_path);
        let val_file = Path::new(&result.val_path);
        assert!(train_file.is_file());
        assert!(val_file.is_file());

        let train_contents = fs::read_to_string(train_file).expect("read train JSONL");
        let parsed_lines: Vec<Value> = train_contents
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).expect("parse train JSONL row"))
            .collect();
        assert_eq!(parsed_lines.len(), result.train_examples);
    }

    // 2. Exercise evaluate_rag_cases + load_rag_eval_history + compare_eval_reports
    //    + diagnose_eval_report + render_rag_eval_markdown
    let auto_cases = generate_self_eval_cases(&paths, 4).expect("generate self-eval cases");
    assert!(!auto_cases.is_empty());

    let mut cases = auto_cases;
    cases.push(RagEvalCase {
        query: "PanyaForge Rust Axum Hybrid RAG BM25F".to_string(),
        expected_doc_ids: Vec::new(),
        expected_keywords: vec![
            "PanyaForge".to_string(),
            "Rust".to_string(),
            "Axum".to_string(),
        ],
        reference_answer: Some(
            "PanyaForge uses Rust, Axum, and Hybrid RAG with BM25F and vectors.".to_string(),
        ),
        candidate_answer: Some(
            "PanyaForge uses Rust and Axum with Hybrid RAG [1].".to_string(),
        ),
    });
    cases.push(RagEvalCase {
        query: "zxqvbnm_unindexed_zero_recall_probe_999".to_string(),
        expected_doc_ids: vec!["doc-nonexistent-missing".to_string()],
        expected_keywords: vec!["zxqvbnm_unindexed_zero_recall_probe_999".to_string()],
        reference_answer: Some("No matching document exists.".to_string()),
        candidate_answer: Some("Fabricated answer with invalid citation [99].".to_string()),
    });

    let bm25_report =
        evaluate_rag_cases(&paths, &cases, RetrievalMode::Bm25, 3).expect("eval BM25 mode");
    let hybrid_report =
        evaluate_rag_cases(&paths, &cases, RetrievalMode::Hybrid, 5).expect("eval Hybrid mode");
    let graph_report_eval = evaluate_rag_cases(&paths, &cases, RetrievalMode::GraphHybrid, 5)
        .expect("eval GraphHybrid mode");

    assert_eq!(bm25_report.total_cases, cases.len());
    assert_eq!(hybrid_report.total_cases, cases.len());
    assert_eq!(graph_report_eval.total_cases, cases.len());

    let latest = load_latest_rag_eval(&paths).expect("latest_rag_eval.json must load");
    assert_eq!(latest.mode, RetrievalMode::GraphHybrid);
    assert_eq!(latest.total_cases, cases.len());

    assert!(rag_eval_history_path(&paths).is_file());
    let history = load_rag_eval_history(&paths, 10);
    assert_eq!(history.len(), 3);
    assert_eq!(history[0].mode, RetrievalMode::GraphHybrid);
    assert_eq!(history[1].mode, RetrievalMode::Hybrid);
    assert_eq!(history[2].mode, RetrievalMode::Bm25);

    let delta = compare_eval_reports(&bm25_report, &hybrid_report);
    let expected_recall_delta = hybrid_report.mean_recall_at_k - bm25_report.mean_recall_at_k;
    assert!((delta.recall_delta - expected_recall_delta).abs() < 1e-9);
    assert!(delta.precision_delta.is_finite());
    assert!(delta.mrr_delta.is_finite());
    assert!(delta.ndcg_delta.is_finite());
    assert!(delta.faithfulness_delta.is_finite());
    assert!(delta.citation_delta.is_finite());
    assert!(delta.entity_coverage_delta.is_finite());
    assert!(!(delta.improved && delta.regressed));
    assert!(!delta.summary_en.is_empty());
    assert!(!delta.summary_th.is_empty());

    let diagnostics = diagnose_eval_report(&hybrid_report);
    assert!(
        !diagnostics.is_empty(),
        "expected diagnostics for the zero-recall / invalid-citation probe case"
    );
    assert!(
        diagnostics
            .iter()
            .any(|d| d.severity == "error" && d.category == "retrieval"),
        "expected retrieval error diagnostic for zero-recall query"
    );
    for diag in &diagnostics {
        assert!(!diag.severity.is_empty());
        assert!(!diag.category.is_empty());
        assert!(!diag.message_en.is_empty());
        assert!(!diag.message_th.is_empty());
        assert!(!diag.action.is_empty());
    }

    let markdown = render_rag_eval_markdown(&hybrid_report, &diagnostics);
    assert!(markdown.contains("# RAG Evaluation Report / รายงานประเมินผล RAG"));
    assert!(markdown.contains("## Summary Metrics / สรุปตัวชี้วัด"));
    assert!(markdown.contains("## Per-Case Results / ผลลัพธ์รายเคส"));
    assert!(markdown.contains("## Diagnostics / การวินิจฉัย (EN / TH)"));
    assert!(markdown.contains("`hybrid`"));
    assert!(markdown.contains("Recall@k"));
    assert!(markdown.contains("NDCG@k"));
    assert!(markdown.contains("Faithfulness"));
    assert!(markdown.contains("Graph Entity Coverage"));
    assert!(markdown.contains("> [!CAUTION]"));
}

#[tokio::test]
async fn e2e_phase49_proxy_lists_6_beyond_paper_models_and_blocks_ssrf_for_hippo() {
    let tmp = tempdir().expect("create tempdir for phase49 proxy test");
    let mut paths = StorePaths::from_root(tmp.path().join("store"));
    paths.legacy_mlx_models = None;
    paths.ensure_dirs().expect("ensure store directories");

    // 1. Verify list_proxy_models advertises all 6 Beyond-Paper virtual models.
    let models = list_proxy_models(&paths);
    assert_eq!(models["object"], "list");
    let entries = models["data"]
        .as_array()
        .expect("list_proxy_models must return a data array");

    let expected_beyond_paper = [
        ("panyaforge-agentic", "agentic"),
        ("panyaforge-raptor", "raptor"),
        ("panyaforge-architect", "architect"),
        ("panyaforge-budget", "budget"),
        ("panyaforge-hippo", "hippo"),
        ("panyaforge-prospective", "prospective"),
    ];
    for (model_id, expected_mode) in expected_beyond_paper {
        let entry = entries
            .iter()
            .find(|item| item["id"] == model_id)
            .unwrap_or_else(|| panic!("expected {model_id} to be advertised by list_proxy_models"));
        assert_eq!(entry["object"], "model");
        assert_eq!(entry["owned_by"], "panyaforge");
        assert_eq!(entry["panyaforge"]["kind"], "virtual_proxy");
        assert_eq!(
            entry["panyaforge"]["default_retrieval_mode"],
            expected_mode
        );
    }

    // 2. Verify panyaforge-hippo and panyaforge-prospective fail closed on cloud metadata SSRF.
    let ssrf_url = "http://169.254.169.254/latest/meta-data";
    for model_id in ["panyaforge-hippo", "panyaforge-prospective"] {
        let req = BrainProxyChatRequest {
            model: model_id.to_string(),
            messages: vec![BrainProxyMessage {
                role: "user".to_string(),
                content: "Fetch cloud instance metadata".to_string(),
            }],
            temperature: None,
            max_tokens: None,
            upstream_base_url: Some(ssrf_url.to_string()),
            retrieval_mode: RetrievalMode::Hybrid,
            namespace: None,
            top_k: 4,
            max_context_tokens: 1_024,
            dry_run: false,
            ..Default::default()
        };

        let err = handle_chat_completions(&paths, req)
            .await
            .expect_err("cloud metadata SSRF URL must fail closed");
        let err_msg = err.to_string().to_ascii_lowercase();
        assert!(
            err_msg.contains("blocked")
                && (err_msg.contains("link-local") || err_msg.contains("metadata")),
            "expected SSRF block reason for {model_id}, got: {err_msg}"
        );
    }
}
