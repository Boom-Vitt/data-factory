# PanyaForge Universal MCP Hub & Zero-Data-Loss Migration Guide

> **คู่มือการใช้งาน Pure-Rust Universal MCP Hub (62 Tools · 31 Static Resources + 5 URI Templates · 19 Bilingual Prompts · 12 AI Clients) และการย้ายระบบจาก `data-factory` แบบไม่สูญเสียข้อมูล**  
> **EN + TH Reference** — Connect **12 AI clients** (Claude Desktop, Claude Code, OpenAI Codex CLI, Cursor, Windsurf, Google Antigravity, Cline, Roo Code, Zed, VS Code Copilot, Gemini CLI, and OpenCode) to PanyaForge (`ปัญญาฟอร์จ`) over **stdio** or **Streamable HTTP `/mcp`**, while keeping every existing `~/.data-factory` session, MLX model, virtualenv, the upstream NoseKnows `factory.py` Python CLI, and the Rust-forwarding `panyaforge_cli.py` shim working seamlessly.
>
> For deep-dive Second Brain, Hybrid RAG, GraphRAG, and Brain-to-Factory Bridge workflows, see **[docs/SECOND_BRAIN_MCP.md](./SECOND_BRAIN_MCP.md)**.

---

## 1. Pure-Rust Universal MCP Hub (Dual Transport)

> **สรุปภาษาไทย:** PanyaForge ทำหน้าที่เป็น **Universal MCP Hub** ที่เขียนด้วย Rust ล้วน รองรับทั้ง **Stdio (`panyaforge mcp`)** และ **Streamable HTTP (`POST/GET/DELETE/OPTIONS /mcp` + `GET /mcp/info`)** ผ่าน `panyaforge serve` พร้อมความสามารถครบทั้ง **62 MCP Tools** (12 Core Data Factory + 50 Second Brain / Hybrid RAG / GraphRAG / Hippo v5 / Bridge / Sync), **31 Static Resources + 5 URI Templates** (`panyaforge://...`) และ **19 Bilingual Prompts** โดยยังคงชื่อเดิม `factory_*` เพื่อความเข้ากันได้ย้อนหลัง 100%

### At-a-Glance Capability Summary

| Surface | Count | Breakdown |
|---|---:|---|
| **MCP Tools** (`tools/list`, `tools/call`) | **62** | **12 Core Data Factory** (`9` canonical `panyaforge_*` + `3` legacy `factory_*` aliases) + **50 Second Brain / Hybrid RAG / GraphRAG / Hippo v5 / Unified Search / Sync / Bridge** (`panyaforge_brain_*`, `panyaforge_rag_*`, `panyaforge_graph_*`, `panyaforge_hippo_graph`, `panyaforge_prospective_prefetch`, `panyaforge_bridge_*`, `panyaforge_sync_bundle`, `panyaforge_unified_search`, etc.) |
| **MCP Resources** (`resources/list`, `resources/templates/list`, `resources/read`) | **31 + 5** | **31 static `panyaforge://` resources** + **5 dynamic `panyaforge://` URI templates** (bounded to 256 KiB per response with automatic secret redaction) |
| **MCP Prompts** (`prompts/list`, `prompts/get`) | **19** | **19 pre-hydrated bilingual (EN/TH) workflow prompts** injecting live memories, Hybrid RAG citations, Knowledge Graph / Hippo v5 subgraphs, and hardware-aware plans |
| **Transports** | **2** | **Stdio** (`panyaforge mcp`) + **Streamable HTTP / SSE** (`panyaforge serve`, default `http://127.0.0.1:7860/mcp`) |
| **AI Clients** | **12** | Ready-to-use snippets via `panyaforge mcp-config` / `--json`, plus one-command installation via `panyaforge install [--all-clients]` |

### 1.1 Stdio Transport (`panyaforge mcp`)

- **Command:** `panyaforge mcp`
- **Transport:** Newline-delimited JSON-RPC 2.0 over `stdin` / `stdout` (compact single-line JSON replies, flushed immediately).
- **Protocol Version:** Echoes the client's `protocolVersion` during `initialize` (defaults to `2025-06-18`).
- **Advertised Capabilities:** `tools: {}`, `resources: { "subscribe": false, "listChanged": false }`, `prompts: { "listChanged": false }`.
- **Supported RPC Methods:** `initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list`, `resources/read`, `prompts/list`, `prompts/get`. Notifications (messages without `id`, such as `notifications/initialized`) and malformed lines are safely ignored.
- **Error Codes:** `-32601` (unknown method or tool), `-32602` (invalid parameters or runtime execution error).
- **Dashboard & Browser Behavior:**
  - `panyaforge_log` / `factory_log` and `panyaforge_search` / `factory_search` refresh the dashboard and auto-open the browser at most once per MCP session.
  - `panyaforge_show` / `factory_show` always refreshes and opens the dashboard.
  - Set `PANYAFORGE_NO_OPEN=1` (or legacy `DATA_FACTORY_NO_OPEN=1`) to suppress automatic browser launches in headless/CI environments.

### 1.2 Streamable HTTP Transport (`/mcp` & `GET /mcp/info`)

Running `panyaforge serve` (default port `7860`, configurable via `--port`) mounts the Streamable HTTP MCP hub alongside the PanyaForge web UI (`src/mcp_http.rs`):

| Method & Path | Behavior |
|---|---|
| `POST /mcp` | Handles single and batch JSON-RPC 2.0 requests (up to **32** requests per batch, max **2 MiB** body) delegated to the same pure-Rust MCP engine as stdio (plus `logging/setLevel`). Returns `application/json` by default, or `text/event-stream` when `Accept` prefers SSE. Notifications return `202 Accepted`. Negotiates `MCP-Protocol-Version` (`2025-03-26` default, `2024-11-05` supported) and issues/tracks `Mcp-Session-Id` (up to **256** active sessions, **24-hour** idle TTL). |
| `GET /mcp` | Opens an SSE (`text/event-stream`) notification stream emitting initial `endpoint` and `ready` events followed by `keep-alive` comments every 15s and broadcast notifications. |
| `DELETE /mcp` | Explicitly terminates a session identified by `Mcp-Session-Id` (`204 No Content`, or `404 Not Found` if missing/expired). |
| `OPTIONS /mcp` | CORS preflight (`GET, POST, DELETE, OPTIONS`) for validated localhost origins. |
| `GET /mcp/info` | Returns JSON discovery metadata: `server`, `version`, `endpoint`, `transports` (`["streamable-http", "sse"]`), `supportedProtocolVersions`, `activeSessions`, live `metrics` (`totalRequests`, `totalToolCalls`, `totalResourceReads`, `totalPromptGets`, `totalErrors`), and `capabilities` (`tools`, `resources`, `prompts`, `second_brain`, `hybrid_rag`, `graphrag`, `data_factory`). |

- **Origin & Security Controls:** Strict localhost `Origin` validation (`localhost`, `127.0.0.1`, `[::1]`) or missing `Origin` (for non-browser CLI/desktop clients) prevents DNS rebinding and cross-origin CSRF. `panyaforge_show` / `factory_show` runs non-interactively over HTTP instead of popping up a local browser window.

### Quick Smoke Tests (Stdio & Streamable HTTP)

```bash
# 1. Stdio JSON-RPC smoke test (tools, resources, templates, prompts)
printf '%s\n%s\n%s\n%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"resources/list"}' \
  '{"jsonrpc":"2.0","id":4,"method":"resources/templates/list"}' \
  '{"jsonrpc":"2.0","id":5,"method":"prompts/list"}' \
  | PANYAFORGE_NO_OPEN=1 panyaforge mcp

# 2. Streamable HTTP discovery & initialize (while `panyaforge serve` is running)
curl -s http://127.0.0.1:7860/mcp/info
curl -s -i -X POST http://127.0.0.1:7860/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}'
```

---

## 2. Complete MCP Surface Reference

### 2.1 Core Data Factory Tools (12 Tools: 9 Canonical + 3 Legacy Aliases)

Defined in `src/mcp.rs`:

| # | Tool Name | Status | Required Parameters | Optional Parameters | Purpose (EN / TH) |
|---|---|---|---|---|---|
| 1 | `panyaforge_log` | Canonical | `source`, `prompt`, `response` | `model` | Save a prompt/response turn with automatic secret redaction and refresh the dashboard. *(บันทึกบทสนทนาพร้อมคัดกรองข้อมูลลับอัตโนมัติ)* |
| 2 | `panyaforge_search` | Canonical | `query` | `limit` (default `20`), `source` | Full-text Thai/English search across all stored AI conversations. *(ค้นหาบทสนทนาเก่าทั้งหมด รองรับไทย/อังกฤษ)* |
| 3 | `panyaforge_show` | Canonical | — | — | Rebuild and open the local PanyaForge dashboard in the browser. *(สร้างและเปิดหน้าแดชบอร์ดในเบราว์เซอร์)* |
| 4 | `panyaforge_status` | Canonical | — | — | Return store totals, dataset profile stats, detected hardware (CPU/RAM/GPU/Python envs), and ready/prep model recommendations as JSON. *(ดูสถานะคลังข้อมูล ฮาร์ดแวร์ และคำแนะนำโมเดล)* |
| 5 | `panyaforge_preprocess` | Canonical | — | `dedup_exact`, `dedup_near`, `near_threshold`, `min_chars`, `max_chars`, `min_quality_score`, `normalize_unicode`, `normalize_thai`, `strip_harness`, `redact_secrets`, `scrub_pii`, `drop_refusals`, `max_repetition_ratio`, `language_filter` (`all`/`th`/`en`/`mixed`/`code`), `chunk_max_tokens`, `train_ratio`, `val_ratio`, `test_ratio`, `seed` | Run the pure-Rust preprocessing pipeline (dedup, Thai/Unicode normalization, secret/PII scrubbing, quality filtering, leakage-free train/val/test split) and return the report JSON. *(คลีน ลบซ้ำ ปรับมาตรฐานภาษาไทย และแบ่งชุดข้อมูล)* |
| 6 | `panyaforge_export` | Canonical | `paradigm` | `backend`, `method`, `base_model` | Export fine-tuning datasets and backend training configs/scripts for any of the 15 paradigms (`sft_chatml`, `sft_sharegpt`, `sft_alpaca`, `sft_completions`, `dpo`, `orpo`, `simpo`, `kto`, `grpo`, `cpt`, `tool_calling`, `router`, `embeddings`, `vision_ocr`, `speech_asr`). Backends: `mlx`, `trl`, `unsloth`, `llama_factory`, `axolotl`, `torchtune`, `verl`, `deepspeed`, `ms_swift`. Methods: `qlora`, `lora`, `dora`, `full`. *(ส่งออกชุดข้อมูลและสคริปต์เทรนครบ 15 รูปแบบ)* |
| 7 | `panyaforge_deploy_plan` | Canonical | `engine`, `model_path` | `gpu_profile`, `quantization`, `adapter_path`, `served_model_name`, `host`, `port`, `max_model_len`, `tensor_parallel`, `save_files` (default `false`) | Generate quantization, serving, Docker, and OpenAI-compatible deployment plans for `vllm`, `sglang`, `tensorrt_llm`, `mlx`, `llama_cpp`, `ollama`, `exllama_v2`, `onnx_genai`, or `openvino`. Set `save_files: true` to persist files under `deployments/`. *(สร้างแผนควอนไทซ์และรันเซิร์ฟเวอร์โมเดล 9 เอนจิน)* |
| 8 | `panyaforge_hf_catalog` | Canonical | — | `engine` (9 engines above), `query` | List curated Thai & Global HuggingFace models with optional engine/substring filtering, enriched with local download metadata (`downloaded`, `local_path`, `local_source`, `local_format`, `local_size_bytes`). *(ดูรายการโมเดลแนะนำพร้อมสถานะดาวน์โหลดในเครื่อง)* |
| 9 | `panyaforge_local_models` | Canonical | — | — | Inventory all local models across PanyaForge `models/`, legacy `~/.data-factory/mlx-models`, and HuggingFace Hub cache with detected formats (`TensorRT-LLM`, `GGUF`, `EXL2`, `ONNX`, `OpenVINO`, `MLX`, `Safetensors`, `PyTorch`, `Unknown`) and sizes. *(แสดงรายการโมเดลทั้งหมดในเครื่องพร้อมรูปแบบไฟล์และขนาด)* |
| 10 | `factory_log` | Legacy Alias | `source`, `prompt`, `response` | `model` | Backward-compatible alias for `panyaforge_log` (identical input schema and behavior). *(ชื่อเดิมของ `panyaforge_log`)* |
| 11 | `factory_search` | Legacy Alias | `query` | `limit` (default `20`), `source` | Backward-compatible alias for `panyaforge_search` (identical input schema and behavior). *(ชื่อเดิมของ `panyaforge_search`)* |
| 12 | `factory_show` | Legacy Alias | — | — | Backward-compatible alias for `panyaforge_show` (identical input schema and behavior). *(ชื่อเดิมของ `panyaforge_show`)* |

### 2.2 Second Brain, Hybrid RAG, GraphRAG, Unified Search & Bridge Tools (24 Tools)

Defined in `src/mcp_brain.rs` — every response returns both MCP `content` and `structuredContent` with automatic secret redaction. The table below lists the **24 foundational tools**; `src/mcp_brain.rs` registers **50 tools total** (**62 total MCP tools** with Section 2.1), adding **26 extended tools** across Beyond-Paper workflows, multi-agent blackboard, CRDT sync (`panyaforge_sync_bundle`), token/corpus management, and v5 Hippocampal Dual-Graph & Prospective Prefetch (`panyaforge_hippo_graph`, `panyaforge_prospective_prefetch`). See [docs/SECOND_BRAIN_MCP.md](./SECOND_BRAIN_MCP.md) for the full 62-tool catalog, schemas, and examples.

| # | Tool Name | Group | Required Parameters | Key Optional Parameters | Purpose (EN / TH) |
|---|---|---|---|---|---|
| 13 | `panyaforge_brain_remember` | Second Brain | `content` | `title`, `kind`, `namespace`, `tags`, `source_agent`, `source_ref`, `importance`, `pinned`, `ttl_days`, `supersedes`, `metadata` | Write an explicit memory with secret redaction, SHA-256 deduplication, and real-time corpus/RAG sync. *(บันทึกความจำพร้อมซิงก์ RAG ทันที)* |
| 14 | `panyaforge_brain_remember_batch` | Second Brain | `items` (1–100) | Per-item fields matching `panyaforge_brain_remember` | Atomically store up to 100 explicit memories in a single disk write. *(บันทึกความจำแบบชุดสูงสุด 100 รายการในครั้งเดียว)* |
| 15 | `panyaforge_brain_recall` | Second Brain | — | `query`, `namespace`, `kind`, `tags`, `source_agent`, `pinned_only`, `top_k` (1–50), `include_expired` | Recall explicit memories using Thai+English lexical matching, importance, pinned boost, and recency decay. *(เรียกคืนความจำข้าม AI)* |
| 16 | `panyaforge_brain_forget` | Second Brain | `id` | — | Delete an explicit memory by ID. *(ลบความจำตามรหัส ID)* |
| 17 | `panyaforge_brain_update` | Second Brain | `id` | `content`, `title`, `kind`, `namespace`, `tags`, `importance`, `pinned` | Partially patch an existing memory with secret redaction and live corpus/RAG synchronization. *(แก้ไขความจำเดิมและอัปเดตดัชนีทันที)* |
| 18 | `panyaforge_brain_ingest` | Second Brain | — | `namespace`, `include_sessions`, `include_memories`, `include_ocr_asr`, `paths` (max 32), `max_files`, `max_file_bytes`, `redact_pii`, `force_reindex`, `auto_index_rag`, `auto_build_graph` | Ingest sessions, memories, OCR/ASR, local folders, Obsidian vaults, and codebases with optional auto RAG + Graph rebuild. *(นำเข้าข้อมูล/Obsidian/โค้ดเบสและสร้างดัชนีอัตโนมัติ)* |
| 19 | `panyaforge_brain_timeline` | Second Brain | — | `namespace`, `limit` (1–200, default `30`) | Return newest-first timeline of recent memories and ingested documents. *(ดูไทม์ไลน์ความจำและเอกสารล่าสุด)* |
| 20 | `panyaforge_brain_overview` | Second Brain | — | — | Return full Second Brain, Hybrid RAG, and Knowledge Graph stats, namespaces, and build timestamps. *(ดูภาพรวม Second Brain, RAG และ Graph)* |
| 21 | `panyaforge_brain_conflicts` | Second Brain | — | `namespace`, `threshold` (0.25–0.99, default `0.55`) | Detect near-duplicate and potentially contradictory active memories per namespace. *(ตรวจหาความจำที่ซ้ำซ้อนหรือขัดแย้งกัน)* |
| 22 | `panyaforge_rag_index` | Hybrid RAG | — | — | Build or rebuild the Hybrid BM25F + Vector RAG index from ingested chunks. *(สร้าง/รีบิลด์ดัชนี Hybrid RAG)* |
| 23 | `panyaforge_rag_query` | Hybrid RAG | `query` | `mode` (`bm25`/`vector`/`hybrid`), `top_k`, `namespace`, `source`, `kind`, `tags`, `after`, `before`, `alpha`, `mmr_lambda`, `recency_boost`, `max_context_tokens` | Query Hybrid RAG (BM25F + Vector + RRF + MMR) with metadata filters and cited context. *(ค้นหาข้อมูลแบบ Hybrid RAG พร้อมอ้างอิง)* |
| 24 | `panyaforge_rag_pack` | Hybrid RAG | `query` | `max_context_tokens` (128–32000), `top_k`, `mode`, `include_graph`, `graph_mode` (`local`/`global`/`hybrid`/`drift`), `max_hops`, `namespace`, `source`, `kind`, `tags` | Pack token-budgeted cited context combining Hybrid RAG + optional GraphRAG into an injection-safe `<panyaforge_second_brain_context>` block. *(แพ็กบริบทอ้างอิงตามงบโทเค็นพร้อมป้องกัน prompt injection)* |
| 25 | `panyaforge_rag_similar` | Hybrid RAG | `chunk_id` | `top_k` (default `5`), `min_similarity` (default `0.1`) | Find semantically similar chunks and related notes (semantic backlinks) for a chunk ID. *(ค้นหาเอกสารและโน้ตที่คล้ายกันเชิงความหมาย)* |
| 26 | `panyaforge_graph_build` | GraphRAG | — | — | Build or rebuild the Knowledge Graph (entities, directed relations, claims, PageRank, communities). *(สร้าง Knowledge Graph และจัดกลุ่มชุมชนความรู้)* |
| 27 | `panyaforge_graph_query` | GraphRAG | `query` | `mode` (`local`/`global`/`hybrid`/`drift`), `top_k`, `max_hops` (1–4), `namespace`, `max_context_tokens` | Run Local, Global, Hybrid, or DRIFT GraphRAG returning entities, edges, communities, claims, EN/TH synthesis, and cited context. *(ค้นหาและสังเคราะห์ความรู้แบบ GraphRAG)* |
| 28 | `panyaforge_graph_neighbors` | GraphRAG | `entity` | `max_hops` (1–4), `max_nodes` (1–200, default `30`) | Inspect the k-hop Knowledge Graph neighborhood around an entity name, alias, or ID. *(สำรวจโหนดและเส้นเชื่อมรอบเอนทิตี)* |
| 29 | `panyaforge_graph_path` | GraphRAG | `from`, `to` | `max_hops` (1–4, default `4`) | Find and explain (EN/TH) the shortest multi-hop Knowledge Graph path between two entities. *(หาเส้นทางเชื่อมโยงสั้นที่สุดระหว่างสองเอนทิตี)* |
| 30 | `panyaforge_graph_communities` | GraphRAG | — | `limit` (1–100, default `20`) | List top-ranked Knowledge Graph communities with EN/TH summaries, key entities, and findings. *(แสดงชุมชนความรู้และรายงานสรุป)* |
| 31 | `panyaforge_graph_bridges` | GraphRAG | — | `limit` (1–50, default `10`), `seed_query` | Identify cross-community structural bridge entities and optional multi-hop reasoning chains. *(ค้นหาเอนทิตีสะพานเชื่อมระหว่างชุมชนความรู้)* |
| 32 | `panyaforge_bridge_export_dataset` | Bridge | — | `format` (`rag_sft`/`graph_sft`/`embedding_triplets`/`rag_dpo`/`memory_sft`), `namespace`, `max_examples`, `val_ratio`, `include_abstention_negatives`, `output_dir` | Synthesize fine-tuning JSONL datasets (`train.jsonl` + `val.jsonl`) directly from the Second Brain. *(สังเคราะห์ชุดข้อมูลไฟน์จูนจาก Second Brain)* |
| 33 | `panyaforge_bridge_export_mcp_sft` | Bridge | — | `namespace`, `max_examples` (1–2000), `output_dir` | Synthesize an agentic MCP tool-calling fine-tuning dataset teaching local LLMs to call PanyaForge MCP tools. *(สร้างชุดข้อมูลฝึก LLM ให้เรียกใช้เครื่องมือ MCP)* |
| 34 | `panyaforge_bridge_eval` | Bridge | — | `mode` (`bm25`/`vector`/`hybrid`/`graph_local`/`graph_global`/`graph_hybrid`), `top_k`, `max_cases`, `cases` | Evaluate retrieval & grounding metrics (Recall@k, Precision@k, MRR, NDCG@k, Faithfulness, Citation Accuracy, Graph Coverage). *(ประเมินคุณภาพการค้นหาและการอ้างอิง)* |
| 35 | `panyaforge_bridge_compare_modes` | Bridge | — | `top_k`, `max_cases` (1–30, default `12`) | Benchmark all 6 retrieval modes on the same self-eval suite and return ranked bilingual diagnostics. *(เปรียบเทียบความแม่นยำทั้ง 6 โหมดในชุดทดสอบเดียวกัน)* |
| 36 | `panyaforge_unified_search` | Unified Search | `query` | `limit` (1–50, default `10`) | Search classic sessions, Second Brain explicit memories, and Hybrid RAG chunks in one call. *(ค้นหาครอบคลุมทั้งแชตเก่า ความจำ และเอกสาร RAG ในครั้งเดียว)* |

### 2.3 MCP Resources: 12 Static Resources + 5 URI Templates

Defined in `src/mcp_resources.rs`. Every response is secret-redacted and bounded to **256 KiB** (`MAX_RESOURCE_TEXT_BYTES`). Live v5 inventory exposes **31 static `panyaforge://` resources + 5 URI templates**: the **12 foundational static resources** below plus **19 extended resources** (including `panyaforge://brain/graph/hippo-stats`, `panyaforge://brain/graph/predicted-links`, `panyaforge://brain/graph/plasticity`, `panyaforge://brain/rag/prospective-readiness`, `panyaforge://brain/start`, `drafts`, `blackboard`, `contradictions`, `skills`, `raptor/summary`, `decisions`, `flywheel/ledger`, `benchmark/latest`, `budget/profiles`, `code/hotspots`, `guardrails/rules`, `workflows`, `gaps`, and `panyaforge://corpus/catalog`; see [docs/SECOND_BRAIN_MCP.md](./SECOND_BRAIN_MCP.md)).

#### 12 Static Resources (`resources/list`)

| # | URI | MIME Type | Name & Contents |
|---|---|---|---|
| 1 | `panyaforge://brain/overview` | `application/json` | **Second Brain Overview** — Live Second Brain, RAG & GraphRAG counts and timestamps |
| 2 | `panyaforge://brain/profile` | `application/json` | **User Profile & Insights** — User profile, skill & workflow insights |
| 3 | `panyaforge://brain/recent` | `application/json` | **Recent Second Brain Timeline** — Latest 30 cross-AI memories & ingested documents |
| 4 | `panyaforge://brain/graph/summary` | `application/json` | **Knowledge Graph Summary** — Top 25 hub entities & top 20 community reports |
| 5 | `panyaforge://brain/graph/mermaid` | `text/plain` | **Knowledge Graph Mermaid Diagram** — Mermaid diagram of top 40 entities & relations |
| 6 | `panyaforge://brain/graph/health` | `application/json` | **Knowledge Graph Health Metrics** — Modularity, connected components, top hubs & bridges, entity type breakdown |
| 7 | `panyaforge://brain/graph/bridges` | `application/json` | **Knowledge Graph Bridge Entities** — Top 20 cross-community bridge entities |
| 8 | `panyaforge://brain/memories` | `application/json` | **Active Explicit Memories** — All active explicit memories across namespaces (up to 200) |
| 9 | `panyaforge://brain/memories/markdown` | `text/markdown` | **Memory Vault Markdown Export** — Active memory vault rendered as YAML-frontmatter Markdown |
| 10 | `panyaforge://brain/memory-stats` | `application/json` | **Memory Vault Statistics** — Per-namespace active, pinned, superseded & expired counts by kind |
| 11 | `panyaforge://brain/conflicts` | `application/json` | **Memory Vault Conflicts** — Near-duplicate & potentially contradictory active memories (up to 100) |
| 12 | `panyaforge://brain/readiness` | `application/json` | **Second Brain Training & MCP Readiness** — Readiness across `rag_sft`, `graph_sft`, `embedding_triplets`, `memory_sft`, and `mcp_hub` |

#### 5 Dynamic URI Templates (`resources/templates/list`)

| # | URI Template | MIME Type | Name & Contents |
|---|---|---|---|
| 1 | `panyaforge://brain/memories/{namespace}` | `application/json` | **Memories by Namespace** — Explicit memories scoped to `{namespace}` |
| 2 | `panyaforge://brain/entity/{key}` | `application/json` | **Knowledge Graph Entity** — Entity neighborhood, edges (up to 150), and linked claims (up to 100) |
| 3 | `panyaforge://brain/document/{id}` | `application/json` | **Second Brain Document** — Full Second Brain document by `{id}` |
| 4 | `panyaforge://brain/community/{id}` | `application/json` | **Knowledge Graph Community Report** — Community report by numeric `{id}` |
| 5 | `panyaforge://brain/similar/{chunk_id}` | `application/json` | **Semantically Similar Chunks** — Top 8 semantic backlinks for `{chunk_id}` |

### 2.4 MCP Prompts: 8 Pre-Hydrated Bilingual Prompts (`prompts/list`, `prompts/get`)

Defined in `src/mcp_prompts.rs`. Live v5 inventory exposes **19 pre-hydrated bilingual (EN/TH) prompts** — the **8 core prompts** below plus **11 extended Beyond-Paper and v5 Hippocampal/Prospective workflow prompts** (see [docs/SECOND_BRAIN_MCP.md](./SECOND_BRAIN_MCP.md)). Each prompt hydrates live local memories, RAG passages, Knowledge Graph subgraphs, or hardware telemetry directly into the prompt messages:

| # | Prompt Name | Required Args | Optional Args | Purpose (EN / TH) |
|---|---|---|---|---|
| 1 | `second-brain-briefing` | — | `namespace`, `topic`, `lang` (`en`/`th`) | Brief any AI on Second Brain overview, pinned memories, recent timeline, and top GraphRAG themes. *(สรุปภาพรวมความจำและธีมหลักให้ AI ทันที)* |
| 2 | `graphrag-deep-dive` | `query` | `mode` (`local`/`global`/`hybrid`), `namespace` | Run GraphRAG and inject matched entities, edges, community reports, and cited chunks for multi-hop reasoning. *(วิเคราะห์เชิงลึกแบบหลายฮอปจาก Knowledge Graph)* |
| 3 | `rag-grounded-answer` | `query` | `namespace`, `budget_tokens` (default `2048`) | Run Hybrid RAG and produce a strict `[1]`, `[2]` citation-grounded prompt with abstention when unsupported. *(ตอบคำถามแบบอ้างอิงหลักฐานจริงและงดเดาเมื่อไม่มีข้อมูล)* |
| 4 | `finetune-from-brain` | — | `goal`, `namespace` | Inspect Second Brain corpus, Graph stats, and host hardware to build a concrete dataset synthesis & local serving plan. *(วางแผนไฟน์จูนและรันโมเดลจากคลังความรู้ในเครื่อง)* |
| 5 | `project-handoff` | `namespace` | — | Assemble a crisp cross-AI project handoff (pinned rules/decisions, recent timeline, key graph entities & open bugs). *(ส่งต่องานโปรเจกต์ข้าม AI อย่างครบถ้วน)* |
| 6 | `daily-second-brain-digest` | — | `namespace`, `limit` (`1–50`, default `15`), `lang` (`en`/`th`) | Generate a daily digest combining recent timeline entries, memory stats, pinned highlights, and top communities. *(สรุปความคืบหน้าประจำวันจาก Second Brain)* |
| 7 | `debug-with-brain` | `error` | `namespace`, `lang` (`en`/`th`) | Combine Hybrid RAG, GraphRAG Local, `bug_fix` memories, and related decisions for instant error debugging context. *(รวบรวมบริบทช่วยดีบักจากบักและการตัดสินใจเก่า)* |
| 8 | `obsidian-knowledge-synthesis` | `topic` | `namespace`, `lang` (`en`/`th`, auto-detects Thai) | Run Hybrid GraphRAG + Mermaid subgraph export to synthesize a structured Obsidian Markdown knowledge note. *(สังเคราะห์โน้ตความรู้ Obsidian พร้อมแผนภาพ Mermaid)* |

---

## 3. One-Command Setup & All 12 AI Clients

> **สรุปภาษาไทย:** PanyaForge รองรับการเชื่อมต่อกับ **AI Clients ครบทั้ง 12 ตัว** ใช้คำสั่ง `panyaforge install --all-clients` เพื่อติดตั้งอัตโนมัติลงไคลเอนต์ที่ตรวจพบในเครื่อง และใช้ `panyaforge mcp-config` (หรือ `--json`) เพื่อพิมพ์คอนฟิกพร้อมคัดลอกสำหรับทุกไคลเอนต์ ทุกการแก้ไฟล์คอนฟิกใช้การเขียนแบบ **atomic**, **ตรวจสอบ symlink เพื่อความปลอดภัย**, **ไม่เขียนทับไฟล์คอนฟิกที่เสียหาย**, และสำรองไฟล์เดิมเป็น **`.bak`** เสมอ

### 3.1 CLI Commands

```bash
# Connect the 4 core clients (Claude Code, Codex, Gemini CLI, Claude Desktop)
panyaforge install

# Connect core clients PLUS extended file-based clients (Cursor, Windsurf, Zed, OpenCode)
panyaforge install --all-clients

# Connect only specific core clients (case-insensitive substring match)
panyaforge install claude codex
panyaforge install gemini
panyaforge install desktop

# Register under a custom MCP server name tag (default: "panyaforge")
panyaforge install --tag data-factory

# Print copy-paste MCP connection configs for all 12 AI clients
panyaforge mcp-config

# Filter to a specific client or custom Streamable HTTP port (default: 7860)
panyaforge mcp-config --client antigravity --port 7860
panyaforge mcp-config --client cursor

# Emit all 12 client configs as machine-readable JSON (for scripts & Web UI)
panyaforge mcp-config --json

# Read-only check of store paths, hardware, models, and detected MCP clients
panyaforge doctor
```

> **Validation:** `--tag` defaults to `panyaforge`; path separators (`/`, `\`), NUL bytes, and control characters are rejected. Binary paths and HTTP(S) URLs are also validated (`validate_bin_path_str`, `validate_mcp_url` in `src/install.rs`) before writing any config.

### 3.2 Complete Matrix: All 12 Supported AI Clients

Every client below is supported by `panyaforge mcp-config` / `panyaforge mcp-config --json` (`generate_mcp_client_configs` in `src/install.rs`), with automated installers where noted:

| # | Client (`client_id`) | Transport | Config Path / Target | Automated Setup | Post-Install Step |
|---|---|---|---|---|---|
| 1 | **Claude Desktop** (`claude_desktop`) | `stdio` | `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) · `%APPDATA%\Claude\claude_desktop_config.json` (Windows) · `~/.config/Claude/claude_desktop_config.json` (Linux) | `panyaforge install` (safe JSON merge under `mcpServers`) | Quit and reopen Claude Desktop |
| 2 | **Claude Code** (`claude_code`) | `stdio` or `streamable_http` | `~/.claude.json` via `claude mcp add` (supports `--transport http http://127.0.0.1:7860/mcp`) | `panyaforge install` (`claude mcp remove/add --scope user`, 120s timeout) | Start a new session |
| 3 | **OpenAI Codex CLI** (`codex`) | `stdio` | `~/.codex/config.toml` (`[mcp_servers.panyaforge]`) | `panyaforge install` (`codex mcp remove/add`, 120s timeout; safe TOML merger also built in) | Start a new Codex session |
| 4 | **Cursor** (`cursor`) | `stdio` | `~/.cursor/mcp.json` (global) or `.cursor/mcp.json` (workspace) | `panyaforge install --all-clients` (safe JSON merge under `mcpServers`) | Reload MCP servers in Cursor Settings |
| 5 | **Windsurf** (`windsurf`) | `stdio` | `~/.codeium/windsurf/mcp_config.json` | `panyaforge install --all-clients` (safe JSON merge under `mcpServers`) | Click Refresh in Cascade MCP settings |
| 6 | **Google Antigravity** (`antigravity`) | `streamable_http` & `stdio` | `~/.gemini/antigravity/mcp_config.json` (`panyaforge` stdio + `panyaforge-http` `serverUrl`) | `panyaforge mcp-config --client antigravity` | Reload MCP servers in Antigravity |
| 7 | **Cline** (`cline`) | `stdio` | `cline_mcp_settings.json` (VS Code Cline → Configure MCP Servers) | `panyaforge mcp-config --client cline` | Reload MCP servers in Cline |
| 8 | **Roo Code** (`roo_code`) | `stdio` | `mcp_settings.json` (VS Code Roo Code → Edit Global MCP) | `panyaforge mcp-config --client roo_code` | Reload MCP servers in Roo Code |
| 9 | **Zed** (`zed`) | `stdio` | `~/.config/zed/settings.json` (`context_servers.panyaforge`) | `panyaforge install --all-clients` (safe JSON merge under `context_servers`) | Enable in Zed's Agent Panel |
| 10 | **VS Code Copilot** (`vscode_copilot`) | `stdio` | `.vscode/mcp.json` (`servers.panyaforge`) | `panyaforge mcp-config --client vscode_copilot` | Start `panyaforge` in Copilot Agent mode |
| 11 | **Gemini CLI** (`gemini_cli`) | `stdio` | `~/.gemini/settings.json` via `gemini mcp add` | `panyaforge install` (`gemini mcp remove/add -s user`, 120s timeout) | Start a new Gemini CLI session |
| 12 | **OpenCode** (`opencode`) | `stdio` | `~/.config/opencode/opencode.json` (global) or `opencode.json` (project, `mcp.panyaforge`) | `panyaforge install --all-clients` (safe JSON merge under `mcp`) | Restart OpenCode |

Standard stdio JSON entry merged into `mcpServers`-based configs (Claude Desktop, Cursor, Windsurf, Gemini CLI):

```json
{
  "mcpServers": {
    "panyaforge": {
      "command": "/absolute/path/to/panyaforge",
      "args": ["mcp"]
    }
  }
}
```

### 3.3 Atomic Writes, Symlink Safety & `.bak` Config Preservation

Every file-based config installer in `src/install.rs` (Claude Desktop, Cursor, Windsurf, Zed, OpenCode, and Codex TOML) enforces the same safety pipeline:

1. **Non-invasive detection:** Never creates missing application directories — if a client's parent config folder does not exist, that client is cleanly skipped.
2. **Symlink & file-type safety (`validate_config_file_path` & `validate_backup_file_path`):**
   - Refuses dangling or unresolvable symlinks.
   - Refuses symlinks whose canonical target escapes the config's parent directory.
   - Refuses non-regular files (such as directories or FIFOs) for both the config file and its `.bak` backup target.
   - Refuses to overwrite an existing symlink at `<config>.bak`.
3. **Preserves unrelated settings & comments:** Merges only the PanyaForge entry under its target section (`mcpServers`, `context_servers`, `mcp`, or `[mcp_servers.<tag>]`), keeping all other servers, top-level keys, and (for TOML) comments intact.
4. **Corrupt-config protection:** Validates UTF-8 and parses existing JSON/TOML syntax before making any modification. If the existing file is invalid JSON/TOML, has a non-object root, or has a non-object target section, PanyaForge aborts cleanly — **no `.bak` file is written and the original file is left untouched**.
5. **Automatic `.bak` backup:** When updating an existing valid config, PanyaForge atomically writes the exact original bytes to `<config-filename>.bak` in the same directory (preserving file permissions) before updating the target.
6. **Atomic replacement (`atomic_write_config`):** Writes to a unique sibling temp file (`.<filename>.<uuid>.tmp`, `0o600` on Unix when preserving permissions), flushes to disk with `sync_all()`, restores original permissions, and atomically renames into place — removing the temp file on any error so configs can never be truncated on crash.

---

## 4. Zero-Data-Loss Migration from `data-factory`

> **สรุปภาษาไทย:** ผู้ใช้เดิมของ `data-factory` สามารถอัปเกรดมาใช้ PanyaForge ได้ทันทีโดยไม่ต้องย้ายไฟล์หรือดาวน์โหลดโมเดลใหม่ ระบบจะอ่านคลัง `~/.data-factory` อัตโนมัติ มองเห็นโมเดล MLX และ Python venv เดิมแบบปลอดภัย (read-only) โดย `python3 panyaforge_cli.py ...` เป็น shim ส่งต่อไปยังไบนารี Rust โดยอัตโนมัติ ขณะที่ `factory.py` ยังคงเป็น upstream NoseKnows Python CLI เดิม

### 4.1 Store Resolution Precedence

PanyaForge resolves its data store root (`StorePaths::resolve` in `src/config.rs`) in strict priority order:

```text
1. $PANYAFORGE_HOME         (non-empty env var → using_legacy_store = false)
2. $DATA_FACTORY_HOME       (non-empty env var → using_legacy_store = true)
3. $NOSEKNOWS_HOME          (non-empty env var → using_legacy_store = true)
4. ~/.panyaforge            (if directory exists → using_legacy_store = false)
5. ~/.data-factory          (if directory exists → using_legacy_store = true)
6. ~/.noseknows             (if directory exists → using_legacy_store = true)
7. ~/.panyaforge            (default path for brand-new installs)
```

- **Upgrading in place:** If `~/.data-factory` already exists and `~/.panyaforge` does not, PanyaForge automatically opens `~/.data-factory` directly — all existing `sessions/`, `ocr/`, `asr/`, `processed/`, `exports/`, `models/`, `jobs/`, `reports/`, `evals/`, `deployments/`, and Second Brain data remain immediately accessible with zero copying.
- **Browser-open env compatibility:** Both `PANYAFORGE_NO_OPEN` and `DATA_FACTORY_NO_OPEN` are honored (any non-empty value other than `0` or `false` suppresses browser opening).

### 4.2 Automatic Read-Only Visibility of Legacy MLX Models & Virtualenvs

Even if you move to a fresh `~/.panyaforge` store (or set `PANYAFORGE_HOME`), PanyaForge keeps your existing Apple Silicon MLX assets visible without modifying or duplicating them:

- **Legacy MLX Models (`~/.data-factory/mlx-models`):**
  - Automatically attached as `legacy_mlx_models` whenever `~/.data-factory/mlx-models` (or `<store_root>/mlx-models`) exists.
  - Surfaced in `panyaforge hf local`, the web UI, and `panyaforge_local_models` / `panyaforge_hf_catalog` with `"source": "legacy_mlx"` and marked **read-only** (`deletable: false`).
  - `panyaforge hf delete` (`delete_local_model`) strictly restricts deletions to direct non-symlink subdirectories inside `<store_root>/models` and **never** deletes files from `~/.data-factory/mlx-models` or the HuggingFace Hub cache.
- **Legacy MLX Virtualenvs (`~/.data-factory/mlx-venv*`):**
  - Hardware & environment detection (`discover_python_envs` in `src/hardware.rs`) scans Python environments in priority order:
    1. `~/.data-factory/mlx-venv*/bin/python3` (labeled `legacy:<name>`)
    2. `<store_root>/venv/bin/python3` and `<store_root>/mlx-venv*/bin/python3` (labeled `store:...`)
    3. Active `$VIRTUAL_ENV/bin/python3`
    4. System `python3` on `PATH`
  - Existing `mlx-lm` / `mlx-vlm` installations in `~/.data-factory/mlx-venv*` are automatically detected and reusable for training and serving without reinstalling dependencies.

### 4.3 Rust-Forwarding `python3 panyaforge_cli.py` Shim (and Upstream `factory.py`)

Scripts, cron jobs, and stdio MCP configs that need a Python entrypoint invoke the lightweight Rust-forwarding shim **`panyaforge_cli.py`**, while **`factory.py`** remains the upstream NoseKnows Python CLI:

- **Binary Discovery Order (`panyaforge_cli.py`):**
  1. `$PANYAFORGE_BIN` (explicit path or executable name on `PATH`)
  2. `<repo>/target/release/panyaforge` or `<repo>/target/debug/panyaforge` (newest build, tie-breaking in favor of `release`)
  3. `panyaforge` on `PATH`
- **Auto-Build Fallback (Zero Stdout Pollution):**
  - If no compiled binary is found, `panyaforge_cli.py` locates `cargo` (`PATH`, `$CARGO_HOME/bin`, `~/.cargo/bin`, or `~/.rustup/toolchains/*/bin`) and runs `cargo build --release` automatically.
  - During auto-build, `stdin` is detached (`DEVNULL`) and compiler `stdout` is redirected to `stderr`, keeping `python3 panyaforge_cli.py mcp` JSON-RPC `stdout` completely clean.
  - Set `PANYAFORGE_NO_AUTOBUILD=1` (or `true`/`yes`) to disable automatic compilation.
- **Zero-Overhead Exec Handoff:**
  - On macOS/Linux, `panyaforge_cli.py` replaces itself via `os.execv(bin_path, [bin_path, *args])` (on Windows, forwards exit code via `subprocess.run`).
  - Automatically preserves `DATA_FACTORY_*`, `PANYAFORGE_*`, `NOSEKNOWS_*`, and `HF_TOKEN`.
  - **Self-upgrading install:** Running `python3 panyaforge_cli.py install` (or `python3 panyaforge_cli.py install --all-clients`) invokes the compiled `panyaforge` binary directly as `argv[0]`, so your AI clients are registered against the native Rust `panyaforge` executable rather than the Python shim.

### 4.4 Optional: Cleanly Moving `~/.data-factory` to `~/.panyaforge`

Staying on `~/.data-factory` is fully supported indefinitely. If you prefer to standardize on `~/.panyaforge`:

```bash
# 1. Stop any running `panyaforge serve` or background jobs first.
# 2. Rename the directory (atomic on the same filesystem):
mv ~/.data-factory ~/.panyaforge

# 3. Verify store paths, sessions, models, Python envs, and MCP clients:
panyaforge doctor

# 4. Refresh MCP client registrations across all detected clients:
panyaforge install --all-clients
```

> **Tip / เคล็ดลับ:** If you previously registered the server under the old `data-factory` name in Claude Code / Codex / Gemini CLI and want to avoid duplicate entries, either run `panyaforge install --tag data-factory` to replace it in-place, or remove the old `data-factory` entry from your client and run `panyaforge install --all-clients`.

### 4.5 v4 -> v5 Zero-Downtime Upgrade

> **สรุปภาษาไทย:** อัปเกรดจาก v4 เป็น v5 ได้ทันทีโดยไม่ต้องรันสคริปต์ไมเกรตและไม่หยุดระบบ ไฟล์สถานะใหม่ของ v5 (`graph/hippo_dual_graph.json` และ `graph/synaptic_weights.json`) จะถูกสร้างแบบ lazy และ atomic เมื่อมีการ build/train ครั้งแรก โดยยังคงความเข้ากันได้เต็มรูปแบบกับ `~/.data-factory` และ `~/.noseknows`

- **Zero migration steps:** Replace or rebuild the `panyaforge` binary and restart `panyaforge serve` / MCP clients when convenient — existing v4 stores, sessions, RAG indexes, Knowledge Graphs, and MCP configs work immediately without schema migration or downtime.
- **Lazy, atomic v5 graph files:** The v5 Hippocampal Dual-Graph and Synaptic Plasticity files — `graph/hippo_dual_graph.json` and `graph/synaptic_weights.json` (under `<store_root>/graph/`) — are created **lazily and atomically** (temp file + `sync_all` + rename) on first build or training (`panyaforge graph build`, `panyaforge_graph_build`, `panyaforge_hippo_graph`, or synaptic weight training). Read paths degrade cleanly before those files exist.
- **Full `~/.data-factory` & `~/.noseknows` backward compatibility:** Existing `~/.data-factory` stores (sessions, read-only `mlx-models`, `mlx-venv*`, `factory.py`, and `factory_*` MCP aliases) and `~/.noseknows` Markdown vaults (bidirectional ingest/export, `workflows/*.md`, and `NOSEKNOWS_*` env vars) continue operating unmodified.

---

## 5. Multi-Machine Sync Bundles, NoseKnows Interop & Dual-Stack CLI (Phases 24–38)

> **สรุปภาษาไทย:** รองรับการซิงก์ Second Brain ข้ามเครื่อง (MacBook · Linux RTX · VPS) ด้วยชุดซิงก์ **SHA-256 CRDT Sync Bundle** แบบพกพา, การซิงก์ Markdown สองทางกับ **NoseKnows** (รวมถึงการส่งออกทักษะและเวิร์กโฟลว์เป็น `workflows/*.md`), และตัวเรียก **Rust-first Dual-Stack CLI (`panyaforge_cli.py`)** ที่ส่งต่อคำสั่ง Beyond-Paper ทั้ง 25 คำสั่งไปยังไบนารี Rust โดยตรง

### 5.1 Signed Portable SHA-256 CRDT Sync Bundles (MacBook · Linux RTX · VPS)

Synchronize Second Brain explicit memories, multi-agent blackboard entries, and mined procedural skill playbooks across **MacBook**, **Linux RTX** workstations, and remote **VPS** nodes — either **offline** (file transfer / sneakernet / Git / SCP) or **online** (over HTTP/MCP) — using tamper-evident, secret-redacted **Portable SHA-256 CRDT Sync Bundles** with fail-closed namespace scoping and atomic Last-Write-Wins (LWW) CRDT merging:

```bash
# 1. Export a signed, secret-redacted delta bundle on the source machine (e.g. MacBook)
panyaforge brain sync-bundle --action export --file /tmp/panyaforge_sync.json \
  --namespace ops --since 2026-01-01T00:00:00Z --json

# 2. Verify format version & canonical SHA-256 digest on the target machine (Linux RTX / VPS)
panyaforge brain sync-bundle --action verify --file /tmp/panyaforge_sync.json --json

# 3. Preview CRDT/LWW merge counts without mutating local store files
panyaforge brain sync-bundle --action import --file /tmp/panyaforge_sync.json --dry-run --json

# 4. Apply atomic CRDT/LWW merge
panyaforge brain sync-bundle --action import --file /tmp/panyaforge_sync.json --json
```

- **MCP Tool (`panyaforge_sync_bundle`):** Exposes the same `action: "export" | "verify" | "import"` workflow to any connected AI client, with optional `namespace`, `since` (RFC3339 incremental cutoff), `include_memories`, `include_blackboard`, `include_skills`, `bundle`, and `dry_run` parameters.
- **HTTP Endpoints:** `POST /api/brain/sync-bundle/export` and `POST /api/brain/sync-bundle/import` enforce bearer/guest-token scopes (`ReadOnly` guest tokens are rejected on import). For remote VPS binding, scoped guest tokens, and multi-device deployment topology, see [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md).

### 5.2 Bidirectional NoseKnows Markdown Sync & `workflows/*.md` Export

PanyaForge interoperates bidirectionally with plain-Markdown **NoseKnows** vaults (`<notes_dir>/<slug>.md` and `<notes_dir>/scopes/<scope>/<slug>.md`), with path-traversal/symlink protection, secret redaction by default, and atomic writes:

```bash
# Ingest NoseKnows Markdown notes incrementally into the PanyaForge Second Brain
panyaforge brain ingest-noseknows --path /path/to/noseknows-home --json
# (Pass --no-redact only when explicitly opting out of secret redaction)

# Export PanyaForge memories (and optionally documents) back to NoseKnows Markdown
panyaforge brain export-noseknows --out-dir /path/to/nk-export \
  --scope engineering --include-docs --json
```

- **HTTP Endpoints:** `POST /api/brain/ingest-noseknows` and `POST /api/brain/export-noseknows` mirror the CLI commands for Web UI and remote automation.
- **Procedural Skills & Recurring Workflows (`workflows/*.md`):** Mined procedural skill playbooks and recurring developer workflows export as NoseKnows-compatible YAML-frontmatter Markdown files under `<dest_dir>/workflows/*.md` (`export_skills_and_workflows_to_noseknows_md` in `src/brain/export_noseknows.rs`) with fail-closed scope isolation, secret redaction, collision-free filenames, and atomic writes.

### 5.3 `panyaforge_cli.py` Rust-First Dual-Stack Forwarding (25 Beyond-Paper Commands)

`panyaforge_cli.py` serves as the official Rust-first Python wrapper for scripts, crontabs, and stdio MCP configs — invoking the compiled Rust `panyaforge` binary directly with zero stdout pollution (auto-building via `cargo build --release` when needed and preserving `PANYAFORGE_*`, `DATA_FACTORY_*`, `NOSEKNOWS_*`, and `HF_TOKEN` environment variables), while `factory.py` remains the upstream NoseKnows Python CLI.

All **25 Beyond-Paper Rust commands** (`BEYOND_PAPER_COMMANDS` in `panyaforge_cli.py`) are forwarded directly to the native `panyaforge` binary:

| Command Group | Count | Forwarded Subcommands (`python3 panyaforge_cli.py <group> <subcommand>`) |
|---|---:|---|
| `brain` | **7** | `workflows`, `gaps`, `sync-bundle`, `watch`, `blackboard`, `consolidate`, `skills` |
| `rag` | **6** | `agentic`, `rerank`, `raptor`, `budget-pack`, `verify`, `prospective` |
| `graph` | **9** | `code-impact`, `why`, `decisions`, `time-travel`, `contradictions`, `hippo-build`, `hippo-query`, `predict-links`, `plasticity` |
| `bridge` | **3** | `feedback`, `flywheel`, `benchmark` |

For VPS authentication, guest-token scope enforcement across these HTTP/MCP surfaces, and remote deployment guides, see [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md).

---

## Related Documentation

- **[VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md)** — Remote VPS binding, bearer auth, fail-closed guest token scopes, and multi-device sync deployment
- **[docs/SECOND_BRAIN_MCP.md](./SECOND_BRAIN_MCP.md)** — Deep-dive Universal Second Brain, Hybrid RAG, Knowledge Graph / GraphRAG, and Brain-to-Factory Bridge MCP guide
- **[docs/ARCHITECTURE.md](./ARCHITECTURE.md)** — Pure-Rust architecture and module map
- **[docs/FINETUNING_GUIDE.md](./FINETUNING_GUIDE.md)** — 15 fine-tuning paradigms and 9 training backends
- **[docs/MULTI_PLATFORM_SERVING.md](./MULTI_PLATFORM_SERVING.md)** — 9 local/cloud serving engines and quantization plans
