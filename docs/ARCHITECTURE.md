# PanyaForge Technical Architecture · สถาปัตยกรรมทางเทคนิคของปัญญาฟอร์จ

> **PanyaForge (`panyaforge` v0.2.0 — ปัญญาฟอร์จ · โรงงานปัญญา)** is a pure-Rust, local-first **Universal Second Brain** (Cross-AI Memory Vault, Hybrid RAG, Knowledge Graph / GraphRAG, Universal MCP Hub & OpenAI-Compatible RAG Proxy) unified with a **Local AI Data Factory** (Ingestion, Preprocessing, 15 Fine-Tuning Paradigms, Evaluation, HuggingFace Hub & 9-Engine Model Serving) shipped as a single compiled binary.
>
> **ปัญญาฟอร์จ** คือระบบ **Universal Second Brain** และ **โรงงานข้อมูล AI แบบรันในเครื่อง (Local-First)** ที่เขียนด้วย Rust ล้วนในไบนารีเดียว รวมคลังความจำข้าม AI, Hybrid RAG, Knowledge Graph / GraphRAG, Universal MCP Hub (stdio + Streamable HTTP), OpenAI-Compatible RAG Proxy และสายการผลิตข้อมูล/Fine-Tuning/Serving ไว้ครบวงจร

---

## 1. End-to-End Architecture Diagram · แผนภาพสถาปัตยกรรมครบวงจร

```mermaid
flowchart LR
    subgraph Clients["1. AI Clients & SDKs (12 MCP Clients + OpenAI SDK)"]
        MCPClients["12 MCP Clients\n(Claude Desktop · Claude Code · Codex CLI\nCursor · Windsurf · Antigravity · Cline\nRoo Code · Zed · VS Code Copilot\nGemini CLI · OpenCode)"]
        OpenAISDK["OpenAI SDK / Local Apps\n(/v1/chat/completions\n/v1/embeddings · /v1/models)"]
        WebStudio["Embedded Web Studio\n(8 Tabs · 3D Factory & Vault Bay\n127.0.0.1 Axum UI + SSE)"]
    end

    subgraph Gateway["2. Universal MCP Hub, HTTP API & OpenAI Proxy"]
        MCPStdio["MCP Stdio JSON-RPC 2.0\n(src/mcp.rs · 62 Tools (12 Core + 50 Brain)\n31+5 Resources · 19 Prompts)"]
        MCPHttp["MCP Streamable HTTP\n(src/mcp_http.rs · /mcp · /mcp/info\n256-Session LRU · 24h TTL)"]
        AxumAPI["Axum 0.7 Local Server\n(src/server/* · Origin CSRF Guard\nSecurity Headers · 16 MiB Cap)"]
        RAGProxy["OpenAI RAG Proxy\n(src/bridge/proxy.rs\nLoopback/SSRF-Guarded Upstream)"]
    end

    subgraph SecondBrain["3. Pure-Rust Second Brain Engine"]
        BrainVault["Second Brain Vault\n(src/brain/: memory · ingest · chunker\nThai/UTF-8 Grapheme-Safe Chunks)"]
        HybridRAG["Pure-Rust Hybrid RAG\n(src/rag/: Thai/EN Tokenizer · BM25F\nHash/OpenAI Vectors · RRF+MMR · Packer)"]
        GraphRAG["Knowledge Graph & GraphRAG\n(src/graphrag/: Extractor · Multi-Graph\nPageRank/PPR · LPA Communities · DRIFT)"]
    end

    subgraph Bridge["4. Brain-to-Factory Bridge"]
        BridgeDS["Dataset Synthesizer\n(src/bridge/datasets.rs\nRAG-SFT · Graph CoT · DPO · Embeddings · MCP SFT)"]
        BridgeEval["RAGAS-Style Evaluator\n(src/bridge/eval.rs\nRecall/MRR/NDCG · Faithfulness · Mode Compare)"]
    end

    subgraph Factory["5. Local AI Data Factory & Runtime"]
        Prep["Collect, Import & Preprocess\n(src/collect · import · media · redact\nsrc/preprocess: NFC/Thai · SimHash · Zero-Leak Split)"]
        Finetune["15 Fine-Tune Exporters & Trainer\n(src/finetune · src/postprocess\nsrc/trainer -> train_bridge.py · 9 Backends)"]
        Deploy["9 Serving Engines\n(src/deploy -> serve_bridge.py\nvLLM · SGLang · TRT-LLM · MLX · llama.cpp\nOllama · ExLlamaV2 · ONNX · OpenVINO)"]
        HFHub["Pure-Rust HF Hub\n(src/hf: Search · Range Resume\nLFS SHA-256 · Local Inventory)"]
    end

    MCPClients <--> MCPStdio
    MCPClients <--> MCPHttp
    OpenAISDK <--> RAGProxy
    WebStudio <--> AxumAPI

    MCPStdio <--> BrainVault & HybridRAG & GraphRAG & BridgeDS & BridgeEval & Prep & Finetune & Deploy & HFHub
    MCPHttp <--> MCPStdio
    AxumAPI <--> BrainVault & HybridRAG & GraphRAG & BridgeDS & BridgeEval & Prep & Finetune & Deploy & HFHub
    RAGProxy <--> HybridRAG & GraphRAG
    RAGProxy -. "Validated Local/Remote Upstream" .-> Deploy

    BrainVault <--> HybridRAG
    BrainVault <--> GraphRAG
    HybridRAG <--> GraphRAG
    Prep --> BrainVault

    BrainVault & HybridRAG & GraphRAG --> BridgeDS
    HybridRAG & GraphRAG --> BridgeEval
    BridgeDS --> Finetune
    BridgeEval -. "Low-Score Diagnostics -> Fine-Tune" .-> BridgeDS
    Prep --> Finetune --> Deploy
    HFHub --> Finetune
    HFHub --> Deploy
```

---

## 2. Rust-First Design Philosophy · แนวคิดการออกแบบด้วย Rust ล้วน

PanyaForge keeps the entire Second Brain, Hybrid RAG, Knowledge Graph/GraphRAG, MCP Hub, Data Factory pipeline, Web Studio, and HF Hub stack in **pure Rust** (`edition = "2021"`), requiring zero Python packages, zero C/C++ bindings, and zero external vector or graph databases for daily operation.

ปัญญาฟอร์จวางแกนกลางทั้งหมดไว้ใน **Rust ล้วน** ทำให้ไม่ต้องติดตั้งฐานข้อมูลเวกเตอร์ ฐานข้อมูลกราฟ หรือไลบรารี Python/C เสริมสำหรับการใช้งานประจำวัน:

- **Single-Binary CLI, Web Studio, MCP Hub & OpenAI Proxy**: `clap` CLI (`src/main.rs`, `src/cli_brain.rs`), `axum` 0.7 local server (`src/server/`), all **10** frontend studio assets compiled in via `include_str!` (`src/ui.rs`), stdio + Streamable HTTP MCP server (`src/mcp*.rs`), and OpenAI-compatible `/v1/*` RAG proxy (`src/bridge/proxy.rs`).
- **Round 2 Universal Second Brain (`src/brain/`, `src/rag/`, `src/graphrag/`)**: Explicit cross-AI memory vault with namespace/TTL/pin/conflict checks; universal multi-source ingestion (AI sessions, Obsidian/Markdown, code, OCR/ASR, JSON/CSV/HTML); Thai/English/code tokenizer with Sara Am & grapheme safety; BM25F + signed feature-hashing / optional OpenAI-compat vectors with Weighted RRF + MMR; deterministic PageRank/PPR Knowledge Graph & hierarchical LPA communities supporting Local, Global, and Hybrid (DRIFT) GraphRAG.
- **Brain-to-Data-Factory Closed Loop (`src/bridge/`)**: Converts Second Brain memories, chunks, and Knowledge Graph subgraphs directly into training-ready JSONL datasets (`sft_chatml`, `reasoning_cot`, `embedding`, `dpo`, `tool_calling` / MCP SFT), evaluates retrieval/grounding quality with RAGAS-inspired metrics, and serves live RAG/GraphRAG-augmented completions through `/v1/chat/completions`.
- **Scoped External Runtime Bridges (`bridges/`)**: Only GPU/Apple-Silicon ML training and inference runtimes live outside Rust, isolated behind two **stdlib-only Python 3.9+** bridges:

| Bridge | Invoked By | Responsibility · หน้าที่ | Isolation Contract · ขอบเขตการแยกส่วน |
|---|---|---|---|
| `bridges/train_bridge.py` | `src/trainer.rs` | Probes Python ML venvs (`--check-env`), validates configs (`--dry-run`), and runs fine-tuning across 9 backends (`mlx`, `trl`, `unsloth`, `llama_factory`, `axolotl`, `torchtune`, `verl`, `deepspeed`, `ms_swift`). | Zero third-party Python imports; streams structured `[PANYAFORGE_EVENT]` JSON progress over stdout for Rust state & SSE; forwards `SIGTERM`/`SIGINT` cleanly. |
| `bridges/serve_bridge.py` | `src/deploy/runner.rs` | Probes installed serving runtimes (`--probe`), previews launch commands (`--dry-run`), and launches local inference engines. | Zero third-party Python imports; isolates child runtimes in a new process group (`start_new_session=True`) and tears down the full tree on stop. |

---

## 3. Complete Module Tree · โครงสร้างโมดูลทั้งหมด

### 3.1 Core CLI, Config & Shared Domain (`src/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/lib.rs`, `src/main.rs` | Library crate root and `clap` CLI entry point wiring Data Factory commands, Round 2 `brain`/`rag`/`graph`/`bridge` commands, HTTP Studio, and MCP server. |
| `src/cli_brain.rs` | Dedicated CLI subcommands (`BrainCommand`, `RagCommand`, `GraphCommand`, `BridgeCommand`) for memory CRUD, corpus sync, Hybrid RAG, GraphRAG, dataset export, RAG eval, and backup/restore. |
| `src/types.rs` | Data Factory domain types (`MessageRecord`, `TurnPair`, `OcrRecord`, `AsrRecord`, `PreprocessConfig`/`Report`, 15 `FinetuneParadigm`s, 9 `FinetuneBackend`s, 9 `DeployEngine`s, `HfDownloadTask`, `HardwareInfo`). |
| `src/config.rs` | Store directory layout (`StorePaths`), `PANYAFORGE_HOME` / `~/.data-factory` resolution, `atomic_write`, `clean_name`, `safe_join`, `verify_within_base`, UTF-8 `truncate_chars`. |
| `src/brand.rs` | Bilingual (EN/TH) branding constants, agent display names, and curated HuggingFace model catalog. |
| `src/hardware.rs` | Host OS/arch/CPU/RAM/NVIDIA/Apple-Silicon/ROCm GPU discovery, CLI binary probing, and Python venv detection. |
| `src/profile.rs`, `src/search.rs` | Store statistics (`ProfileStats`), next-step recommendations, and Thai ZWSP/BOM-normalized session full-text search. |

### 3.2 Round 2: Universal Second Brain (`src/brain/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/brain/mod.rs` | Second Brain facade: `brain_overview`, end-to-end `sync_second_brain` (ingest → RAG index → graph build), cascading memory deletion, timeline builder, and secret-redacted backup export/import (`BrainBackupBundle`). |
| `src/brain/types.rs` | Shared Round 2 domain models (`MemoryItem`, `MemoryKind`, `BrainDocument`, `BrainChunk`, `RagQueryRequest`/`Response`, `GraphEntity`, `GraphEdge`, `GraphClaim`, `GraphCommunity`, `KnowledgeGraphSnapshot`, `BrainDatasetExportConfig`, `RagEvalReport`, `BrainProxyChatRequest`). |
| `src/brain/memory.rs` | Persistent explicit memory vault (`brain/memories.jsonl`): secret redaction, per-namespace SHA-256 deduplication, TTL expiry, pinning, supersede history, conflict detection (`find_potential_conflicts`), Markdown export, and Thai/EN recall ranking. |
| `src/brain/ingest.rs` | Universal multi-source ingestion (AI sessions, explicit memories, OCR/ASR stores, Obsidian vaults, Markdown, code, JSON/JSONL, CSV/TSV, HTML) into `brain/documents.jsonl` and `brain/chunks.jsonl` with incremental content-hash sync, git repo context detection, and PII/secret scrubbing. |
| `src/brain/chunker.rs` | Structure-aware multilingual (EN + Thai + Code) chunker (`DEFAULT_CHUNK_TOKENS = 384`, overlap `48`) producing UTF-8 & grapheme-boundary-safe `BrainChunk`s with exact Unicode char offsets (`char_start..char_end`) and section breadcrumbs. |

### 3.3 Round 2: Pure-Rust Hybrid RAG (`src/rag/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/rag/mod.rs` | Hybrid RAG facade coordinating BM25F indexing, vector indexing, auto-index-on-demand queries, incremental chunk upsert/removal, and `rag/stats.json` persistence. |
| `src/rag/tokenizer.rs` | Zero-dependency multilingual tokenizer (EN + Thai + CJK + Code): Unicode NFC + Thai NFD Sara Am composition (`\u{0E4D}\u{0E32}` → `\u{0E33}`), ZWSP/BOM stripping, Thai grapheme-cluster 2/3-grams + technical lexicon, code identifier splitting (`C++`, `src/rag/tokenizer.rs`), and bilingual EN↔TH query expansion. |
| `src/rag/bm25.rs` | Field-weighted BM25F inverted index (`rag/bm25.json`) with title/section/tags/text weights (`2.5` / `1.8` / `2.0` / `1.0`), query coverage boost, snippet extraction, and corpus term suggestions. |
| `src/rag/vector.rs` | Deterministic offline signed feature-hashing (`local_hash`) over tokens + char 3/4-grams (`rag/vectors.json`), plus optional OpenAI-compatible remote embeddings (`openai_compat`) guarded by strict SSRF validation (`validate_embedding_endpoint`) with automatic offline fallback. |
| `src/rag/retriever.rs` | Hybrid fusion retriever combining BM25F + vector search via Weighted Reciprocal Rank Fusion (`RRF_K = 60`), adaptive query-intent alpha tuning, metadata/namespace/date filtering, recency boost, Maximal Marginal Relevance (MMR) diversity, sibling chunk stitching, and score explanations. |
| `src/rag/packer.rs` | Token-budgeted context packer (`pack_hits`, `pack_hits_with_graph_summary`, `pack_for_mcp`, `pack_as_markdown_footnotes`) with Thai/CJK-aware token estimation, bounded GraphRAG preamble (≤35% budget), provenance citations, and XML/prompt-injection delimiter neutralization. |

### 3.4 Round 2: Knowledge Graph & GraphRAG (`src/graphrag/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/graphrag/mod.rs` | GraphRAG facade orchestrating graph build from Second Brain corpus, community detection, Local/Global/Hybrid (DRIFT) GraphRAG retrieval, neighbor/path traversal, and exports. |
| `src/graphrag/extractor.rs` | Pure-Rust multilingual (EN + Thai + Code) entity, typed directed relation, and structured claim extractor with canonical key normalization. |
| `src/graphrag/graph.rs` | Persistent directed multi-graph (`graph/graph.json`) implementing PageRank, Personalized PageRank (HippoRAG-style), entity resolution, k-hop subgraph extraction, shortest-path explanation (EN/TH), and Mermaid / GraphML 1.0 exporters. |
| `src/graphrag/community.rs` | Deterministic PageRank-weighted Label Propagation (LPA) hierarchical community detection, community summarization, cross-community bridge discovery, and graph health/temporal growth analytics. |
| `src/graphrag/search.rs` | GraphRAG retrieval engine uniting entity seeding, Personalized PageRank (`PPR_DAMPING = 0.85`), community ranking, and Hybrid RAG passage fusion into token-budgeted context packs. |

### 3.5 Round 2: Brain-to-Data-Factory Bridge & OpenAI Proxy (`src/bridge/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/bridge/mod.rs` | Bridge facade linking Second Brain/RAG/GraphRAG with fine-tuning dataset synthesis, RAG evaluation, and OpenAI-compatible local serving. |
| `src/bridge/datasets.rs` | Synthesizes training-ready JSONL datasets (`sft_chatml`, `reasoning_cot`, `embedding`, `dpo`, `tool_calling` / MCP SFT, and full suite manifest) into `exports/brain_*` with post-process schema validation and secret redaction. |
| `src/bridge/eval.rs` | Pure-Rust RAGAS-inspired evaluator computing bounded `[0.0, 1.0]` metrics (Recall@k, Precision@k, MRR, NDCG@k, Faithfulness, Answer Relevance, Citation Accuracy, Graph Entity Coverage), zero-label self-eval case generation, retrieval-mode comparison, bilingual diagnostics, and atomic history persistence in `evals/`. |
| `src/bridge/proxy.rs` | OpenAI-compatible `/v1/chat/completions`, `/v1/embeddings`, and `/v1/models` handler backed by local Hybrid RAG, GraphRAG, and offline embeddings; supports 100% local dry-run mode or forwarding to auto-discovered / SSRF-validated upstream inference servers with redacted error handling. |

### 3.6 Universal MCP Hub (`src/mcp*.rs` & `src/install.rs`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/mcp.rs` | Pure-Rust stdio newline-delimited JSON-RPC 2.0 MCP server dispatching **62** MCP tools (**12** core Data Factory: 9 canonical `panyaforge_*` + 3 legacy `factory_*` aliases `factory_log`, `factory_search`, `factory_show`, plus **50** Second Brain/RAG/GraphRAG/Beyond-Paper/Hippo v5/Bridge tools), **31** static resources (+ **5** URI templates), and **19** prompts. |
| `src/mcp_brain.rs` | Tool schemas and handlers for all **50** Second Brain, Hybrid RAG, Knowledge Graph/GraphRAG, Beyond-Paper, Neuro-Hippocampal v5 (`panyaforge_hippo_graph`, `panyaforge_prospective_prefetch`), Bridge, and unified search MCP tools (`panyaforge_brain_*`, `panyaforge_rag_*`, `panyaforge_graph_*`, `panyaforge_hippo_graph`, `panyaforge_prospective_prefetch`, `panyaforge_bridge_*`, `panyaforge_unified_search`). |
| `src/mcp_resources.rs` | MCP Resources (`resources/list`, `resources/templates/list`, `resources/read`) exposing **31** static `panyaforge://` URIs (12 foundational + 15 Beyond-Paper/governance + 4 v5 Neuro-Hippocampal/Prospective resources) and **5** URI templates (`memories/{namespace}`, `entity/{key}`, `document/{id}`, `community/{id}`, `similar/{chunk_id}`). |
| `src/mcp_prompts.rs` | MCP Prompts (`prompts/list`, `prompts/get`) providing **19** live pre-hydrated bilingual (EN/TH) slash-prompts (8 foundational + 11 Beyond-Paper/governance prompts, with `graphrag-deep-dive` and `benchmark-beyond-paper` enriched in v5). |
| `src/mcp_http.rs` | Streamable HTTP MCP transport (`2025-03-26` & `2024-11-05` compatible) mounted at `/mcp` (`POST` single/batch JSON-RPC up to 32, `GET` SSE stream, `DELETE` session teardown, `OPTIONS` localhost CORS) and `/mcp/info` discovery/metrics, with strict Origin checks and bounded session state (`MAX_SESSIONS = 256`, `24h` idle TTL). |
| `src/install.rs` | Universal MCP client catalog & atomic config installers/uninstallers supporting **12 MCP clients**: Claude Desktop, Claude Code, OpenAI Codex CLI, Cursor, Windsurf, Google Antigravity, Cline, Roo Code, Zed, VS Code Copilot, Gemini CLI, and OpenCode (with `.bak` backups and binary/URL validation). |

### 3.7 Data Factory Pipelines (`src/collect/`, `src/preprocess/`, `src/finetune/`, `src/postprocess/`, `src/deploy/`, `src/hf/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/collect/{mod,claude,codex,agents}.rs`, `src/import.rs`, `src/media.rs`, `src/redact.rs` | Parallel local-agent session collection (`rayon`, 16 MiB bounded JSONL readers), ChatGPT/Claude/Grok/JSON/ZIP import with ZIP-bomb caps, OCR/ASR indexing with split-priority holdout, and secret/PII scrubbing (Thai 13-digit National ID checksum, Luhn cards, PEM/API keys). |
| `src/preprocess/{mod,normalize,quality,dedup}.rs` | Unicode NFC + Thai normalization, quality/refusal/repetition filters, exact SHA-256 + 64-bit 4-band LSH SimHash near-dedup, UTF-8 safe chunking, and deterministic SHA-256 zero-leakage session splits. |
| `src/finetune/{mod,sft,preference,specialized,configs}.rs`, `src/trainer.rs` | 15 fine-tuning JSONL exporters (5 SFT/CPT, 5 Preference/RLVR, 5 Specialized), runnable training config/script generation for 9 backends, and async `JobManager` supervising `train_bridge.py` with SSE streaming. |
| `src/postprocess/{mod,validators,templates,eval,modelcard}.rs` | Per-paradigm schema validation/repair, 6 chat-template compliance checks (`chatml`, `gemma`, `llama3`, `mistral`, `typhoon`, `deepseek`), offline ROUGE-L/exact/refusal eval, and HF Model Card generation. |
| `src/deploy/{mod,vllm,sglang,tensorrt,local_engines,runner}.rs` | Hardware-aware deployment planners for 9 serving engines (vLLM, SGLang, TensorRT-LLM, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX Runtime GenAI, OpenVINO) plus `ServeManager` live lifecycle & log tailing. |
| `src/hf/{mod,download,local}.rs` | Pure-Rust HuggingFace Hub REST client (`reqwest` + `rustls-tls`), resumable HTTP Range streaming downloader (`DownloadManager`) with LFS SHA-256 verification, and symlink-safe local model inventory. |

### 3.8 Local HTTP Server & Embedded Web Studio (`src/server/`, `src/ui.rs`, `web/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/server/mod.rs` | Axum 0.7 router assembly (`/`, `/api/health`, `/api/capabilities`, `/api/*`, `/v1/*`, `/mcp*`), localhost-only bind (`127.0.0.1`), 16 MiB body cap, Origin CSRF guard, and security headers middleware. |
| `src/server/routes_brain.rs` | Second Brain (`/api/brain/*`), Hybrid RAG (`/api/rag/*`), Knowledge Graph (`/api/graph/*`), Bridge (`/api/bridge/*`), MCP client catalog (`/api/mcp/clients`), and OpenAI-compatible RAG proxy (`/v1/models`, `/v1/chat/completions`, `/v1/embeddings`). |
| `src/server/routes_{data,train,hf,deploy}.rs` | Data ingestion/preprocess/postprocess, fine-tune export & job SSE, HuggingFace search/download SSE/local models, and deploy plan & live serve routes. |
| `src/ui.rs` | Single-binary HTML renderer embedding all **10** `web/` assets via `include_str!`, generating the 3D isometric Factory Floor (including the south-east **Second Brain Core & MCP Vault Bay**, `.brain-vault` with violet memory packet belts), live studio hydration, and XSS/inline-script escapers. |
| `web/index.html`, `web/styles.css` | 8-tab single-page studio shell (Tab 1 Factory Floor · **Tab 2 Second Brain & GraphRAG Studio** · Tab 3 HF Hub · Tab 4 Pre-Processing · Tab 5 Fine-Tuning · Tab 6 Post-Process & Eval · Tab 7 Deploy & Serve · Tab 8 Explorer) with daylight/forged-iron themes. |
| `web/i18n.js` | Zero-dependency TH/EN localization engine covering all 8 tabs plus shared `window.PF` helpers including `PF.esc()`. |
| `web/factory3d.js` | 3D isometric factory camera/interaction controller (clicking the **3D Second Brain Vault Bay** jumps directly to Tab 2 `#tab-brain`), tab router, live badge updater (`#badge-brain-nodes`), and theme/language switcher. |
| `web/studio_brain.js` | **Tab 2 Second Brain & GraphRAG Studio** controller: KPI & readiness strip, Card 1 Ingest & Sync, Card 2 Interactive Canvas Knowledge Graph Explorer (`#brain-graph-canvas` with community palette, neighbors, shortest path, Mermaid/GraphML export), Card 3 Hybrid RAG & GraphRAG Playground with suggestion pills & packed context preview, Card 4 Cross-AI Memory Vault, Conflict Detector & Timeline, Card 5 Fine-Tuning & RAGAS Eval Bridge, and Card 6 1-Click 12-Client Universal MCP Connect Wizard. |
| `web/studio_{data,hf,train_deploy}.js` | Pre-Processing, Post-Processing & Eval, Data Explorer, HuggingFace Hub browser/downloader, Fine-Tuning Studio, and Multi-Platform Deploy Hub UI controllers. |

### 3.9 Integration Test Suites (`tests/`)

| File | Coverage |
|---|---|
| `tests/brain_rag_tests.rs` | Second Brain memory vault, ingestion, Thai/UTF-8 chunking, BM25F + vector indexing, Hybrid RRF/MMR retrieval, and context packing. |
| `tests/graphrag_tests.rs` | Entity/relation/claim extraction, PageRank/PPR, LPA communities, shortest path, bridges, Local/Global/DRIFT GraphRAG, and Mermaid/GraphML export. |
| `tests/bridge_proxy_tests.rs` | Brain-to-Factory dataset synthesis (all formats + MCP SFT), RAGAS-style evaluation & mode comparison, and OpenAI `/v1/*` proxy + SSRF rejection. |
| `tests/mcp_second_brain_tests.rs` | Universal MCP Hub over stdio and Streamable HTTP (`/mcp`, `/mcp/info`), 62 tools (12 core + 50 brain), 31 static resources + 5 templates, 19 prompts, session LRU/TTL, and 12-client config installers. |
| `tests/cli_e2e_tests.rs`, `tests/pipeline_tests.rs`, `tests/deploy_server_tests.rs`, `tests/hf_tests.rs`, `tests/stress_and_adversarial_tests.rs`, `tests/ui_contract_tests.rs` | Compiled binary CLI workflows, full Data Factory pipeline, 9-engine deploy & Axum HTTP contract, mock HF Hub Range/SHA-256 downloads, adversarial/security stress tests, and UI DOM/XSS contract verification. |

---

## 4. Storage Directory Map · โครงสร้างโฟลเดอร์จัดเก็บข้อมูล

**Store Root Resolution (`src/config.rs`, `StorePaths::resolve`) · ลำดับการเลือกโฟลเดอร์หลัก:**
1. `PANYAFORGE_HOME` (highest priority · ลำดับแรก)
2. `DATA_FACTORY_HOME` (legacy env compatibility)
3. `~/.panyaforge/` (if already present)
4. `~/.data-factory/` (if already present — preserves backward compatibility · รองรับข้อมูลเดิมอัตโนมัติ)
5. `~/.panyaforge/` (default for fresh installs · ค่าเริ่มต้นสำหรับเครื่องใหม่)

```text
<STORE_ROOT>/   ($PANYAFORGE_HOME  |  ~/.panyaforge/  |  legacy ~/.data-factory/)
├── brain/                              # Second Brain Vault (Round 2)
│   ├── memories.jsonl                  # Explicit cross-AI memories (redacted, deduped, pinned, TTL)
│   ├── documents.jsonl                 # Normalized source documents (sessions, Obsidian, code, OCR/ASR)
│   └── chunks.jsonl                    # UTF-8 & Thai grapheme-safe chunks with char offsets & SHA-256
├── rag/                                # Pure-Rust Hybrid RAG Indexes (Round 2)
│   ├── bm25.json                       # Field-weighted BM25F inverted index
│   ├── vectors.json                    # Signed feature-hashing or OpenAI-compat dense vector index
│   └── stats.json                      # Index health, chunk/term counts, and embedding metadata
├── graph/                              # Knowledge Graph, GraphRAG & v5 Neuro-Hippocampal Store
│   ├── graph.json                      # Entities, weighted edges, claims, PageRank & LPA communities
│   ├── code_impact.json                # Multi-language code dependency, call & blast-radius graph (Round 4)
│   ├── hippo_dual_graph.json           # v5 Neuro-Hippocampal bipartite dual-graph (atomic, 64 MiB cap)
│   └── synaptic_weights.json           # v5 Hebbian synaptic plasticity edge weights (mutex-locked, 16 MiB cap)
├── sessions/                           # Collected & imported local AI conversation logs (<source>/*.jsonl)
├── ocr/                                # Indexed multimodal OCR records (ocr.jsonl)
├── asr/                                # Indexed multimodal ASR records (asr.jsonl)
├── processed/                          # Preprocessed, deduplicated, zero-leakage train/val/test splits
├── exports/                            # Fine-tuning datasets (15 paradigms) + Bridge exports:
│   ├── brain_<format>/                 # Bridge-synthesized datasets (sft_chatml, reasoning_cot, dpo, embedding)
│   ├── brain_mcp_tool_calling/         # Bridge-synthesized MCP tool-calling SFT trajectories
│   └── second_brain_suite_manifest.json# Unified Bridge export suite manifest
├── evals/                              # Evaluation reports (Bridge RAGAS evals + Post-process evals):
│   ├── latest_rag_eval.json            # Latest atomic RAG/GraphRAG evaluation report
│   └── rag_eval_history.jsonl          # Bounded history (latest 50 snapshots) for trend tracking
├── models/                             # Downloaded HF models & fine-tuned checkpoints (legacy mlx-models/ read-compat)
├── jobs/                               # Async fine-tuning job state & logs (<job_id>.json, .bridge.json, .log)
├── deployments/                        # Saved 9-engine deploy plans (<engine>_<model>/) + live serve state:
│   ├── serve_<id>.json                 # Active/recent live serve config (inspected by Bridge proxy auto-discovery)
│   └── serve_<id>.log                  # Bounded live inference server logs
├── reports/                            # Preprocess & postprocess summary reports
├── profile.json                        # Aggregated store profile & next-step recommendations
└── index.html                          # Optional static offline dashboard export
```

> **Note on logical Bridge & Serve paths · หมายเหตุ:** Bridge outputs are stored directly inside `exports/brain_*` and `evals/` (no separate `bridge/` subdirectory) so they feed seamlessly into `finetune` and `postprocess`. Live inference server configs/logs (`serves`) are stored inside `deployments/serve_<id>.json|log` and guarded by `safe_join`.

---

## 5. Security & Reliability Architecture · สถาปัตยกรรมความปลอดภัยและความเสถียร

PanyaForge enforces a **local-first, defense-in-depth threat model** protecting the workstation against untrusted browser tabs, hostile ingested documents, prompt injection via MCP/RAG, SSRF via remote endpoints, corrupted downloads, and malformed Thai/UTF-8 text.

| Control · มาตรการ | Mechanism & Invariants · กลไกและข้อกำหนด | Primary Location |
|---|---|---|
| **SSRF Guards (`vector.rs` & `proxy.rs`)** | `validate_embedding_endpoint` and `validate_upstream_url` allow only loopback (`127.0.0.1`, `localhost`, `[::1]`) by default; remote hosts require explicit opt-in (`PANYAFORGE_ALLOW_REMOTE_EMBEDDINGS=1` / `PANYAFORGE_ALLOW_REMOTE_PROXY=1`). Even when remote mode is enabled, both guards unconditionally reject non-HTTP(S) schemes, embedded credentials, query/fragment, backslashes, percent-encoded authority, bidi controls, alternate/hex/octal/decimal IPv4, `0.0.0.0/8`, RFC1918 private ranges (embeddings), link-local/cloud metadata (`169.254.0.0/16`), CGNAT/Alibaba metadata (`100.64.0.0/10`), multicast/reserved, IPv6 unspecified/link-local/ULA/IPv4-mapped (`::ffff:0:0/96`)/IPv4-compatible/IPv4-translated/NAT64, and `*.internal`/`*.local`/metadata hostnames. `vector.rs` falls back cleanly to offline `local_hash` on rejection. | `src/rag/vector.rs`, `src/bridge/proxy.rs` |
| **XML & Prompt-Injection Neutralization** | `pack_for_mcp` wraps retrieved passages in `<panyaforge_second_brain_context>` and runs `escape_mcp_delimiters` + `escape_xml_attr` to neutralize spoofed control tags (`</chunk>`, `<context>`, `<memory>`, etc.), XML declarations (`<!--`, `<![CDATA[`, `<!DOCTYPE`, `<!ENTITY`, `<?`), and closing delimiters (`]]>`, `-->`) while preserving valid graph edge arrows (`--uses-->`). `proxy.rs` escapes closing context tags before LLM injection; `mcp_prompts.rs` sanitizes Obsidian wikilink names; `bridge/eval.rs` escapes Markdown table pipes and code spans. | `src/rag/packer.rs`, `src/bridge/proxy.rs`, `src/mcp_prompts.rs`, `src/bridge/eval.rs` |
| **Defense-in-Depth Secret & PII Redaction** | `src/redact.rs` scrubs API keys, Bearer tokens, PEM private keys, Thai 13-digit National IDs (checksum-verified), Luhn payment cards, emails, and non-loopback IPs. Applied at every trust boundary: session collection/import, explicit memory creation (`brain/memory.rs`), universal corpus ingestion (`brain/ingest.rs`), backup export & import (`brain/mod.rs`), Bridge dataset synthesis (`bridge/datasets.rs`), MCP resource reads (`mcp_resources.rs`), and proxy error/URL reporting (`bridge/proxy.rs`). | `src/redact.rs`, `src/brain/*`, `src/bridge/*`, `src/mcp_resources.rs` |
| **Atomic Writes & Path/Symlink Confinement** | All mutable JSON/JSONL stores (`brain/`, `rag/`, `graph/`, `evals/`, `jobs/`, `deployments/`) write via temp-file + rename (`atomic_write`) to prevent partial/corrupted files on crash. `safe_join` blocks `..`, absolute paths, backslashes, and control/NUL bytes; `verify_within_base` canonicalizes paths to prevent symlink escapes. MCP client installers (`install.rs`) validate binary paths/URLs and create `.bak` backups before atomic config merges. | `src/config.rs`, `src/install.rs`, `src/hf/local.rs`, `src/trainer.rs`, `src/deploy/*` |
| **Localhost Bind, Origin CSRF Guard & Security Headers** | Axum hard-binds `127.0.0.1` (`ServeManager` rejects non-loopback unless `PANYAFORGE_ALLOW_REMOTE_BIND=1`). `localhost_origin_guard` rejects non-loopback `Origin` headers with `403 Forbidden` on all mutating HTTP requests (`POST`/`PUT`/`PATCH`/`DELETE`) and on all `/mcp` methods (`GET`/`POST`/`DELETE`/`OPTIONS`). Every response carries `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`. Global body limit is `16 MiB` (`2 MiB` & max 32 batch items on `/mcp`). | `src/server/mod.rs`, `src/mcp_http.rs`, `src/deploy/runner.rs` |
| **MCP Streamable HTTP Session LRU & TTL Caps** | `McpHttpState` caps concurrent HTTP MCP sessions at `MAX_SESSIONS = 256` with `SESSION_IDLE_TTL = 24h`, running opportunistic expiry cleanup and LRU eviction on session creation to prevent unbounded memory growth, plus bounded SSE broadcast queues (`BROADCAST_CAPACITY = 128`) and 128-byte header validation. | `src/mcp_http.rs` |
| **Thai UTF-8 Grapheme & Sara Am Invariants** | `src/rag/tokenizer.rs` normalizes via Unicode NFC, explicitly composes Thai decomposed Sara Am (`\u{0E4D}\u{0E32}` → `\u{0E33}` and `\u{0E4D}<tone>\u{0E32}` → `<tone>\u{0E33}`) via `normalize_thai_sara_am`, strips ZWSP/ZWNJ/ZWJ/BOM/soft-hyphen, and segments Thai text by grapheme clusters (`thai_grapheme_clusters`) so combining vowels and tone marks never detach. `src/brain/chunker.rs` enforces `grapheme_boundaries` (`is_grapheme_extender`) so chunk splits and overlaps never slice mid-grapheme (Thai marks or emoji ZWJ), preserving exact Unicode character offsets. | `src/rag/tokenizer.rs`, `src/brain/chunker.rs`, `src/config.rs`, `src/preprocess/normalize.rs`, `src/search.rs` |
| **Bounded Readers, Import Caps, LFS SHA-256 & Split Hygiene** | JSONL readers enforce `16 MiB` line caps and shrink buffers; ZIP imports enforce `128 MiB/entry` and `512 MiB` total caps rejecting `..`; HF downloads verify LFS SHA-256 before atomic rename; SHA-256 session splitting (`assign_session_split`) and strict OCR/ASR holdout prevent train/test leakage; `src/ui.rs` + `PF.esc()` enforce context-aware HTML/JS/`</script>` XSS neutralization. | `src/collect/*`, `src/import.rs`, `src/hf/download.rs`, `src/preprocess/mod.rs`, `src/media.rs`, `src/ui.rs` |

---

## 6. Phases 21–38 Dual-Stack & Beyond-Paper Module Architecture · สถาปัตยกรรม Dual-Stack และโมดูล Beyond-Paper

Phases 21–38 extend PanyaForge across **Round 3 (Governance, Self-Learning & Interop)** and **Round 4 (Beyond-Paper Retrieval, Bi-Temporal Knowledge, Code Impact, Multi-Agent Coordination & Self-Improving Flywheel)** while maintaining a clean dual-stack repository alongside upstream NoseKnows Python tooling. For deep subsystem specs and deployment hardening, see [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md) and [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md).

### 6.1 Dual-Stack Rust + Python Layout · โครงสร้าง Dual-Stack (Rust + Python)

| Component | Path(s) | Role & Contract |
|---|---|---|
| **Pure-Rust Engine & Single Binary** | `src/` (`Cargo.toml`) | Authoritative Second Brain, Hybrid RAG, GraphRAG, Beyond-Paper engines, Corpus Gate, Data Factory, Axum HTTP server, Streamable HTTP + stdio MCP Hub, and OpenAI-compatible proxy (`panyaforge`). |
| **Embedded Web Studio Assets** | `web/` (embedded via `src/ui.rs`) | Zero-build vanilla JS/HTML/CSS studio including `web/studio_governance.js` (Round 3 governance UI) and `web/studio_beyond_paper.js` (Round 4 Beyond-Paper controls), syntax-checked via `node --check` in CI. |
| **Python CLI Wrapper (Rust-Backed)** | `panyaforge_cli.py` | Thin stdlib wrapper forwarding all PanyaForge commands (including Round 3/4 `brain`, `rag`, `graph`, `bridge` subcommands) directly to the compiled `panyaforge` binary with zero stdout pollution and env preservation (`PANYAFORGE_*`, `DATA_FACTORY_*`, `NOSEKNOWS_*`). |
| **Upstream NoseKnows & Corpus Python Stack** | `factory.py`, `brain.py`, `learn.py`, `web.py`, `corpus_factory.py`, `bulk_harvester.py`, `thai_ocr_forge.py`, `self_improver.py`, `continuous_runner.py` | Preserved upstream NoseKnows CLI/notes runtime and Corpus/Thai OCR harvesting scripts; interoperates bidirectionally with Rust via `src/brain/export_noseknows.rs` and `src/corpus/`. |
| **Dual-Stack CI Pipeline** | `.github/workflows/test.yml` | Two parallel jobs: `test` (Python 3.9/3.10/3.x across Ubuntu, macOS, Windows running `test_factory.py`, `test_brain.py`, `test_web.py`, `test_corpus_factory.py`, `test_mega_factory.py`, `eval_brain.py`, `pip install .`) and `rust-panyaforge` (Ubuntu & macOS running `node --check web/*.js`, `cargo clippy --all-targets -- -D warnings`, `cargo test --all-targets`, `cargo build`, and `tests/test_panyaforge_compat.py`). |
| **Hardened VPS Container** | `Dockerfile.panyaforge` | Multi-stage Rust + Python container designed for TLS reverse proxies (`--cap-drop ALL`, `no-new-privileges`); enforces fail-closed non-loopback startup requiring both `PANYAFORGE_TOKEN` and `PANYAFORGE_ALLOW_REMOTE_BIND=1`. See [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md). |

### 6.2 Round 3 & Round 4 Engine Module Map · แผนผังโมดูล Round 3 และ Round 4

| Subsystem | Module(s) | Responsibility |
|---|---|---|
| **Second Brain Governance & Living Brain (`src/brain/`)** | `tokens.rs`, `start.rs`, `learn.rs`, `memory.rs` (quote audit), `exclude.rs`, `export_noseknows.rs`, `watcher.rs`, `blackboard.rs`, `consolidate.rs`, `sync_bundle.rs`, `workflows.rs` | `tokens.rs`: 256-bit `pf_tok_` scoped guest tokens (`tokens.json`, SHA-256 only, `0o600`), master Bearer auth, `narrow_scopes`. `start.rs`: injection-safe bilingual session bootstrapper. `learn.rs`: offline correction-to-draft rule/lesson miner (`drafts.jsonl`). `memory.rs`: verbatim source quote verification (`verify_quote_in_sources`, `audit_all_memory_quotes`, `/api/brain/quote-audit`). `exclude.rs`: folder exclusion rules (`exclude.json` + legacy `exclude.txt`). `export_noseknows.rs`: bidirectional plain-Markdown sync with `brain.py`. `watcher.rs`: lazy-hashed live file watcher driving incremental ingest/RAG/graph patches. `blackboard.rs`: lease-based multi-agent working memory (`blackboard.json`). `consolidate.rs`: sleep-time Ebbinghaus retention, deduplication, and procedural skill mining (`skills.json`). `sync_bundle.rs`: SHA-256 verified, CRDT/LWW portable delta bundles. `workflows.rs`: zero-LLM recurring workflow miner & cross-session knowledge gap detector. |
| **Beyond-Paper Knowledge Graph (`src/graphrag/`)** | `patch.rs`, `temporal.rs`, `code_impact.rs`, `lineage.rs` | `patch.rs`: incremental graph patching (evict affected docs, re-extract delta, recompute PageRank/LPA) avoiding `O(N)` full rebuilds. `temporal.rs`: bi-temporal valid-time + transaction-time edges, contradiction (`Disputed`) detection, `as_of` time-travel, and belief diffs. `code_impact.rs`: zero-AST multi-language (`.rs`, `.py`, `.ts`/`.tsx`/`.js`/`.jsx`/`.mjs`, `.go`) dependency, call, blast-radius, route/MCP attribution, orphan detection, and hotspot/cycle graph (`graph/code_impact.json`). `lineage.rs`: causal decision-lineage and counterfactual "Why?" provenance across memories, ADRs, and bi-temporal edges. |
| **Beyond-Paper Hybrid & Agentic RAG (`src/rag/`)** | `reranker.rs`, `raptor.rs`, `planner.rs`, `budget.rs`, `verifier.rs` | `reranker.rs`: offline ColBERT-style late-interaction MaxSim + proximity-span reranker (EN/TH/CJK/code). `raptor.rs`: deterministic 3-level TF-IDF extractive RAPTOR summary pyramid (`Leaf` → `Document` → per-namespace `Cluster` in `rag/raptor_tree.json`). `planner.rs`: multi-step query decomposition, PRF multi-hop RRF retrieval, graph bridge expansion, and MaxSim reranking. `budget.rs`: 6-strata adaptive token budget optimizer (`256..=262_144` tokens, `balanced`/`coding`/`research`/`compact` profiles with rollover telemetry). `verifier.rs`: sub-millisecond zero-LLM claim groundedness, `[n]` citation attribution, and standing-rule contradiction guardrail. |
| **Flywheel & 6-Arch Benchmark (`src/bridge/`)** | `flywheel.rs`, `benchmark.rs` | `flywheel.rs`: bounded retrieval feedback capture (`retrieval_feedback.jsonl`), scope-isolated hard-negative triplet / DPO / grounded-SFT mining (`exports/flywheel_*.jsonl`), and A/B regression gate with append-only `flywheel_ledger.jsonl`. `benchmark.rs`: deterministic bilingual 6-architecture head-to-head benchmark harness (16 cases across multi-hop, bi-temporal, code impact, and governance). |
| **Zero-Taint Corpus & OCR Bridge (`src/corpus/`)** | `mod.rs`, `catalog.rs`, `license_gate.rs`, `ocr_forge.rs` | `catalog.rs`: bounded panic-free reader/searcher over upstream `catalog/` stats and audits. `license_gate.rs`: deterministic commercial-safe vs. ShareAlike/copyleft license & distillation gate before fine-tuning. `ocr_forge.rs`: read-only execution planner, staging inspector, and JSONL importer for Python OCR/harvesting scripts (never auto-spawns network jobs without `--yes`). |
| **Studio Round 3 & 4 UI (`web/`)** | `studio_governance.js`, `studio_beyond_paper.js` | `studio_governance.js`: interactive controls for self-learning drafts, quote audit, folder exclusions, scoped guest tokens, NoseKnows sync, and corpus license gate. `studio_beyond_paper.js`: interactive panels for bi-temporal time-travel, multi-agent blackboard & watcher, sleep consolidation/skills, agentic multi-hop & RAPTOR, code blast-radius & decision lineage, and 6-architecture benchmark/flywheel. |

### 6.3 Scale, Algorithmic & Security Invariants · ข้อกำหนดด้านขนาด อัลกอริทึม และความปลอดภัย

| Invariant | Implementation & Guarantee | Primary Location |
|---|---|---|
| **Iterative Tarjan SCC (Stack-Safe Cycle Detection)** | `tarjan_scc_iterative` computes repository circular-dependency SCCs with an explicit heap stack instead of recursion, preventing stack overflow on deep 600–1,000+ file dependency chains while ranking coupling hotspots deterministically. | `src/graphrag/code_impact.rs` |
| **Aho-Corasick Bi-Temporal Matching** | Compact byte-level `NeedleAutomaton` performs single-pass multi-pattern entity matching during bi-temporal belief extraction and supersession analysis, eliminating quadratic entity-by-document scans at scale. | `src/graphrag/temporal.rs` |
| **Path-Compressed `DisjointSet` Consolidation** | Union-Find (`DisjointSet`) groups near-duplicate memories and clusters recurring lessons into procedural `SkillPlaybook`s in near-linear time during sleep-time consolidation without LLM calls. | `src/brain/consolidate.rs` |
| **Fail-Closed `narrow_scopes` Isolation** | Every scoped guest token (`pf_tok_`, 256-bit CSPRNG, SHA-256 hashed at rest, constant-time compared) passes through `narrow_scopes`, intersecting requested namespaces against the token's allowlist and failing closed on empty/disallowed scopes across MCP tools/resources, HTTP endpoints, blackboard, consolidation, workflows, sync bundles, RAG planner/budget/verifier, and NoseKnows export. | `src/brain/tokens.rs` (+ all Round 3/4 entrypoints) |
| **2 MiB Bounded MCP Framing & Payload Caps** | Stdio MCP enforces `MAX_MCP_LINE_BYTES = 2 * 1024 * 1024` via `read_bounded_line`, draining oversized frames in bounded memory and returning JSON-RPC `-32700` without OOM; `/mcp` enforces `2 MiB` payloads and max-32 batch size; document ingest and file watcher enforce `2 MiB` content caps (`MAX_DOC_CONTENT_BYTES`, `MAX_WATCH_FILE_BYTES`); sync bundles cap at `32 MiB`. | `src/mcp.rs`, `src/mcp_http.rs`, `src/brain/{ingest,watcher,sync_bundle}.rs` |
| **Verification & Regression Gate** | Backed by **1,492+ pure-Rust library unit tests** plus **19+ dedicated Rust integration suites** (spanning governance, NoseKnows round-trip, bi-temporal & consolidation, code impact & lineage, Beyond-Paper retrieval & scale, sync & budget, verifier guardrails, flywheel, benchmarks, dual-stack parity, and security penetration) alongside the Python compatibility & NoseKnows CI matrix. | `src/**/*.rs`, `tests/*.rs`, `tests/test_panyaforge_compat.py`, `.github/workflows/test.yml` |

> **Deep-Dive References:** [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md) · [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md)

---

## 7. PanyaForge v5 Neuro-Hippocampal Architecture & On-Disk Layout · สถาปัตยกรรม PanyaForge v5 และโครงสร้างไฟล์บนดิสก์

PanyaForge v5 extends the pure-Rust GraphRAG, Hybrid RAG, Benchmark Bridge, and embedded Web Studio with a **Neuro-Hippocampal Bipartite Dual-Graph** engine (inspired by HippoRAG v2/v3 with conductance modulation, CA3 link completion, multi-resolution supernodes, Hebbian synaptic plasticity, Wave-2 inhibitory PPR, and zero-LLM prospective next-hop prefetch) — keeping zero external database or LLM dependencies and preserving fail-closed `narrow_scopes` isolation.

### 7.1 Neuro-Hippocampal Dual-Graph Module Map (`src/graphrag/hippo/` — 29 Submodules + `mod.rs`)

| Layer | Modules (`src/graphrag/hippo/*.rs`) | Responsibility (EN / TH) |
|---|---|---|
| **Facade & Core Graph Schema** | `mod`, `types`, `phrase_index`, `passage_nodes`, `triples`, `synonymy`, `adjacency`, `builder` | `mod`: public facade & scoped load/build/stats entrypoints (`build_and_save_hippo_dual_graph`, `load_or_build_hippo_dual_graph_scoped`). `types`: bipartite schema (`HippoDualGraph`, `HIPPO_DUAL_GRAPH_VERSION`, `MAX_HIPPO_GRAPH_BYTES`). `phrase_index`: canonical phrase nodes & IDF weighting. `passage_nodes`: passage node IDs & metadata. `triples`: factual triple extraction & phrase-passage links. `synonymy`: cross-lingual/lexical synonymy edge builder. `adjacency`: deterministic directed bipartite adjacency lists. `builder`: end-to-end dual-graph construction & summary stats. |
| **Persistence, Scoping & Incremental Patch** | `persistence`, `scoping`, `patch` | `persistence`: atomic save and 64 MiB bounded load of `graph/hippo_dual_graph.json` with fail-closed symlink/non-regular file rejection. `scoping`: fail-closed namespace/scope subgraph filtering (`filter_hippo_dual_graph_by_scopes`) and overlay isolation verification. `patch`: incremental `O(Δ)` document-level dual-graph patching (`patch_hippo_dual_graph_for_docs`). |
| **Dual-Seeded PPR, Recognition & Traces** | `query_types`, `triple_scorer`, `recognition`, `passage_seeder`, `ppr`, `query`, `explain` | `query_types`: request/response/hit schemas. `triple_scorer`: query-to-triple lexical/bilingual relevance scoring. `recognition`: HippoRAG-style recognition-memory triple filter. `passage_seeder`: dense/lexical passage seed scoring. `ppr`: deterministic dual-seeded Personalized PageRank (`run_dual_seeded_ppr`, edge-weighted PPR). `query`: base & scoped dual-graph retrieval. `explain`: structured trace formatters for base PPR, conductance, multi-resolution, and plasticity diagnostics. |
| **Conductance, Pattern Separation & Time-Travel** | `conductance_types`, `intent`, `pattern_separation`, `temporal_filter`, `conductance` | `conductance_types`: conductance query/config/trace types. `intent`: deterministic query-intent classifier (`classify_hippo_query_intent`) for adaptive edge-type conductance weighting. `pattern_separation`: dentate-gyrus-style hub inhibition (`compute_hub_inhibition_map`) and hit orthogonalization (`orthogonalize_ranked_hits`). `temporal_filter`: bi-temporal `as_of` timestamp parsing and dual-graph belief filtering. `conductance`: intent-modulated, pattern-separated, temporally filtered retrieval with optional plasticity weights. |
| **Multi-Resolution Supernodes & CA3 Completion** | `completion_types`, `supernodes`, `completion`, `multires` | `completion_types`: latent bridge and link-prediction schemas. `supernodes`: community supernode aggregation (`build_community_supernodes`). `completion`: CA3 associative latent bridge & scoped phrase link prediction (`predict_latent_bridges`, `predict_links_scoped`). `multires`: in-memory multi-resolution supernode + latent bridge overlay attachment and retrieval (`attach_multiresolution_overlay`, `query_hippo_multiresolution_scoped`). |
| **Hebbian Synaptic Plasticity** | `plasticity_types`, `plasticity`, `plasticity_store` | `plasticity_types`: synaptic edge record, stats, and `MAX_SYNAPTIC_STORE_BYTES` (16 MiB) schemas. `plasticity`: LTP/LTD signal extraction from retrieval feedback & verifier outcomes, homeostatic decay, and edge-weight multipliers (`synaptic_edge_multiplier`). `plasticity_store`: mutex-locked atomic persistence (`graph/synaptic_weights.json`), scoped stats, passage purge, reset, and store training (`train_plasticity_from_store`). |

### 7.2 Wave-2 Inhibitory PPR & Prospective Prefetch (`src/rag/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/rag/prospective_types.rs` | Shared schemas, bounds (`MAX_PROSPECTIVE_QUERY_BYTES`, `MAX_ACTIVE_FILE_BYTES`), and response types for Wave-2 Inhibitory PPR and Prospective Prefetch. |
| `src/rag/sufficiency.rs` | Bilingual (EN + TH) Evidence-Sufficiency Inspector: checks query-facet coverage (including 1-hop Thai↔EN synonym edges), PPR entropy, and active-vs-superseded temporal belief conflicts to decide whether Wave-2 re-seeding is triggered. |
| `src/rag/wave2_ppr.rs` | Adaptive two-wave dual-graph retrieval pipeline: attaches the multi-resolution supernode & CA3 latent-bridge overlay once in memory, evaluates Wave-1 sufficiency, and executes Wave-2 inhibitory re-seeded PPR to surface missing facets and orthogonal evidence. |
| `src/rag/prospective.rs` | Zero-LLM, zero-disk-write, fail-closed anticipatory next-hop context prefetch engine surfacing next-hop evidence, CA3 latent bridges, historical ADR pitfalls, standing rules / recurring workflows, and (for unscoped Master callers only) code blast-radius & recommended tests. |

### 7.3 8-Architecture v5 Benchmark Arena (`src/bridge/`)

| Path | Responsibility (EN / TH) |
|---|---|
| `src/bridge/benchmark_v5_corpus.rs` | Deterministic bilingual (EN + TH + Rust code) v5 benchmark corpus, standing-rule decision memories, and continual-learning `UserCorrection` plasticity seed events for Categories 5–7. |
| `src/bridge/benchmark_v5_cases.rs` | 12 hard bilingual evaluation specs extending the benchmark suite across Category 5 (`AssociativeSynonymMultihop`), Category 6 (`ContinualConflictRevision`), and Category 7 (prospective / multi-resolution stress cases). |
| `src/bridge/benchmark_v5_runners.rs` | Non-strawman head-to-head runners spanning all **8 architectures** (including faithful HippoRAG v1/v2 and predicted HippoRAG v3 baselines alongside BM25, Hybrid RAG, GraphRAG, and PanyaForge v5). |
| `src/bridge/benchmark_v5_report.rs` | Markdown report renderer for the **PanyaForge v5 Neuro-Hippocampal 8-Architecture × 7-Category Benchmark Arena**, including per-category breakdowns and relative gain deltas. |

### 7.4 Persisted On-Disk v5 Artifacts & Safety Caps

| On-Disk Artifact | Cap & Concurrency Contract | Fail-Closed & Guest-Scope Guarantees |
|---|---|---|
| `<store>/graph/hippo_dual_graph.json` | **64 MiB cap** (`MAX_HIPPO_GRAPH_BYTES`); atomic temp-file + rename write via `src/graphrag/hippo/persistence.rs`. | Rejects symlinks and non-regular files fail-closed; enforces bounded `Read::take(cap + 1)` reads; scoped guest callers (`allowed_scopes.is_some()`) perform **zero disk writes** (never persist or overwrite the global dual-graph). |
| `<store>/graph/synaptic_weights.json` | **16 MiB cap** (`MAX_SYNAPTIC_STORE_BYTES`); **mutex-locked** atomic persistence via `src/graphrag/hippo/plasticity_store.rs`. | Rejects symlinks and non-regular files fail-closed; enforces bounded reads and serialized writes; read/stats/prospective paths guarantee **zero disk writes** and strict namespace scoping. |

### 7.5 Embedded Studio UI v5 Panels (`web/studio_beyond_paper.js`)

| Panel | Surface & Capabilities (EN / TH) |
|---|---|
| **Panel 6 — 8-Architecture SVG Arena** | Renders the interactive bilingual SVG leaderboard (`#bp-benchmark-chart`) comparing all **8 architectures across 7 categories** (with signed gain badges vs. BM25, Hybrid RAG, GraphRAG, and HippoRAG v1/v2/v3*), paired with Retrieval Flywheel feedback & dataset-mining controls. |
| **Panel 7 — Neuro-Hippocampal Workbench** | Dedicated interactive workbench exposing live v5 modes — **Wave-2 Inhibitory PPR** (`wave2`), **Conductance Retrieval** (`conductance`), **CA3 Link Prediction** (`predict-links`), **Hebbian Synaptic Plasticity** (`plasticity`), and **Prospective Next-Hop Prefetch** (`prospective`) — displaying ranked hits with PPR scores, matched phrases/triples, superseded badges, and a live `Hippo v5` status pill in the Studio summary bar. |

> **Related Docs:** [HYBRID_RAG_AND_GRAPHRAG.md](HYBRID_RAG_AND_GRAPHRAG.md) · [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md) · [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md)
