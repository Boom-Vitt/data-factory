<p align="center"><img src="assets/panyaforge-banner.svg" alt="PanyaForge: Rust AI Data, Fine-Tuning & Multi-Platform Foundry" width="100%"></p>

<h1 align="center">PanyaForge · ปัญญาฟอร์จ (โรงงานปัญญา)</h1>

<p align="center">
  <strong>Local AI Second Brain, Beyond-Paper Hybrid RAG &amp; GraphRAG, Universal MCP Hub (Local + VPS), Fine-Tuning &amp; Multi-Platform Serving Foundry</strong><br>
  <em>สมองที่สอง AI ในเครื่อง Beyond-Paper Studio v4 (Phases 1–40) Hybrid RAG &amp; Knowledge Graph ศูนย์กลาง MCP ครบ 12 ไคลเอนต์ในเครื่อง + 10 ไคลเอนต์ VPS โรงงานข้อมูล ปั้นโมเดล และรัน AI ครบวงจร — เร็ว ปลอดภัย ข้อมูลไม่ออกจากเครื่อง</em>
</p>

<p align="center">
  <code>v0.2.0 · Beyond-Paper Studio v4 (Phases 1–40)</code> · <code>Pure Rust Core + Thin Python Bridges</code> · <code>60 MCP Tools · 27 Static Resources (+5 Templates) · 19 Prompts</code> · <code>12 Local + 10 Remote VPS Clients</code> · <code>15 Fine-Tuning Paradigms</code> · <code>9 Serving Engines</code> · <code>MIT License</code>
</p>

---

**PanyaForge** (*ปัญญาฟอร์จ · โรงงานปัญญา*) unites two complete local-first AI pillars inside one compiled Rust binary, now upgraded to **Beyond-Paper Studio v4 (Phases 1–40)**:

1. **Universal Local AI Second Brain, Beyond-Paper Hybrid RAG & GraphRAG + Universal MCP Hub** — Capture every conversation, document, memory, and code fact across all your AI tools into a private local vault with pure-Rust **BM25F + Vector + RRF + MMR + Agentic Multi-Hop + ColBERT-style MaxSim + RAPTOR Pyramid**, **Deterministic Citation & Standing-Rule Verifier**, **Token-Budget Context Packer**, **Knowledge Graph & GraphRAG (Local / Global / DRIFT) + Code Impact & Causal Decision Lineage**, **stdio + Streamable HTTP `/mcp` with Remote VPS Guest Tokens**, **12 local + 10 remote VPS AI client integrations** (**60 tools / 27 static resources + 5 templates / 19 prompts**), and an **OpenAI-compatible `/v1/chat/completions` & `/v1/embeddings` proxy**.
2. **End-to-End Local AI Data, Fine-Tuning & Multi-Platform Serving Foundry** — Synthesize your Second Brain into a **6-track fine-tuning curriculum**, score retrieval with **pure-Rust RAGAS Eval**, clean & split corpora, train across **15 paradigms × 4 methods × 9 backends**, download HuggingFace models natively with SHA-256 resume, and deploy across **9 serving engines** for **NVIDIA RTX 30xx/40xx/50xx (Blackwell)**, **Apple Silicon**, **AMD ROCm**, and **CPU/NPU** — all controllable from an embedded **8-tab 3D Studio UI** with an interactive **Knowledge Graph Canvas** and **EN/TH i18n**.

Evolved from `data-factory`, PanyaForge keeps **100% backward compatibility** with `~/.data-factory`, `DATA_FACTORY_HOME`, legacy `factory_*` MCP aliases, and the zero-dependency `factory.py` script. Nothing leaves your disk: no cloud account, no telemetry, no agent hooks.

---

## Architecture Snapshot · ภาพรวมสถาปัตยกรรม (Rust-First)

```text
  12 Local + 10 Remote VPS AI Clients (Claude Desktop/Code, Codex, Cursor, Windsurf, Antigravity, Cline, Roo Code, Zed, VS Code, Gemini CLI, OpenCode)
           ▲                                           ▲                                          │
           │ Stdio (`panyaforge mcp`)                  │ OpenAI-Compatible RAG Proxy              │ Transcripts, Docs,
           │ Streamable HTTP (`/mcp` + VPS Bearer)     │ `/v1/chat/completions`, `/v1/embeddings` │ OCR, ASR, Imports
  ┌────────┴───────────────────────────────────────────┴──────────────────────────────────────────▼────────┐
  │                         PanyaForge Core Binary (Rust · Beyond-Paper Studio v4)                         │
  │                                                                                                        │
  │  PILLAR 1: SECOND BRAIN, BEYOND-PAPER HYBRID RAG, GRAPHRAG & UNIVERSAL MCP HUB                         │
  │  • Memory Vault (8 kinds, namespaces, pins, TTL, Ebbinghaus consolidation, CRDT sync bundles,          │
  │    blackboard, recurring workflow & knowledge-gap mining, Markdown export, JSON backup)                │
  │  • Beyond-Paper RAG (Thai/EN BM25F + Vector + RRF + MMR + Agentic Multi-Hop + MaxSim Rerank +          │
  │    RAPTOR Summary Pyramid + Token-Budget Packer + Deterministic Claim/Citation & Rule Verifier)        │
  │  • Knowledge Graph & GraphRAG (12 entity types, PageRank Label Propagation, Local/Global/DRIFT,        │
  │    bi-temporal beliefs, causal decision lineage, AST code-impact hotspots & blast radius)              │
  │  • Universal MCP Server: 60 tools, 27 static resources + 5 URI templates (`panyaforge://`),            │
  │    19 prompts, scoped VPS guest tokens (ReadOnly / ReadWrite)                                          │
  │                                                                                                        │
  │  PILLAR 2: BRAIN-TO-DATA-FACTORY, FINE-TUNING, HF HUB & MULTI-PLATFORM SERVING FOUNDRY                 │
  │  • Brain-to-Fine-Tune Bridge (6-track suite) + Self-Improving Flywheel + 6-Architecture Benchmark      │
  │  • Parallel Collectors (rayon), Secret/PII Redaction, SimHash Dedup, Thai Unicode Norm, Eval Lab       │
  │  • 15 Fine-Tuning Paradigms × 4 Methods × 9 Backends + 9 Multi-Platform Serving Engines                │
  │  • Pure-Rust HuggingFace Hub Client (Resumable HTTP Range Downloads + SHA-256 Verification)            │
  │  • Axum HTTP/SSE Server (:7860) + Embedded 8-Tab 3D Factory Floor & Interactive Graph Canvas (EN/TH)   │
  └──────────────────────────┬─────────────────────────────────────────────┬───────────────────────────────┘
                             │ JSON / SSE                                  │ OpenAI-Compatible API
                             ▼                                             ▼
              bridges/train_bridge.py                           bridges/serve_bridge.py
        (Optional thin Python launcher for                (Optional thin Python launcher for
         MLX, TRL, Unsloth, Axolotl, verl…)                vLLM, SGLang, TensorRT-LLM, MLX…)
```

> **ทำไมต้องสถาปัตยกรรม Rust-First?** งานเก็บแชตและเอกสารหลายพันไฟล์ ลบความลับ/PII คัดซ้ำ SimHash ปรับสระ-วรรณยุกต์ภาษาไทย ค้นหา Hybrid RAG สร้าง Knowledge Graph ทำ RAGAS Eval รัน MCP ทั้ง stdio และ Streamable HTTP โหลดโมเดล HuggingFace พร้อมตรวจ SHA-256 และรันสตูดิโอ 3 มิติ + กราฟความรู้ ทำงานจบในไบนารีเดียวระดับมิลลิวินาที โดยใช้สคริปต์ Python บาง ๆ (`bridges/`) เฉพาะตอนสั่งเทรนและรันโมเดลบน GPU/Apple Silicon

---

## Beyond-Paper Studio v4 Highlights & Live 6-Architecture Benchmark · จุดเด่น Beyond-Paper v4 และผลทดสอบ 6 สถาปัตยกรรม

**Beyond-Paper Studio v4 (Phases 1–40)** upgrades the local Second Brain beyond single-paper RAG systems into a deterministic, pure-Rust cognitive stack — combining **Agentic Multi-Hop PRF + ColBERT-style MaxSim reranking**, **RAPTOR multi-resolution summary pyramids**, **bi-temporal knowledge graphs & causal decision lineage (`why` / `decisions`)**, **AST code-impact hotspots & blast-radius tracing**, **deterministic claim/citation & standing-rule verification**, **multi-stratum token-budget packing**, **signed CRDT sync bundles**, **recurring workflow & knowledge-gap mining**, **closed-loop self-improving fine-tune flywheels**, and **scoped Remote VPS Guest Token MCP** (`12 local + 10 remote VPS clients`).

> **สรุปความสามารถ Beyond-Paper v4 (Phases 1–40):** ยกระดับสมองที่สองในเครื่องให้ครบทั้งค้นหาหลายจังหวะ (Agentic Multi-Hop + MaxSim + RAPTOR) ตรวจคำตอบและแหล่งอ้างอิง `[n]` แบบ deterministic คุมงบโทเคนข้ามหลายชั้นข้อมูล วิเคราะห์จุดเสี่ยงโค้ด (Code Impact Hotspots) ซิงก์ข้ามเครื่องด้วย CRDT Sync Bundle ขุดหาเวิร์กโฟลว์ซ้ำและช่องว่างความรู้ และแชร์ MCP บน VPS อย่างปลอดภัยด้วย Guest Tokens แบบแยกสิทธิ์และแยก namespace

### Live 6-Architecture Benchmark Leaderboard · ผลทดสอบเปรียบเทียบจริง 6 สถาปัตยกรรม

Measured on PanyaForge's reproducible pure-Rust benchmark suite (`panyaforge bridge benchmark --action run --markdown`):

| Rank | Architecture | Composite Score | Measured Highlights |
| :---: | --- | :---: | --- |
| **1** | **PanyaForge Full-Stack** | **`0.932`** | **#1 Winner** — Faithfulness **`1.000`** · Temporal **`1.000`** · Thematic **`1.000`** |
| 2 | **GraphRAG Standard** | `0.877` | Entity & community graph grounding |
| 3 | **HippoRAG PPR** | `0.752` | Personalized PageRank associative multi-hop retrieval |
| 4 | **BM25 Plain** | `0.724` | Lexical term-matching baseline |
| 5 | **Naive Hybrid RRF** | `0.644` | Unweighted BM25 + dense vector reciprocal rank fusion |
| 6 | **Dense Vector** | `0.570` | Embedding-only retrieval baseline |

### Quick Beyond-Paper CLI Commands · คำสั่งลัด Beyond-Paper v4

```bash
# 1. Run the reproducible 6-architecture Beyond-Paper benchmark & print the Markdown leaderboard
./target/release/panyaforge bridge benchmark --action run --markdown

# 2. Deterministically verify claims, [n] citations, and standing-rule constraints in an answer
./target/release/panyaforge rag verify --answer "Auth uses RS256 [1]." --query "auth signing"

# 3. Pack multi-stratum context (rules, memories, RAPTOR, code impact, chunks) within a token budget
./target/release/panyaforge rag budget-pack --query "token rotation" --budget 8192 --profile coding

# 4. Inspect repository coupling hotspots & dependency blast radius
./target/release/panyaforge graph code-impact --action hotspots --top-k 10

# 5. Export, verify, or CRDT-merge a signed portable Second Brain sync bundle across machines
./target/release/panyaforge brain sync-bundle --action export --file ./brain-sync.json

# 6. Mine recurring developer workflows & error-to-fix playbooks (zero LLM calls)
./target/release/panyaforge brain workflows

# 7. Detect cross-session knowledge gaps (retrieval misses, undocumented hotspots, disputed beliefs)
./target/release/panyaforge brain gaps
```

See [Beyond-Paper Architecture](docs/BEYOND_PAPER_ARCHITECTURE.md) and [VPS & Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) for full architecture details, security boundaries, and remote deployment walkthroughs.

---

## Quick Start · เริ่มใช้งานใน 2 นาที

### 1. Build & Sync Your Second Brain

```bash
git clone https://github.com/Boom-Vitt/data-factory
cd data-factory
cargo build --release

# Collect local AI sessions, ingest memories & docs, build Hybrid RAG + Knowledge Graph in one step
./target/release/panyaforge collect
./target/release/panyaforge brain sync --path ~/notes --namespace work
```

### 2. Connect Your AI Clients (Universal MCP Hub)

```bash
# Auto-connect Claude Code, Codex, Gemini CLI, Claude Desktop + extended clients (Cursor, Windsurf, Zed, OpenCode)
./target/release/panyaforge install --all-clients

# Print ready-to-paste stdio & Streamable HTTP snippets for all 12 AI clients (including Antigravity, Cline, Roo Code, VS Code)
./target/release/panyaforge mcp-config
```

### 3. Launch the 8-Tab 3D Studio, Streamable HTTP MCP & OpenAI Proxy

```bash
./target/release/panyaforge serve
```

Starts the local loopback-guarded server at **`http://127.0.0.1:7860`**:
- **8-Tab Studio UI (EN/TH):** Factory Floor (3D), Second Brain & GraphRAG (Interactive Canvas), HuggingFace Hub, Pre-Processing, Fine-Tuning, Post-Process & Eval, Deploy & Serve, Explorer
- **Streamable HTTP MCP:** `http://127.0.0.1:7860/mcp` (discovery & live metrics at `/mcp/info`)
- **OpenAI-Compatible RAG/GraphRAG Proxy:** `http://127.0.0.1:7860/v1/chat/completions`, `/v1/embeddings`, `/v1/models`

> Use `--port 8080` or `--no-open` for headless operation, `./target/release/panyaforge show` for a standalone static HTML report, or `./target/release/panyaforge doctor` to inspect hardware, backends, MCP clients, and store health.

### 4. Query Hybrid RAG, GraphRAG & Synthesize a 6-Track Fine-Tuning Suite

```bash
# Query Hybrid RAG (modes: bm25, vector, hybrid, graph_local, graph_global, graph_hybrid)
./target/release/panyaforge rag query "architecture decisions for auth" --mode hybrid --top-k 8

# Query Knowledge Graph via Local, Global, or Hybrid (DRIFT) GraphRAG
./target/release/panyaforge graph query "how do auth modules connect to token rotation?" --mode hybrid --hops 2

# Synthesize all 6 Second Brain fine-tuning tracks + manifest (rag_sft, graph_sft, embedding_triplets, rag_dpo, memory_sft, mcp tool_calling)
./target/release/panyaforge bridge suite --max-per-format 300
```

### 5. Backward Compatibility with `factory.py`

Existing `data-factory` stores at `~/.data-factory` (or `$DATA_FACTORY_HOME`) work out of the box with zero migration, and the zero-dependency Python stdlib CLI remains intact:

```bash
python3 factory.py collect && python3 factory.py install && python3 factory.py show
```

---

## Pillar 1: Universal Local AI Second Brain, Hybrid RAG & GraphRAG + MCP Hub

### 1. Second Brain Memory Vault (`panyaforge brain`)

A cross-AI long-term memory vault supporting **8 memory kinds** (`semantic`, `episodic`, `procedural`, `decision`, `preference`, `project_fact`, `bug_fix`, `bookmark`), namespaces, pinning, TTL expiry, automatic secret redaction, near-duplicate conflict detection, YAML-frontmatter Markdown export, and portable JSON backup/restore.

| CLI Command | What It Does |
| --- | --- |
| `panyaforge brain remember "<text>" --kind decision --namespace work --pin` | Save an explicit memory with kind, tags, importance, pin, or `--ttl-days` |
| `panyaforge brain recall "<query>" --namespace work --top-k 10` | Rank and recall relevant memories (supports `--kind`, `--pinned-only`) |
| `panyaforge brain update <id>` / `pin <id>` / `forget <id>` | Update fields, pin/unpin, or delete a memory by ID |
| `panyaforge brain sync [--path <dir>]` / `ingest` / `prune` | Sync sessions, memories, OCR/ASR & local files into corpus + RAG + Graph; prune stale files |
| `panyaforge brain timeline` / `status` / `tags` / `conflicts` | Inspect chronological timeline, vault overview, tag counts, and near-duplicate conflicts |
| `panyaforge brain export-md` / `backup --out <file>` / `restore --file <file>` | Export clean Markdown or create/merge-restore portable JSON backups |

### 2. Pure-Rust Hybrid RAG (`panyaforge rag`)

Zero-external-database retrieval engine built for Thai, English, and code:
- **BM25F + Vector Fusion:** Combines field-weighted BM25F with dense vectors (`local_hash` 256-dim offline feature hashing or any `openai_compat` embeddings endpoint).
- **RRF + MMR + Budget Packing:** Reciprocal Rank Fusion merges lexical and vector hits, Maximal Marginal Relevance removes redundancy, and token-budget packing emits citation-ready `[1]`, `[2]` context blocks.
- **CLI Commands:** `panyaforge rag index`, `panyaforge rag query "<q>" --mode <bm25|vector|hybrid|graph_local|graph_global|graph_hybrid>`, `panyaforge rag suggest <prefix>`, `panyaforge rag health`.

### 3. Pure-Rust Knowledge Graph & GraphRAG (`panyaforge graph`)

Extracts **12 entity types** (`concept`, `project`, `file`, `symbol`, `tool`, `model`, `person`, `decision`, `bug`, `tag`, `organization`, `url`), relationships, and claims directly from your Second Brain corpus:
- **Community Detection & Metrics:** Deterministic PageRank-weighted asynchronous Label Propagation with weighted Newman–Girvan modularity and cross-community bridge discovery.
- **3 GraphRAG Modes:** `local` (entity neighborhoods & claims), `global` (community summary reports), and `hybrid` (**DRIFT** — combining global themes with local multi-hop grounding).
- **CLI Commands:** `graph build`, `graph query`, `graph neighbors <entity> --hops 2`, `graph path <from> <to>`, `graph communities`, `graph bridges`, `graph temporal --after <rfc3339> --before <rfc3339>`, `graph search <q>`, `graph export --format <mermaid|graphml>`, `graph health`.

### 4. Universal MCP Hub — 60 Tools · 27 Static Resources + 5 Templates · 19 Prompts · 12 Local + 10 Remote VPS Clients

Connect once and give every AI coding assistant shared local or remote VPS memory, Beyond-Paper Hybrid RAG, GraphRAG, code impact, verification, and fine-tuning controls over **stdio** (`panyaforge mcp`) or **Streamable HTTP** (`http://127.0.0.1:7860/mcp` or remote HTTPS `/mcp` with scoped `Authorization: Bearer <token>` guest tokens, protocol `2025-03-26` & `2024-11-05` with `Mcp-Session-Id` and strict `Origin` guard).

| Capability | Count | Highlights |
| --- | :---: | --- |
| **MCP Tools** | **60** | **Foundry & Corpus tools** (`panyaforge_log`/`factory_log`, `panyaforge_search`/`factory_search`, `panyaforge_show`/`factory_show`, `panyaforge_status`, `panyaforge_preprocess`, `panyaforge_export`, `panyaforge_deploy_plan`, `panyaforge_hf_catalog`, `panyaforge_local_models`, corpus catalog/overview) + **Second Brain, Beyond-Paper RAG, GraphRAG, Code Impact, Verification, Sync & Flywheel tools** (Memory Vault CRUD/timeline/conflicts/consolidation/skills/blackboard/drafts/workflows/gaps/sync-bundle, Hybrid/Agentic/MaxSim/RAPTOR/Budget-Pack/Verify RAG, Local/Global/DRIFT/Bi-Temporal/Decision-Why/Code-Impact GraphRAG, 6-Track Bridge, RAGAS Eval, Flywheel, and Live 6-Architecture Benchmark) |
| **Static Resources** | **27** | `panyaforge://brain/overview`, `profile`, `recent`, `graph/summary`, `graph/mermaid`, `graph/health`, `graph/bridges`, `memories`, `memories/markdown`, `memory-stats`, `conflicts`, `readiness`, `start`, `drafts`, `blackboard`, `contradictions`, `skills`, `raptor/summary`, `decisions`, `flywheel/ledger`, `benchmark/latest`, `budget/profiles`, `code/hotspots`, `guardrails/rules`, `workflows`, `gaps`, plus `panyaforge://corpus/catalog` |
| **URI Templates** | **5** | `panyaforge://brain/memories/{namespace}`, `entity/{key}`, `document/{id}`, `community/{id}`, `similar/{chunk_id}` |
| **Slash Prompts** | **19** | `second-brain-briefing`, `graphrag-deep-dive`, `rag-grounded-answer`, `finetune-from-brain`, `project-handoff`, `daily-second-brain-digest`, `debug-with-brain`, `obsidian-knowledge-synthesis`, `session-start-briefing`, `review-learned-rules`, `resolve-belief-contradictions`, `sleep-consolidation-review`, `pre-edit-blast-radius`, `close-feedback-flywheel`, `benchmark-beyond-paper`, `sync-brain-bundle`, `pr-change-risk-and-tests`, `verify-claims-and-citations`, `close-knowledge-gaps` |
| **AI Clients** | **12 Local + 10 Remote VPS** | **Local (12):** Claude Desktop, Claude Code, OpenAI Codex CLI, Cursor, Windsurf, Google Antigravity, Cline, Roo Code, Zed, VS Code Copilot, Gemini CLI, OpenCode · **Remote VPS HTTP + Bearer (10):** Claude Code, Codex CLI, Cursor, Windsurf, Antigravity, Cline, Roo Code, VS Code Copilot, Gemini CLI, OpenCode |

### 5. OpenAI-Compatible RAG / GraphRAG & Embeddings Proxy (`/v1/*`)

Point any OpenAI-compatible app, IDE, or agent framework at `http://127.0.0.1:7860/v1`:
- **`GET /v1/models`** — Lists virtual Second Brain models (`panyaforge-brain`, `panyaforge-rag`, `panyaforge-graphrag`, `panyaforge-graph-local`, `panyaforge-graph-global`) plus detected local deployments.
- **`POST /v1/chat/completions`** — Automatically retrieves grounded context from your Second Brain, forwards to an SSRF-validated local upstream server (vLLM, MLX, Ollama, llama.cpp, etc.), or runs in context-only dry-run mode when offline.
- **`POST /v1/embeddings`** — Local offline feature-hashing embeddings (`panyaforge-local-hash-256`, configurable 32–2048 dim) with zero external API calls.

---

## Pillar 2: End-to-End Local AI Data, Fine-Tuning & Serving Foundry

### 1. Brain-to-Data-Factory Bridge & Pure-Rust RAGAS Eval (`panyaforge bridge`)

Close the loop from **Second Brain → Training Data → Evaluated Custom Model**:

| Command | Capability |
| --- | --- |
| `panyaforge bridge suite` | Exports the complete **6-track dataset suite** with a JSON manifest: `rag_sft` (grounded QA + abstention), `graph_sft` (multi-hop GraphRAG reasoning), `embedding_triplets` (retrieval fine-tuning), `rag_dpo` (grounded vs. ungrounded preference pairs), `memory_sft` (personal/project memory recall), and `mcp_sft` (agentic `tool_calling` trajectories) |
| `panyaforge bridge export-dataset --format <fmt>` | Export a single track (`rag_sft`, `graph_sft`, `embedding_triplets`, `rag_dpo`, `memory_sft`) or run `export-all` / `export-mcp-sft` |
| `panyaforge bridge eval --mode hybrid --top-k 5` | Pure-Rust **RAGAS-inspired evaluation** computing `Recall@k`, `Precision@k`, `MRR`, `NDCG@k`, `Faithfulness`, and `Answer Relevance` on auto-generated or custom `--cases-file` suites |
| `panyaforge bridge compare-modes` | Benchmarks all **6 retrieval modes** (`bm25`, `vector`, `hybrid`, `graph_local`, `graph_global`, `graph_hybrid`) side-by-side and ranks by composite score |

### 2. Ingestion, Pre-Processing, Post-Processing & Eval Lab

Import external archives (`panyaforge import <file>` for ChatGPT, Claude.ai, ShareGPT, ChatML, Alpaca, JSONL) and multimodal corpora (`panyaforge ocr <dir>`, `panyaforge asr <dir>`), then clean and validate locally:

| Stage | CLI Command | Key Capabilities |
| --- | --- | --- |
| **Pre-Processing** | `panyaforge preprocess` | Exact + SimHash near-deduplication (`--near-threshold`), secret & PII scrubbing, Thai Unicode normalization (สระ/วรรณยุกต์ไทย), language filter (`all`/`th`/`en`/`mixed`/`code`), quality scoring, token chunking, deterministic train/val/test splits (`--seed`) |
| **Post-Processing** | `panyaforge postprocess` | Paradigm schema validation & auto-repair, chat template linting (`chatml`, `gemma`, `llama3`, `mistral`, `typhoon`, `deepseek`), max output length enforcement, class balancing (`router`, `kto`) |
| **Eval Lab** | `panyaforge eval <samples.json>` | Side-by-side Base vs. Tuned scoring: Exact Match, Token F1, ROUGE-L, JSON validity rate, refusal rate, and per-sample diffs |
| **Model Card** | `panyaforge model-card` | Generates a HuggingFace-ready bilingual (EN + TH) `README.md` with dataset counts, paradigm/method metadata, and hardware notes |

### 3. All 15 Fine-Tuning Paradigms × 4 Methods × 9 Backends

Export ready-to-train JSONL datasets, configs, and launch scripts (`panyaforge export --paradigm <id|all>`), or launch and stream live local jobs (`panyaforge finetune`, supports `--dry-run`):

| Dimension | Supported Options |
| --- | --- |
| **15 Paradigms** | **SFT (4):** `sft_chatml`, `sft_sharegpt`, `sft_alpaca`, `sft_completions` · **Preference Alignment (4):** `dpo`, `orpo`, `simpo`, `kto` · **Reasoning RL (1):** `grpo` (RLVR) · **Pre-Training (1):** `cpt` · **Agents & Routing (2):** `tool_calling`, `router` · **Retrieval & Multimodal (3):** `embeddings`, `vision_ocr`, `speech_asr` |
| **4 Adaptation Methods** | `lora` · `qlora` (4-bit) · `dora` · `full` |
| **9 Training Backends** | `mlx` (Apple Silicon) · `trl` · `unsloth` · `llama_factory` · `axolotl` · `torchtune` · `verl` · `deepspeed` · `ms_swift` |

```bash
./target/release/panyaforge export --paradigm sft_chatml --backend unsloth --method qlora --base-model scb10x/typhoon2.1-gemma3-4b
./target/release/panyaforge finetune --paradigm dpo --backend mlx --method qlora --dry-run
```

### 4. Multi-Platform Serving — 9 Production & Local Engines

Generate hardware-aware quantization commands, serving scripts, and Docker plans (`panyaforge deploy`) or start a loopback-safe OpenAI-compatible server directly (`panyaforge serve-model`):

| Engine (`--engine`) | Target Hardware | Highlights & Quantization |
| --- | --- | --- |
| **vLLM** (`vllm`) | NVIDIA RTX 30xx/40xx/50xx (Blackwell), L40S/H100, AMD ROCm | PagedAttention, hot-loaded LoRA adapters, NVFP4 / FP8 / AWQ / GPTQ |
| **SGLang** (`sglang`) | NVIDIA RTX 30xx/40xx/50xx, Datacenter GPU, AMD ROCm | RadixAttention prefix caching, structured JSON decoding, FP8 / AWQ |
| **TensorRT-LLM** (`tensorrt_llm`) | NVIDIA RTX 30xx/40xx/50xx (Blackwell), H100 | Peak NVIDIA throughput with NVFP4 / FP8 / INT4-AWQ / SmoothQuant |
| **MLX** (`mlx`) | Apple Silicon (M1–M4 Unified Memory) | Native Metal 4-bit/8-bit serving & seamless MLX LoRA adapter loading |
| **llama.cpp** (`llama_cpp`) | CPU, Apple Metal, NVIDIA CUDA, AMD Vulkan/ROCm | Universal GGUF (`Q4_K_M`, `Q6_K`, `Q8_0`) with OpenAI-compatible server |
| **Ollama** (`ollama`) | macOS, Linux, Windows (GPU + CPU) | One-command `Modelfile` generation and local model registry serving |
| **ExLlamaV2** (`exllama_v2`) | NVIDIA RTX 8GB–24GB+ | Ultra-fast EXL2 (`exl2_4bpw`, etc.) quantization for consumer RTX VRAM |
| **ONNX Runtime GenAI** (`onnx_genai`) | DirectML, CUDA, CPU, Edge/NPU | Cross-platform INT4/FP16 ONNX serving (great for ASR & compact LLMs) |
| **OpenVINO** (`openvino`) | Intel CPU, iGPU, NPU | INT4 (`int4_ov`) & FP16 optimized deployment on Intel hardware |

```bash
./target/release/panyaforge deploy --list-engines
./target/release/panyaforge deploy --engine vllm --model Qwen/Qwen2.5-7B-Instruct-AWQ --gpu-profile rtx_4090_24g
./target/release/panyaforge serve-model --engine mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8000
```

### 5. Pure-Rust HuggingFace Hub Resumable Downloader (`panyaforge hf`)

No `huggingface-cli` or Python required. Browse curated Thai & global LLMs (Typhoon 2.1, Typhoon OCR/ASR, Qwen 2.5, Gemma 3, DeepSeek-R1-Distill, MLX 4-bit, GGUF) plus curated embedding/reranker models (`BAAI/bge-m3`, `intfloat/multilingual-e5-large`, `BAAI/bge-reranker-v2-m3`, `nomic-ai/nomic-embed-text-v1.5`), and download with HTTP range resume + SHA-256 verification via CLI or **1-click Studio UI buttons**:

```bash
./target/release/panyaforge hf catalog
./target/release/panyaforge hf search "typhoon" --limit 10
./target/release/panyaforge hf files bartowski/gemma-3-4b-it-GGUF
./target/release/panyaforge hf download bartowski/gemma-3-4b-it-GGUF --pattern "*Q4_K_M*.gguf"
./target/release/panyaforge hf local
./target/release/panyaforge hf delete <local-model-dir> --yes
```

> Set `HF_TOKEN` (or pass `--token`) for gated repositories such as `meta-llama/Llama-3.2-3B-Instruct`.

### 6. Embedded 8-Tab 3D Studio UI & REST/SSE API (`panyaforge serve`)

Running `panyaforge serve` launches a zero-dependency local web studio (`http://127.0.0.1:7860`) with **EN / TH i18n**, Dark/Light themes, and live SSE progress streams across **8 tabs**:
1. **Factory Floor** — Interactive 3D isometric floor visualizing every AI agent's data throughput and training readiness.
2. **Second Brain & GraphRAG** — Memory Vault, Hybrid RAG & GraphRAG search, **Interactive Knowledge Graph Canvas** (zoom/pan, node inspection, communities, bridges, Mermaid/GraphML export), Bridge 6-Track Exporter, RAGAS Eval Lab, and 12-Client MCP Setup.
3. **HuggingFace Hub** — Curated Thai/RTX/MLX/GGUF/Multimodal browser & live search with 1-click resumable downloads.
4. **Pre-Processing** — Dedup, Thai normalization, PII/secret scrubbing, quality filtering, and deterministic splits.
5. **Fine-Tuning** — 15 paradigms × 4 methods × 9 backends with live training logs & dry-run previews.
6. **Post-Process & Eval** — Schema repair, chat template linting, Base-vs-Tuned Eval Lab, and bilingual Model Card builder.
7. **Deploy & Serve** — 9-engine deployment planner, quantization recipes, and local server manager.
8. **Explorer** — Full-text Thai/English session & conversation inspector.

---

## Documentation Guides · คู่มือเจาะลึกครบทั้ง 11 บท

### Second Brain, RAG, GraphRAG & Universal MCP
| Guide | Topic |
| --- | --- |
| [Beyond-Paper Architecture (Phases 1–40)](docs/BEYOND_PAPER_ARCHITECTURE.md) | Beyond-Paper Studio v4 full cognitive stack: Agentic Multi-Hop, MaxSim, RAPTOR, Verifier, Token-Budget Packer, AST Code Impact, Causal Decisions, Sync Bundles, Workflow & Gap Mining, Flywheel, and 6-Architecture Benchmark |
| [VPS Deployment & Scoped Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) | Hardened remote VPS Streamable HTTP `/mcp`, scoped ReadOnly/ReadWrite guest tokens, namespace isolation, and ready-to-paste configs for 10 remote AI clients |
| [Second Brain & Universal MCP Hub](docs/SECOND_BRAIN_MCP.md) | Memory Vault (8 kinds, namespaces, pins, conflicts, backup), 60 MCP tools, 27 static resources + 5 templates, 19 prompts, Streamable HTTP `/mcp`, and 12 local + 10 remote VPS client setup |
| [Hybrid RAG & Knowledge Graph (GraphRAG)](docs/HYBRID_RAG_AND_GRAPHRAG.md) | Pure-Rust BM25F + Vector + RRF + MMR, token-budget packing, 12 entity types, PageRank Label Propagation communities, Local/Global/DRIFT GraphRAG, bridges, temporal queries & Mermaid/GraphML export |
| [Brain-to-Fine-Tune Bridge, RAGAS Eval & OpenAI Proxy](docs/BRAIN_TO_FINETUNE_BRIDGE.md) | 6-track dataset suite (`rag_sft`, `graph_sft`, `embedding_triplets`, `rag_dpo`, `memory_sft`, `mcp_sft`), pure-Rust RAGAS Eval, 6-architecture benchmark, flywheel, and `/v1/chat/completions` & `/v1/embeddings` proxy |
| [MCP Server & `data-factory` Migration](docs/MCP_AND_MIGRATION.md) | Connecting AI clients, `panyaforge_*` + legacy `factory_*` schemas, and zero-data-loss migration from `factory.py` |

### Data Foundry, Fine-Tuning, Serving & Architecture
| Guide | Topic |
| --- | --- |
| [System Architecture](docs/ARCHITECTURE.md) | Rust core modules, storage layout under `~/.data-factory`, Axum/SSE 8-tab studio, security guards, and thin Python bridge contract |
| [Pre-Processing, Post-Processing & Eval Lab](docs/PRE_POST_PROCESSING.md) | Dedup, Thai Unicode normalization, PII/secret redaction, template linting, Base-vs-Tuned evaluation, and bilingual Model Cards |
| [Fine-Tuning Guide (15 Paradigms × 9 Backends)](docs/FINETUNING_GUIDE.md) | Choosing paradigms, LoRA/QLoRA/DoRA/Full recipes, Apple Silicon MLX & NVIDIA RTX setups |
| [Multi-Platform Serving Guide (9 Engines)](docs/MULTI_PLATFORM_SERVING.md) | vLLM, SGLang, TensorRT-LLM (Blackwell/RTX), ROCm, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX GenAI, OpenVINO |
| [HuggingFace Hub & Model Downloader](docs/HUGGINGFACE_HUB.md) | Curated Thai/Global & embedding catalog, Web UI 1-click downloads, glob patterns, SHA-256 resume & gated tokens |

---

## Verification & Testing · การทดสอบ

Both test suites run against isolated temporary directories and never touch your real `~/.data-factory` store:

```bash
# Rust core, CLI, Second Brain, Hybrid RAG, GraphRAG, Bridge, MCP (stdio + HTTP), HF, Fine-Tuning & Deploy tests
cargo test --all-targets

# Backward-compatible legacy Python CLI & MCP test suite
python3 test_factory.py
```

---

## Privacy & Security · ความเป็นส่วนตัวและความปลอดภัย

### ความเป็นส่วนตัว

- **Local-first by design:** Your store lives outside this repository (`~/.data-factory`, configurable via `DATA_FACTORY_HOME`) and is never uploaded.
- **Loopback & SSRF defense:** `panyaforge serve` binds to `127.0.0.1` with strict localhost `Origin` / CSRF guards, security headers (`nosniff`, `DENY`, `no-referrer`), and SSRF validation on upstream OpenAI proxy URLs.
- **Defense in depth:** Common secret shapes (API keys, bearer tokens, JWTs, private keys) and configurable PII patterns are scrubbed across ingest, Second Brain exports, MCP resources, and dataset synthesis. Always audit sensitive corpora before publishing trained weights.
- **License:** [MIT](LICENSE)
