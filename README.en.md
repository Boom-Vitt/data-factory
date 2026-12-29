<p align="center"><img src="assets/noseknows-brain.jpg" alt="PanyaForge: local-first Living AI Second Brain and Model Foundry shared by Claude, Codex, Gemini CLI, Cursor and local AI" width="100%"></p>

<h1 align="center">PanyaForge · ปัญญาฟอร์จ</h1>

<p align="center">
  <a href="README.md">ไทย</a> · <strong>English</strong>
</p>

<p align="center">
  <a href="https://github.com/Boom-Vitt/panyaforge/actions/workflows/test.yml"><img src="https://github.com/Boom-Vitt/panyaforge/actions/workflows/test.yml/badge.svg" alt="test"></a>
  <img src="https://img.shields.io/badge/rust-core-orange" alt="Rust Core">
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/os-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey" alt="macOS, Linux, Windows">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT"></a>
</p>

### Your local-first Living AI Second Brain & Model Foundry

Tell one AI agent once and every AI tool you use knows it too — then distill that verified knowledge and skill graph straight into local fine-tuning and multi-platform serving inside one continuous local workflow.

**PanyaForge `v0.3.0` (v5 Neuro-Hippocampal + Video-to-Skill Living Cortex)** ships as a single compiled Rust binary (`panyaforge`, with thin optional Python bridges for GPU/Apple Silicon training, serving, and Paxa media extraction):

- **Capture everything locally** — Collect transcripts from Claude Code, Codex, Gemini CLI, Antigravity, Cursor, ChatGPT/Claude exports, Markdown/Obsidian notes, code repos, OCR/ASR folders, and videos/transcripts into `~/.panyaforge` with automatic secret & PII redaction.
- **Evolve a Living Cortex Skill Brain shared across all AI tools** — Pure-Rust **Neuro-Hippocampal Hybrid RAG & Bi-Temporal Dual-Graph GraphRAG**, **Video-to-Skill Distillation** (`paxalabs/paxa-poopeyasr-50m` + `wayu-ai/wayu-paxa-ocr-zero` + Connected MCP/Local AI reuse), **Evidence-Gated Skill Levels (`Lv.0–Lv.3`)** visualized in **Living Cortex 3D**, **Universal MCP Hub** (**62 Tools · 31 Static Resources (+5 Templates) · 19 Prompts** across 12 local + 10 remote VPS clients), and an **OpenAI-compatible `/v1` proxy** with **6 Beyond-Paper virtual models**.
- **Distill straight into local fine-tuning & serving** — Export a **6-track Brain-to-Training suite**, score retrieval with pure-Rust RAGAS Eval & an **8-Architecture × 7-Category Benchmark Arena**, fine-tune across **15 paradigms × 4 methods × 9 backends**, download HuggingFace models natively with SHA-256 resume, and serve locally via **9 engines** (vLLM, SGLang, TensorRT-LLM, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX GenAI, OpenVINO).

Nothing leaves your disk: no cloud account, no telemetry, no agent hooks.

<p align="center"><img src="assets/noseknows-demo.gif" alt="Simulated PanyaForge demo: Claude Code is told once that Birch deploys need approval. Codex then knows that rule without seeing another client's, and Gemini CLI answers with the current price, not the old one" width="100%"></p>

---

## Quick start

Install `panyaforge` in one line via **npm**, **curl**, or **PowerShell** — then run `panyaforge`:

```bash
# Option A: npm / npx (macOS, Linux, Windows)
npm install -g panyaforge
panyaforge                  # Opens PanyaForge Studio UI + live MCP (/mcp) + OpenAI API (/v1)
# Or run instantly without installing:
npx panyaforge

# Option B: 1-line CLI installer (macOS / Linux)
curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
panyaforge

# Option C: Windows PowerShell
# irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
```

In your browser at `http://127.0.0.1:7860`, click **Auto-Connect AI (1 Click)** to wire Claude Code, Claude Desktop, Codex, Gemini CLI, Cursor, Windsurf, Antigravity, Zed & OpenCode automatically — and configure or test **MCP (`/mcp`)** & **OpenAI API (`/v1`)** right inside PanyaForge Studio without editing JSON files.

Or drive everything from the CLI:

```bash
panyaforge install --all-clients
panyaforge collect
panyaforge brain sync --path ~/notes --namespace work
panyaforge search "docker compose"
```

---

## What you get

| Capability | What it means |
| --- | --- |
| **Rules every AI sees from turn one** | Save a rule once and every connected AI enforces it automatically ([agent test results](docs/agents.md)) |
| **Clean per-project / per-client isolation** | Map folders to namespaces/scopes so agents only see the right workspace context and shared rules |
| **Bi-temporal fact supersession** | When a new price or decision arrives, stale facts stop appearing in answers while history stays auditable |
| **Neuro-Hippocampal Hybrid RAG & GraphRAG** | Pure-Rust BM25F + dense vectors + Dual-Graph PPR + Synonymy + Hebbian plasticity, citing exact files and lines |
| **Video / Transcript → Evolving Skills (`v0.3.0`)** | Turn local videos, YouTube captions (`--yes`), or SRTs into quarantined `Lv.0` skill drafts using Connected MCP/Local AI & Paxa ASR/OCR, promote to `Lv.1–Lv.3`, and watch your **Living Cortex 3D** grow |
| **Portable plain-Markdown sync** | Import and export Obsidian-compatible `.md` vaults without ever overwriting your original notes |
| **One flow from knowledge to custom models** | Distill chats, memories, and skills into 6-track fine-tuning datasets, train across 15 paradigms × 9 backends, and serve via 9 local/production engines |
| **Local-first or private VPS** | Run on localhost (`127.0.0.1:7860`) or self-host on a VPS with scoped Bearer guest tokens per client |

---

## Universal MCP Hub & 6 Beyond-Paper OpenAI Proxy Models

Available over **stdio** (`panyaforge mcp`), **Streamable HTTP** (`/mcp` with scoped VPS guest tokens), and an **OpenAI-compatible RAG/GraphRAG proxy** (`/v1/chat/completions`, `/v1/embeddings`):

| Surface | Count | Highlights |
| --- | :---: | --- |
| **MCP Tools** | **62** | Living Brain & Evolving Skills, Hybrid RAG, ColBERT MaxSim, RAPTOR, Agentic Multi-Hop, Bi-Temporal GraphRAG, **Neuro-Hippocampal Dual-Graph (`panyaforge_hippo_graph`)** & **Prospective Prefetch (`panyaforge_prospective_prefetch`)**, Code Blast-Radius & Tarjan Cycles, Causal Lineage, Citation Verifier, Adaptive Budget Optimizer, CRDT Sync, Self-Improving Flywheel, Workflow Miner, Knowledge Gap Detector, 8-Arch Benchmark Arena, Distillation/Eval, HF Hub, Fine-Tuning & Deploy |
| **Static Resources (+ Templates)** | **31 (+ 5)** | Live `panyaforge://` snapshots for brain overview, graph health, **Hippo Dual-Graph stats (`graph/hippo-stats`), CA3 predicted links (`graph/predicted-links`), Hebbian plasticity (`graph/plasticity`), prospective readiness (`rag/prospective-readiness`)**, temporal history, code impact, causal lineage, flywheel telemetry, workflows, knowledge gaps, benchmark results, readiness, plus **5 parameterized URI templates** (`memories/{namespace}`, `entity/{key}`, `document/{id}`, `community/{id}`, `similar/{chunk_id}`) |
| **Slash Prompts** | **19** | Reusable workflows for briefings, GraphRAG deep dives, RAG-grounded answers, code blast-radius reviews, causal debugging, citation audits, workflow mining, fine-tuning from brain, and project handoffs |
| **Beyond-Paper OpenAI Proxy Models** | **6** | `panyaforge-agentic` (multi-hop planner), `panyaforge-raptor` (hierarchical summary pyramid), `panyaforge-architect` (code blast-radius & causal lineage), `panyaforge-budget` (adaptive token-budget packer), **`panyaforge-hippo`** (Neuro-Hippocampal Dual-Graph + Conductance PPR + Wave-2), and **`panyaforge-prospective`** (anticipatory memory prefetch) |

---

## PanyaForge v5 Neuro-Hippocampal Architecture (Phases 1–50)

| # | Capability | What It Delivers |
| :-: | --- | --- |
| 1 | **Living Brain & Evolving Skills** | Cross-agent memory vault with salience decay, consolidation, conflict detection, namespaces, pins, TTL expiry, evidence-gated `Lv.0–Lv.3` skills, and Markdown/JSON export |
| 2 | **Bi-Temporal GraphRAG** | Valid-time and transaction-time fact tracking (`as_of`), automatic supersession of stale facts, and Local / Global / DRIFT GraphRAG |
| 3 | **Neuro-Hippocampal Bipartite Dual-Graph (v5)** | HippoRAG v2/v3-grade Phrase+Passage+Triple+Synonymy Dual-Graph with Recognition Memory, Relation-Typed Bi-Temporal Conductance & Pattern Separation PPR, Iterative Wave-2 Inhibitory Re-Seeding, CA3 Pattern Completion latent link prediction, Community Supernodes, and Hebbian Synaptic Plasticity (LTP/LTD + Ebbinghaus decay) |
| 4 | **Prospective Anticipatory Prefetch (v5)** | Predicts upcoming task context and pre-stages relevant causal memories, rules, and code paths before the next agent step (`panyaforge_prospective_prefetch`, `panyaforge-prospective`) |
| 5 | **ColBERT MaxSim Reranker** | Deterministic token-level MaxSim late-interaction and proximity-span reranking tuned for English, Thai, and code |
| 6 | **RAPTOR Summary Pyramid** | Hierarchical recursive summary tree uniting broad thematic synthesis with exact chunk-level grounding |
| 7 | **Agentic Multi-Hop Planner** | Iterative query decomposition, bridge-entity hopping, and multi-hop evidence assembly |
| 8 | **Code Blast-Radius, Tarjan Cycles & Test Recommender** | Multi-language symbol/dependency graph, iterative Tarjan SCC circular-dependency detection, change blast-radius analysis, and impacted test recommendations |
| 9 | **Causal Lineage & Claim-Level Citation Verifier** | End-to-end decision provenance linking bugs, root causes, and architectural choices, paired with deterministic claim-level `[n]` citation & standing-rule verification |
| 10 | **Adaptive Budget Optimizer & Signed CRDT Sync** | Dynamically packs memories, RAG passages, graph neighborhoods, and code impact within strict token budgets, with signed offline-first CRDT delta sync bundles |
| 11 | **Self-Improving Flywheel & 8-Arch Benchmark Arena** | Retrieval feedback loop, A/B regression gate, 6-track Brain-to-Fine-Tune dataset distillation, and reproducible 8-architecture × 7-category evaluation |
| 12 | **Workflow Miner, Knowledge Gap Detector & 3D Studio UI** | Mines recurring multi-step agent workflows, flags undocumented knowledge gaps, and exposes every workbench in the embedded bilingual (EN/TH) 3D Studio UI (`panyaforge serve`) |

See [Beyond-Paper Architecture](docs/BEYOND_PAPER_ARCHITECTURE.md) for the full design and [VPS & Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) for remote multi-client serving.

### PanyaForge Studio UI & Living Cortex 3D

```bash
panyaforge serve     # Full 8-Tab 3D Studio UI + Living Cortex 3D + Streamable HTTP MCP (/mcp) + OpenAI Proxy (/v1)
panyaforge show      # Build a read-only static HTML snapshot
```

<p align="center"><img src="assets/factory-brain-web.webp" alt="PanyaForge Studio local page: captured AI streams on the left flowing into the Living Cortex 3D brain on the right" width="100%"></p>

Each node represents a concept, note, or active skill in your Living Cortex. Drag to orbit, click to inspect, and rate real outcomes (`✓ Worked` / `✗ Outdated`) to reinforce synaptic plasticity. Keep the server bound to `127.0.0.1` unless protected with scoped guest tokens.

---

## Retrieval Accuracy & Benchmarks

### Scope & Supersession Regression Check (`eval_brain.py`)

`eval_brain.py` asks 7 Thai and English questions over deliberately confusing multi-client notes (old vs. new prices, client A vs. client B rules):

| | Right note found | Wrong / forbidden note leaked |
| --- | --- | --- |
| Plain word match | 86% | 86% |
| **PanyaForge** | **100%** | **0%** |

### 8-Architecture × 7-Category Benchmark Arena (Release Mode)

PanyaForge v5 includes a deterministic pure-Rust Release-mode benchmark arena (`panyaforge bridge benchmark --action run --markdown`) over **51 documents** and **28 bilingual (English + Thai + code) cases** spanning **7 categories**: Multi-Hop Bridge, Bi-Temporal Belief Evolution, Tight Proximity & Thai Compound, Thematic Synthesis & Code Blast-Radius, Associative Synonym Multi-Hop, Continual Conflict Revision, and Anticipatory Causal Synthesis.

| Rank | Architecture | Composite Score | PanyaForge v5 Gain | Verified Release-Mode Metrics |
| :-: | --- | :-: | :-: | --- |
| **1** | **PanyaForge v5 Full-Stack** | **`0.894`** | — | **#1 Winner** · Faithfulness **`0.973`** · P50 **`83.25 ms`** |
| 2 | **HippoRAG v2 (ICML'25)** | `0.790` | `+0.103` | P50 `10.39 ms` · Non-parametric Dual-Graph + Recognition Memory |
| 3 | **Predicted HippoRAG v3** | `0.790` | `+0.103` | P50 `12.96 ms` · Dual-Graph + Synonymy + Bi-Temporal baseline |
| 4 | **HippoRAG v1 (PPR)** | `0.705` | `+0.191` | Entity Personalized PageRank associative multi-hop |
| 5 | **Naive Hybrid RRF** | `0.669` | `+0.227` | Unweighted BM25 + dense vector reciprocal rank fusion |
| 6 | **BM25** | `0.663` | `+0.233` | Lexical term-matching baseline |
| 7 | **GraphRAG** | `0.652` | `+0.244` | Entity & community graph grounding |
| 8 | **Dense Vector** | `0.594` | `+0.302` | Embedding-only retrieval baseline |

---

## Everyday commands

| Command | What it does |
| --- | --- |
| `panyaforge` / `panyaforge serve` | Launch PanyaForge Studio UI, Streamable HTTP MCP (`/mcp`), and OpenAI Proxy (`/v1`) |
| `panyaforge install --all-clients` | Auto-connect Claude, Codex, Gemini CLI, Cursor, Windsurf, Antigravity, Zed & OpenCode |
| `panyaforge collect` | Collect local AI coding agent transcripts into `~/.panyaforge` |
| `panyaforge brain sync --path ~/notes` | Ingest a folder of `.md` / `.txt` notes (such as an Obsidian vault) into Brain + RAG + GraphRAG |
| `panyaforge brain remember "..." --pin` | Save a permanent standing rule or decision shared by all AI clients |
| `panyaforge rag query "..." --mode hybrid` | Run Hybrid RAG / GraphRAG search with exact citations |
| `panyaforge bridge suite` | Distill Brain memories, notes & skills into a 6-track fine-tuning curriculum |
| `panyaforge export --paradigm sft_chatml` | Export clean training splits, backend configs, and launch scripts (15 paradigms × 9 backends) |
| `panyaforge deploy --engine vllm --model ...` | Generate quantization, Docker, and serving plans across 9 inference engines |
| `panyaforge hf catalog` / `hf download <repo>` | Browse curated Thai/global models and download natively with SHA-256 resume |
| `panyaforge doctor` | Inspect store health, detected GPUs/Apple Silicon, Python runtimes, and connected MCP clients |

---

## Privacy & Security

- **Local-first storage:** Your data lives outside this repository in `~/.panyaforge` (configurable via `PANYAFORGE_HOME`). No account, no cloud server, and no telemetry.
- **Explicit network opt-in:** Remote caption fetches or optional LLM calls never run without explicit consent. Local embeddings and retrieval run 100% offline.
- **Secret & PII redaction:** Common secret patterns (API keys, bearer tokens, JWTs, private keys) become `[REDACTED]` on ingest and export. Always audit sensitive corpora before publishing fine-tuned weights.
- **Loopback & SSRF hardening:** `panyaforge serve` binds to `127.0.0.1` by default with localhost `Origin`/CSRF guards and SSRF protection; use scoped guest tokens when hosting on a VPS.
- **Model terms:** Some AI providers restrict training other models on their outputs. Check applicable terms before fine-tuning.

---

## Documentation

Core guides & deep dives:

- [Beyond-Paper Architecture](docs/BEYOND_PAPER_ARCHITECTURE.md) — Neuro-Hippocampal v5 architecture (Phases 1–50), 62 MCP Tools / 31 Static Resources (+5 Templates) / 19 Prompts, 6 Beyond-Paper OpenAI Proxy Models, and 8-Architecture × 7-Category Benchmark Arena
- [VPS & Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) — Self-hosting on a VPS, scoped guest tokens, TLS/loopback hardening, and multi-client access
- [Second Brain & Universal MCP Hub](docs/SECOND_BRAIN_MCP.md) · [Hybrid RAG & GraphRAG](docs/HYBRID_RAG_AND_GRAPHRAG.md) · [Brain-to-Fine-Tune Bridge](docs/BRAIN_TO_FINETUNE_BRIDGE.md) · [System Architecture](docs/ARCHITECTURE.md) · [MCP & Migration](docs/MCP_AND_MIGRATION.md)
- [Pre/Post-Processing](docs/PRE_POST_PROCESSING.md) · [Fine-Tuning Guide](docs/FINETUNING_GUIDE.md) · [Multi-Platform Serving](docs/MULTI_PLATFORM_SERVING.md) · [HuggingFace Hub](docs/HUGGINGFACE_HUB.md)
- Additional Thai walkthroughs: [Agents](docs/agents.md) · [Notes](docs/brain.md) · [Conversations](docs/conversations.md) · [VPS](docs/vps.md) · [Corpus tools](docs/corpus.md)

## Contributing

Issues and pull requests are welcome in English or Thai. Start with [CONTRIBUTING.md](CONTRIBUTING.md). For a security issue, see [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE), by [BoomBigNose](https://github.com/Boom-Vitt)

---

<details>
<summary>Backward Compatibility Note (Legacy Store Paths, MCP Aliases &amp; Python Entrypoints)</summary>

PanyaForge preserves 100% silent backward compatibility under the hood for existing users and automation from earlier `data-factory` and `noseknows` releases:
- **Store & Environment Fallbacks:** Existing `~/.data-factory` and `~/.noseknows` stores, as well as `DATA_FACTORY_HOME` and `NOSEKNOWS_HOME`, continue to work automatically with zero manual migration (fresh installs default to `~/.panyaforge` and `PANYAFORGE_HOME`).
- **Legacy MCP Tool Aliases:** `factory_log`, `factory_search`, and `factory_show` remain registered alongside `panyaforge_*` across the 62-tool MCP surface.
- **Python CLI & Plugin Entrypoints:** The zero-dependency Python standard-library scripts (`python3 factory.py`, `brain.py`, `noseknows` CLI) and Markdown vault commands (`panyaforge brain ingest-noseknows` / `export-noseknows`) remain intact.

</details>
