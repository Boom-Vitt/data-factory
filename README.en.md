<p align="center"><img src="assets/noseknows-brain.jpg" alt="PanyaForge · NoseKnows: one memory shared by Claude, Codex, Gemini CLI, Hermes and local AI" width="100%"></p>

# NoseKnows

[ไทย](README.md) · **English**

[![test](https://github.com/Boom-Vitt/panyaforge/actions/workflows/test.yml/badge.svg)](https://github.com/Boom-Vitt/panyaforge/actions/workflows/test.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![macOS, Linux, Windows](https://img.shields.io/badge/os-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)
[![MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

### One memory for every AI agent you use, on your own disk

Tell one agent once and the others know it too. Each client's notes stay apart, and a fact that was replaced stops showing up in answers. All of it is plain `.md` files on your computer. Works with Claude Code, Codex, Gemini CLI, Claude desktop and anything else that speaks MCP.

> **Powered by PanyaForge `v0.3.0` (v5 Neuro-Hippocampal + Video-to-Skill Living Cortex)** — Pure-Rust local Second Brain, Hybrid RAG, Bi-Temporal GraphRAG & Neuro-Hippocampal Bipartite Dual-Graph, **Video-to-Skill Distillation** (**Paxa** `paxalabs/paxa-poopeyasr-50m` + `wayu-ai/wayu-paxa-ocr-zero` + Connected MCP/Local AI reuse + explicit MCP capability reporting), **Evidence-Gated Skill Levels (`Lv.0–Lv.3`)** with **Living Cortex 3D** visualization, Universal MCP Hub (**62 MCP Tools · 31 Static Resources (+5 Templates) · 19 Prompts** across 12 local + 10 remote VPS AI clients), **6 Beyond-Paper OpenAI Proxy Models**, and Fine-Tuning & Serving Foundry — 100% backward-compatible with NoseKnows and zero-dependency `factory.py`.

<p align="center"><img src="assets/noseknows-demo.gif" alt="Simulated demo: Claude Code is told once that Birch deploys need approval. Codex then knows that rule without seeing another client's, and Gemini CLI answers with the current price, not the old one" width="100%"></p>

## Quick start

Install `panyaforge` in one line via **npm**, **curl**, or **PowerShell** — then just type `panyaforge`:

```bash
# Option A: npm / npx (macOS, Linux, Windows)
npm install -g panyaforge
panyaforge                  # Opens Studio UI + live MCP (/mcp) + OpenAI API (/v1)
# Or run instantly without installing:
npx panyaforge

# Option B: 1-line CLI installer (macOS / Linux)
curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
panyaforge

# Option C: Windows PowerShell
# irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
```

In the browser at `http://127.0.0.1:7860`, click **Auto-Connect AI (1 Click)** to wire Claude Code, Claude Desktop, Codex, Gemini CLI, Cursor, Windsurf, Antigravity, Zed & OpenCode automatically — and configure or test **MCP (`/mcp`)** & **OpenAI API (`/v1`)** right inside the website UI without editing JSON files.

Or run from CLI anytime:

```bash
panyaforge install --all-clients
panyaforge collect
panyaforge search "docker compose"
```

<details>
<summary>Python / uv / Claude Code plugin alternatives</summary>

Install with [uv](https://docs.astral.sh/uv/getting-started/installation/) (or `pipx install` with the same URL):

```bash
uv tool install git+https://github.com/Boom-Vitt/noseknows
noseknows install
```

It also runs directly with the Python standard library (`python3 factory.py install`), or as a Claude Code plugin:

```bash
claude plugin marketplace add Boom-Vitt/noseknows
claude plugin install noseknows@noseknows
```

</details>

## What you get

| Feature | What it means |
| --- | --- |
| **Rules an agent sees from the first message** | No prompting, and no hoping it searches. Checked with Claude Code, Codex and Gemini CLI ([versions and results](docs/agents.md)) |
| **Each client's work stays apart** | Map a folder to a client; an agent working there sees that client's notes and the shared ones |
| **New facts replace old ones** | The new price comes in, the old one leaves the answers. The old note itself is kept |
| **GraphRAG search** | By words, by meaning if you run a local embedding model, then along the links between notes. Every result names its file and line |
| **Files that are yours** | Notes are `.md` and open as an Obsidian vault. No note is ever overwritten |
| **Every conversation in one place** | Reads the transcripts your agents already write, with no hooks. Searchable, and exportable for fine-tuning |
| **Use it from any machine** | Run it on a VPS and hand out a token per client |

Notes and conversations are stored apart. Conversations do not flow into the notes by themselves: you or your agent choose what to save.

## PanyaForge v5 Neuro-Hippocampal Edition (Phases 1–50)

Built as a single compiled Rust binary (`panyaforge`, with thin optional Python bridges for GPU/Apple Silicon training and serving), **PanyaForge v5 Neuro-Hippocampal Edition** extends the local Markdown Second Brain into a research-grade neuro-hippocampal retrieval, code-intelligence, verification, and fine-tuning workbench.

### Universal MCP Surface & 6 Beyond-Paper OpenAI Proxy Models

Available over **stdio** (`panyaforge mcp`), **Streamable HTTP** (`/mcp` with scoped VPS guest tokens), and an **OpenAI-compatible RAG/GraphRAG proxy** (`/v1/chat/completions`, `/v1/embeddings`):

| Surface | Count | Highlights |
| --- | :---: | --- |
| **MCP Tools** | **62** | Second Brain & Living Brain memory, Hybrid RAG, ColBERT MaxSim, RAPTOR, Agentic Multi-Hop, Bi-Temporal GraphRAG, **Neuro-Hippocampal Dual-Graph (`panyaforge_hippo_graph`)** & **Prospective Prefetch (`panyaforge_prospective_prefetch`)**, Code Blast-Radius & Tarjan Cycles, Causal Lineage, Citation Verifier, Adaptive Budget Optimizer, CRDT Sync, Self-Improving Flywheel, Workflow Miner, Knowledge Gap Detector, 8-Arch Benchmark Arena, Bridge/Eval, HF Hub, Fine-Tuning & Deploy |
| **Static Resources (+ Templates)** | **31 (+ 5)** | Live `panyaforge://` snapshots for brain overview, graph health, **Hippo Dual-Graph stats (`graph/hippo-stats`), CA3 predicted links (`graph/predicted-links`), Hebbian plasticity (`graph/plasticity`), prospective readiness (`rag/prospective-readiness`)**, temporal history, code impact, causal lineage, flywheel telemetry, workflows, knowledge gaps, benchmark results, readiness, plus **5 parameterized URI templates** (`memories/{namespace}`, `entity/{key}`, `document/{id}`, `community/{id}`, `similar/{chunk_id}`) |
| **Slash Prompts** | **19** | Reusable workflows for briefings, GraphRAG deep dives, RAG-grounded answers, code blast-radius reviews, causal debugging, citation audits, workflow mining, fine-tuning from brain, and project handoffs |
| **Beyond-Paper OpenAI Proxy Models** | **6** | `panyaforge-agentic` (multi-hop planner), `panyaforge-raptor` (hierarchical summary pyramid), `panyaforge-architect` (code blast-radius & causal lineage), `panyaforge-budget` (adaptive token-budget packer), **`panyaforge-hippo`** (Neuro-Hippocampal Dual-Graph + Conductance PPR + Wave-2), and **`panyaforge-prospective`** (anticipatory memory prefetch) |

### Neuro-Hippocampal & Beyond-Paper Architecture

| # | Pillar | What It Delivers |
| :-: | --- | --- |
| 1 | **Living Brain** | Cross-agent memory vault with salience decay, consolidation, conflict detection, namespaces, pins, TTL expiry, and Markdown/JSON export |
| 2 | **Bi-Temporal GraphRAG** | Valid-time and transaction-time fact tracking (`as_of`), automatic supersession of stale facts, and Local / Global / DRIFT GraphRAG |
| 3 | **Neuro-Hippocampal Bipartite Dual-Graph (v5)** | HippoRAG v2/v3-grade Phrase+Passage+Triple+Synonymy Dual-Graph with Recognition Memory, Relation-Typed Bi-Temporal Conductance & Pattern Separation PPR, Iterative Wave-2 Inhibitory Re-Seeding, CA3 Pattern Completion latent link prediction, Community Supernodes, and Hebbian Synaptic Plasticity (LTP/LTD + Ebbinghaus decay) |
| 4 | **Prospective Anticipatory Prefetch (v5)** | Predicts upcoming task context and pre-stages relevant causal memories, rules, and code paths before the next agent step (`panyaforge_prospective_prefetch`, `panyaforge-prospective`) |
| 5 | **ColBERT MaxSim Reranker** | Deterministic token-level MaxSim late-interaction and proximity-span reranking tuned for English, Thai, and code |
| 6 | **RAPTOR Summary Pyramid** | Hierarchical recursive summary tree uniting broad thematic synthesis with exact chunk-level grounding |
| 7 | **Agentic Multi-Hop Planner** | Iterative query decomposition, bridge-entity hopping, and multi-hop evidence assembly |
| 8 | **Code Blast-Radius, Tarjan Cycles & Test Recommender** | Multi-language symbol/dependency graph, iterative Tarjan SCC circular-dependency detection, change blast-radius analysis, and impacted test recommendations |
| 9 | **Causal Lineage & Claim-Level Citation Verifier** | End-to-end decision provenance linking bugs, root causes, and architectural choices, paired with deterministic claim-level `[n]` citation & standing-rule verification |
| 10 | **Adaptive Budget Optimizer & Signed CRDT Sync** | Dynamically packs memories, RAG passages, graph neighborhoods, and code impact within strict token budgets, with signed offline-first CRDT delta sync bundles |
| 11 | **Self-Improving Flywheel & 8-Arch Benchmark Arena** | Retrieval feedback loop, A/B regression gate, 6-track Brain-to-Fine-Tune dataset synthesis, and reproducible 8-architecture × 7-category evaluation |
| 12 | **Workflow Miner, Knowledge Gap Detector & Studio UI v5** | Mines recurring multi-step agent workflows, flags undocumented knowledge gaps, and exposes every workbench in the embedded bilingual (EN/TH) 3D Studio UI (`panyaforge serve` / `noseknows web`) |

See [Beyond-Paper Architecture](docs/BEYOND_PAPER_ARCHITECTURE.md) for the full design and [VPS & Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) for remote multi-client serving.

### Studio UI & 3D Knowledge Graph

```bash
noseknows web        # Read-only local viewer
panyaforge serve     # Full Studio UI v5 + Streamable HTTP MCP (/mcp) + OpenAI Proxy (/v1)
```

<p align="center"><img src="assets/factory-brain-web.webp" alt="The local page: conversations from five agents on the left, the notes as a 3D graph on the right" width="100%"></p>

One dot is one note. Drag to turn it, click to read. The local page opens only from your own computer — keep it off the public internet unless protected with scoped guest tokens, since it shows your private notes and conversations.

## Does it pick the right notes?

`eval_brain.py` asks 7 questions, in Thai and English, over made-up notes for two clients that are meant to be confused: an old price and a new one, one client's rule and the other's.

| | Right note found | A note it must not show |
| --- | --- | --- |
| Plain word match | 86% | 86% |
| NoseKnows | 100% | 0% |

The set is small and we wrote it ourselves, so read it as a regression test, not a benchmark. Run `python3 noseknows/eval_brain.py cases.jsonl` from a clone to measure it on your own notes.

### 8-Architecture × 7-Category Benchmark Arena (Release Mode)

To measure retrieval quality across demanding multi-hop, temporal, associative, and conflict-revision workloads, PanyaForge v5 includes a deterministic pure-Rust Release-mode benchmark arena (`panyaforge bridge benchmark --action run --markdown`) over **51 documents** and **28 bilingual (English + Thai + code) cases** spanning **7 categories**: Multi-Hop Bridge, Bi-Temporal Belief Evolution, Tight Proximity & Thai Compound, Thematic Synthesis & Code Blast-Radius, Associative Synonym Multi-Hop, Continual Conflict Revision, and Anticipatory Causal Synthesis.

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

## Everyday commands

| Command | What it does |
| --- | --- |
| `noseknows brain add my-notes` | Copy a folder of `.md` or `.txt` notes in, such as an Obsidian vault |
| `noseknows brain search "..."` | Search the notes |
| `noseknows brain learn` | Find the times you corrected an agent. Sends nothing until you add `--yes` |
| `noseknows brain review` | Approve, edit or drop each drafted rule |
| `noseknows exclude ~/work/client` | Never collect that folder, and remove what was collected from it |
| `noseknows import export.zip` | Add a ChatGPT or Claude.ai data export |
| `noseknows export` | Write your requests and their answers as chat JSONL for fine-tuning |

To keep each client's notes apart, list the folders in `~/.noseknows/scopes.txt`:

```text
~/work/acme = acme
~/work/birch = birch
```

## Privacy

- Your data lives outside this repository, in `~/.noseknows`. No account, no server and no telemetry.
- Two commands send text to the AI provider you pick, and only with `--yes`: `label` and `brain learn`. If you set up an embedding server, notes and questions go to that address, so point it at your own computer.
- Common secret shapes (API keys, tokens, private keys) become `[REDACTED]` on the way in. That is a safety net, not a guarantee. Images and files are kept as they are.
- Scopes stop an agent from picking up the wrong client's notes. They are not a security wall on your own computer. To give someone else access, use a token per client on a server.
- Some AI providers forbid training other models on their output. Check their terms before you fine-tune.

## Documentation

Core guides (mostly in Thai; commands read the same in any language — translations are welcome):

[Agents](docs/agents.md) · [Notes](docs/brain.md) · [Conversations](docs/conversations.md) · [VPS](docs/vps.md) · [Corpus tools](docs/corpus.md)

PanyaForge v5 Neuro-Hippocampal Edition deep-dive guides:

- [Beyond-Paper Architecture](docs/BEYOND_PAPER_ARCHITECTURE.md) — Neuro-Hippocampal v5 architecture (Phases 1–50), 62 MCP Tools / 31 Static Resources (+5 Templates) / 19 Prompts, 6 Beyond-Paper OpenAI Proxy Models, and 8-Architecture × 7-Category Benchmark Arena methodology
- [VPS & Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) — Self-hosting on a VPS, scoped guest tokens, TLS/loopback hardening, and multi-client access
- [Second Brain & Universal MCP Hub](docs/SECOND_BRAIN_MCP.md) · [Hybrid RAG & GraphRAG](docs/HYBRID_RAG_AND_GRAPHRAG.md) · [Brain-to-Fine-Tune Bridge](docs/BRAIN_TO_FINETUNE_BRIDGE.md) · [System Architecture](docs/ARCHITECTURE.md) · [MCP & Migration](docs/MCP_AND_MIGRATION.md)
- [Pre/Post-Processing](docs/PRE_POST_PROCESSING.md) · [Fine-Tuning Guide](docs/FINETUNING_GUIDE.md) · [Multi-Platform Serving](docs/MULTI_PLATFORM_SERVING.md) · [HuggingFace Hub](docs/HUGGINGFACE_HUB.md)

## Contributing

Issues and pull requests are welcome in English or Thai. Start with [CONTRIBUTING.md](CONTRIBUTING.md). For a security problem, see [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE), by [BoomBigNose](https://github.com/Boom-Vitt)
