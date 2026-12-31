<p align="center"><img src="assets/noseknows-brain.jpg" alt="PanyaForge: Shared local AI Second Brain for Claude, Codex, Cursor, Gemini, and local models" width="100%"></p>

<h1 align="center">PanyaForge</h1>

<p align="center">
  <a href="README.md">ไทย</a> · <strong>English</strong>
</p>

<p align="center">
  <a href="https://github.com/Boom-Vitt/panyaforge/actions/workflows/test.yml"><img src="https://github.com/Boom-Vitt/panyaforge/actions/workflows/test.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Boom-Vitt/panyaforge/releases/latest"><img src="https://img.shields.io/github/v/release/Boom-Vitt/panyaforge?color=orange" alt="Release"></a>
  <img src="https://img.shields.io/badge/core-Pure%20Rust-f97316" alt="Pure Rust">
  <img src="https://img.shields.io/badge/os-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey" alt="OS">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"></a>
</p>

<h3 align="center">A shared local Second Brain for your AI tools — record context once and recall it across connected MCP and OpenAI-compatible clients.</h3>

<p align="center">
  <strong>PanyaForge</strong> is a pure-Rust, local-first <strong>GraphRAG Second Brain &amp; Model Foundry</strong> that runs on your own machine. It connects supported AI clients via <strong>MCP</strong> and an <strong>OpenAI-compatible API</strong>, distills transcripts and videos into structured <code>SKILL.md</code> playbooks, and turns curated memories into fine-tuning datasets.
</p>

---

## Why PanyaForge?

| Common Workflow Gap | How PanyaForge Addresses It |
| --- | --- |
| **Context fragments across AI tools** | **Shared local memory** — Connect Claude Code, Claude Desktop, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, Zed, OpenCode, and local OpenAI-compatible clients to one vault over MCP (`/mcp`) or `/v1` API, with incremental cursor-based delta sync across machines. |
| **Stale specs, conflicting revisions, and bilingual gaps** | **Time-aware EN↔TH retrieval** — Point-in-time `as_of` queries, MemShift stale-dependency detection and repair, deterministic zero-LLM self-healing, bilingual EN↔TH concept indexing (147 concept groups), and per-project / per-client scope filtering. |
| **Procedures stay buried in videos and transcripts** | **Video-to-Skill & Living Cortex 3D** — Ingest YouTube captions (`--yes`), SRT/WebVTT transcripts, or in-memory browser keyframes to distill structured `SKILL.md` playbooks (reusing your connected MCP/local model or the optional **Paxa** bridge) with evidence-gated levels (`Lv.0–Lv.3`). |
| **Curated knowledge stays separate from model training** | **Built-in Model Foundry** — Export curated memories and skills into fine-tuning datasets across 15 paradigms, download HuggingFace Hub models with SHA-256 verification and resume support, and generate deployment plans for Apple Silicon (MLX) or GPU/CPU runtimes (vLLM, SGLang, TensorRT-LLM, Ollama, llama.cpp, and more). |

<p align="center"><img src="assets/noseknows-demo.gif" alt="Demo: A project rule saved via Claude Code is recalled by Codex and Gemini CLI with per-project scope isolation" width="100%"></p>

---

## Quick Start (No Rust Required)

### 1. Install

**macOS / Linux (SHA-256 verified prebuilt binary):**
```bash
curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
panyaforge
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
panyaforge
```

**Or build directly from source with Rust (`cargo`):**
```bash
cargo install --locked --git https://github.com/Boom-Vitt/panyaforge
panyaforge
```

*(Prebuilt binaries with `SHA256SUMS.txt` for macOS ARM64/Intel, Linux x64/ARM64, and Windows x64 are published on [GitHub Releases](https://github.com/Boom-Vitt/panyaforge/releases/latest). Update later with `panyaforge update`.)*

### 2. Connect your AI clients in the Web UI

Running `panyaforge` opens the local Studio UI at **`http://127.0.0.1:7860`** in **Simple** mode alongside the Streamable HTTP MCP server (`/mcp`) and OpenAI-compatible API (`/v1`). You can switch between **Simple** and **Pro** modes at any time for Live Telemetry and Model Foundry tools:

1. Click **Auto-Connect AI (1 Click)** to configure detected clients (Claude Code, Claude Desktop, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, Zed, and OpenCode) without manual JSON edits.
2. Import local chat transcripts or notes, or submit a YouTube caption URL (`--yes`), transcript file, or screen recording in the **Video-to-Skill** card.
3. Query from any connected client in English or Thai to retrieve current project memories and skills from your shared local vault.

<p align="center"><img src="assets/factory-brain-web.webp" alt="PanyaForge Studio Web UI and Living Cortex 3D Brain" width="100%"></p>

---

<!-- AUTO:WHATS_NEW:START -->
## Release Summary (`v0.6.1`): 100% Pure Rust (Zero JS, Zero Python), SSR Studio & Multi-Agent Workspace

- **100% Pure Rust (Zero JS, Zero Python) & Pure Rust SSR Studio:** Delivered as a single self-contained Rust binary with zero JavaScript runtime (`0 bytes JS`) and zero Python dependencies. Includes a bilingual EN↔TH Server-Side Rendered (SSR) Studio interface (Simple and Pro modes), an inline SVG Living Cortex visualization, Live Telemetry & Self-Healing controls, and native `panyaforge sync-readme` documentation verification.
- **Multi-Agent Workspace, Subagent Tree, Ephemeral Temp Memory & Interruptible Task Stack:** Coordinate parent agents and nested subagents with deterministic file-ownership conflict detection, visibility-scoped ephemeral scratchpad memory (`private` / `subtree` / `shared`) with promotion to permanent memory, an interruptible LIFO task stack (`start` / `checkpoint` / `interrupt` / `resume` / `complete`), and bilingual EN↔TH off-topic drift detection with structured pullback guidance.
- **Multi-Machine Memory Synchronization & Verified Bootstrap (Cursor Delta Sync):** Incremental cursor-based synchronization (`POST /api/brain/sync/delta` and MCP `panyaforge_sync_bundle`) with SHA-256 integrity verification, automatic secret redaction, Antigravity/Jetski transcript ingestion (`src/collect/mod.rs`), and fail-closed binary bootstrapping (`scripts/panyaforge_mcp.sh` verified against `SHA256SUMS.txt`).
- **EN↔TH Cross-Lingual Retrieval (147 Concept Groups) & Bi-Temporal Queries (`as_of`):** Sub-millisecond pure-Rust `xl:<concept>` concept indexing, loopback-only local embedding discovery (Ollama, LM Studio, vLLM), and point-in-time historical retrieval via `valid_from`, `valid_until`, and `as_of`.
- **Deterministic Health Audit, Self-Healing Engine (Zero-LLM) & Parallel Benchmark:** Deterministic `0–100` integrity score (`A–F` grade), MemShift stale-dependency repair briefs, bilingual EN/TH contradiction detection, near-duplicate compaction preserving standing rules, pinned records, and `Falsified` records, read-only `dry_run=true` audits by default (`POST /api/brain/heal`), **3.58x** faster 8-architecture reference benchmarks via deterministic `rayon` execution, and SHA-256-verified self-updates (`panyaforge update`).

<details>
<summary>Earlier release milestones (<code>v0.5.0</code> Memory Maintenance / KV-Cache / Self-Updater and <code>v0.3.0</code> Video-to-Skill &amp; Skill Tiers)</summary>

### `v0.5.0` (with `v0.4` KV-Cache & Concept Lineage Core)
- **MemShift Stale Detection & Typed Repair:** Read-only dependency drift detection with cycle-safe cascade invalidation and explicit typed repair.
- **FlexA-Mem Timeline-of-Notes & Scoped Raw Expansion:** Compact chronological headers in KV-cache-stable Stratum 1 with fail-closed scoped expansion into Stratum 2.
- **LongMemEval Abstention Gate & EN/TH Calendar Anchoring:** Calibrated abstention (`[ABSTAIN_GUARD]`) when supporting evidence is insufficient, paired with non-destructive EN/TH relative-date ISO anchoring.
- **MemLeak Selective Forgetting & SeCom Bilingual TextTiling:** Correlated leak scanning across derived, summary, and overlap channels, plus automatic multi-topic conversation segmentation.
- **KV-Cache-Stable Context Packer (`panyaforge-kvcache`), Concept Lineage & Self-Updater:** Prefix-stable context strata, `Falsified` records to avoid repeating disproven approaches, and SHA-256-verified updates via `panyaforge update`.

### `v0.3.0`: Video-to-Skill & Evidence-Gated Skill Tiers
- **Zero-Image-Disk Video Distillation:** Convert YouTube captions (`--yes`), SRT/WebVTT subtitles, and transcripts into `SKILL.md` procedures using a connected MCP or local AI model without writing raw image frames to disk.
- **Evidence-Gated Skill Tiers (`Lv.0–Lv.3`):** Quarantined safety tier (`Lv.0`), unverified external draft (`Lv.1`, `0.6x`), trusted procedure (`Lv.2`, `1.0x`), and execution-verified tier (`Lv.3`) updated via `✓ Worked` / `✗ Outdated` feedback.

</details>
<!-- AUTO:WHATS_NEW:END -->

---

## Benchmark Results (Internal Pure-Rust Reference Harness)

Evaluated with the repository's deterministic pure-Rust reference and ablation harness (`panyaforge bridge benchmark --action run --markdown`) on a synthetic bilingual corpus (**51 documents** in English, Thai, and Rust code; **28 cases** across **7 categories**, 4 cases each; **Top-K = 5**; **zero external LLM calls**). All baseline systems below are internal reference/ablation implementations in this repository rather than upstream third-party repositories or public academic benchmarks.

| Rank | Architecture (Internal Ref.) | Overall Score | Delta vs. #1 | Highlights |
| :---: | --- | :---: | :---: | --- |
| **#1** | **PanyaForge v5 Full-Stack** | **`0.895`** (`0.8951`) | — | Recall@5 `0.920` · Temporal `1.000` · Continual Conflict Revision `1.000` · Faithfulness `0.973` |
| #2 | HippoRAG v2 (ICML'25 ref.) | `0.790` (`0.7904`) | `+0.105` | Internal reference baseline; lower per-query latency |
| #7 | GraphRAG Standard | `0.626` (`0.6258`) | `+0.269` | Internal graph baseline without temporal or conflict-revision layers |
| #8 | Dense Vector | `0.594` (`0.5942`) | `+0.301` | Internal single-pass dense-vector baseline |

**Scope & Trade-offs:**
- **Hardware-dependent latency:** Multi-stage full-stack retrieval trades higher per-query latency compared to single-pass baselines (for example, on a 4-vCPU Linux VPS, P50 is ~190–208 ms for PanyaForge v5 vs. ~24–32 ms for the internal HippoRAG v2 reference and ~3–9 ms for plain BM25/Vector). Reproduce on your own hardware using the command below.
- **Per-metric trade-offs:** Simpler baselines score higher on MRR (`0.929` vs. `0.911`) and `associative_synonym_multihop` (`1.000` for HippoRAG v1 PPR vs. `0.500`), while several benchmark categories specifically test temporal reasoning, continual conflict revision, and code-impact capabilities built into PanyaForge v5.

<details>
<summary>View full 8-architecture leaderboard, deterministic SHA-256 fingerprint, and reproduction command</summary>

```bash
panyaforge bridge benchmark --action run --markdown
```

- **Corpus:** 51 synthetic bilingual documents (EN + TH + Rust code) · 28 cases (7 categories × 4) · Top-K = 5 · zero external LLM calls
- **Deterministic SHA-256 fingerprint (`v0.6.1`):** `1314a22e9b8803198ae873fcfd9b6bc97ea867506939b937679f88108715a96b`

| Rank | Architecture | Overall (3-dec) | Exact (4-dec) | Delta vs. #1 |
| :---: | --- | :---: | :---: | :---: |
| **#1** | **PanyaForge v5 Full-Stack** | **`0.895`** | **`0.8951`** | — |
| #2 | HippoRAG v2 (ICML'25 ref.) | `0.790` | `0.7904` | `+0.105` |
| #3 | HippoRAG v3 (Predicted ablation) | `0.790` | `0.7904` | `+0.105` |
| #4 | HippoRAG v1 PPR | `0.705` | `0.7049` | `+0.190` |
| #5 | Naive Hybrid RRF | `0.664` | `0.6639` | `+0.231` |
| #6 | BM25 Plain | `0.642` | `0.6416` | `+0.254` |
| #7 | GraphRAG Standard | `0.626` | `0.6258` | `+0.269` |
| #8 | Dense Vector | `0.594` | `0.5942` | `+0.301` |

</details>

---

## Everyday CLI Commands

<!-- AUTO:CLI_COMMANDS:START -->
```bash
panyaforge                               # Launch Pure Rust SSR Studio, MCP (/mcp), and OpenAI API (/v1)
panyaforge install --all-clients         # Configure MCP for all detected local AI clients
panyaforge collect                       # Ingest local AI transcripts (Claude, Codex, Cursor, Gemini, Antigravity)
panyaforge search "docker compose"       # Search across conversations, notes, and code
panyaforge rag query "latest pricing" --mode hybrid  # Hybrid RAG, GraphRAG, and EN↔TH retrieval
panyaforge doctor                        # Inspect environment health and MCP/API connectivity
panyaforge sync-readme --check           # Verify README files match live Rust source code
panyaforge update --check                # Check for or install SHA-256-verified GitHub Releases
```

<details>
<summary>Complete reference of all 27 CLI subcommands (auto-synced from <code>src/main.rs</code>)</summary>

| Command | Description |
| --- | --- |
| `panyaforge collect` | Collect local AI coding agent transcripts into the store and refresh dashboard |
| `panyaforge import` | Import ChatGPT, Claude.ai, ShareGPT, ChatML, Alpaca, or JSONL exports |
| `panyaforge ocr` | Index image + ground-truth text manifests for Vision OCR fine-tuning |
| `panyaforge asr` | Index audio + transcript datasets for Speech ASR fine-tuning |
| `panyaforge preprocess` | Clean, normalize, redact, deduplicate, and split conversation pairs |
| `panyaforge postprocess` | Validate, repair, and deduplicate an exported JSONL training dataset |
| `panyaforge eval` | Evaluate Base vs Tuned model outputs from a JSON samples file |
| `panyaforge model-card` | Generate a HuggingFace-compatible bilingual Model Card (README.md) |
| `panyaforge export` | Export training datasets, backend configs, and launch scripts |
| `panyaforge finetune` | Launch and stream a local fine-tuning job |
| `panyaforge deploy` | Generate multi-platform quantization, serving, and Docker deployment plans |
| `panyaforge serve-model` | Start a local OpenAI-compatible model server via the serve bridge |
| `panyaforge hf` | Browse, search, inspect, and download HuggingFace Hub models |
| `panyaforge search` | Full-text search across collected conversation sessions |
| `panyaforge serve` | Launch the interactive PanyaForge local web UI and HTTP/SSE API server |
| `panyaforge show` | Rebuild the static HTML dashboard and print its path |
| `panyaforge brain` | Living AI Second Brain memory vault, evolving skills & multi-source knowledge ingestion |
| `panyaforge rag` | Pure-Rust Hybrid RAG indexing & BM25 + Vector + RRF + MMR retrieval |
| `panyaforge graph` | Pure-Rust Knowledge Graph & GraphRAG (Local, Global, Hybrid/DRIFT, Paths, Communities) |
| `panyaforge bridge` | Distill PanyaForge Brain & GraphRAG knowledge into Fine-Tuning datasets, RAGAS eval & benchmarks |
| `panyaforge corpus` | Inspect PanyaForge Thai/multilingual corpus catalog, zero-taint License Gate, and OCR tools |
| `panyaforge mcp-config` | Print copy-paste MCP connection snippets for 12 AI clients (Claude, Codex, Cursor, Windsurf, Antigravity, etc.) |
| `panyaforge mcp` | Run PanyaForge as a JSON-RPC stdio MCP server |
| `panyaforge install` | Connect PanyaForge MCP server to local AI clients (Claude Code, Codex, Gemini CLI, Claude Desktop) |
| `panyaforge doctor` | Inspect store paths, hardware, Python environments, backends, models, MCP clients, and dataset profile |
| `panyaforge update` | Check for or install the latest PanyaForge GitHub Release (SHA-256 verified) |
| `panyaforge sync-readme` | Synchronize README.md and README.en.md with live Pure Rust codebase facts |

</details>
<!-- AUTO:CLI_COMMANDS:END -->

---

## Privacy & Security

- **Local-First by Default:** Your vault stays on local disk with no cloud account or telemetry. Outbound network calls only run when explicitly invoked or opted in (for example, `--yes` for remote caption fetches, HuggingFace Hub downloads, or `panyaforge update`).
- **Best-Effort Secret Redaction:** Common API keys, tokens, JWTs, private keys, and PII patterns are replaced with `[REDACTED]` before storage, delta sync, or export, complemented by correlated leak scanning (MemLeak). Pattern matching only catches common secret shapes, so review sensitive content before storing, syncing, or exporting.
- **Fail-Closed Network & Supply-Chain Hardening:** Binds to `127.0.0.1` by default (non-loopback binding requires both `PANYAFORGE_TOKEN` and `PANYAFORGE_ALLOW_REMOTE_BIND=1`), with DNS rebinding `Host` checks, Origin/CSRF validation, SSRF guards, zero-disk-write scoped `ReadOnly` / `ReadWrite` guest tokens for optional VPS deployments, and fail-closed `SHA256SUMS.txt` plus tar-slip/zip-slip/symlink verification across `install.sh`, `install.ps1`, `panyaforge_mcp.sh`, and `panyaforge update`.
- **Known Boundaries:** Local scopes govern MCP and HTTP client access — they do not isolate vault files against other processes running under the same OS user account. See [SECURITY.md](SECURITY.md) for the full threat model, security controls, and private vulnerability reporting instructions.

---

<!-- AUTO:TECH_SPECS:START -->
<details>
<summary>Technical Specifications &amp; Documentation (17 Guides · <code>v0.6.1</code> · 100% Pure Rust · 62 MCP Tools · 12 OpenAI Models · 15 Fine-Tuning · 9 Serving Engines)</summary>

### Codebase Inventory (Auto-Synced from Pure Rust Source)

| Component | Verified Value |
| --- | --- |
| **Version & Stack** | `v0.6.1` (`Cargo.toml` · **100% Pure Rust: Zero JS, Zero Python** · 173 Rust source files · 22 runtime crates) |
| **Pure Rust SSR Studio** | **0 bytes JS** · Bilingual EN↔TH Server-Side Rendering (Simple/Pro modes) · **Inline SVG Living Cortex** |
| **Multi-Agent Workspace** | **Subagent Tree & File Ownership** · Ephemeral Temp Memory (`private` / `subtree` / `shared`) · **Interruptible LIFO Task Stack** + Bilingual EN↔TH Off-Topic Pullback |
| **MCP Surface** | **62 Tools** (12 core + 50 brain) · **31 Static Resources** (+5 URI Templates) · **19 Prompts** |
| **OpenAI-Compatible Proxy** | **12 Virtual Models** (`panyaforge-brain`, `panyaforge-rag`, `panyaforge-graphrag`, `panyaforge-graph-local`, `panyaforge-graph-global`, `panyaforge-agentic`, `panyaforge-raptor`, `panyaforge-architect`, `panyaforge-budget`, `panyaforge-hippo`, `panyaforge-prospective`, `panyaforge-kvcache`) + `panyaforge-local-hash-256` |
| **Supported AI Clients** | **9 auto-configured** (Claude Code, Claude Desktop, Codex, Gemini CLI, Cursor, Windsurf, Antigravity, Zed, OpenCode) · **12 via `mcp-config`** |
| **CLI & HTTP API** | **27 CLI Subcommands** · **185 HTTP/SSE/MCP Routes** |
| **Cross-Lingual Retrieval** | **147 EN↔TH Concept Groups** (`xl:<concept>`) in sub-millisecond pure Rust |
| **Model Foundry** | **15 Fine-Tuning Paradigms** (LoRA, QLoRA, DoRA, Full · 9 Backends: MLX, TRL, Unsloth, LLaMA-Factory, Axolotl, torchtune, veRL, DeepSpeed, MS-Swift) · **9 Serving Engines** (vLLM, SGLang, TensorRT-LLM, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX GenAI, OpenVINO) |
| **Automated Verification** | **65 Rust Integration Suites** (`tests/*.rs`) + native Rust unit tests |

- **Architecture:** 100% Pure Rust Neuro-Hippocampal Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Bi-Temporal `valid_from`/`valid_until`/`as_of` Time-Travel, Hebbian Plasticity (LTP/LTD + Ebbinghaus decay), Wave-2 Inhibitory PPR, Prospective Prefetch, Deterministic Citation Verifier, AST Code Impact, KV-Cache-Stable Stratified Packer (`panyaforge-kvcache`), Surprise-Gated Memory & Concept Lineage (`Falsified` records), MemShift Stale Repair, FlexA-Mem Timeline/Expansion, LongMemEval Calibrated Abstention + EN/TH Calendar Anchoring, MemLeak Selective Forgetting, SeCom Bilingual TextTiling, Cursor Delta Sync, Multi-Agent Workspace (Subagent Tree, Ephemeral Temp Memory, Interruptible Task Stack & Off-Topic Pullback), Pure Rust SSR Studio (`0 bytes JS`, EN↔TH, inline SVG Living Cortex), and Deterministic Self-Healing Engine.
- **Guides (17 total):** [Beyond-Paper Architecture (Phases 1–50)](docs/BEYOND_PAPER_ARCHITECTURE.md) · [Second Brain & MCP](docs/SECOND_BRAIN_MCP.md) · [Hybrid RAG & GraphRAG](docs/HYBRID_RAG_AND_GRAPHRAG.md) · [VPS & Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) · [Brain-to-Fine-Tune Bridge](docs/BRAIN_TO_FINETUNE_BRIDGE.md) · [System Architecture](docs/ARCHITECTURE.md) · [MCP & Migration](docs/MCP_AND_MIGRATION.md) · [Pre/Post-Processing](docs/PRE_POST_PROCESSING.md) · [Fine-Tuning](docs/FINETUNING_GUIDE.md) · [Multi-Platform Serving](docs/MULTI_PLATFORM_SERVING.md) · [HuggingFace Hub](docs/HUGGINGFACE_HUB.md) · [Second Brain Guide (TH)](docs/brain.md) · [Connecting AI Agents (TH)](docs/agents.md) · [Conversations & Export (TH)](docs/conversations.md) · [Corpus & License Gate (TH)](docs/corpus.md) · [VPS Hosting Guide (TH)](docs/vps.md) · [PanyaForge Phases 51–80: Pure Rust Living Brain OS Architecture Reference](docs/PHASES_51_80_LIVING_BRAIN_OS.md)
- **Verification & README Sync:** Run `cargo clippy --all-targets -- -D warnings`, `cargo test --all-targets`, and `panyaforge sync-readme --check`.
- **Backward Compatibility:** Preserves full data compatibility with existing `~/.data-factory` and `~/.noseknows` stores, `DATA_FACTORY_HOME` and `NOSEKNOWS_HOME` environment variables, and legacy `factory_*` MCP aliases.

</details>
<!-- AUTO:TECH_SPECS:END -->

---

**License:** [MIT](LICENSE) · by [BoomBigNose](https://github.com/Boom-Vitt)
