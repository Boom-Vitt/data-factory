<p align="center"><img src="assets/noseknows-brain.jpg" alt="PanyaForge: One local AI Second Brain shared by Claude, Codex, Cursor, Gemini, and Local AI" width="100%"></p>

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

<h3 align="center">One local AI brain for every AI app you use — tell one agent once, every agent remembers.</h3>

<p align="center">
  Not another open-weight LLM. <strong>PanyaForge</strong> is a pure-Rust local <strong>GraphRAG Second Brain &amp; Model Foundry</strong> that runs 100% on your machine — connecting all your AI tools via <strong>MCP</strong> and <strong>OpenAI API</strong>, turning videos into living skills, and letting you fine-tune private models from your verified knowledge.
</p>

---

## Why PanyaForge?

| Everyday Problem | What PanyaForge Solves |
| --- | --- |
| **Switching AI apps wipes your context** | **Tell one, all remember** — Connect Claude, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, and Local AI to one shared local brain over MCP or `/v1` API. |
| **AI hallucinates outdated prices, rules, or specs** | **Fresh, time-aware memory** — Updating a rule or price supersedes the old fact immediately, with clean per-project / per-client scope isolation. |
| **Long tutorials & Loom SOPs stay trapped in videos** | **Video-to-Skill (`v0.3.0`)** — Drop a YouTube URL, SRT/transcript, or screen recording to distill structured `SKILL.md` playbooks (reusing your connected MCP/Local AI or lightweight **Paxa** models) that level up in a **Living Cortex 3D** brain (`Lv.0–Lv.3`). |
| **Your best knowledge never trains your own models** | **Built-in Model Foundry** — Turn verified brain memories & skills into fine-tuning datasets, download HuggingFace models natively, and deploy on Apple Silicon (MLX) or NVIDIA RTX (vLLM / SGLang / TensorRT-LLM / Ollama). |

<p align="center"><img src="assets/noseknows-demo.gif" alt="Demo: Tell Claude Code a rule once; Codex and Gemini CLI immediately recall the latest fact without leaking other clients" width="100%"></p>

---

## Quick Start (30 Seconds · No Rust Required)

### 1. Install in 1 line

**macOS / Linux:**
```bash
curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
panyaforge
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
panyaforge
```

*(Prebuilt binaries for macOS ARM64/Intel, Linux x64/ARM64, and Windows x64 are published on [GitHub Releases](https://github.com/Boom-Vitt/panyaforge/releases/latest).)*

### 2. Click "Auto-Connect AI" in the Web UI

Running `panyaforge` opens **`http://127.0.0.1:7860`** (with live Streamable HTTP MCP `/mcp` and OpenAI-compatible API `/v1`):

1. Click **Auto-Connect AI (1 Click)** to wire Claude Code, Claude Desktop, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, Zed, and OpenCode automatically.
2. Add your notes/chats — or drop a YouTube link / screen recording into the **Video-to-Skill** card.
3. Ask any connected AI tool as usual; it now shares your up-to-date local brain.

<p align="center"><img src="assets/factory-brain-web.webp" alt="PanyaForge Studio UI and Living Cortex 3D Brain" width="100%"></p>

---

## New in `v0.3.0`: Video-to-Skill + Living Cortex 3D Brain

- **Zero-Image-Disk Video Distillation:** Ingest YouTube captions (`--yes`), SRT/WebVTT, transcripts, or in-memory browser `<video>`+`<canvas>` keyframes — never persisting raw screenshot blobs on disk.
- **Reuses Your Connected AI First:** Automatically prefers your connected **MCP Host AI** (Claude / Gemini / Codex / Cursor / Antigravity) or **Local AI**, with lightweight **Paxa** (`paxalabs/paxa-poopeyasr-50m` + `wayu-ai/wayu-paxa-ocr-zero` via `bridges/paxa_bridge.py`) as the local media option, plus explicit `video_supported` / `image_frames_supported` capability notices in MCP.
- **Evidence-Gated Skill Levels (`Lv.0–Lv.3` · Zero Fake XP):**
  - **Lv.0 Quarantined:** Raw extractions or drafts flagged for dangerous commands (`rm -rf`, `curl | sh`, prompt injection) stay hidden behind a red confirmation gate.
  - **Lv.1 External Draft:** Approved external videos enter at `0.6x` weight with `[unverified]`.
  - **Lv.2 Trusted / My SOP:** Your own SOPs or multi-source corroborated skills enter at `1.0x` + Knowledge Graph linking + `SKILL.md` Copy/Download.
  - **Lv.3 Execution-Verified:** Real `✓ Worked` / `✗ Outdated` feedback drives synaptic plasticity; the 3D cortex blooms on approval, brightens with real use, and dims/alerts when stale or disputed.

---

## Benchmark Results (Pure Rust · Release Mode)

Measured reproducibly on **51 documents · 28 bilingual (EN + TH + code) cases · 8 architectures** (`panyaforge bridge benchmark --action run --markdown`):

| Rank | Architecture | Score | Median Latency | Key Result |
| :---: | --- | :---: | :---: | --- |
| **#1** | **PanyaForge v5 (Full-Stack)** | **`0.894`** | **`83 ms`** | Recall@5 `0.920` · Temporal `1.000` · Conflict Revision `1.000` · Faithfulness `0.973` |
| #2 | HippoRAG v2 (ICML'25) | `0.790` | `10 ms` | PanyaForge wins by **`+0.103`** |
| #3 | Standard GraphRAG | `0.652` | — | PanyaForge wins by **`+0.244`** |
| #4 | Dense Vector RAG | `0.594` | — | PanyaForge wins by **`+0.302`** |

---

## Everyday CLI Commands

```bash
panyaforge                               # Launch Studio Web UI + MCP (/mcp) + OpenAI API (/v1)
panyaforge install --all-clients         # Auto-connect all detected AI clients
panyaforge collect                       # Collect local AI chats into your Second Brain
panyaforge search "docker compose"       # Search across chats, notes, and code
panyaforge rag query "latest pricing" --mode hybrid
panyaforge doctor                        # Check system health and MCP/API connectivity
```

---

## Privacy & Security

- **100% Local-First:** Your vault stays on your own disk — no cloud account, no telemetry, and outbound network actions require explicit `--yes`.
- **Automatic Secret Redaction:** Common API keys, tokens, JWTs, private keys, and PII are scrubbed before storage or export.
- **Hardened Server:** Binds to `127.0.0.1` by default with Origin/CSRF checks, SSRF guards, and scoped ReadOnly/ReadWrite guest tokens for optional self-hosted VPS use.

---

<details>
<summary>Deep-Dive Technical Specs & All 11 Guides (62 MCP Tools, Fine-Tuning, Serving, Compatibility)</summary>

- **Architecture:** Pure-Rust Neuro-Hippocampal Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Bi-Temporal `as_of`, Hebbian Plasticity (LTP/LTD + Ebbinghaus decay), Wave-2 Inhibitory PPR, Prospective Prefetch, Citation Verifier, Token-Budget Packer, and CRDT Sync Bundles.
- **Universal MCP & API:** 62 MCP Tools · 31 Static Resources (+5 Templates) · 19 Prompts (stdio + Streamable HTTP `/mcp`) and 6 OpenAI-compatible virtual models (`/v1/chat/completions`, `/v1/embeddings`).
- **Model Foundry:** 6-track Brain-to-Fine-Tune dataset synthesis, RAGAS Eval, resumable SHA-256 HuggingFace downloader, 15 fine-tuning paradigms, and 9 local/production serving engines via thin Python bridges (`bridges/`).
- **Guides:** [Beyond-Paper Architecture](docs/BEYOND_PAPER_ARCHITECTURE.md) · [Second Brain & MCP](docs/SECOND_BRAIN_MCP.md) · [Hybrid RAG & GraphRAG](docs/HYBRID_RAG_AND_GRAPHRAG.md) · [VPS & Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) · [Brain-to-Fine-Tune Bridge](docs/BRAIN_TO_FINETUNE_BRIDGE.md) · [System Architecture](docs/ARCHITECTURE.md) · [MCP & Migration](docs/MCP_AND_MIGRATION.md) · [Pre/Post-Processing](docs/PRE_POST_PROCESSING.md) · [Fine-Tuning](docs/FINETUNING_GUIDE.md) · [Multi-Platform Serving](docs/MULTI_PLATFORM_SERVING.md) · [HuggingFace Hub](docs/HUGGINGFACE_HUB.md)
- **Backward Compatibility:** Fully compatible with existing `~/.data-factory` / `~/.noseknows` stores, `DATA_FACTORY_HOME` / `NOSEKNOWS_HOME`, legacy `factory_*` MCP aliases, and Python entrypoints (`factory.py`, `brain.py`, `noseknows`).

</details>

---

**License:** [MIT](LICENSE) · by [BoomBigNose](https://github.com/Boom-Vitt)
