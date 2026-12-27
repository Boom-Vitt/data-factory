# PanyaForge Universal Second Brain & MCP Guide

> **คู่มือการใช้งาน Universal Second Brain ผ่าน Model Context Protocol (MCP) ครบวงจร (EN + TH)**  
> One shared, local-first Second Brain for **all 12 AI coding & chat assistants** — with **62 MCP tools** (12 Core + 50 Second Brain), **31 static resources + 5 URI templates**, **19 bilingual prompts**, **6 Beyond-Paper OpenAI proxy models (`/v1/models`)**, dual **stdio + Streamable HTTP (`/mcp`)** transports, **fail-closed scoped guest token isolation**, automatic secret/PII redaction, and native **Thai + English** support.

---

## 1. Overview / ภาพรวมระบบ

> **สรุปภาษาไทย:** PanyaForge ทำหน้าที่เป็น **"สมองที่สองกลางบนเครื่องของคุณ" (Universal Local Second Brain)** ที่เชื่อมต่อผู้ช่วย AI ทุกตัวที่คุณใช้งาน — ไม่ว่าจะเป็น Claude Desktop, Claude Code, Codex, Cursor, Windsurf, Antigravity, Cline, Roo Code, Zed, VS Code Copilot, Gemini CLI หรือ OpenCode — ให้ใช้คลังความทรงจำ (Explicit Memory Vault), ระบบค้นหา Hybrid RAG (BM25F + Vector + RRF + MMR), Knowledge Graph / GraphRAG และ Data Factory Bridge ร่วมกันผ่านมาตรฐาน **MCP** โดยไม่ต้องผูกติดกับคลาวด์ใด ๆ

### Core Guarantees

- **One Shared Local Brain, Zero Cloud Lock-in:** Every explicit memory (`<store>/brain/memories.jsonl`), ingested document (`documents.jsonl`), chunk (`chunks.jsonl`), Hybrid RAG index, and Knowledge Graph snapshot lives locally on your machine and is immediately shared across every connected AI client.
- **Automatic Secret & PII Protection by Default:** Secret redaction (`crate::redact`) runs automatically on memory writes/updates, MCP tool outputs & error messages, MCP resource payloads, and portable backup bundles. Multi-source ingestion enables `redact_pii: true` by default.
- **Thai + English Native:** Built-in Thai/Unicode normalization, Thai n-gram + zero-width character handling in lexical recall, Thai + English negation cues for memory conflict detection, bilingual EN/TH GraphRAG synthesis, and bilingual MCP slash-prompts.
- **Zero-Data-Loss Compatibility:** Exposes both canonical `panyaforge_*` tools and legacy `factory_*` aliases (`factory_log`, `factory_search`, `factory_show`) alongside existing `~/.data-factory` / `~/.panyaforge` stores.

```mermaid
flowchart LR
    subgraph Clients["12 AI Clients (Any Combination)"]
        C1["Claude Desktop / Claude Code"]
        C2["Codex / Gemini CLI / OpenCode"]
        C3["Cursor / Windsurf / Zed"]
        C4["Antigravity / VS Code / Cline / Roo Code"]
    end

    subgraph Transport["Dual MCP Transport"]
        T1["Stdio JSON-RPC 2.0\n(panyaforge mcp)"]
        T2["Streamable HTTP + SSE\n(panyaforge serve -> /mcp, /mcp/info)"]
    end

    subgraph Surface["MCP & Proxy Surface (PanyaForge v5)"]
        S1["62 Tools\n(12 Core + 50 Second Brain)"]
        S2["31 Static Resources\n+ 5 URI Templates"]
        S3["19 Bilingual Prompts\n+ 6 Beyond-Paper /v1/models"]
    end

    subgraph Brain["Local Second Brain Store (Redacted, Local-First)"]
        B1["Explicit Memory Vault\n(memories.jsonl)"]
        B2["Hybrid RAG Engine\n(BM25F + Vector + RRF + MMR)"]
        B3["Knowledge Graph & GraphRAG\n(Entities, Relations, Communities)"]
        B4["Data Factory Bridge\n(Fine-Tuning Exports & Eval)"]
    end

    Clients --> Transport
    Transport --> Surface
    Surface --> Brain
```

---

## 2. Connecting All 12 AI Clients / การเชื่อมต่อผู้ช่วย AI ทั้ง 12 ตัว

> **สรุปภาษาไทย:** คุณสามารถเชื่อมต่อผู้ช่วย AI อัตโนมัติด้วย `panyaforge install` (สำหรับชุดหลัก 4 ตัว) หรือ `panyaforge install --all-clients` (เพิ่ม Cursor, Windsurf, Zed, OpenCode รวมเป็น 8 ตัวอัตโนมัติ) และพิมพ์คอนฟิกพร้อมคัดลอกครบทั้ง **12 ไคลเอนต์** ด้วย `panyaforge mcp-config` หรือ `panyaforge mcp-config --json`

### One-Command Auto-Install & Snippet Generation

```bash
# 1. Connect core clients found on this machine (Claude Code, Codex, Gemini CLI, Claude Desktop)
panyaforge install

# 2. Connect core clients PLUS extended file-based clients (Cursor, Windsurf, Zed, OpenCode)
panyaforge install --all-clients

# 3. Connect only specific core clients (case-insensitive substring match)
panyaforge install claude codex
panyaforge install desktop

# 4. Register under a custom MCP server name tag (default: "panyaforge")
panyaforge install --tag panyaforge

# 5. Print copy-paste snippets for all 12 AI clients (default HTTP port: 7860)
panyaforge mcp-config
panyaforge mcp-config --client antigravity
panyaforge mcp-config --port 7860 --json

# 6. Read-only check of detected clients, hardware, and store status
panyaforge doctor
```

### Complete 12-Client Connection Matrix

Verified against `generate_mcp_client_configs` and the installers in `src/install.rs`:

| # | `client_id` | Client Name | Default Transport & Streamable HTTP Support | Format | Config Path / Registration Target | Setup Method |
|---|---|---|---|---|---|---|
| 1 | `claude_desktop` | **Claude Desktop** | `stdio` (`panyaforge mcp`) | `json` (`mcpServers`) | macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`<br>Windows: `%APPDATA%\Claude\claude_desktop_config.json`<br>Linux: `~/.config/Claude/claude_desktop_config.json` | Auto: `panyaforge install` |
| 2 | `claude_code` | **Claude Code** | `stdio` **or** Streamable HTTP (`--transport http http://127.0.0.1:7860/mcp`) | `cli` (`~/.claude.json`) | `claude mcp add --scope user panyaforge -- <bin> mcp` | Auto: `panyaforge install` |
| 3 | `codex` | **OpenAI Codex CLI** | `stdio` (`panyaforge mcp`) | `toml` (`[mcp_servers.panyaforge]`) | `~/.codex/config.toml` | Auto: `panyaforge install` (`codex mcp add`) |
| 4 | `cursor` | **Cursor** | `stdio` (`panyaforge mcp`) | `json` (`mcpServers`) | `~/.cursor/mcp.json` (global) or `.cursor/mcp.json` (workspace) | Auto: `panyaforge install --all-clients` |
| 5 | `windsurf` | **Windsurf** | `stdio` (`panyaforge mcp`) | `json` (`mcpServers`) | `~/.codeium/windsurf/mcp_config.json` | Auto: `panyaforge install --all-clients` |
| 6 | `antigravity` | **Google Antigravity** | `streamable_http` (`serverUrl`: `http://127.0.0.1:7860/mcp`) **and** `stdio` (`panyaforge`) | `json` (`mcpServers`) | `~/.gemini/antigravity/mcp_config.json` | Snippet: `panyaforge mcp-config --client antigravity` |
| 7 | `cline` | **Cline** | `stdio` (`panyaforge mcp`) | `json` (`mcpServers` + `disabled`, `autoApprove`) | `cline_mcp_settings.json` *(VS Code Cline -> MCP Servers -> Configure MCP Servers)* | Snippet: `panyaforge mcp-config --client cline` |
| 8 | `roo_code` | **Roo Code** | `stdio` (`panyaforge mcp`) | `json` (`mcpServers` + `disabled`, `alwaysAllow`) | `mcp_settings.json` *(VS Code Roo Code -> MCP Servers -> Edit Global MCP)* | Snippet: `panyaforge mcp-config --client roo` |
| 9 | `zed` | **Zed** | `stdio` (`panyaforge mcp`) | `json` (`context_servers`) | `~/.config/zed/settings.json` | Auto: `panyaforge install --all-clients` |
| 10 | `vscode_copilot` | **VS Code Copilot** | `stdio` (`panyaforge mcp`) | `json` (`servers`) | `.vscode/mcp.json` (workspace) or User `mcp.json` | Snippet: `panyaforge mcp-config --client vscode` |
| 11 | `gemini_cli` | **Gemini CLI** | `stdio` (`panyaforge mcp`) | `json` (`mcpServers`) | `~/.gemini/settings.json` (via `gemini mcp add -s user`) | Auto: `panyaforge install` |
| 12 | `opencode` | **OpenCode** | `stdio` (`"type": "local"`, `["<bin>", "mcp"]`) | `json` (`mcp`) | `opencode.json` (project) or `~/.config/opencode/opencode.json` (global) | Auto: `panyaforge install --all-clients` |

### Representative Client Configuration Snippets

**Standard `mcpServers` JSON (Claude Desktop, Cursor, Windsurf, Gemini CLI):**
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

**Google Antigravity (`~/.gemini/antigravity/mcp_config.json` — Stdio + Streamable HTTP):**
```json
{
  "mcpServers": {
    "panyaforge": {
      "command": "/absolute/path/to/panyaforge",
      "args": ["mcp"]
    },
    "panyaforge-http": {
      "serverUrl": "http://127.0.0.1:7860/mcp"
    }
  }
}
```

**Claude Code (Stdio or Streamable HTTP):**
```bash
# Stdio (auto-starts local MCP binary)
claude mcp add panyaforge -- /absolute/path/to/panyaforge mcp

# Streamable HTTP (while `panyaforge serve` is running)
claude mcp add --transport http panyaforge http://127.0.0.1:7860/mcp
```

**OpenAI Codex CLI (`~/.codex/config.toml`):**
```toml
[mcp_servers.panyaforge]
command = "/absolute/path/to/panyaforge"
args = ["mcp"]
```

**Zed (`~/.config/zed/settings.json`) / VS Code Copilot (`.vscode/mcp.json`) / OpenCode (`opencode.json`):**
```json
// Zed (~/.config/zed/settings.json)
{
  "context_servers": {
    "panyaforge": {
      "source": "custom",
      "command": "/absolute/path/to/panyaforge",
      "args": ["mcp"],
      "env": {}
    }
  }
}
```
```json
// VS Code Copilot (.vscode/mcp.json)
{
  "servers": {
    "panyaforge": {
      "type": "stdio",
      "command": "/absolute/path/to/panyaforge",
      "args": ["mcp"]
    }
  }
}
```
```json
// OpenCode (opencode.json or ~/.config/opencode/opencode.json)
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "panyaforge": {
      "type": "local",
      "command": ["/absolute/path/to/panyaforge", "mcp"],
      "enabled": true
    }
  }
}
```

### Safe Atomic `.bak` Install Guarantees

Every file-based installer in `src/install.rs` (Claude Desktop, Cursor, Windsurf, Zed, OpenCode, and `install_codex_mcp_in_home`) enforces strict safety invariants:

1. **Never creates missing client directories:** If a client's config directory (e.g., `~/.cursor`, `~/.codeium/windsurf`, `~/.config/zed`, `~/.config/opencode`) does not exist, that client is cleanly skipped.
2. **Symlink & path-escape protection:** Rejects dangling symlinks, symlinks resolving outside the config directory, non-regular files (directories/FIFOs), and symlinks at the `.bak` backup path.
3. **Corrupt-config protection:** If an existing config has invalid UTF-8, invalid JSON/TOML, or a non-object root/section, PanyaForge aborts without writing a `.bak` or modifying the original file.
4. **Automatic `.bak` backup + atomic temp-rename:** Before updating an existing valid file, PanyaForge atomically writes `<filename>.bak` (preserving permissions), then writes the merged config to a unique `.tmp` file in the same directory, calls `sync_all()`, restores file permissions, and atomically `fs::rename`s it into place (removing the `.tmp` on any failure). Unrelated keys, sibling MCP servers, and TOML comments are preserved intact.
5. **Input validation:** Binary paths and server tags reject NUL bytes, newlines, and control characters (and path separators for `--tag`). CLI installs (`claude`, `codex`, `gemini`) enforce a 120-second timeout per command.

---

## 3. Dual Transport: Stdio & Streamable HTTP / โหมดการเชื่อมต่อทั้ง 2 รูปแบบ

> **สรุปภาษาไทย:** PanyaForge รองรับทั้ง **Stdio (`panyaforge mcp`)** สำหรับให้ไคลเอนต์เปิดโปรเซสตรงแบบไม่ต้องรันเซิร์ฟเวอร์ค้างไว้ และ **Streamable HTTP (`panyaforge serve` ที่ `/mcp` + `/mcp/info`)** สำหรับเชื่อมต่อหลายไคลเอนต์พร้อมกันผ่าน HTTP + SSE พร้อมระบบป้องกัน Origin เฉพาะ localhost และจำกัดเซสชันอัตโนมัติ

### 3.1 Stdio Transport (`panyaforge mcp`)

- **Framing & Clean `stdout`:** Pure-Rust newline-delimited JSON-RPC 2.0 over `stdin`/`stdout`. Every reply is serialized as compact single-line JSON and flushed immediately; stdout is strictly reserved for JSON-RPC frames.
- **Protocol Version:** Echoes the client's requested `protocolVersion` during `initialize`, defaulting to `2025-06-18`.
- **Advertised Capabilities:** `tools: {}`, `resources: { subscribe: false, listChanged: false }`, `prompts: { listChanged: false }`, with `serverInfo: { name: "panyaforge", version: "<CARGO_PKG_VERSION>" }`.
- **Supported JSON-RPC Methods:** `initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list`, `resources/read`, `prompts/list`, `prompts/get`.
- **Resilience & Error Codes:** Notifications (messages without `id`) and malformed JSON lines are safely ignored. Standard error codes: `-32601` (method/tool not found), `-32602` (invalid params or runtime error).
- **Headless / CI Mode:** Set `PANYAFORGE_NO_OPEN=1` (or legacy `DATA_FACTORY_NO_OPEN=1`) to suppress automatic browser dashboard opens.

```bash
# Quick stdio smoke test
printf '%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  | PANYAFORGE_NO_OPEN=1 panyaforge mcp
```

### 3.2 Streamable HTTP Transport (`panyaforge serve`)

Start the local web UI + Streamable HTTP MCP server (default port `7860`):

```bash
panyaforge serve --port 7860 --no-open
```

Mounted over Axum 0.7 (`src/mcp_http.rs`), compatible with MCP **`2025-03-26`** and **`2024-11-05`**:

| Endpoint | Method | Behavior & Details |
|---|---|---|
| `/mcp` | `POST` | Handles single or batch JSON-RPC 2.0 requests (up to **`32`** requests per batch, max request body **`2 MiB`** / `2,097,152` bytes) on Tokio's blocking pool (`spawn_blocking`) with non-interactive dashboard handling. Returns `application/json` by default, or `text/event-stream` (`event: message`) when `Accept` prefers `text/event-stream` over `application/json`. Returns `202 Accepted` for notifications-only / client responses. Also supports standard `logging/setLevel` (`debug`, `info`, `notice`, `warning`, `error`, `critical`, `alert`, `emergency`). Issues a UUID v4 `Mcp-Session-Id` header on `initialize`. |
| `/mcp` | `GET` | Opens an SSE (`text/event-stream`) notification stream. Immediately sends `event: endpoint` (`/mcp`) and `event: ready` (with `protocolVersion` and `sessionId`), streams live broadcast `event: message` payloads (broadcast capacity `128`), and emits periodic `keep-alive` comments every **`15s`**. |
| `/mcp` | `DELETE` | Terminates the session identified by `Mcp-Session-Id` (`204 No Content` when removed, `404 Not Found` if missing/unknown, `400 Bad Request` on invalid header syntax). |
| `/mcp` | `OPTIONS` | CORS preflight (`204 No Content`) for validated localhost origins (`Allow-Methods: GET, POST, DELETE, OPTIONS`; `Allow-Headers: Content-Type, Accept, Mcp-Session-Id, MCP-Protocol-Version`; `Expose-Headers: Mcp-Session-Id, MCP-Protocol-Version`). |
| `/mcp/info` | `GET` | Live JSON discovery metadata & operational telemetry: `server`, `version`, `endpoint`, `transports` (`["streamable-http", "sse"]`), `supportedProtocolVersions` (`["2025-03-26", "2024-11-05"]`), `activeSessions`, `toolsCount` (`62`), `resourcesCount` (`31`), `promptsCount` (`19`), `auth_required`, `hippo_v5_dual_graph` (`true`), `prospective_prefetch` (`true`), `metrics` (`totalRequests`, `totalToolCalls`, `totalResourceReads`, `totalPromptGets`, `totalErrors`), and `capabilities` (`tools`, `resources`, `prompts`, `second_brain`, `hybrid_rag`, `graphrag`, `data_factory`, `scoped_guest_tokens`). |

#### Security Guards & Session Lifecycle Caps

- **Localhost `Origin` Guard (Anti-DNS-Rebinding / Anti-CSRF):** Requests without an `Origin` header (standard CLI/desktop MCP clients) are permitted. When `Origin` is present, it must be a single valid `http://` or `https://` localhost origin with no control characters; any other origin or duplicate `Origin` header is rejected with **`403 Forbidden`**.
- **Strict Header Validation:** `Mcp-Session-Id` must be a single header of `1..=128` ASCII alphanumeric, `-`, or `_` characters. `MCP-Protocol-Version` must be `<= 128` ASCII graphic characters (defaults to `2025-03-26`).
- **Session LRU & Idle TTL Caps:** Up to **`256` concurrent sessions** (`MAX_SESSIONS = 256`) with a **`24-hour` idle TTL** (`SESSION_IDLE_TTL = 86,400s`). When full, expired sessions are purged first and then the least-recently-used session `(last_seen, last_seq)` is evicted. Requests referencing an expired or terminated `Mcp-Session-Id` receive **`404 Not Found`** (unless sending a fresh `initialize`).

```bash
# Inspect live discovery & telemetry
curl -s http://127.0.0.1:7860/mcp/info | jq .

# Initialize an HTTP MCP session and capture Mcp-Session-Id
curl -i -s -X POST http://127.0.0.1:7860/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}'
```

---

## 4. Foundational Catalog: Core & Second Brain MCP Tools (36 of 60) / รายการเครื่องมือ MCP พื้นฐาน (36 จาก 60 ตัว)

> **สรุปภาษาไทย:** PanyaForge v5 เปิดให้เรียกใช้เครื่องมือ MCP ทั้งหมด **62 เครื่องมือ** แบ่งเป็น **12 เครื่องมือหลัก** (Data Factory, HuggingFace, Fine-Tuning & Deployment รวมถึงชื่อเดิม `factory_*` 3 ตัว), **24 เครื่องมือ Second Brain พื้นฐาน** ด้านล่าง, **24 เครื่องมือขั้นสูง / Beyond-Paper** ใน [Section 8](#8-phases-2538-beyond-paper-mcp-reference--ส่วนขยาย-beyond-paper-เฟส-2538) และ **2 เครื่องมือ Neuro-Hippocampal & Prospective (v5)** (`panyaforge_hippo_graph`, `panyaforge_prospective_prefetch`) ใน [Section 8.1](#81-new--enriched-beyond-paper-mcp-tools) และ [Section 9](#9-panyaforge-v5-extensions-hippo-dual-graph-prospective-prefetch--openai-proxy-models-phases-4148--ส่วนขยาย-panyaforge-v5) โดยเครื่องมือกลุ่ม Second Brain ทั้ง **50 ตัว** คืนทั้ง `content` (ข้อความ) และ `structuredContent` (JSON) พร้อมคัดกรองความลับอัตโนมัติและบังคับขอบเขตโทเคนแขกแบบ fail-closed

### 4.1 Core Data Factory, HuggingFace, Fine-Tuning & Deployment (12 Tools)

Verified verbatim from `tools_list()` in `src/mcp.rs`:

| # | Tool Name | Required Args | Optional Args & Key Enums / Defaults | Purpose (EN / TH) |
|---|---|---|---|---|
| 1 | `panyaforge_log` | `source`, `prompt`, `response` | `model` | Save a prompt/response turn with automatic secret redaction. *(บันทึกบทสนทนาพร้อมคัดกรองความลับอัตโนมัติ)* |
| 2 | `factory_log` | `source`, `prompt`, `response` | `model` | Legacy alias for `panyaforge_log`. *(ชื่อเดิมของ `panyaforge_log`)* |
| 3 | `panyaforge_search` | `query` | `limit` (default `20`), `source` | Full-text Thai & English search across all stored AI conversations. *(ค้นหาบทสนทนาเก่าทั้งหมด รองรับไทย/อังกฤษ)* |
| 4 | `factory_search` | `query` | `limit` (default `20`), `source` | Legacy alias for `panyaforge_search`. *(ชื่อเดิมของ `panyaforge_search`)* |
| 5 | `panyaforge_show` | — | — | Refresh and open the PanyaForge dashboard in the browser. *(รีเฟรชและเปิดหน้าแดชบอร์ด)* |
| 6 | `factory_show` | — | — | Legacy alias for `panyaforge_show`. *(ชื่อเดิมของ `panyaforge_show`)* |
| 7 | `panyaforge_status` | — | — | Return store totals, dataset profile stats, detected hardware info, and ready model recommendations. *(ดูสถานะคลังข้อมูล ฮาร์ดแวร์ และคำแนะนำโมเดล)* |
| 8 | `panyaforge_preprocess` | — | `dedup_exact`, `dedup_near`, `near_threshold`, `min_chars`, `max_chars`, `min_quality_score`, `normalize_unicode`, `normalize_thai`, `strip_harness`, `redact_secrets`, `scrub_pii`, `drop_refusals`, `max_repetition_ratio`, `language_filter` (`all`/`th`/`en`/`mixed`/`code`), `chunk_max_tokens`, `train_ratio`, `val_ratio`, `test_ratio`, `seed` | Run the pure-Rust preprocessing pipeline (dedup, Thai/Unicode normalization, secret/PII scrubbing, quality filtering, leakage-free splits) and return report JSON. *(คลีน ลบซ้ำ ปรับมาตรฐานภาษาไทย และแบ่งชุดข้อมูล)* |
| 9 | `panyaforge_export` | `paradigm` | `backend`, `method`, `base_model` | Export fine-tuning datasets & training configs for 15 paradigms (`sft_chatml`, `sft_sharegpt`, `sft_alpaca`, `sft_completions`, `dpo`, `orpo`, `simpo`, `kto`, `grpo`, `cpt`, `tool_calling`, `router`, `embeddings`, `vision_ocr`, `speech_asr`), 9 backends (`mlx`, `trl`, `unsloth`, `llama_factory`, `axolotl`, `torchtune`, `verl`, `deepspeed`, `ms_swift`), and 4 methods (`qlora`, `lora`, `dora`, `full`). *(ส่งออกชุดข้อมูลและสคริปต์เทรนครบ 15 รูปแบบ)* |
| 10 | `panyaforge_deploy_plan` | `engine`, `model_path` | `gpu_profile`, `quantization`, `adapter_path`, `served_model_name`, `host`, `port`, `max_model_len`, `tensor_parallel`, `save_files` (default `false`) | Generate quantization, serving, Docker, and OpenAI-compatible plans for 9 engines (`vllm`, `sglang`, `tensorrt_llm`, `mlx`, `llama_cpp`, `ollama`, `exllama_v2`, `onnx_genai`, `openvino`). *(สร้างแผนควอนไทซ์และเซิร์ฟโมเดลครบ 9 เอนจิน)* |
| 11 | `panyaforge_hf_catalog` | — | `engine` (9 engines above), `query` | List curated Thai & Global HuggingFace models with optional engine/substring filter, enriched with local download status. *(ดูรายการโมเดลแนะนำพร้อมสถานะดาวน์โหลดในเครื่อง)* |
| 12 | `panyaforge_local_models` | — | — | List all locally downloaded models across PanyaForge storage, legacy `~/.data-factory/mlx-models`, and HuggingFace cache with detected formats and sizes. *(รายการโมเดลที่ดาวน์โหลดไว้ในเครื่องทั้งหมด)* |

### 4.2 Universal Second Brain, Hybrid RAG, GraphRAG & Bridge (24 Tools)

Verified verbatim from `brain_tool_definitions()` in `src/mcp_brain.rs`:

#### Explicit Memory & Second Brain Corpus (9 Tools)

| # | Tool Name | Required Args | Optional Args & Defaults / Limits | Purpose (EN / TH) |
|---|---|---|---|---|
| 13 | `panyaforge_brain_remember` | `content` | `title`, `kind` (8 `MemoryKind`s, default `semantic`), `namespace` (default `default`), `tags`, `source_agent`, `source_ref`, `importance` (`0.0..=1.0`, default `0.7`), `pinned` (default `false`), `ttl_days` (`1..=3650`), `supersedes`, `metadata` | Write an explicit memory with automatic secret redaction and SHA-256 deduplication per namespace. *(บันทึกความทรงจำลงคลังพร้อมคัดกรองความลับและกันซ้ำ)* |
| 14 | `panyaforge_brain_remember_batch` | `items` (`1..=100` objects, each requiring `content`) | Same per-item fields as `panyaforge_brain_remember` | Atomically write up to 100 explicit memories in a single disk write with validation, redaction, and SHA-256 dedup. *(บันทึกความทรงจำแบบกลุ่มสูงสุด 100 รายการในครั้งเดียว)* |
| 15 | `panyaforge_brain_recall` | — | `query`, `namespace`, `kind`, `tags`, `source_agent`, `pinned_only` (default `false`), `top_k` (`1..=50`, default `10`), `include_expired` (default `false`) | Recall explicit memories using Thai+English lexical matching, importance weighting, pinned boost, and recency decay. Omit `query` to list top memories. *(ดึงความทรงจำที่เกี่ยวข้องแบบรองรับไทย+อังกฤษ)* |
| 16 | `panyaforge_brain_forget` | `id` | — | Delete an explicit memory by exact ID and sync removal from corpus/RAG indexes. *(ลบความทรงจำตาม ID)* |
| 17 | `panyaforge_brain_update` | `id` | `content`, `title`, `kind`, `namespace`, `tags`, `importance` (`0.0..=1.0`), `pinned` | Partially update an existing memory in place with automatic redaction and real-time corpus/RAG sync. *(แก้ไขความทรงจำเดิมแบบเจาะจงฟิลด์พร้อมซิงก์ดัชนีทันที)* |
| 18 | `panyaforge_brain_ingest` | — | `namespace` (default `default`), `include_sessions` (`true`), `include_memories` (`true`), `include_ocr_asr` (`true`), `paths` (max `32`), `max_files` (`1..=50000`, default `2000`), `max_file_bytes` (`1024..=52428800`, default `2097152`), `redact_pii` (`true`), `force_reindex` (`false`), `auto_index_rag` (`true`), `auto_build_graph` (`true`) | Ingest AI sessions, memories, OCR/ASR records, and local folders/Obsidian vaults/codebases, with automatic RAG indexing and Knowledge Graph build enabled by default. *(นำเข้าข้อมูลจากทุกแหล่งและสร้างดัชนี RAG + Graph อัตโนมัติ)* |
| 19 | `panyaforge_brain_timeline` | — | `namespace`, `limit` (`1..=200`, default `30`) | Return a newest-first chronological timeline of recent cross-AI memories and ingested documents. *(ดูไทม์ไลน์ความทรงจำและเอกสารล่าสุด)* |
| 20 | `panyaforge_brain_overview` | — | — | Return full Second Brain, Hybrid RAG, and Knowledge Graph stats, namespaces, connected AI sources, and build timestamps. *(ดูภาพรวมสถิติ Second Brain, RAG และ Graph)* |
| 21 | `panyaforge_brain_conflicts` | — | `namespace`, `threshold` (`0.25..=0.99`, default `0.55`) | Detect near-duplicate and potentially contradictory active memories within the same namespace. *(ตรวจจับความทรงจำที่ใกล้ซ้ำหรือขัดแย้งกัน)* |

#### Hybrid RAG Retrieval & Context Packing (4 Tools)

| # | Tool Name | Required Args | Optional Args & Defaults / Limits | Purpose (EN / TH) |
|---|---|---|---|---|
| 22 | `panyaforge_rag_index` | — | — | Build or rebuild the Hybrid BM25F + Vector RAG index from all ingested Second Brain chunks and return stats. *(สร้างหรือรีบิลด์ดัชนี Hybrid RAG)* |
| 23 | `panyaforge_rag_query` | `query` | `mode` (`bm25`/`vector`/`hybrid`, default `hybrid`), `top_k` (`1..=50`, default `10`), `namespace`, `source`, `kind` (10 `BrainDocKind`s), `tags`, `after`, `before`, `alpha` (`0.0..=1.0`, default `0.5`), `mmr_lambda` (`0.0..=1.0`, default `0.75`), `recency_boost` (`true`), `max_context_tokens` (`128..=32000`, default `2048`) | Query Hybrid RAG with metadata/date filters, returning ranked hits and token-budgeted cited context. *(ค้นหาข้อมูลแบบ Hybrid RAG พร้อมตัวกรองและอ้างอิง)* |
| 24 | `panyaforge_rag_pack` | `query` | `max_context_tokens` (`128..=32000`, default `2048`), `top_k` (`1..=50`, default `10`), `mode` (`bm25`/`vector`/`hybrid`, default `hybrid`), `include_graph` (`true`), `graph_mode` (`local`/`global`/`hybrid`/`drift`, default `hybrid`), `max_hops` (`1..=4`, default `2`), `namespace`, `source`, `kind`, `tags` | Pack optimal token-budgeted cited context combining Hybrid RAG + optional GraphRAG synthesis, plus an injection-safe `<panyaforge_second_brain_context>` `mcp_xml` block. *(แพ็กบริบทพร้อมอ้างอิงในงบโทเคนและบล็อก XML ป้องกัน prompt injection)* |
| 25 | `panyaforge_rag_similar` | `chunk_id` | `top_k` (`1..=50`, default `5`), `min_similarity` (`0.0..=1.0`, default `0.1`) | Find semantically similar chunks and related notes (semantic backlinks) for a reference chunk ID. *(ค้นหาเนื้อหาหรือโน้ตที่คล้ายกันเชิงความหมาย)* |

#### Knowledge Graph & GraphRAG (6 Tools)

| # | Tool Name | Required Args | Optional Args & Defaults / Limits | Purpose (EN / TH) |
|---|---|---|---|---|
| 26 | `panyaforge_graph_build` | — | — | Build or rebuild the Knowledge Graph (entities, directed relations, claims, PageRank, and detected communities). *(สร้าง Knowledge Graph และแบ่งกลุ่มหัวข้อ)* |
| 27 | `panyaforge_graph_query` | `query` | `mode` (`local`/`global`/`hybrid`/`drift`, default `hybrid`), `top_k` (`1..=50`, default `10`), `max_hops` (`1..=4`, default `2`), `namespace`, `max_context_tokens` (`128..=32000`, default `2048`) | Run GraphRAG returning matched entities, subgraph edges, communities, claims, bilingual EN/TH synthesis, and packed cited context. *(ค้นหาและเชื่อมโยงความรู้แบบ GraphRAG หลายขั้น)* |
| 28 | `panyaforge_graph_neighbors` | `entity` | `max_hops` (`1..=4`, default `2`), `max_nodes` (`1..=200`, default `30`) | Inspect the k-hop Knowledge Graph neighborhood (entities and connecting edges) around an entity name, alias, or ID. *(สำรวจโหนดและเส้นเชื่อมรอบเอนทิตีที่สนใจ)* |
| 29 | `panyaforge_graph_path` | `from`, `to` | `max_hops` (`1..=4`, default `4`) | Find and explain (in English and Thai) the shortest multi-hop Knowledge Graph path between entity A and entity B. *(หาเส้นทางเชื่อมโยงสั้นที่สุดระหว่างสองเอนทิตีพร้อมคำอธิบาย EN/TH)* |
| 30 | `panyaforge_graph_communities` | — | `limit` (`1..=100`, default `20`) | List top-ranked Knowledge Graph communities with English/Thai summaries, key entities, relations, and findings. *(แสดงกลุ่มหัวข้อหลักในกราฟความรู้พร้อมสรุป EN/TH)* |
| 31 | `panyaforge_graph_bridges` | — | `limit` (`1..=50`, default `10`), `seed_query` | Identify structural bridge entities connecting distinct communities and optionally extract multi-hop reasoning chains from `seed_query`. *(หาเอนทิตีสะพานเชื่อมกลุ่มความรู้และสายเหตุผลหลายขั้น)* |

#### Brain-to-Factory Bridge & Unified Search (5 Tools)

| # | Tool Name | Required Args | Optional Args & Defaults / Limits | Purpose (EN / TH) |
|---|---|---|---|---|
| 32 | `panyaforge_bridge_export_dataset` | — | `format` (`rag_sft`/`graph_sft`/`embedding_triplets`/`rag_dpo`/`memory_sft`, default `rag_sft`), `namespace`, `max_examples` (`1..=10000`, default `500`), `val_ratio` (`0.0..=0.5`, default `0.1`), `include_abstention_negatives` (`true`), `output_dir` | Synthesize fine-tuning JSONL (`train.jsonl` + `val.jsonl`) directly from the Second Brain in 5 specialized formats. *(สังเคราะห์ชุดข้อมูลเทรนโมเดลจาก Second Brain 5 รูปแบบ)* |
| 33 | `panyaforge_bridge_export_mcp_sft` | — | `namespace`, `max_examples` (`1..=2000`, default `300`), `output_dir` | Synthesize a validated agentic MCP tool-calling fine-tuning dataset teaching local LLMs when and how to invoke PanyaForge MCP tools. *(สร้างชุดข้อมูลฝึกโมเดลให้เรียกใช้เครื่องมือ MCP ของ PanyaForge ได้เอง)* |
| 34 | `panyaforge_bridge_eval` | — | `mode` (`bm25`/`vector`/`hybrid`/`graph_local`/`graph_global`/`graph_hybrid`, default `hybrid`), `top_k` (`1..=50`, default `5`), `max_cases` (`1..=100`, default `15`), `cases` (max `100`) | Evaluate retrieval & grounding metrics (`Recall@k`, `Precision@k`, `MRR`, `NDCG@k`, Faithfulness, Answer Relevance, Citation Accuracy, Graph Entity Coverage) via custom or zero-label self-eval cases. *(ประเมินคุณภาพ RAG/GraphRAG แบบครบตัวชี้วัด)* |
| 35 | `panyaforge_bridge_compare_modes` | — | `top_k` (`1..=50`, default `5`), `max_cases` (`1..=30`, default `12`) | Benchmark all 6 retrieval modes on the same self-eval suite, rank by composite score, and run bilingual diagnostics on the winning mode. *(เปรียบเทียบประสิทธิภาพทั้ง 6 โหมดค้นหาพร้อมจัดอันดับ)* |
| 36 | `panyaforge_unified_search` | `query` | `limit` (`1..=50`, default `10`) | Search classic AI conversation sessions, Second Brain explicit memories, and Hybrid RAG chunks in one unified redacted call. *(ค้นหาครั้งเดียวครบทั้งประวัติแชท ความทรงจำ และ Hybrid RAG)* |

> **Supported `BrainDocKind` values (for `kind` filters in `panyaforge_rag_query` / `panyaforge_rag_pack`):**  
> `memory`, `session`, `markdown`, `obsidian_note`, `code_file`, `ocr_note`, `asr_transcript`, `plain_text`, `json_data`, `html_page`.

---

## 5. Foundational Static Resources (12 of 27) + 5 URI Templates (`panyaforge://`) / รีซอร์สพื้นฐานแบบอ่านตรง (12 จาก 27)

> **สรุปภาษาไทย:** นอกจากเครื่องมือ (Tools) แล้ว ผู้ช่วย AI สามารถแนบหรืออ่านสถานะสดจาก Second Brain ได้โดยตรงผ่าน `resources/list`, `resources/templates/list` และ `resources/read` ภายใต้สคีม `panyaforge://` รวม **31 Static Resources** และ **5 URI Templates** (12 รีซอร์สพื้นฐานด้านล่าง + 15 รีซอร์สขั้นสูง/Beyond-Paper + 4 รีซอร์ส PanyaForge v5 ใน [Section 8.2](#82-beyond-paper-static-resources-27-static-resources--5-uri-templates-total) และ [Section 9.2](#92-panyaforge-v5-static-resources--enriched-prompts))

### 5.1 Foundational Static Resources (12 of 27 in `resources/list`)

Verified verbatim from `resources_list()` in `src/mcp_resources.rs`:

| # | URI | Name | MIME Type | Contents (EN / TH) |
|---|---|---|---|---|
| 1 | `panyaforge://brain/overview` | Second Brain Overview | `application/json` | Live Second Brain, RAG & GraphRAG overview *(ภาพรวมสถานะสดของ Second Brain, RAG และ GraphRAG)* |
| 2 | `panyaforge://brain/profile` | User Profile & Insights | `application/json` | User profile & skill/workflow insights *(โปรไฟล์ผู้ใช้และอินไซต์การทำงาน)* |
| 3 | `panyaforge://brain/recent` | Recent Second Brain Timeline | `application/json` | Latest 30 cross-AI memories & ingested documents timeline *(ไทม์ไลน์ล่าสุด 30 รายการ)* |
| 4 | `panyaforge://brain/graph/summary` | Knowledge Graph Summary | `application/json` | Top 25 Knowledge Graph hub entities & top 20 community reports *(สรุปเอนทิตีศูนย์กลางและรายงานกลุ่มความรู้)* |
| 5 | `panyaforge://brain/graph/mermaid` | Knowledge Graph Mermaid Diagram | `text/plain` | Mermaid diagram of top Knowledge Graph entities & relations (up to 40 nodes) *(แผนภาพ Mermaid ของกราฟความรู้)* |
| 6 | `panyaforge://brain/graph/health` | Knowledge Graph Health Metrics | `application/json` | Modularity, connected components, top hubs & bridges, and entity type breakdown *(ตัวชี้วัดสุขภาพของ Knowledge Graph)* |
| 7 | `panyaforge://brain/graph/bridges` | Knowledge Graph Bridge Entities | `application/json` | Top 20 cross-community bridge entities connecting distinct communities *(20 เอนทิตีสะพานเชื่อมข้ามกลุ่ม)* |
| 8 | `panyaforge://brain/memories` | Active Explicit Memories | `application/json` | All active explicit memories across namespaces (capped at 200 per read) *(ความทรงจำที่ใช้งานอยู่ทั้งหมด)* |
| 9 | `panyaforge://brain/memories/markdown` | Memory Vault Markdown Export | `text/markdown` | Full active memory vault rendered as clean YAML-frontmatter Markdown *(ส่งออกคลังความทรงจำเป็น Markdown พร้อม YAML frontmatter)* |
| 10 | `panyaforge://brain/memory-stats` | Memory Vault Statistics | `application/json` | Per-namespace active, pinned, superseded, and expired counts + breakdown by `MemoryKind` *(สถิติความทรงจำแยกตาม namespace และประเภท)* |
| 11 | `panyaforge://brain/conflicts` | Memory Vault Conflicts | `application/json` | Near-duplicate & potentially contradictory active memories (threshold `0.55`, up to 100) *(รายการความทรงจำที่ซ้ำหรืออาจขัดแย้งกัน)* |
| 12 | `panyaforge://brain/readiness` | Second Brain Training & MCP Readiness | `application/json` | Readiness across `rag_sft`, `graph_sft`, `embedding_triplets`, `memory_sft`, and `mcp_hub` *(ความพร้อมสำหรับการเทรนโมเดลและ MCP Hub)* |

### 5.2 5 Dynamic URI Templates (`resources/templates/list`)

Verified verbatim from `resource_templates_list()` in `src/mcp_resources.rs`:

| # | URI Template | Name | MIME Type | Description (EN / TH) |
|---|---|---|---|---|
| 1 | `panyaforge://brain/memories/{namespace}` | Memories by Namespace | `application/json` | Active explicit memories in a specific namespace *(ความทรงจำทั้งหมดใน namespace ที่ระบุ)* |
| 2 | `panyaforge://brain/entity/{key}` | Knowledge Graph Entity | `application/json` | 2-hop entity neighborhood (up to 30 nodes), edges (up to 150), and linked claims (up to 100) *(รายละเอียดเอนทิตี เส้นเชื่อม และข้อเท็จจริงรอบข้าง)* |
| 3 | `panyaforge://brain/document/{id}` | Second Brain Document | `application/json` | Full Second Brain document by ID (content bounded to 200 KiB) *(เอกสารฉบับเต็มใน Second Brain ตาม ID)* |
| 4 | `panyaforge://brain/community/{id}` | Knowledge Graph Community Report | `application/json` | Specific Knowledge Graph community report by numeric ID (up to 500 entity IDs) *(รายงานกลุ่มความรู้ตามหมายเลข ID)* |
| 5 | `panyaforge://brain/similar/{chunk_id}` | Semantically Similar Chunks | `application/json` | Semantic backlinks — top 8 similar Second Brain chunks (`min_similarity: 0.05`) for a chunk ID *(ลิงก์ย้อนกลับเชิงความหมาย 8 ชิ้นที่คล้ายที่สุด)* |

### Resource Safety & Size Bounds

- **URI Validation:** Maximum `2,048` bytes; rejects empty URIs, control characters, backslashes (`\`), path traversal segments, and multi-round nested percent-encoding attacks (up to 4 decode rounds).
- **Redaction & Payload Caps:** Every JSON resource recursively runs secret redaction (`redact_json_value`), error messages are redacted, and output payloads are strictly bounded to **`256 KiB`** (`MAX_RESOURCE_TEXT_BYTES`) with UTF-8-safe truncation.

---

## 6. Foundational Bilingual MCP Prompts (8 of 19) / พรอมต์พร้อมใช้ 2 ภาษาพื้นฐาน (8 จาก 19 ชุด)

> **สรุปภาษาไทย:** PanyaForge มีพรอมต์สำเร็จรูป **19 ชุด** (`prompts/list`, `prompts/get`) ที่ดึงข้อมูลจริงจาก Second Brain, Hybrid RAG, Knowledge Graph, Code Impact, Flywheel และฮาร์ดแวร์เครื่องมาประกอบให้อัตโนมัติ รองรับทั้งภาษาอังกฤษ (`en`) และภาษาไทย (`th`) (8 พรอมต์พื้นฐานด้านล่าง + 11 พรอมต์ขั้นสูง/Beyond-Paper ใน [Section 8.3](#83-beyond-paper-bilingual-prompts-19-prompts-total))

Verified verbatim from `prompts_list()` in `src/mcp_prompts.rs`:

| # | Prompt Name | Arguments (`*` = required) | What It Pre-Hydrates (EN / TH) |
|---|---|---|---|
| 1 | `second-brain-briefing` | `namespace`, `topic`, `lang` (`en`/`th`, default `en`) | Second Brain overview, up to 12 pinned memories, topic recall hits, latest 10 timeline entries, and top 5 GraphRAG community themes. *(บรีฟภาพรวมสมองที่สอง ความทรงจำปักหมุด ไทม์ไลน์ และธีมหลัก)* |
| 2 | `graphrag-deep-dive` | `query*`, `mode` (`local`/`global`/`hybrid`, default `hybrid`), `namespace` | Live local GraphRAG run with matched entities, edges, community reports, claims, cited chunks, **Neuro-Hippocampal dual-graph associative trace**, and **Wave-2 sufficiency enrichment** (read-only, zero disk writes for scoped guests) for multi-hop reasoning. *(เจาะลึกหัวข้อด้วย GraphRAG พร้อมเอนทิตี ความสัมพันธ์ อ้างอิง และสรุปความเพียงพอหลักฐาน Wave-2)* |
| 3 | `rag-grounded-answer` | `query*`, `namespace`, `budget_tokens` (`128..=32768`, default `2048`) | Hybrid RAG (`BM25F + Vector + RRF + MMR`) strict citation-grounded prompt requiring `[1]`, `[2]` citations and abstention when unsupported. *(ตอบคำถามแบบบังคับอ้างอิง `[1]`, `[2]` จากหลักฐานในเครื่องเท่านั้น)* |
| 4 | `finetune-from-brain` | `goal`, `namespace` | Inspects Second Brain corpus, Knowledge Graph stats, and detected host hardware to generate a concrete fine-tuning dataset synthesis & local serving plan. *(วางแผนสังเคราะห์ชุดข้อมูลและเทรนโมเดลให้เหมาะกับฮาร์ดแวร์เครื่อง)* |
| 5 | `project-handoff` | `namespace*` | Cross-AI project handoff briefing: pinned rules/decisions, recent sessions & memories, key graph entities, and open bugs for switching cleanly between Claude, Codex, Cursor, and Antigravity. *(สรุปส่งต่องานข้ามผู้ช่วย AI สำหรับโปรเจกต์ที่ระบุ)* |
| 6 | `daily-second-brain-digest` | `namespace`, `limit` (`1..=50`, default `15`), `lang` (`en`/`th`, default `en`) | Morning/daily digest combining recent timeline entries, active memory statistics, pinned highlights, and top Knowledge Graph communities. *(สรุปรายวันรวมไทม์ไลน์ สถิติความทรงจำ และไฮไลต์สำคัญ)* |
| 7 | `debug-with-brain` | `error*`, `namespace`, `lang` (`en`/`th`, default `en`) | Searches Hybrid RAG, GraphRAG Local, `bug_fix` memories, and related `decision` memories for an error message or stacktrace to assemble instant debugging context. *(ค้นหาเคสแก้บั๊กและการตัดสินใจที่เกี่ยวข้องจาก error/stacktrace ทันที)* |
| 8 | `obsidian-knowledge-synthesis` | `topic*`, `namespace`, `lang` (`en`/`th`, auto-detects Thai when omitted) | Runs Hybrid GraphRAG + Mermaid subgraph export to produce a structured Obsidian Markdown synthesis note with entities, claims, `[1]..[N]` citations, and a Mermaid diagram. *(สังเคราะห์โน้ตความรู้สำหรับ Obsidian พร้อมอ้างอิงและแผนภาพ Mermaid)* |

---

## 7. Explicit Memory Vault & `panyaforge brain` CLI Reference / คลังความทรงจำและคำสั่ง CLI

> **สรุปภาษาไทย:** คลังความทรงจำ (`<store>/brain/memories.jsonl`) เก็บความทรงจำที่คนหรือ AI บันทึกไว้โดยตรง รองรับ **8 ประเภท (`MemoryKind`)**, การแยก **Namespace**, การปักหมุด (**Pinning**), วันหมดอายุ (**TTL**), สายประวัติการแทนที่ (**Supersede Chains**), การตรวจจับความขัดแย้ง (**Conflict Detection**), การส่งออกเป็น **Markdown**, และการสำรอง/กู้คืนแบบผสานข้อมูลที่คัดกรองความลับแล้ว (**Backup / Merge-Restore**)

### 7.1 The 8 `MemoryKind` Categories

Verified from `MemoryKind` in `src/brain/types.rs`:

| `MemoryKind` | Loose Aliases (`parse_loose`) | Intended Use (EN / TH) |
|---|---|---|
| `semantic` *(default)* | *(fallback)* | General facts, definitions, domain knowledge *(ข้อเท็จจริงและความรู้ทั่วไป)* |
| `episodic` | `event`, `session` | Dated events, milestones, session outcomes *(เหตุการณ์ ผลลัพธ์เซสชัน หรือไมล์สโตน)* |
| `procedural` | `howto`, `workflow`, `skill` | Reusable workflows, runbooks, commands, how-to steps *(ขั้นตอนการทำงาน คู่มือ หรือสกิล)* |
| `decision` | `adr`, `choice` | Architectural decisions, ADRs, trade-off choices *(การตัดสินใจทางสถาปัตยกรรมและเหตุผล)* |
| `preference` | `pref`, `style`, `rule` | Coding style, tone, language, tool & user rules *(ความชอบ สไตล์การเขียนโค้ด และกฎการทำงาน)* |
| `project_fact` | `project`, `architecture` | Repo structure, endpoints, module boundaries, invariants *(ข้อเท็จจริงเฉพาะโปรเจกต์และโครงสร้างระบบ)* |
| `bug_fix` | `bug`, `fix`, `postmortem` | Root causes, fixes, gotchas, postmortems *(สาเหตุบั๊ก วิธีแก้ และบทเรียน)* |
| `bookmark` | `link`, `reference` | Key docs, URLs, references, snippets to revisit *(ลิงก์ เอกสาร และแหล่งอ้างอิงสำคัญ)* |

### 7.2 Vault Mechanics: Namespaces, Pinning, TTL, Supersede & Deduplication

- **Storage & Limits:** Persisted atomically in `<store>/brain/memories.jsonl` with UTF-8-safe bounded line reading (corrupted/oversized lines are skipped rather than losing valid records). Max content size is **`64 KiB`**, max **`64`** normalized tags per memory, max **`128`** characters per namespace or tag.
- **SHA-256 Deduplication per Namespace:** Re-remembering identical redacted content in the same namespace (case-insensitive) updates the existing record in place (`updated_at`, merged tags/metadata, optional new title/kind/importance/pin/TTL) instead of creating duplicate entries.
- **Namespaces:** Organize memories cleanly by project or scope (default: `"default"`, e.g. `panyaforge`, `work`, `personal`). Inspect per-namespace stats (`total`, `active`, `pinned`, `superseded`, `expired`, `by_kind`) via `panyaforge://brain/memory-stats`.
- **Pinning & Recall Ranking:**
  - Lexical recall uses Thai+English normalization (stripping zero-width characters `U+200B`/`200C`/`200D`/`FEFF`, Thai n-gram overlap `>= 0.35`, and English token/phrase matching).
  - Unpinned memories decay gently with a **`30-day` half-life** (`RECENCY_HALF_LIFE_DAYS = 30.0`).
  - **Pinned memories (`pinned: true`) never decay** and receive a **`+2.0` score boost** so core rules and architectural decisions always surface first.
  - `importance` (`0.0..=1.0`, default `0.7`) scales lexical scores via `0.7 + 0.6 * importance`. Every recall updates `access_count` and `last_accessed_at`.
- **TTL Expiration:** Setting `ttl_days` (clamped `1..=3650` in MCP) sets an RFC 3339 `expires_at` timestamp. Expired memories are excluded automatically from active lists, recall (unless `include_expired: true`), Markdown export, and conflict scans.
- **Supersede Chains & Audit History:** Pass `supersedes: "<old-mem-id>"` when recording a newer decision or fact. The older memory is automatically hidden from active recall/lists/conflict detection while remaining on disk; `memory_history(paths, id)` walks the `supersedes` chain newest-to-oldest safely (with a cycle-preventing `HashSet`).
- **Real-Time Corpus & Index Sync:** Deleting a memory via `forget_and_sync` (`panyaforge_brain_forget` / `panyaforge brain forget`) immediately removes its record from `memories.jsonl`, its corpus document/chunks (`documents.jsonl`/`chunks.jsonl`), and its persisted BM25 + vector RAG index entries. In-place updates (`panyaforge_brain_update` / `panyaforge brain update`) likewise re-sync immediately.

### 7.3 Conflict Detection, Markdown Export & Portable Backup / Merge-Restore

- **Conflict Detection (`find_potential_conflicts`):**
  - Compares active (non-expired, non-superseded) memories within each namespace using Thai+English token Jaccard similarity (`threshold` clamped to `0.25..=0.99`, CLI/MCP default `0.55`, capped at `50` highest-similarity pairs).
  - Skips identical `content_hash` records.
  - Flags **high-priority contradictions** when both memories are policy kinds (`decision` or `preference`) and exhibit opposing polarity using built-in English negation phrases/tokens (e.g. `do not`, `must not`, `never`, `avoid`, `deprecated`, `forbid`) and **Thai negation cues** (`ห้าม`, `ไม่ใช้`, `อย่า`, `ไม่ควร`, `ไม่ต้อง`, `งดใช้`, `เลิกใช้`, `แทนที่จะ`, `หลีกเลี่ยง`, `ยกเลิกการใช้`).
- **YAML-Frontmatter Markdown Export (`export_memories_markdown`):**
  - Exports all active memories (optionally filtered by namespace) grouped by `Namespace` and `MemoryKind` in priority order (`decision`, `preference`, `project_fact`, `procedural`, `bug_fix`, `semantic`, `episodic`, `bookmark`), pinned items first, with Obsidian-ready YAML frontmatter (`title`, `exported_at`, `namespace_filter`, `namespaces`, `total_active`, `tags`).
  - Available via CLI (`panyaforge brain export-md`) and live MCP resource (`panyaforge://brain/memories/markdown`).
- **Portable Redacted Backup & Merge-Restore (`export_brain_bundle` / `import_brain_bundle`):**
  - **Backup (`export_brain_bundle`):** Produces a version `1` `BrainBackupBundle` JSON file (`version`, `exported_at`, `app_version`, `memories`, `documents`, `overview`) written atomically. Every memory and document is secret-redacted before export.
  - **Merge-Restore (`import_brain_bundle`):** Validates file size (bounded to **`64 MiB`**) and bundle version (`1`), merge-imports memories through `remember_many` (automatic SHA-256 deduplication), merges non-duplicate documents (by `id` or `content_hash`) into `documents.jsonl`, and auto-chunks newly imported documents into `chunks.jsonl` without overwriting existing local knowledge.

### 7.4 `panyaforge brain` CLI Quick Reference

Verified from `BrainCommand` in `src/cli_brain.rs` (every subcommand except `export-md` supports `--json`):

| Command | Purpose & Key Flags |
|---|---|
| `panyaforge brain remember <CONTENT>` | Save an explicit memory (`--title`, `--kind`, `--namespace`, `--tags`, `--agent`, `--importance`, `--pin`, `--ttl-days`, `--json`) |
| `panyaforge brain recall <QUERY>` | Recall explicit memories (`--namespace`, `--kind`, `--top-k` default `10`, `--pinned-only`, `--json`) |
| `panyaforge brain update <ID>` | Patch an existing memory and sync corpus (`--content`, `--title`, `--kind`, `--namespace`, `--tags`, `--importance`, `--pin <true\|false>`, `--json`) |
| `panyaforge brain pin <ID>` | Pin a memory so it never decays (`--unpin` to unpin, `--json`) |
| `panyaforge brain forget <ID>` | Delete a memory by ID and purge it from corpus & RAG indexes (`--json`) |
| `panyaforge brain ingest` | Ingest sessions, memories, OCR/ASR, and local paths (`--path` repeatable, `--namespace`, `--no-sessions`, `--no-memories`, `--no-ocr-asr`, `--force`, `--skip-rag`, `--skip-graph`, `--json`) |
| `panyaforge brain sync` | One-step ingest + Hybrid RAG index + Knowledge Graph build (`--path` repeatable, `--namespace`, `--force`, `--json`) |
| `panyaforge brain prune` | Remove ingested local-file documents whose source files no longer exist on disk (`--json`) |
| `panyaforge brain timeline` | Show newest-first cross-AI timeline (`--namespace`, `--limit` default `20`, `--json`) |
| `panyaforge brain status` | Show Second Brain, Hybrid RAG, and Knowledge Graph overview (`--json`) |
| `panyaforge brain tags` | List active memory tags with occurrence counts (`--namespace`, `--json`) |
| `panyaforge brain conflicts` | Detect near-duplicate or contradictory memories (`--namespace`, `--threshold` default `0.55`, `--json`) |
| `panyaforge brain export-md` | Export active memories as YAML-frontmatter Markdown (`--namespace`, `--out <FILE>`) |
| `panyaforge brain backup --out <FILE>` | Export a portable, secret-redacted JSON `BrainBackupBundle` (`--json`) |
| `panyaforge brain restore --file <FILE>` | Merge-restore a portable `BrainBackupBundle` JSON file (`--json`) |

#### Common CLI Examples

```bash
# Save a pinned architectural decision in namespace "panyaforge"
panyaforge brain remember "Use pure-Rust BM25F + Vector RRF for local Hybrid RAG" \
  --kind decision --namespace panyaforge --tags rag --tags architecture --pin

# Recall memories in Thai or English
panyaforge brain recall "Hybrid RAG" --namespace panyaforge --top-k 5

# Sync an Obsidian vault + all collected sessions into RAG + Knowledge Graph
panyaforge brain sync --path ~/Obsidian/Vault --namespace personal

# Check for conflicting decisions/preferences and export clean Markdown
panyaforge brain conflicts --namespace panyaforge --threshold 0.55
panyaforge brain export-md --namespace panyaforge --out MEMORY.md

# Portable redacted backup & merge-restore on another machine
panyaforge brain backup --out ~/panyaforge-brain-backup.json
panyaforge brain restore --file ~/panyaforge-brain-backup.json
```

#### Related CLI Groups

- **Hybrid RAG:** `panyaforge rag index|query|suggest|health`
- **Knowledge Graph / GraphRAG:** `panyaforge graph build|query|neighbors|path|communities|export|health|bridges|temporal|search`
- **Fine-Tuning Bridge & Eval:** `panyaforge bridge export-dataset|export-all|export-mcp-sft|suite|eval|compare-modes`
- **Legacy Migration & Core MCP Details:** See [MCP_AND_MIGRATION.md](MCP_AND_MIGRATION.md)

---

## 8. Phases 25–38 Beyond-Paper MCP Reference / ส่วนขยาย Beyond-Paper (เฟส 25–38)

> **สรุปภาษาไทย:** เฟส 25–38 ขยายพื้นผิว Beyond-Paper และต่อยอดใน PanyaForge v5 (เฟส 41–48) จนครบ **62 เครื่องมือ (12 Core + 50 Brain)**, **31 Static Resources (+ 5 URI Templates)**, **19 พรอมต์ 2 ภาษา** และ **6 Beyond-Paper OpenAI Proxy Models (`/v1/models`)** เพิ่มความสามารถด้านการวิเคราะห์ผลกระทบโค้ดหลายภาษา (`panyaforge_code_impact`), การอธิบายเหตุผลเชิงสาเหตุ (`panyaforge_explain_why`), วงจรปรับปรุงตัวเองแบบปิด (`panyaforge_feedback_log` + `panyaforge_flywheel_run`), เบนช์มาร์ก 8 สถาปัตยกรรมรวม HippoRAG v2/v3 (`panyaforge_run_benchmark`), ซิงก์ข้ามเครื่องด้วย CRDT/SHA-256 (`panyaforge_sync_bundle`), จัดงบโทเคนหลายชั้น 4K–128K (`panyaforge_budget_pack`), ตรวจสอบความถูกต้องระดับประโยคและอ้างอิง (`panyaforge_verify_answer`), ขุดเวิร์กโฟลว์ซ้ำและช่องว่างความรู้ (`panyaforge_brain_consolidate`), กราฟความจำเชื่อมโยงแบบ Neuro-Hippocampal (`panyaforge_hippo_graph`) และการดึงบริบทล่วงหน้าแบบ Prospective (`panyaforge_prospective_prefetch`) รวมถึงมาตรการแยกสิทธิ์ Guest Token แบบ fail-closed และรับประกันไม่เขียนดิสก์ในโหมด `ReadOnly`

### Complete Surface Accounting (60 Tools / 27 Static Resources + 5 Templates / 19 Prompts)

> **PanyaForge v5 Inventory Total:** **62 MCP Tools** (12 Core + 50 Brain) · **31 Static Resources + 5 URI Templates** · **19 Bilingual Prompts** · **6 Beyond-Paper OpenAI Proxy Models (`/v1/models`)**

| MCP Primitive | Foundational (Sections 4–6) | Governance, Multi-Agent, Bi-Temporal & Agentic (Phases 13–24) | Beyond-Paper Additions (Phases 25–38) | PanyaForge v5 Neuro-Hippocampal & Prospective (Phases 41–48) | Verified v5 Total |
|---|---:|---:|---:|---:|---:|
| **Tools** (`tools/list`) | 36 *(12 Core + 24 Brain)* | 16 *(incl. `panyaforge_brain_consolidate`, enriched in Phase 35)* | 8 | 2 *(`panyaforge_hippo_graph`, `panyaforge_prospective_prefetch`)* | **62** *(12 Core + 50 Brain)* |
| **Static Resources** (`resources/list`) | 12 | 7 | 8 | 4 *(`hippo-stats`, `predicted-links`, `plasticity`, `prospective-readiness`)* | **31** |
| **URI Templates** (`resources/templates/list`) | 5 | — | — | — | **5** |
| **Bilingual Prompts** (`prompts/list`) | 8 | 4 | 7 | — *(`graphrag-deep-dive` & `benchmark-beyond-paper` enriched in v5)* | **19** |

### 8.1 New & Enriched Beyond-Paper MCP Tools

Verified verbatim from `brain_tool_definitions()` in `src/mcp_brain.rs`:

| # | Tool Name | Required Args | Key Optional Args, Actions & Defaults | Purpose (EN / TH) |
|---|---|---|---|---|
| 49 | `panyaforge_brain_consolidate` *(enriched)* | — | `action` (`consolidate` [default, admin-only] \| `mine_workflows` [read-only scoped] \| `detect_gaps` [read-only scoped]), `scope` / `namespace`, `commit` (`false`), `min_cluster_size` (`2..=20`, default `2`), `min_similarity` (`0.15..=0.95`, default `0.35`), `supersede_fragments` (`false`), `min_occurrences` (`1..=50`, default `2`), `limit` (`1..=100`, default `20`) | Sleep-time consolidation + Ebbinghaus retention (`consolidate`), recurring multi-session workflow & error-fix pattern mining (`mine_workflows`), and cross-session knowledge gap detection (`detect_gaps`). *(กลั่นความทรงจำ ขุดเวิร์กโฟลว์/วิธีแก้บั๊กที่เกิดซ้ำ และตรวจหาช่องว่างความรู้)* |
| 53 | `panyaforge_code_impact` *(enriched)* | — *(action-specific: `target` for `blast_radius`, `changed_files` for `recommend_tests`, `from` + `to` for `trace`)* | `action` (`blast_radius` [default] \| `orphans` \| `hotspots` \| `recommend_tests` \| `trace` \| `build` [admin-only]), `target`, `repo_dir` (admin-only), `max_hops` (`1..=6`, default `3`), `limit` (`1..=200`, default `50`), `top_k` (`1..=100`, default `10`), `changed_files` (max `128`), `from`, `to` | Multi-language (Rust/Python/TS/JS/Go) code intelligence: pre-edit blast radius (callers, transitive files, tests, routes, MCP tools, risk), unreferenced `orphans`, architectural coupling `hotspots` + Tarjan circular dependency cycles, prioritized `recommend_tests` for PR diffs, and shortest symbol call-chain `trace`. *(วิเคราะห์ผลกระทบก่อนแก้โค้ด จุดคอขวด/วงจรพึ่งพา แนะนำเทสต์ขั้นต่ำ และไล่สายการเรียกฟังก์ชัน)* |
| 54 | `panyaforge_explain_why` | `topic` | `scope` | Reconstruct causal decision lineage (`Problem -> Evidence -> Decision -> Rejected Alternatives -> Outcome/Superseded Status`) answering WHY an architecture or rule was chosen in EN + TH, strictly scoped for guests. *(สืบย้อนสายเหตุผลและทางเลือกที่ถูกปฏิเสธของการตัดสินใจเชิงสถาปัตยกรรม)* |
| 55 | `panyaforge_feedback_log` | — *(for `action="log"`: `kind`, `query`)* | `action` (`log` [default, write] \| `list` [read-only]), `kind` (`low_confidence_miss` \| `user_correction` \| `wrong_citation` \| `positive_signal`), `query`, `namespace`, `expected_answer`, `bad_answer`, `correct_chunk_ids` (max `64`), `wrong_chunk_ids` (max `64`), `top_score`, `agent_id`, `note`, `limit` (`1..=200`, default `50`) | Log or inspect retrieval misses, user corrections, wrong citations, and positive signals to feed the self-improving flywheel (fail-closed scoped, secret-redacted). *(บันทึกและตรวจสอบฟีดแบ็กการค้นหาเพื่อป้อนเข้าวงจรปรับปรุงตัวเอง)* |
| 56 | `panyaforge_flywheel_run` | — | `action` (`run` [default, master-only] \| `mine` [read-only unless `write_datasets=true && !dry_run`] \| `ledger` [read-only]), `namespace`, `max_eval_cases` (`1..=100`, default `16`), `min_gain_threshold` (`-1.0..=1.0`, default `-0.02`), `write_datasets` (default `true` for `run`, `false` for `mine`), `dry_run` (`false`), `limit` (`1..=200`, default `50`) | Execute the closed-loop self-improving flywheel: mine Hard-Negative triplets, Correction-DPO pairs, and Retrieval-SFT samples, run A/B non-regression gates, and inspect historical cycle ledgers. *(ขุดชุดข้อมูล Hard-Negative/DPO/SFT รันเกณฑ์ A/B non-regression และดูประวัติรอบฟลายวีล)* |
| 57 | `panyaforge_run_benchmark` | — | `action` (`latest` [default, read-only] \| `run` [master-only]), `top_k` (`1..=20`, default `5`), `save_report` (`true`), `include_case_details` (`false`) | Run or read the reproducible **8-architecture** (7-category, 28-case) Beyond-Paper benchmark comparing BM25, Dense Vector, Naive Hybrid RRF, Standard GraphRAG, HippoRAG v1 PPR, **HippoRAG v2**, **Predicted HippoRAG v3**, and **PanyaForge v5 Full-Stack** across Multi-Hop, Bi-Temporal, Proximity/Thai, Thematic, and Neuro-Hippocampal tasks. *(รันหรืออ่านผลเบนช์มาร์ก 8 สถาปัตยกรรมรวม HippoRAG v2/v3 แบบทำซ้ำได้)* |
| 58 | `panyaforge_sync_bundle` | — *(for `verify`/`import`: `bundle`)* | `action` (`export` [default] \| `verify` \| `import` [write]), `namespace`, `since` (RFC 3339 delta cutoff), `include_memories` (`true`), `include_blackboard` (`true`), `include_skills` (`true`), `bundle`, `dry_run` (`false`) | Export, SHA-256 verify, or CRDT/LWW-merge signed, secret-redacted portable Second Brain delta bundles across machines (fail-closed scoped). *(ส่งออก ตรวจสอบลายเซ็น SHA-256 และผสานข้อมูลแบบ CRDT ข้ามเครื่อง)* |
| 59 | `panyaforge_budget_pack` | `query` | `token_budget` (`256..=262144`, default `8192`; 4K–128K recommended), `namespace`, `code_target`, `profile` (`balanced` [default] \| `coding` \| `research` \| `compact`) | Adaptively pack Standing Rules, Blackboard, Causal Decisions, RAPTOR summaries, Code Impact, and MaxSim Evidence Chunks within an exact token budget (4K–128K). *(จัดสรรและแพ็กบริบทหลายชั้นตามงบโทเคน 4K–128K อย่างแม่นยำ)* |
| 60 | `panyaforge_verify_answer` | `answer` | `query`, `namespace`, `passages` (`[{ index?, chunk_id?, title?, text }]`), `top_k` (`1..=20`, default `6`), `check_standing_rules` (`true`) | Deterministically verify atomic claims, inline `[n]` citation attribution, numeric/symbol fidelity, and standing-rule contradictions in a candidate answer (sub-millisecond, zero LLM calls, fail-closed scoped). *(ตรวจสอบความถูกต้องระดับประโยค อ้างอิง `[n]` ตัวเลข/สัญลักษณ์ และกฎประจำแบบไม่พึ่ง LLM)* |
| 61 | `panyaforge_hippo_graph` *(v5)* | — *(for `query`/`conductance`/`wave2`: `query`)* | `action` (`stats` [default] \| `query` \| `conductance` \| `wave2` \| `predict_links` \| `supernodes` \| `plasticity` \| `plasticity_train` [admin] \| `plasticity_reset` [admin] \| `build` [admin]), `namespace`, `query`, `mode` (`enhanced` [default] \| `v2`), `top_k` (`1..=50`; `1..=30` for `wave2`; default `8` / `15` for `predict_links`), `passage_weight` (`0.0..=1.0`, default `0.22`), `intent`, `as_of`, `enable_pattern_separation` (`true`), `hub_inhibition_strength` (`0.0..=0.9`, default `0.65`), `target`, `min_score` (`0.05..=0.99`), `decay_only` | Build, inspect, train, or query PanyaForge's Neuro-Hippocampal Bipartite Phrase+Passage+Triple+Synonymy Dual-Graph across all 10 actions (7 read-only scoped actions with zero disk writes + 3 admin-only mutating actions). *(จัดการ ค้นหา และปรับน้ำหนักซิแนปส์ของกราฟความจำเชื่อมโยง Neuro-Hippocampal ครบ 10 แอ็กชัน)* |
| 62 | `panyaforge_prospective_prefetch` *(v5)* | `query` | `active_file` (max `512` bytes), `namespace`, `top_k` (`1..=30`, default `8`), `include_code_impact` (`true`; admin/unscoped only, `omitted_for_scope` for scoped guests), `include_workflows` (`true`), `as_of` | ReadOnly (`readOnlyHint: true`, `idempotentHint: true`), zero-disk-write anticipatory next-hop context prefetch combining Wave-2 Inhibitory Dual-Graph PPR, latent bridges, historical decision warnings, standing rules/workflows, and optional code blast-radius hints (omits repo-global code impact for scoped guests). *(ดึงบริบทล่วงหน้าแบบ ReadOnly ไม่เขียนดิสก์ และตัดข้อมูลโค้ดระดับรีโปสำหรับ Guest Token)* |

> **Phases 13–24 Governance, Multi-Agent, Bi-Temporal, Skills & Agentic Tools (Tools #37–#48, #50–#52):**  
> Completing the **62-tool** surface (12 Core + 50 Brain) alongside the 36 foundational tools and the 11 tools above are: `panyaforge_brain_start`, `panyaforge_brain_learn`, `panyaforge_brain_review`, `panyaforge_brain_verify_quote`, `panyaforge_brain_exclude`, `panyaforge_token_manage`, `panyaforge_corpus_catalog`, `panyaforge_corpus_license_check`, `panyaforge_blackboard_post`, `panyaforge_blackboard_read`, `panyaforge_brain_watch_sync`, `panyaforge_graph_time_travel`, `panyaforge_brain_skills`, `panyaforge_rag_agentic`, and `panyaforge_raptor_query`.

### 8.2 Beyond-Paper Static Resources (27 Static Resources + 5 URI Templates Total)

Verified verbatim from `resources_list()` in `src/mcp_resources.rs` (all JSON payloads are secret-redacted, bounded to `256 KiB`, and fail-closed scoped for guest tokens):

| # | URI | Name | MIME Type | Contents (EN / TH) |
|---|---|---|---|---|
| 19 | `panyaforge://brain/decisions` | Causal Decision-Lineage Timeline (ADRs) | `application/json` | Chronological architectural decision records with rationales, rejected alternatives, triggering problems, and active/superseded status. *(ไทม์ไลน์การตัดสินใจ ADR พร้อมเหตุผล ทางเลือกที่ปฏิเสธ และสถานะล่าสุด)* |
| 20 | `panyaforge://brain/flywheel/ledger` | Self-Improving Flywheel Ledger | `application/json` | Closed-loop retrieval feedback counts and A/B flywheel improvement ledger. *(สรุปฟีดแบ็กและบันทึกผลการพัฒนาของวงจรฟลายวีล)* |
| 21 | `panyaforge://brain/benchmark/latest` | Beyond-Paper 8-Architecture Benchmark Report | `application/json` | Latest reproducible 8-architecture benchmark comparing BM25, Dense Vector, Naive Hybrid RRF, GraphRAG, HippoRAG v1 PPR, HippoRAG v2, Predicted HippoRAG v3, and PanyaForge v5 Full-Stack. *(รายงานผลเบนช์มาร์ก 8 สถาปัตยกรรมล่าสุดรวม HippoRAG v2/v3)* |
| 22 | `panyaforge://brain/budget/profiles` | Adaptive Context Budget Profiles | `application/json` | Context window strata weight profiles (`balanced`, `coding`, `research`, `compact`) across 4K, 8K, 32K, and 128K token budgets. *(โปรไฟล์สัดส่วนงบโทเคนทั้ง 4 แบบสำหรับหน้าต่าง 4K–128K)* |
| 23 | `panyaforge://brain/code/hotspots` | Code Coupling Hotspots & Circular Dependencies | `application/json` | Top-15 repository coupling hotspots ranked by fan-in/fan-out/routes and Tarjan circular dependency cycles. *(จุดคอขวดการผูกโยงโค้ด 15 อันดับแรกและวงจรพึ่งพาแบบวน)* |
| 24 | `panyaforge://brain/guardrails/rules` | Active Groundedness & Standing-Rule Guardrails | `application/json` | Active scoped standing rules, migration constraints, and deterministic citation-verification thresholds used by `panyaforge_verify_answer`. *(กฎประจำที่ใช้งานอยู่และเกณฑ์ตรวจสอบอ้างอิงของ `panyaforge_verify_answer`)* |
| 25 | `panyaforge://brain/workflows` | Mined Recurring Workflows & Error-Fix Patterns | `application/json` | Recurring multi-session agent workflows, repeated tool chains, and deterministic error-to-fix patterns mined across memories and sessions. *(เวิร์กโฟลว์ที่เกิดซ้ำและรูปแบบการแก้ข้อผิดพลาดข้ามเซสชัน)* |
| 26 | `panyaforge://brain/gaps` | Cross-Session Knowledge Gaps & Missing Docs | `application/json` | Cross-session knowledge gaps, recurring unresolved questions, and under-documented topics across memories, documents, and sessions. *(ช่องว่างความรู้ คำถามที่ยังค้าง และเอกสารที่ขาดหายข้ามเซสชัน)* |
| 28 | `panyaforge://brain/graph/hippo-stats` *(v5)* | Hippo Dual-Graph Statistics | `application/json` | Scoped statistics of PanyaForge's Bipartite Phrase+Passage+Triple+Synonymy Dual-Graph (read-only, zero disk writes for `ReadOnly` guests). *(สถิติกราฟความจำเชื่อมโยง Neuro-Hippocampal แบบจำกัดขอบเขตและไม่เขียนดิสก์)* |
| 29 | `panyaforge://brain/graph/predicted-links` *(v5)* | Predicted Latent Links (CA3 Pattern Completion) | `application/json` | Top predicted unwritten associations (Adamic-Adar + Resource Allocation) and community supernodes in the scoped dual-graph (zero disk writes for `ReadOnly` guests). *(ลิงก์เชื่อมโยงแฝงที่คาดการณ์ด้วย CA3 Pattern Completion และ Supernodes)* |
| 30 | `panyaforge://brain/graph/plasticity` *(v5)* | Hebbian Synaptic Plasticity Stats | `application/json` | Scoped Hebbian LTP/LTD synaptic edge weight statistics, Ebbinghaus decay counters, and top potentiated/depressed dual-graph edges (zero disk writes for `ReadOnly` guests). *(สถิติน้ำหนักซิแนปส์ LTP/LTD และการเสื่อมสลายตามเวลาแบบ Ebbinghaus)* |
| 31 | `panyaforge://brain/rag/prospective-readiness` *(v5)* | Prospective Prefetch & Wave-2 Readiness | `application/json` | Scoped readiness summary for Prospective Prefetch and Wave-2 dual-graph, Hebbian plasticity, and code-impact accelerators (zero disk writes for `ReadOnly` guests). *(สรุปความพร้อมของ Prospective Prefetch, Wave-2, Plasticity และ Code-Impact)* |

> **Phases 13–24 Static Resources (#13–#18, #27):**  
> Completing all **31 static resources** alongside the 12 foundational resources (Section 5.1) and the 12 Beyond-Paper & v5 resources above are: `panyaforge://brain/start`, `panyaforge://brain/drafts` *(admin/local only)*, `panyaforge://brain/blackboard`, `panyaforge://brain/contradictions`, `panyaforge://brain/skills`, `panyaforge://brain/raptor/summary`, and `panyaforge://corpus/catalog`. All **5 dynamic URI templates** in Section 5.2 remain active and fail-closed scoped.

### 8.3 Beyond-Paper Bilingual Prompts (19 Prompts Total)

Verified verbatim from `prompts_list()` in `src/mcp_prompts.rs` (all 19 prompts support English & Thai with automatic Thai detection and fail-closed guest scope enforcement):

| # | Prompt Name | Arguments (`*` = required) | What It Pre-Hydrates (EN / TH) |
|---|---|---|---|
| 13 | `pre-edit-blast-radius` | `target*`, `lang` (`en`/`th`) | Pre-edit code blast-radius report (risk level, callers, transitive files, impacted tests, routes, MCP tools) paired with historical architectural decisions, rejected alternatives, and pitfalls. *(รายงานผลกระทบก่อนแก้โค้ดพร้อมประวัติการตัดสินใจและข้อควรระวัง)* |
| 14 | `close-feedback-flywheel` | `namespace`, `language` (`en`/`th`) | Guides closing the self-improving retrieval loop: inspect misses, log corrections (`panyaforge_feedback_log`), mine Hard-Negative triplets / Correction-DPO pairs, and verify A/B non-regression (`panyaforge_flywheel_run`). *(คู่มือปิดลูปฟีดแบ็ก ขุดชุดข้อมูลฝึก และตรวจเกณฑ์ A/B non-regression)* |
| 15 | `benchmark-beyond-paper` | `language` (`en`/`th`), `focus` (`multihop`/`temporal`/`proximity`/`thematic`) | Guides running and analyzing the reproducible **8-architecture** Beyond-Paper benchmark (`panyaforge_run_benchmark`), highlighting **HippoRAG v2 & Predicted HippoRAG v3 gains** (`panyaforge_vs_hipporag_v2_gain`, `panyaforge_vs_hipporag_v3_gain`) alongside BM25, Hybrid RAG, and GraphRAG baselines with optional category focus. *(คู่มือรันและวิเคราะห์เบนช์มาร์ก 8 สถาปัตยกรรมพร้อมเปรียบเทียบผลต่างคะแนนเทียบ HippoRAG v2/v3)* |
| 16 | `sync-brain-bundle` | `namespace`, `language` (`en`/`th`) | Guides exporting, SHA-256 verifying, dry-run diffing, and CRDT-merging a portable Second Brain delta bundle across machines using `panyaforge_sync_bundle`. *(คู่มือส่งออก ตรวจสอบ และผสานข้อมูล Second Brain ข้ามเครื่องอย่างปลอดภัย)* |
| 17 | `pr-change-risk-and-tests` | `changed_files`, `language` (`en`/`th`) | Pre-PR checklist analyzing coupling hotspots, Tarjan circular dependencies, and minimal test selection via `panyaforge_code_impact` (`hotspots`, `recommend_tests`, `trace`). *(เช็กลิสต์ก่อนเปิด PR วิเคราะห์ความเสี่ยงการผูกโยงและเลือกเทสต์ขั้นต่ำ)* |
| 18 | `verify-claims-and-citations` | `namespace`, `language` (`en`/`th`) | Guides deterministic claim-level groundedness, `[n]` citation attribution, and standing-rule verification via `panyaforge_verify_answer` before delivering an answer. *(คู่มือตรวจสอบความถูกต้องระดับประโยคและอ้างอิง `[n]` ก่อนตอบ)* |
| 19 | `close-knowledge-gaps` | `namespace`, `language` (`en`/`th`) | Pre-hydrates `panyaforge://brain/gaps` and `panyaforge://brain/workflows` to help draft missing ADRs/docs and turn repeated command pipelines into reusable skills. *(สรุปช่องว่างความรู้และเวิร์กโฟลว์ซ้ำเพื่อร่างเอกสารและสร้างสกิลใช้ซ้ำ)* |

> **Phases 13–24 Bilingual Prompts (#9–#12):**  
> Completing all **19 prompts** alongside the 8 foundational prompts (Section 6) and the 7 Beyond-Paper prompts above are: `session-start-briefing`, `review-learned-rules`, `resolve-belief-contradictions`, and `sleep-consolidation-review`.

### 8.4 Phase 38 Security: Fail-Closed Guest Token Isolation & Zero ReadOnly Disk-Write Guarantees

Phase 38 (extended across Phases 41–48 in PanyaForge v5) hardens the entire **62-tool / 31-resource (+ 5-template) / 19-prompt** MCP surface across both stdio and Streamable HTTP (`Authorization: Bearer <token>`):

1. **Fail-Closed Scope Enforcement Across Every Surface:**
   - Guest tokens carry an explicit `scopes` allowlist and `permission` (`ReadOnly` default, or `ReadWrite`).
   - Any guest token with an empty (`[]`) or whitespace-only (`["   "]`) scope allowlist — or any request targeting a namespace outside `allowed_scopes` — fails closed immediately with `forbidden` (JSON-RPC `-32603`) across **all 62 tools**, **all 31 static resources + 5 URI templates**, and **all 19 prompts**.
   - Over Streamable HTTP (`/mcp`), sessions bind to the authenticated caller context; cross-token session hijacking (`POST`/`GET`/`DELETE`) is blocked, and invalid or revoked Bearer tokens return **`401 Unauthorized`** immediately.
2. **Strict Admin-Only & ReadOnly Action Separation:**
   - **Admin/Host-Only Block (all guests — `ReadOnly` and `ReadWrite`):** Blocks host-level core tools, `panyaforge_token_manage`, `panyaforge_brain_exclude`, `panyaforge_brain_learn`, `panyaforge_brain_review`, `panyaforge_brain_ingest`, `panyaforge_brain_watch_sync`, `panyaforge_graph_build`, `panyaforge_rag_index`, all 9 admin-only resources (`panyaforge://brain/drafts`, `panyaforge://brain/profile`, `panyaforge://brain/recent`, `panyaforge://brain/graph/summary`, `panyaforge://brain/graph/health`, `panyaforge://brain/graph/bridges`, `panyaforge://brain/memory-stats`, `panyaforge://brain/conflicts`, `panyaforge://brain/readiness`), and admin-only sub-actions (`panyaforge_brain_consolidate` `action="consolidate"`, `panyaforge_brain_skills` `save=true`, `panyaforge_raptor_query` `action="build"`, `panyaforge_code_impact` `action="build"`, `panyaforge_flywheel_run` `action="run"` or `action="mine"` with `write_datasets=true && !dry_run`, `panyaforge_run_benchmark` `action="run"`, and `panyaforge_hippo_graph` actions `plasticity_train`, `plasticity_reset`, and `build`).
   - **Mutating Block (`ReadOnly` guests):** Blocks `panyaforge_brain_remember`, `panyaforge_brain_remember_batch`, `panyaforge_brain_update`, `panyaforge_brain_forget`, `panyaforge_blackboard_post`, `panyaforge_blackboard_read` when `resolve_id` is provided, `panyaforge_bridge_export_dataset`, `panyaforge_bridge_export_mcp_sft`, `panyaforge_feedback_log` `action="log"`, and `panyaforge_sync_bundle` `action="import"`.
3. **Zero `ReadOnly` Disk-Write Guarantee:**
   - Read-only guest queries (`panyaforge_rag_query`, `panyaforge_rag_pack`, `panyaforge_graph_query`, `panyaforge_graph_neighbors`, `panyaforge_graph_path`, `panyaforge_graph_communities`, `panyaforge_graph_bridges`, `panyaforge_graph_time_travel`, `panyaforge_brain_consolidate` `mine_workflows`/`detect_gaps`, `panyaforge_hippo_graph` read actions `stats`/`query`/`conductance`/`wave2`/`predict_links`/`supernodes`/`plasticity`, `panyaforge_prospective_prefetch`, and the 4 v5 resources `hippo-stats`/`predicted-links`/`plasticity`/`prospective-readiness`) execute purely in memory when caches are absent and **never** lazily persist `bm25.json`, `vectors.json`, `graph.json`, `hippo_dual_graph.json`, or `synaptic_weights.json` to disk.
   - `panyaforge_prospective_prefetch` additionally omits repository-global code blast-radius hints for scoped guests (marking `omitted_for_scope: true`) so host repository structure never leaks across tenant boundaries.
   - `panyaforge_sync_bundle` with `action="import"` and `dry_run=true` computes CRDT/LWW merge previews with zero disk writes.
4. **Hostile URI, BiDi Control & Secret-Redaction Hardening:**
   - Resource URI validation rejects traversal (`..`, `%2e%2e`, double-encoded `%252e%252e`), NUL bytes (`\0`, `%00`, `%2500`), backslashes (`\`, `%5c`), line/paragraph control characters, empty segments, and URIs exceeding `2,048` bytes before routing.
   - All 19 prompts strip Unicode BiDi control characters (`U+202A..U+202E`, `U+2066..U+2069`) before secret redaction so BiDi-split tokens cannot evade scrubbing, reject NUL bytes in prompt names and argument keys/values, and redact secrets across `content`, `structuredContent`, prompt descriptions, and error messages.

---

## 9. PanyaForge v5 Extensions: Hippo Dual-Graph, Prospective Prefetch & OpenAI Proxy Models (Phases 41–48) / ส่วนขยาย PanyaForge v5

> **สรุปภาษาไทย:** PanyaForge v5 ยกระดับพื้นผิว MCP และ OpenAI-Compatible Proxy เป็น **62 MCP Tools (12 Core + 50 Brain)**, **31 Static Resources + 5 URI Templates**, **19 Bilingual Prompts** และ **6 Beyond-Paper OpenAI Proxy Models (`/v1/models`)** โดยเพิ่ม `panyaforge_hippo_graph` ครบทั้ง 10 แอ็กชัน, `panyaforge_prospective_prefetch` แบบ `ReadOnly` ที่ไม่เขียนดิสก์และตัด code impact ระดับรีโปสำหรับ Guest Token, รีซอร์สใหม่อีก 4 รายการ และการเสริม Wave-2 / HippoRAG v2–v3 ในพรอมต์ที่มีอยู่

### 9.1 `panyaforge_hippo_graph` (10 Actions) & `panyaforge_prospective_prefetch`

#### `panyaforge_hippo_graph` Action Matrix (All 10 Actions)

| Action | Access & Persistence | Key Arguments | Behavior (EN / TH) |
|---|---|---|---|
| `stats` *(default)* | Read-only, scoped, **zero disk writes** | `namespace` | Return dual-graph phrase, passage, triple, synonymy, and supernode counts. *(ดูสถิติกราฟความจำเชื่อมโยงแบบไม่เขียนดิสก์)* |
| `query` | Read-only, scoped, **zero disk writes** | `query*`, `namespace`, `mode` (`enhanced`/`v2`), `top_k` (`1..=50`, default `8`), `passage_weight` (`0.0..=1.0`, default `0.22`) | Recognition Memory + Dual-Seeded PPR associative recall across phrase, triple, synonymy, and passage nodes. *(ค้นหาแบบเชื่อมโยงด้วย Recognition Memory + Dual-Seeded PPR)* |
| `conductance` | Read-only, scoped, **zero disk writes** | `query*`, `namespace`, `mode`, `top_k`, `passage_weight`, `intent`, `as_of`, `enable_pattern_separation` (`true`), `hub_inhibition_strength` (`0.0..=0.9`, default `0.65`) | Relation-Typed Bi-Temporal Conductance + Dentate-Gyrus Pattern Separation (GABAergic hub inhibition + near-duplicate orthogonalization) PPR. *(ค้นหาด้วยตัวนำความสัมพันธ์แบบ Bi-Temporal และแยกแยะโหนดศูนย์กลาง)* |
| `wave2` | Read-only, scoped, **zero disk writes** | `query*`, `namespace`, `mode`, `top_k` (`1..=30`, default `8`), `passage_weight`, `intent`, `as_of`, `enable_pattern_separation`, `hub_inhibition_strength` | Iterative Evidence-Sufficiency Wave-2 Inhibitory Re-Seeded PPR for resolving multi-hop evidence gaps. *(ค้นหาซ้ำรอบที่ 2 แบบยับยั้งเพื่อเติมเต็มหลักฐานหลายขั้นที่ยังขาด)* |
| `predict_links` | Read-only, scoped, **zero disk writes** | `namespace`, `target`, `top_k` (`1..=50`, default `15`), `min_score` (`0.05..=0.99`) | CA3 Pattern Completion latent link prediction (Adamic-Adar + Resource Allocation) uncovering unwritten associations. *(คาดการณ์ความเชื่อมโยงแฝงที่ยังไม่ได้เขียนไว้ด้วย CA3 Pattern Completion)* |
| `supernodes` | Read-only, scoped, **zero disk writes** | `namespace` | Multi-Resolution Community Supernodes summarizing higher-order graph clusters. *(ดูกลุ่ม Supernodes หลายระดับความละเอียด)* |
| `plasticity` | Read-only, scoped, **zero disk writes** | `namespace` | Inspect Hebbian Synaptic Plasticity LTP/LTD edge weights, Ebbinghaus decay counters, and top potentiated/depressed edges. *(ตรวจสอบน้ำหนักซิแนปส์ LTP/LTD และการเสื่อมสลายแบบ Ebbinghaus)* |
| `plasticity_train` | **Admin-only** (`master`/local; persists `graph/synaptic_weights.json`) | `namespace`, `decay_only` (`bool`) | Apply Hebbian LTP/LTD training from retrieval feedback or Ebbinghaus homeostatic decay and persist weights atomically. *(ฝึกปรับน้ำหนักซิแนปส์ LTP/LTD หรือรัน decay และบันทึกลงดิสก์)* |
| `plasticity_reset` | **Admin-only** (`master`/local; persists `graph/synaptic_weights.json`) | `namespace` | Reset learned synaptic edge weights globally or within a specific namespace. *(รีเซ็ตน้ำหนักซิแนปส์ทั้งหมดหรือเฉพาะ namespace ที่ระบุ)* |
| `build` | **Admin-only** (`master`/local; persists `graph/hippo_dual_graph.json`) | — | Full dual-graph rebuild and atomic persistence to `graph/hippo_dual_graph.json`. *(สร้างและบันทึกกราฟความจำเชื่อมโยงฉบับเต็มลงดิสก์)* |

#### `panyaforge_prospective_prefetch` Contract (`ReadOnly`, Zero Disk Writes)

- **Tool Annotations & Access:** Advertised with `readOnlyHint: true` and `idempotentHint: true`; allowed for local/master callers, `ReadWrite` guests, and `ReadOnly` guests within `allowed_scopes`.
- **Zero Disk Writes:** Computes Wave-2 Inhibitory Dual-Graph PPR, latent CA3 bridges, causal decision warnings, and standing rules/workflows purely in memory without writing `hippo_dual_graph.json`, `synaptic_weights.json`, or RAG indexes.
- **Scoped Guest Protection:** When `active_file` is supplied with `include_code_impact: true`, repository-global code blast-radius & test recommendations are emitted **only** for unscoped/admin callers; for scoped guests, repo-global code impact is omitted (`omitted_for_scope: true`) to prevent cross-tenant repo disclosure.

### 9.2 PanyaForge v5 Static Resources & Enriched Prompts

- **4 New Static Resources (bringing total to 31 Static Resources + 5 URI Templates):**
  - `panyaforge://brain/graph/hippo-stats` — Scoped dual-graph statistics (zero disk writes).
  - `panyaforge://brain/graph/predicted-links` — CA3 Pattern Completion latent links & community supernodes (zero disk writes).
  - `panyaforge://brain/graph/plasticity` — Hebbian LTP/LTD synaptic edge weight stats & Ebbinghaus decay counters (zero disk writes).
  - `panyaforge://brain/rag/prospective-readiness` — Readiness summary for Prospective Prefetch, Wave-2 dual-graph, Hebbian plasticity, and code-impact accelerators (zero disk writes).
- **2 Enriched Prompts (within the 19 Bilingual Prompts):**
  - `graphrag-deep-dive` — Enriched with Neuro-Hippocampal dual-graph associative trace, recognition triples, and **Wave-2 sufficiency summary** (read-only, zero disk writes for scoped guests).
  - `benchmark-beyond-paper` — Updated for the reproducible **8-architecture** Beyond-Paper arena, reporting PanyaForge v5 gains against **HippoRAG v2** (`panyaforge_vs_hipporag_v2_gain`) and **Predicted HippoRAG v3** (`panyaforge_vs_hipporag_v3_gain`) alongside BM25, Hybrid RAG, and GraphRAG baselines.

### 9.3 6 Beyond-Paper OpenAI Proxy Models (`/v1/models`)

Alongside the standard virtual models (`panyaforge-brain`, `panyaforge-rag`, `panyaforge-graphrag`, `panyaforge-graph-local`, `panyaforge-graph-global`), `GET /v1/models` advertises **6 Beyond-Paper virtual proxy models** (`kind: "virtual_proxy"`, usable directly with `POST /v1/chat/completions` and any OpenAI-compatible SDK/client):

| # | Model ID (`/v1/models`) | `default_retrieval_mode` | Retrieval Strategy & Scope Behavior (EN / TH) |
|---|---|---|---|
| 1 | `panyaforge-agentic` | `agentic` | Agentic multi-hop RAG proxy with ColBERT MaxSim reranking and RAPTOR synthesis. *(พร็อกซีค้นหาหลายขั้นแบบ Agentic พร้อม MaxSim และ RAPTOR)* |
| 2 | `panyaforge-raptor` | `raptor` | RAPTOR hierarchical multi-resolution summary tree retrieval proxy. *(พร็อกซีค้นหาจากต้นไม้สรุปหลายระดับความละเอียด RAPTOR)* |
| 3 | `panyaforge-architect` | `architect` | Causal ADR decision lineage + Agentic multi-hop RAG proxy for architectural reasoning. *(พร็อกซีสายเหตุผลการตัดสินใจ ADR ร่วมกับ Agentic RAG)* |
| 4 | `panyaforge-budget` | `budget` | Adaptive Context Window Budget Optimizer stratified RAG proxy (4K–128K). *(พร็อกซีจัดสรรงบหน้าต่างบริบทหลายชั้น 4K–128K)* |
| 5 | `panyaforge-hippo` | `hippo` | Neuro-Hippocampal Wave-2 Inhibitory Dual-Graph PPR retrieval proxy (strictly scoped & zero disk writes for guests — never persists `hippo_dual_graph.json` or `synaptic_weights.json`). *(พร็อกซีกราฟความจำเชื่อมโยง Wave-2 PPR แบบจำกัดขอบเขตและไม่เขียนดิสก์)* |
| 6 | `panyaforge-prospective` | `prospective` | Prospective Anticipatory Next-Hop Context Prefetch proxy combining Wave-2 PPR, latent bridges, causal warnings, and standing rules (strictly scoped & zero disk writes for guests). *(พร็อกซีดึงบริบทล่วงหน้าแบบ Prospective พร้อมจำกัดขอบเขตและไม่เขียนดิสก์)* |
