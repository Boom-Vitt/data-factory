# PanyaForge Universal Second Brain & MCP Guide

> **คู่มือการใช้งาน Universal Second Brain ผ่าน Model Context Protocol (MCP) ครบวงจร (EN + TH)**  
> One shared, local-first Second Brain for **all 12 AI coding & chat assistants** — with **36 MCP tools**, **12 static resources + 5 URI templates**, **8 bilingual prompts**, dual **stdio + Streamable HTTP (`/mcp`)** transports, automatic secret/PII redaction, and native **Thai + English** support.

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

    subgraph Surface["MCP Surface"]
        S1["36 Tools\n(12 Core + 24 Second Brain)"]
        S2["12 Static Resources\n+ 5 URI Templates"]
        S3["8 Bilingual Prompts"]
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
| `/mcp/info` | `GET` | Live JSON discovery metadata & operational telemetry: `server`, `version`, `endpoint`, `transports` (`["streamable-http", "sse"]`), `supportedProtocolVersions` (`["2025-03-26", "2024-11-05"]`), `activeSessions`, `metrics` (`totalRequests`, `totalToolCalls`, `totalResourceReads`, `totalPromptGets`, `totalErrors`), and `capabilities` (`tools`, `resources`, `prompts`, `second_brain`, `hybrid_rag`, `graphrag`, `data_factory`). |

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

## 4. Complete Catalog of All 36 MCP Tools / รายการเครื่องมือ MCP ทั้ง 36 ตัว

> **สรุปภาษาไทย:** PanyaForge เปิดให้เรียกใช้เครื่องมือ MCP ทั้งหมด **36 เครื่องมือ** แบ่งเป็น **12 เครื่องมือหลัก** (Data Factory, HuggingFace, Fine-Tuning & Deployment รวมถึงชื่อเดิม `factory_*` 3 ตัว) และ **24 เครื่องมือ Second Brain** (Explicit Memory, Hybrid RAG, Knowledge Graph / GraphRAG, Unified Search และ Brain-to-Factory Bridge) โดยเครื่องมือกลุ่ม Second Brain ทั้ง 24 ตัวคืนทั้ง `content` (ข้อความ) และ `structuredContent` (JSON) พร้อมคัดกรองความลับอัตโนมัติ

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

## 5. 12 Static Resources + 5 URI Templates (`panyaforge://`) / รีซอร์สแบบอ่านตรง

> **สรุปภาษาไทย:** นอกจากเครื่องมือ (Tools) แล้ว ผู้ช่วย AI สามารถแนบหรืออ่านสถานะสดจาก Second Brain ได้โดยตรงผ่าน `resources/list`, `resources/templates/list` และ `resources/read` ภายใต้สคีม `panyaforge://` รวม **12 Static Resources** และ **5 URI Templates**

### 5.1 12 Static Resources (`resources/list`)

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

## 6. 8 Bilingual MCP Prompts / พรอมต์พร้อมใช้ 2 ภาษา 8 ชุด

> **สรุปภาษาไทย:** PanyaForge มีพรอมต์สำเร็จรูป **8 ชุด** (`prompts/list`, `prompts/get`) ที่ดึงข้อมูลจริงจาก Second Brain, Hybrid RAG, Knowledge Graph และฮาร์ดแวร์เครื่องมาประกอบให้อัตโนมัติ รองรับทั้งภาษาอังกฤษ (`en`) และภาษาไทย (`th`)

Verified verbatim from `prompts_list()` in `src/mcp_prompts.rs`:

| # | Prompt Name | Arguments (`*` = required) | What It Pre-Hydrates (EN / TH) |
|---|---|---|---|
| 1 | `second-brain-briefing` | `namespace`, `topic`, `lang` (`en`/`th`, default `en`) | Second Brain overview, up to 12 pinned memories, topic recall hits, latest 10 timeline entries, and top 5 GraphRAG community themes. *(บรีฟภาพรวมสมองที่สอง ความทรงจำปักหมุด ไทม์ไลน์ และธีมหลัก)* |
| 2 | `graphrag-deep-dive` | `query*`, `mode` (`local`/`global`/`hybrid`, default `hybrid`), `namespace` | Live local GraphRAG run with matched entities, edges, community reports, claims, and cited chunks for multi-hop reasoning. *(เจาะลึกหัวข้อด้วย GraphRAG พร้อมเอนทิตี ความสัมพันธ์ และอ้างอิง)* |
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
