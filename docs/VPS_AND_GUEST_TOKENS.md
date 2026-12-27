[← Back to README / กลับหน้าแรก](../README.md) · [Second Brain & MCP Guide](SECOND_BRAIN_MCP.md) · [Beyond-Paper Architecture](BEYOND_PAPER_ARCHITECTURE.md) · [NoseKnows VPS Guide (TH)](vps.md) · [Security Policy](../SECURITY.md)

# PanyaForge VPS Hosting, Scoped Guest Tokens & Security Hardening Guide

> **คู่มือการใช้งานและการรักษาความปลอดภัยระดับ Production บน VPS, ระบบ Guest Token แบบจำกัดสิทธิ์, การทำงานร่วมกับ NoseKnows แบบสองทิศทาง, SPDX License Gate และการป้องกันเชิงรุก (Phase 38) — Bilingual (EN + TH)**

---

## Overview / ภาพรวม

PanyaForge is designed as a **local-first, fail-closed Universal Second Brain** that can also be hosted safely on a private VPS behind a TLS-terminating reverse proxy. Every remote exposure surface—HTTP APIs, Streamable HTTP MCP (`/mcp`), OpenAI RAG/GraphRAG proxy (`/v1/*`), NoseKnows Markdown sync, SPDX corpus governance, and the live vault watcher—is protected by defense-in-depth invariants verified by `tests/security_penetration_tests.rs`.

> **สรุปภาษาไทย:** PanyaForge ออกแบบให้ทำงานแบบ **Local-First และ Fail-Closed เป็นค่าเริ่มต้น** แต่สามารถนำไปโฮสต์บน VPS ส่วนตัวหลัง Reverse Proxy (HTTPS/TLS) ได้อย่างปลอดภัยทุกจุด ตั้งแต่การบังคับ Master Token + Explicit Remote Bind Gate, ระบบ **Scoped Guest Tokens (`ReadOnly` / `ReadWrite`)**, การซิงก์ไฟล์ Markdown ร่วมกับ NoseKnows แบบสองทิศทาง, ระบบตรวจสอบสัญญาอนุญาต **SPDX Zero-Taint License Gate**, การลบโฟลเดอร์ต้องห้ามแบบลึก (Deep Exclude Purge) ไปจนถึงชุดป้องกันการโจมตีเชิงรุก **Phase 38**

```mermaid
flowchart TB
    Internet["Remote AI Clients (Claude / Codex / Gemini / OpenAI SDK)"]
    Proxy["TLS Reverse Proxy (Caddy / Traefik / Nginx)\nHTTPS :443 -> 127.0.0.1:7860\nPreserve Authorization & Mcp-Session-Id · Disable SSE Buffering"]

    subgraph Container["Docker Container (Dockerfile.panyaforge · UID 10001 panyaforge)"]
        Gate["Fail-Closed Remote Bind Guard\nRequires PANYAFORGE_TOKEN + PANYAFORGE_ALLOW_REMOTE_BIND=1"]
        MW["HTTP & MCP Security Middleware\nSecurity Headers · Origin Guard · Path Normalization · Constant-Time Bearer Auth"]
        Auth{"AuthContext"}
        Master["Master Token\nFull Admin + All Scopes"]
        RW["Guest (ReadWrite)\nIn-Scope Read/Write · No Admin"]
        RO["Guest (ReadOnly)\nIn-Scope Read Only · Zero Disk Writes"]
        Store["Persistent Volume /data (PANYAFORGE_HOME)\ntokens.json (0600) · exclude.json · memories/docs/RAG/Graph"]
    end

    Internet --> Proxy --> Gate --> MW --> Auth
    Auth --> Master --> Store
    Auth --> RW --> Store
    Auth --> RO --> Store
```

---

## 1. Fail-Closed VPS Hosting / การโฮสต์บน VPS แบบ Fail-Closed

### 1.1 Dual-Lock Non-Loopback Bind Guard

By default, `panyaforge serve` binds strictly to loopback (`127.0.0.1:7860`). Attempting to bind `--host 0.0.0.0` (or any non-loopback IPv4/IPv6 address) is **refused fail-closed** unless **both** runtime conditions are satisfied:

1. **Master Bearer Token is configured** via `PANYAFORGE_TOKEN` (also honors legacy fallback env vars `NOSEKNOWS_TOKEN` or `DATA_FACTORY_TOKEN`).
2. **Explicit remote-bind opt-in** is set via `PANYAFORGE_ALLOW_REMOTE_BIND=1` (or `true`). There is **no CLI flag bypass** for this gate.

> **ภาษาไทย:** โดยค่าเริ่มต้น `panyaforge serve` จะเปิดรับเฉพาะ `127.0.0.1` เท่านั้น หากสั่ง `--host 0.0.0.0` เซิร์ฟเวอร์จะปฏิเสธการรันทันที (Fail-Closed) เว้นแต่คุณจะตั้งค่า **ทั้งสองตัวแปร** พร้อมกันคือ `PANYAFORGE_TOKEN` (Master Token) และ `PANYAFORGE_ALLOW_REMOTE_BIND=1` เพื่อป้องกันการเผลอเปิดพอร์ตออกอินเทอร์เน็ตโดยไม่มีรหัสผ่าน

```bash
# Generate a 256-bit high-entropy Master Bearer token (never commit or bake into Docker images)
export PANYAFORGE_TOKEN="$(openssl rand -hex 32)"

# Refused (missing PANYAFORGE_ALLOW_REMOTE_BIND=1):
panyaforge serve --host 0.0.0.0 --port 7860 --no-open

# Accepted (BOTH PANYAFORGE_TOKEN and PANYAFORGE_ALLOW_REMOTE_BIND=1 present):
PANYAFORGE_ALLOW_REMOTE_BIND=1 \
PANYAFORGE_TOKEN="${PANYAFORGE_TOKEN}" \
panyaforge serve --host 0.0.0.0 --port 7860 --no-open
```

### 1.2 Hardened Multi-Stage Container (`Dockerfile.panyaforge`)

The repository ships a hardened two-stage container definition in [`Dockerfile.panyaforge`](../Dockerfile.panyaforge):

| Layer / Setting | Implementation Detail | Security Benefit / ประโยชน์ด้านความปลอดภัย |
|---|---|---|
| **Stage 1 (`builder`)** | `rust:1-slim-bookworm`, pure-Rust TLS (`reqwest` `rustls-tls`) & pure-Rust deflate (`zip`), cached dependency layer, `cargo build --release --locked && strip` | No OpenSSL/C-library attack surface; reproducible locked dependencies; minimal stripped binary |
| **Stage 2 (`runtime`)** | `debian:bookworm-slim` with only `ca-certificates`, `curl`, and stdlib `python3` (for bridges & CLI) | Minimal attack surface; zero compiler toolchain or build artifacts in production image |
| **Non-root User** | System user/group `panyaforge` (`UID 10001`, `GID 10001`, `--shell /usr/sbin/nologin`) | Container cannot escalate privileges or modify `/opt/panyaforge` (owned by `root`, read-only to `10001`) |
| **Persistent Volume** | `VOLUME ["/data"]`, `PANYAFORGE_HOME=/data`, `chmod 0750 /data` | All mutable state (memories, documents, RAG/Graph indexes, `tokens.json`, `exclude.json`) persists cleanly outside container layers |
| **Healthcheck** | `GET http://127.0.0.1:${PANYAFORGE_PORT:-7860}/api/health` every `30s` (`timeout 5s`, `start-period 10s`, `retries 3`) | Unauthenticated liveness probe on port `7860` without leaking secrets or requiring Bearer credentials |
| **Fail-Closed Defaults** | Default `CMD ["serve", "--port", "7860", "--no-open"]` binds loopback; **neither** `PANYAFORGE_TOKEN` nor `PANYAFORGE_ALLOW_REMOTE_BIND` is baked into `ENV` | Image is safe to publish or share; remote exposure requires explicit operator secrets at runtime |

#### Build & Run on a VPS

```bash
# 1. Build the release image
docker build -f Dockerfile.panyaforge -t panyaforge:latest .

# 2. Generate and store the master secret with 0600 permissions
(umask 077 && printf 'PANYAFORGE_TOKEN=%s\nPANYAFORGE_ALLOW_REMOTE_BIND=1\n' \
  "$(openssl rand -hex 32)" > /etc/panyaforge.env)

# 3. Run hardened container bound only to host loopback 127.0.0.1:7860 (behind TLS reverse proxy)
docker run -d \
  --name panyaforge \
  --restart unless-stopped \
  --cap-drop ALL \
  --security-opt no-new-privileges:true \
  -p 127.0.0.1:7860:7860 \
  -v panyaforge_data:/data \
  --env-file /etc/panyaforge.env \
  panyaforge:latest \
  serve --host 0.0.0.0 --port 7860 --no-open

# 4. Verify container health (unauthenticated) and Bearer auth enforcement (must return 401)
curl -fsS http://127.0.0.1:7860/api/health
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:7860/api/brain/overview
# Expected: 401
```

> **Tip / คำแนะนำ:** If you override `--port` (e.g., `--port 8080`), also pass `-e PANYAFORGE_PORT=8080` so the container `HEALTHCHECK` probes the matching port. For upstream standalone Python NoseKnows VPS setups (`NOSEKNOWS_TOKEN`, Ubuntu + Caddy, or Docker + Traefik), see [`vps.md`](vps.md).

### 1.3 Reverse Proxy HTTPS/TLS Configuration

Terminate TLS at **Caddy**, **Traefik**, or **Nginx**, and forward traffic over host loopback (`127.0.0.1:7860`) or a private Docker network. Always:
- Preserve `Authorization` and `Mcp-Session-Id` headers.
- Disable response buffering so Streamable HTTP MCP (`/mcp` SSE) and OpenAI proxy streaming (`/v1/chat/completions`) flush immediately.
- Never forward untrusted browser `Origin` headers for mutating routes (`localhost_origin_guard` rejects non-loopback and duplicate `Origin` headers with `403`).

**Caddy (`/etc/caddy/Caddyfile`):**

```caddyfile
brain.example.com {
    reverse_proxy 127.0.0.1:7860 {
        flush_interval -1
    }
}
```

**Nginx (`/etc/nginx/sites-available/panyaforge.conf`):**

```nginx
server {
    listen 443 ssl http2;
    server_name brain.example.com;

    ssl_certificate     /etc/letsencrypt/live/brain.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/brain.example.com/privkey.pem;

    client_max_body_size 16m;

    location / {
        proxy_pass http://127.0.0.1:7860;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Authorization $http_authorization;
        proxy_set_header Mcp-Session-Id $http_mcp_session_id;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 3600s;
    }
}
```

**HTTP Defensive Headers Attached Automatically (`security_headers_middleware`):**
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: no-referrer`
- `Content-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'`
- `DefaultBodyLimit`: `16 MiB` on general HTTP routes, `2 MiB` on `/mcp` JSON-RPC payloads (max `32` batched requests).

---

## 2. Scoped Guest Tokens (`ReadOnly` vs `ReadWrite` vs `Master`)

> **ภาษาไทย:** แทนที่จะแจก Master Token (`PANYAFORGE_TOKEN`) ให้กับเพื่อนร่วมทีม ลูกค้า หรือเอเจนต์ภายนอก คุณสามารถออก **Scoped Guest Token** ที่จำกัดได้ทั้ง **สิทธิ์ (`ReadOnly` หรือ `ReadWrite`)**, **Namespace/Scope ที่เข้าถึงได้** และ **วันหมดอายุ (TTL)** โดยตัว Token จริงจะแสดงครั้งเดียวตอนสร้าง และเก็บบนดิสก์เฉพาะค่าแฮช **SHA-256** เท่านั้น

### 2.1 Cryptographic Design & Storage Invariants

Implemented in `src/brain/tokens.rs`:
- **Token Format:** `pf_tok_<64 lowercase hex chars>` (256-bit CSPRNG entropy derived from two UUIDv4 values).
- **Zero Plaintext Persistence:** `<store>/brain/tokens.json` (written atomically with Unix `0o600` permissions, bounded to `4 MiB`) stores only `id`, `label`, a 10-character `token_prefix`, `token_sha256`, `scopes` (max `32` scopes, max `128` chars each), `permission`, `created_at`, optional `expires_at` (`1..=3650` days), `revoked`, and `last_used_at`.
- **Constant-Time Verification:** `constant_time_eq` compares digests without early returns using `std::hint::black_box`, preventing timing side channels.
- **Brute-Force Rate Limiting:** Per-prefix failure buckets cap authentication failures at **20 failures per 60 seconds** (up to `1,024` tracked buckets).
- **Strict Header Validation:** Rejects multiple `Authorization` headers, non-Bearer schemes, embedded whitespace, and ASCII control characters with `401 Unauthorized` + `WWW-Authenticate: Bearer`.
- **Fail-Closed Empty-Scope Rejection:** `narrow_scopes` strictly rejects any guest context with `scopes: []` across HTTP routes, MCP tools, MCP resources, and MCP prompts — a guest token can **never** silently widen to unscoped/global access.

### 2.2 Auth Context Tiers

| Auth Context | How Authenticated | Scope Access | Write Access | Admin / Host Tools |
|---|---|---|---|---|
| **`LocalOpen`** | Loopback HTTP with no master token & no `Authorization` header (or local stdio `panyaforge mcp`) | All namespaces | Full | Full |
| **`Master`** | `Authorization: Bearer <PANYAFORGE_TOKEN>` (or `NOSEKNOWS_TOKEN` / `DATA_FACTORY_TOKEN`) | All namespaces | Full | Full |
| **`Guest (ReadWrite)`** | `Authorization: Bearer pf_tok_...` (`permission: read_write`) | Strictly `allowed_scopes` only | In-scope brain/memory/blackboard/feedback writes only | **Blocked (`403` / `forbidden`)** |
| **`Guest (ReadOnly)`** | `Authorization: Bearer pf_tok_...` (`permission: read_only`, default) | Strictly `allowed_scopes` only | **Blocked (`403` / `forbidden`) + Zero Disk Writes** | **Blocked (`403` / `forbidden`)** |

### 2.3 Creating, Rotating & Revoking Guest Tokens

#### Option A: CLI (`panyaforge brain token`)

```bash
# 1. Create a ReadOnly guest token scoped strictly to "client-acme" (expires in 30 days)
panyaforge brain token --action create \
  --label "acme-readonly-bot" \
  --scope client-acme \
  --ttl-days 30

# 2. Create a ReadWrite guest token spanning two namespaces
panyaforge brain token --action create \
  --label "team-backend-rw" \
  --scope backend \
  --scope shared \
  --read-write \
  --ttl-days 90 \
  --json

# 3. List all guest tokens (shows metadata & token_prefix only — NEVER plaintext)
panyaforge brain token --action list

# 4. Rotate an active token (atomically revokes old token, mints new 256-bit secret, preserves label/scopes/permission/expires_at)
panyaforge brain token --action rotate --id tok-a1b2c3d4e5f6
# Or target by label:
panyaforge brain token --action rotate --label "acme-readonly-bot"

# 5. Revoke immediately by ID or label
panyaforge brain token --action revoke --id tok-a1b2c3d4e5f6
```

#### Option B: HTTP API (`/api/brain/tokens` — Master / LocalOpen Only)

Guest tokens attempting to call any `/api/brain/tokens*` route receive `403 Forbidden`.

```bash
# List token metadata (no plaintext secrets returned)
curl -H "Authorization: Bearer ${PANYAFORGE_TOKEN}" \
  https://brain.example.com/api/brain/tokens

# Create a scoped ReadOnly token (default permission is read_only)
curl -X POST https://brain.example.com/api/brain/tokens \
  -H "Authorization: Bearer ${PANYAFORGE_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "label": "client-acme-reviewer",
    "scopes": ["acme", "shared"],
    "permission": "read_only",
    "ttl_days": 30
  }'

# Rotate a token by ID (revokes old record, returns new plaintext_token once)
curl -X POST https://brain.example.com/api/brain/tokens/tok-a1b2c3d4e5f6/rotate \
  -H "Authorization: Bearer ${PANYAFORGE_TOKEN}"

# Revoke a token immediately
curl -X POST https://brain.example.com/api/brain/tokens/tok-a1b2c3d4e5f6/revoke \
  -H "Authorization: Bearer ${PANYAFORGE_TOKEN}"
```

#### Option C: Studio Governance Console (Web UI)

Open the PanyaForge Studio UI (`http://127.0.0.1:7860/` locally or via authenticated Master session) and switch to the **Second Brain & GraphRAG** tab's **Governance** card (`web/studio_governance.js`):
1. Open the **Scoped Guest Tokens** panel (`GET /api/brain/tokens`).
2. Enter a label, comma-separated namespaces/scopes, choose `ReadOnly` or `ReadWrite`, set optional TTL days, and click **Create Token** (`POST /api/brain/tokens`).
3. Copy the one-time `pf_tok_...` secret from the creation banner (it cannot be viewed again after dismissal).
4. Use the inline **Rotate** (`POST /api/brain/tokens/:id/rotate`) or **Revoke** (`POST /api/brain/tokens/:id/revoke`) buttons for zero-downtime key hygiene.

#### Connecting Remote AI Clients with a Scoped Guest Token

```bash
export PANYAFORGE_GUEST_TOKEN="pf_tok_<64hex>"

# Claude Code (Streamable HTTP MCP)
claude mcp add --scope user --transport http panyaforge-acme \
  https://brain.example.com/mcp \
  --header "Authorization: Bearer ${PANYAFORGE_GUEST_TOKEN}"

# Codex CLI
codex mcp add panyaforge-acme \
  --url https://brain.example.com/mcp \
  --bearer-token-env-var PANYAFORGE_GUEST_TOKEN

# Gemini CLI
gemini mcp add -s user -t http \
  -H "Authorization: Bearer ${PANYAFORGE_GUEST_TOKEN}" \
  panyaforge-acme https://brain.example.com/mcp
```

For full 12-client configuration snippets, see [Second Brain & MCP Guide](SECOND_BRAIN_MCP.md).

---

### 2.4 Exact Permission Matrix (HTTP, 62 MCP Tools, 31+5 Resources, 19 Prompts)

#### A. HTTP Route Authorization & Double-Slash Path Normalization

Before evaluating guest authorization, `normalize_route_path` (`src/server/mod.rs`) collapses repeated slashes (`//api/brain/tokens` -> `/api/brain/tokens`), strips trailing slashes, and matches admin prefixes case-insensitively. This blocks path-obfuscation bypasses such as `GET //api/brain/tokens` or `POST /api//brain/exclude/`.

| HTTP Route Category | `Master` / `LocalOpen` | `Guest (ReadWrite)` | `Guest (ReadOnly)` | Enforcement Notes |
|---|---|---|---|---|
| **Public / Exempt**: `GET /`, `GET /api/health`, `OPTIONS *` | `200` | `200` | `200` | Unauthenticated liveness & CORS preflight; `/mcp` enforces its own Bearer auth + JSON-RPC `-32001` |
| **Admin-Only Prefixes & Host/Repo Endpoints**: `/api/brain/{tokens,exclude,drafts,watch,consolidate,backup,ingest,export-noseknows}`, `/api/graph/{patch,build}`, `/api/rag/{index,raptor/build}`, `/api/code/impact/*`, `/api/bridge/{flywheel/run,benchmark,benchmark/latest,export*,eval,compare*}`, `/api/deploy/*`, `/api/finetune/*`, and `/api/hf/{download*,local,delete,cancel,license-check}` | Allowed | **`403 Forbidden`** | **`403 Forbidden`** | Blocked across all HTTP methods (double-slash and mixed-case normalized), preventing host-repo, unscoped benchmark, training/serving, and model-store access by guests |
| **Read-Only Scoped `POST` Endpoints** (`READ_ONLY_POST_PATHS`): `/api/rag/{query,pack,budget-pack,agentic,rerank,raptor/query,verify-answer}`, `/api/graph/{query,time-travel,explain-why}`, `/api/brain/{recall,start,verify-quote,sync-bundle/export}`, `/api/search/unified`, `/v1/{chat/completions,embeddings}`, `/api/corpus/{license-check,license-audit}` | Full | In-scope only (`403` on out-of-scope namespace, zero disk writes) | In-scope only (`403` on out-of-scope namespace) | Omitted namespace narrows automatically to guest's `allowed_scopes`; zero cross-scope leakage and zero lazy index persistence for `ReadOnly` guests |
| **Scoped Read `GET` Endpoints** (e.g., `/api/brain/beyond-paper/summary`, `/api/brain/blackboard`, `/api/brain/skills`, `/api/brain/workflows`, `/api/brain/knowledge-gaps`, `/api/bridge/feedback`, `/api/bridge/flywheel/ledger`, `/api/graph/decisions`, `/api/brain/memories`) | Full | In-scope only | In-scope only | Filtered strictly by `allowed_scopes`; out-of-scope query params return `403` |
| **Scoped Mutating Routes** (`POST/PUT/PATCH/DELETE` not in `READ_ONLY_POST_PATHS`, e.g., `/api/brain/memories`, `/api/brain/blackboard`, `/api/bridge/feedback`, `/api/brain/sync-bundle/import`) | Full | In-scope only (`403` on out-of-scope namespace) | **`403 Forbidden`** | `ReadOnly` guests cannot mutate any brain or feedback state |

#### B. 62 MCP Tools Permission Matrix (12 Core/Legacy + 50 Second Brain / Beyond-Paper / v5)

| MCP Tool Group (Total: 62) | Tools / Actions | `Master` / `LocalOpen` | `Guest (ReadWrite)` | `Guest (ReadOnly)` |
|---|---|---|---|---|
| **Host-Level Core Tools** (6 blocked for guests; note `panyaforge_collect`, `panyaforge_hf_download`, `panyaforge_train_start`, `panyaforge_deploy_start` are guarded host-level names alongside registered `panyaforge_show`, `factory_show`) | `panyaforge_show`, `factory_show`, plus host-level guard on `panyaforge_collect`, `panyaforge_hf_download`, `panyaforge_train_start`, `panyaforge_deploy_start` | Allowed | **`forbidden`** | **`forbidden`** |
| **Mutating Core Tools** (4 mutating + 1 conditional `save_files: true`) | `panyaforge_log`, `factory_log`, `panyaforge_preprocess`, `panyaforge_export`, plus conditional `panyaforge_deploy_plan` when `save_files: true` | Allowed | Allowed (scoped where applicable) | **`forbidden`** |
| **Read-Only Core Tools** (5 read-only + 1 conditional `save_files: false`) | `panyaforge_search`, `factory_search` (scoped via `unified_search_scoped`), `panyaforge_status`, `panyaforge_hf_catalog`, `panyaforge_local_models`, plus conditional `panyaforge_deploy_plan` when `save_files: false` | Allowed | Allowed (scoped) | Allowed (scoped) |
| **Admin-Only Brain Tools** (8 registered + 2 guarded legacy/admin names) | `panyaforge_token_manage`, `panyaforge_brain_exclude`, `panyaforge_brain_learn`, `panyaforge_brain_review`, `panyaforge_brain_ingest`, `panyaforge_brain_watch_sync`, `panyaforge_graph_build`, `panyaforge_rag_index`, plus guarded legacy/admin names `panyaforge_brain_backup`, `panyaforge_brain_sync` | Allowed | **`forbidden`** | **`forbidden`** |
| **Admin-Only Actions on Multi-Action Tools** (7 tools) | `panyaforge_brain_consolidate` (`action=consolidate`), `panyaforge_brain_skills` (`save=true`), `panyaforge_raptor_query` (`action=build`), `panyaforge_code_impact` (`action=build`), `panyaforge_flywheel_run` (`action=run`, or `action=mine` with `write_datasets=true && !dry_run`), `panyaforge_run_benchmark` (`action=run`), `panyaforge_hippo_graph` (`action=build\|plasticity_train\|plasticity_reset`) | Allowed | **`forbidden`** | **`forbidden`** |
| **Mutating Brain Tools & Actions** (7 tools + 3 actions) | `panyaforge_brain_remember`, `panyaforge_brain_remember_batch`, `panyaforge_brain_update`, `panyaforge_brain_forget`, `panyaforge_blackboard_post`, `panyaforge_bridge_export_dataset`, `panyaforge_bridge_export_mcp_sft`; plus `panyaforge_blackboard_read` (`resolve_id` set), `panyaforge_feedback_log` (`action=log`), `panyaforge_sync_bundle` (`action=import`) | Allowed | In-scope only (`forbidden` outside `allowed_scopes`) | **`forbidden`** |
| **Scoped Read-Only Brain / RAG / Graph / Beyond-Paper / v5 Tools** (remaining read tools & read actions) | `panyaforge_brain_recall`, `panyaforge_brain_start`, `panyaforge_brain_timeline`, `panyaforge_brain_overview`, `panyaforge_brain_conflicts`, `panyaforge_brain_verify_quote`, `panyaforge_rag_query`, `panyaforge_rag_pack`, `panyaforge_rag_similar`, `panyaforge_rag_agentic`, `panyaforge_raptor_query` (`query`), `panyaforge_budget_pack`, `panyaforge_verify_answer`, `panyaforge_graph_query`, `panyaforge_graph_neighbors`, `panyaforge_graph_path`, `panyaforge_graph_communities`, `panyaforge_graph_bridges`, `panyaforge_graph_time_travel`, `panyaforge_explain_why`, `panyaforge_code_impact` (`blast_radius`/`orphans`/`hotspots`/`recommend_tests`/`trace`), `panyaforge_blackboard_read` (no `resolve_id`), `panyaforge_brain_skills` (`save=false`), `panyaforge_brain_consolidate` (`mine_workflows`/`detect_gaps`), `panyaforge_feedback_log` (`action=list`), `panyaforge_flywheel_run` (`ledger`/`mine` dry-run), `panyaforge_run_benchmark` (`latest`), `panyaforge_sync_bundle` (`export` / dry-run), `panyaforge_unified_search`, `panyaforge_bridge_eval`, `panyaforge_bridge_compare_modes`, `panyaforge_corpus_catalog`, `panyaforge_corpus_license_check`, `panyaforge_hippo_graph` (`stats`/`query`/`conductance`/`wave2`/`predict_links`/`supernodes`/`plasticity`), `panyaforge_prospective_prefetch` (see Table E) | Full | In-scope only | In-scope only (**Zero Disk Writes**) |

> **Zero Disk Writes Guarantee for `ReadOnly` Guests:** When `!auth.can_write()`, PanyaForge not only blocks every mutating tool and action, it also routes `panyaforge_rag_query`, `panyaforge_rag_pack`, and `panyaforge_rag_similar` through **in-memory scoped retrieval** (`query_rag_scoped_in_memory`, `similar_chunks_scoped_in_memory`) rather than lazily building or persisting index files to disk. Dry-run `panyaforge_sync_bundle` imports also perform strictly zero disk writes.

#### C. 31 Static MCP Resources + 5 URI Templates

| Resource Tier | URIs (`panyaforge://...`) | `Master` / `LocalOpen` | `Guest (ReadWrite / ReadOnly)` |
|---|---|---|---|
| **Admin-Only Static Resources (9)** | `brain/drafts`, `brain/profile`, `brain/recent`, `brain/graph/summary`, `brain/graph/health`, `brain/graph/bridges`, `brain/memory-stats`, `brain/conflicts`, `brain/readiness` | Full JSON | **`forbidden: resource requires master or local access`** |
| **Restricted Host Code-Impact Topology (1)** | `brain/code/hotspots` | Full host repo hotspots & Tarjan circular dependencies | **Restricted stub**: `{"uri": "...", "restricted": true, "hotspots": [], "circular_dependencies": []}` — never leaks host repository paths or filenames |
| **Scoped Static Resources (21)** | `brain/overview`, `brain/start`, `brain/blackboard`, `brain/contradictions`, `brain/skills`, `brain/raptor/summary`, `brain/decisions`, `brain/flywheel/ledger`, `brain/benchmark/latest`, `brain/budget/profiles`, `brain/guardrails/rules`, `brain/workflows`, `brain/gaps`, `brain/graph/mermaid`, `brain/graph/hippo-stats`, `brain/graph/predicted-links`, `brain/graph/plasticity`, `brain/rag/prospective-readiness`, `brain/memories`, `brain/memories/markdown`, `corpus/catalog` | Full | Strictly narrowed to `allowed_scopes`; empty-scope guests fail closed; zero disk writes for `ReadOnly` guests; URI control chars, backslashes, and `..` traversal rejected |
| **Dynamic URI Templates (5)** | `brain/memories/{namespace}`, `brain/entity/{key}`, `brain/document/{id}`, `brain/community/{id}`, `brain/similar/{chunk_id}` | Full | Checked against `auth.can_access_scope(...)` / `allowed_scopes`; out-of-scope namespace or document returns `forbidden` |

#### D. 19 Bilingual MCP Prompts

All **19** registered prompts (`second-brain-briefing`, `graphrag-deep-dive`, `rag-grounded-answer`, `finetune-from-brain`, `project-handoff`, `daily-second-brain-digest`, `debug-with-brain`, `obsidian-knowledge-synthesis`, `session-start-briefing`, `review-learned-rules`, `resolve-belief-contradictions`, `sleep-consolidation-review`, `pre-edit-blast-radius`, `close-feedback-flywheel`, `benchmark-beyond-paper`, `sync-brain-bundle`, `pr-change-risk-and-tests`, `verify-claims-and-citations`, `close-knowledge-gaps`) enforce:
- **Fail-closed scope validation** via `narrow_scopes` (including rejecting empty-scope `scopes: []` guests).
- **Explicit `namespace` / `scope` argument narrowing**: if a guest passes an out-of-scope `namespace` or `scope` argument, `get_prompt_scoped` rejects it before invoking any prompt builder.
- **Input hygiene**: rejects NUL bytes in prompt names, argument keys, and argument values; strips BiDi control overrides; redacts secrets from all error messages.

#### E. Phase 41–48 Neuro-Hippocampal v5 Route & Guest-Scope Matrix

All Phase 41–48 Neuro-Hippocampal v5 HTTP routes, OpenAI proxy virtual models, and MCP tools enforce fail-closed scope isolation, double-slash path normalization, and **ZERO disk writes** for `ReadOnly` guests:

| Surface / Endpoint or MCP Tool | `Master` / `LocalOpen` | `Guest (ReadWrite)` | `Guest (ReadOnly)` | Scope & Enforcement Notes |
|---|---|---|---|---|
| **Hippocampal Graph Read `GET`**: `GET /api/graph/hippo/{stats,supernodes,plasticity}` | `200 OK` (Full) | `200 OK` (In-scope) | `200 OK` (In-scope) | Strict namespace filtering to `allowed_scopes`; out-of-scope requests return `403 Forbidden`; **ZERO disk writes** |
| **Hippocampal Graph Read `POST`**: `POST /api/graph/hippo/{query,conductance,predict-links,wave2}` | `200 OK` (Full) | `200 OK` (In-scope) | `200 OK` (In-scope) | Read-only scoped `POST` routes; strict namespace filtering; **ZERO disk writes** |
| **Prospective Memory Prefetch**: `POST /api/rag/prospective` | `200 OK` (Full) | `200 OK` (In-scope) | `200 OK` (In-scope) | Strict namespace filtering & **ZERO disk writes**; sets `code_blast_hint.omitted_for_scope = true` for guests so host repository blast-radius hints never leak |
| **OpenAI Proxy v5 Virtual Models**: `POST /v1/chat/completions` (`panyaforge-hippo`, `panyaforge-prospective`) | `200 OK` (Full) | `200 OK` (In-scope) | `200 OK` (In-scope) | Retrieval narrowed strictly to guest `allowed_scopes`; **ZERO disk writes** |
| **MCP v5 Read Tools**: `panyaforge_hippo_graph` (read actions) & `panyaforge_prospective_prefetch` | Allowed (Full) | Allowed (In-scope) | Allowed (In-scope) | Strict namespace filtering, fail-closed on empty/out-of-scope namespaces, **ZERO disk writes** (`code_blast_hint.omitted_for_scope = true` for guests) |
| **Hippocampal Graph Admin `POST`**: `POST /api/graph/hippo/build`, `POST /api/graph/hippo/plasticity/train`, `POST /api/graph/hippo/plasticity/reset` | Allowed | **`403 Forbidden`** | **`403 Forbidden`** | Admin-only graph/plasticity build, training, and reset routes; blocked for all guest tokens |
| **MCP v5 Admin Actions**: `panyaforge_hippo_graph` actions `build`, `plasticity_train`, `plasticity_reset` | Allowed | **`403 Forbidden`** (`forbidden`) | **`403 Forbidden`** (`forbidden`) | Admin-only MCP actions; blocked for all guest tokens regardless of `ReadOnly` / `ReadWrite` permission |

---

## 3. Bidirectional NoseKnows Markdown Interoperability / การทำงานร่วมกับ NoseKnows แบบสองทิศทาง

> **ภาษาไทย:** PanyaForge รองรับการนำเข้าและส่งออกโน้ต Markdown รูปแบบเดียวกับ NoseKnows (`~/.noseknows/brain/notes/`) และ Obsidian แบบไป-กลับเต็มรูปแบบ รวมถึงการส่งออก **Skills และ Workflows** ไปยัง `workflows/*.md` พร้อมการป้องกัน YAML Frontmatter Injection และการปิดบังความลับอัตโนมัติ ซึ่งสามารถนำไปให้สคริปต์ Python `brain.py` ของ NoseKnows ทำดัชนี **SQLite FTS5** และค้นหาได้ทันที

### 3.1 Importing NoseKnows Notes (`ingest-noseknows`)

Imports plain-Markdown notes from `~/.noseknows` (or any custom `--path`), preserving scopes (`notes/scopes/<scope>/*.md`), YAML frontmatter metadata (`type`, `tags`, `source`, `said`, `created`), and redacting secrets/PII by default.

```bash
# CLI: ingest from default ~/.noseknows
panyaforge brain ingest-noseknows

# CLI: ingest from an explicit NoseKnows directory with JSON report
panyaforge brain ingest-noseknows --path /srv/noseknows --json

# HTTP API (Master / LocalOpen):
curl -X POST https://brain.example.com/api/brain/ingest-noseknows \
  -H "Authorization: Bearer ${PANYAFORGE_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"path": "/data/noseknows-import", "redact_pii": true}'
```

### 3.2 Exporting Memories, Docs & Workflows (`export-noseknows` & `workflows/*.md`)

```bash
# CLI: export active memories into <out_dir>/notes (default: redact secrets ON)
panyaforge brain export-noseknows --out-dir ./nk-export

# CLI: export a single namespace + non-memory ingested documents
panyaforge brain export-noseknows \
  --out-dir ./nk-export \
  --scope engineering \
  --include-docs \
  --json

# HTTP API (Master / LocalOpen):
curl -X POST https://brain.example.com/api/brain/export-noseknows \
  -H "Authorization: Bearer ${PANYAFORGE_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"out_dir": "/data/nk-export", "scope": "engineering", "include_docs": false, "redact_secrets": true}'
```

**Mapping & Layout Rules (`src/brain/export_noseknows.rs`):**
- **Namespaces -> Directories:** `default` and `shared` write to `<out_dir>/notes/<slug>.md`; project namespaces write to `<out_dir>/notes/scopes/<scope>/<slug>.md`.
- **Memory Kinds -> NoseKnows `type`:** `Preference`, `Decision`, or `#standing_rule`-tagged memories export as `rule`; `BugFix` and `Procedural` export as `lesson`; all other memories and ingested documents export as `fact`.
- **Skills & Recurring Workflows (`workflows/*.md`):** `export_skills_and_workflows_to_noseknows_md` writes mined procedural `SkillPlaybook`s and recurring `MinedWorkflow`s into `<dest_dir>/workflows/` as YAML-frontmatter Markdown files (with fail-closed scope isolation, atomic writes, and collision-free Thai-grapheme-safe slugs).
- **Filename & Path Safety:** Rejects `..` traversal, NUL/control/BiDi path characters, and symlink export directories (`ensure_not_symlink_dir`); avoids Windows reserved filenames (`CON`, `PRN`, `AUX`, `NUL`, `COM0..9`, `LPT0..9`); never cuts mid-Thai combining mark cluster when truncating long slugs.

### 3.3 YAML Frontmatter Injection Defense & Secret Redaction

- **YAML Injection Defense:** Both `single_line_text` and `sanitize_yaml_quoted_scalar` strip NUL (`\0`), C0 control chars, carriage returns (`\r`), Unicode line/paragraph separators (`U+2028`, `U+2029`), and BiDi overrides (`U+061C`, `U+200E..U+200F`, `U+202A..U+202E`, `U+2066..U+2069`). Quotes, colons, `#` comments, and multiline `said:` quotes are serialized safely so untrusted note titles or quotes can never break out of `---` YAML frontmatter blocks or inject arbitrary keys.
- **Automatic Secret Redaction:** Enabled by default (`redact_secrets: true`) across titles, note bodies, tags, `source`, `said:` quotes, skill steps, and workflow pitfalls—replacing tokens such as `sk-live-...`, GitHub PATs, AWS keys, and Bearer headers with `[REDACTED]`.

### 3.4 Live Python `brain.py` FTS5 Verification

Exported trees (including `<notes_dir>/scopes/<scope>/*.md` and `<notes_dir>/workflows/*.md`) are 100% compatible with upstream NoseKnows Python `brain.py` SQLite FTS5 indexing—verified end-to-end in `tests/noseknows_roundtrip_tests.rs` (`e2e_noseknows_python_brain_indexes_panyaforge_exported_notes` and `e2e_skills_and_workflows_export_to_noseknows_md_and_python_fts5_search`):

```bash
# Point upstream NoseKnows Python brain.py at PanyaForge's exported tree and rebuild FTS5 index
NOSEKNOWS_HOME=/path/to/nk-export python3 factory.py brain build
NOSEKNOWS_HOME=/path/to/nk-export python3 factory.py brain search "cargo clippy"
```

---

## 4. Zero-Taint SPDX License Gate & Deep Folder Exclusion / ระบบคัดกรองสัญญาอนุญาต SPDX และการลบโฟลเดอร์ต้องห้ามแบบลึก

### 4.1 Zero-Taint SPDX License Gate (`corpus license-check`)

> **ภาษาไทย:** ก่อนนำชุดข้อมูลเข้าสู่กระบวนการ Fine-Tuning หรือ RAG คุณสามารถตรวจสอบสัญญาอนุญาตและความเสี่ยง **Distillation Taint** (เช่น ข้อมูลที่สังเคราะห์จาก GPT-4 / Claude / ShareGPT / ข้อห้าม No-Distillation) ด้วยตัวแยกวิเคราะห์ **SPDX แบบ Recursive-Descent** ใน Pure Rust

```bash
# Commercial-safe SPDX dual-license check
panyaforge corpus license-check \
  --dataset "my-org/thai-code-clean" \
  --license "(MIT OR Apache-2.0) AND CC-BY-4.0"

# Copyleft / ShareAlike (held for RAG-only by default; requires --allow-share-alike for weights)
panyaforge corpus license-check \
  --dataset "wikipedia-th" \
  --license "CC-BY-SA-4.0" \
  --rag-only

# Distillation taint check (ALWAYS Quarantined even if declared license is MIT)
panyaforge corpus license-check \
  --dataset "synthetic-chat" \
  --license "MIT" \
  --notes "Distilled from GPT-4 and ShareGPT dialogues" \
  --json
```

**HTTP & MCP Access:** `POST /api/corpus/license-check`, `POST /api/corpus/license-audit`, `POST /api/hf/license-check`, MCP tool `panyaforge_corpus_license_check`, and the **License Gate Check** card in the Studio Governance Console.

| License Tier (`tier`) | Examples | `allowed_for_training` | `allowed_for_rag` | `distillation_taint_risk` |
|---|---|---|---|---|
| `free_commercial` | `MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `CC0-1.0`, `CC-BY-4.0`, `ISC`, `Unlicense`, `ODC-BY`, `NVIDIA-Open-Model-License` | `true` | `true` | `false` |
| `share_alike` | `CC-BY-SA-4.0`, `GPL-*`, `AGPL-*`, `LGPL-*`, `MPL-2.0`, `ODbL` | `false` (unless `allow_share_alike=true`) | `true` | `false` |
| `non_commercial` | `CC-BY-NC*`, `Llama-*`, `research-only`, `academic-only` (and Thai markers) | `false` (unless `allow_non_commercial=true`) | Controlled by policy | `false` |
| `rag_only` | `CC-BY-ND`, `no-derivative`, `do not train`, `no-distillation` | **`false` (never)** | Conditional | `true` |
| `quarantined` | `gpt-4`, `sharegpt`, `claude output`, `openai terms`, `gemini generated`, `weight-trap`, `proprietary`, `all rights reserved` | **`false` (never)** | **`false`** | **`true`** |
| `unknown` | Unrecognized identifier, malformed SPDX, or depth > `MAX_SPDX_DEPTH` | **`false` (fail-closed)** | **`false` (fail-closed)** | `false` |

**Recursive-Descent SPDX Parser & Stealth Evasion Defense (`src/corpus/license_gate.rs`):**
- **Expression Semantics:** `AND` evaluates to the **strictest** tier across clauses; `OR` chooses the most permissive clean branch; `WITH` handles license exceptions. Any distillation taint in `dataset_name`, `license`, or `notes` **always overrides permissive dual-licenses and fails closed**.
- **Stack-Exhaustion Protection (`MAX_SPDX_DEPTH = 32`):** Deeply nested parentheses (tested up to **5,000 nested `(`...`)`** in `test_phase38_license_gate_survives_5000_nested_parens_and_bidi_taint`) terminate cleanly without stack overflow and fail closed as `unknown`.
- **BiDi & Soft-Hyphen Taint Stripping:** `is_stealth_control_char` + `sanitize_unicode` strip soft hyphen (`U+00AD`), Arabic Letter Mark (`U+061C`), zero-width characters (`U+200B..=U+200F`, `U+2060..=U+206F`, `U+FEFF`), and BiDi overrides (`U+202A..=U+202E`) followed by Unicode NFC normalization—so adversarial obfuscations like `sha\u{00AD}regpt` or `g\u{202E}pt-4` are caught and quarantined deterministically. Legitimate open-weight carve-outs (e.g., `openai whisper`) avoid false positives.

### 4.2 Deep Folder Exclusion (`brain exclude` & `purge_excluded_everywhere`)

> **ภาษาไทย:** เมื่อมีโฟลเดอร์งานลูกค้าหรือโฟลเดอร์ความลับที่ไม่ต้องการให้ PanyaForge อ่าน ค้นหา หรือเก็บตกค้างในดัชนีใด ๆ ใช้ `panyaforge brain exclude <FOLDER> --purge` เพื่อบล็อกโฟลเดอร์และกวาดล้างข้อมูลที่เกี่ยวข้องออกจากทุกชั้นของระบบในคำสั่งเดียว

```bash
# List excluded folders (merges <store>/brain/exclude.json and legacy <store>/exclude.txt)
panyaforge brain exclude

# Exclude a folder from future ingestion/collection/watching
panyaforge brain exclude /Users/me/clients/secret-project

# Exclude AND deep-purge existing derived artifacts across all 12 stores
panyaforge brain exclude /Users/me/clients/secret-project --purge --json

# Remove a folder from the exclusion list (also cleans legacy exclude.txt)
panyaforge brain exclude /Users/me/clients/secret-project --remove
```

**HTTP & MCP Access:** `GET/POST/DELETE /api/brain/exclude` (Master/LocalOpen only), MCP tool `panyaforge_brain_exclude` (Admin-only), and the **Excluded Folders** panel in the Studio Governance Console.

**Path-Matching Invariants (`src/brain/exclude.rs`):**
- Strict path-component boundaries (`Path::starts_with`): excluding `/tmp/app` blocks `/tmp/app/main.rs` but never blocks `/tmp/app2/main.rs`.
- Resolves nested and dangling symlink chains up to `MAX_SYMLINK_FOLLOWS = 40`, normalizes macOS `/var` <-> `/private/var` and Unicode NFC/NFD paths, and rejects NUL, control characters, BiDi overrides, and raw `..` traversal persistence.

**12 Stores Swept by `--purge` (`purge_excluded_everywhere`):**

| # | Store / Artifact | Action on `--purge` |
|---|---|---|
| 1 | `documents.jsonl` | Evicts all ingested documents whose source/metadata resolves inside the excluded folder (including symlinked paths) |
| 2 | `chunks.jsonl` | Removes all child chunks linked to evicted documents or excluded paths |
| 3 | **BM25 Lexical Index** | Evicts every removed `chunk_id` via `crate::rag::remove_chunk_from_indexes` |
| 4 | **Vector Index** | Evicts every removed `chunk_id` via `crate::rag::remove_chunk_from_indexes` |
| 5 | **Learning Drafts (`drafts.jsonl`)** | Prunes pending rule/lesson drafts originating from the excluded folder (`prune_drafts_for_folder` + `prune_remaining_excluded_drafts`) |
| 6 | **Retrieval Feedback (`evals/retrieval_feedback.jsonl`)** | Prunes feedback records referencing removed chunk IDs or excluded folder paths (`prune_excluded_retrieval_feedback`) |
| 7 | **Multi-Agent Blackboard (`brain/blackboard.json`)** | Prunes working-memory blackboard entries referencing the excluded folder (`prune_excluded_blackboard_entries`) |
| 8 | **Knowledge Graph (`graph/graph.json`)** | Patches out evicted documents/chunks and recomputes PageRank & hierarchical communities when present on disk (`prune_excluded_graph`) |
| 9 | **Hippo Dual-Graph (`graph/hippo_dual_graph.json`)** | Patches out excluded passages and documents from the v5 Neuro-Hippocampal dual-graph when present on disk (`prune_excluded_hippo_dual_graph`) |
| 10 | **Hebbian Synaptic Weights (`graph/synaptic_weights.json`)** | Purges learned synaptic edges referencing excluded passages or chunks when present on disk (`prune_excluded_synaptic_weights`) |
| 11 | **RAPTOR Summary Tree (`rag/raptor_tree.json`)** | Refreshes or removes the persisted hierarchical RAPTOR summary tree after purge when present on disk (`refresh_raptor_tree_after_purge`) |
| 12 | **Code Impact Graph (`graph/code_impact.json`)** | Prunes excluded files, symbols, dependency edges, and route/tool mappings when present on disk (`prune_excluded_code_impact`) |

> **Explicit Memory Preservation:** User-authored explicit memories in `memories.jsonl` are **never silently deleted** by folder exclusion; instead, `DeepExcludePurgeReport.quoting_memories` explicitly lists any active memories that still quote a purged folder so you can review or forget them intentionally.

---

## 5. Adversarial Hardening Checklist (Phase 38) / รายการตรวจสอบความแข็งแกร่งเชิงรุก (Phase 38)

> **ภาษาไทย:** ใน Phase 38 ระบบได้รับการทดสอบเจาะระบบจำลอง (Penetration Testing) และปิดช่องโหว่เชิงลึกครบทั้ง 4 มิติ ได้แก่ SSRF, Symlink/TOCTOU, Token/Scope Isolation และ Malformed/Tampered Payloads โดยมีชุดทดสอบอัตโนมัติใน `tests/security_penetration_tests.rs`

### 5.1 SSRF Defense (`validate_upstream_url` & `validate_embedding_endpoint`)

Implemented in `src/bridge/proxy.rs` and `src/rag/vector.rs`:
- [x] **Loopback-only by default:** Remote upstreams are rejected unless `PANYAFORGE_ALLOW_REMOTE_PROXY=1` (or embedding remote opt-in) is explicitly enabled.
- [x] **Scheme & Authority Hygiene:** Allows only canonical `http://` and `https://`; rejects embedded credentials (`user:pass@`), userinfo smuggling (`localhost@169.254.169.254`, `\@`, `%40`), query strings, fragments, port `0`, and non-canonical IPv4 encodings (decimal, hex, octal, short dotted).
- [x] **CRLF / Header Injection Blocking:** Rejects raw and percent-encoded control characters (`\r`, `\n`, `\0`, `%0d`, `%0a`), whitespace, and Unicode BiDi controls anywhere in the URL.
- [x] **Always-Blocked Metadata, Private & Transition IPv6 Ranges** (blocked even when `allow_remote=true`):
  - Cloud metadata & link-local: `169.254.0.0/16` (AWS/GCP/Azure IMDS), `fe80::/10`, `fec0::/10`
  - CGNAT / Alibaba Cloud metadata: `100.64.0.0/10` (`100.100.100.200`)
  - RFC1918 private networks (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), unspecified (`0.0.0.0/8`, `::`), broadcast/multicast/reserved (`240.0.0.0/4`)
  - IPv6 ULA / AWS EC2 IMDSv2: `fc00::/7` (`fd00:ec2::254`)
  - IPv4-mapped & transition IPv6 bypasses: `::ffff:0:0/96`, deprecated IPv4-compatible `::/96`, IPv4-translated `::ffff:0:0:0/96`, NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`), **`6to4` (`2002::/16`)**, **`Teredo` (`2001::/32`)**, and discard-only `100::/64`.

### 5.2 Symlink Escape & TOCTOU `(dev, ino)` Watcher Guard

Implemented in `src/brain/watcher.rs`, `src/config.rs` (`verify_within_base`), and `src/brain/sync_bundle.rs`:
- [x] **Bounded Non-Symlink Traversal:** Live vault watcher enforces `max_depth(8)`, `follow_links(false)`, max `64` watch roots, max `2,000` files, max `2 MiB` per file, and skips `.git`, `node_modules`, `target`, `.venv`, and excluded folders (`exclude.json`).
- [x] **Canonical Root Containment (`verify_within_base`):** Every watched directory and candidate file is canonicalized and verified to stay strictly within its watch root—preventing symlink directory/file escapes.
- [x] **Unix TOCTOU `(dev, ino)` Verification:** Before hashing or reading a file, the watcher calls `fs::symlink_metadata(path)` (rejecting symlinks and oversized files), opens the `File`, calls `file.metadata()` on the open descriptor, and asserts `open_meta.dev() == meta.dev() && open_meta.ino() == meta.ino()`. If an attacker swaps a regular file for a symlink or different inode between `stat` and `open`, the read aborts safely.
- [x] **Sync Bundle & Export Hardening:** `write_sync_bundle_file`, `read_sync_bundle_file`, and NoseKnows exporters reject live and dangling symlink targets, `..` traversal, NUL bytes, unsupported `format_version` values, and 1-byte SHA-256 payload/digest tampering.

### 5.3 Penetration Test Suite (`tests/security_penetration_tests.rs`)

All 5 adversarial integration suites run in isolated temporary stores against ephemeral `127.0.0.1:0` Axum servers (using `.no_proxy()` HTTP clients, never touching `~/.panyaforge` or `~/.noseknows`):

| # | Test Function | Verified Security Invariants |
|---|---|---|
| 1 | `pentest_http_guest_cross_scope_and_privilege_escalation_matrix` | Blocks `ReadOnly` & `ReadWrite` guests on admin/double-slash routes (`403`), rejects cross-scope reads/writes (`403`), and proves zero `TOP_SECRET_SENTINEL_38` leakage across 12+ scoped GET/POST endpoints |
| 2 | `pentest_mcp_scoped_tools_resources_and_prompts_isolation` | Verifies admin MCP tool rejection, scoped resource isolation, restricted host `brain/code/hotspots` (`restricted: true`, zero host path leakage), fail-closed empty-scope rejection, URI traversal rejection, and prompt scope enforcement |
| 3 | `pentest_secret_exfiltration_and_prompt_injection_redaction` | Proves embedded secrets (e.g., OpenAI/live keys) are redacted across memory storage, MCP JSON-RPC error payloads, adaptive context packing, and NoseKnows exports |
| 4 | `pentest_tampered_sync_bundle_and_path_traversal_defense` | Proves 1-byte payload/SHA-256 tamper rejection, `format_version: 99` rejection, and `..` / NUL path traversal rejection across sync bundles, NoseKnows workflow exports, and `add_excluded_folder` |
| 5 | `pentest_http_malformed_nul_and_oversized_payload_rejection` | Fires malformed JSON, NUL bytes, empty required fields, and oversized payloads at 5 critical POST endpoints, verifying clean `400 Bad Request` responses and uninterrupted `200 OK` server health |

#### Running the Security Verification Suite

```bash
# Run the full Phase 38 adversarial penetration test suite
cargo test --test security_penetration_tests

# Run targeted unit checks for SSRF, SPDX depth/BiDi, exclude symlinks, tokens, and NoseKnows roundtrip
cargo test --test noseknows_roundtrip_tests
cargo test test_phase38_
```

---

## Related Documentation / เอกสารที่เกี่ยวข้อง

- [`Dockerfile.panyaforge`](../Dockerfile.panyaforge) — Multi-stage hardened Rust + Python container definition for VPS hosting
- [`SECOND_BRAIN_MCP.md`](SECOND_BRAIN_MCP.md) — Universal Second Brain & 12-client MCP configuration guide
- [`BEYOND_PAPER_ARCHITECTURE.md`](BEYOND_PAPER_ARCHITECTURE.md) — Beyond-Paper retrieval, GraphRAG, code-impact, and flywheel architecture
- [`vps.md`](vps.md) — Upstream NoseKnows standalone VPS deployment guide (Thai)
- [`SECURITY.md`](../SECURITY.md) — Vulnerability disclosure policy and security reporting instructions
