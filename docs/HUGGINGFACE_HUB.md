# PanyaForge HuggingFace Model Hub Guide

> **คู่มือการใช้งานศูนย์ดาวน์โหลดโมเดล HuggingFace บน PanyaForge (ปัญญาฟอร์จ)**
> 1-click Web UI downloads, pure-Rust resumable engine with SHA-256 verification, and unified local model inventory across PanyaForge, legacy MLX, and HuggingFace cache.

---

## 1. 1-Click Model Downloads in the Web UI

Start the PanyaForge studio server (`panyaforge serve`) and open the **HuggingFace Model Hub** view. You can start a resumable local download from four entry points:

1. **Recommendation Cards (การ์ดแนะนำโมเดลทั่วแอป)**
   - Every model recommendation card—including hardware-matched recommendations and the 3D Factory view—includes a direct **ปุ่มดาวน์โหลดโมเดลจาก HuggingFace** (*Download from HuggingFace*) button that queues the recommended repository immediately.
2. **Curated Thai & Global Catalog (แคตตาล็อกโมเดลคัดสรร 15 รุ่น พร้อม 6 ตัวกรองด่วน)**
   - Pre-vetted bilingual (Thai + English) catalog spanning SCB 10X Typhoon, Qwen2.5 (BF16, AWQ, Coder, MLX), Gemma 3 (BF16, MLX, GGUF), DeepSeek-R1-Distill, BAAI `bge-m3`, and Meta Llama 3.2 (gated).
   - Filter instantly with the **6 category quick-filters**:

| Filter Key | UI Pill Label | What It Matches |
|---|---|---|
| `all` | **All** | All 15 curated Thai & global models |
| `thai` | **Thai Typhoon** | Thai-native & Thai-strong models (`scb10x/typhoon2.1-gemma3-4b`, `12b`, `typhoon-ocr-7b`, `typhoon-asr-realtime`, `Qwen2.5`, `bge-m3`) |
| `rtx` | **RTX AWQ/vLLM** | CUDA/RTX serving models (`vllm`, `sglang`, `tensorrt_llm`, `exllama_v2`, including `Qwen2.5-7B/14B-Instruct-AWQ`) |
| `mlx` | **Apple MLX** | Apple Silicon 4-bit MLX models (`mlx-community/Qwen2.5-7B-Instruct-4bit`, `mlx-community/gemma-3-4b-it-4bit`, `typhoon-ocr-7b`, `typhoon-asr-realtime`) |
| `gguf` | **GGUF/Ollama** | Universal quantized models for `llama.cpp` and Ollama (e.g. `bartowski/gemma-3-4b-it-GGUF`) |
| `multimodal` | **OCR & ASR** | Vision-Language & Speech models (`image-text-to-text`, `automatic-speech-recognition`) |

3. **Live HuggingFace Hub Search (ค้นหาสดจาก HuggingFace Hub)**
   - Search any public or authorized model on HuggingFace Hub sorted by downloads, with optional category/pipeline filters (`thai`, `mlx`, `gguf`, `text-generation`, `image-text-to-text`, `automatic-speech-recognition`), and click **Download** directly on any search result card.
4. **Direct Repo Download Form (ดาวน์โหลดโดยระบุ Repo ID เอง)**
   - Enter any `org/model` **Repository ID** (e.g. `scb10x/typhoon2.1-gemma3-4b`) and **Revision / Branch** (default `main`).
   - Pick a **File Filter** preset (`All files`, `*.gguf`, `*4bit*,*.safetensors`, `*.safetensors`) or supply custom comma-separated glob patterns (e.g. `*Q4_K_M*.gguf`).
   - Click **Inspect Files** to preview repository file sizes and LFS metadata before downloading.
   - For gated or private models (such as `meta-llama/Llama-3.2-3B-Instruct`), paste your `hf_...` token into the password-masked **HF Token** field (or export `HF_TOKEN` before running `panyaforge serve`), after accepting the model license on HuggingFace.

### Web UI HTTP & SSE Endpoints

| Method & Endpoint | Purpose |
|---|---|
| `GET /api/hf/catalog` | Return curated bilingual catalog + 6 category filters |
| `GET /api/hf/search` | Live HuggingFace Hub search (`query`, `limit`, `filter`) |
| `GET /api/hf/files` | List repository file tree with sizes & LFS SHA-256 |
| `POST /api/hf/download` | Queue a background resumable download task |
| `GET /api/hf/downloads` | List tracked tasks (newest first) |
| `GET /api/hf/downloads/stream` | Live Server-Sent Events (SSE) progress, speed, and ETA |
| `POST /api/hf/downloads/:id/cancel` | Cancel an active task cleanly (keeps `.part` for resume) |
| `GET /api/hf/local` | Unified local model inventory across all 3 storage roots |
| `DELETE /api/hf/local/:name` | Delete a PanyaForge-managed model in `~/.panyaforge/models` |

---

## 2. Pure-Rust Downloader Engineering Highlights

PanyaForge downloads directly in Rust (`src/hf/mod.rs` and `src/hf/download.rs`) with zero Python or `huggingface-cli` dependency:

- **HTTP `Range` 206 Resume via `.part` Files (โหลดต่อได้ทันทีเมื่อเน็ตหลุด)**
  - Every file streams to `<dest_file>.part` and is renamed atomically to `<dest_file>` only after full download and verification.
  - On restart or retry, already-completed destination files are verified (size + LFS SHA-256) and skipped. Existing `.part` files resume via `Range: bytes=<offset>-` (`206 Partial Content`), handle `416 Range Not Satisfiable` when the `.part` file is already complete, and fall back to a clean restart if the server returns `200 OK`.
  - On completion, `panyaforge_meta.json` is written atomically with `repo_id`, `revision`, `downloaded_at`, `total_files`, and `total_bytes`.
- **Streaming LFS SHA-256 Verification (ตรวจความถูกต้องไฟล์ LFS ด้วย SHA-256)**
  - When HuggingFace reports an LFS SHA-256 digest, PanyaForge hashes the `.part` file in 64 KiB streaming chunks inside `tokio::task::spawn_blocking` (keeping the async runtime responsive).
  - Any checksum mismatch deletes the corrupted `.part` file and fails the task immediately instead of promoting broken weights.
- **Smart File Pattern Filtering (`include_patterns`)**
  - Empty patterns download all normal repo files while excluding `.git/` and `.gitattributes`.
  - Supports case-insensitive glob matching (`*.gguf`, `*Q4_K_M*`, `*.safetensors`) with substring fallback.
  - Automatically includes essential metadata (`config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `special_tokens_map.json`) whenever weight patterns are requested—unless you request a single concrete `.gguf` filename.
  - Fails fast with a bilingual error if no files match your pattern, rather than downloading nothing silently.
- **Transient HTTP Retry with Backoff & Safe URL Encoding**
  - `HfClient` retries transient Hub API errors (`429 Too Many Requests`, `502`, `503`, `504`) up to 2 times, respecting the `Retry-After` header (capped at `1,500 ms`) or stepped backoff (`100 ms`, `250 ms`), with `20s` connect / `30s` API timeouts.
  - `/resolve/` download URLs percent-encode every path segment per RFC 3986 so filenames with spaces, `+`, `#`, `?`, `%`, or Unicode resolve safely.
- **Live SSE Progress, Smoothed Speed/ETA & Instant Cancel**
  - `DownloadManager` broadcasts task snapshots over a `tokio::sync::broadcast` channel (capacity `256`) to `GET /api/hf/downloads/stream`, throttled every `150 ms` with exponentially smoothed throughput (`0.3 * instant + 0.7 * prev`) and live `eta_secs`.
  - Clicking **Cancel** (`POST /api/hf/downloads/:id/cancel`) flips the task's `AtomicBool` cancel flag, flushes the in-flight `.part` file, broadcasts `Cancelled` immediately, and preserves partial progress for later resumption.
- **Strict Path-Traversal & Symlink Rejection (ป้องกัน Path Traversal เข้มงวด)**
  - `validate_repo_id` enforces an ASCII whitelist (`[A-Za-z0-9._-]`, 1–2 `/`-separated segments, max 160 chars) and rejects `..`, `\`, `\0`, leading/trailing `/`, and URL query/fragment characters.
  - `validate_revision` blocks `..`, `\`, `\0`, whitespace, control chars, `?`, and `#` (max 160 chars).
  - Every repository file destination is validated with `safe_join` *before* creating directories or writing bytes.
  - `delete_local_model` accepts only a single normal directory name inside `paths.models`, rejects symlinks via `symlink_metadata` + `canonicalize`, and never touches legacy MLX or HuggingFace cache directories.
- **Zero Token Persistence on Disk (ไม่บันทึก HF Token ลงดิสก์)**
  - Token lookup order: explicit request / `--token` flag → `HF_TOKEN` → `HUGGING_FACE_HUB_TOKEN`.
  - Tokens stay strictly in memory for HTTP `Authorization: Bearer` headers, are never written to `panyaforge_meta.json` or disk, and are redacted as `[REDACTED]` if echoed in error responses.

---

## 3. Local Model Inventory & Format Detection

PanyaForge discovers all local models across **three storage roots** in priority order (`src/hf/local.rs`):

| Priority | Source Key | Default Directory | Writable / Deletable | Notes |
|---|---|---|---|---|
| 1 | `panyaforge` | `~/.panyaforge/models` (or `$PANYAFORGE_HOME/models`) | **Yes** (managed) | Default download target; reads `repo_id` from `panyaforge_meta.json` (fallback: `--` → `/`) |
| 2 | `legacy_mlx` | `~/.data-factory/mlx-models` | **Read-only** | Backward-compatible Apple Silicon MLX models; never deleted by PanyaForge |
| 3 | `hf_cache` | `~/.cache/huggingface/hub` (or `$HF_HUB_CACHE` / `$HF_HOME/hub`) | **Read-only** | Scans `models--*` entries with non-empty snapshots (prefers `refs/main`, follows blob symlinks for accurate size) |

### Auto-Detected Model Formats

`detect_model_format` inspects each model directory (up to depth 3) and classifies weights in the following precedence order:

| Format | Detection Signals |
|---|---|
| **TensorRT-LLM** | `*.engine` file or `trt_engine` file/directory |
| **GGUF** | `*.gguf` |
| **EXL2** | `*.exl2` or `measurement.json` |
| **ONNX** | `*.onnx` |
| **OpenVINO** | `openvino_model.xml` |
| **MLX** | `weights.npz`, or `config.json` containing `"quantization"` alongside `.safetensors` / an `mlx` directory name, or `mlx` in directory name + `.safetensors` |
| **Safetensors** | `*.safetensors` (single or multi-shard; standard HF `quantization_config` such as AWQ remains `Safetensors`) |
| **PyTorch** | `*.bin` or `*.pt` |
| **Unknown** | Fallback when no recognized weight files are present |

---

## 4. CLI Reference (`panyaforge hf`)

All Hub capabilities are also available from the command line. Every subcommand that accesses HuggingFace automatically falls back to `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` when `--token` is omitted.

```bash
# 1. List the curated Thai & global catalog (add --json for scripts)
panyaforge hf catalog
panyaforge hf catalog --json

# 2. Search HuggingFace Hub (limit 1..=50, optional tag/pipeline --filter)
panyaforge hf search "typhoon" --limit 10
panyaforge hf search "gemma-3" --filter gguf --limit 15 --json

# 3. Inspect repository files, sizes, and LFS hashes before downloading
panyaforge hf files scb10x/typhoon2.1-gemma3-4b
panyaforge hf files bartowski/gemma-3-4b-it-GGUF --revision main --json

# 4. Download a full repo or filtered weights with resumable progress bar
panyaforge hf download scb10x/typhoon2.1-gemma3-4b
panyaforge hf download bartowski/gemma-3-4b-it-GGUF --pattern "*Q4_K_M*.gguf"
panyaforge hf download Qwen/Qwen2.5-7B-Instruct-AWQ --dest qwen25-7b-awq

# Gated / private model (prefer HF_TOKEN env var over passing secrets in shell history)
HF_TOKEN=hf_xxx panyaforge hf download meta-llama/Llama-3.2-3B-Instruct

# 5. Inventory local models across ~/.panyaforge/models, legacy MLX, and HF cache
panyaforge hf local
panyaforge hf local --json

# 6. Delete a PanyaForge-managed model (requires --yes; never touches legacy_mlx or hf_cache)
panyaforge hf delete scb10x--typhoon2.1-gemma3-4b --yes
```

> **Tip / เคล็ดลับ:** Pass `HF_TOKEN` via environment variable instead of `--token` on shared terminals so your token never appears in shell history or process listings.

---

## 5. Beyond-Paper Retrieval Role Badges (`maxsim_reranker` & `raptor_embedder`) & License Governance

PanyaForge pairs local HuggingFace embedding/reranker discovery with retrieval-stage annotations and license-safety governance across the Rust backend and Studio UI v4.

### `GET /api/hf/embeddings-catalog` & `beyond_paper_role`

`GET /api/hf/embeddings-catalog` (`src/server/routes_hf.rs`) returns curated local RAG models from `brand::curated_embedding_models()` alongside a hardware-matched `hardware_recommendation` (`recommend_rag_embedding_tier`), and annotates every entry with a deterministic `beyond_paper_role`:

| `beyond_paper_role` | Classification Rule (`beyond_paper_role_for_embedding_model`) | Curated Examples |
|---|---|---|
| `maxsim_reranker` | `pipeline_tag == "text-ranking"`, or `"reranker"` in `recommended_for` / `tags` | `BAAI/bge-reranker-v2-m3` (second-stage precision / MaxSim reranking) |
| `raptor_embedder` | All other curated embedding models (`feature-extraction`) | `BAAI/bge-m3`, `intfloat/multilingual-e5-large`, `nomic-ai/nomic-embed-text-v1.5` (dense/hybrid retrieval & RAPTOR tree indexing) |

In **Studio UI v4** (`web/studio_hf.js`):
- `loadCatalog()` fetches `/api/hf/catalog` and `/api/hf/embeddings-catalog` in parallel, merges and deduplicates entries via `mergeCatalogModels()` while preserving `beyond_paper_role`, and enables the **Embeddings / RAG** category pill (`data-hf-cat="embeddings"`).
- `renderBeyondPaperRoleBadge()` renders each model's `beyond_paper_role` as an `.hf-beyond-paper-badge` pill alongside the `RAG` badge on catalog cards.

### License Governance & Badges

Studio UI v4 and the Hub API enforce license visibility and distillation-taint checks before models or corpora enter training pipelines:

- **Catalog Card License Pills**: `extractCatalogLicense()` reads `license`, `card_license`, or `license:*` tags, and `classifyLicenseBadgeClass()` maps them to semantic badges:
  - `badge-free` — permissive commercial licenses (`MIT`, `Apache`, `BSD`, `CC0`, `CC-BY`, `ISC`, `Unlicense`)
  - `badge-sharealike` — copyleft / share-alike (`CC-BY-SA`, `GPL`/`LGPL`/`AGPL`, `MPL`, `ODbL`)
  - `badge-quarantined` — restricted or gated terms (`Non-Commercial`, `CC-BY-NC`/`ND`, `Research-Only`, `Llama`, `Gemma`, `OpenRAIL`, `Proprietary`, `no-distill`)
  - `pill-dim` — unrecognized or missing license metadata
- **On-Demand License Gate (`POST /api/hf/license-check`)**: validates `repo_id`, optional `card_license`, and `card_tags` (rejecting NUL/control characters and oversized inputs) and evaluates them via `check_hf_repo_license_safety()` (`src/corpus/license_gate.rs`).
- **Studio UI v4 Governance Banner (`#hf-license-badge`)**: displays the `normalized_license`, `LicenseTier` (`free_commercial`, `share_alike`, `non_commercial`, `rag_only`, `quarantined`, `unknown`), explicit `allowed_for_training` and `allowed_for_rag` pills, bilingual rationale (`reason_en` / `reason_th`), and a high-visibility alert whenever `distillation_taint_risk` is flagged (e.g. ShareGPT or GPT-4 synthetic taint blocked from commercial weight training).

---

## 6. PanyaForge v5 Note: Pairing Local Models with `panyaforge-hippo` & `panyaforge-prospective`

> **หมายเหตุ PanyaForge v5:** โมเดล HuggingFace ที่ดาวน์โหลดลงเครื่อง (เช่น ใน `~/.panyaforge/models`, `legacy_mlx` หรือ `hf_cache`) เมื่อเปิดเสิร์ฟผ่าน `panyaforge serve-model` สามารถจับคู่เป็น Upstream LLM ให้กับ Virtual Model รุ่น v5 บน OpenAI-compatible proxy (`/v1/chat/completions`) ได้ทันทีโดยตั้ง `"upstream_base_url": "auto"`

Any local HuggingFace checkpoint downloaded via `panyaforge hf download` (or discovered by `panyaforge hf local`) and served locally with `panyaforge serve-model` pairs directly as the upstream LLM behind PanyaForge v5's OpenAI-compatible proxy (`GET /v1/models`, `POST /v1/chat/completions`):

- **`panyaforge-hippo`** (`hippo` strategy) — **Neuro-Hippocampal Wave-2 Inhibitory Dual-Graph PPR** retrieval proxy: injects dual-graph Personalized PageRank context before forwarding to your locally served HuggingFace model.
- **`panyaforge-prospective`** (`prospective` strategy) — **Prospective Anticipatory Next-Hop Context Prefetch** proxy: prefetches anticipatory next-hop context before forwarding to your locally served HuggingFace model.

```bash
# 1. Serve a locally downloaded HuggingFace model (writes deployments/serve_*.json for auto-discovery)
panyaforge serve-model --engine mlx --model ~/.panyaforge/models/scb10x--typhoon2.1-gemma3-4b --port 8080

# 2. Query PanyaForge v5 proxy with automatic local upstream discovery (or swap model to "panyaforge-prospective")
curl -s http://127.0.0.1:7860/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "panyaforge-hippo",
    "upstream_base_url": "auto",
    "messages": [{"role": "user", "content": "Summarize the latest architecture decisions."}]
  }'
```

Both virtual models enforce strict tenant scoping (`handle_chat_completions_scoped`), perform zero disk writes on read-only/guest proxy calls, and inherit PanyaForge's loopback-only SSRF guard by default. For full engine setup across all 9 local backends, `"auto"` discovery rules, and proxy SSRF hardening, see the [Multi-Platform Inference & Serving Guide (`MULTI_PLATFORM_SERVING.md`)](./MULTI_PLATFORM_SERVING.md).
