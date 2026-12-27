# Pre-Processing, Post-Processing & Evaluation Lab

> **TH / ภาพรวม:** คู่มือปฏิบัติสำหรับระบบเตรียมข้อมูลก่อนฝึก (**Pre-Processing Pipeline**), ระบบตรวจสอบและซ่อมแซมชุดข้อมูลหลังส่งออก (**Post-Processing**), ห้องทดลองประเมินผลภาษาไทย–อังกฤษ (**Evaluation Lab**), ตัวสร้าง **HuggingFace Model Card** และตัวตรวจสอบ **Checkpoint** ใน **PanyaForge** (Pure-Rust, UTF-8 / Thai-safe)

---

## Table of Contents

1. [Pre-Processing Pipeline](#1-pre-processing-pipeline)
2. [Post-Processing & Evaluation Lab](#2-post-processing--evaluation-lab)
3. [CLI Reference & Examples](#3-cli-reference--examples)
4. [REST API Reference](#4-rest-api-reference)
5. [Integration with Second Brain, Hybrid RAG & 6-Track Bridge (การทำงานร่วมกับสมองที่สองและ Bridge)](#5-integration-with-second-brain-hybrid-rag--6-track-bridge-การทำงานร่วมกับสมองที่สองและ-bridge)
6. [Phases 23–38 Zero-Taint License Gate, Expanded Secret Redaction & Post-Verification](#6-phases-2338-zero-taint-license-gate-expanded-secret-redaction--post-verification)

---

## 1. Pre-Processing Pipeline

The pure-Rust pre-processing engine (`src/preprocess/`) reads session JSONL logs from `<store>/sessions/`, extracts `(prompt, answer, tool_calls)` turn pairs, runs **10 deterministic stages**, and atomically writes:

- `<store>/processed/train.jsonl`, `val.jsonl`, `test.jsonl`, `all_clean.jsonl`
- `<store>/reports/preprocess_report.json`

> **TH:** ระบบประมวลผลข้อมูลดิบเป็น 10 ขั้นตอนแบบกำหนดผลลัพธ์ได้แน่นอน (deterministic) ป้องกันข้อมูลรั่วข้ามชุดฝึก–ทดสอบ และบันทึกผลแบบ atomic ทุกไฟล์

```text
sessions/*.jsonl
  └─▶ [1] Harness Chatter Strip      (redact::is_harness_chatter)
  └─▶ [2] Unicode NFC + Thai Norm    (normalize::clean_text, idempotent)
  └─▶ [3] Secrets & PII Scrubbing    (redact::redact_secrets + scrub_pii)
  └─▶ [4] UTF-8 Scalar Length Filter (min_chars / max_chars)
  └─▶ [5] EN/TH Refusal Filter       (quality::is_refusal)
  └─▶ [6] Repetition & Quality Gate  (quality::repetition_ratio + score_pair)
  └─▶ [7] Language Detection/Filter  (quality::detect_language)
  └─▶ [8] SHA-256 + SimHash Dedup    (dedup::Deduplicator, 4-band LSH)
  └─▶ [9] Thai Token Est. & Chunking (quality::chunk_answer_utf8)
  └─▶ [10] Session-Grouped Splitting (assign_session_split, SHA-256)
        └─▶ processed/{train,val,test,all_clean}.jsonl + reports/preprocess_report.json
```

### Stage 1 — Harness Chatter Stripping

Drops agent wrapper turns whose `prompt` or `answer` begins with hyphen/underscore XML-style harness tags (e.g., `<system-reminder>`, `<task-notification>`, `<environment_context>`). Ordinary HTML tags such as `<div>`, `<script>`, or `<p class="...">` are preserved.

### Stage 2 — Idempotent Unicode NFC & Thai NLP Normalization

Implemented in `src/preprocess/normalize.rs` (`clean_text`). CommonMark fenced code blocks (```` ``` ```` and `~~~`, 0–3 leading spaces) are **preserved verbatim**.

| Sub-stage | Transformation | Example / Code Points |
| --- | --- | --- |
| **Unicode NFC** | Converts `\r\n` and `\r` → `\n`; strips NUL (`\0`) and C0/DEL/C1 control chars (keeping `\n`, `\t`); applies Unicode NFC composition. | `caf\u{0065}\u{0301}` → `café` |
| **ZWSP & BiDi Strip** | Strips zero-width clutter (`U+200B`, `U+200C`, `U+200D`, `U+FEFF`, `U+00AD`) and invisible BiDi overrides/isolates (`U+200E`, `U+200F`, `U+202A..U+202E`, `U+2066..U+2069`). | Removes hidden line-break/BiDi artifacts copied from PDFs & browsers |
| **Double Sara E → Sara Ae** | Collapses `\u{0E40}\u{0E40}` (`เเ`) into canonical Sara Ae `\u{0E41}` (`แ`). | `เเม่` → `แม่` |
| **Sara Am & Tone/Vowel Reordering** | Recomposes decomposed Sara Am (`\u{0E4D}\u{0E32}`, `\u{0E4D}<tone>\u{0E32}` → `[<tone>]\u{0E33}`), fixes broken `\u{0E33}<tone>` → `<tone>\u{0E33}` and `<tone><vowel>` → `<vowel><tone>` via step-back canonical sorting, and deduplicates consecutive identical combining marks. | `น\u{0E33}\u{0E49}` → `น้ำ`, `ก\u{0E48}\u{0E35}` → `กี่`, `ก\u{0E48}\u{0E48}` → `ก่` |
| **Stray Leading Marks & Mai-Yamok** | Strips orphaned leading Thai combining marks at line start (even after indentation) and collapses 2+ ASCII spaces before Mai-Yamok (`ๆ`, `U+0E46`) to a single space. | `ดี   ๆ` → `ดี ๆ` |
| **Whitespace Hygiene** | Collapses 4+ consecutive newlines (outside code blocks) to `\n\n` and trims trailing spaces/tabs per line. | Clean paragraph spacing |
| **Fixed-Point Idempotency** | Loops `normalize_thai` → `normalize_unicode_nfc` → `trim` until zero fixes remain, ensuring `clean_text(clean_text(x)) == clean_text(x)`. | Safe to re-run repeatedly |

> **TH ไฮไลต์:** แก้สระ `เเ` → `แ`, ลำดับวรรณยุกต์กับสระอำ (`นํา้` → `น้ำ`), ลบอักขระความกว้างศูนย์ (ZWSP/BOM) และ BiDi controls, จัดช่องว่างหน้าไม้ยมก (`ๆ`) โดย **ไม่แตะต้องโค้ดภายใน code fence**

### Stage 3 — Secrets Redaction & Thai-Aware PII Scrubbing

Implemented in `src/redact.rs` and applied across `prompt`, `answer`, and every `tool_calls[].arguments` and `tool_calls[].result`:

- **Secrets (`redact_secrets` → `[REDACTED]`):**
  - PEM private keys (`-----BEGIN ... PRIVATE KEY----- ... -----END ... PRIVATE KEY-----`)
  - Database & broker URL passwords (`postgres://`, `postgresql://`, `mysql://`, `mariadb://`, `mongodb://`, `mongodb+srv://`, `redis://`, `rediss://`, `amqp://`, `amqps://`) — preserves scheme, username, and host (`postgres://user:[REDACTED]@host`)
  - `Bearer <token>` (preserves `Bearer ` prefix), JWTs (`eyJ...`)
  - Provider API keys: OpenAI/Anthropic (`sk-*`), Stripe (`sk_live_*`, `sk_test_*`, `rk_live_*`, `rk_test_*`), GitHub (`gh[pousr]_*`, `github_pat_*`), AWS (`AKIA*`), Slack (`xox[baprs]-*`), Google (`AIza*`), HuggingFace (`hf_*`), NPM (`npm_*`), PyPI (`pypi-*`), and Telegram bot tokens (`<8-11 digits>:AA<33 chars>`).
- **PII (`scrub_pii`):**
  - **Email** → `[EMAIL]`
  - **Thai National ID (บัตรประชาชน 13 หลัก)** → `[THAI_ID]` — matches plain, hyphenated, or space-grouped 13 digits and verifies Thailand's official **Mod-11 checksum** (`check = (11 - (sum(d_i * (13 - i)) % 11)) % 10`) so random 13-digit numbers are not false-flagged.
  - **Credit Card** → `[CARD]` — matches 13–19 digits (plain, hyphenated, or space-grouped) and validates via the **Luhn checksum** (rejecting all-zero strings and embedded digit runs).
  - **Thai Mobile Number** → `[PHONE]` — matches `0[689]...` and `+66[689]...` using ASCII word boundaries (`(?-u:\b)`) so Thai text directly adjacent to digits (e.g., `โทร081-234-5678ครับ`) is scrubbed accurately.
  - **IPv4 Address** → `[IP]` — valid 0–255 octets, excluding loopback/unspecified (`127.0.0.1`, `0.0.0.0`) and interior segments of longer dotted numeric IDs (e.g., OIDs).

> **Note:** Built-in regex scrubbing catches common secrets and PII; run a dedicated secret scanner (e.g., `gitleaks` / `trufflehog`) before publishing datasets externally.

### Stages 4–7 — Length, Refusal, Repetition, Quality & Language Filters

- **Length (UTF-8 scalar count):** Drops empty prompt/answer pairs, answers shorter than `min_chars` (default `10`), and pairs where `prompt_chars + answer_chars > max_chars` (default `32000`).
- **Refusal Filter (`drop_refusals`, default `true`):** Matches English and Thai boilerplate refusals (`"as an ai language model"`, `"i cannot fulfill this request"`, `"ขออภัย ฉันไม่สามารถ"`, `"ในฐานะโมเดลภาษา"`, `"ขัดต่อนโยบายความปลอดภัย"`, etc.). Answers with **≥ 600 characters** are exempted so long technical discussions *about* safety or refusals are preserved.
- **Repetition Ratio (`max_repetition_ratio`, default `0.55`):** Takes the maximum of three signals in `[0.0, 1.0]`: repeated substantive lines (≥ 4 chars), repeated 8-char sliding windows (whitespace-collapsed), and repeated 4-word n-grams.
- **Quality Score (`min_quality_score`, default `0.25`):** Deterministic score in `[0.0, 1.0]` combining:
  - Answer informativeness/length (`0.05..0.40`, sweet spot `300..6000` chars)
  - Prompt clarity (`0.00..0.20`, sweet spot `20..2000` chars)
  - Low-repetition bonus/penalty (`+0.25` at `<= 0.15` down to `-0.30` above `0.55`)
  - Formatting structure bonus (`+0.05` each for paragraphs `\n\n`, bullet/numbered lists, and closed code blocks or `# ` headings, up to `+0.15`)
  - Penalties: prompt echo (`-0.25`), truncated/unclosed code fence or dangling punctuation (`-0.12`), refusal (`-0.35`), and 27 EN/TH trivial 1-word replies such as `ok`, `done`, `ครับ`, `ค่ะ`, `โอเค` (`-0.45`, capped at `<= 0.15`).
- **Language Detection (`language_filter`, default `"all"`):** Classifies each pair into `"code"`, `"th"` (Thai ≥ 35% of letters), `"mixed"` (Thai–English code-switching), `"en"` (ASCII ≥ 50%), or `"other"`. Thai developer prose mentioning inline symbols (e.g., `fn ` or `::`) without code fences is protected from misclassification as raw `"code"`.

### Stage 8 — Exact (SHA-256) + Near-Duplicate (64-bit SimHash) Deduplication

Implemented in `src/preprocess/dedup.rs`:

1. **Exact Dedup (`dedup_exact`, default `true`):** Lowercases and collapses Unicode whitespace on `prompt` and `answer`, hashes `prompt + \0 + answer` with SHA-256 (NUL separator prevents boundary collisions).
2. **Near-Duplicate Dedup (`dedup_near`, default `true`, `near_threshold = 0.90`):**
   - Strips trivial Markdown wrapper noise (`**`, `__`, `~~`, inline backticks, headings, bullets, trailing periods) from prose while keeping fenced code blocks verbatim.
   - Extracts **UTF-8 character 5-grams** (falling back to 3-grams for 3–4 char strings, or the whole string if `< 3`) so unsegmented Thai text deduplicates reliably without a word segmenter.
   - Hashes each shingle with **64-bit FNV-1a + Murmur-style avalanche mixing** to avoid UTF-8 lead-byte bias on 3-byte Thai scalars, forming a 64-bit SimHash fingerprint.
   - Indexes fingerprints in a **4-band 16-bit LSH table** (`O(1)` amortized lookup). Exact band lookups plus 1-bit band probes guarantee **100% recall up to 7 Hamming bits** (`near_threshold >= 0.89`).
   - Threshold conversion: `max_hamming = round((1.0 - clamp(near_threshold, 0.5, 1.0)) * 64)` (e.g., `0.90` → **6 bits**, `1.0` → **0 bits**).

### Stage 9 — Thai-Aware Token Estimation & Grapheme-Safe Chunking

Implemented in `src/preprocess/quality.rs`:

- **Script-Aware Token Estimator (`estimate_tokens`):** Uses an exact integer ceiling formula `ceil((20*thai + 30*cjk + 9*ascii + 18*other) / 36)`, equivalent to:
  - Thai (`U+0E00..U+0E7F`): **~1.8 chars/token**
  - CJK: **~1.2 chars/token**
  - ASCII / Latin: **~4.0 chars/token**
  - Other Unicode: **~2.0 chars/token**
- **UTF-8 & Grapheme-Safe Chunking (`chunk_max_tokens`, default `0` = disabled):**
  - Splits oversized answers hierarchically: paragraphs (`\n\n`) → lines (`\n`) → grapheme-safe slices.
  - Never cuts inside Thai combining marks or Sara Am (`น้ำ`), Latin combining diacritics, ZWJ emoji clusters, skin-tone modifiers, or regional indicator flag pairs (`🇹🇭`).
  - Prefers whitespace boundaries in the second half of a slice, appends ` (Part k/N)` to chunk prompts (reserving ~5 tokens of budget), and attaches `tool_calls` only to the first chunk to avoid duplicating tool executions.

### Stage 10 — Leakage-Free Session-Grouped Splitting

Implemented in `assign_session_split` (`src/preprocess/mod.rs`):

- Computes `SHA-256(seed_le_bytes || 0x00 || session_id)` and maps the top 53 bits uniformly into `[0.0, 1.0)`.
- Default ratios: `train = 0.85`, `val = 0.10`, `test = 0.05` (`seed = 42`). Non-finite or negative ratios are sanitized and normalized safely.
- **Zero Session Leakage:** Every turn and every chunk sharing the same `session_id` is assigned to the exact same split.
- **Tiny-Dataset Guard:** If `train_ratio > 0` and no sessions land in `train` (e.g., 1–2 session datasets), one entire session (preferring `val` over `test`) is promoted to `train` without splitting it.

---

## 2. Post-Processing & Evaluation Lab

### 2.1 Post-Processing Engine (`src/postprocess/mod.rs` & `validators.rs`)

Runs after exporting datasets to training JSONL formats:

1. **Auto-Discovery:** When no input file is specified, checks `<store>/exports/<paradigm>/train.jsonl` → `<store>/processed/train.jsonl` → `<store>/train.jsonl`.
2. **Safe I/O:** Lossy UTF-8 + UTF-8 BOM-safe line reader; writes output to `<stem>_postprocessed.jsonl` (never clobbering the original input) and persists `<store>/reports/postprocess_report.json` with `length_p50`, `length_p95`, and up to 25 `errors_sample`.
3. **Global Field Cleaners (`clean_text_field`):**
   - `strip_trailing_artifacts` (default `true`): strips trailing `<|endoftext|>`, `<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, `</s>`, plus trailing whitespace/NUL/ZWSP/BOM.
   - `fix_code_fences` (default `true`): closes odd-numbered ```` ``` ```` code blocks cleanly.
   - `max_output_chars` (default `24000`): UTF-8 char-safe truncation (`truncate_chars`).
4. **Post-Export Canonical Dedup (`dedup_post_export`, default `true`):** Serializes each repaired record with sorted JSON keys (`BTreeMap`) and drops exact SHA-256 duplicates even if original key ordering differed.
5. **Class Balancing (`balance_classes`, default `false`):** For `router` and `kto` datasets with ≥ 2 non-empty classes, caps each class at `2 * max(min_nonempty_class_count, 10)` to prevent severe label skew.

#### Strict Validators & Auto-Repair Across All 15 Paradigms

| # | Paradigm (`--paradigm`) | Required Schema & Invariants | Auto-Repair (`repair_invalid: true`) |
| --- | --- | --- | --- |
| 1 | `sft_chatml` | `messages[]` (≥ 2 turns); roles ∈ `{system, user, assistant, tool}`; `system` only at index 0; must not be all-system; must end with `assistant`; non-empty string `content`. | Trims/lowercases roles; pops unanswered trailing `user` turns; cleans text fields. |
| 2 | `sft_sharegpt` | `conversations[]` (≥ 2 turns), each with non-empty string `from` and `value`. | Trims `from`; cleans `value`. |
| 3 | `sft_alpaca` | Non-empty `instruction` and `output`; optional string `input`. | Cleans `instruction`, `output`, `input`. |
| 4 | `sft_completions` | Non-empty `prompt` and `completion`. | Cleans `prompt`, `completion`. |
| 5 | `dpo` | Non-empty `prompt`, `chosen`, `rejected`; strict invariant **`chosen.trim() != rejected.trim()`**. | Cleans all three text fields before checking invariant. |
| 6 | `orpo` | Same strict preference schema & invariant as `dpo`. | Same as `dpo`. |
| 7 | `simpo` | Same strict preference schema & invariant as `dpo`. | Same as `dpo`. |
| 8 | `kto` | Non-empty `prompt` & `completion`; boolean `label` (`true`/`false`). Supports `--balance-classes`. | Cleans `prompt`, `completion`. |
| 9 | `grpo` | Non-empty `prompt`, `ground_truth`; `verifier` ∈ `{math, code, json_schema, regex, exact}`. | Defaults missing/null/empty `verifier` to `"exact"` and lowercases/trims valid verifiers. |
| 10 | `cpt` | Non-empty `text`. | Cleans `text`. |
| 11 | `tool_calling` | `messages[]` (≥ 1 turn; `assistant` may omit/empty `content` when `tool_calls[]` objects are present) + non-empty `tools[]` of valid tool definitions (`name` or `function.name`, optional object `parameters`). | Normalizes roles; cleans text content. |
| 12 | `router` | Non-empty `text` and non-empty string `label`. Supports `--balance-classes`. | Trims `label`; cleans `text`. |
| 13 | `embeddings` | Non-empty `query` and `positive`; optional non-empty `negative` with strict invariants **`negative != positive`** and **`negative != query`**. | Cleans `query`, `positive`, `negative`. |
| 14 | `vision_ocr` | Non-empty `images[]` of valid media paths (no NUL/control chars) + `messages[]` (≥ 2 turns ending in `assistant`) supporting multimodal `content` arrays (`text`, `image`, `image_url`). | Normalizes roles; pops trailing `user` turns; cleans text parts. |
| 15 | `speech_asr` | Valid `audio` path (no NUL/control chars), non-empty `text`, optional finite non-negative `duration` / `duration_sec`. | Cleans `text`. |

### 2.2 Chat Templates & Control-Token Injection Guard (`src/postprocess/templates.rs`)

Supports **6 canonical chat templates** plus case-insensitive model aliases (unrecognized names warn during compliance checks and fall back to `chatml` when rendering):

| Canonical Template | Supported Aliases | Special Markers / Control Tokens | System Prompt Behavior |
| --- | --- | --- | --- |
| `chatml` | `qwen`, `qwen2`, `qwen3` | `<\|im_start\|>`, `<\|im_end\|>`, `<\|endoftext\|>` | Dedicated `system` turn |
| `gemma` | `gemma2`, `gemma3`, `gemma4` | `<bos>`, `<eos>`, `<start_of_turn>`, `<end_of_turn>` | Folded into next `user` turn separated by `\n\n`; `assistant` → `model` |
| `typhoon` | `typhoon2` | Same Gemma 3 markers (`<bos>`, `<start_of_turn>`, `<end_of_turn>`) | Same folding as Gemma with trimmed preamble/bodies for clean Thai prompts |
| `llama3` | `llama`, `llama3.2` | `<\|begin_of_text\|>`, `<\|end_of_text\|>`, `<\|start_header_id\|>`, `<\|end_header_id\|>`, `<\|eot_id\|>`, `<\|eom_id\|>` | Dedicated `system` header block |
| `mistral` | — | `<s>`, `</s>`, `[INST]`, `[/INST]` | Folded into next `[INST] ... [/INST]` block |
| `deepseek` | `deepseek-r1` | `<｜begin▁of▁sentence｜>`, `<｜end▁of▁sentence｜>`, `<｜User｜>`, `<｜Assistant｜>` | Emitted right after BOS token |

**Compliance & Injection Checks (`check_template_compliance`):**
- Flags unsupported template names, empty conversations, empty roles/content, unrecognized roles, mid-conversation `system` messages, conversations starting with `assistant`, and non-alternating consecutive `user` or `assistant` turns.
- **Template Injection Warning:** Detects raw control tokens belonging to the selected template inside `role` or `content`.
- **Cross-Template Leakage Warning:** Detects leaked `chatml`, `gemma`, `llama3`, or `deepseek` control tokens inside `user`/`assistant`/`model` messages even when rendering under a different template.
- **DeepSeek `<think>` Balance Check:** For `deepseek` / `deepseek-r1`, verifies balanced `<think>...</think>` reasoning tags (flags unclosed `<think>` or unmatched `</think>`).

### 2.3 Thai-Aware Evaluation Scorer (`src/postprocess/eval.rs`)

Compares `base_output` vs. `tuned_output` against `reference` for each `EvalSample` and persists results atomically to `<store>/evals/latest_eval.json`.

> **TH ไฮไลต์:** ตัววัดผลรองรับภาษาไทยโดยไม่ต้องพึ่งตัวตัดคำภายนอก ด้วยการแปลงข้อความภาษาไทยเป็น **Character Bigrams** หลังทำ Thai Normalization ทำให้การสะกดแบบ `เเม่` กับ `แม่` หรือ `นํา้` กับ `น้ำ` ได้คะแนนตรงกัน 100%

- **Multilingual Tokenizer (`tokenize_multilingual`):** Runs `clean_text` (Unicode NFC + Thai normalization + ZWSP removal), lowercases, strips punctuation (including Thai punctuation `ฯ ฿ ๏ ๚ ๛`), emits **Thai character bigrams** across `\u{0E00}..=\u{0E7F}` (or a single char if length 1), and emits word tokens for Latin/alphanumeric runs.
- **Metrics Computed (Base, Tuned, and Δ):**
  - **Exact Match (`exact_match`):** `1.0` if Unicode/Thai-, case-, and whitespace-normalized outputs match identically, else `0.0`.
  - **Token F1 (`token_f1`):** Multiset precision/recall harmonic mean over `tokenize_multilingual`.
  - **ROUGE-L (`rouge_l`):** Longest Common Subsequence F1 over `tokenize_multilingual`, capped at **512 tokens** per sequence for fast, bounded `O(N*M)` evaluation.
  - **JSON Valid Rate (`is_valid_json_output`):** `true` if the trimmed output—or a fenced ```` ```json ```` / untagged ```` ``` ```` code block inside it—parses as a JSON **object or array** (bare primitives like `"hi"`, `42`, `true`, `null` are rejected).
  - **Refusal Rate (`looks_like_refusal`):** Scans the first 320 chars (normalized smart quotes, case, and whitespace) against EN and TH refusal patterns (lower is generally better).
  - **Per-Sample Diff (`per_sample_diffs`):** Tracks `prompt_preview` (≤ 120 chars), base/tuned F1 & ROUGE-L, and `improved` boolean.

### 2.4 HuggingFace Model Card Generator & Checkpoint Inspector (`src/postprocess/modelcard.rs`)

- **Model Card Generator (`generate_model_card`):**
  - Emits a HuggingFace Hub-ready `README.md` with valid **YAML frontmatter**: `base_model`, auto-inferred `library_name` (`mlx` if base contains `mlx`, else `peft` for LoRA/QLoRA/DoRA or `transformers` for `full`), auto-inferred `pipeline_tag` (`feature-extraction`, `image-text-to-text`, `automatic-speech-recognition`, `text-classification`, or `text-generation`), `language` (defaults to `["th", "en"]`), and `tags`.
  - Includes **bilingual EN/TH Overview**, **Training Summary Table**, auto-embedded **Evaluation Results Table** (loaded from `evals/latest_eval.json` if present), **Quick Inference Snippets for 6 engines** (`vLLM`, `SGLang`, `TensorRT-LLM`, `MLX`, `llama.cpp`, `Ollama` — automatically tailored for adapter vs. full-model checkpoints), and **Limitations & Safety** notes.
- **Checkpoint Inspector (`inspect_checkpoint_dir`):**
  - Recursively scans a local checkpoint directory (skipping `.git`), counts weight files and total bytes, checks for `adapter_config.json` and tokenizer assets (`tokenizer.json`, `tokenizer_config.json`, `tokenizer.model`, `spiece.model`, `vocab.json`, `sentencepiece.bpe.model`).
  - Auto-detects **11 formats**: `gguf`, `tensorrt_llm` (`.engine`), `exl2` (`measurement.json`/`.exl2`), `openvino` (`openvino_model.xml`), `onnx`, `peft_safetensors`, `peft_bin`, `peft_adapter`, `safetensors`, `pytorch_bin`, `unknown`.
  - Extracts `base_model_hint` and `lora_r` (`r`, `lora_r`, `rank`, or `lora_parameters.rank`) from `adapter_config.json` / `config.json`.

---

## 3. CLI Reference & Examples

### 3.1 `panyaforge preprocess`

```bash
# Default pipeline (Thai + Unicode norm, secrets/PII scrub, exact + 0.90 SimHash dedup, 85/10/5 split)
panyaforge preprocess

# Thai + code-switched corpus only, with 2048-token grapheme-safe chunking and JSON report
panyaforge preprocess \
  --lang th \
  --near-threshold 0.92 \
  --min-chars 20 \
  --max-chars 16000 \
  --min-quality 0.35 \
  --chunk-tokens 2048 \
  --train-ratio 0.80 --val-ratio 0.10 --test-ratio 0.10 \
  --seed 42 \
  --json

# Disable PII scrubbing or near-dedup when working with synthetic benchmarks
panyaforge preprocess --no-pii --no-dedup-near --no-thai-norm
```

**Key Flags:** `--no-dedup-exact`, `--no-dedup-near`, `--near-threshold <0.90>`, `--no-pii`, `--no-thai-norm`, `--lang <all|th|en|mixed|code>`, `--min-chars <10>`, `--max-chars <32000>`, `--min-quality <0.25>`, `--chunk-tokens <0>`, `--train-ratio <0.85>`, `--val-ratio <0.10>`, `--test-ratio <0.05>`, `--seed <42>`, `--json`.

### 3.2 `panyaforge postprocess`

```bash
# Auto-discover train.jsonl for sft_chatml, repair trailing artifacts/fences, dedup canonically
panyaforge postprocess --paradigm sft_chatml --template typhoon

# Validate a specific DPO file strictly (no auto-repair) with JSON summary
panyaforge postprocess ./exports/dpo/train.jsonl \
  --paradigm dpo \
  --max-output-chars 16000 \
  --no-repair \
  --json

# Validate and class-balance a Router classification dataset
panyaforge postprocess ./exports/router/train.jsonl \
  --paradigm router \
  --balance-classes
```

**Key Flags:** `[FILE]` (optional), `--paradigm <sft_chatml>`, `--template <chatml|gemma|llama3|mistral|typhoon|deepseek>`, `--max-output-chars <24000>`, `--no-repair`, `--balance-classes`, `--json`.

### 3.3 `panyaforge eval`

Accepts either a JSON array of `EvalSample` objects or a JSONL file (one `EvalSample` per line):

```json
[
  {
    "prompt": "สรุปข้อดีของ Rust borrow checker",
    "reference": "ตรวจสอบความปลอดภัยของหน่วยความจำตอนคอมไพล์โดยไม่ต้องใช้ Garbage Collector",
    "base_output": "ขออภัย ฉันไม่สามารถตอบคำถามนี้ได้",
    "tuned_output": "ตรวจสอบความปลอดภัยของหน่วยความจำตอนคอมไพล์โดยไม่ต้องใช้ Garbage Collector"
  }
]
```

```bash
# Run Base vs. Tuned evaluation and save to <store>/evals/latest_eval.json
panyaforge eval ./eval_samples.json

# Emit machine-readable EvalReport JSON
panyaforge eval ./eval_samples.jsonl --json
```

### 3.4 `panyaforge model-card`

Automatically picks up `train_rows` from the latest `preprocess_report.json` (unless `--train-rows` is passed) and embeds metrics from `evals/latest_eval.json` if available:

```bash
# Print bilingual HuggingFace README.md to stdout
panyaforge model-card \
  --name myorg/typhoon-thai-assistant \
  --base scb10x/typhoon2.1-gemma3-4b \
  --paradigm sft_chatml \
  --method qlora

# Write directly to a checkpoint directory with explicit training row count
panyaforge model-card \
  --name myorg/qwen2.5-7b-coder-th \
  --base Qwen/Qwen2.5-7B-Instruct \
  --paradigm tool_calling \
  --method lora \
  --train-rows 4820 \
  --out ./checkpoints/qwen2.5-7b-coder-th/README.md
```

---

## 4. REST API Reference

Start the local HTTP API & Web UI server (binds strictly to loopback `127.0.0.1`):

```bash
panyaforge serve --port 7860
```

All endpoints below are served under `http://127.0.0.1:7860`:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/preprocess` | Run the 10-stage pre-processing pipeline (optional `PreprocessConfig` JSON body; empty body uses defaults) → returns `PreprocessReport`. |
| `GET` | `/api/preprocess/report` | Fetch the latest persisted `PreprocessReport` (or `{"report": null}`). |
| `POST` | `/api/postprocess` | Run paradigm validation, auto-repair, canonical dedup, and optional class balancing → returns `PostprocessReport`. |
| `GET` | `/api/postprocess/report` | Fetch the latest persisted `PostprocessReport` (or `{"report": null}`). |
| `POST` | `/api/postprocess/preview-template` | Render messages using any of the 6 templates (or aliases) and return compliance / control-token injection warnings. |
| `POST` | `/api/postprocess/eval` | Score `1..=5000` Base vs. Tuned `EvalSample` items → persists & returns `EvalReport`. |
| `POST` | `/api/postprocess/model-card` | Generate bilingual HuggingFace `README.md` (`{"markdown": "..."}`), auto-attaching latest eval & train row counts. |
| `POST` | `/api/postprocess/inspect-checkpoint` | Inspect a local checkpoint directory → returns `CheckpointSummary` (`format`, `weight_files`, `total_bytes`, `has_adapter_config`, `has_tokenizer`, `base_model_hint`, `lora_r`). |

### Example `curl` Requests

```bash
# 1. Run pre-processing with custom Thai chunking & split settings
curl -s http://127.0.0.1:7860/api/preprocess \
  -H 'Content-Type: application/json' \
  -d '{"language_filter":"th","near_threshold":0.90,"chunk_max_tokens":2048,"seed":42}'

# 2. Run post-processing on a specific exported JSONL file
curl -s http://127.0.0.1:7860/api/postprocess \
  -H 'Content-Type: application/json' \
  -d '{"input_path":"./exports/dpo/train.jsonl","config":{"paradigm":"dpo","chat_template":"typhoon","repair_invalid":true}}'

# 3. Preview a chat template and check for control-token injection / <think> balance
curl -s http://127.0.0.1:7860/api/postprocess/preview-template \
  -H 'Content-Type: application/json' \
  -d '{
    "template": "deepseek-r1",
    "messages": [
      {"role": "system", "content": "คิดเป็นขั้นตอนก่อนตอบ"},
      {"role": "user", "content": "12 * 13 เท่ากับเท่าไร"},
      {"role": "assistant", "content": "<think>12*10 + 12*3 = 156</think>\n156 ครับ"}
    ]
  }'

# 4. Run Evaluation Lab (max 5,000 samples per request)
curl -s http://127.0.0.1:7860/api/postprocess/eval \
  -H 'Content-Type: application/json' \
  -d '{
    "samples": [
      {
        "prompt": "Return JSON status",
        "reference": "{\"ok\": true}",
        "base_output": "I am sorry, I cannot assist.",
        "tuned_output": "```json\n{\"ok\": true}\n```"
      }
    ]
  }'

# 5. Generate a HuggingFace Model Card
curl -s http://127.0.0.1:7860/api/postprocess/model-card \
  -H 'Content-Type: application/json' \
  -d '{
    "model_name": "myorg/typhoon-thai-assistant",
    "base_model": "scb10x/typhoon2.1-gemma3-4b",
    "paradigm": "sft_chatml",
    "method": "qlora",
    "languages": ["th", "en"]
  }'

# 6. Inspect a local model/adapter checkpoint directory
curl -s http://127.0.0.1:7860/api/postprocess/inspect-checkpoint \
  -H 'Content-Type: application/json' \
  -d '{"path": "./checkpoints/typhoon-lora"}'
```

---

## 5. Integration with Second Brain, Hybrid RAG & 6-Track Bridge (การทำงานร่วมกับสมองที่สองและ Bridge)

> **TH / ภาพรวม:** ระบบ Pre-/Post-Processing ของ PanyaForge ไม่ได้ทำงานแยกเฉพาะกับ Session JSONL เท่านั้น แต่ทำหน้าที่เป็นชั้นฐานร่วม (shared foundation) ด้านการล้างความลับ/PII, การจัดการอักขระและโทเค็นภาษาไทย, การตรวจสอบ/ซ่อมแซมสกีมา และการประเมินผล ให้กับ **Universal Second Brain**, **Hybrid RAG / GraphRAG**, **MCP Server** และ **6-Track Fine-Tuning Bridge** ทั้งระบบ

### 5.1 Shared PII & Secret Redaction Pipeline (ระบบล้างความลับและ PII ร่วมทั้งระบบ)

All ingestion, memory, retrieval, MCP, and dataset synthesis paths reuse the deterministic Pure-Rust engine in `src/redact.rs` (`redact_secrets` / `redact` + `scrub_pii` with Mod-11 Thai National ID and Luhn card validation):

| Surface / Module | Redaction Functions & Scope | What Is Protected (สิ่งที่ถูกป้องกัน) |
| --- | --- | --- |
| **Session Pre-Processing** (`src/preprocess/`) | `redact_secrets` + `scrub_pii` (Stage 3) | `prompt`, `answer`, `tool_calls[].arguments`, and `tool_calls[].result` before dedup and splitting. |
| **Memory Vault & Backup** (`src/brain/memory.rs`, `src/brain/mod.rs`) | `redact::redact` on write, update, Markdown export, and portable backup export/restore | `content`, `title`, `tags`, `source_agent`, `source_ref`, and every `metadata` key/value pair; YAML frontmatter exports are also injection-escaped. |
| **Corpus Ingest** (`src/brain/ingest.rs`) | `maybe_redact` (`redact_secrets` + `scrub_pii` when `redact_pii: true`, default on) | Session transcripts, mirrored memories, OCR/ASR notes, local files (Obsidian/Markdown/code/text/JSON/HTML), and parsed frontmatter values; tracks `pii_redactions` counts. |
| **MCP Tools & Resources** (`src/mcp.rs`, `src/mcp_brain.rs`, `src/mcp_resources.rs`) | `redact_json_value` + `redact::redact` on responses, resource payloads, and error strings | All JSON values & object keys, Markdown/Mermaid resources, unified search hits, and returned error messages—preventing accidental credential leaks back to AI clients. |
| **6-Track Bridge Datasets** (`src/bridge/datasets.rs`) | `sanitize_and_redact_str` / `sanitize_and_redact_value` (strips NUL/CR + `redact::redact`) | Applied both **before and after** schema validation across all 6 synthesized tracks: `rag_sft`, `graph_sft`, `embedding_triplets`, `rag_dpo`, `memory_sft`, and `mcp_tool_calling`. |

> **TH ไฮไลต์:** แม้จะบันทึกความลับหลุดเข้าไปในแท็ก (`tags`), เมทาดาทา (`metadata`), Frontmatter ของ Obsidian หรือคำอธิบายเอนทิตีในกราฟ ระบบจะคัดกรองออกอัตโนมัติทั้งขาเข้า (ingest/remember), ขาออก (MCP/backup) และก่อนเขียนไฟล์ JSONL สำหรับฝึกโมเดลทั้ง 6 แทร็ก

### 5.2 Structure-Aware Chunking, Thai Normalization & Bridge Schema Repair

Second Brain indexing (`src/brain/`) and dataset synthesis (`src/bridge/datasets.rs`) build directly on `src/preprocess/` and `src/postprocess/` primitives:

- **Structure-Aware Chunking (`src/brain/chunker.rs`)** — shares `preprocess::quality::estimate_tokens` (Thai ~1.8 chars/token, CJK ~1.2, ASCII ~4.0) with default `384`-token windows and `48`-token overlap:
  - **Markdown Tables (GFM):** Keeps pipe tables atomic when within budget; oversized tables split strictly between body rows while repeating the 2-line header + separator on continuation chunks so column context is never lost.
  - **Code Imports:** `extract_code_import_summary` scans up to the first 120 lines of Rust, Python, JS/TS, and Go files (skipping block comments and docstrings) and attaches up to 4 deduplicated `import:<module>` tags to multi-chunk code files.
  - **Obsidian Frontmatter & Tags:** `brain/ingest.rs` (`parse_markdown_frontmatter`) extracts and redacts bounded YAML frontmatter (`tags`, `aliases`, `project`, `related`, `depends_on`) plus `[[wikilinks]]`; `chunker.rs` preserves `H1 > H2 > H3` section breadcrumbs while requiring whitespace after `#` so Obsidian inline `#tag` markers are not misparsed as headings.
  - **Thai Grapheme Safety & Normalization:** `grapheme_boundaries` / `is_grapheme_extender` mirror `preprocess::quality` so chunks and overlaps never slice through Thai combining vowels, tone marks, Sara Am (`น้ำ`), ZWJ emoji clusters, or regional flags. Downstream BM25/Hybrid retrieval (`src/rag/tokenizer.rs`) applies Unicode NFC + Thai combining/invisible-character normalization alongside Thai grapheme-cluster n-grams and a curated Thai technical lexicon.
- **Schema Validation & Auto-Repair of Brain-Synthesized JSONL (`src/bridge/datasets.rs` → `postprocess::validators::validate_and_repair_record`):**
  - Every row synthesized by the 6-track Bridge passes through the exact same paradigm validator and auto-repair engine described in [Section 2.1](#21-post-processing-engine-srcpostprocessmodrs--validatorsrs) before atomic export:
    - `rag_sft`, `graph_sft` (with `<think>...</think>` reasoning traces), and `memory_sft` → validated & repaired as `sft_chatml`.
    - `embedding_triplets` → validated as `embeddings` (enforcing `negative != positive` and `negative != query`).
    - `rag_dpo` → validated as `dpo` (enforcing `chosen.trim() != rejected.trim()`).
    - `mcp_tool_calling` → validated as `tool_calling` (verifying OpenAI `tools[]` and `tool_calls[]` trajectories across all 5 PanyaForge MCP brain/RAG/graph tools).
  - Auto-repair strips trailing control tokens (`<|im_end|>`, `<|eot_id|>`, etc.), closes unclosed code fences, drops unrecoverable rows, re-runs redaction, and records exact `valid / repaired / dropped` counts in export notes and the 6-track suite manifest.

### 5.3 Pairing Classic Post-Processing Eval with Pure-Rust RAGAS Eval

Use both evaluation layers together to verify the **full loop**—measuring both **retrieval/grounding quality** in the Second Brain and **generation quality** of the fine-tuned model:

| Layer | Classic Post-Processing Eval (`src/postprocess/eval.rs`) | Pure-Rust RAGAS Eval (`src/bridge/eval.rs`) |
| --- | --- | --- |
| **Target (สิ่งที่วัด)** | Base vs. Tuned model outputs (`EvalSample`) | Hybrid RAG & GraphRAG retrieval + grounding (`RagEvalCase`, zero-label self-eval or custom JSON) |
| **CLI / REST API** | `panyaforge eval` / `POST /api/postprocess/eval` | `panyaforge bridge eval`, `panyaforge bridge compare-modes` / `POST /api/bridge/eval`, `POST /api/bridge/compare-modes` |
| **Persisted Artifacts** | `<store>/evals/latest_eval.json` | `<store>/evals/latest_rag_eval.json` + 50-entry `<store>/evals/rag_eval_history.jsonl` |
| **Metrics & Modes** | Exact Match, Thai-bigram Token F1, ROUGE-L, JSON Valid Rate, Refusal Rate (Base, Tuned, Δ) | **8 bounded `[0.0, 1.0]` metrics** across 6 retrieval modes (`bm25`, `vector`, `hybrid`, `graph_local`, `graph_global`, `graph_hybrid`), regression deltas, bilingual diagnostics & Markdown reports |

**8 Pure-Rust RAGAS Metrics (`src/bridge/eval.rs`):**

| Metric | Thai Label (ชื่อภาษาไทย) | What It Measures |
| --- | --- | --- |
| **`Recall@k`** | ความครอบคลุมการค้นคืน | Fraction of expected relevant chunks/docs retrieved within the top-*k* hits. |
| **`Precision@k`** | ความแม่นยำการค้นคืน | Fraction of top-*k* retrieved hits that match relevant evidence. |
| **`MRR`** | อันดับเฉลี่ยส่วนกลับ | Mean Reciprocal Rank (`1 / rank`) of the first relevant retrieved item. |
| **`NDCG@k`** | คุณภาพการจัดอันดับ | Discounted ranking quality rewarding relevant hits placed earlier in top-*k*. |
| **`Faithfulness`** | ความซื่อสัตย์ต่อบริบท | Grounding of synthesized/packed answer claims against retrieved context passages. |
| **`Answer Relevance`** | ความตรงประเด็นของคำตอบ | Alignment between the query intent/terms and the produced response or packed evidence. |
| **`Citation Accuracy`** | ความแม่นยำของการอ้างอิง | Validity and alignment of inline `[1]`, `[2]` citations with retrieved `PackedCitation` sources. |
| **`Graph Entity Coverage`** | ความครอบคลุมเอนทิตีในกราฟ | Coverage of expected query entities matched in Knowledge Graph retrieval (`graph_local` / `graph_global` / `graph_hybrid`). |

> **Model Card Synergy (`src/postprocess/modelcard.rs`):** When publishing a model trained from the Second Brain Bridge, `ModelCard` metadata can embed `rag_eval_mrr` and `rag_eval_faithfulness` alongside classic `latest_eval.json` scores (Exact Match, Token F1, ROUGE-L) in one bilingual HuggingFace `README.md`.

```bash
# 1. Benchmark retrieval & grounding (Pure-Rust RAGAS) before synthesizing datasets
panyaforge bridge eval --mode hybrid --top-k 5 --max-cases 20
panyaforge bridge compare-modes --top-k 5 --max-cases 12

# 2. Export the full redacted & schema-validated 6-track Bridge suite
panyaforge bridge suite --max-per-format 300

# 3. Evaluate Base vs. Tuned outputs after fine-tuning (Classic Evaluation Lab)
panyaforge eval ./eval_samples.jsonl --json
```

### 5.4 Related Documentation (เอกสารที่เกี่ยวข้อง)

- **[Hybrid RAG & GraphRAG Guide](./HYBRID_RAG_AND_GRAPHRAG.md)** — Detailed architecture of BM25 + dense vector RRF fusion, Thai tokenization, Knowledge Graph extraction, community summaries, and the 6 retrieval modes.
- **[Brain-to-Finetune Bridge Guide](./BRAIN_TO_FINETUNE_BRIDGE.md)** — End-to-end guide to all 6 Second Brain dataset synthesis tracks, MCP tool-calling trajectories, RAGAS benchmarking, and the OpenAI-compatible RAG proxy.

---

## 6. Phases 23–38 Zero-Taint License Gate, Expanded Secret Redaction & Post-Verification

> **TH / ภาพรวม:** ส่วนขยายด้านความปลอดภัยและความถูกต้องเชิงกำหนด (deterministic) จาก Phases 23–38 ครอบคลุมตัวคัดกรองลิขสิทธิ์แบบ SPDX Zero-Taint, การปกปิดความลับยุคใหม่แบบไร้ false positive บน JSON, ตัวตรวจสอบคำตอบระดับข้อกล่าวอ้างและการอ้างอิงหลังสร้างคำตอบ และกฎคงตัว (invariants) ของการปรับมาตรฐานอักขระไทย/Unicode/BiDi

### 6.1 Recursive-Descent Zero-Taint SPDX License Gate (`src/corpus/license_gate.rs`)

Enforces PanyaForge's zero-taint commercial dataset policy before fine-tuning or dataset export, returning bilingual decisions (`reason_en`, `reason_th`) across six `LicenseTier` levels (`free_commercial`, `share_alike`, `non_commercial`, `rag_only`, `quarantined`, `unknown`):

- **Recursive-Descent SPDX Expression Parser (`SpdxParser`):** Tokenizes and evaluates compound SPDX expressions supporting `WITH`, `AND`, `OR`, and parenthesized grouping with standard precedence (`WITH` > `AND` > `OR`). Permissive exceptions and `WITH` clauses (`classify_with_exception`) still propagate hard quarantine or non-commercial/no-train restrictions when present.
- **Bounded Nesting Depth (`MAX_SPDX_DEPTH = 32`):** Caps parenthesized recursion at 32 levels (hardened against 5,000+ nested parentheses without stack overflow). Expressions exceeding `MAX_SPDX_DEPTH` fail closed—never admitting training or RAG—while still triggering `Quarantined` if distillation taint markers are present.
- **BiDi & Soft-Hyphen Stealth Taint Stripping (`sanitize_unicode` / `is_stealth_control_char`):** Strips soft hyphen (`U+00AD`), Arabic Letter Mark (`U+061C`), zero-width/directional marks (`U+200B..=U+200F`), BiDi embeddings/overrides (`U+202A..=U+202E`), word joiners & BiDi isolates (`U+2060..=U+206F`), and BOM (`U+FEFF`) before Unicode NFC normalization. Stealth-split taint tokens (e.g., `g\u{200B}pt-4`, `sha\u{00AD}regpt`) in dataset names, licenses, or notes cannot evade quarantine.
- **Batch SPDX Gate (`evaluate_spdx_batch`):** Evaluates `&[(&str, &str)]` `(dataset_name, spdx_expression)` pairs strictly for commercial weight fine-tuning (`allow_share_alike = false`, `allow_non_commercial = false`, `target_use = "finetune_weights"`), returning deterministic JSON with `total`, `allowed_count`, `blocked_count`, `zero_taint_passed`, and per-dataset `decisions`.

### 6.2 Expanded Secret Redaction (`src/redact.rs`)

The single-pass Pure-Rust engine (`secret_regex()` in `src/redact.rs`, backing `redact_secrets` and `redact`) covers modern AI, cloud, key-block, and database credentials while guarding against code/JSON false positives:

| Category | Matched Patterns | Preservation / False-Positive Guard |
| --- | --- | --- |
| **OpenAI & Anthropic** | `sk-*` (`sk-…`, `sk-proj-…`, `sk-live-…`, `sk-ant-api03-…`, 20+ chars) | Replaced with `[REDACTED]`; short placeholders like `sk-short` or `sk_learn_pipeline_config` stay intact. |
| **GitHub & HuggingFace** | `gh[pousr]_*`, fine-grained `github_pat_*` (plus GitLab `glpat-*`), and `hf_*` (20+ alnum chars) | ASCII word-bounded (`(?-u:\b)`) so identifiers like `hf_model_config_loader` or `ghp_client_builder_options` are never redaction targets. |
| **AWS, Google & Slack** | AWS IAM `AKIA*` & STS `ASIA*` (exact 20-char keys), Google `AIza*` (39 chars), Slack `xox[baprs]-*` (`xoxb`, `xoxp`, etc.) & app-level `xapp-<digit>-*` | Exact length/boundary checks prevent matching overlong strings (`AKIA…EXTRA`) or short placeholders (`xoxb-short`, `AIzaShort`). |
| **PEM & PGP Private Key Blocks** | Multiline `-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?----- … -----END …-----` (RSA, EC, PKCS#8, `OPENSSH PRIVATE KEY`, `PGP PRIVATE KEY BLOCK`) | Ignores `PUBLIC KEY`, `CERTIFICATE`, and bare header strings without a matching `END` footer. |
| **Database & Broker DSNs** | `postgres(ql)?`, `mysql`, `mariadb`, `mssql`, `mongodb`, `redis`, `rediss`, `amqp(s)?` with optional driver suffix `+<driver>` (e.g., SQLAlchemy `postgresql+asyncpg://`, `mysql+pymysql://`, `mongodb+srv://`) and empty-username Redis (`redis://:pass@host`) | Preserves scheme, driver, username, and host (`scheme://user:[REDACTED]@host`). Disallowing `` "'`<> `` in userinfo/password prevents JSON false positives such as `{"db":"postgres://db.internal:5432","owner":"ops@example.com"}`. |
| **Additional Tokens** | `Bearer <token>` (case-insensitive, preserves `Bearer ` prefix), JWTs (`eyJ…`), Stripe (`sk_live_*`, `sk_test_*`, `rk_*`, `whsec_*`), Groq (`gsk_*`), xAI (`xai-*`), Perplexity (`pplx-*`), SendGrid (`SG.*.*`), NPM (`npm_*`), PyPI (`pypi-*`), Telegram bot tokens | `Bearer <token>` placeholders and short environment expressions remain unredacted. |

> **v5 Note — Cognitive & Neuro-Hippocampal Surfaces (`src/redact.rs`):** Alongside upstream ingest/memory PII & secret scrubbing (`redact` / `scrub_pii`) and MCP response-level `redact_json_value` (`src/mcp_resources.rs`, `src/mcp_brain.rs`), v5 cognitive retrieval and graph layers apply `redact::redact_secrets` directly before returning or persisting derived text:
> - **Neuro-Hippocampal Dual-Graph traces** (`src/graphrag/hippo/explain.rs`, `passage_nodes.rs`, `src/rag/wave2_ppr.rs`, `sufficiency.rs`): passage titles/previews, Wave-2 missing bridge terms, and bilingual `trace_en` / `trace_th` explanations (dual-seeded PPR, bi-temporal conductance, multi-resolution, and Wave-2 re-seeding).
> - **Community Supernode summaries** (`src/graphrag/hippo/supernodes.rs`): extractive cluster `label` and `summary` fields before UTF-8-safe truncation.
> - **CA3 latent witnesses** (`src/graphrag/hippo/completion.rs`): predicted bridge endpoints, witness labels (phrases/passage titles), target echoes, and bilingual traces.
> - **Hebbian plasticity reasons** (`src/graphrag/hippo/plasticity.rs`, `plasticity_store.rs`): LTP/LTD `reason` / `last_reason` audit fields and synaptic train/decay/reset traces on both write and read.
> - **Prospective Prefetch briefs** (`src/rag/prospective.rs`): prefetched passages, latent links, causal ADR summaries/alternatives, workflow/error-fix hints, test targets, query/active-file echoes, and rendered briefs.
>
> **TH:** ใน v5 กลไกปกปิดความลับจาก `src/redact.rs` ครอบคลุมถึง trace ของ Neuro-Hippocampal Dual-Graph, สรุป Community Supernode, พยานเชื่อมโยง CA3, เหตุผล/trace ของ Hebbian plasticity และสรุปบริบท Prospective Prefetch ทั้งหมดก่อนส่งออกหรือจัดเก็บ

### 6.3 Post-Generation Claim-Level Citation Verifier & Thai/Unicode/BiDi Invariants

#### Deterministic Claim-Level Citation Verifier (`src/rag/verifier.rs`)

Performs sub-millisecond, zero-LLM post-generation verification across CLI, MCP, and REST (`verify_answer_scoped`):

- **Interfaces:**
  - **CLI:** `panyaforge rag verify --answer "<text>" [--query "<q>"] [--namespace <ns>] [--top-k 6] [--no-rules] [--json]`
  - **MCP Tool:** `panyaforge_verify_answer` (accepts `answer`, optional `query`, `namespace`, explicit `passages[]`, `top_k` clamped to `1..=20`, and `check_standing_rules` defaulting to `true`)
  - **REST API:** `POST /api/rag/verify-answer`
- **Verification Pipeline:**
  1. **Atomic Claim Decomposition (`split_atomic_claims`):** Splits answers across English, Thai clause boundaries, and fenced code blocks (capped at `MAX_CLAIMS_VERIFIED = 200`, `MAX_PASSAGES_VERIFIED = 64`) without splitting inside backtick spans, decimal/version numbers (`3.14`, `v1.2.3`), or abbreviations (`e.g.`, `i.e.`).
  2. **Inline Citation Attribution (`extract_inline_citations`):** Extracts deduplicated 1-based `[n]` markers (`[1]`, `[1, 3]`, `[1][2]`), ignoring backticks, non-numeric brackets, zero, and indices `> 10_000`.
  3. **Multi-Signal Evidence Scoring:** Combines token overlap, Thai character 3-gram recall, and critical number/version/symbol verification to classify every claim as `supported`, `partially_supported`, `unsupported`, `misattributed_citation`, or `contradicts_rule`.
  4. **Standing-Rule Contradiction & Fail-Closed Scoping:** Checks affirmative claims against pinned EN/TH standing rules (`strip_zero_width_and_bidi` applied before matching), enforces fail-closed guest namespace narrowing via `narrow_scopes`, and redacts secrets on all returned diagnostic strings via `redact_secrets`.
  5. **Report & Verdicts (`VerificationReport`):** Emits `groundedness_score`, `citation_precision`, per-claim `claims` / `flagged_claims`, `latency_ms`, and `verdict` (`verified` at groundedness ≥ `0.75` with `0` contradictions, `needs_review` at ≥ `0.45` with `0` contradictions, otherwise `hallucination_risk`).

```bash
# Verify a generated answer against indexed Second Brain evidence and standing rules
panyaforge rag verify \
  --answer "PanyaForge caps SPDX nesting at 32 levels [1]." \
  --query "SPDX license gate nesting limit" \
  --top-k 6 --json
```

#### Thai, Unicode & BiDi Normalization Invariants (`src/preprocess/normalize.rs`, `src/corpus/license_gate.rs`, `src/rag/verifier.rs`)

- **Strict Fixed-Point Idempotency:** Both `clean_text(x, do_unicode, do_thai)` (across all four boolean flag combinations) and `normalize_thai(x)` satisfy `f(f(x)) == f(x)` with `0` fixes on the second pass—verified across adversarial 10 KB Thai/BiDi/combining runs, nested code fences, ZWJ emoji sequences, and NFD/NFC inputs.
- **Control & Invisible-Char Stripping Before Composition/Matching:** NUL/C0/DEL/C1 controls, ZWSP/ZWNJ/ZWJ/BOM (`U+200B..=U+200D`, `U+FEFF`), soft hyphens (`U+00AD`), and BiDi overrides/isolates (`U+200E..=U+200F`, `U+202A..=U+202E`, `U+2066..=U+2069`) are stripped *before* Unicode NFC composition (`e\0\u{0301}` and `e\u{200B}\u{0301}` compose to `é`) and before license-taint or standing-rule matching so stealth characters cannot split keywords.
- **Code-Fence Isolation & Thai Mark Hygiene:** CommonMark fences (```` ``` ```` / `~~~` with 0–3 leading spaces) remain verbatim even when preceded by BOM/ZWSP on the opening line, while stray leading Thai combining marks after spaces/NBSP/ZWSP and repeated spaces before Mai-Yamok (`ๆ`) are normalized deterministically.
