# PanyaForge Fine-Tuning Guide · คู่มือการเทรนและปรับจูนโมเดล

> **Bilingual Practical Reference (EN + TH)** — Complete guide to PanyaForge's **15 Fine-Tuning Paradigms**, **4 Adaptation Methods**, **9 Training Backends**, exact CLI commands, and real-time Web UI progress streaming via `bridges/train_bridge.py`.
>
> **สรุปภาษาไทย:** คู่มือใช้งานจริงสำหรับระบบ Fine-Tuning ของ **PanyaForge (ปัญญาฟอร์จ)** ครอบคลุมครบทั้ง 15 รูปแบบชุดข้อมูล, 4 วิธีปรับจูน (`LoRA`, `QLoRA`, `DoRA`, `Full`), 9 เอนจินเทรน (ตั้งแต่ Apple Silicon MLX, การ์ดจอ NVIDIA RTX ไปจนถึงคลัสเตอร์ Multi-GPU) พร้อมคำสั่ง CLI และสถาปัตยกรรมการสตรีมสถานะสดเข้าหน้า Web UI

---

## Quick Decision Map · เลือกสูตรเทรนให้ตรงงาน

| Goal / เป้าหมาย | Paradigm | Method | Recommended Backend |
|---|---|---|---|
| General Thai/EN chat assistant · แชตบอตทั่วไป | `sft_chatml` | `qlora` / `lora` | `mlx` (Mac) · `unsloth` / `trl` (RTX) |
| Fix tone, cut hallucinations after SFT · ลดอาการมั่ว/ปรับน้ำเสียง | `dpo` or `simpo` | `qlora` | `trl` · `unsloth` · `llama_factory` |
| One-stage SFT + preference on tight VRAM · จบในรอบเดียว VRAM น้อย | `orpo` | `qlora` | `trl` · `unsloth` · `axolotl` |
| Unpaired thumbs-up/down feedback · คะแนนชอบ/ไม่ชอบรายข้อ | `kto` | `qlora` | `trl` · `llama_factory` · `ms_swift` |
| Verifiable math / code / JSON reasoning · ฝึกคิดเป็นขั้นตอนมีตัวตรวจ | `grpo` | `qlora` / `full` | `verl` (Multi-GPU) · `trl` · `unsloth` |
| Inject raw domain knowledge / Thai fluency · เติมความรู้เฉพาะโดเมน | `cpt` | `lora` / `full` | `mlx` · `axolotl` · `deepspeed` |
| Agent API & function calling · เอเจนต์เรียกเครื่องมือ JSON | `tool_calling` | `qlora` / `dora` | `mlx` · `trl` · `unsloth` · `ms_swift` |
| Route easy→local, hard→frontier · โมเดลหน้าด่านคัดแยกความยาก | `router` | `lora` / `full` | `trl` · `mlx` · `unsloth` |
| RAG retrieval & semantic reranking · ค้นหาความหมาย/จัดอันดับเอกสาร | `embeddings` | `lora` / `full` | `trl` · `ms_swift` · `deepspeed` |
| Thai invoices, forms & scanned PDFs · อ่านเอกสารและใบเสร็จ (VLM) | `vision_ocr` | `qlora` / `lora` | `ms_swift` · `unsloth` · `mlx` |
| Thai meetings & domain speech · ถอดเสียงเป็นข้อความ (ASR) | `speech_asr` | `lora` / `full` | `ms_swift` · `llama_factory` · `trl` |

> **PanyaForge v5 — Zero-GPU Plasticity + Parametric Fine-Tuning · ปรับจูนสองจังหวะ:** PanyaForge v5 pairs instant, zero-GPU **Hebbian Synaptic Plasticity** (`panyaforge graph plasticity --action train`) for immediate retrieval adaptation with parametric **LoRA / QLoRA / DPO** fine-tuning from the feedback flywheel — see [docs/BRAIN_TO_FINETUNE_BRIDGE.md](./BRAIN_TO_FINETUNE_BRIDGE.md).
>
> **สรุปภาษาไทย:** **PanyaForge v5** จับคู่ **Hebbian Synaptic Plasticity** (`panyaforge graph plasticity --action train`) สำหรับปรับการค้นคืนทันทีโดยไม่ต้องใช้ GPU เข้ากับการทำ **LoRA / QLoRA / DPO** fine-tuning จาก feedback flywheel เพื่อปรับน้ำหนักโมเดลอย่างถาวร (ดูรายละเอียดที่ [docs/BRAIN_TO_FINETUNE_BRIDGE.md](./BRAIN_TO_FINETUNE_BRIDGE.md))

---

## 1. All 15 Fine-Tuning Paradigms · รูปแบบการเทรนครบทั้ง 15 แบบ

Every paradigm exports isolated `train.jsonl`, `val.jsonl`, and `test.jsonl` files under `<store>/exports/<paradigm>/`, plus backend-ready configs and an executable `run_train.sh`.

### Master Matrix

| # | Paradigm ID (`--paradigm`) | CLI Aliases | Category | When to Use (EN) | เหมาะกับงานอะไร (TH) | Key JSONL Fields | Recommended Methods | Supported Backends |
|---|---|---|---|---|---|---|---|---|
| 1 | `sft_chatml` | `sft`, `chatml`, `openai` | SFT | Default starting point for chat/assistant behavior before alignment. | จุดเริ่มต้นหลักสำหรับสอนสไตล์การตอบและทำตามคำสั่ง | `messages[{role,content}]`, `source` | `qlora`, `lora`, `dora`, `full` | `mlx`, `trl`, `unsloth`, `llama_factory`, `axolotl`, `torchtune`, `deepspeed`, `ms_swift` |
| 2 | `sft_sharegpt` | `sharegpt` | SFT | Multi-turn chat when pipelines expect `human`/`gpt` ShareGPT keys. | บทสนทนาหลายรอบสำหรับไปป์ไลน์ที่รับโครงสร้าง ShareGPT | `conversations[{from,value}]`, `source` | `qlora`, `lora`, `dora` | `llama_factory`, `axolotl`, `unsloth`, `trl`, `torchtune`, `deepspeed`, `ms_swift` |
| 3 | `sft_alpaca` | `alpaca` | SFT | Stateless one-shot tasks (summarize, translate, extract) or Alpaca configs. | งานคำสั่งรอบเดียวจบ (สรุป แปล สกัดข้อมูล) ไม่ต้องจำบริบทแชต | `instruction`, `input`, `output`, `source` | `qlora`, `lora`, `full` | `llama_factory`, `axolotl`, `unsloth`, `trl`, `torchtune`, `deepspeed`, `ms_swift` |
| 4 | `sft_completions` | `completions` | SFT | Direct prompt-to-completion without chat templates; non-chat base models. | ต่อข้อความตรงตามแพตเทิร์นโดยไม่ครอบ chat template | `prompt`, `completion`, `source` | `lora`, `qlora`, `full` | `mlx`, `trl`, `axolotl`, `unsloth`, `llama_factory`, `torchtune`, `deepspeed`, `ms_swift` |
| 5 | `dpo` | — | Alignment | Post-SFT alignment with `(chosen, rejected)` pairs; no reward model needed. | ปรับพฤติกรรมหลัง SFT ด้วยคู่คำตอบดี/ไม่ดี ลดการมั่ว | `prompt`, `chosen`, `rejected`, `format`, `mined`, `chosen_score`, `rejected_score`, `source` | `qlora`, `lora`, `dora` | `trl`, `unsloth`, `llama_factory`, `axolotl`, `torchtune`, `deepspeed`, `ms_swift` |
| 6 | `orpo` | — | Alignment | Reference-free single-stage SFT + odds-ratio preference on tight VRAM. | รวม SFT + ปรับความพึงพอใจในรอบเดียว ไม่โหลดโมเดลอ้างอิง | Same as `dpo` (`"format": "orpo"`) | `qlora`, `lora`, `dora` | `trl`, `unsloth`, `llama_factory`, `axolotl`, `torchtune`, `deepspeed`, `ms_swift` |
| 7 | `simpo` | — | Alignment | Reference-free post-SFT alignment with length-normalized margins; curbs verbosity. | ปรับความพึงพอใจไร้โมเดลอ้างอิง ประหยัด VRAM และกันตอบยืดยาว | Same as `dpo` (`"format": "simpo"`) | `qlora`, `lora` | `trl` (`CPOTrainer`), `llama_factory`, `axolotl`, `torchtune`, `deepspeed`, `ms_swift` |
| 8 | `kto` | — | Alignment | Binary thumbs-up/down (`true`/`false`) on unpaired logs. | ปรับพฤติกรรมจากคะแนนดี/ไม่ดีรายข้อโดยไม่ต้องมีคู่เทียบ | `prompt`, `completion`, `label`, `quality_score` | `qlora`, `lora` | `trl`, `llama_factory`, `axolotl`, `deepspeed`, `ms_swift` |
| 9 | `grpo` | `rlvr` | RL / Reasoning | Group Relative Policy Optimization with programmatic verifiers (JSON/code/math/exact). | ฝึกให้เหตุผลเป็นขั้นตอนร่วมกับตัวตรวจคำตอบอัตโนมัติ (RLVR) | `prompt`, `ground_truth`, `verifier`, `reward_rules`, `source` | `qlora`, `lora`, `full` | `trl`, `unsloth`, `verl`, `axolotl`, `deepspeed`, `ms_swift` |
| 10 | `cpt` | `pretrain`, `continued_pretraining` | Pretraining | Inject raw domain text, internal jargon, or Thai fluency before SFT. | เติมคลังความรู้เฉพาะทางหรือความคล่องภาษาไทยก่อนทำ SFT | `text` (packed with `<\|endoftext\|>`) | `lora`, `qlora`, `full` | `mlx`, `trl`, `unsloth`, `llama_factory`, `axolotl`, `torchtune`, `deepspeed`, `ms_swift` |
| 11 | `tool_calling` | `tools`, `function_calling` | Specialized | Agent function calling with JSON schemas, `tool_calls`, and tool results. | สอนเอเจนต์เรียก API/เครื่องมือ ส่ง JSON argument แม่นยำ | `tools[]`, `messages[{role,content,tool_calls?}]` | `qlora`, `lora`, `dora` | `mlx`, `trl`, `unsloth`, `llama_factory`, `axolotl`, `torchtune`, `deepspeed`, `ms_swift` |
| 12 | `router` | `classification`, `classifier` | Specialized | Fast front-door complexity (`easy`/`medium`/`hard`) + domain router. | คัดแยกความยากและหมวดหมู่คำสั่งเพื่อส่งโลคอลหรือโมเดลใหญ่ | `text`, `label`, `domain`, `messages[]` | `lora`, `qlora`, `full` | `trl`, `unsloth`, `llama_factory`, `axolotl`, `mlx`, `torchtune`, `deepspeed`, `ms_swift` |
| 13 | `embeddings` | `embedding`, `reranker` | Specialized | Contrastive `(query, positive, negative)` triplets for RAG / BGE-M3 / SEA-Embedding. | ปรับจูนโมเดลค้นหาความหมายและจัดอันดับเอกสาร RAG | `query`, `positive`, `negative`, `session`, `negative_session`, `source` | `lora`, `full` | `trl`, `deepspeed`, `ms_swift` |
| 14 | `vision_ocr` | `ocr`, `vlm`, `vision` | Multimodal | VLM document OCR (Qwen-VL, Typhoon-OCR, LLaVA) on invoices/scans/screenshots. | ปรับจูน VLM อ่านเอกสารสแกน ใบเสร็จภาษาไทย แบบฟอร์ม ภาพหน้าจอ | `images[]`, `messages[]`, `source` | `qlora`, `lora` | `mlx` (`mlx-vlm`), `unsloth`, `llama_factory`, `trl`, `deepspeed`, `ms_swift` |
| 15 | `speech_asr` | `asr`, `speech`, `whisper` | Multimodal | Speech-to-text (Whisper, Typhoon ASR, Qwen2-Audio) for Thai accents & jargon. | ปรับจูนโมเดลถอดเสียงประชุมภาษาไทย ศัพท์เฉพาะทาง สำเนียงท้องถิ่น | `audio`, `text`, `duration`, `language`, `source` | `lora`, `full` | `trl`, `llama_factory`, `deepspeed`, `ms_swift` |

### JSONL Schemas (Exact Exporter Output)

<details>
<summary><strong>SFT &amp; Pretraining Schemas</strong> (<code>sft_chatml</code>, <code>sft_sharegpt</code>, <code>sft_alpaca</code>, <code>sft_completions</code>, <code>cpt</code>)</summary>

```jsonc
// sft_chatml (optional leading system role when configured)
{"source":"claude","messages":[{"role":"user","content":"สรุปความแตกต่างระหว่าง LoRA และ QLoRA"},{"role":"assistant","content":"LoRA เทรนอะแดปเตอร์บนโมเดล 16-bit ส่วน QLoRA บีบอัดโมเดลฐานเป็น 4-bit เพื่อลดการใช้ VRAM อย่างมาก"}]}

// sft_sharegpt
{"source":"claude","conversations":[{"from":"human","value":"Explain zero-copy parsing in Rust."},{"from":"gpt","value":"Zero-copy parsing borrows slices directly from the input buffer instead of allocating owned Strings."}]}

// sft_alpaca
{"instruction":"Write a concise Thai release note for v0.2.","input":"","output":"รุ่น v0.2 รองรับการส่งออกชุดข้อมูล 15 รูปแบบและการรันโมเดลบน RTX และ Apple Silicon","source":"claude"}

// sft_completions
{"prompt":"Convert 42 Celsius to Fahrenheit:","completion":"107.6 Fahrenheit","source":"claude"}

// cpt (packed up to 8,192 Unicode chars; UTF-8 & Thai combining-mark safe chunking)
{"text":"เอกสารความรู้เฉพาะทางขององค์กร...\n<|endoftext|>\nบทความเทคนิคเพิ่มเติมสำหรับการปรับโดเมนโมเดล..."}
```
</details>

<details>
<summary><strong>Preference &amp; RLVR Schemas</strong> (<code>dpo</code>, <code>orpo</code>, <code>simpo</code>, <code>kto</code>, <code>grpo</code>)</summary>

```jsonc
// dpo / orpo / simpo (format = "dpo" | "orpo" | "simpo")
// Real mined pairs set "mined": true; contrastive single-answer fallbacks add "synthetic_rejected": true.
{"prompt":"How should I handle secrets in a training dataset?","chosen":"Scrub API keys, tokens, emails, and private credentials before export and verify zero leakage with a redaction pass.","rejected":"Keep raw logs unchanged and assume the model will ignore secrets.","format":"dpo","mined":true,"chosen_score":0.89,"rejected_score":0.24,"source":"claude"}

// kto (binary desirability; adaptive threshold when dataset has quality variance >= 0.05)
{"prompt":"Explain why evaluation holdouts must never enter train.jsonl.","completion":"Training on evaluation samples causes data leakage and inflates benchmark metrics without improving real generalization.","label":true,"quality_score":0.92}

// grpo (auto-detected verifier priority: json_schema > code > math > exact)
{"prompt":"Calculate 17 * 24 and return the exact integer.","ground_truth":"408","verifier":"math","reward_rules":{"format_reward":0.2,"accuracy_reward":0.8},"source":"claude"}
```
</details>

<details>
<summary><strong>Specialized &amp; Multimodal Schemas</strong> (<code>tool_calling</code>, <code>router</code>, <code>embeddings</code>, <code>vision_ocr</code>, <code>speech_asr</code>)</summary>

```jsonc
// tool_calling (sanitized [A-Za-z0-9_-] tool names <= 64 chars + inferred JSON Schema)
{"tools":[{"type":"function","function":{"name":"search_docs","description":"Invoke the `search_docs` tool.","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}],"messages":[{"role":"user","content":"Find the deployment port in our docs."},{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"search_docs","arguments":"{\"query\":\"deployment port\"}"}}]},{"role":"tool","tool_call_id":"call_1","name":"search_docs","content":"Default port is 8000."},{"role":"assistant","content":"The default deployment port is 8000."}]}

// router (usable by both sequence classifiers via text/label/domain and tiny LLMs via messages)
{"text":"ช่วยรีวิวสถาปัตยกรรมฐานข้อมูลและวางแผน migration แบบ zero-downtime","label":"hard","domain":"review","messages":[{"role":"user","content":"Classify the complexity (easy, medium, hard) and domain (code, thai, review, reasoning, general) of the following prompt.\n\nPrompt:\nช่วยรีวิวสถาปัตยกรรมฐานข้อมูลและวางแผน migration แบบ zero-downtime"},{"role":"assistant","content":"{\"domain\":\"review\",\"label\":\"hard\"}"}]}

// embeddings (negative is deterministically sampled from a DIFFERENT session)
{"query":"วิธีตั้งค่า QLoRA 4-bit บนการ์ดจอ RTX","positive":"ใช้ bitsandbytes NF4 ร่วมกับ LoRA rank 16 และ gradient checkpointing เพื่อลดการใช้ VRAM","negative":"วิธีทำต้มยำกุ้งน้ำข้นสูตรดั้งเดิม","session":"sess-ml-01","negative_session":"sess-food-09","source":"claude"}

// vision_ocr (indexed via `panyaforge ocr <folder>`)
{"images":["/path/to/thai_invoice.png"],"messages":[{"role":"user","content":"<image>\nTranscribe all text from this image accurately."},{"role":"assistant","content":"ใบเสร็จรับเงิน เลขที่ INV-2026-001 ยอดสุทธิ 1,500.00 บาท"}],"source":"invoices"}

// speech_asr (indexed via `panyaforge asr <folder>`, language defaults to "th")
{"audio":"/path/to/thai_meeting_01.wav","text":"สวัสดีครับ วันนี้เราจะสรุปแผนการพัฒนาโมเดลภาษาไทย","duration":4.2,"language":"th","source":"meetings"}
```
</details>

### Holdout & Anti-Leakage Guarantees · การันตีการแยกชุดทดสอบ (Zero Leakage)

PanyaForge enforces strict train/val/test isolation at export time:

1. **Session-Level Deterministic Splits (13 Text Paradigms):**
   - Loads cleaned splits from `<store>/processed/{train,val,test}.jsonl` when `panyaforge preprocess` has been run.
   - If raw sessions are exported directly, splits deterministically **by session key** (`seed = 42`, `85% train / 10% val / 5% test`) so turns from the same conversation never span across splits.
   - All preference mining (`dpo`/`orpo`/`simpo`), KTO scoring, GRPO extraction, CPT packing, and `embeddings` cross-session negative sampling run **independently inside each split** — validation or test answers can never become training negatives or contrastive pairs.
   - **Strict preference invariants:** `dpo`/`orpo`/`simpo` never emit empty fields or `chosen == rejected`, preserve imported `(chosen, rejected)` order for `imported-dpo` records verbatim, and `grpo` skips the rejected half of `imported-dpo` pairs so rejected answers never become RLVR ground truth.
   - **Note on legacy mirror:** Exporting `sft_chatml` writes strict splits to `exports/sft_chatml/{train,val,test}.jsonl` **and** a combined legacy `<store>/train.jsonl`. Always point trainers and evaluations at `exports/sft_chatml/train.jsonl` and `exports/sft_chatml/test.jsonl` to preserve strict holdout separation.
2. **Strict Multimodal Holdout Enforcement (`vision_ocr` & `speech_asr`):**
   - Split routing (`classify_split`) puts **only** `"train"` into `train.jsonl`.
   - Any record labeled `"test"`, `"eval"`, `"holdout"`, or containing `"test"` routes strictly to `test.jsonl`.
   - `"val"`, `"valid"`, `"validation"`, `"dev"`, or any unrecognized split label safely routes to `val.jsonl` rather than leaking into `train.jsonl`. **Holdout/test media NEVER enters `train.jsonl`.**
3. **MLX Validation Mirror:** When `--backend mlx` is selected, PanyaForge automatically writes `valid.jsonl` alongside `val.jsonl` (and `run_train.sh` symlinks it if absent) because `mlx_lm lora` expects `train.jsonl` + `valid.jsonl`.

---

## 2. All 4 Methods & All 9 Backends · วิธีปรับจูน 4 แบบ และเอนจินเทรน 9 ตัว

### The 4 Adaptation Methods (`--method`)

| Method | Aliases | Precision / Memory | How PanyaForge Configures It | Best For (EN + TH) |
|---|---|---|---|---|
| `qlora` *(default)* | — | **4-bit NF4** base + bf16/fp16 LoRA adapters (~70–75% less VRAM) | Enables `bitsandbytes` 4-bit NF4 double quantization (`bnb_4bit_compute_dtype=bfloat16`), `paged_adamw_8bit`, `gradient_checkpointing` (`use_reentrant=false`), `use_cache=False`, `max_grad_norm=0.3`. On MLX, pairs `lora` with 4-bit `mlx-community/*-4bit` weights. | **Default on NVIDIA RTX (8–24 GB VRAM)** and 7B–32B models · **ค่าเริ่มต้นสำหรับ RTX และโมเดล 7B–32B ที่ต้องการประหยัด VRAM** |
| `lora` | — | **16-bit (bf16/fp16)** base + low-rank adapters (`r=16, alpha=32`) | Trains LoRA adapters on full-precision base weights (`target_modules`: `q/k/v/o/gate/up/down_proj` or `all-linear`), `adamw_torch` / `adamw`. | **Apple Silicon MLX** (unified memory) or GPUs with comfortable VRAM · **Apple Silicon MLX หรือการ์ดจอที่มี VRAM เหลือเฟือ** |
| `dora` | — | 16-bit base + Weight-Decomposed LoRA (`use_dora: true`) | Decomposes weight updates into magnitude + direction (`fine_tune_type: dora` in MLX; `use_dora: true` in PEFT/TRL/LLaMA-Factory/ms-swift; `peft_use_dora: true` in Axolotl). | Higher quality than LoRA on style/tool-calling at a small speed cost · **ต้องการคุณภาพใกล้ Full FT มากกว่า LoRA ปกติ** |
| `full` | `full_ft` | **All model weights** trainable (bf16) | Disables PEFT (`peft.enabled=false`, `finetuning_type: full`, MLX `num_layers: -1`, DeepSpeed auto-upgrades to **ZeRO-3**). | Small models (`<=4B`), `cpt` domain adaptation, `embeddings`, `speech_asr`, or multi-GPU clusters · **โมเดลเล็ก, CPT เติมความรู้, Embeddings/ASR หรือ Multi-GPU** |

> **Default LoRA Hyperparameters (`FinetuneConfig::default`):** `epochs=3`, `lr=2e-4`, `batch_size=2`, `grad_accum=4`, `max_seq_len=4096`, `lora_r=16`, `lora_alpha=32` (`2 * lora_r` in CLI), `lora_dropout=0.05`, `quant_bits=4`.

---

### The 9 Training Backends (`--backend`)

| # | Backend ID | CLI Aliases | Target Hardware | Generated Config File(s) | Launch Command (`run_train.sh` / Bridge) | Sweet Spot (EN + TH) |
|---|---|---|---|---|---|---|
| 1 | `mlx` *(default)* | `mlx_lm` | **Apple Silicon** (M1–M4 Unified Memory) | `mlx_config.yaml` (+ `valid.jsonl`) | `python3 -m mlx_lm lora --config mlx_config.yaml` | Fastest zero-CUDA local fine-tuning on Mac; supports `lora`/`dora`/`full` + `mlx_lm fuse`. · **ดีที่สุดบน Mac Apple Silicon** |
| 2 | `trl` | `hf`, `huggingface` | **NVIDIA RTX / CUDA** (1–N GPUs) | `trl_config.json` | `python3` or `accelerate launch --num_processes N` | Canonical HuggingFace stack: auto-selects `SFTTrainer`, `DPOTrainer`, `ORPOTrainer`, `CPOTrainer` (`simpo`), `KTOTrainer`, `GRPOTrainer`. · **มาตรฐาน HF ครบทุก alignment** |
| 3 | `unsloth` | — | **Single NVIDIA RTX** (8–32 GB) | `unsloth_config.json` | `python3` (`FastLanguageModel` / `FastVisionModel`) | Up to **2× faster, ~60% less VRAM** via fused Triton kernels (`lora_dropout=0.0`, `use_gradient_checkpointing="unsloth"`), GGUF hint `q4_k_m`. · **เร็วและประหยัด VRAM สุดบน RTX การ์ดเดียว** |
| 4 | `llama_factory` | `llamafactory` | **NVIDIA RTX / Multi-GPU** | `dataset_info.json` + `llamafactory_train.yaml` | `FORCE_TORCHRUN=1 llamafactory-cli train ...` | Turnkey YAML recipes for SFT, PT, DPO, ORPO, SimPO, KTO, Vision & Audio with auto model template (`qwen`, `llama3`, `gemma`, `mistral`, `deepseek`). · **คอนฟิก YAML สำเร็จรูป ครบเกือบทุกงาน** |
| 5 | `axolotl` | — | **NVIDIA RTX / Multi-GPU** | `axolotl_config.yml` | `axolotl train` / `accelerate launch -m axolotl.cli.train` | Production CUDA YAML with FlashAttention-2, sample packing, `bf16: auto`, `tf32: auto`, and RL modes (`dpo`, `orpo`, `simpo`, `kto`, `grpo`). · **ยืดหยุ่นสูงสำหรับงานโปรดักชัน CUDA** |
| 6 | `torchtune` | — | **NVIDIA CUDA** (PyTorch native) | `torchtune_config.yaml` | `tune run [--nproc_per_node N] <recipe> --config ...` | Pure PyTorch recipes (`lora_finetune_*`, `lora_dpo_*`, `full_finetune_*`) with chunked CE loss and activation offloading for QLoRA. · **PyTorch แท้ เรียบง่ายและโปร่งใส** |
| 7 | `verl` | `openrlhf` | **Multi-GPU RTX / H100** | `verl_grpo.yaml` (+ auto `*.parquet`) | `python3 -m verl.trainer.main_ppo --config-name verl_grpo` | High-throughput **GRPO / RLVR** using FSDP actor + selectable **vLLM** or **SGLang** rollout engine (`ROLLOUT_ENGINE=vllm\|sglang`). · **RLVR/GRPO ระดับคลัสเตอร์ เร็วมาก** |
| 8 | `deepspeed` | `fsdp` | **Multi-GPU RTX / H100** | `ds_zero3.json` + `deepspeed_config.json` | `deepspeed --num_gpus=N <runner> --config ...` | Scales TRL trainers across multiple GPUs with auto **ZeRO-2** (QLoRA / single-GPU) or **ZeRO-3** (Full FT or multi-GPU non-QLoRA). · **ขยายโมเดลใหญ่ข้ามหลาย GPU ด้วย ZeRO-2/3** |
| 9 | `ms_swift` | `swift` | **NVIDIA CUDA / Multi-GPU** | `ms_swift_config.json` | `swift sft\|rlhf\|pt --model ...` | All-in-one ModelScope framework for **LLM + VLM Vision OCR** (`qwen2_5_vl`, `qwen3_vl`, `internvl2_5`, `gemma3_vision`) & **Audio ASR** (`qwen2_audio`, `whisper`) + GRPO with vLLM. · **ครบเครื่องทั้ง LLM, VLM OCR และ Speech ASR** |

---

### Hardware Profiles Deep Dive · เจาะลึก 3 แพลตฟอร์มหลัก

#### 1. Apple Silicon (`mlx`)
- **How it works:** Runs `python3 -m mlx_lm lora --config mlx_config.yaml` directly on Metal unified memory with `grad_checkpoint: true`, `optimizer: adamw`, and `mask_prompt: true` (automatically set to `false` for `cpt` and `sft_completions`).
- **4-bit QLoRA on Mac:** Pass a pre-quantized 4-bit MLX repo (default: `mlx-community/Qwen2.5-7B-Instruct-4bit`) so `mlx_lm lora` trains LoRA adapters on 4-bit weights.
- **Validation & Fusing:** `valid.jsonl` is generated automatically; `run_train.sh` also prints the commented `mlx_lm fuse` command to merge adapters into standalone MLX weights.
- **Multimodal / Alignment note:** For `vision_ocr` on Mac, install `mlx-vlm`; for full DPO/ORPO/SimPO/KTO/GRPO alignment, run on CUDA (`trl`, `unsloth`, `llama_factory`, or `ms_swift`).

#### 2. NVIDIA RTX QLoRA (`trl`, `unsloth`, `llama_factory`, `axolotl`, `ms_swift`)
Every CUDA backend in PanyaForge automatically applies RTX-safe QLoRA defaults when `--method qlora`:
- **4-bit NF4 Double Quantization:** `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=bfloat16`.
- **VRAM Protection:** `optim="paged_adamw_8bit"` (prevents OOM spikes by paging optimizer states to host RAM) + `gradient_checkpointing=True` with `use_reentrant=False` + `model.config.use_cache = False`.
- **Stability:** `bf16=True` (auto-falls back to `fp16` on older cards) and `max_grad_norm=0.3` on QLoRA.
- **Unsloth Fast Path:** Uses `FastLanguageModel` (or `FastVisionModel` for `vision_ocr`), `use_gradient_checkpointing="unsloth"`, and `lora_dropout=0.0` in generated config for fused Triton kernels (~2× throughput, ~60% VRAM savings on a single RTX 3090/4090/5090).

#### 3. Multi-GPU Clusters (`verl` & `deepspeed`)
- **ByteDance `verl` (GRPO / RLVR):**
  - Uses FSDP actor (`strategy: fsdp`, `low_var_kl`, `n: 4` generations per prompt) paired with a high-speed rollout engine.
  - Switch rollout engine without editing YAML:
    ```bash
    # Default: vLLM rollout workers
    ./run_train.sh
    # Switch to SGLang rollout workers
    ROLLOUT_ENGINE=sglang ./run_train.sh
    ```
  - Automatically converts `train.jsonl` / `val.jsonl` to `train.parquet` / `val.parquet` via `pandas` before launching `verl.trainer.main_ppo`.
- **DeepSpeed (`deepspeed`):**
  - Automatically writes `ds_zero3.json` with **ZeRO Stage 3** (`stage3_gather_16bit_weights_on_model_save: true`) when `--method full` or multi-GPU non-QLoRA (`--num-gpus >= 2`), and **ZeRO Stage 2** for QLoRA / single-GPU runs.
  - Launches via `deepspeed --num_gpus=$NUM_GPUS` wrapping the TRL trainer (`SFTTrainer`, `DPOTrainer`, `ORPOTrainer`, `CPOTrainer`, `KTOTrainer`, or `GRPOTrainer`).

---

## 3. Exact CLI Examples & Live Web UI Streaming · ตัวอย่างคำสั่ง CLI และการสตรีมสดเข้า Web UI

### A. Export a Single Paradigm (`panyaforge export`)

```bash
# 1. Apple Silicon MLX — ChatML SFT (default backend & method)
panyaforge export \
  --paradigm sft_chatml \
  --backend mlx \
  --method qlora \
  --base-model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --epochs 3 --lr 2e-4 --batch-size 2 --max-seq-len 4096 --lora-r 16

# 2. NVIDIA RTX — Unsloth QLoRA for DPO preference alignment
panyaforge export \
  --paradigm dpo \
  --backend unsloth \
  --method qlora \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --epochs 2 --lr 5e-5 --batch-size 2 --max-seq-len 4096 --lora-r 16

# 3. Vision OCR VLM — ModelScope ms-swift (after `panyaforge ocr <folder>`)
panyaforge export \
  --paradigm vision_ocr \
  --backend ms_swift \
  --method qlora \
  --base-model Qwen/Qwen2.5-VL-7B-Instruct \
  --epochs 3 --lr 1e-4 --batch-size 1 --max-seq-len 4096

# 4. Multi-GPU RLVR — ByteDance verl GRPO (machine-readable JSON summary)
panyaforge export \
  --paradigm grpo \
  --backend verl \
  --method lora \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --epochs 2 --lr 1e-6 --json
```

### B. Batch-Export All 15 Paradigms at Once (`panyaforge export --paradigm all`)

Exports every paradigm into `<store>/exports/<paradigm>/` in one shot. Missing OCR or ASR media produces a `0`-row summary with a note instead of aborting the batch:

```bash
# Export all 15 paradigms with TRL QLoRA configs + run_train.sh scripts
panyaforge export \
  --paradigm all \
  --backend trl \
  --method qlora \
  --base-model Qwen/Qwen2.5-7B-Instruct

# Same batch export with JSON output (for CI / automation)
panyaforge export --paradigm all --backend mlx --method qlora --json
```

### C. Dry-Run Validation (`panyaforge finetune --dry-run`) & Live Training

Always run `--dry-run` first to validate the JSONL dataset (checks the first 5 non-empty lines for valid JSON objects), verify config bounds, and preview the exact resolved backend command without consuming GPU/Metal memory:

```bash
# 1. Dry-run on Apple Silicon MLX
panyaforge finetune \
  --paradigm sft_chatml \
  --backend mlx \
  --method qlora \
  --base-model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --dry-run

# 2. Dry-run on NVIDIA RTX with TRL QLoRA (paged_adamw_8bit + gradient_checkpointing)
panyaforge finetune \
  --paradigm dpo \
  --backend trl \
  --method qlora \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --epochs 3 --lr 5e-5 --batch-size 2 --grad-accum 4 --lora-r 16 \
  --dry-run

# 3. Live multi-GPU DeepSpeed full fine-tune (4 GPUs)
panyaforge finetune \
  --paradigm cpt \
  --backend deepspeed \
  --method full \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --num-gpus 4 --epochs 2 --lr 2e-5 --batch-size 2 --grad-accum 8

# 4. Probe Python ML environment directly via the bridge (optional diagnostics)
python3 bridges/train_bridge.py --check-env
```

---

### D. How `bridges/train_bridge.py` Streams Live Progress to the Web UI

> **สรุปภาษาไทย:** เมื่อเริ่มงานเทรนจาก CLI (`panyaforge finetune`) หรือหน้า Web UI (`panyaforge serve`), Rust `JobManager` จะรันสคริปต์ `bridges/train_bridge.py` (Python stdlib ล้วน ไม่ต้องลงแพ็กเกจเสริม) เพื่อแปลง log ของทุกเอนจินให้เป็นเหตุการณ์ `[PANYAFORGE_EVENT]` JSON แบบเรียลไทม์ แล้วส่งผ่าน SSE (`/api/finetune/jobs/stream`) ขึ้นกราฟและแถบความคืบหน้าบนหน้าเว็บทันที

```text
  Web UI (localhost:7860)  <──── SSE: GET /api/finetune/jobs/stream (FinetuneJob JSON)
          │                                          ▲
          │ POST /api/finetune/jobs                  │ Tokio broadcast::Sender<FinetuneJob>
          ▼                                          │
  Rust JobManager (src/trainer.rs) ──────────────────┤──► Persists jobs/<id>.json & jobs/<id>.log
          │                                          ▲
          │ spawns: <venv_python> bridges/train_bridge.py --config jobs/<id>.bridge.json [--dry-run]
          ▼                                          │
  bridges/train_bridge.py (stdlib-only Python) ──────┘  stdout: raw logs + "[PANYAFORGE_EVENT] {...}"
          │
          │ spawns in isolated process group (PYTHONUNBUFFERED=1)
          ▼
  Training Backend (mlx_lm / trl / unsloth / llamafactory-cli / axolotl / tune / verl / deepspeed / swift)
```

#### Step-by-Step Lifecycle

1. **Auto-Export & Python Selection (`src/trainer.rs`):**
   - `JobManager::start_job` exports a fresh dataset + backend config, detects the best Python environment for the chosen backend (e.g., venv with `mlx`, `unsloth`, `trl`, or `torch`), writes `jobs/<job-id>.bridge.json`, and persists initial `Queued` state to `jobs/<job-id>.json`.
2. **Normalized Event Stream (`bridges/train_bridge.py`):**
   - Runs the backend subprocess with `PYTHONUNBUFFERED=1` in its own POSIX process group (`start_new_session=True`), forwarding every raw stdout/stderr line cleanly.
   - `ProgressTracker` parses heterogeneous backend logs in real time:
     - **MLX:** `Iter 10: Train loss 1.234` and `Iter 10: Val loss 1.123`
     - **HF / TRL / Unsloth / LLaMA-Factory / DeepSpeed:** Python dict/JSON logs `{'loss': 0.98, 'learning_rate': 1e-4, 'epoch': 0.5}`
     - **Progress bars & generic logs:** `step 50/200`, `50%|...| 50/100`, `train_loss=0.84`
   - Emits compact single-line JSON events prefixed with `[PANYAFORGE_EVENT] `:
     ```json
     [PANYAFORGE_EVENT] {"event":"start","backend":"mlx","paradigm":"sft_chatml","method":"qlora","dry_run":false,"train_rows":420,"total":158,"command":[...]}
     [PANYAFORGE_EVENT] {"event":"step","step":10,"total":158,"loss":1.421,"progress_pct":6.33}
     [PANYAFORGE_EVENT] {"event":"done","status":"completed","dry_run":false,"exit_code":0,"last_step":158,"last_loss":0.712,"output_dir":"..."}
     ```
3. **Live Broadcast & Persistence (`src/trainer.rs` + `src/server/routes_train.rs`):**
   - Rust reads stdout line-by-line, appends raw lines to `jobs/<id>.log`, parses `[PANYAFORGE_EVENT]` frames into `FinetuneJob` (`status`, `progress_pct`, `current_step`, `total_steps`, `last_loss`, `error`), atomically updates `jobs/<id>.json`, and pushes each snapshot over a Tokio `broadcast` channel.
   - The Web UI subscribes to **`GET /api/finetune/jobs/stream`** (Server-Sent Events with keep-alive) to update progress bars, step counters, and loss curves live — and can fetch raw logs via **`GET /api/finetune/jobs/:id/logs?tail=200`** or stop a run cleanly via **`POST /api/finetune/jobs/:id/cancel`** (which triggers `SIGTERM` → graceful `SIGKILL` fallback on the entire training process group).

#### Related Web UI / HTTP API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/finetune/paradigms` | Returns bilingual metadata for all 15 paradigms, 4 methods, 9 backends, and detected hardware |
| `POST /api/finetune/export` | Export one paradigm + backend config + `run_train.sh` |
| `POST /api/finetune/export-all` | Batch-export all 15 paradigms |
| `GET /api/finetune/exports` | List exported datasets, split row counts, configs, and scripts |
| `POST /api/finetune/jobs` | Launch a live or `dry_run: true` fine-tuning job (HTTP `202 Accepted`) |
| `GET /api/finetune/jobs` | List active and historical jobs (newest first) |
| `GET /api/finetune/jobs/stream` | **SSE stream** of live `FinetuneJob` progress, step, loss, and status updates |
| `GET /api/finetune/jobs/:id/logs?tail=200` | Read trailing raw log lines from `jobs/<id>.log` (up to `2000` lines) |
| `POST /api/finetune/jobs/:id/cancel` | Cancel a queued/running job and cleanly terminate its process group |

---

## 4. Fine-Tuning Directly from Your Second Brain · เทรนโมเดลตรงจากสมองที่สอง

> **Bilingual Summary:** Instead of hand-curating datasets from scratch, PanyaForge's **Second Brain → Data Factory Bridge** synthesizes schema-validated, secret-redacted `train.jsonl` / `val.jsonl` datasets directly from your synced local notes, Knowledge Graph, and personal memories across **6 specialized tracks** — ready to feed into PanyaForge's 15 fine-tuning paradigms.
>
> **สรุปภาษาไทย:** คุณสามารถเทรนโมเดลตรงจากโน้ต เอกสาร กราฟความรู้ และความทรงจำใน **Second Brain** ของคุณได้ทันทีโดยไม่ต้องเตรียมชุดข้อมูลเอง ระบบ **Bridge** จะสังเคราะห์ ตรวจโครงสร้าง และลบความลับ (secret redaction) ให้อัตโนมัติครบ **6 แทร็กหลัก** แล้วเชื่อมต่อเข้ากับระบบเทรน 15 รูปแบบของ PanyaForge อย่างลงตัว
>
> **Deep-Dive Reference:** For synthesizer internals, abstention ratios, hard-negative mining, and RAGAS evaluation modes, see [docs/BRAIN_TO_FINETUNE_BRIDGE.md](./BRAIN_TO_FINETUNE_BRIDGE.md).

### Mapping the 6 Brain Dataset Tracks to the 15 Fine-Tuning Paradigms

Every track is validated against PanyaForge's post-processing schema validators and written atomically under `<store>/exports/brain_<track>/{train,val}.jsonl`. Running `panyaforge bridge suite` exports all 6 tracks together with a manifest at `<store>/exports/second_brain_suite_manifest.json`.

| # | Brain Track ID | Export Subdirectory | Target Paradigm (15-Paradigm Runner) | Auto-Recommended Defaults (`recommend-from-brain`) | What It Trains (EN) | ใช้ฝึกอะไร (TH) |
|---|---|---|---|---|---|---|
| 1 | `rag_sft` | `exports/brain_rag_sft/` | `sft_chatml` | `max_seq_len=4096`, `lr=2e-4`, `epochs=3` | Grounded ChatML QA over numbered passages `[1]`, `[2]` with inline citations and ~15% abstention negatives. | ตอบคำถามอ้างอิงเลขบริบท `[1]`, `[2]` พร้อมปฏิเสธอย่างตรงไปตรงมาเมื่อข้อมูลไม่พอ |
| 2 | `graph_sft` | `exports/brain_graph_sft/` | `sft_chatml` *(catalog tag: `reasoning_cot`)* | `max_seq_len=4096`, `lr=2e-4`, `epochs=3` | Multi-hop entity, relation, claim, and community synthesis with `<think>...</think>` CoT traces. | การให้เหตุผลหลายทอดจากกราฟความรู้พร้อมขั้นตอนคิดใน `<think>...</think>` |
| 3 | `embedding_triplets` | `exports/brain_embedding_triplets/` | `embeddings` *(alias: `embedding`)* | `max_seq_len=1024`, `lr=3e-5`, `epochs=3` | Contrastive `(query, positive, negative)` triplets mined via BM25 & lexical hard negatives (e.g. BGE-M3). | ปรับจูนโมเดลค้นหาความหมาย (BGE-M3 / SEA-Embedding) ให้เข้ากับศัพท์เฉพาะในคลังโน้ต |
| 4 | `rag_dpo` | `exports/brain_rag_dpo/` | `dpo` *(also compatible with `orpo` / `simpo`)* | `max_seq_len=2048`, `lr=5e-5`, `epochs=2` | `(prompt, chosen, rejected)` preference pairs contrasting cited answers or honest abstentions against hallucinations. | ลดอาการหลอน/แต่งเรื่องหลัง SFT ให้โมเดลยึดหลักฐานจากบริบทเป็นหลัก |
| 5 | `memory_sft` | `exports/brain_memory_sft/` | `sft_chatml` | `max_seq_len=2048`, `lr=2e-4`, `epochs=4` | Personalization ChatML distilled from saved preferences, architectural decisions, workflows, and pinned rules. | กลั่นสไตล์การทำงาน กฎทีม และการตัดสินใจส่วนตัวให้โมเดลจำได้โดยไม่ต้องย้ำ |
| 6 | `mcp_tool_calling` | `exports/brain_mcp_tool_calling/` | `tool_calling` | OpenAI `tools[]` + `tool_calls` schema (`max_seq_len=4096`, `lr=2e-4`, `epochs=3`) | Multi-turn agent trajectories across all 5 PanyaForge MCP tools (`brain_recall`, `rag_query`, `graph_query`, `graph_path`, `brain_remember`). | ฝึกโมเดลเอเจนต์ให้เลือกเรียกเครื่องมือ PanyaForge MCP ได้ถูกต้องอัตโนมัติ |

### End-to-End CLI & HTTP Workflow · ขั้นตอนใช้งานจริงตั้งแต่ Sync จนได้ Model Card

```bash
# 1. Sync local notes, docs, or codebases into your Second Brain (and optionally pin rules)
panyaforge brain sync --path ./notes --path ./docs --namespace default

# 2. Synthesize & export all 6 Brain tracks + second_brain_suite_manifest.json in one shot
panyaforge bridge suite --max-per-format 300 --json
# Or export a single track:
#   panyaforge bridge export-dataset --format rag_sft --max-examples 500 --val-ratio 0.1
#   panyaforge bridge export-mcp-sft --max-examples 300

# 3. Inspect catalog metadata & fetch hardware-aware FinetuneConfig via the local server
curl -s http://127.0.0.1:7860/api/finetune/brain-formats | jq '.formats[].id'
curl -s -X POST http://127.0.0.1:7860/api/finetune/recommend-from-brain \
  -H "Content-Type: application/json" \
  -d '{"format":"rag_sft"}' | jq '{format, hardware_summary, recommended_config}'

# 4. Dry-run and launch fine-tuning using the recommended paradigm/backend/method
panyaforge finetune \
  --paradigm sft_chatml \
  --backend mlx \
  --method qlora \
  --base-model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --epochs 3 --lr 2e-4 --max-seq-len 4096 \
  --dry-run
# Remove --dry-run to train live, or POST the recommended_config (with `dataset_path` set to
# `<store>/exports/brain_rag_sft/train.jsonl`) to `POST /api/finetune/jobs`.

# 5. Generate a HuggingFace-compatible bilingual Model Card (README.md)
panyaforge model-card \
  --name panyaforge/second-brain-7b \
  --base Qwen/Qwen2.5-7B-Instruct \
  --paradigm sft_chatml \
  --method qlora \
  --out README.md
```

#### Bridge & Brain-Recommendation HTTP Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/finetune/brain-formats` | Returns the bilingual catalog for all 6 Second Brain tracks, schema previews, and target paradigms |
| `POST /api/finetune/recommend-from-brain` | Accepts `{"format":"rag_sft"\|"graph_sft"\|"embedding_triplets"\|"rag_dpo"\|"memory_sft"}` (defaults to `rag_sft`) and returns a hardware-tuned `FinetuneConfig` + `hardware_summary` |
| `POST /api/bridge/export-dataset` | Synthesize and export one Second Brain track (`rag_sft`, `graph_sft`, `embedding_triplets`, `rag_dpo`, `memory_sft`) |
| `POST /api/bridge/export-all` | Export all 5 core Second Brain tracks in a single call |
| `POST /api/bridge/export-mcp-sft` | Export the 6th `mcp_tool_calling` agent trajectory track |
| `POST /api/postprocess/model-card` | Generate a bilingual HuggingFace Model Card (`README.md`) via HTTP |

> **Tip / คำแนะนำ:** For a full curriculum, run **`sft_chatml`** on `rag_sft` + `memory_sft` (or `graph_sft`) first, follow up with **`dpo`** on `rag_dpo` to eliminate hallucinations, and optionally fine-tune your retriever with **`embeddings`** on `embedding_triplets` and an agent router with **`tool_calling`** on `mcp_tool_calling`. See [docs/BRAIN_TO_FINETUNE_BRIDGE.md](./BRAIN_TO_FINETUNE_BRIDGE.md) for architecture details and evaluation benchmarks.

---

## 5. Feeding Beyond-Paper Flywheel & Workflow SFT Datasets into Fine-Tuning (Phases 28–38)

> **Bilingual Summary:** Beyond the 6 core Second Brain tracks, Phases 28–38 add **closed-loop retrieval flywheel datasets**, **Causal Decision-Lineage SFT**, and **Procedural Workflow & Error-Fix Skill SFT** — all secret-redacted, scope-isolated, and ready to feed straight into PanyaForge's 15-paradigm trainer alongside a mandatory **Zero-Taint SPDX pre-training gate**.
>
> **สรุปภาษาไทย:** นอกเหนือจาก 6 แทร็กหลักของ Second Brain แล้ว เฟส 28–38 เพิ่มชุดข้อมูลวงจรป้อนกลับ (**Flywheel**), **Causal Decision-Lineage SFT** และ **Workflow Skill SFT** ที่ผ่านการลบข้อมูลลับและแยกสิทธิ์แล้ว พร้อมเสียบเข้ากับระบบเทรน 15 รูปแบบได้ทันที ควบคู่กับด่านตรวจลิขสิทธิ์ **Zero-Taint SPDX (`corpus license-check`)** ก่อนเริ่มเทรนทุกครั้ง — อ่านสถาปัตยกรรมเต็มได้ที่ [BRAIN_TO_FINETUNE_BRIDGE.md](BRAIN_TO_FINETUNE_BRIDGE.md)

### Plugging Phase 28–38 Datasets into the 15-Paradigm Trainer

All exported files land atomically under `<store>/exports/` (generated via `panyaforge bridge flywheel --action run|mine` or bundled by `panyaforge bridge suite`):

| Dataset / Synthesizer | File / Source | Schema Fields | Target 15-Paradigm Modes | What It Improves (EN / TH) |
|---|---|---|---|---|
| **Flywheel Hard Negatives** | `exports/flywheel_hard_negatives.jsonl` | `anchor`, `positive`, `hard_negative`, `positive_chunk_id`, `hard_negative_chunk_id`, `source_kind` | **`embeddings`** *(Embedding Contrastive)* | Sharpens dense retrievers (`BGE-M3` / `SEA-Embedding`) using real misses & wrong citations · ลดการดึงเอกสารใกล้เคียงแต่ผิดบริบท |
| **Flywheel Correction DPO** | `exports/flywheel_correction_dpo.jsonl` | `prompt`, `chosen`, `rejected`, `source_kind` | **`dpo`**, **`orpo`**, **`simpo`** *(or unpaired binary `label: true/false` for **`kto`**)* | Turns user corrections & bad citations into direct preference alignment · แปลงการแก้คำตอบจริงเป็นคู่ปรับพฤติกรรมลดอาการมั่ว |
| **Flywheel Retrieval SFT** | `exports/flywheel_retrieval_sft.jsonl` | `instruction`, `context`, `response`, `source_kind` | **`sft_alpaca`** / **`sft_chatml`** *(SFT)* | Reinforces grounded, evidence-backed answers on previously missed queries · ซ่อมช่องโหว่คำถามที่เคยตอบพลาดด้วยคำตอบที่มีหลักฐาน |
| **Causal Decision-Lineage SFT** | `synthesize_decision_lineage_sft` (`source: "brain_decision_lineage_sft"`) | `messages[{role,content}]`, `decision_id`, `scope`, `status`, `superseded_by`, `related_files` | **`sft_chatml`** *(SFT; pairs with `dpo`/`orpo`)* | Teaches *why* ADRs were chosen (problem trigger → rationale → rejected alternatives → active/superseded, EN/TH) · สอนเหตุผลเบื้องหลังสถาปัตยกรรมและทางเลือกที่ตัดทิ้ง |
| **Workflow & Error-Fix Skill SFT** | `exports/workflow_skill_sft.jsonl` *(emitted by `panyaforge bridge suite`)* | `messages[{role,content}]`, `track: "workflow_skill_sft"`, `kind: "workflow" \| "error_fix"`, `namespace` | **`sft_chatml`** *(SFT)* | Distills recurring multi-step procedures and verified error-fix playbooks · กลั่นขั้นตอนทำงานซ้ำและวิธีแก้บักที่พิสูจน์แล้วให้โมเดลทำตามได้ทันที |

> **KTO Note:** When you only have partial/unpaired feedback logs (or want to weight `positive_signal` and `user_correction` separately without strict pairs), map `chosen` rows to `label: true` and `rejected` rows to `label: false` for the **`kto`** paradigm (`trl`, `llama_factory`, `axolotl`, `ms_swift`).

### Live Readiness Telemetry: `beyond_paper_signals` in `POST /api/finetune/recommend-from-brain`

`POST /api/finetune/recommend-from-brain` (`src/server/routes_train.rs`) enriches its hardware-tuned `recommended_config` response with `license_governance` and **`beyond_paper_signals`**, letting scripts and the Web UI see how much flywheel and workflow signal is ready before launching a run:

```bash
curl -sS -X POST http://127.0.0.1:7860/api/finetune/recommend-from-brain \
  -H "Content-Type: application/json" \
  -d '{"format":"rag_dpo"}' | jq '{format, license_governance, beyond_paper_signals}'
```

```json
{
  "format": "rag_dpo",
  "license_governance": {
    "origin": "local_second_brain",
    "distillation_taint_risk": false,
    "commercial_safe_default": true
  },
  "beyond_paper_signals": {
    "flywheel_feedback_events": 42,
    "flywheel_cycles": 3,
    "mined_workflows": 7
  }
}
```

- `flywheel_feedback_events` — bounded count of retrieval misses, wrong citations, corrections, and positive signals in `evals/retrieval_feedback.jsonl`.
- `flywheel_cycles` — completed A/B regression gate cycles recorded in `evals/flywheel_ledger.jsonl`.
- `mined_workflows` — recurring workflows discovered from the Second Brain ready for `workflow_skill_sft.jsonl`.

### Mandatory Zero-Taint SPDX Pre-Training Gate (`panyaforge corpus license-check`)

Before mixing **any** external or HuggingFace corpus with your local Second Brain / Flywheel datasets for weight fine-tuning, run the Pure-Rust Zero-Taint SPDX license gate (`src/corpus/license_gate.rs`). It parses compound SPDX expressions (`AND` strictest wins, `OR` most permissive while failing closed on taint, `WITH` exceptions) and blocks distillation-tainted or weight-trap data from entering training weights:

```bash
# 1. Verify an external dataset's SPDX license before weight fine-tuning (exit/JSON check)
panyaforge corpus license-check \
  --dataset my-org/thai-tech-corpus \
  --license "Apache-2.0 AND MIT" \
  --json

# 2. Example: check a ShareAlike or NonCommercial corpus (blocked for weights by default;
#    pass --rag-only to evaluate retrieval-only safety, or explicit opt-in flags if legally permitted)
panyaforge corpus license-check \
  --dataset community/wiki-subset \
  --license "CC-BY-SA-4.0" \
  --rag-only \
  --json

# 3. Mine fresh Flywheel datasets (preview first with --dry-run) & export the full suite
panyaforge bridge flywheel --action run --dry-run --json
panyaforge bridge flywheel --action run --json
panyaforge bridge suite --max-per-format 300 --json
```

| License Tier (`tier`) | Examples | `allowed_for_training` (Default) | Policy |
|---|---|---|---|
| `free_commercial` | `MIT`, `Apache-2.0`, `BSD-*`, `CC0-1.0`, `CC-BY-4.0`, `ISC`, `Unlicense` | `true` | Cleared for commercial weight fine-tuning and RAG |
| `share_alike` | `CC-BY-SA-*`, `GPL-*`, `AGPL-*`, `LGPL-*`, `MPL-2.0`, `ODbL` | `false` *(RAG-only unless `--allow-share-alike`)* | Prevents accidental copyleft obligations on model weights |
| `non_commercial` | `CC-BY-NC*`, `Llama-*`, `research-only`, `academic-only` | `false` *(blocked unless `--allow-non-commercial`)* | Prevents commercial license violations |
| `rag_only` / `quarantined` | `gpt-4 generated`, `openai terms`, `claude output`, `no-distillation`, `do not train`, `cc-by-nd`, `proprietary` | **`false` (always fail-closed)** | Flags `distillation_taint_risk: true`; **never** permitted for commercial weight fine-tuning |

> **Full Bridge & Flywheel Reference:** See [BRAIN_TO_FINETUNE_BRIDGE.md](BRAIN_TO_FINETUNE_BRIDGE.md) for the complete Second Brain dataset synthesis, Pure-Rust RAGAS evaluation, flywheel A/B regression gate, and OpenAI proxy architecture.

