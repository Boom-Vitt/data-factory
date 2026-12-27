# PanyaForge Multi-Platform Inference & Serving Guide

> **Bilingual Guide (EN + TH Highlights)** — Practical reference for deploying and serving fine-tuned LLMs across all **9 engines** supported by PanyaForge: **vLLM**, **SGLang**, **TensorRT-LLM**, **ExLlamaV2**, **MLX-LM**, **llama.cpp**, **Ollama**, **ONNX Runtime GenAI**, and **OpenVINO GenAI / OVMS**.
>
> **สรุปภาษาไทย:** คู่มือเลือกใช้และปรับแต่งเอนจินเสิร์ฟโมเดล AI ทั้ง 9 ตัวของ PanyaForge ครอบคลุมตั้งแต่การ์ดจอ NVIDIA RTX 30/40/50 Series, L40S, H100, AMD ROCm, Mac ชิป Apple Silicon (M1–M4) ไปจนถึง Windows DirectML, Intel Arc/NPU และ CPU ทั่วไป พร้อมคำสั่ง CLI ที่รันได้จริง

---

## Quick Hardware Selection Cheat-Sheet / ตารางเลือกเอนจินตามฮาร์ดแวร์

| Hardware Platform | 1st Choice (Primary) | Alternatives | Default / Best Quantization | Key Strength (EN / TH) |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Blackwell** (`RTX 5090 32GB`, `B200`, `sm_120`/`sm_100`) | `vllm` / `sglang` / `tensorrt_llm` | `exllama_v2`, `llama_cpp` | **FP8** (≤85% VRAM) or **NVFP4** (32B+ on TRT-LLM) | Native FP8 & NVFP4 Tensor Cores; peak throughput / รองรับ FP8 และ NVFP4 เนทีฟ เร็วสูงสุด |
| **NVIDIA Ada / Hopper** (`RTX 4090 24GB`, `L40S 48GB`, `H100 80GB`, `sm_89`/`sm_90`) | `vllm` / `sglang` | `tensorrt_llm`, `exllama_v2` | **FP8** (+ FP8 KV cache); **AWQ** on tight 12 GB (`RTX 4070`) | Native FP8 GEMM + FlashInfer (`sm_89+`) / รีดความเร็ว 1.6–2x ด้วย FP8 และ FlashInfer |
| **NVIDIA Ampere** (`RTX 3090 24GB`, `RTX 3060 12GB`, `A100`, `sm_86`/`sm_80`) | `vllm` / `exllama_v2` | `sglang` (Triton), `tensorrt_llm`, `llama_cpp` | **INT4-AWQ** (Marlin) or **EXL2 4.0 bpw** | No native FP8 Tensor Cores; AWQ/EXL2 maximizes speed & VRAM / ไม่มี FP8 เนทีฟ ใช้ AWQ หรือ EXL2 คุ้มสุด |
| **Consumer RTX 12–24 GB (Single-User / Long Context)** | `exllama_v2` (TabbyAPI) | `vllm` (`--enforce-eager`), `llama_cpp` | **EXL2** (`3.5`–`5.0 bpw`) + `Q4`/`Q6`/`Q8` KV cache | Fractional bpw fits large models into 12–24 GB / บีบขนาดละเอียดแบบ fractional bpw ประหยัด VRAM |
| **AMD ROCm** (`MI300X`, `RX 7900 XTX`) | `vllm` / `sglang` | `llama_cpp`, `ollama` | **BF16** (or **FP8** / **AWQ** when VRAM-limited) | `rocm/vllm` & `lmsysorg/sglang:latest-rocm` (Triton backend) / รันผ่าน Docker ROCm เสถียรด้วย Triton |
| **Apple Silicon Mac** (`M1 / M2 / M3 / M4`, Unified RAM) | `mlx` | `llama_cpp`, `ollama` | **MLX 4-bit / 8-bit** (`q-group-size 64`) | Native Metal Unified Memory + LoRA hot-load / รันเนทีฟบน Metal แชร์ RAM ไม่ต้องคัดลอกข้อมูล |
| **Windows GPU (Non-CUDA / DirectX 12)** (`AMD / Intel / NVIDIA`) | `onnx_genai` (`-e dml`) | `ollama`, `llama_cpp` (Vulkan) | **ONNX INT4** | Native DirectML without CUDA or Docker / รันบน Windows DirectML ไม่ต้องลง CUDA |
| **Intel Core Ultra / Arc GPU / AI Boost NPU** | `openvino` | `onnx_genai`, `llama_cpp` | **OpenVINO INT4** (channel-wise `--sym --group-size -1` on NPU) | Hardware-accelerated CPU/Arc/NPU + OVMS / ใช้ Intel Arc และ NPU ประหยัดไฟ พร้อม OVMS |
| **Universal CPU / Edge / Team Desktop** | `llama_cpp` / `ollama` | `onnx_genai` (`-e cpu`), `openvino` | **GGUF `Q4_K_M`** (`Q5_K_M` for Thai/code, `Q8_0` near-lossless) | Zero-friction `Modelfile` or portable GGUF / แชร์ไฟล์ GGUF หรือ Modelfile รันได้ทุกเครื่อง |

> **Auto-Recommendation Order in PanyaForge (`recommend_engines_for_hardware`):**
> - **NVIDIA RTX/CUDA:** `vllm` → `sglang` → `tensorrt_llm` → `exllama_v2` → `llama_cpp` → `ollama`
> - **Apple Silicon:** `mlx` → `llama_cpp` → `ollama`
> - **AMD ROCm:** `vllm` → `sglang` → `llama_cpp` → `ollama`
> - **CPU / Intel / Other:** `llama_cpp` → `ollama` → `openvino` → `onnx_genai`

---

## 1. NVIDIA RTX, Datacenter GPUs & AMD ROCm

### 1.1 vLLM (`--engine vllm`)

**Best for:** Production high-throughput OpenAI API serving on NVIDIA RTX (30xx/40xx/50xx), L40S, H100, and AMD ROCm with PagedAttention, continuous batching, chunked prefill, and runtime LoRA hot-loading.  
**จุดเด่นภาษาไทย:** เสิร์ฟโมเดลรองรับผู้ใช้จำนวนมากพร้อมกัน (High Throughput) บน NVIDIA RTX และ AMD ROCm รองรับการสลับ LoRA ขณะรันและแยก `<think>` อัตโนมัติสำหรับโมเดล Reasoning

**How PanyaForge tunes vLLM automatically:**
- **Quantization (`--quant auto`):**
  - **Ada / Hopper / Blackwell (`sm_89+`, RTX 40xx/50xx, L40S, H100):** Selects native **FP8** weights + `--kv-cache-dtype fp8` (falls back to **AWQ** 4-bit if FP8 exceeds usable VRAM). Offline prep uses `llmcompressor` (`FP8_DYNAMIC`).
  - **Ampere (`sm_80`/`sm_86`, RTX 3060/3090, A100):** Selects **AWQ** 4-bit (Marlin kernel) because Ampere lacks native FP8 Tensor Cores. Offline prep uses `autoawq` (`w_bit: 4, q_group_size: 128`). Also supports **GPTQ** (`llmcompressor` `GPTQModifier` `W4A16`).
  - **AMD ROCm:** Selects native **BF16** when it fits, or **FP8** when VRAM is tight.
- **Chunked Prefill & Prefix Caching:** Enables `--enable-chunked-prefill` on all NVIDIA/ROCm targets and `--enable-prefix-caching` by default.
- **VRAM-Tuned `--max-num-seqs`:**

| Total VRAM (`per_gpu × tp`) | `--max-num-seqs` | Extra Consumer 12 GB Guards (`RTX 3060` / `4070`) |
| :--- | :---: | :--- |
| ≤ 12.5 GB | `16` | Adds `--enforce-eager` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| ≤ 16.5 GB | `32` | Standard CUDA graphs |
| ≤ 24.5 GB | `64` | Standard CUDA graphs |
| ≤ 48.5 GB | `128` | Standard CUDA graphs |
| > 48.5 GB | `256` | Standard CUDA graphs |

- **LoRA Hot-Load:** Adds `--enable-lora --lora-modules <name>=<path>` and sets `VLLM_ALLOW_RUNTIME_LORA_UPDATING=true` so adapters can be updated without restarting.
- **Tool Calling & DeepSeek-R1 Reasoning Parser:**
  - Auto-selects `--enable-auto-tool-choice --tool-call-parser`: `hermes` (Qwen / Typhoon), `llama3_json` (Llama-3), `mistral` (Mistral / Mixtral).
  - Auto-enables `--enable-reasoning --reasoning-parser deepseek_r1` for `deepseek-r1`, `r1-distill`, and `qwq` checkpoints so `<think>` blocks map to `reasoning_content`.
- **Docker Images & Generated Artifacts:**
  - NVIDIA CUDA: `vllm/vllm-openai:latest` (`--gpus all --ipc=host`)
  - AMD ROCm: `rocm/vllm:latest` (`--device=/dev/kfd --device=/dev/dri --group-add=video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined`)
  - Saved files: `serve_vllm.sh`, `docker-compose.vllm.yml`, `vllm_env.env` (includes multi-GPU RTX `NCCL_P2P_DISABLE=1` and RDNA3 `HSA_OVERRIDE_GFX_VERSION=11.0.0` hints).

```bash
# Direct vLLM launch example (Ada/Blackwell FP8 + DeepSeek-R1 + LoRA)
VLLM_ALLOW_RUNTIME_LORA_UPDATING=true \
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --host 127.0.0.1 --port 8000 --served-model-name r1-thai \
  --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.90 \
  --tensor-parallel-size 1 --quantization fp8 --kv-cache-dtype fp8 \
  --enable-prefix-caching --enable-chunked-prefill \
  --enable-lora --lora-modules r1-thai-lora=./adapters/thai-lora \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-reasoning --reasoning-parser deepseek_r1
```

---

### 1.2 SGLang (`--engine sglang`)

**Best for:** Multi-turn agents, structured JSON generation, and tool-calling workloads with heavy prompt reuse via **RadixAttention** (2x–5x faster TTFT).  
**จุดเด่นภาษาไทย:** เหมาะมากสำหรับงาน AI Agent, แชทหลายรอบ และ Structured JSON เพราะ **RadixAttention** แคชส่วนหัวพรอมป์และประวัติสนทนาซ้ำได้อัตโนมัติบน GPU ลดเวลาเริ่มตอบ (TTFT) ได้ 2–5 เท่า

**How PanyaForge tunes SGLang automatically:**
- **RadixAttention Prefix Cache:** Enabled by default (passes `--disable-radix-cache` only when prefix caching is explicitly turned off).
- **Attention Backend Selection (`--attention-backend`):**
  - **`flashinfer`** on **Ada / Hopper / Blackwell (`sm_89+`)** for peak prefill/decode speed and FP8 KV cache performance.
  - **`triton`** on **Ampere (`sm_80`/`sm_86`, RTX 30xx / A100)**, older CUDA GPUs, and **AMD ROCm** to avoid FlashInfer JIT compilation failures.
- **FP8 Weights & FP8 KV Cache:** On `sm_89+`, auto-selects `--quantization fp8` (on-the-fly quantization) + `--kv-cache-dtype fp8_e5m2` (nearly 2× RadixAttention KV cache capacity). Compact models (≤10 GB FP16 and <45% VRAM) stay unquantized for maximum precision; Ampere defaults to **AWQ**.
- **VRAM-Tuned Chunked Prefill (`--chunked-prefill-size`):** `2048` (≤12 GB), `4096` (24–32 GB), `8192` (≥48 GB), with `--mem-fraction-static` clamped to `0.50–0.95` (default `0.88`).
- **Dynamic LoRA & Parsers:** `--lora-paths <adapter_name>=<path>` (invoke via `model: "<adapter_name>"`), `--tool-call-parser` (`qwen25` / `llama3` / `mistral`), and `--reasoning-parser deepseek-r1` for R1 / QwQ models.
- **Docker Images & Generated Artifacts:**
  - NVIDIA: `lmsysorg/sglang:latest` (`--gpus all --shm-size 16g`)
  - AMD ROCm: `lmsysorg/sglang:latest-rocm` (`--device=/dev/kfd --device=/dev/dri --group-add video --shm-size 16g`)
  - Saved files: `serve_sglang.sh`, `docker-compose.sglang.yml` (includes `/health` healthcheck). Default port is `30000` if unspecified (`8000` via CLI default).

```bash
# SGLang launch example (RTX 4090 / 5090 — FlashInfer + FP8 KV + RadixAttention)
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 30000 --served-model-name qwen-agent \
  --tp 1 --context-length 8192 --chunked-prefill-size 4096 \
  --mem-fraction-static 0.88 --attention-backend flashinfer \
  --quantization fp8 --kv-cache-dtype fp8_e5m2 \
  --lora-paths thai-lora=./adapters/thai-lora \
  --tool-call-parser qwen25
```

---

### 1.3 TensorRT-LLM (`--engine tensorrt_llm`)

**Best for:** Maximum tokens/sec and lowest production latency on NVIDIA GPUs (Ampere 30xx, Ada 40xx, Blackwell 50xx, L40S, H100/H200) via NVIDIA ModelOpt quantization and compiled TensorRT engines.  
**จุดเด่นภาษาไทย:** รีดความเร็วสูงสุดและความหน่วงต่ำสุดบนการ์ดจอ NVIDIA ผ่านการบีบอัดด้วย ModelOpt (`NVFP4` / `FP8` / `INT4-AWQ`) และเลือกเสิร์ฟได้ทั้งแบบคอมไพล์ (`--backend trt`) หรือแบบไม่ต้องคอมไพล์ (`--backend pytorch` บน TRT-LLM 0.17+)

**Architecture-Aware Quantization Matrix (ModelOpt `quantize.py --qformat`):**

| NVIDIA Architecture | Example GPUs | Auto `--qformat` | `--kv_cache_dtype` | Guardrails |
| :--- | :--- | :--- | :--- | :--- |
| **Blackwell** (`sm_120`/`sm_100`) | RTX 5090 32GB, RTX 5080, B200 | **`fp8`** (or **`nvfp4`** when FP8 > 85% VRAM, e.g., 32B+) | `fp8` | Native NVFP4 halves weights vs FP8 |
| **Ada Lovelace** (`sm_89`) | RTX 4090 24GB, RTX 4070 12GB, L40S 48GB | **`fp8`** (≤75% VRAM) else **`int4_awq`** | `fp8` | `nvfp4` auto-downgrades to `int4_awq` |
| **Hopper** (`sm_90`) | H100 80GB, H200 141GB | **`fp8`** (≤85% VRAM) else **`int4_awq`** | `fp8` | Ideal for NVLink `--tp_size` scaling |
| **Ampere** (`sm_86`/`sm_80`) | RTX 3090 24GB, RTX 3060 12GB, A100 | **`int4_awq`** (also supports `int8_sq` SmoothQuant) | `auto` (`int8` for SQ) | `fp8` / `nvfp4` auto-downgrade to `int4_awq` |

**3-Stage Compiled Pipeline (`--backend trt`) vs. Zero-Compile Fast Path (`--backend pytorch`):**
1. **Stage 1 — ModelOpt Quantize / Convert:** Runs `examples/quantization/quantize.py --qformat <nvfp4|fp8|int4_awq|int8_sq> --calib_size 512 --output_dir ./trt_ckpt` (or family-specific `convert_checkpoint.py` for unquantized BF16/FP16).
2. **Stage 2 — Compile Engine (`trtllm-build`):** Compiles `./trt_engine` with `--gemm_plugin auto --gpt_attention_plugin auto`, paged KV cache (`--kv_cache_type paged --use_paged_context_fmha enable`), and optional LoRA (`--lora_plugin auto --lora_dir <adapter> --max_lora_rank 64`).
3. **Stage 3 — Serve (`trtllm-serve`):**
   - **Compiled Production Mode (`--backend trt`):** Lowest latency & highest tok/s. Note: `./trt_engine` is tied to exact GPU SM, TRT-LLM version, and `tp_size`—rebuild when changing GPUs or NGC image versions.
   - **Zero-Compile Fast Path (`--backend pytorch`, TRT-LLM 0.17+):** Skips Stages 1–2 and serves HuggingFace weights directly. Trigger via `USE_PYTORCH_BACKEND=1 ./build_and_serve_trtllm.sh`.

```bash
# Compiled production serving (--backend trt)
trtllm-serve ./trt_engine --host 127.0.0.1 --port 8000 --backend trt \
  --tokenizer Qwen/Qwen2.5-7B-Instruct --tp_size 1 --max_seq_len 8192 \
  --kv_cache_free_gpu_memory_fraction 0.90 \
  --extra_llm_api_options ./trtllm_extra_llm_api_options.yaml

# Zero-compile TRT-LLM 0.17+ fast path (--backend pytorch)
trtllm-serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --backend pytorch \
  --tp_size 1 --max_seq_len 8192 \
  --kv_cache_free_gpu_memory_fraction 0.85 \
  --extra_llm_api_options ./trtllm_extra_llm_api_options.yaml
```

- **NGC Docker & Artifacts:** Uses `nvcr.io/nvidia/tensorrt-llm/release:latest` (`--gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864`). Saved files: `build_and_serve_trtllm.sh`, `trtllm_extra_llm_api_options.yaml` (sets `enable_block_reuse`, `enable_chunked_prefill`, `cuda_graph_config`, `lora_config`), `docker-compose.trtllm.yml`.
- **Desktop RTX Tip / ทิปสำหรับเครื่องต่อจอ:** Keep `free_gpu_memory_fraction <= 0.85` on display-attached RTX cards to avoid OOM.

---

### 1.4 ExLlamaV2 + TabbyAPI (`--engine exllama_v2`)

**Best for:** Consumer 12–24 GB NVIDIA RTX GPUs (RTX 3060 / 3090 / 4070 / 4090 / 5090) needing fractional bit-per-weight (**EXL2**) compression and ultra-fast single-user generation.  
**จุดเด่นภาษาไทย:** คุ้มค่า VRAM ที่สุดสำหรับผู้ใช้เดี่ยวบนการ์ดจอ RTX 12–24 GB ปรับบิตละเอียดแบบ EXL2 (เช่น `3.5`/`4.0`/`5.0` bpw) พร้อมปรับ KV cache (`Q4`/`Q6`/`Q8`) อัตโนมัติผ่าน TabbyAPI

**Key Capabilities & Auto-Tuning:**
- **EXL2 Fractional Quantization:** `python3 convert.py -i <model> -o <work_dir> -cf <out_dir> -b <bpw> -hb 6` (maps `exl2_2bpw`→`2.5`, `exl2_3bpw`→`3.5`, `exl2_4bpw`→`4.0` default, `5bit`→`5.0`, `6bit`→`6.0`, `8bit`→`8.0`).
- **Auto-Tuned TabbyAPI KV Cache (`cache_mode`):**
  - **`Q4`:** Selected on ≤16 GB RTX cards or tight VRAM fits (saves ~10% extra footprint for long context).
  - **`Q6`:** Selected on 24–32 GB RTX cards when ≥4 GB headroom remains and weights ≤82% VRAM.
  - **`Q8`:** Selected on 24–32 GB RTX cards when ≥8 GB headroom remains and weights ≤65% VRAM.
- **Multi-GPU & LoRA:** Sets `gpu_split_auto: true` (`autosplit_reserve: [96]`), supports PEFT LoRA adapters in `tabbyapi_config.yml`, and runs via Docker `ghcr.io/theroyallab/tabbyapi:latest`.
- **Generated Artifacts:** `tabbyapi_config.yml`, `run_exllamav2.sh` (default port `5000` if port=0).

---

## 2. Apple Silicon Macs (`M1 / M2 / M3 / M4`)

### 2.1 MLX-LM (`--engine mlx`)

**Best for:** Native macOS arm64 inference using Apple Metal Unified Memory (zero CPU↔GPU copy overhead).  
**จุดเด่นภาษาไทย:** เอนจินเนทีฟสำหรับ Mac ชิป M1–M4 ใช้ Unified Memory ร่วมกันเต็มที่ แนะนำเผื่อหน่วยความจำไว้ในโควตา Metal ไม่เกิน 75% ของ RAM เครื่อง

**Two Deployment Workflows:**
1. **Peak Throughput (Fuse + Quantize):** Merge LoRA into base weights and quantize to 4-bit or 8-bit (`--q-group-size 64`):
   ```bash
   # 1. Optional: fuse LoRA adapter into base model
   python3 -m mlx_lm fuse \
     --model Qwen/Qwen2.5-7B-Instruct \
     --adapter-path ./adapters/thai-lora \
     --save-path ./artifacts/mlx/thai-assistant-fused

   # 2. Quantize to 4-bit (or 8-bit / fp16)
   python3 -m mlx_lm convert \
     --hf-path ./artifacts/mlx/thai-assistant-fused \
     --mlx-path ./artifacts/mlx/thai-assistant-4bit \
     -q --q-bits 4 --q-group-size 64

   # 3. Serve quantized MLX model (OpenAI-compatible /v1)
   python3 -m mlx_lm server \
     --model ./artifacts/mlx/thai-assistant-4bit \
     --host 127.0.0.1 --port 8080 --max-tokens 8192 --log-level INFO
   ```
2. **Instant LoRA Hot-Load (`--adapter-path`, no re-fusing):** When `enable_lora` is active with an adapter path, PanyaForge serves directly with `--adapter-path` so you can iterate on adapters immediately:
   ```bash
   python3 -m mlx_lm server \
     --model Qwen/Qwen2.5-7B-Instruct \
     --adapter-path ./adapters/thai-lora \
     --host 127.0.0.1 --port 8080 --max-tokens 8192 --log-level INFO
   ```
- **Supported Quantizations:** `4bit` (default), `8bit`, `6bit`, `3bit`, `fp16`/`bf16`.
- **Generated Artifacts:** `mlx_server_config.json`, `serve_mlx.sh` (auto-detects your local MLX Python venv).

---

## 3. Universal & Edge Platforms

### 3.1 llama.cpp (`--engine llama_cpp`)

**Best for:** Universal single-binary GGUF serving across NVIDIA CUDA, Apple Metal, AMD ROCm, Vulkan, and x86_64/ARM64 CPUs with hybrid GPU/RAM layer offloading (`-ngl`).  
**จุดเด่นภาษาไทย:** ไฟล์ GGUF เดียวรันได้ทุกแพลตฟอร์ม แนะนำ **`Q4_K_M`** (สมดุล), **`Q5_K_M`** (ภาษาไทยและโค้ดแม่นขึ้น), หรือ **`Q8_0`** (ใกล้เคียงต้นฉบับ) พร้อมเปิด FlashAttention และ KV cache 8-bit ประหยัดแรม

**Conversion & Serving Pipeline:**
```bash
# 1. Convert HF checkpoint to GGUF + quantize (plus optional LoRA GGUF)
python3 convert_hf_to_gguf.py Qwen/Qwen2.5-7B-Instruct --outfile ./artifacts/gguf/model-f16.gguf --outtype f16
llama-quantize ./artifacts/gguf/model-f16.gguf ./artifacts/gguf/model-q4_k_m.gguf Q4_K_M
# Optional LoRA: python3 convert_lora_to_gguf.py ./adapters/thai-lora --base Qwen/Qwen2.5-7B-Instruct --outfile ./artifacts/gguf/model-lora.gguf --outtype f16

# 2. Serve with FlashAttention, Q8_0 KV cache, Prometheus metrics, Jinja tool calling & prefix cache
llama-server -m ./artifacts/gguf/model-q4_k_m.gguf \
  --alias thai-gguf --host 127.0.0.1 --port 8080 \
  -c 8192 -ngl 99 -t 8 \
  --flash-attn -ctk q8_0 -ctv q8_0 \
  --metrics --jinja --cache-reuse 256
```
- **Auto-Tuning Details:** Uses `-ngl 99` on GPU/Metal (`-ngl 0` on `--gpu-profile cpu`), auto-enables `--flash-attn -ctk q8_0 -ctv q8_0` when memory is constrained (≤24 GB or model ≥50% of memory, halving KV-cache footprint), `--metrics` for Prometheus `/metrics`, `--jinja` for OpenAI tool calling, and `--cache-reuse 256` for prefix reuse.
- **Docker Images & Artifacts:** `ghcr.io/ggml-org/llama.cpp:server-cuda` (NVIDIA) or `ghcr.io/ggml-org/llama.cpp:server` (CPU/Metal/ROCm). Saved files: `run_llamacpp.sh`, `gguf_quant_guide.txt`.

---

### 3.2 Ollama (`--engine ollama`)

**Best for:** Zero-friction local desktop use and sharing packaged models across teams on macOS, Windows, and Linux.  
**จุดเด่นภาษาไทย:** ใช้งานง่ายที่สุด แพ็กไฟล์ GGUF + `Modelfile` (พร้อม `SYSTEM` prompt สองภาษาไทย/อังกฤษอัตโนมัติ) แล้วสร้างและแชร์ในทีมได้ทันที

```bash
# 1. Package model from PanyaForge-generated Modelfile (includes FROM, optional ADAPTER, num_ctx, num_gpu, bilingual SYSTEM)
ollama create thai-assistant -f Modelfile

# 2. Test interactively or serve OpenAI-compatible API at http://127.0.0.1:11434/v1
ollama run thai-assistant
OLLAMA_HOST=127.0.0.1:11434 ollama serve
```
- **Docker & Artifacts:** `ollama/ollama:latest` (`-p 11434:11434 -v ollama_data:/root/.ollama`, adds `--gpus all` on NVIDIA). Saved files: `Modelfile`, `run_ollama.sh`.

---

### 3.3 ONNX Runtime GenAI (`--engine onnx_genai`)

**Best for:** Zero-PyTorch deployment on **Windows DirectML** (AMD/Intel/NVIDIA via DirectX 12 without CUDA), NVIDIA CUDA, and portable x86_64/ARM64 CPU/Edge hosts.  
**จุดเด่นภาษาไทย:** รันโมเดลได้โดยไม่ต้องติดตั้ง PyTorch เด่นมากบน **Windows DirectML** (`-e dml`) ที่ใช้การ์ดจอ AMD/Intel/NVIDIA ผ่าน DirectX 12 ได้ทันที

**Execution Provider Selection (`-e`):**
- **`dml` (Windows DirectML):** Auto-selected on Windows or `--gpu-profile dml`/`directml`. Install `onnxruntime-genai-directml` and run natively on Windows (no Docker).
- **`cuda` (NVIDIA CUDA):** Auto-selected on NVIDIA profiles (`onnxruntime-genai-cuda`).
- **`cpu` (Cross-Platform CPU / Edge):** Auto-selected on `--gpu-profile cpu` or non-Windows CPU hosts (`onnxruntime-genai`).

```bash
# 1. Export portable INT4 ONNX graph (if LoRA is set, PanyaForge auto-generates a PEFT merge step first)
python3 -m onnxruntime_genai.models.builder \
  -m Qwen/Qwen2.5-7B-Instruct \
  -o ./artifacts/onnx-genai/thai-int4-dml \
  -p int4 -e dml -c ./artifacts/onnx-genai/cache

# 2. Serve OpenAI-compatible API (or run ./onnx_genai_runner.py for CLI streaming)
python3 ./onnx_genai_server.py \
  --model-dir ./artifacts/onnx-genai/thai-int4-dml \
  --model-name thai-edge --host 127.0.0.1 --port 8000 --max-length 8192
```
- **Generated Artifacts:** `onnx_genai_runner.py` (CLI streaming), `onnx_genai_server.py` (OpenAI `/v1` HTTP server), plus Docker command for `cuda`/`cpu`.

---

### 3.4 OpenVINO GenAI & OVMS (`--engine openvino`)

**Best for:** Hardware-accelerated inference on **Intel Core Ultra CPUs**, **Intel Arc iGPU/dGPU (`GPU`)**, and **Intel AI Boost NPU (`NPU`)** via OpenVINO Model Server (**OVMS**) or lightweight `openvino_genai`.  
**จุดเด่นภาษาไทย:** รีดประสิทธิภาพบนเครื่อง Intel Core Ultra ทั้ง CPU, การ์ดจอ Intel Arc และ NPU ประหยัดไฟ รองรับทั้งเซิร์ฟเวอร์ระดับ Production (`ovms`) และเซิร์ฟเวอร์ Python น้ำหนักเบา

**Device-Specific Export & Runtime Tuning:**
- **Intel CPU / Arc GPU (`--gpu-profile cpu` or `arc`/`igpu`/`intel_gpu`):**
  ```bash
  optimum-cli export openvino --model Qwen/Qwen2.5-7B-Instruct \
    --task text-generation-with-past --weight-format int4 \
    --group-size 128 --ratio 0.8 --sym ./artifacts/openvino/thai-int4
  ```
  - OVMS MediaPipe graph enables continuous batching (`max_num_seqs: 16`) and prefix caching (`enable_prefix_caching: true`). Docker passes `--device=/dev/dri` for Arc GPU.
- **Intel Core Ultra AI Boost NPU (`--gpu-profile npu`):**
  ```bash
  optimum-cli export openvino --model Qwen/Qwen2.5-7B-Instruct \
    --task text-generation-with-past --weight-format int4 \
    --sym --ratio 1.0 --group-size -1 ./artifacts/openvino/thai-int4
  ```
  - Uses channel-wise symmetric INT4 (`--group-size -1`), `max_num_seqs: 1`, and disables prefix caching for low-power NPU execution. Docker passes `--device=/dev/accel`.
- **Serving Options:**
  - **OVMS (Production OpenAI API at `/v3/chat/completions`):** `ovms --rest_bind_address 127.0.0.1 --rest_port 8000 --config_path ./ovms_config.json` (Docker: `openvino/model_server:latest`).
  - **Lightweight Local Python:** `python3 openvino_genai_server.py` (uses `openvino_genai.LLMPipeline`).
- **Generated Artifacts:** `ovms_config.json`, `graph.pbtxt`, `openvino_genai_server.py` (PEFT LoRA merge step included automatically when `--adapter` is set).

---

## 4. Exact PanyaForge CLI Reference / ตัวอย่างคำสั่ง CLI

### 4.1 Discover All 9 Engines & Local Hardware Recommendations

```bash
# Inspect all 9 engines, local binary detection, and recommendations for this machine
panyaforge deploy --list-engines

# Machine-readable JSON output (for scripts / CI / agents)
panyaforge deploy --list-engines --json
```

### 4.2 Generate Ready-to-Run Deployment Plans (`panyaforge deploy`)

Plans are saved automatically under `<workspace>/deployments/<engine>-<name>/` with executable `chmod +x` `.sh` scripts (add `--no-save` for dry preview or `--json` for structured output).

```bash
# 1. vLLM — NVIDIA RTX 4090 (FP8 + LoRA hot-load)
panyaforge deploy --engine vllm \
  --model Qwen/Qwen2.5-7B-Instruct \
  --adapter ./adapters/thai-lora \
  --name thai-vllm --gpu-profile rtx_4090_24g --quant auto --port 8000 --max-len 8192

# 2. vLLM — DeepSeek-R1 Reasoning on RTX 5090 (auto-enables deepseek_r1 parser)
panyaforge deploy --engine vllm \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-14B \
  --name r1-5090 --gpu-profile rtx_5090_32g --quant fp8 --port 8000

# 3. vLLM — AMD ROCm GPU
panyaforge deploy --engine vllm \
  --model Qwen/Qwen2.5-7B-Instruct \
  --name thai-rocm --gpu-profile rocm --quant auto --port 8000

# 4. SGLang — RadixAttention + FlashInfer on RTX 4090 (or Triton on rtx_3090_24g / rocm)
panyaforge deploy --engine sglang \
  --model Qwen/Qwen2.5-7B-Instruct \
  --name thai-agent --gpu-profile rtx_4090_24g --quant fp8 --port 30000 --max-len 16384

# 5. TensorRT-LLM — Blackwell RTX 5090 (NVFP4) / Ada RTX 4090 (FP8) / Ampere RTX 3090 (INT4-AWQ)
panyaforge deploy --engine tensorrt_llm \
  --model Qwen/Qwen2.5-32B-Instruct \
  --name qwen32b-trt --gpu-profile rtx_5090_32g --quant nvfp4 --port 8000 --tp 1

# 6. ExLlamaV2 / TabbyAPI — Consumer 12–24 GB RTX (EXL2 4bpw + auto Q4/Q6/Q8 KV cache)
panyaforge deploy --engine exllama_v2 \
  --model Qwen/Qwen2.5-14B-Instruct \
  --name qwen14b-exl2 --gpu-profile rtx_4070_12g --quant exl2_4bpw --port 5000

# 7. Apple Silicon MLX-LM — 4-bit quantized + LoRA hot-load
panyaforge deploy --engine mlx \
  --model Qwen/Qwen2.5-7B-Instruct \
  --adapter ./adapters/thai-mlx-lora \
  --name thai-mlx --gpu-profile apple_silicon --quant 4bit --port 8080

# 8. llama.cpp — Universal GGUF (Q5_K_M for strong Thai/code accuracy)
panyaforge deploy --engine llama_cpp \
  --model Qwen/Qwen2.5-7B-Instruct \
  --name thai-gguf --gpu-profile auto --quant q5_k_m --port 8080 --max-len 8192

# 9. Ollama — Local Desktop & Team Modelfile bundle
panyaforge deploy --engine ollama \
  --model Qwen/Qwen2.5-7B-Instruct \
  --name thai-ollama --quant q4_k_m --port 11434

# 10. ONNX Runtime GenAI — Windows DirectML (no CUDA required)
panyaforge deploy --engine onnx_genai \
  --model Qwen/Qwen2.5-7B-Instruct \
  --name thai-win-dml --gpu-profile dml --quant int4 --port 8000

# 11. OpenVINO GenAI / OVMS — Intel Core Ultra NPU (or --gpu-profile arc for Intel Arc GPU)
panyaforge deploy --engine openvino \
  --model Qwen/Qwen2.5-7B-Instruct \
  --name thai-intel-npu --gpu-profile npu --quant int4_ov --port 8000
```

### 4.3 Launch a Local OpenAI-Compatible Server (`panyaforge serve-model`)

`serve-model` invokes the PanyaForge serve bridge (`bridges/serve_bridge.py`) with the best detected Python environment and streams logs into `<workspace>/deployments/serve_<engine>_<id>.log`.

```bash
# Preview the exact resolved command without launching (--dry-run)
panyaforge serve-model --engine mlx \
  --model Qwen/Qwen2.5-7B-Instruct \
  --adapter ./adapters/thai-mlx-lora \
  --quant 4bit --port 8080 --dry-run

# Start a local vLLM server on NVIDIA RTX (loopback 127.0.0.1 by default)
panyaforge serve-model --engine vllm \
  --model Qwen/Qwen2.5-7B-Instruct \
  --gpu-profile rtx_4090_24g --quant fp8 --port 8000

# Start a local llama.cpp GGUF server
panyaforge serve-model --engine llama_cpp \
  --model ./artifacts/gguf/thai-q4_k_m.gguf \
  --port 8080

# Bind to LAN / 0.0.0.0 explicitly (guarded by env var for local safety)
PANYAFORGE_ALLOW_REMOTE_BIND=1 panyaforge serve-model --engine sglang \
  --model Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 30000
```

> **Security Note / หมายเหตุด้านความปลอดภัย:** `panyaforge serve-model` binds to loopback (`127.0.0.1`) by default. To expose the OpenAI endpoint on `0.0.0.0` or a non-loopback interface, set `PANYAFORGE_ALLOW_REMOTE_BIND=1` explicitly.

---

## 5. Pairing Local Serving Engines with PanyaForge Second Brain & OpenAI Proxy (เชื่อม Serving Engine กับสมองที่สอง)

PanyaForge's Second Brain exposes local OpenAI-compatible endpoints — `POST /v1/chat/completions`, `POST /v1/embeddings`, and `GET /v1/models` — that inject grounded Hybrid RAG / Knowledge Graph context before forwarding to **any** of the 9 local serving engines (**vLLM**, **SGLang**, **TensorRT-LLM**, **ExLlamaV2**, **MLX-LM**, **llama.cpp**, **Ollama**, **ONNX Runtime GenAI**, or **OpenVINO GenAI / OVMS**).

**สรุปภาษาไทย:** เอนจินเสิร์ฟโมเดลทั้ง 9 ตัวสามารถต่อเป็น Upstream LLM หรือเซิร์ฟเวอร์ Embedding ให้กับ OpenAI Proxy ของสมองที่สอง (`/v1/chat/completions` และ `/v1/embeddings`) ได้ทันที โดยตั้ง `upstream_base_url: "auto"` ให้ค้นหาเซิร์ฟเวอร์ที่รันอยู่ในเครื่องอัตโนมัติ หรือระบุ URL บน `127.0.0.1` โดยตรง

### 5.1 Upstream LLM Routing: `"auto"` Discovery vs. Explicit Localhost URL

| Connection Mode | Request Field (`POST /v1/chat/completions`) | How It Works (EN / TH) |
| :--- | :--- | :--- |
| **Auto-Discovery** | `"upstream_base_url": "auto"` | Scans `<workspace>/deployments/serve_*.json` for the most recent valid deployment launched via `panyaforge serve-model` (or `POST /api/deploy/serve`), resolves its loopback URL (`http://127.0.0.1:<port>/v1`, or `/v3` for OpenVINO OVMS), and falls back safely to context-only dry-run (`auto_fallback_dry_run`) if none is running. / ค้นหาไฟล์ `deployments/serve_*.json` ล่าสุดในเครื่องอัตโนมัติ และสลับเป็นโหมด dry-run คืนเฉพาะบริบทหากยังไม่เปิดเซิร์ฟเวอร์ |
| **Explicit Localhost** | `"upstream_base_url": "http://127.0.0.1:<port>/v1"` | Connects directly to any locally running engine: `8000/v1` (**vLLM**, **TensorRT-LLM**, **ONNX Runtime GenAI**), `30000/v1` (**SGLang**), `5000/v1` (**ExLlamaV2 / TabbyAPI**), `8080/v1` (**MLX-LM**, **llama.cpp**), `11434/v1` (**Ollama**), or `8000/v3` (**OpenVINO OVMS**). |
| **Offline Dry-Run** | Omit `upstream_base_url` or set `"dry_run": true` | Returns the retrieved Second Brain context, citations, and augmented messages with zero upstream LLM dependency. / คืนบริบทและแหล่งอ้างอิงทันทีโดยไม่ต้องเปิด LLM |

- **Virtual Second Brain Model Aliases (`/v1/models`):** Use `panyaforge-brain` or `panyaforge-rag` (hybrid BM25 + Vector), `panyaforge-graphrag` (`graph_hybrid`), `panyaforge-graph-local`, or `panyaforge-graph-global` to steer retrieval mode automatically.
- **Embeddings (`/v1/embeddings` & Vector Index):**
  - PanyaForge's built-in `POST /v1/embeddings` runs a zero-dependency pure-Rust offline embedder (`panyaforge-local-hash-256`, configurable 32–2048 dims).
  - For neural semantic embeddings in Hybrid RAG, configure `EmbeddingConfig` with `"provider": "openai_compat"` and `"endpoint_url"` pointing at a local embedding server (e.g., Ollama `http://127.0.0.1:11434/v1`, vLLM/SGLang/OpenVINO/ONNX `http://127.0.0.1:8000/v1`, or llama.cpp `http://127.0.0.1:8080/v1`). Any unavailable or rejected endpoint falls back cleanly to `local_hash`.
- **Loopback SSRF Guard:** Both `/v1/chat/completions` (`PANYAFORGE_ALLOW_REMOTE_PROXY=1`) and `openai_compat` embeddings (`PANYAFORGE_ALLOW_REMOTE_EMBEDDINGS=1`) restrict upstream URLs to loopback (`127.0.0.1`, `localhost`, `[::1]`) by default and always block cloud metadata and private/link-local ranges.

```bash
# Example: Query Second Brain Proxy with automatic local engine discovery
curl -s http://127.0.0.1:7860/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "panyaforge-brain",
    "upstream_base_url": "auto",
    "messages": [{"role": "user", "content": "สรุปการตั้งค่า deployment ล่าสุดในโปรเจกต์นี้"}]
  }'
```

### 5.2 Hardware-Aware LLM & Multilingual Embedding Pairing APIs

Use PanyaForge's two discovery APIs together to pick an optimal local LLM + Thai/English embedding pair for your machine:

1. **LLM Serving Recommendation — `GET /api/deploy/recommend-second-brain`** (optional `?model_path=...`, defaults to `scb10x/typhoon2.1-gemma3-4b` served as `panyaforge-brain-upstream` on `127.0.0.1:8000`, `max_model_len: 8192`, `enable_prefix_caching: true`):
   - **Apple Silicon:** `mlx` (`4bit`)
   - **NVIDIA GPU ≥ 24 GB (`ampere`/`ada`/`hopper`/`blackwell`):** `sglang` (RadixAttention reuses shared Second Brain system prompts across turns)
   - **NVIDIA GPU 12–16 GB or AMD ROCm:** `vllm` (`auto` quant)
   - **CPU-only:** `llama_cpp` (`q4_k_m`)
   - Returns `{ recommended_config, plan, proxy_endpoint: "/v1/chat/completions" }`.

2. **Curated Multilingual Embeddings Catalog — `GET /api/hf/embeddings-catalog`**:
   - Returns `{ models, hardware_recommendation }` pairing the **4 curated Thai+English RAG models** with a hardware tier (`gpu_multilingual_large` on ≥12 GB NVIDIA/AMD VRAM, `apple_silicon_mlx_embed` on Apple Silicon, `cpu_compact_embed` on compact GPU / ≥8 GB RAM CPU, or `offline_rust_local_hash` fallback):

| Model ID (Hugging Face) | Role | Context / Size | Best Use & Supported Serving Engines (EN / TH) |
| :--- | :--- | :--- | :--- |
| `BAAI/bge-m3` | `feature-extraction` (Embedding) | 8192 tok / ~1.2 GB FP16 | Default primary Thai+EN Hybrid RAG (Dense + Sparse + Multi-Vector, 1024-dim); recommended for ≥12 GB GPU or ≥16 GB Apple Silicon. Engines: `vllm`, `sglang`, `ollama`, `llama_cpp`, `onnx_genai`, `openvino`. |
| `intfloat/multilingual-e5-large` | `feature-extraction` (Embedding) | 1024-dim / ~1.1 GB FP16 | High-accuracy 100+ language semantic retrieval (`query:` / `passage:` prefixes) for Thai+EN notes. Engines: `vllm`, `sglang`, `llama_cpp`, `onnx_genai`, `openvino`. |
| `BAAI/bge-reranker-v2-m3` | `text-ranking` (Reranker) | 8192 tok / ~1.1 GB FP16 | Second-stage cross-encoder reranker boosting Thai+EN top-K precision (paired when VRAM ≥8 GB or RAM ≥16 GB). Engines: `vllm`, `sglang`, `llama_cpp`, `onnx_genai`, `openvino`. |
| `nomic-ai/nomic-embed-text-v1.5` | `feature-extraction` (Embedding) | 8192 tok / ~275 MB FP16 | Compact 137M Matryoshka (64–768 dims) embedder for 8 GB Macs, compact GPUs, and CPU laptops. Engines: `ollama`, `llama_cpp`, `vllm`, `onnx_genai`, `openvino`. |

```bash
# Inspect hardware-matched Second Brain LLM + Thai/EN embedding recommendations (default port 7860)
curl -s "http://127.0.0.1:7860/api/deploy/recommend-second-brain"
curl -s "http://127.0.0.1:7860/api/hf/embeddings-catalog"
```

### 5.3 Related Guides / เอกสารที่เกี่ยวข้อง

- [`docs/HYBRID_RAG_AND_GRAPHRAG.md`](./HYBRID_RAG_AND_GRAPHRAG.md) — Hybrid BM25 + Vector RAG, Knowledge Graph / DRIFT GraphRAG retrieval, and embedding index configuration.
- [`docs/BRAIN_TO_FINETUNE_BRIDGE.md`](./BRAIN_TO_FINETUNE_BRIDGE.md) — End-to-end bridge from Second Brain memories and OpenAI Proxy traffic into curated fine-tuning datasets and deployed local models.

---

## 6. Beyond-Paper OpenAI Proxy Models, Guardrails & SSRF Hardening (Phases 27–38)

> **สรุปภาษาไทย:** ส่วนเสริม OpenAI Proxy เพิ่ม Virtual Model ขั้นสูงกลุ่ม Beyond-Paper ครบ 6 ตัว (`panyaforge-agentic`, `panyaforge-raptor`, `panyaforge-architect`, `panyaforge-budget`, `panyaforge-hippo`, `panyaforge-prospective`), ระบบตรวจคำตอบหลังสร้างด้วย `verify_proxy_response_scoped` กับตัวเก็บ miss อัตโนมัติ `maybe_log_proxy_low_confidence` และการป้องกัน SSRF สำหรับ Upstream URL อย่างเข้มงวด

### 6.1 Beyond-Paper Virtual OpenAI Proxy Models (`/v1/models` & `/v1/chat/completions`)

In addition to the standard RAG/GraphRAG aliases in Section 5.1, `GET /v1/models` advertises all **6 Beyond-Paper virtual proxy models** (active on `POST /v1/chat/completions` when `retrieval_mode` stays at its default `hybrid`, and strictly tenant-isolated via `handle_chat_completions_scoped`):

| Virtual Model ID | Strategy | Retrieval & Context Pipeline | Scope Behavior |
| :--- | :--- | :--- | :--- |
| `panyaforge-agentic` | `agentic` | **Multi-Hop + MaxSim:** Iterative multi-hop retrieval with late-interaction MaxSim reranking and RAPTOR summary synthesis. | Scoped via `query_rag_agentic_scoped`; fail-closed on unauthorized/empty guest scopes. |
| `panyaforge-raptor` | `raptor` | **Hierarchical Pyramid:** Multi-resolution RAPTOR tree retrieval combining fine chunks and recursive cluster summaries. | Strictly scoped to `allowed_scopes` / `namespace`. |
| `panyaforge-architect` | `architect` | **Causal Lineage + Code Hotspots:** Prepends causal ADR decision lineage (`explain_decision_why_scoped`) to Agentic Multi-Hop RAG, plus workspace Code Hotspots summary. | Causal lineage + RAG stay strictly scoped; **Code Hotspots** are appended **only for unscoped callers** (`allowed_scopes.is_none()`) to prevent cross-workspace leakage. |
| `panyaforge-budget` | `budget` | **Adaptive 6-Stratum Context Budget Optimizer:** Allocates the context token window across 6 priority strata (`pack_adaptive_budget_scoped`, default `balanced` profile). | Strictly scoped to `allowed_scopes` / `namespace`. |
| `panyaforge-hippo` | `hippo` | **Neuro-Hippocampal Wave-2 Inhibitory Dual-Graph PPR:** Two-wave dual-graph Personalized PageRank retrieval (`query_wave2_hippo_scoped`) surfacing multi-hop associative context along with `detected_intent` and `wave2_triggered` metadata. | Strictly scoped to `allowed_scopes` / `namespace`; read-only (never persists dual-graph or synaptic weight files). |
| `panyaforge-prospective` | `prospective` | **Prospective Anticipatory Next-Hop Prefetch:** Predicts next-hop context, causal decision warnings, workflow/rule hints, and optional code blast hints (`predict_next_context_scoped`). | Memories, warnings, and workflow hints stay strictly scoped; **code blast hints** (`include_code_impact`) are included **only for unscoped callers** (`allowed_scopes.is_none()`). |

```bash
# Dry-run example: Query panyaforge-hippo (context-only, no upstream LLM required)
curl -s http://127.0.0.1:7860/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -d '{
    "model": "panyaforge-hippo",
    "dry_run": true,
    "messages": [{"role": "user", "content": "Trace multi-hop memories related to proxy authentication and SSRF hardening"}]
  }'
```

### 6.2 Post-Generation Citation Guardrail & Active Learning Flywheel Hook

- **Post-Generation Citation Guardrail (`verify_proxy_response_scoped`):** Verifies a generated proxy candidate answer claim-by-claim against the retrieved `RagHit` evidence passages (and active standing rules) via `rag::verifier::verify_answer_scoped`, returning a structured `VerificationReport` to flag unsupported or hallucinated claims while strictly enforcing `namespace` and `allowed_scopes`.
- **Low-Confidence Flywheel Hook (`maybe_log_proxy_low_confidence`):** Best-effort telemetry hook that writes a secret-redacted `LowConfidenceMiss` event (`agent_id: "openai_proxy"`) via `bridge::flywheel::log_retrieval_feedback_scoped` whenever retrieval returns zero hits or the top hit score falls below `min_score`. Blank queries, high-confidence hits (`score >= min_score`), and out-of-scope writes are safely skipped.

### 6.3 Hardened Upstream URL SSRF Protection (`validate_upstream_url`)

Every upstream LLM URL passed to `/v1/chat/completions` is validated before any outbound request (`http://` and `https://` only; loopback-only `localhost` / `127.0.0.0/8` / `::1` unless `PANYAFORGE_ALLOW_REMOTE_PROXY=1`). Even when remote upstream proxies are enabled, `validate_upstream_url` unconditionally blocks:

- **Cloud Metadata & Private/Local Networks:** AWS/GCP/Azure link-local metadata `169.254.169.254` (`169.254.0.0/16`), AWS EC2 IMDSv2 IPv6 `fd00:ec2::254` (IPv6 ULA `fc00::/7`), CGNAT / Alibaba metadata (`100.64.0.0/10` / `100.100.100.200`), RFC1918 private ranges, unspecified `0.0.0.0/8` and `::`, IPv6 link-local `fe80::/10`, and metadata / `.internal` / `.local` hostnames.
- **IPv6 Transition & Obfuscated IP Bypasses:** **6to4** (`2002::/16`), **Teredo** (`2001::/32`), IPv4-mapped (`::ffff:0:0/96`), NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`), IPv4-compatible/translated, discard-only (`100::/64`), and non-canonical numeric IPv4 forms (decimal, hex, octal, short dotted).
- **Authority, Port & Header Injection Hazards:** **Embedded credentials** (`user:pass@`), **port `0`**, query strings or fragments, backslashes / userinfo smuggling, and **raw or percent-encoded CRLF / control character injection** (as well as whitespace and Unicode bidi control characters).

