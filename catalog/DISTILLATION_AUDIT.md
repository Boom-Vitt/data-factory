# Open-Weight Model Distillation & Synthetic Data Rights Audit

Updated: 2026-12-01 20:38 UTC

| Model | Category | License | Distillation Status | Commercial Synthetic Data | Notes |
|---|---|---|---|:---:|---|
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | LLM / General & Code | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0 imposes no restriction on model outputs or distillation. |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | LLM / Multimodal / Code | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; safe teacher for distillation & synthetic SFT. |
| [Qwen/Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next) | Text-to-Code (80B-A3B) | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; top open teacher for coding synthetic data. |
| [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | ASR (52 langs incl. Thai) | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; pseudo-labeling Thai audio allowed. |
| [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | LLM / Reasoning & Code | `MIT` | **ALLOWED** | ✓ | MIT explicitly allows commercial use, distillation, and synthetic data. |
| [deepseek-ai/DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1) | Reasoning LLM | `MIT` | **ALLOWED** | ✓ | MIT; explicitly permits model distillation and synthetic CoT data. |
| [deepseek-ai/DeepSeek-OCR-2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) | OCR (Multilingual) | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; safe for synthetic OCR labeling. |
| [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | LLM / Code & General | `MIT` | **ALLOWED** | ✓ | MIT license; commercial distillation & outputs allowed. |
| [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) | OCR (Multilingual) | `MIT` | **ALLOWED** | ✓ | MIT license; safe for synthetic OCR data. |
| [ByteDance-Seed/Seed-Coder-8B-Reasoning](https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Reasoning) | Text-to-Code | `MIT` | **ALLOWED** | ✓ | MIT license; commercial distillation & synthetic data allowed. |
| [mistralai/Devstral-Small-2-24B-Instruct-2512](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512) | Text-to-Code / SWE | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; safe teacher for SWE/coding data. |
| [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | ASR (Thai + Multilingual) | `MIT` | **ALLOWED** | ✓ | MIT license; free for pseudo-labeling & distillation. |
| [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | LLM / General & Code | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; commercial distillation & synthetic data allowed. |
| [typhoon-ai/typhoon-ocr2-2b](https://huggingface.co/typhoon-ai/typhoon-ocr2-2b) | Thai OCR | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; safe teacher for Thai OCR synthetic pairs. |
| [iapp/OpenThai2.2-OCR-Markdown-20261127](https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127) | Thai OCR | `NVIDIA Open Model License` | **ALLOWED** | ✓ | NVIDIA Open Model License explicitly imposes NO restrictions on model outputs. |
| [nectec/Pathumma-asr-streaming-th-0.6b](https://huggingface.co/nectec/Pathumma-asr-streaming-th-0.6b) | Thai ASR | `NVIDIA Open Model License` | **ALLOWED** | ✓ | NVIDIA Open Model License allows commercial use & unrestricted outputs. |
| [nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | Multilingual/Thai ASR | `NVIDIA Open Model License` | **ALLOWED** | ✓ | Explicitly grants unrestricted use/sharing of generated outputs. |
| [aisingapore/Qwen-SEA-LION-v5-9B-GGUF](https://huggingface.co/aisingapore/Qwen-SEA-LION-v5-9B-GGUF) | Thai / SEA LLM | `MIT` | **ALLOWED** | ✓ | MIT license; verified base repo aisingapore/Qwen-SEA-LION-v5-9B is also MIT (fine-tuned on Apache-2.0 Qwen/Qwen3.5-9B, ungated). |
| [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Thai TTS / Voice Clone | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; synthetic speech generation allowed (respect voice-owner consent). |
| [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) | Thai TTS / Voice Clone | `Apache-2.0` | **ALLOWED** | ✓ | Apache-2.0; commercial synthetic audio allowed (with speaker consent). |
| [baidu/Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2) | OCR (Multilingual) | `MIT` | **ALLOWED** | ✓ | MIT license; safe teacher for OCR distillation. |
| [typhoon-ai/typhoon-asr-edge](https://huggingface.co/typhoon-ai/typhoon-asr-edge) | Thai ASR | `CC-BY-SA-4.0` | **SHAREALIKE_CAUTION** | — | CC-BY-SA-4.0 requires ShareAlike on derivatives; avoid mixing into proprietary closed training sets. |
| [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | LLM | `Llama 3.1 Community License` | **FORBIDDEN_OTHER_MODELS** | — | Prohibits using Llama outputs to improve any other non-Llama AI model. |
| [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) | LLM | `Gemma Terms of Use` | **RESTRICTED_CUSTOM_TOU** | — | Custom Gemma Terms of Use & Prohibited Use Policy; not pure MIT/Apache — review before distillation. |
| [aisingapore/Qwen-SEA-LION-OCR-4B](https://huggingface.co/aisingapore/Qwen-SEA-LION-OCR-4B) | Thai OCR | `Research-Use RAIL-M` | **FORBIDDEN_COMMERCIAL** | — | Strictly non-commercial research only; forbids production use of model, derivatives, or outputs. |
| [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | TTS / Voice Clone | `CC-BY-NC + Higgs Audio 2` | **FORBIDDEN_COMMERCIAL** | — | Weights are Non-Commercial (CC-BY-NC); do NOT use for commercial distillation. |
| [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3) | TTS / Voice Clone | `Fish Audio Research-NC` | **FORBIDDEN_COMMERCIAL** | — | Research & non-commercial use only. |
| [datalab-to/marker (weights)](https://github.com/datalab-to/marker) | OCR / PDF Parsing | `Modified AI Pubs OpenRAIL-M` | **FORBIDDEN_COMMERCIAL** | — | Repo code is Apache-2.0, but model weights cap commercial revenue (<$5M) & forbid competing models. |
| [datalab-to/surya (weights)](https://github.com/datalab-to/surya) | OCR / Document Layout | `Modified AI Pubs OpenRAIL-M` | **FORBIDDEN_COMMERCIAL** | — | Repo code is Apache-2.0, but Surya OCR model weights use Modified AI Pubs OpenRAIL-M (revenue cap <$5M & commercial restrictions). |
| [datalab-to/chandra (weights)](https://github.com/datalab-to/chandra) | OCR / Document Parsing | `Modified OpenRAIL-M` | **FORBIDDEN_COMMERCIAL** | — | Repo code is Apache-2.0, but Chandra OCR weights use Modified OpenRAIL-M (free only under $2M funding/revenue; forbids competing models). |
| [datalab-to/indra-ocr](https://huggingface.co/datalab-to/indra-ocr) | OCR | `Modified AI Pubs OpenRAIL-M` | **FORBIDDEN_COMMERCIAL** | — | Weights use Modified OpenRAIL-M; do NOT use as commercial OCR distillation teacher. |
| [JTS-AI/JaiTTS-F5TTS](https://huggingface.co/JTS-AI/JaiTTS-F5TTS) | Thai TTS | `CC-BY-NC-4.0` | **FORBIDDEN_COMMERCIAL** | — | Wrapper repos are Apache-2.0, but underlying JaiTTS weights are strictly Non-Commercial. |
| [scb10x/llama3.1-typhoon2-audio-8b-instruct](https://huggingface.co/scb10x/llama3.1-typhoon2-audio-8b-instruct) | Thai Audio / Speech LLM | `Llama 3.1 Community License` | **FORBIDDEN_OTHER_MODELS** | — | Repo code is Apache-2.0, but weights inherit Llama 3.1 restriction against training non-Llama models. |
