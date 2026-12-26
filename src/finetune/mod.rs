pub mod configs;
pub mod preference;
pub mod sft;
pub mod specialized;

use crate::brain::types::BrainDatasetFormat;
use crate::collect::{extract_pairs, list_session_files, read_jsonl_records};
use crate::config::{atomic_write, StorePaths};
use crate::media::{load_all_asr, load_all_ocr};
use crate::preprocess::{assign_session_split, load_processed_splits, ProcessedPair};
use crate::types::{
    FinetuneBackend, FinetuneConfig, FinetuneExportResult, FinetuneMethod, FinetuneParadigm,
    GpuDeviceInfo, HardwareInfo, TurnPair,
};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

const FALLBACK_SPLIT_SEED: u64 = 42;
const FALLBACK_TRAIN_RATIO: f64 = 0.85;
const FALLBACK_VAL_RATIO: f64 = 0.10;
const FALLBACK_TEST_RATIO: f64 = 0.05;

/// Returns rich bilingual (EN + TH) metadata for all 15 supported fine-tuning paradigms.
pub fn list_paradigms() -> Vec<Value> {
    FinetuneParadigm::all()
        .iter()
        .map(|&paradigm| paradigm_metadata(paradigm))
        .collect()
}

fn paradigm_metadata(paradigm: FinetuneParadigm) -> Value {
    match paradigm {
        FinetuneParadigm::SftChatml => json!({
            "id": paradigm.as_str(),
            "category": "SFT",
            "name_en": "ChatML / OpenAI Messages SFT",
            "name_th": "การเทรนบทสนทนาแบบ ChatML / OpenAI Messages (SFT)",
            "desc_en": "Start here for most chat fine-tuning: standard multi-role messages format compatible with MLX, TRL, Unsloth, Axolotl, LLaMA-Factory, and OpenAI. Pick SFT first to teach style and task behavior before running preference alignment (DPO/SimPO).",
            "desc_th": "จุดเริ่มต้นหลักสำหรับงานเทรนแชตทั่วไป: สอนสไตล์การตอบและการทำตามคำสั่งด้วยรูปแบบ messages มาตรฐาน รองรับ MLX, TRL, Unsloth, Axolotl, LLaMA-Factory และ OpenAI เลือกใช้ SFT ก่อนหากต้องการสอนพฤติกรรมใหม่ ก่อนต่อยอดด้วย DPO/SimPO",
            "schema_example": {
                "source": "claude",
                "messages": [
                    {
                        "role": "user",
                        "content": "สรุปความแตกต่างระหว่าง LoRA และ QLoRA"
                    },
                    {
                        "role": "assistant",
                        "content": "LoRA เทรนอะแดปเตอร์บนโมเดล 16-bit ส่วน QLoRA บีบอัดโมเดลฐานเป็น 4-bit เพื่อลดการใช้ VRAM อย่างมาก"
                    }
                ]
            },
            "recommended_methods": ["qlora", "lora", "dora", "full"],
            "supported_backends": ["mlx", "trl", "unsloth", "llama_factory", "axolotl", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::SftSharegpt => json!({
            "id": paradigm.as_str(),
            "category": "SFT",
            "name_en": "ShareGPT Conversations SFT",
            "name_th": "การเทรนบทสนทนาแบบ ShareGPT (SFT)",
            "desc_en": "Multi-turn human/gpt conversation format for SFT. Pick this over ChatML when your LLaMA-Factory, Axolotl, or Unsloth pipeline specifically expects ShareGPT conversations/from/value fields.",
            "desc_th": "รูปแบบบทสนทนาหลายรอบแบบ human/gpt สำหรับ SFT เลือกใช้แทน ChatML เมื่อไปป์ไลน์ LLaMA-Factory, Axolotl หรือ Unsloth ของคุณตั้งค่าไว้รองรับโครงสร้าง conversations/from/value โดยเฉพาะ",
            "schema_example": {
                "source": "claude",
                "conversations": [
                    {
                        "from": "human",
                        "value": "Explain zero-copy parsing in Rust."
                    },
                    {
                        "from": "gpt",
                        "value": "Zero-copy parsing borrows slices directly from the input buffer instead of allocating owned Strings."
                    }
                ]
            },
            "recommended_methods": ["qlora", "lora", "dora"],
            "supported_backends": ["llama_factory", "axolotl", "unsloth", "trl", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::SftAlpaca => json!({
            "id": paradigm.as_str(),
            "category": "SFT",
            "name_en": "Stanford Alpaca Instruction SFT",
            "name_th": "การเทรนคำสั่งรอบเดียวแบบ Alpaca (SFT)",
            "desc_en": "Single-turn instruction-following dataset with explicit instruction, optional input context, and target output. Pick this over ChatML for stateless one-shot tasks (summarization, translation, extraction) or existing Alpaca configs.",
            "desc_th": "ชุดข้อมูลสอนทำตามคำสั่งแบบรอบเดียวที่แยกฟิลด์ instruction, input และ output ชัดเจน เลือกใช้แทน ChatML เมื่อเป็นงานจบในครั้งเดียวไม่ต้องจำบริบทแชต (เช่น สรุป แปล สกัดข้อมูล) หรือใช้คอนฟิกสไตล์ Alpaca เดิม",
            "schema_example": {
                "instruction": "Write a concise Thai release note for v0.2.",
                "input": "",
                "output": "รุ่น v0.2 รองรับการส่งออกชุดข้อมูล 15 รูปแบบและการรันโมเดลบน RTX และ Apple Silicon",
                "source": "claude"
            },
            "recommended_methods": ["qlora", "lora", "full"],
            "supported_backends": ["llama_factory", "axolotl", "unsloth", "trl", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::SftCompletions => json!({
            "id": paradigm.as_str(),
            "category": "SFT",
            "name_en": "Prompt / Completion SFT",
            "name_th": "การเทรนต่อข้อความแบบ Prompt / Completion (SFT)",
            "desc_en": "Classic prompt-to-completion format without chat templates. Pick this over ChatML for direct text continuation, fixed-template generation, MLX completion training, or adapting non-chat base models.",
            "desc_th": "รูปแบบคำสั่งคู่กับผลลัพธ์โดยตรงโดยไม่ครอบ chat template เลือกใช้แทน ChatML สำหรับงานต่อข้อความ สร้างผลลัพธ์ตามแพตเทิร์นตายตัว การเทรนแบบ completion บน MLX หรือปรับแต่งโมเดลฐานที่ไม่ได้ใช้ฟอร์แมตแชต",
            "schema_example": {
                "prompt": "Convert 42 Celsius to Fahrenheit:",
                "completion": "107.6 Fahrenheit",
                "source": "claude"
            },
            "recommended_methods": ["lora", "qlora", "full"],
            "supported_backends": ["mlx", "trl", "axolotl", "unsloth", "llama_factory", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::Dpo => json!({
            "id": paradigm.as_str(),
            "category": "Alignment",
            "name_en": "Direct Preference Optimization (DPO)",
            "name_th": "การปรับจูนความพึงพอใจโดยตรง (DPO)",
            "desc_en": "Post-SFT alignment using (chosen, rejected) answer pairs without training a separate reward model. Pick DPO over SFT when the model already follows instructions and you have paired good/bad answers to cut hallucinations or refine tone.",
            "desc_th": "ปรับพฤติกรรมโมเดลหลังทำ SFT ด้วยคู่คำตอบที่ดี (chosen) และไม่ดี (rejected) โดยไม่ต้องเทรน Reward Model แยก เลือกใช้แทน SFT เมื่อโมเดลตอบคำสั่งได้อยู่แล้วแต่ต้องการลดอาการมั่ว ปรับน้ำเสียง หรือคัดให้ตอบตรงใจมากขึ้น",
            "schema_example": {
                "prompt": "How should I handle secrets in a training dataset?",
                "chosen": "Scrub API keys, tokens, emails, and private credentials before export and verify zero leakage with a redaction pass.",
                "rejected": "Keep raw logs unchanged and assume the model will ignore secrets.",
                "format": "dpo",
                "mined": true,
                "chosen_score": 0.89,
                "rejected_score": 0.24,
                "source": "claude"
            },
            "recommended_methods": ["qlora", "lora", "dora"],
            "supported_backends": ["trl", "unsloth", "llama_factory", "axolotl", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::Orpo => json!({
            "id": paradigm.as_str(),
            "category": "Alignment",
            "name_en": "Odds Ratio Preference Optimization (ORPO)",
            "name_th": "การเทรน SFT พร้อมปรับความพึงพอใจในรอบเดียว (ORPO)",
            "desc_en": "Reference-free single-stage alignment combining SFT loss and odds-ratio preference penalty. Pick ORPO over separate SFT + DPO when starting from a base model or running on tight VRAM and wanting one unified pass.",
            "desc_th": "รวมการเทรน SFT และปรับความพึงพอใจไว้ในรอบเดียวโดยไม่ต้องโหลดโมเดลอ้างอิง เลือกใช้แทนการทำ SFT แล้วต่อด้วย DPO เมื่อเริ่มจากโมเดลฐานหรือมี VRAM จำกัดและต้องการจบงานในขั้นตอนเดียว",
            "schema_example": {
                "prompt": "สรุปแนวทางลด hallucination ของโมเดลภาษา",
                "chosen": "คัดกรองข้อมูลคุณภาพสูง ทำ grounding ด้วยเอกสารอ้างอิง และปรับจูนด้วยคู่คำตอบที่ต้องการและไม่ต้องการ",
                "rejected": "เพิ่ม temperature ให้สูงขึ้นเพื่อให้โมเดลสร้างคำตอบที่หลากหลายกว่าเดิม",
                "format": "orpo",
                "mined": true,
                "chosen_score": 0.91,
                "rejected_score": 0.28,
                "source": "claude"
            },
            "recommended_methods": ["qlora", "lora", "dora"],
            "supported_backends": ["trl", "unsloth", "llama_factory", "axolotl", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::Simpo => json!({
            "id": paradigm.as_str(),
            "category": "Alignment",
            "name_en": "Simple Preference Optimization (SimPO)",
            "name_th": "การปรับความพึงพอใจแบบไร้โมเดลอ้างอิงและคุมความยาว (SimPO)",
            "desc_en": "Reference-free post-SFT preference alignment optimizing length-normalized log-probability margins. Pick SimPO over DPO to save reference-model VRAM and discourage overly verbose answers.",
            "desc_th": "ปรับความพึงพอใจหลัง SFT โดยเทียบค่าเฉลี่ย log-probability ต่อความยาวคำตอบโดยตรงโดยไม่ใช้โมเดลอ้างอิง เลือกใช้แทน DPO เมื่อต้องการประหยัด VRAM และป้องกันไม่ให้โมเดลตอบยืดยาวเกินจำเป็น",
            "schema_example": {
                "prompt": "Why use SimPO over classic DPO?",
                "chosen": "SimPO removes the reference model during training and optimizes length-normalized log-probability margins directly.",
                "rejected": "SimPO requires training two separate reward models before alignment.",
                "format": "simpo",
                "mined": true,
                "chosen_score": 0.88,
                "rejected_score": 0.21,
                "source": "claude"
            },
            "recommended_methods": ["qlora", "lora"],
            "supported_backends": ["trl", "llama_factory", "axolotl", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::Kto => json!({
            "id": paradigm.as_str(),
            "category": "Alignment",
            "name_en": "Kahneman-Tversky Optimization (KTO)",
            "name_th": "การปรับจูนด้วยสัญญาณชอบ/ไม่ชอบแบบเดี่ยว (KTO)",
            "desc_en": "Binary desirability alignment (thumbs up / thumbs down) on unpaired prompt-completion logs. Pick KTO over DPO/ORPO/SimPO when you only have individual good/bad ratings rather than matched chosen+rejected pairs.",
            "desc_th": "ปรับพฤติกรรมโมเดลจากสัญญาณถูกใจ/ไม่ถูกใจ (true/false) ของคำตอบเดี่ยว เลือกใช้แทน DPO/ORPO/SimPO เมื่อข้อมูลที่มีเป็นเพียงคะแนนดี/ไม่ดีรายข้อ ไม่มีคู่คำตอบ chosen กับ rejected สำหรับคำถามเดียวกัน",
            "schema_example": {
                "prompt": "Explain why evaluation holdouts must never enter train.jsonl.",
                "completion": "Training on evaluation samples causes data leakage and inflates benchmark metrics without improving real generalization.",
                "label": true,
                "quality_score": 0.92
            },
            "recommended_methods": ["qlora", "lora"],
            "supported_backends": ["trl", "llama_factory", "axolotl", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::Grpo => json!({
            "id": paradigm.as_str(),
            "category": "RL / Reasoning",
            "name_en": "GRPO / Verifiable RL (RLVR)",
            "name_th": "การฝึกการให้เหตุผลด้วยรางวัลที่ตรวจอัตโนมัติได้ (GRPO / RLVR)",
            "desc_en": "Group Relative Policy Optimization with deterministic verifiers (math, code, JSON schema, exact match). Pick GRPO/RLVR over SFT or DPO when correctness can be verified programmatically and you want stronger multi-step reasoning.",
            "desc_th": "ฝึกให้โมเดลคิดวิเคราะห์เป็นขั้นตอนด้วย RL ร่วมกับตัวตรวจคำตอบอัตโนมัติ (คณิตศาสตร์ โค้ด JSON schema และคำตอบตรงตัว) เลือกใช้แทน SFT หรือ DPO เมื่องานมีเกณฑ์ถูกผิดที่ตรวจด้วยโปรแกรมได้ชัดเจนและต้องการยกระดับความสามารถในการให้เหตุผล",
            "schema_example": {
                "prompt": "Calculate 17 * 24 and return the exact integer.",
                "ground_truth": "408",
                "verifier": "math",
                "reward_rules": {
                    "format_reward": 0.2,
                    "accuracy_reward": 0.8
                },
                "source": "claude"
            },
            "recommended_methods": ["qlora", "lora", "full"],
            "supported_backends": ["trl", "unsloth", "verl", "axolotl", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::Cpt => json!({
            "id": paradigm.as_str(),
            "category": "Pretraining",
            "name_en": "Continued Pretraining (CPT)",
            "name_th": "การเทรนต่อยอดความรู้เฉพาะโดเมน (CPT)",
            "desc_en": "Packed raw domain text separated by <|endoftext|> tokens. Pick CPT before SFT when a base model lacks domain knowledge, internal terminology, or Thai fluency—it injects raw knowledge rather than teaching chat behavior.",
            "desc_th": "รวมข้อความดิบเฉพาะทางคั่นด้วย <|endoftext|> เพื่อเติมคลังความรู้ให้โมเดลฐาน เลือกทำ CPT ก่อน SFT เมื่อโมเดลยังขาดความรู้เฉพาะโดเมน ศัพท์เฉพาะองค์กร หรือความคล่องภาษาไทย เพราะ CPT เน้นเติมความรู้ดิบไม่ใช่สอนรูปแบบการโต้ตอบ",
            "schema_example": {
                "text": "เอกสารความรู้เฉพาะทางขององค์กร...\n<|endoftext|>\nบทความเทคนิคเพิ่มเติมสำหรับการปรับโดเมนโมเดล..."
            },
            "recommended_methods": ["lora", "qlora", "full"],
            "supported_backends": ["mlx", "trl", "unsloth", "llama_factory", "axolotl", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::ToolCalling => json!({
            "id": paradigm.as_str(),
            "category": "Specialized",
            "name_en": "Function & Tool Calling",
            "name_th": "การฝึกเรียกใช้เครื่องมือและฟังก์ชัน (Tool Calling)",
            "desc_en": "Structured tool JSON schemas paired with multi-step tool_calls and tool-result trajectories. Pick this over plain SFT when building agents that must call APIs, emit valid JSON arguments, and synthesize tool outputs.",
            "desc_th": "ชุดข้อมูลนิยามฟังก์ชัน JSON Schema พร้อมลำดับการเรียกเครื่องมือ (tool_calls) และผลลัพธ์ เลือกใช้แทน SFT ทั่วไปเมื่อสร้างโมเดลเอเจนต์ที่ต้องเรียก API ส่งพารามิเตอร์ JSON ให้ถูกต้อง และสรุปผลจากเครื่องมือได้หลายขั้นตอน",
            "schema_example": {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_docs",
                            "description": "Search local project documentation",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"}
                                },
                                "required": ["query"]
                            }
                        }
                    }
                ],
                "messages": [
                    {
                        "role": "user",
                        "content": "Find the deployment port in our docs."
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "search_docs",
                                    "arguments": "{\"query\":\"deployment port\"}"
                                }
                            }
                        ]
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "name": "search_docs",
                        "content": "Default port is 8000."
                    },
                    {
                        "role": "assistant",
                        "content": "The default deployment port is 8000."
                    }
                ]
            },
            "recommended_methods": ["qlora", "lora", "dora"],
            "supported_backends": ["mlx", "trl", "unsloth", "llama_factory", "axolotl", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::Router => json!({
            "id": paradigm.as_str(),
            "category": "Specialized",
            "name_en": "Prompt Complexity Router / Classifier",
            "name_th": "โมเดลคัดแยกความยากง่ายและจัดเส้นทางคำสั่ง (Router)",
            "desc_en": "Auto-labeled complexity (easy/medium/hard) and domain classification records usable by sequence classifiers or tiny LLM routers. Pick this when you want a fast front-door model to send easy prompts locally and hard prompts to frontier models.",
            "desc_th": "ชุดข้อมูลติดป้ายระดับความยาก (easy/medium/hard) และหมวดหมู่งาน ใช้ได้ทั้งกับตัวจำแนกข้อความและ LLM ขนาดเล็ก เลือกใช้เมื่อต้องการโมเดลหน้าด่านที่คัดแยกคำสั่งง่ายส่งให้โมเดลโลคอล และส่งงานซับซ้อนไปโมเดลขนาดใหญ่เพื่อประหยัดต้นทุน",
            "schema_example": {
                "text": "ช่วยรีวิวสถาปัตยกรรมฐานข้อมูลและวางแผน migration แบบ zero-downtime",
                "label": "hard",
                "domain": "review",
                "messages": [
                    {
                        "role": "user",
                        "content": "Classify the complexity (easy, medium, hard) and domain (code, thai, review, reasoning, general) of the following prompt.\n\nPrompt:\nช่วยรีวิวสถาปัตยกรรมฐานข้อมูลและวางแผน migration แบบ zero-downtime"
                    },
                    {
                        "role": "assistant",
                        "content": "{\"domain\":\"review\",\"label\":\"hard\"}"
                    }
                ]
            },
            "recommended_methods": ["lora", "qlora", "full"],
            "supported_backends": ["trl", "unsloth", "llama_factory", "axolotl", "mlx", "torchtune", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::Embeddings => json!({
            "id": paradigm.as_str(),
            "category": "Specialized",
            "name_en": "Embeddings & Contrastive Reranker",
            "name_th": "การเทรนโมเดลค้นหาความหมายและจัดอันดับ (Embeddings / Reranker)",
            "desc_en": "Contrastive (query, positive, negative) triplets sampled across distinct sessions. Pick this instead of generative SFT when improving RAG retrieval accuracy, semantic search, or multilingual document reranking (BGE-M3, SEA-Embedding).",
            "desc_th": "ชุดข้อมูลสามส่วน (query, positive, negative) ที่จับคู่คำตอบไม่เกี่ยวข้องข้ามเซสชัน เลือกใช้แทน SFT เชิงสร้างข้อความเมื่อต้องการปรับจูนโมเดลสำหรับระบบ RAG ค้นหาความหมาย หรือจัดอันดับเอกสารหลายภาษา (เช่น BGE-M3, SEA-Embedding)",
            "schema_example": {
                "query": "วิธีตั้งค่า QLoRA 4-bit บนการ์ดจอ RTX",
                "positive": "ใช้ bitsandbytes NF4 ร่วมกับ LoRA rank 16 และ gradient checkpointing เพื่อลดการใช้ VRAM",
                "negative": "วิธีทำต้มยำกุ้งน้ำข้นสูตรดั้งเดิม",
                "session": "sess-ml-01",
                "negative_session": "sess-food-09",
                "source": "claude"
            },
            "recommended_methods": ["lora", "full"],
            "supported_backends": ["trl", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::VisionOcr => json!({
            "id": paradigm.as_str(),
            "category": "Multimodal",
            "name_en": "Vision-Language Document OCR",
            "name_th": "โมเดลอ่านข้อความเอกสารและภาพ (Vision OCR VLM)",
            "desc_en": "Multimodal image + transcription chat pairs with strict train/val/test holdout enforcement. Pick this when fine-tuning VLMs (Qwen-VL, Typhoon-OCR, LLaVA) to read scanned documents, Thai invoices, forms, or screenshots.",
            "desc_th": "ชุดข้อมูลภาพคู่กับข้อความถอดความแบบ Multimodal พร้อมกันข้อมูลชุดทดสอบไม่ให้หลุดเข้าชุดเทรนอย่างเคร่งครัด เลือกใช้สำหรับปรับจูนโมเดล VLM (Qwen-VL, Typhoon-OCR, LLaVA) เพื่ออ่านเอกสารสแกน ใบเสร็จภาษาไทย แบบฟอร์ม หรือภาพหน้าจอ",
            "schema_example": {
                "images": ["/path/to/thai_invoice.png"],
                "messages": [
                    {
                        "role": "user",
                        "content": "<image>\nTranscribe all text from this image accurately."
                    },
                    {
                        "role": "assistant",
                        "content": "ใบเสร็จรับเงิน เลขที่ INV-2026-001 ยอดสุทธิ 1,500.00 บาท"
                    }
                ],
                "source": "invoices"
            },
            "recommended_methods": ["qlora", "lora"],
            "supported_backends": ["mlx", "unsloth", "llama_factory", "trl", "deepspeed", "ms_swift"]
        }),

        FinetuneParadigm::SpeechAsr => json!({
            "id": paradigm.as_str(),
            "category": "Multimodal",
            "name_en": "Speech-to-Text ASR",
            "name_th": "โมเดลถอดเสียงเป็นข้อความ (Speech ASR)",
            "desc_en": "Audio path + ground-truth transcript manifests with duration and language metadata and strict test holdout enforcement. Pick this when fine-tuning speech models (Whisper, Typhoon ASR) on Thai meetings, domain jargon, or local accents.",
            "desc_th": "ชุดข้อมูลไฟล์เสียงคู่กับข้อความเฉลยพร้อมความยาวและรหัสภาษา โดยแยกชุดทดสอบอย่างเคร่งครัด เลือกใช้สำหรับปรับจูนโมเดลถอดเสียง (Whisper, Typhoon ASR) ให้แม่นยำขึ้นกับเสียงประชุมภาษาไทย ศัพท์เฉพาะทาง หรือสำเนียงท้องถิ่น",
            "schema_example": {
                "audio": "/path/to/thai_meeting_01.wav",
                "text": "สวัสดีครับ วันนี้เราจะสรุปแผนการพัฒนาโมเดลภาษาไทย",
                "duration": 4.2,
                "language": "th",
                "source": "meetings"
            },
            "recommended_methods": ["lora", "full"],
            "supported_backends": ["trl", "llama_factory", "deepspeed", "ms_swift"]
        }),
    }
}

fn processed_to_turn_pair(p: ProcessedPair) -> TurnPair {
    TurnPair {
        source: p.source,
        session: p.session,
        prompt: p.prompt,
        answer: p.answer,
        model: p.model,
        ts: p.ts,
        tool_calls: p.tool_calls,
    }
}

fn move_first_session_to_train(donor: &mut Vec<TurnPair>, train: &mut Vec<TurnPair>) {
    if let Some(first_session) = donor.first().map(|p| p.session.clone()) {
        let mut remaining = Vec::with_capacity(donor.len());
        for pair in donor.drain(..) {
            if pair.session == first_session {
                train.push(pair);
            } else {
                remaining.push(pair);
            }
        }
        *donor = remaining;
    }
}

fn ensure_non_empty_train(
    train: &mut Vec<TurnPair>,
    val: &mut Vec<TurnPair>,
    test: &mut Vec<TurnPair>,
) {
    if !train.is_empty() {
        return;
    }
    if !val.is_empty() {
        move_first_session_to_train(val, train);
    } else if !test.is_empty() {
        move_first_session_to_train(test, train);
    }
}

fn load_turn_pair_splits(paths: &StorePaths) -> (Vec<TurnPair>, Vec<TurnPair>, Vec<TurnPair>, Vec<String>) {
    let mut notes = Vec::new();

    if let Some((tr, va, te)) = load_processed_splits(paths) {
        if !(tr.is_empty() && va.is_empty() && te.is_empty()) {
            let mut train: Vec<TurnPair> = tr.into_iter().map(processed_to_turn_pair).collect();
            let mut val: Vec<TurnPair> = va.into_iter().map(processed_to_turn_pair).collect();
            let mut test: Vec<TurnPair> = te.into_iter().map(processed_to_turn_pair).collect();
            ensure_non_empty_train(&mut train, &mut val, &mut test);
            notes.push(format!(
                "Loaded preprocessed splits from {} (train={}, val={}, test={}).",
                paths.processed.display(),
                train.len(),
                val.len(),
                test.len()
            ));
            return (train, val, test, notes);
        }
    }

    let session_files = list_session_files(paths);
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut test = Vec::new();

    for file in &session_files {
        let records = read_jsonl_records(file);
        for pair in extract_pairs(&records) {
            let split_key = if pair.session.trim().is_empty() {
                pair.source.as_str()
            } else {
                pair.session.as_str()
            };
            match assign_session_split(
                split_key,
                FALLBACK_SPLIT_SEED,
                FALLBACK_TRAIN_RATIO,
                FALLBACK_VAL_RATIO,
                FALLBACK_TEST_RATIO,
            ) {
                "val" => val.push(pair),
                "test" => test.push(pair),
                _ => train.push(pair),
            }
        }
    }

    ensure_non_empty_train(&mut train, &mut val, &mut test);

    if train.is_empty() && val.is_empty() && test.is_empty() {
        notes.push(
            "No conversation turns found in processed splits or sessions. Run `collect` or `import` first."
                .to_string(),
        );
    } else {
        notes.push(format!(
            "No preprocessed splits found; extracted and split raw sessions deterministically by session (seed={}, 85/10/5).",
            FALLBACK_SPLIT_SEED
        ));
    }

    (train, val, test, notes)
}

fn serialize_jsonl(rows: &[Value]) -> Result<String> {
    let mut buf = String::new();
    for row in rows {
        buf.push_str(&serde_json::to_string(row)?);
        buf.push('\n');
    }
    Ok(buf)
}

fn write_jsonl_atomic(path: &Path, rows: &[Value]) -> Result<()> {
    let content = serialize_jsonl(rows)?;
    atomic_write(path, content.as_bytes())
        .with_context(|| format!("failed to write JSONL file {}", path.display()))
}

fn resolve_output_dir(paths: &StorePaths, cfg: &FinetuneConfig) -> PathBuf {
    if let Some(ref custom) = cfg.output_dir {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    paths.models.join(format!(
        "{}-{}",
        cfg.paradigm.as_str(),
        cfg.backend.as_str()
    ))
}

/// Exports a paradigm-specific dataset (`train.jsonl`, `val.jsonl`, `test.jsonl`, plus
/// `valid.jsonl` for MLX and legacy `paths.root/train.jsonl` for ChatML SFT) along with
/// backend training configs and a launch script.
pub fn export_dataset(paths: &StorePaths, cfg: &FinetuneConfig) -> Result<FinetuneExportResult> {
    let export_dir = paths.exports.join(cfg.paradigm.as_str());
    fs::create_dir_all(&export_dir)
        .with_context(|| format!("failed to create export directory {}", export_dir.display()))?;

    let mut notes = Vec::new();
    let (train_rows, val_rows, test_rows): (Vec<Value>, Vec<Value>, Vec<Value>) = match cfg.paradigm
    {
        FinetuneParadigm::VisionOcr => {
            let records = load_all_ocr(paths);
            if records.is_empty() {
                notes.push(
                    "No indexed OCR records found. Run `panyaforge ocr <folder>` first to index image+text manifests."
                        .to_string(),
                );
            }
            specialized::format_vision_ocr(&records)
        }
        FinetuneParadigm::SpeechAsr => {
            let records = load_all_asr(paths);
            if records.is_empty() {
                notes.push(
                    "No indexed ASR records found. Run `panyaforge asr <folder>` first to index audio+transcript datasets."
                        .to_string(),
                );
            }
            specialized::format_speech_asr(&records)
        }
        paradigm => {
            let (train_pairs, val_pairs, test_pairs, split_notes) = load_turn_pair_splits(paths);
            notes.extend(split_notes);
            format_text_splits(paradigm, &train_pairs, &val_pairs, &test_pairs, &mut notes)
        }
    };

    let train_path = export_dir.join("train.jsonl");
    let val_path = export_dir.join("val.jsonl");
    let test_path = export_dir.join("test.jsonl");

    write_jsonl_atomic(&train_path, &train_rows)?;
    write_jsonl_atomic(&val_path, &val_rows)?;
    write_jsonl_atomic(&test_path, &test_rows)?;

    if cfg.backend == FinetuneBackend::Mlx {
        let valid_path = export_dir.join("valid.jsonl");
        write_jsonl_atomic(&valid_path, &val_rows)?;
        notes.push(format!(
            "Wrote MLX validation mirror {} ({} rows) for mlx_lm.lora.",
            valid_path.display(),
            val_rows.len()
        ));
    }

    if cfg.paradigm == FinetuneParadigm::SftChatml {
        let legacy_path = paths.root.join("train.jsonl");
        let mut combined =
            Vec::with_capacity(train_rows.len() + val_rows.len() + test_rows.len());
        combined.extend(train_rows.iter().cloned());
        combined.extend(val_rows.iter().cloned());
        combined.extend(test_rows.iter().cloned());
        write_jsonl_atomic(&legacy_path, &combined)?;
        notes.push(format!(
            "Wrote legacy-compatible {} ({} total ChatML rows).",
            legacy_path.display(),
            combined.len()
        ));
    }

    let output_dir = resolve_output_dir(paths, cfg);
    let (config_path, script_path, artifact_notes) =
        configs::generate_training_artifacts(cfg, &export_dir, &train_path, &val_path, &output_dir)?;
    notes.extend(artifact_notes);

    Ok(FinetuneExportResult {
        paradigm: cfg.paradigm.as_str().to_string(),
        backend: cfg.backend.as_str().to_string(),
        method: cfg.method.as_str().to_string(),
        train_path: train_path.to_string_lossy().to_string(),
        val_path: val_path.to_string_lossy().to_string(),
        test_path: test_path.to_string_lossy().to_string(),
        train_count: train_rows.len(),
        val_count: val_rows.len(),
        test_count: test_rows.len(),
        config_path: config_path.to_string_lossy().to_string(),
        script_path: script_path.to_string_lossy().to_string(),
        notes,
    })
}

fn format_text_splits(
    paradigm: FinetuneParadigm,
    train_pairs: &[TurnPair],
    val_pairs: &[TurnPair],
    test_pairs: &[TurnPair],
    notes: &mut Vec<String>,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    match paradigm {
        FinetuneParadigm::SftChatml => (
            sft::format_sft_chatml(train_pairs),
            sft::format_sft_chatml(val_pairs),
            sft::format_sft_chatml(test_pairs),
        ),
        FinetuneParadigm::SftSharegpt => (
            sft::format_sft_sharegpt(train_pairs),
            sft::format_sft_sharegpt(val_pairs),
            sft::format_sft_sharegpt(test_pairs),
        ),
        FinetuneParadigm::SftAlpaca => (
            sft::format_sft_alpaca(train_pairs),
            sft::format_sft_alpaca(val_pairs),
            sft::format_sft_alpaca(test_pairs),
        ),
        FinetuneParadigm::SftCompletions => (
            sft::format_sft_completions(train_pairs),
            sft::format_sft_completions(val_pairs),
            sft::format_sft_completions(test_pairs),
        ),
        FinetuneParadigm::Cpt => (
            sft::format_cpt(train_pairs, sft::DEFAULT_CPT_PACK_CHARS),
            sft::format_cpt(val_pairs, sft::DEFAULT_CPT_PACK_CHARS),
            sft::format_cpt(test_pairs, sft::DEFAULT_CPT_PACK_CHARS),
        ),
        FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => {
            let tr = preference::format_preference_pairs(train_pairs, paradigm);
            let va = preference::format_preference_pairs(val_pairs, paradigm);
            let te = preference::format_preference_pairs(test_pairs, paradigm);
            let mined = tr.mined_real_pairs + va.mined_real_pairs + te.mined_real_pairs;
            let contrastive = tr.contrastive_pairs + va.contrastive_pairs + te.contrastive_pairs;
            notes.push(format!(
                "Preference alignment ({}): {} mined real pairs, {} contrastive fallback pairs.",
                paradigm.as_str(),
                mined,
                contrastive
            ));
            (tr.rows, va.rows, te.rows)
        }
        FinetuneParadigm::Kto => (
            preference::format_kto(train_pairs),
            preference::format_kto(val_pairs),
            preference::format_kto(test_pairs),
        ),
        FinetuneParadigm::Grpo => (
            preference::format_grpo_rlvr(train_pairs),
            preference::format_grpo_rlvr(val_pairs),
            preference::format_grpo_rlvr(test_pairs),
        ),
        FinetuneParadigm::ToolCalling => (
            specialized::format_tool_calling(train_pairs),
            specialized::format_tool_calling(val_pairs),
            specialized::format_tool_calling(test_pairs),
        ),
        FinetuneParadigm::Router => (
            specialized::format_router(train_pairs),
            specialized::format_router(val_pairs),
            specialized::format_router(test_pairs),
        ),
        FinetuneParadigm::Embeddings => (
            specialized::format_embeddings(train_pairs),
            specialized::format_embeddings(val_pairs),
            specialized::format_embeddings(test_pairs),
        ),
        FinetuneParadigm::VisionOcr | FinetuneParadigm::SpeechAsr => {
            unreachable!("multimodal paradigms are dispatched directly from media indices")
        }
    }
}

/// Exports all 15 paradigms cleanly in one batch. Missing OCR/ASR media or per-paradigm
/// issues produce a 0-count result with an explanatory note rather than aborting the batch.
pub fn export_all_paradigms(
    paths: &StorePaths,
    base_cfg: &FinetuneConfig,
) -> Result<Vec<FinetuneExportResult>> {
    let mut results = Vec::with_capacity(FinetuneParadigm::all().len());

    for &paradigm in FinetuneParadigm::all() {
        let mut cfg = base_cfg.clone();
        cfg.paradigm = paradigm;
        if let Some(ref base_out) = base_cfg.output_dir {
            let trimmed = base_out.trim();
            if !trimmed.is_empty() {
                cfg.output_dir = Some(
                    PathBuf::from(trimmed)
                        .join(paradigm.as_str())
                        .to_string_lossy()
                        .to_string(),
                );
            }
        }

        match export_dataset(paths, &cfg) {
            Ok(res) => results.push(res),
            Err(err) => {
                let export_dir = paths.exports.join(paradigm.as_str());
                results.push(FinetuneExportResult {
                    paradigm: paradigm.as_str().to_string(),
                    backend: cfg.backend.as_str().to_string(),
                    method: cfg.method.as_str().to_string(),
                    train_path: export_dir.join("train.jsonl").to_string_lossy().to_string(),
                    val_path: export_dir.join("val.jsonl").to_string_lossy().to_string(),
                    test_path: export_dir.join("test.jsonl").to_string_lossy().to_string(),
                    train_count: 0,
                    val_count: 0,
                    test_count: 0,
                    config_path: String::new(),
                    script_path: String::new(),
                    notes: vec![format!(
                        "Skipped {} without aborting batch: {}",
                        paradigm.as_str(),
                        err
                    )],
                });
            }
        }
    }

    Ok(results)
}

fn count_non_empty_lines(path: &Path) -> usize {
    let Ok(file) = fs::File::open(path) else {
        return 0;
    };
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|line| !line.trim().is_empty())
        .count()
}

/// Scans `paths.exports/*` for exported paradigm folders, counts non-empty lines in
/// `train.jsonl`, `val.jsonl`, and `test.jsonl`, lists detected config & script files
/// (`*.yaml`, `*.yml`, `*.json`, `*.sh`), and returns summary objects sorted by paradigm.
pub fn summarize_exported_datasets(paths: &StorePaths) -> Vec<Value> {
    let Ok(entries) = fs::read_dir(&paths.exports) else {
        return Vec::new();
    };

    let mut paradigm_dirs: Vec<(String, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_dir() {
                return None;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.is_empty() || name.starts_with('.') {
                return None;
            }
            Some((name, path))
        })
        .collect();

    paradigm_dirs.sort_by(|a, b| a.0.cmp(&b.0));

    paradigm_dirs
        .into_iter()
        .map(|(paradigm, dir_path)| {
            let train_count = count_non_empty_lines(&dir_path.join("train.jsonl"));
            let val_count = count_non_empty_lines(&dir_path.join("val.jsonl"));
            let test_count = count_non_empty_lines(&dir_path.join("test.jsonl"));
            let has_valid_mlx = dir_path.join("valid.jsonl").is_file();

            let mut config_files = Vec::new();
            let mut script_files = Vec::new();

            if let Ok(files) = fs::read_dir(&dir_path) {
                for file_entry in files.flatten() {
                    let file_path = file_entry.path();
                    if !file_path.is_file() {
                        continue;
                    }
                    let Some(ext) = file_path.extension().and_then(|e| e.to_str()) else {
                        continue;
                    };
                    let file_name = file_entry.file_name().to_string_lossy().into_owned();
                    if ext.eq_ignore_ascii_case("yaml")
                        || ext.eq_ignore_ascii_case("yml")
                        || ext.eq_ignore_ascii_case("json")
                    {
                        config_files.push(file_name);
                    } else if ext.eq_ignore_ascii_case("sh") {
                        script_files.push(file_name);
                    }
                }
            }

            config_files.sort();
            script_files.sort();

            json!({
                "paradigm": paradigm,
                "dir": dir_path.to_string_lossy().into_owned(),
                "train_count": train_count,
                "val_count": val_count,
                "test_count": test_count,
                "total_count": train_count + val_count + test_count,
                "has_valid_mlx": has_valid_mlx,
                "config_files": config_files,
                "script_files": script_files,
            })
        })
        .collect()
}

struct HardwarePlan {
    backend: FinetuneBackend,
    method: FinetuneMethod,
    base_model: &'static str,
    batch_size: u32,
    grad_accum: u32,
    lora_r: u32,
    lora_alpha: u32,
    num_gpus: u32,
}

fn is_datacenter_nvidia_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("h100")
        || lower.contains("h200")
        || lower.contains("a100")
        || lower.contains("b200")
}

fn select_hardware_plan(paradigm: FinetuneParadigm, hw: &HardwareInfo) -> HardwarePlan {
    let nvidia_gpus: Vec<&GpuDeviceInfo> = hw
        .gpus
        .iter()
        .filter(|g| g.vendor.eq_ignore_ascii_case("nvidia"))
        .collect();
    let has_nvidia = hw.has_nvidia_rtx || !nvidia_gpus.is_empty();
    let max_nvidia_vram = nvidia_gpus
        .iter()
        .map(|g| g.vram_gb)
        .fold(0.0_f64, f64::max);
    let is_datacenter_nvidia = has_nvidia
        && (max_nvidia_vram >= 70.0
            || nvidia_gpus.len() >= 2
            || nvidia_gpus
                .iter()
                .any(|g| is_datacenter_nvidia_name(&g.name)));

    if is_datacenter_nvidia {
        let num_gpus = u32::try_from(nvidia_gpus.len().max(1)).unwrap_or(u32::MAX);
        let base_model = match paradigm {
            FinetuneParadigm::Embeddings => "BAAI/bge-m3",
            _ => "Qwen/Qwen2.5-14B-Instruct",
        };
        return HardwarePlan {
            backend: FinetuneBackend::DeepSpeed,
            method: FinetuneMethod::Lora,
            base_model,
            batch_size: 4,
            grad_accum: 4,
            lora_r: 32,
            lora_alpha: 64,
            num_gpus,
        };
    }

    if has_nvidia && max_nvidia_vram >= 16.0 {
        let num_gpus = u32::try_from(nvidia_gpus.len().max(1)).unwrap_or(u32::MAX);
        return match paradigm {
            FinetuneParadigm::Embeddings => HardwarePlan {
                backend: FinetuneBackend::Trl,
                method: FinetuneMethod::Lora,
                base_model: "BAAI/bge-m3",
                batch_size: 4,
                grad_accum: 4,
                lora_r: 16,
                lora_alpha: 32,
                num_gpus,
            },
            FinetuneParadigm::Dpo => HardwarePlan {
                backend: FinetuneBackend::Unsloth,
                method: FinetuneMethod::Qlora,
                base_model: "Qwen/Qwen2.5-7B-Instruct",
                batch_size: 2,
                grad_accum: 4,
                lora_r: 16,
                lora_alpha: 32,
                num_gpus,
            },
            _ => HardwarePlan {
                backend: FinetuneBackend::Unsloth,
                method: if max_nvidia_vram >= 24.0 {
                    FinetuneMethod::Dora
                } else {
                    FinetuneMethod::Qlora
                },
                base_model: "Qwen/Qwen2.5-7B-Instruct",
                batch_size: 2,
                grad_accum: 4,
                lora_r: 16,
                lora_alpha: 32,
                num_gpus,
            },
        };
    }

    if has_nvidia {
        let num_gpus = u32::try_from(nvidia_gpus.len().max(1)).unwrap_or(u32::MAX);
        return match paradigm {
            FinetuneParadigm::Embeddings => HardwarePlan {
                backend: FinetuneBackend::Trl,
                method: FinetuneMethod::Lora,
                base_model: "BAAI/bge-m3",
                batch_size: 2,
                grad_accum: 8,
                lora_r: 8,
                lora_alpha: 16,
                num_gpus,
            },
            _ => HardwarePlan {
                backend: FinetuneBackend::Trl,
                method: FinetuneMethod::Qlora,
                base_model: "scb10x/typhoon2.1-gemma3-4b",
                batch_size: 1,
                grad_accum: 8,
                lora_r: 8,
                lora_alpha: 16,
                num_gpus,
            },
        };
    }

    if hw.is_apple_silicon {
        let apple_mem_gb = hw.system_ram_gb.max(
            hw.gpus
                .iter()
                .filter(|g| g.vendor.eq_ignore_ascii_case("apple"))
                .map(|g| g.vram_gb)
                .fold(0.0_f64, f64::max),
        );
        return match paradigm {
            FinetuneParadigm::Embeddings => HardwarePlan {
                backend: FinetuneBackend::Trl,
                method: FinetuneMethod::Lora,
                base_model: "BAAI/bge-m3",
                batch_size: 2,
                grad_accum: 4,
                lora_r: 16,
                lora_alpha: 32,
                num_gpus: 1,
            },
            FinetuneParadigm::Dpo => HardwarePlan {
                backend: FinetuneBackend::Trl,
                method: FinetuneMethod::Lora,
                base_model: "scb10x/typhoon2.1-gemma3-4b",
                batch_size: 1,
                grad_accum: 8,
                lora_r: 16,
                lora_alpha: 32,
                num_gpus: 1,
            },
            _ => {
                let (method, base_model) = if apple_mem_gb >= 16.0 {
                    (
                        FinetuneMethod::Qlora,
                        "mlx-community/Qwen2.5-7B-Instruct-4bit",
                    )
                } else {
                    (FinetuneMethod::Lora, "scb10x/typhoon2.1-gemma3-4b")
                };
                HardwarePlan {
                    backend: FinetuneBackend::Mlx,
                    method,
                    base_model,
                    batch_size: 2,
                    grad_accum: 4,
                    lora_r: 16,
                    lora_alpha: 32,
                    num_gpus: 1,
                }
            }
        };
    }

    let amd_gpus: Vec<&GpuDeviceInfo> = hw
        .gpus
        .iter()
        .filter(|g| g.vendor.eq_ignore_ascii_case("amd"))
        .collect();
    if hw.has_amd_rocm || !amd_gpus.is_empty() {
        let num_gpus = u32::try_from(amd_gpus.len().max(1)).unwrap_or(u32::MAX);
        let max_amd_vram = amd_gpus.iter().map(|g| g.vram_gb).fold(0.0_f64, f64::max);
        return match paradigm {
            FinetuneParadigm::Embeddings => HardwarePlan {
                backend: FinetuneBackend::Trl,
                method: FinetuneMethod::Lora,
                base_model: "BAAI/bge-m3",
                batch_size: 4,
                grad_accum: 4,
                lora_r: 16,
                lora_alpha: 32,
                num_gpus,
            },
            _ => {
                let (method, base_model) = if max_amd_vram >= 24.0 {
                    (FinetuneMethod::Lora, "Qwen/Qwen2.5-7B-Instruct")
                } else {
                    (FinetuneMethod::Qlora, "scb10x/typhoon2.1-gemma3-4b")
                };
                HardwarePlan {
                    backend: FinetuneBackend::Trl,
                    method,
                    base_model,
                    batch_size: 2,
                    grad_accum: 4,
                    lora_r: 16,
                    lora_alpha: 32,
                    num_gpus,
                }
            }
        };
    }

    let base_model = match paradigm {
        FinetuneParadigm::Embeddings => "BAAI/bge-m3",
        _ => "Qwen/Qwen2.5-1.5B-Instruct",
    };
    HardwarePlan {
        backend: FinetuneBackend::Trl,
        method: FinetuneMethod::Lora,
        base_model,
        batch_size: 1,
        grad_accum: 8,
        lora_r: 8,
        lora_alpha: 16,
        num_gpus: 1,
    }
}

/// Recommends a ready-to-run [`FinetuneConfig`] bridging a Second Brain dataset format
/// (`BrainDatasetFormat`) to the optimal fine-tuning paradigm, backend, PEFT method,
/// base model, and hyperparameters for the detected [`HardwareInfo`].
pub fn recommend_finetune_from_brain_dataset(
    format: BrainDatasetFormat,
    hw: &HardwareInfo,
) -> FinetuneConfig {
    let paradigm = match format {
        BrainDatasetFormat::RagSft
        | BrainDatasetFormat::MemorySft
        | BrainDatasetFormat::GraphSft => FinetuneParadigm::SftChatml,
        BrainDatasetFormat::EmbeddingTriplets => FinetuneParadigm::Embeddings,
        BrainDatasetFormat::RagDpo => FinetuneParadigm::Dpo,
    };

    let (max_seq_len, learning_rate, epochs) = match format {
        BrainDatasetFormat::RagSft | BrainDatasetFormat::GraphSft => (4096, 2e-4, 3),
        BrainDatasetFormat::MemorySft => (2048, 2e-4, 4),
        BrainDatasetFormat::RagDpo => (2048, 5e-5, 2),
        BrainDatasetFormat::EmbeddingTriplets => (1024, 3e-5, 3),
    };

    let plan = select_hardware_plan(paradigm, hw);
    let use_4bit = matches!(plan.method, FinetuneMethod::Qlora);
    let quant_bits = if use_4bit { 4 } else { 16 };

    FinetuneConfig {
        paradigm,
        method: plan.method,
        backend: plan.backend,
        base_model: plan.base_model.to_string(),
        dataset_path: None,
        output_dir: None,
        epochs,
        learning_rate,
        batch_size: plan.batch_size,
        grad_accum: plan.grad_accum,
        max_seq_len,
        lora_r: plan.lora_r,
        lora_alpha: plan.lora_alpha,
        lora_dropout: 0.05,
        quant_bits,
        use_4bit,
        num_gpus: plan.num_gpus,
        dry_run: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{MessageRecord, OcrRecord};
    use std::collections::HashSet;
    use tempfile::tempdir;

    fn write_session(paths: &StorePaths, source: &str, session: &str, records: &[MessageRecord]) {
        let dir = paths.sessions.join(source);
        fs::create_dir_all(&dir).unwrap();
        let mut content = String::new();
        for rec in records {
            content.push_str(&serde_json::to_string(rec).unwrap());
            content.push('\n');
        }
        fs::write(dir.join(format!("{session}.jsonl")), content).unwrap();
    }

    fn msg(source: &str, session: &str, role: &str, text: &str) -> MessageRecord {
        MessageRecord {
            source: source.to_string(),
            session: session.to_string(),
            role: role.to_string(),
            text: text.to_string(),
            ts: Some("2026-12-26T00:00:00Z".to_string()),
            model: Some("test-model".to_string()),
            cwd: None,
            tool_calls: Vec::new(),
        }
    }

    fn read_jsonl_values(path: &Path) -> Vec<Value> {
        let raw = fs::read_to_string(path).unwrap();
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn test_list_paradigms_has_all_15_entries() {
        let items = list_paradigms();
        assert_eq!(items.len(), 15);

        let valid_categories: HashSet<&str> = [
            "SFT",
            "Alignment",
            "RL / Reasoning",
            "Pretraining",
            "Specialized",
            "Multimodal",
        ]
        .into_iter()
        .collect();

        let mut seen_ids = HashSet::new();
        let mut seen_backends = HashSet::new();
        for item in &items {
            let id = item["id"].as_str().expect("id must be string");
            assert!(seen_ids.insert(id.to_string()), "duplicate paradigm id {id}");
            assert!(
                FinetuneParadigm::parse_str(id).is_some(),
                "unrecognized paradigm id {id}"
            );

            let cat = item["category"].as_str().expect("category must be string");
            assert!(
                valid_categories.contains(cat),
                "unexpected category {cat} for {id}"
            );

            for field in ["name_en", "name_th", "desc_en", "desc_th"] {
                let text = item[field]
                    .as_str()
                    .unwrap_or_else(|| panic!("missing {field} for {id}"));
                assert!(!text.trim().is_empty(), "empty {field} for {id}");
            }

            assert!(
                item["schema_example"].is_object(),
                "schema_example must be JSON object for {id}"
            );

            let methods = item["recommended_methods"]
                .as_array()
                .expect("recommended_methods must be array");
            assert!(!methods.is_empty(), "empty recommended_methods for {id}");
            for m in methods {
                let ms = m.as_str().expect("method must be string");
                assert!(
                    FinetuneMethod::parse_str(ms).is_some(),
                    "invalid method {ms} for {id}"
                );
            }

            let backends = item["supported_backends"]
                .as_array()
                .expect("supported_backends must be array");
            assert!(!backends.is_empty(), "empty supported_backends for {id}");
            let mut per_paradigm_backends = HashSet::new();
            for b in backends {
                let bs = b.as_str().expect("backend must be string");
                assert!(
                    FinetuneBackend::parse_str(bs).is_some(),
                    "invalid backend {bs} for {id}"
                );
                assert!(
                    per_paradigm_backends.insert(bs),
                    "duplicate backend {bs} for {id}"
                );
                seen_backends.insert(bs.to_string());
            }
        }

        for paradigm in FinetuneParadigm::all() {
            assert!(
                seen_ids.contains(paradigm.as_str()),
                "missing paradigm {}",
                paradigm.as_str()
            );
        }

        for expected_backend in [
            "mlx",
            "trl",
            "unsloth",
            "llama_factory",
            "axolotl",
            "torchtune",
            "verl",
            "deepspeed",
            "ms_swift",
        ] {
            assert!(
                seen_backends.contains(expected_backend),
                "backend {expected_backend} missing from list_paradigms() metadata"
            );
        }
    }

    #[test]
    fn test_list_paradigms_schema_examples_are_valid_non_empty_json_and_bilingual() {
        let items = list_paradigms();
        assert_eq!(items.len(), 15);

        let contains_thai = |s: &str| s.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c));

        for item in &items {
            let id = item["id"].as_str().expect("id must be string");

            for th_field in ["name_th", "desc_th"] {
                let text = item[th_field]
                    .as_str()
                    .unwrap_or_else(|| panic!("missing {th_field} for {id}"));
                assert!(
                    contains_thai(text),
                    "{th_field} for {id} must contain Thai text"
                );
            }

            let schema = &item["schema_example"];
            let obj = schema
                .as_object()
                .unwrap_or_else(|| panic!("schema_example must be JSON object for {id}"));
            assert!(
                !obj.is_empty(),
                "schema_example must be a non-empty JSON object for {id}"
            );

            let serialized = serde_json::to_string(schema)
                .unwrap_or_else(|e| panic!("failed to serialize schema_example for {id}: {e}"));
            let reparsed: Value = serde_json::from_str(&serialized)
                .unwrap_or_else(|e| panic!("schema_example invalid JSON for {id}: {e}"));
            assert_eq!(&reparsed, schema, "schema_example round-trip mismatch for {id}");
        }

        // Verify nested JSON string payloads inside tool_calling and router examples parse cleanly.
        let tool_calling = items
            .iter()
            .find(|item| item["id"] == "tool_calling")
            .expect("tool_calling paradigm");
        let tool_args = tool_calling["schema_example"]["messages"][1]["tool_calls"][0]["function"]
            ["arguments"]
            .as_str()
            .expect("tool_calling arguments must be JSON string");
        assert!(
            serde_json::from_str::<Value>(tool_args).is_ok_and(|v| v.is_object()),
            "tool_calling arguments must parse as JSON object"
        );

        let router = items
            .iter()
            .find(|item| item["id"] == "router")
            .expect("router paradigm");
        let router_reply = router["schema_example"]["messages"][1]["content"]
            .as_str()
            .expect("router assistant content must be JSON string");
        assert!(
            serde_json::from_str::<Value>(router_reply).is_ok_and(|v| v.is_object()),
            "router assistant content must parse as JSON object"
        );
    }

    #[test]
    fn test_export_dataset_sft_chatml_writes_mlx_valid_and_legacy_train() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        write_session(
            &paths,
            "claude",
            "sess-1",
            &[
                msg("claude", "sess-1", "user", "สรุปขั้นตอนการทำ QLoRA บนเครื่องโลคอล"),
                msg(
                    "claude",
                    "sess-1",
                    "assistant",
                    "1. เตรียมและคัดกรองข้อมูล JSONL\n2. โหลดโมเดลฐานแบบ 4-bit\n3. เทรนอะแดปเตอร์ LoRA และวัดผลกับชุดทดสอบ",
                ),
            ],
        );
        write_session(
            &paths,
            "codex",
            "sess-2",
            &[
                msg("codex", "sess-2", "user", "Explain atomic file writes in Rust."),
                msg(
                    "codex",
                    "sess-2",
                    "assistant",
                    "Write to a unique temporary file in the same directory and call fs::rename to replace the target atomically.",
                ),
            ],
        );

        let cfg = FinetuneConfig {
            paradigm: FinetuneParadigm::SftChatml,
            backend: FinetuneBackend::Mlx,
            method: FinetuneMethod::Qlora,
            ..FinetuneConfig::default()
        };

        let res = export_dataset(&paths, &cfg).unwrap();
        assert_eq!(res.paradigm, "sft_chatml");
        assert_eq!(res.backend, "mlx");
        assert!(res.train_count >= 1);
        assert_eq!(res.train_count + res.val_count + res.test_count, 2);

        let export_dir = paths.exports.join("sft_chatml");
        assert!(export_dir.join("train.jsonl").is_file());
        assert!(export_dir.join("val.jsonl").is_file());
        assert!(export_dir.join("valid.jsonl").is_file());
        assert!(export_dir.join("test.jsonl").is_file());
        assert!(Path::new(&res.config_path).is_file());
        assert!(Path::new(&res.script_path).is_file());

        // Legacy ~/.data-factory/train.jsonl compatibility
        let legacy = paths.root.join("train.jsonl");
        assert!(legacy.is_file());
        let legacy_rows = read_jsonl_values(&legacy);
        assert_eq!(legacy_rows.len(), 2);
        for row in &legacy_rows {
            assert!(row["messages"].is_array());
            assert_eq!(row["messages"].as_array().unwrap().len(), 2);
        }
    }

    #[test]
    fn test_export_dataset_dpo_preference_pairs() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        // Repeated prompt with two distinct answers in the same session to verify real preference mining.
        write_session(
            &paths,
            "claude",
            "dpo-sess-1",
            &[
                msg(
                    "claude",
                    "dpo-sess-1",
                    "user",
                    "How should we prevent dataset leakage between train and test splits?",
                ),
                msg("claude", "dpo-sess-1", "assistant", "Just shuffle lines."),
                msg(
                    "claude",
                    "dpo-sess-1",
                    "user",
                    "How should we prevent dataset leakage between train and test splits?",
                ),
                msg(
                    "claude",
                    "dpo-sess-1",
                    "assistant",
                    "Split deterministically at the session level using a fixed hash seed so every turn from a conversation stays in one split, and enforce strict holdout precedence where test always wins over val and train.",
                ),
            ],
        );

        let cfg = FinetuneConfig {
            paradigm: FinetuneParadigm::Dpo,
            backend: FinetuneBackend::Trl,
            method: FinetuneMethod::Qlora,
            base_model: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            ..FinetuneConfig::default()
        };

        let res = export_dataset(&paths, &cfg).unwrap();
        assert_eq!(res.paradigm, "dpo");
        assert!(res.train_count >= 1);
        assert!(Path::new(&res.config_path).is_file());
        assert!(Path::new(&res.script_path).is_file());

        let train_rows = read_jsonl_values(Path::new(&res.train_path));
        assert!(!train_rows.is_empty());
        for row in &train_rows {
            let prompt = row["prompt"].as_str().unwrap();
            let chosen = row["chosen"].as_str().unwrap();
            let rejected = row["rejected"].as_str().unwrap();
            assert!(!prompt.trim().is_empty());
            assert!(!chosen.trim().is_empty());
            assert!(!rejected.trim().is_empty());
            assert_ne!(chosen.trim(), rejected.trim());
        }
    }

    #[test]
    fn test_export_dataset_grpo_rlvr() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        write_session(
            &paths,
            "claude",
            "grpo-sess-1",
            &[
                msg("claude", "grpo-sess-1", "user", "Calculate 17 * 24"),
                msg("claude", "grpo-sess-1", "assistant", "17 * 24 = 408"),
                msg(
                    "claude",
                    "grpo-sess-1",
                    "user",
                    "Return valid JSON with keys status and count",
                ),
                msg(
                    "claude",
                    "grpo-sess-1",
                    "assistant",
                    "{\"status\": \"ok\", \"count\": 3}",
                ),
            ],
        );

        let cfg = FinetuneConfig {
            paradigm: FinetuneParadigm::Grpo,
            backend: FinetuneBackend::Trl,
            method: FinetuneMethod::Qlora,
            base_model: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B".to_string(),
            ..FinetuneConfig::default()
        };

        let res = export_dataset(&paths, &cfg).unwrap();
        assert_eq!(res.paradigm, "grpo");
        assert!(res.train_count >= 1);
        assert!(Path::new(&res.config_path).is_file());
        assert!(Path::new(&res.script_path).is_file());

        let rows = read_jsonl_values(Path::new(&res.train_path));
        assert!(!rows.is_empty());
        for row in &rows {
            assert!(!row["prompt"].as_str().unwrap().trim().is_empty());
            assert!(!row["ground_truth"].as_str().unwrap().trim().is_empty());
            assert!(!row["verifier"].as_str().unwrap().trim().is_empty());
        }
    }

    #[test]
    fn test_export_dataset_vision_ocr_preserves_holdout() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let ocr_records = vec![
            OcrRecord {
                image: "/tmp/ocr_train.png".to_string(),
                text: "ใบเสร็จรับเงิน 1,200 บาท".to_string(),
                source: "receipts".to_string(),
                split: "train".to_string(),
            },
            OcrRecord {
                image: "/tmp/ocr_val.png".to_string(),
                text: "รายงานสรุปประจำเดือน".to_string(),
                source: "receipts".to_string(),
                split: "val".to_string(),
            },
            OcrRecord {
                image: "/tmp/ocr_test_holdout.png".to_string(),
                text: "ห้ามหลุดเข้าชุดเทรน".to_string(),
                source: "receipts".to_string(),
                split: "test".to_string(),
            },
        ];

        let mut buf = String::new();
        for rec in &ocr_records {
            buf.push_str(&serde_json::to_string(rec).unwrap());
            buf.push('\n');
        }
        fs::write(paths.ocr.join("docs.jsonl"), buf).unwrap();

        let cfg = FinetuneConfig {
            paradigm: FinetuneParadigm::VisionOcr,
            backend: FinetuneBackend::Mlx,
            method: FinetuneMethod::Lora,
            base_model: "scb10x/typhoon-ocr-7b".to_string(),
            ..FinetuneConfig::default()
        };

        let res = export_dataset(&paths, &cfg).unwrap();
        assert_eq!(res.paradigm, "vision_ocr");
        assert_eq!(res.train_count, 1);
        assert_eq!(res.val_count, 1);
        assert_eq!(res.test_count, 1);
        assert!(paths.exports.join("vision_ocr/valid.jsonl").is_file());

        let train_rows = read_jsonl_values(Path::new(&res.train_path));
        let test_rows = read_jsonl_values(Path::new(&res.test_path));
        assert_eq!(train_rows[0]["images"][0].as_str(), Some("/tmp/ocr_train.png"));
        assert_eq!(
            test_rows[0]["images"][0].as_str(),
            Some("/tmp/ocr_test_holdout.png")
        );
    }

    #[test]
    fn test_export_all_paradigms_never_aborts_when_media_missing() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        write_session(
            &paths,
            "claude",
            "batch-1",
            &[
                msg("claude", "batch-1", "user", "Calculate 12 + 30"),
                msg(
                    "claude",
                    "batch-1",
                    "assistant",
                    "12 + 30 = 42. Here is a clear and complete calculation verifying the exact integer sum.",
                ),
            ],
        );

        let results = export_all_paradigms(&paths, &FinetuneConfig::default()).unwrap();
        assert_eq!(results.len(), 15);

        let ocr_res = results.iter().find(|r| r.paradigm == "vision_ocr").unwrap();
        assert_eq!(ocr_res.train_count, 0);
        assert!(ocr_res.notes.iter().any(|n| n.contains("OCR")));

        let asr_res = results.iter().find(|r| r.paradigm == "speech_asr").unwrap();
        assert_eq!(asr_res.train_count, 0);
        assert!(asr_res.notes.iter().any(|n| n.contains("ASR")));

        let sft_res = results.iter().find(|r| r.paradigm == "sft_chatml").unwrap();
        assert!(sft_res.train_count >= 1);
    }

    #[test]
    fn test_summarize_exported_datasets_multiple_paradigms() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        assert!(summarize_exported_datasets(&paths).is_empty());

        write_session(
            &paths,
            "claude",
            "sum-sess-1",
            &[
                msg("claude", "sum-sess-1", "user", "Calculate 15 * 12"),
                msg("claude", "sum-sess-1", "assistant", "15 * 12 = 180"),
                msg("claude", "sum-sess-1", "user", "Calculate 15 * 12"),
                msg(
                    "claude",
                    "sum-sess-1",
                    "assistant",
                    "To compute 15 * 12, split into 15 * 10 + 15 * 2 = 150 + 30 = 180.",
                ),
            ],
        );
        write_session(
            &paths,
            "codex",
            "sum-sess-2",
            &[
                msg(
                    "codex",
                    "sum-sess-2",
                    "user",
                    "Return valid JSON with key ready set to true",
                ),
                msg("codex", "sum-sess-2", "assistant", "{\"ready\": true}"),
            ],
        );

        let sft_res = export_dataset(
            &paths,
            &FinetuneConfig {
                paradigm: FinetuneParadigm::SftChatml,
                backend: FinetuneBackend::Mlx,
                method: FinetuneMethod::Qlora,
                ..FinetuneConfig::default()
            },
        )
        .unwrap();
        let dpo_res = export_dataset(
            &paths,
            &FinetuneConfig {
                paradigm: FinetuneParadigm::Dpo,
                backend: FinetuneBackend::DeepSpeed,
                method: FinetuneMethod::Qlora,
                base_model: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                ..FinetuneConfig::default()
            },
        )
        .unwrap();
        let alpaca_res = export_dataset(
            &paths,
            &FinetuneConfig {
                paradigm: FinetuneParadigm::SftAlpaca,
                backend: FinetuneBackend::Axolotl,
                method: FinetuneMethod::Lora,
                base_model: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                ..FinetuneConfig::default()
            },
        )
        .unwrap();
        let grpo_res = export_dataset(
            &paths,
            &FinetuneConfig {
                paradigm: FinetuneParadigm::Grpo,
                backend: FinetuneBackend::Verl,
                method: FinetuneMethod::Lora,
                base_model: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B".to_string(),
                ..FinetuneConfig::default()
            },
        )
        .unwrap();

        // Stray non-directory file under exports should be ignored.
        fs::write(paths.exports.join("README.txt"), "ignore me").unwrap();

        let summaries = summarize_exported_datasets(&paths);
        let paradigms: Vec<&str> = summaries
            .iter()
            .map(|s| s["paradigm"].as_str().unwrap())
            .collect();
        assert_eq!(paradigms, vec!["dpo", "grpo", "sft_alpaca", "sft_chatml"]);

        let dpo = &summaries[0];
        assert_eq!(dpo["train_count"].as_u64().unwrap() as usize, dpo_res.train_count);
        assert_eq!(dpo["val_count"].as_u64().unwrap() as usize, dpo_res.val_count);
        assert_eq!(dpo["test_count"].as_u64().unwrap() as usize, dpo_res.test_count);
        assert_eq!(
            dpo["total_count"].as_u64().unwrap() as usize,
            dpo_res.train_count + dpo_res.val_count + dpo_res.test_count
        );
        assert_eq!(dpo["has_valid_mlx"], json!(false));
        assert_eq!(
            dpo["config_files"],
            json!(["deepspeed_config.json", "ds_zero3.json"])
        );
        assert_eq!(dpo["script_files"], json!(["run_train.sh"]));

        let grpo = &summaries[1];
        assert_eq!(grpo["train_count"].as_u64().unwrap() as usize, grpo_res.train_count);
        assert_eq!(grpo["val_count"].as_u64().unwrap() as usize, grpo_res.val_count);
        assert_eq!(grpo["test_count"].as_u64().unwrap() as usize, grpo_res.test_count);
        assert_eq!(grpo["config_files"], json!(["verl_grpo.yaml"]));
        assert_eq!(grpo["script_files"], json!(["run_train.sh"]));

        let alpaca = &summaries[2];
        assert_eq!(
            alpaca["train_count"].as_u64().unwrap() as usize,
            alpaca_res.train_count
        );
        assert_eq!(alpaca["config_files"], json!(["axolotl_config.yml"]));
        assert_eq!(alpaca["script_files"], json!(["run_train.sh"]));

        let sft = &summaries[3];
        assert_eq!(sft["train_count"].as_u64().unwrap() as usize, sft_res.train_count);
        assert_eq!(sft["val_count"].as_u64().unwrap() as usize, sft_res.val_count);
        assert_eq!(sft["test_count"].as_u64().unwrap() as usize, sft_res.test_count);
        assert_eq!(sft["has_valid_mlx"], json!(true));
        assert_eq!(sft["config_files"], json!(["mlx_config.yaml"]));
        assert_eq!(sft["script_files"], json!(["run_train.sh"]));
    }

    const ALL_BRAIN_FORMATS: [BrainDatasetFormat; 5] = [
        BrainDatasetFormat::RagSft,
        BrainDatasetFormat::GraphSft,
        BrainDatasetFormat::MemorySft,
        BrainDatasetFormat::EmbeddingTriplets,
        BrainDatasetFormat::RagDpo,
    ];

    fn hw_apple_silicon(ram_gb: f64) -> HardwareInfo {
        HardwareInfo {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            cpu_cores: 12,
            system_ram_gb: ram_gb,
            is_apple_silicon: true,
            has_nvidia_rtx: false,
            has_amd_rocm: false,
            gpus: vec![GpuDeviceInfo {
                vendor: "apple".to_string(),
                name: "Apple M3 Pro".to_string(),
                vram_gb: ram_gb,
                compute_capability: None,
                driver_or_cuda: None,
            }],
            detected_python_envs: Vec::new(),
            available_train_backends: vec!["mlx".to_string(), "trl".to_string()],
            available_serve_engines: vec!["mlx".to_string()],
            recommended_train_backend: "mlx".to_string(),
            recommended_serve_engine: "mlx".to_string(),
        }
    }

    fn hw_nvidia(name: &str, vram_gb: f64, cc: &str) -> HardwareInfo {
        HardwareInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_cores: 16,
            system_ram_gb: 64.0,
            is_apple_silicon: false,
            has_nvidia_rtx: true,
            has_amd_rocm: false,
            gpus: vec![GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: name.to_string(),
                vram_gb,
                compute_capability: Some(cc.to_string()),
                driver_or_cuda: Some("12.4".to_string()),
            }],
            detected_python_envs: Vec::new(),
            available_train_backends: vec!["unsloth".to_string(), "trl".to_string()],
            available_serve_engines: vec!["vllm".to_string()],
            recommended_train_backend: "unsloth".to_string(),
            recommended_serve_engine: "vllm".to_string(),
        }
    }

    fn hw_cpu_only() -> HardwareInfo {
        HardwareInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_cores: 8,
            system_ram_gb: 32.0,
            is_apple_silicon: false,
            has_nvidia_rtx: false,
            has_amd_rocm: false,
            gpus: Vec::new(),
            detected_python_envs: Vec::new(),
            available_train_backends: vec!["trl".to_string()],
            available_serve_engines: vec!["llama_cpp".to_string()],
            recommended_train_backend: "trl".to_string(),
            recommended_serve_engine: "llama_cpp".to_string(),
        }
    }

    fn assert_common_format_invariants(format: BrainDatasetFormat, cfg: &FinetuneConfig) {
        let (exp_paradigm, exp_seq_len, exp_lr, exp_epochs) = match format {
            BrainDatasetFormat::RagSft | BrainDatasetFormat::GraphSft => {
                (FinetuneParadigm::SftChatml, 4096, 2e-4, 3)
            }
            BrainDatasetFormat::MemorySft => (FinetuneParadigm::SftChatml, 2048, 2e-4, 4),
            BrainDatasetFormat::RagDpo => (FinetuneParadigm::Dpo, 2048, 5e-5, 2),
            BrainDatasetFormat::EmbeddingTriplets => (FinetuneParadigm::Embeddings, 1024, 3e-5, 3),
        };

        assert_eq!(cfg.paradigm, exp_paradigm);
        assert_eq!(cfg.max_seq_len, exp_seq_len);
        assert!((cfg.learning_rate - exp_lr).abs() < 1e-12);
        assert_eq!(cfg.epochs, exp_epochs);
        assert!(!cfg.base_model.trim().is_empty());
        assert!(cfg.batch_size >= 1);
        assert!(cfg.grad_accum >= 1);
        assert!(cfg.num_gpus >= 1);
        assert_eq!(cfg.use_4bit, cfg.method == FinetuneMethod::Qlora);
        assert_eq!(cfg.quant_bits, if cfg.use_4bit { 4 } else { 16 });

        // Verify backend is listed in supported_backends for the chosen paradigm.
        let meta = paradigm_metadata(cfg.paradigm);
        let supported = meta["supported_backends"].as_array().unwrap();
        assert!(
            supported
                .iter()
                .any(|b| b.as_str() == Some(cfg.backend.as_str())),
            "backend {} must be supported for paradigm {}",
            cfg.backend.as_str(),
            cfg.paradigm.as_str()
        );
    }

    #[test]
    fn test_recommend_finetune_apple_silicon_all_formats() {
        let hw = hw_apple_silicon(36.0);
        for format in ALL_BRAIN_FORMATS {
            let cfg = recommend_finetune_from_brain_dataset(format, &hw);
            assert_common_format_invariants(format, &cfg);
            match format {
                BrainDatasetFormat::RagSft
                | BrainDatasetFormat::GraphSft
                | BrainDatasetFormat::MemorySft => {
                    assert_eq!(cfg.backend, FinetuneBackend::Mlx);
                    assert_eq!(cfg.method, FinetuneMethod::Qlora);
                    assert_eq!(cfg.base_model, "mlx-community/Qwen2.5-7B-Instruct-4bit");
                }
                BrainDatasetFormat::RagDpo => {
                    assert_eq!(cfg.backend, FinetuneBackend::Trl);
                    assert_eq!(cfg.method, FinetuneMethod::Lora);
                    assert_eq!(cfg.base_model, "scb10x/typhoon2.1-gemma3-4b");
                }
                BrainDatasetFormat::EmbeddingTriplets => {
                    assert_eq!(cfg.backend, FinetuneBackend::Trl);
                    assert_eq!(cfg.method, FinetuneMethod::Lora);
                    assert_eq!(cfg.base_model, "BAAI/bge-m3");
                }
            }
        }

        // Compact 8 GB Apple Silicon falls back to the 4B Thai/EN Gemma3 model with LoRA.
        let hw_8g = hw_apple_silicon(8.0);
        let cfg_8g = recommend_finetune_from_brain_dataset(BrainDatasetFormat::RagSft, &hw_8g);
        assert_common_format_invariants(BrainDatasetFormat::RagSft, &cfg_8g);
        assert_eq!(cfg_8g.backend, FinetuneBackend::Mlx);
        assert_eq!(cfg_8g.method, FinetuneMethod::Lora);
        assert_eq!(cfg_8g.base_model, "scb10x/typhoon2.1-gemma3-4b");
    }

    #[test]
    fn test_recommend_finetune_rtx_4090_24gb_all_formats() {
        let hw = hw_nvidia("NVIDIA GeForce RTX 4090", 24.0, "8.9");
        for format in ALL_BRAIN_FORMATS {
            let cfg = recommend_finetune_from_brain_dataset(format, &hw);
            assert_common_format_invariants(format, &cfg);
            match format {
                BrainDatasetFormat::RagSft
                | BrainDatasetFormat::GraphSft
                | BrainDatasetFormat::MemorySft => {
                    assert_eq!(cfg.backend, FinetuneBackend::Unsloth);
                    assert_eq!(cfg.method, FinetuneMethod::Dora);
                    assert_eq!(cfg.base_model, "Qwen/Qwen2.5-7B-Instruct");
                }
                BrainDatasetFormat::RagDpo => {
                    assert_eq!(cfg.backend, FinetuneBackend::Unsloth);
                    assert_eq!(cfg.method, FinetuneMethod::Qlora);
                    assert_eq!(cfg.base_model, "Qwen/Qwen2.5-7B-Instruct");
                }
                BrainDatasetFormat::EmbeddingTriplets => {
                    assert_eq!(cfg.backend, FinetuneBackend::Trl);
                    assert_eq!(cfg.method, FinetuneMethod::Lora);
                    assert_eq!(cfg.base_model, "BAAI/bge-m3");
                }
            }
        }
    }

    #[test]
    fn test_recommend_finetune_rtx_3060_12gb_all_formats() {
        let hw = hw_nvidia("NVIDIA GeForce RTX 3060", 12.0, "8.6");
        for format in ALL_BRAIN_FORMATS {
            let cfg = recommend_finetune_from_brain_dataset(format, &hw);
            assert_common_format_invariants(format, &cfg);
            assert_eq!(cfg.backend, FinetuneBackend::Trl);
            match format {
                BrainDatasetFormat::EmbeddingTriplets => {
                    assert_eq!(cfg.method, FinetuneMethod::Lora);
                    assert_eq!(cfg.base_model, "BAAI/bge-m3");
                }
                _ => {
                    assert_eq!(cfg.method, FinetuneMethod::Qlora);
                    assert_eq!(cfg.base_model, "scb10x/typhoon2.1-gemma3-4b");
                    assert_eq!(cfg.batch_size, 1);
                    assert_eq!(cfg.grad_accum, 8);
                }
            }
        }
    }

    #[test]
    fn test_recommend_finetune_cpu_and_datacenter_h100_all_formats() {
        let cpu = hw_cpu_only();
        for format in ALL_BRAIN_FORMATS {
            let cfg = recommend_finetune_from_brain_dataset(format, &cpu);
            assert_common_format_invariants(format, &cfg);
            assert_eq!(cfg.backend, FinetuneBackend::Trl);
            assert_eq!(cfg.method, FinetuneMethod::Lora);
            assert!(!cfg.use_4bit);
            assert_eq!(cfg.batch_size, 1);
            match format {
                BrainDatasetFormat::EmbeddingTriplets => assert_eq!(cfg.base_model, "BAAI/bge-m3"),
                _ => assert_eq!(cfg.base_model, "Qwen/Qwen2.5-1.5B-Instruct"),
            }
        }

        let h100 = hw_nvidia("NVIDIA H100 80GB HBM3", 80.0, "9.0");
        for format in ALL_BRAIN_FORMATS {
            let cfg = recommend_finetune_from_brain_dataset(format, &h100);
            assert_common_format_invariants(format, &cfg);
            assert_eq!(cfg.backend, FinetuneBackend::DeepSpeed);
            assert_eq!(cfg.method, FinetuneMethod::Lora);
            assert_eq!(cfg.lora_r, 32);
            assert_eq!(cfg.lora_alpha, 64);
            match format {
                BrainDatasetFormat::EmbeddingTriplets => assert_eq!(cfg.base_model, "BAAI/bge-m3"),
                _ => assert_eq!(cfg.base_model, "Qwen/Qwen2.5-14B-Instruct"),
            }
        }
    }
}
