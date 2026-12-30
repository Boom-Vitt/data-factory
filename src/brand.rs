use crate::types::HfModelSummary;

pub const APP_NAME: &str = "PanyaForge";
pub const APP_SLUG: &str = "panyaforge";
pub const APP_NAME_TH: &str = "ปัญญาฟอร์จ · โรงงานปัญญา";
pub const TAGLINE_EN: &str =
    "Local-First Living AI Second Brain & Model Foundry — Capture, Evolve via GraphRAG & MCP, Fine-Tune & Serve";
pub const TAGLINE_TH: &str =
    "สมองที่สอง AI มีชีวิตและโรงงานปั้นโมเดลในเครื่อง — รวมความรู้ สั่งสอนผ่าน GraphRAG & MCP สู่ไฟน์จูนและเสิร์ฟครบวงจร";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const BEYOND_PAPER_EDITION: &str = "Beyond-Paper Studio v4 (Phases 1-40)";
pub const BEYOND_PAPER_PILLARS: &[&str] = &[
    "bi_temporal_graphrag",
    "colbert_maxsim_reranker",
    "raptor_pyramid",
    "agentic_multihop_planner",
    "code_blast_radius_and_tarjan_cycles",
    "causal_decision_lineage",
    "self_improving_feedback_flywheel",
    "six_arch_benchmark_harness",
    "crdt_sync_bundle",
    "adaptive_context_budget",
    "claim_level_citation_verifier",
    "workflow_miner_and_gap_detector",
];

pub fn beyond_paper_feature_summary() -> serde_json::Value {
    serde_json::json!({
        "edition": BEYOND_PAPER_EDITION,
        "pillar_count": BEYOND_PAPER_PILLARS.len(),
        "pillars": BEYOND_PAPER_PILLARS,
    })
}

pub fn agent_display_name(source: &str) -> String {
    match source.trim().to_ascii_lowercase().as_str() {
        "claude-code" => "Claude Code".to_string(),
        "codex" => "Codex".to_string(),
        "gemini" => "Gemini CLI".to_string(),
        "antigravity" => "Antigravity".to_string(),
        "chatgpt" => "ChatGPT".to_string(),
        "claude-chat" => "Claude chat".to_string(),
        "grok" => "Grok".to_string(),
        "cowork" => "Cowork".to_string(),
        "cursor" => "Cursor".to_string(),
        "opencode" => "OpenCode".to_string(),
        "windsurf" => "Windsurf".to_string(),
        "ollama" => "Ollama".to_string(),
        _ => source.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn curated_entry(
    id: &str,
    pipeline_tag: &str,
    tags: &[&str],
    gated: bool,
    description_th: &str,
    description_en: &str,
    recommended_for: &[&str],
    size_hint: &str,
    engines: &[&str],
) -> HfModelSummary {
    let author = id.split('/').next().unwrap_or_default().to_string();
    HfModelSummary {
        id: id.to_string(),
        author,
        downloads: 0,
        likes: 0,
        pipeline_tag: Some(pipeline_tag.to_string()),
        tags: tags.iter().map(|s| (*s).to_string()).collect(),
        gated,
        private: false,
        last_modified: None,
        description_th: description_th.to_string(),
        description_en: description_en.to_string(),
        recommended_for: recommended_for.iter().map(|s| (*s).to_string()).collect(),
        size_hint: size_hint.to_string(),
        engines: engines.iter().map(|s| (*s).to_string()).collect(),
    }
}

pub fn curated_categories() -> &'static [&'static str] {
    &["all", "thai", "rtx", "mlx", "gguf", "multimodal"]
}

pub fn curated_hf_models() -> Vec<HfModelSummary> {
    vec![
        curated_entry(
            "scb10x/typhoon2.1-gemma3-4b",
            "text-generation",
            &["thai", "gemma3", "typhoon", "sft", "compact"],
            false,
            "โมเดลภาษาไทย 4B บนฐาน Gemma 3 ตอบไว ประหยัด VRAM (4-bit ~3 GB รันลื่นบน RTX 8GB หรือโน้ตบุ๊ก / BF16 ~8 GB) เหมาะสำหรับฝึก SFT/DPO และงานทั่วไป",
            "Thai-native 4B model built on Gemma 3; fast and lightweight (~3 GB 4-bit on 8GB RTX or laptops / ~8 GB BF16) for Thai SFT/DPO and local serving.",
            &["sft_chatml", "dpo", "router"],
            "~8 GB (BF16) / ~3 GB (4-bit)",
            &["vllm", "sglang", "tensorrt_llm", "llama_cpp", "ollama"],
        ),
        curated_entry(
            "scb10x/typhoon2.1-gemma3-12b",
            "text-generation",
            &["thai", "gemma3", "typhoon", "sft", "instruction"],
            false,
            "โมเดลภาษาไทย 12B ความแม่นยำสูงสำหรับสรุป วิเคราะห์ แปล และฝึกเฉพาะทางระดับองค์กร (4-bit ~8 GB บน RTX 12–16GB / BF16 ~24 GB)",
            "High-accuracy Thai-native 12B model for summarization, translation, analysis, and enterprise fine-tuning (~8 GB 4-bit on 12–16GB RTX / ~24 GB BF16).",
            &["sft_chatml", "dpo", "orpo", "tool_calling"],
            "~24 GB (BF16) / ~8 GB (4-bit)",
            &["vllm", "sglang", "tensorrt_llm", "llama_cpp"],
        ),
        curated_entry(
            "scb10x/typhoon-ocr-7b",
            "image-text-to-text",
            &["thai", "english", "ocr", "vlm", "multimodal", "document"],
            false,
            "โมเดล VLM สำหรับ OCR เอกสารไทย–อังกฤษ อ่านตาราง ใบเสร็จ และ PDF สแกนได้แม่นยำ (4-bit ~5 GB / BF16 ~15 GB) รองรับทั้ง RTX และ Apple Silicon",
            "Thai+English Vision-Language OCR model for scanned PDFs, forms, tables, and receipts (~5 GB 4-bit / ~15 GB BF16) across RTX and Apple Silicon.",
            &["vision_ocr"],
            "~15 GB (BF16) / ~5 GB (4-bit)",
            &["vllm", "sglang", "mlx"],
        ),
        curated_entry(
            "scb10x/typhoon-asr-realtime",
            "automatic-speech-recognition",
            &["thai", "asr", "speech", "realtime", "audio"],
            false,
            "โมเดลถอดเสียงภาษาไทยแบบเรียลไทม์ ความหน่วงต่ำ กินแรมเพียง ~1.5 GB (FP16/ONNX) เหมาะกับงานประชุม คอลเซ็นเตอร์ และสั่งงานด้วยเสียงในเครื่อง",
            "Low-latency real-time Thai speech recognition (ASR) model (~1.5 GB FP16/ONNX) for local transcription, voice assistants, and call audio.",
            &["speech_asr"],
            "~1.5 GB (FP16 / ONNX)",
            &["onnx_genai", "mlx"],
        ),
        curated_entry(
            "Qwen/Qwen2.5-7B-Instruct",
            "text-generation",
            &["multilingual", "thai", "sft", "tool-calling", "dpo"],
            false,
            "โมเดลอเนกประสงค์ 7B เก่งทั้งไทยและอังกฤษ รองรับ Tool Calling และฝึกต่อครบทั้ง SFT/DPO (4-bit ~5 GB บน RTX 8–12GB / BF16 ~15 GB บน RTX 24GB)",
            "Versatile 7B multilingual+Thai instruct model with strong tool calling, structured output, and SFT/DPO support (~5 GB 4-bit on 8–12GB RTX / ~15 GB BF16).",
            &["sft_chatml", "dpo", "orpo", "tool_calling"],
            "~15 GB (BF16) / ~5 GB (4-bit)",
            &[
                "vllm",
                "sglang",
                "tensorrt_llm",
                "exllama_v2",
                "llama_cpp",
                "ollama",
            ],
        ),
        curated_entry(
            "mlx-community/Qwen2.5-7B-Instruct-4bit",
            "text-generation",
            &["mlx", "apple-silicon", "4bit", "qwen2.5", "thai"],
            false,
            "รุ่นควอนไทซ์ 4-bit สำหรับ Apple Silicon (M1–M4) ใช้ Unified Memory ~4.5 GB (แนะนำ Mac 16GB+) พร้อมรันและฝึก LoRA ผ่าน MLX ได้ทันที",
            "Pre-quantized 4-bit Qwen2.5 7B for Apple Silicon (M1–M4), using ~4.5 GB Unified Memory (16GB+ Mac recommended) for fast MLX LoRA and local serving.",
            &["sft_chatml", "tool_calling"],
            "~4.5 GB (MLX 4-bit)",
            &["mlx"],
        ),
        curated_entry(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "text-generation",
            &["code", "tool-calling", "agent", "qwen2.5", "sft"],
            false,
            "โมเดลเขียนโค้ดและเรียกเครื่องมือ 7B สำหรับผู้ช่วยโปรแกรมเมอร์ รีวิวโค้ด และงานอัตโนมัติในเครื่อง (4-bit ~5 GB บน RTX 8–12GB / BF16 ~15 GB)",
            "Specialized 7B coding and tool-calling model for local developer assistants, code review, and agentic workflows (~5 GB 4-bit on 8–12GB RTX / ~15 GB BF16).",
            &["sft_chatml", "tool_calling", "dpo"],
            "~15 GB (BF16) / ~5 GB (4-bit)",
            &["vllm", "sglang", "tensorrt_llm", "llama_cpp", "ollama"],
        ),
        curated_entry(
            "google/gemma-3-4b-it",
            "image-text-to-text",
            &["gemma3", "multimodal", "router", "summarization", "compact"],
            false,
            "โมเดลมัลติโมดอล 4B รองรับข้อความและภาพ (4-bit ~3 GB / BF16 ~8 GB) เหมาะทำตัวจัดเส้นทางคำถาม (Router) สรุปเนื้อหา และรันได้ทั้ง GPU และ CPU",
            "Compact 4B multimodal (text+image) instruct model (~3 GB 4-bit / ~8 GB BF16) ideal for prompt routing, fast summarization, and GPU/OpenVINO serving.",
            &["router", "sft_chatml", "vision_ocr"],
            "~8 GB (BF16) / ~3 GB (4-bit)",
            &["vllm", "sglang", "tensorrt_llm", "llama_cpp", "openvino"],
        ),
        curated_entry(
            "mlx-community/gemma-3-4b-it-4bit",
            "image-text-to-text",
            &["mlx", "apple-silicon", "4bit", "gemma3", "multimodal", "compact"],
            false,
            "รุ่นมัลติโมดอล 4-bit ขนาดเบาสำหรับ Apple Silicon ใช้ Unified Memory เพียง ~2.5 GB (รันได้แม้บน Mac 8GB) เหมาะทำ Router สรุปข้อความ และทดลองฝึกบน MLX",
            "Lightweight 4-bit multimodal Gemma 3 4B for Apple Silicon (~2.5 GB Unified Memory; runs on 8GB+ Macs) for routing, summarization, and rapid MLX iteration.",
            &["router", "sft_chatml"],
            "~2.5 GB (MLX 4-bit)",
            &["mlx"],
        ),
        curated_entry(
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            "text-generation",
            &["reasoning", "grpo", "rlvr", "cot", "deepseek"],
            false,
            "โมเดลคิดวิเคราะห์เป็นขั้นตอน 7B (Reasoning/CoT) เหมาะฝึกต่อด้วย GRPO/RLVR และแก้โจทย์คณิต–ตรรกะซับซ้อน (4-bit ~5 GB บน RTX 8–12GB / BF16 ~15 GB)",
            "Distilled 7B chain-of-thought reasoning model for GRPO/RLVR training, math, and logic (~5 GB 4-bit on 8–12GB RTX / ~15 GB BF16 with long-CoT KV headroom).",
            &["grpo", "sft_chatml", "dpo"],
            "~15 GB (BF16) / ~5 GB (4-bit)",
            &["vllm", "sglang", "tensorrt_llm", "llama_cpp"],
        ),
        curated_entry(
            "BAAI/bge-m3",
            "feature-extraction",
            &["embeddings", "multilingual", "thai", "rag", "retrieval"],
            false,
            "โมเดลสร้างเวกเตอร์ (Embeddings) หลายภาษา รองรับไทย–อังกฤษแม่นยำ เหมาะทำ RAG ค้นหาเอกสารและจัดกลุ่มข้อมูล (กิน VRAM เบาเพียง ~1.2 GB FP16 / ~2.3 GB FP32)",
            "Multilingual dense/sparse/multi-vector embedding model with strong Thai+English retrieval for local RAG (~1.2 GB FP16 / ~2.3 GB FP32).",
            &["embeddings"],
            "~1.2 GB (FP16) / ~2.3 GB (FP32)",
            &["vllm", "sglang", "onnx_genai", "openvino"],
        ),
        curated_entry(
            "meta-llama/Llama-3.2-3B-Instruct",
            "text-generation",
            &["llama3", "edge", "compact", "fast", "gated"],
            true,
            "โมเดล 3B ความเร็วสูงสำหรับอุปกรณ์ Edge โน้ตบุ๊ก และการ์ดจอ RTX แรมจำกัด (4-bit ~2.2 GB / BF16 ~6.4 GB; ต้องขอสิทธิ์และใช้ HF Token)",
            "Fast 3B instruct model (~2.2 GB 4-bit / ~6.4 GB BF16) for edge devices, laptops, and high-throughput RTX serving (gated; requires HF license token).",
            &["sft_chatml", "router", "tool_calling"],
            "~6.4 GB (BF16) / ~2.2 GB (4-bit)",
            &[
                "vllm",
                "sglang",
                "tensorrt_llm",
                "exllama_v2",
                "llama_cpp",
                "onnx_genai",
            ],
        ),
        curated_entry(
            "Qwen/Qwen2.5-7B-Instruct-AWQ",
            "text-generation",
            &["awq", "4bit", "rtx", "qwen2.5", "thai", "tool-calling"],
            false,
            "รุ่นควอนไทซ์ 4-bit AWQ (~5.5 GB) พร้อมรันทันทีบน RTX 3060/4070 (12GB) รองรับไทย–อังกฤษและ Tool Calling ความเร็วสูงบน vLLM/SGLang",
            "Pre-quantized 4-bit AWQ Qwen2.5 7B (~5.5 GB weights; fits RTX 3060/4070 12GB with KV headroom) for fast vLLM, SGLang, and TensorRT-LLM serving.",
            &["sft_chatml", "tool_calling", "dpo"],
            "~5.5 GB (AWQ 4-bit · RTX 12GB)",
            &["vllm", "sglang", "tensorrt_llm"],
        ),
        curated_entry(
            "Qwen/Qwen2.5-14B-Instruct-AWQ",
            "text-generation",
            &["awq", "4bit", "rtx", "qwen2.5", "thai", "instruction"],
            false,
            "รุ่นควอนไทซ์ 4-bit AWQ ขนาด 14B (~10 GB) เหมาะกับ RTX 3090/4090/5090 (24GB+; รันได้บน 16GB ที่บริบทสั้น) แม่นยำสูงสำหรับงานวิเคราะห์ โค้ด และองค์กร",
            "Pre-quantized 4-bit AWQ Qwen2.5 14B (~10 GB weights; ideal on 24GB+ RTX 3090/4090/5090, usable on 16GB) for high-accuracy vLLM, SGLang, and TensorRT-LLM serving.",
            &["sft_chatml", "dpo", "orpo", "tool_calling"],
            "~10 GB (AWQ 4-bit · RTX 24GB+)",
            &["vllm", "sglang", "tensorrt_llm"],
        ),
        curated_entry(
            "bartowski/gemma-3-4b-it-GGUF",
            "text-generation",
            &["gguf", "gemma3", "universal", "4bit", "compact", "cpu"],
            false,
            "ไฟล์ GGUF อเนกประสงค์ของ Gemma 3 4B (~2.5 GB Q4_K_M / ~3.3 GB Q6_K) รันได้ทั้ง CPU, Apple Metal และ NVIDIA CUDA ผ่าน llama.cpp และ Ollama อย่างประหยัดแรม",
            "Universal Gemma 3 4B GGUF quantizations (~2.5 GB Q4_K_M / ~3.3 GB Q6_K) for low-memory llama.cpp and Ollama serving across CPU, Apple Metal, and NVIDIA CUDA.",
            &["router", "sft_chatml"],
            "~2.5–3.3 GB (Q4_K_M / Q6_K GGUF)",
            &["llama_cpp", "ollama"],
        ),
    ]
}

pub fn curated_embedding_models() -> Vec<HfModelSummary> {
    vec![
        curated_entry(
            "BAAI/bge-m3",
            "feature-extraction",
            &["embeddings", "multilingual", "thai", "rag", "hybrid-rag", "retrieval"],
            false,
            "โมเดลสร้างเวกเตอร์ (Embeddings) หลายภาษา รองรับไทย–อังกฤษแม่นยำ (Dense + Sparse + Multi-Vector, บริบท 8192 โทเคน) เหมาะสำหรับ Hybrid RAG และค้นหาเอกสารในเครื่อง (~1.2 GB FP16 / ~2.3 GB FP32)",
            "Multilingual dense/sparse/multi-vector embedding model (8192-token context) with strong Thai+English retrieval for local Hybrid RAG (~1.2 GB FP16 / ~2.3 GB FP32).",
            &["embeddings", "hybrid_rag"],
            "~1.2 GB (FP16) / ~2.3 GB (FP32)",
            &["vllm", "sglang", "ollama", "llama_cpp", "onnx_genai", "openvino"],
        ),
        curated_entry(
            "intfloat/multilingual-e5-large",
            "feature-extraction",
            &["embeddings", "multilingual", "thai", "rag", "hybrid-rag", "e5"],
            false,
            "โมเดลสร้างเวกเตอร์หลายภาษา 100+ ภาษา (1024 มิติ) แม่นยำสูงสำหรับค้นหาเอกสารไทย–อังกฤษและจับคู่ความหมายในระบบ Hybrid RAG (ใช้คำนำหน้า query:/passage:; ~1.1 GB FP16 / ~2.2 GB FP32)",
            "High-accuracy 100+ language embedding model (1024-dim) for Thai+English semantic retrieval in local Hybrid RAG (uses query:/passage: prefixes; ~1.1 GB FP16 / ~2.2 GB FP32).",
            &["embeddings", "hybrid_rag"],
            "~1.1 GB (FP16) / ~2.2 GB (FP32)",
            &["vllm", "sglang", "llama_cpp", "onnx_genai", "openvino"],
        ),
        curated_entry(
            "BAAI/bge-reranker-v2-m3",
            "text-ranking",
            &["reranker", "multilingual", "thai", "rag", "hybrid-rag", "cross-encoder"],
            false,
            "โมเดลจัดอันดับผลค้นหา (Cross-Encoder Reranker) หลายภาษา รองรับไทย–อังกฤษและบริบทยาว 8192 โทเคน ใช้คัดกรองผลลัพธ์ขั้นที่สองใน Hybrid RAG ให้แม่นยำขึ้น (~1.1 GB FP16 / ~2.3 GB FP32)",
            "Multilingual cross-encoder reranker (8192-token context) for Thai+English second-stage Hybrid RAG precision boosting (~1.1 GB FP16 / ~2.3 GB FP32).",
            &["reranker", "hybrid_rag"],
            "~1.1 GB (FP16) / ~2.3 GB (FP32)",
            &["vllm", "sglang", "llama_cpp", "onnx_genai", "openvino"],
        ),
        curated_entry(
            "nomic-ai/nomic-embed-text-v1.5",
            "feature-extraction",
            &["embeddings", "matryoshka", "rag", "hybrid-rag", "compact", "long-context"],
            false,
            "โมเดลสร้างเวกเตอร์ขนาดกะทัดรัด (137M พารามิเตอร์, บริบท 8192 โทเคน, รองรับ Matryoshka 64–768 มิติ) รันเร็วและประหยัดแรมบน CPU/โน้ตบุ๊ก เหมาะสำหรับงาน RAG โค้ดและเอกสารภาษาอังกฤษ–ผสมไทย (~275 MB FP16 / ~550 MB FP32)",
            "Compact 137M-parameter embedding model (8192-token context, Matryoshka 64–768 dims) for fast low-memory CPU/laptop RAG over code and English/mixed Thai-EN notes (~275 MB FP16 / ~550 MB FP32).",
            &["embeddings", "hybrid_rag"],
            "~275 MB (FP16) / ~550 MB (FP32)",
            &["ollama", "llama_cpp", "vllm", "onnx_genai", "openvino"],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DeployEngine;
    use std::collections::HashSet;

    fn has_thai_chars(s: &str) -> bool {
        s.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
    }

    #[test]
    fn brand_constants_are_populated() {
        assert_eq!(APP_NAME, "PanyaForge");
        assert_eq!(APP_SLUG, "panyaforge");
        assert!(has_thai_chars(APP_NAME_TH));
        assert!(!TAGLINE_EN.is_empty());
        assert!(has_thai_chars(TAGLINE_TH));
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn agent_display_names_map_known_and_fallback() {
        let cases = [
            ("claude-code", "Claude Code"),
            ("codex", "Codex"),
            ("gemini", "Gemini CLI"),
            ("antigravity", "Antigravity"),
            ("chatgpt", "ChatGPT"),
            ("claude-chat", "Claude chat"),
            ("grok", "Grok"),
            ("cowork", "Cowork"),
            ("cursor", "Cursor"),
            ("opencode", "OpenCode"),
            ("windsurf", "Windsurf"),
            ("ollama", "Ollama"),
            ("custom-agent", "custom-agent"),
        ];
        for (input, expected) in cases {
            assert_eq!(agent_display_name(input), expected);
        }
    }

    #[test]
    fn curated_catalog_is_valid_and_bilingual() {
        let models = curated_hf_models();
        assert!(
            models.len() >= 15,
            "expected at least 15 curated models, got {}",
            models.len()
        );

        let mut seen = HashSet::new();
        for model in &models {
            assert!(seen.insert(model.id.as_str()), "duplicate repo id: {}", model.id);

            let parts: Vec<&str> = model.id.split('/').collect();
            assert_eq!(parts.len(), 2, "invalid HF repo id: {}", model.id);
            assert!(!parts[0].is_empty() && !parts[1].is_empty());
            assert!(!model.id.chars().any(char::is_whitespace));
            assert_eq!(model.author, parts[0]);

            assert!(!model.description_en.trim().is_empty(), "missing EN desc: {}", model.id);
            assert!(
                has_thai_chars(&model.description_th),
                "missing TH desc: {}",
                model.id
            );
            assert!(!model.size_hint.trim().is_empty(), "missing size_hint: {}", model.id);
            assert!(!model.recommended_for.is_empty(), "missing recommended_for: {}", model.id);
            assert!(!model.engines.is_empty(), "missing engines: {}", model.id);

            for eng in &model.engines {
                assert!(
                    DeployEngine::parse_str(eng).is_some(),
                    "unknown engine {} on {}",
                    eng,
                    model.id
                );
            }
        }

        let llama = models
            .iter()
            .find(|m| m.id == "meta-llama/Llama-3.2-3B-Instruct")
            .expect("Llama-3.2-3B-Instruct must be in catalog");
        assert!(llama.gated);
    }

    fn model_matches_category(model: &HfModelSummary, category: &str) -> bool {
        let has_tag = |needle: &str| model.tags.iter().any(|t| t.eq_ignore_ascii_case(needle));
        let has_engine =
            |needle: &str| model.engines.iter().any(|e| e.eq_ignore_ascii_case(needle));

        match category {
            "all" => true,
            "thai" => has_tag("thai"),
            "rtx" => {
                has_tag("rtx")
                    || has_engine("vllm")
                    || has_engine("sglang")
                    || has_engine("tensorrt_llm")
                    || has_engine("exllama_v2")
            }
            "mlx" => has_tag("mlx") || has_engine("mlx"),
            "gguf" => has_tag("gguf") || has_engine("llama_cpp") || has_engine("ollama"),
            "multimodal" => {
                has_tag("multimodal")
                    || matches!(
                        model.pipeline_tag.as_deref(),
                        Some("image-text-to-text" | "automatic-speech-recognition")
                    )
            }
            _ => false,
        }
    }

    #[test]
    fn curated_categories_cover_catalog_models() {
        let categories = curated_categories();
        let expected: &[&str] = &["all", "thai", "rtx", "mlx", "gguf", "multimodal"];
        assert_eq!(categories, expected);

        let models = curated_hf_models();
        for &category in categories {
            let matched = models
                .iter()
                .filter(|m| model_matches_category(m, category))
                .count();
            assert!(
                matched >= 2,
                "category '{category}' matched only {matched} curated model(s); expected at least 2"
            );
        }
    }

    #[test]
    fn curated_embedding_models_are_valid_and_bilingual() {
        let models = curated_embedding_models();
        assert!(
            !models.is_empty(),
            "curated_embedding_models() must not be empty"
        );

        let mut seen = HashSet::new();
        for model in &models {
            assert!(
                seen.insert(model.id.as_str()),
                "duplicate embedding model id: {}",
                model.id
            );

            let parts: Vec<&str> = model.id.split('/').collect();
            assert_eq!(parts.len(), 2, "invalid HF repo id: {}", model.id);
            assert!(!parts[0].is_empty() && !parts[1].is_empty());
            assert!(!model.id.chars().any(char::is_whitespace));
            assert_eq!(model.author, parts[0]);

            assert!(
                model
                    .pipeline_tag
                    .as_deref()
                    .is_some_and(|tag| !tag.trim().is_empty()),
                "missing pipeline_tag: {}",
                model.id
            );
            assert!(
                !model.description_en.trim().is_empty(),
                "missing EN desc: {}",
                model.id
            );
            assert!(
                has_thai_chars(&model.description_th),
                "missing TH desc: {}",
                model.id
            );
            assert!(
                !model.size_hint.trim().is_empty(),
                "missing size_hint: {}",
                model.id
            );
            assert!(
                !model.recommended_for.is_empty(),
                "missing recommended_for: {}",
                model.id
            );
            assert!(!model.engines.is_empty(), "missing engines: {}", model.id);

            for eng in &model.engines {
                assert!(
                    DeployEngine::parse_str(eng).is_some(),
                    "unknown engine {} on {}",
                    eng,
                    model.id
                );
            }
        }

        for expected_id in [
            "BAAI/bge-m3",
            "intfloat/multilingual-e5-large",
            "BAAI/bge-reranker-v2-m3",
            "nomic-ai/nomic-embed-text-v1.5",
        ] {
            assert!(
                seen.contains(expected_id),
                "missing expected embedding/reranker model: {expected_id}"
            );
        }
    }

    #[test]
    fn beyond_paper_feature_summary_matches_metadata() {
        let summary = beyond_paper_feature_summary();
        assert_eq!(summary["edition"].as_str(), Some(BEYOND_PAPER_EDITION));
        assert_eq!(
            summary["pillar_count"],
            serde_json::json!(BEYOND_PAPER_PILLARS.len())
        );
        assert_eq!(BEYOND_PAPER_PILLARS.len(), 12);

        let pillars = summary["pillars"]
            .as_array()
            .expect("pillars must be a JSON array");
        let actual_pillars: Vec<&str> = pillars
            .iter()
            .map(|v| v.as_str().expect("each pillar must be a JSON string"))
            .collect();
        assert_eq!(actual_pillars.as_slice(), BEYOND_PAPER_PILLARS);
    }
}
