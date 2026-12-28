use crate::brain::learn::{DraftKind, LearningDraft};
use crate::brain::tokens::GuestTokenRecord;
use crate::brain::types::BrainOverview;
use crate::collect::{extract_pairs, read_jsonl_records};
use crate::config::{atomic_write, StorePaths};
use crate::corpus::catalog::CorpusCatalogSummary;
use crate::types::{ProfileStats, Recommendation};
use anyhow::Result;
use rayon::prelude::*;
use regex::Regex;
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Returns `true` if `s` contains at least one Thai Unicode character (U+0E00..=U+0E7F).
pub fn has_thai(s: &str) -> bool {
    s.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
}

fn machine_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:another claude session sent a message|<teammate-message|──── from:|you have \d+ orchestration|please carry out this task from my|read (?:and fully execute )?/\S+|background \(from the session|you are )",
        )
        .expect("valid machine prompt regex")
    })
}

fn ocr_req_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:transcribe|ocr|read) (?:all |the )?text (?:in|from) (?:this|the) (?:image|photo|scan|picture)",
        )
        .expect("valid ocr request regex")
    })
}

fn review_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"review|audit|ตรวจ").expect("valid review regex"))
}

fn normalize_ws_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (i, word) in s.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&word.to_lowercase());
    }
    out
}

fn list_jsonl_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|ext| ext.to_str()) == Some("jsonl"))
        .collect()
}

fn list_session_files(sessions_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(sessions_dir) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.is_dir() {
            files.extend(list_jsonl_files(&path));
        }
    }
    files
}

fn count_split_file(path: &Path) -> (usize, usize) {
    let Ok(file) = File::open(path) else {
        return (0, 0);
    };
    let reader = BufReader::new(file);
    let mut pairs = 0usize;
    let mut test = 0usize;
    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if val.get("split").and_then(|v| v.as_str()) == Some("test") {
                test += 1;
            } else {
                pairs += 1;
            }
        }
    }
    (pairs, test)
}

fn classify_prompt(stats: &mut ProfileStats, prompt: &str, is_worker: bool) {
    let lo = normalize_ws_lower(prompt);
    if is_worker {
        stats.brief += 1;
    } else if lo.starts_with("this session is being continued") {
        stats.summary += 1;
    } else if ocr_req_regex().is_match(&lo) {
        stats.ocr += 1;
    } else if machine_regex().is_match(&lo) {
        // Inter-agent machine chatter; intentionally excluded from human counts.
    } else if lo.chars().count() < 60 {
        stats.steer += 1;
    } else {
        stats.asked += 1;
        if has_thai(prompt) {
            stats.thai += 1;
        }
        if review_regex().is_match(&lo) {
            stats.review += 1;
        }
    }
}

fn profile_session_file(path: &Path) -> ProfileStats {
    let records = read_jsonl_records(path);
    let pairs = extract_pairs(&records);
    let is_worker = path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|s| s.starts_with("agent-"));

    let mut stats = ProfileStats {
        total_sessions: 1,
        total_messages: records.len(),
        total_pairs: pairs.len(),
        ..Default::default()
    };

    for pair in &pairs {
        if !pair.tool_calls.is_empty() {
            stats.tool_turns += 1;
        }
        classify_prompt(&mut stats, &pair.prompt, is_worker);
    }

    stats
}

fn merge_stats(mut a: ProfileStats, b: ProfileStats) -> ProfileStats {
    a.asked += b.asked;
    a.thai += b.thai;
    a.steer += b.steer;
    a.brief += b.brief;
    a.review += b.review;
    a.summary += b.summary;
    a.ocr += b.ocr;
    a.ocr_pairs += b.ocr_pairs;
    a.ocr_test += b.ocr_test;
    a.asr_pairs += b.asr_pairs;
    a.asr_test += b.asr_test;
    a.tool_turns += b.tool_turns;
    a.total_sessions += b.total_sessions;
    a.total_messages += b.total_messages;
    a.total_pairs += b.total_pairs;
    a
}

/// Scans OCR, ASR, and session JSONL files in parallel via `rayon`, computes dataset statistics,
/// and atomically persists them to `paths.profile_json`.
pub fn compute_profile(paths: &StorePaths) -> Result<ProfileStats> {
    let ocr_files = list_jsonl_files(&paths.ocr);
    let asr_files = list_jsonl_files(&paths.asr);
    let session_files = list_session_files(&paths.sessions);

    let (ocr_pairs, ocr_test) = ocr_files
        .par_iter()
        .map(|p| count_split_file(p))
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    let (asr_pairs, asr_test) = asr_files
        .par_iter()
        .map(|p| count_split_file(p))
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    let mut stats = session_files
        .par_iter()
        .map(|p| profile_session_file(p))
        .reduce(ProfileStats::default, merge_stats);

    stats.ocr_pairs = ocr_pairs;
    stats.ocr_test = ocr_test;
    stats.asr_pairs = asr_pairs;
    stats.asr_test = asr_test;

    let bytes = serde_json::to_vec_pretty(&stats)?;
    atomic_write(&paths.profile_json, &bytes)?;
    Ok(stats)
}

/// Loads cached `ProfileStats` from `paths.profile_json`, falling back to `compute_profile`.
pub fn load_or_compute_profile(paths: &StorePaths) -> Result<ProfileStats> {
    if let Ok(raw) = fs::read_to_string(&paths.profile_json) {
        if let Ok(stats) = serde_json::from_str::<ProfileStats>(&raw) {
            return Ok(stats);
        }
    }
    compute_profile(paths)
}

fn status_for(have: usize, target: usize, needs_prep: bool) -> String {
    if have == 0 {
        "missing".to_string()
    } else if have >= target {
        if needs_prep {
            "prep".to_string()
        } else {
            "ready".to_string()
        }
    } else {
        "more".to_string()
    }
}

/// Builds 11 bilingual (EN + TH) training and indexing recommendations from `ProfileStats`.
pub fn build_recommendations(c: &ProfileStats) -> Vec<Recommendation> {
    let typed = c.asked + c.steer;
    let report_examples = c.brief + c.review;
    let reasoning_examples = c.tool_turns + c.review;

    vec![
        // 1. Semantic Search & Embeddings
        Recommendation {
            id: "embeddings_search".to_string(),
            title_en: "Semantic Search & Embeddings".to_string(),
            title_th: "ค้นหาตามความหมายด้วย Embeddings".to_string(),
            what_en: "Find any past question or answer by meaning across Thai and English without fine-tuning.".to_string(),
            what_th: "ค้นหาคำถามหรือคำตอบย้อนหลังตามความหมายได้ทั้งภาษาไทยและอังกฤษ โดยไม่ต้องฝึกโมเดลใหม่".to_string(),
            have: c.total_messages,
            target: 0,
            status: if c.total_messages > 0 {
                "ready".to_string()
            } else {
                "missing".to_string()
            },
            model_label: "BAAI BGE-M3 (Multilingual Dense + Sparse)".to_string(),
            hf_repo_id: "BAAI/bge-m3".to_string(),
            hf_quant_hint: "RTX / Apple Silicon / CPU (FP16 / ONNX / Q8_0 · ~2.3 GB)".to_string(),
            paradigm: "embeddings".to_string(),
            next_en: if c.total_messages > 0 {
                "No training required. Export pairs with `panyaforge export --paradigm embeddings` or index the store with BGE-M3 to search by meaning.".to_string()
            } else {
                "Run `panyaforge collect` or `panyaforge import <FILE>` to gather conversation logs first.".to_string()
            },
            next_th: if c.total_messages > 0 {
                "ไม่ต้องฝึกโมเดล สามารถส่งออกข้อมูลด้วย `panyaforge export --paradigm embeddings` หรือสร้างดัชนีด้วย BGE-M3 เพื่อค้นหาตามความหมายได้ทันที".to_string()
            } else {
                "รัน `panyaforge collect` หรือ `panyaforge import <FILE>` เพื่อรวบรวมประวัติการสนทนาก่อน".to_string()
            },
        },
        // 2. Personal Evaluation Benchmark
        Recommendation {
            id: "personal_eval".to_string(),
            title_en: "Personal Evaluation Benchmark".to_string(),
            title_th: "ชุดทดสอบวัดผลส่วนตัว (Personal Eval)".to_string(),
            what_en: "Replay your own real prompts on candidate local models to verify quality before switching.".to_string(),
            what_th: "นำพรอมต์จริงของคุณไปทดสอบกับโมเดลตัวเลือกบนเครื่อง เพื่อวัดคุณภาพก่อนตัดสินใจเปลี่ยนมาใช้งานจริง".to_string(),
            have: c.asked,
            target: 200,
            status: status_for(c.asked, 200, false),
            model_label: "Qwen2.5-7B-Instruct (Baseline / Judge)".to_string(),
            hf_repo_id: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            hf_quant_hint: "RTX 8GB+ (AWQ / GGUF Q4_K_M) / Apple Silicon 16GB+ (MLX 4-bit) · ~4.8 GB".to_string(),
            paradigm: "sft_chatml".to_string(),
            next_en: "Hold out 200 diverse prompts as a frozen test set (never train on them) and benchmark with `panyaforge eval <SAMPLES_JSON>`.".to_string(),
            next_th: "แยกพรอมต์ที่หลากหลายไว้ 200 ข้อเป็นชุดทดสอบถาวร (ห้ามนำไปใช้ฝึก) แล้ววัดผลด้วย `panyaforge eval <SAMPLES_JSON>`".to_string(),
        },
        // 3. Prompt Complexity Router
        Recommendation {
            id: "complexity_router".to_string(),
            title_en: "Prompt Complexity Router".to_string(),
            title_th: "โมเดลคัดแยกความยากง่ายของคำสั่ง (Router)".to_string(),
            what_en: "A lightweight classifier that routes simple requests to fast cheap models and escalates hard ones.".to_string(),
            what_th: "โมเดลขนาดเล็กสำหรับคัดแยกคำสั่ง ส่งงานง่ายไปโมเดลที่เร็วและประหยัด และส่งงานซับซ้อนไปโมเดลใหญ่".to_string(),
            have: typed,
            target: 2000,
            status: status_for(typed, 2000, true),
            model_label: "Gemma 3 4B IT (Fast Classifier / Router)".to_string(),
            hf_repo_id: "google/gemma-3-4b-it".to_string(),
            hf_quant_hint: "RTX 8GB+ (QLoRA 4-bit / FP8) / Apple Silicon 8GB+ (MLX 4-bit) · ~2.8 GB".to_string(),
            paradigm: "router".to_string(),
            next_en: "Label prompts as easy vs hard in one batch pass with a frontier model, then export with `panyaforge export --paradigm router`.".to_string(),
            next_th: "ติดป้ายกำกับคำสั่งว่าง่ายหรือยากแบบแบตช์ด้วยโมเดลใหญ่ แล้วส่งออกชุดข้อมูลด้วย `panyaforge export --paradigm router`".to_string(),
        },
        // 4. Structured Report Writer
        Recommendation {
            id: "report_writer".to_string(),
            title_en: "Structured Report Writer".to_string(),
            title_th: "ผู้ช่วยเขียนรายงานตามรูปแบบเฉพาะของคุณ".to_string(),
            what_en: "Turn task briefs and audit notes into structured findings reports matching your established house style.".to_string(),
            what_th: "แปลงบรีฟงานและบันทึกการตรวจสอบให้เป็นรายงานที่มีโครงสร้างและสไตล์เดียวกับที่คุณใช้ประจำ".to_string(),
            have: report_examples,
            target: 1000,
            status: status_for(report_examples, 1000, false),
            model_label: "Qwen2.5-7B-Instruct (LoRA / QLoRA)".to_string(),
            hf_repo_id: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            hf_quant_hint: "RTX 12GB+ (Unsloth QLoRA 4-bit) / Apple Silicon 16GB+ (MLX 4-bit LoRA) · ~5.0 GB".to_string(),
            paradigm: "sft_chatml".to_string(),
            next_en: "Run `panyaforge preprocess` to clean and deduplicate briefs/reviews, then export ChatML SFT LoRA data with `panyaforge export --paradigm sft_chatml`.".to_string(),
            next_th: "รัน `panyaforge preprocess` เพื่อทำความสะอาดและตัดข้อมูลซ้ำจากบรีฟและงานรีวิว แล้วส่งออกชุดฝึก SFT ChatML LoRA ด้วย `panyaforge export --paradigm sft_chatml`".to_string(),
        },
        // 5. Long-Session Summarizer
        Recommendation {
            id: "session_summarizer".to_string(),
            title_en: "Long-Session Summarizer".to_string(),
            title_th: "โมเดลสรุปบทสนทนายาวสำหรับส่งต่องาน".to_string(),
            what_en: "Compress long multi-turn sessions into concise handoff summaries so agents resume cleanly.".to_string(),
            what_th: "ย่อบทสนทนาที่ยาวหลายรอบให้เป็นสรุปส่งต่องานที่สั้นกระชับ เพื่อให้เอเจนต์ทำงานต่อได้ทันทีโดยไม่หลุดบริบท".to_string(),
            have: c.summary,
            target: 500,
            status: status_for(c.summary, 500, true),
            model_label: "Gemma 3 4B IT 4-bit (Apple Silicon MLX)".to_string(),
            hf_repo_id: "mlx-community/gemma-3-4b-it-4bit".to_string(),
            hf_quant_hint: "Apple Silicon 8GB+ (MLX 4-bit LoRA) / RTX 8GB+ (QLoRA 4-bit) · ~2.6 GB".to_string(),
            paradigm: "sft_chatml".to_string(),
            next_en: "Pair each stored continuation summary with its preceding transcript window, then export SFT data with `panyaforge export --paradigm sft_chatml`.".to_string(),
            next_th: "จับคู่สรุปการส่งต่องานแต่ละรายการกับบทสนทนาก่อนหน้า แล้วส่งออกชุดข้อมูล SFT ด้วย `panyaforge export --paradigm sft_chatml`".to_string(),
        },
        // 6. Thai Personal Assistant
        Recommendation {
            id: "thai_assistant".to_string(),
            title_en: "Thai Personal Assistant".to_string(),
            title_th: "ผู้ช่วยภาษาไทยในสำนวนและสไตล์ของคุณ".to_string(),
            what_en: "Answers Thai prompts naturally using your domain vocabulary, tone, and preferred structure.".to_string(),
            what_th: "ตอบคำถามภาษาไทยอย่างเป็นธรรมชาติ ตรงตามคำศัพท์เฉพาะทาง น้ำเสียง และโครงสร้างที่คุณใช้ประจำ".to_string(),
            have: c.thai,
            target: 3000,
            status: status_for(c.thai, 3000, false),
            model_label: "Typhoon 2.1 Gemma 3 12B (Thai Flagship · RTX / Apple Silicon)".to_string(),
            hf_repo_id: "scb10x/typhoon2.1-gemma3-12b".to_string(),
            hf_quant_hint: "RTX 16GB+ (QLoRA 4-bit / AWQ) / Apple Silicon 24GB+ (MLX 4-bit / GGUF Q4_K_M) · ~7.5 GB".to_string(),
            paradigm: "sft_chatml".to_string(),
            next_en: "Filter Thai conversations with `panyaforge preprocess --lang th` (Thai Unicode normalization is enabled by default), then export QLoRA data with `panyaforge export --paradigm sft_chatml`.".to_string(),
            next_th: "คัดกรองบทสนทนาภาษาไทยด้วย `panyaforge preprocess --lang th` (เปิด Thai Unicode Normalization ไว้โดยอัตโนมัติ) แล้วส่งออกชุดฝึก QLoRA ด้วย `panyaforge export --paradigm sft_chatml`".to_string(),
        },
        // 7. Preference Alignment DPO/ORPO
        Recommendation {
            id: "preference_dpo".to_string(),
            title_en: "Preference Alignment (DPO / ORPO)".to_string(),
            title_th: "ปรับจูนสไตล์คำตอบให้ตรงใจ (DPO / ORPO)".to_string(),
            what_en: "Teach a compact Thai-capable model to prefer your crisp answers over verbose or off-tone replies.".to_string(),
            what_th: "สอนโมเดลภาษาไทยขนาดกะทัดรัดให้เลือกตอบแบบกระชับตรงใจ แทนคำตอบที่เยิ่นเย้อหรือไม่ตรงสไตล์".to_string(),
            have: c.asked,
            target: 1000,
            status: status_for(c.asked, 1000, true),
            model_label: "Typhoon 2.1 Gemma 3 4B (DPO / ORPO)".to_string(),
            hf_repo_id: "scb10x/typhoon2.1-gemma3-4b".to_string(),
            hf_quant_hint: "RTX 12GB+ (TRL QLoRA DPO/ORPO) / Apple Silicon 16GB+ (MLX 4-bit) · ~3.0 GB".to_string(),
            paradigm: "dpo".to_string(),
            next_en: "Generate rejected candidates from a weaker base model, pair with your accepted answers, and export with `panyaforge export --paradigm dpo`.".to_string(),
            next_th: "สร้างคำตอบตัวเลือกที่ไม่ต้องการจากโมเดลพื้นฐานมาจับคู่กับคำตอบที่ดีที่สุด แล้วส่งออกชุดข้อมูลด้วย `panyaforge export --paradigm dpo`".to_string(),
        },
        // 8. Reasoning / RLVR (GRPO)
        Recommendation {
            id: "reasoning_grpo".to_string(),
            title_en: "Reasoning & Verifiable RL (GRPO)".to_string(),
            title_th: "ฝึกการให้เหตุผลแบบตรวจสอบได้ (RLVR / GRPO)".to_string(),
            what_en: "Improve multi-step debugging, code review, and analytical reasoning using verifiable rewards.".to_string(),
            what_th: "ยกระดับการดีบัก ตรวจโค้ด และการวิเคราะห์หลายขั้นตอนด้วยการให้รางวัลจากผลลัพธ์ที่ตรวจสอบได้จริง".to_string(),
            have: reasoning_examples,
            target: 500,
            status: status_for(reasoning_examples, 500, true),
            model_label: "DeepSeek-R1-Distill-Qwen-7B (GRPO / RLVR)".to_string(),
            hf_repo_id: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B".to_string(),
            hf_quant_hint: "RTX 16GB+ (TRL GRPO / veRL QLoRA) / Apple Silicon 24GB+ (MLX 4-bit) · ~5.0 GB".to_string(),
            paradigm: "grpo".to_string(),
            next_en: "Attach deterministic verifiers (unit tests, JSON schema, exact checks) to tasks and export with `panyaforge export --paradigm grpo`.".to_string(),
            next_th: "ผูกตัวตรวจคำตอบอัตโนมัติ (เช่น unit test หรือ JSON schema) เข้ากับโจทย์ แล้วส่งออกชุดฝึกด้วย `panyaforge export --paradigm grpo`".to_string(),
        },
        // 9. Thai Document OCR VLM
        Recommendation {
            id: "thai_ocr_vlm".to_string(),
            title_en: "Thai Document OCR VLM".to_string(),
            title_th: "โมเดลอ่านข้อความเอกสารภาษาไทย (OCR VLM)".to_string(),
            what_en: format!(
                "A specialized vision-language model to replace paid OCR APIs (detected {} OCR requests in chats).",
                c.ocr
            ),
            what_th: format!(
                "โมเดลอ่านภาพและเอกสารภาษาไทยบนเครื่องของคุณเอง เพื่อทดแทน API OCR แบบเสียเงิน (พบคำขอ OCR {} ครั้งในแชท)",
                c.ocr
            ),
            have: c.ocr_pairs,
            target: 2000,
            status: status_for(c.ocr_pairs, 2000, false),
            model_label: "Typhoon OCR 7B (Thai Document VLM)".to_string(),
            hf_repo_id: "scb10x/typhoon-ocr-7b".to_string(),
            hf_quant_hint: "RTX 12GB+ (VLM LoRA 4-bit / vLLM FP8) / Apple Silicon 16GB+ (MLX-VLM) · ~5.2 GB".to_string(),
            paradigm: "vision_ocr".to_string(),
            next_en: if c.ocr_pairs > 0 {
                format!(
                    "{} held-out OCR test pairs are reserved for evaluation (never train on them); export the train split with `panyaforge export --paradigm vision_ocr`.",
                    c.ocr_test
                )
            } else {
                "Index a folder of document images and ground-truth transcripts with `panyaforge ocr <FOLDER>`.".to_string()
            },
            next_th: if c.ocr_pairs > 0 {
                format!(
                    "มีชุดทดสอบ OCR แยกไว้อีก {} คู่สำหรับวัดผล (ห้ามนำไปใช้ฝึก) พร้อมส่งออกชุดฝึกด้วย `panyaforge export --paradigm vision_ocr`",
                    c.ocr_test
                )
            } else {
                "สร้างดัชนีโฟลเดอร์รูปเอกสารพร้อมข้อความเฉลยด้วยคำสั่ง `panyaforge ocr <FOLDER>`".to_string()
            },
        },
        // 10. Thai Speech-to-Text ASR
        Recommendation {
            id: "thai_speech_asr".to_string(),
            title_en: "Thai Speech-to-Text ASR".to_string(),
            title_th: "โมเดลถอดเสียงภาษาไทยเป็นข้อความ (ASR)".to_string(),
            what_en: "Transcribe Thai speech, meetings, and domain jargon locally with low latency.".to_string(),
            what_th: "ถอดเสียงพูด การประชุม และศัพท์เฉพาะภาษาไทยเป็นข้อความบนเครื่องของคุณเองด้วยความหน่วงต่ำ".to_string(),
            have: c.asr_pairs,
            target: 1000,
            status: status_for(c.asr_pairs, 1000, false),
            model_label: "Typhoon ASR Realtime (Thai Speech)".to_string(),
            hf_repo_id: "scb10x/typhoon-asr-realtime".to_string(),
            hf_quant_hint: "RTX / Apple Silicon / CPU (FP16 / Int8 Streaming) · ~450 MB".to_string(),
            paradigm: "speech_asr".to_string(),
            next_en: if c.asr_pairs > 0 {
                format!(
                    "{} held-out ASR test clips are reserved for WER evaluation; export the train split with `panyaforge export --paradigm speech_asr`.",
                    c.asr_test
                )
            } else {
                "Index audio clips paired with transcripts using `panyaforge asr <FOLDER>`.".to_string()
            },
            next_th: if c.asr_pairs > 0 {
                format!(
                    "มีคลิปเสียงชุดทดสอบแยกไว้อีก {} รายการสำหรับวัดค่า WER ให้ฝึกเฉพาะชุด train ด้วย `panyaforge export --paradigm speech_asr`",
                    c.asr_test
                )
            } else {
                "สร้างดัชนีไฟล์เสียงคู่กับข้อความถอดเสียงด้วยคำสั่ง `panyaforge asr <FOLDER>`".to_string()
            },
        },
        // 11. Tool-Calling / Function-Calling Agent
        Recommendation {
            id: "tool_calling".to_string(),
            title_en: "Tool-Calling / Function-Calling Agent".to_string(),
            title_th: "เอเจนต์เรียกใช้เครื่องมือ (Tool-Calling / Function-Calling)".to_string(),
            what_en: "Fine-tune a coding agent on captured Claude Code & Codex tool-use trajectories for accurate multi-step function calls.".to_string(),
            what_th: "ฝึกเอเจนต์เขียนโค้ดจากประวัติการใช้เครื่องมือ (tool-use trajectories) ที่เก็บจาก Claude Code และ Codex เพื่อเรียกฟังก์ชันหลายขั้นตอนได้แม่นยำ".to_string(),
            have: c.tool_turns,
            target: 300,
            status: status_for(c.tool_turns, 300, false),
            model_label: "Qwen2.5-Coder-7B-Instruct (Tool-Calling · RTX / Apple Silicon)".to_string(),
            hf_repo_id: "Qwen/Qwen2.5-Coder-7B-Instruct".to_string(),
            hf_quant_hint: "RTX 12GB+ (Unsloth QLoRA 4-bit / vLLM) / Apple Silicon 16GB+ (MLX 4-bit LoRA) · ~5.0 GB".to_string(),
            paradigm: "tool_calling".to_string(),
            next_en: if c.tool_turns > 0 {
                "Export captured Claude Code & Codex tool-use trajectories with `panyaforge export --paradigm tool_calling`, validate schemas via `panyaforge postprocess --paradigm tool_calling`, and fine-tune with QLoRA or MLX LoRA.".to_string()
            } else {
                "Run `panyaforge collect` on your Claude Code and Codex sessions to capture real tool-use trajectories first.".to_string()
            },
            next_th: if c.tool_turns > 0 {
                "ส่งออกประวัติการใช้เครื่องมือจาก Claude Code และ Codex ด้วย `panyaforge export --paradigm tool_calling` ตรวจสคีมาด้วย `panyaforge postprocess --paradigm tool_calling` แล้วฝึกด้วย QLoRA หรือ MLX LoRA".to_string()
            } else {
                "รัน `panyaforge collect` เพื่อรวบรวมประวัติการใช้เครื่องมือจากเซสชัน Claude Code และ Codex ก่อน".to_string()
            },
        },
    ]
}

const SECOND_BRAIN_RAG_SFT_TARGET: usize = 100;
const SECOND_BRAIN_GRAPH_SFT_TARGET: usize = 60;
const SECOND_BRAIN_EMBEDDING_TRIPLETS_TARGET: usize = 200;
const SECOND_BRAIN_MEMORY_SFT_TARGET: usize = 50;
const SECOND_BRAIN_MCP_HUB_TARGET: usize = 2;

/// Builds structured bilingual (EN + TH) Second Brain & MCP readiness recommendations by
/// combining `ProfileStats` with `crate::brain::brain_overview(paths)` across five tracks:
/// `rag_sft`, `graph_sft`, `embedding_triplets`, `memory_sft`, and `mcp_hub`.
pub fn build_second_brain_readiness(paths: &StorePaths, stats: &ProfileStats) -> serde_json::Value {
    let overview = crate::brain::brain_overview(paths).unwrap_or_default();
    build_second_brain_readiness_from_parts(&overview, stats)
}

fn build_second_brain_readiness_from_parts(
    overview: &BrainOverview,
    stats: &ProfileStats,
) -> serde_json::Value {
    // 1. Context-grounded RAG SFT readiness from chunks/docs
    let rag_have = overview.chunks_count.max(overview.documents_count);
    let rag_status = status_for(
        rag_have,
        SECOND_BRAIN_RAG_SFT_TARGET,
        overview.rag_indexed_chunks == 0,
    );
    let rag_next_en = match rag_status.as_str() {
        "missing" => {
            if stats.total_messages > 0 {
                "Ingest your collected sessions and notes with `panyaforge brain ingest`, build the index via `panyaforge rag index`, then export with `panyaforge bridge export-dataset --format rag_sft`."
            } else {
                "Run `panyaforge collect` or `panyaforge brain ingest --path <DIR>` to ingest knowledge into the Second Brain first."
            }
        }
        "prep" => "Build the Hybrid RAG index with `panyaforge rag index`, then synthesize grounded Q&A pairs via `panyaforge bridge export-dataset --format rag_sft`.",
        "more" => "Ingest additional markdown notes, docs, or code via `panyaforge brain ingest --path <DIR>`, or run an early export with `panyaforge bridge export-dataset --format rag_sft`.",
        _ => "Export context-grounded RAG SFT JSONL with `panyaforge bridge export-dataset --format rag_sft` and fine-tune via `panyaforge finetune --paradigm sft_chatml`.",
    };
    let rag_next_th = match rag_status.as_str() {
        "missing" => {
            if stats.total_messages > 0 {
                "นำเข้าประวัติแชทและโน้ตด้วย `panyaforge brain ingest` สร้างดัชนีด้วย `panyaforge rag index` แล้วส่งออกชุดฝึกด้วย `panyaforge bridge export-dataset --format rag_sft`"
            } else {
                "รัน `panyaforge collect` หรือ `panyaforge brain ingest --path <DIR>` เพื่อนำเข้าความรู้เข้าสู่ Second Brain ก่อน"
            }
        }
        "prep" => "สร้างดัชนี Hybrid RAG ด้วย `panyaforge rag index` จากนั้นส่งออกชุดฝึกอ้างอิงบริบทด้วย `panyaforge bridge export-dataset --format rag_sft`",
        "more" => "นำเข้าโน้ต เอกสาร หรือโค้ดเพิ่มเติมด้วย `panyaforge brain ingest --path <DIR>` หรือเริ่มส่งออกชุดฝึกเบื้องต้นด้วย `panyaforge bridge export-dataset --format rag_sft`",
        _ => "ส่งออกชุดฝึก RAG SFT ด้วย `panyaforge bridge export-dataset --format rag_sft` และเริ่มฝึกโมเดลด้วย `panyaforge finetune --paradigm sft_chatml`",
    };

    // 2. Multi-hop GraphRAG reasoning SFT readiness from entities/edges/communities
    let graph_have = overview.graph_entities + overview.graph_edges;
    let graph_needs_prep = overview.graph_edges == 0 || overview.graph_communities == 0;
    let graph_status = status_for(graph_have, SECOND_BRAIN_GRAPH_SFT_TARGET, graph_needs_prep);
    let graph_next_en = match graph_status.as_str() {
        "missing" => {
            if overview.chunks_count > 0 || overview.documents_count > 0 {
                "Build the Knowledge Graph and detect communities with `panyaforge graph build`, then export reasoning data via `panyaforge bridge export-dataset --format graph_sft`."
            } else {
                "Ingest linked documents, codebases, or Obsidian notes with `panyaforge brain ingest --path <DIR>` and run `panyaforge graph build`."
            }
        }
        "prep" => "Ingest richer cross-linked notes and rebuild with `panyaforge graph build` so edges and communities populate, then run `panyaforge bridge export-dataset --format graph_sft`.",
        "more" => "Add more cross-referenced notes or project files via `panyaforge brain ingest --path <DIR>` and rebuild with `panyaforge graph build` to deepen multi-hop paths.",
        _ => "Export GraphRAG reasoning traces with `panyaforge bridge export-dataset --format graph_sft` and verify retrieval quality via `panyaforge bridge eval --mode graph_hybrid`.",
    };
    let graph_next_th = match graph_status.as_str() {
        "missing" => {
            if overview.chunks_count > 0 || overview.documents_count > 0 {
                "สร้างกราฟความรู้และตรวจจับกลุ่มด้วย `panyaforge graph build` แล้วส่งออกชุดฝึกด้วย `panyaforge bridge export-dataset --format graph_sft`"
            } else {
                "นำเข้าเอกสาร โค้ด หรือโน้ต Obsidian ที่เชื่อมโยงกันด้วย `panyaforge brain ingest --path <DIR>` แล้วรัน `panyaforge graph build`"
            }
        }
        "prep" => "นำเข้าโน้ตที่เชื่อมโยงกันเพิ่มเติมแล้วสร้างกราฟใหม่ด้วย `panyaforge graph build` เพื่อให้มีเส้นเชื่อมและกลุ่มความรู้ จากนั้นรัน `panyaforge bridge export-dataset --format graph_sft`",
        "more" => "เพิ่มเอกสารหรือไฟล์โปรเจกต์ที่อ้างอิงถึงกันด้วย `panyaforge brain ingest --path <DIR>` แล้วสร้างกราฟใหม่ด้วย `panyaforge graph build` เพื่อเพิ่มเส้นทางหลายขั้นตอน",
        _ => "ส่งออกชุดฝึกการให้เหตุผลจากกราฟด้วย `panyaforge bridge export-dataset --format graph_sft` และประเมินผลด้วย `panyaforge bridge eval --mode graph_hybrid`",
    };

    // 3. Contrastive multilingual embedding fine-tuning readiness
    let triplet_have = overview.chunks_count + stats.total_pairs;
    let triplet_needs_prep =
        overview.chunks_count == 0 || (overview.documents_count < 2 && stats.total_sessions < 2);
    let triplet_status = status_for(
        triplet_have,
        SECOND_BRAIN_EMBEDDING_TRIPLETS_TARGET,
        triplet_needs_prep,
    );
    let triplet_next_en = match triplet_status.as_str() {
        "missing" => "Collect chats via `panyaforge collect` or ingest documents via `panyaforge brain ingest --path <DIR>` to build contrastive positive/negative pairs.",
        "prep" => "Run `panyaforge brain ingest` across at least 2 documents or sessions so hard negatives come from distinct sources, then run `panyaforge bridge export-dataset --format embedding_triplets`.",
        "more" => "Ingest more diverse Thai and English documents via `panyaforge brain ingest --path <DIR>`, or export available triplets with `panyaforge bridge export-dataset --format embedding_triplets`.",
        _ => "Export contrastive triplets with `panyaforge bridge export-dataset --format embedding_triplets` (or `panyaforge export --paradigm embeddings`) and fine-tune BGE-M3.",
    };
    let triplet_next_th = match triplet_status.as_str() {
        "missing" => "รวบรวมประวัติแชทด้วย `panyaforge collect` หรือนำเข้าเอกสารด้วย `panyaforge brain ingest --path <DIR>` เพื่อสร้างคู่ข้อมูลบวกและลบ",
        "prep" => "รัน `panyaforge brain ingest` อย่างน้อย 2 เอกสารหรือเซสชันเพื่อแยกตัวอย่างลบข้ามแหล่ง จากนั้นส่งออกด้วย `panyaforge bridge export-dataset --format embedding_triplets`",
        "more" => "นำเข้าเอกสารภาษาไทยและอังกฤษที่หลากหลายขึ้นด้วย `panyaforge brain ingest --path <DIR>` หรือเริ่มส่งออกด้วย `panyaforge bridge export-dataset --format embedding_triplets`",
        _ => "ส่งออกชุดข้อมูล Triplets ด้วย `panyaforge bridge export-dataset --format embedding_triplets` (หรือ `panyaforge export --paradigm embeddings`) เพื่อปรับจูน BGE-M3",
    };

    // 4. Personal Second Brain preference/decision distillation readiness
    let memory_have = overview.memories_count;
    let memory_status = status_for(memory_have, SECOND_BRAIN_MEMORY_SFT_TARGET, false);
    let memory_next_en = match memory_status.as_str() {
        "missing" => {
            if stats.asked > 0 || stats.review > 0 {
                "Capture recurring rules and architecture decisions with `panyaforge brain remember \"<RULE>\" --kind decision --pin` (or via MCP from any AI client), then export with `panyaforge bridge export-dataset --format memory_sft`."
            } else {
                "Save explicit preferences and decisions using `panyaforge brain remember \"<RULE>\" --kind preference --pin` to seed personal memory distillation."
            }
        }
        "more" => "Record additional preferences, bug fixes, and workflows with `panyaforge brain remember`, or export current memories via `panyaforge bridge export-dataset --format memory_sft`.",
        _ => "Export personalized memory instruction data with `panyaforge bridge export-dataset --format memory_sft` and fine-tune via `panyaforge finetune --paradigm sft_chatml`.",
    };
    let memory_next_th = match memory_status.as_str() {
        "missing" => {
            if stats.asked > 0 || stats.review > 0 {
                "บันทึกกฎการทำงานและการตัดสินใจด้วย `panyaforge brain remember \"<RULE>\" --kind decision --pin` (หรือผ่าน MCP จากเอเจนต์ AI) แล้วส่งออกด้วย `panyaforge bridge export-dataset --format memory_sft`"
            } else {
                "บันทึกความชอบและการตัดสินใจส่วนตัวด้วย `panyaforge brain remember \"<RULE>\" --kind preference --pin` เพื่อเริ่มต้นกลั่นความทรงจำ"
            }
        }
        "more" => "บันทึกความชอบ แนวทางแก้บั๊ก และขั้นตอนงานเพิ่มเติมด้วย `panyaforge brain remember` หรือส่งออกข้อมูลที่มีอยู่ด้วย `panyaforge bridge export-dataset --format memory_sft`",
        _ => "ส่งออกชุดฝึกความทรงจำส่วนตัวด้วย `panyaforge bridge export-dataset --format memory_sft` แล้วเริ่มฝึกด้วย `panyaforge finetune --paradigm sft_chatml`",
    };

    // 5. Universal MCP connectivity readiness
    let mcp_have = overview.connected_sources.len();
    let has_store_activity = overview.memories_count > 0
        || overview.documents_count > 0
        || overview.chunks_count > 0
        || stats.total_sessions > 0;
    let mcp_status = if mcp_have == 0 && has_store_activity {
        "prep".to_string()
    } else {
        status_for(
            mcp_have,
            SECOND_BRAIN_MCP_HUB_TARGET,
            overview.rag_indexed_chunks == 0,
        )
    };
    let mcp_next_en = match mcp_status.as_str() {
        "missing" => "Connect your local AI tools with `panyaforge install` or print client snippets via `panyaforge mcp-config`, then save memories or run `panyaforge brain ingest`.",
        "prep" => {
            if mcp_have == 0 {
                "Ingest existing store data with `panyaforge brain ingest` and wire your AI clients via `panyaforge install` or `panyaforge mcp-config`."
            } else {
                "Build the Hybrid RAG index with `panyaforge rag index` so all connected MCP clients get fast hybrid search via `panyaforge mcp` or `panyaforge serve`."
            }
        }
        "more" => "Connect a second AI client (e.g., Codex, Cursor, or Claude) with `panyaforge install` or `panyaforge mcp-config` to share memory and RAG across tools.",
        _ => "Universal MCP hub is active across multiple sources. Run `panyaforge mcp` (stdio) or `panyaforge serve` (Streamable HTTP `/mcp`) and manage snippets via `panyaforge mcp-config`.",
    };
    let mcp_next_th = match mcp_status.as_str() {
        "missing" => "เชื่อมต่อเครื่องมือ AI บนเครื่องด้วย `panyaforge install` หรือดูคอนฟิกด้วย `panyaforge mcp-config` แล้วเริ่มบันทึกความทรงจำหรือรัน `panyaforge brain ingest`",
        "prep" => {
            if mcp_have == 0 {
                "นำเข้าข้อมูลที่มีอยู่ด้วย `panyaforge brain ingest` และเชื่อมต่อไคลเอนต์ AI ด้วย `panyaforge install` หรือ `panyaforge mcp-config`"
            } else {
                "สร้างดัชนี Hybrid RAG ด้วย `panyaforge rag index` เพื่อให้ไคลเอนต์ MCP ทุกตัวค้นหาได้แม่นยำผ่าน `panyaforge mcp` หรือ `panyaforge serve`"
            }
        }
        "more" => "เชื่อมต่อไคลเอนต์ AI ตัวที่สอง (เช่น Codex, Cursor หรือ Claude) ด้วย `panyaforge install` หรือ `panyaforge mcp-config` เพื่อแชร์ความทรงจำและ RAG ข้ามเครื่องมือ",
        _ => "ศูนย์กลาง MCP พร้อมใช้งานข้ามหลายแหล่งแล้ว รัน `panyaforge mcp` (stdio) หรือ `panyaforge serve` (Streamable HTTP `/mcp`) และดูคอนฟิกเพิ่มเติมได้ด้วย `panyaforge mcp-config`",
    };

    let mut ready_count = 0usize;
    let mut prep_count = 0usize;
    let mut more_count = 0usize;
    let mut missing_count = 0usize;
    for status in [
        rag_status.as_str(),
        graph_status.as_str(),
        triplet_status.as_str(),
        memory_status.as_str(),
        mcp_status.as_str(),
    ] {
        match status {
            "ready" => ready_count += 1,
            "prep" => prep_count += 1,
            "more" => more_count += 1,
            _ => missing_count += 1,
        }
    }

    let total = 5usize;
    let overall_status = if ready_count == total {
        "ready"
    } else if missing_count == total {
        "missing"
    } else if ready_count > 0 || prep_count > 0 {
        "prep"
    } else {
        "more"
    };

    json!({
        "summary": {
            "ready_count": ready_count,
            "prep_count": prep_count,
            "more_count": more_count,
            "missing_count": missing_count,
            "total": total,
            "overall_status": overall_status,
            "overview": overview,
            "store_sessions": stats.total_sessions,
            "store_messages": stats.total_messages,
            "store_pairs": stats.total_pairs,
        },
        "recommendations": [
            {
                "id": "rag_sft",
                "title_en": "Context-Grounded RAG SFT",
                "title_th": "ฝึกโมเดลตอบคำถามอ้างอิงบริบท (RAG SFT)",
                "what_en": format!(
                    "Train a local model to answer strictly from retrieved Second Brain chunks with inline citations and honest abstention ({} docs, {} chunks, {} indexed).",
                    overview.documents_count,
                    overview.chunks_count,
                    overview.rag_indexed_chunks,
                ),
                "what_th": format!(
                    "ฝึกโมเดลบนเครื่องให้ตอบคำถามจากชิ้นส่วนความรู้ใน Second Brain พร้อมอ้างอิงแหล่งที่มาและปฏิเสธเมื่อไม่พบข้อมูล ({} เอกสาร, {} ชิ้นส่วน, สร้างดัชนีแล้ว {})",
                    overview.documents_count,
                    overview.chunks_count,
                    overview.rag_indexed_chunks,
                ),
                "have": rag_have,
                "target": SECOND_BRAIN_RAG_SFT_TARGET,
                "status": rag_status,
                "model_label": "Qwen2.5-7B-Instruct (Context-Grounded RAG SFT)",
                "hf_repo_id": "Qwen/Qwen2.5-7B-Instruct",
                "hf_quant_hint": "RTX 12GB+ (Unsloth QLoRA 4-bit) / Apple Silicon 16GB+ (MLX 4-bit LoRA) · ~5.0 GB",
                "paradigm": "sft_chatml",
                "bridge_format": "rag_sft",
                "metrics": {
                    "documents": overview.documents_count,
                    "chunks": overview.chunks_count,
                    "rag_indexed_chunks": overview.rag_indexed_chunks,
                    "rag_vocab_size": overview.rag_vocab_size,
                    "last_indexed_at": &overview.last_indexed_at,
                },
                "next_en": rag_next_en,
                "next_th": rag_next_th,
            },
            {
                "id": "graph_sft",
                "title_en": "Multi-Hop GraphRAG Reasoning SFT",
                "title_th": "ฝึกการให้เหตุผลหลายขั้นตอนบนกราฟความรู้ (GraphRAG SFT)",
                "what_en": format!(
                    "Distill entity relationships, multi-hop graph paths, and community summaries into <think> reasoning SFT examples ({} entities, {} edges, {} communities).",
                    overview.graph_entities,
                    overview.graph_edges,
                    overview.graph_communities,
                ),
                "what_th": format!(
                    "กลั่นความสัมพันธ์ของเอนทิตี เส้นทางหลายขั้นตอน และสรุปกลุ่มความรู้ให้เป็นชุดฝึกการให้เหตุผลแบบ <think> ({} เอนทิตี, {} เส้นเชื่อม, {} กลุ่มความรู้)",
                    overview.graph_entities,
                    overview.graph_edges,
                    overview.graph_communities,
                ),
                "have": graph_have,
                "target": SECOND_BRAIN_GRAPH_SFT_TARGET,
                "status": graph_status,
                "model_label": "DeepSeek-R1-Distill-Qwen-7B (Multi-Hop GraphRAG SFT)",
                "hf_repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
                "hf_quant_hint": "RTX 16GB+ (Unsloth / TRL QLoRA 4-bit) / Apple Silicon 24GB+ (MLX 4-bit LoRA) · ~5.0 GB",
                "paradigm": "sft_chatml",
                "bridge_format": "graph_sft",
                "metrics": {
                    "entities": overview.graph_entities,
                    "edges": overview.graph_edges,
                    "communities": overview.graph_communities,
                    "last_graph_built_at": &overview.last_graph_built_at,
                },
                "next_en": graph_next_en,
                "next_th": graph_next_th,
            },
            {
                "id": "embedding_triplets",
                "title_en": "Multilingual Embedding Triplets",
                "title_th": "ฝึกโมเดล Embedding หลายภาษาด้วยชุดข้อมูล Triplets",
                "what_en": format!(
                    "Fine-tune a bilingual Thai/English embedding model with contrastive (query, positive, hard-negative) triplets from your Second Brain and chat logs ({} chunks, {} conversation pairs, {} Thai prompts).",
                    overview.chunks_count,
                    stats.total_pairs,
                    stats.thai,
                ),
                "what_th": format!(
                    "ปรับจูนโมเดล Embedding ภาษาไทยและอังกฤษแบบ Contrastive ด้วยคู่คำถาม-คำตอบที่ตรงและไม่ตรงจาก Second Brain และประวัติแชท ({} ชิ้นส่วน, {} คู่สนทนา, {} พรอมต์ภาษาไทย)",
                    overview.chunks_count,
                    stats.total_pairs,
                    stats.thai,
                ),
                "have": triplet_have,
                "target": SECOND_BRAIN_EMBEDDING_TRIPLETS_TARGET,
                "status": triplet_status,
                "model_label": "BAAI BGE-M3 (Multilingual Contrastive Embeddings)",
                "hf_repo_id": "BAAI/bge-m3",
                "hf_quant_hint": "RTX 8GB+ (FP16 / LoRA Contrastive) / Apple Silicon 16GB+ (MLX / ONNX / Q8_0) · ~2.3 GB",
                "paradigm": "embeddings",
                "bridge_format": "embedding_triplets",
                "metrics": {
                    "chunks": overview.chunks_count,
                    "documents": overview.documents_count,
                    "rag_indexed_chunks": overview.rag_indexed_chunks,
                    "conversation_pairs": stats.total_pairs,
                    "sessions": stats.total_sessions,
                    "thai_prompts": stats.thai,
                    "embedding_provider": &overview.rag_embedding_provider,
                    "embedding_dim": overview.rag_embedding_dim,
                },
                "next_en": triplet_next_en,
                "next_th": triplet_next_th,
            },
            {
                "id": "memory_sft",
                "title_en": "Personal Memory & Decision Distillation SFT",
                "title_th": "กลั่นความทรงจำและการตัดสินใจส่วนตัวเป็นโมเดล (Memory SFT)",
                "what_en": format!(
                    "Distill explicit Second Brain preferences, architecture decisions, workflows, and pinned rules into a personalized local model ({} memories, {} pinned across {} namespaces).",
                    overview.memories_count,
                    overview.pinned_memories,
                    overview.namespaces.len(),
                ),
                "what_th": format!(
                    "กลั่นความชอบ การตัดสินใจด้านสถาปัตยกรรม ขั้นตอนการทำงาน และกฎที่ปักหมุดไว้ใน Second Brain เป็นโมเดลส่วนตัวบนเครื่อง ({} ความทรงจำ, ปักหมุด {} รายการใน {} เนมสเปซ)",
                    overview.memories_count,
                    overview.pinned_memories,
                    overview.namespaces.len(),
                ),
                "have": memory_have,
                "target": SECOND_BRAIN_MEMORY_SFT_TARGET,
                "status": memory_status,
                "model_label": "Typhoon 2.1 Gemma 3 4B (Personal Memory SFT)",
                "hf_repo_id": "scb10x/typhoon2.1-gemma3-4b",
                "hf_quant_hint": "RTX 12GB+ (Unsloth / TRL QLoRA 4-bit) / Apple Silicon 16GB+ (MLX 4-bit LoRA) · ~3.0 GB",
                "paradigm": "sft_chatml",
                "bridge_format": "memory_sft",
                "metrics": {
                    "memories": overview.memories_count,
                    "pinned_memories": overview.pinned_memories,
                    "namespaces": &overview.namespaces,
                    "asked_prompts": stats.asked,
                    "review_prompts": stats.review,
                },
                "next_en": memory_next_en,
                "next_th": memory_next_th,
            },
            {
                "id": "mcp_hub",
                "title_en": "Universal MCP Knowledge Hub",
                "title_th": "ศูนย์กลางเชื่อมต่อ MCP ครอบจักรวาล (Universal MCP Hub)",
                "what_en": format!(
                    "Share one local Second Brain, Hybrid RAG, and Knowledge Graph across Claude, Codex, Cursor, Windsurf, Gemini CLI, Antigravity, and 12 MCP clients ({} connected sources, {} namespaces).",
                    overview.connected_sources.len(),
                    overview.namespaces.len(),
                ),
                "what_th": format!(
                    "แชร์ Second Brain, Hybrid RAG และกราฟความรู้ชุดเดียวบนเครื่องข้าม Claude, Codex, Cursor, Windsurf, Gemini CLI, Antigravity และไคลเอนต์ MCP 12 ตัว ({} แหล่งที่เชื่อมต่อ, {} เนมสเปซ)",
                    overview.connected_sources.len(),
                    overview.namespaces.len(),
                ),
                "have": mcp_have,
                "target": SECOND_BRAIN_MCP_HUB_TARGET,
                "status": mcp_status,
                "model_label": "Universal MCP Server (Stdio + Streamable HTTP · 12 Clients)",
                "hf_repo_id": null,
                "hf_quant_hint": "Local CPU · Zero GPU Required (RTX / Apple Silicon / CPU · Stdio & Streamable HTTP)",
                "paradigm": "mcp",
                "bridge_format": null,
                "metrics": {
                    "connected_sources": &overview.connected_sources,
                    "connected_sources_count": overview.connected_sources.len(),
                    "namespaces": &overview.namespaces,
                    "namespaces_count": overview.namespaces.len(),
                    "rag_ready": overview.rag_indexed_chunks > 0,
                    "graph_ready": overview.graph_entities > 0,
                    "store_sessions": stats.total_sessions,
                    "supported_clients": 12,
                    "transports": ["stdio", "streamable_http"],
                },
                "next_en": mcp_next_en,
                "next_th": mcp_next_th,
            },
        ],
    })
}

const CORPUS_CATALOG_LARGE_THRESHOLD: u64 = 500_000;
const RAPTOR_MIN_CHUNKS_THRESHOLD: usize = 10;

/// Builds concise bilingual (EN + TH) governance recommendations by inspecting
/// pending self-learning drafts, folder exclusions, scoped guest tokens, any local
/// approved 500k+ corpus catalog, RAPTOR hierarchical summary tree, Code Impact
/// Index, Closed-Loop Retrieval Flywheel readiness, Beyond-Paper 8-architecture
/// benchmark baseline, Portable Brain Sync readiness, Hallucination Guardrail
/// verification readiness, and Knowledge Gap & Workflow Audit readiness.
pub fn build_governance_recommendations(paths: &StorePaths) -> Vec<serde_json::Value> {
    let pending_drafts = crate::brain::learn::list_pending_drafts(paths, None).unwrap_or_default();
    let excluded_folders = crate::brain::exclude::list_excluded_folders(paths).unwrap_or_default();
    let guest_tokens = crate::brain::tokens::list_guest_tokens(paths).unwrap_or_default();
    let catalog_summary = crate::corpus::catalog::resolve_catalog_dir(None)
        .and_then(|dir| crate::corpus::catalog::load_catalog_summary(&dir).ok())
        .filter(|summary| summary.available);
    let docs_count = crate::brain::ingest::load_documents(paths).map_or(0, |v| v.len());
    let chunks = crate::brain::ingest::load_chunks(paths).map_or(0, |v| v.len());
    let (raptor_l1, raptor_l2) = crate::brain::raptor_summary_counts(paths);
    let (code_files, code_symbols, code_edges) = crate::brain::code_impact_counts(paths);
    let (top_hotspot_file, circular_dependencies) = if code_files > 0 {
        crate::graphrag::code_impact::load_code_impact(paths)
            .ok()
            .flatten()
            .map_or((None, 0), |index| {
                let report = crate::graphrag::code_impact::compute_repo_hotspots(&index, 1);
                let top_hotspot = report.hotspots.into_iter().next().map(|h| h.file);
                (top_hotspot, report.circular_dependencies.len())
            })
    } else {
        (None, 0)
    };
    let (feedback_events, flywheel_cycles) = crate::brain::flywheel_counts(paths);
    let benchmark_summary = crate::brain::latest_benchmark_summary(paths);
    let active_memories =
        crate::brain::memory::list_active_memories(paths, None).unwrap_or_default();
    let memories_count = active_memories.len();
    let standing_rules_count = active_memories
        .iter()
        .filter(|item| is_standing_rule_or_decision(item))
        .count();
    let blackboard_count =
        crate::brain::blackboard::list_blackboard(paths, None, true, usize::MAX)
            .map_or(0, |v| v.len());
    let skills_count =
        crate::brain::consolidate::load_mined_skills(paths, None).map_or(0, |v| v.len());
    let (total_gaps, high_severity_count) =
        crate::brain::workflows::detect_knowledge_gaps_scoped(paths, None, 20, None).map_or(
            (0, 0),
            |report| (report.total_gaps, report.high_severity_count),
        );
    let (mined_workflows, error_fix_patterns) =
        crate::brain::workflows::mine_recurring_workflows_scoped(paths, None, 2, 20, None).map_or(
            (0, 0),
            |report| (report.workflows.len(), report.error_fix_patterns.len()),
        );

    let mut cards = build_governance_recommendations_from_parts(
        &pending_drafts,
        &excluded_folders,
        &guest_tokens,
        catalog_summary.as_ref(),
    );
    cards.push(build_raptor_governance_card(chunks, raptor_l1, raptor_l2));
    cards.push(build_code_impact_governance_card(
        docs_count,
        code_files,
        code_symbols,
        code_edges,
        top_hotspot_file,
        circular_dependencies,
    ));
    cards.push(build_flywheel_governance_card(
        feedback_events,
        flywheel_cycles,
    ));
    cards.push(build_benchmark_governance_card(benchmark_summary));
    cards.push(build_portable_sync_governance_card(
        memories_count,
        blackboard_count,
        skills_count,
    ));
    cards.push(build_hallucination_guardrail_governance_card(
        standing_rules_count,
        chunks,
    ));
    cards.push(build_knowledge_gap_audit_governance_card(
        total_gaps,
        high_severity_count,
        mined_workflows,
        error_fix_patterns,
    ));
    cards
}

fn build_governance_recommendations_from_parts(
    pending_drafts: &[LearningDraft],
    excluded_folders: &[String],
    guest_tokens: &[GuestTokenRecord],
    catalog_summary: Option<&CorpusCatalogSummary>,
) -> Vec<serde_json::Value> {
    let mut cards = Vec::new();
    let excluded_count = excluded_folders.len();

    if !pending_drafts.is_empty() {
        let pending_count = pending_drafts.len();
        let rule_count = pending_drafts
            .iter()
            .filter(|draft| draft.kind == DraftKind::Rule)
            .count();
        let lesson_count = pending_count.saturating_sub(rule_count);

        cards.push(json!({
            "id": "pending_learning_drafts",
            "category": "governance",
            "status": "prep",
            "title_en": "Review Pending Self-Learning Drafts",
            "title_th": "ตรวจสอบร่างกฎและบทเรียนที่รอการอนุมัติ",
            "what_en": format!(
                "{pending_count} pending rule/lesson draft(s) extracted from user corrections ({rule_count} rule(s), {lesson_count} lesson(s); {excluded_count} excluded folder(s) active). Drafts stay isolated from Recall/RAG until approved."
            ),
            "what_th": format!(
                "มีร่างกฎและบทเรียนจากการแก้ไขของผู้ใช้รอตรวจสอบ {pending_count} รายการ (กฎ {rule_count} รายการ, บทเรียน {lesson_count} รายการ; ยกเว้นโฟลเดอร์ไว้ {excluded_count} แห่ง) ร่างเหล่านี้จะยังไม่เข้าสู่ Recall/RAG จนกว่าคุณจะอนุมัติ"
            ),
            "next_en": "Run `panyaforge brain review` to inspect verbatim quotes and approve or reject pending drafts into your Memory Vault.",
            "next_th": "รัน `panyaforge brain review` เพื่อตรวจข้อความอ้างอิงจริงและเลือกอนุมัติหรือปฏิเสธร่างเข้าสู่ Memory Vault",
            "metrics": {
                "pending_drafts": pending_count,
                "pending_rules": rule_count,
                "pending_lessons": lesson_count,
                "excluded_folders": excluded_count,
            },
        }));
    }

    let active_guest_tokens = guest_tokens.iter().filter(|tok| !tok.revoked).count();
    if active_guest_tokens == 0 {
        let total_guest_tokens = guest_tokens.len();
        let revoked_guest_tokens = total_guest_tokens;

        cards.push(json!({
            "id": "scoped_guest_tokens",
            "category": "governance",
            "status": "missing",
            "title_en": "Scoped Guest Tokens for Safe Team & VPS Sharing",
            "title_th": "สร้าง Guest Token แบบจำกัดสิทธิ์เพื่อแชร์กับทีมและเอเจนต์ VPS อย่างปลอดภัย",
            "what_en": format!(
                "No active scoped guest tokens are configured ({total_guest_tokens} total recorded, {excluded_count} excluded folder(s) active). Scoped read-only or read-write tokens let teammates and VPS agents access specific namespaces without exposing your master token."
            ),
            "what_th": format!(
                "ยังไม่มี Guest Token แบบจำกัดขอบเขตที่ใช้งานอยู่ (บันทึกไว้ทั้งหมด {total_guest_tokens} รายการ, ยกเว้นโฟลเดอร์ {excluded_count} แห่ง) โทเค็นแบบจำกัดสิทธิ์ช่วยให้ทีมและเอเจนต์บน VPS เข้าถึงเฉพาะเนมสเปซที่อนุญาตได้โดยไม่ต้องเปิดเผย Master Token"
            ),
            "next_en": "Create a namespace-scoped guest token with `panyaforge brain token create --label <NAME> --scope <NS> --read-only` before sharing `panyaforge serve` with team or VPS agents.",
            "next_th": "สร้าง Guest Token แบบจำกัดเนมสเปซด้วย `panyaforge brain token create --label <NAME> --scope <NS> --read-only` ก่อนแชร์ `panyaforge serve` ให้ทีมหรือเอเจนต์ VPS",
            "metrics": {
                "active_guest_tokens": active_guest_tokens,
                "total_guest_tokens": total_guest_tokens,
                "revoked_guest_tokens": revoked_guest_tokens,
                "excluded_folders": excluded_count,
            },
        }));
    }

    if let Some(summary) = catalog_summary.filter(|s| s.available) {
        let bulk_rows = summary
            .mega_stats
            .as_ref()
            .and_then(|v| v.get("bulk_harvested_dataset_rows"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let free_commercial = summary
            .mega_stats
            .as_ref()
            .and_then(|v| v.get("catalog_free_commercial"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let free_sharealike = summary
            .mega_stats
            .as_ref()
            .and_then(|v| v.get("catalog_free_sharealike"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);

        let (what_en, what_th) = if bulk_rows >= CORPUS_CATALOG_LARGE_THRESHOLD {
            (
                format!(
                    "Approved 500k+ upstream corpus catalog detected ({bulk_rows} harvested rows, {free_commercial} commercial-safe and {free_sharealike} share-alike datasets). Always verify license tiers before merging external rows into training runs."
                ),
                format!(
                    "ตรวจพบแคตตาล็อกข้อมูลที่ผ่านการอนุมัติมากกว่า 500k+ แถว ({bulk_rows} แถว, ชุดข้อมูลเชิงพาณิชย์ {free_commercial} ชุด และ Share-Alike {free_sharealike} ชุด) ควรตรวจสิทธิ์ไลเซนส์ก่อนนำข้อมูลภายนอกไปฝึกโมเดลเสมอ"
                ),
            )
        } else {
            let approved_samples = summary.approved_sample_count;
            let categories_count = summary.categories.len();
            (
                format!(
                    "Upstream corpus catalog detected ({approved_samples} approved sample entries across {categories_count} categories). Run a license gate pre-check before ingesting external datasets into fine-tuning splits."
                ),
                format!(
                    "ตรวจพบแคตตาล็อกข้อมูลภายนอก (ตัวอย่างที่อนุมัติแล้ว {approved_samples} รายการใน {categories_count} หมวดหมู่) ควรตรวจไลเซนส์ผ่าน License Gate ก่อนนำชุดข้อมูลภายนอกเข้าสู่รอบการฝึก"
                ),
            )
        };

        cards.push(json!({
            "id": "corpus_catalog_license_gate",
            "category": "governance",
            "status": "ready",
            "title_en": "Approved Corpus Catalog & Zero-Taint License Gate",
            "title_th": "แคตตาล็อกชุดข้อมูลอนุมัติและตัวกรองไลเซนส์ (License Gate)",
            "what_en": what_en,
            "what_th": what_th,
            "next_en": "Explore approved datasets with `panyaforge corpus catalog` and run a license gate pre-check before mixing external corpora into training jobs.",
            "next_th": "สำรวจชุดข้อมูลที่อนุมัติแล้วด้วย `panyaforge corpus catalog` และตรวจผ่าน License Gate ล่วงหน้าก่อนนำคอร์ปัสภายนอกมารวมในงานฝึกโมเดล",
            "metrics": {
                "catalog_dir": &summary.catalog_dir,
                "bulk_harvested_rows": bulk_rows,
                "free_commercial_datasets": free_commercial,
                "free_sharealike_datasets": free_sharealike,
                "approved_sample_count": summary.approved_sample_count,
                "categories_count": summary.categories.len(),
                "license_tiers_count": summary.license_tiers.len(),
            },
        }));
    }

    cards
}

fn build_raptor_governance_card(
    chunks: usize,
    raptor_l1: usize,
    raptor_l2: usize,
) -> serde_json::Value {
    let min_chunks = RAPTOR_MIN_CHUNKS_THRESHOLD;
    let (status, what_en, what_th, next_en, next_th) = if raptor_l1 > 0 || raptor_l2 > 0 {
        (
            "ready",
            format!(
                "RAPTOR hierarchical summary tree is active ({raptor_l1} L1 summary node(s), {raptor_l2} L2 summary node(s) across {chunks} chunk(s)), enabling multi-resolution retrieval for broad thematic queries."
            ),
            format!(
                "โครงสร้างสรุปลำดับชั้น RAPTOR พร้อมใช้งานแล้ว (สรุประดับ L1 จำนวน {raptor_l1} โหนด และระดับ L2 จำนวน {raptor_l2} โหนด จากทั้งหมด {chunks} ชิ้นส่วน) ช่วยค้นหาคำถามภาพรวมแบบหลายระดับความละเอียดได้แม่นยำ"
            ),
            "Refresh summaries after new ingests with `panyaforge rag raptor --action build` or inspect tree health with `panyaforge rag raptor --action status`.",
            "อัปเดตสรุปหลังนำเข้าเอกสารใหม่ด้วย `panyaforge rag raptor --action build` หรือตรวจสถานะโครงสร้างสรุปด้วย `panyaforge rag raptor --action status`",
        )
    } else if chunks >= min_chunks {
        (
            "prep",
            format!(
                "{chunks} Second Brain chunk(s) are ingested with no RAPTOR summary tree yet ({raptor_l1} L1, {raptor_l2} L2). Building L1/L2 summaries unlocks broad multi-resolution queries across topics."
            ),
            format!(
                "นำเข้าชิ้นส่วนความรู้ใน Second Brain แล้ว {chunks} ชิ้นส่วน แต่ยังไม่ได้สร้างโครงสร้างสรุป RAPTOR (L1: {raptor_l1}, L2: {raptor_l2}) การสร้างสรุประดับ L1/L2 จะช่วยให้ตอบคำถามภาพรวมแบบหลายระดับความละเอียดได้ดีขึ้น"
            ),
            "Run `panyaforge rag raptor --action build` to construct L1/L2 hierarchical summaries for broad multi-resolution queries.",
            "รัน `panyaforge rag raptor --action build` เพื่อสร้างสรุปลำดับชั้น L1/L2 สำหรับการค้นหาภาพรวมแบบหลายระดับความละเอียด",
        )
    } else {
        (
            "missing",
            format!(
                "Only {chunks} Second Brain chunk(s) are currently ingested ({raptor_l1} L1, {raptor_l2} L2 summaries). Ingest at least {min_chunks} chunks so RAPTOR can cluster related sections into L1/L2 summaries."
            ),
            format!(
                "ขณะนี้มีชิ้นส่วนความรู้ใน Second Brain เพียง {chunks} ชิ้นส่วน (สรุป L1: {raptor_l1}, L2: {raptor_l2}) ควรนำเข้าอย่างน้อย {min_chunks} ชิ้นส่วนเพื่อให้ RAPTOR จัดกลุ่มและสรุประดับ L1/L2 ได้อย่างมีประสิทธิภาพ"
            ),
            "Ingest notes, docs, or codebases with `panyaforge brain ingest --path <DIR>`, then build the summary tree via `panyaforge rag raptor --action build`.",
            "นำเข้าโน้ต เอกสาร หรือโค้ดด้วย `panyaforge brain ingest --path <DIR>` จากนั้นสร้างโครงสร้างสรุปด้วย `panyaforge rag raptor --action build`",
        )
    };

    json!({
        "id": "raptor_summary_tree",
        "category": "governance",
        "status": status,
        "title_en": "RAPTOR Hierarchical Summary Tree",
        "title_th": "โครงสร้างสรุปลำดับชั้น RAPTOR (Summary Tree)",
        "what_en": what_en,
        "what_th": what_th,
        "next_en": next_en,
        "next_th": next_th,
        "metrics": {
            "raptor_l1": raptor_l1,
            "raptor_l2": raptor_l2,
            "chunks": chunks,
        },
    })
}

fn build_code_impact_governance_card(
    docs_count: usize,
    files: usize,
    symbols: usize,
    edges: usize,
    top_hotspot_file: Option<String>,
    circular_dependencies: usize,
) -> serde_json::Value {
    let (status, what_en, what_th, next_en, next_th) = if files > 0 {
        (
            "ready",
            format!(
                "Code Impact Index is active ({files} indexed file(s), {symbols} symbol(s), {edges} dependency/call edge(s)), enabling blast-radius analysis before refactoring."
            ),
            format!(
                "ดัชนีวิเคราะห์ผลกระทบโค้ด (Code Impact Index) พร้อมใช้งานแล้ว (จัดทำดัชนีแล้ว {files} ไฟล์, {symbols} สัญลักษณ์, {edges} เส้นเชื่อมความสัมพันธ์) ช่วยประเมินผลกระทบก่อนปรับแก้โค้ดได้อย่างแม่นยำ"
            ),
            "Refresh after code changes with `panyaforge graph code-impact --action build --repo-dir .` or trace blast radius via `panyaforge graph code-impact --action impact --target <SYMBOL>`.",
            "อัปเดตดัชนีหลังแก้ไขโค้ดด้วย `panyaforge graph code-impact --action build --repo-dir .` หรือวิเคราะห์ขอบเขตผลกระทบด้วย `panyaforge graph code-impact --action impact --target <SYMBOL>`",
        )
    } else if docs_count > 0 {
        (
            "prep",
            format!(
                "{docs_count} Second Brain document(s) are ingested, but no Code Impact Index is built yet ({files} file(s), {symbols} symbol(s), {edges} edge(s)). Building it maps symbol callers and file blast radius."
            ),
            format!(
                "นำเข้าเอกสารใน Second Brain แล้ว {docs_count} รายการ แต่ยังไม่ได้สร้างดัชนีวิเคราะห์ผลกระทบโค้ด ({files} ไฟล์, {symbols} สัญลักษณ์, {edges} เส้นเชื่อม) การสร้างดัชนีจะช่วยติดตามผู้เรียกใช้และขอบเขตผลกระทบของโค้ด"
            ),
            "Run `panyaforge graph code-impact --action build --repo-dir .` to index repository files, symbols, and call/import edges for blast-radius analysis.",
            "รัน `panyaforge graph code-impact --action build --repo-dir .` เพื่อสร้างดัชนีไฟล์ สัญลักษณ์ และความสัมพันธ์การเรียกใช้สำหรับวิเคราะห์ผลกระทบโค้ด",
        )
    } else {
        (
            "missing",
            format!(
                "No Code Impact Index or Second Brain documents are indexed yet ({files} file(s), {symbols} symbol(s), {edges} edge(s)). Indexing a repository enables symbol-level blast-radius and caller tracing."
            ),
            format!(
                "ยังไม่มีดัชนีวิเคราะห์ผลกระทบโค้ดหรือเอกสารใน Second Brain ({files} ไฟล์, {symbols} สัญลักษณ์, {edges} เส้นเชื่อม) การสร้างดัชนีของรีโปจะช่วยติดตามความเชื่อมโยงและขอบเขตผลกระทบระดับสัญลักษณ์"
            ),
            "Run `panyaforge graph code-impact --action build --repo-dir .` to build the Code Impact Index directly from your repository.",
            "รัน `panyaforge graph code-impact --action build --repo-dir .` เพื่อสร้างดัชนีวิเคราะห์ผลกระทบโค้ดจากรีโปของคุณโดยตรง",
        )
    };

    json!({
        "id": "code_impact_index",
        "category": "governance",
        "status": status,
        "title_en": "Code Impact Index (Blast-Radius Graph)",
        "title_th": "ดัชนีวิเคราะห์ผลกระทบโค้ด (Code Impact Index)",
        "what_en": what_en,
        "what_th": what_th,
        "next_en": next_en,
        "next_th": next_th,
        "metrics": {
            "code_files": files,
            "code_symbols": symbols,
            "code_edges": edges,
            "top_hotspot_file": top_hotspot_file,
            "circular_dependencies": circular_dependencies,
        },
    })
}

fn build_flywheel_governance_card(
    feedback_events: usize,
    flywheel_cycles: usize,
) -> serde_json::Value {
    let (status, what_en, what_th, next_en, next_th) = if flywheel_cycles > 0 {
        (
            "ready",
            format!(
                "Closed-Loop Retrieval Flywheel is active ({flywheel_cycles} completed cycle(s), {feedback_events} logged retrieval feedback event(s)), continuously turning real retrieval misses into hard negatives and regression-gated training data."
            ),
            format!(
                "วงจรป้อนกลับการค้นหาแบบปิด (Retrieval Flywheel) พร้อมใช้งานแล้ว (ทำงานครบแล้ว {flywheel_cycles} รอบ, บันทึกฟีดแบ็กการค้นหา {feedback_events} รายการ) ช่วยเปลี่ยนผลค้นหาที่พลาดให้เป็นชุดข้อมูลฝึกและผ่านเกณฑ์ตรวจสอบอย่างต่อเนื่อง"
            ),
            "Keep logging retrieval corrections with `panyaforge bridge feedback` and run periodic improvement cycles via `panyaforge bridge flywheel`.",
            "บันทึกการแก้ไขผลการค้นหาอย่างต่อเนื่องด้วย `panyaforge bridge feedback` และรันรอบปรับปรุงคุณภาพเป็นระยะด้วย `panyaforge bridge flywheel`",
        )
    } else if feedback_events > 0 {
        (
            "action_needed",
            format!(
                "{feedback_events} retrieval feedback event(s) are logged, but no flywheel cycle has run yet ({flywheel_cycles} cycle(s)). Running a cycle mines hard negatives and DPO/SFT pairs with an A/B regression gate."
            ),
            format!(
                "มีบันทึกฟีดแบ็กการค้นหาแล้ว {feedback_events} รายการ แต่ยังไม่ได้รันรอบ Flywheel ({flywheel_cycles} รอบ) การรันรอบ Flywheel จะช่วยขุด Hard Negatives และคู่ข้อมูล DPO/SFT พร้อมตรวจสอบการถดถอยแบบ A/B"
            ),
            "Run `panyaforge bridge flywheel` to mine hard negatives and execute your first regression-gated cycle (log more signals anytime with `panyaforge bridge feedback`).",
            "รัน `panyaforge bridge flywheel` เพื่อขุด Hard Negatives และเริ่มรอบแรกที่ผ่านเกณฑ์ตรวจสอบการถดถอย (เพิ่มสัญญาณฟีดแบ็กได้ทุกเมื่อด้วย `panyaforge bridge feedback`)",
        )
    } else {
        (
            "recommended",
            format!(
                "No retrieval feedback events or flywheel cycles are recorded yet ({feedback_events} feedback event(s), {flywheel_cycles} cycle(s)). Logging real retrieval corrections bootstraps closed-loop RAG and fine-tuning improvements."
            ),
            format!(
                "ยังไม่มีบันทึกฟีดแบ็กการค้นหาหรือรอบ Flywheel ({feedback_events} ฟีดแบ็ก, {flywheel_cycles} รอบ) การบันทึกการแก้ไขผลการค้นหาจริงจะช่วยเริ่มต้นวงจรปรับปรุง RAG และการฝึกโมเดลแบบปิด"
            ),
            "Start capturing retrieval feedback with `panyaforge bridge feedback`, then run `panyaforge bridge flywheel` to close the learning loop.",
            "เริ่มต้นบันทึกฟีดแบ็กการค้นหาด้วย `panyaforge bridge feedback` จากนั้นรัน `panyaforge bridge flywheel` เพื่อปิดวงจรการเรียนรู้",
        )
    };

    json!({
        "id": "flywheel_readiness",
        "category": "governance",
        "status": status,
        "title_en": "Closed-Loop Retrieval Flywheel Readiness",
        "title_th": "ความพร้อมวงจรป้อนกลับการค้นหาแบบปิด (Retrieval Flywheel)",
        "what_en": what_en,
        "what_th": what_th,
        "next_en": next_en,
        "next_th": next_th,
        "metrics": {
            "feedback_events": feedback_events,
            "flywheel_cycles": flywheel_cycles,
        },
    })
}

fn build_benchmark_governance_card(
    benchmark_summary: Option<(String, f64, f64)>,
) -> serde_json::Value {
    let (status, what_en, what_th, next_en, next_th, metrics) = match benchmark_summary {
        Some((winner, panyaforge_overall, gain_vs_hybrid)) => (
            "ready",
            format!(
                "Beyond-Paper 8-architecture RAG benchmark baseline is recorded (winner: {winner}, PanyaForge overall: {panyaforge_overall:.3}, gain vs hybrid: {gain_vs_hybrid:+.3}), verifying reproducible retrieval quality across 7 task categories including Thai/English and multi-hop queries."
            ),
            format!(
                "บันทึกผลเกณฑ์มาตรฐานการทดสอบ RAG 8 สถาปัตยกรรมแล้ว (ผู้ชนะ: {winner}, คะแนนรวม PanyaForge: {panyaforge_overall:.3}, ส่วนต่างเทียบ Hybrid: {gain_vs_hybrid:+.3}) ยืนยันคุณภาพการค้นหาที่ทำซ้ำได้ครบ 7 หมวดงาน ทั้งภาษาไทย/อังกฤษและคำถามหลายขั้นตอน"
            ),
            "Re-run `panyaforge bridge benchmark` or invoke MCP `panyaforge_run_benchmark` after corpus, chunking, or flywheel updates to confirm gains remain regression-free.",
            "รัน `panyaforge bridge benchmark` หรือเรียก MCP `panyaforge_run_benchmark` ซ้ำหลังอัปเดตคลังข้อมูล การแบ่งชิ้นส่วน หรือรอบ Flywheel เพื่อยืนยันว่าคุณภาพไม่ถดถอย",
            json!({
                "has_report": true,
                "winner": winner,
                "panyaforge_overall": panyaforge_overall,
                "gain_vs_hybrid": gain_vs_hybrid,
            }),
        ),
        None => (
            "recommended",
            "No Beyond-Paper 8-architecture RAG benchmark baseline has been recorded yet. Running the reproducible 8-Architecture × 7-Category (28-case) Arena compares BM25, Dense Vector, Naive Hybrid RRF, GraphRAG, HippoRAG v1, HippoRAG v2 ICML'25, Predicted HippoRAG v3, and PanyaForge v5 Full-Stack.".to_string(),
            "ยังไม่ได้บันทึกผลเกณฑ์มาตรฐานการทดสอบ RAG 8 สถาปัตยกรรม (Beyond-Paper Benchmark) การรันสนามทดสอบ 8 สถาปัตยกรรม × 7 หมวดงาน (28 เคส) ที่ทำซ้ำได้จะเปรียบเทียบ BM25, Dense Vector, Naive Hybrid RRF, GraphRAG, HippoRAG v1, HippoRAG v2 ICML'25, Predicted HippoRAG v3 และ PanyaForge v5 Full-Stack".to_string(),
            "Run `panyaforge bridge benchmark` or call MCP `panyaforge_run_benchmark` to establish a reproducible baseline report.",
            "รัน `panyaforge bridge benchmark` หรือเรียก MCP `panyaforge_run_benchmark` เพื่อสร้างรายงานเกณฑ์มาตรฐานที่ทำซ้ำได้",
            json!({
                "has_report": false,
                "winner": serde_json::Value::Null,
                "panyaforge_overall": serde_json::Value::Null,
                "gain_vs_hybrid": serde_json::Value::Null,
            }),
        ),
    };

    json!({
        "id": "benchmark_baseline",
        "category": "governance",
        "status": status,
        "title_en": "Beyond-Paper 8-Architecture Benchmark Baseline",
        "title_th": "เกณฑ์มาตรฐานการทดสอบ 8 สถาปัตยกรรม (Beyond-Paper Benchmark)",
        "what_en": what_en,
        "what_th": what_th,
        "next_en": next_en,
        "next_th": next_th,
        "metrics": metrics,
    })
}

fn build_portable_sync_governance_card(
    memories_count: usize,
    blackboard_count: usize,
    skills_count: usize,
) -> serde_json::Value {
    let total_syncable = memories_count
        .saturating_add(blackboard_count)
        .saturating_add(skills_count);
    let (status, what_en, what_th, next_en, next_th) = if total_syncable > 0 {
        (
            "ready",
            format!(
                "Portable Brain Sync is ready with {total_syncable} syncable item(s) ({memories_count} active memory item(s), {blackboard_count} blackboard entry/entries, {skills_count} mined skill(s)) for verifiable delta sync bundle export across machines."
            ),
            format!(
                "ระบบซิงก์สมองแบบพกพาพร้อมใช้งานแล้ว โดยมีรายการที่ซิงก์ได้ {total_syncable} รายการ (ความจำที่ใช้งานอยู่ {memories_count} รายการ, กระดานร่วม {blackboard_count} รายการ, ทักษะที่สกัดไว้ {skills_count} รายการ) สามารถส่งออกเป็นชุดซิงก์ส่วนต่างที่ตรวจสอบความถูกต้องข้ามเครื่องได้"
            ),
            "Export or merge a portable delta bundle with `panyaforge brain sync-bundle` or call MCP `panyaforge_sync_bundle` to synchronize memories, blackboard entries, and skills across devices.",
            "ส่งออกหรือผสานชุดซิงก์ส่วนต่างแบบพกพาด้วย `panyaforge brain sync-bundle` หรือเรียก MCP `panyaforge_sync_bundle` เพื่อซิงก์ความจำ กระดานร่วม และทักษะข้ามอุปกรณ์",
        )
    } else {
        (
            "recommended",
            "No active memories, blackboard entries, or mined skills are stored yet (0 syncable items). Adding memories, blackboard notes, or procedural skills enables meaningful portable delta sync bundles across machines.".to_string(),
            "ยังไม่มีความจำที่ใช้งานอยู่ รายการกระดานร่วม หรือทักษะที่สกัดไว้ (0 รายการที่ซิงก์ได้) การบันทึกความจำ กระดานร่วม หรือทักษะจะช่วยให้ส่งออกชุดซิงก์ส่วนต่างข้ามเครื่องได้อย่างสมบูรณ์".to_string(),
            "Save memories or blackboard notes first, then run `panyaforge brain sync-bundle` or call MCP `panyaforge_sync_bundle` to export or import portable delta bundles.",
            "บันทึกความจำหรือกระดานร่วมก่อน จากนั้นรัน `panyaforge brain sync-bundle` หรือเรียก MCP `panyaforge_sync_bundle` เพื่อส่งออกหรือนำเข้าชุดซิงก์ส่วนต่างแบบพกพา",
        )
    };

    json!({
        "id": "portable_sync_ready",
        "category": "governance",
        "status": status,
        "title_en": "Portable Brain Sync Readiness",
        "title_th": "ความพร้อมการซิงก์สมองแบบพกพา (Portable Brain Sync)",
        "what_en": what_en,
        "what_th": what_th,
        "next_en": next_en,
        "next_th": next_th,
        "metrics": {
            "memories": memories_count,
            "blackboard_entries": blackboard_count,
            "skills": skills_count,
            "syncable_items": total_syncable,
        },
    })
}

fn is_standing_rule_or_decision(item: &crate::brain::types::MemoryItem) -> bool {
    let has_rule_tag = item.tags.iter().any(|tag| {
        let trimmed = tag.trim();
        trimmed.eq_ignore_ascii_case("standing_rule")
            || trimmed.eq_ignore_ascii_case("standing-rule")
    });
    has_rule_tag
        || item.kind == crate::brain::types::MemoryKind::Decision
        || (item.pinned
            && matches!(
                item.kind,
                crate::brain::types::MemoryKind::Preference
                    | crate::brain::types::MemoryKind::Procedural
            ))
}

fn build_hallucination_guardrail_governance_card(
    standing_rules_count: usize,
    indexed_chunks: usize,
) -> serde_json::Value {
    let (status, what_en, what_th, next_en, next_th) =
        if standing_rules_count > 0 || indexed_chunks > 0 {
            (
                "ready",
                format!(
                    "Deterministic Hallucination Guardrail is ready with {standing_rules_count} active standing rule/decision item(s) and {indexed_chunks} indexed brain chunk(s) to ground citation and rule verification."
                ),
                format!(
                    "ระบบป้องกันการแต่งข้อมูล (Hallucination Guardrail) แบบกำหนดผลได้พร้อมใช้งานแล้ว โดยมีกฎ/การตัดสินใจที่ใช้งานอยู่ {standing_rules_count} รายการ และชิ้นส่วนความรู้ในดัชนี {indexed_chunks} ชิ้นส่วนสำหรับตรวจสอบการอ้างอิงและกฎอย่างมีหลักฐานรองรับ"
                ),
                "Verify drafted answers against grounded citations and standing rules with `panyaforge rag verify` or call MCP `panyaforge_verify_answer` before shipping critical responses.",
                "ตรวจสอบคำตอบร่างเทียบกับหลักฐานอ้างอิงและกฎประจำด้วย `panyaforge rag verify` หรือเรียก MCP `panyaforge_verify_answer` ก่อนส่งมอบคำตอบสำคัญ",
            )
        } else {
            (
                "recommended",
                "No active standing rules/decisions or indexed brain chunks are stored yet (0 standing rules/decisions, 0 indexed chunks). Adding standing rules or ingesting documents gives deterministic citation & rule verification grounded evidence.".to_string(),
                "ยังไม่มีกฎ/การตัดสินใจที่ใช้งานอยู่หรือชิ้นส่วนความรู้ในดัชนี (กฎ/การตัดสินใจ 0 รายการ, ชิ้นส่วนความรู้ 0 ชิ้นส่วน) การบันทึกกฎประจำหรือนำเข้าเอกสารจะช่วยให้ระบบตรวจสอบการอ้างอิงและกฎมีหลักฐานรองรับอย่างชัดเจน".to_string(),
                "Add standing rules or ingest documents first, then run `panyaforge rag verify` or call MCP `panyaforge_verify_answer` to verify answer citations and rule compliance.",
                "บันทึกกฎประจำหรือนำเข้าเอกสารก่อน จากนั้นรัน `panyaforge rag verify` หรือเรียก MCP `panyaforge_verify_answer` เพื่อตรวจสอบการอ้างอิงและการปฏิบัติตามกฎของคำตอบ",
            )
        };

    json!({
        "id": "hallucination_guardrail",
        "category": "governance",
        "status": status,
        "title_en": "Hallucination Guardrail & Citation Verification",
        "title_th": "ระบบป้องกันการแต่งข้อมูลและตรวจสอบการอ้างอิง (Hallucination Guardrail)",
        "what_en": what_en,
        "what_th": what_th,
        "next_en": next_en,
        "next_th": next_th,
        "metrics": {
            "standing_rules_count": standing_rules_count,
            "indexed_chunks": indexed_chunks,
        },
    })
}

fn build_knowledge_gap_audit_governance_card(
    total_gaps: usize,
    high_severity_count: usize,
    mined_workflows: usize,
    error_fix_patterns: usize,
) -> serde_json::Value {
    let (status, what_en, what_th, next_en, next_th) = if high_severity_count > 0 {
        (
            "action_needed",
            format!(
                "Knowledge Gap & Workflow Audit detected {high_severity_count} high-severity gap(s) out of {total_gaps} total gap(s) ({mined_workflows} mined workflow(s), {error_fix_patterns} error-fix pattern(s)). Resolving high-severity gaps closes blind spots in retrieval and agent memory."
            ),
            format!(
                "การตรวจสอบช่องว่างความรู้และเวิร์กโฟลว์พบช่องว่างระดับสูง {high_severity_count} รายการ จากทั้งหมด {total_gaps} รายการ (เวิร์กโฟลว์ที่ขุดพบ {mined_workflows} รายการ, รูปแบบแก้ข้อผิดพลาด {error_fix_patterns} รายการ) ควรเติมข้อมูลช่องว่างระดับสูงเพื่อปิดจุดบอดของการค้นหาและความจำเอเจนต์"
            ),
            "Inspect and close high-severity gaps with `panyaforge brain gaps`, then review recurring procedures via `panyaforge brain workflows`.",
            "ตรวจสอบและเติมช่องว่างความรู้ระดับสูงด้วย `panyaforge brain gaps` จากนั้นทบทวนขั้นตอนทำงานซ้ำผ่าน `panyaforge brain workflows`",
        )
    } else if total_gaps <= 2 && (mined_workflows > 0 || error_fix_patterns > 0) {
        (
            "ready",
            format!(
                "Knowledge Gap & Workflow Audit is healthy with {total_gaps} total gap(s) (0 high-severity), {mined_workflows} mined workflow(s), and {error_fix_patterns} recurring error-fix pattern(s) captured for reuse."
            ),
            format!(
                "การตรวจสอบช่องว่างความรู้และเวิร์กโฟลว์อยู่ในเกณฑ์พร้อมใช้งาน โดยมีช่องว่างทั้งหมด {total_gaps} รายการ (ระดับสูง 0 รายการ), เวิร์กโฟลว์ที่ขุดพบ {mined_workflows} รายการ และรูปแบบแก้ข้อผิดพลาดซ้ำ {error_fix_patterns} รายการพร้อมนำกลับมาใช้"
            ),
            "Re-run `panyaforge brain gaps` periodically to keep blind spots low and refresh reusable procedures with `panyaforge brain workflows`.",
            "รัน `panyaforge brain gaps` เป็นระยะเพื่อควบคุมช่องว่างความรู้ให้อยู่ในระดับต่ำ และอัปเดตขั้นตอนที่นำกลับมาใช้ซ้ำได้ด้วย `panyaforge brain workflows`",
        )
    } else {
        (
            "recommended",
            format!(
                "Knowledge Gap & Workflow Audit found {total_gaps} total gap(s) ({high_severity_count} high-severity), {mined_workflows} mined workflow(s), and {error_fix_patterns} error-fix pattern(s). Running gap audits and workflow mining turns repeated sessions into reusable playbooks."
            ),
            format!(
                "การตรวจสอบช่องว่างความรู้และเวิร์กโฟลว์พบช่องว่างทั้งหมด {total_gaps} รายการ (ระดับสูง {high_severity_count} รายการ), เวิร์กโฟลว์ที่ขุดพบ {mined_workflows} รายการ และรูปแบบแก้ข้อผิดพลาด {error_fix_patterns} รายการ การตรวจสอบช่องว่างและขุดเวิร์กโฟลว์ช่วยเปลี่ยนการทำงานซ้ำให้เป็นคู่มือที่นำกลับมาใช้ได้"
            ),
            "Audit coverage gaps with `panyaforge brain gaps` and mine recurring procedures or error-fix patterns with `panyaforge brain workflows`.",
            "ตรวจสอบช่องว่างความครอบคลุมด้วย `panyaforge brain gaps` และขุดขั้นตอนทำงานซ้ำหรือรูปแบบแก้ข้อผิดพลาดด้วย `panyaforge brain workflows`",
        )
    };

    json!({
        "id": "knowledge_gap_audit",
        "category": "governance",
        "status": status,
        "title_en": "Knowledge Gap & Workflow Audit",
        "title_th": "การตรวจสอบช่องว่างความรู้และเวิร์กโฟลว์ (Knowledge Gap & Workflow Audit)",
        "what_en": what_en,
        "what_th": what_th,
        "next_en": next_en,
        "next_th": next_th,
        "metrics": {
            "total_gaps": total_gaps,
            "high_severity_count": high_severity_count,
            "mined_workflows": mined_workflows,
            "error_fix_patterns": error_fix_patterns,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::validate_repo_id;
    use crate::types::FinetuneParadigm;
    use std::collections::{HashMap, HashSet};
    use tempfile::tempdir;

    #[test]
    fn test_has_thai() {
        assert!(has_thai("สวัสดีครับ"));
        assert!(has_thai("Hello ปัญญาForge 2026"));
        assert!(has_thai("฿100"));
        assert!(!has_thai("Hello World 12345"));
        assert!(!has_thai(""));
        assert!(!has_thai("日本語テスト"));
    }

    #[test]
    fn test_classify_prompt_categories() {
        let mut s = ProfileStats::default();
        // Worker file always increments brief
        classify_prompt(&mut s, "any prompt", true);
        assert_eq!(s.brief, 1);

        // Continuation summary
        classify_prompt(
            &mut s,
            "This session is being continued from a previous conversation that ran out of context.",
            false,
        );
        assert_eq!(s.summary, 1);

        // OCR request
        classify_prompt(&mut s, "Transcribe all text from this image please", false);
        assert_eq!(s.ocr, 1);

        // Inter-agent machine chatter ignored
        classify_prompt(
            &mut s,
            "Another Claude session sent a message asking you to run tests",
            false,
        );
        classify_prompt(&mut s, "<teammate-message from=worker>", false);
        assert_eq!(s.asked, 0);
        assert_eq!(s.steer, 0);

        // Short steering prompt (< 60 chars)
        classify_prompt(&mut s, "fix the typo in main.rs", false);
        assert_eq!(s.steer, 1);

        // Long Thai review prompt (>= 60 chars)
        let thai_review =
            "ช่วยตรวจสอบโค้ดและรีวิวสถาปัตยกรรมของระบบทั้งหมดพร้อมสรุปจุดเสี่ยงที่ต้องแก้ไขให้หน่อยครับ";
        assert!(thai_review.chars().count() >= 60);
        classify_prompt(&mut s, thai_review, false);
        assert_eq!(s.asked, 1);
        assert_eq!(s.thai, 1);
        assert_eq!(s.review, 1);
    }

    #[test]
    fn test_build_recommendations_valid_models_and_statuses() {
        let empty = ProfileStats::default();
        let recs_empty = build_recommendations(&empty);
        assert_eq!(recs_empty.len(), 11);

        let valid_statuses: HashSet<&str> = ["ready", "prep", "more", "missing"].into();
        let mut ids = HashSet::new();

        for r in &recs_empty {
            assert!(ids.insert(r.id.clone()), "duplicate recommendation id: {}", r.id);
            assert!(!r.title_en.is_empty());
            assert!(!r.title_th.is_empty());
            assert!(!r.what_en.is_empty());
            assert!(!r.what_th.is_empty());
            assert!(!r.next_en.is_empty());
            assert!(!r.next_th.is_empty());
            assert!(has_thai(&r.title_th), "title_th must contain Thai for {}", r.id);
            assert!(has_thai(&r.what_th), "what_th must contain Thai for {}", r.id);
            assert!(has_thai(&r.next_th), "next_th must contain Thai for {}", r.id);
            for text in [
                r.title_en.as_str(),
                r.title_th.as_str(),
                r.what_en.as_str(),
                r.what_th.as_str(),
                r.next_en.as_str(),
                r.next_th.as_str(),
            ] {
                assert!(
                    !text.contains("factory.py"),
                    "legacy factory.py reference found in {}",
                    r.id
                );
            }
            assert!(
                r.next_en.contains("panyaforge "),
                "next_en should reference a panyaforge CLI command for {}: {}",
                r.id,
                r.next_en
            );
            assert!(
                r.next_th.contains("panyaforge "),
                "next_th should reference a panyaforge CLI command for {}: {}",
                r.id,
                r.next_th
            );
            assert!(!r.model_label.is_empty());
            assert!(
                r.hf_quant_hint.contains("RTX") && r.hf_quant_hint.contains("Apple Silicon"),
                "hf_quant_hint should include RTX and Apple Silicon hints for {}: {}",
                r.id,
                r.hf_quant_hint
            );
            assert!(
                valid_statuses.contains(r.status.as_str()),
                "invalid status {} for {}",
                r.status,
                r.id
            );
            assert_eq!(r.status, "missing", "empty store should be missing for {}", r.id);

            // Verify clean org/name HuggingFace repo ID and strict validator acceptance
            assert!(
                validate_repo_id(&r.hf_repo_id).is_ok(),
                "hf_repo_id failed validate_repo_id: {}",
                r.hf_repo_id
            );
            let parts: Vec<&str> = r.hf_repo_id.split('/').collect();
            assert_eq!(parts.len(), 2, "hf_repo_id must be org/name: {}", r.hf_repo_id);

            // Verify paradigm maps cleanly and canonically to FinetuneParadigm
            let Some(parsed) = FinetuneParadigm::parse_str(&r.paradigm) else {
                panic!("unrecognized paradigm {} for {}", r.paradigm, r.id);
            };
            assert_eq!(
                parsed.as_str(),
                r.paradigm.as_str(),
                "paradigm {} for {} should use canonical FinetuneParadigm::as_str()",
                r.paradigm,
                r.id
            );
        }

        // Partial dataset -> "more" for thresholded items, "ready" for embeddings
        let partial = ProfileStats {
            asked: 50,
            thai: 100,
            steer: 50,
            brief: 20,
            review: 10,
            summary: 25,
            ocr: 5,
            ocr_pairs: 100,
            ocr_test: 10,
            asr_pairs: 50,
            asr_test: 5,
            tool_turns: 40,
            total_sessions: 10,
            total_messages: 200,
            total_pairs: 100,
        };
        let recs_partial = build_recommendations(&partial);
        assert_eq!(recs_partial.len(), 11);
        assert_eq!(recs_partial[0].status, "ready"); // embeddings
        for r in &recs_partial[1..] {
            assert_eq!(r.status, "more", "partial store should be 'more' for {}", r.id);
        }

        // Full dataset -> "ready" or "prep" across all 11 recommendations
        let full = ProfileStats {
            asked: 2500,
            thai: 3500,
            steer: 500,
            brief: 800,
            review: 300,
            summary: 600,
            ocr: 20,
            ocr_pairs: 2500,
            ocr_test: 250,
            asr_pairs: 1200,
            asr_test: 100,
            tool_turns: 400,
            total_sessions: 200,
            total_messages: 10_000,
            total_pairs: 4500,
        };
        let recs_full = build_recommendations(&full);
        assert_eq!(recs_full.len(), 11);
        for r in &recs_full {
            assert!(has_thai(&r.title_th), "title_th must contain Thai for {}", r.id);
            assert!(has_thai(&r.what_th), "what_th must contain Thai for {}", r.id);
            assert!(has_thai(&r.next_th), "next_th must contain Thai for {}", r.id);
            assert!(
                r.next_en.contains("panyaforge ") && r.next_th.contains("panyaforge "),
                "populated next_en/next_th should reference panyaforge CLI for {}",
                r.id
            );
            assert!(
                !r.next_en.contains("factory.py") && !r.next_th.contains("factory.py"),
                "legacy factory.py reference found in populated {}",
                r.id
            );
        }
        let status_map: HashMap<&str, &str> = recs_full
            .iter()
            .map(|r| (r.id.as_str(), r.status.as_str()))
            .collect();
        assert_eq!(status_map.len(), 11);
        assert_eq!(status_map["embeddings_search"], "ready");
        assert_eq!(status_map["personal_eval"], "ready");
        assert_eq!(status_map["complexity_router"], "prep");
        assert_eq!(status_map["report_writer"], "ready");
        assert_eq!(status_map["session_summarizer"], "prep");
        assert_eq!(status_map["thai_assistant"], "ready");
        assert_eq!(status_map["preference_dpo"], "prep");
        assert_eq!(status_map["reasoning_grpo"], "prep");
        assert_eq!(status_map["thai_ocr_vlm"], "ready");
        assert_eq!(status_map["thai_speech_asr"], "ready");
        assert_eq!(status_map["tool_calling"], "ready");
    }

    #[test]
    fn test_tool_calling_recommendation_readiness() {
        let missing = build_recommendations(&ProfileStats::default());
        let tc_missing = missing
            .iter()
            .find(|r| r.id == "tool_calling")
            .expect("tool_calling recommendation present");
        assert_eq!(tc_missing.hf_repo_id, "Qwen/Qwen2.5-Coder-7B-Instruct");
        assert_eq!(tc_missing.paradigm, "tool_calling");
        assert_eq!(tc_missing.have, 0);
        assert_eq!(tc_missing.target, 300);
        assert_eq!(tc_missing.status, "missing");
        assert!(tc_missing.next_en.contains("collect"));

        let below_target = build_recommendations(&ProfileStats {
            tool_turns: 299,
            ..Default::default()
        });
        let tc_more = below_target
            .iter()
            .find(|r| r.id == "tool_calling")
            .expect("tool_calling recommendation present");
        assert_eq!(tc_more.have, 299);
        assert_eq!(tc_more.status, "more");
        assert!(tc_more.next_en.contains("tool_calling"));

        let at_target = build_recommendations(&ProfileStats {
            tool_turns: 300,
            ..Default::default()
        });
        let tc_ready = at_target
            .iter()
            .find(|r| r.id == "tool_calling")
            .expect("tool_calling recommendation present");
        assert_eq!(tc_ready.have, 300);
        assert_eq!(tc_ready.status, "ready");
        assert!(tc_ready.what_en.contains("Claude Code"));
        assert!(tc_ready.what_en.contains("Codex"));
        assert!(tc_ready.what_th.contains("Claude Code"));
        assert!(tc_ready.what_th.contains("Codex"));
    }

    #[test]
    fn test_compute_and_load_profile_with_media_and_cache() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        fs::write(
            paths.ocr.join("docs.jsonl"),
            "{\"image\":\"a.png\",\"text\":\"สวัสดี\",\"source\":\"local\",\"split\":\"train\"}\n\
             {\"image\":\"b.png\",\"text\":\"ทดสอบ\",\"source\":\"local\",\"split\":\"test\"}\n",
        )
        .unwrap();

        fs::write(
            paths.asr.join("clips.jsonl"),
            "{\"audio\":\"a.wav\",\"text\":\"สวัสดี\",\"source\":\"local\",\"split\":\"train\"}\n\
             {\"audio\":\"b.wav\",\"text\":\"ลาก่อน\",\"source\":\"local\",\"split\":\"val\"}\n\
             {\"audio\":\"c.wav\",\"text\":\"ทดสอบ\",\"source\":\"local\",\"split\":\"test\"}\n",
        )
        .unwrap();

        let stats = compute_profile(&paths).unwrap();
        assert_eq!(stats.ocr_pairs, 1);
        assert_eq!(stats.ocr_test, 1);
        assert_eq!(stats.asr_pairs, 2);
        assert_eq!(stats.asr_test, 1);
        assert!(paths.profile_json.exists());

        let loaded = load_or_compute_profile(&paths).unwrap();
        assert_eq!(loaded.ocr_pairs, 1);
        assert_eq!(loaded.asr_pairs, 2);
        assert_eq!(loaded.asr_test, 1);
    }

    #[test]
    fn test_build_second_brain_readiness_empty_store() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let empty_stats = ProfileStats::default();
        // Existing 11 fine-tuning recommendations remain unchanged.
        assert_eq!(build_recommendations(&empty_stats).len(), 11);

        let readiness = build_second_brain_readiness(&paths, &empty_stats);
        let summary = &readiness["summary"];
        assert_eq!(summary["total"].as_u64(), Some(5));
        assert_eq!(summary["ready_count"].as_u64(), Some(0));
        assert_eq!(summary["prep_count"].as_u64(), Some(0));
        assert_eq!(summary["more_count"].as_u64(), Some(0));
        assert_eq!(summary["missing_count"].as_u64(), Some(5));
        assert_eq!(summary["overall_status"].as_str(), Some("missing"));
        assert_eq!(summary["overview"]["memories_count"].as_u64(), Some(0));
        assert_eq!(summary["overview"]["chunks_count"].as_u64(), Some(0));
        assert_eq!(summary["overview"]["graph_entities"].as_u64(), Some(0));

        let recs = readiness["recommendations"]
            .as_array()
            .expect("recommendations must be an array");
        assert_eq!(recs.len(), 5);

        let ids: Vec<&str> = recs
            .iter()
            .map(|r| r["id"].as_str().expect("id must be string"))
            .collect();
        assert_eq!(
            ids,
            [
                "rag_sft",
                "graph_sft",
                "embedding_triplets",
                "memory_sft",
                "mcp_hub",
            ]
        );

        for rec in recs {
            let id = rec["id"].as_str().unwrap();
            assert_eq!(rec["status"].as_str(), Some("missing"), "empty status for {id}");
            assert_eq!(rec["have"].as_u64(), Some(0), "empty have for {id}");
            assert!(
                rec["target"].as_u64().is_some_and(|v| v > 0),
                "target must be > 0 for {id}"
            );

            for field in ["title_en", "what_en", "next_en", "model_label", "hf_quant_hint"] {
                let text = rec[field].as_str().unwrap_or("");
                assert!(!text.is_empty(), "{field} must not be empty for {id}");
                assert!(
                    !text.contains("factory.py"),
                    "legacy factory.py found in {field} for {id}"
                );
            }
            for field in ["title_th", "what_th", "next_th"] {
                let text = rec[field].as_str().unwrap_or("");
                assert!(has_thai(text), "{field} must contain Thai for {id}");
                assert!(
                    !text.contains("factory.py"),
                    "legacy factory.py found in {field} for {id}"
                );
            }
            assert!(
                rec["next_en"].as_str().unwrap().contains("panyaforge "),
                "next_en must reference panyaforge CLI for {id}"
            );
            assert!(
                rec["next_th"].as_str().unwrap().contains("panyaforge "),
                "next_th must reference panyaforge CLI for {id}"
            );

            if id == "mcp_hub" {
                assert!(rec["hf_repo_id"].is_null());
                assert!(rec["bridge_format"].is_null());
                assert_eq!(rec["paradigm"].as_str(), Some("mcp"));
            } else {
                let repo = rec["hf_repo_id"].as_str().expect("hf_repo_id string");
                assert!(
                    validate_repo_id(repo).is_ok(),
                    "invalid hf_repo_id {repo} for {id}"
                );
                let paradigm = rec["paradigm"].as_str().expect("paradigm string");
                let parsed = FinetuneParadigm::parse_str(paradigm)
                    .unwrap_or_else(|| panic!("invalid paradigm {paradigm} for {id}"));
                assert_eq!(parsed.as_str(), paradigm);
                assert_eq!(rec["bridge_format"].as_str(), Some(id));
            }
        }
    }

    #[test]
    fn test_build_second_brain_readiness_populated_store() {
        use crate::brain::types::{BrainIngestConfig, MemoryKind, RememberRequest};
        use crate::brain::{ingest_brain, remember};
        use crate::graphrag::build_graph_from_brain;
        use crate::rag::index_brain;

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        // Seed explicit memories from two distinct agents.
        remember(
            &paths,
            RememberRequest {
                content: "Always use PanyaForge Hybrid RAG with GraphRAG for multi-hop technical lookups.".to_string(),
                title: Some("RAG Architecture Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["architecture".to_string(), "rag".to_string()],
                source_agent: Some("claude".to_string()),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                content: "ตอบคำถามด้านวิศวกรรมเป็นภาษาไทยกระชับพร้อมตัวอย่างคำสั่ง panyaforge".to_string(),
                title: Some("Thai Style Preference".to_string()),
                kind: Some(MemoryKind::Preference),
                namespace: Some("work".to_string()),
                tags: vec!["thai".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();

        // Seed linked local notes, ingest them, build RAG index, and build Knowledge Graph.
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("panyaforge-architecture.md"),
            "# PanyaForge Architecture\n\n\
             PanyaForge connects PostgreSQL, GraphRAG, and TensorRT-LLM into one local Second Brain.\n\
             Teams ingest Markdown notes and run Hybrid RAG alongside QLoRA fine-tuning.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("serving-notes.md"),
            "# Local Serving Notes\n\n\
             TensorRT-LLM and PanyaForge serve Thai models backed by GraphRAG and PostgreSQL.\n\
             ระบบ Second Brain ช่วยเชื่อมโยงความรู้ภาษาไทยและอังกฤษเข้าด้วยกัน\n",
        )
        .unwrap();

        let ingest_cfg = BrainIngestConfig {
            namespace: "work".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            paths: vec![notes_dir.display().to_string()],
            ..Default::default()
        };
        let ingest_report = ingest_brain(&paths, &ingest_cfg).unwrap();
        assert!(ingest_report.chunks_total >= 2);

        let rag_stats = index_brain(&paths).unwrap();
        assert!(rag_stats.chunks_indexed >= 2);

        let graph_report = build_graph_from_brain(&paths).unwrap();
        assert!(graph_report.entities_count > 0);

        let stats = ProfileStats {
            asked: 30,
            thai: 12,
            review: 5,
            total_sessions: 4,
            total_messages: 80,
            total_pairs: 35,
            ..Default::default()
        };

        let readiness = build_second_brain_readiness(&paths, &stats);
        let summary = &readiness["summary"];
        assert_eq!(summary["total"].as_u64(), Some(5));
        assert_eq!(summary["missing_count"].as_u64(), Some(0));
        assert!(summary["ready_count"].as_u64().is_some_and(|v| v >= 1));
        assert_eq!(summary["overall_status"].as_str(), Some("prep"));
        assert_eq!(summary["overview"]["memories_count"].as_u64(), Some(2));
        assert_eq!(summary["overview"]["pinned_memories"].as_u64(), Some(1));
        assert!(summary["overview"]["rag_indexed_chunks"]
            .as_u64()
            .is_some_and(|v| v >= 2));
        assert!(summary["overview"]["graph_entities"]
            .as_u64()
            .is_some_and(|v| v > 0));

        let recs = readiness["recommendations"].as_array().unwrap();
        let by_id: HashMap<&str, &serde_json::Value> = recs
            .iter()
            .map(|r| (r["id"].as_str().unwrap(), r))
            .collect();

        assert_eq!(by_id["rag_sft"]["status"].as_str(), Some("more"));
        assert!(by_id["rag_sft"]["have"].as_u64().unwrap() >= 2);
        assert!(matches!(
            by_id["graph_sft"]["status"].as_str(),
            Some("more" | "prep" | "ready")
        ));
        assert!(by_id["graph_sft"]["have"].as_u64().unwrap() > 0);
        assert_eq!(by_id["embedding_triplets"]["status"].as_str(), Some("more"));
        assert!(by_id["embedding_triplets"]["have"].as_u64().unwrap() >= 37);
        assert_eq!(by_id["memory_sft"]["status"].as_str(), Some("more"));
        assert_eq!(by_id["memory_sft"]["have"].as_u64(), Some(2));
        assert_eq!(by_id["mcp_hub"]["status"].as_str(), Some("ready"));
        assert!(by_id["mcp_hub"]["have"].as_u64().unwrap() >= 2);
        assert_eq!(by_id["mcp_hub"]["metrics"]["rag_ready"].as_bool(), Some(true));
        assert_eq!(by_id["mcp_hub"]["metrics"]["graph_ready"].as_bool(), Some(true));
    }

    #[test]
    fn test_build_second_brain_readiness_all_ready_and_prep_transitions() {
        let full_overview = BrainOverview {
            memories_count: 65,
            pinned_memories: 12,
            documents_count: 40,
            chunks_count: 180,
            namespaces: vec!["default".to_string(), "work".to_string()],
            connected_sources: vec![
                "claude".to_string(),
                "codex".to_string(),
                "obsidian".to_string(),
            ],
            rag_indexed_chunks: 180,
            rag_vocab_size: 4200,
            rag_embedding_dim: 256,
            rag_embedding_provider: "local_hash".to_string(),
            graph_entities: 45,
            graph_edges: 35,
            graph_communities: 4,
            last_indexed_at: Some("2026-12-26T10:00:00Z".to_string()),
            last_graph_built_at: Some("2026-12-26T10:05:00Z".to_string()),
        };
        let full_stats = ProfileStats {
            asked: 120,
            thai: 80,
            review: 20,
            total_sessions: 25,
            total_messages: 500,
            total_pairs: 200,
            ..Default::default()
        };

        let ready = build_second_brain_readiness_from_parts(&full_overview, &full_stats);
        assert_eq!(ready["summary"]["ready_count"].as_u64(), Some(5));
        assert_eq!(ready["summary"]["overall_status"].as_str(), Some("ready"));
        for rec in ready["recommendations"].as_array().unwrap() {
            let id = rec["id"].as_str().unwrap();
            assert_eq!(rec["status"].as_str(), Some("ready"), "expected ready for {id}");
            assert!(has_thai(rec["next_th"].as_str().unwrap()));
            assert!(rec["next_en"].as_str().unwrap().contains("panyaforge "));
            assert!(rec["next_th"].as_str().unwrap().contains("panyaforge "));
        }

        // Prep state checks: sufficient raw volume but missing RAG index / graph communities.
        let unindexed_overview = BrainOverview {
            memories_count: 0,
            pinned_memories: 0,
            documents_count: 15,
            chunks_count: 120,
            namespaces: vec!["work".to_string()],
            connected_sources: vec!["claude".to_string(), "cursor".to_string()],
            rag_indexed_chunks: 0,
            rag_vocab_size: 0,
            rag_embedding_dim: 0,
            rag_embedding_provider: String::new(),
            graph_entities: 70,
            graph_edges: 0,
            graph_communities: 0,
            last_indexed_at: None,
            last_graph_built_at: None,
        };
        let prep = build_second_brain_readiness_from_parts(&unindexed_overview, &full_stats);
        let prep_by_id: HashMap<&str, &str> = prep["recommendations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| (r["id"].as_str().unwrap(), r["status"].as_str().unwrap()))
            .collect();
        assert_eq!(prep_by_id["rag_sft"], "prep");
        assert_eq!(prep_by_id["graph_sft"], "prep");
        assert_eq!(prep_by_id["embedding_triplets"], "ready");
        assert_eq!(prep_by_id["memory_sft"], "missing");
        assert_eq!(prep_by_id["mcp_hub"], "prep");
        assert_eq!(prep["summary"]["overall_status"].as_str(), Some("prep"));
    }

    fn assert_governance_cards_bilingual_and_clean(cards: &[serde_json::Value]) {
        let serialized = serde_json::to_string(cards).expect("cards serialize to json");
        assert!(
            !serialized.contains("factory.py"),
            "legacy factory.py reference found in governance cards: {serialized}"
        );

        let valid_statuses: HashSet<&str> = [
            "ready",
            "prep",
            "more",
            "missing",
            "action_needed",
            "recommended",
        ]
        .into();
        let mut seen_ids: HashSet<&str> = HashSet::new();

        for card in cards {
            let id = card["id"].as_str().expect("governance card id string");
            assert!(seen_ids.insert(id), "duplicate card id: {id}");
            assert_eq!(card["category"].as_str(), Some("governance"));

            let status = card["status"].as_str().expect("status string");
            assert!(
                valid_statuses.contains(status),
                "unexpected governance status {status} for {id}"
            );

            for field in ["title_en", "what_en", "next_en"] {
                let text = card[field].as_str().unwrap_or("");
                assert!(!text.is_empty(), "{field} must not be empty for {id}");
                assert!(
                    !text.contains("factory.py"),
                    "legacy factory.py found in {field} for {id}"
                );
            }
            for field in ["title_th", "what_th", "next_th"] {
                let text = card[field].as_str().unwrap_or("");
                assert!(has_thai(text), "{field} must contain Thai for {id}");
                assert!(
                    !text.contains("factory.py"),
                    "legacy factory.py found in {field} for {id}"
                );
            }
            assert!(
                card["next_en"].as_str().unwrap().contains("panyaforge "),
                "next_en must reference panyaforge CLI for {id}"
            );
            assert!(
                card["next_th"].as_str().unwrap().contains("panyaforge "),
                "next_th must reference panyaforge CLI for {id}"
            );
        }
    }

    #[test]
    fn test_build_governance_recommendations_empty_store() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&cards);

        let by_id: HashMap<&str, &serde_json::Value> = cards
            .iter()
            .map(|c| (c["id"].as_str().unwrap(), c))
            .collect();

        assert!(
            !by_id.contains_key("pending_learning_drafts"),
            "empty store must not emit pending_learning_drafts card"
        );
        let guest_card = *by_id
            .get("scoped_guest_tokens")
            .expect("empty store should emit scoped_guest_tokens tip");
        assert_eq!(guest_card["status"].as_str(), Some("missing"));
        assert_eq!(guest_card["metrics"]["active_guest_tokens"].as_u64(), Some(0));
        assert_eq!(guest_card["metrics"]["excluded_folders"].as_u64(), Some(0));

        let has_local_catalog = crate::corpus::catalog::resolve_catalog_dir(None)
            .and_then(|d| crate::corpus::catalog::load_catalog_summary(&d).ok())
            .is_some_and(|s| s.available);
        assert_eq!(
            by_id.contains_key("corpus_catalog_license_gate"),
            has_local_catalog,
            "corpus_catalog_license_gate presence should match local catalog availability"
        );
        if let Some(&catalog_card) = by_id.get("corpus_catalog_license_gate") {
            assert_eq!(catalog_card["status"].as_str(), Some("ready"));
            assert!(catalog_card["next_en"]
                .as_str()
                .unwrap()
                .contains("panyaforge corpus catalog"));
            assert!(catalog_card["next_th"]
                .as_str()
                .unwrap()
                .contains("panyaforge corpus catalog"));
        }
    }

    #[test]
    fn test_build_governance_recommendations_with_pending_drafts_and_tokens() {
        use crate::brain::exclude::add_excluded_folder;
        use crate::brain::tokens::{create_guest_token, TokenPermission};

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let secret_dir = dir.path().join("private-vault");
        fs::create_dir_all(&secret_dir).unwrap();
        add_excluded_folder(&paths, &secret_dir).unwrap();

        let drafts = [
            LearningDraft {
                id: "draft-rule-1".to_string(),
                key: "key-1".to_string(),
                kind: DraftKind::Rule,
                title: "Always cite local paths".to_string(),
                content: "Always cite exact file paths in code reviews.".to_string(),
                scope: "work".to_string(),
                source: "claude".to_string(),
                quote: "always cite exact file paths".to_string(),
                folder: None,
                created_at: "2026-12-26T12:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-lesson-1".to_string(),
                key: "key-2".to_string(),
                kind: DraftKind::Lesson,
                title: "Check license gate first".to_string(),
                content: "Verify dataset license tiers before merging corpora.".to_string(),
                scope: "work".to_string(),
                source: "codex".to_string(),
                quote: "verify dataset license tiers first".to_string(),
                folder: None,
                created_at: "2026-12-26T12:05:00Z".to_string(),
            },
        ];
        let mut drafts_jsonl = String::new();
        for draft in &drafts {
            drafts_jsonl.push_str(&serde_json::to_string(draft).unwrap());
            drafts_jsonl.push('\n');
        }
        fs::write(paths.brain.join("drafts.jsonl"), drafts_jsonl).unwrap();

        let cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&cards);

        let by_id: HashMap<&str, &serde_json::Value> = cards
            .iter()
            .map(|c| (c["id"].as_str().unwrap(), c))
            .collect();

        let drafts_card = *by_id
            .get("pending_learning_drafts")
            .expect("store with pending drafts should emit pending_learning_drafts card");
        assert_eq!(drafts_card["status"].as_str(), Some("prep"));
        assert_eq!(drafts_card["metrics"]["pending_drafts"].as_u64(), Some(2));
        assert_eq!(drafts_card["metrics"]["pending_rules"].as_u64(), Some(1));
        assert_eq!(drafts_card["metrics"]["pending_lessons"].as_u64(), Some(1));
        assert_eq!(drafts_card["metrics"]["excluded_folders"].as_u64(), Some(1));
        assert!(drafts_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge brain review"));
        assert!(drafts_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge brain review"));

        let guest_card = *by_id
            .get("scoped_guest_tokens")
            .expect("store without guest tokens should emit scoped_guest_tokens tip");
        assert_eq!(guest_card["metrics"]["excluded_folders"].as_u64(), Some(1));

        // Creating an active scoped guest token clears the zero-guest-tokens tip.
        create_guest_token(
            &paths,
            "vps-reader",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(30),
        )
        .unwrap();

        let cards_after_token = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&cards_after_token);
        let ids_after_token: HashSet<&str> = cards_after_token
            .iter()
            .map(|c| c["id"].as_str().unwrap())
            .collect();
        assert!(ids_after_token.contains("pending_learning_drafts"));
        assert!(!ids_after_token.contains("scoped_guest_tokens"));
    }

    #[test]
    fn test_build_governance_recommendations_catalog_500k_and_clean_state() {
        let catalog = CorpusCatalogSummary {
            catalog_dir: "/tmp/catalog".to_string(),
            available: true,
            mega_stats: Some(json!({
                "bulk_harvested_dataset_rows": 501_719,
                "catalog_free_commercial": 3570,
                "catalog_free_sharealike": 1266,
            })),
            approved_sample_count: 100,
            ..Default::default()
        };
        let active_token = GuestTokenRecord {
            id: "tok-000000000001".to_string(),
            label: "team-agent".to_string(),
            token_prefix: "pf_tok_abc".to_string(),
            token_sha256: "0".repeat(64),
            scopes: vec!["work".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadOnly,
            created_at: "2026-12-26T12:00:00Z".to_string(),
            expires_at: None,
            revoked: false,
            last_used_at: None,
        };

        let cards_with_catalog = build_governance_recommendations_from_parts(
            &[],
            &[],
            std::slice::from_ref(&active_token),
            Some(&catalog),
        );
        assert_governance_cards_bilingual_and_clean(&cards_with_catalog);
        assert_eq!(cards_with_catalog.len(), 1);
        let cat_card = &cards_with_catalog[0];
        assert_eq!(cat_card["id"].as_str(), Some("corpus_catalog_license_gate"));
        assert_eq!(
            cat_card["metrics"]["bulk_harvested_rows"].as_u64(),
            Some(501_719)
        );
        assert!(cat_card["what_en"].as_str().unwrap().contains("500k+"));
        assert!(cat_card["what_th"].as_str().unwrap().contains("500k+"));
        assert!(cat_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge corpus catalog"));
        assert!(cat_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge corpus catalog"));

        // No pending drafts, active guest token configured, no catalog -> empty vec.
        let cards_clean = build_governance_recommendations_from_parts(
            &[],
            &[],
            std::slice::from_ref(&active_token),
            None,
        );
        assert!(cards_clean.is_empty());
    }

    #[test]
    fn test_governance_recommendations_includes_raptor_summary_tree() {
        use crate::brain::types::{BrainChunk, BrainDocKind};

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Empty store (< 10 chunks, 0 summaries) -> "missing"
        let empty_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&empty_cards);
        let missing_card = empty_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("raptor_summary_tree"))
            .expect("raptor_summary_tree card must be present on empty store");
        assert_eq!(missing_card["status"].as_str(), Some("missing"));
        assert_eq!(missing_card["metrics"]["raptor_l1"].as_u64(), Some(0));
        assert_eq!(missing_card["metrics"]["raptor_l2"].as_u64(), Some(0));
        assert_eq!(missing_card["metrics"]["chunks"].as_u64(), Some(0));

        // 10+ ingested chunks with 0 summaries -> "prep" suggesting `panyaforge rag raptor --action build`
        let mut chunks_jsonl = String::new();
        for i in 0..12usize {
            let text =
                format!("PanyaForge RAPTOR test chunk {i} covering multi-resolution notes.");
            let char_end = text.len();
            let chunk = BrainChunk {
                id: format!("chunk-raptor-{i}"),
                doc_id: "doc-raptor-1".to_string(),
                doc_title: "RAPTOR Test Notes".to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "work".to_string(),
                source: "local".to_string(),
                source_path: None,
                section: format!("Section {i}"),
                chunk_index: i,
                total_chunks: 12,
                text,
                token_estimate: 12,
                char_start: 0,
                char_end,
                tags: vec!["raptor".to_string()],
                created_at: "2026-12-26T12:00:00Z".to_string(),
                content_hash: format!("hash-{i}"),
            };
            chunks_jsonl.push_str(&serde_json::to_string(&chunk).unwrap());
            chunks_jsonl.push('\n');
        }
        fs::write(paths.brain.join("chunks.jsonl"), chunks_jsonl).unwrap();

        let prep_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&prep_cards);
        let prep_card = prep_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("raptor_summary_tree"))
            .expect("raptor_summary_tree card must be present when chunks >= 10");
        assert_eq!(prep_card["status"].as_str(), Some("prep"));
        assert_eq!(prep_card["metrics"]["raptor_l1"].as_u64(), Some(0));
        assert_eq!(prep_card["metrics"]["raptor_l2"].as_u64(), Some(0));
        assert_eq!(prep_card["metrics"]["chunks"].as_u64(), Some(12));
        assert!(prep_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge rag raptor --action build"));
        assert!(prep_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge rag raptor --action build"));

        // Active L1 / L2 summaries -> "ready"
        let ready_l1_card = build_raptor_governance_card(12, 3, 1);
        let ready_l2_only_card = build_raptor_governance_card(12, 0, 1);
        assert_governance_cards_bilingual_and_clean(std::slice::from_ref(&ready_l1_card));
        assert_governance_cards_bilingual_and_clean(std::slice::from_ref(&ready_l2_only_card));
        assert_eq!(ready_l1_card["status"].as_str(), Some("ready"));
        assert_eq!(ready_l1_card["metrics"]["raptor_l1"].as_u64(), Some(3));
        assert_eq!(ready_l1_card["metrics"]["raptor_l2"].as_u64(), Some(1));
        assert_eq!(ready_l1_card["metrics"]["chunks"].as_u64(), Some(12));
        assert_eq!(ready_l2_only_card["status"].as_str(), Some("ready"));
        assert_eq!(ready_l2_only_card["metrics"]["raptor_l1"].as_u64(), Some(0));
        assert_eq!(ready_l2_only_card["metrics"]["raptor_l2"].as_u64(), Some(1));
    }

    #[test]
    fn test_governance_recommendations_includes_code_impact_index() {
        use crate::brain::types::{BrainDocKind, BrainDocument};
        use crate::graphrag::code_impact::{save_code_impact, CodeEdge, CodeImpactIndex};
        use std::collections::BTreeMap;

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Empty store (0 docs, 0 code files) -> "missing"
        let empty_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&empty_cards);
        let missing_card = empty_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("code_impact_index"))
            .expect("code_impact_index card must be present on empty store");
        assert_eq!(missing_card["status"].as_str(), Some("missing"));
        assert_eq!(missing_card["metrics"]["code_files"].as_u64(), Some(0));
        assert_eq!(missing_card["metrics"]["code_symbols"].as_u64(), Some(0));
        assert_eq!(missing_card["metrics"]["code_edges"].as_u64(), Some(0));
        assert!(missing_card["metrics"]["top_hotspot_file"].is_null());
        assert_eq!(
            missing_card["metrics"]["circular_dependencies"].as_u64(),
            Some(0)
        );
        assert!(missing_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge graph code-impact --action build --repo-dir ."));
        assert!(missing_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge graph code-impact --action build --repo-dir ."));

        // Ingested docs with 0 indexed code files -> "prep"
        let doc = BrainDocument {
            id: "doc-code-impact-1".to_string(),
            title: "Code Impact Test Doc".to_string(),
            content: "fn alpha() { beta(); }".to_string(),
            kind: BrainDocKind::CodeFile,
            namespace: "work".to_string(),
            source: "local".to_string(),
            source_path: None,
            tags: vec!["code".to_string()],
            wikilinks: Vec::new(),
            symbols: vec!["alpha".to_string(), "beta".to_string()],
            created_at: "2026-12-26T12:00:00Z".to_string(),
            updated_at: "2026-12-26T12:00:00Z".to_string(),
            content_hash: "hash-code-impact-1".to_string(),
            metadata: BTreeMap::new(),
        };
        fs::write(
            paths.brain.join("documents.jsonl"),
            format!("{}\n", serde_json::to_string(&doc).unwrap()),
        )
        .unwrap();

        let prep_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&prep_cards);
        let prep_card = prep_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("code_impact_index"))
            .expect("code_impact_index card must be present when docs exist");
        assert_eq!(prep_card["status"].as_str(), Some("prep"));
        assert_eq!(prep_card["metrics"]["code_files"].as_u64(), Some(0));
        assert_eq!(prep_card["metrics"]["code_symbols"].as_u64(), Some(0));
        assert_eq!(prep_card["metrics"]["code_edges"].as_u64(), Some(0));
        assert!(prep_card["metrics"]["top_hotspot_file"].is_null());
        assert_eq!(
            prep_card["metrics"]["circular_dependencies"].as_u64(),
            Some(0)
        );
        assert!(prep_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge graph code-impact --action build --repo-dir ."));
        assert!(prep_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge graph code-impact --action build --repo-dir ."));

        // Persisted CodeImpactIndex with hub + cycle -> "ready" with top_hotspot_file & circular_dependencies
        let index = CodeImpactIndex {
            version: 1,
            built_at: "2026-12-26T12:00:00Z".to_string(),
            files_indexed: vec![
                "src/core.rs".to_string(),
                "src/a.rs".to_string(),
                "src/b.rs".to_string(),
                "src/leaf.rs".to_string(),
            ],
            edges: vec![
                CodeEdge {
                    from_file: "src/a.rs".to_string(),
                    to_file: "src/core.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "core".to_string(),
                },
                CodeEdge {
                    from_file: "src/b.rs".to_string(),
                    to_file: "src/core.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "core".to_string(),
                },
                CodeEdge {
                    from_file: "src/leaf.rs".to_string(),
                    to_file: "src/core.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "core".to_string(),
                },
                CodeEdge {
                    from_file: "src/a.rs".to_string(),
                    to_file: "src/b.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "b".to_string(),
                },
                CodeEdge {
                    from_file: "src/b.rs".to_string(),
                    to_file: "src/a.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "a".to_string(),
                },
            ],
            ..Default::default()
        };
        save_code_impact(&paths, &index).unwrap();

        let populated_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&populated_cards);
        let populated_card = populated_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("code_impact_index"))
            .expect("code_impact_index card must be present when index exists");
        assert_eq!(populated_card["status"].as_str(), Some("ready"));
        assert_eq!(populated_card["metrics"]["code_files"].as_u64(), Some(4));
        assert_eq!(populated_card["metrics"]["code_symbols"].as_u64(), Some(0));
        assert_eq!(populated_card["metrics"]["code_edges"].as_u64(), Some(5));
        assert_eq!(
            populated_card["metrics"]["top_hotspot_file"].as_str(),
            Some("src/core.rs")
        );
        assert_eq!(
            populated_card["metrics"]["circular_dependencies"].as_u64(),
            Some(1)
        );

        // Indexed code files > 0 -> "ready" (with or without Brain documents)
        let ready_card = build_code_impact_governance_card(
            1,
            5,
            24,
            38,
            Some("src/core.rs".to_string()),
            2,
        );
        let ready_no_docs_card = build_code_impact_governance_card(0, 2, 8, 12, None, 0);
        assert_governance_cards_bilingual_and_clean(std::slice::from_ref(&ready_card));
        assert_governance_cards_bilingual_and_clean(std::slice::from_ref(&ready_no_docs_card));
        assert_eq!(ready_card["id"].as_str(), Some("code_impact_index"));
        assert_eq!(ready_card["status"].as_str(), Some("ready"));
        assert_eq!(ready_card["metrics"]["code_files"].as_u64(), Some(5));
        assert_eq!(ready_card["metrics"]["code_symbols"].as_u64(), Some(24));
        assert_eq!(ready_card["metrics"]["code_edges"].as_u64(), Some(38));
        assert_eq!(
            ready_card["metrics"]["top_hotspot_file"].as_str(),
            Some("src/core.rs")
        );
        assert_eq!(
            ready_card["metrics"]["circular_dependencies"].as_u64(),
            Some(2)
        );
        assert_eq!(ready_no_docs_card["status"].as_str(), Some("ready"));
        assert_eq!(ready_no_docs_card["metrics"]["code_files"].as_u64(), Some(2));
        assert_eq!(ready_no_docs_card["metrics"]["code_symbols"].as_u64(), Some(8));
        assert_eq!(ready_no_docs_card["metrics"]["code_edges"].as_u64(), Some(12));
        assert!(ready_no_docs_card["metrics"]["top_hotspot_file"].is_null());
        assert_eq!(
            ready_no_docs_card["metrics"]["circular_dependencies"].as_u64(),
            Some(0)
        );
    }

    #[test]
    fn test_governance_recommendations_includes_flywheel_readiness() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Empty store (0 feedback events, 0 flywheel cycles) -> "recommended"
        let empty_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&empty_cards);
        let recommended_card = empty_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("flywheel_readiness"))
            .expect("flywheel_readiness card must be present on empty store");
        assert_eq!(recommended_card["status"].as_str(), Some("recommended"));
        assert_eq!(
            recommended_card["metrics"]["feedback_events"].as_u64(),
            Some(0)
        );
        assert_eq!(
            recommended_card["metrics"]["flywheel_cycles"].as_u64(),
            Some(0)
        );
        assert!(recommended_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge feedback"));
        assert!(recommended_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge flywheel"));
        assert!(recommended_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge feedback"));
        assert!(recommended_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge flywheel"));

        // Logged feedback events with 0 flywheel cycles -> "action_needed"
        let action_card = build_flywheel_governance_card(4, 0);
        assert_governance_cards_bilingual_and_clean(std::slice::from_ref(&action_card));
        assert_eq!(action_card["id"].as_str(), Some("flywheel_readiness"));
        assert_eq!(action_card["status"].as_str(), Some("action_needed"));
        assert_eq!(action_card["metrics"]["feedback_events"].as_u64(), Some(4));
        assert_eq!(action_card["metrics"]["flywheel_cycles"].as_u64(), Some(0));
        assert!(action_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge flywheel"));
        assert!(action_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge flywheel"));

        // Completed flywheel cycles > 0 -> "ready" (with or without pending feedback)
        let ready_card = build_flywheel_governance_card(4, 2);
        let ready_zero_feedback_card = build_flywheel_governance_card(0, 1);
        assert_governance_cards_bilingual_and_clean(std::slice::from_ref(&ready_card));
        assert_governance_cards_bilingual_and_clean(std::slice::from_ref(
            &ready_zero_feedback_card,
        ));
        assert_eq!(ready_card["id"].as_str(), Some("flywheel_readiness"));
        assert_eq!(ready_card["status"].as_str(), Some("ready"));
        assert_eq!(ready_card["metrics"]["feedback_events"].as_u64(), Some(4));
        assert_eq!(ready_card["metrics"]["flywheel_cycles"].as_u64(), Some(2));
        assert_eq!(ready_zero_feedback_card["status"].as_str(), Some("ready"));
        assert_eq!(
            ready_zero_feedback_card["metrics"]["feedback_events"].as_u64(),
            Some(0)
        );
        assert_eq!(
            ready_zero_feedback_card["metrics"]["flywheel_cycles"].as_u64(),
            Some(1)
        );
    }

    #[test]
    fn test_governance_recommendations_includes_benchmark_baseline() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Empty store (no latest_benchmark.json) -> "recommended"
        let empty_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&empty_cards);
        let recommended_card = empty_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("benchmark_baseline"))
            .expect("benchmark_baseline card must be present on empty store");
        assert_eq!(recommended_card["status"].as_str(), Some("recommended"));
        assert_eq!(
            recommended_card["metrics"]["has_report"].as_bool(),
            Some(false)
        );
        assert!(recommended_card["metrics"]["winner"].is_null());
        assert!(recommended_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge benchmark"));
        assert!(recommended_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge_run_benchmark"));
        assert!(recommended_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge benchmark"));
        assert!(recommended_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge_run_benchmark"));

        // Running the benchmark persists latest_benchmark.json -> "ready"
        let report = crate::bridge::benchmark::run_beyond_paper_benchmark(
            &paths,
            crate::bridge::benchmark::BenchmarkConfig {
                top_k: 5,
                save_report: true,
                include_case_details: false,
            },
        )
        .unwrap();
        assert!(paths.evals.join("latest_benchmark.json").is_file());
        assert_eq!(report.architectures.len(), 8);
        assert_eq!(report.category_breakdown.len(), 7);
        assert_eq!(report.total_cases, 28);
        assert!(report.panyaforge_vs_hipporag_v2_gain.is_finite());

        let ready_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&ready_cards);
        let ready_card = ready_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("benchmark_baseline"))
            .expect("benchmark_baseline card must be present after benchmark run");
        assert_eq!(ready_card["status"].as_str(), Some("ready"));
        assert_eq!(ready_card["metrics"]["has_report"].as_bool(), Some(true));
        assert_eq!(
            ready_card["metrics"]["winner"].as_str(),
            Some(report.winner.as_str())
        );
        let overall = ready_card["metrics"]["panyaforge_overall"]
            .as_f64()
            .expect("panyaforge_overall must be numeric");
        assert!(overall.is_finite());
        let gain_vs_hybrid = ready_card["metrics"]["gain_vs_hybrid"]
            .as_f64()
            .expect("gain_vs_hybrid must be numeric");
        assert!((gain_vs_hybrid - report.panyaforge_vs_hybrid_gain).abs() < 1e-6);
        assert!(ready_card["what_en"]
            .as_str()
            .unwrap()
            .contains(&report.winner));
        assert!(ready_card["what_th"]
            .as_str()
            .unwrap()
            .contains(&report.winner));
        assert!(ready_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge bridge benchmark"));
        assert!(ready_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge_run_benchmark"));
    }

    #[test]
    fn test_governance_recommendations_includes_portable_sync_ready() {
        use crate::brain::blackboard::{post_blackboard, BlackboardKind, BlackboardPostRequest};
        use crate::brain::consolidate::{save_mined_skills, SkillPlaybook};
        use crate::brain::memory::remember;
        use crate::brain::types::{MemoryKind, RememberRequest};

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Empty store (0 memories, 0 blackboard entries, 0 skills) -> "recommended"
        let empty_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&empty_cards);
        let recommended_card = empty_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("portable_sync_ready"))
            .expect("portable_sync_ready card must be present on empty store");
        assert_eq!(recommended_card["status"].as_str(), Some("recommended"));
        assert_eq!(recommended_card["metrics"]["memories"].as_u64(), Some(0));
        assert_eq!(
            recommended_card["metrics"]["blackboard_entries"].as_u64(),
            Some(0)
        );
        assert_eq!(recommended_card["metrics"]["skills"].as_u64(), Some(0));
        assert_eq!(
            recommended_card["metrics"]["syncable_items"].as_u64(),
            Some(0)
        );
        assert!(recommended_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge brain sync-bundle"));
        assert!(recommended_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge_sync_bundle"));
        assert!(recommended_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge brain sync-bundle"));
        assert!(recommended_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge_sync_bundle"));

        // Seed 1 active memory, 1 blackboard entry, and 1 mined skill -> "ready"
        remember(
            &paths,
            RememberRequest {
                content: "Always export verifiable portable sync bundles before machine handover."
                    .to_string(),
                title: Some("Portable Sync Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["sync".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();
        post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("work".to_string()),
                agent: Some("claude".to_string()),
                kind: Some(BlackboardKind::Finding),
                title: "Sync checkpoint".to_string(),
                content: "Verified delta sync bundle schema across machines.".to_string(),
                tags: vec!["sync".to_string()],
                ttl_minutes: Some(60),
            },
        )
        .unwrap();
        save_mined_skills(
            &paths,
            &[SkillPlaybook {
                id: "skill-sync-1".to_string(),
                title: "Export Delta Sync Bundle".to_string(),
                scope: "work".to_string(),
                trigger_keywords: vec!["sync".to_string(), "bundle".to_string()],
                steps: vec!["Run panyaforge brain sync-bundle export".to_string()],
                pitfalls: vec!["Avoid merging bundles with invalid checksums".to_string()],
                evidence_memory_ids: vec![],
                confidence: 0.9,
                updated_at: "2026-12-26T20:00:00Z".to_string(),
                ..Default::default()
            }],
        )
        .unwrap();

        let ready_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&ready_cards);
        let ready_card = ready_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("portable_sync_ready"))
            .expect("portable_sync_ready card must be present on populated store");
        assert_eq!(ready_card["status"].as_str(), Some("ready"));
        assert_eq!(ready_card["metrics"]["memories"].as_u64(), Some(1));
        assert_eq!(
            ready_card["metrics"]["blackboard_entries"].as_u64(),
            Some(1)
        );
        assert_eq!(ready_card["metrics"]["skills"].as_u64(), Some(1));
        assert_eq!(ready_card["metrics"]["syncable_items"].as_u64(), Some(3));
        assert!(ready_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge brain sync-bundle"));
        assert!(ready_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge_sync_bundle"));
        assert!(ready_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge brain sync-bundle"));
        assert!(ready_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge_sync_bundle"));
    }

    #[test]
    fn test_governance_recommendations_includes_hallucination_guardrail() {
        use crate::brain::memory::remember;
        use crate::brain::types::{BrainChunk, BrainDocKind, MemoryKind, RememberRequest};

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Empty store (0 standing rules/decisions, 0 indexed chunks) -> "recommended"
        let empty_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&empty_cards);
        let recommended_card = empty_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("hallucination_guardrail"))
            .expect("hallucination_guardrail card must be present on empty store");
        assert_eq!(recommended_card["status"].as_str(), Some("recommended"));
        assert_eq!(
            recommended_card["metrics"]["standing_rules_count"].as_u64(),
            Some(0)
        );
        assert_eq!(
            recommended_card["metrics"]["indexed_chunks"].as_u64(),
            Some(0)
        );
        assert!(recommended_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge rag verify"));
        assert!(recommended_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge_verify_answer"));
        assert!(recommended_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge rag verify"));
        assert!(recommended_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge_verify_answer"));

        // Non-rule Semantic memory alone must keep status "recommended"
        remember(
            &paths,
            RememberRequest {
                content: "Meeting note about weekly sprint cadence.".to_string(),
                title: Some("Sprint Note".to_string()),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("work".to_string()),
                tags: vec!["notes".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();
        let semantic_only_cards = build_governance_recommendations(&paths);
        let semantic_only_card = semantic_only_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("hallucination_guardrail"))
            .expect("hallucination_guardrail card must remain present");
        assert_eq!(semantic_only_card["status"].as_str(), Some("recommended"));
        assert_eq!(
            semantic_only_card["metrics"]["standing_rules_count"].as_u64(),
            Some(0)
        );
        assert_eq!(
            semantic_only_card["metrics"]["indexed_chunks"].as_u64(),
            Some(0)
        );

        // Seed 1 active standing rule/decision -> "ready"
        remember(
            &paths,
            RememberRequest {
                content: "Always cite verified chunk IDs and obey standing rules before shipping."
                    .to_string(),
                title: Some("Citation Verification Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["standing_rule".to_string()],
                source_agent: Some("codex".to_string()),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let rule_ready_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&rule_ready_cards);
        let rule_ready_card = rule_ready_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("hallucination_guardrail"))
            .expect("hallucination_guardrail card must be present with standing rule");
        assert_eq!(rule_ready_card["status"].as_str(), Some("ready"));
        assert_eq!(
            rule_ready_card["metrics"]["standing_rules_count"].as_u64(),
            Some(1)
        );
        assert_eq!(
            rule_ready_card["metrics"]["indexed_chunks"].as_u64(),
            Some(0)
        );
        assert!(rule_ready_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge rag verify"));
        assert!(rule_ready_card["next_en"]
            .as_str()
            .unwrap()
            .contains("panyaforge_verify_answer"));
        assert!(rule_ready_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge rag verify"));
        assert!(rule_ready_card["next_th"]
            .as_str()
            .unwrap()
            .contains("panyaforge_verify_answer"));

        // Separate store with indexed brain chunks only (0 standing rules, 1 chunk) -> "ready"
        let chunk_dir = tempdir().unwrap();
        let chunk_paths = StorePaths::from_root(chunk_dir.path().to_path_buf());
        chunk_paths.ensure_dirs().unwrap();
        let text = "PanyaForge deterministic verification grounds claims in indexed chunks.";
        let chunk = BrainChunk {
            id: "chunk-guardrail-1".to_string(),
            doc_id: "doc-guardrail-1".to_string(),
            doc_title: "Guardrail Evidence".to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "work".to_string(),
            source: "local".to_string(),
            source_path: None,
            section: "Overview".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 10,
            char_start: 0,
            char_end: text.len(),
            tags: vec!["guardrail".to_string()],
            created_at: "2026-12-26T20:00:00Z".to_string(),
            content_hash: "hash-guardrail-1".to_string(),
        };
        let mut chunk_line = serde_json::to_string(&chunk).unwrap();
        chunk_line.push('\n');
        fs::write(chunk_paths.brain.join("chunks.jsonl"), chunk_line).unwrap();

        let chunk_ready_cards = build_governance_recommendations(&chunk_paths);
        assert_governance_cards_bilingual_and_clean(&chunk_ready_cards);
        let chunk_ready_card = chunk_ready_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("hallucination_guardrail"))
            .expect("hallucination_guardrail card must be present with indexed chunks");
        assert_eq!(chunk_ready_card["status"].as_str(), Some("ready"));
        assert_eq!(
            chunk_ready_card["metrics"]["standing_rules_count"].as_u64(),
            Some(0)
        );
        assert_eq!(
            chunk_ready_card["metrics"]["indexed_chunks"].as_u64(),
            Some(1)
        );
    }

    #[test]
    fn test_governance_recommendations_includes_knowledge_gap_audit() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Empty store must emit knowledge_gap_audit with bilingual CLI guidance
        let empty_cards = build_governance_recommendations(&paths);
        assert_governance_cards_bilingual_and_clean(&empty_cards);
        let empty_card = empty_cards
            .iter()
            .find(|c| c["id"].as_str() == Some("knowledge_gap_audit"))
            .expect("knowledge_gap_audit card must be present on empty store");
        let empty_high = empty_card["metrics"]["high_severity_count"]
            .as_u64()
            .expect("high_severity_count metric must be u64");
        assert!(empty_card["metrics"]["total_gaps"].as_u64().is_some());
        assert_eq!(
            empty_card["metrics"]["mined_workflows"].as_u64(),
            Some(0)
        );
        assert_eq!(
            empty_card["metrics"]["error_fix_patterns"].as_u64(),
            Some(0)
        );
        let expected_empty_status = if empty_high > 0 {
            "action_needed"
        } else {
            "recommended"
        };
        assert_eq!(empty_card["status"].as_str(), Some(expected_empty_status));
        for field in ["next_en", "next_th"] {
            let text = empty_card[field].as_str().unwrap();
            assert!(
                text.contains("panyaforge brain gaps"),
                "{field} must reference panyaforge brain gaps"
            );
            assert!(
                text.contains("panyaforge brain workflows"),
                "{field} must reference panyaforge brain workflows"
            );
        }

        // High-severity gaps > 0 -> "action_needed" (even when workflows exist and total_gaps <= 2)
        let action_card = build_knowledge_gap_audit_governance_card(2, 1, 3, 2);
        assert_governance_cards_bilingual_and_clean(std::slice::from_ref(&action_card));
        assert_eq!(action_card["id"].as_str(), Some("knowledge_gap_audit"));
        assert_eq!(action_card["status"].as_str(), Some("action_needed"));
        assert_eq!(action_card["metrics"]["total_gaps"].as_u64(), Some(2));
        assert_eq!(
            action_card["metrics"]["high_severity_count"].as_u64(),
            Some(1)
        );
        assert_eq!(action_card["metrics"]["mined_workflows"].as_u64(), Some(3));
        assert_eq!(
            action_card["metrics"]["error_fix_patterns"].as_u64(),
            Some(2)
        );
        for field in ["next_en", "next_th"] {
            let text = action_card[field].as_str().unwrap();
            assert!(text.contains("panyaforge brain gaps"));
            assert!(text.contains("panyaforge brain workflows"));
        }

        // 0 high-severity, total_gaps <= 2, and >= 1 mined workflow OR error-fix pattern -> "ready"
        let ready_workflow_card = build_knowledge_gap_audit_governance_card(2, 0, 1, 0);
        let ready_error_fix_card = build_knowledge_gap_audit_governance_card(0, 0, 0, 1);
        for card in [&ready_workflow_card, &ready_error_fix_card] {
            assert_governance_cards_bilingual_and_clean(std::slice::from_ref(card));
            assert_eq!(card["id"].as_str(), Some("knowledge_gap_audit"));
            assert_eq!(card["status"].as_str(), Some("ready"));
            for field in ["next_en", "next_th"] {
                let text = card[field].as_str().unwrap();
                assert!(text.contains("panyaforge brain gaps"));
                assert!(text.contains("panyaforge brain workflows"));
            }
        }
        assert_eq!(
            ready_workflow_card["metrics"]["total_gaps"].as_u64(),
            Some(2)
        );
        assert_eq!(
            ready_workflow_card["metrics"]["high_severity_count"].as_u64(),
            Some(0)
        );
        assert_eq!(
            ready_workflow_card["metrics"]["mined_workflows"].as_u64(),
            Some(1)
        );
        assert_eq!(
            ready_workflow_card["metrics"]["error_fix_patterns"].as_u64(),
            Some(0)
        );
        assert_eq!(
            ready_error_fix_card["metrics"]["error_fix_patterns"].as_u64(),
            Some(1)
        );

        // Recommended fallback cases:
        // (a) 0 high-severity, 0 workflows, 0 error-fix patterns
        // (b) 0 high-severity, total_gaps > 2 even when workflows and error-fix patterns exist
        let rec_empty_card = build_knowledge_gap_audit_governance_card(0, 0, 0, 0);
        let rec_many_gaps_card = build_knowledge_gap_audit_governance_card(3, 0, 2, 1);
        for card in [&rec_empty_card, &rec_many_gaps_card] {
            assert_governance_cards_bilingual_and_clean(std::slice::from_ref(card));
            assert_eq!(card["id"].as_str(), Some("knowledge_gap_audit"));
            assert_eq!(card["status"].as_str(), Some("recommended"));
            for field in ["next_en", "next_th"] {
                let text = card[field].as_str().unwrap();
                assert!(text.contains("panyaforge brain gaps"));
                assert!(text.contains("panyaforge brain workflows"));
            }
        }
        assert_eq!(
            rec_many_gaps_card["metrics"]["total_gaps"].as_u64(),
            Some(3)
        );
        assert_eq!(
            rec_many_gaps_card["metrics"]["mined_workflows"].as_u64(),
            Some(2)
        );
        assert_eq!(
            rec_many_gaps_card["metrics"]["error_fix_patterns"].as_u64(),
            Some(1)
        );
    }
}
