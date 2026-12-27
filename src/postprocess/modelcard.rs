use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

use crate::types::{EvalReport, FinetuneMethod, FinetuneParadigm};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointSummary {
    pub path: String,
    pub format: String,
    pub has_adapter_config: bool,
    pub has_tokenizer: bool,
    pub weight_files: usize,
    pub total_bytes: u64,
    pub base_model_hint: Option<String>,
    pub lora_r: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelCardInput {
    pub model_name: String,
    pub base_model: String,
    pub paradigm: FinetuneParadigm,
    pub method: FinetuneMethod,
    pub train_rows: usize,
    pub languages: Vec<String>,
    pub eval: Option<EvalReport>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BrainProvenanceMeta {
    pub brain_documents: usize,
    pub brain_chunks: usize,
    pub graph_entities: usize,
    pub graph_communities: usize,
    pub dataset_format: Option<String>,
    pub rag_eval_mrr: Option<f64>,
    pub rag_eval_faithfulness: Option<f64>,
}

impl BrainProvenanceMeta {
    fn has_non_zero_counts(&self) -> bool {
        self.brain_documents > 0
            || self.brain_chunks > 0
            || self.graph_entities > 0
            || self.graph_communities > 0
    }
}

/// Render a HuggingFace Hub-compatible `README.md` model card from structured inputs.
pub fn render_model_card(input: &ModelCardInput) -> String {
    generate_model_card(
        &input.model_name,
        &input.base_model,
        input.paradigm,
        input.method,
        input.train_rows,
        &input.languages,
        input.eval.as_ref(),
    )
}

/// Render a model card and, when `brain` has non-zero Second Brain / GraphRAG counts,
/// insert a bilingual provenance table right before the Limitations & Safety footer section.
pub fn render_model_card_with_brain(
    input: &ModelCardInput,
    brain: Option<&BrainProvenanceMeta>,
) -> String {
    let base = render_model_card(input);
    let Some(meta) = brain.filter(|m| m.has_non_zero_counts()) else {
        return base;
    };

    let section = render_brain_provenance_section(meta);
    const FOOTER_ANCHOR: &str = "\n## Limitations & Safety / ข้อจำกัดและความปลอดภัย\n";
    if let Some(pos) = base.rfind(FOOTER_ANCHOR) {
        let mut combined = String::with_capacity(base.len() + section.len());
        combined.push_str(&base[..=pos]);
        combined.push_str(&section);
        combined.push_str(&base[pos + 1..]);
        combined
    } else {
        let mut combined = String::with_capacity(base.len() + section.len() + 2);
        combined.push_str(&base);
        if !combined.ends_with('\n') {
            combined.push('\n');
        }
        if !combined.ends_with("\n\n") {
            combined.push('\n');
        }
        combined.push_str(&section);
        combined
    }
}

fn render_brain_provenance_section(meta: &BrainProvenanceMeta) -> String {
    let mut out = String::with_capacity(512);
    let _ = writeln!(
        out,
        "## Second Brain & GraphRAG Provenance / แหล่งข้อมูลสมองที่สองและกราฟความรู้\n"
    );
    let _ = writeln!(out, "| Field / รายการ | Value / ค่า |");
    let _ = writeln!(out, "| --- | --- |");
    let _ = writeln!(
        out,
        "| Brain Documents / เอกสารในสมองที่สอง | {} |",
        meta.brain_documents
    );
    let _ = writeln!(
        out,
        "| Brain Chunks / ชิ้นส่วนข้อความ | {} |",
        meta.brain_chunks
    );
    let _ = writeln!(
        out,
        "| Knowledge Graph Entities / เอนทิตีในกราฟความรู้ | {} |",
        meta.graph_entities
    );
    let _ = writeln!(
        out,
        "| Knowledge Graph Communities / กลุ่มชุมชนในกราฟความรู้ | {} |",
        meta.graph_communities
    );
    if let Some(fmt) = meta.dataset_format.as_deref() {
        let sanitized = escape_md_table_cell(fmt);
        if !sanitized.is_empty() {
            let _ = writeln!(out, "| Dataset Format / รูปแบบชุดข้อมูล | {sanitized} |");
        }
    }
    if let Some(mrr) = meta.rag_eval_mrr.filter(|v| v.is_finite()) {
        let clamped = mrr.clamp(0.0, 1.0);
        let _ = writeln!(
            out,
            "| RAG Eval MRR / ค่า MRR การประเมิน RAG | {clamped:.3} ({:.1}%) |",
            clamped * 100.0
        );
    }
    if let Some(faithfulness) = meta.rag_eval_faithfulness.filter(|v| v.is_finite()) {
        let clamped = faithfulness.clamp(0.0, 1.0);
        let _ = writeln!(
            out,
            "| RAG Eval Faithfulness / ความเที่ยงตรงต่อแหล่งอ้างอิง | {clamped:.3} ({:.1}%) |",
            clamped * 100.0
        );
    }
    let _ = writeln!(out);
    out
}

/// Generate a HuggingFace Hub-compatible `README.md` model card with YAML frontmatter,
/// bilingual EN/TH documentation, training/evaluation tables, and multi-engine inference snippets.
pub fn generate_model_card(
    model_name: &str,
    base_model: &str,
    paradigm: FinetuneParadigm,
    method: FinetuneMethod,
    train_rows: usize,
    languages: &[String],
    eval: Option<&EvalReport>,
) -> String {
    let norm_langs = normalize_languages(languages);
    let library_name = infer_library_name(base_model, method);
    let pipeline_tag = infer_pipeline_tag(paradigm);
    let is_adapter = !matches!(method, FinetuneMethod::Full);
    let clean_model_name = sanitize_inline_text(model_name);
    let clean_base_model = sanitize_inline_text(base_model);
    let display_model_name = if clean_model_name.is_empty() {
        "panyaforge-model".to_string()
    } else {
        clean_model_name
    };
    let display_base_model = if clean_base_model.is_empty() {
        "unknown".to_string()
    } else {
        clean_base_model.clone()
    };
    let model_code = md_code_span(&display_model_name);
    let base_code = md_code_span(&display_base_model);
    let slug = sanitize_slug(&display_model_name);
    let base_slug = sanitize_slug(&display_base_model);
    let model_arg = shell_arg(&display_model_name);
    let base_arg = shell_arg(&display_base_model);

    let mut tags = vec![
        "panyaforge".to_string(),
        paradigm.as_str().to_string(),
        method.as_str().to_string(),
        "fine-tuned".to_string(),
    ];
    if is_adapter {
        tags.push("peft".to_string());
    }

    let mut out = String::with_capacity(4096);

    // --- YAML Frontmatter ---
    let _ = writeln!(out, "---");
    if !clean_base_model.is_empty() {
        let _ = writeln!(out, "base_model: {}", yaml_value(&clean_base_model));
    }
    let _ = writeln!(out, "library_name: {}", yaml_value(library_name));
    let _ = writeln!(out, "pipeline_tag: {}", yaml_value(pipeline_tag));
    let _ = writeln!(out, "language:");
    for lang in &norm_langs {
        let _ = writeln!(out, "  - {}", yaml_value(lang));
    }
    let _ = writeln!(out, "tags:");
    for tag in &tags {
        let _ = writeln!(out, "  - {}", yaml_value(tag));
    }
    let _ = writeln!(out, "---\n");

    // --- Title & Overview (EN / TH) ---
    let _ = writeln!(out, "# {display_model_name}\n");
    let _ = writeln!(out, "## Overview / ภาพรวม\n");
    let _ = writeln!(
        out,
        "**EN:** {model_code} is a fine-tuned model built on {base_code} using **PanyaForge** with the `{}` paradigm and `{}` method across **{train_rows}** training examples.",
        paradigm.as_str(),
        method.as_str(),
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "**TH:** {model_code} เป็นโมเดลที่ปรับแต่งต่อยอดจาก {base_code} ด้วย **PanyaForge** โดยใช้รูปแบบ `{}` และวิธี `{}` บนข้อมูลฝึกสอนจำนวน **{train_rows}** รายการ\n",
        paradigm.as_str(),
        method.as_str(),
    );

    // --- Training Summary Table ---
    let _ = writeln!(out, "## Training Summary / สรุปการฝึกสอน\n");
    let _ = writeln!(out, "| Field / รายการ | Value / ค่า |");
    let _ = writeln!(out, "| --- | --- |");
    let _ = writeln!(
        out,
        "| Model Name / ชื่อโมเดล | {} |",
        md_table_code_span(&display_model_name)
    );
    let _ = writeln!(
        out,
        "| Base Model / โมเดลตั้งต้น | {} |",
        md_table_code_span(&display_base_model)
    );
    let _ = writeln!(
        out,
        "| Paradigm / รูปแบบการฝึก | {} |",
        md_table_code_span(paradigm.as_str())
    );
    let _ = writeln!(
        out,
        "| Method / วิธีปรับแต่ง | {} |",
        md_table_code_span(method.as_str())
    );
    let _ = writeln!(
        out,
        "| Pipeline Tag / ประเภทงาน | {} |",
        md_table_code_span(pipeline_tag)
    );
    let _ = writeln!(out, "| Training Rows / จำนวนข้อมูลฝึก | {train_rows} |");
    let _ = writeln!(
        out,
        "| Languages / ภาษา | {} |",
        escape_md_table_cell(&norm_langs.join(", "))
    );
    let _ = writeln!(
        out,
        "| Library / ไลบรารี | {} |",
        md_table_code_span(library_name)
    );
    let _ = writeln!(out);

    // --- Evaluation Results Table ---
    let _ = writeln!(out, "## Evaluation Results / ผลการประเมิน\n");
    if let Some(report) = eval {
        let _ = writeln!(
            out,
            "- **EN:** Evaluated on **{}** held-out examples.",
            report.total
        );
        let _ = writeln!(
            out,
            "- **TH:** ประเมินบนชุดทดสอบ **{}** รายการ",
            report.total
        );
        if !report.per_sample_diffs.is_empty() {
            let improved = report.per_sample_diffs.iter().filter(|d| d.improved).count();
            let _ = writeln!(
                out,
                "- **Improved samples / ตัวอย่างที่ดีขึ้น:** **{improved}/{}**",
                report.per_sample_diffs.len()
            );
        }
        let evaluated_at = sanitize_inline_text(&report.created_at);
        if !evaluated_at.is_empty() {
            let _ = writeln!(
                out,
                "- **Evaluated at / เวลาที่ประเมิน:** {}",
                md_code_span(&evaluated_at)
            );
        }
        let _ = writeln!(out);
        let _ = writeln!(out, "| Metric / ตัวชี้วัด | Base | Tuned | Delta (Δ) |");
        let _ = writeln!(out, "| --- | ---: | ---: | ---: |");
        write_eval_row(
            &mut out,
            "Exact Match",
            report.exact_match_base,
            report.exact_match_tuned,
        );
        write_eval_row(&mut out, "Token F1", report.f1_base, report.f1_tuned);
        write_eval_row(
            &mut out,
            "ROUGE-L",
            report.rouge_l_base,
            report.rouge_l_tuned,
        );
        write_eval_row(
            &mut out,
            "JSON Valid Rate",
            report.json_valid_rate_base,
            report.json_valid_rate_tuned,
        );
        write_eval_row(
            &mut out,
            "Refusal Rate (lower is usually better)",
            report.refusal_rate_base,
            report.refusal_rate_tuned,
        );
        let _ = writeln!(out);
    } else {
        let _ = writeln!(
            out,
            "- **EN:** Evaluation metrics have not been recorded yet. Run PanyaForge eval to compare Base vs Tuned outputs."
        );
        let _ = writeln!(
            out,
            "- **TH:** ยังไม่มีบันทึกผลการประเมิน สามารถรันคำสั่ง eval ของ PanyaForge เพื่อเปรียบเทียบผลระหว่าง Base และ Tuned\n"
        );
    }

    // --- Quick Inference Snippets ---
    let _ = writeln!(out, "## Quick Inference / ตัวอย่างการรันใช้งาน\n");
    if is_adapter {
        let _ = writeln!(
            out,
            "- **EN:** This checkpoint is a `{}` adapter for {base_code} (`pipeline_tag: {pipeline_tag}`). Replace `./{slug}` with your local adapter directory.",
            method.as_str()
        );
        let _ = writeln!(
            out,
            "- **TH:** เช็กพอยต์นี้เป็นอะแดปเตอร์แบบ `{}` สำหรับ {base_code} (`pipeline_tag: {pipeline_tag}`) ให้แทนที่ `./{slug}` ด้วยพาธโฟลเดอร์อะแดปเตอร์ในเครื่องของคุณ\n",
            method.as_str()
        );
    } else {
        let _ = writeln!(
            out,
            "- **EN:** This checkpoint is a full fine-tuned model (`pipeline_tag: {pipeline_tag}`). Replace {model_code} or `./{slug}-Q4_K_M.gguf` with your local checkpoint path."
        );
        let _ = writeln!(
            out,
            "- **TH:** เช็กพอยต์นี้เป็นโมเดลที่ปรับแต่งเต็มรูปแบบ (`pipeline_tag: {pipeline_tag}`) ให้แทนที่ {model_code} หรือ `./{slug}-Q4_K_M.gguf` ด้วยพาธโมเดลในเครื่องของคุณ\n"
        );
    }

    let _ = writeln!(out, "### 1. vLLM (NVIDIA / AMD GPU)\n");
    let _ = writeln!(out, "```bash");
    if is_adapter {
        let _ = writeln!(
            out,
            "vllm serve {base_arg} \\\n  --enable-lora \\\n  --lora-modules {slug}=./{slug} \\\n  --host 127.0.0.1 --port 8000"
        );
    } else {
        let _ = writeln!(
            out,
            "vllm serve {model_arg} \\\n  --served-model-name {slug} \\\n  --host 127.0.0.1 --port 8000"
        );
    }
    let _ = writeln!(out, "```\n");

    let _ = writeln!(out, "### 2. SGLang\n");
    let _ = writeln!(out, "```bash");
    if is_adapter {
        let _ = writeln!(
            out,
            "python3 -m sglang.launch_server \\\n  --model-path {base_arg} \\\n  --lora-paths {slug}=./{slug} \\\n  --host 127.0.0.1 --port 30000"
        );
    } else {
        let _ = writeln!(
            out,
            "python3 -m sglang.launch_server \\\n  --model-path {model_arg} \\\n  --served-model-name {slug} \\\n  --host 127.0.0.1 --port 30000"
        );
    }
    let _ = writeln!(out, "```\n");

    let _ = writeln!(out, "### 3. TensorRT-LLM (NVIDIA GPU)\n");
    let _ = writeln!(out, "```bash");
    if is_adapter {
        let _ = writeln!(
            out,
            "# Serve base model with dynamic LoRA (set lora_dir: [./{slug}] in extra-llm-api-options.yml)"
        );
        let _ = writeln!(
            out,
            "trtllm-serve serve {base_arg} \\\n  --backend pytorch \\\n  --extra_llm_api_options ./extra-llm-api-options.yml \\\n  --host 127.0.0.1 --port 8000"
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "# Or serve after merging the adapter into {model_arg}"
        );
        let _ = writeln!(
            out,
            "trtllm-serve serve {model_arg} \\\n  --backend pytorch \\\n  --host 127.0.0.1 --port 8000"
        );
    } else {
        let _ = writeln!(
            out,
            "trtllm-serve serve {model_arg} \\\n  --backend pytorch \\\n  --host 127.0.0.1 --port 8000"
        );
    }
    let _ = writeln!(out, "```\n");

    let _ = writeln!(out, "### 4. MLX (Apple Silicon)\n");
    let _ = writeln!(out, "```bash");
    if is_adapter {
        let _ = writeln!(out, "# OpenAI-compatible server with hot-loaded adapter");
        let _ = writeln!(
            out,
            "python3 -m mlx_lm server \\\n  --model {base_arg} \\\n  --adapter-path ./{slug} \\\n  --host 127.0.0.1 --port 8080"
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "# One-shot CLI generation");
        let _ = writeln!(
            out,
            "mlx_lm.generate \\\n  --model {base_arg} \\\n  --adapter-path ./{slug} \\\n  --prompt \"สวัสดี ช่วยสรุปงานวันนี้ให้หน่อย\""
        );
    } else {
        let _ = writeln!(out, "# OpenAI-compatible server");
        let _ = writeln!(
            out,
            "python3 -m mlx_lm server \\\n  --model {model_arg} \\\n  --host 127.0.0.1 --port 8080"
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "# One-shot CLI generation");
        let _ = writeln!(
            out,
            "mlx_lm.generate \\\n  --model {model_arg} \\\n  --prompt \"สวัสดี ช่วยสรุปงานวันนี้ให้หน่อย\""
        );
    }
    let _ = writeln!(out, "```\n");

    let _ = writeln!(out, "### 5. llama.cpp (GGUF)\n");
    let _ = writeln!(out, "```bash");
    if is_adapter {
        let _ = writeln!(
            out,
            "# Serve base GGUF with LoRA GGUF adapter (after convert_lora_to_gguf.py)"
        );
        let _ = writeln!(
            out,
            "llama-server \\\n  -m ./{base_slug}-Q4_K_M.gguf \\\n  --lora ./{slug}-lora.gguf \\\n  --host 127.0.0.1 --port 8080"
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "# Or serve a merged + quantized GGUF checkpoint");
        let _ = writeln!(
            out,
            "llama-server -m ./{slug}-Q4_K_M.gguf --host 127.0.0.1 --port 8080"
        );
    } else {
        let _ = writeln!(out, "# After converting/quantizing to GGUF");
        let _ = writeln!(
            out,
            "llama-server -m ./{slug}-Q4_K_M.gguf --host 127.0.0.1 --port 8080"
        );
    }
    let _ = writeln!(out, "```\n");

    let _ = writeln!(out, "### 6. Ollama\n");
    let _ = writeln!(out, "```bash");
    if is_adapter {
        let _ = writeln!(out, "# Create a Modelfile referencing base GGUF + adapter");
        let _ = writeln!(out, "cat <<'EOF' > Modelfile");
        let _ = writeln!(out, "FROM ./{base_slug}-Q4_K_M.gguf");
        let _ = writeln!(out, "ADAPTER ./{slug}");
        let _ = writeln!(out, "EOF");
    } else {
        let _ = writeln!(out, "# Create a Modelfile referencing the quantized GGUF");
        let _ = writeln!(out, "cat <<'EOF' > Modelfile");
        let _ = writeln!(out, "FROM ./{slug}-Q4_K_M.gguf");
        let _ = writeln!(out, "EOF");
    }
    let _ = writeln!(
        out,
        "ollama create {slug} -f Modelfile && ollama run {slug}"
    );
    let _ = writeln!(out, "```\n");

    // --- Limitations & Safety ---
    let _ = writeln!(out, "## Limitations & Safety / ข้อจำกัดและความปลอดภัย\n");
    let _ = writeln!(
        out,
        "- **EN:** This model inherits biases and limitations from {base_code} and its fine-tuning data. Outputs may contain hallucinations or outdated facts; always verify critical, legal, medical, financial, or security-sensitive responses before use."
    );
    let _ = writeln!(
        out,
        "- **TH:** โมเดลนี้อาจมีอคติและข้อจำกัดจาก {base_code} และชุดข้อมูลฝึกสอน คำตอบอาจคลาดเคลื่อนหรือไม่เป็นปัจจุบัน ควรตรวจสอบความถูกต้องก่อนนำไปใช้งานในงานสำคัญ เช่น กฎหมาย การแพทย์ การเงิน หรือความปลอดภัย"
    );
    let _ = writeln!(
        out,
        "- **Privacy / ความเป็นส่วนตัว:** Ensure datasets are scrubbed of PII, API keys, and credentials prior to training or publishing weights. (ควรลบข้อมูลส่วนบุคคล คีย์ API และรหัสผ่านออกจากชุดข้อมูลก่อนฝึกสอนหรือเผยแพร่โมเดล)"
    );

    out
}

/// Inspect a local model or adapter checkpoint directory and summarize its format,
/// files, total size, and metadata hints from `adapter_config.json` / `config.json`.
pub fn inspect_checkpoint_dir(dir: &Path) -> Result<CheckpointSummary> {
    if dir.as_os_str().is_empty() {
        bail!("Checkpoint path must not be empty");
    }
    if dir.as_os_str().to_string_lossy().contains('\0') {
        bail!("Checkpoint path must not contain null bytes");
    }
    let meta = fs::metadata(dir).map_err(|err| {
        anyhow!(
            "Checkpoint directory does not exist or cannot be accessed ({}): {err}",
            dir.display()
        )
    })?;
    if !meta.is_dir() {
        bail!("Checkpoint path is not a directory: {}", dir.display());
    }

    let mut has_adapter_config = false;
    let mut has_tokenizer = false;
    let mut weight_files: usize = 0;
    let mut total_bytes: u64 = 0;

    let mut safetensors_count: usize = 0;
    let mut gguf_count: usize = 0;
    let mut engine_count: usize = 0;
    let mut exl2_count: usize = 0;
    let mut has_exl2_measurement = false;
    let mut has_openvino_model = false;
    let mut onnx_count: usize = 0;
    let mut bin_count: usize = 0;

    let mut found_adapter_cfg: Option<PathBuf> = None;
    let mut found_model_cfg: Option<PathBuf> = None;

    for entry in WalkDir::new(dir).into_iter().filter_map(Result::ok) {
        if entry
            .path()
            .components()
            .any(|c| c.as_os_str() == ".git")
        {
            continue;
        }
        if !entry.file_type().is_file() {
            continue;
        }

        if let Ok(meta) = entry.metadata() {
            total_bytes = total_bytes.saturating_add(meta.len());
        }

        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_ascii_lowercase();
            match lower.as_str() {
                "adapter_config.json" => {
                    has_adapter_config = true;
                    if found_adapter_cfg.is_none() || path.parent() == Some(dir) {
                        found_adapter_cfg = Some(path.to_path_buf());
                    }
                }
                "config.json" => {
                    if found_model_cfg.is_none() || path.parent() == Some(dir) {
                        found_model_cfg = Some(path.to_path_buf());
                    }
                }
                "measurement.json" => {
                    has_exl2_measurement = true;
                }
                "openvino_model.xml" => {
                    has_openvino_model = true;
                }
                "tokenizer.json"
                | "tokenizer_config.json"
                | "tokenizer.model"
                | "spiece.model"
                | "vocab.json"
                | "sentencepiece.bpe.model" => {
                    has_tokenizer = true;
                }
                _ => {}
            }
        }

        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            match ext.to_ascii_lowercase().as_str() {
                "safetensors" => {
                    safetensors_count += 1;
                    weight_files += 1;
                }
                "gguf" => {
                    gguf_count += 1;
                    weight_files += 1;
                }
                "engine" => {
                    engine_count += 1;
                    weight_files += 1;
                }
                "exl2" => {
                    exl2_count += 1;
                    weight_files += 1;
                }
                "onnx" => {
                    onnx_count += 1;
                    weight_files += 1;
                }
                "bin" => {
                    bin_count += 1;
                    weight_files += 1;
                }
                _ => {}
            }
        }
    }

    let mut base_model_hint: Option<String> = None;
    let mut lora_r: Option<u64> = None;

    if let Some(cfg_path) = found_adapter_cfg.as_deref() {
        if let Some(json) = read_json_silent(cfg_path) {
            base_model_hint = extract_string_field(
                &json,
                &["base_model_name_or_path", "base_model", "model"],
            );
            lora_r = extract_lora_r(&json);
        }
    }

    if let Some(cfg_path) = found_model_cfg.as_deref() {
        if base_model_hint.is_none() || lora_r.is_none() {
            if let Some(json) = read_json_silent(cfg_path) {
                if base_model_hint.is_none() {
                    base_model_hint = extract_string_field(
                        &json,
                        &["_name_or_path", "base_model_name_or_path", "model_type"],
                    )
                    .or_else(|| {
                        json.get("architectures")
                            .and_then(Value::as_array)
                            .and_then(|arr| arr.first())
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                    });
                }
                if lora_r.is_none() {
                    lora_r = extract_lora_r(&json);
                }
            }
        }
    }

    let format = if gguf_count > 0 {
        "gguf"
    } else if engine_count > 0 {
        "tensorrt_llm"
    } else if has_exl2_measurement || exl2_count > 0 {
        "exl2"
    } else if has_openvino_model {
        "openvino"
    } else if onnx_count > 0 {
        "onnx"
    } else if has_adapter_config && safetensors_count > 0 {
        "peft_safetensors"
    } else if has_adapter_config && bin_count > 0 {
        "peft_bin"
    } else if has_adapter_config {
        "peft_adapter"
    } else if safetensors_count > 0 {
        "safetensors"
    } else if bin_count > 0 {
        "pytorch_bin"
    } else {
        "unknown"
    }
    .to_string();

    Ok(CheckpointSummary {
        path: dir.display().to_string(),
        format,
        has_adapter_config,
        has_tokenizer,
        weight_files,
        total_bytes,
        base_model_hint,
        lora_r,
    })
}

fn read_json_silent(path: &Path) -> Option<Value> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn extract_string_field(json: &Value, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(val) = json
            .get(*key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(val.to_string());
        }
    }
    None
}

fn extract_lora_r(json: &Value) -> Option<u64> {
    json.get("r")
        .and_then(Value::as_u64)
        .or_else(|| json.get("lora_r").and_then(Value::as_u64))
        .or_else(|| json.get("rank").and_then(Value::as_u64))
        .or_else(|| {
            json.get("lora_parameters")
                .and_then(|p| p.get("rank").or_else(|| p.get("r")))
                .and_then(Value::as_u64)
        })
}

fn normalize_languages(languages: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for lang in languages {
        let code = sanitize_inline_text(lang).to_ascii_lowercase();
        if !code.is_empty() && !out.contains(&code) {
            out.push(code);
        }
    }
    if out.is_empty() {
        out.push("th".to_string());
        out.push("en".to_string());
    }
    out
}

fn infer_library_name(base_model: &str, method: FinetuneMethod) -> &'static str {
    if base_model.to_ascii_lowercase().contains("mlx") {
        "mlx"
    } else {
        match method {
            FinetuneMethod::Lora | FinetuneMethod::Qlora | FinetuneMethod::Dora => "peft",
            FinetuneMethod::Full => "transformers",
        }
    }
}

fn infer_pipeline_tag(paradigm: FinetuneParadigm) -> &'static str {
    match paradigm {
        FinetuneParadigm::Embeddings => "feature-extraction",
        FinetuneParadigm::VisionOcr => "image-text-to-text",
        FinetuneParadigm::SpeechAsr => "automatic-speech-recognition",
        FinetuneParadigm::Router => "text-classification",
        FinetuneParadigm::SftChatml
        | FinetuneParadigm::SftSharegpt
        | FinetuneParadigm::SftAlpaca
        | FinetuneParadigm::SftCompletions
        | FinetuneParadigm::Dpo
        | FinetuneParadigm::Orpo
        | FinetuneParadigm::Simpo
        | FinetuneParadigm::Kto
        | FinetuneParadigm::Grpo
        | FinetuneParadigm::Cpt
        | FinetuneParadigm::ToolCalling => "text-generation",
    }
}

fn sanitize_inline_text(value: &str) -> String {
    value
        .chars()
        .filter_map(|ch| match ch {
            '\r' | '\n' | '\t' | '\u{2028}' | '\u{2029}' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn escape_md_table_cell(value: &str) -> String {
    let cleaned = sanitize_inline_text(value);
    let mut out = String::with_capacity(cleaned.len());
    let mut backslashes = 0usize;
    for ch in cleaned.chars() {
        match ch {
            '\\' => {
                out.push('\\');
                backslashes += 1;
            }
            '|' => {
                if backslashes.is_multiple_of(2) {
                    out.push('\\');
                } else {
                    // Keep an odd backslash count so GFM never splits the cell even after a literal `\`.
                    out.push_str("\\\\");
                }
                out.push('|');
                backslashes = 0;
            }
            _ => {
                out.push(ch);
                backslashes = 0;
            }
        }
    }
    out
}

fn wrap_code_span(content: &str) -> String {
    let mut max_ticks = 0usize;
    let mut cur_ticks = 0usize;
    for b in content.bytes() {
        if b == b'`' {
            cur_ticks += 1;
            if cur_ticks > max_ticks {
                max_ticks = cur_ticks;
            }
        } else {
            cur_ticks = 0;
        }
    }
    let fence = "`".repeat(max_ticks + 1);
    let needs_pad = content.starts_with('`')
        || content.ends_with('`')
        || (content.starts_with(' ')
            && content.ends_with(' ')
            && content.bytes().any(|b| b != b' '));
    if needs_pad {
        format!("{fence} {content} {fence}")
    } else {
        format!("{fence}{content}{fence}")
    }
}

fn md_code_span(value: &str) -> String {
    let cleaned = sanitize_inline_text(value);
    if cleaned.is_empty() {
        return "—".to_string();
    }
    wrap_code_span(&cleaned)
}

fn md_table_code_span(value: &str) -> String {
    let escaped = escape_md_table_cell(value);
    if escaped.is_empty() {
        return "—".to_string();
    }
    wrap_code_span(&escaped)
}

fn yaml_value(value: &str) -> String {
    let trimmed = sanitize_inline_text(value);
    let lower = trimmed.to_ascii_lowercase();
    let is_plain_safe = !trimmed.is_empty()
        && trimmed.bytes().any(|b| b.is_ascii_alphabetic())
        && trimmed.parse::<f64>().is_err()
        && !matches!(
            lower.as_str(),
            "true" | "false" | "null" | "yes" | "no" | "on" | "off" | "y" | "n" | "~"
        )
        && !trimmed.starts_with('-')
        && !trimmed.starts_with('.')
        && !lower.starts_with("0x")
        && !lower.starts_with("0o")
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/'));

    if is_plain_safe {
        trimmed
    } else {
        let escaped = trimmed.replace('\\', "\\\\").replace('"', "\\\"");
        format!("\"{escaped}\"")
    }
}

fn sanitize_slug(name: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !slug.is_empty() {
            slug.push('-');
            last_dash = true;
        }
    }
    let trimmed = slug.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "panyaforge-model".to_string()
    } else {
        trimmed
    }
}

fn shell_arg(value: &str) -> String {
    let cleaned = sanitize_inline_text(value);
    let is_plain_safe = !cleaned.is_empty()
        && cleaned.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'/' | b'_' | b'.' | b'-' | b':' | b'@' | b'+')
        });
    if is_plain_safe {
        cleaned
    } else {
        format!("'{}'", cleaned.replace('\'', "'\"'\"'"))
    }
}

fn write_eval_row(out: &mut String, label: &str, base: f64, tuned: f64) {
    let _ = writeln!(
        out,
        "| {} | {} | {} | {} |",
        escape_md_table_cell(label),
        fmt_pct(base),
        fmt_pct(tuned),
        fmt_delta_pct(base, tuned),
    );
}

fn fmt_pct(v: f64) -> String {
    if !v.is_finite() {
        return "N/A".to_string();
    }
    format!("{:.1}%", v * 100.0)
}

fn fmt_delta_pct(base: f64, tuned: f64) -> String {
    if !base.is_finite() || !tuned.is_finite() {
        return "N/A".to_string();
    }
    let diff = (tuned - base) * 100.0;
    if diff.abs() < 0.05 {
        "0.0%".to_string()
    } else {
        format!("{diff:+.1}%")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::EvalSampleDiff;
    use tempfile::tempdir;

    #[test]
    fn test_generate_model_card_frontmatter_and_inference_snippets() {
        let card = generate_model_card(
            "panyaforge/thai-coder-7b-qlora",
            "Qwen/Qwen2.5-7B-Instruct",
            FinetuneParadigm::SftChatml,
            FinetuneMethod::Qlora,
            1_250,
            &["th".to_string(), "en".to_string()],
            None,
        );

        assert!(card.starts_with("---\n"));
        assert!(card.contains("base_model: Qwen/Qwen2.5-7B-Instruct\n"));
        assert!(card.contains("library_name: peft\n"));
        assert!(card.contains("pipeline_tag: text-generation\n"));
        assert!(card.contains("language:\n  - th\n  - en\n"));
        assert!(card.contains("tags:\n  - panyaforge\n  - sft_chatml\n  - qlora\n"));

        // Bilingual sections
        assert!(card.contains("## Overview / ภาพรวม"));
        assert!(card.contains("## Training Summary / สรุปการฝึกสอน"));
        assert!(card.contains("| Training Rows / จำนวนข้อมูลฝึก | 1250 |"));
        assert!(card.contains("## Evaluation Results / ผลการประเมิน"));
        assert!(card.contains("## Limitations & Safety / ข้อจำกัดและความปลอดภัย"));

        // All 6 inference engines
        assert!(card.contains("vllm serve Qwen/Qwen2.5-7B-Instruct"));
        assert!(card.contains("--enable-lora"));
        assert!(card.contains("--lora-modules panyaforge-thai-coder-7b-qlora=./panyaforge-thai-coder-7b-qlora"));
        assert!(card.contains("python3 -m sglang.launch_server"));
        assert!(card.contains("--lora-paths panyaforge-thai-coder-7b-qlora=./panyaforge-thai-coder-7b-qlora"));
        assert!(card.contains("trtllm-serve serve panyaforge/thai-coder-7b-qlora"));
        assert!(card.contains("python3 -m mlx_lm server"));
        assert!(card.contains("mlx_lm.generate"));
        assert!(card.contains("llama-server"));
        assert!(card.contains("ollama create"));
        assert!(card.contains("ollama run"));
    }

    #[test]
    fn test_generate_model_card_adapter_vs_full_inference_snippets() {
        let model_name = "panyaforge/thai-instruct-7b";
        let base_model = "Qwen/Qwen2.5-7B-Instruct";

        for method in [
            FinetuneMethod::Lora,
            FinetuneMethod::Qlora,
            FinetuneMethod::Dora,
        ] {
            let card = generate_model_card(
                model_name,
                base_model,
                FinetuneParadigm::SftChatml,
                method,
                800,
                &["th".to_string()],
                None,
            );

            // vLLM adapter serving
            assert!(card.contains("vllm serve Qwen/Qwen2.5-7B-Instruct"));
            assert!(card.contains("--enable-lora"));
            assert!(card.contains(
                "--lora-modules panyaforge-thai-instruct-7b=./panyaforge-thai-instruct-7b"
            ));
            assert!(!card.contains("--served-model-name panyaforge-thai-instruct-7b"));

            // SGLang adapter serving
            assert!(card.contains("python3 -m sglang.launch_server"));
            assert!(card.contains("--model-path Qwen/Qwen2.5-7B-Instruct"));
            assert!(card.contains(
                "--lora-paths panyaforge-thai-instruct-7b=./panyaforge-thai-instruct-7b"
            ));

            // TensorRT-LLM dynamic LoRA + merged fallback
            assert!(card.contains("trtllm-serve serve Qwen/Qwen2.5-7B-Instruct"));
            assert!(card.contains("--extra_llm_api_options ./extra-llm-api-options.yml"));
            assert!(card.contains("trtllm-serve serve panyaforge/thai-instruct-7b"));

            // MLX server + CLI with adapter
            assert!(card.contains("python3 -m mlx_lm server"));
            assert!(card.contains("--model Qwen/Qwen2.5-7B-Instruct"));
            assert!(card.contains("--adapter-path ./panyaforge-thai-instruct-7b"));

            // llama.cpp LoRA runtime attach
            assert!(card.contains("-m ./qwen-qwen2.5-7b-instruct-Q4_K_M.gguf"));
            assert!(card.contains("--lora ./panyaforge-thai-instruct-7b-lora.gguf"));

            // Ollama Modelfile with ADAPTER
            assert!(card.contains("FROM ./qwen-qwen2.5-7b-instruct-Q4_K_M.gguf"));
            assert!(card.contains("ADAPTER ./panyaforge-thai-instruct-7b"));
            assert!(card.contains(
                "ollama create panyaforge-thai-instruct-7b -f Modelfile && ollama run panyaforge-thai-instruct-7b"
            ));
        }

        let full_card = generate_model_card(
            model_name,
            base_model,
            FinetuneParadigm::SftChatml,
            FinetuneMethod::Full,
            800,
            &["th".to_string()],
            None,
        );

        // vLLM full serving
        assert!(full_card.contains("vllm serve panyaforge/thai-instruct-7b"));
        assert!(full_card.contains("--served-model-name panyaforge-thai-instruct-7b"));
        assert!(!full_card.contains("--enable-lora"));
        assert!(!full_card.contains("--lora-modules"));

        // SGLang full serving
        assert!(full_card.contains("python3 -m sglang.launch_server"));
        assert!(full_card.contains("--model-path panyaforge/thai-instruct-7b"));
        assert!(!full_card.contains("--lora-paths"));

        // TensorRT-LLM full serving
        assert!(full_card.contains("trtllm-serve serve panyaforge/thai-instruct-7b"));
        assert!(!full_card.contains("--extra_llm_api_options"));

        // MLX full serving
        assert!(full_card.contains("python3 -m mlx_lm server"));
        assert!(full_card.contains("--model panyaforge/thai-instruct-7b"));
        assert!(!full_card.contains("--adapter-path"));

        // llama.cpp full serving
        assert!(full_card.contains(
            "llama-server -m ./panyaforge-thai-instruct-7b-Q4_K_M.gguf --host 127.0.0.1 --port 8080"
        ));
        assert!(!full_card.contains("--lora "));

        // Ollama full serving
        assert!(full_card.contains("FROM ./panyaforge-thai-instruct-7b-Q4_K_M.gguf"));
        assert!(!full_card.contains("ADAPTER ./"));
        assert!(full_card.contains(
            "ollama create panyaforge-thai-instruct-7b -f Modelfile && ollama run panyaforge-thai-instruct-7b"
        ));
    }

    #[test]
    fn test_generate_model_card_with_eval_report_delta_table() {
        let report = EvalReport {
            total: 40,
            exact_match_base: 0.30,
            exact_match_tuned: 0.55,
            f1_base: 0.62,
            f1_tuned: 0.78,
            rouge_l_base: 0.50,
            rouge_l_tuned: 0.65,
            json_valid_rate_base: 0.80,
            json_valid_rate_tuned: 0.95,
            refusal_rate_base: 0.10,
            refusal_rate_tuned: 0.05,
            per_sample_diffs: vec![
                EvalSampleDiff {
                    prompt_preview: "สรุปโค้ด".to_string(),
                    f1_base: 0.5,
                    f1_tuned: 0.8,
                    rouge_l_base: 0.4,
                    rouge_l_tuned: 0.7,
                    improved: true,
                },
                EvalSampleDiff {
                    prompt_preview: "แปลง JSON".to_string(),
                    f1_base: 0.7,
                    f1_tuned: 0.7,
                    rouge_l_base: 0.6,
                    rouge_l_tuned: 0.6,
                    improved: false,
                },
            ],
            created_at: "2026-12-26T05:00:00Z".to_string(),
        };

        let card = generate_model_card(
            "panyaforge/typhoon-dpo",
            "scb10x/llama3.1-typhoon2-8b-instruct",
            FinetuneParadigm::Dpo,
            FinetuneMethod::Full,
            500,
            &[],
            Some(&report),
        );

        assert!(card.contains("library_name: transformers\n"));
        assert!(card.contains("language:\n  - th\n  - en\n"));
        assert!(card.contains("| Exact Match | 30.0% | 55.0% | +25.0% |"));
        assert!(card.contains("| Token F1 | 62.0% | 78.0% | +16.0% |"));
        assert!(card.contains("| ROUGE-L | 50.0% | 65.0% | +15.0% |"));
        assert!(card.contains("| JSON Valid Rate | 80.0% | 95.0% | +15.0% |"));
        assert!(card.contains("| Refusal Rate (lower is usually better) | 10.0% | 5.0% | -5.0% |"));
        assert!(card.contains("**1/2**"));
    }

    #[test]
    fn test_yaml_value_escapes_special_characters() {
        assert_eq!(yaml_value("Qwen/Qwen2.5-7B-Instruct"), "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(yaml_value("my model: v1"), "\"my model: v1\"");
        assert_eq!(yaml_value("true"), "\"true\"");
        assert_eq!(yaml_value("1234"), "\"1234\"");
        assert_eq!(yaml_value("org/model | v1"), "\"org/model | v1\"");
        assert_eq!(yaml_value("1e5"), "\"1e5\"");
        assert_eq!(yaml_value("line1\nline2"), "\"line1 line2\"");
    }

    #[test]
    fn test_generate_model_card_pipeline_tags_and_pipe_escaping() {
        let cases = [
            (FinetuneParadigm::VisionOcr, "image-text-to-text"),
            (FinetuneParadigm::SpeechAsr, "automatic-speech-recognition"),
            (FinetuneParadigm::Embeddings, "feature-extraction"),
            (FinetuneParadigm::Router, "text-classification"),
            (FinetuneParadigm::SftChatml, "text-generation"),
        ];

        for (paradigm, expected_tag) in cases {
            let card = generate_model_card(
                "panyaforge/test-model",
                "Qwen/Qwen2.5-7B-Instruct",
                paradigm,
                FinetuneMethod::Lora,
                320,
                &["th".to_string(), "en".to_string()],
                None,
            );

            // Valid YAML frontmatter delimited by `---`
            assert!(card.starts_with("---\n"));
            let frontmatter = card
                .strip_prefix("---\n")
                .and_then(|rest| rest.split("\n---\n").next())
                .expect("frontmatter must be closed with `---`");
            let expected_line = format!("pipeline_tag: {expected_tag}");
            assert!(
                frontmatter
                    .lines()
                    .any(|line| line == expected_line.as_str()),
                "expected pipeline_tag `{expected_tag}` for {paradigm:?}, got:\n{frontmatter}"
            );
            assert!(card.contains(&format!(
                "| Pipeline Tag / ประเภทงาน | `{expected_tag}` |"
            )));
        }

        // Pipe-escaping in model name, base model, and languages inside Markdown tables
        let card = generate_model_card(
            "my-org/thai-llm | v2 | prod",
            "Qwen/Qwen2.5 | 7B",
            FinetuneParadigm::SftChatml,
            FinetuneMethod::Qlora,
            640,
            &["th".to_string(), "en|custom".to_string()],
            None,
        );

        assert!(card.contains("base_model: \"Qwen/Qwen2.5 | 7B\"\n"));
        assert!(card.contains("  - \"en|custom\"\n"));
        assert!(card.contains("| Model Name / ชื่อโมเดล | `my-org/thai-llm \\| v2 \\| prod` |"));
        assert!(card.contains("| Base Model / โมเดลตั้งต้น | `Qwen/Qwen2.5 \\| 7B` |"));
        assert!(card.contains("| Languages / ภาษา | th, en\\|custom |"));

        // Every Markdown table row must have balanced unescaped pipes (3 for a 2-column table)
        let count_unescaped_pipes = |line: &str| -> usize {
            let mut count = 0usize;
            let mut escaped = false;
            for ch in line.chars() {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '|' {
                    count += 1;
                }
            }
            count
        };

        let table_rows: Vec<&str> = card
            .lines()
            .filter(|line| line.starts_with('|') && line.ends_with('|'))
            .collect();
        assert!(!table_rows.is_empty());
        for row in table_rows {
            assert_eq!(
                count_unescaped_pipes(row),
                3,
                "unbalanced pipe count in table row: {row}"
            );
        }

        // Code fences must be balanced
        let fence_count = card
            .lines()
            .filter(|line| line.starts_with("```"))
            .count();
        assert_eq!(fence_count % 2, 0, "unbalanced markdown code fences");
    }

    #[test]
    fn test_generate_model_card_neutralizes_yaml_injection_and_control_chars() {
        let card = generate_model_card(
            "foo\n---\nevil: true\r\n",
            "org/model: \"quoted\" | test",
            FinetuneParadigm::SftChatml,
            FinetuneMethod::Qlora,
            100,
            &[
                "th\n---\nevil: true\x00".to_string(),
                "ไทย \"คำพูด\"\nรุ่นใหม่\x07\x1b".to_string(),
            ],
            None,
        );

        let lines: Vec<&str> = card.lines().collect();
        let delimiter_indices: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(idx, line)| (line.trim() == "---").then_some(idx))
            .collect();
        assert_eq!(
            delimiter_indices.len(),
            2,
            "expected exactly one opening and one closing `---` delimiter, got {delimiter_indices:?}"
        );
        assert_eq!(delimiter_indices[0], 0);
        assert!(delimiter_indices[1] > 1);
        assert_eq!(lines[delimiter_indices[0]], "---");
        assert_eq!(lines[delimiter_indices[1]], "---");

        let frontmatter = &lines[1..delimiter_indices[1]];
        assert!(
            frontmatter
                .iter()
                .all(|line| !line.trim_start().starts_with("evil:")),
            "frontmatter must not contain injected top-level `evil:` keys:\n{}",
            frontmatter.join("\n")
        );
        assert!(frontmatter.contains(&"base_model: \"org/model: \\\"quoted\\\" | test\""));
        assert!(frontmatter.contains(&"  - \"th --- evil: true\""));
        assert!(frontmatter.contains(&"  - \"ไทย \\\"คำพูด\\\" รุ่นใหม่\""));
        assert!(
            !card.chars().any(|ch| ch.is_control() && ch != '\n'),
            "generated model card must strip CR/NUL/control characters"
        );
        assert!(card.contains("# foo --- evil: true\n"));

        // Also verify Thai quotes, CRLF newlines, and control chars inside model_name and base_model
        let thai_card = generate_model_card(
            "โมเดล \"ปัญญา\"\n---\nevil: true\x00",
            "องค์กร/ฐาน \"ไทย\"\r\n---\nevil: true\x1b",
            FinetuneParadigm::SftChatml,
            FinetuneMethod::Full,
            50,
            &["th".to_string()],
            None,
        );

        let thai_lines: Vec<&str> = thai_card.lines().collect();
        let thai_delimiters: Vec<usize> = thai_lines
            .iter()
            .enumerate()
            .filter_map(|(idx, line)| (line.trim() == "---").then_some(idx))
            .collect();
        assert_eq!(thai_delimiters.len(), 2);
        assert_eq!(thai_delimiters[0], 0);
        assert!(thai_delimiters[1] > 1);
        assert_eq!(thai_lines[thai_delimiters[0]], "---");
        assert_eq!(thai_lines[thai_delimiters[1]], "---");

        let thai_frontmatter = &thai_lines[1..thai_delimiters[1]];
        assert!(thai_frontmatter
            .iter()
            .all(|line| !line.trim_start().starts_with("evil:")));
        assert!(thai_frontmatter
            .contains(&"base_model: \"องค์กร/ฐาน \\\"ไทย\\\"  --- evil: true\""));
        assert!(!thai_card.chars().any(|ch| ch.is_control() && ch != '\n'));
    }

    #[test]
    fn test_inspect_checkpoint_dir_with_mock_adapter_config() {
        let dir = tempdir().expect("create temp dir");
        fs::write(
            dir.path().join("adapter_config.json"),
            r#"{
                "peft_type": "LORA",
                "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
                "r": 16,
                "lora_alpha": 32
            }"#,
        )
        .unwrap();
        fs::write(dir.path().join("adapter_model.safetensors"), vec![0u8; 1024]).unwrap();
        fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();

        let summary = inspect_checkpoint_dir(dir.path()).expect("inspect adapter dir");
        assert_eq!(summary.format, "peft_safetensors");
        assert!(summary.has_adapter_config);
        assert!(summary.has_tokenizer);
        assert_eq!(summary.weight_files, 1);
        assert!(summary.total_bytes >= 1024);
        assert_eq!(
            summary.base_model_hint.as_deref(),
            Some("Qwen/Qwen2.5-7B-Instruct")
        );
        assert_eq!(summary.lora_r, Some(16));
    }

    #[test]
    fn test_inspect_checkpoint_dir_gguf_and_config_fallback() {
        let dir = tempdir().expect("create temp dir");
        fs::write(
            dir.path().join("config.json"),
            r#"{"_name_or_path": "scb10x/llama3.1-typhoon2-8b-instruct", "model_type": "llama"}"#,
        )
        .unwrap();
        fs::write(dir.path().join("model-q4_k_m.gguf"), vec![1u8; 2048]).unwrap();

        let summary = inspect_checkpoint_dir(dir.path()).expect("inspect gguf dir");
        assert_eq!(summary.format, "gguf");
        assert!(!summary.has_adapter_config);
        assert!(!summary.has_tokenizer);
        assert_eq!(summary.weight_files, 1);
        assert!(summary.total_bytes >= 2048);
        assert_eq!(
            summary.base_model_hint.as_deref(),
            Some("scb10x/llama3.1-typhoon2-8b-instruct")
        );
        assert_eq!(summary.lora_r, None);
    }

    #[test]
    fn test_inspect_checkpoint_dir_missing_path_fails() {
        let dir = tempdir().expect("create temp dir");
        let missing = dir.path().join("does-not-exist");
        assert!(inspect_checkpoint_dir(&missing).is_err());
    }

    #[test]
    fn test_inspect_checkpoint_dir_exl2_measurement_and_extension() {
        // EXL2 via measurement.json alongside safetensors weights
        let meas_dir = tempdir().expect("create exl2 measurement dir");
        fs::write(meas_dir.path().join("measurement.json"), "{}").unwrap();
        fs::write(meas_dir.path().join("output.safetensors"), [0u8; 512]).unwrap();
        fs::write(
            meas_dir.path().join("config.json"),
            r#"{"_name_or_path": "Qwen/Qwen2.5-14B-Instruct"}"#,
        )
        .unwrap();
        fs::write(meas_dir.path().join("tokenizer.json"), "{}").unwrap();

        let meas_summary = inspect_checkpoint_dir(meas_dir.path()).expect("inspect exl2 dir");
        assert_eq!(meas_summary.format, "exl2");
        assert!(!meas_summary.has_adapter_config);
        assert!(meas_summary.has_tokenizer);
        assert_eq!(meas_summary.weight_files, 1);
        assert!(meas_summary.total_bytes >= 512);
        assert_eq!(
            meas_summary.base_model_hint.as_deref(),
            Some("Qwen/Qwen2.5-14B-Instruct")
        );

        // EXL2 via .exl2 file extension
        let ext_dir = tempdir().expect("create exl2 ext dir");
        fs::write(ext_dir.path().join("model-4.5bpw.exl2"), [1u8; 256]).unwrap();

        let ext_summary = inspect_checkpoint_dir(ext_dir.path()).expect("inspect .exl2 dir");
        assert_eq!(ext_summary.format, "exl2");
        assert_eq!(ext_summary.weight_files, 1);
        assert!(ext_summary.total_bytes >= 256);
    }

    #[test]
    fn test_inspect_checkpoint_dir_openvino() {
        let dir = tempdir().expect("create openvino dir");
        fs::write(dir.path().join("openvino_model.xml"), "<net/>").unwrap();
        fs::write(dir.path().join("openvino_model.bin"), [2u8; 1024]).unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"_name_or_path": "Qwen/Qwen2.5-7B-Instruct-int4-ov"}"#,
        )
        .unwrap();
        fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();

        let summary = inspect_checkpoint_dir(dir.path()).expect("inspect openvino dir");
        assert_eq!(summary.format, "openvino");
        assert!(!summary.has_adapter_config);
        assert!(summary.has_tokenizer);
        assert_eq!(summary.weight_files, 1);
        assert!(summary.total_bytes >= 1024);
        assert_eq!(
            summary.base_model_hint.as_deref(),
            Some("Qwen/Qwen2.5-7B-Instruct-int4-ov")
        );
    }

    #[test]
    fn test_inspect_checkpoint_dir_rejects_non_directory_empty_and_null_bytes() {
        let dir = tempdir().expect("create temp dir");
        let file_path = dir.path().join("weights.safetensors");
        fs::write(&file_path, b"not-a-dir").unwrap();

        let file_err = inspect_checkpoint_dir(&file_path)
            .expect_err("regular file must be rejected")
            .to_string();
        assert!(file_err.contains("not a directory"));

        let null_err = inspect_checkpoint_dir(Path::new("/tmp/checkpoint\0bad"))
            .expect_err("null byte path must be rejected")
            .to_string();
        assert!(null_err.contains("null"));

        assert!(inspect_checkpoint_dir(Path::new("")).is_err());
    }

    #[test]
    fn test_render_model_card_with_brain_none_and_zero_counts_match_base() {
        let input = ModelCardInput {
            model_name: "panyaforge/thai-brain-7b".to_string(),
            base_model: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            paradigm: FinetuneParadigm::SftChatml,
            method: FinetuneMethod::Qlora,
            train_rows: 1_024,
            languages: vec!["th".to_string(), "en".to_string()],
            eval: None,
        };

        let base = render_model_card(&input);
        assert_eq!(
            base,
            generate_model_card(
                &input.model_name,
                &input.base_model,
                input.paradigm,
                input.method,
                input.train_rows,
                &input.languages,
                input.eval.as_ref(),
            )
        );
        assert_eq!(render_model_card_with_brain(&input, None), base);

        let empty_meta = BrainProvenanceMeta::default();
        assert_eq!(
            render_model_card_with_brain(&input, Some(&empty_meta)),
            base
        );

        let zero_counts_with_opts = BrainProvenanceMeta {
            dataset_format: Some("rag_sft".to_string()),
            rag_eval_mrr: Some(0.85),
            rag_eval_faithfulness: Some(0.90),
            ..BrainProvenanceMeta::default()
        };
        assert_eq!(
            render_model_card_with_brain(&input, Some(&zero_counts_with_opts)),
            base
        );
        assert!(!base.contains("## Second Brain & GraphRAG Provenance"));
    }

    #[test]
    fn test_render_model_card_with_brain_populated_table_and_sanitization() {
        let input = ModelCardInput {
            model_name: "panyaforge/thai-graphrag-7b".to_string(),
            base_model: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            paradigm: FinetuneParadigm::SftChatml,
            method: FinetuneMethod::Lora,
            train_rows: 2_048,
            languages: vec!["th".to_string(), "en".to_string()],
            eval: None,
        };

        let meta = BrainProvenanceMeta {
            brain_documents: 42,
            brain_chunks: 512,
            graph_entities: 128,
            graph_communities: 9,
            dataset_format: Some("rag_sft | ภาษาไทย\n| injected | row |\r\x00".to_string()),
            rag_eval_mrr: Some(1.25),
            rag_eval_faithfulness: Some(-0.15),
        };

        let card = render_model_card_with_brain(&input, Some(&meta));
        let heading =
            "## Second Brain & GraphRAG Provenance / แหล่งข้อมูลสมองที่สองและกราฟความรู้";
        let footer = "## Limitations & Safety / ข้อจำกัดและความปลอดภัย";

        let prov_idx = card
            .find(heading)
            .expect("provenance section must be inserted");
        let footer_idx = card.find(footer).expect("footer section must remain");
        assert!(
            prov_idx < footer_idx,
            "provenance section must appear before the Limitations & Safety footer"
        );

        assert!(card.contains("| Brain Documents / เอกสารในสมองที่สอง | 42 |"));
        assert!(card.contains("| Brain Chunks / ชิ้นส่วนข้อความ | 512 |"));
        assert!(card.contains("| Knowledge Graph Entities / เอนทิตีในกราฟความรู้ | 128 |"));
        assert!(card.contains("| Knowledge Graph Communities / กลุ่มชุมชนในกราฟความรู้ | 9 |"));
        assert!(card.contains(
            "| Dataset Format / รูปแบบชุดข้อมูล | rag_sft \\| ภาษาไทย \\| injected \\| row \\| |"
        ));
        assert!(card.contains("| RAG Eval MRR / ค่า MRR การประเมิน RAG | 1.000 (100.0%) |"));
        assert!(card.contains(
            "| RAG Eval Faithfulness / ความเที่ยงตรงต่อแหล่งอ้างอิง | 0.000 (0.0%) |"
        ));
        assert!(
            !card.chars().any(|ch| ch.is_control() && ch != '\n'),
            "card must strip control characters"
        );

        // Verify balanced table pipes across all 2-column table rows
        let count_unescaped_pipes = |line: &str| -> usize {
            let mut count = 0usize;
            let mut escaped = false;
            for ch in line.chars() {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '|' {
                    count += 1;
                }
            }
            count
        };
        for row in card
            .lines()
            .filter(|line| line.starts_with('|') && line.ends_with('|'))
        {
            assert_eq!(
                count_unescaped_pipes(row),
                3,
                "unbalanced pipe count in table row: {row}"
            );
        }

        // Verify in-range finite metrics and omission of non-finite metrics
        let finite_meta = BrainProvenanceMeta {
            brain_documents: 10,
            brain_chunks: 80,
            graph_entities: 25,
            graph_communities: 3,
            dataset_format: Some("   \n\t ".to_string()),
            rag_eval_mrr: Some(0.875),
            rag_eval_faithfulness: Some(0.92),
        };
        let finite_card = render_model_card_with_brain(&input, Some(&finite_meta));
        assert!(!finite_card.contains("| Dataset Format / รูปแบบชุดข้อมูล |"));
        assert!(finite_card.contains("| RAG Eval MRR / ค่า MRR การประเมิน RAG | 0.875 (87.5%) |"));
        assert!(finite_card.contains(
            "| RAG Eval Faithfulness / ความเที่ยงตรงต่อแหล่งอ้างอิง | 0.920 (92.0%) |"
        ));

        let non_finite_meta = BrainProvenanceMeta {
            brain_documents: 1,
            brain_chunks: 0,
            graph_entities: 0,
            graph_communities: 0,
            dataset_format: None,
            rag_eval_mrr: Some(f64::NAN),
            rag_eval_faithfulness: Some(f64::INFINITY),
        };
        let non_finite_card = render_model_card_with_brain(&input, Some(&non_finite_meta));
        assert!(non_finite_card.contains(heading));
        assert!(!non_finite_card.contains("RAG Eval MRR"));
        assert!(!non_finite_card.contains("RAG Eval Faithfulness"));
        assert!(!non_finite_card.contains("NaN"));
        assert!(!non_finite_card.contains("inf"));
    }
}
