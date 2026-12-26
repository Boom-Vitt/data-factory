use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// --- Core Conversation & Media Records --------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCallRecord {
    pub name: String,
    #[serde(default)]
    pub arguments: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageRecord {
    pub source: String,
    pub session: String,
    pub role: String,
    pub text: String,
    #[serde(default)]
    pub ts: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TurnPair {
    pub source: String,
    pub session: String,
    pub prompt: String,
    pub answer: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub ts: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OcrRecord {
    pub image: String,
    pub text: String,
    pub source: String,
    pub split: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AsrRecord {
    pub audio: String,
    pub text: String,
    #[serde(default)]
    pub duration_sec: Option<f64>,
    #[serde(default)]
    pub lang: Option<String>,
    pub source: String,
    pub split: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CollectStats {
    pub source: String,
    pub sessions_found: usize,
    pub sessions_updated: usize,
    pub messages_written: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ImportStats {
    pub total_conversations: usize,
    pub imported_conversations: usize,
    pub messages_written: usize,
    pub format_detected: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MediaIndexStats {
    pub kind: String,
    pub total_indexed: usize,
    pub train_count: usize,
    pub val_count: usize,
    pub test_count: usize,
    pub missing_skipped: usize,
    pub output_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub source: String,
    pub session: String,
    pub role: String,
    pub ts: Option<String>,
    pub snippet: String,
    pub score: f64,
}

// --- Profiling & Recommendations --------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProfileStats {
    #[serde(default)]
    pub asked: usize,
    #[serde(default)]
    pub thai: usize,
    #[serde(default)]
    pub steer: usize,
    #[serde(default)]
    pub brief: usize,
    #[serde(default)]
    pub review: usize,
    #[serde(default)]
    pub summary: usize,
    #[serde(default)]
    pub ocr: usize,
    #[serde(default)]
    pub ocr_pairs: usize,
    #[serde(default)]
    pub ocr_test: usize,
    #[serde(default)]
    pub asr_pairs: usize,
    #[serde(default)]
    pub asr_test: usize,
    #[serde(default)]
    pub tool_turns: usize,
    #[serde(default)]
    pub total_sessions: usize,
    #[serde(default)]
    pub total_messages: usize,
    #[serde(default)]
    pub total_pairs: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Recommendation {
    pub id: String,
    pub title_en: String,
    pub title_th: String,
    pub what_en: String,
    pub what_th: String,
    pub have: usize,
    pub target: usize,
    pub status: String,
    pub model_label: String,
    pub hf_repo_id: String,
    pub hf_quant_hint: String,
    pub paradigm: String,
    pub next_en: String,
    pub next_th: String,
}

// --- Hardware & Multi-Platform Detection ------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub vendor: String, // "nvidia", "amd", "apple", "intel"
    pub name: String,
    pub vram_gb: f64,
    #[serde(default)]
    pub compute_capability: Option<String>,
    #[serde(default)]
    pub driver_or_cuda: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedPythonEnv {
    pub path: String,
    pub label: String,
    pub has_mlx: bool,
    pub has_torch: bool,
    pub has_vllm: bool,
    pub has_sglang: bool,
    pub has_trtllm: bool,
    pub has_unsloth: bool,
    pub has_trl: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub system_ram_gb: f64,
    pub is_apple_silicon: bool,
    pub has_nvidia_rtx: bool,
    pub has_amd_rocm: bool,
    pub gpus: Vec<GpuDeviceInfo>,
    pub detected_python_envs: Vec<DetectedPythonEnv>,
    pub available_train_backends: Vec<String>,
    pub available_serve_engines: Vec<String>,
    pub recommended_train_backend: String,
    pub recommended_serve_engine: String,
}

// --- Pre-Processing ---------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PreprocessConfig {
    pub dedup_exact: bool,
    pub dedup_near: bool,
    pub near_threshold: f64,
    pub min_chars: usize,
    pub max_chars: usize,
    pub min_quality_score: f64,
    pub normalize_unicode: bool,
    pub normalize_thai: bool,
    pub strip_harness: bool,
    pub redact_secrets: bool,
    pub scrub_pii: bool,
    pub drop_refusals: bool,
    pub max_repetition_ratio: f64,
    pub language_filter: String, // "all", "th", "en", "mixed", "code"
    pub chunk_max_tokens: usize, // 0 = disabled
    pub train_ratio: f64,
    pub val_ratio: f64,
    pub test_ratio: f64,
    pub seed: u64,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            dedup_exact: true,
            dedup_near: true,
            near_threshold: 0.90,
            min_chars: 10,
            max_chars: 32_000,
            min_quality_score: 0.25,
            normalize_unicode: true,
            normalize_thai: true,
            strip_harness: true,
            redact_secrets: true,
            scrub_pii: true,
            drop_refusals: true,
            max_repetition_ratio: 0.55,
            language_filter: "all".to_string(),
            chunk_max_tokens: 0,
            train_ratio: 0.85,
            val_ratio: 0.10,
            test_ratio: 0.05,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PreprocessReport {
    pub input_records: usize,
    pub output_records: usize,
    pub removed_empty: usize,
    pub removed_harness: usize,
    pub removed_short: usize,
    pub removed_long: usize,
    pub removed_exact_dup: usize,
    pub removed_near_dup: usize,
    pub removed_low_quality: usize,
    pub removed_refusal: usize,
    pub removed_lang: usize,
    pub secret_redactions: usize,
    pub pii_redactions: usize,
    pub thai_normalizations: usize,
    pub chunks_created: usize,
    pub lang_counts: BTreeMap<String, usize>,
    pub split_counts: BTreeMap<String, usize>,
    pub avg_quality: f64,
    pub avg_tokens: f64,
    pub output_dir: String,
    pub created_at: String,
}

// --- Post-Processing & Evaluation -------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PostprocessConfig {
    pub paradigm: FinetuneParadigm,
    pub chat_template: String, // "chatml", "gemma", "llama3", "mistral", "typhoon", "deepseek"
    pub max_output_chars: usize,
    pub balance_classes: bool,
    pub strip_trailing_artifacts: bool,
    pub fix_code_fences: bool,
    pub dedup_post_export: bool,
    pub repair_invalid: bool,
}

impl Default for PostprocessConfig {
    fn default() -> Self {
        Self {
            paradigm: FinetuneParadigm::SftChatml,
            chat_template: "chatml".to_string(),
            max_output_chars: 24_000,
            balance_classes: false,
            strip_trailing_artifacts: true,
            fix_code_fences: true,
            dedup_post_export: true,
            repair_invalid: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PostprocessReport {
    pub input_rows: usize,
    pub valid_rows: usize,
    pub repaired_rows: usize,
    pub dropped_rows: usize,
    pub dedup_dropped: usize,
    pub errors_sample: Vec<String>,
    pub format_checked: String,
    pub chat_template: String,
    pub length_p50: usize,
    pub length_p95: usize,
    pub output_path: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSample {
    pub prompt: String,
    pub reference: String,
    pub base_output: String,
    pub tuned_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSampleDiff {
    pub prompt_preview: String,
    pub f1_base: f64,
    pub f1_tuned: f64,
    pub rouge_l_base: f64,
    pub rouge_l_tuned: f64,
    pub improved: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EvalReport {
    pub total: usize,
    pub exact_match_base: f64,
    pub exact_match_tuned: f64,
    pub f1_base: f64,
    pub f1_tuned: f64,
    pub rouge_l_base: f64,
    pub rouge_l_tuned: f64,
    pub json_valid_rate_base: f64,
    pub json_valid_rate_tuned: f64,
    pub refusal_rate_base: f64,
    pub refusal_rate_tuned: f64,
    pub per_sample_diffs: Vec<EvalSampleDiff>,
    pub created_at: String,
}

// --- Fine-Tuning Paradigms, Methods & Backends ------------------------------

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FinetuneParadigm {
    #[default]
    SftChatml,
    SftSharegpt,
    SftAlpaca,
    SftCompletions,
    Dpo,
    Orpo,
    Simpo,
    Kto,
    Grpo,
    Cpt,
    ToolCalling,
    Router,
    Embeddings,
    VisionOcr,
    SpeechAsr,
}

impl FinetuneParadigm {
    pub fn all() -> &'static [Self] {
        &[
            Self::SftChatml,
            Self::SftSharegpt,
            Self::SftAlpaca,
            Self::SftCompletions,
            Self::Dpo,
            Self::Orpo,
            Self::Simpo,
            Self::Kto,
            Self::Grpo,
            Self::Cpt,
            Self::ToolCalling,
            Self::Router,
            Self::Embeddings,
            Self::VisionOcr,
            Self::SpeechAsr,
        ]
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SftChatml => "sft_chatml",
            Self::SftSharegpt => "sft_sharegpt",
            Self::SftAlpaca => "sft_alpaca",
            Self::SftCompletions => "sft_completions",
            Self::Dpo => "dpo",
            Self::Orpo => "orpo",
            Self::Simpo => "simpo",
            Self::Kto => "kto",
            Self::Grpo => "grpo",
            Self::Cpt => "cpt",
            Self::ToolCalling => "tool_calling",
            Self::Router => "router",
            Self::Embeddings => "embeddings",
            Self::VisionOcr => "vision_ocr",
            Self::SpeechAsr => "speech_asr",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "sft_chatml" | "sft" | "chatml" | "openai" => Some(Self::SftChatml),
            "sft_sharegpt" | "sharegpt" => Some(Self::SftSharegpt),
            "sft_alpaca" | "alpaca" => Some(Self::SftAlpaca),
            "sft_completions" | "completions" => Some(Self::SftCompletions),
            "dpo" => Some(Self::Dpo),
            "orpo" => Some(Self::Orpo),
            "simpo" => Some(Self::Simpo),
            "kto" => Some(Self::Kto),
            "grpo" | "rlvr" => Some(Self::Grpo),
            "cpt" | "pretrain" | "continued_pretraining" => Some(Self::Cpt),
            "tool_calling" | "tools" | "function_calling" => Some(Self::ToolCalling),
            "router" | "classification" | "classifier" => Some(Self::Router),
            "embeddings" | "embedding" | "reranker" => Some(Self::Embeddings),
            "vision_ocr" | "ocr" | "vlm" | "vision" => Some(Self::VisionOcr),
            "speech_asr" | "asr" | "speech" | "whisper" => Some(Self::SpeechAsr),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinetuneMethod {
    Lora,
    #[default]
    Qlora,
    Dora,
    Full,
}

impl FinetuneMethod {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lora => "lora",
            Self::Qlora => "qlora",
            Self::Dora => "dora",
            Self::Full => "full",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lora" => Some(Self::Lora),
            "qlora" => Some(Self::Qlora),
            "dora" => Some(Self::Dora),
            "full" | "full_ft" => Some(Self::Full),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinetuneBackend {
    #[default]
    Mlx,
    Trl,
    Unsloth,
    LlamaFactory,
    Axolotl,
    Torchtune,
    Verl,
    #[serde(rename = "deepspeed")]
    DeepSpeed,
    MsSwift,
}

impl FinetuneBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::Trl => "trl",
            Self::Unsloth => "unsloth",
            Self::LlamaFactory => "llama_factory",
            Self::Axolotl => "axolotl",
            Self::Torchtune => "torchtune",
            Self::Verl => "verl",
            Self::DeepSpeed => "deepspeed",
            Self::MsSwift => "ms_swift",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "mlx" | "mlx_lm" => Some(Self::Mlx),
            "trl" | "hf" | "huggingface" => Some(Self::Trl),
            "unsloth" => Some(Self::Unsloth),
            "llama_factory" | "llamafactory" => Some(Self::LlamaFactory),
            "axolotl" => Some(Self::Axolotl),
            "torchtune" => Some(Self::Torchtune),
            "verl" | "openrlhf" => Some(Self::Verl),
            "deepspeed" | "fsdp" => Some(Self::DeepSpeed),
            "ms_swift" | "swift" => Some(Self::MsSwift),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FinetuneConfig {
    pub paradigm: FinetuneParadigm,
    pub method: FinetuneMethod,
    pub backend: FinetuneBackend,
    pub base_model: String,
    pub dataset_path: Option<String>,
    pub output_dir: Option<String>,
    pub epochs: u32,
    pub learning_rate: f64,
    pub batch_size: u32,
    pub grad_accum: u32,
    pub max_seq_len: u32,
    pub lora_r: u32,
    pub lora_alpha: u32,
    pub lora_dropout: f64,
    pub quant_bits: u8,
    pub use_4bit: bool,
    pub num_gpus: u32,
    pub dry_run: bool,
}

impl Default for FinetuneConfig {
    fn default() -> Self {
        Self {
            paradigm: FinetuneParadigm::SftChatml,
            method: FinetuneMethod::Qlora,
            backend: FinetuneBackend::Mlx,
            base_model: "mlx-community/Qwen2.5-7B-Instruct-4bit".to_string(),
            dataset_path: None,
            output_dir: None,
            epochs: 3,
            learning_rate: 2e-4,
            batch_size: 2,
            grad_accum: 4,
            max_seq_len: 4096,
            lora_r: 16,
            lora_alpha: 32,
            lora_dropout: 0.05,
            quant_bits: 4,
            use_4bit: true,
            num_gpus: 1,
            dry_run: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneExportResult {
    pub paradigm: String,
    pub backend: String,
    pub method: String,
    pub train_path: String,
    pub val_path: String,
    pub test_path: String,
    pub train_count: usize,
    pub val_count: usize,
    pub test_count: usize,
    pub config_path: String,
    pub script_path: String,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneJob {
    pub id: String,
    pub config: FinetuneConfig,
    pub status: JobStatus,
    pub started_at: String,
    pub finished_at: Option<String>,
    pub progress_pct: f64,
    pub current_step: u64,
    pub total_steps: u64,
    pub last_loss: Option<f64>,
    pub log_path: String,
    pub pid: Option<u32>,
    pub error: Option<String>,
}

// --- Multi-Platform Deployment & Serving (RTX vLLM / SGLang / TRT-LLM / MLX / ...) ---

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum DeployEngine {
    #[default]
    Vllm,
    Sglang,
    TensorrtLlm,
    Mlx,
    LlamaCpp,
    Ollama,
    ExllamaV2,
    OnnxGenai,
    #[serde(rename = "openvino")]
    OpenVino,
}

impl DeployEngine {
    pub fn all() -> &'static [Self] {
        &[
            Self::Vllm,
            Self::Sglang,
            Self::TensorrtLlm,
            Self::Mlx,
            Self::LlamaCpp,
            Self::Ollama,
            Self::ExllamaV2,
            Self::OnnxGenai,
            Self::OpenVino,
        ]
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
            Self::TensorrtLlm => "tensorrt_llm",
            Self::Mlx => "mlx",
            Self::LlamaCpp => "llama_cpp",
            Self::Ollama => "ollama",
            Self::ExllamaV2 => "exllama_v2",
            Self::OnnxGenai => "onnx_genai",
            Self::OpenVino => "openvino",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "vllm" => Some(Self::Vllm),
            "sglang" | "slang" => Some(Self::Sglang),
            "tensorrt_llm" | "tensorrt" | "trtllm" | "trt_llm" | "trt" => Some(Self::TensorrtLlm),
            "mlx" | "mlx_lm" => Some(Self::Mlx),
            "llama_cpp" | "llamacpp" | "gguf" => Some(Self::LlamaCpp),
            "ollama" => Some(Self::Ollama),
            "exllama_v2" | "exllamav2" | "exl2" => Some(Self::ExllamaV2),
            "onnx_genai" | "onnx" | "directml" => Some(Self::OnnxGenai),
            "openvino" => Some(Self::OpenVino),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DeployConfig {
    pub engine: DeployEngine,
    pub model_path: String,
    pub adapter_path: Option<String>,
    pub served_model_name: String,
    pub quantization: String, // "none", "fp8", "awq", "gptq", "int4_awq", "smoothquant", "q4_k_m", "q8_0", "4bit", "exl2_4bpw", "int4_ov"
    pub host: String,
    pub port: u16,
    pub tensor_parallel: u32,
    pub gpu_memory_utilization: f64,
    pub max_model_len: u32,
    pub gpu_profile: String, // "auto", "rtx_3060_12g", "rtx_3090_24g", "rtx_4070_12g", "rtx_4090_24g", "rtx_5090_32g", "l40s_48g", "h100_80g", "apple_silicon", "rocm", "cpu"
    pub enable_lora: bool,
    pub enable_prefix_caching: bool,
    pub enable_tool_calling: bool,
}

impl Default for DeployConfig {
    fn default() -> Self {
        Self {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            adapter_path: None,
            served_model_name: "panyaforge-model".to_string(),
            quantization: "auto".to_string(),
            host: "127.0.0.1".to_string(),
            port: 8000,
            tensor_parallel: 1,
            gpu_memory_utilization: 0.90,
            max_model_len: 8192,
            gpu_profile: "auto".to_string(),
            enable_lora: true,
            enable_prefix_caching: true,
            enable_tool_calling: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeployArtifactPlan {
    pub engine: String,
    pub title: String,
    pub target_hardware: String,
    pub estimated_vram_gb: f64,
    pub quantize_commands: Vec<String>,
    pub serve_command: String,
    pub docker_command: Option<String>,
    pub openai_endpoint: String,
    pub config_files: BTreeMap<String, String>,
    pub saved_dir: Option<String>,
    pub notes_en: Vec<String>,
    pub notes_th: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServeProcessInfo {
    pub id: String,
    pub engine: String,
    pub model_path: String,
    pub host: String,
    pub port: u16,
    pub openai_url: String,
    pub status: JobStatus,
    pub started_at: String,
    pub pid: Option<u32>,
    pub log_path: String,
    pub error: Option<String>,
}

// --- HuggingFace Hub & Downloader -------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelSummary {
    pub id: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub pipeline_tag: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub gated: bool,
    #[serde(default)]
    pub private: bool,
    #[serde(default)]
    pub last_modified: Option<String>,
    #[serde(default)]
    pub description_th: String,
    #[serde(default)]
    pub description_en: String,
    #[serde(default)]
    pub recommended_for: Vec<String>,
    #[serde(default)]
    pub size_hint: String,
    #[serde(default)]
    pub engines: Vec<String>, // e.g. ["vllm", "sglang", "tensorrt_llm", "mlx", "llama_cpp"]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfFileEntry {
    pub path: String,
    pub size: u64,
    #[serde(default)]
    pub oid: Option<String>,
    #[serde(default)]
    pub lfs_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfDownloadRequest {
    pub repo_id: String,
    #[serde(default = "default_revision")]
    pub revision: String,
    #[serde(default)]
    pub include_patterns: Vec<String>,
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub dest_subdir: Option<String>,
}

fn default_revision() -> String {
    "main".to_string()
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HfDownloadStatus {
    Queued,
    Downloading,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfDownloadTask {
    pub id: String,
    pub repo_id: String,
    pub revision: String,
    pub status: HfDownloadStatus,
    pub total_files: usize,
    pub completed_files: usize,
    pub current_file: String,
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub eta_secs: Option<u64>,
    pub dest_dir: String,
    pub error: Option<String>,
    pub started_at: String,
    pub finished_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelInfo {
    pub name: String,
    pub repo_id: String,
    pub path: String,
    pub source: String, // "panyaforge", "legacy_mlx", "hf_cache"
    pub size_bytes: u64,
    pub file_count: usize,
    pub format: String, // "MLX", "GGUF", "Safetensors", "EXL2", "TensorRT-LLM", "ONNX", "PyTorch", "Unknown"
    pub modified_at: String,
    pub deletable: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_defaults() {
        assert_eq!(FinetuneParadigm::default(), FinetuneParadigm::SftChatml);
        assert_eq!(FinetuneMethod::default(), FinetuneMethod::Qlora);
        assert_eq!(FinetuneBackend::default(), FinetuneBackend::Mlx);
        assert_eq!(DeployEngine::default(), DeployEngine::Vllm);
    }

    #[test]
    fn finetune_paradigm_serde_and_parse_roundtrip() {
        for &v in FinetuneParadigm::all() {
            let json = serde_json::to_string(&v).unwrap();
            assert_eq!(json, format!("\"{}\"", v.as_str()));
            assert_eq!(serde_json::from_str::<FinetuneParadigm>(&json).unwrap(), v);
            assert_eq!(FinetuneParadigm::parse_str(v.as_str()), Some(v));
        }
    }

    #[test]
    fn finetune_method_serde_and_parse_roundtrip() {
        let all = [
            FinetuneMethod::Lora,
            FinetuneMethod::Qlora,
            FinetuneMethod::Dora,
            FinetuneMethod::Full,
        ];
        for v in all {
            let json = serde_json::to_string(&v).unwrap();
            assert_eq!(json, format!("\"{}\"", v.as_str()));
            assert_eq!(serde_json::from_str::<FinetuneMethod>(&json).unwrap(), v);
            assert_eq!(FinetuneMethod::parse_str(v.as_str()), Some(v));
        }
    }

    #[test]
    fn finetune_backend_serde_and_parse_roundtrip() {
        let all = [
            FinetuneBackend::Mlx,
            FinetuneBackend::Trl,
            FinetuneBackend::Unsloth,
            FinetuneBackend::LlamaFactory,
            FinetuneBackend::Axolotl,
            FinetuneBackend::Torchtune,
            FinetuneBackend::Verl,
            FinetuneBackend::DeepSpeed,
            FinetuneBackend::MsSwift,
        ];
        for v in all {
            let json = serde_json::to_string(&v).unwrap();
            assert_eq!(json, format!("\"{}\"", v.as_str()));
            assert_eq!(serde_json::from_str::<FinetuneBackend>(&json).unwrap(), v);
            assert_eq!(FinetuneBackend::parse_str(v.as_str()), Some(v));
        }
    }

    #[test]
    fn deploy_engine_serde_and_parse_roundtrip() {
        for &v in DeployEngine::all() {
            let json = serde_json::to_string(&v).unwrap();
            assert_eq!(json, format!("\"{}\"", v.as_str()));
            assert_eq!(serde_json::from_str::<DeployEngine>(&json).unwrap(), v);
            assert_eq!(DeployEngine::parse_str(v.as_str()), Some(v));
        }
    }
}
