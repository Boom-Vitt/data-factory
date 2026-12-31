pub mod artifact_gate;
pub mod local_engines;
pub mod runner;
pub mod sglang;
pub mod tensorrt;
pub mod vllm;

use crate::config::{atomic_write, clean_name, safe_join, StorePaths};
use crate::hardware::classify_gpu_arch;
use crate::types::{DeployArtifactPlan, DeployConfig, DeployEngine, HardwareInfo};
use anyhow::{Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::SystemTime;
use walkdir::WalkDir;

struct EngineCatalogEntry {
    engine: DeployEngine,
    name: &'static str,
    platforms: &'static [&'static str],
    best_for_en: &'static str,
    best_for_th: &'static str,
    quantizations: &'static [&'static str],
    supports_lora_hotload: bool,
    requires_nvidia_cuda: bool,
    supports_apple_silicon: bool,
    supports_rocm: bool,
}

const ENGINE_CATALOG: &[EngineCatalogEntry] = &[
    EngineCatalogEntry {
        engine: DeployEngine::Vllm,
        name: "vLLM",
        platforms: &["NVIDIA RTX / CUDA", "AMD ROCm", "Linux", "Docker"],
        best_for_en: "High-throughput OpenAI-compatible serving on NVIDIA RTX and AMD ROCm GPUs with PagedAttention, continuous batching, prefix caching, and dynamic LoRA.",
        best_for_th: "เสิร์ฟโมเดลความเร็วสูงแบบ OpenAI API บนการ์ดจอ NVIDIA RTX และ AMD ROCm รองรับ PagedAttention, Continuous Batching, Prefix Caching และสลับ LoRA ได้ทันที",
        quantizations: &["fp16", "bf16", "fp8", "awq", "gptq", "int4_awq", "bitsandbytes"],
        supports_lora_hotload: true,
        requires_nvidia_cuda: false,
        supports_apple_silicon: false,
        supports_rocm: true,
    },
    EngineCatalogEntry {
        engine: DeployEngine::Sglang,
        name: "SGLang",
        platforms: &["NVIDIA RTX / CUDA", "AMD ROCm", "Linux", "Docker"],
        best_for_en: "Ultra-fast structured JSON, tool calling, and multi-turn agent workloads using RadixAttention automatic KV-cache reuse.",
        best_for_th: "เหมาะมากสำหรับงาน Agent, Tool Calling และ Structured JSON ที่ใช้พรอมป์ซ้ำ ด้วย RadixAttention แคช KV อัตโนมัติ ลดความหน่วง",
        quantizations: &["fp16", "bf16", "fp8", "awq", "gptq"],
        supports_lora_hotload: true,
        requires_nvidia_cuda: false,
        supports_apple_silicon: false,
        supports_rocm: true,
    },
    EngineCatalogEntry {
        engine: DeployEngine::TensorrtLlm,
        name: "TensorRT-LLM",
        platforms: &["NVIDIA RTX / CUDA", "NVIDIA Ada / Blackwell / Hopper", "Linux", "Docker"],
        best_for_en: "Maximum tokens/sec and lowest latency on NVIDIA RTX 40/50 and datacenter GPUs via compiled TensorRT engines with FP8 and INT4-AWQ kernels.",
        best_for_th: "รีดประสิทธิภาพสูงสุดและความหน่วงต่ำสุดบนการ์ดจอ NVIDIA RTX 40/50 และ Hopper/Blackwell ด้วยเอนจินคอมไพล์ FP8 และ INT4-AWQ",
        quantizations: &["fp16", "bf16", "fp8", "int4_awq", "smoothquant", "nvfp4"],
        supports_lora_hotload: true,
        requires_nvidia_cuda: true,
        supports_apple_silicon: false,
        supports_rocm: false,
    },
    EngineCatalogEntry {
        engine: DeployEngine::Mlx,
        name: "MLX-LM",
        platforms: &["Apple Silicon (M1 / M2 / M3 / M4)", "macOS"],
        best_for_en: "Native Apple Silicon unified-memory serving on macOS with fast 4-bit/8-bit quantization and direct MLX LoRA adapter loading.",
        best_for_th: "รันเนทีฟบน Mac ชิป Apple Silicon ใช้ Unified Memory ได้เต็มที่ รองรับควอนไทซ์ 4-bit/8-bit และโหลด MLX LoRA Adapter โดยตรง",
        quantizations: &["4bit", "8bit", "fp16", "bf16"],
        supports_lora_hotload: true,
        requires_nvidia_cuda: false,
        supports_apple_silicon: true,
        supports_rocm: false,
    },
    EngineCatalogEntry {
        engine: DeployEngine::LlamaCpp,
        name: "llama.cpp",
        platforms: &[
            "NVIDIA RTX / CUDA",
            "Apple Silicon (Metal)",
            "AMD ROCm",
            "CPU (x86_64 / ARM64)",
            "Vulkan",
        ],
        best_for_en: "Universal lightweight GGUF serving across GPU, Apple Metal, and CPU with partial layer offloading and minimal runtime dependencies.",
        best_for_th: "เอนจิน GGUF น้ำหนักเบา รันได้ทุกเครื่องทั้งการ์ดจอ, Apple Metal และ CPU รองรับการแบ่งเลเยอร์ลง GPU/RAM",
        quantizations: &["q4_k_m", "q5_k_m", "q6_k", "q8_0", "q3_k_m", "fp16"],
        supports_lora_hotload: true,
        requires_nvidia_cuda: false,
        supports_apple_silicon: true,
        supports_rocm: true,
    },
    EngineCatalogEntry {
        engine: DeployEngine::Ollama,
        name: "Ollama",
        platforms: &[
            "Apple Silicon (macOS)",
            "NVIDIA RTX / CUDA",
            "AMD ROCm",
            "CPU (Linux / macOS / Windows)",
        ],
        best_for_en: "Zero-friction local model runner with simple Modelfile packaging, background daemon management, and an instant OpenAI-compatible endpoint.",
        best_for_th: "ใช้งานง่ายที่สุด แพ็กโมเดลด้วย Modelfile และจัดการเซอร์วิสอัตโนมัติ พร้อม OpenAI API สำหรับเครื่องส่วนตัวและทีม",
        quantizations: &["q4_k_m", "q5_k_m", "q8_0", "fp16"],
        supports_lora_hotload: false,
        requires_nvidia_cuda: false,
        supports_apple_silicon: true,
        supports_rocm: true,
    },
    EngineCatalogEntry {
        engine: DeployEngine::ExllamaV2,
        name: "ExLlamaV2",
        platforms: &["NVIDIA RTX / CUDA", "Linux", "Windows"],
        best_for_en: "Memory-efficient consumer NVIDIA RTX serving with fractional EXL2 bit-per-weight quantization and fast single-user generation.",
        best_for_th: "ประหยัด VRAM สูงสุดบนการ์ดจอ NVIDIA RTX ด้วยควอนไทซ์ EXL2 แบบปรับบิตละเอียด (เช่น 4bpw) สร้างข้อความเร็วมากสำหรับผู้ใช้เดี่ยว",
        quantizations: &["exl2_4bpw", "exl2_3bpw", "exl2_2bpw", "gptq"],
        supports_lora_hotload: true,
        requires_nvidia_cuda: true,
        supports_apple_silicon: false,
        supports_rocm: false,
    },
    EngineCatalogEntry {
        engine: DeployEngine::OnnxGenai,
        name: "ONNX Runtime GenAI",
        platforms: &["Windows (DirectML / CUDA)", "CPU (x86_64 / ARM64)", "NVIDIA CUDA", "Edge / NPU"],
        best_for_en: "Cross-platform Windows DirectML, CPU, and edge deployment with portable INT4 ONNX graphs and a small runtime footprint.",
        best_for_th: "เหมาะกับ Windows DirectML, CPU และอุปกรณ์ Edge ด้วยกราฟ ONNX INT4 ที่พกพาง่ายและกินทรัพยากรน้อย",
        quantizations: &["int4", "fp16", "int8"],
        supports_lora_hotload: false,
        requires_nvidia_cuda: false,
        supports_apple_silicon: false,
        supports_rocm: false,
    },
    EngineCatalogEntry {
        engine: DeployEngine::OpenVino,
        name: "OpenVINO GenAI",
        platforms: &["Intel CPU (Xeon / Core Ultra)", "Intel Arc GPU", "Intel NPU"],
        best_for_en: "Optimized inference on Intel CPUs, Intel Arc GPUs, and Core Ultra NPUs using OpenVINO IR and INT4 weight compression.",
        best_for_th: "รีดความเร็วบน Intel CPU, Intel Arc GPU และ NPU ของ Core Ultra ด้วยรูปแบบ OpenVINO IR และการบีบอัดน้ำหนัก INT4",
        quantizations: &["int4_ov", "int8", "fp16"],
        supports_lora_hotload: false,
        requires_nvidia_cuda: false,
        supports_apple_silicon: false,
        supports_rocm: false,
    },
];

/// Return hardware-appropriate serving engines ordered from highest to lowest priority.
pub fn recommend_engines_for_hardware(hw: &HardwareInfo) -> Vec<DeployEngine> {
    if hw.has_nvidia_rtx {
        vec![
            DeployEngine::Vllm,
            DeployEngine::Sglang,
            DeployEngine::TensorrtLlm,
            DeployEngine::ExllamaV2,
            DeployEngine::LlamaCpp,
            DeployEngine::Ollama,
        ]
    } else if hw.is_apple_silicon {
        vec![
            DeployEngine::Mlx,
            DeployEngine::LlamaCpp,
            DeployEngine::Ollama,
        ]
    } else if hw.has_amd_rocm {
        vec![
            DeployEngine::Vllm,
            DeployEngine::Sglang,
            DeployEngine::LlamaCpp,
            DeployEngine::Ollama,
        ]
    } else {
        vec![
            DeployEngine::LlamaCpp,
            DeployEngine::Ollama,
            DeployEngine::OpenVino,
            DeployEngine::OnnxGenai,
        ]
    }
}

const DEFAULT_SECOND_BRAIN_MODEL: &str = "scb10x/typhoon2.1-gemma3-4b";
const SECOND_BRAIN_SERVED_MODEL_NAME: &str = "panyaforge-brain-upstream";

/// Recommend the best local serving engine and `DeployConfig` to pair with
/// PanyaForge's Second Brain OpenAI RAG Proxy (`/v1/chat/completions`).
pub fn recommend_serving_for_second_brain(hw: &HardwareInfo, model_path: &str) -> DeployConfig {
    let trimmed_model = model_path.trim();
    let resolved_model = if trimmed_model.is_empty() {
        DEFAULT_SECOND_BRAIN_MODEL
    } else {
        trimmed_model
    };

    let base = DeployConfig {
        model_path: resolved_model.to_string(),
        served_model_name: SECOND_BRAIN_SERVED_MODEL_NAME.to_string(),
        host: "127.0.0.1".to_string(),
        port: 8000,
        max_model_len: 8192,
        enable_prefix_caching: true,
        ..DeployConfig::default()
    };

    if hw.is_apple_silicon {
        DeployConfig {
            engine: DeployEngine::Mlx,
            quantization: "4bit".to_string(),
            gpu_profile: "apple_silicon".to_string(),
            ..base
        }
    } else if hw.has_nvidia_rtx
        || hw
            .gpus
            .iter()
            .any(|g| g.vendor.eq_ignore_ascii_case("nvidia"))
    {
        // Prefer SGLang on >= 24 GB modern NVIDIA GPUs so RadixAttention reuses
        // shared Second Brain system prompts across turns; use vLLM on 12-16 GB cards.
        let has_sglang_nvidia = hw.gpus.iter().any(|g| {
            g.vendor.eq_ignore_ascii_case("nvidia")
                && g.vram_gb.is_finite()
                && g.vram_gb >= 24.0
                && matches!(
                    classify_gpu_arch(&g.name, g.compute_capability.as_deref()),
                    "blackwell" | "hopper" | "ada" | "ampere"
                )
        });

        DeployConfig {
            engine: if has_sglang_nvidia {
                DeployEngine::Sglang
            } else {
                DeployEngine::Vllm
            },
            quantization: "auto".to_string(),
            gpu_profile: "auto".to_string(),
            ..base
        }
    } else if hw.has_amd_rocm
        || hw
            .gpus
            .iter()
            .any(|g| g.vendor.eq_ignore_ascii_case("amd"))
    {
        DeployConfig {
            engine: DeployEngine::Vllm,
            quantization: "auto".to_string(),
            gpu_profile: "rocm".to_string(),
            ..base
        }
    } else {
        DeployConfig {
            engine: DeployEngine::LlamaCpp,
            quantization: "q4_k_m".to_string(),
            gpu_profile: "cpu".to_string(),
            ..base
        }
    }
}

/// Return bilingual (EN/TH) metadata for all 9 supported deployment engines, annotated
/// with local detection status and machine-specific recommendations.
pub fn list_deploy_engines(hw: &HardwareInfo) -> Vec<Value> {
    let recommended = recommend_engines_for_hardware(hw);

    ENGINE_CATALOG
        .iter()
        .map(|entry| {
            let id = entry.engine.as_str();
            let detected_locally = hw
                .available_serve_engines
                .iter()
                .any(|e| e.eq_ignore_ascii_case(id));
            let recommended_on_this_machine = recommended.contains(&entry.engine);

            json!({
                "id": id,
                "name": entry.name,
                "platforms": entry.platforms,
                "best_for_en": entry.best_for_en,
                "best_for_th": entry.best_for_th,
                "quantizations": entry.quantizations,
                "supports_lora_hotload": entry.supports_lora_hotload,
                "requires_nvidia_cuda": entry.requires_nvidia_cuda,
                "supports_apple_silicon": entry.supports_apple_silicon,
                "supports_rocm": entry.supports_rocm,
                "detected_locally": detected_locally,
                "recommended_on_this_machine": recommended_on_this_machine,
            })
        })
        .collect()
}

/// Scan `paths.deployments/*` subdirectories (ignoring `serve_*.json` and
/// `serve_*.log` runtime artifacts) and return each saved deployment plan
/// folder name, path, contained files, and modified timestamp (newest first).
pub fn list_saved_deployments(paths: &StorePaths) -> Vec<Value> {
    let Ok(entries) = fs::read_dir(&paths.deployments) else {
        return Vec::new();
    };

    let mut saved: Vec<(Option<SystemTime>, String, Value)> = Vec::new();

    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_ignored_serve_artifact(&name) || !path.is_dir() {
            continue;
        }

        let (files, latest_mtime) = collect_deployment_files(&path);
        let file_count = files.len();
        let modified_at = format_system_time(latest_mtime);
        let sort_name = name.clone();
        let item = json!({
            "name": name,
            "path": path.display().to_string(),
            "files": files,
            "file_count": file_count,
            "modified_at": modified_at,
        });
        saved.push((latest_mtime, sort_name, item));
    }

    saved.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    saved.into_iter().map(|(_, _, item)| item).collect()
}

fn is_ignored_serve_artifact(name: &str) -> bool {
    name.starts_with("serve_") && (name.ends_with(".json") || name.ends_with(".log"))
}

fn collect_deployment_files(dir: &Path) -> (Vec<String>, Option<SystemTime>) {
    let mut files = Vec::new();
    let mut latest_mtime = fs::metadata(dir).ok().and_then(|m| m.modified().ok());

    for entry in WalkDir::new(dir).into_iter().filter_map(Result::ok) {
        if !entry.file_type().is_file() {
            continue;
        }
        if let Ok(rel) = entry.path().strip_prefix(dir) {
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            if !rel_str.is_empty() {
                files.push(rel_str);
            }
        }
        if let Some(mtime) = entry.metadata().ok().and_then(|m| m.modified().ok()) {
            latest_mtime = latest_mtime.max(Some(mtime));
        }
    }

    files.sort();
    (files, latest_mtime)
}

fn format_system_time(ts: Option<SystemTime>) -> String {
    match ts {
        Some(t) => DateTime::<Utc>::from(t).to_rfc3339_opts(SecondsFormat::Secs, true),
        None => "1970-01-01T00:00:00Z".to_string(),
    }
}

/// Build a deployment artifact plan for any of the 9 engines, optionally persisting
/// all generated config files and executable shell scripts into `paths.deployments`.
pub fn plan_deployment(
    paths: &StorePaths,
    cfg: &DeployConfig,
    hw: &HardwareInfo,
    save_files: bool,
) -> Result<DeployArtifactPlan> {
    let mut plan = match cfg.engine {
        DeployEngine::Vllm => vllm::build_vllm_plan(cfg, hw),
        DeployEngine::Sglang => sglang::build_sglang_plan(cfg, hw),
        DeployEngine::TensorrtLlm => tensorrt::build_tensorrt_plan(cfg, hw),
        DeployEngine::Mlx => local_engines::build_mlx_plan(cfg, hw),
        DeployEngine::LlamaCpp => local_engines::build_llamacpp_plan(cfg, hw),
        DeployEngine::Ollama => local_engines::build_ollama_plan(cfg, hw),
        DeployEngine::ExllamaV2 => local_engines::build_exllamav2_plan(cfg, hw),
        DeployEngine::OnnxGenai => local_engines::build_onnx_genai_plan(cfg, hw),
        DeployEngine::OpenVino => local_engines::build_openvino_plan(cfg, hw),
    };

    if save_files {
        let dir_name = format!(
            "{}-{}",
            cfg.engine.as_str(),
            clean_name(&cfg.served_model_name)
        );
        let target_dir = paths.deployments.join(dir_name);
        write_config_files(&target_dir, &plan.config_files)?;
        plan.saved_dir = Some(target_dir.display().to_string());
    } else {
        plan.saved_dir = None;
    }

    Ok(plan)
}

fn write_config_files(target_dir: &Path, config_files: &BTreeMap<String, String>) -> Result<()> {
    fs::create_dir_all(target_dir).with_context(|| {
        format!(
            "failed to create deployment directory {}",
            target_dir.display()
        )
    })?;

    for (rel_name, content) in config_files {
        let out_path = safe_join(target_dir, rel_name).with_context(|| {
            format!("invalid deployment artifact relative path: {rel_name:?}")
        })?;
        atomic_write(&out_path, content.as_bytes()).with_context(|| {
            format!(
                "failed to write deployment artifact {}",
                out_path.display()
            )
        })?;

        #[cfg(unix)]
        if rel_name.to_ascii_lowercase().ends_with(".sh") {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&out_path, fs::Permissions::from_mode(0o755)).with_context(
                || format!("failed to chmod +x {}", out_path.display()),
            )?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::GpuDeviceInfo;
    use tempfile::tempdir;

    fn make_hw(
        is_apple_silicon: bool,
        has_nvidia_rtx: bool,
        has_amd_rocm: bool,
        gpus: Vec<GpuDeviceInfo>,
        available_serve_engines: Vec<&str>,
    ) -> HardwareInfo {
        HardwareInfo {
            os: if is_apple_silicon { "macos" } else { "linux" }.to_string(),
            arch: if is_apple_silicon { "aarch64" } else { "x86_64" }.to_string(),
            cpu_cores: 16,
            system_ram_gb: 64.0,
            is_apple_silicon,
            has_nvidia_rtx,
            has_amd_rocm,
            gpus,
            detected_python_envs: Vec::new(),
            available_train_backends: Vec::new(),
            available_serve_engines: available_serve_engines
                .into_iter()
                .map(String::from)
                .collect(),
            recommended_train_backend: if is_apple_silicon { "mlx" } else { "unsloth" }.to_string(),
            recommended_serve_engine: if has_nvidia_rtx || has_amd_rocm {
                "vllm"
            } else if is_apple_silicon {
                "mlx"
            } else {
                "llama_cpp"
            }
            .to_string(),
        }
    }

    fn rtx_hw() -> HardwareInfo {
        make_hw(
            false,
            true,
            false,
            vec![GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA GeForce RTX 4090".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("8.9".to_string()),
                driver_or_cuda: Some("550.54.15".to_string()),
            }],
            vec!["vllm", "sglang", "ollama"],
        )
    }

    fn apple_hw() -> HardwareInfo {
        make_hw(
            true,
            false,
            false,
            vec![GpuDeviceInfo {
                vendor: "apple".to_string(),
                name: "Apple M3 Max Unified GPU".to_string(),
                vram_gb: 48.0,
                compute_capability: Some("metal".to_string()),
                driver_or_cuda: Some("Apple Metal / Unified Memory".to_string()),
            }],
            vec!["mlx", "llama_cpp"],
        )
    }

    fn rocm_hw() -> HardwareInfo {
        make_hw(
            false,
            false,
            true,
            vec![GpuDeviceInfo {
                vendor: "amd".to_string(),
                name: "AMD Radeon RX 7900 XTX".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("rocm".to_string()),
                driver_or_cuda: Some("ROCm".to_string()),
            }],
            vec!["vllm"],
        )
    }

    fn cpu_hw() -> HardwareInfo {
        make_hw(false, false, false, Vec::new(), vec!["llama_cpp"])
    }

    #[test]
    fn test_recommend_engines_for_hardware_ordering() {
        assert_eq!(
            recommend_engines_for_hardware(&rtx_hw()),
            vec![
                DeployEngine::Vllm,
                DeployEngine::Sglang,
                DeployEngine::TensorrtLlm,
                DeployEngine::ExllamaV2,
                DeployEngine::LlamaCpp,
                DeployEngine::Ollama,
            ]
        );

        assert_eq!(
            recommend_engines_for_hardware(&apple_hw()),
            vec![
                DeployEngine::Mlx,
                DeployEngine::LlamaCpp,
                DeployEngine::Ollama,
            ]
        );

        assert_eq!(
            recommend_engines_for_hardware(&rocm_hw()),
            vec![
                DeployEngine::Vllm,
                DeployEngine::Sglang,
                DeployEngine::LlamaCpp,
                DeployEngine::Ollama,
            ]
        );

        assert_eq!(
            recommend_engines_for_hardware(&cpu_hw()),
            vec![
                DeployEngine::LlamaCpp,
                DeployEngine::Ollama,
                DeployEngine::OpenVino,
                DeployEngine::OnnxGenai,
            ]
        );
    }

    #[test]
    fn test_list_deploy_engines_metadata_and_flags() {
        let hw = rtx_hw();
        let list = list_deploy_engines(&hw);
        assert_eq!(list.len(), 9);

        let expected_ids: Vec<&str> = DeployEngine::all().iter().map(|e| e.as_str()).collect();
        let actual_ids: Vec<&str> = list
            .iter()
            .map(|v| v["id"].as_str().expect("id string"))
            .collect();
        assert_eq!(actual_ids, expected_ids);

        for item in &list {
            let id = item["id"].as_str().unwrap();
            assert!(!item["name"].as_str().unwrap().is_empty());
            assert!(!item["platforms"].as_array().unwrap().is_empty());
            assert!(!item["best_for_en"].as_str().unwrap().is_empty());
            assert!(!item["best_for_th"].as_str().unwrap().is_empty());
            assert!(!item["quantizations"].as_array().unwrap().is_empty());
            assert!(item["supports_lora_hotload"].is_boolean());

            let expected_detected = matches!(id, "vllm" | "sglang" | "ollama");
            assert_eq!(item["detected_locally"].as_bool().unwrap(), expected_detected);

            let expected_recommended = matches!(
                id,
                "vllm" | "sglang" | "tensorrt_llm" | "exllama_v2" | "llama_cpp" | "ollama"
            );
            assert_eq!(
                item["recommended_on_this_machine"].as_bool().unwrap(),
                expected_recommended
            );
        }

        // Verify Apple Silicon recommendation flags differ appropriately
        let apple_list = list_deploy_engines(&apple_hw());
        let mlx_entry = apple_list.iter().find(|v| v["id"] == "mlx").unwrap();
        assert!(mlx_entry["detected_locally"].as_bool().unwrap());
        assert!(mlx_entry["recommended_on_this_machine"].as_bool().unwrap());
        let vllm_entry = apple_list.iter().find(|v| v["id"] == "vllm").unwrap();
        assert!(!vllm_entry["recommended_on_this_machine"].as_bool().unwrap());
    }

    #[test]
    fn test_plan_deployment_all_nine_engines_and_save_files() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let hw = rtx_hw();

        for &engine in DeployEngine::all() {
            let cfg = DeployConfig {
                engine,
                model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                served_model_name: format!("my model/{}", engine.as_str()),
                ..DeployConfig::default()
            };

            // 1. Dry plan without saving
            let dry = plan_deployment(&paths, &cfg, &hw, false).unwrap();
            assert_eq!(dry.engine, engine.as_str());
            assert!(!dry.title.is_empty());
            assert!(!dry.target_hardware.is_empty());
            assert!(dry.estimated_vram_gb > 0.0);
            assert!(!dry.serve_command.is_empty());
            assert!(!dry.openai_endpoint.is_empty());
            assert!(!dry.config_files.is_empty());
            assert!(!dry.notes_en.is_empty());
            assert!(!dry.notes_th.is_empty());
            assert!(dry.saved_dir.is_none());

            // 2. Plan with save_files = true
            let saved = plan_deployment(&paths, &cfg, &hw, true).unwrap();
            let saved_dir_str = saved
                .saved_dir
                .as_deref()
                .expect("saved_dir must be populated");
            let saved_dir = Path::new(saved_dir_str);
            assert!(saved_dir.is_dir());

            let expected_dir = paths.deployments.join(format!(
                "{}-{}",
                engine.as_str(),
                clean_name(&cfg.served_model_name)
            ));
            assert_eq!(saved_dir, expected_dir);

            for (rel_name, expected_content) in &saved.config_files {
                let file_path = safe_join(saved_dir, rel_name).unwrap();
                assert!(file_path.is_file(), "missing saved file {}", file_path.display());
                let on_disk = fs::read_to_string(&file_path).unwrap();
                assert_eq!(&on_disk, expected_content);

                #[cfg(unix)]
                if rel_name.to_ascii_lowercase().ends_with(".sh") {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = fs::metadata(&file_path).unwrap().permissions().mode();
                    assert_ne!(
                        mode & 0o111,
                        0,
                        "expected executable bit on {}",
                        file_path.display()
                    );
                }
            }
        }
    }

    #[test]
    fn test_write_config_files_chmod_and_traversal_guard() {
        let tmp = tempdir().unwrap();
        let target = tmp.path().join("deploy-out");

        let mut files = BTreeMap::new();
        files.insert("serve.sh".to_string(), "#!/usr/bin/env bash\necho ok\n".to_string());
        files.insert("nested/config.yaml".to_string(), "port: 8000\n".to_string());
        write_config_files(&target, &files).unwrap();

        let sh_path = target.join("serve.sh");
        let cfg_path = target.join("nested/config.yaml");
        assert_eq!(fs::read_to_string(&sh_path).unwrap(), "#!/usr/bin/env bash\necho ok\n");
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), "port: 8000\n");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let sh_mode = fs::metadata(&sh_path).unwrap().permissions().mode();
            assert_eq!(sh_mode & 0o777, 0o755);
        }

        // Reject path traversal in config_files keys
        let mut bad = BTreeMap::new();
        bad.insert("../escape.sh".to_string(), "echo bad\n".to_string());
        assert!(write_config_files(&target, &bad).is_err());
        assert!(!tmp.path().join("escape.sh").exists());
    }

    #[test]
    fn test_list_saved_deployments_and_platform_capability_flags() {
        use std::time::Duration;

        // 1. Verify platform capability flags across all 9 engines.
        let list = list_deploy_engines(&rtx_hw());
        assert_eq!(list.len(), 9);

        let expected_caps: &[(&str, bool, bool, bool)] = &[
            ("vllm", false, false, true),
            ("sglang", false, false, true),
            ("tensorrt_llm", true, false, false),
            ("mlx", false, true, false),
            ("llama_cpp", false, true, true),
            ("ollama", false, true, true),
            ("exllama_v2", true, false, false),
            ("onnx_genai", false, false, false),
            ("openvino", false, false, false),
        ];

        for &(id, req_cuda, apple_si, rocm) in expected_caps {
            let entry = list
                .iter()
                .find(|v| v["id"].as_str() == Some(id))
                .unwrap_or_else(|| panic!("missing engine entry for {id}"));
            assert_eq!(
                entry["requires_nvidia_cuda"].as_bool(),
                Some(req_cuda),
                "requires_nvidia_cuda mismatch for {id}"
            );
            assert_eq!(
                entry["supports_apple_silicon"].as_bool(),
                Some(apple_si),
                "supports_apple_silicon mismatch for {id}"
            );
            assert_eq!(
                entry["supports_rocm"].as_bool(),
                Some(rocm),
                "supports_rocm mismatch for {id}"
            );
        }

        // 2. Missing deployments directory returns empty list.
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        assert!(list_saved_deployments(&paths).is_empty());

        // 3. Save two deployment plans and place serve_*.json / serve_*.log files alongside them.
        let vllm_cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            served_model_name: "thai-vllm".to_string(),
            ..DeployConfig::default()
        };
        let mlx_cfg = DeployConfig {
            engine: DeployEngine::Mlx,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            served_model_name: "thai-mlx".to_string(),
            ..DeployConfig::default()
        };

        let vllm_plan = plan_deployment(&paths, &vllm_cfg, &rtx_hw(), true).unwrap();
        let mlx_plan = plan_deployment(&paths, &mlx_cfg, &apple_hw(), true).unwrap();

        // Add runtime serve files and an unrelated top-level file that must be ignored.
        fs::write(paths.deployments.join("serve_vllm_1234abcd.json"), "{}").unwrap();
        fs::write(paths.deployments.join("serve_vllm_1234abcd.log"), "ready\n").unwrap();
        fs::write(paths.deployments.join("notes.txt"), "ignore me").unwrap();

        // Add a nested file inside the MLX plan and bump its mtime so MLX sorts newest first.
        let mlx_dir = Path::new(mlx_plan.saved_dir.as_deref().unwrap());
        let nested_file = mlx_dir.join("extra").join("readme.md");
        fs::create_dir_all(nested_file.parent().unwrap()).unwrap();
        fs::write(&nested_file, "mlx plan\n").unwrap();
        let future_mtime = SystemTime::now() + Duration::from_secs(60);
        fs::OpenOptions::new()
            .write(true)
            .open(&nested_file)
            .unwrap()
            .set_modified(future_mtime)
            .unwrap();

        let saved = list_saved_deployments(&paths);
        assert_eq!(saved.len(), 2);

        // Newest deployment (mlx-thai-mlx) comes first.
        assert_eq!(saved[0]["name"].as_str(), Some("mlx-thai-mlx"));
        assert_eq!(saved[0]["path"].as_str(), mlx_plan.saved_dir.as_deref());
        let mlx_files: Vec<&str> = saved[0]["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(mlx_files.contains(&"extra/readme.md"));
        for expected_file in mlx_plan.config_files.keys() {
            assert!(mlx_files.contains(&expected_file.as_str()));
        }
        assert_eq!(saved[0]["file_count"].as_u64(), Some(mlx_files.len() as u64));
        assert!(saved[0]["modified_at"].as_str().unwrap().ends_with('Z'));

        // Older deployment (vllm-thai-vllm) comes second.
        assert_eq!(saved[1]["name"].as_str(), Some("vllm-thai-vllm"));
        assert_eq!(saved[1]["path"].as_str(), vllm_plan.saved_dir.as_deref());
        let vllm_files: Vec<&str> = saved[1]["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let expected_vllm_files: Vec<&str> =
            vllm_plan.config_files.keys().map(String::as_str).collect();
        assert_eq!(vllm_files, expected_vllm_files);
        assert_eq!(
            saved[1]["file_count"].as_u64(),
            Some(vllm_files.len() as u64)
        );
        assert!(saved[1]["modified_at"].as_str().unwrap().ends_with('Z'));
    }

    #[test]
    fn test_recommend_serving_for_second_brain_profiles() {
        // 1. Apple Silicon -> MLX 4bit, 8192 ctx, blank model_path falls back to default
        let apple_cfg = recommend_serving_for_second_brain(&apple_hw(), "   ");
        assert_eq!(apple_cfg.engine, DeployEngine::Mlx);
        assert_eq!(apple_cfg.quantization, "4bit");
        assert_eq!(apple_cfg.max_model_len, 8192);
        assert_eq!(apple_cfg.gpu_profile, "apple_silicon");
        assert_eq!(apple_cfg.served_model_name, "panyaforge-brain-upstream");
        assert_eq!(apple_cfg.host, "127.0.0.1");
        assert_eq!(apple_cfg.port, 8000);
        assert_eq!(apple_cfg.model_path, "scb10x/typhoon2.1-gemma3-4b");

        // 2. NVIDIA RTX 4090 24GB -> SGLang with RadixAttention prefix caching
        let rtx4090_cfg =
            recommend_serving_for_second_brain(&rtx_hw(), "  Qwen/Qwen2.5-7B-Instruct  ");
        assert_eq!(rtx4090_cfg.engine, DeployEngine::Sglang);
        assert!(rtx4090_cfg.enable_prefix_caching);
        assert_eq!(rtx4090_cfg.max_model_len, 8192);
        assert_eq!(rtx4090_cfg.served_model_name, "panyaforge-brain-upstream");
        assert_eq!(rtx4090_cfg.host, "127.0.0.1");
        assert_eq!(rtx4090_cfg.port, 8000);
        assert_eq!(rtx4090_cfg.model_path, "Qwen/Qwen2.5-7B-Instruct");

        // 3. NVIDIA RTX 3060 12GB -> vLLM
        let rtx3060_hw = make_hw(
            false,
            true,
            false,
            vec![GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA GeForce RTX 3060".to_string(),
                vram_gb: 12.0,
                compute_capability: Some("8.6".to_string()),
                driver_or_cuda: Some("550.54.15".to_string()),
            }],
            vec!["vllm"],
        );
        let rtx3060_cfg = recommend_serving_for_second_brain(&rtx3060_hw, "");
        assert_eq!(rtx3060_cfg.engine, DeployEngine::Vllm);
        assert!(rtx3060_cfg.enable_prefix_caching);
        assert_eq!(rtx3060_cfg.max_model_len, 8192);
        assert_eq!(rtx3060_cfg.served_model_name, "panyaforge-brain-upstream");
        assert_eq!(rtx3060_cfg.host, "127.0.0.1");
        assert_eq!(rtx3060_cfg.port, 8000);
        assert_eq!(rtx3060_cfg.model_path, "scb10x/typhoon2.1-gemma3-4b");

        // 4. AMD ROCm -> vLLM
        let rocm_cfg =
            recommend_serving_for_second_brain(&rocm_hw(), "scb10x/llama3.2-typhoon2-3b-instruct");
        assert_eq!(rocm_cfg.engine, DeployEngine::Vllm);
        assert_eq!(rocm_cfg.gpu_profile, "rocm");
        assert!(rocm_cfg.enable_prefix_caching);
        assert_eq!(rocm_cfg.max_model_len, 8192);
        assert_eq!(rocm_cfg.served_model_name, "panyaforge-brain-upstream");
        assert_eq!(rocm_cfg.host, "127.0.0.1");
        assert_eq!(rocm_cfg.port, 8000);
        assert_eq!(rocm_cfg.model_path, "scb10x/llama3.2-typhoon2-3b-instruct");

        // 5. CPU / Intel -> llama.cpp q4_k_m, 8192 ctx
        let cpu_cfg = recommend_serving_for_second_brain(&cpu_hw(), "");
        assert_eq!(cpu_cfg.engine, DeployEngine::LlamaCpp);
        assert_eq!(cpu_cfg.quantization, "q4_k_m");
        assert_eq!(cpu_cfg.max_model_len, 8192);
        assert_eq!(cpu_cfg.gpu_profile, "cpu");
        assert_eq!(cpu_cfg.served_model_name, "panyaforge-brain-upstream");
        assert_eq!(cpu_cfg.host, "127.0.0.1");
        assert_eq!(cpu_cfg.port, 8000);
        assert_eq!(cpu_cfg.model_path, "scb10x/typhoon2.1-gemma3-4b");
    }
}
