use crate::hardware::estimate_model_vram_gb;
use crate::types::{DeployArtifactPlan, DeployConfig, GpuDeviceInfo, HardwareInfo};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HardwareFamily {
    NvidiaAdaHopperBlackwell,
    NvidiaAmpere,
    NvidiaGeneric,
    AmdRocm,
    AppleSilicon,
    CpuOnly,
}

#[derive(Debug, Clone)]
struct TargetHardwareProfile {
    label: String,
    family: HardwareFamily,
    per_gpu_vram_gb: f64,
    detected_gpu_count: usize,
    supports_native_fp8: bool,
    is_tight_consumer_12g: bool,
    is_consumer_rtx: bool,
}

impl TargetHardwareProfile {
    fn total_vram_gb(&self, tensor_parallel: u32) -> f64 {
        if !self.per_gpu_vram_gb.is_finite() || self.per_gpu_vram_gb <= 0.0 {
            0.0
        } else {
            ((self.per_gpu_vram_gb * (tensor_parallel.max(1) as f64)) * 10.0).round() / 10.0
        }
    }

    fn is_rocm(&self) -> bool {
        self.family == HardwareFamily::AmdRocm
    }

    fn is_nvidia(&self) -> bool {
        matches!(
            self.family,
            HardwareFamily::NvidiaAdaHopperBlackwell
                | HardwareFamily::NvidiaAmpere
                | HardwareFamily::NvidiaGeneric
        )
    }
}

/// Build a production vLLM quantization, serving, and Docker deployment plan
/// tailored to NVIDIA RTX (3060/3090/4070/4090/5090), L40S, H100, and AMD ROCm.
pub fn build_vllm_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let target = resolve_target_hardware(cfg, hw);
    let tp = cfg.tensor_parallel.max(1);
    let host = if cfg.host.trim().is_empty() {
        "127.0.0.1"
    } else {
        cfg.host.trim()
    };
    let port = if cfg.port == 0 { 8000 } else { cfg.port };
    let served_name = if cfg.served_model_name.trim().is_empty() {
        "panyaforge-model"
    } else {
        cfg.served_model_name.trim()
    };
    let max_model_len = if cfg.max_model_len == 0 {
        8192
    } else {
        cfg.max_model_len
    };
    let gpu_mem_util = if cfg.gpu_memory_utilization.is_finite() && cfg.gpu_memory_utilization > 0.0
    {
        cfg.gpu_memory_utilization.clamp(0.10, 0.98)
    } else {
        0.90
    };

    let (effective_quant, auto_quant_reason) =
        select_quantization(cfg, &target, tp, gpu_mem_util);

    let estimated_vram_gb = estimate_model_vram_gb(&cfg.model_path, &effective_quant);
    let total_vram_gb = target.total_vram_gb(tp);

    let adapter_path = cfg
        .adapter_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let lora_active = cfg.enable_lora && adapter_path.is_some();
    let lora_module_name = format!("{}-lora", sanitize_identifier(served_name));
    let tool_parser = infer_tool_call_parser(&cfg.model_path);
    let reasoning_parser = infer_reasoning_parser(&cfg.model_path);

    let quantize_commands = build_quantize_commands(&cfg.model_path, &effective_quant);

    let serve_args = build_vllm_serve_args(
        host,
        port,
        served_name,
        max_model_len,
        gpu_mem_util,
        tp,
        &effective_quant,
        &target,
        cfg.enable_prefix_caching,
        lora_active.then_some((lora_module_name.as_str(), adapter_path.unwrap_or_default())),
        cfg.enable_tool_calling.then_some(tool_parser),
        reasoning_parser,
    );
    let serve_command = format!(
        "vllm serve {} {}",
        shell_quote(&cfg.model_path),
        serve_args
            .iter()
            .map(|a| shell_quote(a))
            .collect::<Vec<_>>()
            .join(" ")
    );

    let docker_command = build_docker_command(
        &cfg.model_path,
        port,
        served_name,
        max_model_len,
        gpu_mem_util,
        tp,
        &effective_quant,
        &target,
        cfg.enable_prefix_caching,
        lora_active.then_some((lora_module_name.as_str(), adapter_path.unwrap_or_default())),
        cfg.enable_tool_calling.then_some(tool_parser),
        reasoning_parser,
    );

    let client_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };
    let openai_endpoint = format!("http://{client_host}:{port}/v1");

    let mut config_files = BTreeMap::new();
    config_files.insert(
        "serve_vllm.sh".to_string(),
        render_serve_script(
            &target.label,
            &effective_quant,
            estimated_vram_gb,
            &openai_endpoint,
            &quantize_commands,
            &serve_command,
        ),
    );
    config_files.insert(
        "docker-compose.vllm.yml".to_string(),
        render_docker_compose(
            &cfg.model_path,
            port,
            served_name,
            max_model_len,
            gpu_mem_util,
            tp,
            &effective_quant,
            &target,
            cfg.enable_prefix_caching,
            lora_active.then_some((lora_module_name.as_str(), adapter_path.unwrap_or_default())),
            cfg.enable_tool_calling.then_some(tool_parser),
            reasoning_parser,
        ),
    );
    config_files.insert(
        "vllm_env.env".to_string(),
        render_env_file(
            host,
            port,
            served_name,
            &effective_quant,
            &target,
            tp,
            lora_active,
        ),
    );

    let (notes_en, notes_th) = build_bilingual_notes(
        served_name,
        &target,
        tp,
        gpu_mem_util,
        &effective_quant,
        auto_quant_reason.as_deref(),
        estimated_vram_gb,
        total_vram_gb,
        lora_active.then_some(lora_module_name.as_str()),
        cfg.enable_tool_calling.then_some(tool_parser),
        reasoning_parser,
        &quantize_commands,
    );

    DeployArtifactPlan {
        engine: "vllm".to_string(),
        title: format!("vLLM Production Serving Plan — {served_name} ({})", target.label),
        target_hardware: target.label,
        estimated_vram_gb,
        quantize_commands,
        serve_command,
        docker_command,
        openai_endpoint,
        config_files,
        saved_dir: None,
        notes_en,
        notes_th,
    }
}

fn resolve_target_hardware(cfg: &DeployConfig, hw: &HardwareInfo) -> TargetHardwareProfile {
    let profile = cfg
        .gpu_profile
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");

    match profile.as_str() {
        "rtx_3060_12g" | "rtx_3060" => TargetHardwareProfile {
            label: "NVIDIA GeForce RTX 3060 (12.0 GB, Ampere sm_86)".to_string(),
            family: HardwareFamily::NvidiaAmpere,
            per_gpu_vram_gb: 12.0,
            detected_gpu_count: 1,
            supports_native_fp8: false,
            is_tight_consumer_12g: true,
            is_consumer_rtx: true,
        },
        "rtx_3090_24g" | "rtx_3090" => TargetHardwareProfile {
            label: "NVIDIA GeForce RTX 3090 (24.0 GB, Ampere sm_86)".to_string(),
            family: HardwareFamily::NvidiaAmpere,
            per_gpu_vram_gb: 24.0,
            detected_gpu_count: 1,
            supports_native_fp8: false,
            is_tight_consumer_12g: false,
            is_consumer_rtx: true,
        },
        "rtx_4070_12g" | "rtx_4070" => TargetHardwareProfile {
            label: "NVIDIA GeForce RTX 4070 (12.0 GB, Ada sm_89)".to_string(),
            family: HardwareFamily::NvidiaAdaHopperBlackwell,
            per_gpu_vram_gb: 12.0,
            detected_gpu_count: 1,
            supports_native_fp8: true,
            is_tight_consumer_12g: true,
            is_consumer_rtx: true,
        },
        "rtx_4090_24g" | "rtx_4090" => TargetHardwareProfile {
            label: "NVIDIA GeForce RTX 4090 (24.0 GB, Ada sm_89)".to_string(),
            family: HardwareFamily::NvidiaAdaHopperBlackwell,
            per_gpu_vram_gb: 24.0,
            detected_gpu_count: 1,
            supports_native_fp8: true,
            is_tight_consumer_12g: false,
            is_consumer_rtx: true,
        },
        "rtx_5090_32g" | "rtx_5090" => TargetHardwareProfile {
            label: "NVIDIA GeForce RTX 5090 (32.0 GB, Blackwell sm_120)".to_string(),
            family: HardwareFamily::NvidiaAdaHopperBlackwell,
            per_gpu_vram_gb: 32.0,
            detected_gpu_count: 1,
            supports_native_fp8: true,
            is_tight_consumer_12g: false,
            is_consumer_rtx: true,
        },
        "l40s_48g" | "l40s" => TargetHardwareProfile {
            label: "NVIDIA L40S (48.0 GB, Ada sm_89)".to_string(),
            family: HardwareFamily::NvidiaAdaHopperBlackwell,
            per_gpu_vram_gb: 48.0,
            detected_gpu_count: 1,
            supports_native_fp8: true,
            is_tight_consumer_12g: false,
            is_consumer_rtx: false,
        },
        "h100_80g" | "h100" => TargetHardwareProfile {
            label: "NVIDIA H100 (80.0 GB, Hopper sm_90)".to_string(),
            family: HardwareFamily::NvidiaAdaHopperBlackwell,
            per_gpu_vram_gb: 80.0,
            detected_gpu_count: 1,
            supports_native_fp8: true,
            is_tight_consumer_12g: false,
            is_consumer_rtx: false,
        },
        "rocm" | "amd" | "amd_rocm" => build_rocm_profile_from_hw(hw),
        "apple_silicon" => TargetHardwareProfile {
            label: format!(
                "Apple Silicon ({:.1} GB Unified — vLLM CPU fallback)",
                (hw.system_ram_gb * 0.75).max(8.0)
            ),
            family: HardwareFamily::AppleSilicon,
            per_gpu_vram_gb: (hw.system_ram_gb * 0.75).max(8.0),
            detected_gpu_count: 1,
            supports_native_fp8: false,
            is_tight_consumer_12g: false,
            is_consumer_rtx: false,
        },
        "cpu" => TargetHardwareProfile {
            label: format!("CPU-only Host ({:.1} GB RAM)", hw.system_ram_gb),
            family: HardwareFamily::CpuOnly,
            per_gpu_vram_gb: 0.0,
            detected_gpu_count: 0,
            supports_native_fp8: false,
            is_tight_consumer_12g: false,
            is_consumer_rtx: false,
        },
        _ => resolve_auto_hardware(hw),
    }
}

fn resolve_auto_hardware(hw: &HardwareInfo) -> TargetHardwareProfile {
    let nvidia_gpus: Vec<&GpuDeviceInfo> = hw
        .gpus
        .iter()
        .filter(|g| g.vendor.eq_ignore_ascii_case("nvidia"))
        .collect();

    if let Some(primary) = nvidia_gpus.first() {
        return classify_nvidia_gpu(primary, nvidia_gpus.len());
    }

    if hw.has_nvidia_rtx {
        return TargetHardwareProfile {
            label: "NVIDIA CUDA GPU (auto-detected)".to_string(),
            family: HardwareFamily::NvidiaGeneric,
            per_gpu_vram_gb: 0.0,
            detected_gpu_count: 1,
            supports_native_fp8: false,
            is_tight_consumer_12g: false,
            is_consumer_rtx: true,
        };
    }

    let has_amd_gpu = hw
        .gpus
        .iter()
        .any(|g| g.vendor.eq_ignore_ascii_case("amd"));
    if hw.has_amd_rocm || has_amd_gpu {
        return build_rocm_profile_from_hw(hw);
    }

    if hw.is_apple_silicon {
        let unified = hw
            .gpus
            .iter()
            .find(|g| g.vendor.eq_ignore_ascii_case("apple"))
            .map(|g| g.vram_gb)
            .filter(|v| *v > 0.0)
            .unwrap_or_else(|| (hw.system_ram_gb * 0.75).max(8.0));
        return TargetHardwareProfile {
            label: format!("Apple Silicon ({unified:.1} GB Unified — vLLM CPU fallback)"),
            family: HardwareFamily::AppleSilicon,
            per_gpu_vram_gb: unified,
            detected_gpu_count: 1,
            supports_native_fp8: false,
            is_tight_consumer_12g: false,
            is_consumer_rtx: false,
        };
    }

    TargetHardwareProfile {
        label: "NVIDIA CUDA Target (no local GPU detected)".to_string(),
        family: HardwareFamily::NvidiaGeneric,
        per_gpu_vram_gb: 0.0,
        detected_gpu_count: 0,
        supports_native_fp8: false,
        is_tight_consumer_12g: false,
        is_consumer_rtx: false,
    }
}

fn classify_nvidia_gpu(gpu: &GpuDeviceInfo, count: usize) -> TargetHardwareProfile {
    let lower = gpu.name.to_ascii_lowercase();
    let cc_num = gpu
        .compute_capability
        .as_deref()
        .and_then(parse_compute_capability);

    let native_fp8_by_cc = cc_num.is_some_and(|cc| cc >= 8.9);
    let native_fp8_by_name = lower.contains("4090")
        || lower.contains("4080")
        || lower.contains("4070")
        || lower.contains("4060")
        || lower.contains("5090")
        || lower.contains("5080")
        || lower.contains("5070")
        || lower.contains("l40")
        || lower.contains("h100")
        || lower.contains("h200")
        || lower.contains("b100")
        || lower.contains("b200")
        || lower.contains("ada");

    let ampere_by_cc = cc_num.is_some_and(|cc| (8.0..8.9).contains(&cc));
    let ampere_by_name = lower.contains("3060")
        || lower.contains("3070")
        || lower.contains("3080")
        || lower.contains("3090")
        || lower.contains("a100")
        || lower.contains("a40")
        || lower.contains("a30")
        || lower.contains("a10")
        || lower.contains("a6000");

    let supports_native_fp8 = native_fp8_by_cc || (!ampere_by_cc && native_fp8_by_name);
    let family = if supports_native_fp8 {
        HardwareFamily::NvidiaAdaHopperBlackwell
    } else if ampere_by_cc || ampere_by_name {
        HardwareFamily::NvidiaAmpere
    } else {
        HardwareFamily::NvidiaGeneric
    };

    let is_consumer_rtx = lower.contains("geforce")
        || lower.contains("3060")
        || lower.contains("3070")
        || lower.contains("3080")
        || lower.contains("3090")
        || lower.contains("4060")
        || lower.contains("4070")
        || lower.contains("4080")
        || lower.contains("4090")
        || lower.contains("5070")
        || lower.contains("5080")
        || lower.contains("5090");

    let is_tight_consumer_12g =
        is_consumer_rtx && gpu.vram_gb > 0.0 && gpu.vram_gb <= 12.5;

    let arch_tag = match (gpu.compute_capability.as_deref(), family) {
        (Some(cc), HardwareFamily::NvidiaAdaHopperBlackwell) => {
            format!("Ada/Hopper/Blackwell sm_{}", cc.replace('.', ""))
        }
        (Some(cc), HardwareFamily::NvidiaAmpere) => {
            format!("Ampere sm_{}", cc.replace('.', ""))
        }
        (Some(cc), _) => format!("sm_{}", cc.replace('.', "")),
        (None, HardwareFamily::NvidiaAdaHopperBlackwell) => "Ada/Hopper/Blackwell".to_string(),
        (None, HardwareFamily::NvidiaAmpere) => "Ampere".to_string(),
        (None, _) => "CUDA".to_string(),
    };

    let count_prefix = if count > 1 {
        format!("{count}x ")
    } else {
        String::new()
    };
    let label = if gpu.vram_gb > 0.0 {
        format!("{count_prefix}{} ({:.1} GB, {arch_tag})", gpu.name, gpu.vram_gb)
    } else {
        format!("{count_prefix}{} ({arch_tag})", gpu.name)
    };

    TargetHardwareProfile {
        label,
        family,
        per_gpu_vram_gb: gpu.vram_gb,
        detected_gpu_count: count,
        supports_native_fp8,
        is_tight_consumer_12g,
        is_consumer_rtx,
    }
}

fn build_rocm_profile_from_hw(hw: &HardwareInfo) -> TargetHardwareProfile {
    let amd_gpus: Vec<&GpuDeviceInfo> = hw
        .gpus
        .iter()
        .filter(|g| g.vendor.eq_ignore_ascii_case("amd"))
        .collect();

    if let Some(primary) = amd_gpus.first() {
        let lower = primary.name.to_ascii_lowercase();
        let vram = if primary.vram_gb > 0.0 {
            primary.vram_gb
        } else if lower.contains("mi300") || lower.contains("mi325") {
            192.0
        } else if lower.contains("mi250") {
            64.0
        } else {
            24.0
        };
        let count_prefix = if amd_gpus.len() > 1 {
            format!("{}x ", amd_gpus.len())
        } else {
            String::new()
        };
        return TargetHardwareProfile {
            label: format!("{count_prefix}{} ({vram:.1} GB, AMD ROCm)", primary.name),
            family: HardwareFamily::AmdRocm,
            per_gpu_vram_gb: vram,
            detected_gpu_count: amd_gpus.len(),
            supports_native_fp8: lower.contains("mi300") || lower.contains("mi325"),
            is_tight_consumer_12g: false,
            is_consumer_rtx: false,
        };
    }

    TargetHardwareProfile {
        label: "AMD ROCm GPU (24.0 GB profile, ROCm)".to_string(),
        family: HardwareFamily::AmdRocm,
        per_gpu_vram_gb: 24.0,
        detected_gpu_count: 1,
        supports_native_fp8: false,
        is_tight_consumer_12g: false,
        is_consumer_rtx: false,
    }
}

fn parse_compute_capability(raw: &str) -> Option<f64> {
    let cleaned = raw
        .trim()
        .to_ascii_lowercase()
        .trim_start_matches("sm_")
        .to_string();
    if let Ok(v) = cleaned.parse::<f64>() {
        if !v.is_finite() {
            return None;
        }
        if v >= 50.0 {
            return Some(v / 10.0);
        }
        return Some(v);
    }
    None
}

fn select_quantization(
    cfg: &DeployConfig,
    target: &TargetHardwareProfile,
    tp: u32,
    gpu_mem_util: f64,
) -> (String, Option<String>) {
    let req = cfg
        .quantization
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");

    if !req.is_empty() && req != "auto" {
        let normalized = match req.as_str() {
            "int4_awq" => "awq".to_string(),
            "full" | "none" => "none".to_string(),
            other => other.to_string(),
        };
        return (normalized, None);
    }

    let model_lower = cfg.model_path.to_ascii_lowercase();
    if model_lower.contains("awq") {
        return (
            "awq".to_string(),
            Some("detected pre-quantized AWQ checkpoint from model path".to_string()),
        );
    }
    if model_lower.contains("gptq") {
        return (
            "gptq".to_string(),
            Some("detected pre-quantized GPTQ checkpoint from model path".to_string()),
        );
    }
    if model_lower.contains("fp8") && (target.supports_native_fp8 || target.is_rocm()) {
        return (
            "fp8".to_string(),
            Some("detected pre-quantized FP8 checkpoint from model path".to_string()),
        );
    }

    let total_vram = target.total_vram_gb(tp);
    let usable_vram = total_vram * gpu_mem_util;

    match target.family {
        HardwareFamily::NvidiaAdaHopperBlackwell => {
            let fp8_vram = estimate_model_vram_gb(&cfg.model_path, "fp8");
            if total_vram > 0.0 && fp8_vram > usable_vram {
                (
                    "awq".to_string(),
                    Some(format!(
                        "VRAM is tight for FP8 ({fp8_vram:.1} GB > {usable_vram:.1} GB usable); selected AWQ 4-bit"
                    )),
                )
            } else {
                (
                    "fp8".to_string(),
                    Some(
                        "Ada/Hopper/Blackwell (sm_89+) supports fast native FP8 weights & KV cache"
                            .to_string(),
                    ),
                )
            }
        }
        HardwareFamily::NvidiaAmpere => (
            "awq".to_string(),
            Some(
                "Ampere (sm_80/86) lacks native FP8 Tensor Cores; selected AWQ 4-bit (Marlin kernel)"
                    .to_string(),
            ),
        ),
        HardwareFamily::NvidiaGeneric => (
            "awq".to_string(),
            Some("selected AWQ 4-bit for broad NVIDIA CUDA compatibility and low VRAM".to_string()),
        ),
        HardwareFamily::AmdRocm => {
            let bf16_vram = estimate_model_vram_gb(&cfg.model_path, "bf16");
            if total_vram > 0.0 && bf16_vram > usable_vram {
                (
                    "fp8".to_string(),
                    Some(format!(
                        "BF16 needs ~{bf16_vram:.1} GB (> {usable_vram:.1} GB usable on ROCm); selected FP8"
                    )),
                )
            } else {
                (
                    "bf16".to_string(),
                    Some("selected native BF16 on AMD ROCm for maximum accuracy and stability".to_string()),
                )
            }
        }
        HardwareFamily::AppleSilicon | HardwareFamily::CpuOnly => (
            "none".to_string(),
            Some("unquantized fallback (vLLM on Apple Silicon/CPU lacks CUDA/ROCm kernels)".to_string()),
        ),
    }
}

fn is_quantized_flag(quant: &str) -> bool {
    !matches!(quant, "" | "none" | "bf16" | "fp16" | "fp32" | "full")
}

fn infer_tool_call_parser(model_path: &str) -> &'static str {
    let lower = model_path.to_ascii_lowercase();
    if lower.contains("qwen") || lower.contains("typhoon") {
        return "hermes";
    }
    if lower.contains("llama-3")
        || lower.contains("llama3")
        || lower.contains("llama_3")
        || lower.contains("meta-llama")
    {
        return "llama3_json";
    }
    if lower.contains("mistral") || lower.contains("mixtral") {
        return "mistral";
    }
    "hermes"
}

fn infer_reasoning_parser(model_path: &str) -> Option<&'static str> {
    let lower = model_path.to_ascii_lowercase();
    if lower.contains("deepseek-r1")
        || lower.contains("deepseek_r1")
        || lower.contains("r1-distill")
        || lower.contains("r1_distill")
        || lower.contains("qwq")
    {
        Some("deepseek_r1")
    } else {
        None
    }
}

fn recommended_max_num_seqs(target: &TargetHardwareProfile, tp: u32) -> u32 {
    if matches!(
        target.family,
        HardwareFamily::AppleSilicon | HardwareFamily::CpuOnly
    ) {
        return 16;
    }
    let total_vram = target.total_vram_gb(tp);
    if total_vram <= 0.0 {
        32
    } else if total_vram <= 12.5 {
        16
    } else if total_vram <= 16.5 {
        32
    } else if total_vram <= 24.5 {
        64
    } else if total_vram <= 48.5 {
        128
    } else {
        256
    }
}

fn build_quantize_commands(model_path: &str, quant: &str) -> Vec<String> {
    if !is_quantized_flag(quant) {
        return Vec::new();
    }

    let lower = model_path.to_ascii_lowercase();
    let slug = sanitize_identifier(model_path.rsplit('/').next().unwrap_or(model_path));
    let py_model = escape_py_single_in_bash_double(model_path);

    match quant {
        "fp8" => {
            if lower.contains("fp8") {
                return Vec::new();
            }
            let out_dir = format!("./quantized/{slug}-fp8");
            vec![
                "pip install -U llmcompressor".to_string(),
                format!(
                    "python3 -c \"from llmcompressor import oneshot; from llmcompressor.modifiers.quantization import QuantizationModifier; oneshot(model='{py_model}', output_dir='{out_dir}', recipe=QuantizationModifier(targets='Linear', scheme='FP8_DYNAMIC', ignore=['lm_head']))\""
                ),
            ]
        }
        "awq" | "awq_marlin" => {
            if lower.contains("awq") {
                return Vec::new();
            }
            let out_dir = format!("./quantized/{slug}-awq");
            vec![
                "pip install -U autoawq".to_string(),
                format!(
                    "python3 -c \"from awq import AutoAWQForCausalLM; from transformers import AutoTokenizer; m=AutoAWQForCausalLM.from_pretrained('{py_model}'); t=AutoTokenizer.from_pretrained('{py_model}'); m.quantize(t, quant_config={{'zero_point': True, 'q_group_size': 128, 'w_bit': 4, 'version': 'GEMM'}}); m.save_quantized('{out_dir}'); t.save_pretrained('{out_dir}')\""
                ),
            ]
        }
        "gptq" | "gptq_marlin" => {
            if lower.contains("gptq") {
                return Vec::new();
            }
            let out_dir = format!("./quantized/{slug}-gptq");
            vec![
                "pip install -U llmcompressor".to_string(),
                format!(
                    "python3 -c \"from llmcompressor import oneshot; from llmcompressor.modifiers.quantization import GPTQModifier; oneshot(model='{py_model}', dataset='open_platypus', output_dir='{out_dir}', recipe=GPTQModifier(targets='Linear', scheme='W4A16', ignore=['lm_head']))\""
                ),
            ]
        }
        _ => Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_vllm_serve_args(
    host: &str,
    port: u16,
    served_name: &str,
    max_model_len: u32,
    gpu_mem_util: f64,
    tp: u32,
    effective_quant: &str,
    target: &TargetHardwareProfile,
    enable_prefix_caching: bool,
    lora: Option<(&str, &str)>,
    tool_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Vec<String> {
    let max_num_seqs = recommended_max_num_seqs(target, tp);
    let mut args = vec![
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "--served-model-name".to_string(),
        served_name.to_string(),
        "--max-model-len".to_string(),
        max_model_len.to_string(),
        "--max-num-seqs".to_string(),
        max_num_seqs.to_string(),
        "--gpu-memory-utilization".to_string(),
        format!("{gpu_mem_util:.2}"),
        "--tensor-parallel-size".to_string(),
        tp.to_string(),
    ];

    if is_quantized_flag(effective_quant) {
        args.push("--quantization".to_string());
        args.push(effective_quant.to_string());
        if effective_quant == "fp8" && target.supports_native_fp8 {
            args.push("--kv-cache-dtype".to_string());
            args.push("fp8".to_string());
        }
    } else if effective_quant == "bf16" {
        args.push("--dtype".to_string());
        args.push("bfloat16".to_string());
    } else if effective_quant == "fp16" {
        args.push("--dtype".to_string());
        args.push("half".to_string());
    }

    if enable_prefix_caching {
        args.push("--enable-prefix-caching".to_string());
    }

    if target.is_nvidia() || target.is_rocm() {
        args.push("--enable-chunked-prefill".to_string());
    }

    if let Some((lora_name, lora_path)) = lora {
        args.push("--enable-lora".to_string());
        args.push("--lora-modules".to_string());
        args.push(format!("{lora_name}={lora_path}"));
    }

    if let Some(parser) = tool_parser {
        args.push("--enable-auto-tool-choice".to_string());
        args.push("--tool-call-parser".to_string());
        args.push(parser.to_string());
    }

    if let Some(parser) = reasoning_parser {
        args.push("--enable-reasoning".to_string());
        args.push("--reasoning-parser".to_string());
        args.push(parser.to_string());
    }

    if target.is_tight_consumer_12g {
        args.push("--enforce-eager".to_string());
    }

    args
}

#[allow(clippy::too_many_arguments)]
fn build_docker_command(
    model_path: &str,
    port: u16,
    served_name: &str,
    max_model_len: u32,
    gpu_mem_util: f64,
    tp: u32,
    effective_quant: &str,
    target: &TargetHardwareProfile,
    enable_prefix_caching: bool,
    lora: Option<(&str, &str)>,
    tool_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<String> {
    if matches!(
        target.family,
        HardwareFamily::AppleSilicon | HardwareFamily::CpuOnly
    ) {
        return None;
    }

    let container_lora = lora.map(|(name, _)| (name, "/adapters/lora"));
    let container_args = build_vllm_serve_args(
        "0.0.0.0",
        port,
        served_name,
        max_model_len,
        gpu_mem_util,
        tp,
        effective_quant,
        target,
        enable_prefix_caching,
        container_lora,
        tool_parser,
        reasoning_parser,
    );
    let quoted_args = container_args
        .iter()
        .map(|a| shell_quote(a))
        .collect::<Vec<_>>()
        .join(" ");

    let lora_mount = lora
        .map(|(_, host_path)| {
            format!(
                " -v {}",
                shell_quote(&format!("{host_path}:/adapters/lora:ro"))
            )
        })
        .unwrap_or_default();

    let lora_env = if lora.is_some() {
        " -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=true"
    } else {
        ""
    };

    if target.is_rocm() {
        Some(format!(
            "docker run --rm --ipc=host --device=/dev/kfd --device=/dev/dri --group-add=video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined -p {port}:{port} -v \"${{HOME}}/.cache/huggingface:/root/.cache/huggingface\"{lora_mount} -e HF_TOKEN=\"${{HF_TOKEN:-}}\"{lora_env} rocm/vllm:latest vllm serve {} {quoted_args}",
            shell_quote(model_path),
        ))
    } else {
        Some(format!(
            "docker run --rm --gpus all --ipc=host -p {port}:{port} -v \"${{HOME}}/.cache/huggingface:/root/.cache/huggingface\"{lora_mount} -e HF_TOKEN=\"${{HF_TOKEN:-}}\"{lora_env} vllm/vllm-openai:latest --model {} {quoted_args}",
            shell_quote(model_path),
        ))
    }
}

fn render_serve_script(
    target_label: &str,
    effective_quant: &str,
    estimated_vram_gb: f64,
    openai_endpoint: &str,
    quantize_commands: &[String],
    serve_command: &str,
) -> String {
    let mut out = String::new();
    out.push_str("#!/usr/bin/env bash\n");
    out.push_str("set -euo pipefail\n\n");
    out.push_str("# PanyaForge — Production vLLM Serve Script\n");
    out.push_str(&format!(
        "# Target Hardware : {}\n",
        sanitize_comment(target_label)
    ));
    out.push_str(&format!(
        "# Quantization    : {}\n",
        sanitize_comment(effective_quant)
    ));
    out.push_str(&format!("# Estimated VRAM  : {estimated_vram_gb:.1} GB\n"));
    out.push_str(&format!(
        "# OpenAI Endpoint : {}\n\n",
        sanitize_comment(openai_endpoint)
    ));
    out.push_str("SCRIPT_DIR=\"$(cd -- \"$(dirname -- \"${BASH_SOURCE[0]}\")\" && pwd)\"\n");
    out.push_str("if [[ -f \"${SCRIPT_DIR}/vllm_env.env\" ]]; then\n");
    out.push_str("  set -a\n");
    out.push_str("  # shellcheck disable=SC1091\n");
    out.push_str("  source \"${SCRIPT_DIR}/vllm_env.env\"\n");
    out.push_str("  set +a\n");
    out.push_str("fi\n\n");

    if !quantize_commands.is_empty() {
        out.push_str("# Optional offline quantization preparation (run once if weights are not pre-quantized):\n");
        for cmd in quantize_commands {
            out.push_str(&format!("# {}\n", sanitize_comment(cmd)));
        }
        out.push('\n');
    }

    out.push_str(&format!("exec {serve_command}\n"));
    out
}

#[allow(clippy::too_many_arguments)]
fn render_docker_compose(
    model_path: &str,
    port: u16,
    served_name: &str,
    max_model_len: u32,
    gpu_mem_util: f64,
    tp: u32,
    effective_quant: &str,
    target: &TargetHardwareProfile,
    enable_prefix_caching: bool,
    lora: Option<(&str, &str)>,
    tool_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> String {
    let image = if target.is_rocm() {
        "rocm/vllm:latest"
    } else {
        "vllm/vllm-openai:latest"
    };

    let container_lora = lora.map(|(name, _)| (name, "/adapters/lora"));
    let args = build_vllm_serve_args(
        "0.0.0.0",
        port,
        served_name,
        max_model_len,
        gpu_mem_util,
        tp,
        effective_quant,
        target,
        enable_prefix_caching,
        container_lora,
        tool_parser,
        reasoning_parser,
    );

    let mut cmd_items = Vec::new();
    if target.is_rocm() {
        cmd_items.push("vllm".to_string());
        cmd_items.push("serve".to_string());
        cmd_items.push(model_path.to_string());
    } else {
        cmd_items.push("--model".to_string());
        cmd_items.push(model_path.to_string());
    }
    cmd_items.extend(args);

    let mut yaml = String::new();
    yaml.push_str("services:\n");
    yaml.push_str("  vllm:\n");
    yaml.push_str(&format!("    image: {image}\n"));
    yaml.push_str("    container_name: panyaforge-vllm\n");
    yaml.push_str("    ipc: host\n");
    yaml.push_str("    restart: unless-stopped\n");
    yaml.push_str("    env_file:\n");
    yaml.push_str("      - ./vllm_env.env\n");
    yaml.push_str("    ports:\n");
    yaml.push_str(&format!("      - \"${{VLLM_PORT:-{port}}}:{port}\"\n"));
    yaml.push_str("    volumes:\n");
    yaml.push_str("      - \"${HOME}/.cache/huggingface:/root/.cache/huggingface\"\n");
    if let Some((_, host_path)) = lora {
        if host_path.contains(':') {
            yaml.push_str("      - type: bind\n");
            yaml.push_str(&format!("        source: \"{}\"\n", yaml_escape(host_path)));
            yaml.push_str("        target: /adapters/lora\n");
            yaml.push_str("        read_only: true\n");
        } else {
            yaml.push_str(&format!(
                "      - \"{}:/adapters/lora:ro\"\n",
                yaml_escape(host_path)
            ));
        }
    }

    if target.is_rocm() {
        yaml.push_str("    devices:\n");
        yaml.push_str("      - /dev/kfd\n");
        yaml.push_str("      - /dev/dri\n");
        yaml.push_str("    group_add:\n");
        yaml.push_str("      - video\n");
        yaml.push_str("    cap_add:\n");
        yaml.push_str("      - SYS_PTRACE\n");
        yaml.push_str("    security_opt:\n");
        yaml.push_str("      - seccomp=unconfined\n");
    } else if target.is_nvidia() {
        yaml.push_str("    deploy:\n");
        yaml.push_str("      resources:\n");
        yaml.push_str("        reservations:\n");
        yaml.push_str("          devices:\n");
        yaml.push_str("            - driver: nvidia\n");
        if tp > 1 {
            yaml.push_str(&format!("              count: {tp}\n"));
        } else {
            yaml.push_str("              count: all\n");
        }
        yaml.push_str("              capabilities: [gpu]\n");
    }

    yaml.push_str("    command:\n");
    for item in cmd_items {
        yaml.push_str(&format!("      - \"{}\"\n", yaml_escape(&item)));
    }

    yaml
}

fn render_env_file(
    host: &str,
    port: u16,
    served_name: &str,
    effective_quant: &str,
    target: &TargetHardwareProfile,
    tp: u32,
    lora_active: bool,
) -> String {
    let mut env = String::new();
    env.push_str("# PanyaForge — vLLM Environment Configuration\n");
    env.push_str(&format!(
        "# Target: {} | Quantization: {}\n",
        sanitize_comment(&target.label),
        sanitize_comment(effective_quant)
    ));
    env.push_str("HF_TOKEN=\n");
    env.push_str("HF_HOME=${HOME}/.cache/huggingface\n");
    env.push_str(&format!("VLLM_HOST={}\n", shell_quote(host)));
    env.push_str(&format!("VLLM_PORT={port}\n"));
    env.push_str(&format!(
        "VLLM_SERVED_MODEL_NAME={}\n",
        shell_quote(served_name)
    ));
    env.push_str("VLLM_LOGGING_LEVEL=INFO\n");

    if lora_active {
        env.push_str("VLLM_ALLOW_RUNTIME_LORA_UPDATING=true\n");
    }

    if target.is_tight_consumer_12g {
        env.push_str("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n");
    }

    if target.is_consumer_rtx && tp > 1 {
        env.push_str("# Uncomment if consumer RTX multi-GPU PCIe P2P hangs during NCCL all-reduce:\n");
        env.push_str("# NCCL_P2P_DISABLE=1\n");
        env.push_str("# NCCL_IB_DISABLE=1\n");
    }

    if target.is_rocm() {
        env.push_str("VLLM_USE_TRITON_FLASH_ATTN=0\n");
        env.push_str("# For consumer RDNA3 GPUs (e.g., RX 7900 XTX), set GFX override if needed:\n");
        env.push_str("# HSA_OVERRIDE_GFX_VERSION=11.0.0\n");
    }

    env
}

#[allow(clippy::too_many_arguments)]
fn build_bilingual_notes(
    served_name: &str,
    target: &TargetHardwareProfile,
    tp: u32,
    gpu_mem_util: f64,
    effective_quant: &str,
    auto_quant_reason: Option<&str>,
    estimated_vram_gb: f64,
    total_vram_gb: f64,
    lora_name: Option<&str>,
    tool_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    quantize_commands: &[String],
) -> (Vec<String>, Vec<String>) {
    let mut en = Vec::new();
    let mut th = Vec::new();

    // 1. Hardware & quantization selection summary
    match target.family {
        HardwareFamily::NvidiaAdaHopperBlackwell => {
            en.push(format!(
                "NVIDIA Ada/Hopper/Blackwell target ({}): using '{}' quantization ({}).",
                target.label,
                effective_quant,
                auto_quant_reason.unwrap_or("explicitly requested")
            ));
            let th_summary = if effective_quant == "fp8" {
                format!(
                    "การ์ดจอ NVIDIA ตระกูล Ada/Hopper/Blackwell ({}): เลือกใช้ FP8 แบบ native (ทั้งน้ำหนักโมเดลและ KV Cache) เพื่อความเร็วสูงสุดและประหยัด VRAM บน RTX 40/50 Series, L40S และ H100",
                    target.label
                )
            } else if matches!(effective_quant, "awq" | "awq_marlin") {
                format!(
                    "การ์ดจอ NVIDIA ตระกูล Ada/Hopper/Blackwell ({}): เลือกใช้การควอนไทซ์แบบ '{}' (4-bit) เพื่อให้โมเดลพอดีกับ VRAM และรันได้ลื่นไหล (การ์ดจอตระกูลนี้รองรับ FP8 แบบ native ด้วยหากลดขนาดโมเดลหรือเพิ่ม GPU)",
                    target.label, effective_quant
                )
            } else {
                format!(
                    "การ์ดจอ NVIDIA ตระกูล Ada/Hopper/Blackwell ({}): เลือกใช้โหมด '{}' (การ์ดจอตระกูล RTX 40/50, L40S และ H100 รองรับ FP8 Tensor Core แบบ native)",
                    target.label, effective_quant
                )
            };
            th.push(th_summary);
        }
        HardwareFamily::NvidiaAmpere => {
            en.push(format!(
                "NVIDIA Ampere target ({}): using '{}' quantization ({}).",
                target.label,
                effective_quant,
                auto_quant_reason.unwrap_or("explicitly requested")
            ));
            th.push(format!(
                "การ์ดจอ NVIDIA ตระกูล Ampere ({}): เลือกใช้โหมด '{}' (RTX 3060/3090 และ A100 ไม่มี FP8 Tensor Core แบบ native จึงแนะนำ AWQ 4-bit ผ่าน Marlin kernel เพื่อประหยัด VRAM และรันได้เร็วที่สุด)",
                target.label, effective_quant
            ));
            if effective_quant == "fp8" {
                en.push(
                    "Note: FP8 is not natively accelerated on Ampere (sm_80/86); vLLM falls back to W8A16 Marlin kernels. Consider 'awq' for lower VRAM and faster decode."
                        .to_string(),
                );
                th.push(
                    "หมายเหตุ FP8 บน Ampere: การ์ดจอ RTX 30 Series / A100 (sm_80/86) ไม่รองรับ FP8 แบบ native ระบบ vLLM จะสลับไปใช้ Marlin W8A16 แทน แนะนำให้เปลี่ยนเป็น 'awq' เพื่อกิน VRAM น้อยลงและตอบเร็วขึ้น"
                        .to_string(),
                );
            }
        }
        HardwareFamily::NvidiaGeneric => {
            en.push(format!(
                "NVIDIA CUDA target ({}): using '{}' quantization.",
                target.label, effective_quant
            ));
            th.push(format!(
                "การ์ดจอ NVIDIA CUDA ({}): เลือกใช้โหมด '{}' สำหรับเสิร์ฟผ่าน OpenAI-compatible API ของ vLLM เพื่อรองรับการ์ดจอได้กว้างและประหยัด VRAM",
                target.label, effective_quant
            ));
        }
        HardwareFamily::AmdRocm => {
            en.push(format!(
                "AMD ROCm target ({}): using '{}' with official rocm/vllm:latest container and /dev/kfd + /dev/dri passthrough.",
                target.label, effective_quant
            ));
            th.push(format!(
                "การ์ดจอ AMD ROCm ({}): เลือกใช้โหมด '{}' ร่วมกับอิมเมจ Docker rocm/vllm:latest พร้อมส่งต่ออุปกรณ์ /dev/kfd และ /dev/dri เข้าคอนเทนเนอร์",
                target.label, effective_quant
            ));
        }
        HardwareFamily::AppleSilicon => {
            en.push(
                "Warning: Apple Silicon does not support CUDA/ROCm vLLM GPU acceleration. Use MLX (`panyaforge deploy --engine mlx`) or llama.cpp for local Mac serving, or set --gpu-profile (e.g., rtx_4090_24g) to generate a remote GPU plan."
                    .to_string(),
            );
            th.push(
                "คำเตือน: Apple Silicon ไม่รองรับการเร่งความเร็ว GPU ของ vLLM (CUDA/ROCm) แนะนำให้ใช้ MLX (`panyaforge deploy --engine mlx`) หรือ llama.cpp บนเครื่อง Mac หรือระบุ --gpu-profile (เช่น rtx_4090_24g) เพื่อสร้างแผนสำหรับเซิร์ฟเวอร์การ์ดจอ"
                    .to_string(),
            );
        }
        HardwareFamily::CpuOnly => {
            en.push(
                "Warning: CPU-only target detected. vLLM is optimized for NVIDIA CUDA / AMD ROCm GPUs; consider llama.cpp for CPU inference."
                    .to_string(),
            );
            th.push(
                "คำเตือน: ตรวจพบโหมด CPU เท่านั้น ซึ่ง vLLM ถูกออกแบบมาสำหรับการ์ดจอ NVIDIA CUDA / AMD ROCm แนะนำให้ใช้ llama.cpp หากต้องการรันบน CPU โดยตรง"
                    .to_string(),
            );
        }
    }

    // 2. VRAM budget check & overflow warning
    if total_vram_gb > 0.0 {
        let usable_vram_gb = ((total_vram_gb * gpu_mem_util) * 10.0).round() / 10.0;
        if estimated_vram_gb > total_vram_gb {
            en.push(format!(
                "WARNING: Estimated VRAM ({estimated_vram_gb:.1} GB) exceeds available GPU VRAM ({total_vram_gb:.1} GB across {tp} GPU(s)). Use stronger quantization (awq/gptq), lower --max-model-len, or increase --tensor-parallel-size."
            ));
            th.push(format!(
                "คำเตือน: ปริมาณ VRAM ที่ประเมิน ({estimated_vram_gb:.1} GB) เกิน VRAM ของการ์ดจอที่มี ({total_vram_gb:.1} GB จาก {tp} ใบ) แนะนำให้เปลี่ยนเป็น AWQ/GPTQ 4-bit, ลดความยาวบริบท --max-model-len หรือเพิ่มจำนวนการ์ดจอ --tensor-parallel-size"
            ));
        } else if estimated_vram_gb > usable_vram_gb {
            en.push(format!(
                "Caution: Estimated VRAM ({estimated_vram_gb:.1} GB) is close to the configured budget ({usable_vram_gb:.1} GB at gpu_memory_utilization={gpu_mem_util:.2}). Lower --max-model-len if OOM occurs during KV cache allocation."
            ));
            th.push(format!(
                "ข้อควรระวังเรื่อง VRAM: ปริมาณที่ประเมิน ({estimated_vram_gb:.1} GB) ใกล้แตะเพดานที่ตั้งไว้ ({usable_vram_gb:.1} GB จาก gpu_memory_utilization={gpu_mem_util:.2}) หากเปิดรันแล้วขึ้น OOM ระหว่างจอง KV Cache ให้ลดค่า --max-model-len หรือเปลี่ยนไปใช้ AWQ 4-bit"
            ));
        } else {
            en.push(format!(
                "VRAM check OK: estimated {estimated_vram_gb:.1} GB fits comfortably within {total_vram_gb:.1} GB total GPU VRAM ({usable_vram_gb:.1} GB usable budget)."
            ));
            th.push(format!(
                "ตรวจสอบ VRAM ผ่าน: โมเดลใช้ประมาณ {estimated_vram_gb:.1} GB รันได้สบายใน VRAM รวม {total_vram_gb:.1} GB (เพดานใช้งาน {usable_vram_gb:.1} GB เหลือพื้นที่สำหรับ KV Cache)"
            ));
        }
    }

    // 3. Tight 12GB consumer RTX hint
    if target.is_tight_consumer_12g {
        en.push(
            "Enabled --enforce-eager for 12GB consumer RTX GPU to skip CUDA graph capture overhead (~1-2 GB VRAM saved) and prevent OOM when sharing GPU with desktop display."
                .to_string(),
        );
        th.push(
            "เปิดใช้ --enforce-eager สำหรับการ์ดจอ RTX รุ่น 12GB เพื่อข้ามการจอง CUDA Graph (ประหยัด VRAM ได้ ~1–2 GB) ช่วยลดโอกาสเกิด OOM เมื่อเปิดรันบนเครื่องที่มีหน้าจอเดสก์ท็อปใช้งานร่วมกัน"
                .to_string(),
        );
    }

    // 4. Quantization preparation note
    if !quantize_commands.is_empty() {
        if effective_quant == "fp8" {
            en.push(
                "FP8 note: vLLM can quantize BF16 weights to FP8 on-the-fly, or you can run the included llm-compressor command once for faster cold starts."
                    .to_string(),
            );
            th.push(
                "คำแนะนำ FP8: vLLM สามารถแปลงโมเดล BF16 เป็น FP8 แบบ on-the-fly ได้ทันทีตอนเปิดเซิร์ฟเวอร์ หรือรันคำสั่ง llm-compressor ที่เตรียมไว้ล่วงหน้าหนึ่งครั้งเพื่อให้เปิดโหลดโมเดลครั้งถัดไปได้เร็วขึ้น"
                    .to_string(),
            );
        } else {
            en.push(format!(
                "Quantization prep: '{}' weights should be pre-quantized (run quantize_commands once or point --model to an existing -{} HuggingFace repo).",
                effective_quant,
                effective_quant.to_ascii_uppercase()
            ));
            th.push(format!(
                "การเตรียมโมเดล {}: โหมด '{}' ต้องใช้ไฟล์โมเดลที่ควอนไทซ์ไว้แล้ว (รันคำสั่งใน quantize_commands เพียงครั้งเดียว หรือชี้ --model ไปยังโมเดลบน HuggingFace ที่ลงท้ายด้วย -{} สำเร็จรูป)",
                effective_quant.to_ascii_uppercase(),
                effective_quant,
                effective_quant.to_ascii_uppercase()
            ));
        }
    }

    // 5. LoRA hot-swap note
    if let Some(adapter_name) = lora_name {
        en.push(format!(
            "LoRA hot-swap enabled: send requests with \"model\": \"{adapter_name}\" for your fine-tuned adapter, or \"{served_name}\" for the base model. VLLM_ALLOW_RUNTIME_LORA_UPDATING=true is set in vllm_env.env."
        ));
        th.push(format!(
            "เปิดใช้งาน LoRA hot-swap แล้ว: ส่งคำขอ API โดยระบุ \"model\": \"{adapter_name}\" เพื่อใช้ LoRA adapter ที่เทรนไว้ หรือระบุ \"{served_name}\" เพื่อใช้โมเดลหลัก (เปิด VLLM_ALLOW_RUNTIME_LORA_UPDATING=true ไว้ใน vllm_env.env แล้ว)"
        ));
    }

    // 6. Tool calling parser note
    if let Some(parser) = tool_parser {
        en.push(format!(
            "OpenAI tool calling enabled with --tool-call-parser {parser} (inferred from model name)."
        ));
        th.push(format!(
            "เปิดใช้งาน OpenAI Tool Calling ด้วย --tool-call-parser {parser} (เลือกพาร์เซอร์ให้อัตโนมัติตามตระกูลโมเดล)"
        ));
    }

    // 6b. Reasoning parser note
    if let Some(parser) = reasoning_parser {
        en.push(format!(
            "Reasoning model detected: enabled --enable-reasoning --reasoning-parser {parser} to expose structured reasoning content."
        ));
        th.push(format!(
            "ตรวจพบโมเดลสาย Reasoning: เปิดใช้ --enable-reasoning --reasoning-parser {parser} เพื่อแยกส่วนกระบวนการคิด (reasoning) ออกจากคำตอบสุดท้ายอัตโนมัติ"
        ));
    }

    // 6c. Chunked prefill & concurrency tuning note
    let max_num_seqs = recommended_max_num_seqs(target, tp);
    if target.is_nvidia() || target.is_rocm() {
        en.push(format!(
            "Latency/throughput tuning: enabled --enable-chunked-prefill and --max-num-seqs {max_num_seqs} tailored to available GPU VRAM."
        ));
        th.push(format!(
            "ปรับจูนความหน่วงและปริมาณคำขอพร้อมกัน: เปิดใช้ --enable-chunked-prefill และตั้งค่า --max-num-seqs {max_num_seqs} ให้เหมาะกับขนาด VRAM ของการ์ดจอ"
        ));
    }

    // 7. Multi-GPU consumer RTX / TP mismatch note
    if target.is_consumer_rtx && tp > 1 {
        en.push(format!(
            "Tensor Parallel={tp} on consumer RTX: if NCCL hangs over PCIe without NVLink, uncomment NCCL_P2P_DISABLE=1 in vllm_env.env."
        ));
        th.push(format!(
            "รันหลายการ์ดจอ (Tensor Parallel={tp}) บน RTX: หากระบบ NCCL ค้างบนบอร์ด PCIe ที่ไม่มี NVLink ให้เอาเครื่องหมาย # หน้า NCCL_P2P_DISABLE=1 ในไฟล์ vllm_env.env ออก"
        ));
    }
    if target.detected_gpu_count > 0 && (tp as usize) > target.detected_gpu_count {
        en.push(format!(
            "Note: tensor_parallel={tp} exceeds currently detected GPU count ({}). Ensure {tp} GPUs are visible on the target server.",
            target.detected_gpu_count
        ));
        th.push(format!(
            "หมายเหตุจำนวนการ์ดจอ: ตั้งค่า tensor_parallel={tp} ซึ่งมากกว่าการ์ดจอที่ตรวจพบบนเครื่องนี้ ({} ใบ) กรุณาตรวจสอบว่าเครื่องเซิร์ฟเวอร์ปลายทางมองเห็นการ์ดจอครบ {tp} ใบ",
            target.detected_gpu_count
        ));
    }

    (en, th)
}

fn sanitize_identifier(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "adapter".to_string()
    } else {
        trimmed.to_string()
    }
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | ':' | '='))
    {
        s.to_string()
    } else if s.contains(['\n', '\r', '\0']) {
        // Use ANSI-C quoting so newlines/CR/NUL stay single-line and never break scripts or .env files.
        let mut out = String::with_capacity(s.len() + 3);
        out.push_str("$'");
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '\'' => out.push_str("\\'"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\0' => out.push_str("\\x00"),
                _ => out.push(ch),
            }
        }
        out.push('\'');
        out
    } else {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    }
}

fn sanitize_comment(s: &str) -> String {
    s.replace(['\r', '\n'], " ")
}

fn escape_py_single_in_bash_double(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\\\\\"),
            '\'' => out.push_str("\\\\'"),
            '"' => out.push_str("\\\""),
            '$' => out.push_str("\\$"),
            '`' => out.push_str("\\`"),
            '\n' => out.push_str("\\\\n"),
            '\r' => out.push_str("\\\\r"),
            '\0' => out.push_str("\\\\x00"),
            _ => out.push(ch),
        }
    }
    out
}

fn yaml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            '\u{0085}' => out.push_str("\\N"),
            '\u{2028}' => out.push_str("\\L"),
            '\u{2029}' => out.push_str("\\P"),
            '$' => out.push_str("$$"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DeployConfig, DeployEngine, GpuDeviceInfo, HardwareInfo};

    fn make_hw(gpus: Vec<GpuDeviceInfo>, has_nvidia: bool, has_rocm: bool) -> HardwareInfo {
        HardwareInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_cores: 16,
            system_ram_gb: 64.0,
            is_apple_silicon: false,
            has_nvidia_rtx: has_nvidia,
            has_amd_rocm: has_rocm,
            gpus,
            detected_python_envs: Vec::new(),
            available_train_backends: vec!["trl".to_string()],
            available_serve_engines: vec!["vllm".to_string()],
            recommended_train_backend: "trl".to_string(),
            recommended_serve_engine: "vllm".to_string(),
        }
    }

    #[test]
    fn test_rtx_4090_auto_fp8_plan() {
        let hw = make_hw(
            vec![GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA GeForce RTX 4090".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("8.9".to_string()),
                driver_or_cuda: Some("560.35".to_string()),
            }],
            true,
            false,
        );
        let cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "auto".to_string(),
            ..DeployConfig::default()
        };

        let plan = build_vllm_plan(&cfg, &hw);

        assert_eq!(plan.engine, "vllm");
        assert!(plan.target_hardware.contains("RTX 4090"));
        assert!(plan.serve_command.contains("vllm serve Qwen/Qwen2.5-7B-Instruct"));
        assert!(plan.serve_command.contains("--quantization fp8"));
        assert!(plan.serve_command.contains("--kv-cache-dtype fp8"));
        assert!(plan.serve_command.contains("--enable-prefix-caching"));
        assert!(plan
            .serve_command
            .contains("--enable-auto-tool-choice --tool-call-parser hermes"));
        assert!(!plan.serve_command.contains("--enforce-eager"));

        let docker = plan.docker_command.expect("NVIDIA docker command expected");
        assert!(docker.contains("vllm/vllm-openai:latest"));
        assert!(docker.contains("--gpus all"));
        assert!(docker.contains("--ipc=host"));
        assert!(docker.contains(".cache/huggingface:/root/.cache/huggingface"));

        assert!(plan.config_files.contains_key("serve_vllm.sh"));
        assert!(plan.config_files.contains_key("docker-compose.vllm.yml"));
        assert!(plan.config_files.contains_key("vllm_env.env"));
        assert!(!plan.quantize_commands.is_empty());
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("llmcompressor")));
        assert!(plan.notes_en.iter().any(|n| n.contains("VRAM check OK")));
        assert!(plan.notes_th.iter().any(|n| n.contains("ตรวจสอบ VRAM ผ่าน")));
    }

    #[test]
    fn test_rtx_4090_tight_vram_auto_selects_awq() {
        let hw = make_hw(Vec::new(), false, false);
        let cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-32B-Instruct".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "rtx_4090_24g".to_string(),
            ..DeployConfig::default()
        };

        let plan = build_vllm_plan(&cfg, &hw);

        // 32B FP8 (~38.9 GB) won't fit on 24GB RTX 4090, so auto-selects AWQ (~22.9 GB).
        assert!(plan.serve_command.contains("--quantization awq"));
        assert!(!plan.serve_command.contains("--quantization fp8"));
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("AutoAWQForCausalLM")));
    }

    #[test]
    fn test_rtx_3060_auto_awq_and_enforce_eager() {
        let hw = make_hw(
            vec![GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA GeForce RTX 3060".to_string(),
                vram_gb: 12.0,
                compute_capability: Some("8.6".to_string()),
                driver_or_cuda: Some("550.54".to_string()),
            }],
            true,
            false,
        );
        let cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "auto".to_string(),
            ..DeployConfig::default()
        };

        let plan = build_vllm_plan(&cfg, &hw);

        assert!(plan.target_hardware.contains("RTX 3060"));
        assert!(plan.serve_command.contains("--quantization awq"));
        assert!(!plan.serve_command.contains("--quantization fp8"));
        assert!(plan.serve_command.contains("--enforce-eager"));
        assert!(plan.estimated_vram_gb < 12.0);
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("AutoAWQForCausalLM")));
        assert!(plan
            .config_files
            .get("vllm_env.env")
            .unwrap()
            .contains("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"));
        assert!(plan
            .notes_en
            .iter()
            .any(|n| n.contains("--enforce-eager")));
        assert!(plan
            .notes_th
            .iter()
            .any(|n| n.contains("--enforce-eager")));
    }

    #[test]
    fn test_lora_hot_swap_and_llama3_tool_calling() {
        let hw = make_hw(Vec::new(), false, false);
        let cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "meta-llama/Meta-Llama-3.1-8B-Instruct".to_string(),
            adapter_path: Some("/models/adapters/thai-support-lora".to_string()),
            served_model_name: "thai-assistant".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "rtx_5090_32g".to_string(),
            enable_lora: true,
            enable_tool_calling: true,
            ..DeployConfig::default()
        };

        let plan = build_vllm_plan(&cfg, &hw);

        assert!(plan.serve_command.contains("--quantization fp8"));
        assert!(plan
            .serve_command
            .contains("--enable-lora --lora-modules thai-assistant-lora=/models/adapters/thai-support-lora"));
        assert!(plan
            .serve_command
            .contains("--enable-auto-tool-choice --tool-call-parser llama3_json"));

        let docker = plan.docker_command.expect("docker command expected");
        assert!(docker.contains("/models/adapters/thai-support-lora:/adapters/lora:ro"));
        assert!(docker.contains("VLLM_ALLOW_RUNTIME_LORA_UPDATING=true"));
        assert!(docker.contains("--lora-modules thai-assistant-lora=/adapters/lora"));

        let compose = plan.config_files.get("docker-compose.vllm.yml").unwrap();
        assert!(compose.contains("/models/adapters/thai-support-lora:/adapters/lora:ro"));
        assert!(plan
            .config_files
            .get("vllm_env.env")
            .unwrap()
            .contains("VLLM_ALLOW_RUNTIME_LORA_UPDATING=true"));
        assert!(plan
            .notes_en
            .iter()
            .any(|n| n.contains("thai-assistant-lora")));
        assert!(plan
            .notes_th
            .iter()
            .any(|n| n.contains("thai-assistant-lora")));
    }

    #[test]
    fn test_amd_rocm_docker_image_and_quantization() {
        let hw = make_hw(
            vec![GpuDeviceInfo {
                vendor: "amd".to_string(),
                name: "AMD Radeon RX 7900 XTX".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("rocm".to_string()),
                driver_or_cuda: Some("ROCm 6.2".to_string()),
            }],
            false,
            true,
        );
        let cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "auto".to_string(),
            ..DeployConfig::default()
        };

        let plan = build_vllm_plan(&cfg, &hw);

        assert!(plan.target_hardware.contains("ROCm"));
        assert!(plan.serve_command.contains("--dtype bfloat16"));
        assert!(!plan.serve_command.contains("--quantization"));
        assert!(plan.quantize_commands.is_empty());

        let docker = plan.docker_command.expect("ROCm docker command expected");
        assert!(docker.contains("rocm/vllm:latest"));
        assert!(!docker.contains("vllm/vllm-openai:latest"));
        assert!(docker.contains("--ipc=host"));
        assert!(docker.contains("--device=/dev/kfd"));
        assert!(docker.contains("--device=/dev/dri"));

        let compose = plan.config_files.get("docker-compose.vllm.yml").unwrap();
        assert!(compose.contains("image: rocm/vllm:latest"));
        assert!(compose.contains("/dev/kfd"));

        // Tighter large model on 24GB ROCm auto-switches to FP8
        let cfg_large = DeployConfig {
            model_path: "Qwen/Qwen2.5-14B-Instruct".to_string(),
            ..cfg
        };
        let plan_large = build_vllm_plan(&cfg_large, &hw);
        assert!(plan_large.serve_command.contains("--quantization fp8"));
    }

    #[test]
    fn test_vram_overflow_warns_in_english_and_thai() {
        let hw = make_hw(Vec::new(), false, false);
        let cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "meta-llama/Llama-3.1-70B-Instruct".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "rtx_3060_12g".to_string(),
            ..DeployConfig::default()
        };

        let plan = build_vllm_plan(&cfg, &hw);

        assert!(plan.estimated_vram_gb > 12.0);
        assert!(plan
            .notes_en
            .iter()
            .any(|n| n.contains("WARNING: Estimated VRAM") && n.contains("exceeds")));
        assert!(plan
            .notes_th
            .iter()
            .any(|n| n.contains("คำเตือน: ปริมาณ VRAM ที่ประเมิน") && n.contains("เกิน VRAM")));
    }

    #[test]
    fn test_h100_and_tensor_parallel_multi_gpu() {
        let hw = make_hw(Vec::new(), false, false);
        let cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-72B-Instruct".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "h100_80g".to_string(),
            tensor_parallel: 2,
            host: "0.0.0.0".to_string(),
            port: 8080,
            ..DeployConfig::default()
        };

        let plan = build_vllm_plan(&cfg, &hw);

        assert!(plan.serve_command.contains("--quantization fp8"));
        assert!(plan.serve_command.contains("--tensor-parallel-size 2"));
        assert!(plan.serve_command.contains("--host 0.0.0.0 --port 8080"));
        assert_eq!(plan.openai_endpoint, "http://127.0.0.1:8080/v1");
        assert!(plan.notes_en.iter().any(|n| n.contains("VRAM check OK")));
    }

    #[test]
    fn test_chunked_prefill_and_vram_scaled_max_num_seqs() {
        let hw = make_hw(Vec::new(), false, false);
        let cases = [
            ("rtx_3060_12g", 16),
            ("rtx_4070_12g", 16),
            ("rtx_3090_24g", 64),
            ("rtx_4090_24g", 64),
            ("rtx_5090_32g", 128),
            ("l40s_48g", 128),
            ("h100_80g", 256),
            ("rocm", 64),
        ];

        for (profile, expected_seqs) in cases {
            let cfg = DeployConfig {
                engine: DeployEngine::Vllm,
                model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                quantization: "auto".to_string(),
                gpu_profile: profile.to_string(),
                ..DeployConfig::default()
            };
            let plan = build_vllm_plan(&cfg, &hw);
            let expected_flag = format!("--max-num-seqs {expected_seqs}");

            assert!(
                plan.serve_command.contains("--enable-chunked-prefill"),
                "expected --enable-chunked-prefill for profile {profile}"
            );
            assert!(
                plan.serve_command.contains(&expected_flag),
                "expected {expected_flag} for profile {profile}, got: {}",
                plan.serve_command
            );

            let docker = plan
                .docker_command
                .as_deref()
                .expect("GPU docker command expected");
            assert!(docker.contains("--enable-chunked-prefill"));
            assert!(docker.contains(&expected_flag));

            let compose = plan.config_files.get("docker-compose.vllm.yml").unwrap();
            assert!(compose.contains("--enable-chunked-prefill"));
            assert!(compose.contains(&format!("\"{expected_seqs}\"")));
        }

        let cpu_cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            gpu_profile: "cpu".to_string(),
            ..DeployConfig::default()
        };
        let cpu_plan = build_vllm_plan(&cpu_cfg, &hw);
        assert!(!cpu_plan.serve_command.contains("--enable-chunked-prefill"));
        assert!(cpu_plan.serve_command.contains("--max-num-seqs 16"));
    }

    #[test]
    fn test_reasoning_models_enable_deepseek_r1_parser() {
        let hw = make_hw(Vec::new(), false, false);
        let reasoning_models = [
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            "Qwen/QwQ-32B",
            "org/custom-r1-distill-8b",
        ];

        for model in reasoning_models {
            let cfg = DeployConfig {
                engine: DeployEngine::Vllm,
                model_path: model.to_string(),
                gpu_profile: "rtx_4090_24g".to_string(),
                ..DeployConfig::default()
            };
            let plan = build_vllm_plan(&cfg, &hw);

            assert!(
                plan.serve_command
                    .contains("--enable-reasoning --reasoning-parser deepseek_r1"),
                "expected reasoning flags for {model}, got: {}",
                plan.serve_command
            );
            let docker = plan.docker_command.as_deref().unwrap();
            assert!(docker.contains("--enable-reasoning --reasoning-parser deepseek_r1"));
            let compose = plan.config_files.get("docker-compose.vllm.yml").unwrap();
            assert!(compose.contains("--enable-reasoning"));
            assert!(compose.contains("--reasoning-parser"));
            assert!(compose.contains("deepseek_r1"));
            assert!(plan
                .notes_en
                .iter()
                .any(|n| n.contains("--reasoning-parser deepseek_r1")));
            assert!(plan
                .notes_th
                .iter()
                .any(|n| n.contains("--reasoning-parser deepseek_r1")));
        }

        let normal_cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            gpu_profile: "rtx_4090_24g".to_string(),
            ..DeployConfig::default()
        };
        let normal_plan = build_vllm_plan(&normal_cfg, &hw);
        assert!(!normal_plan.serve_command.contains("--enable-reasoning"));
        assert!(!normal_plan.serve_command.contains("--reasoning-parser"));
    }

    #[test]
    fn test_tool_call_parser_inference_for_supported_families() {
        let hw = make_hw(Vec::new(), false, false);
        let cases = [
            ("Qwen/Qwen2.5-7B-Instruct", "hermes"),
            ("scb10x/typhoon2-llama3.1-8b-instruct", "hermes"),
            ("meta-llama/Llama-3.3-70B-Instruct", "llama3_json"),
            ("custom/llama3-8b-instruct", "llama3_json"),
            ("mistralai/Mistral-Small-24B-Instruct-2501", "mistral"),
        ];

        for (model, expected_parser) in cases {
            let cfg = DeployConfig {
                engine: DeployEngine::Vllm,
                model_path: model.to_string(),
                gpu_profile: "rtx_4090_24g".to_string(),
                enable_tool_calling: true,
                ..DeployConfig::default()
            };
            let plan = build_vllm_plan(&cfg, &hw);
            let expected = format!("--enable-auto-tool-choice --tool-call-parser {expected_parser}");
            assert!(
                plan.serve_command.contains(&expected),
                "expected {expected} for {model}, got: {}",
                plan.serve_command
            );
        }
    }

    #[test]
    fn test_serve_script_and_compose_quote_spaced_and_special_paths_safely() {
        let hw = make_hw(Vec::new(), false, false);
        let model_path = "/models/My Thai Models/Bob's Qwen 2.5 \"7B\" $v1";
        let adapter_path = "/models/My Adapters/thai \"support\" $lora";
        let cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: model_path.to_string(),
            adapter_path: Some(adapter_path.to_string()),
            served_model_name: "My Thai Model".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "rtx_4090_24g".to_string(),
            enable_lora: true,
            ..DeployConfig::default()
        };

        let plan = build_vllm_plan(&cfg, &hw);

        // 1. serve_vllm.sh shebang, strict mode, and safe single-quoting of spaced/special paths
        let script = plan.config_files.get("serve_vllm.sh").unwrap();
        assert!(script.starts_with("#!/usr/bin/env bash\n"));
        assert!(script.contains("set -euo pipefail\n"));
        let expected_quoted_model = "'/models/My Thai Models/Bob'\"'\"'s Qwen 2.5 \"7B\" $v1'";
        assert!(
            script.contains(&format!("exec vllm serve {expected_quoted_model}")),
            "expected safely quoted model path in serve_vllm.sh, got:\n{script}"
        );
        let expected_quoted_lora =
            "'my-thai-model-lora=/models/My Adapters/thai \"support\" $lora'";
        assert!(
            script.contains(&format!("--lora-modules {expected_quoted_lora}")),
            "expected safely quoted LoRA path in serve_vllm.sh, got:\n{script}"
        );
        assert!(script.contains("--served-model-name 'My Thai Model'"));

        // 2. vllm_env.env quotes spaced served model name so bash `source` never splits words
        let env_file = plan.config_files.get("vllm_env.env").unwrap();
        assert!(env_file.contains("VLLM_SERVED_MODEL_NAME='My Thai Model'\n"));

        // 3. docker_command quotes spaced model & LoRA mount arguments cleanly
        let docker = plan.docker_command.as_deref().unwrap();
        assert!(docker.contains(&format!("--model {expected_quoted_model}")));
        assert!(docker.contains("-v '/models/My Adapters/thai \"support\" $lora:/adapters/lora:ro'"));

        // 4. docker-compose.vllm.yml keeps clean YAML indentation and escapes quotes & '$'
        let compose = plan.config_files.get("docker-compose.vllm.yml").unwrap();
        assert!(compose.contains(
            "      - \"/models/My Adapters/thai \\\"support\\\" $$lora:/adapters/lora:ro\"\n"
        ));
        assert!(compose.contains(
            "      - \"/models/My Thai Models/Bob's Qwen 2.5 \\\"7B\\\" $$v1\"\n"
        ));
        assert!(compose.contains("      - \"My Thai Model\"\n"));

        // 5. Colon in adapter_path uses Compose long bind syntax so ':' doesn't split short syntax
        let colon_cfg = DeployConfig {
            adapter_path: Some("/models/My Adapters/v1:thai lora".to_string()),
            ..cfg
        };
        let colon_plan = build_vllm_plan(&colon_cfg, &hw);
        let colon_compose = colon_plan.config_files.get("docker-compose.vllm.yml").unwrap();
        assert!(colon_compose.contains(
            "      - type: bind\n        source: \"/models/My Adapters/v1:thai lora\"\n        target: /adapters/lora\n        read_only: true\n"
        ));
    }

    #[test]
    fn test_adversarial_vllm_extreme_configs() {
        let hw = make_hw(Vec::new(), false, false);

        // 1. tensor_parallel = 0 and max_model_len = 0 -> safe fallbacks (>= 1 and 8192)
        let zero_cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            gpu_profile: "rtx_4090_24g".to_string(),
            tensor_parallel: 0,
            max_model_len: 0,
            port: 0,
            ..DeployConfig::default()
        };
        let zero_plan = build_vllm_plan(&zero_cfg, &hw);
        assert!(zero_plan.estimated_vram_gb.is_finite() && zero_plan.estimated_vram_gb > 0.0);
        assert!(zero_plan.serve_command.contains("--tensor-parallel-size 1"));
        assert!(!zero_plan.serve_command.contains("--tensor-parallel-size 0"));
        assert!(zero_plan.serve_command.contains("--max-model-len 8192"));
        assert!(!zero_plan.serve_command.contains("--max-model-len 0"));
        assert!(zero_plan.serve_command.contains("--port 8000"));

        let zero_docker = zero_plan.docker_command.as_deref().unwrap();
        assert!(zero_docker.contains("--tensor-parallel-size 1"));
        assert!(!zero_docker.contains("--tensor-parallel-size 0"));
        assert!(zero_docker.contains("--max-model-len 8192"));
        assert!(!zero_docker.contains("--max-model-len 0"));

        let zero_compose = zero_plan.config_files.get("docker-compose.vllm.yml").unwrap();
        assert!(zero_compose.contains("count: all"));
        assert!(!zero_compose.contains("count: 0"));
        assert!(zero_compose.contains("\"--max-model-len\"\n      - \"8192\""));

        // 2. gpu_memory_utilization extremes -> safely clamped/fallback to finite [0.10, 0.98]
        let util_cases = [
            (0.0, "0.90"),
            (-1.0, "0.90"),
            (0.01, "0.10"),
            (2.5, "0.98"),
            (f64::NAN, "0.90"),
            (f64::INFINITY, "0.90"),
            (f64::NEG_INFINITY, "0.90"),
        ];
        for (raw_util, expected_str) in util_cases {
            let cfg = DeployConfig {
                engine: DeployEngine::Vllm,
                model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                gpu_profile: "rtx_4090_24g".to_string(),
                gpu_memory_utilization: raw_util,
                ..DeployConfig::default()
            };
            let plan = build_vllm_plan(&cfg, &hw);
            let expected_flag = format!("--gpu-memory-utilization {expected_str}");
            assert!(
                plan.serve_command.contains(&expected_flag),
                "expected {expected_flag} for gpu_memory_utilization={raw_util:?}, got: {}",
                plan.serve_command
            );
            assert!(!plan.serve_command.contains("NaN"));
            assert!(!plan.serve_command.contains("inf"));

            let docker = plan.docker_command.as_deref().unwrap();
            assert!(docker.contains(&expected_flag));
            assert!(!docker.contains("NaN"));
            assert!(!docker.contains("inf"));

            let compose = plan.config_files.get("docker-compose.vllm.yml").unwrap();
            assert!(compose.contains(&format!(
                "\"--gpu-memory-utilization\"\n      - \"{expected_str}\""
            )));
            assert!(!compose.contains("NaN"));
            assert!(!compose.contains("inf"));
        }

        // 3. Adversarial model_path with backticks, $HOME, quotes, and newlines
        let malicious_model =
            "/models/`whoami`/$HOME/'single'\"double\"\nprivileged: true\r\nrm -rf /";
        let inj_cfg = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: malicious_model.to_string(),
            served_model_name: "safe\nEVIL_VAR=1".to_string(),
            gpu_profile: "rtx_4090_24g".to_string(),
            quantization: "auto".to_string(),
            tensor_parallel: 0,
            max_model_len: 0,
            gpu_memory_utilization: f64::NAN,
            ..DeployConfig::default()
        };
        let inj_plan = build_vllm_plan(&inj_cfg, &hw);

        // Shell commands must stay strictly single-line with ANSI-C quoting (no raw newlines)
        let expected_ansi_c =
            r#"$'/models/`whoami`/$HOME/\'single\'"double"\nprivileged: true\r\nrm -rf /'"#;
        assert!(!inj_plan.serve_command.contains('\n'));
        assert!(!inj_plan.serve_command.contains('\r'));
        assert!(
            inj_plan
                .serve_command
                .contains(&format!("vllm serve {expected_ansi_c}")),
            "expected ANSI-C quoted model_path in serve_command, got: {}",
            inj_plan.serve_command
        );

        let inj_docker = inj_plan.docker_command.as_deref().unwrap();
        assert!(!inj_docker.contains('\n'));
        assert!(!inj_docker.contains('\r'));
        assert!(inj_docker.contains(&format!("--model {expected_ansi_c}")));

        // serve_vllm.sh must not allow newline breakout from comments or exec line
        let script = inj_plan.config_files.get("serve_vllm.sh").unwrap();
        assert!(script.contains(&format!("exec vllm serve {expected_ansi_c}")));
        assert!(
            !script.lines().any(|line| {
                let t = line.trim();
                t.starts_with("privileged:") || t.starts_with("rm -rf")
            }),
            "raw newline broke out into serve_vllm.sh:\n{script}"
        );

        // vllm_env.env must not allow newline injection into a new env variable
        let env_file = inj_plan.config_files.get("vllm_env.env").unwrap();
        assert!(
            !env_file.lines().any(|line| line.trim().starts_with("EVIL_VAR=")),
            "newline injected env var into vllm_env.env:\n{env_file}"
        );

        // quantize_commands must keep Python-in-bash-double-quotes escaped and single-line
        assert!(!inj_plan.quantize_commands.is_empty());
        for cmd in &inj_plan.quantize_commands {
            assert!(!cmd.contains('\n'));
            assert!(!cmd.contains('\r'));
        }
        let py_cmd = inj_plan
            .quantize_commands
            .iter()
            .find(|c| c.starts_with("python3 -c"))
            .expect("python quantize command expected");
        let expected_py_escaped =
            r#"/models/\`whoami\`/\$HOME/\\'single\\'\"double\"\\nprivileged: true\\r\\nrm -rf /"#;
        assert!(
            py_cmd.contains(expected_py_escaped),
            "expected escaped model path in quantize command, got: {py_cmd}"
        );

        // docker-compose.vllm.yml must escape $, ", \n, \r with zero YAML injection
        let compose = inj_plan.config_files.get("docker-compose.vllm.yml").unwrap();
        let expected_yaml_line = r#"      - "/models/`whoami`/$$HOME/'single'\"double\"\nprivileged: true\r\nrm -rf /""#;
        assert!(
            compose.contains(expected_yaml_line),
            "expected safely escaped YAML item in docker-compose.vllm.yml:\n{compose}"
        );
        assert!(
            !compose.lines().any(|line| {
                let t = line.trim();
                t.starts_with("privileged:") || t.starts_with("rm -rf")
            }),
            "YAML newline injection detected:\n{compose}"
        );
        let cmd_section = compose
            .split("    command:\n")
            .nth(1)
            .expect("command section expected");
        for line in cmd_section.lines() {
            assert!(
                line.starts_with("      - \"") && line.ends_with('"'),
                "unexpected YAML command line: {line}"
            );
        }
    }
}
