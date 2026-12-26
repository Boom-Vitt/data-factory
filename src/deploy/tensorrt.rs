use crate::hardware::estimate_model_vram_gb;
use crate::types::{DeployArtifactPlan, DeployConfig, DeployEngine, HardwareInfo};
use std::collections::BTreeMap;

const NGC_TRTLLM_IMAGE: &str = "nvcr.io/nvidia/tensorrt-llm/release:latest";
const DEFAULT_CKPT_DIR: &str = "./trt_ckpt";
const DEFAULT_ENGINE_DIR: &str = "./trt_engine";
const EXTRA_OPTIONS_FILE: &str = "trtllm_extra_llm_api_options.yaml";
const BUILD_SERVE_SCRIPT: &str = "build_and_serve_trtllm.sh";
const DOCKER_COMPOSE_FILE: &str = "docker-compose.trtllm.yml";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NvidiaArch {
    Blackwell,
    Hopper,
    Ada,
    Ampere,
    AmpereDatacenter,
    TuringOrOlder,
}

impl NvidiaArch {
    fn arch_name(self) -> &'static str {
        match self {
            Self::Blackwell => "Blackwell",
            Self::Hopper => "Hopper",
            Self::Ada => "Ada Lovelace",
            Self::Ampere | Self::AmpereDatacenter => "Ampere",
            Self::TuringOrOlder => "Turing/Pre-Ampere",
        }
    }

    fn sm_tag(self) -> &'static str {
        match self {
            Self::Blackwell => "sm_120",
            Self::Hopper => "sm_90",
            Self::Ada => "sm_89",
            Self::Ampere => "sm_86",
            Self::AmpereDatacenter => "sm_80",
            Self::TuringOrOlder => "sm_75",
        }
    }

    fn supports_fp8(self) -> bool {
        matches!(self, Self::Blackwell | Self::Hopper | Self::Ada)
    }

    fn supports_nvfp4(self) -> bool {
        matches!(self, Self::Blackwell)
    }
}

#[derive(Debug, Clone)]
struct ResolvedGpuProfile {
    label: String,
    arch: NvidiaArch,
    sm_tag: String,
    vram_gb: f64,
    host_lacks_nvidia: bool,
    requested_non_nvidia_profile: Option<String>,
}

#[derive(Debug, Clone)]
struct ResolvedQuant {
    /// Format passed to ModelOpt `quantize.py --qformat`, or `"none"` for unquantized convert.
    qformat: String,
    /// Human-readable label for titles and comments.
    label: String,
    /// Base dtype (`bfloat16` / `float16`).
    base_dtype: String,
    /// Optional `--kv_cache_dtype` for ModelOpt `quantize.py` and `trtllm_extra_llm_api_options.yaml`.
    kv_cache_dtype: Option<String>,
    /// Set when the user requested FP8 on an architecture without FP8 Tensor Cores (< sm_89).
    downgraded_from_fp8: bool,
    /// Set when the user requested NVFP4 on a non-Blackwell GPU (< sm_120).
    downgraded_from_nvfp4: bool,
}

/// Build a production 3-stage TensorRT-LLM deployment plan (Quantize/Convert ->
/// `trtllm-build` -> `trtllm-serve`), NGC Docker command, and ready-to-run config
/// artifacts tailored to the target NVIDIA RTX / Hopper / Blackwell GPU profile.
pub fn build_tensorrt_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let profile = resolve_gpu_profile(cfg, hw);
    let tp = cfg.tensor_parallel.max(1);
    let total_vram_gb = profile.vram_gb * tp as f64;
    let quant = resolve_quantization(cfg, &profile, total_vram_gb);

    let host = clean_host(&cfg.host);
    let port = if cfg.port == 0 { 8000 } else { cfg.port };
    let connect_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host.as_str()
    };
    let openai_endpoint = format!("http://{connect_host}:{port}/v1");

    let max_seq_len = cfg.max_model_len.max(512);
    let max_input_len = ((max_seq_len as u64 * 3) / 4).max(256) as u32;
    let max_batch_size = recommended_max_batch_size(total_vram_gb);
    let kv_mem_fraction = normalize_gpu_mem_utilization(cfg.gpu_memory_utilization);

    let lora_dir = if cfg.enable_lora {
        cfg.adapter_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    } else {
        None
    };

    let estimated_vram_gb = estimate_model_vram_gb(&cfg.model_path, &quant.qformat);

    let stage1_cmd = build_stage1_command(&cfg.model_path, &quant, tp);
    let stage2_cmd = build_stage2_command(
        max_input_len,
        max_seq_len,
        max_batch_size,
        cfg.enable_prefix_caching,
        lora_dir,
    );
    let serve_command = build_stage3_serve_command(
        &cfg.model_path,
        &host,
        port,
        tp,
        max_seq_len,
        kv_mem_fraction,
    );
    let pytorch_fast_path_cmd = build_pytorch_fast_path_command(
        &cfg.model_path,
        &host,
        port,
        tp,
        max_seq_len,
        kv_mem_fraction,
    );

    let docker_command = build_ngc_docker_command(port, lora_dir);

    let mut config_files = BTreeMap::new();
    config_files.insert(
        BUILD_SERVE_SCRIPT.to_string(),
        render_build_and_serve_script(
            cfg,
            &profile,
            &quant,
            &host,
            port,
            tp,
            max_input_len,
            max_seq_len,
            max_batch_size,
            kv_mem_fraction,
            lora_dir,
        ),
    );
    config_files.insert(
        EXTRA_OPTIONS_FILE.to_string(),
        render_extra_llm_api_options_yaml(
            cfg,
            &profile,
            &quant,
            kv_mem_fraction,
            max_batch_size,
            lora_dir,
        ),
    );
    config_files.insert(
        DOCKER_COMPOSE_FILE.to_string(),
        render_docker_compose_yml(cfg, &profile, &host, port, tp, lora_dir),
    );

    let (notes_en, notes_th) = build_bilingual_notes(
        &profile,
        &quant,
        tp,
        total_vram_gb,
        estimated_vram_gb,
        lora_dir,
        &pytorch_fast_path_cmd,
    );

    let target_hardware = if tp > 1 {
        format!(
            "{} ({}, {:.0} GB VRAM x TP={} = {:.0} GB)",
            profile.label, profile.sm_tag, profile.vram_gb, tp, total_vram_gb
        )
    } else {
        format!(
            "{} ({}, {:.0} GB VRAM)",
            profile.label, profile.sm_tag, profile.vram_gb
        )
    };

    let title = format!(
        "TensorRT-LLM ({} {} / {}) — {}",
        profile.arch.arch_name(),
        profile.sm_tag,
        quant.label,
        cfg.served_model_name
    );

    DeployArtifactPlan {
        engine: DeployEngine::TensorrtLlm.as_str().to_string(),
        title,
        target_hardware,
        estimated_vram_gb,
        quantize_commands: vec![stage1_cmd, stage2_cmd],
        serve_command,
        docker_command: Some(docker_command),
        openai_endpoint,
        config_files,
        saved_dir: None,
        notes_en,
        notes_th,
    }
}

fn resolve_gpu_profile(cfg: &DeployConfig, hw: &HardwareInfo) -> ResolvedGpuProfile {
    let raw = cfg.gpu_profile.trim().to_ascii_lowercase().replace('-', "_");
    match raw.as_str() {
        "rtx_5090_32g" | "rtx5090" | "5090" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 5090".to_string(),
            arch: NvidiaArch::Blackwell,
            sm_tag: "sm_120".to_string(),
            vram_gb: 32.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "rtx_5080_16g" | "rtx5080" | "5080" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 5080".to_string(),
            arch: NvidiaArch::Blackwell,
            sm_tag: "sm_120".to_string(),
            vram_gb: 16.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "rtx_4090_24g" | "rtx4090" | "4090" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 4090".to_string(),
            arch: NvidiaArch::Ada,
            sm_tag: "sm_89".to_string(),
            vram_gb: 24.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "rtx_4080_16g" | "rtx4080" | "4080" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 4080".to_string(),
            arch: NvidiaArch::Ada,
            sm_tag: "sm_89".to_string(),
            vram_gb: 16.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "rtx_4070_12g" | "rtx4070" | "4070" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 4070".to_string(),
            arch: NvidiaArch::Ada,
            sm_tag: "sm_89".to_string(),
            vram_gb: 12.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "l40s_48g" | "l40s" => ResolvedGpuProfile {
            label: "NVIDIA L40S".to_string(),
            arch: NvidiaArch::Ada,
            sm_tag: "sm_89".to_string(),
            vram_gb: 48.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "h100_80g" | "h100" => ResolvedGpuProfile {
            label: "NVIDIA H100 80GB".to_string(),
            arch: NvidiaArch::Hopper,
            sm_tag: "sm_90".to_string(),
            vram_gb: 80.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "h200_141g" | "h200" => ResolvedGpuProfile {
            label: "NVIDIA H200 141GB".to_string(),
            arch: NvidiaArch::Hopper,
            sm_tag: "sm_90".to_string(),
            vram_gb: 141.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "rtx_3090_24g" | "rtx3090" | "3090" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 3090".to_string(),
            arch: NvidiaArch::Ampere,
            sm_tag: "sm_86".to_string(),
            vram_gb: 24.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "rtx_3080_10g" | "rtx3080" | "3080" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 3080".to_string(),
            arch: NvidiaArch::Ampere,
            sm_tag: "sm_86".to_string(),
            vram_gb: 10.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "rtx_3060_12g" | "rtx3060" | "3060" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 3060".to_string(),
            arch: NvidiaArch::Ampere,
            sm_tag: "sm_86".to_string(),
            vram_gb: 12.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "a100_80g" | "a100" => ResolvedGpuProfile {
            label: "NVIDIA A100 80GB".to_string(),
            arch: NvidiaArch::AmpereDatacenter,
            sm_tag: "sm_80".to_string(),
            vram_gb: 80.0,
            host_lacks_nvidia: !hw.has_nvidia_rtx,
            requested_non_nvidia_profile: None,
        },
        "apple_silicon" | "rocm" | "cpu" => ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 4090 (target template)".to_string(),
            arch: NvidiaArch::Ada,
            sm_tag: "sm_89".to_string(),
            vram_gb: 24.0,
            host_lacks_nvidia: true,
            requested_non_nvidia_profile: Some(raw),
        },
        _ => detect_profile_from_hw(hw),
    }
}

fn detect_profile_from_hw(hw: &HardwareInfo) -> ResolvedGpuProfile {
    if let Some(gpu) = hw
        .gpus
        .iter()
        .find(|g| g.vendor.eq_ignore_ascii_case("nvidia"))
    {
        let (arch, sm_tag) = classify_nvidia_gpu(&gpu.name, gpu.compute_capability.as_deref());
        let vram_gb = if gpu.vram_gb.is_finite() && gpu.vram_gb > 0.0 {
            gpu.vram_gb
        } else {
            24.0
        };
        ResolvedGpuProfile {
            label: gpu.name.clone(),
            arch,
            sm_tag,
            vram_gb,
            host_lacks_nvidia: false,
            requested_non_nvidia_profile: None,
        }
    } else {
        ResolvedGpuProfile {
            label: "NVIDIA GeForce RTX 4090 (target template)".to_string(),
            arch: NvidiaArch::Ada,
            sm_tag: "sm_89".to_string(),
            vram_gb: 24.0,
            host_lacks_nvidia: true,
            requested_non_nvidia_profile: None,
        }
    }
}

fn classify_nvidia_gpu(name: &str, compute_cap: Option<&str>) -> (NvidiaArch, String) {
    if let Some((major, minor)) = compute_cap.and_then(parse_compute_cap) {
        let sm = format!("sm_{major}{minor}");
        let arch = if major >= 10 {
            NvidiaArch::Blackwell
        } else if major == 9 {
            NvidiaArch::Hopper
        } else if major == 8 && minor >= 9 {
            NvidiaArch::Ada
        } else if major == 8 && minor == 0 {
            NvidiaArch::AmpereDatacenter
        } else if major == 8 {
            NvidiaArch::Ampere
        } else {
            NvidiaArch::TuringOrOlder
        };
        return (arch, sm);
    }

    let lower = name.to_ascii_lowercase();
    if lower.contains("5090")
        || lower.contains("5080")
        || lower.contains("5070")
        || lower.contains("5060")
        || lower.contains("blackwell")
        || lower.contains("b200")
        || lower.contains("b100")
    {
        let sm = if lower.contains("b200") || lower.contains("b100") {
            "sm_100"
        } else {
            "sm_120"
        };
        (NvidiaArch::Blackwell, sm.to_string())
    } else if lower.contains("h100") || lower.contains("h200") || lower.contains("hopper") {
        (NvidiaArch::Hopper, "sm_90".to_string())
    } else if lower.contains("4090")
        || lower.contains("4080")
        || lower.contains("4070")
        || lower.contains("4060")
        || lower.contains("l40")
        || lower.contains("ada")
    {
        (NvidiaArch::Ada, "sm_89".to_string())
    } else if lower.contains("a100") {
        (NvidiaArch::AmpereDatacenter, "sm_80".to_string())
    } else if lower.contains("3090")
        || lower.contains("3080")
        || lower.contains("3070")
        || lower.contains("3060")
        || lower.contains("a6000")
        || lower.contains("a5000")
        || lower.contains("a40")
        || lower.contains("ampere")
    {
        (NvidiaArch::Ampere, "sm_86".to_string())
    } else {
        (NvidiaArch::Ada, NvidiaArch::Ada.sm_tag().to_string())
    }
}

fn parse_compute_cap(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim().trim_start_matches("sm_");
    let mut parts = trimmed.split('.');
    let major: u32 = parts.next()?.trim().parse().ok()?;
    let minor: u32 = parts.next()?.trim().parse().ok()?;
    Some((major, minor))
}

fn resolve_quantization(
    cfg: &DeployConfig,
    profile: &ResolvedGpuProfile,
    total_vram_gb: f64,
) -> ResolvedQuant {
    let req = cfg
        .quantization
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");

    match req.as_str() {
        "" | "auto" => auto_quantization(cfg, profile, total_vram_gb),
        "fp8" => {
            if profile.arch.supports_fp8() {
                make_fp8_quant()
            } else {
                let mut q = make_int4_awq_quant(profile.arch.supports_fp8());
                q.downgraded_from_fp8 = true;
                q
            }
        }
        "nvfp4" | "nv_fp4" | "fp4" => {
            if profile.arch.supports_nvfp4() {
                make_nvfp4_quant()
            } else {
                let mut q = make_int4_awq_quant(profile.arch.supports_fp8());
                q.downgraded_from_nvfp4 = true;
                q
            }
        }
        "int4_awq" | "awq" | "int4" | "4bit" => make_int4_awq_quant(profile.arch.supports_fp8()),
        "smoothquant" | "int8_sq" | "int8" | "sq" => make_smoothquant_int8(),
        "none" | "fp16" | "bf16" | "full" => {
            let dtype = if req == "fp16" { "float16" } else { "bfloat16" };
            ResolvedQuant {
                qformat: "none".to_string(),
                label: if dtype == "float16" {
                    "FP16 (unquantized)".to_string()
                } else {
                    "BF16 (unquantized)".to_string()
                },
                base_dtype: dtype.to_string(),
                kv_cache_dtype: None,
                downgraded_from_fp8: false,
                downgraded_from_nvfp4: false,
            }
        }
        _ => auto_quantization(cfg, profile, total_vram_gb),
    }
}

fn auto_quantization(
    cfg: &DeployConfig,
    profile: &ResolvedGpuProfile,
    total_vram_gb: f64,
) -> ResolvedQuant {
    let est_fp8 = estimate_model_vram_gb(&cfg.model_path, "fp8");
    match profile.arch {
        NvidiaArch::Blackwell => {
            if est_fp8 <= total_vram_gb * 0.85 {
                make_fp8_quant()
            } else {
                make_nvfp4_quant()
            }
        }
        NvidiaArch::Hopper => {
            if est_fp8 <= total_vram_gb * 0.85 {
                make_fp8_quant()
            } else {
                make_int4_awq_quant(profile.arch.supports_fp8())
            }
        }
        NvidiaArch::Ada => {
            // Keep comfortable KV-cache headroom on 12GB Ada cards (e.g. RTX 4070 12G)
            // while selecting native FP8 on RTX 4090 24G / L40S 48G.
            if est_fp8 <= total_vram_gb * 0.75 {
                make_fp8_quant()
            } else {
                make_int4_awq_quant(profile.arch.supports_fp8())
            }
        }
        NvidiaArch::Ampere | NvidiaArch::AmpereDatacenter | NvidiaArch::TuringOrOlder => {
            make_int4_awq_quant(profile.arch.supports_fp8())
        }
    }
}

fn make_fp8_quant() -> ResolvedQuant {
    ResolvedQuant {
        qformat: "fp8".to_string(),
        label: "FP8 (W8A8 + FP8 KV)".to_string(),
        base_dtype: "bfloat16".to_string(),
        kv_cache_dtype: Some("fp8".to_string()),
        downgraded_from_fp8: false,
        downgraded_from_nvfp4: false,
    }
}

fn make_nvfp4_quant() -> ResolvedQuant {
    ResolvedQuant {
        qformat: "nvfp4".to_string(),
        label: "NVFP4 (Blackwell FP4 + FP8 KV)".to_string(),
        base_dtype: "bfloat16".to_string(),
        kv_cache_dtype: Some("fp8".to_string()),
        downgraded_from_fp8: false,
        downgraded_from_nvfp4: false,
    }
}

fn make_int4_awq_quant(supports_fp8: bool) -> ResolvedQuant {
    ResolvedQuant {
        qformat: "int4_awq".to_string(),
        label: if supports_fp8 {
            "INT4-AWQ (W4A16 + FP8 KV)".to_string()
        } else {
            "INT4-AWQ (W4A16)".to_string()
        },
        base_dtype: "float16".to_string(),
        kv_cache_dtype: if supports_fp8 {
            Some("fp8".to_string())
        } else {
            None
        },
        downgraded_from_fp8: false,
        downgraded_from_nvfp4: false,
    }
}

fn make_smoothquant_int8() -> ResolvedQuant {
    ResolvedQuant {
        qformat: "int8_sq".to_string(),
        label: "SmoothQuant INT8 (W8A8)".to_string(),
        base_dtype: "float16".to_string(),
        kv_cache_dtype: Some("int8".to_string()),
        downgraded_from_fp8: false,
        downgraded_from_nvfp4: false,
    }
}

fn build_stage1_command(model_path: &str, quant: &ResolvedQuant, tp: u32) -> String {
    let model = shell_quote(model_path);
    let ckpt_dir = DEFAULT_CKPT_DIR;
    if quant.qformat == "none" {
        let converter = detect_converter_script(model_path);
        format!(
            "python3 {converter} --model_dir {model} --output_dir {ckpt_dir} --dtype {} --tp_size {tp}",
            quant.base_dtype
        )
    } else {
        let mut cmd = format!(
            "python3 examples/quantization/quantize.py --model_dir {model} --dtype {} --qformat {} --tp_size {tp} --calib_size 512 --output_dir {ckpt_dir}",
            quant.base_dtype, quant.qformat
        );
        if let Some(kv_dtype) = &quant.kv_cache_dtype {
            cmd.push_str(&format!(" --kv_cache_dtype {kv_dtype}"));
        }
        cmd
    }
}

fn detect_converter_script(model_path: &str) -> &'static str {
    let lower = model_path.to_ascii_lowercase();
    // Check base architecture families first so distilled models (e.g. DeepSeek-R1-Distill-Qwen/Llama)
    // route to their actual weight converter.
    if lower.contains("qwen") {
        "examples/qwen/convert_checkpoint.py"
    } else if lower.contains("gemma") {
        "examples/gemma/convert_checkpoint.py"
    } else if lower.contains("llama")
        || lower.contains("mistral")
        || lower.contains("mixtral")
        || lower.contains("ministral")
        || lower.contains("codestral")
    {
        // TensorRT-LLM converts Llama, Mistral, and Mixtral checkpoints via examples/llama.
        "examples/llama/convert_checkpoint.py"
    } else if lower.contains("deepseek-v1")
        || lower.contains("deepseek_v1")
        || lower.contains("deepseek-llm")
        || (lower.contains("deepseek-coder") && !lower.contains("v2"))
    {
        "examples/deepseek_v1/convert_checkpoint.py"
    } else if lower.contains("deepseek") {
        "examples/deepseek_v2/convert_checkpoint.py"
    } else if lower.contains("phi") {
        "examples/phi/convert_checkpoint.py"
    } else {
        "examples/llama/convert_checkpoint.py"
    }
}

fn build_stage2_command(
    max_input_len: u32,
    max_seq_len: u32,
    max_batch_size: u32,
    enable_prefix_caching: bool,
    lora_dir: Option<&str>,
) -> String {
    let ckpt_dir = DEFAULT_CKPT_DIR;
    let engine_dir = DEFAULT_ENGINE_DIR;
    let mut cmd = format!(
        "trtllm-build --checkpoint_dir {ckpt_dir} --output_dir {engine_dir} \
--gemm_plugin auto --gpt_attention_plugin auto \
--max_input_len {max_input_len} --max_seq_len {max_seq_len} --max_batch_size {max_batch_size}"
    );
    if enable_prefix_caching {
        cmd.push_str(" --kv_cache_type paged --use_paged_context_fmha enable");
    }
    if let Some(adapter) = lora_dir {
        cmd.push_str(&format!(
            " --lora_plugin auto --lora_dir {} --max_lora_rank 64",
            shell_quote(adapter)
        ));
    }
    cmd
}

fn build_stage3_serve_command(
    model_path: &str,
    host: &str,
    port: u16,
    tp: u32,
    max_seq_len: u32,
    kv_mem_fraction: f64,
) -> String {
    let engine_dir = DEFAULT_ENGINE_DIR;
    let extra_opts = EXTRA_OPTIONS_FILE;
    let host_arg = shell_quote(host);
    let model_arg = shell_quote(model_path);
    format!(
        "trtllm-serve {engine_dir} --host {host_arg} --port {port} --backend trt \
--tokenizer {model_arg} --tp_size {tp} --max_seq_len {max_seq_len} \
--kv_cache_free_gpu_memory_fraction {kv_mem_fraction:.2} \
--extra_llm_api_options ./{extra_opts}"
    )
}

fn build_pytorch_fast_path_command(
    model_path: &str,
    host: &str,
    port: u16,
    tp: u32,
    max_seq_len: u32,
    kv_mem_fraction: f64,
) -> String {
    let extra_opts = EXTRA_OPTIONS_FILE;
    let host_arg = shell_quote(host);
    let model_arg = shell_quote(model_path);
    format!(
        "trtllm-serve {model_arg} --host {host_arg} --port {port} --backend pytorch \
--tp_size {tp} --max_seq_len {max_seq_len} \
--kv_cache_free_gpu_memory_fraction {kv_mem_fraction:.2} \
--extra_llm_api_options ./{extra_opts}"
    )
}

fn build_ngc_docker_command(port: u16, lora_dir: Option<&str>) -> String {
    let image = NGC_TRTLLM_IMAGE;
    let script = BUILD_SERVE_SCRIPT;
    let mut cmd = format!(
        "docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
-p {port}:{port} \
-v \"$HOME/.cache/huggingface:/root/.cache/huggingface\" \
-v \"$(pwd):/workspace\" -w /workspace \
-e HF_TOKEN=\"${{HF_TOKEN:-}}\""
    );
    if let Some(adapter) = lora_dir.filter(|a| a.starts_with('/')) {
        let mount = shell_quote(&format!("{adapter}:/workspace/lora_adapter:ro"));
        cmd.push_str(&format!(" -v {mount} -e LORA_DIR=/workspace/lora_adapter"));
    }
    cmd.push_str(&format!(" {image} bash /workspace/{script}"));
    cmd
}

#[allow(clippy::too_many_arguments)]
fn render_build_and_serve_script(
    cfg: &DeployConfig,
    profile: &ResolvedGpuProfile,
    quant: &ResolvedQuant,
    host: &str,
    port: u16,
    tp: u32,
    max_input_len: u32,
    max_seq_len: u32,
    max_batch_size: u32,
    kv_mem_fraction: f64,
    lora_dir: Option<&str>,
) -> String {
    let converter = detect_converter_script(&cfg.model_path);
    let model_comment = sanitize_comment(&cfg.model_path);
    let served_comment = sanitize_comment(&cfg.served_model_name);
    let lora_note = match lora_dir {
        Some(dir) => format!("# LoRA adapter  : {}", sanitize_comment(dir)),
        None => "# LoRA adapter  : disabled".to_string(),
    };

    let quoted_model = shell_quote(&cfg.model_path);
    let quoted_ckpt_dir = shell_quote(DEFAULT_CKPT_DIR);
    let quoted_engine_dir = shell_quote(DEFAULT_ENGINE_DIR);
    let quoted_host = shell_quote(host);
    let quoted_extra_opts = shell_quote(EXTRA_OPTIONS_FILE);

    let (lora_default_line, lora_env_line) = match lora_dir {
        Some(dir) => (
            format!("\nDEFAULT_LORA_DIR={}", shell_quote(dir)),
            "\nLORA_DIR=\"${LORA_DIR:-${DEFAULT_LORA_DIR}}\"".to_string(),
        ),
        None => (String::new(), String::new()),
    };

    let stage1_block = if quant.qformat == "none" {
        format!(
            "  python3 {converter} \\\n    --model_dir \"${{MODEL_DIR}}\" \\\n    --output_dir \"${{CKPT_DIR}}\" \\\n    --dtype {} \\\n    --tp_size \"${{TP_SIZE}}\"",
            quant.base_dtype
        )
    } else {
        let mut s = format!(
            "  python3 examples/quantization/quantize.py \\\n    --model_dir \"${{MODEL_DIR}}\" \\\n    --dtype {} \\\n    --qformat {} \\\n    --tp_size \"${{TP_SIZE}}\" \\\n    --calib_size 512 \\\n    --output_dir \"${{CKPT_DIR}}\"",
            quant.base_dtype, quant.qformat
        );
        if let Some(kv_dtype) = &quant.kv_cache_dtype {
            s.push_str(&format!(" \\\n    --kv_cache_dtype {kv_dtype}"));
        }
        s
    };

    let mut stage2_block = format!(
        "  trtllm-build \\\n    --checkpoint_dir \"${{CKPT_DIR}}\" \\\n    --output_dir \"${{ENGINE_DIR}}\" \\\n    --gemm_plugin auto \\\n    --gpt_attention_plugin auto \\\n    --max_input_len {max_input_len} \\\n    --max_seq_len {max_seq_len} \\\n    --max_batch_size {max_batch_size}"
    );
    if cfg.enable_prefix_caching {
        stage2_block
            .push_str(" \\\n    --kv_cache_type paged \\\n    --use_paged_context_fmha enable");
    }
    if lora_dir.is_some() {
        stage2_block.push_str(
            " \\\n    --lora_plugin auto \\\n    --lora_dir \"${LORA_DIR}\" \\\n    --max_lora_rank 64",
        );
    }

    format!(
        r#"#!/usr/bin/env bash
# PanyaForge TensorRT-LLM 3-Stage Build, Quantize & Serve Pipeline
# Target GPU    : {gpu} ({arch}, {sm}, {vram:.0} GB VRAM)
# Model         : {model_comment}
# Served Name   : {served_comment}
# Quantization  : {quant_label}
# Converter     : {converter}
# Limits        : max_input_len={max_input_len}, max_seq_len={max_seq_len}, max_batch_size={max_batch_size}, tp={tp}
{lora_note}
#
# Tip (TRT-LLM 0.17+ zero-compile path): Set USE_PYTORCH_BACKEND=1 to skip engine
# compilation and serve directly with `trtllm-serve <model> --backend pytorch`.
set -euo pipefail

DEFAULT_MODEL_DIR={quoted_model}
DEFAULT_CKPT_DIR={quoted_ckpt_dir}
DEFAULT_ENGINE_DIR={quoted_engine_dir}
DEFAULT_HOST={quoted_host}
EXTRA_OPTIONS_FILE={quoted_extra_opts}{lora_default_line}

MODEL_DIR="${{MODEL_DIR:-${{DEFAULT_MODEL_DIR}}}}"
CKPT_DIR="${{CKPT_DIR:-${{DEFAULT_CKPT_DIR}}}}"
ENGINE_DIR="${{ENGINE_DIR:-${{DEFAULT_ENGINE_DIR}}}}"
HOST="${{HOST:-${{DEFAULT_HOST}}}}"
PORT="${{PORT:-{port}}}"
TP_SIZE="${{TP_SIZE:-{tp}}}"
KV_MEM_FRACTION="${{KV_MEM_FRACTION:-{kv_mem_fraction:.2}}}"
USE_PYTORCH_BACKEND="${{USE_PYTORCH_BACKEND:-0}}"{lora_env_line}

if [[ "${{USE_PYTORCH_BACKEND}}" == "1" ]]; then
  echo "[PanyaForge][TRT-LLM] Starting PyTorch-backend fast path (TRT-LLM 0.17+)..."
  exec trtllm-serve "${{MODEL_DIR}}" \
    --host "${{HOST}}" \
    --port "${{PORT}}" \
    --backend pytorch \
    --tp_size "${{TP_SIZE}}" \
    --max_seq_len {max_seq_len} \
    --kv_cache_free_gpu_memory_fraction "${{KV_MEM_FRACTION}}" \
    --extra_llm_api_options "./${{EXTRA_OPTIONS_FILE}}"
fi

if [[ ! -d "${{CKPT_DIR}}" ]] || [[ -z "$(ls -A "${{CKPT_DIR}}" 2>/dev/null || true)" ]]; then
  echo "[PanyaForge][Stage 1/3] Quantizing / converting HF checkpoint -> ${{CKPT_DIR}}..."
{stage1_block}
else
  echo "[PanyaForge][Stage 1/3] Reusing existing checkpoint at ${{CKPT_DIR}}"
fi

if [[ ! -d "${{ENGINE_DIR}}" ]] || [[ -z "$(ls -A "${{ENGINE_DIR}}" 2>/dev/null || true)" ]]; then
  echo "[PanyaForge][Stage 2/3] Building TensorRT engine -> ${{ENGINE_DIR}}..."
{stage2_block}
else
  echo "[PanyaForge][Stage 2/3] Reusing existing engine at ${{ENGINE_DIR}}"
fi

echo "[PanyaForge][Stage 3/3] Starting OpenAI-compatible TensorRT-LLM server on http://${{HOST}}:${{PORT}}/v1 ..."
exec trtllm-serve "${{ENGINE_DIR}}" \
  --host "${{HOST}}" \
  --port "${{PORT}}" \
  --backend trt \
  --tokenizer "${{MODEL_DIR}}" \
  --tp_size "${{TP_SIZE}}" \
  --max_seq_len {max_seq_len} \
  --kv_cache_free_gpu_memory_fraction "${{KV_MEM_FRACTION}}" \
  --extra_llm_api_options "./${{EXTRA_OPTIONS_FILE}}"
"#,
        gpu = sanitize_comment(&profile.label),
        arch = profile.arch.arch_name(),
        sm = profile.sm_tag,
        vram = profile.vram_gb,
        quant_label = quant.label,
    )
}

fn render_extra_llm_api_options_yaml(
    cfg: &DeployConfig,
    profile: &ResolvedGpuProfile,
    quant: &ResolvedQuant,
    kv_mem_fraction: f64,
    max_batch_size: u32,
    lora_dir: Option<&str>,
) -> String {
    let kv_dtype = if profile.arch.supports_fp8() {
        "fp8"
    } else {
        quant.kv_cache_dtype.as_deref().unwrap_or("auto")
    };
    let block_reuse = if cfg.enable_prefix_caching {
        "true"
    } else {
        "false"
    };

    let extra_opts = EXTRA_OPTIONS_FILE;
    let mut yaml = format!(
        r#"# PanyaForge TensorRT-LLM Extra LLM API Options
# Pass via: --extra_llm_api_options ./{extra_opts}
# Target: {gpu} ({arch}, {sm}) | Quant: {quant_label}

kv_cache_config:
  free_gpu_memory_fraction: {kv_mem_fraction:.2}
  enable_block_reuse: {block_reuse}
  dtype: {kv_dtype}

enable_chunked_prefill: true
max_batch_size: {max_batch_size}

scheduler_config:
  capacity_scheduler_policy: GUARANTEED_NO_EVICT

cuda_graph_config:
  enable_padding: true
  max_batch_size: {cuda_graph_bs}

print_iter_log: false
"#,
        gpu = sanitize_comment(&profile.label),
        arch = profile.arch.arch_name(),
        sm = profile.sm_tag,
        quant_label = quant.label,
        cuda_graph_bs = max_batch_size.min(32),
    );

    if let Some(adapter) = lora_dir {
        let quoted_adapter = yaml_double_quote(adapter);
        yaml.push_str(&format!(
            r#"
lora_config:
  lora_dir:
    - {quoted_adapter}
  max_lora_rank: 64
  max_loras: 4
"#
        ));
    }

    if cfg.enable_tool_calling {
        yaml.push_str(
            "\n# Tool calling enabled: pass OpenAI `tools` / `tool_choice` in /v1/chat/completions.\n",
        );
    }

    yaml
}

fn render_docker_compose_yml(
    cfg: &DeployConfig,
    profile: &ResolvedGpuProfile,
    host: &str,
    port: u16,
    tp: u32,
    lora_dir: Option<&str>,
) -> String {
    let port_binding = if host == "0.0.0.0" || host == "::" {
        yaml_compose_double_quote(&format!("{port}:{port}"))
    } else if host.contains(':') && !host.starts_with('[') {
        yaml_compose_double_quote(&format!("[{host}]:{port}:{port}"))
    } else {
        yaml_compose_double_quote(&format!("{host}:{port}:{port}"))
    };

    let device_count = if tp > 1 {
        tp.to_string()
    } else {
        "all".to_string()
    };

    let (extra_lora_mount, extra_lora_env) = match lora_dir {
        Some(dir) if dir.starts_with('/') => {
            let mount = yaml_compose_double_quote(&format!("{dir}:/workspace/lora_adapter:ro"));
            (
                format!("\n      - {mount}"),
                "\n      LORA_DIR: \"/workspace/lora_adapter\"".to_string(),
            )
        }
        Some(dir) => (
            String::new(),
            format!("\n      LORA_DIR: {}", yaml_compose_double_quote(dir)),
        ),
        None => (String::new(), String::new()),
    };

    let script = BUILD_SERVE_SCRIPT;
    let model_comment = sanitize_comment(&cfg.model_path);
    let compose_model_dir = yaml_compose_double_quote(&cfg.model_path);
    format!(
        r#"# PanyaForge TensorRT-LLM NGC Docker Compose
# Target GPU: {gpu} ({sm}) | Model: {model_comment}
services:
  trtllm:
    image: {image}
    container_name: panyaforge-trtllm
    restart: unless-stopped
    ipc: host
    ulimits:
      memlock: -1
      stack: 67108864
    ports:
      - {port_binding}
    working_dir: /workspace
    volumes:
      - "${{HOME}}/.cache/huggingface:/root/.cache/huggingface"
      - ".:/workspace"{extra_lora_mount}
    environment:
      HF_TOKEN: "${{HF_TOKEN:-}}"
      HOST: "0.0.0.0"
      PORT: "{port}"
      TP_SIZE: "{tp}"
      MODEL_DIR: {compose_model_dir}
      USE_PYTORCH_BACKEND: "${{USE_PYTORCH_BACKEND:-0}}"
      TLLM_LOG_LEVEL: "INFO"{extra_lora_env}
    command: ["bash", "/workspace/{script}"]
    healthcheck:
      test: ["CMD-SHELL", "curl -sf http://127.0.0.1:{port}/health || exit 1"]
      interval: 30s
      timeout: 10s
      retries: 10
      start_period: 120s
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: {device_count}
              capabilities: [gpu]
"#,
        gpu = sanitize_comment(&profile.label),
        sm = profile.sm_tag,
        image = NGC_TRTLLM_IMAGE,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_bilingual_notes(
    profile: &ResolvedGpuProfile,
    quant: &ResolvedQuant,
    tp: u32,
    total_vram_gb: f64,
    estimated_vram_gb: f64,
    lora_dir: Option<&str>,
    pytorch_fast_path_cmd: &str,
) -> (Vec<String>, Vec<String>) {
    let mut en = Vec::new();
    let mut th = Vec::new();

    // 1. Architecture & precision guidance
    match profile.arch {
        NvidiaArch::Blackwell => {
            if quant.qformat == "nvfp4" {
                en.push(format!(
                    "Blackwell ({}) detected: native NVFP4 (`--qformat nvfp4`) + FP8 KV cache enabled for ~2x smaller weights and maximum throughput on 32B+ models.",
                    profile.sm_tag
                ));
                th.push(format!(
                    "สถาปัตยกรรม Blackwell ({}) รองรับ NVFP4 Tensor Core แบบเนทีฟ: เปิดใช้ NVFP4 (`--qformat nvfp4`) คู่กับ FP8 KV Cache เพื่อลดขนาดน้ำหนักโมเดลลงราว 2 เท่าโดยยังคงความแม่นยำสูง เหมาะกับการรันโมเดล 32B+ ให้ได้ความเร็วสูงสุดบนการ์ดตระกูล Blackwell",
                    profile.sm_tag
                ));
            } else {
                en.push(format!(
                    "Blackwell ({}) detected: native FP8 and NVFP4 Tensor Cores are supported. Selected {} — switch to `--qformat nvfp4` for ~2x smaller weights on 32B+ models.",
                    profile.sm_tag, quant.label
                ));
                th.push(format!(
                    "สถาปัตยกรรม Blackwell ({}) รองรับทั้ง FP8 และ NVFP4 Tensor Core แบบเนทีฟ: แผนนี้เลือกใช้ {} เพื่อให้ได้คุณภาพและความเร็วที่สมดุล — หากต้องการรันโมเดลขนาดใหญ่ระดับ 32B+ สามารถสลับเป็น `--qformat nvfp4` เพื่อลดขนาดน้ำหนักลงราว 2 เท่าและประหยัด VRAM ได้มากขึ้น",
                    profile.sm_tag, quant.label
                ));
            }
        }
        NvidiaArch::Ada => {
            en.push(format!(
                "Ada Lovelace ({}) detected: native FP8 Tensor Cores + FP8 KV cache deliver ~1.6-2x faster throughput than FP16. Selected {} (INT4-AWQ is recommended for 12GB RTX 4070 or larger models).",
                profile.sm_tag, quant.label
            ));
            th.push(format!(
                "สถาปัตยกรรม Ada Lovelace ({}) รองรับ FP8 Tensor Core และ FP8 KV Cache แบบเนทีฟ: ให้ความเร็วสูงกว่า FP16/BF16 ประมาณ 1.6–2 เท่าโดยแทบไม่เสียคุณภาพ แผนนี้เลือกใช้ {} (หากใช้การ์ด 12GB อย่าง RTX 4070 หรือโมเดลขนาดใหญ่ แนะนำ INT4-AWQ เพื่อเหลือพื้นที่ VRAM ให้ KV Cache)",
                profile.sm_tag, quant.label
            ));
        }
        NvidiaArch::Hopper => {
            en.push(format!(
                "Hopper ({}) detected: native FP8 GEMM + FP8 KV cache enabled with {}. Combine with NVLink `--tp_size` for multi-GPU scaling.",
                profile.sm_tag, quant.label
            ));
            th.push(format!(
                "สถาปัตยกรรม Hopper ({}) รองรับ FP8 GEMM และ FP8 KV Cache แบบเนทีฟ: แผนนี้เลือกใช้ {} และสามารถขยายการทำงานข้ามหลายการ์ดจอผ่าน NVLink ด้วย `--tp_size` ได้เต็มประสิทธิภาพ",
                profile.sm_tag, quant.label
            ));
        }
        NvidiaArch::Ampere | NvidiaArch::AmpereDatacenter | NvidiaArch::TuringOrOlder => {
            en.push(format!(
                "Ampere ({}) selected: FP8 requires sm_89+ (Ada Lovelace / Hopper / Blackwell) and is not hardware-accelerated on Ampere. Using {} (SmoothQuant INT8 `--qformat int8_sq` is also supported).",
                profile.sm_tag, quant.label
            ));
            th.push(format!(
                "สถาปัตยกรรม Ampere ({}): การประมวลผล FP8 ต้องใช้การ์ดจอระดับ sm_89 ขึ้นไป (Ada Lovelace / Hopper / Blackwell) จึงไม่มีตัวเร่งฮาร์ดแวร์บน Ampere แผนนี้จึงเลือกใช้ {} เพื่อลดการใช้ VRAM และเร่งความเร็วการสร้างโทเคนตามแบนด์วิดท์หน่วยความจำ (และยังรองรับ SmoothQuant INT8 ผ่าน `--qformat int8_sq` ได้ด้วย)",
                profile.sm_tag, quant.label
            ));
        }
    }

    if quant.downgraded_from_fp8 {
        en.push(format!(
            "Auto-adjusted requested `fp8` -> `int4_awq` because {} ({}) lacks FP8 Tensor Cores (requires sm_89+ Ada/Hopper/Blackwell).",
            profile.label, profile.sm_tag
        ));
        th.push(format!(
            "ปรับค่า quantization จาก `fp8` เป็น `int4_awq` ให้อัตโนมัติ เนื่องจาก {} ({}) ไม่มี FP8 Tensor Core (รองรับตั้งแต่ sm_89 ขึ้นไปบน Ada / Hopper / Blackwell)",
            profile.label, profile.sm_tag
        ));
    }

    if quant.downgraded_from_nvfp4 {
        en.push(format!(
            "Warning: auto-adjusted requested `nvfp4` -> `int4_awq` because NVFP4 requires Blackwell (sm_120/sm_100), not {} ({}).",
            profile.label, profile.sm_tag
        ));
        th.push(format!(
            "คำเตือน: ปรับค่า quantization จาก `nvfp4` เป็น `int4_awq` ให้อัตโนมัติ เนื่องจาก NVFP4 ใช้งานได้เฉพาะสถาปัตยกรรม Blackwell (sm_120/sm_100) เท่านั้น ไม่รองรับบน {} ({})",
            profile.label, profile.sm_tag
        ));
    }

    // 2. TRT-LLM 0.17+ zero-compile PyTorch backend fast path
    let script = BUILD_SERVE_SCRIPT;
    en.push(format!(
        "Zero-compile TRT-LLM 0.17+ PyTorch-backend fast path (no offline `trtllm-build` step): run `{pytorch_fast_path_cmd}` (`trtllm-serve <model> --backend pytorch`, or set `USE_PYTORCH_BACKEND=1 ./{script}`). Use `--backend trt` for lowest production latency."
    ));
    th.push(format!(
        "เลือกโหมดเสิร์ฟได้ 2 แบบ: (1) โหมดเร่งด่วนไม่ต้องคอมไพล์ (TRT-LLM 0.17+) ใช้ `trtllm-serve <model> --backend pytorch` (รัน `{pytorch_fast_path_cmd}` หรือตั้ง `USE_PYTORCH_BACKEND=1 ./{script}`) เปิดใช้งานจากโมเดล HuggingFace ได้ทันที เหมาะกับทดสอบและสลับโมเดลบ่อย (2) โหมด Production ใช้ compiled TensorRT engine (`--backend trt`) ที่ผ่าน `trtllm-build` ซึ่งปรับแต่งเคอร์เนลเฉพาะรุ่นการ์ดจอ ทำให้ได้ความหน่วงต่ำสุดและ throughput สูงสุด"
    ));

    // 3. Engine portability & desktop RTX VRAM tips
    en.push(
        "Built TensorRT engines (`./trt_engine`) are tied to the exact GPU SM architecture, TensorRT-LLM version, and `tp_size`; rebuild whenever you change GPUs or upgrade the NGC image. On desktop RTX GPUs driving a display, keep `free_gpu_memory_fraction` <= 0.85 to avoid OOM."
            .to_string(),
    );
    th.push(
        "ข้อควรจำของ compiled TensorRT engine (`./trt_engine`): ไฟล์ engine ผูกติดกับรุ่นสถาปัตยกรรม GPU (SM), เวอร์ชัน TensorRT-LLM และค่า `tp_size` จึงต้องรัน `trtllm-build` ใหม่ทุกครั้งที่ย้ายรุ่นการ์ดจอหรืออัปเกรด NGC image ส่วนเครื่องเดสก์ท็อป RTX ที่ต่อจอภาพอยู่ควรจำกัด `free_gpu_memory_fraction` ไม่เกิน 0.85 เพื่อป้องกัน VRAM เต็ม (OOM)"
            .to_string(),
    );

    // 4. LoRA note
    if let Some(adapter) = lora_dir {
        let adapter_arg = shell_quote(adapter);
        en.push(format!(
            "Dynamic LoRA enabled via `--lora_plugin auto --lora_dir {adapter_arg}`: pass a HuggingFace PEFT adapter directory containing `adapter_config.json` and `adapter_model.safetensors`."
        ));
        th.push(format!(
            "เปิดใช้งาน Dynamic LoRA ผ่าน `--lora_plugin auto --lora_dir {adapter_arg}`: ระบุโฟลเดอร์ HuggingFace PEFT adapter ที่มีไฟล์ `adapter_config.json` และ `adapter_model.safetensors`"
        ));
    }

    // 5. VRAM headroom check
    if estimated_vram_gb > total_vram_gb * 0.92 {
        en.push(format!(
            "VRAM warning: estimated requirement (~{estimated_vram_gb:.1} GB) is tight or exceeds target GPU capacity ({total_vram_gb:.0} GB across TP={tp}). Consider `int4_awq` / `nvfp4`, lower `--max_seq_len`, or increase `--tp_size`."
        ));
        th.push(format!(
            "คำเตือน VRAM: หน่วยความจำที่คาดว่าจะใช้งาน (~{estimated_vram_gb:.1} GB) ใกล้เต็มหรือเกินความจุการ์ดจอเป้าหมาย ({total_vram_gb:.0} GB รวม TP={tp}) แนะนำลดความแม่นยำเป็น `int4_awq` หรือ `nvfp4`, ลด `--max_seq_len` หรือเพิ่ม `--tp_size`"
        ));
    }

    // 6. Cross-platform / non-NVIDIA host note
    if let Some(non_nv) = &profile.requested_non_nvidia_profile {
        en.push(format!(
            "TensorRT-LLM requires an NVIDIA CUDA GPU (Linux or Windows WSL2); profile `{non_nv}` cannot run TRT-LLM locally. Generated artifacts target an NVIDIA RTX 4090 template—use MLX on Apple Silicon or llama.cpp/vLLM on CPU/ROCm."
        ));
        th.push(format!(
            "TensorRT-LLM รองรับเฉพาะการ์ดจอ NVIDIA CUDA (บน Linux หรือ Windows WSL2) จึงไม่สามารถรันบนโปรไฟล์ `{non_nv}` โดยตรงได้ ระบบสร้างไฟล์แม่แบบสำหรับ RTX 4090 ไว้ให้แทน — หากใช้งานบน Apple Silicon แนะนำ MLX หรือใช้ llama.cpp / vLLM สำหรับ CPU และ ROCm"
        ));
    } else if profile.host_lacks_nvidia {
        en.push(
            "No local NVIDIA GPU detected on this host: copy the generated scripts and `docker-compose.trtllm.yml` to your NVIDIA RTX Linux/WSL2 machine to build and serve."
                .to_string(),
        );
        th.push(
            "ไม่พบการ์ดจอ NVIDIA บนเครื่องนี้: สามารถคัดลอกสคริปต์และไฟล์ `docker-compose.trtllm.yml` ที่สร้างขึ้นไปรัน build และ serve บนเครื่อง NVIDIA RTX (Linux/WSL2) ได้ทันที"
                .to_string(),
        );
    }

    (en, th)
}

fn recommended_max_batch_size(total_vram_gb: f64) -> u32 {
    if total_vram_gb >= 48.0 {
        64
    } else if total_vram_gb >= 24.0 {
        32
    } else if total_vram_gb >= 16.0 {
        16
    } else {
        8
    }
}

fn normalize_gpu_mem_utilization(raw: f64) -> f64 {
    if raw.is_finite() && raw > 0.0 {
        raw.clamp(0.5, 0.95)
    } else {
        0.88
    }
}

fn clean_host(raw: &str) -> String {
    let t = raw.trim();
    if t.is_empty() || t.chars().any(|c| c.is_control() || c.is_whitespace()) {
        "127.0.0.1".to_string()
    } else {
        t.to_string()
    }
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-' | ':' | '@' | '+'))
    {
        s.to_string()
    } else if s.as_bytes().iter().any(u8::is_ascii_control) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(s.len() + 3);
        out.push_str("$'");
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '\'' => out.push_str("\\'"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\0' => {}
                c if c.is_ascii_control() => {
                    let b = c as u8;
                    out.push_str("\\x");
                    out.push(HEX[(b >> 4) as usize] as char);
                    out.push(HEX[(b & 0x0f) as usize] as char);
                }
                _ => out.push(ch),
            }
        }
        out.push('\'');
        out
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn yaml_double_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') => {
                let code = c as u32;
                let _ = std::fmt::Write::write_fmt(&mut out, format_args!("\\u{code:04x}"));
            }
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn yaml_compose_double_quote(s: &str) -> String {
    let escaped_dollars = s.replace('$', "$$");
    yaml_double_quote(&escaped_dollars)
}

fn sanitize_comment(s: &str) -> String {
    s.replace(['\r', '\n', '\u{0085}', '\u{2028}', '\u{2029}'], " ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::GpuDeviceInfo;

    fn mock_hw(nvidia_gpu: Option<GpuDeviceInfo>) -> HardwareInfo {
        let has_nvidia_rtx = nvidia_gpu.is_some();
        let gpus = nvidia_gpu.into_iter().collect();
        HardwareInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_cores: 16,
            system_ram_gb: 64.0,
            is_apple_silicon: false,
            has_nvidia_rtx,
            has_amd_rocm: false,
            gpus,
            detected_python_envs: vec![],
            available_train_backends: vec![],
            available_serve_engines: vec!["tensorrt_llm".to_string()],
            recommended_train_backend: "unsloth".to_string(),
            recommended_serve_engine: "tensorrt_llm".to_string(),
        }
    }

    fn base_cfg(profile: &str) -> DeployConfig {
        DeployConfig {
            engine: DeployEngine::TensorrtLlm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            adapter_path: None,
            served_model_name: "panyaforge-trt".to_string(),
            quantization: "auto".to_string(),
            host: "127.0.0.1".to_string(),
            port: 8000,
            tensor_parallel: 1,
            gpu_memory_utilization: 0.85,
            max_model_len: 8192,
            gpu_profile: profile.to_string(),
            enable_lora: false,
            enable_prefix_caching: true,
            enable_tool_calling: true,
        }
    }

    #[test]
    fn rtx_5090_blackwell_uses_fp8_and_documents_nvfp4() {
        let cfg = base_cfg("rtx_5090_32g");
        let hw = mock_hw(Some(GpuDeviceInfo {
            vendor: "nvidia".to_string(),
            name: "NVIDIA GeForce RTX 5090".to_string(),
            vram_gb: 32.0,
            compute_capability: Some("12.0".to_string()),
            driver_or_cuda: Some("570.86".to_string()),
        }));

        let plan = build_tensorrt_plan(&cfg, &hw);
        assert_eq!(plan.engine, "tensorrt_llm");
        assert!(plan.target_hardware.contains("sm_120"));
        assert!(plan.title.contains("Blackwell"));
        assert_eq!(plan.quantize_commands.len(), 2);
        assert!(plan.quantize_commands[0].contains("examples/quantization/quantize.py"));
        assert!(plan.quantize_commands[0].contains("--qformat fp8"));
        assert!(plan.quantize_commands[0].contains("--kv_cache_dtype fp8"));
        assert!(plan.quantize_commands[1].contains("trtllm-build"));
        assert!(plan.quantize_commands[1].contains("--gemm_plugin auto"));
        assert!(plan.quantize_commands[1].contains("--gpt_attention_plugin auto"));
        assert!(plan.quantize_commands[1].contains("--max_input_len 6144"));
        assert!(plan.quantize_commands[1].contains("--max_seq_len 8192"));
        assert!(!plan.quantize_commands[1].contains("--lora_plugin"));
        assert!(plan.serve_command.contains("trtllm-serve ./trt_engine"));
        assert!(plan.serve_command.contains("--backend trt"));
        assert_eq!(plan.openai_endpoint, "http://127.0.0.1:8000/v1");
        assert!(plan.notes_en.iter().any(|n| n.contains("nvfp4")));
        assert!(plan.notes_en.iter().any(|n| n.contains("--backend pytorch")));
        assert!(!plan.notes_th.is_empty());
    }

    #[test]
    fn rtx_5090_large_model_auto_selects_nvfp4() {
        let mut cfg = base_cfg("rtx_5090_32g");
        cfg.model_path = "Qwen/Qwen2.5-32B-Instruct".to_string();
        let hw = mock_hw(None);

        let plan = build_tensorrt_plan(&cfg, &hw);
        assert!(plan.quantize_commands[0].contains("--qformat nvfp4"));
        assert!(plan.title.contains("NVFP4"));
    }

    #[test]
    fn rtx_4090_ada_uses_fp8_and_rtx_4070_12g_uses_int4_awq_for_7b() {
        let hw = mock_hw(None);

        let plan_4090 = build_tensorrt_plan(&base_cfg("rtx_4090_24g"), &hw);
        assert!(plan_4090.target_hardware.contains("sm_89"));
        assert!(plan_4090.quantize_commands[0].contains("--qformat fp8"));
        assert!(plan_4090.quantize_commands[0].contains("--kv_cache_dtype fp8"));

        let plan_4070 = build_tensorrt_plan(&base_cfg("rtx_4070_12g"), &hw);
        assert!(plan_4070.target_hardware.contains("sm_89"));
        assert!(plan_4070.quantize_commands[0].contains("--qformat int4_awq"));
    }

    #[test]
    fn rtx_3090_ampere_uses_int4_awq_and_warns_fp8_needs_sm89() {
        let hw = mock_hw(Some(GpuDeviceInfo {
            vendor: "nvidia".to_string(),
            name: "NVIDIA GeForce RTX 3090".to_string(),
            vram_gb: 24.0,
            compute_capability: Some("8.6".to_string()),
            driver_or_cuda: Some("550.54".to_string()),
        }));

        // Auto profile detects sm_86 from HardwareInfo
        let auto_plan = build_tensorrt_plan(&base_cfg("auto"), &hw);
        assert!(auto_plan.target_hardware.contains("sm_86"));
        assert!(auto_plan.quantize_commands[0].contains("--qformat int4_awq"));
        assert!(!auto_plan.quantize_commands[0].contains("--qformat fp8"));
        assert!(auto_plan.notes_en.iter().any(|n| n.contains("sm_89+")));
        assert!(auto_plan.notes_th.iter().any(|n| n.contains("sm_89")));

        // Explicit FP8 on RTX 3090 safely downgrades to int4_awq with warning
        let mut fp8_cfg = base_cfg("rtx_3090_24g");
        fp8_cfg.quantization = "fp8".to_string();
        let downgraded = build_tensorrt_plan(&fp8_cfg, &hw);
        assert!(downgraded.quantize_commands[0].contains("--qformat int4_awq"));
        assert!(downgraded
            .notes_en
            .iter()
            .any(|n| n.contains("Auto-adjusted requested `fp8` -> `int4_awq`")));

        // Explicit smoothquant INT8 works on Ampere
        let mut sq_cfg = base_cfg("rtx_3090_24g");
        sq_cfg.quantization = "smoothquant".to_string();
        let sq_plan = build_tensorrt_plan(&sq_cfg, &hw);
        assert!(sq_plan.quantize_commands[0].contains("--qformat int8_sq"));
    }

    #[test]
    fn lora_plugin_flags_included_only_when_enabled_with_adapter() {
        let hw = mock_hw(None);
        let mut cfg = base_cfg("rtx_4090_24g");
        cfg.enable_lora = true;
        cfg.adapter_path = Some("/data/adapters/thai-lora".to_string());

        let plan = build_tensorrt_plan(&cfg, &hw);
        assert!(plan.quantize_commands[1].contains("--lora_plugin auto"));
        assert!(plan
            .quantize_commands[1]
            .contains("--lora_dir /data/adapters/thai-lora"));
        assert!(plan
            .config_files
            .get(EXTRA_OPTIONS_FILE)
            .unwrap()
            .contains("lora_config:"));
        assert!(plan
            .docker_command
            .as_deref()
            .unwrap()
            .contains("/data/adapters/thai-lora:/workspace/lora_adapter:ro"));

        // Enabled without adapter_path -> no LoRA flags
        cfg.adapter_path = None;
        let no_adapter = build_tensorrt_plan(&cfg, &hw);
        assert!(!no_adapter.quantize_commands[1].contains("--lora_plugin"));
        assert!(!no_adapter
            .config_files
            .get(EXTRA_OPTIONS_FILE)
            .unwrap()
            .contains("lora_config:"));
    }

    #[test]
    fn ngc_docker_and_required_config_files_generated() {
        let hw = mock_hw(None);
        let mut cfg = base_cfg("h100_80g");
        cfg.host = "0.0.0.0".to_string();
        cfg.port = 8088;
        cfg.tensor_parallel = 2;

        let plan = build_tensorrt_plan(&cfg, &hw);
        assert_eq!(plan.openai_endpoint, "http://127.0.0.1:8088/v1");
        assert!(plan.target_hardware.contains("sm_90"));
        assert!(plan.target_hardware.contains("TP=2"));

        let docker = plan.docker_command.as_deref().unwrap();
        assert!(docker.contains("nvcr.io/nvidia/tensorrt-llm/release:latest"));
        assert!(docker.contains("--gpus all"));
        assert!(docker.contains("--ipc=host"));
        assert!(docker.contains("--ulimit memlock=-1"));
        assert!(docker.contains("-p 8088:8088"));

        assert!(plan.config_files.contains_key("build_and_serve_trtllm.sh"));
        assert!(plan
            .config_files
            .contains_key("trtllm_extra_llm_api_options.yaml"));
        assert!(plan.config_files.contains_key("docker-compose.trtllm.yml"));

        let script = &plan.config_files["build_and_serve_trtllm.sh"];
        assert!(script.contains("USE_PYTORCH_BACKEND"));
        assert!(script.contains("--backend pytorch"));
        assert!(script.contains("--backend trt"));

        let yaml = &plan.config_files["trtllm_extra_llm_api_options.yaml"];
        assert!(yaml.contains("free_gpu_memory_fraction: 0.85"));
        assert!(yaml.contains("enable_block_reuse: true"));

        let compose = &plan.config_files["docker-compose.trtllm.yml"];
        assert!(compose.contains("nvcr.io/nvidia/tensorrt-llm/release:latest"));
        assert!(compose.contains("memlock: -1"));
        assert!(compose.contains("ipc: host"));
        assert!(compose.contains("count: 2"));
    }

    #[test]
    fn unquantized_mode_uses_convert_checkpoint() {
        let hw = mock_hw(None);
        let mut cfg = base_cfg("rtx_4090_24g");
        cfg.quantization = "none".to_string();

        let plan = build_tensorrt_plan(&cfg, &hw);
        assert!(plan.quantize_commands[0].contains("examples/qwen/convert_checkpoint.py"));
        assert!(plan.quantize_commands[0].contains("--dtype bfloat16"));
    }

    #[test]
    fn extra_llm_api_options_yaml_keys_clamping_and_kv_dtype() {
        let hw = mock_hw(None);

        // Low gpu_memory_utilization clamps to 0.50; Ada (sm_89) sets kv_cache_config.dtype: fp8
        let mut low_cfg = base_cfg("rtx_4090_24g");
        low_cfg.gpu_memory_utilization = 0.20;
        low_cfg.enable_prefix_caching = true;
        let low_plan = build_tensorrt_plan(&low_cfg, &hw);
        let low_yaml = &low_plan.config_files[EXTRA_OPTIONS_FILE];
        assert!(low_yaml.contains("kv_cache_config:"));
        assert!(low_yaml.contains("free_gpu_memory_fraction: 0.50"));
        assert!(low_yaml.contains("enable_block_reuse: true"));
        assert!(low_yaml.contains("dtype: fp8"));

        // High gpu_memory_utilization clamps to 0.95; Hopper (sm_90) and Blackwell (sm_120) use dtype: fp8
        for profile in ["h100_80g", "rtx_5090_32g", "rtx_4070_12g"] {
            let mut high_cfg = base_cfg(profile);
            high_cfg.gpu_memory_utilization = 0.99;
            high_cfg.enable_prefix_caching = false;
            let plan = build_tensorrt_plan(&high_cfg, &hw);
            let yaml = &plan.config_files[EXTRA_OPTIONS_FILE];
            assert!(yaml.contains("free_gpu_memory_fraction: 0.95"));
            assert!(yaml.contains("enable_block_reuse: false"));
            assert!(yaml.contains("dtype: fp8"));
        }

        // Ampere (sm_86) does not enable FP8 KV cache
        let ampere_plan = build_tensorrt_plan(&base_cfg("rtx_3090_24g"), &hw);
        let ampere_yaml = &ampere_plan.config_files[EXTRA_OPTIONS_FILE];
        assert!(ampere_yaml.contains("dtype: auto"));
        assert!(!ampere_yaml.contains("dtype: fp8"));
    }

    #[test]
    fn explicit_nvfp4_on_blackwell_and_downgrade_warning_on_rtx_4090() {
        let hw = mock_hw(None);

        // Explicit nvfp4 on Blackwell RTX 5090 (sm_120) succeeds with --qformat nvfp4
        let mut cfg_5090 = base_cfg("rtx_5090_32g");
        cfg_5090.quantization = "nvfp4".to_string();
        let plan_5090 = build_tensorrt_plan(&cfg_5090, &hw);
        assert!(plan_5090.quantize_commands[0].contains("--qformat nvfp4"));
        assert!(plan_5090.quantize_commands[0].contains("--kv_cache_dtype fp8"));
        assert!(plan_5090.title.contains("NVFP4"));
        assert!(!plan_5090
            .notes_en
            .iter()
            .any(|n| n.contains("auto-adjusted requested `nvfp4`")));

        // Explicit nvfp4 on RTX 4090 (sm_89, < sm_120) warns and falls back to int4_awq
        let mut cfg_4090 = base_cfg("rtx_4090_24g");
        cfg_4090.quantization = "nvfp4".to_string();
        let plan_4090 = build_tensorrt_plan(&cfg_4090, &hw);
        assert!(plan_4090.quantize_commands[0].contains("--qformat int4_awq"));
        assert!(!plan_4090.quantize_commands[0].contains("--qformat nvfp4"));
        assert!(plan_4090.quantize_commands[0].contains("--kv_cache_dtype fp8"));
        assert!(plan_4090.notes_en.iter().any(|n| {
            n.contains("Warning:")
                && n.contains("`nvfp4` -> `int4_awq`")
                && n.contains("Blackwell")
                && n.contains("sm_120")
        }));
        assert!(plan_4090
            .notes_th
            .iter()
            .any(|n| n.contains("`nvfp4`") && n.contains("`int4_awq`")));
        assert!(plan_4090.config_files[EXTRA_OPTIONS_FILE].contains("dtype: fp8"));
    }

    #[test]
    fn model_family_converter_paths_and_zero_compile_pytorch_note() {
        let hw = mock_hw(None);
        let cases = [
            (
                "Qwen/Qwen2.5-7B-Instruct",
                "examples/qwen/convert_checkpoint.py",
            ),
            (
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
                "examples/qwen/convert_checkpoint.py",
            ),
            (
                "google/gemma-3-12b-it",
                "examples/gemma/convert_checkpoint.py",
            ),
            (
                "scb10x/typhoon2.1-gemma3-12b",
                "examples/gemma/convert_checkpoint.py",
            ),
            (
                "meta-llama/Llama-3.1-8B-Instruct",
                "examples/llama/convert_checkpoint.py",
            ),
            (
                "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
                "examples/llama/convert_checkpoint.py",
            ),
            (
                "mistralai/Mistral-7B-Instruct-v0.3",
                "examples/llama/convert_checkpoint.py",
            ),
            (
                "mistralai/Mixtral-8x7B-Instruct-v0.1",
                "examples/llama/convert_checkpoint.py",
            ),
            (
                "deepseek-ai/DeepSeek-V3",
                "examples/deepseek_v2/convert_checkpoint.py",
            ),
            (
                "deepseek-ai/DeepSeek-R1",
                "examples/deepseek_v2/convert_checkpoint.py",
            ),
            (
                "deepseek-ai/deepseek-llm-7b-chat",
                "examples/deepseek_v1/convert_checkpoint.py",
            ),
        ];

        for (model_path, expected_converter) in cases {
            let mut cfg = base_cfg("rtx_4090_24g");
            cfg.model_path = model_path.to_string();
            cfg.quantization = "none".to_string();
            let plan = build_tensorrt_plan(&cfg, &hw);
            assert!(
                plan.quantize_commands[0].contains(expected_converter),
                "model `{model_path}` expected `{expected_converter}`, got `{}`",
                plan.quantize_commands[0]
            );
            assert!(plan
                .notes_en
                .iter()
                .any(|n| n.contains("--backend pytorch")));
            assert!(plan.config_files[BUILD_SERVE_SCRIPT].contains("--backend pytorch"));
        }
    }

    #[test]
    fn build_and_serve_script_safely_quotes_paths_with_spaces() {
        let hw = mock_hw(None);
        let mut cfg = base_cfg("rtx_5090_32g");
        cfg.model_path = "/Users/thai dev/models/Qwen 2.5 7B".to_string();
        cfg.enable_lora = true;
        cfg.adapter_path = Some("/Users/thai dev/adapters/thai lora v1".to_string());

        let plan = build_tensorrt_plan(&cfg, &hw);
        let script = &plan.config_files[BUILD_SERVE_SCRIPT];

        // Default path variables are single-quoted via shell_quote
        assert!(script.contains("DEFAULT_MODEL_DIR='/Users/thai dev/models/Qwen 2.5 7B'"));
        assert!(script.contains("DEFAULT_LORA_DIR='/Users/thai dev/adapters/thai lora v1'"));
        assert!(script.contains("MODEL_DIR=\"${MODEL_DIR:-${DEFAULT_MODEL_DIR}}\""));
        assert!(script.contains("LORA_DIR=\"${LORA_DIR:-${DEFAULT_LORA_DIR}}\""));

        // Every command invocation double-quotes variable expansions so spaces never word-split
        assert!(script.contains("exec trtllm-serve \"${MODEL_DIR}\""));
        assert!(script.contains("--model_dir \"${MODEL_DIR}\""));
        assert!(script.contains("--output_dir \"${CKPT_DIR}\""));
        assert!(script.contains("--checkpoint_dir \"${CKPT_DIR}\""));
        assert!(script.contains("--output_dir \"${ENGINE_DIR}\""));
        assert!(script.contains("--lora_dir \"${LORA_DIR}\""));
        assert!(script.contains("--tokenizer \"${MODEL_DIR}\""));
        assert!(script.contains("exec trtllm-serve \"${ENGINE_DIR}\""));

        // Standalone commands and YAML artifacts also safely quote paths with spaces
        assert!(plan.quantize_commands[0]
            .contains("--model_dir '/Users/thai dev/models/Qwen 2.5 7B'"));
        assert!(plan.quantize_commands[1]
            .contains("--lora_dir '/Users/thai dev/adapters/thai lora v1'"));
        assert!(plan
            .serve_command
            .contains("--tokenizer '/Users/thai dev/models/Qwen 2.5 7B'"));
        assert!(plan
            .docker_command
            .as_deref()
            .unwrap()
            .contains("'/Users/thai dev/adapters/thai lora v1:/workspace/lora_adapter:ro'"));

        let yaml = &plan.config_files[EXTRA_OPTIONS_FILE];
        assert!(yaml.contains("- \"/Users/thai dev/adapters/thai lora v1\""));

        let compose = &plan.config_files[DOCKER_COMPOSE_FILE];
        assert!(compose.contains("MODEL_DIR: \"/Users/thai dev/models/Qwen 2.5 7B\""));
        assert!(compose.contains("\"/Users/thai dev/adapters/thai lora v1:/workspace/lora_adapter:ro\""));
        assert!(compose.contains("LORA_DIR: \"/workspace/lora_adapter\""));

        // Single quotes inside spaced paths are also safely escaped in bash
        cfg.model_path = "/data/team's models/qwen 7b".to_string();
        let quoted_plan = build_tensorrt_plan(&cfg, &hw);
        let quoted_script = &quoted_plan.config_files[BUILD_SERVE_SCRIPT];
        assert!(quoted_script.contains("DEFAULT_MODEL_DIR='/data/team'\\''s models/qwen 7b'"));
    }

    #[test]
    fn test_adversarial_tensorrt_extreme_configs() {
        // 1. Extreme numeric values: tp=0, max_model_len=0, port=0, NaN/0.0/-0.5/5.0/Inf gpu_memory_utilization
        let hw = mock_hw(None);
        for (util, expected_frac) in [
            (f64::NAN, "0.88"),
            (0.0, "0.88"),
            (-0.5, "0.88"),
            (f64::INFINITY, "0.88"),
            (f64::NEG_INFINITY, "0.88"),
            (5.0, "0.95"),
        ] {
            let mut cfg = base_cfg("rtx_4090_24g");
            cfg.tensor_parallel = 0;
            cfg.max_model_len = 0;
            cfg.port = 0;
            cfg.gpu_memory_utilization = util;

            let plan = build_tensorrt_plan(&cfg, &hw);
            assert!(plan.estimated_vram_gb.is_finite() && plan.estimated_vram_gb > 0.0);
            assert_eq!(plan.openai_endpoint, "http://127.0.0.1:8000/v1");

            // Never produces --tp_size 0, NaN, inf, or non-positive max_input_len
            assert!(!plan.quantize_commands[0].contains("--tp_size 0"));
            assert!(plan.quantize_commands[0].contains("--tp_size 1"));
            assert!(plan.quantize_commands[1].contains("--max_seq_len 512"));
            assert!(plan.quantize_commands[1].contains("--max_input_len 384"));
            assert!(!plan.quantize_commands[1].contains("--max_input_len -"));
            assert!(!plan.quantize_commands[1].contains("--max_input_len 0"));

            assert!(!plan.serve_command.contains("--tp_size 0"));
            assert!(plan.serve_command.contains("--tp_size 1"));
            assert!(plan
                .serve_command
                .contains(&format!("--kv_cache_free_gpu_memory_fraction {expected_frac}")));
            assert!(!plan.serve_command.contains("NaN"));
            assert!(!plan.serve_command.contains("inf"));

            let script = &plan.config_files[BUILD_SERVE_SCRIPT];
            assert!(script.contains("TP_SIZE=\"${TP_SIZE:-1}\""));
            assert!(!script.contains("TP_SIZE=\"${TP_SIZE:-0}\""));
            assert!(script.contains(&format!(
                "KV_MEM_FRACTION=\"${{KV_MEM_FRACTION:-{expected_frac}}}\""
            )));
            assert!(script.contains("--max_input_len 384"));
            assert!(script.contains("--max_seq_len 512"));
            assert!(!script.contains("NaN"));
            assert!(!script.contains("inf"));

            let yaml = &plan.config_files[EXTRA_OPTIONS_FILE];
            assert!(yaml.contains(&format!("free_gpu_memory_fraction: {expected_frac}")));
            assert!(!yaml.contains("NaN"));
            assert!(!yaml.contains("inf"));

            let compose = &plan.config_files[DOCKER_COMPOSE_FILE];
            assert!(compose.contains("TP_SIZE: \"1\""));
            assert!(!compose.contains("TP_SIZE: \"0\""));
        }

        // Huge max_model_len must not overflow or produce negative max_input_len
        let mut max_len_cfg = base_cfg("rtx_5090_32g");
        max_len_cfg.max_model_len = u32::MAX;
        let max_len_plan = build_tensorrt_plan(&max_len_cfg, &hw);
        assert!(max_len_plan
            .quantize_commands[1]
            .contains("--max_input_len 3221225471"));
        assert!(!max_len_plan
            .quantize_commands[1]
            .contains("--max_input_len -"));

        // 2. Unknown gpu_profile = "mystery_gpu" & Apple Silicon / CPU hardware -> safe fallback
        let apple_hw = HardwareInfo {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            cpu_cores: 14,
            system_ram_gb: 64.0,
            is_apple_silicon: true,
            has_nvidia_rtx: false,
            has_amd_rocm: false,
            gpus: vec![GpuDeviceInfo {
                vendor: "apple".to_string(),
                name: "Apple M3 Max".to_string(),
                vram_gb: 64.0,
                compute_capability: None,
                driver_or_cuda: None,
            }],
            detected_python_envs: vec![],
            available_train_backends: vec!["mlx".to_string()],
            available_serve_engines: vec!["mlx".to_string()],
            recommended_train_backend: "mlx".to_string(),
            recommended_serve_engine: "mlx".to_string(),
        };
        let cpu_hw = HardwareInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_cores: 8,
            system_ram_gb: 32.0,
            is_apple_silicon: false,
            has_nvidia_rtx: false,
            has_amd_rocm: false,
            gpus: vec![],
            detected_python_envs: vec![],
            available_train_backends: vec![],
            available_serve_engines: vec!["llamacpp".to_string()],
            recommended_train_backend: "cpu".to_string(),
            recommended_serve_engine: "llamacpp".to_string(),
        };

        for (profile, target_hw) in [
            ("mystery_gpu", &apple_hw),
            ("apple_silicon", &apple_hw),
            ("mystery_gpu", &cpu_hw),
            ("cpu", &cpu_hw),
        ] {
            let plan = build_tensorrt_plan(&base_cfg(profile), target_hw);
            assert_eq!(plan.engine, "tensorrt_llm");
            assert!(plan.target_hardware.contains("RTX 4090"));
            assert!(plan.target_hardware.contains("sm_89"));
            assert!(plan.target_hardware.contains("24 GB VRAM"));
            assert!(!plan.notes_en.is_empty());
            assert!(!plan.notes_th.is_empty());
        }

        // Non-finite GPU VRAM and malformed compute capability fall back cleanly
        for bad_vram in [f64::NAN, f64::INFINITY, 0.0, -16.0] {
            let weird_nv_hw = mock_hw(Some(GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "Unknown NVIDIA\nCard".to_string(),
                vram_gb: bad_vram,
                compute_capability: Some("not.valid".to_string()),
                driver_or_cuda: None,
            }));
            let plan = build_tensorrt_plan(&base_cfg("mystery_gpu"), &weird_nv_hw);
            assert!(plan.target_hardware.contains("24 GB VRAM"));
            assert!(!plan.target_hardware.contains("inf"));
            assert!(!plan.target_hardware.contains("NaN"));
            assert!(!plan.config_files[BUILD_SERVE_SCRIPT].contains("\nCard"));
            assert!(!plan.config_files[EXTRA_OPTIONS_FILE].contains("\nCard"));
            assert!(!plan.config_files[DOCKER_COMPOSE_FILE].contains("\nCard"));
        }

        // 3. Injection payloads in model_path / adapter_path: $(), backticks, quotes, newlines
        let mut inj_cfg = base_cfg("rtx_4090_24g");
        inj_cfg.model_path = "/models/$(rm -rf /)`id`\"'\\\nmalicious_model_cmd".to_string();
        inj_cfg.enable_lora = true;
        inj_cfg.adapter_path = Some("/adapters/$(whoami)`uname`\"'\\\nmalicious_lora_cmd".to_string());
        inj_cfg.served_model_name = "srv\nevil_header".to_string();
        inj_cfg.host = "127.0.0.1\nevil_host".to_string();

        let inj_plan = build_tensorrt_plan(&inj_cfg, &hw);

        // Single-line CLI commands must never contain raw newlines or CRs
        for cmd in [
            inj_plan.quantize_commands[0].as_str(),
            inj_plan.quantize_commands[1].as_str(),
            inj_plan.serve_command.as_str(),
            inj_plan.docker_command.as_deref().unwrap(),
        ] {
            assert!(!cmd.contains('\n'), "raw newline leaked into command: {cmd}");
            assert!(!cmd.contains('\r'), "raw CR leaked into command: {cmd}");
        }
        assert_eq!(inj_plan.openai_endpoint, "http://127.0.0.1:8000/v1");

        // Bash script safely ANSI-C quotes multiline payloads and sanitizes header comments
        let inj_script = &inj_plan.config_files[BUILD_SERVE_SCRIPT];
        assert!(inj_script.contains(
            "DEFAULT_MODEL_DIR=$'/models/$(rm -rf /)`id`\"\\'\\\\\\nmalicious_model_cmd'"
        ));
        assert!(inj_script.contains(
            "DEFAULT_LORA_DIR=$'/adapters/$(whoami)`uname`\"\\'\\\\\\nmalicious_lora_cmd'"
        ));
        assert!(!inj_script.lines().any(|l| {
            let t = l.trim_start();
            t.starts_with("malicious_model_cmd")
                || t.starts_with("malicious_lora_cmd")
                || t.starts_with("evil_header")
                || t.starts_with("evil_host")
        }));

        // Extra LLM API options YAML escapes quotes, backslashes, and newlines
        let inj_yaml = &inj_plan.config_files[EXTRA_OPTIONS_FILE];
        assert!(inj_yaml.contains(
            "- \"/adapters/$(whoami)`uname`\\\"'\\\\\\nmalicious_lora_cmd\""
        ));
        assert!(!inj_yaml
            .lines()
            .any(|l| l.trim_start().starts_with("malicious_lora_cmd")));

        // Docker Compose YAML escapes $, quotes, backslashes, and newlines
        let inj_compose = &inj_plan.config_files[DOCKER_COMPOSE_FILE];
        assert!(inj_compose.contains(
            "MODEL_DIR: \"/models/$$(rm -rf /)`id`\\\"'\\\\\\nmalicious_model_cmd\""
        ));
        assert!(inj_compose.contains(
            "- \"/adapters/$$(whoami)`uname`\\\"'\\\\\\nmalicious_lora_cmd:/workspace/lora_adapter:ro\""
        ));
        assert!(!inj_compose.lines().any(|l| {
            let t = l.trim_start();
            t.starts_with("malicious_model_cmd") || t.starts_with("malicious_lora_cmd")
        }));

        // Single-line injection payloads (no newline) stay safely single-quoted in bash
        let mut single_line_cfg = base_cfg("rtx_4090_24g");
        single_line_cfg.model_path = "/models/$(touch /tmp/pwn)`id`\"'x".to_string();
        single_line_cfg.enable_lora = true;
        single_line_cfg.adapter_path = Some("/adapters/$(id)`pwd`\"'y".to_string());
        let sl_plan = build_tensorrt_plan(&single_line_cfg, &hw);
        assert!(sl_plan.config_files[BUILD_SERVE_SCRIPT]
            .contains("DEFAULT_MODEL_DIR='/models/$(touch /tmp/pwn)`id`\"'\\''x'"));
        assert!(sl_plan.config_files[BUILD_SERVE_SCRIPT]
            .contains("DEFAULT_LORA_DIR='/adapters/$(id)`pwd`\"'\\''y'"));
        assert!(sl_plan.config_files[DOCKER_COMPOSE_FILE]
            .contains("MODEL_DIR: \"/models/$$(touch /tmp/pwn)`id`\\\"'x\""));
        assert!(sl_plan.config_files[EXTRA_OPTIONS_FILE]
            .contains("- \"/adapters/$(id)`pwd`\\\"'y\""));
    }
}
