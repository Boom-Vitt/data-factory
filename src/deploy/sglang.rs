use crate::hardware::estimate_model_vram_gb;
use crate::types::{DeployArtifactPlan, DeployConfig, DeployEngine, GpuDeviceInfo, HardwareInfo};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Target GPU architecture family relevant to SGLang kernel & quantization selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuArch {
    Blackwell,
    Hopper,
    Ada,
    Ampere,
    TuringOrOlder,
    AmdRocm,
    AppleSilicon,
    CpuOnly,
}

impl GpuArch {
    fn supports_fp8(self) -> bool {
        matches!(self, Self::Ada | Self::Hopper | Self::Blackwell)
    }

    /// FlashInfer is used on Ada Lovelace, Hopper, and Blackwell (`sm_89+`).
    /// Ampere (`sm_80`/`sm_86`, e.g. RTX 30xx/A100) and AMD ROCm use `triton`
    /// to avoid FlashInfer JIT/build failures on older CUDA and ROCm stacks.
    fn supports_flashinfer(self) -> bool {
        matches!(self, Self::Ada | Self::Hopper | Self::Blackwell)
    }

    fn is_nvidia(self) -> bool {
        matches!(
            self,
            Self::Blackwell | Self::Hopper | Self::Ada | Self::Ampere | Self::TuringOrOlder
        )
    }

    fn is_rocm(self) -> bool {
        matches!(self, Self::AmdRocm)
    }
}

#[derive(Debug, Clone)]
struct ResolvedTarget {
    label: String,
    arch: GpuArch,
    vram_per_gpu_gb: f64,
    detected_gpu_count: u32,
}

/// Build a production SGLang deployment and serving plan with RadixAttention,
/// hardware-aware quantization (FP8 on Ada/Hopper/Blackwell, AWQ on Ampere,
/// full precision on small models with ample VRAM), LoRA adapter flags,
/// tool-call parser inference, Docker command, and ready-to-run config files.
pub fn build_sglang_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let model_path = clean_or_default(&cfg.model_path, "Qwen/Qwen2.5-7B-Instruct");
    let host = clean_or_default(&cfg.host, "127.0.0.1");
    let port = if cfg.port == 0 { 30000 } else { cfg.port };
    let served_name = clean_or_default(&cfg.served_model_name, &derive_served_name(&model_path));
    let tp = cfg.tensor_parallel.max(1);
    let context_length = if cfg.max_model_len == 0 {
        8192
    } else {
        cfg.max_model_len
    };
    let mem_fraction = normalize_mem_fraction(cfg.gpu_memory_utilization);

    let target = resolve_target_hardware(&cfg.gpu_profile, hw, tp);
    let total_vram_gb = target.vram_per_gpu_gb * (tp as f64);

    let effective_quant = select_quantization(&cfg.quantization, &model_path, target.arch, total_vram_gb);
    let use_fp8_kv_cache = target.arch.supports_fp8() && effective_quant != "none";
    let attention_backend = if target.arch.supports_flashinfer() {
        "flashinfer"
    } else {
        "triton"
    };
    let chunked_prefill_size = select_chunked_prefill_size(target.vram_per_gpu_gb);

    let vram_quant_key = if effective_quant == "none" {
        "fp16"
    } else {
        effective_quant.as_str()
    };
    let estimated_vram_gb = estimate_model_vram_gb(&model_path, vram_quant_key);

    let lora_entry = resolve_lora_entry(cfg.enable_lora, cfg.adapter_path.as_deref(), &served_name);
    let tool_parser = if cfg.enable_tool_calling {
        Some(infer_tool_call_parser(&model_path, &served_name))
    } else {
        None
    };
    let reasoning_parser = infer_reasoning_parser(&model_path, &served_name);

    let raw_launch_args = build_launch_args(
        &model_path,
        &host,
        port,
        &served_name,
        tp,
        context_length,
        chunked_prefill_size,
        mem_fraction,
        cfg.enable_prefix_caching,
        &effective_quant,
        use_fp8_kv_cache,
        attention_backend,
        lora_entry.as_ref().map(|(name, path)| (name.as_str(), path.as_str())),
        tool_parser,
        reasoning_parser,
    );
    let launch_args: Vec<String> = raw_launch_args.iter().map(|a| shell_arg(a)).collect();
    let serve_command = format!("python3 -m sglang.launch_server {}", launch_args.join(" "));

    let raw_docker_launch_args = build_launch_args(
        &model_path,
        "0.0.0.0",
        port,
        &served_name,
        tp,
        context_length,
        chunked_prefill_size,
        mem_fraction,
        cfg.enable_prefix_caching,
        &effective_quant,
        use_fp8_kv_cache,
        attention_backend,
        lora_entry
            .as_ref()
            .map(|(name, _)| (name.as_str(), "/adapters/active")),
        tool_parser,
        reasoning_parser,
    );
    let docker_launch_args: Vec<String> = raw_docker_launch_args
        .iter()
        .map(|a| shell_arg(a))
        .collect();
    let docker_command = Some(build_docker_command(
        &target,
        port,
        lora_entry.as_ref().map(|(_, path)| path.as_str()),
        &docker_launch_args,
    ));

    let quantize_commands = build_quantize_commands(&model_path, &effective_quant);

    let endpoint_host = if host == "0.0.0.0" { "127.0.0.1" } else { &host };
    let openai_endpoint = format!("http://{endpoint_host}:{port}/v1");

    let mut config_files = BTreeMap::new();
    config_files.insert(
        "serve_sglang.sh".to_string(),
        render_serve_script(
            &target,
            estimated_vram_gb,
            &effective_quant,
            use_fp8_kv_cache,
            attention_backend,
            chunked_prefill_size,
            cfg.enable_prefix_caching,
            &openai_endpoint,
            &launch_args,
        ),
    );
    config_files.insert(
        "docker-compose.sglang.yml".to_string(),
        render_docker_compose(
            &target,
            port,
            lora_entry.as_ref().map(|(_, path)| path.as_str()),
            &raw_docker_launch_args,
        ),
    );

    let (notes_en, notes_th) = build_bilingual_notes(
        &target,
        tp,
        total_vram_gb,
        estimated_vram_gb,
        mem_fraction,
        &effective_quant,
        use_fp8_kv_cache,
        attention_backend,
        chunked_prefill_size,
        cfg.enable_prefix_caching,
        lora_entry.as_ref(),
        tool_parser,
        reasoning_parser,
    );

    let quant_badge = match effective_quant.as_str() {
        "none" => "BF16/FP16",
        "fp8" => "FP8",
        "awq" => "AWQ-INT4",
        other => other,
    };

    DeployArtifactPlan {
        engine: DeployEngine::Sglang.as_str().to_string(),
        title: format!("SGLang RadixAttention · {served_name} ({quant_badge})"),
        target_hardware: format_target_hardware(&target, tp),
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

fn clean_or_default(val: &str, fallback: &str) -> String {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn normalize_mem_fraction(raw: f64) -> f64 {
    if !raw.is_finite() || raw <= 0.0 {
        0.88
    } else {
        (raw.clamp(0.50, 0.95) * 100.0).round() / 100.0
    }
}

fn derive_served_name(model_path: &str) -> String {
    let base = model_path
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("panyaforge-model");
    let sanitized = sanitize_identifier(base);
    if sanitized.is_empty() {
        "panyaforge-model".to_string()
    } else {
        sanitized
    }
}

fn sanitize_identifier(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if ch == '.' || ch == ' ' || ch == '/' {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

fn resolve_lora_entry(
    enable_lora: bool,
    adapter_path: Option<&str>,
    served_name: &str,
) -> Option<(String, String)> {
    if !enable_lora {
        return None;
    }
    let path = adapter_path?.trim();
    if path.is_empty() {
        return None;
    }
    let name_candidate = path
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .map(sanitize_identifier)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| sanitize_identifier(served_name));
    let adapter_name = if name_candidate.is_empty() {
        "lora-adapter".to_string()
    } else {
        name_candidate
    };
    Some((adapter_name, path.to_string()))
}

/// Auto-detect reasoning models (`deepseek-r1`, `r1-distill`, `qwq`) and return
/// the matching SGLang `--reasoning-parser` flag value (`deepseek-r1`).
pub fn infer_reasoning_parser(model_path: &str, served_name: &str) -> Option<&'static str> {
    let combined = format!("{model_path} {served_name}").to_ascii_lowercase();
    if combined.contains("deepseek-r1")
        || combined.contains("deepseek_r1")
        || combined.contains("r1-distill")
        || combined.contains("r1_distill")
        || combined.contains("qwq")
    {
        Some("deepseek-r1")
    } else {
        None
    }
}

/// Tune `--chunked-prefill-size` to per-GPU VRAM:
/// `2048` on <=12 GB (RTX 3060 / 4070), `4096` on 24–32 GB (RTX 3090 / 4090 / 5090),
/// and `8192` on 48 GB+ (L40S / H100 / B200).
fn select_chunked_prefill_size(vram_per_gpu_gb: f64) -> u32 {
    if vram_per_gpu_gb <= 12.0 {
        2048
    } else if vram_per_gpu_gb >= 48.0 {
        8192
    } else {
        4096
    }
}

/// Infer the SGLang `--tool-call-parser` flag (`qwen25`, `llama3`, or `mistral`)
/// from the model repository ID or served name.
pub fn infer_tool_call_parser(model_path: &str, served_name: &str) -> &'static str {
    let combined = format!("{model_path} {served_name}").to_ascii_lowercase();
    if combined.contains("qwen") || combined.contains("qwq") {
        "qwen25"
    } else if combined.contains("mistral")
        || combined.contains("mixtral")
        || combined.contains("ministral")
        || combined.contains("pixtral")
        || combined.contains("devstral")
    {
        "mistral"
    } else if combined.contains("llama") || combined.contains("typhoon") {
        "llama3"
    } else {
        "qwen25"
    }
}

fn resolve_target_hardware(profile: &str, hw: &HardwareInfo, tp: u32) -> ResolvedTarget {
    let key = profile.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "rtx_5090_32g" | "rtx5090" | "5090" => ResolvedTarget {
            label: "NVIDIA GeForce RTX 5090 (32 GB · Blackwell SM 12.0)".to_string(),
            arch: GpuArch::Blackwell,
            vram_per_gpu_gb: 32.0,
            detected_gpu_count: tp,
        },
        "rtx_4090_24g" | "rtx4090" | "4090" => ResolvedTarget {
            label: "NVIDIA GeForce RTX 4090 (24 GB · Ada Lovelace SM 8.9)".to_string(),
            arch: GpuArch::Ada,
            vram_per_gpu_gb: 24.0,
            detected_gpu_count: tp,
        },
        "rtx_4070_12g" | "rtx4070" | "4070" => ResolvedTarget {
            label: "NVIDIA GeForce RTX 4070 (12 GB · Ada Lovelace SM 8.9)".to_string(),
            arch: GpuArch::Ada,
            vram_per_gpu_gb: 12.0,
            detected_gpu_count: tp,
        },
        "l40s_48g" | "l40s" => ResolvedTarget {
            label: "NVIDIA L40S (48 GB · Ada Lovelace SM 8.9)".to_string(),
            arch: GpuArch::Ada,
            vram_per_gpu_gb: 48.0,
            detected_gpu_count: tp,
        },
        "h100_80g" | "h100" | "h200" => ResolvedTarget {
            label: "NVIDIA H100 (80 GB · Hopper SM 9.0)".to_string(),
            arch: GpuArch::Hopper,
            vram_per_gpu_gb: 80.0,
            detected_gpu_count: tp,
        },
        "b200" | "b100" | "gb200" => ResolvedTarget {
            label: "NVIDIA Blackwell B200 (192 GB · SM 10.0)".to_string(),
            arch: GpuArch::Blackwell,
            vram_per_gpu_gb: 192.0,
            detected_gpu_count: tp,
        },
        "rtx_3090_24g" | "rtx3090" | "3090" => ResolvedTarget {
            label: "NVIDIA GeForce RTX 3090 (24 GB · Ampere SM 8.6)".to_string(),
            arch: GpuArch::Ampere,
            vram_per_gpu_gb: 24.0,
            detected_gpu_count: tp,
        },
        "rtx_3060_12g" | "rtx3060" | "3060" => ResolvedTarget {
            label: "NVIDIA GeForce RTX 3060 (12 GB · Ampere SM 8.6)".to_string(),
            arch: GpuArch::Ampere,
            vram_per_gpu_gb: 12.0,
            detected_gpu_count: tp,
        },
        "rocm" | "amd" | "amd_rocm" => {
            let amd_gpus: Vec<&GpuDeviceInfo> = hw
                .gpus
                .iter()
                .filter(|g| g.vendor.eq_ignore_ascii_case("amd"))
                .collect();
            let vram = amd_gpus
                .first()
                .map(|g| {
                    if g.vram_gb.is_finite() && g.vram_gb > 0.0 {
                        g.vram_gb
                    } else {
                        24.0
                    }
                })
                .unwrap_or(24.0);
            let name = amd_gpus
                .first()
                .map(|g| g.name.clone())
                .unwrap_or_else(|| "AMD ROCm GPU".to_string());
            ResolvedTarget {
                label: format!("{name} ({vram:.0} GB · AMD ROCm)"),
                arch: GpuArch::AmdRocm,
                vram_per_gpu_gb: vram,
                detected_gpu_count: amd_gpus.len().max(1) as u32,
            }
        }
        "apple_silicon" | "apple" | "mlx" => ResolvedTarget {
            label: "Apple Silicon Host (Remote NVIDIA RTX / ROCm GPU Required for SGLang)"
                .to_string(),
            arch: GpuArch::AppleSilicon,
            vram_per_gpu_gb: 24.0,
            detected_gpu_count: 0,
        },
        "cpu" => ResolvedTarget {
            label: "CPU-Only Host (NVIDIA CUDA or AMD ROCm GPU Required for SGLang)".to_string(),
            arch: GpuArch::CpuOnly,
            vram_per_gpu_gb: 24.0,
            detected_gpu_count: 0,
        },
        _ => resolve_from_detected_hw(hw),
    }
}

fn resolve_from_detected_hw(hw: &HardwareInfo) -> ResolvedTarget {
    let nvidia_gpus: Vec<&GpuDeviceInfo> = hw
        .gpus
        .iter()
        .filter(|g| g.vendor.eq_ignore_ascii_case("nvidia"))
        .collect();
    if let Some(primary) = nvidia_gpus.first() {
        let arch = classify_nvidia_gpu(primary);
        let vram = if primary.vram_gb.is_finite() && primary.vram_gb > 0.0 {
            primary.vram_gb
        } else {
            24.0
        };
        let arch_label = match arch {
            GpuArch::Blackwell => "Blackwell",
            GpuArch::Hopper => "Hopper",
            GpuArch::Ada => "Ada Lovelace",
            GpuArch::Ampere => "Ampere",
            _ => "CUDA",
        };
        let cc_suffix = primary
            .compute_capability
            .as_deref()
            .map(|cc| format!(" SM {cc}"))
            .unwrap_or_default();
        return ResolvedTarget {
            label: format!("{} ({:.0} GB · {}{})", primary.name, vram, arch_label, cc_suffix),
            arch,
            vram_per_gpu_gb: vram,
            detected_gpu_count: nvidia_gpus.len() as u32,
        };
    }

    let amd_gpus: Vec<&GpuDeviceInfo> = hw
        .gpus
        .iter()
        .filter(|g| g.vendor.eq_ignore_ascii_case("amd"))
        .collect();
    if hw.has_amd_rocm || !amd_gpus.is_empty() {
        let primary = amd_gpus.first();
        let vram = primary
            .map(|g| {
                if g.vram_gb.is_finite() && g.vram_gb > 0.0 {
                    g.vram_gb
                } else {
                    24.0
                }
            })
            .unwrap_or(24.0);
        let name = primary
            .map(|g| g.name.as_str())
            .unwrap_or("AMD ROCm GPU");
        return ResolvedTarget {
            label: format!("{name} ({vram:.0} GB · AMD ROCm)"),
            arch: GpuArch::AmdRocm,
            vram_per_gpu_gb: vram,
            detected_gpu_count: amd_gpus.len().max(1) as u32,
        };
    }

    if hw.is_apple_silicon {
        return ResolvedTarget {
            label: "Apple Silicon Host (Deploy SGLang on Remote NVIDIA RTX / Hopper GPU)"
                .to_string(),
            arch: GpuArch::AppleSilicon,
            vram_per_gpu_gb: 24.0,
            detected_gpu_count: 0,
        };
    }

    if hw.has_nvidia_rtx {
        return ResolvedTarget {
            label: "NVIDIA RTX / CUDA GPU Target (24 GB default profile)".to_string(),
            arch: GpuArch::Ada,
            vram_per_gpu_gb: 24.0,
            detected_gpu_count: 1,
        };
    }

    ResolvedTarget {
        label: "CPU-Only Host (NVIDIA CUDA or AMD ROCm GPU Required for SGLang)".to_string(),
        arch: GpuArch::CpuOnly,
        vram_per_gpu_gb: 24.0,
        detected_gpu_count: 0,
    }
}

fn classify_nvidia_gpu(gpu: &GpuDeviceInfo) -> GpuArch {
    if let Some(cc) = gpu.compute_capability.as_deref() {
        if let Some((major, minor)) = parse_compute_cap(cc) {
            return match (major, minor) {
                (10..=u32::MAX, _) => GpuArch::Blackwell,
                (9, _) => GpuArch::Hopper,
                (8, 9) => GpuArch::Ada,
                (8, _) => GpuArch::Ampere,
                _ => GpuArch::TuringOrOlder,
            };
        }
    }

    let name = gpu.name.to_ascii_lowercase();
    if name.contains("5090")
        || name.contains("5080")
        || name.contains("5070")
        || name.contains("5060")
        || name.contains("b200")
        || name.contains("b100")
        || name.contains("gb200")
        || name.contains("blackwell")
    {
        GpuArch::Blackwell
    } else if name.contains("h100")
        || name.contains("h200")
        || name.contains("gh200")
        || name.contains("hopper")
    {
        GpuArch::Hopper
    } else if name.contains("4090")
        || name.contains("4080")
        || name.contains("4070")
        || name.contains("4060")
        || name.contains("l40")
        || name.contains(" l4")
        || name.ends_with("l4")
        || name.contains("ada")
    {
        GpuArch::Ada
    } else if name.contains("3090")
        || name.contains("3080")
        || name.contains("3070")
        || name.contains("3060")
        || name.contains("a100")
        || name.contains("a6000")
        || name.contains("a5000")
        || name.contains("a40")
        || name.contains("a10")
        || name.contains("ampere")
    {
        GpuArch::Ampere
    } else {
        GpuArch::TuringOrOlder
    }
}

fn parse_compute_cap(cc: &str) -> Option<(u32, u32)> {
    let trimmed = cc.trim();
    let mut parts = trimmed.split('.');
    let major = parts.next()?.trim().parse::<u32>().ok()?;
    let minor = parts
        .next()
        .and_then(|m| m.trim().parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor))
}

fn select_quantization(
    requested: &str,
    model_path: &str,
    arch: GpuArch,
    total_vram_gb: f64,
) -> String {
    let req = requested.trim().to_ascii_lowercase().replace('-', "_");
    if !req.is_empty() && req != "auto" {
        return match req.as_str() {
            "none" | "fp16" | "bf16" | "full" => "none".to_string(),
            "fp8" => "fp8".to_string(),
            "awq" | "int4_awq" | "int4" | "4bit" => "awq".to_string(),
            "awq_marlin" => "awq_marlin".to_string(),
            "gptq" => "gptq".to_string(),
            "gptq_marlin" => "gptq_marlin".to_string(),
            "smoothquant" | "w8a8_int8" | "int8" => "w8a8_int8".to_string(),
            "fp8_block" | "blockwise_fp8" => "fp8".to_string(),
            other => other.to_string(),
        };
    }

    // Respect pre-quantized HuggingFace model checkpoints first.
    let lower_model = model_path.to_ascii_lowercase();
    if lower_model.contains("awq") {
        return "awq".to_string();
    }
    if lower_model.contains("gptq") {
        return "gptq".to_string();
    }
    if lower_model.contains("fp8") {
        return "fp8".to_string();
    }

    let fp16_vram = estimate_model_vram_gb(model_path, "fp16");
    let fp8_vram = estimate_model_vram_gb(model_path, "fp8");

    // Keep small models (<= ~4B params, ~10 GB FP16) unquantized when ample VRAM
    // remains for RadixAttention KV caching (< 45% of total VRAM).
    if fp16_vram <= 10.0 && fp16_vram <= total_vram_gb * 0.45 {
        return "none".to_string();
    }

    if arch.supports_fp8() {
        if fp8_vram <= total_vram_gb * 0.92 {
            "fp8".to_string()
        } else {
            "awq".to_string()
        }
    } else if arch.is_rocm() {
        if fp16_vram <= total_vram_gb * 0.65 {
            "none".to_string()
        } else {
            "awq".to_string()
        }
    } else {
        // Ampere (RTX 3090 / 3060 / A100), Turing, or fallback remote target.
        "awq".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_launch_args(
    model_path: &str,
    host: &str,
    port: u16,
    served_name: &str,
    tp: u32,
    context_length: u32,
    chunked_prefill_size: u32,
    mem_fraction: f64,
    enable_prefix_caching: bool,
    effective_quant: &str,
    use_fp8_kv_cache: bool,
    attention_backend: &str,
    lora_entry: Option<(&str, &str)>,
    tool_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "--model-path".to_string(),
        model_path.to_string(),
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "--served-model-name".to_string(),
        served_name.to_string(),
        "--tp".to_string(),
        tp.to_string(),
        "--context-length".to_string(),
        context_length.to_string(),
        "--chunked-prefill-size".to_string(),
        chunked_prefill_size.to_string(),
        "--mem-fraction-static".to_string(),
        format!("{mem_fraction:.2}"),
        "--attention-backend".to_string(),
        attention_backend.to_string(),
    ];

    if !enable_prefix_caching {
        args.push("--disable-radix-cache".to_string());
    }

    if effective_quant != "none" {
        args.push("--quantization".to_string());
        args.push(effective_quant.to_string());
    }

    if use_fp8_kv_cache {
        args.push("--kv-cache-dtype".to_string());
        args.push("fp8_e5m2".to_string());
    }

    if let Some((adapter_name, adapter_path)) = lora_entry {
        args.push("--lora-paths".to_string());
        args.push(format!("{adapter_name}={adapter_path}"));
    }

    if let Some(parser) = tool_parser {
        args.push("--tool-call-parser".to_string());
        args.push(parser.to_string());
    }

    if let Some(parser) = reasoning_parser {
        args.push("--reasoning-parser".to_string());
        args.push(parser.to_string());
    }

    args
}

fn build_docker_command(
    target: &ResolvedTarget,
    port: u16,
    adapter_host_path: Option<&str>,
    launch_args: &[String],
) -> String {
    let mut parts = vec!["docker run --rm".to_string()];
    if target.arch.is_rocm() {
        parts.push("--device=/dev/kfd --device=/dev/dri --group-add video".to_string());
        parts.push("--shm-size 16g".to_string());
    } else {
        parts.push("--gpus all --shm-size 16g".to_string());
    }

    parts.push(format!("-p {port}:{port}"));
    parts.push("-v \"${HOME}/.cache/huggingface:/root/.cache/huggingface\"".to_string());
    parts.push("-e HF_TOKEN=\"${HF_TOKEN:-}\"".to_string());

    if let Some(host_path) = adapter_host_path {
        let mount = format!("{host_path}:/adapters/active:ro");
        parts.push(format!("-v {}", shell_arg(&mount)));
    }

    let image = if target.arch.is_rocm() {
        "lmsysorg/sglang:latest-rocm"
    } else {
        "lmsysorg/sglang:latest"
    };
    parts.push(image.to_string());
    parts.push(format!(
        "python3 -m sglang.launch_server {}",
        launch_args.join(" ")
    ));

    parts.join(" ")
}

fn build_quantize_commands(model_path: &str, effective_quant: &str) -> Vec<String> {
    let lower = model_path.to_ascii_lowercase();
    match effective_quant {
        "awq" if !lower.contains("awq") => {
            let quoted_model = shell_arg(model_path);
            vec![format!(
                "# SGLang AWQ expects a pre-quantized AWQ checkpoint (e.g. Qwen/Qwen2.5-7B-Instruct-AWQ) or quantize locally:\npython3 -c \"import sys; from awq import AutoAWQForCausalLM; from transformers import AutoTokenizer; p=sys.argv[1]; m=AutoAWQForCausalLM.from_pretrained(p); t=AutoTokenizer.from_pretrained(p); m.quantize(t, quant_config={{'zero_point': True, 'q_group_size': 128, 'w_bit': 4, 'version': 'GEMM'}}); m.save_quantized('./models/sglang-awq'); t.save_pretrained('./models/sglang-awq')\" {quoted_model}"
            )]
        }
        "gptq" if !lower.contains("gptq") => vec![format!(
            "# Use a pre-quantized GPTQ checkpoint from HuggingFace or quantize with AutoGPTQ before serving {}.",
            sanitize_comment(model_path)
        )],
        _ => Vec::new(),
    }
}

fn format_target_hardware(target: &ResolvedTarget, tp: u32) -> String {
    if tp > 1 {
        format!(
            "{} × {} (TP={} · {:.0} GB total VRAM)",
            tp,
            target.label,
            tp,
            target.vram_per_gpu_gb * (tp as f64)
        )
    } else {
        target.label.clone()
    }
}

#[allow(clippy::too_many_arguments)]
fn render_serve_script(
    target: &ResolvedTarget,
    estimated_vram_gb: f64,
    effective_quant: &str,
    use_fp8_kv_cache: bool,
    attention_backend: &str,
    chunked_prefill_size: u32,
    enable_prefix_caching: bool,
    openai_endpoint: &str,
    launch_args: &[String],
) -> String {
    let radix_status = if enable_prefix_caching {
        "enabled (default RadixAttention prefix tree)"
    } else {
        "disabled (--disable-radix-cache)"
    };
    let kv_status = if use_fp8_kv_cache {
        "fp8_e5m2 (2x KV cache capacity)"
    } else {
        "auto (FP16/BF16)"
    };

    let mut formatted_args = String::new();
    let mut i = 0;
    while i < launch_args.len() {
        let is_standalone_flag = launch_args[i] == "--disable-radix-cache";
        if !is_standalone_flag && i + 1 < launch_args.len() {
            formatted_args.push_str(&format!("  {} {} \\\n", launch_args[i], launch_args[i + 1]));
            i += 2;
        } else {
            formatted_args.push_str(&format!("  {} \\\n", launch_args[i]));
            i += 1;
        }
    }
    let formatted_args = formatted_args
        .strip_suffix(" \\\n")
        .unwrap_or(&formatted_args);

    format!(
        r#"#!/usr/bin/env bash
# PanyaForge SGLang Serving Script
# Target Hardware : {hw_label}
# Est. VRAM Usage : ~{vram:.1} GB | Quantization: {quant} | KV Cache: {kv}
# RadixAttention  : {radix} | Chunked Prefill: {chunked} tokens
# Attention Kernel: {attn} (FlashInfer on sm_89+ Ada/Hopper/Blackwell; Triton on Ampere/ROCm)
# OpenAI Endpoint : {endpoint}

set -euo pipefail

export PYTHONUNBUFFERED=1
export HF_TOKEN="${{HF_TOKEN:-}}"

exec python3 -m sglang.launch_server \
{args}
"#,
        hw_label = sanitize_comment(&target.label),
        vram = estimated_vram_gb,
        quant = sanitize_comment(effective_quant),
        kv = kv_status,
        radix = radix_status,
        chunked = chunked_prefill_size,
        attn = attention_backend,
        endpoint = sanitize_comment(openai_endpoint),
        args = formatted_args,
    )
}

fn render_docker_compose(
    target: &ResolvedTarget,
    port: u16,
    adapter_host_path: Option<&str>,
    raw_launch_args: &[String],
) -> String {
    let image = if target.arch.is_rocm() {
        "lmsysorg/sglang:latest-rocm"
    } else {
        "lmsysorg/sglang:latest"
    };

    let mut volumes =
        String::from("      - \"${HOME}/.cache/huggingface:/root/.cache/huggingface\"\n");
    if let Some(host_path) = adapter_host_path {
        let mount = format!("{host_path}:/adapters/active:ro");
        volumes.push_str(&format!("      - {}\n", yaml_quote(&mount)));
    }

    let gpu_block = if target.arch.is_rocm() {
        r#"    devices:
      - /dev/kfd:/dev/kfd
      - /dev/dri:/dev/dri
    group_add:
      - video"#
            .to_string()
    } else {
        r#"    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]"#
            .to_string()
    };

    let mut cmd_lines = String::new();
    cmd_lines.push_str("      - \"python3\"\n      - \"-m\"\n      - \"sglang.launch_server\"\n");
    for arg in raw_launch_args {
        cmd_lines.push_str(&format!("      - {}\n", yaml_quote(arg)));
    }

    format!(
        r#"services:
  sglang:
    image: {image}
    container_name: panyaforge-sglang
    restart: unless-stopped
    ipc: host
    shm_size: "16g"
    ports:
      - "{port}:{port}"
    environment:
      - HF_TOKEN=${{HF_TOKEN:-}}
      - HUGGING_FACE_HUB_TOKEN=${{HF_TOKEN:-}}
    volumes:
{volumes}{gpu_block}
    command:
{cmd_lines}    healthcheck:
      test: ["CMD", "curl", "-fsS", "http://localhost:{port}/health"]
      interval: 30s
      timeout: 10s
      retries: 10
      start_period: 60s
"#,
        image = image,
        port = port,
        volumes = volumes,
        gpu_block = gpu_block,
        cmd_lines = cmd_lines,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_bilingual_notes(
    target: &ResolvedTarget,
    tp: u32,
    total_vram_gb: f64,
    estimated_vram_gb: f64,
    mem_fraction: f64,
    effective_quant: &str,
    use_fp8_kv_cache: bool,
    attention_backend: &str,
    chunked_prefill_size: u32,
    enable_prefix_caching: bool,
    lora_entry: Option<&(String, String)>,
    tool_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> (Vec<String>, Vec<String>) {
    let mut en = Vec::new();
    let mut th = Vec::new();

    if enable_prefix_caching {
        en.push(
            "RadixAttention is enabled by default: SGLang caches shared system prompts, chat history trees, and agentic tool prefixes in a GPU radix tree, delivering 2x–5x faster TTFT and higher throughput for multi-turn Thai/EN chat and coding agents on RTX GPUs.".to_string(),
        );
        th.push(
            "เปิดใช้งาน RadixAttention เป็นค่าเริ่มต้น: SGLang จะเก็บ KV Cache ของส่วนต้นพรอมป์ (Prefix) ที่ใช้ซ้ำ เช่น System Prompt, ประวัติการสนทนาหลายรอบ และคำสั่ง Tool ของ Agent ไว้ในโครงสร้าง Radix Tree บน GPU เพื่อนำกลับมาใช้ซ้ำข้ามคำขอได้ทันทีโดยไม่ต้องคำนวณ Prefill ใหม่ ช่วยลดเวลาเริ่มตอบ (TTFT) และเพิ่มความเร็วรองรับคำขอ (Throughput) ได้ถึง 2–5 เท่าสำหรับแชทไทย/อังกฤษและงาน Agent".to_string(),
        );
    } else {
        en.push(
            "RadixAttention prefix caching is disabled (--disable-radix-cache). Re-enable it for multi-turn chat or agent workloads to reuse shared KV cache prefixes.".to_string(),
        );
        th.push(
            "ปิด RadixAttention Prefix Cache ไว้ชั่วคราว (--disable-radix-cache) แนะนำให้เปิดใช้งานสำหรับแชทหลายรอบหรือระบบ Agent เพื่อให้ SGLang นำ KV Cache ของ Prefix ที่ซ้ำกันกลับมาใช้ใหม่ได้ทันที ช่วยประหยัดเวลา Prefill และลดความหน่วง".to_string(),
        );
    }

    match effective_quant {
        "fp8" => {
            let kv_note_en = if use_fp8_kv_cache {
                " with `--kv-cache-dtype fp8_e5m2` to nearly double RadixAttention KV cache capacity"
            } else {
                ""
            };
            let kv_note_th = if use_fp8_kv_cache {
                " คู่กับ `--kv-cache-dtype fp8_e5m2` เพื่อขยายพื้นที่เก็บ KV Cache ของ RadixAttention ได้เกือบ 2 เท่า"
            } else {
                ""
            };
            en.push(format!(
                "Selected native FP8 quantization for Ada/Hopper/Blackwell Tensor Cores{kv_note_en}; SGLang quantizes BF16/FP16 checkpoints on the fly with near-lossless Thai/EN quality."
            ));
            th.push(format!(
                "เลือกใช้ FP8 Quantization แบบเนทีฟสำหรับ Tensor Core รุ่น Ada/Hopper/Blackwell{kv_note_th} โดย SGLang แปลงน้ำหนักโมเดล BF16/FP16 ได้ทันทีขณะโหลด พร้อมคงคุณภาพภาษาไทย/อังกฤษใกล้เคียงต้นฉบับ"
            ));
        }
        "awq" => {
            en.push(
                "Selected AWQ INT4 quantization for Ampere/constrained-VRAM GPUs (e.g. RTX 3090 / RTX 3060) to fit weights with generous RadixAttention KV cache headroom.".to_string(),
            );
            th.push(
                "เลือกใช้ AWQ INT4 สำหรับการ์ดจอ Ampere หรือเครื่องที่ VRAM จำกัด (เช่น RTX 3090 / RTX 3060) เพื่อลดขนาดน้ำหนักโมเดลและเหลือพื้นที่ VRAM ไว้เก็บ Prefix KV Cache ของ RadixAttention ให้มากที่สุด".to_string(),
            );
        }
        "none" => {
            en.push(
                "Running unquantized BF16/FP16 because this compact model leaves ample VRAM headroom for RadixAttention KV caching.".to_string(),
            );
            th.push(
                "รันแบบเต็มความแม่นยำ (BF16/FP16) เพราะโมเดลมีขนาดกะทัดรัดและยังมี VRAM เหลือเฟือสำหรับเก็บ Prefix KV Cache ของ RadixAttention".to_string(),
            );
        }
        other => {
            en.push(format!("Using explicit `{other}` quantization requested in deployment config."));
            th.push(format!("ใช้การบีบอัด `{other}` ตามที่ระบุไว้ในการตั้งค่า"));
        }
    }

    if attention_backend == "flashinfer" {
        en.push(
            "Attention backend is set to `--attention-backend flashinfer` for peak Ada/Hopper/Blackwell (sm_89+) speed. Switch to `--attention-backend triton` if you hit FlashInfer JIT compilation issues or combine certain LoRA/FP8 configs.".to_string(),
        );
        th.push(
            "เลือกใช้ Attention Kernel แบบ `--attention-backend flashinfer` เพราะการ์ดจอ Ada/Hopper/Blackwell (sm_89+) รองรับเคอร์เนลเฉพาะทางของ FlashInfer ที่รีดความเร็ว Prefill/Decode และ FP8 KV Cache ได้สูงกว่า Triton ทั้งนี้หากเจอปัญหาคอมไพล์ FlashInfer JIT หรือใช้ร่วมกับ LoRA/FP8 บางรูปแบบ สามารถสลับไปใช้ `--attention-backend triton` ที่เสถียรและรองรับกว้างกว่าได้ทันที".to_string(),
        );
    } else {
        en.push(
            "Attention backend is set to `--attention-backend triton` for Ampere (sm_80/sm_86, e.g. RTX 30xx), older CUDA GPUs, and AMD ROCm to avoid FlashInfer JIT/build failures.".to_string(),
        );
        th.push(
            "เลือกใช้ Attention Kernel แบบ `--attention-backend triton` แทน FlashInfer สำหรับการ์ดจอ Ampere (sm_80/sm_86 เช่น RTX 30xx / A100), CUDA รุ่นเก่า และ AMD ROCm เพราะ Triton รันได้เสถียรและไม่ต้องพึ่งการคอมไพล์ FlashInfer JIT ที่มักติดปัญหาบนสถาปัตยกรรมรุ่นเก่าหรือ ROCm (ส่วน FlashInfer จะใช้บน Ada/Hopper/Blackwell sm_89+ เพื่อรีดความเร็วสูงสุด)".to_string(),
        );
    }

    en.push(format!(
        "Chunked prefill is tuned to `--chunked-prefill-size {chunked_prefill_size}` for {:.0} GB per-GPU VRAM to balance long-prompt prefill throughput and low inter-token latency.",
        target.vram_per_gpu_gb
    ));
    th.push(format!(
        "ปรับ `--chunked-prefill-size {chunked_prefill_size}` ให้เหมาะกับ VRAM {:.0} GB ต่อการ์ดจอ เพื่อรักษาสมดุลระหว่างความเร็ว Prefill ของพรอมป์ยาวและความลื่นไหลในการสร้างโทเค็น",
        target.vram_per_gpu_gb
    ));

    if let Some((adapter_name, adapter_path)) = lora_entry {
        en.push(format!(
            "Dynamic LoRA serving enabled via `--lora-paths {adapter_name}={adapter_path}` (call the OpenAI API with `model: \"{adapter_name}\"` to route requests to the fine-tuned adapter)."
        ));
        th.push(format!(
            "เปิดใช้งาน LoRA แบบไดนามิกผ่าน `--lora-paths {adapter_name}={adapter_path}` (ระบุ `model: \"{adapter_name}\"` ตอนเรียก OpenAI API เพื่อส่งคำขอไปยัง Adapter ที่ Fine-tune ไว้)"
        ));
    }

    if let Some(parser) = tool_parser {
        en.push(format!(
            "Tool-calling parser auto-selected as `--tool-call-parser {parser}` based on model family for OpenAI-compatible function/tool calling."
        ));
        th.push(format!(
            "เลือก `--tool-call-parser {parser}` อัตโนมัติตามตระกูลโมเดลเพื่อรองรับการเรียกใช้ฟังก์ชัน (Function / Tool Calling) ผ่าน OpenAI API"
        ));
    }

    if let Some(parser) = reasoning_parser {
        en.push(format!(
            "Reasoning model detected: auto-enabled `--reasoning-parser {parser}` to separate `<think>` chain-of-thought tokens into `reasoning_content` in OpenAI-compatible responses."
        ));
        th.push(format!(
            "ตรวจพบโมเดลสาย Reasoning: เปิดใช้ `--reasoning-parser {parser}` อัตโนมัติเพื่อแยกส่วนคิด `<think>` ออกเป็นฟิลด์ `reasoning_content` ในคำตอบ OpenAI API"
        ));
    }

    let usable_vram_gb = total_vram_gb * mem_fraction;
    if target.arch.is_nvidia() || target.arch.is_rocm() {
        if estimated_vram_gb > usable_vram_gb {
            en.push(format!(
                "VRAM warning: estimated ~{estimated_vram_gb:.1} GB exceeds static budget (~{usable_vram_gb:.1} GB on {total_vram_gb:.0} GB). Use AWQ quantization, reduce `--context-length`, or increase `--tp`."
            ));
            th.push(format!(
                "คำเตือน VRAM: โมเดลต้องใช้ประมาณ {estimated_vram_gb:.1} GB ซึ่งเกินงบที่ตั้งไว้ (~{usable_vram_gb:.1} GB จาก {total_vram_gb:.0} GB) แนะนำให้ใช้ AWQ ลด `--context-length` หรือเพิ่ม `--tp`"
            ));
        }
        if tp > target.detected_gpu_count && target.detected_gpu_count > 0 {
            en.push(format!(
                "Tensor parallel `--tp {tp}` exceeds locally detected GPU count ({}); verify target host has {tp} GPUs before launching.",
                target.detected_gpu_count
            ));
            th.push(format!(
                "ตั้งค่า `--tp {tp}` มากกว่าจำนวนการ์ดจอที่ตรวจพบบนเครื่องนี้ ({}) กรุณาตรวจสอบว่าเครื่องปลายทางมีการ์ดจอครบ {tp} ใบ",
                target.detected_gpu_count
            ));
        }
    } else if target.arch == GpuArch::AppleSilicon {
        en.push(
            "SGLang requires an NVIDIA CUDA (RTX/Hopper/Blackwell) or AMD ROCm GPU. Use MLX or llama.cpp locally on Apple Silicon, or copy the generated Docker command to your Linux RTX/ROCm server.".to_string(),
        );
        th.push(
            "SGLang ต้องใช้การ์ดจอ NVIDIA CUDA (RTX/Hopper/Blackwell) หรือ AMD ROCm สำหรับเครื่อง Apple Silicon แนะนำให้รัน MLX หรือ llama.cpp ในเครื่อง แล้วนำคำสั่ง Docker นี้ไปใช้งานบนเซิร์ฟเวอร์ Linux ที่มี RTX/ROCm แทน".to_string(),
        );
    } else {
        en.push(
            "SGLang requires an NVIDIA CUDA (RTX/Hopper/Blackwell) or AMD ROCm GPU and cannot run on CPU-only hosts. Use llama.cpp, Ollama, or OpenVINO locally, or copy the generated Docker command to a Linux CUDA/ROCm GPU server.".to_string(),
        );
        th.push(
            "SGLang ต้องใช้การ์ดจอ NVIDIA CUDA (RTX/Hopper/Blackwell) หรือ AMD ROCm ไม่สามารถรันบนเครื่องที่มีเฉพาะ CPU ได้ แนะนำให้ใช้ llama.cpp, Ollama หรือ OpenVINO ในเครื่อง หรือคัดลอกคำสั่ง Docker นี้ไปรันบนเซิร์ฟเวอร์ Linux ที่มีการ์ดจอ CUDA/ROCm".to_string(),
        );
    }

    (en, th)
}

fn sanitize_comment(val: &str) -> String {
    val.replace(['\r', '\n'], " ")
}

fn shell_arg(val: &str) -> String {
    if !val.is_empty()
        && !val.starts_with('~')
        && val.chars().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(c, '/' | '.' | '_' | '-' | ':' | '=' | '@' | '~')
        })
    {
        val.to_string()
    } else if val.chars().any(char::is_control) {
        let mut out = String::with_capacity(val.len() + 3);
        out.push_str("$'");
        for ch in val.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '\'' => out.push_str("\\'"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c.is_ascii_control() => {
                    let _ = write!(out, "\\x{:02x}", c as u32);
                }
                c if c.is_control() => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('\'');
        out
    } else {
        format!("'{}'", val.replace('\'', "'\\''"))
    }
}

fn yaml_quote(val: &str) -> String {
    let mut escaped = String::with_capacity(val.len());
    for ch in val.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            '$' => escaped.push_str("$$"),
            c if c.is_control() => {
                let _ = write!(escaped, "\\u{:04x}", c as u32);
            }
            c => escaped.push(c),
        }
    }
    format!("\"{escaped}\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_hw_nvidia(name: &str, vram_gb: f64, cc: &str, count: usize) -> HardwareInfo {
        let gpus = (0..count)
            .map(|_| GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: name.to_string(),
                vram_gb,
                compute_capability: Some(cc.to_string()),
                driver_or_cuda: Some("560.35".to_string()),
            })
            .collect();
        HardwareInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_cores: 16,
            system_ram_gb: 64.0,
            is_apple_silicon: false,
            has_nvidia_rtx: true,
            has_amd_rocm: false,
            gpus,
            detected_python_envs: Vec::new(),
            available_train_backends: vec!["unsloth".to_string()],
            available_serve_engines: vec!["sglang".to_string(), "vllm".to_string()],
            recommended_train_backend: "unsloth".to_string(),
            recommended_serve_engine: "sglang".to_string(),
        }
    }

    fn mock_hw_apple() -> HardwareInfo {
        HardwareInfo {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            cpu_cores: 12,
            system_ram_gb: 32.0,
            is_apple_silicon: true,
            has_nvidia_rtx: false,
            has_amd_rocm: false,
            gpus: vec![GpuDeviceInfo {
                vendor: "apple".to_string(),
                name: "Apple M3 Max Unified GPU".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("metal".to_string()),
                driver_or_cuda: Some("Apple Metal".to_string()),
            }],
            detected_python_envs: Vec::new(),
            available_train_backends: vec!["mlx".to_string()],
            available_serve_engines: vec!["mlx".to_string()],
            recommended_train_backend: "mlx".to_string(),
            recommended_serve_engine: "mlx".to_string(),
        }
    }

    #[test]
    fn rtx_4090_auto_selects_fp8_and_fp8_kv_cache() {
        let hw = mock_hw_nvidia("NVIDIA GeForce RTX 4090", 24.0, "8.9", 1);
        let cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            served_model_name: "panya-qwen7b".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "auto".to_string(),
            ..DeployConfig::default()
        };

        let plan = build_sglang_plan(&cfg, &hw);
        assert_eq!(plan.engine, "sglang");
        assert!(plan.serve_command.starts_with("python3 -m sglang.launch_server "));
        assert!(plan.serve_command.contains("--quantization fp8"));
        assert!(plan.serve_command.contains("--kv-cache-dtype fp8_e5m2"));
        assert!(plan.serve_command.contains("--attention-backend flashinfer"));
        assert!(plan.serve_command.contains("--tool-call-parser qwen25"));
        assert!(!plan.serve_command.contains("--disable-radix-cache"));
        assert_eq!(plan.openai_endpoint, "http://127.0.0.1:8000/v1");
        assert!(plan.config_files.contains_key("serve_sglang.sh"));
        assert!(plan.config_files.contains_key("docker-compose.sglang.yml"));
        assert!(!plan.notes_en.is_empty());
        assert!(!plan.notes_th.is_empty());
        assert!(plan.notes_en.iter().any(|n| n.contains("RadixAttention")));
        assert!(plan.notes_th.iter().any(|n| n.contains("RadixAttention")));
    }

    #[test]
    fn rtx_5090_profile_selects_fp8_for_14b_and_docker_command() {
        let hw = mock_hw_apple();
        let cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "Qwen/Qwen2.5-14B-Instruct".to_string(),
            served_model_name: "qwen14b-5090".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "rtx_5090_32g".to_string(),
            port: 30000,
            ..DeployConfig::default()
        };

        let plan = build_sglang_plan(&cfg, &hw);
        assert!(plan.target_hardware.contains("RTX 5090"));
        assert!(plan.serve_command.contains("--quantization fp8"));
        assert!(plan.serve_command.contains("--kv-cache-dtype fp8_e5m2"));
        assert!(plan.serve_command.contains("--port 30000"));

        let docker = plan.docker_command.expect("docker command should be present");
        assert!(docker.contains("lmsysorg/sglang:latest"));
        assert!(docker.contains("--gpus all"));
        assert!(docker.contains("--shm-size 16g"));
        assert!(docker.contains("-p 30000:30000"));
        assert!(docker.contains("--host 0.0.0.0"));
    }

    #[test]
    fn ampere_rtx_3090_selects_awq_without_fp8_kv_cache() {
        let hw = mock_hw_nvidia("NVIDIA GeForce RTX 3090", 24.0, "8.6", 1);
        let cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
            served_model_name: "llama8b".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "auto".to_string(),
            ..DeployConfig::default()
        };

        let plan = build_sglang_plan(&cfg, &hw);
        assert!(plan.serve_command.contains("--quantization awq"));
        assert!(!plan.serve_command.contains("--kv-cache-dtype fp8_e5m2"));
        assert!(plan.serve_command.contains("--tool-call-parser llama3"));
        assert!(!plan.quantize_commands.is_empty());
    }

    #[test]
    fn small_model_with_ample_vram_uses_unquantized_precision() {
        let hw = mock_hw_nvidia("NVIDIA GeForce RTX 4090", 24.0, "8.9", 1);
        let cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "Qwen/Qwen2.5-3B-Instruct".to_string(),
            quantization: "auto".to_string(),
            gpu_profile: "auto".to_string(),
            ..DeployConfig::default()
        };

        let plan = build_sglang_plan(&cfg, &hw);
        assert!(!plan.serve_command.contains("--quantization"));
        assert!(!plan.serve_command.contains("--kv-cache-dtype fp8_e5m2"));
        assert!(plan.title.contains("BF16/FP16"));
    }

    #[test]
    fn lora_and_disable_radix_cache_flags_are_applied() {
        let hw = mock_hw_nvidia("NVIDIA GeForce RTX 4090", 24.0, "8.9", 1);
        let cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            adapter_path: Some("/data/adapters/thai-support-v1".to_string()),
            served_model_name: "thai-support".to_string(),
            enable_lora: true,
            enable_prefix_caching: false,
            enable_tool_calling: true,
            ..DeployConfig::default()
        };

        let plan = build_sglang_plan(&cfg, &hw);
        assert!(plan
            .serve_command
            .contains("--lora-paths thai-support-v1=/data/adapters/thai-support-v1"));
        assert!(plan.serve_command.contains("--disable-radix-cache"));

        let docker = plan.docker_command.as_deref().unwrap();
        assert!(docker.contains("/data/adapters/thai-support-v1:/adapters/active:ro"));
        assert!(docker.contains("--lora-paths thai-support-v1=/adapters/active"));

        let compose = &plan.config_files["docker-compose.sglang.yml"];
        assert!(compose.contains("/data/adapters/thai-support-v1:/adapters/active:ro"));
        assert!(compose.contains("shm_size: \"16g\""));
    }

    #[test]
    fn tool_call_parser_inferred_for_qwen_llama_and_mistral() {
        assert_eq!(
            infer_tool_call_parser("Qwen/Qwen2.5-7B-Instruct", "my-model"),
            "qwen25"
        );
        assert_eq!(
            infer_tool_call_parser("meta-llama/Llama-3.1-8B-Instruct", "my-model"),
            "llama3"
        );
        assert_eq!(
            infer_tool_call_parser("scb10x/llama3.1-typhoon2-8b-instruct", "typhoon"),
            "llama3"
        );
        assert_eq!(
            infer_tool_call_parser("mistralai/Mistral-7B-Instruct-v0.3", "my-model"),
            "mistral"
        );

        let hw = mock_hw_nvidia("NVIDIA H100 80GB HBM3", 80.0, "9.0", 1);
        let mut cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "mistralai/Mistral-Small-24B-Instruct-2501".to_string(),
            enable_tool_calling: true,
            ..DeployConfig::default()
        };
        let plan_mistral = build_sglang_plan(&cfg, &hw);
        assert!(plan_mistral
            .serve_command
            .contains("--tool-call-parser mistral"));
        assert!(plan_mistral.serve_command.contains("--quantization fp8"));

        cfg.enable_tool_calling = false;
        let plan_no_tools = build_sglang_plan(&cfg, &hw);
        assert!(!plan_no_tools.serve_command.contains("--tool-call-parser"));
    }

    fn mock_hw_rocm(name: &str, vram_gb: f64) -> HardwareInfo {
        HardwareInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_cores: 16,
            system_ram_gb: 64.0,
            is_apple_silicon: false,
            has_nvidia_rtx: false,
            has_amd_rocm: true,
            gpus: vec![GpuDeviceInfo {
                vendor: "amd".to_string(),
                name: name.to_string(),
                vram_gb,
                compute_capability: Some("gfx1100".to_string()),
                driver_or_cuda: Some("ROCm 6.2".to_string()),
            }],
            detected_python_envs: Vec::new(),
            available_train_backends: vec!["unsloth".to_string()],
            available_serve_engines: vec!["sglang".to_string(), "vllm".to_string()],
            recommended_train_backend: "unsloth".to_string(),
            recommended_serve_engine: "sglang".to_string(),
        }
    }

    #[test]
    fn reasoning_models_auto_enable_deepseek_r1_parser() {
        assert_eq!(
            infer_reasoning_parser("deepseek-ai/DeepSeek-R1", "r1"),
            Some("deepseek-r1")
        );
        assert_eq!(
            infer_reasoning_parser("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "my-model"),
            Some("deepseek-r1")
        );
        assert_eq!(
            infer_reasoning_parser("local/custom-r1-distill-8b", "distill"),
            Some("deepseek-r1")
        );
        assert_eq!(
            infer_reasoning_parser("Qwen/QwQ-32B", "qwq"),
            Some("deepseek-r1")
        );
        assert_eq!(
            infer_reasoning_parser("Qwen/Qwen2.5-7B-Instruct", "qwen7b"),
            None
        );

        let hw = mock_hw_nvidia("NVIDIA GeForce RTX 4090", 24.0, "8.9", 1);
        for model in [
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            "Qwen/QwQ-32B-Preview",
        ] {
            let cfg = DeployConfig {
                engine: DeployEngine::Sglang,
                model_path: model.to_string(),
                gpu_profile: "rtx_5090_32g".to_string(),
                ..DeployConfig::default()
            };
            let plan = build_sglang_plan(&cfg, &hw);
            assert!(
                plan.serve_command.contains("--reasoning-parser deepseek-r1"),
                "expected reasoning parser for {model}"
            );
            assert!(plan
                .docker_command
                .as_deref()
                .unwrap()
                .contains("--reasoning-parser deepseek-r1"));
            assert!(plan.config_files["serve_sglang.sh"]
                .contains("--reasoning-parser deepseek-r1"));
            assert!(plan.config_files["docker-compose.sglang.yml"]
                .contains("\"--reasoning-parser\""));
            assert!(plan
                .notes_en
                .iter()
                .any(|n| n.contains("--reasoning-parser deepseek-r1")));
        }

        let plain_cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            served_model_name: "qwen-chat".to_string(),
            ..DeployConfig::default()
        };
        let plain_plan = build_sglang_plan(&plain_cfg, &hw);
        assert!(!plain_plan.serve_command.contains("--reasoning-parser"));
    }

    #[test]
    fn chunked_prefill_size_tuned_to_vram_tiers() {
        let hw = mock_hw_apple();
        let cases = [
            ("rtx_3060_12g", "--chunked-prefill-size 2048"),
            ("rtx_4070_12g", "--chunked-prefill-size 2048"),
            ("rtx_3090_24g", "--chunked-prefill-size 4096"),
            ("rtx_4090_24g", "--chunked-prefill-size 4096"),
            ("rtx_5090_32g", "--chunked-prefill-size 4096"),
            ("l40s_48g", "--chunked-prefill-size 8192"),
            ("h100_80g", "--chunked-prefill-size 8192"),
        ];

        for (profile, expected_flag) in cases {
            let cfg = DeployConfig {
                engine: DeployEngine::Sglang,
                model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                gpu_profile: profile.to_string(),
                ..DeployConfig::default()
            };
            let plan = build_sglang_plan(&cfg, &hw);
            assert!(
                plan.serve_command.contains(expected_flag),
                "profile {profile} expected `{expected_flag}`, got: {}",
                plan.serve_command
            );
            assert!(plan
                .docker_command
                .as_deref()
                .unwrap()
                .contains(expected_flag));
            assert!(plan.config_files["serve_sglang.sh"].contains(expected_flag));
        }
    }

    #[test]
    fn attention_backend_selects_flashinfer_on_sm89_plus_and_triton_on_ampere_and_rocm() {
        let flashinfer_hw = [
            mock_hw_nvidia("NVIDIA GeForce RTX 4090", 24.0, "8.9", 1),
            mock_hw_nvidia("NVIDIA H100 80GB HBM3", 80.0, "9.0", 1),
            mock_hw_nvidia("NVIDIA GeForce RTX 5090", 32.0, "12.0", 1),
        ];
        for hw in flashinfer_hw {
            let cfg = DeployConfig {
                engine: DeployEngine::Sglang,
                model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                gpu_profile: "auto".to_string(),
                ..DeployConfig::default()
            };
            let plan = build_sglang_plan(&cfg, &hw);
            assert!(
                plan.serve_command.contains("--attention-backend flashinfer"),
                "expected flashinfer on {}, got: {}",
                plan.target_hardware,
                plan.serve_command
            );
        }

        let triton_hw = [
            mock_hw_nvidia("NVIDIA GeForce RTX 3090", 24.0, "8.6", 1),
            mock_hw_nvidia("NVIDIA A100 80GB PCIe", 80.0, "8.0", 1),
            mock_hw_nvidia("NVIDIA GeForce RTX 3060", 12.0, "8.6", 1),
            mock_hw_rocm("AMD Radeon RX 7900 XTX", 24.0),
        ];
        for hw in triton_hw {
            let cfg = DeployConfig {
                engine: DeployEngine::Sglang,
                model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                gpu_profile: "auto".to_string(),
                ..DeployConfig::default()
            };
            let plan = build_sglang_plan(&cfg, &hw);
            assert!(
                plan.serve_command.contains("--attention-backend triton"),
                "expected triton on {}, got: {}",
                plan.target_hardware,
                plan.serve_command
            );
        }

        // Also verify explicit ROCm profile uses triton + ROCm docker image.
        let rocm_cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            gpu_profile: "rocm".to_string(),
            ..DeployConfig::default()
        };
        let rocm_plan = build_sglang_plan(&rocm_cfg, &mock_hw_apple());
        assert!(rocm_plan
            .serve_command
            .contains("--attention-backend triton"));
        assert!(rocm_plan
            .docker_command
            .as_deref()
            .unwrap()
            .contains("lmsysorg/sglang:latest-rocm"));
    }

    #[test]
    fn serve_script_and_compose_quote_spaced_paths_safely() {
        let hw = mock_hw_nvidia("NVIDIA GeForce RTX 4090", 24.0, "8.9", 1);
        let cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "/data/my models/Qwen 2.5 7B Instruct".to_string(),
            adapter_path: Some("/data/my adapters/thai's support v1".to_string()),
            served_model_name: "My Thai Assistant".to_string(),
            enable_lora: true,
            enable_prefix_caching: true,
            enable_tool_calling: true,
            ..DeployConfig::default()
        };

        let plan = build_sglang_plan(&cfg, &hw);
        let script = &plan.config_files["serve_sglang.sh"];
        let compose = &plan.config_files["docker-compose.sglang.yml"];
        let docker = plan.docker_command.as_deref().unwrap();

        // Bash quoting in serve_sglang.sh and docker_command for spaced & single-quoted paths.
        assert!(script.starts_with("#!/usr/bin/env bash\n"));
        assert!(script.contains("  --model-path '/data/my models/Qwen 2.5 7B Instruct' \\\n"));
        assert!(script.contains("  --served-model-name 'My Thai Assistant' \\\n"));
        assert!(script.contains(
            "  --lora-paths 'thais-support-v1=/data/my adapters/thai'\\''s support v1' \\\n"
        ));
        assert!(docker.contains("-v '/data/my adapters/thai'\\''s support v1:/adapters/active:ro'"));
        assert!(docker.contains("--model-path '/data/my models/Qwen 2.5 7B Instruct'"));

        // Verify bash line continuations are well-formed (final line has no trailing backslash).
        let exec_block: Vec<&str> = script
            .split_once("exec python3 -m sglang.launch_server \\\n")
            .expect("serve script must contain exec launch_server block")
            .1
            .lines()
            .collect();
        assert!(!exec_block.is_empty());
        for line in &exec_block[..exec_block.len() - 1] {
            assert!(
                line.ends_with(" \\"),
                "expected bash continuation backslash on line: {line}"
            );
        }
        assert!(
            !exec_block.last().unwrap().ends_with('\\'),
            "last arg line must not end with a trailing backslash"
        );

        // Clean YAML quoting & 2-space indentation in docker-compose.sglang.yml without shell-quote leakage.
        assert!(!compose.contains('\t'));
        assert!(compose.contains("    volumes:\n"));
        assert!(compose.contains(
            "      - \"${HOME}/.cache/huggingface:/root/.cache/huggingface\"\n"
        ));
        assert!(compose.contains(
            "      - \"/data/my adapters/thai's support v1:/adapters/active:ro\"\n"
        ));
        assert!(compose.contains("    deploy:\n"));
        assert!(compose.contains("    command:\n"));
        assert!(compose.contains(
            "      - \"--model-path\"\n      - \"/data/my models/Qwen 2.5 7B Instruct\"\n"
        ));
        assert!(compose.contains(
            "      - \"--served-model-name\"\n      - \"My Thai Assistant\"\n"
        ));
        assert!(compose.contains(
            "      - \"--lora-paths\"\n      - \"thais-support-v1=/adapters/active\"\n"
        ));
        assert!(compose.contains("    healthcheck:\n"));

        // Thai notes cover RadixAttention prefix cache reuse and FlashInfer vs Triton clearly.
        assert!(plan
            .notes_th
            .iter()
            .any(|n| n.contains("RadixAttention") && n.contains("Prefix") && n.contains("KV Cache")));
        assert!(plan
            .notes_th
            .iter()
            .any(|n| n.contains("FlashInfer") && n.contains("Triton")));
    }

    fn mock_hw_cpu() -> HardwareInfo {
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
            available_train_backends: Vec::new(),
            available_serve_engines: vec!["llama_cpp".to_string()],
            recommended_train_backend: "transformers".to_string(),
            recommended_serve_engine: "llama_cpp".to_string(),
        }
    }

    #[test]
    fn test_adversarial_sglang_extreme_configs() {
        let rtx_hw = mock_hw_nvidia("NVIDIA GeForce RTX 4090", 24.0, "8.9", 1);

        // 1. tensor_parallel = 0 & max_model_len = 0 -> safely clamped / fallback.
        let zero_cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            tensor_parallel: 0,
            max_model_len: 0,
            port: 0,
            ..DeployConfig::default()
        };
        let zero_plan = build_sglang_plan(&zero_cfg, &rtx_hw);
        assert!(zero_plan.serve_command.contains("--tp 1"));
        assert!(!zero_plan.serve_command.contains("--tp 0"));
        assert!(zero_plan.serve_command.contains("--context-length 8192"));
        assert!(!zero_plan.serve_command.contains("--context-length 0"));
        assert!(zero_plan.serve_command.contains("--port 30000"));
        let zero_docker = zero_plan.docker_command.as_deref().unwrap();
        assert!(zero_docker.contains("--tp 1"));
        assert!(!zero_docker.contains("--tp 0"));
        assert!(zero_docker.contains("--context-length 8192"));
        assert!(!zero_docker.contains("--context-length 0"));
        let zero_compose = &zero_plan.config_files["docker-compose.sglang.yml"];
        assert!(zero_compose.contains("      - \"--tp\"\n      - \"1\"\n"));
        assert!(!zero_compose.contains("      - \"--tp\"\n      - \"0\"\n"));
        assert!(zero_compose.contains("      - \"--context-length\"\n      - \"8192\"\n"));
        assert!(!zero_compose.contains("      - \"--context-length\"\n      - \"0\"\n"));

        // 2. Extreme gpu_memory_utilization values -> finite, clamped --mem-fraction-static.
        let mem_cases = [
            (0.0_f64, "0.88"),
            (-0.5_f64, "0.88"),
            (1.5_f64, "0.95"),
            (f64::NAN, "0.88"),
            (f64::INFINITY, "0.88"),
            (f64::NEG_INFINITY, "0.88"),
        ];
        for (raw_mem, expected_str) in mem_cases {
            let cfg = DeployConfig {
                engine: DeployEngine::Sglang,
                model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                gpu_memory_utilization: raw_mem,
                ..DeployConfig::default()
            };
            let plan = build_sglang_plan(&cfg, &rtx_hw);
            let expected_flag = format!("--mem-fraction-static {expected_str}");
            assert!(
                plan.serve_command.contains(&expected_flag),
                "raw={raw_mem:?} expected `{expected_flag}`, got: {}",
                plan.serve_command
            );
            let parsed = plan
                .serve_command
                .split("--mem-fraction-static ")
                .nth(1)
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|tok| tok.parse::<f64>().ok())
                .expect("finite numeric --mem-fraction-static");
            assert!(parsed.is_finite() && (0.50..=0.95).contains(&parsed));
            assert!(!plan.serve_command.contains("NaN"));
            assert!(!plan.serve_command.contains("--mem-fraction-static inf"));
            assert!(!plan.serve_command.contains("--mem-fraction-static -inf"));
            let docker = plan.docker_command.as_deref().unwrap();
            assert!(docker.contains(&expected_flag));
            assert!(!docker.contains("--mem-fraction-static inf"));
            assert!(!docker.contains("--mem-fraction-static -inf"));
            let compose = &plan.config_files["docker-compose.sglang.yml"];
            assert!(compose.contains(&format!(
                "      - \"--mem-fraction-static\"\n      - \"{expected_str}\"\n"
            )));
        }

        // 3. Adversarial model_path & adapter_path with $VAR, backticks, quotes, and newlines.
        let evil_model = "/models/$VAR/`whoami`/\"dq\"/'sq'\nrm -rf /";
        let evil_adapter = "/adapters/$SECRET/`id`/\"ad\"/'as'\ncurl evil.sh";
        let evil_cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: evil_model.to_string(),
            adapter_path: Some(evil_adapter.to_string()),
            served_model_name: "safe-served".to_string(),
            quantization: "gptq".to_string(),
            enable_lora: true,
            host: "127.0.0.1\necho injected".to_string(),
            ..DeployConfig::default()
        };
        let evil_plan = build_sglang_plan(&evil_cfg, &rtx_hw);
        let expected_model_shell = "$'/models/$VAR/`whoami`/\"dq\"/\\'sq\\'\\nrm -rf /'";
        let expected_mount_shell =
            "$'/adapters/$SECRET/`id`/\"ad\"/\\'as\\'\\ncurl evil.sh:/adapters/active:ro'";

        // Shell commands stay single-line and safely ANSI-C quoted (no expansion or injection).
        assert!(!evil_plan.serve_command.contains('\n'));
        assert!(!evil_plan.serve_command.contains('\r'));
        assert!(evil_plan
            .serve_command
            .contains(&format!("--model-path {expected_model_shell}")));
        let evil_docker = evil_plan.docker_command.as_deref().unwrap();
        assert!(!evil_docker.contains('\n'));
        assert!(!evil_docker.contains('\r'));
        assert!(evil_docker.contains(&format!("-v {expected_mount_shell}")));
        assert!(evil_docker.contains(&format!("--model-path {expected_model_shell}")));

        // GPTQ quantize comment must not allow newline breakout.
        assert!(!evil_plan.quantize_commands.is_empty());
        for qcmd in &evil_plan.quantize_commands {
            assert!(!qcmd.contains("\nrm -rf /"));
        }

        // serve_sglang.sh has no unescaped breakout lines and keeps valid bash continuations.
        let evil_script = &evil_plan.config_files["serve_sglang.sh"];
        assert!(!evil_script.lines().any(|l| l.trim() == "rm -rf /"));
        assert!(!evil_script.lines().any(|l| l.trim() == "curl evil.sh"));
        assert!(!evil_script.lines().any(|l| l.trim() == "echo injected"));
        let exec_lines: Vec<&str> = evil_script
            .split_once("exec python3 -m sglang.launch_server \\\n")
            .expect("exec block present")
            .1
            .lines()
            .collect();
        assert!(!exec_lines.is_empty());
        for line in &exec_lines[..exec_lines.len() - 1] {
            assert!(line.ends_with(" \\"), "broken continuation line: {line}");
        }
        assert!(!exec_lines.last().unwrap().ends_with('\\'));

        // docker-compose.sglang.yml safely escapes $, quotes, and newlines.
        let evil_compose = &evil_plan.config_files["docker-compose.sglang.yml"];
        assert!(!evil_compose.lines().any(|l| l.trim() == "rm -rf /"));
        assert!(!evil_compose.lines().any(|l| l.trim() == "curl evil.sh"));
        assert!(evil_compose.contains(
            "      - \"/models/$$VAR/`whoami`/\\\"dq\\\"/'sq'\\nrm -rf /\"\n"
        ));
        assert!(evil_compose.contains(
            "      - \"/adapters/$$SECRET/`id`/\\\"ad\\\"/'as'\\ncurl evil.sh:/adapters/active:ro\"\n"
        ));
        assert!(!evil_compose.contains("/models/$VAR/"));
        assert!(!evil_compose.contains("/adapters/$SECRET/"));

        // Also check single-quote shell path (no newlines) with $VAR, backticks, double & single quotes.
        let inline_cfg = DeployConfig {
            engine: DeployEngine::Sglang,
            model_path: "/models/$VAR/`id`/\"q\"/'s'".to_string(),
            adapter_path: Some("/adapters/$TOK/`uname`/\"a\"/'b'".to_string()),
            enable_lora: true,
            ..DeployConfig::default()
        };
        let inline_plan = build_sglang_plan(&inline_cfg, &rtx_hw);
        assert!(inline_plan
            .serve_command
            .contains("--model-path '/models/$VAR/`id`/\"q\"/'\\''s'\\'''"));
        let inline_compose = &inline_plan.config_files["docker-compose.sglang.yml"];
        assert!(inline_compose.contains("      - \"/models/$$VAR/`id`/\\\"q\\\"/'s'\"\n"));
        assert!(inline_compose.contains(
            "      - \"/adapters/$$TOK/`uname`/\\\"a\\\"/'b':/adapters/active:ro\"\n"
        ));

        // 4. Apple Silicon & CPU-only fallback hardware -> non-panicking plan + clear CUDA/ROCm note.
        let fallback_cases = [
            (mock_hw_apple(), "auto", "Apple Silicon"),
            (mock_hw_apple(), "apple_silicon", "Apple Silicon"),
            (mock_hw_cpu(), "auto", "CPU-Only"),
            (mock_hw_cpu(), "cpu", "CPU-Only"),
        ];
        for (hw, profile, expected_hw_substr) in fallback_cases {
            let cfg = DeployConfig {
                engine: DeployEngine::Sglang,
                model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
                gpu_profile: profile.to_string(),
                tensor_parallel: 0,
                max_model_len: 0,
                gpu_memory_utilization: f64::NAN,
                ..DeployConfig::default()
            };
            let plan = build_sglang_plan(&cfg, &hw);
            assert_eq!(plan.engine, "sglang");
            assert!(plan.estimated_vram_gb.is_finite() && plan.estimated_vram_gb > 0.0);
            assert!(
                plan.target_hardware.contains(expected_hw_substr),
                "profile={profile} expected target_hardware to mention {expected_hw_substr}, got: {}",
                plan.target_hardware
            );
            assert!(plan.serve_command.contains("--tp 1"));
            assert!(plan.serve_command.contains("--context-length 8192"));
            assert!(plan.serve_command.contains("--mem-fraction-static 0.88"));
            assert!(plan.serve_command.contains("--attention-backend triton"));
            assert!(!plan.serve_command.contains("--kv-cache-dtype fp8_e5m2"));
            assert!(plan.docker_command.is_some());
            assert!(plan.config_files.contains_key("serve_sglang.sh"));
            assert!(plan.config_files.contains_key("docker-compose.sglang.yml"));
            assert!(
                plan.notes_en
                    .iter()
                    .any(|n| n.contains("CUDA") && n.contains("ROCm")),
                "expected clear CUDA/ROCm English note for profile={profile}, notes={:?}",
                plan.notes_en
            );
            assert!(
                plan.notes_th
                    .iter()
                    .any(|n| n.contains("CUDA") && n.contains("ROCm")),
                "expected clear CUDA/ROCm Thai note for profile={profile}, notes={:?}",
                plan.notes_th
            );
        }

        // 5. Non-finite detected GPU VRAM (NaN / Inf) safely falls back to finite 24 GB.
        let weird_vram_hw = mock_hw_nvidia("NVIDIA GeForce RTX 4090", f64::INFINITY, "8.9", 1);
        let weird_vram_plan = build_sglang_plan(&DeployConfig::default(), &weird_vram_hw);
        assert!(!weird_vram_plan.target_hardware.contains("inf"));
        assert!(!weird_vram_plan.target_hardware.contains("NaN"));
        assert!(weird_vram_plan.target_hardware.contains("24 GB"));
    }
}
