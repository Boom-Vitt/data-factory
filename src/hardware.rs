use crate::config::StorePaths;
use crate::types::{DetectedPythonEnv, GpuDeviceInfo, HardwareInfo};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const HARDWARE_CACHE_TTL: Duration = Duration::from_secs(30);
static HARDWARE_CACHE: OnceLock<Mutex<HashMap<PathBuf, (Instant, HardwareInfo)>>> = OnceLock::new();

/// Cached wrapper around `detect_hardware` for live HTTP routes so parallel Studio
/// API requests do not repeatedly spawn `sysctl`/`python3`/GPU probes on every page load.
pub fn detect_hardware_cached(paths: &StorePaths) -> HardwareInfo {
    let cache = HARDWARE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some((ts, info)) = guard.get(&paths.root) {
            if ts.elapsed() < HARDWARE_CACHE_TTL {
                return info.clone();
            }
        }
    }
    let info = detect_hardware(paths);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 8 {
            guard.clear();
        }
        guard.insert(paths.root.clone(), (Instant::now(), info.clone()));
    }
    info
}

const CLI_BINARIES: &[&str] = &[
    "vllm",
    "trtllm-build",
    "trtllm-serve",
    "llama-server",
    "llama-cli",
    "ollama",
    "mlx_lm.lora",
    "llamafactory-cli",
    "axolotl",
    "deepspeed",
    "swift",
];

/// Detect host OS, CPU, RAM, GPUs (Apple Silicon, NVIDIA, AMD ROCm), Python
/// environments, CLI tooling, and recommended fine-tuning / serving stacks.
pub fn detect_hardware(paths: &StorePaths) -> HardwareInfo {
    let os = env::consts::OS.to_string();
    let arch = env::consts::ARCH.to_string();
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let system_ram_gb = detect_system_ram_gb();
    let is_apple_silicon = cfg!(target_os = "macos") && cfg!(target_arch = "aarch64");

    let mut gpus: Vec<GpuDeviceInfo> = Vec::new();
    if is_apple_silicon {
        gpus.push(build_apple_silicon_gpu(system_ram_gb));
    }

    let nvidia_gpus = detect_nvidia_gpus();
    let has_nvidia_rtx = !nvidia_gpus.is_empty();
    gpus.extend(nvidia_gpus);

    let (has_amd_rocm, amd_gpus) = detect_amd_rocm_gpus();
    gpus.extend(amd_gpus);

    let detected_python_envs = discover_python_envs(paths);
    let detected_clis = detect_cli_binaries(&detected_python_envs);

    let (
        available_train_backends,
        available_serve_engines,
        recommended_train_backend,
        recommended_serve_engine,
    ) = compute_capabilities_and_recommendations(
        is_apple_silicon,
        has_nvidia_rtx,
        has_amd_rocm,
        &detected_python_envs,
        &detected_clis,
    );

    HardwareInfo {
        os,
        arch,
        cpu_cores,
        system_ram_gb,
        is_apple_silicon,
        has_nvidia_rtx,
        has_amd_rocm,
        gpus,
        detected_python_envs,
        available_train_backends,
        available_serve_engines,
        recommended_train_backend,
        recommended_serve_engine,
    }
}

/// Parse CSV output from:
/// `nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits`
pub fn parse_nvidia_smi_output(raw: &str) -> Vec<GpuDeviceInfo> {
    let mut gpus = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("failed") || lower.contains("not found") || lower.starts_with("name,") {
            continue;
        }

        let parts: Vec<&str> = trimmed.split(',').map(|s| s.trim()).collect();
        if parts.len() < 2 {
            continue;
        }

        let name = parts[0];
        if name.is_empty() {
            continue;
        }

        let vram_gb = match parse_vram_field_gb(parts[1]) {
            Some(v) => v,
            None => continue,
        };

        let compute_capability = parts
            .get(2)
            .copied()
            .and_then(clean_optional_field);
        let driver_or_cuda = parts
            .get(3)
            .copied()
            .and_then(clean_optional_field);

        gpus.push(GpuDeviceInfo {
            vendor: "nvidia".to_string(),
            name: name.to_string(),
            vram_gb,
            compute_capability,
            driver_or_cuda,
        });
    }
    gpus
}

/// Estimate total VRAM (GB) needed to serve `model_name_or_id` at the requested
/// `quantization`, including model weights, KV cache headroom, and runtime overhead.
pub fn estimate_model_vram_gb(model_name_or_id: &str, quantization: &str) -> f64 {
    let params_b = parse_model_param_billions(model_name_or_id).unwrap_or(7.0);
    let effective_quant = resolve_effective_quantization(model_name_or_id, quantization);
    let bytes_per_param = quantization_bytes_per_param(&effective_quant);

    let weights_gb = params_b * bytes_per_param;
    // KV cache + activation headroom scales with parameter count (~0.14 GB per B params),
    // plus ~0.8 GB base runtime / CUDA or Metal context overhead.
    let kv_headroom_gb = (params_b * 0.14).max(0.4);
    let runtime_overhead_gb = 0.8;

    round1(weights_gb + kv_headroom_gb + runtime_overhead_gb)
}

/// Classify a GPU device into its normalized architecture family based on
/// compute capability (when present) and device name.
///
/// Returns one of: `"blackwell"`, `"hopper"`, `"ada"`, `"ampere"`, `"turing"`,
/// `"apple_silicon"`, `"rocm"`, `"intel"`, or `"unknown"`.
pub fn classify_gpu_arch(name: &str, compute_cap: Option<&str>) -> &'static str {
    if let Some(arch) = compute_cap.and_then(classify_compute_cap) {
        return arch;
    }

    let lower = name.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();

    if tokens.is_empty() {
        return "unknown";
    }

    let has_any = |candidates: &[&str]| candidates.iter().any(|c| tokens.contains(c));

    if tokens.contains(&"apple") {
        return "apple_silicon";
    }

    if has_any(&["amd", "radeon", "rocm", "instinct"])
        || tokens.iter().copied().any(is_amd_mi_token)
        || (tokens.contains(&"rx")
            && tokens
                .iter()
                .any(|t| t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit())))
    {
        return "rocm";
    }

    if tokens.contains(&"intel")
        || (tokens.contains(&"arc")
            && tokens.iter().any(|t| {
                t.len() == 4
                    && (t.starts_with('a') || t.starts_with('b'))
                    && t.as_bytes()[1..].iter().all(u8::is_ascii_digit)
            }))
    {
        return "intel";
    }

    // Explicit "Ada" marker takes precedence over workstation model numbers like "RTX 5000 Ada".
    if tokens.contains(&"ada") {
        return "ada";
    }

    if tokens.contains(&"blackwell")
        || has_any(&["b100", "b200", "b300", "gb100", "gb200", "gb300"])
        || has_rtx_series(&tokens, "50")
    {
        return "blackwell";
    }

    if tokens.contains(&"hopper") || has_any(&["h100", "h200", "h800", "gh200"]) {
        return "hopper";
    }

    if has_any(&["l40", "l40s", "l4"]) || has_rtx_series(&tokens, "40") {
        return "ada";
    }

    if tokens.contains(&"ampere")
        || has_any(&[
            "a100", "a800", "a40", "a30", "a16", "a10", "a10g", "a10m", "a2", "a6000", "a5000",
            "a4500", "a4000", "a2000",
        ])
        || has_rtx_series(&tokens, "30")
    {
        return "ampere";
    }

    if tokens.contains(&"turing") || tokens.contains(&"t4") || has_rtx_series(&tokens, "20") {
        return "turing";
    }

    if !has_any(&["nvidia", "geforce", "tesla", "quadro"])
        && has_any(&["m1", "m2", "m3", "m4", "m5"])
    {
        return "apple_silicon";
    }

    "unknown"
}

/// Return `true` when the GPU architecture supports native hardware FP8
/// computation (NVIDIA Blackwell, Hopper, or Ada Lovelace).
pub fn supports_native_fp8(name: &str, compute_cap: Option<&str>) -> bool {
    matches!(
        classify_gpu_arch(name, compute_cap),
        "blackwell" | "hopper" | "ada"
    )
}

fn classify_compute_cap(raw: &str) -> Option<&'static str> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    if lower == "metal" {
        return Some("apple_silicon");
    }
    if lower == "rocm" || lower.starts_with("gfx") {
        return Some("rocm");
    }

    let (major, minor) = parse_nvidia_sm(&lower)?;
    match (major, minor) {
        (10.., _) => Some("blackwell"),
        (9, _) => Some("hopper"),
        (8, 9) => Some("ada"),
        (8, 0 | 6 | 7) => Some("ampere"),
        (7, 5) => Some("turing"),
        _ => None,
    }
}

fn parse_nvidia_sm(lower: &str) -> Option<(u32, u32)> {
    let had_sm_prefix = lower.starts_with("sm");
    let rest = lower
        .strip_prefix("sm_")
        .or_else(|| lower.strip_prefix("sm "))
        .or_else(|| lower.strip_prefix("sm"))
        .unwrap_or(lower)
        .trim();

    if let Some((maj, min)) = rest.split_once('.') {
        let major = maj.trim().parse::<u32>().ok()?;
        let minor = min.trim().parse::<u32>().ok()?;
        return Some((major, minor));
    }

    if had_sm_prefix && rest.len() >= 2 && rest.bytes().all(|b| b.is_ascii_digit()) {
        let split_at = rest.len() - 1;
        let major = rest[..split_at].parse::<u32>().ok()?;
        let minor = rest[split_at..].parse::<u32>().ok()?;
        return Some((major, minor));
    }

    None
}

fn has_rtx_series(tokens: &[&str], series_prefix: &str) -> bool {
    let has_rtx = tokens.contains(&"rtx");
    tokens.iter().any(|tok| {
        let digits = if let Some(rest) = tok.strip_prefix("rtx") {
            rest
        } else if has_rtx {
            *tok
        } else {
            return false;
        };
        digits.len() == 4
            && digits.starts_with(series_prefix)
            && digits.bytes().all(|b| b.is_ascii_digit())
    })
}

fn is_amd_mi_token(tok: &str) -> bool {
    tok.strip_prefix("mi")
        .is_some_and(|rest| rest.bytes().take_while(u8::is_ascii_digit).count() >= 3)
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn clean_optional_field(s: &str) -> Option<String> {
    let t = s.trim();
    if t.is_empty()
        || t.eq_ignore_ascii_case("n/a")
        || t.eq_ignore_ascii_case("[n/a]")
        || t.eq_ignore_ascii_case("[not supported]")
    {
        None
    } else {
        Some(t.to_string())
    }
}

fn parse_vram_field_gb(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.eq_ignore_ascii_case("n/a") || s.eq_ignore_ascii_case("[n/a]") {
        return Some(0.0);
    }

    let lower = s.to_ascii_lowercase();
    if let Some(num_str) = lower
        .strip_suffix("gib")
        .or_else(|| lower.strip_suffix("gb"))
    {
        let gb: f64 = num_str.trim().parse().ok()?;
        return Some(round1(gb.max(0.0)));
    }

    let num_str = lower
        .strip_suffix("mib")
        .or_else(|| lower.strip_suffix("mb"))
        .unwrap_or(&lower)
        .trim();
    let mib: f64 = num_str.parse().ok()?;
    Some(round1(mib.max(0.0) / 1024.0))
}

fn parse_model_param_billions(model_name_or_id: &str) -> Option<f64> {
    static MOE_RE: OnceLock<Regex> = OnceLock::new();
    static BILLION_RE: OnceLock<Regex> = OnceLock::new();
    static MILLION_RE: OnceLock<Regex> = OnceLock::new();

    let moe_re = MOE_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[^a-z0-9])(\d+)x(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])").unwrap()
    });
    if let Some(caps) = moe_re.captures(model_name_or_id) {
        if let (Ok(experts), Ok(size_b)) = (caps[1].parse::<f64>(), caps[2].parse::<f64>()) {
            if experts > 0.0 && size_b > 0.0 {
                // Sparse MoE models share embeddings/attention (~0.84 of experts * size).
                return Some(round1(experts * size_b * 0.84));
            }
        }
    }

    let billion_re = BILLION_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[^a-z0-9])(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])").unwrap()
    });
    let mut best_b: Option<f64> = None;
    for caps in billion_re.captures_iter(model_name_or_id) {
        if let Ok(val) = caps[1].parse::<f64>() {
            if val > 0.0 && val <= 2000.0 {
                best_b = Some(best_b.map_or(val, |prev| prev.max(val)));
            }
        }
    }
    if best_b.is_some() {
        return best_b;
    }

    let million_re = MILLION_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[^a-z0-9])(\d+(?:\.\d+)?)m(?:$|[^a-z0-9])").unwrap()
    });
    for caps in million_re.captures_iter(model_name_or_id) {
        if let Ok(val) = caps[1].parse::<f64>() {
            if (10.0..=9999.0).contains(&val) {
                return Some(val / 1000.0);
            }
        }
    }

    let lower = model_name_or_id.to_ascii_lowercase();
    if lower.contains("whisper-large") {
        return Some(1.55);
    }
    if lower.contains("whisper-medium") {
        return Some(0.77);
    }
    if lower.contains("whisper-small") {
        return Some(0.24);
    }
    if lower.contains("bge-m3") {
        return Some(0.57);
    }
    None
}

fn resolve_effective_quantization(model_name_or_id: &str, quantization: &str) -> String {
    let q = quantization.trim().to_ascii_lowercase();
    if !q.is_empty() && q != "auto" {
        return q;
    }

    let lower = model_name_or_id.to_ascii_lowercase();
    if lower.contains("4bit")
        || lower.contains("int4")
        || lower.contains("awq")
        || lower.contains("gptq")
        || lower.contains("q4_k")
        || lower.contains("q4_0")
        || lower.contains("exl2")
        || lower.contains("nf4")
    {
        "int4".to_string()
    } else if lower.contains("fp8")
        || lower.contains("int8")
        || lower.contains("8bit")
        || lower.contains("q8_0")
    {
        "fp8".to_string()
    } else if lower.contains("3bit") || lower.contains("q3_k") {
        "3bit".to_string()
    } else if lower.contains("2bit") || lower.contains("q2_k") {
        "2bit".to_string()
    } else if lower.contains("q5_k") || lower.contains("5bit") {
        "5bit".to_string()
    } else if lower.contains("q6_k") || lower.contains("6bit") {
        "6bit".to_string()
    } else {
        "fp16".to_string()
    }
}

fn quantization_bytes_per_param(quant: &str) -> f64 {
    let q = quant.trim().to_ascii_lowercase().replace('-', "_");
    match q.as_str() {
        "fp32" | "f32" => 4.0,
        "fp16" | "bf16" | "f16" | "none" | "full" | "" => 2.0,
        "fp8" | "int8" | "8bit" | "q8_0" | "q8" | "smoothquant" | "bitsandbytes_8bit" => 1.05,
        "q6_k" | "6bit" => 0.80,
        "q5_k_m" | "q5_k_s" | "q5_0" | "5bit" => 0.70,
        "int4"
        | "awq"
        | "gptq"
        | "int4_awq"
        | "int4_ov"
        | "q4_k_m"
        | "q4_k_s"
        | "q4_0"
        | "q4"
        | "4bit"
        | "nf4"
        | "exl2"
        | "exl2_4bpw"
        | "mxfp4"
        | "nvfp4"
        | "bitsandbytes"
        | "bitsandbytes_4bit" => 0.55,
        "3bit" | "q3_k_m" | "q3_k_s" | "exl2_3bpw" => 0.45,
        "2bit" | "q2_k" | "iq2" | "exl2_2bpw" => 0.35,
        _ => {
            if q.contains("4bit")
                || q.contains("int4")
                || q.contains("awq")
                || q.contains("gptq")
                || q.contains("q4")
                || q.contains("exl2")
                || q.contains("nf4")
            {
                0.55
            } else if q.contains("fp8") || q.contains("int8") || q.contains("8bit") || q.contains("q8") {
                1.05
            } else if q.contains("q6") || q.contains("6bit") {
                0.80
            } else if q.contains("q5") || q.contains("5bit") {
                0.70
            } else if q.contains("q3") || q.contains("3bit") {
                0.45
            } else if q.contains("q2") || q.contains("2bit") {
                0.35
            } else if q.contains("fp32") || q.contains("f32") {
                4.0
            } else {
                2.0
            }
        }
    }
}

fn detect_system_ram_gb() -> f64 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if out.status.success() {
                if let Ok(s) = String::from_utf8(out.stdout) {
                    if let Ok(bytes) = s.trim().parse::<u64>() {
                        if bytes > 0 {
                            return round1(bytes as f64 / (1024.0 * 1024.0 * 1024.0));
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = fs::read_to_string("/proc/meminfo") {
            if let Some(gb) = parse_proc_meminfo_gb(&content) {
                return gb;
            }
        }
    }

    16.0
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_meminfo_gb(content: &str) -> Option<f64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb_str = rest.split_whitespace().next()?;
            let kb: u64 = kb_str.parse().ok()?;
            if kb > 0 {
                return Some(round1(kb as f64 / (1024.0 * 1024.0)));
            }
        }
    }
    None
}

fn build_apple_silicon_gpu(system_ram_gb: f64) -> GpuDeviceInfo {
    let brand = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let name = match brand {
        Some(b) => format!("{b} Unified GPU"),
        None => "Apple Silicon Unified GPU".to_string(),
    };

    GpuDeviceInfo {
        vendor: "apple".to_string(),
        name,
        vram_gb: round1(system_ram_gb * 0.75),
        compute_capability: Some("metal".to_string()),
        driver_or_cuda: Some("Apple Metal / Unified Memory".to_string()),
    }
}

fn detect_nvidia_gpus() -> Vec<GpuDeviceInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output();

    match output {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            parse_nvidia_smi_output(&stdout)
        }
        _ => Vec::new(),
    }
}

fn detect_amd_rocm_gpus() -> (bool, Vec<GpuDeviceInfo>) {
    if let Ok(out) = Command::new("rocm-smi")
        .args(["--showproductname", "--showmeminfo", "vram", "--csv"])
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let parsed = parse_rocm_smi_csv(&stdout);
            if !parsed.is_empty() {
                return (true, parsed);
            }
            if !stdout.trim().is_empty() {
                return (
                    true,
                    vec![GpuDeviceInfo {
                        vendor: "amd".to_string(),
                        name: "AMD ROCm GPU".to_string(),
                        vram_gb: 0.0,
                        compute_capability: Some("rocm".to_string()),
                        driver_or_cuda: Some("ROCm".to_string()),
                    }],
                );
            }
        }
    }

    if let Ok(out) = Command::new("rocm-smi").arg("--showid").output() {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if stdout.to_ascii_lowercase().contains("gpu") {
                return (
                    true,
                    vec![GpuDeviceInfo {
                        vendor: "amd".to_string(),
                        name: "AMD ROCm GPU".to_string(),
                        vram_gb: 0.0,
                        compute_capability: Some("rocm".to_string()),
                        driver_or_cuda: Some("ROCm".to_string()),
                    }],
                );
            }
        }
    }

    (false, Vec::new())
}

fn parse_rocm_smi_csv(raw: &str) -> Vec<GpuDeviceInfo> {
    let mut gpus = Vec::new();
    let mut header_cols: Vec<String> = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(|s| s.trim()).collect();
        if header_cols.is_empty() && cols.first().map(|c| c.eq_ignore_ascii_case("device")).unwrap_or(false) {
            header_cols = cols.iter().map(|c| c.to_ascii_lowercase()).collect();
            continue;
        }
        if !cols
            .first()
            .map(|c| c.to_ascii_lowercase().starts_with("card"))
            .unwrap_or(false)
        {
            continue;
        }

        let name = find_csv_col(&header_cols, &cols, &["card series", "card model", "product name"])
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "AMD ROCm GPU".to_string());

        let vram_gb = find_csv_col(&header_cols, &cols, &["vram total memory (b)", "vram total"])
            .and_then(|s| s.parse::<f64>().ok())
            .map(|bytes| round1(bytes / (1024.0 * 1024.0 * 1024.0)))
            .unwrap_or(0.0);

        gpus.push(GpuDeviceInfo {
            vendor: "amd".to_string(),
            name,
            vram_gb,
            compute_capability: Some("rocm".to_string()),
            driver_or_cuda: Some("ROCm".to_string()),
        });
    }
    gpus
}

fn find_csv_col(headers: &[String], cols: &[&str], candidates: &[&str]) -> Option<String> {
    for cand in candidates {
        if let Some(idx) = headers.iter().position(|h| h.contains(cand)) {
            if let Some(val) = cols.get(idx) {
                let t = val.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
    }
    None
}

fn discover_python_envs(paths: &StorePaths) -> Vec<DetectedPythonEnv> {
    let mut candidates: Vec<(PathBuf, String)> = Vec::new();

    // 1. ~/.data-factory/mlx-venv*/bin/python3
    if let Some(home) = dirs::home_dir() {
        let legacy_root = home.join(".data-factory");
        collect_prefixed_venvs(&legacy_root, "mlx-venv", "legacy", &mut candidates);
    }

    // 2. paths.root/venv/bin/python3 and paths.root/mlx-venv*/bin/python3
    if let Some(py) = venv_python_path(&paths.root.join("venv")) {
        candidates.push((py, "store:venv".to_string()));
    }
    collect_prefixed_venvs(&paths.root, "mlx-venv", "store", &mut candidates);

    // 3. VIRTUAL_ENV/bin/python3
    if let Ok(venv_dir) = env::var("VIRTUAL_ENV") {
        let trimmed = venv_dir.trim();
        if !trimmed.is_empty() {
            let venv_path = PathBuf::from(trimmed);
            if let Some(py) = venv_python_path(&venv_path) {
                let name = venv_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("venv");
                candidates.push((py, format!("active:{name}")));
            }
        }
    }

    // 4. System python3 on PATH
    if let Some(sys_py) = find_binary_on_path("python3") {
        candidates.push((sys_py, "system:python3".to_string()));
    }

    // Deduplicate by (canonicalized parent directory, file_name) so venv symlinks
    // don't collapse into system python, while identical paths collapse cleanly.
    let mut seen: HashSet<(PathBuf, String)> = HashSet::new();
    let mut envs = Vec::new();

    for (py_path, label) in candidates {
        let parent_key = py_path
            .parent()
            .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
            .unwrap_or_default();
        let file_key = py_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("python3")
            .to_string();

        if seen.insert((parent_key, file_key)) {
            envs.push(probe_python_env(&py_path, &label));
        }
    }

    envs
}

fn collect_prefixed_venvs(
    base_dir: &Path,
    prefix: &str,
    label_scope: &str,
    out: &mut Vec<(PathBuf, String)>,
) {
    let entries = match fs::read_dir(base_dir) {
        Ok(rd) => rd,
        Err(_) => return,
    };

    let mut matched: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = match entry.file_name().into_string() {
            Ok(s) => s,
            Err(_) => continue,
        };
        if name.starts_with(prefix) {
            matched.push((name, path));
        }
    }

    matched.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, dir) in matched {
        if let Some(py) = venv_python_path(&dir) {
            out.push((py, format!("{label_scope}:{name}")));
        }
    }
}

fn venv_python_path(venv_dir: &Path) -> Option<PathBuf> {
    let unix_py = venv_dir.join("bin").join("python3");
    if unix_py.is_file() {
        return Some(unix_py);
    }
    let unix_py_alt = venv_dir.join("bin").join("python");
    if unix_py_alt.is_file() {
        return Some(unix_py_alt);
    }
    let win_py = venv_dir.join("Scripts").join("python.exe");
    if win_py.is_file() {
        return Some(win_py);
    }
    None
}

fn probe_python_env(python_path: &Path, label: &str) -> DetectedPythonEnv {
    let mut env_info = DetectedPythonEnv {
        path: python_path.display().to_string(),
        label: label.to_string(),
        has_mlx: false,
        has_torch: false,
        has_vllm: false,
        has_sglang: false,
        has_trtllm: false,
        has_unsloth: false,
        has_trl: false,
    };

    let site_dirs = collect_site_packages_dirs(python_path);
    for site_dir in site_dirs {
        scan_site_packages_dir(&site_dir, &mut env_info);
    }

    // Also inspect sibling bin scripts as a fast backup for console-script installs.
    if let Some(bin_dir) = python_path.parent() {
        if bin_dir.join("mlx_lm.lora").is_file() {
            env_info.has_mlx = true;
        }
        if bin_dir.join("vllm").is_file() {
            env_info.has_vllm = true;
        }
        if bin_dir.join("trtllm-build").is_file() || bin_dir.join("trtllm-serve").is_file() {
            env_info.has_trtllm = true;
        }
    }

    env_info
}

fn collect_site_packages_dirs(python_path: &Path) -> Vec<PathBuf> {
    let mut dirs_found: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    let mut push_if_dir = |p: PathBuf| {
        if p.is_dir() {
            let key = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if seen.insert(key) {
                dirs_found.push(p);
            }
        }
    };

    let prefix = python_path.parent().and_then(|p| p.parent());
    let is_venv = prefix
        .map(|p| p.join("pyvenv.cfg").is_file())
        .unwrap_or(false);

    if let Some(pref) = prefix {
        collect_lib_site_packages(pref, &mut push_if_dir);
    }

    if !is_venv {
        if let Ok(canon_py) = fs::canonicalize(python_path) {
            if let Some(canon_pref) = canon_py.parent().and_then(|p| p.parent()) {
                collect_lib_site_packages(canon_pref, &mut push_if_dir);
            }
        }

        if let Some(home) = dirs::home_dir() {
            // Linux / generic user site-packages
            collect_lib_site_packages(&home.join(".local"), &mut push_if_dir);
            // macOS user site-packages: ~/Library/Python/3.*/lib/python/site-packages
            let mac_user_py = home.join("Library").join("Python");
            if let Ok(entries) = fs::read_dir(mac_user_py) {
                for entry in entries.flatten() {
                    let sp = entry.path().join("lib").join("python").join("site-packages");
                    push_if_dir(sp);
                }
            }
        }

        if python_path.starts_with("/usr") {
            collect_lib_site_packages(Path::new("/usr/local"), &mut push_if_dir);
            collect_lib_site_packages(Path::new("/usr"), &mut push_if_dir);
        }
    }

    dirs_found
}

fn collect_lib_site_packages(prefix: &Path, push_if_dir: &mut impl FnMut(PathBuf)) {
    for lib_name in ["lib", "lib64"] {
        let lib_dir = prefix.join(lib_name);
        if let Ok(entries) = fs::read_dir(lib_dir) {
            for entry in entries.flatten() {
                let name = match entry.file_name().into_string() {
                    Ok(s) => s,
                    Err(_) => continue,
                };
                if name.starts_with("python") {
                    let py_lib = entry.path();
                    push_if_dir(py_lib.join("site-packages"));
                    push_if_dir(py_lib.join("dist-packages"));
                }
            }
        }
    }
    push_if_dir(prefix.join("Lib").join("site-packages"));
}

fn scan_site_packages_dir(site_dir: &Path, env_info: &mut DetectedPythonEnv) {
    let entries = match fs::read_dir(site_dir) {
        Ok(rd) => rd,
        Err(_) => return,
    };

    for entry in entries.flatten() {
        let raw_name = match entry.file_name().into_string() {
            Ok(s) => s,
            Err(_) => continue,
        };
        match normalize_site_package_token(&raw_name).as_str() {
            "mlx_lm" => env_info.has_mlx = true,
            "torch" => env_info.has_torch = true,
            "vllm" => env_info.has_vllm = true,
            "sglang" => env_info.has_sglang = true,
            "tensorrt_llm" => env_info.has_trtllm = true,
            "unsloth" => env_info.has_unsloth = true,
            "trl" => env_info.has_trl = true,
            _ => {}
        }
    }
}

fn strip_dist_version_suffix(stem: &str) -> &str {
    let bytes = stem.as_bytes();
    for i in 0..bytes.len().saturating_sub(1) {
        if bytes[i] == b'-' && bytes[i + 1].is_ascii_digit() {
            return &stem[..i];
        }
    }
    stem
}

fn normalize_site_package_token(entry_name: &str) -> String {
    let lower = entry_name.to_ascii_lowercase();

    if let Some(stem) = lower
        .strip_suffix(".dist-info")
        .or_else(|| lower.strip_suffix(".egg-info"))
    {
        let pkg = strip_dist_version_suffix(stem);
        return pkg.replace('-', "_");
    }

    if let Some(rest) = lower
        .strip_prefix("__editable__.")
        .and_then(|s| s.strip_suffix(".pth"))
    {
        let pkg = strip_dist_version_suffix(rest)
            .split('.')
            .next()
            .unwrap_or(rest);
        return pkg.replace('-', "_");
    }

    let trimmed = lower
        .strip_suffix(".py")
        .or_else(|| lower.strip_suffix(".egg-link"))
        .unwrap_or(&lower);
    trimmed.replace('-', "_")
}

fn detect_cli_binaries(envs: &[DetectedPythonEnv]) -> HashSet<String> {
    let mut found = HashSet::new();

    for &bin in CLI_BINARIES {
        if let Some(path) = find_binary_on_path(bin) {
            if bin != "swift" || is_ms_swift_binary(&path) {
                found.insert(bin.to_string());
                continue;
            }
        }

        // Also check discovered venv bin directories for Python CLI entry points.
        for py_env in envs {
            if let Some(bin_dir) = Path::new(&py_env.path).parent() {
                let candidate = bin_dir.join(bin);
                if is_executable_file(&candidate)
                    && (bin != "swift" || is_ms_swift_binary(&candidate))
                {
                    found.insert(bin.to_string());
                    break;
                }
            }
        }
    }

    found
}

fn find_binary_on_path(binary: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe_candidate = dir.join(format!("{binary}.exe"));
            if exe_candidate.is_file() {
                return Some(exe_candidate);
            }
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Distinguish Python `ms-swift` CLI from Apple's `/usr/bin/swift` compiler.
fn is_ms_swift_binary(path: &Path) -> bool {
    let mut file = match fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let mut buf = [0u8; 128];
    let n = match file.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return false,
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    let first_line = head.lines().next().unwrap_or("");
    first_line.starts_with("#!") && first_line.to_ascii_lowercase().contains("python")
}

fn compute_capabilities_and_recommendations(
    is_apple_silicon: bool,
    has_nvidia_rtx: bool,
    has_amd_rocm: bool,
    envs: &[DetectedPythonEnv],
    clis: &HashSet<String>,
) -> (Vec<String>, Vec<String>, String, String) {
    let any_mlx = envs.iter().any(|e| e.has_mlx) || clis.contains("mlx_lm.lora");
    let any_unsloth = envs.iter().any(|e| e.has_unsloth);
    let any_trl = envs.iter().any(|e| e.has_trl);
    let any_vllm = envs.iter().any(|e| e.has_vllm) || clis.contains("vllm");
    let any_sglang = envs.iter().any(|e| e.has_sglang);
    let any_trtllm = envs.iter().any(|e| e.has_trtllm)
        || clis.contains("trtllm-build")
        || clis.contains("trtllm-serve");
    let any_llama_cpp = clis.contains("llama-server") || clis.contains("llama-cli");
    let any_ollama = clis.contains("ollama");

    let mut available_train_backends = Vec::new();
    if any_mlx {
        available_train_backends.push("mlx".to_string());
    }
    if any_unsloth {
        available_train_backends.push("unsloth".to_string());
    }
    if any_trl {
        available_train_backends.push("trl".to_string());
    }
    if clis.contains("llamafactory-cli") {
        available_train_backends.push("llama_factory".to_string());
    }
    if clis.contains("axolotl") {
        available_train_backends.push("axolotl".to_string());
    }
    if clis.contains("deepspeed") {
        available_train_backends.push("deepspeed".to_string());
    }
    if clis.contains("swift") {
        available_train_backends.push("ms_swift".to_string());
    }

    let mut available_serve_engines = Vec::new();
    if any_vllm {
        available_serve_engines.push("vllm".to_string());
    }
    if any_sglang {
        available_serve_engines.push("sglang".to_string());
    }
    if any_trtllm {
        available_serve_engines.push("tensorrt_llm".to_string());
    }
    if any_mlx {
        available_serve_engines.push("mlx".to_string());
    }
    if any_llama_cpp {
        available_serve_engines.push("llama_cpp".to_string());
    }
    if any_ollama {
        available_serve_engines.push("ollama".to_string());
    }

    let recommended_train_backend = if is_apple_silicon {
        "mlx".to_string()
    } else if has_nvidia_rtx {
        if any_trl && !any_unsloth {
            "trl".to_string()
        } else {
            "unsloth".to_string()
        }
    } else {
        "trl".to_string()
    };

    let recommended_serve_engine = if has_nvidia_rtx || has_amd_rocm {
        "vllm".to_string()
    } else if is_apple_silicon {
        "mlx".to_string()
    } else {
        "llama_cpp".to_string()
    };

    (
        available_train_backends,
        available_serve_engines,
        recommended_train_backend,
        recommended_serve_engine,
    )
}

/// Recommend a local RAG embedding and reranker tier for the detected hardware.
///
/// Inspects NVIDIA / AMD ROCm VRAM, Apple Silicon unified memory, and CPU-only
/// system RAM to return a bilingual (`notes_en` / `notes_th`) JSON recommendation
/// with `local_hash` always available as an instant offline fallback.
pub fn recommend_rag_embedding_tier(hw: &HardwareInfo) -> serde_json::Value {
    let nvidia_vram_gb: f64 = hw
        .gpus
        .iter()
        .filter(|g| g.vendor.eq_ignore_ascii_case("nvidia"))
        .map(|g| g.vram_gb.max(0.0))
        .sum();
    let amd_vram_gb: f64 = hw
        .gpus
        .iter()
        .filter(|g| g.vendor.eq_ignore_ascii_case("amd"))
        .map(|g| g.vram_gb.max(0.0))
        .sum();
    let discrete_vram_gb = nvidia_vram_gb.max(amd_vram_gb);
    let ram_gb = hw.system_ram_gb.max(0.0);

    let (
        tier,
        primary_model,
        reranker_model,
        recommended_dim,
        estimated_ram_gb,
        notes_en,
        notes_th,
    ) = if nvidia_vram_gb >= 12.0 || amd_vram_gb >= 12.0 {
        let is_nvidia = nvidia_vram_gb >= amd_vram_gb;
        let gpu_label_en = if is_nvidia {
            "NVIDIA GPU"
        } else {
            "AMD ROCm GPU"
        };
        let gpu_label_th = if is_nvidia {
            "การ์ดจอ NVIDIA"
        } else {
            "การ์ดจอ AMD ROCm"
        };
        (
            "gpu_multilingual_large",
            "BAAI/bge-m3",
            Some("BAAI/bge-reranker-v2-m3"),
            1024_usize,
            3.5_f64,
            format!(
                "Detected {gpu_label_en} ({discrete_vram_gb:.1} GB VRAM). Use BAAI/bge-m3 (1024-dim) with BAAI/bge-reranker-v2-m3 for high-accuracy Thai+English Hybrid RAG; local_hash remains available as an instant offline fallback."
            ),
            format!(
                "ตรวจพบ{gpu_label_th} (VRAM {discrete_vram_gb:.1} GB) แนะนำใช้ BAAI/bge-m3 (1024 มิติ) คู่กับ BAAI/bge-reranker-v2-m3 สำหรับ Hybrid RAG ภาษาไทย–อังกฤษความแม่นยำสูง โดยมี local_hash เป็นตัวสำรองออฟไลน์พร้อมใช้งานทันที"
            ),
        )
    } else if hw.is_apple_silicon && ram_gb >= 16.0 {
        (
            "apple_silicon_mlx_embed",
            "BAAI/bge-m3",
            Some("BAAI/bge-reranker-v2-m3"),
            1024_usize,
            3.5_f64,
            format!(
                "Detected Apple Silicon with {ram_gb:.0} GB unified memory. Use BAAI/bge-m3 (1024-dim) and BAAI/bge-reranker-v2-m3 via MLX/Metal for strong Thai+English Hybrid RAG; local_hash remains available as an instant offline fallback."
            ),
            format!(
                "ตรวจพบ Apple Silicon แรมรวม {ram_gb:.0} GB แนะนำใช้ BAAI/bge-m3 (1024 มิติ) ร่วมกับ BAAI/bge-reranker-v2-m3 ผ่าน MLX/Metal สำหรับ Hybrid RAG ไทย–อังกฤษ และมี local_hash เป็นตัวสำรองออฟไลน์ทันที"
            ),
        )
    } else if hw.is_apple_silicon && ram_gb >= 8.0 {
        (
            "apple_silicon_mlx_embed",
            "nomic-ai/nomic-embed-text-v1.5",
            None,
            768_usize,
            0.8_f64,
            format!(
                "Detected Apple Silicon with {ram_gb:.0} GB unified memory. Use compact nomic-ai/nomic-embed-text-v1.5 (768-dim) via MLX/Metal without a heavy cross-encoder reranker to keep memory headroom safe; local_hash is available as an instant fallback."
            ),
            format!(
                "ตรวจพบ Apple Silicon แรมรวม {ram_gb:.0} GB แนะนำใช้โมเดลขนาดกะทัดรัด nomic-ai/nomic-embed-text-v1.5 (768 มิติ) ผ่าน MLX/Metal โดยยังไม่เปิด reranker เพื่อเหลือพื้นที่แรมปลอดภัย และใช้ local_hash สำรองได้ทันที"
            ),
        )
    } else if discrete_vram_gb >= 4.0 {
        let is_nvidia = nvidia_vram_gb >= amd_vram_gb;
        let gpu_label_en = if is_nvidia {
            "compact NVIDIA GPU"
        } else {
            "compact AMD ROCm GPU"
        };
        let gpu_label_th = if is_nvidia {
            "การ์ดจอ NVIDIA ขนาดกะทัดรัด"
        } else {
            "การ์ดจอ AMD ROCm ขนาดกะทัดรัด"
        };
        let allow_reranker = discrete_vram_gb >= 8.0 || ram_gb >= 16.0;
        let reranker = allow_reranker.then_some("BAAI/bge-reranker-v2-m3");
        let est_gb = if allow_reranker { 2.2 } else { 0.8 };
        let (notes_en, notes_th) = if allow_reranker {
            (
                format!(
                    "Detected {gpu_label_en} ({discrete_vram_gb:.1} GB VRAM). Use nomic-ai/nomic-embed-text-v1.5 (768-dim) with optional BAAI/bge-reranker-v2-m3 for responsive local RAG; local_hash remains available as an instant offline fallback."
                ),
                format!(
                    "ตรวจพบ{gpu_label_th} (VRAM {discrete_vram_gb:.1} GB) แนะนำใช้ nomic-ai/nomic-embed-text-v1.5 (768 มิติ) ร่วมกับ BAAI/bge-reranker-v2-m3 สำหรับ RAG ในเครื่องที่ตอบสนองไว และมี local_hash เป็นตัวสำรองออฟไลน์ทันที"
                ),
            )
        } else {
            (
                format!(
                    "Detected {gpu_label_en} ({discrete_vram_gb:.1} GB VRAM). Use compact nomic-ai/nomic-embed-text-v1.5 (768-dim) without a cross-encoder reranker to stay within VRAM limits; local_hash remains available as an instant offline fallback."
                ),
                format!(
                    "ตรวจพบ{gpu_label_th} (VRAM {discrete_vram_gb:.1} GB) แนะนำใช้ nomic-ai/nomic-embed-text-v1.5 (768 มิติ) แบบไม่เปิด reranker เพื่อให้พอดีกับ VRAM และมี local_hash เป็นตัวสำรองออฟไลน์ทันที"
                ),
            )
        };
        (
            "cpu_compact_embed",
            "nomic-ai/nomic-embed-text-v1.5",
            reranker,
            768_usize,
            est_gb,
            notes_en,
            notes_th,
        )
    } else if ram_gb >= 8.0 {
        let allow_reranker = ram_gb >= 16.0;
        let reranker = allow_reranker.then_some("BAAI/bge-reranker-v2-m3");
        let est_gb = if allow_reranker { 2.8 } else { 1.0 };
        let (notes_en, notes_th) = if allow_reranker {
            (
                format!(
                    "CPU-only host with {ram_gb:.0} GB RAM. Use compact nomic-ai/nomic-embed-text-v1.5 (768-dim) with optional BAAI/bge-reranker-v2-m3 for top-K reranking; local_hash remains available as an instant offline fallback."
                ),
                format!(
                    "เครื่องโหมด CPU-only (RAM {ram_gb:.0} GB) แนะนำใช้ nomic-ai/nomic-embed-text-v1.5 (768 มิติ) และเปิด BAAI/bge-reranker-v2-m3 จัดอันดับผลลัพธ์ top-K ได้ โดยมี local_hash เป็นตัวสำรองออฟไลน์ทันที"
                ),
            )
        } else {
            (
                format!(
                    "CPU-only host with {ram_gb:.0} GB RAM. Use compact nomic-ai/nomic-embed-text-v1.5 (768-dim) without a cross-encoder reranker for low-memory RAG; local_hash remains available as an instant offline fallback."
                ),
                format!(
                    "เครื่องโหมด CPU-only (RAM {ram_gb:.0} GB) แนะนำใช้โมเดลขนาดกะทัดรัด nomic-ai/nomic-embed-text-v1.5 (768 มิติ) โดยไม่เปิด reranker เพื่อประหยัดแรม และมี local_hash เป็นตัวสำรองออฟไลน์ทันที"
                ),
            )
        };
        (
            "cpu_compact_embed",
            "nomic-ai/nomic-embed-text-v1.5",
            reranker,
            768_usize,
            est_gb,
            notes_en,
            notes_th,
        )
    } else {
        (
            "offline_rust_local_hash",
            "local_hash",
            None,
            256_usize,
            0.1_f64,
            format!(
                "Low-memory host ({ram_gb:.1} GB RAM, no high-VRAM GPU). Use pure-Rust offline local_hash embeddings (256-dim) paired with BM25 hybrid retrieval for zero-setup instant search."
            ),
            format!(
                "เครื่องหน่วยความจำจำกัด (RAM {ram_gb:.1} GB ไม่มี GPU VRAM สูง) แนะนำใช้ local_hash แบบออฟไลน์ใน Rust ล้วน (256 มิติ) คู่กับ BM25 เพื่อค้นหาได้ทันทีโดยไม่ต้องโหลดโมเดลเพิ่ม"
            ),
        )
    };

    serde_json::json!({
        "tier": tier,
        "primary_model": primary_model,
        "fallback_model": "local_hash",
        "reranker_model": reranker_model,
        "recommended_dim": recommended_dim,
        "estimated_ram_gb": estimated_ram_gb,
        "notes_en": notes_en,
        "notes_th": notes_th,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_parse_nvidia_smi_rtx_4090_5090_3060() {
        let raw = "\
NVIDIA GeForce RTX 4090, 24564, 8.9, 550.54.15
NVIDIA GeForce RTX 5090, 32607, 12.0, 570.86.16
NVIDIA GeForce RTX 3060, 12288, 8.6, 535.183.01
";
        let gpus = parse_nvidia_smi_output(raw);
        assert_eq!(gpus.len(), 3);

        assert_eq!(gpus[0].vendor, "nvidia");
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert!((gpus[0].vram_gb - 24.0).abs() < 0.05);
        assert_eq!(gpus[0].compute_capability.as_deref(), Some("8.9"));
        assert_eq!(gpus[0].driver_or_cuda.as_deref(), Some("550.54.15"));

        assert_eq!(gpus[1].name, "NVIDIA GeForce RTX 5090");
        assert!((gpus[1].vram_gb - 31.8).abs() < 0.05);
        assert_eq!(gpus[1].compute_capability.as_deref(), Some("12.0"));
        assert_eq!(gpus[1].driver_or_cuda.as_deref(), Some("570.86.16"));

        assert_eq!(gpus[2].name, "NVIDIA GeForce RTX 3060");
        assert!((gpus[2].vram_gb - 12.0).abs() < 0.05);
        assert_eq!(gpus[2].compute_capability.as_deref(), Some("8.6"));
        assert_eq!(gpus[2].driver_or_cuda.as_deref(), Some("535.183.01"));
    }

    #[test]
    fn test_parse_nvidia_smi_edge_cases() {
        let err_output = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n";
        assert!(parse_nvidia_smi_output(err_output).is_empty());
        assert!(parse_nvidia_smi_output("   \n\n").is_empty());

        let with_units_and_na = "NVIDIA L40S, 48.0 GiB, 8.9, [N/A]\n";
        let gpus = parse_nvidia_smi_output(with_units_and_na);
        assert_eq!(gpus.len(), 1);
        assert!((gpus[0].vram_gb - 48.0).abs() < 0.05);
        assert_eq!(gpus[0].driver_or_cuda, None);
    }

    #[test]
    fn test_estimate_model_vram_gb() {
        // 7B across quantizations
        let v7_fp16 = estimate_model_vram_gb("Qwen/Qwen2.5-7B-Instruct", "fp16");
        let v7_fp8 = estimate_model_vram_gb("Qwen/Qwen2.5-7B-Instruct", "fp8");
        let v7_awq = estimate_model_vram_gb("Qwen/Qwen2.5-7B-Instruct", "awq");
        let v7_q4 = estimate_model_vram_gb("Qwen/Qwen2.5-7B-Instruct", "q4_k_m");
        assert!(v7_fp16 > v7_fp8 && v7_fp8 > v7_awq);
        assert!((v7_awq - v7_q4).abs() < 0.01);
        assert!((15.0..=17.5).contains(&v7_fp16));
        assert!((5.0..=7.0).contains(&v7_awq));

        // Must parse 7B (not 4bit as 4B!) and auto-infer 4-bit quant
        let v7_mlx_4bit = estimate_model_vram_gb("mlx-community/Qwen2.5-7B-Instruct-4bit", "auto");
        assert!((v7_mlx_4bit - v7_awq).abs() < 0.01);

        // Scaling across common parameter sizes
        let v3 = estimate_model_vram_gb("meta-llama/Llama-3.2-3B-Instruct", "int4");
        let v4 = estimate_model_vram_gb("scb10x/typhoon2.1-gemma3-4b", "int4");
        let v8 = estimate_model_vram_gb("meta-llama/Llama-3.1-8B-Instruct", "int4");
        let v9 = estimate_model_vram_gb("google/gemma-2-9b-it", "int4");
        let v12 = estimate_model_vram_gb("scb10x/typhoon2.1-gemma3-12b", "int4");
        let v14 = estimate_model_vram_gb("Qwen/Qwen2.5-14B-Instruct", "int4");
        let v32 = estimate_model_vram_gb("Qwen/Qwen2.5-32B-Instruct", "gptq");
        let v70 = estimate_model_vram_gb("meta-llama/Llama-3.3-70B-Instruct", "exl2");
        assert!(v3 < v4 && v4 < v7_awq && v7_awq < v8 && v8 < v9 && v9 < v12 && v12 < v14 && v14 < v32 && v32 < v70);

        // 32B int4 should fit comfortably under 24GB RTX 4090
        assert!(v32 <= 24.0);
        // 70B fp16 should exceed 140GB
        assert!(estimate_model_vram_gb("meta-llama/Llama-3.3-70B-Instruct", "bf16") > 140.0);

        // MoE handling: Qwen3-30B-A3B parses total 30B (not active 3B), Mixtral-8x7B parses ~47B
        assert_eq!(parse_model_param_billions("Qwen/Qwen3-30B-A3B"), Some(30.0));
        let mixtral_b = parse_model_param_billions("mistralai/Mixtral-8x7B-Instruct-v0.1").unwrap();
        assert!((45.0..=49.0).contains(&mixtral_b));
    }

    #[test]
    fn test_parse_nvidia_smi_multi_gpu_rtx_5090_4090() {
        let raw = "\
name, memory.total [MiB], compute_cap, driver_version
NVIDIA GeForce RTX 5090, 32607, 12.0, 570.86.16
NVIDIA GeForce RTX 5090, 32607 MiB, 12.0, 570.86.16
NVIDIA GeForce RTX 4090, 24564, 8.9, 570.86.16
";
        let gpus = parse_nvidia_smi_output(raw);
        assert_eq!(gpus.len(), 3);

        assert_eq!(gpus[0].vendor, "nvidia");
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 5090");
        assert!((gpus[0].vram_gb - 31.8).abs() < 0.05);
        assert_eq!(gpus[0].compute_capability.as_deref(), Some("12.0"));
        assert_eq!(gpus[0].driver_or_cuda.as_deref(), Some("570.86.16"));

        assert_eq!(gpus[1].name, "NVIDIA GeForce RTX 5090");
        assert!((gpus[1].vram_gb - 31.8).abs() < 0.05);
        assert_eq!(gpus[1].compute_capability.as_deref(), Some("12.0"));

        assert_eq!(gpus[2].vendor, "nvidia");
        assert_eq!(gpus[2].name, "NVIDIA GeForce RTX 4090");
        assert!((gpus[2].vram_gb - 24.0).abs() < 0.05);
        assert_eq!(gpus[2].compute_capability.as_deref(), Some("8.9"));
        assert_eq!(gpus[2].driver_or_cuda.as_deref(), Some("570.86.16"));

        let total_vram_gb: f64 = gpus.iter().map(|g| g.vram_gb).sum();
        assert!((87.5..=87.7).contains(&total_vram_gb));
    }

    #[test]
    fn test_estimate_model_vram_gb_nvfp4_int4_ov_exl2_4bpw() {
        let model_7b = "Qwen/Qwen2.5-7B-Instruct";
        let v7_int4 = estimate_model_vram_gb(model_7b, "int4");
        let v7_nvfp4 = estimate_model_vram_gb(model_7b, "nvfp4");
        let v7_int4_ov = estimate_model_vram_gb(model_7b, "int4_ov");
        let v7_exl2_4bpw = estimate_model_vram_gb(model_7b, "exl2_4bpw");
        let v7_fp8 = estimate_model_vram_gb(model_7b, "fp8");

        assert!((v7_nvfp4 - 5.6).abs() < 0.01);
        assert!((v7_int4_ov - 5.6).abs() < 0.01);
        assert!((v7_exl2_4bpw - 5.6).abs() < 0.01);
        assert!((v7_nvfp4 - v7_int4).abs() < 0.01);
        assert!(v7_nvfp4 < v7_fp8);

        // Case/hyphen normalization and 32B sizing under 24 GB / 32 GB RTX GPUs
        let model_32b = "Qwen/Qwen2.5-32B-Instruct";
        let v32_nvfp4 = estimate_model_vram_gb(model_32b, "NVFP4");
        let v32_int4_ov = estimate_model_vram_gb(model_32b, "int4-ov");
        let v32_exl2_4bpw = estimate_model_vram_gb(model_32b, "exl2-4bpw");
        let v32_exl2_3bpw = estimate_model_vram_gb(model_32b, "exl2_3bpw");

        assert!((v32_nvfp4 - 22.9).abs() < 0.01);
        assert!((v32_int4_ov - v32_nvfp4).abs() < 0.01);
        assert!((v32_exl2_4bpw - v32_nvfp4).abs() < 0.01);
        assert!(v32_exl2_3bpw < v32_exl2_4bpw);
        assert!(v32_nvfp4 <= 24.0);
    }

    #[test]
    fn test_apple_silicon_and_platform_recommendations() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let hw = detect_hardware(&paths);

        assert!(!hw.os.is_empty());
        assert!(!hw.arch.is_empty());
        assert!(hw.cpu_cores >= 1);
        assert!(hw.system_ram_gb >= 1.0);

        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            assert!(hw.is_apple_silicon);
            let apple_gpu = hw.gpus.iter().find(|g| g.vendor == "apple");
            assert!(apple_gpu.is_some());
            let expected_vram = round1(hw.system_ram_gb * 0.75);
            assert!((apple_gpu.unwrap().vram_gb - expected_vram).abs() < 0.05);
            assert_eq!(hw.recommended_train_backend, "mlx");
            assert_eq!(hw.recommended_serve_engine, "mlx");
        }

        // Pure platform recommendation checks (platform-independent)
        let empty_clis = HashSet::new();
        let (_, _, train_apple, serve_apple) =
            compute_capabilities_and_recommendations(true, false, false, &[], &empty_clis);
        assert_eq!(train_apple, "mlx");
        assert_eq!(serve_apple, "mlx");

        let trl_only_env = vec![DetectedPythonEnv {
            path: "/venv/bin/python3".to_string(),
            label: "venv".to_string(),
            has_mlx: false,
            has_torch: true,
            has_vllm: true,
            has_sglang: false,
            has_trtllm: false,
            has_unsloth: false,
            has_trl: true,
        }];
        let (train_backends, serve_engines, train_rtx, serve_rtx) =
            compute_capabilities_and_recommendations(false, true, false, &trl_only_env, &empty_clis);
        assert_eq!(train_rtx, "trl");
        assert_eq!(serve_rtx, "vllm");
        assert!(train_backends.contains(&"trl".to_string()));
        assert!(serve_engines.contains(&"vllm".to_string()));

        let (_, _, train_rtx_default, serve_rtx_default) =
            compute_capabilities_and_recommendations(false, true, false, &[], &empty_clis);
        assert_eq!(train_rtx_default, "unsloth");
        assert_eq!(serve_rtx_default, "vllm");

        let (_, _, train_rocm, serve_rocm) =
            compute_capabilities_and_recommendations(false, false, true, &[], &empty_clis);
        assert_eq!(train_rocm, "trl");
        assert_eq!(serve_rocm, "vllm");

        let (_, _, train_cpu, serve_cpu) =
            compute_capabilities_and_recommendations(false, false, false, &[], &empty_clis);
        assert_eq!(train_cpu, "trl");
        assert_eq!(serve_cpu, "llama_cpp");
    }

    #[test]
    fn test_probe_python_env_fast_site_packages() {
        let tmp = tempdir().unwrap();
        let venv = tmp.path().join("mlx-venv");
        let bin_dir = venv.join("bin");
        let sp_dir = venv.join("lib").join("python3.12").join("site-packages");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&sp_dir).unwrap();
        fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        let py_bin = bin_dir.join("python3");
        fs::write(&py_bin, "#!/bin/sh\n").unwrap();

        fs::create_dir_all(sp_dir.join("mlx_lm-0.21.0.dist-info")).unwrap();
        fs::create_dir_all(sp_dir.join("torchvision-0.20.0.dist-info")).unwrap();
        fs::create_dir_all(sp_dir.join("vllm")).unwrap();
        fs::create_dir_all(sp_dir.join("sglang-0.4.1.dist-info")).unwrap();
        fs::create_dir_all(sp_dir.join("tensorrt_llm-0.16.0.dist-info")).unwrap();
        fs::create_dir_all(sp_dir.join("unsloth")).unwrap();
        fs::create_dir_all(sp_dir.join("trl-0.15.0.dist-info")).unwrap();

        let probed = probe_python_env(&py_bin, "store:mlx-venv");
        assert!(probed.has_mlx);
        assert!(!probed.has_torch); // torchvision must not trigger has_torch
        assert!(probed.has_vllm);
        assert!(probed.has_sglang);
        assert!(probed.has_trtllm);
        assert!(probed.has_unsloth);
        assert!(probed.has_trl);
    }

    #[test]
    fn test_parse_rocm_smi_and_meminfo() {
        let meminfo = "MemTotal:       65536000 kB\nMemFree:        12345678 kB\n";
        let gb = parse_proc_meminfo_gb(meminfo).unwrap();
        assert!((gb - 62.5).abs() < 0.05);

        let rocm_csv = "\
device,Card series,Card model,VRAM Total Memory (B),VRAM Total Used Memory (B)
card0,AMD Radeon RX 7900 XTX,0x744c,25753026560,1048576
";
        let gpus = parse_rocm_smi_csv(rocm_csv);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vendor, "amd");
        assert_eq!(gpus[0].name, "AMD Radeon RX 7900 XTX");
        assert!((gpus[0].vram_gb - 24.0).abs() < 0.1);
    }

    #[test]
    fn test_classify_gpu_arch_architectures_and_vendors() {
        // Blackwell (RTX 50xx / B100 / B200 / sm >= 10.0)
        assert_eq!(
            classify_gpu_arch("NVIDIA GeForce RTX 5090", Some("12.0")),
            "blackwell"
        );
        assert_eq!(classify_gpu_arch("NVIDIA GeForce RTX 5090", None), "blackwell");
        assert_eq!(classify_gpu_arch("NVIDIA B100", None), "blackwell");
        assert_eq!(classify_gpu_arch("NVIDIA B200", Some("10.0")), "blackwell");
        assert_eq!(classify_gpu_arch("NVIDIA GPU", Some("sm_100")), "blackwell");

        // Hopper (H100 / H200 / sm 9.x)
        assert_eq!(
            classify_gpu_arch("NVIDIA H100 80GB HBM3", Some("9.0")),
            "hopper"
        );
        assert_eq!(classify_gpu_arch("NVIDIA H100 PCIe", None), "hopper");
        assert_eq!(classify_gpu_arch("NVIDIA H200", None), "hopper");
        assert_eq!(classify_gpu_arch("NVIDIA GPU", Some("sm_90")), "hopper");

        // Ada Lovelace (RTX 40xx / L40 / L40S / L4 / sm 8.9)
        assert_eq!(
            classify_gpu_arch("NVIDIA GeForce RTX 4090", Some("8.9")),
            "ada"
        );
        assert_eq!(classify_gpu_arch("NVIDIA GeForce RTX 4090", None), "ada");
        assert_eq!(
            classify_gpu_arch("NVIDIA GeForce RTX 4070", Some("8.9")),
            "ada"
        );
        assert_eq!(
            classify_gpu_arch("NVIDIA GeForce RTX 4070 Ti SUPER", None),
            "ada"
        );
        assert_eq!(classify_gpu_arch("NVIDIA L40S", Some("8.9")), "ada");
        assert_eq!(classify_gpu_arch("NVIDIA L40S", None), "ada");
        assert_eq!(classify_gpu_arch("NVIDIA L4", None), "ada");
        assert_eq!(
            classify_gpu_arch("NVIDIA RTX 5000 Ada Generation", None),
            "ada"
        );

        // Ampere (RTX 30xx / A100 / A10 / sm 8.0 / 8.6)
        assert_eq!(
            classify_gpu_arch("NVIDIA GeForce RTX 3090", Some("8.6")),
            "ampere"
        );
        assert_eq!(classify_gpu_arch("NVIDIA GeForce RTX 3090", None), "ampere");
        assert_eq!(
            classify_gpu_arch("NVIDIA GeForce RTX 3060", Some("8.6")),
            "ampere"
        );
        assert_eq!(classify_gpu_arch("NVIDIA GeForce RTX 3060", None), "ampere");
        assert_eq!(
            classify_gpu_arch("NVIDIA A100-SXM4-80GB", Some("8.0")),
            "ampere"
        );
        assert_eq!(classify_gpu_arch("NVIDIA A10G", None), "ampere");

        // Turing (RTX 20xx / T4 / sm 7.5)
        assert_eq!(
            classify_gpu_arch("NVIDIA GeForce RTX 2080 Ti", Some("7.5")),
            "turing"
        );
        assert_eq!(classify_gpu_arch("Tesla T4", None), "turing");

        // Apple Silicon (M3 / M4)
        assert_eq!(
            classify_gpu_arch("Apple M3 Max Unified GPU", Some("metal")),
            "apple_silicon"
        );
        assert_eq!(classify_gpu_arch("Apple M3", None), "apple_silicon");
        assert_eq!(
            classify_gpu_arch("Apple M4 Max Unified GPU", Some("metal")),
            "apple_silicon"
        );
        assert_eq!(classify_gpu_arch("Apple M4", None), "apple_silicon");
        assert_eq!(classify_gpu_arch("M4 Pro", None), "apple_silicon");

        // AMD ROCm (RX 7900 XTX / Instinct)
        assert_eq!(
            classify_gpu_arch("AMD Radeon RX 7900 XTX", Some("rocm")),
            "rocm"
        );
        assert_eq!(classify_gpu_arch("AMD Radeon RX 7900 XTX", None), "rocm");
        assert_eq!(
            classify_gpu_arch("AMD Instinct MI300X", Some("gfx942")),
            "rocm"
        );

        // Intel & unknown
        assert_eq!(classify_gpu_arch("Intel Arc A770", None), "intel");
        assert_eq!(
            classify_gpu_arch("Intel Data Center GPU Max 1550", None),
            "intel"
        );
        assert_eq!(classify_gpu_arch("Generic Virtual GPU", None), "unknown");
        assert_eq!(classify_gpu_arch("", None), "unknown");
    }

    #[test]
    fn test_supports_native_fp8() {
        // Supported: Blackwell, Hopper, Ada Lovelace
        assert!(supports_native_fp8("NVIDIA GeForce RTX 5090", Some("12.0")));
        assert!(supports_native_fp8("NVIDIA GeForce RTX 5090", None));
        assert!(supports_native_fp8("NVIDIA B200", Some("10.0")));
        assert!(supports_native_fp8("NVIDIA H100 80GB HBM3", Some("9.0")));
        assert!(supports_native_fp8("NVIDIA H100", None));
        assert!(supports_native_fp8("NVIDIA GeForce RTX 4090", Some("8.9")));
        assert!(supports_native_fp8("NVIDIA GeForce RTX 4070", None));
        assert!(supports_native_fp8("NVIDIA L40S", Some("8.9")));
        assert!(supports_native_fp8("NVIDIA L40S", None));

        // Unsupported: Ampere, Turing, Apple Silicon, AMD ROCm, Intel, unknown
        assert!(!supports_native_fp8("NVIDIA GeForce RTX 3090", Some("8.6")));
        assert!(!supports_native_fp8("NVIDIA GeForce RTX 3060", Some("8.6")));
        assert!(!supports_native_fp8("NVIDIA A100-SXM4-80GB", Some("8.0")));
        assert!(!supports_native_fp8("Tesla T4", Some("7.5")));
        assert!(!supports_native_fp8(
            "Apple M3 Max Unified GPU",
            Some("metal")
        ));
        assert!(!supports_native_fp8("Apple M4", None));
        assert!(!supports_native_fp8(
            "AMD Radeon RX 7900 XTX",
            Some("rocm")
        ));
        assert!(!supports_native_fp8("Intel Arc A770", None));
        assert!(!supports_native_fp8("Generic Virtual GPU", None));
    }

    fn mock_hw(
        system_ram_gb: f64,
        is_apple_silicon: bool,
        has_nvidia_rtx: bool,
        has_amd_rocm: bool,
        gpus: Vec<GpuDeviceInfo>,
    ) -> HardwareInfo {
        HardwareInfo {
            os: if is_apple_silicon { "macos" } else { "linux" }.to_string(),
            arch: if is_apple_silicon { "aarch64" } else { "x86_64" }.to_string(),
            cpu_cores: 8,
            system_ram_gb,
            is_apple_silicon,
            has_nvidia_rtx,
            has_amd_rocm,
            gpus,
            detected_python_envs: Vec::new(),
            available_train_backends: Vec::new(),
            available_serve_engines: Vec::new(),
            recommended_train_backend: "trl".to_string(),
            recommended_serve_engine: "llama_cpp".to_string(),
        }
    }

    fn assert_bilingual_notes(rec: &serde_json::Value) {
        let en = rec["notes_en"].as_str().unwrap_or("");
        let th = rec["notes_th"].as_str().unwrap_or("");
        assert!(!en.is_empty(), "notes_en must not be empty");
        assert!(!th.is_empty(), "notes_th must not be empty");
        assert!(
            th.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)),
            "notes_th must contain Thai script: {th}"
        );
        assert_eq!(rec["fallback_model"].as_str(), Some("local_hash"));
    }

    #[test]
    fn test_recommend_rag_embedding_tier_nvidia_rtx_and_datacenter() {
        let rtx_3060 = mock_hw(
            32.0,
            false,
            true,
            false,
            vec![GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA GeForce RTX 3060".to_string(),
                vram_gb: 12.0,
                compute_capability: Some("8.6".to_string()),
                driver_or_cuda: Some("550.54".to_string()),
            }],
        );
        let rec = recommend_rag_embedding_tier(&rtx_3060);
        assert_eq!(rec["tier"].as_str(), Some("gpu_multilingual_large"));
        assert_eq!(rec["primary_model"].as_str(), Some("BAAI/bge-m3"));
        assert_eq!(
            rec["reranker_model"].as_str(),
            Some("BAAI/bge-reranker-v2-m3")
        );
        assert_eq!(rec["recommended_dim"].as_u64(), Some(1024));
        assert!((rec["estimated_ram_gb"].as_f64().unwrap() - 3.5).abs() < 0.01);
        assert!(rec["notes_en"].as_str().unwrap().contains("NVIDIA"));
        assert_bilingual_notes(&rec);

        let h100 = mock_hw(
            256.0,
            false,
            true,
            false,
            vec![GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA H100 80GB HBM3".to_string(),
                vram_gb: 80.0,
                compute_capability: Some("9.0".to_string()),
                driver_or_cuda: Some("550.54".to_string()),
            }],
        );
        let rec_h100 = recommend_rag_embedding_tier(&h100);
        assert_eq!(rec_h100["tier"].as_str(), Some("gpu_multilingual_large"));
        assert_eq!(rec_h100["primary_model"].as_str(), Some("BAAI/bge-m3"));
        assert_eq!(
            rec_h100["reranker_model"].as_str(),
            Some("BAAI/bge-reranker-v2-m3")
        );
        assert_bilingual_notes(&rec_h100);
    }

    #[test]
    fn test_recommend_rag_embedding_tier_amd_rocm() {
        let rocm_large = mock_hw(
            64.0,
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
        );
        let rec = recommend_rag_embedding_tier(&rocm_large);
        assert_eq!(rec["tier"].as_str(), Some("gpu_multilingual_large"));
        assert_eq!(rec["primary_model"].as_str(), Some("BAAI/bge-m3"));
        assert_eq!(
            rec["reranker_model"].as_str(),
            Some("BAAI/bge-reranker-v2-m3")
        );
        assert_eq!(rec["recommended_dim"].as_u64(), Some(1024));
        assert!(rec["notes_en"].as_str().unwrap().contains("ROCm"));
        assert_bilingual_notes(&rec);

        let rocm_compact = mock_hw(
            8.0,
            false,
            false,
            true,
            vec![GpuDeviceInfo {
                vendor: "amd".to_string(),
                name: "AMD Radeon RX 6600".to_string(),
                vram_gb: 6.0,
                compute_capability: Some("rocm".to_string()),
                driver_or_cuda: Some("ROCm".to_string()),
            }],
        );
        let rec_small = recommend_rag_embedding_tier(&rocm_compact);
        assert_eq!(rec_small["tier"].as_str(), Some("cpu_compact_embed"));
        assert_eq!(
            rec_small["primary_model"].as_str(),
            Some("nomic-ai/nomic-embed-text-v1.5")
        );
        assert!(rec_small["reranker_model"].is_null());
        assert_eq!(rec_small["recommended_dim"].as_u64(), Some(768));
        assert_bilingual_notes(&rec_small);
    }

    #[test]
    fn test_recommend_rag_embedding_tier_apple_silicon() {
        let m4_32gb = mock_hw(
            32.0,
            true,
            false,
            false,
            vec![GpuDeviceInfo {
                vendor: "apple".to_string(),
                name: "Apple M4 Pro Unified GPU".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("metal".to_string()),
                driver_or_cuda: Some("Apple Metal / Unified Memory".to_string()),
            }],
        );
        let rec_32 = recommend_rag_embedding_tier(&m4_32gb);
        assert_eq!(rec_32["tier"].as_str(), Some("apple_silicon_mlx_embed"));
        assert_eq!(rec_32["primary_model"].as_str(), Some("BAAI/bge-m3"));
        assert_eq!(
            rec_32["reranker_model"].as_str(),
            Some("BAAI/bge-reranker-v2-m3")
        );
        assert_eq!(rec_32["recommended_dim"].as_u64(), Some(1024));
        assert!((rec_32["estimated_ram_gb"].as_f64().unwrap() - 3.5).abs() < 0.01);
        assert_bilingual_notes(&rec_32);

        let m2_8gb = mock_hw(
            8.0,
            true,
            false,
            false,
            vec![GpuDeviceInfo {
                vendor: "apple".to_string(),
                name: "Apple M2 Unified GPU".to_string(),
                vram_gb: 6.0,
                compute_capability: Some("metal".to_string()),
                driver_or_cuda: Some("Apple Metal / Unified Memory".to_string()),
            }],
        );
        let rec_8 = recommend_rag_embedding_tier(&m2_8gb);
        assert_eq!(rec_8["tier"].as_str(), Some("apple_silicon_mlx_embed"));
        assert_eq!(
            rec_8["primary_model"].as_str(),
            Some("nomic-ai/nomic-embed-text-v1.5")
        );
        assert!(rec_8["reranker_model"].is_null());
        assert_eq!(rec_8["recommended_dim"].as_u64(), Some(768));
        assert!((rec_8["estimated_ram_gb"].as_f64().unwrap() - 0.8).abs() < 0.01);
        assert_bilingual_notes(&rec_8);
    }

    #[test]
    fn test_recommend_rag_embedding_tier_compact_gpu_and_cpu_only() {
        let rtx_4060_8gb = mock_hw(
            16.0,
            false,
            true,
            false,
            vec![GpuDeviceInfo {
                vendor: "nvidia".to_string(),
                name: "NVIDIA GeForce RTX 4060".to_string(),
                vram_gb: 8.0,
                compute_capability: Some("8.9".to_string()),
                driver_or_cuda: Some("550.54".to_string()),
            }],
        );
        let rec_4060 = recommend_rag_embedding_tier(&rtx_4060_8gb);
        assert_eq!(rec_4060["tier"].as_str(), Some("cpu_compact_embed"));
        assert_eq!(
            rec_4060["primary_model"].as_str(),
            Some("nomic-ai/nomic-embed-text-v1.5")
        );
        assert_eq!(
            rec_4060["reranker_model"].as_str(),
            Some("BAAI/bge-reranker-v2-m3")
        );
        assert_eq!(rec_4060["recommended_dim"].as_u64(), Some(768));
        assert_bilingual_notes(&rec_4060);

        let cpu_16gb = mock_hw(16.0, false, false, false, Vec::new());
        let rec_cpu16 = recommend_rag_embedding_tier(&cpu_16gb);
        assert_eq!(rec_cpu16["tier"].as_str(), Some("cpu_compact_embed"));
        assert_eq!(
            rec_cpu16["primary_model"].as_str(),
            Some("nomic-ai/nomic-embed-text-v1.5")
        );
        assert_eq!(
            rec_cpu16["reranker_model"].as_str(),
            Some("BAAI/bge-reranker-v2-m3")
        );
        assert_eq!(rec_cpu16["recommended_dim"].as_u64(), Some(768));
        assert_bilingual_notes(&rec_cpu16);

        let cpu_8gb = mock_hw(8.0, false, false, false, Vec::new());
        let rec_cpu8 = recommend_rag_embedding_tier(&cpu_8gb);
        assert_eq!(rec_cpu8["tier"].as_str(), Some("cpu_compact_embed"));
        assert_eq!(
            rec_cpu8["primary_model"].as_str(),
            Some("nomic-ai/nomic-embed-text-v1.5")
        );
        assert!(rec_cpu8["reranker_model"].is_null());
        assert_eq!(rec_cpu8["recommended_dim"].as_u64(), Some(768));
        assert!((rec_cpu8["estimated_ram_gb"].as_f64().unwrap() - 1.0).abs() < 0.01);
        assert_bilingual_notes(&rec_cpu8);
    }

    #[test]
    fn test_recommend_rag_embedding_tier_offline_local_hash() {
        let low_ram_cpu = mock_hw(4.0, false, false, false, Vec::new());
        let rec = recommend_rag_embedding_tier(&low_ram_cpu);
        assert_eq!(rec["tier"].as_str(), Some("offline_rust_local_hash"));
        assert_eq!(rec["primary_model"].as_str(), Some("local_hash"));
        assert!(rec["reranker_model"].is_null());
        assert_eq!(rec["recommended_dim"].as_u64(), Some(256));
        assert!((rec["estimated_ram_gb"].as_f64().unwrap() - 0.1).abs() < 0.01);
        assert_bilingual_notes(&rec);

        let low_ram_apple = mock_hw(4.0, true, false, false, Vec::new());
        let rec_apple = recommend_rag_embedding_tier(&low_ram_apple);
        assert_eq!(rec_apple["tier"].as_str(), Some("offline_rust_local_hash"));
        assert_eq!(rec_apple["primary_model"].as_str(), Some("local_hash"));
        assert!(rec_apple["reranker_model"].is_null());
        assert_eq!(rec_apple["recommended_dim"].as_u64(), Some(256));
        assert_bilingual_notes(&rec_apple);
    }
}
