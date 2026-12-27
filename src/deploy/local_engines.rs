use crate::hardware::estimate_model_vram_gb;
use crate::types::{DeployArtifactPlan, DeployConfig, DeployEngine, HardwareInfo};
use std::collections::BTreeMap;

const DEFAULT_MODEL_PATH: &str = "Qwen/Qwen2.5-7B-Instruct";
const DEFAULT_SERVED_NAME: &str = "panyaforge-model";
const DEFAULT_MAX_MODEL_LEN: u32 = 8192;

// ---------------------------------------------------------------------------
// 1. Apple Silicon MLX-LM Planner
// ---------------------------------------------------------------------------

pub fn build_mlx_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let model = effective_model_path(cfg);
    let served_name = effective_served_name(cfg, model);
    let slug = sanitize_slug(served_name);
    let host = effective_host(cfg);
    let port = effective_port(cfg, 8080);
    let max_len = effective_max_len(cfg);
    let adapter = effective_adapter(cfg);

    let q_bits = resolve_mlx_q_bits(&cfg.quantization);
    let quant_hint = match q_bits {
        Some(8) => "8bit",
        Some(6) => "6bit",
        Some(3) => "3bit",
        Some(_) => "4bit",
        None => "fp16",
    };

    let fused_dir = format!("./artifacts/mlx/{slug}-fused");
    let quant_dir = match q_bits {
        Some(bits) => format!("./artifacts/mlx/{slug}-{bits}bit"),
        None => format!("./artifacts/mlx/{slug}-fp16"),
    };

    let mut quantize_commands = Vec::new();
    let convert_source = if let Some(adapter_path) = adapter {
        quantize_commands.push(format!(
            "python3 -m mlx_lm fuse --model {} --adapter-path {} --save-path {}",
            shell_quote(model),
            shell_quote(adapter_path),
            shell_quote(&fused_dir),
        ));
        fused_dir.as_str()
    } else {
        model
    };

    if let Some(bits) = q_bits {
        quantize_commands.push(format!(
            "python3 -m mlx_lm convert --hf-path {} --mlx-path {} -q --q-bits {bits} --q-group-size 64",
            shell_quote(convert_source),
            shell_quote(&quant_dir),
        ));
    } else {
        quantize_commands.push(format!(
            "python3 -m mlx_lm convert --hf-path {} --mlx-path {} --dtype float16",
            shell_quote(convert_source),
            shell_quote(&quant_dir),
        ));
    }

    // Hot-load LoRA adapters directly on mlx_lm server when enable_lora is true;
    // otherwise serve the fused + quantized MLX artifact directly.
    let serve_command = match (adapter, cfg.enable_lora) {
        (Some(adapter_path), true) => format!(
            "python3 -m mlx_lm server --model {} --adapter-path {} --host {} --port {} --max-tokens {} --log-level INFO",
            shell_quote(model),
            shell_quote(adapter_path),
            shell_quote(host),
            port,
            max_len,
        ),
        _ => format!(
            "python3 -m mlx_lm server --model {} --host {} --port {} --max-tokens {} --log-level INFO",
            shell_quote(&quant_dir),
            shell_quote(host),
            port,
            max_len,
        ),
    };

    let detected_mlx_py = hw
        .detected_python_envs
        .iter()
        .find(|e| e.has_mlx)
        .map(|e| e.path.as_str())
        .unwrap_or("python3");

    let target_hardware = if hw.is_apple_silicon {
        if let Some(gpu) = hw.gpus.iter().find(|g| g.vendor == "apple") {
            format!(
                "{} ({:.0} GB Unified RAM · ~{:.1} GB GPU budget)",
                gpu.name, hw.system_ram_gb, gpu.vram_gb
            )
        } else {
            format!(
                "Apple Silicon ({:.0} GB Unified Memory · Metal)",
                hw.system_ram_gb
            )
        }
    } else {
        "Apple Silicon (M1/M2/M3/M4 · Unified Memory · macOS arm64)".to_string()
    };

    let estimated_vram_gb = estimate_model_vram_gb(model, quant_hint);
    let openai_endpoint = openai_base_url(host, port, "/v1");

    let mut config_files = BTreeMap::new();
    let mlx_cfg_json = serde_json::to_string_pretty(&serde_json::json!({
        "engine": "mlx",
        "model": model,
        "quantized_model_dir": quant_dir,
        "fused_model_dir": adapter.map(|_| &fused_dir),
        "adapter_path": adapter,
        "hot_load_adapter": adapter.is_some() && cfg.enable_lora,
        "q_bits": q_bits,
        "q_group_size": 64,
        "host": host,
        "port": port,
        "max_tokens": max_len,
        "log_level": "INFO",
        "openai_endpoint": openai_endpoint,
        "recommended_python": detected_mlx_py,
    }))
    .unwrap_or_default();
    config_files.insert("mlx_server_config.json".to_string(), mlx_cfg_json);

    let lora_hotload_docs = if let Some(adapter_path) = adapter {
        format!(
            "# LoRA adapter hot-loading (mlx_lm.lora):\n\
             #   Active adapter: {adapter_q}\n\
             #   Hot-load without re-fusing: \"$PYTHON_BIN\" -m mlx_lm server --model {model_q} --adapter-path {adapter_q} --host {host_q} --port {port} --max-tokens {max_len} --log-level INFO\n\
             #   Train/update adapter: \"$PYTHON_BIN\" -m mlx_lm.lora --model {model_q} --train --data ./data --adapter-path {adapter_q}",
            adapter_q = shell_quote(adapter_path),
            model_q = shell_quote(model),
            host_q = shell_quote(host),
        )
    } else {
        format!(
            "# LoRA adapter hot-loading (mlx_lm.lora):\n\
             #   Train an adapter: \"$PYTHON_BIN\" -m mlx_lm.lora --model {model_q} --train --data ./data --adapter-path ./adapters/lora\n\
             #   Hot-load at serve time (no re-fuse needed): add `--adapter-path ./adapters/lora` to `mlx_lm server`",
            model_q = shell_quote(model),
        )
    };

    let safe_quant_hint = sanitize_single_line(quant_hint);
    let safe_endpoint = sanitize_single_line(&openai_endpoint);
    let serve_script = format!(
        "#!/usr/bin/env bash\n\
         # Generated by PanyaForge — Apple Silicon MLX-LM Server ({safe_quant_hint}, Metal Unified Memory)\n\
         set -euo pipefail\n\
         DEFAULT_PYTHON={py}\n\
         PYTHON_BIN=\"${{MLX_PYTHON:-${{DEFAULT_PYTHON}}}}\"\n\
         \n\
         # Optional offline fuse & quantize steps:\n\
         {quant_comments}\n\
         \n\
         {lora_hotload_docs}\n\
         \n\
         # Launch OpenAI-compatible MLX-LM server ({endpoint}) with --max-tokens {max_len} --log-level INFO\n\
         exec \"$PYTHON_BIN\" {server_args}\n",
        py = shell_quote(detected_mlx_py),
        quant_comments = quantize_commands
            .iter()
            .map(|c| format!("# {}", sanitize_single_line(c)))
            .collect::<Vec<_>>()
            .join("\n"),
        endpoint = safe_endpoint,
        server_args = serve_command
            .strip_prefix("python3 ")
            .unwrap_or(&serve_command),
    );
    config_files.insert("serve_mlx.sh".to_string(), serve_script);

    let mut notes_en = vec![
        format!(
            "Apple Silicon MLX-LM runs natively on Metal Unified Memory ({quant_hint}, est. {estimated_vram_gb:.1} GB — leave headroom for macOS and KV cache)."
        ),
        "Use `python3 -m mlx_lm fuse` + `convert -q --q-bits 4` (or 8) for peak tok/s, or keep `--adapter-path` for instant LoRA hot-loading without re-fusing.".to_string(),
        format!(
            "OpenAI-compatible endpoint ready at {openai_endpoint}/chat/completions (works with Cursor, Continue, Open WebUI, and OpenAI SDK)."
        ),
    ];
    let mut notes_th = vec![
        format!(
            "MLX-LM รันแบบเนทีฟบน Apple Silicon ผ่าน Metal และ Unified Memory โดยแชร์หน่วยความจำระหว่าง CPU/GPU แบบไม่ต้องคัดลอกข้อมูล ({quant_hint}, ประมาณการใช้หน่วยความจำ ~{estimated_vram_gb:.1} GB — ควรเผื่อพื้นที่ไว้สำหรับ macOS และ KV cache)"
        ),
        "หากต้องการความเร็ว (tok/s) สูงสุด ให้รวม LoRA ด้วย `python3 -m mlx_lm fuse` แล้วแปลงเป็นควอนไทซ์ด้วย `convert -q --q-bits 4` (หรือ 8) หรือคง `--adapter-path` ไว้เพื่อโหลด LoRA แบบ hot-load ได้ทันทีโดยไม่ต้อง fuse ใหม่".to_string(),
        format!(
            "พร้อมใช้งาน OpenAI-compatible API ที่ {openai_endpoint}/chat/completions เชื่อมต่อกับ Cursor, Continue, Open WebUI และ OpenAI SDK ได้ทันที"
        ),
    ];

    if hw.detected_python_envs.iter().any(|e| e.has_mlx) {
        notes_en.push(format!("Detected MLX Python environment: {detected_mlx_py}"));
        notes_th.push(format!(
            "ตรวจพบ Python environment ที่ติดตั้ง MLX ไว้แล้ว: {detected_mlx_py}"
        ));
    }

    if !hw.is_apple_silicon {
        notes_en.push(
            "Warning: current host is not Apple Silicon (macOS arm64). Transfer these artifacts to an M-series Mac to run MLX.".to_string(),
        );
        notes_th.push(
            "คำเตือน: เครื่องนี้ไม่ใช่ Apple Silicon (macOS arm64) กรุณาย้ายชุดไฟล์และคำสั่งนี้ไปรันบน Mac ตระกูล M1/M2/M3/M4".to_string(),
        );
    } else {
        let unified_budget = hw.system_ram_gb * 0.75;
        if unified_budget > 0.0 && estimated_vram_gb > unified_budget {
            notes_en.push(format!(
                "Warning: estimated {estimated_vram_gb:.1} GB exceeds typical 75% Metal budget ({unified_budget:.1} GB). Switch to 4-bit or a smaller model."
            ));
            notes_th.push(format!(
                "คำเตือน: โมเดลใช้หน่วยความจำราว {estimated_vram_gb:.1} GB ซึ่งเกินโควตา Metal ปกติ 75% ของ Unified Memory ({unified_budget:.1} GB) แนะนำให้เปลี่ยนเป็น 4-bit ลดความยาวบริบท หรือเลือกโมเดลขนาดเล็กลง"
            ));
        }
    }

    DeployArtifactPlan {
        engine: DeployEngine::Mlx.as_str().to_string(),
        title: "Apple Silicon MLX-LM Server (Metal Unified Memory)".to_string(),
        target_hardware,
        estimated_vram_gb,
        quantize_commands,
        serve_command,
        docker_command: None,
        openai_endpoint,
        config_files,
        saved_dir: None,
        notes_en,
        notes_th,
    }
}

// ---------------------------------------------------------------------------
// 2. llama.cpp GGUF Planner (Universal CPU / Metal / CUDA / ROCm / Vulkan)
// ---------------------------------------------------------------------------

pub fn build_llamacpp_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let model = effective_model_path(cfg);
    let served_name = effective_served_name(cfg, model);
    let slug = sanitize_slug(served_name);
    let host = effective_host(cfg);
    let port = effective_port(cfg, 8080);
    let max_len = effective_max_len(cfg);
    let adapter = effective_adapter(cfg);

    let gguf_quant = resolve_gguf_quant(&cfg.quantization);
    let gguf_quant_lower = gguf_quant.to_ascii_lowercase();
    let f16_gguf = format!("./artifacts/gguf/{slug}-f16.gguf");
    let final_gguf = if model.to_ascii_lowercase().ends_with(".gguf") {
        model.to_string()
    } else if gguf_quant == "F16" {
        f16_gguf.clone()
    } else {
        format!("./artifacts/gguf/{slug}-{gguf_quant_lower}.gguf")
    };
    let lora_gguf = format!("./artifacts/gguf/{slug}-lora.gguf");

    let mut quantize_commands = Vec::new();
    if !model.to_ascii_lowercase().ends_with(".gguf") {
        quantize_commands.push(format!(
            "python3 convert_hf_to_gguf.py {} --outfile {} --outtype f16",
            shell_quote(model),
            shell_quote(&f16_gguf),
        ));
        if gguf_quant != "F16" {
            quantize_commands.push(format!(
                "llama-quantize {} {} {gguf_quant}",
                shell_quote(&f16_gguf),
                shell_quote(&final_gguf),
            ));
        }
    }
    if let Some(adapter_path) = adapter {
        quantize_commands.push(format!(
            "python3 convert_lora_to_gguf.py {} --base {} --outfile {} --outtype f16",
            shell_quote(adapter_path),
            shell_quote(model),
            shell_quote(&lora_gguf),
        ));
    }

    let profile = cfg.gpu_profile.trim().to_ascii_lowercase();
    let cpu_only = profile == "cpu";
    let ngl: u32 = if cpu_only { 0 } else { 99 };
    let threads = hw.cpu_cores.clamp(1, 16);

    let estimated_vram_gb = estimate_model_vram_gb(model, &gguf_quant_lower);
    let available_mem_gb = resolve_llamacpp_memory_gb(&profile, hw, cpu_only);
    let is_quantized_gguf = gguf_quant != "F16";
    let is_constrained_mem = available_mem_gb <= 24.0
        || estimated_vram_gb >= available_mem_gb * 0.50
        || (available_mem_gb <= 36.0 && max_len >= 16384);
    let use_kv_cache_quant = is_quantized_gguf && is_constrained_mem;
    // llama.cpp requires --flash-attn on whenever -ctv quantization is enabled, and GPU offload benefits from it.
    let use_flash_attn = !cpu_only || use_kv_cache_quant;

    let mut serve_parts = vec![
        format!("llama-server -m {}", shell_quote(&final_gguf)),
        format!("--alias {}", shell_quote(served_name)),
        format!("--host {}", shell_quote(host)),
        format!("--port {port}"),
        format!("-c {max_len}"),
        format!("-ngl {ngl}"),
        format!("-t {threads}"),
    ];
    if use_flash_attn {
        serve_parts.push("--flash-attn on".to_string());
    }
    if use_kv_cache_quant {
        serve_parts.push("-ctk q8_0".to_string());
        serve_parts.push("-ctv q8_0".to_string());
    }
    serve_parts.push("--metrics".to_string());
    if adapter.is_some() {
        serve_parts.push(format!("--lora {}", shell_quote(&lora_gguf)));
    }
    if cfg.enable_tool_calling {
        serve_parts.push("--jinja".to_string());
    }
    if cfg.enable_prefix_caching {
        serve_parts.push("--cache-reuse 256".to_string());
    }
    let serve_command = serve_parts.join(" ");

    let (target_hardware, docker_image, docker_gpu_flag) = if cpu_only {
        (
            format!("Universal CPU ({} cores · AVX2 / AVX-512 / NEON)", hw.cpu_cores),
            "ghcr.io/ggml-org/llama.cpp:server",
            "",
        )
    } else if hw.has_nvidia_rtx || is_nvidia_profile(&profile) {
        (
            describe_nvidia_target(&profile, hw, "NVIDIA CUDA GPU Offload (-ngl 99)"),
            "ghcr.io/ggml-org/llama.cpp:server-cuda",
            "--gpus all ",
        )
    } else if hw.is_apple_silicon || profile == "apple_silicon" {
        (
            format!(
                "Apple Silicon Metal GPU Offload ({:.0} GB Unified RAM · -ngl 99)",
                hw.system_ram_gb
            ),
            "ghcr.io/ggml-org/llama.cpp:server",
            "",
        )
    } else if hw.has_amd_rocm || profile == "rocm" {
        (
            "AMD ROCm / Vulkan GPU Offload (-ngl 99)".to_string(),
            "ghcr.io/ggml-org/llama.cpp:server",
            "--device=/dev/kfd --device=/dev/dri ",
        )
    } else {
        (
            "Universal CPU / Metal / CUDA / ROCm / Vulkan (GGUF · -ngl 99)".to_string(),
            "ghcr.io/ggml-org/llama.cpp:server",
            "",
        )
    };

    let gguf_file_name = final_gguf
        .rsplit('/')
        .next()
        .unwrap_or("model.gguf");
    let docker_model_path = shell_quote(&format!("/models/{gguf_file_name}"));
    let mut docker_extra = Vec::new();
    if use_flash_attn {
        docker_extra.push("--flash-attn on");
    }
    if use_kv_cache_quant {
        docker_extra.push("-ctk q8_0 -ctv q8_0");
    }
    docker_extra.push("--metrics");
    let docker_extra_flags = docker_extra.join(" ");
    let docker_command = Some(format!(
        "docker run --rm {docker_gpu_flag}-p {port}:{port} -v \"$(pwd)/artifacts/gguf:/models\" {docker_image} -m {docker_model_path} --host 0.0.0.0 --port {port} -c {max_len} -ngl {ngl} {docker_extra_flags}"
    ));

    let openai_endpoint = openai_base_url(host, port, "/v1");

    let safe_openai_endpoint = sanitize_single_line(&openai_endpoint);
    let safe_model_label = sanitize_single_line(model);

    let mut config_files = BTreeMap::new();
    let run_script = format!(
        "#!/usr/bin/env bash\n\
         # Generated by PanyaForge — llama.cpp GGUF Server ({gguf_quant}, -c {max_len}, -ngl {ngl})\n\
         set -euo pipefail\n\
         mkdir -p ./artifacts/gguf\n\
         \n\
         # 1. Convert & quantize to GGUF ({gguf_quant})\n\
         {quant_block}\n\
         \n\
         # 2. Start llama-server OpenAI-compatible API ({safe_openai_endpoint})\n\
         exec {serve_command}\n",
        quant_block = if quantize_commands.is_empty() {
            "# Model is already in GGUF format".to_string()
        } else {
            quantize_commands.join("\n")
        },
    );
    config_files.insert("run_llamacpp.sh".to_string(), run_script);

    let quant_matrix = format!(
        "# Generated by PanyaForge — Recommended llama-quantize profiles for {safe_model_label}\n\
         # Q4_K_M : Best size/speed balance (~{q4:.1} GB est.) — default for 8-16 GB devices\n\
         # Q5_K_M : Higher Thai & coding fidelity (~{q5:.1} GB est.) — recommended when VRAM allows\n\
         # Q8_0   : Near-lossless 8-bit (~{q8:.1} GB est.) — best quality for 24+ GB RAM/VRAM\n",
        q4 = estimate_model_vram_gb(model, "q4_k_m"),
        q5 = estimate_model_vram_gb(model, "q5_k_m"),
        q8 = estimate_model_vram_gb(model, "q8_0"),
    );
    config_files.insert("gguf_quant_guide.txt".to_string(), quant_matrix);

    let offload_note_en = if cpu_only {
        format!(
            "CPU-only mode uses `-c {max_len} -ngl 0 -t {threads}`; increase `-ngl` to offload layers whenever a GPU is available."
        )
    } else {
        format!(
            "Server uses `-c {max_len} -ngl {ngl}` to offload all layers to GPU; lower `-ngl` for a hybrid GPU+CPU split when VRAM is tight."
        )
    };
    let offload_note_th = if cpu_only {
        format!(
            "โหมด CPU ล้วนใช้ `-c {max_len} -ngl 0 -t {threads}` หากภายหลังมี GPU สามารถเพิ่มค่า `-ngl` เพื่อออฟโหลดเลเยอร์บางส่วนหรือทั้งหมดไปยัง GPU ได้"
        )
    } else {
        format!(
            "เซิร์ฟเวอร์ใช้ `-c {max_len} -ngl {ngl}` เพื่อออฟโหลดทุกเลเยอร์ไปยัง GPU สามารถลดค่า `-ngl` ลงได้หากต้องการแบ่งรันแบบผสม (hybrid GPU+CPU) เมื่อ VRAM ไม่พอ"
        )
    };

    let mut notes_en = vec![
        format!(
            "Universal GGUF deployment ({gguf_quant}, est. {estimated_vram_gb:.1} GB) runs across CPU, Apple Metal, NVIDIA CUDA, AMD ROCm, and Vulkan."
        ),
        "Quantization choices: Q4_K_M (balanced), Q5_K_M (better Thai/code accuracy), Q8_0 (near-lossless).".to_string(),
        offload_note_en,
    ];
    let mut notes_th = vec![
        format!(
            "ไฟล์ GGUF แบบข้ามแพลตฟอร์ม ({gguf_quant}, ใช้หน่วยความจำราว {estimated_vram_gb:.1} GB) รันได้ทั้ง CPU, Apple Silicon Metal, NVIDIA CUDA, AMD ROCm และ Vulkan"
        ),
        "ระดับ Quantization ที่แนะนำ: Q4_K_M (สมดุลขนาดและความเร็ว เหมาะกับ 8–16 GB), Q5_K_M (ภาษาไทยและโค้ดแม่นยำขึ้น), Q8_0 (คุณภาพใกล้เคียงต้นฉบับสำหรับเครื่องที่มีหน่วยความจำ 24 GB ขึ้นไป)".to_string(),
        offload_note_th,
    ];

    if use_kv_cache_quant {
        notes_en.push(
            "Enabled `--flash-attn on -ctk q8_0 -ctv q8_0` to halve KV-cache memory on constrained VRAM/RAM, plus `--metrics` for live Prometheus telemetry.".to_string(),
        );
        notes_th.push(
            "เปิดใช้ `--flash-attn on -ctk q8_0 -ctv q8_0` เพื่อลดขนาดหน่วยความจำ KV cache ลงราวครึ่งหนึ่งบนเครื่องที่ VRAM/RAM จำกัด พร้อมเปิด `--metrics` สำหรับติดตามสถานะผ่าน Prometheus".to_string(),
        );
    } else {
        notes_en.push(
            "Enabled `--metrics` for live Prometheus monitoring (`/metrics` endpoint).".to_string(),
        );
        notes_th.push(
            "เปิดใช้ `--metrics` สำหรับติดตามประสิทธิภาพและสถานะเซิร์ฟเวอร์แบบเรียลไทม์ผ่าน Prometheus endpoint `/metrics`".to_string(),
        );
    }

    if adapter.is_some() {
        notes_en.push(
            "LoRA adapter detected: converted with `convert_lora_to_gguf.py` and attached via `--lora` at runtime.".to_string(),
        );
        notes_th.push(
            "ตรวจพบ LoRA adapter: แปลงเป็นไฟล์ GGUF ด้วย `convert_lora_to_gguf.py` แล้วแนบตอนรันเซิร์ฟเวอร์ผ่านแฟล็ก `--lora` โดยไม่ต้องรวมโมเดลใหม่".to_string(),
        );
    }

    DeployArtifactPlan {
        engine: DeployEngine::LlamaCpp.as_str().to_string(),
        title: "llama.cpp GGUF Server (Universal CPU / Metal / CUDA / ROCm / Vulkan)".to_string(),
        target_hardware,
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

// ---------------------------------------------------------------------------
// 3. Ollama Planner (Local Desktop / Team Sharing)
// ---------------------------------------------------------------------------

pub fn build_ollama_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let model = effective_model_path(cfg);
    let served_name = effective_served_name(cfg, model);
    let slug = sanitize_slug(served_name);
    let host = effective_host(cfg);
    let port = effective_port(cfg, 11434);
    let max_len = effective_max_len(cfg);
    let adapter = effective_adapter(cfg);

    let gguf_quant = resolve_gguf_quant(&cfg.quantization);
    let gguf_quant_lower = gguf_quant.to_ascii_lowercase();
    let f16_gguf = format!("./artifacts/gguf/{slug}-f16.gguf");
    let final_gguf = if model.to_ascii_lowercase().ends_with(".gguf") {
        model.to_string()
    } else if gguf_quant == "F16" {
        f16_gguf.clone()
    } else {
        format!("./artifacts/gguf/{slug}-{gguf_quant_lower}.gguf")
    };
    let lora_gguf = format!("./artifacts/gguf/{slug}-lora.gguf");

    let profile = cfg.gpu_profile.trim().to_ascii_lowercase();
    let num_gpu: u32 = if profile == "cpu" { 0 } else { 99 };

    // Build complete Modelfile with safely quoted/sanitized FROM, optional ADAPTER, PARAMETERs, and Thai-friendly SYSTEM prompt.
    let mut modelfile = String::new();
    modelfile.push_str("# Generated by PanyaForge — Ollama Modelfile\n");
    modelfile.push_str(&format!("FROM {}\n", modelfile_quote_path(&final_gguf)));
    if let Some(adapter_path) = adapter {
        let adapter_ref = if adapter_path.to_ascii_lowercase().ends_with(".gguf") {
            adapter_path.to_string()
        } else {
            lora_gguf.clone()
        };
        modelfile.push_str(&format!(
            "# LoRA adapter (source: {})\n",
            sanitize_single_line(adapter_path)
        ));
        modelfile.push_str(&format!("ADAPTER {}\n", modelfile_quote_path(&adapter_ref)));
    }
    modelfile.push_str(&format!(
        "\n\
         PARAMETER num_ctx {max_len}\n\
         PARAMETER temperature 0.7\n\
         PARAMETER top_p 0.9\n\
         PARAMETER repeat_penalty 1.1\n\
         PARAMETER num_gpu {num_gpu}\n\
         \n\
         SYSTEM \"\"\"\n\
         You are a helpful, accurate, and concise AI assistant built with PanyaForge.\n\
         Respond naturally in Thai (ภาษาไทย) when the user writes in Thai, and in English when the user writes in English. Preserve technical terms and code blocks cleanly.\n\
         คุณคือผู้ช่วย AI ที่แม่นยำ กระชับ และเป็นประโยชน์ ตอบเป็นภาษาไทยอย่างเป็นธรรมชาติเมื่อผู้ใช้สื่อสารเป็นภาษาไทย พร้อมคงคำศัพท์ทางเทคนิคและโค้ดให้ถูกต้อง\n\
         \"\"\"\n"
    ));

    let mut quantize_commands = Vec::new();
    if !model.to_ascii_lowercase().ends_with(".gguf") {
        quantize_commands.push(format!(
            "python3 convert_hf_to_gguf.py {} --outfile {} --outtype f16",
            shell_quote(model),
            shell_quote(&f16_gguf),
        ));
        if gguf_quant != "F16" {
            quantize_commands.push(format!(
                "llama-quantize {} {} {gguf_quant}",
                shell_quote(&f16_gguf),
                shell_quote(&final_gguf),
            ));
        }
    }
    if let Some(adapter_path) = adapter.filter(|p| !p.to_ascii_lowercase().ends_with(".gguf")) {
        quantize_commands.push(format!(
            "python3 convert_lora_to_gguf.py {} --base {} --outfile {} --outtype f16",
            shell_quote(adapter_path),
            shell_quote(model),
            shell_quote(&lora_gguf),
        ));
    }
    quantize_commands.push(format!("ollama create {} -f Modelfile", shell_quote(served_name)));
    quantize_commands.push(format!("ollama run {}", shell_quote(served_name)));

    let ollama_host = shell_quote(&format!("{host}:{port}"));
    let serve_command = format!("OLLAMA_HOST={ollama_host} ollama serve");

    let docker_gpu_flag = if hw.has_nvidia_rtx || is_nvidia_profile(&profile) {
        "--gpus all "
    } else {
        ""
    };
    let docker_command = Some(format!(
        "docker run -d --name panyaforge-ollama {docker_gpu_flag}-p {port}:11434 -v ollama_data:/root/.ollama ollama/ollama:latest"
    ));

    let target_hardware = if hw.is_apple_silicon {
        format!(
            "Local Desktop / Team — Apple Silicon Metal ({:.0} GB Unified RAM)",
            hw.system_ram_gb
        )
    } else if hw.has_nvidia_rtx {
        describe_nvidia_target(&profile, hw, "Local Desktop / Team — NVIDIA CUDA")
    } else if hw.has_amd_rocm {
        "Local Desktop / Team — AMD ROCm".to_string()
    } else {
        "Local Desktop / Team (macOS / Linux / Windows · Ollama)".to_string()
    };

    let estimated_vram_gb = estimate_model_vram_gb(model, &gguf_quant_lower);
    let openai_endpoint = openai_base_url(host, port, "/v1");

    let mut config_files = BTreeMap::new();
    config_files.insert("Modelfile".to_string(), modelfile);

    let safe_served_name = sanitize_single_line(served_name);
    let safe_openai_endpoint = sanitize_single_line(&openai_endpoint);
    let run_script = format!(
        "#!/usr/bin/env bash\n\
         # Generated by PanyaForge — Ollama Local Desktop & Team Server ({safe_served_name}, num_ctx {max_len})\n\
         set -euo pipefail\n\
         \n\
         # Build Ollama model from Modelfile\n\
         ollama create {name} -f ./Modelfile\n\
         \n\
         # Interactive CLI test:\n\
         # ollama run {name}\n\
         \n\
         # Serve OpenAI-compatible API at {safe_openai_endpoint}\n\
         export OLLAMA_HOST={ollama_host}\n\
         exec ollama serve\n",
        name = shell_quote(served_name),
    );
    config_files.insert("run_ollama.sh".to_string(), run_script);

    let notes_en = vec![
        format!(
            "Generated a complete `Modelfile` with `num_ctx {max_len}`, `num_gpu {num_gpu}`, `temperature 0.7`, and a Thai/English bilingual `SYSTEM` prompt (est. {estimated_vram_gb:.1} GB)."
        ),
        format!(
            "Register locally with `ollama create {served_name} -f Modelfile`, chat via `ollama run {served_name}`, or call the OpenAI API at {openai_endpoint}/chat/completions."
        ),
        "Team sharing: push your packaged model to a private Ollama registry or share the GGUF + Modelfile bundle across macOS (Apple Silicon Metal), Windows, and Linux (CUDA/ROCm).".to_string(),
    ];
    let notes_th = vec![
        format!(
            "สร้างไฟล์ `Modelfile` ครบถ้วนพร้อมตั้งค่า `num_ctx {max_len}`, `num_gpu {num_gpu}`, `temperature 0.7` และ `SYSTEM` prompt สองภาษา (ไทย/อังกฤษ) (ใช้หน่วยความจำราว {estimated_vram_gb:.1} GB)"
        ),
        format!(
            "สร้างโมเดลในเครื่องด้วย `ollama create {served_name} -f Modelfile` ทดสอบสนทนาผ่าน `ollama run {served_name}` หรือเรียกใช้งาน OpenAI-compatible API ที่ {openai_endpoint}/chat/completions"
        ),
        "การใช้งานร่วมกันในทีม: แชร์ชุดไฟล์ GGUF คู่กับ `Modelfile` หรืออัปโหลดขึ้น private Ollama registry เพื่อให้สมาชิกในทีมดึงไปรันบน macOS (Apple Silicon Metal), Windows หรือ Linux (CUDA/ROCm) ได้ทันที".to_string(),
    ];

    DeployArtifactPlan {
        engine: DeployEngine::Ollama.as_str().to_string(),
        title: "Ollama Local Desktop & Team Server (Modelfile + OpenAI API)".to_string(),
        target_hardware,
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

// ---------------------------------------------------------------------------
// 4. ExLlamaV2 / TabbyAPI Planner (Consumer NVIDIA RTX Low-VRAM EXL2)
// ---------------------------------------------------------------------------

pub fn build_exllamav2_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let model = effective_model_path(cfg);
    let served_name = effective_served_name(cfg, model);
    let slug = sanitize_slug(served_name);
    let host = effective_host(cfg);
    let port = effective_port(cfg, 5000);
    let max_len = effective_max_len(cfg);
    let adapter = effective_adapter(cfg);

    let (bpw, quant_hint, default_cache_mode) = resolve_exl2_spec(&cfg.quantization);
    let work_dir = format!("./artifacts/exl2/{slug}-work");
    let model_folder_name = format!("{slug}-exl2-{bpw}bpw");
    let out_dir = format!("./artifacts/exl2/{model_folder_name}");

    let quantize_commands = vec![format!(
        "python3 convert.py -i {} -o {} -cf {} -b {bpw} -hb 6",
        shell_quote(model),
        shell_quote(&work_dir),
        shell_quote(&out_dir),
    )];

    let serve_command = format!(
        "python3 main.py --config ./tabbyapi_config.yml --host {} --port {}",
        shell_quote(host),
        port,
    );

    let docker_command = Some(format!(
        "docker run --rm --gpus all -p {port}:{port} -v \"$(pwd)/artifacts/exl2:/app/models\" -v \"$(pwd)/tabbyapi_config.yml:/app/config.yml\" ghcr.io/theroyallab/tabbyapi:latest"
    ));

    let profile = cfg.gpu_profile.trim().to_ascii_lowercase();
    let target_hardware = describe_nvidia_target(
        &profile,
        hw,
        "Consumer NVIDIA RTX 3090 / 4090 / 5090 (12–32 GB VRAM · EXL2)",
    );

    // Auto-tune cache_mode from detected/profiled RTX VRAM and model footprint:
    // Q4 for <=16 GB RTX (or tight fits), Q6/Q8 for 24-32 GB RTX 3090/4090/5090 when model fits with headroom.
    let base_vram = estimate_model_vram_gb(model, quant_hint);
    let gpu_vram_gb = resolve_nvidia_vram_gb(&profile, hw);
    let cache_mode = resolve_exl2_cache_mode(base_vram, gpu_vram_gb, max_len, default_cache_mode);
    let estimated_vram_gb = match cache_mode {
        "Q4" => round1((base_vram * 0.90).max(1.2)),
        "Q6" => round1((base_vram * 0.95).max(1.2)),
        _ => base_vram,
    };

    let openai_endpoint = openai_base_url(host, port, "/v1");
    let safe_host_yaml = escape_double_quoted(host);
    let safe_model_yaml = escape_double_quoted(&model_folder_name);
    let safe_openai_endpoint = sanitize_single_line(&openai_endpoint);

    let mut tabby_yaml = format!(
        "# Generated by PanyaForge — TabbyAPI / ExLlamaV2 configuration\n\
         network:\n\
         \x20\x20host: \"{safe_host_yaml}\"\n\
         \x20\x20port: {port}\n\
         \x20\x20disable_auth: true\n\
         \n\
         model:\n\
         \x20\x20model_dir: ./artifacts/exl2\n\
         \x20\x20model_name: \"{safe_model_yaml}\"\n\
         \x20\x20max_seq_len: {max_len}\n\
         \x20\x20cache_mode: {cache_mode}\n\
         \x20\x20cache_size: {max_len}\n\
         \x20\x20chunk_size: 2048\n\
         \x20\x20gpu_split_auto: true\n\
         \x20\x20autosplit_reserve: [96]\n\
         \x20\x20prompt_template: null\n"
    );
    if let Some(adapter_path) = adapter {
        let safe_adapter_yaml = escape_double_quoted(adapter_path);
        tabby_yaml.push_str(&format!(
            "\n\
             loras:\n\
             \x20\x20lora_dir: ./artifacts/loras\n\
             \x20\x20loras:\n\
             \x20\x20\x20\x20- name: \"{safe_adapter_yaml}\"\n\
             \x20\x20\x20\x20\x20\x20scaling: 1.0\n"
        ));
    }

    let run_script = format!(
        "#!/usr/bin/env bash\n\
         # Generated by PanyaForge — ExLlamaV2 / TabbyAPI Server (EXL2 {bpw} bpw, cache_mode: {cache_mode})\n\
         set -euo pipefail\n\
         mkdir -p ./artifacts/exl2\n\
         \n\
         # 1. Quantize HF weights to EXL2 ({bpw} bpw)\n\
         # Run from your exllamav2 checkout:\n\
         # {quant_cmd}\n\
         \n\
         # 2. Launch TabbyAPI OpenAI-compatible server with cache_mode: {cache_mode} ({safe_openai_endpoint})\n\
         exec {serve_command}\n",
        quant_cmd = sanitize_single_line(&quantize_commands[0]),
    );

    let mut config_files = BTreeMap::new();
    config_files.insert("tabbyapi_config.yml".to_string(), tabby_yaml);
    config_files.insert("run_exllamav2.sh".to_string(), run_script);

    let mut notes_en = vec![
        format!(
            "EXL2 {bpw} bpw + auto-tuned `{cache_mode}` KV cache (est. {estimated_vram_gb:.1} GB VRAM) balances quality and context length for consumer NVIDIA RTX GPUs."
        ),
        "Auto-tuning selects `Q4` on <=16 GB RTX or tight fits, and upgrades to `Q6`/`Q8` on 24–32 GB RTX 3090/4090/5090 when model headroom allows (with `gpu_split_auto: true` for multi-GPU setups).".to_string(),
        format!(
            "TabbyAPI exposes an OpenAI-compatible API at {openai_endpoint}/chat/completions with FlashAttention-2 and EXL2 CUDA kernels."
        ),
    ];
    let mut notes_th = vec![
        format!(
            "โมเดล EXL2 ({bpw} bpw) คู่กับ KV cache แบบ `{cache_mode}` ที่ปรับให้อัตโนมัติ (ใช้ VRAM ราว {estimated_vram_gb:.1} GB) ออกแบบมาเพื่อการ์ดจอ NVIDIA RTX ฝั่งคอนซูเมอร์ ให้สมดุลทั้งคุณภาพคำตอบ ความเร็ว และความยาวบริบทภายใต้ข้อจำกัด VRAM"
        ),
        "ระบบปรับจูนอัตโนมัติจะเลือก `Q4` KV cache บนการ์ดจอ RTX 12–16 GB หรือเมื่อโมเดลใช้ VRAM ใกล้เต็มความจุ และขยับเป็น `Q6`/`Q8` บน RTX 3090/4090 (24 GB) หรือ RTX 5090 (32 GB) เมื่อมีพื้นที่ VRAM เหลือเพียงพอ (รองรับการแบ่งหลายการ์ดอัตโนมัติด้วย `gpu_split_auto: true`)".to_string(),
        format!(
            "TabbyAPI เปิดให้บริการ OpenAI-compatible API ที่ {openai_endpoint}/chat/completions พร้อมเร่งความเร็วด้วย FlashAttention-2 และเคอร์เนล CUDA เฉพาะสำหรับ EXL2"
        ),
    ];

    if !hw.has_nvidia_rtx && !is_nvidia_profile(&profile) {
        notes_en.push(
            "Warning: ExLlamaV2 requires an NVIDIA CUDA GPU (Ampere/Ada/Blackwell recommended); none detected on this host.".to_string(),
        );
        notes_th.push(
            "คำเตือน: ExLlamaV2 ต้องใช้การ์ดจอ NVIDIA CUDA (แนะนำสถาปัตยกรรม Ampere/Ada/Blackwell เช่น RTX 30/40/50 series) แต่ยังไม่พบการ์ดจอ NVIDIA บนเครื่องนี้".to_string(),
        );
    }

    DeployArtifactPlan {
        engine: DeployEngine::ExllamaV2.as_str().to_string(),
        title: "ExLlamaV2 / TabbyAPI Server (Consumer NVIDIA RTX Low-VRAM EXL2)".to_string(),
        target_hardware,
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

// ---------------------------------------------------------------------------
// 5. ONNX Runtime GenAI Planner (Windows DirectML / CUDA / Cross-Platform CPU)
// ---------------------------------------------------------------------------

pub fn build_onnx_genai_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let model = effective_model_path(cfg);
    let served_name = effective_served_name(cfg, model);
    let slug = sanitize_slug(served_name);
    let host = effective_host(cfg);
    let port = effective_port(cfg, 8000);
    let max_len = effective_max_len(cfg);
    let adapter = effective_adapter(cfg);

    let ep = resolve_onnx_ep(cfg, hw);
    let precision = resolve_onnx_precision(&cfg.quantization);
    let merged_dir = format!("./artifacts/onnx-genai/{slug}-merged");
    let out_dir = format!("./artifacts/onnx-genai/{slug}-{precision}-{ep}");

    let mut quantize_commands = Vec::new();
    let export_source = if let Some(adapter_path) = adapter {
        quantize_commands.push(build_hf_merge_command(model, adapter_path, &merged_dir));
        merged_dir.as_str()
    } else {
        model
    };

    quantize_commands.push(format!(
        "python3 -m onnxruntime_genai.models.builder -m {} -o {} -p {precision} -e {ep} -c ./artifacts/onnx-genai/cache",
        shell_quote(export_source),
        shell_quote(&out_dir),
    ));

    let serve_command = format!(
        "python3 ./onnx_genai_server.py --model-dir {} --model-name {} --host {} --port {} --max-length {}",
        shell_quote(&out_dir),
        shell_quote(served_name),
        shell_quote(host),
        port,
        max_len,
    );

    let docker_command = if ep == "dml" {
        None
    } else {
        let (gpu_flag, pip_pkg) = if ep == "cuda" {
            ("--gpus all ", "onnxruntime-genai-cuda")
        } else {
            ("", "onnxruntime-genai")
        };
        Some(format!(
            "docker run --rm {gpu_flag}-p {port}:{port} -v \"$(pwd)/artifacts/onnx-genai:/models\" -v \"$(pwd)/onnx_genai_server.py:/app/onnx_genai_server.py\" python:3.11-slim bash -c \"pip install -q {pip_pkg} && python3 /app/onnx_genai_server.py --model-dir /models/{slug}-{precision}-{ep} --host 0.0.0.0 --port {port} --max-length {max_len}\""
        ))
    };

    let target_hardware = match ep {
        "cuda" => describe_nvidia_target(&cfg.gpu_profile, hw, "NVIDIA CUDA (ONNX Runtime GenAI)"),
        "dml" => "Windows DirectML GPU (AMD / Intel / NVIDIA · ONNX Runtime GenAI)".to_string(),
        _ => format!(
            "Cross-Platform CPU / Edge ({} / {} · {} cores · ONNX Runtime GenAI)",
            hw.os, hw.arch, hw.cpu_cores
        ),
    };

    let estimated_vram_gb = estimate_model_vram_gb(model, precision);
    let openai_endpoint = openai_base_url(host, port, "/v1");

    let escaped_out_dir = escape_double_quoted(&out_dir);
    let escaped_served_name = escape_double_quoted(served_name);
    let escaped_host = escape_double_quoted(host);
    let runner_py = ONNX_RUNNER_TEMPLATE
        .replace("__MODEL_DIR__", &escaped_out_dir)
        .replace("__MAX_LEN__", &max_len.to_string())
        .replace("__PRECISION__", precision)
        .replace("__EP__", ep);
    let server_py = ONNX_SERVER_TEMPLATE
        .replace("__MODEL_DIR__", &escaped_out_dir)
        .replace("__SERVED_NAME__", &escaped_served_name)
        .replace("__HOST__", &escaped_host)
        .replace("__PORT__", &port.to_string())
        .replace("__MAX_LEN__", &max_len.to_string())
        .replace("__PRECISION__", precision)
        .replace("__EP__", ep);

    let mut config_files = BTreeMap::new();
    config_files.insert("onnx_genai_runner.py".to_string(), runner_py);
    config_files.insert("onnx_genai_server.py".to_string(), server_py);

    let mut notes_en = vec![
        format!(
            "ONNX Runtime GenAI exported with `-p {precision} -e {ep}` (est. {estimated_vram_gb:.1} GB); zero-PyTorch runtime suitable for Windows desktop, servers, and edge devices."
        ),
        "Switch execution provider via `-e dml` (Windows DirectML via DirectX 12 for AMD/Intel/NVIDIA GPUs without CUDA — install `onnxruntime-genai-directml`), `-e cuda` (`onnxruntime-genai-cuda`), or `-e cpu` (portable x86_64/ARM64).".to_string(),
        format!(
            "Bundled `onnx_genai_runner.py` (CLI streaming) and `onnx_genai_server.py` (OpenAI-compatible API at {openai_endpoint}/chat/completions)."
        ),
    ];
    let mut notes_th = vec![
        format!(
            "ส่งออกโมเดล ONNX Runtime GenAI ด้วย `-p {precision} -e {ep}` (ใช้หน่วยความจำราว {estimated_vram_gb:.1} GB) รันอินเฟอเรนซ์ได้โดยไม่ต้องติดตั้ง PyTorch เหมาะกับเครื่อง Windows เดสก์ท็อป เซิร์ฟเวอร์ และอุปกรณ์ Edge"
        ),
        "เปลี่ยน Execution Provider ตามฮาร์ดแวร์ได้ด้วย `-e dml` (Windows DirectML ผ่าน DirectX 12 รองรับการ์ดจอ AMD/Intel/NVIDIA โดยไม่ต้องลง CUDA — ติดตั้ง `onnxruntime-genai-directml`), `-e cuda` (การ์ดจอ NVIDIA CUDA — `onnxruntime-genai-cuda`) หรือ `-e cpu` (CPU ข้ามแพลตฟอร์ม x86_64/ARM64)".to_string(),
        format!(
            "แนบสคริปต์พร้อมใช้งาน `onnx_genai_runner.py` (รันสตรีมมิงผ่าน CLI) และ `onnx_genai_server.py` (เปิด OpenAI-compatible API ที่ {openai_endpoint}/chat/completions)"
        ),
    ];
    if ep == "dml" {
        notes_en.push(
            "Windows DirectML (`-e dml`) runs natively on Windows without Docker; install `onnxruntime-genai-directml` and keep GPU drivers up to date for peak DirectX 12 performance.".to_string(),
        );
        notes_th.push(
            "หมายเหตุ Windows DirectML (`-e dml`): รันบน Windows โดยตรงไม่ต้องผ่าน Docker แนะนำให้ติดตั้ง `onnxruntime-genai-directml` และอัปเดตไดรเวอร์การ์ดจอเป็นเวอร์ชันล่าสุดเพื่อประสิทธิภาพ DirectX 12 สูงสุด".to_string(),
        );
    }

    DeployArtifactPlan {
        engine: DeployEngine::OnnxGenai.as_str().to_string(),
        title: "ONNX Runtime GenAI (Windows DirectML / CUDA / Cross-Platform CPU & Edge)"
            .to_string(),
        target_hardware,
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

// ---------------------------------------------------------------------------
// 6. Intel OpenVINO Planner (Core Ultra CPU / Arc iGPU / AI Boost NPU)
// ---------------------------------------------------------------------------

pub fn build_openvino_plan(cfg: &DeployConfig, hw: &HardwareInfo) -> DeployArtifactPlan {
    let model = effective_model_path(cfg);
    let served_name = effective_served_name(cfg, model);
    let slug = sanitize_slug(served_name);
    let host = effective_host(cfg);
    let port = effective_port(cfg, 8000);
    let max_len = effective_max_len(cfg);
    let adapter = effective_adapter(cfg);

    let ov_device = resolve_openvino_device(cfg, hw);
    let weight_format = resolve_openvino_weight_format(&cfg.quantization);
    let merged_dir = format!("./artifacts/openvino/{slug}-merged");
    let out_dir = format!("./artifacts/openvino/{slug}-{weight_format}");

    let mut quantize_commands = Vec::new();
    let export_source = if let Some(adapter_path) = adapter {
        quantize_commands.push(build_hf_merge_command(model, adapter_path, &merged_dir));
        merged_dir.as_str()
    } else {
        model
    };

    let export_cmd = match weight_format {
        "int4" if ov_device == "NPU" => format!(
            "optimum-cli export openvino --model {} --task text-generation-with-past --weight-format int4 --sym --ratio 1.0 --group-size -1 {}",
            shell_quote(export_source),
            shell_quote(&out_dir),
        ),
        "int4" => format!(
            "optimum-cli export openvino --model {} --task text-generation-with-past --weight-format int4 --group-size 128 --ratio 0.8 --sym {}",
            shell_quote(export_source),
            shell_quote(&out_dir),
        ),
        "int8" => format!(
            "optimum-cli export openvino --model {} --task text-generation-with-past --weight-format int8 {}",
            shell_quote(export_source),
            shell_quote(&out_dir),
        ),
        _ => format!(
            "optimum-cli export openvino --model {} --task text-generation-with-past --weight-format fp16 {}",
            shell_quote(export_source),
            shell_quote(&out_dir),
        ),
    };
    quantize_commands.push(export_cmd);

    let serve_command = format!(
        "ovms --rest_bind_address {} --rest_port {port} --config_path ./ovms_config.json",
        shell_quote(host),
    );

    let docker_device_flag = match ov_device {
        "GPU" => "--device=/dev/dri ",
        "NPU" => "--device=/dev/accel ",
        _ => "",
    };
    let docker_command = Some(format!(
        "docker run --rm {docker_device_flag}-p {port}:{port} -v \"$(pwd)/artifacts/openvino:/models:ro\" -v \"$(pwd)/ovms_config.json:/config/ovms_config.json:ro\" -v \"$(pwd)/graph.pbtxt:/config/graph.pbtxt:ro\" openvino/model_server:latest --rest_port {port} --config_path /config/ovms_config.json"
    ));

    let target_hardware = format!(
        "Intel Core Ultra CPU / Arc iGPU / AI Boost NPU (OpenVINO device: {ov_device})"
    );
    let quant_hint = if weight_format == "int4" {
        "int4_ov"
    } else {
        weight_format
    };
    let estimated_vram_gb = estimate_model_vram_gb(model, quant_hint);
    let openai_endpoint = openai_base_url(host, port, "/v3");

    let ovms_config_json = serde_json::to_string_pretty(&serde_json::json!({
        "model_config_list": [],
        "mediapipe_config_list": [
            {
                "name": served_name,
                "base_path": ".",
                "graph_path": "graph.pbtxt"
            }
        ]
    }))
    .unwrap_or_default();

    let prefix_cache_flag = if cfg.enable_prefix_caching && ov_device != "NPU" {
        "true"
    } else {
        "false"
    };
    let max_num_seqs = if ov_device == "NPU" { 1 } else { 16 };
    let escaped_out_dir = escape_double_quoted(&out_dir);
    let escaped_served_name = escape_double_quoted(served_name);
    let escaped_host = escape_double_quoted(host);
    let graph_pbtxt = format!(
        "input_stream: \"HTTP_REQUEST_PAYLOAD:input\"\n\
         output_stream: \"HTTP_RESPONSE_PAYLOAD:output\"\n\
         \n\
         node: {{\n\
         \x20\x20name: \"LLMExecutor\"\n\
         \x20\x20calculator: \"HttpLLMCalculator\"\n\
         \x20\x20input_stream: \"LOOPBACK:loopback\"\n\
         \x20\x20input_stream: \"HTTP_REQUEST_PAYLOAD:input\"\n\
         \x20\x20input_side_packet: \"LLM_NODE_RESOURCES:llm\"\n\
         \x20\x20output_stream: \"LOOPBACK:loopback\"\n\
         \x20\x20output_stream: \"HTTP_RESPONSE_PAYLOAD:output\"\n\
         \x20\x20node_options: {{\n\
         \x20\x20\x20\x20[type.googleapis.com / mediapipe.LLMCalculatorOptions]: {{\n\
         \x20\x20\x20\x20\x20\x20models_path: \"{escaped_out_dir}\"\n\
         \x20\x20\x20\x20\x20\x20device: \"{ov_device}\"\n\
         \x20\x20\x20\x20\x20\x20enable_prefix_caching: {prefix_cache_flag}\n\
         \x20\x20\x20\x20\x20\x20max_num_batched_tokens: {max_len}\n\
         \x20\x20\x20\x20\x20\x20max_num_seqs: {max_num_seqs}\n\
         \x20\x20\x20\x20}}\n\
         \x20\x20}}\n\
         }}\n"
    );

    let ov_genai_server_py = OPENVINO_GENAI_SERVER_TEMPLATE
        .replace("__MODEL_DIR__", &escaped_out_dir)
        .replace("__DEVICE__", ov_device)
        .replace("__WEIGHT_FORMAT__", weight_format)
        .replace("__SERVED_NAME__", &escaped_served_name)
        .replace("__HOST__", &escaped_host)
        .replace("__PORT__", &port.to_string())
        .replace("__MAX_LEN__", &max_len.to_string());

    let mut config_files = BTreeMap::new();
    config_files.insert("ovms_config.json".to_string(), ovms_config_json);
    config_files.insert("graph.pbtxt".to_string(), graph_pbtxt);
    config_files.insert("openvino_genai_server.py".to_string(), ov_genai_server_py);

    let ovms_note_en = if ov_device == "NPU" {
        format!(
            "OpenVINO Model Server (`ovms`) serves an OpenAI-compatible API at {openai_endpoint}/chat/completions (Intel AI Boost NPU mode uses `max_num_seqs: 1`, prefix caching off, and channel-wise symmetric INT4 `--sym --ratio 1.0 --group-size -1` for low-power execution)."
        )
    } else {
        let cache_state = if prefix_cache_flag == "true" {
            "prefix caching enabled"
        } else {
            "prefix caching disabled"
        };
        format!(
            "OpenVINO Model Server (`ovms`) serves an OpenAI-compatible API at {openai_endpoint}/chat/completions with continuous batching ({cache_state})."
        )
    };
    let ovms_note_th = if ov_device == "NPU" {
        format!(
            "OpenVINO Model Server (`ovms`) เปิดให้บริการ OpenAI-compatible API ที่ {openai_endpoint}/chat/completions (โหมด Intel AI Boost NPU ตั้งค่า `max_num_seqs: 1`, ปิด prefix caching และใช้ INT4 แบบ channel-wise symmetric `--sym --ratio 1.0 --group-size -1` เพื่อการประมวลผลที่ประหยัดพลังงาน)"
        )
    } else {
        let cache_state = if prefix_cache_flag == "true" {
            "เปิดใช้ prefix caching"
        } else {
            "ปิด prefix caching"
        };
        format!(
            "OpenVINO Model Server (`ovms`) เปิดให้บริการ OpenAI-compatible API ที่ {openai_endpoint}/chat/completions พร้อม continuous batching ({cache_state})"
        )
    };

    let notes_en = vec![
        format!(
            "Exported with `optimum-cli export openvino --weight-format {weight_format}` targeting OpenVINO `{ov_device}` (est. {estimated_vram_gb:.1} GB)."
        ),
        ovms_note_en,
        "For lightweight local Python serving on Intel Core Ultra CPU, Arc iGPU/dGPU (`GPU`), or AI Boost NPU (`NPU`), run `python3 openvino_genai_server.py` (uses `openvino_genai.LLMPipeline`).".to_string(),
    ];
    let notes_th = vec![
        format!(
            "ส่งออกโมเดลด้วย `optimum-cli export openvino --weight-format {weight_format}` สำหรับอุปกรณ์ OpenVINO `{ov_device}` (ใช้หน่วยความจำราว {estimated_vram_gb:.1} GB)"
        ),
        ovms_note_th,
        "หากต้องการเซิร์ฟเวอร์ Python น้ำหนักเบาบน Intel Core Ultra CPU, การ์ดจอ Intel Arc iGPU/dGPU (`GPU` — ต้องมีไดรเวอร์ Intel GPU/Level Zero) หรือ Intel AI Boost NPU (`NPU` — เหมาะกับ INT4 แบบ channel-wise เพื่อประหยัดพลังงาน) สามารถรัน `python3 openvino_genai_server.py` ผ่าน `openvino_genai.LLMPipeline` ได้ทันที".to_string(),
    ];

    DeployArtifactPlan {
        engine: DeployEngine::OpenVino.as_str().to_string(),
        title: "Intel OpenVINO GenAI & OVMS (Core Ultra CPU / Arc iGPU / NPU)".to_string(),
        target_hardware,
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

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------

fn effective_model_path(cfg: &DeployConfig) -> &str {
    let trimmed = cfg.model_path.trim();
    if trimmed.is_empty() {
        DEFAULT_MODEL_PATH
    } else {
        trimmed
    }
}

fn effective_served_name<'a>(cfg: &'a DeployConfig, model_path: &'a str) -> &'a str {
    let trimmed = cfg.served_model_name.trim();
    if !trimmed.is_empty() {
        return trimmed;
    }
    model_path
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_SERVED_NAME)
}

fn effective_host(cfg: &DeployConfig) -> &str {
    let trimmed = cfg.host.trim();
    if trimmed.is_empty() {
        "127.0.0.1"
    } else {
        trimmed
    }
}

fn effective_port(cfg: &DeployConfig, default_port: u16) -> u16 {
    if cfg.port == 0 {
        default_port
    } else {
        cfg.port
    }
}

fn effective_max_len(cfg: &DeployConfig) -> u32 {
    if cfg.max_model_len == 0 {
        DEFAULT_MAX_MODEL_LEN
    } else {
        cfg.max_model_len
    }
}

fn effective_adapter(cfg: &DeployConfig) -> Option<&str> {
    cfg.adapter_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches(['-', '.']).to_string();
    if trimmed.is_empty() {
        DEFAULT_SERVED_NAME.to_string()
    } else {
        trimmed
    }
}

fn shell_quote(s: &str) -> String {
    let safe = !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'/' | b'.' | b'_' | b'-' | b':' | b'@' | b'=')
        });
    if safe {
        s.to_string()
    } else if s.chars().any(char::is_control) {
        // Use Bash ANSI-C quoting so newlines/CRs/control bytes never break lines or comments.
        let mut out = String::with_capacity(s.len() + 4);
        out.push_str("$'");
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '\'' => out.push_str("\\'"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c.is_control() => {
                    for b in c.to_string().as_bytes() {
                        out.push_str(&format!("\\x{b:02x}"));
                    }
                }
                c => out.push(c),
            }
        }
        out.push('\'');
        out
    } else {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    }
}

fn sanitize_single_line(raw: &str) -> String {
    raw.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_string()
}

fn escape_double_quoted(raw: &str) -> String {
    sanitize_single_line(raw)
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

fn modelfile_quote_path(raw: &str) -> String {
    let cleaned = sanitize_single_line(raw);
    let safe_unquoted = !cleaned.is_empty()
        && cleaned.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b':' | b'@')
        });
    if safe_unquoted {
        cleaned
    } else {
        format!("\"{}\"", escape_double_quoted(&cleaned))
    }
}

fn openai_base_url(host: &str, port: u16, api_prefix: &str) -> String {
    let connect_host = match host {
        "0.0.0.0" | "::" => "127.0.0.1",
        other => other,
    };
    format!("http://{connect_host}:{port}{api_prefix}")
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn resolve_mlx_q_bits(quant: &str) -> Option<u8> {
    let q = quant.trim().to_ascii_lowercase().replace('-', "_");
    match q.as_str() {
        "none" | "fp16" | "bf16" | "f16" | "full" => None,
        "8bit" | "q8" | "q8_0" | "int8" | "fp8" => Some(8),
        "6bit" | "q6" | "q6_k" => Some(6),
        "3bit" | "q3" | "q3_k_m" => Some(3),
        "" | "auto" | "4bit" | "int4" | "q4" | "q4_k_m" => Some(4),
        _ if q.contains("8bit") || q.contains("int8") || q.contains("q8") => Some(8),
        _ if q.contains("6bit") || q.contains("q6") => Some(6),
        _ if q.contains("3bit") || q.contains("q3") => Some(3),
        _ => Some(4),
    }
}

fn resolve_gguf_quant(quant: &str) -> &'static str {
    let q = quant.trim().to_ascii_lowercase().replace('-', "_");
    match q.as_str() {
        "q8_0" | "q8" | "8bit" | "int8" | "fp8" => "Q8_0",
        "q6_k" | "6bit" => "Q6_K",
        "q5_k_m" | "q5_k_s" | "q5_0" | "5bit" => "Q5_K_M",
        "q4_k_s" => "Q4_K_S",
        "q4_0" => "Q4_0",
        "q3_k_m" | "3bit" => "Q3_K_M",
        "none" | "fp16" | "f16" | "bf16" => "F16",
        "" | "auto" | "q4_k_m" | "4bit" | "int4" => "Q4_K_M",
        _ if q.contains("q8") || q.contains("8bit") => "Q8_0",
        _ if q.contains("q5") || q.contains("5bit") => "Q5_K_M",
        _ if q.contains("q6") || q.contains("6bit") => "Q6_K",
        _ => "Q4_K_M",
    }
}

fn resolve_exl2_spec(quant: &str) -> (&'static str, &'static str, &'static str) {
    let q = quant.trim().to_ascii_lowercase().replace('-', "_");
    if q.contains("8bpw") || q == "8bit" || q == "fp8" || q == "q8_0" {
        ("8.0", "8bit", "Q8")
    } else if q.contains("6bpw") || q == "6bit" {
        ("6.0", "6bit", "Q8")
    } else if q.contains("5bpw") || q == "5bit" || q == "q5_k_m" {
        ("5.0", "5bit", "Q4")
    } else if q.contains("3.5bpw") || q.contains("3bpw") || q == "3bit" {
        ("3.5", "3bit", "Q4")
    } else if q.contains("2.5bpw") || q.contains("2bpw") || q == "2bit" {
        ("2.5", "2bit", "Q4")
    } else {
        ("4.0", "exl2_4bpw", "Q4")
    }
}

fn resolve_nvidia_vram_gb(profile: &str, hw: &HardwareInfo) -> Option<f64> {
    match profile.trim().to_ascii_lowercase().as_str() {
        "rtx_3060_12g" | "rtx_4070_12g" => Some(12.0),
        "rtx_4060_ti_16g" | "rtx_4080_16g" | "rtx_5080_16g" => Some(16.0),
        "rtx_3090_24g" | "rtx_4090_24g" => Some(24.0),
        "rtx_5090_32g" => Some(32.0),
        "l40s_48g" => Some(48.0),
        "h100_80g" => Some(80.0),
        _ => {
            let total: f64 = hw
                .gpus
                .iter()
                .filter(|g| g.vendor.eq_ignore_ascii_case("nvidia") && g.vram_gb > 0.0)
                .map(|g| g.vram_gb)
                .sum();
            (total > 0.0).then_some(total)
        }
    }
}

fn resolve_llamacpp_memory_gb(profile: &str, hw: &HardwareInfo, cpu_only: bool) -> f64 {
    if cpu_only {
        return if hw.system_ram_gb > 0.0 {
            hw.system_ram_gb
        } else {
            16.0
        };
    }
    if hw.has_nvidia_rtx || is_nvidia_profile(profile) {
        return resolve_nvidia_vram_gb(profile, hw).unwrap_or(24.0);
    }
    if hw.is_apple_silicon || profile == "apple_silicon" {
        if let Some(gpu) = hw
            .gpus
            .iter()
            .find(|g| g.vendor.eq_ignore_ascii_case("apple") && g.vram_gb > 0.0)
        {
            return gpu.vram_gb;
        }
        return if hw.system_ram_gb > 0.0 {
            hw.system_ram_gb * 0.75
        } else {
            16.0
        };
    }
    if hw.has_amd_rocm || profile == "rocm" {
        let total: f64 = hw
            .gpus
            .iter()
            .filter(|g| g.vendor.eq_ignore_ascii_case("amd") && g.vram_gb > 0.0)
            .map(|g| g.vram_gb)
            .sum();
        return if total > 0.0 { total } else { 16.0 };
    }
    if hw.system_ram_gb > 0.0 {
        hw.system_ram_gb
    } else {
        16.0
    }
}

fn resolve_exl2_cache_mode(
    base_vram_gb: f64,
    gpu_vram_gb: Option<f64>,
    max_len: u32,
    default_cache: &'static str,
) -> &'static str {
    let Some(vram_gb) = gpu_vram_gb else {
        return default_cache;
    };
    if vram_gb <= 16.0 {
        return "Q4";
    }
    let extra_ctx_gb = if max_len > DEFAULT_MAX_MODEL_LEN {
        ((max_len - DEFAULT_MAX_MODEL_LEN) as f64 / 8192.0) * 1.5
    } else {
        0.0
    };
    let headroom_gb = vram_gb - (base_vram_gb + extra_ctx_gb);
    if headroom_gb >= 8.0 && base_vram_gb <= vram_gb * 0.65 {
        "Q8"
    } else if headroom_gb >= 4.0 && base_vram_gb <= vram_gb * 0.82 {
        "Q6"
    } else {
        "Q4"
    }
}

fn resolve_onnx_ep(cfg: &DeployConfig, hw: &HardwareInfo) -> &'static str {
    let profile = cfg.gpu_profile.trim().to_ascii_lowercase();
    if profile == "cpu" {
        "cpu"
    } else if profile.contains("dml") || profile.contains("directml") {
        "dml"
    } else if is_nvidia_profile(&profile) || hw.has_nvidia_rtx {
        "cuda"
    } else if hw.os.eq_ignore_ascii_case("windows") {
        "dml"
    } else {
        "cpu"
    }
}

fn resolve_onnx_precision(quant: &str) -> &'static str {
    let q = quant.trim().to_ascii_lowercase().replace('-', "_");
    match q.as_str() {
        "fp16" | "bf16" | "f16" | "none" => "fp16",
        "fp32" | "f32" => "fp32",
        _ => "int4",
    }
}

fn resolve_openvino_device(cfg: &DeployConfig, hw: &HardwareInfo) -> &'static str {
    let profile = cfg.gpu_profile.trim().to_ascii_lowercase();
    if profile.contains("npu") {
        "NPU"
    } else if profile.contains("arc") || profile.contains("igpu") || profile == "intel_gpu" {
        "GPU"
    } else if profile == "cpu" {
        "CPU"
    } else if hw.gpus.iter().any(|g| g.vendor.eq_ignore_ascii_case("intel")) {
        "GPU"
    } else {
        "CPU"
    }
}

fn resolve_openvino_weight_format(quant: &str) -> &'static str {
    let q = quant.trim().to_ascii_lowercase().replace('-', "_");
    match q.as_str() {
        "fp16" | "bf16" | "f16" | "none" => "fp16",
        "int8" | "8bit" | "q8_0" | "fp8" => "int8",
        _ => "int4",
    }
}

fn is_nvidia_profile(profile: &str) -> bool {
    let p = profile.trim().to_ascii_lowercase();
    p.starts_with("rtx_") || p.starts_with("l40") || p.starts_with("h100") || p == "cuda"
}

fn describe_nvidia_target(profile: &str, hw: &HardwareInfo, fallback: &str) -> String {
    match profile.trim().to_ascii_lowercase().as_str() {
        "rtx_3060_12g" => "NVIDIA GeForce RTX 3060 (12 GB VRAM)".to_string(),
        "rtx_3090_24g" => "NVIDIA GeForce RTX 3090 (24 GB VRAM)".to_string(),
        "rtx_4060_ti_16g" => "NVIDIA GeForce RTX 4060 Ti (16 GB VRAM)".to_string(),
        "rtx_4070_12g" => "NVIDIA GeForce RTX 4070 (12 GB VRAM)".to_string(),
        "rtx_4080_16g" => "NVIDIA GeForce RTX 4080 (16 GB VRAM)".to_string(),
        "rtx_4090_24g" => "NVIDIA GeForce RTX 4090 (24 GB VRAM)".to_string(),
        "rtx_5080_16g" => "NVIDIA GeForce RTX 5080 (16 GB VRAM)".to_string(),
        "rtx_5090_32g" => "NVIDIA GeForce RTX 5090 (32 GB VRAM)".to_string(),
        "l40s_48g" => "NVIDIA L40S (48 GB VRAM)".to_string(),
        "h100_80g" => "NVIDIA H100 (80 GB VRAM)".to_string(),
        _ => {
            if let Some(gpu) = hw.gpus.iter().find(|g| g.vendor == "nvidia") {
                format!("{} ({:.0} GB VRAM)", gpu.name, gpu.vram_gb)
            } else {
                fallback.to_string()
            }
        }
    }
}

fn build_hf_merge_command(model: &str, adapter: &str, out_dir: &str) -> String {
    format!(
        "python3 -c 'import sys; from transformers import AutoModelForCausalLM, AutoTokenizer; from peft import PeftModel; m = AutoModelForCausalLM.from_pretrained(sys.argv[1], device_map=\"auto\"); m = PeftModel.from_pretrained(m, sys.argv[2]).merge_and_unload(); m.save_pretrained(sys.argv[3]); AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[3])' {} {} {}",
        shell_quote(model),
        shell_quote(adapter),
        shell_quote(out_dir),
    )
}

// ---------------------------------------------------------------------------
// Python Runner / OpenAI Server Templates
// ---------------------------------------------------------------------------

const ONNX_RUNNER_TEMPLATE: &str = r#"#!/usr/bin/env python3
"""Generated by PanyaForge — Minimal ONNX Runtime GenAI streaming runner (__PRECISION__ / __EP__)."""
import argparse
import onnxruntime_genai as og


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="__MODEL_DIR__")
    parser.add_argument("--prompt", default="สวัสดี ช่วยสรุปประโยชน์ของ Local AI สั้นๆ 3 ข้อ")
    parser.add_argument("--max-length", type=int, default=__MAX_LEN__)
    args = parser.parse_args()

    model = og.Model(args.model_dir)
    tokenizer = og.Tokenizer(model)
    stream = tokenizer.create_stream()

    input_tokens = tokenizer.encode(args.prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=args.max_length, temperature=0.7, top_p=0.9)

    generator = og.Generator(model, params)
    generator.append_tokens(input_tokens)

    while not generator.is_done():
        generator.generate_next_token()
        next_token = generator.get_next_tokens()[0]
        print(stream.decode(next_token), end="", flush=True)
    print()


if __name__ == "__main__":
    main()
"#;

const ONNX_SERVER_TEMPLATE: &str = r#"#!/usr/bin/env python3
"""Generated by PanyaForge — OpenAI-compatible HTTP server for ONNX Runtime GenAI (__PRECISION__ / __EP__)."""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import onnxruntime_genai as og


def build_prompt(messages):
    lines = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        lines.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    lines.append("<|im_start|>assistant\n")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="__MODEL_DIR__")
    parser.add_argument("--model-name", default="__SERVED_NAME__")
    parser.add_argument("--host", default="__HOST__")
    parser.add_argument("--port", type=int, default=__PORT__)
    parser.add_argument("--max-length", type=int, default=__MAX_LEN__)
    args = parser.parse_args()

    model = og.Model(args.model_dir)
    tokenizer = og.Tokenizer(model)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": args.model_name, "object": "model"}]})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = build_prompt(req.get("messages", []))
            max_tokens = int(req.get("max_tokens", 512))
            temp = float(req.get("temperature", 0.7))

            tokens = tokenizer.encode(prompt)
            params = og.GeneratorParams(model)
            params.set_search_options(
                max_length=min(args.max_length, len(tokens) + max_tokens),
                temperature=temp,
            )
            gen = og.Generator(model, params)
            gen.append_tokens(tokens)
            stream = tokenizer.create_stream()
            out_chunks = []
            while not gen.is_done():
                gen.generate_next_token()
                out_chunks.append(stream.decode(gen.get_next_tokens()[0]))

            text = "".join(out_chunks)
            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": args.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ONNX GenAI OpenAI server listening on http://{args.host}:{args.port}/v1")
    server.serve_forever()


if __name__ == "__main__":
    main()
"#;

const OPENVINO_GENAI_SERVER_TEMPLATE: &str = r#"#!/usr/bin/env python3
"""Generated by PanyaForge — OpenAI-compatible server using openvino_genai.LLMPipeline (device: __DEVICE__, weights: __WEIGHT_FORMAT__)."""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import openvino_genai as ov_genai


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="__MODEL_DIR__")
    parser.add_argument("--device", default="__DEVICE__", help="CPU, GPU (Intel Arc), or NPU")
    parser.add_argument("--model-name", default="__SERVED_NAME__")
    parser.add_argument("--host", default="__HOST__")
    parser.add_argument("--port", type=int, default=__PORT__)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    pipe = ov_genai.LLMPipeline(args.model_dir, args.device)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/v1/models", "/v3/models"):
                self._send_json(200, {"object": "list", "data": [{"id": args.model_name, "object": "model"}]})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/v3/chat/completions"):
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages", [])
            prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant: "
            max_new = int(req.get("max_tokens", args.max_new_tokens))

            config = ov_genai.GenerationConfig()
            config.max_new_tokens = min(max_new, __MAX_LEN__)
            config.temperature = float(req.get("temperature", 0.7))
            text = pipe.generate(prompt, config)

            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": args.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"OpenVINO GenAI ({args.device}) server listening on http://{args.host}:{args.port}/v1")
    server.serve_forever()


if __name__ == "__main__":
    main()
"#;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DetectedPythonEnv, GpuDeviceInfo};

    fn sample_apple_hw() -> HardwareInfo {
        HardwareInfo {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            cpu_cores: 12,
            system_ram_gb: 36.0,
            is_apple_silicon: true,
            has_nvidia_rtx: false,
            has_amd_rocm: false,
            gpus: vec![GpuDeviceInfo {
                vendor: "apple".to_string(),
                name: "Apple M3 Pro Unified GPU".to_string(),
                vram_gb: 27.0,
                compute_capability: Some("metal".to_string()),
                driver_or_cuda: Some("Apple Metal".to_string()),
            }],
            detected_python_envs: vec![DetectedPythonEnv {
                path: "/Users/dev/.data-factory/mlx-venv/bin/python3".to_string(),
                label: "legacy:mlx-venv".to_string(),
                has_mlx: true,
                has_torch: false,
                has_vllm: false,
                has_sglang: false,
                has_trtllm: false,
                has_unsloth: false,
                has_trl: false,
            }],
            available_train_backends: vec!["mlx".to_string()],
            available_serve_engines: vec!["mlx".to_string(), "llama_cpp".to_string(), "ollama".to_string()],
            recommended_train_backend: "mlx".to_string(),
            recommended_serve_engine: "mlx".to_string(),
        }
    }

    fn sample_rtx_hw() -> HardwareInfo {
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
                name: "NVIDIA GeForce RTX 4090".to_string(),
                vram_gb: 24.0,
                compute_capability: Some("8.9".to_string()),
                driver_or_cuda: Some("560.35".to_string()),
            }],
            detected_python_envs: vec![],
            available_train_backends: vec!["unsloth".to_string(), "trl".to_string()],
            available_serve_engines: vec!["vllm".to_string(), "exllama_v2".to_string()],
            recommended_train_backend: "unsloth".to_string(),
            recommended_serve_engine: "vllm".to_string(),
        }
    }

    fn sample_windows_intel_hw() -> HardwareInfo {
        HardwareInfo {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            cpu_cores: 16,
            system_ram_gb: 32.0,
            is_apple_silicon: false,
            has_nvidia_rtx: false,
            has_amd_rocm: false,
            gpus: vec![GpuDeviceInfo {
                vendor: "intel".to_string(),
                name: "Intel Arc Graphics".to_string(),
                vram_gb: 16.0,
                compute_capability: None,
                driver_or_cuda: Some("DirectML / OpenVINO".to_string()),
            }],
            detected_python_envs: vec![],
            available_train_backends: vec![],
            available_serve_engines: vec!["onnx_genai".to_string(), "openvino".to_string()],
            recommended_train_backend: "trl".to_string(),
            recommended_serve_engine: "openvino".to_string(),
        }
    }

    fn assert_common_plan_fields(plan: &DeployArtifactPlan, expected_engine: &str) {
        assert_eq!(plan.engine, expected_engine);
        assert!(!plan.title.is_empty());
        assert!(!plan.target_hardware.is_empty());
        assert!(plan.estimated_vram_gb > 0.0);
        assert!(!plan.quantize_commands.is_empty());
        assert!(!plan.serve_command.is_empty());
        assert!(plan.openai_endpoint.starts_with("http://"));
        assert!(!plan.config_files.is_empty());
        assert!(!plan.notes_en.is_empty());
        assert!(!plan.notes_th.is_empty());
    }

    #[test]
    fn test_build_mlx_plan_with_adapter_and_4bit() {
        let cfg = DeployConfig {
            engine: DeployEngine::Mlx,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            adapter_path: Some("./adapters/thai-lora".to_string()),
            served_model_name: "thai-qwen-7b".to_string(),
            quantization: "4bit".to_string(),
            port: 8088,
            enable_lora: true,
            ..Default::default()
        };

        let plan = build_mlx_plan(&cfg, &sample_apple_hw());
        assert_common_plan_fields(&plan, "mlx");
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("python3 -m mlx_lm fuse") && c.contains("--adapter-path ./adapters/thai-lora")));
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("python3 -m mlx_lm convert") && c.contains("-q --q-bits 4")));
        assert!(plan.serve_command.contains("python3 -m mlx_lm server"));
        assert!(plan.serve_command.contains("--adapter-path ./adapters/thai-lora"));
        assert!(plan.serve_command.contains("--port 8088"));
        assert_eq!(plan.openai_endpoint, "http://127.0.0.1:8088/v1");
        assert!(plan.config_files.contains_key("serve_mlx.sh"));
        assert!(plan.config_files.contains_key("mlx_server_config.json"));
        assert!(plan.docker_command.is_none());
    }

    #[test]
    fn test_build_mlx_plan_8bit_without_adapter() {
        let cfg = DeployConfig {
            engine: DeployEngine::Mlx,
            quantization: "8bit".to_string(),
            adapter_path: None,
            enable_lora: false,
            ..Default::default()
        };

        let plan = build_mlx_plan(&cfg, &sample_rtx_hw());
        assert_common_plan_fields(&plan, "mlx");
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("--q-bits 8")));
        assert!(!plan.serve_command.contains("--adapter-path"));
        assert!(plan.notes_en.iter().any(|n| n.contains("Warning")));
    }

    #[test]
    fn test_build_llamacpp_plan_with_lora_and_q5_k_m() {
        let cfg = DeployConfig {
            engine: DeployEngine::LlamaCpp,
            model_path: "scb10x/typhoon2-8b-instruct".to_string(),
            adapter_path: Some("./adapters/typhoon-lora".to_string()),
            served_model_name: "typhoon-local".to_string(),
            quantization: "q5_k_m".to_string(),
            max_model_len: 16384,
            port: 8081,
            ..Default::default()
        };

        let plan = build_llamacpp_plan(&cfg, &sample_rtx_hw());
        assert_common_plan_fields(&plan, "llama_cpp");
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("convert_hf_to_gguf.py")));
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("llama-quantize") && c.contains("Q5_K_M")));
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("convert_lora_to_gguf.py") && c.contains("./adapters/typhoon-lora")));
        assert!(plan.serve_command.contains("llama-server -m"));
        assert!(plan.serve_command.contains("-c 16384"));
        assert!(plan.serve_command.contains("-ngl 99"));
        assert!(plan.serve_command.contains("--lora"));
        assert!(plan.serve_command.contains("--port 8081"));
        assert_eq!(plan.openai_endpoint, "http://127.0.0.1:8081/v1");
        assert!(plan.config_files.contains_key("run_llamacpp.sh"));
        assert!(plan.docker_command.is_some());
    }

    #[test]
    fn test_build_ollama_plan_generates_modelfile_and_commands() {
        let cfg = DeployConfig {
            engine: DeployEngine::Ollama,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            adapter_path: Some("./adapters/team-lora.gguf".to_string()),
            served_model_name: "panya-team".to_string(),
            max_model_len: 12288,
            port: 11434,
            ..Default::default()
        };

        let plan = build_ollama_plan(&cfg, &sample_apple_hw());
        assert_common_plan_fields(&plan, "ollama");
        let modelfile = plan
            .config_files
            .get("Modelfile")
            .expect("Modelfile must be generated");
        assert!(modelfile.contains("FROM "));
        assert!(modelfile.contains("ADAPTER ./adapters/team-lora.gguf"));
        assert!(modelfile.contains("PARAMETER num_ctx 12288"));
        assert!(modelfile.contains("PARAMETER temperature 0.7"));
        assert!(modelfile.contains("SYSTEM \"\"\""));
        assert!(modelfile.contains("ภาษาไทย"));
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c == "ollama create panya-team -f Modelfile"));
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c == "ollama run panya-team"));
        assert!(plan.serve_command.contains("ollama serve"));
        assert_eq!(plan.openai_endpoint, "http://127.0.0.1:11434/v1");
    }

    #[test]
    fn test_build_exllamav2_plan_fits_large_model_with_q4_kv_cache() {
        let cfg = DeployConfig {
            engine: DeployEngine::ExllamaV2,
            model_path: "Qwen/Qwen2.5-32B-Instruct".to_string(),
            served_model_name: "qwen32b-rtx4090".to_string(),
            quantization: "exl2_4bpw".to_string(),
            gpu_profile: "rtx_4090_24g".to_string(),
            port: 5000,
            ..Default::default()
        };

        let plan = build_exllamav2_plan(&cfg, &sample_rtx_hw());
        assert_common_plan_fields(&plan, "exllama_v2");
        assert!(plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("python3 convert.py -i") && c.contains("-b 4.0")));
        assert!(plan.serve_command.contains("tabbyapi_config.yml"));
        let tabby_cfg = plan
            .config_files
            .get("tabbyapi_config.yml")
            .expect("tabbyapi_config.yml must exist");
        assert!(tabby_cfg.contains("cache_mode: Q4"));
        assert!(tabby_cfg.contains("gpu_split_auto: true"));
        assert!(plan.target_hardware.contains("RTX 4090"));
        assert_eq!(plan.openai_endpoint, "http://127.0.0.1:5000/v1");
        // 32B @ 4bpw + Q4 KV cache should stay compact enough for a single 24 GB RTX 3090/4090.
        assert!(plan.estimated_vram_gb < 24.0);
    }

    #[test]
    fn test_build_onnx_genai_plan_directml_and_cuda() {
        let cfg = DeployConfig {
            engine: DeployEngine::OnnxGenai,
            model_path: "microsoft/Phi-3.5-mini-instruct".to_string(),
            served_model_name: "phi35-edge".to_string(),
            quantization: "int4".to_string(),
            port: 8090,
            ..Default::default()
        };

        // Windows without NVIDIA selects DirectML (-e dml)
        let dml_plan = build_onnx_genai_plan(&cfg, &sample_windows_intel_hw());
        assert_common_plan_fields(&dml_plan, "onnx_genai");
        assert!(dml_plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("python3 -m onnxruntime_genai.models.builder")
                && c.contains("-p int4 -e dml")));
        assert!(dml_plan.config_files.contains_key("onnx_genai_runner.py"));
        assert!(dml_plan.config_files.contains_key("onnx_genai_server.py"));
        assert_eq!(dml_plan.openai_endpoint, "http://127.0.0.1:8090/v1");

        // Linux with RTX selects CUDA (-e cuda)
        let cuda_plan = build_onnx_genai_plan(&cfg, &sample_rtx_hw());
        assert!(cuda_plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("-p int4 -e cuda")));
        assert!(cuda_plan.docker_command.is_some());
    }

    #[test]
    fn test_build_openvino_plan_intel_gpu_and_npu() {
        let mut cfg = DeployConfig {
            engine: DeployEngine::OpenVino,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            served_model_name: "qwen7b-ov".to_string(),
            quantization: "int4_ov".to_string(),
            port: 8000,
            ..Default::default()
        };

        let gpu_plan = build_openvino_plan(&cfg, &sample_windows_intel_hw());
        assert_common_plan_fields(&gpu_plan, "openvino");
        assert!(gpu_plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("optimum-cli export openvino") && c.contains("--weight-format int4")));
        assert!(gpu_plan.serve_command.contains("ovms"));
        assert!(gpu_plan.config_files.contains_key("ovms_config.json"));
        assert!(gpu_plan.config_files.contains_key("graph.pbtxt"));
        assert!(gpu_plan.config_files.contains_key("openvino_genai_server.py"));
        assert!(gpu_plan.config_files["graph.pbtxt"].contains("device: \"GPU\""));
        assert_eq!(gpu_plan.openai_endpoint, "http://127.0.0.1:8000/v3");

        // NPU profile uses channel-wise symmetric int4 flags required by Intel AI Boost NPU.
        cfg.gpu_profile = "intel_npu".to_string();
        let npu_plan = build_openvino_plan(&cfg, &sample_windows_intel_hw());
        assert!(npu_plan
            .quantize_commands
            .iter()
            .any(|c| c.contains("--group-size -1") && c.contains("--ratio 1.0")));
        assert!(npu_plan.config_files["graph.pbtxt"].contains("device: \"NPU\""));
    }

    #[test]
    fn test_shell_quoting_for_paths_with_spaces() {
        let model_with_spaces = "/Users/dev/My Models/Qwen 7B";
        let adapter_with_spaces = "/Users/dev/My Adapters/thai lora";
        let gguf_with_spaces = "/Users/dev/My Models/my model.gguf";

        let mlx_cfg = DeployConfig {
            engine: DeployEngine::Mlx,
            model_path: model_with_spaces.to_string(),
            adapter_path: Some(adapter_with_spaces.to_string()),
            served_model_name: "thai qwen".to_string(),
            enable_lora: true,
            ..Default::default()
        };
        let mlx_plan = build_mlx_plan(&mlx_cfg, &sample_apple_hw());
        assert!(mlx_plan.quantize_commands.iter().any(|c| {
            c.contains("--model '/Users/dev/My Models/Qwen 7B'")
                && c.contains("--adapter-path '/Users/dev/My Adapters/thai lora'")
        }));
        assert!(mlx_plan
            .serve_command
            .contains("--model '/Users/dev/My Models/Qwen 7B' --adapter-path '/Users/dev/My Adapters/thai lora'"));

        let llama_cfg = DeployConfig {
            engine: DeployEngine::LlamaCpp,
            model_path: gguf_with_spaces.to_string(),
            adapter_path: Some(adapter_with_spaces.to_string()),
            served_model_name: "my model".to_string(),
            ..Default::default()
        };
        let llama_plan = build_llamacpp_plan(&llama_cfg, &sample_rtx_hw());
        assert!(llama_plan.quantize_commands.iter().any(|c| {
            c.contains("'/Users/dev/My Adapters/thai lora'")
                && c.contains("--base '/Users/dev/My Models/my model.gguf'")
        }));
        assert!(llama_plan
            .serve_command
            .contains("llama-server -m '/Users/dev/My Models/my model.gguf' --alias 'my model'"));
        assert!(llama_plan
            .docker_command
            .as_deref()
            .is_some_and(|c| c.contains("-m '/models/my model.gguf'")));

        let onnx_cfg = DeployConfig {
            engine: DeployEngine::OnnxGenai,
            model_path: model_with_spaces.to_string(),
            adapter_path: Some(adapter_with_spaces.to_string()),
            served_model_name: "onnx space".to_string(),
            ..Default::default()
        };
        let onnx_plan = build_onnx_genai_plan(&onnx_cfg, &sample_rtx_hw());
        assert!(onnx_plan.quantize_commands[0]
            .contains("'/Users/dev/My Models/Qwen 7B' '/Users/dev/My Adapters/thai lora'"));
        assert!(onnx_plan
            .serve_command
            .contains("--model-name 'onnx space'"));
    }

    #[test]
    fn test_llamacpp_flash_attn_kv_cache_quant_and_metrics() {
        // Constrained 12 GB RTX running quantized GGUF enables --flash-attn on, -ctk q8_0 -ctv q8_0, and --metrics.
        let rtx12_cfg = DeployConfig {
            engine: DeployEngine::LlamaCpp,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            quantization: "q4_k_m".to_string(),
            gpu_profile: "rtx_3060_12g".to_string(),
            ..Default::default()
        };
        let rtx12_plan = build_llamacpp_plan(&rtx12_cfg, &sample_rtx_hw());
        assert!(rtx12_plan.serve_command.contains("--flash-attn on"));
        assert!(rtx12_plan.serve_command.contains("-ctk q8_0"));
        assert!(rtx12_plan.serve_command.contains("-ctv q8_0"));
        assert!(rtx12_plan.serve_command.contains("--metrics"));
        assert!(rtx12_plan.docker_command.as_deref().is_some_and(|c| {
            c.contains("--flash-attn on")
                && c.contains("-ctk q8_0 -ctv q8_0")
                && c.contains("--metrics")
        }));

        // Constrained 16 GB RAM CPU running quantized GGUF also enables KV-cache quant + flash-attn + metrics.
        let mut cpu16_hw = sample_windows_intel_hw();
        cpu16_hw.system_ram_gb = 16.0;
        let cpu16_cfg = DeployConfig {
            engine: DeployEngine::LlamaCpp,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            quantization: "q4_k_m".to_string(),
            gpu_profile: "cpu".to_string(),
            ..Default::default()
        };
        let cpu16_plan = build_llamacpp_plan(&cpu16_cfg, &cpu16_hw);
        assert!(cpu16_plan.serve_command.contains("--flash-attn on"));
        assert!(cpu16_plan.serve_command.contains("-ctk q8_0"));
        assert!(cpu16_plan.serve_command.contains("-ctv q8_0"));
        assert!(cpu16_plan.serve_command.contains("--metrics"));

        // Unconstrained 80 GB H100 with a small 7B model keeps FP16 KV cache while still emitting --flash-attn on and --metrics.
        let h100_cfg = DeployConfig {
            engine: DeployEngine::LlamaCpp,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            quantization: "q4_k_m".to_string(),
            gpu_profile: "h100_80g".to_string(),
            ..Default::default()
        };
        let h100_plan = build_llamacpp_plan(&h100_cfg, &sample_rtx_hw());
        assert!(h100_plan.serve_command.contains("--flash-attn on"));
        assert!(h100_plan.serve_command.contains("--metrics"));
        assert!(!h100_plan.serve_command.contains("-ctk q8_0"));
        assert!(!h100_plan.serve_command.contains("-ctv q8_0"));
    }

    #[test]
    fn test_exllamav2_cache_mode_tuning_12gb_vs_24gb_rtx() {
        let mut hw_12g = sample_rtx_hw();
        hw_12g.gpus[0].name = "NVIDIA GeForce RTX 3060".to_string();
        hw_12g.gpus[0].vram_gb = 12.0;

        // 12 GB RTX: stays on Q4 KV cache to maximize context headroom.
        let cfg_12g = DeployConfig {
            engine: DeployEngine::ExllamaV2,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            quantization: "exl2_4bpw".to_string(),
            gpu_profile: "rtx_3060_12g".to_string(),
            ..Default::default()
        };
        let plan_12g = build_exllamav2_plan(&cfg_12g, &hw_12g);
        assert!(plan_12g.config_files["tabbyapi_config.yml"].contains("cache_mode: Q4"));

        // 24 GB RTX 4090 with 7B model: plenty of headroom -> upgrades to Q8 KV cache.
        let cfg_24g_7b = DeployConfig {
            engine: DeployEngine::ExllamaV2,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            quantization: "exl2_4bpw".to_string(),
            gpu_profile: "rtx_4090_24g".to_string(),
            ..Default::default()
        };
        let plan_24g_7b = build_exllamav2_plan(&cfg_24g_7b, &sample_rtx_hw());
        assert!(plan_24g_7b.config_files["tabbyapi_config.yml"].contains("cache_mode: Q8"));

        // 24 GB RTX 3090 with 24B model: moderate headroom -> upgrades to Q6 KV cache.
        let cfg_24g_24b = DeployConfig {
            engine: DeployEngine::ExllamaV2,
            model_path: "mistralai/Mistral-Small-24B-Instruct".to_string(),
            quantization: "exl2_4bpw".to_string(),
            gpu_profile: "rtx_3090_24g".to_string(),
            ..Default::default()
        };
        let plan_24g_24b = build_exllamav2_plan(&cfg_24g_24b, &sample_rtx_hw());
        assert!(plan_24g_24b.config_files["tabbyapi_config.yml"].contains("cache_mode: Q6"));

        // 32 GB RTX 5090 with 32B model: fits with moderate headroom -> upgrades to Q6 KV cache.
        let cfg_32g_32b = DeployConfig {
            engine: DeployEngine::ExllamaV2,
            model_path: "Qwen/Qwen2.5-32B-Instruct".to_string(),
            quantization: "exl2_4bpw".to_string(),
            gpu_profile: "rtx_5090_32g".to_string(),
            ..Default::default()
        };
        let plan_32g_32b = build_exllamav2_plan(&cfg_32g_32b, &sample_rtx_hw());
        assert!(plan_32g_32b.config_files["tabbyapi_config.yml"].contains("cache_mode: Q6"));
    }

    #[test]
    fn test_mlx_log_level_max_tokens_and_lora_docs() {
        let cfg = DeployConfig {
            engine: DeployEngine::Mlx,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            adapter_path: Some("./adapters/thai-lora".to_string()),
            max_model_len: 16384,
            enable_lora: true,
            ..Default::default()
        };
        let plan = build_mlx_plan(&cfg, &sample_apple_hw());
        assert!(plan.serve_command.contains("--max-tokens 16384"));
        assert!(plan.serve_command.contains("--log-level INFO"));
        let script = &plan.config_files["serve_mlx.sh"];
        assert!(script.contains("DEFAULT_PYTHON=/Users/dev/.data-factory/mlx-venv/bin/python3"));
        assert!(script.contains("PYTHON_BIN=\"${MLX_PYTHON:-${DEFAULT_PYTHON}}\""));
        assert!(script.contains("mlx_lm.lora"));
        assert!(script.contains("--max-tokens 16384"));
        assert!(script.contains("--log-level INFO"));
        assert!(plan.config_files["mlx_server_config.json"].contains("\"log_level\": \"INFO\""));

        // Hostile / spaced Python interpreter path is safely shell-quoted in DEFAULT_PYTHON.
        let mut spaced_hw = sample_apple_hw();
        spaced_hw.detected_python_envs[0].path =
            "/Users/dev/My Venv/$(touch pwned)/python3".to_string();
        let spaced_plan = build_mlx_plan(&cfg, &spaced_hw);
        let spaced_script = &spaced_plan.config_files["serve_mlx.sh"];
        assert!(
            spaced_script
                .contains("DEFAULT_PYTHON='/Users/dev/My Venv/$(touch pwned)/python3'\n"),
            "expected shell-quoted DEFAULT_PYTHON, got:\n{spaced_script}"
        );
        assert!(spaced_script.contains("PYTHON_BIN=\"${MLX_PYTHON:-${DEFAULT_PYTHON}}\""));
    }

    #[test]
    fn test_ollama_modelfile_quotes_and_sanitizes_paths() {
        let cfg = DeployConfig {
            engine: DeployEngine::Ollama,
            model_path: "/Users/dev/My Models/thai model.gguf".to_string(),
            adapter_path: Some("/Users/dev/My Adapters/team lora\nSYSTEM evil.gguf".to_string()),
            served_model_name: "panya-safe".to_string(),
            max_model_len: 16384,
            ..Default::default()
        };
        let plan = build_ollama_plan(&cfg, &sample_apple_hw());
        let modelfile = &plan.config_files["Modelfile"];
        assert!(modelfile.contains("FROM \"/Users/dev/My Models/thai model.gguf\""));
        assert!(modelfile.contains("ADAPTER \"/Users/dev/My Adapters/team lora SYSTEM evil.gguf\""));
        assert!(!modelfile.lines().any(|line| line.trim().starts_with("SYSTEM evil")));
        assert!(modelfile.contains("PARAMETER num_ctx 16384"));
    }
}
