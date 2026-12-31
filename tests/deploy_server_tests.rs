use panyaforge::brain::types::{MemoryKind, RememberRequest};
use panyaforge::brain::{
    create_guest_token, ingest_single_path, remember, sync_memory_to_corpus, TokenPermission,
};
use panyaforge::config::{clean_name, safe_join, StorePaths};
use panyaforge::corpus::license_gate::{LicenseCheckRequest, LicenseDecision, LicenseTier};
use panyaforge::deploy;
use panyaforge::rag::index_brain;
use panyaforge::server::bind_server;
use panyaforge::types::{
    DeployArtifactPlan, DeployConfig, DeployEngine, EvalSample, FinetuneConfig, GpuDeviceInfo,
    HardwareInfo, MessageRecord, PreprocessConfig,
};
use reqwest::StatusCode;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use tempfile::tempdir;

fn make_rtx_4090_hw() -> HardwareInfo {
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
            driver_or_cuda: Some("550.54.15".to_string()),
        }],
        detected_python_envs: Vec::new(),
        available_train_backends: vec!["unsloth".to_string(), "trl".to_string()],
        available_serve_engines: vec![
            "vllm".to_string(),
            "sglang".to_string(),
            "tensorrt_llm".to_string(),
        ],
        recommended_train_backend: "unsloth".to_string(),
        recommended_serve_engine: "vllm".to_string(),
    }
}

fn make_apple_silicon_hw() -> HardwareInfo {
    HardwareInfo {
        os: "macos".to_string(),
        arch: "aarch64".to_string(),
        cpu_cores: 14,
        system_ram_gb: 64.0,
        is_apple_silicon: true,
        has_nvidia_rtx: false,
        has_amd_rocm: false,
        gpus: vec![GpuDeviceInfo {
            vendor: "apple".to_string(),
            name: "Apple M3 Max Unified GPU".to_string(),
            vram_gb: 48.0,
            compute_capability: Some("metal".to_string()),
            driver_or_cuda: Some("Apple Metal / Unified Memory".to_string()),
        }],
        detected_python_envs: Vec::new(),
        available_train_backends: vec!["mlx".to_string()],
        available_serve_engines: vec![
            "mlx".to_string(),
            "llama_cpp".to_string(),
            "ollama".to_string(),
        ],
        recommended_train_backend: "mlx".to_string(),
        recommended_serve_engine: "mlx".to_string(),
    }
}

fn make_amd_rocm_hw() -> HardwareInfo {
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
            name: "AMD Radeon RX 7900 XTX".to_string(),
            vram_gb: 24.0,
            compute_capability: Some("rocm".to_string()),
            driver_or_cuda: Some("ROCm 6.2".to_string()),
        }],
        detected_python_envs: Vec::new(),
        available_train_backends: vec!["trl".to_string()],
        available_serve_engines: vec!["vllm".to_string(), "sglang".to_string()],
        recommended_train_backend: "trl".to_string(),
        recommended_serve_engine: "vllm".to_string(),
    }
}

fn make_intel_cpu_hw() -> HardwareInfo {
    HardwareInfo {
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        cpu_cores: 16,
        system_ram_gb: 32.0,
        is_apple_silicon: false,
        has_nvidia_rtx: false,
        has_amd_rocm: false,
        gpus: Vec::new(),
        detected_python_envs: Vec::new(),
        available_train_backends: Vec::new(),
        available_serve_engines: vec![
            "llama_cpp".to_string(),
            "ollama".to_string(),
            "openvino".to_string(),
            "onnx_genai".to_string(),
        ],
        recommended_train_backend: "trl".to_string(),
        recommended_serve_engine: "llama_cpp".to_string(),
    }
}

fn assert_saved_artifacts_on_disk(
    paths: &StorePaths,
    cfg: &DeployConfig,
    plan: &DeployArtifactPlan,
) {
    assert_eq!(plan.engine, cfg.engine.as_str());
    assert!(!plan.title.is_empty());
    assert!(!plan.target_hardware.is_empty());
    assert!(plan.estimated_vram_gb > 0.0);
    assert!(!plan.serve_command.is_empty());
    assert!(!plan.openai_endpoint.is_empty());
    assert!(!plan.config_files.is_empty());
    assert!(!plan.notes_en.is_empty());
    assert!(!plan.notes_th.is_empty());

    let saved_dir_str = plan
        .saved_dir
        .as_deref()
        .expect("saved_dir must be populated when save_files=true");
    let saved_dir = Path::new(saved_dir_str);
    assert!(
        saved_dir.is_dir(),
        "saved deployment directory does not exist: {}",
        saved_dir.display()
    );

    let expected_dir = paths.deployments.join(format!(
        "{}-{}",
        cfg.engine.as_str(),
        clean_name(&cfg.served_model_name)
    ));
    assert_eq!(saved_dir, expected_dir);

    for (rel_name, expected_content) in &plan.config_files {
        let file_path = safe_join(saved_dir, rel_name).expect("valid relative artifact path");
        assert!(
            file_path.is_file(),
            "expected saved config file missing on disk: {}",
            file_path.display()
        );
        let on_disk = fs::read_to_string(&file_path).expect("read saved config file");
        assert_eq!(
            &on_disk,
            expected_content,
            "saved artifact content mismatch for {}",
            file_path.display()
        );
    }
}

fn seed_sample_session(paths: &StorePaths) {
    let dir = paths.sessions.join("claude-code");
    fs::create_dir_all(&dir).expect("create session source dir");
    let records = [
        MessageRecord {
            source: "claude-code".to_string(),
            session: "sess-thai-rust-01".to_string(),
            role: "user".to_string(),
            text: "ช่วยอธิบายความแตกต่างระหว่าง vLLM กับ SGLang สำหรับรันบน RTX 4090 แบบกระชับหน่อยครับ"
                .to_string(),
            ts: Some("2026-12-26T04:00:00Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some("/workspace/panyaforge".to_string()),
            tool_calls: Vec::new(),
        },
        MessageRecord {
            source: "claude-code".to_string(),
            session: "sess-thai-rust-01".to_string(),
            role: "assistant".to_string(),
            text: "vLLM เด่นเรื่อง PagedAttention, continuous batching และรองรับ dynamic LoRA บน NVIDIA RTX และ AMD ROCm ส่วน SGLang เด่นเรื่อง RadixAttention สำหรับแคชพรอมป์ซ้ำและ structured JSON/tool-calling ที่ความหน่วงต่ำมากครับ"
                .to_string(),
            ts: Some("2026-12-26T04:00:05Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some("/workspace/panyaforge".to_string()),
            tool_calls: Vec::new(),
        },
        MessageRecord {
            source: "claude-code".to_string(),
            session: "sess-thai-rust-02".to_string(),
            role: "user".to_string(),
            text: "How does TensorRT-LLM FP8 compilation work on RTX 4090 Ada GPUs?".to_string(),
            ts: Some("2026-12-26T04:01:00Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some("/workspace/panyaforge".to_string()),
            tool_calls: Vec::new(),
        },
        MessageRecord {
            source: "claude-code".to_string(),
            session: "sess-thai-rust-02".to_string(),
            role: "assistant".to_string(),
            text: "TensorRT-LLM quantizes weights with ModelOpt FP8, compiles an sm_89 engine with trtllm-build using paged KV cache, and serves an OpenAI-compatible API via trtllm-serve."
                .to_string(),
            ts: Some("2026-12-26T04:01:06Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some("/workspace/panyaforge".to_string()),
            tool_calls: Vec::new(),
        },
    ];

    let mut body = String::new();
    for rec in &records {
        body.push_str(&serde_json::to_string(rec).unwrap());
        body.push('\n');
    }
    fs::write(dir.join("sess-thai-rust.jsonl"), body).expect("write seeded session jsonl");
}

#[test]
fn test_all_nine_deploy_engines_rtx_and_apple() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("panyaforge-deploy-test"));
    paths.ensure_dirs().expect("ensure store dirs");

    let rtx_hw = make_rtx_4090_hw();
    let apple_hw = make_apple_silicon_hw();
    let rocm_hw = make_amd_rocm_hw();
    let cpu_hw = make_intel_cpu_hw();

    let mut covered_engines: HashSet<DeployEngine> = HashSet::new();

    // 1a. vLLM — RTX 4090 FP8 + LoRA + tool-calling
    let vllm_4090_cfg = DeployConfig {
        engine: DeployEngine::Vllm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        adapter_path: Some("/adapters/panya-thai-lora".to_string()),
        served_model_name: "panya-vllm-4090".to_string(),
        quantization: "auto".to_string(),
        gpu_profile: "rtx_4090_24g".to_string(),
        enable_lora: true,
        enable_prefix_caching: true,
        enable_tool_calling: true,
        ..DeployConfig::default()
    };
    let vllm_4090 = deploy::plan_deployment(&paths, &vllm_4090_cfg, &rtx_hw, true)
        .expect("vLLM RTX 4090 plan");
    assert_saved_artifacts_on_disk(&paths, &vllm_4090_cfg, &vllm_4090);
    assert!(vllm_4090.target_hardware.contains("RTX 4090"));
    assert!(vllm_4090.serve_command.contains("vllm serve"));
    assert!(vllm_4090.serve_command.contains("--quantization fp8"));
    assert!(vllm_4090.serve_command.contains("--kv-cache-dtype fp8"));
    assert!(vllm_4090.serve_command.contains("--enable-lora"));
    assert!(vllm_4090.serve_command.contains("--lora-modules"));
    assert!(vllm_4090.serve_command.contains("/adapters/panya-thai-lora"));
    assert!(vllm_4090.serve_command.contains("--enable-auto-tool-choice"));
    assert!(vllm_4090.serve_command.contains("--tool-call-parser hermes"));
    assert!(vllm_4090.serve_command.contains("--enable-prefix-caching"));
    let vllm_4090_docker = vllm_4090
        .docker_command
        .as_deref()
        .expect("vLLM RTX 4090 docker command");
    assert!(vllm_4090_docker.contains("vllm/vllm-openai"));
    assert!(vllm_4090_docker.contains("--gpus all"));
    assert!(vllm_4090.config_files.contains_key("serve_vllm.sh"));
    assert!(vllm_4090.config_files.contains_key("docker-compose.vllm.yml"));
    assert!(vllm_4090.config_files.contains_key("vllm_env.env"));
    covered_engines.insert(DeployEngine::Vllm);

    // 1b. vLLM — RTX 3060 12GB AWQ (Ampere sm_86)
    let vllm_3060_cfg = DeployConfig {
        engine: DeployEngine::Vllm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-vllm-3060".to_string(),
        quantization: "auto".to_string(),
        gpu_profile: "rtx_3060_12g".to_string(),
        ..DeployConfig::default()
    };
    let vllm_3060 = deploy::plan_deployment(&paths, &vllm_3060_cfg, &rtx_hw, true)
        .expect("vLLM RTX 3060 plan");
    assert_saved_artifacts_on_disk(&paths, &vllm_3060_cfg, &vllm_3060);
    assert!(vllm_3060.target_hardware.contains("RTX 3060"));
    assert!(vllm_3060.serve_command.contains("--quantization awq"));
    assert!(vllm_3060.serve_command.contains("--enforce-eager"));

    // 1c. vLLM — AMD ROCm
    let vllm_rocm_cfg = DeployConfig {
        engine: DeployEngine::Vllm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-vllm-rocm".to_string(),
        quantization: "auto".to_string(),
        gpu_profile: "rocm".to_string(),
        ..DeployConfig::default()
    };
    let vllm_rocm = deploy::plan_deployment(&paths, &vllm_rocm_cfg, &rocm_hw, true)
        .expect("vLLM AMD ROCm plan");
    assert_saved_artifacts_on_disk(&paths, &vllm_rocm_cfg, &vllm_rocm);
    assert!(vllm_rocm.target_hardware.contains("ROCm"));
    let rocm_docker = vllm_rocm
        .docker_command
        .as_deref()
        .expect("vLLM ROCm docker command");
    assert!(rocm_docker.contains("rocm/vllm"));
    assert!(rocm_docker.contains("/dev/kfd"));
    assert!(rocm_docker.contains("/dev/dri"));

    // 2. SGLang — RTX 5090 FP8 RadixAttention + LoRA
    let sglang_cfg = DeployConfig {
        engine: DeployEngine::Sglang,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        adapter_path: Some("/adapters/sglang-agent-lora".to_string()),
        served_model_name: "panya-sglang-5090".to_string(),
        quantization: "auto".to_string(),
        port: 30000,
        gpu_profile: "rtx_5090_32g".to_string(),
        enable_lora: true,
        enable_prefix_caching: true,
        enable_tool_calling: true,
        ..DeployConfig::default()
    };
    let sglang_plan = deploy::plan_deployment(&paths, &sglang_cfg, &rtx_hw, true)
        .expect("SGLang RTX 5090 plan");
    assert_saved_artifacts_on_disk(&paths, &sglang_cfg, &sglang_plan);
    assert!(sglang_plan.title.contains("RadixAttention"));
    assert!(sglang_plan.target_hardware.contains("RTX 5090"));
    assert!(sglang_plan.serve_command.contains("sglang.launch_server"));
    assert!(sglang_plan.serve_command.contains("--quantization fp8"));
    assert!(sglang_plan.serve_command.contains("--kv-cache-dtype fp8_e5m2"));
    assert!(sglang_plan.serve_command.contains("--lora-paths"));
    assert!(sglang_plan
        .serve_command
        .contains("/adapters/sglang-agent-lora"));
    assert!(sglang_plan.serve_command.contains("--tool-call-parser qwen25"));
    assert!(!sglang_plan.serve_command.contains("--disable-radix-cache"));
    assert!(sglang_plan
        .docker_command
        .as_deref()
        .unwrap_or_default()
        .contains("lmsysorg/sglang:latest"));
    assert!(sglang_plan.config_files.contains_key("serve_sglang.sh"));
    assert!(sglang_plan
        .config_files
        .contains_key("docker-compose.sglang.yml"));
    covered_engines.insert(DeployEngine::Sglang);

    // 3a. TensorRT-LLM — RTX 4090 Ada FP8 + trtllm-build + trtllm-serve
    let trt_4090_cfg = DeployConfig {
        engine: DeployEngine::TensorrtLlm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-trt-4090".to_string(),
        quantization: "auto".to_string(),
        gpu_profile: "rtx_4090_24g".to_string(),
        ..DeployConfig::default()
    };
    let trt_4090 = deploy::plan_deployment(&paths, &trt_4090_cfg, &rtx_hw, true)
        .expect("TensorRT-LLM RTX 4090 plan");
    assert_saved_artifacts_on_disk(&paths, &trt_4090_cfg, &trt_4090);
    assert!(trt_4090.target_hardware.contains("RTX 4090"));
    assert!(trt_4090.target_hardware.contains("sm_89"));
    assert_eq!(trt_4090.quantize_commands.len(), 2);
    assert!(trt_4090.quantize_commands[0].contains("--qformat fp8"));
    assert!(trt_4090.quantize_commands[0].contains("--kv_cache_dtype fp8"));
    assert!(trt_4090.quantize_commands[1].contains("trtllm-build"));
    assert!(trt_4090.serve_command.contains("trtllm-serve"));
    assert!(trt_4090
        .docker_command
        .as_deref()
        .unwrap_or_default()
        .contains("nvcr.io/nvidia/tensorrt-llm/release:latest"));
    assert!(trt_4090
        .config_files
        .contains_key("build_and_serve_trtllm.sh"));
    assert!(trt_4090
        .config_files
        .contains_key("trtllm_extra_llm_api_options.yaml"));
    assert!(trt_4090
        .config_files
        .contains_key("docker-compose.trtllm.yml"));
    covered_engines.insert(DeployEngine::TensorrtLlm);

    // 3b. TensorRT-LLM — RTX 3090 Ampere INT4-AWQ
    let trt_3090_cfg = DeployConfig {
        engine: DeployEngine::TensorrtLlm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-trt-3090".to_string(),
        quantization: "auto".to_string(),
        gpu_profile: "rtx_3090_24g".to_string(),
        ..DeployConfig::default()
    };
    let trt_3090 = deploy::plan_deployment(&paths, &trt_3090_cfg, &rtx_hw, true)
        .expect("TensorRT-LLM RTX 3090 plan");
    assert_saved_artifacts_on_disk(&paths, &trt_3090_cfg, &trt_3090);
    assert!(trt_3090.target_hardware.contains("RTX 3090"));
    assert!(trt_3090.target_hardware.contains("sm_86"));
    assert_eq!(trt_3090.quantize_commands.len(), 2);
    assert!(trt_3090.quantize_commands[0].contains("--qformat int4_awq"));
    assert!(!trt_3090.quantize_commands[0].contains("--qformat fp8"));
    assert!(trt_3090.quantize_commands[1].contains("trtllm-build"));
    assert!(trt_3090.serve_command.contains("trtllm-serve"));

    // 4. MLX — Apple Silicon fuse/convert/server
    let mlx_cfg = DeployConfig {
        engine: DeployEngine::Mlx,
        model_path: "mlx-community/Qwen2.5-7B-Instruct-4bit".to_string(),
        adapter_path: Some("/adapters/apple-mlx-lora".to_string()),
        served_model_name: "panya-mlx-apple".to_string(),
        quantization: "4bit".to_string(),
        port: 8080,
        gpu_profile: "apple_silicon".to_string(),
        enable_lora: true,
        ..DeployConfig::default()
    };
    let mlx_plan = deploy::plan_deployment(&paths, &mlx_cfg, &apple_hw, true)
        .expect("MLX Apple Silicon plan");
    assert_saved_artifacts_on_disk(&paths, &mlx_cfg, &mlx_plan);
    assert!(mlx_plan.target_hardware.contains("Apple M3 Max"));
    assert!(mlx_plan
        .quantize_commands
        .iter()
        .any(|c| c.contains("mlx_lm fuse") && c.contains("/adapters/apple-mlx-lora")));
    assert!(mlx_plan
        .quantize_commands
        .iter()
        .any(|c| c.contains("mlx_lm convert") && c.contains("--q-bits 4")));
    assert!(mlx_plan.serve_command.contains("mlx_lm server"));
    assert!(mlx_plan.serve_command.contains("--adapter-path"));
    assert!(mlx_plan.docker_command.is_none());
    assert!(mlx_plan.config_files.contains_key("mlx_server_config.json"));
    assert!(mlx_plan.config_files.contains_key("serve_mlx.sh"));
    covered_engines.insert(DeployEngine::Mlx);

    // 5. llama.cpp — GGUF quantize + llama-server
    let llamacpp_cfg = DeployConfig {
        engine: DeployEngine::LlamaCpp,
        model_path: "scb10x/typhoon2.1-gemma3-4b".to_string(),
        served_model_name: "panya-gguf-4b".to_string(),
        quantization: "q4_k_m".to_string(),
        port: 8080,
        gpu_profile: "apple_silicon".to_string(),
        ..DeployConfig::default()
    };
    let llamacpp_plan = deploy::plan_deployment(&paths, &llamacpp_cfg, &apple_hw, true)
        .expect("llama.cpp plan");
    assert_saved_artifacts_on_disk(&paths, &llamacpp_cfg, &llamacpp_plan);
    assert!(llamacpp_plan
        .quantize_commands
        .iter()
        .any(|c| c.contains("convert_hf_to_gguf.py")));
    assert!(llamacpp_plan
        .quantize_commands
        .iter()
        .any(|c| c.contains("llama-quantize") && c.contains("Q4_K_M")));
    assert!(llamacpp_plan.serve_command.contains("llama-server"));
    assert!(llamacpp_plan.config_files.contains_key("run_llamacpp.sh"));
    assert!(llamacpp_plan.config_files.contains_key("gguf_quant_guide.txt"));
    covered_engines.insert(DeployEngine::LlamaCpp);

    // 6. Ollama — generates real Modelfile + ollama create
    let ollama_cfg = DeployConfig {
        engine: DeployEngine::Ollama,
        model_path: "scb10x/typhoon2.1-gemma3-4b".to_string(),
        served_model_name: "panya-ollama-thai".to_string(),
        quantization: "q4_k_m".to_string(),
        port: 11434,
        ..DeployConfig::default()
    };
    let ollama_plan = deploy::plan_deployment(&paths, &ollama_cfg, &apple_hw, true)
        .expect("Ollama plan");
    assert_saved_artifacts_on_disk(&paths, &ollama_cfg, &ollama_plan);
    assert!(ollama_plan
        .quantize_commands
        .iter()
        .any(|c| c.contains("ollama create") && c.contains("Modelfile")));
    assert!(ollama_plan.serve_command.contains("ollama serve"));
    let modelfile = ollama_plan
        .config_files
        .get("Modelfile")
        .expect("Ollama plan must generate Modelfile");
    assert!(modelfile.contains("FROM "));
    assert!(modelfile.contains("PARAMETER num_ctx"));
    assert!(modelfile.contains("SYSTEM"));
    assert!(ollama_plan.config_files.contains_key("run_ollama.sh"));
    covered_engines.insert(DeployEngine::Ollama);

    // 7a. ExLlamaV2 — EXL2 4.0bpw + TabbyAPI on 24GB RTX 4090 (headroom -> Q6/Q8 KV cache)
    let exl2_cfg = DeployConfig {
        engine: DeployEngine::ExllamaV2,
        model_path: "Qwen/Qwen2.5-14B-Instruct".to_string(),
        served_model_name: "panya-exl2-14b".to_string(),
        quantization: "exl2_4bpw".to_string(),
        port: 5000,
        gpu_profile: "rtx_4090_24g".to_string(),
        ..DeployConfig::default()
    };
    let exl2_plan = deploy::plan_deployment(&paths, &exl2_cfg, &rtx_hw, true)
        .expect("ExLlamaV2 plan");
    assert_saved_artifacts_on_disk(&paths, &exl2_cfg, &exl2_plan);
    assert!(exl2_plan
        .quantize_commands
        .iter()
        .any(|c| c.contains("convert.py") && c.contains("-b 4.0")));
    assert!(exl2_plan.serve_command.contains("tabbyapi_config.yml"));
    assert!(exl2_plan
        .docker_command
        .as_deref()
        .unwrap_or_default()
        .contains("tabbyapi"));
    let tabby_cfg = exl2_plan
        .config_files
        .get("tabbyapi_config.yml")
        .expect("ExLlamaV2 must generate tabbyapi_config.yml");
    assert!(
        tabby_cfg.contains("cache_mode: Q8") || tabby_cfg.contains("cache_mode: Q6"),
        "expected Q6/Q8 cache_mode on 24GB RTX 4090 with VRAM headroom, got:\n{tabby_cfg}"
    );
    assert!(exl2_plan.config_files.contains_key("run_exllamav2.sh"));
    covered_engines.insert(DeployEngine::ExllamaV2);

    // 7b. ExLlamaV2 — constrained VRAM (12GB RTX 3060 and 32B on 24GB RTX 4090 -> Q4 KV cache)
    let exl2_12g_cfg = DeployConfig {
        engine: DeployEngine::ExllamaV2,
        model_path: "Qwen/Qwen2.5-14B-Instruct".to_string(),
        served_model_name: "panya-exl2-14b-12g".to_string(),
        quantization: "exl2_4bpw".to_string(),
        port: 5000,
        gpu_profile: "rtx_3060_12g".to_string(),
        ..DeployConfig::default()
    };
    let exl2_12g_plan = deploy::plan_deployment(&paths, &exl2_12g_cfg, &rtx_hw, true)
        .expect("ExLlamaV2 12GB RTX 3060 plan");
    assert_saved_artifacts_on_disk(&paths, &exl2_12g_cfg, &exl2_12g_plan);
    let tabby_12g_cfg = exl2_12g_plan
        .config_files
        .get("tabbyapi_config.yml")
        .expect("ExLlamaV2 12GB must generate tabbyapi_config.yml");
    assert!(
        tabby_12g_cfg.contains("cache_mode: Q4"),
        "expected Q4 cache_mode on 12GB RTX 3060, got:\n{tabby_12g_cfg}"
    );

    let exl2_32b_24g_cfg = DeployConfig {
        engine: DeployEngine::ExllamaV2,
        model_path: "Qwen/Qwen2.5-32B-Instruct".to_string(),
        served_model_name: "panya-exl2-32b-24g".to_string(),
        quantization: "exl2_4bpw".to_string(),
        port: 5000,
        gpu_profile: "rtx_4090_24g".to_string(),
        ..DeployConfig::default()
    };
    let exl2_32b_24g_plan = deploy::plan_deployment(&paths, &exl2_32b_24g_cfg, &rtx_hw, true)
        .expect("ExLlamaV2 32B on 24GB RTX 4090 plan");
    assert_saved_artifacts_on_disk(&paths, &exl2_32b_24g_cfg, &exl2_32b_24g_plan);
    let tabby_32b_cfg = exl2_32b_24g_plan
        .config_files
        .get("tabbyapi_config.yml")
        .expect("ExLlamaV2 32B must generate tabbyapi_config.yml");
    assert!(
        tabby_32b_cfg.contains("cache_mode: Q4"),
        "expected Q4 cache_mode for 32B on 24GB RTX 4090, got:\n{tabby_32b_cfg}"
    );

    // 8a. ONNX Runtime GenAI — DirectML INT4 builder
    let onnx_dml_cfg = DeployConfig {
        engine: DeployEngine::OnnxGenai,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-onnx-dml".to_string(),
        quantization: "int4".to_string(),
        gpu_profile: "directml".to_string(),
        ..DeployConfig::default()
    };
    let onnx_dml = deploy::plan_deployment(&paths, &onnx_dml_cfg, &cpu_hw, true)
        .expect("ONNX GenAI DirectML plan");
    assert_saved_artifacts_on_disk(&paths, &onnx_dml_cfg, &onnx_dml);
    assert!(onnx_dml.target_hardware.contains("DirectML"));
    assert!(onnx_dml
        .quantize_commands
        .iter()
        .any(|c| c.contains("onnxruntime_genai.models.builder") && c.contains("-p int4 -e dml")));
    assert!(onnx_dml.config_files.contains_key("onnx_genai_runner.py"));
    assert!(onnx_dml.config_files.contains_key("onnx_genai_server.py"));
    assert!(onnx_dml.docker_command.is_none());
    covered_engines.insert(DeployEngine::OnnxGenai);

    // 8b. ONNX Runtime GenAI — CUDA INT4 builder
    let onnx_cuda_cfg = DeployConfig {
        engine: DeployEngine::OnnxGenai,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-onnx-cuda".to_string(),
        quantization: "int4".to_string(),
        gpu_profile: "rtx_4090_24g".to_string(),
        ..DeployConfig::default()
    };
    let onnx_cuda = deploy::plan_deployment(&paths, &onnx_cuda_cfg, &rtx_hw, true)
        .expect("ONNX GenAI CUDA plan");
    assert_saved_artifacts_on_disk(&paths, &onnx_cuda_cfg, &onnx_cuda);
    assert!(onnx_cuda
        .quantize_commands
        .iter()
        .any(|c| c.contains("onnxruntime_genai.models.builder") && c.contains("-p int4 -e cuda")));
    assert!(onnx_cuda
        .docker_command
        .as_deref()
        .unwrap_or_default()
        .contains("--gpus all"));

    // 9. OpenVINO — INT4 export + OVMS
    let openvino_cfg = DeployConfig {
        engine: DeployEngine::OpenVino,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-openvino-int4".to_string(),
        quantization: "int4_ov".to_string(),
        gpu_profile: "cpu".to_string(),
        ..DeployConfig::default()
    };
    let openvino_plan = deploy::plan_deployment(&paths, &openvino_cfg, &cpu_hw, true)
        .expect("OpenVINO plan");
    assert_saved_artifacts_on_disk(&paths, &openvino_cfg, &openvino_plan);
    assert!(openvino_plan
        .quantize_commands
        .iter()
        .any(|c| c.contains("optimum-cli export openvino") && c.contains("--weight-format int4")));
    assert!(openvino_plan.serve_command.contains("ovms"));
    assert!(openvino_plan.serve_command.contains("ovms_config.json"));
    assert!(openvino_plan.openai_endpoint.ends_with("/v3"));
    assert!(openvino_plan.config_files.contains_key("ovms_config.json"));
    assert!(openvino_plan.config_files.contains_key("graph.pbtxt"));
    assert!(openvino_plan
        .config_files
        .contains_key("openvino_genai_server.py"));
    covered_engines.insert(DeployEngine::OpenVino);

    // Ensure every single one of the 9 engines was covered and persisted.
    assert_eq!(covered_engines.len(), DeployEngine::all().len());
    assert_eq!(covered_engines.len(), 9);
}

#[tokio::test]
async fn test_live_axum_http_server_endpoints_and_csrf_guard() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-store"));
    paths.ensure_dirs().expect("ensure store dirs");
    seed_sample_session(&paths);

    // Empty fake home directory for POST /api/collect so the test never scans host $HOME.
    let fake_home = tmp.path().join("empty-home");
    fs::create_dir_all(&fake_home).expect("create fake home");

    let (addr, listener, router) =
        bind_server(paths.clone(), 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 1. GET / — Pure Rust SSR Studio HTML shell (zero <script>, inline <svg>)
    let html_resp = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(html_resp.status(), StatusCode::OK);
    let html = html_resp.text().await.unwrap();
    let lower_html = html.to_ascii_lowercase();
    assert!(
        html.contains("PanyaForge"),
        "GET / HTML missing expected PanyaForge brand"
    );
    assert!(
        lower_html.contains("<svg"),
        "GET / HTML missing expected inline <svg> visualization"
    );
    assert_eq!(
        lower_html.matches("<script").count(),
        0,
        "GET / Pure Rust SSR HTML must contain ZERO <script tags"
    );
    assert_eq!(
        lower_html.matches("</script").count(),
        0,
        "GET / Pure Rust SSR HTML must contain ZERO </script tags"
    );

    // 2. GET /api/health
    let health_resp = client
        .get(format!("{base}/api/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health: Value = health_resp.json().await.unwrap();
    assert_eq!(health["ok"], Value::Bool(true));
    assert_eq!(health["app"], Value::String("PanyaForge".to_string()));
    assert!(health["version"].as_str().is_some_and(|v| !v.is_empty()));
    assert_eq!(
        health["store"].as_str(),
        Some(paths.root.to_string_lossy().as_ref())
    );

    // 3. GET /api/overview
    let overview_resp = client
        .get(format!("{base}/api/overview"))
        .send()
        .await
        .unwrap();
    assert_eq!(overview_resp.status(), StatusCode::OK);
    let overview: Value = overview_resp.json().await.unwrap();
    assert!(overview["total_sessions"].as_u64().unwrap_or(0) >= 1);
    assert!(overview["total_messages"].as_u64().unwrap_or(0) >= 4);
    assert!(overview["agents"].is_array());
    assert!(overview["recent"].is_array());
    assert!(overview["profile"].is_object());
    assert!(overview["recommendations"].is_array());
    assert!(overview["hardware"].is_object());

    // 4. GET /api/hardware
    let hw_resp = client
        .get(format!("{base}/api/hardware"))
        .send()
        .await
        .unwrap();
    assert_eq!(hw_resp.status(), StatusCode::OK);
    let hw_json: Value = hw_resp.json().await.unwrap();
    assert!(hw_json["os"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(hw_json["arch"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(hw_json["cpu_cores"].as_u64().unwrap_or(0) >= 1);
    assert!(hw_json["system_ram_gb"].as_f64().unwrap_or(0.0) > 0.0);
    assert!(hw_json["recommended_train_backend"].is_string());
    assert!(hw_json["recommended_serve_engine"].is_string());

    // 5. GET /api/finetune/paradigms — asserts all 15 paradigms
    let paradigms_resp = client
        .get(format!("{base}/api/finetune/paradigms"))
        .send()
        .await
        .unwrap();
    assert_eq!(paradigms_resp.status(), StatusCode::OK);
    let paradigms_json: Value = paradigms_resp.json().await.unwrap();
    let paradigms = paradigms_json["paradigms"]
        .as_array()
        .expect("paradigms array");
    assert_eq!(paradigms.len(), 15, "expected 15 fine-tuning paradigms");
    assert!(paradigms_json["methods"].is_array());
    assert!(paradigms_json["backends"].is_array());

    // 6. GET /api/deploy/engines — asserts all 9 engines
    let engines_resp = client
        .get(format!("{base}/api/deploy/engines"))
        .send()
        .await
        .unwrap();
    assert_eq!(engines_resp.status(), StatusCode::OK);
    let engines_json: Value = engines_resp.json().await.unwrap();
    let engines = engines_json["engines"].as_array().expect("engines array");
    assert_eq!(engines.len(), 9, "expected 9 deployment engines");
    assert!(engines_json["recommended_order"].is_array());
    assert!(engines_json["gpu_profiles"].is_array());

    // 7. GET /api/hf/catalog — asserts >= 15 curated models including AWQ and GGUF entries
    let catalog_resp = client
        .get(format!("{base}/api/hf/catalog"))
        .send()
        .await
        .unwrap();
    assert_eq!(catalog_resp.status(), StatusCode::OK);
    let catalog_json: Value = catalog_resp.json().await.unwrap();
    let catalog_models = catalog_json["models"]
        .as_array()
        .expect("hf catalog models array");
    assert!(
        catalog_models.len() >= 15,
        "expected >= 15 curated HF models, got {}",
        catalog_models.len()
    );
    assert!(catalog_models[0]["id"].is_string());
    assert!(catalog_models[0]["downloaded"].is_boolean());
    assert!(
        catalog_models.iter().any(|m| {
            m["id"]
                .as_str()
                .map(|s| s.to_ascii_uppercase().contains("AWQ"))
                .unwrap_or(false)
        }),
        "expected curated HF catalog to include an AWQ entry"
    );
    assert!(
        catalog_models.iter().any(|m| {
            m["id"]
                .as_str()
                .map(|s| s.to_ascii_uppercase().contains("GGUF"))
                .unwrap_or(false)
        }),
        "expected curated HF catalog to include a GGUF entry"
    );

    // 8. GET /api/hf/local
    let local_resp = client
        .get(format!("{base}/api/hf/local"))
        .send()
        .await
        .unwrap();
    assert_eq!(local_resp.status(), StatusCode::OK);
    let local_json: Value = local_resp.json().await.unwrap();
    assert!(local_json["models"].is_array());

    // 9. POST /api/preprocess
    let pre_cfg = PreprocessConfig {
        min_chars: 5,
        min_quality_score: 0.0,
        ..PreprocessConfig::default()
    };
    let pre_resp = client
        .post(format!("{base}/api/preprocess"))
        .json(&pre_cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(pre_resp.status(), StatusCode::OK);
    let pre_json: Value = pre_resp.json().await.unwrap();
    assert!(pre_json["input_records"].as_u64().unwrap_or(0) >= 2);
    assert!(pre_json["output_records"].as_u64().unwrap_or(0) >= 2);
    assert!(pre_json["split_counts"].is_object());
    assert!(pre_json["lang_counts"].is_object());

    // 10. POST /api/deploy/plan for vllm, sglang, tensorrt_llm
    for (engine_id, gpu_profile, expected_cmd_substr) in [
        ("vllm", "rtx_4090_24g", "vllm serve"),
        ("sglang", "rtx_5090_32g", "sglang.launch_server"),
        ("tensorrt_llm", "rtx_4090_24g", "trtllm-serve"),
    ] {
        let plan_resp = client
            .post(format!("{base}/api/deploy/plan"))
            .json(&json!({
                "engine": engine_id,
                "model_path": "Qwen/Qwen2.5-7B-Instruct",
                "served_model_name": format!("live-{engine_id}"),
                "gpu_profile": gpu_profile,
                "quantization": "auto",
                "save_files": true,
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(
            plan_resp.status(),
            StatusCode::OK,
            "POST /api/deploy/plan failed for {engine_id}"
        );
        let plan_json: Value = plan_resp.json().await.unwrap();
        assert_eq!(plan_json["engine"].as_str(), Some(engine_id));
        assert!(plan_json["serve_command"]
            .as_str()
            .unwrap_or_default()
            .contains(expected_cmd_substr));
        assert!(plan_json["config_files"]
            .as_object()
            .is_some_and(|m| !m.is_empty()));
        let saved_dir = plan_json["saved_dir"]
            .as_str()
            .expect("saved_dir string in deploy plan response");
        assert!(
            Path::new(saved_dir).is_dir(),
            "saved_dir from POST /api/deploy/plan does not exist: {saved_dir}"
        );
    }

    // 11. POST /api/postprocess/preview-template for typhoon and chatml
    let sample_messages = json!([
        { "role": "system", "content": "คุณคือผู้ช่วย AI ของ PanyaForge" },
        { "role": "user", "content": "สวัสดีครับ" },
        { "role": "assistant", "content": "สวัสดีครับ ยินดีช่วยเหลือครับ" }
    ]);

    let typhoon_resp = client
        .post(format!("{base}/api/postprocess/preview-template"))
        .json(&json!({
            "template": "typhoon",
            "messages": sample_messages,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(typhoon_resp.status(), StatusCode::OK);
    let typhoon_json: Value = typhoon_resp.json().await.unwrap();
    assert_eq!(typhoon_json["template"].as_str(), Some("typhoon"));
    let typhoon_rendered = typhoon_json["rendered"].as_str().unwrap_or_default();
    assert!(typhoon_rendered.contains("<bos>"));
    assert!(typhoon_rendered.contains("<start_of_turn>user"));
    assert!(typhoon_rendered.contains("<start_of_turn>model"));
    assert!(typhoon_rendered.contains("<end_of_turn>"));
    assert!(typhoon_json["supported_templates"].is_array());

    let chatml_resp = client
        .post(format!("{base}/api/postprocess/preview-template"))
        .json(&json!({
            "template": "chatml",
            "messages": sample_messages,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chatml_resp.status(), StatusCode::OK);
    let chatml_json: Value = chatml_resp.json().await.unwrap();
    assert_eq!(chatml_json["template"].as_str(), Some("chatml"));
    let chatml_rendered = chatml_json["rendered"].as_str().unwrap_or_default();
    assert!(chatml_rendered.contains("<|im_start|>system"));
    assert!(chatml_rendered.contains("<|im_start|>user"));
    assert!(chatml_rendered.contains("<|im_start|>assistant"));
    assert!(chatml_rendered.contains("<|im_end|>"));

    // 12. POST /api/postprocess/eval
    let eval_samples = vec![EvalSample {
        prompt: "สรุปข้อดีของ vLLM".to_string(),
        reference: "vLLM รองรับ PagedAttention และ continuous batching บนการ์ดจอ RTX".to_string(),
        base_output: "vLLM คือโปรแกรมรันโมเดล".to_string(),
        tuned_output: "vLLM รองรับ PagedAttention และ continuous batching บนการ์ดจอ RTX".to_string(),
    }];
    let eval_resp = client
        .post(format!("{base}/api/postprocess/eval"))
        .json(&json!({ "samples": eval_samples }))
        .send()
        .await
        .unwrap();
    assert_eq!(eval_resp.status(), StatusCode::OK);
    let eval_json: Value = eval_resp.json().await.unwrap();
    assert_eq!(eval_json["total"].as_u64(), Some(1));
    assert!(
        eval_json["f1_tuned"].as_f64().unwrap_or(0.0)
            >= eval_json["f1_base"].as_f64().unwrap_or(0.0)
    );
    assert!(
        eval_json["rouge_l_tuned"].as_f64().unwrap_or(0.0)
            >= eval_json["rouge_l_base"].as_f64().unwrap_or(0.0)
    );
    let diffs = eval_json["per_sample_diffs"]
        .as_array()
        .expect("per_sample_diffs array");
    assert_eq!(diffs.len(), 1);
    assert_eq!(diffs[0]["improved"], Value::Bool(true));

    // 13. POST /api/finetune/jobs with dry_run: true -> HTTP 202 Accepted
    let job_cfg = FinetuneConfig {
        dry_run: true,
        ..FinetuneConfig::default()
    };
    let job_resp = client
        .post(format!("{base}/api/finetune/jobs"))
        .json(&job_cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(
        job_resp.status(),
        StatusCode::ACCEPTED,
        "POST /api/finetune/jobs with dry_run=true must return 202 Accepted"
    );
    let job_json: Value = job_resp.json().await.unwrap();
    let job_id = job_json["id"]
        .as_str()
        .expect("finetune job id string")
        .to_string();
    assert!(job_id.starts_with("job-"));
    assert_eq!(job_json["config"]["dry_run"], Value::Bool(true));
    assert!(job_json["log_path"]
        .as_str()
        .is_some_and(|p| !p.is_empty()));

    // Cleanly cancel the dry-run job if still active before tempdir cleanup.
    let _ = client
        .post(format!("{base}/api/finetune/jobs/{job_id}/cancel"))
        .send()
        .await;

    // 14. CSRF / Origin Security Guard on POST /api/collect
    let collect_body = json!({ "home": fake_home.to_string_lossy() });

    for evil_origin in ["http://evil.example.com", "http://localhost.evil.com"] {
        let evil_resp = client
            .post(format!("{base}/api/collect"))
            .header("Origin", evil_origin)
            .json(&collect_body)
            .send()
            .await
            .unwrap();
        assert_eq!(
            evil_resp.status(),
            StatusCode::FORBIDDEN,
            "POST /api/collect with Origin {evil_origin:?} must return 403 Forbidden"
        );
        let err_json: Value = evil_resp.json().await.unwrap();
        assert!(err_json["error"].as_str().is_some_and(|s| !s.is_empty()));
    }

    let ok_resp = client
        .post(format!("{base}/api/collect"))
        .header("Origin", "http://127.0.0.1:7860")
        .json(&collect_body)
        .send()
        .await
        .unwrap();
    assert_eq!(
        ok_resp.status(),
        StatusCode::OK,
        "POST /api/collect with Origin http://127.0.0.1:7860 must succeed"
    );
    let ok_json: Value = ok_resp.json().await.unwrap();
    assert!(ok_json["stats"].is_array());
    assert!(ok_json["profile"].is_object());

    server_task.abort();
}

fn make_rtx_5090_hw() -> HardwareInfo {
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
            name: "NVIDIA GeForce RTX 5090".to_string(),
            vram_gb: 32.0,
            compute_capability: Some("12.0".to_string()),
            driver_or_cuda: Some("570.86".to_string()),
        }],
        detected_python_envs: Vec::new(),
        available_train_backends: vec!["unsloth".to_string(), "trl".to_string()],
        available_serve_engines: vec![
            "vllm".to_string(),
            "sglang".to_string(),
            "tensorrt_llm".to_string(),
        ],
        recommended_train_backend: "unsloth".to_string(),
        recommended_serve_engine: "vllm".to_string(),
    }
}

#[test]
fn test_rtx_blackwell_and_deepseek_reasoning_plans() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("panyaforge-blackwell-r1-test"));
    paths.ensure_dirs().expect("ensure store dirs");

    let rtx_5090_hw = make_rtx_5090_hw();
    let rtx_4090_hw = make_rtx_4090_hw();

    // 1. RTX 5090 Blackwell TensorRT-LLM (7B -> FP8 + trtllm_extra_llm_api_options.yaml)
    let trt_5090_fp8_cfg = DeployConfig {
        engine: DeployEngine::TensorrtLlm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-trt-5090-fp8".to_string(),
        quantization: "auto".to_string(),
        gpu_profile: "rtx_5090_32g".to_string(),
        ..DeployConfig::default()
    };
    let trt_5090_fp8 = deploy::plan_deployment(&paths, &trt_5090_fp8_cfg, &rtx_5090_hw, true)
        .expect("TensorRT-LLM RTX 5090 FP8 plan");
    assert_saved_artifacts_on_disk(&paths, &trt_5090_fp8_cfg, &trt_5090_fp8);
    assert!(trt_5090_fp8.target_hardware.contains("RTX 5090"));
    assert!(trt_5090_fp8.target_hardware.contains("sm_120"));
    assert!(trt_5090_fp8.title.contains("Blackwell"));
    assert_eq!(trt_5090_fp8.quantize_commands.len(), 2);
    assert!(trt_5090_fp8.quantize_commands[0].contains("--qformat fp8"));
    assert!(trt_5090_fp8.quantize_commands[0].contains("--kv_cache_dtype fp8"));
    assert!(trt_5090_fp8.notes_en.iter().any(|n| n.contains("nvfp4")));
    let fp8_yaml = trt_5090_fp8
        .config_files
        .get("trtllm_extra_llm_api_options.yaml")
        .expect("RTX 5090 FP8 plan must generate trtllm_extra_llm_api_options.yaml");
    assert!(fp8_yaml.contains("free_gpu_memory_fraction:"));
    assert!(fp8_yaml.contains("enable_block_reuse:"));

    // 2. RTX 5090 Blackwell TensorRT-LLM (32B auto -> native NVFP4 + extra options YAML)
    let trt_5090_nvfp4_cfg = DeployConfig {
        engine: DeployEngine::TensorrtLlm,
        model_path: "Qwen/Qwen2.5-32B-Instruct".to_string(),
        served_model_name: "panya-trt-5090-nvfp4".to_string(),
        quantization: "auto".to_string(),
        gpu_profile: "rtx_5090_32g".to_string(),
        ..DeployConfig::default()
    };
    let trt_5090_nvfp4 = deploy::plan_deployment(&paths, &trt_5090_nvfp4_cfg, &rtx_5090_hw, true)
        .expect("TensorRT-LLM RTX 5090 NVFP4 plan");
    assert_saved_artifacts_on_disk(&paths, &trt_5090_nvfp4_cfg, &trt_5090_nvfp4);
    assert!(trt_5090_nvfp4.target_hardware.contains("RTX 5090"));
    assert!(trt_5090_nvfp4.target_hardware.contains("sm_120"));
    assert!(trt_5090_nvfp4.title.contains("Blackwell"));
    assert!(trt_5090_nvfp4.title.contains("NVFP4"));
    assert!(trt_5090_nvfp4.quantize_commands[0].contains("--qformat nvfp4"));
    assert!(trt_5090_nvfp4
        .config_files
        .contains_key("trtllm_extra_llm_api_options.yaml"));

    // 3. RTX 4090 Ada requesting nvfp4 -> safe fallback to int4_awq with bilingual warning
    let trt_4090_nvfp4_cfg = DeployConfig {
        engine: DeployEngine::TensorrtLlm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "panya-trt-4090-nvfp4-fallback".to_string(),
        quantization: "nvfp4".to_string(),
        gpu_profile: "rtx_4090_24g".to_string(),
        ..DeployConfig::default()
    };
    let trt_4090_nvfp4 = deploy::plan_deployment(&paths, &trt_4090_nvfp4_cfg, &rtx_4090_hw, true)
        .expect("TensorRT-LLM RTX 4090 nvfp4 fallback plan");
    assert_saved_artifacts_on_disk(&paths, &trt_4090_nvfp4_cfg, &trt_4090_nvfp4);
    assert!(trt_4090_nvfp4.target_hardware.contains("RTX 4090"));
    assert!(trt_4090_nvfp4.target_hardware.contains("sm_89"));
    assert!(trt_4090_nvfp4.quantize_commands[0].contains("--qformat int4_awq"));
    assert!(!trt_4090_nvfp4.quantize_commands[0].contains("--qformat nvfp4"));
    assert!(
        trt_4090_nvfp4
            .notes_en
            .iter()
            .any(|n| n.contains("nvfp4") && n.contains("int4_awq") && n.contains("Blackwell")),
        "expected English NVFP4->int4_awq fallback warning on RTX 4090, got: {:?}",
        trt_4090_nvfp4.notes_en
    );
    assert!(
        trt_4090_nvfp4
            .notes_th
            .iter()
            .any(|n| n.contains("nvfp4") && n.contains("int4_awq")),
        "expected Thai NVFP4->int4_awq fallback warning on RTX 4090, got: {:?}",
        trt_4090_nvfp4.notes_th
    );

    // 4. DeepSeek-R1 reasoning parser flags on vLLM (--reasoning-parser deepseek_r1)
    let vllm_r1_cfg = DeployConfig {
        engine: DeployEngine::Vllm,
        model_path: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B".to_string(),
        served_model_name: "panya-vllm-deepseek-r1".to_string(),
        quantization: "auto".to_string(),
        gpu_profile: "rtx_5090_32g".to_string(),
        ..DeployConfig::default()
    };
    let vllm_r1 = deploy::plan_deployment(&paths, &vllm_r1_cfg, &rtx_5090_hw, true)
        .expect("vLLM DeepSeek-R1 plan");
    assert_saved_artifacts_on_disk(&paths, &vllm_r1_cfg, &vllm_r1);
    assert!(
        vllm_r1
            .serve_command
            .contains("--reasoning-parser deepseek_r1"),
        "expected vLLM serve command to include --reasoning-parser deepseek_r1, got: {}",
        vllm_r1.serve_command
    );
    assert!(vllm_r1
        .docker_command
        .as_deref()
        .unwrap_or_default()
        .contains("--reasoning-parser deepseek_r1"));
    assert!(vllm_r1
        .notes_en
        .iter()
        .any(|n| n.contains("--reasoning-parser deepseek_r1")));

    // 5. DeepSeek-R1 reasoning parser flags on SGLang (--reasoning-parser deepseek-r1)
    let sglang_r1_cfg = DeployConfig {
        engine: DeployEngine::Sglang,
        model_path: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B".to_string(),
        served_model_name: "panya-sglang-deepseek-r1".to_string(),
        quantization: "auto".to_string(),
        port: 30000,
        gpu_profile: "rtx_5090_32g".to_string(),
        ..DeployConfig::default()
    };
    let sglang_r1 = deploy::plan_deployment(&paths, &sglang_r1_cfg, &rtx_5090_hw, true)
        .expect("SGLang DeepSeek-R1 plan");
    assert_saved_artifacts_on_disk(&paths, &sglang_r1_cfg, &sglang_r1);
    assert!(
        sglang_r1
            .serve_command
            .contains("--reasoning-parser deepseek-r1"),
        "expected SGLang serve command to include --reasoning-parser deepseek-r1, got: {}",
        sglang_r1.serve_command
    );
    assert!(sglang_r1
        .docker_command
        .as_deref()
        .unwrap_or_default()
        .contains("--reasoning-parser deepseek-r1"));
    assert!(sglang_r1
        .notes_en
        .iter()
        .any(|n| n.contains("--reasoning-parser deepseek-r1")));
}

#[tokio::test]
async fn test_live_server_validation_and_dry_run_serve_and_export_all() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-validation-store"));
    paths.ensure_dirs().expect("ensure store dirs");
    seed_sample_session(&paths);

    let (addr, listener, router) =
        bind_server(paths.clone(), 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 1. POST /api/deploy/plan with port=0 -> 400 Bad Request
    let bad_port_resp = client
        .post(format!("{base}/api/deploy/plan"))
        .json(&json!({
            "engine": "vllm",
            "model_path": "Qwen/Qwen2.5-7B-Instruct",
            "served_model_name": "invalid-port-model",
            "port": 0,
            "save_files": false,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        bad_port_resp.status(),
        StatusCode::BAD_REQUEST,
        "POST /api/deploy/plan with port=0 must return 400 Bad Request"
    );
    let bad_port_json: Value = bad_port_resp.json().await.unwrap();
    assert!(bad_port_json["error"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // 2. POST /api/deploy/plan with gpu_memory_utilization=1.5 -> 400 Bad Request
    let bad_gpu_util_resp = client
        .post(format!("{base}/api/deploy/plan"))
        .json(&json!({
            "engine": "vllm",
            "model_path": "Qwen/Qwen2.5-7B-Instruct",
            "served_model_name": "invalid-gpu-util-model",
            "gpu_memory_utilization": 1.5,
            "save_files": false,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        bad_gpu_util_resp.status(),
        StatusCode::BAD_REQUEST,
        "POST /api/deploy/plan with gpu_memory_utilization=1.5 must return 400 Bad Request"
    );
    let bad_gpu_util_json: Value = bad_gpu_util_resp.json().await.unwrap();
    assert!(bad_gpu_util_json["error"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // 3. POST /api/finetune/export with epochs=0 -> 400 Bad Request
    let bad_epochs_cfg = FinetuneConfig {
        epochs: 0,
        ..FinetuneConfig::default()
    };
    let bad_epochs_resp = client
        .post(format!("{base}/api/finetune/export"))
        .json(&bad_epochs_cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(
        bad_epochs_resp.status(),
        StatusCode::BAD_REQUEST,
        "POST /api/finetune/export with epochs=0 must return 400 Bad Request"
    );
    let bad_epochs_json: Value = bad_epochs_resp.json().await.unwrap();
    assert!(bad_epochs_json["error"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // 4. POST /api/finetune/export with empty base_model -> 400 Bad Request
    let empty_model_cfg = FinetuneConfig {
        base_model: String::new(),
        ..FinetuneConfig::default()
    };
    let empty_model_resp = client
        .post(format!("{base}/api/finetune/export"))
        .json(&empty_model_cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(
        empty_model_resp.status(),
        StatusCode::BAD_REQUEST,
        "POST /api/finetune/export with empty base_model must return 400 Bad Request"
    );
    let empty_model_json: Value = empty_model_resp.json().await.unwrap();
    assert!(empty_model_json["error"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // 5. Preprocess seeded session, then POST /api/finetune/export-all -> 200 OK with 15 results
    let pre_cfg = PreprocessConfig {
        min_chars: 5,
        min_quality_score: 0.0,
        ..PreprocessConfig::default()
    };
    let pre_resp = client
        .post(format!("{base}/api/preprocess"))
        .json(&pre_cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(pre_resp.status(), StatusCode::OK);

    let export_all_resp = client
        .post(format!("{base}/api/finetune/export-all"))
        .json(&FinetuneConfig::default())
        .send()
        .await
        .unwrap();
    assert_eq!(
        export_all_resp.status(),
        StatusCode::OK,
        "POST /api/finetune/export-all must return 200 OK"
    );
    let export_all_json: Value = export_all_resp.json().await.unwrap();
    let export_results = export_all_json["results"]
        .as_array()
        .expect("export-all response must contain results array");
    assert_eq!(
        export_results.len(),
        15,
        "POST /api/finetune/export-all must return 15 paradigm results"
    );
    let expected_paradigms: HashSet<String> = export_results
        .iter()
        .filter_map(|item| item["paradigm"].as_str().map(str::to_string))
        .collect();
    assert_eq!(expected_paradigms.len(), 15);

    // 6. GET /api/finetune/exports -> 200 OK and lists all 15 exported paradigms
    let exports_resp = client
        .get(format!("{base}/api/finetune/exports"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        exports_resp.status(),
        StatusCode::OK,
        "GET /api/finetune/exports must return 200 OK"
    );
    let exports_json: Value = exports_resp.json().await.unwrap();
    let exports_list = exports_json["exports"]
        .as_array()
        .expect("GET /api/finetune/exports must contain exports array");
    assert_eq!(
        exports_list.len(),
        15,
        "GET /api/finetune/exports must list all 15 exported paradigms"
    );
    let listed_paradigms: HashSet<String> = exports_list
        .iter()
        .filter_map(|item| item["paradigm"].as_str().map(str::to_string))
        .collect();
    assert_eq!(listed_paradigms, expected_paradigms);

    // 7. Save a valid deployment plan, verify POST /api/deploy/serve dry_run=true -> 202 Accepted,
    //    and verify GET /api/deploy/saved -> 200 OK listing the saved deployment bundle.
    let saved_plan_resp = client
        .post(format!("{base}/api/deploy/plan"))
        .json(&json!({
            "engine": "vllm",
            "model_path": "Qwen/Qwen2.5-7B-Instruct",
            "served_model_name": "saved-vllm-4090",
            "gpu_profile": "rtx_4090_24g",
            "quantization": "auto",
            "save_files": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(saved_plan_resp.status(), StatusCode::OK);

    let serve_resp = client
        .post(format!("{base}/api/deploy/serve"))
        .json(&json!({
            "engine": "vllm",
            "model_path": "Qwen/Qwen2.5-7B-Instruct",
            "served_model_name": "dryrun-vllm-4090",
            "host": "127.0.0.1",
            "port": 18080,
            "gpu_profile": "rtx_4090_24g",
            "quantization": "auto",
            "dry_run": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        serve_resp.status(),
        StatusCode::ACCEPTED,
        "POST /api/deploy/serve with dry_run=true must return 202 Accepted"
    );
    let serve_json: Value = serve_resp.json().await.unwrap();
    let serve_id = serve_json["id"]
        .as_str()
        .expect("serve process id string")
        .to_string();
    assert!(!serve_id.is_empty());
    assert_eq!(serve_json["engine"].as_str(), Some("vllm"));
    assert_eq!(serve_json["port"].as_u64(), Some(18080));
    assert!(serve_json["openai_url"]
        .as_str()
        .is_some_and(|u| u.contains("18080")));

    let _ = client
        .post(format!("{base}/api/deploy/serves/{serve_id}/stop"))
        .send()
        .await;

    let saved_resp = client
        .get(format!("{base}/api/deploy/saved"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        saved_resp.status(),
        StatusCode::OK,
        "GET /api/deploy/saved must return 200 OK"
    );
    let saved_json: Value = saved_resp.json().await.unwrap();
    let saved_deployments = saved_json["deployments"]
        .as_array()
        .expect("GET /api/deploy/saved must contain deployments array");
    assert!(
        !saved_deployments.is_empty(),
        "GET /api/deploy/saved must list persisted deployment bundles"
    );
    assert!(
        saved_deployments
            .iter()
            .any(|item| item["name"].as_str() == Some("vllm-saved-vllm-4090")),
        "GET /api/deploy/saved should include vllm-saved-vllm-4090, got: {saved_deployments:?}"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_server_mounts_capabilities_mcp_and_enforces_origin_guard() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-capabilities-origin-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 1. GET /api/capabilities -> 200 OK with second_brain, MCP counts, and governance flags
    let caps_resp = client
        .get(format!("{base}/api/capabilities"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        caps_resp.status(),
        StatusCode::OK,
        "GET /api/capabilities must return 200 OK"
    );
    let caps_json: Value = caps_resp.json().await.unwrap();
    assert_eq!(caps_json["second_brain"], Value::Bool(true));
    assert_eq!(caps_json["mcp"]["streamable_http"].as_str(), Some("/mcp"));
    let tools_count = caps_json["mcp"]["tools_count"].as_u64().unwrap_or(0);
    assert!(
        tools_count >= 60,
        "expected mcp.tools_count >= 60, got {tools_count}"
    );
    let resources_count = caps_json["mcp"]["resources_count"].as_u64().unwrap_or(0);
    assert!(
        resources_count >= 27,
        "expected mcp.resources_count >= 27, got {resources_count}"
    );
    let prompts_count = caps_json["mcp"]["prompts_count"].as_u64().unwrap_or(0);
    assert!(
        prompts_count >= 19,
        "expected mcp.prompts_count >= 19, got {prompts_count}"
    );
    assert_eq!(
        caps_json["governance"]["scoped_guest_tokens"],
        Value::Bool(true),
        "expected governance.scoped_guest_tokens == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["multi_agent_blackboard"],
        Value::Bool(true),
        "expected governance.multi_agent_blackboard == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["incremental_graph_patch"],
        Value::Bool(true),
        "expected governance.incremental_graph_patch == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["live_vault_watcher"],
        Value::Bool(true),
        "expected governance.live_vault_watcher == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["bitemporal_belief_revision"],
        Value::Bool(true),
        "expected governance.bitemporal_belief_revision == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["sleep_consolidation"],
        Value::Bool(true),
        "expected governance.sleep_consolidation == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["procedural_skill_mining"],
        Value::Bool(true),
        "expected governance.procedural_skill_mining == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["maxsim_reranker"],
        Value::Bool(true),
        "expected governance.maxsim_reranker == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["agentic_multihop_planner"],
        Value::Bool(true),
        "expected governance.agentic_multihop_planner == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["raptor_summary_tree"],
        Value::Bool(true),
        "expected governance.raptor_summary_tree == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["code_blast_radius"],
        Value::Bool(true),
        "expected governance.code_blast_radius == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["causal_decision_lineage"],
        Value::Bool(true),
        "expected governance.causal_decision_lineage == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["self_improving_flywheel"],
        Value::Bool(true),
        "expected governance.self_improving_flywheel == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["beyond_paper_benchmark"],
        Value::Bool(true),
        "expected governance.beyond_paper_benchmark == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["studio_beyond_paper_workbench"],
        Value::Bool(true),
        "expected governance.studio_beyond_paper_workbench == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["sync_bundle_and_budget_optimizer"],
        Value::Bool(true),
        "expected governance.sync_bundle_and_budget_optimizer == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["repo_hotspots_and_test_recommender"],
        Value::Bool(true),
        "expected governance.repo_hotspots_and_test_recommender == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["claim_level_citation_verifier"],
        Value::Bool(true),
        "expected governance.claim_level_citation_verifier == true, got: {caps_json}"
    );
    assert_eq!(
        caps_json["governance"]["workflow_miner_and_gap_detector"],
        Value::Bool(true),
        "expected governance.workflow_miner_and_gap_detector == true, got: {caps_json}"
    );

    // 2. GET /mcp/info -> 200 OK with server == "panyaforge"
    let mcp_info_resp = client
        .get(format!("{base}/mcp/info"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        mcp_info_resp.status(),
        StatusCode::OK,
        "GET /mcp/info must return 200 OK"
    );
    let mcp_info_json: Value = mcp_info_resp.json().await.unwrap();
    assert_eq!(mcp_info_json["server"].as_str(), Some("panyaforge"));

    // 3. GET /api/deploy/recommend-second-brain -> 200 OK with recommended_config and plan
    let recommend_resp = client
        .get(format!("{base}/api/deploy/recommend-second-brain"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        recommend_resp.status(),
        StatusCode::OK,
        "GET /api/deploy/recommend-second-brain must return 200 OK"
    );
    let recommend_json: Value = recommend_resp.json().await.unwrap();
    assert!(
        recommend_json["recommended_config"].is_object(),
        "GET /api/deploy/recommend-second-brain must include recommended_config object"
    );
    assert!(
        recommend_json["plan"].is_object(),
        "GET /api/deploy/recommend-second-brain must include plan object"
    );

    // 4. Foreign Origin on POST /mcp and POST /v1/chat/completions -> 403 Forbidden
    let foreign_origin = "https://evil.example.com";

    let mcp_evil_resp = client
        .post(format!("{base}/mcp"))
        .header("Origin", foreign_origin)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        mcp_evil_resp.status(),
        StatusCode::FORBIDDEN,
        "POST /mcp with foreign Origin {foreign_origin:?} must return 403 Forbidden"
    );

    let chat_evil_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("Origin", foreign_origin)
        .json(&json!({
            "model": "panyaforge-second-brain",
            "messages": [{ "role": "user", "content": "hello" }],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        chat_evil_resp.status(),
        StatusCode::FORBIDDEN,
        "POST /v1/chat/completions with foreign Origin {foreign_origin:?} must return 403 Forbidden"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_live_server_scoped_guest_bearer_auth_and_corpus_routes() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-scoped-guest-corpus-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed explicit memories and markdown documents in both "alpha" and "beta" namespaces.
    let alpha_mem = remember(
        &paths,
        RememberRequest {
            content:
                "Alpha namespace architecture decision panya_scope_probe ALPHA_ONLY_MARKER_MEM."
                    .to_string(),
            title: Some("Alpha Scope Architecture Memory".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            tags: vec!["alpha".to_string(), "probe".to_string()],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
    )
    .expect("seed alpha memory");
    sync_memory_to_corpus(&paths, &alpha_mem).expect("sync alpha memory to corpus");

    let beta_mem = remember(
        &paths,
        RememberRequest {
            content:
                "Beta confidential architecture decision panya_scope_probe BETA_RESTRICTED_MARKER_MEM."
                    .to_string(),
            title: Some("Beta Confidential Memory".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            tags: vec!["beta".to_string(), "probe".to_string()],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
    )
    .expect("seed beta memory");
    sync_memory_to_corpus(&paths, &beta_mem).expect("sync beta memory to corpus");

    let docs_dir = tmp.path().join("seeded-docs");
    fs::create_dir_all(&docs_dir).expect("create seeded docs dir");

    let alpha_doc_path = docs_dir.join("alpha_guide.md");
    fs::write(
        &alpha_doc_path,
        "# Alpha Guide\n\nShared query anchor panya_scope_probe with ALPHA_ONLY_MARKER_DOC deployment guide.\n",
    )
    .expect("write alpha_guide.md");
    ingest_single_path(&paths, &alpha_doc_path, "alpha", false)
        .expect("ingest alpha markdown doc");

    let beta_doc_path = docs_dir.join("beta_confidential.md");
    fs::write(
        &beta_doc_path,
        "# Beta Confidential Runbook\n\nShared query anchor panya_scope_probe with BETA_RESTRICTED_MARKER_DOC private notes.\n",
    )
    .expect("write beta_confidential.md");
    ingest_single_path(&paths, &beta_doc_path, "beta", false)
        .expect("ingest beta markdown doc");

    index_brain(&paths).expect("build Hybrid RAG indexes for seeded scopes");

    // 2. Mint a ReadOnly guest token scoped strictly to ["alpha"].
    let guest_token = create_guest_token(
        &paths,
        "alpha-readonly-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create read-only guest token scoped to alpha");
    let guest_bearer = format!("Bearer {}", guest_token.plaintext_token);
    let invalid_bearer = concat!(
        "Bearer ",
        "pf_",
        "tok_",
        "invalid_000000000000000000000000000000000000000000000000000000"
    );

    // 3. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 4. Invalid Bearer token -> 401 Unauthorized on /api/brain/overview and /mcp.
    let invalid_overview_resp = client
        .get(format!("{base}/api/brain/overview"))
        .header("Authorization", invalid_bearer)
        .send()
        .await
        .expect("GET /api/brain/overview with invalid bearer");
    assert_eq!(
        invalid_overview_resp.status(),
        StatusCode::UNAUTHORIZED,
        "GET /api/brain/overview with invalid Bearer token must return 401 Unauthorized"
    );

    let invalid_mcp_resp = client
        .post(format!("{base}/mcp"))
        .header("Authorization", invalid_bearer)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {},
        }))
        .send()
        .await
        .expect("POST /mcp with invalid bearer");
    assert_eq!(
        invalid_mcp_resp.status(),
        StatusCode::UNAUTHORIZED,
        "POST /mcp with invalid Bearer token must return 401 Unauthorized"
    );

    // 5. Valid ReadOnly guest Bearer token on GET /api/brain/overview -> 200 OK with ONLY "alpha" counts.
    let overview_resp = client
        .get(format!("{base}/api/brain/overview"))
        .header("Authorization", &guest_bearer)
        .send()
        .await
        .expect("GET /api/brain/overview with guest bearer");
    assert_eq!(
        overview_resp.status(),
        StatusCode::OK,
        "GET /api/brain/overview with valid ReadOnly guest Bearer token must return 200 OK"
    );
    let overview_json: Value = overview_resp.json().await.expect("parse overview JSON");
    assert_eq!(
        overview_json["memories_count"].as_u64(),
        Some(1),
        "guest overview must count only alpha memory, got: {overview_json}"
    );
    assert_eq!(
        overview_json["documents_count"].as_u64(),
        Some(2),
        "guest overview must count only alpha documents (1 memory doc + 1 markdown doc), got: {overview_json}"
    );
    assert!(
        overview_json["chunks_count"].as_u64().unwrap_or(0) >= 2,
        "guest overview must count alpha chunks, got: {overview_json}"
    );
    let namespaces: Vec<&str> = overview_json["namespaces"]
        .as_array()
        .expect("overview namespaces array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(
        namespaces,
        vec!["alpha"],
        "guest overview must expose only the 'alpha' namespace, got: {namespaces:?}"
    );
    if let Some(active_tokens) = overview_json
        .get("active_guest_tokens_count")
        .and_then(Value::as_u64)
    {
        assert_eq!(
            active_tokens, 0,
            "guest overview must zero governance token counters"
        );
    }

    // 6. Valid ReadOnly guest Bearer token on POST /api/rag/query -> 200 OK, ONLY "alpha" hits, zero "beta" leakage.
    let rag_resp = client
        .post(format!("{base}/api/rag/query"))
        .header("Authorization", &guest_bearer)
        .json(&json!({
            "query": "panya_scope_probe",
            "mode": "hybrid",
            "top_k": 10,
        }))
        .send()
        .await
        .expect("POST /api/rag/query with guest bearer");
    assert_eq!(
        rag_resp.status(),
        StatusCode::OK,
        "POST /api/rag/query with valid ReadOnly guest Bearer token must return 200 OK"
    );
    let rag_json: Value = rag_resp.json().await.expect("parse RAG query JSON");
    let hits = rag_json["hits"].as_array().expect("RAG hits array");
    assert!(
        !hits.is_empty(),
        "expected at least one alpha RAG hit for panya_scope_probe, got: {rag_json}"
    );
    for hit in hits {
        assert_eq!(
            hit["chunk"]["namespace"].as_str(),
            Some("alpha"),
            "guest RAG query leaked non-alpha chunk: {hit}"
        );
        let chunk_text = hit["chunk"]["text"].as_str().unwrap_or_default();
        assert!(
            !chunk_text.contains("BETA_RESTRICTED_MARKER_MEM")
                && !chunk_text.contains("BETA_RESTRICTED_MARKER_DOC"),
            "guest RAG hit text leaked beta content: {chunk_text}"
        );
    }
    let packed_text = rag_json["packed_context"]["text"]
        .as_str()
        .unwrap_or_default();
    assert!(
        packed_text.contains("ALPHA_ONLY_MARKER_MEM")
            || packed_text.contains("ALPHA_ONLY_MARKER_DOC"),
        "guest RAG packed_context should include alpha content, got: {packed_text}"
    );
    assert!(
        !packed_text.contains("BETA_RESTRICTED_MARKER_MEM")
            && !packed_text.contains("BETA_RESTRICTED_MARKER_DOC"),
        "guest RAG packed_context leaked beta content: {packed_text}"
    );

    // 7. Valid ReadOnly guest Bearer token -> 403 Forbidden on POST /api/brain/remember and GET /api/brain/tokens.
    let remember_resp = client
        .post(format!("{base}/api/brain/remember"))
        .header("Authorization", &guest_bearer)
        .json(&json!({
            "title": "Forbidden Guest Write",
            "content": "ReadOnly guest token must be rejected on write endpoints.",
            "namespace": "alpha",
        }))
        .send()
        .await
        .expect("POST /api/brain/remember with ReadOnly guest bearer");
    assert_eq!(
        remember_resp.status(),
        StatusCode::FORBIDDEN,
        "POST /api/brain/remember with ReadOnly guest Bearer token must return 403 Forbidden"
    );

    let tokens_resp = client
        .get(format!("{base}/api/brain/tokens"))
        .header("Authorization", &guest_bearer)
        .send()
        .await
        .expect("GET /api/brain/tokens with ReadOnly guest bearer");
    assert_eq!(
        tokens_resp.status(),
        StatusCode::FORBIDDEN,
        "GET /api/brain/tokens with ReadOnly guest Bearer token must return 403 Forbidden"
    );

    // 8. POST /api/corpus/license-check returns accurate LicenseDecision verdicts.
    let corpus_clean_resp = client
        .post(format!("{base}/api/corpus/license-check"))
        .json(&LicenseCheckRequest {
            dataset_name: "panya/thai-open-wiki".to_string(),
            license: "Apache-2.0".to_string(),
            notes: None,
            allow_share_alike: false,
            allow_non_commercial: false,
            target_use: "finetune_weights".to_string(),
        })
        .send()
        .await
        .expect("POST /api/corpus/license-check clean");
    assert_eq!(
        corpus_clean_resp.status(),
        StatusCode::OK,
        "POST /api/corpus/license-check (Apache-2.0) must return 200 OK"
    );
    let corpus_clean: LicenseDecision = corpus_clean_resp
        .json()
        .await
        .expect("parse clean corpus LicenseDecision");
    assert_eq!(corpus_clean.dataset_name, "panya/thai-open-wiki");
    assert_eq!(corpus_clean.normalized_license, "apache-2.0");
    assert_eq!(corpus_clean.tier, LicenseTier::FreeCommercial);
    assert!(corpus_clean.allowed_for_training);
    assert!(corpus_clean.allowed_for_rag);
    assert!(!corpus_clean.distillation_taint_risk);
    assert!(!corpus_clean.reason_en.is_empty());
    assert!(!corpus_clean.reason_th.is_empty());

    let corpus_tainted_resp = client
        .post(format!("{base}/api/corpus/license-check"))
        .json(&LicenseCheckRequest {
            dataset_name: "synthetic/sharegpt-gpt4-corpus".to_string(),
            license: "MIT".to_string(),
            notes: Some("distilled from gpt-4 outputs under openai terms".to_string()),
            allow_share_alike: false,
            allow_non_commercial: false,
            target_use: "finetune_weights".to_string(),
        })
        .send()
        .await
        .expect("POST /api/corpus/license-check tainted");
    assert_eq!(
        corpus_tainted_resp.status(),
        StatusCode::OK,
        "POST /api/corpus/license-check (tainted) must return 200 OK"
    );
    let corpus_tainted: LicenseDecision = corpus_tainted_resp
        .json()
        .await
        .expect("parse tainted corpus LicenseDecision");
    assert_eq!(corpus_tainted.tier, LicenseTier::Quarantined);
    assert!(!corpus_tainted.allowed_for_training);
    assert!(!corpus_tainted.allowed_for_rag);
    assert!(corpus_tainted.distillation_taint_risk);
    assert!(!corpus_tainted.reason_en.is_empty());
    assert!(!corpus_tainted.reason_th.is_empty());

    let corpus_sa_resp = client
        .post(format!("{base}/api/corpus/license-check"))
        .json(&LicenseCheckRequest {
            dataset_name: "panya/thai-wikipedia-sa".to_string(),
            license: "CC-BY-SA-4.0".to_string(),
            notes: None,
            allow_share_alike: false,
            allow_non_commercial: false,
            target_use: "finetune_weights".to_string(),
        })
        .send()
        .await
        .expect("POST /api/corpus/license-check share-alike");
    assert_eq!(corpus_sa_resp.status(), StatusCode::OK);
    let corpus_sa: LicenseDecision = corpus_sa_resp
        .json()
        .await
        .expect("parse share-alike corpus LicenseDecision");
    assert_eq!(corpus_sa.tier, LicenseTier::ShareAlike);
    assert!(!corpus_sa.allowed_for_training);
    assert!(corpus_sa.allowed_for_rag);
    assert!(!corpus_sa.distillation_taint_risk);

    // 9. POST /api/hf/license-check returns accurate LicenseDecision verdicts.
    let hf_clean_resp = client
        .post(format!("{base}/api/hf/license-check"))
        .json(&json!({
            "repo_id": "scb10x/typhoon2.1-gemma3-4b",
            "card_license": "apache-2.0",
            "card_tags": ["license:apache-2.0", "language:th"],
            "allow_share_alike": false,
            "allow_non_commercial": false,
        }))
        .send()
        .await
        .expect("POST /api/hf/license-check clean");
    assert_eq!(
        hf_clean_resp.status(),
        StatusCode::OK,
        "POST /api/hf/license-check (Apache-2.0) must return 200 OK"
    );
    let hf_clean: LicenseDecision = hf_clean_resp
        .json()
        .await
        .expect("parse clean HF LicenseDecision");
    assert_eq!(hf_clean.dataset_name, "scb10x/typhoon2.1-gemma3-4b");
    assert_eq!(hf_clean.normalized_license, "apache-2.0");
    assert_eq!(hf_clean.tier, LicenseTier::FreeCommercial);
    assert!(hf_clean.allowed_for_training);
    assert!(hf_clean.allowed_for_rag);
    assert!(!hf_clean.distillation_taint_risk);
    assert!(!hf_clean.reason_en.is_empty());
    assert!(!hf_clean.reason_th.is_empty());

    let hf_tainted_resp = client
        .post(format!("{base}/api/hf/license-check"))
        .json(&json!({
            "repo_id": "community/thai-sharegpt-gpt4",
            "card_license": "mit",
            "card_tags": ["license:mit", "gpt-4"],
            "allow_share_alike": true,
            "allow_non_commercial": true,
        }))
        .send()
        .await
        .expect("POST /api/hf/license-check tainted");
    assert_eq!(
        hf_tainted_resp.status(),
        StatusCode::OK,
        "POST /api/hf/license-check (tainted) must return 200 OK"
    );
    let hf_tainted: LicenseDecision = hf_tainted_resp
        .json()
        .await
        .expect("parse tainted HF LicenseDecision");
    assert_eq!(hf_tainted.dataset_name, "community/thai-sharegpt-gpt4");
    assert_eq!(hf_tainted.tier, LicenseTier::Quarantined);
    assert!(!hf_tainted.allowed_for_training);
    assert!(!hf_tainted.allowed_for_rag);
    assert!(hf_tainted.distillation_taint_risk);
    assert!(!hf_tainted.reason_en.is_empty());
    assert!(!hf_tainted.reason_th.is_empty());

    server_task.abort();
}

#[tokio::test]
async fn e2e_live_server_blackboard_scoped_isolation_and_watch_sync() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-blackboard-watch-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Mint ReadOnly and ReadWrite guest tokens scoped strictly to ["alpha"].
    let ro_token = create_guest_token(
        &paths,
        "alpha-readonly-bb-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to alpha");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let rw_token = create_guest_token(
        &paths,
        "alpha-readwrite-bb-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadWrite,
        Some(7),
    )
    .expect("create ReadWrite guest token scoped to alpha");
    let rw_bearer = format!("Bearer {}", rw_token.plaintext_token);

    // 2. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 3. Local admin posts blackboard entries in both "alpha" and "beta" scopes.
    let alpha_post_resp = client
        .post(format!("{base}/api/brain/blackboard"))
        .json(&json!({
            "title": "Alpha Blackboard Handoff",
            "content": "ALPHA_BB_MARKER_ADMIN coordination note for alpha agents.",
            "scope": "alpha",
            "agent": "local-admin",
        }))
        .send()
        .await
        .expect("POST /api/brain/blackboard (alpha) as local admin");
    assert!(
        matches!(
            alpha_post_resp.status(),
            StatusCode::OK | StatusCode::CREATED
        ),
        "admin POST /api/brain/blackboard (alpha) must succeed, got {}",
        alpha_post_resp.status()
    );
    let alpha_post_json: Value = alpha_post_resp
        .json()
        .await
        .expect("parse admin alpha blackboard post JSON");
    let alpha_entry = alpha_post_json.get("entry").unwrap_or(&alpha_post_json);
    let alpha_entry_id = alpha_entry["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .expect("admin alpha blackboard post must return non-empty id");
    assert_eq!(
        alpha_entry["scope"].as_str(),
        Some("alpha"),
        "admin alpha blackboard entry scope mismatch: {alpha_post_json}"
    );

    let beta_post_resp = client
        .post(format!("{base}/api/brain/blackboard"))
        .json(&json!({
            "title": "Beta Confidential Handoff",
            "content": "BETA_BB_RESTRICTED_MARKER private coordination note for beta only.",
            "scope": "beta",
            "agent": "local-admin",
        }))
        .send()
        .await
        .expect("POST /api/brain/blackboard (beta) as local admin");
    assert!(
        matches!(
            beta_post_resp.status(),
            StatusCode::OK | StatusCode::CREATED
        ),
        "admin POST /api/brain/blackboard (beta) must succeed, got {}",
        beta_post_resp.status()
    );
    let beta_post_json: Value = beta_post_resp
        .json()
        .await
        .expect("parse admin beta blackboard post JSON");
    let beta_entry = beta_post_json.get("entry").unwrap_or(&beta_post_json);
    let beta_entry_id = beta_entry["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .expect("admin beta blackboard post must return non-empty id");
    assert_eq!(
        beta_entry["scope"].as_str(),
        Some("beta"),
        "admin beta blackboard entry scope mismatch: {beta_post_json}"
    );

    // 4. ReadOnly guest scoped to ["alpha"] sees ONLY "alpha" on GET /api/brain/blackboard (zero "beta" leakage).
    let ro_list_resp = client
        .get(format!("{base}/api/brain/blackboard"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/blackboard with ReadOnly guest bearer");
    assert_eq!(
        ro_list_resp.status(),
        StatusCode::OK,
        "ReadOnly guest GET /api/brain/blackboard must return 200 OK"
    );
    let ro_list_json: Value = ro_list_resp
        .json()
        .await
        .expect("parse ReadOnly guest blackboard list JSON");
    let ro_entries = ro_list_json
        .as_array()
        .or_else(|| ro_list_json.get("entries").and_then(Value::as_array))
        .expect("GET /api/brain/blackboard must return an entries array");
    assert!(
        !ro_entries.is_empty(),
        "ReadOnly alpha guest must see at least one alpha blackboard entry: {ro_list_json}"
    );
    assert!(
        ro_entries
            .iter()
            .any(|entry| entry["id"].as_str() == Some(alpha_entry_id)),
        "ReadOnly alpha guest missing alpha entry '{alpha_entry_id}': {ro_list_json}"
    );
    for entry in ro_entries {
        assert_eq!(
            entry["scope"].as_str(),
            Some("alpha"),
            "ReadOnly alpha guest leaked non-alpha blackboard entry: {entry}"
        );
        assert_ne!(
            entry["id"].as_str(),
            Some(beta_entry_id),
            "ReadOnly alpha guest leaked beta entry id '{beta_entry_id}': {entry}"
        );
        let content = entry["content"].as_str().unwrap_or_default();
        assert!(
            !content.contains("BETA_BB_RESTRICTED_MARKER"),
            "ReadOnly alpha guest leaked beta blackboard content: {content}"
        );
    }
    let ro_serialized = ro_list_json.to_string();
    assert!(
        !ro_serialized.contains("BETA_BB_RESTRICTED_MARKER"),
        "ReadOnly alpha guest blackboard response leaked beta marker: {ro_serialized}"
    );

    // 5. ReadOnly guest gets 403 Forbidden on POST /api/brain/blackboard and POST /api/brain/watch/sync.
    let ro_post_resp = client
        .post(format!("{base}/api/brain/blackboard"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "title": "Forbidden ReadOnly Post",
            "content": "ReadOnly guest must not write to blackboard.",
            "scope": "alpha",
            "agent": "ro-guest",
        }))
        .send()
        .await
        .expect("POST /api/brain/blackboard with ReadOnly guest bearer");
    assert_eq!(
        ro_post_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly guest POST /api/brain/blackboard must return 403 Forbidden"
    );

    let ro_watch_sync_resp = client
        .post(format!("{base}/api/brain/watch/sync"))
        .header("Authorization", &ro_bearer)
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/brain/watch/sync with ReadOnly guest bearer");
    assert_eq!(
        ro_watch_sync_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly guest POST /api/brain/watch/sync must return 403 Forbidden"
    );

    // 6. ReadWrite guest scoped to ["alpha"] succeeds on POST /api/brain/blackboard with scope "alpha"
    //    and gets 403 Forbidden with scope "beta".
    let rw_alpha_resp = client
        .post(format!("{base}/api/brain/blackboard"))
        .header("Authorization", &rw_bearer)
        .json(&json!({
            "title": "Alpha Guest Follow-up",
            "content": "ALPHA_BB_MARKER_RW_GUEST update posted within authorized alpha scope.",
            "scope": "alpha",
            "agent": "rw-alpha-guest",
        }))
        .send()
        .await
        .expect("POST /api/brain/blackboard (alpha) with ReadWrite guest bearer");
    assert!(
        matches!(
            rw_alpha_resp.status(),
            StatusCode::OK | StatusCode::CREATED
        ),
        "ReadWrite alpha guest POST /api/brain/blackboard (alpha) must succeed, got {}",
        rw_alpha_resp.status()
    );
    let rw_alpha_json: Value = rw_alpha_resp
        .json()
        .await
        .expect("parse ReadWrite alpha blackboard post JSON");
    let rw_alpha_entry = rw_alpha_json.get("entry").unwrap_or(&rw_alpha_json);
    let rw_alpha_entry_id = rw_alpha_entry["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .expect("ReadWrite alpha blackboard post must return non-empty id");
    assert_eq!(
        rw_alpha_entry["scope"].as_str(),
        Some("alpha"),
        "ReadWrite alpha blackboard entry scope mismatch: {rw_alpha_json}"
    );

    let rw_beta_resp = client
        .post(format!("{base}/api/brain/blackboard"))
        .header("Authorization", &rw_bearer)
        .json(&json!({
            "title": "Cross-Scope Beta Write Attempt",
            "content": "ReadWrite alpha guest must be blocked from writing to beta scope.",
            "scope": "beta",
            "agent": "rw-alpha-guest",
        }))
        .send()
        .await
        .expect("POST /api/brain/blackboard (beta) with ReadWrite alpha guest bearer");
    assert_eq!(
        rw_beta_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadWrite alpha guest POST /api/brain/blackboard (beta) must return 403 Forbidden"
    );

    // 7. Confirm ReadOnly alpha guest now sees both alpha entries and still zero beta leakage.
    let ro_list_after_resp = client
        .get(format!("{base}/api/brain/blackboard"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/blackboard after ReadWrite guest post");
    assert_eq!(ro_list_after_resp.status(), StatusCode::OK);
    let ro_list_after_json: Value = ro_list_after_resp
        .json()
        .await
        .expect("parse post-write ReadOnly blackboard list JSON");
    let ro_after_entries = ro_list_after_json
        .as_array()
        .or_else(|| ro_list_after_json.get("entries").and_then(Value::as_array))
        .expect("GET /api/brain/blackboard must return an entries array");
    assert!(
        ro_after_entries
            .iter()
            .any(|entry| entry["id"].as_str() == Some(rw_alpha_entry_id)),
        "ReadOnly alpha guest missing ReadWrite guest alpha entry '{rw_alpha_entry_id}': {ro_list_after_json}"
    );
    assert!(
        ro_after_entries
            .iter()
            .all(|entry| entry["scope"].as_str() == Some("alpha")),
        "ReadOnly alpha guest leaked non-alpha entry after write: {ro_list_after_json}"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_live_server_phase26_bitemporal_time_travel_consolidate_and_skills() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase26-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed decision and procedural memories across both "alpha" and "beta" namespaces.
    let seeded_requests = [
        RememberRequest {
            content: "AlphaPhotonEngine uses RustRuntime for distributed inference ALPHA_P26_MARKER."
                .to_string(),
            title: Some("Alpha Engine Decision".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            tags: vec![
                "alpha".to_string(),
                "engine".to_string(),
                "deploy".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "Step 1: run cargo test for AlphaPhotonEngine. Step 2: verify ALPHA_P26_SKILL_MARKER health probe before rollout."
                .to_string(),
            title: Some("Alpha Deployment Playbook".to_string()),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("alpha".to_string()),
            tags: vec![
                "alpha".to_string(),
                "deploy".to_string(),
                "runbook".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "Always check ALPHA_P26_SKILL_MARKER canary metrics and rollback checklist after deploying AlphaPhotonEngine."
                .to_string(),
            title: Some("Alpha Rollback Checklist".to_string()),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("alpha".to_string()),
            tags: vec![
                "alpha".to_string(),
                "deploy".to_string(),
                "runbook".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "BetaNebulaSecret uses PrivateHsmVault for restricted ledger keys BETA_P26_SECRET_MARKER."
                .to_string(),
            title: Some("Beta Private Engine Decision".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            tags: vec![
                "beta".to_string(),
                "engine".to_string(),
                "deploy".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "Step 1: rotate BetaNebulaSecret keys. Step 2: audit BETA_P26_SECRET_SKILL_MARKER vault access logs."
                .to_string(),
            title: Some("Beta Secret Rotation Playbook".to_string()),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("beta".to_string()),
            tags: vec![
                "beta".to_string(),
                "deploy".to_string(),
                "runbook".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "Always verify BETA_P26_SECRET_SKILL_MARKER HSM quorum before restarting BetaNebulaSecret."
                .to_string(),
            title: Some("Beta HSM Quorum Runbook".to_string()),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("beta".to_string()),
            tags: vec![
                "beta".to_string(),
                "deploy".to_string(),
                "runbook".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
    ];

    for req in seeded_requests {
        let mem = remember(&paths, req).expect("seed phase 26 memory");
        sync_memory_to_corpus(&paths, &mem).expect("sync phase 26 memory to corpus");
    }
    index_brain(&paths).expect("build Hybrid RAG indexes for phase 26 store");

    // 2. Mint ReadOnly and ReadWrite guest tokens scoped strictly to ["alpha"].
    let ro_token = create_guest_token(
        &paths,
        "alpha-readonly-p26-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to alpha");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let rw_token = create_guest_token(
        &paths,
        "alpha-readwrite-p26-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadWrite,
        Some(7),
    )
    .expect("create ReadWrite guest token scoped to alpha");
    let rw_bearer = format!("Bearer {}", rw_token.plaintext_token);

    // 3. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 4. GET /api/graph/bitemporal returns 200 OK (for admin and scoped guest without beta leakage).
    let admin_bitemporal_resp = client
        .get(format!("{base}/api/graph/bitemporal"))
        .send()
        .await
        .expect("GET /api/graph/bitemporal as local admin");
    assert_eq!(
        admin_bitemporal_resp.status(),
        StatusCode::OK,
        "GET /api/graph/bitemporal must return 200 OK"
    );
    let admin_bitemporal_json: Value = admin_bitemporal_resp
        .json()
        .await
        .expect("parse admin GET /api/graph/bitemporal JSON");
    assert!(
        admin_bitemporal_json.is_object(),
        "GET /api/graph/bitemporal must return a JSON object, got: {admin_bitemporal_json}"
    );

    let ro_bitemporal_resp = client
        .get(format!("{base}/api/graph/bitemporal"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/graph/bitemporal with ReadOnly guest bearer");
    assert_eq!(
        ro_bitemporal_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest GET /api/graph/bitemporal must return 200 OK"
    );
    let ro_bitemporal_json: Value = ro_bitemporal_resp
        .json()
        .await
        .expect("parse ReadOnly guest GET /api/graph/bitemporal JSON");
    let ro_bitemporal_serialized = ro_bitemporal_json.to_string();
    assert!(
        !ro_bitemporal_serialized.contains("BETA_P26_SECRET_MARKER")
            && !ro_bitemporal_serialized.contains("BetaNebulaSecret"),
        "ReadOnly alpha guest GET /api/graph/bitemporal leaked beta content: {ro_bitemporal_serialized}"
    );

    // 5. POST /api/graph/time-travel returns 200 OK for ReadOnly guest token scoped to ["alpha"].
    let ro_time_travel_resp = client
        .post(format!("{base}/api/graph/time-travel"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "AlphaPhotonEngine",
            "as_of": "2026-12-31T23:59:59Z",
            "mode": "hybrid",
            "top_k": 10,
        }))
        .send()
        .await
        .expect("POST /api/graph/time-travel with ReadOnly guest bearer");
    assert_eq!(
        ro_time_travel_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/graph/time-travel must return 200 OK"
    );
    let ro_time_travel_json: Value = ro_time_travel_resp
        .json()
        .await
        .expect("parse ReadOnly guest POST /api/graph/time-travel JSON");
    assert!(
        ro_time_travel_json.is_object(),
        "POST /api/graph/time-travel must return a JSON object, got: {ro_time_travel_json}"
    );
    let ro_time_travel_serialized = ro_time_travel_json.to_string();
    assert!(
        !ro_time_travel_serialized.contains("BETA_P26_SECRET_MARKER")
            && !ro_time_travel_serialized.contains("BetaNebulaSecret"),
        "ReadOnly alpha guest POST /api/graph/time-travel leaked beta content: {ro_time_travel_serialized}"
    );

    // 6. POST /api/brain/consolidate returns 403 Forbidden for BOTH ReadOnly and ReadWrite guests,
    //    and 200 OK (dry_run: true) for local admin.
    let ro_consolidate_resp = client
        .post(format!("{base}/api/brain/consolidate"))
        .header("Authorization", &ro_bearer)
        .json(&json!({ "dry_run": true }))
        .send()
        .await
        .expect("POST /api/brain/consolidate with ReadOnly guest bearer");
    assert_eq!(
        ro_consolidate_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly guest POST /api/brain/consolidate must return 403 Forbidden"
    );

    let rw_consolidate_resp = client
        .post(format!("{base}/api/brain/consolidate"))
        .header("Authorization", &rw_bearer)
        .json(&json!({ "dry_run": true }))
        .send()
        .await
        .expect("POST /api/brain/consolidate with ReadWrite guest bearer");
    assert_eq!(
        rw_consolidate_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadWrite guest POST /api/brain/consolidate must return 403 Forbidden"
    );

    let admin_consolidate_dry_resp = client
        .post(format!("{base}/api/brain/consolidate"))
        .json(&json!({ "dry_run": true }))
        .send()
        .await
        .expect("POST /api/brain/consolidate (dry_run=true) as local admin");
    assert_eq!(
        admin_consolidate_dry_resp.status(),
        StatusCode::OK,
        "local admin POST /api/brain/consolidate (dry_run=true) must return 200 OK"
    );
    let admin_consolidate_dry_json: Value = admin_consolidate_dry_resp
        .json()
        .await
        .expect("parse local admin POST /api/brain/consolidate (dry_run=true) JSON");
    assert!(
        admin_consolidate_dry_json.is_object(),
        "POST /api/brain/consolidate must return a JSON object, got: {admin_consolidate_dry_json}"
    );
    if let Some(dry_run_val) = admin_consolidate_dry_json
        .get("dry_run")
        .and_then(Value::as_bool)
    {
        assert!(
            dry_run_val,
            "expected dry_run == true in dry-run consolidation report, got: {admin_consolidate_dry_json}"
        );
    }

    // Commit sleep consolidation as local admin so mined skills from both alpha and beta are persisted.
    let admin_consolidate_commit_resp = client
        .post(format!("{base}/api/brain/consolidate"))
        .json(&json!({ "dry_run": false }))
        .send()
        .await
        .expect("POST /api/brain/consolidate (dry_run=false) as local admin");
    assert_eq!(
        admin_consolidate_commit_resp.status(),
        StatusCode::OK,
        "local admin POST /api/brain/consolidate (dry_run=false) must return 200 OK"
    );

    // 7. GET /api/brain/skills returns 200 OK for scoped guest with zero cross-scope leakage.
    let ro_skills_resp = client
        .get(format!("{base}/api/brain/skills"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/skills with ReadOnly guest bearer");
    assert_eq!(
        ro_skills_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest GET /api/brain/skills must return 200 OK"
    );
    let ro_skills_json: Value = ro_skills_resp
        .json()
        .await
        .expect("parse ReadOnly guest GET /api/brain/skills JSON");
    let ro_skills = ro_skills_json
        .as_array()
        .or_else(|| ro_skills_json.get("skills").and_then(Value::as_array))
        .expect("GET /api/brain/skills must return a skills array");
    for skill in ro_skills {
        if let Some(ns) = skill
            .get("namespace")
            .or_else(|| skill.get("scope"))
            .and_then(Value::as_str)
        {
            assert_eq!(
                ns, "alpha",
                "ReadOnly alpha guest GET /api/brain/skills leaked non-alpha skill: {skill}"
            );
        }
    }
    let ro_skills_serialized = ro_skills_json.to_string();
    assert!(
        !ro_skills_serialized.contains("BETA_P26_SECRET_MARKER")
            && !ro_skills_serialized.contains("BETA_P26_SECRET_SKILL_MARKER")
            && !ro_skills_serialized.contains("BetaNebulaSecret"),
        "ReadOnly alpha guest GET /api/brain/skills leaked beta content: {ro_skills_serialized}"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_live_server_phase27_agentic_rerank_and_raptor_routes() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase27-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed memories and markdown notes across both "alpha" and "beta" namespaces.
    let seeded_memories = [
        RememberRequest {
            content: "AlphaPhotonMesh routes panya_p27_probe queries through AlphaShardRouter with deterministic ALPHA_P27_MEM_MARKER caching."
                .to_string(),
            title: Some("Alpha Photon Mesh Architecture".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            tags: vec![
                "alpha".to_string(),
                "rag".to_string(),
                "architecture".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "AlphaShardRouter enforces panya_p27_probe latency budgets using local MaxSim late interaction ALPHA_P27_MEM_MARKER."
                .to_string(),
            title: Some("Alpha Shard Router Latency Budget".to_string()),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("alpha".to_string()),
            tags: vec![
                "alpha".to_string(),
                "latency".to_string(),
                "rerank".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "BetaVaultCipher stores restricted panya_p27_probe credentials behind BetaLedgerKey BETA_P27_SECRET_MEM_MARKER."
                .to_string(),
            title: Some("Beta Vault Cipher Secret".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            tags: vec![
                "beta".to_string(),
                "secret".to_string(),
                "architecture".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "BetaLedgerKey rotates panya_p27_probe signing certificates inside isolated HSM enclaves BETA_P27_SECRET_MEM_MARKER."
                .to_string(),
            title: Some("Beta Ledger Key Rotation".to_string()),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("beta".to_string()),
            tags: vec![
                "beta".to_string(),
                "secret".to_string(),
                "hsm".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
    ];

    for req in seeded_memories {
        let mem = remember(&paths, req).expect("seed phase 27 memory");
        sync_memory_to_corpus(&paths, &mem).expect("sync phase 27 memory to corpus");
    }

    let docs_dir = tmp.path().join("phase27-notes");
    fs::create_dir_all(&docs_dir).expect("create phase 27 notes dir");

    let alpha_note_a = docs_dir.join("alpha_mesh_overview.md");
    fs::write(
        &alpha_note_a,
        "# Alpha Photon Mesh Overview\n\nAlphaPhotonMesh connects panya_p27_probe indexing pipelines with AlphaShardRouter for ALPHA_P27_DOC_MARKER multi-hop retrieval.\n",
    )
    .expect("write alpha_mesh_overview.md");
    ingest_single_path(&paths, &alpha_note_a, "alpha", false)
        .expect("ingest alpha_mesh_overview.md");

    let alpha_note_b = docs_dir.join("alpha_raptor_summary.md");
    fs::write(
        &alpha_note_b,
        "# Alpha RAPTOR Rollout Notes\n\nHierarchical summaries over panya_p27_probe keep ALPHA_P27_DOC_MARKER context compact across AlphaPhotonMesh clusters.\n",
    )
    .expect("write alpha_raptor_summary.md");
    ingest_single_path(&paths, &alpha_note_b, "alpha", false)
        .expect("ingest alpha_raptor_summary.md");

    let beta_note_a = docs_dir.join("beta_vault_secret.md");
    fs::write(
        &beta_note_a,
        "# Beta Confidential Vault\n\nBetaVaultCipher guards panya_p27_probe private keys with BETA_P27_SECRET_DOC_MARKER hardware attestation.\n",
    )
    .expect("write beta_vault_secret.md");
    ingest_single_path(&paths, &beta_note_a, "beta", false)
        .expect("ingest beta_vault_secret.md");

    let beta_note_b = docs_dir.join("beta_ledger_runbook.md");
    fs::write(
        &beta_note_b,
        "# Beta Confidential Ledger Runbook\n\nBetaLedgerKey audits panya_p27_probe escrow logs with BETA_P27_SECRET_DOC_MARKER strict isolation.\n",
    )
    .expect("write beta_ledger_runbook.md");
    ingest_single_path(&paths, &beta_note_b, "beta", false)
        .expect("ingest beta_ledger_runbook.md");

    index_brain(&paths).expect("build Hybrid RAG indexes for phase 27 store");

    // 2. Mint ReadOnly and ReadWrite guest tokens scoped strictly to ["alpha"].
    let ro_token = create_guest_token(
        &paths,
        "alpha-readonly-p27-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to alpha");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let rw_token = create_guest_token(
        &paths,
        "alpha-readwrite-p27-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadWrite,
        Some(7),
    )
    .expect("create ReadWrite guest token scoped to alpha");
    let rw_bearer = format!("Bearer {}", rw_token.plaintext_token);

    // 3. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 4. POST /api/rag/raptor/build: 403 Forbidden for BOTH ReadOnly and ReadWrite guests,
    //    200 OK for local admin.
    let ro_raptor_build_resp = client
        .post(format!("{base}/api/rag/raptor/build"))
        .header("Authorization", &ro_bearer)
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/rag/raptor/build with ReadOnly guest bearer");
    assert_eq!(
        ro_raptor_build_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly guest POST /api/rag/raptor/build must return 403 Forbidden"
    );

    let rw_raptor_build_resp = client
        .post(format!("{base}/api/rag/raptor/build"))
        .header("Authorization", &rw_bearer)
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/rag/raptor/build with ReadWrite guest bearer");
    assert_eq!(
        rw_raptor_build_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadWrite guest POST /api/rag/raptor/build must return 403 Forbidden"
    );

    let admin_raptor_build_resp = client
        .post(format!("{base}/api/rag/raptor/build"))
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/rag/raptor/build as local admin");
    assert_eq!(
        admin_raptor_build_resp.status(),
        StatusCode::OK,
        "local admin POST /api/rag/raptor/build must return 200 OK"
    );
    let admin_raptor_build_json: Value = admin_raptor_build_resp
        .json()
        .await
        .expect("parse local admin POST /api/rag/raptor/build JSON");
    assert!(
        admin_raptor_build_json.is_object(),
        "POST /api/rag/raptor/build must return a JSON object, got: {admin_raptor_build_json}"
    );

    let assert_no_beta_leakage = |route: &str, payload: &Value| {
        let serialized = payload.to_string();
        for forbidden in [
            "BETA_P27_SECRET_MEM_MARKER",
            "BETA_P27_SECRET_DOC_MARKER",
            "BetaVaultCipher",
            "BetaLedgerKey",
        ] {
            assert!(
                !serialized.contains(forbidden),
                "ReadOnly alpha guest {route} leaked beta marker '{forbidden}': {serialized}"
            );
        }
        for key in ["hits", "results", "nodes"] {
            if let Some(items) = payload.get(key).and_then(Value::as_array) {
                for item in items {
                    if let Some(ns) = item
                        .get("namespace")
                        .or_else(|| item.get("chunk").and_then(|chunk| chunk.get("namespace")))
                        .and_then(Value::as_str)
                    {
                        assert_ne!(
                            ns, "beta",
                            "ReadOnly alpha guest {route} leaked beta namespace in '{key}': {item}"
                        );
                    }
                    if let Some(ns_list) = item.get("namespaces").and_then(Value::as_array) {
                        for ns in ns_list.iter().filter_map(Value::as_str) {
                            assert_ne!(
                                ns, "beta",
                                "ReadOnly alpha guest {route} leaked beta namespace in '{key}.namespaces': {item}"
                            );
                        }
                    }
                }
            }
        }
    };

    // 5. ReadOnly guest scoped to ["alpha"] gets 200 OK on POST /api/rag/agentic with zero beta leakage.
    let ro_agentic_resp = client
        .post(format!("{base}/api/rag/agentic"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "How does AlphaPhotonMesh use panya_p27_probe and AlphaShardRouter?",
            "top_k": 5,
        }))
        .send()
        .await
        .expect("POST /api/rag/agentic with ReadOnly guest bearer");
    assert_eq!(
        ro_agentic_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/rag/agentic must return 200 OK"
    );
    let ro_agentic_json: Value = ro_agentic_resp
        .json()
        .await
        .expect("parse ReadOnly guest POST /api/rag/agentic JSON");
    assert!(
        ro_agentic_json.is_object(),
        "POST /api/rag/agentic must return a JSON object, got: {ro_agentic_json}"
    );
    assert_no_beta_leakage("POST /api/rag/agentic", &ro_agentic_json);

    // 6. ReadOnly guest scoped to ["alpha"] gets 200 OK on POST /api/rag/rerank with zero beta leakage.
    let ro_rerank_resp = client
        .post(format!("{base}/api/rag/rerank"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "panya_p27_probe",
            "top_k": 5,
        }))
        .send()
        .await
        .expect("POST /api/rag/rerank with ReadOnly guest bearer");
    assert_eq!(
        ro_rerank_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/rag/rerank must return 200 OK"
    );
    let ro_rerank_json: Value = ro_rerank_resp
        .json()
        .await
        .expect("parse ReadOnly guest POST /api/rag/rerank JSON");
    assert!(
        ro_rerank_json.is_object(),
        "POST /api/rag/rerank must return a JSON object, got: {ro_rerank_json}"
    );
    assert_no_beta_leakage("POST /api/rag/rerank", &ro_rerank_json);

    // 7. ReadOnly guest scoped to ["alpha"] gets 200 OK on POST /api/rag/raptor/query with zero beta leakage.
    let ro_raptor_query_resp = client
        .post(format!("{base}/api/rag/raptor/query"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "panya_p27_probe",
            "top_k": 5,
        }))
        .send()
        .await
        .expect("POST /api/rag/raptor/query with ReadOnly guest bearer");
    assert_eq!(
        ro_raptor_query_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/rag/raptor/query must return 200 OK"
    );
    let ro_raptor_query_json: Value = ro_raptor_query_resp
        .json()
        .await
        .expect("parse ReadOnly guest POST /api/rag/raptor/query JSON");
    assert!(
        ro_raptor_query_json.is_object(),
        "POST /api/rag/raptor/query must return a JSON object, got: {ro_raptor_query_json}"
    );
    assert_no_beta_leakage("POST /api/rag/raptor/query", &ro_raptor_query_json);

    server_task.abort();
}

#[tokio::test]
async fn e2e_live_server_phase28_code_impact_and_causal_lineage_routes() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase28-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed decision memories across both "alpha" and "beta" namespaces plus sample Rust code files.
    let seeded_memories = [
        RememberRequest {
            content: "We chose DuckDB over SQLite for AlphaAnalyticsEngine because columnar OLAP scans improved panya_p28_probe latency ALPHA_P28_DECISION_MARKER."
                .to_string(),
            title: Some("Alpha DuckDB Analytics Decision".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            tags: vec![
                "alpha".to_string(),
                "duckdb".to_string(),
                "architecture".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "AlphaAuthGuard delegates session validation to auth.rs and DuckDB audit queries for ALPHA_P28_DECISION_MARKER compliance."
                .to_string(),
            title: Some("Alpha Auth Guard Decision".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            tags: vec![
                "alpha".to_string(),
                "auth".to_string(),
                "duckdb".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "BetaVaultLedger chose DuckDB inside isolated HSM enclaves for BetaHsmSigner panya_p28_probe keys BETA_P28_SECRET_DECISION_MARKER."
                .to_string(),
            title: Some("Beta Confidential DuckDB Decision".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            tags: vec![
                "beta".to_string(),
                "duckdb".to_string(),
                "secret".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "BetaHsmSigner enforces strict dual-custody rotation for BetaVaultLedger BETA_P28_SECRET_DECISION_MARKER."
                .to_string(),
            title: Some("Beta HSM Custody Decision".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            tags: vec![
                "beta".to_string(),
                "hsm".to_string(),
                "secret".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
    ];

    for req in seeded_memories {
        let mem = remember(&paths, req).expect("seed phase 28 decision memory");
        sync_memory_to_corpus(&paths, &mem).expect("sync phase 28 memory to corpus");
    }

    let code_dir = tmp.path().join("phase28-code");
    fs::create_dir_all(&code_dir).expect("create phase 28 code dir");

    let alpha_auth = code_dir.join("auth.rs");
    fs::write(
        &alpha_auth,
        "pub fn verify_alpha_token(token: &str) -> bool {\n    !token.is_empty()\n}\n",
    )
    .expect("write auth.rs");
    ingest_single_path(&paths, &alpha_auth, "alpha", false).expect("ingest auth.rs");

    let alpha_router = code_dir.join("router.rs");
    fs::write(
        &alpha_router,
        "use crate::auth::verify_alpha_token;\n\npub fn dispatch_alpha(token: &str) -> bool {\n    verify_alpha_token(token)\n}\n",
    )
    .expect("write router.rs");
    ingest_single_path(&paths, &alpha_router, "alpha", false).expect("ingest router.rs");

    let beta_secret = code_dir.join("beta_vault.rs");
    fs::write(
        &beta_secret,
        "pub fn sign_beta_secret() -> &'static str {\n    \"BETA_P28_SECRET_CODE_MARKER\"\n}\n",
    )
    .expect("write beta_vault.rs");
    ingest_single_path(&paths, &beta_secret, "beta", false).expect("ingest beta_vault.rs");

    index_brain(&paths).expect("build Hybrid RAG indexes for phase 28 store");

    // 2. Mint ReadOnly and ReadWrite guest tokens scoped strictly to ["alpha"].
    let ro_token = create_guest_token(
        &paths,
        "alpha-readonly-p28-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to alpha");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let rw_token = create_guest_token(
        &paths,
        "alpha-readwrite-p28-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadWrite,
        Some(7),
    )
    .expect("create ReadWrite guest token scoped to alpha");
    let rw_bearer = format!("Bearer {}", rw_token.plaintext_token);

    // 3. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 4. POST /api/code/impact/build: 403 Forbidden for BOTH ReadOnly and ReadWrite guests,
    //    200 OK for local admin.
    let ro_impact_build_resp = client
        .post(format!("{base}/api/code/impact/build"))
        .header("Authorization", &ro_bearer)
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/code/impact/build with ReadOnly guest bearer");
    assert_eq!(
        ro_impact_build_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly guest POST /api/code/impact/build must return 403 Forbidden"
    );

    let rw_impact_build_resp = client
        .post(format!("{base}/api/code/impact/build"))
        .header("Authorization", &rw_bearer)
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/code/impact/build with ReadWrite guest bearer");
    assert_eq!(
        rw_impact_build_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadWrite guest POST /api/code/impact/build must return 403 Forbidden"
    );

    let admin_impact_build_resp = client
        .post(format!("{base}/api/code/impact/build"))
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/code/impact/build as local admin");
    assert_eq!(
        admin_impact_build_resp.status(),
        StatusCode::OK,
        "local admin POST /api/code/impact/build must return 200 OK"
    );
    let admin_impact_build_json: Value = admin_impact_build_resp
        .json()
        .await
        .expect("parse local admin POST /api/code/impact/build JSON");
    assert!(
        admin_impact_build_json.is_object(),
        "POST /api/code/impact/build must return a JSON object, got: {admin_impact_build_json}"
    );

    // Build the knowledge graph as local admin so graph-backed causal queries also have full state.
    let admin_graph_build_resp = client
        .post(format!("{base}/api/graph/build"))
        .send()
        .await
        .expect("POST /api/graph/build as local admin");
    assert_eq!(
        admin_graph_build_resp.status(),
        StatusCode::OK,
        "local admin POST /api/graph/build must return 200 OK"
    );

    let assert_no_beta_leakage = |route: &str, payload: &Value| {
        let serialized = payload.to_string();
        for forbidden in [
            "BETA_P28_SECRET_DECISION_MARKER",
            "BETA_P28_SECRET_CODE_MARKER",
            "BetaVaultLedger",
            "BetaHsmSigner",
            "beta_vault.rs",
        ] {
            assert!(
                !serialized.contains(forbidden),
                "ReadOnly alpha guest {route} leaked beta marker '{forbidden}': {serialized}"
            );
        }
        for key in [
            "decisions",
            "chain",
            "lineage",
            "evidence",
            "nodes",
            "results",
            "hits",
        ] {
            if let Some(items) = payload.get(key).and_then(Value::as_array) {
                for item in items {
                    if let Some(ns) = item
                        .get("namespace")
                        .or_else(|| item.get("scope"))
                        .and_then(Value::as_str)
                    {
                        assert_ne!(
                            ns, "beta",
                            "ReadOnly alpha guest {route} leaked beta namespace in '{key}': {item}"
                        );
                    }
                    if let Some(ns_list) = item.get("namespaces").and_then(Value::as_array) {
                        for ns in ns_list.iter().filter_map(Value::as_str) {
                            assert_ne!(
                                ns, "beta",
                                "ReadOnly alpha guest {route} leaked beta namespace in '{key}.namespaces': {item}"
                            );
                        }
                    }
                }
            }
        }
    };

    // 5. Phase 40 hardening: POST /api/code/impact/blast-radius exposes host-repo graph structure
    //    and is restricted to Master/LocalOpen access (403 Forbidden for scoped guests).
    let ro_blast_resp = client
        .post(format!("{base}/api/code/impact/blast-radius"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "target": "auth.rs",
            "max_hops": 3,
        }))
        .send()
        .await
        .expect("POST /api/code/impact/blast-radius with ReadOnly guest bearer");
    assert_eq!(
        ro_blast_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly alpha guest POST /api/code/impact/blast-radius must return 403 Forbidden"
    );

    // 6. POST /api/graph/explain-why returns 200 OK for ReadOnly "alpha" guest with zero "beta" leakage
    //    (both with omitted scope and with explicit "alpha" scope).
    let ro_explain_default_resp = client
        .post(format!("{base}/api/graph/explain-why"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "topic": "DuckDB",
        }))
        .send()
        .await
        .expect("POST /api/graph/explain-why (implicit scope) with ReadOnly guest bearer");
    assert_eq!(
        ro_explain_default_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/graph/explain-why must return 200 OK"
    );
    let ro_explain_default_json: Value = ro_explain_default_resp
        .json()
        .await
        .expect("parse ReadOnly guest POST /api/graph/explain-why JSON");
    assert!(
        ro_explain_default_json.is_object(),
        "POST /api/graph/explain-why must return a JSON object, got: {ro_explain_default_json}"
    );
    assert_no_beta_leakage("POST /api/graph/explain-why", &ro_explain_default_json);

    let ro_explain_scoped_resp = client
        .post(format!("{base}/api/graph/explain-why"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "topic": "DuckDB",
            "scope": "alpha",
        }))
        .send()
        .await
        .expect("POST /api/graph/explain-why (scope=alpha) with ReadOnly guest bearer");
    assert_eq!(
        ro_explain_scoped_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/graph/explain-why (scope=alpha) must return 200 OK"
    );
    let ro_explain_scoped_json: Value = ro_explain_scoped_resp
        .json()
        .await
        .expect("parse ReadOnly guest POST /api/graph/explain-why (scope=alpha) JSON");
    assert!(
        ro_explain_scoped_json.is_object(),
        "POST /api/graph/explain-why (scope=alpha) must return a JSON object, got: {ro_explain_scoped_json}"
    );
    assert_no_beta_leakage(
        "POST /api/graph/explain-why (scope=alpha)",
        &ro_explain_scoped_json,
    );

    // 7. GET /api/graph/decisions returns 200 OK for ReadOnly "alpha" guest with zero "beta" leakage.
    let ro_decisions_resp = client
        .get(format!("{base}/api/graph/decisions"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/graph/decisions with ReadOnly guest bearer");
    assert_eq!(
        ro_decisions_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest GET /api/graph/decisions must return 200 OK"
    );
    let ro_decisions_json: Value = ro_decisions_resp
        .json()
        .await
        .expect("parse ReadOnly guest GET /api/graph/decisions JSON");
    assert!(
        ro_decisions_json.is_object(),
        "GET /api/graph/decisions must return a JSON object, got: {ro_decisions_json}"
    );
    let ro_decisions = ro_decisions_json
        .get("decisions")
        .and_then(Value::as_array)
        .expect("GET /api/graph/decisions must include a decisions array");
    if let Some(count) = ro_decisions_json.get("count").and_then(Value::as_u64) {
        assert_eq!(
            usize::try_from(count).expect("decision count fits in usize"),
            ro_decisions.len(),
            "GET /api/graph/decisions count must match decisions.len(): {ro_decisions_json}"
        );
    }
    assert_no_beta_leakage("GET /api/graph/decisions", &ro_decisions_json);

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase29_flywheel_http_routes_and_guest_scoping() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase29-flywheel-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed memories across "work" and "personal" namespaces and build Hybrid RAG indexes.
    let seeded_memories = [
        RememberRequest {
            content: "Production canary deployments trigger automatic rollback whenever p99 latency exceeds 250ms or HTTP 5xx error rate crosses 1 percent WORK_P29_FLYWHEEL_MARKER."
                .to_string(),
            title: Some("Work Canary Rollback Policy".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("work".to_string()),
            tags: vec![
                "work".to_string(),
                "deployment".to_string(),
                "flywheel".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
        RememberRequest {
            content: "Personal hardware vault recovery codes rotate quarterly inside the private safe PERSONAL_P29_SECRET_MARKER."
                .to_string(),
            title: Some("Personal Vault Recovery Policy".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("personal".to_string()),
            tags: vec![
                "personal".to_string(),
                "vault".to_string(),
                "secret".to_string(),
            ],
            source_agent: Some("test".to_string()),
            ..RememberRequest::default()
        },
    ];

    for req in seeded_memories {
        let mem = remember(&paths, req).expect("seed phase 29 flywheel memory");
        sync_memory_to_corpus(&paths, &mem).expect("sync phase 29 memory to corpus");
    }
    index_brain(&paths).expect("build Hybrid RAG indexes for phase 29 store");

    // 2. Mint ReadWrite and ReadOnly guest tokens scoped strictly to ["work"], and resolve
    //    optional Master bearer token (without mutating process-wide env across parallel tests).
    let rw_token = create_guest_token(
        &paths,
        "work-readwrite-p29-guest",
        vec!["work".to_string()],
        TokenPermission::ReadWrite,
        Some(7),
    )
    .expect("create ReadWrite guest token scoped to work");
    let rw_bearer = format!("Bearer {}", rw_token.plaintext_token);

    let ro_token = create_guest_token(
        &paths,
        "work-readonly-p29-guest",
        vec!["work".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to work");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let master_bearer = panyaforge::brain::tokens::master_token_from_env()
        .map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // 3. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 4. POST /api/bridge/feedback:
    //    - ReadWrite guest succeeds in "work".
    //    - ReadWrite guest is rejected (403) in "personal".
    //    - ReadOnly guest is rejected (403) even in "work".
    //    - Master succeeds in "personal" so GET /api/bridge/feedback can verify scoping.
    let rw_work_resp = client
        .post(format!("{base}/api/bridge/feedback"))
        .header("Authorization", &rw_bearer)
        .json(&json!({
            "kind": "user_correction",
            "query": "When does production canary rollback trigger WORK_P29_FLYWHEEL_MARKER?",
            "namespace": "work",
            "expected_answer": "Automatic rollback triggers above 250ms p99 latency or 1 percent 5xx rate WORK_P29_FLYWHEEL_MARKER.",
            "bad_answer": "Rollback is always manual.",
            "note": "logged by readwrite work guest"
        }))
        .send()
        .await
        .expect("POST /api/bridge/feedback as ReadWrite guest in work");
    assert_eq!(
        rw_work_resp.status(),
        StatusCode::OK,
        "ReadWrite work guest POST /api/bridge/feedback in 'work' must return 200 OK"
    );
    let rw_work_json: Value = rw_work_resp
        .json()
        .await
        .expect("parse ReadWrite guest POST /api/bridge/feedback JSON");
    assert_eq!(rw_work_json["ok"], Value::Bool(true));
    assert_eq!(
        rw_work_json["event"]["namespace"].as_str(),
        Some("work"),
        "logged event namespace must be 'work': {rw_work_json}"
    );
    assert!(
        rw_work_json["event"]["id"]
            .as_str()
            .is_some_and(|id| !id.is_empty()),
        "logged event must include a non-empty id: {rw_work_json}"
    );

    let rw_personal_resp = client
        .post(format!("{base}/api/bridge/feedback"))
        .header("Authorization", &rw_bearer)
        .json(&json!({
            "kind": "user_correction",
            "query": "How often do personal vault keys rotate?",
            "namespace": "personal",
            "expected_answer": "Quarterly.",
        }))
        .send()
        .await
        .expect("POST /api/bridge/feedback as ReadWrite guest in personal");
    assert_eq!(
        rw_personal_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadWrite work guest POST /api/bridge/feedback in 'personal' must return 403 Forbidden"
    );

    let ro_work_resp = client
        .post(format!("{base}/api/bridge/feedback"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "kind": "user_correction",
            "query": "ReadOnly guest attempt in work",
            "namespace": "work",
        }))
        .send()
        .await
        .expect("POST /api/bridge/feedback as ReadOnly guest in work");
    assert_eq!(
        ro_work_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly guest POST /api/bridge/feedback must return 403 Forbidden"
    );

    let master_personal_resp = apply_master(client.post(format!("{base}/api/bridge/feedback")))
        .json(&json!({
            "kind": "wrong_citation",
            "query": "Where are personal recovery codes stored PERSONAL_P29_SECRET_MARKER?",
            "namespace": "personal",
            "expected_answer": "Inside the private safe PERSONAL_P29_SECRET_MARKER.",
            "bad_answer": "Stored in public wiki.",
        }))
        .send()
        .await
        .expect("POST /api/bridge/feedback as Master in personal");
    assert_eq!(
        master_personal_resp.status(),
        StatusCode::OK,
        "Master POST /api/bridge/feedback in 'personal' must return 200 OK"
    );
    let master_personal_json: Value = master_personal_resp
        .json()
        .await
        .expect("parse Master POST /api/bridge/feedback JSON");
    assert_eq!(master_personal_json["ok"], Value::Bool(true));
    assert_eq!(
        master_personal_json["event"]["namespace"].as_str(),
        Some("personal")
    );

    // 5. GET /api/bridge/feedback:
    //    - Guests scoped to ["work"] only see "work" events (zero "personal" leakage).
    //    - Master sees all events across both "work" and "personal".
    for (role, bearer) in [("ReadOnly", &ro_bearer), ("ReadWrite", &rw_bearer)] {
        let guest_fb_resp = client
            .get(format!("{base}/api/bridge/feedback"))
            .header("Authorization", bearer)
            .send()
            .await
            .expect("GET /api/bridge/feedback as guest");
        assert_eq!(
            guest_fb_resp.status(),
            StatusCode::OK,
            "{role} guest GET /api/bridge/feedback must return 200 OK"
        );
        let guest_fb_json: Value = guest_fb_resp
            .json()
            .await
            .expect("parse guest GET /api/bridge/feedback JSON");
        assert_eq!(guest_fb_json["ok"], Value::Bool(true));
        let events = guest_fb_json["events"]
            .as_array()
            .expect("GET /api/bridge/feedback must return events array");
        let count = guest_fb_json["count"]
            .as_u64()
            .expect("GET /api/bridge/feedback must return count");
        assert_eq!(
            usize::try_from(count).expect("feedback count fits in usize"),
            events.len(),
            "{role} guest GET /api/bridge/feedback count must match events.len(): {guest_fb_json}"
        );
        assert!(
            !events.is_empty(),
            "{role} guest GET /api/bridge/feedback must return seeded 'work' event"
        );
        assert!(
            events
                .iter()
                .all(|ev| ev["namespace"].as_str() == Some("work")),
            "{role} guest GET /api/bridge/feedback leaked non-work event: {guest_fb_json}"
        );
        let serialized = guest_fb_json.to_string();
        assert!(
            !serialized.contains("PERSONAL_P29_SECRET_MARKER"),
            "{role} guest GET /api/bridge/feedback leaked personal marker: {serialized}"
        );

        let guest_personal_fb_resp = client
            .get(format!("{base}/api/bridge/feedback?namespace=personal"))
            .header("Authorization", bearer)
            .send()
            .await
            .expect("GET /api/bridge/feedback?namespace=personal as guest");
        assert_eq!(
            guest_personal_fb_resp.status(),
            StatusCode::FORBIDDEN,
            "{role} work guest GET /api/bridge/feedback?namespace=personal must return 403 Forbidden"
        );
    }

    let master_fb_resp = apply_master(client.get(format!("{base}/api/bridge/feedback")))
        .send()
        .await
        .expect("GET /api/bridge/feedback as Master");
    assert_eq!(
        master_fb_resp.status(),
        StatusCode::OK,
        "Master GET /api/bridge/feedback must return 200 OK"
    );
    let master_fb_json: Value = master_fb_resp
        .json()
        .await
        .expect("parse Master GET /api/bridge/feedback JSON");
    assert_eq!(master_fb_json["ok"], Value::Bool(true));
    let master_events = master_fb_json["events"]
        .as_array()
        .expect("Master GET /api/bridge/feedback must return events array");
    assert!(
        master_events.len() >= 2,
        "Master GET /api/bridge/feedback must include both work and personal events: {master_fb_json}"
    );
    assert!(
        master_events
            .iter()
            .any(|ev| ev["namespace"].as_str() == Some("work")),
        "Master GET /api/bridge/feedback missing 'work' event: {master_fb_json}"
    );
    assert!(
        master_events
            .iter()
            .any(|ev| ev["namespace"].as_str() == Some("personal")),
        "Master GET /api/bridge/feedback missing 'personal' event: {master_fb_json}"
    );

    // 6. POST /api/bridge/flywheel/run:
    //    - Both ReadWrite and ReadOnly guests get 403 Forbidden.
    //    - Master gets 200 OK with valid report.entry.cycle_id.
    for (role, bearer) in [("ReadWrite", &rw_bearer), ("ReadOnly", &ro_bearer)] {
        let guest_run_resp = client
            .post(format!("{base}/api/bridge/flywheel/run"))
            .header("Authorization", bearer)
            .json(&json!({ "namespace": "work" }))
            .send()
            .await
            .expect("POST /api/bridge/flywheel/run as guest");
        assert_eq!(
            guest_run_resp.status(),
            StatusCode::FORBIDDEN,
            "{role} guest POST /api/bridge/flywheel/run must return 403 Forbidden"
        );
    }

    let run_work_resp = apply_master(client.post(format!("{base}/api/bridge/flywheel/run")))
        .json(&json!({
            "namespace": "work",
            "write_datasets": false,
            "dry_run": false,
        }))
        .send()
        .await
        .expect("POST /api/bridge/flywheel/run (work) as Master");
    assert_eq!(
        run_work_resp.status(),
        StatusCode::OK,
        "Master POST /api/bridge/flywheel/run (work) must return 200 OK"
    );
    let run_work_json: Value = run_work_resp
        .json()
        .await
        .expect("parse Master POST /api/bridge/flywheel/run (work) JSON");
    assert_eq!(run_work_json["ok"], Value::Bool(true));
    let work_cycle_id = run_work_json["report"]["entry"]["cycle_id"]
        .as_str()
        .expect("POST /api/bridge/flywheel/run must return report.entry.cycle_id")
        .to_string();
    assert!(
        !work_cycle_id.is_empty(),
        "report.entry.cycle_id must be non-empty: {run_work_json}"
    );

    let run_personal_resp = apply_master(client.post(format!("{base}/api/bridge/flywheel/run")))
        .json(&json!({
            "namespace": "personal",
            "write_datasets": false,
            "dry_run": false,
        }))
        .send()
        .await
        .expect("POST /api/bridge/flywheel/run (personal) as Master");
    assert_eq!(
        run_personal_resp.status(),
        StatusCode::OK,
        "Master POST /api/bridge/flywheel/run (personal) must return 200 OK"
    );
    let run_personal_json: Value = run_personal_resp
        .json()
        .await
        .expect("parse Master POST /api/bridge/flywheel/run (personal) JSON");
    let personal_cycle_id = run_personal_json["report"]["entry"]["cycle_id"]
        .as_str()
        .expect("POST /api/bridge/flywheel/run (personal) must return report.entry.cycle_id")
        .to_string();
    assert!(!personal_cycle_id.is_empty());

    let run_global_resp = apply_master(client.post(format!("{base}/api/bridge/flywheel/run")))
        .json(&json!({
            "write_datasets": false,
            "dry_run": false,
        }))
        .send()
        .await
        .expect("POST /api/bridge/flywheel/run (global) as Master");
    assert_eq!(
        run_global_resp.status(),
        StatusCode::OK,
        "Master POST /api/bridge/flywheel/run (global) must return 200 OK"
    );
    let run_global_json: Value = run_global_resp
        .json()
        .await
        .expect("parse Master POST /api/bridge/flywheel/run (global) JSON");
    let global_cycle_id = run_global_json["report"]["entry"]["cycle_id"]
        .as_str()
        .expect("POST /api/bridge/flywheel/run (global) must return report.entry.cycle_id")
        .to_string();
    assert!(!global_cycle_id.is_empty());

    // 7. GET /api/bridge/flywheel/ledger:
    //    - Master gets 200 OK with count >= 1 (including work, personal, and global cycles).
    //    - Guests get 200 OK scoped strictly to "work" without leaking "personal" or global cycles.
    let master_ledger_resp = apply_master(client.get(format!("{base}/api/bridge/flywheel/ledger")))
        .send()
        .await
        .expect("GET /api/bridge/flywheel/ledger as Master");
    assert_eq!(
        master_ledger_resp.status(),
        StatusCode::OK,
        "Master GET /api/bridge/flywheel/ledger must return 200 OK"
    );
    let master_ledger_json: Value = master_ledger_resp
        .json()
        .await
        .expect("parse Master GET /api/bridge/flywheel/ledger JSON");
    assert_eq!(master_ledger_json["ok"], Value::Bool(true));
    let master_count = master_ledger_json["count"]
        .as_u64()
        .expect("GET /api/bridge/flywheel/ledger must return count");
    assert!(
        master_count >= 1,
        "Master GET /api/bridge/flywheel/ledger expected count >= 1, got {master_ledger_json}"
    );
    let master_entries = master_ledger_json["entries"]
        .as_array()
        .expect("GET /api/bridge/flywheel/ledger must return entries array");
    assert_eq!(
        usize::try_from(master_count).expect("ledger count fits in usize"),
        master_entries.len(),
        "Master ledger count must match entries.len(): {master_ledger_json}"
    );
    for expected_id in [&work_cycle_id, &personal_cycle_id, &global_cycle_id] {
        assert!(
            master_entries
                .iter()
                .any(|entry| entry["cycle_id"].as_str() == Some(expected_id.as_str())),
            "Master ledger missing expected cycle_id '{expected_id}': {master_ledger_json}"
        );
    }

    for (role, bearer) in [("ReadOnly", &ro_bearer), ("ReadWrite", &rw_bearer)] {
        let guest_ledger_resp = client
            .get(format!("{base}/api/bridge/flywheel/ledger"))
            .header("Authorization", bearer)
            .send()
            .await
            .expect("GET /api/bridge/flywheel/ledger as guest");
        assert_eq!(
            guest_ledger_resp.status(),
            StatusCode::OK,
            "{role} guest GET /api/bridge/flywheel/ledger must return 200 OK"
        );
        let guest_ledger_json: Value = guest_ledger_resp
            .json()
            .await
            .expect("parse guest GET /api/bridge/flywheel/ledger JSON");
        assert_eq!(guest_ledger_json["ok"], Value::Bool(true));
        let guest_count = guest_ledger_json["count"]
            .as_u64()
            .expect("guest GET /api/bridge/flywheel/ledger must return count");
        let guest_entries = guest_ledger_json["entries"]
            .as_array()
            .expect("guest GET /api/bridge/flywheel/ledger must return entries array");
        assert_eq!(
            usize::try_from(guest_count).expect("guest ledger count fits in usize"),
            guest_entries.len(),
            "{role} guest ledger count must match entries.len(): {guest_ledger_json}"
        );
        assert!(
            !guest_entries.is_empty(),
            "{role} guest ledger must include in-scope 'work' cycle: {guest_ledger_json}"
        );
        assert!(
            guest_entries.len() < master_entries.len(),
            "{role} guest ledger must exclude out-of-scope and global cycles: {guest_ledger_json}"
        );
        assert!(
            guest_entries
                .iter()
                .all(|entry| entry["namespace"].as_str() == Some("work")),
            "{role} guest ledger leaked non-work namespace entry: {guest_ledger_json}"
        );
        assert!(
            guest_entries
                .iter()
                .any(|entry| entry["cycle_id"].as_str() == Some(work_cycle_id.as_str())),
            "{role} guest ledger missing work cycle '{work_cycle_id}': {guest_ledger_json}"
        );
        let serialized = guest_ledger_json.to_string();
        for forbidden in [
            "personal",
            personal_cycle_id.as_str(),
            global_cycle_id.as_str(),
        ] {
            assert!(
                !serialized.contains(forbidden),
                "{role} guest ledger leaked forbidden token '{forbidden}': {serialized}"
            );
        }
    }

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase30_benchmark_http_routes_and_auth() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase30-benchmark-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Mint ReadWrite and ReadOnly guest tokens scoped strictly to ["work"], and resolve
    //    optional Master bearer token (without mutating process-wide env across parallel tests).
    let rw_token = create_guest_token(
        &paths,
        "work-readwrite-p30-guest",
        vec!["work".to_string()],
        TokenPermission::ReadWrite,
        Some(7),
    )
    .expect("create ReadWrite guest token scoped to work");
    let rw_bearer = format!("Bearer {}", rw_token.plaintext_token);

    let ro_token = create_guest_token(
        &paths,
        "work-readonly-p30-guest",
        vec!["work".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to work");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let master_bearer =
        panyaforge::brain::tokens::master_token_from_env().map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // 2. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 3. GET /api/bridge/benchmark/latest initially returns 200 { ok: true, has_report: false, report: null }.
    let initial_resp = apply_master(client.get(format!("{base}/api/bridge/benchmark/latest")))
        .send()
        .await
        .expect("initial GET /api/bridge/benchmark/latest");
    assert_eq!(
        initial_resp.status(),
        StatusCode::OK,
        "initial GET /api/bridge/benchmark/latest must return 200 OK"
    );
    let initial_json: Value = initial_resp
        .json()
        .await
        .expect("parse initial GET /api/bridge/benchmark/latest JSON");
    assert_eq!(
        initial_json["ok"],
        Value::Bool(true),
        "expected ok == true: {initial_json}"
    );
    assert_eq!(
        initial_json["has_report"],
        Value::Bool(false),
        "expected has_report == false before first benchmark run: {initial_json}"
    );
    assert_eq!(
        initial_json["report"],
        Value::Null,
        "expected report == null before first benchmark run: {initial_json}"
    );

    // 4. POST /api/bridge/benchmark:
    //    - ReadOnly and ReadWrite guests both receive 403 Forbidden.
    //    - Master receives 200 OK with report.architectures length 6 and non-empty report.winner.
    for (role, bearer) in [("ReadOnly", &ro_bearer), ("ReadWrite", &rw_bearer)] {
        let guest_run_resp = client
            .post(format!("{base}/api/bridge/benchmark"))
            .header("Authorization", bearer)
            .json(&json!({}))
            .send()
            .await
            .expect("POST /api/bridge/benchmark as guest");
        assert_eq!(
            guest_run_resp.status(),
            StatusCode::FORBIDDEN,
            "{role} guest POST /api/bridge/benchmark must return 403 Forbidden"
        );
    }

    let master_run_resp = apply_master(client.post(format!("{base}/api/bridge/benchmark")))
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/bridge/benchmark as Master");
    assert_eq!(
        master_run_resp.status(),
        StatusCode::OK,
        "Master POST /api/bridge/benchmark must return 200 OK"
    );
    let master_run_json: Value = master_run_resp
        .json()
        .await
        .expect("parse Master POST /api/bridge/benchmark JSON");
    assert_eq!(
        master_run_json["ok"],
        Value::Bool(true),
        "expected ok == true: {master_run_json}"
    );
    let architectures = master_run_json["report"]["architectures"]
        .as_array()
        .expect("POST /api/bridge/benchmark must return report.architectures array");
    assert_eq!(
        architectures.len(),
        8,
        "expected 8 benchmark architectures, got {}: {master_run_json}",
        architectures.len()
    );
    let winner = master_run_json["report"]["winner"]
        .as_str()
        .expect("POST /api/bridge/benchmark must return report.winner string");
    assert!(
        !winner.trim().is_empty(),
        "expected non-empty report.winner: {master_run_json}"
    );
    let benchmark_id = master_run_json["report"]["benchmark_id"]
        .as_str()
        .expect("POST /api/bridge/benchmark must return report.benchmark_id string");
    assert!(
        !benchmark_id.trim().is_empty(),
        "expected non-empty report.benchmark_id: {master_run_json}"
    );

    // 5. GET /api/bridge/benchmark/latest:
    //    - Both Master and ReadOnly guest get 200 OK with has_report == true and valid report.benchmark_id.
    let master_latest_resp = apply_master(client.get(format!("{base}/api/bridge/benchmark/latest")))
        .send()
        .await
        .expect("GET /api/bridge/benchmark/latest as Master");
    assert_eq!(
        master_latest_resp.status(),
        StatusCode::OK,
        "Master GET /api/bridge/benchmark/latest must return 200 OK"
    );
    let master_latest_json: Value = master_latest_resp
        .json()
        .await
        .expect("parse Master GET /api/bridge/benchmark/latest JSON");
    assert_eq!(master_latest_json["ok"], Value::Bool(true));
    assert_eq!(
        master_latest_json["has_report"],
        Value::Bool(true),
        "Master GET /api/bridge/benchmark/latest expected has_report == true: {master_latest_json}"
    );
    assert_eq!(
        master_latest_json["report"]["benchmark_id"].as_str(),
        Some(benchmark_id),
        "Master GET /api/bridge/benchmark/latest benchmark_id mismatch: {master_latest_json}"
    );

    // Phase 40 hardening: GET /api/bridge/benchmark/latest returns an unscoped host benchmark
    // report and is restricted to Master/LocalOpen access (403 Forbidden for scoped guests).
    let ro_latest_resp = client
        .get(format!("{base}/api/bridge/benchmark/latest"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/bridge/benchmark/latest as ReadOnly guest");
    assert_eq!(
        ro_latest_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly guest GET /api/bridge/benchmark/latest must return 403 Forbidden"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase31_beyond_paper_summary_and_studio_v4_html() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase31-beyond-paper-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Mint ReadOnly guest token scoped strictly to ["work"], and resolve optional Master
    //    bearer token without mutating process-wide env across parallel tests.
    let ro_token = create_guest_token(
        &paths,
        "work-readonly-p31-guest",
        vec!["work".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to work");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let master_bearer =
        panyaforge::brain::tokens::master_token_from_env().map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // 2. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 3. GET / returns 200 Pure Rust SSR HTML with inline <svg> and ZERO <script> tags.
    let html_resp = client
        .get(format!("{base}/"))
        .send()
        .await
        .expect("GET / Pure Rust SSR HTML");
    assert_eq!(
        html_resp.status(),
        StatusCode::OK,
        "GET / must return 200 OK"
    );
    let html = html_resp.text().await.expect("read GET / HTML body");
    let lower_html = html.to_ascii_lowercase();
    assert!(
        html.contains("PanyaForge"),
        "GET / HTML missing PanyaForge brand"
    );
    assert!(
        lower_html.contains("<svg"),
        "GET / HTML missing inline <svg> visualization"
    );
    let script_open_count = lower_html.matches("<script").count();
    let script_close_count = lower_html.matches("</script").count();
    assert_eq!(
        script_open_count, 0,
        "GET / Pure Rust SSR HTML must contain ZERO <script tags, got {script_open_count}"
    );
    assert_eq!(
        script_close_count, 0,
        "GET / Pure Rust SSR HTML must contain ZERO </script tags, got {script_close_count}"
    );

    // 4. Seed open blackboard entries and retrieval feedback events across "work" and "personal"
    //    scopes as Master (1 work + 2 personal each) so summary scoping counts diverge cleanly.
    for (scope, title, content) in [
        (
            "work",
            "Work Beyond-Paper Handoff",
            "WORK_P31_BB_MARKER active coordination note for work scope.",
        ),
        (
            "personal",
            "Personal Secret Handoff 1",
            "PERSONAL_P31_SECRET_BB_MARKER_1 confidential personal note.",
        ),
        (
            "personal",
            "Personal Secret Handoff 2",
            "PERSONAL_P31_SECRET_BB_MARKER_2 confidential personal note.",
        ),
    ] {
        let bb_resp = apply_master(client.post(format!("{base}/api/brain/blackboard")))
            .json(&json!({
                "title": title,
                "content": content,
                "scope": scope,
                "agent": "local-admin",
            }))
            .send()
            .await
            .expect("POST /api/brain/blackboard as Master");
        let bb_status = bb_resp.status();
        assert!(
            matches!(bb_status, StatusCode::OK | StatusCode::CREATED),
            "Master POST /api/brain/blackboard ({scope}) must succeed, got {bb_status}"
        );
    }

    for (namespace, query, expected_answer) in [
        (
            "work",
            "How does work canary rollback trigger WORK_P31_FB_MARKER?",
            "Triggers automatically above 250ms p99 latency WORK_P31_FB_MARKER.",
        ),
        (
            "personal",
            "Where are personal keys stored PERSONAL_P31_SECRET_FB_MARKER_1?",
            "Stored in private offline vault PERSONAL_P31_SECRET_FB_MARKER_1.",
        ),
        (
            "personal",
            "When do personal backup codes rotate PERSONAL_P31_SECRET_FB_MARKER_2?",
            "Rotated quarterly inside private safe PERSONAL_P31_SECRET_FB_MARKER_2.",
        ),
    ] {
        let fb_resp = apply_master(client.post(format!("{base}/api/bridge/feedback")))
            .json(&json!({
                "kind": "user_correction",
                "query": query,
                "namespace": namespace,
                "expected_answer": expected_answer,
                "bad_answer": "Unknown.",
            }))
            .send()
            .await
            .expect("POST /api/bridge/feedback as Master");
        let fb_status = fb_resp.status();
        assert_eq!(
            fb_status,
            StatusCode::OK,
            "Master POST /api/bridge/feedback ({namespace}) must return 200 OK, got {fb_status}"
        );
    }

    // 5. GET /api/brain/beyond-paper/summary as Master sees all counts across "work" and "personal".
    let master_summary_resp = apply_master(client.get(format!("{base}/api/brain/beyond-paper/summary")))
        .send()
        .await
        .expect("GET /api/brain/beyond-paper/summary as Master");
    assert_eq!(
        master_summary_resp.status(),
        StatusCode::OK,
        "Master GET /api/brain/beyond-paper/summary must return 200 OK"
    );
    let master_json: Value = master_summary_resp
        .json()
        .await
        .expect("parse Master GET /api/brain/beyond-paper/summary JSON");
    assert_eq!(
        master_json["ok"],
        Value::Bool(true),
        "Master summary expected ok == true: {master_json}"
    );
    let master_summary = master_json["summary"]
        .as_object()
        .expect("Master response must include summary object");
    assert_eq!(
        master_summary
            .get("blackboard_open")
            .and_then(Value::as_u64),
        Some(3),
        "Master must see all 3 open blackboard entries across work+personal: {master_json}"
    );
    assert_eq!(
        master_summary
            .get("feedback_events")
            .and_then(Value::as_u64),
        Some(3),
        "Master must see all 3 feedback events across work+personal: {master_json}"
    );
    assert!(
        master_summary.contains_key("skills_count")
            && master_summary.contains_key("code_impact")
            && master_summary.contains_key("flywheel_cycles"),
        "Master summary missing expected Beyond-Paper keys: {master_json}"
    );

    // 6. GET /api/brain/beyond-paper/summary as ReadOnly Guest scoped to ["work"] sees ONLY
    //    scoped feedback/blackboard counts (1 each), restricted code_impact, and zero "personal" leak.
    let guest_summary_resp = client
        .get(format!("{base}/api/brain/beyond-paper/summary"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/beyond-paper/summary as ReadOnly guest");
    assert_eq!(
        guest_summary_resp.status(),
        StatusCode::OK,
        "ReadOnly guest GET /api/brain/beyond-paper/summary must return 200 OK"
    );
    let guest_json: Value = guest_summary_resp
        .json()
        .await
        .expect("parse ReadOnly guest GET /api/brain/beyond-paper/summary JSON");
    assert_eq!(
        guest_json["ok"],
        Value::Bool(true),
        "ReadOnly guest summary expected ok == true: {guest_json}"
    );
    let guest_summary = guest_json["summary"]
        .as_object()
        .expect("ReadOnly guest response must include summary object");
    assert_eq!(
        guest_summary
            .get("blackboard_open")
            .and_then(Value::as_u64),
        Some(1),
        "ReadOnly work guest must see only 1 scoped blackboard entry (zero personal): {guest_json}"
    );
    assert_eq!(
        guest_summary
            .get("feedback_events")
            .and_then(Value::as_u64),
        Some(1),
        "ReadOnly work guest must see only 1 scoped feedback event (zero personal): {guest_json}"
    );
    assert_eq!(
        guest_json["summary"]["code_impact"]["restricted"],
        Value::Bool(true),
        "ReadOnly guest summary must restrict code_impact: {guest_json}"
    );
    assert_eq!(
        guest_json["summary"]["code_impact"]["files"].as_u64(),
        Some(0),
        "ReadOnly guest summary must zero code_impact.files: {guest_json}"
    );
    let guest_serialized = guest_json.to_string();
    assert!(
        !guest_serialized.contains("PERSONAL_P31_SECRET")
            && !guest_serialized.to_ascii_lowercase().contains("personal"),
        "ReadOnly work guest summary leaked personal data: {guest_serialized}"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase32_sync_bundle_and_budget_pack_http() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase32-sync-budget-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Mint ReadWrite and ReadOnly guest tokens scoped strictly to ["work"], and resolve
    //    optional Master bearer token without mutating process-wide env across parallel tests.
    let rw_token = create_guest_token(
        &paths,
        "work-readwrite-p32-guest",
        vec!["work".to_string()],
        TokenPermission::ReadWrite,
        Some(7),
    )
    .expect("create ReadWrite guest token scoped to work");
    let rw_bearer = format!("Bearer {}", rw_token.plaintext_token);

    let ro_token = create_guest_token(
        &paths,
        "work-readonly-p32-guest",
        vec!["work".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to work");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let master_bearer =
        panyaforge::brain::tokens::master_token_from_env().map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // 2. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 3. Seed memories and blackboard entries across "work" and "personal" scopes as Master,
    //    sharing a common search term so budget-pack hits both namespaces unless guest-scoped.
    for (namespace, title, content, pinned) in [
        (
            "work",
            "Work Sync Budget Protocol",
            "QUARTERLY_ROLLBACK_PROTOCOL WORK_P32_MARKER enforce deterministic verification and token budgets.",
            true,
        ),
        (
            "personal",
            "Personal Secret Protocol",
            "QUARTERLY_ROLLBACK_PROTOCOL PERSONAL_P32_SECRET_MARKER private personal vault recovery notes.",
            false,
        ),
    ] {
        let mem_resp = apply_master(client.post(format!("{base}/api/brain/remember")))
            .json(&json!({
                "title": title,
                "content": content,
                "namespace": namespace,
                "pinned": pinned,
            }))
            .send()
            .await
            .expect("POST /api/brain/remember as Master");
        assert!(
            matches!(mem_resp.status(), StatusCode::OK | StatusCode::CREATED),
            "Master POST /api/brain/remember ({namespace}) must succeed, got {}",
            mem_resp.status()
        );
    }

    for (scope, title, content) in [
        (
            "work",
            "Work Sync Handoff",
            "WORK_P32_BB_MARKER quarterly rollback sync checklist.",
        ),
        (
            "personal",
            "Personal Secret Handoff",
            "PERSONAL_P32_SECRET_BB_MARKER private personal handoff note.",
        ),
    ] {
        let bb_resp = apply_master(client.post(format!("{base}/api/brain/blackboard")))
            .json(&json!({
                "title": title,
                "content": content,
                "scope": scope,
                "agent": "local-admin",
            }))
            .send()
            .await
            .expect("POST /api/brain/blackboard as Master");
        assert!(
            matches!(bb_resp.status(), StatusCode::OK | StatusCode::CREATED),
            "Master POST /api/brain/blackboard ({scope}) must succeed, got {}",
            bb_resp.status()
        );
    }

    let index_resp = apply_master(client.post(format!("{base}/api/rag/index")))
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/rag/index as Master");
    assert_eq!(
        index_resp.status(),
        StatusCode::OK,
        "Master POST /api/rag/index must return 200 OK"
    );

    // 4. POST /api/brain/sync-bundle/export:
    //    - Master receives 200 OK with valid 64-hex bundle.sha256 containing both work & personal items.
    //    - ReadOnly Guest (scopes: ["work"]) receives 200 OK with valid bundle.sha256 and ONLY "work" items.
    let master_export_resp =
        apply_master(client.post(format!("{base}/api/brain/sync-bundle/export")))
            .json(&json!({}))
            .send()
            .await
            .expect("POST /api/brain/sync-bundle/export as Master");
    assert_eq!(
        master_export_resp.status(),
        StatusCode::OK,
        "Master POST /api/brain/sync-bundle/export must return 200 OK"
    );
    let master_export_json: Value = master_export_resp
        .json()
        .await
        .expect("parse Master sync-bundle export JSON");
    assert_eq!(master_export_json["ok"], Value::Bool(true));
    let master_bundle = &master_export_json["bundle"];
    assert!(
        master_bundle.is_object(),
        "Master sync-bundle export missing bundle object: {master_export_json}"
    );
    let master_sha = master_bundle["sha256"]
        .as_str()
        .expect("Master sync-bundle missing bundle.sha256 string");
    assert!(
        master_sha.len() == 64 && master_sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "Master bundle.sha256 must be a valid 64-char hex digest, got {master_sha:?}"
    );
    let master_bundle_raw = master_bundle.to_string();
    assert!(
        master_bundle_raw.contains("WORK_P32_MARKER")
            && master_bundle_raw.contains("PERSONAL_P32_SECRET_MARKER"),
        "Master exported bundle must include both work and personal records: {master_bundle_raw}"
    );

    let ro_export_resp = client
        .post(format!("{base}/api/brain/sync-bundle/export"))
        .header("Authorization", &ro_bearer)
        .json(&json!({}))
        .send()
        .await
        .expect("POST /api/brain/sync-bundle/export as ReadOnly guest");
    assert_eq!(
        ro_export_resp.status(),
        StatusCode::OK,
        "ReadOnly guest POST /api/brain/sync-bundle/export must return 200 OK"
    );
    let ro_export_json: Value = ro_export_resp
        .json()
        .await
        .expect("parse ReadOnly guest sync-bundle export JSON");
    assert_eq!(ro_export_json["ok"], Value::Bool(true));
    let guest_bundle = &ro_export_json["bundle"];
    assert!(
        guest_bundle.is_object(),
        "ReadOnly guest sync-bundle export missing bundle object: {ro_export_json}"
    );
    let guest_sha = guest_bundle["sha256"]
        .as_str()
        .expect("ReadOnly guest sync-bundle missing bundle.sha256 string");
    assert!(
        guest_sha.len() == 64 && guest_sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "ReadOnly guest bundle.sha256 must be a valid 64-char hex digest, got {guest_sha:?}"
    );
    let guest_memories = guest_bundle["memories"]
        .as_array()
        .expect("ReadOnly guest bundle must include memories array");
    assert!(
        !guest_memories.is_empty()
            && guest_memories
                .iter()
                .all(|m| m["namespace"].as_str() == Some("work")),
        "ReadOnly guest bundle memories must only contain 'work' items: {guest_bundle}"
    );
    let guest_bundle_raw = guest_bundle.to_string();
    assert!(
        guest_bundle_raw.contains("WORK_P32_MARKER")
            && !guest_bundle_raw.contains("PERSONAL_P32_SECRET")
            && !guest_bundle_raw.to_ascii_lowercase().contains("personal"),
        "ReadOnly guest exported bundle leaked personal data: {guest_bundle_raw}"
    );

    // 5. POST /api/brain/sync-bundle/import:
    //    - ReadOnly Guest -> 403 Forbidden.
    //    - Master & ReadWrite Guest -> 200 OK with valid report.
    //    - Tampered sha256 -> 400 Bad Request.
    let ro_import_resp = client
        .post(format!("{base}/api/brain/sync-bundle/import"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "bundle": guest_bundle,
            "dry_run": false,
        }))
        .send()
        .await
        .expect("POST /api/brain/sync-bundle/import as ReadOnly guest");
    assert_eq!(
        ro_import_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly guest POST /api/brain/sync-bundle/import must return 403 Forbidden"
    );

    let master_import_resp =
        apply_master(client.post(format!("{base}/api/brain/sync-bundle/import")))
            .json(&json!({
                "bundle": master_bundle,
                "dry_run": false,
            }))
            .send()
            .await
            .expect("POST /api/brain/sync-bundle/import as Master");
    assert_eq!(
        master_import_resp.status(),
        StatusCode::OK,
        "Master POST /api/brain/sync-bundle/import must return 200 OK"
    );
    let master_import_json: Value = master_import_resp
        .json()
        .await
        .expect("parse Master sync-bundle import JSON");
    assert_eq!(master_import_json["ok"], Value::Bool(true));
    assert!(
        master_import_json["report"].is_object(),
        "Master import response missing report object: {master_import_json}"
    );
    assert_eq!(
        master_import_json["report"]["verified_sha256"],
        Value::Bool(true),
        "Master import report expected verified_sha256 == true: {master_import_json}"
    );
    assert_eq!(
        master_import_json["report"]["dry_run"],
        Value::Bool(false),
        "Master import report expected dry_run == false: {master_import_json}"
    );

    let rw_import_resp = client
        .post(format!("{base}/api/brain/sync-bundle/import"))
        .header("Authorization", &rw_bearer)
        .json(&json!({
            "bundle": guest_bundle,
            "dry_run": false,
        }))
        .send()
        .await
        .expect("POST /api/brain/sync-bundle/import as ReadWrite guest");
    assert_eq!(
        rw_import_resp.status(),
        StatusCode::OK,
        "ReadWrite work guest POST /api/brain/sync-bundle/import must return 200 OK"
    );
    let rw_import_json: Value = rw_import_resp
        .json()
        .await
        .expect("parse ReadWrite guest sync-bundle import JSON");
    assert_eq!(rw_import_json["ok"], Value::Bool(true));
    assert!(
        rw_import_json["report"].is_object(),
        "ReadWrite guest import response missing report object: {rw_import_json}"
    );
    assert_eq!(
        rw_import_json["report"]["verified_sha256"],
        Value::Bool(true),
        "ReadWrite guest import report expected verified_sha256 == true: {rw_import_json}"
    );

    let mut tampered_bundle = master_bundle.clone();
    let flipped_first = if master_sha.starts_with('0') {
        '1'
    } else {
        '0'
    };
    let tampered_sha = format!("{flipped_first}{}", &master_sha[1..]);
    tampered_bundle["sha256"] = Value::String(tampered_sha);
    let tampered_import_resp =
        apply_master(client.post(format!("{base}/api/brain/sync-bundle/import")))
            .json(&json!({
                "bundle": tampered_bundle,
                "dry_run": false,
            }))
            .send()
            .await
            .expect("POST /api/brain/sync-bundle/import with tampered sha256");
    assert_eq!(
        tampered_import_resp.status(),
        StatusCode::BAD_REQUEST,
        "Tampered bundle sha256 POST /api/brain/sync-bundle/import must return 400 Bad Request"
    );

    // 6. POST /api/rag/budget-pack:
    //    - Master & ReadOnly Guest get 200 OK with result.total_tokens_used <= 4096.
    //    - ReadOnly Guest (scopes: ["work"]) has zero "personal" leakage.
    let budget_payload = json!({
        "query": "QUARTERLY_ROLLBACK_PROTOCOL",
        "token_budget": 4096,
        "profile": "balanced",
    });

    let master_budget_resp = apply_master(client.post(format!("{base}/api/rag/budget-pack")))
        .json(&budget_payload)
        .send()
        .await
        .expect("POST /api/rag/budget-pack as Master");
    assert_eq!(
        master_budget_resp.status(),
        StatusCode::OK,
        "Master POST /api/rag/budget-pack must return 200 OK"
    );
    let master_budget_json: Value = master_budget_resp
        .json()
        .await
        .expect("parse Master budget-pack JSON");
    assert_eq!(master_budget_json["ok"], Value::Bool(true));
    let master_tokens_used = master_budget_json["result"]["total_tokens_used"]
        .as_u64()
        .expect("Master budget-pack missing result.total_tokens_used");
    assert!(
        master_tokens_used <= 4096,
        "Master budget-pack expected result.total_tokens_used <= 4096, got {master_tokens_used}: {master_budget_json}"
    );

    let ro_budget_resp = client
        .post(format!("{base}/api/rag/budget-pack"))
        .header("Authorization", &ro_bearer)
        .json(&budget_payload)
        .send()
        .await
        .expect("POST /api/rag/budget-pack as ReadOnly guest");
    assert_eq!(
        ro_budget_resp.status(),
        StatusCode::OK,
        "ReadOnly guest POST /api/rag/budget-pack must return 200 OK"
    );
    let ro_budget_json: Value = ro_budget_resp
        .json()
        .await
        .expect("parse ReadOnly guest budget-pack JSON");
    assert_eq!(ro_budget_json["ok"], Value::Bool(true));
    let guest_tokens_used = ro_budget_json["result"]["total_tokens_used"]
        .as_u64()
        .expect("ReadOnly guest budget-pack missing result.total_tokens_used");
    assert!(
        guest_tokens_used <= 4096,
        "ReadOnly guest budget-pack expected result.total_tokens_used <= 4096, got {guest_tokens_used}: {ro_budget_json}"
    );
    let guest_budget_serialized = ro_budget_json.to_string();
    assert!(
        !guest_budget_serialized.contains("PERSONAL_P32_SECRET")
            && !guest_budget_serialized
                .to_ascii_lowercase()
                .contains("personal"),
        "ReadOnly work guest budget-pack leaked personal data: {guest_budget_serialized}"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase33_repo_hotspots_recommend_tests_and_trace_http() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase33-code-impact-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed a mini Rust repository with a 3-hop call chain, an integration test, and a 2-file cycle.
    let mini_repo = tmp.path().join("phase33-mini-repo");
    let src_dir = mini_repo.join("src");
    let tests_dir = mini_repo.join("tests");
    fs::create_dir_all(&src_dir).expect("create mini repo src dir");
    fs::create_dir_all(&tests_dir).expect("create mini repo tests dir");

    fs::write(
        src_dir.join("lib.rs"),
        "pub mod api;\npub mod core;\npub mod cycle_a;\npub mod cycle_b;\npub mod service;\n",
    )
    .expect("write src/lib.rs");
    fs::write(
        src_dir.join("core.rs"),
        "pub fn verify_ledger_token(token: &str) -> bool {\n    !token.is_empty()\n}\n",
    )
    .expect("write src/core.rs");
    fs::write(
        src_dir.join("service.rs"),
        "use crate::core::verify_ledger_token;\n\npub fn dispatch_ledger_service(token: &str) -> bool {\n    verify_ledger_token(token)\n}\n",
    )
    .expect("write src/service.rs");
    fs::write(
        src_dir.join("api.rs"),
        "use crate::service::dispatch_ledger_service;\n\npub fn handle_ledger_endpoint(token: &str) -> bool {\n    let _route = \"/api/ledger/check\";\n    dispatch_ledger_service(token)\n}\n",
    )
    .expect("write src/api.rs");
    fs::write(
        src_dir.join("cycle_a.rs"),
        "use crate::cycle_b::ping_cycle_beta;\n\npub fn ping_cycle_alpha(depth: usize) -> usize {\n    if depth == 0 {\n        0\n    } else {\n        ping_cycle_beta(depth - 1)\n    }\n}\n",
    )
    .expect("write src/cycle_a.rs");
    fs::write(
        src_dir.join("cycle_b.rs"),
        "use crate::cycle_a::ping_cycle_alpha;\n\npub fn ping_cycle_beta(depth: usize) -> usize {\n    if depth == 0 {\n        0\n    } else {\n        ping_cycle_alpha(depth - 1)\n    }\n}\n",
    )
    .expect("write src/cycle_b.rs");
    fs::write(
        tests_dir.join("ledger_tests.rs"),
        "use crate::api::handle_ledger_endpoint;\n\n#[test]\nfn verifies_ledger_endpoint() {\n    assert!(handle_ledger_endpoint(\"token-1\"));\n}\n",
    )
    .expect("write tests/ledger_tests.rs");

    // 2. Resolve optional Master bearer token without mutating process-wide env across parallel tests.
    let master_bearer =
        panyaforge::brain::tokens::master_token_from_env().map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // 3. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 4. Build the mini code impact graph as Master.
    let build_resp = apply_master(client.post(format!("{base}/api/code/impact/build")))
        .json(&json!({
            "repo_dir": mini_repo.to_string_lossy(),
        }))
        .send()
        .await
        .expect("POST /api/code/impact/build as Master");
    assert_eq!(
        build_resp.status(),
        StatusCode::OK,
        "Master POST /api/code/impact/build must return 200 OK"
    );
    let build_json: Value = build_resp
        .json()
        .await
        .expect("parse POST /api/code/impact/build JSON");
    let indexed_files = build_json["files_indexed"]
        .as_array()
        .expect("POST /api/code/impact/build missing files_indexed array");
    assert!(
        indexed_files.len() >= 6,
        "expected >= 6 indexed files in mini repo, got: {build_json}"
    );

    // 5. POST /api/code/impact/hotspots -> 200 { ok: true, report: { hotspots, circular_dependencies, ... } }
    let hotspots_resp = apply_master(client.post(format!("{base}/api/code/impact/hotspots")))
        .json(&json!({ "top_k": 10 }))
        .send()
        .await
        .expect("POST /api/code/impact/hotspots as Master");
    assert_eq!(
        hotspots_resp.status(),
        StatusCode::OK,
        "POST /api/code/impact/hotspots must return 200 OK"
    );
    let hotspots_json: Value = hotspots_resp
        .json()
        .await
        .expect("parse POST /api/code/impact/hotspots JSON");
    assert_eq!(hotspots_json["ok"], Value::Bool(true));
    let hotspots_report = &hotspots_json["report"];
    assert!(
        hotspots_report.is_object(),
        "hotspots response missing report object: {hotspots_json}"
    );
    let hotspots = hotspots_report["hotspots"]
        .as_array()
        .expect("hotspots report missing hotspots array");
    assert!(
        !hotspots.is_empty(),
        "expected non-empty hotspots array, got: {hotspots_json}"
    );
    let circular_deps = hotspots_report["circular_dependencies"]
        .as_array()
        .expect("hotspots report missing circular_dependencies array");
    assert!(
        !circular_deps.is_empty(),
        "expected circular_dependencies to detect cycle_a <-> cycle_b, got: {hotspots_json}"
    );

    // 6. POST /api/code/impact/recommend-tests -> 200 { ok: true, report: { recommended_tests, suggested_commands, ... } }
    //    and 400 Bad Request on empty changed_files.
    let recommend_resp =
        apply_master(client.post(format!("{base}/api/code/impact/recommend-tests")))
            .json(&json!({
                "changed_files": ["src/core.rs"],
                "max_hops": 4,
            }))
            .send()
            .await
            .expect("POST /api/code/impact/recommend-tests as Master");
    assert_eq!(
        recommend_resp.status(),
        StatusCode::OK,
        "POST /api/code/impact/recommend-tests must return 200 OK"
    );
    let recommend_json: Value = recommend_resp
        .json()
        .await
        .expect("parse POST /api/code/impact/recommend-tests JSON");
    assert_eq!(recommend_json["ok"], Value::Bool(true));
    let recommend_report = &recommend_json["report"];
    assert!(
        recommend_report.is_object(),
        "recommend-tests response missing report object: {recommend_json}"
    );
    let recommended_tests = recommend_report["recommended_tests"]
        .as_array()
        .expect("recommend-tests report missing recommended_tests array");
    assert!(
        !recommended_tests.is_empty()
            && recommend_report["recommended_tests"]
                .to_string()
                .contains("ledger_tests.rs"),
        "expected recommended_tests to include ledger_tests.rs, got: {recommend_json}"
    );
    let suggested_commands = recommend_report["suggested_commands"]
        .as_array()
        .expect("recommend-tests report missing suggested_commands array");
    assert!(
        !suggested_commands.is_empty(),
        "expected non-empty suggested_commands, got: {recommend_json}"
    );

    let empty_recommend_resp =
        apply_master(client.post(format!("{base}/api/code/impact/recommend-tests")))
            .json(&json!({ "changed_files": [] }))
            .send()
            .await
            .expect("POST /api/code/impact/recommend-tests with empty changed_files");
    assert_eq!(
        empty_recommend_resp.status(),
        StatusCode::BAD_REQUEST,
        "empty changed_files POST /api/code/impact/recommend-tests must return 400 Bad Request"
    );

    // 7. POST /api/code/impact/trace -> 200 { ok: true, report: { found, path, ... } }
    //    and 400 Bad Request on empty from/to.
    let trace_resp = apply_master(client.post(format!("{base}/api/code/impact/trace")))
        .json(&json!({
            "from": "handle_ledger_endpoint",
            "to": "verify_ledger_token",
            "max_hops": 5,
        }))
        .send()
        .await
        .expect("POST /api/code/impact/trace as Master");
    assert_eq!(
        trace_resp.status(),
        StatusCode::OK,
        "POST /api/code/impact/trace must return 200 OK"
    );
    let trace_json: Value = trace_resp
        .json()
        .await
        .expect("parse POST /api/code/impact/trace JSON");
    assert_eq!(trace_json["ok"], Value::Bool(true));
    let trace_report = &trace_json["report"];
    assert!(
        trace_report.is_object(),
        "trace response missing report object: {trace_json}"
    );
    assert_eq!(
        trace_report["found"],
        Value::Bool(true),
        "expected trace report.found == true, got: {trace_json}"
    );
    let trace_path = trace_report["path"]
        .as_array()
        .expect("trace report missing path array");
    assert!(
        trace_path.len() >= 2,
        "expected trace report.path to span multiple hops, got: {trace_json}"
    );

    for (label, payload) in [
        (
            "empty from",
            json!({ "from": "", "to": "verify_ledger_token" }),
        ),
        (
            "empty to",
            json!({ "from": "handle_ledger_endpoint", "to": "" }),
        ),
    ] {
        let bad_trace_resp = apply_master(client.post(format!("{base}/api/code/impact/trace")))
            .json(&payload)
            .send()
            .await
            .expect("POST /api/code/impact/trace with invalid empty endpoint");
        assert_eq!(
            bad_trace_resp.status(),
            StatusCode::BAD_REQUEST,
            "{label} POST /api/code/impact/trace must return 400 Bad Request"
        );
    }

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase34_verify_answer_http_route_and_guest_scoping() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase34-verify-answer-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed "work" and "personal" documents and standing rules sharing a common query anchor.
    let docs_dir = tmp.path().join("phase34-seeded-docs");
    fs::create_dir_all(&docs_dir).expect("create phase34 docs dir");

    let work_doc = docs_dir.join("work_wal_policy.md");
    fs::write(
        &work_doc,
        "# Work WAL Durability Policy\n\nQUARTERLY_WAL_VERIFICATION_POLICY WORK_P34_DOC_MARKER requires deterministic WAL checksum verification on every storage commit.\n",
    )
    .expect("write work_wal_policy.md");
    ingest_single_path(&paths, &work_doc, "work", false).expect("ingest work doc");

    let personal_doc = docs_dir.join("personal_vault_policy.md");
    fs::write(
        &personal_doc,
        "# Personal Vault Recovery\n\nQUARTERLY_WAL_VERIFICATION_POLICY PERSONAL_P34_SECRET_DOC_MARKER stores private recovery codes offline.\n",
    )
    .expect("write personal_vault_policy.md");
    ingest_single_path(&paths, &personal_doc, "personal", false).expect("ingest personal doc");

    for (namespace, title, content) in [
        (
            "work",
            "Work Verification Standing Rule",
            "QUARTERLY_WAL_VERIFICATION_POLICY WORK_P34_RULE_MARKER always verify WAL checksums before storage release.",
        ),
        (
            "personal",
            "Personal Secret Standing Rule",
            "QUARTERLY_WAL_VERIFICATION_POLICY PERSONAL_P34_SECRET_RULE_MARKER never disclose private vault recovery codes.",
        ),
    ] {
        let mem = remember(
            &paths,
            RememberRequest {
                content: content.to_string(),
                title: Some(title.to_string()),
                kind: Some(MemoryKind::Preference),
                namespace: Some(namespace.to_string()),
                pinned: true,
                source_agent: Some("test".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("seed standing rule memory");
        sync_memory_to_corpus(&paths, &mem).expect("sync standing rule to corpus");
    }

    index_brain(&paths).expect("build Hybrid RAG indexes for phase 34 store");

    // 2. Mint a ReadOnly guest token scoped strictly to ["work"], and resolve optional Master
    //    bearer token without mutating process-wide env across parallel tests.
    let ro_token = create_guest_token(
        &paths,
        "work-readonly-p34-guest",
        vec!["work".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to work");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let master_bearer =
        panyaforge::brain::tokens::master_token_from_env().map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // 3. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    let verify_payload = json!({
        "answer": "QUARTERLY_WAL_VERIFICATION_POLICY requires deterministic WAL checksum verification on every storage commit [1].",
        "query": "QUARTERLY_WAL_VERIFICATION_POLICY WAL checksum verification",
    });

    // 4. Master POST /api/rag/verify-answer -> 200 OK with { ok: true, report: { verdict, groundedness_score, ... } }.
    let master_resp = apply_master(client.post(format!("{base}/api/rag/verify-answer")))
        .json(&verify_payload)
        .send()
        .await
        .expect("POST /api/rag/verify-answer as Master");
    assert_eq!(
        master_resp.status(),
        StatusCode::OK,
        "Master POST /api/rag/verify-answer must return 200 OK"
    );
    let master_json: Value = master_resp
        .json()
        .await
        .expect("parse Master verify-answer JSON");
    assert_eq!(master_json["ok"], Value::Bool(true));
    let master_report = &master_json["report"];
    assert!(
        master_report.is_object(),
        "Master verify-answer response missing report object: {master_json}"
    );
    let master_verdict = master_report["verdict"]
        .as_str()
        .expect("Master verify-answer report missing verdict string");
    assert!(
        !master_verdict.is_empty(),
        "Master verify-answer report.verdict must be non-empty: {master_json}"
    );
    let master_score = master_report["groundedness_score"]
        .as_f64()
        .expect("Master verify-answer report missing groundedness_score number");
    assert!(
        (0.0..=1.0).contains(&master_score),
        "Master verify-answer groundedness_score out of [0.0, 1.0]: {master_score} ({master_json})"
    );

    // 5. ReadOnly Guest (scopes: ["work"]) POST /api/rag/verify-answer -> 200 OK without leaking "personal" data.
    let ro_resp = client
        .post(format!("{base}/api/rag/verify-answer"))
        .header("Authorization", &ro_bearer)
        .json(&verify_payload)
        .send()
        .await
        .expect("POST /api/rag/verify-answer as ReadOnly work guest");
    assert_eq!(
        ro_resp.status(),
        StatusCode::OK,
        "ReadOnly work guest POST /api/rag/verify-answer must return 200 OK"
    );
    let ro_json: Value = ro_resp
        .json()
        .await
        .expect("parse ReadOnly guest verify-answer JSON");
    assert_eq!(ro_json["ok"], Value::Bool(true));
    let ro_report = &ro_json["report"];
    assert!(
        ro_report.is_object(),
        "ReadOnly guest verify-answer response missing report object: {ro_json}"
    );
    let ro_verdict = ro_report["verdict"]
        .as_str()
        .expect("ReadOnly guest verify-answer report missing verdict string");
    assert!(
        !ro_verdict.is_empty(),
        "ReadOnly guest verify-answer report.verdict must be non-empty: {ro_json}"
    );
    let ro_score = ro_report["groundedness_score"]
        .as_f64()
        .expect("ReadOnly guest verify-answer report missing groundedness_score number");
    assert!(
        (0.0..=1.0).contains(&ro_score),
        "ReadOnly guest verify-answer groundedness_score out of [0.0, 1.0]: {ro_score} ({ro_json})"
    );
    let ro_serialized = ro_json.to_string();
    assert!(
        !ro_serialized.contains("PERSONAL_P34_SECRET")
            && !ro_serialized.to_ascii_lowercase().contains("personal"),
        "ReadOnly work guest verify-answer leaked personal data: {ro_serialized}"
    );

    // 6. Empty / whitespace-only answer -> 400 Bad Request.
    for (label, bad_answer) in [("empty", ""), ("whitespace-only", "   ")] {
        let bad_resp = apply_master(client.post(format!("{base}/api/rag/verify-answer")))
            .json(&json!({
                "answer": bad_answer,
                "query": "QUARTERLY_WAL_VERIFICATION_POLICY",
            }))
            .send()
            .await
            .expect("POST /api/rag/verify-answer with empty answer");
        assert_eq!(
            bad_resp.status(),
            StatusCode::BAD_REQUEST,
            "{label} answer POST /api/rag/verify-answer must return 400 Bad Request"
        );
    }

    // 7. Cross-scope namespace "personal" requested by ReadOnly "work" Guest -> 403 Forbidden.
    let cross_scope_resp = client
        .post(format!("{base}/api/rag/verify-answer"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "answer": "QUARTERLY_WAL_VERIFICATION_POLICY requires deterministic WAL checksum verification.",
            "query": "QUARTERLY_WAL_VERIFICATION_POLICY",
            "namespace": "personal",
        }))
        .send()
        .await
        .expect("POST /api/rag/verify-answer cross-scope as ReadOnly work guest");
    assert_eq!(
        cross_scope_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly work guest requesting cross-scope 'personal' on POST /api/rag/verify-answer must return 403 Forbidden"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase35_workflows_and_knowledge_gaps_http() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase35-workflows-gaps-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed "work" and "personal" documents and procedural/bug-fix memories with recurring
    //    workflow steps, error-fix pairs, and gap markers.
    let docs_dir = tmp.path().join("phase35-seeded-docs");
    fs::create_dir_all(&docs_dir).expect("create phase35 docs dir");

    for (filename, namespace, content) in [
        (
            "work_deploy_runbook.md",
            "work",
            "# Work Deploy Runbook\n\nWORK_P35_DOC_MARKER Step 1: run cargo test. Step 2: run cargo clippy. Step 3: tag release and monitor canary latency.\nError: WAL checksum mismatch -> Fix: replay journal and run integrity scan.\nTODO: document [[WorkCanaryChecklist]] rollback thresholds.\n",
        ),
        (
            "work_release_incident.md",
            "work",
            "# Work Release Incident Playbook\n\nWORK_P35_DOC_MARKER Step 1: run cargo test. Step 2: run cargo clippy. Step 3: tag release and monitor canary latency.\nError: WAL checksum mismatch -> Fix: replay journal and run integrity scan.\n",
        ),
        (
            "personal_vault_runbook.md",
            "personal",
            "# Personal Vault Runbook\n\nPERSONAL_P35_SECRET_DOC_MARKER Step 1: unlock offline hardware key. Step 2: rotate personal backup codes. Step 3: seal private archive.\nError: personal vault checksum error -> Fix: restore offline backup snapshot.\nTODO: document [[PersonalOfflineBackup]] recovery procedure.\n",
        ),
        (
            "personal_key_rotation.md",
            "personal",
            "# Personal Key Rotation Notes\n\nPERSONAL_P35_SECRET_DOC_MARKER Step 1: unlock offline hardware key. Step 2: rotate personal backup codes. Step 3: seal private archive.\nError: personal vault checksum error -> Fix: restore offline backup snapshot.\n",
        ),
    ] {
        let doc_path = docs_dir.join(filename);
        fs::write(&doc_path, content).expect("write phase35 doc");
        ingest_single_path(&paths, &doc_path, namespace, false).expect("ingest phase35 doc");
    }

    for (namespace, kind, title, content) in [
        (
            "work",
            MemoryKind::Procedural,
            "Work Release Workflow",
            "WORK_P35_MEM_MARKER Step 1: run cargo test. Step 2: run cargo clippy. Step 3: tag release.",
        ),
        (
            "work",
            MemoryKind::BugFix,
            "Work WAL Checksum Fix",
            "WORK_P35_MEM_MARKER Error: WAL checksum mismatch -> Fix: replay journal and verify checksum.",
        ),
        (
            "personal",
            MemoryKind::Procedural,
            "Personal Vault Rotation Workflow",
            "PERSONAL_P35_SECRET_MEM_MARKER Step 1: unlock offline hardware key. Step 2: rotate personal backup codes.",
        ),
        (
            "personal",
            MemoryKind::BugFix,
            "Personal Vault Restore Fix",
            "PERSONAL_P35_SECRET_MEM_MARKER Error: personal vault checksum error -> Fix: restore offline backup snapshot.",
        ),
    ] {
        let mem = remember(
            &paths,
            RememberRequest {
                content: content.to_string(),
                title: Some(title.to_string()),
                kind: Some(kind),
                namespace: Some(namespace.to_string()),
                pinned: false,
                source_agent: Some("test".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("seed phase35 memory");
        sync_memory_to_corpus(&paths, &mem).expect("sync phase35 memory to corpus");
    }

    index_brain(&paths).expect("build Hybrid RAG indexes for phase 35 store");

    // 2. Mint a ReadOnly guest token scoped strictly to ["work"], and resolve optional Master
    //    bearer token without mutating process-wide env across parallel tests.
    let ro_token = create_guest_token(
        &paths,
        "work-readonly-p35-guest",
        vec!["work".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly guest token scoped to work");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let master_bearer =
        panyaforge::brain::tokens::master_token_from_env().map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // 3. Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) =
        bind_server(paths, 0, Arc::new(panyaforge::ui::render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 4. Seed retrieval feedback events across "work" and "personal" as Master so knowledge-gap
    //    detection has miss and correction signals in both scopes.
    for (namespace, kind, query, expected_answer) in [
        (
            "work",
            "low_confidence_miss",
            "How does work canary rollback drain queues WORK_P35_FB_MARKER?",
            None,
        ),
        (
            "work",
            "low_confidence_miss",
            "How does work canary rollback drain queues WORK_P35_FB_MARKER?",
            None,
        ),
        (
            "work",
            "user_correction",
            "What threshold triggers work canary abort WORK_P35_FB_MARKER?",
            Some("Abort canary above 250ms p99 latency WORK_P35_FB_MARKER."),
        ),
        (
            "personal",
            "low_confidence_miss",
            "Where are personal offline recovery keys stored PERSONAL_P35_SECRET_FB_MARKER?",
            None,
        ),
        (
            "personal",
            "low_confidence_miss",
            "Where are personal offline recovery keys stored PERSONAL_P35_SECRET_FB_MARKER?",
            None,
        ),
        (
            "personal",
            "user_correction",
            "When do personal backup codes rotate PERSONAL_P35_SECRET_FB_MARKER?",
            Some("Rotate personal backup codes quarterly PERSONAL_P35_SECRET_FB_MARKER."),
        ),
    ] {
        let mut payload = json!({
            "kind": kind,
            "query": query,
            "namespace": namespace,
            "top_score": 0.12,
        });
        if let Some(expected) = expected_answer {
            payload["expected_answer"] = json!(expected);
            payload["bad_answer"] = json!("Unknown.");
        }
        let fb_resp = apply_master(client.post(format!("{base}/api/bridge/feedback")))
            .json(&payload)
            .send()
            .await
            .expect("POST /api/bridge/feedback as Master");
        assert_eq!(
            fb_resp.status(),
            StatusCode::OK,
            "Master POST /api/bridge/feedback ({namespace}/{kind}) must return 200 OK"
        );
    }

    // 5. GET /api/brain/workflows: Master & ReadOnly Guest get 200 { ok: true, report: { workflows, error_fix_patterns, ... } }.
    let master_wf_resp = apply_master(client.get(format!("{base}/api/brain/workflows")))
        .send()
        .await
        .expect("GET /api/brain/workflows as Master");
    assert_eq!(
        master_wf_resp.status(),
        StatusCode::OK,
        "Master GET /api/brain/workflows must return 200 OK"
    );
    let master_wf_json: Value = master_wf_resp
        .json()
        .await
        .expect("parse Master workflows JSON");
    assert_eq!(master_wf_json["ok"], Value::Bool(true));
    let master_wf_report = &master_wf_json["report"];
    assert!(
        master_wf_report.is_object(),
        "Master workflows response missing report object: {master_wf_json}"
    );
    assert!(
        master_wf_report["workflows"].is_array(),
        "Master workflows report missing workflows array: {master_wf_json}"
    );
    assert!(
        master_wf_report["error_fix_patterns"].is_array(),
        "Master workflows report missing error_fix_patterns array: {master_wf_json}"
    );

    let ro_wf_resp = client
        .get(format!("{base}/api/brain/workflows"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/workflows as ReadOnly work guest");
    assert_eq!(
        ro_wf_resp.status(),
        StatusCode::OK,
        "ReadOnly work guest GET /api/brain/workflows must return 200 OK"
    );
    let ro_wf_json: Value = ro_wf_resp
        .json()
        .await
        .expect("parse ReadOnly guest workflows JSON");
    assert_eq!(ro_wf_json["ok"], Value::Bool(true));
    let ro_wf_report = &ro_wf_json["report"];
    assert!(
        ro_wf_report.is_object(),
        "ReadOnly guest workflows response missing report object: {ro_wf_json}"
    );
    let ro_workflows = ro_wf_report["workflows"]
        .as_array()
        .expect("ReadOnly guest workflows report missing workflows array");
    let ro_error_fixes = ro_wf_report["error_fix_patterns"]
        .as_array()
        .expect("ReadOnly guest workflows report missing error_fix_patterns array");
    for item in ro_workflows.iter().chain(ro_error_fixes.iter()) {
        assert_ne!(
            item.get("namespace").and_then(Value::as_str),
            Some("personal"),
            "ReadOnly work guest workflows item leaked personal namespace: {item}"
        );
    }
    let ro_wf_serialized = ro_wf_json.to_string();
    assert!(
        !ro_wf_serialized.contains("PERSONAL_P35_SECRET")
            && !ro_wf_serialized.to_ascii_lowercase().contains("personal"),
        "ReadOnly work guest GET /api/brain/workflows leaked personal data: {ro_wf_serialized}"
    );

    let ro_wf_personal_resp = client
        .get(format!("{base}/api/brain/workflows?namespace=personal"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/workflows?namespace=personal as ReadOnly work guest");
    assert_eq!(
        ro_wf_personal_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly work guest GET /api/brain/workflows?namespace=personal must return 403 Forbidden"
    );

    // 6. GET /api/brain/knowledge-gaps: Master & ReadOnly Guest get 200 { ok: true, report: { total_gaps, gaps, ... } }.
    let master_gaps_resp = apply_master(client.get(format!("{base}/api/brain/knowledge-gaps")))
        .send()
        .await
        .expect("GET /api/brain/knowledge-gaps as Master");
    assert_eq!(
        master_gaps_resp.status(),
        StatusCode::OK,
        "Master GET /api/brain/knowledge-gaps must return 200 OK"
    );
    let master_gaps_json: Value = master_gaps_resp
        .json()
        .await
        .expect("parse Master knowledge-gaps JSON");
    assert_eq!(master_gaps_json["ok"], Value::Bool(true));
    let master_gaps_report = &master_gaps_json["report"];
    assert!(
        master_gaps_report.is_object(),
        "Master knowledge-gaps response missing report object: {master_gaps_json}"
    );
    let master_total_gaps = master_gaps_report["total_gaps"]
        .as_u64()
        .expect("Master knowledge-gaps report missing total_gaps number");
    let master_gaps = master_gaps_report["gaps"]
        .as_array()
        .expect("Master knowledge-gaps report missing gaps array");
    assert!(
        usize::try_from(master_total_gaps).expect("master total_gaps fits in usize")
            >= master_gaps.len(),
        "Master knowledge-gaps total_gaps ({master_total_gaps}) must be >= gaps.len() ({}): {master_gaps_json}",
        master_gaps.len()
    );

    let ro_gaps_resp = client
        .get(format!("{base}/api/brain/knowledge-gaps"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/knowledge-gaps as ReadOnly work guest");
    assert_eq!(
        ro_gaps_resp.status(),
        StatusCode::OK,
        "ReadOnly work guest GET /api/brain/knowledge-gaps must return 200 OK"
    );
    let ro_gaps_json: Value = ro_gaps_resp
        .json()
        .await
        .expect("parse ReadOnly guest knowledge-gaps JSON");
    assert_eq!(ro_gaps_json["ok"], Value::Bool(true));
    let ro_gaps_report = &ro_gaps_json["report"];
    assert!(
        ro_gaps_report.is_object(),
        "ReadOnly guest knowledge-gaps response missing report object: {ro_gaps_json}"
    );
    let ro_total_gaps = ro_gaps_report["total_gaps"]
        .as_u64()
        .expect("ReadOnly guest knowledge-gaps report missing total_gaps number");
    let ro_gaps = ro_gaps_report["gaps"]
        .as_array()
        .expect("ReadOnly guest knowledge-gaps report missing gaps array");
    assert!(
        usize::try_from(ro_total_gaps).expect("guest total_gaps fits in usize") >= ro_gaps.len(),
        "ReadOnly guest knowledge-gaps total_gaps ({ro_total_gaps}) must be >= gaps.len() ({}): {ro_gaps_json}",
        ro_gaps.len()
    );
    assert!(
        master_total_gaps >= ro_total_gaps,
        "Master total_gaps ({master_total_gaps}) must be >= ReadOnly work guest total_gaps ({ro_total_gaps})"
    );
    for gap in ro_gaps {
        assert_ne!(
            gap.get("namespace").and_then(Value::as_str),
            Some("personal"),
            "ReadOnly work guest knowledge gap leaked personal namespace: {gap}"
        );
    }
    let ro_gaps_serialized = ro_gaps_json.to_string();
    assert!(
        !ro_gaps_serialized.contains("PERSONAL_P35_SECRET")
            && !ro_gaps_serialized.to_ascii_lowercase().contains("personal"),
        "ReadOnly work guest GET /api/brain/knowledge-gaps leaked personal gaps: {ro_gaps_serialized}"
    );

    let ro_gaps_personal_resp = client
        .get(format!("{base}/api/brain/knowledge-gaps?namespace=personal"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/knowledge-gaps?namespace=personal as ReadOnly work guest");
    assert_eq!(
        ro_gaps_personal_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly work guest GET /api/brain/knowledge-gaps?namespace=personal must return 403 Forbidden"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase41_43_hippo_dual_graph_and_conductance_http() {
    use panyaforge::graphrag::hippo_dual_graph_path;

    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase41-43-hippo-conductance-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Seed "alpha" and "beta" notes into an isolated store without pre-building hippo_dual_graph.json.
    for (namespace, kind, title, content) in [
        (
            "alpha",
            MemoryKind::Decision,
            "Alpha Routing Architecture",
            "AlphaRouter connects to PrimaryCache for deterministic local retrieval and causal latency auditing.",
        ),
        (
            "alpha",
            MemoryKind::Procedural,
            "Alpha Cache Runbook",
            "PrimaryCache synchronizes with AlphaIndex using incremental WAL checkpoints.",
        ),
        (
            "beta",
            MemoryKind::Decision,
            "Beta Vault Ledger",
            "BETA_P43_SECRET_LEDGER BetaLedger tracks ArchivePipeline inside isolated private storage.",
        ),
        (
            "beta",
            MemoryKind::Procedural,
            "Beta Offline Backup",
            "BETA_P43_SECRET_BACKUP ArchivePipeline replicates BetaLedger to offline cold vault.",
        ),
    ] {
        let mem = remember(
            &paths,
            RememberRequest {
                content: content.to_string(),
                title: Some(title.to_string()),
                kind: Some(kind),
                namespace: Some(namespace.to_string()),
                pinned: false,
                source_agent: Some("test".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("seed hippo memory");
        sync_memory_to_corpus(&paths, &mem).expect("sync hippo memory to corpus");
    }

    let hippo_path = hippo_dual_graph_path(&paths);
    assert!(
        !hippo_path.exists(),
        "hippo_dual_graph.json must not exist prior to build"
    );

    // Mint ReadOnly and ReadWrite guest tokens scoped strictly to ["alpha"].
    let ro_token = create_guest_token(
        &paths,
        "alpha-readonly-p43-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly alpha guest token");
    let rw_token = create_guest_token(
        &paths,
        "alpha-readwrite-p43-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadWrite,
        Some(7),
    )
    .expect("create ReadWrite alpha guest token");

    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);
    let rw_bearer = format!("Bearer {}", rw_token.plaintext_token);

    let master_bearer =
        panyaforge::brain::tokens::master_token_from_env().map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) = bind_server(
        paths.clone(),
        0,
        Arc::new(panyaforge::ui::render_live_app),
    )
    .await
    .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 2. POST /api/graph/hippo/build must return 403 Forbidden for BOTH ReadOnly and ReadWrite guests.
    for (label, bearer) in [("ReadOnly", &ro_bearer), ("ReadWrite", &rw_bearer)] {
        let build_resp = client
            .post(format!("{base}/api/graph/hippo/build"))
            .header("Authorization", bearer)
            .send()
            .await
            .expect("POST /api/graph/hippo/build as guest");
        assert_eq!(
            build_resp.status(),
            StatusCode::FORBIDDEN,
            "{label} alpha guest POST /api/graph/hippo/build must return 403 Forbidden"
        );
        assert!(
            !hippo_dual_graph_path(&paths).exists(),
            "{label} guest rejected build must not write hippo_dual_graph.json"
        );
    }

    // 3. GET /api/graph/hippo/stats returns 200 OK for ReadOnly alpha guest with zero "beta"
    //    namespaces and zero disk writes.
    let stats_resp = client
        .get(format!("{base}/api/graph/hippo/stats"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/graph/hippo/stats as ReadOnly alpha guest");
    assert_eq!(
        stats_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest GET /api/graph/hippo/stats must return 200 OK"
    );
    let stats_json: Value = stats_resp
        .json()
        .await
        .expect("parse ReadOnly guest hippo stats JSON");
    assert_eq!(stats_json["ok"], Value::Bool(true));
    let stats_namespaces = stats_json["stats"]["namespaces"]
        .as_array()
        .expect("hippo stats missing namespaces array");
    assert!(
        !stats_namespaces.is_empty()
            && stats_namespaces
                .iter()
                .all(|ns| ns.as_str() == Some("alpha")),
        "ReadOnly alpha guest stats namespaces must contain only 'alpha': {stats_json}"
    );
    assert!(
        !stats_json.to_string().to_ascii_lowercase().contains("beta"),
        "ReadOnly alpha guest GET /api/graph/hippo/stats leaked beta metadata: {stats_json}"
    );
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "ReadOnly alpha guest GET /api/graph/hippo/stats must perform zero disk writes"
    );

    // 4. POST /api/graph/hippo/query & POST /api/graph/hippo/conductance return 200 OK for
    //    ReadOnly alpha guest with zero "beta" leakage and zero disk writes, while
    //    namespace: "beta" returns 403 Forbidden.
    let query_resp = client
        .post(format!("{base}/api/graph/hippo/query"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "AlphaRouter PrimaryCache",
            "top_k": 5,
        }))
        .send()
        .await
        .expect("POST /api/graph/hippo/query as ReadOnly alpha guest");
    assert_eq!(
        query_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/graph/hippo/query must return 200 OK"
    );
    let query_json: Value = query_resp
        .json()
        .await
        .expect("parse ReadOnly guest hippo query JSON");
    assert_eq!(query_json["ok"], Value::Bool(true));
    let query_hits = query_json["response"]["hits"]
        .as_array()
        .expect("hippo query response missing hits array");
    assert!(
        !query_hits.is_empty(),
        "ReadOnly alpha guest hippo query should return alpha hits: {query_json}"
    );
    assert!(
        query_hits
            .iter()
            .all(|h| h.get("namespace").and_then(Value::as_str) == Some("alpha")),
        "ReadOnly alpha guest hippo query returned non-alpha hit: {query_json}"
    );
    let query_serialized = query_json.to_string();
    assert!(
        !query_serialized.contains("BETA_P43_SECRET")
            && !query_serialized.contains("BetaLedger")
            && !query_serialized.contains("ArchivePipeline")
            && !query_serialized.to_ascii_lowercase().contains("\"beta\""),
        "ReadOnly alpha guest POST /api/graph/hippo/query leaked beta content: {query_serialized}"
    );
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "ReadOnly alpha guest POST /api/graph/hippo/query must perform zero disk writes"
    );

    let query_beta_resp = client
        .post(format!("{base}/api/graph/hippo/query"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "BetaLedger ArchivePipeline",
            "namespace": "beta",
        }))
        .send()
        .await
        .expect("POST /api/graph/hippo/query namespace=beta as ReadOnly alpha guest");
    assert_eq!(
        query_beta_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly alpha guest POST /api/graph/hippo/query with namespace=beta must return 403 Forbidden"
    );
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "Forbidden hippo query must perform zero disk writes"
    );

    let cond_resp = client
        .post(format!("{base}/api/graph/hippo/conductance"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "Why does AlphaRouter connect to PrimaryCache?",
            "top_k": 5,
            "enable_typed_conductance": true,
            "enable_pattern_separation": true,
        }))
        .send()
        .await
        .expect("POST /api/graph/hippo/conductance as ReadOnly alpha guest");
    assert_eq!(
        cond_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/graph/hippo/conductance must return 200 OK"
    );
    let cond_json: Value = cond_resp
        .json()
        .await
        .expect("parse ReadOnly guest hippo conductance JSON");
    assert_eq!(cond_json["ok"], Value::Bool(true));
    assert_eq!(
        cond_json["conductance"]["pattern_separation"]["enabled"],
        Value::Bool(true)
    );
    let cond_hits = cond_json["conductance"]["response"]["hits"]
        .as_array()
        .expect("hippo conductance response missing hits array");
    assert!(
        !cond_hits.is_empty(),
        "ReadOnly alpha guest hippo conductance should return alpha hits: {cond_json}"
    );
    assert!(
        cond_hits
            .iter()
            .all(|h| h.get("namespace").and_then(Value::as_str) == Some("alpha")),
        "ReadOnly alpha guest hippo conductance returned non-alpha hit: {cond_json}"
    );
    let cond_serialized = cond_json.to_string();
    assert!(
        !cond_serialized.contains("BETA_P43_SECRET")
            && !cond_serialized.contains("BetaLedger")
            && !cond_serialized.contains("ArchivePipeline")
            && !cond_serialized.to_ascii_lowercase().contains("\"beta\""),
        "ReadOnly alpha guest POST /api/graph/hippo/conductance leaked beta content: {cond_serialized}"
    );
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "ReadOnly alpha guest POST /api/graph/hippo/conductance must perform zero disk writes"
    );

    let cond_beta_resp = client
        .post(format!("{base}/api/graph/hippo/conductance"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "BetaLedger ArchivePipeline",
            "namespace": "beta",
        }))
        .send()
        .await
        .expect("POST /api/graph/hippo/conductance namespace=beta as ReadOnly alpha guest");
    assert_eq!(
        cond_beta_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly alpha guest POST /api/graph/hippo/conductance with namespace=beta must return 403 Forbidden"
    );
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "Forbidden hippo conductance query must perform zero disk writes"
    );

    // 5. Master/unscoped POST /api/graph/hippo/build returns 200 OK and persists hippo_dual_graph.json.
    let master_build_resp = apply_master(client.post(format!("{base}/api/graph/hippo/build")))
        .send()
        .await
        .expect("POST /api/graph/hippo/build as Master");
    assert_eq!(
        master_build_resp.status(),
        StatusCode::OK,
        "Master POST /api/graph/hippo/build must return 200 OK"
    );
    let master_build_json: Value = master_build_resp
        .json()
        .await
        .expect("parse Master hippo build JSON");
    assert_eq!(master_build_json["ok"], Value::Bool(true));
    let built_namespaces = master_build_json["stats"]["namespaces"]
        .as_array()
        .expect("Master hippo build stats missing namespaces array");
    assert!(
        built_namespaces.iter().any(|ns| ns.as_str() == Some("alpha"))
            && built_namespaces.iter().any(|ns| ns.as_str() == Some("beta")),
        "Master hippo build stats must include both alpha and beta namespaces: {master_build_json}"
    );
    assert!(
        hippo_path.is_file(),
        "Master POST /api/graph/hippo/build must persist hippo_dual_graph.json"
    );
    let persisted_raw =
        fs::read_to_string(&hippo_path).expect("read persisted hippo_dual_graph.json");
    let persisted_json: Value =
        serde_json::from_str(&persisted_raw).expect("parse persisted hippo_dual_graph.json");
    assert!(
        persisted_json["passages"]
            .as_array()
            .is_some_and(|p| p.len() >= 4),
        "Persisted hippo_dual_graph.json must contain all seeded passages"
    );

    server_task.abort();
}

#[tokio::test]
async fn e2e_phase48_http_proxy_hippo_prospective_and_v5_summary() {
    use panyaforge::graphrag::graph::graph_file_path;
    use panyaforge::graphrag::hippo::{hippo_dual_graph_path, synaptic_weights_path};
    use panyaforge::rag::bm25::bm25_index_path;
    use panyaforge::rag::rag_stats_path;
    use panyaforge::rag::vector::vector_index_path;

    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("live-phase48-hippo-v5-store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // Seed isolated notes in "alpha" and "beta" without pre-building graph/RAG/plasticity artifacts.
    for (namespace, kind, title, content) in [
        (
            "alpha",
            MemoryKind::Decision,
            "Alpha Routing Architecture",
            "AlphaRouter connects to PrimaryCache for deterministic local retrieval and causal latency auditing.",
        ),
        (
            "alpha",
            MemoryKind::Procedural,
            "Alpha Cache Runbook",
            "PrimaryCache synchronizes with AlphaIndex using incremental WAL checkpoints.",
        ),
        (
            "beta",
            MemoryKind::Decision,
            "Beta Vault Ledger",
            "BETA_P48_SECRET_LEDGER BetaLedger tracks ArchivePipeline inside isolated private storage.",
        ),
        (
            "beta",
            MemoryKind::Procedural,
            "Beta Offline Backup",
            "BETA_P48_SECRET_BACKUP ArchivePipeline replicates BetaLedger to offline cold vault.",
        ),
    ] {
        let mem = remember(
            &paths,
            RememberRequest {
                content: content.to_string(),
                title: Some(title.to_string()),
                kind: Some(kind),
                namespace: Some(namespace.to_string()),
                pinned: false,
                source_agent: Some("test".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("seed phase48 memory");
        sync_memory_to_corpus(&paths, &mem).expect("sync phase48 memory to corpus");
    }

    let hippo_path = hippo_dual_graph_path(&paths);
    let kg_path = graph_file_path(&paths);
    let weights_path = synaptic_weights_path(&paths);
    let bm25_path = bm25_index_path(&paths);
    let vector_path = vector_index_path(&paths);
    let stats_path = rag_stats_path(&paths);
    let assert_zero_disk_writes = |stage: &str| {
        assert!(
            !hippo_path.exists(),
            "{stage}: must perform zero disk writes (found hippo_dual_graph.json)"
        );
        assert!(
            !kg_path.exists(),
            "{stage}: must perform zero disk writes (found knowledge_graph.json)"
        );
        assert!(
            !weights_path.exists(),
            "{stage}: must perform zero disk writes (found synaptic weights)"
        );
        assert!(
            !bm25_path.exists(),
            "{stage}: must perform zero disk writes (found bm25 index)"
        );
        assert!(
            !vector_path.exists(),
            "{stage}: must perform zero disk writes (found vector index)"
        );
        assert!(
            !stats_path.exists(),
            "{stage}: must perform zero disk writes (found rag stats)"
        );
        assert!(
            !paths.profile_json.exists(),
            "{stage}: must perform zero disk writes (found profile.json)"
        );
    };
    assert_zero_disk_writes("initial seeded store");

    let assert_no_beta_leak = |stage: &str, payload: &Value| {
        let serialized = payload.to_string();
        assert!(
            !serialized.contains("BETA_P48_SECRET")
                && !serialized.contains("BetaLedger")
                && !serialized.contains("ArchivePipeline")
                && !serialized.to_ascii_lowercase().contains("\"beta\""),
            "{stage}: leaked beta content: {serialized}"
        );
    };

    // Mint a ReadOnly guest token scoped strictly to ["alpha"].
    let ro_token = create_guest_token(
        &paths,
        "alpha-readonly-p48-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly alpha guest token");
    let ro_bearer = format!("Bearer {}", ro_token.plaintext_token);

    let master_bearer =
        panyaforge::brain::tokens::master_token_from_env().map(|tok| format!("Bearer {tok}"));
    let apply_master = |req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(auth) = master_bearer.as_deref() {
            req.header("Authorization", auth)
        } else {
            req
        }
    };

    // Bind live Axum HTTP server on 127.0.0.1:0.
    let (addr, listener, router) = bind_server(
        paths.clone(),
        0,
        Arc::new(panyaforge::ui::render_live_app),
    )
    .await
    .expect("bind live Axum server on 127.0.0.1:0");

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 1. GET /v1/models advertises BOTH "panyaforge-hippo" and "panyaforge-prospective".
    let models_resp = client
        .get(format!("{base}/v1/models"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /v1/models as ReadOnly alpha guest");
    assert_eq!(
        models_resp.status(),
        StatusCode::OK,
        "GET /v1/models must return 200 OK"
    );
    let models_json: Value = models_resp.json().await.expect("parse /v1/models JSON");
    assert_eq!(models_json["object"], "list");
    let models_data = models_json["data"]
        .as_array()
        .expect("/v1/models response missing data array");
    for expected_model in ["panyaforge-hippo", "panyaforge-prospective"] {
        let entry = models_data
            .iter()
            .find(|item| item.get("id").and_then(Value::as_str) == Some(expected_model))
            .unwrap_or_else(|| {
                panic!("/v1/models must advertise {expected_model}: {models_json}")
            });
        assert_eq!(
            entry["panyaforge"]["kind"],
            "virtual_proxy",
            "{expected_model} must have kind == virtual_proxy: {entry}"
        );
        assert!(
            entry["panyaforge"]["default_retrieval_mode"]
                .as_str()
                .is_some_and(|m| !m.trim().is_empty()),
            "{expected_model} must declare a non-empty default_retrieval_mode: {entry}"
        );
    }

    // 2. POST /v1/chat/completions (panyaforge-hippo & panyaforge-prospective, dry_run: true)
    //    return 200 OK with grounded citations and zero "beta" leakage for scoped "alpha" guest.
    for model_id in ["panyaforge-hippo", "panyaforge-prospective"] {
        let chat_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("Authorization", &ro_bearer)
            .json(&json!({
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "How does AlphaRouter connect to PrimaryCache?"
                    }
                ],
                "dry_run": true,
            }))
            .send()
            .await
            .unwrap_or_else(|e| panic!("POST /v1/chat/completions ({model_id}) failed: {e}"));
        assert_eq!(
            chat_resp.status(),
            StatusCode::OK,
            "ReadOnly alpha guest POST /v1/chat/completions ({model_id}, dry_run) must return 200 OK"
        );
        let chat_json: Value = chat_resp
            .json()
            .await
            .unwrap_or_else(|e| panic!("parse /v1/chat/completions ({model_id}) JSON: {e}"));
        assert_eq!(chat_json["object"], "chat.completion");
        assert_eq!(chat_json["model"], model_id);
        assert_eq!(chat_json["panyaforge_context"]["upstream_mode"], "dry_run");

        let citations = chat_json["panyaforge_context"]["citations"]
            .as_array()
            .unwrap_or_else(|| {
                panic!("{model_id} response missing panyaforge_context.citations: {chat_json}")
            });
        assert!(
            !citations.is_empty(),
            "{model_id} dry_run must return grounded citations: {chat_json}"
        );
        assert!(
            citations.iter().all(|c| {
                c.get("citation_id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| !id.trim().is_empty())
                    && (c
                        .get("title")
                        .and_then(Value::as_str)
                        .is_some_and(|t| !t.trim().is_empty())
                        || c.get("doc_id")
                            .and_then(Value::as_str)
                            .is_some_and(|d| !d.trim().is_empty()))
            }),
            "{model_id} citations must have non-empty citation_id and title/doc_id: {chat_json}"
        );

        let content = chat_json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_else(|| panic!("{model_id} missing assistant message content: {chat_json}"));
        assert!(
            content.contains("Citations:")
                && (content.contains("AlphaRouter")
                    || content.contains("PrimaryCache")
                    || content.contains("AlphaIndex")),
            "{model_id} dry_run content must contain grounded alpha context and Citations: {content}"
        );
        assert_no_beta_leak(&format!("POST /v1/chat/completions ({model_id})"), &chat_json);

        // Explicit out-of-scope namespace="beta" probe must be rejected with 403 Forbidden.
        let beta_chat_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .header("Authorization", &ro_bearer)
            .json(&json!({
                "model": model_id,
                "namespace": "beta",
                "messages": [
                    {
                        "role": "user",
                        "content": "Summarize BetaLedger ArchivePipeline"
                    }
                ],
                "dry_run": true,
            }))
            .send()
            .await
            .unwrap_or_else(|e| {
                panic!("POST /v1/chat/completions ({model_id}, namespace=beta) failed: {e}")
            });
        assert_eq!(
            beta_chat_resp.status(),
            StatusCode::FORBIDDEN,
            "ReadOnly alpha guest POST /v1/chat/completions ({model_id}) with namespace=beta must return 403 Forbidden"
        );
    }
    assert_zero_disk_writes("after dry_run /v1/chat/completions for hippo & prospective");

    // 3. GET /api/brain/beyond-paper/summary returns 200 OK with hippo_v5.wave2_ready == true
    //    and hippo_v5.prospective_ready == true (verified for both Master and ReadOnly guest).
    let master_summary_resp = apply_master(client.get(format!("{base}/api/brain/beyond-paper/summary")))
        .send()
        .await
        .expect("GET /api/brain/beyond-paper/summary as Master");
    assert_eq!(
        master_summary_resp.status(),
        StatusCode::OK,
        "Master GET /api/brain/beyond-paper/summary must return 200 OK"
    );
    let master_summary_json: Value = master_summary_resp
        .json()
        .await
        .expect("parse Master beyond-paper summary JSON");
    assert_eq!(master_summary_json["ok"], Value::Bool(true));
    assert_eq!(
        master_summary_json["summary"]["hippo_v5"]["wave2_ready"],
        Value::Bool(true),
        "Master beyond-paper summary must report hippo_v5.wave2_ready == true: {master_summary_json}"
    );
    assert_eq!(
        master_summary_json["summary"]["hippo_v5"]["prospective_ready"],
        Value::Bool(true),
        "Master beyond-paper summary must report hippo_v5.prospective_ready == true: {master_summary_json}"
    );

    let guest_summary_resp = client
        .get(format!("{base}/api/brain/beyond-paper/summary"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/beyond-paper/summary as ReadOnly alpha guest");
    assert_eq!(
        guest_summary_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest GET /api/brain/beyond-paper/summary must return 200 OK"
    );
    let guest_summary_json: Value = guest_summary_resp
        .json()
        .await
        .expect("parse ReadOnly guest beyond-paper summary JSON");
    assert_eq!(guest_summary_json["ok"], Value::Bool(true));
    assert_eq!(
        guest_summary_json["summary"]["hippo_v5"]["wave2_ready"],
        Value::Bool(true),
        "ReadOnly alpha guest beyond-paper summary must report hippo_v5.wave2_ready == true: {guest_summary_json}"
    );
    assert_eq!(
        guest_summary_json["summary"]["hippo_v5"]["prospective_ready"],
        Value::Bool(true),
        "ReadOnly alpha guest beyond-paper summary must report hippo_v5.prospective_ready == true: {guest_summary_json}"
    );
    assert_no_beta_leak("GET /api/brain/beyond-paper/summary (ReadOnly alpha)", &guest_summary_json);
    assert_zero_disk_writes("after GET /api/brain/beyond-paper/summary");

    // 4. POST /api/graph/hippo/wave2, POST /api/rag/prospective, and GET /api/graph/hippo/plasticity
    //    all return 200 OK for ReadOnly "alpha" guest with ZERO disk writes and zero "beta" leakage.
    let wave2_resp = client
        .post(format!("{base}/api/graph/hippo/wave2"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "AlphaRouter PrimaryCache",
            "top_k": 5,
        }))
        .send()
        .await
        .expect("POST /api/graph/hippo/wave2 as ReadOnly alpha guest");
    assert_eq!(
        wave2_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/graph/hippo/wave2 must return 200 OK"
    );
    let wave2_json: Value = wave2_resp
        .json()
        .await
        .expect("parse ReadOnly guest hippo wave2 JSON");
    assert_eq!(wave2_json["ok"], Value::Bool(true));
    let wave2_hits = wave2_json["wave2"]["hits"]
        .as_array()
        .expect("wave2 response missing hits array");
    assert!(
        !wave2_hits.is_empty()
            && wave2_hits
                .iter()
                .all(|h| h.get("namespace").and_then(Value::as_str) == Some("alpha")),
        "ReadOnly alpha guest POST /api/graph/hippo/wave2 must return only alpha hits: {wave2_json}"
    );
    assert_no_beta_leak("POST /api/graph/hippo/wave2 (ReadOnly alpha)", &wave2_json);
    assert_zero_disk_writes("after ReadOnly guest POST /api/graph/hippo/wave2");

    let wave2_beta_resp = client
        .post(format!("{base}/api/graph/hippo/wave2"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "BetaLedger ArchivePipeline",
            "namespace": "beta",
        }))
        .send()
        .await
        .expect("POST /api/graph/hippo/wave2 namespace=beta as ReadOnly alpha guest");
    assert_eq!(
        wave2_beta_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly alpha guest POST /api/graph/hippo/wave2 with namespace=beta must return 403 Forbidden"
    );
    assert_zero_disk_writes("after forbidden POST /api/graph/hippo/wave2");

    let prospective_resp = client
        .post(format!("{base}/api/rag/prospective"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "AlphaRouter PrimaryCache",
            "active_file": "src/server/routes_brain.rs",
            "top_k": 5,
        }))
        .send()
        .await
        .expect("POST /api/rag/prospective as ReadOnly alpha guest");
    assert_eq!(
        prospective_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest POST /api/rag/prospective must return 200 OK"
    );
    let prospective_json: Value = prospective_resp
        .json()
        .await
        .expect("parse ReadOnly guest prospective JSON");
    assert_eq!(prospective_json["ok"], Value::Bool(true));
    let prosp_hits = prospective_json["prospective"]["next_hop_passages"]
        .as_array()
        .expect("prospective response missing next_hop_passages array");
    assert!(
        !prosp_hits.is_empty()
            && prosp_hits
                .iter()
                .all(|h| h.get("namespace").and_then(Value::as_str) == Some("alpha")),
        "ReadOnly alpha guest POST /api/rag/prospective must return only alpha passages: {prospective_json}"
    );
    assert_eq!(
        prospective_json["prospective"]["code_blast_hint"]["omitted_for_scope"],
        Value::Bool(true),
        "ReadOnly alpha guest POST /api/rag/prospective must omit unscoped code_blast_hint: {prospective_json}"
    );
    assert_no_beta_leak("POST /api/rag/prospective (ReadOnly alpha)", &prospective_json);
    assert_zero_disk_writes("after ReadOnly guest POST /api/rag/prospective");

    let prospective_beta_resp = client
        .post(format!("{base}/api/rag/prospective"))
        .header("Authorization", &ro_bearer)
        .json(&json!({
            "query": "BetaLedger ArchivePipeline",
            "namespace": "beta",
        }))
        .send()
        .await
        .expect("POST /api/rag/prospective namespace=beta as ReadOnly alpha guest");
    assert_eq!(
        prospective_beta_resp.status(),
        StatusCode::FORBIDDEN,
        "ReadOnly alpha guest POST /api/rag/prospective with namespace=beta must return 403 Forbidden"
    );
    assert_zero_disk_writes("after forbidden POST /api/rag/prospective");

    let plasticity_resp = client
        .get(format!("{base}/api/graph/hippo/plasticity"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/graph/hippo/plasticity as ReadOnly alpha guest");
    assert_eq!(
        plasticity_resp.status(),
        StatusCode::OK,
        "ReadOnly alpha guest GET /api/graph/hippo/plasticity must return 200 OK"
    );
    let plasticity_json: Value = plasticity_resp
        .json()
        .await
        .expect("parse ReadOnly guest hippo plasticity JSON");
    assert_eq!(plasticity_json["ok"], Value::Bool(true));
    assert_eq!(
        plasticity_json["plasticity"]["total_tracked_edges"].as_u64(),
        Some(0),
        "Fresh store ReadOnly alpha guest GET /api/graph/hippo/plasticity should report 0 tracked edges: {plasticity_json}"
    );
    assert_no_beta_leak(
        "GET /api/graph/hippo/plasticity (ReadOnly alpha)",
        &plasticity_json,
    );
    assert_zero_disk_writes("after ReadOnly guest GET /api/graph/hippo/plasticity");

    server_task.abort();
}

#[tokio::test]
async fn test_pure_rust_serve_manager_native_dry_run_and_bind_security() {
    use panyaforge::deploy::runner::ServeManager;

    // 1. Legacy Python serve bridge must not exist in Pure Rust repository.
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        !manifest_dir.join("bridges").join("serve_bridge.py").exists(),
        "bridges/serve_bridge.py must be removed in Pure Rust architecture"
    );

    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("serve-native-store"));
    paths.ensure_dirs().expect("ensure store dirs");
    let mgr = ServeManager::new();

    // 2. Native Pure Rust dry-run on loopback succeeds without any Python bridge.
    let loopback_cfg = DeployConfig {
        engine: DeployEngine::Vllm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        served_model_name: "pure-rust-dryrun".to_string(),
        host: "127.0.0.1".to_string(),
        port: 18090,
        gpu_profile: "rtx_4090_24g".to_string(),
        quantization: "auto".to_string(),
        ..DeployConfig::default()
    };
    let info = mgr
        .start_serve(&paths, loopback_cfg, true)
        .await
        .expect("Pure Rust ServeManager native dry-run must succeed on 127.0.0.1");
    assert_eq!(info.engine, "vllm");
    assert_eq!(info.host, "127.0.0.1");
    assert_eq!(info.port, 18090);
    assert!(info.openai_url.contains("18090"));
    assert!(
        paths
            .deployments
            .join(format!("serve_{}.json", info.id))
            .is_file(),
        "ServeManager must persist serve_<id>.json"
    );
    assert!(
        Path::new(&info.log_path).is_file(),
        "ServeManager must create serve log file at {}",
        info.log_path
    );
    assert!(
        mgr.list_serves().iter().any(|s| s.id == info.id),
        "ServeManager::list_serves must include active dry-run serve process"
    );
    let _ = mgr.stop_serve(&info.id);

    // 3. Fail-closed bind security: non-loopback host rejected unless explicitly opted in.
    let remote_opt_in = std::env::var("PANYAFORGE_ALLOW_REMOTE_BIND")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    if !remote_opt_in {
        let non_loopback = DeployConfig {
            engine: DeployEngine::Vllm,
            model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            host: "0.0.0.0".to_string(),
            port: 18091,
            ..DeployConfig::default()
        };
        assert!(
            mgr.start_serve(&paths, non_loopback, true).await.is_err(),
            "ServeManager must refuse non-loopback 0.0.0.0 bind without explicit opt-in"
        );
    }

    // 4. Reject invalid port (0) and empty model_path.
    let bad_port = DeployConfig {
        engine: DeployEngine::Vllm,
        model_path: "Qwen/Qwen2.5-7B-Instruct".to_string(),
        host: "127.0.0.1".to_string(),
        port: 0,
        ..DeployConfig::default()
    };
    assert!(
        mgr.start_serve(&paths, bad_port, true).await.is_err(),
        "ServeManager must reject port 0"
    );

    let empty_model = DeployConfig {
        engine: DeployEngine::Vllm,
        model_path: "   ".to_string(),
        host: "127.0.0.1".to_string(),
        port: 18092,
        ..DeployConfig::default()
    };
    assert!(
        mgr.start_serve(&paths, empty_model, true).await.is_err(),
        "ServeManager must reject empty model_path"
    );

    // 5. OpenAI health probe rejects empty and invalid URLs safely.
    assert!(!ServeManager::probe_openai_health("").await);
    assert!(!ServeManager::probe_openai_health("not-a-url").await);
}
