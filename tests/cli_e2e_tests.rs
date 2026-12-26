use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use tempfile::tempdir;

const BIN: &str = env!("CARGO_BIN_EXE_panyaforge");

fn panyaforge_cmd(store: &Path) -> Command {
    let iso_home = store.join("_isolated_home");
    let _ = fs::create_dir_all(&iso_home);
    let mut cmd = Command::new(BIN);
    cmd.env("PANYAFORGE_HOME", store)
        .env("DATA_FACTORY_HOME", store)
        .env("PANYAFORGE_NO_OPEN", "1")
        .env("DATA_FACTORY_NO_OPEN", "1")
        .env("HOME", &iso_home)
        .env("USERPROFILE", &iso_home)
        .env("HF_HOME", iso_home.join("hf"))
        .env("XDG_CONFIG_HOME", iso_home.join(".config"));
    cmd
}

fn run_ok(store: &Path, args: &[&str]) -> Output {
    let output = panyaforge_cmd(store)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to execute panyaforge {args:?}: {e}"));
    assert!(
        output.status.success(),
        "panyaforge {args:?} failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn stdout_str(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_str(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn write_claude_session(path: &Path, turns: &[(&str, &str)], with_tool_call: bool) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fake claude session dir");
    }
    let mut lines = Vec::new();
    for (idx, (prompt, answer)) in turns.iter().enumerate() {
        let user_ts = format!("2026-02-10T10:{idx:02}:00Z");
        let asst_ts = format!("2026-02-10T10:{idx:02}:05Z");
        lines.push(
            json!({
                "type": "user",
                "timestamp": user_ts,
                "cwd": "/tmp/panyaforge-e2e",
                "message": {
                    "role": "user",
                    "content": prompt
                }
            })
            .to_string(),
        );

        if with_tool_call && idx == 0 {
            let call_id = format!("call_e2e_{idx}");
            lines.push(
                json!({
                    "type": "assistant",
                    "timestamp": format!("2026-02-10T10:{idx:02}:02Z"),
                    "message": {
                        "role": "assistant",
                        "model": "claude-sonnet-4",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": call_id,
                                "name": "inspect_config",
                                "input": { "target": "deploy.yaml" }
                            }
                        ]
                    }
                })
                .to_string(),
            );
            lines.push(
                json!({
                    "type": "user",
                    "timestamp": format!("2026-02-10T10:{idx:02}:03Z"),
                    "cwd": "/tmp/panyaforge-e2e",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": call_id,
                                "content": "engine=vllm tensor_parallel=1 quantization=fp8"
                            }
                        ]
                    }
                })
                .to_string(),
            );
        }

        lines.push(
            json!({
                "type": "assistant",
                "timestamp": asst_ts,
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4",
                    "content": [
                        {
                            "type": "text",
                            "text": answer
                        }
                    ]
                }
            })
            .to_string(),
        );
    }

    fs::write(path, format!("{}\n", lines.join("\n"))).expect("write claude jsonl");
}

#[test]
fn test_cli_version_help_and_doctor() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    let ver_out = run_ok(&store, &["--version"]);
    let ver_stdout = stdout_str(&ver_out);
    assert!(
        ver_stdout.contains("panyaforge"),
        "expected 'panyaforge' in --version output, got: {ver_stdout}"
    );
    assert!(
        ver_stdout.contains(env!("CARGO_PKG_VERSION")),
        "expected crate version in --version output, got: {ver_stdout}"
    );

    let help_out = run_ok(&store, &["--help"]);
    let help_stdout = stdout_str(&help_out);
    for subcmd in [
        "collect",
        "import",
        "ocr",
        "asr",
        "preprocess",
        "postprocess",
        "eval",
        "model-card",
        "export",
        "finetune",
        "deploy",
        "serve-model",
        "hf",
        "search",
        "serve",
        "show",
        "mcp",
        "install",
        "doctor",
    ] {
        assert!(
            help_stdout.contains(subcmd),
            "expected subcommand '{subcmd}' in --help output"
        );
    }

    let doctor_out = run_ok(&store, &["doctor", "--json"]);
    let doctor_json: Value =
        serde_json::from_str(&stdout_str(&doctor_out)).expect("doctor --json must be valid JSON");
    assert_eq!(doctor_json["app_name"], "PanyaForge");
    assert!(
        doctor_json["hardware"].is_object(),
        "doctor --json missing 'hardware' object"
    );
    assert!(
        doctor_json["hardware"]["os"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "doctor --json hardware.os missing"
    );
    assert!(
        doctor_json["hardware"]["arch"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "doctor --json hardware.arch missing"
    );
    let store_path = doctor_json["store_path"]
        .as_str()
        .expect("doctor --json missing 'store_path' string");
    assert_eq!(
        Path::new(store_path),
        store.as_path(),
        "doctor --json must resolve isolated PANYAFORGE_HOME store"
    );
    assert!(
        doctor_json["mcp_clients"].is_array(),
        "doctor --json missing 'mcp_clients' array"
    );
    assert!(
        doctor_json["profile"].is_object(),
        "doctor --json missing 'profile' object"
    );
}

#[test]
fn test_cli_full_data_pipeline_and_all_exports() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let fake_home = dir.path().join("fake_home");
    let claude_proj = fake_home.join(".claude").join("projects").join("demo-proj");

    let sessions: [(&str, &str, &str, bool); 8] = [
        (
            "sess_01.jsonl",
            "Explain how PanyaForgeQuantumAnchor structures leakage-free session splits for fine-tuning.",
            "PanyaForgeQuantumAnchor hashes each session identifier deterministically so all turns from one conversation remain in the same train, validation, or test split.",
            true,
        ),
        (
            "sess_02.jsonl",
            "อธิบายข้อดีของการปรับแต่งโมเดลภาษาไทยด้วย QLoRA บนการ์ดจอ NVIDIA RTX 4090",
            "การฝึกด้วย QLoRA บีบอัดน้ำหนักโมเดลฐานเป็น 4-bit ทำให้ใช้หน่วยความจำ VRAM ลดลงอย่างมากและสามารถฝึกโมเดลขนาด 7B ถึง 14B บนการ์ดจอ RTX 4090 ได้อย่างมีประสิทธิภาพ",
            false,
        ),
        (
            "sess_03.jsonl",
            "Compare DPO, ORPO, and SimPO alignment objectives for instruction-tuned chat models.",
            "DPO optimizes preference pairs against a frozen reference policy, ORPO fuses supervised fine-tuning with an odds-ratio penalty in one stage, and SimPO removes the reference model using length-normalized margins.",
            false,
        ),
        (
            "sess_04.jsonl",
            "How do you configure vLLM prefix caching and dynamic LoRA adapters for multi-tenant serving?",
            "Enable --enable-prefix-caching to reuse shared system-prompt KV blocks across requests and pass --enable-lora with --lora-modules to hot-load task adapters without restarting the server.",
            true,
        ),
        (
            "sess_05.jsonl",
            "Write a checklist for scrubbing secrets and personal data before exporting JSONL training datasets.",
            "Run automated regex redaction for API keys, JWTs, private keys, emails, and Thai national IDs, then verify zero residual matches across train, val, and test splits before uploading or training.",
            false,
        ),
        (
            "sess_06.jsonl",
            "สรุปวิธีเตรียมข้อมูล OCR เอกสารภาษาไทยและอังกฤษเพื่อเทรนโมเดล Vision-Language",
            "จัดทำไฟล์ manifest JSONL ที่ระบุพาธภาพและข้อความเฉลยที่ถูกต้อง แยกชุดข้อมูล test ออกต่างหากเพื่อป้องกันการรั่วไหล และตรวจสอบความถูกต้องของสระและวรรณยุกต์ภาษาไทยก่อนเริ่มเทรน",
            false,
        ),
        (
            "sess_07.jsonl",
            "Calculate 17 * 24 and explain how verifiable rewards work in GRPO reasoning training.",
            "17 multiplied by 24 equals 408. In GRPO with verifiable rewards, candidate completions are sampled in a group and scored programmatically against deterministic math or code verifiers.",
            false,
        ),
        (
            "sess_08.jsonl",
            "What are the main differences between MLX-LM on Apple Silicon and llama.cpp GGUF serving?",
            "MLX-LM runs natively on Apple Silicon unified memory with 4-bit safetensors and direct LoRA support, while llama.cpp runs portable GGUF quantizations across CUDA, Metal, ROCm, Vulkan, and CPUs.",
            false,
        ),
    ];

    for (filename, prompt, answer, with_tool_call) in sessions {
        write_claude_session(&claude_proj.join(filename), &[(prompt, answer)], with_tool_call);
    }

    // Seed OCR dataset (train + test)
    let ocr_dir = dir.path().join("ocr_dataset");
    fs::create_dir_all(ocr_dir.join("train")).expect("create ocr train dir");
    fs::create_dir_all(ocr_dir.join("test")).expect("create ocr test dir");
    fs::write(
        ocr_dir.join("train").join("receipt_01.png"),
        b"\x89PNG\r\n\x1a\nfake-png-train",
    )
    .expect("write ocr train image");
    fs::write(
        ocr_dir.join("test").join("invoice_02.png"),
        b"\x89PNG\r\n\x1a\nfake-png-test",
    )
    .expect("write ocr test image");
    fs::write(
        ocr_dir.join("train").join("manifest.jsonl"),
        format!(
            "{}\n",
            json!({
                "image": "receipt_01.png",
                "text": "ใบเสร็จรับเงิน บริษัท ปัญญาฟอร์จ จำกัด ยอดรวม 1,250 บาท"
            })
        ),
    )
    .expect("write ocr train manifest");
    fs::write(
        ocr_dir.join("test").join("manifest.jsonl"),
        format!(
            "{}\n",
            json!({
                "image": "invoice_02.png",
                "text": "Invoice #PF-2026-001 Total: 99.00 USD"
            })
        ),
    )
    .expect("write ocr test manifest");

    // Seed ASR dataset (sidecar .txt in train + JSONL manifest in test)
    let asr_dir = dir.path().join("asr_dataset");
    fs::create_dir_all(asr_dir.join("train")).expect("create asr train dir");
    fs::create_dir_all(asr_dir.join("test")).expect("create asr test dir");
    fs::write(asr_dir.join("train").join("clip_01.wav"), b"RIFFfakewavtrain")
        .expect("write asr train wav");
    fs::write(
        asr_dir.join("train").join("clip_01.txt"),
        "สวัสดีครับ ยินดีต้อนรับสู่โรงงานปัญญา ปัญญาฟอร์จ",
    )
    .expect("write asr train sidecar txt");
    fs::write(asr_dir.join("test").join("clip_02.wav"), b"RIFFfakewavtest")
        .expect("write asr test wav");
    fs::write(
        asr_dir.join("test").join("manifest.jsonl"),
        format!(
            "{}\n",
            json!({
                "audio": "clip_02.wav",
                "text": "Evaluation holdout audio transcript for speech recognition.",
                "duration_sec": 3.5,
                "lang": "en"
            })
        ),
    )
    .expect("write asr test manifest");

    // 1. collect
    let fake_home_str = fake_home.to_string_lossy().into_owned();
    let collect_out = run_ok(&store, &["collect", "--home", &fake_home_str]);
    let collect_stdout = stdout_str(&collect_out);
    assert!(collect_stdout.contains("TOTAL"), "collect missing TOTAL row");
    assert!(
        collect_stdout.contains("Profile:"),
        "collect missing Profile summary"
    );

    // 2. ocr
    let ocr_dir_str = ocr_dir.to_string_lossy().into_owned();
    let ocr_out = run_ok(&store, &["ocr", &ocr_dir_str]);
    let ocr_stdout = stdout_str(&ocr_out);
    assert!(
        ocr_stdout.contains("Indexed 2 OCR pairs"),
        "unexpected ocr output: {ocr_stdout}"
    );

    // 3. asr
    let asr_dir_str = asr_dir.to_string_lossy().into_owned();
    let asr_out = run_ok(&store, &["asr", &asr_dir_str]);
    let asr_stdout = stdout_str(&asr_out);
    assert!(
        asr_stdout.contains("Indexed 2 ASR pairs"),
        "unexpected asr output: {asr_stdout}"
    );

    // 4. preprocess --json
    let pre_out = run_ok(&store, &["preprocess", "--json"]);
    let pre_json: Value =
        serde_json::from_str(&stdout_str(&pre_out)).expect("preprocess --json valid JSON");
    assert!(
        pre_json["input_records"].as_u64().unwrap_or(0) >= 8,
        "expected >= 8 input records, got: {pre_json}"
    );
    assert!(
        pre_json["output_records"].as_u64().unwrap_or(0) >= 6,
        "expected >= 6 output records after preprocess, got: {pre_json}"
    );
    assert!(
        pre_json["split_counts"]["train"].as_u64().unwrap_or(0) > 0,
        "expected non-zero train split count, got: {pre_json}"
    );

    // 5. export --paradigm all --json (must return all 15 paradigms!)
    let exp_out = run_ok(&store, &["export", "--paradigm", "all", "--json"]);
    let exp_results: Vec<Value> =
        serde_json::from_str(&stdout_str(&exp_out)).expect("export --paradigm all valid JSON");
    assert_eq!(
        exp_results.len(),
        15,
        "export --paradigm all must produce 15 paradigm results"
    );

    let mut exported_paradigms = HashSet::new();
    for res in &exp_results {
        let paradigm = res["paradigm"]
            .as_str()
            .expect("export result paradigm string");
        exported_paradigms.insert(paradigm.to_string());
        let train_path = res["train_path"]
            .as_str()
            .expect("export result train_path");
        let config_path = res["config_path"]
            .as_str()
            .expect("export result config_path");
        let script_path = res["script_path"]
            .as_str()
            .expect("export result script_path");
        assert!(
            Path::new(train_path).is_file(),
            "missing exported train file for {paradigm}: {train_path}"
        );
        assert!(
            Path::new(config_path).is_file(),
            "missing exported config file for {paradigm}: {config_path}"
        );
        assert!(
            Path::new(script_path).is_file(),
            "missing exported script file for {paradigm}: {script_path}"
        );
    }
    assert_eq!(exported_paradigms.len(), 15);
    assert!(exported_paradigms.contains("sft_chatml"));
    assert!(exported_paradigms.contains("vision_ocr"));
    assert!(exported_paradigms.contains("speech_asr"));

    // 6. postprocess --paradigm sft_chatml --json
    let post_out = run_ok(
        &store,
        &["postprocess", "--paradigm", "sft_chatml", "--json"],
    );
    let post_json: Value =
        serde_json::from_str(&stdout_str(&post_out)).expect("postprocess --json valid JSON");
    assert_eq!(post_json["format_checked"], "sft_chatml");
    assert!(
        post_json["input_rows"].as_u64().unwrap_or(0) > 0,
        "postprocess expected > 0 input rows: {post_json}"
    );
    assert!(
        post_json["valid_rows"].as_u64().unwrap_or(0) > 0,
        "postprocess expected > 0 valid rows: {post_json}"
    );
    let post_path = post_json["output_path"]
        .as_str()
        .expect("postprocess output_path");
    assert!(
        Path::new(post_path).is_file(),
        "postprocess output file missing: {post_path}"
    );

    // 7. eval on temp JSON sample file
    let eval_samples_path = dir.path().join("eval_samples.json");
    let samples = json!([
        {
            "prompt": "Return JSON with status ok",
            "reference": "{\"status\":\"ok\"}",
            "base_output": "status is ok",
            "tuned_output": "{\"status\":\"ok\"}"
        },
        {
            "prompt": "สรุปคำว่า QLoRA สั้นๆ",
            "reference": "QLoRA คือการเทรนอะแดปเตอร์บนโมเดล 4-bit เพื่อประหยัด VRAM",
            "base_output": "ไม่แน่ใจ",
            "tuned_output": "QLoRA คือการเทรนอะแดปเตอร์บนโมเดล 4-bit เพื่อประหยัด VRAM"
        }
    ]);
    fs::write(
        &eval_samples_path,
        serde_json::to_string_pretty(&samples).expect("serialize eval samples"),
    )
    .expect("write eval samples json");
    let eval_path_str = eval_samples_path.to_string_lossy().into_owned();
    let eval_out = run_ok(&store, &["eval", &eval_path_str, "--json"]);
    let eval_json: Value =
        serde_json::from_str(&stdout_str(&eval_out)).expect("eval --json valid JSON");
    assert_eq!(eval_json["total"], 2);
    assert!(
        eval_json["exact_match_tuned"].as_f64().unwrap_or(0.0)
            > eval_json["exact_match_base"].as_f64().unwrap_or(1.0),
        "expected tuned exact_match to exceed base: {eval_json}"
    );
    assert!(
        eval_json["f1_tuned"].as_f64().unwrap_or(0.0)
            > eval_json["f1_base"].as_f64().unwrap_or(1.0),
        "expected tuned f1 to exceed base: {eval_json}"
    );
    assert!(
        store.join("evals").join("latest_eval.json").is_file(),
        "expected latest_eval.json to be persisted in isolated store"
    );

    // 8. model-card
    let card_path = dir.path().join("README_MODEL_CARD.md");
    let card_path_str = card_path.to_string_lossy().into_owned();
    run_ok(
        &store,
        &[
            "model-card",
            "--name",
            "panyaforge/e2e-bilingual-7b",
            "--base",
            "Qwen/Qwen2.5-7B-Instruct",
            "--paradigm",
            "sft_chatml",
            "--method",
            "qlora",
            "--out",
            &card_path_str,
        ],
    );
    let card_content = fs::read_to_string(&card_path).expect("read generated model card");
    assert!(
        card_content.starts_with("---\n"),
        "model card must start with YAML frontmatter"
    );
    assert!(card_content.contains("panyaforge/e2e-bilingual-7b"));
    assert!(card_content.contains("Qwen/Qwen2.5-7B-Instruct"));
    assert!(card_content.contains("sft_chatml"));
    assert!(card_content.contains("qlora"));

    // 9. search
    let search_out = run_ok(&store, &["search", "PanyaForgeQuantumAnchor"]);
    let search_stdout = stdout_str(&search_out);
    assert!(
        search_stdout.contains("PanyaForgeQuantumAnchor"),
        "expected search to find seeded phrase, got: {search_stdout}"
    );

    // 10. show --no-open
    let show_out = run_ok(&store, &["show", "--no-open"]);
    let show_stdout = stdout_str(&show_out);
    assert!(
        show_stdout.contains("index.html"),
        "expected show --no-open to print index.html path, got: {show_stdout}"
    );
    assert!(
        store.join("index.html").is_file(),
        "expected static dashboard index.html to exist in isolated store"
    );
}

#[test]
fn test_cli_deploy_all_nine_engines_and_list_engines() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    let expected_engines = [
        "vllm",
        "sglang",
        "tensorrt_llm",
        "mlx",
        "llama_cpp",
        "ollama",
        "exllama_v2",
        "onnx_genai",
        "openvino",
    ];

    let list_out = run_ok(&store, &["deploy", "--list-engines", "--json"]);
    let engines: Vec<Value> =
        serde_json::from_str(&stdout_str(&list_out)).expect("deploy --list-engines valid JSON");
    assert_eq!(engines.len(), 9, "expected exactly 9 serving engines");

    let listed_ids: HashSet<&str> = engines
        .iter()
        .filter_map(|e| e["id"].as_str())
        .collect();
    for engine in expected_engines {
        assert!(
            listed_ids.contains(engine),
            "missing engine '{engine}' in deploy --list-engines output"
        );
    }

    for engine in expected_engines {
        let plan_out = run_ok(
            &store,
            &[
                "deploy",
                "--engine",
                engine,
                "--model",
                "Qwen/Qwen2.5-7B-Instruct",
                "--no-save",
                "--json",
            ],
        );
        let plan: Value = serde_json::from_str(&stdout_str(&plan_out))
            .unwrap_or_else(|e| panic!("deploy --engine {engine} --json invalid JSON: {e}"));
        assert_eq!(
            plan["engine"].as_str(),
            Some(engine),
            "deploy plan engine mismatch for {engine}"
        );
        assert!(
            plan["title"].as_str().is_some_and(|s| !s.is_empty()),
            "deploy plan title empty for {engine}"
        );
        assert!(
            plan["serve_command"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "deploy plan serve_command empty for {engine}"
        );
        assert!(
            plan["openai_endpoint"]
                .as_str()
                .is_some_and(|s| s.starts_with("http://")),
            "deploy plan openai_endpoint invalid for {engine}: {}",
            plan["openai_endpoint"]
        );
        assert!(
            plan["estimated_vram_gb"].as_f64().unwrap_or(0.0) > 0.0,
            "deploy plan estimated_vram_gb must be > 0 for {engine}"
        );
        assert!(
            plan["saved_dir"].is_null(),
            "deploy --no-save must not save files for {engine}"
        );
    }
}

#[test]
fn test_cli_hf_catalog_local_and_delete_guard() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    // Seed a tiny dummy model in isolated store so `hf local --json` detects it cleanly
    let dummy_model_dir = store.join("models").join("e2e-dummy-gguf");
    fs::create_dir_all(&dummy_model_dir).expect("create dummy local model dir");
    fs::write(dummy_model_dir.join("model.gguf"), b"GGUF_DUMMY_BYTES")
        .expect("write dummy gguf file");

    let cat_out = run_ok(&store, &["hf", "catalog", "--json"]);
    let catalog: Vec<Value> =
        serde_json::from_str(&stdout_str(&cat_out)).expect("hf catalog --json valid JSON");
    assert!(
        catalog.len() >= 15,
        "expected >= 15 curated HF models, got {}",
        catalog.len()
    );
    for model in &catalog {
        assert!(
            model["id"].as_str().is_some_and(|s| !s.is_empty()),
            "curated model missing id: {model}"
        );
        assert!(
            model["engines"]
                .as_array()
                .is_some_and(|arr| !arr.is_empty()),
            "curated model missing engines: {model}"
        );
    }

    let local_out = run_ok(&store, &["hf", "local", "--json"]);
    let local_models: Vec<Value> =
        serde_json::from_str(&stdout_str(&local_out)).expect("hf local --json valid JSON");
    assert!(
        local_models.iter().any(|m| {
            m["name"] == "e2e-dummy-gguf" && m["source"] == "panyaforge" && m["format"] == "GGUF"
        }),
        "expected hf local --json to include seeded dummy model, got: {local_models:?}"
    );

    // Delete guard: `hf delete nonexistent` WITHOUT `--yes` must fail cleanly
    let del_out = panyaforge_cmd(&store)
        .args(["hf", "delete", "nonexistent"])
        .output()
        .expect("execute hf delete without --yes");
    assert!(
        !del_out.status.success(),
        "hf delete without --yes must exit non-zero"
    );
    let del_err = stderr_str(&del_out);
    assert!(
        del_err.contains("--yes"),
        "expected --yes confirmation hint in stderr, got: {del_err}"
    );
    assert!(
        dummy_model_dir.is_dir(),
        "unrelated local model directory must remain intact"
    );
}

#[test]
fn test_cli_mcp_stdio_roundtrip() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    let mut child = panyaforge_cmd(&store)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn panyaforge mcp");

    let fake_secret = "sk-proj-abcdefghijklmnopqrstuvwxyz123456";
    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-06-18" }
        }),
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_hf_catalog",
                "arguments": {}
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "factory_log",
                "arguments": {
                    "source": "grok",
                    "prompt": "Document McpStdioRoundtripMarker for JSON-RPC verification.",
                    "response": format!("Logged via MCP stdio with secret {fake_secret} that must be redacted."),
                    "model": "grok-3"
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "factory_search",
                "arguments": {
                    "query": "McpStdioRoundtripMarker",
                    "limit": 10
                }
            }
        }),
    ];

    {
        let mut stdin = child.stdin.take().expect("take mcp child stdin");
        for req in &requests {
            writeln!(stdin, "{req}").expect("write json-rpc line to mcp stdin");
        }
        stdin.flush().expect("flush mcp stdin");
    }

    let output = child
        .wait_with_output()
        .expect("wait for panyaforge mcp exit");
    assert!(
        output.status.success(),
        "panyaforge mcp failed (status={:?})\nstderr:\n{}",
        output.status,
        stderr_str(&output)
    );

    let responses: Vec<Value> = stdout_str(&output)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("invalid JSON-RPC line {l:?}: {e}")))
        .collect();
    assert_eq!(
        responses.len(),
        5,
        "expected 5 JSON-RPC replies (notification must be silent), got: {responses:?}"
    );

    // id 1: initialize
    assert_eq!(responses[0]["jsonrpc"], "2.0");
    assert_eq!(responses[0]["id"], 1);
    assert_eq!(responses[0]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(responses[0]["result"]["serverInfo"]["name"], "panyaforge");

    // id 2: tools/list
    assert_eq!(responses[1]["id"], 2);
    let tools = responses[1]["result"]["tools"]
        .as_array()
        .expect("tools/list result.tools array");
    let tool_names: HashSet<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    for expected in [
        "panyaforge_hf_catalog",
        "factory_log",
        "factory_search",
        "panyaforge_log",
        "panyaforge_search",
        "panyaforge_deploy_plan",
    ] {
        assert!(
            tool_names.contains(expected),
            "tools/list missing expected tool '{expected}'"
        );
    }

    // id 3: panyaforge_hf_catalog
    assert_eq!(responses[2]["id"], 3);
    let cat_text = responses[2]["result"]["content"][0]["text"]
        .as_str()
        .expect("panyaforge_hf_catalog text payload");
    let cat_payload: Value =
        serde_json::from_str(cat_text).expect("panyaforge_hf_catalog JSON payload");
    assert!(
        cat_payload["total"].as_u64().unwrap_or(0) >= 15,
        "expected >= 15 catalog models via MCP, got: {cat_payload}"
    );
    assert!(
        cat_payload["models"]
            .as_array()
            .is_some_and(|arr| arr.len() >= 15),
        "expected models array >= 15 via MCP"
    );

    // id 4: factory_log
    assert_eq!(responses[3]["id"], 4);
    let log_text = responses[3]["result"]["content"][0]["text"]
        .as_str()
        .expect("factory_log text payload");
    assert!(
        log_text.contains("logged 2 messages"),
        "unexpected factory_log response: {log_text}"
    );
    assert!(
        log_text.contains("index.html"),
        "expected dashboard path in factory_log response: {log_text}"
    );

    // Verify secret redaction persisted on disk in isolated store
    let grok_dir = store.join("sessions").join("grok");
    let mcp_log_file = fs::read_dir(&grok_dir)
        .expect("read grok sessions dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("mcp-") && n.ends_with(".jsonl"))
        })
        .expect("expected mcp-*.jsonl log file under isolated store");
    let logged_raw = fs::read_to_string(&mcp_log_file).expect("read mcp log file");
    assert!(
        !logged_raw.contains(fake_secret),
        "secret must be redacted in MCP log file"
    );
    assert!(
        logged_raw.contains("[REDACTED]"),
        "expected [REDACTED] placeholder in MCP log file"
    );

    // id 5: factory_search
    assert_eq!(responses[4]["id"], 5);
    let search_text = responses[4]["result"]["content"][0]["text"]
        .as_str()
        .expect("factory_search text payload");
    assert!(
        search_text.contains("McpStdioRoundtripMarker"),
        "expected factory_search to find logged prompt, got: {search_text}"
    );
    assert!(
        !search_text.contains("no matches"),
        "factory_search unexpectedly reported no matches: {search_text}"
    );
}

#[test]
fn e2e_cli_second_brain_rag_graph_and_bridge_workflow() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let notes_dir = dir.path().join("notes");
    fs::create_dir_all(&notes_dir).expect("create temp notes dir");

    fs::write(
        notes_dir.join("architecture.md"),
        "# PanyaForge Architecture\n\n\
         PanyaForge uses Rust with Tokio and Axum to combine a local Second Brain, Hybrid RAG, \
         and Knowledge Graph / GraphRAG engine.\n\n\
         ## Hybrid Retrieval\n\n\
         Hybrid RAG fuses BM25F lexical scoring with local hash vector embeddings and RRF reranking \
         in `src/rag/retriever.rs` so queries match both Thai and English engineering notes.\n\n\
         ## GraphRAG & Serving\n\n\
         GraphRAG extracts entities such as PanyaForge, QLoRA, vLLM, and Qwen2.5-7B-Instruct, \
         links them with typed edges, and packs cited context for Claude Code, Cursor, and Codex via MCP.\n",
    )
    .expect("write architecture note");

    fs::write(
        notes_dir.join("finetune_bridge.md"),
        "# Second Brain to Fine-Tuning Bridge\n\n\
         PanyaForge bridges Second Brain notes and memories into RAG SFT, Graph SFT, embedding triplets, \
         RAG DPO, Memory SFT, and MCP tool-calling datasets.\n\n\
         ## Evaluation\n\n\
         Engineers benchmark BM25, Vector, Hybrid, GraphLocal, GraphGlobal, and GraphHybrid retrieval \
         modes on Apple Silicon and NVIDIA RTX workstations before exporting training suites.\n",
    )
    .expect("write finetune bridge note");

    // 1. brain remember
    let remember_out = run_ok(
        &store,
        &[
            "brain",
            "remember",
            "PanyaForge uses Hybrid RAG and GraphRAG",
            "--title",
            "Arch",
            "--namespace",
            "dev",
            "--tags",
            "rag,graph",
            "--pin",
            "--json",
        ],
    );
    let remember_json: Value = serde_json::from_str(&stdout_str(&remember_out))
        .expect("brain remember --json must be valid JSON");
    assert!(
        remember_json["id"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "brain remember --json missing non-empty id: {remember_json}"
    );
    assert_eq!(remember_json["title"], "Arch");
    assert_eq!(remember_json["namespace"], "dev");
    assert_eq!(remember_json["pinned"], true);
    assert!(
        remember_json["content"]
            .as_str()
            .is_some_and(|s| s.contains("Hybrid RAG") && s.contains("GraphRAG")),
        "brain remember --json content mismatch: {remember_json}"
    );
    let remember_tags = remember_json["tags"]
        .as_array()
        .expect("brain remember --json missing tags array");
    assert!(
        !remember_tags.is_empty(),
        "brain remember --json tags array must not be empty: {remember_json}"
    );
    assert!(
        remember_tags
            .iter()
            .any(|t| t.as_str().is_some_and(|s| s.contains("rag")))
            && remember_tags
                .iter()
                .any(|t| t.as_str().is_some_and(|s| s.contains("graph"))),
        "brain remember --json tags missing rag/graph: {remember_json}"
    );

    // 2. brain tags
    let tags_out = run_ok(&store, &["brain", "tags", "--json"]);
    let tags_json: Value = serde_json::from_str(&stdout_str(&tags_out))
        .expect("brain tags --json must be valid JSON");
    assert!(
        tags_json["count"].as_u64().unwrap_or(0) >= 1,
        "brain tags --json expected count >= 1: {tags_json}"
    );
    let tags_rows = tags_json["tags"]
        .as_array()
        .expect("brain tags --json missing tags array");
    assert!(
        !tags_rows.is_empty(),
        "brain tags --json tags array must not be empty: {tags_json}"
    );
    assert!(
        tags_rows
            .iter()
            .any(|row| row["tag"].as_str().is_some_and(|s| s.contains("rag"))
                && row["count"].as_u64().unwrap_or(0) >= 1),
        "brain tags --json missing rag tag row: {tags_json}"
    );
    assert!(
        tags_rows
            .iter()
            .any(|row| row["tag"].as_str().is_some_and(|s| s.contains("graph"))
                && row["count"].as_u64().unwrap_or(0) >= 1),
        "brain tags --json missing graph tag row: {tags_json}"
    );

    // 3. brain sync
    let notes_dir_str = notes_dir.to_string_lossy().into_owned();
    let sync_out = run_ok(
        &store,
        &[
            "brain",
            "sync",
            "--path",
            &notes_dir_str,
            "--namespace",
            "dev",
            "--json",
        ],
    );
    let sync_json: Value = serde_json::from_str(&stdout_str(&sync_out))
        .expect("brain sync --json must be valid JSON");
    assert!(
        sync_json["ingest"]["documents_total"].as_u64().unwrap_or(0) >= 3,
        "brain sync --json expected >= 3 total documents: {sync_json}"
    );
    assert!(
        sync_json["ingest"]["files_ingested"].as_u64().unwrap_or(0) >= 2,
        "brain sync --json expected >= 2 ingested files: {sync_json}"
    );
    assert!(
        sync_json["ingest"]["memories_ingested"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "brain sync --json expected >= 1 ingested memory: {sync_json}"
    );
    assert!(
        sync_json["rag"]["chunks_indexed"].as_u64().unwrap_or(0) >= 3,
        "brain sync --json expected >= 3 indexed RAG chunks: {sync_json}"
    );
    assert!(
        sync_json["graph"]["entities_count"].as_u64().unwrap_or(0) > 0,
        "brain sync --json expected > 0 graph entities: {sync_json}"
    );
    assert!(
        sync_json["overview"]["memories_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "brain sync --json overview missing memories_count: {sync_json}"
    );
    assert!(
        sync_json["overview"]["pinned_memories"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "brain sync --json overview missing pinned_memories: {sync_json}"
    );

    // 4. rag query
    let rag_query_out = run_ok(
        &store,
        &["rag", "query", "Hybrid RAG", "--mode", "hybrid", "--json"],
    );
    let rag_query_json: Value = serde_json::from_str(&stdout_str(&rag_query_out))
        .expect("rag query --json must be valid JSON");
    assert_eq!(rag_query_json["query"], "Hybrid RAG");
    assert_eq!(rag_query_json["mode"], "hybrid");
    let rag_hits = rag_query_json["hits"]
        .as_array()
        .expect("rag query --json missing hits array");
    assert!(
        !rag_hits.is_empty(),
        "rag query --json expected at least one hit: {rag_query_json}"
    );
    assert!(
        rag_query_json["packed_context"]["chunks_included"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "rag query --json expected non-empty packed_context: {rag_query_json}"
    );
    assert!(
        rag_query_json["packed_context"]["text"]
            .as_str()
            .is_some_and(|s| s.contains("Hybrid RAG")),
        "rag query --json packed_context.text missing query term: {rag_query_json}"
    );

    // 5. rag health
    let rag_health_out = run_ok(&store, &["rag", "health", "--json"]);
    let rag_health_json: Value = serde_json::from_str(&stdout_str(&rag_health_out))
        .expect("rag health --json must be valid JSON");
    assert_eq!(rag_health_json["bm25"]["present"], true);
    assert!(
        rag_health_json["bm25"]["doc_count"].as_u64().unwrap_or(0) >= 3,
        "rag health --json expected bm25.doc_count >= 3: {rag_health_json}"
    );
    assert!(
        rag_health_json["bm25"]["vocab_size"].as_u64().unwrap_or(0) > 0,
        "rag health --json expected bm25.vocab_size > 0: {rag_health_json}"
    );
    assert!(
        rag_health_json["bm25"]["top_terms"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "rag health --json expected non-empty bm25.top_terms: {rag_health_json}"
    );
    assert_eq!(rag_health_json["vector"]["present"], true);
    assert!(
        rag_health_json["vector"]["count"].as_u64().unwrap_or(0) >= 3,
        "rag health --json expected vector.count >= 3: {rag_health_json}"
    );
    assert!(
        rag_health_json["vector"]["dim"].as_u64().unwrap_or(0) > 0,
        "rag health --json expected vector.dim > 0: {rag_health_json}"
    );
    assert!(
        rag_health_json["stats"].is_object(),
        "rag health --json missing stats object: {rag_health_json}"
    );

    // 6. graph query
    let graph_query_out = run_ok(
        &store,
        &[
            "graph",
            "query",
            "PanyaForge",
            "--mode",
            "hybrid",
            "--json",
        ],
    );
    let graph_query_json: Value = serde_json::from_str(&stdout_str(&graph_query_out))
        .expect("graph query --json must be valid JSON");
    assert_eq!(graph_query_json["query"], "PanyaForge");
    assert_eq!(graph_query_json["mode"], "hybrid");
    assert!(
        graph_query_json["matched_entities"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "graph query --json expected matched_entities: {graph_query_json}"
    );
    assert!(
        graph_query_json["supporting_chunks"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "graph query --json expected supporting_chunks: {graph_query_json}"
    );
    assert!(
        graph_query_json["synthesis_en"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()),
        "graph query --json expected non-empty synthesis_en: {graph_query_json}"
    );

    // 7. graph health
    let graph_health_out = run_ok(&store, &["graph", "health", "--json"]);
    let graph_health_json: Value = serde_json::from_str(&stdout_str(&graph_health_out))
        .expect("graph health --json must be valid JSON");
    assert!(
        graph_health_json["entities_count"].as_u64().unwrap_or(0) > 0,
        "graph health --json expected entities_count > 0: {graph_health_json}"
    );
    assert!(
        graph_health_json["edges_count"].as_u64().unwrap_or(0) > 0,
        "graph health --json expected edges_count > 0: {graph_health_json}"
    );
    assert!(
        graph_health_json["connected_components"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "graph health --json expected connected_components >= 1: {graph_health_json}"
    );
    assert!(
        graph_health_json["entity_type_breakdown"]
            .as_object()
            .is_some_and(|map| !map.is_empty()),
        "graph health --json expected non-empty entity_type_breakdown: {graph_health_json}"
    );
    assert!(
        graph_health_json["top_bridges_and_hubs"].is_array(),
        "graph health --json missing top_bridges_and_hubs array: {graph_health_json}"
    );

    // 8. bridge suite
    let suite_out = run_ok(&store, &["bridge", "suite", "--json"]);
    let suite_json: Value = serde_json::from_str(&stdout_str(&suite_out))
        .expect("bridge suite --json must be valid JSON");
    let formats_exported = suite_json["formats_exported"].as_u64().unwrap_or(0);
    assert!(
        formats_exported >= 1,
        "bridge suite --json expected formats_exported >= 1: {suite_json}"
    );
    let suite_results = suite_json["results"]
        .as_array()
        .expect("bridge suite --json missing results array");
    assert_eq!(
        u64::try_from(suite_results.len()).expect("results len fits u64"),
        formats_exported,
        "bridge suite --json results.len() must equal formats_exported"
    );
    assert!(
        suite_json["total_train_examples"].as_u64().unwrap_or(0)
            + suite_json["total_val_examples"].as_u64().unwrap_or(0)
            > 0,
        "bridge suite --json expected exported examples > 0: {suite_json}"
    );
    let manifest_path = suite_json["manifest_path"]
        .as_str()
        .expect("bridge suite --json missing manifest_path");
    assert!(
        Path::new(manifest_path).is_file(),
        "bridge suite manifest file missing on disk: {manifest_path}"
    );
    for track in suite_results {
        let train_path = track["train_path"]
            .as_str()
            .expect("bridge suite track missing train_path");
        let val_path = track["val_path"]
            .as_str()
            .expect("bridge suite track missing val_path");
        assert!(
            Path::new(train_path).is_file(),
            "bridge suite train_path missing on disk: {train_path}"
        );
        assert!(
            Path::new(val_path).is_file(),
            "bridge suite val_path missing on disk: {val_path}"
        );
        assert!(
            track["train_examples"].as_u64().unwrap_or(0)
                + track["val_examples"].as_u64().unwrap_or(0)
                > 0,
            "bridge suite track has zero examples: {track}"
        );
    }

    // 9. bridge compare-modes
    let compare_out = run_ok(&store, &["bridge", "compare-modes", "--json"]);
    let compare_json: Value = serde_json::from_str(&stdout_str(&compare_out))
        .expect("bridge compare-modes --json must be valid JSON");
    assert!(
        compare_json["top_k"].as_u64().unwrap_or(0) >= 1,
        "bridge compare-modes --json expected top_k >= 1: {compare_json}"
    );
    assert!(
        compare_json["total_cases"].as_u64().unwrap_or(0) >= 1,
        "bridge compare-modes --json expected total_cases >= 1: {compare_json}"
    );
    let best_mode = compare_json["best_mode"]
        .as_str()
        .expect("bridge compare-modes --json missing best_mode string");
    assert!(!best_mode.is_empty(), "best_mode must not be empty");

    let modes = compare_json["modes"]
        .as_array()
        .expect("bridge compare-modes --json missing modes array");
    assert_eq!(
        modes.len(),
        6,
        "bridge compare-modes --json expected all 6 retrieval modes: {compare_json}"
    );
    assert_eq!(
        modes[0]["mode"].as_str(),
        Some(best_mode),
        "best_mode must match top-ranked mode entry"
    );

    let mode_names: HashSet<&str> = modes.iter().filter_map(|m| m["mode"].as_str()).collect();
    for expected_mode in [
        "bm25",
        "vector",
        "hybrid",
        "graph_local",
        "graph_global",
        "graph_hybrid",
    ] {
        assert!(
            mode_names.contains(expected_mode),
            "bridge compare-modes --json missing mode '{expected_mode}': {compare_json}"
        );
    }
    for row in modes {
        let score = row["composite_score"]
            .as_f64()
            .expect("mode entry missing composite_score f64");
        assert!(
            score.is_finite() && (0.0..=1.0).contains(&score),
            "mode composite_score out of [0.0, 1.0]: {row}"
        );
    }
}

#[test]
fn e2e_cli_mcp_config_and_doctor_second_brain_diagnostics() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    // 1. mcp-config --json (must list all 12 supported AI clients)
    let mcp_cfg_out = run_ok(&store, &["mcp-config", "--json"]);
    let mcp_configs: Vec<Value> = serde_json::from_str(&stdout_str(&mcp_cfg_out))
        .expect("mcp-config --json must be a valid JSON array");
    assert_eq!(
        mcp_configs.len(),
        12,
        "mcp-config --json must return all 12 AI clients"
    );

    let client_ids: HashSet<&str> = mcp_configs
        .iter()
        .filter_map(|c| c["client_id"].as_str())
        .collect();
    let expected_clients = [
        "claude_desktop",
        "claude_code",
        "codex",
        "cursor",
        "windsurf",
        "antigravity",
        "cline",
        "roo_code",
        "zed",
        "vscode_copilot",
        "gemini_cli",
        "opencode",
    ];
    for client_id in expected_clients {
        assert!(
            client_ids.contains(client_id),
            "mcp-config --json missing expected AI client '{client_id}'"
        );
    }
    for cfg in &mcp_configs {
        assert!(
            cfg["name"].as_str().is_some_and(|s| !s.is_empty()),
            "mcp-config client missing name: {cfg}"
        );
        assert!(
            cfg["transport"].as_str().is_some_and(|s| !s.is_empty()),
            "mcp-config client missing transport: {cfg}"
        );
        assert!(
            cfg["config_path_hint"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "mcp-config client missing config_path_hint: {cfg}"
        );
        assert!(
            cfg["config_format"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "mcp-config client missing config_format: {cfg}"
        );
        assert!(
            cfg["snippet"].as_str().is_some_and(|s| !s.is_empty()),
            "mcp-config client missing snippet: {cfg}"
        );
    }

    // 2. doctor --json (must report second_brain diagnostics and mcp_capabilities.tools >= 36)
    let doctor_out = run_ok(&store, &["doctor", "--json"]);
    let doctor_json: Value =
        serde_json::from_str(&stdout_str(&doctor_out)).expect("doctor --json must be valid JSON");

    let second_brain = doctor_json["second_brain"]
        .as_object()
        .expect("doctor --json missing 'second_brain' object");
    for field in [
        "memories_count",
        "pinned_memories",
        "documents_count",
        "chunks_count",
        "rag_indexed_chunks",
        "rag_vocab_size",
        "rag_embedding_dim",
        "graph_entities",
        "graph_edges",
        "graph_communities",
    ] {
        assert!(
            second_brain.get(field).and_then(Value::as_u64).is_some(),
            "doctor --json second_brain missing numeric field '{field}': {doctor_json}"
        );
    }
    assert!(
        second_brain.get("namespaces").is_some_and(Value::is_array),
        "doctor --json second_brain missing 'namespaces' array: {doctor_json}"
    );
    assert!(
        second_brain
            .get("connected_sources")
            .is_some_and(Value::is_array),
        "doctor --json second_brain missing 'connected_sources' array: {doctor_json}"
    );

    let mcp_caps = doctor_json["mcp_capabilities"]
        .as_object()
        .expect("doctor --json missing 'mcp_capabilities' object");
    let tools_count = mcp_caps
        .get("tools")
        .and_then(Value::as_u64)
        .expect("doctor --json mcp_capabilities.tools missing");
    assert!(
        tools_count >= 36,
        "doctor --json expected mcp_capabilities.tools >= 36, got {tools_count}"
    );
    assert!(
        mcp_caps
            .get("resources")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            >= 1,
        "doctor --json expected mcp_capabilities.resources >= 1: {doctor_json}"
    );
    assert!(
        mcp_caps
            .get("prompts")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            >= 1,
        "doctor --json expected mcp_capabilities.prompts >= 1: {doctor_json}"
    );
    assert_eq!(
        mcp_caps.get("http_endpoint").and_then(Value::as_str),
        Some("/mcp"),
        "doctor --json expected mcp_capabilities.http_endpoint == '/mcp'"
    );
}
