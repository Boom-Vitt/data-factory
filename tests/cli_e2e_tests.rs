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

    let fake_secret = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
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

    // 2. doctor --json (must report second_brain diagnostics and mcp_capabilities: tools >= 60, resources >= 27, prompts >= 19)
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
        tools_count >= 60,
        "doctor --json expected mcp_capabilities.tools >= 60, got {tools_count}"
    );
    let resources_count = mcp_caps
        .get("resources")
        .and_then(Value::as_u64)
        .expect("doctor --json mcp_capabilities.resources missing");
    assert!(
        resources_count >= 27,
        "doctor --json expected mcp_capabilities.resources >= 27, got {resources_count}: {doctor_json}"
    );
    let prompts_count = mcp_caps
        .get("prompts")
        .and_then(Value::as_u64)
        .expect("doctor --json mcp_capabilities.prompts missing");
    assert!(
        prompts_count >= 19,
        "doctor --json expected mcp_capabilities.prompts >= 19, got {prompts_count}: {doctor_json}"
    );
    assert_eq!(
        mcp_caps.get("http_endpoint").and_then(Value::as_str),
        Some("/mcp"),
        "doctor --json expected mcp_capabilities.http_endpoint == '/mcp'"
    );
}

fn extract_excluded_paths(val: &Value) -> Vec<String> {
    let slice = val
        .as_array()
        .or_else(|| val.get("folders").and_then(Value::as_array))
        .or_else(|| val.get("excluded").and_then(Value::as_array))
        .or_else(|| val.get("excluded_folders").and_then(Value::as_array))
        .or_else(|| val.get("entries").and_then(Value::as_array));
    let Some(items) = slice else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            item.as_str()
                .or_else(|| item.get("path").and_then(Value::as_str))
                .map(ToString::to_string)
        })
        .collect()
}

fn extract_token_records(val: &Value) -> &[Value] {
    val.as_array()
        .or_else(|| val.get("tokens").and_then(Value::as_array))
        .or_else(|| val.get("records").and_then(Value::as_array))
        .map(Vec::as_slice)
        .expect("brain token --action list --json must return a token array")
}

fn run_token_target_action(store: &Path, action: &str, token_id: &str, label: &str) -> Output {
    let by_id = panyaforge_cmd(store)
        .args(["brain", "token", "--action", action, "--id", token_id, "--json"])
        .output()
        .unwrap_or_else(|e| panic!("failed to execute brain token --action {action}: {e}"));
    if by_id.status.success() {
        return by_id;
    }

    let by_label = panyaforge_cmd(store)
        .args(["brain", "token", "--action", action, "--label", label, "--json"])
        .output()
        .unwrap_or_else(|e| panic!("failed to execute brain token --action {action}: {e}"));
    assert!(
        by_label.status.success(),
        "brain token --action {action} failed with both --id and --label\n--id stderr:\n{}\n--label stdout:\n{}\n--label stderr:\n{}",
        stderr_str(&by_id),
        stdout_str(&by_label),
        stderr_str(&by_label)
    );
    by_label
}

#[test]
fn e2e_cli_round3_start_learn_review_exclude_tokens_and_corpus() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let alpha_dir = dir.path().join("alpha");
    let secret_dir = dir.path().join("private_secrets");
    fs::create_dir_all(&alpha_dir).expect("create temp alpha dir");
    fs::create_dir_all(&secret_dir).expect("create temp secret dir");

    // Seed a collected session containing a user correction so `brain learn` has a real candidate.
    let session_dir = store.join("sessions").join("claude");
    fs::create_dir_all(&session_dir).expect("create temp sessions dir");
    let alpha_cwd = alpha_dir.to_string_lossy().into_owned();
    let session_jsonl = format!(
        "{}\n{}\n",
        json!({
            "source": "claude",
            "session": "round3-session",
            "role": "assistant",
            "text": "I skipped running clippy before committing.",
            "ts": "2026-12-20T10:00:00Z",
            "cwd": alpha_cwd,
        }),
        json!({
            "source": "claude",
            "session": "round3-session",
            "role": "user",
            "text": "No, always run cargo clippy with -D warnings before merging.",
            "ts": "2026-12-20T10:01:00Z",
            "cwd": alpha_cwd,
        })
    );
    fs::write(session_dir.join("round3-session.jsonl"), session_jsonl)
        .expect("write seeded correction session");

    // 1. brain remember (pinned decision rule so `brain start` surfaces it)
    let remember_out = run_ok(
        &store,
        &[
            "brain",
            "remember",
            "Always verify verbatim quotes against source files before citing.",
            "--title",
            "Verify Quotes Rule",
            "--kind",
            "decision",
            "--namespace",
            "alpha",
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
    assert_eq!(remember_json["title"], "Verify Quotes Rule");
    assert_eq!(remember_json["namespace"], "alpha");
    assert_eq!(remember_json["pinned"], true);

    // 2. brain start --json
    let start_out = run_ok(&store, &["brain", "start", "--json"]);
    let start_json: Value = serde_json::from_str(&stdout_str(&start_out))
        .expect("brain start --json must be valid JSON");
    assert!(
        start_json["scope"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "brain start --json missing non-empty scope: {start_json}"
    );
    let standing_rules = start_json["standing_rules"]
        .as_array()
        .expect("brain start --json missing standing_rules array");
    assert!(
        standing_rules
            .iter()
            .any(|rule| rule["title"].as_str() == Some("Verify Quotes Rule")),
        "brain start --json standing_rules missing pinned decision memory: {start_json}"
    );
    assert_eq!(
        start_json["pending_drafts_count"].as_u64(),
        Some(0),
        "brain start --json expected 0 pending drafts before learn --commit: {start_json}"
    );
    assert!(
        start_json["instructions"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "brain start --json missing instructions: {start_json}"
    );
    assert!(
        start_json["rendered_markdown"]
            .as_str()
            .is_some_and(|s| s.contains("Verify Quotes Rule")),
        "brain start --json rendered_markdown missing standing rule: {start_json}"
    );

    // 3a. brain learn --json (dry-run: detects candidate without persisting drafts)
    let learn_dry_out = run_ok(&store, &["brain", "learn", "--json"]);
    let learn_dry_json: Value = serde_json::from_str(&stdout_str(&learn_dry_out))
        .expect("brain learn --json must be valid JSON");
    let learn_dry_report = learn_dry_json.get("report").unwrap_or(&learn_dry_json);
    assert!(
        learn_dry_report["total_candidates"]
            .as_u64()
            .is_some_and(|n| n >= 1),
        "brain learn --json expected total_candidates >= 1: {learn_dry_json}"
    );
    assert_eq!(
        learn_dry_report["new_drafts_created"].as_u64(),
        Some(0),
        "brain learn --json dry-run must not create drafts: {learn_dry_json}"
    );
    assert_eq!(
        learn_dry_report["pending_drafts_total"].as_u64(),
        Some(0),
        "brain learn --json dry-run expected 0 pending drafts: {learn_dry_json}"
    );

    // 3b. brain learn --commit --json (persists pending draft)
    let learn_commit_out = run_ok(&store, &["brain", "learn", "--commit", "--json"]);
    let learn_commit_json: Value = serde_json::from_str(&stdout_str(&learn_commit_out))
        .expect("brain learn --commit --json must be valid JSON");
    let learn_commit_report = learn_commit_json
        .get("report")
        .unwrap_or(&learn_commit_json);
    assert!(
        learn_commit_report["total_candidates"]
            .as_u64()
            .is_some_and(|n| n >= 1),
        "brain learn --commit --json expected total_candidates >= 1: {learn_commit_json}"
    );
    assert!(
        learn_commit_report["new_drafts_created"]
            .as_u64()
            .is_some_and(|n| n >= 1),
        "brain learn --commit --json expected new_drafts_created >= 1: {learn_commit_json}"
    );
    assert!(
        learn_commit_report["pending_drafts_total"]
            .as_u64()
            .is_some_and(|n| n >= 1),
        "brain learn --commit --json expected pending_drafts_total >= 1: {learn_commit_json}"
    );

    // 4. brain review --action list --json
    let review_out = run_ok(&store, &["brain", "review", "--action", "list", "--json"]);
    let review_json: Value = serde_json::from_str(&stdout_str(&review_out))
        .expect("brain review --action list --json must be valid JSON");
    let review_drafts = review_json
        .as_array()
        .or_else(|| review_json.get("drafts").and_then(Value::as_array))
        .or_else(|| review_json.get("pending").and_then(Value::as_array))
        .expect("brain review --action list --json must return drafts array");
    assert!(
        !review_drafts.is_empty(),
        "brain review --action list --json expected pending draft after learn --commit: {review_json}"
    );
    assert!(
        review_drafts[0]["id"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "brain review --action list --json draft missing id: {review_json}"
    );
    assert!(
        review_drafts[0]["quote"]
            .as_str()
            .is_some_and(|q| q.contains("clippy")),
        "brain review --action list --json draft quote mismatch: {review_json}"
    );

    // 5. brain verify-quote --audit-all --json
    let verify_out = run_ok(&store, &["brain", "verify-quote", "--audit-all", "--json"]);
    let verify_json: Value = serde_json::from_str(&stdout_str(&verify_out))
        .expect("brain verify-quote --audit-all --json must be valid JSON");
    let audit = verify_json
        .get("audit")
        .or_else(|| verify_json.get("summary"))
        .unwrap_or(&verify_json);
    let total_checked = audit["total_checked"]
        .as_u64()
        .expect("verify-quote --audit-all --json missing total_checked");
    let verified_exact = audit["verified_exact"]
        .as_u64()
        .expect("verify-quote --audit-all --json missing verified_exact");
    let verified_normalized = audit["verified_normalized"]
        .as_u64()
        .expect("verify-quote --audit-all --json missing verified_normalized");
    let drifted_or_missing = audit["drifted_or_missing"]
        .as_u64()
        .expect("verify-quote --audit-all --json missing drifted_or_missing");
    let audit_results = audit["results"]
        .as_array()
        .expect("verify-quote --audit-all --json missing results array");
    assert_eq!(
        verified_exact + verified_normalized + drifted_or_missing,
        total_checked,
        "verify-quote --audit-all --json bucket totals must equal total_checked: {verify_json}"
    );
    assert_eq!(
        u64::try_from(audit_results.len()).expect("results len fits u64"),
        total_checked,
        "verify-quote --audit-all --json results length must match total_checked: {verify_json}"
    );

    // 6. brain exclude <folder> --json + brain exclude --json + brain exclude <folder> --remove --json
    let secret_dir_str = secret_dir.to_string_lossy().into_owned();
    let exclude_add_out = run_ok(&store, &["brain", "exclude", &secret_dir_str, "--json"]);
    let exclude_add_json: Value = serde_json::from_str(&stdout_str(&exclude_add_out))
        .expect("brain exclude <folder> --json must be valid JSON");
    assert!(
        exclude_add_json.is_object() || exclude_add_json.is_array(),
        "brain exclude <folder> --json must be JSON object or array: {exclude_add_json}"
    );

    let exclude_list_out = run_ok(&store, &["brain", "exclude", "--json"]);
    let exclude_list_json: Value = serde_json::from_str(&stdout_str(&exclude_list_out))
        .expect("brain exclude --json must be valid JSON");
    let excluded_after_add = extract_excluded_paths(&exclude_list_json);
    assert!(
        excluded_after_add
            .iter()
            .any(|p| p.ends_with("private_secrets")),
        "brain exclude --json missing added private_secrets folder: {exclude_list_json}"
    );

    let exclude_rm_out = run_ok(
        &store,
        &["brain", "exclude", &secret_dir_str, "--remove", "--json"],
    );
    let exclude_rm_json: Value = serde_json::from_str(&stdout_str(&exclude_rm_out))
        .expect("brain exclude <folder> --remove --json must be valid JSON");
    if let Some(removed) = exclude_rm_json.get("removed").and_then(Value::as_bool) {
        assert!(
            removed,
            "brain exclude <folder> --remove --json expected removed=true: {exclude_rm_json}"
        );
    }

    let exclude_after_rm_out = run_ok(&store, &["brain", "exclude", "--json"]);
    let exclude_after_rm_json: Value = serde_json::from_str(&stdout_str(&exclude_after_rm_out))
        .expect("brain exclude --json after remove must be valid JSON");
    let excluded_after_rm = extract_excluded_paths(&exclude_after_rm_json);
    assert!(
        !excluded_after_rm
            .iter()
            .any(|p| p.ends_with("private_secrets")),
        "brain exclude --json still contains removed private_secrets folder: {exclude_after_rm_json}"
    );

    // 7. brain token --action create/list/rotate/revoke --json
    let tok_create_out = run_ok(
        &store,
        &[
            "brain",
            "token",
            "--action",
            "create",
            "--label",
            "bot",
            "--scope",
            "alpha",
            "--json",
        ],
    );
    let tok_create_json: Value = serde_json::from_str(&stdout_str(&tok_create_out))
        .expect("brain token --action create --json must be valid JSON");
    let created_rec = tok_create_json.get("record").unwrap_or(&tok_create_json);
    let token_id = created_rec["id"]
        .as_str()
        .expect("brain token create --json missing record id");
    assert!(!token_id.is_empty(), "created token id must not be empty");
    assert_eq!(created_rec["label"].as_str(), Some("bot"));
    assert!(
        created_rec["scopes"]
            .as_array()
            .is_some_and(|scopes| scopes.iter().any(|s| s.as_str() == Some("alpha"))),
        "brain token create --json missing scope 'alpha': {tok_create_json}"
    );
    let created_secret = tok_create_json
        .get("plaintext_token")
        .or_else(|| tok_create_json.get("token"))
        .and_then(Value::as_str)
        .expect("brain token create --json missing plaintext_token");
    assert!(
        created_secret.starts_with("pf_tok_"),
        "brain token create --json expected pf_tok_ prefix: {tok_create_json}"
    );

    let tok_list_out = run_ok(&store, &["brain", "token", "--action", "list", "--json"]);
    let tok_list_json: Value = serde_json::from_str(&stdout_str(&tok_list_out))
        .expect("brain token --action list --json must be valid JSON");
    let tok_records = extract_token_records(&tok_list_json);
    assert!(
        tok_records.iter().any(|rec| {
            rec["id"].as_str() == Some(token_id)
                && rec["label"].as_str() == Some("bot")
                && rec["revoked"].as_bool() == Some(false)
        }),
        "brain token --action list --json missing active token '{token_id}': {tok_list_json}"
    );

    let tok_rotate_out = run_token_target_action(&store, "rotate", token_id, "bot");
    let tok_rotate_json: Value = serde_json::from_str(&stdout_str(&tok_rotate_out))
        .expect("brain token --action rotate --json must be valid JSON");
    let rotated_rec = tok_rotate_json.get("record").unwrap_or(&tok_rotate_json);
    let rotated_id = rotated_rec["id"]
        .as_str()
        .expect("brain token rotate --json missing rotated record id");
    let rotated_secret = tok_rotate_json
        .get("plaintext_token")
        .or_else(|| tok_rotate_json.get("token"))
        .and_then(Value::as_str)
        .expect("brain token rotate --json missing rotated plaintext_token");
    assert_ne!(
        rotated_id, token_id,
        "rotated token id must differ from original token id: {tok_rotate_json}"
    );
    assert_ne!(
        rotated_secret, created_secret,
        "rotated plaintext_token must differ from original secret"
    );
    assert!(
        rotated_secret.starts_with("pf_tok_"),
        "rotated plaintext_token expected pf_tok_ prefix"
    );
    assert_eq!(rotated_rec["label"].as_str(), Some("bot"));

    let tok_revoke_out = run_token_target_action(&store, "revoke", rotated_id, "bot");
    let tok_revoke_json: Value = serde_json::from_str(&stdout_str(&tok_revoke_out))
        .expect("brain token --action revoke --json must be valid JSON");
    if let Some(revoked) = tok_revoke_json.get("revoked").and_then(Value::as_bool) {
        assert!(
            revoked,
            "brain token --action revoke --json expected revoked=true: {tok_revoke_json}"
        );
    }

    let tok_list_after_out = run_ok(&store, &["brain", "token", "--action", "list", "--json"]);
    let tok_list_after_json: Value = serde_json::from_str(&stdout_str(&tok_list_after_out))
        .expect("brain token --action list --json after revoke must be valid JSON");
    let tok_records_after = extract_token_records(&tok_list_after_json);
    assert!(
        tok_records_after.iter().any(|rec| {
            rec["id"].as_str() == Some(rotated_id)
                && rec["revoked"].as_bool() == Some(true)
        }),
        "brain token --action list --json expected rotated token '{rotated_id}' revoked=true: {tok_list_after_json}"
    );
    assert!(
        tok_records_after
            .iter()
            .filter(|rec| rec["label"].as_str() == Some("bot"))
            .all(|rec| rec["revoked"].as_bool() == Some(true)),
        "brain token --action list --json still has an active 'bot' token after revoke: {tok_list_after_json}"
    );

    // 8. corpus license-check --dataset foo --license MIT --json + corpus overview --json
    let license_out = run_ok(
        &store,
        &[
            "corpus",
            "license-check",
            "--dataset",
            "foo",
            "--license",
            "MIT",
            "--json",
        ],
    );
    let license_json: Value = serde_json::from_str(&stdout_str(&license_out))
        .expect("corpus license-check --json must be valid JSON");
    let decision = license_json.get("decision").unwrap_or(&license_json);
    assert_eq!(decision["dataset_name"].as_str(), Some("foo"));
    assert_eq!(decision["tier"].as_str(), Some("free_commercial"));
    assert_eq!(decision["allowed_for_training"].as_bool(), Some(true));
    assert_eq!(decision["allowed_for_rag"].as_bool(), Some(true));
    assert_eq!(decision["distillation_taint_risk"].as_bool(), Some(false));
    assert!(
        decision["reason_en"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "corpus license-check --json missing reason_en: {license_json}"
    );
    assert!(
        decision["reason_th"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "corpus license-check --json missing reason_th: {license_json}"
    );

    let overview_out = run_ok(&store, &["corpus", "overview", "--json"]);
    let overview_json: Value = serde_json::from_str(&stdout_str(&overview_out))
        .expect("corpus overview --json must be valid JSON");
    assert!(
        overview_json["available"].is_boolean(),
        "corpus overview --json missing boolean 'available': {overview_json}"
    );
    assert!(
        overview_json["repo_dir"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "corpus overview --json missing non-empty 'repo_dir': {overview_json}"
    );
    assert!(
        overview_json["catalog_dir"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "corpus overview --json missing non-empty 'catalog_dir': {overview_json}"
    );
    assert!(
        overview_json["tools"].is_object(),
        "corpus overview --json missing 'tools' object: {overview_json}"
    );
    assert!(
        overview_json["catalog"].is_object() && overview_json["catalog"]["available"].is_boolean(),
        "corpus overview --json missing 'catalog.available' boolean: {overview_json}"
    );
}

#[test]
fn e2e_cli_phase25_watch_incremental_patch_and_blackboard() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let vault_dir = dir.path().join("vault");
    fs::create_dir_all(&vault_dir).expect("create temp vault dir");

    fs::write(
        vault_dir.join("db_pooling.md"),
        "# DB Pooling\n\nUse max_connections=16 for production Postgres pools.\n",
    )
    .expect("write temp vault markdown note");
    let vault_dir_str = vault_dir.to_string_lossy().into_owned();

    // 1. First incremental watch sync must ingest the new note (docs_updated >= 1).
    let watch_first_out = run_ok(
        &store,
        &[
            "brain",
            "watch",
            "--path",
            &vault_dir_str,
            "--namespace",
            "proj",
            "--once",
            "--json",
        ],
    );
    let watch_first_json: Value = serde_json::from_str(&stdout_str(&watch_first_out))
        .expect("brain watch --once --json (first run) must be valid JSON");
    let watch_first_report = watch_first_json
        .get("report")
        .or_else(|| watch_first_json.get("sync_report"))
        .unwrap_or(&watch_first_json);
    let first_docs_updated = watch_first_report["docs_updated"]
        .as_u64()
        .expect("brain watch --once --json (first run) missing numeric docs_updated");
    assert!(
        first_docs_updated >= 1,
        "brain watch --once --json (first run) expected docs_updated >= 1, got {first_docs_updated}: {watch_first_json}"
    );

    // 2. Second watch sync with no changes must be a noop (docs_updated == 0).
    let watch_second_out = run_ok(
        &store,
        &[
            "brain",
            "watch",
            "--path",
            &vault_dir_str,
            "--namespace",
            "proj",
            "--once",
            "--json",
        ],
    );
    let watch_second_json: Value = serde_json::from_str(&stdout_str(&watch_second_out))
        .expect("brain watch --once --json (second run) must be valid JSON");
    let watch_second_report = watch_second_json
        .get("report")
        .or_else(|| watch_second_json.get("sync_report"))
        .unwrap_or(&watch_second_json);
    let second_docs_updated = watch_second_report["docs_updated"]
        .as_u64()
        .expect("brain watch --once --json (second run) missing numeric docs_updated");
    assert_eq!(
        second_docs_updated, 0,
        "brain watch --once --json (second run) expected docs_updated == 0: {watch_second_json}"
    );

    // 3. Blackboard workflow: post -> list -> resolve.
    let bb_post_out = run_ok(
        &store,
        &[
            "brain",
            "blackboard",
            "--action",
            "post",
            "--scope",
            "proj",
            "--agent",
            "codex",
            "--kind",
            "finding",
            "--title",
            "DB pooling",
            "--content",
            "Use max_connections=16",
            "--json",
        ],
    );
    let bb_post_json: Value = serde_json::from_str(&stdout_str(&bb_post_out))
        .expect("brain blackboard --action post --json must be valid JSON");
    let posted_entry = bb_post_json.get("entry").unwrap_or(&bb_post_json);
    let entry_id = posted_entry["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .expect("brain blackboard --action post --json missing non-empty entry id");
    assert_eq!(
        posted_entry["scope"].as_str(),
        Some("proj"),
        "brain blackboard post scope mismatch: {bb_post_json}"
    );
    assert_eq!(
        posted_entry["title"].as_str(),
        Some("DB pooling"),
        "brain blackboard post title mismatch: {bb_post_json}"
    );
    assert_eq!(
        posted_entry["content"].as_str(),
        Some("Use max_connections=16"),
        "brain blackboard post content mismatch: {bb_post_json}"
    );

    let bb_list_out = run_ok(
        &store,
        &[
            "brain",
            "blackboard",
            "--action",
            "list",
            "--scope",
            "proj",
            "--json",
        ],
    );
    let bb_list_json: Value = serde_json::from_str(&stdout_str(&bb_list_out))
        .expect("brain blackboard --action list --json must be valid JSON");
    let entries = bb_list_json
        .as_array()
        .or_else(|| bb_list_json.get("entries").and_then(Value::as_array))
        .or_else(|| bb_list_json.get("items").and_then(Value::as_array))
        .or_else(|| bb_list_json.get("blackboard").and_then(Value::as_array))
        .expect("brain blackboard --action list --json must return an entries array");
    assert!(
        entries.iter().any(|entry| {
            entry["id"].as_str() == Some(entry_id)
                && entry["title"].as_str() == Some("DB pooling")
                && entry["content"].as_str() == Some("Use max_connections=16")
        }),
        "brain blackboard --action list --json missing posted entry '{entry_id}': {bb_list_json}"
    );

    let bb_resolve_out = run_ok(
        &store,
        &[
            "brain",
            "blackboard",
            "--action",
            "resolve",
            "--id",
            entry_id,
            "--agent",
            "claude",
            "--json",
        ],
    );
    let bb_resolve_json: Value = serde_json::from_str(&stdout_str(&bb_resolve_out))
        .expect("brain blackboard --action resolve --json must be valid JSON");
    let resolved_entry = bb_resolve_json.get("entry").unwrap_or(&bb_resolve_json);
    if let Some(resolved_id) = resolved_entry.get("id").and_then(Value::as_str) {
        assert_eq!(
            resolved_id, entry_id,
            "brain blackboard --action resolve --json returned mismatched id: {bb_resolve_json}"
        );
    }
    let is_resolved = resolved_entry.get("resolved").and_then(Value::as_bool) == Some(true)
        || resolved_entry
            .get("resolved_at")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
        || resolved_entry.get("resolved_by").and_then(Value::as_str) == Some("claude")
        || resolved_entry
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("resolved"));
    assert!(
        is_resolved,
        "brain blackboard --action resolve --json did not mark entry resolved: {bb_resolve_json}"
    );
}

#[test]
fn e2e_cli_phase26_bitemporal_consolidate_and_skills() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    // 1. Seed 2 related bug_fix memories in namespace "ops".
    let mem1_out = run_ok(
        &store,
        &[
            "brain",
            "remember",
            "Fixed Postgres connection pool exhaustion during deploy by setting max_connections=16 and idle_timeout=30s.",
            "--title",
            "Fix Postgres Pool Exhaustion",
            "--kind",
            "bug_fix",
            "--namespace",
            "ops",
            "--json",
        ],
    );
    let mem1_json: Value = serde_json::from_str(&stdout_str(&mem1_out))
        .expect("brain remember #1 --json must be valid JSON");
    assert!(
        mem1_json["id"].as_str().is_some_and(|s| !s.is_empty()),
        "brain remember #1 --json missing non-empty id: {mem1_json}"
    );
    assert_eq!(mem1_json["kind"], "bug_fix");
    assert_eq!(mem1_json["namespace"], "ops");

    let mem2_out = run_ok(
        &store,
        &[
            "brain",
            "remember",
            "Fixed Postgres connection pool timeout on replica failover by enabling pool health checks and retry backoff.",
            "--title",
            "Fix Postgres Pool Failover Timeout",
            "--kind",
            "bug_fix",
            "--namespace",
            "ops",
            "--json",
        ],
    );
    let mem2_json: Value = serde_json::from_str(&stdout_str(&mem2_out))
        .expect("brain remember #2 --json must be valid JSON");
    assert!(
        mem2_json["id"].as_str().is_some_and(|s| !s.is_empty()),
        "brain remember #2 --json missing non-empty id: {mem2_json}"
    );
    assert_eq!(mem2_json["kind"], "bug_fix");
    assert_eq!(mem2_json["namespace"], "ops");

    // 2. brain consolidate --scope ops --json (defaults to dry_run == true)
    let consolidate_out = run_ok(&store, &["brain", "consolidate", "--scope", "ops", "--json"]);
    let consolidate_json: Value = serde_json::from_str(&stdout_str(&consolidate_out))
        .expect("brain consolidate --scope ops --json must be valid JSON");
    let consolidate_report = consolidate_json.get("report").unwrap_or(&consolidate_json);
    let dry_run = consolidate_json
        .get("dry_run")
        .or_else(|| consolidate_report.get("dry_run"))
        .and_then(Value::as_bool);
    assert_eq!(
        dry_run,
        Some(true),
        "brain consolidate --scope ops --json expected dry_run == true: {consolidate_json}"
    );
    let total_active_memories = consolidate_report
        .get("total_active_memories")
        .or_else(|| consolidate_json.get("total_active_memories"))
        .and_then(Value::as_u64)
        .expect("brain consolidate --scope ops --json missing numeric total_active_memories");
    assert!(
        total_active_memories >= 2,
        "brain consolidate --scope ops --json expected total_active_memories >= 2, got {total_active_memories}: {consolidate_json}"
    );

    // 3. brain skills --scope ops --json (must return a valid JSON list or payload)
    let skills_out = run_ok(&store, &["brain", "skills", "--scope", "ops", "--json"]);
    let skills_json: Value = serde_json::from_str(&stdout_str(&skills_out))
        .expect("brain skills --scope ops --json must be valid JSON");
    assert!(
        skills_json.is_array() || skills_json.is_object(),
        "brain skills --scope ops --json must return a JSON list or object payload: {skills_json}"
    );
    if let Some(skills_field) = skills_json.get("skills") {
        assert!(
            skills_field.is_array(),
            "brain skills --scope ops --json 'skills' field must be an array: {skills_json}"
        );
    }
    if let Some(skills_arr) = skills_json
        .as_array()
        .or_else(|| skills_json.get("skills").and_then(Value::as_array))
        .or_else(|| skills_json.get("items").and_then(Value::as_array))
    {
        for skill in skills_arr {
            assert!(
                skill.is_object(),
                "brain skills --scope ops --json entries must be JSON objects: {skills_json}"
            );
        }
    }

    // 4. graph contradictions --json (must expose total_facts and contradictions keys)
    let contradictions_out = run_ok(&store, &["graph", "contradictions", "--json"]);
    let contradictions_json: Value = serde_json::from_str(&stdout_str(&contradictions_out))
        .expect("graph contradictions --json must be valid JSON");
    let contradictions_report = contradictions_json
        .get("report")
        .unwrap_or(&contradictions_json);
    let total_facts = contradictions_report
        .get("total_facts")
        .or_else(|| contradictions_json.get("total_facts"))
        .and_then(Value::as_u64);
    assert!(
        total_facts.is_some(),
        "graph contradictions --json missing numeric 'total_facts': {contradictions_json}"
    );
    let contradictions_list = contradictions_report
        .get("contradictions")
        .or_else(|| contradictions_json.get("contradictions"))
        .and_then(Value::as_array);
    assert!(
        contradictions_list.is_some(),
        "graph contradictions --json missing 'contradictions' array: {contradictions_json}"
    );
}

#[test]
fn e2e_cli_phase27_agentic_rerank_and_raptor() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let notes_dir = dir.path().join("notes");
    fs::create_dir_all(&notes_dir).expect("create temp notes dir");

    // 1. Seed 2 markdown notes and ingest into the isolated Second Brain store.
    fs::write(
        notes_dir.join("architecture.md"),
        "# System Architecture Overview\n\n\
         The retrieval architecture combines BM25F lexical search, dense vector embeddings, \
         and RAPTOR hierarchical tree summarization for multi-granularity overview queries.\n\n\
         ## Retrieval Pipeline\n\n\
         Incoming architecture queries pass through hybrid candidate generation, multi-signal \
         reranking, and agentic multi-hop decomposition across indexed corpus chunks.\n",
    )
    .expect("write architecture.md");
    fs::write(
        notes_dir.join("performance.md"),
        "# Performance Benchmarks Overview\n\n\
         Local retrieval performance achieves sub-25ms p95 latency on BM25F and vector fusion \
         while maintaining deterministic throughput under concurrent query workloads.\n\n\
         ## Latency & Reranking Signals\n\n\
         Cross-signal reranking balances lexical overlap, semantic similarity, freshness, and \
         structural proximity to improve precision without exceeding memory budgets.\n",
    )
    .expect("write performance.md");

    let notes_dir_str = notes_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &notes_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "brain ingest --json expected >= 2 documents: {ingest_json}"
    );

    // 2. rag raptor --action build --json -> verify level1_count >= 1
    let raptor_build_out = run_ok(&store, &["rag", "raptor", "--action", "build", "--json"]);
    let raptor_build_json: Value = serde_json::from_str(&stdout_str(&raptor_build_out))
        .expect("rag raptor --action build --json must be valid JSON");
    let level1_count = raptor_build_json
        .get("level1_count")
        .or_else(|| {
            raptor_build_json
                .get("report")
                .and_then(|v| v.get("level1_count"))
        })
        .or_else(|| {
            raptor_build_json
                .get("tree")
                .and_then(|v| v.get("level1_count"))
        })
        .or_else(|| {
            raptor_build_json
                .get("stats")
                .and_then(|v| v.get("level1_count"))
        })
        .and_then(Value::as_u64);
    assert!(
        level1_count.is_some_and(|n| n >= 1),
        "rag raptor --action build --json expected level1_count >= 1: {raptor_build_json}"
    );

    // 3. rag raptor --action query --query "overview" --json -> verify hits array
    let raptor_query_out = run_ok(
        &store,
        &[
            "rag", "raptor", "--action", "query", "--query", "overview", "--json",
        ],
    );
    let raptor_query_json: Value = serde_json::from_str(&stdout_str(&raptor_query_out))
        .expect("rag raptor --action query --json must be valid JSON");
    let raptor_hits = raptor_query_json
        .get("hits")
        .or_else(|| raptor_query_json.get("result").and_then(|v| v.get("hits")))
        .and_then(Value::as_array);
    assert!(
        raptor_hits.is_some(),
        "rag raptor --action query --json missing 'hits' array: {raptor_query_json}"
    );
    if let Some(hits) = raptor_hits {
        for hit in hits {
            assert!(
                hit.is_object(),
                "rag raptor --action query --json 'hits' entries must be JSON objects: {raptor_query_json}"
            );
        }
    }

    // 4. rag rerank "architecture" --json -> verify hits & signals arrays
    let rerank_out = run_ok(&store, &["rag", "rerank", "architecture", "--json"]);
    let rerank_json: Value = serde_json::from_str(&stdout_str(&rerank_out))
        .expect("rag rerank --json must be valid JSON");
    let rerank_root = rerank_json.get("result").unwrap_or(&rerank_json);
    let rerank_hits = rerank_root
        .get("hits")
        .or_else(|| rerank_json.get("hits"))
        .and_then(Value::as_array);
    assert!(
        rerank_hits.is_some(),
        "rag rerank --json missing 'hits' array: {rerank_json}"
    );
    let has_top_level_signals = rerank_root
        .get("signals")
        .or_else(|| rerank_json.get("signals"))
        .is_some_and(Value::is_array);
    let has_per_hit_signals = rerank_hits.is_some_and(|hits| {
        !hits.is_empty()
            && hits
                .iter()
                .all(|hit| hit.get("signals").is_some_and(Value::is_array))
    });
    assert!(
        has_top_level_signals || has_per_hit_signals,
        "rag rerank --json missing 'signals' array: {rerank_json}"
    );

    // 5. rag agentic "compare architecture and performance" --json -> verify sub_queries & hops arrays
    let agentic_out = run_ok(
        &store,
        &[
            "rag",
            "agentic",
            "compare architecture and performance",
            "--json",
        ],
    );
    let agentic_json: Value = serde_json::from_str(&stdout_str(&agentic_out))
        .expect("rag agentic --json must be valid JSON");
    let agentic_root = agentic_json
        .get("result")
        .or_else(|| agentic_json.get("report"))
        .unwrap_or(&agentic_json);
    let sub_queries = agentic_root
        .get("sub_queries")
        .or_else(|| agentic_json.get("sub_queries"))
        .or_else(|| {
            agentic_root
                .get("plan")
                .and_then(|v| v.get("sub_queries"))
        })
        .and_then(Value::as_array);
    assert!(
        sub_queries.is_some(),
        "rag agentic --json missing 'sub_queries' array: {agentic_json}"
    );
    let hops = agentic_root
        .get("hops")
        .or_else(|| agentic_json.get("hops"))
        .or_else(|| agentic_root.get("trace").and_then(|v| v.get("hops")))
        .and_then(Value::as_array);
    assert!(
        hops.is_some(),
        "rag agentic --json missing 'hops' array: {agentic_json}"
    );
}

#[test]
fn e2e_cli_phase28_code_impact_why_and_decisions() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let repo_dir = dir.path().join("sample_repo");
    let src_dir = repo_dir.join("src");
    let tests_dir = repo_dir.join("tests");
    fs::create_dir_all(&src_dir).expect("create temp src dir");
    fs::create_dir_all(&tests_dir).expect("create temp tests dir");

    // 1. Seed a small temp Rust project (src/auth.rs, src/api.rs, tests/auth_test.rs).
    fs::write(
        src_dir.join("auth.rs"),
        r#"pub struct AuthToken {
    pub value: String,
}

impl AuthToken {
    pub fn new(value: &str) -> Self {
        Self {
            value: value.to_string(),
        }
    }
}

pub fn verify_token(token: &AuthToken) -> bool {
    !token.value.is_empty() && token.value.starts_with("tok_")
}
"#,
    )
    .expect("write src/auth.rs");

    fs::write(
        src_dir.join("api.rs"),
        "use crate::auth;
use crate::auth::verify_token;

pub fn handle_login(user: &str, raw_token: &str) -> bool {
    let token = auth::AuthToken::new(raw_token);
    !user.is_empty() && verify_token(&token)
}
",
    )
    .expect("write src/api.rs");

    fs::write(
        tests_dir.join("auth_test.rs"),
        r#"use crate::api::handle_login;
use crate::auth;
use crate::auth::verify_token;

#[test]
fn test_verify_token_and_login() {
    let token = auth::AuthToken::new("tok_valid");
    assert!(verify_token(&token));
    assert!(handle_login("alice", "tok_valid"));
}
"#,
    )
    .expect("write tests/auth_test.rs");

    // 2. Build the code-impact index and verify files_indexed >= 3.
    let repo_dir_str = repo_dir.to_string_lossy().into_owned();
    let build_out = run_ok(
        &store,
        &[
            "graph",
            "code-impact",
            "--action",
            "build",
            "--repo-dir",
            &repo_dir_str,
            "--json",
        ],
    );
    let build_json: Value = serde_json::from_str(&stdout_str(&build_out))
        .expect("graph code-impact --action build --json must be valid JSON");
    let files_indexed = build_json
        .get("files_indexed")
        .or_else(|| {
            build_json
                .get("report")
                .and_then(|v| v.get("files_indexed"))
        })
        .or_else(|| {
            build_json
                .get("index")
                .and_then(|v| v.get("files_indexed"))
        })
        .or_else(|| {
            build_json
                .get("stats")
                .and_then(|v| v.get("files_indexed"))
        })
        .and_then(|v| v.as_u64().or_else(|| v.as_array().map(|a| a.len() as u64)));
    assert!(
        files_indexed.is_some_and(|n| n >= 3),
        "graph code-impact --action build --json expected files_indexed >= 3: {build_json}"
    );

    // 3. Query blast-radius for auth.rs and verify direct_callers & impacted_tests are non-empty.
    let blast_out = run_ok(
        &store,
        &[
            "graph",
            "code-impact",
            "--action",
            "blast-radius",
            "--target",
            "auth.rs",
            "--json",
        ],
    );
    let blast_json: Value = serde_json::from_str(&stdout_str(&blast_out))
        .expect("graph code-impact --action blast-radius --json must be valid JSON");
    let blast_root = blast_json
        .get("report")
        .or_else(|| blast_json.get("result"))
        .or_else(|| blast_json.get("blast_radius"))
        .unwrap_or(&blast_json);
    let direct_callers = blast_root
        .get("direct_callers")
        .or_else(|| blast_json.get("direct_callers"))
        .and_then(Value::as_array)
        .expect("graph code-impact --action blast-radius --json missing 'direct_callers' array");
    let impacted_tests = blast_root
        .get("impacted_tests")
        .or_else(|| blast_json.get("impacted_tests"))
        .and_then(Value::as_array)
        .expect("graph code-impact --action blast-radius --json missing 'impacted_tests' array");
    assert!(
        !direct_callers.is_empty(),
        "graph code-impact --action blast-radius --json expected non-empty direct_callers: {blast_json}"
    );
    assert!(
        !impacted_tests.is_empty(),
        "graph code-impact --action blast-radius --json expected non-empty impacted_tests: {blast_json}"
    );

    // 4. Seed a decision memory with explicit rationale ("because...") and rejected alternative ("instead of...").
    let remember_out = run_ok(
        &store,
        &[
            "brain",
            "remember",
            "We chose PostgreSQL for session storage instead of Redis because it guarantees ACID durability and simplifies transactional rollbacks.",
            "--title",
            "Choose PostgreSQL over Redis for Sessions",
            "--kind",
            "decision",
            "--namespace",
            "arch",
            "--tags",
            "postgresql,sessions,architecture",
            "--json",
        ],
    );
    let remember_json: Value = serde_json::from_str(&stdout_str(&remember_out))
        .expect("brain remember decision --json must be valid JSON");
    assert!(
        remember_json["id"].as_str().is_some_and(|s| !s.is_empty()),
        "brain remember decision --json missing non-empty id: {remember_json}"
    );
    assert_eq!(remember_json["kind"], "decision");

    // 5. Run graph decisions --json and verify the seeded decision is present.
    let decisions_out = run_ok(&store, &["graph", "decisions", "--json"]);
    let decisions_json: Value = serde_json::from_str(&stdout_str(&decisions_out))
        .expect("graph decisions --json must be valid JSON");
    let decisions_root = decisions_json
        .get("report")
        .or_else(|| decisions_json.get("result"))
        .unwrap_or(&decisions_json);
    let decisions_arr = decisions_root
        .as_array()
        .or_else(|| decisions_root.get("decisions").and_then(Value::as_array))
        .or_else(|| decisions_root.get("records").and_then(Value::as_array))
        .or_else(|| decisions_root.get("items").and_then(Value::as_array))
        .expect("graph decisions --json must return a decisions array");
    assert!(
        !decisions_arr.is_empty(),
        "graph decisions --json expected at least one decision: {decisions_json}"
    );
    assert!(
        decisions_arr.iter().all(Value::is_object),
        "graph decisions --json entries must be JSON objects: {decisions_json}"
    );
    let decisions_text = decisions_json.to_string().to_lowercase();
    assert!(
        decisions_text.contains("postgresql"),
        "graph decisions --json expected seeded PostgreSQL decision: {decisions_json}"
    );
    assert!(
        decisions_text.contains("acid") || decisions_text.contains("because"),
        "graph decisions --json expected rationale in payload: {decisions_json}"
    );
    assert!(
        decisions_text.contains("redis") || decisions_text.contains("instead of"),
        "graph decisions --json expected rejected alternative in payload: {decisions_json}"
    );

    // 6. Run graph why "PostgreSQL" --json and verify grounded rationale & rejected alternative.
    let why_out = run_ok(&store, &["graph", "why", "PostgreSQL", "--json"]);
    let why_json: Value = serde_json::from_str(&stdout_str(&why_out))
        .expect("graph why --json must be valid JSON");
    assert!(
        why_json.is_object(),
        "graph why --json must return a JSON object: {why_json}"
    );
    let why_text = why_json.to_string().to_lowercase();
    assert!(
        why_text.contains("postgresql"),
        "graph why --json expected topic 'PostgreSQL' in payload: {why_json}"
    );
    assert!(
        why_text.contains("acid") || why_text.contains("because"),
        "graph why --json expected rationale in payload: {why_json}"
    );
    assert!(
        why_text.contains("redis") || why_text.contains("instead of"),
        "graph why --json expected rejected alternative in payload: {why_json}"
    );
}

#[test]
fn e2e_cli_phase29_bridge_feedback_and_flywheel() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let notes_dir = dir.path().join("notes");
    fs::create_dir_all(&notes_dir).expect("create temp notes dir");

    // 1. Seed sample docs and ingest into an isolated tempdir() store.
    fs::write(
        notes_dir.join("deployment.md"),
        "# Production Deployment Runbook\n\n\
         Blue-green deployments cut over production traffic only after the canary health probe \
         passes three consecutive checks on port 8443 with TLS 1.3 enabled.\n\n\
         ## Rollback Policy\n\n\
         Automatic rollback triggers whenever p99 latency exceeds 250ms or HTTP 5xx error rate \
         crosses 1 percent over a two-minute sliding window.\n",
    )
    .expect("write deployment.md");
    fs::write(
        notes_dir.join("security.md"),
        "# Service Authentication & Key Rotation\n\n\
         Service-to-service API tokens are minted with Ed25519 signing keys and rotated every \
         24 hours through the internal vault daemon.\n\n\
         ## Audit Trail\n\n\
         Every key rotation writes an immutable signed audit record with the key fingerprint, \
         issuer identity, and UTC expiration timestamp.\n",
    )
    .expect("write security.md");

    let notes_dir_str = notes_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &[
            "brain",
            "ingest",
            "--path",
            &notes_dir_str,
            "--namespace",
            "work",
            "--json",
        ],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "brain ingest --json expected >= 2 documents: {ingest_json}"
    );

    // 2. Log a retrieval feedback user_correction event in namespace "work".
    let query = "What triggers automatic rollback in production deployment?";
    let expected_answer =
        "Automatic rollback triggers when p99 latency exceeds 250ms or HTTP 5xx rate crosses 1 percent.";
    let bad_answer = "Rollback only happens manually after operator approval.";
    let log_out = run_ok(
        &store,
        &[
            "bridge",
            "feedback",
            "--action",
            "log",
            "--query",
            query,
            "--kind",
            "user_correction",
            "--expected-answer",
            expected_answer,
            "--bad-answer",
            bad_answer,
            "--namespace",
            "work",
            "--json",
        ],
    );
    let log_json: Value = serde_json::from_str(&stdout_str(&log_out))
        .expect("bridge feedback --action log --json must be valid JSON");
    assert!(
        log_json.is_object(),
        "bridge feedback --action log --json must return a JSON object: {log_json}"
    );

    // 3. List feedback events in namespace "work" and assert the logged event appears.
    let list_out = run_ok(
        &store,
        &[
            "bridge",
            "feedback",
            "--action",
            "list",
            "--namespace",
            "work",
            "--json",
        ],
    );
    let list_json: Value = serde_json::from_str(&stdout_str(&list_out))
        .expect("bridge feedback --action list --json must be valid JSON");
    let events_arr = list_json
        .as_array()
        .or_else(|| list_json.get("events").and_then(Value::as_array))
        .or_else(|| list_json.get("feedback").and_then(Value::as_array))
        .or_else(|| list_json.get("items").and_then(Value::as_array))
        .or_else(|| list_json.get("entries").and_then(Value::as_array))
        .expect("bridge feedback --action list --json must return an events array");
    assert!(
        !events_arr.is_empty(),
        "bridge feedback --action list --json expected at least one logged event: {list_json}"
    );
    assert!(
        events_arr.iter().any(|ev| {
            ev.get("query").and_then(Value::as_str) == Some(query)
                || ev.to_string().contains(query)
        }),
        "bridge feedback --action list --json expected logged query '{query}': {list_json}"
    );

    // 4. Mine hard negatives / DPO pairs from feedback and verify valid JSON.
    let mine_out = run_ok(&store, &["bridge", "flywheel", "--action", "mine", "--json"]);
    let mine_json: Value = serde_json::from_str(&stdout_str(&mine_out))
        .expect("bridge flywheel --action mine --json must be valid JSON");
    assert!(
        mine_json.is_object() || mine_json.is_array(),
        "bridge flywheel --action mine --json must return valid JSON value: {mine_json}"
    );

    // 5. Run a flywheel cycle and verify entry.cycle_id, baseline_eval, candidate_eval.
    let run_out = run_ok(&store, &["bridge", "flywheel", "--action", "run", "--json"]);
    let run_json: Value = serde_json::from_str(&stdout_str(&run_out))
        .expect("bridge flywheel --action run --json must be valid JSON");
    let run_root = run_json
        .get("report")
        .or_else(|| run_json.get("result"))
        .unwrap_or(&run_json);
    let cycle_id = run_root
        .get("entry")
        .and_then(|e| e.get("cycle_id"))
        .and_then(Value::as_str)
        .expect("bridge flywheel --action run --json missing 'entry.cycle_id' string");
    assert!(
        !cycle_id.is_empty(),
        "bridge flywheel --action run --json expected non-empty entry.cycle_id: {run_json}"
    );
    assert!(
        run_root.get("baseline_eval").is_some_and(Value::is_object),
        "bridge flywheel --action run --json missing 'baseline_eval' object: {run_json}"
    );
    assert!(
        run_root.get("candidate_eval").is_some_and(Value::is_object),
        "bridge flywheel --action run --json missing 'candidate_eval' object: {run_json}"
    );

    // 6. Inspect the flywheel ledger and assert >= 1 ledger entry.
    let ledger_out = run_ok(
        &store,
        &["bridge", "flywheel", "--action", "ledger", "--json"],
    );
    let ledger_json: Value = serde_json::from_str(&stdout_str(&ledger_out))
        .expect("bridge flywheel --action ledger --json must be valid JSON");
    let ledger_arr = ledger_json
        .as_array()
        .or_else(|| ledger_json.get("entries").and_then(Value::as_array))
        .or_else(|| ledger_json.get("ledger").and_then(Value::as_array))
        .or_else(|| ledger_json.get("items").and_then(Value::as_array))
        .expect("bridge flywheel --action ledger --json must return a ledger entries array");
    assert!(
        !ledger_arr.is_empty(),
        "bridge flywheel --action ledger --json expected >= 1 ledger entry: {ledger_json}"
    );
    assert!(
        ledger_arr
            .iter()
            .any(|entry| entry.get("cycle_id").and_then(Value::as_str) == Some(cycle_id)),
        "bridge flywheel --action ledger --json expected entry with cycle_id '{cycle_id}': {ledger_json}"
    );
}

#[test]
fn e2e_cli_phase30_bridge_benchmark() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    // 1. Run the 8-architecture Beyond-Paper benchmark on an isolated store.
    let run_out = run_ok(
        &store,
        &["bridge", "benchmark", "--action", "run", "--json"],
    );
    let run_json: Value = serde_json::from_str(&stdout_str(&run_out))
        .expect("bridge benchmark --action run --json must be valid JSON");
    let run_root = run_json.get("report").unwrap_or(&run_json);

    let benchmark_id = run_root
        .get("benchmark_id")
        .or_else(|| run_json.get("benchmark_id"))
        .and_then(Value::as_str)
        .expect("bridge benchmark --action run --json missing 'benchmark_id' string");
    assert!(
        !benchmark_id.is_empty(),
        "bridge benchmark --action run --json expected non-empty benchmark_id: {run_json}"
    );

    let architectures = run_root
        .get("architectures")
        .and_then(Value::as_array)
        .expect("bridge benchmark --action run --json missing 'architectures' array");
    assert_eq!(
        architectures.len(),
        8,
        "bridge benchmark --action run --json expected 8 architectures: {run_json}"
    );

    let total_cases = run_root
        .get("total_cases")
        .and_then(Value::as_u64)
        .expect("bridge benchmark --action run --json missing numeric 'total_cases'");
    assert_eq!(
        total_cases, 28,
        "bridge benchmark --action run --json expected total_cases == 28, got {total_cases}: {run_json}"
    );

    let winner = run_root
        .get("winner")
        .and_then(Value::as_str)
        .expect("bridge benchmark --action run --json missing 'winner' string");
    assert!(
        !winner.is_empty(),
        "bridge benchmark --action run --json expected non-empty 'winner': {run_json}"
    );

    // 2. Fetch the latest persisted benchmark report as JSON and confirm matching benchmark_id.
    let latest_out = run_ok(
        &store,
        &["bridge", "benchmark", "--action", "latest", "--json"],
    );
    let latest_json: Value = serde_json::from_str(&stdout_str(&latest_out))
        .expect("bridge benchmark --action latest --json must be valid JSON");
    assert_eq!(
        latest_json.get("has_report").and_then(Value::as_bool),
        Some(true),
        "bridge benchmark --action latest --json expected has_report == true: {latest_json}"
    );
    let latest_benchmark_id = latest_json
        .get("benchmark_id")
        .or_else(|| {
            latest_json
                .get("report")
                .and_then(|report| report.get("benchmark_id"))
        })
        .and_then(Value::as_str)
        .expect("bridge benchmark --action latest --json missing 'benchmark_id' string");
    assert_eq!(
        latest_benchmark_id, benchmark_id,
        "bridge benchmark --action latest --json expected matching benchmark_id: {latest_json}"
    );

    // 3. Render the latest benchmark report as Markdown and verify table rows and PanyaForge entry.
    let md_out = run_ok(
        &store,
        &["bridge", "benchmark", "--action", "latest", "--markdown"],
    );
    let md_text = stdout_str(&md_out);
    assert!(
        md_text.contains('|'),
        "bridge benchmark --action latest --markdown expected Markdown table rows with '|': {md_text}"
    );
    assert!(
        md_text.contains("panyaforge_full_stack") || md_text.contains("PanyaForge"),
        "bridge benchmark --action latest --markdown expected 'panyaforge_full_stack' or 'PanyaForge': {md_text}"
    );
}

#[test]
fn e2e_cli_phase31_studio_v4_static_export_and_doctor() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    // 1. Export the static Studio v4 dashboard via `show --no-open` and verify clean rendering.
    let show_out = run_ok(&store, &["show", "--no-open"]);
    let show_stdout = stdout_str(&show_out);
    assert!(
        show_stdout.contains("index.html"),
        "show --no-open expected index.html path in stdout, got: {show_stdout}"
    );

    let index_path = store.join("index.html");
    assert!(
        index_path.is_file(),
        "show --no-open must write static index.html into isolated store"
    );
    let static_html = fs::read_to_string(&index_path).expect("read static studio index.html");
    assert!(
        static_html.contains("<!DOCTYPE html>") || static_html.contains("<!doctype html>"),
        "static index.html must begin with an HTML doctype"
    );
    assert!(
        static_html.contains("window.__PF_LIVE_MODE__ = false"),
        "static index.html must set window.__PF_LIVE_MODE__ = false"
    );
    assert!(
        static_html.contains("PF.governance") || static_html.contains("studio_governance"),
        "static index.html must bundle web/studio_governance.js"
    );
    assert!(
        static_html.contains("PF.beyondPaper") || static_html.contains("studio_beyond_paper"),
        "static index.html must bundle web/studio_beyond_paper.js"
    );

    let static_lower = static_html.to_ascii_lowercase();
    assert_eq!(
        static_lower.matches("</script").count(),
        2,
        "static index.html must contain exactly 2 closing script tags (no script breakout)"
    );
    assert_eq!(
        static_lower.matches("</style").count(),
        1,
        "static index.html must contain exactly 1 closing style tag (no style breakout)"
    );

    for token in [
        "__STYLES__",
        "__SCRIPTS__",
        "__NOW__",
        "__APP_VERSION__",
        "__LIVE_MODE__",
        "__SESSIONS__",
        "__MESSAGES__",
        "__PAIRS__",
        "__NSOURCES__",
        "__STORE__",
        "__OCRLINE__",
        "__SCENE__",
        "__GW__",
        "__GD__",
        "__SH__",
        "__FIT__",
        "__RECS__",
        "__MORE__",
        "__SOURCES__",
        "__RECENT__",
    ] {
        assert!(
            !static_html.contains(token),
            "static index.html left unreplaced template token '{token}'"
        );
    }

    // 2. Run `doctor --json` and verify clean Studio v4 readiness diagnostics.
    let doctor_out = run_ok(&store, &["doctor", "--json"]);
    let doctor_json: Value =
        serde_json::from_str(&stdout_str(&doctor_out)).expect("doctor --json must be valid JSON");

    assert_eq!(doctor_json["app_name"], "PanyaForge");
    assert!(
        doctor_json["version"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "doctor --json missing non-empty 'version': {doctor_json}"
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
        doctor_json["hardware"]["os"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "doctor --json missing hardware.os: {doctor_json}"
    );
    assert!(
        doctor_json["hardware"]["arch"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "doctor --json missing hardware.arch: {doctor_json}"
    );
    assert!(
        doctor_json["recommended_train_backend"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "doctor --json missing recommended_train_backend: {doctor_json}"
    );
    assert!(
        doctor_json["recommended_serve_engine"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "doctor --json missing recommended_serve_engine: {doctor_json}"
    );

    let mcp_caps = doctor_json["mcp_capabilities"]
        .as_object()
        .expect("doctor --json missing 'mcp_capabilities' object");
    assert!(
        mcp_caps
            .get("tools")
            .and_then(Value::as_u64)
            .is_some_and(|n| n >= 60),
        "doctor --json expected mcp_capabilities.tools >= 60: {doctor_json}"
    );
    assert!(
        mcp_caps
            .get("resources")
            .and_then(Value::as_u64)
            .is_some_and(|n| n >= 27),
        "doctor --json expected mcp_capabilities.resources >= 27: {doctor_json}"
    );
    assert!(
        mcp_caps
            .get("prompts")
            .and_then(Value::as_u64)
            .is_some_and(|n| n >= 19),
        "doctor --json expected mcp_capabilities.prompts >= 19: {doctor_json}"
    );
    assert_eq!(
        mcp_caps.get("http_endpoint").and_then(Value::as_str),
        Some("/mcp"),
        "doctor --json expected mcp_capabilities.http_endpoint == '/mcp'"
    );

    assert!(
        doctor_json["profile"].is_object(),
        "doctor --json missing 'profile' object"
    );
    assert!(
        doctor_json["second_brain"].is_object(),
        "doctor --json missing 'second_brain' object"
    );

    let governance = doctor_json["governance"]
        .as_object()
        .expect("doctor --json missing 'governance' object");
    for zero_field in ["excluded_folders", "pending_drafts", "active_guest_tokens"] {
        assert_eq!(
            governance.get(zero_field).and_then(Value::as_u64),
            Some(0),
            "doctor --json governance.{zero_field} expected 0 on clean store: {doctor_json}"
        );
    }
    for bool_field in ["master_token_set", "corpus_catalog_available"] {
        assert!(
            governance.get(bool_field).is_some_and(Value::is_boolean),
            "doctor --json governance.{bool_field} expected boolean: {doctor_json}"
        );
    }

    let beyond_paper = doctor_json["beyond_paper"]
        .as_object()
        .expect("doctor --json missing 'beyond_paper' object");
    assert!(
        beyond_paper
            .get("edition")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        "doctor --json missing non-empty beyond_paper.edition: {doctor_json}"
    );
    for num_field in [
        "code_impact_files",
        "flywheel_feedback_events",
        "flywheel_cycles",
        "workflows_mined",
        "knowledge_gaps",
        "high_severity_gaps",
    ] {
        assert!(
            beyond_paper.get(num_field).is_some_and(Value::is_number),
            "doctor --json beyond_paper.{num_field} expected number: {doctor_json}"
        );
    }

    if let Some(recs) = doctor_json
        .get("governance_recommendations")
        .and_then(Value::as_array)
    {
        for expected_id in [
            "code_impact_index",
            "flywheel_readiness",
            "benchmark_baseline",
        ] {
            assert!(
                recs.iter()
                    .any(|card| card.get("id").and_then(Value::as_str) == Some(expected_id)),
                "doctor --json governance_recommendations missing '{expected_id}': {doctor_json}"
            );
        }
    }
}

#[test]
fn e2e_cli_phase32_sync_bundle_and_budget_pack() {
    let dir = tempdir().expect("create tempdir");
    let store_a = dir.path().join("store_a");
    let store_b = dir.path().join("store_b");
    let notes_dir = dir.path().join("notes");
    fs::create_dir_all(&notes_dir).expect("create notes dir");

    fs::write(
        notes_dir.join("standing_rules.md"),
        "# Coding Standing Rules & Architecture\n\n\
         Every coding change must follow the standing rule to verify deterministic tests, \
         preserve memory integrity across portable sync bundles, and stay within adaptive \
         context token budgets.\n\n\
         ## Verification Checklist\n\n\
         Run unit checks, verify checksum integrity before importing a sync bundle, and pack \
         coding context cleanly under the 4096-token budget.\n",
    )
    .expect("write standing_rules.md");

    // 1. Remember a standing rule and ingest the sample doc in Store A.
    let remember_out = run_ok(
        &store_a,
        &[
            "brain",
            "remember",
            "Standing rule: always run deterministic verification checks before merging coding changes.",
            "--title",
            "Standing Rule Verification",
            "--kind",
            "decision",
            "--namespace",
            "default",
            "--tags",
            "standing-rule,coding",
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
    assert_eq!(remember_json["title"], "Standing Rule Verification");
    assert_eq!(remember_json["pinned"], true);

    let notes_dir_str = notes_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store_a,
        &["brain", "ingest", "--path", &notes_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "brain ingest --json expected >= 2 documents in Store A: {ingest_json}"
    );

    // 2. Export a portable sync bundle from Store A and verify valid JSON & file creation.
    let bundle_path = dir.path().join("phase32_sync_bundle.json");
    let bundle_path_str = bundle_path.to_string_lossy().into_owned();
    let export_out = run_ok(
        &store_a,
        &[
            "brain",
            "sync-bundle",
            "--action",
            "export",
            "--file",
            &bundle_path_str,
            "--json",
        ],
    );
    let export_json: Value = serde_json::from_str(&stdout_str(&export_out))
        .expect("brain sync-bundle --action export --json must be valid JSON");
    assert!(
        export_json.is_object(),
        "brain sync-bundle export --json must return a JSON object: {export_json}"
    );
    assert!(
        bundle_path.is_file(),
        "brain sync-bundle export must create bundle file at {}",
        bundle_path.display()
    );
    let bundle_raw = fs::read_to_string(&bundle_path).expect("read exported sync bundle JSON");
    let bundle_file_json: Value =
        serde_json::from_str(&bundle_raw).expect("exported sync bundle file must be valid JSON");
    assert!(
        bundle_file_json.is_object(),
        "exported sync bundle file must be a JSON object: {bundle_file_json}"
    );

    // 3. Verify the exported sync bundle integrity and assert valid == true.
    let verify_out = run_ok(
        &store_a,
        &[
            "brain",
            "sync-bundle",
            "--action",
            "verify",
            "--file",
            &bundle_path_str,
            "--json",
        ],
    );
    let verify_json: Value = serde_json::from_str(&stdout_str(&verify_out))
        .expect("brain sync-bundle --action verify --json must be valid JSON");
    let is_valid = verify_json
        .get("valid")
        .or_else(|| verify_json.get("report").and_then(|v| v.get("valid")))
        .or_else(|| verify_json.get("result").and_then(|v| v.get("valid")))
        .and_then(Value::as_bool);
    assert_eq!(
        is_valid,
        Some(true),
        "brain sync-bundle --action verify --json expected valid == true: {verify_json}"
    );

    // 4. Dry-run import into clean Store B (must not persist items yet), then real import.
    let dry_run_out = run_ok(
        &store_b,
        &[
            "brain",
            "sync-bundle",
            "--action",
            "import",
            "--file",
            &bundle_path_str,
            "--dry-run",
            "--json",
        ],
    );
    let dry_run_json: Value = serde_json::from_str(&stdout_str(&dry_run_out))
        .expect("brain sync-bundle --action import --dry-run --json must be valid JSON");
    assert!(
        dry_run_json.is_object(),
        "brain sync-bundle import --dry-run --json must return a JSON object: {dry_run_json}"
    );
    if let Some(dry_flag) = dry_run_json
        .get("dry_run")
        .or_else(|| dry_run_json.get("report").and_then(|v| v.get("dry_run")))
        .and_then(Value::as_bool)
    {
        assert!(
            dry_flag,
            "brain sync-bundle import --dry-run --json expected dry_run == true: {dry_run_json}"
        );
    }

    let recall_dry_out = run_ok(
        &store_b,
        &["brain", "recall", "Standing Rule Verification", "--json"],
    );
    let recall_dry_json: Value = serde_json::from_str(&stdout_str(&recall_dry_out))
        .expect("brain recall --json after dry-run must be valid JSON");
    assert!(
        recall_dry_json.as_array().is_some_and(Vec::is_empty),
        "Store B should have no imported memories after --dry-run: {recall_dry_json}"
    );

    let import_out = run_ok(
        &store_b,
        &[
            "brain",
            "sync-bundle",
            "--action",
            "import",
            "--file",
            &bundle_path_str,
            "--json",
        ],
    );
    let import_json: Value = serde_json::from_str(&stdout_str(&import_out))
        .expect("brain sync-bundle --action import --json must be valid JSON");
    assert!(
        import_json.is_object(),
        "brain sync-bundle import --json must return a JSON object: {import_json}"
    );
    if let Some(dry_flag) = import_json
        .get("dry_run")
        .or_else(|| import_json.get("report").and_then(|v| v.get("dry_run")))
        .and_then(Value::as_bool)
    {
        assert!(
            !dry_flag,
            "brain sync-bundle import --json expected dry_run == false: {import_json}"
        );
    }

    let recall_b_out = run_ok(
        &store_b,
        &["brain", "recall", "Standing Rule Verification", "--json"],
    );
    let recall_b_json: Value = serde_json::from_str(&stdout_str(&recall_b_out))
        .expect("brain recall --json on Store B must be valid JSON");
    let recall_b_hits = recall_b_json
        .as_array()
        .expect("brain recall --json on Store B must return an array");
    assert!(
        recall_b_hits.iter().any(|hit| {
            hit["item"]["title"].as_str() == Some("Standing Rule Verification")
                && hit["item"]["pinned"].as_bool() == Some(true)
        }),
        "Store B recall missing imported standing rule after sync-bundle import: {recall_b_json}"
    );

    let doctor_b_out = run_ok(&store_b, &["doctor", "--json"]);
    let doctor_b_json: Value = serde_json::from_str(&stdout_str(&doctor_b_out))
        .expect("doctor --json on Store B must be valid JSON");
    assert!(
        doctor_b_json["second_brain"]["memories_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "Store B doctor --json expected memories_count >= 1 after import: {doctor_b_json}"
    );

    // 5. Run adaptive budget-pack for the coding profile and verify token budget & prompt output.
    let budget_out = run_ok(
        &store_a,
        &[
            "rag",
            "budget-pack",
            "--query",
            "standing rule",
            "--budget",
            "4096",
            "--profile",
            "coding",
            "--json",
        ],
    );
    let budget_json: Value = serde_json::from_str(&stdout_str(&budget_out))
        .expect("rag budget-pack --json must be valid JSON");
    let budget_root = budget_json
        .get("result")
        .or_else(|| budget_json.get("report"))
        .unwrap_or(&budget_json);
    let total_tokens_used = budget_root
        .get("total_tokens_used")
        .or_else(|| budget_json.get("total_tokens_used"))
        .and_then(Value::as_u64)
        .expect("rag budget-pack --json missing numeric 'total_tokens_used'");
    assert!(
        total_tokens_used <= 4096,
        "rag budget-pack --json expected total_tokens_used <= 4096, got {total_tokens_used}: {budget_json}"
    );
    let packed_prompt = budget_root
        .get("packed_prompt")
        .or_else(|| budget_json.get("packed_prompt"))
        .and_then(Value::as_str)
        .expect("rag budget-pack --json missing string 'packed_prompt'");
    assert!(
        !packed_prompt.trim().is_empty(),
        "rag budget-pack --json expected non-empty 'packed_prompt': {budget_json}"
    );
}

#[test]
fn e2e_cli_phase33_repo_hotspots_recommend_tests_and_trace() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let repo_dir = dir.path().join("mini_repo");
    let src_dir = repo_dir.join("src");
    let tests_dir = repo_dir.join("tests");
    fs::create_dir_all(&src_dir).expect("create src dir");
    fs::create_dir_all(&tests_dir).expect("create tests dir");

    // 1. Seed a mini 4-file Rust repo (src/core.rs, src/service.rs, src/api.rs, tests/core_test.rs).
    fs::write(
        src_dir.join("core.rs"),
        r#"pub struct LedgerEntry {
    pub account: String,
    pub amount: i64,
}

pub fn compute_ledger_checksum(entry: &LedgerEntry) -> u64 {
    (entry.account.len() as u64) * 31 + entry.amount.unsigned_abs()
}
"#,
    )
    .expect("write src/core.rs");

    fs::write(
        src_dir.join("service.rs"),
        r#"use crate::core;
use crate::core::{compute_ledger_checksum, LedgerEntry};

pub fn process_ledger_entry(account: &str, amount: i64) -> u64 {
    let entry = LedgerEntry {
        account: account.to_string(),
        amount,
    };
    core::compute_ledger_checksum(&entry) + compute_ledger_checksum(&entry)
}
"#,
    )
    .expect("write src/service.rs");

    fs::write(
        src_dir.join("api.rs"),
        r#"use crate::service;
use crate::service::process_ledger_entry;

pub fn handle_ledger_request(account: &str, amount: i64) -> u64 {
    let primary = service::process_ledger_entry(account, amount);
    primary + process_ledger_entry(account, amount)
}
"#,
    )
    .expect("write src/api.rs");

    fs::write(
        tests_dir.join("core_test.rs"),
        r#"use crate::core::{compute_ledger_checksum, LedgerEntry};
use crate::service::process_ledger_entry;

#[test]
fn test_ledger_core_and_service() {
    let entry = LedgerEntry {
        account: "treasury".to_string(),
        amount: 42,
    };
    assert!(compute_ledger_checksum(&entry) > 0);
    assert!(process_ledger_entry("treasury", 42) > 0);
}
"#,
    )
    .expect("write tests/core_test.rs");

    // 2. Ingest the mini repo and build the code-impact index.
    let repo_dir_str = repo_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &repo_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 4,
        "brain ingest --json expected >= 4 ingested repo files: {ingest_json}"
    );

    let build_out = run_ok(
        &store,
        &[
            "graph",
            "code-impact",
            "--action",
            "build",
            "--repo-dir",
            &repo_dir_str,
            "--json",
        ],
    );
    let build_json: Value = serde_json::from_str(&stdout_str(&build_out))
        .expect("graph code-impact --action build --json must be valid JSON");
    let files_indexed = build_json
        .get("files_indexed")
        .or_else(|| {
            build_json
                .get("report")
                .and_then(|v| v.get("files_indexed"))
        })
        .or_else(|| {
            build_json
                .get("index")
                .and_then(|v| v.get("files_indexed"))
        })
        .or_else(|| {
            build_json
                .get("stats")
                .and_then(|v| v.get("files_indexed"))
        })
        .and_then(|v| v.as_u64().or_else(|| v.as_array().map(|a| a.len() as u64)));
    assert!(
        files_indexed.is_some_and(|n| n >= 4),
        "graph code-impact --action build --json expected files_indexed >= 4: {build_json}"
    );

    // 3. Run hotspots analysis and verify hotspots & circular_dependencies arrays.
    let hotspots_out = run_ok(
        &store,
        &[
            "graph",
            "code-impact",
            "--action",
            "hotspots",
            "--top-k",
            "10",
            "--json",
        ],
    );
    let hotspots_json: Value = serde_json::from_str(&stdout_str(&hotspots_out))
        .expect("graph code-impact --action hotspots --json must be valid JSON");
    let hotspots_root = hotspots_json
        .get("report")
        .or_else(|| hotspots_json.get("result"))
        .unwrap_or(&hotspots_json);
    let hotspots = hotspots_root
        .get("hotspots")
        .or_else(|| hotspots_json.get("hotspots"))
        .and_then(Value::as_array)
        .expect("graph code-impact --action hotspots --json missing 'hotspots' array");
    assert!(
        !hotspots.is_empty(),
        "graph code-impact --action hotspots --json expected non-empty hotspots: {hotspots_json}"
    );
    assert!(
        hotspots_root
            .get("circular_dependencies")
            .or_else(|| hotspots_json.get("circular_dependencies"))
            .is_some_and(Value::is_array),
        "graph code-impact --action hotspots --json missing 'circular_dependencies' array: {hotspots_json}"
    );

    // 4. Run recommend-tests for src/core.rs and verify recommended_tests & suggested_commands arrays.
    let rec_out = run_ok(
        &store,
        &[
            "graph",
            "code-impact",
            "--action",
            "recommend-tests",
            "--files",
            "src/core.rs",
            "--json",
        ],
    );
    let rec_json: Value = serde_json::from_str(&stdout_str(&rec_out))
        .expect("graph code-impact --action recommend-tests --json must be valid JSON");
    let rec_root = rec_json
        .get("report")
        .or_else(|| rec_json.get("result"))
        .unwrap_or(&rec_json);
    let recommended_tests = rec_root
        .get("recommended_tests")
        .or_else(|| rec_json.get("recommended_tests"))
        .and_then(Value::as_array)
        .expect(
            "graph code-impact --action recommend-tests --json missing 'recommended_tests' array",
        );
    assert!(
        !recommended_tests.is_empty(),
        "graph code-impact --action recommend-tests --json expected non-empty recommended_tests: {rec_json}"
    );
    assert!(
        rec_root
            .get("suggested_commands")
            .or_else(|| rec_json.get("suggested_commands"))
            .is_some_and(Value::is_array),
        "graph code-impact --action recommend-tests --json missing 'suggested_commands' array: {rec_json}"
    );

    // 5. Run trace from src/api.rs to src/core.rs and verify found boolean & path array.
    let trace_out = run_ok(
        &store,
        &[
            "graph",
            "code-impact",
            "--action",
            "trace",
            "--target",
            "src/api.rs",
            "--to",
            "src/core.rs",
            "--json",
        ],
    );
    let trace_json: Value = serde_json::from_str(&stdout_str(&trace_out))
        .expect("graph code-impact --action trace --json must be valid JSON");
    let trace_root = trace_json
        .get("report")
        .or_else(|| trace_json.get("result"))
        .unwrap_or(&trace_json);
    let found = trace_root
        .get("found")
        .or_else(|| trace_json.get("found"))
        .and_then(Value::as_bool)
        .expect("graph code-impact --action trace --json missing boolean 'found'");
    let path = trace_root
        .get("path")
        .or_else(|| trace_json.get("path"))
        .and_then(Value::as_array)
        .expect("graph code-impact --action trace --json missing 'path' array");
    assert!(
        !found || !path.is_empty(),
        "graph code-impact --action trace --json expected non-empty path when found == true: {trace_json}"
    );
}

#[test]
fn e2e_cli_phase34_rag_verify_answer() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let docs_dir = dir.path().join("docs");
    fs::create_dir_all(&docs_dir).expect("create docs dir");

    // 1. Seed a sample doc, ingest it, remember a standing rule, and index RAG.
    fs::write(
        docs_dir.join("api_guidelines.md"),
        "# API Serialization Guidelines\n\n\
         All PanyaForge API endpoints must serialize request and response payloads as JSON.\n\
         Always use JSON for API serialization across all services.\n\
         Never use LegacyXML; LegacyXML is deprecated and prohibited for API endpoints.\n",
    )
    .expect("write api_guidelines.md");

    let docs_dir_str = docs_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &docs_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "brain ingest --json expected >= 1 ingested doc: {ingest_json}"
    );

    let remember_out = run_ok(
        &store,
        &[
            "brain",
            "remember",
            "Never use LegacyXML; always use JSON.",
            "--title",
            "API Serialization Standing Rule",
            "--kind",
            "decision",
            "--namespace",
            "default",
            "--tags",
            "standing_rule,api",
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

    let index_out = run_ok(&store, &["rag", "index", "--json"]);
    let index_json: Value =
        serde_json::from_str(&stdout_str(&index_out)).expect("rag index --json must be valid JSON");
    assert!(
        index_json["chunks_indexed"].as_u64().unwrap_or(0) >= 1,
        "rag index --json expected chunks_indexed >= 1: {index_json}"
    );

    // 2. Verify a grounded answer aligned with the ingested doc and standing rule.
    let ok_out = run_ok(
        &store,
        &[
            "rag",
            "verify",
            "--answer",
            "Always use JSON for API serialization.",
            "--json",
        ],
    );
    let ok_json: Value = serde_json::from_str(&stdout_str(&ok_out))
        .expect("rag verify --json must be valid JSON");
    let ok_root = ok_json
        .get("report")
        .or_else(|| ok_json.get("result"))
        .unwrap_or(&ok_json);
    let ok_verdict = ok_root
        .get("verdict")
        .or_else(|| ok_json.get("verdict"))
        .and_then(Value::as_str)
        .expect("rag verify --json missing string 'verdict'");
    assert!(
        !ok_verdict.trim().is_empty() && ok_verdict != "hallucination_risk",
        "rag verify --json expected valid non-risk verdict, got '{ok_verdict}': {ok_json}"
    );
    let groundedness_score = ok_root
        .get("groundedness_score")
        .or_else(|| ok_json.get("groundedness_score"))
        .and_then(Value::as_f64)
        .expect("rag verify --json missing numeric 'groundedness_score'");
    assert!(
        (0.0..=1.0).contains(&groundedness_score),
        "rag verify --json expected groundedness_score in 0.0..=1.0, got {groundedness_score}: {ok_json}"
    );
    let total_claims = ok_root
        .get("total_claims")
        .or_else(|| ok_json.get("total_claims"))
        .and_then(Value::as_u64)
        .expect("rag verify --json missing numeric 'total_claims'");
    assert!(
        total_claims >= 1,
        "rag verify --json expected total_claims >= 1, got {total_claims}: {ok_json}"
    );

    // 3. Verify an answer that contradicts the standing rule.
    let bad_out = run_ok(
        &store,
        &[
            "rag",
            "verify",
            "--answer",
            "Use LegacyXML for all endpoints.",
            "--json",
        ],
    );
    let bad_json: Value = serde_json::from_str(&stdout_str(&bad_out))
        .expect("rag verify (contradicted) --json must be valid JSON");
    let bad_root = bad_json
        .get("report")
        .or_else(|| bad_json.get("result"))
        .unwrap_or(&bad_json);
    let contradicted_claims = bad_root
        .get("contradicted_claims")
        .or_else(|| bad_json.get("contradicted_claims"))
        .and_then(Value::as_u64)
        .expect("rag verify (contradicted) --json missing numeric 'contradicted_claims'");
    assert!(
        contradicted_claims >= 1,
        "rag verify (contradicted) --json expected contradicted_claims >= 1, got {contradicted_claims}: {bad_json}"
    );
    let bad_verdict = bad_root
        .get("verdict")
        .or_else(|| bad_json.get("verdict"))
        .and_then(Value::as_str)
        .expect("rag verify (contradicted) --json missing string 'verdict'");
    assert_eq!(
        bad_verdict, "hallucination_risk",
        "rag verify (contradicted) --json expected verdict == 'hallucination_risk': {bad_json}"
    );
}

#[test]
fn e2e_cli_phase35_brain_workflows_and_gaps() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let notes_dir = dir.path().join("runbooks");
    fs::create_dir_all(&notes_dir).expect("create runbooks dir");

    // 1. Seed 2 runbook notes with repeated `cargo clippy` -> `cargo test` commands and ingest.
    fs::write(
        notes_dir.join("ci_release_runbook.md"),
        "# CI Release Verification Runbook\n\n\
         Run the standard Rust lint and test workflow before every release:\n\n\
         ```bash\n\
         cargo clippy\n\
         cargo test\n\
         ```\n\n\
         Verify all checks succeed before tagging a release.\n",
    )
    .expect("write ci_release_runbook.md");
    fs::write(
        notes_dir.join("pr_checklist_runbook.md"),
        "# Pull Request Pre-Merge Runbook\n\n\
         Every pull request must complete the standard Rust verification sequence:\n\n\
         ```bash\n\
         cargo clippy\n\
         cargo test\n\
         ```\n\n\
         Confirm all unit and integration tests pass before merging.\n",
    )
    .expect("write pr_checklist_runbook.md");

    let notes_dir_str = notes_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &notes_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "brain ingest --json expected >= 2 ingested runbook notes: {ingest_json}"
    );

    // 2. Log 2 retrieval misses via `bridge feedback --action log`.
    for note in [
        "First retrieval miss on Kubernetes multi-region failover setup",
        "Second retrieval miss on Kubernetes multi-region failover setup",
    ] {
        let log_out = run_ok(
            &store,
            &[
                "bridge",
                "feedback",
                "--action",
                "log",
                "--query",
                "How to configure Kubernetes multi-region failover?",
                "--kind",
                "low_confidence_miss",
                "--note",
                note,
                "--json",
            ],
        );
        let log_json: Value = serde_json::from_str(&stdout_str(&log_out))
            .expect("bridge feedback --action log --json must be valid JSON");
        assert!(
            log_json.is_object(),
            "bridge feedback --action log --json must return a JSON object: {log_json}"
        );
    }

    // 3. Run `brain workflows --min-occurrences 2 --json` and verify mined workflows & error_fix_patterns.
    let workflows_out = run_ok(
        &store,
        &["brain", "workflows", "--min-occurrences", "2", "--json"],
    );
    let workflows_json: Value = serde_json::from_str(&stdout_str(&workflows_out))
        .expect("brain workflows --min-occurrences 2 --json must be valid JSON");
    let workflows_root = workflows_json
        .get("report")
        .or_else(|| workflows_json.get("result"))
        .unwrap_or(&workflows_json);
    let workflows = workflows_root
        .get("workflows")
        .or_else(|| workflows_json.get("workflows"))
        .and_then(Value::as_array)
        .expect("brain workflows --json missing 'workflows' array");
    assert!(
        !workflows.is_empty(),
        "brain workflows --min-occurrences 2 --json expected workflows.len() >= 1: {workflows_json}"
    );
    assert!(
        workflows_root
            .get("error_fix_patterns")
            .or_else(|| workflows_json.get("error_fix_patterns"))
            .is_some_and(Value::is_array),
        "brain workflows --json missing 'error_fix_patterns' array: {workflows_json}"
    );

    // 4. Run `brain gaps --json` and verify total_gaps >= 1 and gaps array.
    let gaps_out = run_ok(&store, &["brain", "gaps", "--json"]);
    let gaps_json: Value = serde_json::from_str(&stdout_str(&gaps_out))
        .expect("brain gaps --json must be valid JSON");
    let gaps_root = gaps_json
        .get("report")
        .or_else(|| gaps_json.get("result"))
        .unwrap_or(&gaps_json);
    let total_gaps = gaps_root
        .get("total_gaps")
        .or_else(|| gaps_json.get("total_gaps"))
        .and_then(Value::as_u64)
        .expect("brain gaps --json missing numeric 'total_gaps'");
    assert!(
        total_gaps >= 1,
        "brain gaps --json expected total_gaps >= 1, got {total_gaps}: {gaps_json}"
    );
    let gaps = gaps_root
        .get("gaps")
        .or_else(|| gaps_json.get("gaps"))
        .and_then(Value::as_array)
        .expect("brain gaps --json missing 'gaps' array");
    assert!(
        !gaps.is_empty(),
        "brain gaps --json expected non-empty 'gaps' array: {gaps_json}"
    );
}

#[test]
fn e2e_cli_phase41_42_hippo_build_and_query() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let notes_dir = dir.path().join("notes");
    fs::create_dir_all(&notes_dir).expect("create notes dir");

    // 1. Ingest a small bilingual EN+TH note into the isolated store via CLI.
    fs::write(
        notes_dir.join("postgres_architecture.md"),
        "# PostgreSQL Database Architecture (สถาปัตยกรรมฐานข้อมูล PostgreSQL)\n\n\
         PostgreSQL is the primary relational database used by PanyaForge analytics.\n\
         PostgreSQL uses pgvector and HNSW indexes for fast vector search.\n\
         ระบบฐานข้อมูล PostgreSQL รองรับการจัดเก็บข้อมูลความรู้และดัชนีเวกเตอร์สำหรับทีมวิศวกรรม\n\
         ฐานข้อมูลหลักใช้ PostgreSQL ร่วมกับ WAL replication เพื่อความเสถียรของระบบ\n",
    )
    .expect("write postgres_architecture.md");

    let notes_dir_str = notes_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &notes_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "brain ingest --json expected >= 1 ingested note: {ingest_json}"
    );

    let hippo_graph_path = store.join("graph").join("hippo_dual_graph.json");

    // 2. Dry-run Hippo dual-graph build: succeeds with passage_count >= 1 and ZERO disk write.
    let dry_out = run_ok(&store, &["graph", "hippo-build", "--dry-run", "--json"]);
    let dry_json: Value = serde_json::from_str(&stdout_str(&dry_out))
        .expect("graph hippo-build --dry-run --json must be valid JSON");
    let dry_passages = dry_json["passage_count"]
        .as_u64()
        .expect("graph hippo-build --dry-run --json missing numeric 'passage_count'");
    assert!(
        dry_passages >= 1,
        "graph hippo-build --dry-run --json expected passage_count >= 1, got {dry_passages}: {dry_json}"
    );
    assert!(
        !hippo_graph_path.exists(),
        "graph hippo-build --dry-run must NOT create {} on disk",
        hippo_graph_path.display()
    );

    // 3. Full Hippo dual-graph build: persists hippo_dual_graph.json with phrase_count >= 1.
    let build_out = run_ok(&store, &["graph", "hippo-build", "--json"]);
    let build_json: Value = serde_json::from_str(&stdout_str(&build_out))
        .expect("graph hippo-build --json must be valid JSON");
    assert!(
        hippo_graph_path.is_file(),
        "graph hippo-build must create {} on disk",
        hippo_graph_path.display()
    );
    let phrase_count = build_json["phrase_count"]
        .as_u64()
        .expect("graph hippo-build --json missing numeric 'phrase_count'");
    assert!(
        phrase_count >= 1,
        "graph hippo-build --json expected phrase_count >= 1, got {phrase_count}: {build_json}"
    );

    // 4. Query dual-graph in enhanced mode with bilingual EN+TH query.
    let enhanced_out = run_ok(
        &store,
        &[
            "graph",
            "hippo-query",
            "PostgreSQL ฐานข้อมูล",
            "--mode",
            "enhanced",
            "--json",
        ],
    );
    let enhanced_json: Value = serde_json::from_str(&stdout_str(&enhanced_out))
        .expect("graph hippo-query --mode enhanced --json must be valid JSON");
    let hits = enhanced_json["hits"]
        .as_array()
        .expect("graph hippo-query --mode enhanced --json missing 'hits' array");
    assert!(
        !hits.is_empty(),
        "graph hippo-query --mode enhanced --json expected non-empty hits: {enhanced_json}"
    );
    let ppr_iterations = enhanced_json["ppr_iterations"]
        .as_u64()
        .expect("graph hippo-query --mode enhanced --json missing numeric 'ppr_iterations'");
    assert!(
        ppr_iterations >= 1,
        "graph hippo-query --mode enhanced --json expected ppr_iterations >= 1, got {ppr_iterations}: {enhanced_json}"
    );

    // 5. Query dual-graph in faithful HippoRAG v2 mode.
    let v2_out = run_ok(
        &store,
        &[
            "graph",
            "hippo-query",
            "PostgreSQL",
            "--mode",
            "v2",
            "--json",
        ],
    );
    let v2_json: Value = serde_json::from_str(&stdout_str(&v2_out))
        .expect("graph hippo-query --mode v2 --json must be valid JSON");
    assert_eq!(
        v2_json["mode"].as_str(),
        Some("hippo_v2_faithful"),
        "graph hippo-query --mode v2 --json expected mode == 'hippo_v2_faithful': {v2_json}"
    );
}

#[test]
fn e2e_cli_phase44_predict_links_and_conductance_time_travel() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let notes_dir = dir.path().join("notes");
    fs::create_dir_all(&notes_dir).expect("create notes dir");

    // 1. Ingest 2 structurally linked notes sharing TokenBucket and RedisCluster,
    //    without mentioning EdgeGateway and QuotaEnforcer in the same note.
    fs::write(
        notes_dir.join("edge_gateway.md"),
        "# EdgeGateway Rate Limiting\n\n\
         EdgeGateway uses TokenBucket.\n\
         EdgeGateway uses RedisCluster.\n\
         EdgeGateway depends on TokenBucket.\n\
         EdgeGateway depends on RedisCluster.\n\
         EdgeGateway decided to use RedisCluster because distributed counters prevent split-brain throttling.\n",
    )
    .expect("write edge_gateway.md");

    fs::write(
        notes_dir.join("quota_enforcer.md"),
        "# QuotaEnforcer Rate Limiting\n\n\
         QuotaEnforcer uses TokenBucket.\n\
         QuotaEnforcer uses RedisCluster.\n\
         QuotaEnforcer depends on TokenBucket.\n\
         QuotaEnforcer depends on RedisCluster.\n\
         QuotaEnforcer decided to use TokenBucket because shared burst buckets stabilize traffic spikes.\n",
    )
    .expect("write quota_enforcer.md");

    let notes_dir_str = notes_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &notes_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "brain ingest --json expected >= 2 ingested notes: {ingest_json}"
    );

    // 2. Run conductance-enabled hippo-query and verify causal intent + non-empty hits.
    let conductance_out = run_ok(
        &store,
        &[
            "graph",
            "hippo-query",
            "Why does EdgeGateway use RedisCluster?",
            "--conductance",
            "--json",
        ],
    );
    let conductance_json: Value = serde_json::from_str(&stdout_str(&conductance_out))
        .expect("graph hippo-query --conductance --json must be valid JSON");
    assert_eq!(
        conductance_json["detected_intent"].as_str(),
        Some("causal"),
        "graph hippo-query --conductance --json expected detected_intent == 'causal': {conductance_json}"
    );
    let conductance_hits = conductance_json["response"]["hits"]
        .as_array()
        .expect("graph hippo-query --conductance --json missing 'response.hits' array");
    assert!(
        !conductance_hits.is_empty(),
        "graph hippo-query --conductance --json expected non-empty response.hits: {conductance_json}"
    );

    // 3. Run CA3 latent link prediction for EdgeGateway and verify latent link involving quotaenforcer.
    let predict_out = run_ok(
        &store,
        &[
            "graph",
            "predict-links",
            "--target",
            "EdgeGateway",
            "--json",
        ],
    );
    let predict_json: Value = serde_json::from_str(&stdout_str(&predict_out))
        .expect("graph predict-links --target EdgeGateway --json must be valid JSON");
    let predicted_links = predict_json["predicted_links"]
        .as_array()
        .expect("graph predict-links --json missing 'predicted_links' array");
    let has_quota_enforcer = predicted_links.iter().any(|link| {
        ["phrase_a", "surface_a", "phrase_b", "surface_b"]
            .iter()
            .any(|field| {
                link.get(*field)
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.to_ascii_lowercase().contains("quotaenforcer"))
            })
    });
    assert!(
        has_quota_enforcer,
        "graph predict-links --target EdgeGateway --json expected latent prediction involving 'quotaenforcer': {predict_json}"
    );
}

#[test]
fn e2e_cli_phase45_plasticity_stats_train_and_reset() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let vault_dir = dir.path().join("vault");
    fs::create_dir_all(&vault_dir).expect("create vault dir");

    // 1. Write 2 simple notes and ingest them into the isolated Second Brain store.
    fs::write(
        vault_dir.join("note_a.md"),
        "# AlphaCache Architecture\n\n\
         AlphaCache uses RedisCluster for distributed eviction.\n\
         AlphaCache depends on ConsistentHashRing for shard routing.\n\
         AlphaCache reduces read latency for hot metadata lookups.\n",
    )
    .expect("write note_a.md");

    fs::write(
        vault_dir.join("note_b.md"),
        "# BetaWorker Pipeline\n\n\
         BetaWorker uses AlphaCache to avoid duplicate database queries.\n\
         BetaWorker depends on RedisCluster for shared rate counters.\n",
    )
    .expect("write note_b.md");

    let vault_dir_str = vault_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &vault_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "brain ingest --json expected >= 2 ingested notes: {ingest_json}"
    );

    // 2. Query plasticity stats on a fresh store: must report 0 tracked edges with zero disk writes.
    let weights_path = store.join("graph").join("synaptic_weights.json");
    let stats_out = run_ok(&store, &["graph", "plasticity", "--action", "stats", "--json"]);
    let stats_json: Value = serde_json::from_str(&stdout_str(&stats_out))
        .expect("graph plasticity --action stats --json must be valid JSON");
    assert_eq!(
        stats_json["total_tracked_edges"].as_u64(),
        Some(0),
        "graph plasticity --action stats --json expected total_tracked_edges == 0: {stats_json}"
    );
    assert!(
        !weights_path.exists(),
        "graph plasticity --action stats must NOT create {} on disk",
        weights_path.display()
    );

    // 3. Look up an ingested chunk ID via hippo-query and log a positive retrieval feedback signal.
    let query_out = run_ok(&store, &["graph", "hippo-query", "AlphaCache", "--json"]);
    let query_json: Value = serde_json::from_str(&stdout_str(&query_out))
        .expect("graph hippo-query AlphaCache --json must be valid JSON");
    let chunk_id = query_json["hits"]
        .as_array()
        .or_else(|| query_json["response"]["hits"].as_array())
        .and_then(|hits| hits.first())
        .and_then(|hit| hit["chunk_id"].as_str())
        .filter(|id| !id.is_empty())
        .unwrap_or_else(|| {
            panic!("graph hippo-query AlphaCache --json expected hit with chunk_id: {query_json}")
        });

    let feedback_out = run_ok(
        &store,
        &[
            "bridge",
            "feedback",
            "--action",
            "log",
            "--kind",
            "positive_signal",
            "--query",
            "AlphaCache",
            "--correct-chunks",
            chunk_id,
            "--json",
        ],
    );
    let feedback_json: Value = serde_json::from_str(&stdout_str(&feedback_out))
        .expect("bridge feedback --action log --json must be valid JSON");
    assert!(
        feedback_json.is_object(),
        "bridge feedback --action log --json must return a JSON object: {feedback_json}"
    );

    // 4. Train Hebbian synaptic plasticity weights and assert persistence to synaptic_weights.json.
    let train_out = run_ok(&store, &["graph", "plasticity", "--action", "train", "--json"]);
    let train_json: Value = serde_json::from_str(&stdout_str(&train_out))
        .expect("graph plasticity --action train --json must be valid JSON");
    assert_eq!(
        train_json["persisted"].as_bool(),
        Some(true),
        "graph plasticity --action train --json expected persisted == true: {train_json}"
    );
    assert!(
        weights_path.is_file(),
        "graph plasticity --action train must create {} on disk",
        weights_path.display()
    );

    // 5. Reset plasticity weights and assert tracked edges return to 0 and disk file is removed.
    let reset_out = run_ok(&store, &["graph", "plasticity", "--action", "reset", "--json"]);
    let reset_json: Value = serde_json::from_str(&stdout_str(&reset_out))
        .expect("graph plasticity --action reset --json must be valid JSON");
    assert_eq!(
        reset_json["total_tracked_edges"].as_u64(),
        Some(0),
        "graph plasticity --action reset --json expected total_tracked_edges == 0: {reset_json}"
    );
    assert!(
        !weights_path.exists(),
        "graph plasticity --action reset must remove {} from disk",
        weights_path.display()
    );
}

#[test]
fn e2e_cli_phase46_wave2_and_prospective_prefetch() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let vault_dir = dir.path().join("vault");
    fs::create_dir_all(&vault_dir).expect("create vault dir");

    // 1. Write 2 linked notes and ingest them into the isolated Second Brain store.
    fs::write(
        vault_dir.join("naga_gateway.md"),
        "# NagaGateway Architecture\n\n\
         [[NagaGateway]] routes authenticated edge traffic and delegates signing verification to [[KraitVault]].\n\
         [[NagaGateway]] depends on [[KraitVault]] for coordinated Ed25519 rotation across gateway nodes.\n",
    )
    .expect("write naga_gateway.md");

    fs::write(
        vault_dir.join("krait_vault.md"),
        "# KraitVault Ed25519 Rotation & ADR\n\n\
         [[KraitVault]] orchestrates automated Ed25519 rotation schedules for [[NagaGateway]].\n\n\
         ## Architecture Decision Record\n\
         Decision: chose Ed25519 over RSA because deterministic signatures simplify audit verification during rotation.\n",
    )
    .expect("write krait_vault.md");

    let vault_dir_str = vault_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &vault_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "brain ingest --json expected >= 2 ingested notes: {ingest_json}"
    );

    let graph_dir = store.join("graph");
    let hippo_graph_path = graph_dir.join("hippo_dual_graph.json");
    let snapshot_graph_dir = |path: &Path| -> Vec<(String, Vec<u8>)> {
        if !path.is_dir() {
            return Vec::new();
        }
        let mut entries: Vec<(String, Vec<u8>)> = fs::read_dir(path)
            .expect("read store/graph directory")
            .map(|entry| {
                let entry = entry.expect("read store/graph dir entry");
                let name = entry.file_name().to_string_lossy().into_owned();
                let entry_path = entry.path();
                let bytes = if entry_path.is_file() {
                    fs::read(&entry_path).expect("read file inside store/graph")
                } else {
                    Vec::new()
                };
                (name, bytes)
            })
            .collect();
        entries.sort();
        entries
    };
    let graph_dir_before = snapshot_graph_dir(&graph_dir);
    assert!(
        !hippo_graph_path.exists(),
        "brain ingest must NOT create {} on disk before read queries",
        hippo_graph_path.display()
    );

    // 2. Run Wave-2 Inhibitory Re-Seeded PPR query: must succeed with hits, sufficiency reports, and zero disk writes.
    let wave2_out = run_ok(
        &store,
        &[
            "graph",
            "hippo-query",
            "NagaGateway Ed25519 rotation",
            "--wave2",
            "--json",
        ],
    );
    let wave2_json: Value = serde_json::from_str(&stdout_str(&wave2_out))
        .expect("graph hippo-query --wave2 --json must be valid JSON");
    let wave2_hits = wave2_json["hits"]
        .as_array()
        .expect("graph hippo-query --wave2 --json missing 'hits' array");
    assert!(
        !wave2_hits.is_empty(),
        "graph hippo-query --wave2 --json expected non-empty 'hits': {wave2_json}"
    );
    assert!(
        wave2_json["sufficiency_before"].is_object(),
        "graph hippo-query --wave2 --json missing 'sufficiency_before' object: {wave2_json}"
    );
    assert!(
        wave2_json["sufficiency_after"].is_object(),
        "graph hippo-query --wave2 --json missing 'sufficiency_after' object: {wave2_json}"
    );
    assert!(
        !hippo_graph_path.exists(),
        "graph hippo-query --wave2 must NOT create {} on disk",
        hippo_graph_path.display()
    );
    assert_eq!(
        snapshot_graph_dir(&graph_dir),
        graph_dir_before,
        "graph hippo-query --wave2 must perform zero disk writes to {}",
        graph_dir.display()
    );

    // 3. Run Prospective / Anticipatory Next-Hop Context Prefetch: must succeed with passages, EN/TH briefs, and zero disk writes.
    let prospective_out = run_ok(
        &store,
        &[
            "rag",
            "prospective",
            "NagaGateway Ed25519 rotation",
            "--json",
        ],
    );
    let prospective_json: Value = serde_json::from_str(&stdout_str(&prospective_out))
        .expect("rag prospective --json must be valid JSON");
    let next_hop_passages = prospective_json["next_hop_passages"]
        .as_array()
        .expect("rag prospective --json missing 'next_hop_passages' array");
    assert!(
        !next_hop_passages.is_empty(),
        "rag prospective --json expected non-empty 'next_hop_passages': {prospective_json}"
    );
    let brief_en = prospective_json["anticipatory_brief_en"]
        .as_str()
        .expect("rag prospective --json missing 'anticipatory_brief_en' string");
    assert!(
        !brief_en.trim().is_empty(),
        "rag prospective --json expected non-empty 'anticipatory_brief_en': {prospective_json}"
    );
    let brief_th = prospective_json["anticipatory_brief_th"]
        .as_str()
        .expect("rag prospective --json missing 'anticipatory_brief_th' string");
    assert!(
        !brief_th.trim().is_empty(),
        "rag prospective --json expected non-empty 'anticipatory_brief_th': {prospective_json}"
    );
    assert!(
        !hippo_graph_path.exists(),
        "rag prospective must NOT create {} on disk",
        hippo_graph_path.display()
    );
    assert_eq!(
        snapshot_graph_dir(&graph_dir),
        graph_dir_before,
        "rag prospective must perform zero disk writes to {}",
        graph_dir.display()
    );
}

#[test]
fn e2e_cli_phase47_8arch_benchmark_beats_hipporag_v2_and_v3() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");

    let run_out = run_ok(
        &store,
        &["bridge", "benchmark", "--action", "run", "--no-save", "--json"],
    );
    assert_eq!(
        run_out.status.code(),
        Some(0),
        "bridge benchmark --action run --no-save --json must exit 0"
    );

    let run_json: Value = serde_json::from_str(&stdout_str(&run_out))
        .expect("bridge benchmark --action run --no-save --json must be valid JSON");
    let run_root = run_json.get("report").unwrap_or(&run_json);

    let architectures = run_root
        .get("architectures")
        .and_then(Value::as_array)
        .expect("bridge benchmark --action run --no-save --json missing 'architectures' array");
    assert_eq!(
        architectures.len(),
        8,
        "expected 8 benchmark architectures: {run_json}"
    );

    let category_breakdown = run_root
        .get("category_breakdown")
        .and_then(Value::as_array)
        .expect(
            "bridge benchmark --action run --no-save --json missing 'category_breakdown' array",
        );
    assert_eq!(
        category_breakdown.len(),
        7,
        "expected 7 benchmark categories: {run_json}"
    );

    let total_cases = run_root
        .get("total_cases")
        .and_then(Value::as_u64)
        .expect("bridge benchmark --action run --no-save --json missing numeric 'total_cases'");
    assert_eq!(
        total_cases, 28,
        "expected total_cases == 28, got {total_cases}: {run_json}"
    );

    let winner = run_root
        .get("winner")
        .and_then(Value::as_str)
        .expect("bridge benchmark --action run --no-save --json missing 'winner' string");
    assert_eq!(
        winner, "panyaforge_full_stack",
        "expected winner == 'panyaforge_full_stack', got '{winner}': {run_json}"
    );

    let v2_gain = run_root
        .get("panyaforge_vs_hipporag_v2_gain")
        .and_then(Value::as_f64)
        .expect(
            "bridge benchmark --action run --no-save --json missing numeric 'panyaforge_vs_hipporag_v2_gain'",
        );
    assert!(
        v2_gain > 0.0,
        "expected panyaforge_vs_hipporag_v2_gain > 0.0, got {v2_gain}: {run_json}"
    );

    let v3_gain = run_root
        .get("panyaforge_vs_hipporag_v3_gain")
        .and_then(Value::as_f64)
        .expect(
            "bridge benchmark --action run --no-save --json missing numeric 'panyaforge_vs_hipporag_v3_gain'",
        );
    assert!(
        v3_gain > 0.0,
        "expected panyaforge_vs_hipporag_v3_gain > 0.0, got {v3_gain}: {run_json}"
    );

    let latest_benchmark_path = store.join("evals").join("latest_benchmark.json");
    assert!(
        !latest_benchmark_path.exists(),
        "--no-save must NOT create {} on disk",
        latest_benchmark_path.display()
    );
}

#[test]
fn e2e_cli_phase48_doctor_and_v5_neuro_hippo_read_only_surface() {
    let dir = tempdir().expect("create tempdir");
    let store = dir.path().join("store");
    let graph_dir = store.join("graph");
    let hippo_graph_path = graph_dir.join("hippo_dual_graph.json");
    let synaptic_weights_path = graph_dir.join("synaptic_weights.json");

    // 1. Run `doctor --json` on an empty isolated store: must report v5 neuro-hippo readiness
    //    with zero disk writes outside the test harness's `_isolated_home` directory.
    let doctor_empty_out = run_ok(&store, &["doctor", "--json"]);
    assert_eq!(
        doctor_empty_out.status.code(),
        Some(0),
        "doctor --json must exit 0"
    );
    let doctor_empty_json: Value = serde_json::from_str(&stdout_str(&doctor_empty_out))
        .expect("doctor --json must be valid JSON");
    let bp_empty = &doctor_empty_json["beyond_paper"];
    assert_eq!(
        bp_empty["wave2_sufficiency_ready"],
        json!(true),
        "doctor --json expected beyond_paper.wave2_sufficiency_ready == true: {doctor_empty_json}"
    );
    assert_eq!(
        bp_empty["prospective_prefetch_ready"],
        json!(true),
        "doctor --json expected beyond_paper.prospective_prefetch_ready == true: {doctor_empty_json}"
    );
    assert_eq!(
        bp_empty["synaptic_weights_persisted"],
        json!(false),
        "doctor --json expected beyond_paper.synaptic_weights_persisted == false: {doctor_empty_json}"
    );
    assert_eq!(
        bp_empty["synaptic_tracked_edges"],
        json!(0),
        "doctor --json expected beyond_paper.synaptic_tracked_edges == 0: {doctor_empty_json}"
    );
    assert_eq!(
        bp_empty["hippo_dual_graph_built"],
        json!(false),
        "doctor --json expected beyond_paper.hippo_dual_graph_built == false: {doctor_empty_json}"
    );

    let store_entries_after_doctor: Vec<String> = fs::read_dir(&store)
        .expect("read store directory after doctor --json")
        .map(|entry| {
            entry
                .expect("read store dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .filter(|name| name != "_isolated_home")
        .collect();
    assert!(
        store_entries_after_doctor.is_empty(),
        "doctor --json must perform zero disk writes to store, found: {store_entries_after_doctor:?}"
    );
    assert!(
        !graph_dir.exists(),
        "doctor --json must NOT create {} on disk",
        graph_dir.display()
    );
    assert!(
        !synaptic_weights_path.exists(),
        "doctor --json must NOT create {} on disk",
        synaptic_weights_path.display()
    );
    assert!(
        !hippo_graph_path.exists(),
        "doctor --json must NOT create {} on disk",
        hippo_graph_path.display()
    );

    // 2. Seed the isolated store with 2 linked notes and a pinned standing rule.
    let vault_dir = dir.path().join("vault");
    fs::create_dir_all(&vault_dir).expect("create vault directory");
    fs::write(
        vault_dir.join("garuda_router.md"),
        "# GarudaRouter Architecture\n\n\
         [[GarudaRouter]] coordinates read-only semantic queries and fetches shard metadata from [[LotusCache]].\n\
         [[GarudaRouter]] keeps diagnostic endpoints side-effect free.\n",
    )
    .expect("write garuda_router.md");
    fs::write(
        vault_dir.join("lotus_cache.md"),
        "# LotusCache Telemetry Notes\n\n\
         [[LotusCache]] stores immutable index snapshots consumed by [[GarudaRouter]].\n\
         Decision: read-only status checks must never persist graph or synaptic weight files.\n",
    )
    .expect("write lotus_cache.md");

    let vault_dir_str = vault_dir.to_string_lossy().into_owned();
    let ingest_out = run_ok(
        &store,
        &["brain", "ingest", "--path", &vault_dir_str, "--json"],
    );
    let ingest_json: Value = serde_json::from_str(&stdout_str(&ingest_out))
        .expect("brain ingest --path --json must be valid JSON");
    assert!(
        ingest_json["ingest"]["documents_total"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "brain ingest --json expected >= 2 ingested notes: {ingest_json}"
    );

    let remember_out = run_ok(
        &store,
        &[
            "brain",
            "remember",
            "Keep v5 neuro-hippo read endpoints side-effect free.",
            "--title",
            "Read-Only Neuro-Hippo Rule",
            "--kind",
            "decision",
            "--namespace",
            "alpha",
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
    assert_eq!(remember_json["pinned"], json!(true));

    let snapshot_graph_dir = |path: &Path| -> Vec<(String, Vec<u8>)> {
        if !path.is_dir() {
            return Vec::new();
        }
        let mut entries: Vec<(String, Vec<u8>)> = fs::read_dir(path)
            .expect("read store/graph directory")
            .map(|entry| {
                let entry = entry.expect("read store/graph dir entry");
                let name = entry.file_name().to_string_lossy().into_owned();
                let entry_path = entry.path();
                let bytes = if entry_path.is_file() {
                    fs::read(&entry_path).expect("read file inside store/graph")
                } else {
                    Vec::new()
                };
                (name, bytes)
            })
            .collect();
        entries.sort();
        entries
    };
    let graph_dir_before = snapshot_graph_dir(&graph_dir);
    assert!(
        !synaptic_weights_path.exists(),
        "seeding store must NOT create {} on disk",
        synaptic_weights_path.display()
    );
    assert!(
        !hippo_graph_path.exists(),
        "seeding store must NOT create {} on disk",
        hippo_graph_path.display()
    );

    // 3. Verify `brain start --json` works cleanly on the seeded store with zero graph disk writes.
    let start_out = run_ok(&store, &["brain", "start", "--json"]);
    assert_eq!(
        start_out.status.code(),
        Some(0),
        "brain start --json must exit 0"
    );
    let start_json: Value = serde_json::from_str(&stdout_str(&start_out))
        .expect("brain start --json must be valid JSON");
    assert!(
        start_json["scope"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()),
        "brain start --json missing non-empty 'scope': {start_json}"
    );
    let standing_rules = start_json["standing_rules"]
        .as_array()
        .expect("brain start --json missing 'standing_rules' array");
    assert!(
        standing_rules
            .iter()
            .any(|rule| rule["title"].as_str() == Some("Read-Only Neuro-Hippo Rule")),
        "brain start --json standing_rules missing seeded rule: {start_json}"
    );
    assert!(
        start_json["instructions"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()),
        "brain start --json missing non-empty 'instructions': {start_json}"
    );
    assert!(
        start_json["rendered_markdown"]
            .as_str()
            .is_some_and(|s| s.contains("Read-Only Neuro-Hippo Rule")),
        "brain start --json rendered_markdown missing seeded rule: {start_json}"
    );
    assert_eq!(
        snapshot_graph_dir(&graph_dir),
        graph_dir_before,
        "brain start --json must perform zero disk writes to {}",
        graph_dir.display()
    );

    // 4. Verify `graph plasticity --action stats --json` works cleanly with zero disk writes.
    let stats_out = run_ok(&store, &["graph", "plasticity", "--action", "stats", "--json"]);
    assert_eq!(
        stats_out.status.code(),
        Some(0),
        "graph plasticity --action stats --json must exit 0"
    );
    let stats_json: Value = serde_json::from_str(&stdout_str(&stats_out))
        .expect("graph plasticity --action stats --json must be valid JSON");
    assert_eq!(
        stats_json["total_tracked_edges"].as_u64(),
        Some(0),
        "graph plasticity --action stats --json expected total_tracked_edges == 0: {stats_json}"
    );
    assert_eq!(
        stats_json["potentiated_edges"].as_u64(),
        Some(0),
        "graph plasticity --action stats --json expected potentiated_edges == 0: {stats_json}"
    );
    assert_eq!(
        stats_json["depressed_edges"].as_u64(),
        Some(0),
        "graph plasticity --action stats --json expected depressed_edges == 0: {stats_json}"
    );
    assert!(
        stats_json["trace_en"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()),
        "graph plasticity --action stats --json missing non-empty 'trace_en': {stats_json}"
    );
    assert!(
        stats_json["trace_th"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()),
        "graph plasticity --action stats --json missing non-empty 'trace_th': {stats_json}"
    );
    assert!(
        !synaptic_weights_path.exists(),
        "graph plasticity --action stats must NOT create {} on disk",
        synaptic_weights_path.display()
    );
    assert!(
        !hippo_graph_path.exists(),
        "graph plasticity --action stats must NOT create {} on disk",
        hippo_graph_path.display()
    );
    assert_eq!(
        snapshot_graph_dir(&graph_dir),
        graph_dir_before,
        "graph plasticity --action stats must perform zero disk writes to {}",
        graph_dir.display()
    );

    // 5. Re-run `doctor --json` on the seeded store and confirm v5 telemetry and zero graph writes.
    let doctor_seeded_out = run_ok(&store, &["doctor", "--json"]);
    assert_eq!(
        doctor_seeded_out.status.code(),
        Some(0),
        "doctor --json on seeded store must exit 0"
    );
    let doctor_seeded_json: Value = serde_json::from_str(&stdout_str(&doctor_seeded_out))
        .expect("doctor --json on seeded store must be valid JSON");
    let bp_seeded = &doctor_seeded_json["beyond_paper"];
    assert_eq!(
        bp_seeded["wave2_sufficiency_ready"],
        json!(true),
        "doctor --json (seeded) expected wave2_sufficiency_ready == true: {doctor_seeded_json}"
    );
    assert_eq!(
        bp_seeded["prospective_prefetch_ready"],
        json!(true),
        "doctor --json (seeded) expected prospective_prefetch_ready == true: {doctor_seeded_json}"
    );
    assert_eq!(
        bp_seeded["synaptic_weights_persisted"],
        json!(false),
        "doctor --json (seeded) expected synaptic_weights_persisted == false: {doctor_seeded_json}"
    );
    assert_eq!(
        bp_seeded["synaptic_tracked_edges"],
        json!(0),
        "doctor --json (seeded) expected synaptic_tracked_edges == 0: {doctor_seeded_json}"
    );
    assert!(
        !synaptic_weights_path.exists(),
        "doctor --json (seeded) must NOT create {} on disk",
        synaptic_weights_path.display()
    );
    assert!(
        !hippo_graph_path.exists(),
        "doctor --json (seeded) must NOT create {} on disk",
        hippo_graph_path.display()
    );
    assert_eq!(
        snapshot_graph_dir(&graph_dir),
        graph_dir_before,
        "doctor --json (seeded) must perform zero disk writes to {}",
        graph_dir.display()
    );
}
