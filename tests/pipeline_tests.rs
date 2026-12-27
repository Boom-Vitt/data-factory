//! End-to-end Rust data pipeline integration tests for PanyaForge.
//!
//! All tests run fully isolated inside `tempfile::tempdir()` and never touch
//! real user home directories, stores, or browser processes.

use panyaforge::brain::types::{
    BrainDatasetFormat, BrainIngestConfig, MemoryKind, RememberRequest,
};
use panyaforge::brain::{remember, sync_second_brain};
use panyaforge::bridge::datasets::export_full_second_brain_suite;
use panyaforge::collect::{collect_all, list_session_files, read_jsonl_records};
use panyaforge::config::StorePaths;
use panyaforge::finetune::{
    export_all_paradigms, export_dataset, recommend_finetune_from_brain_dataset,
};
use panyaforge::hf::local::list_local_models;
use panyaforge::import::import_export;
use panyaforge::mcp;
use panyaforge::media::{add_asr, add_ocr, load_all_asr, load_all_ocr};
use panyaforge::postprocess::eval::evaluate_outputs;
use panyaforge::postprocess::modelcard::{
    generate_model_card, render_model_card_with_brain, BrainProvenanceMeta, ModelCardInput,
};
use panyaforge::postprocess::run_postprocess;
use panyaforge::preprocess::{assign_session_split, load_processed_splits, run_preprocess};
use panyaforge::profile::{build_recommendations, compute_profile};
use panyaforge::redact::is_valid_thai_national_id;
use panyaforge::search::search_store;
use panyaforge::types::{
    DeployArtifactPlan, EvalSample, FinetuneBackend, FinetuneConfig, FinetuneExportResult,
    FinetuneMethod, FinetuneParadigm, GpuDeviceInfo, HardwareInfo, MessageRecord,
    PostprocessConfig, PreprocessConfig, PreprocessReport,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use tempfile::tempdir;
use walkdir::WalkDir;

/// Compute a checksum-valid 13-digit Thai National ID from a 12-digit prefix
/// using Thailand's official Mod-11 check digit algorithm.
fn build_valid_thai_national_id(prefix12: &str) -> String {
    assert_eq!(prefix12.len(), 12);
    let sum: u32 = prefix12
        .bytes()
        .enumerate()
        .map(|(i, b)| {
            assert!(b.is_ascii_digit());
            u32::from(b - b'0') * (13 - i as u32)
        })
        .sum();
    let check = (11 - (sum % 11)) % 10;
    format!("{prefix12}{check}")
}

/// Deterministically choose a session ID with the given prefix that hashes into
/// `target_split` under `PreprocessConfig`.
fn find_session_id_for_split(prefix: &str, cfg: &PreprocessConfig, target_split: &str) -> String {
    (0..10_000)
        .map(|i| format!("{prefix}-{i}"))
        .find(|sid| {
            assign_session_split(sid, cfg.seed, cfg.train_ratio, cfg.val_ratio, cfg.test_ratio)
                == target_split
        })
        .unwrap_or_else(|| panic!("failed to find session id for split {target_split}"))
}

fn write_jsonl_rows(path: &Path, rows: &[Value]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut buf = String::new();
    for row in rows {
        buf.push_str(&serde_json::to_string(row).unwrap());
        buf.push('\n');
    }
    fs::write(path, buf).unwrap();
}

fn read_jsonl_values(path: &Path) -> Vec<Value> {
    let raw = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            serde_json::from_str::<Value>(line)
                .unwrap_or_else(|e| panic!("invalid JSON line in {}: {e}", path.display()))
        })
        .collect()
}

#[test]
fn test_end_to_end_thai_and_english_pipeline() {
    let tmp = tempdir().unwrap();
    let fake_home = tmp.path().join("fake_home");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    let prep_cfg = PreprocessConfig::default();

    // Compute a valid Mod-11 Thai National ID (prefix "110070012345" -> check digit 5).
    let valid_thai_id = build_valid_thai_national_id("110070012345");
    assert!(
        is_valid_thai_national_id(&valid_thai_id),
        "computed Thai National ID must satisfy Mod-11 checksum: {valid_thai_id}"
    );
    assert!(!is_valid_thai_national_id("1100700123456"));

    let secret_sk = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
    let secret_hf = concat!("hf", "_abcdefghijklmnopqrstuvwxyz1234");
    let email_pii = "somchai.db@example.co.th";
    let email_test_pii = "eval.team@example.co.th";

    // Pick deterministic session IDs so train (>=2 sessions), val, and test are all populated.
    let claude_sid = find_session_id_for_split("claude-train", &prep_cfg, "train");
    let codex_sid = find_session_id_for_split("codex-train", &prep_cfg, "train");
    let gemini_sid = find_session_id_for_split("gemini-val", &prep_cfg, "val");
    let ag_sid = find_session_id_for_split("antigravity-test", &prep_cfg, "test");

    let thai_prompt = format!(
        "ช่วยอธิบายหลักการทำงานของระบบฐานข้อมูลเชิงสัมพันธ์และดัชนีแบบบีทรีสำหรับองค์กรขนาดใหญ่พร้อมตรวจคีย์ {secret_sk}"
    );
    // Contains double sara-e (เเ), broken sara-am + tone (น\u{0E33}\u{0E49}), broken tone + vowel
    // (ก\u{0E48}\u{0E35}), zero-width spaces (\u{200B}, \u{FEFF}), valid Thai ID, email, and HF token.
    let thai_answer = format!(
        "\u{FEFF}ระบบฐานข้อมูลเชิงสัมพันธ์จัดเก็บข้อมูลในรูปแบบตารางที่มีความสัมพันธ์กันผ่านคีย์หลักและคีย์นอก \
        \u{0E40}\u{0E40}ม่นยำมาก และควรดูแลเรื่องน\u{0E33}\u{0E49}หนักของดัชนีแบบบีทรีเพื่อลดการอ่านจากดิสก์\u{200B}ไม่ว่าจะก\u{0E48}\u{0E35}ล้านแถวก็ตาม\n\n\
        - บัตรประชาชนอ้างอิงของผู้ดูแลระบบคือ {valid_thai_id} และอีเมล {email_pii}\n\
        - โทเค็นสำหรับดึงข้อมูลรุ่นทดสอบคือ {secret_hf} ซึ่งควรถูกปิดบังเสมอ"
    );
    let thai_answer_near = format!("{thai_answer}.");

    let shared_multi_answer_prompt =
        "How should I choose between QLoRA and full fine-tuning on a 24GB RTX 4090 GPU?";
    let detailed_answer = "On a 24GB RTX 4090, QLoRA 4-bit NF4 is strongly preferred over full fine-tuning for 7B-14B models because optimizer states and gradients otherwise exceed VRAM.\n\n\
        - Enable gradient checkpointing with LoRA rank r=16 and alpha=32 across attention and MLP projections.\n\
        - Reserve full fine-tuning for compact models under 3B parameters or multi-GPU nodes.\n\n\
        ```yaml\nload_in_4bit: true\nlora_r: 16\nlora_alpha: 32\n```";
    let terse_answer = "Use QLoRA 4-bit to save GPU VRAM.";

    // 1. Seed Claude Code transcript (train split): Thai normalization, secrets, PII,
    //    exact + near duplicates, tool_use + tool_result, detailed preference answer, JSON GRPO.
    let claude_path = fake_home
        .join(".claude/projects/panya")
        .join(format!("{claude_sid}.jsonl"));
    write_jsonl_rows(
        &claude_path,
        &[
            // Harness wrapper should be dropped by save_session
            json!({
                "type": "user",
                "timestamp": "2026-12-26T01:00:00Z",
                "cwd": "/work/panyaforge",
                "message": {"role": "user", "content": "<system-reminder>internal harness noise</system-reminder>"}
            }),
            // Turn 1: Thai broken text + secrets + PII + tool_use
            json!({
                "type": "user",
                "timestamp": "2026-12-26T01:00:01Z",
                "cwd": "/work/panyaforge",
                "message": {"role": "user", "content": thai_prompt}
            }),
            json!({
                "type": "assistant",
                "timestamp": "2026-12-26T01:00:02Z",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": thai_answer},
                        {"type": "tool_use", "id": "toolu_db_1", "name": "query_schema", "input": {"table": "invoices", "region": "bkk"}}
                    ]
                }
            }),
            json!({
                "type": "user",
                "timestamp": "2026-12-26T01:00:03Z",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_db_1", "content": "columns: id, total_thb (ops@example.co.th)"}
                    ]
                }
            }),
            // Turn 2: Exact duplicate of Turn 1
            json!({
                "type": "user",
                "timestamp": "2026-12-26T01:01:00Z",
                "message": {"role": "user", "content": thai_prompt}
            }),
            json!({
                "type": "assistant",
                "timestamp": "2026-12-26T01:01:01Z",
                "message": {"role": "assistant", "model": "claude-sonnet-4-6", "content": thai_answer}
            }),
            // Turn 3: Near duplicate of Turn 1
            json!({
                "type": "user",
                "timestamp": "2026-12-26T01:02:00Z",
                "message": {"role": "user", "content": thai_prompt}
            }),
            json!({
                "type": "assistant",
                "timestamp": "2026-12-26T01:02:01Z",
                "message": {"role": "assistant", "model": "claude-sonnet-4-6", "content": thai_answer_near}
            }),
            // Turn 4: Multi-answer prompt (detailed chosen candidate)
            json!({
                "type": "user",
                "timestamp": "2026-12-26T01:03:00Z",
                "message": {"role": "user", "content": shared_multi_answer_prompt}
            }),
            json!({
                "type": "assistant",
                "timestamp": "2026-12-26T01:03:05Z",
                "message": {"role": "assistant", "model": "claude-sonnet-4-6", "content": detailed_answer}
            }),
            // Turn 5: Verifiable JSON output for GRPO json_schema
            json!({
                "type": "user",
                "timestamp": "2026-12-26T01:04:00Z",
                "message": {"role": "user", "content": "Return a compact JSON object summarizing PanyaForge dataset health."}
            }),
            json!({
                "type": "assistant",
                "timestamp": "2026-12-26T01:04:02Z",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": "```json\n{\"status\": \"healthy\", \"language\": \"th\", \"leakage\": false, \"splits\": [\"train\", \"val\", \"test\"]}\n```"
                }
            }),
        ],
    );

    // 2. Seed Codex transcript (second train session): weaker answer for multi-answer prompt,
    //    function_call + output, math/code verifiable turn, secret redaction.
    let codex_path = fake_home
        .join(".codex/sessions/2026/12")
        .join(format!("{codex_sid}.jsonl"));
    write_jsonl_rows(
        &codex_path,
        &[
            json!({"type": "session_meta", "payload": {"cwd": "/work/panyaforge", "model": "gpt-5-codex"}}),
            json!({"type": "response_item", "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "system instructions"}]}}),
            // Turn 1: Same prompt as Claude Turn 4, terse lower-scored answer -> real mined DPO pair!
            json!({
                "type": "response_item",
                "timestamp": "2026-12-26T02:00:00Z",
                "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": shared_multi_answer_prompt}]}
            }),
            json!({
                "type": "response_item",
                "timestamp": "2026-12-26T02:00:02Z",
                "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": terse_answer}]}
            }),
            // Turn 2: Tool call + Rust code + math calculation + secret
            json!({
                "type": "response_item",
                "timestamp": "2026-12-26T02:01:00Z",
                "payload": {"type": "message", "role": "user", "content": format!("Calculate 24 * 17 and inspect Cargo.toml while ignoring key {secret_hf}.")}
            }),
            json!({
                "type": "response_item",
                "timestamp": "2026-12-26T02:01:01Z",
                "payload": {"type": "function_call", "name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}", "call_id": "call_codex_1"}
            }),
            json!({
                "type": "response_item",
                "timestamp": "2026-12-26T02:01:02Z",
                "payload": {"type": "function_call_output", "call_id": "call_codex_1", "output": "name = \"panyaforge\", version = \"0.2.0\""}
            }),
            json!({
                "type": "response_item",
                "timestamp": "2026-12-26T02:01:03Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": "The product 24 * 17 equals 408 and Cargo.toml defines panyaforge 0.2.0.\n\n```rust\npub fn multiply(a: i64, b: i64) -> i64 {\n    a * b\n}\n```"
                }
            }),
        ],
    );

    // 3. Seed Gemini CLI transcript (val split)
    let gemini_path = fake_home
        .join(".gemini/tmp/proj1/chats")
        .join(format!("{gemini_sid}.jsonl"));
    write_jsonl_rows(
        &gemini_path,
        &[
            json!({
                "type": "user",
                "timestamp": "2026-12-26T03:00:00Z",
                "model": "gemini-2.5-pro",
                "content": format!("สรุปขั้นตอนการทำ QLoRA บนโมเดลภาษาไทย Typhoon 2.1 โดยห้ามเก็บคีย์ {secret_sk}")
            }),
            json!({
                "type": "gemini",
                "timestamp": "2026-12-26T03:00:04Z",
                "model": "gemini-2.5-pro",
                "content": [{"type": "text", "text": "ขั้นตอนการทำ QLoRA สำหรับโมเดลภาษาไทย Typhoon 2.1 มีดังนี้ครับ\n\n- เตรียมชุดข้อมูล ChatML ที่ทำความสะอาดภาษาไทยและลบข้อมูลส่วนบุคคลแล้ว\n- ตั้งค่า 4-bit NF4 พร้อม LoRA rank 16 และประเมินผลบนชุด validation ทุก epoch"}]
            }),
        ],
    );

    // 4. Seed Antigravity transcript (test split)
    let ag_path = fake_home
        .join(".gemini/antigravity/brain")
        .join(&ag_sid)
        .join(".system_generated/logs/transcript_full.jsonl");
    write_jsonl_rows(
        &ag_path,
        &[
            json!({"source": "SYSTEM", "content": "internal system prompt", "created_at": "2026-12-26T04:00:00Z"}),
            json!({
                "source": "USER_EXPLICIT",
                "model": "gemini-3-pro",
                "created_at": "2026-12-26T04:00:01Z",
                "content": "ช่วยวาง\u{0E40}\u{0E40}ผนการวัดผลโมเดลภาษาไทยด้วย F1 \u{0E40}\u{0E40}ละ ROUGE-L แบบไม่ให้ข้อมูลรั่วไหล"
            }),
            json!({
                "source": "MODEL",
                "model": "gemini-3-pro",
                "created_at": "2026-12-26T04:00:05Z",
                "content": format!("การวัดผลโมเดลภาษาไทยที่\u{0E40}\u{0E40}ม่นยำควรใช้การตัดคำแบบ character bigram ร่วมกับชุดทดสอบที่แยกตาม session อย่างเด็ดขาด ติดต่อทีมวิจัยที่ {email_test_pii}")
            }),
        ],
    );

    // --- Step 1: collect_all ---
    let collect_stats = collect_all(&paths, Some(&fake_home)).unwrap();
    let by_source: HashMap<&str, _> = collect_stats
        .iter()
        .map(|s| (s.source.as_str(), s))
        .collect();
    for expected_src in ["claude-code", "codex", "gemini", "antigravity"] {
        let st = by_source[expected_src];
        assert_eq!(st.sessions_found, 1, "expected 1 session for {expected_src}");
        assert_eq!(st.sessions_updated, 1, "expected 1 updated session for {expected_src}");
        assert!(st.messages_written >= 2, "expected messages written for {expected_src}");
    }

    let collected_files = list_session_files(&paths);
    assert_eq!(collected_files.len(), 4);
    for file in &collected_files {
        let raw = fs::read_to_string(file).unwrap();
        assert!(!raw.contains(secret_sk), "OpenAI key leaked in {}", file.display());
        assert!(!raw.contains(secret_hf), "HF token leaked in {}", file.display());
        assert!(
            !read_jsonl_records(file).is_empty(),
            "collected file should have valid records: {}",
            file.display()
        );
    }

    // --- Step 2: preprocess::run_preprocess ---
    let prep_report = run_preprocess(&paths, &prep_cfg).unwrap();
    assert!(prep_report.input_records >= 9);
    assert!(prep_report.output_records >= 7);
    assert!(
        prep_report.thai_normalizations >= 4,
        "expected Thai normalizations >= 4, got {}",
        prep_report.thai_normalizations
    );
    assert!(
        prep_report.pii_redactions >= 3,
        "expected PII redactions >= 3, got {}",
        prep_report.pii_redactions
    );
    assert_eq!(prep_report.removed_exact_dup, 1);
    assert_eq!(prep_report.removed_near_dup, 1);
    assert!(prep_report.avg_quality.is_finite() && prep_report.avg_quality > 0.25);
    assert!(prep_report.avg_tokens.is_finite() && prep_report.avg_tokens > 0.0);

    let (train_pairs, val_pairs, test_pairs) =
        load_processed_splits(&paths).expect("processed splits must exist");
    assert!(!train_pairs.is_empty(), "train split must not be empty");
    assert!(!val_pairs.is_empty(), "val split must not be empty");
    assert!(!test_pairs.is_empty(), "test split must not be empty");

    // Strict zero session overlap across train, val, and test splits!
    let train_sessions: HashSet<&str> = train_pairs.iter().map(|p| p.session.as_str()).collect();
    let val_sessions: HashSet<&str> = val_pairs.iter().map(|p| p.session.as_str()).collect();
    let test_sessions: HashSet<&str> = test_pairs.iter().map(|p| p.session.as_str()).collect();
    assert!(train_sessions.len() >= 2, "train should have >= 2 sessions");
    assert!(train_sessions.is_disjoint(&val_sessions), "train/val session leak");
    assert!(train_sessions.is_disjoint(&test_sessions), "train/test session leak");
    assert!(val_sessions.is_disjoint(&test_sessions), "val/test session leak");

    // Verify Thai normalization, PII scrubbing, and secret redaction across all split files.
    let all_clean_raw = fs::read_to_string(paths.processed.join("all_clean.jsonl")).unwrap();
    assert!(all_clean_raw.contains("แม่นยำ"), "เเ -> แ normalization missing");
    assert!(all_clean_raw.contains("น้ำหนัก"), "broken sara-am + tone fix missing");
    assert!(all_clean_raw.contains("กี่"), "broken tone + vowel fix missing");
    assert!(all_clean_raw.contains("[THAI_ID]"), "valid Thai ID must be scrubbed");
    assert!(all_clean_raw.contains("[EMAIL]"), "email PII must be scrubbed");
    assert!(all_clean_raw.contains("[REDACTED]"), "secrets must be redacted");
    assert!(!all_clean_raw.contains("\u{0E40}\u{0E40}"), "raw double sara-e survived");
    assert!(!all_clean_raw.contains('\u{200B}'), "zero-width space survived");
    assert!(!all_clean_raw.contains('\u{FEFF}'), "BOM clutter survived");
    assert!(!all_clean_raw.contains(&valid_thai_id), "raw Thai ID leaked");
    assert!(!all_clean_raw.contains(email_pii), "raw email leaked");
    assert!(!all_clean_raw.contains(email_test_pii), "raw test email leaked");
    assert!(!all_clean_raw.contains(secret_sk), "raw sk secret leaked");
    assert!(!all_clean_raw.contains(secret_hf), "raw hf secret leaked");

    // --- Step 3: finetune::export_all_paradigms ---
    let base_ft_cfg = FinetuneConfig {
        backend: FinetuneBackend::Trl,
        method: FinetuneMethod::Qlora,
        base_model: "scb10x/typhoon2.1-gemma3-4b".to_string(),
        ..FinetuneConfig::default()
    };
    let export_results = export_all_paradigms(&paths, &base_ft_cfg).unwrap();
    assert_eq!(export_results.len(), FinetuneParadigm::all().len());

    let text_pref_rl_specialized = [
        FinetuneParadigm::SftChatml,
        FinetuneParadigm::SftSharegpt,
        FinetuneParadigm::SftAlpaca,
        FinetuneParadigm::SftCompletions,
        FinetuneParadigm::Dpo,
        FinetuneParadigm::Orpo,
        FinetuneParadigm::Simpo,
        FinetuneParadigm::Kto,
        FinetuneParadigm::Grpo,
        FinetuneParadigm::Cpt,
        FinetuneParadigm::ToolCalling,
        FinetuneParadigm::Router,
        FinetuneParadigm::Embeddings,
    ];

    let export_by_paradigm: HashMap<&str, &FinetuneExportResult> = export_results
        .iter()
        .map(|r| (r.paradigm.as_str(), r))
        .collect();

    for paradigm in text_pref_rl_specialized {
        let res = export_by_paradigm
            .get(paradigm.as_str())
            .unwrap_or_else(|| panic!("missing export result for {}", paradigm.as_str()));
        assert!(
            res.train_count > 0,
            "expected non-empty train export for {}, got 0 (notes: {:?})",
            paradigm.as_str(),
            res.notes
        );

        let train_rows = read_jsonl_values(Path::new(&res.train_path));
        assert_eq!(train_rows.len(), res.train_count);
        for row in &train_rows {
            assert!(row.is_object(), "non-object JSONL row in {}", paradigm.as_str());
        }
        assert!(Path::new(&res.val_path).is_file());
        assert!(Path::new(&res.test_path).is_file());

        let cfg_path = Path::new(&res.config_path);
        let script_path = Path::new(&res.script_path);
        assert!(cfg_path.is_file(), "missing config file for {}", paradigm.as_str());
        assert!(script_path.is_file(), "missing launch script for {}", paradigm.as_str());
        assert!(!fs::read_to_string(cfg_path).unwrap().trim().is_empty());
        assert!(!fs::read_to_string(script_path).unwrap().trim().is_empty());

        // Check paradigm-specific schema highlights
        match paradigm {
            FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => {
                assert!(
                    train_rows.iter().any(|r| r["mined"] == json!(true)),
                    "expected at least one mined multi-answer pair for {}",
                    paradigm.as_str()
                );
                for r in &train_rows {
                    assert_ne!(r["chosen"].as_str(), r["rejected"].as_str());
                }
            }
            FinetuneParadigm::ToolCalling => {
                assert!(train_rows[0]["tools"].as_array().is_some_and(|a| !a.is_empty()));
                assert!(train_rows[0]["messages"].as_array().is_some_and(|a| !a.is_empty()));
            }
            FinetuneParadigm::Embeddings => {
                for r in &train_rows {
                    assert_ne!(r["positive"].as_str(), r["negative"].as_str());
                    assert_ne!(r["session"].as_str(), r["negative_session"].as_str());
                }
            }
            _ => {}
        }
    }

    // --- Step 4: postprocess::run_postprocess (strict validation on SFT ChatML, DPO, GRPO) ---
    for paradigm in [
        FinetuneParadigm::SftChatml,
        FinetuneParadigm::Dpo,
        FinetuneParadigm::Grpo,
    ] {
        let pp_cfg = PostprocessConfig {
            paradigm,
            repair_invalid: false,
            dedup_post_export: true,
            ..PostprocessConfig::default()
        };
        let pp_report = run_postprocess(&paths, None, &pp_cfg).unwrap();
        assert!(
            pp_report.input_rows > 0,
            "expected input rows for {}",
            paradigm.as_str()
        );
        assert_eq!(
            pp_report.valid_rows,
            pp_report.input_rows,
            "strict validation dropped/deduped rows for {}: {:?}",
            paradigm.as_str(),
            pp_report.errors_sample
        );
        assert_eq!(pp_report.dropped_rows, 0);
        assert!(pp_report.errors_sample.is_empty());
        assert!(Path::new(&pp_report.output_path).is_file());
    }

    // --- Step 5: postprocess::eval::evaluate_outputs (Thai + English base vs tuned) ---
    let eval_samples = vec![
        EvalSample {
            prompt: "สรุปข้อดีของการใช้ QLoRA 4-bit บนการ์ดจอ RTX 4090".to_string(),
            reference: "การใช้ QLoRA 4-bit ช่วยลดการใช้หน่วยความจำ VRAM และฝึกโมเดลภาษาไทยได้รวดเร็ว".to_string(),
            base_output: "ขออภัย ไม่สามารถให้คำตอบเกี่ยวกับการตั้งค่านี้ได้".to_string(),
            tuned_output: "การใช้ QLoRA 4-bit ช่วยลดการใช้หน่วยความจำ VRAM และฝึกโมเดลภาษาไทยได้รวดเร็วมาก".to_string(),
        },
        EvalSample {
            prompt: "Explain why session-level splitting prevents evaluation leakage.".to_string(),
            reference: "Session-level splitting keeps every turn from one conversation in a single split so evaluation metrics stay honest.".to_string(),
            base_output: "Splitting data randomly is usually fine for any dataset.".to_string(),
            tuned_output: "Session-level splitting keeps every turn from one conversation in a single split so evaluation metrics stay honest.".to_string(),
        },
        EvalSample {
            prompt: "Return health status JSON.".to_string(),
            reference: r#"{"status": "healthy", "leakage": false}"#.to_string(),
            base_output: "I'm sorry, I cannot provide structured output.".to_string(),
            tuned_output: "```json\n{\"status\": \"healthy\", \"leakage\": false}\n```".to_string(),
        },
    ];
    let eval_report = evaluate_outputs(&paths, &eval_samples).unwrap();
    assert_eq!(eval_report.total, 3);
    assert!(
        eval_report.f1_tuned > eval_report.f1_base,
        "expected tuned F1 ({}) > base F1 ({})",
        eval_report.f1_tuned,
        eval_report.f1_base
    );
    assert!(
        eval_report.rouge_l_tuned > eval_report.rouge_l_base,
        "expected tuned ROUGE-L ({}) > base ROUGE-L ({})",
        eval_report.rouge_l_tuned,
        eval_report.rouge_l_base
    );
    assert!(eval_report.json_valid_rate_tuned > eval_report.json_valid_rate_base);
    assert!(eval_report.refusal_rate_tuned < eval_report.refusal_rate_base);
    assert!(eval_report.per_sample_diffs.iter().all(|d| d.improved));
    assert!(paths.evals.join("latest_eval.json").is_file());

    // --- Step 6: postprocess::modelcard::generate_model_card ---
    let card = generate_model_card(
        "panyaforge/typhoon-thai-en-qlora",
        "scb10x/typhoon2.1-gemma3-4b",
        FinetuneParadigm::SftChatml,
        FinetuneMethod::Qlora,
        prep_report.output_records,
        &["th".to_string(), "en".to_string()],
        Some(&eval_report),
    );
    assert!(card.starts_with("---\n"), "model card must start with YAML frontmatter");
    let frontmatter_end = card[4..]
        .find("\n---\n")
        .expect("model card must have closing YAML frontmatter delimiter");
    let frontmatter = &card[4..4 + frontmatter_end];
    assert!(frontmatter.contains("base_model: scb10x/typhoon2.1-gemma3-4b"));
    assert!(frontmatter.contains("library_name: peft"));
    assert!(frontmatter.contains("pipeline_tag: text-generation"));
    assert!(frontmatter.contains("language:\n  - th\n  - en"));
    assert!(frontmatter.contains("tags:\n  - panyaforge"));

    // Multi-engine serving snippets + eval delta table
    assert!(card.contains("vllm serve scb10x/typhoon2.1-gemma3-4b"));
    assert!(card.contains("python3 -m sglang.launch_server"));
    assert!(card.contains("trtllm-serve serve panyaforge/typhoon-thai-en-qlora"));
    assert!(card.contains("mlx_lm.generate"));
    assert!(card.contains("| Token F1 |"));
    assert!(card.contains("| ROUGE-L |"));
}

#[test]
fn test_ocr_and_asr_strict_test_holdout_through_export() {
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    // --- 1. Seed OCR dataset with overlapping train/val/test image paths ---
    let ocr_dir = tmp.path().join("thai_ocr_dataset");
    for rel in [
        "images/train_only.png",
        "images/val_only.png",
        "images/overlap_train_test.png",
        "images/overlap_val_test.png",
        "images/test_only.png",
    ] {
        let p = ocr_dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, b"fake-png-bytes").unwrap();
    }

    write_jsonl_rows(
        &ocr_dir.join("train_manifest.jsonl"),
        &[
            json!({"image": "images/train_only.png", "text": "ใบเสร็จรับเงิน เลขที่ 001"}),
            json!({"image": "images/overlap_train_test.png", "text": "เอกสารลับชุดทดสอบห้ามรั่ว"}),
        ],
    );
    write_jsonl_rows(
        &ocr_dir.join("val/val_manifest.jsonl"),
        &[
            json!({"image": "../images/val_only.png", "text": "เอกสารตรวจสอบชุด validation"}),
            json!({"image": "../images/overlap_val_test.png", "text": "เอกสารซ้ำระหว่าง val และ test"}),
        ],
    );
    write_jsonl_rows(
        &ocr_dir.join("eval/test_set/manifest.jsonl"),
        &[
            json!({"image": "../../images/overlap_train_test.png", "text": "เอกสารลับชุดทดสอบห้ามรั่ว"}),
            json!({"image": "../../images/overlap_val_test.png", "text": "เอกสารซ้ำระหว่าง val และ test"}),
            json!({"image": "../../images/test_only.png", "text": "เอกสารทดสอบเฉพาะชุด test"}),
        ],
    );

    let ocr_stats = add_ocr(&paths, &ocr_dir).unwrap();
    assert_eq!(ocr_stats.total_indexed, 5);
    assert_eq!(ocr_stats.train_count, 1);
    assert_eq!(ocr_stats.val_count, 1);
    assert_eq!(ocr_stats.test_count, 3);
    assert_eq!(load_all_ocr(&paths).len(), 5);

    // --- 2. Seed ASR dataset with overlapping train/val/test audio paths + sidecar test ---
    let asr_dir = tmp.path().join("thai_asr_dataset");
    for rel in [
        "audio/train_clip.wav",
        "audio/val_clip.flac",
        "audio/overlap_train_test.mp3",
        "audio/overlap_val_test.m4a",
        "eval/test_sidecar/test_only.ogg",
    ] {
        let p = asr_dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, b"fake-audio-bytes").unwrap();
    }
    fs::write(
        asr_dir.join("eval/test_sidecar/test_only.txt"),
        "เสียงทดสอบเฉพาะชุด test เท่านั้น",
    )
    .unwrap();

    write_jsonl_rows(
        &asr_dir.join("train_manifest.jsonl"),
        &[
            json!({"audio": "audio/train_clip.wav", "text": "สวัสดีครับชุดฝึกสอน", "duration_sec": 3.1, "lang": "th"}),
            json!({"audio": "audio/overlap_train_test.mp3", "text": "คลิปเสียงซ้ำต้องอยู่ชุด test", "duration_sec": 4.4, "lang": "th"}),
        ],
    );
    write_jsonl_rows(
        &asr_dir.join("val/val_manifest.jsonl"),
        &[
            json!({"audio": "../audio/val_clip.flac", "text": "คลิปเสียงชุด validation", "duration_sec": 2.8, "lang": "th"}),
            json!({"audio": "../audio/overlap_val_test.m4a", "text": "คลิปซ้ำระหว่าง val และ test", "duration_sec": 5.0, "lang": "th"}),
        ],
    );
    write_jsonl_rows(
        &asr_dir.join("eval/test/manifest.jsonl"),
        &[
            json!({"audio": "../../audio/overlap_train_test.mp3", "text": "คลิปเสียงซ้ำต้องอยู่ชุด test"}),
            json!({"audio": "../../audio/overlap_val_test.m4a", "text": "คลิปซ้ำระหว่าง val และ test"}),
        ],
    );

    let asr_stats = add_asr(&paths, &asr_dir).unwrap();
    assert_eq!(asr_stats.total_indexed, 5);
    assert_eq!(asr_stats.train_count, 1);
    assert_eq!(asr_stats.val_count, 1);
    assert_eq!(asr_stats.test_count, 3);
    assert_eq!(load_all_asr(&paths).len(), 5);

    // --- 3. Export VisionOcr and assert ZERO test items appear in train.jsonl (or val.jsonl) ---
    let ocr_export = export_dataset(
        &paths,
        &FinetuneConfig {
            paradigm: FinetuneParadigm::VisionOcr,
            backend: FinetuneBackend::Trl,
            method: FinetuneMethod::Qlora,
            base_model: "scb10x/typhoon-ocr-7b".to_string(),
            ..FinetuneConfig::default()
        },
    )
    .unwrap();
    assert_eq!(ocr_export.train_count, 1);
    assert_eq!(ocr_export.val_count, 1);
    assert_eq!(ocr_export.test_count, 3);

    let ocr_train_rows = read_jsonl_values(Path::new(&ocr_export.train_path));
    let ocr_val_rows = read_jsonl_values(Path::new(&ocr_export.val_path));
    let ocr_test_rows = read_jsonl_values(Path::new(&ocr_export.test_path));

    let ocr_train_imgs: HashSet<String> = ocr_train_rows
        .iter()
        .map(|r| r["images"][0].as_str().unwrap().to_string())
        .collect();
    let ocr_val_imgs: HashSet<String> = ocr_val_rows
        .iter()
        .map(|r| r["images"][0].as_str().unwrap().to_string())
        .collect();
    let ocr_test_imgs: HashSet<String> = ocr_test_rows
        .iter()
        .map(|r| r["images"][0].as_str().unwrap().to_string())
        .collect();

    assert_eq!(ocr_test_imgs.len(), 3);
    assert!(
        ocr_train_imgs.is_disjoint(&ocr_test_imgs),
        "OCR test holdout leaked into train.jsonl!"
    );
    assert!(
        ocr_val_imgs.is_disjoint(&ocr_test_imgs),
        "OCR test holdout leaked into val.jsonl!"
    );
    let ocr_train_raw = fs::read_to_string(&ocr_export.train_path).unwrap();
    assert!(!ocr_train_raw.contains("overlap_train_test.png"));
    assert!(!ocr_train_raw.contains("overlap_val_test.png"));
    assert!(!ocr_train_raw.contains("test_only.png"));
    assert!(ocr_train_raw.contains("train_only.png"));

    // --- 4. Export SpeechAsr and assert ZERO test items appear in train.jsonl (or val.jsonl) ---
    let asr_export = export_dataset(
        &paths,
        &FinetuneConfig {
            paradigm: FinetuneParadigm::SpeechAsr,
            backend: FinetuneBackend::Trl,
            method: FinetuneMethod::Lora,
            base_model: "scb10x/typhoon-asr-realtime".to_string(),
            ..FinetuneConfig::default()
        },
    )
    .unwrap();
    assert_eq!(asr_export.train_count, 1);
    assert_eq!(asr_export.val_count, 1);
    assert_eq!(asr_export.test_count, 3);

    let asr_train_rows = read_jsonl_values(Path::new(&asr_export.train_path));
    let asr_val_rows = read_jsonl_values(Path::new(&asr_export.val_path));
    let asr_test_rows = read_jsonl_values(Path::new(&asr_export.test_path));

    let asr_train_audio: HashSet<String> = asr_train_rows
        .iter()
        .map(|r| r["audio"].as_str().unwrap().to_string())
        .collect();
    let asr_val_audio: HashSet<String> = asr_val_rows
        .iter()
        .map(|r| r["audio"].as_str().unwrap().to_string())
        .collect();
    let asr_test_audio: HashSet<String> = asr_test_rows
        .iter()
        .map(|r| r["audio"].as_str().unwrap().to_string())
        .collect();

    assert_eq!(asr_test_audio.len(), 3);
    assert!(
        asr_train_audio.is_disjoint(&asr_test_audio),
        "ASR test holdout leaked into train.jsonl!"
    );
    assert!(
        asr_val_audio.is_disjoint(&asr_test_audio),
        "ASR test holdout leaked into val.jsonl!"
    );
    let asr_train_raw = fs::read_to_string(&asr_export.train_path).unwrap();
    assert!(!asr_train_raw.contains("overlap_train_test.mp3"));
    assert!(!asr_train_raw.contains("overlap_val_test.m4a"));
    assert!(!asr_train_raw.contains("test_only.ogg"));
    assert!(asr_train_raw.contains("train_clip.wav"));

    // --- 5. Strict postprocess validation on both multimodal exports ---
    for paradigm in [FinetuneParadigm::VisionOcr, FinetuneParadigm::SpeechAsr] {
        let report = run_postprocess(
            &paths,
            None,
            &PostprocessConfig {
                paradigm,
                repair_invalid: false,
                ..PostprocessConfig::default()
            },
        )
        .unwrap();
        assert_eq!(report.input_rows, 1);
        assert_eq!(report.valid_rows, 1);
        assert_eq!(report.dropped_rows, 0);
    }
}

#[test]
fn test_empty_store_resilience() {
    let tmp = tempdir().unwrap();
    let empty_home = tmp.path().join("empty_home");
    fs::create_dir_all(&empty_home).unwrap();
    let paths = StorePaths::from_root(tmp.path().join("empty_store"));

    // 1. collect_all on empty home & store
    let collect_stats = collect_all(&paths, Some(&empty_home)).unwrap();
    assert!(!collect_stats.is_empty());
    for st in &collect_stats {
        assert_eq!(st.sessions_found, 0);
        assert_eq!(st.sessions_updated, 0);
        assert_eq!(st.messages_written, 0);
    }

    // 2. compute_profile & recommendations on empty store
    let profile = compute_profile(&paths).unwrap();
    assert_eq!(profile.total_sessions, 0);
    assert_eq!(profile.total_messages, 0);
    assert_eq!(profile.total_pairs, 0);
    assert_eq!(profile.ocr_pairs, 0);
    assert_eq!(profile.asr_pairs, 0);
    let recs = build_recommendations(&profile);
    assert_eq!(recs.len(), 11);
    assert!(recs.iter().all(|r| r.status == "missing"));
    assert!(recs
        .iter()
        .any(|r| r.id == "tool_calling" && r.paradigm == "tool_calling"));

    // 3. search_store on empty store
    let hits = search_store(&paths, "rust ภาษาไทย", None, 20).unwrap();
    assert!(hits.is_empty());

    // 4. run_preprocess on empty store -> zero NaNs, zero records
    let prep = run_preprocess(&paths, &PreprocessConfig::default()).unwrap();
    assert_eq!(prep.input_records, 0);
    assert_eq!(prep.output_records, 0);
    assert!(!prep.avg_quality.is_nan() && prep.avg_quality.is_finite());
    assert!(!prep.avg_tokens.is_nan() && prep.avg_tokens.is_finite());
    assert_eq!(prep.avg_quality, 0.0);
    assert_eq!(prep.avg_tokens, 0.0);

    // 5. export_all_paradigms on empty store -> all 15 succeed cleanly with 0 rows
    let exports = export_all_paradigms(&paths, &FinetuneConfig::default()).unwrap();
    assert_eq!(exports.len(), FinetuneParadigm::all().len());
    for res in &exports {
        assert_eq!(res.train_count, 0);
        assert_eq!(res.val_count, 0);
        assert_eq!(res.test_count, 0);
    }

    // 6. evaluate_outputs on empty sample list -> zero NaNs
    let eval = evaluate_outputs(&paths, &[]).unwrap();
    assert_eq!(eval.total, 0);
    for metric in [
        eval.exact_match_base,
        eval.exact_match_tuned,
        eval.f1_base,
        eval.f1_tuned,
        eval.rouge_l_base,
        eval.rouge_l_tuned,
        eval.json_valid_rate_base,
        eval.json_valid_rate_tuned,
        eval.refusal_rate_base,
        eval.refusal_rate_tuned,
    ] {
        assert!(!metric.is_nan() && metric.is_finite());
        assert_eq!(metric, 0.0);
    }

    // 7. list_local_models on empty store -> never panics and has 0 panyaforge-managed models
    let models = list_local_models(&paths);
    assert!(
        models.iter().all(|m| m.source != "panyaforge"),
        "fresh empty store should contain no panyaforge-managed models"
    );
}

#[test]
fn test_mcp_roundtrip_rust() {
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("mcp_store"));
    paths.ensure_dirs().unwrap();

    let mut opened_once = false;
    let mut show_calls: Vec<bool> = Vec::new();
    let mut on_show = |open_browser: bool| -> anyhow::Result<String> {
        show_calls.push(open_browser);
        Ok(format!("panyaforge page: {}", paths.index_html.display()))
    };

    // 1. initialize
    let init_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-06-18" }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("initialize must return a JSON-RPC reply");
    assert_eq!(init_res["jsonrpc"], "2.0");
    assert_eq!(init_res["id"], 1);
    assert_eq!(init_res["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init_res["result"]["serverInfo"]["name"], "panyaforge");

    // Notification without id must return None
    assert!(mcp::handle_request(
        &paths,
        &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        &mut opened_once,
        &mut on_show,
    )
    .is_none());

    // 2. tools/list
    let list_res = mcp::handle_request(
        &paths,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("tools/list must return a reply");
    let tool_names: HashSet<&str> = list_res["result"]["tools"]
        .as_array()
        .expect("tools must be an array")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for required_tool in [
        "panyaforge_log",
        "factory_log",
        "panyaforge_search",
        "factory_search",
        "panyaforge_show",
        "factory_show",
        "panyaforge_status",
        "panyaforge_preprocess",
        "panyaforge_export",
        "panyaforge_deploy_plan",
    ] {
        assert!(
            tool_names.contains(required_tool),
            "tools/list missing expected tool '{required_tool}'"
        );
    }

    // 3. factory_log with hostile traversal source & secrets
    let secret_sk = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
    let secret_hf = concat!("hf", "_abcdefghijklmnopqrstuvwxyz1234");
    let log_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "factory_log",
                "arguments": {
                    "source": "../../Grok",
                    "prompt": "Explain how needle_panyaforge_token indexing speeds up Thai and English retrieval?",
                    "response": format!("Parallel needle_panyaforge_token scanning accelerates local search. Never store {secret_sk} or {secret_hf} in plaintext logs."),
                    "model": "grok-3"
                }
            }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("factory_log must return a reply");
    assert!(log_res.get("error").is_none(), "unexpected error: {log_res}");
    let log_text = log_res["result"]["content"][0]["text"].as_str().unwrap();
    assert!(log_text.contains("logged 2 messages"));

    // Verify traversal was blocked and zero .jsonl files escaped paths.root
    let escaped_jsonl: Vec<_> = WalkDir::new(tmp.path())
        .into_iter()
        .filter_map(Result::ok)
        .map(|e| e.into_path())
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|e| e.to_str()) == Some("jsonl")
                && !p.starts_with(&paths.root)
        })
        .collect();
    assert!(
        escaped_jsonl.is_empty(),
        "path traversal escaped store root: {escaped_jsonl:?}"
    );

    let grok_dir = paths.sessions.join("grok");
    assert!(grok_dir.is_dir(), "sanitized grok session dir must exist");
    let grok_files: Vec<_> = fs::read_dir(&grok_dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    assert_eq!(grok_files.len(), 1);
    let grok_raw = fs::read_to_string(&grok_files[0]).unwrap();
    assert!(grok_raw.contains("[REDACTED]"));
    assert!(!grok_raw.contains(secret_sk));
    assert!(!grok_raw.contains(secret_hf));

    // Invalid params (-32602) and unknown method (-32601)
    let bad_log = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 31,
            "method": "tools/call",
            "params": { "name": "factory_log", "arguments": {} }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .unwrap();
    assert_eq!(bad_log["error"]["code"], -32602);

    let bad_method = mcp::handle_request(
        &paths,
        &json!({ "jsonrpc": "2.0", "id": 32, "method": "nope/unknown" }),
        &mut opened_once,
        &mut on_show,
    )
    .unwrap();
    assert_eq!(bad_method["error"]["code"], -32601);

    // 4. factory_search
    let search_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "factory_search",
                "arguments": { "query": "NEEDLE_PANYAFORGE_TOKEN" }
            }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("factory_search must return a reply");
    assert!(search_res.get("error").is_none());
    let search_text = search_res["result"]["content"][0]["text"].as_str().unwrap();
    assert!(search_text.contains("needle_panyaforge_token"));
    assert!(search_text.contains("grok"));
    assert!(!search_text.contains(secret_sk));
    assert!(!search_text.contains(secret_hf));

    // 5. panyaforge_status
    let status_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "panyaforge_status", "arguments": {} }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("panyaforge_status must return a reply");
    assert!(status_res.get("error").is_none());
    let status_json: Value =
        serde_json::from_str(status_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(status_json["app"]["name"], "PanyaForge");
    assert!(status_json["store"]["total_sessions"].as_u64().unwrap() >= 1);
    assert!(status_json["store"]["total_messages"].as_u64().unwrap() >= 2);
    assert_eq!(status_json["total_recommendations"].as_u64().unwrap(), 11);
    assert!(status_json["hardware"]["cpu_cores"].as_u64().unwrap() >= 1);

    // 6. panyaforge_preprocess
    let prep_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_preprocess",
                "arguments": { "normalize_thai": true, "scrub_pii": true }
            }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("panyaforge_preprocess must return a reply");
    assert!(prep_res.get("error").is_none(), "preprocess error: {prep_res}");
    let prep_report: PreprocessReport =
        serde_json::from_str(prep_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(prep_report.input_records >= 1);
    assert!(prep_report.output_records >= 1);
    assert!(paths.processed.join("train.jsonl").is_file());

    // 7. panyaforge_export
    let export_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_export",
                "arguments": {
                    "paradigm": "sft_chatml",
                    "backend": "mlx",
                    "method": "qlora",
                    "base_model": "mlx-community/Qwen2.5-7B-Instruct-4bit"
                }
            }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("panyaforge_export must return a reply");
    assert!(export_res.get("error").is_none(), "export error: {export_res}");
    let export_data: FinetuneExportResult =
        serde_json::from_str(export_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(export_data.paradigm, "sft_chatml");
    assert_eq!(export_data.backend, "mlx");
    assert_eq!(export_data.method, "qlora");
    assert!(export_data.train_count >= 1);
    assert!(Path::new(&export_data.train_path).is_file());
    assert!(Path::new(&export_data.config_path).is_file());

    // 8. panyaforge_deploy_plan
    let deploy_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_deploy_plan",
                "arguments": {
                    "engine": "vllm",
                    "model_path": "scb10x/typhoon2.1-gemma3-4b",
                    "gpu_profile": "rtx_4090_24g",
                    "save_files": true
                }
            }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("panyaforge_deploy_plan must return a reply");
    assert!(deploy_res.get("error").is_none(), "deploy error: {deploy_res}");
    let plan: DeployArtifactPlan =
        serde_json::from_str(deploy_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(plan.engine, "vllm");
    assert!(plan.serve_command.contains("vllm"));
    assert!(plan.estimated_vram_gb.is_finite() && plan.estimated_vram_gb > 0.0);
    assert!(plan.openai_endpoint.contains("/v1"));
    assert!(!plan.config_files.is_empty());
    let saved_dir = plan.saved_dir.expect("save_files=true must populate saved_dir");
    assert!(Path::new(&saved_dir).is_dir());
    assert!(Path::new(&saved_dir).starts_with(&paths.deployments));
    assert!(!show_calls.is_empty());
}

#[test]
fn test_csv_tsv_and_dpo_import_to_mined_dpo_export() {
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("import_dpo_store"));
    paths.ensure_dirs().unwrap();

    // 1. Import Thai CSV with UTF-8 BOM, quoted commas, escaped quotes, and embedded newlines.
    let csv_path = tmp.path().join("thai_qa.csv");
    let csv_content = concat!(
        "\u{FEFF}\"id\",\"Prompt\",\"Response\"\r\n",
        "\"csv-th-1\",\"ช่วยสรุปเรื่อง Rust, ownership, และ \"\"borrowing\"\" หน่อย\",\"ข้อ 1: ทุกค่ามีเจ้าของชัดเจน\nข้อ 2: ยืมค่าได้โดยไม่คัดลอก, ปลอดภัยตอนคอมไพล์\"\r\n",
        "\"csv-th-2\",\"วิธีประหยัด VRAM บนการ์ดจอ 24GB\",\"ใช้ QLoRA 4-bit NF4 ร่วมกับ gradient checkpointing และ LoRA rank 16\"\r\n",
    );
    fs::write(&csv_path, csv_content).unwrap();

    let csv_stats = import_export(&paths, &csv_path).unwrap();
    assert_eq!(csv_stats.format_detected, "imported-csv");
    assert_eq!(csv_stats.imported_conversations, 2);
    assert_eq!(csv_stats.messages_written, 4);

    let csv_records = read_jsonl_records(&paths.sessions.join("imported-csv").join("csv-th-1.jsonl"));
    assert_eq!(csv_records.len(), 2);
    assert_eq!(
        csv_records[0].text,
        "ช่วยสรุปเรื่อง Rust, ownership, และ \"borrowing\" หน่อย"
    );
    assert_eq!(
        csv_records[1].text,
        "ข้อ 1: ทุกค่ามีเจ้าของชัดเจน\nข้อ 2: ยืมค่าได้โดยไม่คัดลอก, ปลอดภัยตอนคอมไพล์"
    );

    // 2. Import TSV file with Thai text, embedded tab/newline, and optional model column.
    let tsv_path = tmp.path().join("qa_pairs.tsv");
    let tsv_content = concat!(
        "\u{FEFF}id\tquestion\tanswer\tmodel\n",
        "tsv-th-1\t\"คำถามเรื่องการแบ่งข้อมูล\tแบบมีแท็บ\nและขึ้นบรรทัดใหม่\"\t\"แบ่งชุดข้อมูลที่ระดับ session เสมอ\nเพื่อกันข้อมูลรั่วไหลข้ามชุด\"\ttyphoon-2.1\n",
        "tsv-en-2\tWhat does \"ROUGE-L\" measure?\tLongest common subsequence overlap between prediction and reference.\t\n",
    );
    fs::write(&tsv_path, tsv_content).unwrap();

    let tsv_stats = import_export(&paths, &tsv_path).unwrap();
    assert_eq!(tsv_stats.format_detected, "imported-tsv");
    assert_eq!(tsv_stats.imported_conversations, 2);
    assert_eq!(tsv_stats.messages_written, 4);

    let tsv_records = read_jsonl_records(&paths.sessions.join("imported-tsv").join("tsv-th-1.jsonl"));
    assert_eq!(tsv_records.len(), 2);
    assert_eq!(
        tsv_records[0].text,
        "คำถามเรื่องการแบ่งข้อมูล\tแบบมีแท็บ\nและขึ้นบรรทัดใหม่"
    );
    assert_eq!(
        tsv_records[1].text,
        "แบ่งชุดข้อมูลที่ระดับ session เสมอ\nเพื่อกันข้อมูลรั่วไหลข้ามชุด"
    );
    assert_eq!(tsv_records[1].model.as_deref(), Some("typhoon-2.1"));

    // 3. Import DPO preference JSONL (`imported-dpo`) with deterministic train-split session IDs.
    //    Include a pair whose chosen answer is intentionally shorter than rejected to prove
    //    explicit `(chosen, rejected)` order is preserved without heuristic re-ranking/flipping.
    let split_cfg = PreprocessConfig::default();
    let dpo_th_sid = find_session_id_for_split("dpo-th", &split_cfg, "train");
    let dpo_short_sid = find_session_id_for_split("dpo-short", &split_cfg, "train");

    let th_prompt = "วิธีป้องกัน data leakage ระหว่างชุด train กับ test ในงาน fine-tune?";
    let th_chosen = "แบ่ง split ที่ระดับ session ด้วย hash seed คงที่เพื่อให้ทุกเทิร์นของบทสนทนาเดียวกันอยู่ชุดเดียว";
    let th_rejected = "สุ่มสลับทีละบรรทัดแล้วตัดแบ่งได้เลยไม่ต้องสนใจ session";

    let short_prompt = "What is the exact HTTP status code for Accepted?";
    let short_chosen = "202 Accepted.";
    let short_rejected = "HTTP responses use many different status codes across informational, success, redirection, and error families, so servers usually return 200 OK or 404 Not Found depending on routing configuration and middleware behavior.";

    let dpo_path = tmp.path().join("preferences.jsonl");
    let dpo_content = format!(
        "\u{FEFF}{}\n{}\n",
        json!({
            "id": dpo_th_sid,
            "prompt": th_prompt,
            "chosen": th_chosen,
            "rejected": th_rejected
        }),
        json!({
            "id": dpo_short_sid,
            "prompt": short_prompt,
            "chosen": short_chosen,
            "rejected": short_rejected
        }),
    );
    fs::write(&dpo_path, dpo_content).unwrap();

    let dpo_stats = import_export(&paths, &dpo_path).unwrap();
    assert_eq!(dpo_stats.format_detected, "imported-dpo");
    assert_eq!(dpo_stats.imported_conversations, 2);
    assert_eq!(dpo_stats.messages_written, 8);

    // 4. Export FinetuneParadigm::Dpo and verify both imported DPO pairs are preserved as real
    //    mined rows (`"mined": true`) with exact chosen/rejected order.
    let dpo_export = export_dataset(
        &paths,
        &FinetuneConfig {
            paradigm: FinetuneParadigm::Dpo,
            backend: FinetuneBackend::Trl,
            method: FinetuneMethod::Qlora,
            base_model: "scb10x/typhoon2.1-gemma3-4b".to_string(),
            ..FinetuneConfig::default()
        },
    )
    .unwrap();
    assert!(
        dpo_export.train_count >= 2,
        "expected >= 2 DPO train rows, got {}",
        dpo_export.train_count
    );

    let train_rows = read_jsonl_values(Path::new(&dpo_export.train_path));
    assert_eq!(train_rows.len(), dpo_export.train_count);

    let th_row = train_rows
        .iter()
        .find(|r| r["prompt"].as_str() == Some(th_prompt))
        .expect("exported DPO train.jsonl missing imported Thai DPO pair");
    assert_eq!(th_row["mined"], json!(true));
    assert_eq!(th_row["source"], "imported-dpo");
    assert_eq!(th_row["chosen"], th_chosen);
    assert_eq!(th_row["rejected"], th_rejected);
    assert!(th_row.get("synthetic_rejected").is_none());

    let short_row = train_rows
        .iter()
        .find(|r| r["prompt"].as_str() == Some(short_prompt))
        .expect("exported DPO train.jsonl missing short-chosen imported DPO pair");
    assert_eq!(short_row["mined"], json!(true));
    assert_eq!(short_row["source"], "imported-dpo");
    assert_eq!(short_row["chosen"], short_chosen);
    assert_eq!(short_row["rejected"], short_rejected);
    assert!(short_row.get("synthetic_rejected").is_none());
}

#[test]
fn test_thai_visual_equivalence_eval_and_expanded_secret_redaction() {
    let tmp = tempdir().unwrap();
    let fake_home = tmp.path().join("fake_home");
    let paths = StorePaths::from_root(tmp.path().join("secret_eval_store"));
    paths.ensure_dirs().unwrap();

    // 1. Seed transcript mixing Postgres URL password, Stripe, NPM, PyPI, and Telegram tokens
    //    with Thai prose, collect it, and verify redaction preserves host/username/Thai text.
    let db_password = "SuperSecret99";
    let pg_url = format!("postgres://admin:{db_password}@db.local:5432/app");
    let stripe_key = concat!("sk_", "live_AbCdEfGh1234567890");
    let npm_token = concat!("npm", "_0123456789abcdefghijABCDEFGHIJ123456");
    let pypi_token = concat!("pypi", "-AgEIcHlwaS5vcmcCJDEyMzQ1Njc4LTkwYWIt");
    let telegram_token = concat!("123456789", ":AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsawZ");

    let transcript_path = fake_home
        .join(".claude/projects/secrets")
        .join("thai-secrets-session.jsonl");
    write_jsonl_rows(
        &transcript_path,
        &[
            json!({
                "type": "user",
                "timestamp": "2026-12-26T05:00:00Z",
                "cwd": "/work/panyaforge",
                "message": {
                    "role": "user",
                    "content": format!(
                        "ช่วยตรวจการเชื่อมต่อฐานข้อมูล {pg_url} และคีย์ชำระเงิน Stripe {stripe_key} หน่อยครับ"
                    )
                }
            }),
            json!({
                "type": "assistant",
                "timestamp": "2026-12-26T05:00:03Z",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": format!(
                        "ตรวจสอบเรียบร้อยครับ โปรดเก็บโทเค็น {npm_token} กับ {pypi_token} และบอทเทเลแกรม {telegram_token} เป็นความลับเสมอ"
                    )
                }
            }),
        ],
    );

    let collect_stats = collect_all(&paths, Some(&fake_home)).unwrap();
    let claude_stats = collect_stats
        .iter()
        .find(|s| s.source == "claude-code")
        .expect("expected claude-code collect stats");
    assert_eq!(claude_stats.sessions_found, 1);
    assert_eq!(claude_stats.messages_written, 2);

    let collected_files = list_session_files(&paths);
    assert_eq!(collected_files.len(), 1);
    let collected_raw = fs::read_to_string(&collected_files[0]).unwrap();
    for secret in [db_password, stripe_key, npm_token, pypi_token, telegram_token] {
        assert!(
            !collected_raw.contains(secret),
            "secret leaked into collected store: {secret}"
        );
    }

    let records = read_jsonl_records(&collected_files[0]);
    assert_eq!(records.len(), 2);
    assert_eq!(
        records[0].text,
        "ช่วยตรวจการเชื่อมต่อฐานข้อมูล postgres://admin:[REDACTED]@db.local:5432/app และคีย์ชำระเงิน Stripe [REDACTED] หน่อยครับ"
    );
    assert_eq!(
        records[1].text,
        "ตรวจสอบเรียบร้อยครับ โปรดเก็บโทเค็น [REDACTED] กับ [REDACTED] และบอทเทเลแกรม [REDACTED] เป็นความลับเสมอ"
    );

    // 2. Evaluate visually equivalent Thai outputs (เเ vs แ, broken tone order vs canonical น้ำ/กี่,
    //    and zero-width clutter) via evaluate_outputs and assert exact_match_tuned == 1.0 and f1_tuned == 1.0.
    let eval_samples = vec![
        EvalSample {
            prompt: "สรุปแผนการจัดการน้ำในกรุงเทพฯ".to_string(),
            reference: "แผนการจัดการน้ำแม่นยำมาก".to_string(),
            base_output: "ขออภัย ไม่สามารถให้ข้อมูลได้".to_string(),
            tuned_output: "\u{0E40}\u{0E40}ผนการจัดการน\u{0E33}\u{0E49}\u{0E40}\u{0E40}ม่นยำมาก"
                .to_string(),
        },
        EvalSample {
            prompt: "ตรวจสอบคุณภาพน้ำประปากี่รอบ".to_string(),
            reference: "คุณภาพน้ำประปาและแผนตรวจสอบกี่รอบ".to_string(),
            base_output: "ไม่มีข้อมูลในระบบ".to_string(),
            tuned_output:
                "\u{FEFF}คุณภาพน\u{0E33}\u{0E49}ประปา\u{0E40}\u{0E40}ละ\u{0E40}\u{0E40}ผนตรวจสอบก\u{0E48}\u{0E35}\u{200B}รอบ"
                    .to_string(),
        },
    ];

    let eval_report = evaluate_outputs(&paths, &eval_samples).unwrap();
    assert_eq!(eval_report.total, 2);
    assert!(
        (eval_report.exact_match_tuned - 1.0).abs() < 1e-12,
        "expected exact_match_tuned == 1.0, got {}",
        eval_report.exact_match_tuned
    );
    assert!(
        (eval_report.f1_tuned - 1.0).abs() < 1e-12,
        "expected f1_tuned == 1.0, got {}",
        eval_report.f1_tuned
    );
    assert!(
        (eval_report.rouge_l_tuned - 1.0).abs() < 1e-12,
        "expected rouge_l_tuned == 1.0, got {}",
        eval_report.rouge_l_tuned
    );
    assert_eq!(eval_report.exact_match_base, 0.0);
    assert!(eval_report.f1_tuned > eval_report.f1_base);
    assert!(eval_report.per_sample_diffs.iter().all(|d| d.improved));
    assert!(paths.evals.join("latest_eval.json").is_file());
}

#[test]
fn test_mcp_hf_catalog_and_local_models_tools() {
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("mcp_hf_store"));
    paths.ensure_dirs().unwrap();

    // Seed two PanyaForge-managed local models: one curated vLLM model (Safetensors) and one custom GGUF model.
    let typhoon_dir = paths.models.join("scb10x--typhoon2.1-gemma3-4b");
    fs::create_dir_all(&typhoon_dir).unwrap();
    let typhoon_cfg = br#"{"model_type": "gemma3"}"#;
    let typhoon_weights = b"fake-safetensors-weights-payload";
    fs::write(typhoon_dir.join("config.json"), typhoon_cfg).unwrap();
    fs::write(typhoon_dir.join("model.safetensors"), typhoon_weights).unwrap();

    let gguf_dir = paths.models.join("local-org--custom-thai-gguf");
    fs::create_dir_all(&gguf_dir).unwrap();
    let gguf_bytes = b"fake-gguf-quantized-weights";
    fs::write(gguf_dir.join("custom-q4_k_m.gguf"), gguf_bytes).unwrap();
    let expected_seeded_bytes =
        (typhoon_cfg.len() + typhoon_weights.len() + gguf_bytes.len()) as u64;

    let mut opened_once = false;
    let mut on_show = |_open_browser: bool| -> anyhow::Result<String> { Ok(String::new()) };

    // 1. tools/list must advertise both new MCP tools.
    let list_res = mcp::handle_request(
        &paths,
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("tools/list must return a reply");
    let tool_names: HashSet<&str> = list_res["result"]["tools"]
        .as_array()
        .expect("tools must be an array")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(tool_names.contains("panyaforge_hf_catalog"));
    assert!(tool_names.contains("panyaforge_local_models"));

    // 2. Call panyaforge_hf_catalog filtered by engine: "vllm".
    let catalog_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_hf_catalog",
                "arguments": { "engine": "vllm" }
            }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("panyaforge_hf_catalog must return a reply");
    assert!(
        catalog_res.get("error").is_none(),
        "unexpected catalog error: {catalog_res}"
    );
    let catalog_json: Value = serde_json::from_str(
        catalog_res["result"]["content"][0]["text"]
            .as_str()
            .expect("catalog result text must be a string"),
    )
    .unwrap();
    assert_eq!(catalog_json["filters"]["engine"], "vllm");
    let catalog_models = catalog_json["models"]
        .as_array()
        .expect("catalog models must be an array");
    assert!(!catalog_models.is_empty(), "vllm catalog must not be empty");
    assert_eq!(
        catalog_json["total"].as_u64().unwrap() as usize,
        catalog_models.len()
    );
    for entry in catalog_models {
        let engines = entry["engines"]
            .as_array()
            .expect("catalog entry must have engines array");
        assert!(
            engines
                .iter()
                .any(|e| e.as_str().is_some_and(|s| s.eq_ignore_ascii_case("vllm"))),
            "catalog entry missing vllm engine: {entry}"
        );
    }
    assert!(
        catalog_models
            .iter()
            .all(|m| m["id"].as_str() != Some("mlx-community/Qwen2.5-7B-Instruct-4bit")),
        "MLX-only model must be filtered out when engine=vllm"
    );

    let typhoon_entry = catalog_models
        .iter()
        .find(|m| m["id"].as_str() == Some("scb10x/typhoon2.1-gemma3-4b"))
        .expect("vllm catalog must include scb10x/typhoon2.1-gemma3-4b");
    assert_eq!(typhoon_entry["downloaded"], json!(true));
    assert_eq!(typhoon_entry["local_source"], "panyaforge");
    assert_eq!(typhoon_entry["local_format"], "Safetensors");
    assert_eq!(
        typhoon_entry["local_size_bytes"].as_u64().unwrap(),
        (typhoon_cfg.len() + typhoon_weights.len()) as u64
    );
    assert!(catalog_json["downloaded_count"].as_u64().unwrap() >= 1);

    // Invalid engine filter should fail with JSON-RPC -32602.
    let bad_engine_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_hf_catalog",
                "arguments": { "engine": "unknown_engine_xyz" }
            }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("invalid engine request must return error reply");
    assert_eq!(bad_engine_res["error"]["code"], -32602);

    // 3. Call panyaforge_local_models and verify seeded PanyaForge models and metadata.
    let local_res = mcp::handle_request(
        &paths,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_local_models",
                "arguments": {}
            }
        }),
        &mut opened_once,
        &mut on_show,
    )
    .expect("panyaforge_local_models must return a reply");
    assert!(
        local_res.get("error").is_none(),
        "unexpected local models error: {local_res}"
    );
    let local_json: Value = serde_json::from_str(
        local_res["result"]["content"][0]["text"]
            .as_str()
            .expect("local models result text must be a string"),
    )
    .unwrap();
    assert_eq!(
        local_json["models_dir"],
        paths.models.display().to_string()
    );
    let local_models = local_json["models"]
        .as_array()
        .expect("local models must be an array");
    assert_eq!(
        local_json["total_models"].as_u64().unwrap() as usize,
        local_models.len()
    );
    assert_eq!(local_json["sources"]["panyaforge"].as_u64(), Some(2));
    assert!(
        local_json["total_size_bytes"].as_u64().unwrap() >= expected_seeded_bytes
    );

    let local_typhoon = local_models
        .iter()
        .find(|m| {
            m["source"].as_str() == Some("panyaforge")
                && m["repo_id"].as_str() == Some("scb10x/typhoon2.1-gemma3-4b")
        })
        .expect("panyaforge_local_models missing seeded Typhoon model");
    assert_eq!(local_typhoon["format"], "Safetensors");
    assert_eq!(local_typhoon["deletable"], json!(true));
    assert_eq!(
        local_typhoon["size_bytes"].as_u64().unwrap(),
        (typhoon_cfg.len() + typhoon_weights.len()) as u64
    );

    let local_gguf = local_models
        .iter()
        .find(|m| {
            m["source"].as_str() == Some("panyaforge")
                && m["repo_id"].as_str() == Some("local-org/custom-thai-gguf")
        })
        .expect("panyaforge_local_models missing seeded GGUF model");
    assert_eq!(local_gguf["format"], "GGUF");
    assert_eq!(local_gguf["deletable"], json!(true));
    assert_eq!(local_gguf["size_bytes"].as_u64().unwrap(), gguf_bytes.len() as u64);
}

#[test]
fn e2e_closed_loop_sessions_to_second_brain_to_finetune_to_modelcard() {
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    let prep_cfg = PreprocessConfig::default();
    let namespace = "panyaforge";

    // Pick deterministic session IDs so train, val, and test splits are all populated.
    let claude_sid = find_session_id_for_split("brain-claude-train", &prep_cfg, "train");
    let codex_sid = find_session_id_for_split("brain-codex-val", &prep_cfg, "val");
    let gemini_sid = find_session_id_for_split("brain-gemini-test", &prep_cfg, "test");

    let write_session_records = |source: &str, session: &str, records: &[MessageRecord]| {
        let rows: Vec<Value> = records
            .iter()
            .map(|r| serde_json::to_value(r).unwrap())
            .collect();
        write_jsonl_rows(
            &paths.sessions.join(source).join(format!("{session}.jsonl")),
            &rows,
        );
    };

    // 1. Seed Thai + English sessions directly into `paths.sessions`.
    write_session_records(
        "claude-code",
        &claude_sid,
        &[
            MessageRecord {
                source: "claude-code".to_string(),
                session: claude_sid.clone(),
                role: "user".to_string(),
                text: "ช่วยอธิบายสถาปัตยกรรม [[PanyaForge]] ที่เชื่อม [[Hybrid RAG]] กับ [[GraphRAG]] สำหรับภาษาไทยและอังกฤษ".to_string(),
                ts: Some("2026-12-26T08:00:00Z".to_string()),
                model: Some("claude-sonnet-4-6".to_string()),
                cwd: Some("/work/panyaforge".to_string()),
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: claude_sid.clone(),
                role: "assistant".to_string(),
                text: "สถาปัตยกรรม [[PanyaForge]] ใช้ [[Rust]] และ [[Axum]] เพื่อจัดเก็บเอกสารและชิ้นส่วนข้อความแบบออฟไลน์ แล้วทำดัชนี [[Hybrid RAG]] ด้วย [[BM25]] ร่วมกับเวกเตอร์ พร้อมสร้างกราฟความรู้ [[GraphRAG]] ที่สรุปกลุ่มชุมชนแบบสองภาษาไทย-อังกฤษ".to_string(),
                ts: Some("2026-12-26T08:00:05Z".to_string()),
                model: Some("claude-sonnet-4-6".to_string()),
                cwd: Some("/work/panyaforge".to_string()),
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: claude_sid.clone(),
                role: "user".to_string(),
                text: "How does PanyaForge bridge Second Brain datasets into QLoRA fine-tuning for Typhoon 2.1?".to_string(),
                ts: Some("2026-12-26T08:01:00Z".to_string()),
                model: Some("claude-sonnet-4-6".to_string()),
                cwd: Some("/work/panyaforge".to_string()),
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: claude_sid.clone(),
                role: "assistant".to_string(),
                text: "[[PanyaForge]] synthesizes grounded RAG SFT, GraphRAG CoT, embedding triplets, DPO pairs, and MCP tool-calling trajectories from local chunks and memories so [[Typhoon 2.1]] can be fine-tuned with [[QLoRA]] 4-bit NF4 and deployed on [[vLLM]].".to_string(),
                ts: Some("2026-12-26T08:01:08Z".to_string()),
                model: Some("claude-sonnet-4-6".to_string()),
                cwd: Some("/work/panyaforge".to_string()),
                tool_calls: Vec::new(),
            },
        ],
    );

    write_session_records(
        "codex",
        &codex_sid,
        &[
            MessageRecord {
                source: "codex".to_string(),
                session: codex_sid.clone(),
                role: "user".to_string(),
                text: "Why should [[PanyaForge]] enforce session-level splits and atomic_write for JSONL stores?".to_string(),
                ts: Some("2026-12-26T09:00:00Z".to_string()),
                model: Some("gpt-5-codex".to_string()),
                cwd: Some("/work/panyaforge".to_string()),
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "codex".to_string(),
                session: codex_sid.clone(),
                role: "assistant".to_string(),
                text: "Session-level splitting guarantees zero conversation leakage between train, val, and test sets, while `atomic_write` prevents truncated JSONL files in [[PanyaForge]] when updating [[Hybrid RAG]] and [[GraphRAG]] stores.".to_string(),
                ts: Some("2026-12-26T09:00:06Z".to_string()),
                model: Some("gpt-5-codex".to_string()),
                cwd: Some("/work/panyaforge".to_string()),
                tool_calls: Vec::new(),
            },
        ],
    );

    write_session_records(
        "gemini",
        &gemini_sid,
        &[
            MessageRecord {
                source: "gemini".to_string(),
                session: gemini_sid.clone(),
                role: "user".to_string(),
                text: "สรุปแนวทางประเมินผล [[Hybrid RAG]] และ [[GraphRAG]] ก่อนนำโมเดลขึ้นใช้งานจริงบน [[vLLM]]".to_string(),
                ts: Some("2026-12-26T10:00:00Z".to_string()),
                model: Some("gemini-2.5-pro".to_string()),
                cwd: Some("/work/panyaforge".to_string()),
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "gemini".to_string(),
                session: gemini_sid.clone(),
                role: "assistant".to_string(),
                text: "ควรวัดค่า MRR และ Faithfulness จากชุดทดสอบที่แยกตาม session พร้อมตรวจสคีมาด้วย postprocess ก่อนสร้าง Model Card และให้บริการโมเดล [[Typhoon 2.1]] ผ่าน [[vLLM]]".to_string(),
                ts: Some("2026-12-26T10:00:07Z".to_string()),
                model: Some("gemini-2.5-pro".to_string()),
                cwd: Some("/work/panyaforge".to_string()),
                tool_calls: Vec::new(),
            },
        ],
    );

    // Remember explicit architectural decisions in the Second Brain.
    let dec_atomic = remember(
        &paths,
        RememberRequest {
            content: "All [[PanyaForge]] JSONL stores (documents, chunks, memories, and exported datasets) must use `atomic_write` and bind local [[Axum]] HTTP servers strictly to `127.0.0.1`.".to_string(),
            title: Some("Atomic JSONL Persistence & Loopback Binding".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some(namespace.to_string()),
            tags: vec!["architecture".to_string(), "rust".to_string(), "security".to_string()],
            source_agent: Some("claude-code".to_string()),
            importance: Some(0.95),
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .unwrap();
    assert!(!dec_atomic.id.is_empty());

    let dec_thai_qlora = remember(
        &paths,
        RememberRequest {
            content: "สำหรับการฝึกโมเดลภาษาไทยบนการ์ดจอ 24GB ให้ใช้ [[QLoRA]] 4-bit NF4 บน [[Typhoon 2.1]] โดยอ้างอิงบริบทจาก [[Hybrid RAG]] และ [[GraphRAG]] เสมอเพื่อลดการแต่งข้อมูลเอง".to_string(),
            title: Some("Thai QLoRA & Grounded RAG Architecture Decision".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some(namespace.to_string()),
            tags: vec!["architecture".to_string(), "thai".to_string(), "qlora".to_string()],
            source_agent: Some("codex".to_string()),
            importance: Some(0.9),
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .unwrap();
    assert!(!dec_thai_qlora.id.is_empty());

    // 2. Run `preprocess::run_preprocess` + `brain::sync_second_brain`.
    let prep_report = run_preprocess(&paths, &prep_cfg).unwrap();
    assert!(
        prep_report.input_records >= 4,
        "expected >= 4 preprocessed input records, got {}",
        prep_report.input_records
    );
    assert!(
        prep_report.output_records >= 4,
        "expected >= 4 preprocessed output records, got {}",
        prep_report.output_records
    );
    let (train_pairs, val_pairs, test_pairs) =
        load_processed_splits(&paths).expect("processed splits must be written");
    assert!(!train_pairs.is_empty());
    assert!(!val_pairs.is_empty());
    assert!(!test_pairs.is_empty());

    let sync_cfg = BrainIngestConfig {
        namespace: namespace.to_string(),
        include_sessions: true,
        include_memories: true,
        include_ocr_asr: false,
        ..BrainIngestConfig::default()
    };
    let sync_res = sync_second_brain(&paths, &sync_cfg).unwrap();
    assert!(
        sync_res["ingest"]["sessions_ingested"].as_u64().unwrap() >= 3,
        "expected >= 3 ingested sessions: {sync_res}"
    );
    assert!(
        sync_res["ingest"]["memories_ingested"].as_u64().unwrap() >= 2,
        "expected >= 2 ingested memories: {sync_res}"
    );

    let brain_documents =
        usize::try_from(sync_res["overview"]["documents_count"].as_u64().unwrap()).unwrap();
    let brain_chunks =
        usize::try_from(sync_res["overview"]["chunks_count"].as_u64().unwrap()).unwrap();
    let rag_indexed_chunks =
        usize::try_from(sync_res["overview"]["rag_indexed_chunks"].as_u64().unwrap()).unwrap();
    let graph_entities =
        usize::try_from(sync_res["overview"]["graph_entities"].as_u64().unwrap()).unwrap();
    let graph_communities =
        usize::try_from(sync_res["overview"]["graph_communities"].as_u64().unwrap()).unwrap();

    assert!(brain_documents >= 5, "expected >= 5 brain documents, got {brain_documents}");
    assert!(brain_chunks >= brain_documents, "expected chunks >= documents");
    assert_eq!(rag_indexed_chunks, brain_chunks);
    assert!(graph_entities > 0, "expected non-zero Knowledge Graph entities");
    assert!(graph_communities > 0, "expected non-zero Knowledge Graph communities");

    // 3. Export the full Second Brain fine-tuning suite and validate key tracks with postprocess.
    let suite_report =
        export_full_second_brain_suite(&paths, Some(namespace.to_string()), 100).unwrap();
    assert!(
        suite_report.formats_exported >= 2,
        "expected >= 2 exported tracks, got {}",
        suite_report.formats_exported
    );
    assert!(suite_report.total_train_examples > 0);
    assert!(Path::new(&suite_report.manifest_path).is_file());

    let rag_sft_train = paths.exports.join("brain_rag_sft").join("train.jsonl");
    let mcp_tool_train = paths
        .exports
        .join("brain_mcp_tool_calling")
        .join("train.jsonl");
    assert!(
        rag_sft_train.is_file(),
        "missing brain_rag_sft/train.jsonl at {}",
        rag_sft_train.display()
    );
    assert!(
        mcp_tool_train.is_file(),
        "missing brain_mcp_tool_calling/train.jsonl at {}",
        mcp_tool_train.display()
    );

    let rag_sft_rows = read_jsonl_values(&rag_sft_train);
    let mcp_tool_rows = read_jsonl_values(&mcp_tool_train);
    assert!(!rag_sft_rows.is_empty(), "brain_rag_sft/train.jsonl must not be empty");
    assert!(
        !mcp_tool_rows.is_empty(),
        "brain_mcp_tool_calling/train.jsonl must not be empty"
    );

    for (track_name, track_path, paradigm) in [
        ("brain_rag_sft", &rag_sft_train, FinetuneParadigm::SftChatml),
        (
            "brain_mcp_tool_calling",
            &mcp_tool_train,
            FinetuneParadigm::ToolCalling,
        ),
    ] {
        let pp_cfg = PostprocessConfig {
            paradigm,
            repair_invalid: false,
            dedup_post_export: true,
            ..PostprocessConfig::default()
        };
        let pp_report = run_postprocess(&paths, Some(track_path.as_path()), &pp_cfg).unwrap();
        assert!(
            pp_report.input_rows > 0,
            "expected non-empty postprocess input for {track_name}"
        );
        assert!(
            pp_report.valid_rows > 0,
            "expected valid postprocessed rows for {track_name}"
        );
        assert_eq!(
            pp_report.dropped_rows,
            0,
            "strict postprocess dropped rows for {track_name}: {:?}",
            pp_report.errors_sample
        );
        assert!(
            pp_report.errors_sample.is_empty(),
            "unexpected postprocess errors for {track_name}: {:?}",
            pp_report.errors_sample
        );
        assert_eq!(
            pp_report.valid_rows + pp_report.dedup_dropped,
            pp_report.input_rows,
            "unexpected row count accounting for {track_name}"
        );
        assert!(Path::new(&pp_report.output_path).is_file());
    }

    // 4. Recommend fine-tuning config from BrainDatasetFormat::RagSft and render Model Card
    //    with bilingual Second Brain & GraphRAG Provenance table.
    let hw = HardwareInfo {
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
        available_serve_engines: vec!["vllm".to_string(), "sglang".to_string()],
        recommended_train_backend: "unsloth".to_string(),
        recommended_serve_engine: "vllm".to_string(),
    };

    let ft_cfg = recommend_finetune_from_brain_dataset(BrainDatasetFormat::RagSft, &hw);
    assert_eq!(ft_cfg.paradigm, FinetuneParadigm::SftChatml);
    assert_eq!(ft_cfg.max_seq_len, 4096);
    assert_eq!(ft_cfg.epochs, 3);
    assert!(!ft_cfg.base_model.is_empty());

    let card_input = ModelCardInput {
        model_name: "panyaforge/second-brain-thai-en-rag-sft".to_string(),
        base_model: ft_cfg.base_model.clone(),
        paradigm: ft_cfg.paradigm,
        method: ft_cfg.method,
        train_rows: rag_sft_rows.len(),
        languages: vec!["th".to_string(), "en".to_string()],
        eval: None,
    };
    let brain_meta = BrainProvenanceMeta {
        brain_documents,
        brain_chunks,
        graph_entities,
        graph_communities,
        dataset_format: Some(BrainDatasetFormat::RagSft.as_str().to_string()),
        rag_eval_mrr: Some(0.875),
        rag_eval_faithfulness: Some(0.920),
    };

    let card = render_model_card_with_brain(&card_input, Some(&brain_meta));
    assert!(card.starts_with("---\n"), "model card must start with YAML frontmatter");
    assert!(card.contains(&format!("base_model: {}", ft_cfg.base_model)));

    let provenance_heading =
        "## Second Brain & GraphRAG Provenance / แหล่งข้อมูลสมองที่สองและกราฟความรู้";
    let footer_heading = "## Limitations & Safety / ข้อจำกัดและความปลอดภัย";
    let provenance_pos = card
        .find(provenance_heading)
        .expect("model card missing bilingual Second Brain & GraphRAG Provenance heading");
    let footer_pos = card
        .find(footer_heading)
        .expect("model card missing Limitations & Safety footer heading");
    assert!(
        provenance_pos < footer_pos,
        "Second Brain provenance section must appear before Limitations & Safety footer"
    );

    assert!(card.contains("| Field / รายการ | Value / ค่า |"));
    assert!(card.contains(&format!(
        "| Brain Documents / เอกสารในสมองที่สอง | {brain_documents} |"
    )));
    assert!(card.contains(&format!(
        "| Brain Chunks / ชิ้นส่วนข้อความ | {brain_chunks} |"
    )));
    assert!(card.contains(&format!(
        "| Knowledge Graph Entities / เอนทิตีในกราฟความรู้ | {graph_entities} |"
    )));
    assert!(card.contains(&format!(
        "| Knowledge Graph Communities / กลุ่มชุมชนในกราฟความรู้ | {graph_communities} |"
    )));
    assert!(card.contains("| Dataset Format / รูปแบบชุดข้อมูล | rag_sft |"));
    assert!(card.contains("| RAG Eval MRR / ค่า MRR การประเมิน RAG | 0.875 (87.5%) |"));
    assert!(card.contains("| RAG Eval Faithfulness / ความเที่ยงตรงต่อแหล่งอ้างอิง | 0.920 (92.0%) |"));
}
