//! Phase 29 Closed-Loop Self-Improving Feedback Flywheel end-to-end integration tests:
//! 1. Bilingual (Thai + English) feedback logging, secret redaction on disk and in memory,
//!    and fail-closed guest namespace scope isolation.
//! 2. Automatic hard-negative distractor discovery from Hybrid RAG + explicit wrong citations,
//!    and JSONL dataset export verification (`triplets`, `dpo_pairs`, `sft_samples`).
//! 3. Full closed-loop flywheel cycle A/B regression gate, `dry_run` non-mutation guarantee,
//!    ledger persistence, and scoped vs global ledger visibility isolation.
//! 4. Agentic RAG automatic `LowConfidenceMiss` detection feeding `retrieval_feedback.jsonl`.

use panyaforge::brain::ingest::{ingest_brain, load_chunks};
use panyaforge::brain::types::{BrainChunk, BrainIngestConfig, RagEvalReport};
use panyaforge::bridge::flywheel::{
    flywheel_counts, list_flywheel_ledger_scoped, list_retrieval_feedback,
    list_retrieval_feedback_scoped, log_retrieval_feedback, log_retrieval_feedback_scoped,
    mine_hard_negatives_from_feedback, run_flywheel_cycle, sync_flywheel_feedback_to_plasticity,
    CorrectionDpoPair, FeedbackKind, FlywheelLedgerEntry, FlywheelRunConfig, HardNegativeTriplet,
    LogFeedbackRequest, RetrievalFeedbackEvent, RetrievalSftSample,
};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{get_plasticity_stats_scoped, synaptic_weights_path};
use panyaforge::rag::planner::retrieve_agentic_with_feedback;
use panyaforge::rag::{index_brain, AgenticRagRequest};
use serde::de::DeserializeOwned;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

const FAKE_OPENAI_SECRET: &str = concat!("sk-", "live-1234567890abcdef1234567890");
const FAKE_GITHUB_SECRET: &str = concat!("ghp", "_abcdefghijklmnopqrstuvwxyz1234567890");

fn write_note(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directories for test note");
    }
    fs::write(path, content).expect("write test note");
}

fn ingest_dir_into_namespace(paths: &StorePaths, vault_dir: &Path, namespace: &str) {
    let cfg = BrainIngestConfig {
        namespace: namespace.to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.to_string_lossy().into_owned()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    ingest_brain(paths, &cfg).expect("ingest test markdown directory into isolated store");
}

fn chunk_matches_filename(chunk: &BrainChunk, filename: &str) -> bool {
    chunk.source_path.as_deref().is_some_and(|path| {
        Path::new(path)
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == filename)
    })
}

fn assert_unit_metric(name: &str, value: f64) {
    assert!(
        value.is_finite() && (0.0..=1.0).contains(&value),
        "expected {name} to be finite and within [0.0, 1.0], got {value}"
    );
}

fn assert_eval_report_unit_metrics(label: &str, report: &RagEvalReport) {
    assert_unit_metric(&format!("{label}.mean_recall_at_k"), report.mean_recall_at_k);
    assert_unit_metric(
        &format!("{label}.mean_precision_at_k"),
        report.mean_precision_at_k,
    );
    assert_unit_metric(&format!("{label}.mean_mrr"), report.mean_mrr);
    assert_unit_metric(&format!("{label}.mean_ndcg_at_k"), report.mean_ndcg_at_k);
    assert_unit_metric(
        &format!("{label}.mean_faithfulness"),
        report.mean_faithfulness,
    );
    assert_unit_metric(
        &format!("{label}.mean_answer_relevance"),
        report.mean_answer_relevance,
    );
    assert_unit_metric(
        &format!("{label}.mean_citation_accuracy"),
        report.mean_citation_accuracy,
    );
    assert_unit_metric(
        &format!("{label}.mean_graph_entity_coverage"),
        report.mean_graph_entity_coverage,
    );
}

fn assert_no_leaked_secrets(label: &str, content: &str) {
    assert!(
        !content.contains(FAKE_OPENAI_SECRET),
        "{label} must not contain raw OpenAI secret"
    );
    assert!(
        !content.contains(FAKE_GITHUB_SECRET),
        "{label} must not contain raw GitHub secret"
    );
    assert!(
        !content.contains("sk-live-"),
        "{label} must not leak sk-live- token prefix"
    );
    assert!(
        !content.contains("ghp_"),
        "{label} must not leak ghp_ token prefix"
    );
}

fn parse_jsonl_file<T: DeserializeOwned>(path: &Path) -> Vec<T> {
    let raw = fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed to read JSONL file {}: {err}", path.display()));
    raw.lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
        .map(|(idx, line)| {
            serde_json::from_str::<T>(line).unwrap_or_else(|err| {
                panic!(
                    "failed to parse line {} of {}: {err}\nline: {line}",
                    idx + 1,
                    path.display()
                )
            })
        })
        .collect()
}

#[test]
fn e2e_feedback_logging_bilingual_secret_redaction_and_scope_isolation() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    let work_event = log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: format!(
                "วิธีตั้งค่าหมุนเวียนคีย์ production gateway key {FAKE_OPENAI_SECRET} in Rust"
            ),
            namespace: Some("work".to_string()),
            expected_answer: Some(format!(
                "ใช้ระบบหมุนเวียนโทเค็นอัตโนมัติทุก 24 ชั่วโมงและหลีกเลี่ยงการใช้โทเค็น {FAKE_GITHUB_SECRET} แบบฮาร์ดโค้ด"
            )),
            correct_chunk_ids: vec!["chk-work-rotation".to_string()],
            wrong_chunk_ids: vec!["chk-work-legacy".to_string()],
            bad_answer: Some(format!(
                "Hardcode static credential {FAKE_OPENAI_SECRET} inside config.toml"
            )),
            top_score: Some(0.31),
            agent_id: Some("claude_code".to_string()),
            note: Some(format!(
                "ตรวจพบคำตอบผิดพลาดจากคีย์ตัวอย่าง {FAKE_GITHUB_SECRET} ในบริบท work"
            )),
        },
    )
    .expect("log bilingual work feedback");

    let personal_event = log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::WrongCitation,
            query: format!(
                "สูตรชงกาแฟดริปเชียงใหม่ของฉัน token {FAKE_GITHUB_SECRET} pour-over ratio"
            ),
            namespace: Some("personal".to_string()),
            expected_answer: Some(
                "ใช้อัตราส่วนกาแฟ 1:15 อุณหภูมิน้ำ 92 องศาเซลเซียส สำหรับคั่วอ่อน".to_string(),
            ),
            correct_chunk_ids: vec!["chk-personal-coffee".to_string()],
            wrong_chunk_ids: vec!["chk-personal-tea".to_string()],
            bad_answer: Some("Boil water at 100C for 10 minutes".to_string()),
            top_score: Some(0.24),
            agent_id: Some("personal_assistant".to_string()),
            note: Some(format!(
                "บันทึกส่วนตัวไม่ควรหลุดคีย์ {FAKE_OPENAI_SECRET} ลงดิสก์"
            )),
        },
    )
    .expect("log bilingual personal feedback");

    // Verify redaction and bilingual preservation in returned structs.
    assert!(work_event.id.starts_with("fb-"));
    assert_eq!(work_event.namespace, "work");
    assert!(work_event.query.contains("วิธีตั้งค่าหมุนเวียนคีย์"));
    assert!(work_event.query.contains("[REDACTED]"));
    assert!(work_event
        .expected_answer
        .as_deref()
        .is_some_and(|s| s.contains("ระบบหมุนเวียนโทเค็นอัตโนมัติ") && s.contains("[REDACTED]")));
    assert!(work_event
        .bad_answer
        .as_deref()
        .is_some_and(|s| s.contains("[REDACTED]")));
    assert!(work_event
        .note
        .as_deref()
        .is_some_and(|s| s.contains("[REDACTED]")));

    let work_json = serde_json::to_string(&work_event).expect("serialize work feedback event");
    let personal_json =
        serde_json::to_string(&personal_event).expect("serialize personal feedback event");
    assert_no_leaked_secrets("returned work feedback struct", &work_json);
    assert_no_leaked_secrets("returned personal feedback struct", &personal_json);

    assert_eq!(personal_event.namespace, "personal");
    assert!(personal_event.query.contains("สูตรชงกาแฟดริปเชียงใหม่"));
    assert!(personal_event.query.contains("[REDACTED]"));

    // Verify redaction on disk in `paths.evals/retrieval_feedback.jsonl`.
    let feedback_path = paths.evals.join("retrieval_feedback.jsonl");
    let raw_disk = fs::read_to_string(&feedback_path).expect("read retrieval_feedback.jsonl");
    assert_no_leaked_secrets("retrieval_feedback.jsonl on disk", &raw_disk);
    assert!(raw_disk.contains("[REDACTED]"));
    assert!(raw_disk.contains("วิธีตั้งค่าหมุนเวียนคีย์"));
    assert!(raw_disk.contains("สูตรชงกาแฟดริปเชียงใหม่"));

    let disk_events: Vec<RetrievalFeedbackEvent> = parse_jsonl_file(&feedback_path);
    assert_eq!(disk_events.len(), 2);

    // Verify fail-closed namespace scope isolation for a `"work"` guest.
    let work_scopes = ["work".to_string()];
    let scoped_work =
        list_retrieval_feedback_scoped(&paths, None, None, 20, Some(work_scopes.as_slice()))
            .expect("list feedback with work guest scope");
    assert_eq!(scoped_work.len(), 1);
    assert_eq!(scoped_work[0].id, work_event.id);
    assert_eq!(scoped_work[0].namespace, "work");

    assert!(
        list_retrieval_feedback_scoped(
            &paths,
            Some("personal"),
            None,
            20,
            Some(work_scopes.as_slice()),
        )
        .is_err(),
        "work guest must not list personal feedback"
    );
    assert!(
        list_retrieval_feedback_scoped(&paths, None, None, 20, Some(&[])).is_err(),
        "empty scope slice must fail closed"
    );

    // Work guest cannot log into `"personal"`.
    let forbidden_personal_log = log_retrieval_feedback_scoped(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::PositiveSignal,
            query: "attempt cross-namespace write into personal".to_string(),
            namespace: Some("personal".to_string()),
            expected_answer: None,
            correct_chunk_ids: Vec::new(),
            wrong_chunk_ids: Vec::new(),
            bad_answer: None,
            top_score: None,
            agent_id: Some("guest_work".to_string()),
            note: None,
        },
        Some(work_scopes.as_slice()),
    );
    assert!(
        forbidden_personal_log.is_err(),
        "work guest must not log feedback into personal namespace"
    );

    // Work guest CAN log into `"work"`.
    let allowed_work_log = log_retrieval_feedback_scoped(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::PositiveSignal,
            query: "ตรวจสอบคู่มือ deployment checklist ของทีม work".to_string(),
            namespace: Some("work".to_string()),
            expected_answer: Some("Deployment checklist verified.".to_string()),
            correct_chunk_ids: vec!["chk-work-deploy".to_string()],
            wrong_chunk_ids: Vec::new(),
            bad_answer: None,
            top_score: Some(0.91),
            agent_id: Some("guest_work".to_string()),
            note: None,
        },
        Some(work_scopes.as_slice()),
    )
    .expect("work guest should be allowed to log into work namespace");
    assert_eq!(allowed_work_log.namespace, "work");

    let scoped_work_after =
        list_retrieval_feedback_scoped(&paths, None, None, 20, Some(work_scopes.as_slice()))
            .expect("list work feedback after scoped write");
    assert_eq!(scoped_work_after.len(), 2);
    assert!(scoped_work_after.iter().all(|ev| ev.namespace == "work"));
    assert_eq!(flywheel_counts(&paths), (3, 0));
}

#[test]
fn e2e_hard_negative_mining_discovers_real_distractors_and_exports_jsonl() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &vault_dir.path().join("target_gateway_rotation.md"),
        "---\n\
title: \"Gateway Token Rotation Policy\"\n\
---\n\
The auth middleware enforces gateway token rotation every 24 hours with a 2-hour dual-key \
grace window so active edge services validate both current and previous signing keys.\n\
นโยบายหมุนเวียนโทเค็นเกตเวย์กำหนดให้เปลี่ยนคีย์ทุก 24 ชั่วโมงพร้อมช่วงทับซ้อน 2 ชั่วโมง.\n",
    );
    write_note(
        &vault_dir.path().join("distractor_session_cache.md"),
        "---\n\
title: \"Gateway Token Cache TTL Tuning\"\n\
---\n\
The auth middleware caches gateway token introspection responses in memory for 90 seconds \
to reduce Redis load during traffic spikes, without changing signing key rotation cadence.\n\
แคชโทเค็นเกตเวย์ช่วยลดโหลดฐานข้อมูลแต่ไม่ได้กำหนดรอบหมุนเวียนคีย์หลัก.\n",
    );
    write_note(
        &vault_dir.path().join("distractor_legacy_oauth.md"),
        "---\n\
title: \"Legacy OAuth Gateway Token Archive\"\n\
---\n\
Deprecated gateway token middleware from 2023 used static OAuth client secrets stored in \
YAML manifests and required manual restarts during quarterly credential audits.\n",
    );

    ingest_dir_into_namespace(&paths, vault_dir.path(), "engineering");
    let index_stats = index_brain(&paths).expect("index engineering corpus for RAG mining");
    assert!(
        index_stats.chunks_indexed >= 3,
        "expected at least 3 indexed chunks, got {}",
        index_stats.chunks_indexed
    );

    let chunks = load_chunks(&paths).expect("load ingested chunks");
    let target_chunk = chunks
        .iter()
        .find(|chunk| chunk_matches_filename(chunk, "target_gateway_rotation.md"))
        .expect("target_gateway_rotation.md chunk must exist");
    let session_distractor = chunks
        .iter()
        .find(|chunk| chunk_matches_filename(chunk, "distractor_session_cache.md"))
        .expect("distractor_session_cache.md chunk must exist");
    let legacy_distractor = chunks
        .iter()
        .find(|chunk| chunk_matches_filename(chunk, "distractor_legacy_oauth.md"))
        .expect("distractor_legacy_oauth.md chunk must exist");

    let distractor_ids = HashSet::from([
        session_distractor.id.as_str(),
        legacy_distractor.id.as_str(),
    ]);

    // 1. Log `UserCorrection` referencing only `correct_chunk_ids` (no `wrong_chunk_ids`),
    //    forcing hard-negative mining to discover a real distractor via scoped Hybrid RAG.
    let correction_event = log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: format!(
                "How does auth middleware gateway token rotation work with signing keys? {FAKE_OPENAI_SECRET}"
            ),
            namespace: Some("engineering".to_string()),
            expected_answer: Some(
                "Gateway token rotation runs every 24 hours with a 2-hour dual-key grace window."
                    .to_string(),
            ),
            correct_chunk_ids: vec![target_chunk.id.clone()],
            wrong_chunk_ids: Vec::new(),
            bad_answer: Some(format!(
                "Static credentials never rotate and use token {FAKE_GITHUB_SECRET}."
            )),
            top_score: Some(0.41),
            agent_id: Some("reviewer_agent".to_string()),
            note: Some("auto-mine distractor from engineering corpus".to_string()),
        },
    )
    .expect("log UserCorrection feedback");

    // 2. Log `WrongCitation` with explicit `wrong_chunk_ids`.
    let wrong_citation_event = log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::WrongCitation,
            query: format!(
                "Which gateway token document specifies active signing key rotation policy? {FAKE_GITHUB_SECRET}"
            ),
            namespace: Some("engineering".to_string()),
            expected_answer: Some(
                "Cite Gateway Token Rotation Policy instead of the deprecated 2023 OAuth archive."
                    .to_string(),
            ),
            correct_chunk_ids: vec![target_chunk.id.clone()],
            wrong_chunk_ids: vec![legacy_distractor.id.clone()],
            bad_answer: None,
            top_score: Some(0.37),
            agent_id: Some("citation_checker".to_string()),
            note: Some(format!(
                "explicit wrong citation with redacted secret {FAKE_OPENAI_SECRET}"
            )),
        },
    )
    .expect("log WrongCitation feedback");

    let mined = mine_hard_negatives_from_feedback(&paths, None, true)
        .expect("mine hard negatives and export JSONL datasets");

    assert_eq!(mined.feedback_scanned, 2);
    assert!(
        !mined.triplets.is_empty(),
        "expected non-empty hard-negative triplets"
    );
    assert!(
        !mined.dpo_pairs.is_empty(),
        "expected non-empty correction DPO pairs"
    );
    assert!(
        !mined.sft_samples.is_empty(),
        "expected non-empty retrieval SFT samples"
    );
    assert_eq!(mined.triplets.len(), 2);
    assert_eq!(mined.dpo_pairs.len(), 2);
    assert_eq!(mined.sft_samples.len(), 2);
    assert_eq!(mined.written_files.len(), 3);

    // Verify the UserCorrection triplet automatically mined a real distractor chunk.
    let auto_mined_triplet = mined
        .triplets
        .iter()
        .find(|t| t.feedback_id == correction_event.id)
        .expect("triplet for UserCorrection event must exist");
    assert_eq!(auto_mined_triplet.source_kind, FeedbackKind::UserCorrection);
    assert_eq!(
        auto_mined_triplet.positive_chunk_id.as_deref(),
        Some(target_chunk.id.as_str())
    );
    let auto_neg_id = auto_mined_triplet
        .hard_negative_chunk_id
        .as_deref()
        .expect("UserCorrection triplet must auto-mine a real hard_negative_chunk_id");
    assert_ne!(auto_neg_id, target_chunk.id);
    assert!(
        distractor_ids.contains(auto_neg_id),
        "expected auto-mined hard negative chunk {auto_neg_id:?} to be one of the real distractors {distractor_ids:?}"
    );

    // Verify the WrongCitation triplet honored the explicit wrong chunk.
    let explicit_triplet = mined
        .triplets
        .iter()
        .find(|t| t.feedback_id == wrong_citation_event.id)
        .expect("triplet for WrongCitation event must exist");
    assert_eq!(explicit_triplet.source_kind, FeedbackKind::WrongCitation);
    assert_eq!(
        explicit_triplet.hard_negative_chunk_id.as_deref(),
        Some(legacy_distractor.id.as_str())
    );

    // Verify all 3 exported JSONL files parse cleanly and leak zero secrets.
    let triplets_path = paths.exports.join("flywheel_hard_negatives.jsonl");
    let dpo_path = paths.exports.join("flywheel_correction_dpo.jsonl");
    let sft_path = paths.exports.join("flywheel_retrieval_sft.jsonl");

    for export_path in [&triplets_path, &dpo_path, &sft_path] {
        assert!(
            export_path.is_file(),
            "expected exported JSONL file at {}",
            export_path.display()
        );
        let raw = fs::read_to_string(export_path).expect("read exported flywheel JSONL");
        assert!(!raw.trim().is_empty(), "{} must not be empty", export_path.display());
        assert_no_leaked_secrets(&export_path.display().to_string(), &raw);
    }

    let disk_triplets: Vec<HardNegativeTriplet> = parse_jsonl_file(&triplets_path);
    let disk_dpo: Vec<CorrectionDpoPair> = parse_jsonl_file(&dpo_path);
    let disk_sft: Vec<RetrievalSftSample> = parse_jsonl_file(&sft_path);
    assert_eq!(disk_triplets.len(), mined.triplets.len());
    assert_eq!(disk_dpo.len(), mined.dpo_pairs.len());
    assert_eq!(disk_sft.len(), mined.sft_samples.len());
}

#[test]
fn e2e_closed_loop_flywheel_cycle_ab_gate_dry_run_and_ledger_persistence() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let work_vault = tempdir().expect("create isolated work vault dir");
    let personal_vault = tempdir().expect("create isolated personal vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &work_vault.path().join("deployment_rollback.md"),
        "---\n\
title: \"Zero-Downtime Rollback Runbook\"\n\
---\n\
To roll back a canary release, switch the load balancer weight back to the stable replica set \
and preserve the immutable artifact digest for post-incident verification.\n",
    );
    write_note(
        &work_vault.path().join("release_metrics.md"),
        "---\n\
title: \"Canary Release Health Metrics\"\n\
---\n\
Monitor p99 latency, 5xx error ratio, and queue saturation during canary rollout windows \
before promoting traffic to 100 percent.\n",
    );
    write_note(
        &personal_vault.path().join("chiangmai_trip.md"),
        "---\n\
title: \"Chiang Mai Weekend Itinerary\"\n\
---\n\
Visit Doi Suthep at sunrise, try khao soi in Nimman, and pack a light rain jacket.\n",
    );

    ingest_dir_into_namespace(&paths, work_vault.path(), "work");
    ingest_dir_into_namespace(&paths, personal_vault.path(), "personal");
    index_brain(&paths).expect("index work and personal corpora");

    let chunks = load_chunks(&paths).expect("load chunks");
    let rollback_chunk = chunks
        .iter()
        .find(|chunk| chunk_matches_filename(chunk, "deployment_rollback.md"))
        .expect("deployment_rollback.md chunk must exist");
    let metrics_chunk = chunks
        .iter()
        .find(|chunk| chunk_matches_filename(chunk, "release_metrics.md"))
        .expect("release_metrics.md chunk must exist");

    log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: "How do we roll back a canary release without downtime?".to_string(),
            namespace: Some("work".to_string()),
            expected_answer: Some(
                "Switch load balancer weight back to the stable replica set and keep the immutable artifact digest.".to_string(),
            ),
            correct_chunk_ids: vec![rollback_chunk.id.clone()],
            wrong_chunk_ids: vec![metrics_chunk.id.clone()],
            bad_answer: Some("Delete the cluster and redeploy from scratch.".to_string()),
            top_score: Some(0.45),
            agent_id: Some("ops_agent".to_string()),
            note: Some("work namespace flywheel eval seed".to_string()),
        },
    )
    .expect("log work feedback before flywheel cycle");

    let ledger_path = paths.evals.join("flywheel_ledger.jsonl");
    let triplets_export = paths.exports.join("flywheel_hard_negatives.jsonl");

    // 1. Dry-run cycle must NOT create or mutate ledger or export files.
    let dry_report = run_flywheel_cycle(
        &paths,
        FlywheelRunConfig {
            namespace: Some("work".to_string()),
            max_eval_cases: 8,
            min_gain_threshold: -0.05,
            write_datasets: true,
            dry_run: true,
        },
    )
    .expect("run dry-run flywheel cycle");

    assert!(dry_report.entry.dry_run);
    assert!(dry_report.entry.dataset_files.is_empty());
    assert!(dry_report.mined.written_files.is_empty());
    assert!(
        !ledger_path.exists(),
        "dry_run: true must not create flywheel_ledger.jsonl"
    );
    assert!(
        !triplets_export.exists(),
        "dry_run: true must not write exported dataset files"
    );
    assert_eq!(flywheel_counts(&paths), (1, 0));

    // 2. Persisted cycle (`dry_run: false`) writes 1 valid ledger entry and produces finite [0, 1] eval scores.
    let work_report = run_flywheel_cycle(
        &paths,
        FlywheelRunConfig {
            namespace: Some("work".to_string()),
            max_eval_cases: 8,
            min_gain_threshold: -0.05,
            write_datasets: true,
            dry_run: false,
        },
    )
    .expect("run persisted work flywheel cycle");

    assert!(!work_report.entry.dry_run);
    assert!(work_report.entry.cycle_id.starts_with("fw-"));
    assert_eq!(work_report.entry.namespace.as_deref(), Some("work"));
    assert_eq!(work_report.entry.dataset_files.len(), 3);
    assert!(work_report.baseline_eval.total_cases > 0);
    assert_eq!(
        work_report.candidate_eval.total_cases,
        work_report.baseline_eval.total_cases
    );

    assert_eval_report_unit_metrics("baseline_eval", &work_report.baseline_eval);
    assert_eval_report_unit_metrics("candidate_eval", &work_report.candidate_eval);
    assert_unit_metric(
        "entry.baseline_overall_score",
        work_report.entry.baseline_overall_score,
    );
    assert_unit_metric(
        "entry.candidate_overall_score",
        work_report.entry.candidate_overall_score,
    );
    assert!(
        work_report.entry.score_delta.is_finite(),
        "expected finite score_delta, got {}",
        work_report.entry.score_delta
    );

    assert!(ledger_path.is_file(), "flywheel_ledger.jsonl must exist");
    let ledger_before_second_dry =
        fs::read_to_string(&ledger_path).expect("read flywheel_ledger.jsonl after persisted cycle");
    let parsed_single: Vec<FlywheelLedgerEntry> = parse_jsonl_file(&ledger_path);
    assert_eq!(
        parsed_single.len(),
        1,
        "expected exactly 1 ledger entry after first persisted cycle"
    );
    assert_eq!(parsed_single[0].cycle_id, work_report.entry.cycle_id);
    assert_eq!(parsed_single[0].namespace.as_deref(), Some("work"));

    // Confirm a subsequent `dry_run: true` does not mutate an existing ledger file.
    let second_dry = run_flywheel_cycle(
        &paths,
        FlywheelRunConfig {
            namespace: Some("work".to_string()),
            max_eval_cases: 8,
            min_gain_threshold: -0.05,
            write_datasets: true,
            dry_run: true,
        },
    )
    .expect("run second dry-run flywheel cycle");
    assert!(second_dry.entry.dry_run);
    let ledger_after_second_dry =
        fs::read_to_string(&ledger_path).expect("re-read flywheel_ledger.jsonl after second dry run");
    assert_eq!(
        ledger_after_second_dry, ledger_before_second_dry,
        "dry_run: true must not mutate existing flywheel_ledger.jsonl"
    );

    // 3. Add a global (`namespace: None`) entry and a `"personal"` entry to verify
    //    `list_flywheel_ledger_scoped` isolates scoped guests from global and sibling entries.
    let global_report = run_flywheel_cycle(
        &paths,
        FlywheelRunConfig {
            namespace: None,
            max_eval_cases: 8,
            min_gain_threshold: -0.05,
            write_datasets: false,
            dry_run: false,
        },
    )
    .expect("run persisted global flywheel cycle");
    assert!(global_report.entry.namespace.is_none());

    let personal_report = run_flywheel_cycle(
        &paths,
        FlywheelRunConfig {
            namespace: Some("personal".to_string()),
            max_eval_cases: 8,
            min_gain_threshold: -0.05,
            write_datasets: false,
            dry_run: false,
        },
    )
    .expect("run persisted personal flywheel cycle");
    assert_eq!(personal_report.entry.namespace.as_deref(), Some("personal"));

    // Unscoped admin view sees all 3 entries (including global `namespace: None`).
    let admin_entries =
        list_flywheel_ledger_scoped(&paths, 20, None).expect("list unscoped ledger entries");
    assert_eq!(admin_entries.len(), 3);
    assert!(
        admin_entries.iter().any(|entry| entry.namespace.is_none()),
        "unscoped admin view must include global namespace: None entry"
    );

    // Scoped `"work"` guest sees ONLY `"work"` entry (never global `None` or `"personal"`).
    let work_scopes = ["work".to_string()];
    let work_entries = list_flywheel_ledger_scoped(&paths, 20, Some(work_scopes.as_slice()))
        .expect("list work-scoped ledger entries");
    assert_eq!(work_entries.len(), 1);
    assert_eq!(work_entries[0].cycle_id, work_report.entry.cycle_id);
    assert_eq!(work_entries[0].namespace.as_deref(), Some("work"));

    // Scoped `"personal"` guest sees ONLY `"personal"` entry (never global `None` or `"work"`).
    let personal_scopes = ["personal".to_string()];
    let personal_entries =
        list_flywheel_ledger_scoped(&paths, 20, Some(personal_scopes.as_slice()))
            .expect("list personal-scoped ledger entries");
    assert_eq!(personal_entries.len(), 1);
    assert_eq!(personal_entries[0].cycle_id, personal_report.entry.cycle_id);
    assert_eq!(personal_entries[0].namespace.as_deref(), Some("personal"));

    // Empty scopes fail closed.
    assert!(
        list_flywheel_ledger_scoped(&paths, 20, Some(&[])).is_err(),
        "empty allowed_scopes must fail closed on ledger listing"
    );
}

#[test]
fn e2e_agentic_auto_miss_detection_feeds_flywheel() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &vault_dir.path().join("rust_async_notes.md"),
        "---\n\
title: \"Tokio Runtime Work Stealing\"\n\
---\n\
Tokio schedules asynchronous tasks across worker threads using a work-stealing deque \
with cooperative budget yields to avoid starving I/O drivers.\n",
    );
    write_note(
        &vault_dir.path().join("bangkok_roasters.md"),
        "---\n\
title: \"Specialty Coffee Roasting Notes\"\n\
---\n\
Light-roast washed Arabica beans from Northern Thailand highlight floral jasmine and \
citrus acidity when rested for seven days after roasting.\n",
    );

    ingest_dir_into_namespace(&paths, vault_dir.path(), "research");
    index_brain(&paths).expect("index research corpus");

    let feedback_path = paths.evals.join("retrieval_feedback.jsonl");
    assert!(
        !feedback_path.exists(),
        "retrieval_feedback.jsonl should not exist before agentic retrieval"
    );

    let nonsense_query = "zxqvplm98412 krmtqw77301 blorfian hyperflux capacitor";
    let req = AgenticRagRequest {
        query: nonsense_query.to_string(),
        top_k: 5,
        max_hops: 2,
        namespace: Some("research".to_string()),
        ..AgenticRagRequest::default()
    };

    let resp = retrieve_agentic_with_feedback(&paths, req, None, Some(0.95))
        .expect("run agentic retrieval with automatic miss detection");
    assert_eq!(resp.query, nonsense_query);

    assert!(
        feedback_path.is_file(),
        "expected retrieval_feedback.jsonl to be auto-created on low-confidence miss"
    );
    let disk_events: Vec<RetrievalFeedbackEvent> = parse_jsonl_file(&feedback_path);
    assert_eq!(
        disk_events.len(),
        1,
        "expected 1 auto-logged LowConfidenceMiss event on disk"
    );
    let logged = &disk_events[0];
    assert_eq!(logged.kind, FeedbackKind::LowConfidenceMiss);
    assert_eq!(logged.agent_id.as_deref(), Some("agentic_planner"));
    assert_eq!(logged.query, nonsense_query);
    assert_eq!(logged.namespace, "research");
    assert!(
        logged
            .note
            .as_deref()
            .is_some_and(|note| note == "no_hits_found" || note.starts_with("low_top_score:")),
        "expected auto-logged miss reason note, got {:?}",
        logged.note
    );

    // Verify flywheel APIs immediately pick up the auto-logged miss event.
    let listed = list_retrieval_feedback(
        &paths,
        Some("research"),
        Some(FeedbackKind::LowConfidenceMiss),
        10,
    )
    .expect("list auto-logged LowConfidenceMiss feedback");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, logged.id);
    assert_eq!(listed[0].agent_id.as_deref(), Some("agentic_planner"));
    assert_eq!(flywheel_counts(&paths), (1, 0));
}

#[test]
fn e2e_phase49_flywheel_feedback_syncs_to_hebbian_plasticity_store() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &vault_dir.path().join("aurora_gateway.md"),
        "---\n\
title: \"AuroraGateway Architecture\"\n\
---\n\
AuroraGateway connects directly to RedisCluster for low-latency session caching \
and validates requests through RequestVerifier before forwarding to PostgresLedger.\n",
    );
    write_note(
        &vault_dir.path().join("legacy_proxy.md"),
        "---\n\
title: \"LegacyProxy Runbook\"\n\
---\n\
LegacyProxy routes deprecated traffic to ArchiveCache and relies on OldSessionStore \
for historical audit logs unrelated to AuroraGateway caching.\n",
    );

    ingest_dir_into_namespace(&paths, vault_dir.path(), "default");

    let chunks = load_chunks(&paths).expect("load ingested default-namespace chunks");
    let good_chunk = chunks
        .iter()
        .find(|chunk| chunk_matches_filename(chunk, "aurora_gateway.md"))
        .expect("aurora_gateway.md chunk must exist");
    let wrong_chunk = chunks
        .iter()
        .find(|chunk| chunk_matches_filename(chunk, "legacy_proxy.md"))
        .expect("legacy_proxy.md chunk must exist");

    log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::PositiveSignal,
            query: "How does AuroraGateway use RedisCluster?".to_string(),
            namespace: Some("default".to_string()),
            expected_answer: Some(
                "AuroraGateway connects directly to RedisCluster for session caching.".to_string(),
            ),
            correct_chunk_ids: vec![good_chunk.id.clone()],
            wrong_chunk_ids: Vec::new(),
            bad_answer: None,
            top_score: Some(0.92),
            agent_id: Some("phase49-flywheel-e2e".to_string()),
            note: Some("verified helpful citation".to_string()),
        },
    )
    .expect("log PositiveSignal feedback");

    log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::WrongCitation,
            query: "How does AuroraGateway use RedisCluster?".to_string(),
            namespace: Some("default".to_string()),
            expected_answer: None,
            correct_chunk_ids: Vec::new(),
            wrong_chunk_ids: vec![wrong_chunk.id.clone()],
            bad_answer: Some(
                "LegacyProxy serves AuroraGateway caching via ArchiveCache.".to_string(),
            ),
            top_score: Some(0.35),
            agent_id: Some("phase49-flywheel-e2e".to_string()),
            note: Some("wrong citation pointing to legacy proxy".to_string()),
        },
    )
    .expect("log WrongCitation feedback");

    let summary = sync_flywheel_feedback_to_plasticity(&paths, Some("default"), false)
        .expect("sync flywheel feedback to Hebbian plasticity store");
    assert!(summary.persisted, "plasticity weights must be persisted");
    assert!(
        summary.signals_applied >= 2,
        "expected >= 2 applied plasticity signals, got {}",
        summary.signals_applied
    );
    assert!(
        summary.ltp_updates >= 1,
        "expected >= 1 LTP update from PositiveSignal, got {}",
        summary.ltp_updates
    );
    assert!(
        summary.ltd_updates >= 1,
        "expected >= 1 LTD update from WrongCitation, got {}",
        summary.ltd_updates
    );
    assert!(
        summary.total_tracked_edges >= 2,
        "expected >= 2 tracked synaptic edges, got {}",
        summary.total_tracked_edges
    );
    assert!(
        synaptic_weights_path(&paths).is_file(),
        "synaptic_weights.json must be persisted on disk"
    );

    let stats = get_plasticity_stats_scoped(&paths, None)
        .expect("read unscoped Hebbian plasticity stats");
    assert_eq!(stats.total_tracked_edges, summary.total_tracked_edges);
    assert!(
        stats.potentiated_edges >= 1,
        "expected potentiated edges from PositiveSignal, got {stats:?}"
    );
    assert!(
        stats.depressed_edges >= 1,
        "expected depressed edges from WrongCitation, got {stats:?}"
    );
    assert!(
        stats.total_ltp_events >= 1,
        "expected total_ltp_events >= 1, got {}",
        stats.total_ltp_events
    );
    assert!(
        stats.total_ltd_events >= 1,
        "expected total_ltd_events >= 1, got {}",
        stats.total_ltd_events
    );
    assert!(
        stats.max_multiplier > 1.0,
        "expected max_multiplier > 1.0, got {}",
        stats.max_multiplier
    );
    assert!(
        stats.min_multiplier < 1.0,
        "expected min_multiplier < 1.0, got {}",
        stats.min_multiplier
    );
    assert!(
        !stats.top_potentiated.is_empty(),
        "expected non-empty top_potentiated edges"
    );
    assert!(
        !stats.top_depressed.is_empty(),
        "expected non-empty top_depressed edges"
    );
    assert!(
        stats
            .top_potentiated
            .iter()
            .all(|edge| edge.multiplier > 1.0 && edge.ltp_count >= 1 && edge.namespace == "default"),
        "all top_potentiated edges must be potentiated in namespace 'default'"
    );
    assert!(
        stats
            .top_depressed
            .iter()
            .all(|edge| edge.multiplier < 1.0 && edge.ltd_count >= 1 && edge.namespace == "default"),
        "all top_depressed edges must be depressed in namespace 'default'"
    );
}
