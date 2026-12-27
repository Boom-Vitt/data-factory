//! Phase 35 end-to-end integration tests for the Zero-LLM Recurring Workflow Miner,
//! Actionable Cross-Session Knowledge Gap Detector, and Workflow-Skill SFT Synthesizer:
//! 1. Mining recurring command chains (`cargo clippy -> cargo test -> git commit`) and
//!    bilingual (EN + TH) error-to-fix playbooks with secret redaction + SFT synthesis.
//! 2. Detecting cross-session knowledge gaps from `LowConfidenceMiss` retrieval clusters
//!    and undocumented high-fan-in code hotspots.
//! 3. Flagging disputed bi-temporal beliefs from conflicting temporal documents in the
//!    knowledge graph.
//! 4. Enforcing strict fail-closed guest scope isolation (zero cross-namespace leaks,
//!    zero host code hotspot leaks, and empty `Some(&[])` allowlist rejection).

use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::types::BrainIngestConfig;
use panyaforge::brain::workflows::{
    detect_knowledge_gaps_scoped, mine_recurring_workflows_scoped, GapCategory, KnowledgeGap,
    KnowledgeGapReport, MinedWorkflow, RecurringErrorFix, WorkflowMiningReport,
};
use panyaforge::bridge::datasets::synthesize_workflow_skill_sft;
use panyaforge::bridge::flywheel::{log_retrieval_feedback, FeedbackKind, LogFeedbackRequest};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{hippo_dual_graph_path, synaptic_weights_path};
use panyaforge::graphrag::{
    build_graph_from_brain, graph_bitemporal_report, save_code_impact, CodeEdge, CodeImpactIndex,
};
use panyaforge::rag::{predict_next_context_scoped, ProspectiveContextRequest};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::{tempdir, TempDir};

const FAKE_SECRET: &str = concat!("sk-", "live-1234567890abcdef1234567890");

fn setup_store() -> (TempDir, StorePaths) {
    let dir = tempdir().expect("create isolated temp store directory");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");
    (dir, paths)
}

fn write_note(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directories for test note");
    }
    fs::write(path, content).expect("write test markdown note");
}

fn ingest_dir(paths: &StorePaths, vault_dir: &Path, namespace: &str, redact_pii: bool) {
    let cfg = BrainIngestConfig {
        namespace: namespace.to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.to_string_lossy().into_owned()],
        redact_pii,
        ..BrainIngestConfig::default()
    };
    ingest_brain(paths, &cfg).expect("ingest test markdown directory into isolated store");
}

fn log_miss(paths: &StorePaths, namespace: &str, query: &str) {
    log_retrieval_feedback(
        paths,
        LogFeedbackRequest {
            kind: FeedbackKind::LowConfidenceMiss,
            query: query.to_string(),
            namespace: Some(namespace.to_string()),
            expected_answer: None,
            correct_chunk_ids: Vec::new(),
            wrong_chunk_ids: Vec::new(),
            bad_answer: None,
            top_score: Some(0.12),
            agent_id: Some("e2e_workflows_and_gaps_test".to_string()),
            note: None,
        },
    )
    .expect("log LowConfidenceMiss retrieval feedback event");
}

fn assert_no_raw_secret(label: &str, text: &str) {
    assert!(
        !text.contains(FAKE_SECRET),
        "{label} must not contain raw fake secret"
    );
    assert!(
        !text.contains("sk-live-"),
        "{label} must not leak sk-live- token prefix"
    );
}

#[test]
fn e2e_mine_recurring_command_workflows_and_error_fix_playbooks_with_redaction() {
    let (_store_dir, paths) = setup_store();
    let vault_dir = tempdir().expect("create isolated temp vault directory");

    for session_idx in 1..=3 {
        let filename = format!("session_runbook_{session_idx}.md");
        let content = format!(
            "# Dev Session Runbook {session_idx} ({FAKE_SECRET})\n\n\
             ## Standard Verification Pipeline\n\
             $ cargo clippy --all-targets -- -D warnings\n\
             $ cargo test --lib\n\
             $ git commit -m \"chore: verify session {session_idx} with key {FAKE_SECRET}\"\n\n\
             ## Troubleshooting Notes\n\
             error: clippy needless_lifetimes\n\
             fixed by eliding lifetimes and removing leaked key {FAKE_SECRET}\n\n\
             ข้อผิดพลาด: พอร์ต 5432 ชนกัน\n\
             แก้โดยเปลี่ยนพอร์ตเป็น 5433\n"
        );
        write_note(&vault_dir.path().join(filename), &content);
    }

    // Leave ingest-time PII redaction disabled so this test verifies redaction performed by
    // `mine_recurring_workflows_scoped` and `synthesize_workflow_skill_sft` themselves.
    ingest_dir(&paths, vault_dir.path(), "engineering", false);

    let report: WorkflowMiningReport =
        mine_recurring_workflows_scoped(&paths, None, 2, 10, None)
            .expect("mine recurring workflows from ingested runbooks");

    assert!(
        report.scanned_chunks >= 3,
        "expected at least 3 scanned chunks, got {}",
        report.scanned_chunks
    );
    assert!(
        !report.workflows.is_empty(),
        "expected at least 1 mined recurring workflow, got report: {report:?}"
    );
    assert!(
        !report.error_fix_patterns.is_empty(),
        "expected recurring error-fix patterns, got report: {report:?}"
    );
    assert!(!report.summary_en.trim().is_empty());
    assert!(!report.summary_th.trim().is_empty());

    let expected_steps = ["cargo clippy", "cargo test", "git commit"];
    let rust_workflow: &MinedWorkflow = report
        .workflows
        .iter()
        .find(|wf| wf.steps == expected_steps)
        .unwrap_or_else(|| {
            panic!(
                "expected mined workflow {:?}, got: {:?}",
                expected_steps, report.workflows
            )
        });
    assert!(rust_workflow.occurrences >= 3);
    assert!(
        !rust_workflow.suggested_skill_markdown.trim().is_empty(),
        "suggested_skill_markdown must be non-empty"
    );
    assert!(rust_workflow.suggested_skill_markdown.contains("cargo clippy"));
    assert!(rust_workflow.suggested_skill_markdown.contains("cargo test"));
    assert!(rust_workflow.suggested_skill_markdown.contains("git commit"));
    assert_no_raw_secret(
        "suggested_skill_markdown",
        &rust_workflow.suggested_skill_markdown,
    );

    let en_fix: &RecurringErrorFix = report
        .error_fix_patterns
        .iter()
        .find(|pat| {
            pat.error_signature
                .to_ascii_lowercase()
                .contains("clippy needless_lifetimes")
        })
        .unwrap_or_else(|| {
            panic!(
                "expected English error-fix pattern for clippy needless_lifetimes, got: {:?}",
                report.error_fix_patterns
            )
        });
    assert!(en_fix.occurrences >= 3);
    assert!(
        en_fix
            .fix_summary
            .to_ascii_lowercase()
            .contains("eliding lifetimes"),
        "expected EN fix summary to mention eliding lifetimes, got: {}",
        en_fix.fix_summary
    );
    assert_no_raw_secret("EN error_fix_pattern.fix_summary", &en_fix.fix_summary);

    let th_fix: &RecurringErrorFix = report
        .error_fix_patterns
        .iter()
        .find(|pat| pat.error_signature.contains("ชนกัน"))
        .unwrap_or_else(|| {
            panic!(
                "expected Thai error-fix pattern for port conflict, got: {:?}",
                report.error_fix_patterns
            )
        });
    assert!(th_fix.occurrences >= 3);
    assert!(
        th_fix.fix_summary.contains("5433"),
        "expected Thai fix summary to mention port 5433, got: {}",
        th_fix.fix_summary
    );

    let report_json =
        serde_json::to_string(&report).expect("serialize WorkflowMiningReport to JSON");
    assert_no_raw_secret("serialized WorkflowMiningReport", &report_json);

    let sft_samples: Vec<Value> = synthesize_workflow_skill_sft(&paths, None)
        .expect("synthesize workflow skill SFT records");
    assert!(
        !sft_samples.is_empty(),
        "expected non-empty workflow skill SFT samples"
    );

    let mut saw_workflow_sample = false;
    let mut saw_error_fix_sample = false;
    for sample in &sft_samples {
        assert_eq!(
            sample.get("track").and_then(Value::as_str),
            Some("workflow_skill_sft")
        );
        match sample.get("kind").and_then(Value::as_str) {
            Some("workflow") => saw_workflow_sample = true,
            Some("error_fix") => saw_error_fix_sample = true,
            other => panic!("unexpected SFT sample kind: {other:?}"),
        }

        let messages = sample
            .get("messages")
            .and_then(Value::as_array)
            .expect("SFT record must contain messages array");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].get("role").and_then(Value::as_str), Some("user"));
        assert_eq!(
            messages[1].get("role").and_then(Value::as_str),
            Some("assistant")
        );
        assert!(
            !messages[0]
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .is_empty()
        );
        assert!(
            !messages[1]
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .is_empty()
        );

        let serialized = serde_json::to_string(sample).expect("serialize SFT sample");
        assert_no_raw_secret("synthesized workflow skill SFT sample", &serialized);
    }

    assert!(saw_workflow_sample, "expected at least one workflow SFT sample");
    assert!(
        saw_error_fix_sample,
        "expected at least one error_fix SFT sample"
    );
}

#[test]
fn e2e_detect_knowledge_gaps_from_retrieval_misses_and_undocumented_hotspots() {
    let (_store_dir, paths) = setup_store();

    // 1. Log 2 LowConfidenceMiss feedback events on the same topic.
    log_miss(
        &paths,
        "platform",
        "Kubernetes Ingress TLS timeout during canary rollout",
    );
    log_miss(
        &paths,
        "platform",
        "Kubernetes Ingress TLS timeout 504 gateway error",
    );

    // 2. Save a CodeImpactIndex with a high-fan-in hub `src/payment_ledger.rs` (3 callers)
    //    and NO markdown documentation or ADR explaining it.
    let code_index = CodeImpactIndex {
        version: 1,
        built_at: "2026-12-26T00:00:00Z".to_string(),
        root_dir: Some("/repo".to_string()),
        files_indexed: vec![
            "src/payment_ledger.rs".to_string(),
            "src/checkout_api.rs".to_string(),
            "src/billing_worker.rs".to_string(),
            "src/refund_service.rs".to_string(),
        ],
        edges: vec![
            CodeEdge {
                from_file: "src/checkout_api.rs".to_string(),
                to_file: "src/payment_ledger.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "payment_ledger".to_string(),
            },
            CodeEdge {
                from_file: "src/billing_worker.rs".to_string(),
                to_file: "src/payment_ledger.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "payment_ledger".to_string(),
            },
            CodeEdge {
                from_file: "src/refund_service.rs".to_string(),
                to_file: "src/payment_ledger.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "payment_ledger".to_string(),
            },
        ],
        ..CodeImpactIndex::default()
    };
    save_code_impact(&paths, &code_index).expect("persist CodeImpactIndex");

    let report: KnowledgeGapReport = detect_knowledge_gaps_scoped(&paths, None, 10, None)
        .expect("detect knowledge gaps across misses and code hotspots");

    assert!(
        report.total_gaps >= 2,
        "expected total_gaps >= 2, got report: {report:?}"
    );
    assert_eq!(report.total_gaps, report.gaps.len());
    assert!(report.high_severity_count >= 1);
    assert!(!report.summary_en.trim().is_empty());
    assert!(!report.summary_th.trim().is_empty());

    let miss_gap: &KnowledgeGap = report
        .gaps
        .iter()
        .find(|gap| gap.category == GapCategory::RetrievalMissCluster)
        .unwrap_or_else(|| {
            panic!(
                "expected a GapCategory::RetrievalMissCluster gap, got: {:?}",
                report.gaps
            )
        });
    assert_eq!(miss_gap.severity, "high");
    assert_eq!(miss_gap.evidence_count, 2);
    assert!(!miss_gap.rationale_en.trim().is_empty());
    assert!(!miss_gap.rationale_th.trim().is_empty());
    assert!(!miss_gap.recommended_doc_title.trim().is_empty());
    assert!(!miss_gap.suggested_action.trim().is_empty());

    let hotspot_gap: &KnowledgeGap = report
        .gaps
        .iter()
        .find(|gap| {
            gap.category == GapCategory::UndocumentedCodeHotspot
                && gap.topic.contains("payment_ledger.rs")
        })
        .unwrap_or_else(|| {
            panic!(
                "expected a GapCategory::UndocumentedCodeHotspot mentioning payment_ledger.rs, got: {:?}",
                report.gaps
            )
        });
    assert!(hotspot_gap.evidence_count >= 3);
    assert!(!hotspot_gap.rationale_en.trim().is_empty());
    assert!(!hotspot_gap.rationale_th.trim().is_empty());
}

#[test]
fn e2e_detect_knowledge_gaps_flags_disputed_bitemporal_beliefs() {
    let (_store_dir, paths) = setup_store();
    let vault_dir = tempdir().expect("create isolated temp vault directory");

    // Ingest two conflicting temporal notes within the same 24h window so
    // `analyze_bitemporal_graph` records a disputed contradiction pair.
    write_note(
        &vault_dir.path().join("arch_primary_db.md"),
        "---\n\
title: \"OrderAPI Primary Database\"\n\
date: 2026-06-15\n\
---\n\
[[OrderAPI]] uses [[PostgresDB]] for primary transactions.\n",
    );
    write_note(
        &vault_dir.path().join("arch_conflicting_migration.md"),
        "---\n\
title: \"OrderAPI Storage Migration Conflict\"\n\
date: 2026-06-15\n\
---\n\
[[OrderAPI]] migrated from [[PostgresDB]] to [[DuckDBEngine]]. We replaced [[PostgresDB]] with [[DuckDBEngine]].\n",
    );

    ingest_dir(&paths, vault_dir.path(), "arch", true);

    let build_report = build_graph_from_brain(&paths).expect("build knowledge graph from brain");
    assert_eq!(build_report.docs_processed, 2);
    assert!(build_report.entities_count >= 3);
    assert!(build_report.edges_count >= 2);

    let bitemporal =
        graph_bitemporal_report(&paths, None).expect("run bi-temporal graph analysis");
    assert!(
        !bitemporal.contradictions.is_empty(),
        "expected analyze_bitemporal_graph to detect contradiction/superseded pair, got: {bitemporal:?}"
    );

    let gap_report: KnowledgeGapReport = detect_knowledge_gaps_scoped(&paths, None, 10, None)
        .expect("detect knowledge gaps on conflicting temporal graph");
    assert_eq!(gap_report.total_gaps, gap_report.gaps.len());
    assert!(
        gap_report.total_gaps >= 1,
        "expected disputed bi-temporal belief to surface at least 1 gap, got: {gap_report:?}"
    );
    assert!(
        gap_report.gaps.iter().any(|gap| {
            gap.category == GapCategory::DisputedOrStaleBelief
                && gap.severity == "high"
                && gap.topic.to_ascii_lowercase().contains("orderapi")
        }),
        "expected high-severity DisputedOrStaleBelief gap referencing OrderAPI, got: {:?}",
        gap_report.gaps
    );
    assert!(!gap_report.summary_en.trim().is_empty());
    assert!(!gap_report.summary_th.trim().is_empty());
}

#[test]
fn e2e_workflows_and_gaps_strict_fail_closed_guest_scope_isolation() {
    let (_store_dir, paths) = setup_store();
    let work_vault = tempdir().expect("create isolated work vault directory");
    let personal_vault = tempdir().expect("create isolated personal vault directory");

    // 1. Seed "work" chunks and retrieval misses.
    for run in 1..=2 {
        write_note(
            &work_vault.path().join(format!("work_run_{run}.md")),
            &format!(
                "# Work Release Run {run}\n\n\
                 $ cargo clippy --all-targets\n\
                 $ cargo test --lib\n\
                 $ git commit -m \"work release {run}\"\n\n\
                 error: work tls handshake failed\n\
                 fixed by renewing staging ingress certificate\n"
            ),
        );
    }
    ingest_dir(&paths, work_vault.path(), "work", true);
    log_miss(&paths, "work", "work service circuit breaker timeout");
    log_miss(&paths, "work", "work service circuit breaker fallback");

    // 2. Seed "personal" chunks and retrieval misses with a clear leak sentinel.
    for run in 1..=2 {
        write_note(
            &personal_vault.path().join(format!("personal_run_{run}.md")),
            &format!(
                "# Personal Journal Sync {run} PERSONAL_SECRET_JOURNAL_999\n\n\
                 $ pytest tests/personal_sync.py\n\
                 $ ruff check\n\n\
                 error: personal diary sync failed PERSONAL_SECRET_JOURNAL_999\n\
                 fixed by restarting personal diary daemon\n"
            ),
        );
    }
    ingest_dir(&paths, personal_vault.path(), "personal", true);
    log_miss(
        &paths,
        "personal",
        "personal espresso grinder calibration PERSONAL_SECRET_JOURNAL_999",
    );
    log_miss(
        &paths,
        "personal",
        "personal espresso grinder burr alignment PERSONAL_SECRET_JOURNAL_999",
    );

    // 3. Seed host CodeImpactIndex with undocumented hub `src/secret_host_engine.rs`.
    let host_code_index = CodeImpactIndex {
        version: 1,
        built_at: "2026-12-26T00:00:00Z".to_string(),
        root_dir: Some("/host-repo".to_string()),
        files_indexed: vec![
            "src/secret_host_engine.rs".to_string(),
            "src/host_alpha.rs".to_string(),
            "src/host_beta.rs".to_string(),
            "src/host_gamma.rs".to_string(),
        ],
        edges: vec![
            CodeEdge {
                from_file: "src/host_alpha.rs".to_string(),
                to_file: "src/secret_host_engine.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "secret_host_engine".to_string(),
            },
            CodeEdge {
                from_file: "src/host_beta.rs".to_string(),
                to_file: "src/secret_host_engine.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "secret_host_engine".to_string(),
            },
            CodeEdge {
                from_file: "src/host_gamma.rs".to_string(),
                to_file: "src/secret_host_engine.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "secret_host_engine".to_string(),
            },
        ],
        ..CodeImpactIndex::default()
    };
    save_code_impact(&paths, &host_code_index).expect("persist host CodeImpactIndex");

    // Baseline check: unscoped Master sees host hotspot and both namespaces.
    let master_gaps = detect_knowledge_gaps_scoped(&paths, None, 20, None)
        .expect("unscoped master knowledge gap detection");
    assert!(
        master_gaps.gaps.iter().any(|gap| {
            gap.category == GapCategory::UndocumentedCodeHotspot
                && gap.topic.contains("secret_host_engine.rs")
        }),
        "unscoped master should see host UndocumentedCodeHotspot for secret_host_engine.rs"
    );

    // 4. Scoped "work" guest: workflows must stay strictly inside "work" with zero "personal" leak.
    let work_scopes = ["work".to_string()];
    let guest_workflows =
        mine_recurring_workflows_scoped(&paths, None, 2, 20, Some(work_scopes.as_slice()))
            .expect("scoped work workflow mining");
    assert!(
        !guest_workflows.workflows.is_empty(),
        "work guest should mine its own recurring workflows"
    );
    assert!(
        guest_workflows
            .workflows
            .iter()
            .all(|wf| wf.namespace.eq_ignore_ascii_case("work")),
        "unexpected non-work workflow leaked to work guest: {:?}",
        guest_workflows.workflows
    );
    assert!(
        guest_workflows
            .error_fix_patterns
            .iter()
            .all(|pat| pat.namespace.eq_ignore_ascii_case("work")),
        "unexpected non-work error-fix leaked to work guest: {:?}",
        guest_workflows.error_fix_patterns
    );
    let guest_wf_json =
        serde_json::to_string(&guest_workflows).expect("serialize scoped guest workflows");
    assert!(!guest_wf_json.to_ascii_lowercase().contains("personal"));
    assert!(!guest_wf_json.contains("PERSONAL_SECRET_JOURNAL_999"));
    assert!(!guest_wf_json.contains("pytest"));
    assert!(!guest_wf_json.contains("secret_host_engine"));

    // 5. Scoped "work" guest: knowledge gaps must contain ZERO "personal" data AND ZERO host code hotspots.
    let guest_gaps =
        detect_knowledge_gaps_scoped(&paths, None, 20, Some(work_scopes.as_slice()))
            .expect("scoped work knowledge gap detection");
    assert!(
        !guest_gaps.gaps.is_empty(),
        "work guest should still see its own retrieval miss cluster"
    );
    assert!(
        guest_gaps
            .gaps
            .iter()
            .all(|gap| gap.namespace.eq_ignore_ascii_case("work")),
        "unexpected non-work gap leaked to work guest: {:?}",
        guest_gaps.gaps
    );
    assert!(
        !guest_gaps.gaps.iter().any(|gap| matches!(
            gap.category,
            GapCategory::UndocumentedCodeHotspot | GapCategory::OrphanCodeSurface
        )),
        "scoped guest must NEVER receive host UndocumentedCodeHotspot or OrphanCodeSurface gaps: {:?}",
        guest_gaps.gaps
    );
    let guest_gaps_json =
        serde_json::to_string(&guest_gaps).expect("serialize scoped guest knowledge gaps");
    assert!(!guest_gaps_json.to_ascii_lowercase().contains("personal"));
    assert!(!guest_gaps_json.contains("PERSONAL_SECRET_JOURNAL_999"));
    assert!(!guest_gaps_json.to_ascii_lowercase().contains("espresso"));
    assert!(!guest_gaps_json.contains("secret_host_engine.rs"));
    assert!(!guest_gaps_json.contains("secret_host_engine"));

    // 6. Explicit cross-namespace query by work guest must fail closed.
    assert!(
        mine_recurring_workflows_scoped(
            &paths,
            Some("personal"),
            2,
            10,
            Some(work_scopes.as_slice()),
        )
        .is_err(),
        "work guest requesting personal workflows must fail closed"
    );
    assert!(
        detect_knowledge_gaps_scoped(&paths, Some("personal"), 10, Some(work_scopes.as_slice()))
            .is_err(),
        "work guest requesting personal knowledge gaps must fail closed"
    );

    // 7. Empty allowlist `Some(&[])` must fail closed for both APIs.
    let empty_scopes: &[String] = &[];
    assert!(
        mine_recurring_workflows_scoped(&paths, None, 2, 10, Some(empty_scopes)).is_err(),
        "mine_recurring_workflows_scoped with Some(&[]) must fail closed"
    );
    assert!(
        detect_knowledge_gaps_scoped(&paths, None, 10, Some(empty_scopes)).is_err(),
        "detect_knowledge_gaps_scoped with Some(&[]) must fail closed"
    );
}

fn snapshot_store_tree(root: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
    fn walk(dir: &Path, out: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
        let mut entries: Vec<PathBuf> = fs::read_dir(dir)
            .expect("read store directory")
            .map(|entry| entry.expect("read store directory entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                out.push((path.clone(), None));
                walk(&path, out);
            } else if path.is_file() {
                let bytes = fs::read(&path).expect("read store file bytes");
                out.push((path, Some(bytes)));
            }
        }
    }

    let mut snapshot = Vec::new();
    walk(root, &mut snapshot);
    snapshot
}

#[test]
fn e2e_phase49_prospective_prefetch_surfaces_recurring_workflows_scoped() {
    let (store_dir, paths) = setup_store();
    let ops_vault = tempdir().expect("create isolated ops vault directory");
    let secret_vault = tempdir().expect("create isolated secret vault directory");

    // Seed recurring error-fix notes in "ops" (3 runs >= min_occurrences=2).
    for run in 1..=3 {
        write_note(
            &ops_vault.path().join(format!("ops_incident_{run}.md")),
            &format!(
                "# Ops Incident Runbook {run}\n\n\
                 error: ops redis connection pool exhausted\n\
                 fixed by draining stale idle sockets and restarting ops redis sentinel\n"
            ),
        );
    }
    ingest_dir(&paths, ops_vault.path(), "ops", true);

    // Seed recurring error-fix notes in "secret" with unmistakable leak sentinels.
    for run in 1..=3 {
        write_note(
            &secret_vault.path().join(format!("secret_incident_{run}.md")),
            &format!(
                "# Secret Vault Runbook {run} SECRET_LEAK_SENTINEL_49\n\n\
                 error: secret hsm quorum unlock failed SECRET_LEAK_SENTINEL_49\n\
                 fixed by rotating offline root ceremony shard SECRET_CEREMONY_FIX_49\n"
            ),
        );
    }
    ingest_dir(&paths, secret_vault.path(), "secret", true);

    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "precondition: hippo_dual_graph.json must not exist before scoped prefetch"
    );
    assert!(
        !synaptic_weights_path(&paths).exists(),
        "precondition: synaptic_weights.json must not exist before scoped prefetch"
    );
    let before_tree = snapshot_store_tree(store_dir.path());

    let ops_scopes = ["ops".to_string()];
    let req = ProspectiveContextRequest {
        query: "ops redis connection pool exhausted sentinel".to_string(),
        include_workflows: true,
        include_code_impact: true,
        ..ProspectiveContextRequest::default()
    };
    let resp = predict_next_context_scoped(&paths, &req, Some(ops_scopes.as_slice()))
        .expect("scoped ops prospective prefetch should succeed");

    // Verify workflow_and_rule_hints surfaces recurring "ops" error-fix guidance.
    assert!(
        !resp.workflow_and_rule_hints.is_empty(),
        "expected non-empty workflow_and_rule_hints for ops scope"
    );
    assert!(
        resp.workflow_and_rule_hints
            .iter()
            .all(|hint| hint.namespace.eq_ignore_ascii_case("ops")),
        "unexpected non-ops workflow hint leaked: {:?}",
        resp.workflow_and_rule_hints
    );
    assert!(
        resp.workflow_and_rule_hints.iter().any(|hint| {
            hint.source_kind == "error_fix"
                && hint.namespace.eq_ignore_ascii_case("ops")
                && hint
                    .title
                    .to_ascii_lowercase()
                    .contains("redis connection pool exhausted")
                && hint
                    .detail
                    .to_ascii_lowercase()
                    .contains("draining stale idle sockets")
        }),
        "expected ops error_fix hint in workflow_and_rule_hints, got: {:?}",
        resp.workflow_and_rule_hints
    );

    // Verify ZERO "secret" leakage across hints and the entire serialized response.
    for hint in &resp.workflow_and_rule_hints {
        let combined = format!(
            "{} {} {} {}",
            hint.source_kind, hint.title, hint.detail, hint.namespace
        );
        assert!(
            !combined.to_ascii_lowercase().contains("secret"),
            "workflow hint leaked secret content: {hint:?}"
        );
    }
    let resp_json =
        serde_json::to_string(&resp).expect("serialize ProspectiveContextResponse to JSON");
    let resp_json_lower = resp_json.to_ascii_lowercase();
    assert!(
        !resp_json_lower.contains("secret"),
        "scoped ops prospective response leaked secret namespace or sentinel: {resp_json}"
    );
    assert!(
        !resp_json.contains("SECRET_LEAK_SENTINEL_49"),
        "scoped ops prospective response leaked SECRET_LEAK_SENTINEL_49"
    );
    assert!(
        !resp_json.contains("SECRET_CEREMONY_FIX_49"),
        "scoped ops prospective response leaked SECRET_CEREMONY_FIX_49"
    );
    assert!(
        !resp_json_lower.contains("hsm quorum"),
        "scoped ops prospective response leaked secret hsm quorum error"
    );

    // Verify zero disk writes anywhere inside the isolated store.
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "scoped prospective prefetch must not write hippo_dual_graph.json"
    );
    assert!(
        !synaptic_weights_path(&paths).exists(),
        "scoped prospective prefetch must not write synaptic_weights.json"
    );
    let after_tree = snapshot_store_tree(store_dir.path());
    assert_eq!(
        before_tree, after_tree,
        "predict_next_context_scoped must perform zero disk writes"
    );
}
