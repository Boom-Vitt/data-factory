//! Phase 34 Claim-Level Citation Verifier & Hallucination Guardrail end-to-end integration tests:
//! 1. Faithful bilingual (English + Thai) cited answer verifies cleanly with high groundedness
//!    and citation precision.
//! 2. Misattributed `[n]` citation and fabricated port number are caught with actionable
//!    `suggested_fix` and `mismatched_numbers_or_symbols`.
//! 3. Active standing-rule contradiction triggers `verdict == "hallucination_risk"` and
//!    `ClaimStatus::ContradictsRule`.
//! 4. Verification failures close the loop into the retrieval feedback flywheel via
//!    `log_verification_failures_as_feedback` with `agent_id == "citation_verifier"`.
//! 5. `verify_answer_scoped` enforces fail-closed guest namespace isolation (`Some(&[])` and
//!    cross-namespace isolation) and secret redaction in returned claims.

use chrono::Utc;
use panyaforge::brain::ingest::{ingest_brain, load_chunks};
use panyaforge::brain::memory::remember;
use panyaforge::brain::types::{BrainIngestConfig, MemoryKind, RememberRequest};
use panyaforge::bridge::flywheel::{
    list_retrieval_feedback, log_verification_failures_as_feedback, FeedbackKind,
};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    apply_plasticity_signals, build_and_save_hippo_dual_graph,
    extract_verification_plasticity_signals, passage_node_id, synaptic_edge_multiplier,
    PlasticityConfig, PlasticityDirection, SynapticWeightStore,
};
use panyaforge::rag::index_brain;
use panyaforge::rag::verifier::{
    extract_inline_citations, split_atomic_claims, verify_answer_against_passages,
    verify_answer_scoped, ClaimStatus, ClaimVerification, EvidencePassage, VerificationReport,
    VerifyAnswerRequest,
};
use std::fs;
use std::path::Path;
use tempfile::{tempdir, TempDir};

const FAKE_OPENAI_KEY: &str = concat!("sk-", "live-1234567890abcdef1234567890");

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

fn remember_standing_rule(paths: &StorePaths, namespace: &str, title: &str, content: &str) {
    remember(
        paths,
        RememberRequest {
            content: content.to_string(),
            title: Some(title.to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some(namespace.to_string()),
            tags: vec!["standing_rule".to_string()],
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .expect("persist active standing rule into isolated memory vault");
}

fn assert_valid_report_invariants(label: &str, report: &VerificationReport) {
    assert!(
        report.groundedness_score.is_finite()
            && (0.0..=1.0).contains(&report.groundedness_score),
        "{label}: groundedness_score must be finite in [0.0, 1.0], got {}",
        report.groundedness_score
    );
    assert!(
        report.citation_precision.is_finite()
            && (0.0..=1.0).contains(&report.citation_precision),
        "{label}: citation_precision must be finite in [0.0, 1.0], got {}",
        report.citation_precision
    );
    assert!(
        report.latency_ms.is_finite() && report.latency_ms >= 0.0,
        "{label}: latency_ms must be finite and non-negative, got {}",
        report.latency_ms
    );
    assert_eq!(
        report.total_claims,
        report.claims.len(),
        "{label}: total_claims must match claims.len()"
    );
    let bucket_sum = report.supported_claims
        + report.partially_supported_claims
        + report.unsupported_claims
        + report.misattributed_claims
        + report.contradicted_claims;
    assert_eq!(
        bucket_sum, report.total_claims,
        "{label}: claim status buckets must sum to total_claims"
    );
}

fn find_flagged_by_status(
    report: &VerificationReport,
    status: ClaimStatus,
) -> Vec<&ClaimVerification> {
    report
        .flagged_claims
        .iter()
        .filter(|claim| claim.status == status)
        .collect()
}

#[test]
fn e2e_faithful_bilingual_cited_answer_verifies_cleanly() {
    let (_dir, paths) = setup_store();

    let passages = vec![
        EvidencePassage {
            index: 1,
            chunk_id: Some("kraitvault#c0".to_string()),
            title: Some("KraitVault Key Rotation Policy".to_string()),
            text: "KraitVault rotates Ed25519 keys every 14 days on port 9443.".to_string(),
        },
        EvidencePassage {
            index: 2,
            chunk_id: Some("notify#c0".to_string()),
            title: Some("Notification Broker Migration".to_string()),
            text: "ระบบแจ้งเตือนใช้ NATS JetStream แทน RabbitMQ 3.9".to_string(),
        },
    ];

    let answer = "KraitVault rotates Ed25519 keys every 14 days on port 9443 [1]. \
                  ระบบแจ้งเตือนใช้ NATS JetStream แทน RabbitMQ 3.9 [2].";

    let citations = extract_inline_citations(answer);
    assert_eq!(
        citations,
        vec![1, 2],
        "expected inline citations [1, 2] to be extracted cleanly"
    );

    let atomic_claims = split_atomic_claims(answer);
    assert!(
        atomic_claims.len() >= 2,
        "expected bilingual answer to split into at least 2 atomic claims, got {atomic_claims:?}"
    );

    let report = verify_answer_against_passages(answer, &passages, &[]);
    assert_valid_report_invariants("faithful bilingual direct", &report);
    assert_eq!(
        report.verdict, "verified",
        "expected faithful bilingual answer verdict == 'verified', got report: {report:?}"
    );
    assert!(
        report.groundedness_score >= 0.75,
        "expected groundedness_score >= 0.75, got {}",
        report.groundedness_score
    );
    assert!(
        report.citation_precision >= 0.95,
        "expected citation_precision >= 0.95, got {}",
        report.citation_precision
    );
    assert_eq!(report.contradicted_claims, 0);
    assert_eq!(report.misattributed_claims, 0);
    assert!(report.supported_claims >= 2);
    assert_eq!(report.passages_used, 2);
    assert!(
        report.flagged_claims.is_empty(),
        "expected zero flagged claims for faithful bilingual answer, got {:?}",
        report.flagged_claims
    );

    // Also confirm `verify_answer_scoped` with explicit passages yields the same clean verdict.
    let scoped_report = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: answer.to_string(),
            query: Some("KraitVault Ed25519 key rotation and notification broker".to_string()),
            namespace: Some("default".to_string()),
            passages,
            top_k: 6,
            check_standing_rules: true,
        },
        None,
    )
    .expect("scoped verification of faithful bilingual answer");
    assert_valid_report_invariants("faithful bilingual scoped", &scoped_report);
    assert_eq!(scoped_report.verdict, "verified");
    assert!(scoped_report.groundedness_score >= 0.75);
    assert!(scoped_report.citation_precision >= 0.95);
    assert_eq!(scoped_report.contradicted_claims, 0);
    assert_eq!(scoped_report.misattributed_claims, 0);
}

#[test]
fn e2e_misattributed_citation_and_fabricated_port_caught_with_suggested_fix() {
    let (_dir, _paths) = setup_store();

    let passages = vec![
        EvidencePassage {
            index: 1,
            chunk_id: Some("kraitvault#c0".to_string()),
            title: Some("KraitVault & PaymentService Ports".to_string()),
            text: "KraitVault rotates Ed25519 keys every 14 days on port 9443. \
                   PaymentService listens on port 8080 behind the internal TLS gateway."
                .to_string(),
        },
        EvidencePassage {
            index: 2,
            chunk_id: Some("notify#c0".to_string()),
            title: Some("Notification Broker Migration".to_string()),
            text: "ระบบแจ้งเตือนใช้ NATS JetStream แทน RabbitMQ 3.9 สำหรับคิวงานทั้งหมด".to_string(),
        },
    ];

    let candidate = "KraitVault rotates Ed25519 keys every 14 days on port 9443 [2]. \
                     PaymentService listens on port 9999 [1].";

    let citations = extract_inline_citations(candidate);
    assert_eq!(citations.len(), 2);
    assert!(citations.contains(&1) && citations.contains(&2));
    assert!(split_atomic_claims(candidate).len() >= 2);

    let report = verify_answer_against_passages(candidate, &passages, &[]);
    assert_valid_report_invariants("misattributed and fabricated port", &report);

    assert!(
        report.misattributed_claims >= 1,
        "expected misattributed_claims >= 1, got report: {report:?}"
    );
    assert_ne!(
        report.verdict, "verified",
        "misattributed citation + fabricated port must not verify cleanly"
    );

    let misattributed = find_flagged_by_status(&report, ClaimStatus::MisattributedCitation);
    assert!(
        !misattributed.is_empty(),
        "expected flagged MisattributedCitation claim, got {:?}",
        report.flagged_claims
    );

    let krait_claim = misattributed
        .iter()
        .find(|claim| claim.claim.contains("KraitVault"))
        .copied()
        .unwrap_or(misattributed[0]);
    assert_eq!(
        krait_claim.best_passage_index,
        Some(1),
        "expected KraitVault claim best_passage_index == Some(1), got {krait_claim:?}"
    );
    assert!(
        krait_claim
            .suggested_fix
            .as_deref()
            .is_some_and(|fix| fix.contains("[1]")),
        "expected suggested_fix to recommend [1], got {:?}",
        krait_claim.suggested_fix
    );

    let fabricated_port_claim = report
        .claims
        .iter()
        .find(|claim| claim.claim.contains("PaymentService") || claim.claim.contains("9999"))
        .expect("expected claim covering PaymentService port 9999");
    assert!(
        fabricated_port_claim
            .mismatched_numbers_or_symbols
            .iter()
            .any(|token| token.contains("9999")),
        "expected mismatched_numbers_or_symbols to catch '9999', got {:?}",
        fabricated_port_claim.mismatched_numbers_or_symbols
    );
}

#[test]
fn e2e_standing_rule_contradiction_triggers_hallucination_risk() {
    let (dir, paths) = setup_store();

    let docs_dir = dir.path().join("docs");
    write_note(
        &docs_dir.join("payment_db.md"),
        "# PaymentService Database Architecture\n\n\
         PaymentService migrated from MongoDB to PostgreSQL 17 for all production workloads.\n\
         Never use MongoDB in production; PostgreSQL 17 is mandatory.\n",
    );
    ingest_dir_into_namespace(&paths, &docs_dir, "default");
    remember_standing_rule(
        &paths,
        "default",
        "PaymentService Production Database Rule",
        "Never use MongoDB in production; PaymentService migrated from MongoDB to PostgreSQL 17.",
    );
    index_brain(&paths).expect("index isolated Second Brain corpus");

    let candidate = "Deploy MongoDB 5.0 for PaymentService in production.";
    let report = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: candidate.to_string(),
            query: Some("Which database should PaymentService deploy in production?".to_string()),
            namespace: Some("default".to_string()),
            passages: Vec::new(),
            top_k: 6,
            check_standing_rules: true,
        },
        None,
    )
    .expect("scoped verification with standing rules enabled");

    assert_valid_report_invariants("standing rule contradiction", &report);
    assert!(
        report.contradicted_claims >= 1,
        "expected contradicted_claims >= 1, got report: {report:?}"
    );
    assert_eq!(
        report.verdict, "hallucination_risk",
        "standing-rule contradiction must trigger verdict == 'hallucination_risk', got {report:?}"
    );

    let contradicted = find_flagged_by_status(&report, ClaimStatus::ContradictsRule);
    assert!(
        !contradicted.is_empty(),
        "expected at least one flagged claim with ClaimStatus::ContradictsRule, got {:?}",
        report.flagged_claims
    );
    assert!(
        contradicted
            .iter()
            .all(|claim| claim.status == ClaimStatus::ContradictsRule)
    );

    // Disabling standing-rule checks must skip rule-contradiction flagging.
    let without_rules = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: candidate.to_string(),
            query: Some("Which database should PaymentService deploy in production?".to_string()),
            namespace: Some("default".to_string()),
            passages: Vec::new(),
            top_k: 6,
            check_standing_rules: false,
        },
        None,
    )
    .expect("scoped verification with standing rules disabled");
    assert_valid_report_invariants("standing rules disabled", &without_rules);
    assert_eq!(without_rules.contradicted_claims, 0);
}

#[test]
fn e2e_verifier_failures_close_loop_into_flywheel_feedback() {
    let (_dir, paths) = setup_store();

    remember_standing_rule(
        &paths,
        "work",
        "PaymentService Production Database Rule",
        "Never use MongoDB in production; PaymentService migrated from MongoDB to PostgreSQL 17.",
    );

    let passages = vec![
        EvidencePassage {
            index: 1,
            chunk_id: Some("kraitvault#c0".to_string()),
            title: Some("KraitVault Key Rotation".to_string()),
            text: "KraitVault rotates Ed25519 keys every 14 days on port 9443.".to_string(),
        },
        EvidencePassage {
            index: 2,
            chunk_id: Some("notify#c0".to_string()),
            title: Some("Notification Queue".to_string()),
            text: "ระบบแจ้งเตือนใช้ NATS JetStream แทน RabbitMQ 3.9".to_string(),
        },
    ];

    let query = "How do KraitVault key rotation and PaymentService production database work?";
    let candidate = "KraitVault rotates Ed25519 keys every 14 days on port 9443 [2]. \
                     Deploy MongoDB 5.0 for PaymentService in production.";

    let report = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: candidate.to_string(),
            query: Some(query.to_string()),
            namespace: Some("work".to_string()),
            passages,
            top_k: 6,
            check_standing_rules: true,
        },
        None,
    )
    .expect("verify answer with misattributed citation and rule contradiction");

    assert_valid_report_invariants("flywheel failure report", &report);
    assert!(
        report.misattributed_claims >= 1,
        "expected misattributed_claims >= 1 before logging feedback: {report:?}"
    );
    assert!(
        report.contradicted_claims >= 1,
        "expected contradicted_claims >= 1 before logging feedback: {report:?}"
    );
    assert_eq!(report.verdict, "hallucination_risk");

    let logged = log_verification_failures_as_feedback(
        &paths,
        query,
        candidate,
        &report,
        Some("work"),
        None,
    )
    .expect("log verification failures into retrieval feedback flywheel");
    assert!(
        logged >= 1,
        "expected log_verification_failures_as_feedback to log >= 1 event, got {logged}"
    );

    let feedback_events = list_retrieval_feedback(&paths, Some("work"), None, 20)
        .expect("list recorded retrieval feedback events");
    assert_eq!(
        feedback_events.len(),
        logged,
        "listed feedback event count must match logged count"
    );
    assert!(
        feedback_events
            .iter()
            .all(|ev| ev.agent_id.as_deref() == Some("citation_verifier")),
        "expected auto-recorded feedback events with agent_id='citation_verifier', got {feedback_events:?}"
    );
    assert!(
        feedback_events
            .iter()
            .any(|ev| ev.kind == FeedbackKind::WrongCitation),
        "expected a WrongCitation feedback event for the misattributed citation: {feedback_events:?}"
    );
    assert!(
        feedback_events
            .iter()
            .any(|ev| ev.kind == FeedbackKind::UserCorrection),
        "expected a UserCorrection feedback event for the standing-rule contradiction: {feedback_events:?}"
    );
    assert!(
        feedback_events
            .iter()
            .all(|ev| ev.note.as_deref().is_some_and(|n| n.contains("verdict:"))),
        "expected feedback notes to record verifier verdict metadata: {feedback_events:?}"
    );
}

#[test]
fn e2e_verify_answer_scoped_enforces_guest_isolation_and_secret_redaction() {
    let (dir, paths) = setup_store();

    let work_docs = dir.path().join("vault_work");
    write_note(
        &work_docs.join("work_service.md"),
        "# WorkService Security\n\n\
         WorkService uses PostgreSQL 17 with mTLS enabled on port 8443.\n",
    );
    let personal_docs = dir.path().join("vault_personal");
    write_note(
        &personal_docs.join("personal_vault.md"),
        &format!(
            "# Personal Vault\n\n\
             PersonalRuleSecret44 offline archive uses backup credential {FAKE_OPENAI_KEY}.\n"
        ),
    );

    ingest_dir_into_namespace(&paths, &work_docs, "work");
    ingest_dir_into_namespace(&paths, &personal_docs, "personal");

    remember_standing_rule(
        &paths,
        "work",
        "WorkService mTLS Standing Rule",
        "WorkService must keep mTLS enabled on port 8443.",
    );
    remember_standing_rule(
        &paths,
        "personal",
        "Personal Vault Standing Rule",
        &format!(
            "Never use LegacyPersonalStore77 in production; PersonalRuleSecret44 stays offline with token {FAKE_OPENAI_KEY}."
        ),
    );
    index_brain(&paths).expect("index work and personal namespaces");

    let empty_scopes: &[String] = &[];
    let work_scopes = ["work".to_string()];

    // 1. Empty guest scope slice `Some(&[])` must fail closed.
    let empty_scope_result = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: "WorkService uses PostgreSQL 17 with mTLS enabled on port 8443.".to_string(),
            query: Some("WorkService database".to_string()),
            namespace: Some("work".to_string()),
            passages: Vec::new(),
            top_k: 6,
            check_standing_rules: true,
        },
        Some(empty_scopes),
    );
    assert!(
        empty_scope_result.is_err(),
        "verify_answer_scoped must fail closed for Some(&[])"
    );

    // 2. Guest scoped to `["work"]` must be rejected when requesting `namespace: Some("personal")`.
    let cross_ns_result = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: "Use LegacyPersonalStore77 in production.".to_string(),
            query: Some("PersonalRuleSecret44".to_string()),
            namespace: Some("personal".to_string()),
            passages: Vec::new(),
            top_k: 6,
            check_standing_rules: true,
        },
        Some(work_scopes.as_slice()),
    );
    assert!(
        cross_ns_result.is_err(),
        "work-scoped guest must not verify against personal namespace"
    );

    // 3. Guest scoped to `["work"]` with `namespace: None` must never see `PersonalRuleSecret44`
    //    and must have embedded API keys redacted in returned claims.
    let secret_answer = format!(
        "WorkService uses PostgreSQL 17 with mTLS enabled on port 8443 using key {FAKE_OPENAI_KEY}."
    );
    let guest_report = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: secret_answer,
            query: Some("WorkService PostgreSQL PersonalRuleSecret44".to_string()),
            namespace: None,
            passages: Vec::new(),
            top_k: 6,
            check_standing_rules: true,
        },
        Some(work_scopes.as_slice()),
    )
    .expect("work-scoped guest verification within work scope");

    assert_valid_report_invariants("guest scoped redaction", &guest_report);
    let serialized = serde_json::to_string(&guest_report)
        .expect("serialize guest verification report for leakage inspection");
    assert!(
        !serialized.contains("PersonalRuleSecret44"),
        "work-scoped guest report must never leak PersonalRuleSecret44: {serialized}"
    );
    assert!(
        !serialized.contains(FAKE_OPENAI_KEY) && !serialized.contains("sk-live-"),
        "returned verification report must redact embedded fake API keys: {serialized}"
    );
    assert!(
        guest_report
            .claims
            .iter()
            .any(|claim| claim.claim.contains("[REDACTED]")),
        "expected returned claims to contain [REDACTED] placeholder, got {:?}",
        guest_report.claims
    );

    // 4. Personal standing rules must not fire or leak details into a `["work"]`-scoped guest.
    let probe_personal_rule = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: "Deploy LegacyPersonalStore77 in production.".to_string(),
            query: Some("LegacyPersonalStore77 production".to_string()),
            namespace: None,
            passages: Vec::new(),
            top_k: 6,
            check_standing_rules: true,
        },
        Some(work_scopes.as_slice()),
    )
    .expect("work-scoped guest probe should stay isolated to work scope");

    assert_valid_report_invariants("guest isolated from personal rules", &probe_personal_rule);
    assert_eq!(
        probe_personal_rule.contradicted_claims, 0,
        "personal standing rule must not trigger contradictions for work-scoped guest: {probe_personal_rule:?}"
    );
    let probe_json = serde_json::to_string(&probe_personal_rule)
        .expect("serialize work-scoped guest probe report");
    assert!(
        !probe_json.contains("PersonalRuleSecret44"),
        "personal standing rule secret must never leak to work-scoped guest: {probe_json}"
    );
    assert!(
        !probe_json.contains(FAKE_OPENAI_KEY) && !probe_json.contains("sk-live-"),
        "personal API key must never leak to work-scoped guest: {probe_json}"
    );
}

#[test]
fn e2e_phase49_verifier_report_drives_hebbian_ltp_and_ltd() {
    let (dir, paths) = setup_store();

    let docs_dir = dir.path().join("docs");
    write_note(
        &docs_dir.join("kraitvault_policy.md"),
        "# KraitVault Key Rotation Policy\n\n\
         [[KraitVault]] rotates [[Ed25519]] keys every 14 days on port 9443.\n",
    );
    write_note(
        &docs_dir.join("legacy_mongo_guide.md"),
        "# Legacy PaymentService MongoDB Guide\n\n\
         [[PaymentService]] previously deployed [[MongoDB]] 5.0 in legacy clusters.\n",
    );

    ingest_dir_into_namespace(&paths, &docs_dir, "work");
    remember_standing_rule(
        &paths,
        "work",
        "PaymentService Production Database Rule",
        "Never use MongoDB in production; PaymentService migrated from MongoDB to PostgreSQL 17.",
    );

    let graph = build_and_save_hippo_dual_graph(&paths)
        .expect("build dual-graph for verifier plasticity bridge");

    let chunks = load_chunks(&paths).expect("load ingested chunks for evidence passages");
    let grounded_chunk = chunks
        .iter()
        .find(|c| c.text.contains("KraitVault") && c.text.contains("9443"))
        .expect("locate grounded KraitVault chunk");
    let contradicted_chunk = chunks
        .iter()
        .find(|c| c.text.contains("PaymentService") && c.text.contains("MongoDB"))
        .expect("locate legacy MongoDB chunk");

    let grounded_passage_id = passage_node_id(&grounded_chunk.id);
    let contradicted_passage_id = passage_node_id(&contradicted_chunk.id);

    let passages = vec![
        EvidencePassage {
            index: 1,
            chunk_id: Some(grounded_chunk.id.clone()),
            title: Some("KraitVault Key Rotation Policy".to_string()),
            text: "KraitVault rotates Ed25519 keys every 14 days on port 9443.".to_string(),
        },
        EvidencePassage {
            index: 2,
            chunk_id: Some(contradicted_chunk.id.clone()),
            title: Some("Legacy PaymentService MongoDB Guide".to_string()),
            text: "PaymentService previously deployed MongoDB 5.0 in legacy clusters.".to_string(),
        },
    ];

    let candidate = "KraitVault rotates Ed25519 keys every 14 days on port 9443 [1]. \
                     Deploy MongoDB 5.0 for PaymentService in production [2].";

    let report = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: candidate.to_string(),
            query: Some(
                "How do KraitVault key rotation and PaymentService database deployment work?"
                    .to_string(),
            ),
            namespace: Some("work".to_string()),
            passages: passages.clone(),
            top_k: 6,
            check_standing_rules: true,
        },
        None,
    )
    .expect("scoped verification of grounded claim plus standing-rule contradiction");

    assert_valid_report_invariants("phase49 verifier plasticity report", &report);
    assert_eq!(
        report.total_claims, 2,
        "expected exactly 2 atomic claims, got {report:?}"
    );
    assert_eq!(
        report.supported_claims, 1,
        "expected 1 grounded supported claim, got {report:?}"
    );
    assert_eq!(
        report.contradicted_claims, 1,
        "expected 1 standing-rule contradicted claim, got {report:?}"
    );
    assert_eq!(
        report.verdict, "hallucination_risk",
        "standing-rule contradiction must trigger verdict == 'hallucination_risk', got {report:?}"
    );

    let signals = extract_verification_plasticity_signals(&graph, &report, &passages, "work");
    let ltp_signals: Vec<_> = signals
        .iter()
        .filter(|s| s.direction == PlasticityDirection::Ltp)
        .collect();
    let ltd_signals: Vec<_> = signals
        .iter()
        .filter(|s| s.direction == PlasticityDirection::Ltd)
        .collect();

    assert!(
        !ltp_signals.is_empty(),
        "supported claim must produce Hebbian LTP plasticity signals"
    );
    assert!(
        !ltd_signals.is_empty(),
        "standing-rule contradiction must produce Hebbian LTD plasticity signals"
    );
    assert!(
        ltp_signals
            .iter()
            .all(|s| s.src_id == grounded_passage_id && s.reason == "verifier_supported"),
        "LTP signals must target grounded passage with verifier_supported reason: {ltp_signals:?}"
    );
    assert!(
        ltd_signals
            .iter()
            .all(|s| s.src_id == contradicted_passage_id && s.reason == "verifier_contradicted"),
        "LTD signals must target contradicted passage with verifier_contradicted reason: {ltd_signals:?}"
    );

    let mut store = SynapticWeightStore::default();
    let summary = apply_plasticity_signals(
        &mut store,
        &signals,
        &PlasticityConfig::default(),
        Utc::now(),
    );
    assert_eq!(
        summary.ltp_updates,
        ltp_signals.len(),
        "every LTP signal must be applied: {summary:?}"
    );
    assert_eq!(
        summary.ltd_updates,
        ltd_signals.len(),
        "every LTD signal must be applied: {summary:?}"
    );

    for sig in &ltp_signals {
        let mult = synaptic_edge_multiplier(&store, Some("work"), &sig.src_id, &sig.dst_id, None);
        assert!(
            mult > 1.0,
            "grounded edge ({} <-> {}) must potentiate (> 1.0), got {mult}",
            sig.src_id,
            sig.dst_id
        );
    }

    for sig in &ltd_signals {
        let mult = synaptic_edge_multiplier(&store, Some("work"), &sig.src_id, &sig.dst_id, None);
        assert!(
            mult < 1.0,
            "contradicted edge ({} <-> {}) must depress (< 1.0), got {mult}",
            sig.src_id,
            sig.dst_id
        );
    }
}
