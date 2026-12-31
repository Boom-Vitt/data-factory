use panyaforge::brain::belief_revision::{
    assert_belief, assert_belief_scoped, beliefs_file, falsify_belief, falsify_belief_scoped,
    load_beliefs, noisy_or_update, query_beliefs, query_beliefs_scoped, reinforce_belief,
    reinforce_belief_scoped, revise_belief, AssertBeliefRequest, BeliefLedger, BeliefQuery,
    BeliefRecord, BeliefRevisionEventKind, BeliefStatus, FalsifyBeliefRequest,
    ReinforceBeliefRequest, ReviseBeliefRequest,
};
use panyaforge::brain::contradiction_matrix::{
    analyze_belief_contradictions_scoped, analyze_contradictions_scoped,
    analyze_memory_contradictions_scoped, analyze_store_contradictions_scoped, ClaimSourceKind,
    ConflictClass, ContradictionSeverity, ResolutionActionKind,
};
use panyaforge::brain::memory::remember;
use panyaforge::brain::types::{IdeaStatus, MemoryItem, MemoryKind, RememberRequest};
use panyaforge::config::StorePaths;
use std::collections::BTreeMap;
use tempfile::tempdir;

fn make_memory(id: &str, scope: &str, content: &str) -> MemoryItem {
    MemoryItem {
        id: id.to_string(),
        content: content.to_string(),
        namespace: scope.to_string(),
        importance: 0.80,
        created_at: "2026-04-01T00:00:00Z".to_string(),
        updated_at: "2026-04-01T00:00:00Z".to_string(),
        ..Default::default()
    }
}

fn make_belief(id: &str, scope: &str, topic_key: &str, statement: &str) -> BeliefRecord {
    BeliefRecord {
        id: id.to_string(),
        topic_key: topic_key.to_string(),
        statement: statement.to_string(),
        confidence: 0.82,
        source_reliability: 0.85,
        status: BeliefStatus::Active,
        derived_from: Vec::new(),
        evidence_ids: Vec::new(),
        scope: scope.to_string(),
        created_at: "2026-04-01T00:00:00Z".to_string(),
        updated_at: "2026-04-01T00:00:00Z".to_string(),
        source_agent: "tester".to_string(),
        supersedes: None,
        superseded_by: None,
        falsified_reason: None,
        stale_downstream: false,
        staleness_reasons: Vec::new(),
        valid_from: None,
        valid_until: None,
        pinned: false,
        tags: Vec::new(),
        audit_trail: Vec::new(),
    }
}

// ============================================================================
// Phase 57: Belief Revision & Epistemic Confidence Propagation
// ============================================================================

#[test]
fn phase57_belief_reinforcement_and_idempotency() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let created = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "gateway.port".to_string(),
            statement: "API gateway listens on port 7860".to_string(),
            confidence: Some(0.50),
            source_reliability: Some(0.80),
            evidence_ids: vec!["obs-1".to_string()],
            scope: Some("infra".to_string()),
            source_agent: Some("planner".to_string()),
            ..Default::default()
        },
    )
    .expect("assert belief");

    assert!(beliefs_file(&paths).exists());
    assert_eq!(created.status, BeliefStatus::Active);
    assert!((created.confidence - 0.50).abs() < 1e-6);

    // First corroboration via noisy-OR: 1 - (1 - 0.50) * (1 - 0.80 * 0.75) = 1 - 0.50 * 0.40 = 0.80
    let r1 = reinforce_belief(
        &paths,
        ReinforceBeliefRequest {
            belief_id: created.id.clone(),
            evidence_id: Some("obs-2".to_string()),
            evidence_confidence: 0.80,
            source_reliability: Some(0.75),
            actor: Some("monitor".to_string()),
            note: Some("Verified via health probe".to_string()),
        },
    )
    .expect("first reinforcement");

    assert!(!r1.evidence_already_recorded);
    assert!((r1.previous_confidence - 0.50).abs() < 1e-6);
    assert!((r1.new_confidence - 0.80).abs() < 1e-6);
    assert!((r1.belief.confidence - noisy_or_update(0.50, 0.80, 0.75)).abs() < 1e-6);
    assert!(r1.belief.evidence_ids.contains(&"obs-2".to_string()));
    assert!(!r1.explanation_en.is_empty());
    assert!(!r1.explanation_th.is_empty());

    // Duplicate evidence ID must be idempotent (no artificial inflation).
    let r_dup = reinforce_belief(
        &paths,
        ReinforceBeliefRequest {
            belief_id: created.id.clone(),
            evidence_id: Some("obs-2".to_string()),
            evidence_confidence: 0.99,
            source_reliability: Some(1.0),
            actor: Some("monitor".to_string()),
            note: None,
        },
    )
    .expect("duplicate reinforcement");
    assert!(r_dup.evidence_already_recorded);
    assert!((r_dup.new_confidence - 0.80).abs() < 1e-6);

    // Second independent corroboration increases confidence monotonically, bounded <= 1.0.
    let r2 = reinforce_belief(
        &paths,
        ReinforceBeliefRequest {
            belief_id: created.id.clone(),
            evidence_id: Some("obs-3".to_string()),
            evidence_confidence: 0.90,
            source_reliability: Some(0.90),
            actor: Some("auditor".to_string()),
            note: None,
        },
    )
    .expect("second reinforcement");
    assert!(r2.new_confidence > r1.new_confidence);
    assert!(r2.new_confidence <= 1.0);
    assert_eq!(r2.belief.audit_trail.len(), 3);
    assert_eq!(
        r2.belief.audit_trail.last().expect("last audit").kind,
        BeliefRevisionEventKind::Reinforced
    );
}

#[test]
fn phase57_revise_belief_supersedes_active_and_preserves_falsified_audit_trail() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // 1. Assert an initial belief and falsify it (dead-end warning on the topic).
    let dead = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "cache.backend".to_string(),
            statement: "Use local unindexed file cache".to_string(),
            confidence: Some(0.65),
            scope: Some("backend".to_string()),
            ..Default::default()
        },
    )
    .expect("assert dead");

    falsify_belief(
        &paths,
        FalsifyBeliefRequest {
            belief_id: dead.id.clone(),
            reason: "Caused severe disk I/O contention under load".to_string(),
            actor: Some("perf-bot".to_string()),
            evidence_ids: vec!["bench-1".to_string()],
            downstream_penalty: None,
        },
    )
    .expect("falsify dead");

    // 2. Assert active v1 belief on same topic_key.
    let v1 = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "cache.backend".to_string(),
            statement: "Use in-memory LRU cache with 256MB cap".to_string(),
            confidence: Some(0.75),
            scope: Some("backend".to_string()),
            ..Default::default()
        },
    )
    .expect("assert v1");

    // 3. Revise topic to v2: must supersede v1 and preserve `dead` as Falsified.
    let revised = revise_belief(
        &paths,
        ReviseBeliefRequest {
            topic_key: "cache.backend".to_string(),
            new_statement: "Use segmented pure-Rust LRU cache with 512MB cap".to_string(),
            confidence: Some(0.92),
            source_reliability: Some(0.95),
            evidence_ids: vec!["bench-2".to_string()],
            scope: Some("backend".to_string()),
            actor: Some("architect".to_string()),
            reason: Some("Doubled cache hit rate in benchmark".to_string()),
            ..Default::default()
        },
    )
    .expect("revise belief");

    assert_eq!(revised.new_belief.status, BeliefStatus::Active);
    assert_eq!(revised.superseded_belief_ids, vec![v1.id.clone()]);
    assert_eq!(revised.preserved_falsified_ids, vec![dead.id.clone()]);
    assert_eq!(revised.new_belief.supersedes.as_deref(), Some(v1.id.as_str()));

    // Verify full persisted audit trail.
    let all = load_beliefs(&paths).expect("load beliefs");
    let v1_after = all.iter().find(|b| b.id == v1.id).expect("v1 exists");
    assert_eq!(v1_after.status, BeliefStatus::Superseded);
    assert_eq!(
        v1_after.superseded_by.as_deref(),
        Some(revised.new_belief.id.as_str())
    );
    assert!(v1_after
        .audit_trail
        .iter()
        .any(|e| e.kind == BeliefRevisionEventKind::Superseded));

    let dead_after = all.iter().find(|b| b.id == dead.id).expect("dead preserved");
    assert_eq!(dead_after.status, BeliefStatus::Falsified);
    assert_eq!(dead_after.confidence, 0.0);

    // Reinforcing a Superseded or Falsified belief must fail cleanly.
    let err_sup = reinforce_belief(
        &paths,
        ReinforceBeliefRequest {
            belief_id: v1.id,
            evidence_id: None,
            evidence_confidence: 0.9,
            source_reliability: None,
            actor: None,
            note: None,
        },
    )
    .expect_err("cannot reinforce superseded");
    assert!(err_sup.to_string().contains("superseded"));

    let err_fal = reinforce_belief(
        &paths,
        ReinforceBeliefRequest {
            belief_id: dead.id,
            evidence_id: None,
            evidence_confidence: 0.9,
            source_reliability: None,
            actor: None,
            note: None,
        },
    )
    .expect_err("cannot reinforce falsified");
    assert!(err_fal.to_string().contains("falsified"));
}

#[test]
fn phase57_transitive_falsification_cascade_diamond_and_cycle_guard() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // Build diamond + deeper child + cross-scope bystander:
    // root -> left, root -> right, left + right -> join -> leaf
    let root = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "model.tokenizer".to_string(),
            statement: "Tokenizer supports 128k context cleanly".to_string(),
            confidence: Some(0.90),
            scope: Some("ml".to_string()),
            ..Default::default()
        },
    )
    .expect("root");

    let left = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "model.batching".to_string(),
            statement: "Batch size 16 fits in 24GB VRAM".to_string(),
            confidence: Some(0.85),
            derived_from: vec![root.id.clone()],
            scope: Some("ml".to_string()),
            ..Default::default()
        },
    )
    .expect("left");

    let right = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "model.chunking".to_string(),
            statement: "Use 4096-token RAG chunks".to_string(),
            confidence: Some(0.85),
            derived_from: vec![root.id.clone()],
            scope: Some("ml".to_string()),
            ..Default::default()
        },
    )
    .expect("right");

    let join = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "model.sla".to_string(),
            statement: "P95 inference latency stays under 400ms".to_string(),
            confidence: Some(0.80),
            derived_from: vec![left.id.clone(), right.id.clone()],
            scope: Some("ml".to_string()),
            ..Default::default()
        },
    )
    .expect("join");

    let leaf = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "model.cost".to_string(),
            statement: "Single GPU node handles peak traffic".to_string(),
            confidence: Some(0.76),
            derived_from: vec![join.id.clone()],
            scope: Some("ml".to_string()),
            ..Default::default()
        },
    )
    .expect("leaf");

    // Cross-scope belief referencing root.id must NOT be mutated by ml falsification.
    let other_scope = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "finance.budget".to_string(),
            statement: "Unrelated finance budget referencing root".to_string(),
            confidence: Some(0.88),
            derived_from: vec![root.id.clone()],
            scope: Some("finance".to_string()),
            ..Default::default()
        },
    )
    .expect("other scope");

    // Inject a cycle leaf -> left in persisted ledger to test cycle guard simultaneously with diamond!
    {
        let raw = std::fs::read_to_string(beliefs_file(&paths)).expect("read ledger");
        let mut ledger: BeliefLedger = serde_json::from_str(&raw).expect("parse ledger");
        if let Some(l) = ledger.beliefs.iter_mut().find(|b| b.id == left.id) {
            l.derived_from.push(leaf.id.clone());
        }
        std::fs::write(
            beliefs_file(&paths),
            serde_json::to_string_pretty(&ledger).expect("serialize"),
        )
        .expect("write cyclic ledger");
    }

    let res = falsify_belief(
        &paths,
        FalsifyBeliefRequest {
            belief_id: root.id.clone(),
            reason: "Tokenizer overflows positional embeddings above 32k".to_string(),
            actor: Some("qa-runner".to_string()),
            evidence_ids: vec!["eval-overflow".to_string()],
            downstream_penalty: Some(0.50),
        },
    )
    .expect("falsify root");

    assert_eq!(res.falsified_belief.status, BeliefStatus::Falsified);
    assert_eq!(res.falsified_belief.confidence, 0.0);
    // Exactly 4 downstream beliefs in scope `ml`, each penalized once (diamond does not double-penalize).
    assert_eq!(res.downstream_impacts.len(), 4);
    assert_eq!(res.cycles_detected, 1);

    let hop_of = |id: &str| {
        res.downstream_impacts
            .iter()
            .find(|i| i.belief_id == id)
            .expect("downstream impact")
    };
    assert_eq!(hop_of(&left.id).hop_distance, 1);
    assert_eq!(hop_of(&right.id).hop_distance, 1);
    assert_eq!(hop_of(&join.id).hop_distance, 2);
    assert_eq!(hop_of(&leaf.id).hop_distance, 3);

    // Hop 1 (left: 0.85 * 0.50 = 0.425 < 0.50 -> Disputed).
    assert_eq!(hop_of(&left.id).new_status, BeliefStatus::Disputed);
    assert!((hop_of(&left.id).new_confidence - 0.425).abs() < 1e-6);

    // Hop 3 (leaf: penalty = 0.50 * 0.75^2 = 0.28125 => 0.76 * 0.71875 = 0.54625).
    assert!((hop_of(&leaf.id).new_confidence - 0.54625).abs() < 1e-5);
    assert!(hop_of(&leaf.id).marked_stale);

    // Cross-scope bystander remained untouched.
    let fin_snap = query_beliefs(
        &paths,
        &BeliefQuery {
            scope: Some("finance".to_string()),
            include_inactive: true,
            ..Default::default()
        },
    )
    .expect("finance snap");
    assert_eq!(fin_snap.beliefs.len(), 1);
    assert_eq!(fin_snap.beliefs[0].id, other_scope.id);
    assert!(!fin_snap.beliefs[0].stale_downstream);
    assert!((fin_snap.beliefs[0].confidence - 0.88).abs() < 1e-6);

    // Stale-only query returns exactly the 4 downstream impacted beliefs in `ml`.
    let stale_snap = query_beliefs(
        &paths,
        &BeliefQuery {
            scope: Some("ml".to_string()),
            include_inactive: true,
            stale_only: true,
            ..Default::default()
        },
    )
    .expect("stale snap");
    assert_eq!(stale_snap.total_matched, 4);
    assert_eq!(stale_snap.falsified_count, 1);
    assert_eq!(stale_snap.stale_downstream_count, 4);
}

#[test]
fn phase57_secret_redaction_and_fail_closed_guest_isolation() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let db_secret = concat!(
        "Primary DB URL postgres",
        "://admin:UltraSecretPw99!@db.internal:5432/prod with key sk-",
        "proj-abcdefghijklmnopqrstuvwxyz123456"
    );

    let secret_belief = assert_belief_scoped(
        &paths,
        AssertBeliefRequest {
            topic_key: "db.connection".to_string(),
            statement: db_secret.to_string(),
            scope: Some("secret_ops".to_string()),
            ..Default::default()
        },
        Some(&["secret_ops".to_string()]),
    )
    .expect("assert in allowed scope");

    assert!(!secret_belief.statement.contains("UltraSecretPw99!"));
    assert!(!secret_belief.statement.contains("abcdefghijklmnopqrstuvwxyz"));
    assert!(secret_belief.statement.contains("[REDACTED]"));

    // Verify on-disk beliefs.json does not contain raw secrets either.
    let disk_json = std::fs::read_to_string(beliefs_file(&paths)).expect("read disk json");
    assert!(!disk_json.contains("UltraSecretPw99!"));
    assert!(!disk_json.contains("abcdefghijklmnopqrstuvwxyz"));

    // Fail-closed guest checks: empty allowlist fails closed.
    let empty_scopes: Vec<String> = Vec::new();
    assert!(query_beliefs_scoped(&paths, &BeliefQuery::default(), Some(&empty_scopes)).is_err());
    assert!(assert_belief_scoped(
        &paths,
        AssertBeliefRequest {
            topic_key: "x".to_string(),
            statement: "y".to_string(),
            ..Default::default()
        },
        Some(&empty_scopes),
    )
    .is_err());

    // Guest allowed only `public` cannot read, reinforce, or falsify `secret_ops`.
    let public_scopes = vec!["public".to_string()];
    let pub_snap = query_beliefs_scoped(&paths, &BeliefQuery::default(), Some(&public_scopes))
        .expect("public snapshot");
    assert_eq!(pub_snap.total_matched, 0);
    assert_eq!(pub_snap.active_count, 0);

    assert!(reinforce_belief_scoped(
        &paths,
        ReinforceBeliefRequest {
            belief_id: secret_belief.id.clone(),
            evidence_id: None,
            evidence_confidence: 0.9,
            source_reliability: None,
            actor: None,
            note: None,
        },
        Some(&public_scopes),
    )
    .is_err());

    assert!(falsify_belief_scoped(
        &paths,
        FalsifyBeliefRequest {
            belief_id: secret_belief.id,
            reason: "probe".to_string(),
            actor: None,
            evidence_ids: Vec::new(),
            downstream_penalty: None,
        },
        Some(&public_scopes),
    )
    .is_err());
}

// ============================================================================
// Phase 58: Semantic Contradiction Matrix & Resolution Playbooks
// ============================================================================

#[test]
fn phase58_detects_all_four_conflict_classes_across_en_and_th() {
    // 1. NumericMismatch (EN + TH: port 7860 vs 8080, timeout 30s vs 120s).
    let num_a = make_memory("m-port-a", "infra", "PanyaForge API port is 7860");
    let num_b = make_memory("m-port-b", "infra", "พอร์ตเซิร์ฟเวอร์ API คือ 8080");
    let to_a = make_memory("m-to-a", "infra", "Upstream HTTP timeout is 30s");
    let to_b = make_memory("m-to-b", "infra", "ไทม์เอาต์ HTTP คือ 120 วินาที");

    let num_report = analyze_memory_contradictions_scoped(
        &[num_a, num_b, to_a, to_b],
        Some("infra"),
        None,
    )
    .expect("numeric report");
    assert_eq!(num_report.total_contradictions, 2);
    assert!(num_report
        .entries
        .iter()
        .all(|e| e.conflict_class == ConflictClass::NumericMismatch));

    // 2. PolarityFlip (EN must/never, enable/disable & TH ต้อง/ห้าม, เปิด/ปิด, plus EN↔TH).
    let pol_en_a = make_memory("m-pol-en1", "pol", "Audit logging must be enabled");
    let pol_en_b = make_memory("m-pol-en2", "pol", "Never enable audit logging in dev");
    let pol_th_a = make_memory("m-pol-th1", "pol_th", "ต้องเปิดใช้งานแคชสำหรับฐานข้อมูล");
    let pol_th_b = make_memory("m-pol-th2", "pol_th", "ห้ามเปิดแคชสำหรับฐานข้อมูล");
    let pol_cross_a = make_memory("m-pol-x1", "pol_x", "Telemetry must be enabled in production");
    let pol_cross_b = make_memory("m-pol-x2", "pol_x", "ปิดการใช้งานเทเลเมทรีในโปรดักชัน");

    let pol_report = analyze_memory_contradictions_scoped(
        &[
            pol_en_a,
            pol_en_b,
            pol_th_a,
            pol_th_b,
            pol_cross_a,
            pol_cross_b,
        ],
        None,
        None,
    )
    .expect("polarity report");
    assert_eq!(pol_report.total_contradictions, 3);
    assert!(pol_report
        .entries
        .iter()
        .all(|e| e.conflict_class == ConflictClass::PolarityFlip));
    for entry in &pol_report.entries {
        assert!(!entry.explanation_en.is_empty());
        assert!(!entry.explanation_th.is_empty());
        assert!(entry.playbook.non_destructive);
        assert!(entry.playbook.preserves_falsified_records);
    }

    // 3. TemporalOverlap (overlapping active valid-time windows on BeliefRecord).
    let mut temp_a = make_belief(
        "bel-win-a",
        "release",
        "release.active_track",
        "Active release track is v0.6-lts",
    );
    temp_a.valid_from = Some("2026-01-01T00:00:00Z".to_string());
    temp_a.valid_until = Some("2026-08-01T00:00:00Z".to_string());

    let mut temp_b = make_belief(
        "bel-win-b",
        "release",
        "release.active_track",
        "Active release track is v0.7-canary",
    );
    temp_b.valid_from = Some("2026-05-01T00:00:00Z".to_string());
    temp_b.valid_until = Some("2026-12-01T00:00:00Z".to_string());

    let temp_report =
        analyze_belief_contradictions_scoped(&[temp_a, temp_b], Some("release"), None)
            .expect("temporal overlap report");
    assert_eq!(temp_report.total_contradictions, 1);
    assert_eq!(
        temp_report.entries[0].conflict_class,
        ConflictClass::TemporalOverlap
    );
    assert_eq!(
        temp_report.entries[0].playbook.primary_action,
        ResolutionActionKind::SplitTemporalWindows
    );
    assert!(temp_report.entries[0]
        .evidence_details
        .iter()
        .any(|d| d.contains("2026-05-01T00:00:00Z..2026-08-01T00:00:00Z")));

    // 4. PolicyConflict (standing rule Memory vs ordinary Belief across stores!).
    let mut standing_rule = make_memory(
        "mem-standing-auth",
        "security",
        "Standing policy: guest token authentication must be enabled on VPS",
    );
    standing_rule.pinned = true;
    standing_rule.kind = MemoryKind::Decision;
    standing_rule.tags = vec!["standing_rule".to_string()];

    let ordinary_belief = make_belief(
        "bel-fact-auth",
        "security",
        "vps.auth",
        "ห้ามเปิดการยืนยันตัวตนโทเคนบน VPS เพื่อทดสอบเร็วขึ้น",
    );

    let policy_report = analyze_contradictions_scoped(
        &[standing_rule],
        &[ordinary_belief],
        Some("security"),
        None,
    )
    .expect("policy report");
    assert_eq!(policy_report.total_contradictions, 1);
    let card = &policy_report.entries[0];
    assert_eq!(card.conflict_class, ConflictClass::PolicyConflict);
    assert_eq!(card.severity, ContradictionSeverity::Critical);
    assert_eq!(card.claim_a_source, ClaimSourceKind::Belief);
    assert_eq!(card.claim_b_source, ClaimSourceKind::Memory);
    assert_eq!(
        card.playbook.primary_action,
        ResolutionActionKind::KeepPinnedStandingRule
    );
    assert_eq!(
        card.playbook.recommended_keeper_id.as_deref(),
        Some("mem-standing-auth")
    );
    assert_eq!(
        card.playbook.recommended_supersede_id.as_deref(),
        Some("bel-fact-auth")
    );
}

#[test]
fn phase58_deterministic_ranking_preserves_falsified_and_redacts_secrets() {
    let mut rule = make_memory(
        "m-rule",
        "prod",
        concat!(
            "Standing policy: encryption must be enabled; never leak sk-",
            "proj-abcdefghijklmnopqrstuvwxyz123456"
        ),
    );
    rule.pinned = true;
    rule.kind = MemoryKind::Decision;
    rule.tags = vec!["standing_rule".to_string()];

    let fact = make_memory(
        "m-fact",
        "prod",
        concat!(
            "Encryption is disabled with Bearer ",
            "abcdefghij0123456789._~+/-=="
        ),
    );

    let num_a = make_memory("m-low-a", "prod", "Worker batch_size is 16");
    let mut num_b = make_memory("m-low-b", "prod", "Worker batch_size is 64");
    num_b.updated_at = "2026-04-10T00:00:00Z".to_string();

    let mut falsified_mem = make_memory("m-falsified", "prod", "Dead-end encryption shortcut");
    falsified_mem.idea_status = Some(IdeaStatus::Falsified);
    falsified_mem.falsified_reason = Some("Failed compliance check".to_string());

    let mut falsified_bel = make_belief(
        "bel-falsified",
        "prod",
        "prod.encryption",
        "Deprecated plaintext mode",
    );
    falsified_bel.status = BeliefStatus::Falsified;
    falsified_bel.confidence = 0.0;

    // Out-of-scope secret records must be strictly invisible to a `prod`-scoped guest.
    let other_a = make_memory("m-other-a", "hr", "Salary limit is 100000");
    let other_b = make_memory("m-other-b", "hr", "Salary limit is 200000");
    let mut other_falsified = make_memory("m-other-fal", "hr", "Old HR policy");
    other_falsified.idea_status = Some(IdeaStatus::Falsified);

    let memories = vec![
        rule,
        fact,
        num_a,
        num_b,
        falsified_mem,
        other_a,
        other_b,
        other_falsified,
    ];
    let beliefs = vec![falsified_bel];
    let prod_only = vec!["prod".to_string()];

    let r1 = analyze_contradictions_scoped(&memories, &beliefs, None, Some(&prod_only))
        .expect("run 1");
    let r2 = analyze_contradictions_scoped(&memories, &beliefs, None, Some(&prod_only))
        .expect("run 2");

    // Bit-identical deterministic entries across runs.
    assert_eq!(r1.entries, r2.entries);
    assert_eq!(r1.preserved_falsified_ids, r2.preserved_falsified_ids);
    assert_eq!(r1.total_contradictions, 2);

    // Ranked highest severity first: Critical PolicyConflict before Medium NumericMismatch.
    assert_eq!(r1.entries[0].conflict_class, ConflictClass::PolicyConflict);
    assert_eq!(r1.entries[0].severity, ContradictionSeverity::Critical);
    assert_eq!(r1.entries[1].conflict_class, ConflictClass::NumericMismatch);
    assert!(r1.entries[0].severity > r1.entries[1].severity);

    // Newer numeric memory `m-low-b` is recommended keeper; `m-low-a` is marked Superseded.
    assert_eq!(
        r1.entries[1].playbook.primary_action,
        ResolutionActionKind::MarkOlderSuperseded
    );
    assert_eq!(
        r1.entries[1].playbook.recommended_keeper_id.as_deref(),
        Some("m-low-b")
    );
    assert_eq!(
        r1.entries[1].playbook.recommended_supersede_id.as_deref(),
        Some("m-low-a")
    );

    // Preserved Falsified warnings strictly limited to `prod` (no `hr` leakage!).
    assert_eq!(
        r1.preserved_falsified_ids,
        vec!["bel-falsified".to_string(), "m-falsified".to_string()]
    );

    // Zero raw secret leakage anywhere in serialized report.
    let serialized = serde_json::to_string(&r1).expect("serialize report");
    assert!(!serialized.contains("abcdefghijklmnopqrstuvwxyz"));
    assert!(!serialized.contains("abcdefghij0123456789"));
    assert!(!serialized.contains("m-other-a"));
    assert!(!serialized.contains("m-other-fal"));
    assert!(serialized.contains("[REDACTED]"));

    // Fail-closed: requesting forbidden scope `hr` errors out.
    let err = analyze_contradictions_scoped(&memories, &beliefs, Some("hr"), Some(&prod_only))
        .expect_err("forbidden scope must fail closed");
    assert!(err.to_string().contains("forbidden scope"));
}

#[test]
fn phase57_58_integrated_store_contradiction_and_belief_revision_workflow() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // Store a MemoryItem specifying port 7860 and a BeliefRecord specifying port 8080.
    remember(
        &paths,
        RememberRequest {
            content: "Production gateway server runs on port 7860".to_string(),
            title: Some("Gateway Port".to_string()),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("vps".to_string()),
            metadata: BTreeMap::from([(
                "topic_key".to_string(),
                "vps.gateway.port".to_string(),
            )]),
            ..Default::default()
        },
    )
    .expect("remember port 7860");

    let bel = assert_belief(
        &paths,
        AssertBeliefRequest {
            topic_key: "vps.gateway.port".to_string(),
            statement: "พอร์ตของเซิร์ฟเวอร์เกตเวย์โปรดักชันคือ 8080".to_string(),
            confidence: Some(0.85),
            scope: Some("vps".to_string()),
            ..Default::default()
        },
    )
    .expect("assert belief port 8080");

    let before = analyze_store_contradictions_scoped(&paths, Some("vps"), None)
        .expect("store contradiction scan before revision");
    assert_eq!(before.total_contradictions, 1);
    assert_eq!(
        before.entries[0].conflict_class,
        ConflictClass::NumericMismatch
    );

    // Resolve non-destructively via Phase 57 `revise_belief` to match port 7860.
    let rev = revise_belief(
        &paths,
        ReviseBeliefRequest {
            topic_key: "vps.gateway.port".to_string(),
            new_statement: "พอร์ตของเซิร์ฟเวอร์เกตเวย์โปรดักชันคือ 7860".to_string(),
            confidence: Some(0.95),
            scope: Some("vps".to_string()),
            actor: Some("ops-resolver".to_string()),
            reason: Some("Aligned belief with live systemd port 7860".to_string()),
            ..Default::default()
        },
    )
    .expect("revise to 7860");
    assert_eq!(rev.superseded_belief_ids, vec![bel.id]);

    // Re-running store contradiction matrix now shows ZERO active contradictions!
    let after = analyze_store_contradictions_scoped(&paths, Some("vps"), None)
        .expect("store contradiction scan after revision");
    assert_eq!(after.total_contradictions, 0);
}
