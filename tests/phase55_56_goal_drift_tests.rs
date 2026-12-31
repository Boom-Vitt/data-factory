//! Integration tests for Phase 55 (Hierarchical Goal Decomposition DAG & Progress Tracker)
//! and Phase 56 (Adaptive Topic-Anchor & Multi-Turn Drift Guard v2).

use panyaforge::brain::drift_guard::{
    drift_guard_path, evaluate_turn_scoped, get_drift_session_scoped, list_drift_sessions_scoped,
    register_topic_anchor, reset_drift_session_scoped, DriftGuardConfig, PullbackTier,
    TopicAnchorRequest, TurnRole,
};
use panyaforge::brain::goal_dag::{
    add_dependency, add_goal, add_goals_batch, claim_goal, complete_goal,
    compute_critical_path_scoped, compute_progress_summary_scoped, fail_goal, get_goal_scoped,
    goal_dag_path, list_goals_scoped, plan_execution_waves_scoped, release_goal, skip_goal,
    update_goal_progress, GoalCreateRequest, GoalStatus,
};
use panyaforge::config::StorePaths;
use tempfile::TempDir;

fn setup_store() -> (TempDir, StorePaths) {
    let dir = TempDir::new().expect("create temp store dir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");
    (dir, paths)
}

// ============================================================================
// Phase 55: Hierarchical Goal Decomposition DAG & Progress Tracker
// ============================================================================

#[test]
fn phase55_persists_goal_dag_and_rejects_cycles_before_mutating_state() {
    let (_dir, paths) = setup_store();

    // Batch with a 3-node cycle must fail atomically and leave disk untouched.
    let cyclic_batch = add_goals_batch(
        &paths,
        vec![
            GoalCreateRequest {
                id: Some("g1".into()),
                title: "Step 1".into(),
                depends_on: vec!["g3".into()],
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("g2".into()),
                title: "Step 2".into(),
                depends_on: vec!["g1".into()],
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("g3".into()),
                title: "Step 3".into(),
                depends_on: vec!["g2".into()],
                ..Default::default()
            },
        ],
        None,
    );
    assert!(cyclic_batch.is_err());
    assert!(cyclic_batch
        .unwrap_err()
        .to_string()
        .contains("cyclic goal dependency"));
    assert!(list_goals_scoped(&paths, None, None).unwrap().is_empty());

    // Add valid acyclic chain: design -> build -> verify.
    add_goals_batch(
        &paths,
        vec![
            GoalCreateRequest {
                id: Some("design".into()),
                title: "Design schema".into(),
                scope: Some("core".into()),
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("build".into()),
                title: "Implement core".into(),
                scope: Some("core".into()),
                depends_on: vec!["design".into()],
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("verify".into()),
                title: "Run verification".into(),
                scope: Some("core".into()),
                depends_on: vec!["build".into()],
                ..Default::default()
            },
        ],
        None,
    )
    .unwrap();

    // Persisted under `<store>/brain/goal_dag.json`.
    let persisted_file = goal_dag_path(&paths);
    assert!(persisted_file.is_file());
    assert!(persisted_file.ends_with("brain/goal_dag.json"));

    // Attempting to close the cycle (`design -> verify`) must fail deterministically.
    let err1 = add_dependency(&paths, "design", "verify", None).unwrap_err();
    let err2 = add_dependency(&paths, "design", "verify", None).unwrap_err();
    assert_eq!(
        err1.to_string(),
        err2.to_string(),
        "cycle error witness must be deterministic across calls"
    );
    assert!(err1.to_string().contains("cyclic goal dependency"));

    // Parent-hierarchy cycle (`design.parent = verify`, `verify.parent = design`) rejected.
    add_goal(
        &paths,
        GoalCreateRequest {
            id: Some("verify".into()),
            title: "Run verification".into(),
            scope: Some("core".into()),
            parent_id: Some("design".into()),
            depends_on: vec!["build".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let parent_cycle = add_goal(
        &paths,
        GoalCreateRequest {
            id: Some("design".into()),
            title: "Design schema".into(),
            scope: Some("core".into()),
            parent_id: Some("verify".into()),
            ..Default::default()
        },
        None,
    );
    assert!(parent_cycle.is_err());
    assert!(parent_cycle
        .unwrap_err()
        .to_string()
        .contains("cyclic goal parent hierarchy"));

    // Verify original `design` node was NOT mutated.
    let design = get_goal_scoped(&paths, "design", None).unwrap().unwrap();
    assert!(design.depends_on.is_empty());
    assert!(design.parent_id.is_none());
    assert_eq!(design.status, GoalStatus::Ready);
}

#[test]
fn phase55_parallel_wave_grouping_critical_path_and_weighted_rollup() {
    let (_dir, paths) = setup_store();

    // Diamond DAG with overlapping resource_keys in wave 0 to test non-overlapping wave packing:
    //   a (weight 2.0, res: src/a.rs)
    //   b (weight 1.0, res: src/b.rs)
    //   c (weight 3.0, res: src/a.rs) -> conflicts with `a`, must defer to next wave!
    //   d (weight 6.0, depends_on: [a])
    //   e (weight 2.0, depends_on: [b, c])
    //   f (weight 4.0, depends_on: [d, e])
    add_goals_batch(
        &paths,
        vec![
            GoalCreateRequest {
                id: Some("a".into()),
                title: "Build index".into(),
                weight: Some(2.0),
                resource_keys: vec!["src/a.rs".into()],
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("b".into()),
                title: "Write docs".into(),
                weight: Some(1.0),
                resource_keys: vec!["src/b.rs".into()],
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("c".into()),
                title: "Tune index".into(),
                weight: Some(3.0),
                resource_keys: vec!["src/a.rs".into()],
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("d".into()),
                title: "Train ranker".into(),
                depends_on: vec!["a".into()],
                weight: Some(6.0),
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("e".into()),
                title: "Audit docs".into(),
                depends_on: vec!["b".into(), "c".into()],
                weight: Some(2.0),
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("f".into()),
                title: "Ship release".into(),
                depends_on: vec!["d".into(), "e".into()],
                weight: Some(4.0),
                ..Default::default()
            },
        ],
        None,
    )
    .unwrap();

    // Deterministic execution waves:
    // Wave 0: [a, b] (c deferred because of src/a.rs overlap with a)
    // Wave 1: [c, d] (d unlocked by a; c now free)
    // Wave 2: [e]    (unlocked by b & c)
    // Wave 3: [f]    (unlocked by d & e)
    let waves_run1 = plan_execution_waves_scoped(&paths, None, None, false).unwrap();
    let waves_run2 = plan_execution_waves_scoped(&paths, None, None, false).unwrap();
    assert_eq!(waves_run1, waves_run2, "wave planner must be bit-identical");
    assert_eq!(waves_run1.len(), 4);
    assert_eq!(waves_run1[0].goal_ids, vec!["a", "b"]);
    assert_eq!(waves_run1[1].goal_ids, vec!["c", "d"]);
    assert_eq!(waves_run1[2].goal_ids, vec!["e"]);
    assert_eq!(waves_run1[3].goal_ids, vec!["f"]);

    // Critical path: a (2) -> d (6) -> f (4) = 12.0 (vs c(3)->e(2)->f(4) = 9.0)
    let cp = compute_critical_path_scoped(&paths, None, None).unwrap();
    assert_eq!(cp.path_goal_ids, vec!["a", "d", "f"]);
    assert!((cp.total_weight - 12.0).abs() < 1e-6);
    assert!((cp.remaining_weight - 12.0).abs() < 1e-6);
    assert_eq!(cp.bottleneck_goal_id.as_deref(), Some("a"));

    // Complete `a` (weight 2) and partially progress `d` (50% of 6 = 3.0) and skip `b` (weight 1).
    claim_goal(&paths, "agent-1", "a", None).unwrap();
    let done_a = complete_goal(&paths, "agent-1", "a", Some("Index ready"), None).unwrap();
    assert_eq!(done_a.newly_ready_goal_ids, vec!["d"]);

    skip_goal(&paths, "b", Some("Docs already updated"), None).unwrap();
    claim_goal(&paths, "agent-1", "d", None).unwrap();
    update_goal_progress(&paths, "agent-1", "d", 0.5, None).unwrap();

    // Critical path remaining weight: d(3.0 left) + f(4.0) = 7.0; bottleneck = d
    let cp_mid = compute_critical_path_scoped(&paths, None, None).unwrap();
    assert!((cp_mid.remaining_weight - 7.0).abs() < 1e-6);
    assert_eq!(cp_mid.bottleneck_goal_id.as_deref(), Some("d"));

    // Weighted rollup: total=18.0, completed(a+b)=3.0, effective=3.0 + 3.0 = 6.0
    let summary = compute_progress_summary_scoped(&paths, None, None).unwrap();
    assert_eq!(summary.total_goals, 6);
    assert!((summary.total_weight - 18.0).abs() < 1e-6);
    assert!((summary.completed_weight - 3.0).abs() < 1e-6);
    assert!((summary.effective_progress_weight - 6.0).abs() < 1e-6);
    assert!((summary.completion_ratio - (3.0 / 18.0)).abs() < 1e-4);
    assert!((summary.weighted_progress_ratio - (6.0 / 18.0)).abs() < 1e-4);
    assert_eq!(summary.in_progress_goal_ids, vec!["d"]);
    assert_eq!(summary.ready_goal_ids, vec!["c"]);
    assert!(summary.summary_en.contains("2/6"));
    assert!(summary.summary_th.contains("2/6"));
}

#[test]
fn phase55_safe_non_overlapping_claims_duplicate_rejection_and_failure_blocking() {
    let (_dir, paths) = setup_store();

    add_goals_batch(
        &paths,
        vec![
            GoalCreateRequest {
                id: Some("t1".into()),
                title: "Modify router".into(),
                resource_keys: vec!["src/http".into()],
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("t2".into()),
                title: "Modify router handler".into(),
                resource_keys: vec!["src/http/handler.rs".into()],
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("t3".into()),
                title: "Deploy router".into(),
                depends_on: vec!["t1".into()],
                ..Default::default()
            },
        ],
        None,
    )
    .unwrap();

    // Cannot claim `t3` before `t1` is satisfied.
    let early = claim_goal(&paths, "agent-1", "t3", None);
    assert!(early.is_err());
    assert!(early.unwrap_err().to_string().contains("unsatisfied dependencies"));

    // Agent-1 claims `t1`.
    let c1 = claim_goal(&paths, "agent-1", "t1", None).unwrap();
    assert_eq!(c1.status, GoalStatus::InProgress);
    assert_eq!(c1.assigned_agent.as_deref(), Some("agent-1"));

    // Agent-2 attempting duplicate claim on `t1` MUST be rejected!
    let dup = claim_goal(&paths, "agent-2", "t1", None);
    assert!(dup.is_err());
    assert!(dup.unwrap_err().to_string().contains("duplicate claim rejected"));

    // Agent-2 attempting to claim `t2` (overlapping resource `src/http/handler.rs` under `src/http`)
    // MUST also be rejected while `t1` is active!
    let overlap = claim_goal(&paths, "agent-2", "t2", None);
    assert!(overlap.is_err());
    assert!(overlap
        .unwrap_err()
        .to_string()
        .contains("resource overlap conflict"));

    // Agent-2 cannot release Agent-1's goal.
    assert!(release_goal(&paths, "agent-2", "t1", None).is_err());

    // Agent-1 releases `t1` -> Agent-2 can now claim `t1`.
    let released = release_goal(&paths, "agent-1", "t1", None).unwrap();
    assert_eq!(released.status, GoalStatus::Ready);
    assert!(released.assigned_agent.is_none());

    let c2 = claim_goal(&paths, "agent-2", "t1", None).unwrap();
    assert_eq!(c2.assigned_agent.as_deref(), Some("agent-2"));

    // Failing `t1` propagates `Blocked` to dependent `t3`.
    fail_goal(&paths, "agent-2", "t1", Some("upstream timeout"), None).unwrap();
    let t3 = get_goal_scoped(&paths, "t3", None).unwrap().unwrap();
    assert_eq!(t3.status, GoalStatus::Blocked);
}

#[test]
fn phase55_fail_closed_scope_isolation_and_secret_redaction() {
    let (_dir, paths) = setup_store();
    let scope_a = vec!["team-alpha".to_string()];
    let scope_b = vec!["team-beta".to_string()];
    let empty_scopes: Vec<String> = Vec::new();

    let leaked_key = concat!("Bearer ", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456");
    let g_a = add_goal(
        &paths,
        GoalCreateRequest {
            id: Some("alpha-1".into()),
            title: "Alpha secret task".into(),
            description: Some(format!("Auth header: {leaked_key}")),
            scope: Some("team-alpha".into()),
            ..Default::default()
        },
        Some(&scope_a),
    )
    .unwrap();
    assert!(g_a.description.contains("[REDACTED]"));
    assert!(!g_a.description.contains("eyJhbGciOiJIUzI1NiJ9"));

    add_goal(
        &paths,
        GoalCreateRequest {
            id: Some("beta-1".into()),
            title: "Beta private task".into(),
            scope: Some("team-beta".into()),
            ..Default::default()
        },
        Some(&scope_b),
    )
    .unwrap();

    // Empty allowed_scopes fails closed.
    assert!(list_goals_scoped(&paths, None, Some(&empty_scopes)).is_err());
    assert!(get_goal_scoped(&paths, "alpha-1", Some(&empty_scopes)).is_err());

    // Scoped guest for `team-alpha` sees ONLY `alpha-1` and cannot read/claim `beta-1`.
    let alpha_list = list_goals_scoped(&paths, None, Some(&scope_a)).unwrap();
    assert_eq!(alpha_list.len(), 1);
    assert_eq!(alpha_list[0].id, "alpha-1");
    assert!(get_goal_scoped(&paths, "beta-1", Some(&scope_a)).is_err());
    assert!(claim_goal(&paths, "agent-a", "beta-1", Some(&scope_a)).is_err());

    // Cross-scope dependency is rejected even for unrestricted admin.
    let cross_dep = add_dependency(&paths, "alpha-1", "beta-1", None);
    assert!(cross_dep.is_err());
    assert!(cross_dep
        .unwrap_err()
        .to_string()
        .contains("forbidden cross-scope dependency"));
}

// ============================================================================
// Phase 56: Adaptive Topic-Anchor & Multi-Turn Drift Guard v2
// ============================================================================

#[test]
fn phase56_bilingual_en_th_crosslingual_on_topic_recognition() {
    let (_dir, paths) = setup_store();

    // Direction 1: English TopicAnchor, Thai on-topic conversation turns.
    register_topic_anchor(
        &paths,
        TopicAnchorRequest {
            session_id: "sess-en-anchor".into(),
            scope: Some("backend".into()),
            goal_title: "Harden authentication token security and database latency".into(),
            goal_summary: Some("Prevent token leaks and reduce PostgreSQL slow query delay".into()),
            anchor_keywords: vec![
                "authentication".into(),
                "token".into(),
                "database".into(),
                "latency".into(),
            ],
            allowed_subtopic_keywords: vec!["audit".into(), "encryption".into()],
            next_step_hint: Some("Verify bearer token rotation and database p95 latency".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    assert!(drift_guard_path(&paths).is_file());

    let th_eval = evaluate_turn_scoped(
        &paths,
        "sess-en-anchor",
        TurnRole::User,
        "เราต้องตรวจสอบความปลอดภัยของโทเคนยืนยันตัวตน และแก้ปัญหาความหน่วงฐานข้อมูลก่อนครับ",
        None,
    )
    .unwrap();
    assert_eq!(th_eval.tier, PullbackTier::OnTrack);
    assert_eq!(th_eval.consecutive_tangent_streak, 0);
    assert!(th_eval.crosslingual_overlap >= 0.70);
    assert!(th_eval.matched_concepts.contains(&"xl:token".to_string()));
    assert!(th_eval.matched_concepts.contains(&"xl:database".to_string()));
    assert!(th_eval.matched_concepts.contains(&"xl:latency".to_string()));

    // Direction 2: Thai TopicAnchor, English on-topic conversation turns.
    register_topic_anchor(
        &paths,
        TopicAnchorRequest {
            session_id: "sess-th-anchor".into(),
            scope: Some("backend".into()),
            goal_title: "ปรับปรุงแคชและระบบสำรองข้อมูลให้มีความปลอดภัย".into(),
            goal_summary: Some("เพิ่มประสิทธิภาพแคชและตรวจสอบการกู้คืนข้อมูล".into()),
            anchor_keywords: vec!["แคช".into(), "สำรองข้อมูล".into(), "ความปลอดภัย".into()],
            allowed_subtopic_keywords: vec!["สแนปช็อต".into()],
            next_step_hint: Some("ทดสอบการกู้คืนข้อมูลจากสแนปช็อต".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    let en_eval = evaluate_turn_scoped(
        &paths,
        "sess-th-anchor",
        TurnRole::User,
        "Let's optimize Redis cache performance and test encrypted backup restore security.",
        None,
    )
    .unwrap();
    assert_eq!(en_eval.tier, PullbackTier::OnTrack);
    assert_eq!(en_eval.consecutive_tangent_streak, 0);
    assert!(en_eval.crosslingual_overlap >= 0.70);
    assert!(en_eval.matched_concepts.contains(&"xl:cache".to_string()));
    assert!(en_eval.matched_concepts.contains(&"xl:backup".to_string()));
}

#[test]
fn phase56_multi_turn_tangent_escalation_bilingual_pullback_and_recovery() {
    let (_dir, paths) = setup_store();

    register_topic_anchor(
        &paths,
        TopicAnchorRequest {
            session_id: "sess-drift".into(),
            scope: Some("rag".into()),
            goal_title: "Build hybrid BM25 vector search reranker".into(),
            anchor_keywords: vec!["bm25".into(), "vector".into(), "reranker".into(), "search".into()],
            allowed_subtopic_keywords: vec!["precision".into(), "benchmark".into()],
            next_step_hint: Some("Run NDCG benchmark on hybrid search".into()),
            config: Some(DriftGuardConfig {
                window_size: 4,
                ..DriftGuardConfig::default()
            }),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    // Turn 0: OnTrack
    let e0 = evaluate_turn_scoped(
        &paths,
        "sess-drift",
        TurnRole::User,
        "Tuning the BM25 and vector search reranker weights now.",
        None,
    )
    .unwrap();
    assert_eq!(e0.tier, PullbackTier::OnTrack);
    assert_eq!(e0.consecutive_tangent_streak, 0);

    // Turn 1: SoftNudge (Thai off-topic food chatter)
    let e1 = evaluate_turn_scoped(
        &paths,
        "sess-drift",
        TurnRole::User,
        "เย็นนี้กินข้าวอะไรดีครับ ผัดกะเพราหรือต้มยำกุ้งดี",
        None,
    )
    .unwrap();
    assert_eq!(e1.tier, PullbackTier::SoftNudge);
    assert_eq!(e1.consecutive_tangent_streak, 1);
    assert!(e1.drift_velocity < 0.0);
    assert!(e1.pullback_message_en.contains("Soft Nudge"));
    assert!(e1.pullback_message_th.contains("เตือนเบาๆ"));
    assert!(e1.suggested_next_step_en.contains("Run NDCG benchmark"));
    assert!(e1.suggested_next_step_th.contains("Run NDCG benchmark"));

    // Turn 2: FirmRedirect
    let e2 = evaluate_turn_scoped(
        &paths,
        "sess-drift",
        TurnRole::User,
        "What are the best beaches to visit in Phuket during December?",
        None,
    )
    .unwrap();
    assert_eq!(e2.tier, PullbackTier::FirmRedirect);
    assert_eq!(e2.consecutive_tangent_streak, 2);
    assert!(e2.pullback_message_en.contains("Firm Redirect"));
    assert!(e2.pullback_message_th.contains("ดึงกลับอย่างชัดเจน"));

    // Turn 3: CheckpointAndReturn
    let e3 = evaluate_turn_scoped(
        &paths,
        "sess-drift",
        TurnRole::User,
        "ช่วยแนะนำหนังตลกสนุกๆ ไว้ดูคืนวันเสาร์สักสองเรื่องครับ",
        None,
    )
    .unwrap();
    assert_eq!(e3.tier, PullbackTier::CheckpointAndReturn);
    assert_eq!(e3.consecutive_tangent_streak, 3);
    assert!(e3.pullback_message_en.contains("Checkpoint & Return"));
    assert!(e3.pullback_message_th.contains("บันทึกจุดพักและดึงกลับทันที"));

    // Turn 4: Return to primary goal -> resets streak back to OnTrack with positive velocity
    let e4 = evaluate_turn_scoped(
        &paths,
        "sess-drift",
        TurnRole::User,
        "โอเค กลับไปเรื่องเดิมครับ มาปรับการจัดอันดับใหม่ของการค้นหาเวกเตอร์กันต่อ",
        None,
    )
    .unwrap();
    assert_eq!(e4.tier, PullbackTier::OnTrack);
    assert_eq!(e4.consecutive_tangent_streak, 0);
    assert!(e4.explicit_return_cue);
    assert!(e4.drift_velocity > 0.0);

    // Verify sliding window stayed bounded to configured window_size = 4.
    let session = get_drift_session_scoped(&paths, "sess-drift", None)
        .unwrap()
        .unwrap();
    assert_eq!(session.total_turns, 5);
    assert_eq!(session.window.len(), 4);

    // Reset clears window and streak while preserving TopicAnchor.
    let reset = reset_drift_session_scoped(&paths, "sess-drift", None).unwrap();
    assert!(reset.window.is_empty());
    assert_eq!(reset.consecutive_tangent_streak, 0);
    assert_eq!(
        reset.anchor.goal_title,
        "Build hybrid BM25 vector search reranker"
    );
}

#[test]
fn phase56_valid_subquestion_suppression_vs_explicit_tangent_cue() {
    let (_dir, paths) = setup_store();

    register_topic_anchor(
        &paths,
        TopicAnchorRequest {
            session_id: "sess-subq".into(),
            scope: Some("eng".into()),
            goal_title: "Implement hierarchical goal DAG planner".into(),
            anchor_keywords: vec!["goal".into(), "dag".into(), "planner".into(), "wave".into()],
            allowed_subtopic_keywords: vec!["topological".into(), "mutex".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();

    // Turn 0: on-topic
    let t0 = evaluate_turn_scoped(
        &paths,
        "sess-subq",
        TurnRole::User,
        "Writing the topological wave planner for the goal DAG.",
        None,
    )
    .unwrap();
    assert_eq!(t0.tier, PullbackTier::OnTrack);

    // Turn 1: legitimate engineering sub-question about failing unit tests & dependency errors
    let t1 = evaluate_turn_scoped(
        &paths,
        "sess-subq",
        TurnRole::User,
        "Wait, why did cargo test fail with a borrow checker compiler error on that crate dependency?",
        None,
    )
    .unwrap();
    assert_eq!(t1.tier, PullbackTier::OnTrack);
    assert!(t1.subquestion_suppressed);
    assert_eq!(t1.consecutive_tangent_streak, 0);

    // Turn 2: short contextual follow-up
    let t2 = evaluate_turn_scoped(&paths, "sess-subq", TurnRole::User, "which line?", None).unwrap();
    assert_eq!(t2.tier, PullbackTier::OnTrack);
    assert!(t2.subquestion_suppressed);
    assert_eq!(t2.consecutive_tangent_streak, 0);

    // Turn 3: allowed subtopic keyword ("mutex") keeps turn on-track
    let t3 = evaluate_turn_scoped(
        &paths,
        "sess-subq",
        TurnRole::User,
        "Should we guard the store with a mutex lock?",
        None,
    )
    .unwrap();
    assert_eq!(t3.tier, PullbackTier::OnTrack);
    assert_eq!(t3.consecutive_tangent_streak, 0);

    // Turn 4: explicit off-topic cue MUST NOT be suppressed even if it mentions a random word
    let t4 = evaluate_turn_scoped(
        &paths,
        "sess-subq",
        TurnRole::User,
        "By the way, off-topic: what coffee beans should I buy for espresso?",
        None,
    )
    .unwrap();
    assert!(!t4.subquestion_suppressed);
    assert!(t4.explicit_tangent_cue);
    assert_eq!(t4.tier, PullbackTier::SoftNudge);
    assert_eq!(t4.consecutive_tangent_streak, 1);
}

#[test]
fn phase56_fail_closed_scope_isolation_and_secret_redaction() {
    let (_dir, paths) = setup_store();
    let scope_a = vec!["workspace-a".to_string()];
    let scope_b = vec!["workspace-b".to_string()];
    let empty: Vec<String> = Vec::new();

    let api_secret = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
    let sess = register_topic_anchor(
        &paths,
        TopicAnchorRequest {
            session_id: "sess-a".into(),
            scope: Some("workspace-a".into()),
            goal_title: format!("Deploy service using {api_secret}"),
            anchor_keywords: vec!["deploy".into(), "service".into()],
            ..Default::default()
        },
        Some(&scope_a),
    )
    .unwrap();
    assert!(sess.anchor.goal_title.contains("[REDACTED]"));
    assert!(!sess.anchor.goal_title.contains("abcdefghijklmnopqrstuvwxyz"));

    register_topic_anchor(
        &paths,
        TopicAnchorRequest {
            session_id: "sess-b".into(),
            scope: Some("workspace-b".into()),
            goal_title: "Audit billing metrics".into(),
            anchor_keywords: vec!["billing".into(), "metrics".into()],
            ..Default::default()
        },
        Some(&scope_b),
    )
    .unwrap();

    // Turn secret is redacted before persistence.
    let gh_pat = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
    evaluate_turn_scoped(
        &paths,
        "sess-a",
        TurnRole::User,
        &format!("Deploy service with token {gh_pat}"),
        Some(&scope_a),
    )
    .unwrap();
    let loaded_a = get_drift_session_scoped(&paths, "sess-a", Some(&scope_a))
        .unwrap()
        .unwrap();
    assert!(loaded_a.window[0].text.contains("[REDACTED]"));
    assert!(!loaded_a.window[0].text.contains("1234567890abcdefghijklmnopqrstuvwxyz"));

    // Fail-closed isolation: empty scopes rejected, cross-scope access rejected.
    assert!(list_drift_sessions_scoped(&paths, None, Some(&empty)).is_err());
    assert!(get_drift_session_scoped(&paths, "sess-b", Some(&scope_a)).is_err());
    assert!(evaluate_turn_scoped(&paths, "sess-b", TurnRole::User, "hello", Some(&scope_a)).is_err());
    assert!(reset_drift_session_scoped(&paths, "sess-b", Some(&scope_a)).is_err());

    let listed_a = list_drift_sessions_scoped(&paths, None, Some(&scope_a)).unwrap();
    assert_eq!(listed_a.len(), 1);
    assert_eq!(listed_a[0].session_id, "sess-a");
}

#[test]
fn phase55_56_end_to_end_goal_dag_with_drift_guard_pullback() {
    let (_dir, paths) = setup_store();

    // 1. Plan a two-wave Goal DAG.
    add_goals_batch(
        &paths,
        vec![
            GoalCreateRequest {
                id: Some("g-cache".into()),
                title: "Optimize Redis cache hit rate".into(),
                scope: Some("prod".into()),
                weight: Some(4.0),
                ..Default::default()
            },
            GoalCreateRequest {
                id: Some("g-deploy".into()),
                title: "Deploy cache update to production".into(),
                scope: Some("prod".into()),
                depends_on: vec!["g-cache".into()],
                weight: Some(2.0),
                ..Default::default()
            },
        ],
        None,
    )
    .unwrap();

    // 2. Claim the critical-path bottleneck goal and anchor the drift guard to it.
    let cp = compute_critical_path_scoped(&paths, Some("prod"), None).unwrap();
    let bottleneck = cp.bottleneck_goal_id.expect("bottleneck goal");
    assert_eq!(bottleneck, "g-cache");
    let claimed = claim_goal(&paths, "worker-1", &bottleneck, None).unwrap();

    register_topic_anchor(
        &paths,
        TopicAnchorRequest {
            session_id: "conv-prod".into(),
            scope: Some("prod".into()),
            goal_title: claimed.title.clone(),
            anchor_keywords: vec!["redis".into(), "cache".into(), "performance".into()],
            next_step_hint: Some("Complete goal 'g-cache' to unlock 'g-deploy'".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    // 3. Cross-lingual Thai on-topic turn + legitimate test sub-question both stay OnTrack.
    let r1 = evaluate_turn_scoped(
        &paths,
        "conv-prod",
        TurnRole::User,
        "เรามาดูประสิทธิภาพแคชกันก่อนครับ",
        None,
    )
    .unwrap();
    assert_eq!(r1.tier, PullbackTier::OnTrack);

    let r2 = evaluate_turn_scoped(
        &paths,
        "conv-prod",
        TurnRole::User,
        "Why is this unit test assertion failing?",
        None,
    )
    .unwrap();
    assert_eq!(r2.tier, PullbackTier::OnTrack);
    assert!(r2.subquestion_suppressed);

    // 4. Three unrelated turns trigger CheckpointAndReturn directing back to `g-cache`.
    assert_eq!(
        evaluate_turn_scoped(&paths, "conv-prod", TurnRole::User, "Let's plan a hiking trip in Chiang Mai.", None)
            .unwrap()
            .tier,
        PullbackTier::SoftNudge
    );
    assert_eq!(
        evaluate_turn_scoped(&paths, "conv-prod", TurnRole::User, "What camera lens is best for landscape photos?", None)
            .unwrap()
            .tier,
        PullbackTier::FirmRedirect
    );
    let pullback = evaluate_turn_scoped(
        &paths,
        "conv-prod",
        TurnRole::User,
        "Should I buy a new tent before winter?",
        None,
    )
    .unwrap();
    assert_eq!(pullback.tier, PullbackTier::CheckpointAndReturn);
    assert!(pullback.suggested_next_step_en.contains("g-cache"));

    // 5. Return to goal, complete `g-cache`, and verify `g-deploy` is unlocked!
    let done = complete_goal(&paths, "worker-1", "g-cache", Some("Cache hit rate +18%"), None).unwrap();
    assert_eq!(done.newly_ready_goal_ids, vec!["g-deploy"]);
    let prog = compute_progress_summary_scoped(&paths, Some("prod"), None).unwrap();
    assert!((prog.completion_ratio - (4.0 / 6.0)).abs() < 1e-4);
}
