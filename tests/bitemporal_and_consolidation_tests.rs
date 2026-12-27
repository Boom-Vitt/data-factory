use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::memory::{list_active_memories, remember, touch_memory_access};
use panyaforge::brain::types::{
    BrainIngestConfig, GraphQueryRequest, MemoryKind, RememberRequest,
};
use panyaforge::brain::{
    compute_memory_retention, consolidate_memories_sleep, load_mined_skills,
    mine_procedural_skills, save_mined_skills, skills_file_path, ConsolidationConfig,
};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    hippo_dual_graph_path, query_hippo_conductance_scoped, ConductanceQueryRequest,
    HippoQueryIntent, HippoQueryRequest, HippoRetrievalMode,
};
use panyaforge::graphrag::{
    build_graph_from_brain, graph_belief_diff_scoped, graph_bitemporal_report,
    query_graph_bitemporal, FactStatus,
};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn write_note(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directories for test note");
    }
    fs::write(path, content).expect("write test note");
}

#[test]
fn e2e_bitemporal_knowledge_graph_evolution_time_travel_and_diff() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &vault_dir.path().join("jan_stack.md"),
        "---\n\
title: \"January Architecture Stack\"\n\
date: 2026-01-15\n\
---\n\
[[OrderAPI]] uses [[PostgresDB]] for primary transactions.\n",
    );
    write_note(
        &vault_dir.path().join("apr_migration.md"),
        "---\n\
title: \"April Storage Migration\"\n\
date: 2026-04-10\n\
---\n\
[[OrderAPI]] migrated from [[PostgresDB]] to [[DuckDBEngine]]. We replaced [[PostgresDB]] with [[DuckDBEngine]].\n",
    );

    let ingest_cfg = BrainIngestConfig {
        namespace: "arch".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.path().to_string_lossy().into_owned()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    let ingest_report = ingest_brain(&paths, &ingest_cfg).expect("ingest timestamped arch notes");
    assert_eq!(ingest_report.documents_total, 2);

    let build_report = build_graph_from_brain(&paths).expect("build graph from brain");
    assert_eq!(build_report.docs_processed, 2);
    assert!(build_report.entities_count >= 3);
    assert!(build_report.edges_count >= 2);

    // 1. Bi-temporal report must detect supersession and the PostgresDB -> DuckDBEngine contradiction.
    let report = graph_bitemporal_report(&paths, None).expect("compute bi-temporal report");
    assert!(
        report.superseded_facts >= 1,
        "expected at least 1 superseded fact, got report: {report:?}"
    );
    assert!(
        report
            .facts
            .iter()
            .any(|fact| fact.status == FactStatus::Superseded
                && fact.target_name.eq_ignore_ascii_case("PostgresDB")),
        "expected PostgresDB fact to be marked Superseded, got facts: {:?}",
        report.facts
    );
    assert!(
        report.contradictions.iter().any(|c| {
            c.older_target.eq_ignore_ascii_case("PostgresDB")
                && c.newer_target.eq_ignore_ascii_case("DuckDBEngine")
                && c.resolution == "superseded"
        }),
        "expected contradictions to identify PostgresDB -> DuckDBEngine supersession, got: {:?}",
        report.contradictions
    );

    // 2. Time-travel query as of 2026-02-01 returns historical PostgresDB truth and NOT DuckDBEngine.
    let req = GraphQueryRequest {
        query: "OrderAPI database".to_string(),
        mode: "local".to_string(),
        top_k: 10,
        max_hops: 2,
        namespace: Some("arch".to_string()),
        max_context_tokens: 2048,
    };

    let feb_resp = query_graph_bitemporal(&paths, &req, Some("2026-02-01"), None)
        .expect("query bi-temporal graph as of 2026-02-01");
    assert!(
        feb_resp
            .matched_entities
            .iter()
            .any(|e| e.name.eq_ignore_ascii_case("PostgresDB")),
        "2026-02-01 time-travel should include historical PostgresDB entity, got: {:?}",
        feb_resp.matched_entities
    );
    assert!(
        !feb_resp
            .matched_entities
            .iter()
            .any(|e| e.name.eq_ignore_ascii_case("DuckDBEngine")),
        "2026-02-01 time-travel must NOT include future DuckDBEngine entity, got: {:?}",
        feb_resp.matched_entities
    );
    assert!(
        !feb_resp
            .packed_context
            .text
            .to_ascii_lowercase()
            .contains("duckdbengine"),
        "2026-02-01 time-travel packed context must NOT leak DuckDBEngine: {}",
        feb_resp.packed_context.text
    );

    // 3. Time-travel query as of 2026-05-01 returns current DuckDBEngine truth without the superseded USES edge.
    let may_resp = query_graph_bitemporal(&paths, &req, Some("2026-05-01"), None)
        .expect("query bi-temporal graph as of 2026-05-01");
    assert!(
        may_resp
            .matched_entities
            .iter()
            .any(|e| e.name.eq_ignore_ascii_case("DuckDBEngine")),
        "2026-05-01 time-travel should include current DuckDBEngine entity, got: {:?}",
        may_resp.matched_entities
    );
    let may_duckdb_ids: Vec<&str> = may_resp
        .matched_entities
        .iter()
        .filter(|e| e.name.eq_ignore_ascii_case("DuckDBEngine"))
        .map(|e| e.id.as_str())
        .collect();
    let may_postgres_ids: Vec<&str> = may_resp
        .matched_entities
        .iter()
        .filter(|e| e.name.eq_ignore_ascii_case("PostgresDB"))
        .map(|e| e.id.as_str())
        .collect();
    assert!(
        may_resp.subgraph_edges.iter().any(|edge| {
            may_duckdb_ids.contains(&edge.target_id.as_str())
                && edge.relation.eq_ignore_ascii_case("MIGRATED_TO")
        }),
        "2026-05-01 time-travel should expose active MIGRATED_TO DuckDBEngine edge, got: {:?}",
        may_resp.subgraph_edges
    );
    assert!(
        !may_resp.subgraph_edges.iter().any(|edge| {
            may_postgres_ids.contains(&edge.target_id.as_str())
                && edge.relation.eq_ignore_ascii_case("USES")
        }),
        "2026-05-01 time-travel must NOT keep superseded USES PostgresDB edge, got: {:?}",
        may_resp.subgraph_edges
    );

    // 4. Epistemic belief diff between 2026-02-01 and 2026-05-01 surfaces added DuckDBEngine and superseded PostgresDB.
    let diff = graph_belief_diff_scoped(&paths, "2026-02-01", "2026-05-01", None)
        .expect("compute belief diff between 2026-02-01 and 2026-05-01");
    assert!(
        diff.added_facts
            .iter()
            .any(|fact| fact.target_name.eq_ignore_ascii_case("DuckDBEngine")),
        "expected added_facts to contain DuckDBEngine, got: {:?}",
        diff.added_facts
    );
    assert!(
        diff.superseded_facts
            .iter()
            .any(|fact| fact.target_name.eq_ignore_ascii_case("PostgresDB")),
        "expected superseded_facts to contain PostgresDB, got: {:?}",
        diff.superseded_facts
    );
    assert!(!diff.summary_en.is_empty());
    assert!(!diff.summary_th.is_empty());
}

#[test]
fn e2e_sleep_consolidation_ebbinghaus_decay_and_provenance() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    // 1. Seed 1 pinned standing rule in "backend".
    let pinned_rule = remember(
        &paths,
        RememberRequest {
            title: Some("Standing Schema Review Policy".to_string()),
            content: "Always require dual-engineer review before running schema migrations in production."
                .to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("backend".to_string()),
            tags: vec!["policy".to_string(), "schema".to_string()],
            importance: Some(0.95),
            pinned: true,
            ..Default::default()
        },
    )
    .expect("seed pinned standing rule");

    // 2. Seed 3 overlapping episodic bug/tuning notes about tokio connection pool timeout max_connections in "backend".
    let ep1 = remember(
        &paths,
        RememberRequest {
            title: Some("Tokio connection pool timeout tuning".to_string()),
            content: "Fixed tokio connection pool timeout error by raising max_connections pool limit and checking idle timeout settings."
                .to_string(),
            kind: Some(MemoryKind::Episodic),
            namespace: Some("backend".to_string()),
            tags: vec![
                "tokio".to_string(),
                "pool".to_string(),
                "timeout".to_string(),
            ],
            importance: Some(0.6),
            ..Default::default()
        },
    )
    .expect("seed episodic note 1");

    let ep2 = remember(
        &paths,
        RememberRequest {
            title: Some("Tokio connection pool max_connections fix".to_string()),
            content: "Resolved tokio connection pool timeout under load by tuning max_connections pool limit and idle timeout backoff."
                .to_string(),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("backend".to_string()),
            tags: vec![
                "tokio".to_string(),
                "pool".to_string(),
                "timeout".to_string(),
            ],
            importance: Some(0.75),
            ..Default::default()
        },
    )
    .expect("seed episodic note 2");

    let ep3 = remember(
        &paths,
        RememberRequest {
            title: Some("Tokio pool timeout max_connections postmortem".to_string()),
            content: "Investigated tokio connection pool timeout spike caused by low max_connections pool limit and slow idle timeout release."
                .to_string(),
            kind: Some(MemoryKind::Episodic),
            namespace: Some("backend".to_string()),
            tags: vec![
                "tokio".to_string(),
                "pool".to_string(),
                "timeout".to_string(),
            ],
            importance: Some(0.65),
            ..Default::default()
        },
    )
    .expect("seed episodic note 3");

    // 3. Seed 1 unrelated note in "frontend".
    let frontend_note = remember(
        &paths,
        RememberRequest {
            title: Some("Navigation contrast polish".to_string()),
            content: "Adjusted Tailwind dark theme palette and keyboard focus ring contrast for sidebar buttons."
                .to_string(),
            kind: Some(MemoryKind::Episodic),
            namespace: Some("frontend".to_string()),
            tags: vec!["ui".to_string(), "css".to_string()],
            importance: Some(0.5),
            ..Default::default()
        },
    )
    .expect("seed unrelated frontend note");

    // 4. Touch access on ep1 and verify Ebbinghaus stability increases via access reinforcement.
    let active_before_touch = list_active_memories(&paths, None).expect("list active before touch");
    assert_eq!(active_before_touch.len(), 5);
    let baseline_scores = compute_memory_retention(&active_before_touch, 0.25);
    let stability_before = baseline_scores
        .iter()
        .find(|s| s.memory_id == ep1.id)
        .expect("baseline retention score for ep1")
        .stability_days;

    let touched = touch_memory_access(&paths, std::slice::from_ref(&ep1.id))
        .expect("touch memory access on ep1");
    assert_eq!(touched, 1);

    let active_after_touch = list_active_memories(&paths, None).expect("list active after touch");
    let reinforced_item = active_after_touch
        .iter()
        .find(|m| m.id == ep1.id)
        .expect("reloaded ep1");
    assert_eq!(reinforced_item.access_count, 1);
    assert!(reinforced_item.last_accessed_at.is_some());

    let after_touch_scores = compute_memory_retention(&active_after_touch, 0.25);
    let stability_after = after_touch_scores
        .iter()
        .find(|s| s.memory_id == ep1.id)
        .expect("reinforced retention score for ep1")
        .stability_days;
    assert!(
        stability_after > stability_before,
        "expected access reinforcement to increase stability ({stability_before} -> {stability_after})"
    );

    // 5. Dry-run consolidation (commit: false) must detect the backend cluster and persist 0 cards.
    let dry_cfg = ConsolidationConfig {
        commit: false,
        min_cluster_size: 2,
        min_similarity: 0.30,
        ..ConsolidationConfig::default()
    };
    let dry_report = consolidate_memories_sleep(&paths, &dry_cfg).expect("dry-run consolidation");
    assert!(dry_report.dry_run);
    assert_eq!(dry_report.cards_created, 0);
    assert_eq!(dry_report.clusters_found, 1);
    assert_eq!(
        list_active_memories(&paths, None)
            .expect("list active after dry-run")
            .len(),
        5,
        "dry-run must not persist new memories"
    );

    // 6. Commit consolidation (commit: true) distills a backend ConsolidatedCard with provenance.
    let commit_cfg = ConsolidationConfig {
        commit: true,
        min_cluster_size: 2,
        min_similarity: 0.30,
        supersede_fragments: false,
        ..ConsolidationConfig::default()
    };
    let commit_report =
        consolidate_memories_sleep(&paths, &commit_cfg).expect("commit consolidation");
    assert!(!commit_report.dry_run);
    assert_eq!(commit_report.cards_created, 1);
    assert_eq!(commit_report.cards.len(), 1);

    let card = &commit_report.cards[0];
    assert_eq!(card.namespace, "backend");
    assert!(
        card.source_memory_ids.len() >= 2,
        "consolidated card should aggregate at least 2 overlapping backend fragments, got: {:?}",
        card.source_memory_ids
    );
    assert!(card.source_memory_ids.contains(&ep1.id));
    assert!(card.source_memory_ids.contains(&ep2.id));
    assert!(card.source_memory_ids.contains(&ep3.id));
    assert!(
        !card.source_memory_ids.contains(&frontend_note.id),
        "consolidation must never mix frontend memories into backend card"
    );
    assert!(
        !card.source_memory_ids.contains(&pinned_rule.id),
        "unrelated pinned rule must not be merged into tokio pool cluster"
    );
    let committed_card_id = card
        .committed_memory_id
        .as_deref()
        .expect("committed consolidation card must carry a persisted memory ID")
        .to_string();

    // Pinned standing rule must maintain retention == 1.0 and never be flagged stale.
    let pinned_retention = commit_report
        .retention_scores
        .iter()
        .find(|s| s.memory_id == pinned_rule.id)
        .expect("pinned rule retention score present");
    assert!(
        (pinned_retention.retention - 1.0).abs() < f64::EPSILON,
        "pinned standing rule must have retention == 1.0, got {}",
        pinned_retention.retention
    );
    assert!(!pinned_retention.stale_candidate);

    let active_after_first =
        list_active_memories(&paths, None).expect("list active after first commit");
    assert_eq!(active_after_first.len(), 6);
    let consolidated_count_first = active_after_first
        .iter()
        .filter(|m| {
            m.tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case("sleep_consolidated"))
        })
        .count();
    assert_eq!(consolidated_count_first, 1);

    // 7. Running consolidation a second time must NOT duplicate already-consolidated cards.
    let second_report =
        consolidate_memories_sleep(&paths, &commit_cfg).expect("second commit consolidation");
    for second_card in &second_report.cards {
        assert!(
            !second_card.source_memory_ids.contains(&committed_card_id),
            "already-consolidated card must be skipped from re-clustering"
        );
        if let Some(second_id) = second_card.committed_memory_id.as_deref() {
            assert_eq!(
                second_id, committed_card_id,
                "re-running consolidation must reuse the existing consolidated card ID instead of duplicating"
            );
        }
    }

    let active_after_second =
        list_active_memories(&paths, None).expect("list active after second commit");
    assert_eq!(
        active_after_second.len(),
        active_after_first.len(),
        "second consolidation run must not create duplicate active memories"
    );
    let consolidated_count_second = active_after_second
        .iter()
        .filter(|m| {
            m.tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case("sleep_consolidated"))
        })
        .count();
    assert_eq!(
        consolidated_count_second, 1,
        "second consolidation run must keep exactly 1 consolidated card"
    );
}

#[test]
fn e2e_procedural_skill_mining_thai_and_english_with_scope_isolation() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    // 1. Seed Thai + English Procedural and BugFix memories in "devops".
    let devops_en = remember(
        &paths,
        RememberRequest {
            title: Some("Cargo Release Deploy Playbook".to_string()),
            content: "1. Always run cargo clippy before deploy to catch warnings early.\n\
2. Run cargo test across the workspace and verify staging health checks.\n\
Never push unverified binaries directly to production."
                .to_string(),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("devops".to_string()),
            tags: vec![
                "deploy".to_string(),
                "migration".to_string(),
                "clippy".to_string(),
            ],
            importance: Some(0.9),
            pinned: true,
            ..Default::default()
        },
    )
    .expect("seed English devops procedural memory");

    let devops_th = remember(
        &paths,
        RememberRequest {
            title: Some("ขั้นตอนการย้ายฐานข้อมูลก่อน Deploy".to_string()),
            content: "1. ตรวจสอบสคีมาและสำรองข้อมูลก่อนเริ่มรัน migration ทุกครั้ง\n\
2. รัน cargo clippy และทดสอบ rollback บน staging\n\
ห้ามรัน migration โดยไม่ backup ฐานข้อมูลก่อนเด็ดขาด\n\
ระวัง connection timeout ระหว่าง deploy ตารางขนาดใหญ่"
                .to_string(),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("devops".to_string()),
            tags: vec!["deploy".to_string(), "migration".to_string()],
            importance: Some(0.85),
            ..Default::default()
        },
    )
    .expect("seed Thai devops bug_fix memory");

    // 2. Seed separate confidential memories in "private".
    let private_proc = remember(
        &paths,
        RememberRequest {
            title: Some("Private HSM Master Key Rotation".to_string()),
            content: "1. Always unlock private-hsm-vault using air-gapped recovery key.\n\
Never log private-secret-sentinel-9988 in diagnostic traces."
                .to_string(),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("private".to_string()),
            tags: vec!["secret".to_string(), "hsm".to_string()],
            importance: Some(0.95),
            ..Default::default()
        },
    )
    .expect("seed private procedural memory");

    let private_fix = remember(
        &paths,
        RememberRequest {
            title: Some("Private Signing Token Recovery".to_string()),
            content: "1. Verify private-hsm-vault quorum before rotating signing keys.\n\
Avoid exposing private-secret-sentinel-9988 during incident triage."
                .to_string(),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("private".to_string()),
            tags: vec!["secret".to_string(), "hsm".to_string()],
            importance: Some(0.9),
            ..Default::default()
        },
    )
    .expect("seed private bug_fix memory");

    // 3. Mine procedural skills restricted to "devops" scope.
    let devops_scope = ["devops".to_string()];
    let devops_skills = mine_procedural_skills(&paths, None, Some(&devops_scope))
        .expect("mine procedural skills scoped to devops");
    assert!(
        !devops_skills.is_empty(),
        "expected at least 1 mined SkillPlaybook in devops"
    );

    for skill in &devops_skills {
        assert_eq!(skill.scope, "devops");
        assert!(!skill.steps.is_empty(), "mined skill must have non-empty steps");
        assert!(
            !skill.pitfalls.is_empty(),
            "mined skill must have non-empty pitfalls"
        );
        assert!(
            !skill.trigger_keywords.is_empty(),
            "mined skill must have non-empty trigger_keywords"
        );
        assert!(
            skill.confidence > 0.3,
            "expected confidence > 0.3, got {}",
            skill.confidence
        );

        let serialized = serde_json::to_string(skill)
            .expect("serialize skill playbook")
            .to_ascii_lowercase();
        assert!(
            !serialized.contains("private")
                && !serialized.contains("private-secret-sentinel-9988")
                && !serialized.contains("private-hsm-vault"),
            "devops-scoped mined skill leaked private data: {serialized}"
        );
        assert!(!skill.evidence_memory_ids.contains(&private_proc.id));
        assert!(!skill.evidence_memory_ids.contains(&private_fix.id));
    }

    let combined_playbook = devops_skills
        .iter()
        .find(|s| {
            s.evidence_memory_ids.contains(&devops_en.id)
                && s.evidence_memory_ids.contains(&devops_th.id)
        })
        .expect("expected bilingual devops playbook linking both English and Thai memories");
    assert!(
        combined_playbook
            .steps
            .iter()
            .any(|step| step.to_ascii_lowercase().contains("cargo clippy")),
        "expected mined steps to preserve 'Always run cargo clippy before deploy', got: {:?}",
        combined_playbook.steps
    );
    assert!(
        combined_playbook
            .pitfalls
            .iter()
            .any(|pitfall| pitfall.contains("ห้ามรัน migration โดยไม่ backup")),
        "expected mined pitfalls to preserve Thai backup warning, got: {:?}",
        combined_playbook.pitfalls
    );

    // Explicit forbidden scope request must fail closed.
    let forbidden_skills = mine_procedural_skills(&paths, Some("private"), Some(&devops_scope))
        .expect("mine forbidden private scope under devops allowlist");
    assert!(forbidden_skills.is_empty());

    // 4. Verify save_mined_skills + load_mined_skills roundtrip (both unrestricted and scoped).
    let saved_path =
        save_mined_skills(&paths, &devops_skills).expect("save devops mined skills to disk");
    assert_eq!(saved_path, skills_file_path(&paths));
    assert!(saved_path.exists());

    let loaded_devops =
        load_mined_skills(&paths, None).expect("reload saved devops mined skills");
    assert_eq!(loaded_devops.len(), devops_skills.len());
    for (orig, loaded) in devops_skills.iter().zip(loaded_devops.iter()) {
        assert_eq!(loaded.id, orig.id);
        assert_eq!(loaded.title, orig.title);
        assert_eq!(loaded.scope, orig.scope);
        assert_eq!(loaded.trigger_keywords, orig.trigger_keywords);
        assert_eq!(loaded.steps, orig.steps);
        assert_eq!(loaded.pitfalls, orig.pitfalls);
        assert_eq!(loaded.evidence_memory_ids, orig.evidence_memory_ids);
        assert!((loaded.confidence - orig.confidence).abs() < 1e-9);
    }

    // Persist full unrestricted skills (devops + private) and verify load_mined_skills enforces scope isolation.
    let all_skills =
        mine_procedural_skills(&paths, None, None).expect("mine all unrestricted skills");
    assert!(
        all_skills.iter().any(|s| s.scope == "devops")
            && all_skills.iter().any(|s| s.scope == "private"),
        "unrestricted mining should discover both devops and private playbooks"
    );
    save_mined_skills(&paths, &all_skills).expect("save full skill set");

    let scoped_reload = load_mined_skills(&paths, Some(&devops_scope))
        .expect("load skills with devops scope filter");
    assert!(!scoped_reload.is_empty());
    assert!(scoped_reload.iter().all(|s| s.scope == "devops"));
    assert!(
        !scoped_reload.iter().any(|s| s.scope == "private"),
        "scoped load_mined_skills must never leak private playbooks"
    );

    let empty_scopes: [String; 0] = [];
    let fail_closed_reload = load_mined_skills(&paths, Some(&empty_scopes))
        .expect("load skills with empty scope allowlist");
    assert!(fail_closed_reload.is_empty());
}

#[test]
fn e2e_phase49_bitemporal_dual_graph_as_of_aligns_with_belief_revision() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &vault_dir.path().join("q1_fastapi_arch.md"),
        "---\n\
title: \"Q1 FastAPI Architecture\"\n\
date: 2026-01-15\n\
---\n\
[[CoreAPI]] uses [[FastAPI]] for primary HTTP backend endpoints.\n",
    );
    write_note(
        &vault_dir.path().join("q4_axum_migration.md"),
        "---\n\
title: \"Q4 Axum Migration\"\n\
date: 2026-10-15\n\
---\n\
[[CoreAPI]] migrated from [[FastAPI]] to [[Axum]]. We replaced [[FastAPI]] with [[Axum]] for primary HTTP backend endpoints.\n",
    );

    let ingest_cfg = BrainIngestConfig {
        namespace: "arch".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.path().to_string_lossy().into_owned()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    let ingest_report = ingest_brain(&paths, &ingest_cfg).expect("ingest Q1 and Q4 arch notes");
    assert_eq!(ingest_report.documents_total, 2);

    let hippo_file = hippo_dual_graph_path(&paths);
    let kg_file = paths.graph.join("graph.json");
    assert!(
        !hippo_file.exists(),
        "precondition: hippo_dual_graph.json must not exist before read-only queries"
    );
    assert!(
        !kg_file.exists(),
        "precondition: graph.json must not exist before read-only queries"
    );
    assert_eq!(
        fs::read_dir(&paths.graph)
            .expect("read graph directory before queries")
            .count(),
        0,
        "precondition: graph directory must start empty"
    );

    let arch_scope = ["arch".to_string()];

    // 1. Bi-temporal belief revision detects Q1 FastAPI -> Q4 Axum supersession with zero disk writes.
    let report = graph_bitemporal_report(&paths, Some(&arch_scope))
        .expect("compute scoped bi-temporal belief report");
    assert!(
        report.superseded_facts >= 1,
        "expected at least 1 superseded fact, got report: {report:?}"
    );
    assert!(
        report.facts.iter().any(|fact| {
            fact.status == FactStatus::Superseded
                && fact.target_name.eq_ignore_ascii_case("FastAPI")
        }),
        "expected FastAPI fact to be marked Superseded, got facts: {:?}",
        report.facts
    );
    assert!(
        report.contradictions.iter().any(|c| {
            c.older_target.eq_ignore_ascii_case("FastAPI")
                && c.newer_target.eq_ignore_ascii_case("Axum")
                && c.resolution == "superseded"
        }),
        "expected FastAPI -> Axum supersession contradiction, got: {:?}",
        report.contradictions
    );

    let diff = graph_belief_diff_scoped(&paths, "2026-02-01", "2026-11-01", Some(&arch_scope))
        .expect("compute scoped belief diff between 2026-02-01 and 2026-11-01");
    assert!(
        diff.added_facts
            .iter()
            .any(|fact| fact.target_name.eq_ignore_ascii_case("Axum")),
        "expected belief diff added_facts to contain Axum, got: {:?}",
        diff.added_facts
    );
    assert!(
        diff.superseded_facts
            .iter()
            .any(|fact| fact.target_name.eq_ignore_ascii_case("FastAPI")),
        "expected belief diff superseded_facts to contain FastAPI, got: {:?}",
        diff.superseded_facts
    );

    // 2. Dual-graph conductance time-travel `as_of: Some("2026-02-01")` returns Q1 FastAPI #1.
    let past_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "CoreAPI FastAPI HTTP backend endpoints".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            namespace: Some("arch".to_string()),
            ..HippoQueryRequest::default()
        },
        as_of: Some("2026-02-01".to_string()),
        ..ConductanceQueryRequest::default()
    };
    let past = query_hippo_conductance_scoped(&paths, &past_req, Some(&arch_scope))
        .expect("execute bi-temporal dual-graph conductance query as of 2026-02-01");

    assert_eq!(past.detected_intent, HippoQueryIntent::Temporal);
    assert_eq!(past.as_of.as_deref(), Some("2026-02-01"));
    assert!(
        past.pattern_separation.as_of_filtered_passages >= 1,
        "expected Q4 Axum passage to be filtered out at as_of=2026-02-01, got: {:?}",
        past.pattern_separation
    );
    assert!(
        !past
            .response
            .hits
            .iter()
            .any(|h| h.doc_title.contains("Axum")),
        "Q4 Axum doc must not appear in as_of=2026-02-01 hits: {:?}",
        past.response.hits
    );
    assert!(
        !past.response.hits.is_empty(),
        "expected Q1 FastAPI hit to survive as_of=2026-02-01"
    );
    let past_top = &past.response.hits[0];
    assert_eq!(past_top.rank, 1);
    assert_eq!(past_top.namespace, "arch");
    assert!(
        past_top.doc_title.contains("FastAPI"),
        "expected FastAPI doc at rank #1 for as_of=2026-02-01, got: {past_top:?}"
    );
    assert!(
        !past_top.is_superseded,
        "Q1 FastAPI must be restored to is_superseded == false when rewound to 2026-02-01"
    );

    // 3. Current-time dual-graph conductance query (`as_of: None`) ranks Q4 Axum #1 above superseded Q1 FastAPI.
    let present_req = ConductanceQueryRequest {
        as_of: None,
        ..past_req
    };
    let present = query_hippo_conductance_scoped(&paths, &present_req, Some(&arch_scope))
        .expect("execute current-time dual-graph conductance query");

    assert!(present.as_of.is_none());
    assert_eq!(present.pattern_separation.as_of_filtered_passages, 0);
    assert!(
        present.response.hits.len() >= 2,
        "expected both Q4 Axum and Q1 FastAPI hits in current-time response, got: {:?}",
        present.response.hits
    );
    let present_top = &present.response.hits[0];
    assert_eq!(present_top.rank, 1);
    assert_eq!(present_top.namespace, "arch");
    assert!(
        present_top.doc_title.contains("Axum"),
        "expected Axum doc at rank #1 for as_of=None, got: {present_top:?}"
    );
    assert!(!present_top.is_superseded);

    let present_q1 = present
        .response
        .hits
        .iter()
        .find(|h| h.doc_title.contains("FastAPI"))
        .expect("find superseded Q1 FastAPI hit in current-time response");
    assert!(present_q1.is_superseded);
    assert!(
        present_top.rank < present_q1.rank && present_top.score > present_q1.score,
        "Q4 Axum (rank={}, score={}) must outrank superseded Q1 FastAPI (rank={}, score={})",
        present_top.rank,
        present_top.score,
        present_q1.rank,
        present_q1.score
    );

    // 4. Read-only belief-revision and dual-graph conductance queries perform zero disk writes.
    assert!(
        !hippo_file.exists(),
        "read-only conductance queries must not write hippo_dual_graph.json"
    );
    assert!(
        !kg_file.exists(),
        "read-only scoped queries must not write graph.json"
    );
    assert_eq!(
        fs::read_dir(&paths.graph)
            .expect("read graph directory after queries")
            .count(),
        0,
        "read-only bi-temporal queries must leave zero files under paths.graph"
    );
}
