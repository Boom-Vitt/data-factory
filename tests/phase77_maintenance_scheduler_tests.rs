//! Comprehensive integration tests for Phase 77: Autonomous Maintenance Scheduler
//! & Self-Healing Autopilot (`src/brain/maintenance_scheduler.rs`).

use chrono::{Duration, Utc};
use panyaforge::brain::maintenance_scheduler::{
    collect_maintenance_signals_scoped, execute_maintenance_cycle_scoped,
    load_maintenance_history_scoped, maintenance_history_path, plan_maintenance_cycle_scoped,
    scope_allows, MaintenancePolicy, MaintenancePriority, MaintenanceSignals, MaintenanceTaskKind,
    TaskExecutionStatus, NO_PRIOR_RUN_HOURS,
};
use panyaforge::brain::memory::{load_all_memories, memories_file, remember};
use panyaforge::brain::types::{IdeaStatus, MemoryItem, MemoryKind, RememberRequest};
use panyaforge::brain::workspace::{write_temp_memory, TempMemoryKind, TempMemoryWriteRequest};
use panyaforge::config::{atomic_write, StorePaths};
use std::collections::BTreeMap;
use std::fs;
use tempfile::tempdir;

fn seed_expired_memory(paths: &StorePaths, id: &str, scope: &str, content: &str) {
    paths.ensure_dirs().expect("ensure_dirs");
    let mut items = load_all_memories(paths).expect("load existing memories");
    let past = (Utc::now() - Duration::days(3)).to_rfc3339();
    let created = (Utc::now() - Duration::days(10)).to_rfc3339();
    items.push(MemoryItem {
        id: id.to_string(),
        title: format!("Expired {id}"),
        content: content.to_string(),
        kind: MemoryKind::Semantic,
        namespace: scope.to_string(),
        tags: vec!["temp-ttl".to_string()],
        source_agent: "test-seeder".to_string(),
        importance: 0.5,
        pinned: false,
        created_at: created.clone(),
        updated_at: created,
        expires_at: Some(past),
        content_hash: format!("hash-{id}"),
        ..Default::default()
    });
    let mut out = String::new();
    for item in &items {
        out.push_str(&serde_json::to_string(item).expect("serialize memory"));
        out.push('\n');
    }
    atomic_write(&memories_file(paths), out.as_bytes()).expect("write memories.jsonl");
}

fn seed_duplicate_pair(paths: &StorePaths, scope: &str, prefix: &str) {
    remember(
        paths,
        RememberRequest {
            title: Some(format!("{prefix} caching architecture note A")),
            content: format!(
                "{prefix} Redis cluster caching architecture uses 300s TTL with deterministic key hashing across worker nodes."
            ),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some(scope.to_string()),
            tags: vec!["cache".to_string(), "redis".to_string()],
            importance: Some(0.85),
            ..Default::default()
        },
    )
    .expect("remember first duplicate");

    remember(
        paths,
        RememberRequest {
            title: Some(format!("{prefix} caching architecture note B")),
            content: format!(
                "{prefix} Redis cluster caching architecture uses 300s TTL with deterministic key hashing across worker nodes in prod."
            ),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some(scope.to_string()),
            tags: vec!["cache".to_string(), "ops".to_string()],
            importance: Some(0.65),
            ..Default::default()
        },
    )
    .expect("remember second duplicate");
}

#[test]
fn test_phase77_default_dry_run_enforces_zero_disk_writes() {
    let tmp = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());

    let policy = MaintenancePolicy::default();
    assert!(policy.dry_run, "MaintenancePolicy::default must have dry_run=true");

    // 1. Planning on a fresh empty store writes ZERO files or directories.
    let plan = plan_maintenance_cycle_scoped(&paths, &policy, None, None).expect("plan");
    assert!(plan.dry_run);
    assert!(!paths.brain.exists(), "planner must never create brain dir");
    assert!(
        !maintenance_history_path(&paths).exists(),
        "planner must never create maintenance_history.json"
    );

    // 2. Execute with default policy and commit=false -> strictly ZERO disk writes.
    let exec_dry =
        execute_maintenance_cycle_scoped(&paths, &policy, None, false, None).expect("exec dry");
    assert!(exec_dry.dry_run);
    assert!(!exec_dry.history_persisted);
    assert!(!paths.brain.exists(), "dry-run execution must create ZERO dirs");

    // 3. Double opt-in safety lock: policy.dry_run=true blocks live writes even if commit=true.
    let exec_locked =
        execute_maintenance_cycle_scoped(&paths, &policy, None, true, None).expect("exec locked");
    assert!(exec_locked.dry_run);
    assert!(exec_locked.commit_requested);
    assert!(!exec_locked.history_persisted);
    assert!(exec_locked.summary_en.contains("safety lock"));
    assert!(exec_locked.summary_th.contains("ล็อกความปลอดภัย"));
    assert!(!paths.brain.exists(), "policy dry_run lock must write ZERO files");

    // 4. Reverse safety lock: policy.dry_run=false with commit=false still writes ZERO files.
    let live_policy = MaintenancePolicy::live();
    let exec_uncommitted =
        execute_maintenance_cycle_scoped(&paths, &live_policy, None, false, None)
            .expect("exec uncommitted");
    assert!(exec_uncommitted.dry_run);
    assert!(!exec_uncommitted.history_persisted);
    assert!(!paths.brain.exists(), "commit=false must write ZERO files");
}

#[test]
fn test_phase77_cooldown_suppression_vs_threshold_triggering_and_per_task_override() {
    let tmp = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());

    let mut per_task = BTreeMap::new();
    per_task.insert(MaintenanceTaskKind::PruneExpiredTemp, 1.0); // 1h short cooldown
    per_task.insert(MaintenanceTaskKind::CompactDuplicates, 12.0); // 12h long cooldown

    let policy = MaintenancePolicy {
        min_cooldown_hours: 6.0,
        task_cooldown_hours: per_task,
        allow_critical_cooldown_bypass: true,
        ..Default::default()
    };

    // Elapsed = 2.0h:
    // - PruneExpiredTemp (1h cooldown) -> TRIGGERED
    // - CompactDuplicates (12h cooldown) -> SUPPRESSED (10.0h remaining)
    // - HealSelfAudit (health 74 < 80 -> High, 6h global cooldown) -> SUPPRESSED (4.0h remaining)
    let signals = MaintenanceSignals {
        health_score: 74,
        stale_count: 1,
        contradiction_count: 0,
        duplicate_clusters: 2,
        expired_items_count: 3,
        hours_since_last_run: 2.0,
        pending_temp_items: 2,
        scope: Some("ops".to_string()),
    };

    let plan = plan_maintenance_cycle_scoped(&paths, &policy, Some(&signals), None).expect("plan");
    assert_eq!(plan.actions.len(), 1);
    assert_eq!(plan.actions[0].task, MaintenanceTaskKind::PruneExpiredTemp);
    assert!(!plan.actions[0].bypassed_cooldown);

    let suppressed_dup = plan
        .suppressed_tasks
        .iter()
        .find(|s| s.task == MaintenanceTaskKind::CompactDuplicates)
        .expect("CompactDuplicates should be suppressed");
    assert!((suppressed_dup.remaining_cooldown_hours - 10.0).abs() < 0.01);

    let suppressed_audit = plan
        .suppressed_tasks
        .iter()
        .find(|s| s.task == MaintenanceTaskKind::HealSelfAudit)
        .expect("HealSelfAudit should be suppressed");
    assert!((suppressed_audit.remaining_cooldown_hours - 4.0).abs() < 0.01);

    // Now disable critical bypass and verify even critical signals respect cooldown.
    let strict_policy = MaintenancePolicy {
        min_cooldown_hours: 6.0,
        allow_critical_cooldown_bypass: false,
        ..Default::default()
    };
    let crit_signals = MaintenanceSignals {
        health_score: 40,
        contradiction_count: 5,
        hours_since_last_run: 1.0,
        ..Default::default()
    };
    let strict_plan = plan_maintenance_cycle_scoped(&paths, &strict_policy, Some(&crit_signals), None)
        .expect("strict plan");
    assert!(strict_plan.actions.is_empty());
    assert!(strict_plan
        .suppressed_tasks
        .iter()
        .any(|s| s.task == MaintenanceTaskKind::HealSelfAudit
            && s.candidate_priority == MaintenancePriority::Critical));
}

#[test]
fn test_phase77_priority_ordering_degraded_vs_healthy_stores() {
    let tmp = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());
    let policy = MaintenancePolicy::default();

    // 1. Healthy store within cooldown -> 0 actions, 0 suppressed, needs_attention=false.
    let healthy_recent = MaintenanceSignals {
        health_score: 100,
        hours_since_last_run: 2.0,
        ..Default::default()
    };
    let plan_healthy =
        plan_maintenance_cycle_scoped(&paths, &policy, Some(&healthy_recent), None)
            .expect("healthy plan");
    assert!(plan_healthy.actions.is_empty());
    assert!(plan_healthy.suppressed_tasks.is_empty());
    assert!(!plan_healthy.needs_attention);

    // 2. Healthy store past 7-day cold archive interval -> only Low priority routine actions.
    let healthy_overdue = MaintenanceSignals {
        health_score: 98,
        hours_since_last_run: 200.0,
        ..Default::default()
    };
    let plan_overdue =
        plan_maintenance_cycle_scoped(&paths, &policy, Some(&healthy_overdue), None)
            .expect("overdue plan");
    assert!(!plan_overdue.actions.is_empty());
    assert!(plan_overdue
        .actions
        .iter()
        .all(|a| a.priority == MaintenancePriority::Low));
    assert!(plan_overdue
        .actions
        .iter()
        .any(|a| a.task == MaintenanceTaskKind::ArchiveColdMemories));

    // 3. Severely degraded store -> Critical > High > Medium > Low deterministic ordering.
    let degraded = MaintenanceSignals {
        health_score: 42,
        stale_count: 4,
        contradiction_count: 3,
        duplicate_clusters: 2,
        expired_items_count: 3,
        hours_since_last_run: 180.0,
        pending_temp_items: 8,
        scope: None,
    };
    let plan_deg_1 =
        plan_maintenance_cycle_scoped(&paths, &policy, Some(&degraded), None).expect("deg 1");
    let plan_deg_2 =
        plan_maintenance_cycle_scoped(&paths, &policy, Some(&degraded), None).expect("deg 2");

    assert_eq!(plan_deg_1.plan_id, plan_deg_2.plan_id);
    assert_eq!(plan_deg_1.actions, plan_deg_2.actions);
    assert_eq!(plan_deg_1.actions.len(), 7, "all 7 task kinds should be scheduled");
    assert_eq!(plan_deg_1.actions[0].priority, MaintenancePriority::Critical);
    assert_eq!(plan_deg_1.actions[1].priority, MaintenancePriority::Critical);
    assert_eq!(
        plan_deg_1.actions.last().expect("last").priority,
        MaintenancePriority::Low
    );

    for pair in plan_deg_1.actions.windows(2) {
        assert!(
            pair[0].priority.rank() <= pair[1].priority.rank(),
            "actions must be sorted by priority rank: {:?} vs {:?}",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn test_phase77_real_execute_dry_run_vs_live_commit_and_history_persistence() {
    let tmp = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());
    paths.ensure_dirs().expect("ensure_dirs");

    // Seed real store problems: duplicate cluster, expired memory, protected falsified memory,
    // procedural memories for skill mining, and a pending temp memory.
    seed_duplicate_pair(&paths, "core", "Core");
    seed_expired_memory(
        &paths,
        "mem-exp-core-1",
        "core",
        "Temporary staging endpoint expired last week.",
    );
    remember(
        &paths,
        RememberRequest {
            title: Some("Falsified zero-copy cache dead end".to_string()),
            content: "Do not use shared mmap ring buffer without fencing; caused corruption under load.".to_string(),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("core".to_string()),
            tags: vec!["cache".to_string(), "dead-end".to_string()],
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("Memory ordering race under concurrent writers".to_string()),
            importance: Some(0.95),
            ..Default::default()
        },
    )
    .expect("remember falsified");
    remember(
        &paths,
        RememberRequest {
            title: Some("Deploy checklist workflow".to_string()),
            content: "Step 1: always run cargo test. Step 2: verify health score. Avoid skipping backups.".to_string(),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("core".to_string()),
            tags: vec!["deploy".to_string(), "checklist".to_string()],
            importance: Some(0.85),
            ..Default::default()
        },
    )
    .expect("remember procedural");
    write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some("core".to_string()),
            title: "Active scratchpad note".to_string(),
            content: "Tracking rollout latency observations.".to_string(),
            kind: Some(TempMemoryKind::Observation),
            ..Default::default()
        },
        None,
    )
    .expect("write temp");

    let initial_signals =
        collect_maintenance_signals_scoped(&paths, Some("core"), None).expect("signals");
    assert_eq!(initial_signals.hours_since_last_run, NO_PRIOR_RUN_HOURS);
    assert!(initial_signals.duplicate_clusters >= 1);
    assert_eq!(initial_signals.expired_items_count, 1);
    assert_eq!(initial_signals.pending_temp_items, 1);
    assert!(initial_signals.health_score < 100);

    let memories_before_bytes =
        fs::read(memories_file(&paths)).expect("read memories.jsonl before dry-run");

    // 1. Execute dry-run: real diagnostics, ZERO mutations, NO history persisted.
    let dry_policy = MaintenancePolicy::default().with_scope("core");
    let dry_report = execute_maintenance_cycle_scoped(&paths, &dry_policy, None, false, None)
        .expect("dry execute");
    assert!(dry_report.dry_run);
    assert!(!dry_report.history_persisted);
    assert!(!maintenance_history_path(&paths).exists());
    assert_eq!(dry_report.heal_report.duplicates_compacted, 0);
    assert_eq!(dry_report.heal_report.expired_pruned, 0);
    assert!(dry_report
        .task_results
        .iter()
        .all(|t| t.status == TaskExecutionStatus::Simulated));
    assert_eq!(
        fs::read(memories_file(&paths)).expect("read memories.jsonl after dry-run"),
        memories_before_bytes,
        "dry-run execution must leave memories.jsonl bit-identical"
    );

    // 2. Execute live commit (`policy.dry_run = false` AND `commit = true`).
    let live_policy = MaintenancePolicy::live().with_scope("core");
    let live_report = execute_maintenance_cycle_scoped(&paths, &live_policy, None, true, None)
        .expect("live execute");
    assert!(!live_report.dry_run);
    assert!(live_report.history_persisted);
    assert!(maintenance_history_path(&paths).exists());
    assert!(
        live_report.heal_report.duplicates_compacted >= 1,
        "live cycle should compact duplicate cluster"
    );
    assert_eq!(
        live_report.heal_report.expired_pruned, 1,
        "live cycle should prune expired TTL memory"
    );
    assert!(
        live_report.post_health_score > live_report.pre_health_score,
        "live healing must improve health score ({} -> {})",
        live_report.pre_health_score,
        live_report.post_health_score
    );

    // Protected Falsified dead-end memory must still exist intact.
    let all_after = load_all_memories(&paths).expect("load memories after live");
    assert!(
        all_after
            .iter()
            .any(|m| m.idea_status == Some(IdeaStatus::Falsified)
                && m.title.contains("Falsified zero-copy cache")),
        "protected falsified dead-end memory must survive compaction"
    );

    // Persisted history record must be readable and match execution stats.
    let history = load_maintenance_history_scoped(&paths, Some("core"), None).expect("history");
    assert_eq!(history.len(), 1);
    assert_eq!(history[0].cycle_id, live_report.cycle_id);
    assert!(!history[0].dry_run);
    assert_eq!(history[0].pre_health_score, live_report.pre_health_score);
    assert_eq!(history[0].post_health_score, live_report.post_health_score);
    assert_eq!(history[0].expired_pruned, 1);
    assert!(history[0].duplicates_compacted >= 1);

    // Subsequent signal collection sees recent run (< 1h ago), activating cooldown suppression!
    let post_signals =
        collect_maintenance_signals_scoped(&paths, Some("core"), None).expect("post signals");
    assert!(post_signals.hours_since_last_run < 1.0);
    assert_eq!(post_signals.expired_items_count, 0);
    assert_eq!(post_signals.duplicate_clusters, 0);
}

#[test]
fn test_phase77_fail_closed_guest_scope_isolation_for_execution_and_history() {
    let tmp = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());
    paths.ensure_dirs().expect("ensure_dirs");

    // Seed identical issues into both `alpha` and `beta` scopes.
    seed_duplicate_pair(&paths, "alpha", "Alpha");
    seed_expired_memory(&paths, "mem-exp-alpha", "alpha", "Expired alpha item");
    seed_duplicate_pair(&paths, "beta", "Beta");
    seed_expired_memory(&paths, "mem-exp-beta", "beta", "Expired beta item");

    let alpha_guest = vec!["alpha".to_string()];
    let beta_guest = vec!["beta".to_string()];

    // 1. Alpha guest cannot plan or execute against `beta`.
    let forbidden_policy = MaintenancePolicy::live().with_scope("beta");
    let plan_err =
        plan_maintenance_cycle_scoped(&paths, &forbidden_policy, None, Some(&alpha_guest))
            .expect_err("alpha guest must not plan beta");
    assert!(plan_err.to_string().contains("forbidden scope"));

    let exec_err = execute_maintenance_cycle_scoped(
        &paths,
        &forbidden_policy,
        None,
        true,
        Some(&alpha_guest),
    )
    .expect_err("alpha guest must not execute beta");
    assert!(exec_err.to_string().contains("forbidden scope"));

    // 2. Alpha guest executes live maintenance within its own scope (policy.scope=None narrows to ["alpha"]).
    let guest_live = MaintenancePolicy::live();
    let alpha_report =
        execute_maintenance_cycle_scoped(&paths, &guest_live, None, true, Some(&alpha_guest))
            .expect("alpha guest live execute");
    assert!(!alpha_report.dry_run);
    assert!(alpha_report.history_persisted);
    assert_eq!(alpha_report.effective_scopes, Some(vec!["alpha".to_string()]));
    assert_eq!(alpha_report.heal_report.expired_pruned, 1);
    assert!(alpha_report.heal_report.duplicates_compacted >= 1);

    // Verify `beta` expired memory and duplicates remain 100% untouched!
    let all_mems = load_all_memories(&paths).expect("load all memories");
    assert!(
        all_mems.iter().any(|m| m.id == "mem-exp-beta"),
        "beta expired memory must remain untouched by alpha guest"
    );
    assert!(
        !all_mems.iter().any(|m| m.id == "mem-exp-alpha"),
        "alpha expired memory should have been pruned"
    );

    // 3. Admin executes an unscoped global live run (records `scopes: []`).
    let admin_live = MaintenancePolicy::live();
    let _admin_report = execute_maintenance_cycle_scoped(&paths, &admin_live, None, true, None)
        .expect("admin live execute");

    // 4. History isolation:
    // - Admin sees both records (alpha + global).
    // - Alpha guest sees ONLY the alpha record (NEVER the global admin record!).
    // - Beta guest sees 0 records (NEVER alpha or global!).
    let admin_hist = load_maintenance_history_scoped(&paths, None, None).expect("admin hist");
    assert_eq!(admin_hist.len(), 2);

    let alpha_hist =
        load_maintenance_history_scoped(&paths, None, Some(&alpha_guest)).expect("alpha hist");
    assert_eq!(alpha_hist.len(), 1);
    assert_eq!(alpha_hist[0].cycle_id, alpha_report.cycle_id);

    let beta_hist =
        load_maintenance_history_scoped(&paths, None, Some(&beta_guest)).expect("beta hist");
    assert!(beta_hist.is_empty(), "beta guest must not see alpha or admin history");

    // Verify helper `scope_allows` fails closed on empty slices.
    assert!(!scope_allows(Some(&[]), "alpha"));
    assert!(scope_allows(Some(&alpha_guest), "ALPHA"));
    assert!(!scope_allows(Some(&alpha_guest), "beta"));
}

#[test]
fn test_phase77_secret_redaction_and_bilingual_en_th_summaries_on_disk() {
    let tmp = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().to_path_buf());
    paths.ensure_dirs().expect("ensure_dirs");
    seed_expired_memory(&paths, "mem-exp-sec", "sec", "Expired secret-test record");

    let secret_openai = concat!("sk-proj-", "1234567890abcdefghijklmnop");
    let secret_gh = concat!("ghp_", "9876543210zyxwvutsrqponmlkjihgfedcba");
    let secret_db = concat!("postgres", "://admin:SuperSecretPass99@db.internal:5432/prod");

    let policy = MaintenancePolicy {
        dry_run: false,
        scope: Some("sec".to_string()),
        trigger_note: Some(format!(
            "Cron run auth={secret_openai} gh={secret_gh} dsn={secret_db}"
        )),
        ..Default::default()
    };

    let report =
        execute_maintenance_cycle_scoped(&paths, &policy, None, true, None).expect("live execute");
    assert!(report.history_persisted);

    // Check in-memory EN + TH summaries and plan fields contain zero raw secrets.
    for text in [
        report.summary_en.as_str(),
        report.summary_th.as_str(),
        report.plan.summary_en.as_str(),
        report.plan.summary_th.as_str(),
    ] {
        assert!(!text.contains(secret_openai), "OpenAI key leaked in: {text}");
        assert!(!text.contains(secret_gh), "GitHub token leaked in: {text}");
        assert!(
            !text.contains("SuperSecretPass99"),
            "DB password leaked in: {text}"
        );
        assert!(text.contains("[REDACTED]"), "expected redaction marker in: {text}");
    }

    // Verify bilingual EN + TH content is present and well-formed.
    assert!(report.summary_en.contains("[LIVE]"));
    assert!(report.summary_en.contains("Autonomous maintenance"));
    assert!(report.summary_th.contains("[โหมดทำงานจริง (Live)]"));
    assert!(report.summary_th.contains("ระบบบำรุงรักษาอัตโนมัติ"));
    assert!(report.plan.summary_th.contains("แผนบำรุงรักษา"));
    for task in &report.task_results {
        assert!(!task.detail_en.is_empty());
        assert!(
            task.detail_th.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)),
            "task detail_th must contain Thai script: {}",
            task.detail_th
        );
    }

    // Check raw persisted JSON file on disk has ZERO secret leakage!
    let raw_history = fs::read_to_string(maintenance_history_path(&paths))
        .expect("read persisted maintenance_history.json");
    assert!(!raw_history.contains(secret_openai));
    assert!(!raw_history.contains(secret_gh));
    assert!(!raw_history.contains("SuperSecretPass99"));
    assert!(raw_history.contains("[REDACTED]"));
    assert!(raw_history.contains("ระบบบำรุงรักษาอัตโนมัติ"));
}
