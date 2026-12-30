//! Integration & Anti-Fake Verification Suite for PanyaForge v0.6 Pillar 3:
//! Autonomous Brain Health & Self-Healing Engine (`src/brain/heal.rs`).

use chrono::{Duration, Utc};
use panyaforge::brain::consolidate::{load_mined_skills, skills_file_path};
use panyaforge::brain::heal::{
    run_brain_heal, run_brain_heal_scoped, BrainHealConfig, BrainHealthReport,
};
use panyaforge::brain::memory::{
    list_active_memories, load_all_memories, memories_file, remember, update_memory,
    UpdateMemoryRequest,
};
use panyaforge::brain::types::{IdeaStatus, MemoryItem, MemoryKind, RememberRequest};
use panyaforge::config::{atomic_write, StorePaths};
use panyaforge::rag::budget::{
    clear_stratified_session_cache, pack_stratified_budget_scoped, StratifiedBudgetRequest,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::SystemTime;
use tempfile::tempdir;
use walkdir::WalkDir;

#[derive(Debug, PartialEq, Eq)]
struct FileSnapshot {
    bytes: Vec<u8>,
    modified: Option<SystemTime>,
}

fn snapshot_tree(root: &Path) -> BTreeMap<String, FileSnapshot> {
    let mut out = BTreeMap::new();
    for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
        if entry.file_type().is_file() {
            let rel = entry
                .path()
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = std::fs::read(entry.path()).unwrap();
            let modified = std::fs::metadata(entry.path())
                .ok()
                .and_then(|m| m.modified().ok());
            out.insert(rel, FileSnapshot { bytes, modified });
        }
    }
    out
}

fn write_memories_raw(paths: &StorePaths, items: &[MemoryItem]) {
    paths.ensure_dirs().unwrap();
    let mut out = String::new();
    for item in items {
        out.push_str(&serde_json::to_string(item).unwrap());
        out.push('\n');
    }
    atomic_write(&memories_file(paths), out.as_bytes()).unwrap();
}

fn set_memory_expired_in_past(paths: &StorePaths, mem_id: &str) {
    let mut items = load_all_memories(paths).unwrap();
    let past = (Utc::now() - Duration::days(3)).to_rfc3339();
    let target = items
        .iter_mut()
        .find(|m| m.id == mem_id)
        .expect("memory id must exist");
    target.expires_at = Some(past);
    write_memories_raw(paths, &items);
}

#[test]
fn test_default_config_is_safe_dry_run_and_serde_defaults() {
    let cfg = BrainHealConfig::default();
    assert!(cfg.dry_run, "BrainHealConfig::default() must default to dry_run=true");
    assert!(cfg.auto_compact_duplicates);
    assert!(cfg.auto_prune_expired);
    assert!(cfg.auto_compile_skills);
    assert!((cfg.duplicate_threshold - 0.78).abs() < 1e-9);
    assert_eq!(cfg.max_repair_briefs, 50);

    let from_empty_json: BrainHealConfig = serde_json::from_str("{}").unwrap();
    assert!(from_empty_json.dry_run);
    assert!(from_empty_json.auto_compact_duplicates);
    assert!(from_empty_json.auto_prune_expired);
    assert!(from_empty_json.auto_compile_skills);
    assert!((from_empty_json.duplicate_threshold - 0.78).abs() < 1e-9);
    assert_eq!(from_empty_json.max_repair_briefs, 50);
}

#[test]
fn test_dry_run_zero_disk_writes_and_full_diagnostics() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // 1. Upstream + derived memory, then mutate upstream to trigger MemShift StaleUpstreamChanged.
    let upstream = remember(
        &paths,
        RememberRequest {
            title: Some("Auth Token TTL Policy".to_string()),
            content: "Access tokens expire after 15 minutes and refresh tokens after 7 days."
                .to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("core".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let derived = remember(
        &paths,
        RememberRequest {
            title: Some("Derived Session Refresh Summary".to_string()),
            content: "Client SDK refreshes access tokens every 14 minutes based on auth policy."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("core".to_string()),
            derived_from: vec![upstream.id.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    update_memory(
        &paths,
        &upstream.id,
        UpdateMemoryRequest {
            content: Some(
                "UPDATED_LIVE_TRUTH: Access tokens now expire after 5 minutes with strict rotation."
                    .to_string(),
            ),
            ..Default::default()
        },
    )
    .unwrap();

    // 2. Polarity contradiction pair in same scope.
    let contra_a = remember(
        &paths,
        RememberRequest {
            title: Some("Redis Cache Policy A".to_string()),
            content: "Always enable Redis session caching for production gateway requests."
                .to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("core".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let contra_b = remember(
        &paths,
        RememberRequest {
            title: Some("Redis Cache Policy B".to_string()),
            content: "Never enable Redis session caching for production gateway requests."
                .to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("core".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    // 3. Near-duplicate unprotected memories in same scope & kind.
    let dup_winner = remember(
        &paths,
        RememberRequest {
            title: Some("Postgres WAL checkpoint tuning".to_string()),
            content: "Configure Postgres WAL checkpoint completion target 0.9 for steady write throughput."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("core".to_string()),
            importance: Some(0.92),
            ..Default::default()
        },
    )
    .unwrap();
    let dup_loser = remember(
        &paths,
        RememberRequest {
            title: Some("Postgres WAL checkpoint tuning".to_string()),
            content: "Configure Postgres WAL checkpoint completion target 0.9 for steady write throughput nightly."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("core".to_string()),
            importance: Some(0.55),
            ..Default::default()
        },
    )
    .unwrap();

    // 4. Expired TTL memory.
    let expired = remember(
        &paths,
        RememberRequest {
            title: Some("Temporary Staging IP".to_string()),
            content: "Staging canary box lives at 10.20.30.40 for Friday soak test.".to_string(),
            kind: Some(MemoryKind::Episodic),
            namespace: Some("core".to_string()),
            ttl_days: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    set_memory_expired_in_past(&paths, &expired.id);

    // Snapshot every file, byte, and mtime BEFORE dry-run.
    let before_snap = snapshot_tree(dir.path());
    assert!(
        !skills_file_path(&paths).exists(),
        "skills.json should not exist before dry-run"
    );

    let report: BrainHealthReport = run_brain_heal(&paths, &BrainHealConfig::default()).unwrap();

    // Verify ZERO disk writes!
    let after_snap = snapshot_tree(dir.path());
    assert_eq!(
        before_snap, after_snap,
        "dry_run=true must perform strictly ZERO disk writes (bytes, mtime, and file count unchanged)"
    );
    assert!(
        !skills_file_path(&paths).exists(),
        "dry_run=true must not create skills.json"
    );

    // Verify zero mutation counters in dry_run.
    assert!(report.dry_run);
    assert_eq!(report.expired_pruned, 0);
    assert_eq!(report.duplicates_compacted, 0);
    assert_eq!(report.skills_compiled, 0);
    assert_eq!(report.ram_sessions_evicted, 0);

    // Verify accurate diagnostic findings.
    assert_eq!(report.expired_found, 1);
    assert!(report.health_score < 100);
    assert_eq!(report.stale_count, 1);
    assert_eq!(report.stale_repair_briefs.len(), 1);
    let brief = &report.stale_repair_briefs[0];
    assert_eq!(brief.memory_id, derived.id);
    assert_eq!(brief.scope, "core");
    assert!(brief.upstream_memory_ids.contains(&upstream.id));
    assert!(
        brief
            .upstream_current_snippets
            .iter()
            .any(|s| s.contains("UPDATED_LIVE_TRUTH")),
        "StaleRepairBrief must include live updated upstream snippet, got: {:?}",
        brief.upstream_current_snippets
    );

    assert!(
        report.contradictions.iter().any(|c| {
            (c.memory_a_id == contra_a.id && c.memory_b_id == contra_b.id)
                || (c.memory_a_id == contra_b.id && c.memory_b_id == contra_a.id)
        }),
        "expected contradiction pair between {} and {}, got: {:?}",
        contra_a.id,
        contra_b.id,
        report.contradictions
    );

    assert_eq!(report.duplicate_clusters_found, 1);
    assert_eq!(report.duplicate_clusters.len(), 1);
    assert_eq!(report.duplicate_clusters[0].canonical_id, dup_winner.id);
    assert_eq!(report.duplicate_clusters[0].duplicate_ids, vec![dup_loser.id]);
    assert!(report.duplicate_clusters[0].max_similarity >= 0.78);
    assert!(!report.recommendations.is_empty());
}

#[test]
fn test_live_heal_compacts_prunes_compiles_skills_and_protects_falsified_rules_pinned() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    clear_stratified_session_cache(&paths, None);

    // 1. Unprotected 3-way duplicate cluster (1 winner + 2 duplicates).
    let winner = remember(
        &paths,
        RememberRequest {
            title: Some("Kubernetes pod memory limit guide".to_string()),
            content: "Set Kubernetes pod memory requests equal to memory limits for guaranteed QoS class."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("ops".to_string()),
            tags: vec!["k8s".to_string()],
            importance: Some(0.95),
            ..Default::default()
        },
    )
    .unwrap();
    let dup1 = remember(
        &paths,
        RememberRequest {
            title: Some("Kubernetes pod memory limit guide".to_string()),
            content: "Set Kubernetes pod memory requests equal to memory limits for guaranteed QoS class always."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("ops".to_string()),
            tags: vec!["reliability".to_string()],
            importance: Some(0.60),
            ..Default::default()
        },
    )
    .unwrap();
    let dup2 = remember(
        &paths,
        RememberRequest {
            title: Some("Kubernetes pod memory limit guide".to_string()),
            content: "Set Kubernetes pod memory requests equal to memory limits for guaranteed QoS class today."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("ops".to_string()),
            tags: vec!["infra".to_string()],
            importance: Some(0.50),
            ..Default::default()
        },
    )
    .unwrap();

    // 2. Expired TTL records.
    let exp1 = remember(
        &paths,
        RememberRequest {
            title: Some("Expired Maintenance Window 1".to_string()),
            content: "Database failover rehearsal starts Saturday at 02:00 UTC.".to_string(),
            kind: Some(MemoryKind::Episodic),
            namespace: Some("ops".to_string()),
            ttl_days: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let exp2 = remember(
        &paths,
        RememberRequest {
            title: Some("Expired Maintenance Window 2".to_string()),
            content: "CDN cache purge token valid only during rollout window.".to_string(),
            kind: Some(MemoryKind::Episodic),
            namespace: Some("ops".to_string()),
            ttl_days: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    set_memory_expired_in_past(&paths, &exp1.id);
    set_memory_expired_in_past(&paths, &exp2.id);

    // 3. Protected standing rules (tag="standing_rule") with near-identical wording.
    //    Defined before concept/idea cards so MemShift doesn't legitimately mark them definition-stale.
    let rule_1 = remember(
        &paths,
        RememberRequest {
            title: Some("Zero-Secret Commit Rule".to_string()),
            content: "Never commit plaintext API keys or bearer tokens into git repositories."
                .to_string(),
            kind: Some(MemoryKind::Preference),
            namespace: Some("ops".to_string()),
            tags: vec!["standing_rule".to_string()],
            ..Default::default()
        },
    )
    .unwrap();
    let rule_2 = remember(
        &paths,
        RememberRequest {
            title: Some("Zero-Secret Commit Rule".to_string()),
            content: "Never commit plaintext API keys or bearer tokens into git repositories ever."
                .to_string(),
            kind: Some(MemoryKind::Preference),
            namespace: Some("ops".to_string()),
            tags: vec!["standing_rule".to_string()],
            ..Default::default()
        },
    )
    .unwrap();

    // 4. Protected Falsified dead-end cards (near-duplicate text + matching Proven card).
    let falsified_1 = remember(
        &paths,
        RememberRequest {
            title: Some("Dead-End: Unindexed Full Table Scans".to_string()),
            content: "Tried disabling PostgreSQL B-tree indexes on audit_logs to speed up inserts."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("ops".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("Caused 40x query p99 latency regression in benchmark.".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let falsified_2 = remember(
        &paths,
        RememberRequest {
            title: Some("Dead-End: Unindexed Full Table Scans".to_string()),
            content: "Tried disabling PostgreSQL B-tree indexes on audit_logs to speed up inserts yesterday."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("ops".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("Confirmed OOM timeout on read replicas.".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let proven_counterpart = remember(
        &paths,
        RememberRequest {
            title: Some("Proven: Keep PostgreSQL B-tree Indexes".to_string()),
            content: "Always keep PostgreSQL B-tree indexes enabled on audit_logs for fast queries."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("ops".to_string()),
            idea_status: Some(IdeaStatus::Proven),
            ..Default::default()
        },
    )
    .unwrap();

    // 5. Protected pinned cards with near-identical wording.
    let pinned_1 = remember(
        &paths,
        RememberRequest {
            title: Some("Production Backup Bucket".to_string()),
            content: "Encrypted nightly snapshots are archived to s3-prod-vault-bangkok bucket."
                .to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("ops".to_string()),
            pinned: true,
            ..Default::default()
        },
    )
    .unwrap();
    let pinned_2 = remember(
        &paths,
        RememberRequest {
            title: Some("Production Backup Bucket".to_string()),
            content: "Encrypted nightly snapshots are archived to s3-prod-vault-bangkok bucket daily."
                .to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("ops".to_string()),
            pinned: true,
            ..Default::default()
        },
    )
    .unwrap();

    // 6. Procedural memories so deterministic skill compilation produces playbooks.
    let _proc1 = remember(
        &paths,
        RememberRequest {
            title: Some("Deploy Rust Service Checklist".to_string()),
            content: "Step 1: Run cargo clippy with -D warnings. Step 2: Run cargo test. Avoid deploying without green tests."
                .to_string(),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("ops".to_string()),
            tags: vec!["deploy".to_string(), "rust".to_string()],
            ..Default::default()
        },
    )
    .unwrap();

    // Prime an in-RAM stratified session before live heal.
    let _ = pack_stratified_budget_scoped(
        &paths,
        StratifiedBudgetRequest {
            query: "Kubernetes pod memory limit".to_string(),
            namespace: Some("ops".to_string()),
            session_id: Some("heal-ram-session".to_string()),
            include_timeline: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();

    // Pre-heal dry-run baseline.
    let dry_report = run_brain_heal(&paths, &BrainHealConfig::default()).unwrap();
    assert!(dry_report.health_score < 100);
    assert_eq!(dry_report.expired_found, 2);
    assert_eq!(dry_report.duplicate_clusters_found, 1);
    assert!(
        dry_report.contradictions.is_empty(),
        "Falsified dead-end must NEVER be flagged as contradicting a Proven card: {:?}",
        dry_report.contradictions
    );

    // Live heal execution.
    let live_cfg = BrainHealConfig {
        dry_run: false,
        ..BrainHealConfig::default()
    };
    let live_report = run_brain_heal(&paths, &live_cfg).unwrap();

    assert!(!live_report.dry_run);
    assert_eq!(live_report.expired_found, 2);
    assert_eq!(live_report.expired_pruned, 2);
    assert_eq!(live_report.duplicate_clusters_found, 1);
    assert_eq!(live_report.duplicates_compacted, 2);
    assert!(
        live_report.ram_sessions_evicted >= 4,
        "expected evicted IDs count >= 4 (2 expired + 2 compacted), got {}",
        live_report.ram_sessions_evicted
    );
    assert!(
        live_report.skills_compiled >= 1,
        "expected procedural skills to be compiled"
    );
    assert!(
        live_report.health_score > dry_report.health_score,
        "live heal must measurably raise health_score: before={}, after={}",
        dry_report.health_score,
        live_report.health_score
    );
    assert_eq!(live_report.health_score, 100);
    assert_eq!(live_report.health_grade, "A");
    assert_eq!(live_report.falsified_dead_ends_count, 2);
    assert!(live_report.standing_rules_count >= 2);

    // Verify compiled skills persisted to skills.json.
    let persisted_skills = load_mined_skills(&paths, None).unwrap();
    assert!(!persisted_skills.is_empty());

    // Verify active vault state: duplicates & expired are gone from active list,
    // canonical winner merged tags, and ALL protected items are untouched!
    let active = list_active_memories(&paths, Some("ops")).unwrap();
    let active_ids: Vec<&str> = active.iter().map(|m| m.id.as_str()).collect();
    assert!(active_ids.contains(&winner.id.as_str()));
    assert!(!active_ids.contains(&dup1.id.as_str()));
    assert!(!active_ids.contains(&dup2.id.as_str()));
    assert!(!active_ids.contains(&exp1.id.as_str()));
    assert!(!active_ids.contains(&exp2.id.as_str()));

    let winner_after = active.iter().find(|m| m.id == winner.id).unwrap();
    assert!(winner_after.tags.iter().any(|t| t == "k8s"));
    assert!(winner_after.tags.iter().any(|t| t == "reliability"));
    assert!(winner_after.tags.iter().any(|t| t == "infra"));

    // Verify protected cards are still active and 100% untouched.
    for protected_orig in [
        &falsified_1,
        &falsified_2,
        &proven_counterpart,
        &rule_1,
        &rule_2,
        &pinned_1,
        &pinned_2,
    ] {
        let current = active
            .iter()
            .find(|m| m.id == protected_orig.id)
            .unwrap_or_else(|| {
                panic!(
                    "protected memory {} ({}) must remain active after live heal",
                    protected_orig.id, protected_orig.title
                )
            });
        assert_eq!(current.content, protected_orig.content);
        assert_eq!(current.supersedes, protected_orig.supersedes);
        assert_eq!(current.tags, protected_orig.tags);
        assert_eq!(current.pinned, protected_orig.pinned);
        assert_eq!(current.idea_status, protected_orig.idea_status);
        assert_eq!(current.falsified_reason, protected_orig.falsified_reason);
    }

    // Verify expired records were physically pruned from memories.jsonl.
    let all_after = load_all_memories(&paths).unwrap();
    assert!(!all_after.iter().any(|m| m.id == exp1.id || m.id == exp2.id));

    // Re-running dry-run confirms vault is now completely healthy.
    let verify_report = run_brain_heal(&paths, &BrainHealConfig::default()).unwrap();
    assert_eq!(verify_report.expired_found, 0);
    assert_eq!(verify_report.duplicate_clusters_found, 0);
    assert_eq!(verify_report.health_score, 100);
    assert_eq!(verify_report.health_grade, "A");
}

#[test]
fn test_fail_closed_guest_scope_isolation() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // Populate "private-scope" with stale, expired, duplicate, and contradicting items.
    let priv_up = remember(
        &paths,
        RememberRequest {
            title: Some("Private Secret Architecture".to_string()),
            content: "Initial private design specification.".to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("private-scope".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let _priv_derived = remember(
        &paths,
        RememberRequest {
            title: Some("Private Derived Plan".to_string()),
            content: "Derived plan from private design specification.".to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("private-scope".to_string()),
            derived_from: vec![priv_up.id.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    update_memory(
        &paths,
        &priv_up.id,
        UpdateMemoryRequest {
            content: Some("PRIVATE_UPSTREAM_TRUTH_9911: secret internal rotation schedule.".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let priv_dup1 = remember(
        &paths,
        RememberRequest {
            title: Some("Private Billing Pipeline".to_string()),
            content: "Private billing ledger aggregates merchant payouts every midnight UTC."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("private-scope".to_string()),
            importance: Some(0.9),
            ..Default::default()
        },
    )
    .unwrap();
    let priv_dup2 = remember(
        &paths,
        RememberRequest {
            title: Some("Private Billing Pipeline".to_string()),
            content: "Private billing ledger aggregates merchant payouts every midnight UTC strictly."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("private-scope".to_string()),
            importance: Some(0.5),
            ..Default::default()
        },
    )
    .unwrap();
    let priv_exp = remember(
        &paths,
        RememberRequest {
            title: Some("Private Expired Token Note".to_string()),
            content: "PRIVATE_EXPIRED_MARKER_7733 temporary migration window.".to_string(),
            kind: Some(MemoryKind::Episodic),
            namespace: Some("private-scope".to_string()),
            ttl_days: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    set_memory_expired_in_past(&paths, &priv_exp.id);

    // Populate "guest-scope" with one clean item and one duplicate pair.
    let guest_a = remember(
        &paths,
        RememberRequest {
            title: Some("Guest API Rate Limit".to_string()),
            content: "Guest endpoints allow 100 requests per minute per client key.".to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("guest-scope".to_string()),
            importance: Some(0.85),
            ..Default::default()
        },
    )
    .unwrap();
    let guest_b = remember(
        &paths,
        RememberRequest {
            title: Some("Guest API Rate Limit".to_string()),
            content: "Guest endpoints allow 100 requests per minute per client key standard."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("guest-scope".to_string()),
            importance: Some(0.55),
            ..Default::default()
        },
    )
    .unwrap();

    // Snapshot private items before guest heal.
    let priv_before: Vec<MemoryItem> = load_all_memories(&paths)
        .unwrap()
        .into_iter()
        .filter(|m| m.namespace == "private-scope")
        .collect();

    let guest_scopes = vec!["guest-scope".to_string()];

    // 1. Explicitly requesting a disallowed scope MUST fail closed.
    let disallowed_cfg = BrainHealConfig {
        dry_run: true,
        scope: Some("private-scope".to_string()),
        ..BrainHealConfig::default()
    };
    assert!(
        run_brain_heal_scoped(&paths, &disallowed_cfg, Some(&guest_scopes)).is_err(),
        "requesting private-scope under guest-scope allowlist must fail closed"
    );

    // 2. Empty allowlist MUST fail closed.
    assert!(
        run_brain_heal_scoped(&paths, &BrainHealConfig::default(), Some(&[])).is_err(),
        "empty allowed_scopes must fail closed"
    );

    // 3. Unfiltered guest dry-run must see ONLY guest-scope (zero private leakage).
    let guest_dry =
        run_brain_heal_scoped(&paths, &BrainHealConfig::default(), Some(&guest_scopes)).unwrap();
    let dry_json = serde_json::to_string(&guest_dry).unwrap();
    assert!(!dry_json.contains("private-scope"));
    assert!(!dry_json.contains("PRIVATE_UPSTREAM_TRUTH_9911"));
    assert!(!dry_json.contains("PRIVATE_EXPIRED_MARKER_7733"));
    assert!(!dry_json.contains(&priv_up.id));
    assert!(!dry_json.contains(&priv_dup1.id));
    assert!(!dry_json.contains(&priv_dup2.id));
    assert_eq!(guest_dry.total_memories, 2);
    assert_eq!(guest_dry.expired_found, 0);
    assert_eq!(guest_dry.stale_count, 0);
    assert_eq!(guest_dry.duplicate_clusters_found, 1);

    // 4. Live guest heal mutates ONLY guest-scope; private-scope remains 100% untouched!
    let guest_live_cfg = BrainHealConfig {
        dry_run: false,
        ..BrainHealConfig::default()
    };
    let guest_live =
        run_brain_heal_scoped(&paths, &guest_live_cfg, Some(&guest_scopes)).unwrap();
    assert_eq!(guest_live.duplicates_compacted, 1);
    assert_eq!(guest_live.expired_pruned, 0);
    assert_eq!(guest_live.active_memories, 1);
    assert_eq!(guest_live.health_score, 100);

    let guest_active = list_active_memories(&paths, Some("guest-scope")).unwrap();
    assert_eq!(guest_active.len(), 1);
    assert_eq!(guest_active[0].id, guest_a.id);
    assert_ne!(guest_active[0].id, guest_b.id);

    let priv_after: Vec<MemoryItem> = load_all_memories(&paths)
        .unwrap()
        .into_iter()
        .filter(|m| m.namespace == "private-scope")
        .collect();
    assert_eq!(
        serde_json::to_string(&priv_before).unwrap(),
        serde_json::to_string(&priv_after).unwrap(),
        "private-scope memories must remain 100% untouched by guest-scoped live heal"
    );
}

#[test]
fn test_clean_healthy_and_empty_stores_score_100_grade_a() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // Empty store scores 100 ("A") with zero writes.
    let empty_report = run_brain_heal(&paths, &BrainHealConfig::default()).unwrap();
    assert_eq!(empty_report.health_score, 100);
    assert_eq!(empty_report.health_grade, "A");
    assert_eq!(empty_report.total_memories, 0);
    assert_eq!(empty_report.active_memories, 0);
    assert!(!memories_file(&paths).exists());

    // Populate clean distinct memories.
    let _ = remember(
        &paths,
        RememberRequest {
            title: Some("Primary Language".to_string()),
            content: "PanyaForge core runtime is implemented in Rust 2021 edition.".to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("clean".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let _ = remember(
        &paths,
        RememberRequest {
            title: Some("Atomic Persistence Rule".to_string()),
            content: "Always persist JSONL files via temporary file write and atomic rename."
                .to_string(),
            kind: Some(MemoryKind::Preference),
            namespace: Some("clean".to_string()),
            tags: vec!["standing_rule".to_string()],
            pinned: true,
            ..Default::default()
        },
    )
    .unwrap();
    let _ = remember(
        &paths,
        RememberRequest {
            title: Some("Rejected Pickle Serialization".to_string()),
            content: "Python pickle format was rejected for cross-language state snapshots."
                .to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("clean".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("Unsafe arbitrary code execution on untrusted loads.".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let report = run_brain_heal(&paths, &BrainHealConfig::default()).unwrap();
    assert_eq!(report.health_score, 100);
    assert_eq!(report.health_grade, "A");
    assert_eq!(report.total_memories, 3);
    assert_eq!(report.active_memories, 3);
    assert_eq!(report.stale_count, 0);
    assert_eq!(report.falsified_dead_ends_count, 1);
    assert_eq!(report.standing_rules_count, 1);
    assert_eq!(report.expired_found, 0);
    assert_eq!(report.duplicate_clusters_found, 0);
    assert!(report.contradictions.is_empty());
}

#[test]
fn test_contradictions_not_compacted_and_numeric_thai_detection() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // High lexical overlap (> 0.78) differing ONLY in port number:
    // MUST be flagged as a contradiction and MUST NOT be compacted as a duplicate!
    let port_8080 = remember(
        &paths,
        RememberRequest {
            title: Some("Production API Gateway Port".to_string()),
            content: "The production API gateway server listens on TCP port 8080 with strict TLS termination."
                .to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("net".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let port_9090 = remember(
        &paths,
        RememberRequest {
            title: Some("Production API Gateway Port".to_string()),
            content: "The production API gateway server listens on TCP port 9090 with strict TLS termination."
                .to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("net".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    // Thai polarity contradiction.
    let th_enable = remember(
        &paths,
        RememberRequest {
            title: Some("นโยบายแคชเรดิส".to_string()),
            content: "เปิดการใช้งานระบบแคชเรดิสสำหรับเซสชันผู้ใช้ทั้งหมดในระบบผลิต".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("net".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let th_disable = remember(
        &paths,
        RememberRequest {
            title: Some("นโยบายแคชเรดิส".to_string()),
            content: "ปิดการใช้งานระบบแคชเรดิสสำหรับเซสชันผู้ใช้ทั้งหมดในระบบผลิต".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("net".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    // Run live heal and ensure NEITHER contradicting pair is swallowed by duplicate compaction.
    let live = run_brain_heal(
        &paths,
        &BrainHealConfig {
            dry_run: false,
            auto_compile_skills: false,
            ..BrainHealConfig::default()
        },
    )
    .unwrap();

    assert_eq!(
        live.duplicates_compacted, 0,
        "contradicting high-overlap pairs must NEVER be silently compacted as duplicates"
    );
    assert_eq!(live.active_memories, 4);
    assert!(
        live.contradictions.iter().any(|c| {
            (c.memory_a_id == port_8080.id && c.memory_b_id == port_9090.id)
                || (c.memory_a_id == port_9090.id && c.memory_b_id == port_8080.id)
        }),
        "expected numeric port contradiction, got: {:?}",
        live.contradictions
    );
    assert!(
        live.contradictions.iter().any(|c| {
            (c.memory_a_id == th_enable.id && c.memory_b_id == th_disable.id)
                || (c.memory_a_id == th_disable.id && c.memory_b_id == th_enable.id)
        }),
        "expected Thai polarity contradiction, got: {:?}",
        live.contradictions
    );
}

#[test]
fn test_shared_dependency_key_numeric_conflict_and_max_repair_briefs_cap() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let root_rule = remember(
        &paths,
        RememberRequest {
            title: Some("Cluster Sizing Spec".to_string()),
            content: "Baseline cluster sizing standard for staging and production.".to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("infra".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    // Two derived memories sharing the EXACT same `dependency_key` (same upstream & namespace & writer)
    // with differing numeric assertions even with modest wording overlap.
    let d1 = remember(
        &paths,
        RememberRequest {
            title: Some("Worker Pool Count".to_string()),
            content: "Set worker pool concurrency to 16 threads for peak throughput.".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("infra".to_string()),
            derived_from: vec![root_rule.id.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let d2 = remember(
        &paths,
        RememberRequest {
            title: Some("Executor Size".to_string()),
            content: "Limit background runtime concurrency to 64 threads under load.".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("infra".to_string()),
            derived_from: vec![root_rule.id.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        d1.dependency_key.is_some() && d1.dependency_key == d2.dependency_key,
        "expected both derived memories to share an identical dependency_key"
    );

    // Mutate upstream so BOTH derived memories become stale, then verify `max_repair_briefs = 1`.
    update_memory(
        &paths,
        &root_rule.id,
        UpdateMemoryRequest {
            content: Some("UPDATED_CLUSTER_SPEC: max 32 threads per node.".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let report = run_brain_heal(
        &paths,
        &BrainHealConfig {
            dry_run: true,
            max_repair_briefs: 1,
            ..BrainHealConfig::default()
        },
    )
    .unwrap();

    assert_eq!(report.stale_count, 2, "stale_count must report full count");
    assert_eq!(
        report.stale_repair_briefs.len(),
        1,
        "stale_repair_briefs must respect max_repair_briefs cap"
    );
    assert!(
        report.stale_repair_briefs[0]
            .upstream_current_snippets
            .iter()
            .any(|s| s.contains("UPDATED_CLUSTER_SPEC")),
        "repair brief must contain live updated upstream snippet"
    );

    assert!(
        report.contradictions.iter().any(|c| {
            c.shared_key_or_topic.starts_with("dependency_key:")
                && ((c.memory_a_id == d1.id && c.memory_b_id == d2.id)
                    || (c.memory_a_id == d2.id && c.memory_b_id == d1.id))
        }),
        "expected numeric conflict on shared dependency_key, got: {:?}",
        report.contradictions
    );
}

#[test]
fn test_deterministic_canonical_winner_tiebreak_and_ram_session_eviction() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    clear_stratified_session_cache(&paths, None);

    // Create two near-duplicate memories with EQUAL importance; set deterministic timestamps
    // so the newer one deterministically wins canonical selection.
    let older = remember(
        &paths,
        RememberRequest {
            title: Some("GRPC Keepalive Settings".to_string()),
            content: "Configure gRPC keepalive interval to 30 seconds for long-lived streams."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("rpc".to_string()),
            importance: Some(0.75),
            ..Default::default()
        },
    )
    .unwrap();
    let newer = remember(
        &paths,
        RememberRequest {
            title: Some("GRPC Keepalive Settings".to_string()),
            content: "Configure gRPC keepalive interval to 30 seconds for long-lived streams reliably."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("rpc".to_string()),
            importance: Some(0.75),
            ..Default::default()
        },
    )
    .unwrap();

    // Explicitly assign timestamps so `newer` is strictly newer than `older`.
    let mut items = load_all_memories(&paths).unwrap();
    for item in &mut items {
        if item.id == older.id {
            item.created_at = "2026-01-01T00:00:00Z".to_string();
            item.updated_at = "2026-01-01T00:00:00Z".to_string();
        } else if item.id == newer.id {
            item.created_at = "2026-06-01T00:00:00Z".to_string();
            item.updated_at = "2026-06-01T00:00:00Z".to_string();
        }
    }
    write_memories_raw(&paths, &items);

    // Prime an in-RAM stratified session with timeline referencing both IDs.
    let turn1 = pack_stratified_budget_scoped(
        &paths,
        StratifiedBudgetRequest {
            query: "gRPC keepalive interval".to_string(),
            namespace: Some("rpc".to_string()),
            session_id: Some("rpc-sess-1".to_string()),
            include_timeline: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let epoch_before = turn1.packed.telemetry.session_epoch;

    let report = run_brain_heal(
        &paths,
        &BrainHealConfig {
            dry_run: false,
            auto_compile_skills: false,
            ..BrainHealConfig::default()
        },
    )
    .unwrap();

    assert_eq!(report.duplicate_clusters_found, 1);
    assert_eq!(report.duplicate_clusters[0].canonical_id, newer.id);
    assert_eq!(report.duplicate_clusters[0].duplicate_ids, vec![older.id.clone()]);
    assert_eq!(report.duplicates_compacted, 1);
    assert_eq!(report.ram_sessions_evicted, 1);

    // Next turn in the same session observes epoch bump and zero ghost reference to compacted `older.id`.
    let turn2 = pack_stratified_budget_scoped(
        &paths,
        StratifiedBudgetRequest {
            query: "gRPC keepalive interval".to_string(),
            namespace: Some("rpc".to_string()),
            session_id: Some("rpc-sess-1".to_string()),
            include_timeline: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(
        turn2.packed.telemetry.session_epoch > epoch_before,
        "expected RAM session epoch to bump after eviction (before={}, after={})",
        epoch_before,
        turn2.packed.telemetry.session_epoch
    );
    assert!(
        !turn2.packed.full_text.contains(&older.id),
        "compacted duplicate ID {} must not ghost-leak in stratified RAM session",
        older.id
    );
}
