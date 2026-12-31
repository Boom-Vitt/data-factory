use chrono::{Duration, Utc};
use panyaforge::brain::audit_chain::{
    append_audit_event, append_audit_event_scoped, audit_chain_path, compute_entry_hash,
    query_audit_scoped, verify_audit_chain, AuditEntry, AuditEventRequest, AuditQuery,
    GENESIS_HASH,
};
use panyaforge::brain::memory::{load_all_memories, memories_file};
use panyaforge::brain::memory_tiering::{
    classify_memory_tier, cold_archive_dir, cold_archive_shard_path, execute_cold_archive_scoped,
    execute_cold_archive_scoped_at, list_cold_archives_scoped, plan_memory_tiering_scoped,
    plan_memory_tiering_scoped_at, thaw_archived_memories, verify_cold_archive_shard,
    ColdArchiveShard, MemoryTier, ProtectionReason, TieringPolicy,
};
use panyaforge::brain::types::{ConceptEdge, ConceptEdgeKind, IdeaStatus, MemoryItem, MemoryKind};
use panyaforge::config::StorePaths;
use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;
use tempfile::tempdir;

fn write_raw_memories(paths: &StorePaths, items: &[MemoryItem]) {
    fs::create_dir_all(&paths.brain).expect("create brain dir");
    let mut buf = String::new();
    for item in items {
        buf.push_str(&serde_json::to_string(item).expect("serialize memory"));
        buf.push('\n');
    }
    fs::write(memories_file(paths), buf).expect("write memories.jsonl");
}

fn make_memory(
    id: &str,
    namespace: &str,
    age_days: i64,
    access_count: u64,
    importance: f32,
) -> MemoryItem {
    let ts = (Utc::now() - Duration::days(age_days)).to_rfc3339();
    MemoryItem {
        id: id.to_string(),
        title: format!("Title {id}"),
        content: format!("Detailed knowledge payload for {id} in {namespace}"),
        kind: MemoryKind::Semantic,
        namespace: namespace.to_string(),
        tags: vec!["phase59".to_string()],
        source_agent: "claude-code".to_string(),
        importance,
        pinned: false,
        created_at: ts.clone(),
        updated_at: ts,
        access_count,
        ..Default::default()
    }
}

// ============================================================================
// Phase 59: Zero-Loss Memory Tiering & Cold Archive Compaction Tests
// ============================================================================

#[test]
fn phase59_tier_classification_and_protection_invariants() {
    let now = Utc::now();
    let policy = TieringPolicy::default();

    let hot = make_memory("mem-hot", "work", 3, 6, 0.85);
    let warm = make_memory("mem-warm", "work", 35, 1, 0.70);
    let cold = make_memory("mem-cold", "work", 65, 0, 0.50);
    let frozen = make_memory("mem-frozen", "work", 260, 0, 0.25);

    let mut pinned = make_memory("mem-pinned", "work", 500, 0, 0.10);
    pinned.pinned = true;

    let mut standing_tag = make_memory("mem-standing-tag", "work", 500, 0, 0.10);
    standing_tag.tags.push("standing_rule".to_string());

    let mut standing_hyphen = make_memory("mem-standing-hyphen", "work", 500, 0, 0.10);
    standing_hyphen.tags.push("STANDING-RULE".to_string());

    let mut falsified_status = make_memory("mem-falsified-status", "work", 500, 0, 0.10);
    falsified_status.idea_status = Some(IdeaStatus::Falsified);

    let mut falsified_reason = make_memory("mem-falsified-reason", "work", 500, 0, 0.10);
    falsified_reason.falsified_reason =
        Some("Cosine pruning degraded Thai recall@5 by 14%".to_string());

    assert_eq!(classify_memory_tier(&hot, &policy, now).tier, MemoryTier::Hot);
    assert_eq!(classify_memory_tier(&warm, &policy, now).tier, MemoryTier::Warm);
    assert_eq!(classify_memory_tier(&cold, &policy, now).tier, MemoryTier::Cold);
    assert_eq!(
        classify_memory_tier(&frozen, &policy, now).tier,
        MemoryTier::Frozen
    );

    let pin_entry = classify_memory_tier(&pinned, &policy, now);
    assert_eq!(pin_entry.tier, MemoryTier::Hot);
    assert!(pin_entry.protected);
    assert!(!pin_entry.archive_candidate);
    assert!(pin_entry
        .protection_reasons
        .contains(&ProtectionReason::Pinned));

    for rule_item in [&standing_tag, &standing_hyphen] {
        let entry = classify_memory_tier(rule_item, &policy, now);
        assert!(
            matches!(entry.tier, MemoryTier::Hot | MemoryTier::Warm),
            "standing rule {} must never demote to {:?}",
            rule_item.id,
            entry.tier
        );
        assert!(entry.protected);
        assert!(!entry.archive_candidate);
        assert!(entry
            .protection_reasons
            .contains(&ProtectionReason::StandingRule));
    }

    for falsified_item in [&falsified_status, &falsified_reason] {
        let entry = classify_memory_tier(falsified_item, &policy, now);
        assert!(
            matches!(entry.tier, MemoryTier::Hot | MemoryTier::Warm),
            "falsified warning {} must never demote to {:?}",
            falsified_item.id,
            entry.tier
        );
        assert!(entry.protected);
        assert!(!entry.archive_candidate);
        assert!(entry
            .protection_reasons
            .contains(&ProtectionReason::FalsifiedWarning));
    }
}

#[test]
fn phase59_dry_run_plan_performs_zero_disk_writes_and_is_deterministic() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let now = Utc::now();
    let items = vec![
        make_memory("mem-01", "work", 2, 4, 0.8),
        make_memory("mem-02", "work", 90, 0, 0.3),
        make_memory("mem-03", "work", 240, 0, 0.2),
    ];
    write_raw_memories(&paths, &items);

    let before_bytes = fs::read(memories_file(&paths)).expect("read memories before");
    let before_entries: Vec<String> = fs::read_dir(&paths.brain)
        .expect("read brain dir")
        .map(|e| e.expect("dir entry").file_name().to_string_lossy().to_string())
        .collect();

    let policy = TieringPolicy::default();
    let plan1 = plan_memory_tiering_scoped_at(&paths, Some("work"), &policy, None, now)
        .expect("plan 1");
    let plan2 = plan_memory_tiering_scoped_at(&paths, Some("work"), &policy, None, now)
        .expect("plan 2");

    // Zero disk writes: cold_archive dir must NOT exist, no lock file left, memories.jsonl unchanged.
    assert!(!cold_archive_dir(&paths).exists());
    assert!(!paths.brain.join("memory_tiering.lock").exists());
    let after_bytes = fs::read(memories_file(&paths)).expect("read memories after");
    assert_eq!(before_bytes, after_bytes);
    let after_entries: Vec<String> = fs::read_dir(&paths.brain)
        .expect("read brain dir after")
        .map(|e| e.expect("dir entry").file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(before_entries, after_entries);

    // Deterministic output & bilingual EN+TH summary.
    assert!(plan1.dry_run);
    assert_eq!(plan1.archive_candidate_ids, vec!["mem-02", "mem-03"]);
    assert_eq!(
        serde_json::to_string(&plan1).expect("ser 1"),
        serde_json::to_string(&plan2).expect("ser 2")
    );
    assert!(plan1.summary_en.contains("Dry-run"));
    assert!(plan1.summary_th.contains("Dry-run"));
}

#[test]
fn phase59_cold_archive_lossless_roundtrip_and_tamper_rejection() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    let now = Utc::now();

    let hot = make_memory("mem-hot", "eng", 2, 5, 0.9);
    let mut pinned = make_memory("mem-pin", "eng", 400, 0, 0.1);
    pinned.pinned = true;

    let mut cold = make_memory("mem-cold", "eng", 95, 0, 0.35);
    cold.metadata
        .insert("origin".to_string(), "phase-59-benchmark".to_string());
    cold.metadata
        .insert("lang".to_string(), "th+en ภาษาไทย".to_string());
    cold.concept_edges.push(ConceptEdge {
        target_id: "mem-hot".to_string(),
        kind: ConceptEdgeKind::Refines,
        note: Some("Earlier prototype".to_string()),
    });
    cold.valid_from = Some("2025-01-01".to_string());
    cold.valid_until = Some("2026-12-31".to_string());

    let mut frozen = make_memory("mem-frozen", "eng", 300, 0, 0.2);
    frozen.tags = vec!["legacy".to_string(), "ไทย".to_string()];

    let mut falsified = make_memory("mem-falsified", "eng", 400, 0, 0.1);
    falsified.idea_status = Some(IdeaStatus::Falsified);
    falsified.falsified_reason = Some("Dead end: lock contention at 1k QPS".to_string());

    write_raw_memories(
        &paths,
        &[
            hot.clone(),
            pinned.clone(),
            cold.clone(),
            frozen.clone(),
            falsified.clone(),
        ],
    );

    let policy = TieringPolicy::default();
    let exec = execute_cold_archive_scoped_at(&paths, Some("eng"), &policy, None, now)
        .expect("execute cold archive");

    assert_eq!(exec.archived_count, 2);
    assert_eq!(exec.remaining_active_count, 3);
    assert_eq!(exec.protected_skipped_count, 2); // pinned + falsified
    let manifest_id = exec.manifest_id.clone().expect("manifest id");
    let manifest = exec.manifest.clone().expect("manifest");
    assert_eq!(manifest.memory_ids, vec!["mem-cold", "mem-frozen"]);
    assert_eq!(manifest.payload_sha256.len(), 64);
    assert_eq!(manifest.manifest_sha256.len(), 64);

    // Remaining active memories must retain hot, pinned, and falsified — NOT cold or frozen.
    let remaining = load_all_memories(&paths).expect("load remaining");
    let remaining_ids: Vec<&str> = remaining.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(remaining_ids.len(), 3);
    assert!(remaining_ids.contains(&"mem-hot"));
    assert!(remaining_ids.contains(&"mem-pin"));
    assert!(remaining_ids.contains(&"mem-falsified"));
    assert!(!remaining_ids.contains(&"mem-cold"));
    assert!(!remaining_ids.contains(&"mem-frozen"));

    // Verify shard file exists under <store>/brain/cold_archive/<manifest_id>.json.
    let shard_path = cold_archive_shard_path(&paths, &manifest_id).expect("shard path");
    assert!(shard_path.is_file());
    let original_shard_bytes = fs::read(&shard_path).expect("read shard");
    let parsed_shard: ColdArchiveShard =
        serde_json::from_slice(&original_shard_bytes).expect("parse shard");
    verify_cold_archive_shard(&parsed_shard).expect("shard verifies cleanly");

    // Tamper test 1: alter 1 byte in archived memory content -> thaw MUST reject & make zero writes.
    let mut tampered_shard = parsed_shard.clone();
    tampered_shard.memories[0].content.push_str(" [TAMPERED]");
    fs::write(
        &shard_path,
        serde_json::to_string_pretty(&tampered_shard).expect("ser tampered"),
    )
    .expect("write tampered shard");

    let memories_before_failed_thaw = fs::read(memories_file(&paths)).expect("read before thaw");
    let tamper_err = thaw_archived_memories(&paths, &manifest_id, None, None)
        .expect_err("tampered payload must be rejected on thaw");
    assert!(
        tamper_err.to_string().contains("SHA-256"),
        "expected SHA-256 mismatch error, got: {tamper_err}"
    );
    assert_eq!(
        fs::read(memories_file(&paths)).expect("read after failed thaw"),
        memories_before_failed_thaw
    );

    // Tamper test 2: alter manifest scope metadata without touching payload -> manifest SHA-256 rejects.
    let mut tampered_manifest_shard = parsed_shard.clone();
    tampered_manifest_shard
        .manifest
        .scopes
        .push("injected".to_string());
    fs::write(
        &shard_path,
        serde_json::to_string_pretty(&tampered_manifest_shard).expect("ser tampered manifest"),
    )
    .expect("write tampered manifest shard");
    let manifest_err = thaw_archived_memories(&paths, &manifest_id, None, None)
        .expect_err("tampered manifest must be rejected");
    assert!(manifest_err.to_string().contains("manifest checksum mismatch"));

    // Restore original untampered shard and verify lossless roundtrip thaw!
    fs::write(&shard_path, &original_shard_bytes).expect("restore valid shard");

    // Partial thaw of mem-cold first.
    let thaw_partial = thaw_archived_memories(
        &paths,
        &manifest_id,
        Some(&["mem-cold".to_string(), "mem-does-not-exist".to_string()]),
        None,
    )
    .expect("partial thaw");
    assert_eq!(thaw_partial.restored_count, 1);
    assert_eq!(thaw_partial.restored_ids, vec!["mem-cold"]);
    assert_eq!(thaw_partial.not_found_ids, vec!["mem-does-not-exist"]);

    // Full thaw restores remaining mem-frozen and reports mem-cold as already_present (idempotent).
    let thaw_full = thaw_archived_memories(&paths, &manifest_id, None, None).expect("full thaw");
    assert_eq!(thaw_full.restored_count, 1);
    assert_eq!(thaw_full.restored_ids, vec!["mem-frozen"]);
    assert_eq!(thaw_full.already_present_ids, vec!["mem-cold"]);
    assert_eq!(thaw_full.verified_payload_sha256, manifest.payload_sha256);

    // Verify exact lossless field-for-field restoration of mem-cold and mem-frozen.
    let all_after = load_all_memories(&paths).expect("load all after thaw");
    assert_eq!(all_after.len(), 5);
    let restored_cold = all_after
        .iter()
        .find(|m| m.id == "mem-cold")
        .expect("mem-cold restored");
    assert_eq!(restored_cold.content, cold.content);
    assert_eq!(restored_cold.title, cold.title);
    assert_eq!(restored_cold.namespace, cold.namespace);
    assert_eq!(restored_cold.metadata, cold.metadata);
    assert_eq!(restored_cold.concept_edges, cold.concept_edges);
    assert_eq!(restored_cold.valid_from, cold.valid_from);
    assert_eq!(restored_cold.valid_until, cold.valid_until);
    assert_eq!(restored_cold.created_at, cold.created_at);

    let restored_frozen = all_after
        .iter()
        .find(|m| m.id == "mem-frozen")
        .expect("mem-frozen restored");
    assert_eq!(restored_frozen.tags, frozen.tags);
    assert_eq!(restored_frozen.content, frozen.content);
}

#[test]
fn phase59_fail_closed_scope_isolation_and_secret_redaction() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    let now = Utc::now();

    let raw_secret = "sk-live-secret1234567890abcdef123456";
    let mut mem_a = make_memory("mem-a-cold", "team_a", 200, 0, 0.2);
    mem_a.content = format!("Connect using token {raw_secret} in staging");
    mem_a.title = format!("Staging key {raw_secret}");

    let mem_b = make_memory("mem-b-cold", "team_b", 200, 0, 0.2);
    write_raw_memories(&paths, &[mem_a, mem_b]);

    let policy = TieringPolicy::default();
    let guest_a = vec!["team_a".to_string()];
    let guest_b = vec!["team_b".to_string()];

    // Empty allowlist fails closed.
    assert!(plan_memory_tiering_scoped(&paths, None, &policy, Some(&[])).is_err());
    assert!(execute_cold_archive_scoped(&paths, None, &policy, Some(&[])).is_err());

    // Guest A requesting team_b fails closed.
    assert!(plan_memory_tiering_scoped(&paths, Some("team_b"), &policy, Some(&guest_a)).is_err());
    assert!(execute_cold_archive_scoped(&paths, Some("team_b"), &policy, Some(&guest_a)).is_err());

    // Guest A planning with None sees ONLY team_a and secret is redacted in plan title.
    let plan_a = plan_memory_tiering_scoped_at(&paths, None, &policy, Some(&guest_a), now)
        .expect("guest a plan");
    assert_eq!(plan_a.total_evaluated, 1);
    assert_eq!(plan_a.archive_candidate_ids, vec!["mem-a-cold"]);
    assert!(!plan_a.entries[0].title.contains(raw_secret));
    assert!(plan_a.entries[0].title.contains("[REDACTED]"));

    // Guest A archives ONLY team_a; team_b stays untouched in memories.jsonl!
    let exec_a = execute_cold_archive_scoped_at(&paths, None, &policy, Some(&guest_a), now)
        .expect("guest a archive");
    assert_eq!(exec_a.archived_count, 1);
    let manifest_a = exec_a.manifest_id.expect("manifest a");

    let remaining = load_all_memories(&paths).expect("remaining");
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, "mem-b-cold");

    // Shard on disk MUST NOT contain raw_secret.
    let shard_text =
        fs::read_to_string(cold_archive_shard_path(&paths, &manifest_a).expect("path"))
            .expect("read shard text");
    assert!(!shard_text.contains(raw_secret));
    assert!(shard_text.contains("[REDACTED]"));

    // Guest B cannot list or thaw Guest A's shard (fail-closed).
    let list_for_b = list_cold_archives_scoped(&paths, Some(&guest_b)).expect("list for b");
    assert!(list_for_b.is_empty());
    let list_for_a = list_cold_archives_scoped(&paths, Some(&guest_a)).expect("list for a");
    assert_eq!(list_for_a.len(), 1);

    let thaw_denied = thaw_archived_memories(&paths, &manifest_a, None, Some(&guest_b))
        .expect_err("guest b must not thaw team_a archive");
    assert!(thaw_denied.to_string().contains("forbidden scope"));

    // Path traversal manifest_id fails closed.
    assert!(thaw_archived_memories(&paths, "../memories", None, None).is_err());

    // Guest A can thaw its own shard cleanly.
    let thaw_a = thaw_archived_memories(&paths, &manifest_a, None, Some(&guest_a))
        .expect("guest a thaw");
    assert_eq!(thaw_a.restored_count, 1);
}

// ============================================================================
// Phase 60: Tamper-Evident Cryptographic Audit Log & Hash Chain Tests
// ============================================================================

fn append_sample_chain(paths: &StorePaths, count: usize) -> Vec<AuditEntry> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let scope = if i % 2 == 0 { "alpha" } else { "beta" };
        let entry = append_audit_event(
            paths,
            AuditEventRequest {
                actor: format!("agent-{}", i % 3),
                action: format!("action.step_{i}"),
                scope: Some(scope.to_string()),
                target_id: format!("target-{i:03}"),
                summary: format!("Audit event #{i} for {scope}"),
            },
        )
        .expect("append sample audit event");
        out.push(entry);
    }
    out
}

#[test]
fn phase60_append_and_verify_hash_chain() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let entries = append_sample_chain(&paths, 5);
    assert_eq!(entries.len(), 5);
    assert_eq!(entries[0].seq, 0);
    assert_eq!(entries[0].prev_hash, GENESIS_HASH);
    for i in 1..entries.len() {
        assert_eq!(entries[i].seq, i as u64);
        assert_eq!(entries[i].prev_hash, entries[i - 1].entry_hash);
        assert_eq!(
            compute_entry_hash(&entries[i]).expect("hash"),
            entries[i].entry_hash
        );
    }

    let report = verify_audit_chain(&paths).expect("verify valid chain");
    assert!(report.valid);
    assert_eq!(report.total_entries, 5);
    assert_eq!(
        report.head_hash.as_deref(),
        Some(entries[4].entry_hash.as_str())
    );
    assert_eq!(report.first_corrupt_seq, None);
    assert_eq!(report.first_corrupt_line, None);
    assert_eq!(report.tamper_reason, None);
}

#[test]
fn phase60_detects_mid_chain_payload_tampering_at_exact_line() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    let entries = append_sample_chain(&paths, 5);

    // Mutate summary on seq 2 (line 3) without updating hashes.
    let path = audit_chain_path(&paths);
    let mut lines: Vec<String> = fs::read_to_string(&path)
        .expect("read chain")
        .lines()
        .map(ToString::to_string)
        .collect();
    let mut modified: AuditEntry = serde_json::from_str(&lines[2]).expect("parse seq 2");
    modified.summary = "TAMPERED SUMMARY BY ATTACKER".to_string();
    lines[2] = serde_json::to_string(&modified).expect("reserialize seq 2");
    fs::write(&path, format!("{}\n", lines.join("\n"))).expect("overwrite chain");

    let report = verify_audit_chain(&paths).expect("verify tampered");
    assert!(!report.valid);
    assert_eq!(report.total_entries, 5);
    assert_eq!(report.first_corrupt_seq, Some(2));
    assert_eq!(report.first_corrupt_line, Some(3));
    assert_eq!(
        report.head_hash.as_deref(),
        Some(entries[1].entry_hash.as_str())
    );
    let reason = report.tamper_reason.expect("tamper reason");
    assert!(reason.contains("line 3"), "expected line 3 in {reason}");
    assert!(reason.contains("entry_hash mismatch"));
    assert!(report.tamper_reason_th.is_some());

    // Appending onto a tampered chain MUST fail closed.
    let append_err = append_audit_event(
        &paths,
        AuditEventRequest {
            actor: "agent".to_string(),
            action: "write".to_string(),
            scope: Some("alpha".to_string()),
            target_id: "t-new".to_string(),
            summary: "Should fail on tampered chain".to_string(),
        },
    )
    .expect_err("must refuse appending to tampered chain");
    assert!(append_err.to_string().contains("tampered"));
}

#[test]
fn phase60_detects_deletion_and_reordering_deterministically() {
    // 1. Mid-chain deletion (remove seq 2 / line 3)
    {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let _entries = append_sample_chain(&paths, 5);
        let path = audit_chain_path(&paths);
        let mut lines: Vec<String> = fs::read_to_string(&path)
            .expect("read")
            .lines()
            .map(ToString::to_string)
            .collect();
        lines.remove(2); // delete seq 2
        fs::write(&path, format!("{}\n", lines.join("\n"))).expect("write deleted");

        let report = verify_audit_chain(&paths).expect("verify deleted");
        assert!(!report.valid);
        assert_eq!(report.total_entries, 4);
        assert_eq!(report.first_corrupt_seq, Some(2));
        assert_eq!(report.first_corrupt_line, Some(3));
        let reason = report.tamper_reason.expect("reason");
        assert!(reason.contains("line 3"));
        assert!(reason.contains("expected seq 2, found seq 3"));
    }

    // 2. Genesis deletion (remove seq 0 / line 1)
    {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let _entries = append_sample_chain(&paths, 3);
        let path = audit_chain_path(&paths);
        let mut lines: Vec<String> = fs::read_to_string(&path)
            .expect("read")
            .lines()
            .map(ToString::to_string)
            .collect();
        lines.remove(0);
        fs::write(&path, format!("{}\n", lines.join("\n"))).expect("write");

        let report = verify_audit_chain(&paths).expect("verify genesis deleted");
        assert!(!report.valid);
        assert_eq!(report.first_corrupt_seq, Some(0));
        assert_eq!(report.first_corrupt_line, Some(1));
    }

    // 3. Reordering (swap seq 1 and seq 2)
    {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let _entries = append_sample_chain(&paths, 4);
        let path = audit_chain_path(&paths);
        let mut lines: Vec<String> = fs::read_to_string(&path)
            .expect("read")
            .lines()
            .map(ToString::to_string)
            .collect();
        lines.swap(1, 2);
        fs::write(&path, format!("{}\n", lines.join("\n"))).expect("write swapped");

        let report = verify_audit_chain(&paths).expect("verify reordered");
        assert!(!report.valid);
        assert_eq!(report.first_corrupt_seq, Some(1));
        assert_eq!(report.first_corrupt_line, Some(2));
        let reason = report.tamper_reason.expect("reason");
        assert!(reason.contains("line 2"));
        assert!(reason.contains("expected seq 1, found seq 2"));
    }

    // 4. Blanked line (replace line 2 with empty line)
    {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let _entries = append_sample_chain(&paths, 3);
        let path = audit_chain_path(&paths);
        let mut lines: Vec<String> = fs::read_to_string(&path)
            .expect("read")
            .lines()
            .map(ToString::to_string)
            .collect();
        lines[1].clear();
        fs::write(&path, format!("{}\n", lines.join("\n"))).expect("write blanked");

        let report = verify_audit_chain(&paths).expect("verify blanked");
        assert!(!report.valid);
        assert_eq!(report.first_corrupt_seq, Some(1));
        assert_eq!(report.first_corrupt_line, Some(2));
        assert!(report
            .tamper_reason
            .expect("reason")
            .contains("blank line"));
    }
}

#[test]
fn phase60_secret_redaction_and_fail_closed_scope_filtering() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let db_secret = "postgres://admin:SuperSecretPass99@db.internal:5432/prod";
    let ghp_secret = "ghp_1234567890abcdefghijklmnopqrstuvwxyz";

    let e0 = append_audit_event(
        &paths,
        AuditEventRequest {
            actor: "agent-a".to_string(),
            action: "memory.remember".to_string(),
            scope: Some("alpha".to_string()),
            target_id: "mem-1".to_string(),
            summary: format!("Migrated {db_secret} with token {ghp_secret}"),
        },
    )
    .expect("append alpha");

    let _e1 = append_audit_event(
        &paths,
        AuditEventRequest {
            actor: "agent-b".to_string(),
            action: "memory.forget".to_string(),
            scope: Some("beta".to_string()),
            target_id: "mem-2".to_string(),
            summary: "Deleted private beta record".to_string(),
        },
    )
    .expect("append beta");

    let _e2 = append_audit_event(
        &paths,
        AuditEventRequest {
            actor: "agent-a".to_string(),
            action: "archive.thaw".to_string(),
            scope: Some("alpha".to_string()),
            target_id: "archive-1".to_string(),
            summary: "Thawed cold shard".to_string(),
        },
    )
    .expect("append alpha 2");

    // Secrets must be redacted both in returned entry and persisted JSONL.
    assert!(!e0.summary.contains("SuperSecretPass99"));
    assert!(!e0.summary.contains(ghp_secret));
    assert!(e0.summary.contains("[REDACTED]"));
    let disk_content = fs::read_to_string(audit_chain_path(&paths)).expect("read jsonl");
    assert!(!disk_content.contains("SuperSecretPass99"));
    assert!(!disk_content.contains(ghp_secret));

    let guest_alpha = vec!["alpha".to_string()];

    // Empty allowlist fails closed.
    assert!(query_audit_scoped(&paths, &AuditQuery::default(), Some(&[])).is_err());

    // Forbidden explicit scope fails closed.
    let bad_query = AuditQuery {
        scope: Some("beta".to_string()),
        ..Default::default()
    };
    assert!(query_audit_scoped(&paths, &bad_query, Some(&guest_alpha)).is_err());

    // Guest append to forbidden scope fails closed.
    assert!(append_audit_event_scoped(
        &paths,
        AuditEventRequest {
            actor: "guest".to_string(),
            action: "probe".to_string(),
            scope: Some("beta".to_string()),
            target_id: "x".to_string(),
            summary: "forbidden write".to_string(),
        },
        Some(&guest_alpha),
    )
    .is_err());

    // Scoped guest query with no explicit scope returns ONLY alpha entries.
    let alpha_entries =
        query_audit_scoped(&paths, &AuditQuery::default(), Some(&guest_alpha)).expect("alpha");
    assert_eq!(alpha_entries.len(), 2);
    assert!(alpha_entries.iter().all(|e| e.scope == "alpha"));

    // Unrestricted query with filters & newest_first ordering.
    let filtered = query_audit_scoped(
        &paths,
        &AuditQuery {
            actor: Some("agent-a".to_string()),
            newest_first: true,
            limit: Some(1),
            ..Default::default()
        },
        None,
    )
    .expect("filtered");
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].seq, 2);

    assert!(verify_audit_chain(&paths).expect("verify").valid);
}

#[test]
fn phase60_concurrent_appends_preserve_valid_chain_via_file_lock() {
    let dir = tempdir().expect("tempdir");
    let paths = Arc::new(StorePaths::from_root(dir.path().to_path_buf()));

    let mut handles = Vec::new();
    for worker in 0..4usize {
        let p = Arc::clone(&paths);
        handles.push(std::thread::spawn(move || {
            for step in 0..5usize {
                append_audit_event(
                    &p,
                    AuditEventRequest {
                        actor: format!("worker-{worker}"),
                        action: "concurrent.append".to_string(),
                        scope: Some("ops".to_string()),
                        target_id: format!("w{worker}-s{step}"),
                        summary: format!("Worker {worker} step {step}"),
                    },
                )
                .expect("concurrent append");
            }
        }));
    }

    for h in handles {
        h.join().expect("thread join");
    }

    let report = verify_audit_chain(&paths).expect("verify concurrent chain");
    assert!(report.valid, "concurrent chain failed: {:?}", report);
    assert_eq!(report.total_entries, 20);

    let all = query_audit_scoped(&paths, &AuditQuery::default(), None).expect("query all");
    assert_eq!(all.len(), 20);
    for (i, entry) in all.iter().enumerate() {
        assert_eq!(entry.seq, i as u64);
    }
}

#[test]
fn phase59_and_60_end_to_end_archive_audit_thaw_workflow() {
    let dir = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    let now = Utc::now();

    let mut mem = make_memory("mem-e2e-cold", "prod", 210, 0, 0.25);
    mem.metadata = BTreeMap::from([("ticket".to_string(), "PF-5960".to_string())]);
    write_raw_memories(&paths, &[mem]);

    let policy = TieringPolicy::default();
    let exec = execute_cold_archive_scoped_at(&paths, Some("prod"), &policy, None, now)
        .expect("archive");
    let manifest_id = exec.manifest_id.expect("manifest");

    let e0 = append_audit_event(
        &paths,
        AuditEventRequest {
            actor: "tiering-daemon".to_string(),
            action: "memory.cold_archive".to_string(),
            scope: Some("prod".to_string()),
            target_id: manifest_id.clone(),
            summary: exec.summary_en.clone(),
        },
    )
    .expect("audit archive");
    assert_eq!(e0.seq, 0);

    let thaw = thaw_archived_memories(&paths, &manifest_id, None, None).expect("thaw");
    assert_eq!(thaw.restored_count, 1);

    let e1 = append_audit_event(
        &paths,
        AuditEventRequest {
            actor: "tiering-daemon".to_string(),
            action: "memory.thaw".to_string(),
            scope: Some("prod".to_string()),
            target_id: manifest_id,
            summary: thaw.summary_en.clone(),
        },
    )
    .expect("audit thaw");
    assert_eq!(e1.seq, 1);
    assert_eq!(e1.prev_hash, e0.entry_hash);

    let report = verify_audit_chain(&paths).expect("verify e2e chain");
    assert!(report.valid);
    assert_eq!(report.total_entries, 2);
}
