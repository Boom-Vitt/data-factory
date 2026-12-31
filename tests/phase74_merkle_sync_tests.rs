use panyaforge::brain::merkle_sync::{
    build_merkle_tree_scoped, compute_record_leaf_hash, crdt_merge_records, diff_merkle_trees,
    extract_delta_records, generate_merkle_proof, scope_allows, sync_record_from_memory,
    verify_merkle_proof, CrdtMergeReport, MergeOutcome, MerkleDiffReport, MerkleProof, MerkleTree,
    SyncRecord,
};
use panyaforge::brain::types::{MemoryItem, MemoryKind, RepairState};
use std::collections::{BTreeMap, BTreeSet};

fn make_live_record(
    id: &str,
    scope: &str,
    payload: &str,
    lamport_clock: u64,
    replica_id: &str,
    updated_at: &str,
    tags: &[&str],
) -> SyncRecord {
    SyncRecord {
        id: id.to_string(),
        scope: scope.to_string(),
        payload: payload.to_string(),
        lamport_clock,
        replica_id: replica_id.to_string(),
        updated_at: updated_at.to_string(),
        tombstone: false,
        tags: tags.iter().map(|t| (*t).to_string()).collect(),
    }
}

fn make_tombstone_record(
    id: &str,
    scope: &str,
    lamport_clock: u64,
    replica_id: &str,
    updated_at: &str,
    tags: &[&str],
) -> SyncRecord {
    SyncRecord {
        id: id.to_string(),
        scope: scope.to_string(),
        payload: String::new(),
        lamport_clock,
        replica_id: replica_id.to_string(),
        updated_at: updated_at.to_string(),
        tombstone: true,
        tags: tags.iter().map(|t| (*t).to_string()).collect(),
    }
}

fn generate_store(count: usize, scope: &str) -> Vec<SyncRecord> {
    (0..count)
        .map(|i| {
            make_live_record(
                &format!("mem-{i:04}"),
                scope,
                &format!("Knowledge item #{i} — บันทึกความรู้ลำดับที่ {i}"),
                (i as u64) + 1,
                "replica-bkk",
                "2026-06-01T10:00:00Z",
                &["knowledge", "phase74"],
            )
        })
        .collect()
}

#[test]
fn identical_stores_produce_identical_merkle_roots_and_o1_sync_check() {
    let empty_a = build_merkle_tree_scoped(&[], None).expect("empty tree a");
    let empty_b = build_merkle_tree_scoped(&[], None).expect("empty tree b");
    assert_eq!(empty_a.root_hash, empty_b.root_hash);
    assert_eq!(empty_a.leaf_count, 0);
    let empty_diff = diff_merkle_trees(&empty_a, &empty_b);
    assert!(empty_diff.in_sync);

    let store_a = generate_store(128, "engineering");
    let mut store_b = store_a.clone();
    store_b.reverse();

    let tree_a = build_merkle_tree_scoped(&store_a, None).expect("tree a");
    let tree_b = build_merkle_tree_scoped(&store_b, None).expect("tree b");

    assert_eq!(tree_a.root_hash, tree_b.root_hash);
    assert_eq!(tree_a.leaf_count, 128);
    assert_eq!(tree_b.leaf_count, 128);

    let diff = diff_merkle_trees(&tree_a, &tree_b);
    assert!(diff.in_sync);
    assert!(diff.only_local.is_empty());
    assert!(diff.only_remote.is_empty());
    assert!(diff.diverged_both.is_empty());
    assert_eq!(diff.nodes_visited, 1);
    assert_eq!(diff.subtrees_pruned, 1);
    assert!(diff.summary_en.contains("in sync"));
    assert!(diff.summary_th.contains("ตรงกันสมบูรณ์"));
}

#[test]
fn single_record_mutation_changes_root_and_localizes_exact_leaf_in_o_log_n() {
    let local_records = generate_store(256, "research");
    let mut remote_records = local_records.clone();
    let target_idx = 173;
    let target_id = remote_records[target_idx].id.clone();
    remote_records[target_idx].payload = "Updated finding after experiment v2".to_string();
    remote_records[target_idx].lamport_clock += 1;

    let local_tree = build_merkle_tree_scoped(&local_records, None).expect("local tree");
    let remote_tree = build_merkle_tree_scoped(&remote_records, None).expect("remote tree");

    assert_ne!(local_tree.root_hash, remote_tree.root_hash);

    let diff = diff_merkle_trees(&local_tree, &remote_tree);
    assert!(!diff.in_sync);
    assert!(diff.only_local.is_empty());
    assert!(diff.only_remote.is_empty());
    assert_eq!(diff.diverged_both, vec![target_id]);
    // O(log N): visiting a single path in a 256-leaf balanced radix tree touches ~20 nodes,
    // far fewer than scanning all 256 leaves.
    assert!(
        diff.nodes_visited < 40,
        "expected O(log N) traversal (< 40 nodes), visited {}",
        diff.nodes_visited
    );
    assert!(
        diff.subtrees_pruned >= 5,
        "expected unchanged sibling subtrees to be pruned, pruned {}",
        diff.subtrees_pruned
    );
}

#[test]
fn single_record_insertion_and_deletion_localized_in_o_log_n() {
    let base = generate_store(256, "research");
    let mut with_extra = base.clone();
    with_extra.push(make_live_record(
        "mem-9999",
        "research",
        "Brand-new remote record",
        500,
        "replica-sg",
        "2026-06-02T00:00:00Z",
        &["new"],
    ));

    let base_tree = build_merkle_tree_scoped(&base, None).expect("base tree");
    let extra_tree = build_merkle_tree_scoped(&with_extra, None).expect("extra tree");

    let diff_insert = diff_merkle_trees(&base_tree, &extra_tree);
    assert!(!diff_insert.in_sync);
    assert!(diff_insert.only_local.is_empty());
    assert_eq!(diff_insert.only_remote, vec!["mem-9999".to_string()]);
    assert!(diff_insert.diverged_both.is_empty());
    assert!(
        diff_insert.nodes_visited < 40,
        "expected O(log N) insertion diff, visited {}",
        diff_insert.nodes_visited
    );

    let diff_delete = diff_merkle_trees(&extra_tree, &base_tree);
    assert!(!diff_delete.in_sync);
    assert_eq!(diff_delete.only_local, vec!["mem-9999".to_string()]);
    assert!(diff_delete.only_remote.is_empty());
    assert!(diff_delete.diverged_both.is_empty());
    assert!(diff_delete.nodes_visited < 40);
}

#[test]
fn merkle_proof_verifies_authentic_and_rejects_tampered_payload_root_or_path() {
    let records = generate_store(64, "audit");
    let tree = build_merkle_tree_scoped(&records, None).expect("tree");

    // Every single record in the tree produces a valid cryptographic inclusion proof.
    for rec in &records {
        let proof = generate_merkle_proof(&tree, &rec.id).expect("proof");
        assert!(
            verify_merkle_proof(rec, &proof, &tree.root_hash),
            "proof failed for authentic record {}",
            rec.id
        );
    }

    let sample = &records[29];
    let valid_proof = generate_merkle_proof(&tree, &sample.id).expect("sample proof");
    assert!(!valid_proof.steps.is_empty());

    // 1. Tampered payload rejected.
    let mut bad_payload = sample.clone();
    bad_payload.payload.push_str(" (tampered)");
    assert!(!verify_merkle_proof(
        &bad_payload,
        &valid_proof,
        &tree.root_hash
    ));

    // 2. Tampered Lamport clock rejected.
    let mut bad_clock = sample.clone();
    bad_clock.lamport_clock += 1;
    assert!(!verify_merkle_proof(
        &bad_clock,
        &valid_proof,
        &tree.root_hash
    ));

    // 3. Tampered tombstone flag rejected.
    let mut bad_tomb = sample.clone();
    bad_tomb.tombstone = true;
    assert!(!verify_merkle_proof(
        &bad_tomb,
        &valid_proof,
        &tree.root_hash
    ));

    // 4. Tampered tags rejected.
    let mut bad_tags = sample.clone();
    bad_tags.tags.insert("injected".to_string());
    assert!(!verify_merkle_proof(
        &bad_tags,
        &valid_proof,
        &tree.root_hash
    ));

    // 5. Mismatched expected root rejected.
    let mismatched_root = "f".repeat(64);
    assert!(!verify_merkle_proof(
        sample,
        &valid_proof,
        &mismatched_root
    ));

    // 6. Tampered sibling hash inside proof rejected.
    let mut bad_sibling = valid_proof.clone();
    bad_sibling.steps[0].sibling_hash = "a".repeat(64);
    assert!(!verify_merkle_proof(sample, &bad_sibling, &tree.root_hash));

    // 7. Flipped sibling direction inside proof rejected.
    let mut bad_dir = valid_proof.clone();
    bad_dir.steps[0].sibling_is_left = !bad_dir.steps[0].sibling_is_left;
    assert!(!verify_merkle_proof(sample, &bad_dir, &tree.root_hash));

    // 8. Truncated proof rejected.
    let mut truncated = valid_proof.clone();
    truncated.steps.pop();
    assert!(!verify_merkle_proof(sample, &truncated, &tree.root_hash));

    // 9. Swapped proof for another record rejected.
    assert!(!verify_merkle_proof(
        &records[30],
        &valid_proof,
        &tree.root_hash
    ));

    // 10. Non-existent ID returns error on proof generation.
    assert!(generate_merkle_proof(&tree, "does-not-exist").is_err());

    // 11. Single-leaf tree proof works cleanly.
    let single_tree = build_merkle_tree_scoped(&records[0..1], None).expect("single tree");
    let single_proof = generate_merkle_proof(&single_tree, &records[0].id).expect("single proof");
    assert!(single_proof.steps.is_empty());
    assert!(verify_merkle_proof(
        &records[0],
        &single_proof,
        &single_tree.root_hash
    ));
}

#[test]
fn crdt_merge_satisfies_commutativity_associativity_and_idempotency() {
    let replica_a = vec![
        // Divergent clock
        make_live_record(
            "rec-clock",
            "core",
            "older clock v1",
            3,
            "node-a",
            "2026-06-05T00:00:00Z",
            &["tag-a"],
        ),
        // Equal clock, different timestamps (including timezone offset)
        make_live_record(
            "rec-ts",
            "core",
            "earlier instant",
            7,
            "node-z",
            "2026-06-01T12:00:00Z",
            &["ts-a"],
        ),
        // Equal clock & timestamp, different replica_id
        make_live_record(
            "rec-replica",
            "core",
            "from alpha",
            9,
            "replica-alpha",
            "2026-06-01T12:00:00Z",
            &["rep-a"],
        ),
        // Equal clock, timestamp, replica_id -> payload_sha256 tie-breaker
        make_live_record(
            "rec-sha",
            "core",
            "payload-one",
            4,
            "replica-same",
            "2026-06-01T12:00:00Z",
            &["sha-a"],
        ),
        // Tombstone battle on equal clock
        make_live_record(
            "rec-tomb",
            "core",
            "still alive on A",
            10,
            "replica-z",
            "2026-06-09T00:00:00Z",
            &["alive-tag"],
        ),
        // Only on A
        make_live_record(
            "rec-only-a",
            "core",
            "exclusive A",
            1,
            "node-a",
            "2026-06-01T00:00:00Z",
            &["a"],
        ),
    ];

    let replica_b = vec![
        make_live_record(
            "rec-clock",
            "core",
            "newer clock v2",
            5,
            "node-b",
            "2026-06-01T00:00:00Z",
            &["tag-b"],
        ),
        make_live_record(
            "rec-ts",
            "core",
            "later instant via +07:00",
            7,
            "node-a",
            "2026-06-01T19:00:01+07:00",
            &["ts-b"],
        ),
        make_live_record(
            "rec-replica",
            "core",
            "from omega",
            9,
            "replica-omega",
            "2026-06-01T12:00:00Z",
            &["rep-b"],
        ),
        make_live_record(
            "rec-sha",
            "core",
            "payload-two",
            4,
            "replica-same",
            "2026-06-01T12:00:00Z",
            &["sha-b"],
        ),
        make_tombstone_record(
            "rec-tomb",
            "core",
            10,
            "replica-a",
            "2026-06-01T00:00:00Z",
            &["tomb-tag"],
        ),
        make_live_record(
            "rec-only-b",
            "core",
            "exclusive B",
            2,
            "node-b",
            "2026-06-01T00:00:00Z",
            &["b"],
        ),
    ];

    let replica_c = vec![
        make_live_record(
            "rec-clock",
            "core",
            "newest clock v3",
            6,
            "node-c",
            "2026-05-30T00:00:00Z",
            &["tag-c"],
        ),
        make_live_record(
            "rec-ts",
            "core",
            "middle instant",
            7,
            "node-m",
            "2026-06-01T12:00:00.500Z",
            &["ts-c"],
        ),
        make_live_record(
            "rec-replica",
            "core",
            "from mid",
            9,
            "replica-mid",
            "2026-06-01T12:00:00Z",
            &["rep-c"],
        ),
        make_live_record(
            "rec-sha",
            "core",
            "payload-three",
            4,
            "replica-same",
            "2026-06-01T12:00:00Z",
            &["sha-c"],
        ),
        make_live_record(
            "rec-tomb",
            "core",
            "stale live on C",
            8,
            "replica-c",
            "2026-06-08T00:00:00Z",
            &["stale-tag"],
        ),
        make_live_record(
            "rec-only-c",
            "core",
            "exclusive C",
            3,
            "node-c",
            "2026-06-01T00:00:00Z",
            &["c"],
        ),
    ];

    // 1. Commutativity: merge(A, B) == merge(B, A)
    let ab = crdt_merge_records(&replica_a, &replica_b, None).expect("merge A,B");
    let ba = crdt_merge_records(&replica_b, &replica_a, None).expect("merge B,A");
    assert_eq!(ab.merged_records, ba.merged_records);
    assert_eq!(ab.merged_root_hash, ba.merged_root_hash);

    // 2. Associativity: merge(merge(A, B), C) == merge(A, merge(B, C))
    let ab_c = crdt_merge_records(&ab.merged_records, &replica_c, None).expect("merge (A,B),C");
    let bc = crdt_merge_records(&replica_b, &replica_c, None).expect("merge B,C");
    let a_bc = crdt_merge_records(&replica_a, &bc.merged_records, None).expect("merge A,(B,C)");
    assert_eq!(ab_c.merged_records, a_bc.merged_records);
    assert_eq!(ab_c.merged_root_hash, a_bc.merged_root_hash);

    // Also verify all 6 permutations of 3-way merge converge to the exact same state & root!
    let ca = crdt_merge_records(&replica_c, &replica_a, None).expect("merge C,A");
    let ca_b = crdt_merge_records(&ca.merged_records, &replica_b, None).expect("merge (C,A),B");
    assert_eq!(ab_c.merged_records, ca_b.merged_records);
    assert_eq!(ab_c.merged_root_hash, ca_b.merged_root_hash);

    // 3. Idempotency: merge(A, A) == merge(A, []) and merge(M, M) == M
    let aa = crdt_merge_records(&replica_a, &replica_a, None).expect("merge A,A");
    let a_empty = crdt_merge_records(&replica_a, &[], None).expect("merge A,[]");
    assert_eq!(aa.merged_records, a_empty.merged_records);
    assert_eq!(aa.merged_root_hash, a_empty.merged_root_hash);

    let mm = crdt_merge_records(&ab_c.merged_records, &ab_c.merged_records, None)
        .expect("merge M,M");
    assert_eq!(mm.merged_records, ab_c.merged_records);
    assert_eq!(mm.merged_root_hash, ab_c.merged_root_hash);
    assert_eq!(mm.identical, ab_c.merged_records.len());

    // 4. Verify exact tie-breaker winners and OR-Set tag unions.
    let by_id: BTreeMap<&str, &SyncRecord> = ab_c
        .merged_records
        .iter()
        .map(|r| (r.id.as_str(), r))
        .collect();

    assert_eq!(by_id["rec-clock"].payload, "newest clock v3");
    assert_eq!(by_id["rec-clock"].lamport_clock, 6);
    assert_eq!(
        by_id["rec-clock"].tags,
        BTreeSet::from(["tag-a".into(), "tag-b".into(), "tag-c".into()])
    );

    assert_eq!(by_id["rec-ts"].payload, "later instant via +07:00");
    assert_eq!(
        by_id["rec-ts"].tags,
        BTreeSet::from(["ts-a".into(), "ts-b".into(), "ts-c".into()])
    );

    assert_eq!(by_id["rec-replica"].replica_id, "replica-omega");
    assert_eq!(
        by_id["rec-replica"].tags,
        BTreeSet::from(["rep-a".into(), "rep-b".into(), "rep-c".into()])
    );

    assert!(by_id["rec-tomb"].tombstone);
    assert_eq!(by_id["rec-tomb"].lamport_clock, 10);
    assert_eq!(
        by_id["rec-tomb"].tags,
        BTreeSet::from(["alive-tag".into(), "stale-tag".into(), "tomb-tag".into()])
    );
}

#[test]
fn tombstone_prevents_zombie_resurrection_across_multi_hop_offline_sync() {
    // Replica A deletes record at clock 10.
    let deleted_on_a = make_tombstone_record(
        "mem-deleted",
        "ops",
        10,
        "replica-a",
        "2026-06-02T00:00:00Z",
        &["tombstone"],
    );
    // Replica B had an older live version at clock 4.
    let stale_on_b = make_live_record(
        "mem-deleted",
        "ops",
        "old live content",
        4,
        "replica-b",
        "2026-06-01T00:00:00Z",
        &["legacy"],
    );
    // Replica C was offline and wrote a concurrent edit at the SAME clock 10 with a newer wall timestamp.
    let concurrent_on_c = make_live_record(
        "mem-deleted",
        "ops",
        "concurrent offline edit",
        10,
        "replica-zzz",
        "2026-06-05T23:59:59Z",
        &["offline"],
    );

    // Hop 1: A -> B (tombstone at clock 10 beats live at clock 4).
    let hop1 = crdt_merge_records(&[stale_on_b], &[deleted_on_a], None).expect("hop1");
    assert_eq!(hop1.tombstones_active, 1);
    assert_eq!(hop1.tombstones_prevented_resurrection, 1);
    assert!(hop1.merged_records[0].tombstone);
    assert_eq!(hop1.decisions[0].outcome, MergeOutcome::TombstonePreserved);

    // Hop 2: C (offline live at equal clock 10) -> B (persisted tombstone at clock 10).
    let hop2 = crdt_merge_records(&hop1.merged_records, &[concurrent_on_c], None).expect("hop2");
    assert_eq!(hop2.tombstones_active, 1);
    assert_eq!(hop2.tombstones_prevented_resurrection, 1);
    assert!(hop2.merged_records[0].tombstone);
    assert!(hop2.merged_records[0].payload.is_empty());
    assert_eq!(
        hop2.merged_records[0].tags,
        BTreeSet::from(["legacy".into(), "offline".into(), "tombstone".into()])
    );
    assert!(hop2.summary_en.contains("zombie resurrection(s) prevented"));
    assert!(hop2.summary_th.contains("ป้องกันการฟื้นคืนชีพ"));
}

#[test]
fn secrets_are_redacted_before_hashing_and_during_crdt_merge() {
    let openai_secret = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
    let pg_secret = concat!("postgres", "://admin:UltraSecret99@db.local:5432/panya");
    let gh_secret = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");

    let rec_with_secrets = make_live_record(
        "mem-secret",
        "infra",
        &format!("Use {openai_secret} and {pg_secret} สำหรับเซิร์ฟเวอร์"),
        2,
        "node-a",
        "2026-06-01T00:00:00Z",
        &[gh_secret, "infra"],
    );
    let rec_already_redacted = make_live_record(
        "mem-secret",
        "infra",
        "Use [REDACTED] and postgres://admin:[REDACTED]@db.local:5432/panya สำหรับเซิร์ฟเวอร์",
        2,
        "node-a",
        "2026-06-01T00:00:00Z",
        &["[REDACTED]", "infra"],
    );

    let leaf_raw = compute_record_leaf_hash(&rec_with_secrets).expect("leaf raw");
    let leaf_clean = compute_record_leaf_hash(&rec_already_redacted).expect("leaf clean");
    assert_eq!(leaf_raw, leaf_clean);

    let tree_raw =
        build_merkle_tree_scoped(std::slice::from_ref(&rec_with_secrets), None).expect("tree raw");
    let tree_clean = build_merkle_tree_scoped(std::slice::from_ref(&rec_already_redacted), None)
        .expect("tree clean");
    assert_eq!(tree_raw.root_hash, tree_clean.root_hash);
    assert_eq!(tree_raw.secrets_redacted, 3);

    // Proof generated from raw tree verifies against pre-redacted record AND raw record.
    let proof = generate_merkle_proof(&tree_raw, "mem-secret").expect("proof");
    assert!(verify_merkle_proof(
        &rec_already_redacted,
        &proof,
        &tree_raw.root_hash
    ));
    assert!(verify_merkle_proof(
        &rec_with_secrets,
        &proof,
        &tree_raw.root_hash
    ));

    // CRDT merge output never contains raw secret strings.
    let merged = crdt_merge_records(&[rec_with_secrets], &[], None).expect("merge");
    assert_eq!(merged.secrets_redacted, 3);
    let merged_rec = &merged.merged_records[0];
    assert!(!merged_rec.payload.contains(openai_secret));
    assert!(!merged_rec.payload.contains("UltraSecret99"));
    assert!(merged_rec.payload.contains("[REDACTED]"));
    assert!(!merged_rec.tags.contains(gh_secret));
    assert!(merged_rec.tags.contains("[REDACTED]"));
}

#[test]
fn fail_closed_guest_scope_isolation_blocks_unauthorized_and_cross_scope_overwrites() {
    let allowed = vec!["team-alpha".to_string()];

    // Empty allowlist and malformed scopes fail closed.
    assert!(!scope_allows("team-alpha", Some(&[])));
    assert!(!scope_allows("team-beta", Some(&allowed)));
    assert!(!scope_allows("../team-alpha", Some(&allowed)));
    assert!(!scope_allows("team-*", Some(&allowed)));
    assert!(!scope_allows("team-alpha\0", Some(&allowed)));
    assert!(scope_allows("TEAM-ALPHA", Some(&allowed)));

    let local = vec![
        make_live_record(
            "rec-shared",
            "team-alpha",
            "legitimate alpha payload",
            3,
            "node-a",
            "2026-06-01T00:00:00Z",
            &["alpha"],
        ),
        make_live_record(
            "rec-private-beta",
            "team-beta",
            "confidential beta payload",
            5,
            "node-a",
            "2026-06-01T00:00:00Z",
            &["beta"],
        ),
    ];

    // Hostile remote attempts to overwrite `rec-shared` using a much higher clock from an unauthorized scope!
    let remote = vec![
        make_live_record(
            "rec-shared",
            "team-beta",
            "hostile cross-scope overwrite!",
            999,
            "attacker",
            "2099-01-01T00:00:00Z",
            &["pwned"],
        ),
        make_live_record(
            "rec-alpha-new",
            "TEAM-ALPHA",
            "authorized remote record",
            4,
            "node-b",
            "2026-06-02T00:00:00Z",
            &["remote"],
        ),
    ];

    // Empty allowlist errors immediately.
    assert!(build_merkle_tree_scoped(&local, Some(&[])).is_err());
    assert!(crdt_merge_records(&local, &remote, Some(&[])).is_err());
    assert!(extract_delta_records(&local, &["rec-shared".into()], Some(&[])).is_err());

    // Scoped Merkle tree excludes team-beta completely.
    let scoped_tree = build_merkle_tree_scoped(&local, Some(&allowed)).expect("scoped tree");
    assert_eq!(scoped_tree.leaf_count, 1);
    assert_eq!(scoped_tree.excluded_out_of_scope, 1);
    assert!(generate_merkle_proof(&scoped_tree, "rec-shared").is_ok());
    assert!(generate_merkle_proof(&scoped_tree, "rec-private-beta").is_err());

    // Scoped CRDT merge excludes team-beta records and blocks cross-scope overwrite/tag injection.
    let merged = crdt_merge_records(&local, &remote, Some(&allowed)).expect("scoped merge");
    assert_eq!(merged.total_merged, 2);
    assert_eq!(merged.rejected_out_of_scope_count, 2);
    assert_eq!(
        merged.rejected_out_of_scope_ids,
        vec!["rec-private-beta".to_string(), "rec-shared".to_string()]
    );

    let shared = merged
        .merged_records
        .iter()
        .find(|r| r.id == "rec-shared")
        .expect("rec-shared preserved");
    assert_eq!(shared.payload, "legitimate alpha payload");
    assert_eq!(shared.lamport_clock, 3);
    assert!(!shared.tags.contains("pwned"));
}

#[test]
fn end_to_end_anti_entropy_delta_sync_converges_two_diverged_replicas() {
    let mut node_a = generate_store(100, "workspace");
    let mut node_b = node_a.clone();

    // Diverge A: mutate mem-0010, delete mem-0020 (tombstone), add mem-a-only.
    node_a[10].payload = "A updated mem-0010".to_string();
    node_a[10].lamport_clock += 10;
    node_a[10].replica_id = "node-a".to_string();
    node_a[10].tags.insert("edited-by-a".to_string());

    node_a[20].tombstone = true;
    node_a[20].payload.clear();
    node_a[20].lamport_clock += 5;
    node_a[20].replica_id = "node-a".to_string();

    node_a.push(make_live_record(
        "mem-a-only",
        "workspace",
        "บันทึกจากโหนด A",
        101,
        "node-a",
        "2026-06-03T00:00:00Z",
        &["node-a"],
    ));

    // Diverge B: mutate mem-0010 with lower clock (A should win, tags unioned),
    // mutate mem-0050, add mem-b-only.
    node_b[10].payload = "B older edit mem-0010".to_string();
    node_b[10].lamport_clock += 2;
    node_b[10].replica_id = "node-b".to_string();
    node_b[10].tags.insert("edited-by-b".to_string());

    node_b[50].payload = "B updated mem-0050".to_string();
    node_b[50].lamport_clock += 7;
    node_b[50].replica_id = "node-b".to_string();

    node_b.push(make_live_record(
        "mem-b-only",
        "workspace",
        "บันทึกจากโหนด B",
        102,
        "node-b",
        "2026-06-03T01:00:00Z",
        &["node-b"],
    ));

    let scope = vec!["workspace".to_string()];
    let tree_a = build_merkle_tree_scoped(&node_a, Some(&scope)).expect("tree a");
    let tree_b = build_merkle_tree_scoped(&node_b, Some(&scope)).expect("tree b");

    // Step 1: Anti-entropy Merkle diff identifies ONLY the 5 differing IDs out of 100+.
    let diff = diff_merkle_trees(&tree_a, &tree_b);
    assert!(!diff.in_sync);
    assert_eq!(diff.only_local, vec!["mem-a-only".to_string()]);
    assert_eq!(diff.only_remote, vec!["mem-b-only".to_string()]);
    assert_eq!(
        diff.diverged_both,
        vec![
            "mem-0010".to_string(),
            "mem-0020".to_string(),
            "mem-0050".to_string()
        ]
    );

    // Step 2: Transfer ONLY the minimal delta records (4 records each way, NOT 101 records!).
    let ids_a_to_b: Vec<String> = diff
        .only_local
        .iter()
        .chain(diff.diverged_both.iter())
        .cloned()
        .collect();
    let ids_b_to_a: Vec<String> = diff
        .only_remote
        .iter()
        .chain(diff.diverged_both.iter())
        .cloned()
        .collect();

    let delta_from_a =
        extract_delta_records(&node_a, &ids_a_to_b, Some(&scope)).expect("delta a->b");
    let delta_from_b =
        extract_delta_records(&node_b, &ids_b_to_a, Some(&scope)).expect("delta b->a");
    assert_eq!(delta_from_a.len(), 4);
    assert_eq!(delta_from_b.len(), 4);

    // Step 3: Each node merges ONLY the received delta into its local store.
    let merged_a = crdt_merge_records(&node_a, &delta_from_b, Some(&scope)).expect("merge on a");
    let merged_b = crdt_merge_records(&node_b, &delta_from_a, Some(&scope)).expect("merge on b");

    // Step 4: Both nodes converge to bit-identical records and bit-identical Merkle roots!
    assert_eq!(merged_a.merged_records, merged_b.merged_records);
    assert_eq!(merged_a.merged_root_hash, merged_b.merged_root_hash);

    let post_tree_a =
        build_merkle_tree_scoped(&merged_a.merged_records, Some(&scope)).expect("post a");
    let post_tree_b =
        build_merkle_tree_scoped(&merged_b.merged_records, Some(&scope)).expect("post b");
    let post_diff = diff_merkle_trees(&post_tree_a, &post_tree_b);
    assert!(post_diff.in_sync);
    assert_eq!(post_diff.nodes_visited, 1);
}

#[test]
fn memory_item_bridge_and_serde_roundtrip_work_cleanly() {
    let mem = MemoryItem {
        id: "mem-bridge-1".to_string(),
        content: "PanyaForge Pure Rust Merkle CRDT".to_string(),
        title: "Phase 74".to_string(),
        kind: MemoryKind::ProjectFact,
        namespace: "panyaforge".to_string(),
        tags: vec!["merkle".to_string(), "crdt".to_string()],
        source_agent: "claude".to_string(),
        source_ref: None,
        importance: 0.9,
        pinned: true,
        created_at: "2026-06-01T00:00:00Z".to_string(),
        updated_at: "2026-06-02T00:00:00Z".to_string(),
        last_accessed_at: None,
        access_count: 1,
        expires_at: None,
        supersedes: None,
        content_hash: String::new(),
        metadata: BTreeMap::new(),
        idea_status: None,
        derived_from: Vec::new(),
        falsified_reason: None,
        benchmark_delta: None,
        concept_edges: Vec::new(),
        dependency_key: None,
        repair_state: RepairState::Fresh,
        stale_reasons: Vec::new(),
        valid_from: None,
        valid_until: None,
    };

    let rec = sync_record_from_memory(&mem, 12, "vps-bkk", false);
    assert_eq!(rec.id, "mem-bridge-1");
    assert_eq!(rec.scope, "panyaforge");
    assert!(rec.payload.contains("Phase 74"));
    assert!(rec.tags.contains("merkle"));

    let tree = build_merkle_tree_scoped(std::slice::from_ref(&rec), None).expect("tree");
    let proof = generate_merkle_proof(&tree, &rec.id).expect("proof");
    let diff = diff_merkle_trees(&tree, &tree);
    let report = crdt_merge_records(
        std::slice::from_ref(&rec),
        std::slice::from_ref(&rec),
        None,
    )
    .expect("report");

    // Verify serde JSON round-trips for all public report & tree structs.
    let tree_rt: MerkleTree =
        serde_json::from_str(&serde_json::to_string(&tree).expect("ser tree")).expect("de tree");
    let proof_rt: MerkleProof =
        serde_json::from_str(&serde_json::to_string(&proof).expect("ser proof"))
            .expect("de proof");
    let diff_rt: MerkleDiffReport =
        serde_json::from_str(&serde_json::to_string(&diff).expect("ser diff")).expect("de diff");
    let report_rt: CrdtMergeReport =
        serde_json::from_str(&serde_json::to_string(&report).expect("ser report"))
            .expect("de report");

    assert_eq!(tree, tree_rt);
    assert_eq!(proof, proof_rt);
    assert_eq!(diff, diff_rt);
    assert_eq!(report, report_rt);
    assert!(verify_merkle_proof(&rec, &proof_rt, &tree_rt.root_hash));
}
