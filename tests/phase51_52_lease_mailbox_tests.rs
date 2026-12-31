use chrono::{Duration, Utc};
use panyaforge::brain::lease_arbiter::{
    acquire_lease, acquire_lease_at, cancel_wait, detect_cycles_in_wait_edges, detect_deadlocks,
    detect_deadlocks_at, force_release_lease_at, leases_path, list_leases, list_leases_at,
    list_wait_queue_at, normalize_resource_path, release_lease, release_lease_at, renew_lease,
    renew_lease_at, sweep_expired_at, validate_fencing_token_at, AcquireLeaseRequest,
    ForceReleaseLeaseRequest, LeaseAcquireStatus, LeaseMode, ReleaseLeaseRequest,
    RenewLeaseRequest, WaitForEdge,
};
use panyaforge::brain::mailbox::{
    acknowledge_message, acknowledge_message_at, get_thread_scoped_at, mailbox_path,
    mailbox_stats_scoped_at, poll_mailbox, poll_mailbox_at, prune_expired_mailbox_at, send_message,
    send_message_at, send_message_with_cap_at, AcknowledgeMessageRequest, MailboxQuery,
    MailboxSortOrder, MessageKind, MessagePriority, SendMessageRequest,
};
use panyaforge::config::StorePaths;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Barrier};
use tempfile::tempdir;

fn make_store() -> (tempfile::TempDir, StorePaths) {
    let dir = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store dirs");
    (dir, paths)
}

// ============================================================================
// Phase 51: Distributed File & Resource Lease Arbitration Integration Tests
// ============================================================================

#[test]
fn test_phase51_exclusive_vs_shared_semantics_and_hierarchy_overlap() {
    let (_dir, paths) = make_store();
    let t0 = Utc::now();

    // Multiple agents can hold Shared leases on overlapping paths simultaneously.
    let s1 = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("repo".into()),
            resource: "./src/brain//mod.rs".into(),
            agent_id: "reader-1".into(),
            mode: LeaseMode::Shared,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("reader-1 shared");
    assert_eq!(s1.status, LeaseAcquireStatus::Granted);
    let lease_s1 = s1.lease.expect("lease_s1");
    assert_eq!(lease_s1.resource, "src/brain/mod.rs");
    assert_eq!(lease_s1.fencing_token, 1);

    let s2 = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("repo".into()),
            resource: "src/brain".into(),
            agent_id: "reader-2".into(),
            mode: LeaseMode::Shared,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("reader-2 shared parent");
    assert_eq!(s2.status, LeaseAcquireStatus::Granted);
    assert_eq!(s2.lease.as_ref().expect("lease_s2").fencing_token, 2);

    // Exclusive writer on descendant path conflicts with both Shared readers.
    let w_conflict = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("repo".into()),
            resource: "src/brain/mod.rs".into(),
            agent_id: "writer-1".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("writer conflict");
    assert_eq!(w_conflict.status, LeaseAcquireStatus::Conflict);
    assert_eq!(w_conflict.conflicts.len(), 2);

    // Exclusive writer on a non-overlapping sibling path succeeds.
    let w_sibling = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("repo".into()),
            resource: "src/rag/mod.rs".into(),
            agent_id: "writer-1".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("writer sibling");
    assert_eq!(w_sibling.status, LeaseAcquireStatus::Granted);
    assert_eq!(w_sibling.lease.as_ref().expect("lease_w").fencing_token, 3);

    // Another agent requesting Shared on an Exclusively-held file conflicts.
    let s_conflict = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("repo".into()),
            resource: "src/rag/mod.rs".into(),
            agent_id: "reader-3".into(),
            mode: LeaseMode::Shared,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("shared conflict on exclusive");
    assert_eq!(s_conflict.status, LeaseAcquireStatus::Conflict);
    assert_eq!(s_conflict.conflicts.len(), 1);
    assert_eq!(s_conflict.conflicts[0].holder_agent_id, "writer-1");

    // Different scope ("other-repo") is fully isolated and does not conflict.
    let other_scope = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("other-repo".into()),
            resource: "src/rag/mod.rs".into(),
            agent_id: "writer-2".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("other scope acquire");
    assert_eq!(other_scope.status, LeaseAcquireStatus::Granted);
    assert_eq!(other_scope.lease.as_ref().expect("other").fencing_token, 4);
}

#[test]
fn test_phase51_fencing_token_monotonicity_and_stale_writer_rejection() {
    let (_dir, paths) = make_store();
    let t0 = Utc::now();

    let a1 = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("build".into()),
            resource: "Cargo.lock".into(),
            agent_id: "agent-1".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(20),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("a1");
    let l1 = a1.lease.expect("l1");
    assert_eq!(l1.fencing_token, 1);

    // Same agent re-acquires -> monotonic token advances to 2.
    let a1_re = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("build".into()),
            resource: "Cargo.lock".into(),
            agent_id: "agent-1".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(20),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(5),
    )
    .expect("a1 re-acquire");
    assert_eq!(a1_re.status, LeaseAcquireStatus::RenewedExisting);
    let l1_re = a1_re.lease.expect("l1_re");
    assert_eq!(l1_re.fencing_token, 2);

    // Stale token 1 is rejected for renew, release, and validate_fencing_token.
    assert!(renew_lease_at(
        &paths,
        RenewLeaseRequest {
            scope: Some("build".into()),
            lease_id: Some(l1.lease_id.clone()),
            agent_id: "agent-1".into(),
            fencing_token: Some(1),
            ttl_seconds: Some(60),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(6),
    )
    .is_err());

    assert!(release_lease_at(
        &paths,
        ReleaseLeaseRequest {
            scope: Some("build".into()),
            lease_id: Some(l1.lease_id.clone()),
            agent_id: "agent-1".into(),
            fencing_token: Some(1),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(6),
    )
    .is_err());

    let val_stale = validate_fencing_token_at(
        &paths,
        Some("build"),
        "Cargo.lock",
        "agent-1",
        1,
        true,
        None,
        t0 + Duration::seconds(6),
    )
    .expect("validate stale");
    assert!(!val_stale.valid);
    assert_eq!(val_stale.current_fencing_token, Some(2));

    // Expire agent-1's lease and let agent-2 acquire -> token advances to 3!
    let t_expired = t0 + Duration::seconds(30);
    let a2 = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("build".into()),
            resource: "Cargo.lock".into(),
            agent_id: "agent-2".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(60),
            ..Default::default()
        },
        None,
        t_expired,
    )
    .expect("a2 after expiry");
    assert_eq!(a2.status, LeaseAcquireStatus::Granted);
    assert_eq!(a2.reclaimed_expired_count, 1);
    let l2 = a2.lease.expect("l2");
    assert_eq!(l2.fencing_token, 3);

    // Agent-1's old token 2 is now rejected; agent-2's token 3 is valid.
    let val_old_agent = validate_fencing_token_at(
        &paths,
        Some("build"),
        "Cargo.lock",
        "agent-1",
        2,
        true,
        None,
        t_expired,
    )
    .expect("validate old agent");
    assert!(!val_old_agent.valid);

    let val_new_agent = validate_fencing_token_at(
        &paths,
        Some("build"),
        "Cargo.lock",
        "agent-2",
        3,
        true,
        None,
        t_expired,
    )
    .expect("validate new agent");
    assert!(val_new_agent.valid);
}

#[test]
fn test_phase51_ttl_renewal_expiry_sweep_and_admin_force_release() {
    let (_dir, paths) = make_store();
    let t0 = Utc::now();

    let res = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("deploy".into()),
            resource: "k8s/manifest.yaml".into(),
            agent_id: "deployer-1".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(30),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("acquire");
    let lease = res.lease.expect("lease");

    // Renew at t0 + 20s for another 60s -> new expiry is t0 + 80s.
    let renewed = renew_lease_at(
        &paths,
        RenewLeaseRequest {
            scope: Some("deploy".into()),
            lease_id: Some(lease.lease_id.clone()),
            agent_id: "deployer-1".into(),
            fencing_token: Some(lease.fencing_token),
            ttl_seconds: Some(60),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(20),
    )
    .expect("renew");
    assert_eq!(renewed.fencing_token, lease.fencing_token);
    assert_eq!(renewed.ttl_seconds, 60);

    // At t0 + 40s (past original 30s TTL), lease is still active because it was renewed!
    let sweep_early = sweep_expired_at(&paths, t0 + Duration::seconds(40)).expect("sweep early");
    assert_eq!(sweep_early.reclaimed_leases, 0);
    assert_eq!(sweep_early.active_leases_remaining, 1);

    // Queue waiter deployer-2 so force-release reports it.
    let queued = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("deploy".into()),
            resource: "k8s/manifest.yaml".into(),
            agent_id: "deployer-2".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(120),
            queue_on_conflict: true,
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(45),
    )
    .expect("queue waiter");
    assert_eq!(queued.status, LeaseAcquireStatus::Queued);

    // Parent/admin force-releases deployer-1's lease with secret in reason -> redacted!
    let forced = force_release_lease_at(
        &paths,
        ForceReleaseLeaseRequest {
            scope: Some("deploy".into()),
            lease_id: Some(lease.lease_id.clone()),
            requester_agent_id: "orchestrator".into(),
            is_parent_or_admin: true,
            reason: Some("Stuck pod using key sk-proj1234567890abcdefghijkl".into()),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(50),
    )
    .expect("force release");
    assert!(forced.released);
    assert!(forced.forced);
    assert_eq!(forced.waiting_agents, vec!["deployer-2"]);
    let forced_reason = forced
        .released_lease
        .expect("released_lease")
        .reason
        .expect("reason");
    assert!(forced_reason.contains("[REDACTED]"));
    assert!(!forced_reason.contains("sk-proj"));

    // Now deployer-2 can immediately acquire the lease and its wait entry is cleared.
    let d2 = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("deploy".into()),
            resource: "k8s/manifest.yaml".into(),
            agent_id: "deployer-2".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(30),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(51),
    )
    .expect("d2 acquire");
    assert_eq!(d2.status, LeaseAcquireStatus::Granted);
    assert!(list_wait_queue_at(&paths, Some("deploy"), None, t0 + Duration::seconds(51))
        .expect("wait queue")
        .is_empty());

    // Advance past d2's expiry -> sweep reclaims cleanly.
    let sweep_late = sweep_expired_at(&paths, t0 + Duration::seconds(100)).expect("sweep late");
    assert_eq!(sweep_late.reclaimed_leases, 1);
    assert_eq!(sweep_late.active_leases_remaining, 0);
}

#[test]
fn test_phase51_deadlock_cycle_detection_and_wait_cancellation() {
    let (_dir, paths) = make_store();
    let t0 = Utc::now();

    // 2-agent classic AB-BA deadlock scenario.
    acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("swarm".into()),
            resource: "file_a.rs".into(),
            agent_id: "agent-alpha".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("alpha acquires A");

    acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("swarm".into()),
            resource: "file_b.rs".into(),
            agent_id: "agent-beta".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("beta acquires B");

    // Alpha waits for B (held by Beta) -> safe, queued.
    let q_alpha = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("swarm".into()),
            resource: "file_b.rs".into(),
            agent_id: "agent-alpha".into(),
            mode: LeaseMode::Exclusive,
            queue_on_conflict: true,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("alpha waits B");
    assert_eq!(q_alpha.status, LeaseAcquireStatus::Queued);

    // Beta attempts to wait for A (held by Alpha) -> deterministic deadlock rejection!
    let dl = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("swarm".into()),
            resource: "file_a.rs".into(),
            agent_id: "agent-beta".into(),
            mode: LeaseMode::Exclusive,
            queue_on_conflict: true,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("beta deadlock rejected");
    assert_eq!(dl.status, LeaseAcquireStatus::DeadlockRejected);
    let cycle = dl.deadlock.expect("cycle");
    assert_eq!(cycle.agents, vec!["agent-alpha", "agent-beta"]);
    assert_eq!(cycle.resources, vec!["file_a.rs", "file_b.rs"]);

    // Verify pure wait-for graph cycle detector deterministically finds multi-node cycles
    // and keeps scopes separated.
    let edges = vec![
        WaitForEdge {
            scope: "s1".into(),
            waiter_agent_id: "c".into(),
            holder_agent_id: "a".into(),
            resource: "r1".into(),
        },
        WaitForEdge {
            scope: "s1".into(),
            waiter_agent_id: "a".into(),
            holder_agent_id: "b".into(),
            resource: "r2".into(),
        },
        WaitForEdge {
            scope: "s1".into(),
            waiter_agent_id: "b".into(),
            holder_agent_id: "c".into(),
            resource: "r3".into(),
        },
        // Cross-scope edge does NOT merge with s1.
        WaitForEdge {
            scope: "s2".into(),
            waiter_agent_id: "a".into(),
            holder_agent_id: "z".into(),
            resource: "rx".into(),
        },
    ];
    let cycles = detect_cycles_in_wait_edges(&edges);
    assert_eq!(cycles.len(), 1);
    assert_eq!(cycles[0].scope, "s1");
    assert_eq!(cycles[0].agents, vec!["a", "b", "c"]);

    // Cancel Alpha's wait cleanly.
    assert!(cancel_wait(
        &paths,
        Some("swarm"),
        "agent-alpha",
        Some("file_b.rs"),
        None,
        None
    )
    .expect("cancel wait"));
    let report = detect_deadlocks_at(&paths, Some("swarm"), None, t0).expect("deadlocks");
    assert!(!report.has_deadlock);
    assert!(report.wait_for_edges.is_empty());
}

#[test]
fn test_phase51_scope_isolation_and_path_hardening() {
    let (_dir, paths) = make_store();
    let t0 = Utc::now();
    let alpha_scopes = vec!["alpha".to_string()];
    let empty_scopes: Vec<String> = Vec::new();

    // Path traversal / NUL / control char rejection.
    assert!(normalize_resource_path("../secrets.env").is_err());
    assert!(normalize_resource_path("src/../../etc/passwd").is_err());
    assert!(normalize_resource_path("src/bad\0.rs").is_err());
    assert!(normalize_resource_path("src/bad\n.rs").is_err());

    // Admin creates a lease in "beta".
    let beta = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("beta".into()),
            resource: "src/secret.rs".into(),
            agent_id: "beta-agent".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(120),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("beta lease")
    .lease
    .expect("beta lease record");

    // Guest scoped to ["alpha"] cannot acquire, list, renew, release, force-release, or inspect "beta".
    assert!(acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("beta".into()),
            resource: "src/other.rs".into(),
            agent_id: "guest".into(),
            ..Default::default()
        },
        Some(&alpha_scopes),
        t0,
    )
    .is_err());

    assert!(list_leases_at(&paths, Some("beta"), None, None, Some(&alpha_scopes), t0).is_err());
    assert!(detect_deadlocks(&paths, Some("beta"), Some(&alpha_scopes)).is_err());
    assert!(force_release_lease_at(
        &paths,
        ForceReleaseLeaseRequest {
            lease_id: Some(beta.lease_id.clone()),
            requester_agent_id: "guest".into(),
            is_parent_or_admin: true,
            ..Default::default()
        },
        Some(&alpha_scopes),
        t0,
    )
    .is_err());

    // Empty guest scope list fails closed.
    assert!(list_leases_at(&paths, None, None, None, Some(&empty_scopes), t0).is_err());

    // Guest listing with scope=None only sees alpha (zero leaks from beta).
    let alpha_list = list_leases_at(&paths, None, None, None, Some(&alpha_scopes), t0)
        .expect("guest alpha list");
    assert!(alpha_list.is_empty());
}

#[test]
fn test_phase51_24_agent_concurrent_non_overlapping_and_contested_stress() {
    let (_dir, paths) = make_store();
    let agent_count = 24usize;
    let barrier = Arc::new(Barrier::new(agent_count));

    // Part A: 24 concurrent agents acquire 24 disjoint resources, renew, and verify uniqueness.
    let mut handles = Vec::with_capacity(agent_count);
    for idx in 0..agent_count {
        let p = paths.clone();
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let agent = format!("agent-{idx:02}");
            let resource = format!("src/workers/worker_{idx:02}.rs");
            b.wait();
            let res = acquire_lease(
                &p,
                AcquireLeaseRequest {
                    scope: Some("swarm24".into()),
                    resource: resource.clone(),
                    agent_id: agent.clone(),
                    mode: LeaseMode::Exclusive,
                    ttl_seconds: Some(120),
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent acquire");
            assert_eq!(res.status, LeaseAcquireStatus::Granted);
            let lease = res.lease.expect("granted lease");

            let renewed = renew_lease(
                &p,
                RenewLeaseRequest {
                    scope: Some("swarm24".into()),
                    lease_id: Some(lease.lease_id.clone()),
                    agent_id: agent.clone(),
                    fencing_token: Some(lease.fencing_token),
                    ttl_seconds: Some(180),
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent renew");
            assert_eq!(renewed.fencing_token, lease.fencing_token);
            lease
        }));
    }

    let mut tokens: BTreeSet<u64> = BTreeSet::new();
    let mut leases = Vec::with_capacity(agent_count);
    for h in handles {
        let lease = h.join().expect("thread join");
        assert!(
            tokens.insert(lease.fencing_token),
            "duplicate fencing token {} detected!",
            lease.fencing_token
        );
        leases.push(lease);
    }
    assert_eq!(tokens.len(), agent_count);
    assert_eq!(*tokens.iter().next().expect("min"), 1);
    assert_eq!(*tokens.iter().next_back().expect("max"), agent_count as u64);

    let persisted = list_leases(&paths, Some("swarm24"), None, None, None).expect("list 24");
    assert_eq!(persisted.len(), agent_count);
    assert!(leases_path(&paths).is_file());

    // Release all 24 concurrently.
    let rel_barrier = Arc::new(Barrier::new(agent_count));
    let mut rel_handles = Vec::with_capacity(agent_count);
    for lease in leases {
        let p = paths.clone();
        let b = Arc::clone(&rel_barrier);
        rel_handles.push(std::thread::spawn(move || {
            b.wait();
            let rel = release_lease(
                &p,
                ReleaseLeaseRequest {
                    scope: Some("swarm24".into()),
                    lease_id: Some(lease.lease_id),
                    agent_id: lease.holder_agent_id,
                    fencing_token: Some(lease.fencing_token),
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent release");
            assert!(rel.released);
        }));
    }
    for h in rel_handles {
        h.join().expect("release join");
    }
    assert!(list_leases(&paths, Some("swarm24"), None, None, None)
        .expect("empty after release")
        .is_empty());

    // Part B: 24 concurrent agents race for the EXACT SAME exclusive resource -> strictly 1 winner!
    let race_barrier = Arc::new(Barrier::new(agent_count));
    let mut race_handles = Vec::with_capacity(agent_count);
    for idx in 0..agent_count {
        let p = paths.clone();
        let b = Arc::clone(&race_barrier);
        race_handles.push(std::thread::spawn(move || {
            b.wait();
            acquire_lease(
                &p,
                AcquireLeaseRequest {
                    scope: Some("race".into()),
                    resource: "src/shared_hot_file.rs".into(),
                    agent_id: format!("racer-{idx:02}"),
                    mode: LeaseMode::Exclusive,
                    ttl_seconds: Some(60),
                    ..Default::default()
                },
                None,
            )
            .expect("race acquire")
            .status
        }));
    }

    let mut winners = 0usize;
    let mut conflicts = 0usize;
    for h in race_handles {
        match h.join().expect("race join") {
            LeaseAcquireStatus::Granted => winners += 1,
            LeaseAcquireStatus::Conflict => conflicts += 1,
            other => panic!("unexpected race status: {other:?}"),
        }
    }
    assert_eq!(winners, 1, "strictly one agent must win the exclusive lease");
    assert_eq!(conflicts, agent_count - 1);
}

// ============================================================================
// Phase 52: Structured Inter-Agent Typed Mailbox Integration Tests
// ============================================================================

#[test]
fn test_phase52_all_kinds_priority_sorting_and_thread_handoff() {
    let (_dir, paths) = make_store();
    let t0 = Utc::now();

    let kinds_and_prios = [
        (MessageKind::StatusUpdate, MessagePriority::Low, "Status 1"),
        (MessageKind::ReviewRequest, MessagePriority::Normal, "Review PR"),
        (MessageKind::ArtifactReady, MessagePriority::High, "Artifact ready"),
        (MessageKind::BlockerAlert, MessagePriority::Critical, "Critical blocker"),
        (MessageKind::TaskHandoff, MessagePriority::High, "Task handoff"),
    ];

    for (i, (kind, priority, subject)) in kinds_and_prios.into_iter().enumerate() {
        send_message_at(
            &paths,
            SendMessageRequest {
                scope: Some("core".into()),
                from_agent: "coordinator".into(),
                to_agent: Some("worker-1".into()),
                kind,
                priority,
                correlation_id: Some("sprint-51".into()),
                subject: subject.into(),
                body: format!("Payload #{i} for {subject}"),
                ttl_seconds: Some(600),
                ..Default::default()
            },
            None,
            t0 + Duration::seconds(i as i64),
        )
        .expect("send typed message");
    }

    // PriorityFifo: Critical first, then High (FIFO order: ArtifactReady before TaskHandoff), Normal, Low.
    let inbox = poll_mailbox_at(
        &paths,
        &MailboxQuery {
            scope: Some("core".into()),
            agent_id: Some("worker-1".into()),
            unread_only: true,
            sort_order: MailboxSortOrder::PriorityFifo,
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(10),
    )
    .expect("poll priority fifo");

    assert_eq!(inbox.len(), 5);
    assert_eq!(inbox[0].kind, MessageKind::BlockerAlert);
    assert_eq!(inbox[0].priority, MessagePriority::Critical);
    assert_eq!(inbox[1].kind, MessageKind::ArtifactReady);
    assert_eq!(inbox[2].kind, MessageKind::TaskHandoff);
    assert_eq!(inbox[3].kind, MessageKind::ReviewRequest);
    assert_eq!(inbox[4].kind, MessageKind::StatusUpdate);

    // Filter by min_priority = High -> returns 3 messages.
    let high_only = poll_mailbox_at(
        &paths,
        &MailboxQuery {
            scope: Some("core".into()),
            agent_id: Some("worker-1".into()),
            min_priority: Some(MessagePriority::High),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(10),
    )
    .expect("high only");
    assert_eq!(high_only.len(), 3);

    // Acknowledge TaskHandoff with send_ack_reply=true -> emits Ack message into thread.
    let ack_res = acknowledge_message_at(
        &paths,
        AcknowledgeMessageRequest {
            message_id: inbox[2].id.clone(),
            agent_id: "worker-1".into(),
            note: Some("Accepted handoff".into()),
            send_ack_reply: true,
        },
        None,
        t0 + Duration::seconds(12),
    )
    .expect("ack handoff");
    assert!(!ack_res.already_acknowledged);
    assert!(ack_res.message.acked);
    assert_eq!(
        ack_res.ack_reply.as_ref().expect("ack reply").kind,
        MessageKind::Ack
    );

    // Idempotent second ack does not create a duplicate reply.
    let ack_again = acknowledge_message_at(
        &paths,
        AcknowledgeMessageRequest {
            message_id: inbox[2].id.clone(),
            agent_id: "worker-1".into(),
            send_ack_reply: true,
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(13),
    )
    .expect("second ack");
    assert!(ack_again.already_acknowledged);
    assert!(ack_again.ack_reply.is_none());

    // Thread chronological view has all 6 messages (5 original + 1 Ack reply).
    let thread = get_thread_scoped_at(
        &paths,
        "sprint-51",
        Some("core"),
        false,
        None,
        t0 + Duration::seconds(15),
    )
    .expect("thread");
    assert_eq!(thread.len(), 6);
    assert_eq!(thread[5].kind, MessageKind::Ack);

    let stats = mailbox_stats_scoped_at(
        &paths,
        Some("core"),
        Some("worker-1"),
        None,
        t0 + Duration::seconds(15),
    )
    .expect("stats");
    assert_eq!(stats.total_live, 5);
    assert_eq!(stats.unread_count, 4);
    assert!(stats.summary_th.contains("กล่องข้อความ"));
}

#[test]
fn test_phase52_broadcast_expiry_redaction_cap_and_scope_isolation() {
    let (_dir, paths) = make_store();
    let t0 = Utc::now();

    // Send a broadcast with secrets in subject, body, metadata, and artifacts.
    let sent = send_message_with_cap_at(
        &paths,
        SendMessageRequest {
            scope: Some("alpha".into()),
            from_agent: "lead".into(),
            to_agent: None,
            kind: MessageKind::BlockerAlert,
            priority: MessagePriority::Critical,
            subject: "Alert Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456ghi789".into(),
            body: "Exposed AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY in logs".into(),
            metadata: BTreeMap::from([(
                "db_url".into(),
                "postgresql://root:hunter2secret@prod.db:5432/brain".into(),
            )]),
            artifacts: vec!["reports/ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890.log".into()],
            ttl_seconds: Some(60),
            ..Default::default()
        },
        None,
        4,
        t0,
    )
    .expect("send broadcast");
    assert!(sent.redactions_applied >= 4);

    // Verify raw file on disk contains ZERO secret leaks!
    let disk_json = std::fs::read_to_string(mailbox_path(&paths)).expect("read mailbox.json");
    assert!(!disk_json.contains("wJalrXUtnFEMI"));
    assert!(!disk_json.contains("hunter2secret"));
    assert!(!disk_json.contains("ghp_ABCDEFG"));
    assert!(!disk_json.contains("eyJhbGciOiJIUzI1NiJ9"));
    assert!(disk_json.contains("[REDACTED]"));

    // Guest token restricted to ["beta"] fails closed on alpha messages.
    let beta_scopes = vec!["beta".to_string()];
    let empty_scopes: Vec<String> = Vec::new();
    assert!(poll_mailbox_at(
        &paths,
        &MailboxQuery {
            scope: Some("alpha".into()),
            ..Default::default()
        },
        Some(&beta_scopes),
        t0,
    )
    .is_err());

    assert!(send_message_at(
        &paths,
        SendMessageRequest {
            scope: Some("alpha".into()),
            from_agent: "guest-beta".into(),
            subject: "Cross-scope attempt".into(),
            body: "Should fail".into(),
            ..Default::default()
        },
        Some(&beta_scopes),
        t0,
    )
    .is_err());

    assert!(acknowledge_message_at(
        &paths,
        AcknowledgeMessageRequest {
            message_id: sent.message.id.clone(),
            agent_id: "guest-beta".into(),
            ..Default::default()
        },
        Some(&beta_scopes),
        t0,
    )
    .is_err());

    assert!(poll_mailbox_at(&paths, &MailboxQuery::default(), Some(&empty_scopes), t0).is_err());

    // Guest scoped to ["beta"] with scope=None sees 0 messages (never leaks "alpha").
    let beta_view = poll_mailbox_at(&paths, &MailboxQuery::default(), Some(&beta_scopes), t0)
        .expect("beta view");
    assert!(beta_view.is_empty());

    // Advance past 60s TTL -> expired message is excluded by default, cannot be acked, and pruned cleanly.
    let t_expired = t0 + Duration::seconds(65);
    assert!(poll_mailbox_at(
        &paths,
        &MailboxQuery {
            scope: Some("alpha".into()),
            include_expired: false,
            ..Default::default()
        },
        None,
        t_expired,
    )
    .expect("poll after expiry")
    .is_empty());

    assert!(acknowledge_message_at(
        &paths,
        AcknowledgeMessageRequest {
            message_id: sent.message.id.clone(),
            agent_id: "worker-1".into(),
            ..Default::default()
        },
        None,
        t_expired,
    )
    .is_err());

    let pruned = prune_expired_mailbox_at(&paths, t_expired).expect("prune expired");
    assert_eq!(pruned, 1);
}

#[test]
fn test_phase51_52_end_to_end_lease_handoff_protocol_and_24_agent_mailbox_stress() {
    let (_dir, paths) = make_store();
    let t0 = Utc::now();

    // 1. Agent-1 acquires Exclusive lease on src/brain/mailbox.rs.
    let g1 = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("release".into()),
            resource: "src/brain/mailbox.rs".into(),
            agent_id: "sa-01".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(300),
            ..Default::default()
        },
        None,
        t0,
    )
    .expect("sa-01 lease")
    .lease
    .expect("lease");

    // 2. Agent-1 sends structured TaskHandoff message to Agent-2 with fencing_token metadata.
    let handoff = send_message_at(
        &paths,
        SendMessageRequest {
            scope: Some("release".into()),
            from_agent: "sa-01".into(),
            to_agent: Some("sa-02".into()),
            kind: MessageKind::TaskHandoff,
            priority: MessagePriority::High,
            correlation_id: Some("handoff-mailbox-52".into()),
            subject: "Ready for Phase 52 review & integration".into(),
            body: "Releasing exclusive lease now; take over verification.".into(),
            metadata: BTreeMap::from([(
                "previous_fencing_token".into(),
                g1.fencing_token.to_string(),
            )]),
            artifacts: vec!["src/brain/mailbox.rs".into()],
            ttl_seconds: Some(600),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(1),
    )
    .expect("handoff send");

    // 3. Agent-1 releases lease.
    let rel = release_lease_at(
        &paths,
        ReleaseLeaseRequest {
            scope: Some("release".into()),
            lease_id: Some(g1.lease_id.clone()),
            agent_id: "sa-01".into(),
            fencing_token: Some(g1.fencing_token),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(2),
    )
    .expect("sa-01 release");
    assert!(rel.released);

    // 4. Agent-2 polls unread inbox, acknowledges handoff, and acquires lease with higher fencing token.
    let unread = poll_mailbox_at(
        &paths,
        &MailboxQuery {
            scope: Some("release".into()),
            agent_id: Some("sa-02".into()),
            unread_only: true,
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(3),
    )
    .expect("sa-02 poll");
    assert_eq!(unread.len(), 1);
    assert_eq!(unread[0].id, handoff.message.id);

    acknowledge_message_at(
        &paths,
        AcknowledgeMessageRequest {
            message_id: handoff.message.id.clone(),
            agent_id: "sa-02".into(),
            note: Some("Taking over exclusive lease".into()),
            send_ack_reply: true,
        },
        None,
        t0 + Duration::seconds(4),
    )
    .expect("sa-02 ack");

    let g2 = acquire_lease_at(
        &paths,
        AcquireLeaseRequest {
            scope: Some("release".into()),
            resource: "src/brain/mailbox.rs".into(),
            agent_id: "sa-02".into(),
            mode: LeaseMode::Exclusive,
            ttl_seconds: Some(300),
            ..Default::default()
        },
        None,
        t0 + Duration::seconds(5),
    )
    .expect("sa-02 acquire")
    .lease
    .expect("g2");
    assert!(g2.fencing_token > g1.fencing_token);

    // 5. Concurrent 24-agent mailbox send & ack stress test.
    let agent_count = 24usize;
    let barrier = Arc::new(Barrier::new(agent_count));
    let mut handles = Vec::with_capacity(agent_count);
    for idx in 0..agent_count {
        let p = paths.clone();
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let sender = format!("worker-{idx:02}");
            let recipient = format!("reviewer-{idx:02}");
            b.wait();
            let sent = send_message(
                &p,
                SendMessageRequest {
                    scope: Some("stress24".into()),
                    from_agent: sender,
                    to_agent: Some(recipient.clone()),
                    kind: MessageKind::ArtifactReady,
                    priority: MessagePriority::Normal,
                    correlation_id: Some("batch-24".into()),
                    subject: format!("Artifact #{idx:02} ready"),
                    body: format!("Completed shard #{idx:02}."),
                    ttl_seconds: Some(600),
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent send");

            let ack = acknowledge_message(
                &p,
                AcknowledgeMessageRequest {
                    message_id: sent.message.id.clone(),
                    agent_id: recipient,
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent ack");
            assert!(ack.message.acked);
            sent.message.id
        }));
    }

    let mut ids = BTreeSet::new();
    for h in handles {
        let id = h.join().expect("mailbox thread join");
        assert!(ids.insert(id), "duplicate message id generated!");
    }
    assert_eq!(ids.len(), agent_count);

    let all_stress = poll_mailbox(
        &paths,
        &MailboxQuery {
            scope: Some("stress24".into()),
            ..Default::default()
        },
        None,
    )
    .expect("poll stress24");
    assert_eq!(all_stress.len(), agent_count);
    assert!(all_stress.iter().all(|m| m.acked));
}
