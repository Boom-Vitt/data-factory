//! Comprehensive v0.7 integration & security tests for PanyaForge Multi-Agent Workspace,
//! Nested Subagent Tree, Ephemeral Temp Memory, Interruptible Task Stack, Bilingual EN↔TH
//! Off-Topic Drift / Pullback Guard, `brain_start` integration, fail-closed guest scope
//! isolation, and multi-threaded concurrency safety.

use chrono::{Duration, Utc};
use panyaforge::brain::memory::{list_active_memories, recall, remember};
use panyaforge::brain::start::{build_brain_start, BrainStartRequest};
use panyaforge::brain::types::{MemoryKind, RecallQuery, RememberRequest};
use panyaforge::brain::workspace::{
    check_topic_drift_scoped, checkpoint_task, clear_temp_memories, complete_agent, complete_task,
    get_task_stack_scoped, interrupt_task, list_suspended_task_reminders_scoped,
    promote_temp_memory, read_temp_memories_scoped, register_agent, resume_task, start_task,
    workspace_overview_scoped, workspace_path, write_temp_memory, AgentCompleteRequest,
    AgentRegisterRequest, AgentStatus, DriftLevel, DriftRecommendedAction, TaskCheckpointRequest,
    TaskCompleteRequest, TaskFrameStatus, TaskInterruptRequest, TaskPriority, TaskResumeRequest,
    TaskStartRequest, TaskStep, TaskStepStatus, TempMemoryClearRequest, TempMemoryKind,
    TempMemoryPromoteRequest, TempMemoryReadQuery, TempMemoryVisibility, TempMemoryWriteRequest,
    TopicDriftRequest,
};
use panyaforge::config::StorePaths;
use serde_json::Value;
use std::fs;
use std::sync::{Arc, Barrier};
use std::thread;
use tempfile::tempdir;

fn test_paths(dir: &tempfile::TempDir) -> StorePaths {
    StorePaths::from_root(dir.path().to_path_buf())
}

fn step(title: &str, status: TaskStepStatus) -> TaskStep {
    TaskStep {
        title: title.to_string(),
        status,
        owner_agent_id: None,
        note: None,
    }
}

// ============================================================================
// 1. Multi-Agent + 3-Level Nested Subagent Tree, Cycle Rejection, Conflicts & Handoff
// ============================================================================

#[test]
fn multi_agent_three_level_tree_cycle_rejection_conflicts_and_complete_handoff() {
    let dir = tempdir().expect("tempdir");
    let paths = test_paths(&dir);
    let scope = "project-alpha";
    let conv = "conv-tree-01";

    // Level 0: coordinator
    let coord = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "coordinator".to_string(),
            parent_agent_id: None,
            role: Some("orchestrator".to_string()),
            worktree: Some("/wt/coordinator".to_string()),
            owned_paths: vec!["src/brain/mod.rs".to_string()],
            ttl_minutes: Some(120),
        },
        None,
    )
    .expect("register coordinator");
    assert_eq!(coord.agent.depth, 0);
    assert_eq!(coord.agent.root_agent_id, "coordinator");
    assert_eq!(coord.agent.worktree.as_deref(), Some("/wt/coordinator"));
    assert!(coord.ownership_conflicts.is_empty());

    // Level 1: worker-a under coordinator
    let worker_a = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "worker-a".to_string(),
            parent_agent_id: Some("coordinator".to_string()),
            role: Some("backend-worker".to_string()),
            worktree: Some("/wt/worker-a".to_string()),
            owned_paths: vec![
                "src/brain/workspace.rs".to_string(),
                "src/mcp".to_string(),
            ],
            ttl_minutes: Some(120),
        },
        None,
    )
    .expect("register worker-a");
    assert_eq!(worker_a.agent.depth, 1);
    assert_eq!(worker_a.agent.root_agent_id, "coordinator");
    assert_eq!(worker_a.agent.parent_agent_id.as_deref(), Some("coordinator"));
    assert_eq!(worker_a.agent.worktree.as_deref(), Some("/wt/worker-a"));
    assert!(worker_a.ownership_conflicts.is_empty());

    // Level 2: sub-a1 under worker-a
    let sub_a1 = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "sub-a1".to_string(),
            parent_agent_id: Some("worker-a".to_string()),
            role: Some("qa-subagent".to_string()),
            worktree: Some("/wt/sub-a1".to_string()),
            owned_paths: vec!["tests/v07_multi_agent_task_stack_tests.rs".to_string()],
            ttl_minutes: Some(120),
        },
        None,
    )
    .expect("register sub-a1");
    assert_eq!(sub_a1.agent.depth, 2);
    assert_eq!(sub_a1.agent.root_agent_id, "coordinator");
    assert_eq!(sub_a1.agent.parent_agent_id.as_deref(), Some("worker-a"));
    assert_eq!(sub_a1.agent.worktree.as_deref(), Some("/wt/sub-a1"));
    assert!(sub_a1.ownership_conflicts.is_empty());

    // Verify 3-level nested tree structure in workspace_overview_scoped
    let overview = workspace_overview_scoped(&paths, Some(scope), Some(conv), None)
        .expect("workspace overview");
    assert_eq!(overview.active_agents_count, 3);
    assert_eq!(overview.total_agents_count, 3);
    assert_eq!(overview.agent_tree.len(), 1);
    let root_node = &overview.agent_tree[0];
    assert_eq!(root_node.agent.agent_id, "coordinator");
    assert_eq!(root_node.children.len(), 1);
    let mid_node = &root_node.children[0];
    assert_eq!(mid_node.agent.agent_id, "worker-a");
    assert_eq!(mid_node.children.len(), 1);
    let leaf_node = &mid_node.children[0];
    assert_eq!(leaf_node.agent.agent_id, "sub-a1");
    assert!(leaf_node.children.is_empty());

    // Cycle rejection #1: direct self-parent
    let self_cycle_err = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "self-loop".to_string(),
            parent_agent_id: Some("self-loop".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect_err("direct self-parent must be rejected");
    assert!(
        self_cycle_err.to_string().contains("own parent"),
        "unexpected error: {self_cycle_err}"
    );

    // Cycle rejection #2: indirect 3-node cycle (coordinator -> worker-a -> sub-a1 -> coordinator)
    let indirect_cycle_err = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "coordinator".to_string(),
            parent_agent_id: Some("sub-a1".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect_err("indirect 3-node cycle must be rejected");
    assert!(
        indirect_cycle_err.to_string().contains("cycle"),
        "unexpected error: {indirect_cycle_err}"
    );

    // Cycle rejection #3: indirect 2-node cycle (coordinator -> worker-a -> coordinator)
    let two_node_cycle_err = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "coordinator".to_string(),
            parent_agent_id: Some("worker-a".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect_err("indirect 2-node cycle must be rejected");
    assert!(
        two_node_cycle_err.to_string().contains("cycle"),
        "unexpected error: {two_node_cycle_err}"
    );

    // Overlapping owned_paths conflict detection:
    // (a) exact file match with worker-a's "src/brain/workspace.rs"
    // (b) child file under worker-a's directory prefix "src/mcp"
    // (c) non-overlapping sibling prefix "src/mcp_extra/util.rs" must NOT conflict
    let conflicting_worker = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "worker-conflict".to_string(),
            parent_agent_id: Some("coordinator".to_string()),
            role: Some("conflict-probe".to_string()),
            owned_paths: vec![
                "./src/brain/workspace.rs".to_string(),
                "src/mcp/tools.rs".to_string(),
                "src/mcp_extra/util.rs".to_string(),
            ],
            ..Default::default()
        },
        None,
    )
    .expect("register conflicting worker");
    assert_eq!(conflicting_worker.ownership_conflicts.len(), 2);
    assert!(conflicting_worker
        .ownership_conflicts
        .iter()
        .any(|c| c.owner_agent_id == "worker-a" && c.path == "./src/brain/workspace.rs"));
    assert!(conflicting_worker
        .ownership_conflicts
        .iter()
        .any(|c| c.owner_agent_id == "worker-a" && c.path == "src/mcp/tools.rs"));
    assert!(
        !conflicting_worker
            .ownership_conflicts
            .iter()
            .any(|c| c.path == "src/mcp_extra/util.rs"),
        "sibling prefix src/mcp_extra must not false-positive against src/mcp"
    );

    // Reverse directory prefix conflict: agent claiming parent dir "src/brain" conflicts with
    // coordinator ("src/brain/mod.rs") and worker-a ("src/brain/workspace.rs")
    let parent_dir_worker = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "worker-dir-owner".to_string(),
            parent_agent_id: Some("coordinator".to_string()),
            owned_paths: vec!["src/brain/".to_string()],
            ..Default::default()
        },
        None,
    )
    .expect("register parent-dir worker");
    assert!(parent_dir_worker
        .ownership_conflicts
        .iter()
        .any(|c| c.owner_agent_id == "coordinator"));
    assert!(parent_dir_worker
        .ownership_conflicts
        .iter()
        .any(|c| c.owner_agent_id == "worker-a"));

    // Overview must also surface ownership conflicts
    let overview_conflicts = workspace_overview_scoped(&paths, Some(scope), Some(conv), None)
        .expect("overview with conflicts");
    assert!(!overview_conflicts.ownership_conflicts.is_empty());

    // Subagent sub-a1 writes two temp memories: one private scratch note (to transfer)
    // and one durable finding (to promote into permanent memories.json).
    let temp_transfer = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("sub-a1".to_string()),
            kind: Some(TempMemoryKind::Observation),
            visibility: Some(TempMemoryVisibility::Private),
            title: "Subagent scratch note".to_string(),
            content: "Verified edge cases on task stack depth ordering".to_string(),
            tags: vec!["qa".to_string()],
            ..Default::default()
        },
        None,
    )
    .expect("write sub-a1 transfer temp");

    let temp_promote = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("sub-a1".to_string()),
            kind: Some(TempMemoryKind::PartialResult),
            visibility: Some(TempMemoryVisibility::Subtree),
            title: "Workspace lock invariants".to_string(),
            content: "Exclusive file lock agent_workspace.lock prevents concurrent JSON corruption"
                .to_string(),
            tags: vec!["locking".to_string()],
            ..Default::default()
        },
        None,
    )
    .expect("write sub-a1 promote temp");

    // Complete sub-a1 with handoff summary (containing a secret to verify redaction),
    // transfer_temp_to_parent = true, and selective promote_temp_ids = [temp_promote.id]
    let complete_res = complete_agent(
        &paths,
        AgentCompleteRequest {
            scope: Some(scope.to_string()),
            agent_id: "sub-a1".to_string(),
            handoff_summary: Some(
                "All QA checks passed; redacted key sk-proj-abcdefghijklmnopqrstuvwxyz123456"
                    .to_string(),
            ),
            status: Some(AgentStatus::Completed),
            transfer_temp_to_parent: true,
            promote_temp_ids: vec![temp_promote.id.clone()],
        },
        None,
    )
    .expect("complete sub-a1");

    assert_eq!(complete_res.agent.status, AgentStatus::Completed);
    let summary = complete_res
        .agent
        .handoff_summary
        .as_deref()
        .expect("handoff summary saved");
    assert!(summary.contains("All QA checks passed"));
    assert!(summary.contains("[REDACTED]"));
    assert!(!summary.contains("sk-proj-"));
    assert_eq!(complete_res.transferred_temp_count, 2);
    assert_eq!(complete_res.promoted_memory_ids.len(), 1);

    // Transferred unpromoted note now belongs to parent worker-a and was upgraded from Private -> Subtree
    let worker_temps = read_temp_memories_scoped(
        &paths,
        &TempMemoryReadQuery {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("worker-a".to_string()),
            requester_agent_id: Some("worker-a".to_string()),
            include_promoted: false,
            ..Default::default()
        },
        None,
    )
    .expect("read worker-a transferred temps");
    assert_eq!(worker_temps.len(), 1);
    assert_eq!(worker_temps[0].id, temp_transfer.id);
    assert_eq!(worker_temps[0].agent_id, "worker-a");
    assert_eq!(worker_temps[0].visibility, TempMemoryVisibility::Subtree);

    // Promoted note is searchable in permanent Second Brain memories via recall()
    let hits = recall(
        &paths,
        &RecallQuery {
            query: "agent_workspace.lock prevents concurrent JSON corruption".to_string(),
            namespace: Some(scope.to_string()),
            top_k: 5,
            ..Default::default()
        },
    )
    .expect("recall promoted memory");
    assert!(
        hits.iter()
            .any(|h| h.item.id == complete_res.promoted_memory_ids[0]),
        "promoted temp memory must be discoverable via recall()"
    );

    // After sub-a1 completed, a new live agent owning sub-a1's path has zero conflicts with sub-a1
    let successor = register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "sub-a2".to_string(),
            parent_agent_id: Some("worker-a".to_string()),
            owned_paths: vec!["tests/v07_multi_agent_task_stack_tests.rs".to_string()],
            ..Default::default()
        },
        None,
    )
    .expect("register successor sub-a2");
    assert!(successor.ownership_conflicts.is_empty());
}

// ============================================================================
// 2. Ephemeral Temp Memory: Visibility, Redaction, TTL Pruning, Promotion & Clear
// ============================================================================

#[test]
fn temp_memory_visibility_redaction_ttl_pruning_promotion_and_clear() {
    let dir = tempdir().expect("tempdir");
    let paths = test_paths(&dir);
    let scope = "mem-scope";
    let conv = "conv-temp-01";

    // Build agent hierarchy: coord -> child -> grandchild, plus unrelated outsider
    for (id, parent) in [
        ("coord", None),
        ("child", Some("coord")),
        ("grandchild", Some("child")),
        ("outsider", None),
    ] {
        register_agent(
            &paths,
            AgentRegisterRequest {
                scope: Some(scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: id.to_string(),
                parent_agent_id: parent.map(ToString::to_string),
                ..Default::default()
            },
            None,
        )
        .expect("register agent");
    }

    // child writes one item of each visibility level
    let child_private = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("child".to_string()),
            visibility: Some(TempMemoryVisibility::Private),
            kind: Some(TempMemoryKind::Hypothesis),
            title: "Child private note".to_string(),
            content: "Only child and its coordinator ancestor may read this".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("write child private");

    let child_subtree = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("child".to_string()),
            visibility: Some(TempMemoryVisibility::Subtree),
            kind: Some(TempMemoryKind::Constraint),
            title: "Child subtree note".to_string(),
            content: "Readable by child, coord ancestor, and grandchild descendant".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("write child subtree");

    let child_shared = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("child".to_string()),
            visibility: Some(TempMemoryVisibility::Shared),
            kind: Some(TempMemoryKind::Observation),
            title: "Child shared note".to_string(),
            content: "Readable by every agent in this scope".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("write child shared");

    let read_ids_for = |requester: &str| -> Vec<String> {
        read_temp_memories_scoped(
            &paths,
            &TempMemoryReadQuery {
                scope: Some(scope.to_string()),
                conversation_id: Some(conv.to_string()),
                requester_agent_id: Some(requester.to_string()),
                ..Default::default()
            },
            None,
        )
        .expect("read temp memories")
        .into_iter()
        .map(|m| m.id)
        .collect()
    };

    // Owner sees all 3
    let child_seen = read_ids_for("child");
    assert_eq!(child_seen.len(), 3);
    assert!(child_seen.contains(&child_private.id));
    assert!(child_seen.contains(&child_subtree.id));
    assert!(child_seen.contains(&child_shared.id));

    // Parent/ancestor coordinator oversees child's notes (all 3)
    let coord_seen = read_ids_for("coord");
    assert_eq!(coord_seen.len(), 3);
    assert!(coord_seen.contains(&child_private.id));
    assert!(coord_seen.contains(&child_subtree.id));
    assert!(coord_seen.contains(&child_shared.id));

    // Descendant grandchild sees Subtree + Shared, NEVER parent's Private note
    let grandchild_seen = read_ids_for("grandchild");
    assert_eq!(grandchild_seen.len(), 2);
    assert!(!grandchild_seen.contains(&child_private.id));
    assert!(grandchild_seen.contains(&child_subtree.id));
    assert!(grandchild_seen.contains(&child_shared.id));

    // Unrelated outsider sees Shared ONLY, NEVER Private or Subtree
    let outsider_seen = read_ids_for("outsider");
    assert_eq!(outsider_seen.len(), 1);
    assert!(!outsider_seen.contains(&child_private.id));
    assert!(!outsider_seen.contains(&child_subtree.id));
    assert!(outsider_seen.contains(&child_shared.id));

    // Secret redaction check (sk-proj-... -> [REDACTED])
    let secret = "sk-proj-9876543210fedcba9876543210fedcba";
    let redacted_item = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("coord".to_string()),
            visibility: Some(TempMemoryVisibility::Shared),
            title: format!("Debug key {secret}"),
            content: format!("Found leaked API key {secret} in staging logs"),
            tags: vec![format!("token:{secret}")],
            ..Default::default()
        },
        None,
    )
    .expect("write secret temp");
    assert!(redacted_item.title.contains("[REDACTED]"));
    assert!(redacted_item.content.contains("[REDACTED]"));
    assert!(!redacted_item.title.contains("sk-proj-"));
    assert!(!redacted_item.content.contains("sk-proj-"));
    assert!(redacted_item.tags.iter().all(|t| !t.contains("sk-proj-")));
    let raw_disk = fs::read_to_string(workspace_path(&paths)).expect("read workspace json");
    assert!(
        !raw_disk.contains(secret),
        "raw secret must never be persisted to agent_workspace.json"
    );

    // TTL expiry pruning: craft an expired timestamp directly in agent_workspace.json
    let stale_item = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("coord".to_string()),
            visibility: Some(TempMemoryVisibility::Shared),
            title: "Soon expired scratch".to_string(),
            content: "Temporary TTL probe payload".to_string(),
            ttl_minutes: Some(1),
            ..Default::default()
        },
        None,
    )
    .expect("write stale temp");

    {
        let ws_file = workspace_path(&paths);
        let mut doc: Value =
            serde_json::from_str(&fs::read_to_string(&ws_file).expect("read json"))
                .expect("parse workspace json");
        let expired_ts = (Utc::now() - Duration::minutes(15)).to_rfc3339();
        let arr = doc["temp_memories"]
            .as_array_mut()
            .expect("temp_memories array");
        let mut patched = false;
        for entry in arr.iter_mut() {
            if entry["id"].as_str() == Some(stale_item.id.as_str()) {
                entry["expires_at"] = Value::String(expired_ts.clone());
                patched = true;
            }
        }
        assert!(patched, "failed to locate stale temp memory in json");
        fs::write(
            &ws_file,
            serde_json::to_string_pretty(&doc).expect("serialize patched json"),
        )
        .expect("write patched workspace json");
    }

    // Read immediately hides expired item
    let live_after_expiry = read_temp_memories_scoped(
        &paths,
        &TempMemoryReadQuery {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("read after expiry");
    assert!(!live_after_expiry.iter().any(|m| m.id == stale_item.id));

    // Promoting an expired item must fail
    let exp_promote_err = promote_temp_memory(
        &paths,
        TempMemoryPromoteRequest {
            temp_id: stale_item.id.clone(),
            ..Default::default()
        },
        None,
    )
    .expect_err("promoting expired temp memory must fail");
    assert!(exp_promote_err.to_string().contains("expired"));

    // Next write physically prunes the expired item from disk
    let _trigger_prune = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("coord".to_string()),
            title: "Fresh post-prune item".to_string(),
            content: "Triggers in-place pruning of expired records".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("write trigger prune");
    let pruned_disk = fs::read_to_string(workspace_path(&paths)).expect("read pruned disk");
    assert!(
        !pruned_disk.contains(&stale_item.id),
        "expired temp memory must be pruned from agent_workspace.json on write"
    );

    // Explicit promotion into permanent memories.json + recall verification
    let promo_target = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some("coord".to_string()),
            kind: Some(TempMemoryKind::PartialResult),
            visibility: Some(TempMemoryVisibility::Shared),
            title: "Quorum consensus architecture".to_string(),
            content: "Use Raft quorum consensus with 3 replicas for metadata durability"
                .to_string(),
            tags: vec!["architecture".to_string()],
            ..Default::default()
        },
        None,
    )
    .expect("write promo target");

    let promoted = promote_temp_memory(
        &paths,
        TempMemoryPromoteRequest {
            temp_id: promo_target.id.clone(),
            namespace: Some(scope.to_string()),
            memory_kind: Some(MemoryKind::Decision),
            pinned: Some(true),
            importance: Some(0.92),
        },
        None,
    )
    .expect("promote temp memory");
    assert_eq!(promoted.namespace, scope);
    assert_eq!(
        promoted.temp_item.promoted_memory_id.as_deref(),
        Some(promoted.memory_id.as_str())
    );

    // Recall finds the promoted memory in permanent memories.json
    let recall_hits = recall(
        &paths,
        &RecallQuery {
            query: "Raft quorum consensus 3 replicas metadata durability".to_string(),
            namespace: Some(scope.to_string()),
            top_k: 5,
            ..Default::default()
        },
    )
    .expect("recall promoted memory");
    assert!(
        recall_hits.iter().any(|h| h.item.id == promoted.memory_id),
        "promoted memory must be found by recall()"
    );
    let found = recall_hits
        .iter()
        .find(|h| h.item.id == promoted.memory_id)
        .expect("promoted hit");
    assert!(found.item.pinned);
    assert!(found.item.tags.iter().any(|t| t == "promoted_from_temp"));

    // Promoted item is hidden when include_promoted=false and shown when include_promoted=true
    let without_promoted = read_temp_memories_scoped(
        &paths,
        &TempMemoryReadQuery {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            include_promoted: false,
            ..Default::default()
        },
        None,
    )
    .expect("read without promoted");
    assert!(!without_promoted.iter().any(|m| m.id == promo_target.id));

    let with_promoted = read_temp_memories_scoped(
        &paths,
        &TempMemoryReadQuery {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            include_promoted: true,
            ..Default::default()
        },
        None,
    )
    .expect("read with promoted");
    assert!(with_promoted.iter().any(|m| m.id == promo_target.id));

    // Also add an independent permanent memory before clearing temp memories
    let permanent_mem = remember(
        &paths,
        RememberRequest {
            title: Some("Permanent baseline rule".to_string()),
            content: "Never drop permanent memories when clearing ephemeral scratchpad".to_string(),
            namespace: Some(scope.to_string()),
            kind: Some(MemoryKind::ProjectFact),
            ..Default::default()
        },
    )
    .expect("remember permanent memory");

    // Task-end clear_temp_memories removes ephemeral items without affecting permanent memories
    let cleared = clear_temp_memories(
        &paths,
        TempMemoryClearRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("clear conversation temp memories");
    assert!(cleared.removed_count >= 5);

    let remaining_temp = read_temp_memories_scoped(
        &paths,
        &TempMemoryReadQuery {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            include_promoted: true,
            ..Default::default()
        },
        None,
    )
    .expect("read after clear");
    assert!(remaining_temp.is_empty());

    // Both permanent memories remain intact in memories.json
    let active_permanent =
        list_active_memories(&paths, Some(scope)).expect("list active permanent memories");
    assert!(active_permanent.iter().any(|m| m.id == promoted.memory_id));
    assert!(active_permanent.iter().any(|m| m.id == permanent_mem.id));
}

// ============================================================================
// 3. Deep Nested Conversation Interrupts (3-Level Stack + Auto-Pullback)
// ============================================================================

#[test]
fn nested_three_level_task_interrupts_and_auto_pullback_restore_full_context() {
    let dir = tempdir().expect("tempdir");
    let paths = test_paths(&dir);
    let scope = "stack-scope";
    let conv = "conv-interrupt-01";
    let agent = "lead-agent";

    // Register lead agent and a child subagent
    register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: agent.to_string(),
            role: Some("coordinator".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("register lead agent");

    register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "sub-migration".to_string(),
            parent_agent_id: Some(agent.to_string()),
            role: Some("db-migrator".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("register sub-migration");

    // Start main Task A with 3 steps
    let task_a = start_task(
        &paths,
        TaskStartRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            title: "Ship v0.7 multi-agent engine".to_string(),
            goal: "Implement workspace engine, verify security tests, and deploy release"
                .to_string(),
            steps: vec![
                step("Write core workspace module", TaskStepStatus::InProgress),
                step("Run security isolation test suite", TaskStepStatus::Pending),
                step("Tag and publish v0.7 release", TaskStepStatus::Pending),
            ],
            priority: Some(TaskPriority::High),
            ..Default::default()
        },
        None,
    )
    .expect("start task A");
    assert_eq!(task_a.depth, 0);
    assert_eq!(task_a.status, TaskFrameStatus::Active);

    // Pin a temp memory to Task A
    let temp_a = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            task_id: Some(task_a.id.clone()),
            kind: Some(TempMemoryKind::CheckpointNote),
            title: "Task A progress note".to_string(),
            content: "Core workspace module compiles with 0 clippy warnings".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("write temp A");

    // Checkpoint Task A: step 1 Done, step 2 InProgress, step 3 Pending, attach subagent
    let cp_a = checkpoint_task(
        &paths,
        TaskCheckpointRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            task_id: Some(task_a.id.clone()),
            checkpoint_summary: Some(
                "Step 1 done; ready to execute security isolation test suite".to_string(),
            ),
            steps: Some(vec![
                step("Write core workspace module", TaskStepStatus::Done),
                step("Run security isolation test suite", TaskStepStatus::InProgress),
                step("Tag and publish v0.7 release", TaskStepStatus::Pending),
            ]),
            pin_temp_memory_ids: vec![temp_a.id.clone()],
            attach_subagent_ids: vec!["sub-migration".to_string()],
        },
        None,
    )
    .expect("checkpoint task A");
    assert_eq!(
        cp_a.checkpoint_summary.as_deref(),
        Some("Step 1 done; ready to execute security isolation test suite")
    );
    assert!(cp_a.subagent_ids.iter().any(|s| s == "sub-migration"));

    // Interrupt Task A with Task B (level 2)
    let int_b = interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            checkpoint_summary: Some(
                "Step 1 done; paused right before running security tests".to_string(),
            ),
            interrupt_reason: Some("Customer asked about staging webhook latency".to_string()),
            new_title: "Investigate staging webhook latency".to_string(),
            new_goal: "Profile webhook handler and identify p99 bottleneck".to_string(),
            new_steps: vec![
                step("Inspect webhook latency metrics", TaskStepStatus::InProgress),
                step("Apply timeout fix", TaskStepStatus::Pending),
            ],
            priority: Some(TaskPriority::High),
            pin_temp_memory_ids: vec![],
        },
        None,
    )
    .expect("interrupt A -> B");
    assert_eq!(int_b.stack_depth, 2);
    assert_eq!(
        int_b.suspended_task.as_ref().map(|t| t.id.as_str()),
        Some(task_a.id.as_str())
    );
    let task_b = int_b.active_task;
    assert_eq!(task_b.depth, 1);

    // Write an ephemeral temp memory tied to Task B (to verify clear_task_temp_memory on complete B)
    let temp_b = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            task_id: Some(task_b.id.clone()),
            title: "Task B flamegraph scratch".to_string(),
            content: "DNS lookup took 450ms in staging webhook".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("write temp B");

    // Interrupt Task B with urgent Task C (level 3!)
    let int_c = interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            checkpoint_summary: Some(
                "Identified 450ms DNS bottleneck; pending timeout patch".to_string(),
            ),
            interrupt_reason: Some("P0 production TLS certificate alert".to_string()),
            new_title: "Rotate expiring production TLS certificate".to_string(),
            new_goal: "Renew wildcard TLS cert and reload ingress".to_string(),
            new_steps: vec![step("Renew and reload TLS cert", TaskStepStatus::InProgress)],
            priority: Some(TaskPriority::Urgent),
            pin_temp_memory_ids: vec![],
        },
        None,
    )
    .expect("interrupt B -> C");
    assert_eq!(int_c.stack_depth, 3);
    assert_eq!(
        int_c.suspended_task.as_ref().map(|t| t.id.as_str()),
        Some(task_b.id.as_str())
    );
    let task_c = int_c.active_task;
    assert_eq!(task_c.depth, 2);
    assert_eq!(task_c.priority, TaskPriority::Urgent);

    // Verify full 3-level stack ordering (LIFO: suspended_stack = [B, A])
    let stack = get_task_stack_scoped(&paths, Some(scope), Some(conv), Some(agent), None)
        .expect("get task stack");
    assert_eq!(
        stack.active_task.as_ref().map(|t| t.id.as_str()),
        Some(task_c.id.as_str())
    );
    assert_eq!(stack.suspended_stack.len(), 2);
    assert_eq!(stack.suspended_stack[0].id, task_b.id);
    assert_eq!(stack.suspended_stack[1].id, task_a.id);

    // Complete Task C -> auto-pullback to Task B
    let done_c = complete_task(
        &paths,
        TaskCompleteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            task_id: Some(task_c.id.clone()),
            completion_summary: Some("TLS cert renewed and ingress reloaded".to_string()),
            auto_pullback: true,
            clear_task_temp_memory: true,
        },
        None,
    )
    .expect("complete task C");
    assert_eq!(done_c.completed_task.status, TaskFrameStatus::Completed);
    let pullback_b = done_c.pullback.expect("must auto-pullback Task B");
    assert_eq!(pullback_b.resumed_task.id, task_b.id);
    assert_eq!(pullback_b.resumed_task.status, TaskFrameStatus::Active);
    assert_eq!(pullback_b.resumed_task.resume_count, 1);
    assert_eq!(pullback_b.still_suspended_count, 1);
    assert_eq!(
        pullback_b.resumed_task.checkpoint_summary.as_deref(),
        Some("Identified 450ms DNS bottleneck; pending timeout patch")
    );
    assert!(pullback_b
        .restored_temp_memories
        .iter()
        .any(|m| m.id == temp_b.id));

    // Complete Task B with clear_task_temp_memory: true -> auto-pullback to Task A
    let done_b = complete_task(
        &paths,
        TaskCompleteRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            task_id: Some(task_b.id.clone()),
            completion_summary: Some("Added DNS caching and fixed webhook p99".to_string()),
            auto_pullback: true,
            clear_task_temp_memory: true,
        },
        None,
    )
    .expect("complete task B");
    assert_eq!(done_b.completed_task.status, TaskFrameStatus::Completed);
    assert_eq!(
        done_b.cleared_temp_count, 1,
        "Task B's unpromoted temp memory must be cleared"
    );

    let pullback_a = done_b.pullback.expect("must auto-pullback Task A");
    assert_eq!(pullback_a.resumed_task.id, task_a.id);
    assert_eq!(pullback_a.resumed_task.status, TaskFrameStatus::Active);
    assert_eq!(pullback_a.resumed_task.resume_count, 1);
    assert_eq!(pullback_a.still_suspended_count, 0);
    assert_eq!(
        pullback_a.resumed_task.checkpoint_summary.as_deref(),
        Some("Step 1 done; paused right before running security tests")
    );

    // Remaining steps exclude completed step 1 and preserve exact order of steps 2 & 3
    assert_eq!(pullback_a.remaining_steps.len(), 2);
    assert_eq!(
        pullback_a.remaining_steps[0].title,
        "Run security isolation test suite"
    );
    assert_eq!(
        pullback_a.remaining_steps[1].title,
        "Tag and publish v0.7 release"
    );

    // Restored temp memories include Task A's pinned note and NOT Task B's cleared note
    assert_eq!(pullback_a.restored_temp_memories.len(), 1);
    assert_eq!(pullback_a.restored_temp_memories[0].id, temp_a.id);

    // Related subagents restored
    assert!(pullback_a
        .related_subagents
        .iter()
        .any(|a| a.agent_id == "sub-migration"));

    // Bilingual EN + TH pullback prompts include exact context
    assert!(pullback_a.pullback_prompt_en.contains("[PULLBACK]"));
    assert!(pullback_a
        .pullback_prompt_en
        .contains("Ship v0.7 multi-agent engine"));
    assert!(pullback_a
        .pullback_prompt_en
        .contains("Step 1 done; paused right before running security tests"));
    assert!(pullback_a
        .pullback_prompt_en
        .contains("Run security isolation test suite"));

    assert!(pullback_a.pullback_prompt_th.contains("[PULLBACK]"));
    assert!(pullback_a
        .pullback_prompt_th
        .contains("กลับมาสานต่องาน"));
    assert!(pullback_a
        .pullback_prompt_th
        .contains("Ship v0.7 multi-agent engine"));
    assert!(pullback_a
        .pullback_prompt_th
        .contains("Step 1 done; paused right before running security tests"));
    assert!(pullback_a
        .pullback_prompt_th
        .contains("Run security isolation test suite"));

    // Verify manual resume_task also works when switching between active & suspended tasks
    let side = interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            new_title: "Quick doc tweak".to_string(),
            new_goal: "Fix typo in README".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("interrupt A -> side");
    let resumed_a = resume_task(
        &paths,
        TaskResumeRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            task_id: Some(task_a.id.clone()),
            current_checkpoint_summary: Some("README typo halfway fixed".to_string()),
        },
        None,
    )
    .expect("manual resume task A");
    assert_eq!(resumed_a.resumed_task.id, task_a.id);
    assert_eq!(resumed_a.resumed_task.resume_count, 2);
    assert_eq!(resumed_a.still_suspended_count, 1);

    let final_stack = get_task_stack_scoped(&paths, Some(scope), Some(conv), Some(agent), None)
        .expect("final stack");
    assert_eq!(
        final_stack.suspended_stack[0].id, side.active_task.id,
        "previous active task must be suspended with its checkpoint"
    );
    assert_eq!(
        final_stack.suspended_stack[0]
            .checkpoint_summary
            .as_deref(),
        Some("README typo halfway fixed")
    );
}

// ============================================================================
// 4. Bilingual EN↔TH Off-Topic Drift Detection & Pullback Guard
// ============================================================================

#[test]
fn bilingual_en_th_topic_drift_detection_and_pullback_guard() {
    let dir = tempdir().expect("tempdir");
    let paths = test_paths(&dir);
    let scope = "drift-scope";
    let conv = "conv-drift-01";
    let agent = "bilingual-agent";

    // Start English technical main task with rich cross-lingual concepts (database, cache, backup)
    let main_task = start_task(
        &paths,
        TaskStartRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            title: "Migrate PostgreSQL database and Redis cache backup".to_string(),
            goal: "Upgrade SQL database schema and verify Redis cache backup recovery".to_string(),
            steps: vec![
                step("Verify database backup snapshot", TaskStepStatus::InProgress),
                step("Warm Redis cache after migration", TaskStepStatus::Pending),
            ],
            priority: Some(TaskPriority::High),
            ..Default::default()
        },
        None,
    )
    .expect("start EN main task");

    // 4a. Cross-lingual Thai on-topic query -> Aligned / ContinueActive
    let th_on_topic = check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            message: "ช่วยตรวจสอบฐานข้อมูลกับการสำรองข้อมูลแคชหน่อย".to_string(),
            lang: None,
        },
        None,
    )
    .expect("check cross-lingual Thai on-topic");
    assert!(th_on_topic.on_topic, "Thai query on DB+cache+backup must stay on-topic");
    assert_eq!(th_on_topic.drift_level, DriftLevel::Aligned);
    assert_eq!(
        th_on_topic.recommended_action,
        DriftRecommendedAction::ContinueActive
    );

    // 4b. Off-topic Thai tangent -> OffTopicInterrupt / SuggestInterrupt with [PULLBACK REMINDER]
    let th_tangent = check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            message: "เดี๋ยวแป๊บนะ นอกเรื่องหน่อย วันนี้กินอะไรดี".to_string(),
            lang: None,
        },
        None,
    )
    .expect("check Thai tangent");
    assert!(!th_tangent.on_topic);
    assert_eq!(th_tangent.drift_level, DriftLevel::OffTopicInterrupt);
    assert_eq!(
        th_tangent.recommended_action,
        DriftRecommendedAction::SuggestInterrupt
    );
    let th_reminder = th_tangent
        .pullback_prompt
        .as_deref()
        .expect("Thai tangent must produce pullback reminder");
    assert!(th_reminder.contains("[PULLBACK REMINDER]"));
    assert!(th_reminder.contains(&main_task.title));

    // 4c. Off-topic English tangent -> OffTopicInterrupt / SuggestInterrupt with [PULLBACK REMINDER]
    let en_tangent = check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            message: "by the way, quick question about weather in Tokyo".to_string(),
            lang: None,
        },
        None,
    )
    .expect("check English tangent");
    assert!(!en_tangent.on_topic);
    assert_eq!(en_tangent.drift_level, DriftLevel::OffTopicInterrupt);
    assert_eq!(
        en_tangent.recommended_action,
        DriftRecommendedAction::SuggestInterrupt
    );
    let en_reminder = en_tangent
        .pullback_prompt
        .as_deref()
        .expect("EN tangent must produce pullback reminder");
    assert!(en_reminder.contains("[PULLBACK REMINDER]"));
    assert!(en_reminder.contains(&main_task.title));

    // Push the side-quest onto the task stack so main_task is now suspended
    interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            checkpoint_summary: Some("DB snapshot checksum verified".to_string()),
            interrupt_reason: Some("Quick lunch and weather chat".to_string()),
            new_title: "Check weather in Tokyo and lunch spots".to_string(),
            new_goal: "Answer casual Tokyo weather and lunch question".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("interrupt with side-quest");

    // 4d. Thai return cue -> ReturnSignal / PullbackToSuspended with matched_suspended_task_id
    let th_return = check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            message: "กลับไปเรื่องเดิมต่อเลย".to_string(),
            lang: None,
        },
        None,
    )
    .expect("check Thai return signal");
    assert_eq!(th_return.drift_level, DriftLevel::ReturnSignal);
    assert_eq!(
        th_return.recommended_action,
        DriftRecommendedAction::PullbackToSuspended
    );
    assert_eq!(
        th_return.matched_suspended_task_id.as_deref(),
        Some(main_task.id.as_str())
    );
    assert!(th_return
        .pullback_prompt
        .as_deref()
        .is_some_and(|p| p.contains("[PULLBACK REMINDER]")));

    // 4e. English return cue -> ReturnSignal / PullbackToSuspended with matched_suspended_task_id
    let en_return = check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            message: "back to the main task now please".to_string(),
            lang: Some("en".to_string()),
        },
        None,
    )
    .expect("check EN return signal");
    assert_eq!(en_return.drift_level, DriftLevel::ReturnSignal);
    assert_eq!(
        en_return.recommended_action,
        DriftRecommendedAction::PullbackToSuspended
    );
    assert_eq!(
        en_return.matched_suspended_task_id.as_deref(),
        Some(main_task.id.as_str())
    );

    // 4f. Implicit topic match to suspended task (no explicit return cue phrase!) -> PullbackToSuspended
    let implicit_match = check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            message: "PostgreSQL database schema migration and Redis cache backup".to_string(),
            lang: Some("en".to_string()),
        },
        None,
    )
    .expect("check implicit match to suspended task");
    assert_eq!(implicit_match.drift_level, DriftLevel::ReturnSignal);
    assert_eq!(
        implicit_match.recommended_action,
        DriftRecommendedAction::PullbackToSuspended
    );
    assert_eq!(
        implicit_match.matched_suspended_task_id.as_deref(),
        Some(main_task.id.as_str())
    );

    // 4g. Cross-lingual Thai implicit return match to suspended English database task
    let crosslingual_implicit = check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: Some(agent.to_string()),
            message: "ระบบฐานข้อมูลและการสำรองข้อมูลแคชพร้อมหรือยัง".to_string(),
            lang: None,
        },
        None,
    )
    .expect("check cross-lingual implicit return match");
    assert_eq!(crosslingual_implicit.drift_level, DriftLevel::ReturnSignal);
    assert_eq!(
        crosslingual_implicit.recommended_action,
        DriftRecommendedAction::PullbackToSuspended
    );
    assert_eq!(
        crosslingual_implicit.matched_suspended_task_id.as_deref(),
        Some(main_task.id.as_str())
    );
}

// ============================================================================
// 5. `build_brain_start` Integration: Read-Only Suspended Task Surfacing & Scope Isolation
// ============================================================================

#[test]
fn brain_start_surfaces_suspended_tasks_read_only_with_strict_scope_isolation() {
    let dir = tempdir().expect("tempdir");
    let paths = test_paths(&dir);

    // Case A: Fresh store — workspace file does not exist -> zero disk writes!
    let ws_file = workspace_path(&paths);
    assert!(!ws_file.exists());
    let empty_briefing = build_brain_start(
        &paths,
        &BrainStartRequest {
            scope: Some("alpha".to_string()),
            lang: Some("en".to_string()),
            ..Default::default()
        },
    )
    .expect("brain_start on empty store");
    assert_eq!(empty_briefing.suspended_tasks_count, 0);
    assert!(empty_briefing.suspended_task_reminders.is_empty());
    assert!(
        !ws_file.exists(),
        "build_brain_start must be strictly read-only and never create agent_workspace.json"
    );

    // Seed suspended tasks in two separate scopes: alpha and beta
    let alpha_main = start_task(
        &paths,
        TaskStartRequest {
            scope: Some("alpha".to_string()),
            conversation_id: Some("conv-a".to_string()),
            agent_id: Some("agent-a".to_string()),
            title: "Alpha OAuth PKCE rollout".to_string(),
            goal: "Complete OAuth PKCE flow across mobile and web clients".to_string(),
            steps: vec![
                step("Implement PKCE challenge", TaskStepStatus::Done),
                step("Verify token refresh", TaskStepStatus::InProgress),
                step("Enable in production", TaskStepStatus::Pending),
            ],
            ..Default::default()
        },
        None,
    )
    .expect("start alpha main");
    interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some("alpha".to_string()),
            conversation_id: Some("conv-a".to_string()),
            agent_id: Some("agent-a".to_string()),
            checkpoint_summary: Some("PKCE challenge done; token refresh next".to_string()),
            interrupt_reason: Some("Quick staging check".to_string()),
            new_title: "Alpha side check".to_string(),
            new_goal: "Inspect staging logs".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("interrupt alpha");

    let beta_main = start_task(
        &paths,
        TaskStartRequest {
            scope: Some("beta".to_string()),
            conversation_id: Some("conv-b".to_string()),
            agent_id: Some("agent-b".to_string()),
            title: "Beta secret payroll migration".to_string(),
            goal: "Migrate internal payroll ledger".to_string(),
            steps: vec![step("Audit payroll rows", TaskStepStatus::Pending)],
            ..Default::default()
        },
        None,
    )
    .expect("start beta main");
    interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some("beta".to_string()),
            conversation_id: Some("conv-b".to_string()),
            agent_id: Some("agent-b".to_string()),
            checkpoint_summary: Some("Beta confidential checkpoint".to_string()),
            new_title: "Beta side task".to_string(),
            new_goal: "Answer HR ticket".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("interrupt beta");

    // Capture exact file bytes and mtime before calling build_brain_start
    let before_meta = fs::metadata(&ws_file).expect("workspace metadata");
    let before_mtime = before_meta.modified().expect("workspace mtime");
    let before_bytes = fs::read(&ws_file).expect("workspace bytes");

    // EN briefing scoped to alpha sees ONLY alpha's suspended task
    let en_briefing = build_brain_start(
        &paths,
        &BrainStartRequest {
            scope: Some("alpha".to_string()),
            lang: Some("en".to_string()),
            ..Default::default()
        },
    )
    .expect("brain_start EN alpha");
    assert_eq!(en_briefing.suspended_tasks_count, 1);
    assert_eq!(en_briefing.suspended_task_reminders.len(), 1);
    let rem = &en_briefing.suspended_task_reminders[0];
    assert_eq!(rem.task_id, alpha_main.id);
    assert_eq!(rem.scope, "alpha");
    assert_eq!(rem.pending_steps_count, 2);
    assert_eq!(
        rem.checkpoint_summary.as_deref(),
        Some("PKCE challenge done; token refresh next")
    );
    assert!(en_briefing
        .rendered_markdown
        .contains("Suspended / Interrupted Tasks Ready for Pullback"));
    assert!(en_briefing
        .rendered_markdown
        .contains("Alpha OAuth PKCE rollout"));
    assert!(
        !en_briefing
            .rendered_markdown
            .contains("Beta secret payroll migration"),
        "alpha briefing must never leak beta suspended task"
    );

    // TH briefing renders Thai pullback section
    let th_briefing = build_brain_start(
        &paths,
        &BrainStartRequest {
            scope: Some("alpha".to_string()),
            lang: Some("th".to_string()),
            ..Default::default()
        },
    )
    .expect("brain_start TH alpha");
    assert_eq!(th_briefing.suspended_tasks_count, 1);
    assert!(th_briefing
        .rendered_markdown
        .contains("งานที่ถูกพักค้างไว้"));
    assert!(th_briefing
        .rendered_markdown
        .contains("Alpha OAuth PKCE rollout"));

    // Guest token with allowed_scopes = ["alpha"] and scope = None sees ONLY alpha
    let guest_alpha = build_brain_start(
        &paths,
        &BrainStartRequest {
            scope: None,
            allowed_scopes: Some(vec!["alpha".to_string()]),
            lang: Some("en".to_string()),
            ..Default::default()
        },
    )
    .expect("brain_start guest alpha");
    assert_eq!(guest_alpha.suspended_tasks_count, 1);
    assert_eq!(guest_alpha.suspended_task_reminders[0].task_id, alpha_main.id);
    assert!(!guest_alpha
        .suspended_task_reminders
        .iter()
        .any(|r| r.task_id == beta_main.id));

    // Guest token with allowed_scopes = ["alpha"] requesting scope = "beta" is denied
    let denied = build_brain_start(
        &paths,
        &BrainStartRequest {
            scope: Some("beta".to_string()),
            allowed_scopes: Some(vec!["alpha".to_string()]),
            lang: Some("en".to_string()),
            ..Default::default()
        },
    );
    assert!(denied.is_err(), "cross-scope brain_start must fail closed");

    // Guest token with empty allowed_scopes fails closed (0 suspended reminders leaked)
    let empty_guest = build_brain_start(
        &paths,
        &BrainStartRequest {
            scope: None,
            allowed_scopes: Some(vec![]),
            lang: Some("en".to_string()),
            ..Default::default()
        },
    )
    .expect("brain_start empty allowed scopes");
    assert_eq!(empty_guest.suspended_tasks_count, 0);
    assert!(empty_guest.suspended_task_reminders.is_empty());

    // Confirm zero disk writes happened to agent_workspace.json (exact mtime & byte match)
    let after_meta = fs::metadata(&ws_file).expect("workspace metadata after");
    let after_mtime = after_meta.modified().expect("workspace mtime after");
    let after_bytes = fs::read(&ws_file).expect("workspace bytes after");
    assert_eq!(before_mtime, after_mtime, "brain_start must not modify mtime");
    assert_eq!(before_bytes, after_bytes, "brain_start must not modify bytes");
}

// ============================================================================
// 6. Fail-Closed Guest Token Scope Isolation Across All Workspace Operations
// ============================================================================

#[test]
fn fail_closed_guest_scope_isolation_across_all_workspace_operations() {
    let dir = tempdir().expect("tempdir");
    let paths = test_paths(&dir);

    let allowed_a = vec!["scope-a".to_string()];
    let empty_allowed: Vec<String> = vec![];

    // Seed workspace state in scope-a and scope-b with owner (unrestricted) permissions
    register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some("scope-a".to_string()),
            conversation_id: Some("conv-a".to_string()),
            agent_id: "agent-a".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("seed agent-a");
    register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some("scope-b".to_string()),
            conversation_id: Some("conv-b".to_string()),
            agent_id: "agent-b".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("seed agent-b");

    let temp_a = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some("scope-a".to_string()),
            conversation_id: Some("conv-a".to_string()),
            agent_id: Some("agent-a".to_string()),
            visibility: Some(TempMemoryVisibility::Shared),
            title: "Alpha note".to_string(),
            content: "Scope A working scratchpad".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("seed temp-a");
    let temp_b = write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some("scope-b".to_string()),
            conversation_id: Some("conv-b".to_string()),
            agent_id: Some("agent-b".to_string()),
            visibility: Some(TempMemoryVisibility::Shared),
            title: "Beta secret note".to_string(),
            content: "Scope B restricted scratchpad".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("seed temp-b");

    let task_a = start_task(
        &paths,
        TaskStartRequest {
            scope: Some("scope-a".to_string()),
            conversation_id: Some("conv-a".to_string()),
            agent_id: Some("agent-a".to_string()),
            title: "Scope A main task".to_string(),
            goal: "Build feature A".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("seed task-a");
    interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some("scope-a".to_string()),
            conversation_id: Some("conv-a".to_string()),
            agent_id: Some("agent-a".to_string()),
            new_title: "Scope A active side task".to_string(),
            new_goal: "Handle side item A".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("interrupt task-a");

    let task_b = start_task(
        &paths,
        TaskStartRequest {
            scope: Some("scope-b".to_string()),
            conversation_id: Some("conv-b".to_string()),
            agent_id: Some("agent-b".to_string()),
            title: "Scope B confidential task".to_string(),
            goal: "Build confidential feature B".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("seed task-b");
    let int_b = interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some("scope-b".to_string()),
            conversation_id: Some("conv-b".to_string()),
            agent_id: Some("agent-b".to_string()),
            new_title: "Scope B active side task".to_string(),
            new_goal: "Handle confidential side item B".to_string(),
            ..Default::default()
        },
        None,
    )
    .expect("interrupt task-b");

    // 1. register_agent: cross-scope & empty-scope denied
    assert!(register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some("scope-b".to_string()),
            agent_id: "intruder".to_string(),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some("scope-a".to_string()),
            agent_id: "intruder-empty".to_string(),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 2. complete_agent: cross-scope & empty-scope denied
    assert!(complete_agent(
        &paths,
        AgentCompleteRequest {
            scope: None,
            agent_id: "agent-b".to_string(),
            handoff_summary: Some("hijack".to_string()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(complete_agent(
        &paths,
        AgentCompleteRequest {
            scope: Some("scope-a".to_string()),
            agent_id: "agent-a".to_string(),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 3. write_temp_memory: cross-scope & empty-scope denied
    assert!(write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some("scope-b".to_string()),
            title: "Forbidden".to_string(),
            content: "Cross scope write".to_string(),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(write_temp_memory(
        &paths,
        TempMemoryWriteRequest {
            scope: Some("scope-a".to_string()),
            title: "Forbidden empty".to_string(),
            content: "Empty scope write".to_string(),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 4. read_temp_memories_scoped: explicit cross-scope & empty-scope denied; wildcard returns ONLY scope-a
    assert!(read_temp_memories_scoped(
        &paths,
        &TempMemoryReadQuery {
            scope: Some("scope-b".to_string()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(read_temp_memories_scoped(
        &paths,
        &TempMemoryReadQuery::default(),
        Some(&empty_allowed),
    )
    .is_err());
    let scoped_reads = read_temp_memories_scoped(
        &paths,
        &TempMemoryReadQuery::default(),
        Some(&allowed_a),
    )
    .expect("read scoped with allowed_a");
    assert_eq!(scoped_reads.len(), 1);
    assert_eq!(scoped_reads[0].id, temp_a.id);

    // 5. promote_temp_memory: promoting scope-b item, promoting into scope-b namespace, or empty scope denied
    assert!(promote_temp_memory(
        &paths,
        TempMemoryPromoteRequest {
            temp_id: temp_b.id.clone(),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(promote_temp_memory(
        &paths,
        TempMemoryPromoteRequest {
            temp_id: temp_a.id.clone(),
            namespace: Some("scope-b".to_string()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(promote_temp_memory(
        &paths,
        TempMemoryPromoteRequest {
            temp_id: temp_a.id.clone(),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 6. clear_temp_memories: cross-scope & empty-scope denied
    assert!(clear_temp_memories(
        &paths,
        TempMemoryClearRequest {
            scope: Some("scope-b".to_string()),
            temp_id: Some(temp_b.id.clone()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(clear_temp_memories(
        &paths,
        TempMemoryClearRequest {
            scope: Some("scope-a".to_string()),
            temp_id: Some(temp_a.id.clone()),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 7. start_task: cross-scope & empty-scope denied
    assert!(start_task(
        &paths,
        TaskStartRequest {
            scope: Some("scope-b".to_string()),
            title: "Forbidden task".to_string(),
            goal: "Cross scope start".to_string(),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(start_task(
        &paths,
        TaskStartRequest {
            scope: Some("scope-a".to_string()),
            title: "Empty scope task".to_string(),
            goal: "Empty scope start".to_string(),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 8. checkpoint_task: explicit cross-scope, cross-scope task_id, & empty-scope denied
    assert!(checkpoint_task(
        &paths,
        TaskCheckpointRequest {
            scope: Some("scope-a".to_string()),
            task_id: Some(int_b.active_task.id.clone()),
            checkpoint_summary: Some("hijack checkpoint".to_string()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(checkpoint_task(
        &paths,
        TaskCheckpointRequest {
            scope: Some("scope-a".to_string()),
            checkpoint_summary: Some("empty scope".to_string()),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 9. interrupt_task: cross-scope & empty-scope denied
    assert!(interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some("scope-b".to_string()),
            new_title: "Forbidden interrupt".to_string(),
            new_goal: "Cross scope interrupt".to_string(),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(interrupt_task(
        &paths,
        TaskInterruptRequest {
            scope: Some("scope-a".to_string()),
            new_title: "Empty scope interrupt".to_string(),
            new_goal: "Empty scope interrupt".to_string(),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 10. resume_task: explicit cross-scope, cross-scope task_id, & empty-scope denied
    assert!(resume_task(
        &paths,
        TaskResumeRequest {
            scope: Some("scope-b".to_string()),
            conversation_id: Some("conv-b".to_string()),
            agent_id: Some("agent-b".to_string()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(resume_task(
        &paths,
        TaskResumeRequest {
            scope: Some("scope-a".to_string()),
            task_id: Some(task_b.id.clone()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(resume_task(
        &paths,
        TaskResumeRequest {
            scope: Some("scope-a".to_string()),
            task_id: Some(task_a.id.clone()),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 11. complete_task: explicit cross-scope, cross-scope task_id, & empty-scope denied
    assert!(complete_task(
        &paths,
        TaskCompleteRequest {
            scope: Some("scope-b".to_string()),
            conversation_id: Some("conv-b".to_string()),
            agent_id: Some("agent-b".to_string()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(complete_task(
        &paths,
        TaskCompleteRequest {
            scope: Some("scope-a".to_string()),
            task_id: Some(int_b.active_task.id.clone()),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(complete_task(
        &paths,
        TaskCompleteRequest {
            scope: Some("scope-a".to_string()),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());

    // 12. check_topic_drift_scoped: cross-scope & empty-scope denied; wildcard never leaks scope-b
    assert!(check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some("scope-b".to_string()),
            message: "Check confidential feature B".to_string(),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .is_err());
    assert!(check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: Some("scope-a".to_string()),
            message: "Check feature A".to_string(),
            ..Default::default()
        },
        Some(&empty_allowed),
    )
    .is_err());
    let drift_a = check_topic_drift_scoped(
        &paths,
        &TopicDriftRequest {
            scope: None,
            conversation_id: Some("conv-b".to_string()),
            message: "confidential feature B".to_string(),
            ..Default::default()
        },
        Some(&allowed_a),
    )
    .expect("wildcard drift check with allowed_a");
    assert!(drift_a.active_task.is_none());
    assert!(drift_a.suspended_stack.is_empty());

    // 13. workspace_overview_scoped: cross-scope & empty-scope denied; wildcard isolates to scope-a
    assert!(workspace_overview_scoped(&paths, Some("scope-b"), None, Some(&allowed_a)).is_err());
    assert!(workspace_overview_scoped(&paths, None, None, Some(&empty_allowed)).is_err());
    let overview_a = workspace_overview_scoped(&paths, None, None, Some(&allowed_a))
        .expect("overview with allowed_a");
    assert_eq!(overview_a.total_agents_count, 1);
    assert_eq!(overview_a.agent_tree[0].agent.agent_id, "agent-a");
    assert_eq!(overview_a.live_temp_memories_count, 1);
    assert!(overview_a
        .active_tasks
        .iter()
        .all(|t| t.scope == "scope-a"));
    assert!(overview_a
        .suspended_tasks
        .iter()
        .all(|t| t.scope == "scope-a"));

    // 14. list_suspended_task_reminders_scoped: cross-scope & empty-scope denied; wildcard returns ONLY scope-a
    assert!(
        list_suspended_task_reminders_scoped(&paths, Some("scope-b"), Some(&allowed_a), 10)
            .is_err()
    );
    assert!(list_suspended_task_reminders_scoped(&paths, None, Some(&empty_allowed), 10).is_err());
    let rems_a = list_suspended_task_reminders_scoped(&paths, None, Some(&allowed_a), 10)
        .expect("reminders for allowed_a");
    assert_eq!(rems_a.len(), 1);
    assert_eq!(rems_a[0].task_id, task_a.id);
    assert_eq!(rems_a[0].scope, "scope-a");
}

// ============================================================================
// 7. Multi-Threaded Concurrency Stress Test (8 Threads Under Workspace Lock)
// ============================================================================

#[test]
fn multithreaded_concurrency_stress_test_zero_corruption() {
    const THREADS: usize = 8;
    const TEMPS_PER_THREAD: usize = 3;

    let dir = tempdir().expect("tempdir");
    let paths = Arc::new(test_paths(&dir));
    let scope = "stress-scope";
    let conv = "conv-stress-01";

    // Pre-register a shared root coordinator so all 8 worker threads attach cleanly
    register_agent(
        &paths,
        AgentRegisterRequest {
            scope: Some(scope.to_string()),
            conversation_id: Some(conv.to_string()),
            agent_id: "root-coord".to_string(),
            role: Some("coordinator".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("register root-coord");

    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);

    for tid in 0..THREADS {
        let p = Arc::clone(&paths);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let agent_id = format!("stress-worker-{tid}");
            b.wait();

            register_agent(
                &p,
                AgentRegisterRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: agent_id.clone(),
                    parent_agent_id: Some("root-coord".to_string()),
                    role: Some("stress-worker".to_string()),
                    worktree: Some(format!("/wt/stress-{tid}")),
                    owned_paths: vec![format!("src/stress/mod_{tid}.rs")],
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent register_agent");

            let main_task = start_task(
                &p,
                TaskStartRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: Some(agent_id.clone()),
                    title: format!("Main task for worker {tid}"),
                    goal: format!("Process shard {tid} safely under lock"),
                    steps: vec![
                        step("Acquire shard", TaskStepStatus::Done),
                        step("Commit shard", TaskStepStatus::Pending),
                    ],
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent start_task");

            for j in 0..TEMPS_PER_THREAD {
                write_temp_memory(
                    &p,
                    TempMemoryWriteRequest {
                        scope: Some(scope.to_string()),
                        conversation_id: Some(conv.to_string()),
                        agent_id: Some(agent_id.clone()),
                        task_id: Some(main_task.id.clone()),
                        visibility: Some(TempMemoryVisibility::Subtree),
                        title: format!("Temp note {tid}-{j}"),
                        content: format!("Concurrent scratchpad payload from thread {tid} iter {j}"),
                        ..Default::default()
                    },
                    None,
                )
                .expect("concurrent write_temp_memory");
            }

            interrupt_task(
                &p,
                TaskInterruptRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: Some(agent_id.clone()),
                    checkpoint_summary: Some(format!("Worker {tid} checkpoint before interrupt")),
                    new_title: format!("Side quest for worker {tid}"),
                    new_goal: format!("Handle concurrent side quest {tid}"),
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent interrupt_task");

            checkpoint_task(
                &p,
                TaskCheckpointRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: Some(agent_id),
                    checkpoint_summary: Some(format!("Side quest {tid} checkpointed")),
                    ..Default::default()
                },
                None,
            )
            .expect("concurrent checkpoint_task");
        }));
    }

    for handle in handles {
        handle.join().expect("stress worker thread panicked");
    }

    // Lock file must be cleanly released
    assert!(
        !paths.brain.join("agent_workspace.lock").exists(),
        "agent_workspace.lock must be removed after all threads finish"
    );

    // Disk file must parse as valid JSON with exact expected counts
    let raw = fs::read_to_string(workspace_path(&paths)).expect("read workspace json");
    let parsed: Value = serde_json::from_str(&raw).expect("valid JSON after 8-thread stress test");
    assert_eq!(parsed["agents"].as_array().expect("agents array").len(), THREADS + 1);
    assert_eq!(
        parsed["temp_memories"]
            .as_array()
            .expect("temp_memories array")
            .len(),
        THREADS * TEMPS_PER_THREAD
    );
    assert_eq!(
        parsed["tasks"].as_array().expect("tasks array").len(),
        THREADS * 2
    );

    // Overview agrees with disk counts and reports zero false ownership conflicts
    let overview = workspace_overview_scoped(&paths, Some(scope), Some(conv), None)
        .expect("overview after stress");
    assert_eq!(overview.active_agents_count, THREADS + 1);
    assert_eq!(overview.live_temp_memories_count, THREADS * TEMPS_PER_THREAD);
    assert_eq!(overview.active_tasks.len(), THREADS);
    assert_eq!(overview.suspended_tasks.len(), THREADS);
    assert!(overview.ownership_conflicts.is_empty());
    assert_eq!(overview.agent_tree.len(), 1);
    assert_eq!(overview.agent_tree[0].children.len(), THREADS);
}
