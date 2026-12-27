use panyaforge::brain::exclude::purge_excluded_everywhere;
use panyaforge::brain::ingest::{ingest_brain, ingest_delta_paths, load_chunks, load_documents};
use panyaforge::brain::types::{BrainIngestConfig, RagQueryRequest};
use panyaforge::brain::{
    add_excluded_folder, blackboard_path, list_blackboard, list_blackboard_scoped, post_blackboard,
    prune_expired_blackboard, resolve_blackboard_entry, sync_watched_paths_once, BlackboardEntry,
    BlackboardKind, BlackboardPostRequest, WatchConfig,
};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::{
    build_and_save_hippo_dual_graph, build_graph_from_brain, canonical_synaptic_edge_key, graph,
    hippo_dual_graph_path, load_hippo_dual_graph, load_synaptic_store, patch_graph_incremental,
    synaptic_weights_path, train_plasticity_from_store, PlasticityDirection, PlasticitySignal,
    PlasticityTrainRequest,
};
use panyaforge::rag::query_rag;
use std::collections::{BTreeSet, HashSet};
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
fn e2e_incremental_graph_patch_matches_full_build_and_evicts_deleted_docs() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let note_one = vault_dir.path().join("topology.md");
    let note_two = vault_dir.path().join("operations.md");
    let note_three = vault_dir.path().join("cache.md");
    let note_four = vault_dir.path().join("worker.md");

    write_note(
        &note_one,
        "# Service Topology\n\n[[AlphaService]] dispatches jobs into [[BetaQueue]] for asynchronous execution.\n",
    );
    write_note(
        &note_two,
        "# Alpha Operations\n\nRunbook for [[AlphaService]] health checks and staged rollouts.\n",
    );
    write_note(
        &note_three,
        "# Cache Layer\n\nEphemeral cache design using [[GammaCache]] for hot read acceleration.\n",
    );

    let ingest_cfg = BrainIngestConfig {
        namespace: "default".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.path().to_string_lossy().to_string()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    let ingest_report = ingest_brain(&paths, &ingest_cfg).expect("ingest initial 3 notes");
    assert_eq!(ingest_report.documents_total, 3);

    let initial_report = build_graph_from_brain(&paths).expect("build initial graph from brain");
    assert_eq!(initial_report.docs_processed, 3);

    let initial_snapshot = graph::load_graph(&paths)
        .expect("load initial graph")
        .expect("initial graph snapshot should exist");
    let initial_keys: BTreeSet<String> = initial_snapshot
        .entities
        .iter()
        .map(|entity| entity.canonical_key.clone())
        .collect();
    assert!(initial_keys.contains("alphaservice"));
    assert!(initial_keys.contains("betaqueue"));
    assert!(initial_keys.contains("gammacache"));

    // Modify 1 note (replacing [[BetaQueue]] with [[DeltaStore]]), add a 4th note
    // ([[EpsilonWorker]]), and delete the [[GammaCache]] note.
    write_note(
        &note_one,
        "# Service Topology\n\n[[AlphaService]] persists checkpoints into [[DeltaStore]] for durable recovery.\n",
    );
    write_note(
        &note_four,
        "# Background Worker\n\n[[EpsilonWorker]] consumes jobs from [[DeltaStore]] and reports completion metrics.\n",
    );
    fs::remove_file(&note_three).expect("delete gamma cache note");

    let changed_paths = [note_one, note_four];
    let removed_paths = [note_three];
    let delta = ingest_delta_paths(&paths, &changed_paths, &removed_paths, "default", true)
        .expect("ingest incremental delta paths");
    assert_eq!(delta.docs_updated, 2);
    assert_eq!(delta.docs_removed, 1);
    assert_eq!(delta.changed_doc_ids.len(), 2);
    assert_eq!(delta.removed_doc_ids.len(), 1);

    let patch_report =
        patch_graph_incremental(&paths, &delta.changed_doc_ids, &delta.removed_doc_ids)
            .expect("patch knowledge graph incrementally");
    assert!(!patch_report.full_rebuild_fallback);
    assert_eq!(patch_report.docs_patched, 2);
    assert_eq!(patch_report.docs_removed, 1);
    assert!(patch_report.entities_removed >= 1);
    assert!(patch_report.entities_added >= 2);

    let patched_snapshot = graph::load_graph(&paths)
        .expect("load patched graph")
        .expect("patched graph snapshot should exist");
    let patched_keys: BTreeSet<String> = patched_snapshot
        .entities
        .iter()
        .map(|entity| entity.canonical_key.clone())
        .collect();

    assert!(
        !patched_keys.contains("gammacache"),
        "GammaCache must be evicted after deleting cache.md"
    );
    assert!(
        !patched_keys.contains("betaqueue"),
        "BetaQueue must be evicted after replacing it in topology.md"
    );
    assert!(
        patched_keys.contains("alphaservice"),
        "AlphaService must remain in the patched graph"
    );
    assert!(
        patched_keys.contains("deltastore"),
        "DeltaStore must be added by incremental graph patch"
    );
    assert!(
        patched_keys.contains("epsilonworker"),
        "EpsilonWorker must be added by incremental graph patch"
    );

    let delta_entity = patched_snapshot
        .entities
        .iter()
        .find(|entity| entity.canonical_key == "deltastore")
        .expect("DeltaStore entity must exist");
    let epsilon_entity = patched_snapshot
        .entities
        .iter()
        .find(|entity| entity.canonical_key == "epsilonworker")
        .expect("EpsilonWorker entity must exist");

    assert!(
        patched_snapshot
            .edges
            .iter()
            .any(|edge| edge.target_id == delta_entity.id && edge.relation == "LINKS_TO"),
        "DeltaStore must have an incoming LINKS_TO edge"
    );
    assert!(
        patched_snapshot
            .edges
            .iter()
            .any(|edge| edge.target_id == epsilon_entity.id && edge.relation == "LINKS_TO"),
        "EpsilonWorker must have an incoming LINKS_TO edge"
    );

    let valid_entity_ids: HashSet<&str> = patched_snapshot
        .entities
        .iter()
        .map(|entity| entity.id.as_str())
        .collect();
    assert!(
        patched_snapshot.edges.iter().all(|edge| {
            valid_entity_ids.contains(edge.source_id.as_str())
                && valid_entity_ids.contains(edge.target_id.as_str())
        }),
        "patched graph must not retain dangling edges"
    );

    let current_docs = load_documents(&paths).expect("load current brain documents");
    let current_chunks = load_chunks(&paths).expect("load current brain chunks");
    assert_eq!(current_docs.len(), 3);

    let fresh_snapshot = graph::build_graph_snapshot(&current_docs, &current_chunks);
    let fresh_keys: BTreeSet<String> = fresh_snapshot
        .entities
        .iter()
        .map(|entity| entity.canonical_key.clone())
        .collect();

    assert_eq!(
        patched_keys, fresh_keys,
        "incremental graph patch canonical entity keys must match full build_graph_snapshot"
    );
}

#[test]
fn e2e_live_vault_watcher_tracks_create_modify_delete_and_excludes() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let active_path = vault_dir.path().join("active.md");
    let private_dir = vault_dir.path().join("private");
    let secret_path = private_dir.join("secret.md");

    write_note(
        &active_path,
        "# Active Vault Note\n\nInitial note linking [[OrbitCore]] with baseline marker LiveWatcherBaseline42.\n",
    );
    write_note(
        &secret_path,
        "# Private Secret Note\n\nStrictly excluded marker ClassifiedVaultPhantom77 referencing [[ForbiddenVaultNode]].\n",
    );

    let excluded = add_excluded_folder(&paths, &private_dir).expect("exclude private folder");
    assert!(!excluded.is_empty());

    let watch_cfg = WatchConfig {
        paths: vec![vault_dir.path().to_string_lossy().to_string()],
        namespace: "default".to_string(),
        interval_secs: 30,
        redact_pii: true,
        auto_patch_graph: true,
        auto_patch_rag: true,
    };

    // Pass 1: Initial creation — active.md indexed & graphed, private/secret.md excluded.
    let sync1 = sync_watched_paths_once(&paths, &watch_cfg).expect("initial watcher sync");
    assert_eq!(sync1.delta.added.len(), 1);
    assert!(sync1.delta.modified.is_empty());
    assert!(sync1.delta.removed.is_empty());
    assert_eq!(sync1.delta.excluded_skipped, 1);
    assert_eq!(sync1.docs_updated, 1);
    assert_eq!(sync1.docs_removed, 0);
    assert!(sync1.rag_chunks_synced >= 1);
    assert!(sync1.graph_entities_total >= 1);

    let docs_after_create = load_documents(&paths).expect("load docs after create");
    assert_eq!(docs_after_create.len(), 1);
    assert!(docs_after_create[0]
        .content
        .contains("LiveWatcherBaseline42"));
    assert!(!docs_after_create
        .iter()
        .any(|doc| doc.content.contains("ClassifiedVaultPhantom77")));

    let active_rag = query_rag(
        &paths,
        &RagQueryRequest {
            query: "LiveWatcherBaseline42".to_string(),
            top_k: 5,
            ..RagQueryRequest::default()
        },
    )
    .expect("query RAG for active.md");
    assert!(
        active_rag
            .hits
            .iter()
            .any(|hit| hit.chunk.text.contains("LiveWatcherBaseline42")),
        "active.md must be immediately searchable via query_rag"
    );

    let secret_rag = query_rag(
        &paths,
        &RagQueryRequest {
            query: "ClassifiedVaultPhantom77".to_string(),
            top_k: 5,
            ..RagQueryRequest::default()
        },
    )
    .expect("query RAG for excluded secret.md");
    assert!(
        !secret_rag
            .hits
            .iter()
            .any(|h| h.chunk.text.contains("ClassifiedVaultPhantom77")),
        "excluded private/secret.md must never be indexed in RAG: {:?}",
        secret_rag.hits
    );

    let graph_after_create = graph::load_graph(&paths)
        .expect("load graph after create")
        .expect("graph snapshot should exist after create");
    assert!(graph_after_create
        .entities
        .iter()
        .any(|entity| entity.canonical_key == "orbitcore"));
    assert!(!graph_after_create
        .entities
        .iter()
        .any(|entity| entity.canonical_key == "forbiddenvaultnode"));

    // Pass 2: Modify active.md with a distinct byte length and unique keyword "HyperionSync99".
    write_note(
        &active_path,
        "# Active Vault Note\n\nUpdated architecture note linking [[OrbitCore]] and [[HyperionSync99]] with unique keyword HyperionSync99 for live incremental delta sync verification.\n",
    );

    let sync2 = sync_watched_paths_once(&paths, &watch_cfg).expect("watcher sync after modify");
    assert_eq!(sync2.delta.modified.len(), 1);
    assert!(sync2.delta.added.is_empty());
    assert!(sync2.delta.removed.is_empty());
    assert_eq!(sync2.delta.excluded_skipped, 1);
    assert_eq!(sync2.docs_updated, 1);

    let modified_rag = query_rag(
        &paths,
        &RagQueryRequest {
            query: "HyperionSync99".to_string(),
            top_k: 5,
            ..RagQueryRequest::default()
        },
    )
    .expect("query RAG for HyperionSync99");
    assert!(
        modified_rag
            .hits
            .iter()
            .any(|hit| hit.chunk.text.contains("HyperionSync99")),
        "RAG must immediately find HyperionSync99 after live modification"
    );

    let graph_after_modify = graph::load_graph(&paths)
        .expect("load graph after modify")
        .expect("graph snapshot should exist after modify");
    assert!(graph_after_modify
        .entities
        .iter()
        .any(|entity| entity.canonical_key == "hyperionsync99"));

    // Pass 3: Delete active.md and confirm eviction from both RAG and Knowledge Graph.
    fs::remove_file(&active_path).expect("delete active.md");

    let sync3 = sync_watched_paths_once(&paths, &watch_cfg).expect("watcher sync after delete");
    assert_eq!(sync3.delta.removed.len(), 1);
    assert!(sync3.delta.added.is_empty());
    assert!(sync3.delta.modified.is_empty());
    assert_eq!(sync3.delta.excluded_skipped, 1);
    assert_eq!(sync3.docs_removed, 1);

    let rag_after_delete = query_rag(
        &paths,
        &RagQueryRequest {
            query: "HyperionSync99".to_string(),
            top_k: 5,
            ..RagQueryRequest::default()
        },
    )
    .expect("query RAG after delete");
    assert!(
        rag_after_delete.hits.is_empty(),
        "HyperionSync99 must be evicted from RAG after active.md is deleted"
    );

    let graph_after_delete = graph::load_graph(&paths)
        .expect("load graph after delete")
        .expect("graph snapshot should remain readable after delete");
    assert!(
        !graph_after_delete
            .entities
            .iter()
            .any(|entity| entity.canonical_key == "hyperionsync99"),
        "HyperionSync99 must be evicted from Graph after active.md is deleted"
    );
    assert!(
        !graph_after_delete
            .entities
            .iter()
            .any(|entity| entity.canonical_key == "orbitcore"),
        "OrbitCore must be evicted from Graph after active.md is deleted"
    );
    assert!(load_documents(&paths)
        .expect("load docs after delete")
        .is_empty());
    assert!(load_chunks(&paths)
        .expect("load chunks after delete")
        .is_empty());
}

#[test]
fn e2e_multi_agent_blackboard_collaboration_ttl_and_scoping() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let fake_secret = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");

    // Claude posts a Finding containing a fake GitHub PAT in scope "repo_a".
    let finding = post_blackboard(
        &paths,
        BlackboardPostRequest {
            scope: Some("repo_a".to_string()),
            agent: Some("claude".to_string()),
            kind: Some(BlackboardKind::Finding),
            title: "Staging token leak investigation".to_string(),
            content: format!("Detected leaked token={fake_secret} in staging auth fixture"),
            tags: vec!["security".to_string(), "auth".to_string()],
            ttl_minutes: Some(60),
        },
    )
    .expect("claude posts finding to repo_a");

    assert_eq!(finding.scope, "repo_a");
    assert_eq!(finding.agent, "claude");
    assert_eq!(finding.kind, BlackboardKind::Finding);
    assert!(!finding.resolved);
    assert!(
        !finding.content.contains(fake_secret),
        "raw secret must be redacted from returned blackboard entry"
    );
    assert!(
        finding.content.contains("[REDACTED]"),
        "redacted marker must replace secret in blackboard content"
    );
    assert!(
        finding.expires_at > finding.created_at,
        "TTL lease must set expires_at after created_at"
    );

    let persisted_raw =
        fs::read_to_string(blackboard_path(&paths)).expect("read persisted blackboard.json");
    assert!(
        !persisted_raw.contains(fake_secret),
        "raw secret must never be written to blackboard.json"
    );

    // Codex posts a TaskClaim in "repo_a" and a Warning in "repo_b".
    let claim = post_blackboard(
        &paths,
        BlackboardPostRequest {
            scope: Some("repo_a".to_string()),
            agent: Some("codex".to_string()),
            kind: Some(BlackboardKind::TaskClaim),
            title: "Refactor token verifier".to_string(),
            content: "Claiming token verifier patch in repo_a".to_string(),
            tags: vec!["claim".to_string()],
            ttl_minutes: Some(120),
        },
    )
    .expect("codex posts task claim to repo_a");

    let warning_b = post_blackboard(
        &paths,
        BlackboardPostRequest {
            scope: Some("repo_b".to_string()),
            agent: Some("codex".to_string()),
            kind: Some(BlackboardKind::Warning),
            title: "Schema migration in progress".to_string(),
            content: "Hold writes to legacy billing table in repo_b".to_string(),
            tags: vec!["migration".to_string()],
            ttl_minutes: Some(90),
        },
    )
    .expect("codex posts warning to repo_b");

    // Scoped reader for ["repo_a"] sees ONLY "repo_a" entries.
    let scope_a = ["repo_a".to_string()];
    let visible_a = list_blackboard_scoped(&paths, None, false, 20, Some(&scope_a))
        .expect("list scoped blackboard entries for repo_a");
    assert_eq!(visible_a.len(), 2);
    assert!(visible_a.iter().all(|entry| entry.scope == "repo_a"));
    assert!(visible_a.iter().any(|entry| entry.id == finding.id));
    assert!(visible_a.iter().any(|entry| entry.id == claim.id));
    assert!(!visible_a.iter().any(|entry| entry.id == warning_b.id));

    let cross_scope_read =
        list_blackboard_scoped(&paths, Some("repo_b"), false, 20, Some(&scope_a));
    assert!(
        cross_scope_read.is_err(),
        "requesting repo_b entries under repo_a scope must fail closed"
    );

    // Resolving a "repo_b" entry under ["repo_a"] scope must fail closed without mutating state.
    let resolve_denied =
        resolve_blackboard_entry(&paths, &warning_b.id, Some("claude"), Some(&scope_a));
    assert!(
        resolve_denied.is_err(),
        "resolving repo_b entry under repo_a scope must fail closed"
    );

    let repo_b_entries =
        list_blackboard(&paths, Some("repo_b"), false, 10).expect("list unscoped repo_b entries");
    assert_eq!(repo_b_entries.len(), 1);
    assert_eq!(repo_b_entries[0].id, warning_b.id);
    assert!(!repo_b_entries[0].resolved);

    // Resolving the "repo_a" task claim succeeds and marks resolved = true.
    let resolved_claim =
        resolve_blackboard_entry(&paths, &claim.id, Some("codex"), Some(&scope_a))
            .expect("resolve repo_a task claim");
    assert!(resolved_claim.resolved);
    assert_eq!(resolved_claim.resolved_by.as_deref(), Some("codex"));

    let active_a = list_blackboard_scoped(&paths, None, false, 20, Some(&scope_a))
        .expect("list unresolved repo_a entries");
    assert_eq!(active_a.len(), 1);
    assert_eq!(active_a[0].id, finding.id);

    let all_a = list_blackboard_scoped(&paths, None, true, 20, Some(&scope_a))
        .expect("list all repo_a entries including resolved");
    assert_eq!(all_a.len(), 2);
    assert!(all_a
        .iter()
        .any(|entry| entry.id == claim.id && entry.resolved));

    // Simulate TTL expiry on the finding entry and verify filtering + atomic pruning.
    let bb_file = blackboard_path(&paths);
    let mut stored_entries: Vec<BlackboardEntry> = serde_json::from_str(
        &fs::read_to_string(&bb_file).expect("read blackboard.json for TTL simulation"),
    )
    .expect("parse blackboard.json entries");
    for entry in &mut stored_entries {
        if entry.id == finding.id {
            entry.expires_at = "2020-01-01T00:00:00Z".to_string();
        }
    }
    fs::write(
        &bb_file,
        serde_json::to_string_pretty(&stored_entries).expect("serialize backdated blackboard"),
    )
    .expect("persist backdated blackboard entry");

    let post_expiry_a = list_blackboard_scoped(&paths, None, true, 20, Some(&scope_a))
        .expect("list repo_a entries after finding expired");
    assert_eq!(post_expiry_a.len(), 1);
    assert_eq!(post_expiry_a[0].id, claim.id);

    let pruned = prune_expired_blackboard(&paths).expect("prune expired blackboard entries");
    assert_eq!(pruned, 1);

    let remaining_entries: Vec<BlackboardEntry> = serde_json::from_str(
        &fs::read_to_string(&bb_file).expect("read blackboard.json after prune"),
    )
    .expect("parse remaining blackboard entries");
    assert_eq!(remaining_entries.len(), 2);
    assert!(!remaining_entries.iter().any(|entry| entry.id == finding.id));
    assert!(remaining_entries.iter().any(|entry| entry.id == claim.id));
    assert!(remaining_entries
        .iter()
        .any(|entry| entry.id == warning_b.id));
}

#[test]
fn e2e_phase49_exclude_deep_purges_dual_graph_and_synaptic_weights() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let keep_dir = vault_dir.path().join("keep");
    let drop_dir = vault_dir.path().join("drop");
    let keep_note = keep_dir.join("atlas.md");
    let drop_note = drop_dir.join("ephemeral.md");

    write_note(
        &keep_note,
        "# Atlas Routing\n\n[[AtlasCore]] coordinates telemetry through [[SharedBus]] for durable delivery.\n",
    );
    write_note(
        &drop_note,
        "# Ephemeral Scratch\n\n[[DropRelay]] publishes temporary traces through [[SharedBus]] before retirement.\n",
    );

    let ingest_cfg = BrainIngestConfig {
        namespace: "default".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.path().to_string_lossy().to_string()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    let ingest_report = ingest_brain(&paths, &ingest_cfg).expect("ingest keep and drop notes");
    assert_eq!(ingest_report.documents_total, 2);

    let initial_graph =
        build_and_save_hippo_dual_graph(&paths).expect("build and save hippo_dual_graph.json");
    assert!(
        hippo_dual_graph_path(&paths).is_file(),
        "hippo_dual_graph.json must exist on disk after build"
    );

    let keep_passages: Vec<_> = initial_graph
        .passages
        .iter()
        .filter(|passage| {
            passage
                .source_path
                .as_deref()
                .is_some_and(|raw| Path::new(raw).ends_with("keep/atlas.md"))
        })
        .collect();
    let drop_passages: Vec<_> = initial_graph
        .passages
        .iter()
        .filter(|passage| {
            passage
                .source_path
                .as_deref()
                .is_some_and(|raw| Path::new(raw).ends_with("drop/ephemeral.md"))
        })
        .collect();
    assert!(
        !keep_passages.is_empty(),
        "keep/ note must produce at least one passage in hippo_dual_graph.json"
    );
    assert!(
        !drop_passages.is_empty(),
        "drop/ note must produce at least one passage in hippo_dual_graph.json"
    );

    let keep_passage_id = keep_passages[0].id.clone();
    let keep_doc_id = keep_passages[0].doc_id.clone();
    let drop_passage_id = drop_passages[0].id.clone();
    let drop_doc_id = drop_passages[0].doc_id.clone();
    let drop_passage_ids: BTreeSet<String> =
        drop_passages.iter().map(|p| p.id.clone()).collect();
    let drop_chunk_ids: BTreeSet<String> = drop_passages
        .iter()
        .map(|p| p.chunk_id.clone())
        .collect();

    let train_summary = train_plasticity_from_store(
        &paths,
        &PlasticityTrainRequest {
            namespace: Some("default".to_string()),
            decay_only: false,
            signals: vec![
                PlasticitySignal {
                    src_id: "phrase:sharedbus".to_string(),
                    dst_id: keep_passage_id.clone(),
                    direction: PlasticityDirection::Ltp,
                    strength: 0.85,
                    namespace: "default".to_string(),
                    reason: "positive_signal".to_string(),
                },
                PlasticitySignal {
                    src_id: "phrase:atlascore".to_string(),
                    dst_id: keep_passage_id.clone(),
                    direction: PlasticityDirection::Ltp,
                    strength: 0.80,
                    namespace: "default".to_string(),
                    reason: "positive_signal".to_string(),
                },
                PlasticitySignal {
                    src_id: "phrase:sharedbus".to_string(),
                    dst_id: drop_passage_id.clone(),
                    direction: PlasticityDirection::Ltp,
                    strength: 0.85,
                    namespace: "default".to_string(),
                    reason: "positive_signal".to_string(),
                },
                PlasticitySignal {
                    src_id: "phrase:droprelay".to_string(),
                    dst_id: drop_passage_id.clone(),
                    direction: PlasticityDirection::Ltd,
                    strength: 0.75,
                    namespace: "default".to_string(),
                    reason: "wrong_citation".to_string(),
                },
                PlasticitySignal {
                    src_id: keep_passage_id.clone(),
                    dst_id: drop_passage_id.clone(),
                    direction: PlasticityDirection::Ltp,
                    strength: 0.70,
                    namespace: "default".to_string(),
                    reason: "positive_signal".to_string(),
                },
            ],
            config: None,
        },
    )
    .expect("train synaptic weights touching keep and drop passages");
    assert!(train_summary.persisted);
    assert_eq!(train_summary.signals_applied, 5);
    assert_eq!(train_summary.total_tracked_edges, 5);
    assert!(
        synaptic_weights_path(&paths).is_file(),
        "synaptic_weights.json must exist on disk after plasticity training"
    );

    let pre_weights = load_synaptic_store(&paths)
        .expect("load synaptic_weights.json before purge")
        .expect("synaptic_weights.json must be populated before purge");
    let (keep_shared_key, _, _) =
        canonical_synaptic_edge_key("default", "phrase:sharedbus", &keep_passage_id);
    let (keep_atlas_key, _, _) =
        canonical_synaptic_edge_key("default", "phrase:atlascore", &keep_passage_id);
    let (drop_shared_key, _, _) =
        canonical_synaptic_edge_key("default", "phrase:sharedbus", &drop_passage_id);
    let (drop_relay_key, _, _) =
        canonical_synaptic_edge_key("default", "phrase:droprelay", &drop_passage_id);
    let (cross_passage_key, _, _) =
        canonical_synaptic_edge_key("default", &keep_passage_id, &drop_passage_id);

    assert!(pre_weights.edges.contains_key(&keep_shared_key));
    assert!(pre_weights.edges.contains_key(&keep_atlas_key));
    assert!(pre_weights.edges.contains_key(&drop_shared_key));
    assert!(pre_weights.edges.contains_key(&drop_relay_key));
    assert!(pre_weights.edges.contains_key(&cross_passage_key));
    let keep_shared_mult_before = pre_weights.edges[&keep_shared_key].multiplier;
    let keep_atlas_mult_before = pre_weights.edges[&keep_atlas_key].multiplier;
    assert!(keep_shared_mult_before > 1.0);
    assert!(keep_atlas_mult_before > 1.0);

    let excluded = add_excluded_folder(&paths, &drop_dir).expect("add drop/ folder to exclude");
    assert!(!excluded.is_empty());

    let purge_report =
        purge_excluded_everywhere(&paths, &drop_dir).expect("deep purge excluded drop/ folder");
    assert_eq!(purge_report.docs_removed, 1);
    assert!(purge_report.chunks_removed >= 1);

    // Verify hippo_dual_graph.json evicted all drop/ passages while keeping keep/ intact.
    let post_graph = load_hippo_dual_graph(&paths)
        .expect("load hippo_dual_graph.json after purge")
        .expect("hippo_dual_graph.json must survive for keep/ passages");
    assert!(
        post_graph
            .passages
            .iter()
            .any(|p| p.id == keep_passage_id && p.doc_id == keep_doc_id),
        "keep/ passage must survive in hippo_dual_graph.json"
    );
    assert!(
        post_graph
            .passages
            .iter()
            .all(|p| p.doc_id != drop_doc_id && !drop_passage_ids.contains(&p.id)),
        "all drop/ passages must be evicted from hippo_dual_graph.json"
    );
    assert!(
        post_graph
            .containment_edges
            .iter()
            .all(|edge| !drop_passage_ids.contains(&edge.passage_id)),
        "all containment edges referencing drop/ passages must be evicted"
    );
    assert!(
        post_graph
            .triples
            .iter()
            .all(|triple| triple.doc_id != drop_doc_id && !drop_passage_ids.contains(&triple.passage_id)),
        "all triples referencing drop/ docs or passages must be evicted"
    );
    assert!(
        post_graph.phrases.iter().all(|phrase| {
            phrase
                .passage_ids
                .iter()
                .all(|pid| !drop_passage_ids.contains(pid))
        }),
        "no phrase node in hippo_dual_graph.json may reference an evicted drop/ passage"
    );
    assert!(
        !post_graph
            .phrases
            .iter()
            .any(|phrase| phrase.canonical == "droprelay"),
        "drop-only phrase must be pruned from hippo_dual_graph.json"
    );
    assert!(
        post_graph
            .phrases
            .iter()
            .any(|phrase| phrase.canonical == "atlascore"),
        "keep-only phrase must survive in hippo_dual_graph.json"
    );
    assert!(
        post_graph
            .phrases
            .iter()
            .any(|phrase| phrase.canonical == "sharedbus" && phrase.passage_ids.contains(&keep_passage_id)),
        "shared phrase must survive for keep/ passage in hippo_dual_graph.json"
    );

    let raw_hippo = fs::read_to_string(hippo_dual_graph_path(&paths))
        .expect("read persisted hippo_dual_graph.json after purge");
    assert!(raw_hippo.contains(&keep_passage_id));
    assert!(!raw_hippo.contains(&drop_passage_id));
    assert!(!raw_hippo.contains("ephemeral.md"));

    // Verify synaptic_weights.json evicted every edge touching drop/ while preserving keep/.
    let post_weights = load_synaptic_store(&paths)
        .expect("load synaptic_weights.json after purge")
        .expect("synaptic_weights.json must remain present for surviving keep/ edges");
    assert_eq!(
        post_weights.edges.len(),
        2,
        "only the 2 keep/-only synaptic edges should survive purge"
    );
    assert!(post_weights.edges.values().all(|edge| {
        !drop_passage_ids.contains(&edge.node_a)
            && !drop_passage_ids.contains(&edge.node_b)
            && !drop_chunk_ids.contains(&edge.node_a)
            && !drop_chunk_ids.contains(&edge.node_b)
    }));
    assert!(!post_weights.edges.contains_key(&drop_shared_key));
    assert!(!post_weights.edges.contains_key(&drop_relay_key));
    assert!(!post_weights.edges.contains_key(&cross_passage_key));

    let surviving_shared = post_weights
        .edges
        .get(&keep_shared_key)
        .expect("shared-phrase synaptic edge touching keep/ passage must survive");
    assert!((surviving_shared.multiplier - keep_shared_mult_before).abs() < 1e-6);

    let surviving_atlas = post_weights
        .edges
        .get(&keep_atlas_key)
        .expect("keep-only synaptic edge touching keep/ passage must survive");
    assert!((surviving_atlas.multiplier - keep_atlas_mult_before).abs() < 1e-6);

    let raw_weights = fs::read_to_string(synaptic_weights_path(&paths))
        .expect("read persisted synaptic_weights.json after purge");
    assert!(raw_weights.contains(&keep_passage_id));
    assert!(!raw_weights.contains(&drop_passage_id));
}
