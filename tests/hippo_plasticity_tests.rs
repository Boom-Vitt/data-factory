use chrono::{Duration, TimeZone, Utc};
use panyaforge::brain::ingest::{ingest_brain, load_chunks};
use panyaforge::brain::types::BrainIngestConfig;
use panyaforge::bridge::flywheel::{log_retrieval_feedback, FeedbackKind, LogFeedbackRequest};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    apply_homeostatic_decay, apply_plasticity_signals, build_and_save_hippo_dual_graph,
    extract_verification_plasticity_signals, get_plasticity_stats_scoped, load_synaptic_store,
    passage_node_id, purge_synaptic_edges_for_passages, query_hippo_conductance_scoped,
    reset_synaptic_store, save_synaptic_store, synaptic_edge_multiplier, synaptic_weights_path,
    train_plasticity_from_store, ConductanceQueryRequest, HippoQueryRequest, HippoRetrievalMode,
    PlasticityConfig, PlasticityDirection, PlasticitySignal, PlasticityTrainRequest,
    SynapticWeightStore, MAX_SYNAPTIC_MULTIPLIER, MIN_SYNAPTIC_MULTIPLIER,
};
use panyaforge::rag::verifier::{
    ClaimStatus, ClaimVerification, EvidencePassage, VerificationReport,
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

fn ingest_dir(paths: &StorePaths, dir: &Path, namespace: &str) {
    let cfg = BrainIngestConfig {
        namespace: namespace.to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![dir.to_string_lossy().to_string()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    ingest_brain(paths, &cfg).expect("ingest isolated test vault directory");
}

fn count_entries_in_dir(dir: &Path) -> usize {
    if !dir.exists() {
        return 0;
    }
    fs::read_dir(dir)
        .expect("read directory entries")
        .count()
}

#[test]
fn e2e_hebbian_ltp_and_ltd_reorders_passages_after_feedback_training() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    // Note A (legacy decoy) is slightly shorter so BM25 length normalization favors it at baseline,
    // while both competing notes share identical [[CacheEngine]] and [[LatencyBudget]] phrase links.
    write_note(
        &vault_dir.path().join("a_legacy_decoy.md"),
        "# CacheEngine LatencyBudget Legacy Decoy\n\n\
         [[CacheEngine]] configures [[LatencyBudget]] with deprecated legacy thresholds.\n\
         [[CacheEngine]] references [[LatencyBudget]] for legacy cache telemetry.\n",
    );
    write_note(
        &vault_dir.path().join("b_preferred_runbook.md"),
        "# CacheEngine LatencyBudget Preferred Runbook\n\n\
         [[CacheEngine]] enforces [[LatencyBudget]] through deterministic ring-buffer eviction \
         policies, verified tail-latency budgets, and production operational runbook safeguards.\n\
         [[CacheEngine]] monitors [[LatencyBudget]] with verified production alerts and runbook \
         diagnostics.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");

    let chunks = load_chunks(&paths).expect("load ingested chunks");
    let chunk_a = chunks
        .iter()
        .find(|c| c.text.contains("deprecated legacy thresholds"))
        .expect("locate Note A decoy chunk")
        .id
        .clone();
    let chunk_b = chunks
        .iter()
        .find(|c| c.text.contains("ring-buffer eviction"))
        .expect("locate Note B preferred runbook chunk")
        .id
        .clone();

    let enhanced_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "CacheEngine LatencyBudget".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            namespace: Some("default".to_string()),
            ..HippoQueryRequest::default()
        },
        ..ConductanceQueryRequest::default()
    };
    let faithful_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            mode: HippoRetrievalMode::HippoV2Faithful,
            ..enhanced_req.base.clone()
        },
        ..ConductanceQueryRequest::default()
    };

    // Baseline queries before any plasticity training.
    let baseline_enhanced = query_hippo_conductance_scoped(&paths, &enhanced_req, None)
        .expect("baseline enhanced conductance query");
    let baseline_faithful = query_hippo_conductance_scoped(&paths, &faithful_req, None)
        .expect("baseline faithful conductance query");

    let base_a = baseline_enhanced
        .response
        .hits
        .iter()
        .find(|h| h.chunk_id == chunk_a)
        .expect("Note A present in baseline hits");
    let base_b = baseline_enhanced
        .response
        .hits
        .iter()
        .find(|h| h.chunk_id == chunk_b)
        .expect("Note B present in baseline hits");
    let base_margin = base_b.score - base_a.score;

    // Log a UserCorrection promoting Note B and demoting Note A.
    log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: "CacheEngine LatencyBudget".to_string(),
            namespace: Some("default".to_string()),
            expected_answer: Some(
                "Use the preferred runbook with deterministic ring-buffer eviction policies."
                    .to_string(),
            ),
            correct_chunk_ids: vec![chunk_b.clone()],
            wrong_chunk_ids: vec![chunk_a.clone()],
            bad_answer: Some("Use deprecated legacy thresholds.".to_string()),
            top_score: Some(base_a.score),
            agent_id: Some("hippo-plasticity-e2e".to_string()),
            note: Some("Promote verified production runbook over legacy decoy.".to_string()),
        },
    )
    .expect("log user correction retrieval feedback");

    // Train Hebbian synaptic weights from persisted feedback and verify persistence.
    let train_summary = train_plasticity_from_store(&paths, &PlasticityTrainRequest::default())
        .expect("train plasticity from store");
    assert!(
        train_summary.ltp_updates > 0,
        "expected LTP updates for Note B, got {train_summary:?}"
    );
    assert!(
        train_summary.ltd_updates > 0,
        "expected LTD updates for Note A, got {train_summary:?}"
    );
    assert!(train_summary.persisted);
    assert!(synaptic_weights_path(&paths).exists());

    // Query after plasticity training: PanyaForgeEnhanced must rank Note B #1 above Note A.
    let trained_enhanced = query_hippo_conductance_scoped(&paths, &enhanced_req, None)
        .expect("post-training enhanced conductance query");
    let trained_a = trained_enhanced
        .response
        .hits
        .iter()
        .find(|h| h.chunk_id == chunk_a)
        .expect("Note A present in post-training hits");
    let trained_b = trained_enhanced
        .response
        .hits
        .iter()
        .find(|h| h.chunk_id == chunk_b)
        .expect("Note B present in post-training hits");

    assert_eq!(
        trained_enhanced.response.hits[0].chunk_id, chunk_b,
        "Note B must rank #1 after LTP/LTD feedback training"
    );
    assert_eq!(trained_b.rank, 1);
    assert!(
        trained_b.rank < trained_a.rank,
        "Note B rank ({}) must beat Note A rank ({})",
        trained_b.rank,
        trained_a.rank
    );
    assert!(
        trained_b.score > trained_a.score,
        "Note B score ({}) must exceed Note A score ({})",
        trained_b.score,
        trained_a.score
    );
    assert!(
        trained_b.ppr_score > base_b.ppr_score,
        "Note B PPR mass must increase after LTP (before={}, after={})",
        base_b.ppr_score,
        trained_b.ppr_score
    );
    assert!(
        trained_a.ppr_score < base_a.ppr_score,
        "Note A PPR mass must decrease after LTD (before={}, after={})",
        base_a.ppr_score,
        trained_a.ppr_score
    );
    let trained_margin = trained_b.score - trained_a.score;
    assert!(
        trained_margin > base_margin + 0.05,
        "Note B margin over Note A must improve decisively (base={base_margin}, trained={trained_margin})"
    );

    // HippoV2Faithful must completely ignore Hebbian synaptic plasticity.
    let trained_faithful = query_hippo_conductance_scoped(&paths, &faithful_req, None)
        .expect("post-training faithful conductance query");
    assert_eq!(
        baseline_faithful.response.hits.len(),
        trained_faithful.response.hits.len()
    );
    for (before, after) in baseline_faithful
        .response
        .hits
        .iter()
        .zip(trained_faithful.response.hits.iter())
    {
        assert_eq!(before.chunk_id, after.chunk_id);
        assert_eq!(before.rank, after.rank);
        assert!(
            (before.score - after.score).abs() < 1e-9,
            "HippoV2Faithful score changed despite plasticity bypass: {} vs {}",
            before.score,
            after.score
        );
        assert!(
            (before.ppr_score - after.ppr_score).abs() < 1e-9,
            "HippoV2Faithful PPR score changed despite plasticity bypass: {} vs {}",
            before.ppr_score,
            after.ppr_score
        );
    }
}

#[test]
fn e2e_ebbinghaus_homeostatic_decay_relaxes_old_synaptic_weights() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    let cfg = PlasticityConfig::default();
    let now = Utc
        .with_ymd_and_hms(2026, 12, 27, 12, 0, 0)
        .single()
        .expect("valid UTC timestamp");
    let old_ts = now - Duration::days(45);

    let ltp_signal = PlasticitySignal {
        src_id: "passage:chunk-ltp".to_string(),
        dst_id: "phrase:cacheengine".to_string(),
        direction: PlasticityDirection::Ltp,
        strength: 1.0,
        namespace: "default".to_string(),
        reason: "user_correction".to_string(),
    };
    let ltd_signal = PlasticitySignal {
        src_id: "passage:chunk-ltd".to_string(),
        dst_id: "phrase:legacydecoy".to_string(),
        direction: PlasticityDirection::Ltd,
        strength: 1.0,
        namespace: "default".to_string(),
        reason: "wrong_citation".to_string(),
    };

    // Apply 3 strong LTP and 3 strong LTD signals at `now - 45 days` to drive multipliers
    // past > 1.5 and < 0.6 respectively.
    let signals = [
        ltp_signal.clone(),
        ltp_signal.clone(),
        ltp_signal,
        ltd_signal.clone(),
        ltd_signal.clone(),
        ltd_signal,
    ];
    let mut store = SynapticWeightStore::default();
    let summary = apply_plasticity_signals(&mut store, &signals, &cfg, old_ts);
    assert_eq!(summary.ltp_updates, 3);
    assert_eq!(summary.ltd_updates, 3);

    save_synaptic_store(&paths, &store).expect("persist pre-decay synaptic weights");
    let mut loaded = load_synaptic_store(&paths)
        .expect("reload synaptic store")
        .expect("persisted synaptic store must exist");

    let ltp_before = synaptic_edge_multiplier(
        &loaded,
        Some("default"),
        "passage:chunk-ltp",
        "phrase:cacheengine",
        None,
    );
    let ltd_before = synaptic_edge_multiplier(
        &loaded,
        Some("default"),
        "passage:chunk-ltd",
        "phrase:legacydecoy",
        None,
    );
    assert!(
        ltp_before > 1.5,
        "expected strong potentiation > 1.5 before decay, got {ltp_before}"
    );
    assert!(
        ltd_before < 0.6,
        "expected strong depression < 0.6 before decay, got {ltd_before}"
    );

    // Apply Ebbinghaus homeostatic decay after exactly one 45-day half-life.
    let decayed = apply_homeostatic_decay(&mut loaded, &cfg, now);
    assert_eq!(decayed, 2);
    assert_eq!(loaded.total_decay_runs, 1);

    let ltp_after = synaptic_edge_multiplier(
        &loaded,
        Some("default"),
        "passage:chunk-ltp",
        "phrase:cacheengine",
        None,
    );
    let ltd_after = synaptic_edge_multiplier(
        &loaded,
        Some("default"),
        "passage:chunk-ltd",
        "phrase:legacydecoy",
        None,
    );

    let expected_ltp = 1.0 + (ltp_before - 1.0) * 0.5;
    let expected_ltd = 1.0 + (ltd_before - 1.0) * 0.5;
    assert!(
        (ltp_after - expected_ltp).abs() < 1e-4,
        "potentiated weight should decay halfway toward 1.0 (expected={expected_ltp}, got={ltp_after})"
    );
    assert!(
        (ltd_after - expected_ltd).abs() < 1e-4,
        "depressed weight should decay halfway toward 1.0 (expected={expected_ltd}, got={ltd_after})"
    );
    assert!(ltp_after > 1.0 && ltp_after < ltp_before);
    assert!(ltd_after < 1.0 && ltd_after > ltd_before);
    assert!((MIN_SYNAPTIC_MULTIPLIER..=MAX_SYNAPTIC_MULTIPLIER).contains(&ltp_after));
    assert!((MIN_SYNAPTIC_MULTIPLIER..=MAX_SYNAPTIC_MULTIPLIER).contains(&ltd_after));
}

#[test]
fn e2e_plasticity_persistence_roundtrip_and_namespace_reset() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    let req = PlasticityTrainRequest {
        namespace: None,
        decay_only: false,
        signals: vec![
            PlasticitySignal {
                src_id: "passage:alpha-good".to_string(),
                dst_id: "phrase:alpha_router".to_string(),
                direction: PlasticityDirection::Ltp,
                strength: 0.9,
                namespace: "alpha".to_string(),
                reason: "positive_signal".to_string(),
            },
            PlasticitySignal {
                src_id: "passage:alpha-bad".to_string(),
                dst_id: "phrase:alpha_legacy".to_string(),
                direction: PlasticityDirection::Ltd,
                strength: 0.8,
                namespace: "alpha".to_string(),
                reason: "wrong_citation".to_string(),
            },
            PlasticitySignal {
                src_id: "passage:beta-good".to_string(),
                dst_id: "phrase:beta_vault".to_string(),
                direction: PlasticityDirection::Ltp,
                strength: 0.85,
                namespace: "beta".to_string(),
                reason: "positive_signal".to_string(),
            },
            PlasticitySignal {
                src_id: "passage:beta-bad".to_string(),
                dst_id: "phrase:beta_stale".to_string(),
                direction: PlasticityDirection::Ltd,
                strength: 0.75,
                namespace: "beta".to_string(),
                reason: "wrong_citation".to_string(),
            },
        ],
        config: None,
    };

    let trained = train_plasticity_from_store(&paths, &req).expect("train explicit signals");
    assert_eq!(trained.signals_applied, 4);
    assert_eq!(trained.ltp_updates, 2);
    assert_eq!(trained.ltd_updates, 2);
    assert_eq!(trained.total_tracked_edges, 4);
    assert!(trained.persisted);
    assert!(synaptic_weights_path(&paths).exists());

    // Exact persistence roundtrip check.
    let loaded = load_synaptic_store(&paths)
        .expect("load trained synaptic store")
        .expect("trained synaptic store must exist");
    assert_eq!(loaded.edges.len(), 4);
    save_synaptic_store(&paths, &loaded).expect("re-save synaptic store");
    let roundtripped = load_synaptic_store(&paths)
        .expect("reload re-saved synaptic store")
        .expect("re-saved synaptic store must exist");
    assert_eq!(loaded, roundtripped);

    let beta_good_before = synaptic_edge_multiplier(
        &loaded,
        Some("beta"),
        "passage:beta-good",
        "phrase:beta_vault",
        None,
    );
    let beta_bad_before = synaptic_edge_multiplier(
        &loaded,
        Some("beta"),
        "passage:beta-bad",
        "phrase:beta_stale",
        None,
    );
    assert!(beta_good_before > 1.0);
    assert!(beta_bad_before < 1.0);

    // Namespace-scoped reset removes ONLY "alpha" edges while keeping "beta" intact.
    let alpha_reset =
        reset_synaptic_store(&paths, Some("alpha")).expect("reset alpha namespace weights");
    assert_eq!(alpha_reset.edges_pruned, 2);
    assert_eq!(alpha_reset.total_tracked_edges, 2);
    assert!(alpha_reset.persisted);
    assert!(synaptic_weights_path(&paths).exists());

    let after_alpha_reset = load_synaptic_store(&paths)
        .expect("load store after alpha reset")
        .expect("store must remain after namespace reset");
    assert_eq!(after_alpha_reset.edges.len(), 2);
    assert!(after_alpha_reset
        .edges
        .values()
        .all(|edge| edge.namespace == "beta"));

    let beta_good_after = synaptic_edge_multiplier(
        &after_alpha_reset,
        Some("beta"),
        "passage:beta-good",
        "phrase:beta_vault",
        None,
    );
    let beta_bad_after = synaptic_edge_multiplier(
        &after_alpha_reset,
        Some("beta"),
        "passage:beta-bad",
        "phrase:beta_stale",
        None,
    );
    assert!((beta_good_after - beta_good_before).abs() < 1e-12);
    assert!((beta_bad_after - beta_bad_before).abs() < 1e-12);

    // Global reset removes synaptic_weights.json completely.
    let global_reset = reset_synaptic_store(&paths, None).expect("global synaptic store reset");
    assert_eq!(global_reset.edges_pruned, 2);
    assert_eq!(global_reset.total_tracked_edges, 0);
    assert!(global_reset.persisted);
    assert!(!synaptic_weights_path(&paths).exists());
    assert!(load_synaptic_store(&paths)
        .expect("load store after global reset")
        .is_none());
}

#[test]
fn e2e_plasticity_scoped_isolation_and_zero_disk_writes_for_guests() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    let alpha_scope = ["alpha".to_string()];
    let empty_scopes: [String; 0] = [];

    assert!(!paths.graph.exists());
    assert!(!synaptic_weights_path(&paths).exists());

    // Guest read on a fresh store with no synaptic_weights.json must return 0 edges
    // and create ZERO files or directories in paths.graph.
    let fresh_stats = get_plasticity_stats_scoped(&paths, Some(alpha_scope.as_slice()))
        .expect("scoped plasticity stats on empty store");
    assert_eq!(fresh_stats.total_tracked_edges, 0);
    assert_eq!(fresh_stats.potentiated_edges, 0);
    assert_eq!(fresh_stats.depressed_edges, 0);
    assert!(!paths.graph.exists());
    assert_eq!(count_entries_in_dir(&paths.graph), 0);

    // Empty scope list must fail closed with zero disk writes.
    assert!(get_plasticity_stats_scoped(&paths, Some(&empty_scopes)).is_err());
    assert!(!paths.graph.exists());
    assert_eq!(count_entries_in_dir(&paths.graph), 0);

    // Seed both "alpha" and "beta" weights and persist.
    let now = Utc::now();
    let cfg = PlasticityConfig::default();
    let mut store = SynapticWeightStore::default();
    let signals = [
        PlasticitySignal {
            src_id: "passage:alpha-1".to_string(),
            dst_id: "phrase:alpha_engine".to_string(),
            direction: PlasticityDirection::Ltp,
            strength: 0.9,
            namespace: "alpha".to_string(),
            reason: "positive_signal".to_string(),
        },
        PlasticitySignal {
            src_id: "passage:alpha-2".to_string(),
            dst_id: "phrase:alpha_decoy".to_string(),
            direction: PlasticityDirection::Ltd,
            strength: 0.8,
            namespace: "alpha".to_string(),
            reason: "wrong_citation".to_string(),
        },
        PlasticitySignal {
            src_id: "passage:beta-1".to_string(),
            dst_id: "phrase:beta_vault".to_string(),
            direction: PlasticityDirection::Ltp,
            strength: 0.95,
            namespace: "beta".to_string(),
            reason: "positive_signal".to_string(),
        },
        PlasticitySignal {
            src_id: "passage:beta-2".to_string(),
            dst_id: "phrase:beta_legacy".to_string(),
            direction: PlasticityDirection::Ltd,
            strength: 0.85,
            namespace: "beta".to_string(),
            reason: "wrong_citation".to_string(),
        },
    ];
    let applied = apply_plasticity_signals(&mut store, &signals, &cfg, now);
    assert_eq!(applied.total_tracked_edges, 4);
    save_synaptic_store(&paths, &store).expect("save multi-tenant synaptic store");

    let weights_bytes_before =
        fs::read(synaptic_weights_path(&paths)).expect("read persisted synaptic_weights.json");

    // "alpha" scoped stats must see ONLY "alpha" edges and leave disk untouched.
    let alpha_stats = get_plasticity_stats_scoped(&paths, Some(alpha_scope.as_slice()))
        .expect("scoped plasticity stats for alpha");
    assert_eq!(alpha_stats.total_tracked_edges, 2);
    assert_eq!(alpha_stats.potentiated_edges, 1);
    assert_eq!(alpha_stats.depressed_edges, 1);
    assert!(alpha_stats
        .top_potentiated
        .iter()
        .all(|edge| edge.namespace == "alpha"));
    assert!(alpha_stats
        .top_depressed
        .iter()
        .all(|edge| edge.namespace == "alpha"));
    assert_eq!(
        fs::read(synaptic_weights_path(&paths)).expect("re-read synaptic_weights.json"),
        weights_bytes_before
    );

    // synaptic_edge_multiplier allows "alpha" edges for an "alpha" guest, but refuses "beta"
    // edges (returning neutral 1.0).
    let alpha_allowed = synaptic_edge_multiplier(
        &store,
        Some("alpha"),
        "passage:alpha-1",
        "phrase:alpha_engine",
        Some(alpha_scope.as_slice()),
    );
    assert!(
        alpha_allowed > 1.0,
        "alpha guest must see its own potentiated edge, got {alpha_allowed}"
    );

    let beta_explicit_refused = synaptic_edge_multiplier(
        &store,
        Some("beta"),
        "passage:beta-1",
        "phrase:beta_vault",
        Some(alpha_scope.as_slice()),
    );
    assert!(
        (beta_explicit_refused - 1.0).abs() < 1e-12,
        "alpha guest must not read beta edge with explicit namespace, got {beta_explicit_refused}"
    );

    let beta_implicit_refused = synaptic_edge_multiplier(
        &store,
        None,
        "passage:beta-1",
        "phrase:beta_vault",
        Some(alpha_scope.as_slice()),
    );
    assert!(
        (beta_implicit_refused - 1.0).abs() < 1e-12,
        "alpha guest must not read beta edge with implicit namespace, got {beta_implicit_refused}"
    );

    // Empty scopes Some(&[]) must fail closed everywhere.
    assert!(get_plasticity_stats_scoped(&paths, Some(&empty_scopes)).is_err());
    let empty_scope_alpha = synaptic_edge_multiplier(
        &store,
        Some("alpha"),
        "passage:alpha-1",
        "phrase:alpha_engine",
        Some(&empty_scopes),
    );
    let empty_scope_beta = synaptic_edge_multiplier(
        &store,
        Some("beta"),
        "passage:beta-1",
        "phrase:beta_vault",
        Some(&empty_scopes),
    );
    assert!((empty_scope_alpha - 1.0).abs() < 1e-12);
    assert!((empty_scope_beta - 1.0).abs() < 1e-12);
}

#[test]
fn e2e_verification_report_signals_and_deep_purge_on_exclude() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("verified_policy.md"),
        "# Verified Policy\n\n\
         [[PolicyGuard]] enforces [[AuditTrail]] retention for production clusters.\n",
    );
    write_note(
        &vault_dir.path().join("contradicted_legacy.md"),
        "# Contradicted Legacy\n\n\
         [[LegacyBypass]] disables [[AuditTrail]] checks in deprecated deployments.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build hippo dual graph");

    let chunks = load_chunks(&paths).expect("load ingested chunks");
    let supported_chunk_id = chunks
        .iter()
        .find(|c| c.text.contains("PolicyGuard"))
        .expect("locate supported chunk")
        .id
        .clone();
    let excluded_chunk_id = chunks
        .iter()
        .find(|c| c.text.contains("LegacyBypass"))
        .expect("locate contradicted chunk")
        .id
        .clone();

    let supported_passage_id = passage_node_id(&supported_chunk_id);
    let excluded_passage_id = passage_node_id(&excluded_chunk_id);

    let passages = [
        EvidencePassage {
            index: 1,
            chunk_id: Some(supported_chunk_id),
            title: Some("Verified Policy".to_string()),
            text: "PolicyGuard enforces AuditTrail retention for production clusters.".to_string(),
        },
        EvidencePassage {
            index: 2,
            chunk_id: Some(excluded_chunk_id.clone()),
            title: Some("Contradicted Legacy".to_string()),
            text: "LegacyBypass disables AuditTrail checks in deprecated deployments.".to_string(),
        },
    ];

    let supported_claim = ClaimVerification {
        claim_index: 0,
        claim: "PolicyGuard enforces AuditTrail retention for production clusters [1].".to_string(),
        cited_indices: vec![1],
        status: ClaimStatus::Supported,
        support_score: 0.96,
        best_passage_index: Some(1),
        mismatched_numbers_or_symbols: Vec::new(),
        contradiction_detail: None,
        suggested_fix: None,
    };
    let contradicted_claim = ClaimVerification {
        claim_index: 1,
        claim: "LegacyBypass disables AuditTrail checks in production [2].".to_string(),
        cited_indices: vec![2],
        status: ClaimStatus::ContradictsRule,
        support_score: 0.18,
        best_passage_index: Some(2),
        mismatched_numbers_or_symbols: Vec::new(),
        contradiction_detail: Some(
            "Disabling AuditTrail contradicts standing security policy.".to_string(),
        ),
        suggested_fix: Some("Enforce AuditTrail via PolicyGuard.".to_string()),
    };

    let report = VerificationReport {
        groundedness_score: 0.50,
        citation_precision: 0.50,
        verdict: "needs_revision".to_string(),
        total_claims: 2,
        supported_claims: 1,
        partially_supported_claims: 0,
        unsupported_claims: 0,
        misattributed_claims: 0,
        contradicted_claims: 1,
        passages_used: 2,
        claims: vec![supported_claim, contradicted_claim.clone()],
        flagged_claims: vec![contradicted_claim],
        latency_ms: 1.2,
    };

    let signals = extract_verification_plasticity_signals(&graph, &report, &passages, "default");
    let ltp_signals: Vec<&PlasticitySignal> = signals
        .iter()
        .filter(|s| s.direction == PlasticityDirection::Ltp)
        .collect();
    let ltd_signals: Vec<&PlasticitySignal> = signals
        .iter()
        .filter(|s| s.direction == PlasticityDirection::Ltd)
        .collect();

    assert!(
        !ltp_signals.is_empty(),
        "Supported claim must emit LTP signals"
    );
    assert!(
        !ltd_signals.is_empty(),
        "ContradictsRule claim must emit LTD signals"
    );
    assert!(ltp_signals
        .iter()
        .all(|s| s.src_id == supported_passage_id && s.reason == "verifier_supported"));
    assert!(ltd_signals
        .iter()
        .all(|s| s.src_id == excluded_passage_id && s.reason == "verifier_contradicted"));

    // Apply extracted signals and persist to synaptic_weights.json.
    let mut store = SynapticWeightStore::default();
    let applied = apply_plasticity_signals(
        &mut store,
        &signals,
        &PlasticityConfig::default(),
        Utc::now(),
    );
    assert!(applied.ltp_updates > 0);
    assert!(applied.ltd_updates > 0);
    save_synaptic_store(&paths, &store).expect("persist verification plasticity weights");

    let before_purge = load_synaptic_store(&paths)
        .expect("load weights before purge")
        .expect("persisted weights must exist");
    assert!(before_purge
        .edges
        .values()
        .any(|e| e.node_a == excluded_passage_id || e.node_b == excluded_passage_id));
    assert!(before_purge
        .edges
        .values()
        .any(|e| e.node_a == supported_passage_id || e.node_b == supported_passage_id));

    // Deep purge all synaptic edges referencing the excluded passage.
    let purged = purge_synaptic_edges_for_passages(&paths, std::slice::from_ref(&excluded_chunk_id))
        .expect("purge synaptic edges for excluded passage");
    assert!(
        purged > 0,
        "expected at least one synaptic edge purged for excluded passage"
    );

    let after_purge = load_synaptic_store(&paths)
        .expect("load weights after purge")
        .expect("store must remain with supported passage edges");
    assert!(
        after_purge.edges.values().all(|e| {
            e.node_a != excluded_passage_id
                && e.node_b != excluded_passage_id
                && e.node_a != excluded_chunk_id
                && e.node_b != excluded_chunk_id
        }),
        "excluded passage edges must be completely purged from synaptic_weights.json"
    );
    assert!(
        after_purge
            .edges
            .values()
            .any(|e| (e.node_a == supported_passage_id || e.node_b == supported_passage_id)
                && e.multiplier > 1.0),
        "supported passage potentiated edges must remain intact after purging excluded passage"
    );

    // Purging the same excluded passage again is a no-op.
    let second_purge =
        purge_synaptic_edges_for_passages(&paths, std::slice::from_ref(&excluded_passage_id))
            .expect("second purge should be idempotent");
    assert_eq!(second_purge, 0);
}
