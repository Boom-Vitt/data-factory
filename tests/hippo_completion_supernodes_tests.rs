use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::types::BrainIngestConfig;
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    attach_multiresolution_overlay, build_and_save_hippo_dual_graph, build_community_supernodes,
    canonicalize_phrase, filter_hippo_dual_graph_by_scopes, hippo_dual_graph_path, phrase_node_id,
    predict_latent_bridges, predict_links_for_phrase, predict_links_scoped,
    query_hippo_multiresolution, query_hippo_multiresolution_scoped,
    verify_overlay_scope_isolation, ConductanceQueryRequest, HippoEdgeKind, HippoQueryIntent,
    HippoQueryRequest, HippoRetrievalMode, LinkPredictionQueryRequest, MultiResolutionOverlay,
    PatternCompletionConfig, PatternSeparationConfig, SupernodeConfig,
};
use std::collections::{HashMap, HashSet};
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
fn e2e_community_supernodes_cluster_within_namespace_never_cross_tenant() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let alpha_dir = tempdir().expect("create isolated alpha vault dir");
    let beta_dir = tempdir().expect("create isolated beta vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    // 3 thematically related "alpha" notes sharing general service vocabulary + SharedRouter.
    write_note(
        &alpha_dir.path().join("alpha_ingestion.md"),
        "# Alpha Pipeline Ingestion\n\n\
         [[AlphaPipeline]] uses [[KafkaBroker]]. [[AlphaPipeline]] uses [[StreamMetrics]]. \
         [[AlphaPipeline]] connects through [[SharedRouter]] for production service architecture telemetry.\n",
    );
    write_note(
        &alpha_dir.path().join("alpha_backpressure.md"),
        "# Alpha Pipeline Backpressure\n\n\
         [[AlphaPipeline]] uses [[KafkaBroker]]. [[AlphaPipeline]] uses [[StreamMetrics]]. \
         [[AlphaPipeline]] balances [[SharedRouter]] queues for production service architecture telemetry.\n",
    );
    write_note(
        &alpha_dir.path().join("alpha_checkpointing.md"),
        "# Alpha Pipeline Checkpointing\n\n\
         [[AlphaPipeline]] uses [[KafkaBroker]]. [[AlphaPipeline]] uses [[StreamMetrics]]. \
         [[AlphaPipeline]] snapshots [[SharedRouter]] offsets for production service architecture telemetry.\n",
    );

    // 3 thematically related "beta" notes sharing the exact same general vocabulary + SharedRouter.
    write_note(
        &beta_dir.path().join("beta_custody.md"),
        "# Beta Ledger Custody\n\n\
         [[BetaLedger]] uses [[PostgresVault]]. [[BetaLedger]] uses [[AuditProof]]. \
         [[BetaLedger]] connects through [[SharedRouter]] for production service architecture telemetry.\n",
    );
    write_note(
        &beta_dir.path().join("beta_signing.md"),
        "# Beta Ledger Signing\n\n\
         [[BetaLedger]] uses [[PostgresVault]]. [[BetaLedger]] uses [[AuditProof]]. \
         [[BetaLedger]] validates [[SharedRouter]] receipts for production service architecture telemetry.\n",
    );
    write_note(
        &beta_dir.path().join("beta_reconciliation.md"),
        "# Beta Ledger Reconciliation\n\n\
         [[BetaLedger]] uses [[PostgresVault]]. [[BetaLedger]] uses [[AuditProof]]. \
         [[BetaLedger]] audits [[SharedRouter]] batches for production service architecture telemetry.\n",
    );

    ingest_dir(&paths, alpha_dir.path(), "alpha");
    ingest_dir(&paths, beta_dir.path(), "beta");

    let graph = build_and_save_hippo_dual_graph(&paths).expect("build multi-tenant dual graph");
    let supernodes = build_community_supernodes(&graph, &SupernodeConfig::default());

    let passage_ns: HashMap<&str, &str> = graph
        .passages
        .iter()
        .map(|p| (p.id.as_str(), p.namespace.as_str()))
        .collect();

    let alpha_supernodes: Vec<_> = supernodes
        .iter()
        .filter(|sn| sn.namespace == "alpha")
        .collect();
    let beta_supernodes: Vec<_> = supernodes
        .iter()
        .filter(|sn| sn.namespace == "beta")
        .collect();

    assert!(
        !alpha_supernodes.is_empty(),
        "expected at least one community supernode within namespace 'alpha'"
    );
    assert!(
        !beta_supernodes.is_empty(),
        "expected at least one community supernode within namespace 'beta'"
    );

    // Every supernode must belong strictly to a single namespace and never mix cross-tenant passages.
    for sn in &supernodes {
        assert!(
            sn.id.starts_with(&format!("supernode:{}:", sn.namespace)),
            "supernode id must be namespace-prefixed: {sn:?}"
        );
        assert!(
            sn.member_passage_ids.len() >= 2,
            "supernode must contain at least 2 member passages: {sn:?}"
        );
        assert!(
            sn.cohesion_score > 0.0 && sn.cohesion_score <= 1.0,
            "supernode cohesion_score out of range: {sn:?}"
        );
        assert!(!sn.label.trim().is_empty(), "supernode label must be non-empty");
        assert!(!sn.summary.trim().is_empty(), "supernode summary must be non-empty");

        let unique_members: HashSet<&str> = sn.member_passage_ids.iter().map(String::as_str).collect();
        assert_eq!(
            unique_members.len(),
            sn.member_passage_ids.len(),
            "member_passage_ids must be deduplicated"
        );
        for pid in &sn.member_passage_ids {
            let actual_ns = passage_ns
                .get(pid.as_str())
                .copied()
                .expect("member passage must exist in dual graph");
            assert_eq!(
                actual_ns, sn.namespace,
                "cross-tenant passage {pid} ({actual_ns}) leaked into {} supernode {}",
                sn.namespace, sn.id
            );
        }
    }

    // Verify full-graph overlay passes both-tenant check, fails single-tenant and empty checks.
    let (_, full_overlay) = attach_multiresolution_overlay(
        &graph,
        &SupernodeConfig::default(),
        &PatternCompletionConfig::default(),
    );
    let both_scopes = vec!["alpha".to_string(), "beta".to_string()];
    let alpha_scope = vec!["alpha".to_string()];
    let beta_scope = vec!["beta".to_string()];
    let empty_scope: Vec<String> = Vec::new();

    assert!(verify_overlay_scope_isolation(&full_overlay, &both_scopes));
    assert!(!verify_overlay_scope_isolation(&full_overlay, &alpha_scope));
    assert!(!verify_overlay_scope_isolation(&full_overlay, &beta_scope));
    assert!(!verify_overlay_scope_isolation(&full_overlay, &empty_scope));

    // Verify per-tenant filtered overlays pass strict isolation for their own namespace only.
    let alpha_graph = filter_hippo_dual_graph_by_scopes(&graph, Some(&alpha_scope))
        .expect("filter dual graph to alpha");
    let (_, alpha_overlay) = attach_multiresolution_overlay(
        &alpha_graph,
        &SupernodeConfig::default(),
        &PatternCompletionConfig::default(),
    );
    assert!(!alpha_overlay.supernodes.is_empty());
    assert!(verify_overlay_scope_isolation(&alpha_overlay, &alpha_scope));
    assert!(!verify_overlay_scope_isolation(&alpha_overlay, &beta_scope));

    let beta_graph = filter_hippo_dual_graph_by_scopes(&graph, Some(&beta_scope))
        .expect("filter dual graph to beta");
    let (_, beta_overlay) = attach_multiresolution_overlay(
        &beta_graph,
        &SupernodeConfig::default(),
        &PatternCompletionConfig::default(),
    );
    assert!(!beta_overlay.supernodes.is_empty());
    assert!(verify_overlay_scope_isolation(&beta_overlay, &beta_scope));
    assert!(!verify_overlay_scope_isolation(&beta_overlay, &alpha_scope));
}

#[test]
fn e2e_multiresolution_supernode_ppr_bridges_sibling_thematic_passages() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    // Thematic cluster of sibling observability notes sharing core cluster concepts.
    write_note(
        &vault_dir.path().join("obs_traces.md"),
        "# Distributed Tracing Collector\n\n\
         [[ObservabilityMesh]] uses [[TelemetryCollector]]. [[ObservabilityMesh]] uses [[OpenTelemetry]]. \
         [[ClusterMesh]] records distributed request latency spans.\n",
    );
    write_note(
        &vault_dir.path().join("obs_alerts.md"),
        "# Alerting Runbook SLOs\n\n\
         [[ObservabilityMesh]] uses [[TelemetryCollector]]. [[ObservabilityMesh]] uses [[OpenTelemetry]]. \
         [[ClusterMesh]] enforces error budgets and on-call escalation policies.\n",
    );
    write_note(
        &vault_dir.path().join("obs_dashboards.md"),
        "# Golden Signals Dashboards\n\n\
         [[ObservabilityMesh]] uses [[TelemetryCollector]]. [[ObservabilityMesh]] uses [[OpenTelemetry]]. \
         [[ClusterMesh]] renders saturation histograms across fleet nodes.\n",
    );

    // Unrelated distractor note outside the observability cluster.
    write_note(
        &vault_dir.path().join("unrelated_bakery.md"),
        "# Sourdough Baking Schedule\n\n\
         [[ArtisanBakery]] uses [[WildYeast]]. [[ArtisanBakery]] uses [[StoneOven]] for bread fermentation.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build thematic cluster dual graph");

    let note_a = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Distributed Tracing Collector"))
        .expect("find sibling passage A");
    let note_b = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Alerting Runbook SLOs"))
        .expect("find sibling passage B");
    let unrelated = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Sourdough Baking Schedule"))
        .expect("find unrelated distractor passage");

    let req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "Give an architecture overview of ObservabilityMesh latency spans and SLO runbooks"
                .to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            ..HippoQueryRequest::default()
        },
        intent_override: Some(HippoQueryIntent::Thematic),
        as_of: None,
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig::default(),
    };

    let (cresp, overlay) = query_hippo_multiresolution(
        &graph,
        &req,
        &SupernodeConfig::default(),
        &PatternCompletionConfig::default(),
    )
    .expect("execute thematic multi-resolution query");

    assert_eq!(cresp.detected_intent, HippoQueryIntent::Thematic);
    assert!(
        cresp.conductance_profile.supernode_mult > 1.5,
        "Thematic conductance profile must boost supernode edges"
    );
    assert!(
        !overlay.supernodes.is_empty(),
        "expected non-empty overlay.supernodes for thematic cluster"
    );
    assert!(
        overlay.supernode_edges_added > 0,
        "expected supernode edges attached to augmented dual graph"
    );

    // Confirm a community supernode links sibling passages A and B without including the unrelated note.
    let shared_supernode = overlay.supernodes.iter().find(|sn| {
        sn.member_passage_ids.contains(&note_a.id) && sn.member_passage_ids.contains(&note_b.id)
    });
    let shared_sn = shared_supernode.expect("expected community supernode bridging note A and note B");
    assert!(
        !shared_sn.member_passage_ids.contains(&unrelated.id),
        "unrelated bakery note must not join observability supernode"
    );

    // Confirm query_hippo_multiresolution retrieves both sibling passages cleanly with positive PPR mass.
    let hit_a = cresp
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == note_a.id)
        .expect("expected sibling passage A in multi-resolution hits");
    let hit_b = cresp
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == note_b.id)
        .expect("expected sibling passage B in multi-resolution hits");
    assert!(hit_a.ppr_score > 0.0 && hit_a.score > 0.0);
    assert!(hit_b.ppr_score > 0.0 && hit_b.score > 0.0);

    if let Some(unrelated_hit) = cresp
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == unrelated.id)
    {
        assert!(
            hit_a.score > unrelated_hit.score && hit_b.score > unrelated_hit.score,
            "thematic siblings must outrank unrelated distractor"
        );
    }

    assert!(
        cresp.response.trace_en.contains("Community supernodes:"),
        "expected multi-resolution EN trace summary, got: {}",
        cresp.response.trace_en
    );
    assert!(
        !cresp.response.trace_th.trim().is_empty(),
        "expected non-empty TH trace summary"
    );
}

#[test]
fn e2e_ca3_pattern_completion_discovers_unwritten_latent_bridge() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    // Note 1 and Note 2 NEVER mention each other; they only share TokenBucket and RedisCluster.
    write_note(
        &vault_dir.path().join("edge_gateway.md"),
        "# Edge Gateway Rate Limiting\n\n\
         [[EdgeGateway]] uses [[TokenBucket]] and [[RedisCluster]].\n\
         [[EdgeGateway]] uses [[TokenBucket]].\n\
         [[EdgeGateway]] uses [[RedisCluster]].\n",
    );
    write_note(
        &vault_dir.path().join("quota_enforcer.md"),
        "# Quota Enforcement Service\n\n\
         [[QuotaEnforcer]] depends on [[TokenBucket]] and [[RedisCluster]].\n\
         [[QuotaEnforcer]] depends on [[TokenBucket]].\n\
         [[QuotaEnforcer]] depends on [[RedisCluster]].\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build CA3 completion dual graph");

    let edge_id = phrase_node_id(&canonicalize_phrase("EdgeGateway"));
    let quota_id = phrase_node_id(&canonicalize_phrase("QuotaEnforcer"));
    assert_eq!(edge_id, "phrase:edgegateway");
    assert_eq!(quota_id, "phrase:quotaenforcer");

    // Precondition: ZERO direct Factual/Causal/Synonymy edge between EdgeGateway and QuotaEnforcer.
    let has_direct_edge = graph
        .adjacency
        .neighbors
        .get(&edge_id)
        .is_some_and(|entries| {
            entries.iter().any(|e| {
                e.target_id == quota_id
                    && matches!(
                        e.edge_kind,
                        HippoEdgeKind::Factual | HippoEdgeKind::Causal | HippoEdgeKind::Synonymy
                    )
            })
        });
    assert!(
        !has_direct_edge,
        "precondition: base dual graph must have NO direct edge between {edge_id} and {quota_id}"
    );

    let bridges = predict_latent_bridges(&graph, &PatternCompletionConfig::default());
    let bridge = bridges
        .iter()
        .find(|b| {
            (b.phrase_a == edge_id && b.phrase_b == quota_id)
                || (b.phrase_a == quota_id && b.phrase_b == edge_id)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected CA3 latent bridge between {edge_id} and {quota_id}, got: {bridges:?}"
            )
        });

    assert!(
        bridge.id.starts_with("latent:") && bridge.id.len() == "latent:".len() + 16,
        "unexpected latent bridge id format: {}",
        bridge.id
    );
    assert!(bridge.phrase_a < bridge.phrase_b, "canonical phrase ordering must hold");
    assert!(bridge.score > 0.0 && bridge.score <= 1.0);
    assert!(bridge.adamic_adar > 0.0);
    assert!(bridge.resource_allocation > 0.0);
    assert_eq!(bridge.namespaces, vec!["default".to_string()]);

    let witnesses_lower: Vec<String> = bridge
        .shared_witnesses
        .iter()
        .map(|w| w.to_lowercase())
        .collect();
    assert!(
        witnesses_lower.iter().any(|w| w.contains("tokenbucket")),
        "expected TokenBucket in shared_witnesses, got: {:?}",
        bridge.shared_witnesses
    );
    assert!(
        witnesses_lower.iter().any(|w| w.contains("rediscluster")),
        "expected RedisCluster in shared_witnesses, got: {:?}",
        bridge.shared_witnesses
    );

    // Targeted phrase lookup must also surface the exact unwritten latent bridge with bilingual traces.
    let targeted = predict_links_for_phrase(
        &graph,
        &LinkPredictionQueryRequest {
            target: Some("EdgeGateway".to_string()),
            namespace: None,
            top_k: 10,
            min_score: None,
        },
        &PatternCompletionConfig::default(),
    );
    assert!(
        targeted
            .predicted_links
            .iter()
            .any(|b| b.id == bridge.id),
        "expected targeted predict_links_for_phrase to include bridge {}",
        bridge.id
    );
    assert!(!targeted.trace_en.trim().is_empty());
    assert!(!targeted.trace_th.trim().is_empty());
}

#[test]
fn e2e_latent_bridge_enables_unwritten_multihop_ppr_retrieval() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("edge_gateway.md"),
        "# Edge Gateway Ingress\n\n\
         [[EdgeGateway]] uses [[TokenBucket]].\n\
         [[EdgeGateway]] uses [[RedisCluster]].\n\
         EdgeGateway manages perimeter ingress burst routing.\n",
    );
    write_note(
        &vault_dir.path().join("quota_enforcer.md"),
        "# Quota Enforcer Policy\n\n\
         [[QuotaEnforcer]] depends on [[TokenBucket]].\n\
         [[QuotaEnforcer]] depends on [[RedisCluster]].\n\
         QuotaEnforcer enforces strict per-tenant quota limits across regional shards.\n",
    );
    write_note(
        &vault_dir.path().join("unrelated_billing.md"),
        "# Billing Statement Archive\n\n\
         [[BillingArchive]] uses [[PdfRenderer]] for monthly invoice snapshots.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build latent-bridge dual graph");

    let edge_id = phrase_node_id(&canonicalize_phrase("EdgeGateway"));
    let quota_id = phrase_node_id(&canonicalize_phrase("QuotaEnforcer"));
    let edge_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Edge Gateway Ingress"))
        .expect("find EdgeGateway passage");
    let quota_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Quota Enforcer Policy"))
        .expect("find QuotaEnforcer passage");
    let unrelated_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Billing Statement Archive"))
        .expect("find unrelated billing passage");

    // Verify attach_multiresolution_overlay injects a bidirectional LatentBridge edge in memory.
    let no_supernodes = SupernodeConfig {
        enabled: false,
        ..SupernodeConfig::default()
    };
    let (augmented, raw_overlay) = attach_multiresolution_overlay(
        &graph,
        &no_supernodes,
        &PatternCompletionConfig::default(),
    );
    assert!(raw_overlay.latent_bridge_edges_added > 0);
    let has_latent_edge = augmented
        .adjacency
        .neighbors
        .get(&edge_id)
        .is_some_and(|entries| {
            entries
                .iter()
                .any(|e| e.target_id == quota_id && e.edge_kind == HippoEdgeKind::LatentBridge)
        });
    assert!(
        has_latent_edge,
        "expected LatentBridge adjacency edge from {edge_id} to {quota_id}"
    );

    // Query "EdgeGateway quota limits" using query_hippo_multiresolution.
    let req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "EdgeGateway quota limits".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            ..HippoQueryRequest::default()
        },
        intent_override: None,
        as_of: None,
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig::default(),
    };

    let (cresp, overlay) = query_hippo_multiresolution(
        &graph,
        &req,
        &SupernodeConfig::default(),
        &PatternCompletionConfig::default(),
    )
    .expect("execute multi-resolution query across latent bridge");

    assert!(
        overlay.latent_bridges.iter().any(|b| {
            (b.phrase_a == edge_id && b.phrase_b == quota_id)
                || (b.phrase_a == quota_id && b.phrase_b == edge_id)
        }),
        "expected EdgeGateway <-> QuotaEnforcer latent bridge in overlay"
    );
    assert!(overlay.latent_bridge_edges_added > 0);

    let edge_hit = cresp
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == edge_passage.id)
        .expect("expected EdgeGateway passage in hits");
    let quota_hit = cresp
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == quota_passage.id)
        .expect("expected QuotaEnforcer passage bridged via LatentBridge PPR");
    assert!(edge_hit.ppr_score > 0.0 && edge_hit.score > 0.0);
    assert!(quota_hit.ppr_score > 0.0 && quota_hit.score > 0.0);

    if let Some(unrelated_hit) = cresp
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == unrelated_passage.id)
    {
        assert!(
            quota_hit.score > unrelated_hit.score,
            "QuotaEnforcer passage must outrank unrelated billing passage"
        );
    }

    // Also verify pure PPR propagation when querying ONLY "EdgeGateway" (zero lexical overlap with QuotaEnforcer).
    let edge_only_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "EdgeGateway".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            ..HippoQueryRequest::default()
        },
        intent_override: Some(HippoQueryIntent::MultiHop),
        as_of: None,
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig::default(),
    };
    let (edge_only_cresp, _) = query_hippo_multiresolution(
        &graph,
        &edge_only_req,
        &no_supernodes,
        &PatternCompletionConfig::default(),
    )
    .expect("execute EdgeGateway-only multi-hop query across latent bridge");
    let bridged_quota_hit = edge_only_cresp
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == quota_passage.id)
        .expect("expected LatentBridge PPR mass to reach QuotaEnforcer passage from EdgeGateway seed");
    assert!(
        bridged_quota_hit.ppr_score > 0.0,
        "QuotaEnforcer passage must receive positive PPR mass across LatentBridge"
    );
    assert!(
        cresp.response.trace_en.to_lowercase().contains("latent bridges:"),
        "expected latent bridge summary in trace_en, got: {}",
        cresp.response.trace_en
    );
}

#[test]
fn e2e_multiresolution_and_predict_links_scoped_zero_disk_writes() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let alpha_dir = tempdir().expect("create isolated alpha vault dir");
    let beta_dir = tempdir().expect("create isolated beta vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    // Seed "alpha" notes that form both an alpha supernode and an alpha latent bridge.
    write_note(
        &alpha_dir.path().join("alpha_edge.md"),
        "# Alpha Edge Router\n\n\
         [[AlphaEdge]] uses [[AlphaBucket]].\n\
         [[AlphaEdge]] uses [[AlphaCache]].\n\
         AlphaEdge serves alpha ingress routing.\n",
    );
    write_note(
        &alpha_dir.path().join("alpha_quota.md"),
        "# Alpha Quota Controller\n\n\
         [[AlphaQuota]] depends on [[AlphaBucket]].\n\
         [[AlphaQuota]] depends on [[AlphaCache]].\n\
         AlphaQuota enforces alpha ingress limits.\n",
    );

    // Seed "beta" notes that would form both a beta supernode and a beta latent bridge if unscoped.
    write_note(
        &beta_dir.path().join("beta_vault.md"),
        "# Beta Confidential Vault\n\n\
         [[BetaVault]] uses [[BetaCipher]].\n\
         [[BetaVault]] uses [[BetaHsm]].\n\
         BetaVault protects beta private records.\n",
    );
    write_note(
        &beta_dir.path().join("beta_auditor.md"),
        "# Beta Confidential Auditor\n\n\
         [[BetaAuditor]] depends on [[BetaCipher]].\n\
         [[BetaAuditor]] depends on [[BetaHsm]].\n\
         BetaAuditor verifies beta private records.\n",
    );

    ingest_dir(&paths, alpha_dir.path(), "alpha");
    ingest_dir(&paths, beta_dir.path(), "beta");

    let hippo_file = hippo_dual_graph_path(&paths);
    let kg_file = paths.graph.join("graph.json");
    assert!(
        !hippo_file.exists() && !kg_file.exists() && count_entries_in_dir(&paths.graph) == 0,
        "precondition: paths.graph must start completely empty before scoped calls"
    );

    let alpha_scope = vec!["alpha".to_string()];
    let empty_scope: [String; 0] = [];
    let beta_leak_terms = [
        "betavault",
        "betaauditor",
        "betacipher",
        "betahsm",
        "beta confidential",
    ];

    // 1. Scoped multi-resolution query for "alpha" guest receives zero "beta" supernodes, bridges, or hits.
    let cross_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "AlphaEdge AlphaQuota BetaVault BetaAuditor BetaCipher".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 10,
            namespace: None,
            ..HippoQueryRequest::default()
        },
        intent_override: None,
        as_of: None,
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig::default(),
    };

    let (alpha_cresp, alpha_overlay): (_, MultiResolutionOverlay) =
        query_hippo_multiresolution_scoped(
            &paths,
            &cross_req,
            &SupernodeConfig::default(),
            &PatternCompletionConfig::default(),
            Some(&alpha_scope),
        )
        .expect("execute scoped multi-resolution query for alpha guest");

    assert!(
        verify_overlay_scope_isolation(&alpha_overlay, &alpha_scope),
        "alpha overlay must satisfy strict scope isolation"
    );
    assert!(
        !alpha_overlay.supernodes.is_empty(),
        "expected alpha community supernodes for alpha guest"
    );
    for sn in &alpha_overlay.supernodes {
        assert_eq!(sn.namespace, "alpha", "beta supernode leaked to alpha guest: {sn:?}");
        let text = format!("{} {}", sn.label, sn.summary).to_lowercase();
        for forbidden in beta_leak_terms {
            assert!(
                !text.contains(forbidden),
                "beta text '{forbidden}' leaked into alpha supernode: {sn:?}"
            );
        }
    }

    assert!(
        !alpha_overlay.latent_bridges.is_empty(),
        "expected alpha latent bridges for alpha guest"
    );
    for bridge in &alpha_overlay.latent_bridges {
        assert_eq!(
            bridge.namespaces,
            vec!["alpha".to_string()],
            "non-alpha bridge leaked to alpha guest: {bridge:?}"
        );
        let text = format!(
            "{} {} {} {} {}",
            bridge.phrase_a,
            bridge.surface_a,
            bridge.phrase_b,
            bridge.surface_b,
            bridge.shared_witnesses.join(" ")
        )
        .to_lowercase();
        for forbidden in beta_leak_terms {
            assert!(
                !text.contains(forbidden),
                "beta term '{forbidden}' leaked into alpha latent bridge: {bridge:?}"
            );
        }
    }

    assert!(
        !alpha_cresp.response.hits.is_empty(),
        "alpha guest must receive alpha hits"
    );
    for hit in &alpha_cresp.response.hits {
        assert_eq!(hit.namespace, "alpha", "foreign hit leaked to alpha guest: {hit:?}");
        let text = format!(
            "{} {} {} {}",
            hit.doc_title,
            hit.preview,
            hit.matched_triples.join(" "),
            hit.matched_phrases.join(" ")
        )
        .to_lowercase();
        for forbidden in beta_leak_terms {
            assert!(
                !text.contains(forbidden),
                "beta term '{forbidden}' leaked into alpha hit: {hit:?}"
            );
        }
    }
    let alpha_traces = format!(
        "{} {}",
        alpha_cresp.response.trace_en, alpha_cresp.response.trace_th
    )
    .to_lowercase();
    for forbidden in beta_leak_terms {
        assert!(
            !alpha_traces.contains(forbidden),
            "beta term '{forbidden}' leaked into alpha traces"
        );
    }

    // 2. Scoped predict_links for "alpha" guest returns only alpha bridges and zero beta terms.
    let pred_req = LinkPredictionQueryRequest {
        target: None,
        namespace: None,
        top_k: 20,
        min_score: None,
    };
    let alpha_pred = predict_links_scoped(&paths, &pred_req, Some(&alpha_scope))
        .expect("execute scoped predict_links for alpha guest");
    assert!(
        !alpha_pred.predicted_links.is_empty(),
        "expected alpha predicted links for alpha guest"
    );
    for bridge in &alpha_pred.predicted_links {
        assert_eq!(
            bridge.namespaces,
            vec!["alpha".to_string()],
            "non-alpha bridge leaked from predict_links_scoped: {bridge:?}"
        );
        let text = format!(
            "{} {} {} {} {}",
            bridge.phrase_a,
            bridge.surface_a,
            bridge.phrase_b,
            bridge.surface_b,
            bridge.shared_witnesses.join(" ")
        )
        .to_lowercase();
        for forbidden in beta_leak_terms {
            assert!(
                !text.contains(forbidden),
                "beta term '{forbidden}' leaked from predict_links_scoped: {bridge:?}"
            );
        }
    }
    let pred_traces = format!("{} {}", alpha_pred.trace_en, alpha_pred.trace_th).to_lowercase();
    for forbidden in beta_leak_terms {
        assert!(
            !pred_traces.contains(forbidden),
            "beta term '{forbidden}' leaked into predict_links_scoped traces"
        );
    }

    // 3. Explicit out-of-scope namespace filter for alpha guest must fail closed.
    let out_of_scope_mr = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "BetaVault BetaCipher".to_string(),
            namespace: Some("beta".to_string()),
            ..HippoQueryRequest::default()
        },
        ..ConductanceQueryRequest::default()
    };
    assert!(
        query_hippo_multiresolution_scoped(
            &paths,
            &out_of_scope_mr,
            &SupernodeConfig::default(),
            &PatternCompletionConfig::default(),
            Some(&alpha_scope),
        )
        .is_err(),
        "out-of-scope namespace filter must fail closed in query_hippo_multiresolution_scoped"
    );

    let out_of_scope_pred = LinkPredictionQueryRequest {
        target: Some("BetaVault".to_string()),
        namespace: Some("beta".to_string()),
        top_k: 10,
        min_score: None,
    };
    assert!(
        predict_links_scoped(&paths, &out_of_scope_pred, Some(&alpha_scope)).is_err(),
        "out-of-scope namespace filter must fail closed in predict_links_scoped"
    );

    // 4. Empty guest scope Some(&[]) must fail closed on both scoped entry points.
    assert!(
        query_hippo_multiresolution_scoped(
            &paths,
            &cross_req,
            &SupernodeConfig::default(),
            &PatternCompletionConfig::default(),
            Some(&empty_scope),
        )
        .is_err(),
        "empty guest scope Some(&[]) must fail closed in query_hippo_multiresolution_scoped"
    );
    assert!(
        predict_links_scoped(&paths, &pred_req, Some(&empty_scope)).is_err(),
        "empty guest scope Some(&[]) must fail closed in predict_links_scoped"
    );

    // 5. All scoped guest calls must leave ZERO files under paths.graph.
    assert!(
        !hippo_file.exists(),
        "scoped guest calls must not write hippo_dual_graph.json"
    );
    assert!(
        !kg_file.exists(),
        "scoped guest calls must not write graph.json"
    );
    assert_eq!(
        count_entries_in_dir(&paths.graph),
        0,
        "scoped guest calls must leave zero files under paths.graph"
    );
}
