//! Integration tests for Phase 67 (Causal & Dependency Multi-Hop Path Reasoner)
//! and Phase 68 (Temporal Graph Diff & Structural Drift Detector).

use panyaforge::brain::types::{EntityType, GraphEdge, GraphEntity, KnowledgeGraphSnapshot};
use panyaforge::graphrag::causal_reasoner::{
    find_causal_paths, format_chain_bilingual, trace_blast_radius, trace_root_causes, CausalEdge,
    CausalGraph, CausalNode, CausalQuery, CausalRelation, TraversalDirection, MAX_CAUSAL_HOPS,
};
use panyaforge::graphrag::graph_diff::{
    diff_bitemporal_knowledge_graph, diff_graph_snapshots, BrokenBridgeKind, DriftSeverity,
    GraphDiffOptions, GraphSnapshot, SnapshotEdge, SnapshotNode,
};
use std::collections::{BTreeMap, BTreeSet};

fn make_causal_edge(
    from: &str,
    to: &str,
    relation: CausalRelation,
    confidence: f64,
    scope: &str,
) -> CausalEdge {
    CausalEdge {
        from: from.to_string(),
        to: to.to_string(),
        relation,
        confidence,
        valid_from: None,
        valid_until: None,
        scope: scope.to_string(),
        evidence_id: None,
    }
}

fn with_validity(
    mut edge: CausalEdge,
    valid_from: Option<&str>,
    valid_until: Option<&str>,
    evidence_id: Option<&str>,
) -> CausalEdge {
    edge.valid_from = valid_from.map(ToString::to_string);
    edge.valid_until = valid_until.map(ToString::to_string);
    edge.evidence_id = evidence_id.map(ToString::to_string);
    edge
}

fn make_kg_entity(id: &str, name: &str, ns: &str, first_seen: &str, last_seen: &str) -> GraphEntity {
    GraphEntity {
        id: id.to_string(),
        name: name.to_string(),
        canonical_key: format!("concept:{}", name.to_ascii_lowercase()),
        entity_type: EntityType::Concept,
        aliases: Vec::new(),
        description: format!("{name} component"),
        namespaces: vec![ns.to_string()],
        source_doc_ids: vec!["doc-1".to_string()],
        source_chunk_ids: vec!["chunk-1".to_string()],
        mention_count: 3,
        degree: 1,
        pagerank: 0.2,
        community_id: Some(0),
        first_seen: first_seen.to_string(),
        last_seen: last_seen.to_string(),
    }
}

fn make_kg_edge(
    id: &str,
    src: &str,
    dst: &str,
    rel: &str,
    weight: f64,
    evidence: &str,
    first_seen: &str,
) -> GraphEdge {
    GraphEdge {
        id: id.to_string(),
        source_id: src.to_string(),
        target_id: dst.to_string(),
        relation: rel.to_string(),
        weight,
        evidence: vec![evidence.to_string()],
        source_chunk_ids: vec![format!("chunk-{id}")],
        first_seen: first_seen.to_string(),
        last_seen: first_seen.to_string(),
    }
}

// ============================================================================
// Phase 67 Tests: Causal & Dependency Multi-Hop Path Reasoner
// ============================================================================

#[test]
fn phase67_multi_hop_all_relation_types_and_bilingual_output() {
    let mut graph = CausalGraph::new();
    let relations = [
        ("N0", "N1", CausalRelation::CausedBy),
        ("N1", "N2", CausalRelation::DependsOn),
        ("N2", "N3", CausalRelation::Blocks),
        ("N3", "N4", CausalRelation::Supersedes),
        ("N4", "N5", CausalRelation::Fixes),
        ("N5", "N6", CausalRelation::Mitigates),
        ("N6", "N7", CausalRelation::Impacts),
    ];

    for (u, v, rel) in relations {
        let ev = format!("ev-{u}-{v}");
        graph
            .add_edge(with_validity(
                make_causal_edge(u, v, rel, 0.95, "core"),
                Some("2026-01-01T00:00:00Z"),
                None,
                Some(&ev),
            ))
            .unwrap();
    }

    let mut req = CausalQuery::between("N0", "N7");
    req.max_hops = 7;
    req.hop_decay = 0.9;

    let res = find_causal_paths(&graph, &req).unwrap();
    assert_eq!(res.chains.len(), 1);
    let chain = &res.chains[0];
    assert_eq!(chain.hops, 7);
    assert_eq!(
        chain.path_display_en,
        "N0 --[caused_by]--> N1 --[depends_on]--> N2 --[blocks]--> N3 --[supersedes]--> N4 --[fixes]--> N5 --[mitigates]--> N6 --[impacts]--> N7"
    );
    assert!(chain.path_display_th.contains("--[เกิดจาก]-->"));
    assert!(chain.path_display_th.contains("--[ขึ้นอยู่กับ]-->"));
    assert!(chain.path_display_th.contains("--[บล็อก]-->"));
    assert!(chain.path_display_th.contains("--[แทนที่]-->"));
    assert!(chain.path_display_th.contains("--[แก้ไข]-->"));
    assert!(chain.path_display_th.contains("--[บรรเทา]-->"));
    assert!(chain.path_display_th.contains("--[ส่งผลกระทบต่อ]-->"));

    let expected_conf = (0.95_f64 * 0.9_f64).powi(7);
    assert!((chain.confidence - expected_conf).abs() < 1e-12);

    let formatted = format_chain_bilingual(chain).unwrap();
    assert!(formatted.contains("- EN:"));
    assert!(formatted.contains("- TH:"));
    assert!(res.summary_en.contains("Found 1"));
    assert!(res.summary_th.contains("พบ 1 เส้นทาง"));
}

#[test]
fn phase67_cycle_immunity_and_diamond_dag_all_simple_paths() {
    let mut graph = CausalGraph::new();
    // Diamond: A -> B -> D (strong) and A -> C -> D (weaker)
    // Plus cycles: D -> A, B -> A, C -> C
    let edges = vec![
        make_causal_edge("A", "B", CausalRelation::Impacts, 0.95, "ops"),
        make_causal_edge("B", "D", CausalRelation::Blocks, 0.90, "ops"),
        make_causal_edge("A", "C", CausalRelation::Impacts, 0.70, "ops"),
        make_causal_edge("C", "D", CausalRelation::Blocks, 0.65, "ops"),
        // Cycles back to ancestors & self-loop
        make_causal_edge("D", "A", CausalRelation::CausedBy, 0.99, "ops"),
        make_causal_edge("B", "A", CausalRelation::CausedBy, 0.99, "ops"),
        make_causal_edge("C", "C", CausalRelation::Blocks, 0.99, "ops"),
    ];
    for e in edges {
        graph.add_edge(e).unwrap();
    }

    let mut req = CausalQuery::between("A", "D");
    req.max_hops = MAX_CAUSAL_HOPS;
    req.hop_decay = 0.85;

    let res = find_causal_paths(&graph, &req).unwrap();
    assert_eq!(res.chains.len(), 2, "must enumerate both simple paths in diamond DAG");
    assert!(res.cycles_avoided >= 2, "must avoid revisiting A and C");

    // Higher-confidence path A->B->D must rank first.
    assert_eq!(res.chains[0].node_ids, vec!["A", "B", "D"]);
    assert_eq!(res.chains[1].node_ids, vec!["A", "C", "D"]);
    assert!(res.chains[0].confidence > res.chains[1].confidence);

    // Verify no chain contains duplicate nodes.
    for chain in &res.chains {
        let unique: BTreeSet<&String> = chain.node_ids.iter().collect();
        assert_eq!(unique.len(), chain.node_ids.len());
    }
}

#[test]
fn phase67_confidence_attenuation_ranks_shorter_stronger_paths_and_prunes_min_conf() {
    let graph = CausalGraph::from_edges(vec![
        // Direct 1-hop path: 0.80 * 0.85 = 0.68
        make_causal_edge("Root", "Goal", CausalRelation::Impacts, 0.80, "eng"),
        // 2-hop strong path: (0.95 * 0.85) * (0.95 * 0.85) = 0.65205625
        make_causal_edge("Root", "Mid1", CausalRelation::Impacts, 0.95, "eng"),
        make_causal_edge("Mid1", "Goal", CausalRelation::Impacts, 0.95, "eng"),
        // 3-hop weak path: (0.50 * 0.85)^3 = 0.076765625
        make_causal_edge("Root", "W1", CausalRelation::Impacts, 0.50, "eng"),
        make_causal_edge("W1", "W2", CausalRelation::Impacts, 0.50, "eng"),
        make_causal_edge("W2", "Goal", CausalRelation::Impacts, 0.50, "eng"),
    ])
    .unwrap();

    let mut req = CausalQuery::between("Root", "Goal");
    req.hop_decay = 0.85;
    req.max_hops = 4;
    let res = find_causal_paths(&graph, &req).unwrap();
    assert_eq!(res.chains.len(), 3);
    assert_eq!(res.chains[0].hops, 1);
    assert_eq!(res.chains[1].hops, 2);
    assert_eq!(res.chains[2].hops, 3);
    assert!(res.chains[0].confidence > res.chains[1].confidence);
    assert!(res.chains[1].confidence > res.chains[2].confidence);

    // Pruning via min_confidence = 0.50 drops the weak 3-hop chain.
    req.min_confidence = 0.50;
    let pruned = find_causal_paths(&graph, &req).unwrap();
    assert_eq!(pruned.chains.len(), 2);
    assert!(pruned.chains.iter().all(|c| c.confidence >= 0.50));
}

#[test]
fn phase67_temporal_as_of_filtering_respects_valid_intervals() {
    let graph = CausalGraph::from_edges(vec![
        // Legacy dependency valid Jan 1 .. Mar 1 (exclusive)
        with_validity(
            make_causal_edge("API", "LegacyCache", CausalRelation::DependsOn, 0.9, "infra"),
            Some("2026-01-01T00:00:00Z"),
            Some("2026-03-01T00:00:00Z"),
            Some("ev-jan"),
        ),
        // Migrated dependency valid from Mar 1 onward
        with_validity(
            make_causal_edge("API", "NewValkey", CausalRelation::DependsOn, 0.95, "infra"),
            Some("2026-03-01T00:00:00Z"),
            None,
            Some("ev-mar"),
        ),
        // Downstream failure linked to LegacyCache
        with_validity(
            make_causal_edge(
                "LegacyCache",
                "TimeoutSpike",
                CausalRelation::Impacts,
                0.85,
                "infra",
            ),
            Some("2026-01-15T00:00:00Z"),
            Some("2026-03-01T00:00:00Z"),
            Some("ev-spike"),
        ),
    ])
    .unwrap();

    // As of Feb 15: LegacyCache -> TimeoutSpike active; NewValkey not yet valid.
    let feb = trace_blast_radius(&graph, "API", 4, Some("2026-02-15"), None).unwrap();
    assert!(feb.reached_nodes.contains(&"LegacyCache".to_string()));
    assert!(feb.reached_nodes.contains(&"TimeoutSpike".to_string()));
    assert!(!feb.reached_nodes.contains(&"NewValkey".to_string()));

    // As of Mar 1 exact boundary: LegacyCache expired (half-open), NewValkey active.
    let mar = trace_blast_radius(&graph, "API", 4, Some("2026-03-01T00:00:00Z"), None).unwrap();
    assert!(mar.reached_nodes.contains(&"NewValkey".to_string()));
    assert!(!mar.reached_nodes.contains(&"LegacyCache".to_string()));
    assert!(!mar.reached_nodes.contains(&"TimeoutSpike".to_string()));

    // Invalid timestamp returns descriptive error.
    let bad = trace_blast_radius(&graph, "API", 4, Some("not-a-date"), None);
    assert!(bad.is_err());
}

#[test]
fn phase67_forward_blast_radius_vs_backward_root_cause_traversal() {
    let graph = CausalGraph::from_edges(vec![
        make_causal_edge("ConfigBug", "AuthOutage", CausalRelation::Impacts, 0.9, "sre"),
        make_causal_edge("AuthOutage", "CheckoutFail", CausalRelation::Blocks, 0.9, "sre"),
        make_causal_edge("AuthOutage", "LoginFail", CausalRelation::Blocks, 0.85, "sre"),
        make_causal_edge("DbLock", "CheckoutFail", CausalRelation::Impacts, 0.8, "sre"),
    ])
    .unwrap();

    // Forward blast-radius from ConfigBug reaches AuthOutage, CheckoutFail, LoginFail.
    let blast = trace_blast_radius(&graph, "ConfigBug", 4, None, None).unwrap();
    assert_eq!(blast.direction, TraversalDirection::Forward);
    assert_eq!(
        blast.reached_nodes,
        vec!["AuthOutage", "CheckoutFail", "LoginFail"]
    );
    assert_eq!(blast.terminal_nodes, vec!["CheckoutFail", "LoginFail"]);

    // Backward root-cause from CheckoutFail walks upstream to ConfigBug and DbLock.
    let roots = trace_root_causes(&graph, "CheckoutFail", 4, None, None).unwrap();
    assert_eq!(roots.direction, TraversalDirection::Backward);
    assert!(roots.reached_nodes.contains(&"AuthOutage".to_string()));
    assert!(roots.reached_nodes.contains(&"ConfigBug".to_string()));
    assert!(roots.reached_nodes.contains(&"DbLock".to_string()));
    assert_eq!(roots.terminal_nodes, vec!["ConfigBug", "DbLock"]);
    assert!(roots.chains.iter().any(|c| c.path_display_en.contains("<--[blocks]--")));
}

#[test]
fn phase67_lift_from_knowledge_graph_and_deterministic_edge_order() {
    let kg = KnowledgeGraphSnapshot {
        version: 1,
        built_at: "2026-03-01T00:00:00Z".to_string(),
        entities: vec![
            make_kg_entity("e-app", "PanyaApp", "prod", "2026-01-01T00:00:00Z", "2026-03-01T00:00:00Z"),
            make_kg_entity("e-pg", "Postgres", "prod", "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z"),
            make_kg_entity("e-qdrant", "Qdrant", "prod", "2026-02-15T00:00:00Z", "2026-03-01T00:00:00Z"),
        ],
        edges: vec![
            make_kg_edge(
                "ed-1",
                "e-app",
                "e-pg",
                "DEPENDS_ON",
                2.0,
                "PanyaApp depends on Postgres",
                "2026-01-01T00:00:00Z",
            ),
            make_kg_edge(
                "ed-2",
                "e-app",
                "e-qdrant",
                "MIGRATED_TO",
                2.5,
                "PanyaApp replaced Postgres and migrated to Qdrant",
                "2026-02-15T00:00:00Z",
            ),
        ],
        claims: Vec::new(),
        communities: Vec::new(),
    };

    let lifted = CausalGraph::from_knowledge_graph(&kg);
    let jan = trace_blast_radius(&lifted, "e-app", 3, Some("2026-01-15"), None).unwrap();
    assert_eq!(jan.reached_nodes, vec!["e-pg"]);
    let mar = trace_blast_radius(&lifted, "e-app", 3, Some("2026-03-01"), None).unwrap();
    assert_eq!(mar.reached_nodes, vec!["e-qdrant"]);

    // Determinism across reversed edge insertion orders.
    let edges_fwd = vec![
        with_validity(
            make_causal_edge("X", "Y1", CausalRelation::Impacts, 0.8, "s"),
            None,
            None,
            Some("e1"),
        ),
        with_validity(
            make_causal_edge("X", "Y2", CausalRelation::Impacts, 0.8, "s"),
            None,
            None,
            Some("e2"),
        ),
        with_validity(
            make_causal_edge("Y1", "Z", CausalRelation::Blocks, 0.8, "s"),
            None,
            None,
            Some("e3"),
        ),
        with_validity(
            make_causal_edge("Y2", "Z", CausalRelation::Blocks, 0.8, "s"),
            None,
            None,
            Some("e4"),
        ),
    ];
    let mut edges_rev = edges_fwd.clone();
    edges_rev.reverse();

    let g1 = CausalGraph::from_edges(edges_fwd).unwrap();
    let g2 = CausalGraph::from_edges(edges_rev).unwrap();
    let r1 = find_causal_paths(&g1, &CausalQuery::between("X", "Z")).unwrap();
    let r2 = find_causal_paths(&g2, &CausalQuery::between("X", "Z")).unwrap();
    assert_eq!(
        serde_json::to_string(&r1).unwrap(),
        serde_json::to_string(&r2).unwrap()
    );
}

#[test]
fn phase67_scope_isolation_and_secret_redaction() {
    let mut graph = CausalGraph::new();
    graph
        .add_node(CausalNode::new(
            "pub-root",
            concat!("Gateway Bearer ", "abcdefghij0123456789._~+/-"),
            "service",
            "public",
        ))
        .unwrap();
    graph
        .add_node(CausalNode::new("pub-leaf", "PublicUI", "service", "public"))
        .unwrap();
    graph
        .add_node(CausalNode::new("priv-vault", "SecretVault", "db", "vault"))
        .unwrap();
    graph
        .add_edge(with_validity(
            make_causal_edge("pub-root", "pub-leaf", CausalRelation::Impacts, 0.9, "public"),
            None,
            None,
            Some(concat!("tok=sk-", "proj-abcdefghijklmnopqrstuvwxyz123456")),
        ))
        .unwrap();
    graph
        .add_edge(make_causal_edge(
            "pub-root",
            "priv-vault",
            CausalRelation::DependsOn,
            0.9,
            "public", // cross-scope edge targeting a "vault" node
        ))
        .unwrap();

    // Forbidden requested_scope fails closed.
    let forbidden_req = CausalQuery {
        source: "pub-root".to_string(),
        requested_scope: Some("vault".to_string()),
        allowed_scopes: Some(vec!["public".to_string()]),
        ..CausalQuery::default()
    };
    assert!(find_causal_paths(&graph, &forbidden_req).is_err());

    // Empty allowed_scopes fails closed.
    let empty_req = CausalQuery {
        source: "pub-root".to_string(),
        allowed_scopes: Some(Vec::new()),
        ..CausalQuery::default()
    };
    assert!(find_causal_paths(&graph, &empty_req).is_err());

    // Guest with ["public"] sees only pub-leaf, never priv-vault, and all secrets are redacted.
    let guest_req = CausalQuery {
        source: "pub-root".to_string(),
        allowed_scopes: Some(vec!["PUBLIC".to_string()]), // case-insensitive match
        ..CausalQuery::default()
    };
    let res = find_causal_paths(&graph, &guest_req).unwrap();
    assert_eq!(res.chains.len(), 1);
    assert_eq!(res.reached_nodes, vec!["pub-leaf"]);
    assert!(res.redactions_applied >= 2);

    let json = serde_json::to_string(&res).unwrap();
    assert!(!json.contains("priv-vault"));
    assert!(!json.contains("SecretVault"));
    assert!(!json.contains("abcdefghij0123456789"));
    assert!(!json.contains("abcdefghijklmnopqrstuvwxyz123456"));
    assert!(json.contains("[REDACTED]"));
}

// ============================================================================
// Phase 68 Tests: Temporal Graph Diff & Structural Drift Detector
// ============================================================================

#[test]
fn phase68_added_removed_modified_nodes_and_weight_drifted_edges() {
    let mut before = GraphSnapshot::new("2026-01-01T00:00:00Z", "team-a");
    let mut n_alpha = SnapshotNode::new("alpha", "Alpha v1", "service", "team-a");
    n_alpha.weight = 2.0;
    n_alpha.confidence = 0.9;
    n_alpha
        .properties
        .insert("tier".to_string(), "bronze".to_string());
    before.add_node(n_alpha);
    before.add_node(SnapshotNode::new("beta", "Beta", "service", "team-a"));
    before.add_node(SnapshotNode::new("gamma", "Gamma", "service", "team-a"));
    before.add_edge(SnapshotEdge::new("alpha", "beta", "depends_on", 1.0, "team-a"));
    before.add_edge(SnapshotEdge::new("beta", "gamma", "uses", 1.5, "team-a"));

    let mut after = GraphSnapshot::new("2026-02-01T00:00:00Z", "team-a");
    let mut n_alpha_v2 = SnapshotNode::new("alpha", "Alpha v2", "service", "team-a");
    n_alpha_v2.weight = 3.5;
    n_alpha_v2.confidence = 0.95;
    n_alpha_v2
        .properties
        .insert("tier".to_string(), "gold".to_string());
    after.add_node(n_alpha_v2);
    after.add_node(SnapshotNode::new("beta", "Beta", "service", "team-a"));
    after.add_node(SnapshotNode::new("delta", "Delta", "service", "team-a"));
    // alpha -> beta drifted from 1.0 to 2.2 (+1.2)
    after.add_edge(SnapshotEdge::new("alpha", "beta", "depends_on", 2.2, "team-a"));
    // beta -> gamma removed, alpha -> delta added
    after.add_edge(SnapshotEdge::new("alpha", "delta", "impacts", 1.0, "team-a"));

    let report = diff_graph_snapshots(&before, &after, &GraphDiffOptions::default()).unwrap();
    assert_eq!(report.added_nodes.len(), 1);
    assert_eq!(report.added_nodes[0].id, "delta");
    assert_eq!(report.removed_nodes.len(), 1);
    assert_eq!(report.removed_nodes[0].id, "gamma");
    assert_eq!(report.modified_nodes.len(), 1);
    assert_eq!(report.modified_nodes[0].node_id, "alpha");
    assert!(report.modified_nodes[0]
        .changed_fields
        .contains(&"label".to_string()));
    assert!(report.modified_nodes[0]
        .changed_fields
        .contains(&"weight".to_string()));
    assert!(report.modified_nodes[0]
        .changed_fields
        .contains(&"properties".to_string()));

    assert_eq!(report.added_edges.len(), 1);
    assert_eq!(report.removed_edges.len(), 1);
    assert_eq!(report.weight_drifted_edges.len(), 1);
    assert!((report.weight_drifted_edges[0].delta - 1.2).abs() < 1e-9);
    assert!((report.weight_drifted_edges[0].relative_delta - 1.2).abs() < 1e-9);
    assert!(report.structural_drift_score > 0.0 && report.structural_drift_score <= 1.0);
    assert_ne!(report.drift_severity, DriftSeverity::Stable);
}

#[test]
fn phase68_emergent_hubs_broken_bridges_and_non_bridge_cycle_edge() {
    // Before: two clusters {L1, L2} and {R1, R2} linked by bridge edge L2 -> R1,
    // plus an articulation node HubX linking {C1, C2, C3},
    // plus a triangle {T1, T2, T3} where removing one edge does NOT disconnect T1 & T2.
    let mut before = GraphSnapshot::new("2026-01-01T00:00:00Z", "arch");
    for id in ["L1", "L2", "R1", "R2", "HubX", "C1", "C2", "C3", "T1", "T2", "T3", "SuperHub"] {
        before.add_node(SnapshotNode::new(id, id, "node", "arch"));
    }
    before.add_edge(SnapshotEdge::new("L1", "L2", "links", 1.0, "arch"));
    before.add_edge(SnapshotEdge::new("L2", "R1", "bridges", 1.0, "arch")); // cut bridge
    before.add_edge(SnapshotEdge::new("R1", "R2", "links", 1.0, "arch"));

    before.add_edge(SnapshotEdge::new("HubX", "C1", "links", 1.0, "arch"));
    before.add_edge(SnapshotEdge::new("HubX", "C2", "links", 1.0, "arch"));
    before.add_edge(SnapshotEdge::new("HubX", "C3", "links", 1.0, "arch"));

    before.add_edge(SnapshotEdge::new("T1", "T2", "links", 1.0, "arch"));
    before.add_edge(SnapshotEdge::new("T2", "T3", "links", 1.0, "arch"));
    before.add_edge(SnapshotEdge::new("T3", "T1", "links", 1.0, "arch"));

    let mut after = GraphSnapshot::new("2026-02-01T00:00:00Z", "arch");
    for id in [
        "L1", "L2", "R1", "R2", "C1", "C2", "C3", "T1", "T2", "T3", "SuperHub", "N1", "N2", "N3",
        "N4",
    ] {
        after.add_node(SnapshotNode::new(id, id, "node", "arch"));
    }
    // Bridge L2 -> R1 removed -> {L1,L2} disconnected from {R1,R2}
    after.add_edge(SnapshotEdge::new("L1", "L2", "links", 1.0, "arch"));
    after.add_edge(SnapshotEdge::new("R1", "R2", "links", 1.0, "arch"));

    // HubX removed -> C1, C2, C3 fragmented into 3 components (+2 component increase)

    // Triangle edge T1 -> T2 removed, but T1-T3-T2 still connects T1 and T2 -> NOT a broken bridge!
    after.add_edge(SnapshotEdge::new("T2", "T3", "links", 1.0, "arch"));
    after.add_edge(SnapshotEdge::new("T3", "T1", "links", 1.0, "arch"));

    // SuperHub explodes from degree 0 to degree 4 -> #1 emergent hub!
    for nbr in ["N1", "N2", "N3", "N4"] {
        after.add_edge(SnapshotEdge::new("SuperHub", nbr, "orchestrates", 1.0, "arch"));
    }

    let report = diff_graph_snapshots(&before, &after, &GraphDiffOptions::default()).unwrap();

    // SuperHub is top emergent hub with delta +4.
    assert!(!report.emergent_hubs.is_empty());
    assert_eq!(report.emergent_hubs[0].node_id, "SuperHub");
    assert_eq!(report.emergent_hubs[0].before_degree, 0);
    assert_eq!(report.emergent_hubs[0].after_degree, 4);
    assert_eq!(report.emergent_hubs[0].degree_delta, 4);

    // Broken bridges contain BOTH removed articulation node HubX (+2) and removed bridge edge L2->R1 (+1),
    // and MUST NOT contain triangle edge T1->T2.
    assert_eq!(report.broken_bridges.len(), 2);
    assert_eq!(
        report.broken_bridges[0].kind,
        BrokenBridgeKind::RemovedArticulationNode
    );
    assert_eq!(report.broken_bridges[0].node_id.as_deref(), Some("HubX"));
    assert_eq!(report.broken_bridges[0].component_increase, 2);
    assert_eq!(
        report.broken_bridges[0].fragmented_neighbors,
        vec!["C1", "C2", "C3"]
    );

    assert_eq!(report.broken_bridges[1].kind, BrokenBridgeKind::RemovedEdge);
    assert_eq!(report.broken_bridges[1].from.as_deref(), Some("L2"));
    assert_eq!(report.broken_bridges[1].to.as_deref(), Some("R1"));
    assert!(report.broken_bridges[1].was_articulation_bridge);
    assert!(report.broken_bridges[1].endpoints_disconnected_after);

    assert!(report
        .broken_bridges
        .iter()
        .all(|b| !(b.from.as_deref() == Some("T1") && b.to.as_deref() == Some("T2"))));
}

#[test]
fn phase68_knowledge_decay_hotspots_detection() {
    let mut before = GraphSnapshot::new("2026-01-01T00:00:00Z", "kb");
    let mut stale = SnapshotNode::new("stale-doc", "OldSpec", "doc", "kb");
    stale.weight = 4.0;
    stale.confidence = 0.95;
    before.add_node(stale);

    let mut healthy = SnapshotNode::new("healthy-doc", "CoreSpec", "doc", "kb");
    healthy.weight = 2.0;
    healthy.confidence = 0.85;
    before.add_node(healthy);

    for i in 1..=4 {
        let id = format!("ref-{i}");
        before.add_node(SnapshotNode::new(&id, &id, "ref", "kb"));
        before.add_edge(SnapshotEdge::new("stale-doc", &id, "cites", 2.0, "kb"));
    }
    before.add_edge(SnapshotEdge::new("healthy-doc", "ref-1", "cites", 2.0, "kb"));

    let mut after = GraphSnapshot::new("2026-06-01T00:00:00Z", "kb");
    let mut stale_after = SnapshotNode::new("stale-doc", "OldSpec", "doc", "kb");
    stale_after.weight = 1.0; // -75% weight
    stale_after.confidence = 0.35; // -63% confidence
    after.add_node(stale_after);

    let mut healthy_after = SnapshotNode::new("healthy-doc", "CoreSpec", "doc", "kb");
    healthy_after.weight = 3.0; // grew
    healthy_after.confidence = 0.98; // grew
    after.add_node(healthy_after);

    for i in 1..=4 {
        let id = format!("ref-{i}");
        after.add_node(SnapshotNode::new(&id, &id, "ref", "kb"));
    }
    // stale-doc lost 3 of 4 edges, and its 1 surviving edge decayed from 2.0 -> 0.4
    after.add_edge(SnapshotEdge::new("stale-doc", "ref-1", "cites", 0.4, "kb"));
    // healthy-doc gained strength
    after.add_edge(SnapshotEdge::new("healthy-doc", "ref-1", "cites", 2.5, "kb"));
    after.add_edge(SnapshotEdge::new("healthy-doc", "ref-2", "cites", 2.0, "kb"));

    let report = diff_graph_snapshots(&before, &after, &GraphDiffOptions::default()).unwrap();
    assert!(!report.knowledge_decay_hotspots.is_empty());
    let top = &report.knowledge_decay_hotspots[0];
    assert_eq!(top.node_id, "stale-doc");
    assert_eq!(top.degree_loss, 3);
    assert_eq!(top.removed_incident_edges, 3);
    assert!((top.weight_drop - 3.0).abs() < 1e-9);
    assert!((top.confidence_drop - 0.60).abs() < 1e-9);
    assert!(top.decay_score > 0.6);
    assert!(top.reason_en.contains("degree -3"));
    assert!(top.reason_th.contains("เส้นเชื่อมลดลง 3"));
    assert!(report
        .knowledge_decay_hotspots
        .iter()
        .all(|h| h.node_id != "healthy-doc"));
}

#[test]
fn phase68_bitemporal_knowledge_graph_diff_between_two_as_of_timestamps() {
    let kg = KnowledgeGraphSnapshot {
        version: 1,
        built_at: "2026-03-01T00:00:00Z".to_string(),
        entities: vec![
            make_kg_entity("e-panya", "PanyaForge", "prod", "2026-01-01T00:00:00Z", "2026-03-01T00:00:00Z"),
            make_kg_entity("e-sqlite", "SQLite", "prod", "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z"),
            make_kg_entity("e-rustkv", "RustKV", "prod", "2026-02-15T00:00:00Z", "2026-03-01T00:00:00Z"),
            make_kg_entity("e-secret", "HiddenTenant", "secret", "2026-02-20T00:00:00Z", "2026-03-01T00:00:00Z"),
        ],
        edges: vec![
            make_kg_edge(
                "edge-old",
                "e-panya",
                "e-sqlite",
                "USES",
                2.0,
                "PanyaForge uses SQLite",
                "2026-01-01T00:00:00Z",
            ),
            make_kg_edge(
                "edge-new",
                "e-panya",
                "e-rustkv",
                "MIGRATED_TO",
                3.0,
                "PanyaForge replaced SQLite and migrated to RustKV",
                "2026-02-15T00:00:00Z",
            ),
            make_kg_edge(
                "edge-sec",
                "e-secret",
                "e-rustkv",
                "USES",
                2.0,
                "HiddenTenant uses RustKV",
                "2026-02-20T00:00:00Z",
            ),
        ],
        claims: Vec::new(),
        communities: Vec::new(),
    };

    // Reversed timestamps rejected.
    assert!(diff_bitemporal_knowledge_graph(
        &kg,
        "2026-03-01",
        "2026-01-15",
        &GraphDiffOptions::default()
    )
    .is_err());

    // Scoped guest for "prod" sees SQLite -> RustKV migration and zero "secret" data.
    let opts = GraphDiffOptions {
        allowed_scopes: Some(vec!["prod".to_string()]),
        ..GraphDiffOptions::default()
    };
    let report =
        diff_bitemporal_knowledge_graph(&kg, "2026-01-15", "2026-03-01", &opts).unwrap();
    assert_eq!(report.before_edge_count, 1);
    assert_eq!(report.after_edge_count, 1);
    assert!(report.added_nodes.iter().any(|n| n.id == "e-rustkv"));
    assert!(report
        .removed_edges
        .iter()
        .any(|e| e.from == "e-panya" && e.to == "e-sqlite"));
    assert!(report
        .added_edges
        .iter()
        .any(|e| e.from == "e-panya" && e.to == "e-rustkv"));
    let serialized = serde_json::to_string(&report).unwrap();
    assert!(!serialized.contains("e-secret"));
    assert!(!serialized.contains("HiddenTenant"));
}

#[test]
fn phase68_deterministic_output_and_comprehensive_secret_redaction() {
    let mut before_a = GraphSnapshot::new("2026-01-01T00:00:00Z", "ops");
    let mut before_b = GraphSnapshot::new("2026-01-01T00:00:00Z", "ops");

    let mut props = BTreeMap::new();
    props.insert(
        "dsn".to_string(),
        concat!("postgres", "://admin:TopSecret99!@db.internal:5432/app").to_string(),
    );

    let mut n1 = SnapshotNode::new(
        "n1",
        concat!("Node1 sk-", "live_AbCdEfGh12345678"),
        "svc",
        "ops",
    );
    n1.description = concat!("token=ghp", "_1234567890abcdefghijklmnopqrstuvwxyz").to_string();
    n1.properties = props;

    let n2 = SnapshotNode::new("n2", "Node2", "svc", "ops");
    let n3 = SnapshotNode::new("n3", "Node3", "svc", "ops");

    for snap in [&mut before_a, &mut before_b] {
        snap.add_node(n1.clone());
        snap.add_node(n2.clone());
        snap.add_node(n3.clone());
    }

    let mut e1 = SnapshotEdge::new("n1", "n2", "calls", 1.0, "ops");
    e1.evidence = vec![concat!("AWS_SECRET_ACCESS_KEY=", "wJalrXUtnFEMI/K7MDENG/bPxRfiCY").to_string()];
    let e2 = SnapshotEdge::new("n2", "n3", "calls", 1.0, "ops");

    // Opposite edge insertion orders must produce bit-identical JSON output.
    before_a.add_edge(e1.clone());
    before_a.add_edge(e2.clone());
    before_b.add_edge(e2);
    before_b.add_edge(e1);

    let mut after = GraphSnapshot::new("2026-02-01T00:00:00Z", "ops");
    after.add_node(n2);
    after.add_node(n3);

    let r_a = diff_graph_snapshots(&before_a, &after, &GraphDiffOptions::default()).unwrap();
    let r_b = diff_graph_snapshots(&before_b, &after, &GraphDiffOptions::default()).unwrap();

    let json_a = serde_json::to_string(&r_a).unwrap();
    let json_b = serde_json::to_string(&r_b).unwrap();
    assert_eq!(json_a, json_b, "diff output must be bit-identical across runs");
    assert!(r_a.redactions_applied >= 4);
    assert!(!json_a.contains("TopSecret99!"));
    assert!(!json_a.contains("AbCdEfGh12345678"));
    assert!(!json_a.contains("1234567890abcdefghijklmnopqrstuvwxyz"));
    assert!(!json_a.contains("wJalrXUtnFEMI"));
    assert!(json_a.contains("[REDACTED]"));
}
