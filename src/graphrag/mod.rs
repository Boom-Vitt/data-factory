//! Knowledge Graph & GraphRAG module facade.
//!
//! Coordinates knowledge graph construction from the Second Brain corpus,
//! community detection and summarization, local/global/hybrid (DRIFT) GraphRAG
//! retrieval, entity neighborhood and shortest-path traversal, and
//! Mermaid/GraphML exports.

pub mod causal_reasoner;
pub mod code_impact;
pub mod community;
pub mod concept_lineage;
pub mod entity_canonicalizer;
pub mod extractor;
pub mod graph;
pub mod graph_diff;
pub mod hippo;
pub mod lineage;
pub mod patch;
pub mod search;
pub mod symbol_graph;
pub mod temporal;

pub use code_impact::{
    build_code_impact_from_brain_docs, build_code_impact_from_dir, code_impact_path,
    compute_blast_radius, compute_repo_hotspots, find_orphan_symbols, load_code_impact,
    recommend_tests_for_changed_files, save_code_impact, trace_symbol_call_chain,
    BlastRadiusReport, CallChainReport, CodeEdge, CodeImpactIndex, CodeLanguage, CodeSymbol,
    DependencyCycle, FileHotspot, RecommendedTest, RepoHotspotsReport, TestSelectionReport,
};
pub use concept_lineage::{
    build_concept_lineage_graph_scoped, find_falsified_dead_ends_scoped,
    format_dead_end_warnings_block, ConceptLineageEdge, ConceptLineageGraph, ConceptLineageNode,
};
pub use hippo::{
    apply_homeostatic_decay, apply_plasticity_signals, attach_multiresolution_overlay,
    build_and_save_hippo_dual_graph, build_community_supernodes, build_hippo_dual_graph,
    canonical_synaptic_edge_key, classify_hippo_query_intent, compute_hub_inhibition_map,
    compute_plasticity_stats_scoped, extract_feedback_plasticity_signals,
    extract_verification_plasticity_signals, filter_dual_graph_as_of,
    filter_hippo_dual_graph_by_scopes, filter_recognition_memory, format_conductance_trace,
    format_hippo_trace, format_multiresolution_trace, format_plasticity_trace,
    get_plasticity_stats_scoped, hippo_dual_graph_path, hippo_dual_graph_stats_scoped,
    load_hippo_dual_graph, load_or_build_hippo_dual_graph_scoped,
    load_or_build_hippo_dual_graph_with_persist, load_synaptic_store,
    normalize_plasticity_namespace, orthogonalize_ranked_hits, parse_as_of_timestamp,
    patch_hippo_dual_graph_for_docs, predict_latent_bridges, predict_links_for_phrase,
    predict_links_scoped, propose_analogical_idea_bridges, propose_analogical_idea_bridges_scoped,
    purge_synaptic_edges_for_passages, query_hippo_conductance_scoped,
    query_hippo_dual_graph, query_hippo_multiresolution, query_hippo_multiresolution_scoped,
    query_hippo_multiresolution_with_plasticity, query_hippo_scoped, query_hippo_with_conductance,
    query_hippo_with_conductance_and_plasticity, reset_synaptic_store, run_dual_seeded_ppr,
    run_dual_seeded_ppr_with_edge_weight, save_hippo_dual_graph, save_synaptic_store,
    score_passages_for_query, score_triples_for_query, synaptic_edge_multiplier,
    synaptic_weights_path, train_plasticity_from_store, verify_overlay_scope_isolation,
    AnalogicalBridgeConfig, AnalogicalBridgeRequest, AnalogicalBridgeResponse,
    AnalogicalIdeaBridge, CommunitySupernode, ConductanceProfile, ConductanceQueryRequest,
    ConductanceQueryResponse, GraphEvidencePath, GraphEvidenceStep,
    HippoAdjEntry, HippoAdjacency, HippoContainmentEdge, HippoDualGraph, HippoDualGraphStats,
    HippoEdgeKind, HippoNodeKind, HippoPassageNode, HippoPatchReport, HippoPhraseNode,
    HippoPprConfig, HippoPprResult, HippoQueryIntent, HippoQueryRequest, HippoQueryResponse,
    HippoRetrievalHit, HippoRetrievalMode, HippoSynonymBridge, HippoSynonymEdge, HippoTriple,
    InhibitedHubPhrase, LatentBridgeEdge, LinkPredictionQueryRequest, LinkPredictionResponse,
    MultiResolutionOverlay, PatternCompletionConfig, PatternSeparationConfig,
    PatternSeparationReport, PlasticityConfig, PlasticityDirection, PlasticitySignal,
    PlasticityTrainRequest, PlasticityUpdateSummary, RecognitionResult, ScoredHippoTriple,
    SupernodeConfig, SynapticEdgeRecord, SynapticPlasticityStats, SynapticWeightStore,
    MAX_SYNAPTIC_EDGES, MAX_SYNAPTIC_MULTIPLIER, MAX_SYNAPTIC_STORE_BYTES,
    MIN_SYNAPTIC_MULTIPLIER, NEUTRAL_SYNAPTIC_MULTIPLIER, SYNAPTIC_WEIGHT_STORE_VERSION,
};
pub use lineage::{
    build_decision_timeline_scoped, explain_why_scoped, DecisionRecord, LineageLink,
    LineageNodeKind, WhyExplanation,
};
pub use patch::{patch_graph_for_changed_docs, patch_graph_snapshot, GraphPatchReport};
pub use temporal::{
    analyze_bitemporal_graph, detect_contradictions, diff_beliefs_between,
    filter_snapshot_as_of, BeliefContradiction, BiTemporalAnalysis, FactStatus,
    TemporalDiffReport, TemporalFact,
};

use crate::brain::ingest::{load_chunks, load_documents};
use crate::brain::types::{
    EntityType, GraphBuildReport, GraphCommunity, GraphEdge, GraphEntity, GraphPathResult,
    GraphQueryRequest, GraphQueryResponse, KnowledgeGraphSnapshot,
};
use crate::config::StorePaths;
use anyhow::Result;
use std::time::Instant;

const DEFAULT_COMMUNITY_ITERATIONS: usize = 20;
const DEFAULT_NEIGHBOR_SEED_LIMIT: usize = 5;

fn build_graph_with_persist(
    paths: &StorePaths,
    persist: bool,
) -> Result<(KnowledgeGraphSnapshot, GraphBuildReport)> {
    let started = Instant::now();
    if persist {
        paths.ensure_dirs()?;
    }

    let docs = load_documents(paths)?;
    let chunks = load_chunks(paths)?;
    let mut snapshot = graph::build_graph_snapshot(&docs, &chunks);
    community::build_hierarchical_communities(&mut snapshot, DEFAULT_COMMUNITY_ITERATIONS);
    if persist {
        graph::save_graph(paths, &snapshot)?;
        if hippo::hippo_dual_graph_path(paths).exists() {
            hippo::build_and_save_hippo_dual_graph(paths)?;
        }
    }

    let report = GraphBuildReport {
        entities_count: snapshot.entities.len(),
        edges_count: snapshot.edges.len(),
        claims_count: snapshot.claims.len(),
        communities_count: snapshot.communities.len(),
        docs_processed: docs.len(),
        chunks_processed: chunks.len(),
        built_at: snapshot.built_at.clone(),
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    };

    Ok((snapshot, report))
}

fn build_and_save_graph(paths: &StorePaths) -> Result<(KnowledgeGraphSnapshot, GraphBuildReport)> {
    build_graph_with_persist(paths, true)
}

fn normalize_graph_mode(mode: &str) -> &'static str {
    match mode.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "local" | "graph_local" => "local",
        "global" | "graph_global" => "global",
        // "hybrid", "drift", "graph_hybrid", and any unrecognized fallback default to hybrid.
        _ => "hybrid",
    }
}

/// Builds the knowledge graph from ingested Second Brain documents and chunks,
/// detects and summarizes hierarchical communities (Level-0 fine clusters and
/// Level-1 macro super-communities when `>= 4` connected clusters exist),
/// persists the snapshot atomically, and returns a build report.
pub fn build_graph_from_brain(paths: &StorePaths) -> Result<GraphBuildReport> {
    build_and_save_graph(paths).map(|(_, report)| report)
}

/// Incrementally patches the persisted knowledge graph for modified or removed
/// Second Brain documents without rebuilding untouched documents.
pub fn patch_graph_incremental(
    paths: &StorePaths,
    changed_doc_ids: &[String],
    removed_doc_ids: &[String],
) -> Result<GraphPatchReport> {
    patch::patch_graph_for_changed_docs(paths, changed_doc_ids, removed_doc_ids)
}

/// Loads the persisted knowledge graph snapshot if present, or builds a fresh
/// snapshot from the Second Brain corpus when none exists yet. Persists the
/// built snapshot to `graph/graph.json` only when `persist` is `true`.
pub fn load_or_build_graph_with_persist(
    paths: &StorePaths,
    persist: bool,
) -> Result<KnowledgeGraphSnapshot> {
    if let Some(snapshot) = graph::load_graph(paths)? {
        return Ok(snapshot);
    }
    build_graph_with_persist(paths, persist).map(|(snapshot, _)| snapshot)
}

/// Loads the persisted knowledge graph snapshot if present, or builds a fresh
/// snapshot strictly in memory without writing `graph/graph.json`.
pub fn load_or_build_graph_read_only(paths: &StorePaths) -> Result<KnowledgeGraphSnapshot> {
    load_or_build_graph_with_persist(paths, false)
}

/// Loads the persisted knowledge graph snapshot if present, or builds and saves
/// a fresh snapshot from the Second Brain corpus when none exists yet.
pub fn load_or_build_graph(paths: &StorePaths) -> Result<KnowledgeGraphSnapshot> {
    load_or_build_graph_with_persist(paths, true)
}

/// Executes a GraphRAG query against the knowledge graph, dispatching across
/// `"local"`, `"global"`, and `"hybrid"` / `"drift"` retrieval modes.
pub fn query_graphrag(paths: &StorePaths, req: &GraphQueryRequest) -> Result<GraphQueryResponse> {
    let snapshot = load_or_build_graph(paths)?;
    let chunks = load_chunks(paths)?;
    let response = match normalize_graph_mode(&req.mode) {
        "local" => search::query_graph_local(&snapshot, &chunks, req),
        "global" => search::query_graph_global(&snapshot, &chunks, req),
        _ => search::query_graph_hybrid(paths, &snapshot, &chunks, req),
    };
    Ok(response)
}

/// Resolves entities matching `entity_query` and extracts their k-hop
/// neighborhood subgraph capped at `max_nodes`.
pub fn get_entity_neighbors(
    paths: &StorePaths,
    entity_query: &str,
    max_hops: usize,
    max_nodes: usize,
) -> Result<(Vec<GraphEntity>, Vec<GraphEdge>)> {
    if entity_query.trim().is_empty() || max_nodes == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let snapshot = load_or_build_graph(paths)?;
    let seed_limit = max_nodes.clamp(1, DEFAULT_NEIGHBOR_SEED_LIMIT);
    let seed_ids = graph::resolve_entity_ids(&snapshot, entity_query, seed_limit);
    if seed_ids.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    Ok(graph::extract_khop_subgraph(
        &snapshot, &seed_ids, max_hops, max_nodes,
    ))
}

/// Finds the shortest undirected path (up to `max_hops`) between entities
/// matching `from` and `to`.
pub fn find_entity_path(
    paths: &StorePaths,
    from: &str,
    to: &str,
    max_hops: usize,
) -> Result<GraphPathResult> {
    let snapshot = load_or_build_graph(paths)?;
    Ok(graph::find_shortest_path(&snapshot, from, to, max_hops))
}

/// Lists detected graph communities ordered by descending `rank_score` and
/// truncated to `limit`.
pub fn list_communities(paths: &StorePaths, limit: usize) -> Result<Vec<GraphCommunity>> {
    let snapshot = load_or_build_graph(paths)?;
    let mut communities = snapshot.communities;
    communities.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| b.entity_ids.len().cmp(&a.entity_ids.len()))
            .then_with(|| a.id.cmp(&b.id))
    });
    communities.truncate(limit);
    Ok(communities)
}

/// Exports the top `max_nodes` entities and their induced edges as a Mermaid
/// flowchart diagram.
pub fn export_graph_mermaid(paths: &StorePaths, max_nodes: usize) -> Result<String> {
    let snapshot = load_or_build_graph(paths)?;
    Ok(graph::export_mermaid(&snapshot, max_nodes))
}

/// Exports the full knowledge graph snapshot as valid XML-escaped GraphML.
pub fn export_graph_graphml(paths: &StorePaths) -> Result<String> {
    let snapshot = load_or_build_graph(paths)?;
    Ok(graph::export_graphml(&snapshot))
}

/// Computes structural health and diagnostic metrics for the knowledge graph,
/// loading the persisted snapshot or building it on demand.
pub fn graph_health(paths: &StorePaths) -> Result<serde_json::Value> {
    let snapshot = load_or_build_graph(paths)?;
    Ok(community::graph_health_metrics(&snapshot))
}

/// Builds a pre-laid-out interactive Web UI Canvas graph payload, loading the
/// persisted snapshot or building it on demand and optionally filtering by
/// `entity_type` and `community_id`.
pub fn ui_graph_payload(
    paths: &StorePaths,
    max_nodes: usize,
    entity_type: Option<EntityType>,
    community_id: Option<usize>,
) -> Result<graph::UiGraphPayload> {
    let snapshot = load_or_build_graph(paths)?;
    Ok(graph::build_ui_graph_payload(
        &snapshot,
        max_nodes,
        entity_type,
        community_id,
    ))
}

/// Identifies key entities that structurally bridge two or more distinct
/// communities in the knowledge graph, ranked by descending bridge score.
pub fn find_bridges(paths: &StorePaths, limit: usize) -> Result<Vec<graph::BridgeEntity>> {
    let snapshot = load_or_build_graph(paths)?;
    Ok(graph::find_bridge_entities(&snapshot, limit))
}

/// Filters the knowledge graph to the temporal window `[after, before]` and
/// returns a pre-laid-out interactive Web UI Canvas graph payload capped at
/// `max_nodes`.
pub fn temporal_graph_payload(
    paths: &StorePaths,
    after: Option<&str>,
    before: Option<&str>,
    max_nodes: usize,
) -> Result<graph::UiGraphPayload> {
    let snapshot = load_or_build_graph(paths)?;
    let filtered = graph::filter_graph_by_time_range(&snapshot, after, before);
    Ok(graph::build_ui_graph_payload(
        &filtered, max_nodes, None, None,
    ))
}

/// Searches knowledge graph entities matching `query` with an optional
/// `entity_type` filter, returning up to `limit` ranked results.
pub fn search_graph_entities(
    paths: &StorePaths,
    query: &str,
    entity_type: Option<EntityType>,
    limit: usize,
) -> Result<Vec<GraphEntity>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let snapshot = load_or_build_graph(paths)?;
    Ok(graph::search_entities(&snapshot, query, entity_type, limit))
}

fn load_or_build_graph_scoped(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<KnowledgeGraphSnapshot> {
    let snapshot = load_or_build_graph_with_persist(paths, allowed_scopes.is_none())?;
    let Some(scopes) = allowed_scopes else {
        return Ok(snapshot);
    };
    let chunks = load_chunks(paths)?;
    Ok(search::filter_snapshot_by_scopes(&snapshot, &chunks, scopes))
}

/// Loads the persisted knowledge graph snapshot if present and, when
/// `allowed_scopes` is `Some`, narrows it fail-closed via
/// [`search::filter_snapshot_by_scopes`] using corpus chunks.
pub fn load_graph_snapshot_scoped(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<Option<KnowledgeGraphSnapshot>> {
    let Some(snapshot) = graph::load_graph(paths)? else {
        return Ok(None);
    };
    let Some(scopes) = allowed_scopes else {
        return Ok(Some(snapshot));
    };
    let chunks = load_chunks(paths)?;
    Ok(Some(search::filter_snapshot_by_scopes(
        &snapshot, &chunks, scopes,
    )))
}

/// Executes a scope-narrowed GraphRAG query against the knowledge graph store,
/// delegating fail-closed scope enforcement and mode dispatch to
/// [`search::query_graph_scoped`].
pub fn query_graph_scoped_from_store(
    paths: &StorePaths,
    req: &GraphQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<GraphQueryResponse> {
    let snapshot = load_or_build_graph_with_persist(paths, allowed_scopes.is_none())?;
    let chunks = load_chunks(paths)?;
    search::query_graph_scoped(paths, &snapshot, &chunks, req, allowed_scopes)
}

/// Searches knowledge graph entities matching `query` with an optional
/// `entity_type` filter strictly inside the scope-narrowed snapshot when
/// `allowed_scopes` is `Some`.
pub fn search_graph_entities_scoped(
    paths: &StorePaths,
    query: &str,
    entity_type: Option<EntityType>,
    limit: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<GraphEntity>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let snapshot = load_or_build_graph_scoped(paths, allowed_scopes)?;
    Ok(graph::search_entities(&snapshot, query, entity_type, limit))
}

/// Exports up to `max_nodes` entities and their induced edges as a Mermaid
/// flowchart diagram strictly from the scope-narrowed snapshot when
/// `allowed_scopes` is `Some`.
pub fn export_graph_mermaid_scoped(
    paths: &StorePaths,
    max_nodes: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<String> {
    let snapshot = load_or_build_graph_scoped(paths, allowed_scopes)?;
    Ok(graph::export_mermaid(&snapshot, max_nodes))
}

/// Executes a bi-temporal, scope-narrowed GraphRAG query against the
/// knowledge graph as of an optional RFC-3339 timestamp `as_of`, delegating
/// time-travel filtering, fail-closed scope enforcement, and mode dispatch to
/// [`search::query_graph_as_of`].
pub fn query_graph_bitemporal(
    paths: &StorePaths,
    req: &GraphQueryRequest,
    as_of: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<GraphQueryResponse> {
    let snapshot = load_or_build_graph_with_persist(paths, allowed_scopes.is_none())?;
    let chunks = load_chunks(paths)?;
    search::query_graph_as_of(paths, &snapshot, &chunks, req, as_of, allowed_scopes)
}

/// Runs bi-temporal fact extraction, supersession tracking, and contradiction
/// analysis over the scope-narrowed knowledge graph snapshot.
pub fn graph_bitemporal_report(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<BiTemporalAnalysis> {
    let snapshot = load_or_build_graph_scoped(paths, allowed_scopes)?;
    Ok(temporal::analyze_bitemporal_graph(&snapshot))
}

/// Computes the epistemic belief diff between `from_iso` and `to_iso` over the
/// scope-narrowed knowledge graph snapshot.
pub fn graph_belief_diff_scoped(
    paths: &StorePaths,
    from_iso: &str,
    to_iso: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<TemporalDiffReport> {
    let snapshot = load_or_build_graph_scoped(paths, allowed_scopes)?;
    temporal::diff_beliefs_between(&snapshot, from_iso, to_iso)
}

/// Builds the code impact index from a local repository directory (honoring
/// configured folder exclusions) when `repo_dir` is `Some`, or from ingested
/// Second Brain documents when `None`, persists it atomically, and returns the
/// built index.
pub fn build_and_save_code_impact(
    paths: &StorePaths,
    repo_dir: Option<&std::path::Path>,
) -> Result<CodeImpactIndex> {
    let index = if let Some(dir) = repo_dir {
        let excl = crate::brain::exclude::list_excluded_folders(paths)?;
        code_impact::build_code_impact_from_dir(dir, Some(excl.as_slice()))?
    } else {
        let docs = load_documents(paths)?;
        code_impact::build_code_impact_from_brain_docs(&docs)
    };
    code_impact::save_code_impact(paths, &index)?;
    Ok(index)
}

/// Computes the transitive blast radius for `target` up to `max_hops` hops.
/// Loads the persisted code impact index when present; otherwise builds an
/// in-memory index from Second Brain documents without writing to disk.
pub fn query_code_blast_radius(
    paths: &StorePaths,
    target: &str,
    max_hops: usize,
) -> Result<BlastRadiusReport> {
    let index = if let Some(existing) = code_impact::load_code_impact(paths)? {
        existing
    } else {
        let docs = load_documents(paths)?;
        code_impact::build_code_impact_from_brain_docs(&docs)
    };
    Ok(code_impact::compute_blast_radius(&index, target, max_hops))
}

/// Explains why a decision or architectural choice around `topic` was made by
/// traversing scope-narrowed decision lineage records.
pub fn explain_decision_why_scoped(
    paths: &StorePaths,
    topic: &str,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<WhyExplanation> {
    lineage::explain_why_scoped(paths, topic, scope, allowed_scopes)
}

/// Lists chronological decision lineage records filtered by optional `scope`
/// and fail-closed `allowed_scopes`, capped at `limit`.
pub fn list_decision_timeline_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    limit: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<DecisionRecord>> {
    lineage::build_decision_timeline_scoped(paths, scope, limit, allowed_scopes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::{BrainChunk, BrainDocKind, GraphClaim};
    use tempfile::tempdir;

    fn sample_entity(
        id: &str,
        name: &str,
        entity_type: EntityType,
        pagerank: f64,
        degree: usize,
    ) -> GraphEntity {
        GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: format!("{}:{}", entity_type.as_str(), name.to_ascii_lowercase()),
            entity_type,
            aliases: Vec::new(),
            description: format!("{name} component in PanyaForge"),
            namespaces: vec!["default".to_string()],
            source_doc_ids: vec!["doc-1".to_string()],
            source_chunk_ids: vec!["chunk-1".to_string()],
            mention_count: 3,
            degree,
            pagerank,
            community_id: None,
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-02T00:00:00Z".to_string(),
        }
    }

    fn sample_edge(id: &str, source_id: &str, target_id: &str, relation: &str) -> GraphEdge {
        GraphEdge {
            id: id.to_string(),
            source_id: source_id.to_string(),
            target_id: target_id.to_string(),
            relation: relation.to_string(),
            weight: 2.0,
            evidence: vec![format!("{source_id} {relation} {target_id}")],
            source_chunk_ids: vec!["chunk-1".to_string()],
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-02T00:00:00Z".to_string(),
        }
    }

    fn sample_snapshot() -> KnowledgeGraphSnapshot {
        let mut snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-02T00:00:00Z".to_string(),
            entities: vec![
                sample_entity("e-panya", "PanyaForge", EntityType::Project, 0.35, 2),
                sample_entity("e-graphrag", "GraphRAG", EntityType::Concept, 0.30, 2),
                sample_entity("e-vllm", "vLLM", EntityType::Tool, 0.20, 1),
                sample_entity("e-isolated", "IsolatedNode", EntityType::Concept, 0.15, 0),
            ],
            edges: vec![
                sample_edge("edge-1", "e-panya", "e-graphrag", "implements"),
                sample_edge("edge-2", "e-graphrag", "e-vllm", "serves_with"),
            ],
            claims: vec![GraphClaim {
                id: "claim-1".to_string(),
                subject_id: "e-panya".to_string(),
                predicate: "uses".to_string(),
                object_text: "GraphRAG for multi-hop reasoning".to_string(),
                confidence: 0.9,
                source_chunk_id: "chunk-1".to_string(),
                timestamp: "2026-01-02T00:00:00Z".to_string(),
            }],
            communities: Vec::new(),
        };
        community::detect_and_summarize_communities(&mut snapshot, DEFAULT_COMMUNITY_ITERATIONS);
        snapshot
    }

    #[test]
    fn test_build_graph_from_brain_empty_store() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let report = build_graph_from_brain(&paths).unwrap();
        assert_eq!(report.docs_processed, 0);
        assert_eq!(report.chunks_processed, 0);
        assert_eq!(report.entities_count, 0);
        assert_eq!(report.edges_count, 0);
        assert_eq!(report.communities_count, 0);

        let loaded = graph::load_graph(&paths).unwrap();
        assert!(loaded.is_some());
    }

    #[test]
    fn test_load_or_build_graph_builds_then_reuses_persisted_snapshot() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // First call builds and saves an empty snapshot when none exists.
        let initial = load_or_build_graph(&paths).unwrap();
        assert!(initial.entities.is_empty());
        assert!(graph::load_graph(&paths).unwrap().is_some());

        // Saving a populated snapshot causes load_or_build_graph to reuse it.
        let populated = sample_snapshot();
        graph::save_graph(&paths, &populated).unwrap();

        let reloaded = load_or_build_graph(&paths).unwrap();
        assert_eq!(reloaded.entities.len(), populated.entities.len());
        assert_eq!(reloaded.edges.len(), populated.edges.len());
        assert_eq!(reloaded.communities.len(), populated.communities.len());
    }

    #[test]
    fn test_query_graphrag_dispatches_all_modes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        graph::save_graph(&paths, &sample_snapshot()).unwrap();

        for (mode, expected) in [
            ("local", "local"),
            ("graph-local", "local"),
            ("GLOBAL", "global"),
            ("hybrid", "hybrid"),
            ("drift", "hybrid"),
            ("unknown_mode", "hybrid"),
        ] {
            let req = GraphQueryRequest {
                query: "PanyaForge GraphRAG".to_string(),
                mode: mode.to_string(),
                top_k: 5,
                max_hops: 2,
                namespace: None,
                max_context_tokens: 1024,
            };
            let resp = query_graphrag(&paths, &req).unwrap();
            assert_eq!(resp.mode, expected, "mode dispatch mismatch for {mode}");
            assert_eq!(resp.query, "PanyaForge GraphRAG");
        }
    }

    #[test]
    fn test_get_entity_neighbors_and_empty_query() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        graph::save_graph(&paths, &sample_snapshot()).unwrap();

        let (empty_nodes, empty_edges) = get_entity_neighbors(&paths, "   ", 2, 10).unwrap();
        assert!(empty_nodes.is_empty());
        assert!(empty_edges.is_empty());

        let (zero_nodes, zero_edges) = get_entity_neighbors(&paths, "PanyaForge", 2, 0).unwrap();
        assert!(zero_nodes.is_empty());
        assert!(zero_edges.is_empty());

        let (nodes, edges) = get_entity_neighbors(&paths, "PanyaForge", 2, 10).unwrap();
        assert!(nodes.iter().any(|e| e.id == "e-panya"));
        assert!(nodes.iter().any(|e| e.id == "e-graphrag"));
        assert!(!edges.is_empty());
    }

    #[test]
    fn test_find_entity_path_found_and_not_found() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        graph::save_graph(&paths, &sample_snapshot()).unwrap();

        let path = find_entity_path(&paths, "PanyaForge", "vLLM", 3).unwrap();
        assert!(path.found);
        assert_eq!(path.hops, 2);
        assert_eq!(path.entities.len(), 3);
        assert_eq!(path.edges.len(), 2);

        let missing = find_entity_path(&paths, "PanyaForge", "IsolatedNode", 3).unwrap();
        assert!(!missing.found);
        assert_eq!(missing.hops, 0);
    }

    #[test]
    fn test_list_communities_ordering_and_limit() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        graph::save_graph(&paths, &sample_snapshot()).unwrap();

        let all = list_communities(&paths, 50).unwrap();
        assert!(all.len() >= 2);
        for pair in all.windows(2) {
            assert!(pair[0].rank_score >= pair[1].rank_score);
        }

        let top_one = list_communities(&paths, 1).unwrap();
        assert_eq!(top_one.len(), 1);
        assert_eq!(top_one[0].id, all[0].id);

        let none = list_communities(&paths, 0).unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn test_export_graph_mermaid_and_graphml() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        graph::save_graph(&paths, &sample_snapshot()).unwrap();

        let mermaid = export_graph_mermaid(&paths, 10).unwrap();
        assert!(mermaid.starts_with("flowchart LR"));
        assert!(mermaid.contains("PanyaForge"));
        assert!(mermaid.contains("implements"));

        let graphml = export_graph_graphml(&paths).unwrap();
        assert!(graphml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(graphml.contains("<graphml"));
        assert!(graphml.contains("PanyaForge"));
        assert!(graphml.contains("</graphml>"));
    }

    #[test]
    fn test_graph_health_empty_and_populated() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let empty_health = graph_health(&paths).unwrap();
        assert_eq!(empty_health["entities_count"].as_u64(), Some(0));
        assert_eq!(empty_health["edges_count"].as_u64(), Some(0));
        assert_eq!(empty_health["connected_components"].as_u64(), Some(0));
        assert_eq!(empty_health["isolated_entities"].as_u64(), Some(0));

        let snapshot = sample_snapshot();
        graph::save_graph(&paths, &snapshot).unwrap();

        let health = graph_health(&paths).unwrap();
        assert_eq!(health["entities_count"].as_u64(), Some(4));
        assert_eq!(health["edges_count"].as_u64(), Some(2));
        assert_eq!(health["claims_count"].as_u64(), Some(1));
        assert_eq!(health["connected_components"].as_u64(), Some(2));
        assert_eq!(health["isolated_entities"].as_u64(), Some(1));

        let hubs = health["top_bridges_and_hubs"].as_array().unwrap();
        assert!(!hubs.is_empty());
        assert_eq!(health["entity_type_breakdown"]["concept"].as_u64(), Some(2));
        assert_eq!(health["entity_type_breakdown"]["project"].as_u64(), Some(1));
        assert_eq!(health["entity_type_breakdown"]["tool"].as_u64(), Some(1));
    }

    #[test]
    fn test_ui_graph_payload_full_and_filtered() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let snapshot = sample_snapshot();
        graph::save_graph(&paths, &snapshot).unwrap();

        let full = ui_graph_payload(&paths, 50, None, None).unwrap();
        assert_eq!(full.total_entities, 4);
        assert_eq!(full.total_edges, 2);
        assert_eq!(full.nodes.len(), 4);
        assert_eq!(full.edges.len(), 2);
        assert!(!full.communities.is_empty());
        for node in &full.nodes {
            assert!((0.06..=0.94).contains(&node.x));
            assert!((0.06..=0.94).contains(&node.y));
            assert!(node.radius > 0.0);
        }

        let by_type = ui_graph_payload(&paths, 50, Some(EntityType::Concept), None).unwrap();
        assert_eq!(by_type.total_entities, 4);
        assert_eq!(by_type.nodes.len(), 2);
        assert!(by_type
            .nodes
            .iter()
            .all(|n| n.entity_type == EntityType::Concept));
        assert!(by_type.edges.is_empty());

        let target_cid = snapshot
            .entities
            .iter()
            .find(|e| e.id == "e-panya")
            .and_then(|e| e.community_id)
            .unwrap();
        let by_comm = ui_graph_payload(&paths, 50, None, Some(target_cid)).unwrap();
        assert_eq!(by_comm.nodes.len(), 3);
        assert!(by_comm
            .nodes
            .iter()
            .all(|n| n.community_id == Some(target_cid)));
        assert_eq!(by_comm.edges.len(), 2);

        let capped = ui_graph_payload(&paths, 2, None, None).unwrap();
        assert_eq!(capped.nodes.len(), 2);
        assert_eq!(capped.total_entities, 4);
    }

    #[test]
    fn test_find_bridges_facade() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let empty = find_bridges(&paths, 10).unwrap();
        assert!(empty.is_empty());

        let mut hub = sample_entity("e-hub", "PanyaForge", EntityType::Project, 0.40, 3);
        hub.community_id = Some(0);
        let mut leaf = sample_entity("e-leaf", "CargoToml", EntityType::File, 0.10, 1);
        leaf.community_id = Some(0);
        let mut c1 = sample_entity("e-c1", "Rust", EntityType::Tool, 0.25, 1);
        c1.community_id = Some(1);
        let mut c2 = sample_entity("e-c2", "GraphRAG", EntityType::Concept, 0.25, 1);
        c2.community_id = Some(2);

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-02T00:00:00Z".to_string(),
            entities: vec![hub, leaf, c1, c2],
            edges: vec![
                sample_edge("edge-intra", "e-leaf", "e-hub", "part_of"),
                sample_edge("edge-01", "e-hub", "e-c1", "built_with"),
                sample_edge("edge-02", "e-hub", "e-c2", "implements"),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };
        graph::save_graph(&paths, &snapshot).unwrap();

        let bridges = find_bridges(&paths, 10).unwrap();
        assert_eq!(bridges.len(), 3);
        assert_eq!(bridges[0].entity_id, "e-hub");
        assert_eq!(bridges[0].connected_communities, [0, 1, 2]);
        assert!(bridges.iter().all(|b| b.entity_id != "e-leaf"));
        for pair in bridges.windows(2) {
            assert!(pair[0].bridge_score >= pair[1].bridge_score);
        }

        let top_one = find_bridges(&paths, 1).unwrap();
        assert_eq!(top_one.len(), 1);
        assert_eq!(top_one[0].entity_id, "e-hub");

        assert!(find_bridges(&paths, 0).unwrap().is_empty());
    }

    #[test]
    fn test_temporal_graph_payload_facade() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let empty = temporal_graph_payload(&paths, None, None, 50).unwrap();
        assert!(empty.nodes.is_empty());
        assert!(empty.edges.is_empty());
        assert_eq!(empty.total_entities, 0);
        assert_eq!(empty.total_edges, 0);

        let mut old_ent = sample_entity("e-old", "LegacyIndex", EntityType::Tool, 0.20, 1);
        old_ent.first_seen = "2026-01-01T00:00:00Z".to_string();
        old_ent.last_seen = "2026-01-10T00:00:00Z".to_string();

        let mut mid_ent = sample_entity("e-mid", "PanyaForge", EntityType::Project, 0.45, 2);
        mid_ent.first_seen = "2026-01-05T00:00:00Z".to_string();
        mid_ent.last_seen = "2026-03-10T00:00:00Z".to_string();

        let mut new_ent = sample_entity("e-new", "GraphRAG", EntityType::Concept, 0.35, 1);
        new_ent.first_seen = "2026-03-01T00:00:00Z".to_string();
        new_ent.last_seen = "2026-03-15T00:00:00Z".to_string();

        let mut old_edge = sample_edge("edge-old", "e-old", "e-mid", "preceded");
        old_edge.first_seen = "2026-01-05T00:00:00Z".to_string();
        old_edge.last_seen = "2026-01-10T00:00:00Z".to_string();

        let mut new_edge = sample_edge("edge-new", "e-mid", "e-new", "implements");
        new_edge.first_seen = "2026-03-01T00:00:00Z".to_string();
        new_edge.last_seen = "2026-03-10T00:00:00Z".to_string();

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-03-15T00:00:00Z".to_string(),
            entities: vec![old_ent, mid_ent, new_ent],
            edges: vec![old_edge, new_edge],
            claims: Vec::new(),
            communities: Vec::new(),
        };
        graph::save_graph(&paths, &snapshot).unwrap();

        let full = temporal_graph_payload(&paths, None, None, 50).unwrap();
        assert_eq!(full.total_entities, 3);
        assert_eq!(full.total_edges, 2);
        assert_eq!(full.nodes.len(), 3);
        assert_eq!(full.edges.len(), 2);

        let march = temporal_graph_payload(
            &paths,
            Some("2026-03-01T00:00:00Z"),
            Some("2026-03-31T23:59:59Z"),
            50,
        )
        .unwrap();
        assert_eq!(march.total_entities, 2);
        assert_eq!(march.total_edges, 1);
        assert_eq!(march.nodes.len(), 2);
        assert_eq!(march.edges.len(), 1);
        assert!(march.nodes.iter().all(|n| n.id != "e-old"));
        assert_eq!(march.edges[0].id, "edge-new");
        for node in &march.nodes {
            assert!((0.06..=0.94).contains(&node.x));
            assert!((0.06..=0.94).contains(&node.y));
        }

        let capped = temporal_graph_payload(
            &paths,
            Some("2026-03-01T00:00:00Z"),
            Some("2026-03-31T23:59:59Z"),
            1,
        )
        .unwrap();
        assert_eq!(capped.total_entities, 2);
        assert_eq!(capped.nodes.len(), 1);

        let future =
            temporal_graph_payload(&paths, Some("2027-01-01T00:00:00Z"), None, 50).unwrap();
        assert!(future.nodes.is_empty());
        assert!(future.edges.is_empty());
        assert_eq!(future.total_entities, 0);
    }

    #[test]
    fn test_search_graph_entities_facade() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let empty = search_graph_entities(&paths, "PanyaForge", None, 10).unwrap();
        assert!(empty.is_empty());

        graph::save_graph(&paths, &sample_snapshot()).unwrap();

        let by_name = search_graph_entities(&paths, "GraphRAG", None, 10).unwrap();
        assert!(by_name.iter().any(|e| e.id == "e-graphrag"));

        let by_type =
            search_graph_entities(&paths, "PanyaForge", Some(EntityType::Project), 10).unwrap();
        assert!(!by_type.is_empty());
        assert!(by_type.iter().all(|e| e.entity_type == EntityType::Project));
        assert!(by_type.iter().any(|e| e.id == "e-panya"));

        let wrong_type =
            search_graph_entities(&paths, "GraphRAG", Some(EntityType::Tool), 10).unwrap();
        assert!(wrong_type.is_empty());

        let limited = search_graph_entities(&paths, "PanyaForge", None, 1).unwrap();
        assert_eq!(limited.len(), 1);

        let zero_limit = search_graph_entities(&paths, "PanyaForge", None, 0).unwrap();
        assert!(zero_limit.is_empty());

        let missing =
            search_graph_entities(&paths, "NonExistentEntityZzz999", None, 10).unwrap();
        assert!(missing.is_empty());
    }

    fn sample_scoped_chunk(id: &str, doc_id: &str, namespace: &str, text: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: format!("{namespace} doc"),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "unit-test".to_string(),
            source_path: None,
            section: "overview".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 16,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-01-02T00:00:00Z".to_string(),
            content_hash: format!("hash-{id}"),
        }
    }

    fn write_test_chunks(paths: &StorePaths, chunks: &[BrainChunk]) {
        paths.ensure_dirs().unwrap();
        let mut lines = String::new();
        for chunk in chunks {
            lines.push_str(&serde_json::to_string(chunk).unwrap());
            lines.push('\n');
        }
        std::fs::write(crate::brain::ingest::chunks_file(paths), lines).unwrap();
    }

    fn seed_multi_scope_store(paths: &StorePaths) {
        let chunks = [
            sample_scoped_chunk(
                "chunk-alpha-1",
                "doc-alpha-1",
                "alpha",
                "AlphaGateway routes traffic to SharedRouter for team alpha.",
            ),
            sample_scoped_chunk(
                "chunk-beta-1",
                "doc-beta-1",
                "beta",
                "BetaVault protects SecretKeyBeta and connects to SharedRouter.",
            ),
        ];
        write_test_chunks(paths, &chunks);

        let mut e_alpha = sample_entity("e-alpha", "AlphaGateway", EntityType::Project, 0.35, 2);
        e_alpha.namespaces = vec!["alpha".to_string()];
        e_alpha.source_doc_ids = vec!["doc-alpha-1".to_string()];
        e_alpha.source_chunk_ids = vec!["chunk-alpha-1".to_string()];

        let mut e_shared = sample_entity("e-shared", "SharedRouter", EntityType::Tool, 0.30, 2);
        e_shared.namespaces = vec!["alpha".to_string(), "beta".to_string()];
        e_shared.source_doc_ids = vec!["doc-alpha-1".to_string(), "doc-beta-1".to_string()];
        e_shared.source_chunk_ids = vec!["chunk-alpha-1".to_string(), "chunk-beta-1".to_string()];

        let mut e_beta = sample_entity("e-beta", "BetaVault", EntityType::Project, 0.25, 2);
        e_beta.namespaces = vec!["beta".to_string()];
        e_beta.source_doc_ids = vec!["doc-beta-1".to_string()];
        e_beta.source_chunk_ids = vec!["chunk-beta-1".to_string()];

        let mut e_secret =
            sample_entity("e-secret", "SecretKeyBeta", EntityType::Concept, 0.10, 1);
        e_secret.namespaces = vec!["beta".to_string()];
        e_secret.source_doc_ids = vec!["doc-beta-1".to_string()];
        e_secret.source_chunk_ids = vec!["chunk-beta-1".to_string()];

        let mut edge_alpha = sample_edge("edge-alpha", "e-alpha", "e-shared", "routes_to");
        edge_alpha.source_chunk_ids = vec!["chunk-alpha-1".to_string()];

        let mut edge_beta = sample_edge("edge-beta", "e-beta", "e-shared", "connects_to");
        edge_beta.source_chunk_ids = vec!["chunk-beta-1".to_string()];

        let mut edge_secret = sample_edge("edge-secret", "e-beta", "e-secret", "protects");
        edge_secret.source_chunk_ids = vec!["chunk-beta-1".to_string()];

        let mut edge_cross = sample_edge("edge-cross", "e-alpha", "e-beta", "leaks_across");
        edge_cross.source_chunk_ids =
            vec!["chunk-alpha-1".to_string(), "chunk-beta-1".to_string()];

        let mut snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-02T00:00:00Z".to_string(),
            entities: vec![e_alpha, e_shared, e_beta, e_secret],
            edges: vec![edge_alpha, edge_beta, edge_secret, edge_cross],
            claims: vec![
                GraphClaim {
                    id: "claim-alpha".to_string(),
                    subject_id: "e-alpha".to_string(),
                    predicate: "routes".to_string(),
                    object_text: "AlphaGateway routes to SharedRouter".to_string(),
                    confidence: 0.9,
                    source_chunk_id: "chunk-alpha-1".to_string(),
                    timestamp: "2026-01-02T00:00:00Z".to_string(),
                },
                GraphClaim {
                    id: "claim-beta".to_string(),
                    subject_id: "e-beta".to_string(),
                    predicate: "protects".to_string(),
                    object_text: "BetaVault protects SecretKeyBeta".to_string(),
                    confidence: 0.9,
                    source_chunk_id: "chunk-beta-1".to_string(),
                    timestamp: "2026-01-02T00:00:00Z".to_string(),
                },
            ],
            communities: Vec::new(),
        };
        community::detect_and_summarize_communities(&mut snapshot, DEFAULT_COMMUNITY_ITERATIONS);
        graph::save_graph(paths, &snapshot).unwrap();
    }

    #[test]
    fn test_load_graph_snapshot_scoped_prevents_cross_scope_leakage() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let alpha_scope = ["alpha".to_string()];
        let empty_scopes: &[String] = &[];
        let unknown_scope = ["nonexistent".to_string()];

        assert!(load_graph_snapshot_scoped(&paths, None).unwrap().is_none());
        assert!(load_graph_snapshot_scoped(&paths, Some(alpha_scope.as_slice()))
            .unwrap()
            .is_none());

        seed_multi_scope_store(&paths);

        let full = load_graph_snapshot_scoped(&paths, None).unwrap().unwrap();
        assert_eq!(full.entities.len(), 4);
        assert_eq!(full.edges.len(), 4);
        assert_eq!(full.claims.len(), 2);

        let scoped = load_graph_snapshot_scoped(&paths, Some(alpha_scope.as_slice()))
            .unwrap()
            .unwrap();
        let entity_ids: Vec<&str> = scoped.entities.iter().map(|e| e.id.as_str()).collect();
        assert!(entity_ids.contains(&"e-alpha"));
        assert!(entity_ids.contains(&"e-shared"));
        assert!(!entity_ids.contains(&"e-beta"));
        assert!(!entity_ids.contains(&"e-secret"));

        let shared = scoped
            .entities
            .iter()
            .find(|e| e.id == "e-shared")
            .unwrap();
        assert_eq!(shared.namespaces, ["alpha"]);
        assert_eq!(shared.source_doc_ids, ["doc-alpha-1"]);
        assert_eq!(shared.source_chunk_ids, ["chunk-alpha-1"]);

        assert_eq!(scoped.edges.len(), 1);
        assert_eq!(scoped.edges[0].id, "edge-alpha");
        assert_eq!(scoped.claims.len(), 1);
        assert_eq!(scoped.claims[0].id, "claim-alpha");

        for comm in &scoped.communities {
            assert!(!comm.entity_ids.iter().any(|id| id == "e-beta" || id == "e-secret"));
            assert!(!comm.title.contains("BetaVault"));
            assert!(!comm.title.contains("SecretKeyBeta"));
            assert!(!comm.summary_en.contains("BetaVault"));
            assert!(!comm.summary_en.contains("SecretKeyBeta"));
            assert!(!comm.summary_th.contains("BetaVault"));
            assert!(!comm.summary_th.contains("SecretKeyBeta"));
        }

        let denied_empty = load_graph_snapshot_scoped(&paths, Some(empty_scopes))
            .unwrap()
            .unwrap();
        assert!(denied_empty.entities.is_empty());
        assert!(denied_empty.edges.is_empty());
        assert!(denied_empty.claims.is_empty());
        assert!(denied_empty.communities.is_empty());

        let denied_unknown =
            load_graph_snapshot_scoped(&paths, Some(unknown_scope.as_slice()))
                .unwrap()
                .unwrap();
        assert!(denied_unknown.entities.is_empty());
        assert!(denied_unknown.edges.is_empty());
        assert!(denied_unknown.claims.is_empty());
        assert!(denied_unknown.communities.is_empty());
    }

    #[test]
    fn test_query_graph_scoped_from_store_enforces_scopes_and_rejects_unauthorized_namespace() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_multi_scope_store(&paths);

        let alpha_scope = ["alpha".to_string()];
        let empty_scopes: &[String] = &[];

        for mode in ["local", "global", "hybrid"] {
            let req = GraphQueryRequest {
                query: "AlphaGateway SharedRouter".to_string(),
                mode: mode.to_string(),
                top_k: 5,
                max_hops: 2,
                namespace: None,
                max_context_tokens: 1024,
            };
            let resp =
                query_graph_scoped_from_store(&paths, &req, Some(alpha_scope.as_slice())).unwrap();
            assert!(resp
                .matched_entities
                .iter()
                .all(|e| e.id != "e-beta" && e.id != "e-secret"));
            assert!(resp.subgraph_edges.iter().all(|edge| {
                edge.id != "edge-beta" && edge.id != "edge-secret" && edge.id != "edge-cross"
            }));
            assert!(resp.claims.iter().all(|c| c.id != "claim-beta"));
            assert!(resp
                .supporting_chunks
                .iter()
                .all(|hit| hit.chunk.namespace.eq_ignore_ascii_case("alpha")));
            assert!(!resp.packed_context.text.contains("BetaVault"));
            assert!(!resp.packed_context.text.contains("SecretKeyBeta"));
            assert!(!resp.synthesis_en.contains("BetaVault"));
            assert!(!resp.synthesis_en.contains("SecretKeyBeta"));
        }

        let probe_beta_local = GraphQueryRequest {
            query: "BetaVault SecretKeyBeta".to_string(),
            mode: "local".to_string(),
            top_k: 5,
            max_hops: 2,
            namespace: None,
            max_context_tokens: 1024,
        };
        let probe_resp = query_graph_scoped_from_store(
            &paths,
            &probe_beta_local,
            Some(alpha_scope.as_slice()),
        )
        .unwrap();
        assert!(probe_resp.matched_entities.is_empty());
        assert!(probe_resp.subgraph_edges.is_empty());
        assert!(probe_resp.claims.is_empty());
        assert!(probe_resp.supporting_chunks.is_empty());
        assert!(!probe_resp.packed_context.text.contains("BetaVault"));
        assert!(!probe_resp.packed_context.text.contains("SecretKeyBeta"));

        // Case-insensitive authorized namespace request succeeds cleanly.
        let authorized_ns_req = GraphQueryRequest {
            query: "AlphaGateway".to_string(),
            mode: "local".to_string(),
            top_k: 5,
            max_hops: 2,
            namespace: Some("ALPHA".to_string()),
            max_context_tokens: 1024,
        };
        let authorized_resp = query_graph_scoped_from_store(
            &paths,
            &authorized_ns_req,
            Some(alpha_scope.as_slice()),
        )
        .unwrap();
        assert!(authorized_resp
            .matched_entities
            .iter()
            .any(|e| e.id == "e-alpha"));
        assert!(authorized_resp
            .matched_entities
            .iter()
            .all(|e| e.id != "e-beta" && e.id != "e-secret"));

        // Explicit unauthorized or wildcard namespaces are rejected fail-closed.
        for bad_ns in ["beta", "*", "all"] {
            let bad_req = GraphQueryRequest {
                query: "BetaVault".to_string(),
                mode: "hybrid".to_string(),
                top_k: 5,
                max_hops: 2,
                namespace: Some(bad_ns.to_string()),
                max_context_tokens: 1024,
            };
            let err = query_graph_scoped_from_store(&paths, &bad_req, Some(alpha_scope.as_slice()))
                .unwrap_err();
            assert!(
                err.to_string().contains("outside allowed token scopes"),
                "expected scope rejection for namespace '{bad_ns}', got: {err}"
            );
        }

        // Empty allowed_scopes yields empty results without namespace and rejects explicit namespace.
        let empty_scope_req = GraphQueryRequest {
            query: "AlphaGateway".to_string(),
            mode: "hybrid".to_string(),
            top_k: 5,
            max_hops: 2,
            namespace: None,
            max_context_tokens: 1024,
        };
        let empty_resp =
            query_graph_scoped_from_store(&paths, &empty_scope_req, Some(empty_scopes)).unwrap();
        assert!(empty_resp.matched_entities.is_empty());
        assert!(empty_resp.subgraph_edges.is_empty());
        assert!(empty_resp.matched_communities.is_empty());
        assert!(empty_resp.claims.is_empty());
        assert!(empty_resp.supporting_chunks.is_empty());

        let empty_with_ns_err =
            query_graph_scoped_from_store(&paths, &authorized_ns_req, Some(empty_scopes))
                .unwrap_err();
        assert!(empty_with_ns_err
            .to_string()
            .contains("outside allowed token scopes"));

        // Unscoped query (`None`) retains full access across namespaces.
        let unscoped_resp =
            query_graph_scoped_from_store(&paths, &probe_beta_local, None).unwrap();
        assert!(unscoped_resp
            .matched_entities
            .iter()
            .any(|e| e.id == "e-beta"));
    }

    #[test]
    fn test_search_graph_entities_scoped_prevents_cross_scope_leakage() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_multi_scope_store(&paths);

        let alpha_scope = ["alpha".to_string()];
        let empty_scopes: &[String] = &[];
        let unknown_scope = ["unauthorized".to_string()];

        let unscoped = search_graph_entities_scoped(&paths, "BetaVault", None, 10, None).unwrap();
        assert!(unscoped.iter().any(|e| e.id == "e-beta"));

        assert!(search_graph_entities_scoped(
            &paths,
            "BetaVault",
            None,
            10,
            Some(alpha_scope.as_slice()),
        )
        .unwrap()
        .is_empty());
        assert!(search_graph_entities_scoped(
            &paths,
            "SecretKeyBeta",
            None,
            10,
            Some(alpha_scope.as_slice()),
        )
        .unwrap()
        .is_empty());

        // Blank query returns top-PageRank entities strictly inside the narrowed snapshot.
        let all_alpha =
            search_graph_entities_scoped(&paths, "", None, 10, Some(alpha_scope.as_slice()))
                .unwrap();
        assert_eq!(all_alpha.len(), 2);
        assert!(all_alpha.iter().any(|e| e.id == "e-alpha"));
        assert!(all_alpha.iter().any(|e| e.id == "e-shared"));
        assert!(all_alpha.iter().all(|e| e.namespaces == ["alpha"]));

        // Entity type filter and limit == 0 continue working inside the scoped snapshot.
        let alpha_projects = search_graph_entities_scoped(
            &paths,
            "AlphaGateway",
            Some(EntityType::Project),
            10,
            Some(alpha_scope.as_slice()),
        )
        .unwrap();
        assert_eq!(alpha_projects.len(), 1);
        assert_eq!(alpha_projects[0].id, "e-alpha");

        assert!(search_graph_entities_scoped(
            &paths,
            "AlphaGateway",
            Some(EntityType::Tool),
            10,
            Some(alpha_scope.as_slice()),
        )
        .unwrap()
        .is_empty());

        assert!(search_graph_entities_scoped(
            &paths,
            "AlphaGateway",
            None,
            0,
            Some(alpha_scope.as_slice()),
        )
        .unwrap()
        .is_empty());

        // Empty or unauthorized scopes fail closed with no entities returned.
        assert!(search_graph_entities_scoped(&paths, "", None, 10, Some(empty_scopes))
            .unwrap()
            .is_empty());
        assert!(search_graph_entities_scoped(
            &paths,
            "",
            None,
            10,
            Some(unknown_scope.as_slice()),
        )
        .unwrap()
        .is_empty());
    }

    #[test]
    fn test_export_graph_mermaid_scoped_prevents_cross_scope_leakage() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        seed_multi_scope_store(&paths);

        let alpha_scope = ["alpha".to_string()];
        let beta_scope = ["beta".to_string()];
        let empty_scopes: &[String] = &[];
        let unknown_scope = ["unauthorized".to_string()];

        let full = export_graph_mermaid_scoped(&paths, 20, None).unwrap();
        assert!(full.starts_with("flowchart LR"));
        assert!(full.contains("AlphaGateway"));
        assert!(full.contains("BetaVault"));
        assert!(full.contains("SecretKeyBeta"));

        let alpha_mermaid =
            export_graph_mermaid_scoped(&paths, 20, Some(alpha_scope.as_slice())).unwrap();
        assert!(alpha_mermaid.starts_with("flowchart LR"));
        assert!(alpha_mermaid.contains("AlphaGateway"));
        assert!(alpha_mermaid.contains("SharedRouter"));
        assert!(alpha_mermaid.contains("routes_to"));
        assert!(!alpha_mermaid.contains("BetaVault"));
        assert!(!alpha_mermaid.contains("SecretKeyBeta"));
        assert!(!alpha_mermaid.contains("connects_to"));
        assert!(!alpha_mermaid.contains("protects"));
        assert!(!alpha_mermaid.contains("leaks_across"));

        let beta_mermaid =
            export_graph_mermaid_scoped(&paths, 20, Some(beta_scope.as_slice())).unwrap();
        assert!(beta_mermaid.starts_with("flowchart LR"));
        assert!(beta_mermaid.contains("BetaVault"));
        assert!(beta_mermaid.contains("SecretKeyBeta"));
        assert!(beta_mermaid.contains("SharedRouter"));
        assert!(beta_mermaid.contains("connects_to"));
        assert!(beta_mermaid.contains("protects"));
        assert!(!beta_mermaid.contains("AlphaGateway"));
        assert!(!beta_mermaid.contains("routes_to"));
        assert!(!beta_mermaid.contains("leaks_across"));

        for denied in [empty_scopes, unknown_scope.as_slice()] {
            let empty_mermaid = export_graph_mermaid_scoped(&paths, 20, Some(denied)).unwrap();
            assert!(empty_mermaid.starts_with("flowchart LR"));
            assert!(empty_mermaid.contains("Empty Knowledge Graph"));
            assert!(!empty_mermaid.contains("AlphaGateway"));
            assert!(!empty_mermaid.contains("SharedRouter"));
            assert!(!empty_mermaid.contains("BetaVault"));
            assert!(!empty_mermaid.contains("SecretKeyBeta"));
        }
    }
}
