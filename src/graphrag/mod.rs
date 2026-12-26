//! Knowledge Graph & GraphRAG module facade.
//!
//! Coordinates knowledge graph construction from the Second Brain corpus,
//! community detection and summarization, local/global/hybrid (DRIFT) GraphRAG
//! retrieval, entity neighborhood and shortest-path traversal, and
//! Mermaid/GraphML exports.

pub mod community;
pub mod extractor;
pub mod graph;
pub mod search;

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

fn build_and_save_graph(paths: &StorePaths) -> Result<(KnowledgeGraphSnapshot, GraphBuildReport)> {
    let started = Instant::now();
    paths.ensure_dirs()?;

    let docs = load_documents(paths)?;
    let chunks = load_chunks(paths)?;
    let mut snapshot = graph::build_graph_snapshot(&docs, &chunks);
    community::build_hierarchical_communities(&mut snapshot, DEFAULT_COMMUNITY_ITERATIONS);
    graph::save_graph(paths, &snapshot)?;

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

/// Loads the persisted knowledge graph snapshot if present, or builds and saves
/// a fresh snapshot from the Second Brain corpus when none exists yet.
pub fn load_or_build_graph(paths: &StorePaths) -> Result<KnowledgeGraphSnapshot> {
    if let Some(snapshot) = graph::load_graph(paths)? {
        return Ok(snapshot);
    }
    build_and_save_graph(paths).map(|(snapshot, _)| snapshot)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::GraphClaim;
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
}
