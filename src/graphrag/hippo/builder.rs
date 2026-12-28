//! End-to-end deterministic builder and summary statistics for PanyaForge's
//! Neuro-Hippocampal Bipartite Dual-Graph (HippoRAG v2/v3-grade).

use chrono::Utc;
use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use crate::brain::types::{BrainChunk, BrainDocument, GraphEdge, KnowledgeGraphSnapshot};
use crate::graphrag::temporal::{analyze_bitemporal_graph, FactStatus};

use super::adjacency::{build_hippo_adjacency, directed_edge_count};
use super::passage_nodes::{build_containment_edges, build_passage_nodes};
use super::phrase_index::build_phrase_index;
use super::synonymy::build_synonymy_edges;
use super::triples::extract_hippo_triples;
use super::types::{HippoDualGraph, HippoDualGraphStats, HIPPO_DUAL_GRAPH_VERSION};

/// Discover document IDs whose knowledge-graph edges/facts are marked
/// `FactStatus::Superseded` by the bi-temporal belief-revision analyzer.
fn discover_superseded_doc_ids(
    chunks: &[BrainChunk],
    kg: &KnowledgeGraphSnapshot,
) -> BTreeSet<String> {
    let mut superseded_doc_ids = BTreeSet::new();
    if kg.edges.is_empty() || chunks.is_empty() {
        return superseded_doc_ids;
    }

    let chunk_to_doc: HashMap<&str, &str> = chunks
        .iter()
        .filter(|c| !c.id.trim().is_empty() && !c.doc_id.trim().is_empty())
        .map(|c| (c.id.trim(), c.doc_id.trim()))
        .collect();
    if chunk_to_doc.is_empty() {
        return superseded_doc_ids;
    }

    let edge_by_id: HashMap<&str, &GraphEdge> = kg
        .edges
        .iter()
        .filter(|e| !e.id.trim().is_empty())
        .map(|e| (e.id.as_str(), e))
        .collect();

    let analysis = analyze_bitemporal_graph(kg);
    for fact in &analysis.facts {
        if fact.status != FactStatus::Superseded {
            continue;
        }
        let Some(edge) = edge_by_id.get(fact.edge_id.as_str()) else {
            continue;
        };
        for raw_chunk_id in &edge.source_chunk_ids {
            let trimmed = raw_chunk_id.trim();
            if trimmed.is_empty() {
                continue;
            }
            let doc_id = chunk_to_doc.get(trimmed).copied().or_else(|| {
                trimmed
                    .strip_prefix("passage:")
                    .and_then(|bare| chunk_to_doc.get(bare).copied())
            });
            if let Some(doc_id) = doc_id {
                superseded_doc_ids.insert(doc_id.to_string());
            }
        }
    }

    superseded_doc_ids
}

/// Compute deterministic summary diagnostics for a [`HippoDualGraph`].
///
/// Selects `max_hub_phrase` as the surface form of the phrase node with the
/// highest positive incident degree, breaking ties by `phrase.id` ascending,
/// and returns sorted unique non-empty namespaces.
pub fn compute_dual_graph_stats(
    graph: &HippoDualGraph,
    elapsed_ms: u64,
) -> HippoDualGraphStats {
    let total_directed_edges = directed_edge_count(&graph.adjacency);
    let total_nodes = graph
        .adjacency
        .node_kinds
        .len()
        .max(graph.phrases.len().saturating_add(graph.passages.len()));
    let avg_node_degree = if total_nodes == 0 {
        0.0
    } else {
        let raw = (total_directed_edges as f64) / (total_nodes as f64);
        (raw * 1_000_000.0).round() / 1_000_000.0
    };

    let mut best_hub: Option<(usize, &str, &str)> = None;
    for phrase in &graph.phrases {
        let deg = graph
            .adjacency
            .neighbors
            .get(&phrase.id)
            .map_or(phrase.degree, Vec::len);
        if deg == 0 {
            continue;
        }
        let replace = match best_hub {
            None => true,
            Some((best_deg, best_id, _)) => {
                deg > best_deg || (deg == best_deg && phrase.id.as_str() < best_id)
            }
        };
        if replace {
            best_hub = Some((deg, phrase.id.as_str(), phrase.surface.as_str()));
        }
    }
    let (max_hub_degree, max_hub_phrase) = match best_hub {
        Some((deg, _, surface)) => (deg, Some(surface.to_string())),
        None => (0, None),
    };

    let mut ns_set: BTreeSet<String> = BTreeSet::new();
    for passage in &graph.passages {
        let trimmed = passage.namespace.trim();
        if !trimmed.is_empty() {
            ns_set.insert(trimmed.to_string());
        }
    }
    for phrase in &graph.phrases {
        for ns in &phrase.namespaces {
            let trimmed = ns.trim();
            if !trimmed.is_empty() {
                ns_set.insert(trimmed.to_string());
            }
        }
    }
    for triple in &graph.triples {
        let trimmed = triple.namespace.trim();
        if !trimmed.is_empty() {
            ns_set.insert(trimmed.to_string());
        }
    }

    HippoDualGraphStats {
        version: graph.version,
        built_at: graph.built_at.clone(),
        phrase_count: graph.phrases.len(),
        passage_count: graph.passages.len(),
        triple_count: graph.triples.len(),
        synonym_edge_count: graph.synonym_edges.len(),
        containment_edge_count: graph.containment_edges.len(),
        total_directed_edges,
        avg_node_degree,
        max_hub_degree,
        max_hub_phrase,
        namespaces: ns_set.into_iter().collect(),
        elapsed_ms,
    }
}

/// Build the complete deterministic Neuro-Hippocampal Bipartite Dual-Graph
/// (`phrases`, `passages`, `containment_edges`, `triples`, `synonym_edges`,
/// `adjacency`, and `stats`) from Second Brain documents, chunks, and the
/// knowledge graph snapshot.
pub fn build_hippo_dual_graph(
    docs: &[BrainDocument],
    chunks: &[BrainChunk],
    kg: &KnowledgeGraphSnapshot,
) -> HippoDualGraph {
    let started = Instant::now();

    let skipped_doc_ids: std::collections::HashSet<&str> = docs
        .iter()
        .filter(|doc| crate::graphrag::graph::is_skipped_skill_doc(doc))
        .map(|doc| doc.id.as_str())
        .collect();
    let filtered_docs: Vec<BrainDocument> = docs
        .iter()
        .filter(|doc| !skipped_doc_ids.contains(doc.id.as_str()))
        .cloned()
        .collect();
    let filtered_chunks: Vec<BrainChunk> = chunks
        .iter()
        .filter(|chunk| {
            !skipped_doc_ids.contains(chunk.doc_id.as_str())
                && !crate::graphrag::graph::is_skipped_skill_chunk(chunk)
        })
        .cloned()
        .collect();

    // 1. Discover documents whose KG facts are marked superseded by bi-temporal analysis.
    let superseded_doc_ids = discover_superseded_doc_ids(&filtered_chunks, kg);

    // 2. Build deterministic passage nodes and initial canonical phrase index.
    let mut passages = build_passage_nodes(&filtered_docs, &filtered_chunks, &superseded_doc_ids);
    let (mut phrases, mut alias_to_phrase_id) = build_phrase_index(kg, &passages);

    // 3. Build bipartite phrase <-> passage containment edges.
    let containment_edges =
        build_containment_edges(&mut phrases, &mut passages, &alias_to_phrase_id);

    // 4. Extract KG + bilingual syntactic factual triples (may register extra phrase nodes).
    let triples = extract_hippo_triples(kg, &passages, &mut phrases, &mut alias_to_phrase_id);

    // Restore canonical ordering after triple extraction may have appended phrases or aliases,
    // and keep passage -> phrase membership consistent.
    for phrase in &mut phrases {
        phrase.aliases.sort();
        phrase.aliases.dedup();
        phrase.namespaces.sort();
        phrase.namespaces.dedup();
        phrase.passage_ids.sort();
        phrase.passage_ids.dedup();
    }
    phrases.sort_by(|a, b| a.id.cmp(&b.id));

    if !passages.is_empty() && !phrases.is_empty() {
        let passage_idx_by_id: HashMap<String, usize> = passages
            .iter()
            .enumerate()
            .map(|(idx, p)| (p.id.clone(), idx))
            .collect();
        for phrase in &phrases {
            for pid in &phrase.passage_ids {
                if let Some(&p_idx) = passage_idx_by_id.get(pid.as_str()) {
                    if let Err(pos) = passages[p_idx].phrase_ids.binary_search(&phrase.id) {
                        passages[p_idx].phrase_ids.insert(pos, phrase.id.clone());
                    }
                }
            }
        }
    }

    // 5. Build phrase <-> phrase synonymy edges across the finalized phrase set.
    let synonym_edges = build_synonymy_edges(&phrases);

    // 6. Build deterministic bidirectional adjacency index (updates phrase.degree in place).
    let adjacency = build_hippo_adjacency(
        &mut phrases,
        &passages,
        &triples,
        &synonym_edges,
        &containment_edges,
    );

    let built_at = Utc::now().to_rfc3339();
    let mut graph = HippoDualGraph {
        version: HIPPO_DUAL_GRAPH_VERSION,
        built_at,
        phrases,
        passages,
        triples,
        synonym_edges,
        containment_edges,
        adjacency,
        stats: HippoDualGraphStats::default(),
    };
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    graph.stats = compute_dual_graph_stats(&graph, elapsed_ms);
    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::{BrainDocKind, EntityType, GraphEntity};
    use crate::graphrag::hippo::types::HippoPhraseNode;
    use std::collections::BTreeMap;

    fn make_doc(
        id: &str,
        title: &str,
        namespace: &str,
        content: &str,
        ts: &str,
    ) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "unit-test".to_string(),
            source_path: Some(format!("notes/{id}.md")),
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: ts.to_string(),
            updated_at: ts.to_string(),
            content_hash: format!("doc-hash-{id}"),
            metadata: BTreeMap::new(),
        }
    }

    fn make_chunk(
        id: &str,
        doc_id: &str,
        doc_title: &str,
        namespace: &str,
        text: &str,
        ts: &str,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: doc_title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "unit-test".to_string(),
            source_path: Some(format!("notes/{doc_id}.md")),
            section: "main".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 16,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: ts.to_string(),
            content_hash: format!("chunk-hash-{id}"),
        }
    }

    fn make_entity(
        id: &str,
        name: &str,
        entity_type: EntityType,
        namespace: &str,
        doc_id: &str,
        chunk_id: &str,
        ts: &str,
    ) -> GraphEntity {
        GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: format!("{}:{}", entity_type.as_str(), name.to_lowercase()),
            entity_type,
            aliases: Vec::new(),
            description: String::new(),
            namespaces: vec![namespace.to_string()],
            source_doc_ids: vec![doc_id.to_string()],
            source_chunk_ids: vec![chunk_id.to_string()],
            mention_count: 2,
            degree: 1,
            pagerank: 0.1,
            community_id: None,
            first_seen: ts.to_string(),
            last_seen: ts.to_string(),
        }
    }

    fn sample_bilingual_corpus() -> (Vec<BrainDocument>, Vec<BrainChunk>, KnowledgeGraphSnapshot) {
        let docs = vec![
            make_doc(
                "doc-old",
                "Legacy Storage Architecture",
                "engineering",
                "PanyaForge uses SQLite for initial prototype storage.",
                "2026-01-10T00:00:00Z",
            ),
            make_doc(
                "doc-new",
                "Storage Migration Decision",
                "engineering",
                "PanyaForge migrated from SQLite to PostgreSQL for durable queries.",
                "2026-03-01T00:00:00Z",
            ),
            make_doc(
                "doc-th",
                "บันทึกการค้นหาภาษาไทย",
                "research",
                "ระบบค้นหาใช้ฐานข้อมูล PostgreSQL และรองรับภาษาไทยอย่างสมบูรณ์",
                "2026-03-05T00:00:00Z",
            ),
        ];

        let chunks = vec![
            make_chunk(
                "chunk-old",
                "doc-old",
                "Legacy Storage Architecture",
                "engineering",
                "PanyaForge uses SQLite for initial prototype storage.",
                "2026-01-10T00:00:00Z",
            ),
            make_chunk(
                "chunk-new",
                "doc-new",
                "Storage Migration Decision",
                "engineering",
                "PanyaForge migrated from SQLite to PostgreSQL for durable queries.",
                "2026-03-01T00:00:00Z",
            ),
            make_chunk(
                "chunk-th",
                "doc-th",
                "บันทึกการค้นหาภาษาไทย",
                "research",
                "ระบบค้นหาใช้ฐานข้อมูล PostgreSQL และรองรับภาษาไทยอย่างสมบูรณ์",
                "2026-03-05T00:00:00Z",
            ),
        ];

        let kg = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-03-05T00:00:00Z".to_string(),
            entities: vec![
                make_entity(
                    "ent-panya",
                    "PanyaForge",
                    EntityType::Project,
                    "engineering",
                    "doc-new",
                    "chunk-new",
                    "2026-01-10T00:00:00Z",
                ),
                make_entity(
                    "ent-sqlite",
                    "SQLite",
                    EntityType::Tool,
                    "engineering",
                    "doc-old",
                    "chunk-old",
                    "2026-01-10T00:00:00Z",
                ),
                make_entity(
                    "ent-postgres",
                    "PostgreSQL",
                    EntityType::Tool,
                    "engineering",
                    "doc-new",
                    "chunk-new",
                    "2026-03-01T00:00:00Z",
                ),
                make_entity(
                    "ent-thai-db",
                    "ฐานข้อมูล",
                    EntityType::Concept,
                    "research",
                    "doc-th",
                    "chunk-th",
                    "2026-03-05T00:00:00Z",
                ),
            ],
            edges: vec![
                GraphEdge {
                    id: "edge-old-sqlite".to_string(),
                    source_id: "ent-panya".to_string(),
                    target_id: "ent-sqlite".to_string(),
                    relation: "USES".to_string(),
                    weight: 1.5,
                    evidence: vec!["PanyaForge uses SQLite for initial prototype storage.".to_string()],
                    source_chunk_ids: vec!["chunk-old".to_string()],
                    first_seen: "2026-01-10T00:00:00Z".to_string(),
                    last_seen: "2026-01-10T00:00:00Z".to_string(),
                },
                GraphEdge {
                    id: "edge-new-postgres".to_string(),
                    source_id: "ent-panya".to_string(),
                    target_id: "ent-postgres".to_string(),
                    relation: "MIGRATED_TO".to_string(),
                    weight: 2.0,
                    evidence: vec![
                        "PanyaForge migrated from SQLite to PostgreSQL for durable queries."
                            .to_string(),
                    ],
                    source_chunk_ids: vec!["chunk-new".to_string()],
                    first_seen: "2026-03-01T00:00:00Z".to_string(),
                    last_seen: "2026-03-01T00:00:00Z".to_string(),
                },
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        (docs, chunks, kg)
    }

    #[test]
    fn test_build_hippo_dual_graph_empty_corpus() {
        let kg = KnowledgeGraphSnapshot::default();
        let graph = build_hippo_dual_graph(&[], &[], &kg);

        assert_eq!(graph.version, HIPPO_DUAL_GRAPH_VERSION);
        assert!(!graph.built_at.is_empty());
        assert!(graph.phrases.is_empty());
        assert!(graph.passages.is_empty());
        assert!(graph.triples.is_empty());
        assert!(graph.synonym_edges.is_empty());
        assert!(graph.containment_edges.is_empty());
        assert!(graph.adjacency.neighbors.is_empty());
        assert_eq!(graph.stats.version, HIPPO_DUAL_GRAPH_VERSION);
        assert_eq!(graph.stats.phrase_count, 0);
        assert_eq!(graph.stats.passage_count, 0);
        assert_eq!(graph.stats.triple_count, 0);
        assert_eq!(graph.stats.synonym_edge_count, 0);
        assert_eq!(graph.stats.containment_edge_count, 0);
        assert_eq!(graph.stats.total_directed_edges, 0);
        assert_eq!(graph.stats.avg_node_degree, 0.0);
        assert_eq!(graph.stats.max_hub_degree, 0);
        assert!(graph.stats.max_hub_phrase.is_none());
        assert!(graph.stats.namespaces.is_empty());
    }

    #[test]
    fn test_build_hippo_dual_graph_bilingual_with_superseded_doc() {
        let (docs, chunks, kg) = sample_bilingual_corpus();
        let graph = build_hippo_dual_graph(&docs, &chunks, &kg);

        assert_eq!(graph.version, HIPPO_DUAL_GRAPH_VERSION);
        assert_eq!(graph.passages.len(), 3);
        assert!(!graph.phrases.is_empty());
        assert!(!graph.containment_edges.is_empty());
        assert!(!graph.triples.is_empty());

        let old_passage = graph
            .passages
            .iter()
            .find(|p| p.doc_id == "doc-old")
            .expect("missing doc-old passage");
        let new_passage = graph
            .passages
            .iter()
            .find(|p| p.doc_id == "doc-new")
            .expect("missing doc-new passage");
        let th_passage = graph
            .passages
            .iter()
            .find(|p| p.doc_id == "doc-th")
            .expect("missing doc-th passage");

        assert!(old_passage.is_superseded);
        assert!(!new_passage.is_superseded);
        assert!(!th_passage.is_superseded);

        assert!(graph
            .triples
            .iter()
            .any(|t| t.doc_id == "doc-old" && t.temporal_status == "superseded"));
        assert!(graph
            .triples
            .iter()
            .any(|t| t.doc_id == "doc-new" && t.temporal_status == "active"));

        assert_eq!(graph.stats.phrase_count, graph.phrases.len());
        assert_eq!(graph.stats.passage_count, 3);
        assert_eq!(graph.stats.triple_count, graph.triples.len());
        assert_eq!(graph.stats.synonym_edge_count, graph.synonym_edges.len());
        assert_eq!(
            graph.stats.containment_edge_count,
            graph.containment_edges.len()
        );
        assert_eq!(
            graph.stats.total_directed_edges,
            directed_edge_count(&graph.adjacency)
        );
        assert!(graph.stats.avg_node_degree > 0.0);
        assert!(graph.stats.max_hub_degree > 0);
        assert!(graph.stats.max_hub_phrase.is_some());
        assert_eq!(
            graph.stats.namespaces,
            vec!["engineering".to_string(), "research".to_string()]
        );
    }

    #[test]
    fn test_build_hippo_dual_graph_deterministic_canonical_ordering() {
        let (docs, chunks, kg) = sample_bilingual_corpus();
        let g1 = build_hippo_dual_graph(&docs, &chunks, &kg);

        let mut rev_docs = docs;
        rev_docs.reverse();
        let mut rev_chunks = chunks;
        rev_chunks.reverse();
        let mut rev_kg = kg;
        rev_kg.entities.reverse();
        rev_kg.edges.reverse();
        let g2 = build_hippo_dual_graph(&rev_docs, &rev_chunks, &rev_kg);

        assert_eq!(g1.phrases, g2.phrases);
        assert_eq!(g1.passages, g2.passages);
        assert_eq!(g1.triples, g2.triples);
        assert_eq!(g1.synonym_edges, g2.synonym_edges);
        assert_eq!(g1.containment_edges, g2.containment_edges);
        assert_eq!(g1.adjacency, g2.adjacency);
        assert_eq!(g1.stats.phrase_count, g2.stats.phrase_count);
        assert_eq!(g1.stats.passage_count, g2.stats.passage_count);
        assert_eq!(g1.stats.triple_count, g2.stats.triple_count);
        assert_eq!(g1.stats.synonym_edge_count, g2.stats.synonym_edge_count);
        assert_eq!(
            g1.stats.containment_edge_count,
            g2.stats.containment_edge_count
        );
        assert_eq!(g1.stats.total_directed_edges, g2.stats.total_directed_edges);
        assert_eq!(g1.stats.max_hub_degree, g2.stats.max_hub_degree);
        assert_eq!(g1.stats.max_hub_phrase, g2.stats.max_hub_phrase);
        assert_eq!(g1.stats.namespaces, g2.stats.namespaces);

        assert!(g1.phrases.windows(2).all(|w| w[0].id < w[1].id));
        assert!(g1.passages.windows(2).all(|w| w[0].id < w[1].id));
        assert!(g1
            .triples
            .windows(2)
            .all(|w| (w[0].id.as_str(), w[0].passage_id.as_str())
                <= (w[1].id.as_str(), w[1].passage_id.as_str())));
        assert!(g1
            .containment_edges
            .windows(2)
            .all(|w| (w[0].phrase_id.as_str(), w[0].passage_id.as_str())
                < (w[1].phrase_id.as_str(), w[1].passage_id.as_str())));
    }

    #[test]
    fn test_compute_dual_graph_stats_hub_tie_break_by_id_asc() {
        let graph = HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-03-05T00:00:00Z".to_string(),
            phrases: vec![
                HippoPhraseNode {
                    id: "phrase:zebra".to_string(),
                    surface: "Zebra".to_string(),
                    canonical: "zebra".to_string(),
                    aliases: vec!["Zebra".to_string()],
                    entity_type: "concept".to_string(),
                    doc_freq: 1,
                    idf_weight: 1.0,
                    namespaces: vec!["zeta".to_string()],
                    passage_ids: vec!["passage:p1".to_string()],
                    degree: 4,
                },
                HippoPhraseNode {
                    id: "phrase:alpha".to_string(),
                    surface: "Alpha".to_string(),
                    canonical: "alpha".to_string(),
                    aliases: vec!["Alpha".to_string()],
                    entity_type: "concept".to_string(),
                    doc_freq: 1,
                    idf_weight: 1.0,
                    namespaces: vec!["alpha".to_string()],
                    passage_ids: vec!["passage:p1".to_string()],
                    degree: 4,
                },
            ],
            ..HippoDualGraph::default()
        };

        let stats = compute_dual_graph_stats(&graph, 42);
        assert_eq!(stats.max_hub_degree, 4);
        assert_eq!(stats.max_hub_phrase.as_deref(), Some("Alpha"));
        assert_eq!(
            stats.namespaces,
            vec!["alpha".to_string(), "zeta".to_string()]
        );
        assert_eq!(stats.elapsed_ms, 42);
    }
}
