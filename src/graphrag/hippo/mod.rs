//! Neuro-Hippocampal Bipartite Dual-Graph (HippoRAG v2/v3-grade) module facade.
//!
//! Coordinates phrase indexing, passage nodes, factual triples, synonymy edges,
//! deterministic bipartite adjacency, persistence, fail-closed scope filtering,
//! and incremental `O(Δ)` dual-graph patching.

pub mod adjacency;
pub mod builder;
pub mod completion;
pub mod completion_types;
pub mod conductance;
pub mod conductance_types;
pub mod explain;
pub mod intent;
pub mod multires;
pub mod passage_nodes;
pub mod passage_seeder;
pub mod patch;
pub mod pattern_separation;
pub mod persistence;
pub mod phrase_index;
pub mod plasticity;
pub mod plasticity_store;
pub mod plasticity_types;
pub mod ppr;
pub mod query;
pub mod query_types;
pub mod recognition;
pub mod scoping;
pub mod supernodes;
pub mod synonymy;
pub mod temporal_filter;
pub mod triple_scorer;
pub mod triples;
pub mod types;

pub use adjacency::{build_hippo_adjacency, degree_of, directed_edge_count};
pub use builder::{build_hippo_dual_graph, compute_dual_graph_stats};
pub use completion::{
    predict_latent_bridges, predict_links_for_phrase, predict_links_scoped,
    propose_analogical_idea_bridges, propose_analogical_idea_bridges_scoped,
};
pub use completion_types::*;
pub use conductance::{
    query_hippo_conductance_scoped, query_hippo_with_conductance,
    query_hippo_with_conductance_and_plasticity,
};
pub use conductance_types::*;
pub use explain::{
    format_conductance_trace, format_hippo_trace, format_multiresolution_trace,
    format_plasticity_trace,
};
pub use intent::classify_hippo_query_intent;
pub use multires::{
    attach_multiresolution_overlay, query_hippo_multiresolution,
    query_hippo_multiresolution_scoped, query_hippo_multiresolution_with_plasticity,
};
pub use passage_nodes::passage_node_id;
pub use passage_seeder::score_passages_for_query;
pub use patch::patch_hippo_dual_graph_for_docs;
pub use pattern_separation::{compute_hub_inhibition_map, orthogonalize_ranked_hits};
pub use persistence::{
    hippo_dual_graph_path, load_hippo_dual_graph, load_or_build_hippo_dual_graph_with_persist,
    save_hippo_dual_graph,
};
pub use phrase_index::{canonicalize_phrase, compute_idf, phrase_node_id};
pub use plasticity::{
    apply_homeostatic_decay, apply_plasticity_signals, compute_plasticity_stats_scoped,
    extract_feedback_plasticity_signals, extract_verification_plasticity_signals,
    synaptic_edge_multiplier,
};
pub use plasticity_store::{
    get_plasticity_stats_scoped, load_synaptic_store, purge_synaptic_edges_for_passages,
    reset_synaptic_store, save_synaptic_store, synaptic_weights_path, train_plasticity_from_store,
};
pub use plasticity_types::*;
pub use ppr::{run_dual_seeded_ppr, run_dual_seeded_ppr_with_edge_weight};
pub use query::{query_hippo_dual_graph, query_hippo_scoped};
pub use query_types::*;
pub use recognition::filter_recognition_memory;
pub use scoping::{filter_hippo_dual_graph_by_scopes, verify_overlay_scope_isolation};
pub use supernodes::build_community_supernodes;
pub use synonymy::build_synonymy_edges;
pub use temporal_filter::{filter_dual_graph_as_of, parse_as_of_timestamp};
pub use triple_scorer::score_triples_for_query;
pub use types::*;

use crate::brain::ingest::{load_chunks, load_documents};
use crate::config::StorePaths;
use anyhow::Result;

/// Forces a fresh build of the neuro-hippocampal bipartite dual-graph from the
/// current Second Brain documents, chunks, and knowledge graph snapshot,
/// persists it atomically to `graph/hippo_dual_graph.json`, and returns it.
pub fn build_and_save_hippo_dual_graph(paths: &StorePaths) -> Result<HippoDualGraph> {
    paths.ensure_dirs()?;
    let docs = load_documents(paths)?;
    let chunks = load_chunks(paths)?;
    let kg = crate::graphrag::load_or_build_graph_with_persist(paths, true)?;
    let graph = build_hippo_dual_graph(&docs, &chunks, &kg);
    save_hippo_dual_graph(paths, &graph)?;
    Ok(graph)
}

/// Loads or builds the neuro-hippocampal bipartite dual-graph, persisting to
/// disk only when `allowed_scopes` is `None` (guaranteeing zero disk writes for
/// scoped guests), and returns the scope-filtered dual-graph.
pub fn load_or_build_hippo_dual_graph_scoped(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<HippoDualGraph> {
    let graph = load_or_build_hippo_dual_graph_with_persist(paths, allowed_scopes.is_none())?;
    filter_hippo_dual_graph_by_scopes(&graph, allowed_scopes)
}

/// Returns summary statistics for the scope-filtered neuro-hippocampal
/// dual-graph, performing zero disk writes when `allowed_scopes` is `Some`.
pub fn hippo_dual_graph_stats_scoped(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<HippoDualGraphStats> {
    let graph = load_or_build_hippo_dual_graph_scoped(paths, allowed_scopes)?;
    Ok(graph.stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument};
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn sample_doc(id: &str, title: &str, namespace: &str, content: &str) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "unit-test".to_string(),
            source_path: None,
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-01-02T00:00:00Z".to_string(),
            updated_at: "2026-01-02T00:00:00Z".to_string(),
            content_hash: format!("doc-hash-{id}"),
            metadata: BTreeMap::new(),
        }
    }

    fn sample_chunk(
        id: &str,
        doc_id: &str,
        doc_title: &str,
        namespace: &str,
        text: &str,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: doc_title.to_string(),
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
            content_hash: format!("chunk-hash-{id}"),
        }
    }

    fn write_test_corpus(paths: &StorePaths, docs: &[BrainDocument], chunks: &[BrainChunk]) {
        std::fs::create_dir_all(&paths.brain).unwrap();
        let doc_lines: String = docs
            .iter()
            .map(|d| format!("{}\n", serde_json::to_string(d).unwrap()))
            .collect();
        let chunk_lines: String = chunks
            .iter()
            .map(|c| format!("{}\n", serde_json::to_string(c).unwrap()))
            .collect();
        std::fs::write(documents_file(paths), doc_lines).unwrap();
        std::fs::write(chunks_file(paths), chunk_lines).unwrap();
    }

    #[test]
    fn test_build_and_save_hippo_dual_graph_builds_persists_and_refreshes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let docs = vec![
            sample_doc(
                "doc-alpha",
                "Alpha Gateway",
                "alpha",
                "AlphaGateway uses SharedRouter for team alpha traffic.",
            ),
            sample_doc(
                "doc-beta",
                "Beta Vault",
                "beta",
                "BetaVault protects SecretKeyBeta in namespace beta.",
            ),
        ];
        let chunks = vec![
            sample_chunk(
                "chunk-alpha",
                "doc-alpha",
                "Alpha Gateway",
                "alpha",
                "AlphaGateway uses SharedRouter for team alpha traffic.",
            ),
            sample_chunk(
                "chunk-beta",
                "doc-beta",
                "Beta Vault",
                "beta",
                "BetaVault protects SecretKeyBeta in namespace beta.",
            ),
        ];
        write_test_corpus(&paths, &docs, &chunks);

        let built = build_and_save_hippo_dual_graph(&paths).unwrap();
        assert_eq!(built.version, HIPPO_DUAL_GRAPH_VERSION);
        assert_eq!(built.passages.len(), 2);
        assert_eq!(built.stats.passage_count, 2);
        assert!(hippo_dual_graph_path(&paths).exists());

        let loaded = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert_eq!(loaded.passages.len(), built.passages.len());
        assert_eq!(loaded.phrases.len(), built.phrases.len());

        // Adding a document and calling build_and_save_hippo_dual_graph forces a fresh rebuild.
        let mut updated_docs = docs;
        let mut updated_chunks = chunks;
        updated_docs.push(sample_doc(
            "doc-gamma",
            "Gamma Index",
            "gamma",
            "GammaIndex depends on SharedRouter for search.",
        ));
        updated_chunks.push(sample_chunk(
            "chunk-gamma",
            "doc-gamma",
            "Gamma Index",
            "gamma",
            "GammaIndex depends on SharedRouter for search.",
        ));
        write_test_corpus(&paths, &updated_docs, &updated_chunks);

        let rebuilt = build_and_save_hippo_dual_graph(&paths).unwrap();
        assert_eq!(rebuilt.passages.len(), 3);
        assert_eq!(rebuilt.stats.passage_count, 3);
    }

    #[test]
    fn test_load_or_build_hippo_dual_graph_scoped_filters_and_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let docs = vec![
            sample_doc(
                "doc-alpha",
                "Alpha Gateway",
                "alpha",
                "AlphaGateway routes requests to SharedRouter for team alpha.",
            ),
            sample_doc(
                "doc-beta",
                "Beta Vault",
                "beta",
                "BetaVault protects SecretKeyBeta in namespace beta.",
            ),
        ];
        let chunks = vec![
            sample_chunk(
                "chunk-alpha",
                "doc-alpha",
                "Alpha Gateway",
                "alpha",
                "AlphaGateway routes requests to SharedRouter for team alpha.",
            ),
            sample_chunk(
                "chunk-beta",
                "doc-beta",
                "Beta Vault",
                "beta",
                "BetaVault protects SecretKeyBeta in namespace beta.",
            ),
        ];
        write_test_corpus(&paths, &docs, &chunks);

        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        let alpha_scope = ["alpha".to_string()];
        let scoped =
            load_or_build_hippo_dual_graph_scoped(&paths, Some(alpha_scope.as_slice())).unwrap();

        // Scoped guests must cause ZERO disk writes (neither graph.json nor hippo_dual_graph.json).
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        assert_eq!(scoped.passages.len(), 1);
        assert_eq!(scoped.stats.passage_count, 1);
        assert!(scoped.passages.iter().all(|p| p.namespace == "alpha"));
        assert!(scoped
            .phrases
            .iter()
            .all(|p| p.namespaces.iter().all(|ns| ns == "alpha")));
        assert!(scoped.triples.iter().all(|t| t.namespace == "alpha"));

        // Scoped stats facade also performs zero disk writes and reports filtered counts.
        let scoped_stats =
            hippo_dual_graph_stats_scoped(&paths, Some(alpha_scope.as_slice())).unwrap();
        assert_eq!(scoped_stats.passage_count, 1);
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Empty scopes fail closed without writing to disk.
        let empty_scopes: &[String] = &[];
        assert!(load_or_build_hippo_dual_graph_scoped(&paths, Some(empty_scopes)).is_err());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Unscoped call sees all namespaces and persists the dual-graph cache.
        let full = load_or_build_hippo_dual_graph_scoped(&paths, None).unwrap();
        assert_eq!(full.passages.len(), 2);
        assert_eq!(full.stats.passage_count, 2);
        assert!(hippo_dual_graph_path(&paths).exists());
    }
}
