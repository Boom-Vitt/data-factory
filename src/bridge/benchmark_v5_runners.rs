//! Phase 47 Benchmark v5 Execution Runners.
//!
//! Genuine, honest, non-strawman execution runners for head-to-head comparison of:
//! - **HippoRAG v2 Faithful** (ICML 2025): Phrase+Passage Dual-Graph + Synonymy +
//!   Recognition Memory + Dual-Seeded PPR (pure static truth).
//! - **Predicted HippoRAG v3 (2026–2027)**: Dual-Graph + Synonymy + Recognition
//!   Memory + Multi-Resolution Community Supernodes + Intent-Typed Conductance +
//!   Dentate-Gyrus Hub Inhibition (static freshness; no CA3 latent completion,
//!   Hebbian plasticity, Wave-2 inhibitory sufficiency PPR, bi-temporal `as_of`,
//!   causal ADR lineage, standing rules, or code blast-radius).
//! - **PanyaForge v5 Neuro-Hippocampal Full Stack**: Wave-2 Inhibitory
//!   Multi-Resolution Neuro-Hippocampal PPR + CA3 Pattern Completion + Hebbian
//!   Synaptic Plasticity + Bi-Temporal `as_of` + Causal ADR Lineage + Active
//!   Standing Rules & Decision Memories.

use crate::brain::types::{BrainChunk, BrainDocKind, MemoryItem, MemoryKind, RagHit};
use crate::config::StorePaths;
use crate::graphrag::hippo::{
    ConductanceQueryRequest, HippoDualGraph, HippoQueryRequest, HippoRetrievalHit,
    HippoRetrievalMode, PatternCompletionConfig, PatternSeparationConfig, SupernodeConfig,
    SynapticWeightStore,
};
use crate::rag::tokenizer::{is_stopword, tokenize_normalized};
use crate::rag::{Wave2PprConfig, Wave2PprRequest};
use anyhow::Result;
use std::collections::{HashMap, HashSet};

/// Unified output returned by every Phase 47 v5 benchmark runner.
#[derive(Debug, Clone, Default)]
pub struct V5RunnerOutput {
    pub hits: Vec<RagHit>,
    pub extra_context: Vec<String>,
}

/// Converts [`HippoRetrievalHit`] entries into deduplicated, ranked [`RagHit`]s.
///
/// Looks up each `hit.chunk_id` in `chunk_by_id`, falling back to a synthesized
/// [`BrainChunk`] populated from `hit.doc_id`, `hit.doc_title`, and `hit.preview`
/// only when absent. Preserves `hit.score`, maps `hit.ppr_score` to `graph_score`
/// and `hit.direct_passage_score` to `bm25_score`, deduplicates by `chunk.id`,
/// truncates to `top_k`, and assigns `rank = 1..=k` with `citation_id = "[rank]"`.
pub fn hippo_hits_to_rag_hits(
    hits: &[HippoRetrievalHit],
    chunk_by_id: &HashMap<String, BrainChunk>,
    top_k: usize,
) -> Vec<RagHit> {
    if top_k == 0 || hits.is_empty() {
        return Vec::new();
    }

    let mut seen_chunk_ids: HashSet<String> = HashSet::with_capacity(hits.len().min(top_k));
    let mut out: Vec<RagHit> = Vec::with_capacity(hits.len().min(top_k));

    for hit in hits {
        if out.len() >= top_k {
            break;
        }

        let resolved_chunk_id = if !hit.chunk_id.is_empty() {
            hit.chunk_id.as_str()
        } else {
            hit.passage_id
                .strip_prefix("passage:")
                .unwrap_or(hit.passage_id.as_str())
        };

        let chunk = match chunk_by_id.get(resolved_chunk_id) {
            Some(existing) => existing.clone(),
            None => synthesize_fallback_chunk(hit, resolved_chunk_id),
        };

        if !seen_chunk_ids.insert(chunk.id.clone()) {
            continue;
        }

        let rank = out.len() + 1;
        out.push(RagHit {
            rank,
            chunk,
            score: hit.score,
            bm25_score: hit.direct_passage_score,
            vector_score: 0.0,
            graph_score: hit.ppr_score,
            citation_id: format!("[{rank}]"),
            matched_terms: hit.matched_phrases.clone(),
        });
    }

    out
}

fn synthesize_fallback_chunk(hit: &HippoRetrievalHit, chunk_id: &str) -> BrainChunk {
    let token_estimate = hit.preview.split_whitespace().count().max(1);
    BrainChunk {
        id: chunk_id.to_string(),
        doc_id: hit.doc_id.clone(),
        doc_title: hit.doc_title.clone(),
        kind: BrainDocKind::Markdown,
        namespace: hit.namespace.clone(),
        source: "hippo_dual_graph".to_string(),
        source_path: None,
        section: String::new(),
        chunk_index: 0,
        total_chunks: 1,
        text: hit.preview.clone(),
        token_estimate,
        char_start: 0,
        char_end: hit.preview.len(),
        tags: Vec::new(),
        created_at: String::new(),
        content_hash: String::new(),
    }
}

/// Runs faithful static **HippoRAG v2** (Phrase+Passage Dual-Graph + Synonymy +
/// Recognition Memory + Dual-Seeded PPR) over an in-memory [`HippoDualGraph`].
pub fn run_hipporag_v2_faithful(
    dual_graph: &HippoDualGraph,
    query: &str,
    top_k: usize,
    chunk_by_id: &HashMap<String, BrainChunk>,
) -> Result<V5RunnerOutput> {
    let req = HippoQueryRequest {
        query: query.to_string(),
        mode: HippoRetrievalMode::HippoV2Faithful,
        top_k,
        ..HippoQueryRequest::default()
    }
    .sanitized()?;

    let resp = crate::graphrag::hippo::query_hippo_dual_graph(dual_graph, &req);
    Ok(V5RunnerOutput {
        hits: hippo_hits_to_rag_hits(&resp.hits, chunk_by_id, top_k),
        extra_context: vec![resp.trace_en, resp.trace_th],
    })
}

/// Runs a strong, honest **Predicted HippoRAG v3 (2026–2027)** baseline over an
/// in-memory [`HippoDualGraph`].
///
/// Includes Dual-Graph + Synonymy + Recognition Memory + Multi-Resolution
/// Community Supernodes + Intent-Typed Conductance + Hub Inhibition + static
/// freshness, while disabling PanyaForge v5's CA3 Pattern Completion, Hebbian
/// Synaptic Plasticity, Wave-2 Inhibitory Sufficiency PPR, bi-temporal `as_of`,
/// Causal ADR Lineage, Standing Rules, and Code Blast-Radius.
pub fn run_hipporag_v3_predicted(
    dual_graph: &HippoDualGraph,
    query: &str,
    top_k: usize,
    chunk_by_id: &HashMap<String, BrainChunk>,
) -> Result<V5RunnerOutput> {
    let req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: query.to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k,
            ..HippoQueryRequest::default()
        },
        intent_override: None,
        as_of: None,
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig::default(),
    };
    let supernode_cfg = SupernodeConfig::default();
    let completion_cfg = PatternCompletionConfig {
        enabled: false,
        ..PatternCompletionConfig::default()
    };

    let (cresp, _overlay) = crate::graphrag::hippo::query_hippo_multiresolution(
        dual_graph,
        &req,
        &supernode_cfg,
        &completion_cfg,
    )?;

    Ok(V5RunnerOutput {
        hits: hippo_hits_to_rag_hits(&cresp.response.hits, chunk_by_id, top_k),
        extra_context: vec![cresp.response.trace_en, cresp.response.trace_th],
    })
}

/// Runs **PanyaForge v5 Wave-2 Inhibitory Multi-Resolution Neuro-Hippocampal PPR**
/// augmented with Causal ADR Lineage and active Standing Rules / Decision Memories.
pub fn run_panyaforge_v5_neuro_hippo(
    bench_paths: &StorePaths,
    dual_graph: &HippoDualGraph,
    synaptic_store: Option<&SynapticWeightStore>,
    query: &str,
    as_of: Option<&str>,
    top_k: usize,
    chunk_by_id: &HashMap<String, BrainChunk>,
) -> Result<V5RunnerOutput> {
    let expanded_top_k = top_k.saturating_mul(2).max(10);
    let req = Wave2PprRequest {
        conductance: ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: query.to_string(),
                mode: HippoRetrievalMode::PanyaForgeEnhanced,
                top_k: expanded_top_k,
                ..HippoQueryRequest::default()
            },
            intent_override: None,
            as_of: as_of.map(str::to_string),
            enable_typed_conductance: true,
            pattern_separation: PatternSeparationConfig::default(),
        },
        wave2_config: Wave2PprConfig::default(),
    };

    let w2_resp = crate::rag::query_wave2_hippo(dual_graph, &req, synaptic_store, None)?;

    let mut extra_context = vec![w2_resp.trace_en, w2_resp.trace_th];

    if as_of.is_none() {
        if let Ok(why) = crate::graphrag::lineage::explain_why_scoped(bench_paths, query, None, None)
        {
            for decision in &why.matched_decisions {
                let mut parts = vec![format!(
                    "[Causal ADR Lineage] {} (status={})",
                    decision.title, decision.status
                )];
                if !decision.summary.trim().is_empty() {
                    parts.push(format!("Summary: {}", decision.summary.trim()));
                }
                if !decision.rationale.is_empty() {
                    parts.push(format!("Rationale: {}", decision.rationale.join("; ")));
                }
                if !decision.rejected_alternatives.is_empty() {
                    parts.push(format!(
                        "Rejected Alternatives: {}",
                        decision.rejected_alternatives.join("; ")
                    ));
                }
                if !decision.related_files.is_empty() {
                    parts.push(format!(
                        "Related Files: {}",
                        decision.related_files.join(", ")
                    ));
                }
                extra_context.push(parts.join(" | "));
            }
        }

        append_matching_standing_rules(bench_paths, query, &mut extra_context);
    }

    // Return the internal candidate pool (`expanded_top_k`, matching `agentic_hits`'s `expanded_k`)
    // for RRF fusion; `execute_panyaforge_full_stack` truncates final returned hits strictly to `top_k`.
    let hits = hippo_hits_to_rag_hits(&w2_resp.hits, chunk_by_id, expanded_top_k);

    Ok(V5RunnerOutput {
        hits,
        extra_context,
    })
}

fn append_matching_standing_rules(
    bench_paths: &StorePaths,
    query: &str,
    extra_context: &mut Vec<String>,
) {
    let query_tokens = extract_non_stopword_tokens(query);
    if query_tokens.is_empty() {
        return;
    }
    let Ok(memories) = crate::brain::memory::list_active_memories_scoped(bench_paths, None) else {
        return;
    };
    for item in &memories {
        if !is_standing_rule_or_decision(item) || !memory_overlaps_query_tokens(item, &query_tokens)
        {
            continue;
        }
        let title = item.title.trim();
        let content = item.content.trim();
        let formatted = if !title.is_empty() {
            format!("[Standing Rule] {title}: {content}")
        } else {
            format!("[Standing Rule] {content}")
        };
        if !extra_context.iter().any(|existing| existing == &formatted) {
            extra_context.push(formatted);
        }
    }
}

fn extract_non_stopword_tokens(text: &str) -> HashSet<String> {
    tokenize_normalized(text)
        .into_iter()
        .filter(|tok| !is_stopword(tok) && tok.chars().count() >= 2)
        .collect()
}

fn is_standing_rule_or_decision(item: &MemoryItem) -> bool {
    let has_rule_tag = item.tags.iter().any(|tag| {
        let trimmed = tag.trim();
        trimmed.eq_ignore_ascii_case("standing_rule")
            || trimmed.eq_ignore_ascii_case("standing-rule")
    });
    has_rule_tag
        || item.kind == MemoryKind::Decision
        || (item.pinned && matches!(item.kind, MemoryKind::Preference | MemoryKind::Procedural))
}

fn memory_overlaps_query_tokens(item: &MemoryItem, query_tokens: &HashSet<String>) -> bool {
    let mut mem_tokens = extract_non_stopword_tokens(&item.title);
    mem_tokens.extend(extract_non_stopword_tokens(&item.content));
    for tag in &item.tags {
        mem_tokens.extend(extract_non_stopword_tokens(tag));
    }
    query_tokens.iter().any(|tok| mem_tokens.contains(tok))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::{
        build_hippo_adjacency, compute_dual_graph_stats, HippoContainmentEdge, HippoDualGraphStats,
        HippoPassageNode, HippoPhraseNode, HippoSynonymEdge, HippoTriple, HIPPO_DUAL_GRAPH_VERSION,
    };
    use tempfile::tempdir;

    fn sample_chunk(id: &str, doc_id: &str, doc_title: &str, text: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: doc_title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "benchmark".to_string(),
            source: "unit-test".to_string(),
            source_path: None,
            section: "architecture".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: text.split_whitespace().count().max(1),
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-06-01T00:00:00Z".to_string(),
            content_hash: format!("hash-{id}"),
        }
    }

    fn build_mini_dual_graph() -> (HippoDualGraph, HashMap<String, BrainChunk>) {
        let chunk_a = sample_chunk(
            "chunk-a",
            "doc-gateway",
            "Orion Gateway Migration",
            "Orion Gateway migrated from LegacyQueue to PulseBroker for lower latency.",
        );
        let chunk_b = sample_chunk(
            "chunk-b",
            "doc-broker",
            "PulseBroker Fault Isolation",
            "PulseBroker uses QuorumWal to prevent split-brain data loss during failover.",
        );

        let mut phrases = vec![
            HippoPhraseNode {
                id: "phrase:orion gateway".to_string(),
                surface: "Orion Gateway".to_string(),
                canonical: "orion gateway".to_string(),
                aliases: vec!["orion".to_string()],
                entity_type: "service".to_string(),
                doc_freq: 1,
                idf_weight: 2.1,
                namespaces: vec!["benchmark".to_string()],
                passage_ids: vec!["passage:chunk-a".to_string()],
                degree: 0,
            },
            HippoPhraseNode {
                id: "phrase:pulsebroker".to_string(),
                surface: "PulseBroker".to_string(),
                canonical: "pulsebroker".to_string(),
                aliases: Vec::new(),
                entity_type: "technology".to_string(),
                doc_freq: 2,
                idf_weight: 1.7,
                namespaces: vec!["benchmark".to_string()],
                passage_ids: vec![
                    "passage:chunk-a".to_string(),
                    "passage:chunk-b".to_string(),
                ],
                degree: 0,
            },
            HippoPhraseNode {
                id: "phrase:quorumwal".to_string(),
                surface: "QuorumWal".to_string(),
                canonical: "quorumwal".to_string(),
                aliases: Vec::new(),
                entity_type: "technology".to_string(),
                doc_freq: 1,
                idf_weight: 2.2,
                namespaces: vec!["benchmark".to_string()],
                passage_ids: vec!["passage:chunk-b".to_string()],
                degree: 0,
            },
        ];

        let passages = vec![
            HippoPassageNode {
                id: "passage:chunk-a".to_string(),
                chunk_id: chunk_a.id.clone(),
                doc_id: chunk_a.doc_id.clone(),
                doc_title: chunk_a.doc_title.clone(),
                source_path: None,
                namespace: "benchmark".to_string(),
                preview: chunk_a.text.clone(),
                tokens: tokenize_normalized(&chunk_a.text),
                token_count: chunk_a.token_estimate,
                timestamp: Some("2026-05-01T00:00:00Z".to_string()),
                phrase_ids: vec![
                    "phrase:orion gateway".to_string(),
                    "phrase:pulsebroker".to_string(),
                ],
                is_superseded: false,
            },
            HippoPassageNode {
                id: "passage:chunk-b".to_string(),
                chunk_id: chunk_b.id.clone(),
                doc_id: chunk_b.doc_id.clone(),
                doc_title: chunk_b.doc_title.clone(),
                source_path: None,
                namespace: "benchmark".to_string(),
                preview: chunk_b.text.clone(),
                tokens: tokenize_normalized(&chunk_b.text),
                token_count: chunk_b.token_estimate,
                timestamp: Some("2026-06-01T00:00:00Z".to_string()),
                phrase_ids: vec![
                    "phrase:pulsebroker".to_string(),
                    "phrase:quorumwal".to_string(),
                ],
                is_superseded: false,
            },
        ];

        let triples = vec![
            HippoTriple {
                id: "triple:0001".to_string(),
                subject_id: "phrase:orion gateway".to_string(),
                subject: "Orion Gateway".to_string(),
                predicate: "MIGRATED_TO".to_string(),
                object_id: "phrase:pulsebroker".to_string(),
                object: "PulseBroker".to_string(),
                passage_id: "passage:chunk-a".to_string(),
                chunk_id: chunk_a.id.clone(),
                doc_id: chunk_a.doc_id.clone(),
                namespace: "benchmark".to_string(),
                confidence: 0.95,
                relation_family: "causal".to_string(),
                temporal_status: "active".to_string(),
                valid_from: Some("2026-05-01T00:00:00Z".to_string()),
                valid_until: None,
            },
            HippoTriple {
                id: "triple:0002".to_string(),
                subject_id: "phrase:pulsebroker".to_string(),
                subject: "PulseBroker".to_string(),
                predicate: "USES".to_string(),
                object_id: "phrase:quorumwal".to_string(),
                object: "QuorumWal".to_string(),
                passage_id: "passage:chunk-b".to_string(),
                chunk_id: chunk_b.id.clone(),
                doc_id: chunk_b.doc_id.clone(),
                namespace: "benchmark".to_string(),
                confidence: 0.92,
                relation_family: "dependency".to_string(),
                temporal_status: "active".to_string(),
                valid_from: Some("2026-06-01T00:00:00Z".to_string()),
                valid_until: None,
            },
        ];

        let synonym_edges = vec![HippoSynonymEdge {
            phrase_a: "phrase:orion gateway".to_string(),
            phrase_b: "phrase:pulsebroker".to_string(),
            similarity: 0.65,
            reason: "token_overlap".to_string(),
        }];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:orion gateway".to_string(),
                passage_id: "passage:chunk-a".to_string(),
                weight: 1.5,
                mentions: 1,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:pulsebroker".to_string(),
                passage_id: "passage:chunk-a".to_string(),
                weight: 1.2,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:pulsebroker".to_string(),
                passage_id: "passage:chunk-b".to_string(),
                weight: 1.5,
                mentions: 1,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:quorumwal".to_string(),
                passage_id: "passage:chunk-b".to_string(),
                weight: 1.4,
                mentions: 1,
                in_title: false,
            },
        ];

        let adjacency = build_hippo_adjacency(
            &mut phrases,
            &passages,
            &triples,
            &synonym_edges,
            &containment_edges,
        );

        let mut graph = HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-06-01T00:00:00Z".to_string(),
            phrases,
            passages,
            triples,
            synonym_edges,
            containment_edges,
            adjacency,
            stats: HippoDualGraphStats::default(),
        };
        graph.stats = compute_dual_graph_stats(&graph, 0);

        let mut chunk_by_id = HashMap::new();
        chunk_by_id.insert(chunk_a.id.clone(), chunk_a);
        chunk_by_id.insert(chunk_b.id.clone(), chunk_b);

        (graph, chunk_by_id)
    }

    #[test]
    fn test_v5_runners_execute_hippo_v2_v3_and_panyaforge_v5_cleanly() {
        let dir = tempdir().expect("create isolated tempdir");
        let bench_paths = StorePaths::from_root(dir.path().to_path_buf());
        let (dual_graph, chunk_by_id) = build_mini_dual_graph();
        let query = "How does Orion Gateway connect to QuorumWal via PulseBroker?";

        let v2 = run_hipporag_v2_faithful(&dual_graph, query, 4, &chunk_by_id)
            .expect("hipporag v2 runner should succeed");
        let v3 = run_hipporag_v3_predicted(&dual_graph, query, 4, &chunk_by_id)
            .expect("hipporag v3 predicted runner should succeed");
        let v5 = run_panyaforge_v5_neuro_hippo(
            &bench_paths,
            &dual_graph,
            None,
            query,
            None,
            4,
            &chunk_by_id,
        )
        .expect("panyaforge v5 neuro-hippo runner should succeed");

        for (label, out) in [("v2", &v2), ("v3", &v3), ("v5", &v5)] {
            assert!(!out.hits.is_empty(), "{label} should return hits");
            assert!(
                out.extra_context.len() >= 2,
                "{label} should include bilingual traces"
            );
            let mut seen = HashSet::new();
            for (idx, hit) in out.hits.iter().enumerate() {
                let expected_rank = idx + 1;
                assert_eq!(hit.rank, expected_rank, "{label} rank mismatch");
                assert_eq!(
                    hit.citation_id,
                    format!("[{expected_rank}]"),
                    "{label} citation_id mismatch"
                );
                assert!(
                    seen.insert(hit.chunk.id.clone()),
                    "{label} returned duplicate chunk id {}",
                    hit.chunk.id
                );
            }
        }

        // Verify fallback chunk synthesis and deduplication when chunk_id is absent.
        let synthetic_hits = vec![
            HippoRetrievalHit {
                rank: 1,
                passage_id: "passage:missing-1".to_string(),
                chunk_id: "missing-1".to_string(),
                doc_id: "doc-missing".to_string(),
                doc_title: "Missing Doc".to_string(),
                namespace: "benchmark".to_string(),
                preview: "Synthesized fallback preview text".to_string(),
                score: 0.9,
                ppr_score: 0.5,
                direct_passage_score: 0.4,
                phrase_bridge_score: 0.1,
                is_superseded: false,
                matched_triples: Vec::new(),
                matched_phrases: vec!["PulseBroker".to_string()],
            },
            HippoRetrievalHit {
                rank: 2,
                passage_id: "passage:missing-1".to_string(),
                chunk_id: "missing-1".to_string(),
                doc_id: "doc-missing".to_string(),
                doc_title: "Missing Doc".to_string(),
                namespace: "benchmark".to_string(),
                preview: "Duplicate entry".to_string(),
                score: 0.8,
                ppr_score: 0.4,
                direct_passage_score: 0.3,
                phrase_bridge_score: 0.1,
                is_superseded: false,
                matched_triples: Vec::new(),
                matched_phrases: Vec::new(),
            },
        ];
        let mapped = hippo_hits_to_rag_hits(&synthetic_hits, &chunk_by_id, 5);
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].rank, 1);
        assert_eq!(mapped[0].citation_id, "[1]");
        assert_eq!(mapped[0].chunk.id, "missing-1");
        assert_eq!(mapped[0].chunk.doc_id, "doc-missing");
        assert_eq!(mapped[0].chunk.doc_title, "Missing Doc");
        assert_eq!(mapped[0].chunk.text, "Synthesized fallback preview text");
        assert!((mapped[0].score - 0.9).abs() < f64::EPSILON);
        assert!((mapped[0].graph_score - 0.5).abs() < f64::EPSILON);
        assert!((mapped[0].bm25_score - 0.4).abs() < f64::EPSILON);

        // Verify zero disk mutations on the isolated store directory.
        assert!(
            std::fs::read_dir(dir.path())
                .expect("read tempdir")
                .next()
                .is_none(),
            "runners must not mutate disk"
        );
    }
}
