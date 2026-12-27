//! Pure-Rust RAGAS-inspired evaluation for Hybrid RAG and GraphRAG pipelines.
//!
//! Computes deterministic, bounded `[0.0, 1.0]` retrieval and grounding metrics
//! (Recall@k, Precision@k, MRR, NDCG@k, Faithfulness, Answer Relevance,
//! Citation Accuracy, and Graph Entity Coverage), auto-generates zero-label
//! self-evaluation cases from existing Second Brain chunks, and persists the
//! latest evaluation report atomically to `paths.evals / "latest_rag_eval.json"`
//! along with a bounded JSONL history in `paths.evals / "rag_eval_history.jsonl"`.

use crate::brain::ingest::load_chunks;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{
    BrainChunk, BrainDocKind, GraphClaim, GraphCommunity, GraphEntity, GraphQueryRequest,
    KnowledgeGraphSnapshot, PackedCitation, PackedContext, RagEvalCase, RagEvalCaseScore,
    RagEvalReport, RagHit, RagQueryRequest, RetrievalMode,
};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::graphrag::extractor::extract_query_entities;
use crate::graphrag::hippo::{
    query_hippo_conductance_scoped, query_hippo_multiresolution_scoped, query_hippo_scoped,
    ConductanceQueryRequest, HippoQueryRequest, HippoRetrievalHit, HippoRetrievalMode,
    PatternCompletionConfig, SupernodeConfig,
};
use crate::graphrag::search::query_graph_scoped;
use crate::graphrag::{load_or_build_graph_read_only, query_graphrag};
use crate::rag::bm25::Bm25Index;
use crate::rag::{query_rag, query_rag_agentic_scoped, AgenticRagRequest, Wave2PprRequest};
use crate::rag::retriever::{chunk_allowed_in_scopes, retrieve_scoped};
use crate::rag::tokenizer::tokenize;
use crate::rag::vector::VectorIndex;
use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};

const LATEST_RAG_EVAL_FILE: &str = "latest_rag_eval.json";
const RAG_EVAL_HISTORY_FILE: &str = "rag_eval_history.jsonl";
const MAX_RAG_EVAL_HISTORY: usize = 50;
const MAX_RAG_EVAL_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_EVAL_TOP_K: usize = 100;
const MAX_SELF_EVAL_CASES: usize = 200;
const SCOPED_LOCAL_EMBEDDING_DIM: usize = 256;
const EVAL_DELTA_EPSILON: f64 = 0.005;
const EVAL_SINGLE_METRIC_THRESHOLD: f64 = 0.02;
const MAX_SELF_EVAL_TITLE_CHARS: usize = 80;
const MAX_SELF_EVAL_KEYWORDS: usize = 5;
const MAX_SELF_EVAL_QUERY_KEYWORDS: usize = 4;
const MAX_REFERENCE_SNIPPET_CHARS: usize = 240;
const MAX_MARKDOWN_QUERY_CHARS: usize = 64;
const ALL_RETRIEVAL_MODES: [RetrievalMode; 6] = [
    RetrievalMode::Bm25,
    RetrievalMode::Vector,
    RetrievalMode::Hybrid,
    RetrievalMode::GraphLocal,
    RetrievalMode::GraphGlobal,
    RetrievalMode::GraphHybrid,
];
const HIPPO_ABLATION_MODES: [&str; 4] = [
    "hippo_v2",
    "hippo_conductance",
    "hippo_multires",
    "hippo_wave2",
];

const EN_STOPWORDS: &[&str] = &[
    "about", "after", "again", "against", "all", "also", "and", "any", "are", "because", "been",
    "before", "being", "between", "both", "but", "can", "could", "did", "does", "doing", "done",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having",
    "here", "how", "into", "its", "just", "more", "most", "not", "now", "off", "once", "only",
    "other", "our", "out", "over", "own", "same", "should", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "through", "too", "under",
    "until", "use", "used", "using", "very", "was", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "within", "without", "would", "you", "your",
];

const TH_STOPWORDS: &[&str] = &[
    "การ",
    "กับ",
    "ก็",
    "ของ",
    "ขึ้น",
    "ความ",
    "คือ",
    "จะ",
    "จาก",
    "ซึ่ง",
    "ด้วย",
    "ตาม",
    "แต่",
    "ถ้า",
    "ที่",
    "นั้น",
    "นี้",
    "บน",
    "ไป",
    "เป็น",
    "เพื่อ",
    "มาก",
    "มา",
    "มี",
    "ไม่",
    "ยัง",
    "ลง",
    "ว่า",
    "หรือ",
    "อยู่",
    "อย่าง",
    "และ",
    "ให้",
    "ได้",
    "โดย",
];

struct RetrievedEvidence {
    hits: Vec<RagHit>,
    packed_context: PackedContext,
    matched_entities: Vec<GraphEntity>,
    matched_communities: Vec<GraphCommunity>,
    claims: Vec<GraphClaim>,
    synthesis_text: Option<String>,
}

#[inline]
fn clamp_unit(v: f64) -> f64 {
    if v.is_finite() {
        let clamped = v.clamp(0.0, 1.0);
        if clamped == 0.0 {
            0.0
        } else {
            clamped
        }
    } else {
        0.0
    }
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 || !v.is_finite() {
        0.0
    } else {
        v
    }
}

#[inline]
fn sanitize_top_k(top_k: usize) -> usize {
    top_k.clamp(1, MAX_EVAL_TOP_K)
}

fn sanitize_case_score(score: &mut RagEvalCaseScore) {
    score.recall_at_k = clamp_unit(score.recall_at_k);
    score.precision_at_k = clamp_unit(score.precision_at_k);
    score.mrr = clamp_unit(score.mrr);
    score.ndcg_at_k = clamp_unit(score.ndcg_at_k);
    score.faithfulness = clamp_unit(score.faithfulness);
    score.answer_relevance = clamp_unit(score.answer_relevance);
    score.citation_accuracy = clamp_unit(score.citation_accuracy);
    score.graph_entity_coverage = clamp_unit(score.graph_entity_coverage);
}

fn sanitize_eval_report(report: &mut RagEvalReport) {
    report.mean_recall_at_k = clamp_unit(report.mean_recall_at_k);
    report.mean_precision_at_k = clamp_unit(report.mean_precision_at_k);
    report.mean_mrr = clamp_unit(report.mean_mrr);
    report.mean_ndcg_at_k = clamp_unit(report.mean_ndcg_at_k);
    report.mean_faithfulness = clamp_unit(report.mean_faithfulness);
    report.mean_answer_relevance = clamp_unit(report.mean_answer_relevance);
    report.mean_citation_accuracy = clamp_unit(report.mean_citation_accuracy);
    report.mean_graph_entity_coverage = clamp_unit(report.mean_graph_entity_coverage);
    for case in &mut report.cases {
        sanitize_case_score(case);
    }
}

fn aggregate_eval_report(
    mode: RetrievalMode,
    effective_k: usize,
    scores: Vec<RagEvalCaseScore>,
) -> RagEvalReport {
    let mut sum_recall = 0.0;
    let mut sum_precision = 0.0;
    let mut sum_mrr = 0.0;
    let mut sum_ndcg = 0.0;
    let mut sum_faithfulness = 0.0;
    let mut sum_relevance = 0.0;
    let mut sum_citation = 0.0;
    let mut sum_entity_cov = 0.0;

    for score in &scores {
        sum_recall += score.recall_at_k;
        sum_precision += score.precision_at_k;
        sum_mrr += score.mrr;
        sum_ndcg += score.ndcg_at_k;
        sum_faithfulness += score.faithfulness;
        sum_relevance += score.answer_relevance;
        sum_citation += score.citation_accuracy;
        sum_entity_cov += score.graph_entity_coverage;
    }

    let total_cases = scores.len();
    let mean = |sum: f64| {
        if total_cases == 0 {
            0.0
        } else {
            clamp_unit(sum / total_cases as f64)
        }
    };

    RagEvalReport {
        mode,
        top_k: effective_k,
        total_cases,
        mean_recall_at_k: mean(sum_recall),
        mean_precision_at_k: mean(sum_precision),
        mean_mrr: mean(sum_mrr),
        mean_ndcg_at_k: mean(sum_ndcg),
        mean_faithfulness: mean(sum_faithfulness),
        mean_answer_relevance: mean(sum_relevance),
        mean_citation_accuracy: mean(sum_citation),
        mean_graph_entity_coverage: mean(sum_entity_cov),
        cases: scores,
        evaluated_at: Utc::now().to_rfc3339(),
    }
}

fn evaluate_rag_cases_report(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    mode: RetrievalMode,
    top_k: usize,
) -> Result<RagEvalReport> {
    let effective_k = sanitize_top_k(top_k);
    let mut scores = Vec::with_capacity(cases.len());

    for case in cases {
        let evidence = retrieve_for_case(paths, &case.query, mode, effective_k)?;
        let query_entities = extract_query_entities(&case.query);
        scores.push(score_case_retrieval(
            case,
            &evidence,
            &query_entities,
            effective_k,
        ));
    }

    Ok(aggregate_eval_report(mode, effective_k, scores))
}

struct ScopedEvalContext<'a> {
    paths: &'a StorePaths,
    scoped_chunks: &'a [BrainChunk],
    scopes: &'a [String],
    bm25: Option<&'a Bm25Index>,
    vectors: Option<&'a VectorIndex>,
    snapshot: Option<&'a KnowledgeGraphSnapshot>,
}

/// Evaluates `cases` strictly within `allowed_scopes` without mutating
/// persisted global evaluation artifacts.
///
/// - When `allowed_scopes` is `None`, delegates directly to
///   [`evaluate_rag_cases_report`].
/// - When `allowed_scopes` is `Some(scopes)`, loads corpus chunks, filters them
///   strictly via [`chunk_allowed_in_scopes`], runs per-case retrieval using
///   [`retrieve_scoped`] (for BM25/Vector/Hybrid) or [`query_graph_scoped`]
///   (for GraphRAG modes), and computes all 8 finite `[0.0, 1.0]` metrics
///   strictly within `allowed_scopes`.
pub fn evaluate_rag_cases_scoped(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    mode: RetrievalMode,
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<RagEvalReport> {
    let Some(scopes) = allowed_scopes else {
        return evaluate_rag_cases_report(paths, cases, mode, top_k);
    };

    let effective_k = sanitize_top_k(top_k);
    let all_chunks =
        load_chunks(paths).context("failed to load Second Brain chunks for scoped eval")?;
    let scoped_chunks: Vec<BrainChunk> = all_chunks
        .into_iter()
        .filter(|chunk| chunk_allowed_in_scopes(chunk, scopes))
        .collect();

    let (bm25, vectors, snapshot) = match mode {
        RetrievalMode::Bm25 | RetrievalMode::Vector | RetrievalMode::Hybrid => {
            let (bm25, vectors) = if scoped_chunks.is_empty() || cases.is_empty() {
                (Bm25Index::default(), VectorIndex::default())
            } else {
                (
                    Bm25Index::build(&scoped_chunks),
                    VectorIndex::build_local(&scoped_chunks, SCOPED_LOCAL_EMBEDDING_DIM),
                )
            };
            (Some(bm25), Some(vectors), None)
        }
        RetrievalMode::GraphLocal | RetrievalMode::GraphGlobal | RetrievalMode::GraphHybrid => {
            let snapshot = if scoped_chunks.is_empty() || cases.is_empty() {
                KnowledgeGraphSnapshot::default()
            } else {
                load_or_build_graph_read_only(paths)
                    .context("failed to load knowledge graph for scoped eval")?
            };
            (None, None, Some(snapshot))
        }
    };

    let ctx = ScopedEvalContext {
        paths,
        scoped_chunks: &scoped_chunks,
        scopes,
        bm25: bm25.as_ref(),
        vectors: vectors.as_ref(),
        snapshot: snapshot.as_ref(),
    };

    let mut scores = Vec::with_capacity(cases.len());

    for case in cases {
        let evidence = retrieve_for_case_scoped(&ctx, &case.query, mode, effective_k)?;
        let query_entities = extract_query_entities(&case.query);
        scores.push(score_case_retrieval(
            case,
            &evidence,
            &query_entities,
            effective_k,
        ));
    }

    Ok(aggregate_eval_report(mode, effective_k, scores))
}

/// Evaluates `cases` using PanyaForge's Beyond-Paper Agentic Multi-Hop Planner
/// and ColBERT-style MaxSim Reranker (with optional RAPTOR summaries) under strict
/// fail-closed guest scope narrowing, returning standard bounded `[0.0, 1.0]`
/// RAGAS retrieval & grounding metrics for direct comparison against baseline modes.
pub fn evaluate_agentic_reranked_mode(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<RagEvalReport> {
    let effective_k = sanitize_top_k(top_k);
    let fail_closed = allowed_scopes
        .is_some_and(|scopes| scopes.iter().all(|scope| scope.trim().is_empty()));

    let mut scores = Vec::with_capacity(cases.len());

    for case in cases {
        let evidence = if fail_closed {
            RetrievedEvidence {
                hits: Vec::new(),
                packed_context: PackedContext::default(),
                matched_entities: Vec::new(),
                matched_communities: Vec::new(),
                claims: Vec::new(),
                synthesis_text: None,
            }
        } else {
            let req = AgenticRagRequest {
                query: case.query.clone(),
                top_k: effective_k,
                max_hops: 2,
                namespace: None,
                max_context_tokens: 2048,
                use_maxsim_rerank: true,
                use_raptor_context: true,
            };
            let mut resp = query_rag_agentic_scoped(paths, &req, allowed_scopes)
                .context("Agentic reranked RAG query failed during evaluation")?;
            resp.hits.truncate(effective_k);
            let synthesis_text = if resp.raptor_summaries.is_empty() {
                None
            } else {
                Some(resp.raptor_summaries.join("\n"))
            };
            RetrievedEvidence {
                hits: resp.hits,
                packed_context: resp.packed_context,
                matched_entities: Vec::new(),
                matched_communities: Vec::new(),
                claims: Vec::new(),
                synthesis_text,
            }
        };

        let query_entities = extract_query_entities(&case.query);
        scores.push(score_case_retrieval(
            case,
            &evidence,
            &query_entities,
            effective_k,
        ));
    }

    Ok(aggregate_eval_report(
        RetrievalMode::Hybrid,
        effective_k,
        scores,
    ))
}

fn hippo_hits_to_evidence(
    hippo_hits: &[HippoRetrievalHit],
    chunk_by_id: &HashMap<String, BrainChunk>,
    allowed_scopes: Option<&[String]>,
    effective_k: usize,
) -> RetrievedEvidence {
    let mut hits = Vec::with_capacity(hippo_hits.len().min(effective_k));
    let mut citations = Vec::with_capacity(hippo_hits.len().min(effective_k));
    let mut packed_lines = Vec::with_capacity(hippo_hits.len().min(effective_k));

    for hit in hippo_hits {
        if hits.len() >= effective_k {
            break;
        }
        let chunk = if let Some(existing) = chunk_by_id.get(&hit.chunk_id) {
            existing.clone()
        } else {
            let fallback = BrainChunk {
                id: hit.chunk_id.clone(),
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
                token_estimate: hit.preview.split_whitespace().count(),
                char_start: 0,
                char_end: hit.preview.len(),
                tags: Vec::new(),
                created_at: String::new(),
                content_hash: String::new(),
            };
            if let Some(scopes) = allowed_scopes {
                if !chunk_allowed_in_scopes(&fallback, scopes) {
                    continue;
                }
            }
            fallback
        };

        let rank = hits.len() + 1;
        let citation_id = format!("[{rank}]");
        let score = if hit.score.is_finite() { hit.score } else { 0.0 };
        let vector_score = if hit.direct_passage_score.is_finite() {
            hit.direct_passage_score
        } else {
            0.0
        };
        let graph_score = if hit.ppr_score.is_finite() {
            hit.ppr_score
        } else {
            0.0
        };

        packed_lines.push(format!("{citation_id} {}: {}", chunk.doc_title, chunk.text));
        citations.push(PackedCitation {
            citation_id: citation_id.clone(),
            chunk_id: chunk.id.clone(),
            doc_id: chunk.doc_id.clone(),
            title: chunk.doc_title.clone(),
            source: chunk.source.clone(),
            section: chunk.section.clone(),
            score,
        });
        hits.push(RagHit {
            rank,
            chunk,
            score,
            bm25_score: 0.0,
            vector_score,
            graph_score,
            citation_id,
            matched_terms: hit.matched_phrases.clone(),
        });
    }

    let packed_text = packed_lines.join("\n");
    let token_estimate = packed_text.split_whitespace().count();
    let chunks_included = hits.len();
    RetrievedEvidence {
        hits,
        packed_context: PackedContext {
            text: packed_text,
            token_estimate,
            budget_tokens: 2048,
            chunks_included,
            citations,
        },
        matched_entities: Vec::new(),
        matched_communities: Vec::new(),
        claims: Vec::new(),
        synthesis_text: None,
    }
}

fn evaluate_hippo_cases_with<F>(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    top_k: usize,
    allowed_scopes: Option<&[String]>,
    mut fetch_hits: F,
) -> Result<RagEvalReport>
where
    F: FnMut(&str, usize) -> Result<Vec<HippoRetrievalHit>>,
{
    let effective_k = sanitize_top_k(top_k);
    let fail_closed = allowed_scopes
        .is_some_and(|scopes| scopes.iter().all(|scope| scope.trim().is_empty()));

    let chunk_by_id: HashMap<String, BrainChunk> = if fail_closed || cases.is_empty() {
        HashMap::new()
    } else {
        load_chunks(paths)
            .context("failed to load Second Brain chunks for hippo eval")?
            .into_iter()
            .filter(|chunk| match allowed_scopes {
                Some(scopes) => chunk_allowed_in_scopes(chunk, scopes),
                None => true,
            })
            .map(|chunk| (chunk.id.clone(), chunk))
            .collect()
    };

    let mut scores = Vec::with_capacity(cases.len());

    for case in cases {
        let evidence = if fail_closed || case.query.trim().is_empty() {
            RetrievedEvidence {
                hits: Vec::new(),
                packed_context: PackedContext::default(),
                matched_entities: Vec::new(),
                matched_communities: Vec::new(),
                claims: Vec::new(),
                synthesis_text: None,
            }
        } else {
            let hits = fetch_hits(&case.query, effective_k)?;
            hippo_hits_to_evidence(&hits, &chunk_by_id, allowed_scopes, effective_k)
        };

        let query_entities = extract_query_entities(&case.query);
        scores.push(score_case_retrieval(
            case,
            &evidence,
            &query_entities,
            effective_k,
        ));
    }

    Ok(aggregate_eval_report(
        RetrievalMode::GraphHybrid,
        effective_k,
        scores,
    ))
}

/// Evaluates `cases` using the Neuro-Hippocampal Dual-Graph retrieval engine
/// (`HippoRetrievalMode::HippoV2Faithful` or `HippoRetrievalMode::PanyaForgeEnhanced`)
/// under strict fail-closed scope narrowing without writing evaluation artifacts
/// to disk.
pub fn evaluate_hippo_mode_scoped(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    mode: HippoRetrievalMode,
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<RagEvalReport> {
    evaluate_hippo_cases_with(paths, cases, top_k, allowed_scopes, |query, effective_k| {
        let req = HippoQueryRequest {
            query: query.to_string(),
            mode,
            top_k: effective_k,
            ..Default::default()
        };
        let resp = query_hippo_scoped(paths, &req, allowed_scopes)
            .with_context(|| format!("Hippo dual-graph query failed for mode {}", mode.as_str()))?;
        Ok(resp.hits)
    })
}

/// Evaluates `cases` using Phase 43 Relation-Typed Bi-Temporal Conductance +
/// Pattern Separation retrieval under strict fail-closed scope narrowing
/// without writing graph or evaluation artifacts to disk.
pub fn evaluate_hippo_conductance_mode_scoped(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<RagEvalReport> {
    evaluate_hippo_cases_with(paths, cases, top_k, allowed_scopes, |query, effective_k| {
        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: query.to_string(),
                top_k: effective_k,
                ..Default::default()
            },
            ..Default::default()
        };
        let cresp = query_hippo_conductance_scoped(paths, &req, allowed_scopes)
            .context("Hippo conductance query failed")?;
        Ok(cresp.response.hits)
    })
}

/// Evaluates `cases` using Phase 44 Multi-Resolution Community Supernodes +
/// CA3 Pattern Completion retrieval under strict fail-closed scope narrowing
/// without writing graph or evaluation artifacts to disk.
pub fn evaluate_hippo_multires_mode_scoped(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<RagEvalReport> {
    evaluate_hippo_cases_with(paths, cases, top_k, allowed_scopes, |query, effective_k| {
        let creq = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: query.to_string(),
                top_k: effective_k,
                ..Default::default()
            },
            ..Default::default()
        };
        let (cresp, _overlay) = query_hippo_multiresolution_scoped(
            paths,
            &creq,
            &SupernodeConfig::default(),
            &PatternCompletionConfig::default(),
            allowed_scopes,
        )
        .context("Hippo multiresolution query failed")?;
        Ok(cresp.response.hits)
    })
}

/// Evaluates `cases` using Phase 46 Evidence-Sufficiency Wave-2 Inhibitory
/// Re-Seeded PPR retrieval under strict fail-closed scope narrowing without
/// writing graph or evaluation artifacts to disk.
pub fn evaluate_hippo_wave2_mode_scoped(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<RagEvalReport> {
    evaluate_hippo_cases_with(paths, cases, top_k, allowed_scopes, |query, effective_k| {
        let w2_req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: query.to_string(),
                    top_k: effective_k,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let resp = crate::rag::query_wave2_hippo_scoped(paths, &w2_req, allowed_scopes)
            .context("Hippo Wave-2 inhibitory PPR query failed")?;
        Ok(resp.hits)
    })
}

/// Dispatches single-mode scoped RAG evaluation by mode name string,
/// supporting the 6 standard [`RetrievalMode`] variants (`bm25`, `vector`,
/// `hybrid`, `graph_local`, `graph_global`, `graph_hybrid`),
/// `agentic_maxsim`, Phase 42 Neuro-Hippocampal dual-graph modes
/// (`hippo_v2`, `hippo_enhanced`), Phase 43 relation-typed conductance
/// (`hippo_conductance`), Phase 44 multi-resolution community supernodes and
/// CA3 pattern completion (`hippo_multires`), Phase 45 Hebbian synaptic
/// plasticity (`hippo_plasticity`), and Phase 46 Evidence-Sufficiency Wave-2
/// inhibitory PPR (`hippo_wave2`).
pub fn evaluate_mode_by_name_scoped(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    mode_name: &str,
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<RagEvalReport> {
    match mode_name
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
        .as_str()
    {
        "bm25" | "keyword" | "lexical" => {
            evaluate_rag_cases_scoped(paths, cases, RetrievalMode::Bm25, top_k, allowed_scopes)
        }
        "vector" | "dense" | "semantic" => {
            evaluate_rag_cases_scoped(paths, cases, RetrievalMode::Vector, top_k, allowed_scopes)
        }
        "hybrid" => {
            evaluate_rag_cases_scoped(paths, cases, RetrievalMode::Hybrid, top_k, allowed_scopes)
        }
        "graph_local" | "local" => evaluate_rag_cases_scoped(
            paths,
            cases,
            RetrievalMode::GraphLocal,
            top_k,
            allowed_scopes,
        ),
        "graph_global" | "global" => evaluate_rag_cases_scoped(
            paths,
            cases,
            RetrievalMode::GraphGlobal,
            top_k,
            allowed_scopes,
        ),
        "graph_hybrid" | "drift" | "graphrag" | "graph" => evaluate_rag_cases_scoped(
            paths,
            cases,
            RetrievalMode::GraphHybrid,
            top_k,
            allowed_scopes,
        ),
        "agentic_maxsim" | "agentic" => {
            evaluate_agentic_reranked_mode(paths, cases, top_k, allowed_scopes)
        }
        "hippo_v2" | "hipporag_v2" | "hippo_v2_faithful" => evaluate_hippo_mode_scoped(
            paths,
            cases,
            HippoRetrievalMode::HippoV2Faithful,
            top_k,
            allowed_scopes,
        ),
        "hippo_enhanced" | "panya_forge_enhanced" | "hippo" => evaluate_hippo_mode_scoped(
            paths,
            cases,
            HippoRetrievalMode::PanyaForgeEnhanced,
            top_k,
            allowed_scopes,
        ),
        "hippo_conductance" | "conductance" => {
            evaluate_hippo_conductance_mode_scoped(paths, cases, top_k, allowed_scopes)
        }
        "hippo_multires" | "multires" | "hippo_plasticity" | "plasticity" => {
            evaluate_hippo_multires_mode_scoped(paths, cases, top_k, allowed_scopes)
        }
        "hippo_wave2" | "wave2" => {
            evaluate_hippo_wave2_mode_scoped(paths, cases, top_k, allowed_scopes)
        }
        other => anyhow::bail!("unsupported evaluation retrieval mode: {other}"),
    }
}

/// Evaluates `cases` across the 4 progressive Neuro-Hippocampal retrieval
/// generations (`hippo_v2`, `hippo_conductance`, `hippo_multires`,
/// `hippo_wave2`) in deterministic order under strict fail-closed scope
/// narrowing via [`narrow_scopes`] without writing graph or evaluation
/// artifacts to disk.
pub fn run_hippo_ablation_matrix_scoped(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    top_k: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<(String, RagEvalReport)>> {
    let effective_scopes = narrow_scopes(None, allowed_scopes)?;
    let mut results = Vec::with_capacity(HIPPO_ABLATION_MODES.len());
    for mode_name in HIPPO_ABLATION_MODES {
        let report = evaluate_mode_by_name_scoped(
            paths,
            cases,
            mode_name,
            top_k,
            effective_scopes.as_deref(),
        )
        .with_context(|| format!("Hippo ablation matrix failed for mode {mode_name}"))?;
        results.push((mode_name.to_string(), report));
    }
    Ok(results)
}

fn reject_symlink_path(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!("refusing to access symlink path {}", path.display());
            }
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(|| format!("failed to inspect path {}", path.display())),
    }
}

fn read_regular_eval_file_bounded(paths: &StorePaths, path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::symlink_metadata(&paths.evals) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "refusing to read from symlink evals directory {}",
                    paths.evals.display()
                );
            }
            if !meta.file_type().is_dir() {
                anyhow::bail!("evals path is not a directory: {}", paths.evals.display());
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!("failed to inspect evals directory {}", paths.evals.display())
            });
        }
    }

    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!("refusing to read symlink eval file {}", path.display());
            }
            if !meta.file_type().is_file() {
                anyhow::bail!("refusing to read non-regular eval file {}", path.display());
            }
            if meta.len() > MAX_RAG_EVAL_FILE_BYTES {
                anyhow::bail!(
                    "eval file {} exceeds max size of {} bytes",
                    path.display(),
                    MAX_RAG_EVAL_FILE_BYTES
                );
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to inspect eval file {}", path.display()));
        }
    }

    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to open eval file {}", path.display()));
        }
    };

    if file
        .metadata()
        .is_ok_and(|meta| !meta.file_type().is_file() || meta.len() > MAX_RAG_EVAL_FILE_BYTES)
    {
        anyhow::bail!(
            "eval file {} is non-regular or exceeds max size of {} bytes",
            path.display(),
            MAX_RAG_EVAL_FILE_BYTES
        );
    }

    let mut bytes = Vec::new();
    file.take(MAX_RAG_EVAL_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read eval file {}", path.display()))?;
    if bytes.len() as u64 > MAX_RAG_EVAL_FILE_BYTES {
        anyhow::bail!(
            "eval file {} exceeds max size of {} bytes",
            path.display(),
            MAX_RAG_EVAL_FILE_BYTES
        );
    }

    Ok(Some(bytes))
}

/// Evaluates `cases` against the Second Brain using the specified [`RetrievalMode`]
/// and `top_k`, returning a [`RagEvalReport`], persisting it atomically to
/// `paths.evals / "latest_rag_eval.json"`, and appending a compact snapshot to
/// `paths.evals / "rag_eval_history.jsonl"` (bounded to the latest 50 entries).
pub fn evaluate_rag_cases(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    mode: RetrievalMode,
    top_k: usize,
) -> Result<RagEvalReport> {
    reject_symlink_path(&paths.evals)?;
    let out_path = paths.evals.join(LATEST_RAG_EVAL_FILE);
    reject_symlink_path(&out_path)?;
    reject_symlink_path(&rag_eval_history_path(paths))?;

    let report = evaluate_rag_cases_report(paths, cases, mode, top_k)?;

    reject_symlink_path(&paths.evals)?;
    reject_symlink_path(&out_path)?;
    let bytes = serde_json::to_vec_pretty(&report).context("failed to serialize RagEvalReport")?;
    atomic_write(&out_path, &bytes)
        .with_context(|| format!("failed to write RAG eval report to {}", out_path.display()))?;

    append_rag_eval_history(paths, &report)?;

    Ok(report)
}

/// Evaluates the same `cases` (or auto-generates up to 12 self-evaluation cases when
/// `cases` is empty) across all 6 [`RetrievalMode`] variants, ranks them by composite
/// score (`0.35 * mean_ndcg_at_k + 0.25 * mean_mrr + 0.20 * mean_recall_at_k + 0.20 * mean_faithfulness`),
/// and returns structured JSON identifying the winning `best_mode`.
pub fn compare_retrieval_modes(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    top_k: usize,
) -> Result<serde_json::Value> {
    let effective_k = sanitize_top_k(top_k);
    let owned_cases = if cases.is_empty() {
        generate_self_eval_cases(paths, 12)?
    } else {
        Vec::new()
    };
    let eval_cases = if cases.is_empty() {
        owned_cases.as_slice()
    } else {
        cases
    };

    let mut ranked: Vec<(usize, f64, RagEvalReport)> =
        Vec::with_capacity(ALL_RETRIEVAL_MODES.len());
    for (order, mode) in ALL_RETRIEVAL_MODES.into_iter().enumerate() {
        let report = evaluate_rag_cases_report(paths, eval_cases, mode, effective_k)?;
        let composite_score = clamp_unit(
            0.35 * report.mean_ndcg_at_k
                + 0.25 * report.mean_mrr
                + 0.20 * report.mean_recall_at_k
                + 0.20 * report.mean_faithfulness,
        );
        ranked.push((order, composite_score, report));
    }

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let best_mode = ranked
        .first()
        .map_or("hybrid", |(_, _, report)| report.mode.as_str());

    let modes_json: Vec<serde_json::Value> = ranked
        .into_iter()
        .map(|(_, composite_score, report)| {
            serde_json::json!({
                "mode": report.mode.as_str(),
                "composite_score": composite_score,
                "mean_recall_at_k": report.mean_recall_at_k,
                "mean_precision_at_k": report.mean_precision_at_k,
                "mean_mrr": report.mean_mrr,
                "mean_ndcg_at_k": report.mean_ndcg_at_k,
                "mean_faithfulness": report.mean_faithfulness,
                "mean_citation_accuracy": report.mean_citation_accuracy,
                "mean_graph_entity_coverage": report.mean_graph_entity_coverage,
            })
        })
        .collect();

    Ok(serde_json::json!({
        "top_k": effective_k,
        "total_cases": eval_cases.len(),
        "best_mode": best_mode,
        "modes": modes_json,
    }))
}

/// Evaluates all 7 retrieval modes — the 6 standard [`RetrievalMode`] variants
/// (`bm25`, `vector`, `hybrid`, `graph_local`, `graph_global`, `graph_hybrid`)
/// plus `agentic_maxsim` — on up to `max_cases.clamp(1, 32)` deduplicated
/// self-eval and feedback eval cases from the store at `top_k = 5`, returning a
/// structured JSON summary with `case_count`, `modes` (ranked descending by
/// `overall_score`), and `best_mode`.
pub fn compare_all_seven_modes_summary(
    paths: &StorePaths,
    max_cases: usize,
) -> Result<serde_json::Value> {
    let capped_cases = max_cases.clamp(1, 32);
    let self_cases = generate_self_eval_cases(paths, capped_cases)?;
    let feedback_cases =
        generate_feedback_eval_cases(paths, None, capped_cases).unwrap_or_default();

    let mut seen_queries: HashSet<String> = HashSet::new();
    let mut cases: Vec<RagEvalCase> = Vec::with_capacity(capped_cases);
    for case in self_cases.into_iter().chain(feedback_cases) {
        if cases.len() >= capped_cases {
            break;
        }
        let query_key = collapse_whitespace(case.query.trim()).to_lowercase();
        if query_key.is_empty() || !seen_queries.insert(query_key) {
            continue;
        }
        cases.push(case);
    }

    let overall_of = |report: &RagEvalReport| -> f64 {
        let sum = clamp_unit(report.mean_recall_at_k)
            + clamp_unit(report.mean_mrr)
            + clamp_unit(report.mean_ndcg_at_k)
            + clamp_unit(report.mean_faithfulness)
            + clamp_unit(report.mean_answer_relevance)
            + clamp_unit(report.mean_citation_accuracy);
        clamp_unit(sum / 6.0)
    };

    let mut ranked: Vec<(usize, f64, &'static str, RagEvalReport)> =
        Vec::with_capacity(ALL_RETRIEVAL_MODES.len() + 1);
    for (order, mode) in ALL_RETRIEVAL_MODES.into_iter().enumerate() {
        let report = evaluate_rag_cases_scoped(paths, &cases, mode, 5, None)?;
        let overall_score = overall_of(&report);
        ranked.push((order, overall_score, mode.as_str(), report));
    }

    let agentic_report = evaluate_agentic_reranked_mode(paths, &cases, 5, None)?;
    let agentic_overall = overall_of(&agentic_report);
    ranked.push((
        ALL_RETRIEVAL_MODES.len(),
        agentic_overall,
        "agentic_maxsim",
        agentic_report,
    ));

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let best_mode = ranked
        .first()
        .map_or("hybrid", |(_, _, mode_name, _)| *mode_name);

    let modes_json: Vec<serde_json::Value> = ranked
        .into_iter()
        .map(|(_, overall_score, mode_name, report)| {
            serde_json::json!({
                "mode": mode_name,
                "recall_at_k": clamp_unit(report.mean_recall_at_k),
                "mrr": clamp_unit(report.mean_mrr),
                "ndcg_at_k": clamp_unit(report.mean_ndcg_at_k),
                "faithfulness": clamp_unit(report.mean_faithfulness),
                "answer_relevance": clamp_unit(report.mean_answer_relevance),
                "citation_accuracy": clamp_unit(report.mean_citation_accuracy),
                "overall_score": overall_score,
            })
        })
        .collect();

    Ok(serde_json::json!({
        "case_count": cases.len(),
        "modes": modes_json,
        "best_mode": best_mode,
    }))
}

/// Loads the most recently saved [`RagEvalReport`] from `paths.evals / "latest_rag_eval.json"`.
pub fn load_latest_rag_eval(paths: &StorePaths) -> Option<RagEvalReport> {
    let path = paths.evals.join(LATEST_RAG_EVAL_FILE);
    let raw_bytes = read_regular_eval_file_bounded(paths, &path).ok()??;
    let raw = String::from_utf8(raw_bytes).ok()?;
    let trimmed = raw.trim().trim_start_matches('\u{FEFF}').trim();
    let mut report = serde_json::from_str::<RagEvalReport>(trimmed).ok()?;
    sanitize_eval_report(&mut report);
    Some(report)
}

/// Returns the path to the bounded JSONL history of RAG evaluation snapshots.
pub fn rag_eval_history_path(paths: &StorePaths) -> PathBuf {
    paths.evals.join(RAG_EVAL_HISTORY_FILE)
}

fn parse_eval_history_line(raw_line: &[u8]) -> Option<RagEvalReport> {
    let line = std::str::from_utf8(raw_line).ok()?;
    let trimmed = line.trim().trim_start_matches('\u{FEFF}').trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut report = serde_json::from_str::<RagEvalReport>(trimmed).ok()?;
    sanitize_eval_report(&mut report);
    Some(report)
}

/// Loads up to `limit` historical [`RagEvalReport`] snapshots in newest-first
/// order from `paths.evals / "rag_eval_history.jsonl"`, skipping blank,
/// truncated, non-UTF-8, or malformed lines safely.
pub fn load_rag_eval_history(paths: &StorePaths, limit: usize) -> Vec<RagEvalReport> {
    let capped_limit = limit.min(MAX_RAG_EVAL_HISTORY);
    if capped_limit == 0 {
        return Vec::new();
    }
    let path = rag_eval_history_path(paths);
    let Ok(Some(raw)) = read_regular_eval_file_bounded(paths, &path) else {
        return Vec::new();
    };
    raw.split(|&b| b == b'\n')
        .rev()
        .filter_map(parse_eval_history_line)
        .take(capped_limit)
        .collect()
}

fn append_rag_eval_history(paths: &StorePaths, report: &RagEvalReport) -> Result<()> {
    reject_symlink_path(&paths.evals)?;
    let history_path = rag_eval_history_path(paths);
    reject_symlink_path(&history_path)?;
    let mut lines: Vec<String> = match read_regular_eval_file_bounded(paths, &history_path)? {
        Some(raw) => raw
            .split(|&b| b == b'\n')
            .filter_map(|raw_line| {
                let parsed = parse_eval_history_line(raw_line)?;
                serde_json::to_string(&parsed).ok()
            })
            .collect(),
        None => Vec::new(),
    };

    let mut snapshot = report.clone();
    snapshot.cases.clear();
    sanitize_eval_report(&mut snapshot);
    let encoded = serde_json::to_string(&snapshot)
        .context("failed to serialize compact RagEvalReport snapshot")?;
    lines.push(encoded);

    if lines.len() > MAX_RAG_EVAL_HISTORY {
        let excess = lines.len() - MAX_RAG_EVAL_HISTORY;
        lines.drain(..excess);
    }

    let mut payload = lines.join("\n");
    payload.push('\n');
    atomic_write(&history_path, payload.as_bytes()).with_context(|| {
        format!(
            "failed to write RAG eval history to {}",
            history_path.display()
        )
    })
}

/// Regression comparison summary between a baseline [`RagEvalReport`] and a
/// newer [`RagEvalReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagEvalDelta {
    pub recall_delta: f64,
    pub precision_delta: f64,
    pub mrr_delta: f64,
    pub ndcg_delta: f64,
    pub faithfulness_delta: f64,
    pub citation_delta: f64,
    pub entity_coverage_delta: f64,
    pub improved: bool,
    pub regressed: bool,
    pub summary_en: String,
    pub summary_th: String,
}

/// Compares a `previous` baseline [`RagEvalReport`] against a `current` report,
/// computing per-metric deltas, improvement/regression flags, and bilingual
/// EN/TH summaries.
pub fn compare_eval_reports(previous: &RagEvalReport, current: &RagEvalReport) -> RagEvalDelta {
    let recall_delta =
        normalize_zero(clamp_unit(current.mean_recall_at_k) - clamp_unit(previous.mean_recall_at_k));
    let precision_delta = normalize_zero(
        clamp_unit(current.mean_precision_at_k) - clamp_unit(previous.mean_precision_at_k),
    );
    let mrr_delta = normalize_zero(clamp_unit(current.mean_mrr) - clamp_unit(previous.mean_mrr));
    let ndcg_delta =
        normalize_zero(clamp_unit(current.mean_ndcg_at_k) - clamp_unit(previous.mean_ndcg_at_k));
    let faithfulness_delta = normalize_zero(
        clamp_unit(current.mean_faithfulness) - clamp_unit(previous.mean_faithfulness),
    );
    let citation_delta = normalize_zero(
        clamp_unit(current.mean_citation_accuracy) - clamp_unit(previous.mean_citation_accuracy),
    );
    let entity_coverage_delta = normalize_zero(
        clamp_unit(current.mean_graph_entity_coverage)
            - clamp_unit(previous.mean_graph_entity_coverage),
    );

    let deltas = [
        recall_delta,
        precision_delta,
        mrr_delta,
        ndcg_delta,
        faithfulness_delta,
        citation_delta,
        entity_coverage_delta,
    ];
    let mean_delta = deltas.iter().sum::<f64>() / deltas.len() as f64;
    let core_delta =
        0.35 * ndcg_delta + 0.25 * mrr_delta + 0.20 * recall_delta + 0.20 * faithfulness_delta;
    let has_single_regression = deltas.iter().any(|&d| d <= -EVAL_SINGLE_METRIC_THRESHOLD);
    let has_single_improvement = deltas.iter().any(|&d| d >= EVAL_SINGLE_METRIC_THRESHOLD);

    let regressed = core_delta < -EVAL_DELTA_EPSILON
        || mean_delta < -EVAL_DELTA_EPSILON
        || has_single_regression;
    let improved = !regressed
        && (core_delta > EVAL_DELTA_EPSILON
            || mean_delta > EVAL_DELTA_EPSILON
            || has_single_improvement);

    let mode_pair = format!("{} -> {}", previous.mode.as_str(), current.mode.as_str());
    let (summary_en, summary_th) = if regressed {
        (
            format!(
                "Regression detected ({mode_pair}): recall {recall_delta:+.2}, precision {precision_delta:+.2}, MRR {mrr_delta:+.2}, NDCG {ndcg_delta:+.2}, faithfulness {faithfulness_delta:+.2}, citation {citation_delta:+.2}, entity coverage {entity_coverage_delta:+.2}."
            ),
            format!(
                "พบคุณภาพลดลง ({mode_pair}): recall {recall_delta:+.2}, precision {precision_delta:+.2}, MRR {mrr_delta:+.2}, NDCG {ndcg_delta:+.2}, ความซื่อสัตย์ต่อบริบท {faithfulness_delta:+.2}, การอ้างอิง {citation_delta:+.2}, ความครอบคลุมเอนทิตี {entity_coverage_delta:+.2}"
            ),
        )
    } else if improved {
        (
            format!(
                "Improved ({mode_pair}): recall {recall_delta:+.2}, precision {precision_delta:+.2}, MRR {mrr_delta:+.2}, NDCG {ndcg_delta:+.2}, faithfulness {faithfulness_delta:+.2}, citation {citation_delta:+.2}, entity coverage {entity_coverage_delta:+.2}."
            ),
            format!(
                "คุณภาพดีขึ้น ({mode_pair}): recall {recall_delta:+.2}, precision {precision_delta:+.2}, MRR {mrr_delta:+.2}, NDCG {ndcg_delta:+.2}, ความซื่อสัตย์ต่อบริบท {faithfulness_delta:+.2}, การอ้างอิง {citation_delta:+.2}, ความครอบคลุมเอนทิตี {entity_coverage_delta:+.2}"
            ),
        )
    } else {
        (
            format!(
                "No significant change ({mode_pair}): recall {recall_delta:+.2}, precision {precision_delta:+.2}, MRR {mrr_delta:+.2}, NDCG {ndcg_delta:+.2}, faithfulness {faithfulness_delta:+.2}, citation {citation_delta:+.2}, entity coverage {entity_coverage_delta:+.2}."
            ),
            format!(
                "ไม่มีการเปลี่ยนแปลงอย่างมีนัยสำคัญ ({mode_pair}): recall {recall_delta:+.2}, precision {precision_delta:+.2}, MRR {mrr_delta:+.2}, NDCG {ndcg_delta:+.2}, ความซื่อสัตย์ต่อบริบท {faithfulness_delta:+.2}, การอ้างอิง {citation_delta:+.2}, ความครอบคลุมเอนทิตี {entity_coverage_delta:+.2}"
            ),
        )
    };

    RagEvalDelta {
        recall_delta,
        precision_delta,
        mrr_delta,
        ndcg_delta,
        faithfulness_delta,
        citation_delta,
        entity_coverage_delta,
        improved,
        regressed,
        summary_en,
        summary_th,
    }
}

/// Actionable bilingual diagnostic emitted from a [`RagEvalReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalDiagnostic {
    pub severity: String,
    pub category: String,
    pub query: Option<String>,
    pub message_en: String,
    pub message_th: String,
    pub action: String,
}

/// Inspects a [`RagEvalReport`] and emits concrete bilingual diagnostics and
/// actionable recommendations for retrieval misses, hallucination risks,
/// invalid citations, sparse knowledge-graph coverage, or overall health.
pub fn diagnose_eval_report(report: &RagEvalReport) -> Vec<EvalDiagnostic> {
    let mut diagnostics = Vec::new();
    let mean_recall = clamp_unit(report.mean_recall_at_k);
    let mean_faithfulness = clamp_unit(report.mean_faithfulness);
    let mean_citation = clamp_unit(report.mean_citation_accuracy);
    let mean_graph_coverage = clamp_unit(report.mean_graph_entity_coverage);

    for case in &report.cases {
        if clamp_unit(case.recall_at_k) <= 0.0 {
            diagnostics.push(EvalDiagnostic {
                severity: "error".to_string(),
                category: "retrieval".to_string(),
                query: Some(case.query.clone()),
                message_en: format!(
                    "Zero recall for query \"{}\" (mode={}, top_k={}): no expected documents or keywords were retrieved. Check ingestion, raise top_k, or switch to hybrid/graph_hybrid retrieval.",
                    case.query,
                    report.mode.as_str(),
                    report.top_k
                ),
                message_th: format!(
                    "ไม่พบเอกสารหรือคำสำคัญที่คาดหวังสำหรับคำค้น \"{}\" (โหมด={}, top_k={}): recall@k เป็น 0.0 ควรตรวจสอบการนำเข้าเอกสาร เพิ่มค่า top_k หรือเปลี่ยนไปใช้โหมด hybrid หรือ graph_hybrid",
                    case.query,
                    report.mode.as_str(),
                    report.top_k
                ),
                action: format!(
                    "Verify ingestion coverage, raise top_k above {}, or re-run with hybrid/graph_hybrid mode.",
                    report.top_k
                ),
            });
        }
    }

    if mean_faithfulness < 0.5 {
        diagnostics.push(EvalDiagnostic {
            severity: "error".to_string(),
            category: "faithfulness".to_string(),
            query: None,
            message_en: format!(
                "Low mean faithfulness ({mean_faithfulness:.2} < 0.50): elevated hallucination risk because answers are weakly grounded in retrieved context. Use a stricter citation prompt or lower sampling temperature."
            ),
            message_th: format!(
                "ค่าความซื่อสัตย์ต่อบริบทเฉลี่ยต่ำ ({mean_faithfulness:.2} < 0.50): มีความเสี่ยงต่อการแต่งข้อมูลเอง (hallucination) ควรใช้ system prompt ที่บังคับการอ้างอิงให้เข้มงวดขึ้น หรือลดค่า temperature ลง"
            ),
            action: "Use a stricter citation-grounding system prompt and lower model temperature (e.g., 0.0-0.2)."
                .to_string(),
        });
    }

    if mean_citation < 0.8 {
        diagnostics.push(EvalDiagnostic {
            severity: "warning".to_string(),
            category: "citation".to_string(),
            query: None,
            message_en: format!(
                "Low mean citation accuracy ({mean_citation:.2} < 0.80): answers contain invalid or out-of-range [N] citations. Fine-tune with grounded RAG-SFT or RAG-DPO data via `panyaforge bridge export-dataset`."
            ),
            message_th: format!(
                "ความแม่นยำของการอ้างอิงเฉลี่ยต่ำ ({mean_citation:.2} < 0.80): คำตอบมีการอ้างอิง [N] ที่ไม่ถูกต้องหรืออยู่นอกขอบเขต แนะนำให้ปรับจูนโมเดลด้วยชุดข้อมูล RAG-SFT หรือ RAG-DPO ผ่าน `panyaforge bridge export-dataset`"
            ),
            action: "Run `panyaforge bridge export-dataset` to build RAG-SFT or RAG-DPO fine-tuning datasets for accurate [N] citations."
                .to_string(),
        });
    }

    if mean_graph_coverage < 0.5 {
        diagnostics.push(EvalDiagnostic {
            severity: "warning".to_string(),
            category: "graph_coverage".to_string(),
            query: None,
            message_en: format!(
                "Low mean graph entity coverage ({mean_graph_coverage:.2} < 0.50): query entities are sparsely represented in the knowledge graph. Run `panyaforge graph build` to refresh entities and communities."
            ),
            message_th: format!(
                "ความครอบคลุมเอนทิตีในกราฟความรู้เฉลี่ยต่ำ ({mean_graph_coverage:.2} < 0.50): เอนทิตีของคำค้นมีอยู่ในกราฟความรู้น้อยเกินไป แนะนำให้รัน `panyaforge graph build` เพื่อสร้างกราฟความรู้และชุมชนใหม่"
            ),
            action: "Run `panyaforge graph build` to extract entities, relations, and communities."
                .to_string(),
        });
    }

    if diagnostics.is_empty() && mean_recall >= 0.8 && mean_faithfulness >= 0.7 {
        diagnostics.push(EvalDiagnostic {
            severity: "ok".to_string(),
            category: "health".to_string(),
            query: None,
            message_en: format!(
                "Evaluation pipeline is healthy (mode={}, mean_recall_at_k={mean_recall:.2}, mean_faithfulness={mean_faithfulness:.2}, mean_citation_accuracy={mean_citation:.2}, mean_graph_entity_coverage={mean_graph_coverage:.2}).",
                report.mode.as_str()
            ),
            message_th: format!(
                "ผลการประเมิน RAG อยู่ในเกณฑ์ดี (โหมด={}, mean_recall_at_k={mean_recall:.2}, mean_faithfulness={mean_faithfulness:.2}, mean_citation_accuracy={mean_citation:.2}, mean_graph_entity_coverage={mean_graph_coverage:.2})",
                report.mode.as_str()
            ),
            action: "No corrective action needed; keep monitoring retrieval and grounding metrics."
                .to_string(),
        });
    }

    diagnostics
}

fn sanitize_single_line(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    collapse_whitespace(&cleaned)
}

fn escape_markdown_pipes(text: &str) -> String {
    text.replace('\\', "\\\\").replace('|', "\\|")
}

fn sanitize_markdown_code_span(text: &str) -> String {
    escape_markdown_pipes(&sanitize_single_line(text)).replace('`', "'")
}

fn escape_markdown_table_cell(text: &str, max_chars: usize) -> String {
    let collapsed = sanitize_single_line(text);
    let shortened = if collapsed.chars().count() > max_chars {
        let prefix = truncate_chars(&collapsed, max_chars);
        if prefix.len() < collapsed.len() {
            format!("{prefix}…")
        } else {
            prefix
        }
    } else {
        collapsed
    };
    escape_markdown_pipes(&shortened)
}

fn diagnostic_callout_kind(severity: &str) -> &'static str {
    match severity.trim().to_ascii_lowercase().as_str() {
        "error" | "critical" => "CAUTION",
        "warning" | "warn" => "WARNING",
        "ok" => "TIP",
        _ => "NOTE",
    }
}

/// Renders a [`RagEvalReport`] and its [`EvalDiagnostic`] list as a GitHub- and
/// Obsidian-ready bilingual (EN/TH) Markdown report with a summary metrics
/// table, a pipe-escaped/UTF-8-truncated per-case table, and EN/TH diagnostic
/// callouts.
pub fn render_rag_eval_markdown(report: &RagEvalReport, diagnostics: &[EvalDiagnostic]) -> String {
    let mut md = String::new();

    let mode_label = sanitize_markdown_code_span(report.mode.as_str());
    let evaluated_at = sanitize_markdown_code_span(&report.evaluated_at);
    let evaluated_at_display = if evaluated_at.is_empty() {
        "N/A"
    } else {
        evaluated_at.as_str()
    };

    md.push_str("# RAG Evaluation Report / รายงานประเมินผล RAG\n\n");
    let _ = writeln!(md, "- **Mode / โหมด:** `{mode_label}`");
    let _ = writeln!(md, "- **Top-K:** `{}`", report.top_k);
    let _ = writeln!(md, "- **Total Cases / จำนวนเคส:** `{}`", report.total_cases);
    let _ = writeln!(
        md,
        "- **Evaluated At / เวลาประเมิน:** `{evaluated_at_display}`"
    );

    md.push_str("\n## Summary Metrics / สรุปตัวชี้วัด\n\n");
    md.push_str("| Metric | ตัวชี้วัด | Score | Percent |\n");
    md.push_str("| :--- | :--- | ---: | ---: |\n");

    let summary_rows = [
        (
            "Recall@k",
            "ความครอบคลุมการค้นคืน (Recall@k)",
            report.mean_recall_at_k,
        ),
        (
            "Precision@k",
            "ความแม่นยำการค้นคืน (Precision@k)",
            report.mean_precision_at_k,
        ),
        ("MRR", "อันดับเฉลี่ยส่วนกลับ (MRR)", report.mean_mrr),
        (
            "NDCG@k",
            "คุณภาพการจัดอันดับ (NDCG@k)",
            report.mean_ndcg_at_k,
        ),
        (
            "Faithfulness",
            "ความซื่อสัตย์ต่อบริบท (Faithfulness)",
            report.mean_faithfulness,
        ),
        (
            "Answer Relevance",
            "ความตรงประเด็นของคำตอบ (Answer Relevance)",
            report.mean_answer_relevance,
        ),
        (
            "Citation Accuracy",
            "ความแม่นยำของการอ้างอิง (Citation Accuracy)",
            report.mean_citation_accuracy,
        ),
        (
            "Graph Entity Coverage",
            "ความครอบคลุมเอนทิตีในกราฟ (Graph Entity Coverage)",
            report.mean_graph_entity_coverage,
        ),
    ];

    for (en_label, th_label, raw_score) in summary_rows {
        let score = clamp_unit(raw_score);
        let pct = score * 100.0;
        let _ = writeln!(md, "| {en_label} | {th_label} | {score:.3} | {pct:.1}% |");
    }

    md.push_str("\n## Per-Case Results / ผลลัพธ์รายเคส\n\n");
    if report.cases.is_empty() {
        md.push_str("_No per-case evaluation results recorded. / ไม่มีข้อมูลผลลัพธ์รายเคส_\n");
    } else {
        md.push_str(
            "| # | Query | Recall@k | Precision@k | MRR | NDCG@k | Faithfulness | Answer Relevance | Citation Accuracy | Graph Entity Coverage |\n",
        );
        md.push_str(
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        );
        for (idx, case) in report.cases.iter().enumerate() {
            let row_num = idx + 1;
            let query_cell = escape_markdown_table_cell(&case.query, MAX_MARKDOWN_QUERY_CHARS);
            let recall = clamp_unit(case.recall_at_k);
            let precision = clamp_unit(case.precision_at_k);
            let mrr = clamp_unit(case.mrr);
            let ndcg = clamp_unit(case.ndcg_at_k);
            let faithfulness = clamp_unit(case.faithfulness);
            let relevance = clamp_unit(case.answer_relevance);
            let citation = clamp_unit(case.citation_accuracy);
            let entity_cov = clamp_unit(case.graph_entity_coverage);
            let _ = writeln!(
                md,
                "| {row_num} | {query_cell} | {recall:.3} | {precision:.3} | {mrr:.3} | {ndcg:.3} | {faithfulness:.3} | {relevance:.3} | {citation:.3} | {entity_cov:.3} |"
            );
        }
    }

    md.push_str("\n## Diagnostics / การวินิจฉัย (EN / TH)\n\n");
    if diagnostics.is_empty() {
        md.push_str("> [!NOTE]\n");
        md.push_str("> - **EN:** No diagnostics reported.\n");
        md.push_str("> - **TH:** ไม่มีรายการวินิจฉัยเพิ่มเติม\n");
    } else {
        for (idx, diag) in diagnostics.iter().enumerate() {
            if idx > 0 {
                md.push('\n');
            }
            let callout = diagnostic_callout_kind(&diag.severity);
            let severity_clean =
                escape_markdown_pipes(&sanitize_single_line(&diag.severity)).to_ascii_uppercase();
            let severity_label = if severity_clean.is_empty() {
                "INFO"
            } else {
                severity_clean.as_str()
            };
            let category_clean = sanitize_markdown_code_span(&diag.category);
            let category_label = if category_clean.is_empty() {
                "general"
            } else {
                category_clean.as_str()
            };
            let msg_en = escape_markdown_pipes(&sanitize_single_line(&diag.message_en));
            let msg_th = escape_markdown_pipes(&sanitize_single_line(&diag.message_th));
            let action = escape_markdown_pipes(&sanitize_single_line(&diag.action));

            let _ = writeln!(md, "> [!{callout}]");
            if let Some(query_clean) = diag
                .query
                .as_deref()
                .map(|q| escape_markdown_pipes(&sanitize_single_line(q)))
                .filter(|q| !q.is_empty())
            {
                let _ = writeln!(
                    md,
                    "> **{severity_label} · `{category_label}`** — Query: \"{query_clean}\""
                );
            } else {
                let _ = writeln!(md, "> **{severity_label} · `{category_label}`**");
            }
            if !msg_en.is_empty() {
                let _ = writeln!(md, "> - **EN:** {msg_en}");
            }
            if !msg_th.is_empty() {
                let _ = writeln!(md, "> - **TH:** {msg_th}");
            }
            if !action.is_empty() {
                let _ = writeln!(md, "> - **Action / แนวทางแก้ไข:** {action}");
            }
        }
    }

    md
}

/// Auto-generates deterministic self-evaluation benchmark cases from existing
/// Second Brain chunks (title + top distinctive keywords + expected `doc_id` +
/// snippet reference answer) for zero-label comparison of BM25, Vector, Hybrid,
/// and GraphRAG modes.
pub fn generate_self_eval_cases(paths: &StorePaths, max_cases: usize) -> Result<Vec<RagEvalCase>> {
    let capped_cases = max_cases.min(MAX_SELF_EVAL_CASES);
    if capped_cases == 0 {
        return Ok(Vec::new());
    }
    let chunks = load_chunks(paths).context("failed to load Second Brain chunks for self-eval")?;
    Ok(generate_self_eval_cases_from_chunks(&chunks, capped_cases))
}

/// Generates deterministic [`RagEvalCase`] entries from logged retrieval
/// feedback events (via [`crate::bridge::flywheel::list_retrieval_feedback`])
/// for closed-loop regression evaluation.
///
/// Duplicate queries are skipped case-insensitively, `correct_chunk_ids` are
/// resolved to deduplicated `doc_id` values via [`load_chunks`] (falling back
/// to the raw chunk ID when absent from the corpus), and salient EN/TH
/// keywords are extracted from `expected_answer` or `query`.
pub fn generate_feedback_eval_cases(
    paths: &StorePaths,
    namespace: Option<&str>,
    max_cases: usize,
) -> Result<Vec<RagEvalCase>> {
    if max_cases == 0 {
        return Ok(Vec::new());
    }
    let capped_cases = max_cases.clamp(1, MAX_SELF_EVAL_CASES);
    let events =
        crate::bridge::flywheel::list_retrieval_feedback(paths, namespace, None, capped_cases)
            .context("failed to list retrieval feedback for eval case generation")?;
    if events.is_empty() {
        return Ok(Vec::new());
    }

    let chunks =
        load_chunks(paths).context("failed to load Second Brain chunks for feedback eval")?;
    let chunk_to_doc: HashMap<String, String> = chunks
        .into_iter()
        .filter(|c| !c.id.trim().is_empty() && !c.doc_id.trim().is_empty())
        .map(|c| (c.id, c.doc_id))
        .collect();

    let mut seen_queries: HashSet<String> = HashSet::new();
    let mut cases: Vec<RagEvalCase> = Vec::with_capacity(events.len().min(capped_cases));

    for event in events {
        if cases.len() >= capped_cases {
            break;
        }
        let query_trimmed = event.query.trim();
        if query_trimmed.is_empty() {
            continue;
        }
        let query_key = collapse_whitespace(query_trimmed).to_lowercase();
        if !seen_queries.insert(query_key) {
            continue;
        }

        let mut seen_docs: HashSet<String> = HashSet::new();
        let mut expected_doc_ids: Vec<String> = Vec::new();
        for raw_id in &event.correct_chunk_ids {
            let trimmed = raw_id.trim();
            if trimmed.is_empty() {
                continue;
            }
            let resolved = chunk_to_doc
                .get(trimmed)
                .cloned()
                .unwrap_or_else(|| trimmed.to_string());
            if seen_docs.insert(resolved.clone()) {
                expected_doc_ids.push(resolved);
            }
        }

        let reference_answer = event.expected_answer.filter(|ans| !ans.trim().is_empty());

        let mut expected_keywords = match reference_answer.as_deref() {
            Some(ans) => extract_salient_keywords(ans, MAX_SELF_EVAL_KEYWORDS),
            None => Vec::new(),
        };
        if expected_keywords.is_empty() {
            expected_keywords = extract_salient_keywords(&event.query, MAX_SELF_EVAL_KEYWORDS);
        }

        cases.push(RagEvalCase {
            query: event.query,
            expected_doc_ids,
            expected_keywords,
            reference_answer,
            candidate_answer: None,
        });
    }

    Ok(cases)
}

/// Scores a candidate answer's groundedness and citation precision against
/// retrieved [`RagHit`] passages using the deterministic claim verifier.
///
/// Maps `hits` to 1-based [`crate::rag::verifier::EvidencePassage`] entries,
/// runs [`crate::rag::verifier::verify_answer_against_passages`], and returns
/// `(groundedness_score, citation_precision)` clamped to `[0.0, 1.0]`.
pub fn score_candidate_answer_groundedness(answer: &str, hits: &[RagHit]) -> (f64, f64) {
    let passages: Vec<crate::rag::verifier::EvidencePassage> = hits
        .iter()
        .enumerate()
        .map(|(idx, hit)| crate::rag::verifier::EvidencePassage {
            index: idx + 1,
            chunk_id: (!hit.chunk.id.trim().is_empty()).then(|| hit.chunk.id.clone()),
            title: (!hit.chunk.doc_title.trim().is_empty()).then(|| hit.chunk.doc_title.clone()),
            text: hit.chunk.text.clone(),
        })
        .collect();

    let report = crate::rag::verifier::verify_answer_against_passages(answer, &passages, &[]);
    (
        clamp_unit(report.groundedness_score),
        clamp_unit(report.citation_precision),
    )
}

fn extract_salient_keywords(text: &str, max_keywords: usize) -> Vec<String> {
    if max_keywords == 0 {
        return Vec::new();
    }
    let mut terms = extract_surface_terms(text);
    if terms.is_empty() {
        terms = tokenize(text)
            .into_iter()
            .filter(|t| t.chars().count() >= 2 && !is_stopword(t))
            .collect();
    }
    if terms.is_empty() {
        return Vec::new();
    }

    let mut tf: BTreeMap<String, usize> = BTreeMap::new();
    for term in terms {
        *tf.entry(term).or_insert(0) += 1;
    }

    let mut ranked: Vec<(String, usize, usize)> = tf
        .into_iter()
        .map(|(term, count)| {
            let char_len = term.chars().count();
            (term, count, char_len)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    ranked
        .into_iter()
        .take(max_keywords)
        .map(|(term, _, _)| term)
        .collect()
}

fn retrieve_for_case(
    paths: &StorePaths,
    query: &str,
    mode: RetrievalMode,
    top_k: usize,
) -> Result<RetrievedEvidence> {
    let effective_k = sanitize_top_k(top_k);
    match mode {
        RetrievalMode::Bm25 | RetrievalMode::Vector | RetrievalMode::Hybrid => {
            let req = RagQueryRequest {
                query: query.to_string(),
                mode,
                top_k: effective_k,
                ..RagQueryRequest::default()
            };
            let mut resp = query_rag(paths, &req)
                .with_context(|| format!("RAG query failed for mode {}", mode.as_str()))?;
            resp.hits.truncate(effective_k);
            Ok(RetrievedEvidence {
                hits: resp.hits,
                packed_context: resp.packed_context,
                matched_entities: Vec::new(),
                matched_communities: Vec::new(),
                claims: Vec::new(),
                synthesis_text: None,
            })
        }
        RetrievalMode::GraphLocal | RetrievalMode::GraphGlobal | RetrievalMode::GraphHybrid => {
            let graph_mode = match mode {
                RetrievalMode::GraphLocal => "local",
                RetrievalMode::GraphGlobal => "global",
                _ => "hybrid",
            };
            let req = GraphQueryRequest {
                query: query.to_string(),
                mode: graph_mode.to_string(),
                top_k: effective_k,
                ..GraphQueryRequest::default()
            };
            let mut resp = query_graphrag(paths, &req)
                .with_context(|| format!("GraphRAG query failed for mode {}", mode.as_str()))?;
            resp.supporting_chunks.truncate(effective_k);
            let synthesis_text = if !resp.synthesis_en.trim().is_empty() {
                Some(resp.synthesis_en)
            } else if !resp.synthesis_th.trim().is_empty() {
                Some(resp.synthesis_th)
            } else {
                None
            };
            Ok(RetrievedEvidence {
                hits: resp.supporting_chunks,
                packed_context: resp.packed_context,
                matched_entities: resp.matched_entities,
                matched_communities: resp.matched_communities,
                claims: resp.claims,
                synthesis_text,
            })
        }
    }
}

fn retrieve_for_case_scoped(
    ctx: &ScopedEvalContext<'_>,
    query: &str,
    mode: RetrievalMode,
    top_k: usize,
) -> Result<RetrievedEvidence> {
    let effective_k = sanitize_top_k(top_k);
    match mode {
        RetrievalMode::Bm25 | RetrievalMode::Vector | RetrievalMode::Hybrid => {
            let req = RagQueryRequest {
                query: query.to_string(),
                mode,
                top_k: effective_k,
                ..RagQueryRequest::default()
            };
            let empty_bm25 = Bm25Index::default();
            let empty_vectors = VectorIndex::default();
            let bm25 = ctx.bm25.unwrap_or(&empty_bm25);
            let vectors = ctx.vectors.unwrap_or(&empty_vectors);
            let mut resp =
                retrieve_scoped(&req, ctx.scoped_chunks, bm25, vectors, Some(ctx.scopes))
                    .with_context(|| {
                        format!("Scoped RAG query failed for mode {}", mode.as_str())
                    })?;
            resp.hits.truncate(effective_k);
            Ok(RetrievedEvidence {
                hits: resp.hits,
                packed_context: resp.packed_context,
                matched_entities: Vec::new(),
                matched_communities: Vec::new(),
                claims: Vec::new(),
                synthesis_text: None,
            })
        }
        RetrievalMode::GraphLocal | RetrievalMode::GraphGlobal | RetrievalMode::GraphHybrid => {
            let graph_mode = match mode {
                RetrievalMode::GraphLocal => "local",
                RetrievalMode::GraphGlobal => "global",
                _ => "hybrid",
            };
            let req = GraphQueryRequest {
                query: query.to_string(),
                mode: graph_mode.to_string(),
                top_k: effective_k,
                ..GraphQueryRequest::default()
            };
            let empty_snapshot = KnowledgeGraphSnapshot::default();
            let snapshot = ctx.snapshot.unwrap_or(&empty_snapshot);
            let mut resp = query_graph_scoped(
                ctx.paths,
                snapshot,
                ctx.scoped_chunks,
                &req,
                Some(ctx.scopes),
            )
            .with_context(|| {
                format!("Scoped GraphRAG query failed for mode {}", mode.as_str())
            })?;
            resp.supporting_chunks.truncate(effective_k);
            let has_evidence = !resp.supporting_chunks.is_empty()
                || !resp.matched_entities.is_empty()
                || !resp.matched_communities.is_empty()
                || !resp.claims.is_empty();
            let synthesis_text = if !has_evidence {
                None
            } else if !resp.synthesis_en.trim().is_empty() {
                Some(resp.synthesis_en)
            } else if !resp.synthesis_th.trim().is_empty() {
                Some(resp.synthesis_th)
            } else {
                None
            };
            Ok(RetrievedEvidence {
                hits: resp.supporting_chunks,
                packed_context: resp.packed_context,
                matched_entities: resp.matched_entities,
                matched_communities: resp.matched_communities,
                claims: resp.claims,
                synthesis_text,
            })
        }
    }
}

fn score_case_retrieval(
    case: &RagEvalCase,
    evidence: &RetrievedEvidence,
    query_entities: &[String],
    top_k: usize,
) -> RagEvalCaseScore {
    let effective_k = sanitize_top_k(top_k);
    let hits_k = &evidence.hits[..evidence.hits.len().min(effective_k)];

    let (recall_at_k, precision_at_k, mrr, ndcg_at_k) =
        compute_ranking_metrics(case, hits_k, effective_k);

    let candidate_text = resolve_candidate_text(case, evidence);
    let faithfulness = compute_faithfulness(&candidate_text, evidence);
    let answer_relevance =
        compute_answer_relevance(&candidate_text, &case.query, case.reference_answer.as_deref());
    let citation_accuracy =
        compute_citation_accuracy(&candidate_text, hits_k, &evidence.packed_context);
    let graph_entity_coverage =
        compute_graph_entity_coverage(&case.query, query_entities, evidence);

    RagEvalCaseScore {
        query: case.query.clone(),
        recall_at_k: clamp_unit(recall_at_k),
        precision_at_k: clamp_unit(precision_at_k),
        mrr: clamp_unit(mrr),
        ndcg_at_k: clamp_unit(ndcg_at_k),
        faithfulness: clamp_unit(faithfulness),
        answer_relevance: clamp_unit(answer_relevance),
        citation_accuracy: clamp_unit(citation_accuracy),
        graph_entity_coverage: clamp_unit(graph_entity_coverage),
    }
}

fn hit_searchable_text(hit: &RagHit) -> String {
    let mut combined = String::with_capacity(
        hit.chunk.doc_title.len() + hit.chunk.section.len() + hit.chunk.text.len() + 32,
    );
    combined.push_str(&hit.chunk.doc_title);
    combined.push(' ');
    combined.push_str(&hit.chunk.section);
    combined.push(' ');
    combined.push_str(&hit.chunk.text);
    for tag in &hit.chunk.tags {
        combined.push(' ');
        combined.push_str(tag);
    }
    combined.to_lowercase()
}

fn compute_ranking_metrics(
    case: &RagEvalCase,
    hits_k: &[RagHit],
    effective_k: usize,
) -> (f64, f64, f64, f64) {
    let hits_k = &hits_k[..hits_k.len().min(effective_k)];
    if effective_k == 0 || hits_k.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let expected_docs: HashSet<&str> = case
        .expected_doc_ids
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    if !expected_docs.is_empty() {
        let mut found_docs: HashSet<&str> = HashSet::new();
        let mut relevant_hits = 0usize;
        let mut ndcg_relevance_flags = Vec::with_capacity(hits_k.len());
        let mut first_rel_idx: Option<usize> = None;

        for (idx, hit) in hits_k.iter().enumerate() {
            let doc_id = hit.chunk.doc_id.trim();
            let is_rel = expected_docs.contains(doc_id);
            if is_rel {
                relevant_hits += 1;
                if first_rel_idx.is_none() {
                    first_rel_idx = Some(idx);
                }
            }
            let is_new_rel_doc = is_rel && found_docs.insert(doc_id);
            ndcg_relevance_flags.push(is_new_rel_doc);
        }

        let recall = clamp_unit(found_docs.len() as f64 / expected_docs.len() as f64);
        let precision = clamp_unit(relevant_hits as f64 / hits_k.len() as f64);
        let mrr = clamp_unit(first_rel_idx.map_or(0.0, |idx| 1.0 / (idx + 1) as f64));
        let ideal_count = expected_docs.len().min(effective_k);
        let ndcg = clamp_unit(compute_binary_ndcg(&ndcg_relevance_flags, ideal_count));
        return (recall, precision, mrr, ndcg);
    }

    let expected_kws: Vec<String> = {
        let mut seen = HashSet::new();
        let mut list = Vec::new();
        for kw in &case.expected_keywords {
            let norm = kw.trim().to_lowercase();
            if !norm.is_empty() && seen.insert(norm.clone()) {
                list.push(norm);
            }
        }
        list
    };

    if expected_kws.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let mut matched_kws: HashSet<usize> = HashSet::new();
    let mut relevance_flags = Vec::with_capacity(hits_k.len());
    let mut first_rel_idx: Option<usize> = None;

    for (idx, hit) in hits_k.iter().enumerate() {
        let haystack = hit_searchable_text(hit);
        let mut hit_matched = false;
        for (kw_idx, kw) in expected_kws.iter().enumerate() {
            if haystack.contains(kw.as_str()) {
                matched_kws.insert(kw_idx);
                hit_matched = true;
            }
        }
        if hit_matched && first_rel_idx.is_none() {
            first_rel_idx = Some(idx);
        }
        relevance_flags.push(hit_matched);
    }

    let relevant_hits = relevance_flags.iter().filter(|&&r| r).count();
    let recall = clamp_unit(matched_kws.len() as f64 / expected_kws.len() as f64);
    let precision = clamp_unit(relevant_hits as f64 / hits_k.len() as f64);
    let mrr = clamp_unit(first_rel_idx.map_or(0.0, |idx| 1.0 / (idx + 1) as f64));
    let ideal_count = relevant_hits.max(1).min(effective_k);
    let ndcg = if relevant_hits == 0 {
        0.0
    } else {
        clamp_unit(compute_binary_ndcg(&relevance_flags, ideal_count))
    };

    (recall, precision, mrr, ndcg)
}

fn compute_binary_ndcg(relevance_flags: &[bool], ideal_count: usize) -> f64 {
    if relevance_flags.is_empty() || ideal_count == 0 {
        return 0.0;
    }

    let bounded_ideal = ideal_count.min(MAX_EVAL_TOP_K.max(relevance_flags.len()));

    let dcg: f64 = relevance_flags
        .iter()
        .enumerate()
        .filter(|(_, &rel)| rel)
        .map(|(idx, _)| 1.0 / (idx as f64 + 2.0).log2())
        .sum();

    if dcg <= 0.0 || !dcg.is_finite() {
        return 0.0;
    }

    let idcg: f64 = (0..bounded_ideal)
        .map(|idx| 1.0 / (idx as f64 + 2.0).log2())
        .sum();

    if idcg <= 0.0 || !idcg.is_finite() {
        0.0
    } else {
        clamp_unit(dcg / idcg)
    }
}

fn resolve_candidate_text(case: &RagEvalCase, evidence: &RetrievedEvidence) -> String {
    if let Some(ans) = case
        .candidate_answer
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        return ans.to_string();
    }
    if !evidence.packed_context.text.trim().is_empty() {
        return evidence.packed_context.text.clone();
    }
    if let Some(synth) = evidence
        .synthesis_text
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        return synth.to_string();
    }
    evidence
        .hits
        .iter()
        .map(|h| h.chunk.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn collect_evidence_tokens(evidence: &RetrievedEvidence) -> HashSet<String> {
    let mut tokens = HashSet::new();

    for hit in &evidence.hits {
        tokens.extend(tokenize(&hit.chunk.doc_title));
        tokens.extend(tokenize(&hit.chunk.section));
        tokens.extend(tokenize(&hit.chunk.text));
        for tag in &hit.chunk.tags {
            tokens.extend(tokenize(tag));
        }
    }

    for entity in &evidence.matched_entities {
        tokens.extend(tokenize(&entity.name));
        tokens.extend(tokenize(&entity.description));
        for alias in &entity.aliases {
            tokens.extend(tokenize(alias));
        }
    }

    for community in &evidence.matched_communities {
        tokens.extend(tokenize(&community.title));
        tokens.extend(tokenize(&community.summary_en));
        tokens.extend(tokenize(&community.summary_th));
        for finding in &community.key_findings {
            tokens.extend(tokenize(finding));
        }
    }

    for claim in &evidence.claims {
        tokens.extend(tokenize(&claim.predicate));
        tokens.extend(tokenize(&claim.object_text));
    }

    tokens
}

fn compute_faithfulness(candidate_text: &str, evidence: &RetrievedEvidence) -> f64 {
    let cleaned = strip_citation_markers(candidate_text);
    let cand_tokens = tokenize(&cleaned);
    if cand_tokens.is_empty() {
        return 0.0;
    }

    let context_tokens = collect_evidence_tokens(evidence);
    if context_tokens.is_empty() {
        return 0.0;
    }

    let unique_cand: HashSet<&str> = cand_tokens.iter().map(String::as_str).collect();
    let grounded = unique_cand
        .iter()
        .filter(|tok| context_tokens.contains(**tok))
        .count();

    clamp_unit(grounded as f64 / unique_cand.len() as f64)
}

fn token_multiset_f1(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut counts_b: HashMap<&str, usize> = HashMap::with_capacity(b.len());
    for tok in b {
        *counts_b.entry(tok.as_str()).or_insert(0) += 1;
    }
    let mut common = 0usize;
    for tok in a {
        if let Some(cnt) = counts_b.get_mut(tok.as_str()).filter(|c| **c > 0) {
            *cnt -= 1;
            common += 1;
        }
    }
    if common == 0 {
        return 0.0;
    }
    let prec = common as f64 / a.len() as f64;
    let rec = common as f64 / b.len() as f64;
    clamp_unit(2.0 * prec * rec / (prec + rec))
}

fn token_cosine_similarity(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut tf_a: HashMap<&str, f64> = HashMap::with_capacity(a.len());
    for tok in a {
        *tf_a.entry(tok.as_str()).or_insert(0.0) += 1.0;
    }
    let mut tf_b: HashMap<&str, f64> = HashMap::with_capacity(b.len());
    for tok in b {
        *tf_b.entry(tok.as_str()).or_insert(0.0) += 1.0;
    }

    let norm_a = tf_a.values().map(|v| v * v).sum::<f64>().sqrt();
    let norm_b = tf_b.values().map(|v| v * v).sum::<f64>().sqrt();
    if norm_a <= 0.0 || norm_b <= 0.0 || !norm_a.is_finite() || !norm_b.is_finite() {
        return 0.0;
    }

    let dot: f64 = tf_a
        .iter()
        .filter_map(|(k, va)| tf_b.get(k).map(|vb| va * vb))
        .sum();
    clamp_unit(dot / (norm_a * norm_b))
}

fn token_coverage(target: &[String], source: &[String]) -> f64 {
    if target.is_empty() || source.is_empty() {
        return 0.0;
    }
    let target_set: HashSet<&str> = target.iter().map(String::as_str).collect();
    let source_set: HashSet<&str> = source.iter().map(String::as_str).collect();
    let covered = target_set
        .iter()
        .filter(|tok| source_set.contains(**tok))
        .count();
    clamp_unit(covered as f64 / target_set.len() as f64)
}

fn compute_answer_relevance(
    candidate_text: &str,
    query: &str,
    reference_answer: Option<&str>,
) -> f64 {
    let cleaned = strip_citation_markers(candidate_text);
    let cand_tokens = tokenize(&cleaned);
    if cand_tokens.is_empty() {
        return 0.0;
    }

    let query_tokens = tokenize(query);
    let query_cov = token_coverage(&query_tokens, &cand_tokens);
    let query_cos = token_cosine_similarity(&query_tokens, &cand_tokens);
    let query_score = 0.7 * query_cov + 0.3 * query_cos;

    if let Some(ref_tokens) = reference_answer.map(tokenize).filter(|t| !t.is_empty()) {
        let ref_f1 = token_multiset_f1(&cand_tokens, &ref_tokens);
        let ref_cos = token_cosine_similarity(&cand_tokens, &ref_tokens);
        let ref_score = 0.5 * ref_f1 + 0.5 * ref_cos;
        return if query_tokens.is_empty() {
            clamp_unit(ref_score)
        } else {
            clamp_unit(0.35 * query_cov + 0.65 * ref_score)
        };
    }

    clamp_unit(query_score)
}

/// Finds `[N]` citation spans in `text` (excluding `[[N]]` double-bracket links).
/// Returns `(byte_start, byte_end_exclusive, parsed_index)` where `None` means
/// digits overflowed `usize` (still counted as an invalid citation).
fn find_citation_spans(text: &str) -> Vec<(usize, usize, Option<usize>)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut spans = Vec::new();
    let mut i = 0;

    while i < len {
        if bytes[i] == b'[' && (i == 0 || bytes[i - 1] != b'[') {
            let mut j = i + 1;
            while j < len && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1
                && j < len
                && bytes[j] == b']'
                && (j + 1 >= len || bytes[j + 1] != b']')
            {
                let parsed = std::str::from_utf8(&bytes[i + 1..j])
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok());
                spans.push((i, j + 1, parsed));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }

    spans
}

fn strip_citation_markers(text: &str) -> String {
    let spans = find_citation_spans(text);
    if spans.is_empty() {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for (start, end, _) in spans {
        if start > last {
            out.push_str(&text[last..start]);
        }
        out.push(' ');
        last = end;
    }
    if last < text.len() {
        out.push_str(&text[last..]);
    }
    out
}

fn parse_citation_id(raw: &str) -> Option<usize> {
    let trimmed = raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    trimmed.parse::<usize>().ok().filter(|&n| n > 0)
}

fn compute_citation_accuracy(
    candidate_text: &str,
    hits: &[RagHit],
    packed_context: &PackedContext,
) -> f64 {
    let mut valid_indices: HashSet<usize> = HashSet::new();

    for (idx, hit) in hits.iter().enumerate() {
        valid_indices.insert(idx + 1);
        if let Some(n) = parse_citation_id(&hit.citation_id) {
            valid_indices.insert(n);
        }
    }
    for (idx, citation) in packed_context.citations.iter().enumerate() {
        valid_indices.insert(idx + 1);
        if let Some(n) = parse_citation_id(&citation.citation_id) {
            valid_indices.insert(n);
        }
    }

    let spans = find_citation_spans(candidate_text);
    if spans.is_empty() {
        return if !valid_indices.is_empty() && !candidate_text.trim().is_empty() {
            1.0
        } else {
            0.0
        };
    }

    let valid_count = spans
        .iter()
        .filter(|(_, _, idx)| idx.is_some_and(|n| valid_indices.contains(&n)))
        .count();

    clamp_unit(valid_count as f64 / spans.len() as f64)
}

fn compute_graph_entity_coverage(
    query: &str,
    query_entities: &[String],
    evidence: &RetrievedEvidence,
) -> f64 {
    let mut targets: BTreeSet<String> = query_entities
        .iter()
        .map(|e| e.trim().to_lowercase())
        .filter(|e| !e.is_empty())
        .collect();

    if targets.is_empty() {
        for tok in tokenize(query) {
            let norm = tok.trim().to_lowercase();
            if norm.chars().count() >= 2 && !is_stopword(&norm) {
                targets.insert(norm);
            }
        }
    }

    if targets.is_empty() {
        return 0.0;
    }

    if evidence.hits.is_empty()
        && evidence.matched_entities.is_empty()
        && evidence.matched_communities.is_empty()
    {
        return 0.0;
    }

    let hit_texts: Vec<String> = evidence.hits.iter().map(hit_searchable_text).collect();

    let mut entity_terms: Vec<String> = Vec::new();
    for entity in &evidence.matched_entities {
        let name = entity.name.trim().to_lowercase();
        if !name.is_empty() {
            entity_terms.push(name);
        }
        let key = entity.canonical_key.trim().to_lowercase();
        if !key.is_empty() {
            entity_terms.push(key);
        }
        for alias in &entity.aliases {
            let a = alias.trim().to_lowercase();
            if !a.is_empty() {
                entity_terms.push(a);
            }
        }
    }

    let mut community_texts: Vec<String> = Vec::new();
    for comm in &evidence.matched_communities {
        let mut buf = String::new();
        buf.push_str(&comm.title);
        buf.push(' ');
        buf.push_str(&comm.summary_en);
        buf.push(' ');
        buf.push_str(&comm.summary_th);
        for te in &comm.top_entities {
            buf.push(' ');
            buf.push_str(te);
        }
        community_texts.push(buf.to_lowercase());
    }

    let covered = targets
        .iter()
        .filter(|target| {
            let t = target.as_str();
            let in_entities = entity_terms.iter().any(|et| {
                et == t
                    || et.contains(t)
                    || (et.chars().count() >= 2 && t.contains(et.as_str()))
            });
            if in_entities {
                return true;
            }
            let in_hits = hit_texts.iter().any(|ht| ht.contains(t));
            if in_hits {
                return true;
            }
            community_texts.iter().any(|ct| ct.contains(t))
        })
        .count();

    clamp_unit(covered as f64 / targets.len() as f64)
}

fn is_stopword(term: &str) -> bool {
    EN_STOPWORDS.contains(&term) || TH_STOPWORDS.contains(&term)
}

fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

/// Extracts human-readable surface terms (preserving English identifiers and Thai runs)
/// for deterministic self-eval query construction and keyword extraction.
fn extract_surface_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut buf = String::new();

    let flush = |buf: &mut String, terms: &mut Vec<String>| {
        let trimmed = buf
            .trim_matches(|c: char| !c.is_alphanumeric() && !is_thai_char(c))
            .to_lowercase();
        buf.clear();
        if trimmed.is_empty() {
            return;
        }
        let char_count = trimmed.chars().count();
        let has_thai = trimmed.chars().any(is_thai_char);
        let all_ascii_digits = trimmed.chars().all(|c| c.is_ascii_digit());
        if all_ascii_digits || (!has_thai && char_count < 3) || (has_thai && char_count < 2) {
            return;
        }
        if is_stopword(&trimmed) {
            return;
        }
        let cleaned = if char_count > 32 {
            truncate_chars(&trimmed, 32)
        } else {
            trimmed
        };
        if !cleaned.is_empty() {
            terms.push(cleaned);
        }
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() || is_thai_char(ch) || ch == '_' || ch == '-' {
            buf.push(ch);
        } else {
            flush(&mut buf, &mut terms);
        }
    }
    flush(&mut buf, &mut terms);
    terms
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn generate_self_eval_cases_from_chunks(chunks: &[BrainChunk], max_cases: usize) -> Vec<RagEvalCase> {
    let capped_cases = max_cases.min(MAX_SELF_EVAL_CASES);
    if capped_cases == 0 || chunks.is_empty() {
        return Vec::new();
    }

    let mut usable: Vec<&BrainChunk> = chunks
        .iter()
        .filter(|c| !c.text.trim().is_empty())
        .collect();
    if usable.is_empty() {
        return Vec::new();
    }

    // Deterministic ordering independent of input order.
    usable.sort_by(|a, b| {
        a.doc_id
            .cmp(&b.doc_id)
            .then_with(|| a.chunk_index.cmp(&b.chunk_index))
            .then_with(|| a.id.cmp(&b.id))
    });

    // Compute per-chunk term frequencies and corpus document frequencies.
    let mut chunk_term_freqs: Vec<BTreeMap<String, usize>> = Vec::with_capacity(usable.len());
    let mut doc_freq: BTreeMap<String, usize> = BTreeMap::new();

    for chunk in &usable {
        let mut combined = String::with_capacity(
            chunk.doc_title.len() + chunk.section.len() + chunk.text.len() + 16,
        );
        combined.push_str(&chunk.doc_title);
        combined.push(' ');
        combined.push_str(&chunk.section);
        combined.push(' ');
        combined.push_str(&chunk.text);

        let mut terms = extract_surface_terms(&combined);
        if terms.is_empty() {
            terms = tokenize(&combined)
                .into_iter()
                .filter(|t| t.chars().count() >= 2 && !is_stopword(t))
                .collect();
        }

        let mut tf: BTreeMap<String, usize> = BTreeMap::new();
        for term in terms {
            *tf.entry(term).or_insert(0) += 1;
        }
        for term in tf.keys() {
            *doc_freq.entry(term.clone()).or_insert(0) += 1;
        }
        chunk_term_freqs.push(tf);
    }

    // Group indices by doc_id (picking the richest chunk per doc first for diversity,
    // then remaining chunks in deterministic order if max_cases > distinct docs).
    let mut by_doc: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, chunk) in usable.iter().enumerate() {
        by_doc.entry(chunk.doc_id.as_str()).or_default().push(idx);
    }

    let mut primary_indices: Vec<usize> = Vec::with_capacity(by_doc.len());
    let mut secondary_indices: Vec<usize> = Vec::new();

    for indices in by_doc.values() {
        let best_pos = indices
            .iter()
            .enumerate()
            .max_by(|(_, &a), (_, &b)| {
                let score_a = (chunk_term_freqs[a].len(), usable[a].text.chars().count());
                let score_b = (chunk_term_freqs[b].len(), usable[b].text.chars().count());
                score_a
                    .cmp(&score_b)
                    .then_with(|| usable[b].chunk_index.cmp(&usable[a].chunk_index))
                    .then_with(|| usable[b].id.cmp(&usable[a].id))
            })
            .map_or(0, |(pos, _)| pos);

        for (pos, &chunk_idx) in indices.iter().enumerate() {
            if pos == best_pos {
                primary_indices.push(chunk_idx);
            } else {
                secondary_indices.push(chunk_idx);
            }
        }
    }

    let selected_indices: Vec<usize> = primary_indices
        .into_iter()
        .chain(secondary_indices)
        .take(capped_cases)
        .collect();

    let total_chunks = usable.len() as f64;
    let mut cases = Vec::with_capacity(selected_indices.len());

    for idx in selected_indices {
        let chunk = usable[idx];
        let tf = &chunk_term_freqs[idx];

        let mut scored_terms: Vec<(&str, f64)> = tf
            .iter()
            .map(|(term, &count)| {
                let df = doc_freq.get(term).copied().unwrap_or(1) as f64;
                let idf = ((total_chunks + 1.0) / (df + 1.0)).ln() + 1.0;
                let weight = (1.0 + (count as f64).ln()) * idf;
                (term.as_str(), weight)
            })
            .collect();

        scored_terms.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));

        let expected_keywords: Vec<String> = scored_terms
            .iter()
            .take(MAX_SELF_EVAL_KEYWORDS)
            .map(|(t, _)| (*t).to_string())
            .collect();

        let title_raw = if !chunk.doc_title.trim().is_empty() {
            chunk.doc_title.trim()
        } else {
            chunk.section.trim()
        };
        let title_clean = truncate_chars(&collapse_whitespace(title_raw), MAX_SELF_EVAL_TITLE_CHARS);
        let title_lc = title_clean.to_lowercase();

        let mut query_parts: Vec<String> = Vec::new();
        if !title_clean.is_empty() {
            query_parts.push(title_clean.clone());
        }

        let mut added_kws = 0usize;
        for kw in &expected_keywords {
            if added_kws >= MAX_SELF_EVAL_QUERY_KEYWORDS {
                break;
            }
            if !title_lc.contains(kw.as_str()) {
                query_parts.push(kw.clone());
                added_kws += 1;
            }
        }

        let query = if query_parts.is_empty() {
            truncate_chars(&collapse_whitespace(&chunk.text), MAX_SELF_EVAL_TITLE_CHARS)
        } else {
            query_parts.join(" ")
        };

        if query.trim().is_empty() {
            continue;
        }

        let expected_doc_ids = if chunk.doc_id.trim().is_empty() {
            Vec::new()
        } else {
            vec![chunk.doc_id.clone()]
        };

        let collapsed = collapse_whitespace(&chunk.text);
        let reference_snippet = truncate_chars(&collapsed, MAX_REFERENCE_SNIPPET_CHARS);
        let reference_answer = if reference_snippet.is_empty() {
            None
        } else {
            Some(reference_snippet)
        };

        cases.push(RagEvalCase {
            query,
            expected_doc_ids,
            expected_keywords,
            reference_answer,
            candidate_answer: None,
        });
    }

    cases
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::EntityType;
    use tempfile::tempdir;

    fn make_chunk(doc_id: &str, title: &str, text: &str, idx: usize) -> BrainChunk {
        BrainChunk {
            id: format!("{doc_id}#c{idx}"),
            doc_id: doc_id.to_string(),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "default".to_string(),
            source: "notes".to_string(),
            source_path: None,
            section: String::new(),
            chunk_index: idx,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: text.split_whitespace().count(),
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            content_hash: format!("hash-{doc_id}-{idx}"),
        }
    }

    fn make_hit(rank: usize, chunk: BrainChunk) -> RagHit {
        RagHit {
            rank,
            chunk,
            score: 1.0 / rank.max(1) as f64,
            bm25_score: 0.5,
            vector_score: 0.5,
            graph_score: 0.0,
            citation_id: format!("[{rank}]"),
            matched_terms: Vec::new(),
        }
    }

    fn make_packed(text: &str, hits: &[RagHit]) -> PackedContext {
        let citations = hits
            .iter()
            .enumerate()
            .map(|(i, h)| PackedCitation {
                citation_id: format!("[{}]", i + 1),
                chunk_id: h.chunk.id.clone(),
                doc_id: h.chunk.doc_id.clone(),
                title: h.chunk.doc_title.clone(),
                source: h.chunk.source.clone(),
                section: h.chunk.section.clone(),
                score: h.score,
            })
            .collect();
        PackedContext {
            text: text.to_string(),
            token_estimate: text.split_whitespace().count(),
            budget_tokens: 2048,
            chunks_included: hits.len(),
            citations,
        }
    }

    #[test]
    fn test_ranking_metrics_expected_doc_ids() {
        let h1 = make_hit(1, make_chunk("doc-a", "Rust Ownership", "Borrow checker rules", 0));
        let h2 = make_hit(2, make_chunk("doc-b", "SQLite WAL", "Write-ahead logging", 0));
        let h3 = make_hit(3, make_chunk("doc-c", "Hybrid RAG", "Reciprocal rank fusion", 0));
        let hits = vec![h1, h2, h3];

        // Perfect rank-1 hit for single expected doc
        let case_rank1 = RagEvalCase {
            query: "Rust borrow checker".to_string(),
            expected_doc_ids: vec!["doc-a".to_string()],
            expected_keywords: Vec::new(),
            reference_answer: None,
            candidate_answer: None,
        };
        let (rec, prec, mrr, ndcg) = compute_ranking_metrics(&case_rank1, &hits, 3);
        assert!((rec - 1.0).abs() < 1e-9);
        assert!((prec - 1.0 / 3.0).abs() < 1e-9);
        assert!((mrr - 1.0).abs() < 1e-9);
        assert!((ndcg - 1.0).abs() < 1e-9);

        // Rank-2 hit: MRR = 0.5, NDCG = 1 / log2(3)
        let case_rank2 = RagEvalCase {
            query: "SQLite WAL".to_string(),
            expected_doc_ids: vec!["doc-b".to_string()],
            expected_keywords: Vec::new(),
            reference_answer: None,
            candidate_answer: None,
        };
        let (rec2, prec2, mrr2, ndcg2) = compute_ranking_metrics(&case_rank2, &hits, 3);
        assert!((rec2 - 1.0).abs() < 1e-9);
        assert!((prec2 - 1.0 / 3.0).abs() < 1e-9);
        assert!((mrr2 - 0.5).abs() < 1e-9);
        let expected_ndcg2 = 1.0 / 3.0_f64.log2();
        assert!((ndcg2 - expected_ndcg2).abs() < 1e-9);

        // Multi-doc partial recall: 1 of 2 expected docs found at rank 1
        let case_multi = RagEvalCase {
            query: "Rust and GraphRAG".to_string(),
            expected_doc_ids: vec!["doc-a".to_string(), "doc-missing".to_string()],
            expected_keywords: Vec::new(),
            reference_answer: None,
            candidate_answer: None,
        };
        let (rec_m, _, mrr_m, ndcg_m) = compute_ranking_metrics(&case_multi, &hits, 3);
        assert!((rec_m - 0.5).abs() < 1e-9);
        assert!((mrr_m - 1.0).abs() < 1e-9);
        assert!(ndcg_m > 0.5 && ndcg_m < 1.0);
    }

    #[test]
    fn test_ranking_metrics_keyword_fallback_thai_and_en() {
        let hits = vec![
            make_hit(1, make_chunk("d1", "บันทึกทั่วไป", "เนื้อหาไม่เกี่ยวข้อง", 0)),
            make_hit(
                2,
                make_chunk(
                    "d2",
                    "สถาปัตยกรรม GraphRAG",
                    "ใช้เอนทิตีและชุมชนความรู้สำหรับค้นหาแบบ Hybrid",
                    0,
                ),
            ),
        ];

        let case = RagEvalCase {
            query: "ค้นหาแบบ Hybrid ใน GraphRAG".to_string(),
            expected_doc_ids: Vec::new(),
            expected_keywords: vec!["graphrag".to_string(), "ชุมชนความรู้".to_string()],
            reference_answer: None,
            candidate_answer: None,
        };

        let (rec, prec, mrr, ndcg) = compute_ranking_metrics(&case, &hits, 2);
        assert!((rec - 1.0).abs() < 1e-9);
        assert!((prec - 0.5).abs() < 1e-9);
        assert!((mrr - 0.5).abs() < 1e-9);
        assert!((ndcg - (1.0 / 3.0_f64.log2())).abs() < 1e-9);
    }

    #[test]
    fn test_faithfulness_and_answer_relevance_en_and_th() {
        let hit = make_hit(
            1,
            make_chunk(
                "doc-th",
                "คู่มือ PanyaForge",
                "PanyaForge ใช้ Hybrid RAG ผสม BM25 กับเวกเตอร์สำหรับค้นหาเอกสารภาษาไทย",
                0,
            ),
        );
        let evidence = RetrievedEvidence {
            packed_context: make_packed(
                "[1] PanyaForge ใช้ Hybrid RAG ผสม BM25 กับเวกเตอร์สำหรับค้นหาเอกสารภาษาไทย",
                std::slice::from_ref(&hit),
            ),
            hits: vec![hit],
            matched_entities: Vec::new(),
            matched_communities: Vec::new(),
            claims: Vec::new(),
            synthesis_text: None,
        };

        let grounded = "PanyaForge ใช้ Hybrid RAG ผสม BM25 สำหรับค้นหาเอกสารภาษาไทย [1]";
        let hallucinated = "Quantum dinosaurs orbit Neptune every Tuesday [1]";

        let f_grounded = compute_faithfulness(grounded, &evidence);
        let f_hallucinated = compute_faithfulness(hallucinated, &evidence);
        assert!(f_grounded > 0.8, "expected grounded faithfulness > 0.8, got {f_grounded}");
        assert!(
            f_hallucinated < 0.1,
            "expected hallucinated faithfulness < 0.1, got {f_hallucinated}"
        );

        let r_good = compute_answer_relevance(
            grounded,
            "PanyaForge Hybrid RAG BM25",
            Some("PanyaForge ใช้ Hybrid RAG ผสม BM25 กับเวกเตอร์"),
        );
        let r_bad = compute_answer_relevance(
            hallucinated,
            "PanyaForge Hybrid RAG BM25",
            Some("PanyaForge ใช้ Hybrid RAG ผสม BM25 กับเวกเตอร์"),
        );
        assert!(r_good > r_bad, "expected r_good ({r_good}) > r_bad ({r_bad})");
        assert!((0.0..=1.0).contains(&r_good));
        assert!((0.0..=1.0).contains(&r_bad));

        // Empty evidence yields 0.0 faithfulness
        let empty_ev = RetrievedEvidence {
            hits: Vec::new(),
            packed_context: PackedContext::default(),
            matched_entities: Vec::new(),
            matched_communities: Vec::new(),
            claims: Vec::new(),
            synthesis_text: None,
        };
        assert_eq!(compute_faithfulness(grounded, &empty_ev), 0.0);
    }

    #[test]
    fn test_citation_accuracy_valid_hallucinated_and_utf8() {
        let hits = vec![
            make_hit(1, make_chunk("d1", "A", "alpha", 0)),
            make_hit(2, make_chunk("d2", "B", "beta", 0)),
        ];
        let packed = make_packed("[1] alpha\n[2] beta", &hits);

        assert!((compute_citation_accuracy("Supported by [1] and [2].", &hits, &packed) - 1.0).abs() < 1e-9);
        assert!((compute_citation_accuracy("Mixed [1] and hallucinated [99].", &hits, &packed) - 0.5).abs() < 1e-9);
        assert!((compute_citation_accuracy("Only invalid [99] and [0].", &hits, &packed) - 0.0).abs() < 1e-9);
        assert!(
            (compute_citation_accuracy(
                "Overflow [999999999999999999999999999999] plus [1].",
                &hits,
                &packed
            ) - 0.5)
                .abs()
                < 1e-9
        );
        // Double-bracket wikilink [[1]] is ignored; Thai text next to [1] is UTF-8 safe.
        assert!(
            (compute_citation_accuracy("อ้างอิงภาษาไทย[1]และลิงก์ [[99]]", &hits, &packed) - 1.0)
                .abs()
                < 1e-9
        );
        // No retrieved hits + hallucinated citation => 0.0
        assert_eq!(
            compute_citation_accuracy("Fake [1]", &[], &PackedContext::default()),
            0.0
        );
    }

    #[test]
    fn test_graph_entity_coverage() {
        let hit = make_hit(
            1,
            make_chunk("d1", "MLX Trainer", "Uses Qwen3 LoRA adapters on Apple Silicon", 0),
        );
        let entity = GraphEntity {
            id: "e1".to_string(),
            name: "PanyaForge".to_string(),
            canonical_key: "panyaforge".to_string(),
            entity_type: EntityType::Project,
            aliases: vec!["โรงงานปัญญา".to_string()],
            description: "Local AI foundry".to_string(),
            namespaces: vec!["default".to_string()],
            source_doc_ids: vec!["d1".to_string()],
            source_chunk_ids: vec!["d1#c0".to_string()],
            mention_count: 3,
            degree: 2,
            pagerank: 0.5,
            community_id: Some(0),
            first_seen: String::new(),
            last_seen: String::new(),
        };
        let evidence = RetrievedEvidence {
            packed_context: make_packed("[1] Uses Qwen3 LoRA adapters", std::slice::from_ref(&hit)),
            hits: vec![hit],
            matched_entities: vec![entity],
            matched_communities: Vec::new(),
            claims: Vec::new(),
            synthesis_text: None,
        };

        // 2 of 3 entities covered: "โรงงานปัญญา" (alias in GraphEntity), "Qwen3" (chunk), "CUDA" (missing)
        let query_entities = vec![
            "โรงงานปัญญา".to_string(),
            "Qwen3".to_string(),
            "CUDA".to_string(),
        ];
        let cov = compute_graph_entity_coverage("โรงงานปัญญา Qwen3 CUDA", &query_entities, &evidence);
        assert!((cov - (2.0 / 3.0)).abs() < 1e-9, "got {cov}");
    }

    #[test]
    fn test_generate_self_eval_cases_deterministic_and_diverse() {
        let chunks = vec![
            make_chunk(
                "doc-2",
                "การปรับจูนโมเดลภาษาไทย",
                "การปรับจูนโมเดลภาษาไทยด้วยเทคนิค LoRA บน Apple Silicon MLX ช่วยลดหน่วยความจำได้มาก",
                0,
            ),
            make_chunk(
                "doc-1",
                "Hybrid Retrieval Architecture",
                "Reciprocal Rank Fusion combines BM25 lexical scoring with cosine vector similarity and MMR diversity.",
                0,
            ),
            make_chunk(
                "doc-1",
                "Hybrid Retrieval Architecture",
                "Secondary chunk describing chunking overlap and citation packing.",
                1,
            ),
        ];

        let run1 = generate_self_eval_cases_from_chunks(&chunks, 2);
        let run2 = generate_self_eval_cases_from_chunks(&chunks, 2);
        assert_eq!(run1.len(), 2);
        assert_eq!(run1.len(), run2.len());
        for (a, b) in run1.iter().zip(run2.iter()) {
            assert_eq!(a.query, b.query);
            assert_eq!(a.expected_doc_ids, b.expected_doc_ids);
            assert_eq!(a.expected_keywords, b.expected_keywords);
            assert_eq!(a.reference_answer, b.reference_answer);
            assert!(a.candidate_answer.is_none());
        }

        // First 2 cases should cover both distinct documents (doc-1 and doc-2).
        let doc_ids: HashSet<&str> = run1
            .iter()
            .flat_map(|c| c.expected_doc_ids.iter().map(String::as_str))
            .collect();
        assert!(doc_ids.contains("doc-1"));
        assert!(doc_ids.contains("doc-2"));

        // Requesting 3 cases includes the secondary chunk from doc-1.
        let run3 = generate_self_eval_cases_from_chunks(&chunks, 3);
        assert_eq!(run3.len(), 3);

        // Zero max_cases returns empty.
        assert!(generate_self_eval_cases_from_chunks(&chunks, 0).is_empty());
        assert!(generate_self_eval_cases_from_chunks(&[], 5).is_empty());
    }

    #[test]
    fn test_evaluate_rag_cases_empty_persists_latest_report() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let report = evaluate_rag_cases(&paths, &[], RetrievalMode::Hybrid, 5).unwrap();
        assert_eq!(report.mode, RetrievalMode::Hybrid);
        assert_eq!(report.top_k, 5);
        assert_eq!(report.total_cases, 0);
        assert!(report.mean_recall_at_k.is_finite());
        assert_eq!(report.mean_recall_at_k, 0.0);
        assert!(report.cases.is_empty());

        let saved_path = paths.evals.join(LATEST_RAG_EVAL_FILE);
        assert!(saved_path.is_file());

        let loaded = load_latest_rag_eval(&paths).expect("expected persisted RagEvalReport");
        assert_eq!(loaded.mode, RetrievalMode::Hybrid);
        assert_eq!(loaded.top_k, 5);
        assert_eq!(loaded.total_cases, 0);
        assert_eq!(loaded.evaluated_at, report.evaluated_at);
    }

    #[test]
    fn test_score_case_retrieval_full_bounds_and_stopwords() {
        assert!(is_stopword("the"));
        assert!(is_stopword("และ"));
        assert!(is_stopword("กับ"));
        assert!(is_stopword("ไม่"));
        assert!(!is_stopword("panyaforge"));
        assert!(!is_stopword("กราฟความรู้"));

        assert_eq!(
            strip_citation_markers("คำตอบ[1][2] และ [[3]]"),
            "คำตอบ   และ [[3]]"
        );

        let hit = make_hit(
            1,
            make_chunk(
                "doc-rag",
                "Hybrid RAG",
                "Hybrid RAG uses BM25 and vector search with citation packing.",
                0,
            ),
        );
        let packed = make_packed(
            "[1] Hybrid RAG uses BM25 and vector search with citation packing.",
            std::slice::from_ref(&hit),
        );
        let evidence = RetrievedEvidence {
            hits: vec![hit],
            packed_context: packed,
            matched_entities: Vec::new(),
            matched_communities: vec![GraphCommunity {
                id: 0,
                level: 0,
                title: "Retrieval Engine".to_string(),
                summary_en: "Covers Hybrid RAG and BM25".to_string(),
                summary_th: "ครอบคลุม Hybrid RAG และ BM25".to_string(),
                entity_ids: vec!["e1".to_string()],
                top_entities: vec!["BM25".to_string()],
                top_relations: vec!["uses".to_string()],
                key_findings: vec!["BM25 improves lexical recall".to_string()],
                density: 0.8,
                rank_score: 1.0,
            }],
            claims: Vec::new(),
            synthesis_text: None,
        };

        let case = RagEvalCase {
            query: "How does Hybrid RAG use BM25?".to_string(),
            expected_doc_ids: vec!["doc-rag".to_string()],
            expected_keywords: vec!["bm25".to_string()],
            reference_answer: Some("Hybrid RAG uses BM25 and vector search.".to_string()),
            candidate_answer: None,
        };

        let score = score_case_retrieval(
            &case,
            &evidence,
            &["Hybrid RAG".to_string(), "BM25".to_string()],
            5,
        );
        for val in [
            score.recall_at_k,
            score.precision_at_k,
            score.mrr,
            score.ndcg_at_k,
            score.faithfulness,
            score.answer_relevance,
            score.citation_accuracy,
            score.graph_entity_coverage,
        ] {
            assert!(val.is_finite(), "metric must be finite");
            assert!((0.0..=1.0).contains(&val), "metric {val} out of [0, 1]");
        }
        assert!((score.recall_at_k - 1.0).abs() < 1e-9);
        assert!((score.precision_at_k - 1.0).abs() < 1e-9);
        assert!((score.mrr - 1.0).abs() < 1e-9);
        assert!((score.ndcg_at_k - 1.0).abs() < 1e-9);
        assert!((score.citation_accuracy - 1.0).abs() < 1e-9);
        assert!((score.graph_entity_coverage - 1.0).abs() < 1e-9);
        assert!(score.faithfulness > 0.8);
        assert!(score.answer_relevance > 0.5);
    }

    #[test]
    fn test_compare_retrieval_modes_ranks_all_six_modes() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let paths = StorePaths::from_root(store_root);
        paths.ensure_dirs().unwrap();

        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("hybrid_rag.md"),
            "# Hybrid RAG Engine\n\nPanyaForge combines Okapi BM25F lexical search with dense vector embeddings using Reciprocal Rank Fusion and MMR diversity for grounded retrieval.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("graphrag.md"),
            "# GraphRAG Communities\n\nPanyaForge builds a Knowledge Graph of entities and relations, detects communities, and supports local, global, and hybrid multi-hop GraphRAG synthesis.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("thai_finetune.md"),
            "# คู่มือปรับจูนโมเดลภาษาไทย\n\nPanyaForge รองรับการปรับจูนโมเดลภาษาไทยด้วย LoRA บน Apple Silicon MLX และให้บริการผ่าน vLLM\n",
        )
        .unwrap();

        crate::brain::ingest::ingest_single_path(&paths, &notes_dir, "default", false).unwrap();

        let result = compare_retrieval_modes(&paths, &[], 5).unwrap();
        assert_eq!(result["top_k"].as_u64(), Some(5));
        let total_cases = result["total_cases"].as_u64().unwrap();
        assert!(
            total_cases >= 3,
            "expected at least 3 self-eval cases, got {total_cases}"
        );

        let modes = result["modes"].as_array().expect("modes should be an array");
        assert_eq!(modes.len(), 6);

        let best_mode = result["best_mode"]
            .as_str()
            .expect("best_mode should be a string");
        assert_eq!(modes[0]["mode"].as_str(), Some(best_mode));

        let expected_modes = HashSet::from([
            "bm25",
            "vector",
            "hybrid",
            "graph_local",
            "graph_global",
            "graph_hybrid",
        ]);
        let mut seen_modes = HashSet::new();

        for entry in modes {
            let mode_name = entry["mode"].as_str().expect("mode must be string");
            seen_modes.insert(mode_name);

            for field in [
                "composite_score",
                "mean_recall_at_k",
                "mean_precision_at_k",
                "mean_mrr",
                "mean_ndcg_at_k",
                "mean_faithfulness",
                "mean_citation_accuracy",
                "mean_graph_entity_coverage",
            ] {
                let val = entry[field].as_f64().unwrap_or_else(|| {
                    panic!("missing numeric field {field} for mode {mode_name}")
                });
                assert!(val.is_finite(), "{mode_name}.{field} must be finite");
                assert!(
                    (0.0..=1.0).contains(&val),
                    "{mode_name}.{field} ({val}) must be in [0.0, 1.0]"
                );
            }

            let expected_composite = clamp_unit(
                0.35 * entry["mean_ndcg_at_k"].as_f64().unwrap()
                    + 0.25 * entry["mean_mrr"].as_f64().unwrap()
                    + 0.20 * entry["mean_recall_at_k"].as_f64().unwrap()
                    + 0.20 * entry["mean_faithfulness"].as_f64().unwrap(),
            );
            assert!(
                (entry["composite_score"].as_f64().unwrap() - expected_composite).abs() < 1e-9,
                "composite score formula mismatch for {mode_name}"
            );
        }
        assert_eq!(seen_modes, expected_modes);

        for pair in modes.windows(2) {
            let a = pair[0]["composite_score"].as_f64().unwrap();
            let b = pair[1]["composite_score"].as_f64().unwrap();
            assert!(a >= b, "modes must be ranked descending: {a} < {b}");
        }

        // Explicit case with top_k=0 clamps to top_k=1 and uses the provided case without auto-generation.
        let explicit = vec![RagEvalCase {
            query: "PanyaForge BM25F Reciprocal Rank Fusion".to_string(),
            expected_doc_ids: Vec::new(),
            expected_keywords: vec!["bm25f".to_string(), "fusion".to_string()],
            reference_answer: Some(
                "PanyaForge combines Okapi BM25F lexical search with dense vector embeddings."
                    .to_string(),
            ),
            candidate_answer: None,
        }];
        let explicit_res = compare_retrieval_modes(&paths, &explicit, 0).unwrap();
        assert_eq!(explicit_res["top_k"].as_u64(), Some(1));
        assert_eq!(explicit_res["total_cases"].as_u64(), Some(1));
        assert_eq!(explicit_res["modes"].as_array().unwrap().len(), 6);
    }

    fn make_case_score(query: &str, recall_at_k: f64) -> RagEvalCaseScore {
        RagEvalCaseScore {
            query: query.to_string(),
            recall_at_k,
            precision_at_k: recall_at_k,
            mrr: recall_at_k,
            ndcg_at_k: recall_at_k,
            faithfulness: 0.9,
            answer_relevance: 0.9,
            citation_accuracy: 1.0,
            graph_entity_coverage: 0.85,
        }
    }

    fn make_healthy_report() -> RagEvalReport {
        RagEvalReport {
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            total_cases: 2,
            mean_recall_at_k: 0.95,
            mean_precision_at_k: 0.9,
            mean_mrr: 0.95,
            mean_ndcg_at_k: 0.95,
            mean_faithfulness: 0.88,
            mean_answer_relevance: 0.9,
            mean_citation_accuracy: 0.95,
            mean_graph_entity_coverage: 0.82,
            cases: vec![
                make_case_score("Hybrid RAG BM25F", 1.0),
                make_case_score("GraphRAG communities", 0.9),
            ],
            evaluated_at: "2026-12-26T00:00:00Z".to_string(),
        }
    }

    #[test]
    fn test_diagnose_eval_report_zero_recall() {
        let mut report = make_healthy_report();
        report.mode = RetrievalMode::Bm25;
        report.cases = vec![
            make_case_score("missing Thai policy document", 0.0),
            make_case_score("Hybrid RAG BM25F", 1.0),
        ];
        report.mean_recall_at_k = 0.5;

        let diags = diagnose_eval_report(&report);
        assert_eq!(diags.len(), 1);
        let d = &diags[0];
        assert_eq!(d.severity, "error");
        assert_eq!(d.category, "retrieval");
        assert_eq!(d.query.as_deref(), Some("missing Thai policy document"));
        assert!(d.message_en.contains("hybrid"));
        assert!(d.message_th.contains("graph_hybrid"));
        assert!(d.action.contains("top_k"));
    }

    #[test]
    fn test_diagnose_eval_report_low_faithfulness() {
        let mut report = make_healthy_report();
        report.mean_faithfulness = 0.35;

        let diags = diagnose_eval_report(&report);
        assert_eq!(diags.len(), 1);
        let d = &diags[0];
        assert_eq!(d.severity, "error");
        assert_eq!(d.category, "faithfulness");
        assert!(d.query.is_none());
        assert!(d.message_en.contains("hallucination"));
        assert!(d.message_th.contains("temperature"));
        assert!(d.action.contains("temperature"));
    }

    #[test]
    fn test_diagnose_eval_report_bad_citations() {
        let mut report = make_healthy_report();
        report.mean_citation_accuracy = 0.62;

        let diags = diagnose_eval_report(&report);
        assert_eq!(diags.len(), 1);
        let d = &diags[0];
        assert_eq!(d.severity, "warning");
        assert_eq!(d.category, "citation");
        assert!(d.query.is_none());
        assert!(d.message_en.contains("[N]"));
        assert!(d.message_th.contains("panyaforge bridge export-dataset"));
        assert!(d.action.contains("panyaforge bridge export-dataset"));
    }

    #[test]
    fn test_diagnose_eval_report_low_graph_coverage() {
        let mut report = make_healthy_report();
        report.mean_graph_entity_coverage = 0.25;

        let diags = diagnose_eval_report(&report);
        assert_eq!(diags.len(), 1);
        let d = &diags[0];
        assert_eq!(d.severity, "warning");
        assert_eq!(d.category, "graph_coverage");
        assert!(d.query.is_none());
        assert!(d.message_en.contains("panyaforge graph build"));
        assert!(d.message_th.contains("panyaforge graph build"));
        assert!(d.action.contains("panyaforge graph build"));
    }

    #[test]
    fn test_diagnose_eval_report_healthy_and_multiple_failures() {
        let healthy = make_healthy_report();
        let ok_diags = diagnose_eval_report(&healthy);
        assert_eq!(ok_diags.len(), 1);
        let ok = &ok_diags[0];
        assert_eq!(ok.severity, "ok");
        assert_eq!(ok.category, "health");
        assert!(ok.query.is_none());
        assert!(!ok.message_en.is_empty());
        assert!(!ok.message_th.is_empty());
        assert!(!ok.action.is_empty());

        // Verify Serialize/Deserialize round-trip on EvalDiagnostic.
        let json = serde_json::to_string(&ok_diags).unwrap();
        let parsed: Vec<EvalDiagnostic> = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].severity, "ok");
        assert_eq!(parsed[0].message_th, ok.message_th);

        // Multiple simultaneous failures emit all matching diagnostics and no "ok".
        let mut broken = make_healthy_report();
        broken.cases = vec![make_case_score("unindexed query", 0.0)];
        broken.total_cases = 1;
        broken.mean_recall_at_k = 0.0;
        broken.mean_faithfulness = 0.2;
        broken.mean_citation_accuracy = 0.4;
        broken.mean_graph_entity_coverage = 0.1;

        let broken_diags = diagnose_eval_report(&broken);
        assert_eq!(broken_diags.len(), 4);
        assert!(broken_diags.iter().all(|d| d.severity != "ok"));
        let categories: HashSet<&str> = broken_diags.iter().map(|d| d.category.as_str()).collect();
        assert_eq!(
            categories,
            HashSet::from(["retrieval", "faithfulness", "citation", "graph_coverage"])
        );
    }

    #[test]
    fn test_rag_eval_history_bounded_50_newest_first_and_malformed_lines() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let history_path = rag_eval_history_path(&paths);
        assert_eq!(history_path, paths.evals.join("rag_eval_history.jsonl"));
        assert!(load_rag_eval_history(&paths, 10).is_empty());
        assert!(load_rag_eval_history(&paths, 0).is_empty());

        // Write 55 snapshots; only the latest 50 must remain on disk.
        for idx in 1..=55usize {
            let mut report = make_healthy_report();
            report.top_k = idx;
            report.evaluated_at = format!("2026-12-26T00:00:{idx:02}Z");
            append_rag_eval_history(&paths, &report).unwrap();
        }

        let all = load_rag_eval_history(&paths, 100);
        assert_eq!(all.len(), MAX_RAG_EVAL_HISTORY);
        assert_eq!(all[0].top_k, 55);
        assert_eq!(all[0].evaluated_at, "2026-12-26T00:00:55Z");
        assert_eq!(all[49].top_k, 6);
        assert_eq!(all[49].evaluated_at, "2026-12-26T00:00:06Z");
        // Compact snapshots drop per-case payloads while preserving total_cases.
        assert!(all.iter().all(|r| r.cases.is_empty() && r.total_cases == 2));

        let top3 = load_rag_eval_history(&paths, 3);
        assert_eq!(top3.len(), 3);
        assert_eq!(top3[0].top_k, 55);
        assert_eq!(top3[1].top_k, 54);
        assert_eq!(top3[2].top_k, 53);

        // Inject malformed and blank lines; loader skips them safely.
        let mut raw = fs::read_to_string(&history_path).unwrap();
        raw.push_str("\n{not valid json\n   \n");
        fs::write(&history_path, raw).unwrap();
        let after_malformed = load_rag_eval_history(&paths, 2);
        assert_eq!(after_malformed.len(), 2);
        assert_eq!(after_malformed[0].top_k, 55);
        assert_eq!(after_malformed[1].top_k, 54);

        // evaluate_rag_cases appends to history while keeping the 50-entry cap.
        let evaluated = evaluate_rag_cases(&paths, &[], RetrievalMode::Bm25, 9).unwrap();
        let after_eval = load_rag_eval_history(&paths, 100);
        assert_eq!(after_eval.len(), MAX_RAG_EVAL_HISTORY);
        assert_eq!(after_eval[0].mode, RetrievalMode::Bm25);
        assert_eq!(after_eval[0].top_k, 9);
        assert_eq!(after_eval[0].evaluated_at, evaluated.evaluated_at);
        assert_eq!(after_eval[1].top_k, 55);
        assert_eq!(after_eval[49].top_k, 7);
    }

    #[test]
    fn test_compare_eval_reports_improvement_and_regression_bilingual() {
        let mut baseline = make_healthy_report();
        baseline.mode = RetrievalMode::Bm25;
        baseline.mean_recall_at_k = 0.70;
        baseline.mean_precision_at_k = 0.65;
        baseline.mean_mrr = 0.68;
        baseline.mean_ndcg_at_k = 0.72;
        baseline.mean_faithfulness = 0.70;
        baseline.mean_citation_accuracy = 0.80;
        baseline.mean_graph_entity_coverage = 0.60;

        let improved_report = make_healthy_report();

        // Improvement: baseline -> healthy
        let up = compare_eval_reports(&baseline, &improved_report);
        assert!((up.recall_delta - 0.25).abs() < 1e-9);
        assert!((up.precision_delta - 0.25).abs() < 1e-9);
        assert!((up.mrr_delta - 0.27).abs() < 1e-9);
        assert!((up.ndcg_delta - 0.23).abs() < 1e-9);
        assert!((up.faithfulness_delta - 0.18).abs() < 1e-9);
        assert!((up.citation_delta - 0.15).abs() < 1e-9);
        assert!((up.entity_coverage_delta - 0.22).abs() < 1e-9);
        assert!(up.improved);
        assert!(!up.regressed);
        assert!(up.summary_en.contains("Improved"));
        assert!(up.summary_th.contains("คุณภาพดีขึ้น"));

        // Verify Serialize/Deserialize round-trip on RagEvalDelta.
        let encoded = serde_json::to_string(&up).unwrap();
        let decoded: RagEvalDelta = serde_json::from_str(&encoded).unwrap();
        assert!(decoded.improved);
        assert!(!decoded.regressed);
        assert_eq!(decoded.summary_th, up.summary_th);

        // Regression: healthy -> baseline
        let down = compare_eval_reports(&improved_report, &baseline);
        assert!((down.recall_delta + 0.25).abs() < 1e-9);
        assert!((down.faithfulness_delta + 0.18).abs() < 1e-9);
        assert!(!down.improved);
        assert!(down.regressed);
        assert!(down.summary_en.contains("Regression"));
        assert!(down.summary_th.contains("พบคุณภาพลดลง"));

        // Single-metric significant drop triggers regression even if others hold steady.
        let mut citation_drop = improved_report.clone();
        citation_drop.mean_citation_accuracy = 0.75;
        let single_drop = compare_eval_reports(&improved_report, &citation_drop);
        assert!(!single_drop.improved);
        assert!(single_drop.regressed);
        assert!((single_drop.citation_delta + 0.20).abs() < 1e-9);

        // Identical reports report neither improvement nor regression.
        let flat = compare_eval_reports(&improved_report, &improved_report);
        assert!(!flat.improved);
        assert!(!flat.regressed);
        assert!(flat.summary_en.contains("No significant change"));
        assert!(flat.summary_th.contains("ไม่มีการเปลี่ยนแปลง"));
    }

    fn count_unescaped_pipes(line: &str) -> usize {
        let mut count = 0usize;
        let mut backslashes = 0usize;
        for ch in line.chars() {
            match ch {
                '\\' => backslashes += 1,
                '|' => {
                    if backslashes.is_multiple_of(2) {
                        count += 1;
                    }
                    backslashes = 0;
                }
                _ => backslashes = 0,
            }
        }
        count
    }

    #[test]
    fn test_render_rag_eval_markdown_tables_and_diagnostics() {
        let report = make_healthy_report();
        let diagnostics = diagnose_eval_report(&report);
        let md = render_rag_eval_markdown(&report, &diagnostics);

        assert!(md.contains("# RAG Evaluation Report / รายงานประเมินผล RAG"));
        assert!(md.contains("- **Mode / โหมด:** `hybrid`"));
        assert!(md.contains("- **Top-K:** `5`"));
        assert!(md.contains("- **Total Cases / จำนวนเคส:** `2`"));
        assert!(md.contains("- **Evaluated At / เวลาประเมิน:** `2026-12-26T00:00:00Z`"));

        // Verify all 8 summary metrics appear with expected scores and percentages.
        for expected in [
            "| Recall@k | ความครอบคลุมการค้นคืน (Recall@k) | 0.950 | 95.0% |",
            "| Precision@k | ความแม่นยำการค้นคืน (Precision@k) | 0.900 | 90.0% |",
            "| MRR | อันดับเฉลี่ยส่วนกลับ (MRR) | 0.950 | 95.0% |",
            "| NDCG@k | คุณภาพการจัดอันดับ (NDCG@k) | 0.950 | 95.0% |",
            "| Faithfulness | ความซื่อสัตย์ต่อบริบท (Faithfulness) | 0.880 | 88.0% |",
            "| Answer Relevance | ความตรงประเด็นของคำตอบ (Answer Relevance) | 0.900 | 90.0% |",
            "| Citation Accuracy | ความแม่นยำของการอ้างอิง (Citation Accuracy) | 0.950 | 95.0% |",
            "| Graph Entity Coverage | ความครอบคลุมเอนทิตีในกราฟ (Graph Entity Coverage) | 0.820 | 82.0% |",
        ] {
            assert!(md.contains(expected), "missing summary row: {expected}");
        }

        // Verify per-case table header and rows.
        assert!(md.contains(
            "| 1 | Hybrid RAG BM25F | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.900 | 1.000 | 0.850 |"
        ));
        assert!(md.contains(
            "| 2 | GraphRAG communities | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 1.000 | 0.850 |"
        ));

        // Healthy diagnostic renders as a TIP callout with EN/TH lines and action.
        assert!(md.contains("> [!TIP]"));
        assert!(md.contains("> **OK · `health`**"));
        assert!(md.contains("> - **EN:** "));
        assert!(md.contains("> - **TH:** "));
        assert!(md.contains("> - **Action / แนวทางแก้ไข:** "));

        // Multi-failure report renders CAUTION + WARNING callouts and keeps every line in blockquote.
        let mut broken = make_healthy_report();
        broken.cases = vec![make_case_score("missing query", 0.0)];
        broken.total_cases = 1;
        broken.mean_recall_at_k = 0.0;
        broken.mean_faithfulness = 0.25;
        broken.mean_citation_accuracy = 0.5;
        broken.mean_graph_entity_coverage = 0.2;
        let broken_diags = diagnose_eval_report(&broken);
        let broken_md = render_rag_eval_markdown(&broken, &broken_diags);
        assert!(broken_md.contains("> [!CAUTION]"));
        assert!(broken_md.contains("> [!WARNING]"));
        assert!(broken_md.contains("Query: \"missing query\""));
        let diag_section = broken_md
            .split("## Diagnostics / การวินิจฉัย (EN / TH)")
            .nth(1)
            .expect("diagnostics section present");
        for line in diag_section.lines().filter(|l| !l.trim().is_empty()) {
            assert!(
                line.starts_with("> "),
                "diagnostic line escaped blockquote: {line}"
            );
        }

        // Empty cases + empty diagnostics render clean bilingual fallbacks.
        let empty_md = render_rag_eval_markdown(&RagEvalReport::default(), &[]);
        assert!(empty_md.contains("- **Evaluated At / เวลาประเมิน:** `N/A`"));
        assert!(empty_md
            .contains("_No per-case evaluation results recorded. / ไม่มีข้อมูลผลลัพธ์รายเคส_"));
        assert!(empty_md.contains("> [!NOTE]"));
        assert!(empty_md.contains("No diagnostics reported."));
        assert!(empty_md.contains("ไม่มีรายการวินิจฉัยเพิ่มเติม"));
    }

    #[test]
    fn test_render_rag_eval_markdown_pipe_newline_escaping_and_thai_truncation() {
        let thai_long = "การประเมินผลระบบค้นคืนข้อมูลแบบไฮบริดสำหรับคลังความรู้ภาษาไทยที่เน้นความถูกต้องของการอ้างอิงเอกสารและเอนทิตีในกราฟความรู้";
        let thai_mixed = "ข้อกำหนด | นโยบาย\nการประเมินผลระบบค้นคืนข้อมูลแบบไฮบริดสำหรับคลังความรู้ภาษาไทยที่เน้นความแม่นยำในการอ้างอิง";
        assert!(thai_long.chars().count() > MAX_MARKDOWN_QUERY_CHARS);
        assert!(thai_mixed.chars().count() > MAX_MARKDOWN_QUERY_CHARS);

        let mut report = make_healthy_report();
        report.cases = vec![
            make_case_score("Policy A | B\\|C\nLine 2\r\n\tLine 3", 0.75),
            make_case_score(thai_long, 0.85),
            make_case_score(thai_mixed, 0.65),
        ];
        report.total_cases = report.cases.len();

        let diags = vec![EvalDiagnostic {
            severity: "info".to_string(),
            category: "custom\ncheck".to_string(),
            query: Some("คำค้นภาษาไทย\nบรรทัดสอง".to_string()),
            message_en: "First line\nSecond line".to_string(),
            message_th: "บรรทัดแรก\r\nบรรทัดสอง".to_string(),
            action: "Step 1\nStep 2".to_string(),
        }];

        let md = render_rag_eval_markdown(&report, &diags);

        // Row 1: pipes, backslashes before pipes, and newlines are safely escaped onto one row.
        let row1 = md
            .lines()
            .find(|l| l.starts_with("| 1 | "))
            .expect("row 1 present");
        assert!(row1.contains("Policy A \\| B\\\\\\|C Line 2 Line 3"));
        assert_eq!(count_unescaped_pipes(row1), 11);

        // Row 2: long Thai query is UTF-8 & combining-mark safely truncated with ellipsis.
        let row2 = md
            .lines()
            .find(|l| l.starts_with("| 2 | "))
            .expect("row 2 present");
        assert_eq!(count_unescaped_pipes(row2), 11);
        let expected_thai_cell = format!("{}…", truncate_chars(thai_long, MAX_MARKDOWN_QUERY_CHARS));
        assert!(row2.contains(&format!("| 2 | {expected_thai_cell} | ")));
        assert!(!row2.contains(thai_long));

        // Row 3: Thai + pipe + newline + truncation preserves exact column count and escapes pipe.
        let row3 = md
            .lines()
            .find(|l| l.starts_with("| 3 | "))
            .expect("row 3 present");
        assert_eq!(count_unescaped_pipes(row3), 11);
        assert!(row3.contains("ข้อกำหนด \\| นโยบาย การประเมินผล"));
        assert!(row3.contains("… | "));

        // Custom diagnostic collapses newlines so no line breaks out of the callout blockquote.
        assert!(md.contains("> [!NOTE]"));
        assert!(md.contains("> **INFO · `custom check`** — Query: \"คำค้นภาษาไทย บรรทัดสอง\""));
        assert!(md.contains("> - **EN:** First line Second line"));
        assert!(md.contains("> - **TH:** บรรทัดแรก บรรทัดสอง"));
        assert!(md.contains("> - **Action / แนวทางแก้ไข:** Step 1 Step 2"));
    }

    #[test]
    fn test_empty_eval_and_zero_k_finite_metric_invariants() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Empty query list with k == 0 produces strictly finite metrics in [0.0, 1.0].
        let report_zero_k = evaluate_rag_cases(&paths, &[], RetrievalMode::Hybrid, 0).unwrap();
        assert_eq!(report_zero_k.top_k, 1);
        assert_eq!(report_zero_k.total_cases, 0);
        assert!(report_zero_k.cases.is_empty());
        for val in [
            report_zero_k.mean_recall_at_k,
            report_zero_k.mean_precision_at_k,
            report_zero_k.mean_mrr,
            report_zero_k.mean_ndcg_at_k,
            report_zero_k.mean_faithfulness,
            report_zero_k.mean_answer_relevance,
            report_zero_k.mean_citation_accuracy,
            report_zero_k.mean_graph_entity_coverage,
        ] {
            assert!(val.is_finite() && !val.is_nan() && !val.is_infinite());
            assert!((0.0..=1.0).contains(&val));
            assert_eq!(val, 0.0);
            assert!(!val.is_sign_negative());
        }

        // Huge top_k is cleanly capped to MAX_EVAL_TOP_K without unbounded allocation.
        let report_huge_k =
            evaluate_rag_cases(&paths, &[], RetrievalMode::GraphHybrid, usize::MAX).unwrap();
        assert_eq!(report_huge_k.top_k, MAX_EVAL_TOP_K);
        assert_eq!(report_huge_k.total_cases, 0);

        // Direct ranking metric checks for k == 0, 0 retrieved chunks, 0 relevant chunks, and empty expectations.
        let hit = make_hit(1, make_chunk("doc-1", "Title", "Unrelated body text", 0));
        let case_with_doc = RagEvalCase {
            query: "missing topic".to_string(),
            expected_doc_ids: vec!["doc-missing".to_string()],
            expected_keywords: Vec::new(),
            reference_answer: None,
            candidate_answer: None,
        };
        let case_empty_expect = RagEvalCase {
            query: String::new(),
            expected_doc_ids: Vec::new(),
            expected_keywords: Vec::new(),
            reference_answer: None,
            candidate_answer: None,
        };

        for (rec, prec, mrr, ndcg) in [
            compute_ranking_metrics(&case_with_doc, std::slice::from_ref(&hit), 0),
            compute_ranking_metrics(&case_with_doc, &[], 5),
            compute_ranking_metrics(&case_with_doc, std::slice::from_ref(&hit), 5),
            compute_ranking_metrics(&case_empty_expect, std::slice::from_ref(&hit), 5),
        ] {
            for val in [rec, prec, mrr, ndcg] {
                assert!(val.is_finite());
                assert!((0.0..=1.0).contains(&val));
                assert_eq!(val, 0.0);
            }
        }

        // score_case_retrieval with k == 0 and empty retrieved evidence stays finite in [0.0, 1.0].
        let empty_evidence = RetrievedEvidence {
            hits: Vec::new(),
            packed_context: PackedContext::default(),
            matched_entities: Vec::new(),
            matched_communities: Vec::new(),
            claims: Vec::new(),
            synthesis_text: None,
        };
        let score = score_case_retrieval(&case_with_doc, &empty_evidence, &[], 0);
        for val in [
            score.recall_at_k,
            score.precision_at_k,
            score.mrr,
            score.ndcg_at_k,
            score.faithfulness,
            score.answer_relevance,
            score.citation_accuracy,
            score.graph_entity_coverage,
        ] {
            assert!(val.is_finite());
            assert!((0.0..=1.0).contains(&val));
            assert_eq!(val, 0.0);
        }

        // Huge sample_count / max_cases and huge ideal_count are cleanly bounded.
        let many_chunks: Vec<BrainChunk> = (0..(MAX_SELF_EVAL_CASES + 25))
            .map(|i| {
                make_chunk(
                    &format!("doc-{i}"),
                    &format!("Topic {i}"),
                    &format!("Distinctive benchmark knowledge body for topic {i}"),
                    0,
                )
            })
            .collect();
        let capped = generate_self_eval_cases_from_chunks(&many_chunks, usize::MAX);
        assert_eq!(capped.len(), MAX_SELF_EVAL_CASES);

        assert_eq!(compute_binary_ndcg(&[true, false], 0), 0.0);
        let ndcg_huge_ideal = compute_binary_ndcg(&[true, false], usize::MAX);
        assert!(ndcg_huge_ideal.is_finite() && (0.0..=1.0).contains(&ndcg_huge_ideal));

        // clamp_unit normalizes non-finite and negative zero values.
        for raw in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, -5.0, 2.5] {
            let clamped = clamp_unit(raw);
            assert!(clamped.is_finite() && (0.0..=1.0).contains(&clamped));
            assert!(!clamped.is_sign_negative());
        }
    }

    #[test]
    fn test_corrupted_history_jsonl_resilience() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let mut r1 = make_healthy_report();
        r1.top_k = 1;
        r1.evaluated_at = "2026-12-26T00:00:01Z".to_string();
        r1.mean_recall_at_k = 2.5;
        r1.mean_mrr = -0.3;

        let mut r2 = make_healthy_report();
        r2.top_k = 2;
        r2.evaluated_at = "2026-12-26T00:00:02Z".to_string();

        let mut r3 = make_healthy_report();
        r3.top_k = 3;
        r3.evaluated_at = "2026-12-26T00:00:03Z".to_string();

        let mut bytes = Vec::new();
        // UTF-8 BOM followed by valid entry 1
        bytes.extend_from_slice(b"\xEF\xBB\xBF");
        bytes.extend_from_slice(serde_json::to_string(&r1).unwrap().as_bytes());
        bytes.push(b'\n');
        // Truncated JSON line
        bytes.extend_from_slice(b"{\"mode\":\"hybrid\",\"top_k\":99,\"total_cases\":");
        bytes.push(b'\n');
        // Invalid UTF-8 bytes mid-line (simulates interrupted multi-byte write)
        bytes.extend_from_slice(b"\xff\xfe\xe0\xb8truncated-thai\n");
        // Valid entry 2 with CRLF
        bytes.extend_from_slice(serde_json::to_string(&r2).unwrap().as_bytes());
        bytes.extend_from_slice(b"\r\n");
        // Blank and wrong-type JSON lines
        bytes.extend_from_slice(b"   \nnull\n12345\n[]\n");
        // Valid entry 3
        bytes.extend_from_slice(serde_json::to_string(&r3).unwrap().as_bytes());
        bytes.push(b'\n');
        // Trailing truncated entry without newline
        bytes.extend_from_slice(b"{\"mode\":\"bm25\"");

        let history_path = rag_eval_history_path(&paths);
        fs::write(history_path, bytes).unwrap();

        let loaded = load_rag_eval_history(&paths, usize::MAX);
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0].top_k, 3);
        assert_eq!(loaded[1].top_k, 2);
        assert_eq!(loaded[2].top_k, 1);
        // Out-of-range values loaded from disk are clamped into [0.0, 1.0].
        assert_eq!(loaded[2].mean_recall_at_k, 1.0);
        assert_eq!(loaded[2].mean_mrr, 0.0);

        // Appending onto a corrupted history file succeeds and self-heals valid entries.
        let mut r4 = make_healthy_report();
        r4.top_k = 4;
        r4.evaluated_at = "2026-12-26T00:00:04Z".to_string();
        append_rag_eval_history(&paths, &r4).unwrap();

        let healed = load_rag_eval_history(&paths, 10);
        assert_eq!(healed.len(), 4);
        assert_eq!(healed[0].top_k, 4);
        assert_eq!(healed[1].top_k, 3);
        assert_eq!(healed[2].top_k, 2);
        assert_eq!(healed[3].top_k, 1);
    }

    #[test]
    fn test_render_rag_eval_markdown_table_injection_hardening() {
        let mut report = make_healthy_report();
        report.evaluated_at = "2026-12-26 | `code`\r\n| injected | row |".to_string();
        report.mean_recall_at_k = f64::NAN;
        report.mean_precision_at_k = f64::INFINITY;
        report.mean_mrr = f64::NEG_INFINITY;
        report.mean_ndcg_at_k = 3.25;
        report.cases = vec![
            RagEvalCaseScore {
                query: "q1 | 1.0 | 1.0\n|---|---|---|\n| 2 | evil".to_string(),
                recall_at_k: f64::NAN,
                precision_at_k: f64::INFINITY,
                mrr: -1.0,
                ndcg_at_k: 4.2,
                faithfulness: 0.5,
                answer_relevance: 0.5,
                citation_accuracy: 0.5,
                graph_entity_coverage: 0.5,
            },
            make_case_score("ctrl\0\x07|pipe\r\nnext", 0.5),
        ];
        report.total_cases = report.cases.len();

        let diags = vec![EvalDiagnostic {
            severity: "warn | bad\r\nline".to_string(),
            category: "cat | `tick`\nbreak".to_string(),
            query: Some("query | pipe\r\n| fake | table |".to_string()),
            message_en: "EN note | col1 | col2\r\n> breakout".to_string(),
            message_th: "บันทึก | คอลัมน์\nบรรทัดใหม่".to_string(),
            action: "Fix | run `panyaforge graph build`\r\nnow".to_string(),
        }];

        let md = render_rag_eval_markdown(&report, &diags);
        assert!(!md.contains('\r'), "rendered markdown must not contain CR");
        assert!(!md.contains("NaN"), "rendered markdown must not contain NaN");
        assert!(!md.contains("inf"), "rendered markdown must not contain inf");

        // Metadata line escapes pipes/newlines/backticks and stays on a single bullet.
        let eval_at_line = md
            .lines()
            .find(|l| l.starts_with("- **Evaluated At / เวลาประเมิน:** "))
            .expect("evaluated_at metadata line present");
        assert_eq!(count_unescaped_pipes(eval_at_line), 0);
        assert!(eval_at_line.contains("\\| 'code' \\| injected \\| row \\|"));

        // Per-case table contains only the header, separator, and 2 data rows, each with 11 unescaped pipes.
        let per_case_section = md
            .split("## Per-Case Results / ผลลัพธ์รายเคส")
            .nth(1)
            .and_then(|s| s.split("## Diagnostics / การวินิจฉัย (EN / TH)").next())
            .expect("per-case section present");
        let table_lines: Vec<&str> = per_case_section
            .lines()
            .filter(|l| !l.trim().is_empty())
            .collect();
        assert_eq!(table_lines.len(), 4);
        for line in table_lines {
            assert_eq!(
                count_unescaped_pipes(line),
                11,
                "unexpected pipe count in row: {line}"
            );
        }

        // Every diagnostic line stays inside the blockquote and escapes all pipes.
        let diag_section = md
            .split("## Diagnostics / การวินิจฉัย (EN / TH)")
            .nth(1)
            .expect("diagnostics section present");
        let diag_lines: Vec<&str> = diag_section
            .lines()
            .filter(|l| !l.trim().is_empty())
            .collect();
        assert_eq!(diag_lines.len(), 5);
        for line in diag_lines {
            assert!(line.starts_with("> "), "line escaped blockquote: {line}");
            assert_eq!(
                count_unescaped_pipes(line),
                0,
                "unescaped pipe in diagnostic line: {line}"
            );
        }
    }

    #[test]
    fn test_compare_eval_reports_zero_baseline_and_non_finite_inputs() {
        let zero_baseline = RagEvalReport::default();
        let zero_current = RagEvalReport::default();

        // Zero baseline vs zero current: all deltas are finite 0.0, neither improved nor regressed.
        let flat = compare_eval_reports(&zero_baseline, &zero_current);
        for d in [
            flat.recall_delta,
            flat.precision_delta,
            flat.mrr_delta,
            flat.ndcg_delta,
            flat.faithfulness_delta,
            flat.citation_delta,
            flat.entity_coverage_delta,
        ] {
            assert!(d.is_finite());
            assert_eq!(d, 0.0);
            assert!(!d.is_sign_negative());
        }
        assert!(!flat.improved);
        assert!(!flat.regressed);
        assert!(flat.summary_en.contains("No significant change"));
        assert!(flat.summary_th.contains("ไม่มีการเปลี่ยนแปลง"));
        assert!(!flat.summary_en.contains("NaN") && !flat.summary_en.contains("inf"));
        assert!(!flat.summary_th.contains("NaN") && !flat.summary_th.contains("inf"));

        // Zero baseline vs healthy current: positive finite deltas and improved == true.
        let healthy = make_healthy_report();
        let gained = compare_eval_reports(&zero_baseline, &healthy);
        assert!(gained.improved);
        assert!(!gained.regressed);
        assert!((gained.recall_delta - healthy.mean_recall_at_k).abs() < 1e-9);
        assert!((gained.ndcg_delta - healthy.mean_ndcg_at_k).abs() < 1e-9);
        assert!(gained.summary_en.contains("Improved"));
        assert!(gained.summary_th.contains("คุณภาพดีขึ้น"));

        // Healthy baseline vs zero current: negative finite deltas and regressed == true.
        let dropped = compare_eval_reports(&healthy, &zero_current);
        assert!(!dropped.improved);
        assert!(dropped.regressed);
        assert!((dropped.recall_delta + healthy.mean_recall_at_k).abs() < 1e-9);
        assert!(dropped.summary_en.contains("Regression"));
        assert!(dropped.summary_th.contains("พบคุณภาพลดลง"));

        // Non-finite metrics in baseline report clamp cleanly to 0.0 for both compare and diagnose.
        let non_finite = RagEvalReport {
            mean_recall_at_k: f64::NAN,
            mean_precision_at_k: f64::INFINITY,
            mean_mrr: f64::NEG_INFINITY,
            mean_ndcg_at_k: f64::NAN,
            mean_faithfulness: f64::NAN,
            mean_answer_relevance: f64::INFINITY,
            mean_citation_accuracy: f64::NAN,
            mean_graph_entity_coverage: f64::NEG_INFINITY,
            cases: vec![make_case_score("zero-metric-query", f64::NAN)],
            ..RagEvalReport::default()
        };
        let sanitized_cmp = compare_eval_reports(&non_finite, &zero_current);
        assert!(!sanitized_cmp.improved && !sanitized_cmp.regressed);
        for d in [
            sanitized_cmp.recall_delta,
            sanitized_cmp.precision_delta,
            sanitized_cmp.mrr_delta,
            sanitized_cmp.ndcg_delta,
            sanitized_cmp.faithfulness_delta,
            sanitized_cmp.citation_delta,
            sanitized_cmp.entity_coverage_delta,
        ] {
            assert!(d.is_finite() && d == 0.0);
        }

        let diags = diagnose_eval_report(&non_finite);
        assert_eq!(diags.len(), 4);
        for d in diags {
            assert!(!d.message_en.contains("NaN") && !d.message_en.contains("inf"));
            assert!(!d.message_th.contains("NaN") && !d.message_th.contains("inf"));
        }
    }

    fn assert_finite_unit_metrics(report: &RagEvalReport) {
        for val in [
            report.mean_recall_at_k,
            report.mean_precision_at_k,
            report.mean_mrr,
            report.mean_ndcg_at_k,
            report.mean_faithfulness,
            report.mean_answer_relevance,
            report.mean_citation_accuracy,
            report.mean_graph_entity_coverage,
        ] {
            assert!(val.is_finite(), "mean metric must be finite, got {val}");
            assert!(
                (0.0..=1.0).contains(&val),
                "mean metric must be in [0.0, 1.0], got {val}"
            );
            assert!(!val.is_sign_negative(), "mean metric must not be -0.0");
        }
        for score in &report.cases {
            for val in [
                score.recall_at_k,
                score.precision_at_k,
                score.mrr,
                score.ndcg_at_k,
                score.faithfulness,
                score.answer_relevance,
                score.citation_accuracy,
                score.graph_entity_coverage,
            ] {
                assert!(val.is_finite(), "case metric must be finite, got {val}");
                assert!(
                    (0.0..=1.0).contains(&val),
                    "case metric must be in [0.0, 1.0], got {val}"
                );
                assert!(!val.is_sign_negative(), "case metric must not be -0.0");
            }
        }
    }

    #[test]
    fn test_evaluate_rag_cases_scoped_isolates_alpha_from_beta() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let alpha_dir = dir.path().join("alpha_notes");
        let beta_dir = dir.path().join("beta_notes");
        fs::create_dir_all(&alpha_dir).unwrap();
        fs::create_dir_all(&beta_dir).unwrap();

        fs::write(
            alpha_dir.join("alpha_meridian.md"),
            "# Alpha Meridian Architecture\n\n[[MeridianCore]] uses [[QuantumLattice]] and connects to [[DeterministicRRF]] for scoped retrieval pipelines.\n[[QuantumLattice]] depends on [[MeridianCore]] to verify grounded citations inside the alpha workspace.\n",
        )
        .unwrap();
        fs::write(
            beta_dir.join("beta_cobalt.md"),
            "# Beta Cobalt Vault\n\n[[CobaltLedger]] uses [[VelvetCipher]] and connects to [[IsolatedVault]] for private settlement workflows.\n[[VelvetCipher]] depends on [[CobaltLedger]] to protect confidential records inside the beta workspace.\n",
        )
        .unwrap();

        crate::brain::ingest::ingest_single_path(&paths, &alpha_dir, "alpha", false).unwrap();
        crate::brain::ingest::ingest_single_path(&paths, &beta_dir, "beta", false).unwrap();
        crate::graphrag::build_graph_from_brain(&paths).unwrap();

        let all_chunks = load_chunks(&paths).unwrap();
        let alpha_doc_id = all_chunks
            .iter()
            .find(|c| c.namespace == "alpha")
            .expect("alpha chunk ingested")
            .doc_id
            .clone();
        let beta_doc_id = all_chunks
            .iter()
            .find(|c| c.namespace == "beta")
            .expect("beta chunk ingested")
            .doc_id
            .clone();

        let alpha_case = RagEvalCase {
            query: "MeridianCore QuantumLattice DeterministicRRF".to_string(),
            expected_doc_ids: vec![alpha_doc_id],
            expected_keywords: vec!["meridiancore".to_string(), "quantumlattice".to_string()],
            reference_answer: Some(
                "MeridianCore uses QuantumLattice and connects to DeterministicRRF.".to_string(),
            ),
            candidate_answer: None,
        };
        let beta_case = RagEvalCase {
            query: "CobaltLedger VelvetCipher IsolatedVault".to_string(),
            expected_doc_ids: vec![beta_doc_id],
            expected_keywords: vec!["cobaltledger".to_string(), "velvetcipher".to_string()],
            reference_answer: Some(
                "CobaltLedger uses VelvetCipher and connects to IsolatedVault.".to_string(),
            ),
            candidate_answer: None,
        };

        let cases = [alpha_case, beta_case.clone()];
        let alpha_scopes = ["alpha".to_string()];

        for mode in ALL_RETRIEVAL_MODES {
            let report =
                evaluate_rag_cases_scoped(&paths, &cases, mode, 5, Some(alpha_scopes.as_slice()))
                    .unwrap();
            assert_eq!(report.mode, mode);
            assert_eq!(report.top_k, 5);
            assert_eq!(report.total_cases, 2);
            assert_eq!(report.cases.len(), 2);
            assert_finite_unit_metrics(&report);

            let alpha_score = &report.cases[0];
            let beta_score = &report.cases[1];

            if matches!(
                mode,
                RetrievalMode::Bm25
                    | RetrievalMode::Vector
                    | RetrievalMode::Hybrid
                    | RetrievalMode::GraphLocal
                    | RetrievalMode::GraphHybrid
            ) {
                assert!(
                    alpha_score.recall_at_k > 0.0,
                    "expected alpha recall > 0.0 in mode {}",
                    mode.as_str()
                );
                assert!(
                    alpha_score.mrr > 0.0,
                    "expected alpha MRR > 0.0 in mode {}",
                    mode.as_str()
                );
            }

            if matches!(mode, RetrievalMode::Bm25 | RetrievalMode::Hybrid) {
                assert!((alpha_score.recall_at_k - 1.0).abs() < 1e-9);
                assert!((alpha_score.mrr - 1.0).abs() < 1e-9);
                assert!((alpha_score.ndcg_at_k - 1.0).abs() < 1e-9);
            }

            // Beta chunks must never match when scoped strictly to alpha.
            assert_eq!(
                beta_score.recall_at_k,
                0.0,
                "beta leaked recall in mode {}",
                mode.as_str()
            );
            assert_eq!(
                beta_score.precision_at_k,
                0.0,
                "beta leaked precision in mode {}",
                mode.as_str()
            );
            assert_eq!(
                beta_score.mrr,
                0.0,
                "beta leaked MRR in mode {}",
                mode.as_str()
            );
            assert_eq!(
                beta_score.ndcg_at_k,
                0.0,
                "beta leaked NDCG in mode {}",
                mode.as_str()
            );
            assert_eq!(
                beta_score.graph_entity_coverage,
                0.0,
                "beta leaked entity coverage in mode {}",
                mode.as_str()
            );

            if mode == RetrievalMode::Bm25 {
                assert_eq!(beta_score.faithfulness, 0.0);
                assert_eq!(beta_score.citation_accuracy, 0.0);
            }
        }

        // Unrestricted evaluation (allowed_scopes = None) delegates to evaluate_rag_cases_report
        // and retrieves the beta document normally.
        let unrestricted = evaluate_rag_cases_scoped(
            &paths,
            std::slice::from_ref(&beta_case),
            RetrievalMode::Hybrid,
            5,
            None,
        )
        .unwrap();
        assert_finite_unit_metrics(&unrestricted);
        assert_eq!(unrestricted.total_cases, 1);
        assert!((unrestricted.cases[0].recall_at_k - 1.0).abs() < 1e-9);
        assert!((unrestricted.cases[0].mrr - 1.0).abs() < 1e-9);
        assert!((unrestricted.cases[0].ndcg_at_k - 1.0).abs() < 1e-9);

        // Scoped evaluation must not overwrite global persisted latest_rag_eval.json.
        assert!(!paths.evals.join(LATEST_RAG_EVAL_FILE).exists());
    }

    #[test]
    fn test_evaluate_rag_cases_scoped_empty_scopes_returns_finite_unit_metrics() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let alpha_dir = dir.path().join("alpha_only");
        fs::create_dir_all(&alpha_dir).unwrap();
        fs::write(
            alpha_dir.join("alpha_doc.md"),
            "# Alpha Only\n\nMeridianCore uses QuantumLattice for deterministic scoped retrieval.\n",
        )
        .unwrap();

        crate::brain::ingest::ingest_single_path(&paths, &alpha_dir, "alpha", false).unwrap();
        crate::graphrag::build_graph_from_brain(&paths).unwrap();

        let alpha_doc_id = load_chunks(&paths)
            .unwrap()
            .into_iter()
            .next()
            .expect("ingested alpha chunk")
            .doc_id;

        let cases = [RagEvalCase {
            query: "MeridianCore QuantumLattice".to_string(),
            expected_doc_ids: vec![alpha_doc_id],
            expected_keywords: vec!["meridiancore".to_string()],
            reference_answer: Some("MeridianCore uses QuantumLattice.".to_string()),
            candidate_answer: None,
        }];

        let empty_scopes: [String; 0] = [];
        let blank_scopes = ["   ".to_string()];

        for mode in ALL_RETRIEVAL_MODES {
            for scopes in [empty_scopes.as_slice(), blank_scopes.as_slice()] {
                let report =
                    evaluate_rag_cases_scoped(&paths, &cases, mode, 5, Some(scopes)).unwrap();
                assert_eq!(report.mode, mode);
                assert_eq!(report.top_k, 5);
                assert_eq!(report.total_cases, 1);
                assert_eq!(report.cases.len(), 1);
                assert_finite_unit_metrics(&report);

                assert_eq!(report.mean_recall_at_k, 0.0);
                assert_eq!(report.mean_precision_at_k, 0.0);
                assert_eq!(report.mean_mrr, 0.0);
                assert_eq!(report.mean_ndcg_at_k, 0.0);
                assert_eq!(report.mean_faithfulness, 0.0);
                assert_eq!(report.mean_answer_relevance, 0.0);
                assert_eq!(report.mean_citation_accuracy, 0.0);
                assert_eq!(report.mean_graph_entity_coverage, 0.0);
            }

            let empty_cases_report =
                evaluate_rag_cases_scoped(&paths, &[], mode, 0, Some(empty_scopes.as_slice()))
                    .unwrap();
            assert_eq!(empty_cases_report.top_k, 1);
            assert_eq!(empty_cases_report.total_cases, 0);
            assert!(empty_cases_report.cases.is_empty());
            assert_finite_unit_metrics(&empty_cases_report);
        }
    }

    #[test]
    fn test_evaluate_agentic_reranked_mode_scores_multihop_cases() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();

        fs::write(
            notes_dir.join("hop1_orion.md"),
            "# Project Orion Architecture\n\nProject Orion delegates all vector indexing to SolsticeEngine. SolsticeEngine coordinates multi-hop shard routing across local knowledge vaults.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("hop2_solstice.md"),
            "# SolsticeEngine Internals\n\nSolsticeEngine uses DeterministicMaxSim scoring over QuantizedTokenVectors to rank multi-hop passages with sub-millisecond latency.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("distractor_recipes.md"),
            "# Thai Basil Stir Fry\n\nPad Kra Pao uses holy basil, garlic, bird-eye chili, and jasmine rice served with a crispy fried egg.\n",
        )
        .unwrap();

        crate::brain::ingest::ingest_single_path(&paths, &notes_dir, "default", false).unwrap();

        let all_chunks = load_chunks(&paths).unwrap();
        let hop1_doc_id = all_chunks
            .iter()
            .find(|c| c.text.contains("Project Orion"))
            .expect("hop1 chunk ingested")
            .doc_id
            .clone();
        let hop2_doc_id = all_chunks
            .iter()
            .find(|c| c.text.contains("DeterministicMaxSim"))
            .expect("hop2 chunk ingested")
            .doc_id
            .clone();
        assert_ne!(hop1_doc_id, hop2_doc_id);

        let cases = [
            RagEvalCase {
                query: "How does Project Orion score passages with DeterministicMaxSim?".to_string(),
                expected_doc_ids: vec![hop1_doc_id, hop2_doc_id.clone()],
                expected_keywords: vec![
                    "solsticeengine".to_string(),
                    "deterministicmaxsim".to_string(),
                ],
                reference_answer: Some(
                    "Project Orion delegates vector indexing to SolsticeEngine, which uses DeterministicMaxSim scoring over QuantizedTokenVectors."
                        .to_string(),
                ),
                candidate_answer: None,
            },
            RagEvalCase {
                query: "SolsticeEngine DeterministicMaxSim QuantizedTokenVectors".to_string(),
                expected_doc_ids: vec![hop2_doc_id],
                expected_keywords: vec![
                    "solsticeengine".to_string(),
                    "deterministicmaxsim".to_string(),
                ],
                reference_answer: Some(
                    "SolsticeEngine uses DeterministicMaxSim scoring over QuantizedTokenVectors."
                        .to_string(),
                ),
                candidate_answer: None,
            },
        ];

        let report = evaluate_agentic_reranked_mode(&paths, &cases, 5, None).unwrap();
        assert_eq!(report.mode, RetrievalMode::Hybrid);
        assert_eq!(report.top_k, 5);
        assert_eq!(report.total_cases, 2);
        assert_eq!(report.cases.len(), 2);
        assert_finite_unit_metrics(&report);

        assert!(
            report.cases[0].recall_at_k >= 0.5,
            "expected multi-hop recall >= 0.5, got {}",
            report.cases[0].recall_at_k
        );
        assert!(report.cases[0].mrr > 0.0);
        assert!(report.cases[0].ndcg_at_k > 0.0);
        assert!(report.cases[0].faithfulness > 0.0);
        assert!(report.cases[0].citation_accuracy > 0.0);

        assert!((report.cases[1].recall_at_k - 1.0).abs() < 1e-9);
        assert!(report.cases[1].mrr > 0.0);
        assert!(report.cases[1].ndcg_at_k > 0.0);

        assert!(report.mean_recall_at_k >= 0.75);
        assert!(report.mean_mrr > 0.0);
        assert!(report.mean_ndcg_at_k > 0.0);

        // Edge cases: top_k == 0 clamps to 1, usize::MAX clamps to MAX_EVAL_TOP_K, empty cases stay finite 0.0.
        let empty_zero_k = evaluate_agentic_reranked_mode(&paths, &[], 0, None).unwrap();
        assert_eq!(empty_zero_k.mode, RetrievalMode::Hybrid);
        assert_eq!(empty_zero_k.top_k, 1);
        assert_eq!(empty_zero_k.total_cases, 0);
        assert!(empty_zero_k.cases.is_empty());
        assert_finite_unit_metrics(&empty_zero_k);
        assert_eq!(empty_zero_k.mean_recall_at_k, 0.0);

        let empty_huge_k = evaluate_agentic_reranked_mode(&paths, &[], usize::MAX, None).unwrap();
        assert_eq!(empty_huge_k.top_k, MAX_EVAL_TOP_K);
        assert_eq!(empty_huge_k.total_cases, 0);

        // Must not overwrite global persisted evaluation artifacts.
        assert!(!paths.evals.join(LATEST_RAG_EVAL_FILE).exists());
    }

    #[test]
    fn test_evaluate_agentic_reranked_mode_enforces_scope_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let alpha_dir = dir.path().join("alpha_notes");
        let beta_dir = dir.path().join("beta_notes");
        fs::create_dir_all(&alpha_dir).unwrap();
        fs::create_dir_all(&beta_dir).unwrap();

        fs::write(
            alpha_dir.join("alpha_meridian.md"),
            "# Alpha Meridian Architecture\n\nMeridianCore uses QuantumLattice and connects to DeterministicRRF for scoped multi-hop retrieval inside the alpha workspace.\n",
        )
        .unwrap();
        fs::write(
            beta_dir.join("beta_cobalt.md"),
            "# Beta Cobalt Vault\n\nCobaltLedger uses VelvetCipher and connects to IsolatedVault for private settlement workflows inside the beta workspace.\n",
        )
        .unwrap();

        crate::brain::ingest::ingest_single_path(&paths, &alpha_dir, "alpha", false).unwrap();
        crate::brain::ingest::ingest_single_path(&paths, &beta_dir, "beta", false).unwrap();

        let all_chunks = load_chunks(&paths).unwrap();
        let alpha_doc_id = all_chunks
            .iter()
            .find(|c| c.namespace == "alpha")
            .expect("alpha chunk ingested")
            .doc_id
            .clone();
        let beta_doc_id = all_chunks
            .iter()
            .find(|c| c.namespace == "beta")
            .expect("beta chunk ingested")
            .doc_id
            .clone();

        let alpha_case = RagEvalCase {
            query: "MeridianCore QuantumLattice DeterministicRRF".to_string(),
            expected_doc_ids: vec![alpha_doc_id],
            expected_keywords: vec!["meridiancore".to_string(), "quantumlattice".to_string()],
            reference_answer: Some(
                "MeridianCore uses QuantumLattice and connects to DeterministicRRF.".to_string(),
            ),
            candidate_answer: None,
        };
        let beta_case = RagEvalCase {
            query: "CobaltLedger VelvetCipher IsolatedVault".to_string(),
            expected_doc_ids: vec![beta_doc_id],
            expected_keywords: vec!["cobaltledger".to_string(), "velvetcipher".to_string()],
            reference_answer: Some(
                "CobaltLedger uses VelvetCipher and connects to IsolatedVault.".to_string(),
            ),
            candidate_answer: None,
        };

        let cases = [alpha_case, beta_case.clone()];
        let alpha_scopes = ["alpha".to_string()];

        let scoped =
            evaluate_agentic_reranked_mode(&paths, &cases, 5, Some(alpha_scopes.as_slice()))
                .unwrap();
        assert_eq!(scoped.mode, RetrievalMode::Hybrid);
        assert_eq!(scoped.top_k, 5);
        assert_eq!(scoped.total_cases, 2);
        assert_eq!(scoped.cases.len(), 2);
        assert_finite_unit_metrics(&scoped);

        // Alpha query succeeds within alpha scope.
        assert!((scoped.cases[0].recall_at_k - 1.0).abs() < 1e-9);
        assert!(scoped.cases[0].mrr > 0.0);
        assert!(scoped.cases[0].ndcg_at_k > 0.0);

        // Beta chunks must never leak under alpha scope.
        assert_eq!(scoped.cases[1].recall_at_k, 0.0);
        assert_eq!(scoped.cases[1].precision_at_k, 0.0);
        assert_eq!(scoped.cases[1].mrr, 0.0);
        assert_eq!(scoped.cases[1].ndcg_at_k, 0.0);
        assert_eq!(scoped.cases[1].graph_entity_coverage, 0.0);

        // Empty and whitespace-only scope lists must fail closed with 0 hits per case.
        let empty_scopes: [String; 0] = [];
        let blank_scopes = ["   ".to_string()];
        for denied_scopes in [empty_scopes.as_slice(), blank_scopes.as_slice()] {
            let denied =
                evaluate_agentic_reranked_mode(&paths, &cases, 5, Some(denied_scopes)).unwrap();
            assert_eq!(denied.mode, RetrievalMode::Hybrid);
            assert_eq!(denied.top_k, 5);
            assert_eq!(denied.total_cases, 2);
            assert_eq!(denied.cases.len(), 2);
            assert_finite_unit_metrics(&denied);

            assert_eq!(denied.mean_recall_at_k, 0.0);
            assert_eq!(denied.mean_precision_at_k, 0.0);
            assert_eq!(denied.mean_mrr, 0.0);
            assert_eq!(denied.mean_ndcg_at_k, 0.0);
            assert_eq!(denied.mean_faithfulness, 0.0);
            assert_eq!(denied.mean_answer_relevance, 0.0);
            assert_eq!(denied.mean_citation_accuracy, 0.0);
            assert_eq!(denied.mean_graph_entity_coverage, 0.0);
        }

        // Unrestricted evaluation (allowed_scopes = None) retrieves the beta document normally.
        let unrestricted =
            evaluate_agentic_reranked_mode(&paths, std::slice::from_ref(&beta_case), 5, None)
                .unwrap();
        assert_finite_unit_metrics(&unrestricted);
        assert_eq!(unrestricted.total_cases, 1);
        assert!((unrestricted.cases[0].recall_at_k - 1.0).abs() < 1e-9);
        assert!(unrestricted.cases[0].mrr > 0.0);

        // Scoped evaluation must not overwrite global persisted latest_rag_eval.json.
        assert!(!paths.evals.join(LATEST_RAG_EVAL_FILE).exists());
    }

    #[test]
    fn test_generate_feedback_eval_cases_empty_and_thai_english_feedback() {
        use crate::bridge::flywheel::{log_retrieval_feedback, FeedbackKind, LogFeedbackRequest};

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        // Empty store returns empty vec for both positive and zero limits.
        assert!(generate_feedback_eval_cases(&paths, None, 10)
            .unwrap()
            .is_empty());
        assert!(generate_feedback_eval_cases(&paths, Some("default"), 0)
            .unwrap()
            .is_empty());

        // Ingest a real document so we verify chunk_id -> doc_id resolution, dedup, and raw fallback.
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("hybrid_rag.md"),
            "# PanyaForge Hybrid RAG\n\nPanyaForge combines BM25 lexical search with dense vectors via Reciprocal Rank Fusion.\n",
        )
        .unwrap();
        crate::brain::ingest::ingest_single_path(&paths, &notes_dir, "default", false).unwrap();

        let chunks = load_chunks(&paths).unwrap();
        let real_chunk = chunks
            .iter()
            .find(|c| c.text.contains("Reciprocal Rank Fusion"))
            .expect("ingested hybrid_rag chunk");
        let real_chunk_id = real_chunk.id.clone();
        let real_doc_id = real_chunk.doc_id.clone();

        // Log English correction feedback with chunk ID + same doc ID (dedup) + unmapped raw chunk ID.
        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::UserCorrection,
                query: "How does PanyaForge Hybrid RAG fuse BM25 and vectors?".to_string(),
                namespace: Some("default".to_string()),
                expected_answer: Some(
                    "PanyaForge Hybrid RAG fuses BM25 lexical search with dense vectors via Reciprocal Rank Fusion."
                        .to_string(),
                ),
                correct_chunk_ids: vec![
                    real_chunk_id.clone(),
                    real_doc_id.clone(),
                    "unmapped-chunk-99".to_string(),
                ],
                wrong_chunk_ids: vec!["distractor-chunk-1".to_string()],
                bad_answer: Some("It only runs regex.".to_string()),
                top_score: Some(0.22),
                agent_id: Some("eval-test-agent".to_string()),
                note: Some("english user correction".to_string()),
            },
        )
        .unwrap();

        // Log case-insensitive duplicate query — must be skipped.
        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::WrongCitation,
                query: "how does panyaforge hybrid rag fuse bm25 and vectors?".to_string(),
                namespace: Some("default".to_string()),
                expected_answer: Some(
                    "PanyaForge Hybrid RAG fuses BM25 lexical search with dense vectors via Reciprocal Rank Fusion."
                        .to_string(),
                ),
                correct_chunk_ids: vec![
                    real_chunk_id,
                    real_doc_id.clone(),
                    "unmapped-chunk-99".to_string(),
                ],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.31),
                agent_id: None,
                note: None,
            },
        )
        .unwrap();

        // Log Thai + English miss with no expected_answer (keywords fall back to query).
        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::LowConfidenceMiss,
                query: "สถาปัตยกรรม GraphRAG ค้นหา เอนทิตี Hybrid".to_string(),
                namespace: Some("default".to_string()),
                expected_answer: None,
                correct_chunk_ids: vec!["thai-chunk-raw-1".to_string()],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.14),
                agent_id: Some("thai-agent".to_string()),
                note: Some("thai low confidence".to_string()),
            },
        )
        .unwrap();

        // Log feedback in another namespace to verify namespace filtering.
        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::PositiveSignal,
                query: "Isolated namespace QuantumVault feedback".to_string(),
                namespace: Some("other_ns".to_string()),
                expected_answer: Some("QuantumVault stores isolated workspace policies.".to_string()),
                correct_chunk_ids: vec!["other-chunk-1".to_string()],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.95),
                agent_id: None,
                note: None,
            },
        )
        .unwrap();

        let default_cases = generate_feedback_eval_cases(&paths, Some("default"), 10).unwrap();
        assert_eq!(default_cases.len(), 2);

        let en_case = default_cases
            .iter()
            .find(|c| c.query.to_lowercase().contains("panyaforge"))
            .expect("expected English feedback eval case");
        assert_eq!(
            en_case.expected_doc_ids,
            vec![real_doc_id, "unmapped-chunk-99".to_string()]
        );
        assert_eq!(
            en_case.reference_answer.as_deref(),
            Some(
                "PanyaForge Hybrid RAG fuses BM25 lexical search with dense vectors via Reciprocal Rank Fusion."
            )
        );
        assert!(en_case.candidate_answer.is_none());
        assert!(!en_case.expected_keywords.is_empty());
        assert!(en_case.expected_keywords.len() <= MAX_SELF_EVAL_KEYWORDS);
        assert!(en_case
            .expected_keywords
            .iter()
            .any(|kw| kw == "panyaforge" || kw == "reciprocal" || kw == "lexical"));

        let th_case = default_cases
            .iter()
            .find(|c| c.query.contains("GraphRAG"))
            .expect("expected Thai+English feedback eval case");
        assert_eq!(
            th_case.expected_doc_ids,
            vec!["thai-chunk-raw-1".to_string()]
        );
        assert!(th_case.reference_answer.is_none());
        assert!(th_case.candidate_answer.is_none());
        assert!(!th_case.expected_keywords.is_empty());
        assert!(th_case.expected_keywords.len() <= MAX_SELF_EVAL_KEYWORDS);
        assert!(th_case
            .expected_keywords
            .iter()
            .any(|kw| kw.chars().any(is_thai_char)));
        assert!(th_case
            .expected_keywords
            .iter()
            .any(|kw| kw == "graphrag" || kw == "hybrid"));

        // Unrestricted namespace returns all 3 unique queries across namespaces.
        let all_cases = generate_feedback_eval_cases(&paths, None, 10).unwrap();
        assert_eq!(all_cases.len(), 3);

        // Respects max_cases bound.
        let capped = generate_feedback_eval_cases(&paths, None, 1).unwrap();
        assert_eq!(capped.len(), 1);
    }

    #[test]
    fn test_compare_all_seven_modes_summary_empty_and_bilingual_store() {
        use crate::bridge::flywheel::{log_retrieval_feedback, FeedbackKind, LogFeedbackRequest};

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let expected_modes = HashSet::from([
            "bm25",
            "vector",
            "hybrid",
            "graph_local",
            "graph_global",
            "graph_hybrid",
            "agentic_maxsim",
        ]);
        let metric_fields = [
            "recall_at_k",
            "mrr",
            "ndcg_at_k",
            "faithfulness",
            "answer_relevance",
            "citation_accuracy",
            "overall_score",
        ];

        // Empty store returns case_count == 0 and all 7 modes with finite 0.0 metrics.
        let empty = compare_all_seven_modes_summary(&paths, 8).unwrap();
        assert_eq!(empty["case_count"].as_u64(), Some(0));
        let empty_modes = empty["modes"].as_array().expect("modes should be an array");
        assert_eq!(empty_modes.len(), 7);
        assert_eq!(
            empty["best_mode"].as_str(),
            empty_modes[0]["mode"].as_str()
        );
        let mut seen_empty = HashSet::new();
        for entry in empty_modes {
            let mode_name = entry["mode"].as_str().expect("mode must be string");
            seen_empty.insert(mode_name);
            for field in metric_fields {
                let val = entry[field].as_f64().unwrap_or_else(|| {
                    panic!("missing numeric field {field} for empty mode {mode_name}")
                });
                assert!(val.is_finite(), "empty {mode_name}.{field} must be finite");
                assert_eq!(val, 0.0, "empty {mode_name}.{field} must be 0.0");
            }
        }
        assert_eq!(seen_empty, expected_modes);

        // Populate bilingual (English + Thai) store.
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("hybrid_rag.md"),
            "# Hybrid RAG Engine\n\nPanyaForge combines Okapi BM25F lexical search with dense vector embeddings using Reciprocal Rank Fusion and ColBERT MaxSim reranking.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("graphrag.md"),
            "# GraphRAG Communities\n\nPanyaForge extracts entities and relations into a Knowledge Graph with community summaries for local, global, and hybrid multi-hop synthesis.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("thai_finetune.md"),
            "# คู่มือปรับจูนโมเดลภาษาไทย\n\nPanyaForge รองรับการปรับจูนโมเดลภาษาไทยด้วย LoRA บน Apple Silicon MLX และให้บริการผ่าน vLLM อย่างเสถียร\n",
        )
        .unwrap();
        crate::brain::ingest::ingest_single_path(&paths, &notes_dir, "default", false).unwrap();

        let base_self_cases = generate_self_eval_cases(&paths, 12).unwrap();
        assert!(base_self_cases.len() >= 3);

        let chunks = load_chunks(&paths).unwrap();
        let thai_chunk = chunks
            .iter()
            .find(|c| c.text.contains("Apple Silicon MLX"))
            .expect("ingested Thai chunk");

        // Log one unique bilingual feedback case and one duplicate of a self-eval query.
        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::UserCorrection,
                query: "วิธีใช้งาน PanyaForge ปรับจูนโมเดลภาษาไทย LoRA MLX".to_string(),
                namespace: Some("default".to_string()),
                expected_answer: Some(
                    "PanyaForge รองรับการปรับจูนโมเดลภาษาไทยด้วย LoRA บน Apple Silicon MLX"
                        .to_string(),
                ),
                correct_chunk_ids: vec![thai_chunk.id.clone()],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.42),
                agent_id: Some("eval-seven-mode-test".to_string()),
                note: Some("bilingual feedback case".to_string()),
            },
        )
        .unwrap();
        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::WrongCitation,
                query: base_self_cases[0].query.to_uppercase(),
                namespace: Some("default".to_string()),
                expected_answer: None,
                correct_chunk_ids: vec![thai_chunk.id.clone()],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.35),
                agent_id: None,
                note: Some("duplicate query should be deduplicated".to_string()),
            },
        )
        .unwrap();

        let summary = compare_all_seven_modes_summary(&paths, 12).unwrap();
        assert_eq!(
            summary["case_count"].as_u64(),
            Some((base_self_cases.len() + 1) as u64)
        );

        let modes = summary["modes"]
            .as_array()
            .expect("modes should be an array");
        assert_eq!(modes.len(), 7);

        let best_mode = summary["best_mode"]
            .as_str()
            .expect("best_mode should be a string");
        assert_eq!(modes[0]["mode"].as_str(), Some(best_mode));
        assert!(expected_modes.contains(best_mode));

        let mut seen_modes = HashSet::new();
        for entry in modes {
            let mode_name = entry["mode"].as_str().expect("mode must be string");
            seen_modes.insert(mode_name);
            for field in metric_fields {
                let val = entry[field].as_f64().unwrap_or_else(|| {
                    panic!("missing numeric field {field} for mode {mode_name}")
                });
                assert!(val.is_finite(), "{mode_name}.{field} must be finite");
                assert!(
                    (0.0..=1.0).contains(&val),
                    "{mode_name}.{field} ({val}) must be in [0.0, 1.0]"
                );
            }
            let expected_overall = clamp_unit(
                (entry["recall_at_k"].as_f64().unwrap()
                    + entry["mrr"].as_f64().unwrap()
                    + entry["ndcg_at_k"].as_f64().unwrap()
                    + entry["faithfulness"].as_f64().unwrap()
                    + entry["answer_relevance"].as_f64().unwrap()
                    + entry["citation_accuracy"].as_f64().unwrap())
                    / 6.0,
            );
            assert!(
                (entry["overall_score"].as_f64().unwrap() - expected_overall).abs() < 1e-9,
                "overall_score formula mismatch for {mode_name}"
            );
        }
        assert_eq!(seen_modes, expected_modes);

        for pair in modes.windows(2) {
            let a = pair[0]["overall_score"].as_f64().unwrap();
            let b = pair[1]["overall_score"].as_f64().unwrap();
            assert!(a >= b, "modes must be ranked descending: {a} < {b}");
        }
        assert!(
            modes[0]["overall_score"].as_f64().unwrap() > 0.0,
            "expected positive best overall_score on populated bilingual store"
        );

        // max_cases == 0 clamps to 1.
        let clamped_min = compare_all_seven_modes_summary(&paths, 0).unwrap();
        assert_eq!(clamped_min["case_count"].as_u64(), Some(1));
        assert_eq!(clamped_min["modes"].as_array().unwrap().len(), 7);
    }

    #[test]
    fn test_score_candidate_answer_groundedness_faithful_vs_misattributed() {
        let hits = [
            make_hit(
                1,
                make_chunk(
                    "doc-rust",
                    "Rust Memory Safety",
                    "Rust enforces memory safety at compile time through ownership rules, borrowing checks, and strict lifetimes without requiring a garbage collector.",
                    0,
                ),
            ),
            make_hit(
                2,
                make_chunk(
                    "doc-sqlite",
                    "SQLite WAL Storage",
                    "SQLite write-ahead logging stores database mutations sequentially in a separate WAL file so concurrent readers never block writers.",
                    0,
                ),
            ),
        ];

        let faithful_answer = "Rust enforces memory safety at compile time through ownership rules, borrowing checks, and strict lifetimes without requiring a garbage collector [1]. SQLite write-ahead logging stores database mutations sequentially in a separate WAL file so concurrent readers never block writers [2].";
        let misattributed_answer = "Rust enforces memory safety at compile time through ownership rules, borrowing checks, and strict lifetimes without requiring a garbage collector [2]. SQLite write-ahead logging stores database mutations sequentially in a separate WAL file so concurrent readers never block writers [1].";
        let ungrounded_answer =
            "Quantum dinosaurs launch volcanic satellites toward Neptune every Tuesday afternoon [9].";

        let (faithful_grounded, faithful_citation) =
            score_candidate_answer_groundedness(faithful_answer, &hits);
        let (misattributed_grounded, misattributed_citation) =
            score_candidate_answer_groundedness(misattributed_answer, &hits);
        let (ungrounded_grounded, ungrounded_citation) =
            score_candidate_answer_groundedness(ungrounded_answer, &hits);
        let (empty_grounded, empty_citation) = score_candidate_answer_groundedness("", &[]);

        for score in [
            faithful_grounded,
            faithful_citation,
            misattributed_grounded,
            misattributed_citation,
            ungrounded_grounded,
            ungrounded_citation,
            empty_grounded,
            empty_citation,
        ] {
            assert!(score.is_finite(), "score must be finite, got {score}");
            assert!(
                (0.0..=1.0).contains(&score),
                "score must be in [0.0, 1.0], got {score}"
            );
        }

        assert!(
            faithful_grounded > 0.7,
            "expected faithful groundedness > 0.7, got {faithful_grounded}"
        );
        assert!(
            faithful_citation > 0.7,
            "expected faithful citation precision > 0.7, got {faithful_citation}"
        );
        assert!(
            faithful_citation > misattributed_citation,
            "expected faithful citation precision ({faithful_citation}) > misattributed ({misattributed_citation})"
        );
        assert!(
            faithful_grounded >= misattributed_grounded,
            "expected faithful groundedness ({faithful_grounded}) >= misattributed ({misattributed_grounded})"
        );
        assert!(
            faithful_grounded > ungrounded_grounded,
            "expected faithful groundedness ({faithful_grounded}) > ungrounded ({ungrounded_grounded})"
        );
        assert!(
            faithful_citation > ungrounded_citation,
            "expected faithful citation precision ({faithful_citation}) > ungrounded ({ungrounded_citation})"
        );
    }

    #[test]
    fn test_evaluate_mode_by_name_scoped_hippo_v2_and_enhanced() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let alpha_dir = dir.path().join("alpha_notes");
        let beta_dir = dir.path().join("beta_notes");
        fs::create_dir_all(&alpha_dir).unwrap();
        fs::create_dir_all(&beta_dir).unwrap();

        fs::write(
            alpha_dir.join("alpha_meridian.md"),
            "# Alpha Meridian Architecture\n\nMeridianCore uses QuantumLattice to route multi-hop passages inside the alpha workspace.\n",
        )
        .unwrap();
        fs::write(
            beta_dir.join("beta_cobalt.md"),
            "# Beta Cobalt Vault\n\nCobaltLedger protects VelvetCipher inside the isolated beta workspace.\n",
        )
        .unwrap();

        crate::brain::ingest::ingest_single_path(&paths, &alpha_dir, "alpha", false).unwrap();
        crate::brain::ingest::ingest_single_path(&paths, &beta_dir, "beta", false).unwrap();

        let all_chunks = load_chunks(&paths).unwrap();
        let alpha_doc_id = all_chunks
            .iter()
            .find(|c| c.namespace == "alpha")
            .expect("alpha chunk ingested")
            .doc_id
            .clone();
        let beta_doc_id = all_chunks
            .iter()
            .find(|c| c.namespace == "beta")
            .expect("beta chunk ingested")
            .doc_id
            .clone();

        let cases = [
            RagEvalCase {
                query: "MeridianCore QuantumLattice multi-hop passages".to_string(),
                expected_doc_ids: vec![alpha_doc_id],
                expected_keywords: vec!["meridiancore".to_string(), "quantumlattice".to_string()],
                reference_answer: Some(
                    "MeridianCore uses QuantumLattice to route multi-hop passages.".to_string(),
                ),
                candidate_answer: None,
            },
            RagEvalCase {
                query: "CobaltLedger VelvetCipher isolated beta".to_string(),
                expected_doc_ids: vec![beta_doc_id],
                expected_keywords: vec!["cobaltledger".to_string(), "velvetcipher".to_string()],
                reference_answer: Some("CobaltLedger protects VelvetCipher.".to_string()),
                candidate_answer: None,
            },
        ];

        let alpha_scopes = ["alpha".to_string()];
        let empty_scopes: [String; 0] = [];
        let hippo_graph_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        assert!(!hippo_graph_path.exists());
        let graph_entries_before = fs::read_dir(&paths.graph).unwrap().count();

        for mode_name in [
            "hippo_v2",
            "hippo_enhanced",
            "hippo_conductance",
            "hippo_multires",
            "hippo_plasticity",
            "hippo_wave2",
        ] {
            let scoped = evaluate_mode_by_name_scoped(
                &paths,
                &cases,
                mode_name,
                5,
                Some(alpha_scopes.as_slice()),
            )
            .unwrap();
            assert_eq!(scoped.top_k, 5);
            assert_eq!(scoped.total_cases, 2);
            assert_eq!(scoped.cases.len(), 2);
            assert_finite_unit_metrics(&scoped);
            assert!(
                scoped.cases[0].recall_at_k > 0.0,
                "{mode_name} should retrieve alpha doc in alpha scope"
            );
            assert!(scoped.cases[0].mrr > 0.0);
            assert_eq!(
                scoped.cases[1].recall_at_k, 0.0,
                "{mode_name} must not leak beta doc into alpha scope"
            );
            assert_eq!(scoped.cases[1].precision_at_k, 0.0);
            assert_eq!(scoped.cases[1].mrr, 0.0);

            let denied = evaluate_mode_by_name_scoped(
                &paths,
                &cases,
                mode_name,
                5,
                Some(empty_scopes.as_slice()),
            )
            .unwrap();
            assert_finite_unit_metrics(&denied);
            assert_eq!(denied.mean_recall_at_k, 0.0);
            assert_eq!(denied.mean_mrr, 0.0);
        }

        // Scoped evaluation must perform zero disk writes for graph or eval artifacts.
        assert!(!hippo_graph_path.exists());
        assert_eq!(
            fs::read_dir(&paths.graph).unwrap().count(),
            graph_entries_before
        );
        assert!(!paths.evals.join(LATEST_RAG_EVAL_FILE).exists());
        assert!(evaluate_mode_by_name_scoped(&paths, &cases, "unknown_mode", 5, None).is_err());
    }

    #[test]
    fn test_phase47_run_hippo_ablation_matrix_scoped_zero_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let alpha_dir = dir.path().join("alpha_notes");
        let beta_dir = dir.path().join("beta_notes");
        fs::create_dir_all(&alpha_dir).unwrap();
        fs::create_dir_all(&beta_dir).unwrap();

        fs::write(
            alpha_dir.join("alpha_meridian.md"),
            "# Alpha Meridian Architecture\n\nMeridianCore uses QuantumLattice to route multi-hop passages inside the alpha workspace.\n",
        )
        .unwrap();
        fs::write(
            beta_dir.join("beta_cobalt.md"),
            "# Beta Cobalt Vault\n\nCobaltLedger protects VelvetCipher inside the isolated beta workspace.\n",
        )
        .unwrap();

        crate::brain::ingest::ingest_single_path(&paths, &alpha_dir, "alpha", false).unwrap();
        crate::brain::ingest::ingest_single_path(&paths, &beta_dir, "beta", false).unwrap();

        let all_chunks = load_chunks(&paths).unwrap();
        let alpha_doc_id = all_chunks
            .iter()
            .find(|c| c.namespace == "alpha")
            .expect("alpha chunk ingested")
            .doc_id
            .clone();
        let beta_doc_id = all_chunks
            .iter()
            .find(|c| c.namespace == "beta")
            .expect("beta chunk ingested")
            .doc_id
            .clone();

        let cases = [
            RagEvalCase {
                query: "MeridianCore QuantumLattice multi-hop passages".to_string(),
                expected_doc_ids: vec![alpha_doc_id],
                expected_keywords: vec!["meridiancore".to_string(), "quantumlattice".to_string()],
                reference_answer: Some(
                    "MeridianCore uses QuantumLattice to route multi-hop passages.".to_string(),
                ),
                candidate_answer: None,
            },
            RagEvalCase {
                query: "CobaltLedger VelvetCipher isolated beta".to_string(),
                expected_doc_ids: vec![beta_doc_id],
                expected_keywords: vec!["cobaltledger".to_string(), "velvetcipher".to_string()],
                reference_answer: Some("CobaltLedger protects VelvetCipher.".to_string()),
                candidate_answer: None,
            },
        ];

        let hippo_graph_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        assert!(!hippo_graph_path.exists());
        let graph_entries_before = fs::read_dir(&paths.graph).unwrap().count();
        let evals_entries_before = fs::read_dir(&paths.evals).unwrap().count();

        // Empty allowlist must fail closed via narrow_scopes(None, Some(&[])).
        assert!(run_hippo_ablation_matrix_scoped(&paths, &cases, 5, Some(&[])).is_err());

        let alpha_scopes = ["alpha".to_string()];
        let matrix =
            run_hippo_ablation_matrix_scoped(&paths, &cases, 5, Some(alpha_scopes.as_slice()))
                .unwrap();

        let mode_names: Vec<&str> = matrix.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            mode_names,
            [
                "hippo_v2",
                "hippo_conductance",
                "hippo_multires",
                "hippo_wave2",
            ]
        );

        for (mode_name, report) in &matrix {
            assert_eq!(report.top_k, 5);
            assert_eq!(report.total_cases, 2);
            assert_eq!(report.cases.len(), 2);
            assert_finite_unit_metrics(report);
            assert!(
                report.cases[0].recall_at_k > 0.0,
                "{mode_name} should retrieve alpha doc in alpha scope"
            );
            assert!(
                report.cases[0].mrr > 0.0,
                "{mode_name} should rank alpha doc with positive MRR"
            );
            assert_eq!(
                report.cases[1].recall_at_k, 0.0,
                "{mode_name} must not leak beta doc into alpha scope"
            );
            assert_eq!(report.cases[1].precision_at_k, 0.0);
            assert_eq!(report.cases[1].mrr, 0.0);
        }

        // Ablation matrix must perform zero disk writes for graph or eval artifacts.
        assert!(!hippo_graph_path.exists());
        assert_eq!(
            fs::read_dir(&paths.graph).unwrap().count(),
            graph_entries_before
        );
        assert_eq!(
            fs::read_dir(&paths.evals).unwrap().count(),
            evals_entries_before
        );
        assert!(!paths.evals.join(LATEST_RAG_EVAL_FILE).exists());
        assert!(!rag_eval_history_path(&paths).exists());
    }
}
