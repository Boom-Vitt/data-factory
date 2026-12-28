//! Persistent Directed Multi-Graph Store & Graph Algorithms for PanyaForge GraphRAG.
//!
//! Stores canonicalized entities, weighted directed edges, claims, and communities in
//! `<store>/graph/graph.json`, and provides PageRank, Personalized PageRank (HippoRAG-style),
//! entity resolution, k-hop subgraph extraction, undirected shortest-path explanation (EN/TH),
//! and Mermaid / GraphML 1.0 exporters.

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, TAU};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::PathBuf;

use crate::brain::types::{
    BrainChunk, BrainDocument, EntityType, GraphClaim, GraphCommunity, GraphEdge, GraphEntity,
    GraphPathResult, KnowledgeGraphSnapshot,
};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::graphrag::extractor::{
    canonicalize_entity_key, extract_from_document_and_chunks, extract_query_entities,
};

const GRAPH_SCHEMA_VERSION: u32 = 1;
const MAX_EDGE_EVIDENCE: usize = 5;
const MAX_EVIDENCE_CHARS: usize = 240;
const MAX_DESCRIPTION_CHARS: usize = 300;
const PPR_REVERSE_WEIGHT_FACTOR: f64 = 0.5;
const MAX_TRAVERSAL_HOPS: usize = 6;
const MAX_PAGERANK_ITERATIONS: usize = 200;
const MIN_SAFE_EDGE_WEIGHT: f64 = 1.0e-9;
const MAX_SAFE_EDGE_WEIGHT: f64 = 1.0e9;
const UI_GRAPH_MIN_NODES: usize = 1;
const UI_GRAPH_MAX_NODES: usize = 400;
const UI_LAYOUT_MIN_COORD: f64 = 0.06;
const UI_LAYOUT_MAX_COORD: f64 = 0.94;
const UI_LAYOUT_CENTER: f64 = 0.5;
const UI_LAYOUT_BOUND_RADIUS: f64 = 0.43;
const UI_CLUSTER_MARGIN_FACTOR: f64 = 0.84;
const UI_SINGLE_RING_MAX_CLUSTERS: usize = 12;

/// Path to the persisted knowledge graph JSON snapshot (`<graph>/graph.json`).
pub fn graph_file_path(paths: &StorePaths) -> PathBuf {
    paths.graph.join("graph.json")
}

pub(crate) fn is_untrusted_skill_tags(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        let low = t.trim().to_ascii_lowercase();
        low == "skill_level:lv0_quarantined"
            || low == "skill_status:quarantined"
            || low == "skill_level:lv1_draft"
    })
}

pub(crate) fn is_quarantined_skill_tags(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        let low = t.trim().to_ascii_lowercase();
        low == "skill_level:lv0_quarantined" || low == "skill_status:quarantined"
    })
}

pub(crate) fn is_skipped_skill_doc(doc: &BrainDocument) -> bool {
    (doc.source.starts_with("skill:") || doc.id.starts_with("skilldoc:"))
        && is_untrusted_skill_tags(&doc.tags)
}

pub(crate) fn is_skipped_skill_chunk(chunk: &BrainChunk) -> bool {
    (chunk.source.starts_with("skill:") || chunk.doc_id.starts_with("skilldoc:"))
        && is_untrusted_skill_tags(&chunk.tags)
}

pub(crate) fn is_trusted_skill_doc(doc: &BrainDocument) -> bool {
    doc.source.starts_with("skill:")
        && doc.tags.iter().any(|t| {
            let low = t.trim().to_ascii_lowercase();
            low == "skill_level:lv2_trusted" || low == "skill_level:lv3_verified"
        })
        && !is_untrusted_skill_tags(&doc.tags)
}

pub(crate) fn augment_trusted_skill_extraction(
    doc: &BrainDocument,
    output: &mut crate::graphrag::extractor::ExtractionOutput,
) {
    if !is_trusted_skill_doc(doc) {
        return;
    }
    let skill_key = doc.source.trim().to_ascii_lowercase();
    if skill_key.is_empty() {
        return;
    }
    let display_name = {
        let t = doc.title.trim();
        if t.is_empty() {
            skill_key.clone()
        } else {
            t.to_string()
        }
    };
    let mut existing_keys: Vec<String> = Vec::new();
    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut has_skill_entity = false;
    for ent in &output.entities {
        let key = if ent.canonical_key.trim().is_empty() {
            canonicalize_entity_key(&ent.name)
        } else {
            ent.canonical_key.trim().to_string()
        };
        if key.eq_ignore_ascii_case(&skill_key) {
            has_skill_entity = true;
            continue;
        }
        if !key.is_empty() && seen_keys.insert(key.clone()) {
            existing_keys.push(key);
        }
    }
    if !has_skill_entity {
        output
            .entities
            .push(crate::graphrag::extractor::ExtractedEntity {
                name: display_name,
                canonical_key: skill_key.clone(),
                entity_type: EntityType::Concept,
                alias: None,
                description: truncate_chars(doc.content.trim(), MAX_DESCRIPTION_CHARS),
            });
    }
    for target_key in existing_keys.into_iter().take(16) {
        output
            .edges
            .push(crate::graphrag::extractor::ExtractedEdge {
                source_key: skill_key.clone(),
                target_key,
                relation: "USES".to_string(),
                weight: 1.5,
                evidence: doc.title.clone(),
            });
    }
}

/// Build a canonical, deterministic `KnowledgeGraphSnapshot` from documents and their chunks.
///
/// Groups chunks by `doc_id`, runs `extract_from_document_and_chunks` per document, merges
/// entities by `canonical_key` (keeping highest-specificity `EntityType`), merges edges by
/// `(source_id, target_id, relation)` with capped evidence (max 5 excerpts), computes node
/// degrees, and runs weighted PageRank (`iterations = 20`, `damping = 0.85`).
pub fn build_graph_snapshot(
    docs: &[BrainDocument],
    chunks: &[BrainChunk],
) -> KnowledgeGraphSnapshot {
    let mut chunks_by_doc: HashMap<&str, Vec<&BrainChunk>> = HashMap::new();
    for chunk in chunks {
        chunks_by_doc
            .entry(chunk.doc_id.as_str())
            .or_default()
            .push(chunk);
    }
    for doc_chunks in chunks_by_doc.values_mut() {
        doc_chunks.sort_by(|a, b| {
            a.chunk_index
                .cmp(&b.chunk_index)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    let mut sorted_docs: Vec<&BrainDocument> =
        docs.iter().filter(|d| !is_skipped_skill_doc(d)).collect();
    sorted_docs.sort_by(|a, b| {
        a.id.cmp(&b.id)
            .then_with(|| a.updated_at.cmp(&b.updated_at))
    });

    let mut entity_accs: BTreeMap<String, EntityAccumulator> = BTreeMap::new();
    let mut pending_extractions = Vec::with_capacity(sorted_docs.len());

    // Pass 1: Extract per document and merge entities into canonical table.
    for doc in sorted_docs {
        let doc_chunks: Vec<&BrainChunk> = chunks_by_doc
            .get(doc.id.as_str())
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|c| !is_skipped_skill_chunk(c))
            .collect();
        let mut output = extract_from_document_and_chunks(doc, &doc_chunks);
        augment_trusted_skill_extraction(doc, &mut output);

        let (doc_first_ts, doc_last_ts) = doc_timestamp_bounds(doc, &doc_chunks);
        let chunk_lowers: Vec<(&str, String)> = doc_chunks
            .iter()
            .map(|c| (c.id.as_str(), c.text.to_lowercase()))
            .collect();

        for ent in output.entities {
            let raw_key = if ent.canonical_key.trim().is_empty() {
                canonicalize_entity_key(&ent.name)
            } else {
                ent.canonical_key.trim().to_string()
            };
            if raw_key.is_empty() {
                continue;
            }
            let display_name = {
                let trimmed = ent.name.trim();
                if trimmed.is_empty() {
                    raw_key.clone()
                } else {
                    trimmed.to_string()
                }
            };

            let acc = entity_accs
                .entry(raw_key.clone())
                .or_insert_with(|| EntityAccumulator::new(raw_key.clone(), display_name.clone(), ent.entity_type));

            acc.mention_count += 1;
            acc.merge_display_name(&display_name);
            acc.merge_entity_type(ent.entity_type);
            if let Some(alias) = ent.alias {
                acc.add_alias(&alias);
            }
            acc.merge_description(&ent.description);
            if !doc.namespace.trim().is_empty() {
                acc.namespaces.insert(doc.namespace.trim().to_string());
            }
            acc.source_doc_ids.insert(doc.id.clone());

            let name_lower = display_name.to_lowercase();
            let key_lower = raw_key.to_lowercase();
            let mut matched_any_chunk = false;
            for (chunk_id, text_lower) in &chunk_lowers {
                if text_lower.contains(name_lower.as_str())
                    || text_lower.contains(key_lower.as_str())
                {
                    acc.source_chunk_ids.insert((*chunk_id).to_string());
                    matched_any_chunk = true;
                }
            }
            if !matched_any_chunk {
                if let Some(first_chunk) = doc_chunks.first() {
                    acc.source_chunk_ids.insert(first_chunk.id.clone());
                }
            }
            for chunk in &doc_chunks {
                if !chunk.namespace.trim().is_empty()
                    && acc.source_chunk_ids.contains(&chunk.id)
                {
                    acc.namespaces.insert(chunk.namespace.trim().to_string());
                }
            }

            acc.update_timestamps(&doc_first_ts, &doc_last_ts);
        }

        pending_extractions.push((
            doc_first_ts,
            doc_last_ts,
            chunk_lowers,
            output.edges,
            output.claims,
        ));
    }

    // Build canonical_key -> entity_id lookup.
    let key_to_id: HashMap<String, String> = entity_accs
        .iter()
        .map(|(key, acc)| (key.clone(), acc.id.clone()))
        .collect();

    // Pass 2: Merge edges by (source_id, target_id, relation) and deduplicate claims.
    let mut edge_accs: BTreeMap<(String, String, String), EdgeAccumulator> = BTreeMap::new();
    let mut claims_by_key: BTreeMap<(String, String, String, String), GraphClaim> = BTreeMap::new();

    for (doc_first_ts, doc_last_ts, chunk_lowers, edges, claims) in pending_extractions {
        for edge in edges {
            let Some(source_id) = resolve_key_to_entity_id(&edge.source_key, &key_to_id) else {
                continue;
            };
            let Some(target_id) = resolve_key_to_entity_id(&edge.target_key, &key_to_id) else {
                continue;
            };
            if source_id == target_id {
                continue;
            }
            let relation = {
                let r = edge.relation.trim();
                if r.is_empty() {
                    "related_to".to_string()
                } else {
                    r.to_string()
                }
            };
            let weight = sanitize_edge_weight(edge.weight);

            let triple = (source_id.clone(), target_id.clone(), relation.clone());
            let acc = edge_accs
                .entry(triple)
                .or_insert_with(|| EdgeAccumulator::new(source_id, target_id, relation));

            acc.weight += weight;
            let evidence_clean = edge.evidence.trim();
            if !evidence_clean.is_empty() {
                let excerpt = truncate_chars(evidence_clean, MAX_EVIDENCE_CHARS);
                if acc.evidence.len() < MAX_EDGE_EVIDENCE && !acc.evidence.contains(&excerpt) {
                    acc.evidence.push(excerpt);
                }
                let ev_probe = truncate_chars(evidence_clean, 48).to_lowercase();
                let mut matched_chunk = false;
                if !ev_probe.is_empty() {
                    for (chunk_id, text_lower) in &chunk_lowers {
                        if text_lower.contains(ev_probe.as_str()) {
                            acc.source_chunk_ids.insert((*chunk_id).to_string());
                            matched_chunk = true;
                        }
                    }
                }
                if !matched_chunk {
                    if let Some((first_chunk_id, _)) = chunk_lowers.first() {
                        acc.source_chunk_ids.insert((*first_chunk_id).to_string());
                    }
                }
            } else if let Some((first_chunk_id, _)) = chunk_lowers.first() {
                acc.source_chunk_ids.insert((*first_chunk_id).to_string());
            }

            acc.update_timestamps(&doc_first_ts, &doc_last_ts);
        }

        for mut claim in claims {
            if let Some(resolved_id) = resolve_key_to_entity_id(&claim.subject_id, &key_to_id) {
                claim.subject_id = resolved_id;
            }
            if !claim.confidence.is_finite() {
                claim.confidence = 0.5;
            }
            let dedup_key = (
                claim.subject_id.clone(),
                claim.predicate.clone(),
                claim.object_text.clone(),
                claim.source_chunk_id.clone(),
            );
            match claims_by_key.get_mut(&dedup_key) {
                Some(existing) => {
                    if claim.confidence > existing.confidence {
                        existing.confidence = claim.confidence;
                    }
                    if !claim.timestamp.is_empty()
                        && (existing.timestamp.is_empty() || claim.timestamp > existing.timestamp)
                    {
                        existing.timestamp = claim.timestamp;
                    }
                }
                None => {
                    claims_by_key.insert(dedup_key, claim);
                }
            }
        }
    }

    // Finalize edges and compute node degrees (in-degree + out-degree).
    let mut degrees: HashMap<String, usize> = HashMap::new();
    let mut edges: Vec<GraphEdge> = edge_accs
        .into_values()
        .map(|acc| {
            *degrees.entry(acc.source_id.clone()).or_insert(0) += 1;
            *degrees.entry(acc.target_id.clone()).or_insert(0) += 1;
            acc.into_edge()
        })
        .collect();
    edges.sort_by(cmp_edges_deterministic);

    let entities: Vec<GraphEntity> = entity_accs
        .into_values()
        .map(|acc| {
            let deg = degrees.get(&acc.id).copied().unwrap_or(0);
            acc.into_entity(deg)
        })
        .collect();

    let mut claims: Vec<GraphClaim> = claims_by_key.into_values().collect();
    claims.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.subject_id.cmp(&b.subject_id))
    });

    let mut snapshot = KnowledgeGraphSnapshot {
        version: GRAPH_SCHEMA_VERSION,
        built_at: Utc::now().to_rfc3339(),
        entities,
        edges,
        claims,
        communities: Vec::new(),
    };

    compute_pagerank(&mut snapshot, 20, 0.85);
    snapshot.entities.sort_by(cmp_entities_by_rank);
    snapshot
}

/// Atomically persist the knowledge graph snapshot to `<graph>/graph.json`.
pub fn save_graph(paths: &StorePaths, snapshot: &KnowledgeGraphSnapshot) -> Result<()> {
    let path = graph_file_path(paths);
    let bytes = serde_json::to_vec_pretty(snapshot)
        .context("failed to serialize knowledge graph snapshot")?;
    atomic_write(&path, &bytes)
        .with_context(|| format!("failed to persist knowledge graph to {}", path.display()))
}

/// Load the persisted knowledge graph snapshot from `<graph>/graph.json`, if present.
pub fn load_graph(paths: &StorePaths) -> Result<Option<KnowledgeGraphSnapshot>> {
    let path = graph_file_path(paths);
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to read knowledge graph from {}", path.display()))
        }
    };
    let snapshot: KnowledgeGraphSnapshot = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse knowledge graph from {}", path.display()))?;
    Ok(Some(snapshot))
}

/// Compute weighted directed PageRank in place on `snapshot.entities`.
///
/// Redistributes dangling-node mass uniformly so total rank sums to `1.0`.
pub fn compute_pagerank(snapshot: &mut KnowledgeGraphSnapshot, iterations: usize, damping: f64) {
    let n = snapshot.entities.len();
    if n == 0 {
        return;
    }

    let max_iters = iterations.min(MAX_PAGERANK_ITERATIONS);
    let d = if damping.is_finite() {
        damping.clamp(0.0, 1.0)
    } else {
        0.85
    };
    let n_f64 = n as f64;

    let id_to_idx: HashMap<&str, usize> = snapshot
        .entities
        .iter()
        .enumerate()
        .map(|(idx, e)| (e.id.as_str(), idx))
        .collect();

    let mut out_links: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut out_weight_sum: Vec<f64> = vec![0.0; n];

    for edge in &snapshot.edges {
        let (Some(&u), Some(&v)) = (
            id_to_idx.get(edge.source_id.as_str()),
            id_to_idx.get(edge.target_id.as_str()),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        let w = sanitize_edge_weight(edge.weight);
        out_links[u].push((v, w));
        out_weight_sum[u] += w;
    }

    let mut ranks = vec![1.0 / n_f64; n];

    for _ in 0..max_iters {
        let dangling_sum: f64 = ranks
            .iter()
            .zip(out_weight_sum.iter())
            .filter(|(_, &w)| w <= 0.0)
            .map(|(&r, _)| r)
            .sum();
        let base = (1.0 - d) / n_f64 + d * dangling_sum / n_f64;
        let mut next = vec![base; n];

        for ((&rank, &w_sum), edges) in ranks
            .iter()
            .zip(out_weight_sum.iter())
            .zip(out_links.iter())
        {
            if w_sum > 0.0 && w_sum.is_finite() && rank > 0.0 {
                let share = d * rank / w_sum;
                for &(target_idx, weight) in edges {
                    next[target_idx] += share * weight;
                }
            }
        }
        let diff: f64 = ranks
            .iter()
            .zip(next.iter())
            .map(|(old, new)| (old - new).abs())
            .sum();
        ranks = next;
        if diff < 1e-12 {
            break;
        }
    }

    let total: f64 = ranks
        .iter()
        .copied()
        .filter(|&r| r.is_finite() && r > 0.0)
        .sum();
    if total > 0.0 && total.is_finite() {
        for r in &mut ranks {
            *r = if r.is_finite() && *r > 0.0 {
                *r / total
            } else {
                0.0
            };
        }
    } else {
        let uniform = 1.0 / n_f64;
        ranks.fill(uniform);
    }

    for (entity, rank) in snapshot.entities.iter_mut().zip(ranks) {
        entity.pagerank = rank;
    }
}

/// Compute Personalized PageRank (HippoRAG-style) biased toward `seed_ids`.
///
/// Traverses directed edges in both directions (forward weight `w`, reverse weight `0.5 * w`)
/// so sink entities can still diffuse relevance to their neighborhood while preserving directional
/// preference. Dangling mass teleports back to the seed distribution so disconnected components
/// receive `0.0`.
pub fn personalized_pagerank(
    snapshot: &KnowledgeGraphSnapshot,
    seed_ids: &[String],
    iterations: usize,
    damping: f64,
) -> HashMap<String, f64> {
    let n = snapshot.entities.len();
    if n == 0 || seed_ids.is_empty() {
        return HashMap::new();
    }

    let max_iters = iterations.min(MAX_PAGERANK_ITERATIONS);
    let d = if damping.is_finite() {
        damping.clamp(0.0, 1.0)
    } else {
        0.85
    };

    let (id_to_idx, key_to_idx) = build_entity_lookup(snapshot);
    let mut seed_indices: Vec<usize> = Vec::new();
    let mut seen_seeds: HashSet<usize> = HashSet::new();

    for raw_seed in seed_ids {
        let idx_opt = id_to_idx
            .get(raw_seed.as_str())
            .copied()
            .or_else(|| key_to_idx.get(raw_seed.as_str()).copied())
            .or_else(|| {
                let canon = canonicalize_entity_key(raw_seed);
                key_to_idx.get(canon.as_str()).copied()
            });
        if let Some(idx) = idx_opt {
            if seen_seeds.insert(idx) {
                seed_indices.push(idx);
            }
        }
    }

    if seed_indices.is_empty() {
        return HashMap::new();
    }

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut adj_weight_sum: Vec<f64> = vec![0.0; n];

    for edge in &snapshot.edges {
        let (Some(&u), Some(&v)) = (
            id_to_idx.get(edge.source_id.as_str()),
            id_to_idx.get(edge.target_id.as_str()),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        let w = sanitize_edge_weight(edge.weight);
        let rev_w = w * PPR_REVERSE_WEIGHT_FACTOR;
        adj[u].push((v, w));
        adj_weight_sum[u] += w;
        adj[v].push((u, rev_w));
        adj_weight_sum[v] += rev_w;
    }

    let seed_weight = 1.0 / seed_indices.len() as f64;
    let mut teleport = vec![0.0; n];
    for &idx in &seed_indices {
        teleport[idx] = seed_weight;
    }

    let mut ranks = teleport.clone();

    for _ in 0..max_iters {
        let dangling_sum: f64 = ranks
            .iter()
            .zip(adj_weight_sum.iter())
            .filter(|(_, &w)| w <= 0.0)
            .map(|(&r, _)| r)
            .sum();
        let teleport_scale = (1.0 - d) + d * dangling_sum;
        let mut next: Vec<f64> = teleport.iter().map(|&t| teleport_scale * t).collect();

        for ((&rank, &w_sum), neighbors) in ranks
            .iter()
            .zip(adj_weight_sum.iter())
            .zip(adj.iter())
        {
            if w_sum > 0.0 && w_sum.is_finite() && rank > 0.0 {
                let share = d * rank / w_sum;
                for &(neighbor_idx, weight) in neighbors {
                    next[neighbor_idx] += share * weight;
                }
            }
        }
        let diff: f64 = ranks
            .iter()
            .zip(next.iter())
            .map(|(old, new)| (old - new).abs())
            .sum();
        ranks = next;
        if diff < 1e-12 {
            break;
        }
    }

    let total: f64 = ranks
        .iter()
        .copied()
        .filter(|&r| r.is_finite() && r > 0.0)
        .sum();
    if total > 0.0 && total.is_finite() {
        for r in &mut ranks {
            *r = if r.is_finite() && *r > 0.0 {
                *r / total
            } else {
                0.0
            };
        }
    } else {
        ranks = teleport;
    }

    snapshot
        .entities
        .iter()
        .zip(ranks)
        .map(|(entity, score)| (entity.id.clone(), score))
        .collect()
}

const MAX_GRAPH_QUERY_CHARS: usize = 2_048;
const MAX_GRAPH_QUERY_TOKENS: usize = 64;

fn bound_query_prefix(query: &str, max_chars: usize) -> &str {
    match query.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &query[..byte_idx],
        None => query,
    }
}

/// Resolve a user query string to matching entity IDs ranked by match quality + PageRank.
///
/// Matches exact ID, exact canonical key, exact alias, extracted query entities, substrings,
/// and query tokens.
pub fn resolve_entity_ids(
    snapshot: &KnowledgeGraphSnapshot,
    query: &str,
    limit: usize,
) -> Vec<String> {
    let query_trimmed = bound_query_prefix(query.trim(), MAX_GRAPH_QUERY_CHARS);
    if limit == 0 || query_trimmed.is_empty() || snapshot.entities.is_empty() {
        return Vec::new();
    }

    let query_lower = query_trimmed.to_lowercase();
    let query_canon = canonicalize_entity_key(query_trimmed);
    let query_char_len = query_lower.chars().count();

    let extracted_raw = extract_query_entities(query_trimmed);
    let mut extracted_lowers: Vec<String> = Vec::new();
    let mut extracted_canons: Vec<String> = Vec::new();
    let mut seen_terms: HashSet<String> = HashSet::new();
    for term in extracted_raw.into_iter().take(MAX_GRAPH_QUERY_TOKENS) {
        let t_trim = term.trim();
        if t_trim.is_empty() {
            continue;
        }
        let lower = t_trim.to_lowercase();
        let canon = canonicalize_entity_key(t_trim);
        if seen_terms.insert(lower.clone()) {
            extracted_lowers.push(lower);
        }
        if !canon.is_empty() && seen_terms.insert(format!("c:{canon}")) {
            extracted_canons.push(canon);
        }
    }

    let mut query_tokens: Vec<String> = split_query_tokens(&query_lower);
    query_tokens.truncate(MAX_GRAPH_QUERY_TOKENS);

    // Precompute deduplicated Tier 5 token pairs once outside the entity loop (avoids O(E * T^2)).
    let mut tier5_candidates: Vec<(&str, String)> = Vec::new();
    let mut seen_t5: HashSet<&str> = HashSet::new();
    for t in &extracted_lowers {
        if t.chars().count() >= 2 && seen_t5.insert(t.as_str()) {
            tier5_candidates.push((t.as_str(), canonicalize_entity_key(t)));
            if tier5_candidates.len() >= MAX_GRAPH_QUERY_TOKENS {
                break;
            }
        }
    }
    if tier5_candidates.len() < MAX_GRAPH_QUERY_TOKENS {
        for t in &query_tokens {
            if seen_t5.insert(t.as_str()) {
                tier5_candidates.push((t.as_str(), canonicalize_entity_key(t)));
                if tier5_candidates.len() >= MAX_GRAPH_QUERY_TOKENS {
                    break;
                }
            }
        }
    }

    let mut scored: Vec<(&GraphEntity, f64)> = Vec::new();

    for entity in &snapshot.entities {
        let name_lower = entity.name.trim().to_lowercase();
        let canon = entity.canonical_key.as_str();
        let alias_pairs: Vec<(String, String)> = entity
            .aliases
            .iter()
            .filter_map(|a| {
                let t = a.trim();
                if t.is_empty() {
                    None
                } else {
                    Some((t.to_lowercase(), canonicalize_entity_key(t)))
                }
            })
            .collect();

        let mut match_score = 0.0_f64;

        // Tier 1: Exact ID, canonical key, or name match on the full query.
        if entity.id == query_trimmed
            || (!query_canon.is_empty() && canon == query_canon.as_str())
            || (!name_lower.is_empty() && name_lower == query_lower)
        {
            match_score = 100.0;
        }
        // Tier 2: Exact alias match on the full query.
        else if alias_pairs.iter().any(|(a_low, a_canon)| {
            a_low.as_str() == query_lower.as_str()
                || (!query_canon.is_empty() && a_canon.as_str() == query_canon.as_str())
        }) {
            match_score = 90.0;
        }

        // Tier 3: Exact match against extracted query entities.
        if match_score < 80.0 && (!extracted_canons.is_empty() || !extracted_lowers.is_empty()) {
            let mut exact_hits = 0usize;
            for ec in &extracted_canons {
                if ec.as_str() == canon || alias_pairs.iter().any(|(_, ac)| ac == ec) {
                    exact_hits += 1;
                }
            }
            if exact_hits == 0 {
                for el in &extracted_lowers {
                    if el.as_str() == name_lower.as_str()
                        || alias_pairs.iter().any(|(al, _)| al == el)
                    {
                        exact_hits += 1;
                    }
                }
            }
            if exact_hits > 0 {
                let bonus = ((exact_hits.saturating_sub(1)) as f64 * 4.0).min(8.0);
                match_score = match_score.max(80.0 + bonus);
            }
        }

        // Tier 4: Substring / prefix match against the full query.
        if match_score < 70.0 {
            let name_len = name_lower.chars().count();
            let canon_len = canon.chars().count();

            if query_char_len >= 2 {
                if name_lower.starts_with(query_lower.as_str())
                    || (!query_canon.is_empty() && canon.starts_with(query_canon.as_str()))
                {
                    match_score = match_score.max(68.0);
                } else if name_lower.contains(query_lower.as_str())
                    || (!query_canon.is_empty() && canon.contains(query_canon.as_str()))
                {
                    match_score = match_score.max(62.0);
                } else if alias_pairs.iter().any(|(al, ac)| {
                    al.contains(query_lower.as_str())
                        || (!query_canon.is_empty() && ac.contains(query_canon.as_str()))
                }) {
                    match_score = match_score.max(58.0);
                }
            }

            if (name_len >= 2 && query_lower.contains(name_lower.as_str()))
                || (canon_len >= 2 && !query_canon.is_empty() && query_canon.contains(canon))
            {
                let ratio = (name_len.max(canon_len) as f64 / query_char_len.max(1) as f64)
                    .clamp(0.1, 1.0);
                match_score = match_score.max(60.0 + ratio * 8.0);
            } else if alias_pairs
                .iter()
                .any(|(al, _)| al.chars().count() >= 2 && query_lower.contains(al.as_str()))
            {
                match_score = match_score.max(55.0);
            }
        }

        // Tier 5: Token / extracted-entity overlap fallback.
        if match_score < 50.0 && !tier5_candidates.is_empty() {
            let mut matched = 0usize;
            for (tok, tok_canon) in &tier5_candidates {
                let hit = name_lower.contains(*tok)
                    || (!tok_canon.is_empty() && canon.contains(tok_canon.as_str()))
                    || alias_pairs.iter().any(|(al, ac)| {
                        al.contains(*tok)
                            || (!tok_canon.is_empty() && ac.contains(tok_canon.as_str()))
                    });
                if hit {
                    matched += 1;
                }
            }
            if matched > 0 {
                let coverage = matched as f64 / tier5_candidates.len() as f64;
                match_score = match_score.max(25.0 + coverage * 24.0);
            }
        }

        if match_score > 0.0 {
            let pr_boost = if entity.pagerank.is_finite() && entity.pagerank > 0.0 {
                entity.pagerank * 10.0
            } else {
                0.0
            };
            let mention_boost = (entity.mention_count as f64).ln_1p() * 0.1;
            scored.push((entity, match_score + pr_boost + mention_boost));
        }
    }

    scored.sort_by(|(a, sa), (b, sb)| {
        sb.total_cmp(sa)
            .then_with(|| sanitize_pagerank(b.pagerank).total_cmp(&sanitize_pagerank(a.pagerank)))
            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
            .then_with(|| a.id.cmp(&b.id))
    });

    scored
        .into_iter()
        .take(limit)
        .map(|(entity, _)| entity.id.clone())
        .collect()
}

/// Search entities interactively for autocomplete and graph exploration across `name`,
/// `canonical_key`, `aliases`, and `description`, with an optional `EntityType` filter.
///
/// When `query` is empty (or whitespace-only), returns top-PageRank entities matching the
/// optional type filter. Results are capped at `limit.clamp(1, 100)`.
pub fn search_entities(
    snapshot: &KnowledgeGraphSnapshot,
    query: &str,
    entity_type: Option<EntityType>,
    limit: usize,
) -> Vec<GraphEntity> {
    let capped_limit = limit.clamp(1, 100);
    if snapshot.entities.is_empty() {
        return Vec::new();
    }

    let query_trimmed = bound_query_prefix(query.trim(), MAX_GRAPH_QUERY_CHARS);
    if query_trimmed.is_empty() {
        let mut ranked: Vec<&GraphEntity> = snapshot
            .entities
            .iter()
            .filter(|e| match entity_type {
                Some(target) => e.entity_type == target,
                None => true,
            })
            .collect();
        ranked.sort_by(|a, b| cmp_entities_by_rank(a, b));
        return ranked.into_iter().take(capped_limit).cloned().collect();
    }

    let query_lower = query_trimmed.to_lowercase();
    let query_canon = canonicalize_entity_key(query_trimmed);
    let mut query_tokens = split_query_tokens(&query_lower);
    query_tokens.truncate(MAX_GRAPH_QUERY_TOKENS);
    let token_pairs: Vec<(&str, String)> = query_tokens
        .iter()
        .map(|tok| (tok.as_str(), canonicalize_entity_key(tok)))
        .collect();

    let mut scored: Vec<(&GraphEntity, f64)> = Vec::new();

    for entity in &snapshot.entities {
        if entity_type.is_some_and(|target| entity.entity_type != target) {
            continue;
        }

        let name_lower = entity.name.trim().to_lowercase();
        let canon = entity.canonical_key.as_str();
        let desc_lower = entity.description.trim().to_lowercase();
        let alias_pairs: Vec<(String, String)> = entity
            .aliases
            .iter()
            .filter_map(|alias| {
                let trimmed = alias.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some((trimmed.to_lowercase(), canonicalize_entity_key(trimmed)))
                }
            })
            .collect();

        let match_score = if entity.id == query_trimmed
            || (!name_lower.is_empty() && name_lower == query_lower)
            || (!query_canon.is_empty() && canon == query_canon.as_str())
        {
            // Tier 1: Exact ID, name, or canonical_key match.
            100.0
        } else if alias_pairs.iter().any(|(al, ac)| {
            al.as_str() == query_lower.as_str()
                || (!query_canon.is_empty() && ac.as_str() == query_canon.as_str())
        }) {
            // Tier 2: Exact alias match.
            90.0
        } else if name_lower.starts_with(query_lower.as_str())
            || (!query_canon.is_empty() && canon.starts_with(query_canon.as_str()))
        {
            // Tier 3: Prefix match on name or canonical_key (live autocomplete).
            80.0
        } else if alias_pairs.iter().any(|(al, ac)| {
            al.starts_with(query_lower.as_str())
                || (!query_canon.is_empty() && ac.starts_with(query_canon.as_str()))
        }) {
            // Tier 4: Prefix match on any alias.
            70.0
        } else if name_lower.contains(query_lower.as_str())
            || (!query_canon.is_empty() && canon.contains(query_canon.as_str()))
        {
            // Tier 5: Substring match on name or canonical_key.
            60.0
        } else if alias_pairs.iter().any(|(al, ac)| {
            al.contains(query_lower.as_str())
                || (!query_canon.is_empty() && ac.contains(query_canon.as_str()))
        }) {
            // Tier 6: Substring match on any alias.
            50.0
        } else if !desc_lower.is_empty() && desc_lower.contains(query_lower.as_str()) {
            // Tier 7: Substring match on description.
            40.0
        } else if !token_pairs.is_empty() {
            // Tier 8: Multi-token overlap across name, canonical_key, aliases, and description.
            let matched = token_pairs
                .iter()
                .filter(|(tok, tok_canon)| {
                    name_lower.contains(*tok)
                        || (!tok_canon.is_empty() && canon.contains(tok_canon.as_str()))
                        || alias_pairs.iter().any(|(al, ac)| {
                            al.contains(*tok)
                                || (!tok_canon.is_empty() && ac.contains(tok_canon.as_str()))
                        })
                        || (!desc_lower.is_empty() && desc_lower.contains(*tok))
                })
                .count();
            if matched > 0 {
                let coverage = matched as f64 / token_pairs.len() as f64;
                15.0 + coverage * 15.0
            } else {
                0.0
            }
        } else {
            0.0
        };

        if match_score > 0.0 {
            let pr_boost = sanitize_pagerank(entity.pagerank) * 5.0;
            let mention_boost = (entity.mention_count as f64).ln_1p() * 0.1;
            scored.push((entity, match_score + pr_boost + mention_boost));
        }
    }

    scored.sort_by(|(a, sa), (b, sb)| sb.total_cmp(sa).then_with(|| cmp_entities_by_rank(a, b)));

    scored
        .into_iter()
        .take(capped_limit)
        .map(|(entity, _)| entity.clone())
        .collect()
}

/// Extract a bounded k-hop induced subgraph around `seed_ids` (undirected traversal over
/// directed edges), prioritizing strongest edge weights and highest-PageRank nodes when
/// `max_nodes` caps expansion.
pub fn extract_khop_subgraph(
    snapshot: &KnowledgeGraphSnapshot,
    seed_ids: &[String],
    max_hops: usize,
    max_nodes: usize,
) -> (Vec<GraphEntity>, Vec<GraphEdge>) {
    if max_nodes == 0 || seed_ids.is_empty() || snapshot.entities.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let n = snapshot.entities.len();
    let effective_max_hops = max_hops.min(MAX_TRAVERSAL_HOPS);
    let effective_max_nodes = max_nodes.min(n);
    let (id_to_idx, key_to_idx) = build_entity_lookup(snapshot);

    let mut visited_hop: HashMap<usize, usize> = HashMap::new();
    let mut frontier: Vec<usize> = Vec::new();

    for raw_seed in seed_ids {
        if visited_hop.len() >= effective_max_nodes {
            break;
        }
        let idx_opt = id_to_idx
            .get(raw_seed.as_str())
            .copied()
            .or_else(|| key_to_idx.get(raw_seed.as_str()).copied())
            .or_else(|| {
                let canon = canonicalize_entity_key(raw_seed);
                key_to_idx.get(canon.as_str()).copied()
            });
        if let Some(idx) = idx_opt {
            if let std::collections::hash_map::Entry::Vacant(entry) = visited_hop.entry(idx) {
                entry.insert(0);
                frontier.push(idx);
            }
        }
    }

    if visited_hop.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for edge in &snapshot.edges {
        let (Some(&u), Some(&v)) = (
            id_to_idx.get(edge.source_id.as_str()),
            id_to_idx.get(edge.target_id.as_str()),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        let w = sanitize_edge_weight(edge.weight);
        adj[u].push((v, w));
        adj[v].push((u, w));
    }

    for hop in 0..effective_max_hops {
        if visited_hop.len() >= effective_max_nodes || frontier.is_empty() {
            break;
        }
        let mut candidate_weights: HashMap<usize, f64> = HashMap::new();
        for &u in &frontier {
            for &(v, w) in &adj[u] {
                if visited_hop.contains_key(&v) {
                    continue;
                }
                candidate_weights
                    .entry(v)
                    .and_modify(|best| {
                        if w > *best {
                            *best = w;
                        }
                    })
                    .or_insert(w);
            }
        }

        let mut ranked_candidates: Vec<(usize, f64)> = candidate_weights.into_iter().collect();
        ranked_candidates.sort_by(|(idx_a, wa), (idx_b, wb)| {
            let ea = &snapshot.entities[*idx_a];
            let eb = &snapshot.entities[*idx_b];
            wb.total_cmp(wa)
                .then_with(|| {
                    sanitize_pagerank(eb.pagerank).total_cmp(&sanitize_pagerank(ea.pagerank))
                })
                .then_with(|| ea.canonical_key.cmp(&eb.canonical_key))
                .then_with(|| ea.id.cmp(&eb.id))
        });

        let remaining = effective_max_nodes.saturating_sub(visited_hop.len());
        let mut next_frontier = Vec::new();
        for (idx, _) in ranked_candidates.into_iter().take(remaining) {
            visited_hop.insert(idx, hop + 1);
            next_frontier.push(idx);
        }
        frontier = next_frontier;
    }

    let mut selected_indices: Vec<usize> = visited_hop.keys().copied().collect();
    selected_indices.sort_by(|&a, &b| {
        let ha = visited_hop[&a];
        let hb = visited_hop[&b];
        let ea = &snapshot.entities[a];
        let eb = &snapshot.entities[b];
        ha.cmp(&hb)
            .then_with(|| sanitize_pagerank(eb.pagerank).total_cmp(&sanitize_pagerank(ea.pagerank)))
            .then_with(|| ea.canonical_key.cmp(&eb.canonical_key))
            .then_with(|| ea.id.cmp(&eb.id))
    });

    let selected_ids: HashSet<&str> = selected_indices
        .iter()
        .map(|&idx| snapshot.entities[idx].id.as_str())
        .collect();

    let entities: Vec<GraphEntity> = selected_indices
        .into_iter()
        .map(|idx| snapshot.entities[idx].clone())
        .collect();

    let mut edges: Vec<GraphEdge> = snapshot
        .edges
        .iter()
        .filter(|e| {
            e.source_id != e.target_id
                && selected_ids.contains(e.source_id.as_str())
                && selected_ids.contains(e.target_id.as_str())
        })
        .cloned()
        .collect();
    edges.sort_by(cmp_edges_deterministic);

    (entities, edges)
}

/// Find the shortest undirected path over directed edges between `from_query` and `to_query`
/// within `max_hops`, preserving edge direction labels and producing clear English and Thai
/// explanations.
pub fn find_shortest_path(
    snapshot: &KnowledgeGraphSnapshot,
    from_query: &str,
    to_query: &str,
    max_hops: usize,
) -> GraphPathResult {
    let from_ids = resolve_entity_ids(snapshot, from_query, 3);
    let to_ids = resolve_entity_ids(snapshot, to_query, 3);

    let (id_to_idx, _) = build_entity_lookup(snapshot);
    let start_idx_opt = from_ids
        .first()
        .and_then(|id| id_to_idx.get(id.as_str()).copied());
    let goal_idx_opt = to_ids
        .first()
        .and_then(|id| id_to_idx.get(id.as_str()).copied());

    let (start_idx, goal_idx) = match (start_idx_opt, goal_idx_opt) {
        (Some(s), Some(g)) => (s, g),
        (None, None) => {
            return GraphPathResult {
                from_query: from_query.to_string(),
                to_query: to_query.to_string(),
                found: false,
                hops: 0,
                entities: Vec::new(),
                edges: Vec::new(),
                explanation_en: format!(
                    "Neither '{}' nor '{}' matched any entity in the knowledge graph.",
                    from_query, to_query
                ),
                explanation_th: format!(
                    "ไม่พบเอนทิตีที่ตรงกับ '{}' และ '{}' ในกราฟความรู้",
                    from_query, to_query
                ),
            };
        }
        (None, Some(_)) => {
            return GraphPathResult {
                from_query: from_query.to_string(),
                to_query: to_query.to_string(),
                found: false,
                hops: 0,
                entities: Vec::new(),
                edges: Vec::new(),
                explanation_en: format!(
                    "Start entity '{}' was not found in the knowledge graph.",
                    from_query
                ),
                explanation_th: format!("ไม่พบเอนทิตีต้นทาง '{}' ในกราฟความรู้", from_query),
            };
        }
        (Some(_), None) => {
            return GraphPathResult {
                from_query: from_query.to_string(),
                to_query: to_query.to_string(),
                found: false,
                hops: 0,
                entities: Vec::new(),
                edges: Vec::new(),
                explanation_en: format!(
                    "Target entity '{}' was not found in the knowledge graph.",
                    to_query
                ),
                explanation_th: format!("ไม่พบเอนทิตีปลายทาง '{}' ในกราฟความรู้", to_query),
            };
        }
    };

    let start_ent = &snapshot.entities[start_idx];
    let goal_ent = &snapshot.entities[goal_idx];

    if start_idx == goal_idx {
        return GraphPathResult {
            from_query: from_query.to_string(),
            to_query: to_query.to_string(),
            found: true,
            hops: 0,
            entities: vec![start_ent.clone()],
            edges: Vec::new(),
            explanation_en: format!(
                "'{}' and '{}' resolve to the same entity: {} (0 hops).",
                from_query, to_query, start_ent.name
            ),
            explanation_th: format!(
                "'{}' และ '{}' หมายถึงเอนทิตีเดียวกัน: {} (0 ขั้น)",
                from_query, to_query, start_ent.name
            ),
        };
    }

    let effective_max_hops = max_hops.min(MAX_TRAVERSAL_HOPS);
    let n = snapshot.entities.len();
    // Each adjacency entry: (neighbor_idx, edge_idx, is_forward)
    let mut adj: Vec<Vec<(usize, usize, bool)>> = vec![Vec::new(); n];
    for (edge_idx, edge) in snapshot.edges.iter().enumerate() {
        let (Some(&u), Some(&v)) = (
            id_to_idx.get(edge.source_id.as_str()),
            id_to_idx.get(edge.target_id.as_str()),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        adj[u].push((v, edge_idx, true));
        adj[v].push((u, edge_idx, false));
    }

    for neighbors in &mut adj {
        neighbors.sort_by(|&(na, ea, fa), &(nb, eb, fb)| {
            let edge_a = &snapshot.edges[ea];
            let edge_b = &snapshot.edges[eb];
            sanitize_edge_weight(edge_b.weight)
                .total_cmp(&sanitize_edge_weight(edge_a.weight))
                .then_with(|| fb.cmp(&fa))
                .then_with(|| edge_a.relation.cmp(&edge_b.relation))
                .then_with(|| {
                    snapshot.entities[na]
                        .canonical_key
                        .cmp(&snapshot.entities[nb].canonical_key)
                })
                .then_with(|| edge_a.id.cmp(&edge_b.id))
        });
    }

    let mut visited: Vec<bool> = vec![false; n];
    let mut parent: HashMap<usize, (usize, usize, bool)> = HashMap::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    visited[start_idx] = true;
    queue.push_back((start_idx, 0));

    let mut reached = false;
    while let Some((curr, depth)) = queue.pop_front() {
        if curr == goal_idx {
            reached = true;
            break;
        }
        if depth >= effective_max_hops {
            continue;
        }
        for &(next, edge_idx, is_forward) in &adj[curr] {
            if !visited[next] {
                visited[next] = true;
                parent.insert(next, (curr, edge_idx, is_forward));
                if next == goal_idx {
                    reached = true;
                    break;
                }
                queue.push_back((next, depth + 1));
            }
        }
        if reached {
            break;
        }
    }

    if !reached {
        return GraphPathResult {
            from_query: from_query.to_string(),
            to_query: to_query.to_string(),
            found: false,
            hops: 0,
            entities: Vec::new(),
            edges: Vec::new(),
            explanation_en: format!(
                "No path found between {} and {} within {} hop{}.",
                start_ent.name,
                goal_ent.name,
                effective_max_hops,
                if effective_max_hops == 1 { "" } else { "s" }
            ),
            explanation_th: format!(
                "ไม่พบเส้นทางเชื่อมโยงระหว่าง {} และ {} ภายใน {} ขั้น",
                start_ent.name, goal_ent.name, effective_max_hops
            ),
        };
    }

    let mut rev_nodes = vec![goal_idx];
    let mut rev_steps: Vec<(usize, bool)> = Vec::new();
    let mut cursor = goal_idx;
    while let Some(&(prev, edge_idx, is_forward)) = parent.get(&cursor) {
        rev_steps.push((edge_idx, is_forward));
        rev_nodes.push(prev);
        cursor = prev;
        if cursor == start_idx || rev_steps.len() >= effective_max_hops {
            break;
        }
    }
    rev_nodes.reverse();
    rev_steps.reverse();

    let path_entities: Vec<GraphEntity> = rev_nodes
        .iter()
        .map(|&idx| snapshot.entities[idx].clone())
        .collect();
    let path_edges: Vec<GraphEdge> = rev_steps
        .iter()
        .map(|&(edge_idx, _)| snapshot.edges[edge_idx].clone())
        .collect();
    let hops = path_edges.len();

    let mut chain = String::new();
    if let Some(first) = path_entities.first() {
        chain.push_str(&first.name);
        for (step_idx, &(edge_idx, is_forward)) in rev_steps.iter().enumerate() {
            let rel = &snapshot.edges[edge_idx].relation;
            let next_name = &path_entities[step_idx + 1].name;
            if is_forward {
                let _ = write!(chain, " --[{}]--> {}", rel, next_name);
            } else {
                let _ = write!(chain, " <--[{}]-- {}", rel, next_name);
            }
        }
    }

    let explanation_en = format!(
        "Shortest path ({} hop{}): {}",
        hops,
        if hops == 1 { "" } else { "s" },
        chain
    );
    let explanation_th = format!("เส้นทางที่สั้นที่สุด ({} ขั้น): {}", hops, chain);

    GraphPathResult {
        from_query: from_query.to_string(),
        to_query: to_query.to_string(),
        found: true,
        hops,
        entities: path_entities,
        edges: path_edges,
        explanation_en,
        explanation_th,
    }
}

/// Export the top-PageRank nodes and strongest induced edges as a safe quoted Mermaid
/// `flowchart LR` diagram.
pub fn export_mermaid(snapshot: &KnowledgeGraphSnapshot, max_nodes: usize) -> String {
    if max_nodes == 0 || snapshot.entities.is_empty() {
        return render_mermaid_flowchart(&[], &[], None, "Empty Knowledge Graph");
    }

    let mut ranked: Vec<&GraphEntity> = snapshot.entities.iter().collect();
    ranked.sort_by(|a, b| cmp_entities_by_rank(a, b));
    ranked.truncate(max_nodes);

    let edge_refs: Vec<&GraphEdge> = snapshot.edges.iter().collect();
    let max_edges = max_nodes.saturating_mul(4).max(20);
    render_mermaid_flowchart(
        &ranked,
        &edge_refs,
        Some(max_edges),
        "Empty Knowledge Graph",
    )
}

/// Export a focused k-hop neighborhood or path subgraph as a quote-safe Mermaid
/// `flowchart LR` diagram.
pub fn export_subgraph_mermaid(entities: &[GraphEntity], edges: &[GraphEdge]) -> String {
    let entity_refs: Vec<&GraphEntity> = entities.iter().collect();
    let edge_refs: Vec<&GraphEdge> = edges.iter().collect();
    render_mermaid_flowchart(&entity_refs, &edge_refs, None, "Empty Subgraph")
}

/// Export a focused, deduplicated subgraph as a structured JSON object
/// (`{"node_count", "edge_count", "entities", "edges"}`), retaining only induced
/// edges whose `source_id` and `target_id` both exist in `entities`.
pub fn export_subgraph_json(entities: &[GraphEntity], edges: &[GraphEdge]) -> serde_json::Value {
    let mut unique_entities: Vec<&GraphEntity> = Vec::with_capacity(entities.len());
    let mut entity_ids: HashSet<&str> = HashSet::with_capacity(entities.len());
    for entity in entities {
        if entity_ids.insert(entity.id.as_str()) {
            unique_entities.push(entity);
        }
    }

    let mut seen_edge_ids: HashSet<&str> = HashSet::with_capacity(edges.len());
    let mut seen_anon_edges: HashSet<(&str, &str, &str)> = HashSet::new();
    let mut induced_edges: Vec<&GraphEdge> = edges
        .iter()
        .filter(|edge| {
            if !entity_ids.contains(edge.source_id.as_str())
                || !entity_ids.contains(edge.target_id.as_str())
            {
                return false;
            }
            if edge.id.is_empty() {
                seen_anon_edges.insert((
                    edge.source_id.as_str(),
                    edge.target_id.as_str(),
                    edge.relation.as_str(),
                ))
            } else {
                seen_edge_ids.insert(edge.id.as_str())
            }
        })
        .collect();
    induced_edges.sort_by(|a, b| cmp_edges_deterministic(a, b));

    serde_json::json!({
        "node_count": unique_entities.len(),
        "edge_count": induced_edges.len(),
        "entities": unique_entities,
        "edges": induced_edges,
    })
}

/// Export the full knowledge graph as valid, XML-escaped GraphML 1.0.
pub fn export_graphml(snapshot: &KnowledgeGraphSnapshot) -> String {
    let mut out = String::with_capacity(1024 + snapshot.entities.len() * 192);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\"\n");
    out.push_str("         xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\"\n");
    out.push_str("         xsi:schemaLocation=\"http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd\">\n");
    out.push_str("  <key id=\"d_name\" for=\"node\" attr.name=\"name\" attr.type=\"string\"/>\n");
    out.push_str("  <key id=\"d_canonical_key\" for=\"node\" attr.name=\"canonical_key\" attr.type=\"string\"/>\n");
    out.push_str("  <key id=\"d_type\" for=\"node\" attr.name=\"entity_type\" attr.type=\"string\"/>\n");
    out.push_str("  <key id=\"d_description\" for=\"node\" attr.name=\"description\" attr.type=\"string\"/>\n");
    out.push_str("  <key id=\"d_mentions\" for=\"node\" attr.name=\"mention_count\" attr.type=\"int\"/>\n");
    out.push_str("  <key id=\"d_degree\" for=\"node\" attr.name=\"degree\" attr.type=\"int\"/>\n");
    out.push_str("  <key id=\"d_pagerank\" for=\"node\" attr.name=\"pagerank\" attr.type=\"double\"/>\n");
    out.push_str("  <key id=\"d_community\" for=\"node\" attr.name=\"community_id\" attr.type=\"string\"/>\n");
    out.push_str("  <key id=\"e_relation\" for=\"edge\" attr.name=\"relation\" attr.type=\"string\"/>\n");
    out.push_str("  <key id=\"e_weight\" for=\"edge\" attr.name=\"weight\" attr.type=\"double\"/>\n");
    out.push_str("  <key id=\"e_evidence\" for=\"edge\" attr.name=\"evidence\" attr.type=\"string\"/>\n");
    out.push_str("  <graph id=\"PanyaForgeKnowledgeGraph\" edgedefault=\"directed\">\n");

    let mut nodes: Vec<&GraphEntity> = snapshot.entities.iter().collect();
    nodes.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| a.canonical_key.cmp(&b.canonical_key)));

    let mut node_xml_ids: HashMap<&str, String> = HashMap::with_capacity(nodes.len());
    let mut used_node_xml_ids: HashSet<String> = HashSet::with_capacity(nodes.len());
    let mut fallback_node_seq = 0usize;

    for node in &nodes {
        if node_xml_ids.contains_key(node.id.as_str()) {
            continue;
        }
        let mut id_xml = xml_escape(&node.id);
        if id_xml.is_empty() || !used_node_xml_ids.insert(id_xml.clone()) {
            loop {
                let candidate = format!("node_{fallback_node_seq}");
                fallback_node_seq += 1;
                if used_node_xml_ids.insert(candidate.clone()) {
                    id_xml = candidate;
                    break;
                }
            }
        }
        node_xml_ids.insert(node.id.as_str(), id_xml.clone());

        let name_xml = xml_escape(&node.name);
        let key_xml = xml_escape(&node.canonical_key);
        let type_xml = xml_escape(node.entity_type.as_str());
        let desc_xml = xml_escape(&node.description);
        let comm_xml = node
            .community_id
            .map(|c| c.to_string())
            .unwrap_or_default();
        let pr = sanitize_pagerank(node.pagerank);

        let _ = writeln!(out, "    <node id=\"{id_xml}\">");
        let _ = writeln!(out, "      <data key=\"d_name\">{name_xml}</data>");
        let _ = writeln!(out, "      <data key=\"d_canonical_key\">{key_xml}</data>");
        let _ = writeln!(out, "      <data key=\"d_type\">{type_xml}</data>");
        if !desc_xml.is_empty() {
            let _ = writeln!(out, "      <data key=\"d_description\">{desc_xml}</data>");
        }
        let _ = writeln!(
            out,
            "      <data key=\"d_mentions\">{}</data>",
            node.mention_count
        );
        let _ = writeln!(out, "      <data key=\"d_degree\">{}</data>", node.degree);
        let _ = writeln!(out, "      <data key=\"d_pagerank\">{pr:.8}</data>");
        if !comm_xml.is_empty() {
            let _ = writeln!(out, "      <data key=\"d_community\">{comm_xml}</data>");
        }
        out.push_str("    </node>\n");
    }

    let mut edges: Vec<&GraphEdge> = snapshot
        .edges
        .iter()
        .filter(|e| {
            node_xml_ids.contains_key(e.source_id.as_str())
                && node_xml_ids.contains_key(e.target_id.as_str())
        })
        .collect();
    edges.sort_by(|a, b| {
        a.id.cmp(&b.id)
            .then_with(|| a.source_id.cmp(&b.source_id))
            .then_with(|| a.target_id.cmp(&b.target_id))
            .then_with(|| a.relation.cmp(&b.relation))
    });

    let mut used_edge_xml_ids: HashSet<String> = HashSet::with_capacity(edges.len());
    let mut fallback_edge_seq = 0usize;

    for edge in edges {
        let mut id_xml = xml_escape(&edge.id);
        if id_xml.is_empty() || !used_edge_xml_ids.insert(id_xml.clone()) {
            loop {
                let candidate = format!("edge_{fallback_edge_seq}");
                fallback_edge_seq += 1;
                if used_edge_xml_ids.insert(candidate.clone()) {
                    id_xml = candidate;
                    break;
                }
            }
        }
        let src_xml = &node_xml_ids[edge.source_id.as_str()];
        let dst_xml = &node_xml_ids[edge.target_id.as_str()];
        let rel_xml = xml_escape(&edge.relation);
        let weight = sanitize_edge_weight(edge.weight);
        let evidence_joined = edge.evidence.join(" | ");
        let ev_xml = xml_escape(&evidence_joined);

        let _ = writeln!(
            out,
            "    <edge id=\"{id_xml}\" source=\"{src_xml}\" target=\"{dst_xml}\">"
        );
        let _ = writeln!(out, "      <data key=\"e_relation\">{rel_xml}</data>");
        let _ = writeln!(out, "      <data key=\"e_weight\">{weight:.4}</data>");
        if !ev_xml.is_empty() {
            let _ = writeln!(out, "      <data key=\"e_evidence\">{ev_xml}</data>");
        }
        out.push_str("    </edge>\n");
    }

    out.push_str("  </graph>\n");
    out.push_str("</graphml>\n");
    out
}

// ============================================================================
// Interactive Web UI Canvas Graph Payload Builder
// ============================================================================

/// Serializable graph node payload for interactive Web UI Canvas rendering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiGraphNode {
    pub id: String,
    pub label: String,
    pub entity_type: EntityType,
    pub community_id: Option<usize>,
    pub pagerank: f64,
    pub degree: usize,
    pub mention_count: usize,
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub description: String,
    pub aliases: Vec<String>,
}

/// Serializable directed graph edge payload for interactive Web UI Canvas rendering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiGraphEdge {
    pub id: String,
    pub source: String,
    pub target: String,
    pub relation: String,
    pub weight: f64,
    pub evidence: Vec<String>,
}

/// Interactive Web UI Canvas graph payload with deterministic pre-computed layout.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UiGraphPayload {
    pub nodes: Vec<UiGraphNode>,
    pub edges: Vec<UiGraphEdge>,
    pub communities: Vec<GraphCommunity>,
    pub total_entities: usize,
    pub total_edges: usize,
}

/// Build a deterministic, pre-laid-out payload for interactive Web UI Canvas rendering.
///
/// Filters entities by optional `entity_type_filter` and `community_filter`, keeps the top
/// `max_nodes.clamp(1, 400)` entities ranked by PageRank and degree, filters induced edges
/// between selected nodes, and computes non-overlapping Community-Clustered Circular + Radial
/// layout coordinates normalized to `[0.06, 0.94]`.
pub fn build_ui_graph_payload(
    snapshot: &KnowledgeGraphSnapshot,
    max_nodes: usize,
    entity_type_filter: Option<EntityType>,
    community_filter: Option<usize>,
) -> UiGraphPayload {
    let total_entities = snapshot.entities.len();
    let total_edges = snapshot.edges.len();

    let mut communities = snapshot.communities.clone();
    communities.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| b.entity_ids.len().cmp(&a.entity_ids.len()))
            .then_with(|| a.id.cmp(&b.id))
    });

    let node_limit = max_nodes.clamp(UI_GRAPH_MIN_NODES, UI_GRAPH_MAX_NODES);

    let mut selected: Vec<&GraphEntity> = snapshot
        .entities
        .iter()
        .filter(|e| {
            (entity_type_filter.is_none() || entity_type_filter == Some(e.entity_type))
                && (community_filter.is_none() || community_filter == e.community_id)
        })
        .collect();
    selected.sort_by(|a, b| cmp_entities_by_rank(a, b));
    selected.truncate(node_limit);

    if selected.is_empty() {
        return UiGraphPayload {
            nodes: Vec::new(),
            edges: Vec::new(),
            communities,
            total_entities,
            total_edges,
        };
    }

    let selected_ids: HashSet<&str> = selected.iter().map(|e| e.id.as_str()).collect();

    let mut induced_edges: Vec<&GraphEdge> = snapshot
        .edges
        .iter()
        .filter(|e| {
            e.source_id != e.target_id
                && selected_ids.contains(e.source_id.as_str())
                && selected_ids.contains(e.target_id.as_str())
        })
        .collect();
    induced_edges.sort_by(|a, b| cmp_edges_deterministic(a, b));

    let edges: Vec<UiGraphEdge> = induced_edges
        .into_iter()
        .map(|edge| UiGraphEdge {
            id: edge.id.clone(),
            source: edge.source_id.clone(),
            target: edge.target_id.clone(),
            relation: edge.relation.clone(),
            weight: sanitize_edge_weight(edge.weight),
            evidence: edge.evidence.clone(),
        })
        .collect();

    let coords = compute_ui_clustered_layout(&selected);

    let max_pr = selected
        .iter()
        .map(|e| sanitize_pagerank(e.pagerank))
        .fold(0.0_f64, f64::max);
    let max_deg = selected.iter().map(|e| e.degree).max().unwrap_or(0);

    let nodes: Vec<UiGraphNode> = selected
        .into_iter()
        .zip(coords)
        .map(|(entity, (x, y))| {
            let pr = sanitize_pagerank(entity.pagerank);
            let pr_norm = if max_pr > 0.0 {
                (pr / max_pr).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let deg_norm = if max_deg > 0 {
                (entity.degree as f64 / max_deg as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let score = 0.65 * pr_norm + 0.35 * deg_norm;
            let radius = 6.0 + 14.0 * score.sqrt();
            let label = if entity.name.trim().is_empty() {
                entity.canonical_key.clone()
            } else {
                entity.name.clone()
            };

            UiGraphNode {
                id: entity.id.clone(),
                label,
                entity_type: entity.entity_type,
                community_id: entity.community_id,
                pagerank: pr,
                degree: entity.degree,
                mention_count: entity.mention_count,
                x,
                y,
                radius,
                description: entity.description.clone(),
                aliases: entity.aliases.clone(),
            }
        })
        .collect();

    UiGraphPayload {
        nodes,
        edges,
        communities,
        total_entities,
        total_edges,
    }
}

// ============================================================================
// Temporal Subgraph & Cross-Community Bridge Analytics
// ============================================================================

/// Filter a `KnowledgeGraphSnapshot` to a temporal window `[after, before]`.
///
/// Keeps entities whose observed lifespan overlaps the window (`last_seen >= after` when
/// `after` is provided, and `first_seen <= before` when `before` is provided), keeps induced
/// edges and claims whose timestamps fall within the window, prunes communities to retained
/// entities, and recomputes node degrees and weighted PageRank on the filtered subgraph.
pub fn filter_graph_by_time_range(
    snapshot: &KnowledgeGraphSnapshot,
    after: Option<&str>,
    before: Option<&str>,
) -> KnowledgeGraphSnapshot {
    let after_bound = after
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| (s, parse_rfc3339_utc(s)));
    let before_bound = before
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| (s, parse_rfc3339_utc(s)));

    if let (Some((after_str, after_dt)), Some((before_str, before_dt))) = (after_bound, before_bound)
    {
        let valid_window = match (after_dt, before_dt) {
            (Some(a), Some(b)) => a <= b,
            _ => after_str <= before_str,
        };
        if !valid_window {
            return KnowledgeGraphSnapshot {
                version: snapshot.version,
                built_at: snapshot.built_at.clone(),
                entities: Vec::new(),
                edges: Vec::new(),
                claims: Vec::new(),
                communities: Vec::new(),
            };
        }
    }

    let mut entities: Vec<GraphEntity> = snapshot
        .entities
        .iter()
        .filter(|entity| {
            interval_in_time_range(
                &entity.first_seen,
                &entity.last_seen,
                after_bound,
                before_bound,
            )
        })
        .cloned()
        .collect();

    let kept_entity_ids: HashSet<String> = entities.iter().map(|e| e.id.clone()).collect();

    let mut edges: Vec<GraphEdge> = snapshot
        .edges
        .iter()
        .filter(|edge| {
            edge.source_id != edge.target_id
                && kept_entity_ids.contains(&edge.source_id)
                && kept_entity_ids.contains(&edge.target_id)
                && interval_in_time_range(
                    &edge.first_seen,
                    &edge.last_seen,
                    after_bound,
                    before_bound,
                )
        })
        .cloned()
        .collect();
    edges.sort_by(cmp_edges_deterministic);

    let mut degrees: HashMap<&str, usize> = HashMap::new();
    for edge in &edges {
        *degrees.entry(edge.source_id.as_str()).or_insert(0) += 1;
        *degrees.entry(edge.target_id.as_str()).or_insert(0) += 1;
    }

    for entity in &mut entities {
        entity.degree = degrees.get(entity.id.as_str()).copied().unwrap_or(0);
        entity.pagerank = 0.0;
    }

    let mut claims: Vec<GraphClaim> = snapshot
        .claims
        .iter()
        .filter(|claim| {
            kept_entity_ids.contains(&claim.subject_id)
                && interval_in_time_range(
                    &claim.timestamp,
                    &claim.timestamp,
                    after_bound,
                    before_bound,
                )
        })
        .cloned()
        .collect();
    claims.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.subject_id.cmp(&b.subject_id))
    });

    let communities: Vec<GraphCommunity> = snapshot
        .communities
        .iter()
        .filter_map(|comm| {
            let remaining_ids: Vec<String> = comm
                .entity_ids
                .iter()
                .filter(|id| kept_entity_ids.contains(id.as_str()))
                .cloned()
                .collect();
            if remaining_ids.is_empty() {
                return None;
            }
            let mut updated = comm.clone();
            updated.entity_ids = remaining_ids;
            Some(updated)
        })
        .collect();

    let mut filtered = KnowledgeGraphSnapshot {
        version: snapshot.version,
        built_at: snapshot.built_at.clone(),
        entities,
        edges,
        claims,
        communities,
    };

    compute_pagerank(&mut filtered, 20, 0.85);
    filtered.entities.sort_by(cmp_entities_by_rank);
    filtered
}

/// An entity that structurally bridges two or more distinct communities in the knowledge graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeEntity {
    pub entity_id: String,
    pub name: String,
    pub entity_type: EntityType,
    pub home_community: Option<usize>,
    pub connected_communities: Vec<usize>,
    pub cross_edge_weight: f64,
    pub bridge_score: f64,
}

/// Identify key entities that connect two or more distinct communities.
///
/// Evaluates undirected incidence across directed edges, aggregates distinct connected
/// communities and total cross-community edge weight for each entity, and scores candidates by
/// `connected_communities.len() * ln(1 + cross_edge_weight) * (1 + pagerank)` sorted descending.
pub fn find_bridge_entities(snapshot: &KnowledgeGraphSnapshot, limit: usize) -> Vec<BridgeEntity> {
    let n = snapshot.entities.len();
    if limit == 0 || n == 0 || snapshot.edges.is_empty() {
        return Vec::new();
    }

    let (id_to_idx, _) = build_entity_lookup(snapshot);

    // Prefer entity.community_id; fall back to Level-0 community membership when unset.
    let mut comm_from_snapshot: Vec<Option<usize>> = vec![None; n];
    for comm in snapshot.communities.iter().filter(|c| c.level == 0) {
        for eid in &comm.entity_ids {
            if let Some(&idx) = id_to_idx.get(eid.as_str()) {
                comm_from_snapshot[idx] = Some(comm.id);
            }
        }
    }

    let home_communities: Vec<Option<usize>> = snapshot
        .entities
        .iter()
        .zip(comm_from_snapshot)
        .map(|(entity, fallback)| entity.community_id.or(fallback))
        .collect();

    let mut touched_communities: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut cross_weights: Vec<f64> = vec![0.0; n];

    for (touched, &comm_opt) in touched_communities.iter_mut().zip(home_communities.iter()) {
        if let Some(cid) = comm_opt {
            touched.insert(cid);
        }
    }

    for edge in &snapshot.edges {
        let (Some(&u), Some(&v)) = (
            id_to_idx.get(edge.source_id.as_str()),
            id_to_idx.get(edge.target_id.as_str()),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        let w = sanitize_edge_weight(edge.weight);

        if let Some(v_comm) = home_communities[v] {
            touched_communities[u].insert(v_comm);
            if home_communities[u] != Some(v_comm) {
                cross_weights[u] += w;
            }
        }
        if let Some(u_comm) = home_communities[u] {
            touched_communities[v].insert(u_comm);
            if home_communities[v] != Some(u_comm) {
                cross_weights[v] += w;
            }
        }
    }

    let mut bridges: Vec<BridgeEntity> = Vec::new();
    for ((entity, &home_community), (connected, cross_edge_weight)) in snapshot
        .entities
        .iter()
        .zip(home_communities.iter())
        .zip(touched_communities.into_iter().zip(cross_weights))
    {
        if connected.len() < 2 || cross_edge_weight <= 0.0 {
            continue;
        }
        let connected_communities: Vec<usize> = connected.into_iter().collect();
        let pr = sanitize_pagerank(entity.pagerank);
        let bridge_score =
            (connected_communities.len() as f64) * cross_edge_weight.ln_1p() * (1.0 + pr);
        let name = if entity.name.trim().is_empty() {
            entity.canonical_key.clone()
        } else {
            entity.name.clone()
        };

        bridges.push(BridgeEntity {
            entity_id: entity.id.clone(),
            name,
            entity_type: entity.entity_type,
            home_community,
            connected_communities,
            cross_edge_weight,
            bridge_score,
        });
    }

    bridges.sort_by(|a, b| {
        b.bridge_score
            .total_cmp(&a.bridge_score)
            .then_with(|| {
                b.connected_communities
                    .len()
                    .cmp(&a.connected_communities.len())
            })
            .then_with(|| b.cross_edge_weight.total_cmp(&a.cross_edge_weight))
            .then_with(|| a.entity_id.cmp(&b.entity_id))
    });
    bridges.truncate(limit);
    bridges
}

/// Return isolated entities with `degree == 0` (no incident edges in the snapshot),
/// sorted by `mention_count` descending then `canonical_key` ascending, capped at `limit`.
///
/// Helps surface disconnected or unlinked notes and concepts in a Second Brain graph.
pub fn find_isolated_entities(
    snapshot: &KnowledgeGraphSnapshot,
    limit: usize,
) -> Vec<GraphEntity> {
    if limit == 0 || snapshot.entities.is_empty() {
        return Vec::new();
    }

    let entity_ids: HashSet<&str> = snapshot
        .entities
        .iter()
        .map(|entity| entity.id.as_str())
        .collect();

    let mut connected_ids: HashSet<&str> = HashSet::new();
    for edge in &snapshot.edges {
        if edge.source_id != edge.target_id
            && entity_ids.contains(edge.source_id.as_str())
            && entity_ids.contains(edge.target_id.as_str())
        {
            connected_ids.insert(edge.source_id.as_str());
            connected_ids.insert(edge.target_id.as_str());
        }
    }

    let mut isolated: Vec<&GraphEntity> = snapshot
        .entities
        .iter()
        .filter(|entity| entity.degree == 0 && !connected_ids.contains(entity.id.as_str()))
        .collect();

    isolated.sort_by(|a, b| {
        b.mention_count
            .cmp(&a.mention_count)
            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
            .then_with(|| a.id.cmp(&b.id))
    });

    isolated.into_iter().take(limit).cloned().collect()
}

// ============================================================================
// Internal Helpers
// ============================================================================

struct EntityAccumulator {
    id: String,
    name: String,
    canonical_key: String,
    entity_type: EntityType,
    aliases: BTreeSet<String>,
    description: String,
    namespaces: BTreeSet<String>,
    source_doc_ids: BTreeSet<String>,
    source_chunk_ids: BTreeSet<String>,
    mention_count: usize,
    first_seen: String,
    last_seen: String,
}

impl EntityAccumulator {
    fn new(canonical_key: String, name: String, entity_type: EntityType) -> Self {
        let id = entity_id_for_key(&canonical_key);
        Self {
            id,
            name,
            canonical_key,
            entity_type,
            aliases: BTreeSet::new(),
            description: String::new(),
            namespaces: BTreeSet::new(),
            source_doc_ids: BTreeSet::new(),
            source_chunk_ids: BTreeSet::new(),
            mention_count: 0,
            first_seen: String::new(),
            last_seen: String::new(),
        }
    }

    fn merge_display_name(&mut self, candidate: &str) {
        let trimmed = candidate.trim();
        if trimmed.is_empty() || trimmed == self.name {
            return;
        }
        let current_has_upper = self.name.chars().any(char::is_uppercase);
        let candidate_has_upper = trimmed.chars().any(char::is_uppercase);
        if !current_has_upper && candidate_has_upper {
            let old = std::mem::replace(&mut self.name, trimmed.to_string());
            self.aliases.insert(old);
            self.aliases.remove(&self.name);
        } else {
            self.aliases.insert(trimmed.to_string());
        }
    }

    fn add_alias(&mut self, alias: &str) {
        let trimmed = alias.trim();
        if !trimmed.is_empty() && trimmed != self.name {
            self.aliases.insert(trimmed.to_string());
        }
    }

    fn merge_entity_type(&mut self, candidate: EntityType) {
        if entity_type_specificity(candidate) > entity_type_specificity(self.entity_type) {
            self.entity_type = candidate;
        }
    }

    fn merge_description(&mut self, candidate: &str) {
        let trimmed = candidate.trim();
        if trimmed.is_empty() {
            return;
        }
        let clipped = truncate_chars(trimmed, MAX_DESCRIPTION_CHARS);
        if clipped.chars().count() > self.description.chars().count() {
            self.description = clipped;
        }
    }

    fn update_timestamps(&mut self, first: &str, last: &str) {
        update_ts_bounds(&mut self.first_seen, &mut self.last_seen, first, last);
    }

    fn into_entity(self, degree: usize) -> GraphEntity {
        GraphEntity {
            id: self.id,
            name: self.name,
            canonical_key: self.canonical_key,
            entity_type: self.entity_type,
            aliases: self.aliases.into_iter().collect(),
            description: self.description,
            namespaces: self.namespaces.into_iter().collect(),
            source_doc_ids: self.source_doc_ids.into_iter().collect(),
            source_chunk_ids: self.source_chunk_ids.into_iter().collect(),
            mention_count: self.mention_count,
            degree,
            pagerank: 0.0,
            community_id: None,
            first_seen: self.first_seen,
            last_seen: self.last_seen,
        }
    }
}

struct EdgeAccumulator {
    id: String,
    source_id: String,
    target_id: String,
    relation: String,
    weight: f64,
    evidence: Vec<String>,
    source_chunk_ids: BTreeSet<String>,
    first_seen: String,
    last_seen: String,
}

impl EdgeAccumulator {
    fn new(source_id: String, target_id: String, relation: String) -> Self {
        let id = edge_id_for_triple(&source_id, &relation, &target_id);
        Self {
            id,
            source_id,
            target_id,
            relation,
            weight: 0.0,
            evidence: Vec::new(),
            source_chunk_ids: BTreeSet::new(),
            first_seen: String::new(),
            last_seen: String::new(),
        }
    }

    fn update_timestamps(&mut self, first: &str, last: &str) {
        update_ts_bounds(&mut self.first_seen, &mut self.last_seen, first, last);
    }

    fn into_edge(self) -> GraphEdge {
        GraphEdge {
            id: self.id,
            source_id: self.source_id,
            target_id: self.target_id,
            relation: self.relation,
            weight: self.weight,
            evidence: self.evidence,
            source_chunk_ids: self.source_chunk_ids.into_iter().collect(),
            first_seen: self.first_seen,
            last_seen: self.last_seen,
        }
    }
}

fn entity_id_for_key(canonical_key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ent:");
    hasher.update(canonical_key.as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("ent_{}", &digest[..16])
}

fn edge_id_for_triple(source_id: &str, relation: &str, target_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"edge:");
    hasher.update(source_id.as_bytes());
    hasher.update(b"|");
    hasher.update(relation.as_bytes());
    hasher.update(b"|");
    hasher.update(target_id.as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("edge_{}", &digest[..16])
}

fn entity_type_specificity(kind: EntityType) -> u8 {
    match kind {
        EntityType::Concept => 1,
        EntityType::Tag => 2,
        EntityType::Organization => 3,
        EntityType::Person => 4,
        EntityType::Project => 5,
        EntityType::Tool => 6,
        EntityType::Model => 7,
        EntityType::Decision => 8,
        EntityType::Bug => 9,
        EntityType::Url => 10,
        EntityType::File => 11,
        EntityType::Symbol => 12,
    }
}

fn resolve_key_to_entity_id(raw_key: &str, key_to_id: &HashMap<String, String>) -> Option<String> {
    let trimmed = raw_key.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(id) = key_to_id.get(trimmed) {
        return Some(id.clone());
    }
    let canon = canonicalize_entity_key(trimmed);
    if canon.is_empty() {
        return None;
    }
    key_to_id.get(&canon).cloned()
}

fn doc_timestamp_bounds(doc: &BrainDocument, chunks: &[&BrainChunk]) -> (String, String) {
    let mut first = String::new();
    let mut last = String::new();
    update_ts_bounds(&mut first, &mut last, doc.created_at.trim(), doc.updated_at.trim());
    for chunk in chunks {
        let ts = chunk.created_at.trim();
        update_ts_bounds(&mut first, &mut last, ts, ts);
    }
    (first, last)
}

fn update_ts_bounds(first_seen: &mut String, last_seen: &mut String, first: &str, last: &str) {
    for ts in [first, last] {
        if ts.is_empty() {
            continue;
        }
        if first_seen.is_empty() || ts < first_seen.as_str() {
            *first_seen = ts.to_string();
        }
        if last_seen.is_empty() || ts > last_seen.as_str() {
            *last_seen = ts.to_string();
        }
    }
}

fn parse_rfc3339_utc(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn ts_ge(ts: &str, bound_str: &str, bound_dt: Option<DateTime<Utc>>) -> bool {
    let ts = ts.trim();
    if ts.is_empty() {
        return false;
    }
    match (bound_dt, parse_rfc3339_utc(ts)) {
        (Some(bound), Some(actual)) => actual >= bound,
        _ => ts >= bound_str,
    }
}

fn ts_le(ts: &str, bound_str: &str, bound_dt: Option<DateTime<Utc>>) -> bool {
    let ts = ts.trim();
    if ts.is_empty() {
        return false;
    }
    match (bound_dt, parse_rfc3339_utc(ts)) {
        (Some(bound), Some(actual)) => actual <= bound,
        _ => ts <= bound_str,
    }
}

fn interval_in_time_range(
    first_seen: &str,
    last_seen: &str,
    after: Option<(&str, Option<DateTime<Utc>>)>,
    before: Option<(&str, Option<DateTime<Utc>>)>,
) -> bool {
    let first_trimmed = first_seen.trim();
    let last_trimmed = last_seen.trim();
    let effective_last = if last_trimmed.is_empty() {
        first_trimmed
    } else {
        last_trimmed
    };
    let effective_first = if first_trimmed.is_empty() {
        last_trimmed
    } else {
        first_trimmed
    };

    if after.is_some_and(|(after_str, after_dt)| !ts_ge(effective_last, after_str, after_dt)) {
        return false;
    }
    if before.is_some_and(|(before_str, before_dt)| !ts_le(effective_first, before_str, before_dt)) {
        return false;
    }
    true
}

fn build_entity_lookup(
    snapshot: &KnowledgeGraphSnapshot,
) -> (HashMap<&str, usize>, HashMap<&str, usize>) {
    let mut id_to_idx = HashMap::with_capacity(snapshot.entities.len());
    let mut key_to_idx = HashMap::with_capacity(snapshot.entities.len());
    for (idx, entity) in snapshot.entities.iter().enumerate() {
        id_to_idx.insert(entity.id.as_str(), idx);
        key_to_idx.entry(entity.canonical_key.as_str()).or_insert(idx);
    }
    (id_to_idx, key_to_idx)
}

fn cmp_entities_by_rank(a: &GraphEntity, b: &GraphEntity) -> Ordering {
    sanitize_pagerank(b.pagerank)
        .total_cmp(&sanitize_pagerank(a.pagerank))
        .then_with(|| b.degree.cmp(&a.degree))
        .then_with(|| b.mention_count.cmp(&a.mention_count))
        .then_with(|| a.canonical_key.cmp(&b.canonical_key))
        .then_with(|| a.id.cmp(&b.id))
}

fn cmp_edges_deterministic(a: &GraphEdge, b: &GraphEdge) -> Ordering {
    sanitize_edge_weight(b.weight)
        .total_cmp(&sanitize_edge_weight(a.weight))
        .then_with(|| a.source_id.cmp(&b.source_id))
        .then_with(|| a.relation.cmp(&b.relation))
        .then_with(|| a.target_id.cmp(&b.target_id))
        .then_with(|| a.id.cmp(&b.id))
}

fn split_query_tokens(query_lower: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut seen = HashSet::new();
    for part in query_lower.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | ';' | ':' | '?' | '!' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\''
            )
    }) {
        let trimmed = part.trim_matches(|c: char| matches!(c, '.' | '-' | '/'));
        if trimmed.chars().count() >= 2 && seen.insert(trimmed.to_string()) {
            tokens.push(trimmed.to_string());
        }
    }
    tokens
}

fn render_mermaid_flowchart(
    entities: &[&GraphEntity],
    edges: &[&GraphEdge],
    max_edges: Option<usize>,
    empty_label: &str,
) -> String {
    let mut out = String::from("flowchart LR\n");
    if entities.is_empty() {
        let safe_empty = sanitize_mermaid_label(empty_label, 60, "Empty");
        let _ = writeln!(out, "    empty[\"{safe_empty}\"]");
        return out;
    }

    let mut id_to_mermaid: HashMap<&str, String> = HashMap::with_capacity(entities.len());
    let mut next_idx = 0usize;
    for entity in entities {
        if id_to_mermaid.contains_key(entity.id.as_str()) {
            continue;
        }
        let mid = format!("n{next_idx}");
        next_idx += 1;
        let label = sanitize_mermaid_label(&entity.name, 60, "node");
        let etype = entity.entity_type.as_str();
        let _ = writeln!(out, "    {mid}[\"{label} ({etype})\"]");
        id_to_mermaid.insert(entity.id.as_str(), mid);
    }

    let mut induced_edges: Vec<&GraphEdge> = edges
        .iter()
        .copied()
        .filter(|e| {
            id_to_mermaid.contains_key(e.source_id.as_str())
                && id_to_mermaid.contains_key(e.target_id.as_str())
        })
        .collect();
    induced_edges.sort_by(|a, b| cmp_edges_deterministic(a, b));

    let edge_limit = max_edges.unwrap_or(induced_edges.len());
    for edge in induced_edges.into_iter().take(edge_limit) {
        let src = &id_to_mermaid[edge.source_id.as_str()];
        let dst = &id_to_mermaid[edge.target_id.as_str()];
        let rel = sanitize_mermaid_label(&edge.relation, 40, "related");
        let _ = writeln!(out, "    {src} -->|\"{rel}\"| {dst}");
    }

    out
}

fn strip_script_blocks(raw: &str) -> String {
    // ASCII lowercasing preserves UTF-8 byte offsets for safe slicing of `raw`.
    let lower = raw.to_ascii_lowercase();
    let mut out = String::with_capacity(raw.len());
    let mut cursor = 0usize;
    while let Some(rel_start) = lower[cursor..].find("<script") {
        let start = cursor + rel_start;
        out.push_str(&raw[cursor..start]);
        out.push(' ');
        if let Some(rel_end) = lower[start..].find("</script") {
            let end_tag = start + rel_end;
            if let Some(rel_gt) = lower[end_tag..].find('>') {
                cursor = end_tag + rel_gt + 1;
            } else {
                cursor = raw.len();
                break;
            }
        } else if let Some(rel_gt) = lower[start..].find('>') {
            cursor = start + rel_gt + 1;
        } else {
            cursor = raw.len();
            break;
        }
    }
    out.push_str(&raw[cursor..]);
    out
}

fn sanitize_mermaid_label(raw: &str, max_chars: usize, fallback: &str) -> String {
    let without_scripts = strip_script_blocks(raw);
    let without_arrows = without_scripts
        .replace("-->", " ")
        .replace("<--", " ")
        .replace("==>", " ")
        .replace("<==", " ")
        .replace("-.->", " ");
    let mut cleaned = String::with_capacity(without_arrows.len());
    let mut prev_space = false;
    for ch in without_arrows.chars() {
        let mapped = match ch {
            '"' | '[' | ']' | '(' | ')' | '{' | '}' | '<' | '>' | '|' | ';' | '`' | '\\' => ' ',
            c if c.is_control() || c.is_whitespace() => ' ',
            c => c,
        };
        if mapped == ' ' {
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(mapped);
            prev_space = false;
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        truncate_chars(trimmed, max_chars)
    }
}

fn xml_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            // Strip illegal XML 1.0 characters (C0 controls except TAB/LF/CR, plus U+FFFE/U+FFFF).
            c if ((c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r'))
                || matches!(c, '\u{FFFE}' | '\u{FFFF}') => {}
            c => out.push(c),
        }
    }
    out
}

fn sanitize_edge_weight(weight: f64) -> f64 {
    if weight.is_finite() && weight > 0.0 {
        weight.clamp(MIN_SAFE_EDGE_WEIGHT, MAX_SAFE_EDGE_WEIGHT)
    } else {
        1.0
    }
}

fn sanitize_pagerank(pr: f64) -> f64 {
    if pr.is_finite() && pr > 0.0 {
        pr
    } else {
        0.0
    }
}

fn compute_ui_clustered_layout(selected: &[&GraphEntity]) -> Vec<(f64, f64)> {
    let n = selected.len();
    if n == 0 {
        return Vec::new();
    }

    let mut coords = vec![(UI_LAYOUT_CENTER, UI_LAYOUT_CENTER); n];

    // Group selected indices by community_id; within each cluster, indices remain in
    // descending PageRank/degree order so index 0 is the cluster hub.
    let mut grouped: BTreeMap<Option<usize>, Vec<usize>> = BTreeMap::new();
    for (idx, entity) in selected.iter().enumerate() {
        grouped.entry(entity.community_id).or_default().push(idx);
    }

    let mut clusters: Vec<(Option<usize>, Vec<usize>)> = grouped.into_iter().collect();
    clusters.sort_by(|(ca, ma), (cb, mb)| {
        ca.is_none()
            .cmp(&cb.is_none())
            .then_with(|| mb.len().cmp(&ma.len()))
            .then_with(|| ca.cmp(cb))
    });

    let cluster_count = clusters.len();
    if cluster_count == 1 {
        let members = &clusters[0].1;
        let positions = place_cluster_nodes(
            members.len(),
            UI_LAYOUT_CENTER,
            UI_LAYOUT_CENTER,
            0.40,
            -FRAC_PI_2,
        );
        for (&node_idx, pos) in members.iter().zip(positions) {
            coords[node_idx] = pos;
        }
        return coords;
    }

    if cluster_count <= UI_SINGLE_RING_MAX_CLUSTERS {
        let sizes: Vec<usize> = clusters.iter().map(|(_, m)| m.len()).collect();
        let fracs = normalized_sector_fractions(&sizes);
        let max_half_sin = fracs
            .iter()
            .map(|&f| (0.5 * f * TAU).sin())
            .fold(0.0_f64, f64::max);
        let orbit_r = UI_LAYOUT_BOUND_RADIUS / (1.0 + UI_CLUSTER_MARGIN_FACTOR * max_half_sin);

        let mut cursor_angle = -FRAC_PI_2;
        for ((_, members), &frac) in clusters.iter().zip(fracs.iter()) {
            let sector_angle = frac * TAU;
            let half_angle = 0.5 * sector_angle;
            let center_angle = cursor_angle + half_angle;
            cursor_angle += sector_angle;

            let cx = UI_LAYOUT_CENTER + orbit_r * center_angle.cos();
            let cy = UI_LAYOUT_CENTER + orbit_r * center_angle.sin();
            let max_by_sector = UI_CLUSTER_MARGIN_FACTOR * orbit_r * half_angle.sin();
            let max_by_bound = (UI_LAYOUT_BOUND_RADIUS - orbit_r).max(0.0);
            let cluster_r = max_by_sector.min(max_by_bound);

            let positions = place_cluster_nodes(members.len(), cx, cy, cluster_r, center_angle);
            for (&node_idx, pos) in members.iter().zip(positions) {
                coords[node_idx] = pos;
            }
        }
        return coords;
    }

    // Many communities (> 12): arrange cluster centers on hexagonal concentric macro-rings.
    let macro_radius = 0.38;
    let num_macro_rings = hex_ring_count(cluster_count - 1);
    let macro_step = macro_radius / num_macro_rings as f64;
    let centers = place_cluster_nodes(
        cluster_count,
        UI_LAYOUT_CENTER,
        UI_LAYOUT_CENTER,
        macro_radius,
        -FRAC_PI_2,
    );

    for ((_, members), (cx, cy)) in clusters.iter().zip(centers) {
        let dist = (cx - UI_LAYOUT_CENTER).hypot(cy - UI_LAYOUT_CENTER);
        let max_by_neighbor = 0.42 * macro_step;
        let max_by_bound = (UI_LAYOUT_BOUND_RADIUS - dist).max(0.0);
        let cluster_r = max_by_neighbor.min(max_by_bound);
        let base_angle = (cy - UI_LAYOUT_CENTER).atan2(cx - UI_LAYOUT_CENTER);

        let positions = place_cluster_nodes(members.len(), cx, cy, cluster_r, base_angle);
        for (&node_idx, pos) in members.iter().zip(positions) {
            coords[node_idx] = pos;
        }
    }

    coords
}

fn normalized_sector_fractions(sizes: &[usize]) -> Vec<f64> {
    let c = sizes.len();
    if c == 0 {
        return Vec::new();
    }
    if c <= 2 {
        return vec![1.0 / c as f64; c];
    }

    let min_frac = (0.35 / c as f64).min(0.06);
    let max_frac = 0.45;
    let raw: Vec<f64> = sizes.iter().map(|&n| (n.max(1) as f64).sqrt()).collect();
    let total: f64 = raw.iter().sum();
    let mut fracs: Vec<f64> = raw.iter().map(|&w| w / total).collect();

    for _ in 0..8 {
        let mut excess = 0.0;
        let mut free_sum = 0.0;
        for f in &mut fracs {
            if *f < min_frac {
                excess -= min_frac - *f;
                *f = min_frac;
            } else if *f > max_frac {
                excess += *f - max_frac;
                *f = max_frac;
            } else {
                free_sum += *f;
            }
        }
        if excess.abs() < 1e-12 || free_sum <= 0.0 {
            break;
        }
        for f in &mut fracs {
            if *f > min_frac && *f < max_frac {
                *f += excess * (*f / free_sum);
            }
        }
    }

    let sum: f64 = fracs.iter().sum();
    if sum > 0.0 {
        for f in &mut fracs {
            *f /= sum;
        }
    }
    fracs
}

fn hex_ring_count(orbit_nodes: usize) -> usize {
    let mut rings = 0usize;
    let mut capacity = 0usize;
    while capacity < orbit_nodes {
        rings += 1;
        capacity += 6 * rings;
    }
    rings.max(1)
}

fn place_cluster_nodes(
    count: usize,
    cx: f64,
    cy: f64,
    max_radius: f64,
    base_angle: f64,
) -> Vec<(f64, f64)> {
    if count == 0 {
        return Vec::new();
    }
    let center = (
        cx.clamp(UI_LAYOUT_MIN_COORD, UI_LAYOUT_MAX_COORD),
        cy.clamp(UI_LAYOUT_MIN_COORD, UI_LAYOUT_MAX_COORD),
    );
    if count == 1 || max_radius <= 0.0 {
        return vec![center; count];
    }

    let mut positions = Vec::with_capacity(count);
    positions.push(center);

    let mut remaining = count - 1;
    let num_rings = hex_ring_count(remaining);

    for ring in 1..=num_rings {
        let take = remaining.min(6 * ring);
        if take == 0 {
            break;
        }
        let ring_r = if num_rings == 1 && count <= 4 {
            max_radius * 0.72
        } else {
            max_radius * (ring as f64 / num_rings as f64)
        };
        let angle_offset = base_angle + (ring as f64) * FRAC_PI_6;

        for slot in 0..take {
            let theta = angle_offset + TAU * (slot as f64 / take as f64);
            let x = (cx + ring_r * theta.cos()).clamp(UI_LAYOUT_MIN_COORD, UI_LAYOUT_MAX_COORD);
            let y = (cy + ring_r * theta.sin()).clamp(UI_LAYOUT_MIN_COORD, UI_LAYOUT_MAX_COORD);
            positions.push((x, y));
        }
        remaining -= take;
    }

    positions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::BrainDocKind;
    use tempfile::tempdir;

    fn make_entity(id: &str, name: &str, key: &str, etype: EntityType) -> GraphEntity {
        GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: key.to_string(),
            entity_type: etype,
            aliases: Vec::new(),
            description: String::new(),
            namespaces: vec!["default".to_string()],
            source_doc_ids: Vec::new(),
            source_chunk_ids: Vec::new(),
            mention_count: 1,
            degree: 0,
            pagerank: 0.0,
            community_id: None,
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-01T00:00:00Z".to_string(),
        }
    }

    fn make_edge(id: &str, src: &str, dst: &str, rel: &str, weight: f64) -> GraphEdge {
        GraphEdge {
            id: id.to_string(),
            source_id: src.to_string(),
            target_id: dst.to_string(),
            relation: rel.to_string(),
            weight,
            evidence: Vec::new(),
            source_chunk_ids: Vec::new(),
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-01T00:00:00Z".to_string(),
        }
    }

    fn sample_snapshot() -> KnowledgeGraphSnapshot {
        let mut e_panya = make_entity("e_panya", "PanyaForge", "panyaforge", EntityType::Project);
        e_panya.aliases = vec!["PF".to_string(), "โรงงานปัญญา".to_string()];
        e_panya.description = "Local AI & GraphRAG foundry <v0.2> \"safe\" & fast".to_string();
        e_panya.mention_count = 5;

        let e_rust = make_entity("e_rust", "Rust", "rust", EntityType::Tool);
        let e_axum = make_entity("e_axum", "Axum", "axum", EntityType::Tool);
        let e_graphrag = make_entity("e_graphrag", "GraphRAG", "graphrag", EntityType::Concept);
        let e_isolated = make_entity("e_iso", "IsolatedNode", "isolatednode", EntityType::Concept);

        let edges = vec![
            make_edge("ed1", "e_panya", "e_rust", "built_with", 3.0),
            make_edge("ed2", "e_axum", "e_rust", "written_in", 2.0),
            make_edge("ed3", "e_panya", "e_graphrag", "implements", 2.0),
            make_edge("ed4", "e_graphrag", "e_axum", "served_by", 1.5),
        ];

        let mut snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![e_panya, e_rust, e_axum, e_graphrag, e_isolated],
            edges,
            claims: Vec::new(),
            communities: Vec::new(),
        };
        compute_pagerank(&mut snap, 25, 0.85);
        snap
    }

    #[test]
    fn test_pagerank_convergence_and_authority() {
        let mut snap = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![
                make_entity("a", "A", "a", EntityType::Concept),
                make_entity("b", "B", "b", EntityType::Concept),
                make_entity("c", "C", "c", EntityType::Concept),
                make_entity("hub", "Hub", "hub", EntityType::Project),
            ],
            edges: vec![
                make_edge("e1", "a", "hub", "uses", 1.0),
                make_edge("e2", "b", "hub", "uses", 1.0),
                make_edge("e3", "c", "hub", "uses", 1.0),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        compute_pagerank(&mut snap, 30, 0.85);
        let sum: f64 = snap.entities.iter().map(|e| e.pagerank).sum();
        assert!((sum - 1.0).abs() < 1e-6, "PageRank must sum to 1.0, got {sum}");

        let hub_rank = snap.entities.iter().find(|e| e.id == "hub").unwrap().pagerank;
        let a_rank = snap.entities.iter().find(|e| e.id == "a").unwrap().pagerank;
        assert!(hub_rank > a_rank, "Hub ({hub_rank}) should outrank leaf ({a_rank})");

        // Empty graph must not panic.
        let mut empty = KnowledgeGraphSnapshot::default();
        compute_pagerank(&mut empty, 20, 0.85);
        assert!(empty.entities.is_empty());
    }

    #[test]
    fn test_personalized_pagerank_locality_and_isolation() {
        let snap = sample_snapshot();
        let scores = personalized_pagerank(&snap, &["e_panya".to_string()], 25, 0.85);

        let sum: f64 = scores.values().sum();
        assert!((sum - 1.0).abs() < 1e-6, "PPR must sum to 1.0, got {sum}");
        assert!(scores["e_panya"] > scores["e_graphrag"]);
        assert!(scores["e_rust"] > 0.0);
        assert!(scores["e_axum"] > 0.0);
        assert!(
            scores["e_iso"].abs() < 1e-12,
            "Disconnected node must have 0.0 PPR score, got {}",
            scores["e_iso"]
        );

        // Empty or unknown seed returns empty map.
        assert!(personalized_pagerank(&snap, &[], 15, 0.85).is_empty());
        assert!(personalized_pagerank(&snap, &["nonexistent".to_string()], 15, 0.85).is_empty());
    }

    #[test]
    fn test_resolve_entity_ids_exact_alias_and_thai() {
        let snap = sample_snapshot();

        // Exact canonical/name match.
        let res = resolve_entity_ids(&snap, "PanyaForge", 5);
        assert_eq!(res.first().map(String::as_str), Some("e_panya"));

        // Exact alias match (ASCII and Thai UTF-8).
        let res_alias = resolve_entity_ids(&snap, "PF", 5);
        assert_eq!(res_alias.first().map(String::as_str), Some("e_panya"));

        let res_thai = resolve_entity_ids(&snap, "โรงงานปัญญา", 5);
        assert_eq!(res_thai.first().map(String::as_str), Some("e_panya"));

        // Substring match.
        let res_sub = resolve_entity_ids(&snap, "Graph", 5);
        assert_eq!(res_sub.first().map(String::as_str), Some("e_graphrag"));

        // Limit zero or empty query returns empty.
        assert!(resolve_entity_ids(&snap, "", 5).is_empty());
        assert!(resolve_entity_ids(&snap, "Rust", 0).is_empty());
    }

    #[test]
    fn test_extract_khop_subgraph_bounds() {
        let snap = sample_snapshot();

        // 0-hop returns only the seed.
        let (nodes0, edges0) = extract_khop_subgraph(&snap, &["e_panya".to_string()], 0, 10);
        assert_eq!(nodes0.len(), 1);
        assert_eq!(nodes0[0].id, "e_panya");
        assert!(edges0.is_empty());

        // 1-hop from PanyaForge includes Rust and GraphRAG, excludes IsolatedNode.
        let (nodes1, edges1) = extract_khop_subgraph(&snap, &["e_panya".to_string()], 1, 10);
        let ids1: HashSet<&str> = nodes1.iter().map(|e| e.id.as_str()).collect();
        assert!(ids1.contains("e_panya"));
        assert!(ids1.contains("e_rust"));
        assert!(ids1.contains("e_graphrag"));
        assert!(!ids1.contains("e_iso"));
        assert_eq!(edges1.len(), 2);

        // Respects max_nodes cap deterministically.
        let (capped_nodes, _) = extract_khop_subgraph(&snap, &["e_panya".to_string()], 3, 2);
        assert_eq!(capped_nodes.len(), 2);
        assert_eq!(capped_nodes[0].id, "e_panya");
        // Highest-weight neighbor of e_panya is e_rust (weight 3.0 > 2.0).
        assert_eq!(capped_nodes[1].id, "e_rust");
    }

    #[test]
    fn test_find_shortest_path_directed_and_reverse_bilingual() {
        let snap = sample_snapshot();

        // Path from PanyaForge to Axum goes via Rust:
        // PanyaForge --[built_with]--> Rust <--[written_in]-- Axum (2 hops, weight 3.0 + 2.0)
        let path = find_shortest_path(&snap, "PanyaForge", "Axum", 4);
        assert!(path.found);
        assert_eq!(path.hops, 2);
        assert_eq!(path.entities.len(), 3);
        assert_eq!(path.edges.len(), 2);
        assert_eq!(path.entities[0].id, "e_panya");
        assert_eq!(path.entities[1].id, "e_rust");
        assert_eq!(path.entities[2].id, "e_axum");
        assert!(path.explanation_en.contains("PanyaForge --[built_with]--> Rust"));
        assert!(path.explanation_en.contains("<--[written_in]-- Axum"));
        assert!(path.explanation_th.contains("เส้นทางที่สั้นที่สุด (2 ขั้น)"));
        assert!(path.explanation_th.contains("<--[written_in]-- Axum"));

        // Same entity -> 0 hops.
        let same = find_shortest_path(&snap, "PF", "โรงงานปัญญา", 2);
        assert!(same.found);
        assert_eq!(same.hops, 0);
        assert!(same.explanation_en.contains("same entity"));
        assert!(same.explanation_th.contains("เอนทิตีเดียวกัน"));

        // Unreachable entity -> found == false with EN/TH explanation.
        let no_path = find_shortest_path(&snap, "PanyaForge", "IsolatedNode", 4);
        assert!(!no_path.found);
        assert!(no_path.explanation_en.contains("No path found"));
        assert!(no_path.explanation_th.contains("ไม่พบเส้นทาง"));

        // Exceeds max_hops -> found == false.
        let too_far = find_shortest_path(&snap, "PanyaForge", "Axum", 1);
        assert!(!too_far.found);
    }

    #[test]
    fn test_export_mermaid_safe_quoting_and_utf8() {
        let mut snap = sample_snapshot();
        snap.entities[0].name = "Panya \"Forge\" <AI> | ไทย\nline2".to_string();
        snap.edges[0].relation = "built|with \"Rust\"".to_string();

        let mermaid = export_mermaid(&snap, 5);
        assert!(mermaid.starts_with("flowchart LR\n"));
        assert!(!mermaid.contains("\nline2"));
        assert!(!mermaid.contains("<AI>"));
        assert!(mermaid.contains("ไทย"));
        // Quoted node labels and quoted edge labels.
        assert!(mermaid.contains("n0[\""));
        assert!(mermaid.contains("-->|\""));

        // Verify max_nodes caps node count to top-PageRank nodes.
        let capped = export_mermaid(&snap, 2);
        assert!(capped.contains("n0[\""));
        assert!(capped.contains("n1[\""));
        assert!(!capped.contains("n2[\""));

        let empty_mermaid = export_mermaid(&KnowledgeGraphSnapshot::default(), 10);
        assert!(empty_mermaid.contains("Empty Knowledge Graph"));
    }

    #[test]
    fn test_export_graphml_valid_xml_escaping() {
        let mut snap = sample_snapshot();
        snap.entities[0].name = "A & B <C> \"D\" 'E'\x07".to_string();
        snap.edges[0].evidence = vec!["1 < 2 & 3 > 0".to_string()];

        let xml = export_graphml(&snap);
        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(xml.contains("<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\""));
        assert!(xml.contains("</graphml>"));
        assert!(xml.contains("A &amp; B &lt;C&gt; &quot;D&quot; &apos;E&apos;"));
        assert!(!xml.contains('\x07'));
        assert!(xml.contains("1 &lt; 2 &amp; 3 &gt; 0"));
        assert!(xml.contains("<node id=\"e_panya\">"));
        assert!(xml.contains("<edge id=\"ed1\" source=\"e_panya\" target=\"e_rust\">"));
    }

    #[test]
    fn test_save_and_load_graph_roundtrip() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        assert!(load_graph(&paths).unwrap().is_none());

        let snap = sample_snapshot();
        save_graph(&paths, &snap).unwrap();
        assert!(graph_file_path(&paths).is_file());

        let loaded = load_graph(&paths).unwrap().expect("snapshot should load");
        assert_eq!(loaded.version, snap.version);
        assert_eq!(loaded.entities.len(), snap.entities.len());
        assert_eq!(loaded.edges.len(), snap.edges.len());
        assert_eq!(loaded.entities[0].id, snap.entities[0].id);
    }

    #[test]
    fn test_build_graph_snapshot_integration_and_invariants() {
        let doc1 = BrainDocument {
            id: "doc_1".to_string(),
            title: "PanyaForge Architecture".to_string(),
            content: "PanyaForge uses Rust and Axum with [[GraphRAG]] in src/graphrag/graph.rs."
                .to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "core".to_string(),
            source: "docs".to_string(),
            source_path: Some("docs/ARCHITECTURE.md".to_string()),
            tags: vec!["rust".to_string(), "graphrag".to_string()],
            wikilinks: vec!["GraphRAG".to_string()],
            symbols: vec!["build_graph_snapshot".to_string()],
            created_at: "2026-12-20T10:00:00Z".to_string(),
            updated_at: "2026-12-25T10:00:00Z".to_string(),
            content_hash: "hash1".to_string(),
            metadata: BTreeMap::new(),
        };
        let chunk1 = BrainChunk {
            id: "chunk_1".to_string(),
            doc_id: "doc_1".to_string(),
            doc_title: doc1.title.clone(),
            kind: BrainDocKind::Markdown,
            namespace: "core".to_string(),
            source: "docs".to_string(),
            source_path: doc1.source_path.clone(),
            section: "Overview".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: doc1.content.clone(),
            token_estimate: 16,
            char_start: 0,
            char_end: doc1.content.len(),
            tags: doc1.tags.clone(),
            created_at: doc1.created_at.clone(),
            content_hash: "chash1".to_string(),
        };

        let snap = build_graph_snapshot(&[doc1], &[chunk1]);
        assert_eq!(snap.version, GRAPH_SCHEMA_VERSION);
        assert!(!snap.built_at.is_empty());

        let entity_ids: HashSet<&str> = snap.entities.iter().map(|e| e.id.as_str()).collect();
        for edge in &snap.edges {
            assert!(entity_ids.contains(edge.source_id.as_str()));
            assert!(entity_ids.contains(edge.target_id.as_str()));
            assert_ne!(edge.source_id, edge.target_id);
            assert!(edge.evidence.len() <= MAX_EDGE_EVIDENCE);
            assert!(edge.weight > 0.0);
        }

        if !snap.entities.is_empty() {
            let pr_sum: f64 = snap.entities.iter().map(|e| e.pagerank).sum();
            assert!((pr_sum - 1.0).abs() < 1e-6);
        }
    }

    fn assert_valid_ui_layout(nodes: &[UiGraphNode]) {
        for node in nodes {
            assert!(node.x.is_finite(), "x must be finite for {}", node.id);
            assert!(node.y.is_finite(), "y must be finite for {}", node.id);
            assert!(
                node.radius.is_finite() && node.radius > 0.0,
                "radius must be finite and positive for {}",
                node.id
            );
            assert!(
                (0.0..=1.0).contains(&node.x) && (0.0..=1.0).contains(&node.y),
                "coordinates out of [0.0, 1.0] for {}: ({}, {})",
                node.id,
                node.x,
                node.y
            );
            assert!(
                (UI_LAYOUT_MIN_COORD..=UI_LAYOUT_MAX_COORD).contains(&node.x)
                    && (UI_LAYOUT_MIN_COORD..=UI_LAYOUT_MAX_COORD).contains(&node.y),
                "coordinates out of [0.06, 0.94] for {}: ({}, {})",
                node.id,
                node.x,
                node.y
            );
        }

        for (i, a) in nodes.iter().enumerate() {
            for b in &nodes[i + 1..] {
                let dist = (a.x - b.x).hypot(a.y - b.y);
                assert!(
                    dist > 1e-3,
                    "nodes {} ({:.4}, {:.4}) and {} ({:.4}, {:.4}) overlap (dist={dist:.6})",
                    a.id,
                    a.x,
                    a.y,
                    b.id,
                    b.x,
                    b.y
                );
            }
        }
    }

    #[test]
    fn test_ui_graph_payload_layout_bounds_and_non_overlapping() {
        let mut entities = Vec::new();
        let mut edges = Vec::new();

        // Build 3 communities of sizes 8, 6, 4 plus 2 unclustered nodes (20 total).
        let specs: [(Option<usize>, usize, EntityType); 4] = [
            (Some(0), 8, EntityType::Project),
            (Some(1), 6, EntityType::Tool),
            (Some(2), 4, EntityType::Concept),
            (None, 2, EntityType::Symbol),
        ];

        for (comm, count, etype) in specs {
            let prefix = match comm {
                Some(c) => format!("c{c}"),
                None => "un".to_string(),
            };
            for idx in 0..count {
                let id = format!("{prefix}_n{idx}");
                let mut ent = make_entity(&id, &format!("Node {prefix}-{idx}"), &id, etype);
                ent.community_id = comm;
                ent.pagerank = 1.0 / ((idx + 1) as f64);
                ent.degree = count.saturating_sub(idx);
                ent.mention_count = count.saturating_sub(idx) + 1;
                entities.push(ent);
                if idx > 0 {
                    edges.push(make_edge(
                        &format!("e_{prefix}_{idx}"),
                        &format!("{prefix}_n0"),
                        &id,
                        "connects",
                        1.5,
                    ));
                }
            }
        }
        edges.push(make_edge("e_cross_01", "c0_n0", "c1_n0", "uses", 2.5));
        edges.push(make_edge("e_cross_12", "c1_n0", "c2_n0", "implements", 2.0));

        let communities = vec![
            GraphCommunity {
                id: 0,
                level: 0,
                title: "Core Projects".to_string(),
                summary_en: "Core project cluster".to_string(),
                summary_th: "กลุ่มโปรเจกต์หลัก".to_string(),
                entity_ids: (0..8).map(|i| format!("c0_n{i}")).collect(),
                top_entities: vec!["Node c0-0".to_string()],
                top_relations: vec!["connects".to_string()],
                key_findings: vec!["Hub c0_n0 anchors cluster 0".to_string()],
                density: 0.4,
                rank_score: 0.9,
            },
            GraphCommunity {
                id: 1,
                level: 0,
                title: "Tools".to_string(),
                summary_en: "Tooling cluster".to_string(),
                summary_th: "กลุ่มเครื่องมือ".to_string(),
                entity_ids: (0..6).map(|i| format!("c1_n{i}")).collect(),
                top_entities: vec!["Node c1-0".to_string()],
                top_relations: vec!["connects".to_string()],
                key_findings: Vec::new(),
                density: 0.35,
                rank_score: 0.7,
            },
            GraphCommunity {
                id: 2,
                level: 0,
                title: "Concepts".to_string(),
                summary_en: "Concept cluster".to_string(),
                summary_th: "กลุ่มแนวคิด".to_string(),
                entity_ids: (0..4).map(|i| format!("c2_n{i}")).collect(),
                top_entities: vec!["Node c2-0".to_string()],
                top_relations: vec!["connects".to_string()],
                key_findings: Vec::new(),
                density: 0.3,
                rank_score: 0.5,
            },
        ];

        let snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities,
            edges,
            claims: Vec::new(),
            communities,
        };

        let payload = build_ui_graph_payload(&snap, 50, None, None);
        assert_eq!(payload.total_entities, 20);
        assert_eq!(payload.total_edges, snap.edges.len());
        assert_eq!(payload.nodes.len(), 20);
        assert_eq!(payload.edges.len(), snap.edges.len());
        assert_eq!(payload.communities.len(), 3);
        assert_valid_ui_layout(&payload.nodes);

        // Deterministic layout across repeated calls and valid JSON roundtrip.
        let payload_again = build_ui_graph_payload(&snap, 50, None, None);
        for (a, b) in payload.nodes.iter().zip(payload_again.nodes.iter()) {
            assert_eq!(a.id, b.id);
            assert!((a.x - b.x).abs() < 1e-12);
            assert!((a.y - b.y).abs() < 1e-12);
        }
        let encoded = serde_json::to_string(&payload).expect("UiGraphPayload should serialize");
        let decoded: UiGraphPayload =
            serde_json::from_str(&encoded).expect("UiGraphPayload should deserialize");
        assert_eq!(decoded.nodes.len(), payload.nodes.len());
        assert_eq!(decoded.edges.len(), payload.edges.len());

        // Single-community dense case (60 nodes).
        let single_entities: Vec<GraphEntity> = (0..60)
            .map(|i| {
                let mut e = make_entity(
                    &format!("s_{i}"),
                    &format!("Single {i}"),
                    &format!("s_{i}"),
                    EntityType::Concept,
                );
                e.community_id = Some(0);
                e.pagerank = 1.0 / ((i + 1) as f64);
                e
            })
            .collect();
        let single_snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: single_entities,
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };
        let single_payload = build_ui_graph_payload(&single_snap, 100, None, None);
        assert_eq!(single_payload.nodes.len(), 60);
        assert_valid_ui_layout(&single_payload.nodes);

        // Many-communities macro-ring case (15 communities x 8 nodes = 120 nodes).
        let mut many_entities = Vec::with_capacity(120);
        for comm in 0..15 {
            for idx in 0..8 {
                let mut e = make_entity(
                    &format!("m_{comm}_{idx}"),
                    &format!("Many {comm}-{idx}"),
                    &format!("m_{comm}_{idx}"),
                    EntityType::Tool,
                );
                e.community_id = Some(comm);
                e.pagerank = 1.0 / ((comm * 8 + idx + 1) as f64);
                many_entities.push(e);
            }
        }
        let many_snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: many_entities,
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };
        let many_payload = build_ui_graph_payload(&many_snap, 400, None, None);
        assert_eq!(many_payload.nodes.len(), 120);
        assert_valid_ui_layout(&many_payload.nodes);
    }

    #[test]
    fn test_ui_graph_payload_filters_and_induced_edges() {
        let mut snap = sample_snapshot();
        // Assign deterministic communities across sample_snapshot entities:
        // e_panya (Project, comm 0), e_rust (Tool, comm 0), e_axum (Tool, comm 0),
        // e_graphrag (Concept, comm 1), e_iso (Concept, None).
        for ent in &mut snap.entities {
            ent.community_id = match ent.id.as_str() {
                "e_panya" | "e_rust" | "e_axum" => Some(0),
                "e_graphrag" => Some(1),
                _ => None,
            };
        }

        // EntityType filter: only Tool entities (e_rust, e_axum) and induced edge ed2.
        let tools_only = build_ui_graph_payload(&snap, 50, Some(EntityType::Tool), None);
        assert_eq!(tools_only.total_entities, snap.entities.len());
        assert_eq!(tools_only.total_edges, snap.edges.len());
        assert_eq!(tools_only.nodes.len(), 2);
        assert!(tools_only
            .nodes
            .iter()
            .all(|n| n.entity_type == EntityType::Tool));
        let tool_ids: HashSet<&str> = tools_only.nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(tools_only.edges.len(), 1);
        assert_eq!(tools_only.edges[0].id, "ed2");
        for edge in &tools_only.edges {
            assert!(tool_ids.contains(edge.source.as_str()));
            assert!(tool_ids.contains(edge.target.as_str()));
            assert_ne!(edge.source, edge.target);
        }
        assert_valid_ui_layout(&tools_only.nodes);

        // Community filter: community 0 -> e_panya, e_rust, e_axum with edges ed1, ed2 only.
        let comm0 = build_ui_graph_payload(&snap, 50, None, Some(0));
        assert_eq!(comm0.nodes.len(), 3);
        assert!(comm0.nodes.iter().all(|n| n.community_id == Some(0)));
        let comm0_ids: HashSet<&str> = comm0.nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(comm0.edges.len(), 2);
        for edge in &comm0.edges {
            assert!(comm0_ids.contains(edge.source.as_str()));
            assert!(comm0_ids.contains(edge.target.as_str()));
            assert_ne!(edge.source, edge.target);
        }
        assert_valid_ui_layout(&comm0.nodes);

        // Combined filter: Concept in community 1 -> only e_graphrag, zero induced edges.
        let combined = build_ui_graph_payload(&snap, 50, Some(EntityType::Concept), Some(1));
        assert_eq!(combined.nodes.len(), 1);
        assert_eq!(combined.nodes[0].id, "e_graphrag");
        assert!(combined.edges.is_empty());
        assert_valid_ui_layout(&combined.nodes);

        // max_nodes clamping: 0 clamps to 1 (returns single top-ranked node, zero edges).
        let clamped_min = build_ui_graph_payload(&snap, 0, None, None);
        assert_eq!(clamped_min.nodes.len(), 1);
        assert!(clamped_min.edges.is_empty());
        assert_valid_ui_layout(&clamped_min.nodes);

        // max_nodes = 2 returns top 2 nodes and only valid induced edges between them.
        let top2 = build_ui_graph_payload(&snap, 2, None, None);
        assert_eq!(top2.nodes.len(), 2);
        let top2_ids: HashSet<&str> = top2.nodes.iter().map(|n| n.id.as_str()).collect();
        for edge in &top2.edges {
            assert!(top2_ids.contains(edge.source.as_str()));
            assert!(top2_ids.contains(edge.target.as_str()));
            assert_ne!(edge.source, edge.target);
        }
        assert_valid_ui_layout(&top2.nodes);

        // Empty snapshot returns empty payload safely.
        let empty = build_ui_graph_payload(&KnowledgeGraphSnapshot::default(), 50, None, None);
        assert!(empty.nodes.is_empty());
        assert!(empty.edges.is_empty());
        assert_eq!(empty.total_entities, 0);
        assert_eq!(empty.total_edges, 0);
    }

    #[test]
    fn test_filter_graph_by_time_range_window_edges_claims_and_metrics() {
        let mut e_old = make_entity("e_old", "LegacyTool", "legacytool", EntityType::Tool);
        e_old.first_seen = "2026-11-01T00:00:00Z".to_string();
        e_old.last_seen = "2026-11-15T00:00:00Z".to_string();
        e_old.community_id = Some(0);
        e_old.degree = 5;

        let mut e_span = make_entity("e_span", "PanyaForge", "panyaforge", EntityType::Project);
        e_span.first_seen = "2026-11-10T00:00:00Z".to_string();
        e_span.last_seen = "2026-12-24T12:00:00Z".to_string();
        e_span.community_id = Some(0);
        e_span.degree = 9;

        let mut e_recent = make_entity("e_recent", "GraphRAG", "graphrag", EntityType::Concept);
        e_recent.first_seen = "2026-12-20T00:00:00Z".to_string();
        e_recent.last_seen = "2026-12-26T00:00:00Z".to_string();
        e_recent.community_id = Some(1);
        e_recent.degree = 4;

        let mut e_future = make_entity("e_future", "RoadmapV2", "roadmapv2", EntityType::Decision);
        e_future.first_seen = "2027-01-05T00:00:00Z".to_string();
        e_future.last_seen = "2027-01-10T00:00:00Z".to_string();
        e_future.community_id = Some(2);

        let mut ed_recent = make_edge("ed_recent", "e_span", "e_recent", "implements", 3.0);
        ed_recent.first_seen = "2026-12-20T00:00:00Z".to_string();
        ed_recent.last_seen = "2026-12-25T00:00:00Z".to_string();

        // Both endpoints are kept, but this edge was only observed before the window.
        let mut ed_stale = make_edge("ed_stale", "e_span", "e_recent", "planned", 1.0);
        ed_stale.first_seen = "2026-11-20T00:00:00Z".to_string();
        ed_stale.last_seen = "2026-12-10T00:00:00Z".to_string();

        // Endpoint e_old is outside the window even though edge timestamp overlaps.
        let mut ed_old_endpoint = make_edge("ed_old", "e_old", "e_span", "preceded", 2.0);
        ed_old_endpoint.first_seen = "2026-11-12T00:00:00Z".to_string();
        ed_old_endpoint.last_seen = "2026-12-22T00:00:00Z".to_string();

        let claims = vec![
            GraphClaim {
                id: "cl_in".to_string(),
                subject_id: "e_recent".to_string(),
                predicate: "supports".to_string(),
                object_text: "time-travel queries".to_string(),
                confidence: 0.92,
                source_chunk_id: "ch1".to_string(),
                timestamp: "2026-12-22T10:00:00Z".to_string(),
            },
            GraphClaim {
                id: "cl_out_time".to_string(),
                subject_id: "e_span".to_string(),
                predicate: "used".to_string(),
                object_text: "old index".to_string(),
                confidence: 0.85,
                source_chunk_id: "ch2".to_string(),
                timestamp: "2026-12-01T10:00:00Z".to_string(),
            },
            GraphClaim {
                id: "cl_out_entity".to_string(),
                subject_id: "e_old".to_string(),
                predicate: "deprecated".to_string(),
                object_text: "yes".to_string(),
                confidence: 0.9,
                source_chunk_id: "ch3".to_string(),
                timestamp: "2026-12-22T10:00:00Z".to_string(),
            },
        ];

        let communities = vec![
            GraphCommunity {
                id: 0,
                level: 0,
                title: "Core".to_string(),
                summary_en: "Core cluster".to_string(),
                summary_th: "กลุ่มหลัก".to_string(),
                entity_ids: vec!["e_old".to_string(), "e_span".to_string()],
                top_entities: vec!["PanyaForge".to_string()],
                top_relations: vec!["implements".to_string()],
                key_findings: Vec::new(),
                density: 0.5,
                rank_score: 0.9,
            },
            GraphCommunity {
                id: 1,
                level: 0,
                title: "Graph".to_string(),
                summary_en: "Graph cluster".to_string(),
                summary_th: "กลุ่มกราฟ".to_string(),
                entity_ids: vec!["e_recent".to_string()],
                top_entities: vec!["GraphRAG".to_string()],
                top_relations: Vec::new(),
                key_findings: Vec::new(),
                density: 0.4,
                rank_score: 0.7,
            },
            GraphCommunity {
                id: 2,
                level: 0,
                title: "Future".to_string(),
                summary_en: "Future cluster".to_string(),
                summary_th: "กลุ่มอนาคต".to_string(),
                entity_ids: vec!["e_future".to_string()],
                top_entities: vec!["RoadmapV2".to_string()],
                top_relations: Vec::new(),
                key_findings: Vec::new(),
                density: 0.1,
                rank_score: 0.2,
            },
        ];

        let snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![e_old, e_span, e_recent, e_future],
            edges: vec![ed_recent, ed_stale, ed_old_endpoint],
            claims,
            communities,
        };

        // Filter to week of Dec 19 - Dec 26 (using +07:00 offset on `after` to test RFC3339 parsing).
        let filtered = filter_graph_by_time_range(
            &snap,
            Some("2026-12-19T07:00:00+07:00"),
            Some("2026-12-26T23:59:59Z"),
        );

        let kept_ids: HashSet<&str> = filtered.entities.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(filtered.entities.len(), 2);
        assert!(kept_ids.contains("e_span"));
        assert!(kept_ids.contains("e_recent"));
        assert!(!kept_ids.contains("e_old"));
        assert!(!kept_ids.contains("e_future"));

        // Only induced in-window edge ed_recent survives.
        assert_eq!(filtered.edges.len(), 1);
        assert_eq!(filtered.edges[0].id, "ed_recent");

        // Only in-window claim on a kept entity survives.
        assert_eq!(filtered.claims.len(), 1);
        assert_eq!(filtered.claims[0].id, "cl_in");

        // Communities are pruned to kept entities and empty community 2 is dropped.
        assert_eq!(filtered.communities.len(), 2);
        let comm0 = filtered.communities.iter().find(|c| c.id == 0).unwrap();
        assert_eq!(comm0.entity_ids, vec!["e_span".to_string()]);

        // Degrees and PageRank are recomputed on the filtered subgraph.
        let pr_sum: f64 = filtered.entities.iter().map(|e| e.pagerank).sum();
        assert!((pr_sum - 1.0).abs() < 1e-6);
        let span_ent = filtered.entities.iter().find(|e| e.id == "e_span").unwrap();
        let recent_ent = filtered
            .entities
            .iter()
            .find(|e| e.id == "e_recent")
            .unwrap();
        assert_eq!(span_ent.degree, 1);
        assert_eq!(recent_ent.degree, 1);
        assert!(
            recent_ent.pagerank > span_ent.pagerank,
            "Directed target e_recent ({}) should outrank source e_span ({})",
            recent_ent.pagerank,
            span_ent.pagerank
        );

        // Open-ended bounds: `before` only excludes e_future, retains older entities.
        let up_to_dec = filter_graph_by_time_range(&snap, None, Some("2026-12-31T23:59:59Z"));
        assert_eq!(up_to_dec.entities.len(), 3);
        assert!(up_to_dec.entities.iter().all(|e| e.id != "e_future"));

        // Inverted window (`after > before`) returns empty snapshot safely.
        let inverted = filter_graph_by_time_range(
            &snap,
            Some("2026-12-26T00:00:00Z"),
            Some("2026-12-01T00:00:00Z"),
        );
        assert!(inverted.entities.is_empty());
        assert!(inverted.edges.is_empty());
        assert!(inverted.claims.is_empty());
        assert!(inverted.communities.is_empty());

        // Empty snapshot does not panic.
        let empty = filter_graph_by_time_range(
            &KnowledgeGraphSnapshot::default(),
            Some("2026-01-01T00:00:00Z"),
            None,
        );
        assert!(empty.entities.is_empty());
    }

    #[test]
    fn test_find_bridge_entities_multi_community_ranking_and_edge_cases() {
        // Community 0: hub_3comm (connects C0, C1, C2) + interior_0 (C0 only)
        let mut hub_3comm = make_entity("hub", "PanyaForge", "panyaforge", EntityType::Project);
        hub_3comm.community_id = Some(0);

        let mut interior_0 = make_entity("c0_leaf", "CargoToml", "cargotoml", EntityType::File);
        interior_0.community_id = Some(0);

        // Community 1: bridge_c1 (connects C0 and C1) + leaf_c1 (C1 only)
        let mut bridge_c1 = make_entity("c1_bridge", "Rust", "rust", EntityType::Tool);
        bridge_c1.community_id = Some(1);

        let mut leaf_c1 = make_entity("c1_leaf", "Tokio", "tokio", EntityType::Tool);
        leaf_c1.community_id = Some(1);

        // Community 2: bridge_c2 (connects C0 and C2, plus edge to unassigned node)
        let mut bridge_c2 = make_entity("c2_bridge", "GraphRAG", "graphrag", EntityType::Concept);
        bridge_c2.community_id = Some(2);

        // Unassigned node bridging C1 and C2
        let bridge_unassigned = make_entity("un_bridge", "MCP", "mcp", EntityType::Tool);

        // Unassigned node touching only C0 (not a multi-community bridge)
        let leaf_unassigned = make_entity("un_leaf", "Notes", "notes", EntityType::Concept);

        let edges = vec![
            // Intra-community edges (should NOT contribute to cross_edge_weight)
            make_edge("e_intra_0", "c0_leaf", "hub", "part_of", 5.0),
            make_edge("e_intra_1", "c1_leaf", "c1_bridge", "written_in", 4.0),
            // Cross-community edges
            make_edge("e_01", "hub", "c1_bridge", "built_with", 4.0),
            make_edge("e_02", "hub", "c2_bridge", "implements", 3.0),
            make_edge("e_u1", "un_bridge", "c1_bridge", "uses", 2.0),
            make_edge("e_u2", "un_bridge", "c2_bridge", "serves", 2.0),
            // Unassigned leaf touching only community 0
            make_edge("e_u0", "un_leaf", "hub", "mentions", 1.5),
        ];

        let mut snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![
                hub_3comm,
                interior_0,
                bridge_c1,
                leaf_c1,
                bridge_c2,
                bridge_unassigned,
                leaf_unassigned,
            ],
            edges,
            claims: Vec::new(),
            communities: Vec::new(),
        };
        compute_pagerank(&mut snap, 25, 0.85);

        let bridges = find_bridge_entities(&snap, 10);
        // Expected bridges: hub (C0,C1,C2), c1_bridge (C0,C1), un_bridge (C1,C2), c2_bridge (C0,C2).
        // Excluded: c0_leaf (C0 only), c1_leaf (C1 only), un_leaf (touches C0 only).
        assert_eq!(bridges.len(), 4);
        assert!(bridges.iter().all(|b| b.connected_communities.len() >= 2));
        assert!(bridges.iter().all(|b| b.entity_id != "c0_leaf"));
        assert!(bridges.iter().all(|b| b.entity_id != "c1_leaf"));
        assert!(bridges.iter().all(|b| b.entity_id != "un_leaf"));

        // Verify descending bridge_score ordering.
        for pair in bridges.windows(2) {
            assert!(
                pair[0].bridge_score >= pair[1].bridge_score,
                "Bridges must be sorted descending: {} < {}",
                pair[0].bridge_score,
                pair[1].bridge_score
            );
        }

        // hub connects 3 communities (0, 1, 2) with cross_edge_weight = 4.0 + 3.0 = 7.0
        // (excluding intra-community weight 5.0 and unassigned-neighbor weight 1.5).
        let top = &bridges[0];
        assert_eq!(top.entity_id, "hub");
        assert_eq!(top.name, "PanyaForge");
        assert_eq!(top.entity_type, EntityType::Project);
        assert_eq!(top.home_community, Some(0));
        assert_eq!(top.connected_communities, vec![0, 1, 2]);
        assert!((top.cross_edge_weight - 7.0).abs() < 1e-9);
        let hub_pr = snap.entities.iter().find(|e| e.id == "hub").unwrap().pagerank;
        let expected_hub_score = 3.0 * 7.0_f64.ln_1p() * (1.0 + hub_pr);
        assert!((top.bridge_score - expected_hub_score).abs() < 1e-9);

        // Unassigned bridge connects C1 and C2 with cross_edge_weight = 4.0.
        let un_b = bridges.iter().find(|b| b.entity_id == "un_bridge").unwrap();
        assert_eq!(un_b.home_community, None);
        assert_eq!(un_b.connected_communities, vec![1, 2]);
        assert!((un_b.cross_edge_weight - 4.0).abs() < 1e-9);

        // c2_bridge connects C0 and C2 with cross_edge_weight = 3.0 (edge to None-community un_bridge excluded).
        let c2_b = bridges.iter().find(|b| b.entity_id == "c2_bridge").unwrap();
        assert_eq!(c2_b.home_community, Some(2));
        assert_eq!(c2_b.connected_communities, vec![0, 2]);
        assert!((c2_b.cross_edge_weight - 3.0).abs() < 1e-9);

        // Respects limit parameter and serializes cleanly.
        let top2 = find_bridge_entities(&snap, 2);
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].entity_id, "hub");
        assert!(find_bridge_entities(&snap, 0).is_empty());

        let json = serde_json::to_string(&top2).expect("BridgeEntity should serialize");
        let decoded: Vec<BridgeEntity> =
            serde_json::from_str(&json).expect("BridgeEntity should deserialize");
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].entity_id, "hub");

        // Fallback to Level-0 communities in snapshot.communities when entity.community_id is None.
        let mut fallback_snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![
                make_entity("fa", "Alpha", "alpha", EntityType::Concept),
                make_entity("fb", "Beta", "beta", EntityType::Concept),
            ],
            edges: vec![make_edge("ef", "fa", "fb", "links", 2.5)],
            claims: Vec::new(),
            communities: vec![
                GraphCommunity {
                    id: 0,
                    level: 0,
                    title: "C0".to_string(),
                    summary_en: String::new(),
                    summary_th: String::new(),
                    entity_ids: vec!["fa".to_string()],
                    top_entities: Vec::new(),
                    top_relations: Vec::new(),
                    key_findings: Vec::new(),
                    density: 0.0,
                    rank_score: 0.5,
                },
                GraphCommunity {
                    id: 1,
                    level: 0,
                    title: "C1".to_string(),
                    summary_en: String::new(),
                    summary_th: String::new(),
                    entity_ids: vec!["fb".to_string()],
                    top_entities: Vec::new(),
                    top_relations: Vec::new(),
                    key_findings: Vec::new(),
                    density: 0.0,
                    rank_score: 0.5,
                },
            ],
        };
        compute_pagerank(&mut fallback_snap, 10, 0.85);
        let fallback_bridges = find_bridge_entities(&fallback_snap, 5);
        assert_eq!(fallback_bridges.len(), 2);
        assert_eq!(fallback_bridges[0].connected_communities, vec![0, 1]);

        // Empty snapshot returns empty vec.
        assert!(find_bridge_entities(&KnowledgeGraphSnapshot::default(), 5).is_empty());
    }

    #[test]
    fn test_search_entities_thai_en_alias_type_filter_and_empty_query() {
        let mut snap = sample_snapshot();
        let mut e_thai = make_entity(
            "e_thai",
            "ฐานความรู้กราฟ",
            "ฐานความรู้กราฟ",
            EntityType::Concept,
        );
        e_thai.aliases = vec!["กราฟความรู้".to_string()];
        e_thai.description = "ระบบค้นหาเอกสารภาษาไทยและอังกฤษ".to_string();
        snap.entities.push(e_thai);
        compute_pagerank(&mut snap, 25, 0.85);

        // English exact, case-insensitive, and prefix autocomplete.
        let exact = search_entities(&snap, "PanyaForge", None, 5);
        assert_eq!(exact.len(), 1);
        assert_eq!(exact[0].id, "e_panya");

        let prefix = search_entities(&snap, "pany", None, 5);
        assert_eq!(prefix.first().map(|e| e.id.as_str()), Some("e_panya"));

        // Exact & prefix alias match (EN + Thai).
        let alias_en = search_entities(&snap, "PF", None, 5);
        assert_eq!(alias_en.first().map(|e| e.id.as_str()), Some("e_panya"));

        let alias_th_prefix = search_entities(&snap, "โรงงาน", None, 5);
        assert_eq!(
            alias_th_prefix.first().map(|e| e.id.as_str()),
            Some("e_panya")
        );

        let alias_th_sub = search_entities(&snap, "ปัญญา", None, 5);
        assert_eq!(alias_th_sub.first().map(|e| e.id.as_str()), Some("e_panya"));

        // Thai entity name & description match.
        let thai_name = search_entities(&snap, "ฐานความรู้", None, 5);
        assert_eq!(thai_name.first().map(|e| e.id.as_str()), Some("e_thai"));

        let thai_desc = search_entities(&snap, "เอกสารภาษาไทย", None, 5);
        assert_eq!(thai_desc.first().map(|e| e.id.as_str()), Some("e_thai"));

        // English description single-word and multi-token match.
        let desc_single = search_entities(&snap, "foundry", None, 5);
        assert_eq!(desc_single.first().map(|e| e.id.as_str()), Some("e_panya"));

        let desc_multi = search_entities(&snap, "local foundry", None, 5);
        assert_eq!(desc_multi.first().map(|e| e.id.as_str()), Some("e_panya"));

        // Optional EntityType filtering.
        let tools = search_entities(&snap, "", Some(EntityType::Tool), 10);
        assert_eq!(tools.len(), 2);
        assert!(tools.iter().all(|e| e.entity_type == EntityType::Tool));
        assert!(tools[0].pagerank >= tools[1].pagerank);

        assert!(search_entities(&snap, "Panya", Some(EntityType::Tool), 10).is_empty());

        let concept_graph = search_entities(&snap, "Graph", Some(EntityType::Concept), 10);
        assert_eq!(concept_graph.len(), 1);
        assert_eq!(concept_graph[0].id, "e_graphrag");

        // Empty / whitespace query returns top-PageRank entities descending.
        let top_all = search_entities(&snap, "   ", None, 10);
        assert_eq!(top_all.len(), snap.entities.len());
        for pair in top_all.windows(2) {
            assert!(pair[0].pagerank >= pair[1].pagerank);
        }

        // Limit clamps to [1, 100].
        let clamped_min = search_entities(&snap, "", None, 0);
        assert_eq!(clamped_min.len(), 1);
        assert_eq!(clamped_min[0].id, top_all[0].id);

        let large_snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: (0..120)
                .map(|i| {
                    make_entity(
                        &format!("e_{i}"),
                        &format!("Entity {i}"),
                        &format!("entity-{i}"),
                        EntityType::Concept,
                    )
                })
                .collect(),
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };
        assert_eq!(search_entities(&large_snap, "", None, 250).len(), 100);
        assert_eq!(search_entities(&large_snap, "Entity", None, 250).len(), 100);

        // Empty snapshot returns empty.
        assert!(search_entities(&KnowledgeGraphSnapshot::default(), "", None, 10).is_empty());
        assert!(search_entities(&KnowledgeGraphSnapshot::default(), "Rust", None, 10).is_empty());
    }

    #[test]
    fn test_export_subgraph_mermaid_khop_path_and_xss_escaping() {
        let snap = sample_snapshot();

        // K-hop neighborhood rendering excludes disconnected nodes.
        let (nodes, edges) = extract_khop_subgraph(&snap, &["e_panya".to_string()], 1, 10);
        let khop_mermaid = export_subgraph_mermaid(&nodes, &edges);
        assert!(khop_mermaid.starts_with("flowchart LR\n"));
        assert!(khop_mermaid.contains("PanyaForge (project)"));
        assert!(khop_mermaid.contains("Rust (tool)"));
        assert!(khop_mermaid.contains("GraphRAG (concept)"));
        assert!(!khop_mermaid.contains("IsolatedNode"));
        assert!(khop_mermaid.contains("-->|\"built_with\"|"));

        // Shortest-path subgraph rendering.
        let path = find_shortest_path(&snap, "PanyaForge", "Axum", 4);
        assert!(path.found);
        let path_mermaid = export_subgraph_mermaid(&path.entities, &path.edges);
        assert!(path_mermaid.starts_with("flowchart LR\n"));
        assert!(path_mermaid.contains("PanyaForge (project)"));
        assert!(path_mermaid.contains("Axum (tool)"));
        assert!(!path_mermaid.contains("IsolatedNode"));

        // XSS, quote, newline, pipe, semicolon, backtick, and backslash escaping + deduplication.
        let n1 = make_entity(
            "x1",
            "<script>alert(\"xss\")</script>\nclick n0 \"javascript:alert(1)\"",
            "x1",
            EntityType::Concept,
        );
        let n2 = make_entity("x2", "โรงงานปัญญา | `evil`; \\", "x2", EntityType::Project);
        let e_xss = make_edge(
            "ex1",
            "x1",
            "x2",
            "rel\"|><img src=x onerror=alert(1)>;\nclick n1\\",
            2.0,
        );
        let e_dangling = make_edge("ex2", "x1", "missing_node", "dangling", 1.0);

        let xss_mermaid = export_subgraph_mermaid(&[n1.clone(), n1, n2], &[e_xss, e_dangling]);
        let lines: Vec<&str> = xss_mermaid.lines().collect();
        assert_eq!(lines.len(), 4, "Expected header + 2 unique nodes + 1 valid edge");
        assert_eq!(lines[0], "flowchart LR");

        assert!(!xss_mermaid.contains("<script"));
        assert!(!xss_mermaid.contains("<img"));
        assert!(!xss_mermaid.contains('<'));
        assert!(!xss_mermaid.contains(';'));
        assert!(!xss_mermaid.contains('`'));
        assert!(!xss_mermaid.contains('\\'));
        assert!(!xss_mermaid.contains("dangling"));
        assert!(xss_mermaid.contains("โรงงานปัญญา"));

        assert!(lines[1].starts_with("    n0[\"") && lines[1].ends_with("\"]"));
        assert_eq!(lines[1].matches('"').count(), 2);
        assert!(!lines[1].contains('>'));
        assert!(!lines[1].contains('|'));

        assert!(lines[2].starts_with("    n1[\"") && lines[2].ends_with("\"]"));
        assert_eq!(lines[2].matches('"').count(), 2);
        assert!(!lines[2].contains('>'));
        assert!(!lines[2].contains('|'));

        assert!(lines[3].starts_with("    n0 -->|\"") && lines[3].ends_with("\"| n1"));
        assert_eq!(lines[3].matches('"').count(), 2);
        assert_eq!(lines[3].matches('|').count(), 2);
        assert_eq!(lines[3].matches('>').count(), 1);

        // Empty subgraph (even with dangling edges) renders safe placeholder.
        let empty = export_subgraph_mermaid(&[], &[make_edge("e", "a", "b", "r", 1.0)]);
        assert_eq!(empty, "flowchart LR\n    empty[\"Empty Subgraph\"]\n");
    }

    #[test]
    fn test_find_isolated_entities_sorting_limit_and_edge_checks() {
        let mut connected_deg = make_entity("c1", "ConnectedByDeg", "connected_deg", EntityType::Project);
        connected_deg.degree = 2;
        connected_deg.mention_count = 10;

        let mut connected_edge_a = make_entity("c2", "ConnectedEdgeA", "connected_a", EntityType::Tool);
        connected_edge_a.mention_count = 9;
        let connected_edge_b = make_entity("c3", "ConnectedEdgeB", "connected_b", EntityType::Tool);

        let mut iso_high = make_entity("i1", "Orphan High", "zebra_note", EntityType::Concept);
        iso_high.mention_count = 7;

        let mut iso_tie_b = make_entity("i2", "Orphan Tie B", "beta_note", EntityType::Concept);
        iso_tie_b.mention_count = 3;

        let mut iso_tie_a = make_entity("i3", "Orphan Tie A", "alpha_note", EntityType::Concept);
        iso_tie_a.mention_count = 3;

        let mut iso_low = make_entity("i4", "Orphan Low", "omega_note", EntityType::Concept);
        iso_low.mention_count = 1;

        let snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![
                connected_deg,
                connected_edge_a,
                connected_edge_b,
                iso_low,
                iso_tie_b,
                iso_high,
                iso_tie_a,
            ],
            edges: vec![
                make_edge("e_real", "c2", "c3", "uses", 2.0),
                // Self-loop and dangling edges should not mark an isolated node as connected.
                make_edge("e_self", "i4", "i4", "self_ref", 1.0),
                make_edge("e_dangling", "i1", "missing_target", "mentions", 1.0),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        let all_isolated = find_isolated_entities(&snap, 10);
        let ids: Vec<&str> = all_isolated.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["i1", "i3", "i2", "i4"]);

        let top2 = find_isolated_entities(&snap, 2);
        let top2_ids: Vec<&str> = top2.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(top2_ids, vec!["i1", "i3"]);

        assert!(find_isolated_entities(&snap, 0).is_empty());
        assert!(find_isolated_entities(&KnowledgeGraphSnapshot::default(), 5).is_empty());

        // Also works on sample_snapshot where e_iso is the sole disconnected node.
        let sample_iso = find_isolated_entities(&sample_snapshot(), 10);
        assert_eq!(sample_iso.len(), 1);
        assert_eq!(sample_iso[0].id, "e_iso");
    }

    #[test]
    fn test_export_subgraph_json_dedup_and_dangling_edge_filtering() {
        let e1 = make_entity("n1", "PanyaForge", "panyaforge", EntityType::Project);
        let e2 = make_entity("n2", "Rust", "rust", EntityType::Tool);
        let e3 = make_entity("n3", "GraphRAG", "graphrag", EntityType::Concept);

        let valid_strong = make_edge("ed_strong", "n1", "n2", "built_with", 4.0);
        let valid_weak = make_edge("ed_weak", "n1", "n3", "implements", 1.5);
        let dangling_target = make_edge("ed_dt", "n1", "missing_dst", "links_to", 5.0);
        let dangling_source = make_edge("ed_ds", "missing_src", "n2", "links_to", 5.0);
        let dangling_both = make_edge("ed_db", "missing_a", "missing_b", "links_to", 5.0);

        let exported = export_subgraph_json(
            &[e1.clone(), e2.clone(), e1, e3, e2],
            &[
                valid_weak.clone(),
                dangling_target,
                valid_strong.clone(),
                valid_strong,
                dangling_source,
                dangling_both,
                valid_weak,
            ],
        );

        assert_eq!(exported["node_count"].as_u64(), Some(3));
        assert_eq!(exported["edge_count"].as_u64(), Some(2));

        let decoded_entities: Vec<GraphEntity> =
            serde_json::from_value(exported["entities"].clone())
                .expect("entities should deserialize");
        let entity_ids: Vec<&str> = decoded_entities.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(entity_ids, vec!["n1", "n2", "n3"]);

        let decoded_edges: Vec<GraphEdge> =
            serde_json::from_value(exported["edges"].clone()).expect("edges should deserialize");
        let edge_ids: Vec<&str> = decoded_edges.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(edge_ids, vec!["ed_strong", "ed_weak"]);

        // Focused k-hop export from sample_snapshot omits isolated nodes and preserves induced edges.
        let snap = sample_snapshot();
        let (khop_nodes, khop_edges) = extract_khop_subgraph(&snap, &["e_panya".to_string()], 1, 10);
        let khop_json = export_subgraph_json(&khop_nodes, &khop_edges);
        assert_eq!(khop_json["node_count"].as_u64(), Some(khop_nodes.len() as u64));
        assert_eq!(khop_json["edge_count"].as_u64(), Some(khop_edges.len() as u64));

        // Empty entities with dangling edges produces empty counts and arrays.
        let empty = export_subgraph_json(&[], &[make_edge("ed_only", "a", "b", "rel", 1.0)]);
        assert_eq!(empty["node_count"].as_u64(), Some(0));
        assert_eq!(empty["edge_count"].as_u64(), Some(0));
        assert_eq!(empty["entities"].as_array().map(Vec::len), Some(0));
        assert_eq!(empty["edges"].as_array().map(Vec::len), Some(0));
    }

    #[test]
    fn test_mermaid_injection_hardening_and_thai_labels() {
        let mut n_thai = make_entity(
            "evil\"] --> pwn; click n0 \"javascript:alert(1)\"\r\n",
            "โรงงานปัญญา \"break\" [box] (round) {diamond} --> x;\r\n<script>alert(1)</script> `code`",
            "thai_evil",
            EntityType::Project,
        );
        n_thai.pagerank = 0.7;

        let mut n_script_only = make_entity(
            "bad{id}[1](2)",
            "<SCRIPT type=\"text/javascript\">evil()</SCRIPT>",
            "script_only",
            EntityType::Tool,
        );
        n_script_only.pagerank = 0.3;

        let edge_evil = make_edge(
            "ed_evil",
            &n_thai.id,
            &n_script_only.id,
            "เชื่อมโยง \"q\" [a](b){c} --> y;\r\n<script>pwn()</script> `tick`",
            2.5,
        );

        let snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![n_thai.clone(), n_script_only.clone()],
            edges: vec![edge_evil.clone()],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        for diagram in [
            export_mermaid(&snap, 10),
            export_subgraph_mermaid(&[n_thai, n_script_only], &[edge_evil]),
        ] {
            let lines: Vec<&str> = diagram.lines().collect();
            assert_eq!(lines.len(), 4, "Expected header + 2 nodes + 1 edge: {diagram}");
            assert_eq!(lines[0], "flowchart LR");

            // Node lines have strictly alphanumeric IDs and sanitized labels.
            for (idx, line) in lines[1..=2].iter().enumerate() {
                let trimmed = line.trim();
                let (id_part, rest) = trimmed
                    .split_once("[\"")
                    .expect("node line must open quoted label");
                assert_eq!(id_part, format!("n{idx}"));
                assert!(id_part.chars().all(|c| c.is_ascii_alphanumeric()));
                let inner = rest
                    .strip_suffix("\"]")
                    .expect("node line must close quoted label");
                let (label_part, _) = inner
                    .rsplit_once(" (")
                    .expect("node label must end with entity type suffix");
                for forbidden in ['"', '[', ']', '(', ')', '{', '}', '<', '>', ';', '`', '\r', '\n'] {
                    assert!(
                        !label_part.contains(forbidden),
                        "node label leaked {forbidden:?}: {label_part}"
                    );
                }
                assert!(!label_part.contains("-->"));
                assert!(!label_part.to_ascii_lowercase().contains("script"));
            }

            // Thai label preserved and pure-script label falls back safely.
            assert!(lines[1].contains("โรงงานปัญญา"));
            assert!(lines[2].contains("n1[\"node (tool)\"]"));

            // Edge line has strictly alphanumeric endpoints and sanitized quoted label.
            let edge_line = lines[3].trim();
            assert!(edge_line.starts_with("n0 -->|\"") && edge_line.ends_with("\"| n1"));
            let edge_label = edge_line
                .strip_prefix("n0 -->|\"")
                .and_then(|s| s.strip_suffix("\"| n1"))
                .expect("edge line format");
            assert!(edge_label.contains("เชื่อมโยง"));
            for forbidden in ['"', '[', ']', '(', ')', '{', '}', '<', '>', ';', '`', '\r', '\n', '|']
            {
                assert!(
                    !edge_label.contains(forbidden),
                    "edge label leaked {forbidden:?}: {edge_label}"
                );
            }
            assert!(!edge_label.contains("-->"));
            assert!(!edge_label.to_ascii_lowercase().contains("script"));
        }
    }

    #[test]
    fn test_graphml_xml_injection_and_control_char_stripping() {
        let mut all_illegal_controls = String::new();
        for code in 0x00u8..=0x1fu8 {
            if !matches!(code, 0x09 | 0x0a | 0x0d) {
                all_illegal_controls.push(code as char);
            }
        }
        all_illegal_controls.push('\u{FFFE}');
        all_illegal_controls.push('\u{FFFF}');

        let mut e1 = make_entity(
            &format!("id_\"<a&b>'{all_illegal_controls}"),
            &format!("ฐานความรู้ไทย & <script> \"q\" 's'{all_illegal_controls}"),
            &format!("key_<x>&'y'{all_illegal_controls}"),
            EntityType::Project,
        );
        e1.description =
            format!("desc </data><node id=\"injected\"/>\t\n{all_illegal_controls}");
        e1.pagerank = f64::NAN;

        let e2 = make_entity(
            "\x00\x01\x0b\x0c\x1f",
            "Target",
            "target",
            EntityType::Concept,
        );

        let mut edge = make_edge(
            &format!("edge_\"&<>'{all_illegal_controls}"),
            &e1.id,
            &e2.id,
            &format!("เชื่อมโยง & <rel> \"x\" 'y'{all_illegal_controls}"),
            f64::INFINITY,
        );
        edge.evidence = vec![format!("ev <tag> & \"q\" 's'{all_illegal_controls}")];

        let snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![e1, e2],
            edges: vec![edge],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        let xml = export_graphml(&snap);

        // No illegal XML 1.0 characters may appear anywhere in output.
        for ch in xml.chars() {
            let code = ch as u32;
            let is_illegal = (code < 0x20 && !matches!(ch, '\t' | '\n' | '\r'))
                || matches!(ch, '\u{FFFE}' | '\u{FFFF}');
            assert!(
                !is_illegal,
                "Illegal XML 1.0 char U+{code:04X} leaked into GraphML output"
            );
        }

        // Entities are strictly escaped and no raw XML breakout occurred.
        assert!(!xml.contains("<node id=\"injected\"/>"));
        assert!(!xml.contains("<script>"));
        assert!(!xml.contains("<rel>"));
        assert!(xml.contains("id_&quot;&lt;a&amp;b&gt;&apos;"));
        assert!(xml.contains("ฐานความรู้ไทย &amp; &lt;script&gt; &quot;q&quot; &apos;s&apos;"));
        assert!(xml.contains("&lt;/data&gt;&lt;node id=&quot;injected&quot;/&gt;"));
        assert!(xml.contains("เชื่อมโยง &amp; &lt;rel&gt; &quot;x&quot; &apos;y&apos;"));
        assert!(xml.contains("ev &lt;tag&gt; &amp; &quot;q&quot; &apos;s&apos;"));

        // Control-char-only node ID received a non-empty fallback ID, and counts are balanced.
        assert!(xml.contains("<node id=\"node_0\">"));
        assert!(xml.contains("target=\"node_0\""));
        assert_eq!(xml.matches("    <node id=\"").count(), 2);
        assert_eq!(xml.matches("    </node>").count(), 2);
        assert_eq!(xml.matches("    <edge id=\"").count(), 1);
        assert_eq!(xml.matches("    </edge>").count(), 1);
        assert!(xml.contains("<data key=\"d_pagerank\">0.00000000</data>"));
        assert!(xml.contains("<data key=\"e_weight\">1.0000</data>"));
    }

    #[test]
    fn test_self_loop_cycle_and_non_finite_weight_stability() {
        let mut snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![
                make_entity("a", "Alpha", "alpha", EntityType::Concept),
                make_entity("b", "Beta", "beta", EntityType::Concept),
                make_entity("c", "Gamma", "gamma", EntityType::Concept),
                make_entity("d", "DeltaSelfLoop", "deltaselfloop", EntityType::Concept),
            ],
            edges: vec![
                // Self-loops with adversarial weights.
                make_edge("self_a", "a", "a", "self_ref", f64::NAN),
                make_edge("self_b", "b", "b", "self_ref", f64::INFINITY),
                make_edge("self_d", "d", "d", "self_ref", 100.0),
                // Dense directed cycle with non-finite, negative, zero, extreme, and normal weights.
                make_edge("ab_nan", "a", "b", "nan_link", f64::NAN),
                make_edge("ab_inf", "a", "b", "inf_link", f64::INFINITY),
                make_edge("bc_neg", "b", "c", "neg_link", -10.0),
                make_edge("ca_zero", "c", "a", "zero_link", 0.0),
                make_edge("ba_max", "b", "a", "max_link", f64::MAX),
                make_edge("cb_tiny", "c", "b", "tiny_link", 1.0e-320),
                make_edge("ac_strong", "a", "c", "preferred_link", 5.0),
                make_edge("ac_bad", "a", "c", "bad_link", f64::NEG_INFINITY),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };

        // PageRank stability under self-loops, dense cycles, extreme iterations, and NaN damping.
        compute_pagerank(&mut snap, usize::MAX, f64::NAN);
        let pr_sum: f64 = snap.entities.iter().map(|e| e.pagerank).sum();
        assert!((pr_sum - 1.0).abs() < 1e-6, "PageRank sum drifted: {pr_sum}");
        for ent in &snap.entities {
            assert!(
                ent.pagerank.is_finite() && ent.pagerank >= 0.0,
                "Invalid PageRank for {}: {}",
                ent.id,
                ent.pagerank
            );
        }

        // Personalized PageRank stability under cycles, extreme iterations, and non-finite damping.
        let ppr = personalized_pagerank(&snap, &["a".to_string()], usize::MAX, f64::INFINITY);
        let ppr_sum: f64 = ppr.values().sum();
        assert!((ppr_sum - 1.0).abs() < 1e-6, "PPR sum drifted: {ppr_sum}");
        for (id, &score) in &ppr {
            assert!(
                score.is_finite() && score >= 0.0,
                "Invalid PPR score for {id}: {score}"
            );
        }
        assert!(
            ppr["d"].abs() < 1e-12,
            "Disconnected self-loop-only node must have 0.0 PPR, got {}",
            ppr["d"]
        );

        // Shortest path ignores self-loops, handles cycles, and prefers valid weight 5.0 over non-finite.
        let path = find_shortest_path(&snap, "Alpha", "Gamma", 4);
        assert!(path.found);
        assert_eq!(path.hops, 1);
        assert_eq!(path.edges.len(), 1);
        assert_eq!(path.edges[0].id, "ac_strong");
        assert!(path.edges.iter().all(|e| e.source_id != e.target_id));

        // K-hop subgraph terminates on dense cycles and excludes all self-loop edges.
        let (sub_nodes, sub_edges) = extract_khop_subgraph(&snap, &["a".to_string()], 3, 10);
        let sub_ids: HashSet<&str> = sub_nodes.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(sub_ids.len(), 3);
        assert!(sub_ids.contains("a") && sub_ids.contains("b") && sub_ids.contains("c"));
        assert!(!sub_ids.contains("d"));
        assert!(sub_edges.iter().all(|e| e.source_id != e.target_id));
    }

    #[test]
    fn test_extreme_max_hops_and_limit_clamping() {
        // 10-node linear chain: c0 -> c1 -> ... -> c9 (9 hops end-to-end).
        let entities: Vec<GraphEntity> = (0..10)
            .map(|i| {
                make_entity(
                    &format!("c{i}"),
                    &format!("ChainNode{i}"),
                    &format!("chainnode{i}"),
                    EntityType::Concept,
                )
            })
            .collect();
        let edges: Vec<GraphEdge> = (0..9)
            .map(|i| {
                make_edge(
                    &format!("ec{i}"),
                    &format!("c{i}"),
                    &format!("c{}", i + 1),
                    "next",
                    1.0,
                )
            })
            .collect();

        let mut snap = KnowledgeGraphSnapshot {
            version: GRAPH_SCHEMA_VERSION,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities,
            edges,
            claims: Vec::new(),
            communities: Vec::new(),
        };
        compute_pagerank(&mut snap, 20, 0.85);

        // extract_khop_subgraph: max_hops == 0 returns only the seed; max_nodes == 0 returns empty.
        let (n0, e0) = extract_khop_subgraph(&snap, &["c0".to_string()], 0, 10);
        assert_eq!(n0.len(), 1);
        assert_eq!(n0[0].id, "c0");
        assert!(e0.is_empty());

        let (empty_n, empty_e) = extract_khop_subgraph(&snap, &["c0".to_string()], 3, 0);
        assert!(empty_n.is_empty());
        assert!(empty_e.is_empty());

        // Huge max_hops and max_nodes == usize::MAX are safely clamped to MAX_TRAVERSAL_HOPS (6).
        let (clamped_n, clamped_e) =
            extract_khop_subgraph(&snap, &["c0".to_string()], usize::MAX, usize::MAX);
        assert_eq!(clamped_n.len(), MAX_TRAVERSAL_HOPS + 1);
        assert_eq!(clamped_e.len(), MAX_TRAVERSAL_HOPS);
        let clamped_ids: HashSet<&str> = clamped_n.iter().map(|e| e.id.as_str()).collect();
        assert!(clamped_ids.contains("c6"));
        assert!(!clamped_ids.contains("c7"));

        // find_shortest_path: max_hops == 0 finds self only, not 1-hop neighbor.
        let same_zero = find_shortest_path(&snap, "ChainNode0", "ChainNode0", 0);
        assert!(same_zero.found);
        assert_eq!(same_zero.hops, 0);

        let one_hop_zero = find_shortest_path(&snap, "ChainNode0", "ChainNode1", 0);
        assert!(!one_hop_zero.found);

        // Huge max_hops in find_shortest_path is clamped to MAX_TRAVERSAL_HOPS (6).
        let within_cap = find_shortest_path(&snap, "ChainNode0", "ChainNode6", usize::MAX);
        assert!(within_cap.found);
        assert_eq!(within_cap.hops, MAX_TRAVERSAL_HOPS);

        let beyond_cap = find_shortest_path(&snap, "ChainNode0", "ChainNode9", usize::MAX);
        assert!(!beyond_cap.found);
        assert!(beyond_cap.explanation_en.contains("6 hops"));

        // Extreme limit == 0 and limit == usize::MAX handling across query/export APIs.
        assert!(resolve_entity_ids(&snap, "ChainNode", 0).is_empty());
        assert_eq!(resolve_entity_ids(&snap, "ChainNode", usize::MAX).len(), 10);
        assert!(find_bridge_entities(&snap, 0).is_empty());
        assert!(find_bridge_entities(&snap, usize::MAX).is_empty());
        assert!(find_isolated_entities(&snap, 0).is_empty());
        assert!(find_isolated_entities(&snap, usize::MAX).is_empty());
        assert!(export_mermaid(&snap, 0).contains("Empty Knowledge Graph"));
        assert!(export_mermaid(&snap, usize::MAX).contains("ChainNode9"));
    }
}
