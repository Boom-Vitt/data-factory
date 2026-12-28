//! Incremental Knowledge Graph Patching for PanyaForge GraphRAG.
//!
//! Avoids O(N) full-corpus re-extraction when only a small set of documents are
//! added, modified, or removed: evicts stale entity/edge/claim contributions
//! belonging to affected documents, re-extracts only changed documents using
//! [`crate::graphrag::extractor::extract_from_document_and_chunks`], merges
//! canonical IDs matching [`crate::graphrag::graph::build_graph_snapshot`],
//! recomputes node degrees and weighted PageRank, and refreshes hierarchical
//! communities.

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

use crate::brain::ingest::{load_chunks, load_documents};
use crate::brain::types::{
    BrainChunk, BrainDocument, EntityType, GraphClaim, GraphEdge, GraphEntity,
    KnowledgeGraphSnapshot,
};
use crate::config::{truncate_chars, StorePaths};
use crate::graphrag::extractor::{
    canonicalize_entity_key, extract_from_document_and_chunks, ExtractedEdge,
};
use crate::graphrag::{community, graph};

const GRAPH_SCHEMA_VERSION: u32 = 1;
const DEFAULT_PAGERANK_ITERATIONS: usize = 20;
const DEFAULT_PAGERANK_DAMPING: f64 = 0.85;
const DEFAULT_COMMUNITY_ITERATIONS: usize = 20;
const MAX_EDGE_EVIDENCE: usize = 5;
const MAX_EVIDENCE_CHARS: usize = 240;
const MAX_DESCRIPTION_CHARS: usize = 300;
const MIN_SAFE_EDGE_WEIGHT: f64 = 1.0e-9;
const MAX_SAFE_EDGE_WEIGHT: f64 = 1.0e9;

type EdgeTriple = (String, String, String);
type ClaimDedupKey = (String, String, String, String);

/// Summary report returned after an incremental knowledge graph patch or full-rebuild fallback.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GraphPatchReport {
    pub docs_patched: usize,
    pub docs_removed: usize,
    pub entities_added: usize,
    pub entities_updated: usize,
    pub entities_removed: usize,
    pub edges_added: usize,
    pub edges_removed: usize,
    pub claims_removed: usize,
    pub claims_added: usize,
    pub total_entities: usize,
    pub total_edges: usize,
    pub total_communities: usize,
    pub full_rebuild_fallback: bool,
    pub elapsed_ms: u64,
}

/// Incrementally patch an existing `KnowledgeGraphSnapshot` for `changed_docs` and `removed_doc_ids`.
/// `all_chunks` contains current chunks (or at least chunks for `changed_docs`); stale chunk IDs
/// belonging to removed or replaced documents are evicted automatically.
pub fn patch_graph_snapshot(
    snapshot: &mut KnowledgeGraphSnapshot,
    changed_docs: &[BrainDocument],
    removed_doc_ids: &[String],
    all_chunks: &[BrainChunk],
) -> GraphPatchReport {
    let started = Instant::now();

    // 1. Collect deduplicated affected document IDs.
    let mut changed_by_id: BTreeMap<&str, &BrainDocument> = BTreeMap::new();
    let mut removed_set: HashSet<&str> = HashSet::new();
    for doc in changed_docs {
        let trimmed = doc.id.trim();
        if trimmed.is_empty() {
            continue;
        }
        if graph::is_skipped_skill_doc(doc) {
            removed_set.insert(trimmed);
        } else {
            changed_by_id.insert(trimmed, doc);
        }
    }

    for doc_id in removed_doc_ids {
        let trimmed = doc_id.trim();
        if !trimmed.is_empty() {
            changed_by_id.remove(trimmed);
            removed_set.insert(trimmed);
        }
    }

    let mut affected_doc_ids: HashSet<&str> =
        HashSet::with_capacity(changed_by_id.len() + removed_set.len());
    affected_doc_ids.extend(changed_by_id.keys().copied());
    affected_doc_ids.extend(removed_set.iter().copied());

    if affected_doc_ids.is_empty() {
        return GraphPatchReport {
            total_entities: snapshot.entities.len(),
            total_edges: snapshot.edges.len(),
            total_communities: snapshot.communities.len(),
            elapsed_ms: elapsed_millis_u64(started),
            ..GraphPatchReport::default()
        };
    }

    let docs_patched = changed_by_id.len();
    let docs_removed = removed_set
        .iter()
        .copied()
        .filter(|id| !changed_by_id.contains_key(id))
        .count();

    // 2. Single pass over `all_chunks`: partition affected chunks, live untouched chunks,
    //    and grouped chunks for `changed_docs`. Seed `affected_chunk_ids` with affected doc IDs
    //    so chunkless fallback IDs (`source_chunk_id == doc.id`) are evicted cleanly.
    let mut affected_chunk_ids: HashSet<&str> = affected_doc_ids.iter().copied().collect();
    let mut untouched_live_chunk_ids: HashSet<&str> = HashSet::new();
    let mut untouched_chunk_doc_ids: HashSet<&str> = HashSet::new();
    let mut chunks_by_doc: HashMap<&str, Vec<&BrainChunk>> =
        HashMap::with_capacity(changed_by_id.len());

    for chunk in all_chunks {
        let doc_id = chunk.doc_id.trim();
        let chunk_id = chunk.id.as_str();
        if affected_doc_ids.contains(doc_id) {
            if !chunk_id.is_empty() {
                affected_chunk_ids.insert(chunk_id);
            }
            if changed_by_id.contains_key(doc_id) {
                chunks_by_doc.entry(doc_id).or_default().push(chunk);
            }
        } else if !doc_id.is_empty() {
            if !chunk_id.is_empty() {
                untouched_live_chunk_ids.insert(chunk_id);
            }
            untouched_chunk_doc_ids.insert(doc_id);
        }
    }

    // Collect surviving untouched doc IDs (exempted from `is_stale` so chunkless/omitted
    // untouched docs' fallback `source_chunk_id == doc.id` claims/edges are never evicted),
    // detect omitted chunked untouched docs, and track stale chunks even on shared entities.
    let mut surviving_untouched_doc_ids: HashSet<String> = HashSet::new();
    let mut extra_stale_chunk_ids: HashSet<String> = HashSet::new();
    let mut has_omitted_chunked_untouched_doc = false;

    for entity in &snapshot.entities {
        let mut has_untouched_doc = false;
        let mut has_affected_doc = false;
        let mut all_untouched_in_all_chunks = true;
        for doc_id in &entity.source_doc_ids {
            let trimmed = doc_id.trim();
            if trimmed.is_empty() {
                continue;
            }
            if affected_doc_ids.contains(trimmed) {
                has_affected_doc = true;
            } else {
                has_untouched_doc = true;
                surviving_untouched_doc_ids.insert(trimmed.to_string());
                if !untouched_chunk_doc_ids.contains(trimmed) {
                    all_untouched_in_all_chunks = false;
                }
            }
        }
        // Any affected entity whose surviving untouched docs (if any) are all represented in
        // `all_chunks` yields all its non-live, non-doc-fallback chunks as stale.
        if !entity.source_doc_ids.is_empty() && has_affected_doc && all_untouched_in_all_chunks {
            for chunk_id in &entity.source_chunk_ids {
                if !chunk_id.is_empty()
                    && !untouched_live_chunk_ids.contains(chunk_id.as_str())
                    && !entity.source_doc_ids.iter().any(|d| {
                        let dt = d.trim();
                        !affected_doc_ids.contains(dt) && dt == chunk_id.as_str()
                    })
                {
                    extra_stale_chunk_ids.insert(chunk_id.clone());
                }
            }
        } else if has_untouched_doc && !has_affected_doc && !all_untouched_in_all_chunks {
            for chunk_id in &entity.source_chunk_ids {
                if !chunk_id.is_empty()
                    && !untouched_live_chunk_ids.contains(chunk_id.as_str())
                    && !entity
                        .source_doc_ids
                        .iter()
                        .any(|d| d.trim() == chunk_id.as_str())
                {
                    has_omitted_chunked_untouched_doc = true;
                }
            }
        }
    }

    let all_chunks_covers_untouched = if surviving_untouched_doc_ids.is_empty() {
        true
    } else {
        !untouched_chunk_doc_ids.is_empty() && !has_omitted_chunked_untouched_doc
    };
    if all_chunks_covers_untouched {
        extra_stale_chunk_ids.clear();
    }

    let stale_chunks = StaleChunkTracker {
        affected_chunk_ids,
        untouched_live_chunk_ids,
        surviving_untouched_doc_ids,
        extra_stale_chunk_ids,
        all_chunks_covers_untouched,
    };

    // 3. Single-pass eviction + ingestion of surviving entities, edges, and claims into
    //    deterministic accumulators (eliminates separate retain + move scans and cloned key sets).
    let mut removed_entity_ids: HashSet<String> = HashSet::new();
    let mut removed_entity_keys: HashSet<String> = HashSet::new();
    let mut touched_entity_surviving_docs: HashMap<String, Vec<String>> = HashMap::new();
    let mut entities_removed = 0usize;
    let mut entity_accs: BTreeMap<String, EntityAccumulator> = BTreeMap::new();

    for mut entity in std::mem::take(&mut snapshot.entities) {
        let prev_doc_len = entity.source_doc_ids.len();
        entity.source_doc_ids.retain(|doc_id| {
            let trimmed = doc_id.trim();
            !trimmed.is_empty() && !affected_doc_ids.contains(trimmed)
        });
        let evicted_docs = prev_doc_len.saturating_sub(entity.source_doc_ids.len());

        let prev_chunk_len = entity.source_chunk_ids.len();
        entity
            .source_chunk_ids
            .retain(|chunk_id| !stale_chunks.is_stale(chunk_id.as_str()));
        let evicted_chunks = prev_chunk_len.saturating_sub(entity.source_chunk_ids.len());

        let should_drop = if prev_doc_len > 0 {
            entity.source_doc_ids.is_empty()
        } else {
            evicted_chunks > 0 && entity.source_chunk_ids.is_empty()
        };

        if should_drop {
            removed_entity_ids.insert(entity.id);
            let trimmed_key = entity.canonical_key.trim();
            if !trimmed_key.is_empty() {
                removed_entity_keys.insert(trimmed_key.to_string());
            }
            entities_removed += 1;
            continue;
        }

        if evicted_docs > 0 {
            entity.mention_count = entity
                .mention_count
                .saturating_sub(evicted_docs)
                .max(entity.source_doc_ids.len());
            touched_entity_surviving_docs.insert(entity.id.clone(), entity.source_doc_ids.clone());
        }

        let map_key = if !entity.canonical_key.trim().is_empty() {
            entity.canonical_key.trim().to_string()
        } else {
            let canon = canonicalize_entity_key(&entity.name);
            if canon.is_empty() {
                entity.id.clone()
            } else {
                canon
            }
        };
        entity_accs
            .entry(map_key.clone())
            .or_insert_with(|| EntityAccumulator::from_existing(entity, map_key));
    }

    let mut edges_removed = 0usize;
    let mut edge_accs: BTreeMap<EdgeTriple, EdgeAccumulator> = BTreeMap::new();
    for mut edge in std::mem::take(&mut snapshot.edges) {
        if removed_entity_ids.contains(&edge.source_id)
            || removed_entity_ids.contains(&edge.target_id)
        {
            edges_removed += 1;
            continue;
        }

        let prev_chunk_len = edge.source_chunk_ids.len();
        edge.source_chunk_ids
            .retain(|chunk_id| !stale_chunks.is_stale(chunk_id.as_str()));

        if prev_chunk_len > 0 && edge.source_chunk_ids.is_empty() {
            edges_removed += 1;
            continue;
        }

        // Pre-existing chunkless edges (`prev_chunk_len == 0`) whose endpoints were both
        // touched by affected docs and share no surviving untouched doc must be evicted.
        if prev_chunk_len == 0 {
            if let (Some(src_docs), Some(dst_docs)) = (
                touched_entity_surviving_docs.get(&edge.source_id),
                touched_entity_surviving_docs.get(&edge.target_id),
            ) {
                if !src_docs.iter().any(|d| dst_docs.contains(d)) {
                    edges_removed += 1;
                    continue;
                }
            }
        }

        if prev_chunk_len > 0 && edge.source_chunk_ids.len() < prev_chunk_len {
            let ratio = (edge.source_chunk_ids.len() as f64) / (prev_chunk_len as f64);
            edge.weight = sanitize_edge_weight(edge.weight * ratio);
        }

        let triple = (
            edge.source_id.clone(),
            edge.target_id.clone(),
            edge.relation.clone(),
        );
        edge_accs
            .entry(triple)
            .or_insert_with(|| EdgeAccumulator::from_existing(edge));
    }

    let mut claims_removed = 0usize;
    let mut claims_by_key: BTreeMap<ClaimDedupKey, GraphClaim> = BTreeMap::new();
    for mut claim in std::mem::take(&mut snapshot.claims) {
        let is_stale = removed_entity_ids.contains(&claim.subject_id)
            || removed_entity_keys.contains(&claim.subject_id)
            || (!claim.source_chunk_id.is_empty()
                && stale_chunks.is_stale(claim.source_chunk_id.as_str()));
        if is_stale {
            claims_removed += 1;
            continue;
        }
        if !claim.confidence.is_finite() {
            claim.confidence = 0.5;
        }
        let key = (
            claim.subject_id.clone(),
            claim.predicate.clone(),
            claim.object_text.clone(),
            claim.source_chunk_id.clone(),
        );
        claims_by_key.insert(key, claim);
    }

    // Release temporary eviction sets before running per-document extraction.
    drop(stale_chunks);
    drop(removed_entity_ids);
    drop(removed_entity_keys);
    drop(touched_entity_surviving_docs);

    // 4. Re-extract ONLY `changed_docs` and merge into surviving graph state.
    for doc_chunks in chunks_by_doc.values_mut() {
        doc_chunks.sort_by(|a, b| {
            a.chunk_index
                .cmp(&b.chunk_index)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    let mut entities_added = 0usize;
    let mut entities_updated = 0usize;
    let mut pending_extractions: Vec<PendingExtraction<'_>> =
        Vec::with_capacity(changed_by_id.len());

    for (&doc_id, &doc) in &changed_by_id {
        let doc_chunks: Vec<&BrainChunk> = chunks_by_doc
            .get(doc_id)
            .map(|v| {
                v.iter()
                    .copied()
                    .filter(|c| !graph::is_skipped_skill_chunk(c))
                    .collect()
            })
            .unwrap_or_default();
        let mut output = extract_from_document_and_chunks(doc, &doc_chunks);
        graph::augment_trusted_skill_extraction(doc, &mut output);

        let (doc_first_ts, doc_last_ts) = doc_timestamp_bounds(doc, &doc_chunks);
        let doc_ns = doc.namespace.trim();
        let chunk_lowers: Vec<DocChunkIndex<'_>> = doc_chunks
            .iter()
            .map(|c| DocChunkIndex {
                id: c.id.as_str(),
                namespace: c.namespace.trim(),
                text_lower: c.text.to_lowercase(),
            })
            .collect();
        let first_chunk = chunk_lowers.first();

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
            let name_lower = display_name.to_lowercase();
            let key_lower = raw_key.to_lowercase();

            let acc = match entity_accs.entry(raw_key) {
                Entry::Occupied(entry) => {
                    let acc = entry.into_mut();
                    if acc.existed_before && !acc.updated_in_patch {
                        acc.updated_in_patch = true;
                        entities_updated += 1;
                    }
                    acc.merge_display_name(&display_name);
                    acc.merge_entity_type(ent.entity_type);
                    acc
                }
                Entry::Vacant(entry) => {
                    entities_added += 1;
                    let key = entry.key().clone();
                    entry.insert(EntityAccumulator::new(key, display_name, ent.entity_type))
                }
            };

            acc.mention_count += 1;
            if let Some(alias) = ent.alias {
                acc.add_alias(&alias);
            }
            acc.merge_description(&ent.description);
            if !doc_ns.is_empty() {
                acc.namespaces.insert(doc_ns.to_string());
            }
            acc.source_doc_ids.insert(doc_id.to_string());

            let mut matched_any_chunk = false;
            for chunk_idx in &chunk_lowers {
                if chunk_idx.text_lower.contains(name_lower.as_str())
                    || chunk_idx.text_lower.contains(key_lower.as_str())
                {
                    acc.source_chunk_ids.insert(chunk_idx.id.to_string());
                    if !chunk_idx.namespace.is_empty() {
                        acc.namespaces.insert(chunk_idx.namespace.to_string());
                    }
                    matched_any_chunk = true;
                }
            }
            if !matched_any_chunk {
                if let Some(first) = first_chunk {
                    acc.source_chunk_ids.insert(first.id.to_string());
                    if !first.namespace.is_empty() {
                        acc.namespaces.insert(first.namespace.to_string());
                    }
                } else {
                    acc.source_chunk_ids.insert(doc_id.to_string());
                }
            }

            acc.update_timestamps(&doc_first_ts, &doc_last_ts);
        }

        // Match edge evidence to this document's chunks immediately so `chunk_lowers`
        // (full lowercased chunk text) is dropped per doc instead of retained across the batch.
        // Fall back to `doc_id` for chunkless documents so later edits/deletes cleanly evict them.
        let fallback_chunk_id = first_chunk.map_or(doc_id, |c| c.id);
        let mut pending_edges: Vec<PendingEdge<'_>> = Vec::with_capacity(output.edges.len());
        for edge in output.edges {
            let evidence_clean = edge.evidence.trim();
            let mut matched_chunk_ids: Vec<&str> = Vec::new();
            if !evidence_clean.is_empty() {
                let ev_probe = truncate_chars(evidence_clean, 48).to_lowercase();
                if !ev_probe.is_empty() {
                    for chunk_idx in &chunk_lowers {
                        if chunk_idx.text_lower.contains(ev_probe.as_str()) {
                            matched_chunk_ids.push(chunk_idx.id);
                        }
                    }
                }
            }
            if matched_chunk_ids.is_empty() {
                matched_chunk_ids.push(fallback_chunk_id);
            }
            pending_edges.push(PendingEdge {
                edge,
                matched_chunk_ids,
            });
        }

        pending_extractions.push(PendingExtraction {
            doc_first_ts,
            doc_last_ts,
            edges: pending_edges,
            claims: output.claims,
        });
    }

    let mut edges_added = 0usize;
    let mut claims_added = 0usize;

    for pending in pending_extractions {
        for pending_edge in pending.edges {
            let Some(source_id) =
                resolve_key_to_entity_id(&pending_edge.edge.source_key, &entity_accs)
            else {
                continue;
            };
            let Some(target_id) =
                resolve_key_to_entity_id(&pending_edge.edge.target_key, &entity_accs)
            else {
                continue;
            };
            if source_id == target_id {
                continue;
            }
            let relation = {
                let r = pending_edge.edge.relation.trim();
                if r.is_empty() {
                    "related_to".to_string()
                } else {
                    r.to_string()
                }
            };
            let weight = sanitize_edge_weight(pending_edge.edge.weight);

            let triple = (source_id.to_string(), target_id.to_string(), relation);
            let acc = match edge_accs.entry(triple) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    edges_added += 1;
                    let (src, dst, rel) = entry.key().clone();
                    entry.insert(EdgeAccumulator::new(src, dst, rel))
                }
            };

            acc.weight += weight;
            let evidence_clean = pending_edge.edge.evidence.trim();
            if !evidence_clean.is_empty() {
                let excerpt = truncate_chars(evidence_clean, MAX_EVIDENCE_CHARS);
                if acc.evidence.len() < MAX_EDGE_EVIDENCE && !acc.evidence.contains(&excerpt) {
                    acc.evidence.push(excerpt);
                }
            }
            for chunk_id in pending_edge.matched_chunk_ids {
                acc.source_chunk_ids.insert(chunk_id.to_string());
            }

            acc.update_timestamps(&pending.doc_first_ts, &pending.doc_last_ts);
        }

        for mut claim in pending.claims {
            if let Some(resolved_id) = resolve_key_to_entity_id(&claim.subject_id, &entity_accs) {
                claim.subject_id = resolved_id.to_string();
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
            match claims_by_key.entry(dedup_key) {
                Entry::Occupied(mut entry) => {
                    let existing = entry.get_mut();
                    if claim.confidence > existing.confidence {
                        existing.confidence = claim.confidence;
                    }
                    if !claim.timestamp.is_empty()
                        && (existing.timestamp.is_empty() || claim.timestamp > existing.timestamp)
                    {
                        existing.timestamp = claim.timestamp;
                    }
                }
                Entry::Vacant(entry) => {
                    claims_added += 1;
                    entry.insert(claim);
                }
            }
        }
    }

    // 5. Finalize edges, recompute node degrees, run weighted PageRank, and update communities.
    let mut degrees: HashMap<String, usize> = HashMap::new();
    let mut edges: Vec<GraphEdge> = edge_accs
        .into_values()
        .map(|acc| {
            if acc.source_id != acc.target_id {
                *degrees.entry(acc.source_id.clone()).or_insert(0) += 1;
                *degrees.entry(acc.target_id.clone()).or_insert(0) += 1;
            }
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
            .then_with(|| a.predicate.cmp(&b.predicate))
            .then_with(|| a.object_text.cmp(&b.object_text))
            .then_with(|| a.source_chunk_id.cmp(&b.source_chunk_id))
    });

    if snapshot.version == 0 {
        snapshot.version = GRAPH_SCHEMA_VERSION;
    }
    snapshot.built_at = Utc::now().to_rfc3339();
    snapshot.entities = entities;
    snapshot.edges = edges;
    snapshot.claims = claims;

    graph::compute_pagerank(
        snapshot,
        DEFAULT_PAGERANK_ITERATIONS,
        DEFAULT_PAGERANK_DAMPING,
    );
    snapshot.entities.sort_by(cmp_entities_by_rank);
    community::build_hierarchical_communities(snapshot, DEFAULT_COMMUNITY_ITERATIONS);

    GraphPatchReport {
        docs_patched,
        docs_removed,
        entities_added,
        entities_updated,
        entities_removed,
        edges_added,
        edges_removed,
        claims_removed,
        claims_added,
        total_entities: snapshot.entities.len(),
        total_edges: snapshot.edges.len(),
        total_communities: snapshot.communities.len(),
        full_rebuild_fallback: false,
        elapsed_ms: elapsed_millis_u64(started),
    }
}

/// Load persisted graph (falling back to full build if missing), patch changed/removed docs,
/// re-run fast PageRank + community update, save atomically, and return `GraphPatchReport`.
pub fn patch_graph_for_changed_docs(
    paths: &StorePaths,
    changed_doc_ids: &[String],
    removed_doc_ids: &[String],
) -> Result<GraphPatchReport> {
    let started = Instant::now();
    paths.ensure_dirs()?;

    let Some(mut snapshot) = graph::load_graph(paths)? else {
        let docs = load_documents(paths)?;
        let chunks = load_chunks(paths)?;
        let mut snapshot = graph::build_graph_snapshot(&docs, &chunks);
        community::build_hierarchical_communities(&mut snapshot, DEFAULT_COMMUNITY_ITERATIONS);
        graph::save_graph(paths, &snapshot)?;
        if crate::graphrag::hippo::hippo_dual_graph_path(paths).exists() {
            crate::graphrag::hippo::build_and_save_hippo_dual_graph(paths)?;
        }

        return Ok(GraphPatchReport {
            docs_patched: docs.len(),
            docs_removed: 0,
            entities_added: snapshot.entities.len(),
            entities_updated: 0,
            entities_removed: 0,
            edges_added: snapshot.edges.len(),
            edges_removed: 0,
            claims_removed: 0,
            claims_added: snapshot.claims.len(),
            total_entities: snapshot.entities.len(),
            total_edges: snapshot.edges.len(),
            total_communities: snapshot.communities.len(),
            full_rebuild_fallback: true,
            elapsed_ms: elapsed_millis_u64(started),
        });
    };

    let changed_id_set: HashSet<&str> = changed_doc_ids
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let removed_ids_clean: Vec<String> = removed_doc_ids
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect::<BTreeSet<&str>>()
        .into_iter()
        .map(ToString::to_string)
        .collect();

    if changed_id_set.is_empty() && removed_ids_clean.is_empty() {
        return Ok(GraphPatchReport {
            total_entities: snapshot.entities.len(),
            total_edges: snapshot.edges.len(),
            total_communities: snapshot.communities.len(),
            elapsed_ms: elapsed_millis_u64(started),
            ..GraphPatchReport::default()
        });
    }

    // Filter changed docs and drop the full documents corpus before loading chunks so both
    // full-corpus vectors are never resident simultaneously (and skip documents on delete-only).
    let changed_docs: Vec<BrainDocument> = if changed_id_set.is_empty() {
        Vec::new()
    } else {
        load_documents(paths)?
            .into_iter()
            .filter(|doc| changed_id_set.contains(doc.id.trim()))
            .collect()
    };

    if changed_docs.is_empty() && removed_ids_clean.is_empty() {
        return Ok(GraphPatchReport {
            total_entities: snapshot.entities.len(),
            total_edges: snapshot.edges.len(),
            total_communities: snapshot.communities.len(),
            elapsed_ms: elapsed_millis_u64(started),
            ..GraphPatchReport::default()
        });
    }

    let chunks = load_chunks(paths)?;

    let mut report =
        patch_graph_snapshot(&mut snapshot, &changed_docs, &removed_ids_clean, &chunks);
    if report.docs_patched > 0 || report.docs_removed > 0 {
        graph::save_graph(paths, &snapshot)?;
        if crate::graphrag::hippo::hippo_dual_graph_path(paths).exists() {
            crate::graphrag::hippo::patch_hippo_dual_graph_for_docs(
                paths,
                changed_doc_ids,
                removed_doc_ids,
            )?;
        }
    }
    report.elapsed_ms = elapsed_millis_u64(started);
    Ok(report)
}

// ============================================================================
// Internal Helpers
// ============================================================================

struct DocChunkIndex<'a> {
    id: &'a str,
    namespace: &'a str,
    text_lower: String,
}

struct PendingEdge<'a> {
    edge: ExtractedEdge,
    matched_chunk_ids: Vec<&'a str>,
}

struct PendingExtraction<'a> {
    doc_first_ts: String,
    doc_last_ts: String,
    edges: Vec<PendingEdge<'a>>,
    claims: Vec<GraphClaim>,
}

struct StaleChunkTracker<'a> {
    affected_chunk_ids: HashSet<&'a str>,
    untouched_live_chunk_ids: HashSet<&'a str>,
    surviving_untouched_doc_ids: HashSet<String>,
    extra_stale_chunk_ids: HashSet<String>,
    all_chunks_covers_untouched: bool,
}

impl StaleChunkTracker<'_> {
    #[inline]
    fn is_stale(&self, chunk_id: &str) -> bool {
        if chunk_id.is_empty() {
            return false;
        }
        if self.affected_chunk_ids.contains(chunk_id) {
            return true;
        }
        if self.untouched_live_chunk_ids.contains(chunk_id)
            || self.surviving_untouched_doc_ids.contains(chunk_id)
        {
            return false;
        }
        if self.all_chunks_covers_untouched {
            true
        } else {
            self.extra_stale_chunk_ids.contains(chunk_id)
        }
    }
}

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
    existed_before: bool,
    updated_in_patch: bool,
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
            existed_before: false,
            updated_in_patch: false,
        }
    }

    fn from_existing(entity: GraphEntity, canonical_key: String) -> Self {
        Self {
            id: entity.id,
            name: entity.name,
            canonical_key,
            entity_type: entity.entity_type,
            aliases: entity.aliases.into_iter().collect(),
            description: entity.description,
            namespaces: entity.namespaces.into_iter().collect(),
            source_doc_ids: entity.source_doc_ids.into_iter().collect(),
            source_chunk_ids: entity.source_chunk_ids.into_iter().collect(),
            mention_count: entity.mention_count,
            first_seen: entity.first_seen,
            last_seen: entity.last_seen,
            existed_before: true,
            updated_in_patch: false,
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

    fn from_existing(mut edge: GraphEdge) -> Self {
        edge.evidence.truncate(MAX_EDGE_EVIDENCE);
        Self {
            id: edge.id,
            source_id: edge.source_id,
            target_id: edge.target_id,
            relation: edge.relation,
            weight: sanitize_edge_weight(edge.weight),
            evidence: edge.evidence,
            source_chunk_ids: edge.source_chunk_ids.into_iter().collect(),
            first_seen: edge.first_seen,
            last_seen: edge.last_seen,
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
            weight: sanitize_edge_weight(self.weight),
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

fn resolve_key_to_entity_id<'a>(
    raw_key: &str,
    entity_accs: &'a BTreeMap<String, EntityAccumulator>,
) -> Option<&'a str> {
    let trimmed = raw_key.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(acc) = entity_accs.get(trimmed) {
        return Some(acc.id.as_str());
    }
    let canon = canonicalize_entity_key(trimmed);
    if canon.is_empty() {
        return None;
    }
    entity_accs.get(&canon).map(|acc| acc.id.as_str())
}

fn doc_timestamp_bounds(doc: &BrainDocument, chunks: &[&BrainChunk]) -> (String, String) {
    let mut first = String::new();
    let mut last = String::new();
    update_ts_bounds(
        &mut first,
        &mut last,
        doc.created_at.trim(),
        doc.updated_at.trim(),
    );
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

fn elapsed_millis_u64(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::types::BrainDocKind;
    use tempfile::tempdir;

    fn make_doc(id: &str, title: &str, content: &str, updated_at: &str) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "engineering".to_string(),
            source: "unit-test".to_string(),
            source_path: None,
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            updated_at: updated_at.to_string(),
            content_hash: format!("hash-{id}-{updated_at}"),
            metadata: BTreeMap::new(),
        }
    }

    fn make_chunk(chunk_id: &str, doc: &BrainDocument, text: &str) -> BrainChunk {
        BrainChunk {
            id: chunk_id.to_string(),
            doc_id: doc.id.clone(),
            doc_title: doc.title.clone(),
            kind: doc.kind,
            namespace: doc.namespace.clone(),
            source: doc.source.clone(),
            source_path: None,
            section: "Overview".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 24,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: doc.updated_at.clone(),
            content_hash: format!("chash-{chunk_id}"),
        }
    }

    fn write_store_corpus(paths: &StorePaths, docs: &[BrainDocument], chunks: &[BrainChunk]) {
        paths.ensure_dirs().unwrap();
        let mut doc_lines = String::new();
        for doc in docs {
            doc_lines.push_str(&serde_json::to_string(doc).unwrap());
            doc_lines.push('\n');
        }
        std::fs::write(documents_file(paths), doc_lines).unwrap();

        let mut chunk_lines = String::new();
        for chunk in chunks {
            chunk_lines.push_str(&serde_json::to_string(chunk).unwrap());
            chunk_lines.push('\n');
        }
        std::fs::write(chunks_file(paths), chunk_lines).unwrap();
    }

    #[test]
    fn test_patch_add_new_doc_matches_full_build_entities_and_edges() {
        let doc1 = make_doc(
            "doc-1",
            "Rust Backend",
            "PanyaForge uses Rust and Axum for fast local HTTP serving.",
            "2026-02-01T00:00:00Z",
        );
        let c1 = make_chunk("chk-doc1-0", &doc1, &doc1.content);

        let doc2 = make_doc(
            "doc-2",
            "Local Models",
            "PanyaForge uses Ollama for local inference and embeddings.",
            "2026-02-02T00:00:00Z",
        );
        let c2 = make_chunk("chk-doc2-0", &doc2, &doc2.content);

        let doc3 = make_doc(
            "doc-3",
            "Graph Search",
            "PanyaForge implements GraphRAG with SQLite and Tokio. Decision: PanyaForge uses GraphRAG for multi-hop search.",
            "2026-02-03T00:00:00Z",
        );
        let c3 = make_chunk("chk-doc3-0", &doc3, &doc3.content);

        let mut patched = graph::build_graph_snapshot(&[doc1.clone(), doc2.clone()], &[c1.clone(), c2.clone()]);
        community::build_hierarchical_communities(&mut patched, DEFAULT_COMMUNITY_ITERATIONS);

        let all_chunks = vec![c1, c2, c3];
        let report = patch_graph_snapshot(&mut patched, std::slice::from_ref(&doc3), &[], &all_chunks);

        let mut full = graph::build_graph_snapshot(&[doc1, doc2, doc3], &all_chunks);
        community::build_hierarchical_communities(&mut full, DEFAULT_COMMUNITY_ITERATIONS);

        assert_eq!(report.docs_patched, 1);
        assert_eq!(report.docs_removed, 0);
        assert!(!report.full_rebuild_fallback);
        assert!(report.entities_added > 0);
        assert!(report.entities_updated > 0);
        assert_eq!(report.entities_removed, 0);
        assert!(report.edges_added > 0);
        assert_eq!(report.edges_removed, 0);
        assert!(report.claims_added > 0);
        assert_eq!(report.total_entities, full.entities.len());
        assert_eq!(report.total_edges, full.edges.len());
        assert_eq!(report.total_communities, full.communities.len());

        let patched_entities: BTreeMap<String, &GraphEntity> = patched
            .entities
            .iter()
            .map(|e| (e.id.clone(), e))
            .collect();
        let full_entities: BTreeMap<String, &GraphEntity> =
            full.entities.iter().map(|e| (e.id.clone(), e)).collect();

        assert_eq!(patched_entities.len(), full_entities.len());
        for (id, full_ent) in &full_entities {
            let pat_ent = patched_entities
                .get(id)
                .unwrap_or_else(|| panic!("missing entity {id} ({}) in patched snapshot", full_ent.canonical_key));
            assert_eq!(pat_ent.canonical_key, full_ent.canonical_key);
            assert_eq!(pat_ent.entity_type, full_ent.entity_type);
            assert_eq!(pat_ent.source_doc_ids, full_ent.source_doc_ids);
            assert_eq!(pat_ent.source_chunk_ids, full_ent.source_chunk_ids);
            assert_eq!(pat_ent.degree, full_ent.degree);
            assert!((pat_ent.pagerank - full_ent.pagerank).abs() < 1e-9);
        }

        let patched_edges: BTreeMap<String, &GraphEdge> =
            patched.edges.iter().map(|e| (e.id.clone(), e)).collect();
        let full_edges: BTreeMap<String, &GraphEdge> =
            full.edges.iter().map(|e| (e.id.clone(), e)).collect();

        assert_eq!(patched_edges.len(), full_edges.len());
        for (id, full_edge) in &full_edges {
            let pat_edge = patched_edges
                .get(id)
                .unwrap_or_else(|| panic!("missing edge {id} ({}) in patched snapshot", full_edge.relation));
            assert_eq!(pat_edge.source_id, full_edge.source_id);
            assert_eq!(pat_edge.target_id, full_edge.target_id);
            assert_eq!(pat_edge.relation, full_edge.relation);
            assert_eq!(pat_edge.source_chunk_ids, full_edge.source_chunk_ids);
            assert!((pat_edge.weight - full_edge.weight).abs() < 1e-9);
        }
    }

    #[test]
    fn test_patch_modify_doc_replaces_old_relations_and_keeps_untouched_docs() {
        let doc1 = make_doc(
            "doc-1",
            "Web Stack",
            "Axum uses Rust for concurrent API routing.",
            "2026-02-01T00:00:00Z",
        );
        let c1 = make_chunk("chk-doc1-0", &doc1, &doc1.content);

        let doc2_v1 = make_doc(
            "doc-2",
            "Inference Runtime",
            "PanyaForge uses Ollama for local inference. Decision: PanyaForge uses Ollama for embeddings.",
            "2026-02-02T00:00:00Z",
        );
        let c2_v1 = make_chunk("chk-doc2-v1", &doc2_v1, &doc2_v1.content);

        let mut snapshot =
            graph::build_graph_snapshot(&[doc1.clone(), doc2_v1], &[c1.clone(), c2_v1]);
        community::build_hierarchical_communities(&mut snapshot, DEFAULT_COMMUNITY_ITERATIONS);

        assert!(snapshot.entities.iter().any(|e| e.canonical_key == "ollama"));
        assert!(snapshot.entities.iter().any(|e| e.canonical_key == "rust"));
        assert!(snapshot.entities.iter().any(|e| e.canonical_key == "axum"));
        assert!(snapshot
            .claims
            .iter()
            .any(|c| c.source_chunk_id == "chk-doc2-v1"));

        let doc2_v2 = make_doc(
            "doc-2",
            "Inference Runtime",
            "PanyaForge uses vLLM for high-throughput serving. Decision: PanyaForge uses vLLM for batching.",
            "2026-02-05T00:00:00Z",
        );
        let c2_v2 = make_chunk("chk-doc2-v2", &doc2_v2, &doc2_v2.content);

        let report = patch_graph_snapshot(&mut snapshot, &[doc2_v2], &[], &[c1, c2_v2]);

        assert_eq!(report.docs_patched, 1);
        assert_eq!(report.docs_removed, 0);
        assert!(report.entities_removed > 0);
        assert!(report.edges_removed > 0);
        assert!(report.edges_added > 0);
        assert!(report.claims_removed > 0);
        assert!(report.claims_added > 0);

        // Old Ollama entity and v1 claims must be replaced by vLLM.
        assert!(!snapshot.entities.iter().any(|e| e.canonical_key == "ollama"));
        assert!(snapshot.entities.iter().any(|e| e.canonical_key == "vllm"));
        assert!(snapshot
            .claims
            .iter()
            .all(|c| c.source_chunk_id != "chk-doc2-v1"));
        assert!(snapshot
            .claims
            .iter()
            .any(|c| c.source_chunk_id == "chk-doc2-v2"));

        // Untouched doc-1 entities and edges must remain intact.
        let rust_ent = snapshot
            .entities
            .iter()
            .find(|e| e.canonical_key == "rust")
            .expect("untouched Rust entity must survive");
        let axum_ent = snapshot
            .entities
            .iter()
            .find(|e| e.canonical_key == "axum")
            .expect("untouched Axum entity must survive");
        assert_eq!(rust_ent.source_doc_ids, vec!["doc-1".to_string()]);
        assert_eq!(axum_ent.source_doc_ids, vec!["doc-1".to_string()]);
        assert!(snapshot.edges.iter().any(|e| {
            (e.source_id == rust_ent.id && e.target_id == axum_ent.id)
                || (e.source_id == axum_ent.id && e.target_id == rust_ent.id)
        }));

        let pr_sum: f64 = snapshot.entities.iter().map(|e| e.pagerank).sum();
        assert!((pr_sum - 1.0).abs() < 1e-6);
        assert!(!snapshot.communities.is_empty());
    }

    #[test]
    fn test_patch_remove_doc_evicts_exclusive_entities_edges_and_claims_while_keeping_shared() {
        let doc1 = make_doc(
            "doc-1",
            "Core Indexing",
            "PanyaForge uses Rust for indexing. Decision: PanyaForge keeps Rust offline.",
            "2026-02-01T00:00:00Z",
        );
        let c1 = make_chunk("chk-doc1-0", &doc1, &doc1.content);

        let doc2 = make_doc(
            "doc-2",
            "Local Serving",
            "PanyaForge uses Ollama for local inference. Decision: Ollama serves local weights.",
            "2026-02-02T00:00:00Z",
        );
        let c2 = make_chunk("chk-doc2-0", &doc2, &doc2.content);

        let mut snapshot =
            graph::build_graph_snapshot(&[doc1, doc2], &[c1.clone(), c2]);
        community::build_hierarchical_communities(&mut snapshot, DEFAULT_COMMUNITY_ITERATIONS);

        let panya_before = snapshot
            .entities
            .iter()
            .find(|e| e.canonical_key == "panyaforge")
            .expect("PanyaForge should exist before removal");
        assert_eq!(panya_before.source_doc_ids.len(), 2);
        assert!(snapshot.entities.iter().any(|e| e.canonical_key == "ollama"));
        assert!(snapshot
            .claims
            .iter()
            .any(|c| c.source_chunk_id == "chk-doc2-0"));

        let report = patch_graph_snapshot(&mut snapshot, &[], &["doc-2".to_string()], &[c1]);

        assert_eq!(report.docs_patched, 0);
        assert_eq!(report.docs_removed, 1);
        assert_eq!(report.entities_added, 0);
        assert!(report.entities_removed > 0);
        assert!(report.edges_removed > 0);
        assert!(report.claims_removed > 0);

        // Exclusive entities, edges, and claims from doc-2 are gone.
        assert!(!snapshot.entities.iter().any(|e| e.canonical_key == "ollama"));
        assert!(snapshot
            .claims
            .iter()
            .all(|c| c.source_chunk_id != "chk-doc2-0"));
        assert!(snapshot
            .edges
            .iter()
            .all(|e| e.source_chunk_ids.iter().all(|cid| cid != "chk-doc2-0")));

        // Shared entity PanyaForge survives with only doc-1 provenance.
        let panya_after = snapshot
            .entities
            .iter()
            .find(|e| e.canonical_key == "panyaforge")
            .expect("shared PanyaForge entity must survive");
        assert_eq!(panya_after.source_doc_ids, vec!["doc-1".to_string()]);
        assert!(panya_after
            .source_chunk_ids
            .iter()
            .all(|cid| cid != "chk-doc2-0"));

        // Exclusive doc-1 entity and claim survive intact.
        assert!(snapshot.entities.iter().any(|e| e.canonical_key == "rust"));
        assert!(snapshot
            .claims
            .iter()
            .any(|c| c.source_chunk_id == "chk-doc1-0"));
    }

    #[test]
    fn test_patch_empty_delta_is_noop_preserving_snapshot() {
        let doc1 = make_doc(
            "doc-1",
            "Core Indexing",
            "PanyaForge uses Rust and SQLite for local storage.",
            "2026-02-01T00:00:00Z",
        );
        let c1 = make_chunk("chk-doc1-0", &doc1, &doc1.content);

        let mut snapshot = graph::build_graph_snapshot(&[doc1], std::slice::from_ref(&c1));
        community::build_hierarchical_communities(&mut snapshot, DEFAULT_COMMUNITY_ITERATIONS);
        snapshot.built_at = "2026-01-01T00:00:00Z".to_string();

        let expected_entity_ids: Vec<String> =
            snapshot.entities.iter().map(|e| e.id.clone()).collect();
        let expected_edge_ids: Vec<String> = snapshot.edges.iter().map(|e| e.id.clone()).collect();
        let expected_comm_count = snapshot.communities.len();

        let report = patch_graph_snapshot(&mut snapshot, &[], &["   ".to_string()], &[c1]);

        assert_eq!(report.docs_patched, 0);
        assert_eq!(report.docs_removed, 0);
        assert_eq!(report.entities_added, 0);
        assert_eq!(report.entities_updated, 0);
        assert_eq!(report.entities_removed, 0);
        assert_eq!(report.edges_added, 0);
        assert_eq!(report.edges_removed, 0);
        assert_eq!(report.claims_removed, 0);
        assert_eq!(report.claims_added, 0);
        assert!(!report.full_rebuild_fallback);
        assert_eq!(report.total_entities, expected_entity_ids.len());
        assert_eq!(report.total_edges, expected_edge_ids.len());
        assert_eq!(report.total_communities, expected_comm_count);
        assert_eq!(snapshot.built_at, "2026-01-01T00:00:00Z");
        assert_eq!(
            snapshot
                .entities
                .iter()
                .map(|e| e.id.clone())
                .collect::<Vec<_>>(),
            expected_entity_ids
        );
        assert_eq!(
            snapshot
                .edges
                .iter()
                .map(|e| e.id.clone())
                .collect::<Vec<_>>(),
            expected_edge_ids
        );
    }

    #[test]
    fn test_patch_graph_for_changed_docs_fallback_when_no_snapshot_and_incremental_second_pass() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let doc1 = make_doc(
            "doc-1",
            "Core Runtime",
            "PanyaForge uses Rust and Tokio for async pipelines.",
            "2026-02-01T00:00:00Z",
        );
        let c1 = make_chunk("chk-doc1-0", &doc1, &doc1.content);
        write_store_corpus(&paths, std::slice::from_ref(&doc1), std::slice::from_ref(&c1));

        assert!(graph::load_graph(&paths).unwrap().is_none());

        // First pass: no persisted graph yet -> falls back to full build.
        let report1 =
            patch_graph_for_changed_docs(&paths, &["doc-1".to_string()], &[]).unwrap();
        assert!(report1.full_rebuild_fallback);
        assert_eq!(report1.docs_patched, 1);
        assert!(report1.total_entities > 0);
        let loaded1 = graph::load_graph(&paths)
            .unwrap()
            .expect("fallback should persist graph.json");
        assert!(loaded1.entities.iter().any(|e| e.canonical_key == "rust"));

        // Second pass: add doc-2 and incrementally patch without full rebuild.
        let doc2 = make_doc(
            "doc-2",
            "Serving Engine",
            "PanyaForge uses vLLM for high-throughput serving.",
            "2026-02-02T00:00:00Z",
        );
        let c2 = make_chunk("chk-doc2-0", &doc2, &doc2.content);
        write_store_corpus(
            &paths,
            &[doc1.clone(), doc2],
            &[c1.clone(), c2],
        );

        let report2 =
            patch_graph_for_changed_docs(&paths, &["doc-2".to_string()], &[]).unwrap();
        assert!(!report2.full_rebuild_fallback);
        assert_eq!(report2.docs_patched, 1);
        assert_eq!(report2.docs_removed, 0);
        assert!(report2.entities_added > 0);
        assert!(report2.total_entities > report1.total_entities);

        let loaded2 = graph::load_graph(&paths)
            .unwrap()
            .expect("incremental pass should persist graph.json");
        assert!(loaded2.entities.iter().any(|e| e.canonical_key == "rust"));
        assert!(loaded2.entities.iter().any(|e| e.canonical_key == "vllm"));

        // Third pass: remove doc-2 incrementally and verify persistence.
        write_store_corpus(&paths, &[doc1], &[c1]);
        let report3 =
            patch_graph_for_changed_docs(&paths, &[], &["doc-2".to_string()]).unwrap();
        assert!(!report3.full_rebuild_fallback);
        assert_eq!(report3.docs_patched, 0);
        assert_eq!(report3.docs_removed, 1);
        assert!(report3.entities_removed > 0);

        let loaded3 = graph::load_graph(&paths)
            .unwrap()
            .expect("removal pass should persist graph.json");
        assert!(loaded3.entities.iter().any(|e| e.canonical_key == "rust"));
        assert!(!loaded3.entities.iter().any(|e| e.canonical_key == "vllm"));
    }

    #[test]
    fn test_patch_graph_batch_50_docs_modify_and_delete_idempotent() {
        const SHARED_TOOLS: [&str; 5] = ["Rust", "SQLite", "Tokio", "Axum", "GraphRAG"];

        let dir_a = tempdir().unwrap();
        let dir_b = tempdir().unwrap();
        let paths_a = StorePaths::from_root(dir_a.path().to_path_buf());
        let paths_b = StorePaths::from_root(dir_b.path().to_path_buf());

        // Seed 50 initial documents with shared hub entities and doc-exclusive files/decisions.
        let mut initial_docs = Vec::with_capacity(50);
        let mut initial_chunks = Vec::with_capacity(50);
        for i in 0..50usize {
            let tool = SHARED_TOOLS[i % SHARED_TOOLS.len()];
            let doc = make_doc(
                &format!("doc-{i:02}"),
                &format!("Module {i:02}"),
                &format!(
                    "PanyaForge uses {tool} in src/mod_{i:02}.rs for stage {i:02}. \
                     Decision: PanyaForge integrates {tool} with src/mod_{i:02}.rs."
                ),
                "2026-02-01T00:00:00Z",
            );
            let chunk = make_chunk(&format!("chk-{i:02}-v1"), &doc, &doc.content);
            initial_docs.push(doc);
            initial_chunks.push(chunk);
        }

        write_store_corpus(&paths_a, &initial_docs, &initial_chunks);
        write_store_corpus(&paths_b, &initial_docs, &initial_chunks);

        let seed_a = patch_graph_for_changed_docs(&paths_a, &[], &[]).unwrap();
        let seed_b = patch_graph_for_changed_docs(&paths_b, &[], &[]).unwrap();
        assert!(seed_a.full_rebuild_fallback);
        assert!(seed_b.full_rebuild_fallback);
        assert_eq!(seed_a.docs_patched, 50);
        assert_eq!(seed_a.total_entities, seed_b.total_entities);
        assert_eq!(seed_a.total_edges, seed_b.total_edges);

        // Build multi-doc delta batch: modify 10 (00..10), delete 10 (10..20),
        // keep 30 untouched (20..50), and add 5 new docs (50..55).
        let mut next_docs = Vec::with_capacity(45);
        let mut next_chunks = Vec::with_capacity(45);
        let mut changed_ids = Vec::with_capacity(15);
        let mut removed_ids = Vec::with_capacity(10);

        for i in 0..10usize {
            let doc_id = format!("doc-{i:02}");
            let doc = make_doc(
                &doc_id,
                &format!("Module {i:02} v2"),
                &format!(
                    "PanyaForge uses vLLM in src/v2_mod_{i:02}.rs for serving {i:02}. \
                     Decision: PanyaForge serves vLLM via src/v2_mod_{i:02}.rs."
                ),
                "2026-03-01T00:00:00Z",
            );
            let chunk = make_chunk(&format!("chk-{i:02}-v2"), &doc, &doc.content);
            changed_ids.push(doc_id);
            next_docs.push(doc);
            next_chunks.push(chunk);
        }

        for i in 10..20usize {
            removed_ids.push(format!("doc-{i:02}"));
        }

        next_docs.extend_from_slice(&initial_docs[20..50]);
        next_chunks.extend_from_slice(&initial_chunks[20..50]);

        for i in 50..55usize {
            let doc_id = format!("doc-{i:02}");
            let doc = make_doc(
                &doc_id,
                &format!("Added Module {i:02}"),
                &format!(
                    "PanyaForge uses Ollama in src/new_mod_{i:02}.rs for local stage {i:02}. \
                     Decision: PanyaForge runs Ollama in src/new_mod_{i:02}.rs."
                ),
                "2026-03-02T00:00:00Z",
            );
            let chunk = make_chunk(&format!("chk-{i:02}-v1"), &doc, &doc.content);
            changed_ids.push(doc_id);
            next_docs.push(doc);
            next_chunks.push(chunk);
        }

        write_store_corpus(&paths_a, &next_docs, &next_chunks);
        write_store_corpus(&paths_b, &next_docs, &next_chunks);

        // Apply delta in forward order to store A and reversed order (with duplicates/whitespace)
        // to store B to prove deterministic counts and ordering.
        let mut changed_ids_rev = changed_ids.clone();
        changed_ids_rev.reverse();
        changed_ids_rev.push(format!("  {}  ", changed_ids[0]));
        let mut removed_ids_rev = removed_ids.clone();
        removed_ids_rev.reverse();
        removed_ids_rev.push(format!("  {}  ", removed_ids[0]));

        let report_a = patch_graph_for_changed_docs(&paths_a, &changed_ids, &removed_ids).unwrap();
        let report_b =
            patch_graph_for_changed_docs(&paths_b, &changed_ids_rev, &removed_ids_rev).unwrap();

        assert!(!report_a.full_rebuild_fallback);
        assert!(!report_b.full_rebuild_fallback);
        assert_eq!(report_a.docs_patched, 15);
        assert_eq!(report_a.docs_removed, 10);
        assert_eq!(report_b.docs_patched, 15);
        assert_eq!(report_b.docs_removed, 10);
        assert!(report_a.entities_removed >= 20);
        assert!(report_a.entities_added >= 15);
        assert!(report_a.edges_removed > 0);
        assert!(report_a.edges_added > 0);
        assert!(report_a.claims_removed > 0);
        assert!(report_a.claims_added > 0);
        assert_eq!(report_a.total_entities, report_b.total_entities);
        assert_eq!(report_a.total_edges, report_b.total_edges);
        assert_eq!(report_a.total_communities, report_b.total_communities);

        let snap_a = graph::load_graph(&paths_a)
            .unwrap()
            .expect("patched graph A must be persisted");
        let snap_b = graph::load_graph(&paths_b)
            .unwrap()
            .expect("patched graph B must be persisted");

        // Compare incremental result against a fresh full rebuild on the final 45-doc corpus.
        let mut full_snap = graph::build_graph_snapshot(&next_docs, &next_chunks);
        community::build_hierarchical_communities(&mut full_snap, DEFAULT_COMMUNITY_ITERATIONS);

        assert_eq!(snap_a.entities.len(), full_snap.entities.len());
        assert_eq!(snap_a.edges.len(), full_snap.edges.len());
        assert_eq!(snap_a.claims.len(), full_snap.claims.len());

        // Forward and reversed batch orders must produce byte-identical entity, edge, and claim order.
        let entity_ids_a: Vec<&str> = snap_a.entities.iter().map(|e| e.id.as_str()).collect();
        let entity_ids_b: Vec<&str> = snap_b.entities.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(entity_ids_a, entity_ids_b);

        let edge_ids_a: Vec<&str> = snap_a.edges.iter().map(|e| e.id.as_str()).collect();
        let edge_ids_b: Vec<&str> = snap_b.edges.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(edge_ids_a, edge_ids_b);

        let claim_ids_a: Vec<&str> = snap_a.claims.iter().map(|c| c.id.as_str()).collect();
        let claim_ids_b: Vec<&str> = snap_b.claims.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(claim_ids_a, claim_ids_b);

        // Verify stale entity, chunk, doc, and dangling-edge cleanup.
        let live_entity_ids: HashSet<&str> = entity_ids_a.iter().copied().collect();
        let live_keys: HashSet<&str> = snap_a
            .entities
            .iter()
            .map(|e| e.canonical_key.as_str())
            .collect();

        for i in 0..10usize {
            let old_key = canonicalize_entity_key(&format!("src/mod_{i:02}.rs"));
            let new_key = canonicalize_entity_key(&format!("src/v2_mod_{i:02}.rs"));
            let old_chunk = format!("chk-{i:02}-v1");
            assert!(!live_keys.contains(old_key.as_str()));
            assert!(live_keys.contains(new_key.as_str()));
            assert!(snap_a
                .edges
                .iter()
                .all(|e| e.source_chunk_ids.iter().all(|cid| cid.as_str() != old_chunk)));
            assert!(snap_a
                .claims
                .iter()
                .all(|c| c.source_chunk_id != old_chunk));
        }
        for i in 10..20usize {
            let deleted_key = canonicalize_entity_key(&format!("src/mod_{i:02}.rs"));
            let deleted_doc = format!("doc-{i:02}");
            let deleted_chunk = format!("chk-{i:02}-v1");
            assert!(!live_keys.contains(deleted_key.as_str()));
            assert!(snap_a
                .entities
                .iter()
                .all(|e| e.source_doc_ids.iter().all(|did| did.as_str() != deleted_doc)));
            assert!(snap_a.edges.iter().all(|e| {
                e.source_chunk_ids
                    .iter()
                    .all(|cid| cid.as_str() != deleted_chunk)
            }));
            assert!(snap_a
                .claims
                .iter()
                .all(|c| c.source_chunk_id != deleted_chunk));
        }
        for i in 20..50usize {
            let kept_key = canonicalize_entity_key(&format!("src/mod_{i:02}.rs"));
            assert!(live_keys.contains(kept_key.as_str()));
        }
        for i in 50..55usize {
            let added_key = canonicalize_entity_key(&format!("src/new_mod_{i:02}.rs"));
            assert!(live_keys.contains(added_key.as_str()));
        }
        assert!(snap_a.edges.iter().all(|e| {
            live_entity_ids.contains(e.source_id.as_str())
                && live_entity_ids.contains(e.target_id.as_str())
        }));

        let pr_sum: f64 = snap_a.entities.iter().map(|e| e.pagerank).sum();
        assert!((pr_sum - 1.0).abs() < 1e-6);

        // Running the same empty delta patch twice must be strictly idempotent.
        let empty1 = patch_graph_for_changed_docs(&paths_a, &[], &[]).unwrap();
        let empty2 = patch_graph_for_changed_docs(&paths_a, &[], &[]).unwrap();
        for empty_report in [&empty1, &empty2] {
            assert!(!empty_report.full_rebuild_fallback);
            assert_eq!(empty_report.docs_patched, 0);
            assert_eq!(empty_report.docs_removed, 0);
            assert_eq!(empty_report.entities_added, 0);
            assert_eq!(empty_report.entities_updated, 0);
            assert_eq!(empty_report.entities_removed, 0);
            assert_eq!(empty_report.edges_added, 0);
            assert_eq!(empty_report.edges_removed, 0);
            assert_eq!(empty_report.claims_removed, 0);
            assert_eq!(empty_report.claims_added, 0);
            assert_eq!(empty_report.total_entities, snap_a.entities.len());
            assert_eq!(empty_report.total_edges, snap_a.edges.len());
            assert_eq!(empty_report.total_communities, snap_a.communities.len());
        }

        let snap_after_empty = graph::load_graph(&paths_a)
            .unwrap()
            .expect("graph must still exist after empty patches");
        assert_eq!(snap_after_empty.built_at, snap_a.built_at);
        assert_eq!(
            snap_after_empty
                .entities
                .iter()
                .map(|e| e.id.as_str())
                .collect::<Vec<_>>(),
            entity_ids_a
        );
        assert_eq!(
            snap_after_empty
                .edges
                .iter()
                .map(|e| e.id.as_str())
                .collect::<Vec<_>>(),
            edge_ids_a
        );
        assert_eq!(
            snap_after_empty
                .claims
                .iter()
                .map(|c| c.id.as_str())
                .collect::<Vec<_>>(),
            claim_ids_a
        );
        assert_eq!(snap_after_empty.communities.len(), snap_a.communities.len());
    }
}
