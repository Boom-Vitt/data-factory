//! Incremental `O(Δ)` Neuro-Hippocampal Dual-Graph Patching.
//!
//! Avoids full-corpus rebuilds when a small subset of documents are added,
//! modified, or deleted: evicts stale passages, triples, containment edges, and
//! orphan phrases belonging to affected documents, re-extracts only changed
//! documents, merges deterministically, recomputes IDF weights and containment
//! edge weights, refreshes synonymy and bipartite adjacency, and persists
//! atomically to `graph/hippo_dual_graph.json`.

use anyhow::Result;
use chrono::Utc;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use crate::brain::ingest::{load_chunks, load_documents};
use crate::brain::types::{BrainChunk, BrainDocument, EntityType, KnowledgeGraphSnapshot};
use crate::config::StorePaths;

use super::adjacency::build_hippo_adjacency;
use super::builder::compute_dual_graph_stats;
use super::passage_nodes::{build_containment_edges, build_passage_nodes};
use super::persistence::{
    load_hippo_dual_graph, load_or_build_hippo_dual_graph_with_persist, save_hippo_dual_graph,
};
use super::phrase_index::{build_phrase_index, canonicalize_phrase, compute_idf};
use super::synonymy::build_synonymy_edges;
use super::triples::extract_hippo_triples;
use super::types::{
    HippoContainmentEdge, HippoPassageNode, HippoPatchReport, HippoPhraseNode, HippoTriple,
    HIPPO_DUAL_GRAPH_VERSION, MAX_HIPPO_CONTAINMENT_EDGES, MAX_HIPPO_PASSAGES, MAX_HIPPO_PHRASES,
    MAX_HIPPO_TRIPLES,
};

const TITLE_BOOST_MULTIPLIER: f64 = 1.35;
const MIN_CONTAINMENT_WEIGHT: f64 = 0.1;
const MAX_CONTAINMENT_WEIGHT: f64 = 20.0;

type TripleDedupKey = (String, String, String, String);

/// Incrementally patches the persisted Neuro-Hippocampal Dual-Graph for
/// `changed_doc_ids` and `deleted_doc_ids`.
///
/// - If no dual-graph exists yet on disk, builds and persists a fresh snapshot
///   via [`load_or_build_hippo_dual_graph_with_persist`] and reports the full
///   initial counts.
/// - If an existing dual-graph is present and no valid doc IDs were affected,
///   returns immediately without modifying disk state (idempotent no-op).
/// - Otherwise evicts affected passages, triples, containment edges, and
///   orphaned phrases; extracts only changed documents; merges deterministically;
///   recomputes `doc_freq` / `idf_weight`, synonymy edges, bipartite adjacency,
///   and stats; and saves atomically.
pub fn patch_hippo_dual_graph_for_docs(
    paths: &StorePaths,
    changed_doc_ids: &[String],
    deleted_doc_ids: &[String],
) -> Result<HippoPatchReport> {
    let started = Instant::now();

    let deleted_set: BTreeSet<String> = deleted_doc_ids
        .iter()
        .map(|id| id.trim())
        .filter(|id| !id.is_empty())
        .map(ToString::to_string)
        .collect();

    let changed_set: BTreeSet<String> = changed_doc_ids
        .iter()
        .map(|id| id.trim())
        .filter(|id| !id.is_empty() && !deleted_set.contains(*id))
        .map(ToString::to_string)
        .collect();

    let mut affected_doc_ids: BTreeSet<String> = BTreeSet::new();
    affected_doc_ids.extend(changed_set.iter().cloned());
    affected_doc_ids.extend(deleted_set.iter().cloned());

    let changed_clean: Vec<String> = changed_set.iter().cloned().collect();
    let deleted_clean: Vec<String> = deleted_set.iter().cloned().collect();

    let Some(mut existing) = load_hippo_dual_graph(paths)? else {
        let graph = load_or_build_hippo_dual_graph_with_persist(paths, true)?;
        return Ok(HippoPatchReport {
            changed_doc_ids: changed_clean,
            deleted_doc_ids: deleted_clean,
            passages_removed: 0,
            passages_added: graph.passages.len(),
            triples_removed: 0,
            triples_added: graph.triples.len(),
            phrases_after: graph.phrases.len(),
            synonym_edges_after: graph.synonym_edges.len(),
            elapsed_ms: elapsed_millis_u64(started),
        });
    };

    if affected_doc_ids.is_empty() {
        return Ok(HippoPatchReport {
            changed_doc_ids: Vec::new(),
            deleted_doc_ids: Vec::new(),
            passages_removed: 0,
            passages_added: 0,
            triples_removed: 0,
            triples_added: 0,
            phrases_after: existing.phrases.len(),
            synonym_edges_after: existing.synonym_edges.len(),
            elapsed_ms: elapsed_millis_u64(started),
        });
    }

    let all_docs = load_documents(paths)?;
    let superseded_doc_ids = collect_superseded_doc_ids(&all_docs);

    // 1. Evict all passages belonging to affected documents and refresh `is_superseded`
    //    on all surviving passages (including for delete-only patches).
    let mut removed_passage_ids: BTreeSet<String> = BTreeSet::new();
    let mut surviving_passages: Vec<HippoPassageNode> = Vec::with_capacity(existing.passages.len());
    let mut surviving_passage_ns: HashMap<String, String> =
        HashMap::with_capacity(existing.passages.len());
    let mut passages_removed = 0usize;

    for mut passage in std::mem::take(&mut existing.passages) {
        if affected_doc_ids.contains(passage.doc_id.trim()) {
            removed_passage_ids.insert(passage.id);
            passages_removed += 1;
        } else {
            passage.is_superseded = superseded_doc_ids.contains(passage.doc_id.trim());
            if !passage.namespace.trim().is_empty() {
                surviving_passage_ns.insert(passage.id.clone(), passage.namespace.clone());
            }
            surviving_passages.push(passage);
        }
    }

    // 2. Evict all triples tied to affected documents or removed passages.
    let mut surviving_triples: Vec<HippoTriple> = Vec::with_capacity(existing.triples.len());
    let mut surviving_triple_phrases: BTreeSet<String> = BTreeSet::new();
    let mut surviving_triple_phrase_ns: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut triples_removed = 0usize;

    for triple in std::mem::take(&mut existing.triples) {
        if affected_doc_ids.contains(triple.doc_id.trim())
            || removed_passage_ids.contains(&triple.passage_id)
        {
            triples_removed += 1;
        } else {
            surviving_triple_phrases.insert(triple.subject_id.clone());
            surviving_triple_phrases.insert(triple.object_id.clone());
            if !triple.namespace.trim().is_empty() {
                surviving_triple_phrase_ns
                    .entry(triple.subject_id.clone())
                    .or_default()
                    .insert(triple.namespace.clone());
                surviving_triple_phrase_ns
                    .entry(triple.object_id.clone())
                    .or_default()
                    .insert(triple.namespace.clone());
            }
            surviving_triples.push(triple);
        }
    }

    // 3. Evict all containment edges referencing removed passages.
    let mut surviving_containment: Vec<HippoContainmentEdge> =
        Vec::with_capacity(existing.containment_edges.len());
    for edge in std::mem::take(&mut existing.containment_edges) {
        if !removed_passage_ids.contains(&edge.passage_id) {
            surviving_containment.push(edge);
        }
    }

    // 4. Strip removed passages from surviving phrases and drop orphan phrases
    //    with zero remaining passages and zero remaining triples.
    let mut phrase_map: BTreeMap<String, HippoPhraseNode> = BTreeMap::new();
    for mut phrase in std::mem::take(&mut existing.phrases) {
        phrase
            .passage_ids
            .retain(|pid| !removed_passage_ids.contains(pid));
        sort_dedup_nonempty(&mut phrase.passage_ids);

        if phrase.passage_ids.is_empty() && !surviving_triple_phrases.contains(&phrase.id) {
            continue;
        }

        let mut derived_ns: BTreeSet<String> = BTreeSet::new();
        for pid in &phrase.passage_ids {
            if let Some(ns) = surviving_passage_ns.get(pid) {
                derived_ns.insert(ns.clone());
            }
        }
        if let Some(triple_ns) = surviving_triple_phrase_ns.get(&phrase.id) {
            derived_ns.extend(triple_ns.iter().cloned());
        }
        if !derived_ns.is_empty() {
            phrase.namespaces = derived_ns.into_iter().collect();
        } else {
            sort_dedup_nonempty(&mut phrase.namespaces);
        }
        phrase.degree = 0;

        merge_phrase_into_map(&mut phrase_map, phrase);
    }

    surviving_containment.retain(|edge| phrase_map.contains_key(&edge.phrase_id));
    for passage in &mut surviving_passages {
        passage
            .phrase_ids
            .retain(|pid| phrase_map.contains_key(pid));
        sort_dedup_nonempty(&mut passage.phrase_ids);
    }

    // 5 & 6. Load changed docs/chunks + current KG and extract ONLY for changed docs.
    let mut new_passages: Vec<HippoPassageNode> = Vec::new();
    let mut new_passage_ids: BTreeSet<String> = BTreeSet::new();
    let mut new_triples: Vec<HippoTriple> = Vec::new();
    let mut new_containment: Vec<HippoContainmentEdge> = Vec::new();

    if !changed_set.is_empty() {
        let changed_docs: Vec<BrainDocument> = all_docs
            .into_iter()
            .filter(|doc| {
                changed_set.contains(doc.id.trim())
                    && !crate::graphrag::graph::is_skipped_skill_doc(doc)
            })
            .collect();
        let allowed_changed_ids: BTreeSet<&str> =
            changed_docs.iter().map(|doc| doc.id.trim()).collect();

        let changed_chunks: Vec<BrainChunk> = load_chunks(paths)?
            .into_iter()
            .filter(|chunk| {
                allowed_changed_ids.contains(chunk.doc_id.trim())
                    && !crate::graphrag::graph::is_skipped_skill_chunk(chunk)
            })
            .collect();

        let persisted_kg = crate::graphrag::load_or_build_graph_read_only(paths)?;

        if !changed_chunks.is_empty() {
            new_passages = build_passage_nodes(&changed_docs, &changed_chunks, &superseded_doc_ids);
            new_passage_ids = new_passages.iter().map(|p| p.id.clone()).collect();

            let delta_kg = build_delta_kg(&changed_docs, &changed_chunks, &persisted_kg);

            let surviving_phrase_ids_before: BTreeSet<String> =
                phrase_map.keys().cloned().collect();
            let surviving_alias_map = build_alias_map_from_phrases(&phrase_map);

            let (raw_extracted_phrases, mut alias_to_phrase_id) =
                build_phrase_index(&delta_kg, &new_passages);

            let mut extracted_by_id: BTreeMap<String, HippoPhraseNode> = BTreeMap::new();
            let mut remapped_ids: HashMap<String, String> = HashMap::new();

            for ep in raw_extracted_phrases {
                if let Some(surviving_id) = surviving_alias_map.get(&ep.canonical) {
                    if surviving_id != &ep.id {
                        remapped_ids.insert(ep.id.clone(), surviving_id.clone());
                        if let Some(surviving) = phrase_map.get(surviving_id) {
                            let target = extracted_by_id
                                .entry(surviving_id.clone())
                                .or_insert_with(|| surviving.clone());
                            merge_alias_phrase_into_target(target, ep);
                            continue;
                        }
                    } else if let Some(surviving) = phrase_map.get(&ep.id) {
                        extracted_by_id
                            .entry(ep.id.clone())
                            .or_insert_with(|| surviving.clone());
                    }
                }
                merge_phrase_into_map(&mut extracted_by_id, ep);
            }

            if !remapped_ids.is_empty() {
                for target_id in alias_to_phrase_id.values_mut() {
                    if let Some(mapped) = remapped_ids.get(target_id.as_str()) {
                        *target_id = mapped.clone();
                    }
                }
            }

            // Seed surviving canonical + alias mappings before triple extraction and include
            // referenced surviving phrases so `extract_hippo_triples` reuses existing IDs.
            for (alias_key, target_id) in &surviving_alias_map {
                alias_to_phrase_id.insert(alias_key.clone(), target_id.clone());
            }
            for sid in collect_referenced_surviving_phrase_ids(
                &delta_kg,
                &new_passages,
                &surviving_alias_map,
            ) {
                if let std::collections::btree_map::Entry::Vacant(e) = extracted_by_id.entry(sid) {
                    if let Some(surviving) = phrase_map.get(e.key()) {
                        e.insert(surviving.clone());
                    }
                }
            }

            let mut extracted_phrases: Vec<HippoPhraseNode> =
                extracted_by_id.into_values().collect();
            new_triples = extract_hippo_triples(
                &delta_kg,
                &new_passages,
                &mut extracted_phrases,
                &mut alias_to_phrase_id,
            );

            for phrase in extracted_phrases {
                merge_phrase_into_map(&mut phrase_map, phrase);
            }

            // Build containment edges over `new_passages` against all known phrases
            // (surviving + newly extracted), including surviving `canonical` + `aliases`.
            let mut merged_alias_map = alias_to_phrase_id;
            for phrase in phrase_map.values() {
                if !phrase.canonical.is_empty() {
                    merged_alias_map
                        .entry(phrase.canonical.clone())
                        .or_insert_with(|| phrase.id.clone());
                }
            }
            for phrase in phrase_map.values() {
                let surf_canon = canonicalize_phrase(&phrase.surface);
                if !surf_canon.is_empty() {
                    merged_alias_map
                        .entry(surf_canon)
                        .or_insert_with(|| phrase.id.clone());
                }
                for alias in &phrase.aliases {
                    let alias_canon = canonicalize_phrase(alias);
                    if !alias_canon.is_empty() {
                        merged_alias_map
                            .entry(alias_canon)
                            .or_insert_with(|| phrase.id.clone());
                    }
                    let alias_trimmed = alias.trim();
                    if !alias_trimmed.is_empty() {
                        merged_alias_map
                            .entry(alias_trimmed.to_lowercase())
                            .or_insert_with(|| phrase.id.clone());
                    }
                }
            }

            let mut scan_phrases: Vec<HippoPhraseNode> = phrase_map.values().cloned().collect();
            new_containment =
                build_containment_edges(&mut scan_phrases, &mut new_passages, &merged_alias_map);

            let new_passage_ns: HashMap<&str, &str> = new_passages
                .iter()
                .map(|p| (p.id.as_str(), p.namespace.as_str()))
                .collect();

            for edge in &new_containment {
                if let Some(phrase) = phrase_map.get_mut(&edge.phrase_id) {
                    if !phrase.passage_ids.contains(&edge.passage_id) {
                        phrase.passage_ids.push(edge.passage_id.clone());
                    }
                    if let Some(&ns) = new_passage_ns.get(edge.passage_id.as_str()) {
                        let ns = ns.trim();
                        if !ns.is_empty() && !phrase.namespaces.iter().any(|n| n == ns) {
                            phrase.namespaces.push(ns.to_string());
                        }
                    }
                }
            }

            // Scan surviving passages ONLY for newly added phrases (O(Δ) in newly added phrases)
            // so earlier passages mentioning newly minted phrases gain containment links.
            let mut newly_added_phrases: Vec<HippoPhraseNode> = phrase_map
                .iter()
                .filter(|(id, _)| !surviving_phrase_ids_before.contains(*id))
                .map(|(_, phrase)| phrase.clone())
                .collect();
            if !newly_added_phrases.is_empty() && !surviving_passages.is_empty() {
                let newly_added_alias_map: BTreeMap<String, String> = merged_alias_map
                    .iter()
                    .filter(|(_, pid)| !surviving_phrase_ids_before.contains(*pid))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let retro_containment = build_containment_edges(
                    &mut newly_added_phrases,
                    &mut surviving_passages,
                    &newly_added_alias_map,
                );
                for edge in &retro_containment {
                    if let Some(phrase) = phrase_map.get_mut(&edge.phrase_id) {
                        if !phrase.passage_ids.contains(&edge.passage_id) {
                            phrase.passage_ids.push(edge.passage_id.clone());
                        }
                        if let Some(ns) = surviving_passage_ns.get(&edge.passage_id) {
                            let ns = ns.trim();
                            if !ns.is_empty() && !phrase.namespaces.iter().any(|n| n == ns) {
                                phrase.namespaces.push(ns.to_string());
                            }
                        }
                    }
                }
                new_containment.extend(retro_containment);
            }

            for triple in &new_triples {
                let ns = triple.namespace.trim();
                if !ns.is_empty() {
                    for pid in [&triple.subject_id, &triple.object_id] {
                        if let Some(phrase) = phrase_map.get_mut(pid) {
                            if !phrase.namespaces.iter().any(|n| n == ns) {
                                phrase.namespaces.push(ns.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    // Merge passages deterministically and enforce MAX_HIPPO_PASSAGES.
    let mut passage_map: BTreeMap<String, HippoPassageNode> = BTreeMap::new();
    for passage in surviving_passages {
        passage_map.insert(passage.id.clone(), passage);
    }
    for passage in new_passages {
        passage_map.insert(passage.id.clone(), passage);
    }
    let mut final_passages: Vec<HippoPassageNode> = passage_map.into_values().collect();
    if final_passages.len() > MAX_HIPPO_PASSAGES {
        final_passages.truncate(MAX_HIPPO_PASSAGES);
    }
    let final_passage_ids: BTreeSet<String> = final_passages.iter().map(|p| p.id.clone()).collect();
    let passages_added = final_passages
        .iter()
        .filter(|p| new_passage_ids.contains(&p.id))
        .count();

    // Merge triples deterministically, deduplicating by (subject_id, predicate, object_id, passage_id).
    let mut triple_map: BTreeMap<TripleDedupKey, HippoTriple> = BTreeMap::new();
    for triple in surviving_triples.into_iter().chain(new_triples) {
        if !final_passage_ids.contains(&triple.passage_id) {
            continue;
        }
        insert_dedup_triple(&mut triple_map, triple);
    }
    let mut final_triples: Vec<HippoTriple> = triple_map.into_values().collect();
    if final_triples.len() > MAX_HIPPO_TRIPLES {
        final_triples.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.id.cmp(&b.id))
                .then_with(|| a.passage_id.cmp(&b.passage_id))
        });
        final_triples.truncate(MAX_HIPPO_TRIPLES);
    }

    // Finalize phrases: strip any passages dropped by cap, drop orphans, recompute DF/IDF.
    let triple_phrase_ids: BTreeSet<String> = final_triples
        .iter()
        .flat_map(|t| [t.subject_id.clone(), t.object_id.clone()])
        .collect();

    let total_passages = final_passages.len();
    let mut final_phrases: Vec<HippoPhraseNode> = Vec::with_capacity(phrase_map.len());
    for mut phrase in phrase_map.into_values() {
        phrase
            .passage_ids
            .retain(|pid| final_passage_ids.contains(pid));
        sort_dedup_nonempty(&mut phrase.passage_ids);
        sort_dedup_nonempty(&mut phrase.namespaces);
        sort_dedup_nonempty(&mut phrase.aliases);
        phrase.aliases.retain(|a| a != &phrase.surface);

        if phrase.passage_ids.is_empty() && !triple_phrase_ids.contains(&phrase.id) {
            continue;
        }

        phrase.doc_freq = phrase.passage_ids.len();
        phrase.idf_weight = compute_idf(total_passages, phrase.doc_freq);
        phrase.degree = 0;
        final_phrases.push(phrase);
    }

    if final_phrases.len() > MAX_HIPPO_PHRASES {
        final_phrases.sort_by(|a, b| {
            b.doc_freq
                .cmp(&a.doc_freq)
                .then_with(|| a.id.cmp(&b.id))
        });
        final_phrases.truncate(MAX_HIPPO_PHRASES);
    }
    final_phrases.sort_by(|a, b| a.id.cmp(&b.id));

    let phrase_idf_by_id: HashMap<String, f64> = final_phrases
        .iter()
        .map(|p| (p.id.clone(), p.idf_weight))
        .collect();

    // Prune any triples whose endpoints were truncated by MAX_HIPPO_PHRASES.
    final_triples.retain(|t| {
        phrase_idf_by_id.contains_key(&t.subject_id) && phrase_idf_by_id.contains_key(&t.object_id)
    });
    final_triples.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| a.passage_id.cmp(&b.passage_id)));
    let triples_added = final_triples
        .iter()
        .filter(|t| new_passage_ids.contains(&t.passage_id))
        .count();

    // Merge containment edges deterministically and refresh weights using updated IDF.
    let mut containment_map: BTreeMap<(String, String), HippoContainmentEdge> = BTreeMap::new();
    for edge in surviving_containment.into_iter().chain(new_containment) {
        if !final_passage_ids.contains(&edge.passage_id) {
            continue;
        }
        let Some(&idf_weight) = phrase_idf_by_id.get(&edge.phrase_id) else {
            continue;
        };
        let key = (edge.phrase_id.clone(), edge.passage_id.clone());
        containment_map
            .entry(key)
            .and_modify(|existing_edge| {
                existing_edge.mentions = existing_edge.mentions.max(edge.mentions.max(1));
                existing_edge.in_title |= edge.in_title;
                existing_edge.weight =
                    containment_weight(existing_edge.mentions, idf_weight, existing_edge.in_title);
            })
            .or_insert_with(|| {
                let mentions = edge.mentions.max(1);
                HippoContainmentEdge {
                    phrase_id: edge.phrase_id,
                    passage_id: edge.passage_id,
                    weight: containment_weight(mentions, idf_weight, edge.in_title),
                    mentions,
                    in_title: edge.in_title,
                }
            });
    }

    let mut final_containment: Vec<HippoContainmentEdge> = containment_map.into_values().collect();
    if final_containment.len() > MAX_HIPPO_CONTAINMENT_EDGES {
        final_containment.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| a.phrase_id.cmp(&b.phrase_id))
                .then_with(|| a.passage_id.cmp(&b.passage_id))
        });
        final_containment.truncate(MAX_HIPPO_CONTAINMENT_EDGES);
    }
    final_containment.sort_by(|a, b| {
        a.phrase_id
            .cmp(&b.phrase_id)
            .then_with(|| a.passage_id.cmp(&b.passage_id))
            .then_with(|| b.weight.total_cmp(&a.weight))
    });

    // Synchronize passage.phrase_ids against final surviving phrases and containment edges.
    let mut passage_phrases: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(final_passages.len());
    for edge in &final_containment {
        passage_phrases
            .entry(edge.passage_id.as_str())
            .or_default()
            .insert(edge.phrase_id.as_str());
    }
    for passage in &mut final_passages {
        if let Some(linked) = passage_phrases.get(passage.id.as_str()) {
            passage.phrase_ids = linked.iter().map(|s| (*s).to_string()).collect();
        } else {
            passage.phrase_ids.clear();
        }
    }

    // Refresh synonymy edges, deterministic bipartite adjacency, built_at, stats, and persist.
    let synonym_edges = build_synonymy_edges(&final_phrases);
    let adjacency = build_hippo_adjacency(
        &mut final_phrases,
        &final_passages,
        &final_triples,
        &synonym_edges,
        &final_containment,
    );

    existing.version = HIPPO_DUAL_GRAPH_VERSION;
    existing.built_at = Utc::now().to_rfc3339();
    existing.phrases = final_phrases;
    existing.passages = final_passages;
    existing.triples = final_triples;
    existing.synonym_edges = synonym_edges;
    existing.containment_edges = final_containment;
    existing.adjacency = adjacency;

    let elapsed_ms = elapsed_millis_u64(started);
    existing.stats = compute_dual_graph_stats(&existing, elapsed_ms);

    save_hippo_dual_graph(paths, &existing)?;

    Ok(HippoPatchReport {
        changed_doc_ids: changed_clean,
        deleted_doc_ids: deleted_clean,
        passages_removed,
        passages_added,
        triples_removed,
        triples_added,
        phrases_after: existing.phrases.len(),
        synonym_edges_after: existing.synonym_edges.len(),
        elapsed_ms: elapsed_millis_u64(started),
    })
}

fn build_alias_map_from_phrases(
    phrase_map: &BTreeMap<String, HippoPhraseNode>,
) -> BTreeMap<String, String> {
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    for phrase in phrase_map.values() {
        if !phrase.canonical.is_empty() {
            map.insert(phrase.canonical.clone(), phrase.id.clone());
        }
    }
    for phrase in phrase_map.values() {
        let surf_canon = canonicalize_phrase(&phrase.surface);
        if !surf_canon.is_empty() {
            map.entry(surf_canon)
                .or_insert_with(|| phrase.id.clone());
        }
        for alias in &phrase.aliases {
            let alias_canon = canonicalize_phrase(alias);
            if !alias_canon.is_empty() {
                map.entry(alias_canon)
                    .or_insert_with(|| phrase.id.clone());
            }
        }
    }
    map
}

fn merge_alias_phrase_into_target(target: &mut HippoPhraseNode, incoming: HippoPhraseNode) {
    if !incoming.surface.trim().is_empty() && incoming.surface != target.surface {
        target.aliases.push(incoming.surface);
    }
    target.aliases.extend(incoming.aliases);
    target.namespaces.extend(incoming.namespaces);
    target.passage_ids.extend(incoming.passage_ids);
    sort_dedup_nonempty(&mut target.aliases);
    target.aliases.retain(|a| a != &target.surface);
    sort_dedup_nonempty(&mut target.namespaces);
    sort_dedup_nonempty(&mut target.passage_ids);
}

fn collect_referenced_surviving_phrase_ids(
    delta_kg: &KnowledgeGraphSnapshot,
    new_passages: &[HippoPassageNode],
    surviving_alias_map: &BTreeMap<String, String>,
) -> BTreeSet<String> {
    fn match_alias(
        raw: &str,
        surviving_alias_map: &BTreeMap<String, String>,
        ids: &mut BTreeSet<String>,
    ) {
        let canon = canonicalize_phrase(raw);
        if !canon.is_empty() {
            if let Some(pid) = surviving_alias_map.get(&canon) {
                ids.insert(pid.clone());
            }
        }
    }

    fn strip_entity_prefix(raw: &str) -> &str {
        let trimmed = raw.trim();
        trimmed
            .strip_prefix("phrase:")
            .or_else(|| trimmed.strip_prefix("entity:"))
            .or_else(|| trimmed.strip_prefix("ent:"))
            .unwrap_or(trimmed)
    }

    let mut ids: BTreeSet<String> = BTreeSet::new();
    if surviving_alias_map.is_empty() {
        return ids;
    }

    for entity in &delta_kg.entities {
        match_alias(&entity.canonical_key, surviving_alias_map, &mut ids);
        match_alias(&entity.name, surviving_alias_map, &mut ids);
        for alias in &entity.aliases {
            match_alias(alias, surviving_alias_map, &mut ids);
        }
    }

    for edge in &delta_kg.edges {
        match_alias(
            strip_entity_prefix(&edge.source_id),
            surviving_alias_map,
            &mut ids,
        );
        match_alias(
            strip_entity_prefix(&edge.target_id),
            surviving_alias_map,
            &mut ids,
        );
    }

    for claim in &delta_kg.claims {
        match_alias(
            strip_entity_prefix(&claim.subject_id),
            surviving_alias_map,
            &mut ids,
        );
        match_alias(&claim.object_text, surviving_alias_map, &mut ids);
    }

    let mut has_thai_passage = false;
    let mut ngram_buf = String::new();

    for passage in new_passages {
        for tok in &passage.tokens {
            if let Some(pid) = surviving_alias_map.get(tok.as_str()) {
                ids.insert(pid.clone());
            } else {
                match_alias(tok, surviving_alias_map, &mut ids);
            }
        }

        for text in [&passage.doc_title, &passage.preview] {
            if text.trim().is_empty() {
                continue;
            }
            if text.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)) {
                has_thai_passage = true;
            }
            let words: Vec<&str> = text
                .split(|c: char| {
                    c.is_whitespace()
                        || matches!(
                            c,
                            ',' | ';'
                                | ':'
                                | '('
                                | ')'
                                | '['
                                | ']'
                                | '{'
                                | '}'
                                | '"'
                                | '\''
                                | '`'
                                | '!'
                                | '?'
                        )
                })
                .filter(|w| !w.is_empty())
                .collect();

            let max_n = words.len().min(4);
            for n in 1..=max_n {
                for start in 0..=(words.len() - n) {
                    ngram_buf.clear();
                    for offset in 0..n {
                        if offset > 0 {
                            ngram_buf.push(' ');
                        }
                        ngram_buf.push_str(words[start + offset]);
                    }
                    match_alias(&ngram_buf, surviving_alias_map, &mut ids);
                }
            }
        }
    }

    if has_thai_passage {
        let thai_entries: Vec<(&str, &str)> = surviving_alias_map
            .iter()
            .filter(|(k, _)| k.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)))
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        if !thai_entries.is_empty() {
            for passage in new_passages {
                let title_lower = passage.doc_title.to_lowercase();
                let preview_lower = passage.preview.to_lowercase();
                for &(key, pid) in &thai_entries {
                    if title_lower.contains(key) || preview_lower.contains(key) {
                        ids.insert(pid.to_string());
                    }
                }
            }
        }
    }

    ids
}

fn build_delta_kg(
    changed_docs: &[BrainDocument],
    changed_chunks: &[BrainChunk],
    persisted_kg: &KnowledgeGraphSnapshot,
) -> KnowledgeGraphSnapshot {
    let mut delta_kg = crate::graphrag::graph::build_graph_snapshot(changed_docs, changed_chunks);
    if delta_kg.entities.is_empty() || persisted_kg.entities.is_empty() {
        return delta_kg;
    }

    let persisted_type_by_key: HashMap<&str, EntityType> = persisted_kg
        .entities
        .iter()
        .filter(|e| !e.canonical_key.trim().is_empty() && e.entity_type != EntityType::Concept)
        .map(|e| (e.canonical_key.trim(), e.entity_type))
        .collect();

    for entity in &mut delta_kg.entities {
        if entity.entity_type == EntityType::Concept {
            if let Some(&etype) = persisted_type_by_key.get(entity.canonical_key.trim()) {
                entity.entity_type = etype;
            }
        }
    }

    delta_kg
}

fn collect_superseded_doc_ids(docs: &[BrainDocument]) -> BTreeSet<String> {
    let mut superseded = BTreeSet::new();
    for doc in docs {
        if let Some(target) = doc.metadata.get("supersedes") {
            let trimmed = target.trim();
            if !trimmed.is_empty() {
                superseded.insert(trimmed.to_string());
            }
        }
        let marked_superseded = doc
            .metadata
            .get("superseded")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
            || doc
                .metadata
                .get("status")
                .is_some_and(|v| v.trim().eq_ignore_ascii_case("superseded"));
        if marked_superseded {
            let id = doc.id.trim();
            if !id.is_empty() {
                superseded.insert(id.to_string());
            }
        }
    }
    superseded
}

fn merge_phrase_into_map(
    phrase_map: &mut BTreeMap<String, HippoPhraseNode>,
    mut incoming: HippoPhraseNode,
) {
    if incoming.id.trim().is_empty() {
        return;
    }
    sort_dedup_nonempty(&mut incoming.aliases);
    sort_dedup_nonempty(&mut incoming.namespaces);
    sort_dedup_nonempty(&mut incoming.passage_ids);

    match phrase_map.get_mut(&incoming.id) {
        Some(existing) => {
            if !incoming.surface.trim().is_empty() && incoming.surface != existing.surface {
                let existing_has_upper = existing.surface.chars().any(char::is_uppercase);
                let incoming_has_upper = incoming.surface.chars().any(char::is_uppercase);
                if !existing_has_upper && incoming_has_upper {
                    let old_surface =
                        std::mem::replace(&mut existing.surface, incoming.surface.clone());
                    if !old_surface.trim().is_empty() {
                        existing.aliases.push(old_surface);
                    }
                } else {
                    existing.aliases.push(incoming.surface);
                }
            }
            if existing.canonical.is_empty() && !incoming.canonical.is_empty() {
                existing.canonical = incoming.canonical;
            }
            if entity_type_specificity(&incoming.entity_type)
                > entity_type_specificity(&existing.entity_type)
            {
                existing.entity_type = incoming.entity_type;
            }
            existing.aliases.extend(incoming.aliases);
            existing.namespaces.extend(incoming.namespaces);
            existing.passage_ids.extend(incoming.passage_ids);
            sort_dedup_nonempty(&mut existing.aliases);
            existing.aliases.retain(|a| a != &existing.surface);
            sort_dedup_nonempty(&mut existing.namespaces);
            sort_dedup_nonempty(&mut existing.passage_ids);
        }
        None => {
            incoming.aliases.retain(|a| a != &incoming.surface);
            phrase_map.insert(incoming.id.clone(), incoming);
        }
    }
}

fn insert_dedup_triple(map: &mut BTreeMap<TripleDedupKey, HippoTriple>, triple: HippoTriple) {
    let key = (
        triple.subject_id.clone(),
        triple.predicate.clone(),
        triple.object_id.clone(),
        triple.passage_id.clone(),
    );
    match map.get_mut(&key) {
        Some(existing) => {
            let incoming_conf = sanitize_confidence(triple.confidence);
            let existing_conf = sanitize_confidence(existing.confidence);
            if incoming_conf > existing_conf
                || (incoming_conf == existing_conf
                    && triple.temporal_status == "superseded"
                    && existing.temporal_status != "superseded")
            {
                *existing = triple;
            }
        }
        None => {
            map.insert(key, triple);
        }
    }
}

fn sanitize_confidence(conf: f64) -> f64 {
    if conf.is_finite() {
        conf.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

fn entity_type_specificity(entity_type: &str) -> u8 {
    match entity_type {
        "model" => 10,
        "tool" => 9,
        "file" => 8,
        "symbol" => 7,
        "decision" => 6,
        "project" => 5,
        "person" => 4,
        "organization" => 4,
        "technology" => 3,
        "concept" => 2,
        "phrase" => 1,
        _ => 0,
    }
}

fn containment_weight(mentions: usize, idf_weight: f64, in_title: bool) -> f64 {
    let title_boost = if in_title {
        TITLE_BOOST_MULTIPLIER
    } else {
        1.0
    };
    let raw = (1.0 + (mentions.max(1) as f64).ln()) * idf_weight * title_boost;
    raw.clamp(MIN_CONTAINMENT_WEIGHT, MAX_CONTAINMENT_WEIGHT)
}

fn sort_dedup_nonempty(items: &mut Vec<String>) {
    items.retain(|s| !s.trim().is_empty());
    items.sort();
    items.dedup();
}

fn elapsed_millis_u64(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::types::BrainDocKind;
    use crate::graphrag::hippo::build_and_save_hippo_dual_graph;
    use crate::graphrag::hippo::persistence::{hippo_dual_graph_path, load_hippo_dual_graph};
    use tempfile::tempdir;

    fn make_doc(id: &str, title: &str, namespace: &str, content: &str) -> BrainDocument {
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
            created_at: "2026-02-01T00:00:00Z".to_string(),
            updated_at: "2026-02-01T00:00:00Z".to_string(),
            content_hash: format!("doc-hash-{id}"),
            metadata: BTreeMap::new(),
        }
    }

    fn make_chunk(chunk_id: &str, doc: &BrainDocument) -> BrainChunk {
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
            text: doc.content.clone(),
            token_estimate: 24,
            char_start: 0,
            char_end: doc.content.len(),
            tags: Vec::new(),
            created_at: doc.updated_at.clone(),
            content_hash: format!("chunk-hash-{chunk_id}"),
        }
    }

    fn write_corpus(paths: &StorePaths, docs: &[BrainDocument], chunks: &[BrainChunk]) {
        paths.ensure_dirs().unwrap();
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
    fn test_patch_cold_start_builds_fresh_when_missing() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let d1 = make_doc(
            "doc-1",
            "Core Engine",
            "engineering",
            "PanyaForge uses Rust for local indexing.",
        );
        let d2 = make_doc(
            "doc-2",
            "Web Gateway",
            "engineering",
            "WebGateway depends on Axum for HTTP routing.",
        );
        let c1 = make_chunk("chk-1", &d1);
        let c2 = make_chunk("chk-2", &d2);
        write_corpus(&paths, &[d1, d2], &[c1, c2]);

        assert!(!hippo_dual_graph_path(&paths).exists());

        let report =
            patch_hippo_dual_graph_for_docs(&paths, &["doc-1".to_string()], &[]).unwrap();

        assert!(hippo_dual_graph_path(&paths).exists());
        assert_eq!(report.changed_doc_ids, vec!["doc-1".to_string()]);
        assert!(report.deleted_doc_ids.is_empty());
        assert_eq!(report.passages_removed, 0);
        assert_eq!(report.passages_added, 2);
        assert_eq!(report.triples_removed, 0);
        assert!(report.triples_added > 0);
        assert!(report.phrases_after > 0);

        let loaded = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert_eq!(loaded.passages.len(), 2);
        assert_eq!(loaded.phrases.len(), report.phrases_after);
        assert_eq!(loaded.triples.len(), report.triples_added);
    }

    #[test]
    fn test_patch_incremental_add_preserves_existing_and_adds_new() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let d1 = make_doc(
            "doc-1",
            "Core Engine",
            "engineering",
            "PanyaForge uses Rust for local indexing.",
        );
        let d2 = make_doc(
            "doc-2",
            "Web Gateway",
            "engineering",
            "WebGateway depends on Axum for HTTP routing.",
        );
        let c1 = make_chunk("chk-1", &d1);
        let c2 = make_chunk("chk-2", &d2);
        write_corpus(&paths, &[d1.clone(), d2.clone()], &[c1.clone(), c2.clone()]);

        let initial = build_and_save_hippo_dual_graph(&paths).unwrap();
        assert_eq!(initial.passages.len(), 2);

        let d3 = make_doc(
            "doc-3",
            "Vector Recall",
            "research",
            "HippoEngine depends on QdrantStore for semantic recall.",
        );
        let c3 = make_chunk("chk-3", &d3);
        write_corpus(&paths, &[d1, d2, d3], &[c1, c2, c3]);

        let report =
            patch_hippo_dual_graph_for_docs(&paths, &["doc-3".to_string()], &[]).unwrap();

        assert_eq!(report.changed_doc_ids, vec!["doc-3".to_string()]);
        assert!(report.deleted_doc_ids.is_empty());
        assert_eq!(report.passages_removed, 0);
        assert_eq!(report.passages_added, 1);
        assert_eq!(report.triples_removed, 0);
        assert!(report.triples_added > 0);

        let patched = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert_eq!(patched.passages.len(), 3);
        assert_eq!(patched.stats.passage_count, 3);
        assert!(patched.passages.iter().any(|p| p.id == "passage:chk-1"));
        assert!(patched.passages.iter().any(|p| p.id == "passage:chk-2"));
        assert!(patched.passages.iter().any(|p| p.id == "passage:chk-3"));
        assert!(patched
            .phrases
            .iter()
            .any(|p| p.canonical == "qdrantstore"));
        assert!(patched
            .triples
            .iter()
            .any(|t| t.doc_id == "doc-3" && t.object_id == "phrase:qdrantstore"));
        assert!(patched.adjacency.node_kinds.contains_key("passage:chk-3"));
    }

    #[test]
    fn test_patch_modify_evicts_old_facts_and_inserts_new_facts() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let d1 = make_doc(
            "doc-1",
            "Core Service",
            "engineering",
            "CoreService uses Rust for local indexing.",
        );
        let d2_old = make_doc(
            "doc-2",
            "Cache Layer",
            "engineering",
            "CacheWorker uses OldMongoDB for transient state.",
        );
        let c1 = make_chunk("chk-1", &d1);
        let c2_old = make_chunk("chk-2", &d2_old);
        write_corpus(&paths, &[d1.clone(), d2_old], &[c1.clone(), c2_old]);

        let initial = build_and_save_hippo_dual_graph(&paths).unwrap();
        assert!(initial
            .phrases
            .iter()
            .any(|p| p.canonical == "oldmongodb"));
        assert!(initial
            .triples
            .iter()
            .any(|t| t.object_id == "phrase:oldmongodb"));

        // Modify doc-2 (reusing doc_id and chunk_id) to verify stale facts never linger.
        let d2_new = make_doc(
            "doc-2",
            "Cache Layer",
            "engineering",
            "CacheWorker uses NewSQLite for transient state.",
        );
        let c2_new = make_chunk("chk-2", &d2_new);
        write_corpus(&paths, &[d1, d2_new], &[c1, c2_new]);

        let report =
            patch_hippo_dual_graph_for_docs(&paths, &["doc-2".to_string()], &[]).unwrap();

        assert_eq!(report.passages_removed, 1);
        assert_eq!(report.passages_added, 1);
        assert!(report.triples_removed > 0);
        assert!(report.triples_added > 0);

        let patched = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert_eq!(patched.passages.len(), 2);
        assert!(patched
            .phrases
            .iter()
            .all(|p| p.canonical != "oldmongodb"));
        assert!(patched
            .triples
            .iter()
            .all(|t| t.object_id != "phrase:oldmongodb" && t.subject_id != "phrase:oldmongodb"));
        assert!(patched.phrases.iter().any(|p| p.canonical == "newsqlite"));
        assert!(patched
            .triples
            .iter()
            .any(|t| t.doc_id == "doc-2" && t.object_id == "phrase:newsqlite"));
        assert!(patched.passages.iter().any(|p| p.doc_id == "doc-1"));
        assert!(!patched
            .adjacency
            .node_kinds
            .contains_key("phrase:oldmongodb"));
    }

    #[test]
    fn test_patch_delete_evicts_passages_triples_and_orphan_phrases() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let d1 = make_doc(
            "doc-1",
            "Alpha Bus",
            "engineering",
            "AlphaService uses SharedBus for event routing.",
        );
        let d2 = make_doc(
            "doc-2",
            "Ephemeral Alerts",
            "ops",
            "EphemeralBot uses SharedBus for events. EphemeralBot depends on UniqueWidgetOnly for alerts.",
        );
        let c1 = make_chunk("chk-1", &d1);
        let c2 = make_chunk("chk-2", &d2);
        write_corpus(&paths, &[d1.clone(), d2], &[c1.clone(), c2]);

        let initial = build_and_save_hippo_dual_graph(&paths).unwrap();
        assert!(initial
            .phrases
            .iter()
            .any(|p| p.canonical == "ephemeralbot"));
        assert!(initial
            .phrases
            .iter()
            .any(|p| p.canonical == "uniquewidgetonly"));
        let shared_before = initial
            .phrases
            .iter()
            .find(|p| p.canonical == "sharedbus")
            .expect("sharedbus phrase should exist before delete");
        assert_eq!(shared_before.doc_freq, 2);

        // Delete doc-2 from the store and patch incrementally.
        write_corpus(&paths, &[d1], &[c1]);
        let report =
            patch_hippo_dual_graph_for_docs(&paths, &[], &["doc-2".to_string()]).unwrap();

        assert!(report.changed_doc_ids.is_empty());
        assert_eq!(report.deleted_doc_ids, vec!["doc-2".to_string()]);
        assert_eq!(report.passages_removed, 1);
        assert_eq!(report.passages_added, 0);
        assert!(report.triples_removed > 0);
        assert_eq!(report.triples_added, 0);

        let patched = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert_eq!(patched.passages.len(), 1);
        assert_eq!(patched.passages[0].doc_id, "doc-1");
        assert!(patched
            .triples
            .iter()
            .all(|t| t.doc_id != "doc-2" && t.passage_id != "passage:chk-2"));
        assert!(patched
            .containment_edges
            .iter()
            .all(|e| e.passage_id != "passage:chk-2"));
        assert!(patched
            .phrases
            .iter()
            .all(|p| p.canonical != "ephemeralbot" && p.canonical != "uniquewidgetonly"));

        let shared_after = patched
            .phrases
            .iter()
            .find(|p| p.canonical == "sharedbus")
            .expect("sharedbus phrase must survive via doc-1");
        assert_eq!(shared_after.doc_freq, 1);
        assert_eq!(shared_after.passage_ids, vec!["passage:chk-1".to_string()]);
        assert_eq!(shared_after.namespaces, vec!["engineering".to_string()]);
        assert!(!patched.adjacency.node_kinds.contains_key("passage:chk-2"));
        assert!(!patched
            .adjacency
            .node_kinds
            .contains_key("phrase:ephemeralbot"));
    }

    #[test]
    fn test_patch_empty_delta_is_strictly_idempotent() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let d1 = make_doc(
            "doc-1",
            "Core Engine",
            "engineering",
            "PanyaForge uses Rust for local indexing.",
        );
        let c1 = make_chunk("chk-1", &d1);
        write_corpus(&paths, &[d1], &[c1]);

        build_and_save_hippo_dual_graph(&paths).unwrap();
        let before = load_hippo_dual_graph(&paths).unwrap().unwrap();

        let report_empty = patch_hippo_dual_graph_for_docs(&paths, &[], &[]).unwrap();
        let report_blank =
            patch_hippo_dual_graph_for_docs(&paths, &["   ".to_string()], &["".to_string()])
                .unwrap();

        for report in [&report_empty, &report_blank] {
            assert!(report.changed_doc_ids.is_empty());
            assert!(report.deleted_doc_ids.is_empty());
            assert_eq!(report.passages_removed, 0);
            assert_eq!(report.passages_added, 0);
            assert_eq!(report.triples_removed, 0);
            assert_eq!(report.triples_added, 0);
            assert_eq!(report.phrases_after, before.phrases.len());
            assert_eq!(report.synonym_edges_after, before.synonym_edges.len());
        }

        let after = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert_eq!(after, before);
    }

    #[test]
    fn test_patch_refreshes_superseded_on_add_and_delete() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let d1 = make_doc(
            "doc-1",
            "Legacy Cache",
            "engineering",
            "CacheWorker uses OldCache for transient state.",
        );
        let c1 = make_chunk("chk-1", &d1);
        write_corpus(&paths, std::slice::from_ref(&d1), std::slice::from_ref(&c1));

        let initial = build_and_save_hippo_dual_graph(&paths).unwrap();
        let p1 = initial
            .passages
            .iter()
            .find(|p| p.id == "passage:chk-1")
            .unwrap();
        assert!(!p1.is_superseded);

        // Add doc-2 superseding doc-1; surviving doc-1 passage must become superseded.
        let mut d2 = make_doc(
            "doc-2",
            "New Cache",
            "engineering",
            "CacheWorker uses NewCache for transient state.",
        );
        d2.metadata
            .insert("supersedes".to_string(), "doc-1".to_string());
        let c2 = make_chunk("chk-2", &d2);
        write_corpus(&paths, &[d1.clone(), d2], &[c1.clone(), c2]);

        patch_hippo_dual_graph_for_docs(&paths, &["doc-2".to_string()], &[]).unwrap();
        let after_add = load_hippo_dual_graph(&paths).unwrap().unwrap();
        let p1_after_add = after_add
            .passages
            .iter()
            .find(|p| p.id == "passage:chk-1")
            .unwrap();
        assert!(p1_after_add.is_superseded);

        // Delete doc-2 (delete-only patch); surviving doc-1 passage must clear `is_superseded`.
        write_corpus(&paths, &[d1], &[c1]);
        patch_hippo_dual_graph_for_docs(&paths, &[], &["doc-2".to_string()]).unwrap();
        let after_delete = load_hippo_dual_graph(&paths).unwrap().unwrap();
        let p1_after_delete = after_delete
            .passages
            .iter()
            .find(|p| p.id == "passage:chk-1")
            .unwrap();
        assert!(!p1_after_delete.is_superseded);
    }

    #[test]
    fn test_patch_reuses_surviving_aliases_and_links_new_phrases_to_surviving_passages() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let d1 = make_doc(
            "doc-1",
            "Storage Notes",
            "engineering",
            "AlphaService uses PostgreSQL for persistence and benchmarks zephyrengine locally.",
        );
        let c1 = make_chunk("chk-1", &d1);
        write_corpus(&paths, std::slice::from_ref(&d1), std::slice::from_ref(&c1));

        let mut initial = build_and_save_hippo_dual_graph(&paths).unwrap();
        assert!(initial
            .phrases
            .iter()
            .all(|p| p.canonical != "zephyrengine"));
        let pg = initial
            .phrases
            .iter_mut()
            .find(|p| p.id == "phrase:postgresql")
            .expect("postgresql phrase must exist");
        pg.aliases.push("PGVaultAlias".to_string());
        save_hippo_dual_graph(&paths, &initial).unwrap();

        let d2 = make_doc(
            "doc-2",
            "Query Engine",
            "engineering",
            "BetaWorker uses PGVaultAlias for state. BetaWorker depends on ZephyrEngine for analytics.",
        );
        let c2 = make_chunk("chk-2", &d2);
        write_corpus(&paths, &[d1, d2], &[c1, c2]);

        patch_hippo_dual_graph_for_docs(&paths, &["doc-2".to_string()], &[]).unwrap();
        let patched = load_hippo_dual_graph(&paths).unwrap().unwrap();

        // Surviving alias resolves to `phrase:postgresql` instead of minting a duplicate phrase.
        assert!(patched
            .phrases
            .iter()
            .all(|p| p.canonical != "pgvaultalias"));
        assert!(patched
            .triples
            .iter()
            .any(|t| t.doc_id == "doc-2" && t.object_id == "phrase:postgresql"));
        assert!(patched
            .containment_edges
            .iter()
            .any(|e| e.phrase_id == "phrase:postgresql" && e.passage_id == "passage:chk-2"));

        // Newly added phrase `ZephyrEngine` retroactively links to surviving `passage:chk-1`.
        assert!(patched
            .containment_edges
            .iter()
            .any(|e| e.phrase_id == "phrase:zephyrengine" && e.passage_id == "passage:chk-1"));
        assert!(patched
            .containment_edges
            .iter()
            .any(|e| e.phrase_id == "phrase:zephyrengine" && e.passage_id == "passage:chk-2"));
        let p1 = patched
            .passages
            .iter()
            .find(|p| p.id == "passage:chk-1")
            .unwrap();
        assert!(p1.phrase_ids.iter().any(|pid| pid == "phrase:zephyrengine"));
    }

    #[test]
    fn test_patch_clears_stale_phrase_ids_when_passage_has_no_containment() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let d1 = make_doc(
            "doc-1",
            "Core Service",
            "engineering",
            "AlphaService uses Rust for local indexing.",
        );
        let d2 = make_doc(
            "doc-2",
            "Web Gateway",
            "engineering",
            "WebGateway depends on Axum for HTTP routing.",
        );
        let c1 = make_chunk("chk-1", &d1);
        let c2 = make_chunk("chk-2", &d2);
        write_corpus(&paths, &[d1.clone(), d2], &[c1.clone(), c2]);

        let mut initial = build_and_save_hippo_dual_graph(&paths).unwrap();
        initial
            .containment_edges
            .retain(|e| e.passage_id != "passage:chk-1");
        if let Some(p1) = initial
            .passages
            .iter_mut()
            .find(|p| p.id == "passage:chk-1")
        {
            p1.phrase_ids = vec!["phrase:rust".to_string()];
        }
        save_hippo_dual_graph(&paths, &initial).unwrap();

        write_corpus(&paths, &[d1], &[c1]);
        patch_hippo_dual_graph_for_docs(&paths, &[], &["doc-2".to_string()]).unwrap();

        let patched = load_hippo_dual_graph(&paths).unwrap().unwrap();
        let p1 = patched
            .passages
            .iter()
            .find(|p| p.id == "passage:chk-1")
            .unwrap();
        assert!(p1.phrase_ids.is_empty());
    }
}
