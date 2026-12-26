pub mod chunker;
pub mod ingest;
pub mod memory;
pub mod types;

pub use ingest::{
    detect_git_repo_context, ingest_brain, ingest_single_path, load_chunks, load_documents,
    prune_missing_file_docs, remove_memory_from_corpus, sync_memory_to_corpus,
};
pub use memory::{
    export_memories_markdown, find_potential_conflicts, forget, list_active_memories,
    list_memories, list_namespaces, load_all_memories, memory_history, memory_stats, recall,
    remember, remember_many, set_pinned, update_memory, MemoryConflict, MemoryNamespaceStats,
    UpdateMemoryRequest,
};

use self::types::{
    BrainChunk, BrainDocKind, BrainDocument, BrainIngestConfig, BrainOverview, BrainTimelineEntry,
    KnowledgeGraphSnapshot, MemoryItem, RagIndexStats, RememberRequest,
};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

const TIMELINE_SNIPPET_CHARS: usize = 220;
const FALLBACK_TITLE_CHARS: usize = 80;
const BACKUP_BUNDLE_VERSION: u32 = 1;
const MAX_BACKUP_BUNDLE_BYTES: u64 = 64 * 1024 * 1024;

/// Portable, secret-redacted backup snapshot of a Second Brain store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainBackupBundle {
    pub version: u32,
    pub exported_at: String,
    pub app_version: String,
    pub memories: Vec<MemoryItem>,
    pub documents: Vec<BrainDocument>,
    pub overview: BrainOverview,
}

/// Build a newest-first activity timeline combining recent memories and ingested
/// documents, optionally filtered to a namespace and capped at `limit.max(1)`.
pub fn build_timeline(
    paths: &StorePaths,
    namespace: Option<&str>,
    limit: usize,
) -> Result<Vec<BrainTimelineEntry>> {
    let memories = load_all_memories(paths)?;
    let documents = load_documents(paths)?;
    Ok(build_timeline_from_items(
        &memories, &documents, namespace, limit,
    ))
}

/// Aggregate high-level counts and status across Second Brain memories, documents,
/// chunks, Hybrid RAG index stats, and Knowledge Graph snapshot counts.
pub fn brain_overview(paths: &StorePaths) -> Result<BrainOverview> {
    let memories = load_all_memories(paths)?;
    let documents = load_documents(paths)?;
    let chunks = load_chunks(paths)?;
    let rag_stats = crate::rag::load_stats(paths);
    let graph = crate::graphrag::graph::load_graph(paths)?;

    Ok(build_overview_from_parts(
        &memories, &documents, &chunks, rag_stats, graph,
    ))
}

/// One-call end-to-end Second Brain refresh: ingest -> Hybrid RAG index ->
/// Knowledge Graph / GraphRAG build -> overview snapshot.
pub fn sync_second_brain(paths: &StorePaths, cfg: &BrainIngestConfig) -> Result<serde_json::Value> {
    let ingest = ingest::ingest_brain(paths, cfg)?;
    let rag = crate::rag::index_brain(paths)?;
    let graph = crate::graphrag::build_graph_from_brain(paths)?;
    let overview = brain_overview(paths)?;

    Ok(serde_json::json!({
        "ingest": ingest,
        "rag": rag,
        "graph": graph,
        "overview": overview,
    }))
}

/// Delete a memory by ID and immediately remove its corresponding document,
/// chunk(s), and persisted Hybrid RAG index entries (BM25 + vector) in one call.
///
/// Returns `Ok(true)` if the memory existed and was deleted, or `Ok(false)` if
/// no matching memory was found (leaving corpus and RAG indexes untouched).
pub fn forget_and_sync(paths: &StorePaths, id: &str) -> Result<bool> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(false);
    }

    let existing_memory = memory::load_all_memories(paths)?
        .into_iter()
        .find(|item| item.id == target);

    if !memory::forget(paths, target)? {
        return Ok(false);
    }

    let doc_id = format!("memdoc:{target}");
    let mut chunk_ids = BTreeSet::new();
    if let Some(mem) = existing_memory {
        chunk_ids.insert(chunker::chunk_memory(&mem).id);
    }
    for chunk in ingest::load_chunks(paths)? {
        if chunk.doc_id == doc_id
            || (chunk.kind == BrainDocKind::Memory && chunk.doc_id == target)
        {
            chunk_ids.insert(chunk.id);
        }
    }

    ingest::remove_memory_from_corpus(paths, target)?;
    for chunk_id in &chunk_ids {
        crate::rag::remove_chunk_from_indexes(paths, chunk_id)?;
    }

    Ok(true)
}

/// Export all Second Brain memories and documents into a portable, secret-redacted
/// JSON bundle written atomically to `out_path`.
pub fn export_brain_bundle(paths: &StorePaths, out_path: &Path) -> Result<BrainBackupBundle> {
    let memories: Vec<MemoryItem> = load_all_memories(paths)?
        .into_iter()
        .map(redact_memory)
        .collect();
    let documents: Vec<BrainDocument> = load_documents(paths)?
        .into_iter()
        .map(redact_document)
        .collect();
    let chunks = load_chunks(paths)?;
    let rag_stats = crate::rag::load_stats(paths);
    let graph = crate::graphrag::graph::load_graph(paths)?;
    let overview = build_overview_from_parts(&memories, &documents, &chunks, rag_stats, graph);

    let bundle = BrainBackupBundle {
        version: BACKUP_BUNDLE_VERSION,
        exported_at: Utc::now().to_rfc3339(),
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        memories,
        documents,
        overview,
    };

    let json = serde_json::to_string_pretty(&bundle)
        .context("failed to serialize brain backup bundle")?;
    atomic_write(out_path, json.as_bytes()).with_context(|| {
        format!(
            "failed to write brain backup bundle to {}",
            out_path.display()
        )
    })?;

    Ok(bundle)
}

/// Read, validate (bounded to 64 MiB), and merge-restore a portable Second Brain
/// backup bundle into `paths`.
///
/// Memories are merged via [`memory::remember_many`] (deduplicating automatically),
/// and non-duplicate documents (by `id` or `content_hash`) are merged into
/// `documents.jsonl` along with generated chunks in `chunks.jsonl`.
pub fn import_brain_bundle(paths: &StorePaths, bundle_path: &Path) -> Result<serde_json::Value> {
    let bytes = read_bounded_file(bundle_path, MAX_BACKUP_BUNDLE_BYTES)?;
    let bundle: BrainBackupBundle = serde_json::from_slice(&bytes).with_context(|| {
        format!(
            "failed to parse brain backup bundle {}",
            bundle_path.display()
        )
    })?;

    if bundle.version == 0 || bundle.version > BACKUP_BUNDLE_VERSION {
        bail!(
            "unsupported brain backup bundle version {} (supported: 1..={})",
            bundle.version,
            BACKUP_BUNDLE_VERSION
        );
    }

    paths.ensure_dirs()?;

    let memories_before = load_all_memories(paths)?.len();
    let now = Utc::now();
    let mut active_bundle_memories: Vec<(String, RememberRequest)> = Vec::new();
    for mem in bundle.memories {
        if mem.content.trim().is_empty() {
            continue;
        }
        if let Some(raw_exp) = mem.expires_at.as_deref() {
            if let Some(dt) = parse_timestamp(raw_exp) {
                if dt <= now {
                    continue;
                }
            }
        }
        let old_id = mem.id.trim().to_string();
        let req = memory_item_to_request(redact_memory(mem), now);
        active_bundle_memories.push((old_id, req));
    }

    let mut id_remap: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut restored_by_new_id: std::collections::HashMap<String, MemoryItem> =
        std::collections::HashMap::new();
    for batch in active_bundle_memories.chunks(memory::MAX_REMEMBER_BATCH_SIZE) {
        let mut reqs = Vec::with_capacity(batch.len());
        for (_, req) in batch {
            let mut cloned = req.clone();
            if let Some(old_sup) = cloned.supersedes.as_deref() {
                if let Some(mapped) = id_remap.get(old_sup) {
                    cloned.supersedes = Some(mapped.clone());
                }
            }
            reqs.push(cloned);
        }
        let saved = memory::remember_many(paths, reqs)?;
        for ((old_id, _), saved_item) in batch.iter().zip(saved) {
            if !old_id.is_empty() {
                id_remap.insert(old_id.clone(), saved_item.id.clone());
            }
            restored_by_new_id.insert(saved_item.id.clone(), saved_item);
        }
    }
    let memories_after = load_all_memories(paths)?.len();
    let memories_imported = memories_after.saturating_sub(memories_before);

    let mut existing_docs = load_documents(paths)?;
    let mut existing_chunks = load_chunks(paths)?;
    let mut seen_ids: HashSet<String> = existing_docs
        .iter()
        .map(|doc| doc.id.trim().to_string())
        .filter(|id| !id.is_empty())
        .collect();
    let mut seen_hashes: HashSet<String> = existing_docs
        .iter()
        .map(|doc| doc.content_hash.trim().to_string())
        .filter(|hash| !hash.is_empty())
        .collect();

    let mut documents_imported = 0usize;
    let mut documents_skipped = 0usize;

    for raw_doc in bundle.documents {
        if existing_docs.len() >= ingest::MAX_JSONL_RECORDS {
            documents_skipped += 1;
            continue;
        }
        let is_mem_doc =
            raw_doc.kind == BrainDocKind::Memory || raw_doc.id.trim().starts_with("memdoc:");
        let mut doc = redact_document(raw_doc);
        doc.id = ingest::strip_nul_bytes(doc.id).trim().to_string();
        doc.title = ingest::strip_nul_bytes(doc.title);
        doc.content = ingest::strip_nul_bytes(doc.content);
        if doc.content.len() > ingest::MAX_DOC_CONTENT_BYTES {
            doc.content =
                ingest::truncate_utf8_bytes(&doc.content, ingest::MAX_DOC_CONTENT_BYTES)
                    .to_string();
        }
        doc.source_path = doc
            .source_path
            .map(ingest::strip_nul_bytes)
            .filter(|p| !p.trim().is_empty() && ingest::is_safe_source_path(p));

        let mut remapped_memory: Option<MemoryItem> = None;
        if is_mem_doc {
            let old_mem_id = doc
                .id
                .strip_prefix("memdoc:")
                .or_else(|| doc.metadata.get("memory_id").map(String::as_str))
                .unwrap_or(doc.id.as_str())
                .trim();
            if let Some(new_id) = id_remap.get(old_mem_id) {
                doc.id = format!("memdoc:{new_id}");
                doc.metadata
                    .insert("memory_id".to_string(), new_id.clone());
                remapped_memory = restored_by_new_id.get(new_id).cloned();
            }
        }

        doc.content_hash = doc.content_hash.trim().to_string();
        if doc.content_hash.is_empty() {
            doc.content_hash = sha256_hex(&format!("{}\n{}", doc.title, doc.content));
        }
        if doc.id.is_empty() {
            if doc.content.trim().is_empty() {
                documents_skipped += 1;
                continue;
            }
            let prefix: String = doc.content_hash.chars().take(16).collect();
            doc.id = format!("doc-{prefix}");
        }
        if !ingest::is_safe_record_id(&doc.id) {
            documents_skipped += 1;
            continue;
        }

        if seen_ids.contains(&doc.id) || seen_hashes.contains(&doc.content_hash) {
            documents_skipped += 1;
            continue;
        }

        seen_ids.insert(doc.id.clone());
        seen_hashes.insert(doc.content_hash.clone());

        let chunks = if let Some(mem) = remapped_memory.as_ref() {
            let mut chunk = chunker::chunk_memory(mem);
            chunk.doc_id = doc.id.clone();
            chunk.source_path = doc.source_path.clone();
            vec![chunk]
        } else {
            chunker::chunk_document(
                &doc,
                chunker::DEFAULT_CHUNK_TOKENS,
                chunker::DEFAULT_CHUNK_OVERLAP_TOKENS,
            )
        };
        existing_chunks.extend(chunks);
        existing_docs.push(doc);
        documents_imported += 1;
    }

    if documents_imported > 0 {
        write_jsonl_atomic(&ingest::documents_file(paths), &existing_docs)?;
        write_jsonl_atomic(&ingest::chunks_file(paths), &existing_chunks)?;
    }

    Ok(serde_json::json!({
        "memories_imported": memories_imported,
        "documents_imported": documents_imported,
        "documents_skipped": documents_skipped,
    }))
}

fn redact_memory(mut mem: MemoryItem) -> MemoryItem {
    let redacted_content = crate::redact::redact(&mem.content);
    let content_changed = redacted_content != mem.content;
    mem.content = redacted_content;
    mem.title = crate::redact::redact(&mem.title);
    mem.namespace = crate::redact::redact(&mem.namespace);
    mem.source_agent = crate::redact::redact(&mem.source_agent);
    mem.source_ref = mem.source_ref.as_deref().map(crate::redact::redact);
    mem.supersedes = mem.supersedes.as_deref().map(crate::redact::redact);
    mem.tags = mem
        .tags
        .into_iter()
        .map(|t| crate::redact::redact(&t))
        .collect();
    mem.metadata = mem
        .metadata
        .into_iter()
        .map(|(k, v)| (crate::redact::redact(&k), crate::redact::redact(&v)))
        .collect();
    if content_changed || mem.content_hash.trim().is_empty() {
        mem.content_hash = sha256_hex(&mem.content);
    }
    mem
}

fn redact_document(mut doc: BrainDocument) -> BrainDocument {
    let redacted_title = crate::redact::redact(&doc.title);
    let redacted_content = crate::redact::redact(&doc.content);
    let text_changed = redacted_title != doc.title || redacted_content != doc.content;
    doc.title = redacted_title;
    doc.content = redacted_content;
    doc.namespace = crate::redact::redact(&doc.namespace);
    doc.source = crate::redact::redact(&doc.source);
    doc.source_path = doc.source_path.as_deref().map(crate::redact::redact);
    doc.tags = doc
        .tags
        .into_iter()
        .map(|t| crate::redact::redact(&t))
        .collect();
    doc.wikilinks = doc
        .wikilinks
        .into_iter()
        .map(|w| crate::redact::redact(&w))
        .collect();
    doc.symbols = doc
        .symbols
        .into_iter()
        .map(|s| crate::redact::redact(&s))
        .collect();
    doc.metadata = doc
        .metadata
        .into_iter()
        .map(|(k, v)| (crate::redact::redact(&k), crate::redact::redact(&v)))
        .collect();
    if text_changed || doc.content_hash.trim().is_empty() {
        doc.content_hash = sha256_hex(&format!("{}\n{}", doc.title, doc.content));
    }
    doc
}

fn memory_item_to_request(mem: MemoryItem, now: DateTime<Utc>) -> RememberRequest {
    let ttl_days = mem.expires_at.as_deref().and_then(|raw| {
        let dt = parse_timestamp(raw)?;
        let secs = u64::try_from((dt - now).num_seconds())
            .ok()
            .filter(|&s| s > 0)?;
        let days = secs.div_ceil(86_400).min(u64::from(memory::MAX_TTL_DAYS));
        u32::try_from(days).ok()
    });

    RememberRequest {
        content: mem.content,
        title: non_empty_trimmed(&mem.title),
        kind: Some(mem.kind),
        namespace: non_empty_trimmed(&mem.namespace),
        tags: mem.tags,
        source_agent: non_empty_trimmed(&mem.source_agent),
        source_ref: mem.source_ref.as_deref().and_then(non_empty_trimmed),
        importance: Some(mem.importance),
        pinned: mem.pinned,
        ttl_days,
        supersedes: mem.supersedes.as_deref().and_then(non_empty_trimmed),
        metadata: mem.metadata,
    }
}

fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    if ingest::path_contains_nul(path) {
        bail!("brain backup bundle path contains NUL byte");
    }
    let meta = std::fs::metadata(path)
        .with_context(|| format!("failed to inspect brain backup bundle {}", path.display()))?;
    if !meta.is_file() {
        bail!(
            "brain backup bundle path is not a regular file: {}",
            path.display()
        );
    }
    if meta.len() > max_bytes {
        bail!(
            "brain backup bundle {} exceeds maximum allowed size of {} bytes",
            path.display(),
            max_bytes
        );
    }
    let file = File::open(path)
        .with_context(|| format!("failed to open brain backup bundle {}", path.display()))?;
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read brain backup bundle {}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        bail!(
            "brain backup bundle {} exceeds maximum allowed size of {} bytes",
            path.display(),
            max_bytes
        );
    }
    Ok(buf)
}

fn write_jsonl_atomic<T: Serialize>(path: &Path, items: &[T]) -> Result<()> {
    let mut buf = String::new();
    for item in items {
        let line = serde_json::to_string(item)
            .with_context(|| format!("failed to serialize record for {}", path.display()))?;
        buf.push_str(&line);
        buf.push('\n');
    }
    atomic_write(path, buf.as_bytes())
}

fn sha256_hex(input: &str) -> String {
    hex::encode(Sha256::digest(input.as_bytes()))
}

fn build_timeline_from_items(
    memories: &[MemoryItem],
    documents: &[BrainDocument],
    namespace: Option<&str>,
    limit: usize,
) -> Vec<BrainTimelineEntry> {
    let ns_filter = namespace.map(str::trim).filter(|s| !s.is_empty());
    let mut entries = Vec::with_capacity(memories.len() + documents.len());

    for mem in memories {
        if !matches_namespace(&mem.namespace, ns_filter) {
            continue;
        }
        let source = if mem.source_agent.trim().is_empty() {
            "user".to_string()
        } else {
            mem.source_agent.trim().to_string()
        };
        let title = if mem.title.trim().is_empty() {
            make_snippet(&mem.content, FALLBACK_TITLE_CHARS)
        } else {
            mem.title.trim().to_string()
        };
        entries.push(BrainTimelineEntry {
            id: mem.id.clone(),
            timestamp: effective_timestamp(&mem.updated_at, &mem.created_at).to_string(),
            entry_type: format!("memory:{}", mem.kind.as_str()),
            namespace: mem.namespace.clone(),
            source,
            title,
            snippet: make_snippet(&mem.content, TIMELINE_SNIPPET_CHARS),
            tags: mem.tags.clone(),
        });
    }

    for doc in documents {
        // Memories are already sourced directly from `load_all_memories` above.
        if doc.kind == BrainDocKind::Memory || !matches_namespace(&doc.namespace, ns_filter) {
            continue;
        }
        let source = if doc.source.trim().is_empty() {
            doc.kind.as_str().to_string()
        } else {
            doc.source.trim().to_string()
        };
        let title = if doc.title.trim().is_empty() {
            doc.id.clone()
        } else {
            doc.title.trim().to_string()
        };
        entries.push(BrainTimelineEntry {
            id: doc.id.clone(),
            timestamp: effective_timestamp(&doc.updated_at, &doc.created_at).to_string(),
            entry_type: doc.kind.as_str().to_string(),
            namespace: doc.namespace.clone(),
            source,
            title,
            snippet: make_snippet(&doc.content, TIMELINE_SNIPPET_CHARS),
            tags: doc.tags.clone(),
        });
    }

    entries.sort_by(compare_entries_newest_first);
    entries.truncate(limit.max(1));
    entries
}

fn build_overview_from_parts(
    memories: &[MemoryItem],
    documents: &[BrainDocument],
    chunks: &[BrainChunk],
    rag_stats: Option<RagIndexStats>,
    graph: Option<KnowledgeGraphSnapshot>,
) -> BrainOverview {
    let pinned_memories = memories.iter().filter(|m| m.pinned).count();

    let mut namespaces = BTreeSet::new();
    let mut connected_sources = BTreeSet::new();

    for mem in memories {
        insert_non_empty(&mut namespaces, &mem.namespace);
        insert_non_empty(&mut connected_sources, &mem.source_agent);
    }

    for doc in documents {
        insert_non_empty(&mut namespaces, &doc.namespace);
        insert_non_empty(&mut connected_sources, &doc.source);
    }

    for chunk in chunks {
        insert_non_empty(&mut namespaces, &chunk.namespace);
        insert_non_empty(&mut connected_sources, &chunk.source);
    }

    let (
        rag_indexed_chunks,
        rag_vocab_size,
        rag_embedding_dim,
        rag_embedding_provider,
        last_indexed_at,
    ) = match rag_stats {
        Some(stats) => {
            let indexed_at = non_empty_trimmed(&stats.indexed_at);
            (
                stats.chunks_indexed,
                stats.vocab_size,
                stats.embedding_dim,
                stats.embedding_provider,
                indexed_at,
            )
        }
        None => (0, 0, 0, String::new(), None),
    };

    let (graph_entities, graph_edges, graph_communities, last_graph_built_at) = match graph {
        Some(snapshot) => {
            let built_at = non_empty_trimmed(&snapshot.built_at);
            (
                snapshot.entities.len(),
                snapshot.edges.len(),
                snapshot.communities.len(),
                built_at,
            )
        }
        None => (0, 0, 0, None),
    };

    BrainOverview {
        memories_count: memories.len(),
        pinned_memories,
        documents_count: documents.len(),
        chunks_count: chunks.len(),
        namespaces: namespaces.into_iter().collect(),
        connected_sources: connected_sources.into_iter().collect(),
        rag_indexed_chunks,
        rag_vocab_size,
        rag_embedding_dim,
        rag_embedding_provider,
        graph_entities,
        graph_edges,
        graph_communities,
        last_indexed_at,
        last_graph_built_at,
    }
}

fn insert_non_empty(set: &mut BTreeSet<String>, value: &str) {
    let trimmed = value.trim();
    if !trimmed.is_empty() {
        set.insert(trimmed.to_string());
    }
}

fn non_empty_trimmed(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn matches_namespace(item_ns: &str, filter: Option<&str>) -> bool {
    match filter {
        Some(ns) => item_ns.trim().eq_ignore_ascii_case(ns),
        None => true,
    }
}

fn effective_timestamp<'a>(updated_at: &'a str, created_at: &'a str) -> &'a str {
    let updated = updated_at.trim();
    if !updated.is_empty() {
        updated
    } else {
        created_at.trim()
    }
}

fn parse_timestamp(ts: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(ts.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn compare_entries_newest_first(a: &BrainTimelineEntry, b: &BrainTimelineEntry) -> Ordering {
    let time_ord = match (parse_timestamp(&a.timestamp), parse_timestamp(&b.timestamp)) {
        (Some(dt_a), Some(dt_b)) => dt_b.cmp(&dt_a),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => b.timestamp.cmp(&a.timestamp),
    };
    time_ord.then_with(|| a.id.cmp(&b.id))
}

fn make_snippet(text: &str, max_chars: usize) -> String {
    if max_chars == 0 || text.is_empty() {
        return String::new();
    }
    let mut normalized = String::new();
    let mut count = 0usize;
    let mut hit_cap = false;
    let mut prev_space = true;

    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                normalized.push(' ');
                count += 1;
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            count += 1;
            prev_space = false;
        }
        // Leave headroom for trailing Thai combining marks after `max_chars`.
        if count > max_chars.saturating_add(8) {
            hit_cap = true;
            break;
        }
    }

    let trimmed = normalized.trim();
    if !hit_cap && trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let prefix = truncate_chars(trimmed, max_chars);
    if hit_cap || prefix.len() < trimmed.len() {
        format!("{}…", prefix.trim_end())
    } else {
        prefix
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::{EntityType, GraphCommunity, GraphEdge, GraphEntity, MemoryKind};
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn sample_memory(
        id: &str,
        ns: &str,
        source_agent: &str,
        pinned: bool,
        created_at: &str,
        updated_at: &str,
        content: &str,
    ) -> MemoryItem {
        MemoryItem {
            id: id.to_string(),
            content: content.to_string(),
            title: String::new(),
            kind: MemoryKind::Decision,
            namespace: ns.to_string(),
            tags: vec!["architecture".to_string()],
            source_agent: source_agent.to_string(),
            source_ref: None,
            importance: 0.8,
            pinned,
            created_at: created_at.to_string(),
            updated_at: updated_at.to_string(),
            last_accessed_at: None,
            access_count: 1,
            expires_at: None,
            supersedes: None,
            content_hash: format!("hash-{id}"),
            metadata: BTreeMap::new(),
        }
    }

    fn sample_doc(
        id: &str,
        kind: BrainDocKind,
        ns: &str,
        source: &str,
        created_at: &str,
        updated_at: &str,
        content: &str,
    ) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: format!("Doc {id}"),
            content: content.to_string(),
            kind,
            namespace: ns.to_string(),
            source: source.to_string(),
            source_path: None,
            tags: vec!["notes".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: created_at.to_string(),
            updated_at: updated_at.to_string(),
            content_hash: format!("doc-hash-{id}"),
            metadata: BTreeMap::new(),
        }
    }

    fn sample_chunk(id: &str, doc_id: &str, ns: &str, source: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: format!("Doc {doc_id}"),
            kind: BrainDocKind::Markdown,
            namespace: ns.to_string(),
            source: source.to_string(),
            source_path: None,
            section: "Intro".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: "chunk text".to_string(),
            token_estimate: 2,
            char_start: 0,
            char_end: 10,
            tags: Vec::new(),
            created_at: "2026-12-26T00:00:00Z".to_string(),
            content_hash: format!("chunk-hash-{id}"),
        }
    }

    #[test]
    fn test_timeline_sorts_newest_first_filters_namespace_and_caps_limit() {
        let memories = vec![
            sample_memory(
                "m1",
                "work",
                "claude",
                true,
                "2026-12-24T08:00:00Z",
                "2026-12-26T09:00:00Z",
                "Use hybrid BM25 + vector retrieval.",
            ),
            sample_memory(
                "m2",
                "personal",
                "codex",
                false,
                "2026-12-26T10:00:00Z",
                "",
                "Personal note in another namespace.",
            ),
        ];
        let docs = vec![
            sample_doc(
                "d1",
                BrainDocKind::ObsidianNote,
                "work",
                "obsidian",
                "2026-12-25T12:00:00Z",
                "",
                "Obsidian design note.",
            ),
            // Memory-kind documents are skipped so memories are not duplicated.
            sample_doc(
                "d-mem-dup",
                BrainDocKind::Memory,
                "work",
                "claude",
                "2026-12-26T11:00:00Z",
                "",
                "Duplicate ingested memory.",
            ),
            sample_doc(
                "d2",
                BrainDocKind::CodeFile,
                "work",
                "local_code",
                "2026-12-26T12:00:00+07:00",
                "",
                "Code doc with Bangkok timezone offset (05:00Z).",
            ),
        ];

        let work_all = build_timeline_from_items(&memories, &docs, Some("WORK"), 10);
        assert_eq!(work_all.len(), 3);
        // m1 updated_at = 2026-12-26T09:00:00Z -> newest
        // d2 created_at = 2026-12-26T05:00:00Z -> second
        // d1 created_at = 2026-12-25T12:00:00Z -> oldest
        assert_eq!(work_all[0].id, "m1");
        assert_eq!(work_all[0].entry_type, "memory:decision");
        assert_eq!(work_all[1].id, "d2");
        assert_eq!(work_all[1].entry_type, "code_file");
        assert_eq!(work_all[2].id, "d1");
        assert_eq!(work_all[2].entry_type, "obsidian_note");

        // Limit of 0 is clamped to 1 (`limit.max(1)`).
        let capped = build_timeline_from_items(&memories, &docs, None, 0);
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].id, "m2");
    }

    #[test]
    fn test_make_snippet_thai_utf8_safe() {
        let thai = "สวัสดีครับ\n\n  โรงงานปัญญา   PanyaForge Second Brain";
        let short = make_snippet(thai, 5);
        assert_eq!(short, "สวัสดี…");

        let exact = make_snippet("  สวัสดี\tครับ  ", 50);
        assert_eq!(exact, "สวัสดี ครับ");
    }

    #[test]
    fn test_overview_aggregates_all_counts_sources_rag_and_graph() {
        let memories = vec![
            sample_memory("m1", "work", "claude", true, "2026-12-26T01:00:00Z", "", "a"),
            sample_memory("m2", "default", "codex", false, "2026-12-26T02:00:00Z", "", "b"),
        ];
        let docs = vec![
            sample_doc(
                "d1",
                BrainDocKind::ObsidianNote,
                "work",
                "obsidian",
                "2026-12-26T03:00:00Z",
                "",
                "note",
            ),
            sample_doc(
                "d2",
                BrainDocKind::CodeFile,
                "infra",
                "local_code",
                "2026-12-26T04:00:00Z",
                "",
                "fn main() {}",
            ),
        ];
        let chunks = vec![
            sample_chunk("c1", "d1", "work", "obsidian"),
            sample_chunk("c2", "d2", "infra", "local_code"),
            sample_chunk("c3", "d2", "infra", "local_code"),
        ];
        let rag_stats = RagIndexStats {
            chunks_indexed: 3,
            vocab_size: 128,
            avg_doc_len: 42.5,
            embedding_dim: 256,
            embedding_provider: "local_hash".to_string(),
            indexed_at: "2026-12-26T05:00:00Z".to_string(),
            elapsed_ms: 12,
        };
        let graph = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T06:00:00Z".to_string(),
            entities: vec![GraphEntity {
                id: "e1".to_string(),
                name: "PanyaForge".to_string(),
                canonical_key: "panyaforge".to_string(),
                entity_type: EntityType::Project,
                aliases: Vec::new(),
                description: String::new(),
                namespaces: vec!["work".to_string()],
                source_doc_ids: vec!["d1".to_string()],
                source_chunk_ids: vec!["c1".to_string()],
                mention_count: 2,
                degree: 1,
                pagerank: 0.5,
                community_id: Some(0),
                first_seen: "2026-12-26T01:00:00Z".to_string(),
                last_seen: "2026-12-26T06:00:00Z".to_string(),
            }],
            edges: vec![GraphEdge {
                id: "edge1".to_string(),
                source_id: "e1".to_string(),
                target_id: "e1".to_string(),
                relation: "uses".to_string(),
                weight: 1.0,
                evidence: Vec::new(),
                source_chunk_ids: vec!["c1".to_string()],
                first_seen: "2026-12-26T01:00:00Z".to_string(),
                last_seen: "2026-12-26T06:00:00Z".to_string(),
            }],
            claims: Vec::new(),
            communities: vec![GraphCommunity {
                id: 0,
                level: 0,
                title: "Core".to_string(),
                summary_en: "Core community".to_string(),
                summary_th: "กลุ่มหลัก".to_string(),
                entity_ids: vec!["e1".to_string()],
                top_entities: vec!["PanyaForge".to_string()],
                top_relations: vec!["uses".to_string()],
                key_findings: Vec::new(),
                density: 1.0,
                rank_score: 1.0,
            }],
        };

        let overview =
            build_overview_from_parts(&memories, &docs, &chunks, Some(rag_stats), Some(graph));
        assert_eq!(overview.memories_count, 2);
        assert_eq!(overview.pinned_memories, 1);
        assert_eq!(overview.documents_count, 2);
        assert_eq!(overview.chunks_count, 3);
        assert_eq!(overview.namespaces, vec!["default", "infra", "work"]);
        assert_eq!(
            overview.connected_sources,
            vec!["claude", "codex", "local_code", "obsidian"]
        );
        assert_eq!(overview.rag_indexed_chunks, 3);
        assert_eq!(overview.rag_vocab_size, 128);
        assert_eq!(overview.rag_embedding_dim, 256);
        assert_eq!(overview.rag_embedding_provider, "local_hash");
        assert_eq!(
            overview.last_indexed_at.as_deref(),
            Some("2026-12-26T05:00:00Z")
        );
        assert_eq!(overview.graph_entities, 1);
        assert_eq!(overview.graph_edges, 1);
        assert_eq!(overview.graph_communities, 1);
        assert_eq!(
            overview.last_graph_built_at.as_deref(),
            Some("2026-12-26T06:00:00Z")
        );
    }

    #[test]
    fn test_empty_store_overview_and_timeline() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let timeline = build_timeline(&paths, None, 10).unwrap();
        assert!(timeline.is_empty());

        let overview = brain_overview(&paths).unwrap();
        assert_eq!(overview.memories_count, 0);
        assert_eq!(overview.pinned_memories, 0);
        assert_eq!(overview.documents_count, 0);
        assert_eq!(overview.chunks_count, 0);
        assert!(overview.namespaces.is_empty());
        assert!(overview.connected_sources.is_empty());
        assert_eq!(overview.rag_indexed_chunks, 0);
        assert_eq!(overview.graph_entities, 0);
        assert!(overview.last_indexed_at.is_none());
        assert!(overview.last_graph_built_at.is_none());
    }

    #[test]
    fn test_sync_second_brain_end_to_end() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        std::fs::create_dir_all(&notes_dir).unwrap();
        std::fs::write(
            notes_dir.join("architecture.md"),
            "# PanyaForge Architecture\n\n\
             [[PanyaForge]] uses [[Rust]] and [[Hybrid RAG]] with [[GraphRAG]] for local search.\n\
             The `sync_second_brain` pipeline refreshes documents, vectors, and knowledge graph entities.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);
        paths.ensure_dirs().unwrap();

        remember(
            &paths,
            RememberRequest {
                content: "PanyaForge stores Second Brain memories in JSONL and indexes them with BM25 and GraphRAG.".to_string(),
                title: Some("Second Brain Storage".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["architecture".to_string()],
                source_agent: Some("claude".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let cfg = BrainIngestConfig {
            namespace: "work".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            paths: vec![notes_dir.to_string_lossy().into_owned()],
            ..BrainIngestConfig::default()
        };

        let result = sync_second_brain(&paths, &cfg).unwrap();

        assert!(result["ingest"].is_object());
        assert!(result["rag"].is_object());
        assert!(result["graph"].is_object());
        assert!(result["overview"].is_object());

        let docs_total = result["ingest"]["documents_total"].as_u64().unwrap();
        let chunks_total = result["ingest"]["chunks_total"].as_u64().unwrap();
        assert!(docs_total >= 2);
        assert!(chunks_total >= 2);
        assert!(result["ingest"]["memories_ingested"].as_u64().unwrap() >= 1);
        assert!(result["ingest"]["files_ingested"].as_u64().unwrap() >= 1);

        let rag_chunks = result["rag"]["chunks_indexed"].as_u64().unwrap();
        assert_eq!(rag_chunks, chunks_total);
        assert!(result["rag"]["vocab_size"].as_u64().unwrap() > 0);
        assert!(result["rag"]["embedding_dim"].as_u64().unwrap() > 0);
        assert!(result["rag"]["indexed_at"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));

        let graph_entities = result["graph"]["entities_count"].as_u64().unwrap();
        assert!(graph_entities > 0);
        assert_eq!(
            result["graph"]["docs_processed"].as_u64().unwrap(),
            docs_total
        );
        assert_eq!(
            result["graph"]["chunks_processed"].as_u64().unwrap(),
            chunks_total
        );
        assert!(result["graph"]["built_at"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));

        assert_eq!(result["overview"]["memories_count"].as_u64().unwrap(), 1);
        assert_eq!(result["overview"]["pinned_memories"].as_u64().unwrap(), 1);
        assert_eq!(
            result["overview"]["documents_count"].as_u64().unwrap(),
            docs_total
        );
        assert_eq!(
            result["overview"]["chunks_count"].as_u64().unwrap(),
            chunks_total
        );
        assert_eq!(
            result["overview"]["rag_indexed_chunks"].as_u64().unwrap(),
            rag_chunks
        );
        assert_eq!(
            result["overview"]["graph_entities"].as_u64().unwrap(),
            graph_entities
        );
        assert!(result["overview"]["last_indexed_at"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));
        assert!(result["overview"]["last_graph_built_at"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));
    }

    #[test]
    fn test_backup_bundle_round_trip_and_idempotent_reimport() {
        let src_dir = tempdir().unwrap();
        let src_paths = StorePaths::from_root(src_dir.path().join("src_store"));
        src_paths.ensure_dirs().unwrap();

        remember(
            &src_paths,
            RememberRequest {
                content: "Prefer local-first JSONL stores for portable backups.".to_string(),
                title: Some("Storage Decision".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["storage".to_string(), "backup".to_string()],
                source_agent: Some("claude".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();
        remember(
            &src_paths,
            RememberRequest {
                content: "โรงงานปัญญา รองรับการสำรองข้อมูลและกู้คืนแบบไม่ซ้ำซ้อน".to_string(),
                title: Some("บันทึกภาษาไทย".to_string()),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("thai".to_string()),
                tags: vec!["thai".to_string()],
                source_agent: Some("user".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let note_path = src_dir.path().join("guide.md");
        std::fs::write(
            &note_path,
            "# Backup Guide\n\n\
             PanyaForge exports memories and documents into a single portable JSON bundle.\n\
             Re-importing the bundle skips duplicate memories and documents cleanly.\n",
        )
        .unwrap();
        ingest_single_path(&src_paths, &note_path, "work", true).unwrap();

        let bundle_path = src_dir.path().join("exports").join("brain-backup.json");
        let exported = export_brain_bundle(&src_paths, &bundle_path).unwrap();
        assert_eq!(exported.version, BACKUP_BUNDLE_VERSION);
        assert_eq!(exported.app_version, env!("CARGO_PKG_VERSION"));
        assert!(!exported.exported_at.is_empty());
        assert_eq!(exported.memories.len(), 2);
        assert_eq!(exported.documents.len(), 1);
        assert_eq!(exported.overview.memories_count, 2);
        assert_eq!(exported.overview.documents_count, 1);
        assert!(bundle_path.is_file());

        // Restore into a completely fresh tempdir store.
        let dst_dir = tempdir().unwrap();
        let dst_paths = StorePaths::from_root(dst_dir.path().join("dst_store"));
        let first_import = import_brain_bundle(&dst_paths, &bundle_path).unwrap();
        assert_eq!(first_import["memories_imported"].as_u64(), Some(2));
        assert_eq!(first_import["documents_imported"].as_u64(), Some(1));
        assert_eq!(first_import["documents_skipped"].as_u64(), Some(0));

        let restored_memories = load_all_memories(&dst_paths).unwrap();
        let restored_docs = load_documents(&dst_paths).unwrap();
        let restored_chunks = load_chunks(&dst_paths).unwrap();
        assert_eq!(restored_memories.len(), 2);
        assert_eq!(restored_docs.len(), 1);
        assert!(!restored_chunks.is_empty());
        assert_eq!(restored_docs[0].id, exported.documents[0].id);

        // Idempotent re-import must create 0 duplicates.
        let second_import = import_brain_bundle(&dst_paths, &bundle_path).unwrap();
        assert_eq!(second_import["memories_imported"].as_u64(), Some(0));
        assert_eq!(second_import["documents_imported"].as_u64(), Some(0));
        assert_eq!(second_import["documents_skipped"].as_u64(), Some(1));
        assert_eq!(load_all_memories(&dst_paths).unwrap().len(), 2);
        assert_eq!(load_documents(&dst_paths).unwrap().len(), 1);
        assert_eq!(load_chunks(&dst_paths).unwrap().len(), restored_chunks.len());

        // A document with a different id but identical content_hash is also skipped.
        let mut renamed_bundle = exported;
        renamed_bundle.documents[0].id = "doc-renamed-same-hash".to_string();
        let renamed_path = dst_dir.path().join("renamed-bundle.json");
        let renamed_json = serde_json::to_string_pretty(&renamed_bundle).unwrap();
        std::fs::write(&renamed_path, renamed_json).unwrap();
        let third_import = import_brain_bundle(&dst_paths, &renamed_path).unwrap();
        assert_eq!(third_import["memories_imported"].as_u64(), Some(0));
        assert_eq!(third_import["documents_imported"].as_u64(), Some(0));
        assert_eq!(third_import["documents_skipped"].as_u64(), Some(1));
        assert_eq!(load_documents(&dst_paths).unwrap().len(), 1);
    }

    #[test]
    fn test_backup_bundle_export_redacts_secrets() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let secret_openai = "sk-proj-SecretToken1234567890abcdef";
        let secret_db_pw = "supersecretpw99";
        let secret_gh = "ghp_1234567890abcdefghijklmnopqrstuvwxyz";
        let secret_aws = "AKIAIOSFODNN7EXAMPLE";

        // Seed raw unredacted records directly on disk to verify defensive export redaction.
        let mut mem = sample_memory(
            "m-secret",
            "work",
            "claude",
            false,
            "2026-12-26T00:00:00Z",
            "",
            &format!("OpenAI key is {secret_openai} for staging."),
        );
        mem.title = format!("DB postgres://admin:{secret_db_pw}@db.internal:5432/prod");
        mem.metadata
            .insert("token".to_string(), secret_openai.to_string());
        write_jsonl_atomic(&memory::memories_file(&paths), &[mem]).unwrap();

        let mut doc = sample_doc(
            "d-secret",
            BrainDocKind::Markdown,
            "work",
            "file:secrets.md",
            "2026-12-26T00:00:00Z",
            "",
            &format!("GitHub token {secret_gh} and AWS {secret_aws}"),
        );
        doc.title = format!("Deploy key {secret_aws}");
        doc.metadata
            .insert("aws_key".to_string(), secret_aws.to_string());
        write_jsonl_atomic(&ingest::documents_file(&paths), &[doc]).unwrap();

        let bundle_path = dir.path().join("redacted-backup.json");
        let exported = export_brain_bundle(&paths, &bundle_path).unwrap();
        let raw_json = std::fs::read_to_string(&bundle_path).unwrap();

        for secret in [secret_openai, secret_db_pw, secret_gh, secret_aws] {
            assert!(
                !raw_json.contains(secret),
                "exported backup JSON leaked secret: {secret}"
            );
        }
        assert!(raw_json.contains("[REDACTED]"));
        assert!(exported.memories[0].content.contains("[REDACTED]"));
        assert!(exported.memories[0].title.contains("[REDACTED]"));
        assert_eq!(
            exported.memories[0].metadata.get("token").map(String::as_str),
            Some("[REDACTED]")
        );
        assert!(exported.documents[0].content.contains("[REDACTED]"));
        assert!(exported.documents[0].title.contains("[REDACTED]"));
        assert_eq!(
            exported.documents[0]
                .metadata
                .get("aws_key")
                .map(String::as_str),
            Some("[REDACTED]")
        );
    }

    #[test]
    fn test_backup_bundle_import_rejects_invalid_version() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        for bad_version in [0u32, 99u32] {
            let bad_bundle = BrainBackupBundle {
                version: bad_version,
                exported_at: "2026-12-26T00:00:00Z".to_string(),
                app_version: env!("CARGO_PKG_VERSION").to_string(),
                memories: Vec::new(),
                documents: Vec::new(),
                overview: BrainOverview::default(),
            };
            let bundle_path = dir.path().join(format!("bad-v{bad_version}.json"));
            std::fs::write(
                &bundle_path,
                serde_json::to_string_pretty(&bad_bundle).unwrap(),
            )
            .unwrap();
            assert!(import_brain_bundle(&paths, &bundle_path).is_err());
        }
    }

    #[test]
    fn test_forget_and_sync_removes_memory_corpus_and_rag_indexes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let mem_target = remember(
            &paths,
            RememberRequest {
                content: "Use QuantumWalrusCache for low-latency staging queries.".to_string(),
                title: Some("QuantumWalrusCache Decision".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["cache".to_string()],
                source_agent: Some("claude".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        let mem_keep = remember(
            &paths,
            RememberRequest {
                content: "Keep PersistentOtterStore for long-term archival snapshots.".to_string(),
                title: Some("PersistentOtterStore Decision".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                tags: vec!["storage".to_string()],
                source_agent: Some("codex".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let chunk_target = sync_memory_to_corpus(&paths, &mem_target).unwrap();
        let chunk_keep = sync_memory_to_corpus(&paths, &mem_keep).unwrap();
        crate::rag::index_brain(&paths).unwrap();

        assert_eq!(load_all_memories(&paths).unwrap().len(), 2);
        assert_eq!(load_documents(&paths).unwrap().len(), 2);
        assert_eq!(load_chunks(&paths).unwrap().len(), 2);

        let bm25_before = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25_before.doc_count(), 2);
        assert!(bm25_before
            .search("QuantumWalrusCache", 5)
            .iter()
            .any(|(id, _, _)| id == &chunk_target.id));

        let vector_before = crate::rag::vector::VectorIndex::load(&paths)
            .unwrap()
            .unwrap();
        assert_eq!(vector_before.len(), 2);
        assert!(vector_before.vector_for(&chunk_target.id).is_some());
        assert!(vector_before.vector_for(&chunk_keep.id).is_some());

        // Single call deletes memory from memories.jsonl, documents.jsonl, chunks.jsonl,
        // and both persisted BM25 + Vector RAG indexes.
        assert!(forget_and_sync(&paths, &mem_target.id).unwrap());

        let remaining_memories = load_all_memories(&paths).unwrap();
        assert_eq!(remaining_memories.len(), 1);
        assert_eq!(remaining_memories[0].id, mem_keep.id);

        let target_doc_id = format!("memdoc:{}", mem_target.id);
        let keep_doc_id = format!("memdoc:{}", mem_keep.id);

        let remaining_docs = load_documents(&paths).unwrap();
        assert_eq!(remaining_docs.len(), 1);
        assert!(remaining_docs.iter().all(|doc| doc.id != target_doc_id));
        assert_eq!(remaining_docs[0].id, keep_doc_id);

        let remaining_chunks = load_chunks(&paths).unwrap();
        assert_eq!(remaining_chunks.len(), 1);
        assert!(remaining_chunks
            .iter()
            .all(|chunk| chunk.id != chunk_target.id && chunk.doc_id != target_doc_id));
        assert_eq!(remaining_chunks[0].id, chunk_keep.id);

        let bm25_after = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25_after.doc_count(), 1);
        assert!(bm25_after
            .search("QuantumWalrusCache", 5)
            .iter()
            .all(|(id, _, _)| id != &chunk_target.id));
        assert!(bm25_after
            .search("PersistentOtterStore", 5)
            .iter()
            .any(|(id, _, _)| id == &chunk_keep.id));

        let vector_after = crate::rag::vector::VectorIndex::load(&paths)
            .unwrap()
            .unwrap();
        assert_eq!(vector_after.len(), 1);
        assert!(vector_after.vector_for(&chunk_target.id).is_none());
        assert!(vector_after.vector_for(&chunk_keep.id).is_some());

        let stats_after = crate::rag::load_stats(&paths).unwrap();
        assert_eq!(stats_after.chunks_indexed, 1);

        // Missing or blank IDs return Ok(false) without disturbing remaining records.
        assert!(!forget_and_sync(&paths, &mem_target.id).unwrap());
        assert!(!forget_and_sync(&paths, "   ").unwrap());
        assert_eq!(load_all_memories(&paths).unwrap().len(), 1);
        assert_eq!(load_documents(&paths).unwrap().len(), 1);
        assert_eq!(load_chunks(&paths).unwrap().len(), 1);
    }
}
