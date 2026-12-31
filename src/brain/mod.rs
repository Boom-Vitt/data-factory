pub mod belief_revision;
pub mod audit_chain;
pub mod blackboard;
pub mod chunker;
pub mod consolidate;
pub mod episodic_replay;
pub mod drift_guard;
pub mod contradiction_matrix;
pub mod exclude;
pub mod export_noseknows;
pub mod goal_dag;
pub mod heal;
pub mod ingest;
pub mod learn;
pub mod lease_arbiter;
pub mod mailbox;
pub mod maintenance_scheduler;
pub mod memory;
pub mod memory_tiering;
pub mod policy_firewall;
pub mod merkle_sync;
pub mod metrics_slo;
pub mod skill_registry;
pub mod start;
pub mod sync_bundle;
pub mod tokens;
pub mod types;
pub mod video_skill;
pub mod watcher;
pub mod workflows;
pub mod working_ring;
pub mod workspace;

pub use blackboard::{
    blackboard_path, list_blackboard, list_blackboard_scoped, post_blackboard,
    prune_expired_blackboard, resolve_blackboard_entry, BlackboardEntry, BlackboardKind,
    BlackboardPostRequest,
};
pub use chunker::{
    annotate_relative_date_anchors, append_calendar_anchors_non_destructive,
    segment_session_by_topic, TopicSegment,
};
pub use consolidate::{
    build_skill_graph_nodes, compute_memory_retention, compute_skill_retention,
    consolidate_memories_sleep, is_corroborated_skill, load_mined_skills,
    mine_procedural_skills, render_skill_markdown, report_skill_outcome, save_mined_skills,
    skills_file_path, upsert_merge_skills, ConsolidatedCard, ConsolidationConfig,
    ConsolidationReport, ExecStats, ProofRef, RetentionScore, SkillGraphNode, SkillLevel,
    SkillPlaybook, SkillProvenance, SkillStatus,
};
pub use exclude::{
    add_excluded_folder, is_path_excluded, list_excluded_folders, purge_excluded_from_brain,
    remove_excluded_folder, ExcludePurgeReport,
};
pub use export_noseknows::{
    export_panyaforge_to_noseknows_md, NoseKnowsExportConfig, NoseKnowsExportReport,
};
pub use heal::{
    run_brain_heal, run_brain_heal_scoped, BrainHealConfig, BrainHealthReport,
    ContradictionCandidate, DuplicateCluster, StaleRepairBrief,
};
pub use ingest::{
    detect_git_repo_context, ingest_brain, ingest_single_path, load_chunks, load_documents,
    prune_missing_file_docs, remove_memory_from_corpus, remove_skill_from_corpus,
    sync_memory_to_corpus, sync_skill_to_corpus,
};
pub use learn::{
    approve_draft, draft_from_corrections_local, list_pending_drafts, reject_draft,
    scan_corrections, DraftKind, LearnScanReport, LearningDraft,
};
pub use memory::{
    assess_memory_surprise, cascade_invalidation_for_changed_id, compute_dependency_key,
    detect_stale_derived_memories_scoped, export_memories_markdown, find_potential_conflicts,
    forget, forget_with_correlation_audit, list_active_memories, list_active_memories_scoped,
    list_memories, list_namespaces, load_all_memories, memory_history, memory_stats, recall,
    recall_scoped, remember, remember_many, remember_with_surprise_gate, repair_derived_memory,
    scan_correlated_leaks_scoped, set_pinned, update_memory, verify_memory_quote,
    verify_quote_in_sources, MemoryConflict, MemoryNamespaceStats, QuoteVerificationResult,
    SurpriseAssessment, SurpriseGateConfig, SurpriseWriteAction, SurpriseWriteResult,
    UpdateMemoryRequest,
};
pub use start::{build_brain_start, BrainStartBriefing, BrainStartRequest, StandingRuleItem};
pub use sync_bundle::{
    export_sync_bundle, import_sync_bundle, read_sync_bundle_file, verify_sync_bundle_integrity,
    write_sync_bundle_file, PortableSyncBundle, SyncBundleOptions, SyncMergeReport,
};
pub use tokens::{
    authenticate_request, create_guest_token, extract_bearer_token, list_guest_tokens,
    narrow_scopes, revoke_guest_token, AuthContext, CreatedGuestToken, GuestTokenRecord,
    TokenPermission,
};
pub use watcher::{
    load_watch_config, load_watch_state, save_watch_config, scan_watch_delta,
    sync_watched_paths_once, watch_config_path, watch_state_path, FileFingerprint,
    WatchConfig, WatchDelta, WatchState, WatchSyncReport,
};
pub use workflows::{
    detect_knowledge_gaps_scoped, mine_recurring_workflows_scoped, GapCategory, KnowledgeGap,
    KnowledgeGapReport, MinedWorkflow, RecurringErrorFix, WorkflowMiningReport,
};
pub use workspace::{
    check_topic_drift_scoped, checkpoint_task, clear_temp_memories, complete_agent, complete_task,
    get_task_stack_scoped, interrupt_task, list_suspended_task_reminders_scoped,
    promote_temp_memory, read_temp_memories_scoped, register_agent, resume_task, start_task,
    workspace_overview_scoped, workspace_path, write_temp_memory, AgentCompleteRequest,
    AgentCompleteResult, AgentRecord, AgentRegisterRequest, AgentRegisterResult, AgentStatus,
    AgentTreeNode, DriftLevel, DriftRecommendedAction, OwnershipConflict, PullbackBriefing,
    SuspendedTaskReminder, TaskCheckpointRequest, TaskCompleteRequest, TaskCompleteResult,
    TaskFrame, TaskFrameStatus, TaskInterruptRequest, TaskInterruptResult, TaskPriority,
    TaskResumeRequest, TaskStackView, TaskStartRequest, TaskStep, TaskStepStatus,
    TempMemoryClearRequest, TempMemoryClearResult, TempMemoryItem, TempMemoryKind,
    TempMemoryPromoteRequest, TempMemoryPromoteResult, TempMemoryReadQuery, TempMemoryVisibility,
    TempMemoryWriteRequest, TopicDriftAssessment, TopicDriftRequest, WorkspaceOverview,
};

use self::types::{
    BrainChunk, BrainDocKind, BrainDocument, BrainIngestConfig, BrainOverview,
    BrainOverviewExtended, BrainOverviewGovernance, BrainTimelineEntry, KnowledgeGraphSnapshot,
    MemoryItem, RagIndexStats, RememberRequest,
};
pub use video_skill::*;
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

/// Aggregate high-level counts and status across Second Brain memories, documents,
/// chunks, Hybrid RAG index stats, and Knowledge Graph snapshot counts, strictly
/// scoped to `allowed_scopes` when `Some`.
///
/// - When `allowed_scopes` is `None`, delegates to [`brain_overview`].
/// - When `allowed_scopes` is `Some(scopes)`, filters memories, documents, and chunks
///   to namespaces matching `scopes` (case-insensitive; empty `scopes` yields zero counts)
///   and scopes Knowledge Graph counts to entities, edges, and communities backed by
///   allowed document IDs.
pub fn brain_overview_scoped(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<BrainOverview> {
    let Some(scopes) = allowed_scopes else {
        return brain_overview(paths);
    };

    let allowed: HashSet<String> = scopes
        .iter()
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    if allowed.is_empty() {
        return Ok(BrainOverview::default());
    }

    let memories: Vec<MemoryItem> = load_all_memories(paths)?
        .into_iter()
        .filter(|m| namespace_in_scopes(&m.namespace, &allowed))
        .collect();
    let documents: Vec<BrainDocument> = load_documents(paths)?
        .into_iter()
        .filter(|d| namespace_in_scopes(&d.namespace, &allowed))
        .collect();

    let mut chunks = Vec::new();
    let mut disallowed_chunk_ids = HashSet::new();
    for chunk in load_chunks(paths)? {
        if namespace_in_scopes(&chunk.namespace, &allowed) {
            chunks.push(chunk);
        } else {
            disallowed_chunk_ids.insert(chunk.id);
        }
    }

    let rag_stats = if chunks.is_empty() {
        None
    } else {
        crate::rag::load_stats(paths).map(|mut stats| {
            stats.chunks_indexed = stats.chunks_indexed.min(chunks.len());
            stats
        })
    };

    let allowed_doc_ids: HashSet<&str> = documents
        .iter()
        .map(|d| d.id.as_str())
        .chain(chunks.iter().map(|c| c.doc_id.as_str()))
        .collect();
    let allowed_chunk_ids: HashSet<&str> = chunks.iter().map(|c| c.id.as_str()).collect();
    let disallowed_chunk_refs: HashSet<&str> =
        disallowed_chunk_ids.iter().map(String::as_str).collect();

    let graph = crate::graphrag::graph::load_graph(paths)?.and_then(|snapshot| {
        filter_graph_for_scopes(
            snapshot,
            &allowed,
            &allowed_doc_ids,
            &allowed_chunk_ids,
            &disallowed_chunk_refs,
        )
    });

    Ok(build_overview_from_parts(
        &memories, &documents, &chunks, rag_stats, graph,
    ))
}

/// Aggregate high-level counts and status across Second Brain memories, documents,
/// chunks, Hybrid RAG index stats, Knowledge Graph snapshot counts, and Round 3
/// governance counters (`excluded_folders_count`, `pending_drafts_count`,
/// `active_guest_tokens_count`).
///
/// - When `allowed_scopes` is `None` (local/master admin): populates governance
///   counts accurately across excluded folders, pending drafts, and active
///   (non-revoked, non-expired) guest tokens.
/// - When `allowed_scopes` is `Some(_)` (scoped guest token): zeroes all
///   governance counts (`BrainOverviewGovernance::default()`) so guest callers
///   cannot enumerate admin excluded folders, pending drafts, or other guest tokens.
pub fn brain_overview_extended(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<BrainOverviewExtended> {
    let overview = brain_overview_scoped(paths, allowed_scopes)?;
    let governance = if allowed_scopes.is_none() {
        let excluded_folders_count = list_excluded_folders(paths)?.len();
        let pending_drafts_count = list_pending_drafts(paths, None)?.len();
        let now = Utc::now();
        let active_guest_tokens_count = list_guest_tokens(paths)?
            .into_iter()
            .filter(|rec| is_guest_token_active(rec, now))
            .count();
        BrainOverviewGovernance {
            excluded_folders_count,
            pending_drafts_count,
            active_guest_tokens_count,
        }
    } else {
        BrainOverviewGovernance::default()
    };

    Ok(overview.with_governance(governance))
}

/// Returns `(level1_count, level2_count)` from the persisted hierarchical RAPTOR
/// summary pyramid (`rag/raptor_tree.json`), returning `(0, 0)` cleanly if absent.
pub fn raptor_summary_counts(paths: &StorePaths) -> (usize, usize) {
    match crate::rag::raptor::load_raptor_tree(paths) {
        Ok(Some(tree)) => (tree.level1_count, tree.level2_count),
        _ => (0, 0),
    }
}

/// Returns `(files_count, symbols_count, edges_count)` from the persisted
/// multi-language code dependency & blast-radius graph (`graph/code_impact.json`),
/// returning `(0, 0, 0)` cleanly if absent or unreadable.
pub fn code_impact_counts(paths: &StorePaths) -> (usize, usize, usize) {
    match crate::graphrag::code_impact::load_code_impact(paths) {
        Ok(Some(idx)) => (idx.files_indexed.len(), idx.symbols.len(), idx.edges.len()),
        _ => (0, 0, 0),
    }
}

/// Returns `(feedback_events, ledger_cycles)` from the Phase 29 self-improving flywheel.
pub fn flywheel_counts(paths: &StorePaths) -> (usize, usize) {
    crate::bridge::flywheel::flywheel_counts(paths)
}

/// Returns `Some((winner, panyaforge_overall, gain_vs_hybrid))` if a Phase 30 benchmark report exists.
pub fn latest_benchmark_summary(paths: &StorePaths) -> Option<(String, f64, f64)> {
    crate::bridge::benchmark::benchmark_status(paths)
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
    mem.derived_from = mem
        .derived_from
        .into_iter()
        .map(|id| crate::redact::redact(&id))
        .collect();
    mem.falsified_reason = mem.falsified_reason.as_deref().map(crate::redact::redact);
    mem.benchmark_delta = mem.benchmark_delta.as_deref().map(crate::redact::redact);
    mem.concept_edges = mem
        .concept_edges
        .into_iter()
        .map(|mut edge| {
            edge.target_id = crate::redact::redact(&edge.target_id);
            edge.note = edge.note.as_deref().map(crate::redact::redact);
            edge
        })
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
        idea_status: mem.idea_status,
        derived_from: mem.derived_from,
        falsified_reason: mem.falsified_reason.as_deref().and_then(non_empty_trimmed),
        benchmark_delta: mem.benchmark_delta.as_deref().and_then(non_empty_trimmed),
        concept_edges: mem.concept_edges,
        surprise_gate: false,
        valid_from: None,
        valid_until: None,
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

fn namespace_in_scopes(item_ns: &str, allowed: &HashSet<String>) -> bool {
    let normalized = item_ns.trim().to_lowercase();
    !normalized.is_empty() && allowed.contains(&normalized)
}

fn filter_graph_for_scopes(
    snapshot: KnowledgeGraphSnapshot,
    allowed_scopes: &HashSet<String>,
    allowed_doc_ids: &HashSet<&str>,
    allowed_chunk_ids: &HashSet<&str>,
    disallowed_chunk_ids: &HashSet<&str>,
) -> Option<KnowledgeGraphSnapshot> {
    let entities: Vec<_> = snapshot
        .entities
        .into_iter()
        .filter(|entity| {
            if !entity.source_doc_ids.is_empty() {
                entity
                    .source_doc_ids
                    .iter()
                    .any(|doc_id| allowed_doc_ids.contains(doc_id.as_str()))
            } else if !entity.source_chunk_ids.is_empty() {
                entity
                    .source_chunk_ids
                    .iter()
                    .any(|chunk_id| allowed_chunk_ids.contains(chunk_id.as_str()))
            } else {
                entity
                    .namespaces
                    .iter()
                    .any(|ns| namespace_in_scopes(ns, allowed_scopes))
            }
        })
        .collect();

    if entities.is_empty() {
        return None;
    }

    let (edges, claims, communities) = {
        let allowed_entity_ids: HashSet<&str> = entities.iter().map(|e| e.id.as_str()).collect();

        let edges = snapshot
            .edges
            .into_iter()
            .filter(|edge| {
                if !allowed_entity_ids.contains(edge.source_id.as_str())
                    || !allowed_entity_ids.contains(edge.target_id.as_str())
                {
                    return false;
                }
                if edge.source_chunk_ids.is_empty()
                    || edge
                        .source_chunk_ids
                        .iter()
                        .any(|cid| allowed_chunk_ids.contains(cid.as_str()))
                {
                    return true;
                }
                !edge
                    .source_chunk_ids
                    .iter()
                    .any(|cid| disallowed_chunk_ids.contains(cid.as_str()))
            })
            .collect::<Vec<_>>();

        let claims = snapshot
            .claims
            .into_iter()
            .filter(|claim| allowed_entity_ids.contains(claim.subject_id.as_str()))
            .collect::<Vec<_>>();

        let communities = snapshot
            .communities
            .into_iter()
            .filter(|comm| {
                comm.entity_ids
                    .iter()
                    .any(|id| allowed_entity_ids.contains(id.as_str()))
            })
            .collect::<Vec<_>>();

        (edges, claims, communities)
    };

    Some(KnowledgeGraphSnapshot {
        version: snapshot.version,
        built_at: snapshot.built_at,
        entities,
        edges,
        claims,
        communities,
    })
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

fn is_guest_token_active(rec: &GuestTokenRecord, now: DateTime<Utc>) -> bool {
    if rec.revoked || rec.scopes.is_empty() {
        return false;
    }
    rec.expires_at
        .as_deref()
        .is_none_or(|raw| parse_timestamp(raw).is_some_and(|exp| exp > now))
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
            ..Default::default()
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

        let secret_openai = concat!("sk-", "proj-SecretToken1234567890abcdef");
        let secret_db_pw = "supersecretpw99";
        let secret_gh = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
        let secret_aws = concat!("AK", "IAIOSFODNN7EXAMPLE");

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

    #[test]
    fn test_brain_overview_scoped_enforces_strict_namespace_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let memories = [
            sample_memory(
                "m-work-1",
                "work",
                "claude",
                true,
                "2026-12-26T01:00:00Z",
                "",
                "Work architecture decision.",
            ),
            sample_memory(
                "m-work-2",
                "work",
                "codex",
                false,
                "2026-12-26T02:00:00Z",
                "",
                "Work follow-up note.",
            ),
            sample_memory(
                "m-personal-1",
                "personal",
                "user",
                true,
                "2026-12-26T03:00:00Z",
                "",
                "Personal weekend checklist.",
            ),
            sample_memory(
                "m-secret-1",
                "secret",
                "internal-bot",
                true,
                "2026-12-26T04:00:00Z",
                "",
                "Secret payroll notes.",
            ),
        ];
        write_jsonl_atomic(&memory::memories_file(&paths), &memories).unwrap();

        let docs = [
            sample_doc(
                "d-work-1",
                BrainDocKind::ObsidianNote,
                "work",
                "obsidian",
                "2026-12-26T01:00:00Z",
                "",
                "Work design doc",
            ),
            sample_doc(
                "d-work-2",
                BrainDocKind::CodeFile,
                "work",
                "local_code",
                "2026-12-26T02:00:00Z",
                "",
                "fn work() {}",
            ),
            sample_doc(
                "d-personal-1",
                BrainDocKind::Markdown,
                "personal",
                "notes",
                "2026-12-26T03:00:00Z",
                "",
                "Personal journal",
            ),
            sample_doc(
                "d-secret-1",
                BrainDocKind::Markdown,
                "secret",
                "vault",
                "2026-12-26T04:00:00Z",
                "",
                "Confidential vault entry",
            ),
        ];
        write_jsonl_atomic(&ingest::documents_file(&paths), &docs).unwrap();

        let chunks = [
            sample_chunk("c-work-1", "d-work-1", "work", "obsidian"),
            sample_chunk("c-work-2", "d-work-2", "work", "local_code"),
            sample_chunk("c-work-3", "d-work-2", "work", "local_code"),
            sample_chunk("c-personal-1", "d-personal-1", "personal", "notes"),
            sample_chunk("c-secret-1", "d-secret-1", "secret", "vault"),
        ];
        write_jsonl_atomic(&ingest::chunks_file(&paths), &chunks).unwrap();
        crate::rag::index_brain(&paths).unwrap();

        let make_entity = |id: &str,
                           name: &str,
                           ns: &[&str],
                           doc_ids: &[&str],
                           chunk_ids: &[&str],
                           comm: usize| GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: name.to_lowercase(),
            entity_type: EntityType::Concept,
            aliases: Vec::new(),
            description: String::new(),
            namespaces: ns.iter().copied().map(str::to_string).collect(),
            source_doc_ids: doc_ids.iter().copied().map(str::to_string).collect(),
            source_chunk_ids: chunk_ids.iter().copied().map(str::to_string).collect(),
            mention_count: 1,
            degree: 1,
            pagerank: 0.25,
            community_id: Some(comm),
            first_seen: "2026-12-26T01:00:00Z".to_string(),
            last_seen: "2026-12-26T06:00:00Z".to_string(),
        };

        let make_edge = |id: &str, src: &str, dst: &str, rel: &str, chunk_ids: &[&str]| GraphEdge {
            id: id.to_string(),
            source_id: src.to_string(),
            target_id: dst.to_string(),
            relation: rel.to_string(),
            weight: 1.0,
            evidence: Vec::new(),
            source_chunk_ids: chunk_ids.iter().copied().map(str::to_string).collect(),
            first_seen: "2026-12-26T01:00:00Z".to_string(),
            last_seen: "2026-12-26T06:00:00Z".to_string(),
        };

        let make_comm = |id: usize, title: &str, entity_ids: &[&str]| GraphCommunity {
            id,
            level: 0,
            title: title.to_string(),
            summary_en: title.to_string(),
            summary_th: title.to_string(),
            entity_ids: entity_ids.iter().copied().map(str::to_string).collect(),
            top_entities: Vec::new(),
            top_relations: Vec::new(),
            key_findings: Vec::new(),
            density: 1.0,
            rank_score: 1.0,
        };

        let graph = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T06:00:00Z".to_string(),
            entities: vec![
                make_entity(
                    "e-work-1",
                    "WorkCore",
                    &["work"],
                    &["d-work-1"],
                    &["c-work-1"],
                    0,
                ),
                make_entity(
                    "e-shared",
                    "SharedLib",
                    &["work", "secret"],
                    &["d-work-2", "d-secret-1"],
                    &["c-work-2", "c-secret-1"],
                    0,
                ),
                make_entity(
                    "e-personal-1",
                    "PersonalNote",
                    &["personal"],
                    &["d-personal-1"],
                    &["c-personal-1"],
                    1,
                ),
                make_entity(
                    "e-secret-1",
                    "SecretVault",
                    &["secret"],
                    &["d-secret-1"],
                    &["c-secret-1"],
                    2,
                ),
            ],
            edges: vec![
                make_edge("edge-work", "e-work-1", "e-shared", "uses", &["c-work-1"]),
                make_edge(
                    "edge-secret",
                    "e-shared",
                    "e-secret-1",
                    "stores_in",
                    &["c-secret-1"],
                ),
                make_edge(
                    "edge-secret-only-between-work-nodes",
                    "e-work-1",
                    "e-shared",
                    "secret_link",
                    &["c-secret-1"],
                ),
            ],
            claims: Vec::new(),
            communities: vec![
                make_comm(0, "Work Cluster", &["e-work-1", "e-shared"]),
                make_comm(1, "Personal Cluster", &["e-personal-1"]),
                make_comm(2, "Secret Cluster", &["e-secret-1"]),
            ],
        };
        crate::graphrag::graph::save_graph(&paths, &graph).unwrap();

        // None delegates to unscoped overview.
        let full = brain_overview_scoped(&paths, None).unwrap();
        assert_eq!(full.memories_count, 4);
        assert_eq!(full.pinned_memories, 3);
        assert_eq!(full.documents_count, 4);
        assert_eq!(full.chunks_count, 5);
        assert_eq!(full.namespaces, vec!["personal", "secret", "work"]);
        assert_eq!(full.rag_indexed_chunks, 5);
        assert_eq!(full.graph_entities, 4);
        assert_eq!(full.graph_edges, 3);
        assert_eq!(full.graph_communities, 3);

        // Single scope (case-insensitive): strict counts and zero cross-namespace leakage.
        let work_scopes = ["WORK".to_string()];
        let work = brain_overview_scoped(&paths, Some(&work_scopes)).unwrap();
        assert_eq!(work.memories_count, 2);
        assert_eq!(work.pinned_memories, 1);
        assert_eq!(work.documents_count, 2);
        assert_eq!(work.chunks_count, 3);
        assert_eq!(work.namespaces, vec!["work"]);
        assert_eq!(
            work.connected_sources,
            vec!["claude", "codex", "local_code", "obsidian"]
        );
        assert_eq!(work.rag_indexed_chunks, 3);
        assert_eq!(work.graph_entities, 2);
        assert_eq!(work.graph_edges, 1);
        assert_eq!(work.graph_communities, 1);
        assert_eq!(
            work.last_graph_built_at.as_deref(),
            Some("2026-12-26T06:00:00Z")
        );

        // Personal scope: completely isolated from work & secret.
        let personal_scopes = ["personal".to_string()];
        let personal = brain_overview_scoped(&paths, Some(&personal_scopes)).unwrap();
        assert_eq!(personal.memories_count, 1);
        assert_eq!(personal.pinned_memories, 1);
        assert_eq!(personal.documents_count, 1);
        assert_eq!(personal.chunks_count, 1);
        assert_eq!(personal.namespaces, vec!["personal"]);
        assert_eq!(personal.connected_sources, vec!["notes", "user"]);
        assert_eq!(personal.rag_indexed_chunks, 1);
        assert_eq!(personal.graph_entities, 1);
        assert_eq!(personal.graph_edges, 0);
        assert_eq!(personal.graph_communities, 1);

        // Multi-scope: combines only allowed namespaces, never leaks "secret".
        let combined_scopes = ["work".to_string(), "Personal".to_string()];
        let combined = brain_overview_scoped(&paths, Some(&combined_scopes)).unwrap();
        assert_eq!(combined.memories_count, 3);
        assert_eq!(combined.pinned_memories, 2);
        assert_eq!(combined.documents_count, 3);
        assert_eq!(combined.chunks_count, 4);
        assert_eq!(combined.namespaces, vec!["personal", "work"]);
        assert_eq!(combined.graph_entities, 3);
        assert_eq!(combined.graph_edges, 1);
        assert_eq!(combined.graph_communities, 2);

        // Empty or whitespace-only scopes yield strictly zero counts and no metadata leakage.
        let empty_slice: &[String] = &[];
        let blank_scopes = ["   ".to_string()];
        for empty_scopes in [empty_slice, &blank_scopes[..]] {
            let empty = brain_overview_scoped(&paths, Some(empty_scopes)).unwrap();
            assert_eq!(empty.memories_count, 0);
            assert_eq!(empty.pinned_memories, 0);
            assert_eq!(empty.documents_count, 0);
            assert_eq!(empty.chunks_count, 0);
            assert!(empty.namespaces.is_empty());
            assert!(empty.connected_sources.is_empty());
            assert_eq!(empty.rag_indexed_chunks, 0);
            assert_eq!(empty.rag_vocab_size, 0);
            assert_eq!(empty.graph_entities, 0);
            assert_eq!(empty.graph_edges, 0);
            assert_eq!(empty.graph_communities, 0);
            assert!(empty.last_indexed_at.is_none());
            assert!(empty.last_graph_built_at.is_none());
        }

        // Unmatched scope also yields strictly zero counts and no leakage.
        let unknown_scopes = ["unmatched-scope".to_string()];
        let unknown = brain_overview_scoped(&paths, Some(&unknown_scopes)).unwrap();
        assert_eq!(unknown.memories_count, 0);
        assert_eq!(unknown.documents_count, 0);
        assert_eq!(unknown.chunks_count, 0);
        assert!(unknown.namespaces.is_empty());
        assert!(unknown.connected_sources.is_empty());
        assert_eq!(unknown.rag_indexed_chunks, 0);
        assert_eq!(unknown.graph_entities, 0);
        assert_eq!(unknown.graph_edges, 0);
        assert_eq!(unknown.graph_communities, 0);
        assert!(unknown.last_indexed_at.is_none());
        assert!(unknown.last_graph_built_at.is_none());
    }

    #[test]
    fn test_brain_overview_extended_populates_admin_governance_and_zeroes_for_guests() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        // Empty store starts with zeroed governance counters.
        let empty_admin = brain_overview_extended(&paths, None).unwrap();
        assert_eq!(empty_admin.overview.memories_count, 0);
        assert_eq!(empty_admin.governance, BrainOverviewGovernance::default());
        assert!(!empty_admin.governance.has_active_controls());

        // Seed scoped memories across work + secret namespaces.
        let memories = [
            sample_memory(
                "m-ext-work-1",
                "work",
                "claude",
                true,
                "2026-12-26T01:00:00Z",
                "",
                "Work deployment checklist.",
            ),
            sample_memory(
                "m-ext-work-2",
                "work",
                "codex",
                false,
                "2026-12-26T02:00:00Z",
                "",
                "Work testing convention.",
            ),
            sample_memory(
                "m-ext-secret-1",
                "secret",
                "user",
                true,
                "2026-12-26T03:00:00Z",
                "",
                "Private financial notes.",
            ),
        ];
        write_jsonl_atomic(&memory::memories_file(&paths), &memories).unwrap();

        // Configure 2 excluded folders.
        let excl_a = dir.path().join("private-a");
        let excl_b = dir.path().join("private-b");
        std::fs::create_dir_all(&excl_a).unwrap();
        std::fs::create_dir_all(&excl_b).unwrap();
        add_excluded_folder(&paths, &excl_a).unwrap();
        add_excluded_folder(&paths, &excl_b).unwrap();

        // Seed 2 pending learning drafts.
        let drafts = [
            LearningDraft {
                id: "draft-1".to_string(),
                key: "key-1".to_string(),
                kind: DraftKind::Rule,
                title: "Always run tests".to_string(),
                content: "Always run cargo test before merging.".to_string(),
                scope: "work".to_string(),
                source: "claude:session-1".to_string(),
                quote: "Always run cargo test before merging.".to_string(),
                folder: None,
                created_at: "2026-12-26T01:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-2".to_string(),
                key: "key-2".to_string(),
                kind: DraftKind::Lesson,
                title: "Prefer atomic writes".to_string(),
                content: "Use atomic_write for JSONL stores.".to_string(),
                scope: "secret".to_string(),
                source: "codex:session-2".to_string(),
                quote: "Use atomic_write for JSONL stores.".to_string(),
                folder: None,
                created_at: "2026-12-26T02:00:00Z".to_string(),
            },
        ];
        write_jsonl_atomic(&paths.brain.join("drafts.jsonl"), &drafts).unwrap();

        // Seed 4 guest tokens: 2 active (no TTL + future TTL), 1 revoked, 1 expired.
        create_guest_token(
            &paths,
            "active-no-ttl",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .unwrap();
        create_guest_token(
            &paths,
            "active-future-ttl",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            Some(30),
        )
        .unwrap();
        let revoked_tok = create_guest_token(
            &paths,
            "revoked-guest",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .unwrap();
        assert!(revoke_guest_token(&paths, &revoked_tok.record.id).unwrap());

        let mut records = list_guest_tokens(&paths).unwrap();
        records.push(GuestTokenRecord {
            id: "tok-expired00001".to_string(),
            label: "expired-guest".to_string(),
            token_prefix: "pf_tok_exp".to_string(),
            token_sha256: "0".repeat(64),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
            created_at: "2020-01-01T00:00:00Z".to_string(),
            expires_at: Some("2020-01-02T00:00:00Z".to_string()),
            revoked: false,
            last_used_at: None,
        });
        atomic_write(
            &tokens::tokens_file(&paths),
            serde_json::to_string_pretty(&records).unwrap().as_bytes(),
        )
        .unwrap();
        assert_eq!(list_guest_tokens(&paths).unwrap().len(), 4);

        // Local / master admin (`None`) sees accurate governance counts.
        let admin = brain_overview_extended(&paths, None).unwrap();
        assert_eq!(admin.overview.memories_count, 3);
        assert_eq!(admin.governance.excluded_folders_count, 2);
        assert_eq!(admin.governance.pending_drafts_count, 2);
        assert_eq!(admin.governance.active_guest_tokens_count, 2);
        assert!(admin.governance.has_active_controls());

        let admin_json: serde_json::Value = serde_json::to_value(&admin).unwrap();
        assert_eq!(admin_json["memories_count"], 3);
        assert_eq!(admin_json["excluded_folders_count"], 2);
        assert_eq!(admin_json["pending_drafts_count"], 2);
        assert_eq!(admin_json["active_guest_tokens_count"], 2);

        // Restricted guest token (`Some(scopes)`) gets scoped overview and strictly zeroed governance.
        let guest_scopes = ["work".to_string()];
        let guest = brain_overview_extended(&paths, Some(&guest_scopes)).unwrap();
        assert_eq!(guest.overview.memories_count, 2);
        assert_eq!(guest.overview.namespaces, ["work"]);
        assert_eq!(guest.governance, BrainOverviewGovernance::default());
        assert_eq!(guest.governance.excluded_folders_count, 0);
        assert_eq!(guest.governance.pending_drafts_count, 0);
        assert_eq!(guest.governance.active_guest_tokens_count, 0);
        assert!(!guest.governance.has_active_controls());

        // Empty guest scope list also gets strictly zeroed overview and governance.
        let empty_scopes: &[String] = &[];
        let empty_guest = brain_overview_extended(&paths, Some(empty_scopes)).unwrap();
        assert_eq!(empty_guest.overview.memories_count, 0);
        assert_eq!(empty_guest.governance, BrainOverviewGovernance::default());
    }

    #[test]
    fn test_raptor_summary_counts_missing_and_populated() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        // Missing persisted RAPTOR tree returns (0, 0) cleanly.
        assert_eq!(raptor_summary_counts(&paths), (0, 0));

        // Persisted RAPTOR tree returns its stored (level1_count, level2_count).
        let tree = crate::rag::raptor::RaptorTree {
            level1_count: 3,
            level2_count: 1,
            ..Default::default()
        };
        crate::rag::raptor::save_raptor_tree(&paths, &tree).unwrap();
        assert_eq!(raptor_summary_counts(&paths), (3, 1));
    }

    #[test]
    fn test_code_impact_counts_missing_and_populated() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        // Missing persisted code impact graph returns (0, 0, 0) cleanly.
        assert_eq!(code_impact_counts(&paths), (0, 0, 0));

        // Persisted code impact graph returns its stored (files, symbols, edges) counts.
        let index = crate::graphrag::code_impact::CodeImpactIndex {
            files_indexed: vec!["src/main.rs".to_string(), "src/lib.rs".to_string()],
            ..Default::default()
        };
        crate::graphrag::code_impact::save_code_impact(&paths, &index).unwrap();
        assert_eq!(code_impact_counts(&paths), (2, 0, 0));

        // Unreadable / malformed JSON falls back to (0, 0, 0) cleanly.
        std::fs::write(paths.graph.join("code_impact.json"), b"{not valid json").unwrap();
        assert_eq!(code_impact_counts(&paths), (0, 0, 0));
    }

    #[test]
    fn test_flywheel_counts_missing_and_populated() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        // Missing flywheel JSONL stores return (0, 0) cleanly.
        assert_eq!(flywheel_counts(&paths), (0, 0));

        // Populated feedback log returns (>=1, 0).
        crate::bridge::flywheel::log_retrieval_feedback(
            &paths,
            crate::bridge::flywheel::LogFeedbackRequest {
                kind: crate::bridge::flywheel::FeedbackKind::UserCorrection,
                query: "how does the flywheel improve retrieval?".to_string(),
                namespace: None,
                expected_answer: Some("It mines hard negatives from logged feedback.".to_string()),
                correct_chunk_ids: vec!["chunk-1".to_string()],
                wrong_chunk_ids: vec!["chunk-2".to_string()],
                bad_answer: Some("Unrelated answer.".to_string()),
                top_score: Some(0.42),
                agent_id: None,
                note: Some("unit test feedback".to_string()),
            },
        )
        .unwrap();
        let (feedback_events, ledger_cycles) = flywheel_counts(&paths);
        assert!(feedback_events >= 1);
        assert_eq!(ledger_cycles, 0);

        // Corrupt JSONL lines in feedback and ledger logs are skipped safely.
        std::fs::write(
            paths.evals.join("retrieval_feedback.jsonl"),
            "not-valid-json\n",
        )
        .unwrap();
        std::fs::write(
            paths.evals.join("flywheel_ledger.jsonl"),
            "not-valid-json\n",
        )
        .unwrap();
        assert_eq!(flywheel_counts(&paths), (0, 0));
    }

    #[test]
    fn test_latest_benchmark_summary_missing_and_corrupt() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Missing store returns None cleanly.
        assert!(latest_benchmark_summary(&paths).is_none());

        // Missing report in an initialized store also returns None cleanly.
        paths.ensure_dirs().unwrap();
        assert!(latest_benchmark_summary(&paths).is_none());

        // Corrupt JSON in latest_benchmark.json safely returns None without panicking.
        std::fs::write(paths.evals.join("latest_benchmark.json"), "bad-json").unwrap();
        assert!(latest_benchmark_summary(&paths).is_none());
    }
}
