//! Signed Portable Brain Delta/Patch Bundle Sync Engine.
//!
//! Exports and imports portable, SHA-256 integrity-verified delta bundles containing
//! Second Brain explicit memories, shared multi-agent blackboard entries, and mined
//! procedural skill playbooks with:
//! - Deterministic canonical JSON SHA-256 verification (`format_version = 1`),
//! - Fail-closed namespace/scope isolation via [`crate::brain::tokens::narrow_scopes`],
//! - Secret redaction on both export and import via [`crate::redact::redact_secrets`],
//! - CRDT / LWW-by-timestamp memory merge preserving monotonic `pinned` and `supersedes`,
//! - Zero-write `dry_run` preview mode, and
//! - Bounded (32 MiB) traversal-safe atomic file I/O.

use crate::brain::blackboard::{
    blackboard_path, list_blackboard_scoped, BlackboardEntry, MAX_BLACKBOARD_ENTRIES,
};
use crate::brain::consolidate::{
    load_mined_skills, save_mined_skills, SkillLevel, SkillPlaybook, SkillStatus,
};
use crate::brain::ingest::sync_skill_to_corpus;
use crate::brain::memory::{load_all_memories, memories_file};
use crate::brain::tokens::{constant_time_eq, narrow_scopes};
use crate::brain::types::MemoryItem;
use crate::config::{atomic_write, StorePaths};
use crate::redact::redact_secrets;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Component, Path};
use uuid::Uuid;

const SYNC_BUNDLE_FORMAT_VERSION: u32 = 1;
const MAX_SYNC_BUNDLE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_BLACKBOARD_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum number of memories accepted in a single imported portable sync bundle.
pub const MAX_BUNDLE_MEMORIES: usize = 50_000;
/// Maximum number of blackboard entries accepted in a single imported portable sync bundle.
pub const MAX_BUNDLE_BLACKBOARD: usize = 10_000;
/// Maximum number of skill playbooks accepted in a single imported portable sync bundle.
pub const MAX_BUNDLE_SKILLS: usize = 10_000;
const MAX_NAMESPACE_CHARS: usize = 128;
const MAX_NODE_NAME_CHARS: usize = 128;
const ID_HEX_CHARS: usize = 12;
const DEFAULT_NAMESPACE: &str = "default";
const DEFAULT_NODE_NAME: &str = "local";

fn default_true_sync() -> bool {
    true
}

/// Export options controlling scope, delta cutoff, and section inclusion for a portable sync bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncBundleOptions {
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub since: Option<String>,
    #[serde(default = "default_true_sync")]
    pub include_memories: bool,
    #[serde(default = "default_true_sync")]
    pub include_blackboard: bool,
    #[serde(default = "default_true_sync")]
    pub include_skills: bool,
}

impl Default for SyncBundleOptions {
    fn default() -> Self {
        Self {
            namespace: None,
            since: None,
            include_memories: true,
            include_blackboard: true,
            include_skills: true,
        }
    }
}

/// Signed, secret-redacted portable Second Brain delta/patch bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortableSyncBundle {
    pub format_version: u32,
    pub bundle_id: String,
    pub created_at: String,
    pub source_node: String,
    #[serde(default)]
    pub namespace_filter: Option<String>,
    #[serde(default)]
    pub since: Option<String>,
    pub sha256: String,
    #[serde(default)]
    pub memories: Vec<MemoryItem>,
    #[serde(default)]
    pub blackboard: Vec<BlackboardEntry>,
    #[serde(default)]
    pub skills: Vec<SkillPlaybook>,
}

/// Summary report produced by [`import_sync_bundle`].
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct SyncMergeReport {
    pub bundle_id: String,
    pub verified_sha256: bool,
    pub dry_run: bool,
    pub memories_added: usize,
    pub memories_updated_lww: usize,
    pub memories_skipped_stale_or_dup: usize,
    pub blackboard_added: usize,
    pub blackboard_skipped: usize,
    pub skills_added: usize,
    pub skills_skipped: usize,
    pub secrets_redacted: usize,
}

#[derive(Serialize)]
struct CanonicalSyncPayload<'a> {
    format_version: u32,
    namespace_filter: &'a Option<String>,
    since: &'a Option<String>,
    memories: &'a [MemoryItem],
    blackboard: &'a [BlackboardEntry],
    skills: &'a [SkillPlaybook],
}

/// Export a deterministic, secret-redacted, SHA-256-verified portable sync bundle from `paths`.
///
/// Enforces fail-closed scope isolation via [`narrow_scopes`], filters records by optional
/// `since` RFC3339 cutoff, redacts secrets from all text fields, sorts every section by `id`,
/// and computes the canonical SHA-256 digest over `(format_version, namespace_filter, since,
/// memories, blackboard, skills)`.
pub fn export_sync_bundle(
    paths: &StorePaths,
    opts: SyncBundleOptions,
    allowed_scopes: Option<&[String]>,
) -> Result<PortableSyncBundle> {
    let effective_scopes = narrow_scopes(opts.namespace.as_deref(), allowed_scopes)?;
    let (since_canonical, since_dt) = parse_optional_since(opts.since.as_deref())?;
    let excluded = crate::brain::exclude::list_excluded_folders(paths)?;

    let namespace_filter = if opts
        .namespace
        .as_deref()
        .is_some_and(|ns| !ns.trim().is_empty())
    {
        effective_scopes
            .as_ref()
            .and_then(|scopes| scopes.first())
            .cloned()
    } else {
        None
    };

    let mut excluded_memory_ids: HashSet<String> = HashSet::new();

    let mut memories = if opts.include_memories {
        let mut loaded = Vec::new();
        for item in load_all_memories(paths)? {
            if memory_matches_excluded(&item, &excluded) {
                excluded_memory_ids.insert(item.id.trim().to_string());
                continue;
            }
            let norm_ns = normalize_namespace(&item.namespace);
            if !scope_matches(&norm_ns, effective_scopes.as_deref()) {
                continue;
            }
            if !passes_since_cutoff(effective_memory_ts(&item), since_dt) {
                continue;
            }
            let (mut redacted, _) = redact_memory_item(item);
            redacted.id = redacted.id.trim().to_string();
            redacted.namespace = normalize_namespace(&redacted.namespace);
            redacted.supersedes = normalize_opt_nonempty(redacted.supersedes.as_deref());
            loaded.push(redacted);
        }
        loaded.sort_by(|a, b| a.id.cmp(&b.id));
        loaded
    } else {
        if opts.include_skills && !excluded.is_empty() {
            for item in load_all_memories(paths)? {
                if memory_matches_excluded(&item, &excluded) {
                    excluded_memory_ids.insert(item.id.trim().to_string());
                }
            }
        }
        Vec::new()
    };

    let blackboard = if opts.include_blackboard {
        let mut loaded = Vec::new();
        let entries = list_blackboard_scoped(
            paths,
            opts.namespace.as_deref(),
            true,
            MAX_BLACKBOARD_ENTRIES,
            allowed_scopes,
        )?;
        for entry in entries {
            if blackboard_matches_excluded(&entry, &excluded) {
                continue;
            }
            if !passes_since_cutoff(effective_blackboard_ts(&entry), since_dt) {
                continue;
            }
            let (mut redacted, _) = redact_blackboard_entry(entry);
            redacted.id = redacted.id.trim().to_string();
            redacted.scope = normalize_namespace(&redacted.scope);
            loaded.push(redacted);
        }
        loaded.sort_by(|a, b| a.id.cmp(&b.id));
        loaded
    } else {
        Vec::new()
    };

    let mut skills = if opts.include_skills {
        let mut loaded = Vec::new();
        for skill in load_mined_skills(paths, effective_scopes.as_deref())? {
            if skill.level == SkillLevel::Lv0Quarantined
                || skill.status == SkillStatus::Quarantined
            {
                continue;
            }
            if skill_matches_excluded(&skill, &excluded, &excluded_memory_ids) {
                continue;
            }
            if !passes_since_cutoff(parse_timestamp(&skill.updated_at), since_dt) {
                continue;
            }
            let (mut redacted, _) = redact_skill_playbook(skill);
            redacted.id = redacted.id.trim().to_string();
            redacted.scope = normalize_namespace(&redacted.scope);
            loaded.push(redacted);
        }
        loaded.sort_by(|a, b| a.id.cmp(&b.id));
        loaded
    } else {
        Vec::new()
    };

    // Sanitize and clamp floats so canonical JSON always round-trips cleanly.
    for mem in &mut memories {
        mem.importance = if mem.importance.is_finite() {
            mem.importance.clamp(0.0, 1.0)
        } else {
            0.7
        };
    }
    for skill in &mut skills {
        skill.confidence = if skill.confidence.is_finite() {
            skill.confidence.clamp(0.0, 1.0)
        } else {
            0.5
        };
        skill.domain_lobe = skill.domain_lobe.min(4);
        skill.exec_stats.plasticity = if skill.exec_stats.plasticity.is_finite() {
            skill.exec_stats.plasticity.clamp(0.25, 2.0)
        } else {
            1.0
        };
    }

    let sha256 = compute_bundle_sha256(
        SYNC_BUNDLE_FORMAT_VERSION,
        &namespace_filter,
        &since_canonical,
        &memories,
        &blackboard,
        &skills,
    )?;

    Ok(PortableSyncBundle {
        format_version: SYNC_BUNDLE_FORMAT_VERSION,
        bundle_id: generate_prefixed_id("sync"),
        created_at: Utc::now().to_rfc3339(),
        source_node: detect_source_node(),
        namespace_filter,
        since: since_canonical,
        sha256,
        memories,
        blackboard,
        skills,
    })
}

/// Verify a bundle's `format_version` (`== 1`) and canonical SHA-256 digest.
///
/// Returns `Err` if `bundle.format_version != 1`, and `Ok(true)` / `Ok(false)`
/// depending on whether the recomputed canonical SHA-256 matches `bundle.sha256`.
pub fn verify_sync_bundle_integrity(bundle: &PortableSyncBundle) -> Result<bool> {
    if bundle.format_version != SYNC_BUNDLE_FORMAT_VERSION {
        bail!(
            "unsupported sync bundle format_version {} (expected {SYNC_BUNDLE_FORMAT_VERSION})",
            bundle.format_version
        );
    }

    let computed = compute_bundle_sha256(
        bundle.format_version,
        &bundle.namespace_filter,
        &bundle.since,
        &bundle.memories,
        &bundle.blackboard,
        &bundle.skills,
    )?;

    Ok(constant_time_eq(
        computed.as_bytes(),
        bundle.sha256.as_bytes(),
    ))
}

/// Verify and merge a portable sync bundle into `paths` using CRDT / LWW-by-timestamp semantics.
///
/// - Rejects bundles exceeding explicit DoS item-count bounds (`MAX_BUNDLE_MEMORIES`,
///   `MAX_BUNDLE_BLACKBOARD`, `MAX_BUNDLE_SKILLS`) before verification or processing.
/// - Rejects invalid `format_version` or SHA-256 mismatch.
/// - Enforces fail-closed scope validation on every item before any disk mutation.
/// - Redacts any secrets present in incoming records (including `memory.tags`,
///   `memory.metadata`, and `skill.steps`), reporting total replacements in
///   [`SyncMergeReport::secrets_redacted`].
/// - Merges memories by `id` or `(namespace, kind, title, content)` with LWW update when
///   `incoming.updated_at > existing.updated_at`, monotonically preserving `pinned` and any
///   non-`None` `supersedes` link.
/// - Deduplicates non-expired blackboard entries by `id` or `(scope, title, content)`.
/// - Deduplicates skill playbooks by `id` or `(scope, title)`.
/// - When `dry_run` is `true`, performs zero disk writes.
pub fn import_sync_bundle(
    paths: &StorePaths,
    bundle: &PortableSyncBundle,
    dry_run: bool,
    allowed_scopes: Option<&[String]>,
) -> Result<SyncMergeReport> {
    validate_bundle_item_counts(bundle)?;

    if !verify_sync_bundle_integrity(bundle)? {
        bail!("sync bundle integrity check failed: sha256 mismatch");
    }

    // Fail closed immediately on empty or invalid allowed_scopes allowlists.
    if let Some(scopes) = allowed_scopes {
        narrow_scopes(None, Some(scopes))?;
    }

    let mut secrets_redacted = 0usize;

    // Phase 1: Validate and redact all incoming records before any disk writes.
    let mut incoming_memories = Vec::with_capacity(bundle.memories.len());
    for raw_mem in &bundle.memories {
        validate_id_field(&raw_mem.id, "memory id")?;
        let raw_ns = validate_scope_name(&raw_mem.namespace, "memory namespace")?;
        ensure_scope_allowed(&raw_ns, "memory namespace", allowed_scopes)?;

        let (mut mem, redacted_n) = redact_memory_item(raw_mem.clone());
        secrets_redacted += redacted_n;
        mem.id = mem.id.trim().to_string();
        mem.namespace = validate_scope_name(&mem.namespace, "memory namespace")?;
        ensure_scope_allowed(&mem.namespace, "memory namespace", allowed_scopes)?;
        incoming_memories.push(mem);
    }

    let mut incoming_blackboard = Vec::with_capacity(bundle.blackboard.len());
    for raw_entry in &bundle.blackboard {
        validate_id_field(&raw_entry.id, "blackboard id")?;
        let raw_scope = validate_scope_name(&raw_entry.scope, "blackboard scope")?;
        ensure_scope_allowed(&raw_scope, "blackboard scope", allowed_scopes)?;

        let (mut entry, redacted_n) = redact_blackboard_entry(raw_entry.clone());
        secrets_redacted += redacted_n;
        entry.id = entry.id.trim().to_string();
        entry.scope = validate_scope_name(&entry.scope, "blackboard scope")?;
        ensure_scope_allowed(&entry.scope, "blackboard scope", allowed_scopes)?;
        incoming_blackboard.push(entry);
    }

    let mut incoming_skills = Vec::with_capacity(bundle.skills.len());
    for raw_skill in &bundle.skills {
        validate_id_field(&raw_skill.id, "skill id")?;
        let raw_scope = validate_scope_name(&raw_skill.scope, "skill scope")?;
        ensure_scope_allowed(&raw_scope, "skill scope", allowed_scopes)?;

        let (mut skill, redacted_n) = redact_skill_playbook(raw_skill.clone());
        secrets_redacted += redacted_n;
        skill.id = skill.id.trim().to_string();
        skill.scope = validate_scope_name(&skill.scope, "skill scope")?;
        ensure_scope_allowed(&skill.scope, "skill scope", allowed_scopes)?;
        incoming_skills.push(skill);
    }

    let now = Utc::now();
    let now_str = now.to_rfc3339();

    let mut report = SyncMergeReport {
        bundle_id: bundle.bundle_id.clone(),
        verified_sha256: true,
        dry_run,
        secrets_redacted,
        ..SyncMergeReport::default()
    };

    // Phase 2: Merge memories (CRDT / LWW-by-timestamp + monotonic pin & supersede preservation).
    let mut existing_memories = load_all_memories(paths)?;
    let mut memories_dirty = false;

    for mut inc in incoming_memories {
        if inc.content.trim().is_empty() {
            report.memories_skipped_stale_or_dup += 1;
            continue;
        }
        if inc.content_hash.trim().is_empty() {
            inc.content_hash = sha256_hex(&inc.content);
        }
        inc.supersedes = normalize_opt_nonempty(inc.supersedes.as_deref());

        let matched_idx = (!inc.id.is_empty())
            .then(|| existing_memories.iter().position(|ex| ex.id == inc.id))
            .flatten()
            .or_else(|| {
                existing_memories.iter().position(|ex| {
                    normalize_namespace(&ex.namespace).eq_ignore_ascii_case(&inc.namespace)
                        && ex.kind == inc.kind
                        && ex.title == inc.title
                        && ex.content == inc.content
                })
            });

        if let Some(idx) = matched_idx {
            let existing = &mut existing_memories[idx];
            ensure_scope_allowed(
                &normalize_namespace(&existing.namespace),
                "existing memory namespace",
                allowed_scopes,
            )?;
            if incoming_is_newer(existing, &inc) {
                let preserved_id = existing.id.clone();
                let preserved_pinned = existing.pinned || inc.pinned;
                let preserved_supersedes = normalize_opt_nonempty(inc.supersedes.as_deref())
                    .or_else(|| normalize_opt_nonempty(existing.supersedes.as_deref()));
                let preserved_created_at = if existing.created_at.trim().is_empty() {
                    if inc.created_at.trim().is_empty() {
                        now_str.clone()
                    } else {
                        inc.created_at.clone()
                    }
                } else {
                    existing.created_at.clone()
                };
                let preserved_access_count = existing.access_count.max(inc.access_count);
                let preserved_last_accessed_at = newest_opt_timestamp(
                    existing.last_accessed_at.as_deref(),
                    inc.last_accessed_at.as_deref(),
                );

                existing.id = preserved_id;
                existing.content = inc.content;
                existing.title = inc.title;
                existing.kind = inc.kind;
                existing.namespace = inc.namespace;
                existing.tags = inc.tags;
                existing.source_agent = inc.source_agent;
                existing.source_ref = inc.source_ref;
                existing.importance = if inc.importance.is_finite() {
                    inc.importance.clamp(0.0, 1.0)
                } else {
                    existing.importance
                };
                existing.pinned = preserved_pinned;
                existing.created_at = preserved_created_at;
                existing.updated_at = if inc.updated_at.trim().is_empty() {
                    if inc.created_at.trim().is_empty() {
                        now_str.clone()
                    } else {
                        inc.created_at
                    }
                } else {
                    inc.updated_at
                };
                existing.last_accessed_at = preserved_last_accessed_at;
                existing.access_count = preserved_access_count;
                existing.expires_at = inc.expires_at;
                existing.supersedes = preserved_supersedes;
                existing.content_hash = inc.content_hash;
                existing.metadata = inc.metadata;
                existing.idea_status = inc.idea_status;
                existing.derived_from = inc.derived_from;
                existing.falsified_reason = inc.falsified_reason;
                existing.benchmark_delta = inc.benchmark_delta;
                existing.concept_edges = inc.concept_edges;
                existing.dependency_key = inc.dependency_key;
                existing.repair_state = inc.repair_state;
                existing.stale_reasons = inc.stale_reasons;

                report.memories_updated_lww += 1;
                memories_dirty = true;
            } else {
                // Monotonically merge pinned & supersedes even when incoming is not newer so
                // merge(A, B) == merge(B, A) across concurrent peers.
                if inc.pinned && !existing.pinned {
                    existing.pinned = true;
                    memories_dirty = true;
                }
                if normalize_opt_nonempty(existing.supersedes.as_deref()).is_none()
                    && inc.supersedes.is_some()
                {
                    existing.supersedes = inc.supersedes.clone();
                    memories_dirty = true;
                }
                report.memories_skipped_stale_or_dup += 1;
            }
        } else {
            if inc.id.is_empty() {
                inc.id = generate_unique_memory_id(&existing_memories);
            }
            if inc.created_at.trim().is_empty() {
                inc.created_at = if inc.updated_at.trim().is_empty() {
                    now_str.clone()
                } else {
                    inc.updated_at.clone()
                };
            }
            if inc.updated_at.trim().is_empty() {
                inc.updated_at = inc.created_at.clone();
            }
            if !inc.importance.is_finite() {
                inc.importance = 0.7;
            } else {
                inc.importance = inc.importance.clamp(0.0, 1.0);
            }
            existing_memories.push(inc);
            report.memories_added += 1;
            memories_dirty = true;
        }
    }

    // Phase 3: Merge blackboard entries (non-expired, dedup by id or (scope, title, content)).
    let mut existing_blackboard = load_raw_blackboard_entries(paths)?;
    let mut blackboard_dirty = false;

    for mut inc in incoming_blackboard {
        if is_blackboard_expired(&inc, now)
            || inc.title.trim().is_empty()
            || inc.content.trim().is_empty()
        {
            report.blackboard_skipped += 1;
            continue;
        }

        let is_dup = existing_blackboard.iter().any(|ex| {
            (!inc.id.is_empty() && ex.id == inc.id)
                || (normalize_namespace(&ex.scope).eq_ignore_ascii_case(&inc.scope)
                    && ex.title == inc.title
                    && ex.content == inc.content)
        });

        if is_dup {
            report.blackboard_skipped += 1;
        } else {
            if inc.id.is_empty() {
                inc.id = generate_unique_blackboard_id(&existing_blackboard);
            }
            existing_blackboard.push(inc);
            report.blackboard_added += 1;
            blackboard_dirty = true;
        }
    }

    // Phase 4: Merge mined skill playbooks (dedup by id or (scope, title)).
    let mut existing_skills = load_mined_skills(paths, None)?;
    let mut skills_dirty = false;
    let mut added_skills_to_sync: Vec<SkillPlaybook> = Vec::new();

    for mut inc in incoming_skills {
        if inc.title.trim().is_empty()
            || inc.level == SkillLevel::Lv0Quarantined
            || inc.status == SkillStatus::Quarantined
        {
            report.skills_skipped += 1;
            continue;
        }

        let is_dup = existing_skills.iter().any(|ex| {
            (!inc.id.is_empty() && ex.id == inc.id)
                || (normalize_namespace(&ex.scope).eq_ignore_ascii_case(&inc.scope)
                    && ex.title == inc.title)
        });

        if is_dup {
            report.skills_skipped += 1;
        } else {
            if inc.id.is_empty() {
                inc.id = generate_unique_skill_id(&existing_skills);
            }
            if !inc.confidence.is_finite() {
                inc.confidence = 0.5;
            } else {
                inc.confidence = inc.confidence.clamp(0.0, 1.0);
            }
            inc.domain_lobe = inc.domain_lobe.min(4);
            if !inc.exec_stats.plasticity.is_finite() {
                inc.exec_stats.plasticity = 1.0;
            } else {
                inc.exec_stats.plasticity = inc.exec_stats.plasticity.clamp(0.25, 2.0);
            }
            added_skills_to_sync.push(inc.clone());
            existing_skills.push(inc);
            report.skills_added += 1;
            skills_dirty = true;
        }
    }

    // Phase 5: Atomic persistence (strictly skipped on dry_run).
    if !dry_run {
        if memories_dirty {
            save_memories_jsonl(paths, &existing_memories)?;
            let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(paths);
            if hippo_path.exists() {
                // Invalidate cached HippoRAG dual graph so next read rebuilds from synced memories.
                let _ = std::fs::remove_file(&hippo_path);
            }
        }
        if blackboard_dirty {
            enforce_blackboard_cap(&mut existing_blackboard, now);
            save_raw_blackboard_entries(paths, &existing_blackboard)?;
        }
        if skills_dirty {
            save_mined_skills(paths, &existing_skills)?;
            for skill in &added_skills_to_sync {
                let _ = sync_skill_to_corpus(paths, skill)?;
            }
        }
    }

    Ok(report)
}

/// Atomically serialize and write a portable sync bundle to `dest`.
///
/// Rejects empty paths, NUL bytes, parent-directory traversal (`..`) components, and symlink
/// destination paths.
pub fn write_sync_bundle_file(bundle: &PortableSyncBundle, dest: &Path) -> Result<()> {
    validate_bundle_path(dest)?;
    match std::fs::symlink_metadata(dest) {
        Ok(meta) if meta.file_type().is_symlink() => {
            bail!(
                "refusing to write sync bundle to symlink destination: {}",
                dest.display()
            );
        }
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect sync bundle destination {}",
                    dest.display()
                )
            });
        }
    }
    let json =
        serde_json::to_string_pretty(bundle).context("failed to serialize portable sync bundle")?;
    atomic_write(dest, json.as_bytes())
        .with_context(|| format!("failed to write sync bundle to {}", dest.display()))
}

/// Safely read (bounded to 32 MiB), parse, and integrity-verify a portable sync bundle from `src`.
///
/// Rejects empty paths, NUL bytes, parent-directory traversal (`..`) components, symlinks,
/// non-regular files, files larger than 32 MiB, bundles exceeding item-count bounds, unsupported
/// `format_version`, and SHA-256 mismatches.
pub fn read_sync_bundle_file(src: &Path) -> Result<PortableSyncBundle> {
    validate_bundle_path(src)?;

    let meta = std::fs::symlink_metadata(src)
        .with_context(|| format!("failed to inspect sync bundle {}", src.display()))?;
    if meta.file_type().is_symlink() {
        bail!(
            "refusing to read sync bundle from symlink: {}",
            src.display()
        );
    }
    if !meta.file_type().is_file() {
        bail!("sync bundle path is not a regular file: {}", src.display());
    }
    if meta.len() > MAX_SYNC_BUNDLE_BYTES {
        bail!(
            "sync bundle {} exceeds maximum allowed size of {MAX_SYNC_BUNDLE_BYTES} bytes",
            src.display()
        );
    }

    let file = File::open(src)
        .with_context(|| format!("failed to open sync bundle {}", src.display()))?;
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(MAX_SYNC_BUNDLE_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read sync bundle {}", src.display()))?;
    if buf.len() as u64 > MAX_SYNC_BUNDLE_BYTES {
        bail!(
            "sync bundle {} exceeds maximum allowed size of {MAX_SYNC_BUNDLE_BYTES} bytes",
            src.display()
        );
    }

    let bundle: PortableSyncBundle = serde_json::from_slice(&buf)
        .with_context(|| format!("failed to parse sync bundle JSON from {}", src.display()))?;

    validate_bundle_item_counts(&bundle)?;

    if !verify_sync_bundle_integrity(&bundle)? {
        bail!("sync bundle integrity check failed: sha256 mismatch");
    }

    Ok(bundle)
}

fn path_ref_matches_excluded(raw: &str, excluded: &[String]) -> bool {
    if excluded.is_empty() {
        return false;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    crate::brain::exclude::text_references_excluded_folder(trimmed, excluded)
        || (!trimmed.contains("://")
            && crate::brain::exclude::is_path_excluded_against(excluded, Path::new(trimmed)))
}

fn memory_matches_excluded(item: &MemoryItem, excluded: &[String]) -> bool {
    if excluded.is_empty() {
        return false;
    }
    if item
        .source_ref
        .as_deref()
        .is_some_and(|s| path_ref_matches_excluded(s, excluded))
    {
        return true;
    }
    if item.metadata.iter().any(|(k, v)| {
        let is_path_key = matches!(
            k.as_str(),
            "cwd"
                | "path"
                | "file_path"
                | "source_path"
                | "source_ref"
                | "folder"
                | "dir"
                | "root_dir"
        );
        crate::brain::exclude::text_references_excluded_folder(v, excluded)
            || (is_path_key && path_ref_matches_excluded(v, excluded))
    }) {
        return true;
    }
    crate::brain::exclude::text_references_excluded_folder(&item.title, excluded)
        || crate::brain::exclude::text_references_excluded_folder(&item.content, excluded)
        || crate::brain::exclude::text_references_excluded_folder(&item.namespace, excluded)
        || item
            .tags
            .iter()
            .any(|tag| crate::brain::exclude::text_references_excluded_folder(tag, excluded))
}

fn blackboard_matches_excluded(entry: &BlackboardEntry, excluded: &[String]) -> bool {
    if excluded.is_empty() {
        return false;
    }
    crate::brain::exclude::text_references_excluded_folder(&entry.title, excluded)
        || crate::brain::exclude::text_references_excluded_folder(&entry.content, excluded)
        || crate::brain::exclude::text_references_excluded_folder(&entry.scope, excluded)
        || entry
            .tags
            .iter()
            .any(|tag| crate::brain::exclude::text_references_excluded_folder(tag, excluded))
}

fn skill_matches_excluded(
    skill: &SkillPlaybook,
    excluded: &[String],
    excluded_memory_ids: &HashSet<String>,
) -> bool {
    if excluded.is_empty() {
        return false;
    }
    if skill
        .evidence_memory_ids
        .iter()
        .any(|id| excluded_memory_ids.contains(id.trim()))
    {
        return true;
    }
    crate::brain::exclude::text_references_excluded_folder(&skill.title, excluded)
        || crate::brain::exclude::text_references_excluded_folder(&skill.scope, excluded)
        || skill
            .source_uri
            .as_deref()
            .is_some_and(|u| crate::brain::exclude::text_references_excluded_folder(u, excluded))
        || skill
            .trigger_keywords
            .iter()
            .any(|kw| crate::brain::exclude::text_references_excluded_folder(kw, excluded))
        || skill
            .preconditions
            .iter()
            .any(|p| crate::brain::exclude::text_references_excluded_folder(p, excluded))
        || skill
            .verification_checks
            .iter()
            .any(|v| crate::brain::exclude::text_references_excluded_folder(v, excluded))
        || skill.proof_refs.iter().any(|pr| {
            crate::brain::exclude::text_references_excluded_folder(&pr.source_uri, excluded)
                || crate::brain::exclude::text_references_excluded_folder(&pr.caption, excluded)
        })
        || skill
            .steps
            .iter()
            .any(|step| crate::brain::exclude::text_references_excluded_folder(step, excluded))
        || skill
            .pitfalls
            .iter()
            .any(|pitfall| crate::brain::exclude::text_references_excluded_folder(pitfall, excluded))
}

fn validate_bundle_item_counts(bundle: &PortableSyncBundle) -> Result<()> {
    if bundle.memories.len() > MAX_BUNDLE_MEMORIES {
        bail!(
            "sync bundle memories count {} exceeds maximum allowed limit of {MAX_BUNDLE_MEMORIES}",
            bundle.memories.len()
        );
    }
    if bundle.blackboard.len() > MAX_BUNDLE_BLACKBOARD {
        bail!(
            "sync bundle blackboard count {} exceeds maximum allowed limit of {MAX_BUNDLE_BLACKBOARD}",
            bundle.blackboard.len()
        );
    }
    if bundle.skills.len() > MAX_BUNDLE_SKILLS {
        bail!(
            "sync bundle skills count {} exceeds maximum allowed limit of {MAX_BUNDLE_SKILLS}",
            bundle.skills.len()
        );
    }
    Ok(())
}

fn compute_bundle_sha256(
    format_version: u32,
    namespace_filter: &Option<String>,
    since: &Option<String>,
    memories: &[MemoryItem],
    blackboard: &[BlackboardEntry],
    skills: &[SkillPlaybook],
) -> Result<String> {
    let payload = CanonicalSyncPayload {
        format_version,
        namespace_filter,
        since,
        memories,
        blackboard,
        skills,
    };
    let canonical = serde_json::to_vec(&payload)
        .context("failed to serialize canonical sync bundle payload")?;
    let mut hasher = Sha256::new();
    hasher.update(&canonical);
    Ok(hex::encode(hasher.finalize()))
}

fn sha256_hex(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

fn is_line_separator(ch: char) -> bool {
    matches!(ch, '\u{2028}' | '\u{2029}')
}

fn normalize_namespace(ns: &str) -> String {
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        DEFAULT_NAMESPACE.to_string()
    } else {
        trimmed.to_string()
    }
}

fn normalize_opt_nonempty(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn validate_id_field(raw: &str, label: &str) -> Result<()> {
    if raw
        .chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("{label} must not contain NUL or control characters");
    }
    Ok(())
}

fn validate_scope_name(raw: &str, label: &str) -> Result<String> {
    if raw
        .chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("{label} must not contain NUL or control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_NAMESPACE.to_string());
    }
    if trimmed.chars().count() > MAX_NAMESPACE_CHARS {
        bail!("{label} exceeds maximum length of {MAX_NAMESPACE_CHARS} characters");
    }
    if trimmed == "." || trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        bail!("{label} must not contain path separators or traversal segments");
    }
    Ok(trimmed.to_string())
}

fn ensure_scope_allowed(
    scope: &str,
    label: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<()> {
    let Some(allowed) = allowed_scopes else {
        return Ok(());
    };
    if narrow_scopes(Some(scope), Some(allowed)).is_err() {
        bail!("forbidden: {label} {scope:?} is outside allowed scopes");
    }
    Ok(())
}

fn passes_since_cutoff(ts: Option<DateTime<Utc>>, since: Option<DateTime<Utc>>) -> bool {
    since.is_none_or(|cutoff| ts.is_some_and(|item_ts| item_ts >= cutoff))
}

fn scope_matches(scope: &str, effective_scopes: Option<&[String]>) -> bool {
    effective_scopes.is_none_or(|scopes| {
        scopes
            .iter()
            .any(|allowed| scope.eq_ignore_ascii_case(allowed))
    })
}

fn validate_bundle_path(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        bail!("sync bundle path must not be empty");
    }
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        bail!("sync bundle path must not contain NUL bytes");
    }
    if path
        .components()
        .any(|comp| matches!(comp, Component::ParentDir))
    {
        bail!(
            "sync bundle path must not contain parent traversal ('..'): {}",
            path.display()
        );
    }
    Ok(())
}

fn parse_timestamp(ts: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(ts.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn parse_optional_since(raw: Option<&str>) -> Result<(Option<String>, Option<DateTime<Utc>>)> {
    let Some(val) = raw else {
        return Ok((None, None));
    };
    if val
        .chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("since timestamp must not contain NUL or control characters");
    }
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok((None, None));
    }
    let dt = parse_timestamp(trimmed)
        .ok_or_else(|| anyhow::anyhow!("invalid since timestamp {trimmed:?}: expected RFC3339"))?;
    Ok((Some(trimmed.to_string()), Some(dt)))
}

fn effective_memory_ts(item: &MemoryItem) -> Option<DateTime<Utc>> {
    parse_timestamp(&item.updated_at).or_else(|| parse_timestamp(&item.created_at))
}

fn effective_blackboard_ts(entry: &BlackboardEntry) -> Option<DateTime<Utc>> {
    parse_timestamp(&entry.updated_at).or_else(|| parse_timestamp(&entry.created_at))
}

fn incoming_is_newer(existing: &MemoryItem, incoming: &MemoryItem) -> bool {
    match (effective_memory_ts(incoming), effective_memory_ts(existing)) {
        (Some(inc_ts), Some(ex_ts)) => inc_ts > ex_ts,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => incoming.updated_at > existing.updated_at,
    }
}

fn newest_opt_timestamp(a: Option<&str>, b: Option<&str>) -> Option<String> {
    let a_clean = normalize_opt_nonempty(a);
    let b_clean = normalize_opt_nonempty(b);
    match (a_clean, b_clean) {
        (Some(sa), Some(sb)) => match (parse_timestamp(&sa), parse_timestamp(&sb)) {
            (Some(da), Some(db)) => {
                if db > da {
                    Some(sb)
                } else {
                    Some(sa)
                }
            }
            (None, Some(_)) => Some(sb),
            (Some(_), None) => Some(sa),
            (None, None) => {
                if sb > sa {
                    Some(sb)
                } else {
                    Some(sa)
                }
            }
        },
        (Some(sa), None) => Some(sa),
        (None, Some(sb)) => Some(sb),
        (None, None) => None,
    }
}

fn is_blackboard_expired(entry: &BlackboardEntry, now: DateTime<Utc>) -> bool {
    parse_timestamp(&entry.expires_at).is_none_or(|exp| exp <= now)
}

fn redact_string_counted(raw: &str, total: &mut usize) -> String {
    let (redacted, count) = redact_secrets(raw);
    *total += count;
    redacted
}

fn redact_memory_item(mut item: MemoryItem) -> (MemoryItem, usize) {
    let mut count = 0usize;
    let orig_content = item.content.clone();
    item.content = redact_string_counted(&item.content, &mut count);
    item.title = redact_string_counted(&item.title, &mut count);
    item.namespace = redact_string_counted(&item.namespace, &mut count);
    item.tags = item
        .tags
        .iter()
        .map(|tag| redact_string_counted(tag, &mut count))
        .collect();
    item.source_agent = redact_string_counted(&item.source_agent, &mut count);
    item.source_ref = item
        .source_ref
        .as_deref()
        .map(|s| redact_string_counted(s, &mut count));
    item.supersedes = item
        .supersedes
        .as_deref()
        .map(|s| redact_string_counted(s, &mut count));
    let mut redacted_meta = BTreeMap::new();
    for (k, v) in &item.metadata {
        let rk = redact_string_counted(k, &mut count);
        let rv = redact_string_counted(v, &mut count);
        redacted_meta.insert(rk, rv);
    }
    item.metadata = redacted_meta;
    item.falsified_reason = item
        .falsified_reason
        .as_deref()
        .map(|s| redact_string_counted(s, &mut count));
    item.benchmark_delta = item
        .benchmark_delta
        .as_deref()
        .map(|s| redact_string_counted(s, &mut count));
    item.stale_reasons = item
        .stale_reasons
        .iter()
        .map(|r| redact_string_counted(r, &mut count))
        .collect();
    for edge in &mut item.concept_edges {
        edge.note = edge
            .note
            .as_deref()
            .map(|s| redact_string_counted(s, &mut count));
    }

    if item.content != orig_content || item.content_hash.trim().is_empty() {
        item.content_hash = sha256_hex(&item.content);
    }
    (item, count)
}

fn redact_blackboard_entry(mut entry: BlackboardEntry) -> (BlackboardEntry, usize) {
    let mut count = 0usize;
    entry.scope = redact_string_counted(&entry.scope, &mut count);
    entry.agent = redact_string_counted(&entry.agent, &mut count);
    entry.title = redact_string_counted(&entry.title, &mut count);
    entry.content = redact_string_counted(&entry.content, &mut count);
    entry.tags = entry
        .tags
        .iter()
        .map(|tag| redact_string_counted(tag, &mut count))
        .collect();
    entry.resolved_by = entry
        .resolved_by
        .as_deref()
        .map(|s| redact_string_counted(s, &mut count));
    (entry, count)
}

fn redact_skill_playbook(mut skill: SkillPlaybook) -> (SkillPlaybook, usize) {
    let mut count = 0usize;
    skill.title = redact_string_counted(&skill.title, &mut count);
    skill.scope = redact_string_counted(&skill.scope, &mut count);
    skill.trigger_keywords = skill
        .trigger_keywords
        .iter()
        .map(|kw| redact_string_counted(kw, &mut count))
        .collect();
    skill.steps = skill
        .steps
        .iter()
        .map(|step| redact_string_counted(step, &mut count))
        .collect();
    skill.pitfalls = skill
        .pitfalls
        .iter()
        .map(|pitfall| redact_string_counted(pitfall, &mut count))
        .collect();
    skill.evidence_memory_ids = skill
        .evidence_memory_ids
        .iter()
        .map(|mid| redact_string_counted(mid, &mut count))
        .collect();
    skill.preconditions = skill
        .preconditions
        .iter()
        .map(|p| redact_string_counted(p, &mut count))
        .collect();
    skill.verification_checks = skill
        .verification_checks
        .iter()
        .map(|v| redact_string_counted(v, &mut count))
        .collect();
    skill.tool_versions = skill
        .tool_versions
        .iter()
        .map(|tv| redact_string_counted(tv, &mut count))
        .collect();
    skill.safety_flags = skill
        .safety_flags
        .iter()
        .map(|sf| redact_string_counted(sf, &mut count))
        .collect();
    skill.requires_skill_ids = skill
        .requires_skill_ids
        .iter()
        .map(|rid| redact_string_counted(rid, &mut count))
        .collect();
    skill.source_uri = skill
        .source_uri
        .as_deref()
        .map(|s| redact_string_counted(s, &mut count));
    skill.source_published_at = skill
        .source_published_at
        .as_deref()
        .map(|s| redact_string_counted(s, &mut count));
    skill.supersedes = skill
        .supersedes
        .as_deref()
        .map(|s| redact_string_counted(s, &mut count));
    for pr in &mut skill.proof_refs {
        pr.source_uri = redact_string_counted(&pr.source_uri, &mut count);
        pr.caption = redact_string_counted(&pr.caption, &mut count);
    }
    (skill, count)
}

fn generate_prefixed_id(prefix: &str) -> String {
    let raw = Uuid::new_v4().simple().to_string();
    format!("{prefix}-{}", &raw[..ID_HEX_CHARS])
}

fn generate_unique_memory_id(existing: &[MemoryItem]) -> String {
    loop {
        let candidate = generate_prefixed_id("mem");
        if !existing.iter().any(|item| item.id == candidate) {
            return candidate;
        }
    }
}

fn generate_unique_blackboard_id(existing: &[BlackboardEntry]) -> String {
    loop {
        let candidate = generate_prefixed_id("bb");
        if !existing.iter().any(|entry| entry.id == candidate) {
            return candidate;
        }
    }
}

fn generate_unique_skill_id(existing: &[SkillPlaybook]) -> String {
    loop {
        let candidate = generate_prefixed_id("skill");
        if !existing.iter().any(|skill| skill.id == candidate) {
            return candidate;
        }
    }
}

fn detect_source_node() -> String {
    for key in ["PANYAFORGE_NODE_ID", "HOSTNAME", "COMPUTERNAME"] {
        let Ok(val) = std::env::var(key) else {
            continue;
        };
        let cleaned: String = val
            .trim()
            .chars()
            .filter(|ch| !ch.is_control() && !is_line_separator(*ch))
            .take(MAX_NODE_NAME_CHARS)
            .collect();
        if !cleaned.is_empty() {
            return redact_secrets(&cleaned).0;
        }
    }
    DEFAULT_NODE_NAME.to_string()
}

fn save_memories_jsonl(paths: &StorePaths, items: &[MemoryItem]) -> Result<()> {
    let mut out = String::new();
    for item in items {
        let line = serde_json::to_string(item).context("failed to serialize memory item")?;
        out.push_str(&line);
        out.push('\n');
    }
    atomic_write(&memories_file(paths), out.as_bytes())
}

fn load_raw_blackboard_entries(paths: &StorePaths) -> Result<Vec<BlackboardEntry>> {
    let path = blackboard_path(paths);
    let meta = match std::fs::metadata(&path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to inspect blackboard store {}", path.display()));
        }
    };

    if !meta.is_file() {
        bail!("blackboard store is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_BLACKBOARD_FILE_BYTES {
        bail!(
            "blackboard store {} exceeds maximum allowed size of {MAX_BLACKBOARD_FILE_BYTES} bytes",
            path.display()
        );
    }

    let file = File::open(&path)
        .with_context(|| format!("failed to open blackboard store {}", path.display()))?;
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(MAX_BLACKBOARD_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read blackboard store {}", path.display()))?;
    if buf.len() as u64 > MAX_BLACKBOARD_FILE_BYTES {
        bail!(
            "blackboard store {} exceeds maximum allowed size of {MAX_BLACKBOARD_FILE_BYTES} bytes",
            path.display()
        );
    }

    if buf.iter().all(u8::is_ascii_whitespace) {
        return Ok(Vec::new());
    }

    serde_json::from_slice(&buf)
        .with_context(|| format!("failed to parse blackboard store {}", path.display()))
}

fn save_raw_blackboard_entries(paths: &StorePaths, entries: &[BlackboardEntry]) -> Result<()> {
    let path = blackboard_path(paths);
    let json =
        serde_json::to_string_pretty(entries).context("failed to serialize blackboard store")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to persist blackboard store {}", path.display()))
}

fn enforce_blackboard_cap(entries: &mut Vec<BlackboardEntry>, now: DateTime<Utc>) {
    if entries.len() <= MAX_BLACKBOARD_ENTRIES {
        return;
    }

    entries.retain(|entry| !is_blackboard_expired(entry, now));
    if entries.len() <= MAX_BLACKBOARD_ENTRIES {
        return;
    }

    let excess = entries.len() - MAX_BLACKBOARD_ENTRIES;
    let mut eviction_order: Vec<(usize, bool, Option<DateTime<Utc>>)> = entries
        .iter()
        .enumerate()
        .map(|(idx, entry)| {
            let ts = effective_blackboard_ts(entry);
            (idx, !entry.resolved, ts)
        })
        .collect();

    eviction_order.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let evict_indices: HashSet<usize> = eviction_order
        .into_iter()
        .take(excess)
        .map(|(idx, _, _)| idx)
        .collect();

    let mut idx = 0usize;
    entries.retain(|_| {
        let keep = !evict_indices.contains(&idx);
        idx += 1;
        keep
    });
}

/// Schema version for cursor-based incremental delta sync bundles (`v0.6+`).
pub const SYNC_DELTA_SCHEMA_VERSION: u32 = 1;

/// Request parameters for cursor-based incremental delta sync export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncDeltaRequest {
    /// Optional RFC-3339 timestamp cursor; only items strictly newer than this cursor are exported.
    #[serde(default)]
    pub since_cursor: Option<String>,
    /// Optional namespace/scope filter (further constrained by `allowed_scopes`).
    #[serde(default)]
    pub scope: Option<String>,
    /// Include non-quarantined mined skill playbooks in the delta (default: `true`).
    #[serde(default = "default_true_sync")]
    pub include_skills: bool,
    /// Include memories superseded by newer memories (default: `false`).
    #[serde(default)]
    pub include_superseded: bool,
    /// Redact detected secrets before exporting (default: `true`).
    #[serde(default = "default_true_sync")]
    pub redact_secrets: bool,
    /// Optional maximum total items (`memories + skills`) to return in this page.
    #[serde(default)]
    pub limit: Option<usize>,
}

impl Default for SyncDeltaRequest {
    fn default() -> Self {
        Self {
            since_cursor: None,
            scope: None,
            include_skills: true,
            include_superseded: false,
            redact_secrets: true,
            limit: None,
        }
    }
}

/// Canonical payload of an incremental cursor delta sync bundle (excluding envelope metadata).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncDeltaPayload {
    pub schema_version: u32,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub since_cursor: Option<String>,
    pub next_cursor: String,
    #[serde(default)]
    pub memories: Vec<MemoryItem>,
    #[serde(default)]
    pub skills: Vec<SkillPlaybook>,
    pub total_exported: usize,
    pub has_more: bool,
}

/// Signed, SHA-256-verified cursor-based incremental delta sync bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncDeltaBundle {
    pub schema_version: u32,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub since_cursor: Option<String>,
    pub next_cursor: String,
    pub exported_at: String,
    pub source_node: String,
    pub total_exported: usize,
    pub has_more: bool,
    pub sha256: String,
    #[serde(default)]
    pub memories: Vec<MemoryItem>,
    #[serde(default)]
    pub skills: Vec<SkillPlaybook>,
}

impl SyncDeltaBundle {
    /// Extract the canonical payload view covered by [`Self::sha256`].
    pub fn to_payload(&self) -> SyncDeltaPayload {
        SyncDeltaPayload {
            schema_version: self.schema_version,
            scope: self.scope.clone(),
            since_cursor: self.since_cursor.clone(),
            next_cursor: self.next_cursor.clone(),
            memories: self.memories.clone(),
            skills: self.skills.clone(),
            total_exported: self.total_exported,
            has_more: self.has_more,
        }
    }
}

/// Summary report produced by [`import_sync_delta_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct SyncDeltaImportReport {
    pub imported_memories: usize,
    pub updated_memories: usize,
    pub skipped_unchanged: usize,
    pub imported_skills: usize,
    pub next_cursor: String,
    pub dry_run: bool,
    pub verified_sha256: bool,
    pub secrets_redacted: usize,
}

#[derive(Serialize)]
struct CanonicalSyncDeltaPayload<'a> {
    schema_version: u32,
    scope: &'a Option<String>,
    since_cursor: &'a Option<String>,
    next_cursor: &'a str,
    total_exported: usize,
    has_more: bool,
    memories: &'a [MemoryItem],
    skills: &'a [SkillPlaybook],
}

fn compute_delta_bundle_sha256(payload: &CanonicalSyncDeltaPayload<'_>) -> Result<String> {
    let canonical = serde_json::to_vec(payload)
        .context("failed to serialize canonical sync delta payload")?;
    let mut hasher = Sha256::new();
    hasher.update(&canonical);
    Ok(hex::encode(hasher.finalize()))
}

fn passes_strict_cursor(ts: Option<DateTime<Utc>>, since: Option<DateTime<Utc>>) -> bool {
    since.is_none_or(|cutoff| ts.is_some_and(|item_ts| item_ts > cutoff))
}

fn validate_delta_bundle_item_counts(bundle: &SyncDeltaBundle) -> Result<()> {
    if bundle.memories.len() > MAX_BUNDLE_MEMORIES {
        bail!(
            "sync delta bundle memories count {} exceeds maximum allowed limit of {MAX_BUNDLE_MEMORIES}",
            bundle.memories.len()
        );
    }
    if bundle.skills.len() > MAX_BUNDLE_SKILLS {
        bail!(
            "sync delta bundle skills count {} exceeds maximum allowed limit of {MAX_BUNDLE_SKILLS}",
            bundle.skills.len()
        );
    }
    Ok(())
}

/// Verify a [`SyncDeltaBundle`]'s `schema_version` (`== 1`) and canonical SHA-256 digest.
///
/// Returns `Err` if `bundle.schema_version != 1`, and `Ok(true)` / `Ok(false)` depending on
/// whether the recomputed canonical SHA-256 matches `bundle.sha256` in constant time.
pub fn verify_sync_delta_integrity(bundle: &SyncDeltaBundle) -> Result<bool> {
    if bundle.schema_version != SYNC_DELTA_SCHEMA_VERSION {
        bail!(
            "unsupported sync delta schema_version {} (expected {SYNC_DELTA_SCHEMA_VERSION})",
            bundle.schema_version
        );
    }

    let computed = compute_delta_bundle_sha256(&CanonicalSyncDeltaPayload {
        schema_version: bundle.schema_version,
        scope: &bundle.scope,
        since_cursor: &bundle.since_cursor,
        next_cursor: &bundle.next_cursor,
        total_exported: bundle.total_exported,
        has_more: bundle.has_more,
        memories: &bundle.memories,
        skills: &bundle.skills,
    })?;

    Ok(constant_time_eq(
        computed.as_bytes(),
        bundle.sha256.as_bytes(),
    ))
}

/// Export an incremental, cursor-paginated, SHA-256-verified delta sync bundle without any disk writes.
///
/// - Enforces fail-closed scope isolation via [`narrow_scopes`].
/// - Exports only memories and skills strictly newer than `req.since_cursor` (using `updated_at`
///   with fallback to `created_at` when empty).
/// - Excludes superseded memories unless `req.include_superseded` is `true`.
/// - Preserves all v0.4/v0.5 fields (`dependency_key`, `repair_state`, `stale_reasons`,
///   `supersedes`, `idea_status`, `derived_from`, `falsified_reason`, `benchmark_delta`,
///   `concept_edges`) and redacts secrets when `req.redact_secrets` is `true`.
/// - Computes `next_cursor` as the maximum RFC-3339 timestamp among exported items (or
///   `req.since_cursor` if 0 items were exported, or `exported_at` when no cursor was supplied).
pub fn export_sync_delta_scoped(
    paths: &StorePaths,
    req: &SyncDeltaRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<SyncDeltaBundle> {
    let effective_scopes = narrow_scopes(req.scope.as_deref(), allowed_scopes)?;
    let (since_canonical, since_dt) = parse_optional_since(req.since_cursor.as_deref())?;
    let excluded = crate::brain::exclude::list_excluded_folders(paths)?;

    let scope_filter = if req
        .scope
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        effective_scopes
            .as_ref()
            .and_then(|scopes| scopes.first())
            .cloned()
    } else {
        None
    };

    let all_memories = load_all_memories(paths)?;
    let superseded_ids: HashSet<String> = all_memories
        .iter()
        .filter_map(|m| normalize_opt_nonempty(m.supersedes.as_deref()))
        .collect();

    let mut excluded_memory_ids: HashSet<String> = HashSet::new();
    let mut memories = Vec::new();
    for item in all_memories {
        if memory_matches_excluded(&item, &excluded) {
            excluded_memory_ids.insert(item.id.trim().to_string());
            continue;
        }
        if !req.include_superseded && superseded_ids.contains(item.id.trim()) {
            continue;
        }
        let norm_ns = normalize_namespace(&item.namespace);
        if !scope_matches(&norm_ns, effective_scopes.as_deref()) {
            continue;
        }
        if !passes_strict_cursor(effective_memory_ts(&item), since_dt) {
            continue;
        }
        let mut prepared = if req.redact_secrets {
            redact_memory_item(item).0
        } else {
            item
        };
        prepared.id = prepared.id.trim().to_string();
        prepared.namespace = normalize_namespace(&prepared.namespace);
        prepared.supersedes = normalize_opt_nonempty(prepared.supersedes.as_deref());
        prepared.importance = if prepared.importance.is_finite() {
            prepared.importance.clamp(0.0, 1.0)
        } else {
            0.7
        };
        memories.push(prepared);
    }

    memories.sort_by(|a, b| {
        effective_memory_ts(a)
            .cmp(&effective_memory_ts(b))
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut skills = if req.include_skills {
        let mut loaded = Vec::new();
        for skill in load_mined_skills(paths, effective_scopes.as_deref())? {
            if skill.level == SkillLevel::Lv0Quarantined
                || skill.status == SkillStatus::Quarantined
            {
                continue;
            }
            if skill_matches_excluded(&skill, &excluded, &excluded_memory_ids) {
                continue;
            }
            if !passes_strict_cursor(parse_timestamp(&skill.updated_at), since_dt) {
                continue;
            }
            let mut prepared = if req.redact_secrets {
                redact_skill_playbook(skill).0
            } else {
                skill
            };
            prepared.id = prepared.id.trim().to_string();
            prepared.scope = normalize_namespace(&prepared.scope);
            prepared.confidence = if prepared.confidence.is_finite() {
                prepared.confidence.clamp(0.0, 1.0)
            } else {
                0.5
            };
            prepared.domain_lobe = prepared.domain_lobe.min(4);
            prepared.exec_stats.plasticity = if prepared.exec_stats.plasticity.is_finite() {
                prepared.exec_stats.plasticity.clamp(0.25, 2.0)
            } else {
                1.0
            };
            loaded.push(prepared);
        }
        loaded.sort_by(|a, b| {
            parse_timestamp(&a.updated_at)
                .cmp(&parse_timestamp(&b.updated_at))
                .then_with(|| a.id.cmp(&b.id))
        });
        loaded
    } else {
        Vec::new()
    };

    let mut has_more = false;
    if memories.len() > MAX_BUNDLE_MEMORIES {
        memories.truncate(MAX_BUNDLE_MEMORIES);
        has_more = true;
    }
    if skills.len() > MAX_BUNDLE_SKILLS {
        skills.truncate(MAX_BUNDLE_SKILLS);
        has_more = true;
    }

    if let Some(limit) = req.limit {
        if memories.len() > limit {
            memories.truncate(limit);
            skills.clear();
            has_more = true;
        } else {
            let remaining = limit.saturating_sub(memories.len());
            if skills.len() > remaining {
                skills.truncate(remaining);
                has_more = true;
            }
        }
    }

    let exported_at = Utc::now().to_rfc3339();
    let total_exported = memories.len() + skills.len();

    let max_ts = memories
        .iter()
        .filter_map(effective_memory_ts)
        .chain(skills.iter().filter_map(|s| parse_timestamp(&s.updated_at)))
        .max();

    let next_cursor = match max_ts {
        Some(dt) => dt.to_rfc3339(),
        None => since_canonical
            .clone()
            .unwrap_or_else(|| exported_at.clone()),
    };

    let sha256 = compute_delta_bundle_sha256(&CanonicalSyncDeltaPayload {
        schema_version: SYNC_DELTA_SCHEMA_VERSION,
        scope: &scope_filter,
        since_cursor: &since_canonical,
        next_cursor: &next_cursor,
        total_exported,
        has_more,
        memories: &memories,
        skills: &skills,
    })?;

    Ok(SyncDeltaBundle {
        schema_version: SYNC_DELTA_SCHEMA_VERSION,
        scope: scope_filter,
        since_cursor: since_canonical,
        next_cursor,
        exported_at,
        source_node: detect_source_node(),
        total_exported,
        has_more,
        sha256,
        memories,
        skills,
    })
}

/// Verify and idempotently import a [`SyncDeltaBundle`] into `paths`.
///
/// - Verifies item-count bounds and canonical SHA-256 digest FIRST (fail-closed on tamper).
/// - Strictly enforces `allowed_scopes` isolation before any mutation.
/// - Redacts detected secrets on import.
/// - Performs idempotent conflict resolution: skips memories whose existing timestamp is equal
///   or newer (`skipped_unchanged`), updates existing memories when incoming is strictly newer
///   (preserving all v0.4/v0.5 fields and monotonic `pinned`/`supersedes`), and inserts new ones.
/// - Performs ZERO disk writes when `dry_run` is `true`.
pub fn import_sync_delta_scoped(
    paths: &StorePaths,
    bundle: &SyncDeltaBundle,
    dry_run: bool,
    allowed_scopes: Option<&[String]>,
) -> Result<SyncDeltaImportReport> {
    validate_delta_bundle_item_counts(bundle)?;

    if !verify_sync_delta_integrity(bundle)? {
        bail!("sync delta bundle integrity check failed: sha256 mismatch");
    }

    if let Some(scopes) = allowed_scopes {
        narrow_scopes(None, Some(scopes))?;
    }
    if let Some(bundle_scope) = bundle
        .scope
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let validated_scope = validate_scope_name(bundle_scope, "delta bundle scope")?;
        ensure_scope_allowed(&validated_scope, "delta bundle scope", allowed_scopes)?;
    }

    let mut secrets_redacted = 0usize;

    // Phase 1: Validate and redact all incoming records before any disk writes.
    let mut incoming_memories = Vec::with_capacity(bundle.memories.len());
    for raw_mem in &bundle.memories {
        validate_id_field(&raw_mem.id, "memory id")?;
        let raw_ns = validate_scope_name(&raw_mem.namespace, "memory namespace")?;
        ensure_scope_allowed(&raw_ns, "memory namespace", allowed_scopes)?;

        let (mut mem, redacted_n) = redact_memory_item(raw_mem.clone());
        secrets_redacted += redacted_n;
        mem.id = mem.id.trim().to_string();
        mem.namespace = validate_scope_name(&mem.namespace, "memory namespace")?;
        ensure_scope_allowed(&mem.namespace, "memory namespace", allowed_scopes)?;
        incoming_memories.push(mem);
    }

    let mut incoming_skills = Vec::with_capacity(bundle.skills.len());
    for raw_skill in &bundle.skills {
        validate_id_field(&raw_skill.id, "skill id")?;
        let raw_scope = validate_scope_name(&raw_skill.scope, "skill scope")?;
        ensure_scope_allowed(&raw_scope, "skill scope", allowed_scopes)?;

        let (mut skill, redacted_n) = redact_skill_playbook(raw_skill.clone());
        secrets_redacted += redacted_n;
        skill.id = skill.id.trim().to_string();
        skill.scope = validate_scope_name(&skill.scope, "skill scope")?;
        ensure_scope_allowed(&skill.scope, "skill scope", allowed_scopes)?;
        incoming_skills.push(skill);
    }

    let now_str = Utc::now().to_rfc3339();
    let mut report = SyncDeltaImportReport {
        next_cursor: bundle.next_cursor.clone(),
        dry_run,
        verified_sha256: true,
        secrets_redacted,
        ..SyncDeltaImportReport::default()
    };

    // Phase 2: Idempotent memory merge preserving v0.4/v0.5 fields.
    let mut existing_memories = load_all_memories(paths)?;
    let mut memories_dirty = false;

    for mut inc in incoming_memories {
        if inc.content.trim().is_empty() {
            report.skipped_unchanged += 1;
            continue;
        }
        if inc.content_hash.trim().is_empty() {
            inc.content_hash = sha256_hex(&inc.content);
        }
        inc.supersedes = normalize_opt_nonempty(inc.supersedes.as_deref());

        let matched_idx = (!inc.id.is_empty())
            .then(|| existing_memories.iter().position(|ex| ex.id == inc.id))
            .flatten()
            .or_else(|| {
                existing_memories.iter().position(|ex| {
                    normalize_namespace(&ex.namespace).eq_ignore_ascii_case(&inc.namespace)
                        && ex.kind == inc.kind
                        && ex.title == inc.title
                        && ex.content == inc.content
                })
            });

        if let Some(idx) = matched_idx {
            let existing = &mut existing_memories[idx];
            ensure_scope_allowed(
                &normalize_namespace(&existing.namespace),
                "existing memory namespace",
                allowed_scopes,
            )?;

            if incoming_is_newer(existing, &inc) {
                let preserved_id = existing.id.clone();
                let preserved_pinned = existing.pinned || inc.pinned;
                let preserved_supersedes = normalize_opt_nonempty(inc.supersedes.as_deref())
                    .or_else(|| normalize_opt_nonempty(existing.supersedes.as_deref()));
                let preserved_created_at = if existing.created_at.trim().is_empty() {
                    if inc.created_at.trim().is_empty() {
                        now_str.clone()
                    } else {
                        inc.created_at.clone()
                    }
                } else {
                    existing.created_at.clone()
                };
                let preserved_access_count = existing.access_count.max(inc.access_count);
                let preserved_last_accessed_at = newest_opt_timestamp(
                    existing.last_accessed_at.as_deref(),
                    inc.last_accessed_at.as_deref(),
                );

                existing.id = preserved_id;
                existing.content = inc.content;
                existing.title = inc.title;
                existing.kind = inc.kind;
                existing.namespace = inc.namespace;
                existing.tags = inc.tags;
                existing.source_agent = inc.source_agent;
                existing.source_ref = inc.source_ref;
                existing.importance = if inc.importance.is_finite() {
                    inc.importance.clamp(0.0, 1.0)
                } else {
                    existing.importance
                };
                existing.pinned = preserved_pinned;
                existing.created_at = preserved_created_at;
                existing.updated_at = if inc.updated_at.trim().is_empty() {
                    if inc.created_at.trim().is_empty() {
                        now_str.clone()
                    } else {
                        inc.created_at
                    }
                } else {
                    inc.updated_at
                };
                existing.last_accessed_at = preserved_last_accessed_at;
                existing.access_count = preserved_access_count;
                existing.expires_at = inc.expires_at;
                existing.supersedes = preserved_supersedes;
                existing.content_hash = inc.content_hash;
                existing.metadata = inc.metadata;
                existing.idea_status = inc.idea_status;
                existing.derived_from = inc.derived_from;
                existing.falsified_reason = inc.falsified_reason;
                existing.benchmark_delta = inc.benchmark_delta;
                existing.concept_edges = inc.concept_edges;
                existing.dependency_key = inc.dependency_key;
                existing.repair_state = inc.repair_state;
                existing.stale_reasons = inc.stale_reasons;

                report.updated_memories += 1;
                memories_dirty = true;
            } else {
                if inc.pinned && !existing.pinned {
                    existing.pinned = true;
                    memories_dirty = true;
                }
                if normalize_opt_nonempty(existing.supersedes.as_deref()).is_none()
                    && inc.supersedes.is_some()
                {
                    existing.supersedes = inc.supersedes.clone();
                    memories_dirty = true;
                }
                report.skipped_unchanged += 1;
            }
        } else {
            if inc.id.is_empty() {
                inc.id = generate_unique_memory_id(&existing_memories);
            }
            if inc.created_at.trim().is_empty() {
                inc.created_at = if inc.updated_at.trim().is_empty() {
                    now_str.clone()
                } else {
                    inc.updated_at.clone()
                };
            }
            if inc.updated_at.trim().is_empty() {
                inc.updated_at = inc.created_at.clone();
            }
            inc.importance = if inc.importance.is_finite() {
                inc.importance.clamp(0.0, 1.0)
            } else {
                0.7
            };
            existing_memories.push(inc);
            report.imported_memories += 1;
            memories_dirty = true;
        }
    }

    // Phase 3: Idempotent skill merge.
    let mut existing_skills = load_mined_skills(paths, None)?;
    let mut skills_dirty = false;
    let mut skills_to_sync: Vec<SkillPlaybook> = Vec::new();

    for mut inc in incoming_skills {
        if inc.title.trim().is_empty()
            || inc.level == SkillLevel::Lv0Quarantined
            || inc.status == SkillStatus::Quarantined
        {
            report.skipped_unchanged += 1;
            continue;
        }

        inc.confidence = if inc.confidence.is_finite() {
            inc.confidence.clamp(0.0, 1.0)
        } else {
            0.5
        };
        inc.domain_lobe = inc.domain_lobe.min(4);
        inc.exec_stats.plasticity = if inc.exec_stats.plasticity.is_finite() {
            inc.exec_stats.plasticity.clamp(0.25, 2.0)
        } else {
            1.0
        };

        let matched_idx = existing_skills.iter().position(|ex| {
            (!inc.id.is_empty() && ex.id == inc.id)
                || (normalize_namespace(&ex.scope).eq_ignore_ascii_case(&inc.scope)
                    && ex.title == inc.title)
        });

        if let Some(idx) = matched_idx {
            let existing = &mut existing_skills[idx];
            ensure_scope_allowed(
                &normalize_namespace(&existing.scope),
                "existing skill scope",
                allowed_scopes,
            )?;
            let is_newer = match (
                parse_timestamp(&inc.updated_at),
                parse_timestamp(&existing.updated_at),
            ) {
                (Some(inc_ts), Some(ex_ts)) => inc_ts > ex_ts,
                (Some(_), None) => true,
                _ => false,
            };
            if is_newer {
                inc.id = existing.id.clone();
                *existing = inc.clone();
                skills_to_sync.push(inc);
                report.imported_skills += 1;
                skills_dirty = true;
            } else {
                report.skipped_unchanged += 1;
            }
        } else {
            if inc.id.is_empty() {
                inc.id = generate_unique_skill_id(&existing_skills);
            }
            skills_to_sync.push(inc.clone());
            existing_skills.push(inc);
            report.imported_skills += 1;
            skills_dirty = true;
        }
    }

    // Phase 4: Atomic persistence (strictly skipped on dry_run).
    if !dry_run {
        if memories_dirty {
            save_memories_jsonl(paths, &existing_memories)?;
            let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(paths);
            if hippo_path.exists() {
                let _ = std::fs::remove_file(&hippo_path);
            }
        }
        if skills_dirty {
            save_mined_skills(paths, &existing_skills)?;
            for skill in &skills_to_sync {
                let _ = sync_skill_to_corpus(paths, skill)?;
            }
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::blackboard::{
        list_blackboard, post_blackboard, BlackboardKind, BlackboardPostRequest,
    };
    use crate::brain::consolidate::skills_file_path;
    use crate::brain::memory::remember;
    use crate::brain::types::{MemoryKind, RememberRequest};
    use chrono::Duration;
    use tempfile::tempdir;

    fn test_paths(dir: &tempfile::TempDir) -> StorePaths {
        StorePaths::from_root(dir.path().to_path_buf())
    }

    fn make_skill(id: &str, scope: &str, title: &str, updated_at: &str) -> SkillPlaybook {
        SkillPlaybook {
            id: id.to_string(),
            title: title.to_string(),
            scope: scope.to_string(),
            trigger_keywords: vec!["deploy".to_string(), "sync".to_string()],
            steps: vec!["Run tests before merging".to_string()],
            pitfalls: vec!["Avoid unverified bundles".to_string()],
            evidence_memory_ids: vec!["mem-1".to_string()],
            confidence: 0.85,
            updated_at: updated_at.to_string(),
            ..Default::default()
        }
    }

    fn resign_bundle(bundle: &mut PortableSyncBundle) {
        bundle.sha256 = compute_bundle_sha256(
            bundle.format_version,
            &bundle.namespace_filter,
            &bundle.since,
            &bundle.memories,
            &bundle.blackboard,
            &bundle.skills,
        )
        .expect("recompute sha256");
    }

    #[test]
    fn test_sync_bundle_options_defaults_and_serde() {
        let def = SyncBundleOptions::default();
        assert!(def.namespace.is_none());
        assert!(def.since.is_none());
        assert!(def.include_memories);
        assert!(def.include_blackboard);
        assert!(def.include_skills);

        let from_empty: SyncBundleOptions = serde_json::from_str("{}").expect("parse empty");
        assert!(from_empty.include_memories);
        assert!(from_empty.include_blackboard);
        assert!(from_empty.include_skills);
    }

    #[test]
    fn test_export_verify_tamper_and_file_roundtrip() {
        let src_dir = tempdir().expect("tempdir");
        let src = test_paths(&src_dir);

        remember(
            &src,
            RememberRequest {
                content: "Use WAL mode for SQLite".to_string(),
                title: Some("SQLite WAL".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("alpha".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .expect("remember");

        post_blackboard(
            &src,
            BlackboardPostRequest {
                scope: Some("alpha".to_string()),
                agent: Some("codex".to_string()),
                kind: Some(BlackboardKind::Finding),
                title: "Sync worker ready".to_string(),
                content: "Verified atomic writes on macOS".to_string(),
                tags: vec!["sync".to_string()],
                ttl_minutes: Some(120),
            },
        )
        .expect("post blackboard");

        let now_str = Utc::now().to_rfc3339();
        save_mined_skills(
            &src,
            &[make_skill("skill-001", "alpha", "Atomic Sync", &now_str)],
        )
        .expect("save skills");

        let bundle = export_sync_bundle(&src, SyncBundleOptions::default(), None)
            .expect("export bundle");
        assert_eq!(bundle.format_version, 1);
        assert_eq!(bundle.memories.len(), 1);
        assert_eq!(bundle.blackboard.len(), 1);
        assert_eq!(bundle.skills.len(), 1);
        assert_eq!(bundle.sha256.len(), 64);
        assert!(verify_sync_bundle_integrity(&bundle).expect("verify intact"));

        // File roundtrip.
        let bundle_path = src_dir.path().join("delta.sync.json");
        write_sync_bundle_file(&bundle, &bundle_path).expect("write bundle");
        let reloaded = read_sync_bundle_file(&bundle_path).expect("read bundle");
        assert_eq!(reloaded.sha256, bundle.sha256);
        assert_eq!(reloaded.memories.len(), 1);

        // Path traversal & NUL rejection.
        let bad_traversal = src_dir.path().join("..").join("escape.json");
        assert!(write_sync_bundle_file(&bundle, &bad_traversal).is_err());
        assert!(read_sync_bundle_file(&bad_traversal).is_err());
        let bad_nul = Path::new("bad\0bundle.json");
        assert!(write_sync_bundle_file(&bundle, bad_nul).is_err());
        assert!(read_sync_bundle_file(bad_nul).is_err());

        // Tampering invalidates SHA-256 and blocks read & import.
        let mut tampered = bundle.clone();
        tampered.memories[0].content.push_str(" tampered");
        assert!(!verify_sync_bundle_integrity(&tampered).expect("verify tampered"));
        let dst_dir = tempdir().expect("dst tempdir");
        let dst = test_paths(&dst_dir);
        let err = import_sync_bundle(&dst, &tampered, false, None)
            .expect_err("tampered bundle must fail");
        assert!(err.to_string().contains("sha256 mismatch"));

        let tampered_path = src_dir.path().join("tampered.json");
        write_sync_bundle_file(&tampered, &tampered_path).expect("write tampered");
        assert!(read_sync_bundle_file(&tampered_path).is_err());

        // Unsupported format_version is rejected.
        let mut bad_ver = bundle;
        bad_ver.format_version = 99;
        assert!(verify_sync_bundle_integrity(&bad_ver).is_err());
    }

    #[test]
    fn test_lww_merge_preserves_pin_and_supersedes_and_skips_stale() {
        let dst_dir = tempdir().expect("dst tempdir");
        let dst = test_paths(&dst_dir);

        let t_old = (Utc::now() - Duration::hours(2)).to_rfc3339();
        let t_mid = (Utc::now() - Duration::hours(1)).to_rfc3339();
        let t_new = Utc::now().to_rfc3339();

        let existing = MemoryItem {
            id: "mem-shared01".to_string(),
            content: "Original body".to_string(),
            title: "Shared decision".to_string(),
            kind: MemoryKind::Decision,
            namespace: "work".to_string(),
            tags: vec!["v1".to_string()],
            source_agent: "claude".to_string(),
            source_ref: None,
            importance: 0.8,
            pinned: true,
            created_at: t_old.clone(),
            updated_at: t_mid.clone(),
            last_accessed_at: None,
            access_count: 5,
            expires_at: None,
            supersedes: Some("mem-ancestor00".to_string()),
            content_hash: sha256_hex("Original body"),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        save_memories_jsonl(&dst, std::slice::from_ref(&existing)).expect("seed dst");

        // Newer incoming memory is unpinned and has supersedes = None; both must be preserved!
        let mut newer_incoming = existing.clone();
        newer_incoming.content = "Updated body from peer".to_string();
        newer_incoming.content_hash = sha256_hex(&newer_incoming.content);
        newer_incoming.pinned = false;
        newer_incoming.supersedes = None;
        newer_incoming.updated_at = t_new;
        newer_incoming.access_count = 1;

        let mut bundle = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-lww-newer".to_string(),
            created_at: Utc::now().to_rfc3339(),
            source_node: "peer-a".to_string(),
            namespace_filter: Some("work".to_string()),
            since: None,
            sha256: String::new(),
            memories: vec![newer_incoming],
            blackboard: Vec::new(),
            skills: Vec::new(),
        };
        resign_bundle(&mut bundle);

        let report = import_sync_bundle(&dst, &bundle, false, None).expect("import newer");
        assert!(report.verified_sha256);
        assert_eq!(report.memories_added, 0);
        assert_eq!(report.memories_updated_lww, 1);
        assert_eq!(report.memories_skipped_stale_or_dup, 0);

        let stored = load_all_memories(&dst).expect("reload");
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].content, "Updated body from peer");
        assert!(stored[0].pinned, "pinned must remain true monotonically");
        assert_eq!(
            stored[0].supersedes.as_deref(),
            Some("mem-ancestor00"),
            "non-None supersedes must be preserved"
        );
        assert_eq!(stored[0].access_count, 5);

        // Stale incoming memory must be skipped without regressing content.
        let mut stale_incoming = existing;
        stale_incoming.content = "Stale overwrite attempt".to_string();
        stale_incoming.content_hash = sha256_hex(&stale_incoming.content);
        stale_incoming.updated_at = t_old;

        let mut stale_bundle = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-lww-stale".to_string(),
            created_at: Utc::now().to_rfc3339(),
            source_node: "peer-b".to_string(),
            namespace_filter: Some("work".to_string()),
            since: None,
            sha256: String::new(),
            memories: vec![stale_incoming],
            blackboard: Vec::new(),
            skills: Vec::new(),
        };
        resign_bundle(&mut stale_bundle);

        let stale_report =
            import_sync_bundle(&dst, &stale_bundle, false, None).expect("import stale");
        assert_eq!(stale_report.memories_updated_lww, 0);
        assert_eq!(stale_report.memories_skipped_stale_or_dup, 1);
        let after_stale = load_all_memories(&dst).expect("reload after stale");
        assert_eq!(after_stale[0].content, "Updated body from peer");
    }

    #[test]
    fn test_dry_run_performs_zero_disk_writes() {
        let src_dir = tempdir().expect("src tempdir");
        let src = test_paths(&src_dir);
        remember(
            &src,
            RememberRequest {
                content: "Dry run memory".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("remember");
        post_blackboard(
            &src,
            BlackboardPostRequest {
                scope: Some("alpha".to_string()),
                title: "Dry run finding".to_string(),
                content: "Do not persist on dry_run".to_string(),
                ..BlackboardPostRequest::default()
            },
        )
        .expect("post bb");
        save_mined_skills(
            &src,
            &[make_skill(
                "skill-dry",
                "alpha",
                "Dry Skill",
                &Utc::now().to_rfc3339(),
            )],
        )
        .expect("save skills");

        let bundle =
            export_sync_bundle(&src, SyncBundleOptions::default(), None).expect("export");

        let dst_dir = tempdir().expect("dst tempdir");
        let dst = test_paths(&dst_dir);
        let report = import_sync_bundle(&dst, &bundle, true, None).expect("dry run import");
        assert!(report.dry_run);
        assert!(report.verified_sha256);
        assert_eq!(report.memories_added, 1);
        assert_eq!(report.blackboard_added, 1);
        assert_eq!(report.skills_added, 1);
        assert!(!memories_file(&dst).exists());
        assert!(!blackboard_path(&dst).exists());
        assert!(!skills_file_path(&dst).exists());
        assert!(!dst.brain.exists());
    }

    #[test]
    fn test_scope_isolation_fail_closed_export_and_import() {
        let src_dir = tempdir().expect("src tempdir");
        let src = test_paths(&src_dir);

        remember(
            &src,
            RememberRequest {
                content: "Alpha secret plan".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("remember alpha");
        remember(
            &src,
            RememberRequest {
                content: "Beta private plan".to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("remember beta");
        post_blackboard(
            &src,
            BlackboardPostRequest {
                scope: Some("beta".to_string()),
                title: "Beta warning".to_string(),
                content: "Stay inside beta".to_string(),
                ..BlackboardPostRequest::default()
            },
        )
        .expect("post beta bb");
        save_mined_skills(
            &src,
            &[
                make_skill("skill-a", "alpha", "Alpha Playbook", &Utc::now().to_rfc3339()),
                make_skill("skill-b", "beta", "Beta Playbook", &Utc::now().to_rfc3339()),
            ],
        )
        .expect("save skills");

        let alpha_only = vec!["alpha".to_string()];
        let empty_scopes: Vec<String> = Vec::new();

        // Empty allowlist fails closed.
        assert!(export_sync_bundle(&src, SyncBundleOptions::default(), Some(&empty_scopes)).is_err());

        // Cross-scope export request fails closed.
        assert!(export_sync_bundle(
            &src,
            SyncBundleOptions {
                namespace: Some("beta".to_string()),
                ..SyncBundleOptions::default()
            },
            Some(&alpha_only),
        )
        .is_err());

        // Scoped export includes ONLY alpha items.
        let alpha_bundle =
            export_sync_bundle(&src, SyncBundleOptions::default(), Some(&alpha_only))
                .expect("scoped export");
        assert_eq!(alpha_bundle.memories.len(), 1);
        assert_eq!(alpha_bundle.memories[0].namespace, "alpha");
        assert!(alpha_bundle.blackboard.is_empty());
        assert_eq!(alpha_bundle.skills.len(), 1);
        assert_eq!(alpha_bundle.skills[0].scope, "alpha");

        // Full bundle containing beta items must be rejected fail-closed on import for alpha-only token.
        let full_bundle =
            export_sync_bundle(&src, SyncBundleOptions::default(), None).expect("full export");
        let dst_dir = tempdir().expect("dst tempdir");
        let dst = test_paths(&dst_dir);
        let err = import_sync_bundle(&dst, &full_bundle, false, Some(&alpha_only))
            .expect_err("cross-scope import must fail closed");
        assert!(err.to_string().contains("forbidden:"));
        assert!(!memories_file(&dst).exists());

        // Importing alpha_bundle into a store with existing beta memory must preserve beta memory.
        remember(
            &dst,
            RememberRequest {
                content: "Existing beta record".to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("seed beta in dst");
        let ok_report = import_sync_bundle(&dst, &alpha_bundle, false, Some(&alpha_only))
            .expect("scoped import");
        assert_eq!(ok_report.memories_added, 1);
        let all_dst = load_all_memories(&dst).expect("load dst");
        assert_eq!(all_dst.len(), 2);
        assert!(all_dst.iter().any(|m| m.namespace == "beta"));
        assert!(all_dst.iter().any(|m| m.namespace == "alpha"));
    }

    #[test]
    fn test_secret_redaction_since_filter_expired_blackboard_and_skill_dedup() {
        let src_dir = tempdir().expect("src tempdir");
        let src = test_paths(&src_dir);

        let t_old = (Utc::now() - Duration::hours(5)).to_rfc3339();
        let t_cutoff = (Utc::now() - Duration::hours(2)).to_rfc3339();
        let t_new = Utc::now().to_rfc3339();
        let t_future = (Utc::now() + Duration::hours(4)).to_rfc3339();

        let old_mem = MemoryItem {
            id: "mem-old".to_string(),
            content: "Old item".to_string(),
            title: "Old".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "default".to_string(),
            tags: Vec::new(),
            source_agent: "user".to_string(),
            source_ref: None,
            importance: 0.7,
            pinned: false,
            created_at: t_old.clone(),
            updated_at: t_old.clone(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex("Old item"),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        let new_mem = MemoryItem {
            id: "mem-new".to_string(),
            content: "Fresh item".to_string(),
            title: "New".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "default".to_string(),
            tags: Vec::new(),
            source_agent: "user".to_string(),
            source_ref: None,
            importance: 0.7,
            pinned: false,
            created_at: t_new.clone(),
            updated_at: t_new.clone(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex("Fresh item"),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        save_memories_jsonl(&src, &[old_mem, new_mem]).expect("save memories");

        let delta = export_sync_bundle(
            &src,
            SyncBundleOptions {
                since: Some(t_cutoff),
                include_memories: true,
                include_blackboard: false,
                include_skills: false,
                ..SyncBundleOptions::default()
            },
            None,
        )
        .expect("export delta");
        assert_eq!(delta.memories.len(), 1);
        assert_eq!(delta.memories[0].id, "mem-new");

        // Craft a valid-SHA256 bundle containing unredacted secrets, one expired blackboard entry,
        // one active blackboard entry, and duplicate skills.
        let leaked_openai = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let leaked_gh = concat!("ghp", "_abcdefghijklmnopqrstuvwxyz1234567890");
        let leaked_hf = concat!("hf", "_abcdefghijklmnopqrstuvwxyz123456");

        let mut crafted = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-secrets".to_string(),
            created_at: t_new.clone(),
            source_node: "untrusted-peer".to_string(),
            namespace_filter: None,
            since: None,
            sha256: String::new(),
            memories: vec![MemoryItem {
                id: "mem-sec".to_string(),
                content: format!("API key {leaked_openai} must be redacted"),
                title: "Secret memory".to_string(),
                kind: MemoryKind::Semantic,
                namespace: "default".to_string(),
                tags: Vec::new(),
                source_agent: "user".to_string(),
                source_ref: None,
                importance: 0.7,
                pinned: false,
                created_at: t_new.clone(),
                updated_at: t_new.clone(),
                last_accessed_at: None,
                access_count: 0,
                expires_at: None,
                supersedes: None,
                content_hash: String::new(),
                metadata: BTreeMap::new(),
                ..Default::default()
            }],
            blackboard: vec![
                BlackboardEntry {
                    id: "bb-expired".to_string(),
                    scope: "default".to_string(),
                    agent: "peer".to_string(),
                    kind: BlackboardKind::Warning,
                    title: "Expired entry".to_string(),
                    content: "Should be skipped".to_string(),
                    tags: Vec::new(),
                    resolved: false,
                    resolved_by: None,
                    created_at: t_old.clone(),
                    updated_at: t_old.clone(),
                    expires_at: t_old,
                },
                BlackboardEntry {
                    id: "bb-live".to_string(),
                    scope: "default".to_string(),
                    agent: "peer".to_string(),
                    kind: BlackboardKind::Finding,
                    title: "Live entry".to_string(),
                    content: format!("Rotate {leaked_gh} immediately"),
                    tags: Vec::new(),
                    resolved: false,
                    resolved_by: None,
                    created_at: t_new.clone(),
                    updated_at: t_new.clone(),
                    expires_at: t_future,
                },
            ],
            skills: vec![
                SkillPlaybook {
                    id: "skill-1".to_string(),
                    title: "Rotate Tokens".to_string(),
                    scope: "default".to_string(),
                    trigger_keywords: vec!["rotate".to_string()],
                    steps: vec![format!("Revoke {leaked_hf}")],
                    pitfalls: Vec::new(),
                    evidence_memory_ids: Vec::new(),
                    confidence: 0.9,
                    updated_at: t_new.clone(),
                    ..Default::default()
                },
                SkillPlaybook {
                    id: "skill-2".to_string(),
                    title: "Rotate Tokens".to_string(),
                    scope: "default".to_string(),
                    trigger_keywords: vec!["rotate".to_string()],
                    steps: vec!["Duplicate by (scope, title)".to_string()],
                    pitfalls: Vec::new(),
                    evidence_memory_ids: Vec::new(),
                    confidence: 0.9,
                    updated_at: t_new,
                    ..Default::default()
                },
            ],
        };
        resign_bundle(&mut crafted);

        let dst_dir = tempdir().expect("dst tempdir");
        let dst = test_paths(&dst_dir);
        let report = import_sync_bundle(&dst, &crafted, false, None).expect("import crafted");
        assert_eq!(report.memories_added, 1);
        assert_eq!(report.blackboard_added, 1);
        assert_eq!(report.blackboard_skipped, 1);
        assert_eq!(report.skills_added, 1);
        assert_eq!(report.skills_skipped, 1);
        assert_eq!(report.secrets_redacted, 3);

        let saved_mems = load_all_memories(&dst).expect("load mems");
        assert!(!saved_mems[0].content.contains(leaked_openai));
        assert!(saved_mems[0].content.contains("[REDACTED]"));

        let saved_bb = list_blackboard(&dst, None, true, 50).expect("load bb");
        assert_eq!(saved_bb.len(), 1);
        assert!(!saved_bb[0].content.contains(leaked_gh));
        assert!(saved_bb[0].content.contains("[REDACTED]"));

        let saved_skills = load_mined_skills(&dst, None).expect("load skills");
        assert_eq!(saved_skills.len(), 1);
        assert!(!saved_skills[0].steps[0].contains(leaked_hf));
        assert!(saved_skills[0].steps[0].contains("[REDACTED]"));
    }

    #[test]
    fn test_sync_bundle_scale_300_memories_100_blackboard_50_skills_roundtrip() {
        const MEMORY_COUNT: usize = 300;
        const BLACKBOARD_COUNT: usize = 100;
        const SKILL_COUNT: usize = 50;
        const TOTAL_RECORDS: usize = MEMORY_COUNT + BLACKBOARD_COUNT + SKILL_COUNT;
        const NAMESPACES: [&str; 3] = ["alpha", "beta", "gamma"];
        const MEMORY_KINDS: [MemoryKind; 8] = [
            MemoryKind::Semantic,
            MemoryKind::Episodic,
            MemoryKind::Procedural,
            MemoryKind::Decision,
            MemoryKind::Preference,
            MemoryKind::ProjectFact,
            MemoryKind::BugFix,
            MemoryKind::Bookmark,
        ];
        const BB_KINDS: [BlackboardKind; 5] = [
            BlackboardKind::Finding,
            BlackboardKind::TaskClaim,
            BlackboardKind::Warning,
            BlackboardKind::Artifact,
            BlackboardKind::Question,
        ];
        const IMPORTANCE_STEPS: [f32; 5] = [0.5, 0.6, 0.7, 0.8, 0.9];
        const CONFIDENCE_STEPS: [f64; 4] = [0.6, 0.7, 0.8, 0.9];

        let src_dir = tempdir().expect("src tempdir");
        let src = test_paths(&src_dir);

        let base_time = Utc::now() - Duration::hours(2);
        let future_expiry = (Utc::now() + Duration::hours(8)).to_rfc3339();

        // Seed 300 memories, 100 blackboard entries, and 50 skills across 3 namespaces
        // in reverse ID order to exercise deterministic canonical sorting on export.
        let mut memories = Vec::with_capacity(MEMORY_COUNT);
        for i in (0..MEMORY_COUNT).rev() {
            let ns = NAMESPACES[i % NAMESPACES.len()];
            let ts = (base_time
                + Duration::seconds(i64::try_from(i).expect("memory index fits i64")))
            .to_rfc3339();
            let content =
                format!("Scale memory payload {i:04} in namespace {ns} for portable sync");
            let mut metadata = BTreeMap::new();
            metadata.insert("index".to_string(), format!("{i:04}"));
            metadata.insert("namespace".to_string(), ns.to_string());
            memories.push(MemoryItem {
                id: format!("mem-scale-{i:04}"),
                content_hash: sha256_hex(&content),
                content,
                title: format!("Scale Memory #{i:03}"),
                kind: MEMORY_KINDS[i % MEMORY_KINDS.len()],
                namespace: ns.to_string(),
                tags: vec!["scale".to_string(), ns.to_string()],
                source_agent: "scale-test".to_string(),
                source_ref: Some(format!("session-{:02}", i % 20)),
                importance: IMPORTANCE_STEPS[i % IMPORTANCE_STEPS.len()],
                pinned: i % 15 == 0,
                created_at: ts.clone(),
                updated_at: ts,
                last_accessed_at: None,
                access_count: u64::try_from(i % 7).expect("access count fits u64"),
                expires_at: None,
                supersedes: (i > 0 && i % 30 == 0).then(|| format!("mem-scale-{:04}", i - 1)),
                metadata,
                ..Default::default()
            });
        }
        save_memories_jsonl(&src, &memories).expect("seed 300 memories");

        let mut blackboard = Vec::with_capacity(BLACKBOARD_COUNT);
        for i in (0..BLACKBOARD_COUNT).rev() {
            let ns = NAMESPACES[i % NAMESPACES.len()];
            let ts = (base_time
                + Duration::seconds(i64::try_from(i).expect("blackboard index fits i64")))
            .to_rfc3339();
            let resolved = i % 5 == 0;
            blackboard.push(BlackboardEntry {
                id: format!("bb-scale-{i:04}"),
                scope: ns.to_string(),
                agent: format!("agent-{}", i % 4),
                kind: BB_KINDS[i % BB_KINDS.len()],
                title: format!("Scale Blackboard #{i:03}"),
                content: format!("Shared blackboard note {i:04} in scope {ns}"),
                tags: vec!["scale-bb".to_string(), ns.to_string()],
                resolved,
                resolved_by: resolved.then(|| "scale-verifier".to_string()),
                created_at: ts.clone(),
                updated_at: ts,
                expires_at: future_expiry.clone(),
            });
        }
        save_raw_blackboard_entries(&src, &blackboard).expect("seed 100 blackboard entries");

        let mut skills = Vec::with_capacity(SKILL_COUNT);
        for i in (0..SKILL_COUNT).rev() {
            let ns = NAMESPACES[i % NAMESPACES.len()];
            let ts = (base_time
                + Duration::seconds(i64::try_from(i).expect("skill index fits i64")))
            .to_rfc3339();
            skills.push(SkillPlaybook {
                id: format!("skill-scale-{i:04}"),
                title: format!("Scale Skill Playbook #{i:03}"),
                scope: ns.to_string(),
                trigger_keywords: vec!["scale".to_string(), ns.to_string()],
                steps: vec![
                    format!("Step 1: validate bundle {i:03}"),
                    format!("Step 2: verify scope {ns}"),
                ],
                pitfalls: vec![format!("Pitfall {i:03}: avoid unverified payload")],
                evidence_memory_ids: vec![format!("mem-scale-{i:04}")],
                confidence: CONFIDENCE_STEPS[i % CONFIDENCE_STEPS.len()],
                updated_at: ts,
                ..Default::default()
            });
        }
        save_mined_skills(&src, &skills).expect("seed 50 skills");

        // Export twice and verify deterministic canonical SHA-256 + integrity.
        let bundle_first =
            export_sync_bundle(&src, SyncBundleOptions::default(), None).expect("export first");
        let bundle_second =
            export_sync_bundle(&src, SyncBundleOptions::default(), None).expect("export second");

        assert_eq!(bundle_first.format_version, 1);
        assert_eq!(bundle_first.memories.len(), MEMORY_COUNT);
        assert_eq!(bundle_first.blackboard.len(), BLACKBOARD_COUNT);
        assert_eq!(bundle_first.skills.len(), SKILL_COUNT);
        assert_eq!(
            bundle_first.memories.len()
                + bundle_first.blackboard.len()
                + bundle_first.skills.len(),
            TOTAL_RECORDS
        );
        assert_eq!(bundle_first.sha256.len(), 64);
        assert_eq!(bundle_first.sha256, bundle_second.sha256);
        assert!(verify_sync_bundle_integrity(&bundle_first).expect("verify exported bundle"));

        // Verify file write/read roundtrip preserves SHA-256 and all 450 records.
        let bundle_path = src_dir.path().join("scale-450.sync.json");
        write_sync_bundle_file(&bundle_first, &bundle_path).expect("write scale bundle");
        let loaded_bundle = read_sync_bundle_file(&bundle_path).expect("read scale bundle");
        assert_eq!(loaded_bundle.sha256, bundle_first.sha256);
        assert_eq!(
            loaded_bundle.memories.len()
                + loaded_bundle.blackboard.len()
                + loaded_bundle.skills.len(),
            TOTAL_RECORDS
        );

        // First import into a fresh store: all 450 records added, 0 skipped.
        let dst_dir = tempdir().expect("dst tempdir");
        let dst = test_paths(&dst_dir);
        let first_import =
            import_sync_bundle(&dst, &loaded_bundle, false, None).expect("first import");
        assert!(first_import.verified_sha256);
        assert!(!first_import.dry_run);
        assert_eq!(first_import.memories_added, MEMORY_COUNT);
        assert_eq!(first_import.memories_updated_lww, 0);
        assert_eq!(first_import.memories_skipped_stale_or_dup, 0);
        assert_eq!(first_import.blackboard_added, BLACKBOARD_COUNT);
        assert_eq!(first_import.blackboard_skipped, 0);
        assert_eq!(first_import.skills_added, SKILL_COUNT);
        assert_eq!(first_import.skills_skipped, 0);
        assert_eq!(first_import.secrets_redacted, 0);

        // Verify exact stored counts and per-namespace distribution across all 3 namespaces.
        let dst_memories = load_all_memories(&dst).expect("load dst memories");
        let dst_blackboard =
            list_blackboard(&dst, None, true, MAX_BLACKBOARD_ENTRIES).expect("load dst blackboard");
        let dst_skills = load_mined_skills(&dst, None).expect("load dst skills");
        assert_eq!(dst_memories.len(), MEMORY_COUNT);
        assert_eq!(dst_blackboard.len(), BLACKBOARD_COUNT);
        assert_eq!(dst_skills.len(), SKILL_COUNT);

        for (ns_idx, ns) in NAMESPACES.iter().enumerate() {
            let expected_mems = (0..MEMORY_COUNT).filter(|i| i % 3 == ns_idx).count();
            let expected_bb = (0..BLACKBOARD_COUNT).filter(|i| i % 3 == ns_idx).count();
            let expected_skills = (0..SKILL_COUNT).filter(|i| i % 3 == ns_idx).count();
            assert_eq!(
                dst_memories.iter().filter(|m| m.namespace == *ns).count(),
                expected_mems
            );
            assert_eq!(
                dst_blackboard.iter().filter(|b| b.scope == *ns).count(),
                expected_bb
            );
            assert_eq!(
                dst_skills.iter().filter(|s| s.scope == *ns).count(),
                expected_skills
            );
        }

        // Re-export from fresh store must yield identical deterministic SHA-256.
        let reexported =
            export_sync_bundle(&dst, SyncBundleOptions::default(), None).expect("reexport dst");
        assert!(verify_sync_bundle_integrity(&reexported).expect("verify reexported bundle"));
        assert_eq!(reexported.sha256, bundle_first.sha256);

        // Second import into same store must be 100% idempotent: 0 added, all 450 skipped.
        let second_import =
            import_sync_bundle(&dst, &loaded_bundle, false, None).expect("second import");
        assert!(second_import.verified_sha256);
        assert!(!second_import.dry_run);
        assert_eq!(second_import.memories_added, 0);
        assert_eq!(second_import.memories_updated_lww, 0);
        assert_eq!(second_import.memories_skipped_stale_or_dup, MEMORY_COUNT);
        assert_eq!(second_import.blackboard_added, 0);
        assert_eq!(second_import.blackboard_skipped, BLACKBOARD_COUNT);
        assert_eq!(second_import.skills_added, 0);
        assert_eq!(second_import.skills_skipped, SKILL_COUNT);
        assert_eq!(second_import.secrets_redacted, 0);

        // Post-reimport store remains unchanged with identical canonical SHA-256.
        let after_second = export_sync_bundle(&dst, SyncBundleOptions::default(), None)
            .expect("export after second import");
        assert!(verify_sync_bundle_integrity(&after_second).expect("verify after second import"));
        assert_eq!(
            after_second.memories.len()
                + after_second.blackboard.len()
                + after_second.skills.len(),
            TOTAL_RECORDS
        );
        assert_eq!(after_second.sha256, bundle_first.sha256);
    }

    #[test]
    fn test_phase38_sync_bundle_rejects_symlink_write_oversize_and_redacts_tags_metadata() {
        let now_str = Utc::now().to_rfc3339();
        let future_str = (Utc::now() + Duration::hours(4)).to_rfc3339();

        // 1. Reject symlink destination writes (both live and dangling symlinks).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let sym_dir = tempdir().expect("symlink tempdir");
            let target_path = sym_dir.path().join("victim.json");
            std::fs::write(&target_path, "original-victim-content").expect("seed victim");

            let live_link = sym_dir.path().join("bundle-link.json");
            symlink(&target_path, &live_link).expect("create live symlink");

            let dangling_link = sym_dir.path().join("dangling-link.json");
            symlink(sym_dir.path().join("missing-target.json"), &dangling_link)
                .expect("create dangling symlink");

            let mut empty_bundle = PortableSyncBundle {
                format_version: 1,
                bundle_id: "sync-symlink-check".to_string(),
                created_at: now_str.clone(),
                source_node: "local".to_string(),
                namespace_filter: None,
                since: None,
                sha256: String::new(),
                memories: Vec::new(),
                blackboard: Vec::new(),
                skills: Vec::new(),
            };
            resign_bundle(&mut empty_bundle);

            let err = write_sync_bundle_file(&empty_bundle, &live_link)
                .expect_err("live symlink destination must be rejected");
            assert!(err.to_string().contains("symlink"));
            assert_eq!(
                std::fs::read_to_string(&target_path).expect("read victim"),
                "original-victim-content"
            );

            let dangling_err = write_sync_bundle_file(&empty_bundle, &dangling_link)
                .expect_err("dangling symlink destination must be rejected");
            assert!(dangling_err.to_string().contains("symlink"));
        }

        // 2. Reject oversize item counts before processing in import_sync_bundle.
        let oversize_dst_dir = tempdir().expect("oversize dst tempdir");
        let oversize_dst = test_paths(&oversize_dst_dir);

        let sample_mem = MemoryItem {
            id: "mem-bound".to_string(),
            content: "Bounded memory".to_string(),
            title: "Bound".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "default".to_string(),
            tags: Vec::new(),
            source_agent: "tester".to_string(),
            source_ref: None,
            importance: 0.5,
            pinned: false,
            created_at: now_str.clone(),
            updated_at: now_str.clone(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex("Bounded memory"),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        let oversize_mems = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-over-mems".to_string(),
            created_at: now_str.clone(),
            source_node: "peer".to_string(),
            namespace_filter: None,
            since: None,
            sha256: String::new(),
            memories: vec![sample_mem; MAX_BUNDLE_MEMORIES + 1],
            blackboard: Vec::new(),
            skills: Vec::new(),
        };
        let mem_err = import_sync_bundle(&oversize_dst, &oversize_mems, false, None)
            .expect_err("oversize memories must be rejected");
        assert!(mem_err.to_string().contains("memories"));

        let sample_bb = BlackboardEntry {
            id: "bb-bound".to_string(),
            scope: "default".to_string(),
            agent: "tester".to_string(),
            kind: BlackboardKind::Finding,
            title: "Bound bb".to_string(),
            content: "Bounded entry".to_string(),
            tags: Vec::new(),
            resolved: false,
            resolved_by: None,
            created_at: now_str.clone(),
            updated_at: now_str.clone(),
            expires_at: future_str,
        };
        let oversize_bb = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-over-bb".to_string(),
            created_at: now_str.clone(),
            source_node: "peer".to_string(),
            namespace_filter: None,
            since: None,
            sha256: String::new(),
            memories: Vec::new(),
            blackboard: vec![sample_bb; MAX_BUNDLE_BLACKBOARD + 1],
            skills: Vec::new(),
        };
        let bb_err = import_sync_bundle(&oversize_dst, &oversize_bb, false, None)
            .expect_err("oversize blackboard must be rejected");
        assert!(bb_err.to_string().contains("blackboard"));

        let sample_skill = make_skill("skill-bound", "default", "Bound Skill", &now_str);
        let oversize_skills = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-over-skills".to_string(),
            created_at: now_str.clone(),
            source_node: "peer".to_string(),
            namespace_filter: None,
            since: None,
            sha256: String::new(),
            memories: Vec::new(),
            blackboard: Vec::new(),
            skills: vec![sample_skill; MAX_BUNDLE_SKILLS + 1],
        };
        let skill_err = import_sync_bundle(&oversize_dst, &oversize_skills, false, None)
            .expect_err("oversize skills must be rejected");
        assert!(skill_err.to_string().contains("skills"));
        assert!(!memories_file(&oversize_dst).exists());
        assert!(!blackboard_path(&oversize_dst).exists());
        assert!(!skills_file_path(&oversize_dst).exists());

        // 3. Redact secrets in memory.tags, memory.metadata values, and skill.steps
        //    on BOTH export and import (even when title and content contain no secrets).
        let tag_secret = concat!("sk-", "proj-tagsecret1234567890abcdefghij");
        let meta_secret = concat!("ghp", "_metasecret1234567890abcdefghijklmn");
        let step_secret = concat!("hf", "_stepsecret1234567890abcdefgh");

        let mut raw_meta = BTreeMap::new();
        raw_meta.insert("upstream_token".to_string(), format!("token={meta_secret}"));

        let raw_mem = MemoryItem {
            id: "mem-redact-fields".to_string(),
            content: "Benign memory body without secrets".to_string(),
            title: "Benign title".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "default".to_string(),
            tags: vec![format!("api-key:{tag_secret}")],
            source_agent: "tester".to_string(),
            source_ref: None,
            importance: 0.7,
            pinned: false,
            created_at: now_str.clone(),
            updated_at: now_str.clone(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex("Benign memory body without secrets"),
            metadata: raw_meta,
            ..Default::default()
        };
        let raw_skill = SkillPlaybook {
            id: "skill-redact-steps".to_string(),
            title: "Benign skill title".to_string(),
            scope: "default".to_string(),
            trigger_keywords: vec!["deploy".to_string()],
            steps: vec![format!("Authenticate with {step_secret} before deploy")],
            pitfalls: Vec::new(),
            evidence_memory_ids: Vec::new(),
            confidence: 0.85,
            updated_at: now_str.clone(),
            ..Default::default()
        };

        // 3a. Export redaction path.
        let src_dir = tempdir().expect("src tempdir");
        let src = test_paths(&src_dir);
        save_memories_jsonl(&src, std::slice::from_ref(&raw_mem)).expect("seed raw memory");
        save_mined_skills(&src, std::slice::from_ref(&raw_skill)).expect("seed raw skill");

        let exported =
            export_sync_bundle(&src, SyncBundleOptions::default(), None).expect("export bundle");
        assert_eq!(exported.memories.len(), 1);
        assert!(!exported.memories[0].tags[0].contains(tag_secret));
        assert!(exported.memories[0].tags[0].contains("[REDACTED]"));
        let exported_meta = exported.memories[0]
            .metadata
            .get("upstream_token")
            .expect("exported metadata key");
        assert!(!exported_meta.contains(meta_secret));
        assert!(exported_meta.contains("[REDACTED]"));
        assert_eq!(exported.skills.len(), 1);
        assert!(!exported.skills[0].steps[0].contains(step_secret));
        assert!(exported.skills[0].steps[0].contains("[REDACTED]"));

        // 3b. Import redaction path (resigned bundle with unredacted tags, metadata, steps).
        let mut crafted = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-redact-import".to_string(),
            created_at: now_str,
            source_node: "untrusted-peer".to_string(),
            namespace_filter: None,
            since: None,
            sha256: String::new(),
            memories: vec![raw_mem],
            blackboard: Vec::new(),
            skills: vec![raw_skill],
        };
        resign_bundle(&mut crafted);

        let import_dst_dir = tempdir().expect("import dst tempdir");
        let import_dst = test_paths(&import_dst_dir);
        let report =
            import_sync_bundle(&import_dst, &crafted, false, None).expect("import crafted");
        assert_eq!(report.memories_added, 1);
        assert_eq!(report.skills_added, 1);
        assert_eq!(report.secrets_redacted, 3);

        let saved_mems = load_all_memories(&import_dst).expect("load saved memories");
        assert_eq!(saved_mems.len(), 1);
        assert!(!saved_mems[0].tags[0].contains(tag_secret));
        assert!(saved_mems[0].tags[0].contains("[REDACTED]"));
        let saved_meta = saved_mems[0]
            .metadata
            .get("upstream_token")
            .expect("saved metadata key");
        assert!(!saved_meta.contains(meta_secret));
        assert!(saved_meta.contains("[REDACTED]"));

        let saved_skills = load_mined_skills(&import_dst, None).expect("load saved skills");
        assert_eq!(saved_skills.len(), 1);
        assert!(!saved_skills[0].steps[0].contains(step_secret));
        assert!(saved_skills[0].steps[0].contains("[REDACTED]"));
    }

    #[test]
    fn test_phase40_cross_scope_id_hijack_blocked_and_commutative_monotonic_merge() {
        let t_old = (Utc::now() - Duration::hours(2)).to_rfc3339();
        let t_new = Utc::now().to_rfc3339();

        // 1. Cross-scope ID hijack must fail closed before mutating an existing beta memory.
        let hijack_dir = tempdir().expect("hijack tempdir");
        let hijack_dst = test_paths(&hijack_dir);
        let existing_beta = MemoryItem {
            id: "mem-cross-scope-1".to_string(),
            content: "Original beta secret".to_string(),
            title: "Beta Decision".to_string(),
            kind: MemoryKind::Decision,
            namespace: "beta".to_string(),
            tags: Vec::new(),
            source_agent: "beta-agent".to_string(),
            source_ref: None,
            importance: 0.9,
            pinned: false,
            created_at: t_old.clone(),
            updated_at: t_old.clone(),
            last_accessed_at: None,
            access_count: 1,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex("Original beta secret"),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        save_memories_jsonl(&hijack_dst, std::slice::from_ref(&existing_beta))
            .expect("seed beta memory");

        let mut hijack_mem = existing_beta.clone();
        hijack_mem.namespace = "alpha".to_string();
        hijack_mem.content = "Overwritten by alpha token".to_string();
        hijack_mem.content_hash = sha256_hex(&hijack_mem.content);
        hijack_mem.updated_at = t_new.clone();

        let mut hijack_bundle = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-hijack".to_string(),
            created_at: t_new.clone(),
            source_node: "alpha-peer".to_string(),
            namespace_filter: Some("alpha".to_string()),
            since: None,
            sha256: String::new(),
            memories: vec![hijack_mem],
            blackboard: Vec::new(),
            skills: Vec::new(),
        };
        resign_bundle(&mut hijack_bundle);

        let alpha_only = vec!["alpha".to_string()];
        let err = import_sync_bundle(&hijack_dst, &hijack_bundle, false, Some(&alpha_only))
            .expect_err("cross-scope ID overwrite must fail closed");
        assert!(err.to_string().contains("forbidden:"));
        assert!(err.to_string().contains("existing memory namespace"));

        let after_hijack = load_all_memories(&hijack_dst).expect("reload after rejected hijack");
        assert_eq!(after_hijack.len(), 1);
        assert_eq!(after_hijack[0].namespace, "beta");
        assert_eq!(after_hijack[0].content, "Original beta secret");

        // 2. Commutative monotonic pin/supersede merge: merge(A, B) == merge(B, A).
        let mem_newer = MemoryItem {
            id: "mem-comm-1".to_string(),
            content: "Newer body".to_string(),
            title: "Commutative".to_string(),
            kind: MemoryKind::Decision,
            namespace: "work".to_string(),
            tags: Vec::new(),
            source_agent: "peer-a".to_string(),
            source_ref: None,
            importance: 0.8,
            pinned: false,
            created_at: t_old.clone(),
            updated_at: t_new.clone(),
            last_accessed_at: None,
            access_count: 2,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex("Newer body"),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        let mem_older_pinned = MemoryItem {
            id: "mem-comm-1".to_string(),
            content: "Older body".to_string(),
            title: "Commutative".to_string(),
            kind: MemoryKind::Decision,
            namespace: "work".to_string(),
            tags: Vec::new(),
            source_agent: "peer-b".to_string(),
            source_ref: None,
            importance: 0.8,
            pinned: true,
            created_at: t_old.clone(),
            updated_at: t_old,
            last_accessed_at: None,
            access_count: 1,
            expires_at: None,
            supersedes: Some("mem-ancestor-40".to_string()),
            content_hash: sha256_hex("Older body"),
            metadata: BTreeMap::new(),
            ..Default::default()
        };

        // Order AB: store has newer (unpinned, no supersedes), imports older (pinned + supersedes).
        let dir_ab = tempdir().expect("ab tempdir");
        let paths_ab = test_paths(&dir_ab);
        save_memories_jsonl(&paths_ab, std::slice::from_ref(&mem_newer)).expect("seed newer");
        let mut bundle_b = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-comm-b".to_string(),
            created_at: t_new.clone(),
            source_node: "peer-b".to_string(),
            namespace_filter: Some("work".to_string()),
            since: None,
            sha256: String::new(),
            memories: vec![mem_older_pinned.clone()],
            blackboard: Vec::new(),
            skills: Vec::new(),
        };
        resign_bundle(&mut bundle_b);
        import_sync_bundle(&paths_ab, &bundle_b, false, None).expect("merge(A, B)");
        let res_ab = load_all_memories(&paths_ab).expect("load ab");

        // Order BA: store has older (pinned + supersedes), imports newer (unpinned, no supersedes).
        let dir_ba = tempdir().expect("ba tempdir");
        let paths_ba = test_paths(&dir_ba);
        save_memories_jsonl(&paths_ba, std::slice::from_ref(&mem_older_pinned))
            .expect("seed older");
        let mut bundle_a = PortableSyncBundle {
            format_version: 1,
            bundle_id: "sync-comm-a".to_string(),
            created_at: t_new,
            source_node: "peer-a".to_string(),
            namespace_filter: Some("work".to_string()),
            since: None,
            sha256: String::new(),
            memories: vec![mem_newer],
            blackboard: Vec::new(),
            skills: Vec::new(),
        };
        resign_bundle(&mut bundle_a);
        import_sync_bundle(&paths_ba, &bundle_a, false, None).expect("merge(B, A)");
        let res_ba = load_all_memories(&paths_ba).expect("load ba");

        assert_eq!(res_ab.len(), 1);
        assert_eq!(res_ba.len(), 1);
        assert_eq!(res_ab[0].content, "Newer body");
        assert_eq!(res_ba[0].content, "Newer body");
        assert!(res_ab[0].pinned);
        assert!(res_ba[0].pinned);
        assert_eq!(res_ab[0].supersedes.as_deref(), Some("mem-ancestor-40"));
        assert_eq!(res_ba[0].supersedes.as_deref(), Some("mem-ancestor-40"));
    }

    #[test]
    fn test_phase41_import_sync_bundle_invalidates_hippo_dual_graph_on_commit_only() {
        let src_dir = tempdir().expect("src tempdir");
        let src = test_paths(&src_dir);
        remember(
            &src,
            RememberRequest {
                content: "Synced architecture decision for HippoRAG".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            },
        )
        .expect("remember");

        let bundle =
            export_sync_bundle(&src, SyncBundleOptions::default(), None).expect("export");

        let dst_dir = tempdir().expect("dst tempdir");
        let dst = test_paths(&dst_dir);
        let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(&dst);
        if let Some(parent) = hippo_path.parent() {
            std::fs::create_dir_all(parent).expect("create hippo graph dir");
        }
        std::fs::write(&hippo_path, "{\"stale\":true}").expect("seed hippo cache");

        // dry_run must perform zero disk writes and preserve the cached dual graph.
        let dry_report = import_sync_bundle(&dst, &bundle, true, None).expect("dry run import");
        assert!(dry_report.dry_run);
        assert_eq!(dry_report.memories_added, 1);
        assert!(hippo_path.exists());
        assert_eq!(
            std::fs::read_to_string(&hippo_path).expect("read hippo cache"),
            "{\"stale\":true}"
        );

        // Committing mutated/added memories invalidates the cached dual graph.
        let commit_report = import_sync_bundle(&dst, &bundle, false, None).expect("commit import");
        assert!(!commit_report.dry_run);
        assert_eq!(commit_report.memories_added, 1);
        assert!(!hippo_path.exists());

        // Re-importing with no memory mutations leaves an existing dual graph untouched.
        std::fs::write(&hippo_path, "{\"fresh\":true}").expect("re-seed hippo cache");
        let noop_report = import_sync_bundle(&dst, &bundle, false, None).expect("noop import");
        assert_eq!(noop_report.memories_added, 0);
        assert_eq!(noop_report.memories_updated_lww, 0);
        assert!(hippo_path.exists());
        assert_eq!(
            std::fs::read_to_string(&hippo_path).expect("read fresh hippo cache"),
            "{\"fresh\":true}"
        );
    }
}
