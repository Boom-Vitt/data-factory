//! Phase 74: Merkle-Tree Anti-Entropy Delta Sync & CRDT Merge Engine.
//!
//! Provides a pure-Rust, content-addressed, scope-isolated anti-entropy synchronization
//! engine combining:
//! - **Deterministic Radix-Bit SHA-256 Merkle Trees** (`MerkleTree`, `MerkleNode`,
//!   `build_merkle_tree_scoped`) with secret redaction applied prior to leaf hashing and
//!   domain-separated SHA-256 digests (`0x00` for leaves, `0x01 || split_bit` for internal
//!   nodes).
//! - **`O(log N)` Subtree Divergence Detection** (`diff_merkle_trees`) capable of localizing
//!   single-record mutations, insertions, and deletions (`only_local`, `only_remote`,
//!   `diverged_both`) without transferring unchanged records.
//! - **Cryptographic Inclusion Proofs** (`generate_merkle_proof`, `verify_merkle_proof`)
//!   verified in constant time, rejecting tampered payloads, metadata, paths, or roots.
//! - **Deterministic CRDT Merge Engine** (`crdt_merge_records`) implementing a
//!   commutative, associative, idempotent join-semilattice: LWW-Element-Set ordered by
//!   `(lamport_clock, tombstone_bias, updated_at, replica_id, payload_sha256, scope, payload)`,
//!   OR-Set tag union (`BTreeSet<String>`), tombstone precedence preventing zombie
//!   resurrection, fail-closed guest scope isolation via [`crate::brain::tokens::narrow_scopes`],
//!   and bilingual English + Thai diagnostics.

use crate::brain::tokens::{constant_time_eq, narrow_scopes};
use crate::brain::types::MemoryItem;
use crate::redact::redact_secrets;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// Wire/hash format version for Phase 74 Merkle sync trees.
pub const MERKLE_SYNC_FORMAT_VERSION: u32 = 1;
/// Hard DoS bound on records processed in a single Merkle tree or CRDT merge call.
pub const MAX_MERKLE_SYNC_RECORDS: usize = 100_000;
const DEFAULT_SCOPE: &str = "default";
const LEAF_DOMAIN_BYTE: u8 = 0x00;
const INTERNAL_DOMAIN_BYTE: u8 = 0x01;
const EMPTY_TREE_DOMAIN: &[u8] = b"panyaforge:merkle:v1:empty";
const KEY_HASH_DOMAIN: &[u8] = b"panyaforge:merkle:v1:key:";
const KEY_BITS: u16 = 256;

/// Canonical replicated record synchronized across PanyaForge brain replicas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncRecord {
    pub id: String,
    pub scope: String,
    pub payload: String,
    pub lamport_clock: u64,
    pub replica_id: String,
    pub updated_at: String,
    #[serde(default)]
    pub tombstone: bool,
    #[serde(default)]
    pub tags: BTreeSet<String>,
}

/// Convert a persisted Second Brain [`MemoryItem`] into a [`SyncRecord`] suitable for
/// Merkle anti-entropy and CRDT merging.
pub fn sync_record_from_memory(
    mem: &MemoryItem,
    lamport_clock: u64,
    replica_id: &str,
    tombstone: bool,
) -> SyncRecord {
    let payload = if mem.title.trim().is_empty() {
        mem.content.clone()
    } else {
        format!("{}\n{}", mem.title.trim(), mem.content)
    };
    let updated_at = if mem.updated_at.trim().is_empty() {
        mem.created_at.clone()
    } else {
        mem.updated_at.clone()
    };
    SyncRecord {
        id: mem.id.trim().to_string(),
        scope: normalize_scope(&mem.namespace),
        payload,
        lamport_clock,
        replica_id: replica_id.trim().to_string(),
        updated_at,
        tombstone,
        tags: mem.tags.iter().cloned().collect(),
    }
}

/// Node in a deterministic, key-hash-partitioned binary SHA-256 Merkle radix tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MerkleNode {
    /// Content-addressed leaf node representing one sanitized [`SyncRecord`].
    Leaf {
        id: String,
        scope: String,
        /// SHA-256 hex digest of the record ID used for balanced radix partitioning.
        key_hash: String,
        /// Domain-separated SHA-256 hex digest of the redacted canonical record.
        leaf_hash: String,
    },
    /// Internal radix node splitting its subtree on `split_bit` (`0..256`) of `key_hash`.
    Internal {
        split_bit: u16,
        /// Key hash of the deterministic representative leaf (all keys in this subtree share
        /// bits `0..split_bit` with `sample_key_hash`).
        sample_key_hash: String,
        /// `SHA-256(0x01 || split_bit_be || left_hash || right_hash)`.
        hash: String,
        leaf_count: usize,
        left: Box<MerkleNode>,
        right: Box<MerkleNode>,
    },
}

impl MerkleNode {
    /// Returns the SHA-256 hex digest representing this node.
    pub fn hash(&self) -> &str {
        match self {
            Self::Leaf { leaf_hash, .. } => leaf_hash,
            Self::Internal { hash, .. } => hash,
        }
    }

    /// Returns the number of leaf records contained under this node.
    pub fn leaf_count(&self) -> usize {
        match self {
            Self::Leaf { .. } => 1,
            Self::Internal { leaf_count, .. } => *leaf_count,
        }
    }

    fn sample_key_hash(&self) -> &str {
        match self {
            Self::Leaf { key_hash, .. } => key_hash,
            Self::Internal {
                sample_key_hash, ..
            } => sample_key_hash,
        }
    }

    fn prefix_len(&self) -> u16 {
        match self {
            Self::Leaf { .. } => KEY_BITS,
            Self::Internal { split_bit, .. } => *split_bit,
        }
    }
}

/// Content-addressed, scope-isolated Merkle tree snapshot over a set of [`SyncRecord`]s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleTree {
    pub format_version: u32,
    pub root_hash: String,
    pub leaf_count: usize,
    pub scopes_included: BTreeSet<String>,
    pub excluded_out_of_scope: usize,
    pub secrets_redacted: usize,
    pub root: Option<MerkleNode>,
}

/// Result of `O(log N)` anti-entropy comparison between a local and remote [`MerkleTree`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleDiffReport {
    pub local_root_hash: String,
    pub remote_root_hash: String,
    pub in_sync: bool,
    pub only_local: Vec<String>,
    pub only_remote: Vec<String>,
    pub diverged_both: Vec<String>,
    pub nodes_visited: usize,
    pub subtrees_pruned: usize,
    pub summary_en: String,
    pub summary_th: String,
}

/// Single sibling step along a bottom-up cryptographic Merkle inclusion proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProofStep {
    pub split_bit: u16,
    pub sibling_hash: String,
    /// `true` when `sibling_hash` is the left child and the proved path is the right child.
    pub sibling_is_left: bool,
}

/// Cryptographic inclusion proof binding a single [`SyncRecord`] to a Merkle root hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub record_id: String,
    pub key_hash: String,
    pub leaf_hash: String,
    pub root_hash: String,
    pub steps: Vec<MerkleProofStep>,
}

/// Per-record CRDT merge classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MergeOutcome {
    KeptLocal,
    TookRemote,
    Identical,
    MergedTagsOnly,
    AddedFromLocal,
    AddedFromRemote,
    TombstonePreserved,
}

/// Deterministic audit entry describing how a record ID was resolved during CRDT merge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeDecision {
    pub id: String,
    pub scope: String,
    pub outcome: MergeOutcome,
    pub winning_clock: u64,
    pub winning_replica: String,
    pub tombstone: bool,
    pub tag_count: usize,
}

/// Complete output of [`crdt_merge_records`] including merged state, root hash, scope audit,
/// and bilingual EN+TH summaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrdtMergeReport {
    pub merged_records: Vec<SyncRecord>,
    pub merged_root_hash: String,
    pub total_merged: usize,
    pub local_kept: usize,
    pub remote_won: usize,
    pub identical: usize,
    pub added_from_local: usize,
    pub added_from_remote: usize,
    pub tombstones_active: usize,
    pub tombstones_prevented_resurrection: usize,
    pub rejected_out_of_scope_count: usize,
    pub rejected_out_of_scope_ids: Vec<String>,
    pub secrets_redacted: usize,
    pub decisions: Vec<MergeDecision>,
    pub summary_en: String,
    pub summary_th: String,
}

#[derive(Serialize)]
struct CanonicalLeafPayload<'a> {
    id: &'a str,
    scope: &'a str,
    payload: &'a str,
    lamport_clock: u64,
    replica_id: &'a str,
    updated_at: &'a str,
    tombstone: bool,
    tags: &'a BTreeSet<String>,
}

struct PreparedLeaf {
    id: String,
    scope: String,
    key_hash: String,
    leaf_hash: String,
}

/// Check whether `scope` is permitted under `allowed_scopes` using fail-closed rules
/// backed by [`crate::brain::tokens::narrow_scopes`].
///
/// - Rejects control, NUL, zero-width, BiDi, wildcard (`*`, `?`), and path-traversal scopes.
/// - When `allowed_scopes` is `Some(&[])`, fails closed (`false`).
/// - When `allowed_scopes` is `Some(allowlist)`, accepts only scopes matching `allowlist`
///   ASCII case-insensitively.
/// - When `allowed_scopes` is `None`, accepts any structurally valid scope (normalizing an
///   empty/whitespace scope to `"default"`).
pub fn scope_allows(scope: &str, allowed_scopes: Option<&[String]>) -> bool {
    if scope.chars().any(is_disallowed_control_char) {
        return false;
    }
    let effective = normalize_scope(scope);
    narrow_scopes(Some(&effective), allowed_scopes).is_ok()
}

/// Compute the deterministic, secret-redacted SHA-256 leaf digest for a [`SyncRecord`].
pub fn compute_record_leaf_hash(record: &SyncRecord) -> Result<String> {
    let (sanitized, _) = sanitize_record(record)?;
    compute_leaf_hash_sanitized(&sanitized)
}

/// Build a deterministic, content-addressed, scope-isolated SHA-256 [`MerkleTree`] over
/// `records`.
///
/// - Fails closed immediately if `allowed_scopes` is `Some(scopes)` with an empty or invalid
///   scope allowlist (delegating to [`narrow_scopes`]).
/// - Excludes any record whose scope is disallowed by [`scope_allows`] and records the count
///   in [`MerkleTree::excluded_out_of_scope`].
/// - Applies [`redact_secrets`] to every record before leaf hashing so plaintext credentials
///   never enter the content-addressed digest.
/// - Deduplicates duplicate record IDs deterministically via the CRDT join operator so the
///   resulting tree is completely invariant to input ordering.
pub fn build_merkle_tree_scoped(
    records: &[SyncRecord],
    allowed_scopes: Option<&[String]>,
) -> Result<MerkleTree> {
    if records.len() > MAX_MERKLE_SYNC_RECORDS {
        bail!(
            "merkle sync record count {} exceeds maximum allowed limit of {MAX_MERKLE_SYNC_RECORDS}",
            records.len()
        );
    }

    if let Some(scopes) = allowed_scopes {
        narrow_scopes(None, Some(scopes))?;
    }

    let mut by_id: BTreeMap<String, SyncRecord> = BTreeMap::new();
    let mut excluded_out_of_scope = 0usize;
    let mut secrets_redacted = 0usize;

    for raw in records {
        validate_record_id(&raw.id)?;
        if !scope_allows(&raw.scope, allowed_scopes) {
            excluded_out_of_scope += 1;
            continue;
        }
        let (sanitized, redacted_n) = sanitize_record(raw)?;
        secrets_redacted += redacted_n;

        match by_id.get(&sanitized.id) {
            Some(existing) => {
                let (merged, _) = merge_two_records(existing, &sanitized);
                by_id.insert(merged.id.clone(), merged);
            }
            None => {
                by_id.insert(sanitized.id.clone(), sanitized);
            }
        }
    }

    let mut scopes_included = BTreeSet::new();
    let mut leaves = Vec::with_capacity(by_id.len());
    for record in by_id.values() {
        scopes_included.insert(record.scope.clone());
        let key_hash = compute_key_hash(&record.id);
        let leaf_hash = compute_leaf_hash_sanitized(record)?;
        leaves.push(PreparedLeaf {
            id: record.id.clone(),
            scope: record.scope.clone(),
            key_hash,
            leaf_hash,
        });
    }

    // Sort deterministically by (key_hash, id) before building radix tree.
    leaves.sort_by(|a, b| a.key_hash.cmp(&b.key_hash).then_with(|| a.id.cmp(&b.id)));

    let leaf_count = leaves.len();
    let root = build_radix_node(&mut leaves, 0);
    let root_hash = match &root {
        Some(node) => node.hash().to_string(),
        None => empty_tree_root_hash(),
    };

    Ok(MerkleTree {
        format_version: MERKLE_SYNC_FORMAT_VERSION,
        root_hash,
        leaf_count,
        scopes_included,
        excluded_out_of_scope,
        secrets_redacted,
        root,
    })
}

/// Compare two [`MerkleTree`] snapshots in `O(D * log N)` time (where `D` is the number of
/// differing records), pruning identical subtrees without descending into unchanged records.
///
/// Returns exact, deterministically sorted sets of `only_local`, `only_remote`, and
/// `diverged_both` record IDs along with traversal counters and bilingual EN+TH summaries.
pub fn diff_merkle_trees(local: &MerkleTree, remote: &MerkleTree) -> MerkleDiffReport {
    let mut only_local_set = BTreeSet::new();
    let mut only_remote_set = BTreeSet::new();
    let mut diverged_set = BTreeSet::new();
    let mut nodes_visited = 0usize;
    let mut subtrees_pruned = 0usize;

    match (&local.root, &remote.root) {
        (None, None) => {
            nodes_visited = 1;
        }
        (Some(l), None) => {
            collect_leaf_ids(l, &mut only_local_set, &mut nodes_visited);
        }
        (None, Some(r)) => {
            collect_leaf_ids(r, &mut only_remote_set, &mut nodes_visited);
        }
        (Some(l), Some(r)) => {
            diff_nodes(
                l,
                r,
                &mut only_local_set,
                &mut only_remote_set,
                &mut diverged_set,
                &mut nodes_visited,
                &mut subtrees_pruned,
            );
        }
    }

    let only_local: Vec<String> = only_local_set.into_iter().collect();
    let only_remote: Vec<String> = only_remote_set.into_iter().collect();
    let diverged_both: Vec<String> = diverged_set.into_iter().collect();
    let in_sync = only_local.is_empty() && only_remote.is_empty() && diverged_both.is_empty();

    let summary_en = if in_sync {
        format!(
            "Merkle trees are in sync (root {}, {} pruned subtree(s), {} node(s) visited).",
            short_hash(&local.root_hash),
            subtrees_pruned,
            nodes_visited
        )
    } else {
        format!(
            "Merkle diff detected {} only-local, {} only-remote, and {} diverged record(s) (visited {} node(s), pruned {} identical subtree(s)).",
            only_local.len(),
            only_remote.len(),
            diverged_both.len(),
            nodes_visited,
            subtrees_pruned
        )
    };

    let summary_th = if in_sync {
        format!(
            "ต้นไม้ Merkle ตรงกันสมบูรณ์ (ราก {}, ข้ามกิ่งย่อยที่เหมือนกัน {} กิ่ง, ตรวจ {} โหนด)",
            short_hash(&local.root_hash),
            subtrees_pruned,
            nodes_visited
        )
    } else {
        format!(
            "พบความต่างของ Merkle: เฉพาะฝั่งเครื่องนี้ {} รายการ, เฉพาะฝั่งปลายทาง {} รายการ, ข้อมูลต่างกันทั้งสองฝั่ง {} รายการ (ตรวจ {} โหนด, ข้ามกิ่งย่อยที่ตรงกัน {} กิ่ง)",
            only_local.len(),
            only_remote.len(),
            diverged_both.len(),
            nodes_visited,
            subtrees_pruned
        )
    };

    MerkleDiffReport {
        local_root_hash: local.root_hash.clone(),
        remote_root_hash: remote.root_hash.clone(),
        in_sync,
        only_local,
        only_remote,
        diverged_both,
        nodes_visited,
        subtrees_pruned,
        summary_en,
        summary_th,
    }
}

/// Generate a bottom-up `O(log N)` cryptographic inclusion proof for `record_id` in `tree`.
pub fn generate_merkle_proof(tree: &MerkleTree, record_id: &str) -> Result<MerkleProof> {
    let trimmed_id = validate_record_id(record_id)?;
    let root = tree
        .root
        .as_ref()
        .ok_or_else(|| anyhow!("cannot generate Merkle proof: tree is empty"))?;

    let target_key_hash = compute_key_hash(&trimmed_id);
    let mut top_down_steps = Vec::new();
    let mut current = root;

    loop {
        match current {
            MerkleNode::Leaf {
                id,
                key_hash,
                leaf_hash,
                ..
            } => {
                if id != &trimmed_id {
                    bail!("record id {trimmed_id:?} not found in Merkle tree");
                }
                top_down_steps.reverse();
                return Ok(MerkleProof {
                    record_id: id.clone(),
                    key_hash: key_hash.clone(),
                    leaf_hash: leaf_hash.clone(),
                    root_hash: tree.root_hash.clone(),
                    steps: top_down_steps,
                });
            }
            MerkleNode::Internal {
                split_bit,
                left,
                right,
                ..
            } => {
                let bit = get_hex_bit(&target_key_hash, *split_bit);
                if bit == 0 {
                    top_down_steps.push(MerkleProofStep {
                        split_bit: *split_bit,
                        sibling_hash: right.hash().to_string(),
                        sibling_is_left: false,
                    });
                    current = left;
                } else {
                    top_down_steps.push(MerkleProofStep {
                        split_bit: *split_bit,
                        sibling_hash: left.hash().to_string(),
                        sibling_is_left: true,
                    });
                    current = right;
                }
            }
        }
    }
}

/// Cryptographically verify a [`MerkleProof`] for `record` against `expected_root`.
///
/// Applies secret redaction identically to [`build_merkle_tree_scoped`], verifies the leaf
/// digest, enforces strictly decreasing valid radix `split_bit` indices consistent with the
/// record's `key_hash`, recomputes the root digest, and compares against both `proof.root_hash`
/// and `expected_root` in constant time.
pub fn verify_merkle_proof(
    record: &SyncRecord,
    proof: &MerkleProof,
    expected_root: &str,
) -> bool {
    if !is_valid_sha256_hex(expected_root)
        || !is_valid_sha256_hex(&proof.root_hash)
        || !is_valid_sha256_hex(&proof.leaf_hash)
        || !is_valid_sha256_hex(&proof.key_hash)
    {
        return false;
    }

    let Ok((sanitized, _)) = sanitize_record(record) else {
        return false;
    };
    if sanitized.id != proof.record_id {
        return false;
    }

    let computed_key_hash = compute_key_hash(&sanitized.id);
    if !constant_time_eq(computed_key_hash.as_bytes(), proof.key_hash.as_bytes()) {
        return false;
    }

    let Ok(computed_leaf_hash) = compute_leaf_hash_sanitized(&sanitized) else {
        return false;
    };
    if !constant_time_eq(computed_leaf_hash.as_bytes(), proof.leaf_hash.as_bytes()) {
        return false;
    }

    let mut current_hash = computed_leaf_hash;
    let mut prev_split_bit = KEY_BITS;

    for step in &proof.steps {
        if step.split_bit >= prev_split_bit || !is_valid_sha256_hex(&step.sibling_hash) {
            return false;
        }
        let expected_bit = u8::from(step.sibling_is_left);
        if get_hex_bit(&computed_key_hash, step.split_bit) != expected_bit {
            return false;
        }
        current_hash = if step.sibling_is_left {
            hash_internal_node(step.split_bit, &step.sibling_hash, &current_hash)
        } else {
            hash_internal_node(step.split_bit, &current_hash, &step.sibling_hash)
        };
        prev_split_bit = step.split_bit;
    }

    constant_time_eq(current_hash.as_bytes(), proof.root_hash.as_bytes())
        && constant_time_eq(current_hash.as_bytes(), expected_root.as_bytes())
}

/// Extract only the sanitized, scope-authorized records whose IDs appear in `requested_ids`
/// (e.g. from [`MerkleDiffReport::only_local`] or [`MerkleDiffReport::diverged_both`]),
/// sorted deterministically by `id`.
pub fn extract_delta_records(
    records: &[SyncRecord],
    requested_ids: &[String],
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<SyncRecord>> {
    if records.len() > MAX_MERKLE_SYNC_RECORDS {
        bail!(
            "merkle sync record count {} exceeds maximum allowed limit of {MAX_MERKLE_SYNC_RECORDS}",
            records.len()
        );
    }
    if let Some(scopes) = allowed_scopes {
        narrow_scopes(None, Some(scopes))?;
    }

    let wanted: BTreeSet<String> = requested_ids
        .iter()
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
        .collect();

    let mut delta_by_id: BTreeMap<String, SyncRecord> = BTreeMap::new();
    for raw in records {
        let id = validate_record_id(&raw.id)?;
        if !wanted.contains(&id) {
            continue;
        }
        if !scope_allows(&raw.scope, allowed_scopes) {
            continue;
        }
        let (sanitized, _) = sanitize_record(raw)?;
        match delta_by_id.get(&sanitized.id) {
            Some(existing) => {
                let (merged, _) = merge_two_records(existing, &sanitized);
                delta_by_id.insert(merged.id.clone(), merged);
            }
            None => {
                delta_by_id.insert(sanitized.id.clone(), sanitized);
            }
        }
    }

    Ok(delta_by_id.into_values().collect())
}

/// Deterministically merge `local` and `remote` record slices using a commutative,
/// associative, idempotent CRDT join-semilattice with fail-closed scope isolation and
/// secret redaction.
///
/// Merge semantics per record ID:
/// - **Total-order LWW-Element-Set** ordered by:
///   `(lamport_clock, tombstone, updated_at_utc_nanos, updated_at_raw, replica_id, payload_sha256, scope, payload)`.
/// - **Tombstone precedence**: on equal or higher `lamport_clock`, `tombstone = true` wins
///   over `tombstone = false` and stays persisted as a tombstone, preventing stale replicas
///   from resurrecting deleted records.
/// - **OR-Set tag union**: tags from both sides are merged via `BTreeSet` union without
///   affecting the LWW version ordering key.
/// - **Fail-closed scope isolation**: fails immediately if `allowed_scopes` is `Some(&[])`
///   or invalid; records outside `allowed_scopes` are excluded and reported in
///   `rejected_out_of_scope_ids`.
pub fn crdt_merge_records(
    local: &[SyncRecord],
    remote: &[SyncRecord],
    allowed_scopes: Option<&[String]>,
) -> Result<CrdtMergeReport> {
    if local.len().saturating_add(remote.len()) > MAX_MERKLE_SYNC_RECORDS {
        bail!(
            "combined CRDT merge record count {} exceeds maximum allowed limit of {MAX_MERKLE_SYNC_RECORDS}",
            local.len().saturating_add(remote.len())
        );
    }

    if let Some(scopes) = allowed_scopes {
        narrow_scopes(None, Some(scopes))?;
    }

    let mut rejected_ids_set = BTreeSet::new();
    let mut rejected_out_of_scope_count = 0usize;
    let mut secrets_redacted = 0usize;
    let mut tombstones_prevented_resurrection = 0usize;

    let mut local_map: BTreeMap<String, SyncRecord> = BTreeMap::new();
    for raw in local {
        let id = validate_record_id(&raw.id)?;
        if !scope_allows(&raw.scope, allowed_scopes) {
            rejected_out_of_scope_count += 1;
            rejected_ids_set.insert(id);
            continue;
        }
        let (sanitized, redacted_n) = sanitize_record(raw)?;
        secrets_redacted += redacted_n;
        match local_map.get(&sanitized.id) {
            Some(existing) => {
                let (merged, prevented) = merge_two_records(existing, &sanitized);
                if prevented {
                    tombstones_prevented_resurrection += 1;
                }
                local_map.insert(merged.id.clone(), merged);
            }
            None => {
                local_map.insert(sanitized.id.clone(), sanitized);
            }
        }
    }

    let mut remote_map: BTreeMap<String, SyncRecord> = BTreeMap::new();
    for raw in remote {
        let id = validate_record_id(&raw.id)?;
        if !scope_allows(&raw.scope, allowed_scopes) {
            rejected_out_of_scope_count += 1;
            rejected_ids_set.insert(id);
            continue;
        }
        let (sanitized, redacted_n) = sanitize_record(raw)?;
        secrets_redacted += redacted_n;
        match remote_map.get(&sanitized.id) {
            Some(existing) => {
                let (merged, prevented) = merge_two_records(existing, &sanitized);
                if prevented {
                    tombstones_prevented_resurrection += 1;
                }
                remote_map.insert(merged.id.clone(), merged);
            }
            None => {
                remote_map.insert(sanitized.id.clone(), sanitized);
            }
        }
    }

    let all_ids: BTreeSet<String> = local_map
        .keys()
        .chain(remote_map.keys())
        .cloned()
        .collect();

    let mut merged_records = Vec::with_capacity(all_ids.len());
    let mut decisions = Vec::with_capacity(all_ids.len());
    let mut local_kept = 0usize;
    let mut remote_won = 0usize;
    let mut identical = 0usize;
    let mut added_from_local = 0usize;
    let mut added_from_remote = 0usize;
    let mut tombstones_active = 0usize;

    for id in all_ids {
        match (local_map.get(&id), remote_map.get(&id)) {
            (Some(l), None) => {
                added_from_local += 1;
                if l.tombstone {
                    tombstones_active += 1;
                }
                decisions.push(MergeDecision {
                    id: l.id.clone(),
                    scope: l.scope.clone(),
                    outcome: MergeOutcome::AddedFromLocal,
                    winning_clock: l.lamport_clock,
                    winning_replica: l.replica_id.clone(),
                    tombstone: l.tombstone,
                    tag_count: l.tags.len(),
                });
                merged_records.push(l.clone());
            }
            (None, Some(r)) => {
                added_from_remote += 1;
                if r.tombstone {
                    tombstones_active += 1;
                }
                decisions.push(MergeDecision {
                    id: r.id.clone(),
                    scope: r.scope.clone(),
                    outcome: MergeOutcome::AddedFromRemote,
                    winning_clock: r.lamport_clock,
                    winning_replica: r.replica_id.clone(),
                    tombstone: r.tombstone,
                    tag_count: r.tags.len(),
                });
                merged_records.push(r.clone());
            }
            (Some(l), Some(r)) => {
                let (merged, prevented) = merge_two_records(l, r);
                if prevented {
                    tombstones_prevented_resurrection += 1;
                }
                if merged.tombstone {
                    tombstones_active += 1;
                }

                let outcome = if l == r {
                    identical += 1;
                    MergeOutcome::Identical
                } else if prevented {
                    match compare_record_versions(l, r) {
                        Ordering::Less => remote_won += 1,
                        Ordering::Greater | Ordering::Equal => local_kept += 1,
                    }
                    MergeOutcome::TombstonePreserved
                } else {
                    match compare_record_versions(l, r) {
                        Ordering::Greater => {
                            local_kept += 1;
                            MergeOutcome::KeptLocal
                        }
                        Ordering::Less => {
                            remote_won += 1;
                            MergeOutcome::TookRemote
                        }
                        Ordering::Equal => {
                            local_kept += 1;
                            MergeOutcome::MergedTagsOnly
                        }
                    }
                };

                decisions.push(MergeDecision {
                    id: merged.id.clone(),
                    scope: merged.scope.clone(),
                    outcome,
                    winning_clock: merged.lamport_clock,
                    winning_replica: merged.replica_id.clone(),
                    tombstone: merged.tombstone,
                    tag_count: merged.tags.len(),
                });
                merged_records.push(merged);
            }
            (None, None) => {}
        }
    }

    let merged_tree = build_merkle_tree_scoped(&merged_records, allowed_scopes)?;
    let total_merged = merged_records.len();
    let rejected_out_of_scope_ids: Vec<String> = rejected_ids_set.into_iter().collect();

    let summary_en = format!(
        "CRDT merge converged to {} record(s) (root {}): {} kept-local, {} remote-won, {} identical, {} added-local, {} added-remote, {} active tombstone(s), {} zombie resurrection(s) prevented, {} out-of-scope rejected, {} secret(s) redacted.",
        total_merged,
        short_hash(&merged_tree.root_hash),
        local_kept,
        remote_won,
        identical,
        added_from_local,
        added_from_remote,
        tombstones_active,
        tombstones_prevented_resurrection,
        rejected_out_of_scope_count,
        secrets_redacted
    );

    let summary_th = format!(
        "ผสานข้อมูล CRDT สำเร็จทั้งหมด {} รายการ (ราก {}): คงฝั่งเครื่องนี้ {}, ฝั่งปลายทางชนะ {}, เหมือนกัน {}, เพิ่มจากฝั่งนี้ {}, เพิ่มจากปลายทาง {}, tombstone ที่ใช้งาน {}, ป้องกันการฟื้นคืนชีพ {}, ปฏิเสธนอกขอบเขต {}, ปกปิดความลับ {} จุด",
        total_merged,
        short_hash(&merged_tree.root_hash),
        local_kept,
        remote_won,
        identical,
        added_from_local,
        added_from_remote,
        tombstones_active,
        tombstones_prevented_resurrection,
        rejected_out_of_scope_count,
        secrets_redacted
    );

    Ok(CrdtMergeReport {
        merged_records,
        merged_root_hash: merged_tree.root_hash,
        total_merged,
        local_kept,
        remote_won,
        identical,
        added_from_local,
        added_from_remote,
        tombstones_active,
        tombstones_prevented_resurrection,
        rejected_out_of_scope_count,
        rejected_out_of_scope_ids,
        secrets_redacted,
        decisions,
        summary_en,
        summary_th,
    })
}

/// Deterministic join-semilattice operator for two sanitized [`SyncRecord`]s sharing an ID.
///
/// Returns `(merged_record, tombstone_prevented_resurrection)`.
fn merge_two_records(a: &SyncRecord, b: &SyncRecord) -> (SyncRecord, bool) {
    let winner = match compare_record_versions(a, b) {
        Ordering::Greater | Ordering::Equal => a,
        Ordering::Less => b,
    };
    let mut merged = winner.clone();
    // OR-Set union for tags (commutative, associative, idempotent; independent of winner key).
    for tag in &a.tags {
        merged.tags.insert(tag.clone());
    }
    for tag in &b.tags {
        merged.tags.insert(tag.clone());
    }

    let prevented_resurrection = (a.tombstone != b.tombstone) && merged.tombstone;
    (merged, prevented_resurrection)
}

/// Strict total order on record versions (excluding OR-Set `tags`).
///
/// Priority:
/// 1. `lamport_clock` (higher wins)
/// 2. `tombstone` (`true > false` on equal clock — delete-biased LWW-Element-Set)
/// 3. `updated_at` parsed UTC nanoseconds (newer wins; valid RFC3339 beats unparseable)
/// 4. `updated_at` raw string tie-breaker
/// 5. `replica_id` lexicographic tie-breaker
/// 6. `payload_sha256` lexicographic tie-breaker
/// 7. `scope` and `payload` final total-order tie-breakers
fn compare_record_versions(a: &SyncRecord, b: &SyncRecord) -> Ordering {
    a.lamport_clock
        .cmp(&b.lamport_clock)
        .then_with(|| a.tombstone.cmp(&b.tombstone))
        .then_with(|| {
            parse_timestamp_nanos(&a.updated_at).cmp(&parse_timestamp_nanos(&b.updated_at))
        })
        .then_with(|| a.updated_at.cmp(&b.updated_at))
        .then_with(|| a.replica_id.cmp(&b.replica_id))
        .then_with(|| sha256_hex(&a.payload).cmp(&sha256_hex(&b.payload)))
        .then_with(|| a.scope.cmp(&b.scope))
        .then_with(|| a.payload.cmp(&b.payload))
}

fn build_radix_node(leaves: &mut [PreparedLeaf], start_bit: u16) -> Option<MerkleNode> {
    if leaves.is_empty() {
        return None;
    }
    if leaves.len() == 1 {
        let leaf = &leaves[0];
        return Some(MerkleNode::Leaf {
            id: leaf.id.clone(),
            scope: leaf.scope.clone(),
            key_hash: leaf.key_hash.clone(),
            leaf_hash: leaf.leaf_hash.clone(),
        });
    }

    // Because `leaves` is sorted by `key_hash`, the first bit where the first and last
    // elements differ is the exact smallest bit >= `start_bit` that splits this slice into
    // two non-empty partitions (0-bit prefix vs 1-bit suffix).
    let first_hash = &leaves[0].key_hash;
    let last_hash = &leaves[leaves.len() - 1].key_hash;
    let Some(split_bit) = first_differing_hex_bit(first_hash, last_hash, start_bit) else {
        // Fallback only possible on a 256-bit SHA-256 collision; still deterministic.
        let leaf = &leaves[0];
        return Some(MerkleNode::Leaf {
            id: leaf.id.clone(),
            scope: leaf.scope.clone(),
            key_hash: leaf.key_hash.clone(),
            leaf_hash: leaf.leaf_hash.clone(),
        });
    };

    let split_idx = leaves.partition_point(|leaf| get_hex_bit(&leaf.key_hash, split_bit) == 0);
    let (left_slice, right_slice) = leaves.split_at_mut(split_idx);

    let left_node = build_radix_node(left_slice, split_bit.saturating_add(1))?;
    let right_node = build_radix_node(right_slice, split_bit.saturating_add(1))?;

    let hash = hash_internal_node(split_bit, left_node.hash(), right_node.hash());
    let leaf_count = left_node.leaf_count().saturating_add(right_node.leaf_count());
    let sample_key_hash = left_node.sample_key_hash().to_string();

    Some(MerkleNode::Internal {
        split_bit,
        sample_key_hash,
        hash,
        leaf_count,
        left: Box::new(left_node),
        right: Box::new(right_node),
    })
}

fn diff_nodes(
    local: &MerkleNode,
    remote: &MerkleNode,
    only_local: &mut BTreeSet<String>,
    only_remote: &mut BTreeSet<String>,
    diverged: &mut BTreeSet<String>,
    nodes_visited: &mut usize,
    subtrees_pruned: &mut usize,
) {
    *nodes_visited += 1;

    if constant_time_eq(local.hash().as_bytes(), remote.hash().as_bytes()) {
        *subtrees_pruned += 1;
        return;
    }

    let local_len = local.prefix_len();
    let remote_len = remote.prefix_len();
    let min_len = local_len.min(remote_len);

    if let Some(diff_bit) =
        first_differing_hex_bit(local.sample_key_hash(), remote.sample_key_hash(), 0)
    {
        if diff_bit < min_len {
            // Subtrees are strictly disjoint on a shared prefix bit.
            collect_leaf_ids(local, only_local, nodes_visited);
            collect_leaf_ids(remote, only_remote, nodes_visited);
            return;
        }
    }

    match (local_len.cmp(&remote_len), local, remote) {
        (Ordering::Equal, MerkleNode::Leaf { id: lid, .. }, MerkleNode::Leaf { id: rid, .. }) => {
            if lid == rid {
                diverged.insert(lid.clone());
            } else {
                only_local.insert(lid.clone());
                only_remote.insert(rid.clone());
            }
        }
        (
            Ordering::Equal,
            MerkleNode::Internal {
                left: ll,
                right: lr,
                ..
            },
            MerkleNode::Internal {
                left: rl,
                right: rr,
                ..
            },
        ) => {
            diff_nodes(
                ll,
                rl,
                only_local,
                only_remote,
                diverged,
                nodes_visited,
                subtrees_pruned,
            );
            diff_nodes(
                lr,
                rr,
                only_local,
                only_remote,
                diverged,
                nodes_visited,
                subtrees_pruned,
            );
        }
        (
            Ordering::Less,
            MerkleNode::Internal {
                split_bit,
                left: ll,
                right: lr,
                ..
            },
            r_node,
        ) => {
            if get_hex_bit(r_node.sample_key_hash(), *split_bit) == 0 {
                collect_leaf_ids(lr, only_local, nodes_visited);
                diff_nodes(
                    ll,
                    r_node,
                    only_local,
                    only_remote,
                    diverged,
                    nodes_visited,
                    subtrees_pruned,
                );
            } else {
                collect_leaf_ids(ll, only_local, nodes_visited);
                diff_nodes(
                    lr,
                    r_node,
                    only_local,
                    only_remote,
                    diverged,
                    nodes_visited,
                    subtrees_pruned,
                );
            }
        }
        (
            Ordering::Greater,
            l_node,
            MerkleNode::Internal {
                split_bit,
                left: rl,
                right: rr,
                ..
            },
        ) => {
            if get_hex_bit(l_node.sample_key_hash(), *split_bit) == 0 {
                collect_leaf_ids(rr, only_remote, nodes_visited);
                diff_nodes(
                    l_node,
                    rl,
                    only_local,
                    only_remote,
                    diverged,
                    nodes_visited,
                    subtrees_pruned,
                );
            } else {
                collect_leaf_ids(rl, only_remote, nodes_visited);
                diff_nodes(
                    l_node,
                    rr,
                    only_local,
                    only_remote,
                    diverged,
                    nodes_visited,
                    subtrees_pruned,
                );
            }
        }
        _ => {
            // Unreachable for well-formed trees because `Leaf` has `prefix_len == 256`
            // and `Internal` has `prefix_len < 256`.
            collect_leaf_ids(local, only_local, nodes_visited);
            collect_leaf_ids(remote, only_remote, nodes_visited);
        }
    }
}

fn collect_leaf_ids(node: &MerkleNode, out: &mut BTreeSet<String>, nodes_visited: &mut usize) {
    *nodes_visited += 1;
    match node {
        MerkleNode::Leaf { id, .. } => {
            out.insert(id.clone());
        }
        MerkleNode::Internal { left, right, .. } => {
            collect_leaf_ids(left, out, nodes_visited);
            collect_leaf_ids(right, out, nodes_visited);
        }
    }
}

fn sanitize_record(raw: &SyncRecord) -> Result<(SyncRecord, usize)> {
    let id = validate_record_id(&raw.id)?;
    let scope = normalize_scope(&raw.scope);
    let mut redacted_total = 0usize;

    let (payload, p_count) = redact_secrets(&raw.payload);
    redacted_total += p_count;

    let (replica_raw, r_count) = redact_secrets(raw.replica_id.trim());
    redacted_total += r_count;

    let updated_at = raw.updated_at.trim().to_string();

    let mut tags = BTreeSet::new();
    for tag in &raw.tags {
        let (clean_tag, t_count) = redact_secrets(tag.trim());
        redacted_total += t_count;
        if !clean_tag.is_empty() {
            tags.insert(clean_tag);
        }
    }

    Ok((
        SyncRecord {
            id,
            scope,
            payload,
            lamport_clock: raw.lamport_clock,
            replica_id: replica_raw,
            updated_at,
            tombstone: raw.tombstone,
            tags,
        },
        redacted_total,
    ))
}

fn validate_record_id(raw: &str) -> Result<String> {
    if raw.chars().any(is_disallowed_control_char) {
        bail!("sync record id must not contain NUL, control, zero-width, or BiDi characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("sync record id must not be empty");
    }
    Ok(trimmed.to_string())
}

fn normalize_scope(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        DEFAULT_SCOPE.to_string()
    } else {
        trimmed.to_string()
    }
}

fn is_disallowed_control_char(ch: char) -> bool {
    ch == '\0'
        || ch.is_control()
        || matches!(
            ch,
            '\u{00AD}'
                | '\u{034F}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

fn compute_leaf_hash_sanitized(record: &SyncRecord) -> Result<String> {
    let canonical = CanonicalLeafPayload {
        id: &record.id,
        scope: &record.scope,
        payload: &record.payload,
        lamport_clock: record.lamport_clock,
        replica_id: &record.replica_id,
        updated_at: &record.updated_at,
        tombstone: record.tombstone,
        tags: &record.tags,
    };
    let bytes =
        serde_json::to_vec(&canonical).context("failed to serialize canonical Merkle leaf")?;
    let mut hasher = Sha256::new();
    hasher.update([LEAF_DOMAIN_BYTE]);
    hasher.update(&bytes);
    Ok(hex::encode(hasher.finalize()))
}

fn compute_key_hash(id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(KEY_HASH_DOMAIN);
    hasher.update(id.as_bytes());
    hex::encode(hasher.finalize())
}

fn hash_internal_node(split_bit: u16, left_hash: &str, right_hash: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update([INTERNAL_DOMAIN_BYTE]);
    hasher.update(split_bit.to_be_bytes());
    hasher.update(left_hash.as_bytes());
    hasher.update(b":");
    hasher.update(right_hash.as_bytes());
    hex::encode(hasher.finalize())
}

fn empty_tree_root_hash() -> String {
    let mut hasher = Sha256::new();
    hasher.update(EMPTY_TREE_DOMAIN);
    hex::encode(hasher.finalize())
}

fn sha256_hex(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

fn get_hex_bit(hex_hash: &str, bit: u16) -> u8 {
    let idx = usize::from(bit / 4);
    let Some(&byte) = hex_hash.as_bytes().get(idx) else {
        return 0;
    };
    let shift = 3 - (bit % 4);
    (hex_nibble(byte) >> shift) & 1
}

fn first_differing_hex_bit(a: &str, b: &str, start_bit: u16) -> Option<u16> {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let start_nibble = usize::from(start_bit / 4);
    let len = a_bytes.len().min(b_bytes.len()).min(64);

    for nibble_idx in start_nibble..len {
        let diff = hex_nibble(a_bytes[nibble_idx]) ^ hex_nibble(b_bytes[nibble_idx]);
        if diff == 0 {
            continue;
        }
        let first_sub = if nibble_idx == start_nibble {
            start_bit % 4
        } else {
            0
        };
        for sub in first_sub..4 {
            let shift = 3 - sub;
            if ((diff >> shift) & 1) != 0 {
                return Some((nibble_idx as u16) * 4 + sub);
            }
        }
    }
    None
}

fn parse_timestamp_nanos(raw: &str) -> Option<i128> {
    let dt = DateTime::parse_from_rfc3339(raw.trim())
        .ok()?
        .with_timezone(&Utc);
    Some(i128::from(dt.timestamp()) * 1_000_000_000 + i128::from(dt.timestamp_subsec_nanos()))
}

fn short_hash(hash: &str) -> &str {
    hash.get(..12).unwrap_or(hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_rec(
        id: &str,
        scope: &str,
        payload: &str,
        clock: u64,
        replica: &str,
        updated_at: &str,
        tags: &[&str],
    ) -> SyncRecord {
        SyncRecord {
            id: id.to_string(),
            scope: scope.to_string(),
            payload: payload.to_string(),
            lamport_clock: clock,
            replica_id: replica.to_string(),
            updated_at: updated_at.to_string(),
            tombstone: false,
            tags: tags.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    #[test]
    fn hex_bit_and_first_diff_helpers_are_exact() {
        let a = "0000000000000000000000000000000000000000000000000000000000000000";
        let b = "8000000000000000000000000000000000000000000000000000000000000000";
        let c = "0000000000000000000000000000000000000000000000000000000000000001";

        assert_eq!(get_hex_bit(a, 0), 0);
        assert_eq!(get_hex_bit(b, 0), 1);
        assert_eq!(get_hex_bit(c, 255), 1);
        assert_eq!(first_differing_hex_bit(a, b, 0), Some(0));
        assert_eq!(first_differing_hex_bit(a, c, 0), Some(255));
        assert_eq!(first_differing_hex_bit(a, a, 0), None);
    }

    #[test]
    fn identical_records_in_different_order_produce_identical_root() -> Result<()> {
        let r1 = mk_rec(
            "rec-1",
            "alpha",
            "hello",
            1,
            "node-a",
            "2026-06-01T00:00:00Z",
            &["rust"],
        );
        let r2 = mk_rec(
            "rec-2",
            "alpha",
            "สวัสดี",
            2,
            "node-b",
            "2026-06-01T00:01:00Z",
            &["thai"],
        );
        let r3 = mk_rec(
            "rec-3",
            "alpha",
            "merkle",
            3,
            "node-a",
            "2026-06-01T00:02:00Z",
            &["sync"],
        );

        let t1 = build_merkle_tree_scoped(&[r1.clone(), r2.clone(), r3.clone()], None)?;
        let t2 = build_merkle_tree_scoped(&[r3, r1, r2], None)?;
        assert_eq!(t1.root_hash, t2.root_hash);
        assert_eq!(t1.leaf_count, 3);

        let diff = diff_merkle_trees(&t1, &t2);
        assert!(diff.in_sync);
        assert_eq!(diff.nodes_visited, 1);
        assert_eq!(diff.subtrees_pruned, 1);
        Ok(())
    }

    #[test]
    fn proof_verification_rejects_tampering() -> Result<()> {
        let records: Vec<SyncRecord> = (0..16)
            .map(|i| {
                mk_rec(
                    &format!("rec-{i:03}"),
                    "prod",
                    &format!("payload-{i}"),
                    i as u64 + 1,
                    "node-a",
                    "2026-06-01T00:00:00Z",
                    &["v1"],
                )
            })
            .collect();

        let tree = build_merkle_tree_scoped(&records, None)?;
        let proof = generate_merkle_proof(&tree, "rec-007")?;
        assert!(verify_merkle_proof(&records[7], &proof, &tree.root_hash));

        let mut tampered_payload = records[7].clone();
        tampered_payload.payload = "tampered!".to_string();
        assert!(!verify_merkle_proof(
            &tampered_payload,
            &proof,
            &tree.root_hash
        ));

        let fake_root = "0".repeat(64);
        assert!(!verify_merkle_proof(&records[7], &proof, &fake_root));
        Ok(())
    }

    #[test]
    fn secret_redaction_happens_before_leaf_hashing() -> Result<()> {
        let raw_secret = concat!(
            "config OPENAI=sk-",
            "proj-abcdefghijklmnopqrstuvwxyz123456"
        );
        let r_secret = mk_rec(
            "rec-sec",
            "ops",
            raw_secret,
            1,
            "node-a",
            "2026-06-01T00:00:00Z",
            &[],
        );
        let r_redacted = mk_rec(
            "rec-sec",
            "ops",
            "config OPENAI=[REDACTED]",
            1,
            "node-a",
            "2026-06-01T00:00:00Z",
            &[],
        );

        let t1 = build_merkle_tree_scoped(&[r_secret], None)?;
        let t2 = build_merkle_tree_scoped(&[r_redacted], None)?;
        assert_eq!(t1.secrets_redacted, 1);
        assert_eq!(t2.secrets_redacted, 0);
        assert_eq!(t1.root_hash, t2.root_hash);
        Ok(())
    }

    #[test]
    fn scope_isolation_fails_closed() -> Result<()> {
        assert!(!scope_allows("alpha", Some(&[])));
        assert!(!scope_allows("../escape", None));
        assert!(!scope_allows("alpha*", Some(&["alpha".to_string()])));
        assert!(scope_allows("ALPHA", Some(&["alpha".to_string()])));

        let recs = vec![
            mk_rec("r1", "alpha", "allowed", 1, "n1", "2026-06-01T00:00:00Z", &[]),
            mk_rec(
                "r2",
                "secret-scope",
                "hidden",
                1,
                "n1",
                "2026-06-01T00:00:00Z",
                &[],
            ),
        ];

        assert!(build_merkle_tree_scoped(&recs, Some(&[])).is_err());
        assert!(crdt_merge_records(&recs, &[], Some(&[])).is_err());

        let allowed = vec!["alpha".to_string()];
        let tree = build_merkle_tree_scoped(&recs, Some(&allowed))?;
        assert_eq!(tree.leaf_count, 1);
        assert_eq!(tree.excluded_out_of_scope, 1);
        assert!(generate_merkle_proof(&tree, "r1").is_ok());
        assert!(generate_merkle_proof(&tree, "r2").is_err());
        Ok(())
    }

    #[test]
    fn crdt_tombstone_prevents_resurrection_on_equal_and_older_clock() -> Result<()> {
        let live_eq = mk_rec(
            "rec-1",
            "alpha",
            "live value",
            5,
            "node-z",
            "2026-06-02T00:00:00Z",
            &["live-tag"],
        );
        let mut tomb_eq = mk_rec(
            "rec-1",
            "alpha",
            "",
            5,
            "node-a",
            "2026-06-01T00:00:00Z",
            &["deleted-tag"],
        );
        tomb_eq.tombstone = true;

        let report_ab = crdt_merge_records(
            std::slice::from_ref(&live_eq),
            std::slice::from_ref(&tomb_eq),
            None,
        )?;
        let report_ba = crdt_merge_records(&[tomb_eq], &[live_eq], None)?;

        assert_eq!(report_ab.merged_records, report_ba.merged_records);
        assert_eq!(report_ab.merged_root_hash, report_ba.merged_root_hash);
        assert!(report_ab.merged_records[0].tombstone);
        assert_eq!(report_ab.tombstones_prevented_resurrection, 1);
        assert!(report_ab.merged_records[0].tags.contains("live-tag"));
        assert!(report_ab.merged_records[0].tags.contains("deleted-tag"));
        Ok(())
    }
}
