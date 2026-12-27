//! Atomic, mutex-locked persistence and store orchestration for Phase 45:
//! Hebbian Synaptic Plasticity (`<store>/graph/synaptic_weights.json`).
//!
//! Enforces fail-closed symlink & non-regular file rejection, bounded 16 MiB
//! reads, zero-disk-write read/stats paths, and deadlock-free internal write
//! helpers.

use anyhow::{bail, Context, Result};
use chrono::Utc;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use crate::brain::tokens::narrow_scopes;
use crate::bridge::flywheel::list_retrieval_feedback_scoped;
use crate::config::{atomic_write, StorePaths};
use crate::redact::redact_secrets;

use super::persistence::load_or_build_hippo_dual_graph_with_persist;
use super::plasticity::{
    apply_homeostatic_decay, apply_plasticity_signals, compute_plasticity_stats_scoped,
    extract_feedback_plasticity_signals,
};
use super::plasticity_types::{
    normalize_plasticity_namespace, PlasticityTrainRequest, PlasticityUpdateSummary,
    SynapticPlasticityStats, SynapticWeightStore, MAX_SYNAPTIC_STORE_BYTES,
    SYNAPTIC_WEIGHT_STORE_VERSION,
};

const FEEDBACK_TRAINING_LIMIT: usize = 500;

static SYNAPTIC_WRITE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn synaptic_lock() -> MutexGuard<'static, ()> {
    SYNAPTIC_WRITE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Path to the persisted Hebbian synaptic weight store (`<graph>/synaptic_weights.json`).
pub fn synaptic_weights_path(paths: &StorePaths) -> PathBuf {
    paths.graph.join("synaptic_weights.json")
}

/// Validate `paths.graph` for read-only inspection without creating directories.
/// Returns `Ok(false)` when the directory does not exist, `Ok(true)` when it is a
/// real directory, and `Err` fail-closed on symlinks or non-directory entries.
fn check_graph_dir_readonly(paths: &StorePaths) -> Result<bool> {
    match fs::symlink_metadata(&paths.graph) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to access synaptic weight store in symlink directory {}",
                    paths.graph.display()
                );
            }
            if !meta.is_dir() {
                bail!(
                    "synaptic weight store directory path is not a directory: {}",
                    paths.graph.display()
                );
            }
            Ok(true)
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err).with_context(|| {
            format!(
                "failed to inspect graph directory {}",
                paths.graph.display()
            )
        }),
    }
}

/// Load the persisted Hebbian synaptic weight store from `<graph>/synaptic_weights.json`,
/// if present.
///
/// Strictly read-only (creates zero directories or files). Rejects symlink and
/// non-regular paths fail-closed, enforces [`MAX_SYNAPTIC_STORE_BYTES`] (16 MiB)
/// on both metadata and bounded reads, and returns `Ok(None)` on schema version
/// mismatch so callers recover gracefully.
pub fn load_synaptic_store(paths: &StorePaths) -> Result<Option<SynapticWeightStore>> {
    if !check_graph_dir_readonly(paths)? {
        return Ok(None);
    }

    let path = synaptic_weights_path(paths);
    let sym_meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect synaptic weight store at {}",
                    path.display()
                )
            });
        }
    };
    if sym_meta.file_type().is_symlink() {
        bail!(
            "refusing to read synaptic weight store from symlink path {}",
            path.display()
        );
    }
    if !sym_meta.is_file() {
        bail!(
            "synaptic weight store path is not a regular file: {}",
            path.display()
        );
    }
    if sym_meta.len() > MAX_SYNAPTIC_STORE_BYTES {
        bail!(
            "synaptic weight store {} exceeds maximum size of {} bytes ({} bytes)",
            path.display(),
            MAX_SYNAPTIC_STORE_BYTES,
            sym_meta.len()
        );
    }

    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!("failed to open synaptic weight store at {}", path.display())
            });
        }
    };
    let file_meta = file.metadata().with_context(|| {
        format!(
            "failed to inspect open synaptic weight store at {}",
            path.display()
        )
    })?;
    if !file_meta.is_file() {
        bail!(
            "synaptic weight store path is not a regular file: {}",
            path.display()
        );
    }
    if file_meta.len() > MAX_SYNAPTIC_STORE_BYTES {
        bail!(
            "synaptic weight store {} exceeds maximum size of {} bytes ({} bytes)",
            path.display(),
            MAX_SYNAPTIC_STORE_BYTES,
            file_meta.len()
        );
    }

    let mut bytes = Vec::with_capacity(
        usize::try_from(file_meta.len().min(MAX_SYNAPTIC_STORE_BYTES)).unwrap_or(0),
    );
    file.take(MAX_SYNAPTIC_STORE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read synaptic weight store at {}", path.display()))?;
    if bytes.len() as u64 > MAX_SYNAPTIC_STORE_BYTES {
        bail!(
            "synaptic weight store {} exceeds maximum size of {} bytes",
            path.display(),
            MAX_SYNAPTIC_STORE_BYTES
        );
    }

    let store: SynapticWeightStore = serde_json::from_slice(&bytes).with_context(|| {
        format!(
            "failed to parse synaptic weight store from {}",
            path.display()
        )
    })?;
    if store.version != SYNAPTIC_WEIGHT_STORE_VERSION {
        return Ok(None);
    }

    Ok(Some(store))
}

/// Internal unlocked writer — callers MUST already hold `synaptic_lock()`.
fn save_synaptic_store_unlocked(paths: &StorePaths, store: &SynapticWeightStore) -> Result<()> {
    match fs::symlink_metadata(&paths.graph) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to write synaptic weight store into symlink directory {}",
                    paths.graph.display()
                );
            }
            if !meta.is_dir() {
                bail!(
                    "synaptic weight store directory path is not a directory: {}",
                    paths.graph.display()
                );
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            fs::create_dir_all(&paths.graph).with_context(|| {
                format!(
                    "failed to create graph directory {}",
                    paths.graph.display()
                )
            })?;
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect graph directory {}",
                    paths.graph.display()
                )
            });
        }
    }

    let path = synaptic_weights_path(paths);
    match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to write synaptic weight store to symlink path {}",
                    path.display()
                );
            }
            if !meta.is_file() {
                bail!(
                    "refusing to overwrite non-regular file at {}",
                    path.display()
                );
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect synaptic weight store path {}",
                    path.display()
                )
            });
        }
    }

    let bytes = serde_json::to_vec_pretty(store)
        .context("failed to serialize synaptic weight store")?;
    if bytes.len() as u64 > MAX_SYNAPTIC_STORE_BYTES {
        bail!(
            "serialized synaptic weight store exceeds maximum size of {} bytes ({} bytes)",
            MAX_SYNAPTIC_STORE_BYTES,
            bytes.len()
        );
    }

    atomic_write(&path, &bytes).with_context(|| {
        format!(
            "failed to persist synaptic weight store to {}",
            path.display()
        )
    })
}

/// Atomically persist the Hebbian synaptic weight store to `<graph>/synaptic_weights.json`.
pub fn save_synaptic_store(paths: &StorePaths, store: &SynapticWeightStore) -> Result<()> {
    let _guard = synaptic_lock();
    save_synaptic_store_unlocked(paths, store)
}

/// Reset either the entire synaptic weight store (`namespace == None`) or all edges
/// belonging to a single namespace (`namespace == Some(ns)`).
pub fn reset_synaptic_store(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<PlasticityUpdateSummary> {
    let _guard = synaptic_lock();

    match namespace {
        None => {
            let dir_exists = check_graph_dir_readonly(paths)?;
            let mut prior_count = 0usize;

            if dir_exists {
                let path = synaptic_weights_path(paths);
                match fs::symlink_metadata(&path) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            bail!(
                                "refusing to remove synaptic weight store symlink at {}",
                                path.display()
                            );
                        }
                        if !meta.is_file() {
                            bail!(
                                "refusing to remove non-regular synaptic weight store at {}",
                                path.display()
                            );
                        }
                        prior_count = load_synaptic_store(paths)
                            .ok()
                            .flatten()
                            .map_or(0, |s| s.edges.len());
                        fs::remove_file(&path).with_context(|| {
                            format!(
                                "failed to remove synaptic weight store at {}",
                                path.display()
                            )
                        })?;
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!(
                                "failed to inspect synaptic weight store at {}",
                                path.display()
                            )
                        });
                    }
                }
            }

            let (trace_en, _) = redact_secrets(&format!(
                "Reset Hebbian synaptic weight store globally: pruned {prior_count} edge(s); 0 tracked edges remain."
            ));
            let (trace_th, _) = redact_secrets(&format!(
                "รีเซ็ตน้ำหนักไซแนปส์ Hebbian ทั้งหมดแล้ว: ลบ {prior_count} ขอบ (เหลือ 0 ขอบที่ติดตาม)"
            ));

            Ok(PlasticityUpdateSummary {
                signals_applied: 0,
                ltp_updates: 0,
                ltd_updates: 0,
                edges_decayed: 0,
                edges_pruned: prior_count,
                total_tracked_edges: 0,
                persisted: true,
                trace_en,
                trace_th,
            })
        }
        Some(raw_ns) => {
            if raw_ns.chars().any(|c| c == '\0' || c.is_control()) {
                bail!("plasticity reset namespace must not contain NUL or control characters");
            }
            let ns = normalize_plasticity_namespace(raw_ns);
            let Some(mut store) = load_synaptic_store(paths)? else {
                let (trace_en, _) = redact_secrets(&format!(
                    "No persisted synaptic weight store found for namespace '{ns}'; 0 edges pruned."
                ));
                let (trace_th, _) = redact_secrets(&format!(
                    "ไม่พบข้อมูลน้ำหนักไซแนปส์สำหรับเนมสเปซ '{ns}'; ไม่มีการลบขอบ"
                ));
                return Ok(PlasticityUpdateSummary {
                    signals_applied: 0,
                    ltp_updates: 0,
                    ltd_updates: 0,
                    edges_decayed: 0,
                    edges_pruned: 0,
                    total_tracked_edges: 0,
                    persisted: false,
                    trace_en,
                    trace_th,
                });
            };

            let prior = store.edges.len();
            store
                .edges
                .retain(|_, rec| normalize_plasticity_namespace(&rec.namespace) != ns);
            let pruned = prior.saturating_sub(store.edges.len());
            let remaining = store.edges.len();
            store.updated_at = Utc::now().to_rfc3339();
            save_synaptic_store_unlocked(paths, &store)?;

            let (trace_en, _) = redact_secrets(&format!(
                "Reset Hebbian synaptic weights for namespace '{ns}': pruned {pruned} edge(s); {remaining} tracked edge(s) remain."
            ));
            let (trace_th, _) = redact_secrets(&format!(
                "รีเซ็ตน้ำหนักไซแนปส์ Hebbian ของเนมสเปซ '{ns}' แล้ว: ลบ {pruned} ขอบ (เหลือ {remaining} ขอบที่ติดตาม)"
            ));

            Ok(PlasticityUpdateSummary {
                signals_applied: 0,
                ltp_updates: 0,
                ltd_updates: 0,
                edges_decayed: 0,
                edges_pruned: pruned,
                total_tracked_edges: remaining,
                persisted: true,
                trace_en,
                trace_th,
            })
        }
    }
}

/// Compute fail-closed, scope-filtered Hebbian plasticity statistics with zero disk writes.
pub fn get_plasticity_stats_scoped(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<SynapticPlasticityStats> {
    let effective_scopes = narrow_scopes(None, allowed_scopes)?;
    let store = load_synaptic_store(paths)?.unwrap_or_default();
    compute_plasticity_stats_scoped(&store, effective_scopes.as_deref())
}

/// Run an atomic, mutex-locked Hebbian plasticity training or homeostatic decay cycle
/// over the store, persisting the updated weights to `<graph>/synaptic_weights.json`.
pub fn train_plasticity_from_store(
    paths: &StorePaths,
    req: &PlasticityTrainRequest,
) -> Result<PlasticityUpdateSummary> {
    let clean = req.sanitized()?;
    let cfg = clean.config.unwrap_or_default().sanitized();
    let now = Utc::now();

    let _guard = synaptic_lock();
    let mut store = load_synaptic_store(paths)?.unwrap_or_default();
    let decayed = apply_homeostatic_decay(&mut store, &cfg, now);

    let mut summary = if clean.decay_only {
        let tracked = store.edges.len();
        let (trace_en, _) = redact_secrets(&format!(
            "Hebbian homeostatic decay complete: {decayed} edge(s) decayed toward 1.00x ({tracked} tracked edge(s))."
        ));
        let (trace_th, _) = redact_secrets(&format!(
            "การลดทอนแบบสมดุล Hebbian เสร็จสิ้น: ปรับลดทอน {decayed} ขอบเข้าหา 1.00x (ติดตามทั้งหมด {tracked} ขอบ)"
        ));
        PlasticityUpdateSummary {
            signals_applied: 0,
            ltp_updates: 0,
            ltd_updates: 0,
            edges_decayed: decayed,
            edges_pruned: 0,
            total_tracked_edges: tracked,
            persisted: false,
            trace_en,
            trace_th,
        }
    } else {
        let graph = load_or_build_hippo_dual_graph_with_persist(paths, false)?;
        let events = list_retrieval_feedback_scoped(
            paths,
            clean.namespace.as_deref(),
            None,
            FEEDBACK_TRAINING_LIMIT,
            None,
        )?;
        let mut all_signals = extract_feedback_plasticity_signals(&graph, &events);
        all_signals.extend(clean.signals);

        if let Some(target_ns) = clean.namespace.as_deref() {
            let target_norm = normalize_plasticity_namespace(target_ns);
            all_signals.retain(|sig| normalize_plasticity_namespace(&sig.namespace) == target_norm);
        }

        apply_plasticity_signals(&mut store, &all_signals, &cfg, now)
    };

    if store.updated_at.is_empty() {
        store.updated_at = now.to_rfc3339();
    }
    save_synaptic_store_unlocked(paths, &store)?;

    summary.persisted = true;
    summary.edges_decayed = decayed;
    summary.total_tracked_edges = store.edges.len();

    Ok(summary)
}

/// Remove any persisted synaptic edge referencing one of `passage_or_chunk_ids`
/// (matching both raw chunk IDs and `passage:<id>` node IDs).
///
/// Performs zero disk writes when `passage_or_chunk_ids` is empty, when the weight
/// store does not exist, or when no edges match.
pub fn purge_synaptic_edges_for_passages(
    paths: &StorePaths,
    passage_or_chunk_ids: &[String],
) -> Result<usize> {
    if passage_or_chunk_ids.is_empty() {
        return Ok(0);
    }

    let mut target_ids: HashSet<String> = HashSet::with_capacity(passage_or_chunk_ids.len() * 2);
    for raw in passage_or_chunk_ids {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        target_ids.insert(trimmed.to_string());
        if let Some(stripped) = trimmed.strip_prefix("passage:") {
            if !stripped.is_empty() {
                target_ids.insert(stripped.to_string());
            }
        } else {
            target_ids.insert(format!("passage:{trimmed}"));
        }
    }
    if target_ids.is_empty() {
        return Ok(0);
    }

    let _guard = synaptic_lock();
    let Some(mut store) = load_synaptic_store(paths)? else {
        return Ok(0);
    };

    let prior = store.edges.len();
    store
        .edges
        .retain(|_, rec| !target_ids.contains(&rec.node_a) && !target_ids.contains(&rec.node_b));
    let removed = prior.saturating_sub(store.edges.len());

    if removed > 0 {
        store.updated_at = Utc::now().to_rfc3339();
        save_synaptic_store_unlocked(paths, &store)?;
    }

    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::plasticity_types::{
        canonical_synaptic_edge_key, PlasticityConfig, PlasticityDirection, PlasticitySignal,
        SynapticEdgeRecord,
    };
    use chrono::Duration;
    use tempfile::tempdir;

    fn sample_edge(namespace: &str, a: &str, b: &str, multiplier: f64) -> SynapticEdgeRecord {
        let (edge_key, node_a, node_b) = canonical_synaptic_edge_key(namespace, a, b);
        SynapticEdgeRecord {
            edge_key,
            node_a,
            node_b,
            namespace: normalize_plasticity_namespace(namespace),
            multiplier,
            ltp_count: u64::from(multiplier > 1.0),
            ltd_count: u64::from(multiplier < 1.0),
            last_updated: "2026-12-27T00:00:00Z".to_string(),
            last_reason: "unit_test".to_string(),
        }
    }

    fn sample_store() -> SynapticWeightStore {
        let mut store = SynapticWeightStore {
            version: SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: "2026-12-27T00:00:00Z".to_string(),
            total_ltp_events: 2,
            total_ltd_events: 1,
            total_decay_runs: 0,
            edges: Default::default(),
        };
        for rec in [
            sample_edge("alpha", "phrase:router", "passage:chunk-1", 1.45),
            sample_edge("alpha", "phrase:gateway", "chunk-3", 0.72),
            sample_edge("beta", "phrase:vault", "passage:chunk-2", 1.30),
        ] {
            store.edges.insert(rec.edge_key.clone(), rec);
        }
        store
    }

    #[test]
    fn test_load_and_stats_on_empty_store_make_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("readonly_store");
        let paths = StorePaths::from_root(store_root.clone());

        assert!(load_synaptic_store(&paths).unwrap().is_none());

        let global_stats = get_plasticity_stats_scoped(&paths, None).unwrap();
        assert_eq!(global_stats.total_tracked_edges, 0);

        let scoped_stats =
            get_plasticity_stats_scoped(&paths, Some(&["alpha".to_string()])).unwrap();
        assert_eq!(scoped_stats.total_tracked_edges, 0);

        let empty_scopes: Vec<String> = Vec::new();
        assert!(get_plasticity_stats_scoped(&paths, Some(&empty_scopes)).is_err());

        assert_eq!(
            purge_synaptic_edges_for_passages(&paths, &["chunk-1".to_string()]).unwrap(),
            0
        );

        assert!(!store_root.exists());
        assert!(!paths.graph.exists());
        assert!(!synaptic_weights_path(&paths).exists());
    }

    #[test]
    fn test_save_load_roundtrip_reset_and_purge() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let expected = sample_store();
        save_synaptic_store(&paths, &expected).unwrap();
        assert!(synaptic_weights_path(&paths).is_file());

        let loaded = load_synaptic_store(&paths).unwrap().unwrap();
        assert_eq!(loaded, expected);

        let alpha_stats =
            get_plasticity_stats_scoped(&paths, Some(&["alpha".to_string()])).unwrap();
        assert_eq!(alpha_stats.total_tracked_edges, 2);

        // Purge by raw chunk ID ("chunk-1" -> matches "passage:chunk-1") and prefixed ID ("passage:chunk-3" -> matches "chunk-3").
        let purged = purge_synaptic_edges_for_passages(
            &paths,
            &["chunk-1".to_string(), "passage:chunk-3".to_string()],
        )
        .unwrap();
        assert_eq!(purged, 2);
        let after_purge = load_synaptic_store(&paths).unwrap().unwrap();
        assert_eq!(after_purge.edges.len(), 1);
        assert!(after_purge.edges.values().all(|e| e.namespace == "beta"));

        // Re-save full store to verify single-namespace reset vs global reset.
        save_synaptic_store(&paths, &expected).unwrap();
        let ns_reset = reset_synaptic_store(&paths, Some("Alpha")).unwrap();
        assert_eq!(ns_reset.edges_pruned, 2);
        assert_eq!(ns_reset.total_tracked_edges, 1);
        assert!(ns_reset.persisted);
        assert!(!ns_reset.trace_en.is_empty());
        assert!(!ns_reset.trace_th.is_empty());

        let global_reset = reset_synaptic_store(&paths, None).unwrap();
        assert_eq!(global_reset.edges_pruned, 1);
        assert_eq!(global_reset.total_tracked_edges, 0);
        assert!(global_reset.persisted);
        assert!(!synaptic_weights_path(&paths).exists());

        // Namespace reset on missing store returns 0 pruned and persisted == false with zero disk writes.
        let missing_reset = reset_synaptic_store(&paths, Some("alpha")).unwrap();
        assert_eq!(missing_reset.edges_pruned, 0);
        assert!(!missing_reset.persisted);
        assert!(!synaptic_weights_path(&paths).exists());

        // Version mismatch returns Ok(None).
        let mut wrong_version = expected;
        wrong_version.version = 0;
        save_synaptic_store(&paths, &wrong_version).unwrap();
        assert!(load_synaptic_store(&paths).unwrap().is_none());

        // Oversized file is rejected fail-closed.
        let path = synaptic_weights_path(&paths);
        let file = File::create(&path).unwrap();
        file.set_len(MAX_SYNAPTIC_STORE_BYTES + 1).unwrap();
        let err = load_synaptic_store(&paths).unwrap_err();
        assert!(err.to_string().contains("exceeds maximum size"));
    }

    #[cfg(unix)]
    #[test]
    fn test_symlink_rejection_for_load_save_and_reset() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        fs::create_dir_all(&paths.graph).unwrap();

        let outside = dir.path().join("outside.json");
        fs::write(&outside, b"{\"sentinel\":true}").unwrap();
        symlink(&outside, synaptic_weights_path(&paths)).unwrap();

        assert!(load_synaptic_store(&paths).is_err());
        assert!(save_synaptic_store(&paths, &SynapticWeightStore::default()).is_err());
        assert!(reset_synaptic_store(&paths, None).is_err());
        assert!(outside.is_file());

        // Also verify symlink graph directory is rejected fail-closed.
        let dir2 = tempdir().unwrap();
        let outside_dir = dir2.path().join("real_dir");
        fs::create_dir_all(&outside_dir).unwrap();
        let store_root = dir2.path().join("store");
        fs::create_dir_all(&store_root).unwrap();
        let paths2 = StorePaths::from_root(store_root);
        symlink(&outside_dir, &paths2.graph).unwrap();

        assert!(load_synaptic_store(&paths2).is_err());
        assert!(save_synaptic_store(&paths2, &SynapticWeightStore::default()).is_err());
        assert!(reset_synaptic_store(&paths2, None).is_err());
    }

    #[test]
    fn test_train_plasticity_from_store_explicit_signals_and_decay_only() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let train_req = PlasticityTrainRequest {
            namespace: Some("alpha".to_string()),
            decay_only: false,
            signals: vec![
                PlasticitySignal {
                    src_id: "phrase:router".to_string(),
                    dst_id: "passage:chunk-1".to_string(),
                    direction: PlasticityDirection::Ltp,
                    strength: 1.0,
                    namespace: "alpha".to_string(),
                    reason: "positive_signal".to_string(),
                },
                PlasticitySignal {
                    src_id: "phrase:vault".to_string(),
                    dst_id: "passage:chunk-2".to_string(),
                    direction: PlasticityDirection::Ltd,
                    strength: 1.0,
                    namespace: "beta".to_string(),
                    reason: "wrong_citation".to_string(),
                },
            ],
            config: Some(PlasticityConfig::default()),
        };

        let summary = train_plasticity_from_store(&paths, &train_req).unwrap();
        assert!(summary.persisted);
        assert_eq!(summary.signals_applied, 1);
        assert_eq!(summary.ltp_updates, 1);
        assert_eq!(summary.ltd_updates, 0);
        assert_eq!(summary.total_tracked_edges, 1);

        let mut stored = load_synaptic_store(&paths).unwrap().unwrap();
        assert_eq!(stored.edges.len(), 1);
        let original_multiplier = stored.edges.values().next().unwrap().multiplier;
        assert!(original_multiplier > 1.0);

        // Backdate the edge by one half-life (45 days) and run decay_only training.
        let backdated = (Utc::now() - Duration::days(45)).to_rfc3339();
        for rec in stored.edges.values_mut() {
            rec.last_updated = backdated.clone();
        }
        save_synaptic_store(&paths, &stored).unwrap();

        let decay_req = PlasticityTrainRequest {
            namespace: None,
            decay_only: true,
            signals: Vec::new(),
            config: Some(PlasticityConfig::default()),
        };
        let decay_summary = train_plasticity_from_store(&paths, &decay_req).unwrap();
        assert!(decay_summary.persisted);
        assert_eq!(decay_summary.signals_applied, 0);
        assert_eq!(decay_summary.edges_decayed, 1);
        assert_eq!(decay_summary.total_tracked_edges, 1);
        assert!(!decay_summary.trace_en.is_empty());
        assert!(!decay_summary.trace_th.is_empty());

        let decayed_store = load_synaptic_store(&paths).unwrap().unwrap();
        let decayed_multiplier = decayed_store.edges.values().next().unwrap().multiplier;
        assert!(decayed_multiplier > 1.0);
        assert!(decayed_multiplier < original_multiplier);
    }
}
