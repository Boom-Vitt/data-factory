//! Atomic persistence and bounded loading for PanyaForge's Neuro-Hippocampal Dual-Graph
//! (`<store>/graph/hippo_dual_graph.json`).

use anyhow::{bail, Context, Result};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::PathBuf;

use crate::brain::ingest::{load_chunks, load_documents};
use crate::config::{atomic_write, StorePaths};

use super::types::{HippoDualGraph, HIPPO_DUAL_GRAPH_VERSION, MAX_HIPPO_GRAPH_BYTES};

/// Path to the persisted neuro-hippocampal dual-graph snapshot (`<graph>/hippo_dual_graph.json`).
pub fn hippo_dual_graph_path(paths: &StorePaths) -> PathBuf {
    paths.graph.join("hippo_dual_graph.json")
}

/// Atomically persist the neuro-hippocampal dual-graph snapshot to
/// `<graph>/hippo_dual_graph.json`.
///
/// Ensures `paths.graph` exists, rejects symlink directories or symlink target
/// paths fail-closed via `symlink_metadata`, serializes JSON, and writes
/// atomically via a unique temp file in `paths.graph` + `fs::rename`.
pub fn save_hippo_dual_graph(paths: &StorePaths, graph: &HippoDualGraph) -> Result<()> {
    match fs::symlink_metadata(&paths.graph) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to write hippo dual graph into symlink directory {}",
                    paths.graph.display()
                );
            }
            if !meta.is_dir() {
                bail!(
                    "hippo dual graph directory path is not a directory: {}",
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

    let path = hippo_dual_graph_path(paths);
    match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to write hippo dual graph to symlink path {}",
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
                format!("failed to inspect hippo dual graph path {}", path.display())
            });
        }
    }

    let bytes = serde_json::to_vec_pretty(graph)
        .context("failed to serialize hippo dual graph")?;
    atomic_write(&path, &bytes).with_context(|| {
        format!(
            "failed to persist hippo dual graph to {}",
            path.display()
        )
    })
}

/// Load the persisted neuro-hippocampal dual-graph snapshot from
/// `<graph>/hippo_dual_graph.json`, if present.
///
/// Returns `Ok(None)` when the file does not exist or its schema version does
/// not match [`HIPPO_DUAL_GRAPH_VERSION`] so callers can rebuild seamlessly.
/// Enforces a strict [`MAX_HIPPO_GRAPH_BYTES`] (64 MiB) bounded read and
/// rejects symlink or non-regular target paths fail-closed.
pub fn load_hippo_dual_graph(paths: &StorePaths) -> Result<Option<HippoDualGraph>> {
    match fs::symlink_metadata(&paths.graph) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "refusing to read hippo dual graph from symlink directory {}",
                    paths.graph.display()
                );
            }
            if !meta.is_dir() {
                bail!(
                    "hippo dual graph directory path is not a directory: {}",
                    paths.graph.display()
                );
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect graph directory {}",
                    paths.graph.display()
                )
            });
        }
    }

    let path = hippo_dual_graph_path(paths);
    let sym_meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!("failed to inspect hippo dual graph at {}", path.display())
            });
        }
    };
    if sym_meta.file_type().is_symlink() {
        bail!(
            "refusing to read hippo dual graph from symlink path {}",
            path.display()
        );
    }
    if !sym_meta.is_file() {
        bail!(
            "hippo dual graph path is not a regular file: {}",
            path.display()
        );
    }
    if sym_meta.len() > MAX_HIPPO_GRAPH_BYTES {
        bail!(
            "hippo dual graph {} exceeds maximum size of {} bytes ({} bytes)",
            path.display(),
            MAX_HIPPO_GRAPH_BYTES,
            sym_meta.len()
        );
    }

    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!("failed to open hippo dual graph at {}", path.display())
            });
        }
    };
    let file_meta = file.metadata().with_context(|| {
        format!(
            "failed to inspect open hippo dual graph at {}",
            path.display()
        )
    })?;
    if !file_meta.is_file() {
        bail!(
            "hippo dual graph path is not a regular file: {}",
            path.display()
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (file_meta.dev(), file_meta.ino()) != (sym_meta.dev(), sym_meta.ino()) {
            bail!(
                "hippo dual graph at {} changed during open (possible symlink swap)",
                path.display()
            );
        }
    }
    if file_meta.len() > MAX_HIPPO_GRAPH_BYTES {
        bail!(
            "hippo dual graph {} exceeds maximum size of {} bytes ({} bytes)",
            path.display(),
            MAX_HIPPO_GRAPH_BYTES,
            file_meta.len()
        );
    }

    let mut bytes = Vec::with_capacity(
        usize::try_from(file_meta.len().min(MAX_HIPPO_GRAPH_BYTES)).unwrap_or(0),
    );
    file.take(MAX_HIPPO_GRAPH_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read hippo dual graph at {}", path.display()))?;
    if bytes.len() as u64 > MAX_HIPPO_GRAPH_BYTES {
        bail!(
            "hippo dual graph {} exceeds maximum size of {} bytes",
            path.display(),
            MAX_HIPPO_GRAPH_BYTES
        );
    }

    let graph: HippoDualGraph = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse hippo dual graph from {}", path.display()))?;
    if graph.version != HIPPO_DUAL_GRAPH_VERSION {
        return Ok(None);
    }

    Ok(Some(graph))
}

/// Load the persisted neuro-hippocampal dual-graph snapshot if present and
/// current, or build a fresh one from the Second Brain corpus and Knowledge
/// Graph snapshot.
///
/// Persists to disk **only** when `persist == true`. When `persist == false`,
/// zero files or directories are created or modified on disk.
pub fn load_or_build_hippo_dual_graph_with_persist(
    paths: &StorePaths,
    persist: bool,
) -> Result<HippoDualGraph> {
    if let Some(existing) = load_hippo_dual_graph(paths)? {
        return Ok(existing);
    }

    let docs = load_documents(paths)?;
    let chunks = load_chunks(paths)?;
    let kg = crate::graphrag::load_or_build_graph_with_persist(paths, persist)?;
    let graph = super::builder::build_hippo_dual_graph(&docs, &chunks, &kg);

    if persist {
        save_hippo_dual_graph(paths, &graph)?;
    }

    Ok(graph)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::types::{
        HippoDualGraphStats, HippoPassageNode, HippoPhraseNode,
    };
    use tempfile::tempdir;

    fn sample_hippo_graph() -> HippoDualGraph {
        HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-12-27T00:00:00Z".to_string(),
            phrases: vec![HippoPhraseNode {
                id: "phrase:panyaforge".to_string(),
                surface: "PanyaForge".to_string(),
                canonical: "panyaforge".to_string(),
                aliases: vec!["pf".to_string()],
                entity_type: "project".to_string(),
                doc_freq: 1,
                idf_weight: 1.0,
                namespaces: vec!["default".to_string()],
                passage_ids: vec!["passage:chunk-1".to_string()],
                degree: 1,
            }],
            passages: vec![HippoPassageNode {
                id: "passage:chunk-1".to_string(),
                chunk_id: "chunk-1".to_string(),
                doc_id: "doc-1".to_string(),
                doc_title: "Architecture".to_string(),
                source_path: Some("docs/arch.md".to_string()),
                namespace: "default".to_string(),
                preview: "PanyaForge dual-graph store".to_string(),
                tokens: vec!["panyaforge".to_string(), "dual".to_string()],
                token_count: 2,
                timestamp: Some("2026-12-27T00:00:00Z".to_string()),
                phrase_ids: vec!["phrase:panyaforge".to_string()],
                is_superseded: false,
            }],
            triples: Vec::new(),
            synonym_edges: Vec::new(),
            containment_edges: Vec::new(),
            adjacency: Default::default(),
            stats: HippoDualGraphStats {
                version: HIPPO_DUAL_GRAPH_VERSION,
                built_at: "2026-12-27T00:00:00Z".to_string(),
                phrase_count: 1,
                passage_count: 1,
                namespaces: vec!["default".to_string()],
                ..HippoDualGraphStats::default()
            },
        }
    }

    #[test]
    fn test_save_and_load_hippo_dual_graph_roundtrip_and_version_check() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        assert!(load_hippo_dual_graph(&paths).unwrap().is_none());

        let expected = sample_hippo_graph();
        save_hippo_dual_graph(&paths, &expected).unwrap();
        assert!(hippo_dual_graph_path(&paths).is_file());

        let loaded = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert_eq!(loaded, expected);

        let mut old_version = expected;
        old_version.version = 0;
        save_hippo_dual_graph(&paths, &old_version).unwrap();
        assert!(load_hippo_dual_graph(&paths).unwrap().is_none());
    }

    #[test]
    fn test_load_or_build_persist_false_makes_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("readonly_store");
        let paths = StorePaths::from_root(store_root.clone());

        let graph = load_or_build_hippo_dual_graph_with_persist(&paths, false).unwrap();
        assert_eq!(graph.version, HIPPO_DUAL_GRAPH_VERSION);
        assert!(!store_root.exists());
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());
        assert!(!crate::graphrag::graph::graph_file_path(&paths).exists());
    }

    #[test]
    fn test_load_hippo_dual_graph_rejects_oversized_file() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        fs::create_dir_all(&paths.graph).unwrap();

        let path = hippo_dual_graph_path(&paths);
        let file = File::create(&path).unwrap();
        file.set_len(MAX_HIPPO_GRAPH_BYTES + 1).unwrap();

        let err = load_hippo_dual_graph(&paths).unwrap_err();
        assert!(err.to_string().contains("exceeds maximum size"));
    }

    #[cfg(unix)]
    #[test]
    fn test_save_and_load_reject_symlink_target() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        fs::create_dir_all(&paths.graph).unwrap();

        let outside = dir.path().join("outside.json");
        fs::write(&outside, b"{}").unwrap();
        symlink(&outside, hippo_dual_graph_path(&paths)).unwrap();

        assert!(save_hippo_dual_graph(&paths, &HippoDualGraph::default()).is_err());
        assert!(load_hippo_dual_graph(&paths).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn test_save_and_load_reject_symlink_graph_directory() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let paths = StorePaths::from_root(store_root);
        if let Some(parent) = paths.graph.parent() {
            fs::create_dir_all(parent).unwrap();
        }

        let external_dir = dir.path().join("external_graph");
        fs::create_dir_all(&external_dir).unwrap();
        let external_file = external_dir.join("hippo_dual_graph.json");
        let serialized = serde_json::to_vec(&sample_hippo_graph()).unwrap();
        fs::write(&external_file, &serialized).unwrap();

        symlink(&external_dir, &paths.graph).unwrap();

        let save_err = save_hippo_dual_graph(&paths, &sample_hippo_graph()).unwrap_err();
        assert!(save_err.to_string().contains("symlink directory"));

        let load_err = load_hippo_dual_graph(&paths).unwrap_err();
        assert!(load_err.to_string().contains("symlink directory"));
    }

    #[test]
    fn test_load_hippo_dual_graph_rejects_corrupt_json() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        fs::create_dir_all(&paths.graph).unwrap();

        let path = hippo_dual_graph_path(&paths);
        fs::write(&path, b"{not valid json").unwrap();

        let err = load_hippo_dual_graph(&paths).unwrap_err();
        assert!(err.to_string().contains("failed to parse hippo dual graph"));
    }
}
