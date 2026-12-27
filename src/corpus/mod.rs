//! Corpus Factory, License Gate, and Thai OCR Forge bridge.
//!
//! Unifies the read-only Rust interfaces over the upstream corpus catalog,
//! zero-taint license gate, and Python OCR/harvesting tooling:
//! - [`catalog`]: bounded reader and search over `catalog/` metadata and approved datasets.
//! - [`license_gate`]: deterministic license classification and dataset audit gate.
//! - [`ocr_forge`]: tool detection, safe execution planning, and OCR staging inspection.

pub mod catalog;
pub mod license_gate;
pub mod ocr_forge;

pub use catalog::{
    load_catalog_summary, resolve_catalog_dir, search_approved_datasets, ApprovedDatasetEntry,
    CatalogSearchFilter, CorpusCatalogSummary,
};
pub use license_gate::{
    audit_dataset_licenses, classify_license, evaluate_license_gate, LicenseCheckRequest,
    LicenseDecision, LicenseTier,
};
pub use ocr_forge::{
    build_corpus_run_plan, detect_corpus_tools, inspect_ocr_staging, CorpusRunPlan,
    CorpusToolAction,
};

use serde_json::{json, Value};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

fn is_direct_catalog_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    path.file_name().and_then(OsStr::to_str) == Some("catalog")
        || path.join("STATS.json").is_file()
        || path.join("MEGA_STATS.json").is_file()
        || path.join("RECENT_APPROVED.jsonl").is_file()
}

fn resolve_overview_paths(repo_or_catalog_dir: Option<&Path>) -> (PathBuf, PathBuf) {
    if let Some(path) = repo_or_catalog_dir {
        let nested_catalog = path.join("catalog");
        if nested_catalog.is_dir() {
            return (path.to_path_buf(), nested_catalog);
        }
        if is_direct_catalog_dir(path) {
            let repo_root = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
            return (repo_root, path.to_path_buf());
        }
        return (path.to_path_buf(), nested_catalog);
    }

    if let Some(catalog_dir) = resolve_catalog_dir(None) {
        let repo_root = catalog_dir
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."));
        return (repo_root, catalog_dir);
    }

    let repo_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let catalog_dir = repo_root.join("catalog");
    (repo_root, catalog_dir)
}

/// Return a unified JSON summary combining [`detect_corpus_tools`] (on the repo root)
/// and [`load_catalog_summary`] (on `catalog/`).
///
/// Degrades gracefully to `available: false` when not running from a clone containing
/// a populated `catalog/` directory.
pub fn corpus_overview(repo_or_catalog_dir: Option<&Path>) -> Value {
    let (repo_root, catalog_dir) = resolve_overview_paths(repo_or_catalog_dir);
    let tools = detect_corpus_tools(&repo_root);
    let catalog = load_catalog_summary(&catalog_dir).unwrap_or_else(|_| CorpusCatalogSummary {
        catalog_dir: catalog_dir.display().to_string(),
        available: false,
        ..CorpusCatalogSummary::default()
    });

    json!({
        "available": catalog.available,
        "repo_dir": repo_root.display().to_string(),
        "catalog_dir": catalog.catalog_dir,
        "tools": tools,
        "catalog": catalog,
    })
}

#[cfg(test)]
mod tests {
    use super::corpus_overview;
    use serde_json::json;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn corpus_overview_empty_temp_dir_degrades_gracefully() {
        let tmp = TempDir::new().expect("create temp dir");
        let overview = corpus_overview(Some(tmp.path()));

        assert_eq!(overview["available"], json!(false));
        assert_eq!(overview["catalog"]["available"], json!(false));
        assert_eq!(overview["tools"]["catalog_dir"], json!(false));
        assert_eq!(overview["tools"]["all_present"], json!(false));
        assert_eq!(overview["repo_dir"], json!(tmp.path().display().to_string()));
    }

    #[test]
    fn corpus_overview_populated_temp_dir_with_stats() {
        let tmp = TempDir::new().expect("create temp dir");
        let catalog_dir = tmp.path().join("catalog");
        fs::create_dir_all(&catalog_dir).expect("create catalog dir");
        fs::write(tmp.path().join("factory.py"), "# stub\n").expect("write factory.py");
        fs::write(tmp.path().join("thai_ocr_forge.py"), "# stub\n")
            .expect("write thai_ocr_forge.py");
        fs::write(
            catalog_dir.join("STATS.json"),
            r#"{
  "updated_at": "2026-12-02T13:27:12+00:00",
  "last_round": "round-test",
  "total_unique_indexed": 13242,
  "category_breakdown": {
    "thai_ocr": {
      "free_commercial": 225,
      "free_sharealike": 70,
      "to_buy_or_restricted": 138
    }
  }
}"#,
        )
        .expect("write STATS.json");

        let from_repo = corpus_overview(Some(tmp.path()));
        assert_eq!(from_repo["available"], json!(true));
        assert_eq!(from_repo["catalog"]["available"], json!(true));
        assert_eq!(
            from_repo["catalog"]["stats"]["total_unique_indexed"],
            json!(13242)
        );
        assert_eq!(from_repo["tools"]["catalog_dir"], json!(true));
        assert_eq!(from_repo["tools"]["factory_py"], json!(true));
        assert_eq!(from_repo["tools"]["thai_ocr_forge_py"], json!(true));

        let from_catalog = corpus_overview(Some(&catalog_dir));
        assert_eq!(from_catalog["available"], json!(true));
        assert_eq!(from_catalog["tools"]["factory_py"], json!(true));
        assert_eq!(
            from_catalog["catalog"]["stats"]["total_unique_indexed"],
            json!(13242)
        );
    }
}
