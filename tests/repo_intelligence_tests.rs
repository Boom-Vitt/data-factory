//! Phase 33 end-to-end integration tests for Code Impact Repo Intelligence:
//! 1. Read-only self-scan of PanyaForge's repository verifying coupling hotspots
//!    and changed-file test recommendations for `src/brain/tokens.rs`.
//! 2. Iterative Tarjan SCC circular dependency detection on a synthetic Rust repo
//!    with an exact 3-file cycle and an acyclic leaf.
//! 3. Minimal changed-file test selection ranking direct tests ahead of transitive
//!    tests across a synthetic multi-language (Rust + Python) repo.
//! 4. Directed shortest-path symbol/file call-chain tracing and unreachable handling.

use panyaforge::config::StorePaths;
use panyaforge::graphrag::code_impact::{
    build_code_impact_from_dir, compute_repo_hotspots, recommend_tests_for_changed_files,
    save_code_impact, trace_symbol_call_chain, CodeEdge, CodeImpactIndex,
};
use panyaforge::graphrag::hippo::{hippo_dual_graph_path, synaptic_weights_path};
use panyaforge::rag::{predict_next_context_scoped, ProspectiveContextRequest};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::tempdir;

fn write_repo_file(root: &Path, rel_path: &str, content: &str) {
    let full = root.join(rel_path);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent directories for temp repo fixture");
    }
    fs::write(full, content).expect("write temp repo fixture file");
}

#[test]
fn e2e_self_scan_panyaforge_repo_hotspots_and_test_recommendations() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        repo_root.join("src").is_dir(),
        "expected PanyaForge src/ directory under {}",
        repo_root.display()
    );

    let index = build_code_impact_from_dir(repo_root, None)
        .expect("read-only self-scan of PanyaForge repository");

    let hotspots_report = compute_repo_hotspots(&index, 15);
    assert!(
        hotspots_report.total_files >= 20,
        "expected self-scan to analyze at least 20 files, got {}",
        hotspots_report.total_files
    );
    assert!(
        hotspots_report.hotspots.len() >= 10 && hotspots_report.hotspots.len() <= 15,
        "expected between 10 and 15 top hotspots, got {}",
        hotspots_report.hotspots.len()
    );
    assert!(!hotspots_report.summary_en.is_empty());
    assert!(!hotspots_report.summary_th.is_empty());

    for hotspot in &hotspots_report.hotspots {
        assert!(
            !hotspot.file.is_empty(),
            "expected non-empty hotspot file path"
        );
        assert!(
            hotspot.risk_score.is_finite() && hotspot.risk_score >= 0.0,
            "expected finite non-negative risk_score for {}, got {}",
            hotspot.file,
            hotspot.risk_score
        );
    }

    for pair in hotspots_report.hotspots.windows(2) {
        let ord = pair[0].risk_score.total_cmp(&pair[1].risk_score);
        assert!(
            matches!(ord, Ordering::Greater | Ordering::Equal),
            "expected hotspots sorted by descending risk_score: {} ({}) before {} ({})",
            pair[0].file,
            pair[0].risk_score,
            pair[1].file,
            pair[1].risk_score
        );
        if ord == Ordering::Equal {
            assert!(
                pair[0].file <= pair[1].file,
                "expected equal-score hotspots tie-broken lexicographically: {} vs {}",
                pair[0].file,
                pair[1].file
            );
        }
    }

    let first = hotspots_report
        .hotspots
        .first()
        .expect("hotspots should be non-empty");
    let last = hotspots_report
        .hotspots
        .last()
        .expect("hotspots should be non-empty");
    assert!(
        first.risk_score > last.risk_score,
        "expected top hotspot {} ({}) to outrank tail hotspot {} ({})",
        first.file,
        first.risk_score,
        last.file,
        last.risk_score
    );

    let test_report =
        recommend_tests_for_changed_files(&index, &["src/brain/tokens.rs".to_string()], 3);
    assert!(
        !test_report.resolved_files.is_empty(),
        "expected src/brain/tokens.rs to resolve in self-scan index"
    );
    assert!(
        test_report
            .resolved_files
            .iter()
            .any(|f| f == "src/brain/tokens.rs"),
        "expected resolved_files to contain src/brain/tokens.rs, got: {:?}",
        test_report.resolved_files
    );
    assert!(
        !test_report.recommended_tests.is_empty(),
        "expected non-empty recommended_tests for src/brain/tokens.rs"
    );
    assert!(
        !test_report.suggested_commands.is_empty(),
        "expected non-empty suggested_commands for src/brain/tokens.rs"
    );
    assert!(
        test_report
            .suggested_commands
            .iter()
            .any(|cmd| cmd.contains("cargo test")),
        "expected suggested_commands to include a cargo test invocation, got: {:?}",
        test_report.suggested_commands
    );
}

#[test]
fn e2e_tarjan_detects_exact_circular_dependency_cycles() {
    let repo_dir = tempdir().expect("create temp repo dir");

    write_repo_file(
        repo_dir.path(),
        "src/a.rs",
        r#"
use crate::b::beta_cycle_step;
use crate::util::pure_leaf_helper;

pub fn alpha_cycle_step(n: usize) -> usize {
    beta_cycle_step(pure_leaf_helper(n))
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "src/b.rs",
        r#"
use crate::c::gamma_cycle_step;

pub fn beta_cycle_step(n: usize) -> usize {
    gamma_cycle_step(n + 1)
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "src/c.rs",
        r#"
use crate::a::alpha_cycle_step;

pub fn gamma_cycle_step(n: usize) -> usize {
    if n == 0 { 0 } else { alpha_cycle_step(n - 1) }
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "src/util.rs",
        r#"
pub fn pure_leaf_helper(n: usize) -> usize {
    n.saturating_add(1)
}
"#,
    );

    let index = build_code_impact_from_dir(repo_dir.path(), None)
        .expect("build code impact index for cycle fixture");
    let report = compute_repo_hotspots(&index, 10);

    assert_eq!(
        report.total_files, 4,
        "expected exactly 4 indexed files, got {}",
        report.total_files
    );
    assert_eq!(
        report.circular_dependencies.len(),
        1,
        "expected exactly 1 Tarjan SCC cycle, got: {:?}",
        report.circular_dependencies
    );

    let cycle = &report.circular_dependencies[0];
    assert_eq!(
        cycle.files,
        ["src/a.rs", "src/b.rs", "src/c.rs"],
        "expected exact 3-file cycle [src/a.rs, src/b.rs, src/c.rs], got: {:?}",
        cycle.files
    );
    assert_eq!(
        cycle.edge_count, 3,
        "expected 3 directed edges inside the 3-file cycle, got {}",
        cycle.edge_count
    );
    assert!(
        report
            .circular_dependencies
            .iter()
            .all(|c| !c.files.iter().any(|f| f == "src/util.rs")),
        "acyclic leaf src/util.rs must NOT appear in any circular dependency: {:?}",
        report.circular_dependencies
    );
}

#[test]
fn e2e_minimal_test_selection_ranks_direct_before_transitive() {
    let repo_dir = tempdir().expect("create temp multi-language repo dir");

    write_repo_file(
        repo_dir.path(),
        "src/core.rs",
        r#"
pub fn compute_core_digest(input: &str) -> usize {
    input.len()
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "src/service.rs",
        r#"
use crate::core::compute_core_digest;

pub fn orchestrate_service_job(input: &str) -> usize {
    compute_core_digest(input) + 1
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "tests/core_test.rs",
        r#"
use panyaforge::core::compute_core_digest;

#[test]
fn check_core_digest() {
    assert_eq!(compute_core_digest("abc"), 3);
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "tests/service_test.rs",
        r#"
use panyaforge::service::orchestrate_service_job;

#[test]
fn check_service_job() {
    assert_eq!(orchestrate_service_job("abc"), 4);
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "tests/unrelated_test.rs",
        r#"
#[test]
fn check_standalone_arithmetic() {
    let sum = 2usize + 2;
    assert_eq!(sum, 4);
}
"#,
    );

    // Additional Python module + test to exercise multi-language repo indexing and isolation.
    write_repo_file(
        repo_dir.path(),
        "scripts/py_calc.py",
        r#"
def normalize_metric_bucket(value: int) -> int:
    return value * 2
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "tests/test_py_calc.py",
        r#"
from scripts.py_calc import normalize_metric_bucket


def test_normalize_metric_bucket():
    assert normalize_metric_bucket(3) == 6
"#,
    );

    let index = build_code_impact_from_dir(repo_dir.path(), None)
        .expect("build multi-language code impact index");

    let rust_report =
        recommend_tests_for_changed_files(&index, &["src/core.rs".to_string()], 3);
    assert_eq!(rust_report.resolved_files, ["src/core.rs"]);
    assert_eq!(rust_report.coverage_confidence, "high");

    let core_pos = rust_report
        .recommended_tests
        .iter()
        .position(|t| t.test_file == "tests/core_test.rs")
        .unwrap_or_else(|| {
            panic!(
                "expected tests/core_test.rs in recommended_tests, got: {:?}",
                rust_report.recommended_tests
            )
        });
    let service_pos = rust_report
        .recommended_tests
        .iter()
        .position(|t| t.test_file == "tests/service_test.rs")
        .unwrap_or_else(|| {
            panic!(
                "expected tests/service_test.rs in recommended_tests, got: {:?}",
                rust_report.recommended_tests
            )
        });

    assert!(
        core_pos < service_pos,
        "expected direct tests/core_test.rs (idx {core_pos}) to rank ahead of transitive tests/service_test.rs (idx {service_pos})"
    );
    assert_eq!(rust_report.recommended_tests[core_pos].min_hops, 1);
    assert_eq!(rust_report.recommended_tests[service_pos].min_hops, 2);
    assert!(
        !rust_report
            .recommended_tests
            .iter()
            .any(|t| t.test_file == "tests/unrelated_test.rs"),
        "unrelated_test.rs must be excluded from recommended_tests: {:?}",
        rust_report.recommended_tests
    );
    assert!(
        !rust_report
            .recommended_tests
            .iter()
            .any(|t| t.test_file == "tests/test_py_calc.py"),
        "unrelated Python test must be excluded when only src/core.rs changed: {:?}",
        rust_report.recommended_tests
    );
    assert!(
        rust_report
            .suggested_commands
            .iter()
            .any(|cmd| cmd == "cargo test --test core_test"),
        "expected suggested_commands to contain 'cargo test --test core_test', got: {:?}",
        rust_report.suggested_commands
    );

    // Also verify Python test selection on the same multi-language index.
    let py_report =
        recommend_tests_for_changed_files(&index, &["scripts/py_calc.py".to_string()], 3);
    assert_eq!(py_report.resolved_files, ["scripts/py_calc.py"]);
    assert_eq!(py_report.recommended_tests.len(), 1);
    assert_eq!(py_report.recommended_tests[0].test_file, "tests/test_py_calc.py");
    assert_eq!(py_report.recommended_tests[0].min_hops, 1);
    assert!(
        py_report
            .suggested_commands
            .iter()
            .any(|cmd| cmd == "python3 tests/test_py_calc.py"),
        "expected Python test command in suggested_commands, got: {:?}",
        py_report.suggested_commands
    );
}

#[test]
fn e2e_symbol_call_chain_tracer_finds_shortest_path_and_handles_unreachable() {
    let repo_dir = tempdir().expect("create temp call-chain repo dir");

    write_repo_file(
        repo_dir.path(),
        "src/repo.rs",
        r#"
pub fn fetch_record_from_storage(id: u64) -> String {
    format!("rec-{id}")
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "src/service.rs",
        r#"
use crate::repo::fetch_record_from_storage;

pub fn load_enriched_record(id: u64) -> String {
    fetch_record_from_storage(id)
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "src/api.rs",
        r#"
use crate::service::load_enriched_record;

pub fn serve_record_endpoint(id: u64) -> String {
    load_enriched_record(id)
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "src/island.rs",
        r#"
pub fn standalone_island_routine() -> bool {
    true
}
"#,
    );

    let index = build_code_impact_from_dir(repo_dir.path(), None)
        .expect("build code impact index for call-chain fixture");

    let chain = trace_symbol_call_chain(&index, "src/api.rs", "src/repo.rs", 5);
    assert!(
        chain.found,
        "expected directed path from src/api.rs to src/repo.rs"
    );
    assert_eq!(chain.hop_count, 2, "expected 2 hops, got {}", chain.hop_count);
    assert_eq!(chain.path.len(), 3, "expected 3 nodes in path, got {:?}", chain.path);
    assert_eq!(chain.path, ["src/api.rs", "src/service.rs", "src/repo.rs"]);
    assert_eq!(chain.edge_kinds.len(), 2);

    // Symbol-to-symbol tracing should resolve to the exact same shortest file chain.
    let by_symbol = trace_symbol_call_chain(
        &index,
        "serve_record_endpoint",
        "fetch_record_from_storage",
        5,
    );
    assert!(by_symbol.found);
    assert_eq!(by_symbol.hop_count, 2);
    assert_eq!(
        by_symbol.path,
        ["src/api.rs", "src/service.rs", "src/repo.rs"]
    );

    // Unreachable isolated module must return found == false with empty path.
    let unreachable = trace_symbol_call_chain(&index, "src/api.rs", "src/island.rs", 5);
    assert!(
        !unreachable.found,
        "expected no path from src/api.rs to isolated src/island.rs, got: {:?}",
        unreachable.path
    );
    assert_eq!(unreachable.hop_count, 0);
    assert!(unreachable.path.is_empty());
    assert!(unreachable.edge_kinds.is_empty());

    // Respect edge direction and max_hops bound.
    let reversed = trace_symbol_call_chain(&index, "src/repo.rs", "src/api.rs", 5);
    assert!(!reversed.found, "expected reverse direction to be unreachable");

    let hop_limited = trace_symbol_call_chain(&index, "src/api.rs", "src/repo.rs", 1);
    assert!(
        !hop_limited.found,
        "expected max_hops=1 to stop before 2-hop target"
    );
}

fn snapshot_dir_files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(dir).expect("read temp store directory") {
            let path = entry.expect("read temp store entry").path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let bytes = fs::read(&path).expect("read temp store file");
                files.insert(path, bytes);
            }
        }
    }
    files
}

#[test]
fn e2e_phase49_prospective_code_blast_recommends_tests_for_admin_only() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    let index = CodeImpactIndex {
        version: 1,
        built_at: "2026-12-27T00:00:00Z".to_string(),
        root_dir: Some("/repo".to_string()),
        files_indexed: vec!["src/engine.rs".to_string(), "tests/engine_test.rs".to_string()],
        edges: vec![CodeEdge {
            from_file: "tests/engine_test.rs".to_string(),
            to_file: "src/engine.rs".to_string(),
            relation: "tests".to_string(),
            symbol_or_ref: "engine".to_string(),
        }],
        ..CodeImpactIndex::default()
    };
    save_code_impact(&paths, &index).expect("persist seeded CodeImpactIndex");

    let before_snapshot = snapshot_dir_files(store_dir.path());
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "precondition: hippo_dual_graph.json must not exist before prospective prefetch"
    );
    assert!(
        !synaptic_weights_path(&paths).exists(),
        "precondition: synaptic_weights.json must not exist before prospective prefetch"
    );
    assert!(
        !paths.graph.join("graph.json").exists(),
        "precondition: graph.json must not exist before prospective prefetch"
    );

    let req = ProspectiveContextRequest {
        query: "engine impact and test coverage".to_string(),
        active_file: Some("src/engine.rs".to_string()),
        include_code_impact: true,
        include_workflows: false,
        ..ProspectiveContextRequest::default()
    };

    let unscoped = predict_next_context_scoped(&paths, &req, None)
        .expect("unscoped admin prospective prefetch should succeed");
    let unscoped_blast = unscoped
        .code_blast_hint
        .as_ref()
        .expect("expected code_blast_hint for unscoped admin caller");
    assert!(
        !unscoped_blast.omitted_for_scope,
        "unscoped admin caller must receive full code blast hint"
    );
    assert_eq!(unscoped_blast.target, "src/engine.rs");
    assert!(
        unscoped_blast
            .recommended_tests
            .iter()
            .any(|t| t == "tests/engine_test.rs"),
        "expected tests/engine_test.rs in recommended_tests, got {:?}",
        unscoped_blast.recommended_tests
    );

    let scoped = predict_next_context_scoped(&paths, &req, Some(&["default".to_string()]))
        .expect("scoped guest prospective prefetch should succeed");
    let scoped_blast = scoped
        .code_blast_hint
        .as_ref()
        .expect("expected auditable scope-omitted code_blast_hint for scoped caller");
    assert!(
        scoped_blast.omitted_for_scope,
        "scoped caller must omit repo-global code blast radius"
    );
    assert!(
        scoped_blast.recommended_tests.is_empty(),
        "scoped caller must receive empty recommended_tests, got {:?}",
        scoped_blast.recommended_tests
    );
    assert!(scoped_blast.direct_dependents.is_empty());
    assert!(scoped_blast.transitive_dependents.is_empty());
    assert!(
        !scoped.anticipatory_brief_en.contains("tests/engine_test.rs"),
        "scoped English brief must not leak repo-global test path"
    );
    assert!(
        !scoped.anticipatory_brief_th.contains("tests/engine_test.rs"),
        "scoped Thai brief must not leak repo-global test path"
    );

    let after_snapshot = snapshot_dir_files(store_dir.path());
    assert_eq!(
        after_snapshot, before_snapshot,
        "predict_next_context_scoped must perform zero disk writes"
    );
    assert!(!hippo_dual_graph_path(&paths).exists());
    assert!(!synaptic_weights_path(&paths).exists());
    assert!(!paths.graph.join("graph.json").exists());
}
