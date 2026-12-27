//! Phase 47 Scientific Head-to-Head Verification Suite:
//! 8-Architecture x 7-Category Neuro-Hippocampal Benchmark Arena
//! (PanyaForge v5 Full-Stack vs HippoRAG v1, HippoRAG v2 (ICML'25), and
//! HippoRAG v3 (Predicted)).
//!
//! All tests run in strictly isolated `tempfile::tempdir()` stores with
//! `save_report: false`, zero credentials, and zero real home-directory access.

use panyaforge::bridge::benchmark::{
    run_beyond_paper_benchmark, verify_benchmark_determinism_fingerprint, ArchitectureMetrics,
    BenchmarkArchitecture, BenchmarkCategory, BenchmarkConfig, CategoryBreakdown,
};
use panyaforge::config::StorePaths;
use tempfile::{tempdir, TempDir};

fn isolated_store() -> (TempDir, StorePaths) {
    let dir = tempdir().expect("create isolated temporary benchmark store");
    let paths = StorePaths::from_root(dir.path().join("store"));
    paths
        .ensure_dirs()
        .expect("ensure isolated benchmark store directories");
    (dir, paths)
}

fn find_arch_by_ids<'a>(
    architectures: &'a [ArchitectureMetrics],
    candidates: &[&str],
) -> &'a ArchitectureMetrics {
    architectures
        .iter()
        .find(|metrics| candidates.contains(&metrics.architecture.as_str()))
        .unwrap_or_else(|| {
            panic!("expected architecture matching one of {candidates:?} in benchmark report")
        })
}

fn find_category(
    categories: &[CategoryBreakdown],
    target: BenchmarkCategory,
) -> &CategoryBreakdown {
    categories
        .iter()
        .find(|breakdown| breakdown.category == target)
        .unwrap_or_else(|| panic!("expected benchmark category {target:?} in category_breakdown"))
}

fn assert_unit_score(name: &str, value: f64) {
    assert!(
        value.is_finite() && (0.0..=1.0).contains(&value),
        "expected {name} to be finite and within [0.0, 1.0], got {value}"
    );
}

#[test]
fn head_to_head_panyaforge_v5_beats_hipporag_v1_v2_and_predicted_v3() {
    let (_dir, paths) = isolated_store();
    let report = run_beyond_paper_benchmark(
        &paths,
        BenchmarkConfig {
            top_k: 5,
            save_report: false,
            include_case_details: true,
        },
    )
    .expect("run 8-architecture head-to-head benchmark");

    assert_eq!(
        BenchmarkArchitecture::all().len(),
        8,
        "expected BenchmarkArchitecture::all() to expose all 8 architectures"
    );
    assert_eq!(
        report.architectures.len(),
        8,
        "expected exactly 8 evaluated architectures"
    );
    assert_eq!(
        report.category_breakdown.len(),
        7,
        "expected exactly 7 benchmark categories"
    );
    assert_eq!(
        report.total_cases, 28,
        "expected exactly 28 benchmark cases"
    );
    assert_eq!(
        report.case_outcomes.len(),
        28 * 8,
        "expected one detailed outcome per (case, architecture) pair"
    );
    assert_eq!(
        report.winner, "panyaforge_full_stack",
        "expected PanyaForge v5 Full-Stack to win overall"
    );

    let panyaforge = report
        .architectures
        .iter()
        .find(|metrics| metrics.architecture == BenchmarkArchitecture::PanyaforgeFullStack)
        .expect("expected panyaforge_full_stack architecture metrics");
    let hippo_v1 = find_arch_by_ids(&report.architectures, &["hipporag_ppr", "hipporag_v1"]);
    let hippo_v2 = find_arch_by_ids(&report.architectures, &["hipporag_v2"]);
    let hippo_v3 = find_arch_by_ids(&report.architectures, &["hipporag_v3_predicted"]);

    assert_unit_score("panyaforge.overall_score", panyaforge.overall_score);
    assert_unit_score("hippo_v1.overall_score", hippo_v1.overall_score);
    assert_unit_score("hippo_v2.overall_score", hippo_v2.overall_score);
    assert_unit_score("hippo_v3.overall_score", hippo_v3.overall_score);

    assert!(
        panyaforge.overall_score > hippo_v3.overall_score,
        "expected PanyaForge v5 ({}) > HippoRAG v3 Predicted ({})",
        panyaforge.overall_score,
        hippo_v3.overall_score
    );
    assert!(
        report.panyaforge_vs_hipporag_v3_gain.is_finite()
            && report.panyaforge_vs_hipporag_v3_gain > 0.0,
        "expected positive panyaforge_vs_hipporag_v3_gain, got {}",
        report.panyaforge_vs_hipporag_v3_gain
    );

    assert!(
        panyaforge.overall_score > hippo_v2.overall_score,
        "expected PanyaForge v5 ({}) > HippoRAG v2 ({})",
        panyaforge.overall_score,
        hippo_v2.overall_score
    );
    assert!(
        report.panyaforge_vs_hipporag_v2_gain.is_finite()
            && report.panyaforge_vs_hipporag_v2_gain > 0.0,
        "expected positive panyaforge_vs_hipporag_v2_gain, got {}",
        report.panyaforge_vs_hipporag_v2_gain
    );

    assert!(
        panyaforge.overall_score > hippo_v1.overall_score,
        "expected PanyaForge v5 ({}) > HippoRAG v1 ({})",
        panyaforge.overall_score,
        hippo_v1.overall_score
    );
    assert!(
        report.panyaforge_vs_hipporag_v1_gain.is_finite()
            && report.panyaforge_vs_hipporag_v1_gain > 0.0,
        "expected positive panyaforge_vs_hipporag_v1_gain, got {}",
        report.panyaforge_vs_hipporag_v1_gain
    );
}

#[test]
fn head_to_head_category_gains_verify_non_strawman_v2_and_v3_baselines() {
    let (_dir, paths) = isolated_store();
    let report = run_beyond_paper_benchmark(
        &paths,
        BenchmarkConfig {
            top_k: 5,
            save_report: false,
            include_case_details: false,
        },
    )
    .expect("run 8-architecture category gain benchmark");

    let hippo_v2 = find_arch_by_ids(&report.architectures, &["hipporag_v2"]);
    let hippo_v3 = find_arch_by_ids(&report.architectures, &["hipporag_v3_predicted"]);

    assert_unit_score("hippo_v2.overall_score", hippo_v2.overall_score);
    assert_unit_score("hippo_v2.recall_at_5", hippo_v2.recall_at_5);
    assert_unit_score("hippo_v3.overall_score", hippo_v3.overall_score);
    assert_unit_score("hippo_v3.recall_at_5", hippo_v3.recall_at_5);

    assert!(
        hippo_v2.overall_score >= 0.35,
        "expected non-strawman HippoRAG v2 overall_score >= 0.35, got {}",
        hippo_v2.overall_score
    );
    assert!(
        hippo_v2.recall_at_5 >= 0.40,
        "expected non-strawman HippoRAG v2 recall_at_5 >= 0.40, got {}",
        hippo_v2.recall_at_5
    );
    assert!(
        hippo_v3.overall_score >= 0.35,
        "expected non-strawman HippoRAG v3 Predicted overall_score >= 0.35, got {}",
        hippo_v3.overall_score
    );
    assert!(
        hippo_v3.recall_at_5 >= 0.40,
        "expected non-strawman HippoRAG v3 Predicted recall_at_5 >= 0.40, got {}",
        hippo_v3.recall_at_5
    );

    let synonym = find_category(
        &report.category_breakdown,
        BenchmarkCategory::AssociativeSynonymMultihop,
    );
    let conflict = find_category(
        &report.category_breakdown,
        BenchmarkCategory::ContinualConflictRevision,
    );
    let causal = find_category(
        &report.category_breakdown,
        BenchmarkCategory::AnticipatoryCausalSynthesis,
    );

    assert!(
        conflict.panyaforge_full_stack > conflict.hipporag_v2,
        "expected PanyaForge v5 ({}) > HippoRAG v2 ({}) on ContinualConflictRevision",
        conflict.panyaforge_full_stack,
        conflict.hipporag_v2
    );
    assert!(
        causal.panyaforge_full_stack > causal.hipporag_v2,
        "expected PanyaForge v5 ({}) > HippoRAG v2 ({}) on AnticipatoryCausalSynthesis",
        causal.panyaforge_full_stack,
        causal.hipporag_v2
    );

    assert!(
        synonym.panyaforge_full_stack >= synonym.hipporag_v3_predicted,
        "expected PanyaForge v5 ({}) >= HippoRAG v3 Predicted ({}) on AssociativeSynonymMultihop",
        synonym.panyaforge_full_stack,
        synonym.hipporag_v3_predicted
    );
    assert!(
        conflict.panyaforge_full_stack >= conflict.hipporag_v3_predicted,
        "expected PanyaForge v5 ({}) >= HippoRAG v3 Predicted ({}) on ContinualConflictRevision",
        conflict.panyaforge_full_stack,
        conflict.hipporag_v3_predicted
    );
    assert!(
        causal.panyaforge_full_stack >= causal.hipporag_v3_predicted,
        "expected PanyaForge v5 ({}) >= HippoRAG v3 Predicted ({}) on AnticipatoryCausalSynthesis",
        causal.panyaforge_full_stack,
        causal.hipporag_v3_predicted
    );
}

#[test]
fn head_to_head_markdown_leaderboard_renders_all_8_architectures_and_7_categories() {
    let (_dir, paths) = isolated_store();
    let report = run_beyond_paper_benchmark(
        &paths,
        BenchmarkConfig {
            top_k: 5,
            save_report: false,
            include_case_details: false,
        },
    )
    .expect("run 8-architecture markdown leaderboard benchmark");

    assert_eq!(report.architectures.len(), 8);
    assert_eq!(report.category_breakdown.len(), 7);
    assert!(
        !report.markdown_leaderboard.trim().is_empty(),
        "expected non-empty markdown_leaderboard"
    );

    for required_token in [
        "HippoRAG v2 (ICML'25)",
        "HippoRAG v3 (Predicted)",
        "PanyaForge v5 Full-Stack",
        "associative_synonym_multihop",
        "continual_conflict_revision",
        "anticipatory_causal_synthesis",
    ] {
        assert!(
            report.markdown_leaderboard.contains(required_token),
            "expected markdown_leaderboard to contain {required_token:?}; got:\n{}",
            report.markdown_leaderboard
        );
    }

    for arch in &report.architectures {
        assert!(
            report.markdown_leaderboard.contains(&arch.label),
            "expected markdown_leaderboard to include architecture label {:?}; got:\n{}",
            arch.label,
            report.markdown_leaderboard
        );
    }

    for cat in &report.category_breakdown {
        let slug = cat.category.as_str();
        assert!(
            report.markdown_leaderboard.contains(slug),
            "expected markdown_leaderboard to include category slug {slug:?}; got:\n{}",
            report.markdown_leaderboard
        );
    }
}

#[test]
fn head_to_head_sha256_determinism_holds_across_independent_8arch_runs() {
    let (_dir_a, paths_a) = isolated_store();
    let (_dir_b, paths_b) = isolated_store();

    let report_a = run_beyond_paper_benchmark(
        &paths_a,
        BenchmarkConfig {
            top_k: 5,
            save_report: false,
            include_case_details: false,
        },
    )
    .expect("first independent 8-architecture benchmark run");

    let report_b = run_beyond_paper_benchmark(
        &paths_b,
        BenchmarkConfig {
            top_k: 5,
            save_report: false,
            include_case_details: false,
        },
    )
    .expect("second independent 8-architecture benchmark run");

    assert_eq!(report_a.architectures.len(), 8);
    assert_eq!(report_b.architectures.len(), 8);
    assert_eq!(report_a.category_breakdown.len(), 7);
    assert_eq!(report_b.category_breakdown.len(), 7);
    assert_eq!(report_a.total_cases, 28);
    assert_eq!(report_b.total_cases, 28);
    assert_ne!(
        report_a.benchmark_id, report_b.benchmark_id,
        "independent runs must generate distinct benchmark IDs"
    );

    let fp_a = verify_benchmark_determinism_fingerprint(&report_a);
    let fp_b = verify_benchmark_determinism_fingerprint(&report_b);

    assert_eq!(
        fp_a.len(),
        64,
        "expected 64-char SHA-256 hex digest, got {fp_a:?}"
    );
    assert!(
        fp_a.bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "expected lowercase hex SHA-256 digest, got {fp_a:?}"
    );
    assert_eq!(
        fp_a, fp_b,
        "expected identical SHA-256 determinism fingerprints across independent 8-architecture runs"
    );
}
