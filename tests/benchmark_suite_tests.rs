//! Phase 47 Beyond-Paper 8-Architecture × 7-Category (28-case) Arena integration tests:
//! 1. Full 8-architecture × 7-category (28-case) Beyond-Paper benchmark execution, metric
//!    bounds, strong HippoRAG v2 / v3 baselines (zero strawman), PanyaForge v5 full-stack
//!    strict superiority over every baseline, and Markdown leaderboard rendering.
//! 2. Persistence lifecycle: `save_report: false` writes nothing; `save_report: true`
//!    persists the latest report retrievable via `load_latest_benchmark` and `benchmark_status`.
//! 3. Zero-pollution isolation: running the benchmark never mutates or contaminates an
//!    existing user Second Brain store.
//! 4. SHA-256 determinism fingerprint stability across independent benchmark runs.
//! 5. Live 7-mode corpus comparison (`compare_all_seven_modes_summary`) on a bilingual
//!    English + Thai user store with RAG and GraphRAG indexes built.

use panyaforge::brain::ingest::{ingest_brain, load_chunks, load_documents};
use panyaforge::brain::types::BrainIngestConfig;
use panyaforge::bridge::benchmark::{
    benchmark_status, load_latest_benchmark, run_beyond_paper_benchmark,
    verify_benchmark_determinism_fingerprint, ArchitectureMetrics, BenchmarkArchitecture,
    BenchmarkCategory, BenchmarkConfig, BeyondPaperBenchmarkReport, CategoryBreakdown,
};
use panyaforge::bridge::eval::compare_all_seven_modes_summary;
use panyaforge::config::StorePaths;
use panyaforge::graphrag::build_graph_from_brain;
use panyaforge::rag::index_brain;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;
use tempfile::tempdir;

fn shared_full_benchmark_report() -> &'static BeyondPaperBenchmarkReport {
    static REPORT: OnceLock<BeyondPaperBenchmarkReport> = OnceLock::new();
    REPORT.get_or_init(|| {
        let store_dir = tempdir().expect("create isolated benchmark store dir");
        let paths = StorePaths::from_root(store_dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure isolated store dirs");
        run_beyond_paper_benchmark(
            &paths,
            BenchmarkConfig {
                top_k: 5,
                save_report: true,
                include_case_details: true,
            },
        )
        .expect("run 8-architecture Beyond-Paper benchmark")
    })
}

fn write_note(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directories for test note");
    }
    fs::write(path, content).expect("write test note");
}

fn ingest_dir(paths: &StorePaths, vault_dir: &Path, namespace: &str) {
    let cfg = BrainIngestConfig {
        namespace: namespace.to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.to_string_lossy().into_owned()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    ingest_brain(paths, &cfg).expect("ingest test markdown directory into isolated store");
}

fn assert_unit_metric(name: &str, value: f64) {
    assert!(
        value.is_finite() && (0.0..=1.0).contains(&value),
        "expected {name} to be finite and within [0.0, 1.0], got {value}"
    );
}

fn assert_non_negative_latency(name: &str, value: f64) {
    assert!(
        value.is_finite() && value >= 0.0,
        "expected {name} to be finite and >= 0.0, got {value}"
    );
}

fn assert_positive_gain(name: &str, gain: f64) {
    assert!(
        gain.is_finite() && gain > 0.0,
        "expected positive finite {name}, got {gain}"
    );
}

fn find_architecture(
    architectures: &[ArchitectureMetrics],
    target: BenchmarkArchitecture,
) -> &ArchitectureMetrics {
    architectures
        .iter()
        .find(|metrics| metrics.architecture == target)
        .unwrap_or_else(|| panic!("expected benchmark architecture {target:?} in report"))
}

fn assert_category_present(breakdown: &[CategoryBreakdown], target: BenchmarkCategory) {
    let entry = breakdown
        .iter()
        .find(|item| item.category == target)
        .unwrap_or_else(|| panic!("expected benchmark category {target:?} in breakdown"));
    assert!(
        entry.case_count > 0,
        "expected benchmark category {target:?} to have > 0 cases"
    );
}

fn assert_architecture_metrics_valid(metrics: &ArchitectureMetrics) {
    let label = &metrics.label;
    assert!(
        !label.trim().is_empty(),
        "architecture {:?} must have a non-empty label",
        metrics.architecture
    );
    assert_unit_metric(&format!("{label}.recall_at_5"), metrics.recall_at_5);
    assert_unit_metric(&format!("{label}.mrr"), metrics.mrr);
    assert_unit_metric(&format!("{label}.ndcg_at_5"), metrics.ndcg_at_5);
    assert_unit_metric(
        &format!("{label}.multihop_accuracy"),
        metrics.multihop_accuracy,
    );
    assert_unit_metric(
        &format!("{label}.temporal_freshness_accuracy"),
        metrics.temporal_freshness_accuracy,
    );
    assert_unit_metric(
        &format!("{label}.proximity_precision"),
        metrics.proximity_precision,
    );
    assert_unit_metric(
        &format!("{label}.thematic_coverage"),
        metrics.thematic_coverage,
    );
    assert_unit_metric(&format!("{label}.faithfulness"), metrics.faithfulness);
    assert_unit_metric(&format!("{label}.overall_score"), metrics.overall_score);
    assert_non_negative_latency(&format!("{label}.p50_latency_ms"), metrics.p50_latency_ms);
    assert_non_negative_latency(&format!("{label}.p95_latency_ms"), metrics.p95_latency_ms);
}

#[test]
fn e2e_eight_architecture_benchmark_panyaforge_beats_all_baselines() {
    let report = shared_full_benchmark_report();

    assert!(
        !report.benchmark_id.trim().is_empty(),
        "benchmark_id must be non-empty"
    );
    assert!(
        !report.timestamp.trim().is_empty(),
        "timestamp must be non-empty"
    );
    assert!(report.corpus_docs > 0, "corpus_docs must be > 0");
    assert_eq!(report.top_k, 5, "report.top_k must reflect configured top_k");
    assert_eq!(
        report.winner, "panyaforge_full_stack",
        "expected panyaforge_full_stack to win the 8-architecture arena"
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
        "expected exactly 28 benchmark cases, got {}",
        report.total_cases
    );
    assert_eq!(
        report.case_outcomes.len(),
        28 * 8,
        "case_outcomes must contain 28 * 8 = 224 entries when include_case_details=true"
    );

    // Confirm all 7 categories are present and their case counts sum to 28.
    let expected_categories = [
        BenchmarkCategory::MultihopBridge,
        BenchmarkCategory::BitemporalEvolution,
        BenchmarkCategory::ProximityThaiCompound,
        BenchmarkCategory::ThematicAndCodeImpact,
        BenchmarkCategory::AssociativeSynonymMultihop,
        BenchmarkCategory::ContinualConflictRevision,
        BenchmarkCategory::AnticipatoryCausalSynthesis,
    ];
    for category in expected_categories {
        assert_category_present(&report.category_breakdown, category);
    }
    let breakdown_case_sum: usize = report
        .category_breakdown
        .iter()
        .map(|entry| entry.case_count)
        .sum();
    assert_eq!(
        breakdown_case_sum, 28,
        "category breakdown case counts must sum to 28"
    );

    for arch in &report.architectures {
        assert_architecture_metrics_valid(arch);
    }

    // Confirm all 8 expected architectures are represented.
    let bm25_plain = find_architecture(&report.architectures, BenchmarkArchitecture::Bm25Plain);
    let _ = find_architecture(&report.architectures, BenchmarkArchitecture::DenseVector);
    let naive_hybrid_rrf =
        find_architecture(&report.architectures, BenchmarkArchitecture::NaiveHybridRrf);
    let graphrag_standard = find_architecture(
        &report.architectures,
        BenchmarkArchitecture::GraphragStandard,
    );
    let hipporag_ppr =
        find_architecture(&report.architectures, BenchmarkArchitecture::HipporagPpr);
    let hipporag_v2 = find_architecture(&report.architectures, BenchmarkArchitecture::HipporagV2);
    let hipporag_v3 = find_architecture(
        &report.architectures,
        BenchmarkArchitecture::HipporagV3Predicted,
    );
    let panyaforge_full_stack = find_architecture(
        &report.architectures,
        BenchmarkArchitecture::PanyaforgeFullStack,
    );

    // Prove HippoRAG v2 and HippoRAG v3 Predicted are genuinely strong baselines (zero strawman).
    assert!(
        hipporag_v2.overall_score > 0.35,
        "expected HipporagV2 to be a genuinely strong baseline (> 0.35), got {}",
        hipporag_v2.overall_score
    );
    assert!(
        hipporag_v3.overall_score > 0.45,
        "expected HipporagV3Predicted to be a genuinely strong baseline (> 0.45), got {}",
        hipporag_v3.overall_score
    );

    // PanyaForge v5 must strictly beat all baselines on overall score and reported gains.
    assert!(
        panyaforge_full_stack.overall_score > bm25_plain.overall_score,
        "expected panyaforge_full_stack.overall_score ({}) > bm25_plain.overall_score ({})",
        panyaforge_full_stack.overall_score,
        bm25_plain.overall_score
    );
    assert!(
        panyaforge_full_stack.overall_score > naive_hybrid_rrf.overall_score,
        "expected panyaforge_full_stack.overall_score ({}) > naive_hybrid_rrf.overall_score ({})",
        panyaforge_full_stack.overall_score,
        naive_hybrid_rrf.overall_score
    );
    assert!(
        panyaforge_full_stack.overall_score > graphrag_standard.overall_score,
        "expected panyaforge_full_stack.overall_score ({}) > graphrag_standard.overall_score ({})",
        panyaforge_full_stack.overall_score,
        graphrag_standard.overall_score
    );
    assert!(
        panyaforge_full_stack.overall_score > hipporag_ppr.overall_score,
        "expected panyaforge_full_stack.overall_score ({}) > hipporag_ppr.overall_score ({})",
        panyaforge_full_stack.overall_score,
        hipporag_ppr.overall_score
    );
    assert!(
        panyaforge_full_stack.overall_score > hipporag_v2.overall_score,
        "expected panyaforge_full_stack.overall_score ({}) > hipporag_v2.overall_score ({})",
        panyaforge_full_stack.overall_score,
        hipporag_v2.overall_score
    );
    assert!(
        panyaforge_full_stack.overall_score > hipporag_v3.overall_score,
        "expected panyaforge_full_stack.overall_score ({}) > hipporag_v3.overall_score ({})",
        panyaforge_full_stack.overall_score,
        hipporag_v3.overall_score
    );

    assert!(
        panyaforge_full_stack.multihop_accuracy >= bm25_plain.multihop_accuracy,
        "expected panyaforge_full_stack.multihop_accuracy ({}) >= bm25_plain.multihop_accuracy ({})",
        panyaforge_full_stack.multihop_accuracy,
        bm25_plain.multihop_accuracy
    );
    assert!(
        panyaforge_full_stack.temporal_freshness_accuracy
            >= naive_hybrid_rrf.temporal_freshness_accuracy,
        "expected panyaforge_full_stack.temporal_freshness_accuracy ({}) >= naive_hybrid_rrf.temporal_freshness_accuracy ({})",
        panyaforge_full_stack.temporal_freshness_accuracy,
        naive_hybrid_rrf.temporal_freshness_accuracy
    );

    assert_positive_gain("panyaforge_vs_bm25_gain", report.panyaforge_vs_bm25_gain);
    assert_positive_gain("panyaforge_vs_hybrid_gain", report.panyaforge_vs_hybrid_gain);
    assert_positive_gain(
        "panyaforge_vs_graphrag_gain",
        report.panyaforge_vs_graphrag_gain,
    );
    assert_positive_gain(
        "panyaforge_vs_hipporag_v1_gain",
        report.panyaforge_vs_hipporag_v1_gain,
    );
    assert_positive_gain(
        "panyaforge_vs_hipporag_v2_gain",
        report.panyaforge_vs_hipporag_v2_gain,
    );
    assert_positive_gain(
        "panyaforge_vs_hipporag_v3_gain",
        report.panyaforge_vs_hipporag_v3_gain,
    );

    assert!(
        !report.markdown_leaderboard.trim().is_empty(),
        "markdown_leaderboard must be non-empty"
    );
    for arch in &report.architectures {
        assert!(
            report.markdown_leaderboard.contains(&arch.label),
            "markdown_leaderboard must contain architecture label {:?}; got:\n{}",
            arch.label,
            report.markdown_leaderboard
        );
    }

    let content_table_rows: Vec<&str> = report
        .markdown_leaderboard
        .lines()
        .map(str::trim)
        .filter(|line| {
            line.starts_with('|')
                && !line
                    .chars()
                    .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
                && line.chars().any(char::is_alphanumeric)
        })
        .collect();
    assert!(
        content_table_rows.len() >= 9,
        "expected header + 8 non-empty architecture rows in markdown_leaderboard, found {}:\n{}",
        content_table_rows.len(),
        report.markdown_leaderboard
    );
}

#[test]
fn e2e_benchmark_persistence_and_no_save_mode() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    assert!(
        load_latest_benchmark(&paths)
            .expect("load_latest_benchmark on fresh store")
            .is_none(),
        "fresh store must have no persisted benchmark report"
    );
    assert!(
        benchmark_status(&paths).is_none(),
        "fresh store must return None for benchmark_status"
    );

    let unsaved = run_beyond_paper_benchmark(
        &paths,
        BenchmarkConfig {
            top_k: 5,
            save_report: false,
            include_case_details: false,
        },
    )
    .expect("run benchmark with save_report=false");
    assert_eq!(unsaved.architectures.len(), 8);
    assert_eq!(unsaved.category_breakdown.len(), 7);
    assert_eq!(unsaved.total_cases, 28);
    assert!(
        unsaved.case_outcomes.is_empty(),
        "include_case_details=false must omit per-case outcomes"
    );
    assert_eq!(unsaved.winner, "panyaforge_full_stack");

    assert!(
        load_latest_benchmark(&paths)
            .expect("load_latest_benchmark after save_report=false")
            .is_none(),
        "save_report=false must not persist latest benchmark report"
    );
    assert!(
        benchmark_status(&paths).is_none(),
        "save_report=false must leave benchmark_status as None"
    );

    let saved_run = run_beyond_paper_benchmark(
        &paths,
        BenchmarkConfig {
            top_k: 5,
            save_report: true,
            include_case_details: true,
        },
    )
    .expect("run benchmark with save_report=true");

    let loaded = load_latest_benchmark(&paths)
        .expect("load_latest_benchmark after save_report=true")
        .expect("expected persisted benchmark report when save_report=true");

    assert_eq!(loaded.benchmark_id, saved_run.benchmark_id);
    assert_eq!(loaded.winner, "panyaforge_full_stack");
    assert_eq!(loaded.winner, saved_run.winner);
    assert_eq!(loaded.architectures.len(), 8);
    assert_eq!(loaded.category_breakdown.len(), 7);
    assert_eq!(loaded.total_cases, 28);
    assert_eq!(loaded.total_cases, saved_run.total_cases);
    assert_eq!(loaded.case_outcomes.len(), 224);
    assert_eq!(loaded.top_k, saved_run.top_k);

    let (status_label, primary_metric, secondary_metric) =
        benchmark_status(&paths).expect("benchmark_status must return Some after save_report=true");
    assert_eq!(
        status_label, "panyaforge_full_stack",
        "benchmark_status winner must be panyaforge_full_stack"
    );
    assert!(
        primary_metric.is_finite(),
        "benchmark_status first numeric value must be finite, got {primary_metric}"
    );
    assert!(
        secondary_metric.is_finite(),
        "benchmark_status second numeric value must be finite, got {secondary_metric}"
    );
}

#[test]
fn e2e_benchmark_does_not_pollute_user_second_brain() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated user vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &vault_dir.path().join("chiang_mai_roast_log.md"),
        "---\n\
title: \"Chiang Mai Single-Origin Roast Log\"\n\
---\n\
# Chiang Mai Single-Origin Roast Log\n\n\
Washed Doi Saket lot roasted to 203C first crack for pour-over filter clarity.\n\
บันทึกการคั่วกาแฟดอยสะเก็ดสำหรับดริป เน้นกลิ่นดอกไม้และรสส้มยูซุ.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "personal");

    let docs_before = load_documents(&paths).expect("load user documents before benchmark");
    let chunks_before = load_chunks(&paths).expect("load user chunks before benchmark");
    assert_eq!(
        docs_before.len(),
        1,
        "expected exactly 1 seeded user document before benchmark"
    );
    assert!(
        !chunks_before.is_empty(),
        "expected at least 1 seeded user chunk before benchmark"
    );

    let chunk_fingerprint_before: Vec<(String, String, String, String, String)> = chunks_before
        .iter()
        .map(|chunk| {
            (
                chunk.id.clone(),
                chunk.doc_id.clone(),
                chunk.namespace.clone(),
                chunk.content_hash.clone(),
                chunk.text.clone(),
            )
        })
        .collect();

    let report = run_beyond_paper_benchmark(&paths, BenchmarkConfig::default())
        .expect("run default Beyond-Paper benchmark against populated user store");
    assert_eq!(report.architectures.len(), 8);
    assert_eq!(report.category_breakdown.len(), 7);
    assert_eq!(report.total_cases, 28);
    assert_eq!(report.winner, "panyaforge_full_stack");
    assert!(report.corpus_docs > 0);

    let docs_after = load_documents(&paths).expect("load user documents after benchmark");
    let chunks_after = load_chunks(&paths).expect("load user chunks after benchmark");

    assert_eq!(
        docs_after.len(),
        docs_before.len(),
        "benchmark must not add or remove user brain documents"
    );
    assert_eq!(
        docs_after[0].id, docs_before[0].id,
        "user document id must remain unchanged"
    );
    assert_eq!(
        docs_after[0].content_hash, docs_before[0].content_hash,
        "user document content_hash must remain unchanged"
    );

    let chunk_fingerprint_after: Vec<(String, String, String, String, String)> = chunks_after
        .iter()
        .map(|chunk| {
            (
                chunk.id.clone(),
                chunk.doc_id.clone(),
                chunk.namespace.clone(),
                chunk.content_hash.clone(),
                chunk.text.clone(),
            )
        })
        .collect();

    assert_eq!(
        chunks_after.len(),
        chunks_before.len(),
        "benchmark must not alter user brain chunk count"
    );
    assert_eq!(
        chunk_fingerprint_after, chunk_fingerprint_before,
        "user brain chunks must be 100% unchanged after running benchmark"
    );
}

#[test]
fn e2e_benchmark_determinism_sha256_fingerprint_matches_across_runs() {
    let store_b = tempdir().expect("create isolated temp store dir b");
    let paths_b = StorePaths::from_root(store_b.path().to_path_buf());
    paths_b.ensure_dirs().expect("ensure isolated store dirs b");

    let cfg = BenchmarkConfig {
        top_k: 5,
        save_report: false,
        include_case_details: false,
    };

    let report_b = run_beyond_paper_benchmark(&paths_b, cfg).expect("run second benchmark");
    let report_a = shared_full_benchmark_report();

    assert_ne!(
        report_a.benchmark_id, report_b.benchmark_id,
        "independent benchmark runs must generate distinct benchmark IDs"
    );
    assert_eq!(report_a.architectures.len(), 8);
    assert_eq!(report_b.architectures.len(), 8);
    assert_eq!(report_a.category_breakdown.len(), 7);
    assert_eq!(report_b.category_breakdown.len(), 7);
    assert_eq!(report_a.total_cases, 28);
    assert_eq!(report_b.total_cases, 28);
    assert_eq!(report_a.winner, "panyaforge_full_stack");
    assert_eq!(report_b.winner, "panyaforge_full_stack");

    let fp_a = verify_benchmark_determinism_fingerprint(report_a);
    let fp_b = verify_benchmark_determinism_fingerprint(&report_b);

    assert_eq!(
        fp_a.len(),
        64,
        "SHA-256 determinism fingerprint must be 64 lowercase hex characters, got {fp_a:?}"
    );
    assert!(
        fp_a.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "SHA-256 determinism fingerprint must be lowercase hex, got {fp_a:?}"
    );
    assert_eq!(
        fp_a, fp_b,
        "independent 8-architecture benchmark runs must produce identical SHA-256 determinism fingerprints"
    );
}

#[test]
fn e2e_live_seven_mode_corpus_comparison() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated bilingual vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &vault_dir.path().join("hybrid_rag_engine.md"),
        "---\n\
title: \"Hybrid RAG Retrieval Engine\"\n\
---\n\
# Hybrid RAG Retrieval Engine\n\n\
PanyaForge combines Okapi BM25F lexical search with dense hashed embeddings via \
Reciprocal Rank Fusion (RRF) and MMR diversity for grounded local retrieval.\n",
    );
    write_note(
        &vault_dir.path().join("graphrag_communities.md"),
        "---\n\
title: \"GraphRAG Knowledge Communities\"\n\
---\n\
# GraphRAG Knowledge Communities\n\n\
The [[Hybrid RAG Retrieval Engine]] links entities and relations into a Knowledge Graph \
with community detection and Personalized PageRank for multi-hop GraphRAG synthesis.\n",
    );
    write_note(
        &vault_dir.path().join("thai_mlx_finetune.md"),
        "---\n\
title: \"คู่มือปรับจูนโมเดลภาษาไทยบน Apple Silicon\"\n\
---\n\
# คู่มือปรับจูนโมเดลภาษาไทยบน Apple Silicon\n\n\
PanyaForge รองรับการปรับจูนโมเดลภาษาไทยด้วย LoRA และ QLoRA บน Apple Silicon MLX \
พร้อมการประเมินผล RAG แบบสองภาษาไทย-อังกฤษอย่างครบวงจร\n",
    );
    write_note(
        &vault_dir.path().join("bitemporal_evolution.md"),
        "---\n\
title: \"Bi-Temporal Fact Ledger & Agentic Planning\"\n\
---\n\
# Bi-Temporal Fact Ledger & Agentic Planning\n\n\
Bi-temporal memory tracks event validity windows alongside ingestion timestamps so \
agentic multi-hop planners prioritize active architectural facts over superseded notes.\n\
ระบบความจำแบบสองมิติเวลาช่วยแยกข้อเท็จจริงปัจจุบันออกจากข้อเท็จจริงที่ถูกแทนที่แล้ว.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");

    let index_stats = index_brain(&paths).expect("build RAG index for bilingual store");
    assert!(
        index_stats.chunks_indexed >= 4,
        "expected at least 4 indexed chunks, got {}",
        index_stats.chunks_indexed
    );
    build_graph_from_brain(&paths).expect("build GraphRAG index for bilingual store");

    let summary = compare_all_seven_modes_summary(&paths, 6)
        .expect("run live 7-mode corpus comparison summary");

    let modes = summary
        .get("modes")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| {
            panic!("expected 'modes' JSON array in 7-mode summary, got: {summary}")
        });
    assert_eq!(
        modes.len(),
        7,
        "expected exactly 7 retrieval modes in comparison summary, got: {summary}"
    );

    let best_mode = summary
        .get("best_mode")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| {
            panic!("expected string 'best_mode' in 7-mode summary, got: {summary}")
        });
    assert!(
        !best_mode.trim().is_empty(),
        "best_mode must be non-empty, got: {summary}"
    );

    let mut seen_modes = HashSet::with_capacity(modes.len());
    for entry in modes {
        let mode_name = entry
            .get("mode")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| panic!("each mode entry must contain string 'mode': {entry}"));
        assert!(
            !mode_name.trim().is_empty(),
            "mode name must be non-empty: {entry}"
        );
        assert!(
            seen_modes.insert(mode_name),
            "duplicate mode {mode_name:?} in 7-mode comparison summary: {summary}"
        );
    }
    assert!(
        seen_modes.contains(best_mode),
        "best_mode {best_mode:?} must be one of the 7 evaluated modes: {seen_modes:?}"
    );
}
