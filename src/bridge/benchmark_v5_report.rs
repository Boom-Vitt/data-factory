//! Markdown report renderer for the PanyaForge v5 Neuro-Hippocampal
//! 8-Architecture × 7-Category Benchmark Arena.

use super::benchmark::{ArchitectureMetrics, BeyondPaperBenchmarkReport};
use std::fmt::Write as _;

/// Renders a clean GitHub-Flavored Markdown leaderboard and 7-category
/// breakdown report for a Phase 47 8-architecture [`BeyondPaperBenchmarkReport`].
pub fn render_benchmark_v5_markdown(report: &BeyondPaperBenchmarkReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# PanyaForge v5 Neuro-Hippocampal 8-Architecture Benchmark Arena"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Benchmark ID**: `{}` | **Timestamp**: `{}`",
        report.benchmark_id, report.timestamp
    );
    let _ = writeln!(
        out,
        "- **Corpus**: {} docs | **Cases**: {} | **Top-K**: {} | **Winner**: `{}`",
        report.corpus_docs, report.total_cases, report.top_k, report.winner
    );
    let _ = writeln!(
        out,
        "- **PanyaForge v5 Gains**: vs BM25 `{:+.3}` | vs Hybrid RRF `{:+.3}` | vs GraphRAG `{:+.3}` | vs HippoRAG v1 `{:+.3}` | **vs HippoRAG v2 (ICML'25) `{:+.3}`** | **vs HippoRAG v3 (Predicted) `{:+.3}`**",
        report.panyaforge_vs_bm25_gain,
        report.panyaforge_vs_hybrid_gain,
        report.panyaforge_vs_graphrag_gain,
        report.panyaforge_vs_hipporag_v1_gain,
        report.panyaforge_vs_hipporag_v2_gain,
        report.panyaforge_vs_hipporag_v3_gain
    );

    let _ = writeln!(out);
    let _ = writeln!(out, "## Architecture Leaderboard — 8 Architectures");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Rank | Architecture | Overall | Recall@5 | MRR | NDCG@5 | Multi-Hop | Temporal | Proximity | Thematic | Assoc/CA3 | Continual | Causal | Faithfulness | P50 ms | P95 ms |"
    );
    let _ = writeln!(
        out,
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );

    let mut sorted: Vec<&ArchitectureMetrics> = report.architectures.iter().collect();
    sorted.sort_by(|a, b| {
        b.overall_score
            .total_cmp(&a.overall_score)
            .then_with(|| b.faithfulness.total_cmp(&a.faithfulness))
            .then_with(|| a.architecture.as_str().cmp(b.architecture.as_str()))
    });

    for (idx, row) in sorted.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.2} |",
            idx + 1,
            row.label,
            row.overall_score,
            row.recall_at_5,
            row.mrr,
            row.ndcg_at_5,
            row.multihop_accuracy,
            row.temporal_freshness_accuracy,
            row.proximity_precision,
            row.thematic_coverage,
            row.associative_synonym_accuracy,
            row.continual_conflict_accuracy,
            row.anticipatory_causal_accuracy,
            row.faithfulness,
            row.p50_latency_ms,
            row.p95_latency_ms,
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "## Category Breakdown — 7 Categories");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Category | Cases | BM25 | Dense | Hybrid RRF | GraphRAG | HippoRAG v1 | HippoRAG v2 | HippoRAG v3* | PanyaForge v5 |"
    );
    let _ = writeln!(
        out,
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );

    for cat in &report.category_breakdown {
        let _ = writeln!(
            out,
            "| `{}` | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
            cat.category.as_str(),
            cat.case_count,
            cat.bm25_plain,
            cat.dense_vector,
            cat.naive_hybrid_rrf,
            cat.graphrag_standard,
            cat.hipporag_ppr,
            cat.hipporag_v2,
            cat.hipporag_v3_predicted,
            cat.panyaforge_full_stack,
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "*Note:* `HippoRAG v3*` = Predicted HippoRAG v3 (Dual-Graph + Supernodes + Intent Conductance + Hub Inhibition, static single-wave)."
    );

    out
}

#[cfg(test)]
mod tests {
    use super::render_benchmark_v5_markdown;
    use crate::bridge::benchmark::{
        ArchitectureMetrics, BenchmarkArchitecture, BenchmarkCategory, BeyondPaperBenchmarkReport,
        CategoryBreakdown,
    };

    fn sample_arch(
        architecture: BenchmarkArchitecture,
        label: &str,
        overall_score: f64,
        faithfulness: f64,
    ) -> ArchitectureMetrics {
        ArchitectureMetrics {
            architecture,
            label: label.to_string(),
            recall_at_5: overall_score,
            mrr: overall_score - 0.02,
            ndcg_at_5: overall_score - 0.01,
            multihop_accuracy: overall_score,
            temporal_freshness_accuracy: overall_score,
            proximity_precision: overall_score,
            thematic_coverage: overall_score,
            associative_synonym_accuracy: overall_score,
            continual_conflict_accuracy: overall_score,
            anticipatory_causal_accuracy: overall_score,
            faithfulness,
            p50_latency_ms: 4.25,
            p95_latency_ms: 9.75,
            overall_score,
        }
    }

    fn sample_category(category: BenchmarkCategory, base: f64) -> CategoryBreakdown {
        CategoryBreakdown {
            category,
            case_count: 4,
            bm25_plain: base,
            dense_vector: base + 0.02,
            naive_hybrid_rrf: base + 0.05,
            graphrag_standard: base + 0.08,
            hipporag_ppr: base + 0.11,
            hipporag_v2: base + 0.15,
            hipporag_v3_predicted: base + 0.19,
            panyaforge_full_stack: base + 0.25,
        }
    }

    #[test]
    fn render_benchmark_v5_markdown_renders_8_architectures_and_7_categories() {
        let report = BeyondPaperBenchmarkReport {
            benchmark_id: "bench_v5_test".to_string(),
            timestamp: "2026-12-27T00:00:00Z".to_string(),
            corpus_docs: 42,
            total_cases: 28,
            top_k: 5,
            winner: "panyaforge_full_stack".to_string(),
            panyaforge_vs_bm25_gain: 0.350,
            panyaforge_vs_hybrid_gain: 0.240,
            panyaforge_vs_graphrag_gain: 0.190,
            panyaforge_vs_hipporag_v1_gain: 0.150,
            panyaforge_vs_hipporag_v2_gain: 0.100,
            panyaforge_vs_hipporag_v3_gain: 0.060,
            architectures: vec![
                sample_arch(BenchmarkArchitecture::Bm25Plain, "BM25 Plain", 0.58, 0.60),
                sample_arch(
                    BenchmarkArchitecture::DenseVector,
                    "Dense Vector",
                    0.62,
                    0.64,
                ),
                sample_arch(
                    BenchmarkArchitecture::NaiveHybridRrf,
                    "Naive Hybrid RRF",
                    0.69,
                    0.71,
                ),
                sample_arch(
                    BenchmarkArchitecture::GraphragStandard,
                    "GraphRAG Standard",
                    0.74,
                    0.75,
                ),
                sample_arch(
                    BenchmarkArchitecture::HipporagPpr,
                    "HippoRAG v1",
                    0.78,
                    0.80,
                ),
                sample_arch(
                    BenchmarkArchitecture::HipporagV2,
                    "HippoRAG v2 (ICML'25)",
                    0.83,
                    0.82,
                ),
                // Tie on overall_score with HippoRAG v2 to verify faithfulness desc tie-breaker.
                sample_arch(
                    BenchmarkArchitecture::HipporagV3Predicted,
                    "HippoRAG v3*",
                    0.83,
                    0.88,
                ),
                sample_arch(
                    BenchmarkArchitecture::PanyaforgeFullStack,
                    "PanyaForge v5 Full-Stack",
                    0.93,
                    0.95,
                ),
            ],
            category_breakdown: vec![
                sample_category(BenchmarkCategory::MultihopBridge, 0.60),
                sample_category(BenchmarkCategory::BitemporalEvolution, 0.58),
                sample_category(BenchmarkCategory::ProximityThaiCompound, 0.62),
                sample_category(BenchmarkCategory::ThematicAndCodeImpact, 0.59),
                sample_category(BenchmarkCategory::AssociativeSynonymMultihop, 0.55),
                sample_category(BenchmarkCategory::ContinualConflictRevision, 0.54),
                sample_category(BenchmarkCategory::AnticipatoryCausalSynthesis, 0.52),
            ],
            case_outcomes: Vec::new(),
            markdown_leaderboard: String::new(),
        };

        let md = render_benchmark_v5_markdown(&report);

        assert!(md.contains("# PanyaForge v5 Neuro-Hippocampal 8-Architecture Benchmark Arena"));
        assert!(md.contains("**Cases**: 28"));
        assert!(md.contains("vs BM25 `+0.350`"));
        assert!(md.contains("vs Hybrid RRF `+0.240`"));
        assert!(md.contains("vs GraphRAG `+0.190`"));
        assert!(md.contains("vs HippoRAG v1 `+0.150`"));
        assert!(md.contains("**vs HippoRAG v2 (ICML'25) `+0.100`**"));
        assert!(md.contains("**vs HippoRAG v3 (Predicted) `+0.060`**"));

        assert!(md.contains("## Architecture Leaderboard — 8 Architectures"));
        assert!(md.contains(
            "| Rank | Architecture | Overall | Recall@5 | MRR | NDCG@5 | Multi-Hop | Temporal | Proximity | Thematic | Assoc/CA3 | Continual | Causal | Faithfulness | P50 ms | P95 ms |"
        ));
        assert!(md.contains("| 1 | PanyaForge v5 Full-Stack | 0.930 |"));
        assert!(md.contains("| 2 | HippoRAG v3* | 0.830 |"));
        assert!(md.contains("| 3 | HippoRAG v2 (ICML'25) | 0.830 |"));
        assert!(md.contains("| 8 | BM25 Plain | 0.580 |"));

        assert!(md.contains("## Category Breakdown — 7 Categories"));
        assert!(md.contains(
            "| Category | Cases | BM25 | Dense | Hybrid RRF | GraphRAG | HippoRAG v1 | HippoRAG v2 | HippoRAG v3* | PanyaForge v5 |"
        ));

        for cat in [
            "multihop_bridge",
            "bitemporal_evolution",
            "proximity_thai_compound",
            "thematic_and_code_impact",
            "associative_synonym_multihop",
            "continual_conflict_revision",
            "anticipatory_causal_synthesis",
        ] {
            assert!(
                md.contains(&format!("| `{cat}` | 4 |")),
                "missing category row {cat}"
            );
        }

        assert!(md.contains("Predicted HippoRAG v3 (Dual-Graph + Supernodes + Intent Conductance + Hub Inhibition, static single-wave)"));
    }
}
