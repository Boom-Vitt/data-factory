//! Second Brain ↔ Data Factory & Inference Bridge.
//!
//! Bridges the local Second Brain knowledge base with the data factory and
//! inference serving layers:
//! - [`benchmark`]: reproducible PanyaForge v5 8-Architecture Benchmark Arena
//!   comparing baselines and HippoRAG v1/v2/Predicted v3 head-to-head against
//!   PanyaForge v5 across 7 categories (`benchmark_v5_*` corpus, cases, runners,
//!   and Markdown report modules).
//! - [`datasets`]: exports Second Brain knowledge into fine-tuning datasets.
//! - [`eval`]: generates and evaluates RAG self-evaluation cases.
//! - [`flywheel`]: closed-loop retrieval feedback, hard-negative mining, and A/B regression gate.
//! - [`proxy`]: OpenAI-compatible RAG/GraphRAG proxy with 6 Beyond-Paper virtual
//!   models (`panyaforge-agentic`, `panyaforge-raptor`, `panyaforge-architect`,
//!   `panyaforge-budget`, `panyaforge-hippo`, and `panyaforge-prospective`) plus
//!   core brain/RAG aliases, routing requests to validated upstream inference engines.

pub mod benchmark;
pub mod benchmark_v5_cases;
pub mod benchmark_v5_corpus;
pub mod benchmark_v5_report;
pub mod benchmark_v5_runners;
pub mod datasets;
pub mod eval;
pub mod eval_v6;
pub mod flywheel;
pub mod proxy;

pub use benchmark::{
    benchmark_status, load_latest_benchmark, render_benchmark_markdown, run_beyond_paper_benchmark,
    ArchitectureMetrics, BenchmarkArchitecture, BenchmarkCaseOutcome, BenchmarkCategory,
    BenchmarkConfig, BeyondPaperBenchmarkReport, CategoryBreakdown,
};
pub use datasets::{
    export_all_brain_datasets, export_brain_dataset, export_full_second_brain_suite,
    export_mcp_tool_calling_dataset, FullSecondBrainSuiteReport,
};
pub use eval::{
    compare_retrieval_modes, diagnose_eval_report, evaluate_rag_cases, generate_self_eval_cases,
    EvalDiagnostic,
};
pub use flywheel::{
    flywheel_counts, list_flywheel_ledger, list_flywheel_ledger_scoped, list_retrieval_feedback,
    list_retrieval_feedback_scoped, log_retrieval_feedback, log_retrieval_feedback_scoped,
    mine_hard_negatives_from_feedback, mine_hard_negatives_scoped, run_flywheel_cycle,
    CorrectionDpoPair, FeedbackKind, FlywheelCycleReport, FlywheelLedgerEntry, FlywheelRunConfig,
    HardNegativeTriplet, LogFeedbackRequest, MinedFlywheelData, RetrievalFeedbackEvent,
    RetrievalSftSample,
};
pub use proxy::{
    build_augmented_messages, contextualize_followup_query, discover_local_upstream_url,
    handle_chat_completions, list_proxy_models, resolve_mode_from_model_alias,
    validate_upstream_url,
};
