//! Second Brain ↔ Data Factory & Inference Bridge.
//!
//! Bridges the local Second Brain knowledge base with the data factory and
//! inference serving layers:
//! - [`datasets`]: exports Second Brain knowledge into fine-tuning datasets.
//! - [`eval`]: generates and evaluates RAG self-evaluation cases.
//! - [`proxy`]: augments chat completions with Second Brain context and routes
//!   requests to validated upstream inference engines.

pub mod datasets;
pub mod eval;
pub mod proxy;

pub use datasets::{
    export_all_brain_datasets, export_brain_dataset, export_full_second_brain_suite,
    export_mcp_tool_calling_dataset, FullSecondBrainSuiteReport,
};
pub use eval::{
    compare_retrieval_modes, diagnose_eval_report, evaluate_rag_cases, generate_self_eval_cases,
    EvalDiagnostic,
};
pub use proxy::{
    build_augmented_messages, contextualize_followup_query, discover_local_upstream_url,
    handle_chat_completions, list_proxy_models, resolve_mode_from_model_alias,
    validate_upstream_url,
};
