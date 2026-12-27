//! Phase 28 end-to-end integration tests:
//! 1. Multi-language (Rust + Python + TypeScript) Code Dependency & Blast-Radius Impact Graph
//!    plus orphan symbol detection.
//! 2. Read-only self-scan of PanyaForge's own `src/` repository verifying real blast radius
//!    of `brain/tokens.rs` into an isolated temporary store.
//! 3. Causal Decision-Lineage ("Why?") engine across English, Thai, linked `BugFix`,
//!    superseded decisions, strict guest-scope isolation, and ChatML SFT dataset synthesis.

use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::memory::remember;
use panyaforge::brain::types::{BrainIngestConfig, MemoryKind, RememberRequest};
use panyaforge::bridge::datasets::synthesize_decision_lineage_sft;
use panyaforge::config::StorePaths;
use panyaforge::graphrag::{
    build_and_save_code_impact, code_impact_path, explain_decision_why_scoped, find_orphan_symbols,
    query_code_blast_radius, save_code_impact, CodeEdge, CodeImpactIndex, CodeLanguage, CodeSymbol,
    LineageNodeKind,
};
use panyaforge::rag::{predict_next_context_scoped, ProspectiveContextRequest};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn write_repo_file(root: &Path, rel_path: &str, content: &str) {
    let full = root.join(rel_path);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent directories for temp repo fixture");
    }
    fs::write(full, content).expect("write temp repo fixture file");
}

#[test]
fn e2e_multilang_code_impact_blast_radius_and_orphans() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let repo_dir = tempdir().expect("create isolated temp repo dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    // Rust files: core auth module with an intentionally unused helper, API server exposing a route,
    // and an integration test calling into auth.rs.
    write_repo_file(
        repo_dir.path(),
        "src/core/auth.rs",
        r#"
pub struct AuthSession {
    pub subject: String,
    pub scope: String,
}

pub fn verify_session_token(token: &str) -> Option<AuthSession> {
    if token.trim().is_empty() {
        return None;
    }
    Some(AuthSession {
        subject: "alice".to_string(),
        scope: "default".to_string(),
    })
}

pub fn legacy_unused_cipher_helper(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "src/api/server.rs",
        r#"
use crate::core::auth::{verify_session_token, AuthSession};

pub fn handle_auth_login(token: &str) -> Option<AuthSession> {
    verify_session_token(token)
}

pub fn mount_auth_routes(router: Router) -> Router {
    router.route("/api/auth/session", post(handle_auth_login))
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "tests/auth_integration_test.rs",
        r#"
use panyaforge::core::auth::verify_session_token;

#[test]
fn test_verify_session_token_roundtrip() {
    let session = verify_session_token("tok-123");
    assert!(session.is_some());
}
"#,
    );

    // Python files: worker importing and calling helper, plus an unused Python helper.
    write_repo_file(
        repo_dir.path(),
        "scripts/helper.py",
        r#"
def normalize_audit_payload(payload: dict) -> dict:
    return {"normalized": True, **payload}


def unused_legacy_py_normalizer(raw: str) -> str:
    return raw.strip()
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "scripts/worker.py",
        r#"
from scripts.helper import normalize_audit_payload


def dispatch_audit_job(event: dict) -> dict:
    return normalize_audit_payload(event)
"#,
    );

    // TypeScript files: app importing client, plus an unused exported TS helper.
    write_repo_file(
        repo_dir.path(),
        "web/client.ts",
        r#"
export interface SessionStatus {
  authenticated: boolean;
  subject: string;
}

export async function fetchSessionStatus(endpoint: string): Promise<SessionStatus> {
  const res = await fetch(endpoint);
  return (await res.json()) as SessionStatus;
}

export function obsoleteClientProbe(): void {
  // intentionally unused
}
"#,
    );

    write_repo_file(
        repo_dir.path(),
        "web/app.ts",
        r#"
import { fetchSessionStatus } from "./client";

export async function bootSessionApp(): Promise<boolean> {
  const status = await fetchSessionStatus("/api/auth/session");
  return status.authenticated;
}
"#,
    );

    let index = build_and_save_code_impact(&paths, Some(repo_dir.path()))
        .expect("build and save multi-language code impact index");

    assert!(
        code_impact_path(&paths).exists(),
        "expected persisted code_impact.json inside isolated tempdir"
    );
    assert_eq!(
        index.files_indexed.len(),
        7,
        "expected all 7 Rust/Python/TypeScript fixture files to be indexed, got: {:?}",
        index.files_indexed
    );
    for lang in [
        CodeLanguage::Rust,
        CodeLanguage::Python,
        CodeLanguage::TypeScript,
    ] {
        assert!(
            index.symbols.iter().any(|sym| sym.language == lang),
            "expected extracted symbols for language {lang:?}"
        );
    }

    // Blast radius for Rust `auth.rs`
    let auth_report = query_code_blast_radius(&paths, "auth.rs", 3)
        .expect("query blast radius for auth.rs");
    assert!(
        auth_report
            .resolved_files
            .iter()
            .any(|f| f == "src/core/auth.rs"),
        "expected auth.rs to resolve to src/core/auth.rs, got: {:?}",
        auth_report.resolved_files
    );
    assert!(
        auth_report
            .direct_callers
            .iter()
            .any(|f| f == "src/api/server.rs"),
        "expected direct_callers to include src/api/server.rs, got: {:?}",
        auth_report.direct_callers
    );
    assert!(
        auth_report
            .impacted_tests
            .iter()
            .any(|f| f == "tests/auth_integration_test.rs"),
        "expected impacted_tests to include tests/auth_integration_test.rs, got: {:?}",
        auth_report.impacted_tests
    );
    assert!(
        auth_report
            .impacted_routes
            .iter()
            .any(|r| r == "/api/auth/session"),
        "expected impacted_routes to include /api/auth/session from server.rs, got: {:?}",
        auth_report.impacted_routes
    );
    assert!(!auth_report.summary_en.is_empty());
    assert!(!auth_report.summary_th.is_empty());

    // Cross-language blast radius checks (Python & TypeScript)
    let py_report = query_code_blast_radius(&paths, "scripts/helper.py", 2)
        .expect("query blast radius for Python scripts/helper.py");
    assert!(
        py_report
            .direct_callers
            .iter()
            .any(|f| f == "scripts/worker.py"),
        "expected Python direct_callers to include scripts/worker.py, got: {:?}",
        py_report.direct_callers
    );

    let ts_report = query_code_blast_radius(&paths, "web/client.ts", 2)
        .expect("query blast radius for TypeScript web/client.ts");
    assert!(
        ts_report.direct_callers.iter().any(|f| f == "web/app.ts"),
        "expected TypeScript direct_callers to include web/app.ts, got: {:?}",
        ts_report.direct_callers
    );

    // Orphan symbol detection must catch intentionally unused helpers and exclude called ones.
    let orphans = find_orphan_symbols(&index, 100);
    assert!(
        orphans
            .iter()
            .any(|sym| sym.name == "legacy_unused_cipher_helper" && sym.file_path == "src/core/auth.rs"),
        "expected find_orphan_symbols to catch legacy_unused_cipher_helper, got: {:?}",
        orphans.iter().map(|s| (&s.name, &s.file_path)).collect::<Vec<_>>()
    );
    assert!(
        orphans
            .iter()
            .any(|sym| sym.name == "unused_legacy_py_normalizer"),
        "expected find_orphan_symbols to catch unused_legacy_py_normalizer"
    );
    assert!(
        orphans.iter().any(|sym| sym.name == "obsoleteClientProbe"),
        "expected find_orphan_symbols to catch obsoleteClientProbe"
    );
    assert!(
        !orphans.iter().any(|sym| sym.name == "verify_session_token"),
        "called symbol verify_session_token must NOT be reported as orphan"
    );
    assert!(
        !orphans
            .iter()
            .any(|sym| sym.name == "normalize_audit_payload"),
        "called Python symbol normalize_audit_payload must NOT be reported as orphan"
    );
    assert!(
        !orphans.iter().any(|sym| sym.name == "fetchSessionStatus"),
        "called TypeScript symbol fetchSessionStatus must NOT be reported as orphan"
    );
}

#[test]
fn e2e_self_scan_panyaforge_repo_tokens_blast_radius() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    let panyaforge_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    assert!(
        panyaforge_src.is_dir(),
        "expected PanyaForge src/ directory to exist at {}",
        panyaforge_src.display()
    );

    let index = build_and_save_code_impact(&paths, Some(&panyaforge_src))
        .expect("read-only self-scan of PanyaForge src/ into isolated tempdir store");

    let persisted_path = code_impact_path(&paths);
    assert!(
        persisted_path.starts_with(store_dir.path()) && persisted_path.exists(),
        "code impact index must be persisted strictly inside isolated tempdir"
    );
    assert!(
        index.files_indexed.iter().any(|f| f == "brain/tokens.rs"),
        "expected self-scan to index brain/tokens.rs, indexed {} files",
        index.files_indexed.len()
    );

    let report = query_code_blast_radius(&paths, "brain/tokens.rs", 2)
        .expect("query blast radius for brain/tokens.rs");

    assert!(
        report.resolved_files.iter().any(|f| f == "brain/tokens.rs"),
        "expected resolved_files to contain brain/tokens.rs, got: {:?}",
        report.resolved_files
    );

    let expected_real_callers = [
        "server/mod.rs",
        "mcp_http.rs",
        "mcp_brain.rs",
        "server/routes_brain.rs",
    ];
    let discovered_callers: Vec<&str> = expected_real_callers
        .iter()
        .copied()
        .filter(|caller| {
            report.direct_callers.iter().any(|c| c == caller)
                || report.transitive_impacted_files.iter().any(|c| c == caller)
        })
        .collect();

    assert!(
        discovered_callers.len() >= 2,
        "expected multiple real PanyaForge callers of brain/tokens.rs among {expected_real_callers:?}, discovered {discovered_callers:?} (direct_callers: {:?})",
        report.direct_callers
    );
    assert!(
        matches!(report.risk_level.as_str(), "high" | "critical"),
        "expected risk_level in [\"high\", \"critical\"] for brain/tokens.rs, got {:?} (transitive_impacted_files: {})",
        report.risk_level,
        report.transitive_impacted_files.len()
    );
    assert!(
        !report.impacted_routes.is_empty() || !report.impacted_mcp_tools.is_empty(),
        "expected brain/tokens.rs blast radius to surface real impacted routes or MCP tools"
    );
}

#[test]
fn e2e_causal_decision_lineage_why_en_thai_superseded_and_sft_bridge() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    // 1. Seed a triggering BugFix in "default"
    let bugfix = remember(
        &paths,
        RememberRequest {
            title: Some("Connection pool exhausted under 100 concurrent clients".to_string()),
            content: "Connection pool exhausted under 100 concurrent clients".to_string(),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("default".to_string()),
            tags: vec!["storage".to_string(), "duckdb".to_string()],
            ..RememberRequest::default()
        },
    )
    .expect("seed BugFix memory");

    // 2. Seed an English architectural Decision referencing rejected alternative, rationale & file
    let duckdb_decision = remember(
        &paths,
        RememberRequest {
            title: Some("Storage Engine: DuckDB".to_string()),
            content: "Adopted DuckDB instead of SQLite because concurrent analytical writes deadlocked in src/brain/store.rs".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("default".to_string()),
            tags: vec!["storage".to_string(), "duckdb".to_string(), "adr".to_string()],
            ..RememberRequest::default()
        },
    )
    .expect("seed DuckDB Decision memory");

    // 3. Seed a Thai architectural Decision
    remember(
        &paths,
        RememberRequest {
            title: Some("เลือกใช้ Rust สำหรับ RAG".to_string()),
            content: "เลือกใช้ Rust แทนที่จะใช้ Python สำหรับ RAG เพราะความเร็วสูงกว่า".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("default".to_string()),
            tags: vec!["rag".to_string(), "rust".to_string(), "adr".to_string()],
            ..RememberRequest::default()
        },
    )
    .expect("seed Thai Decision memory");

    // 4. Seed an older Decision and a superseding Decision (`supersedes: Some(old_id)`)
    let old_cache_decision = remember(
        &paths,
        RememberRequest {
            title: Some("Session Cache: Redis".to_string()),
            content: "Adopted Redis cache instead of Memcached because durable session snapshots were required".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("default".to_string()),
            tags: vec!["cache".to_string(), "adr".to_string()],
            ..RememberRequest::default()
        },
    )
    .expect("seed initial cache Decision memory");

    let superseding_decision = remember(
        &paths,
        RememberRequest {
            title: Some("Session Cache: In-Process DashMap".to_string()),
            content: "Replaced Redis cache with in-process DashMap instead of external Redis because network hops added tail latency in src/brain/cache.rs".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("default".to_string()),
            tags: vec!["cache".to_string(), "adr".to_string()],
            supersedes: Some(old_cache_decision.id.clone()),
            ..RememberRequest::default()
        },
    )
    .expect("seed superseding cache Decision memory");

    // 5. Seed a secret Decision in "private" namespace that also mentions "DuckDB" to prove zero leakage
    let secret_sentinel = "SECRET-ENCLAVE-9942";
    remember(
        &paths,
        RememberRequest {
            title: Some("Private DuckDB Enclave Policy".to_string()),
            content: format!(
                "Adopted DuckDB {secret_sentinel} instead of PlainVault because private enclave keys are isolated in src/private/enclave.rs"
            ),
            kind: Some(MemoryKind::Decision),
            namespace: Some("private".to_string()),
            tags: vec!["duckdb".to_string(), "private".to_string(), "adr".to_string()],
            ..RememberRequest::default()
        },
    )
    .expect("seed private Decision memory");

    let default_scopes = ["default".to_string()];

    // A. English "why DuckDB" query strictly scoped to ["default"]
    let why_duckdb = explain_decision_why_scoped(
        &paths,
        "why DuckDB",
        None,
        Some(default_scopes.as_slice()),
    )
    .expect("explain why DuckDB within default scope");

    assert!(
        !why_duckdb.matched_decisions.is_empty(),
        "expected matched_decisions for 'why DuckDB'"
    );
    let matched_duckdb = why_duckdb
        .matched_decisions
        .iter()
        .find(|d| d.id == duckdb_decision.id)
        .expect("expected DuckDB decision in matched_decisions");

    assert!(
        !matched_duckdb.rationale.is_empty(),
        "expected non-empty rationale on matched DuckDB decision, got: {matched_duckdb:?}"
    );
    assert!(
        matched_duckdb
            .rejected_alternatives
            .iter()
            .any(|alt| alt.contains("SQLite")),
        "expected rejected_alternatives to contain 'SQLite', got: {:?}",
        matched_duckdb.rejected_alternatives
    );
    assert!(
        matched_duckdb
            .related_files
            .iter()
            .any(|file| file == "src/brain/store.rs"),
        "expected related_files to contain 'src/brain/store.rs', got: {:?}",
        matched_duckdb.related_files
    );
    assert!(
        !why_duckdb.causal_chain.is_empty(),
        "expected non-empty causal_chain for 'why DuckDB'"
    );
    assert!(
        why_duckdb
            .causal_chain
            .iter()
            .any(|link| link.kind == LineageNodeKind::Problem && link.source_id == bugfix.id),
        "expected causal_chain to link BugFix problem {}, got: {:?}",
        bugfix.id,
        why_duckdb.causal_chain
    );
    assert!(
        why_duckdb
            .causal_chain
            .iter()
            .any(|link| link.kind == LineageNodeKind::AlternativeRejected),
        "expected causal_chain to contain AlternativeRejected link"
    );
    assert!(
        why_duckdb
            .causal_chain
            .iter()
            .any(|link| link.kind == LineageNodeKind::CodeArtifact && link.label == "src/brain/store.rs"),
        "expected causal_chain to contain CodeArtifact link for src/brain/store.rs"
    );

    // Zero "private" scope leakage in matched decisions, causal chain, or rendered answers
    assert!(
        why_duckdb
            .matched_decisions
            .iter()
            .all(|d| !d.scope.eq_ignore_ascii_case("private")),
        "private scope decision leaked into matched_decisions: {:?}",
        why_duckdb.matched_decisions
    );
    let why_duckdb_json =
        serde_json::to_string(&why_duckdb).expect("serialize WhyExplanation for leak check");
    assert!(
        !why_duckdb_json.contains(secret_sentinel)
            && !why_duckdb_json.contains("src/private/enclave.rs"),
        "private decision content leaked into scoped why explanation: {why_duckdb_json}"
    );
    assert!(
        explain_decision_why_scoped(
            &paths,
            "why DuckDB",
            Some("private"),
            Some(default_scopes.as_slice()),
        )
        .is_err(),
        "requesting scope='private' outside allowed_scopes=['default'] must fail closed"
    );

    // B. Thai decision query within default scope
    let why_thai = explain_decision_why_scoped(
        &paths,
        "ทำไมถึงเลือกใช้ Rust สำหรับ RAG",
        None,
        Some(default_scopes.as_slice()),
    )
    .expect("explain Thai Rust RAG decision within default scope");
    assert!(
        !why_thai.matched_decisions.is_empty(),
        "expected Thai query to match Thai Rust RAG decision"
    );
    assert!(
        why_thai
            .matched_decisions
            .iter()
            .any(|d| d.rejected_alternatives.iter().any(|alt| alt.contains("Python"))
                && d.rationale.iter().any(|r| r.contains("ความเร็ว"))),
        "expected Thai decision to extract Python as rejected alternative and Thai rationale, got: {:?}",
        why_thai.matched_decisions
    );
    assert!(!why_thai.answer_th.is_empty());

    // C. Superseding decision chain verification
    let why_cache = explain_decision_why_scoped(
        &paths,
        "why Redis cache",
        None,
        Some(default_scopes.as_slice()),
    )
    .expect("explain superseded Redis cache decision");
    assert!(
        why_cache.superseded_count >= 1,
        "expected superseded_count >= 1 for Redis cache lineage, got: {why_cache:?}"
    );
    let old_record = why_cache
        .matched_decisions
        .iter()
        .find(|d| d.id == old_cache_decision.id)
        .expect("expected superseded old_cache_decision in matched_decisions");
    assert_eq!(old_record.status, "superseded");
    assert_eq!(
        old_record.superseded_by.as_deref(),
        Some(superseding_decision.id.as_str())
    );
    assert!(
        why_cache
            .causal_chain
            .iter()
            .any(|link| link.kind == LineageNodeKind::Outcome),
        "expected Outcome link in superseded causal_chain"
    );

    // D. Decision-Lineage SFT ChatML dataset bridge strictly within ["default"]
    let sft_records = synthesize_decision_lineage_sft(&paths, 20, Some(default_scopes.as_slice()))
        .expect("synthesize scoped decision-lineage SFT ChatML records");

    assert!(
        sft_records.len() >= 3,
        "expected at least 3 synthesized SFT records (EN, Thai, superseded), got {}",
        sft_records.len()
    );

    let mut saw_en = false;
    let mut saw_th = false;
    let mut saw_superseded = false;

    for record in &sft_records {
        assert_eq!(
            record["source"].as_str(),
            Some("brain_decision_lineage_sft"),
            "unexpected record source: {record}"
        );
        assert_eq!(
            record["scope"].as_str(),
            Some("default"),
            "SFT record escaped default scope: {record}"
        );

        let messages = record["messages"]
            .as_array()
            .expect("ChatML record must contain messages array");
        assert_eq!(
            messages.len(),
            3,
            "ChatML record must have system, user, and assistant turns: {record}"
        );
        assert_eq!(messages[0]["role"].as_str(), Some("system"));
        assert_eq!(messages[1]["role"].as_str(), Some("user"));
        assert_eq!(messages[2]["role"].as_str(), Some("assistant"));
        for msg in messages {
            let content = msg["content"]
                .as_str()
                .expect("ChatML message content must be a string");
            assert!(
                !content.trim().is_empty(),
                "ChatML message content must be non-empty: {record}"
            );
        }

        if record["language"].as_str() == Some("en") {
            saw_en = true;
        }
        if record["language"].as_str() == Some("th") {
            saw_th = true;
        }
        if record["status"].as_str() == Some("superseded") {
            saw_superseded = true;
            assert_eq!(
                record["superseded_by"].as_str(),
                Some(superseding_decision.id.as_str()),
                "superseded SFT record must carry superseded_by id"
            );
        }

        let serialized = serde_json::to_string(record).expect("serialize SFT record");
        assert!(
            !serialized.contains(secret_sentinel)
                && !serialized.contains("src/private/enclave.rs")
                && !serialized.contains("\"private\""),
            "private scope leaked into synthesized SFT record: {serialized}"
        );
    }

    assert!(saw_en, "expected at least one English SFT training pair");
    assert!(saw_th, "expected at least one Thai SFT training pair");
    assert!(
        saw_superseded,
        "expected at least one superseded decision SFT training pair"
    );
}

#[test]
fn e2e_phase49_prospective_prefetch_unifies_code_impact_and_causal_lineage() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    // Seed an ADR document referencing `src/core.rs` and `src/api.rs`.
    write_repo_file(
        vault_dir.path(),
        "adr_049_core_pipeline_architecture.md",
        "# ADR-049 Core Pipeline Architecture\n\n\
         Status: Accepted\n\n\
         For [[CorePipeline]], we chose bounded channel backpressure in `src/core.rs` over \
         unbounded queues because unbounded buffers caused memory spikes in `src/api.rs`.\n\
         Rejected unbounded queues instead of bounded channels to keep tail latency predictable.\n",
    );

    let ingest_cfg = BrainIngestConfig {
        namespace: "default".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.path().to_string_lossy().into_owned()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    ingest_brain(&paths, &ingest_cfg).expect("ingest isolated ADR document");

    // Seed a 2-file CodeImpactIndex (`src/core.rs` -> `src/api.rs` dependent).
    let index = CodeImpactIndex {
        version: 1,
        built_at: "2026-12-27T00:00:00Z".to_string(),
        root_dir: None,
        files_indexed: vec!["src/core.rs".to_string(), "src/api.rs".to_string()],
        symbols: vec![CodeSymbol {
            id: "sym:src/core.rs:execute_core_pipeline".to_string(),
            name: "execute_core_pipeline".to_string(),
            kind: "fn".to_string(),
            file_path: "src/core.rs".to_string(),
            line: 1,
            language: CodeLanguage::Rust,
            exported: true,
        }],
        edges: vec![CodeEdge {
            from_file: "src/api.rs".to_string(),
            to_file: "src/core.rs".to_string(),
            relation: "imports".to_string(),
            symbol_or_ref: "execute_core_pipeline".to_string(),
        }],
        routes: Vec::new(),
        mcp_tools: Vec::new(),
    };
    save_code_impact(&paths, &index).expect("save isolated 2-file code impact index");

    let req = ProspectiveContextRequest {
        query: "CorePipeline bounded channel backpressure".to_string(),
        active_file: Some("src/core.rs".to_string()),
        ..ProspectiveContextRequest::default()
    };
    let resp = predict_next_context_scoped(&paths, &req, None)
        .expect("unscoped prospective prefetch should unify code impact and causal lineage");

    assert!(
        !resp.decision_warnings.is_empty(),
        "expected non-empty decision_warnings from seeded ADR doc"
    );
    assert!(
        resp.decision_warnings.iter().any(|warning| {
            let combined = format!("{} {}", warning.title, warning.summary).to_ascii_lowercase();
            combined.contains("core") || combined.contains("backpressure")
        }),
        "expected seeded ADR decision warning to mention CorePipeline backpressure, got: {:?}",
        resp.decision_warnings
    );

    let blast = resp
        .code_blast_hint
        .as_ref()
        .expect("expected code_blast_hint for unscoped call with active_file");
    assert!(
        !blast.omitted_for_scope,
        "unscoped caller should receive full code blast radius"
    );
    assert_eq!(blast.target, "src/core.rs");
    assert!(
        blast.direct_dependents.iter().any(|dep| dep == "src/api.rs"),
        "expected src/api.rs in code_blast_hint.direct_dependents, got: {:?}",
        blast.direct_dependents
    );
}
