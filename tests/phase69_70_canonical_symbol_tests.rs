//! Integration tests for Phase 69 (Entity Canonicalization & Graph Hygiene)
//! and Phase 70 (Pure Rust Multi-Language Symbol & Call-Graph Indexer).

use panyaforge::graphrag::entity_canonicalizer::{
    canonicalize_graph, canonicalize_graph_scoped, scope_allows, CanonicalizerConfig,
    EdgeWeightAggregation, MergeReason, RawEdge, RawEntity,
};
use panyaforge::graphrag::symbol_graph::{
    index_source_files, symbol_blast_radius, symbol_blast_radius_scoped, RefKind, SourceFileInput,
    SymbolKind,
};
use std::collections::BTreeMap;

fn make_entity(id: &str, name: &str, scope: &str) -> RawEntity {
    RawEntity {
        id: id.to_string(),
        name: name.to_string(),
        entity_type: "concept".to_string(),
        aliases: Vec::new(),
        description: String::new(),
        scope: scope.to_string(),
        mention_count: 1,
        metadata: BTreeMap::new(),
    }
}

fn make_edge(src: &str, dst: &str, rel: &str, weight: f64) -> RawEdge {
    RawEdge {
        source_id: src.to_string(),
        target_id: dst.to_string(),
        relation: rel.to_string(),
        weight,
        evidence: vec![format!("{src} -> {dst}")],
        scope: None,
    }
}

fn make_file(path: &str, content: &str, scope: &str) -> SourceFileInput {
    SourceFileInput {
        file_path: path.to_string(),
        content: content.to_string(),
        scope: scope.to_string(),
    }
}

// ============================================================================
// Phase 69 Tests: Entity Canonicalization & Graph Hygiene
// ============================================================================

#[test]
fn phase69_case_whitespace_punctuation_and_acronym_merging() {
    let entities = vec![
        make_entity("e1", "PostgreSQL", "infra"),
        make_entity("e2", "postgres_ql", "infra"),
        make_entity("e3", "postgresql", "infra"),
        make_entity("e4", "psql", "infra"),
        make_entity("e5", "k8s", "infra"),
        make_entity("e6", "Kubernetes", "infra"),
    ];

    let result = canonicalize_graph(&entities, &[], &CanonicalizerConfig::default(), None)
        .expect("canonicalize_graph should succeed");

    assert_eq!(result.entities.len(), 2);
    assert_eq!(result.stats.entities_merged, 4);

    let pg_canon = result
        .resolve_alias("infra", "postgres_ql")
        .expect("postgres_ql alias should resolve");
    assert_eq!(result.resolve_alias("infra", "PostgreSQL"), Some(pg_canon));
    assert_eq!(result.resolve_alias("infra", "postgresql"), Some(pg_canon));
    assert_eq!(result.resolve_alias("infra", "psql"), Some(pg_canon));

    let k8s_canon = result
        .resolve_alias("infra", "k8s")
        .expect("k8s alias should resolve");
    assert_eq!(result.resolve_alias("infra", "Kubernetes"), Some(k8s_canon));
    assert_ne!(pg_canon, k8s_canon);

    // Strict bidirectional invariant: alias_to_canonical <-> canonical_to_aliases.
    for (alias_key, canon_id) in &result.alias_to_canonical {
        let reverse = result
            .canonical_to_aliases
            .get(canon_id)
            .expect("canonical_id must exist in canonical_to_aliases");
        assert!(
            reverse.contains(alias_key),
            "canonical_to_aliases[{canon_id}] missing {alias_key}"
        );
    }
    for (canon_id, aliases) in &result.canonical_to_aliases {
        for alias_key in aliases {
            assert_eq!(
                result.alias_to_canonical.get(alias_key),
                Some(canon_id),
                "alias_to_canonical[{alias_key}] mismatch"
            );
        }
    }
}

#[test]
fn phase69_en_th_bilingual_entity_merging() {
    let mut cfg = CanonicalizerConfig::default();
    cfg.custom_en_th_pairs
        .push(("ตัวจัดดัชนี".to_string(), "indexer".to_string()));

    let entities = vec![
        make_entity("e_th_db", "ฐานข้อมูล", "brain"),
        make_entity("e_en_db", "database", "brain"),
        make_entity("e_th_mem", "ความจำ", "brain"),
        make_entity("e_en_mem", "Memory", "brain"),
        make_entity("e_th_srv", "เซิร์ฟเวอร์", "brain"),
        make_entity("e_en_srv", "Server", "brain"),
        make_entity("e_th_idx", "ตัวจัดดัชนี", "brain"),
        make_entity("e_en_idx", "Indexer", "brain"),
    ];

    let result = canonicalize_graph(&entities, &[], &cfg, None).expect("EN-TH merge succeeds");
    assert_eq!(result.entities.len(), 4);
    assert_eq!(result.stats.entities_merged, 4);

    assert_eq!(
        result.resolve_alias("brain", "ฐานข้อมูล"),
        result.resolve_alias("brain", "database")
    );
    assert_eq!(
        result.resolve_alias("brain", "ความจำ"),
        result.resolve_alias("brain", "memory")
    );
    assert_eq!(
        result.resolve_alias("brain", "เซิร์ฟเวอร์"),
        result.resolve_alias("brain", "server")
    );
    assert_eq!(
        result.resolve_alias("brain", "ตัวจัดดัชนี"),
        result.resolve_alias("brain", "indexer")
    );
    assert!(result
        .merge_records
        .iter()
        .all(|r| r.reason == MergeReason::CrossLingualEnTh));
    assert!(result.summary_en.contains("Canonicalized"));
    assert!(result.summary_th.contains("จัดมาตรฐานกราฟสำเร็จ"));
}

#[test]
fn phase69_numeric_id_merge_protection() {
    let entities = vec![
        make_entity("v1", "API v1", "prod"),
        make_entity("v2", "API v2", "prod"),
        make_entity("p7860", "port 7860", "prod"),
        make_entity("p8080", "port 8080", "prod"),
        make_entity("n1", "node-01", "prod"),
        make_entity("n2", "node-02", "prod"),
        make_entity("r7", "Redis 7", "prod"),
        make_entity("r0", "Redis", "prod"),
        make_entity("th1", "เซิร์ฟเวอร์ ๑", "prod"),
        make_entity("th2", "เซิร์ฟเวอร์ ๒", "prod"),
    ];

    // Even with a very permissive fuzzy threshold, numeric IDs must NEVER merge.
    let cfg = CanonicalizerConfig {
        fuzzy_similarity_threshold: 0.50,
        ..CanonicalizerConfig::default()
    };

    let result = canonicalize_graph(&entities, &[], &cfg, None).expect("canonicalization succeeds");
    assert_eq!(
        result.entities.len(),
        entities.len(),
        "distinct numeric IDs must never merge: {:?}",
        result.merge_records
    );
    assert_eq!(result.stats.entities_merged, 0);
    assert_ne!(result.id_to_canonical.get("v1"), result.id_to_canonical.get("v2"));
    assert_ne!(
        result.id_to_canonical.get("p7860"),
        result.id_to_canonical.get("p8080")
    );
    assert_ne!(result.id_to_canonical.get("r7"), result.id_to_canonical.get("r0"));
    assert_ne!(result.id_to_canonical.get("th1"), result.id_to_canonical.get("th2"));
}

#[test]
fn phase69_fuzzy_trigram_levenshtein_merge_and_short_token_guard() {
    let entities = vec![
        make_entity("f1", "GraphCanonicalizer", "core"),
        make_entity("f2", "GraphCanonicaliser", "core"),
        make_entity("s1", "tcp", "core"),
        make_entity("s2", "udp", "core"),
    ];

    let result = canonicalize_graph(&entities, &[], &CanonicalizerConfig::default(), None)
        .expect("fuzzy merge succeeds");

    assert_eq!(result.entities.len(), 3);
    assert_eq!(result.id_to_canonical.get("f1"), result.id_to_canonical.get("f2"));
    assert_ne!(result.id_to_canonical.get("s1"), result.id_to_canonical.get("s2"));
    assert_eq!(result.merge_records.len(), 1);
    assert_eq!(result.merge_records[0].reason, MergeReason::FuzzySimilarity);
    assert!(result.merge_records[0].similarity_score >= 0.82);
}

#[test]
fn phase69_edge_weight_conservation_and_self_loop_elimination() {
    let entities = vec![
        make_entity("pg1", "PostgreSQL", "ops"),
        make_entity("pg2", "postgres_ql", "ops"),
        make_entity("srv1", "Server", "ops"),
        make_entity("srv2", "เซิร์ฟเวอร์", "ops"),
    ];
    let edges = vec![
        // Three parallel edges across aliases -> should merge into one edge of weight 1.5 + 2.25 + 3.25 = 7.0
        make_edge("srv1", "pg1", "connects_to", 1.5),
        make_edge("srv2", "pg2", "connects_to", 2.25),
        make_edge("srv1", "pg2", "CONNECTS_TO", 3.25),
        // Post-merge self-loop: pg1 and pg2 collapse to the same canonical entity
        make_edge("pg1", "pg2", "replicates_to", 4.0),
        // Direct self-loop
        make_edge("srv1", "srv1", "monitors", 1.0),
    ];

    let res_sum = canonicalize_graph(&entities, &edges, &CanonicalizerConfig::default(), None)
        .expect("sum aggregation succeeds");

    assert_eq!(res_sum.edges.len(), 1);
    assert_eq!(res_sum.edges[0].merged_edge_count, 3);
    assert!((res_sum.edges[0].weight - 7.0).abs() < 1e-9);
    assert_eq!(res_sum.stats.parallel_edges_merged, 2);
    assert_eq!(res_sum.stats.self_loops_eliminated, 2);
    assert!((res_sum.stats.input_total_edge_weight - 12.0).abs() < 1e-9);
    assert!((res_sum.stats.output_total_edge_weight - 7.0).abs() < 1e-9);
    assert!((res_sum.stats.dropped_edge_weight - 5.0).abs() < 1e-9);
    assert!(
        ((res_sum.stats.output_total_edge_weight + res_sum.stats.dropped_edge_weight)
            - res_sum.stats.input_total_edge_weight)
            .abs()
            < 1e-9
    );

    // Verify Mean aggregation mode deterministically
    let mean_cfg = CanonicalizerConfig {
        edge_weight_aggregation: EdgeWeightAggregation::Mean,
        ..CanonicalizerConfig::default()
    };
    let res_mean =
        canonicalize_graph(&entities, &edges, &mean_cfg, None).expect("mean aggregation succeeds");
    assert_eq!(res_mean.edges.len(), 1);
    assert!((res_mean.edges[0].weight - (7.0 / 3.0)).abs() < 1e-9);
}

#[test]
fn phase69_fail_closed_scope_isolation_and_no_cross_scope_merge() {
    let entities = vec![
        make_entity("a1", "PostgreSQL", "tenant_alpha"),
        make_entity("a2", "postgres_ql", "tenant_alpha"),
        make_entity("b1", "PostgreSQL", "tenant_beta"),
        make_entity("b2", "ฐานข้อมูล", "tenant_beta"),
    ];
    let edges = vec![
        make_edge("a1", "b1", "leaks_to", 9.0), // cross-scope edge MUST be dropped
    ];

    // Even when unrestricted, tenant_alpha and tenant_beta entities MUST NEVER merge.
    let res_all = canonicalize_graph(&entities, &edges, &CanonicalizerConfig::default(), None)
        .expect("unrestricted run succeeds");
    assert_eq!(res_all.entities.len(), 3); // alpha::postgresql, beta::postgresql, beta::database
    assert_ne!(
        res_all.id_to_canonical.get("a1"),
        res_all.id_to_canonical.get("b1")
    );
    assert_eq!(res_all.edges.len(), 0);
    assert_eq!(res_all.stats.cross_scope_edges_dropped, 1);

    // Empty allowlist fails closed.
    let empty_allowed: Vec<String> = Vec::new();
    let res_empty = canonicalize_graph(
        &entities,
        &edges,
        &CanonicalizerConfig::default(),
        Some(&empty_allowed),
    )
    .expect("empty allowlist fails closed");
    assert!(res_empty.entities.is_empty());
    assert!(res_empty.edges.is_empty());
    assert_eq!(res_empty.stats.entities_filtered_by_scope, 4);

    // Single allowed scope isolates cleanly.
    let allowed = vec!["tenant_alpha".to_string()];
    let res_alpha = canonicalize_graph(
        &entities,
        &edges,
        &CanonicalizerConfig::default(),
        Some(&allowed),
    )
    .expect("scoped run succeeds");
    assert_eq!(res_alpha.entities.len(), 1);
    assert_eq!(res_alpha.entities[0].scope, "tenant_alpha");
    assert!(scope_allows(Some(&allowed), "tenant_alpha"));
    assert!(!scope_allows(Some(&allowed), "tenant_beta"));

    // Forbidden requested scope fails closed with Err via narrow_scopes.
    let forbidden = canonicalize_graph_scoped(
        &entities,
        &edges,
        &CanonicalizerConfig::default(),
        Some("tenant_beta"),
        Some(&allowed),
    );
    assert!(forbidden.is_err());
}

#[test]
fn phase69_secret_redaction_and_input_order_determinism() {
    let mut e1 = make_entity("s1", "AuthGateway", "sec");
    e1.description = "Connects with postgres://admin:SuperSecretPass99@db.local:5432/app and Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcDEF1234567890".into();
    e1.aliases.push("sk-proj-abcdefghijklmnopqrstuvwxyz123456".into());

    let mut e2 = make_entity("s2", "auth_gateway", "sec");
    e2.description = "Token ghp_abcdefghijklmnopqrstuvwxyz1234567890".into();

    let e3 = make_entity("s3", "Vault", "sec");
    let edge = RawEdge {
        source_id: "s1".into(),
        target_id: "s3".into(),
        relation: "authenticates".into(),
        weight: 2.0,
        evidence: vec!["AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into()],
        scope: None,
    };

    let res_fwd = canonicalize_graph(
        &[e1.clone(), e2.clone(), e3.clone()],
        std::slice::from_ref(&edge),
        &CanonicalizerConfig::default(),
        None,
    )
    .expect("fwd succeeds");
    let res_rev = canonicalize_graph(
        &[e3, e2, e1],
        std::slice::from_ref(&edge),
        &CanonicalizerConfig::default(),
        None,
    )
    .expect("rev succeeds");

    assert_eq!(res_fwd, res_rev);
    assert!(res_fwd.stats.secrets_redacted_count >= 5);

    let serialized = serde_json::to_string(&res_fwd).expect("serialize result");
    assert!(!serialized.contains("SuperSecretPass99"));
    assert!(!serialized.contains("sk-proj-abcdefghijklmnopqrstuvwxyz123456"));
    assert!(!serialized.contains("ghp_abcdefghijklmnopqrstuvwxyz1234567890"));
    assert!(!serialized.contains("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"));
    assert!(serialized.contains("[REDACTED]"));
}

// ============================================================================
// Phase 70 Tests: Multi-Language Symbol & Call-Graph Indexer
// ============================================================================

#[test]
fn phase70_multilanguage_symbol_extraction_rust_go_ts_py_sql_md() {
    let files = vec![
        make_file(
            "src/auth.rs",
            r#"
pub trait Verifier {
    fn validate(&self) -> bool;
}
pub struct JwtVerifier;
impl Verifier for JwtVerifier {
    fn validate(&self) -> bool { true }
}
pub fn verify_session(tok: &str) -> bool {
    !tok.is_empty()
}
pub fn register_routes(router: Router) {
    router.route("/api/v1/session", get(verify_session));
}
"#,
            "app",
        ),
        make_file(
            "cmd/gateway.go",
            r#"
package gateway
import "net/http"

type SessionStore interface {
    LoadSession(id string) bool
}

type MemoryStore struct {
    size int
}

func ServeGateway(w http.ResponseWriter) {
    http.HandleFunc("/gw/health", ServeGateway)
    verify_session("token")
}
"#,
            "app",
        ),
        make_file(
            "web/client.tsx",
            r#"
import { AuthContract } from "./types";

export interface AuthContract {
    token: string;
}

export class SessionClient implements AuthContract {
    token: string = "";
    async fetchSession() {
        return refreshSession();
    }
}

export const refreshSession = async () => {
    app.post("/web/refresh", refreshSession);
    return true;
};
"#,
            "app",
        ),
        make_file(
            "scripts/audit.py",
            r#"
from auth import verify_session

class AuditBase:
    pass

class SessionAuditor(AuditBase):
    @app.get("/audit/status")
    def run_audit(self):
        return verify_session("ok")
"#,
            "app",
        ),
        make_file(
            "migrations/001_sessions.sql",
            r#"
CREATE TABLE user_sessions (
    id BIGINT PRIMARY KEY,
    user_id BIGINT NOT NULL
);

CREATE VIEW active_sessions AS
SELECT id, user_id FROM user_sessions;

CREATE FUNCTION cleanup_sessions() RETURNS VOID AS $$
BEGIN
    DELETE FROM user_sessions;
END;
$$ LANGUAGE plpgsql;
"#,
            "app",
        ),
        make_file(
            "docs/SPEC.md",
            r#"
# Architecture Overview
Details about `verify_session` and `user_sessions`.

## Session Lifecycle
See [overview](#architecture-overview) and `SessionClient`.
"#,
            "app",
        ),
    ];

    let graph = index_source_files(&files).expect("multi-language indexing succeeds");
    assert_eq!(graph.files_indexed.len(), 6);
    assert_eq!(graph.language_counts.get("rust"), Some(&1));
    assert_eq!(graph.language_counts.get("go"), Some(&1));
    assert_eq!(graph.language_counts.get("typescript"), Some(&1));
    assert_eq!(graph.language_counts.get("python"), Some(&1));
    assert_eq!(graph.language_counts.get("sql"), Some(&1));
    assert_eq!(graph.language_counts.get("markdown"), Some(&1));

    // Verify all SymbolKind variants were extracted across the 6 languages.
    assert!(graph.symbols.iter().any(|s| s.name == "Verifier" && s.kind == SymbolKind::Trait));
    assert!(graph.symbols.iter().any(|s| s.name == "JwtVerifier" && s.kind == SymbolKind::Struct));
    assert!(graph.symbols.iter().any(|s| s.name == "verify_session" && s.kind == SymbolKind::Function));
    assert!(graph.symbols.iter().any(|s| s.name == "/api/v1/session" && s.kind == SymbolKind::Endpoint));

    assert!(graph.symbols.iter().any(|s| s.name == "SessionStore" && s.kind == SymbolKind::Interface));
    assert!(graph.symbols.iter().any(|s| s.name == "MemoryStore" && s.kind == SymbolKind::Struct));
    assert!(graph.symbols.iter().any(|s| s.name == "ServeGateway" && s.kind == SymbolKind::Function));
    assert!(graph.symbols.iter().any(|s| s.name == "/gw/health" && s.kind == SymbolKind::Endpoint));

    assert!(graph.symbols.iter().any(|s| s.name == "SessionClient" && s.kind == SymbolKind::Class));
    assert!(graph.symbols.iter().any(|s| s.name == "AuthContract" && s.kind == SymbolKind::Interface));
    assert!(graph.symbols.iter().any(|s| s.name == "refreshSession" && s.kind == SymbolKind::Function));

    assert!(graph.symbols.iter().any(|s| s.name == "SessionAuditor" && s.kind == SymbolKind::Class));
    assert!(graph.symbols.iter().any(|s| s.name == "run_audit" && s.kind == SymbolKind::Function));

    assert!(graph.symbols.iter().any(|s| s.name == "user_sessions" && s.kind == SymbolKind::Table));
    assert!(graph.symbols.iter().any(|s| s.name == "active_sessions" && s.kind == SymbolKind::Table));
    assert!(graph.symbols.iter().any(|s| s.name == "cleanup_sessions" && s.kind == SymbolKind::Function));

    assert!(graph.symbols.iter().any(|s| s.name == "Architecture Overview" && s.kind == SymbolKind::Section));
    assert!(graph.symbols.iter().any(|s| s.name == "Session Lifecycle" && s.kind == SymbolKind::Section));

    // Verify cross-file references across languages.
    assert!(graph.references.iter().any(|r| r.to_symbol_name == "Verifier" && r.ref_kind == RefKind::Implements));
    assert!(graph.references.iter().any(|r| r.to_symbol_name == "AuthContract" && r.ref_kind == RefKind::Implements));
    assert!(graph.references.iter().any(|r| r.to_symbol_name == "AuditBase" && r.ref_kind == RefKind::Implements));
    assert!(graph.references.iter().any(|r| r.to_symbol_name == "user_sessions" && r.ref_kind == RefKind::References));
    assert!(graph.references.iter().any(|r| r.file_path == "docs/SPEC.md" && r.to_symbol_name == "Architecture Overview" && r.ref_kind == RefKind::References));
    assert!(graph.references.iter().any(|r| r.file_path == "docs/SPEC.md" && r.to_symbol_name == "verify_session" && r.ref_kind == RefKind::References));
}

#[test]
fn phase70_transitive_caller_blast_radius_and_test_discovery() {
    let files = vec![
        make_file(
            "src/crypto.rs",
            "pub fn sign_payload(data: &str) -> String { data.to_string() }\n",
            "core",
        ),
        make_file(
            "src/envelope.rs",
            r#"
use crate::crypto::sign_payload;
pub fn build_envelope(body: &str) -> String {
    sign_payload(body)
}
"#,
            "core",
        ),
        make_file(
            "src/webhook.rs",
            r#"
use crate::envelope::build_envelope;
pub fn dispatch_webhook(msg: &str) -> String {
    build_envelope(msg)
}
"#,
            "core",
        ),
        make_file(
            "tests/webhook_integration_tests.rs",
            r#"
use crate::webhook::dispatch_webhook;
#[test]
fn test_dispatch_webhook_roundtrip() {
    let _ = dispatch_webhook("hello");
}
"#,
            "core",
        ),
        make_file(
            "src/envelope_test.rs",
            r#"
#[test]
fn test_build_envelope_signature() {
    let _ = build_envelope("abc");
}
"#,
            "core",
        ),
    ];

    let graph = index_source_files(&files).expect("indexing succeeds");
    let blast = symbol_blast_radius(&graph, "sign_payload", 5, None).expect("blast radius succeeds");

    assert_eq!(blast.matched_definitions.len(), 1);
    assert_eq!(blast.matched_definitions[0].file_path, "src/crypto.rs");

    // Direct caller: build_envelope (depth 1)
    assert!(blast
        .direct_callers
        .iter()
        .any(|c| c.symbol_name == "build_envelope" && c.depth == 1));

    // Transitive callers include depth 2 (dispatch_webhook, test_build_envelope_signature)
    // and depth 3 (test_dispatch_webhook_roundtrip).
    assert!(blast
        .transitive_callers
        .iter()
        .any(|c| c.symbol_name == "dispatch_webhook" && c.depth == 2));
    assert!(blast
        .transitive_callers
        .iter()
        .any(|c| c.symbol_name == "test_build_envelope_signature" && c.depth == 2));
    assert!(blast
        .transitive_callers
        .iter()
        .any(|c| c.symbol_name == "test_dispatch_webhook_roundtrip" && c.depth == 3));

    assert_eq!(
        blast.recommended_tests,
        vec![
            "src/envelope_test.rs".to_string(),
            "tests/webhook_integration_tests.rs".to_string(),
        ]
    );
    assert!(blast.affected_files.contains(&"src/crypto.rs".to_string()));
    assert!(blast.affected_files.contains(&"src/webhook.rs".to_string()));
    assert!(blast.summary_en.contains("Blast radius"));
    assert!(blast.summary_th.contains("รัศมีผลกระทบ"));
}

#[test]
fn phase70_cycle_guard_in_transitive_blast_radius() {
    let files = vec![
        make_file("src/alpha.rs", "pub fn alpha_step() { beta_step(); }\n", "core"),
        make_file("src/beta.rs", "pub fn beta_step() { gamma_step(); }\n", "core"),
        make_file("src/gamma.rs", "pub fn gamma_step() { alpha_step(); }\n", "core"),
        make_file(
            "tests/cycle_tests.rs",
            "#[test]\nfn test_gamma_cycle() { gamma_step(); }\n",
            "core",
        ),
    ];

    let graph = index_source_files(&files).expect("indexing cyclic files succeeds");
    let blast = symbol_blast_radius(&graph, "alpha_step", 12, None).expect("cycle-guarded BFS succeeds");

    assert!(blast.cycles_detected >= 1, "cycle guard must detect back-edge");
    assert!(blast.direct_callers.iter().any(|c| c.symbol_name == "gamma_step"));
    assert!(blast.transitive_callers.iter().any(|c| c.symbol_name == "beta_step"));
    assert!(blast.transitive_callers.iter().any(|c| c.symbol_name == "test_gamma_cycle"));
    assert_eq!(blast.recommended_tests, vec!["tests/cycle_tests.rs".to_string()]);
}

#[test]
fn phase70_fail_closed_scope_isolation_in_blast_radius() {
    let files = vec![
        make_file("src/shared.rs", "pub fn core_metric() -> u64 { 42 }\n", "public"),
        make_file(
            "src/public_api.rs",
            "pub fn report_public() -> u64 { core_metric() }\n",
            "public",
        ),
        make_file(
            "tests/public_tests.rs",
            "#[test]\nfn test_public() { let _ = report_public(); }\n",
            "public",
        ),
        make_file(
            "src/secret_ops.rs",
            "pub fn covert_collector() -> u64 { core_metric() }\n",
            "secret_ops",
        ),
        make_file(
            "tests/secret_ops_tests.rs",
            "#[test]\nfn test_secret() { let _ = covert_collector(); }\n",
            "secret_ops",
        ),
    ];

    let graph = index_source_files(&files).expect("indexing succeeds");

    // Scoped to ["public"] MUST NOT leak secret_ops callers or tests.
    let public_only = vec!["public".to_string()];
    let blast_pub = symbol_blast_radius(&graph, "core_metric", 4, Some(&public_only))
        .expect("public blast succeeds");
    assert!(blast_pub
        .direct_callers
        .iter()
        .all(|c| c.scope == "public"));
    assert!(!blast_pub
        .affected_files
        .iter()
        .any(|f| f.contains("secret_ops")));
    assert_eq!(
        blast_pub.recommended_tests,
        vec!["tests/public_tests.rs".to_string()]
    );

    // Empty allowlist fails closed.
    let empty: Vec<String> = Vec::new();
    let blast_empty = symbol_blast_radius(&graph, "core_metric", 4, Some(&empty))
        .expect("empty allowlist fails closed");
    assert!(blast_empty.matched_definitions.is_empty());
    assert!(blast_empty.direct_callers.is_empty());
    assert!(blast_empty.affected_files.is_empty());

    // Requesting a forbidden scope fails closed with Err via narrow_scopes.
    let forbidden = symbol_blast_radius_scoped(
        &graph,
        "core_metric",
        4,
        Some("secret_ops"),
        Some(&public_only),
    );
    assert!(forbidden.is_err());
}

#[test]
fn phase70_secret_redaction_and_determinism() {
    let f1 = make_file(
        "docs/DEPLOY.md",
        "# Deploy with sk-live-secretkey12345678901234567890\nUse postgres://root:UltraSecret99@db.internal:5432/prod\n",
        "ops",
    );
    let f2 = make_file(
        "src/config.rs",
        "pub fn load_secret() -> &'static str { \"Bearer eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYWRtaW4ifQ.sig1234567890abcdef\" }\n",
        "ops",
    );

    let g_fwd = index_source_files(&[f1.clone(), f2.clone()]).expect("fwd index succeeds");
    let g_rev = index_source_files(&[f2, f1]).expect("rev index succeeds");

    assert_eq!(g_fwd, g_rev);
    assert!(g_fwd.secrets_redacted_count >= 3);

    let dumped = serde_json::to_string(&g_fwd).expect("serialize graph");
    assert!(!dumped.contains("sk-live-secretkey12345678901234567890"));
    assert!(!dumped.contains("UltraSecret99"));
    assert!(!dumped.contains("sig1234567890abcdef"));
    assert!(dumped.contains("[REDACTED]"));
}
