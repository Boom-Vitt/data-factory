use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::memory::remember;
use panyaforge::brain::types::{BrainIngestConfig, MemoryKind, RememberRequest};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::code_impact::{
    save_code_impact, CodeEdge, CodeImpactIndex, CodeLanguage, CodeSymbol,
};
use panyaforge::graphrag::hippo::{
    hippo_dual_graph_path, synaptic_weights_path, ConductanceQueryRequest, HippoQueryRequest,
};
use panyaforge::rag::{
    predict_next_context_scoped, query_wave2_hippo_scoped, ProspectiveContextRequest,
    Wave2PprConfig, Wave2PprRequest,
};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn write_note(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directories for test note");
    }
    fs::write(path, content).expect("write test note");
}

fn ingest_dir(paths: &StorePaths, dir: &Path, namespace: &str) {
    let cfg = BrainIngestConfig {
        namespace: namespace.to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![dir.to_string_lossy().to_string()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    ingest_brain(paths, &cfg).expect("ingest isolated test vault directory");
}

fn make_wave2_request(
    query: &str,
    namespace: Option<&str>,
    as_of: Option<&str>,
    top_k: usize,
) -> Wave2PprRequest {
    Wave2PprRequest {
        conductance: ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: query.to_string(),
                top_k,
                namespace: namespace.map(str::to_string),
                ..HippoQueryRequest::default()
            },
            as_of: as_of.map(str::to_string),
            ..ConductanceQueryRequest::default()
        },
        wave2_config: Wave2PprConfig::default(),
    }
}

fn save_gateway_code_impact(paths: &StorePaths) {
    let index = CodeImpactIndex {
        version: 1,
        built_at: "2026-12-27T00:00:00Z".to_string(),
        root_dir: None,
        files_indexed: vec![
            "src/gateway.rs".to_string(),
            "src/server.rs".to_string(),
            "tests/gateway_tests.rs".to_string(),
        ],
        symbols: vec![CodeSymbol {
            id: "sym:src/gateway.rs:handle_gateway".to_string(),
            name: "handle_gateway".to_string(),
            kind: "fn".to_string(),
            file_path: "src/gateway.rs".to_string(),
            line: 1,
            language: CodeLanguage::Rust,
            exported: true,
        }],
        edges: vec![
            CodeEdge {
                from_file: "src/server.rs".to_string(),
                to_file: "src/gateway.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "handle_gateway".to_string(),
            },
            CodeEdge {
                from_file: "tests/gateway_tests.rs".to_string(),
                to_file: "src/gateway.rs".to_string(),
                relation: "tests".to_string(),
                symbol_or_ref: "handle_gateway".to_string(),
            },
        ],
        routes: Vec::new(),
        mcp_tools: Vec::new(),
    };
    save_code_impact(paths, &index).expect("save isolated code impact index");
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

#[test]
fn e2e_wave2_inhibitory_ppr_discovers_hidden_second_hop_passage() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("naga_gateway.md"),
        "# NagaGateway Architecture\n\n\
         [[NagaGateway]] delegates signing to [[KraitVault]].\n\
         Inbound signing traffic on [[NagaGateway]] forwards every request to [[KraitVault]].\n",
    );
    write_note(
        &vault_dir.path().join("krait_vault.md"),
        "# KraitVault Signing Policy\n\n\
         [[KraitVault]] rotates Ed25519 keys in HSM-Slot-7 every 14 days.\n\
         Automated rotation audits verify the Ed25519 key cycle in HSM-Slot-7 on a 14-day interval.\n",
    );
    write_note(
        &vault_dir.path().join("naga_gateway_metrics.md"),
        "# NagaGateway Telemetry\n\n\
         [[NagaGateway]] emits request latency histograms and connection pool gauges to Prometheus.\n",
    );
    write_note(
        &vault_dir.path().join("naga_gateway_probes.md"),
        "# NagaGateway Health Probes\n\n\
         [[NagaGateway]] exposes readiness and liveness status endpoints every 30 seconds.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");

    let req = make_wave2_request("NagaGateway Ed25519 key rotation interval", None, None, 6);
    let resp = query_wave2_hippo_scoped(&paths, &req, None)
        .expect("wave2 inhibitory PPR query should succeed");

    assert!(
        resp.hits.iter().any(|hit| {
            hit.doc_title.contains("KraitVault")
                || hit.preview.contains("KraitVault")
                || hit.preview.contains("HSM-Slot-7")
        }),
        "expected KraitVault second-hop passage in Wave-2 hits, got: {:?}",
        resp.hits
            .iter()
            .map(|h| (&h.doc_title, &h.preview))
            .collect::<Vec<_>>()
    );
    assert!(
        resp.sufficiency_after.facet_coverage_ratio >= resp.sufficiency_before.facet_coverage_ratio,
        "expected sufficiency coverage to be non-decreasing: before={}, after={}",
        resp.sufficiency_before.facet_coverage_ratio,
        resp.sufficiency_after.facet_coverage_ratio
    );
    assert!(
        !resp.trace_en.trim().is_empty(),
        "expected non-empty English Wave-2 trace"
    );
    assert!(
        !resp.trace_th.trim().is_empty(),
        "expected non-empty Thai Wave-2 trace"
    );
}

#[test]
fn e2e_wave2_bilingual_thai_english_facet_sufficiency_and_fast_path() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("saifa_project.md"),
        "# โครงการสายฟ้า\n\n\
         [[โครงการสายฟ้า]] เชื่อมต่อระบบจัดเก็บเอกสารผ่าน [[คลังข้อมูลทับทิม]] สำหรับทุกบริการภายใน\n\
         สถาปัตยกรรม [[โครงการสายฟ้า]] กำหนดเส้นทางข้อมูลทั้งหมดไปยัง [[คลังข้อมูลทับทิม]]\n",
    );
    write_note(
        &vault_dir.path().join("tubtim_vault.md"),
        "# คลังข้อมูลทับทิม\n\n\
         [[คลังข้อมูลทับทิม]] บังคับใช้การเข้ารหัส TLS 1.3 port 9443 สำหรับการเชื่อมต่อทั้งหมด\n\
         Endpoint [[คลังข้อมูลทับทิม]] listens exclusively over TLS 1.3 port 9443.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");

    let req = make_wave2_request("โครงการสายฟ้า TLS 1.3 port 9443", None, None, 6);
    let resp = query_wave2_hippo_scoped(&paths, &req, None)
        .expect("bilingual Thai/English Wave-2 query should succeed");

    let has_thai_bridge = resp.hits.iter().any(|hit| {
        hit.doc_title.contains("โครงการสายฟ้า") || hit.preview.contains("โครงการสายฟ้า")
    });
    let has_tls_vault = resp.hits.iter().any(|hit| {
        (hit.doc_title.contains("คลังข้อมูลทับทิม") || hit.preview.contains("คลังข้อมูลทับทิม"))
            && (hit.preview.contains("TLS 1.3") || hit.preview.contains("9443"))
    });

    assert!(
        has_thai_bridge,
        "expected Thai bridge note โครงการสายฟ้า in hits, got: {:?}",
        resp.hits
            .iter()
            .map(|h| (&h.doc_title, &h.preview))
            .collect::<Vec<_>>()
    );
    assert!(
        has_tls_vault,
        "expected TLS 1.3 port 9443 vault note คลังข้อมูลทับทิม in hits, got: {:?}",
        resp.hits
            .iter()
            .map(|h| (&h.doc_title, &h.preview))
            .collect::<Vec<_>>()
    );
    assert!(
        resp.sufficiency_after.facet_coverage_ratio >= 0.5,
        "expected bilingual facet coverage >= 0.5, got {}",
        resp.sufficiency_after.facet_coverage_ratio
    );
    assert!(
        !resp.trace_en.trim().is_empty(),
        "expected non-empty English trace for bilingual query"
    );
    assert!(
        !resp.trace_th.trim().is_empty(),
        "expected non-empty Thai trace for bilingual query"
    );
}

#[test]
fn e2e_prospective_prefetch_unifies_wave2_adrs_rules_and_code_blast_radius() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("adr_009_gateway_migration.md"),
        "# ADR-009 Gateway Migration\n\n\
         Status: Accepted\n\n\
         For [[GatewayMigration]], we chose Axum over Actix because Axum integrates cleanly with \
         Tower middleware and simplifies gateway deployment migration.\n\
         Rejected Actix instead of Axum due to heavier actor runtime coupling in `src/gateway.rs`.\n",
    );
    write_note(
        &vault_dir.path().join("gateway_deployment_runbook.md"),
        "# Gateway Deployment Runbook\n\n\
         [[GatewayMigration]] requires canary verification and `src/server.rs` smoke checks \
         before rolling out gateway deployment updates.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");

    remember(
        &paths,
        RememberRequest {
            content: "Always run cargo clippy before deploying gateway changes".to_string(),
            title: Some("Gateway deployment clippy rule".to_string()),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("default".to_string()),
            tags: vec!["standing_rule".to_string(), "gateway".to_string()],
            pinned: true,
            importance: Some(0.95),
            ..RememberRequest::default()
        },
    )
    .expect("remember gateway standing rule");

    save_gateway_code_impact(&paths);

    let req = ProspectiveContextRequest {
        query: "gateway deployment migration".into(),
        active_file: Some("src/gateway.rs".into()),
        ..Default::default()
    };
    let resp = predict_next_context_scoped(&paths, &req, None)
        .expect("unscoped prospective prefetch should succeed");

    assert!(
        !resp.next_hop_passages.is_empty(),
        "expected non-empty next_hop_passages"
    );
    assert!(
        !resp.decision_warnings.is_empty(),
        "expected non-empty ADR decision_warnings"
    );
    assert!(
        !resp.workflow_and_rule_hints.is_empty(),
        "expected non-empty workflow_and_rule_hints from standing rule"
    );

    let blast = resp
        .code_blast_hint
        .as_ref()
        .expect("expected code_blast_hint for unscoped call with active_file");
    assert!(
        !blast.omitted_for_scope,
        "unscoped caller should receive full code blast radius"
    );
    assert!(
        blast.direct_dependents.iter().any(|dep| dep == "src/server.rs"),
        "expected src/server.rs in direct_dependents, got {:?}",
        blast.direct_dependents
    );
    assert!(
        !resp.anticipatory_brief_en.trim().is_empty(),
        "expected non-empty English anticipatory brief"
    );
    assert!(
        !resp.anticipatory_brief_th.trim().is_empty(),
        "expected non-empty Thai anticipatory brief"
    );
}

#[test]
fn e2e_prospective_prefetch_scoped_guest_omits_code_impact_with_zero_disk_writes() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let alpha_dir = tempdir().expect("create isolated alpha vault dir");
    let beta_dir = tempdir().expect("create isolated beta vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &alpha_dir.path().join("alpha_adr_gateway.md"),
        "# ADR-101 Alpha Gateway Migration\n\n\
         [[AlphaGateway]] chose Axum over Actix because Alpha routing requires deterministic \
         gateway deployment checks.\n",
    );
    write_note(
        &alpha_dir.path().join("alpha_runbook.md"),
        "# Alpha Routing Runbook\n\n\
         [[AlphaGateway]] forwards metrics to [[AlphaTelemetry]] during gateway deployment.\n",
    );
    write_note(
        &beta_dir.path().join("beta_adr_gateway.md"),
        "# ADR-202 Beta Gateway Migration\n\n\
         [[BetaGateway]] chose BetaCustom over Legacy because beta-only routing handles \
         restricted beta deployment records.\n",
    );
    write_note(
        &beta_dir.path().join("beta_runbook.md"),
        "# Beta Routing Runbook\n\n\
         [[BetaGateway]] archives beta records in [[BetaArchive]] during gateway deployment.\n",
    );

    ingest_dir(&paths, alpha_dir.path(), "alpha");
    ingest_dir(&paths, beta_dir.path(), "beta");

    remember(
        &paths,
        RememberRequest {
            content: "Alpha standing rule: always verify alpha gateway routing before deploy"
                .to_string(),
            title: Some("Alpha gateway deploy rule".to_string()),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("alpha".to_string()),
            tags: vec!["standing_rule".to_string(), "gateway".to_string()],
            pinned: true,
            importance: Some(0.95),
            ..RememberRequest::default()
        },
    )
    .expect("remember alpha standing rule");

    remember(
        &paths,
        RememberRequest {
            content: "Beta standing rule: always verify beta gateway routing before deploy"
                .to_string(),
            title: Some("Beta gateway deploy rule".to_string()),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("beta".to_string()),
            tags: vec!["standing_rule".to_string(), "gateway".to_string()],
            pinned: true,
            importance: Some(0.95),
            ..RememberRequest::default()
        },
    )
    .expect("remember beta standing rule");

    save_gateway_code_impact(&paths);

    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "precondition: hippo_dual_graph.json must not exist before scoped prefetch"
    );
    assert!(
        !synaptic_weights_path(&paths).exists(),
        "precondition: synaptic_weights.json must not exist before scoped prefetch"
    );

    let req_with_active_file = ProspectiveContextRequest {
        query: "gateway routing deployment migration".to_string(),
        active_file: Some("src/gateway.rs".to_string()),
        include_code_impact: true,
        include_workflows: true,
        ..ProspectiveContextRequest::default()
    };
    let scoped = predict_next_context_scoped(
        &paths,
        &req_with_active_file,
        Some(&["alpha".to_string()]),
    )
    .expect("scoped guest prospective prefetch should succeed");

    for hit in &scoped.next_hop_passages {
        assert!(!contains_ci(&hit.doc_id, "beta"), "leaked beta doc_id");
        assert!(
            !contains_ci(&hit.doc_title, "beta"),
            "leaked beta doc_title: {}",
            hit.doc_title
        );
        assert!(
            !contains_ci(&hit.namespace, "beta"),
            "leaked beta namespace: {}",
            hit.namespace
        );
        assert!(
            !contains_ci(&hit.preview, "beta"),
            "leaked beta preview: {}",
            hit.preview
        );
        assert!(
            hit.matched_triples
                .iter()
                .all(|triple| !contains_ci(triple, "beta")),
            "leaked beta in matched_triples"
        );
        assert!(
            hit.matched_phrases
                .iter()
                .all(|phrase| !contains_ci(phrase, "beta")),
            "leaked beta in matched_phrases"
        );
    }

    for link in &scoped.predicted_latent_links {
        assert!(!contains_ci(&link.phrase_a, "beta"));
        assert!(!contains_ci(&link.surface_a, "beta"));
        assert!(!contains_ci(&link.phrase_b, "beta"));
        assert!(!contains_ci(&link.surface_b, "beta"));
        assert!(link
            .shared_witnesses
            .iter()
            .all(|w| !contains_ci(w, "beta")));
        assert!(link.namespaces.iter().all(|ns| !contains_ci(ns, "beta")));
    }

    for warning in &scoped.decision_warnings {
        assert!(!contains_ci(&warning.title, "beta"));
        assert!(!contains_ci(&warning.status, "beta"));
        assert!(!contains_ci(&warning.summary, "beta"));
        assert!(warning
            .rejected_alternatives
            .iter()
            .all(|alt| !contains_ci(alt, "beta")));
        assert!(warning
            .related_files
            .iter()
            .all(|file| !contains_ci(file, "beta")));
    }

    for hint in &scoped.workflow_and_rule_hints {
        assert!(!contains_ci(&hint.source_kind, "beta"));
        assert!(!contains_ci(&hint.title, "beta"));
        assert!(!contains_ci(&hint.detail, "beta"));
        assert!(!contains_ci(&hint.namespace, "beta"));
    }

    assert!(
        !contains_ci(&scoped.anticipatory_brief_en, "beta"),
        "leaked beta in anticipatory_brief_en: {}",
        scoped.anticipatory_brief_en
    );
    assert!(
        !contains_ci(&scoped.anticipatory_brief_th, "beta"),
        "leaked beta in anticipatory_brief_th: {}",
        scoped.anticipatory_brief_th
    );

    assert!(
        scoped
            .code_blast_hint
            .as_ref()
            .is_some_and(|h| h.omitted_for_scope && h.direct_dependents.is_empty()),
        "scoped guest must omit repo-global code blast radius, got {:?}",
        scoped.code_blast_hint
    );

    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "scoped guest prefetch must perform zero writes to hippo_dual_graph.json"
    );
    assert!(
        !synaptic_weights_path(&paths).exists(),
        "scoped guest prefetch must perform zero writes to synaptic_weights.json"
    );
}

#[test]
fn e2e_wave2_and_prospective_fail_closed_on_empty_scope_and_invalid_inputs() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("seed.md"),
        "# Seed Note\n\n[[SeedService]] handles health checks.\n",
    );
    ingest_dir(&paths, vault_dir.path(), "default");

    let valid_wave2 = make_wave2_request("SeedService health checks", None, None, 4);
    let valid_prospective = ProspectiveContextRequest {
        query: "SeedService health checks".to_string(),
        ..ProspectiveContextRequest::default()
    };

    // Empty scope slice must fail closed on both endpoints.
    assert!(
        query_wave2_hippo_scoped(&paths, &valid_wave2, Some(&[])).is_err(),
        "query_wave2_hippo_scoped must reject empty allowed_scopes"
    );
    assert!(
        predict_next_context_scoped(&paths, &valid_prospective, Some(&[])).is_err(),
        "predict_next_context_scoped must reject empty allowed_scopes"
    );

    // NUL byte in query must fail closed.
    let nul_wave2 = make_wave2_request("SeedService\0injected", None, None, 4);
    let nul_prospective = ProspectiveContextRequest {
        query: "SeedService\0injected".to_string(),
        ..ProspectiveContextRequest::default()
    };
    assert!(
        query_wave2_hippo_scoped(&paths, &nul_wave2, None).is_err(),
        "query_wave2_hippo_scoped must reject NUL bytes in query"
    );
    assert!(
        predict_next_context_scoped(&paths, &nul_prospective, None).is_err(),
        "predict_next_context_scoped must reject NUL bytes in query"
    );

    // Path-traversal namespace "../etc" must fail closed.
    let traversal_wave2 = make_wave2_request("SeedService", Some("../etc"), None, 4);
    let traversal_prospective = ProspectiveContextRequest {
        query: "SeedService".to_string(),
        namespace: Some("../etc".to_string()),
        ..ProspectiveContextRequest::default()
    };
    assert!(
        query_wave2_hippo_scoped(&paths, &traversal_wave2, None).is_err(),
        "query_wave2_hippo_scoped must reject path-traversal namespace"
    );
    assert!(
        predict_next_context_scoped(&paths, &traversal_prospective, None).is_err(),
        "predict_next_context_scoped must reject path-traversal namespace"
    );

    // Invalid bi-temporal as_of timestamp must fail closed.
    let invalid_as_of_wave2 = make_wave2_request("SeedService", None, Some("not-a-valid-date"), 4);
    let invalid_as_of_prospective = ProspectiveContextRequest {
        query: "SeedService".to_string(),
        as_of: Some("not-a-valid-date".to_string()),
        ..ProspectiveContextRequest::default()
    };
    assert!(
        query_wave2_hippo_scoped(&paths, &invalid_as_of_wave2, None).is_err(),
        "query_wave2_hippo_scoped must reject invalid as_of"
    );
    assert!(
        predict_next_context_scoped(&paths, &invalid_as_of_prospective, None).is_err(),
        "predict_next_context_scoped must reject invalid as_of"
    );
}
