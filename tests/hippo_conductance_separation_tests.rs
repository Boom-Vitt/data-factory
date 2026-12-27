use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::types::BrainIngestConfig;
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    build_and_save_hippo_dual_graph, classify_hippo_query_intent, hippo_dual_graph_path,
    query_hippo_conductance_scoped, query_hippo_with_conductance, ConductanceProfile,
    ConductanceQueryRequest, HippoQueryIntent, HippoQueryRequest, HippoRetrievalMode,
    PatternSeparationConfig,
};
use std::collections::HashSet;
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

fn normalize_key(value: &str) -> String {
    value
        .trim()
        .to_lowercase()
        .replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn count_entries_in_dir(dir: &Path) -> usize {
    if !dir.exists() {
        return 0;
    }
    fs::read_dir(dir)
        .expect("read directory entries")
        .count()
}

#[test]
fn e2e_bilingual_query_intent_classification_all_seven_intents() {
    let en_cases = [
        (
            "What changed after we migrated CoreAPI in Q4 2026?",
            HippoQueryIntent::Temporal,
        ),
        (
            "Why did we make this ADR decision instead of the rejected alternative?",
            HippoQueryIntent::Causal,
        ),
        (
            "What is the blast radius and callers if we refactor hippo::ppr in ppr.rs?",
            HippoQueryIntent::CodeImpact,
        ),
        (
            "Give an overall architecture overview and big picture summary",
            HippoQueryIntent::Thematic,
        ),
        (
            "How to troubleshoot and recover the deploy workflow using the runbook steps?",
            HippoQueryIntent::Procedural,
        ),
        (
            "Show the indirect relationship and link between payment relay and audit vault chain",
            HippoQueryIntent::MultiHop,
        ),
        (
            "vector index chunking parameters",
            HippoQueryIntent::Balanced,
        ),
    ];

    for (query, expected) in en_cases {
        let (intent, confidence, cues) = classify_hippo_query_intent(query, None);
        assert_eq!(intent, expected, "EN intent mismatch for query: {query}");
        assert!(
            (0.40..=0.98).contains(&confidence),
            "EN confidence out of range ({confidence}) for query: {query}"
        );
        if expected == HippoQueryIntent::Balanced {
            assert!(
                cues.is_empty(),
                "expected empty cues for Balanced EN query: {query}"
            );
        } else {
            assert!(
                !cues.is_empty(),
                "expected matched cues for {expected:?} EN query: {query}"
            );
        }
        assert_eq!(ConductanceProfile::for_intent(intent).intent, expected);
    }

    let th_cases = [
        (
            "ระบบย้ายจากโครงสร้างเดิมเมื่อก่อนมาเป็นเวอร์ชันล่าสุดตอนไหน",
            HippoQueryIntent::Temporal,
        ),
        (
            "ทำไมทีมถึงตัดสินใจเลือกทางเลือกนี้ มีเหตุผลและข้อดีข้อเสียอย่างไร",
            HippoQueryIntent::Causal,
        ),
        (
            "ถ้าแก้โค้ดโมดูลนี้จะกระทบส่วนที่เรียกใช้และพึ่งพาอะไรบ้าง",
            HippoQueryIntent::CodeImpact,
        ),
        (
            "ช่วยสรุปภาพรวมและสถาปัตยกรรมโครงสร้างทั้งหมดของระบบ",
            HippoQueryIntent::Thematic,
        ),
        (
            "ขอวิธีและขั้นตอนการติดตั้งรวมถึงแก้ปัญหาตามคู่มือ",
            HippoQueryIntent::Procedural,
        ),
        (
            "สองบริการนี้เชื่อมโยงความสัมพันธ์กันผ่านส่วนใด",
            HippoQueryIntent::MultiHop,
        ),
        (
            "บันทึกการประชุมประจำสัปดาห์ของทีมผลิตภัณฑ์",
            HippoQueryIntent::Balanced,
        ),
    ];

    for (query, expected) in th_cases {
        let (intent, confidence, cues) = classify_hippo_query_intent(query, None);
        assert_eq!(intent, expected, "TH intent mismatch for query: {query}");
        assert!(
            (0.40..=0.98).contains(&confidence),
            "TH confidence out of range ({confidence}) for query: {query}"
        );
        if expected == HippoQueryIntent::Balanced {
            assert!(
                cues.is_empty(),
                "expected empty cues for Balanced TH query: {query}"
            );
        } else {
            assert!(
                !cues.is_empty(),
                "expected matched cues for {expected:?} TH query: {query}"
            );
        }
        assert_eq!(ConductanceProfile::for_intent(intent).intent, expected);
    }

    // Explicit `as_of` must force Temporal intent even on strongly Causal EN and TH queries.
    let (en_forced, en_conf, en_cues) = classify_hippo_query_intent(
        "Why did we make this ADR decision instead of the rejected alternative?",
        Some("2026-03-15"),
    );
    assert_eq!(en_forced, HippoQueryIntent::Temporal);
    assert!((0.92..=0.98).contains(&en_conf));
    assert!(
        en_cues.iter().any(|c| c == "as_of"),
        "expected 'as_of' cue when as_of is provided, got: {en_cues:?}"
    );

    let (th_forced, th_conf, th_cues) = classify_hippo_query_intent(
        "ทำไมทีมถึงตัดสินใจเลือกทางเลือกนี้ มีเหตุผลและข้อดีข้อเสียอย่างไร",
        Some("2026-03-15"),
    );
    assert_eq!(th_forced, HippoQueryIntent::Temporal);
    assert!((0.92..=0.98).contains(&th_conf));
    assert!(
        th_cues.iter().any(|c| c == "as_of"),
        "expected 'as_of' cue for Thai query with as_of, got: {th_cues:?}"
    );

    // Whitespace-only `as_of` must NOT force Temporal override.
    let (blank_intent, _, blank_cues) = classify_hippo_query_intent(
        "Why did we make this ADR decision instead of the rejected alternative?",
        Some("   "),
    );
    assert_eq!(blank_intent, HippoQueryIntent::Causal);
    assert!(!blank_cues.iter().any(|c| c == "as_of"));
}

#[test]
fn e2e_dentate_gyrus_hub_inhibition_beats_uninhibited_ppr() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    // 20 generic housekeeping notes give `CorePlatform` >= 20 incident factual/containment edges
    // and high document frequency, turning it into a classic generic hub phrase.
    let hub_targets = [
        "AlpineClock",
        "BasaltLens",
        "CinderCrate",
        "DeltaSprout",
        "EmberQuill",
        "FjordLantern",
        "GraniteBell",
        "HarborSpool",
        "IvoryLatch",
        "JasperKnob",
        "KestrelClip",
        "LindenRivet",
        "MarbleHinge",
        "NectarValve",
        "OpalBracket",
        "PebbleTrellis",
        "QuartzNozzle",
        "RedwoodPulley",
        "SlateGasket",
        "TimberFlange",
    ];
    for (idx, target) in hub_targets.iter().enumerate() {
        let num = idx + 1;
        write_note(
            &vault_dir.path().join(format!("hub_clutter_{num:02}.md")),
            &format!(
                "---\n\
                 title: \"housekeeping log {num:02}\"\n\
                 ---\n\
                 [[CorePlatform]] depends on [[{target}]] during routine scheduling.\n"
            ),
        );
    }

    // Specific 2-hop bridge: PaymentRelay -> LedgerSigner -> AuditVault.
    write_note(
        &vault_dir.path().join("bridge_payment_relay.md"),
        "---\n\
         title: \"Payment Relay Signing Flow\"\n\
         ---\n\
         [[CorePlatform]] routes checkout traffic via [[PaymentRelay]]. \
         [[PaymentRelay]] uses [[LedgerSigner]] for cryptographic settlement routing.\n",
    );
    write_note(
        &vault_dir.path().join("bridge_audit_vault.md"),
        "---\n\
         title: \"Ledger Audit Custody\"\n\
         ---\n\
         [[LedgerSigner]] decided to use [[AuditVault]] for immutable custody proofs.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build hub-inhibition dual graph");

    let audit_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Ledger Audit Custody"))
        .expect("find AuditVault bridge target passage");
    let hub_passage_ids: HashSet<String> = graph
        .passages
        .iter()
        .filter(|p| p.doc_title.to_lowercase().contains("housekeeping log"))
        .map(|p| p.id.clone())
        .collect();
    assert_eq!(
        hub_passage_ids.len(),
        20,
        "expected all 20 generic hub clutter passages in dual graph"
    );

    let query = "CorePlatform PaymentRelay LedgerSigner bridge chain";

    let inhibited_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: query.to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 6,
            ..HippoQueryRequest::default()
        },
        intent_override: None,
        as_of: None,
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig {
            enabled: true,
            hub_inhibition_strength: 0.65,
            min_hub_degree: 8,
            ..PatternSeparationConfig::default()
        },
    };
    let uninhibited_req = ConductanceQueryRequest {
        pattern_separation: PatternSeparationConfig {
            enabled: false,
            ..PatternSeparationConfig::default()
        },
        ..inhibited_req.clone()
    };

    let inhibited = query_hippo_with_conductance(&graph, &inhibited_req)
        .expect("run conductance query with Dentate-Gyrus hub inhibition");
    let uninhibited = query_hippo_with_conductance(&graph, &uninhibited_req)
        .expect("run uninhibited conductance baseline query");

    assert!(inhibited.pattern_separation.enabled);
    assert!(
        !inhibited.pattern_separation.inhibited_hubs.is_empty(),
        "expected Dentate-Gyrus Pattern Separation to inhibit CorePlatform hub, report: {:?}",
        inhibited.pattern_separation
    );
    assert!(
        inhibited.pattern_separation.inhibited_hubs.iter().any(|h| {
            normalize_key(&h.surface) == "coreplatform"
                && h.conductance_factor < 1.0
                && h.degree >= 20
        }),
        "expected CorePlatform in inhibited_hubs with conductance_factor < 1.0, got: {:?}",
        inhibited.pattern_separation.inhibited_hubs
    );
    assert!(
        uninhibited.pattern_separation.inhibited_hubs.is_empty(),
        "uninhibited baseline must not record inhibited hubs, got: {:?}",
        uninhibited.pattern_separation.inhibited_hubs
    );

    let inhibited_audit = inhibited
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == audit_passage.id)
        .expect("inhibited conductance query must return AuditVault bridge target passage");
    assert!(
        inhibited_audit.rank <= 2,
        "expected AuditVault bridge target in top 2 hits, got rank #{} (hits: {:?})",
        inhibited_audit.rank,
        inhibited
            .response
            .hits
            .iter()
            .map(|h| (h.rank, &h.doc_title, h.score, h.ppr_score))
            .collect::<Vec<_>>()
    );

    for hit in &inhibited.response.hits {
        if hub_passage_ids.contains(&hit.passage_id) {
            assert!(
                inhibited_audit.rank < hit.rank && inhibited_audit.score > hit.score,
                "AuditVault bridge target (rank={}, score={}) must outrank generic hub clutter '{}' (rank={}, score={})",
                inhibited_audit.rank,
                inhibited_audit.score,
                hit.doc_title,
                hit.rank,
                hit.score
            );
        }
    }

    if let Some(uninhibited_audit) = uninhibited
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == audit_passage.id)
    {
        assert!(
            inhibited_audit.rank <= uninhibited_audit.rank
                && inhibited_audit.ppr_score >= uninhibited_audit.ppr_score,
            "hub inhibition must preserve or boost AuditVault bridge target vs uninhibited PPR: inhibited=(rank={}, ppr={}) vs uninhibited=(rank={}, ppr={})",
            inhibited_audit.rank,
            inhibited_audit.ppr_score,
            uninhibited_audit.rank,
            uninhibited_audit.ppr_score
        );
    }
}

#[test]
fn e2e_dentate_gyrus_orthogonalization_diversifies_near_duplicate_hits() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    // 3 near-duplicate passages on the same cache topic (high Jaccard overlap >= 0.72,
    // distinct 1-word region suffixes so each document has a unique content hash).
    for (idx, region) in ["alpha", "beta", "gamma"].iter().enumerate() {
        let num = idx + 1;
        write_note(
            &vault_dir.path().join(format!("cache_eviction_dup_{num}.md")),
            &format!(
                "---\n\
                 title: \"Redis Cache Eviction Policy\"\n\
                 ---\n\
                 [[CacheService]] uses [[RedisCluster]] with LRU eviction policy for low latency \
                 session caching, automatic failover recovery, memory ceiling enforcement, and \
                 shard replica synchronization in region {region}.\n"
            ),
        );
    }

    // 1 distinct complementary passage sharing the CacheService topic anchor.
    write_note(
        &vault_dir.path().join("cache_telemetry_playbook.md"),
        "---\n\
         title: \"Cache Telemetry and Prewarming Playbook\"\n\
         ---\n\
         [[CacheService]] exports [[PrometheusMetrics]] histograms for cold start prewarming, \
         stampede circuit breakers, keyspace fragmentation alerts, and canary rollout checks.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build orthogonalization dual graph");

    let distinct_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Cache Telemetry and Prewarming Playbook"))
        .expect("find distinct complementary cache passage");

    let separated_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "CacheService RedisCluster eviction policy".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 3,
            ..HippoQueryRequest::default()
        },
        intent_override: None,
        as_of: None,
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig {
            enabled: true,
            near_duplicate_jaccard: 0.72,
            ..PatternSeparationConfig::default()
        },
    };
    let unseparated_req = ConductanceQueryRequest {
        pattern_separation: PatternSeparationConfig {
            enabled: false,
            ..PatternSeparationConfig::default()
        },
        ..separated_req.clone()
    };

    let separated = query_hippo_with_conductance(&graph, &separated_req)
        .expect("run conductance query with Dentate-Gyrus orthogonalization");
    let unseparated = query_hippo_with_conductance(&graph, &unseparated_req)
        .expect("run conductance query without orthogonalization");

    assert_eq!(
        unseparated.pattern_separation.orthogonalized_duplicates, 0,
        "disabled pattern separation must not orthogonalize duplicates"
    );
    assert!(
        separated.pattern_separation.orthogonalized_duplicates >= 1,
        "expected orthogonalized_duplicates >= 1 for 3 near-duplicate passages, report: {:?}",
        separated.pattern_separation
    );

    let distinct_hit = separated
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == distinct_passage.id)
        .expect("distinct complementary passage must enter top-3 after orthogonalization");
    assert!(
        distinct_hit.rank <= 3,
        "expected distinct complementary passage in top-3, got rank #{} (hits: {:?})",
        distinct_hit.rank,
        separated
            .response
            .hits
            .iter()
            .map(|h| (h.rank, &h.doc_title, h.score))
            .collect::<Vec<_>>()
    );
}

#[test]
fn e2e_bitemporal_as_of_time_travel_rewinds_dual_graph_ppr() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("q1_fastapi_arch.md"),
        "---\n\
         title: \"Q1 FastAPI Architecture\"\n\
         date: 2026-02-01\n\
         ---\n\
         [[CoreAPI]] uses [[FastAPI]] for primary HTTP backend endpoints.\n",
    );
    write_note(
        &vault_dir.path().join("q4_axum_migration.md"),
        "---\n\
         title: \"Q4 Axum Migration\"\n\
         date: 2026-10-15\n\
         ---\n\
         [[CoreAPI]] migrated from [[FastAPI]] to [[Axum]]. \
         We replaced [[FastAPI]] with [[Axum]] for primary HTTP backend endpoints.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "arch");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build bitemporal hippo dual graph");

    let q1_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Q1 FastAPI Architecture"))
        .expect("find Q1 FastAPI passage");
    let q4_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Q4 Axum Migration"))
        .expect("find Q4 Axum passage");

    assert!(
        q1_passage.is_superseded,
        "expected present-time dual graph to mark Q1 FastAPI passage as superseded"
    );
    assert!(
        !q4_passage.is_superseded,
        "expected present-time dual graph to keep Q4 Axum passage active"
    );

    let query = "CoreAPI FastAPI HTTP backend endpoints";

    // 1. Time-travel query `as_of: Some("2026-03-15")`: Q4 migration has not happened yet.
    let past_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: query.to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            namespace: Some("arch".to_string()),
            ..HippoQueryRequest::default()
        },
        intent_override: None,
        as_of: Some("2026-03-15".to_string()),
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig::default(),
    };
    let past = query_hippo_conductance_scoped(&paths, &past_req, None)
        .expect("execute bi-temporal as_of=2026-03-15 conductance query");

    assert_eq!(past.detected_intent, HippoQueryIntent::Temporal);
    assert_eq!(past.as_of.as_deref(), Some("2026-03-15"));
    assert!(
        past.pattern_separation.as_of_filtered_passages >= 1,
        "expected Q4 Axum passage to be filtered out at as_of=2026-03-15, report: {:?}",
        past.pattern_separation
    );
    assert!(
        !past
            .response
            .hits
            .iter()
            .any(|h| h.passage_id == q4_passage.id),
        "Q4 Axum doc must not appear in as_of=2026-03-15 hits: {:?}",
        past.response.hits
    );
    assert!(
        !past.response.hits.is_empty(),
        "expected Q1 FastAPI hit to survive as_of=2026-03-15 rewind"
    );
    let past_top = &past.response.hits[0];
    assert_eq!(
        past_top.passage_id, q1_passage.id,
        "expected Q1 FastAPI at rank #1 for as_of=2026-03-15, got: {past_top:?}"
    );
    assert_eq!(past_top.rank, 1);
    assert!(
        !past_top.is_superseded,
        "Q1 FastAPI must have is_superseded == false when rewound before Q4 migration"
    );
    assert!(!past.response.trace_en.is_empty());
    assert!(!past.response.trace_th.is_empty());

    // 2. Present-time query `as_of: None`: Q4 Axum ranks #1 above superseded Q1 FastAPI.
    let present_req = ConductanceQueryRequest {
        as_of: None,
        ..past_req
    };
    let present = query_hippo_conductance_scoped(&paths, &present_req, None)
        .expect("execute present-time (as_of=None) conductance query");

    assert_eq!(present.pattern_separation.as_of_filtered_passages, 0);
    assert!(
        present.response.hits.len() >= 2,
        "expected both Q4 Axum and Q1 FastAPI passages in present-time hits"
    );
    let present_top = &present.response.hits[0];
    assert_eq!(
        present_top.passage_id, q4_passage.id,
        "present-time query must rank Q4 Axum #1, got hits: {:?}",
        present
            .response
            .hits
            .iter()
            .map(|h| (h.rank, &h.doc_title, h.is_superseded, h.score))
            .collect::<Vec<_>>()
    );
    assert!(!present_top.is_superseded);

    let present_q1 = present
        .response
        .hits
        .iter()
        .find(|h| h.passage_id == q1_passage.id)
        .expect("find superseded Q1 FastAPI hit in present-time response");
    assert!(present_q1.is_superseded);
    assert!(
        present_top.rank < present_q1.rank && present_top.score > present_q1.score,
        "Q4 Axum (rank={}, score={}) must rank strictly above superseded Q1 FastAPI (rank={}, score={})",
        present_top.rank,
        present_top.score,
        present_q1.rank,
        present_q1.score
    );
}

#[test]
fn e2e_conductance_scoped_guest_isolation_and_zero_disk_writes() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let alpha_dir = tempdir().expect("create isolated alpha vault dir");
    let beta_dir = tempdir().expect("create isolated beta vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    write_note(
        &alpha_dir.path().join("alpha_gateway.md"),
        "# Alpha Gateway\n\n\
         [[AlphaGateway]] uses [[PostgreSQL]] and [[SharedRouter]] for alpha traffic.\n",
    );
    write_note(
        &beta_dir.path().join("beta_vault.md"),
        "# Beta Confidential Vault\n\n\
         [[BetaVault]] uses [[Postgres]] and [[BetaOnlyCipher]] for private beta records.\n",
    );

    ingest_dir(&paths, alpha_dir.path(), "alpha");
    ingest_dir(&paths, beta_dir.path(), "beta");

    let hippo_file = hippo_dual_graph_path(&paths);
    let kg_file = paths.graph.join("graph.json");
    assert!(
        !hippo_file.exists(),
        "precondition: hippo_dual_graph.json must not exist before scoped query"
    );
    assert!(
        !kg_file.exists(),
        "precondition: graph.json must not exist before scoped query"
    );
    assert_eq!(
        count_entries_in_dir(&paths.graph),
        0,
        "precondition: paths.graph must contain zero files"
    );

    let alpha_scope = vec!["alpha".to_string()];
    let beta_scope = vec!["beta".to_string()];

    let cross_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "Why does AlphaGateway BetaVault BetaOnlyCipher SharedRouter PostgreSQL"
                .to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 10,
            namespace: None,
            ..HippoQueryRequest::default()
        },
        intent_override: None,
        as_of: None,
        enable_typed_conductance: true,
        pattern_separation: PatternSeparationConfig::default(),
    };

    // 1. Alpha-scoped guest only sees alpha passages, triples, phrases, hubs, and traces.
    let alpha_resp = query_hippo_conductance_scoped(&paths, &cross_req, Some(&alpha_scope))
        .expect("execute conductance scoped query for alpha guest");
    assert!(
        !alpha_resp.response.hits.is_empty(),
        "alpha scope must return alpha hits"
    );
    for hit in &alpha_resp.response.hits {
        assert_eq!(
            hit.namespace, "alpha",
            "foreign namespace hit leaked to alpha guest: {hit:?}"
        );
        let combined = format!(
            "{} {} {} {}",
            hit.doc_title,
            hit.preview,
            hit.matched_triples.join(" "),
            hit.matched_phrases.join(" ")
        )
        .to_lowercase();
        assert!(
            !combined.contains("betavault")
                && !combined.contains("betaonlycipher")
                && !combined.contains("beta confidential"),
            "beta content leaked into alpha hit: {hit:?}"
        );
    }
    for triple in &alpha_resp.response.recognition.kept_triples {
        assert_eq!(triple.namespace, "alpha");
        let text = format!("{} {} {}", triple.subject, triple.predicate, triple.object)
            .to_lowercase();
        assert!(!text.contains("betavault") && !text.contains("betaonlycipher"));
    }
    for bridge in &alpha_resp.response.recognition.synonym_bridges_used {
        let from_norm = normalize_key(&bridge.from_phrase);
        let to_norm = normalize_key(&bridge.to_phrase);
        assert!(
            !from_norm.contains("betavault")
                && !to_norm.contains("betavault")
                && !from_norm.contains("betaonlycipher")
                && !to_norm.contains("betaonlycipher")
                && from_norm != "postgres"
                && to_norm != "postgres",
            "beta-only phrase leaked into alpha synonym bridges: {bridge:?}"
        );
    }
    for (phrase, _) in &alpha_resp.response.top_phrases {
        let lower = phrase.to_lowercase();
        assert!(!lower.contains("betavault") && !lower.contains("betaonlycipher"));
    }
    for hub in &alpha_resp.pattern_separation.inhibited_hubs {
        let lower = hub.surface.to_lowercase();
        assert!(!lower.contains("betavault") && !lower.contains("betaonlycipher"));
    }
    let alpha_traces = format!(
        "{} {}",
        alpha_resp.response.trace_en, alpha_resp.response.trace_th
    )
    .to_lowercase();
    assert!(
        !alpha_traces.contains("betavault")
            && !alpha_traces.contains("betaonlycipher")
            && !alpha_traces.contains("beta confidential"),
        "beta text leaked into alpha traces"
    );

    // 2. Beta-scoped guest only sees beta passages and never leaks alpha entities.
    let beta_resp = query_hippo_conductance_scoped(&paths, &cross_req, Some(&beta_scope))
        .expect("execute conductance scoped query for beta guest");
    assert!(
        !beta_resp.response.hits.is_empty(),
        "beta scope must return beta hits"
    );
    for hit in &beta_resp.response.hits {
        assert_eq!(
            hit.namespace, "beta",
            "foreign namespace hit leaked to beta guest: {hit:?}"
        );
        let combined = format!(
            "{} {} {} {}",
            hit.doc_title,
            hit.preview,
            hit.matched_triples.join(" "),
            hit.matched_phrases.join(" ")
        )
        .to_lowercase();
        assert!(
            !combined.contains("alphagateway")
                && !combined.contains("sharedrouter")
                && !combined.contains("alpha gateway"),
            "alpha content leaked into beta hit: {hit:?}"
        );
    }
    let beta_traces = format!(
        "{} {}",
        beta_resp.response.trace_en, beta_resp.response.trace_th
    )
    .to_lowercase();
    assert!(
        !beta_traces.contains("alphagateway")
            && !beta_traces.contains("sharedrouter")
            && !beta_traces.contains("alpha gateway"),
        "alpha text leaked into beta traces"
    );

    // 3. Out-of-scope explicit namespace filter must fail closed with Err.
    let out_of_scope_alpha = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "BetaVault BetaOnlyCipher".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            namespace: Some("beta".to_string()),
            ..HippoQueryRequest::default()
        },
        ..ConductanceQueryRequest::default()
    };
    assert!(
        query_hippo_conductance_scoped(&paths, &out_of_scope_alpha, Some(&alpha_scope)).is_err(),
        "out-of-scope namespace: Some(\"beta\") must return Err for alpha-scoped guest"
    );

    let out_of_scope_beta = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: "AlphaGateway SharedRouter".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            namespace: Some("alpha".to_string()),
            ..HippoQueryRequest::default()
        },
        ..ConductanceQueryRequest::default()
    };
    assert!(
        query_hippo_conductance_scoped(&paths, &out_of_scope_beta, Some(&beta_scope)).is_err(),
        "out-of-scope namespace: Some(\"alpha\") must return Err for beta-scoped guest"
    );

    // 4. Empty guest scope must fail closed with Err.
    let empty_scope: [String; 0] = [];
    assert!(
        query_hippo_conductance_scoped(&paths, &cross_req, Some(&empty_scope)).is_err(),
        "empty guest scope Some(&[]) must fail closed with Err"
    );

    // 5. Scoped guest queries must create ZERO files under paths.graph.
    assert!(
        !hippo_file.exists(),
        "scoped guest conductance query must not write hippo_dual_graph.json"
    );
    assert!(
        !kg_file.exists(),
        "scoped guest conductance query must not write graph.json"
    );
    assert_eq!(
        count_entries_in_dir(&paths.graph),
        0,
        "scoped guest conductance queries must leave zero files under paths.graph"
    );
}
