use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::types::BrainIngestConfig;
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    build_and_save_hippo_dual_graph, filter_recognition_memory, hippo_dual_graph_path,
    query_hippo_dual_graph, query_hippo_scoped, HippoQueryRequest, HippoRetrievalMode,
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
fn e2e_hippo_bilingual_synonym_multihop_ppr_bridges_thai_to_english() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("pg_pooling.md"),
        "# PostgreSQL Connection Pooling\n\n\
         The primary [[database]] runs on [[PostgreSQL]] behind [[PgBouncer]].\n\
         [[PgBouncer]] uses transaction-level connection pooling to protect [[PostgreSQL]] \
         from connection exhaustion and keep [[database]] latency predictable.\n",
    );
    write_note(
        &vault_dir.path().join("thai_db_reliability.md"),
        "# ความเสถียรของระบบฐานข้อมูล\n\n\
         ทีมแพลตฟอร์มดูแล [[ฐานข้อมูล]] เพื่อความเสถียรของระบบแบ็กเอนด์และลดความหน่วง\n\
         [[ระบบแบ็กเอนด์]] พึ่งพา [[ฐานข้อมูล]] สำหรับการให้บริการที่ต่อเนื่อง\n",
    );
    write_note(
        &vault_dir.path().join("ui_typography.md"),
        "# Frontend Typography Guidelines\n\n\
         The design system uses [[InterFont]] and [[DarkPalette]] for dashboard readability.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    build_and_save_hippo_dual_graph(&paths).expect("build bilingual hippo dual graph");

    let req = HippoQueryRequest {
        query: "ฐานข้อมูล PgBouncer connection pooling".to_string(),
        mode: HippoRetrievalMode::PanyaForgeEnhanced,
        top_k: 5,
        namespace: None,
        ..HippoQueryRequest::default()
    };

    let resp = query_hippo_scoped(&paths, &req, None).expect("query bilingual hippo dual graph");

    assert!(
        !resp.hits.is_empty(),
        "expected non-empty hits for bilingual Thai->English query"
    );
    assert!(
        resp.recognition.synonym_bridges_used.iter().any(|bridge| {
            let from = normalize_key(&bridge.from_phrase);
            let to = normalize_key(&bridge.to_phrase);
            (from == "ฐานข้อมูล" && to == "database")
                || (from == "database" && to == "ฐานข้อมูล")
        }),
        "expected synonym_bridges_used to cross ฐานข้อมูล <-> database, got: {:?}",
        resp.recognition.synonym_bridges_used
    );

    let top_hit = &resp.hits[0];
    let top_text = format!("{} {}", top_hit.doc_title, top_hit.preview).to_lowercase();
    assert!(
        top_text.contains("postgresql") && top_text.contains("pgbouncer"),
        "expected top hit to retrieve English PostgreSQL/PgBouncer passage, got rank #{} '{}' ({})",
        top_hit.rank,
        top_hit.doc_title,
        top_hit.preview
    );
    assert!(!resp.trace_en.is_empty(), "expected non-empty English trace");
    assert!(!resp.trace_th.is_empty(), "expected non-empty Thai trace");
}

#[test]
fn e2e_recognition_memory_prunes_noisy_hub_triples() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    // 20 unrelated notes with distinct entity names create a high-degree generic hub phrase
    // (`GlobalHub`) with non-causal/non-runtime dependency triples so Recognition Memory
    // prunes the hub noise without artificial char-ngram synonym edges inflating avg degree.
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
            &vault_dir.path().join(format!("hub_note_{num:02}.md")),
            &format!(
                "---\n\
                 title: \"housekeeping log {num:02}\"\n\
                 ---\n\
                 [[GlobalHub]] depends on [[{target}]] during routine scheduling.\n"
            ),
        );
    }

    // Two specific, low-degree multi-hop bridge triples that directly answer the query.
    write_note(
        &vault_dir.path().join("bridge_vault.md"),
        "---\n\
         title: \"token vault architecture\"\n\
         ---\n\
         [[TokenVault]] uses [[KmsSigner]] for envelope signing.\n",
    );
    write_note(
        &vault_dir.path().join("bridge_enclave.md"),
        "---\n\
         title: \"signer enclave policy\"\n\
         ---\n\
         [[KmsSigner]] decided to use [[HardwareEnclave]] for key isolation.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build hub-noise hippo dual graph");

    let query = "GlobalHub TokenVault KmsSigner HardwareEnclave";
    let result = filter_recognition_memory(&graph, query, 12);

    assert!(
        result.hub_pruned_count > 0,
        "expected Recognition Memory to prune noisy GlobalHub triples, got: {result:?}"
    );
    assert!(
        result.pruned_count >= result.hub_pruned_count,
        "pruned_count ({}) must be >= hub_pruned_count ({})",
        result.pruned_count,
        result.hub_pruned_count
    );

    let has_bridge_one = result.kept_triples.iter().any(|t| {
        normalize_key(&t.subject) == "tokenvault" && normalize_key(&t.object) == "kmssigner"
    });
    let has_bridge_two = result.kept_triples.iter().any(|t| {
        normalize_key(&t.subject) == "kmssigner" && normalize_key(&t.object) == "hardwareenclave"
    });
    assert!(
        has_bridge_one && has_bridge_two,
        "expected both specific bridge triples (TokenVault->KmsSigner and KmsSigner->HardwareEnclave) to survive, kept: {:?}",
        result
            .kept_triples
            .iter()
            .map(|t| (&t.subject, &t.predicate, &t.object, t.score))
            .collect::<Vec<_>>()
    );

    let hub_target_keys: Vec<String> = hub_targets.iter().map(|t| normalize_key(t)).collect();
    assert!(
        result.kept_triples.iter().all(|t| {
            let subj = normalize_key(&t.subject);
            let obj = normalize_key(&t.object);
            !hub_target_keys.contains(&subj) && !hub_target_keys.contains(&obj)
        }),
        "expected noisy GlobalHub dependency triples to be pruned, kept: {:?}",
        result
            .kept_triples
            .iter()
            .map(|t| (&t.subject, &t.predicate, &t.object, t.score))
            .collect::<Vec<_>>()
    );
}

#[test]
fn e2e_dual_seeded_ppr_passage_weight_lifts_thematic_passages() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    // Triple-rich factual notes anchoring the structured phrase graph.
    write_note(
        &vault_dir.path().join("pager_ops.md"),
        "---\n\
         title: \"Pager Escalation Service\"\n\
         ---\n\
         [[PagerService]] uses [[AlertEngine]] for escalation routing.\n",
    );
    write_note(
        &vault_dir.path().join("runbook_ops.md"),
        "---\n\
         title: \"Responder Runbook Wiring\"\n\
         ---\n\
         [[AlertEngine]] depends on [[IncidentRunbook]] for responder triage.\n",
    );
    // Descriptive thematic passage with plain lowercase prose and minimal/no extracted triples.
    write_note(
        &vault_dir.path().join("oncall_culture.md"),
        "---\n\
         title: \"blameless oncall handoff reflections\"\n\
         ---\n\
         during quiet overnight rotations engineers cultivate blameless postmortem reflections, \
         calm psychological safety, gentle fatigue recovery, and lucid handoff narratives so \
         tired responders diagnose anomalies without panic.\n",
    );
    write_note(
        &vault_dir.path().join("build_cache.md"),
        "---\n\
         title: \"Compiler Artifact Cache\"\n\
         ---\n\
         [[BuildWorker]] uses [[SccacheBucket]] for incremental compilation artifacts.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build thematic hippo dual graph");

    let thematic_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.to_lowercase().contains("blameless oncall"))
        .expect("find descriptive thematic passage in dual graph");
    let thematic_triple_count = graph
        .triples
        .iter()
        .filter(|t| t.passage_id == thematic_passage.id)
        .count();
    assert!(
        thematic_triple_count <= 6,
        "expected thematic prose passage to have relatively few extracted triples, got {thematic_triple_count}"
    );

    let query =
        "IncidentRunbook blameless postmortem reflections psychological safety fatigue recovery";

    let phrase_only_req = HippoQueryRequest {
        query: query.to_string(),
        mode: HippoRetrievalMode::HippoV2Faithful,
        top_k: 5,
        passage_node_weight: 0.0,
        ..HippoQueryRequest::default()
    };
    let dual_seeded_req = HippoQueryRequest {
        query: query.to_string(),
        mode: HippoRetrievalMode::HippoV2Faithful,
        top_k: 5,
        passage_node_weight: 0.30,
        ..HippoQueryRequest::default()
    };

    let phrase_only = query_hippo_dual_graph(&graph, &phrase_only_req);
    let dual_seeded = query_hippo_dual_graph(&graph, &dual_seeded_req);

    assert!(
        phrase_only.phrase_seed_count > 0 && phrase_only.passage_seed_count == 0,
        "phrase-only mode (passage_node_weight=0.0) must seed phrases only, got phrases={}, passages={}",
        phrase_only.phrase_seed_count,
        phrase_only.passage_seed_count
    );
    assert!(
        dual_seeded.phrase_seed_count > 0 && dual_seeded.passage_seed_count > 0,
        "dual-seeded mode (passage_node_weight=0.30) must have passage_seed_count > 0, got phrases={}, passages={}",
        dual_seeded.phrase_seed_count,
        dual_seeded.passage_seed_count
    );

    let phrase_only_thematic = phrase_only
        .hits
        .iter()
        .find(|h| h.passage_id == thematic_passage.id);
    let dual_thematic = dual_seeded
        .hits
        .iter()
        .find(|h| h.passage_id == thematic_passage.id)
        .expect("dual-seeded PPR must surface the thematic passage in top results");

    let phrase_only_ppr = phrase_only_thematic.map_or(0.0, |h| h.ppr_score);
    let phrase_only_score = phrase_only_thematic.map_or(0.0, |h| h.score);

    assert!(
        dual_thematic.ppr_score > phrase_only_ppr,
        "dual-seeded PPR must lift thematic passage ppr_score ({} > {})",
        dual_thematic.ppr_score,
        phrase_only_ppr
    );
    assert!(
        dual_thematic.score > phrase_only_score,
        "dual-seeded PPR must lift thematic passage composite score ({} > {})",
        dual_thematic.score,
        phrase_only_score
    );
    assert!(
        dual_thematic.rank <= 2,
        "expected dual-seeded PPR to surface thematic passage in top 2 hits, got rank #{}",
        dual_thematic.rank
    );
}

#[test]
fn e2e_hippo_v2_faithful_vs_panyaforge_enhanced_superseded_freshness() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("q1_fastapi.md"),
        "---\n\
         title: \"Q1 Backend Stack\"\n\
         date: 2026-01-15\n\
         ---\n\
         [[CoreAPI]] uses [[FastAPI]] for primary HTTP backend endpoints.\n",
    );
    write_note(
        &vault_dir.path().join("q4_axum_migration.md"),
        "---\n\
         title: \"Q4 Backend Migration\"\n\
         date: 2026-10-15\n\
         ---\n\
         [[CoreAPI]] migrated from [[FastAPI]] to [[Axum]]. \
         We replaced [[FastAPI]] with [[Axum]] for primary HTTP backend endpoints.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "arch");
    let graph = build_and_save_hippo_dual_graph(&paths).expect("build temporal hippo dual graph");

    let old_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Q1 Backend Stack"))
        .expect("find Q1 FastAPI passage");
    let new_passage = graph
        .passages
        .iter()
        .find(|p| p.doc_title.contains("Q4 Backend Migration"))
        .expect("find Q4 Axum passage");

    assert!(
        old_passage.is_superseded,
        "expected Q1 FastAPI passage to be marked is_superseded == true"
    );
    assert!(
        !new_passage.is_superseded,
        "expected Q4 Axum migration passage to remain active (is_superseded == false)"
    );

    let query = "CoreAPI FastAPI HTTP backend endpoints";
    let faithful_req = HippoQueryRequest {
        query: query.to_string(),
        mode: HippoRetrievalMode::HippoV2Faithful,
        top_k: 5,
        namespace: Some("arch".to_string()),
        ..HippoQueryRequest::default()
    };
    let enhanced_req = HippoQueryRequest {
        query: query.to_string(),
        mode: HippoRetrievalMode::PanyaForgeEnhanced,
        top_k: 5,
        namespace: Some("arch".to_string()),
        ..HippoQueryRequest::default()
    };

    let faithful =
        query_hippo_scoped(&paths, &faithful_req, None).expect("query in HippoV2Faithful mode");
    let enhanced = query_hippo_scoped(&paths, &enhanced_req, None)
        .expect("query in PanyaForgeEnhanced mode");

    assert_eq!(faithful.mode, HippoRetrievalMode::HippoV2Faithful);
    assert_eq!(enhanced.mode, HippoRetrievalMode::PanyaForgeEnhanced);

    let faithful_old = faithful
        .hits
        .iter()
        .find(|h| h.passage_id == old_passage.id)
        .expect("find Q1 FastAPI hit in HippoV2Faithful response");
    let enhanced_old = enhanced
        .hits
        .iter()
        .find(|h| h.passage_id == old_passage.id)
        .expect("find Q1 FastAPI hit in PanyaForgeEnhanced response");
    let enhanced_new = enhanced
        .hits
        .iter()
        .find(|h| h.passage_id == new_passage.id)
        .expect("find Q4 Axum hit in PanyaForgeEnhanced response");

    assert!(enhanced_old.is_superseded);
    assert!(!enhanced_new.is_superseded);
    assert_eq!(
        enhanced.hits[0].passage_id, new_passage.id,
        "PanyaForgeEnhanced must rank active Q4 Axum passage #1, got hits: {:?}",
        enhanced
            .hits
            .iter()
            .map(|h| (h.rank, &h.doc_title, h.is_superseded, h.score))
            .collect::<Vec<_>>()
    );
    assert!(
        enhanced_new.rank < enhanced_old.rank && enhanced_new.score > enhanced_old.score,
        "PanyaForgeEnhanced must rank active Axum (rank={}, score={}) strictly above superseded FastAPI (rank={}, score={})",
        enhanced_new.rank,
        enhanced_new.score,
        enhanced_old.rank,
        enhanced_old.score
    );
    assert!(
        enhanced_old.score < faithful_old.score,
        "PanyaForgeEnhanced must demote superseded passage score ({}) relative to HippoV2Faithful ({})",
        enhanced_old.score,
        faithful_old.score
    );
}

#[test]
fn e2e_hippo_query_scoped_guest_isolation_and_zero_disk_writes() {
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
    assert!(!hippo_file.exists(), "precondition: hippo_dual_graph.json absent");
    assert!(!kg_file.exists(), "precondition: graph.json absent");
    assert_eq!(
        count_entries_in_dir(&paths.graph),
        0,
        "precondition: paths.graph must contain zero files before scoped query"
    );

    let alpha_scope = vec!["alpha".to_string()];
    let cross_query = HippoQueryRequest {
        query: "AlphaGateway BetaVault BetaOnlyCipher SharedRouter PostgreSQL".to_string(),
        mode: HippoRetrievalMode::PanyaForgeEnhanced,
        top_k: 10,
        namespace: None,
        ..HippoQueryRequest::default()
    };

    let resp = query_hippo_scoped(&paths, &cross_query, Some(&alpha_scope))
        .expect("execute scoped guest hippo query for alpha namespace");

    assert!(!resp.hits.is_empty(), "alpha scope must return alpha hits");
    for hit in &resp.hits {
        assert_eq!(hit.namespace, "alpha", "foreign namespace hit leaked: {hit:?}");
        let combined = format!(
            "{} {} {} {}",
            hit.doc_title,
            hit.preview,
            hit.matched_triples.join(" "),
            hit.matched_phrases.join(" ")
        )
        .to_lowercase();
        assert!(
            !combined.contains("betavault") && !combined.contains("betaonlycipher"),
            "beta content leaked into alpha hit: {hit:?}"
        );
    }

    for triple in &resp.recognition.kept_triples {
        assert_eq!(
            triple.namespace, "alpha",
            "foreign namespace triple leaked: {triple:?}"
        );
        let triple_text = format!("{} {} {}", triple.subject, triple.predicate, triple.object)
            .to_lowercase();
        assert!(
            !triple_text.contains("betavault") && !triple_text.contains("betaonlycipher"),
            "beta triple leaked into alpha recognition output: {triple:?}"
        );
    }

    for bridge in &resp.recognition.synonym_bridges_used {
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

    for (phrase, _) in &resp.top_phrases {
        let lower = phrase.to_lowercase();
        assert!(
            !lower.contains("betavault") && !lower.contains("betaonlycipher"),
            "beta phrase leaked into alpha top_phrases: {phrase}"
        );
    }

    let trace_combined = format!("{} {}", resp.trace_en, resp.trace_th).to_lowercase();
    assert!(
        !trace_combined.contains("betavault")
            && !trace_combined.contains("betaonlycipher")
            && !trace_combined.contains("beta confidential"),
        "beta text leaked into bilingual traces: en='{}' th='{}'",
        resp.trace_en,
        resp.trace_th
    );

    // Out-of-scope explicit namespace filter must fail closed with Err.
    let out_of_scope_req = HippoQueryRequest {
        query: "BetaVault BetaOnlyCipher".to_string(),
        mode: HippoRetrievalMode::PanyaForgeEnhanced,
        top_k: 5,
        namespace: Some("beta".to_string()),
        ..HippoQueryRequest::default()
    };
    assert!(
        query_hippo_scoped(&paths, &out_of_scope_req, Some(&alpha_scope)).is_err(),
        "out-of-scope namespace: Some(\"beta\") must return Err for alpha-scoped guest"
    );

    // Empty guest scope must also fail closed with Err.
    let empty_scope: [String; 0] = [];
    assert!(
        query_hippo_scoped(&paths, &cross_query, Some(&empty_scope)).is_err(),
        "empty guest scope Some(&[]) must fail closed with Err"
    );

    // Scoped guest queries must cause ZERO files to be created under paths.graph.
    assert!(
        !hippo_file.exists(),
        "scoped guest query must not write hippo_dual_graph.json to disk"
    );
    assert!(
        !kg_file.exists(),
        "scoped guest query must not write graph.json to disk"
    );
    assert_eq!(
        count_entries_in_dir(&paths.graph),
        0,
        "scoped guest queries must leave zero files under paths.graph"
    );
}
