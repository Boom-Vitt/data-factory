use panyaforge::{
    brain::{
        export_sync_bundle,
        ingest::{chunks_file, documents_file, ingest_brain, ingest_delta_paths},
        list_blackboard_scoped, post_blackboard, remember,
        types::{
            BrainChunk, BrainDocKind, BrainDocument, BrainIngestConfig, EntityType, GraphEdge,
            GraphEntity, KnowledgeGraphSnapshot, MemoryKind, RagQueryRequest, RememberRequest,
            RetrievalMode,
        },
        verify_sync_bundle_integrity, BlackboardKind, BlackboardPostRequest, SyncBundleOptions,
    },
    config::StorePaths,
    graphrag::{
        analyze_bitemporal_graph, build_and_save_hippo_dual_graph, build_code_impact_from_dir,
        build_graph_from_brain, compute_repo_hotspots, diff_beliefs_between,
        graph as graphrag_graph, patch_graph_for_changed_docs, recommend_tests_for_changed_files,
        ConductanceQueryRequest, FactStatus, HippoDualGraph, HippoQueryRequest,
    },
    rag::{
        self, build_and_save_raptor_tree, pack_adaptive_budget_scoped, query_rag_scoped,
        query_wave2_hippo, retrieve_agentic_multihop, verify_answer_against_passages,
        verify_answer_scoped, AgenticRagRequest, BudgetPackRequest, EvidencePassage,
        VerifyAnswerRequest, Wave2PprConfig, Wave2PprRequest,
    },
};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::tempdir;

fn make_graph_entity(
    id: &str,
    name: &str,
    entity_type: EntityType,
    first_seen: &str,
) -> GraphEntity {
    GraphEntity {
        id: id.to_string(),
        name: name.to_string(),
        canonical_key: format!("{}:{}", entity_type.as_str(), name.to_ascii_lowercase()),
        entity_type,
        aliases: Vec::new(),
        description: format!("{name} entity"),
        namespaces: vec!["scale".to_string()],
        source_doc_ids: vec![format!("doc-{id}")],
        source_chunk_ids: vec![format!("chunk-{id}")],
        mention_count: 1,
        degree: 0,
        pagerank: 0.0,
        community_id: None,
        first_seen: first_seen.to_string(),
        last_seen: first_seen.to_string(),
    }
}

fn make_graph_edge(
    id: &str,
    source_id: &str,
    target_id: &str,
    relation: &str,
    ts: &str,
    evidence: &str,
) -> GraphEdge {
    GraphEdge {
        id: id.to_string(),
        source_id: source_id.to_string(),
        target_id: target_id.to_string(),
        relation: relation.to_string(),
        weight: 1.5,
        evidence: vec![evidence.to_string()],
        source_chunk_ids: vec![format!("chunk-{id}")],
        first_seen: ts.to_string(),
        last_seen: ts.to_string(),
    }
}

fn write_jsonl_records<T: serde::Serialize>(path: &Path, items: &[T]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create jsonl parent dir");
    }
    let mut buf = String::new();
    for item in items {
        let line = serde_json::to_string(item).expect("serialize jsonl record");
        buf.push_str(&line);
        buf.push('\n');
    }
    fs::write(path, buf).expect("write jsonl file");
}

fn seed_bilingual_corpus(paths: &StorePaths, doc_count: usize, chunks_per_doc: usize) {
    const TOPICS_EN: &[&str] = &[
        "MaxSim late-interaction reranking for bilingual precision",
        "RAPTOR hierarchical summary pyramid for macro synthesis",
        "PostgreSQL durable storage migration and transactional safety",
        "Axum HTTP router and MCP tool telemetry",
        "Bi-temporal knowledge graph belief revision across releases",
        "Adaptive token budget packing with rollover allocation",
        "Tarjan strongly connected component hotspot detection",
        "Signed portable sync bundle SHA-256 verification",
    ];
    const TOPICS_TH: &[&str] = &[
        "การคำนวณคะแนน MaxSim แบบ late-interaction สำหรับการค้นคืนสองภาษา",
        "การสรุปลำดับชั้นแบบ RAPTOR เพื่อสรุปภาพรวมระดับคลัสเตอร์",
        "การย้ายฐานข้อมูลสู่ PostgreSQL เพื่อความทนทานและปลอดภัย",
        "ระบบเราเตอร์ Axum และเครื่องมือ MCP สำหรับเชื่อมต่อเอเจนต์",
        "ระบบกราฟความรู้สองแกนเวลาเพื่อตรวจสอบข้อเท็จจริงที่ถูกแทนที่",
        "การจัดสรรงบประมาณโทเคนแบบปรับตัวพร้อมโอนงบที่เหลือ",
        "การวิเคราะห์จุดเสี่ยงของซอร์สโค้ดและวงจรการพึ่งพาด้วย Tarjan",
        "การตรวจสอบความถูกต้องของชุดซิงก์ด้วยแฮช SHA-256",
    ];
    const BRIDGES: &[&str] = &[
        "[[MaxSimReranker]]",
        "[[RaptorPyramid]]",
        "[[PostgresStorage]]",
        "[[AxumGateway]]",
        "[[BiTemporalEngine]]",
        "[[BudgetOptimizer]]",
        "[[TarjanAnalyzer]]",
        "[[SyncBundleVerifier]]",
    ];

    let mut docs = Vec::with_capacity(doc_count);
    let mut chunks = Vec::with_capacity(doc_count * chunks_per_doc);

    for doc_idx in 0..doc_count {
        let namespace = if doc_idx * 5 < doc_count * 3 {
            "engineering"
        } else {
            "research"
        };
        let topic_a = doc_idx % TOPICS_EN.len();
        let topic_b = (doc_idx + 1) % TOPICS_EN.len();
        let doc_id = format!("scale-doc-{doc_idx:03}");
        let doc_title = format!(
            "PanyaForge Note {doc_idx:03}: {} / รายงานที่ {doc_idx:03}",
            TOPICS_EN[topic_a]
        );
        let created_at = format!("2026-03-{:02}T10:00:00Z", (doc_idx % 28) + 1);
        let mut full_content = String::new();

        for chunk_idx in 0..chunks_per_doc {
            let section = format!("Section {chunk_idx}");
            let text = format!(
                "PanyaForge module {doc_idx:03} part {chunk_idx}: {} integrates with {} via {} and {}. \
                 รายละเอียดภาษาไทย: {} เชื่อมต่อกับ {} ในระบบค้นคืนหลายขั้นตอน (chunk {doc_idx:03}-{chunk_idx}).",
                TOPICS_EN[topic_a],
                TOPICS_EN[topic_b],
                BRIDGES[topic_a],
                BRIDGES[topic_b],
                TOPICS_TH[topic_a],
                TOPICS_TH[topic_b],
            );
            let char_start = full_content.len();
            full_content.push_str(&text);
            full_content.push('\n');
            let char_end = full_content.len();
            let token_estimate = (text.chars().count() / 3).max(16);

            chunks.push(BrainChunk {
                id: format!("scale-chunk-{doc_idx:03}-{chunk_idx}"),
                doc_id: doc_id.clone(),
                doc_title: doc_title.clone(),
                kind: BrainDocKind::Markdown,
                namespace: namespace.to_string(),
                source: format!("seed:{namespace}"),
                source_path: None,
                section,
                chunk_index: chunk_idx,
                total_chunks: chunks_per_doc,
                text,
                token_estimate,
                char_start,
                char_end,
                tags: vec![
                    namespace.to_string(),
                    "panyaforge".to_string(),
                    format!("topic-{topic_a}"),
                ],
                created_at: created_at.clone(),
                content_hash: format!("hash-{doc_idx:03}-{chunk_idx}"),
            });
        }

        docs.push(BrainDocument {
            id: doc_id,
            title: doc_title,
            content: full_content,
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: format!("seed:{namespace}"),
            source_path: None,
            tags: vec![namespace.to_string(), "panyaforge".to_string()],
            wikilinks: vec![
                BRIDGES[topic_a].trim_matches(['[', ']']).to_string(),
                BRIDGES[topic_b].trim_matches(['[', ']']).to_string(),
            ],
            symbols: vec![format!("panya_module_{doc_idx:03}")],
            created_at: created_at.clone(),
            updated_at: created_at,
            content_hash: format!("dochash-{doc_idx:03}"),
            metadata: BTreeMap::new(),
        });
    }

    write_jsonl_records(&documents_file(paths), &docs);
    write_jsonl_records(&chunks_file(paths), &chunks);
}

#[test]
fn scale_5000_bitemporal_edges_and_belief_diff_latency() {
    // 3,000 cleanly active edges (1,000 subjects x 3 edges)
    // + 1,600 superseded-migration edges (800 pairs: 800 superseded + 800 active)
    // + 600 simultaneous disputed edges (300 pairs within 2h: 600 disputed)
    // = 5,200 bi-temporal edges total across 2025-2026.
    const ACTIVE_SUBJECTS: usize = 1_000;
    const MIGRATION_SUBJECTS: usize = 800;
    const DISPUTE_SUBJECTS: usize = 300;
    const EXPECTED_TOTAL: usize =
        ACTIVE_SUBJECTS * 3 + MIGRATION_SUBJECTS * 2 + DISPUTE_SUBJECTS * 2;
    const EXPECTED_ACTIVE: usize = ACTIVE_SUBJECTS * 3 + MIGRATION_SUBJECTS;
    const EXPECTED_SUPERSEDED: usize = MIGRATION_SUBJECTS;
    const EXPECTED_DISPUTED: usize = DISPUTE_SUBJECTS * 2;

    let mut entities = Vec::with_capacity(ACTIVE_SUBJECTS + MIGRATION_SUBJECTS + DISPUTE_SUBJECTS + 6);
    entities.push(make_graph_entity(
        "target-legacy-db",
        "LegacySQLite",
        EntityType::Tool,
        "2025-01-01T00:00:00Z",
    ));
    entities.push(make_graph_entity(
        "target-modern-db",
        "ModernPostgres",
        EntityType::Tool,
        "2025-01-01T00:00:00Z",
    ));
    entities.push(make_graph_entity(
        "target-cache-a",
        "RedisCluster",
        EntityType::Tool,
        "2025-01-01T00:00:00Z",
    ));
    entities.push(make_graph_entity(
        "target-cache-b",
        "ValkeyCluster",
        EntityType::Tool,
        "2025-01-01T00:00:00Z",
    ));
    entities.push(make_graph_entity(
        "target-runtime",
        "TokioRuntime",
        EntityType::Tool,
        "2025-01-01T00:00:00Z",
    ));
    entities.push(make_graph_entity(
        "target-telemetry",
        "OpenTelemetry",
        EntityType::Tool,
        "2025-01-01T00:00:00Z",
    ));

    let mut edges = Vec::with_capacity(EXPECTED_TOTAL);

    for idx in 0..ACTIVE_SUBJECTS {
        let subj_id = format!("active-svc-{idx:04}");
        let subj_name = format!("ActiveService{idx:04}");
        entities.push(make_graph_entity(
            &subj_id,
            &subj_name,
            EntityType::Project,
            "2025-02-01T00:00:00Z",
        ));
        edges.push(make_graph_edge(
            &format!("e-act-db-{idx:04}"),
            &subj_id,
            "target-modern-db",
            "USES",
            "2025-03-01T00:00:00Z",
            "Production service uses ModernPostgres.",
        ));
        edges.push(make_graph_edge(
            &format!("e-act-rt-{idx:04}"),
            &subj_id,
            "target-runtime",
            "RUNS_ON",
            "2025-04-01T00:00:00Z",
            "Service runs on TokioRuntime.",
        ));
        edges.push(make_graph_edge(
            &format!("e-act-tel-{idx:04}"),
            &subj_id,
            "target-telemetry",
            "DEPENDS_ON",
            "2026-02-01T00:00:00Z",
            "Service exports metrics to OpenTelemetry.",
        ));
    }

    for idx in 0..MIGRATION_SUBJECTS {
        let subj_id = format!("mig-svc-{idx:04}");
        let subj_name = format!("MigrationService{idx:04}");
        entities.push(make_graph_entity(
            &subj_id,
            &subj_name,
            EntityType::Project,
            "2025-02-01T00:00:00Z",
        ));
        edges.push(make_graph_edge(
            &format!("e-mig-old-{idx:04}"),
            &subj_id,
            "target-legacy-db",
            "USES",
            "2025-02-15T00:00:00Z",
            "Initial architecture uses LegacySQLite.",
        ));
        edges.push(make_graph_edge(
            &format!("e-mig-new-{idx:04}"),
            &subj_id,
            "target-modern-db",
            "MIGRATED_TO",
            "2026-01-15T00:00:00Z",
            "Service migrated from LegacySQLite to ModernPostgres.",
        ));
    }

    for idx in 0..DISPUTE_SUBJECTS {
        let subj_id = format!("disp-svc-{idx:04}");
        let subj_name = format!("DisputedService{idx:04}");
        entities.push(make_graph_entity(
            &subj_id,
            &subj_name,
            EntityType::Project,
            "2026-03-01T00:00:00Z",
        ));
        edges.push(make_graph_edge(
            &format!("e-disp-a-{idx:04}"),
            &subj_id,
            "target-cache-a",
            "USES",
            "2026-03-10T10:00:00Z",
            "Cache tier uses RedisCluster.",
        ));
        edges.push(make_graph_edge(
            &format!("e-disp-b-{idx:04}"),
            &subj_id,
            "target-cache-b",
            "MIGRATED_TO",
            "2026-03-10T12:00:00Z",
            "Cache tier switched from RedisCluster to ValkeyCluster.",
        ));
    }

    let snapshot = KnowledgeGraphSnapshot {
        version: 1,
        built_at: "2026-06-01T00:00:00Z".to_string(),
        entities,
        edges,
        claims: Vec::new(),
        communities: Vec::new(),
    };
    assert!(snapshot.edges.len() >= 5_000);

    let started = Instant::now();
    let analysis = analyze_bitemporal_graph(&snapshot);
    let diff = diff_beliefs_between(&snapshot, "2025-06-01T00:00:00Z", "2026-06-01T00:00:00Z")
        .expect("diff_beliefs_between across 2025-2026");
    let elapsed = started.elapsed();

    assert_eq!(analysis.total_facts, EXPECTED_TOTAL);
    assert_eq!(analysis.active_facts, EXPECTED_ACTIVE);
    assert_eq!(analysis.superseded_facts, EXPECTED_SUPERSEDED);
    assert_eq!(analysis.disputed_facts, EXPECTED_DISPUTED);
    assert_eq!(
        analysis.active_facts + analysis.superseded_facts + analysis.disputed_facts,
        analysis.total_facts
    );
    assert_eq!(
        analysis.contradictions.len(),
        MIGRATION_SUBJECTS + DISPUTE_SUBJECTS
    );

    let superseded_contradictions = analysis
        .contradictions
        .iter()
        .filter(|c| c.resolution == "superseded")
        .count();
    let disputed_contradictions = analysis
        .contradictions
        .iter()
        .filter(|c| c.resolution == "disputed")
        .count();
    assert_eq!(superseded_contradictions, MIGRATION_SUBJECTS);
    assert_eq!(disputed_contradictions, DISPUTE_SUBJECTS);

    assert!(analysis
        .facts
        .iter()
        .filter(|f| f.status == FactStatus::Superseded)
        .all(|f| f.valid_to.is_some() && f.superseded_by_edge_id.is_some()));

    assert_eq!(diff.still_active_count, ACTIVE_SUBJECTS * 2);
    assert_eq!(diff.superseded_facts.len(), MIGRATION_SUBJECTS);
    assert_eq!(
        diff.added_facts.len(),
        ACTIVE_SUBJECTS + MIGRATION_SUBJECTS + DISPUTE_SUBJECTS * 2
    );
    assert!(!diff.summary_en.is_empty());
    assert!(!diff.summary_th.is_empty());
    assert!(
        elapsed < Duration::from_secs(10),
        "5,200-edge bi-temporal analysis + belief diff exceeded 10s debug budget: {elapsed:?}"
    );
}

#[test]
fn scale_incremental_graph_patch_vs_full_rebuild_200_docs() {
    let tmp = tempdir().expect("tempdir");
    let store_root = tmp.path().join("store");
    let raw_docs_dir = tmp.path().join("corpus");
    fs::create_dir_all(&raw_docs_dir).expect("create corpus dir");
    let docs_dir = fs::canonicalize(&raw_docs_dir).unwrap_or(raw_docs_dir);

    let paths = StorePaths::from_root(store_root);
    paths.ensure_dirs().expect("ensure store dirs");

    let deleted_sentinels = [
        "EphemeralDeletedAlpha000",
        "EphemeralDeletedBeta001",
        "EphemeralDeletedGamma002",
    ];
    let mut doc_paths: Vec<PathBuf> = Vec::with_capacity(200);

    for idx in 0..200usize {
        let file_path = docs_dir.join(format!("doc_{idx:03}.md"));
        let mut body = String::new();
        let _ = writeln!(body, "# Bilingual Knowledge Note {idx:03}");
        let _ = writeln!(
            body,
            "PanyaForge connects [[DocNode{idx:03}]] with [[GraphRAG]] and [[Rust]]."
        );
        let _ = writeln!(
            body,
            "เอกสารภาษาไทยที่ {idx:03}: ระบบจัดการความรู้เชื่อมโยง [[DocNode{idx:03}]] และ [[PanyaForge]]."
        );
        if let Some(sentinel) = deleted_sentinels.get(idx) {
            let _ = writeln!(
                body,
                "Unique ephemeral reference: [[{sentinel}]] (ลบออกในการทดสอบแพตช์)."
            );
        } else if (10..15).contains(&idx) {
            let _ = writeln!(
                body,
                "Pre-patch reference: [[LegacyModToken{idx:03}]] uses [[SQLite]]."
            );
        }
        fs::write(&file_path, body).expect("write seed markdown doc");
        doc_paths.push(file_path);
    }

    let ingest_cfg = BrainIngestConfig {
        namespace: "scale-patch".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![docs_dir.to_string_lossy().to_string()],
        redact_pii: false,
        ..BrainIngestConfig::default()
    };
    let ingest_report = ingest_brain(&paths, &ingest_cfg).expect("ingest 200 bilingual docs");
    assert_eq!(ingest_report.documents_total, 200);

    let full_started = Instant::now();
    let build_report = build_graph_from_brain(&paths).expect("build initial 200-doc graph");
    let full_elapsed = full_started.elapsed();
    assert_eq!(build_report.docs_processed, 200);
    assert!(build_report.entities_count >= 200);

    let initial_snapshot = graphrag_graph::load_graph(&paths)
        .expect("load initial graph")
        .expect("initial graph snapshot must exist");
    let initial_names: HashSet<String> = initial_snapshot
        .entities
        .iter()
        .map(|e| e.name.to_ascii_lowercase())
        .collect();
    for sentinel in deleted_sentinels {
        assert!(
            initial_names.contains(&sentinel.to_ascii_lowercase()),
            "expected sentinel entity {sentinel} before deletion"
        );
    }

    // Modify 5 docs (doc_010..doc_014), delete 3 docs (doc_000..doc_002), add 2 docs (doc_200..doc_201).
    let mut changed_paths: Vec<PathBuf> = Vec::with_capacity(7);
    for (idx, doc_path) in doc_paths.iter().enumerate().skip(10).take(5) {
        let modified = format!(
            "# Patched Bilingual Note {idx:03}\n\
             PanyaForge upgraded [[DocNode{idx:03}]] to [[PatchedModEntity{idx:03}]] on [[PostgreSQL]].\n\
             ปรับปรุงเอกสารภาษาไทยที่ {idx:03} เพื่อทดสอบการอัปเดตกราฟแบบส่วนเพิ่ม.\n"
        );
        fs::write(doc_path, modified).expect("modify markdown doc");
        changed_paths.push(doc_path.clone());
    }

    let mut removed_paths: Vec<PathBuf> = Vec::with_capacity(3);
    for path in doc_paths.iter().take(3) {
        fs::remove_file(path).expect("delete markdown doc");
        removed_paths.push(path.clone());
    }

    for idx in 200..202usize {
        let new_path = docs_dir.join(format!("doc_{idx:03}.md"));
        let content = format!(
            "# Added Bilingual Note {idx:03}\n\
             New service [[FreshAddedEntity{idx:03}]] integrates [[GraphRAG]] with [[Axum]].\n\
             เพิ่มเอกสารใหม่ที่ {idx:03} เข้าสู่คลังความรู้.\n"
        );
        fs::write(&new_path, content).expect("add new markdown doc");
        changed_paths.push(new_path);
    }

    let delta = ingest_delta_paths(&paths, &changed_paths, &removed_paths, "scale-patch", false)
        .expect("ingest delta paths");
    assert_eq!(delta.changed_doc_ids.len(), 7);
    assert_eq!(delta.removed_doc_ids.len(), 3);

    let patch_started = Instant::now();
    let patch_report =
        patch_graph_for_changed_docs(&paths, &delta.changed_doc_ids, &delta.removed_doc_ids)
            .expect("patch_graph_for_changed_docs");
    let patch_elapsed = patch_started.elapsed();

    assert!(!patch_report.full_rebuild_fallback);
    assert_eq!(patch_report.docs_patched, 7);
    assert_eq!(patch_report.docs_removed, 3);
    assert!(patch_report.entities_removed >= 3);
    assert!(patch_report.entities_added >= 7);
    assert!(
        patch_elapsed < Duration::from_secs(20),
        "incremental patch exceeded 20s debug budget: patch={patch_elapsed:?}, full={full_elapsed:?}"
    );

    let patched_snapshot = graphrag_graph::load_graph(&paths)
        .expect("load patched graph")
        .expect("patched graph snapshot must exist");
    let removed_doc_set: HashSet<&str> = delta.removed_doc_ids.iter().map(String::as_str).collect();
    for entity in &patched_snapshot.entities {
        assert!(
            entity.pagerank.is_finite(),
            "non-finite pagerank on entity {}",
            entity.id
        );
        for doc_id in &entity.source_doc_ids {
            assert!(
                !removed_doc_set.contains(doc_id.as_str()),
                "deleted doc {doc_id} leaked into entity {}",
                entity.name
            );
        }
    }

    let patched_names: HashSet<String> = patched_snapshot
        .entities
        .iter()
        .map(|e| e.name.to_ascii_lowercase())
        .collect();
    for sentinel in deleted_sentinels {
        assert!(
            !patched_names.contains(&sentinel.to_ascii_lowercase()),
            "deleted sentinel entity {sentinel} was not evicted"
        );
    }
    for idx in 10..15usize {
        assert!(
            !patched_names.contains(&format!("legacymodtoken{idx:03}")),
            "stale pre-edit entity LegacyModToken{idx:03} was not evicted"
        );
        assert!(
            patched_names.contains(&format!("patchedmodentity{idx:03}")),
            "patched entity PatchedModEntity{idx:03} missing after incremental patch"
        );
    }
    for idx in 200..202usize {
        assert!(
            patched_names.contains(&format!("freshaddedentity{idx:03}")),
            "newly added entity FreshAddedEntity{idx:03} missing after incremental patch"
        );
    }
    assert!(patched_names.contains("docnode050"));
    assert!(patched_names.contains("docnode199"));
}

#[test]
fn scale_500_bilingual_chunks_maxsim_raptor_and_agentic_multihop() {
    let tmp = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure store dirs");

    let started = Instant::now();
    seed_bilingual_corpus(&paths, 100, 5);

    remember(
        &paths,
        RememberRequest {
            content: "Always use PostgreSQL for production storage across PanyaForge services."
                .to_string(),
            title: Some("Production Storage Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("engineering".to_string()),
            tags: vec!["standing_rule".to_string(), "database".to_string()],
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .expect("remember standing rule");

    let rag_stats = rag::index_brain(&paths).expect("index 500 bilingual chunks");
    assert!(rag_stats.chunks_indexed >= 500);
    assert!(rag_stats.vocab_size > 0);
    assert!(rag_stats.avg_doc_len.is_finite());

    let raptor_tree = build_and_save_raptor_tree(&paths).expect("build and save RAPTOR pyramid");
    assert_eq!(raptor_tree.total_chunks_covered, 500);
    assert_eq!(raptor_tree.level1_count, 100);
    assert!(raptor_tree.level2_count >= 2);

    let agentic_req = AgenticRagRequest {
        query: "Compare MaxSim late-interaction reranking vs RAPTOR hierarchical summary pyramid in PanyaForge ระบบค้นคืนหลายขั้นตอน".to_string(),
        top_k: 12,
        max_hops: 2,
        namespace: None,
        max_context_tokens: 4_096,
        use_maxsim_rerank: true,
        use_raptor_context: true,
    };
    let agentic_resp =
        retrieve_agentic_multihop(&paths, &agentic_req, None).expect("retrieve_agentic_multihop");
    assert!(!agentic_resp.hits.is_empty());
    assert!(!agentic_resp.hops.is_empty() && agentic_resp.hops.len() <= 2);
    assert!(!agentic_resp.raptor_summaries.is_empty());
    assert!(
        agentic_resp.confidence.is_finite() && (0.0..=1.0).contains(&agentic_resp.confidence),
        "invalid agentic confidence: {}",
        agentic_resp.confidence
    );
    for hit in &agentic_resp.hits {
        assert!(hit.score.is_finite(), "non-finite hit score");
        assert!(hit.bm25_score.is_finite(), "non-finite bm25 score");
        assert!(hit.vector_score.is_finite(), "non-finite vector score");
    }

    for budget in [4_096usize, 32_768usize] {
        let packed = pack_adaptive_budget_scoped(
            &paths,
            BudgetPackRequest {
                query: "PanyaForge MaxSim reranking RAPTOR pyramid PostgreSQL architecture สรุปภาพรวม".to_string(),
                token_budget: budget,
                namespace: None,
                code_target: None,
                profile: Some("research".to_string()),
            },
            None,
        )
        .expect("pack_adaptive_budget_scoped");

        assert_eq!(packed.token_budget, budget);
        assert!(
            packed.total_tokens_used <= packed.token_budget,
            "budget overflow: used {} > budget {}",
            packed.total_tokens_used,
            packed.token_budget
        );
        assert!(packed.total_tokens_used > 0);
        assert!(!packed.packed_prompt.is_empty());
        assert!(
            packed.budget_utilization.is_finite()
                && (0.0..=1.0).contains(&packed.budget_utilization),
            "invalid budget utilization: {}",
            packed.budget_utilization
        );
        for stratum in &packed.strata {
            assert!(
                stratum.utilization.is_finite(),
                "non-finite stratum utilization for {}",
                stratum.stratum
            );
        }
    }

    let verify_report = verify_answer_scoped(
        &paths,
        VerifyAnswerRequest {
            answer: "PanyaForge integrates MaxSim late-interaction reranking with the RAPTOR hierarchical summary pyramid [1]. Production services rely on PostgreSQL durable storage [2].".to_string(),
            query: Some("MaxSim reranking RAPTOR pyramid PostgreSQL PanyaForge".to_string()),
            namespace: None,
            passages: Vec::new(),
            top_k: 8,
            check_standing_rules: true,
        },
        None,
    )
    .expect("verify_answer_scoped");

    assert!(verify_report.total_claims >= 2);
    assert!(verify_report.passages_used > 0);
    assert!(
        verify_report.groundedness_score.is_finite()
            && (0.0..=1.0).contains(&verify_report.groundedness_score)
    );
    assert!(
        verify_report.citation_precision.is_finite()
            && (0.0..=1.0).contains(&verify_report.citation_precision)
    );
    assert!(verify_report.latency_ms.is_finite() && verify_report.latency_ms >= 0.0);
    for claim in &verify_report.claims {
        assert!(claim.support_score.is_finite());
    }

    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(30),
        "500-chunk bilingual RAG + RAPTOR + multi-hop + budget + verifier exceeded 30s debug budget: {elapsed:?}"
    );
}

#[test]
fn scale_self_scan_full_panyaforge_repo_hotspots_and_tarjan() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let started = Instant::now();

    let index = build_code_impact_from_dir(manifest_dir, None)
        .expect("build_code_impact_from_dir on PanyaForge repo");
    let hotspots_report = compute_repo_hotspots(&index, 25);
    let test_selection =
        recommend_tests_for_changed_files(&index, &["src/server/routes_brain.rs".to_string()], 3);

    let elapsed = started.elapsed();

    assert!(
        hotspots_report.total_files >= 40,
        "expected >= 40 scanned files in PanyaForge repo, got {}",
        hotspots_report.total_files
    );
    assert!(hotspots_report.total_edges > 0);
    assert!(!index.symbols.is_empty());
    assert!(!hotspots_report.hotspots.is_empty());
    assert!(hotspots_report.hotspots.len() <= 25);

    for hotspot in &hotspots_report.hotspots {
        assert!(
            hotspot.risk_score.is_finite() && hotspot.risk_score >= 0.0,
            "invalid risk_score {} for {}",
            hotspot.risk_score,
            hotspot.file
        );
    }
    for pair in hotspots_report.hotspots.windows(2) {
        let ord = pair[1]
            .risk_score
            .total_cmp(&pair[0].risk_score)
            .then_with(|| pair[0].file.cmp(&pair[1].file));
        assert!(
            ord.is_le(),
            "hotspots not sorted descending: {:?} before {:?}",
            pair[0],
            pair[1]
        );
    }

    for cycle in &hotspots_report.circular_dependencies {
        assert!(
            cycle.files.len() >= 2,
            "Tarjan SCC cycle must contain >= 2 files: {:?}",
            cycle.files
        );
        assert!(
            cycle.edge_count >= 2,
            "Tarjan SCC cycle must have >= 2 internal edges: {}",
            cycle.edge_count
        );
        assert!(cycle.files.windows(2).all(|w| w[0] < w[1]));
    }

    assert!(test_selection
        .resolved_files
        .iter()
        .any(|f| f.ends_with("src/server/routes_brain.rs")));
    assert!(!test_selection.recommended_tests.is_empty());
    assert!(
        !test_selection.suggested_commands.is_empty(),
        "expected non-empty suggested test commands for src/server/routes_brain.rs"
    );
    assert!(
        elapsed < Duration::from_secs(20),
        "full PanyaForge repo self-scan + hotspots + Tarjan exceeded 20s debug budget: {elapsed:?}"
    );
}

#[derive(Debug, PartialEq, Eq)]
struct ConcurrentWorkerDigest {
    verdict: String,
    total_claims: usize,
    supported_claims: usize,
    contradicted_claims: usize,
    groundedness_bits: u64,
    citation_precision_bits: u64,
    sync_valid_ok: bool,
    sync_tampered_ok: bool,
    hotspot_total_files: usize,
    hotspot_total_edges: usize,
    hotspot_top: Vec<(String, u64, String)>,
    cycles: Vec<(Vec<String>, usize)>,
    rag_hits: Vec<(String, u64)>,
    blackboard_ids: Vec<String>,
}

#[test]
fn scale_concurrent_multi_agent_blackboard_sync_and_verifier() {
    const THREADS: usize = 8;
    const ROUNDS_PER_THREAD: usize = 5;

    let tmp = tempdir().expect("tempdir");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure store dirs");

    // Seed shared read-only corpus across two namespaces ("team-alpha" & "team-beta").
    let mut docs = Vec::new();
    let mut chunks = Vec::new();
    for idx in 0..40usize {
        let ns = if idx < 24 { "team-alpha" } else { "team-beta" };
        let doc_id = format!("conc-doc-{idx:02}");
        let title = format!("Concurrent Spec {idx:02} ({ns})");
        let text = format!(
            "PanyaForge {ns} service {idx:02} runs Axum 0.7 with PostgreSQL 16 and SHA-256 sync bundles. \
             ระบบตรวจสอบความถูกต้องแบบพร้อมกันสำหรับทีม {ns} รายการที่ {idx:02}."
        );
        docs.push(BrainDocument {
            id: doc_id.clone(),
            title: title.clone(),
            content: text.clone(),
            kind: BrainDocKind::Markdown,
            namespace: ns.to_string(),
            source: format!("seed:{ns}"),
            source_path: None,
            tags: vec![ns.to_string(), "concurrent".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-04-01T00:00:00Z".to_string(),
            updated_at: "2026-04-01T00:00:00Z".to_string(),
            content_hash: format!("c-doc-{idx:02}"),
            metadata: BTreeMap::new(),
        });
        chunks.push(BrainChunk {
            id: format!("conc-chunk-{idx:02}"),
            doc_id,
            doc_title: title,
            kind: BrainDocKind::Markdown,
            namespace: ns.to_string(),
            source: format!("seed:{ns}"),
            source_path: None,
            section: "Overview".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text,
            token_estimate: 42,
            char_start: 0,
            char_end: 160,
            tags: vec![ns.to_string(), "concurrent".to_string()],
            created_at: "2026-04-01T00:00:00Z".to_string(),
            content_hash: format!("c-chk-{idx:02}"),
        });
    }
    write_jsonl_records(&documents_file(&paths), &docs);
    write_jsonl_records(&chunks_file(&paths), &chunks);

    // Pre-build RAG indexes so concurrent worker queries are strictly read-only.
    let rag_stats = rag::index_brain(&paths).expect("pre-index concurrent RAG store");
    assert_eq!(rag_stats.chunks_indexed, 40);

    // Seed explicit memories & shared multi-agent blackboard entries.
    remember(
        &paths,
        RememberRequest {
            content: "Team Alpha uses PostgreSQL 16 and never uses MySQL in production.".to_string(),
            title: Some("Alpha DB Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("team-alpha".to_string()),
            tags: vec!["standing_rule".to_string()],
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .expect("remember alpha rule");

    for idx in 0..4usize {
        let scope = if idx < 2 { "team-alpha" } else { "team-beta" };
        post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some(scope.to_string()),
                agent: Some(format!("agent-{idx}")),
                kind: Some(BlackboardKind::Finding),
                title: format!("Finding {idx} for {scope}"),
                content: format!(
                    "Verified SHA-256 sync integrity and Axum 0.7 routing for {scope} worker {idx}."
                ),
                tags: vec![scope.to_string(), "scale".to_string()],
                ttl_minutes: Some(120),
            },
        )
        .expect("post blackboard finding");
    }

    let valid_bundle = export_sync_bundle(&paths, SyncBundleOptions::default(), None)
        .expect("export portable sync bundle");
    let mut tampered_bundle = valid_bundle.clone();
    let replacement = if tampered_bundle.sha256.starts_with('a') {
        "b"
    } else {
        "a"
    };
    tampered_bundle.sha256.replace_range(0..1, replacement);

    let graphrag_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/graphrag");
    let code_index =
        build_code_impact_from_dir(&graphrag_dir, None).expect("scan src/graphrag code impact");

    let passages = vec![
        EvidencePassage {
            index: 1,
            chunk_id: Some("conc-chunk-00".to_string()),
            title: Some("Concurrent Spec 00".to_string()),
            text: "PanyaForge team-alpha service 00 runs Axum 0.7 with PostgreSQL 16 and SHA-256 sync bundles.".to_string(),
        },
        EvidencePassage {
            index: 2,
            chunk_id: Some("conc-chunk-01".to_string()),
            title: Some("Concurrent Spec 01".to_string()),
            text: "Multi-agent blackboard entries enforce fail-closed scope isolation across team-alpha.".to_string(),
        },
    ];
    let standing_rules = vec![
        "Always use PostgreSQL 16 and never use MySQL in production.".to_string(),
    ];
    let answer = "PanyaForge team-alpha runs Axum 0.7 with PostgreSQL 16 and SHA-256 sync bundles [1]. Multi-agent blackboard entries enforce fail-closed scope isolation across team-alpha [2].";

    let shared_paths = Arc::new(paths);
    let shared_valid_bundle = Arc::new(valid_bundle);
    let shared_tampered_bundle = Arc::new(tampered_bundle);
    let shared_code_index = Arc::new(code_index);
    let shared_passages = Arc::new(passages);
    let shared_rules = Arc::new(standing_rules);
    let shared_answer = Arc::new(answer.to_string());
    let allowed_scopes = Arc::new(vec!["team-alpha".to_string()]);
    let barrier = Arc::new(Barrier::new(THREADS));

    let started = Instant::now();
    let mut handles = Vec::with_capacity(THREADS);

    for worker_id in 0..THREADS {
        let paths_ref = Arc::clone(&shared_paths);
        let valid_ref = Arc::clone(&shared_valid_bundle);
        let tampered_ref = Arc::clone(&shared_tampered_bundle);
        let index_ref = Arc::clone(&shared_code_index);
        let passages_ref = Arc::clone(&shared_passages);
        let rules_ref = Arc::clone(&shared_rules);
        let answer_ref = Arc::clone(&shared_answer);
        let scopes_ref = Arc::clone(&allowed_scopes);
        let barrier_ref = Arc::clone(&barrier);

        handles.push(thread::spawn(move || -> ConcurrentWorkerDigest {
            barrier_ref.wait();
            let mut last_digest: Option<ConcurrentWorkerDigest> = None;

            for round in 0..ROUNDS_PER_THREAD {
                let verify =
                    verify_answer_against_passages(&answer_ref, &passages_ref, &rules_ref);
                assert!(verify.groundedness_score.is_finite());
                assert!(verify.citation_precision.is_finite());
                assert!(verify.total_claims >= 2);
                assert_eq!(verify.contradicted_claims, 0);

                let sync_valid_ok =
                    verify_sync_bundle_integrity(&valid_ref).expect("verify valid bundle");
                let sync_tampered_ok =
                    verify_sync_bundle_integrity(&tampered_ref).expect("verify tampered bundle");
                assert!(sync_valid_ok, "valid bundle failed on worker {worker_id}");
                assert!(
                    !sync_tampered_ok,
                    "tampered bundle passed on worker {worker_id}"
                );

                let hotspots = compute_repo_hotspots(&index_ref, 10);
                assert!(hotspots.total_files > 0);
                let hotspot_top: Vec<(String, u64, String)> = hotspots
                    .hotspots
                    .iter()
                    .map(|h| {
                        assert!(h.risk_score.is_finite());
                        (h.file.clone(), h.risk_score.to_bits(), h.risk_tier.clone())
                    })
                    .collect();
                let cycles: Vec<(Vec<String>, usize)> = hotspots
                    .circular_dependencies
                    .iter()
                    .map(|c| (c.files.clone(), c.edge_count))
                    .collect();

                let rag_resp = query_rag_scoped(
                    &paths_ref,
                    &RagQueryRequest {
                        query: "Axum PostgreSQL SHA-256 sync bundles team-alpha".to_string(),
                        mode: RetrievalMode::Hybrid,
                        top_k: 6,
                        namespace: Some("team-alpha".to_string()),
                        recency_boost: false,
                        ..RagQueryRequest::default()
                    },
                    Some(scopes_ref.as_slice()),
                )
                .expect("read-only scoped RAG query");
                assert!(!rag_resp.hits.is_empty());
                for hit in &rag_resp.hits {
                    assert_eq!(
                        hit.chunk.namespace, "team-alpha",
                        "scope leak on worker {worker_id} round {round}"
                    );
                    assert!(hit.score.is_finite());
                }
                let rag_hits: Vec<(String, u64)> = rag_resp
                    .hits
                    .iter()
                    .map(|h| (h.chunk.id.clone(), h.score.to_bits()))
                    .collect();

                let bb_entries = list_blackboard_scoped(
                    &paths_ref,
                    Some("team-alpha"),
                    false,
                    10,
                    Some(scopes_ref.as_slice()),
                )
                .expect("read-only scoped blackboard list");
                assert_eq!(bb_entries.len(), 2);
                for entry in &bb_entries {
                    assert_eq!(entry.scope, "team-alpha");
                }
                let blackboard_ids: Vec<String> =
                    bb_entries.into_iter().map(|e| e.id).collect();

                let digest = ConcurrentWorkerDigest {
                    verdict: verify.verdict,
                    total_claims: verify.total_claims,
                    supported_claims: verify.supported_claims,
                    contradicted_claims: verify.contradicted_claims,
                    groundedness_bits: verify.groundedness_score.to_bits(),
                    citation_precision_bits: verify.citation_precision.to_bits(),
                    sync_valid_ok,
                    sync_tampered_ok,
                    hotspot_total_files: hotspots.total_files,
                    hotspot_total_edges: hotspots.total_edges,
                    hotspot_top,
                    cycles,
                    rag_hits,
                    blackboard_ids,
                };

                if let Some(prev) = &last_digest {
                    assert_eq!(
                        prev, &digest,
                        "non-deterministic intra-thread result on worker {worker_id} round {round}"
                    );
                }
                last_digest = Some(digest);
            }

            last_digest.expect("at least one round executed")
        }));
    }

    let digests: Vec<ConcurrentWorkerDigest> = handles
        .into_iter()
        .enumerate()
        .map(|(idx, handle)| {
            handle
                .join()
                .unwrap_or_else(|_| panic!("worker thread {idx} panicked"))
        })
        .collect();
    let elapsed = started.elapsed();

    assert_eq!(digests.len(), THREADS);
    let baseline = &digests[0];
    for (idx, digest) in digests.iter().enumerate().skip(1) {
        assert_eq!(
            baseline, digest,
            "non-deterministic result between worker 0 and worker {idx}"
        );
    }
    assert!(
        elapsed < Duration::from_secs(20),
        "8-thread concurrent workload exceeded 20s debug budget: {elapsed:?}"
    );
}

#[test]
fn e2e_phase49_neuro_hippo_v5_300_passage_scale_and_determinism() {
    let tmp = tempdir().expect("create isolated tempdir for phase 49 scale test");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure isolated store dirs");

    seed_bilingual_corpus(&paths, 300, 1);

    let graph: HippoDualGraph =
        build_and_save_hippo_dual_graph(&paths).expect("build 300-passage HippoDualGraph");
    assert_eq!(graph.passages.len(), 300);
    assert_eq!(graph.stats.passage_count, 300);
    assert!(!graph.phrases.is_empty());

    let req = Wave2PprRequest {
        conductance: ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "MaxSim late-interaction reranking RAPTOR hierarchical summary \
                        PostgreSQL Axum การคำนวณคะแนน MaxSim สองภาษา"
                    .to_string(),
                top_k: 5,
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        },
        wave2_config: Wave2PprConfig::default(),
    };

    let run1 = query_wave2_hippo(&graph, &req, None, None).expect("first Wave-2 hippo query");
    let run2 = query_wave2_hippo(&graph, &req, None, None).expect("second Wave-2 hippo query");

    assert_eq!(run1.hits.len(), 5, "expected top-5 hits on first run");
    assert_eq!(run2.hits.len(), 5, "expected top-5 hits on second run");

    let ranking1: Vec<(usize, &str, &str, u64)> = run1
        .hits
        .iter()
        .map(|h| {
            assert!(h.score.is_finite(), "run1 hit score must be finite");
            assert!(h.ppr_score.is_finite(), "run1 ppr_score must be finite");
            (
                h.rank,
                h.passage_id.as_str(),
                h.doc_id.as_str(),
                h.score.to_bits(),
            )
        })
        .collect();
    let ranking2: Vec<(usize, &str, &str, u64)> = run2
        .hits
        .iter()
        .map(|h| {
            assert!(h.score.is_finite(), "run2 hit score must be finite");
            assert!(h.ppr_score.is_finite(), "run2 ppr_score must be finite");
            (
                h.rank,
                h.passage_id.as_str(),
                h.doc_id.as_str(),
                h.score.to_bits(),
            )
        })
        .collect();

    assert_eq!(
        ranking1, ranking2,
        "Wave-2 hippo top-5 rankings must be bit-for-bit deterministic across repeated runs"
    );
    assert_eq!(run1.detected_intent, run2.detected_intent);
    assert_eq!(run1.wave2_triggered, run2.wave2_triggered);
    assert_eq!(
        run1.newly_discovered_passages,
        run2.newly_discovered_passages
    );

    assert!(
        !run1.trace_en.trim().is_empty(),
        "expected non-empty English trace on run 1"
    );
    assert!(
        !run1.trace_th.trim().is_empty(),
        "expected non-empty Thai trace on run 1"
    );
    assert_eq!(
        run1.trace_en, run2.trace_en,
        "English trace must be deterministic across runs"
    );
    assert_eq!(
        run1.trace_th, run2.trace_th,
        "Thai trace must be deterministic across runs"
    );
}
