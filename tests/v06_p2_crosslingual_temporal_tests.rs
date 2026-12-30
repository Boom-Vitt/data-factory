//! PanyaForge v0.6 Pillar 2 Integration Tests:
//! - Cross-Lingual EN↔TH Retrieval (BM25 + Hybrid RAG + Evidence Calibration + Explicit Memory Recall)
//! - Anti-Fake Abstention Guard on Unrelated Thai & English Queries
//! - Offline-Safe Local Embedding Provider Auto-Discovery
//! - Temporal Memory Time-Travel (`valid_from`, `valid_until`, `as_of`) & Backward Compatibility

use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::memory::{
    load_all_memories, recall, recall_scoped, remember, update_memory, UpdateMemoryRequest,
};
use panyaforge::brain::types::{
    BrainIngestConfig, MemoryItem, MemoryKind, RagQueryRequest, RecallQuery, RememberRequest,
    RetrievalMode,
};
use panyaforge::config::StorePaths;
use panyaforge::rag::crosslingual::{
    concept_lexicon_count, crosslingual_overlap_score, detect_local_embedding_providers,
    expand_bilingual_query_terms, extract_crosslingual_concept_tags,
};
use panyaforge::rag::{index_brain, query_rag_scoped};
use std::time::{Duration, Instant};
use tempfile::tempdir;

fn make_store() -> (tempfile::TempDir, StorePaths) {
    let dir = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store dirs");
    (dir, paths)
}

#[test]
fn test_v06_p2_crosslingual_lexicon_and_en_th_retrieval() {
    assert!(
        concept_lexicon_count() >= 120,
        "lexicon must have >= 120 concept groups, got {}",
        concept_lexicon_count()
    );

    let (_dir, paths) = make_store();

    // Seed English and Thai memories in the same namespace
    let mem_en_db = remember(
        &paths,
        RememberRequest {
            content: "PostgreSQL database query latency increased to 450ms after index bloat."
                .to_string(),
            title: Some("Database Latency Incident".to_string()),
            kind: Some(MemoryKind::BugFix),
            namespace: Some("eng".to_string()),
            tags: vec!["postgres".to_string(), "latency".to_string()],
            ..Default::default()
        },
    )
    .expect("remember EN db latency");

    let mem_th_cache = remember(
        &paths,
        RememberRequest {
            content: "กลยุทธ์แคชหน่วยความจำลดเวลาตอบสนองของบริการลง 65%".to_string(),
            title: Some("แผนแคชหน่วยความจำ".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("eng".to_string()),
            tags: vec!["แคช".to_string()],
            ..Default::default()
        },
    )
    .expect("remember TH cache strategy");

    let _mem_en_auth = remember(
        &paths,
        RememberRequest {
            content: "OAuth authentication refresh token rotation runs every 15 minutes."
                .to_string(),
            title: Some("Auth Token Rotation".to_string()),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("eng".to_string()),
            tags: vec!["security".to_string()],
            ..Default::default()
        },
    )
    .expect("remember EN auth token");

    // 1. Explicit Memory Recall: Thai query -> English memory
    let th_to_en_mem = recall_scoped(
        &paths,
        &RecallQuery {
            query: "ความหน่วงฐานข้อมูล".to_string(),
            namespace: Some("eng".to_string()),
            top_k: 5,
            ..Default::default()
        },
        None,
    )
    .expect("recall TH->EN");
    assert!(
        !th_to_en_mem.is_empty(),
        "Thai query must retrieve English database latency memory"
    );
    assert_eq!(
        th_to_en_mem[0].item.id, mem_en_db.id,
        "Top hit for 'ความหน่วงฐานข้อมูล' must be EN DB latency memory, got: {:?}",
        th_to_en_mem.iter().map(|h| &h.item.title).collect::<Vec<_>>()
    );
    assert!(
        th_to_en_mem[0]
            .matched_terms
            .iter()
            .any(|t| t == "xl:database")
            && th_to_en_mem[0]
                .matched_terms
                .iter()
                .any(|t| t == "xl:latency"),
        "matched_terms must surface canonical xl: tags: {:?}",
        th_to_en_mem[0].matched_terms
    );

    // 2. Explicit Memory Recall: English query -> Thai memory
    let en_to_th_mem = recall_scoped(
        &paths,
        &RecallQuery {
            query: "cache memory strategy".to_string(),
            namespace: Some("eng".to_string()),
            top_k: 5,
            ..Default::default()
        },
        None,
    )
    .expect("recall EN->TH");
    assert!(
        !en_to_th_mem.is_empty(),
        "English query must retrieve Thai cache memory strategy"
    );
    assert_eq!(
        en_to_th_mem[0].item.id, mem_th_cache.id,
        "Top hit for 'cache memory strategy' must be TH cache strategy memory, got: {:?}",
        en_to_th_mem.iter().map(|h| &h.item.title).collect::<Vec<_>>()
    );

    // 3. Hybrid RAG (BM25 + Vector + Calibration) end-to-end cross-lingual retrieval
    ingest_brain(
        &paths,
        &BrainIngestConfig {
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            ..Default::default()
        },
    )
    .expect("ingest brain");
    index_brain(&paths).expect("index brain");

    // 3a. Thai query -> English chunk via Hybrid RAG
    let rag_th_to_en = query_rag_scoped(
        &paths,
        &RagQueryRequest {
            query: "ความหน่วงฐานข้อมูล".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            namespace: Some("eng".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("rag TH->EN");
    assert!(
        !rag_th_to_en.hits.is_empty(),
        "Hybrid RAG Thai query must return English database latency chunk"
    );
    assert!(
        rag_th_to_en.hits[0]
            .chunk
            .text
            .contains("PostgreSQL database query latency"),
        "Top RAG hit should be the English DB latency chunk, got: {}",
        rag_th_to_en.hits[0].chunk.text
    );
    let cal_th_to_en = rag_th_to_en
        .calibration
        .expect("calibration must be present");
    assert!(
        !cal_th_to_en.abstention_recommended,
        "Grounded TH->EN cross-lingual retrieval must NOT abstain: {cal_th_to_en:?}"
    );

    // 3b. English query -> Thai chunk via Hybrid RAG
    let rag_en_to_th = query_rag_scoped(
        &paths,
        &RagQueryRequest {
            query: "cache memory strategy".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            namespace: Some("eng".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("rag EN->TH");
    assert!(
        !rag_en_to_th.hits.is_empty(),
        "Hybrid RAG English query must return Thai cache strategy chunk"
    );
    assert!(
        rag_en_to_th.hits[0]
            .chunk
            .text
            .contains("กลยุทธ์แคชหน่วยความจำ"),
        "Top RAG hit should be the Thai cache strategy chunk, got: {}",
        rag_en_to_th.hits[0].chunk.text
    );
    let cal_en_to_th = rag_en_to_th
        .calibration
        .expect("calibration must be present");
    assert!(
        !cal_en_to_th.abstention_recommended,
        "Grounded EN->TH cross-lingual retrieval must NOT abstain: {cal_en_to_th:?}"
    );

    // 4. Query expansion helper check
    let expanded = expand_bilingual_query_terms("ความหน่วงฐานข้อมูล");
    assert!(expanded.contains(&"xl:database".to_string()));
    assert!(expanded.contains(&"xl:latency".to_string()));
    assert!(expanded.contains(&"database".to_string()));
    assert!(expanded.contains(&"latency".to_string()));
}

#[test]
fn test_v06_p2_anti_fake_abstention_guard_for_unrelated_queries() {
    let (_dir, paths) = make_store();

    remember(
        &paths,
        RememberRequest {
            content: "PostgreSQL database auth token policy uses 15m JWT expiry.".to_string(),
            title: Some("Database & Auth Policy".to_string()),
            namespace: Some("ops".to_string()),
            ..Default::default()
        },
    )
    .expect("seed ops memory");

    ingest_brain(
        &paths,
        &BrainIngestConfig {
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            ..Default::default()
        },
    )
    .expect("ingest brain");
    index_brain(&paths).expect("index brain");

    // Unrelated Thai food query must produce 0 concept tags and 0 overlap
    let unrelated_th = "สูตรอาหารญี่ปุ่นราเมน";
    assert!(
        extract_crosslingual_concept_tags(unrelated_th).is_empty(),
        "unrelated Thai query must emit zero concept tags"
    );
    assert!(
        expand_bilingual_query_terms(unrelated_th).is_empty(),
        "unrelated Thai query must emit zero expanded terms"
    );
    assert_eq!(
        crosslingual_overlap_score(
            unrelated_th,
            "PostgreSQL database auth token policy uses 15m JWT expiry."
        ),
        0.0
    );

    // Explicit memory recall must return empty on unrelated Thai query
    let mem_hits = recall_scoped(
        &paths,
        &RecallQuery {
            query: unrelated_th.to_string(),
            namespace: Some("ops".to_string()),
            top_k: 5,
            ..Default::default()
        },
        None,
    )
    .expect("recall unrelated TH");
    assert!(
        mem_hits.is_empty(),
        "unrelated Thai query must return 0 memory hits, got {}",
        mem_hits.len()
    );

    // Hybrid RAG must trigger abstention guard
    let rag_unans = query_rag_scoped(
        &paths,
        &RagQueryRequest {
            query: unrelated_th.to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            namespace: Some("ops".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("rag unrelated TH");
    let cal = rag_unans.calibration.expect("calibration must be present");
    assert!(
        cal.abstention_recommended,
        "unrelated Thai query against DB/auth corpus MUST recommend abstention: {cal:?}"
    );
    assert_eq!(cal.confidence_band, "abstain");
}

#[test]
fn test_v06_p2_local_embedding_provider_auto_discovery_fast_offline_safe() {
    let started = Instant::now();
    let providers = detect_local_embedding_providers(50);
    let elapsed = started.elapsed();

    assert!(
        elapsed < Duration::from_millis(500),
        "local embedding auto-discovery must finish in < 500ms, took {elapsed:?}"
    );
    assert_eq!(providers.len(), 3);

    let names: Vec<&str> = providers.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec!["ollama", "lm_studio_mlx", "vllm_openai_compat"]);

    for provider in &providers {
        assert!(
            provider.base_url.starts_with("http://127.0.0.1:"),
            "auto-discovery must probe loopback only: {}",
            provider.base_url
        );
        assert!(!provider.model_hint.is_empty());
        if provider.available {
            assert!(provider.latency_ms.is_some());
        } else {
            assert!(provider.latency_ms.is_none());
        }
    }
}

#[test]
fn test_v06_p2_temporal_memory_time_travel_as_of() {
    let (_dir, paths) = make_store();

    // Memory A: valid from 2026-01-01 to 2026-06-01
    let mem_a = remember(
        &paths,
        RememberRequest {
            content: "Primary cloud region is ap-southeast-1 (Singapore) on cluster v1.".to_string(),
            title: Some("Primary Cloud Region v1".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("infra".to_string()),
            valid_from: Some("2026-01-01T00:00:00Z".to_string()),
            valid_until: Some("2026-06-01T00:00:00Z".to_string()),
            ..Default::default()
        },
    )
    .expect("remember memory A");

    // Memory B: supersedes A, valid from 2026-06-01 onwards
    let mem_b = remember(
        &paths,
        RememberRequest {
            content: "Primary cloud region migrated to ap-southeast-7 (Bangkok) on cluster v2."
                .to_string(),
            title: Some("Primary Cloud Region v2".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("infra".to_string()),
            supersedes: Some(mem_a.id.clone()),
            valid_from: Some("2026-06-01T00:00:00Z".to_string()),
            valid_until: None,
            ..Default::default()
        },
    )
    .expect("remember memory B");

    // 1. Point-in-time: 2026-03-15 -> returns A and NOT B
    let march_hits = recall_scoped(
        &paths,
        &RecallQuery {
            query: "Primary cloud region".to_string(),
            namespace: Some("infra".to_string()),
            top_k: 10,
            as_of: Some("2026-03-15T00:00:00Z".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("recall as_of 2026-03-15");
    assert_eq!(march_hits.len(), 1, "expected only A in March 2026");
    assert_eq!(march_hits[0].item.id, mem_a.id);

    // 1b. Date-only YYYY-MM-DD fallback also works cleanly
    let march_date_only = recall_scoped(
        &paths,
        &RecallQuery {
            query: "Primary cloud region".to_string(),
            namespace: Some("infra".to_string()),
            top_k: 10,
            as_of: Some("2026-03-15".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("recall as_of date-only");
    assert_eq!(march_date_only.len(), 1);
    assert_eq!(march_date_only[0].item.id, mem_a.id);

    // 2. Exact handoff boundary: 2026-06-01 -> half-open [valid_from, valid_until) returns B and NOT A
    let handoff_hits = recall_scoped(
        &paths,
        &RecallQuery {
            query: "Primary cloud region".to_string(),
            namespace: Some("infra".to_string()),
            top_k: 10,
            as_of: Some("2026-06-01T00:00:00Z".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("recall as_of 2026-06-01");
    assert_eq!(handoff_hits.len(), 1);
    assert_eq!(handoff_hits[0].item.id, mem_b.id);

    // 3. Point-in-time: 2026-08-15 -> returns B and NOT A
    let aug_hits = recall_scoped(
        &paths,
        &RecallQuery {
            query: "Primary cloud region".to_string(),
            namespace: Some("infra".to_string()),
            top_k: 10,
            as_of: Some("2026-08-15T00:00:00Z".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("recall as_of 2026-08-15");
    assert_eq!(aug_hits.len(), 1, "expected only B in August 2026");
    assert_eq!(aug_hits[0].item.id, mem_b.id);

    // 4. Point-in-time: 2025-12-01 (before A started) -> returns neither A nor B
    let dec2025_hits = recall_scoped(
        &paths,
        &RecallQuery {
            query: "Primary cloud region".to_string(),
            namespace: Some("infra".to_string()),
            top_k: 10,
            as_of: Some("2025-12-01T00:00:00Z".to_string()),
            ..Default::default()
        },
        None,
    )
    .expect("recall as_of 2025-12-01");
    assert!(
        dec2025_hits.is_empty(),
        "expected neither A nor B in Dec 2025, got {}",
        dec2025_hits.len()
    );

    // 5. Current truth (as_of = None) -> returns B and NOT A
    let current_hits = recall_scoped(
        &paths,
        &RecallQuery {
            query: "Primary cloud region".to_string(),
            namespace: Some("infra".to_string()),
            top_k: 10,
            as_of: None,
            ..Default::default()
        },
        None,
    )
    .expect("recall current truth");
    assert_eq!(current_hits.len(), 1);
    assert_eq!(current_hits[0].item.id, mem_b.id);

    // 6. Auto-stamping valid_until on supersession when old memory has valid_until = None
    let old_fact = remember(
        &paths,
        RememberRequest {
            content: "Rate limit quota is 100 req/min for free tier.".to_string(),
            namespace: Some("api".to_string()),
            valid_from: Some("2026-02-01T00:00:00Z".to_string()),
            valid_until: None,
            ..Default::default()
        },
    )
    .expect("remember old fact");

    let new_fact = remember(
        &paths,
        RememberRequest {
            content: "Rate limit quota raised to 500 req/min for free tier.".to_string(),
            namespace: Some("api".to_string()),
            supersedes: Some(old_fact.id.clone()),
            valid_from: Some("2026-07-01T00:00:00Z".to_string()),
            ..Default::default()
        },
    )
    .expect("remember new fact superseding old fact");

    let reloaded = load_all_memories(&paths).expect("reload memories");
    let reloaded_old = reloaded
        .iter()
        .find(|m| m.id == old_fact.id)
        .expect("old fact exists");
    assert_eq!(
        reloaded_old.valid_until.as_deref(),
        Some("2026-07-01T00:00:00Z"),
        "superseding memory must auto-stamp valid_until on superseded memory"
    );

    let may_api = recall(
        &paths,
        &RecallQuery {
            query: "Rate limit quota free tier".to_string(),
            namespace: Some("api".to_string()),
            as_of: Some("2026-05-01T00:00:00Z".to_string()),
            ..Default::default()
        },
    )
    .expect("recall api as_of May");
    assert_eq!(may_api.len(), 1);
    assert_eq!(may_api[0].item.id, old_fact.id);

    let sep_api = recall(
        &paths,
        &RecallQuery {
            query: "Rate limit quota free tier".to_string(),
            namespace: Some("api".to_string()),
            as_of: Some("2026-09-01T00:00:00Z".to_string()),
            ..Default::default()
        },
    )
    .expect("recall api as_of Sep");
    assert_eq!(sep_api.len(), 1);
    assert_eq!(sep_api[0].item.id, new_fact.id);

    // 7. update_memory supports patching valid_from / valid_until
    let patched = update_memory(
        &paths,
        &new_fact.id,
        UpdateMemoryRequest {
            valid_until: Some("2026-10-01T00:00:00Z".to_string()),
            ..Default::default()
        },
    )
    .expect("update valid_until")
    .expect("memory found");
    assert_eq!(
        patched.valid_until.as_deref(),
        Some("2026-10-01T00:00:00Z")
    );
    let nov_api = recall(
        &paths,
        &RecallQuery {
            query: "Rate limit quota free tier".to_string(),
            namespace: Some("api".to_string()),
            as_of: Some("2026-11-01T00:00:00Z".to_string()),
            ..Default::default()
        },
    )
    .expect("recall api as_of Nov");
    assert!(
        nov_api.is_empty(),
        "after updated valid_until, memory should not be valid at Nov 2026"
    );

    // 8. Scoped guest isolation still holds during time-travel
    let guest_scopes = vec!["api".to_string()];
    let cross_ns_err = recall_scoped(
        &paths,
        &RecallQuery {
            query: "Primary cloud region".to_string(),
            namespace: Some("infra".to_string()),
            as_of: Some("2026-03-15T00:00:00Z".to_string()),
            ..Default::default()
        },
        Some(&guest_scopes),
    );
    assert!(
        cross_ns_err.is_err(),
        "scoped guest must not time-travel into disallowed namespace"
    );

    // 9. Malformed as_of returns explicit error
    let bad_as_of = recall(
        &paths,
        &RecallQuery {
            query: "Primary cloud region".to_string(),
            as_of: Some("not-a-valid-date".to_string()),
            ..Default::default()
        },
    );
    assert!(bad_as_of.is_err(), "invalid as_of timestamp must return Err");
}

#[test]
fn test_v06_p2_legacy_json_backward_compatibility() {
    // Legacy v0.5 JSON without valid_from / valid_until / as_of must deserialize cleanly
    let legacy_memory_json = r#"{
        "id": "mem-legacy001",
        "content": "Legacy memory without temporal fields",
        "title": "Legacy Memory",
        "kind": "semantic",
        "namespace": "default",
        "tags": ["legacy"],
        "source_agent": "claude-code",
        "importance": 0.8,
        "pinned": false,
        "created_at": "2025-05-01T12:00:00Z",
        "updated_at": "2025-05-01T12:00:00Z",
        "access_count": 3,
        "content_hash": "deadbeef"
    }"#;
    let parsed_mem: MemoryItem =
        serde_json::from_str(legacy_memory_json).expect("deserialize legacy MemoryItem");
    assert_eq!(parsed_mem.id, "mem-legacy001");
    assert_eq!(parsed_mem.valid_from, None);
    assert_eq!(parsed_mem.valid_until, None);

    // Serializing MemoryItem with None temporal fields omits them cleanly
    let serialized = serde_json::to_string(&parsed_mem).expect("serialize MemoryItem");
    assert!(!serialized.contains("valid_from"));
    assert!(!serialized.contains("valid_until"));

    let legacy_remember_json = r#"{"content": "Legacy remember payload"}"#;
    let parsed_req: RememberRequest =
        serde_json::from_str(legacy_remember_json).expect("deserialize legacy RememberRequest");
    assert_eq!(parsed_req.valid_from, None);
    assert_eq!(parsed_req.valid_until, None);

    let legacy_recall_json = r#"{"query": "legacy query"}"#;
    let parsed_recall: RecallQuery =
        serde_json::from_str(legacy_recall_json).expect("deserialize legacy RecallQuery");
    assert_eq!(parsed_recall.as_of, None);

    let legacy_update_json = r#"{"title": "Updated Legacy"}"#;
    let parsed_update: UpdateMemoryRequest =
        serde_json::from_str(legacy_update_json).expect("deserialize legacy UpdateMemoryRequest");
    assert_eq!(parsed_update.valid_from, None);
    assert_eq!(parsed_update.valid_until, None);
}
