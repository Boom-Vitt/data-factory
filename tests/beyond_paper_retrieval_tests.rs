//! Phase 27 Beyond-Paper Retrieval end-to-end integration tests:
//! 1. ColBERT-style MaxSim + proximity-span late-interaction reranking on EN + Thai notes.
//! 2. Multi-hop Agentic RAG planner bridge discovery + RAGAS evaluation (`evaluate_agentic_reranked_mode`).
//! 3. Hierarchical RAPTOR multi-resolution summary pyramid, strict namespace isolation,
//!    and `panyaforge-agentic` / `panyaforge-raptor` / `panyaforge-hippo` /
//!    `panyaforge-prospective` OpenAI proxy dry-run routing.

use panyaforge::brain::ingest::{ingest_brain, load_documents};
use panyaforge::brain::types::{
    BrainIngestConfig, BrainProxyChatRequest, BrainProxyMessage, RagEvalCase, RagQueryRequest,
    RetrievalMode,
};
use panyaforge::bridge::eval::evaluate_agentic_reranked_mode;
use panyaforge::bridge::proxy::handle_chat_completions_scoped;
use panyaforge::config::StorePaths;
use panyaforge::graphrag::build_graph_from_brain;
use panyaforge::rag::{
    build_raptor_index, index_brain, query_rag_agentic_scoped, query_rag_reranked_scoped,
    query_raptor_scoped, AgenticRagRequest, RaptorLevel, RerankConfig,
};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn write_note(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directories for test note");
    }
    fs::write(path, content).expect("write test note");
}

fn ingest_dir_into_namespace(paths: &StorePaths, vault_dir: &Path, namespace: &str) {
    let cfg = BrainIngestConfig {
        namespace: namespace.to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.to_string_lossy().into_owned()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    ingest_brain(paths, &cfg).expect("ingest test markdown directory into isolated store");
}

fn hit_matches_filename(source_path: Option<&str>, filename: &str) -> bool {
    source_path.is_some_and(|path| {
        Path::new(path)
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == filename)
    })
}

fn assert_unit_metric(name: &str, value: f64) {
    assert!(
        value.is_finite() && (0.0..=1.0).contains(&value),
        "expected {name} to be finite and within [0.0, 1.0], got {value}"
    );
}

#[test]
fn e2e_maxsim_reranker_beats_scattered_noise_on_bilingual_proximity() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    let mut scattered_body = String::from(
        "---\n\
title: \"Quarterly Facility Log\"\n\
---\n\
Quantum scheduling notes appeared briefly during Monday facility orientation.\n\n",
    );
    let filler_topics = [
        "hallway lamps",
        "cafeteria menus",
        "bicycle racks",
        "garden benches",
        "elevator panels",
    ];
    for idx in 1..=10 {
        let topic = filler_topics[(idx - 1) % filler_topics.len()];
        let _ = writeln!(
            scattered_body,
            "Entry {idx} reviews routine {topic} inspections across building wings."
        );
    }
    scattered_body.push_str(
        "\nAt the very bottom, unrelated accounting references a separate ledger alongside archive checksums.\n",
    );

    let focused_body = "---\n\
title: \"Quantum Ledger Checksum Specification\"\n\
---\n\
Concise technical specification for quantum ledger checksum verification.\n\
การตรวจสอบแฮชบัญชีควอนตัมช่วยให้ยืนยันความถูกต้องของธุรกรรมได้อย่างแม่นยำ.\n";

    write_note(&vault_dir.path().join("scattered.md"), &scattered_body);
    write_note(&vault_dir.path().join("focused.md"), focused_body);

    let ingest_cfg = BrainIngestConfig {
        namespace: "tech".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.path().to_string_lossy().into_owned()],
        redact_pii: true,
        ..BrainIngestConfig::default()
    };
    let ingest_report = ingest_brain(&paths, &ingest_cfg).expect("ingest tech notes");
    assert_eq!(
        ingest_report.documents_total, 2,
        "expected 2 ingested documents in tech namespace"
    );
    assert_eq!(
        ingest_report.chunks_total, 2,
        "expected 2 ingested chunks (1 focused, 1 scattered)"
    );

    let index_stats = index_brain(&paths).expect("index RAG store");
    assert_eq!(index_stats.chunks_indexed, 2);

    let tech_scopes = ["tech".to_string()];
    let req = RagQueryRequest {
        query: "quantum ledger checksum".to_string(),
        mode: RetrievalMode::Hybrid,
        top_k: 5,
        namespace: Some("tech".to_string()),
        ..RagQueryRequest::default()
    };
    let rerank_cfg = RerankConfig {
        top_k: 5,
        ..RerankConfig::default()
    };

    let result = query_rag_reranked_scoped(&paths, &req, &rerank_cfg, Some(tech_scopes.as_slice()))
        .expect("run scoped MaxSim reranked RAG query");

    assert_eq!(
        result.hits.len(),
        2,
        "expected both tech chunks in reranked output, got: {:?}",
        result.hits
    );
    assert_eq!(
        result.signals.len(),
        result.hits.len(),
        "signals length must match reranked hits length"
    );

    assert!(
        hit_matches_filename(result.hits[0].chunk.source_path.as_deref(), "focused.md"),
        "expected focused.md to rank #1, got rank #1: {:?} (signals: {:?})",
        result.hits[0].chunk.source_path,
        result.signals
    );

    let focused_hit = result
        .hits
        .iter()
        .find(|hit| hit_matches_filename(hit.chunk.source_path.as_deref(), "focused.md"))
        .expect("focused.md hit must be present");
    let scattered_hit = result
        .hits
        .iter()
        .find(|hit| hit_matches_filename(hit.chunk.source_path.as_deref(), "scattered.md"))
        .expect("scattered.md hit must be present");

    let focused_sig = result
        .signals
        .iter()
        .find(|sig| sig.chunk_id == focused_hit.chunk.id)
        .expect("focused.md rerank signal must be present");
    let scattered_sig = result
        .signals
        .iter()
        .find(|sig| sig.chunk_id == scattered_hit.chunk.id)
        .expect("scattered.md rerank signal must be present");

    assert_eq!(focused_sig.new_rank, 1);
    assert!(
        focused_sig.proximity_score > scattered_sig.proximity_score,
        "expected focused.md proximity_score ({}) > scattered.md proximity_score ({})",
        focused_sig.proximity_score,
        scattered_sig.proximity_score
    );
    assert!(
        focused_sig.maxsim_score > scattered_sig.maxsim_score,
        "expected focused.md maxsim_score ({}) > scattered.md maxsim_score ({})",
        focused_sig.maxsim_score,
        scattered_sig.maxsim_score
    );
    assert!(
        focused_sig.final_score > scattered_sig.final_score,
        "expected focused.md final_score ({}) > scattered.md final_score ({})",
        focused_sig.final_score,
        scattered_sig.final_score
    );

    // Bilingual Thai follow-up query must also rank focused.md #1 with non-zero MaxSim & proximity.
    let thai_req = RagQueryRequest {
        query: "การตรวจสอบแฮชบัญชีควอนตัม".to_string(),
        mode: RetrievalMode::Hybrid,
        top_k: 5,
        namespace: Some("tech".to_string()),
        ..RagQueryRequest::default()
    };
    let thai_result =
        query_rag_reranked_scoped(&paths, &thai_req, &rerank_cfg, Some(tech_scopes.as_slice()))
            .expect("run bilingual Thai MaxSim reranked query");
    assert!(
        !thai_result.hits.is_empty(),
        "expected bilingual Thai query to return at least one hit"
    );
    assert!(
        hit_matches_filename(
            thai_result.hits[0].chunk.source_path.as_deref(),
            "focused.md"
        ),
        "expected focused.md to rank #1 for Thai query, got: {:?}",
        thai_result.hits[0].chunk.source_path
    );
    assert!(
        thai_result.signals[0].maxsim_score > 0.0 && thai_result.signals[0].proximity_score > 0.0,
        "expected positive Thai maxsim and proximity signals, got: {:?}",
        thai_result.signals[0]
    );
}

#[test]
fn e2e_agentic_multihop_planner_discovers_second_hop_bridge_and_evaluates() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &vault_dir.path().join("hop1_gateway.md"),
        "---\n\
title: \"EdgeRouter Gateway Forwarding\"\n\
---\n\
[[EdgeRouter]] forwards payment requests through [[CobaltBridge]] middleware.\n",
    );
    write_note(
        &vault_dir.path().join("hop2_mitigation.md"),
        "---\n\
title: \"CobaltBridge Socket Mitigation\"\n\
---\n\
[[CobaltBridge]] experiences socket exhaustion unless tcp_keepalive_secs is set to 30.\n",
    );

    ingest_dir_into_namespace(&paths, vault_dir.path(), "infra");

    let index_stats = index_brain(&paths).expect("index infra RAG store");
    assert!(
        index_stats.chunks_indexed >= 2,
        "expected at least 2 indexed chunks, got {}",
        index_stats.chunks_indexed
    );

    let graph_report = build_graph_from_brain(&paths).expect("build infra knowledge graph");
    assert_eq!(graph_report.docs_processed, 2);
    assert!(
        graph_report.entities_count >= 2,
        "expected at least EdgeRouter and CobaltBridge entities, got {}",
        graph_report.entities_count
    );

    let infra_scopes = ["infra".to_string()];
    let agentic_req = AgenticRagRequest {
        query: "EdgeRouter payment socket fix".to_string(),
        top_k: 6,
        max_hops: 2,
        namespace: Some("infra".to_string()),
        max_context_tokens: 2048,
        use_maxsim_rerank: true,
        use_raptor_context: false,
    };

    let resp = query_rag_agentic_scoped(&paths, &agentic_req, Some(infra_scopes.as_slice()))
        .expect("run scoped multi-hop agentic RAG query");

    assert!(
        resp.hops.len() >= 2,
        "expected at least 2 multi-hop traces, got {} (hops: {:?})",
        resp.hops.len(),
        resp.hops
    );
    assert!(
        resp.bridge_terms
            .iter()
            .any(|term| term.to_ascii_lowercase().contains("cobaltbridge")),
        "expected bridge_terms to discover cobaltbridge (case-insensitive), got: {:?}",
        resp.bridge_terms
    );

    let has_hop1 = resp
        .hits
        .iter()
        .any(|hit| hit_matches_filename(hit.chunk.source_path.as_deref(), "hop1_gateway.md"));
    let has_hop2 = resp.hits.iter().any(|hit| {
        hit_matches_filename(hit.chunk.source_path.as_deref(), "hop2_mitigation.md")
            && hit.chunk.text.contains("tcp_keepalive_secs")
    });

    assert!(
        has_hop1,
        "expected final agentic hits to include hop1_gateway.md, got: {:?}",
        resp.hits
            .iter()
            .map(|h| (&h.chunk.source_path, &h.chunk.text))
            .collect::<Vec<_>>()
    );
    assert!(
        has_hop2,
        "expected final agentic hits to include hop2_mitigation.md with tcp_keepalive_secs, got: {:?}",
        resp.hits
            .iter()
            .map(|h| (&h.chunk.source_path, &h.chunk.text))
            .collect::<Vec<_>>()
    );
    assert_unit_metric("agentic confidence", resp.confidence);
    assert!(
        !resp.packed_context.text.trim().is_empty(),
        "expected non-empty packed_context from multi-hop agentic retrieval"
    );

    // Evaluate multi-hop agentic reranked retrieval via RAGAS bridge evaluator.
    let docs = load_documents(&paths).expect("load ingested infra documents");
    let expected_doc_ids: Vec<String> = docs.iter().map(|doc| doc.id.clone()).collect();
    assert_eq!(expected_doc_ids.len(), 2);

    let eval_cases = [RagEvalCase {
        query: "EdgeRouter payment socket fix".to_string(),
        expected_doc_ids,
        expected_keywords: vec![
            "EdgeRouter".to_string(),
            "CobaltBridge".to_string(),
            "tcp_keepalive_secs".to_string(),
        ],
        reference_answer: Some(
            "EdgeRouter forwards payment requests through CobaltBridge middleware, which avoids socket exhaustion when tcp_keepalive_secs is set to 30."
                .to_string(),
        ),
        candidate_answer: Some(
            "EdgeRouter routes payments via CobaltBridge; configure tcp_keepalive_secs to 30 to fix socket exhaustion [1] [2]."
                .to_string(),
        ),
    }];

    let report =
        evaluate_agentic_reranked_mode(&paths, &eval_cases, 6, Some(infra_scopes.as_slice()))
            .expect("evaluate agentic reranked mode");

    assert_eq!(report.total_cases, 1);
    assert_eq!(report.cases.len(), 1);
    let case_score = &report.cases[0];
    assert!(
        case_score.recall_at_k > 0.0,
        "expected positive recall_at_k on multi-hop case, got: {case_score:?}"
    );
    assert_unit_metric("case recall_at_k", case_score.recall_at_k);
    assert_unit_metric("case precision_at_k", case_score.precision_at_k);
    assert_unit_metric("case mrr", case_score.mrr);
    assert_unit_metric("case ndcg_at_k", case_score.ndcg_at_k);
    assert_unit_metric("case faithfulness", case_score.faithfulness);
    assert_unit_metric("case answer_relevance", case_score.answer_relevance);
    assert_unit_metric("case citation_accuracy", case_score.citation_accuracy);
    assert_unit_metric(
        "case graph_entity_coverage",
        case_score.graph_entity_coverage,
    );

    assert!(
        report.mean_recall_at_k > 0.0,
        "expected mean_recall_at_k > 0.0, got {}",
        report.mean_recall_at_k
    );
    assert_unit_metric("mean_recall_at_k", report.mean_recall_at_k);
    assert_unit_metric("mean_faithfulness", report.mean_faithfulness);
}

#[tokio::test]
async fn e2e_raptor_summary_pyramid_multiresolution_and_scope_isolation() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let work_dir = tempdir().expect("create isolated temp work vault dir");
    let private_dir = tempdir().expect("create isolated temp private vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure isolated store dirs");

    write_note(
        &work_dir.path().join("work_api.md"),
        "---\n\
title: \"Work API Gateway Architecture\"\n\
---\n\
The work platform API gateway handles payment routing, circuit breakers, and zero-downtime canary rollouts.\n\
Latency budgets stay under 25 milliseconds across regional clusters.\n",
    );
    write_note(
        &work_dir.path().join("work_storage.md"),
        "---\n\
title: \"Work Storage Replication Overview\"\n\
---\n\
Work storage clusters replicate WAL segments across three availability zones with deterministic compaction.\n\
Snapshots verify integrity checksums before promoting standby replicas.\n",
    );
    write_note(
        &work_dir.path().join("work_observability.md"),
        "---\n\
title: \"Work Telemetry and SLO Summary\"\n\
---\n\
Work observability dashboards track p99 latency, error budgets, and distributed trace spans for every service.\n\
Automated alerts notify on-call engineers when saturation crosses policy thresholds.\n",
    );
    write_note(
        &work_dir.path().join("work_security.md"),
        "---\n\
title: \"Work Zero-Trust Access Controls\"\n\
---\n\
Work services enforce mutual TLS certificate rotation, scoped bearer tokens, and strict namespace isolation.\n\
Audit trails record every privileged administrative invocation.\n",
    );

    const PRIVATE_SECRET_ALPHA: &str = "SECRET_PRIVATE_VAULT_TOKEN_991";
    const PRIVATE_SECRET_BETA: &str = "SECRET_PRIVATE_CLINIC_RECORD_774";

    write_note(
        &private_dir.path().join("private_banking.md"),
        &format!(
            "---\n\
title: \"Private Banking Architecture Summary\"\n\
---\n\
Personal offshore banking overview and recovery passphrase {PRIVATE_SECRET_ALPHA}.\n\
Keep this private tax ledger strictly isolated from work summaries.\n"
        ),
    );
    write_note(
        &private_dir.path().join("private_medical.md"),
        &format!(
            "---\n\
title: \"Private Medical Overview\"\n\
---\n\
Confidential personal clinic history and diagnosis marker {PRIVATE_SECRET_BETA}.\n\
Private medical summaries must never appear in work architecture responses.\n"
        ),
    );

    ingest_dir_into_namespace(&paths, work_dir.path(), "work");
    ingest_dir_into_namespace(&paths, private_dir.path(), "private");
    index_brain(&paths).expect("index multi-namespace RAG store");

    let docs = load_documents(&paths).expect("load all ingested documents");
    assert_eq!(docs.len(), 6, "expected 4 work + 2 private documents");
    let doc_ns_by_id: HashMap<&str, &str> = docs
        .iter()
        .map(|doc| (doc.id.as_str(), doc.namespace.as_str()))
        .collect();

    let tree = build_raptor_index(&paths).expect("build persisted RAPTOR summary pyramid");
    assert!(
        tree.level1_count >= 6,
        "expected level1_count >= 6, got {} (tree: {tree:?})",
        tree.level1_count
    );
    assert!(
        tree.level2_count >= 2,
        "expected level2_count >= 2 (separate clusters per namespace), got {} (tree: {tree:?})",
        tree.level2_count
    );

    let level1_ns_by_id: HashMap<&str, &str> = tree
        .nodes
        .iter()
        .filter(|node| node.level == RaptorLevel::Document)
        .map(|node| (node.id.as_str(), node.namespace.as_str()))
        .collect();

    let level2_nodes: Vec<_> = tree
        .nodes
        .iter()
        .filter(|node| node.level == RaptorLevel::Cluster)
        .collect();
    assert!(
        level2_nodes.iter().any(|node| node.namespace == "work"),
        "expected at least one Level-2 cluster node in work namespace"
    );
    assert!(
        level2_nodes.iter().any(|node| node.namespace == "private"),
        "expected at least one Level-2 cluster node in private namespace"
    );

    // Strictly verify NO Level-2 cluster mixes "work" and "private".
    for cluster in &level2_nodes {
        assert!(
            cluster.namespace == "work" || cluster.namespace == "private",
            "unexpected cluster namespace {:?} on node {}",
            cluster.namespace,
            cluster.id
        );
        assert!(
            !cluster.child_ids.is_empty(),
            "Level-2 cluster {} must reference Level-1 children",
            cluster.id
        );
        for child_id in &cluster.child_ids {
            let child_ns = level1_ns_by_id.get(child_id.as_str()).copied();
            assert_eq!(
                child_ns,
                Some(cluster.namespace.as_str()),
                "Level-2 cluster {} (ns={}) mixed child {child_id} from ns={child_ns:?}",
                cluster.id,
                cluster.namespace,
            );
        }
        for doc_id in &cluster.source_doc_ids {
            let doc_ns = doc_ns_by_id.get(doc_id.as_str()).copied();
            assert_eq!(
                doc_ns,
                Some(cluster.namespace.as_str()),
                "Level-2 cluster {} (ns={}) mixed source_doc_id {doc_id} from ns={doc_ns:?}",
                cluster.id,
                cluster.namespace,
            );
        }
        if cluster.namespace == "work" {
            assert!(
                !cluster.summary.contains(PRIVATE_SECRET_ALPHA)
                    && !cluster.summary.contains(PRIVATE_SECRET_BETA)
                    && !cluster.title.contains(PRIVATE_SECRET_ALPHA)
                    && !cluster.title.contains(PRIVATE_SECRET_BETA),
                "work Level-2 cluster leaked private secret: {cluster:?}"
            );
        }
    }

    // Scoped RAPTOR query restricted to ["work"] must return only work summaries and zero private leakage.
    let work_scopes = ["work".to_string()];
    let work_query = query_raptor_scoped(
        &paths,
        "architecture overview summary",
        10,
        None,
        Some(work_scopes.as_slice()),
    )
    .expect("query RAPTOR tree with work scope");

    assert!(
        !work_query.hits.is_empty(),
        "expected non-empty work RAPTOR hits"
    );
    for hit in &work_query.hits {
        assert_eq!(
            hit.node.namespace, "work",
            "scoped RAPTOR query leaked non-work node: {:?}",
            hit.node
        );
        assert!(
            !hit.node.summary.contains(PRIVATE_SECRET_ALPHA)
                && !hit.node.summary.contains(PRIVATE_SECRET_BETA),
            "scoped RAPTOR hit leaked private secret: {:?}",
            hit.node
        );
    }
    assert!(
        !work_query.summary_context.contains(PRIVATE_SECRET_ALPHA)
            && !work_query.summary_context.contains(PRIVATE_SECRET_BETA),
        "scoped RAPTOR summary_context leaked private secret: {}",
        work_query.summary_context
    );

    // Adversarial query directly targeting a private secret token under ["work"] scope.
    let secret_probe = query_raptor_scoped(
        &paths,
        PRIVATE_SECRET_ALPHA,
        10,
        None,
        Some(work_scopes.as_slice()),
    )
    .expect("query RAPTOR tree with private secret probe under work scope");
    for hit in &secret_probe.hits {
        assert_eq!(hit.node.namespace, "work");
    }
    assert!(
        !secret_probe.summary_context.contains(PRIVATE_SECRET_ALPHA)
            && !secret_probe.summary_context.contains(PRIVATE_SECRET_BETA),
        "adversarial secret probe leaked private content: {}",
        secret_probe.summary_context
    );

    // Explicit out-of-scope namespace request must fail closed.
    let forbidden_raptor = query_raptor_scoped(
        &paths,
        "banking overview",
        5,
        Some("private"),
        Some(work_scopes.as_slice()),
    );
    assert!(
        forbidden_raptor.is_err(),
        "expected explicit private namespace query under work scope to fail closed"
    );

    // Seed an additional `"secret"` namespace document before running the scoped `["work"]`
    // proxy dry-run matrix so every retrieval alias proves zero leakage from both `"private"`
    // and `"secret"` namespaces without disturbing the RAPTOR assertions above.
    const SECRET_NAMESPACE_MARKER: &str = "SECRET_NAMESPACE_GATEWAY_CANARY_552";
    let secret_dir = tempdir().expect("create isolated temp secret vault dir");
    write_note(
        &secret_dir.path().join("secret_architecture.md"),
        &format!(
            "---\n\
title: \"Secret Gateway Storage Security Ledger\"\n\
---\n\
Classified gateway, storage, and security runbook marker {SECRET_NAMESPACE_MARKER}.\n\
This secret namespace document must never leak into work-scoped proxy responses.\n"
        ),
    );
    ingest_dir_into_namespace(&paths, secret_dir.path(), "secret");
    index_brain(&paths).expect("re-index multi-namespace RAG store with secret namespace");
    build_raptor_index(&paths).expect("rebuild RAPTOR pyramid with secret namespace");

    assert_eq!(
        fs::read_dir(&paths.graph)
            .expect("read paths.graph before scoped proxy dry-run")
            .count(),
        0,
        "expected paths.graph to be empty before scoped proxy dry-run matrix"
    );

    // Proxy dry-run checks for `panyaforge-agentic`, `panyaforge-raptor`,
    // `panyaforge-hippo`, and `panyaforge-prospective` under ["work"] scope.
    for (model_alias, expected_mode) in [
        ("panyaforge-agentic", "agentic"),
        ("panyaforge-raptor", "raptor"),
        ("panyaforge-hippo", "hippo"),
        ("panyaforge-prospective", "prospective"),
    ] {
        let proxy_req = BrainProxyChatRequest {
            model: model_alias.to_string(),
            messages: vec![BrainProxyMessage {
                role: "user".to_string(),
                content: "Give an architecture overview of gateway, storage, and security."
                    .to_string(),
            }],
            temperature: Some(0.2),
            max_tokens: Some(256),
            upstream_base_url: None,
            retrieval_mode: RetrievalMode::Hybrid,
            namespace: None,
            top_k: 6,
            max_context_tokens: 2048,
            dry_run: true,
            ..Default::default()
        };

        let proxy_resp =
            handle_chat_completions_scoped(&paths, proxy_req, Some(work_scopes.as_slice()))
                .await
                .unwrap_or_else(|err| {
                    panic!("{model_alias} dry-run proxy request should succeed: {err}")
                });

        assert_eq!(
            proxy_resp["model"].as_str(),
            Some(model_alias),
            "unexpected model in dry-run response: {proxy_resp}"
        );
        assert_eq!(
            proxy_resp["panyaforge_context"]["mode"].as_str(),
            Some(expected_mode),
            "unexpected retrieval mode for {model_alias}: {proxy_resp}"
        );
        assert_eq!(
            proxy_resp["panyaforge_context"]["retrieved_mode"].as_str(),
            Some(expected_mode),
            "unexpected retrieved_mode for {model_alias}: {proxy_resp}"
        );
        assert_eq!(
            proxy_resp["panyaforge_context"]["upstream_mode"].as_str(),
            Some("dry_run"),
            "expected dry_run upstream_mode for {model_alias}: {proxy_resp}"
        );
        let assistant_text = proxy_resp["choices"][0]["message"]["content"]
            .as_str()
            .expect("dry-run response must include assistant message content");
        assert!(
            !assistant_text.trim().is_empty(),
            "expected non-empty assistant content for {model_alias}"
        );
        let assistant_lower = assistant_text.to_ascii_lowercase();
        assert!(
            assistant_lower.contains("work")
                || assistant_lower.contains("replication")
                || assistant_lower.contains("zero-trust")
                || assistant_lower.contains("circuit breakers")
                || assistant_lower.contains("telemetry"),
            "expected {model_alias} dry-run response to return work context, got: {assistant_text}"
        );

        let serialized = proxy_resp.to_string();
        assert!(
            !serialized.contains(PRIVATE_SECRET_ALPHA)
                && !serialized.contains(PRIVATE_SECRET_BETA)
                && !serialized.contains(SECRET_NAMESPACE_MARKER)
                && !serialized.contains("secret_architecture.md")
                && !serialized.contains("Secret Gateway Storage Security Ledger")
                && !serialized.contains("private_banking.md")
                && !serialized.contains("private_medical.md"),
            "{model_alias} scoped dry-run leaked private or secret namespace content: {serialized}"
        );

        let graph_entries: Vec<String> = fs::read_dir(&paths.graph)
            .expect("read paths.graph after scoped proxy dry-run")
            .map(|entry| {
                entry
                    .expect("read paths.graph dir entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert!(
            graph_entries.is_empty(),
            "{model_alias} scoped dry-run must perform zero disk writes to paths.graph, found: {graph_entries:?}"
        );
    }
}
