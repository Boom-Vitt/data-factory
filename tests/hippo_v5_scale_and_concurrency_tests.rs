use chrono::{TimeZone, Utc};
use panyaforge::brain::ingest::{chunks_file, documents_file, load_chunks, load_documents};
use panyaforge::brain::types::{BrainChunk, BrainDocKind, BrainDocument};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    apply_plasticity_signals, attach_multiresolution_overlay, build_and_save_hippo_dual_graph,
    build_community_supernodes, build_hippo_dual_graph, get_plasticity_stats_scoped,
    hippo_dual_graph_path, load_hippo_dual_graph, load_synaptic_store, predict_latent_bridges,
    save_hippo_dual_graph, synaptic_weights_path, train_plasticity_from_store,
    ConductanceQueryRequest, HippoDualGraph, HippoQueryRequest, PatternCompletionConfig,
    PlasticityConfig, PlasticityDirection, PlasticitySignal, PlasticityTrainRequest,
    SupernodeConfig, SynapticWeightStore, HIPPO_DUAL_GRAPH_VERSION, MAX_COMMUNITY_SUPERNODES,
    MAX_HIPPO_CONTAINMENT_EDGES, MAX_HIPPO_GRAPH_BYTES, MAX_HIPPO_PASSAGES, MAX_HIPPO_PHRASES,
    MAX_HIPPO_SYNONYM_EDGES, MAX_HIPPO_TRIPLES, MAX_LATENT_BRIDGES, MAX_SYNAPTIC_MULTIPLIER,
    MIN_SYNAPTIC_MULTIPLIER, NEUTRAL_SYNAPTIC_MULTIPLIER, SYNAPTIC_WEIGHT_STORE_VERSION,
};
use panyaforge::graphrag::load_or_build_graph_with_persist;
use panyaforge::rag::{
    predict_next_context_scoped, query_wave2_hippo, query_wave2_hippo_scoped,
    ProspectiveContextRequest, Wave2PprConfig, Wave2PprRequest,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Barrier};
use std::thread;
use tempfile::tempdir;

const FIVE_NAMESPACES: [&str; 5] = ["ns0", "ns1", "ns2", "ns3", "ns4"];
const FOUR_TENANT_NAMESPACES: [&str; 4] = ["ns0", "ns1", "ns2", "ns3"];

const TOPICS_EN: [&str; 5] = [
    "PostgreSQL durable storage gateway routing architecture",
    "Redis cache ring buffer latency telemetry pipeline",
    "Kubernetes cluster container scheduler autoscaling policy",
    "GraphQL federation schema mesh resolver governance",
    "Telemetry observability trace collector metric alerts",
];

const TOPICS_TH: [&str; 5] = [
    "สถาปัตยกรรมเกตเวย์และการจัดเก็บฐานข้อมูล PostgreSQL ที่ทนทาน",
    "ระบบแคช Redis แบบวงแหวนและไปป์ไลน์ตรวจวัดความหน่วง",
    "นโยบายจัดตารางคลัสเตอร์ Kubernetes และการปรับขนาดอัตโนมัติ",
    "การกำกับดูแลสคีมา GraphQL และตัวประมวลผลแบบกระจายศูนย์",
    "ระบบติดตามสถานะและการแจ้งเตือนเมตริกสำหรับโครงสร้างพื้นฐาน",
];

fn write_jsonl_records<T: serde::Serialize>(path: &Path, items: &[T]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create jsonl parent directory");
    }
    let mut buf = String::with_capacity(items.len() * 384);
    for item in items {
        let line = serde_json::to_string(item).expect("serialize jsonl record");
        buf.push_str(&line);
        buf.push('\n');
    }
    fs::write(path, buf).expect("write jsonl file");
}

fn synthesize_bilingual_corpus(
    namespaces: &[&str],
    passages_per_ns: usize,
) -> (Vec<BrainDocument>, Vec<BrainChunk>) {
    const CLUSTER_SIZE: usize = 5;
    let total = namespaces.len() * passages_per_ns;
    let mut docs = Vec::with_capacity(total);
    let mut chunks = Vec::with_capacity(total);

    for (ns_idx, &ns) in namespaces.iter().enumerate() {
        let ns_upper = ns.to_ascii_uppercase();
        let ns_cap = format!("Ns{ns_idx}");

        for local_idx in 0..passages_per_ns {
            let cluster_idx = local_idx / CLUSTER_SIZE;
            let member_idx = local_idx % CLUSTER_SIZE;
            let topic_idx = (ns_idx + cluster_idx) % TOPICS_EN.len();

            let hub = format!("OrbitalHub{ns_cap}C{cluster_idx:02}");
            let anchor_a = format!("QuartzLedger{ns_cap}C{cluster_idx:02}");
            let anchor_b = format!("ZephyrBroker{ns_cap}C{cluster_idx:02}");
            let service_c = format!("CobaltProxy{ns_cap}C{cluster_idx:02}");
            let marker = format!("MARKER_{ns_upper}_C{cluster_idx:02}_M{member_idx}");

            let (relation_line, wikilinks) = match member_idx {
                0 => (
                    format!("[[{hub}]] uses [[{anchor_a}]] for primary ingestion."),
                    vec![hub.clone(), anchor_a.clone()],
                ),
                1 => (
                    format!("[[{hub}]] depends on [[{anchor_b}]] for failover validation."),
                    vec![hub.clone(), anchor_b.clone()],
                ),
                2 => (
                    format!(
                        "[[{hub}]] routes via [[{service_c}]] and [[{anchor_a}]] during peak load."
                    ),
                    vec![hub.clone(), service_c.clone(), anchor_a.clone()],
                ),
                3 => (
                    format!(
                        "[[{hub}]] audits [[{service_c}]] and [[{anchor_b}]] for SLA compliance."
                    ),
                    vec![hub.clone(), service_c.clone(), anchor_b.clone()],
                ),
                _ => (
                    format!(
                        "[[{hub}]] migrated [[{anchor_a}]] to [[{service_c}]] with zero downtime."
                    ),
                    vec![hub.clone(), anchor_a.clone(), service_c.clone()],
                ),
            };

            let doc_id = format!("doc-{ns}-c{cluster_idx:02}-m{member_idx}");
            let chunk_id = format!("chunk-{ns}-c{cluster_idx:02}-m{member_idx}");
            let title = format!("{hub} Bilingual Note {member_idx} ({ns})");
            let ts = format!(
                "2026-06-{:02}T{:02}:00:00Z",
                (cluster_idx % 28) + 1,
                member_idx
            );
            let text = format!(
                "# {title}\n\n{relation_line}\n{} ({marker}).\n{}\n",
                TOPICS_EN[topic_idx], TOPICS_TH[topic_idx],
            );
            let source_path = Some(format!("vault/{ns}/c{cluster_idx:02}_m{member_idx}.md"));
            let tags = vec![ns.to_string(), format!("cluster-{cluster_idx:02}")];

            docs.push(BrainDocument {
                id: doc_id.clone(),
                title: title.clone(),
                content: text.clone(),
                kind: BrainDocKind::Markdown,
                namespace: ns.to_string(),
                source: "hippo-v5-scale-test".to_string(),
                source_path: source_path.clone(),
                tags: tags.clone(),
                wikilinks,
                symbols: Vec::new(),
                created_at: ts.clone(),
                updated_at: ts.clone(),
                content_hash: format!("doc-hash-{doc_id}"),
                metadata: BTreeMap::new(),
            });

            let token_estimate = text.split_whitespace().count().max(1);
            let char_end = text.len();
            chunks.push(BrainChunk {
                id: chunk_id.clone(),
                doc_id,
                doc_title: title,
                kind: BrainDocKind::Markdown,
                namespace: ns.to_string(),
                source: "hippo-v5-scale-test".to_string(),
                source_path,
                section: "overview".to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text,
                token_estimate,
                char_start: 0,
                char_end,
                tags,
                created_at: ts,
                content_hash: format!("chunk-hash-{chunk_id}"),
            });
        }
    }

    (docs, chunks)
}

fn normalize_graph_for_determinism(graph: &HippoDualGraph) -> HippoDualGraph {
    let mut normalized = graph.clone();
    let fixed_ts = "2026-12-27T00:00:00Z".to_string();
    normalized.built_at = fixed_ts.clone();
    normalized.stats.built_at = fixed_ts;
    normalized.stats.elapsed_ms = 0;
    normalized
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

#[test]
fn scale_500_passage_dual_graph_build_supernodes_ca3_and_wave2_query() {
    let dir = tempdir().expect("create isolated temp store directory");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let (synth_docs, synth_chunks) = synthesize_bilingual_corpus(&FIVE_NAMESPACES, 100);
    assert_eq!(synth_docs.len(), 500);
    assert_eq!(synth_chunks.len(), 500);

    write_jsonl_records(&documents_file(&paths), &synth_docs);
    write_jsonl_records(&chunks_file(&paths), &synth_chunks);

    let docs = load_documents(&paths).expect("load 500 synthesized documents");
    let chunks = load_chunks(&paths).expect("load 500 synthesized chunks");
    assert_eq!(docs.len(), 500);
    assert_eq!(chunks.len(), 500);

    let kg = load_or_build_graph_with_persist(&paths, false)
        .expect("build knowledge graph snapshot in memory");
    let graph = build_hippo_dual_graph(&docs, &chunks, &kg);

    // Bounded memory / hard-cap compliance.
    assert_eq!(graph.version, HIPPO_DUAL_GRAPH_VERSION);
    assert_eq!(graph.passages.len(), 500);
    assert_eq!(graph.stats.passage_count, 500);
    assert!(!graph.phrases.is_empty());
    assert!(graph.phrases.len() <= MAX_HIPPO_PHRASES);
    assert!(graph.passages.len() <= MAX_HIPPO_PASSAGES);
    assert!(graph.triples.len() <= MAX_HIPPO_TRIPLES);
    assert!(graph.synonym_edges.len() <= MAX_HIPPO_SYNONYM_EDGES);
    assert!(graph.containment_edges.len() <= MAX_HIPPO_CONTAINMENT_EDGES);
    assert_eq!(
        graph.stats.namespaces,
        FIVE_NAMESPACES
            .iter()
            .map(|ns| (*ns).to_string())
            .collect::<Vec<_>>()
    );

    let serialized_bytes =
        serde_json::to_vec(&graph).expect("serialize 500-passage dual graph to JSON");
    assert!(
        (serialized_bytes.len() as u64) < MAX_HIPPO_GRAPH_BYTES,
        "serialized 500-passage dual graph ({} bytes) must stay below MAX_HIPPO_GRAPH_BYTES",
        serialized_bytes.len()
    );

    // Deterministic canonical ordering across every collection.
    assert!(graph.passages.windows(2).all(|w| w[0].id < w[1].id));
    assert!(graph.phrases.windows(2).all(|w| w[0].id < w[1].id));
    assert!(graph
        .triples
        .windows(2)
        .all(|w| (w[0].id.as_str(), w[0].passage_id.as_str())
            <= (w[1].id.as_str(), w[1].passage_id.as_str())));
    assert!(graph
        .containment_edges
        .windows(2)
        .all(|w| (w[0].phrase_id.as_str(), w[0].passage_id.as_str())
            < (w[1].phrase_id.as_str(), w[1].passage_id.as_str())));
    assert!(graph
        .synonym_edges
        .windows(2)
        .all(|w| (w[0].phrase_a.as_str(), w[0].phrase_b.as_str())
            < (w[1].phrase_a.as_str(), w[1].phrase_b.as_str())));

    // Build community supernodes + CA3 latent bridges and attach overlay.
    let supernode_cfg = SupernodeConfig::default();
    let completion_cfg = PatternCompletionConfig::default();
    let supernodes = build_community_supernodes(&graph, &supernode_cfg);
    let bridges = predict_latent_bridges(&graph, &completion_cfg);
    let (augmented, overlay) =
        attach_multiresolution_overlay(&graph, &supernode_cfg, &completion_cfg);

    assert!(
        !supernodes.is_empty(),
        "500-passage clustered corpus must form community supernodes"
    );
    assert!(supernodes.len() <= MAX_COMMUNITY_SUPERNODES);
    assert!(
        !bridges.is_empty(),
        "500-passage corpus with shared witnesses must predict CA3 latent bridges"
    );
    assert!(bridges.len() <= MAX_LATENT_BRIDGES);
    assert_eq!(overlay.supernodes, supernodes);
    assert_eq!(overlay.latent_bridges, bridges);
    assert!(
        augmented.adjacency.node_kinds.len() >= graph.adjacency.node_kinds.len() + supernodes.len()
    );

    for sn in &supernodes {
        assert!(FIVE_NAMESPACES.contains(&sn.namespace.as_str()));
        assert!(sn.member_passage_ids.len() >= supernode_cfg.min_cluster_size);
        assert!(sn.member_passage_ids.windows(2).all(|w| w[0] < w[1]));
        assert!(sn.cohesion_score.is_finite() && sn.cohesion_score > 0.0);
    }
    for bridge in &bridges {
        assert!(bridge.phrase_a < bridge.phrase_b);
        assert!(bridge.score.is_finite() && bridge.score > 0.0 && bridge.score <= 1.0);
        assert!(!bridge.namespaces.is_empty());
    }

    // Run Wave-2 Inhibitory PPR query on the 500-passage dual graph and verify determinism.
    let req = Wave2PprRequest {
        conductance: ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "OrbitalHubNs0C00 QuartzLedgerNs0C00 ZephyrBrokerNs0C00 ฐานข้อมูล PostgreSQL"
                    .to_string(),
                top_k: 8,
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        },
        wave2_config: Wave2PprConfig::default(),
    };

    let resp1 = query_wave2_hippo(&graph, &req, None, None)
        .expect("wave2 hippo query on 500-passage graph must succeed");
    let resp2 = query_wave2_hippo(&graph, &req, None, None)
        .expect("repeat wave2 hippo query on 500-passage graph must succeed");

    assert!(!resp1.hits.is_empty(), "wave2 query must return ranked hits");
    assert!(resp1.hits.len() <= 8);
    assert!(resp1.supernodes_used > 0);
    assert!(resp1.latent_bridges_used > 0);
    assert!(!resp1.trace_en.is_empty());
    assert!(!resp1.trace_th.is_empty());
    assert_eq!(resp1.hits, resp2.hits);

    for (idx, hit) in resp1.hits.iter().enumerate() {
        assert_eq!(hit.rank, idx + 1);
        assert!(hit.score.is_finite() && hit.score >= 0.0);
    }
}

#[test]
fn concurrency_8_threads_plasticity_train_and_read_no_corruption() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 4;

    let dir = tempdir().expect("create isolated temp store directory");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let (docs, chunks) = synthesize_bilingual_corpus(&FOUR_TENANT_NAMESPACES, 5);
    write_jsonl_records(&documents_file(&paths), &docs);
    write_jsonl_records(&chunks_file(&paths), &chunks);
    let _ = build_and_save_hippo_dual_graph(&paths)
        .expect("pre-persist small dual graph for plasticity concurrency test");

    let shared_paths = Arc::new(paths);
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);

    for tid in 0..THREADS {
        let paths_clone = Arc::clone(&shared_paths);
        let barrier_clone = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> anyhow::Result<()> {
            let ns = FOUR_TENANT_NAMESPACES[tid % FOUR_TENANT_NAMESPACES.len()].to_string();
            barrier_clone.wait();

            for round in 0..ROUNDS {
                let req = PlasticityTrainRequest {
                    namespace: if tid % 2 == 0 { Some(ns.clone()) } else { None },
                    decay_only: false,
                    signals: vec![
                        PlasticitySignal {
                            src_id: format!("phrase:shared_hub_{ns}"),
                            dst_id: format!("passage:chunk-{ns}-c00-m0"),
                            direction: PlasticityDirection::Ltp,
                            strength: 0.65,
                            namespace: ns.clone(),
                            reason: format!("positive_signal_t{tid}_r{round}"),
                        },
                        PlasticitySignal {
                            src_id: format!("phrase:worker_{tid}_r{round}"),
                            dst_id: format!("passage:chunk-{ns}-c00-m1"),
                            direction: PlasticityDirection::Ltp,
                            strength: 0.50,
                            namespace: ns.clone(),
                            reason: "verifier_supported".to_string(),
                        },
                        PlasticitySignal {
                            src_id: format!("phrase:shared_hub_{ns}"),
                            dst_id: format!("passage:chunk-{ns}-c00-m2"),
                            direction: PlasticityDirection::Ltd,
                            strength: 0.60,
                            namespace: ns.clone(),
                            reason: format!("wrong_citation_t{tid}_r{round}"),
                        },
                        PlasticitySignal {
                            src_id: format!("phrase:worker_{tid}_r{round}"),
                            dst_id: format!("passage:chunk-{ns}-c00-m3"),
                            direction: PlasticityDirection::Ltd,
                            strength: 0.45,
                            namespace: ns.clone(),
                            reason: "verifier_contradicted".to_string(),
                        },
                    ],
                    config: None,
                };

                let summary = train_plasticity_from_store(&paths_clone, &req)?;
                anyhow::ensure!(summary.persisted, "train call must persist synaptic store");
                anyhow::ensure!(
                    summary.signals_applied == 4,
                    "expected 4 applied signals, got {}",
                    summary.signals_applied
                );

                let loaded = load_synaptic_store(&paths_clone)?
                    .ok_or_else(|| anyhow::anyhow!("synaptic store missing right after train"))?;
                anyhow::ensure!(loaded.version == SYNAPTIC_WEIGHT_STORE_VERSION);
                for edge in loaded.edges.values() {
                    anyhow::ensure!(
                        edge.multiplier.is_finite()
                            && (MIN_SYNAPTIC_MULTIPLIER..=MAX_SYNAPTIC_MULTIPLIER)
                                .contains(&edge.multiplier),
                        "out-of-bounds synaptic multiplier {} on {}",
                        edge.multiplier,
                        edge.edge_key
                    );
                }

                let scoped_stats =
                    get_plasticity_stats_scoped(&paths_clone, Some(std::slice::from_ref(&ns)))?;
                anyhow::ensure!(scoped_stats.total_tracked_edges > 0);
                anyhow::ensure!(
                    scoped_stats.min_multiplier.is_finite()
                        && scoped_stats.max_multiplier.is_finite()
                        && (MIN_SYNAPTIC_MULTIPLIER..=MAX_SYNAPTIC_MULTIPLIER)
                            .contains(&scoped_stats.min_multiplier)
                        && (MIN_SYNAPTIC_MULTIPLIER..=MAX_SYNAPTIC_MULTIPLIER)
                            .contains(&scoped_stats.max_multiplier)
                );

                let global_stats = get_plasticity_stats_scoped(&paths_clone, None)?;
                anyhow::ensure!(global_stats.total_tracked_edges >= scoped_stats.total_tracked_edges);
            }

            Ok(())
        }));
    }

    let outcomes: Vec<_> = handles.into_iter().map(thread::JoinHandle::join).collect();
    for (tid, joined) in outcomes.into_iter().enumerate() {
        let outcome = joined
            .unwrap_or_else(|_| panic!("plasticity concurrency thread {tid} panicked"));
        assert!(
            outcome.is_ok(),
            "plasticity concurrency thread {tid} failed: {:?}",
            outcome.err()
        );
    }

    assert!(synaptic_weights_path(&shared_paths).is_file());
    let final_store = load_synaptic_store(&shared_paths)
        .expect("final load_synaptic_store must parse cleanly")
        .expect("final synaptic store must exist");

    let expected_per_dir = (THREADS * ROUNDS * 2) as u64;
    assert_eq!(final_store.version, SYNAPTIC_WEIGHT_STORE_VERSION);
    assert_eq!(final_store.total_ltp_events, expected_per_dir);
    assert_eq!(final_store.total_ltd_events, expected_per_dir);
    assert!(!final_store.edges.is_empty());

    for edge in final_store.edges.values() {
        assert!(
            edge.multiplier.is_finite()
                && (MIN_SYNAPTIC_MULTIPLIER..=MAX_SYNAPTIC_MULTIPLIER).contains(&edge.multiplier),
            "final edge {} multiplier {} outside [{MIN_SYNAPTIC_MULTIPLIER}, {MAX_SYNAPTIC_MULTIPLIER}]",
            edge.edge_key,
            edge.multiplier
        );
    }
}

#[test]
fn concurrency_8_threads_wave2_and_prospective_scoped_zero_disk_writes() {
    const THREADS: usize = 8;

    let dir = tempdir().expect("create isolated temp store directory");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    // Populate ONLY documents.jsonl / chunks.jsonl; leave paths.graph completely unpersisted.
    let (docs, chunks) = synthesize_bilingual_corpus(&FOUR_TENANT_NAMESPACES, 25);
    write_jsonl_records(&documents_file(&paths), &docs);
    write_jsonl_records(&chunks_file(&paths), &chunks);

    assert!(
        !paths.graph.exists(),
        "precondition: paths.graph must not exist before unpersisted scoped queries"
    );

    let shared_paths = Arc::new(paths);
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);

    for tid in 0..THREADS {
        let paths_clone = Arc::clone(&shared_paths);
        let barrier_clone = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> anyhow::Result<()> {
            let own_ns = FOUR_TENANT_NAMESPACES[tid % FOUR_TENANT_NAMESPACES.len()].to_string();
            let scopes = vec![own_ns.clone()];
            let other_namespaces: Vec<&str> = FOUR_TENANT_NAMESPACES
                .iter()
                .copied()
                .filter(|&ns| ns != own_ns)
                .collect();

            let wave2_req = Wave2PprRequest {
                conductance: ConductanceQueryRequest {
                    base: HippoQueryRequest {
                        query: "PostgreSQL durable storage gateway routing ฐานข้อมูล".to_string(),
                        top_k: 6,
                        ..HippoQueryRequest::default()
                    },
                    ..ConductanceQueryRequest::default()
                },
                wave2_config: Wave2PprConfig::default(),
            };

            let prospective_req = ProspectiveContextRequest {
                query: "PostgreSQL durable storage gateway routing ฐานข้อมูล".to_string(),
                active_file: Some("src/gateway.rs".to_string()),
                top_k: 6,
                include_code_impact: true,
                include_workflows: true,
                ..ProspectiveContextRequest::default()
            };

            barrier_clone.wait();

            let (wave2_resp, prospective_resp) = if tid % 2 == 0 {
                let w2 = query_wave2_hippo_scoped(&paths_clone, &wave2_req, Some(&scopes))?;
                let pr =
                    predict_next_context_scoped(&paths_clone, &prospective_req, Some(&scopes))?;
                (w2, pr)
            } else {
                let pr =
                    predict_next_context_scoped(&paths_clone, &prospective_req, Some(&scopes))?;
                let w2 = query_wave2_hippo_scoped(&paths_clone, &wave2_req, Some(&scopes))?;
                (w2, pr)
            };

            anyhow::ensure!(
                !wave2_resp.hits.is_empty(),
                "thread {tid} ({own_ns}) expected non-empty wave2 hits"
            );
            anyhow::ensure!(
                !prospective_resp.next_hop_passages.is_empty(),
                "thread {tid} ({own_ns}) expected non-empty prospective passages"
            );

            for hit in &wave2_resp.hits {
                anyhow::ensure!(
                    hit.namespace == own_ns,
                    "wave2 leaked namespace '{}' into '{}'",
                    hit.namespace,
                    own_ns
                );
                for &other_ns in &other_namespaces {
                    let other_marker = format!("MARKER_{}", other_ns.to_ascii_uppercase());
                    anyhow::ensure!(!contains_ci(&hit.doc_id, other_ns));
                    anyhow::ensure!(!contains_ci(&hit.doc_title, other_ns));
                    anyhow::ensure!(!contains_ci(&hit.preview, other_ns));
                    anyhow::ensure!(!contains_ci(&hit.preview, &other_marker));
                    anyhow::ensure!(hit
                        .matched_triples
                        .iter()
                        .all(|t| !contains_ci(t, other_ns)));
                    anyhow::ensure!(hit
                        .matched_phrases
                        .iter()
                        .all(|p| !contains_ci(p, other_ns)));
                }
            }
            for &other_ns in &other_namespaces {
                anyhow::ensure!(!contains_ci(&wave2_resp.trace_en, other_ns));
                anyhow::ensure!(!contains_ci(&wave2_resp.trace_th, other_ns));
            }

            for hit in &prospective_resp.next_hop_passages {
                anyhow::ensure!(
                    hit.namespace == own_ns,
                    "prospective leaked namespace '{}' into '{}'",
                    hit.namespace,
                    own_ns
                );
                for &other_ns in &other_namespaces {
                    let other_marker = format!("MARKER_{}", other_ns.to_ascii_uppercase());
                    anyhow::ensure!(!contains_ci(&hit.doc_id, other_ns));
                    anyhow::ensure!(!contains_ci(&hit.doc_title, other_ns));
                    anyhow::ensure!(!contains_ci(&hit.preview, other_ns));
                    anyhow::ensure!(!contains_ci(&hit.preview, &other_marker));
                }
            }
            for link in &prospective_resp.predicted_latent_links {
                for &other_ns in &other_namespaces {
                    anyhow::ensure!(!contains_ci(&link.phrase_a, other_ns));
                    anyhow::ensure!(!contains_ci(&link.surface_a, other_ns));
                    anyhow::ensure!(!contains_ci(&link.phrase_b, other_ns));
                    anyhow::ensure!(!contains_ci(&link.surface_b, other_ns));
                    anyhow::ensure!(link.namespaces.iter().all(|n| !contains_ci(n, other_ns)));
                    anyhow::ensure!(link
                        .shared_witnesses
                        .iter()
                        .all(|w| !contains_ci(w, other_ns)));
                }
            }
            for &other_ns in &other_namespaces {
                anyhow::ensure!(!contains_ci(
                    &prospective_resp.anticipatory_brief_en,
                    other_ns
                ));
                anyhow::ensure!(!contains_ci(
                    &prospective_resp.anticipatory_brief_th,
                    other_ns
                ));
            }
            anyhow::ensure!(
                prospective_resp
                    .code_blast_hint
                    .as_ref()
                    .is_some_and(|h| h.omitted_for_scope && h.direct_dependents.is_empty()),
                "scoped guest must omit repo-global code blast radius"
            );

            Ok(())
        }));
    }

    let outcomes: Vec<_> = handles.into_iter().map(thread::JoinHandle::join).collect();
    for (tid, joined) in outcomes.into_iter().enumerate() {
        let outcome = joined
            .unwrap_or_else(|_| panic!("scoped query thread {tid} panicked"));
        assert!(
            outcome.is_ok(),
            "scoped query thread {tid} failed: {:?}",
            outcome.err()
        );
    }

    // Strict zero-disk-writes verification on paths.graph.
    assert!(
        !hippo_dual_graph_path(&shared_paths).exists(),
        "scoped unpersisted queries must not write hippo_dual_graph.json"
    );
    assert!(
        !synaptic_weights_path(&shared_paths).exists(),
        "scoped unpersisted queries must not write synaptic_weights.json"
    );
    let graph_dir_entries = if shared_paths.graph.exists() {
        fs::read_dir(&shared_paths.graph)
            .expect("inspect paths.graph directory")
            .count()
    } else {
        0
    };
    assert_eq!(
        graph_dir_entries, 0,
        "scoped unpersisted queries must leave zero files in paths.graph"
    );
}

#[test]
fn determinism_500_passage_dual_graph_serde_roundtrip_identical() {
    let dir = tempdir().expect("create isolated temp store directory");
    let paths = StorePaths::from_root(dir.path().to_path_buf());

    let (docs, chunks) = synthesize_bilingual_corpus(&FIVE_NAMESPACES, 100);
    write_jsonl_records(&documents_file(&paths), &docs);
    write_jsonl_records(&chunks_file(&paths), &chunks);

    let kg = load_or_build_graph_with_persist(&paths, false)
        .expect("build 500-passage knowledge graph in memory");

    let built_forward = build_hippo_dual_graph(&docs, &chunks, &kg);

    let mut rev_docs = docs;
    rev_docs.reverse();
    let mut rev_chunks = chunks;
    rev_chunks.reverse();
    let mut rev_kg = kg;
    rev_kg.entities.reverse();
    rev_kg.edges.reverse();
    rev_kg.claims.reverse();
    rev_kg.communities.reverse();

    let built_reversed = build_hippo_dual_graph(&rev_docs, &rev_chunks, &rev_kg);

    // Every structural component must be identical regardless of input order.
    assert_eq!(built_forward.version, built_reversed.version);
    assert_eq!(built_forward.phrases, built_reversed.phrases);
    assert_eq!(built_forward.passages, built_reversed.passages);
    assert_eq!(built_forward.triples, built_reversed.triples);
    assert_eq!(built_forward.synonym_edges, built_reversed.synonym_edges);
    assert_eq!(
        built_forward.containment_edges,
        built_reversed.containment_edges
    );
    assert_eq!(built_forward.adjacency, built_reversed.adjacency);

    let norm_forward = normalize_graph_for_determinism(&built_forward);
    let norm_reversed = normalize_graph_for_determinism(&built_reversed);
    assert_eq!(norm_forward, norm_reversed);
    assert_eq!(
        serde_json::to_vec(&norm_forward).expect("serialize normalized forward graph"),
        serde_json::to_vec(&norm_reversed).expect("serialize normalized reversed graph"),
        "normalized dual-graph JSON must be byte-for-byte identical across reversed inputs"
    );

    // save_hippo_dual_graph -> load_hippo_dual_graph preserves every structural element
    // identically (with IEEE-754 decimal parse tolerance <= 1e-12 on transcendental IDF
    // weights), and re-serializing `loaded` is 100% byte-for-byte idempotent.
    save_hippo_dual_graph(&paths, &built_forward)
        .expect("persist 500-passage hippo dual graph");
    let loaded = load_hippo_dual_graph(&paths)
        .expect("load persisted 500-passage hippo dual graph")
        .expect("persisted 500-passage hippo dual graph must exist");

    assert_eq!(loaded.version, built_forward.version);
    assert_eq!(loaded.built_at, built_forward.built_at);
    assert_eq!(loaded.passages, built_forward.passages);
    assert_eq!(loaded.triples, built_forward.triples);
    assert_eq!(loaded.synonym_edges, built_forward.synonym_edges);
    assert_eq!(loaded.adjacency, built_forward.adjacency);
    assert_eq!(loaded.stats, built_forward.stats);
    assert_eq!(loaded.phrases.len(), built_forward.phrases.len());
    for (lp, bp) in loaded.phrases.iter().zip(built_forward.phrases.iter()) {
        assert_eq!(lp.id, bp.id);
        assert_eq!(lp.surface, bp.surface);
        assert_eq!(lp.canonical, bp.canonical);
        assert_eq!(lp.aliases, bp.aliases);
        assert_eq!(lp.entity_type, bp.entity_type);
        assert_eq!(lp.doc_freq, bp.doc_freq);
        assert_eq!(lp.namespaces, bp.namespaces);
        assert_eq!(lp.passage_ids, bp.passage_ids);
        assert_eq!(lp.degree, bp.degree);
        assert!(
            (lp.idf_weight - bp.idf_weight).abs() <= 1e-12,
            "phrase {} idf_weight drift exceeded 1e-12: {} vs {}",
            lp.id,
            lp.idf_weight,
            bp.idf_weight
        );
    }
    assert_eq!(
        loaded.containment_edges.len(),
        built_forward.containment_edges.len()
    );
    for (le, be) in loaded
        .containment_edges
        .iter()
        .zip(built_forward.containment_edges.iter())
    {
        assert_eq!(le.phrase_id, be.phrase_id);
        assert_eq!(le.passage_id, be.passage_id);
        assert_eq!(le.mentions, be.mentions);
        assert_eq!(le.in_title, be.in_title);
        assert!(
            (le.weight - be.weight).abs() <= 1e-12,
            "containment edge {}->{} weight drift exceeded 1e-12: {} vs {}",
            le.phrase_id,
            le.passage_id,
            le.weight,
            be.weight
        );
    }
    save_hippo_dual_graph(&paths, &loaded).expect("re-persist loaded dual graph");
    let reloaded = load_hippo_dual_graph(&paths)
        .expect("reload persisted dual graph")
        .expect("reloaded graph must exist");
    assert_eq!(reloaded, loaded);
    assert_eq!(
        serde_json::to_vec(&reloaded).expect("serialize reloaded dual graph"),
        serde_json::to_vec(&loaded).expect("serialize loaded dual graph"),
        "save -> load -> save -> load roundtrip must be bit-for-bit identical"
    );
}

#[test]
fn scale_synaptic_store_eviction_caps_at_max_edges_deterministically() {
    const TOTAL_SIGNALS: usize = 300;
    const MAX_EDGES: usize = 100;

    let now = Utc
        .with_ymd_and_hms(2026, 12, 27, 6, 0, 0)
        .single()
        .expect("valid fixed UTC timestamp");

    let mut signals = Vec::with_capacity(TOTAL_SIGNALS);
    for idx in 0..TOTAL_SIGNALS {
        let ns = FIVE_NAMESPACES[idx % FIVE_NAMESPACES.len()];
        let direction = if idx % 2 == 0 {
            PlasticityDirection::Ltp
        } else {
            PlasticityDirection::Ltd
        };
        let strength = 0.05 + 0.95 * (f64::from(idx as u32) / f64::from((TOTAL_SIGNALS - 1) as u32));
        signals.push(PlasticitySignal {
            src_id: format!("phrase:scale_entity_{idx:03}"),
            dst_id: format!("passage:scale_chunk_{idx:03}"),
            direction,
            strength,
            namespace: ns.to_string(),
            reason: format!("scale_eviction_signal_{idx:03}"),
        });
    }

    let capped_cfg = PlasticityConfig {
        enabled: true,
        max_edges: MAX_EDGES,
        ..PlasticityConfig::default()
    };
    let uncapped_cfg = PlasticityConfig {
        enabled: true,
        max_edges: 1_000,
        ..PlasticityConfig::default()
    };

    let mut capped_store = SynapticWeightStore::default();
    let capped_summary = apply_plasticity_signals(&mut capped_store, &signals, &capped_cfg, now);

    assert_eq!(capped_summary.signals_applied, TOTAL_SIGNALS);
    assert_eq!(capped_summary.edges_pruned, TOTAL_SIGNALS - MAX_EDGES);
    assert_eq!(capped_summary.total_tracked_edges, MAX_EDGES);
    assert_eq!(capped_store.edges.len(), MAX_EDGES);

    let mut uncapped_store = SynapticWeightStore::default();
    let uncapped_summary =
        apply_plasticity_signals(&mut uncapped_store, &signals, &uncapped_cfg, now);
    assert_eq!(uncapped_summary.edges_pruned, 0);
    assert_eq!(uncapped_store.edges.len(), TOTAL_SIGNALS);

    // Every retained edge must have |multiplier - 1.0| >= every evicted edge.
    let min_retained_dist = capped_store
        .edges
        .values()
        .map(|rec| (rec.multiplier - NEUTRAL_SYNAPTIC_MULTIPLIER).abs())
        .fold(f64::INFINITY, f64::min);
    let max_evicted_dist = uncapped_store
        .edges
        .iter()
        .filter(|(key, _)| !capped_store.edges.contains_key(*key))
        .map(|(_, rec)| (rec.multiplier - NEUTRAL_SYNAPTIC_MULTIPLIER).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        min_retained_dist >= max_evicted_dist,
        "expected min retained |multiplier - 1.0| ({min_retained_dist}) >= max evicted ({max_evicted_dist})"
    );

    // Exact deterministic top-100 key set match (smallest distance evicted first, tie-broken by key).
    let mut ranked: Vec<(f64, String)> = uncapped_store
        .edges
        .iter()
        .map(|(key, rec)| {
            (
                (rec.multiplier - NEUTRAL_SYNAPTIC_MULTIPLIER).abs(),
                key.clone(),
            )
        })
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let expected_retained: BTreeSet<String> = ranked
        .into_iter()
        .skip(TOTAL_SIGNALS - MAX_EDGES)
        .map(|(_, key)| key)
        .collect();
    let actual_retained: BTreeSet<String> = capped_store.edges.keys().cloned().collect();
    assert_eq!(actual_retained, expected_retained);

    // Reversed input order produces the exact same retained store.
    let mut reversed_signals = signals;
    reversed_signals.reverse();
    let mut reversed_store = SynapticWeightStore::default();
    let reversed_summary =
        apply_plasticity_signals(&mut reversed_store, &reversed_signals, &capped_cfg, now);
    assert_eq!(reversed_summary.edges_pruned, TOTAL_SIGNALS - MAX_EDGES);
    assert_eq!(reversed_store.edges, capped_store.edges);

    for edge in capped_store.edges.values() {
        assert!(
            edge.multiplier.is_finite()
                && (MIN_SYNAPTIC_MULTIPLIER..=MAX_SYNAPTIC_MULTIPLIER).contains(&edge.multiplier),
            "retained edge {} multiplier {} out of bounds",
            edge.edge_key,
            edge.multiplier
        );
    }
}
