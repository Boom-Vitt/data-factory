use panyaforge::brain::sync_second_brain;
use panyaforge::brain::types::{
    BrainIngestConfig, EntityType, GraphClaim, GraphEdge, GraphEntity, GraphQueryRequest,
    GraphQueryResponse, KnowledgeGraphSnapshot,
};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::{
    community, export_graph_graphml, export_graph_mermaid, find_bridges, find_entity_path, graph,
    graph_health, hippo_dual_graph_path, list_communities, load_or_build_graph, query_graphrag,
    query_hippo_multiresolution_scoped, search, search_graph_entities, temporal_graph_payload,
    ui_graph_payload, verify_overlay_scope_isolation, ConductanceQueryRequest, HippoQueryIntent,
    HippoQueryRequest, HippoRetrievalMode, PatternCompletionConfig, SupernodeConfig,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn write_text(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent directories");
    }
    fs::write(path, content).expect("write fixture file");
}

struct EntitySeed<'a> {
    id: &'a str,
    name: &'a str,
    entity_type: EntityType,
    aliases: &'a [&'a str],
    description: &'a str,
    mention_count: usize,
    first_seen: &'a str,
    last_seen: &'a str,
}

fn make_entity(seed: EntitySeed<'_>) -> GraphEntity {
    GraphEntity {
        id: seed.id.to_string(),
        name: seed.name.to_string(),
        canonical_key: seed.name.to_lowercase().replace(' ', "-"),
        entity_type: seed.entity_type,
        aliases: seed.aliases.iter().map(|s| (*s).to_string()).collect(),
        description: seed.description.to_string(),
        namespaces: vec!["default".to_string()],
        source_doc_ids: vec![format!("doc-{}", seed.id)],
        source_chunk_ids: vec![format!("chunk-{}", seed.id)],
        mention_count: seed.mention_count,
        degree: 0,
        pagerank: 0.0,
        community_id: None,
        first_seen: seed.first_seen.to_string(),
        last_seen: seed.last_seen.to_string(),
    }
}

fn make_edge(
    id: &str,
    source_id: &str,
    target_id: &str,
    relation: &str,
    weight: f64,
    timestamp: &str,
) -> GraphEdge {
    GraphEdge {
        id: id.to_string(),
        source_id: source_id.to_string(),
        target_id: target_id.to_string(),
        relation: relation.to_string(),
        weight,
        evidence: vec![format!("{source_id} {relation} {target_id}")],
        source_chunk_ids: vec![format!("chunk-{source_id}")],
        first_seen: timestamp.to_string(),
        last_seen: timestamp.to_string(),
    }
}

fn add_clique_edges(
    edges: &mut Vec<GraphEdge>,
    prefix: &str,
    member_ids: &[&str],
    relation: &str,
    weight: f64,
    timestamp: &str,
) {
    let mut seq = 0usize;
    for (i, &src) in member_ids.iter().enumerate() {
        for &dst in &member_ids[(i + 1)..] {
            seq += 1;
            edges.push(make_edge(
                &format!("{prefix}-{seq}"),
                src,
                dst,
                relation,
                weight,
                timestamp,
            ));
        }
    }
}

fn recompute_degrees_rank_and_hierarchy(snapshot: &mut KnowledgeGraphSnapshot) {
    let valid_ids: HashSet<&str> = snapshot.entities.iter().map(|e| e.id.as_str()).collect();
    let mut degrees: HashMap<String, usize> = HashMap::new();
    for edge in &snapshot.edges {
        if edge.source_id != edge.target_id
            && valid_ids.contains(edge.source_id.as_str())
            && valid_ids.contains(edge.target_id.as_str())
        {
            *degrees.entry(edge.source_id.clone()).or_insert(0) += 1;
            *degrees.entry(edge.target_id.clone()).or_insert(0) += 1;
        }
    }
    for entity in &mut snapshot.entities {
        entity.degree = degrees.get(&entity.id).copied().unwrap_or(0);
    }
    graph::compute_pagerank(snapshot, 20, 0.85);
    community::build_hierarchical_communities(snapshot, 20);
}

fn build_multi_community_temporal_snapshot() -> KnowledgeGraphSnapshot {
    let jan_start = "2026-01-05T00:00:00Z";
    let jan_end = "2026-01-22T00:00:00Z";
    let feb_ts = "2026-02-14T00:00:00Z";
    let mar_ts = "2026-03-18T00:00:00Z";
    let apr_ts = "2026-04-12T00:00:00Z";

    let entities = vec![
        // Community A: PanyaForge Core (Jan -> Apr)
        make_entity(EntitySeed {
            id: "e-pf",
            name: "PanyaForge",
            entity_type: EntityType::Project,
            aliases: &["ปัญญาฟอร์จ", "PanyaCore"],
            description: "Rust Second Brain and GraphRAG orchestration core",
            mention_count: 5,
            first_seen: jan_start,
            last_seen: apr_ts,
        }),
        make_entity(EntitySeed {
            id: "e-graphrag",
            name: "GraphRAG",
            entity_type: EntityType::Concept,
            aliases: &["กราฟความรู้"],
            description: "Hierarchical community and DRIFT retrieval engine",
            mention_count: 4,
            first_seen: feb_ts,
            last_seen: apr_ts,
        }),
        make_entity(EntitySeed {
            id: "e-rust",
            name: "Rust",
            entity_type: EntityType::Tool,
            aliases: &[],
            description: "Systems language powering zero-dependency indexing",
            mention_count: 4,
            first_seen: jan_start,
            last_seen: apr_ts,
        }),
        make_entity(EntitySeed {
            id: "e-phase18",
            name: "Phase 18",
            entity_type: EntityType::Concept,
            aliases: &[],
            description: "Integration verification milestone for GraphRAG",
            mention_count: 3,
            first_seen: mar_ts,
            last_seen: apr_ts,
        }),
        // Community B: Serving Stack (Feb -> Mar)
        make_entity(EntitySeed {
            id: "e-vllm",
            name: "vLLM",
            entity_type: EntityType::Tool,
            aliases: &["MekongServing"],
            description: "OpenAI-compatible GPU inference server",
            mention_count: 4,
            first_seen: feb_ts,
            last_seen: mar_ts,
        }),
        make_entity(EntitySeed {
            id: "e-sglang",
            name: "SGLang",
            entity_type: EntityType::Tool,
            aliases: &[],
            description: "Structured generation runtime for local models",
            mention_count: 3,
            first_seen: feb_ts,
            last_seen: mar_ts,
        }),
        make_entity(EntitySeed {
            id: "e-docker",
            name: "Docker",
            entity_type: EntityType::Tool,
            aliases: &[],
            description: "Container runtime for serving deployment",
            mention_count: 2,
            first_seen: feb_ts,
            last_seen: mar_ts,
        }),
        make_entity(EntitySeed {
            id: "e-qwen",
            name: "Qwen3",
            entity_type: EntityType::Model,
            aliases: &["Qwen3-8B"],
            description: "Multilingual Thai and English base model",
            mention_count: 4,
            first_seen: feb_ts,
            last_seen: mar_ts,
        }),
        // Community C: Thai Vault & XML-special entity (Mar -> Apr)
        make_entity(EntitySeed {
            id: "e-thai-kg",
            name: "คลังความรู้ไทย",
            entity_type: EntityType::Project,
            aliases: &["ThaiVault"],
            description: "คลังบันทึกความรู้ภาษาไทยสำหรับระบบสืบค้น",
            mention_count: 4,
            first_seen: mar_ts,
            last_seen: apr_ts,
        }),
        make_entity(EntitySeed {
            id: "e-thai-sec",
            name: "ความปลอดภัย",
            entity_type: EntityType::Concept,
            aliases: &["PrivacyGuard"],
            description: "นโยบายปกปิดข้อมูลส่วนบุคคลก่อนจัดเก็บ",
            mention_count: 3,
            first_seen: mar_ts,
            last_seen: apr_ts,
        }),
        make_entity(EntitySeed {
            id: "e-thai-db",
            name: "ฐานข้อมูล",
            entity_type: EntityType::Concept,
            aliases: &["ThaiStore"],
            description: "โครงสร้างจัดเก็บข้อมูลเอกสารและเวกเตอร์",
            mention_count: 3,
            first_seen: mar_ts,
            last_seen: apr_ts,
        }),
        make_entity(EntitySeed {
            id: "e-xml-rd",
            name: r#"R&D <Alpha> "Core""#,
            entity_type: EntityType::Organization,
            aliases: &["RD-Alpha"],
            description: "Handles <xml> & 'quotes' safely during export",
            mention_count: 2,
            first_seen: mar_ts,
            last_seen: apr_ts,
        }),
        // Community D: Legacy Indexer (Jan only)
        make_entity(EntitySeed {
            id: "e-legacy",
            name: "LegacyIndexer",
            entity_type: EntityType::Tool,
            aliases: &[],
            description: "Deprecated January flat-file scanner",
            mention_count: 3,
            first_seen: jan_start,
            last_seen: jan_end,
        }),
        make_entity(EntitySeed {
            id: "e-old-parser",
            name: "LegacyParser",
            entity_type: EntityType::Symbol,
            aliases: &[],
            description: "Old parser replaced in February",
            mention_count: 2,
            first_seen: jan_start,
            last_seen: jan_end,
        }),
        make_entity(EntitySeed {
            id: "e-old-tok",
            name: "LegacyTokenizer",
            entity_type: EntityType::Symbol,
            aliases: &[],
            description: "Old whitespace-only tokenizer",
            mention_count: 2,
            first_seen: jan_start,
            last_seen: jan_end,
        }),
        // Isolated entities (degree == 0)
        make_entity(EntitySeed {
            id: "e-iso-high",
            name: "OrphanIdea",
            entity_type: EntityType::Concept,
            aliases: &[],
            description: "Unlinked architecture scratchpad note",
            mention_count: 7,
            first_seen: mar_ts,
            last_seen: mar_ts,
        }),
        make_entity(EntitySeed {
            id: "e-iso-low",
            name: "บันทึกเดี่ยว",
            entity_type: EntityType::Concept,
            aliases: &[],
            description: "บันทึกภาษาไทยที่ยังไม่ได้เชื่อมโยงกับโปรเจกต์อื่น",
            mention_count: 2,
            first_seen: mar_ts,
            last_seen: mar_ts,
        }),
    ];

    let mut edges = Vec::new();
    add_clique_edges(
        &mut edges,
        "core",
        &["e-pf", "e-graphrag", "e-rust", "e-phase18"],
        "IMPLEMENTS",
        5.0,
        mar_ts,
    );
    add_clique_edges(
        &mut edges,
        "serve",
        &["e-vllm", "e-sglang", "e-docker", "e-qwen"],
        "SERVES_WITH",
        5.0,
        mar_ts,
    );
    add_clique_edges(
        &mut edges,
        "thai",
        &["e-thai-kg", "e-thai-sec", "e-thai-db", "e-xml-rd"],
        "LINKS_TO",
        5.0,
        apr_ts,
    );
    add_clique_edges(
        &mut edges,
        "legacy",
        &["e-legacy", "e-old-parser", "e-old-tok"],
        "PART_OF",
        5.0,
        jan_end,
    );

    // Lightweight cross-community bridges so LPA preserves all 4 cliques as distinct Level-0
    // clusters while producing Level-1 macro communities and deterministic bridge hubs.
    edges.push(make_edge(
        "bridge-pf-vllm",
        "e-pf",
        "e-vllm",
        "DEPLOYS_WITH",
        1.0,
        mar_ts,
    ));
    edges.push(make_edge(
        "bridge-pf-thai",
        "e-pf",
        "e-thai-kg",
        "INDEXES",
        1.0,
        apr_ts,
    ));
    edges.push(make_edge(
        "bridge-vllm-thai",
        "e-vllm",
        "e-thai-kg",
        "SERVES_FOR",
        1.0,
        mar_ts,
    ));
    edges.push(make_edge(
        "bridge-legacy-pf",
        "e-legacy",
        "e-pf",
        "MIGRATED_TO",
        1.0,
        jan_end,
    ));

    let claims = vec![
        GraphClaim {
            id: "cl-pf-1".to_string(),
            subject_id: "e-pf".to_string(),
            predicate: "TARGET_MILESTONE".to_string(),
            object_text: "Ship hierarchical GraphRAG in Phase 18".to_string(),
            confidence: 0.92,
            source_chunk_id: "chunk-e-pf".to_string(),
            timestamp: mar_ts.to_string(),
        },
        GraphClaim {
            id: "cl-legacy-1".to_string(),
            subject_id: "e-legacy".to_string(),
            predicate: "DEPRECATED_IN".to_string(),
            object_text: "Replaced by Rust GraphRAG pipeline".to_string(),
            confidence: 0.85,
            source_chunk_id: "chunk-e-legacy".to_string(),
            timestamp: jan_end.to_string(),
        },
    ];

    let mut snapshot = KnowledgeGraphSnapshot {
        version: 1,
        built_at: apr_ts.to_string(),
        entities,
        edges,
        claims,
        communities: Vec::new(),
    };
    recompute_degrees_rank_and_hierarchy(&mut snapshot);
    snapshot
}

fn assert_valid_graphml_xml(xml: &str, expected_nodes: usize, expected_edges: usize) {
    assert!(
        xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"),
        "GraphML must start with UTF-8 XML declaration"
    );
    assert!(
        xml.contains("<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\""),
        "GraphML must declare the GraphML 1.0 XML namespace"
    );
    assert!(
        xml.contains("<graph id=\"PanyaForgeKnowledgeGraph\" edgedefault=\"directed\">"),
        "GraphML must contain directed graph root element"
    );
    assert!(xml.contains("  </graph>\n</graphml>\n"));

    assert_eq!(xml.matches("<node id=\"").count(), expected_nodes);
    assert_eq!(xml.matches("</node>").count(), expected_nodes);
    assert_eq!(xml.matches("<edge id=\"").count(), expected_edges);
    assert_eq!(xml.matches("</edge>").count(), expected_edges);
    assert_eq!(
        xml.matches("<data key=\"").count(),
        xml.matches("</data>").count()
    );

    // Every `&` must start a valid XML 1.0 entity reference.
    for (idx, _) in xml.match_indices('&') {
        let rest = &xml[idx..];
        let valid_entity = rest.starts_with("&amp;")
            || rest.starts_with("&lt;")
            || rest.starts_with("&gt;")
            || rest.starts_with("&quot;")
            || rest.starts_with("&apos;");
        assert!(
            valid_entity,
            "unescaped '&' found in GraphML at byte {idx}: {:?}",
            &rest[..rest.len().min(24)]
        );
    }

    // Special characters from `R&D <Alpha> "Core"` and its description must be XML-escaped.
    assert!(xml.contains("R&amp;D &lt;Alpha&gt; &quot;Core&quot;"));
    assert!(xml.contains("Handles &lt;xml&gt; &amp; &apos;quotes&apos; safely"));
    assert!(!xml.contains("<Alpha>"));
    assert!(!xml.contains("<xml>"));
}

#[test]
fn e2e_graphrag_build_extract_hierarchy_and_search_modes() {
    let dir = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(dir.path().join("store"));
    let vault_dir = dir.path().join("vault");
    let repo_dir = dir.path().join("repo");
    fs::create_dir_all(vault_dir.join(".obsidian")).expect("create .obsidian marker");

    // 1. Seed realistic Thai + English multi-project Second Brain fixtures.
    write_text(
        &vault_dir.join("panyaforge-graphrag.md"),
        r#"---
title: PanyaForge GraphRAG Architecture
aliases:
  - กราฟความรู้ปัญญาฟอร์จ
  - PanyaGraph
project: PanyaForge
depends_on:
  - Axum
  - Tokio
related:
  - "[[Phase 18 Release Plan]]"
  - "[[MekongServing Cluster]]"
tags: [graphrag, rust, architecture]
date: 2026-03-10
---
# PanyaForge GraphRAG Architecture

PanyaForge implements [[GraphRAG]] with Rust, Axum, and Tokio for local Second Brain retrieval.
PanyaForge uses MLX to fine-tune Qwen3 models and links [[Phase 18 Release Plan]] with [[MekongServing Cluster]].
Decision: Adopt hierarchical GraphRAG and DRIFT hybrid retrieval for Phase 18.
ระบบปัญญาฟอร์จพัฒนา [[กราฟความรู้]] เพื่อรองรับการสืบค้นเอกสารไทยและอังกฤษร่วมกัน
"#,
    );

    write_text(
        &vault_dir.join("phase18-release.md"),
        r#"---
title: Phase 18 Release Plan
project: PanyaForge
depends_on:
  - GraphRAG
  - Qwen3
related:
  - "[[Stacktrace Postmortem]]"
tags: [roadmap, milestone]
date: 2026-03-15
---
# Phase 18 Release Plan

Decision: Ship hierarchical community summaries and MCP grounding confidence in Phase 18.
Target release v0.2.0 connects [[PanyaForge GraphRAG Architecture]] and [[Stacktrace Postmortem]].
Fixed: empty seed fallback crash in src/graphrag/search.rs during Phase 18 verification.
"#,
    );

    write_text(
        &vault_dir.join("stacktrace-postmortem.md"),
        r#"---
title: Stacktrace Postmortem
project: PanyaForge
related:
  - "[[PanyaForge GraphRAG Architecture]]"
tags: [postmortem, rust]
date: 2026-03-18
---
# Stacktrace Postmortem

Investigating a runtime panic during local GraphRAG retrieval:
thread 'main' panicked at 'index out of bounds: the len is 0', src/graphrag/search.rs:420:9
stack backtrace:
   0: panyaforge::graphrag::search::query_graph_local
             at ./src/graphrag/search.rs:420:9
   1: panyaforge::graphrag::query_graphrag
             at ./src/graphrag/mod.rs:88:17

Fix: guard empty seed vector before Personalized PageRank in src/graphrag/search.rs.
"#,
    );

    write_text(
        &repo_dir.join("Cargo.toml"),
        r#"[package]
name = "panyaforge-demo"
version = "0.2.0"
edition = "2021"

[dependencies]
axum = "0.7"
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
rayon = "1"
walkdir = "2"
"#,
    );

    // Pure-English serving note (deliberately avoids Thai "เซิร์ฟเวอร์") for TH -> EN retrieval.
    write_text(
        &vault_dir.join("mekong-serving.md"),
        r#"---
title: MekongServing Cluster
project: MekongServing
depends_on:
  - vLLM
  - Docker
related:
  - "[[SGLang Gateway]]"
tags: [serving, inference]
date: 2026-02-20
---
# MekongServing Cluster

MekongServing deploys quantized Qwen3 adapters on vLLM and SGLang inside Docker containers.
Decision: Prefer vLLM for low-latency batch inference serving in MekongServing.
"#,
    );

    // Pure-Thai vault note (deliberately avoids English "security") for EN -> TH retrieval.
    write_text(
        &vault_dir.join("thai-vault.md"),
        r#"---
title: ความปลอดภัย
aliases:
  - ความปลอดภัยระบบ
project: ChaoPhrayaVault
related:
  - "[[นโยบายปกปิดข้อมูล]]"
tags: [ความปลอดภัย, ภาษาไทย]
date: 2026-02-10
---
# ความปลอดภัย

ChaoPhrayaVault ดูแล [[ความปลอดภัย]] และ [[นโยบายปกปิดข้อมูล]] สำหรับสมองที่สองภาษาไทย
ตัดสินใจ เลือกใช้ระบบปกปิดข้อมูลส่วนบุคคลก่อนบันทึกเอกสารเข้าคลังความรู้
"#,
    );

    write_text(
        &vault_dir.join("siamvoice-asr.md"),
        r#"---
title: SiamVoice Pipeline
project: SiamVoice
depends_on:
  - PyTorch
  - CUDA
related:
  - "[[PanyaForge GraphRAG Architecture]]"
tags: [asr, thai]
date: 2026-01-25
---
# SiamVoice Pipeline

SiamVoice uses PyTorch and CUDA to fine-tune Whisper for Thai audio transcription.
Decision: Train Whisper adapters with PyTorch before syncing transcripts to PanyaForge.
"#,
    );

    // 2. Run end-to-end Second Brain sync (Ingest -> Hybrid RAG -> Knowledge Graph).
    let cfg = BrainIngestConfig {
        namespace: "default".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![
            vault_dir.to_string_lossy().into_owned(),
            repo_dir.to_string_lossy().into_owned(),
        ],
        ..BrainIngestConfig::default()
    };

    let sync_result = sync_second_brain(&paths, &cfg).expect("sync_second_brain should succeed");
    assert!(sync_result["ingest"]["documents_total"].as_u64().unwrap_or(0) >= 7);
    assert!(sync_result["rag"]["chunks_indexed"].as_u64().unwrap_or(0) >= 7);
    assert!(sync_result["graph"]["entities_count"].as_u64().unwrap_or(0) > 15);
    assert!(sync_result["graph"]["edges_count"].as_u64().unwrap_or(0) > 15);
    assert!(sync_result["graph"]["claims_count"].as_u64().unwrap_or(0) >= 3);
    assert!(sync_result["graph"]["communities_count"].as_u64().unwrap_or(0) >= 1);

    // 3. Verify extracted entities, edges, claims, PageRank, and communities.
    let snapshot = load_or_build_graph(&paths).expect("load persisted graph snapshot");
    assert!(!snapshot.entities.is_empty());
    assert!(!snapshot.edges.is_empty());
    assert!(!snapshot.claims.is_empty());
    assert!(!snapshot.communities.is_empty());

    let entity_keys: HashSet<&str> = snapshot
        .entities
        .iter()
        .map(|e| e.canonical_key.as_str())
        .collect();
    for expected_key in [
        "panyaforge",
        "graphrag",
        "axum",
        "tokio",
        "serde",
        "rayon",
        "vllm",
        "phase-18",
        "ความปลอดภัย",
        "กราฟความรู้",
    ] {
        assert!(
            entity_keys.contains(expected_key),
            "expected extracted entity key `{expected_key}` in graph"
        );
    }

    assert!(
        snapshot
            .entities
            .iter()
            .any(|e| e.entity_type == EntityType::Decision),
        "expected Decision entity extracted from `Decision:` lines"
    );
    assert!(
        snapshot
            .entities
            .iter()
            .any(|e| e.entity_type == EntityType::Bug),
        "expected Bug entity extracted from `panicked at` / `Fix:` lines"
    );

    let relations: HashSet<&str> = snapshot.edges.iter().map(|e| e.relation.as_str()).collect();
    for expected_rel in [
        "LINKS_TO",
        "DEPENDS_ON",
        "ERROR_IN",
        "DECIDED",
        "TARGET_MILESTONE",
    ] {
        assert!(
            relations.contains(expected_rel),
            "expected relation `{expected_rel}` in extracted edges"
        );
    }

    // Verify Cargo.toml manifest dependency extraction evidence.
    assert!(
        snapshot.edges.iter().any(|e| {
            e.relation == "DEPENDS_ON"
                && e.evidence
                    .iter()
                    .any(|ev| ev.contains("manifest(Cargo.toml)"))
        }),
        "expected Cargo.toml manifest DEPENDS_ON edge"
    );

    // Verify Rust stacktrace ERROR_IN links to `src/graphrag/search.rs`.
    let search_rs_id = snapshot
        .entities
        .iter()
        .find(|e| e.entity_type == EntityType::File && e.name == "src/graphrag/search.rs")
        .map(|e| e.id.as_str())
        .expect("expected src/graphrag/search.rs file entity from stacktrace");
    assert!(
        snapshot
            .edges
            .iter()
            .any(|e| e.relation == "ERROR_IN" && e.target_id == search_rs_id),
        "expected ERROR_IN edge targeting src/graphrag/search.rs"
    );

    // Verify Decision + Phase 18 milestone claims.
    assert!(snapshot.claims.iter().any(|c| c.predicate == "DECIDED"));
    assert!(snapshot
        .claims
        .iter()
        .any(|c| c.predicate == "TARGET_MILESTONE"));

    // Verify PageRank normalization and non-negativity.
    let pr_sum: f64 = snapshot.entities.iter().map(|e| e.pagerank).sum();
    assert!(
        (pr_sum - 1.0).abs() < 1e-5,
        "PageRank should sum to ~1.0, got {pr_sum}"
    );
    assert!(snapshot
        .entities
        .iter()
        .all(|e| e.pagerank.is_finite() && e.pagerank > 0.0));

    // Verify communities & hierarchical community detection.
    let communities = list_communities(&paths, 50).expect("list communities");
    assert!(!communities.is_empty());
    assert!(communities.iter().any(|c| c.level == 0));
    for pair in communities.windows(2) {
        assert!(pair[0].rank_score >= pair[1].rank_score);
    }
    for comm in &communities {
        assert!(!comm.title.trim().is_empty());
        assert!(!comm.summary_en.trim().is_empty());
        assert!(!comm.summary_th.trim().is_empty());
        assert!(!comm.entity_ids.is_empty());
    }
    assert!(snapshot.entities.iter().all(|e| e.community_id.is_some()));

    let health = graph_health(&paths).expect("graph health metrics");
    assert!(health["level0_communities_count"].as_u64().unwrap_or(0) >= 1);

    // Verify two-level (Level-0 fine clusters + Level-1 macro super-communities) hierarchy.
    let hierarchy_snapshot = build_multi_community_temporal_snapshot();
    let l0_count = hierarchy_snapshot
        .communities
        .iter()
        .filter(|c| c.level == 0)
        .count();
    let l1_comms: Vec<_> = hierarchy_snapshot
        .communities
        .iter()
        .filter(|c| c.level == 1)
        .collect();
    assert!(l0_count >= 4, "expected >= 4 Level-0 clusters");
    assert!(
        !l1_comms.is_empty(),
        "expected Level-1 macro super-communities when >= 4 connected clusters exist"
    );
    for macro_comm in l1_comms {
        assert!(!macro_comm.summary_en.trim().is_empty());
        assert!(!macro_comm.summary_th.trim().is_empty());
        assert!(macro_comm.entity_ids.len() >= 4);
    }

    // 4. Exercise Local, Global, and Hybrid (DRIFT) GraphRAG search modes.
    let local_resp = query_graphrag(
        &paths,
        &GraphQueryRequest {
            query: "PanyaForge GraphRAG Phase 18".to_string(),
            mode: "local".to_string(),
            top_k: 6,
            max_hops: 2,
            namespace: None,
            max_context_tokens: 2048,
        },
    )
    .expect("local GraphRAG query");
    assert_eq!(local_resp.mode, "local");
    assert!(!local_resp.matched_entities.is_empty());
    assert!(!local_resp.subgraph_edges.is_empty());
    assert!(!local_resp.claims.is_empty());
    assert!(!local_resp.supporting_chunks.is_empty());
    assert!(!local_resp.synthesis_en.is_empty());
    assert!(!local_resp.synthesis_th.is_empty());
    assert!(local_resp
        .packed_context
        .text
        .contains("### Knowledge Graph Context"));

    let global_resp = query_graphrag(
        &paths,
        &GraphQueryRequest {
            query: "PanyaForge MekongServing architecture".to_string(),
            mode: "global".to_string(),
            top_k: 6,
            max_hops: 2,
            namespace: None,
            max_context_tokens: 2048,
        },
    )
    .expect("global GraphRAG query");
    assert_eq!(global_resp.mode, "global");
    assert!(!global_resp.matched_communities.is_empty());
    assert!(!global_resp.matched_entities.is_empty());
    assert!(!global_resp.supporting_chunks.is_empty());
    assert!(!global_resp.synthesis_en.is_empty());
    assert!(!global_resp.synthesis_th.is_empty());

    let hybrid_resp = query_graphrag(
        &paths,
        &GraphQueryRequest {
            query: "PanyaForge GraphRAG vLLM Phase 18".to_string(),
            mode: "drift".to_string(),
            top_k: 6,
            max_hops: 2,
            namespace: None,
            max_context_tokens: 2048,
        },
    )
    .expect("hybrid DRIFT GraphRAG query");
    assert_eq!(hybrid_resp.mode, "hybrid");
    assert!(!hybrid_resp.matched_entities.is_empty());
    assert!(!hybrid_resp.subgraph_edges.is_empty());
    assert!(!hybrid_resp.matched_communities.is_empty());
    assert!(!hybrid_resp.claims.is_empty());
    assert!(!hybrid_resp.supporting_chunks.is_empty());
    for (idx, hit) in hybrid_resp.supporting_chunks.iter().enumerate() {
        assert_eq!(hit.rank, idx + 1);
        assert_eq!(hit.citation_id, format!("[{}]", idx + 1));
    }

    // 5. Bidirectional Thai <-> English cross-lingual GraphRAG retrieval.
    // Thai query "เซิร์ฟเวอร์" -> expands to vLLM/serving and retrieves English MekongServing note.
    let th_to_en_resp = query_graphrag(
        &paths,
        &GraphQueryRequest {
            query: "เซิร์ฟเวอร์".to_string(),
            mode: "local".to_string(),
            top_k: 6,
            max_hops: 2,
            namespace: None,
            max_context_tokens: 2048,
        },
    )
    .expect("Thai -> English cross-lingual local query");
    assert!(
        th_to_en_resp
            .matched_entities
            .iter()
            .any(|e| e.canonical_key == "vllm" || e.name.eq_ignore_ascii_case("vLLM")),
        "Thai query `เซิร์ฟเวอร์` should cross-lingually match English `vLLM` entity"
    );
    assert!(
        th_to_en_resp
            .supporting_chunks
            .iter()
            .any(|h| h.chunk.text.contains("vLLM") || h.chunk.doc_title.contains("MekongServing")),
        "Thai query `เซิร์ฟเวอร์` should retrieve English MekongServing supporting chunk"
    );

    // English query "security" -> expands to "ความปลอดภัย" and retrieves Thai vault note.
    let en_to_th_resp = query_graphrag(
        &paths,
        &GraphQueryRequest {
            query: "security".to_string(),
            mode: "hybrid".to_string(),
            top_k: 6,
            max_hops: 2,
            namespace: None,
            max_context_tokens: 2048,
        },
    )
    .expect("English -> Thai cross-lingual hybrid query");
    assert!(
        en_to_th_resp
            .matched_entities
            .iter()
            .any(|e| e.canonical_key == "ความปลอดภัย" || e.name.contains("ความปลอดภัย")),
        "English query `security` should cross-lingually match Thai `ความปลอดภัย` entity"
    );
    assert!(
        en_to_th_resp
            .supporting_chunks
            .iter()
            .any(|h| h.chunk.text.contains("ความปลอดภัย")
                || h.chunk.doc_title.contains("ความปลอดภัย")),
        "English query `security` should retrieve Thai security supporting chunk"
    );

    // 6. Multi-hop reasoning chains.
    let panya_seeds = graph::resolve_entity_ids(&snapshot, "PanyaForge", 3);
    assert!(!panya_seeds.is_empty());
    let chains = search::build_reasoning_chains(&snapshot, &panya_seeds, 8);
    assert!(!chains.is_empty(), "expected multi-hop reasoning chains");
    assert!(
        chains
            .iter()
            .any(|c| c.hops == 2 && c.entity_ids.len() == 3 && c.relations.len() == 2),
        "expected at least one 2-hop reasoning chain"
    );
    for chain in &chains {
        assert!(chain.score.is_finite() && chain.score > 0.0);
        assert!(chain.summary.contains("--[") || chain.summary.contains("<--["));
    }
    for pair in chains.windows(2) {
        assert!(pair[0].score >= pair[1].score);
    }

    // 7. Grounding confidence & MCP formatting.
    let local_conf = search::compute_graph_grounding_confidence(&local_resp);
    let global_conf = search::compute_graph_grounding_confidence(&global_resp);
    let hybrid_conf = search::compute_graph_grounding_confidence(&hybrid_resp);
    let empty_conf = search::compute_graph_grounding_confidence(&GraphQueryResponse::default());

    for conf in [local_conf, global_conf, hybrid_conf] {
        assert!(conf.is_finite() && conf > 0.0 && (0.0..=1.0).contains(&conf));
    }
    assert!(empty_conf.abs() < f64::EPSILON);

    let mcp_block = search::format_graph_response_for_mcp(&hybrid_resp, 2048);
    assert!(mcp_block.starts_with("<panyaforge_second_brain_context>\n"));
    assert!(mcp_block.ends_with("</panyaforge_second_brain_context>"));
    assert!(mcp_block.contains("<knowledge_graph>"));
    assert!(mcp_block.contains("### GraphRAG Synthesis"));
    assert!(mcp_block.contains("- EN:"));
    assert!(mcp_block.contains("- TH:"));
    assert!(mcp_block.contains("### Grounding"));
    assert!(mcp_block.contains("- Confidence:"));
    assert!(mcp_block.contains("<evidence id=\"[1]\""));
    assert!(mcp_block.contains("</evidence>"));
    assert!(mcp_block.contains("<citation_instructions>"));
}

#[test]
fn e2e_graph_paths_bridges_temporal_diff_and_exports() {
    let dir = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(dir.path().join("store"));
    paths.ensure_dirs().expect("ensure store directories");

    let snapshot_v1 = build_multi_community_temporal_snapshot();
    graph::save_graph(&paths, &snapshot_v1).expect("save v1 snapshot");

    // 1. Shortest path with bilingual EN/TH explanations (found multi-hop, 0-hop, and unreachable).
    let path = find_entity_path(&paths, "LegacyIndexer", "SGLang", 5).expect("find path");
    assert!(path.found);
    assert_eq!(path.hops, 3);
    assert_eq!(path.entities.len(), 4);
    assert_eq!(path.edges.len(), 3);
    assert_eq!(path.entities[0].name, "LegacyIndexer");
    assert_eq!(path.entities[3].name, "SGLang");
    assert!(path.explanation_en.contains("Shortest path (3 hops):"));
    assert!(path.explanation_en.contains("PanyaForge"));
    assert!(path.explanation_th.contains("เส้นทางที่สั้นที่สุด (3 ขั้น):"));
    assert!(path.explanation_th.contains("vLLM"));

    let self_path = find_entity_path(&paths, "PanyaForge", "PanyaForge", 3).expect("self path");
    assert!(self_path.found);
    assert_eq!(self_path.hops, 0);
    assert!(self_path.explanation_en.contains("0 hops"));
    assert!(self_path.explanation_th.contains("0 ขั้น"));

    let missing_path =
        find_entity_path(&paths, "PanyaForge", "OrphanIdea", 5).expect("unreachable path");
    assert!(!missing_path.found);
    assert_eq!(missing_path.hops, 0);
    assert!(missing_path.explanation_en.contains("No path found"));
    assert!(missing_path.explanation_th.contains("ไม่พบเส้นทางเชื่อมโยง"));

    // 2. Cross-community bridge entities.
    let bridges = find_bridges(&paths, 10).expect("find bridges");
    assert!(!bridges.is_empty());
    assert_eq!(bridges[0].entity_id, "e-pf");
    assert!(bridges[0].connected_communities.len() >= 3);
    assert!(bridges[0].cross_edge_weight >= 3.0);
    assert!(bridges[0].bridge_score > 0.0);
    for pair in bridges.windows(2) {
        assert!(pair[0].bridge_score >= pair[1].bridge_score);
    }
    assert!(
        bridges
            .iter()
            .all(|b| b.entity_id != "e-iso-high" && b.entity_id != "e-old-parser"),
        "isolated and intra-cluster leaf entities must not be reported as bridges"
    );

    // 3. Isolated entities (`degree == 0`), ordered by mention_count descending.
    let isolated = graph::find_isolated_entities(&snapshot_v1, 10);
    assert_eq!(isolated.len(), 2);
    assert_eq!(isolated[0].id, "e-iso-high");
    assert_eq!(isolated[1].id, "e-iso-low");
    assert!(isolated.iter().all(|e| e.degree == 0));
    assert_eq!(graph::find_isolated_entities(&snapshot_v1, 1).len(), 1);

    // 4. Interactive entity search (English, Thai, alias, type-filtered, and empty top-PR).
    let by_alias = search_graph_entities(&paths, "ปัญญาฟอร์จ", Some(EntityType::Project), 10)
        .expect("search by Thai alias");
    assert!(by_alias.iter().any(|e| e.id == "e-pf"));
    assert!(by_alias
        .iter()
        .all(|e| e.entity_type == EntityType::Project));

    let wrong_type = search_graph_entities(&paths, "vLLM", Some(EntityType::Model), 10)
        .expect("search with non-matching type");
    assert!(wrong_type.is_empty());

    let top_tools = search_graph_entities(&paths, "", Some(EntityType::Tool), 3)
        .expect("search empty query top tools");
    assert_eq!(top_tools.len(), 3);
    assert!(top_tools.iter().all(|e| e.entity_type == EntityType::Tool));

    // 5. Temporal graph filtering across disjoint windows.
    let full_temporal =
        temporal_graph_payload(&paths, None, None, 50).expect("unbounded temporal payload");
    assert_eq!(full_temporal.total_entities, snapshot_v1.entities.len());
    assert_eq!(full_temporal.total_edges, snapshot_v1.edges.len());

    let spring_temporal = temporal_graph_payload(
        &paths,
        Some("2026-03-01T00:00:00Z"),
        Some("2026-04-30T23:59:59Z"),
        50,
    )
    .expect("March-April temporal payload");
    assert!(!spring_temporal.nodes.is_empty());
    assert!(spring_temporal
        .nodes
        .iter()
        .all(|n| n.id != "e-legacy" && n.id != "e-old-parser" && n.id != "e-old-tok"));
    assert!(spring_temporal.nodes.iter().any(|n| n.id == "e-thai-kg"));
    assert!(spring_temporal
        .edges
        .iter()
        .all(|e| e.id != "bridge-legacy-pf"));

    let jan_temporal = temporal_graph_payload(
        &paths,
        Some("2026-01-01T00:00:00Z"),
        Some("2026-01-31T23:59:59Z"),
        50,
    )
    .expect("January temporal payload");
    assert!(jan_temporal.nodes.iter().any(|n| n.id == "e-legacy"));
    assert!(jan_temporal.nodes.iter().all(|n| n.id != "e-thai-kg"));

    let inverted_temporal = temporal_graph_payload(
        &paths,
        Some("2026-05-01T00:00:00Z"),
        Some("2026-04-01T00:00:00Z"),
        50,
    )
    .expect("inverted temporal window");
    assert!(inverted_temporal.nodes.is_empty());
    assert!(inverted_temporal.edges.is_empty());

    // 6. Snapshot evolution diff (`compare_snapshots`).
    let mut snapshot_v2 = snapshot_v1.clone();
    let removed_ids: HashSet<&str> = ["e-legacy", "e-old-parser", "e-old-tok"]
        .into_iter()
        .collect();
    snapshot_v2
        .entities
        .retain(|e| !removed_ids.contains(e.id.as_str()));
    snapshot_v2
        .edges
        .retain(|e| !removed_ids.contains(e.source_id.as_str()) && !removed_ids.contains(e.target_id.as_str()));
    for entity in &mut snapshot_v2.entities {
        if entity.id == "e-pf" {
            entity.mention_count = 14;
        } else if entity.id == "e-vllm" {
            entity.mention_count = 9;
        }
    }
    let may_ts = "2026-05-05T00:00:00Z";
    snapshot_v2.built_at = may_ts.to_string();
    snapshot_v2.entities.extend([
        make_entity(EntitySeed {
            id: "e-eval-suite",
            name: "ThaiEvalSuite",
            entity_type: EntityType::Project,
            aliases: &[],
            description: "Thai LLM accuracy and latency benchmark suite",
            mention_count: 6,
            first_seen: may_ts,
            last_seen: may_ts,
        }),
        make_entity(EntitySeed {
            id: "e-eval-mmlu",
            name: "MMLU-Thai",
            entity_type: EntityType::Concept,
            aliases: &[],
            description: "Thai academic reasoning evaluation dataset",
            mention_count: 4,
            first_seen: may_ts,
            last_seen: may_ts,
        }),
        make_entity(EntitySeed {
            id: "e-eval-lat",
            name: "LatencyBench",
            entity_type: EntityType::Tool,
            aliases: &[],
            description: "Token throughput and TTFT harness",
            mention_count: 3,
            first_seen: may_ts,
            last_seen: may_ts,
        }),
    ]);
    add_clique_edges(
        &mut snapshot_v2.edges,
        "eval",
        &["e-eval-suite", "e-eval-mmlu", "e-eval-lat"],
        "EVALUATES",
        5.0,
        may_ts,
    );
    recompute_degrees_rank_and_hierarchy(&mut snapshot_v2);

    let diff = community::compare_snapshots(&snapshot_v1, &snapshot_v2);
    assert_eq!(diff.old_entities, snapshot_v1.entities.len());
    assert_eq!(diff.new_entities, snapshot_v2.entities.len());
    for added in ["ThaiEvalSuite", "MMLU-Thai", "LatencyBench"] {
        assert!(
            diff.added_entities.iter().any(|name| name == added),
            "expected `{added}` in diff.added_entities"
        );
    }
    for removed in ["LegacyIndexer", "LegacyParser", "LegacyTokenizer"] {
        assert!(
            diff.removed_entities.iter().any(|name| name == removed),
            "expected `{removed}` in diff.removed_entities"
        );
    }
    assert!(diff
        .growing_hubs
        .iter()
        .any(|(name, old, new)| name == "PanyaForge" && *old == 5 && *new == 14));
    assert!(diff
        .growing_hubs
        .iter()
        .any(|(name, old, new)| name == "vLLM" && *old == 4 && *new == 9));
    assert_eq!(
        diff.growing_hubs[0].0, "PanyaForge",
        "largest mention-count delta should rank first"
    );
    assert!(
        !diff.emerging_communities.is_empty(),
        "new ThaiEvalSuite cluster should be reported as an emerging community"
    );

    // 7. Interactive UI Graph Payload: bounded, finite, non-overlapping layout coordinates.
    let ui_full = ui_graph_payload(&paths, 100, None, None).expect("full UI graph payload");
    assert_eq!(ui_full.total_entities, snapshot_v1.entities.len());
    assert_eq!(ui_full.total_edges, snapshot_v1.edges.len());
    assert_eq!(ui_full.nodes.len(), snapshot_v1.entities.len());
    assert_eq!(ui_full.edges.len(), snapshot_v1.edges.len());
    assert!(!ui_full.communities.is_empty());

    for node in &ui_full.nodes {
        assert!(node.x.is_finite() && (0.06..=0.94).contains(&node.x));
        assert!(node.y.is_finite() && (0.06..=0.94).contains(&node.y));
        assert!(node.radius.is_finite() && node.radius > 0.0);
    }
    for (i, a) in ui_full.nodes.iter().enumerate() {
        for b in &ui_full.nodes[(i + 1)..] {
            let dist = (a.x - b.x).hypot(a.y - b.y);
            assert!(
                dist > 1e-3,
                "nodes `{}` and `{}` overlapped at ({:.4}, {:.4}) vs ({:.4}, {:.4})",
                a.id,
                b.id,
                a.x,
                a.y,
                b.x,
                b.y
            );
        }
    }

    let pf_comm_id = snapshot_v1
        .entities
        .iter()
        .find(|e| e.id == "e-pf")
        .and_then(|e| e.community_id)
        .expect("PanyaForge community_id");
    let ui_comm =
        ui_graph_payload(&paths, 50, None, Some(pf_comm_id)).expect("community-filtered UI");
    assert!(!ui_comm.nodes.is_empty());
    assert!(ui_comm
        .nodes
        .iter()
        .all(|n| n.community_id == Some(pf_comm_id)));

    // 8. Mermaid, focused subgraph Mermaid/JSON, and valid XML GraphML exports.
    let full_mermaid = export_graph_mermaid(&paths, 25).expect("export full Mermaid");
    assert!(full_mermaid.starts_with("flowchart LR\n"));
    assert!(full_mermaid.contains("PanyaForge"));
    assert!(full_mermaid.contains("-->|\""));

    let sub_mermaid = graph::export_subgraph_mermaid(&path.entities, &path.edges);
    assert!(sub_mermaid.starts_with("flowchart LR\n"));
    assert!(sub_mermaid.contains("LegacyIndexer"));
    assert!(sub_mermaid.contains("SGLang"));
    assert!(!sub_mermaid.contains("OrphanIdea"));

    // Include one extra dangling edge to confirm `export_subgraph_json` keeps only induced edges.
    let mut sub_edges_with_dangling = path.edges.clone();
    sub_edges_with_dangling.push(make_edge(
        "dangling-edge",
        "e-pf",
        "e-thai-kg",
        "INDEXES",
        1.0,
        "2026-04-12T00:00:00Z",
    ));
    let sub_json = graph::export_subgraph_json(&path.entities, &sub_edges_with_dangling);
    assert_eq!(
        sub_json["node_count"].as_u64(),
        Some(path.entities.len() as u64)
    );
    assert_eq!(
        sub_json["edge_count"].as_u64(),
        Some(path.edges.len() as u64)
    );
    assert_eq!(
        sub_json["entities"].as_array().map(Vec::len),
        Some(path.entities.len())
    );
    assert_eq!(
        sub_json["edges"].as_array().map(Vec::len),
        Some(path.edges.len())
    );

    let graphml = export_graph_graphml(&paths).expect("export GraphML");
    assert_valid_graphml_xml(&graphml, snapshot_v1.entities.len(), snapshot_v1.edges.len());
}

#[test]
fn e2e_phase49_graphrag_vs_hippo_multiresolution_zero_write_parity() {
    let store_dir = tempdir().expect("create temp store dir");
    let vault_dir = tempdir().expect("create temp bilingual vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store dirs");

    // 1. Multi-hop bilingual (TH <-> EN) vault in the `default` namespace:
    //    Hop 1 (Thai): ChaoPhrayaGateway + ฐานข้อมูล -> SiamBridge
    //    Hop 2 (Bilingual bridge): SiamBridge -> LannaLedger + database + ความปลอดภัย
    //    Hop 3 (Target passage): LannaLedger + DuckDB + security + LannaVaultCheckpoint49
    //    Plus unrelated distractors so top_k = 5 must genuinely rank the target passage.
    write_text(
        &vault_dir.path().join("hop1-gateway-th.md"),
        r#"---
title: เกตเวย์เจ้าพระยา
project: ChaoPhrayaGateway
depends_on:
  - SiamBridge
related:
  - "[[SiamBridge Router]]"
tags: [เกตเวย์, ฐานข้อมูล, ภาษาไทย]
date: 2026-04-01
---
# เกตเวย์เจ้าพระยา

[[ChaoPhrayaGateway]] เชื่อมต่อระบบ [[ฐานข้อมูล]] ผ่าน [[SiamBridge]] เพื่อส่งต่อคำร้องแบบหลายขั้นตอน
Decision: Route [[ChaoPhrayaGateway]] queries through [[SiamBridge]] for bilingual knowledge indexing.
"#,
    );

    write_text(
        &vault_dir.path().join("hop2-bridge.md"),
        r#"---
title: SiamBridge Router
project: SiamBridge
depends_on:
  - LannaLedger
related:
  - "[[LannaLedger Storage]]"
tags: [bridge, database, routing]
date: 2026-04-05
---
# SiamBridge Router

[[SiamBridge]] connects [[ChaoPhrayaGateway]] to [[LannaLedger]] and synchronizes [[database]] snapshots with [[ความปลอดภัย]].
[[SiamBridge]] uses [[LannaLedger]] for verified multi-hop replication streams.
"#,
    );

    write_text(
        &vault_dir.path().join("hop3-target-ledger.md"),
        r#"---
title: LannaLedger Storage
project: LannaLedger
depends_on:
  - DuckDB
related:
  - "[[SiamBridge Router]]"
tags: [storage, database, security]
date: 2026-04-10
---
# LannaLedger Storage

[[LannaLedger]] persists immutable audit trails using [[DuckDB]] and enforces [[security]] checksums via LannaVaultCheckpoint49.
Decision: Finalize [[LannaLedger]] checkpoint recovery with LannaVaultCheckpoint49 for Thai and English vault durability.
"#,
    );

    write_text(
        &vault_dir.path().join("distractor-audio.md"),
        r#"---
title: Acoustic Studio Notes
project: ChiangMaiAudio
tags: [audio, acoustics]
date: 2026-03-01
---
# Acoustic Studio Notes

[[ChiangMaiAudio]] calibrates microphone gain and room acoustics for podcast mastering.
"#,
    );

    write_text(
        &vault_dir.path().join("distractor-botany.md"),
        r#"---
title: Orchid Greenhouse Log
project: DoiSuthepFlora
tags: [botany, greenhouse]
date: 2026-03-05
---
# Orchid Greenhouse Log

[[DoiSuthepFlora]] records misting schedules and humidity readings for highland orchids.
"#,
    );

    write_text(
        &vault_dir.path().join("distractor-marine.md"),
        r#"---
title: Andaman Tide Almanac
project: PhuketTides
tags: [oceanography, tides]
date: 2026-03-08
---
# Andaman Tide Almanac

[[PhuketTides]] publishes coastal swell forecasts and harbor tide tables.
"#,
    );

    // 2. Sync vault into Second Brain (Ingest -> Hybrid RAG -> Knowledge Graph).
    let cfg = BrainIngestConfig {
        namespace: "default".to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![vault_dir.path().to_string_lossy().into_owned()],
        ..BrainIngestConfig::default()
    };
    let sync_result = sync_second_brain(&paths, &cfg).expect("sync_second_brain should succeed");
    assert!(sync_result["ingest"]["documents_total"].as_u64().unwrap_or(0) >= 6);

    let hippo_path = hippo_dual_graph_path(&paths);
    assert!(
        !hippo_path.exists(),
        "precondition: sync_second_brain must not create hippo_dual_graph.json"
    );

    // 3. Query with bilingual multi-hop terms that do NOT name the target passage directly.
    let query = "ChaoPhrayaGateway SiamBridge ฐานข้อมูล";
    let graph_resp = query_graphrag(
        &paths,
        &GraphQueryRequest {
            query: query.to_string(),
            mode: "hybrid".to_string(),
            top_k: 5,
            max_hops: 2,
            namespace: Some("default".to_string()),
            max_context_tokens: 2048,
        },
    )
    .expect("GraphRAG hybrid query should succeed");

    assert!(
        !hippo_path.exists(),
        "query_graphrag must not create hippo_dual_graph.json"
    );

    // 4. Run scoped multi-resolution Hippo retrieval with allowed_scopes = Some(&["default"]).
    let default_scope = ["default".to_string()];
    let hippo_req = ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: query.to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            top_k: 5,
            namespace: None,
            ..HippoQueryRequest::default()
        },
        intent_override: Some(HippoQueryIntent::MultiHop),
        ..ConductanceQueryRequest::default()
    };
    let (hippo_resp, overlay) = query_hippo_multiresolution_scoped(
        &paths,
        &hippo_req,
        &SupernodeConfig::default(),
        &PatternCompletionConfig::default(),
        Some(&default_scope),
    )
    .expect("scoped Hippo multi-resolution query should succeed");

    // 5. Verify both engines surface the exact same multi-hop target passage.
    let graph_target_hit = graph_resp
        .supporting_chunks
        .iter()
        .find(|hit| {
            hit.chunk.doc_title == "LannaLedger Storage"
                || hit.chunk.text.contains("LannaVaultCheckpoint49")
        })
        .expect("query_graphrag must surface multi-hop target passage `LannaLedger Storage`");

    let hippo_target_hit = hippo_resp
        .response
        .hits
        .iter()
        .find(|hit| {
            hit.doc_title == "LannaLedger Storage"
                || hit.preview.contains("LannaVaultCheckpoint49")
        })
        .expect(
            "query_hippo_multiresolution_scoped must surface multi-hop target passage `LannaLedger Storage`",
        );

    assert_eq!(
        graph_target_hit.chunk.id, hippo_target_hit.chunk_id,
        "GraphRAG and Hippo multi-resolution must agree on the target chunk_id"
    );
    assert!(
        hippo_resp
            .response
            .hits
            .iter()
            .all(|hit| hit.namespace == "default"),
        "all scoped Hippo hits must stay within namespace `default`"
    );
    assert!(
        verify_overlay_scope_isolation(&overlay, &default_scope),
        "multi-resolution overlay must remain strictly isolated to `default`"
    );

    // 6. Verify query_hippo_multiresolution_scoped performed zero disk writes to hippo_dual_graph.json.
    assert!(
        !hippo_path.exists(),
        "query_hippo_multiresolution_scoped must perform zero disk writes to hippo_dual_graph.json"
    );
}
