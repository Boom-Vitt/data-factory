use panyaforge::brain::exclude::{
    add_excluded_folder, is_path_excluded, purge_excluded_everywhere,
};
use panyaforge::brain::ingest::{ingest_brain, ingest_delta_paths, load_documents};
use panyaforge::brain::types::BrainIngestConfig;
use panyaforge::config::StorePaths;
use panyaforge::graphrag::hippo::{
    attach_multiresolution_overlay, build_and_save_hippo_dual_graph, hippo_dual_graph_path,
    load_hippo_dual_graph, load_or_build_hippo_dual_graph_scoped, patch_hippo_dual_graph_for_docs,
    HippoDualGraph, HippoEdgeKind, HippoNodeKind, HippoPhraseNode, PatternCompletionConfig,
    SupernodeConfig, HIPPO_DUAL_GRAPH_VERSION,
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
    ingest_brain(paths, &cfg).expect("ingest test vault directory");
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

fn find_phrase<'a>(graph: &'a HippoDualGraph, expected: &str) -> Option<&'a HippoPhraseNode> {
    let target = normalize_key(expected);
    graph.phrases.iter().find(|phrase| {
        normalize_key(&phrase.canonical) == target
            || normalize_key(&phrase.surface) == target
            || phrase
                .aliases
                .iter()
                .any(|alias| normalize_key(alias) == target)
    })
}

fn has_synonym_pair(graph: &HippoDualGraph, left: &str, right: &str) -> bool {
    let (Some(a), Some(b)) = (find_phrase(graph, left), find_phrase(graph, right)) else {
        return false;
    };
    if a.id == b.id {
        return false;
    }

    let edge_exists = graph.synonym_edges.iter().any(|edge| {
        edge.similarity > 0.0
            && edge.similarity <= 1.0
            && !edge.reason.is_empty()
            && ((edge.phrase_a == a.id && edge.phrase_b == b.id)
                || (edge.phrase_a == b.id && edge.phrase_b == a.id))
    });
    let adj_exists = graph
        .adjacency
        .neighbors
        .get(&a.id)
        .is_some_and(|entries| {
            entries.iter().any(|entry| {
                entry.target_id == b.id && entry.edge_kind == HippoEdgeKind::Synonymy
            })
        });

    edge_exists && adj_exists
}

fn contains_thai(text: &str) -> bool {
    text.chars().any(|ch| ('\u{0E00}'..='\u{0E7F}').contains(&ch))
}

fn assert_graph_referential_integrity(graph: &HippoDualGraph) {
    let phrase_ids: HashSet<&str> = graph.phrases.iter().map(|p| p.id.as_str()).collect();
    let passage_ids: HashSet<&str> = graph.passages.iter().map(|p| p.id.as_str()).collect();

    assert_eq!(graph.stats.phrase_count, graph.phrases.len());
    assert_eq!(graph.stats.passage_count, graph.passages.len());
    assert_eq!(graph.stats.triple_count, graph.triples.len());
    assert_eq!(graph.stats.synonym_edge_count, graph.synonym_edges.len());
    assert_eq!(
        graph.stats.containment_edge_count,
        graph.containment_edges.len()
    );

    for edge in &graph.containment_edges {
        assert!(
            phrase_ids.contains(edge.phrase_id.as_str()),
            "dangling containment phrase_id: {}",
            edge.phrase_id
        );
        assert!(
            passage_ids.contains(edge.passage_id.as_str()),
            "dangling containment passage_id: {}",
            edge.passage_id
        );
    }

    for triple in &graph.triples {
        assert!(
            phrase_ids.contains(triple.subject_id.as_str()),
            "dangling triple subject_id: {}",
            triple.subject_id
        );
        assert!(
            phrase_ids.contains(triple.object_id.as_str()),
            "dangling triple object_id: {}",
            triple.object_id
        );
        assert!(
            passage_ids.contains(triple.passage_id.as_str()),
            "dangling triple passage_id: {}",
            triple.passage_id
        );
    }

    for syn in &graph.synonym_edges {
        assert!(
            phrase_ids.contains(syn.phrase_a.as_str()),
            "dangling synonym phrase_a: {}",
            syn.phrase_a
        );
        assert!(
            phrase_ids.contains(syn.phrase_b.as_str()),
            "dangling synonym phrase_b: {}",
            syn.phrase_b
        );
        assert_ne!(syn.phrase_a, syn.phrase_b, "self-loop synonym edge");
    }

    for (node_id, entries) in &graph.adjacency.neighbors {
        assert!(
            phrase_ids.contains(node_id.as_str()) || passage_ids.contains(node_id.as_str()),
            "dangling adjacency source node: {node_id}"
        );
        for entry in entries {
            assert!(
                phrase_ids.contains(entry.target_id.as_str())
                    || passage_ids.contains(entry.target_id.as_str()),
                "dangling adjacency target node: {}",
                entry.target_id
            );
        }
    }
}

#[test]
fn e2e_hippo_dual_graph_bilingual_phrase_passage_triples_and_synonymy() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    write_note(
        &vault_dir.path().join("backend_migration.md"),
        "# Backend Storage and Migration\n\n\
         The core backend service uses [[PostgreSQL]] as its primary relational database.\n\
         In Q4, [[FastAPI]] migrated to [[Axum]] for lower latency and predictable memory usage.\n\
         The read replica runs [[Postgres]] with automatic failover.\n",
    );
    write_note(
        &vault_dir.path().join("hippo_retrieval.md"),
        "# Hippocampal Retrieval Engine\n\n\
         [[PanyaForge]] uses [[Personalized PageRank]] (PPR) for multi-hop associative recall.\n\
         [[PPR]] propagates activation across phrase and passage nodes to rank evidence.\n\
         The query planner reads from the [[database]] layer for persisted graph snapshots.\n",
    );
    write_note(
        &vault_dir.path().join("thai_architecture.md"),
        "# สถาปัตยกรรมระบบฐานข้อมูล\n\n\
         ระบบค้นหา ใช้ [[ฐานข้อมูล]] สำหรับจัดเก็บเอกสารและดัชนีความรู้\n\
         [[Axum]] เชื่อมต่อกับ [[ฐานข้อมูล]] [[PostgreSQL]] เพื่อรองรับงานค้นคืนแบบสองภาษา\n\
         ทีมวิศวกรรมย้ายจาก [[FastAPI]] ไปยัง [[Axum]] และใช้ [[Personalized PageRank]] ในการค้นคืน\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");

    let built = build_and_save_hippo_dual_graph(&paths)
        .expect("build and save bilingual hippo dual graph");
    assert_eq!(built.version, HIPPO_DUAL_GRAPH_VERSION);
    assert!(
        built.passages.len() >= 3,
        "expected at least 3 passage nodes, got {}",
        built.passages.len()
    );
    assert!(!built.phrases.is_empty(), "expected extracted phrase nodes");
    assert!(
        !built.containment_edges.is_empty(),
        "expected bipartite phrase-passage containment edges"
    );
    assert_graph_referential_integrity(&built);

    // Verify required English and Thai phrase nodes exist with valid IDF and containment links.
    for required in [
        "PostgreSQL",
        "Postgres",
        "ฐานข้อมูล",
        "database",
        "Personalized PageRank",
        "PPR",
        "FastAPI",
        "Axum",
    ] {
        let phrase = find_phrase(&built, required)
            .unwrap_or_else(|| panic!("expected phrase node for '{required}'"));
        assert!(phrase.doc_freq >= 1, "phrase '{required}' doc_freq must be >= 1");
        assert!(phrase.idf_weight > 0.0, "phrase '{required}' idf_weight must be > 0");
        assert!(
            !phrase.passage_ids.is_empty(),
            "phrase '{required}' must link to at least one passage"
        );
        assert!(
            built
                .containment_edges
                .iter()
                .any(|edge| edge.phrase_id == phrase.id),
            "phrase '{required}' must have a containment edge"
        );
        assert_eq!(
            built.adjacency.node_kinds.get(&phrase.id),
            Some(&HippoNodeKind::Phrase)
        );
    }

    for passage in &built.passages {
        assert_eq!(
            built.adjacency.node_kinds.get(&passage.id),
            Some(&HippoNodeKind::Passage)
        );
    }

    // Verify EN + TH triples including the FastAPI -> Axum migration triple.
    assert!(!built.triples.is_empty(), "expected extracted EN+TH triples");
    assert!(
        built.triples.iter().any(|triple| {
            normalize_key(&triple.subject) == "fastapi"
                && normalize_key(&triple.object) == "axum"
        }),
        "expected triple linking FastAPI -> Axum, got: {:?}",
        built
            .triples
            .iter()
            .map(|t| (&t.subject, &t.predicate, &t.object))
            .collect::<Vec<_>>()
    );
    assert!(
        built
            .triples
            .iter()
            .any(|triple| !contains_thai(&triple.subject) && !contains_thai(&triple.object)),
        "expected at least one English triple"
    );
    assert!(
        built.triples.iter().any(|triple| {
            contains_thai(&triple.subject)
                || contains_thai(&triple.object)
                || contains_thai(&triple.predicate)
        }),
        "expected at least one Thai triple, got: {:?}",
        built
            .triples
            .iter()
            .map(|t| (&t.subject, &t.predicate, &t.object))
            .collect::<Vec<_>>()
    );

    // Verify char-ngram, bilingual EN<->TH, and acronym synonymy edges.
    assert!(
        has_synonym_pair(&built, "postgresql", "postgres"),
        "expected char-ngram/lexical synonymy edge between postgresql and postgres"
    );
    assert!(
        has_synonym_pair(&built, "ฐานข้อมูล", "database"),
        "expected bilingual synonymy edge between ฐานข้อมูล and database"
    );
    assert!(
        has_synonym_pair(&built, "ppr", "personalized pagerank"),
        "expected acronym synonymy edge between ppr and personalized pagerank"
    );

    // Verify persistence roundtrip is exact and rebuild is deterministic.
    let graph_file = hippo_dual_graph_path(&paths);
    assert!(graph_file.exists(), "hippo_dual_graph.json must be written");

    let loaded = load_hippo_dual_graph(&paths)
        .expect("load persisted hippo dual graph")
        .expect("persisted hippo dual graph must exist");
    assert_eq!(loaded, built, "persisted roundtrip must match built graph exactly");

    let rebuilt = build_and_save_hippo_dual_graph(&paths)
        .expect("rebuild hippo dual graph deterministically");
    assert_eq!(rebuilt.phrases, built.phrases);
    assert_eq!(rebuilt.passages, built.passages);
    assert_eq!(rebuilt.triples, built.triples);
    assert_eq!(rebuilt.synonym_edges, built.synonym_edges);
    assert_eq!(rebuilt.containment_edges, built.containment_edges);
    assert_eq!(rebuilt.adjacency, built.adjacency);
}

#[test]
fn e2e_hippo_dual_graph_incremental_patch_and_delete_eviction() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let keep_path = vault_dir.path().join("keep.md");
    let modify_path = vault_dir.path().join("modify.md");
    let delete_path = vault_dir.path().join("delete.md");

    write_note(
        &keep_path,
        "# Stable Core\n\n[[KeptSentinel]] coordinates [[SharedBus]] telemetry.\n",
    );
    write_note(
        &modify_path,
        "# Routing Service\n\n[[RouteGateway]] uses [[LegacyBroker]] over [[SharedBus]].\n",
    );
    write_note(
        &delete_path,
        "# Ephemeral Cache\n\n[[DoomedCache]] uses [[PhantomStorage]] for temporary buffers.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let initial = build_and_save_hippo_dual_graph(&paths)
        .expect("build initial hippo dual graph");
    assert_graph_referential_integrity(&initial);

    let initial_docs = load_documents(&paths).expect("load initial documents");
    assert_eq!(initial_docs.len(), 3);
    assert!(find_phrase(&initial, "keptsentinel").is_some());
    assert!(find_phrase(&initial, "legacybroker").is_some());
    assert!(find_phrase(&initial, "doomedcache").is_some());
    assert!(find_phrase(&initial, "phantomstorage").is_some());

    // Modify modify.md (replacing LegacyBroker with ModernStream) and delete delete.md.
    write_note(
        &modify_path,
        "# Routing Service\n\n[[RouteGateway]] uses [[ModernStream]] over [[SharedBus]].\n",
    );
    fs::remove_file(&delete_path).expect("delete ephemeral cache note");

    let delta = ingest_delta_paths(
        &paths,
        std::slice::from_ref(&modify_path),
        std::slice::from_ref(&delete_path),
        "default",
        true,
    )
    .expect("ingest delta for modified and deleted docs");
    assert_eq!(delta.changed_doc_ids.len(), 1);
    assert_eq!(delta.removed_doc_ids.len(), 1);

    let modified_id = delta.changed_doc_ids[0].clone();
    let deleted_id = delta.removed_doc_ids[0].clone();

    let patch_report = patch_hippo_dual_graph_for_docs(
        &paths,
        std::slice::from_ref(&modified_id),
        std::slice::from_ref(&deleted_id),
    )
    .expect("incrementally patch hippo dual graph");
    assert_eq!(patch_report.changed_doc_ids, vec![modified_id.clone()]);
    assert_eq!(patch_report.deleted_doc_ids, vec![deleted_id.clone()]);
    assert!(
        patch_report.passages_removed >= 2,
        "expected old modified + deleted passages to be removed"
    );
    assert!(
        patch_report.passages_added >= 1,
        "expected updated modified passage to be added"
    );

    let patched = load_hippo_dual_graph(&paths)
        .expect("load patched hippo dual graph")
        .expect("patched hippo dual graph must exist");
    assert_graph_referential_integrity(&patched);

    // Deleted doc passages, triples, and orphan phrases must be 100% evicted.
    assert!(
        patched.passages.iter().all(|p| p.doc_id != deleted_id),
        "deleted doc passages must be completely evicted"
    );
    assert!(
        patched.triples.iter().all(|t| t.doc_id != deleted_id),
        "deleted doc triples must be completely evicted"
    );
    assert!(
        find_phrase(&patched, "doomedcache").is_none(),
        "orphan phrase DoomedCache must be evicted"
    );
    assert!(
        find_phrase(&patched, "phantomstorage").is_none(),
        "orphan phrase PhantomStorage must be evicted"
    );

    // Modified doc's replaced phrase is evicted and new phrase is indexed.
    assert!(
        find_phrase(&patched, "legacybroker").is_none(),
        "replaced orphan phrase LegacyBroker must be evicted"
    );
    assert!(
        find_phrase(&patched, "modernstream").is_some(),
        "new phrase ModernStream must be present after patch"
    );
    assert!(
        patched.passages.iter().any(|p| p.doc_id == modified_id),
        "modified doc passage must exist after patch"
    );

    // Untouched doc passages and phrases remain intact.
    let kept_doc_id = initial_docs
        .iter()
        .find(|d| d.source_path.as_deref().is_some_and(|p| p.ends_with("keep.md")))
        .expect("find untouched keep.md doc")
        .id
        .clone();
    assert!(
        patched.passages.iter().any(|p| p.doc_id == kept_doc_id),
        "untouched doc passage must remain intact"
    );
    assert!(
        find_phrase(&patched, "keptsentinel").is_some(),
        "untouched phrase KeptSentinel must remain intact"
    );
    assert!(
        find_phrase(&patched, "sharedbus").is_some(),
        "shared phrase SharedBus must remain intact"
    );
}

#[test]
fn e2e_hippo_dual_graph_fail_closed_guest_scoping_and_zero_disk_writes() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let alpha_dir = tempdir().expect("create isolated alpha vault dir");
    let beta_dir = tempdir().expect("create isolated beta vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    write_note(
        &alpha_dir.path().join("alpha_service.md"),
        "# Alpha Gateway\n\n\
         [[AlphaGateway]] uses [[PostgreSQL]] and [[SharedRouter]] for alpha workloads.\n",
    );
    write_note(
        &beta_dir.path().join("beta_vault.md"),
        "# Beta Secret Vault\n\n\
         [[BetaVault]] uses [[Postgres]] and [[BetaOnlyCipher]] for confidential beta data.\n",
    );

    ingest_dir(&paths, alpha_dir.path(), "alpha");
    ingest_dir(&paths, beta_dir.path(), "beta");

    let hippo_file = hippo_dual_graph_path(&paths);
    let kg_file = paths.graph.join("graph.json");
    assert!(!hippo_file.exists(), "precondition: hippo_dual_graph.json absent");
    assert!(!kg_file.exists(), "precondition: graph.json absent");

    let alpha_scope = vec!["alpha".to_string()];
    let scoped = load_or_build_hippo_dual_graph_scoped(&paths, Some(&alpha_scope))
        .expect("build scoped alpha hippo dual graph in memory");
    assert_graph_referential_integrity(&scoped);

    // Zero "beta" passages, phrases, triples, synonym links, or namespaces may leak.
    assert!(!scoped.passages.is_empty(), "alpha scope must include alpha passages");
    assert!(
        scoped.passages.iter().all(|p| p.namespace == "alpha"),
        "all scoped passages must belong strictly to namespace alpha"
    );
    assert!(
        scoped
            .passages
            .iter()
            .all(|p| !p.preview.contains("BetaVault") && !p.preview.contains("BetaOnlyCipher")),
        "beta passage text must never leak into alpha scope"
    );
    assert!(
        scoped
            .phrases
            .iter()
            .all(|p| !p.namespaces.is_empty() && p.namespaces.iter().all(|ns| ns == "alpha")),
        "all scoped phrase namespaces must be strictly alpha"
    );
    assert!(find_phrase(&scoped, "alphagateway").is_some());
    assert!(find_phrase(&scoped, "betavault").is_none());
    assert!(find_phrase(&scoped, "betaonlycipher").is_none());
    assert!(
        find_phrase(&scoped, "postgres").is_none(),
        "beta-only synonym phrase Postgres must not leak into alpha scope"
    );
    assert!(
        scoped.triples.iter().all(|t| t.namespace == "alpha"),
        "all scoped triples must belong strictly to namespace alpha"
    );
    assert!(
        !scoped.stats.namespaces.iter().any(|ns| ns == "beta"),
        "beta namespace must not appear in scoped stats"
    );

    // Empty guest scope Some(&[]) must fail closed with Err.
    let empty_scope: [String; 0] = [];
    let denied = load_or_build_hippo_dual_graph_scoped(&paths, Some(&empty_scope));
    assert!(
        denied.is_err(),
        "empty guest scope Some(&[]) must fail closed with Err"
    );

    // Scoped guest reads must cause ZERO disk writes for both hippo_dual_graph.json and graph.json.
    assert!(
        !hippo_file.exists(),
        "scoped guest read must not write hippo_dual_graph.json to disk"
    );
    assert!(
        !kg_file.exists(),
        "scoped guest read must not write graph.json to disk"
    );
}

#[test]
fn e2e_hippo_dual_graph_exclude_deep_purge() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated temp vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let public_dir = vault_dir.path().join("public");
    let secret_dir = vault_dir.path().join("confidential");
    let public_note = public_dir.join("architecture.md");
    let secret_note = secret_dir.join("roadmap.md");

    write_note(
        &public_note,
        "# Public Architecture\n\n[[PublicService]] uses [[PublicDatabase]] for open analytics.\n",
    );
    write_note(
        &secret_note,
        "# Confidential Roadmap\n\n[[ClassifiedPhoenix]] uses [[RestrictedVault]] for internal audits.\n",
    );

    ingest_dir(&paths, vault_dir.path(), "default");
    let before = build_and_save_hippo_dual_graph(&paths)
        .expect("build hippo dual graph before exclude purge");
    assert_graph_referential_integrity(&before);
    assert!(find_phrase(&before, "publicservice").is_some());
    assert!(find_phrase(&before, "classifiedphoenix").is_some());
    assert!(find_phrase(&before, "restrictedvault").is_some());

    add_excluded_folder(&paths, &secret_dir).expect("add confidential folder to exclude list");
    let purge_report = purge_excluded_everywhere(&paths, &secret_dir)
        .expect("deep purge excluded folder across all brain and graph artifacts");
    assert!(is_path_excluded(&paths, &secret_note));
    assert_eq!(purge_report.docs_removed, 1);
    assert!(purge_report.chunks_removed >= 1);

    let after = load_hippo_dual_graph(&paths)
        .expect("load hippo dual graph after deep purge")
        .expect("hippo_dual_graph.json should persist remaining public doc");
    assert_graph_referential_integrity(&after);

    // Excluded folder's passages, phrases, and triples must be completely purged.
    assert!(
        after.passages.iter().all(|p| {
            !p.source_path
                .as_deref()
                .is_some_and(|sp| sp.contains("confidential") || sp.ends_with("roadmap.md"))
                && !p.preview.contains("ClassifiedPhoenix")
                && !p.preview.contains("RestrictedVault")
        }),
        "excluded folder passages must be purged from hippo_dual_graph.json"
    );
    assert!(
        find_phrase(&after, "classifiedphoenix").is_none(),
        "excluded phrase ClassifiedPhoenix must be purged"
    );
    assert!(
        find_phrase(&after, "restrictedvault").is_none(),
        "excluded phrase RestrictedVault must be purged"
    );

    // Public document remains intact.
    assert!(
        after.passages.iter().any(|p| {
            p.source_path
                .as_deref()
                .is_some_and(|sp| sp.ends_with("architecture.md"))
        }),
        "public doc passage must survive deep exclude purge"
    );
    assert!(
        find_phrase(&after, "publicservice").is_some(),
        "public phrase PublicService must survive deep exclude purge"
    );
    assert!(
        find_phrase(&after, "publicdatabase").is_some(),
        "public phrase PublicDatabase must survive deep exclude purge"
    );

    // Raw serialized JSON on disk must contain zero trace of excluded phrases.
    let raw_json = fs::read_to_string(hippo_dual_graph_path(&paths))
        .expect("read persisted hippo_dual_graph.json after purge");
    let raw_lower = raw_json.to_lowercase();
    assert!(
        !raw_lower.contains("classifiedphoenix"),
        "raw hippo_dual_graph.json must not retain ClassifiedPhoenix"
    );
    assert!(
        !raw_lower.contains("restrictedvault"),
        "raw hippo_dual_graph.json must not retain RestrictedVault"
    );
}

#[test]
fn e2e_phase49_dual_graph_supernodes_and_ca3_overlay_bit_identical_determinism() {
    let store_a = tempdir().expect("create isolated temp store A");
    let store_b = tempdir().expect("create isolated temp store B");
    let vault_dir = tempdir().expect("create isolated shared temp vault dir");

    let paths_a = StorePaths::from_root(store_a.path().to_path_buf());
    let paths_b = StorePaths::from_root(store_b.path().to_path_buf());
    paths_a.ensure_dirs().expect("ensure store A directories");
    paths_b.ensure_dirs().expect("ensure store B directories");

    let notes: [(&str, &str); 5] = [
        (
            "alpha_ingestion.md",
            "---\ndate: 2026-01-15\n---\n\
             # Alpha Pipeline Ingestion\n\n\
             [[AlphaPipeline]] uses [[KafkaBroker]]. [[AlphaPipeline]] uses [[StreamMetrics]]. \
             [[AlphaPipeline]] connects through [[SharedRouter]] for production service architecture telemetry.\n",
        ),
        (
            "alpha_backpressure.md",
            "---\ndate: 2026-01-15\n---\n\
             # Alpha Pipeline Backpressure\n\n\
             [[AlphaPipeline]] uses [[KafkaBroker]]. [[AlphaPipeline]] uses [[StreamMetrics]]. \
             [[AlphaPipeline]] balances [[SharedRouter]] queues for production service architecture telemetry.\n",
        ),
        (
            "alpha_checkpointing.md",
            "---\ndate: 2026-01-15\n---\n\
             # Alpha Pipeline Checkpointing\n\n\
             [[AlphaPipeline]] uses [[KafkaBroker]]. [[AlphaPipeline]] uses [[StreamMetrics]]. \
             [[AlphaPipeline]] snapshots [[SharedRouter]] offsets for production service architecture telemetry.\n",
        ),
        (
            "edge_gateway.md",
            "---\ndate: 2026-01-15\n---\n\
             # Edge Gateway Ingress\n\n\
             [[EdgeGateway]] uses [[RateLimiter]].\n\
             [[EdgeGateway]] uses [[RedisCluster]].\n\
             EdgeGateway manages perimeter ingress burst routing.\n",
        ),
        (
            "quota_enforcer.md",
            "---\ndate: 2026-01-15\n---\n\
             # Quota Enforcer Policy\n\n\
             [[QuotaEnforcer]] depends on [[RateLimiter]].\n\
             [[QuotaEnforcer]] depends on [[RedisCluster]].\n\
             QuotaEnforcer enforces strict per-tenant quota limits across regional shards.\n",
        ),
    ];

    let supernode_cfg = SupernodeConfig::default();
    let completion_cfg = PatternCompletionConfig::default();

    // Build A: create files in forward order and build dual-graph + overlay in temp store A.
    for &(filename, content) in &notes {
        write_note(&vault_dir.path().join(filename), content);
    }
    ingest_dir(&paths_a, vault_dir.path(), "default");
    let graph_a =
        build_and_save_hippo_dual_graph(&paths_a).expect("build hippo dual graph in store A");
    assert_graph_referential_integrity(&graph_a);
    let (augmented_a, mut overlay_a) =
        attach_multiresolution_overlay(&graph_a, &supernode_cfg, &completion_cfg);

    // Clear vault and recreate the exact same files in reversed creation order for temp store B.
    for &(filename, _) in &notes {
        fs::remove_file(vault_dir.path().join(filename))
            .expect("remove test note before reversed recreation");
    }
    for &(filename, content) in notes.iter().rev() {
        write_note(&vault_dir.path().join(filename), content);
    }
    ingest_dir(&paths_b, vault_dir.path(), "default");
    let graph_b =
        build_and_save_hippo_dual_graph(&paths_b).expect("build hippo dual graph in store B");
    assert_graph_referential_integrity(&graph_b);
    let (augmented_b, mut overlay_b) =
        attach_multiresolution_overlay(&graph_b, &supernode_cfg, &completion_cfg);

    assert!(
        !overlay_a.supernodes.is_empty(),
        "expected at least one community supernode in overlay"
    );
    assert!(
        !overlay_a.latent_bridges.is_empty(),
        "expected at least one CA3 latent bridge in overlay"
    );
    assert!(
        overlay_a.supernode_edges_added > 0,
        "expected injected community supernode edges"
    );
    assert!(
        overlay_a.latent_bridge_edges_added > 0,
        "expected injected CA3 latent bridge edges"
    );

    // Normalize wall-clock timing before asserting bit-identical JSON serialization.
    overlay_a.elapsed_ms = 0;
    overlay_b.elapsed_ms = 0;

    assert_eq!(
        serde_json::to_string(&overlay_a).expect("serialize overlay_a"),
        serde_json::to_string(&overlay_b).expect("serialize overlay_b"),
        "MultiResolutionOverlay JSON must be bit-identical across independent stores with reversed file creation order"
    );
    assert_eq!(
        augmented_a.adjacency, augmented_b.adjacency,
        "augmented HippoDualGraph adjacency must be bit-identical across independent stores"
    );
}
