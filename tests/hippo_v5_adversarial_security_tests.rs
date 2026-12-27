use chrono::Utc;
use panyaforge::brain::ingest::ingest_brain;
use panyaforge::brain::memory::remember;
use panyaforge::brain::types::{BrainIngestConfig, MemoryKind, RememberRequest};
use panyaforge::config::StorePaths;
use panyaforge::graphrag::code_impact::{
    save_code_impact, CodeEdge, CodeImpactIndex, CodeLanguage, CodeSymbol,
};
use panyaforge::graphrag::graph::graph_file_path;
use panyaforge::graphrag::hippo::{
    apply_plasticity_signals, build_community_supernodes, build_hippo_adjacency,
    compute_dual_graph_stats, get_plasticity_stats_scoped, hippo_dual_graph_path,
    predict_links_for_phrase, predict_links_scoped, query_hippo_conductance_scoped,
    query_hippo_multiresolution_scoped, query_hippo_scoped, save_hippo_dual_graph,
    save_synaptic_store, train_plasticity_from_store, ConductanceQueryRequest,
    HippoContainmentEdge, HippoDualGraph, HippoDualGraphStats, HippoPassageNode, HippoPhraseNode,
    HippoQueryRequest, HippoTriple, LinkPredictionQueryRequest, PatternCompletionConfig,
    PlasticityConfig, PlasticityDirection, PlasticitySignal, PlasticityTrainRequest,
    SupernodeConfig, SynapticWeightStore, HIPPO_DUAL_GRAPH_VERSION, MAX_HIPPO_QUERY_BYTES,
};
use panyaforge::rag::{
    predict_next_context_scoped, query_wave2_hippo_scoped, ProspectiveContextRequest,
    Wave2PprConfig, Wave2PprRequest,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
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

fn contains_ci(haystack: &str, needle: &str) -> bool {
    haystack
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

fn snapshot_store_files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out);
            } else if path.is_file() {
                let rel = path
                    .strip_prefix(base)
                    .expect("strip snapshot base prefix")
                    .to_path_buf();
                let bytes = fs::read(&path).expect("read file for zero-write snapshot");
                out.insert(rel, bytes);
            }
        }
    }

    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn assert_no_secrets(label: &str, text: &str, secrets: &[&str]) {
    for secret in secrets {
        assert!(
            !text.contains(secret),
            "raw secret leaked in {label}: {text}"
        );
    }
}

#[test]
fn adversarial_bidi_zwsp_nul_oversized_inputs_rejected_fail_closed() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("seed_vault.md"),
        "# NagaVault Operations\n\n\
         [[NagaVault]] delegates signing requests to [[SigningService]] with audit logs.\n",
    );
    ingest_dir(&paths, vault_dir.path(), "default");

    let oversized_query = "q".repeat(MAX_HIPPO_QUERY_BYTES + 1);
    let oversized_short = "x".repeat(513);
    let oversized_as_of = "9".repeat(65);
    let bad_namespaces = [
        "../etc",
        "a/b",
        "a\\b",
        "ns\0nul",
        "ns\x07ctrl",
        oversized_short.as_str(),
    ];
    let bad_as_of_values = [
        "not-a-date",
        "2026-13-40",
        "2026-01-01\0",
        "2026-01-01\x07",
        oversized_as_of.as_str(),
    ];

    // 1. HippoQueryRequest: NUL, oversized query, traversal/control/BiDi/ZWSP namespaces.
    for bad_query in ["NagaVault\0injected", oversized_query.as_str()] {
        let req = HippoQueryRequest {
            query: bad_query.to_string(),
            ..HippoQueryRequest::default()
        };
        assert!(req.sanitized().is_err(), "HippoQueryRequest must reject bad query");
        assert!(
            query_hippo_scoped(&paths, &req, None).is_err(),
            "query_hippo_scoped must fail closed on bad query"
        );
    }
    for bad_ns in bad_namespaces
        .iter()
        .copied()
        .chain(["default\u{202E}evil", "default\u{200B}evil"])
    {
        let req = HippoQueryRequest {
            query: "NagaVault".to_string(),
            namespace: Some(bad_ns.to_string()),
            ..HippoQueryRequest::default()
        };
        assert!(
            query_hippo_scoped(&paths, &req, None).is_err(),
            "query_hippo_scoped must reject namespace {bad_ns:?}"
        );
    }

    // 2. ConductanceQueryRequest: NUL, oversized query, bad namespaces, malformed as_of.
    for bad_query in ["NagaVault\0injected", oversized_query.as_str()] {
        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: bad_query.to_string(),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        assert!(req.sanitized().is_err());
        assert!(query_hippo_conductance_scoped(&paths, &req, None).is_err());
    }
    for bad_ns in bad_namespaces {
        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "NagaVault".to_string(),
                namespace: Some(bad_ns.to_string()),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        assert!(
            query_hippo_conductance_scoped(&paths, &req, None).is_err(),
            "query_hippo_conductance_scoped must reject namespace {bad_ns:?}"
        );
    }
    for bad_as_of in bad_as_of_values {
        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "NagaVault".to_string(),
                ..HippoQueryRequest::default()
            },
            as_of: Some(bad_as_of.to_string()),
            ..ConductanceQueryRequest::default()
        };
        assert!(
            query_hippo_conductance_scoped(&paths, &req, None).is_err(),
            "query_hippo_conductance_scoped must reject malformed as_of {bad_as_of:?}"
        );
    }

    // 3. LinkPredictionQueryRequest: NUL, C0 control, oversized (>512B) target & bad namespaces.
    for bad_target in ["Naga\0Vault", "Naga\x07Vault", oversized_short.as_str()] {
        let req = LinkPredictionQueryRequest {
            target: Some(bad_target.to_string()),
            ..LinkPredictionQueryRequest::default()
        };
        assert!(req.sanitized().is_err());
        assert!(predict_links_scoped(&paths, &req, None).is_err());
    }
    for bad_ns in bad_namespaces {
        let req = LinkPredictionQueryRequest {
            target: Some("NagaVault".to_string()),
            namespace: Some(bad_ns.to_string()),
            ..LinkPredictionQueryRequest::default()
        };
        assert!(
            predict_links_scoped(&paths, &req, None).is_err(),
            "predict_links_scoped must reject namespace {bad_ns:?}"
        );
    }

    // 4. PlasticityTrainRequest: traversal/control/NUL/oversized namespace & malformed signals.
    for bad_ns in bad_namespaces {
        let req = PlasticityTrainRequest {
            namespace: Some(bad_ns.to_string()),
            decay_only: true,
            ..PlasticityTrainRequest::default()
        };
        assert!(
            req.sanitized().is_err(),
            "PlasticityTrainRequest::sanitized must reject namespace {bad_ns:?}"
        );
        assert!(
            train_plasticity_from_store(&paths, &req).is_err(),
            "train_plasticity_from_store must fail closed on namespace {bad_ns:?}"
        );
    }
    for bad_signal in [
        PlasticitySignal {
            src_id: "phrase:bad\0id".to_string(),
            dst_id: "passage:c1".to_string(),
            direction: PlasticityDirection::Ltp,
            strength: 0.5,
            namespace: "default".to_string(),
            reason: "manual".to_string(),
        },
        PlasticitySignal {
            src_id: "phrase:a".to_string(),
            dst_id: "passage:c1".to_string(),
            direction: PlasticityDirection::Ltd,
            strength: 0.5,
            namespace: "default".to_string(),
            reason: "bad\x07ctrl".to_string(),
        },
        PlasticitySignal {
            src_id: "phrase:a".to_string(),
            dst_id: "passage:c1".to_string(),
            direction: PlasticityDirection::Ltp,
            strength: 0.5,
            namespace: "default".to_string(),
            reason: oversized_short.clone(),
        },
    ] {
        let req = PlasticityTrainRequest {
            signals: vec![bad_signal],
            ..PlasticityTrainRequest::default()
        };
        assert!(req.sanitized().is_err());
        assert!(train_plasticity_from_store(&paths, &req).is_err());
    }

    // 5. Wave2PprRequest: NUL, oversized query, bad namespaces, malformed as_of.
    for bad_query in ["NagaVault\0injected", oversized_query.as_str()] {
        let req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: bad_query.to_string(),
                    ..HippoQueryRequest::default()
                },
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        };
        assert!(req.sanitized().is_err());
        assert!(query_wave2_hippo_scoped(&paths, &req, None).is_err());
    }
    for bad_ns in bad_namespaces {
        let req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "NagaVault".to_string(),
                    namespace: Some(bad_ns.to_string()),
                    ..HippoQueryRequest::default()
                },
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        };
        assert!(
            query_wave2_hippo_scoped(&paths, &req, None).is_err(),
            "query_wave2_hippo_scoped must reject namespace {bad_ns:?}"
        );
    }
    for bad_as_of in bad_as_of_values {
        let req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "NagaVault".to_string(),
                    ..HippoQueryRequest::default()
                },
                as_of: Some(bad_as_of.to_string()),
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        };
        assert!(
            query_wave2_hippo_scoped(&paths, &req, None).is_err(),
            "query_wave2_hippo_scoped must reject malformed as_of {bad_as_of:?}"
        );
    }

    // 6. ProspectiveContextRequest: NUL, C0 control, oversized query/active_file, bad namespace/as_of.
    for bad_query in ["Naga\0Vault", "Naga\x07Vault", oversized_query.as_str()] {
        let req = ProspectiveContextRequest {
            query: bad_query.to_string(),
            ..ProspectiveContextRequest::default()
        };
        assert!(req.sanitized().is_err());
        assert!(predict_next_context_scoped(&paths, &req, None).is_err());
    }
    for bad_file in ["src/a\0b.rs", "src/a\x07b.rs", oversized_short.as_str()] {
        let req = ProspectiveContextRequest {
            query: "NagaVault".to_string(),
            active_file: Some(bad_file.to_string()),
            ..ProspectiveContextRequest::default()
        };
        assert!(req.sanitized().is_err());
        assert!(predict_next_context_scoped(&paths, &req, None).is_err());
    }
    for bad_ns in bad_namespaces {
        let req = ProspectiveContextRequest {
            query: "NagaVault".to_string(),
            namespace: Some(bad_ns.to_string()),
            ..ProspectiveContextRequest::default()
        };
        assert!(req.sanitized().is_err());
        assert!(predict_next_context_scoped(&paths, &req, None).is_err());
    }
    for bad_as_of in bad_as_of_values {
        let req = ProspectiveContextRequest {
            query: "NagaVault".to_string(),
            as_of: Some(bad_as_of.to_string()),
            ..ProspectiveContextRequest::default()
        };
        assert!(req.sanitized().is_err());
        assert!(predict_next_context_scoped(&paths, &req, None).is_err());
    }

    // BiDi override (\u{202E}) + ZWSP (\u{200B}) inside queries: zero panics & safe handling.
    let bidi_zwsp_query = "Naga\u{200B}Vault \u{202E}SigningService\u{202C}";
    let hippo_bidi = query_hippo_scoped(
        &paths,
        &HippoQueryRequest {
            query: bidi_zwsp_query.to_string(),
            ..HippoQueryRequest::default()
        },
        None,
    )
    .expect("HippoQueryRequest must handle BiDi + ZWSP without panic");
    assert!(hippo_bidi.ppr_entropy.is_finite());

    let cond_bidi = query_hippo_conductance_scoped(
        &paths,
        &ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: bidi_zwsp_query.to_string(),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        },
        None,
    )
    .expect("ConductanceQueryRequest must handle BiDi + ZWSP without panic");
    assert!(cond_bidi.intent_confidence.is_finite());

    let link_bidi = predict_links_scoped(
        &paths,
        &LinkPredictionQueryRequest {
            target: Some(bidi_zwsp_query.to_string()),
            ..LinkPredictionQueryRequest::default()
        },
        None,
    )
    .expect("LinkPredictionQueryRequest must handle BiDi + ZWSP without panic");
    assert!(!link_bidi.trace_en.is_empty());

    let wave2_bidi = query_wave2_hippo_scoped(
        &paths,
        &Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: bidi_zwsp_query.to_string(),
                    ..HippoQueryRequest::default()
                },
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        },
        None,
    )
    .expect("Wave2PprRequest must handle BiDi + ZWSP without panic");
    assert!(!wave2_bidi.trace_en.is_empty());

    let prosp_bidi = predict_next_context_scoped(
        &paths,
        &ProspectiveContextRequest {
            query: bidi_zwsp_query.to_string(),
            ..ProspectiveContextRequest::default()
        },
        None,
    )
    .expect("ProspectiveContextRequest must handle BiDi + ZWSP without panic");
    assert!(!prosp_bidi.anticipatory_brief_en.is_empty());
}

#[cfg(unix)]
#[test]
fn adversarial_unix_symlink_rejection_for_dual_graph_and_synaptic_weights() {
    use panyaforge::graphrag::hippo::{
        load_hippo_dual_graph, load_synaptic_store, reset_synaptic_store, synaptic_weights_path,
    };
    use std::os::unix::fs::symlink;

    // Case A: Symlinked file paths at graph/hippo_dual_graph.json and graph/synaptic_weights.json.
    let dir_a = tempdir().expect("create isolated temp dir for file symlinks");
    let paths_a = StorePaths::from_root(dir_a.path().join("store"));
    fs::create_dir_all(&paths_a.graph).expect("create real graph dir");

    let decoy_dual = dir_a.path().join("decoy_dual.json");
    let decoy_syn = dir_a.path().join("decoy_synaptic.json");
    fs::write(&decoy_dual, b"SENTINEL_DUAL").expect("write decoy dual file");
    fs::write(&decoy_syn, b"SENTINEL_SYNAPTIC").expect("write decoy synaptic file");

    symlink(&decoy_dual, hippo_dual_graph_path(&paths_a)).expect("symlink hippo_dual_graph.json");
    symlink(&decoy_syn, synaptic_weights_path(&paths_a)).expect("symlink synaptic_weights.json");

    assert!(
        load_hippo_dual_graph(&paths_a).is_err(),
        "load_hippo_dual_graph must reject symlink target"
    );
    assert!(
        save_hippo_dual_graph(&paths_a, &HippoDualGraph::default()).is_err(),
        "save_hippo_dual_graph must reject symlink target"
    );
    assert!(
        load_synaptic_store(&paths_a).is_err(),
        "load_synaptic_store must reject symlink target"
    );
    assert!(
        save_synaptic_store(&paths_a, &SynapticWeightStore::default()).is_err(),
        "save_synaptic_store must reject symlink target"
    );
    assert!(
        reset_synaptic_store(&paths_a, None).is_err(),
        "reset_synaptic_store(None) must reject symlink target"
    );
    assert!(
        reset_synaptic_store(&paths_a, Some("default")).is_err(),
        "reset_synaptic_store(Some) must reject symlink target"
    );

    assert_eq!(
        fs::read(&decoy_dual).expect("decoy dual file still readable"),
        b"SENTINEL_DUAL",
        "symlink target for dual graph must never be modified"
    );
    assert_eq!(
        fs::read(&decoy_syn).expect("decoy synaptic file still readable"),
        b"SENTINEL_SYNAPTIC",
        "symlink target for synaptic store must never be modified or deleted"
    );

    // Case B: Symlinked paths.graph directory pointing to an external real directory.
    let dir_b = tempdir().expect("create isolated temp dir for dir symlink");
    let real_external_dir = dir_b.path().join("external_graph_dir");
    fs::create_dir_all(&real_external_dir).expect("create external graph dir");
    let external_dual = real_external_dir.join("hippo_dual_graph.json");
    let sentinel_dual = HippoDualGraph {
        built_at: "SENTINEL_DIR_DUAL".to_string(),
        ..HippoDualGraph::default()
    };
    let sentinel_dual_bytes =
        serde_json::to_vec(&sentinel_dual).expect("serialize sentinel dual graph");
    fs::write(&external_dual, &sentinel_dual_bytes).expect("write external dual graph sentinel");
    let external_syn = real_external_dir.join("synaptic_weights.json");
    fs::write(&external_syn, b"SENTINEL_DIR_SYN").expect("write external synaptic sentinel");

    let store_b_root = dir_b.path().join("store_b");
    fs::create_dir_all(&store_b_root).expect("create store_b root");
    let paths_b = StorePaths::from_root(store_b_root);
    symlink(&real_external_dir, &paths_b.graph).expect("symlink paths.graph dir");

    assert!(
        load_hippo_dual_graph(&paths_b).is_err(),
        "load_hippo_dual_graph must reject symlinked paths.graph dir"
    );
    assert!(
        save_hippo_dual_graph(&paths_b, &HippoDualGraph::default()).is_err(),
        "save_hippo_dual_graph must reject symlinked paths.graph dir"
    );
    assert!(
        load_synaptic_store(&paths_b).is_err(),
        "load_synaptic_store must reject symlinked paths.graph dir"
    );
    assert!(
        save_synaptic_store(&paths_b, &SynapticWeightStore::default()).is_err(),
        "save_synaptic_store must reject symlinked paths.graph dir"
    );
    assert!(
        reset_synaptic_store(&paths_b, None).is_err(),
        "reset_synaptic_store(None) must reject symlinked paths.graph dir"
    );
    assert!(
        reset_synaptic_store(&paths_b, Some("default")).is_err(),
        "reset_synaptic_store(Some) must reject symlinked paths.graph dir"
    );
    assert_eq!(
        fs::read(&external_dual).expect("external dual graph sentinel still readable"),
        sentinel_dual_bytes,
        "dual graph sentinel inside symlinked graph dir must remain untouched"
    );
    assert_eq!(
        fs::read(&external_syn).expect("external synaptic sentinel still readable"),
        b"SENTINEL_DIR_SYN",
        "files inside symlinked graph dir must remain untouched"
    );
}

#[test]
fn adversarial_secret_redaction_across_all_v5_traces_and_briefs() {
    let synthetic_stripe = concat!("sk_", "live_", "0123456789abcdef98765432");
    let synthetic_gh = concat!("ghp_", "abcdefghijklmnopqrstuvwxyz1234567890");
    let secrets = [synthetic_stripe, synthetic_gh];

    let store_dir = tempdir().expect("create isolated temp store dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    // Construct a dual-graph containing unredacted synthetic secrets in phrases, titles, and previews
    // to verify defense-in-depth redaction across every v5 trace, witness, supernode, and brief.
    let mut phrases = vec![
        HippoPhraseNode {
            id: "phrase:alpha_endpoint".to_string(),
            surface: "AlphaEndpoint".to_string(),
            canonical: "alphaendpoint".to_string(),
            aliases: Vec::new(),
            entity_type: "service".to_string(),
            doc_freq: 1,
            idf_weight: 2.0,
            namespaces: vec!["default".to_string()],
            passage_ids: vec!["passage:c1".to_string()],
            degree: 0,
        },
        HippoPhraseNode {
            id: "phrase:omega_endpoint".to_string(),
            surface: "OmegaEndpoint".to_string(),
            canonical: "omegaendpoint".to_string(),
            aliases: Vec::new(),
            entity_type: "service".to_string(),
            doc_freq: 1,
            idf_weight: 2.0,
            namespaces: vec!["default".to_string()],
            passage_ids: vec!["passage:c2".to_string()],
            degree: 0,
        },
        HippoPhraseNode {
            id: "phrase:vault_gateway".to_string(),
            surface: format!("VaultGateway {synthetic_stripe}"),
            canonical: "vaultgateway".to_string(),
            aliases: Vec::new(),
            entity_type: "service".to_string(),
            doc_freq: 2,
            idf_weight: 1.5,
            namespaces: vec!["default".to_string()],
            passage_ids: vec!["passage:c1".to_string(), "passage:c2".to_string()],
            degree: 0,
        },
        HippoPhraseNode {
            id: "phrase:token_bridge".to_string(),
            surface: format!("TokenBridge {synthetic_gh}"),
            canonical: "tokenbridge".to_string(),
            aliases: Vec::new(),
            entity_type: "service".to_string(),
            doc_freq: 2,
            idf_weight: 1.5,
            namespaces: vec!["default".to_string()],
            passage_ids: vec!["passage:c1".to_string(), "passage:c2".to_string()],
            degree: 0,
        },
    ];

    let passages = vec![
        HippoPassageNode {
            id: "passage:c1".to_string(),
            chunk_id: "c1".to_string(),
            doc_id: "d1".to_string(),
            doc_title: format!("Alpha Ops {synthetic_stripe}"),
            source_path: Some("docs/alpha_ops.md".to_string()),
            namespace: "default".to_string(),
            preview: format!(
                "AlphaEndpoint routes via VaultGateway {synthetic_stripe} and TokenBridge {synthetic_gh}."
            ),
            tokens: vec![
                "alphaendpoint".to_string(),
                "vaultgateway".to_string(),
                "tokenbridge".to_string(),
                "gateway".to_string(),
                "routing".to_string(),
            ],
            token_count: 14,
            timestamp: Some("2026-12-20T00:00:00Z".to_string()),
            phrase_ids: vec![
                "phrase:alpha_endpoint".to_string(),
                "phrase:vault_gateway".to_string(),
                "phrase:token_bridge".to_string(),
            ],
            is_superseded: false,
        },
        HippoPassageNode {
            id: "passage:c2".to_string(),
            chunk_id: "c2".to_string(),
            doc_id: "d2".to_string(),
            doc_title: format!("Omega Ops {synthetic_gh}"),
            source_path: Some("docs/omega_ops.md".to_string()),
            namespace: "default".to_string(),
            preview: format!(
                "OmegaEndpoint audits VaultGateway {synthetic_stripe} and TokenBridge {synthetic_gh}."
            ),
            tokens: vec![
                "omegaendpoint".to_string(),
                "vaultgateway".to_string(),
                "tokenbridge".to_string(),
                "gateway".to_string(),
                "audits".to_string(),
            ],
            token_count: 14,
            timestamp: Some("2026-12-21T00:00:00Z".to_string()),
            phrase_ids: vec![
                "phrase:omega_endpoint".to_string(),
                "phrase:vault_gateway".to_string(),
                "phrase:token_bridge".to_string(),
            ],
            is_superseded: false,
        },
    ];

    let triples = vec![
        HippoTriple {
            id: "triple:0001".to_string(),
            subject_id: "phrase:alpha_endpoint".to_string(),
            subject: "AlphaEndpoint".to_string(),
            predicate: "USES".to_string(),
            object_id: "phrase:vault_gateway".to_string(),
            object: format!("VaultGateway {synthetic_stripe}"),
            passage_id: "passage:c1".to_string(),
            chunk_id: "c1".to_string(),
            doc_id: "d1".to_string(),
            namespace: "default".to_string(),
            confidence: 0.9,
            relation_family: "dependency".to_string(),
            temporal_status: "active".to_string(),
            valid_from: Some("2026-12-20T00:00:00Z".to_string()),
            valid_until: None,
        },
        HippoTriple {
            id: "triple:0002".to_string(),
            subject_id: "phrase:alpha_endpoint".to_string(),
            subject: "AlphaEndpoint".to_string(),
            predicate: "USES".to_string(),
            object_id: "phrase:token_bridge".to_string(),
            object: format!("TokenBridge {synthetic_gh}"),
            passage_id: "passage:c1".to_string(),
            chunk_id: "c1".to_string(),
            doc_id: "d1".to_string(),
            namespace: "default".to_string(),
            confidence: 0.9,
            relation_family: "dependency".to_string(),
            temporal_status: "active".to_string(),
            valid_from: Some("2026-12-20T00:00:00Z".to_string()),
            valid_until: None,
        },
        HippoTriple {
            id: "triple:0003".to_string(),
            subject_id: "phrase:omega_endpoint".to_string(),
            subject: "OmegaEndpoint".to_string(),
            predicate: "USES".to_string(),
            object_id: "phrase:vault_gateway".to_string(),
            object: format!("VaultGateway {synthetic_stripe}"),
            passage_id: "passage:c2".to_string(),
            chunk_id: "c2".to_string(),
            doc_id: "d2".to_string(),
            namespace: "default".to_string(),
            confidence: 0.9,
            relation_family: "dependency".to_string(),
            temporal_status: "active".to_string(),
            valid_from: Some("2026-12-21T00:00:00Z".to_string()),
            valid_until: None,
        },
        HippoTriple {
            id: "triple:0004".to_string(),
            subject_id: "phrase:omega_endpoint".to_string(),
            subject: "OmegaEndpoint".to_string(),
            predicate: "USES".to_string(),
            object_id: "phrase:token_bridge".to_string(),
            object: format!("TokenBridge {synthetic_gh}"),
            passage_id: "passage:c2".to_string(),
            chunk_id: "c2".to_string(),
            doc_id: "d2".to_string(),
            namespace: "default".to_string(),
            confidence: 0.9,
            relation_family: "dependency".to_string(),
            temporal_status: "active".to_string(),
            valid_from: Some("2026-12-21T00:00:00Z".to_string()),
            valid_until: None,
        },
    ];

    let containment_edges = vec![
        HippoContainmentEdge {
            phrase_id: "phrase:alpha_endpoint".to_string(),
            passage_id: "passage:c1".to_string(),
            weight: 1.5,
            mentions: 2,
            in_title: true,
        },
        HippoContainmentEdge {
            phrase_id: "phrase:vault_gateway".to_string(),
            passage_id: "passage:c1".to_string(),
            weight: 1.2,
            mentions: 2,
            in_title: false,
        },
        HippoContainmentEdge {
            phrase_id: "phrase:token_bridge".to_string(),
            passage_id: "passage:c1".to_string(),
            weight: 1.2,
            mentions: 2,
            in_title: false,
        },
        HippoContainmentEdge {
            phrase_id: "phrase:omega_endpoint".to_string(),
            passage_id: "passage:c2".to_string(),
            weight: 1.5,
            mentions: 2,
            in_title: true,
        },
        HippoContainmentEdge {
            phrase_id: "phrase:vault_gateway".to_string(),
            passage_id: "passage:c2".to_string(),
            weight: 1.2,
            mentions: 2,
            in_title: false,
        },
        HippoContainmentEdge {
            phrase_id: "phrase:token_bridge".to_string(),
            passage_id: "passage:c2".to_string(),
            weight: 1.2,
            mentions: 2,
            in_title: false,
        },
    ];

    let adjacency = build_hippo_adjacency(&mut phrases, &passages, &triples, &[], &containment_edges);
    let mut graph = HippoDualGraph {
        version: HIPPO_DUAL_GRAPH_VERSION,
        built_at: "2026-12-27T00:00:00Z".to_string(),
        phrases,
        passages,
        triples,
        synonym_edges: Vec::new(),
        containment_edges,
        adjacency,
        stats: HippoDualGraphStats::default(),
    };
    graph.stats = compute_dual_graph_stats(&graph, 0);
    save_hippo_dual_graph(&paths, &graph).expect("persist secret-tainted dual graph");

    // 1. Supernode labels & summaries must scrub both secrets.
    let supernodes = build_community_supernodes(&graph, &SupernodeConfig::default());
    assert!(
        !supernodes.is_empty(),
        "expected >= 1 community supernode to verify label/summary redaction"
    );
    for sn in &supernodes {
        assert_no_secrets("supernode.label", &sn.label, &secrets);
        assert_no_secrets("supernode.summary", &sn.summary, &secrets);
    }

    // 2. CA3 latent witness traces must scrub both secrets from witnesses, targets, and traces.
    let link_resp = predict_links_for_phrase(
        &graph,
        &LinkPredictionQueryRequest {
            target: Some("AlphaEndpoint".to_string()),
            top_k: 10,
            ..LinkPredictionQueryRequest::default()
        },
        &PatternCompletionConfig::default(),
    );
    assert!(
        !link_resp.predicted_links.is_empty(),
        "expected >= 1 CA3 latent bridge between AlphaEndpoint and OmegaEndpoint"
    );
    for bridge in &link_resp.predicted_links {
        assert!(
            !bridge.shared_witnesses.is_empty(),
            "expected shared witnesses on CA3 latent bridge"
        );
        for witness in &bridge.shared_witnesses {
            assert_no_secrets("latent_bridge.shared_witness", witness, &secrets);
        }
    }
    assert_no_secrets("link_prediction.trace_en", &link_resp.trace_en, &secrets);
    assert_no_secrets("link_prediction.trace_th", &link_resp.trace_th, &secrets);

    let secret_target_resp = predict_links_for_phrase(
        &graph,
        &LinkPredictionQueryRequest {
            target: Some(format!("AlphaEndpoint {synthetic_stripe} {synthetic_gh}")),
            top_k: 5,
            ..LinkPredictionQueryRequest::default()
        },
        &PatternCompletionConfig::default(),
    );
    if let Some(target) = &secret_target_resp.target {
        assert_no_secrets("link_prediction.target", target, &secrets);
    }
    assert_no_secrets(
        "link_prediction.secret_target.trace_en",
        &secret_target_resp.trace_en,
        &secrets,
    );
    assert_no_secrets(
        "link_prediction.secret_target.trace_th",
        &secret_target_resp.trace_th,
        &secrets,
    );

    // 3. Plasticity last_reason & trace_en/trace_th must scrub both secrets.
    let mut store = SynapticWeightStore::default();
    let signal = PlasticitySignal {
        src_id: "phrase:alpha_endpoint".to_string(),
        dst_id: "passage:c1".to_string(),
        direction: PlasticityDirection::Ltp,
        strength: 0.85,
        namespace: "default".to_string(),
        reason: format!("verified {synthetic_stripe} and {synthetic_gh}"),
    };
    let update = apply_plasticity_signals(&mut store, &[signal], &PlasticityConfig::default(), Utc::now());
    assert_eq!(update.ltp_updates, 1);
    assert_no_secrets("plasticity_update.trace_en", &update.trace_en, &secrets);
    assert_no_secrets("plasticity_update.trace_th", &update.trace_th, &secrets);
    assert!(!store.edges.is_empty());
    for rec in store.edges.values() {
        assert_no_secrets("synaptic_edge.last_reason", &rec.last_reason, &secrets);
    }

    save_synaptic_store(&paths, &store).expect("persist synaptic store");
    let stats = get_plasticity_stats_scoped(&paths, None).expect("load plasticity stats");
    assert_no_secrets("plasticity_stats.trace_en", &stats.trace_en, &secrets);
    assert_no_secrets("plasticity_stats.trace_th", &stats.trace_th, &secrets);
    for rec in stats
        .top_potentiated
        .iter()
        .chain(stats.top_depressed.iter())
    {
        assert_no_secrets("plasticity_stats.edge.last_reason", &rec.last_reason, &secrets);
    }

    // 4. Wave-2 traces must scrub both secrets.
    let secret_query = format!("AlphaEndpoint OmegaEndpoint {synthetic_stripe} {synthetic_gh}");
    let wave2_req = Wave2PprRequest {
        conductance: ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: secret_query.clone(),
                top_k: 6,
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        },
        wave2_config: Wave2PprConfig::default(),
    };
    let wave2_resp =
        query_wave2_hippo_scoped(&paths, &wave2_req, None).expect("run wave2 secret redaction query");
    assert_no_secrets("wave2.trace_en", &wave2_resp.trace_en, &secrets);
    assert_no_secrets("wave2.trace_th", &wave2_resp.trace_th, &secrets);

    // 5. Prospective anticipatory briefs & redacted response fields must scrub both secrets.
    let prosp_req = ProspectiveContextRequest {
        query: secret_query,
        active_file: Some(format!("src/vault-{synthetic_stripe}.rs")),
        top_k: 6,
        include_code_impact: false,
        include_workflows: true,
        ..ProspectiveContextRequest::default()
    };
    let prosp_resp = predict_next_context_scoped(&paths, &prosp_req, None)
        .expect("run prospective secret redaction prefetch");
    assert_no_secrets("prospective.query", &prosp_resp.query, &secrets);
    if let Some(active) = &prosp_resp.active_file {
        assert_no_secrets("prospective.active_file", active, &secrets);
    }
    assert_no_secrets(
        "prospective.anticipatory_brief_en",
        &prosp_resp.anticipatory_brief_en,
        &secrets,
    );
    assert_no_secrets(
        "prospective.anticipatory_brief_th",
        &prosp_resp.anticipatory_brief_th,
        &secrets,
    );
    for hit in &prosp_resp.next_hop_passages {
        assert_no_secrets("prospective.hit.doc_title", &hit.doc_title, &secrets);
        assert_no_secrets("prospective.hit.preview", &hit.preview, &secrets);
    }
    for link in &prosp_resp.predicted_latent_links {
        assert_no_secrets("prospective.link.surface_a", &link.surface_a, &secrets);
        assert_no_secrets("prospective.link.surface_b", &link.surface_b, &secrets);
        for w in &link.shared_witnesses {
            assert_no_secrets("prospective.link.witness", w, &secrets);
        }
    }
}

#[test]
fn adversarial_multi_tenant_isolation_across_all_v5_apis() {
    const TENANT_B_CANARY: &str = "TENANT_B_SECRET_CANARY_991";

    let store_dir = tempdir().expect("create isolated temp store dir");
    let tenant_a_dir = tempdir().expect("create isolated tenant_a vault dir");
    let tenant_b_dir = tempdir().expect("create isolated tenant_b vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &tenant_a_dir.path().join("a_gateway.md"),
        "# Tenant A Gateway\n\n\
         [[TenantAGateway]] uses [[SharedMesh]] and [[TenantAProxy]] for tenant_a ingress routing.\n",
    );
    write_note(
        &tenant_a_dir.path().join("a_audit.md"),
        "# Tenant A Audit Policy\n\n\
         [[TenantAAudit]] uses [[SharedMesh]] and [[TenantAProxy]] for tenant_a telemetry.\n",
    );

    write_note(
        &tenant_b_dir.path().join("b_vault.md"),
        &format!(
            "# Tenant B Secret Vault\n\n\
             [[TenantBVault]] uses [[SharedMesh]] and [[TenantBKeyring]] carrying {TENANT_B_CANARY}.\n"
        ),
    );
    write_note(
        &tenant_b_dir.path().join("b_settlement.md"),
        &format!(
            "# Tenant B Settlement\n\n\
             [[TenantBSettlement]] uses [[SharedMesh]] and [[TenantBKeyring]] verifying {TENANT_B_CANARY}.\n"
        ),
    );

    ingest_dir(&paths, tenant_a_dir.path(), "tenant_a");
    ingest_dir(&paths, tenant_b_dir.path(), "tenant_b");

    remember(
        &paths,
        RememberRequest {
            content: "Tenant A standing rule: verify SharedMesh ingress probes before rollout."
                .to_string(),
            title: Some("Tenant A SharedMesh rule".to_string()),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("tenant_a".to_string()),
            tags: vec!["standing_rule".to_string(), "sharedmesh".to_string()],
            pinned: true,
            importance: Some(0.95),
            ..RememberRequest::default()
        },
    )
    .expect("remember tenant_a standing rule");

    remember(
        &paths,
        RememberRequest {
            content: format!(
                "Tenant B standing rule: never expose {TENANT_B_CANARY} outside tenant_b SharedMesh."
            ),
            title: Some(format!("Tenant B {TENANT_B_CANARY} rule")),
            kind: Some(MemoryKind::Procedural),
            namespace: Some("tenant_b".to_string()),
            tags: vec!["standing_rule".to_string(), "sharedmesh".to_string()],
            pinned: true,
            importance: Some(0.95),
            ..RememberRequest::default()
        },
    )
    .expect("remember tenant_b canary standing rule");

    // Seed plasticity store with both tenant_a and tenant_b (canary) edges prior to read-only snapshot.
    let mut synaptic_store = SynapticWeightStore::default();
    apply_plasticity_signals(
        &mut synaptic_store,
        &[
            PlasticitySignal {
                src_id: "phrase:sharedmesh".to_string(),
                dst_id: "passage:tenant_a_p1".to_string(),
                direction: PlasticityDirection::Ltp,
                strength: 0.7,
                namespace: "tenant_a".to_string(),
                reason: "tenant_a verified hit".to_string(),
            },
            PlasticitySignal {
                src_id: "phrase:sharedmesh".to_string(),
                dst_id: "passage:tenant_b_p1".to_string(),
                direction: PlasticityDirection::Ltp,
                strength: 0.9,
                namespace: "tenant_b".to_string(),
                reason: format!("canary {TENANT_B_CANARY}"),
            },
        ],
        &PlasticityConfig::default(),
        Utc::now(),
    );
    save_synaptic_store(&paths, &synaptic_store).expect("save multi-tenant synaptic store");

    // Ensure graph caches do not exist yet, then snapshot every byte on disk before scoped calls.
    assert!(!hippo_dual_graph_path(&paths).exists());
    assert!(!graph_file_path(&paths).exists());
    let files_before = snapshot_store_files(store_dir.path());

    let tenant_a_scope = [String::from("tenant_a")];
    let hippo_req = HippoQueryRequest {
        query: "SharedMesh ingress routing policy".to_string(),
        top_k: 8,
        ..HippoQueryRequest::default()
    };
    let cond_req = ConductanceQueryRequest {
        base: hippo_req.clone(),
        ..ConductanceQueryRequest::default()
    };
    let link_req = LinkPredictionQueryRequest {
        target: None,
        top_k: 15,
        ..LinkPredictionQueryRequest::default()
    };
    let wave2_req = Wave2PprRequest {
        conductance: cond_req.clone(),
        wave2_config: Wave2PprConfig::default(),
    };
    let prosp_req = ProspectiveContextRequest {
        query: "SharedMesh ingress routing policy".to_string(),
        top_k: 8,
        include_code_impact: true,
        include_workflows: true,
        ..ProspectiveContextRequest::default()
    };

    // 1. query_hippo_scoped
    let r_hippo = query_hippo_scoped(&paths, &hippo_req, Some(&tenant_a_scope))
        .expect("query_hippo_scoped for tenant_a");
    let j_hippo = serde_json::to_string(&r_hippo).expect("serialize hippo response");
    assert!(!contains_ci(&j_hippo, TENANT_B_CANARY));
    assert!(!contains_ci(&j_hippo, "tenant_b"));
    assert!(!contains_ci(&j_hippo, "TenantBVault"));

    // 2. query_hippo_conductance_scoped
    let r_cond = query_hippo_conductance_scoped(&paths, &cond_req, Some(&tenant_a_scope))
        .expect("query_hippo_conductance_scoped for tenant_a");
    let j_cond = serde_json::to_string(&r_cond).expect("serialize conductance response");
    assert!(!contains_ci(&j_cond, TENANT_B_CANARY));
    assert!(!contains_ci(&j_cond, "tenant_b"));
    assert!(!contains_ci(&j_cond, "TenantBVault"));

    // 3. query_hippo_multiresolution_scoped
    let r_multi = query_hippo_multiresolution_scoped(
        &paths,
        &cond_req,
        &SupernodeConfig::default(),
        &PatternCompletionConfig::default(),
        Some(&tenant_a_scope),
    )
    .expect("query_hippo_multiresolution_scoped for tenant_a");
    let j_multi = serde_json::to_string(&r_multi).expect("serialize multiresolution response");
    assert!(!contains_ci(&j_multi, TENANT_B_CANARY));
    assert!(!contains_ci(&j_multi, "tenant_b"));
    assert!(!contains_ci(&j_multi, "TenantBVault"));

    // 4. predict_links_scoped
    let r_links = predict_links_scoped(&paths, &link_req, Some(&tenant_a_scope))
        .expect("predict_links_scoped for tenant_a");
    let j_links = serde_json::to_string(&r_links).expect("serialize link prediction response");
    assert!(!contains_ci(&j_links, TENANT_B_CANARY));
    assert!(!contains_ci(&j_links, "tenant_b"));
    assert!(!contains_ci(&j_links, "TenantBVault"));

    // 5. get_plasticity_stats_scoped
    let r_stats = get_plasticity_stats_scoped(&paths, Some(&tenant_a_scope))
        .expect("get_plasticity_stats_scoped for tenant_a");
    assert_eq!(
        r_stats.total_tracked_edges, 1,
        "scoped plasticity stats must include only tenant_a edge"
    );
    let j_stats = serde_json::to_string(&r_stats).expect("serialize plasticity stats");
    assert!(!contains_ci(&j_stats, TENANT_B_CANARY));
    assert!(!contains_ci(&j_stats, "tenant_b"));

    // 6. query_wave2_hippo_scoped
    let r_wave2 = query_wave2_hippo_scoped(&paths, &wave2_req, Some(&tenant_a_scope))
        .expect("query_wave2_hippo_scoped for tenant_a");
    let j_wave2 = serde_json::to_string(&r_wave2).expect("serialize wave2 response");
    assert!(!contains_ci(&j_wave2, TENANT_B_CANARY));
    assert!(!contains_ci(&j_wave2, "tenant_b"));
    assert!(!contains_ci(&j_wave2, "TenantBVault"));

    // 7. predict_next_context_scoped
    let r_prosp = predict_next_context_scoped(&paths, &prosp_req, Some(&tenant_a_scope))
        .expect("predict_next_context_scoped for tenant_a");
    let j_prosp = serde_json::to_string(&r_prosp).expect("serialize prospective response");
    assert!(!contains_ci(&j_prosp, TENANT_B_CANARY));
    assert!(!contains_ci(&j_prosp, "tenant_b"));
    assert!(!contains_ci(&j_prosp, "TenantBVault"));

    // Explicit cross-tenant namespace escalation must also fail closed.
    let cross_ns_req = HippoQueryRequest {
        query: "SharedMesh".to_string(),
        namespace: Some("tenant_b".to_string()),
        ..HippoQueryRequest::default()
    };
    assert!(
        query_hippo_scoped(&paths, &cross_ns_req, Some(&tenant_a_scope)).is_err(),
        "requesting tenant_b under tenant_a scope must fail closed"
    );

    // Assert ZERO disk writes occurred across all 7 scoped v5 calls.
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "scoped queries must never create hippo_dual_graph.json"
    );
    assert!(
        !graph_file_path(&paths).exists(),
        "scoped queries must never create graph.json"
    );
    let files_after = snapshot_store_files(store_dir.path());
    assert_eq!(
        files_before, files_after,
        "scoped v5 queries must perform zero disk writes across the store"
    );
}

#[test]
fn adversarial_empty_and_whitespace_scopes_fail_closed_everywhere() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("seed.md"),
        "# Seed Note\n\n[[SeedNode]] connects to [[TargetNode]].\n",
    );
    ingest_dir(&paths, vault_dir.path(), "default");

    let hippo_req = HippoQueryRequest {
        query: "SeedNode TargetNode".to_string(),
        ..HippoQueryRequest::default()
    };
    let cond_req = ConductanceQueryRequest {
        base: hippo_req.clone(),
        ..ConductanceQueryRequest::default()
    };
    let link_req = LinkPredictionQueryRequest {
        target: Some("SeedNode".to_string()),
        ..LinkPredictionQueryRequest::default()
    };
    let wave2_req = Wave2PprRequest {
        conductance: cond_req.clone(),
        wave2_config: Wave2PprConfig::default(),
    };
    let prosp_req = ProspectiveContextRequest {
        query: "SeedNode TargetNode".to_string(),
        ..ProspectiveContextRequest::default()
    };

    let empty_scope: [String; 0] = [];
    let whitespace_scope = ["   ".to_string()];

    for (label, scope) in [
        ("empty", empty_scope.as_slice()),
        ("whitespace", whitespace_scope.as_slice()),
    ] {
        assert!(
            query_hippo_scoped(&paths, &hippo_req, Some(scope)).is_err(),
            "query_hippo_scoped must fail closed for {label} scope"
        );
        assert!(
            query_hippo_conductance_scoped(&paths, &cond_req, Some(scope)).is_err(),
            "query_hippo_conductance_scoped must fail closed for {label} scope"
        );
        assert!(
            query_hippo_multiresolution_scoped(
                &paths,
                &cond_req,
                &SupernodeConfig::default(),
                &PatternCompletionConfig::default(),
                Some(scope),
            )
            .is_err(),
            "query_hippo_multiresolution_scoped must fail closed for {label} scope"
        );
        assert!(
            predict_links_scoped(&paths, &link_req, Some(scope)).is_err(),
            "predict_links_scoped must fail closed for {label} scope"
        );
        assert!(
            get_plasticity_stats_scoped(&paths, Some(scope)).is_err(),
            "get_plasticity_stats_scoped must fail closed for {label} scope"
        );
        assert!(
            query_wave2_hippo_scoped(&paths, &wave2_req, Some(scope)).is_err(),
            "query_wave2_hippo_scoped must fail closed for {label} scope"
        );
        assert!(
            predict_next_context_scoped(&paths, &prosp_req, Some(scope)).is_err(),
            "predict_next_context_scoped must fail closed for {label} scope"
        );
    }
}

#[test]
fn adversarial_code_impact_never_leaks_to_scoped_guest_via_prospective() {
    let store_dir = tempdir().expect("create isolated temp store dir");
    let vault_dir = tempdir().expect("create isolated tenant_a vault dir");
    let paths = StorePaths::from_root(store_dir.path().to_path_buf());
    paths
        .ensure_dirs()
        .expect("ensure isolated store directories");

    write_note(
        &vault_dir.path().join("tenant_a_note.md"),
        "# Tenant A Billing Integration\n\n\
         [[TenantAClient]] submits invoice summaries to the public webhook endpoint.\n",
    );
    ingest_dir(&paths, vault_dir.path(), "tenant_a");

    let code_impact = CodeImpactIndex {
        version: 1,
        built_at: "2026-12-27T00:00:00Z".to_string(),
        root_dir: None,
        files_indexed: vec![
            "src/internal_secret_billing.rs".to_string(),
            "src/payroll_ledger_private.rs".to_string(),
            "src/treasury_settlement_core.rs".to_string(),
            "tests/internal_billing_audit_tests.rs".to_string(),
        ],
        symbols: vec![CodeSymbol {
            id: "sym:src/internal_secret_billing.rs:charge_secret_invoice".to_string(),
            name: "charge_secret_invoice".to_string(),
            kind: "fn".to_string(),
            file_path: "src/internal_secret_billing.rs".to_string(),
            line: 1,
            language: CodeLanguage::Rust,
            exported: true,
        }],
        edges: vec![
            CodeEdge {
                from_file: "src/payroll_ledger_private.rs".to_string(),
                to_file: "src/internal_secret_billing.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "charge_secret_invoice".to_string(),
            },
            CodeEdge {
                from_file: "src/treasury_settlement_core.rs".to_string(),
                to_file: "src/payroll_ledger_private.rs".to_string(),
                relation: "imports".to_string(),
                symbol_or_ref: "payroll_sync".to_string(),
            },
            CodeEdge {
                from_file: "tests/internal_billing_audit_tests.rs".to_string(),
                to_file: "src/internal_secret_billing.rs".to_string(),
                relation: "tests".to_string(),
                symbol_or_ref: "charge_secret_invoice".to_string(),
            },
        ],
        routes: Vec::new(),
        mcp_tools: Vec::new(),
    };
    save_code_impact(&paths, &code_impact).expect("save isolated code_impact.json");

    let req = ProspectiveContextRequest {
        query: "invoice billing pipeline blast radius".to_string(),
        active_file: Some("src/internal_secret_billing.rs".to_string()),
        top_k: 6,
        include_code_impact: true,
        include_workflows: true,
        ..ProspectiveContextRequest::default()
    };

    // Sanity check: unscoped master caller receives real blast radius & test recommendations.
    let unscoped =
        predict_next_context_scoped(&paths, &req, None).expect("unscoped prospective prefetch");
    let unscoped_blast = unscoped
        .code_blast_hint
        .as_ref()
        .expect("unscoped caller should receive code blast hint");
    assert!(!unscoped_blast.omitted_for_scope);
    assert!(
        unscoped_blast
            .direct_dependents
            .iter()
            .any(|f| f == "src/payroll_ledger_private.rs"),
        "expected seeded dependent in unscoped blast radius: {unscoped_blast:?}"
    );
    assert!(
        unscoped_blast
            .recommended_tests
            .iter()
            .any(|f| f == "tests/internal_billing_audit_tests.rs"),
        "expected seeded test in unscoped blast radius: {unscoped_blast:?}"
    );

    // Adversarial guest call under tenant_a scope must omit repo-global code_impact completely.
    let tenant_a_scope = [String::from("tenant_a")];
    let scoped = predict_next_context_scoped(&paths, &req, Some(&tenant_a_scope))
        .expect("scoped prospective prefetch");
    let blast = scoped
        .code_blast_hint
        .as_ref()
        .expect("scoped caller with active_file should get omitted_for_scope placeholder");
    assert!(
        blast.omitted_for_scope,
        "code_blast_hint.omitted_for_scope must be true for scoped guest"
    );
    assert!(
        blast.direct_dependents.is_empty(),
        "scoped guest must receive zero direct_dependents, got {:?}",
        blast.direct_dependents
    );
    assert!(
        blast.transitive_dependents.is_empty(),
        "scoped guest must receive zero transitive_dependents, got {:?}",
        blast.transitive_dependents
    );
    assert!(
        blast.recommended_tests.is_empty(),
        "scoped guest must receive zero recommended_tests, got {:?}",
        blast.recommended_tests
    );

    let scoped_json = serde_json::to_string(&scoped).expect("serialize scoped prospective response");
    for forbidden in [
        "payroll_ledger_private",
        "treasury_settlement_core",
        "internal_billing_audit_tests",
        "charge_secret_invoice",
    ] {
        assert!(
            !contains_ci(&scoped_json, forbidden),
            "repo-global code_impact metadata ({forbidden}) leaked to scoped guest: {scoped_json}"
        );
    }
}
