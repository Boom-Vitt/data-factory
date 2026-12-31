use panyaforge::rag::query_router::{
    extract_query_features, route_query, route_query_scoped, RetrievalStrategy, RoutingRequest,
    ScriptMix, MAX_ROUTER_QUERY_BYTES,
};
use panyaforge::rag::score_fusion::{
    apply_mmr_diversification, fuse_ranked_lists, fuse_ranked_lists_scoped,
    text_jaccard_similarity, FusedItem, FusionCandidate, FusionMethod, RankedList,
};
use std::collections::BTreeMap;

fn make_candidate(
    doc_id: &str,
    chunk_id: &str,
    score: f64,
    text: &str,
    namespace: Option<&str>,
) -> FusionCandidate {
    FusionCandidate {
        doc_id: doc_id.to_string(),
        chunk_id: chunk_id.to_string(),
        score,
        text: text.to_string(),
        namespace: namespace.map(str::to_string),
        metadata: BTreeMap::new(),
    }
}

#[test]
fn phase61_english_routing_covers_all_six_strategies() {
    let cases = [
        (
            "crate::rag::score_fusion::apply_mmr_diversification -> Vec in src/rag/score_fusion.rs",
            RetrievalStrategy::Bm25Fast,
        ),
        (
            "Best practices for chunking bilingual technical documentation for search",
            RetrievalStrategy::HybridBalanced,
        ),
        (
            "Which services are connected to the knowledge graph entity index?",
            RetrievalStrategy::HippoDualGraph,
        ),
        (
            "What configuration changes happened before 2026-03-01 since yesterday?",
            RetrievalStrategy::ConductanceTemporal,
        ),
        (
            "Why did the auth refactor impact latency and cause cascading retries?",
            RetrievalStrategy::Wave2DeepMultiHop,
        ),
        (
            "Give me a high-level architecture overview and summary of all design documents",
            RetrievalStrategy::RaptorThematic,
        ),
    ];

    for (query, expected) in cases {
        let decision = route_query(query, None).expect("english routing should succeed");
        assert_eq!(
            decision.selected_strategy, expected,
            "unexpected strategy for EN query: {query:?} (scores: {:?})",
            decision.strategy_scores
        );
        assert_eq!(decision.ideal_strategy, expected);
        assert!(!decision.downgraded);
        assert!(decision.confidence >= 0.50 && decision.confidence <= 0.99);
        assert!(!decision.rationale_en.is_empty());
        assert!(!decision.rationale_th.is_empty());
        assert_eq!(decision.fallback_chain.first().copied(), Some(expected));
        assert_eq!(
            decision.fallback_chain.last().copied(),
            Some(RetrievalStrategy::Bm25Fast)
        );
    }
}

#[test]
fn phase61_thai_routing_covers_all_six_strategies() {
    let cases = [
        ("ฐานข้อมูล", RetrievalStrategy::Bm25Fast),
        (
            "วิธีปรับปรุงความแม่นยำในการค้นหาเอกสารภาษาไทยสำหรับผู้ใช้",
            RetrievalStrategy::HybridBalanced,
        ),
        (
            "ความสัมพันธ์ระหว่างโมดูลค้นหากับกราฟความรู้ที่เชื่อมต่อกัน",
            RetrievalStrategy::HippoDualGraph,
        ),
        (
            "เมื่อวานก่อนหน้าวันที่ 2026-03-10 มีการอัปเดตประวัติอะไรบ้าง",
            RetrievalStrategy::ConductanceTemporal,
        ),
        (
            "ทำไมการย้ายฐานข้อมูลจึงส่งผลกระทบและเชื่อมโยงกับความหน่วงของระบบค้นหา",
            RetrievalStrategy::Wave2DeepMultiHop,
        ),
        (
            "สรุปภาพรวมสถาปัตยกรรมและประเด็นสำคัญของเอกสารทั้งหมดในระบบ",
            RetrievalStrategy::RaptorThematic,
        ),
    ];

    for (query, expected) in cases {
        let decision = route_query(query, None).expect("thai routing should succeed");
        assert_eq!(
            decision.selected_strategy, expected,
            "unexpected strategy for TH query: {query:?} (scores: {:?})",
            decision.strategy_scores
        );
        assert_eq!(decision.features.script_mix, ScriptMix::ThaiOnly);
        assert!(decision.features.thai_ratio > 0.99);
        assert!(!decision.rationale_en.is_empty());
        assert!(!decision.rationale_th.is_empty());
    }
}

#[test]
fn phase61_extracts_explicit_structural_features_en_and_th() {
    let query =
        "ทำไมฟังก์ชัน query_rag_scoped ใน src/rag/mod.rs::query_rag -> Result ถึงส่งผลกระทบก่อนหน้า 2026-02-14";
    let features = extract_query_features(query).expect("feature extraction");

    assert_eq!(features.script_mix, ScriptMix::BilingualEnTh);
    assert!(features.thai_char_count > 0);
    assert!(features.latin_char_count > 0);
    assert!(features.thai_ratio > 0.1 && features.thai_ratio < 0.9);
    assert!(features.token_count >= 5);
    assert!(features.temporal_cues.iter().any(|c| c == "ก่อนหน้า"));
    assert!(features
        .temporal_cues
        .iter()
        .any(|c| c == "iso_date:2026-02-14"));
    assert!(features.causal_multihop_cues.iter().any(|c| c == "ทำไม"));
    assert!(features.causal_multihop_cues.iter().any(|c| c == "ผลกระทบ"));
    assert!(features.code_symbol_cues.iter().any(|c| c == "op:::"));
    assert!(features.code_symbol_cues.iter().any(|c| c == "op:->"));
    assert!(features.code_symbol_cues.iter().any(|c| c == "ext:.rs"));
    assert!(features
        .code_symbol_cues
        .iter()
        .any(|c| c == "snake_case:query_rag_scoped"));
}

#[test]
fn phase61_latency_budget_downgrade_ladder_and_floor() {
    let causal_query = "Why did memory eviction impact recall and cause multi-hop failures?";

    let unconstrained = route_query(causal_query, None).expect("unconstrained");
    assert_eq!(
        unconstrained.selected_strategy,
        RetrievalStrategy::Wave2DeepMultiHop
    );
    assert!(!unconstrained.downgraded);
    assert_eq!(
        unconstrained.fallback_chain,
        vec![
            RetrievalStrategy::Wave2DeepMultiHop,
            RetrievalStrategy::HybridBalanced,
            RetrievalStrategy::Bm25Fast,
        ]
    );

    let generous = route_query(causal_query, Some(150)).expect("generous budget");
    assert_eq!(
        generous.selected_strategy,
        RetrievalStrategy::Wave2DeepMultiHop
    );
    assert!(!generous.downgraded);
    assert!(generous.rationale_en.contains("without downgrade"));
    assert!(generous.rationale_th.contains("ไม่ต้องลดระดับ"));

    let medium = route_query(causal_query, Some(35)).expect("medium budget");
    assert_eq!(medium.ideal_strategy, RetrievalStrategy::Wave2DeepMultiHop);
    assert_eq!(medium.selected_strategy, RetrievalStrategy::HybridBalanced);
    assert!(medium.downgraded);
    assert_eq!(medium.estimated_latency_ms, 20);
    assert!(medium.rationale_en.contains("Downgraded"));
    assert!(medium.rationale_th.contains("ลดระดับกลยุทธ์"));

    let tight = route_query(causal_query, Some(10)).expect("tight budget");
    assert_eq!(tight.ideal_strategy, RetrievalStrategy::Wave2DeepMultiHop);
    assert_eq!(tight.selected_strategy, RetrievalStrategy::Bm25Fast);
    assert!(tight.downgraded);
    assert_eq!(tight.estimated_latency_ms, 5);
    assert_eq!(tight.fallback_chain, vec![RetrievalStrategy::Bm25Fast]);

    let zero_floor = route_query(causal_query, Some(0)).expect("zero floor");
    assert_eq!(zero_floor.selected_strategy, RetrievalStrategy::Bm25Fast);
    assert!(zero_floor.downgraded);
}

#[test]
fn phase61_rejects_empty_nul_oversized_and_redacts_secrets() {
    assert!(route_query("", None).is_err());
    assert!(route_query("   \n\t ", None).is_err());
    assert!(route_query("\u{200B}\u{2060}\u{FEFF}", None).is_err());
    assert!(route_query("hello\0world", None).is_err());
    let oversized = "a".repeat(MAX_ROUTER_QUERY_BYTES + 1);
    assert!(route_query(&oversized, None).is_err());

    let leaky_query = "Lookup token `ghp_abcdefghijklmnopqrstuvwxyz123456` in auth_handler";
    let decision = route_query(leaky_query, None).expect("route with secret");
    assert!(!decision
        .rationale_en
        .contains("ghp_abcdefghijklmnopqrstuvwxyz123456"));
    assert!(!decision
        .rationale_th
        .contains("ghp_abcdefghijklmnopqrstuvwxyz123456"));
    for cue in &decision.features.code_symbol_cues {
        assert!(!cue.contains("ghp_abcdefghijklmnopqrstuvwxyz123456"));
    }
}

#[test]
fn phase61_is_bit_identical_and_scope_fail_closed() {
    let query = "สรุปภาพรวม architecture ของระบบค้นหาและกราฟความรู้";
    let d1 = route_query(query, Some(45)).expect("run 1");
    let d2 = route_query(query, Some(45)).expect("run 2");
    assert_eq!(
        serde_json::to_string(&d1).expect("json 1"),
        serde_json::to_string(&d2).expect("json 2")
    );

    let req = RoutingRequest {
        query: query.to_string(),
        latency_budget_ms: Some(45),
        namespace: Some("private_team".to_string()),
    };
    let allowed_other = vec!["public".to_string()];
    assert!(route_query_scoped(&req, Some(&allowed_other)).is_err());

    let allowed_match = vec!["private_team".to_string()];
    let scoped = route_query_scoped(&req, Some(&allowed_match)).expect("allowed scope");
    assert_eq!(
        scoped.resolved_scopes,
        Some(vec!["private_team".to_string()])
    );
}

#[test]
fn phase62_rrf_combmnz_and_zscore_fusion_calibration_and_provenance() {
    // Deliberately heterogeneous score scales: BM25 in [10..30], vector cosine in [0.1..0.9]
    let bm25_list = RankedList {
        source_name: "bm25".to_string(),
        weight: 0.6,
        candidates: vec![
            make_candidate("doc_1", "c1", 30.0, "BM25 top hit", Some("core")),
            make_candidate("doc_2", "c1", 20.0, "Consensus hit", Some("core")),
            make_candidate("doc_3", "c1", 10.0, "Lower BM25 hit", Some("core")),
        ],
    };
    let vector_list = RankedList {
        source_name: "vector".to_string(),
        weight: 0.4,
        candidates: vec![
            make_candidate("doc_2", "c1", 0.90, "Consensus hit", Some("core")),
            make_candidate("doc_4", "c1", 0.50, "Vector only hit", Some("core")),
            make_candidate("doc_3", "c1", 0.10, "Lower BM25 hit", Some("core")),
        ],
    };
    let lists = vec![bm25_list.clone(), vector_list.clone()];

    // 1. RRF exact math check
    let rrf = fuse_ranked_lists(&lists, FusionMethod::ReciprocalRankFusion { k: 60.0 })
        .expect("rrf fusion");
    assert_eq!(rrf.items[0].doc_id, "doc_2");
    let expected_doc2_rrf = 0.6 / 62.0 + 0.4 / 61.0;
    assert!((rrf.items[0].fused_score - expected_doc2_rrf).abs() < 1e-12);
    assert_eq!(rrf.items[0].supporting_sources, 2);
    assert_eq!(rrf.items[0].source_ranks.get("bm25"), Some(&2));
    assert_eq!(rrf.items[0].source_ranks.get("vector"), Some(&1));

    // 2. CombMNZ exact math check:
    // doc_2: bm25 norm = (20-10)/(30-10)=0.5 -> 0.6*0.5=0.3; vector norm = (0.9-0.1)/(0.9-0.1)=1.0 -> 0.4*1.0=0.4
    // support = 2 -> CombMNZ = 2 * (0.3 + 0.4) = 1.4
    // doc_1: bm25 norm = 1.0 -> 0.6*1.0 = 0.6, support = 1 -> CombMNZ = 0.6
    let comb = fuse_ranked_lists(&lists, FusionMethod::CombMnz).expect("combmnz fusion");
    assert_eq!(comb.items[0].doc_id, "doc_2");
    assert!((comb.items[0].fused_score - 1.4).abs() < 1e-12);
    assert_eq!(comb.items[1].doc_id, "doc_1");
    assert!((comb.items[1].fused_score - 0.6).abs() < 1e-12);

    // 3. ZScoreWeighted calibration check: every score strictly in [0.0, 1.0]
    let zscore = fuse_ranked_lists(&lists, FusionMethod::ZScoreWeighted).expect("zscore fusion");
    assert_eq!(zscore.items[0].doc_id, "doc_2");
    for item in &zscore.items {
        assert!(
            item.fused_score > 0.0 && item.fused_score <= 1.0,
            "zscore fused_score {} out of calibrated (0, 1]",
            item.fused_score
        );
        let provenance_sum: f64 = item.contributing_sources.values().sum();
        assert!((provenance_sum - item.fused_score).abs() < 1e-12);
    }

    // 4. Order independence across input list permutations (bit-identical JSON)
    let reversed_lists = vec![vector_list, bm25_list];
    for method in [
        FusionMethod::ReciprocalRankFusion { k: 60.0 },
        FusionMethod::CombMnz,
        FusionMethod::ZScoreWeighted,
    ] {
        let a = fuse_ranked_lists(&lists, method).expect("forward");
        let b = fuse_ranked_lists(&reversed_lists, method).expect("reversed");
        assert_eq!(
            serde_json::to_string(&a).expect("json a"),
            serde_json::to_string(&b).expect("json b"),
            "fusion output must be bit-identical regardless of input list order for {method:?}"
        );
    }
}

#[test]
fn phase62_deterministic_tie_breaking_and_nan_inf_guard() {
    let lists = vec![
        RankedList {
            source_name: "channel_a".to_string(),
            weight: 1.0,
            candidates: vec![
                make_candidate("doc_z", "chunk_2", 1.0, "tied z2", None),
                make_candidate("doc_a", "chunk_2", 1.0, "tied a2", None),
                make_candidate("doc_a", "chunk_1", 1.0, "tied a1", None),
                make_candidate("doc_bad_nan", "c1", f64::NAN, "nan", None),
                make_candidate("doc_bad_inf", "c1", f64::INFINITY, "inf", None),
                make_candidate("doc_bad_ninf", "c1", f64::NEG_INFINITY, "ninf", None),
            ],
        },
        RankedList {
            source_name: "broken_weight".to_string(),
            weight: f64::NAN,
            candidates: vec![make_candidate("doc_ignored", "c1", 99.0, "ignored", None)],
        },
    ];

    for method in [
        FusionMethod::ReciprocalRankFusion { k: 60.0 },
        FusionMethod::CombMnz,
        FusionMethod::ZScoreWeighted,
    ] {
        let report = fuse_ranked_lists(&lists, method).expect("safe fusion");
        assert_eq!(report.sanitized_non_finite_count, 4);
        assert!(report.items.iter().all(|i| i.fused_score.is_finite()));
        assert!(report.items.iter().all(|i| i.doc_id != "doc_ignored"));

        // Among equal-score candidates (score == 1.0), tie-breaking must order:
        // (doc_a, chunk_1) < (doc_a, chunk_2) < (doc_z, chunk_2)
        assert_eq!(
            (&report.items[0].doc_id[..], &report.items[0].chunk_id[..]),
            ("doc_a", "chunk_1")
        );
        assert_eq!(
            (&report.items[1].doc_id[..], &report.items[1].chunk_id[..]),
            ("doc_a", "chunk_2")
        );
        assert_eq!(
            (&report.items[2].doc_id[..], &report.items[2].chunk_id[..]),
            ("doc_z", "chunk_2")
        );
    }
}

#[test]
fn phase62_scoped_fusion_enforces_fail_closed_isolation() {
    let lists = vec![RankedList {
        source_name: "hybrid".to_string(),
        weight: 1.0,
        candidates: vec![
            make_candidate("pub_1", "c1", 0.9, "public info", Some("public")),
            make_candidate("sec_1", "c1", 0.99, "secret info", Some("secret")),
            make_candidate("unscoped", "c1", 0.95, "missing ns", None),
        ],
    }];

    let allowed = vec!["public".to_string()];
    assert!(
        fuse_ranked_lists_scoped(&lists, FusionMethod::CombMnz, Some("secret"), Some(&allowed))
            .is_err()
    );

    let report =
        fuse_ranked_lists_scoped(&lists, FusionMethod::CombMnz, None, Some(&allowed))
            .expect("scoped fusion");
    assert_eq!(report.items.len(), 1);
    assert_eq!(report.items[0].doc_id, "pub_1");
}

#[test]
fn phase62_mmr_diversification_en_and_th_deduplication_vs_unique_evidence() {
    // Verify EN+TH Jaccard similarity signal directly
    let sim_en_dup = text_jaccard_similarity(
        "Rust hybrid search combines BM25 lexical matching with dense vector embeddings.",
        "Rust hybrid search combines BM25 lexical matching with dense vector indexing.",
    );
    let sim_en_diff = text_jaccard_similarity(
        "Rust hybrid search combines BM25 lexical matching with dense vector embeddings.",
        "PostgreSQL vacuum scheduling prevents transaction ID wraparound in clusters.",
    );
    assert!(sim_en_dup > 0.65, "expected high EN near-dup sim, got {sim_en_dup}");
    assert!(sim_en_diff < 0.10, "expected low EN distinct sim, got {sim_en_diff}");

    let sim_th_dup = text_jaccard_similarity(
        "ระบบค้นหาภาษาไทยใช้การรวมคะแนนแบบหลายสัญญาณเพื่อเพิ่มความแม่นยำในการสืบค้น",
        "ระบบค้นหาภาษาไทยใช้การรวมคะแนนแบบหลายสัญญาณเพื่อเพิ่มประสิทธิภาพในการสืบค้น",
    );
    let sim_th_diff = text_jaccard_similarity(
        "ระบบค้นหาภาษาไทยใช้การรวมคะแนนแบบหลายสัญญาณเพื่อเพิ่มความแม่นยำในการสืบค้น",
        "ขั้นตอนการตั้งค่าใบรับรองความปลอดภัยและการสำรองข้อมูลอัตโนมัติรายวัน",
    );
    assert!(sim_th_dup > 0.65, "expected high TH near-dup sim, got {sim_th_dup}");
    assert!(sim_th_diff < 0.15, "expected low TH distinct sim, got {sim_th_diff}");

    // Build realistic RRF-scaled items (small scores ~0.016) to prove MMR normalizes relevance properly
    let items = vec![
        FusedItem {
            rank: 1,
            doc_id: "en_top".to_string(),
            chunk_id: "c1".to_string(),
            fused_score: 0.0164,
            text: "Rust hybrid search combines BM25 lexical matching with dense vector embeddings for retrieval.".to_string(),
            namespace: Some("core".to_string()),
            metadata: BTreeMap::new(),
            supporting_sources: 2,
            contributing_sources: BTreeMap::new(),
            source_ranks: BTreeMap::new(),
        },
        FusedItem {
            rank: 2,
            doc_id: "en_near_dup".to_string(),
            chunk_id: "c1".to_string(),
            fused_score: 0.0163,
            text: "Rust hybrid search combines BM25 lexical matching with dense vector embeddings for accuracy.".to_string(),
            namespace: Some("core".to_string()),
            metadata: BTreeMap::new(),
            supporting_sources: 2,
            contributing_sources: BTreeMap::new(),
            source_ranks: BTreeMap::new(),
        },
        FusedItem {
            rank: 3,
            doc_id: "th_unique".to_string(),
            chunk_id: "c1".to_string(),
            fused_score: 0.0150,
            text: "การตรวจสอบความปลอดภัยของโทเค็นและขอบเขตการเข้าถึงข้อมูลในระบบสมองที่สอง".to_string(),
            namespace: Some("core".to_string()),
            metadata: BTreeMap::new(),
            supporting_sources: 1,
            contributing_sources: BTreeMap::new(),
            source_ranks: BTreeMap::new(),
        },
        FusedItem {
            rank: 4,
            doc_id: "en_unique".to_string(),
            chunk_id: "c1".to_string(),
            fused_score: 0.0145,
            text: "Latency budget downgrades protect p99 response times during peak traffic spikes.".to_string(),
            namespace: Some("core".to_string()),
            metadata: BTreeMap::new(),
            supporting_sources: 1,
            contributing_sources: BTreeMap::new(),
            source_ranks: BTreeMap::new(),
        },
    ];

    // With lambda = 0.65, near-duplicate should be suppressed below the two unique evidence items
    let diversified = apply_mmr_diversification(&items, 0.65, 3);
    assert_eq!(diversified.len(), 3);
    assert_eq!(diversified[0].doc_id, "en_top");
    assert_eq!(diversified[0].rank, 1);
    assert!(
        !diversified.iter().any(|i| i.doc_id == "en_near_dup"),
        "expected near-duplicate to be suppressed in top 3, got {:?}",
        diversified.iter().map(|i| &i.doc_id).collect::<Vec<_>>()
    );
    assert_eq!(diversified[1].doc_id, "th_unique");
    assert_eq!(diversified[2].doc_id, "en_unique");

    // With lambda = 1.0 (pure relevance), exact relevance order is preserved
    let pure_rel = apply_mmr_diversification(&items, 1.0, 2);
    assert_eq!(pure_rel[0].doc_id, "en_top");
    assert_eq!(pure_rel[1].doc_id, "en_near_dup");

    // Non-finite lambda and top_k == 0 handled safely
    assert!(apply_mmr_diversification(&items, 0.7, 0).is_empty());
    let nan_lambda = apply_mmr_diversification(&items, f64::NAN, 2);
    assert_eq!(nan_lambda.len(), 2);
    assert_eq!(nan_lambda[0].doc_id, "en_top");
}

#[test]
fn phase61_62_end_to_end_router_to_fusion_to_mmr_pipeline() {
    let query = "ทำไมการอัปเดตตัวจัดอันดับจึงส่งผลกระทบต่อ latency และ recall?";
    let decision = route_query(query, Some(150)).expect("route query");
    assert_eq!(
        decision.selected_strategy,
        RetrievalStrategy::Wave2DeepMultiHop
    );
    assert!(decision.rationale_en.contains("Wave-2"));
    assert!(decision.rationale_th.contains("Wave-2"));

    let lists = vec![
        RankedList {
            source_name: "bm25".to_string(),
            weight: 0.35,
            candidates: vec![
                make_candidate(
                    "doc_perf",
                    "c1",
                    12.5,
                    "Reranker latency increased due to uncompressed trigram scans.",
                    Some("eng"),
                ),
                make_candidate(
                    "doc_perf_dup",
                    "c1",
                    12.1,
                    "Reranker latency increased due to uncompressed trigram scans in memory.",
                    Some("eng"),
                ),
            ],
        },
        RankedList {
            source_name: "hippo_graph".to_string(),
            weight: 0.65,
            candidates: vec![
                make_candidate(
                    "doc_perf",
                    "c1",
                    0.88,
                    "Reranker latency increased due to uncompressed trigram scans.",
                    Some("eng"),
                ),
                make_candidate(
                    "doc_recall",
                    "c2",
                    0.82,
                    "การปรับน้ำหนักฟิวชันช่วยเพิ่ม recall ของคำค้นภาษาไทยได้ 18%",
                    Some("eng"),
                ),
            ],
        },
    ];

    let report = fuse_ranked_lists(&lists, FusionMethod::ZScoreWeighted).expect("fuse");
    assert!(!report.summary_en.is_empty());
    assert!(!report.summary_th.is_empty());

    let final_hits = apply_mmr_diversification(&report.items, 0.6, 2);
    assert_eq!(final_hits.len(), 2);
    assert_eq!(final_hits[0].doc_id, "doc_perf");
    assert_eq!(final_hits[0].supporting_sources, 2);
    assert_eq!(final_hits[1].doc_id, "doc_recall");
}
