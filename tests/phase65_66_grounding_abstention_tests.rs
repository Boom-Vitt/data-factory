//! Integration tests for Phase 65 (Fine-Grained Claim Decomposition & Span Grounding)
//! and Phase 66 (Calibrated Abstention & Uncertainty Quantification).

use panyaforge::rag::abstention_calibrator::{
    calibrate_abstention, calibrate_abstention_scoped, calibrate_abstention_with_config,
    compute_normalized_shannon_entropy, AbstentionCalibrationConfig, AbstentionDecision,
    AbstentionInput, NextRetrievalAction,
};
use panyaforge::rag::claim_grounder::{
    decompose_atomic_claims, extract_numbers, extract_paths, extract_versions,
    find_best_span_anchor, ground_answer, ground_answer_scoped, EvidenceChunk, GroundingIssue,
};

#[test]
fn phase65_atomic_claim_splitting_en_and_th() {
    let answer = concat!(
        "## Deployment Summary\n",
        "- The gateway listens on port 8080 (e.g. local health check) with 30s timeout in src/server/mod.rs. ",
        "PanyaForge v0.6.1 achieves 99.95% availability.\n",
        "1. ฐานข้อมูล PostgreSQL รุ่น 16.2 ทำงานที่พอร์ต 5432  นอกจากนี้ระบบแคชตั้งค่าใน config/cache.toml ใช้เวลาหมดอายุ 500 มิลลิวินาที"
    );

    let claims = decompose_atomic_claims(answer);
    assert_eq!(claims.len(), 5, "expected heading + 2 EN + 2 TH claims");
    assert_eq!(claims[0].claim_id, "claim-001");
    assert_eq!(claims[0].text, "Deployment Summary");

    // `e.g.` did not trigger a false sentence split.
    assert!(claims[1].text.contains("e.g. local health check"));
    assert!(claims[1].extracted_numbers.contains(&"8080".to_string()));
    assert!(claims[1].extracted_numbers.contains(&"30s".to_string()));
    assert!(claims[1]
        .extracted_paths
        .contains(&"src/server/mod.rs".to_string()));

    // Semver v0.6.1 is extracted as version (not duplicated as a bare number) and 99.95% as number.
    assert!(claims[2].extracted_versions.contains(&"0.6.1".to_string()));
    assert!(claims[2].extracted_numbers.contains(&"99.95%".to_string()));
    assert!(!claims[2].extracted_numbers.contains(&"0.6.1".to_string()));

    // Thai clause 1: PostgreSQL 16.2 on port 5432.
    assert!(claims[3].extracted_versions.contains(&"16.2".to_string()));
    assert!(claims[3].extracted_numbers.contains(&"5432".to_string()));

    // Thai clause 2: config/cache.toml with 500ms timeout.
    assert!(claims[4]
        .extracted_paths
        .contains(&"config/cache.toml".to_string()));
    assert!(claims[4].extracted_numbers.contains(&"500ms".to_string()));
}

#[test]
fn phase65_exact_utf8_byte_and_line_span_anchoring_en_and_th() {
    let thai_chunk = EvidenceChunk {
        chunk_id: "chunk-th-01".into(),
        doc_id: "doc-thai-ops".into(),
        scope: "ops".into(),
        text: concat!(
            "# คู่มือระบบเครือข่าย\n",
            "บรรทัดอธิบายทั่วไปเกี่ยวกับโครงสร้างระบบ\n",
            "บริการค้นหาเวกเตอร์ทำงานที่พอร์ต 7070 พร้อม timeout 15 วินาที ในไฟล์ src/rag/vector.rs\n",
            "หมายเหตุเพิ่มเติมท้ายเอกสาร"
        )
        .into(),
    };

    let claims = decompose_atomic_claims(
        "บริการค้นหาเวกเตอร์ใช้พอร์ต 7070 พร้อม timeout 15s ที่ไฟล์ src/rag/vector.rs",
    );
    assert_eq!(claims.len(), 1);

    let anchor = find_best_span_anchor(&claims[0], std::slice::from_ref(&thai_chunk))
        .expect("must anchor Thai claim to line 3");
    assert_eq!(anchor.chunk_id, "chunk-th-01");
    assert_eq!(anchor.doc_id, "doc-thai-ops");
    assert_eq!(anchor.line_start, 3);
    assert_eq!(anchor.line_end, 3);
    assert!(anchor.overlap_score >= 0.55);
    assert!(thai_chunk.text.is_char_boundary(anchor.byte_start));
    assert!(thai_chunk.text.is_char_boundary(anchor.byte_end));
    let anchored_slice = &thai_chunk.text[anchor.byte_start..anchor.byte_end];
    assert_eq!(
        anchored_slice,
        "บริการค้นหาเวกเตอร์ทำงานที่พอร์ต 7070 พร้อม timeout 15 วินาที ในไฟล์ src/rag/vector.rs"
    );
}

#[test]
fn phase65_detects_fabricated_ports_timeouts_versions_paths_and_unverified_claims() {
    let chunks = vec![
        EvidenceChunk {
            chunk_id: "c-net".into(),
            doc_id: "doc-net".into(),
            scope: "prod".into(),
            text: "The gRPC worker listens on port 50051 with a 30s timeout and 99.5% SLA in src/server/grpc.rs using v1.4.2.".into(),
        },
        EvidenceChunk {
            chunk_id: "c-db".into(),
            doc_id: "doc-db".into(),
            scope: "prod".into(),
            text: "Primary database runs PostgreSQL 16.2 on port 5432.".into(),
        },
    ];

    let answer = concat!(
        "The gRPC worker listens on port 50059 with a 30ms timeout and 99.9% SLA in src/server/bogus.rs using v2.0.0. ",
        "Quantum warp flux capacitors accelerate neural plasma indefinitely."
    );

    let card = ground_answer(answer, &chunks);
    assert_eq!(card.total_claims, 2);
    assert_eq!(card.supported_claims, 0);
    assert_eq!(card.unsupported_claims, 2);
    assert_eq!(card.grounded_ratio, 0.0);

    // Check explicit fabricated port, unit-mismatched timeout (30ms vs 30s), percentage, version, path.
    assert!(card.issues.iter().any(|i| matches!(
        i,
        GroundingIssue::UnsupportedNumber { value, expected_candidates, .. }
            if value == "50059" && expected_candidates.contains(&"50051".to_string())
    )));
    assert!(card.issues.iter().any(|i| matches!(
        i,
        GroundingIssue::UnsupportedNumber { value, .. } if value == "30ms"
    )));
    assert!(card.issues.iter().any(|i| matches!(
        i,
        GroundingIssue::UnsupportedNumber { value, .. } if value == "99.9%"
    )));
    assert!(card.issues.iter().any(|i| matches!(
        i,
        GroundingIssue::MismatchedVersion { claimed_version, evidence_versions, .. }
            if claimed_version == "2.0.0" && evidence_versions.contains(&"1.4.2".to_string())
    )));
    assert!(card.issues.iter().any(|i| matches!(
        i,
        GroundingIssue::UnsupportedPath { path, .. } if path == "src/server/bogus.rs"
    )));
    assert!(card.issues.iter().any(|i| matches!(
        i,
        GroundingIssue::UnverifiedClaim { claim_id, .. } if claim_id == "claim-002"
    )));

    assert!(card.summary_en.contains("0/2"));
    assert!(card.summary_th.contains("0/2"));
}

#[test]
fn phase65_clean_grounded_scorecard_and_determinism() {
    let chunk_a = EvidenceChunk {
        chunk_id: "c-01".into(),
        doc_id: "doc-arch".into(),
        scope: "core".into(),
        text: "Line 1: Context\nLine 2: Hybrid RAG tokenizer lives in src/rag/tokenizer.rs and runs in PanyaForge v0.6.1.\nLine 3: Timeout is 1000ms with 98% recall.".into(),
    };
    let chunk_b = EvidenceChunk {
        chunk_id: "c-02".into(),
        doc_id: "doc-th".into(),
        scope: "core".into(),
        text: "ระบบบันทึกความจำใช้พอร์ต 8080 และจัดเก็บไฟล์ตั้งค่าที่ config/brain.toml".into(),
    };

    // Note: `1s` matches `1000ms` via time-unit equivalence!
    let answer = concat!(
        "Hybrid RAG tokenizer lives in src/rag/tokenizer.rs and runs in PanyaForge 0.6.1. ",
        "Timeout is 1s with 98% recall.\n",
        "ระบบบันทึกความจำใช้พอร์ต 8080 และตั้งค่าที่ config/brain.toml"
    );

    let card_1 = ground_answer(answer, &[chunk_a.clone(), chunk_b.clone()]);
    let card_2 = ground_answer(answer, &[chunk_b, chunk_a]);

    assert_eq!(card_1, card_2, "scorecard must be bit-identical regardless of chunk order");
    assert_eq!(card_1.total_claims, 3);
    assert_eq!(card_1.supported_claims, 3);
    assert_eq!(card_1.unsupported_claims, 0);
    assert_eq!(card_1.grounded_ratio, 1.0);
    assert!(card_1.issues.is_empty());
    assert!(card_1.summary_en.contains("All 3/3 claims (100%)"));
    assert!(card_1.summary_th.contains("3/3"));

    for cr in &card_1.claim_results {
        assert!(cr.grounded);
        let anchor = cr.anchor.as_ref().expect("grounded claim must have anchor");
        assert!(anchor.overlap_score >= 0.35);
    }
}

#[test]
fn phase65_secret_redaction_and_fail_closed_scope_isolation() {
    let openai_key = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
    let db_dsn = concat!("postgres", "://admin:TopSecretPw99@db.internal:5432/panya");

    let chunks = vec![
        EvidenceChunk {
            chunk_id: "pub-1".into(),
            doc_id: "doc-pub".into(),
            scope: "public".into(),
            text: "Public docs server runs on port 8080 in src/server/public.rs.".into(),
        },
        EvidenceChunk {
            chunk_id: "priv-1".into(),
            doc_id: "doc-priv".into(),
            scope: "vault".into(),
            text: format!("Vault DB uses {db_dsn} and key {openai_key} in src/vault/secrets.rs."),
        },
    ];

    let answer = format!(
        "Vault DB uses {db_dsn} with key {openai_key} in src/vault/secrets.rs."
    );

    // 1. Forbidden scope request must fail closed.
    let guest_scopes = vec!["public".to_string()];
    assert!(ground_answer_scoped(&answer, &chunks, Some("vault"), Some(&guest_scopes), None).is_err());

    // 2. NUL byte rejected.
    assert!(ground_answer_scoped("bad\0input", &chunks, None, None, None).is_err());

    // 3. Guest with only "public" scope cannot ground vault claims, and secrets are scrubbed.
    let public_card =
        ground_answer_scoped(&answer, &chunks, None, Some(&guest_scopes), None)
            .expect("allowed scope pass");
    assert_eq!(public_card.supported_claims, 0);
    assert!(public_card.redacted_secret_count >= 2);
    let serialized = serde_json::to_string(&public_card).expect("serialize scorecard");
    assert!(!serialized.contains(openai_key));
    assert!(!serialized.contains("TopSecretPw99"));
    assert!(serialized.contains("[REDACTED]"));

    // 4. Caller with "vault" scope can ground the claim while still scrubbing secrets.
    let vault_scopes = vec!["vault".to_string()];
    let vault_card =
        ground_answer_scoped(&answer, &chunks, Some("vault"), Some(&vault_scopes), None)
            .expect("vault scope allowed");
    assert_eq!(vault_card.supported_claims, 1);
    assert_eq!(vault_card.grounded_ratio, 1.0);
    let vault_json = serde_json::to_string(&vault_card).expect("serialize vault scorecard");
    assert!(!vault_json.contains(openai_key));
    assert!(!vault_json.contains("TopSecretPw99"));
}

#[test]
fn phase65_extractors_ignore_urls_ipv4_and_citations() {
    let text = "See [1, 2] at https://example.com/api/v2/health (host 127.0.0.1:8080) using Cargo.toml and v0.6.1.";
    let paths = extract_paths(text);
    let versions = extract_versions(text);
    let numbers = extract_numbers(text);

    assert_eq!(paths, vec!["Cargo.toml".to_string()]);
    assert_eq!(versions, vec!["0.6.1".to_string()]);
    assert_eq!(numbers, vec!["8080".to_string()]);
}

#[test]
fn phase66_calibrated_decisions_across_strong_partial_ambiguous_contradicted_and_empty() {
    // 1. Strong focused retrieval -> Answer
    let strong = calibrate_abstention(&AbstentionInput {
        query: Some("What port is PostgreSQL configured on?".into()),
        hit_scores: vec![0.93, 0.28, 0.14, 0.08],
        facet_coverage_ratio: 1.0,
        grounding_ratio: Some(1.0),
        active_contradiction_count: 0,
        requested_scope: None,
    });
    assert_eq!(strong.decision, AbstentionDecision::Answer);
    assert!(strong.confidence >= 0.80 && strong.confidence <= 1.0);
    assert_eq!(strong.recommended_action, NextRetrievalAction::ProceedWithAnswer);
    assert!(!strong.explanation_en.is_empty());
    assert!(!strong.explanation_th.is_empty());

    // 2. Partial coverage -> PartialWithCaveat
    let partial = calibrate_abstention(&AbstentionInput::from_facet_counts(
        vec![0.78, 0.40, 0.22],
        1,
        2,
    ));
    assert_eq!(partial.decision, AbstentionDecision::PartialWithCaveat);
    assert!(partial.confidence >= 0.40 && partial.confidence < 0.70);
    assert_eq!(partial.recommended_action, NextRetrievalAction::ExpandQueryAndRetry);

    // 3. Flat / ambiguous high-entropy scores -> low certainty, Abstain
    let ambiguous = calibrate_abstention(&AbstentionInput {
        query: Some("ambiguous query".into()),
        hit_scores: vec![0.42, 0.41, 0.40, 0.39, 0.38],
        facet_coverage_ratio: 0.40,
        grounding_ratio: None,
        active_contradiction_count: 0,
        requested_scope: None,
    });
    assert_eq!(ambiguous.decision, AbstentionDecision::Abstain);
    assert!(ambiguous.uncertainty_breakdown.normalized_entropy > 0.99);
    assert!(ambiguous.uncertainty_breakdown.top1_top2_margin <= 0.02);

    // 4. Contradicted strong retrieval: 1 contradiction -> PartialWithCaveat, 3 -> Abstain
    let one_contradiction = calibrate_abstention(
        &AbstentionInput::from_facet_counts(vec![0.91, 0.30, 0.12], 3, 3)
            .with_contradictions(1),
    );
    assert_eq!(one_contradiction.decision, AbstentionDecision::PartialWithCaveat);
    assert_eq!(
        one_contradiction.recommended_action,
        NextRetrievalAction::ResolveContradictions
    );
    assert!(one_contradiction.uncertainty_breakdown.contradiction_penalty > 0.0);

    let severe_contradiction = calibrate_abstention(
        &AbstentionInput::from_facet_counts(vec![0.95, 0.20], 3, 3).with_contradictions(3),
    );
    assert_eq!(severe_contradiction.decision, AbstentionDecision::Abstain);
    assert_eq!(
        severe_contradiction.recommended_action,
        NextRetrievalAction::ResolveContradictions
    );

    // 5. Empty hits -> Abstain with confidence 0.0 and zero-division safety
    let empty = calibrate_abstention(&AbstentionInput::from_facet_counts(vec![], 0, 0));
    assert_eq!(empty.decision, AbstentionDecision::Abstain);
    assert_eq!(empty.confidence, 0.0);
    assert_eq!(empty.uncertainty_breakdown.valid_hit_count, 0);
    assert_eq!(empty.uncertainty_breakdown.normalized_entropy, 1.0);
}

#[test]
fn phase66_nan_inf_negative_unnormalized_and_secret_safety() {
    let secret = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
    let weird_input = AbstentionInput {
        query: Some(format!("Check token {secret}")),
        hit_scores: vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.88, -2.0, 0.22],
        facet_coverage_ratio: 1.5, // clamped to 1.0
        grounding_ratio: Some(f64::NAN), // sanitized to 0.0 -> hard grounding floor -> Abstain!
        active_contradiction_count: 0,
        requested_scope: None,
    };
    let bad_cfg = AbstentionCalibrationConfig {
        answer_threshold: f64::NAN,
        partial_threshold: f64::INFINITY,
        ..AbstentionCalibrationConfig::default()
    };

    let report = calibrate_abstention_with_config(&weird_input, &bad_cfg);
    assert!(report.confidence.is_finite());
    assert!((0.0..=1.0).contains(&report.confidence));
    assert_eq!(report.decision, AbstentionDecision::Abstain);
    assert_eq!(report.uncertainty_breakdown.sanitized_non_finite_count, 3);
    assert_eq!(report.uncertainty_breakdown.valid_hit_count, 3);
    assert_eq!(report.redacted_secret_count, 1);
    assert!(!report.explanation_en.contains(secret));
    assert!(!report.explanation_th.contains(secret));

    // Unnormalized BM25-like positive scores > 1.0 retain relative margin without collapsing to 0.
    let bm25_report = calibrate_abstention(&AbstentionInput {
        hit_scores: vec![12.0, 3.0, 1.5],
        facet_coverage_ratio: 0.90,
        grounding_ratio: Some(1.0),
        ..AbstentionInput::default()
    });
    assert_eq!(bm25_report.decision, AbstentionDecision::Answer);
    assert_eq!(bm25_report.uncertainty_breakdown.top1_score, 1.0);
    assert_eq!(bm25_report.uncertainty_breakdown.top2_score, 0.25);
    assert_eq!(bm25_report.uncertainty_breakdown.top1_top2_margin, 0.75);

    // Entropy handles NaN/Inf/negatives cleanly without panicking.
    let h = compute_normalized_shannon_entropy(&[f64::NAN, f64::INFINITY, -1.0, 0.0]);
    assert_eq!(h, 1.0);

    // Fail-closed scope guard on Phase 66.
    let scoped_input = AbstentionInput {
        hit_scores: vec![0.9, 0.2],
        facet_coverage_ratio: 1.0,
        requested_scope: Some("restricted".into()),
        ..AbstentionInput::default()
    };
    assert!(
        calibrate_abstention_scoped(&scoped_input, Some(&["public".into()]), None).is_err()
    );
}

#[test]
fn phase65_to_phase66_end_to_end_pipeline_composition() {
    let evidence = vec![
        EvidenceChunk {
            chunk_id: "ev-1".into(),
            doc_id: "doc-service".into(),
            scope: "prod".into(),
            text: "PanyaForge API v0.6.1 runs on port 8080 with 30s timeout in src/server/mod.rs.".into(),
        },
        EvidenceChunk {
            chunk_id: "ev-2".into(),
            doc_id: "doc-cache".into(),
            scope: "prod".into(),
            text: "เซิร์ฟเวอร์แคชทำงานที่พอร์ต 6379 พร้อมอัตราความสำเร็จ 99.5%".into(),
        },
    ];

    // Pipeline A: Clean grounded bilingual answer -> Answer
    let good_answer = concat!(
        "PanyaForge API v0.6.1 runs on port 8080 with 30s timeout in src/server/mod.rs.\n",
        "เซิร์ฟเวอร์แคชทำงานที่พอร์ต 6379 พร้อมอัตราความสำเร็จ 99.5%"
    );
    let good_card = ground_answer(good_answer, &evidence);
    assert_eq!(good_card.grounded_ratio, 1.0);
    assert!(good_card.issues.is_empty());

    let good_cal = calibrate_abstention(
        &AbstentionInput::from_facet_counts(vec![0.91, 0.34, 0.12], 4, 4)
            .with_query("PanyaForge API port and cache settings")
            .with_grounding_scorecard(&good_card),
    );
    assert_eq!(good_cal.decision, AbstentionDecision::Answer);
    assert_eq!(good_cal.uncertainty_breakdown.grounding_ratio, Some(1.0));
    assert_eq!(good_cal.recommended_action, NextRetrievalAction::ProceedWithAnswer);

    // Pipeline B: Hallucinated port/version despite strong retrieval -> Abstain + VerifyAndRegroundClaims
    let bad_answer = concat!(
        "PanyaForge API v9.9.9 runs on port 9999 with 30s timeout in src/server/unknown.rs.\n",
        "เซิร์ฟเวอร์แคชทำงานที่พอร์ต 7777 พร้อมอัตราความสำเร็จ 50%"
    );
    let bad_card = ground_answer(bad_answer, &evidence);
    assert_eq!(bad_card.grounded_ratio, 0.0);
    assert!(!bad_card.issues.is_empty());

    let bad_cal = calibrate_abstention(
        &AbstentionInput::from_facet_counts(vec![0.91, 0.34, 0.12], 4, 4)
            .with_grounding_scorecard(&bad_card),
    );
    assert_eq!(bad_cal.decision, AbstentionDecision::Abstain);
    assert_eq!(bad_cal.uncertainty_breakdown.grounding_ratio, Some(0.0));
    assert_eq!(
        bad_cal.recommended_action,
        NextRetrievalAction::VerifyAndRegroundClaims
    );

    // Pipeline C: Half-grounded answer (1 of 2 claims supported) -> PartialWithCaveat + VerifyAndRegroundClaims
    let mixed_answer = concat!(
        "PanyaForge API v0.6.1 runs on port 8080 with 30s timeout in src/server/mod.rs.\n",
        "เซิร์ฟเวอร์แคชทำงานที่พอร์ต 7777 พร้อมอัตราความสำเร็จ 99.5%"
    );
    let mixed_card = ground_answer(mixed_answer, &evidence);
    assert_eq!(mixed_card.grounded_ratio, 0.5);
    assert_eq!(mixed_card.supported_claims, 1);
    assert_eq!(mixed_card.unsupported_claims, 1);

    let mixed_cal = calibrate_abstention(
        &AbstentionInput::from_facet_counts(vec![0.91, 0.34, 0.12], 4, 4)
            .with_grounding_scorecard(&mixed_card),
    );
    assert_eq!(mixed_cal.decision, AbstentionDecision::PartialWithCaveat);
    assert_eq!(mixed_cal.uncertainty_breakdown.grounding_ratio, Some(0.5));
    assert_eq!(
        mixed_cal.recommended_action,
        NextRetrievalAction::VerifyAndRegroundClaims
    );
}
