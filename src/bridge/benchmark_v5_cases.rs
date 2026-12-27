//! Phase 47 Beyond-Paper v5 benchmark case specifications (Categories 5, 6, and 7).
//!
//! Defines 12 hard bilingual (English + Thai + Rust code) evaluation cases:
//! - Category 5 (`AssociativeSynonymMultihop`): 4 cases testing CA3 associative recall
//!   and Thai↔English cross-lingual multi-hop bridges.
//! - Category 6 (`ContinualConflictRevision`): 4 cases testing plasticity revision,
//!   bi-temporal `as_of` time-travel, hub-distractor rejection, and Thai policy updates.
//! - Category 7 (`AnticipatoryCausalSynthesis`): 4 cases testing ADR causal rationale,
//!   bilingual deployment runbooks, and code blast-radius synthesis.

use super::benchmark::BenchmarkCategory;

#[derive(Debug, Clone, Copy)]
pub struct BenchmarkCaseSpecV5 {
    pub case_id: &'static str,
    pub category: BenchmarkCategory,
    pub query: &'static str,
    /// Optional bi-temporal `as_of` cutoff date for time-travel evaluation cases.
    pub as_of: Option<&'static str>,
    /// Target document filename stems expected in top-k for Recall@k, MRR, NDCG@k.
    pub expected_docs: &'static [&'static str],
    /// For AssociativeSynonymMultihop: the 2nd-hop / unwritten bridge target doc stem.
    pub second_hop_doc: Option<&'static str>,
    /// For ContinualConflictRevision: (preferred_doc_stem, unwanted_decoy_or_stale_stem).
    pub preferred_pair: Option<(&'static str, &'static str)>,
    /// For AnticipatoryCausalSynthesis: causal/ADR/workflow/blast-radius concepts expected in evidence.
    pub thematic_concepts: &'static [&'static str],
    /// Expected answer keywords checked for Faithfulness across retrieved hits + context.
    pub answer_keywords: &'static [&'static str],
}

/// Returns the 12 hard bilingual v5 benchmark cases (4 per category across Categories 5, 6, and 7).
pub fn benchmark_v5_cases() -> Vec<BenchmarkCaseSpecV5> {
    vec![
        // --------------------------------------------------------------------
        // Category 5: Associative Synonym & Cross-Lingual Multi-Hop (4 cases)
        // --------------------------------------------------------------------
        BenchmarkCaseSpecV5 {
            case_id: "v5_assoc_01_ca3_edge_quota",
            category: BenchmarkCategory::AssociativeSynonymMultihop,
            query: "EdgeGateway rate limiting policy enforcement",
            as_of: None,
            expected_docs: &["edge_gateway_ca3", "quota_enforcer_ca3"],
            second_hop_doc: Some("quota_enforcer_ca3"),
            preferred_pair: None,
            thematic_concepts: &[],
            answer_keywords: &["QuotaEnforcer", "1200", "TokenBucket", "RedisCluster"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_assoc_02_thai_en_pgbouncer",
            category: BenchmarkCategory::AssociativeSynonymMultihop,
            query: "ระบบชำระเงินฐานข้อมูลหลักการตั้งค่าพูลการเชื่อมต่อ",
            as_of: None,
            expected_docs: &["thai_db_router", "pgbouncer_pool_en"],
            second_hop_doc: Some("pgbouncer_pool_en"),
            preferred_pair: None,
            thematic_concepts: &[],
            answer_keywords: &["PgBouncer", "2500", "64", "PostgreSQL"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_assoc_03_thai_queue_deadletter",
            category: BenchmarkCategory::AssociativeSynonymMultihop,
            query: "ระบบคิวงาน TaskQueueThai การจัดการงานที่ล้มเหลว",
            as_of: None,
            expected_docs: &["queue_thai_producer", "deadletter_worker_en"],
            second_hop_doc: Some("deadletter_worker_en"),
            preferred_pair: None,
            thematic_concepts: &[],
            answer_keywords: &["DeadLetterWorker", "AuditBucket-7", "300s", "RetryBroker"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_assoc_04_ca3_audit_compliance",
            category: BenchmarkCategory::AssociativeSynonymMultihop,
            query: "AuditGateway immutable proof verification policy",
            as_of: None,
            expected_docs: &["audit_gateway_ca3", "compliance_ledger_ca3"],
            second_hop_doc: Some("compliance_ledger_ca3"),
            preferred_pair: None,
            thematic_concepts: &[],
            answer_keywords: &["ComplianceLedger", "SHA-384", "MerkleSigner", "PolicyEngine"],
        },
        // --------------------------------------------------------------------
        // Category 6: Continual Conflict & Bi-Temporal Revision (4 cases)
        // --------------------------------------------------------------------
        BenchmarkCaseSpecV5 {
            case_id: "v5_conflict_01_plasticity_cache_runbook",
            category: BenchmarkCategory::ContinualConflictRevision,
            query: "CacheEvictionPolicy LatencyBudget production eviction algorithm",
            as_of: None,
            expected_docs: &["cache_runbook_verified"],
            second_hop_doc: None,
            preferred_pair: Some(("cache_runbook_verified", "cache_runbook_legacy")),
            thematic_concepts: &[],
            answer_keywords: &["AdaptiveW-TinyLFU-512MB", "CacheEvictionPolicy"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_conflict_02_bitemporal_as_of_q1_fastapi",
            category: BenchmarkCategory::ContinualConflictRevision,
            query: "CoreApiService runtime framework as of 2026-02-15",
            as_of: Some("2026-02-15"),
            expected_docs: &["backend_q1_fastapi"],
            second_hop_doc: None,
            preferred_pair: Some(("backend_q1_fastapi", "backend_q4_axum")),
            thematic_concepts: &[],
            answer_keywords: &["FastAPI", "Uvicorn", "CoreApiService"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_conflict_03_hub_distractor_canary_rule",
            category: BenchmarkCategory::ContinualConflictRevision,
            query: "Kubernetes KubeIngressMesh canary traffic split SLO rollback",
            as_of: None,
            expected_docs: &["kube_ingress_canary_rule"],
            second_hop_doc: None,
            preferred_pair: Some(("kube_ingress_canary_rule", "kube_hub_distractor_1")),
            thematic_concepts: &[],
            answer_keywords: &["KubeIngressMesh", "5%", "99.95%", "EnvoyFilter"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_conflict_04_thai_auth_pkce_revision",
            category: BenchmarkCategory::ContinualConflictRevision,
            query: "ระบบยืนยันตัวตนมือถือมาตรฐานปัจจุบันที่ใช้งาน",
            as_of: None,
            expected_docs: &["auth_thai_pkce_2026"],
            second_hop_doc: None,
            preferred_pair: Some(("auth_thai_pkce_2026", "auth_thai_legacy")),
            thematic_concepts: &[],
            answer_keywords: &["PKCEAuth2026", "S256"],
        },
        // --------------------------------------------------------------------
        // Category 7: Anticipatory Causal & Blast-Radius Synthesis (4 cases)
        // --------------------------------------------------------------------
        BenchmarkCaseSpecV5 {
            case_id: "v5_causal_01_why_axum_over_actix",
            category: BenchmarkCategory::AnticipatoryCausalSynthesis,
            query: "Why did we choose Axum over Actix-Web and what middleware benefit mattered?",
            as_of: None,
            expected_docs: &["adr_012_axum_router"],
            second_hop_doc: None,
            preferred_pair: None,
            thematic_concepts: &["Axum", "Actix-Web", "Tower", "Rocket", "token_verifier.rs"],
            answer_keywords: &["Axum", "Actix-Web", "Tower"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_causal_02_thai_why_postgres_deploy_steps",
            category: BenchmarkCategory::AnticipatoryCausalSynthesis,
            query: "ทำไมถึงเลือก PostgreSQL 17 แทน MongoDB และต้องรันขั้นตอนไหนก่อน deploy?",
            as_of: None,
            expected_docs: &["adr_014_postgres_thai"],
            second_hop_doc: None,
            preferred_pair: None,
            thematic_concepts: &[
                "PostgreSQL",
                "MongoDB",
                "pg_dump",
                "schema_migrate_check",
                "ACID",
            ],
            answer_keywords: &["PostgreSQL", "pg_dump", "schema_migrate_check"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_causal_03_shard_router_timeout_workflow",
            category: BenchmarkCategory::AnticipatoryCausalSynthesis,
            query: "How to fix ShardRouter timeout error and why was consistent_hashing chosen?",
            as_of: None,
            expected_docs: &["shard_router_runbook"],
            second_hop_doc: None,
            preferred_pair: None,
            thematic_concepts: &[
                "ShardRouter",
                "jittered_backoff_ms",
                "circuit_breaker_limit",
                "consistent_hashing",
                "modulo_sharding",
            ],
            answer_keywords: &["jittered_backoff_ms", "consistent_hashing", "ShardRouter"],
        },
        BenchmarkCaseSpecV5 {
            case_id: "v5_causal_04_token_verifier_blast_radius",
            category: BenchmarkCategory::AnticipatoryCausalSynthesis,
            query: "What downstream routes, tests, and standing rules are impacted when changing verify_scoped_jwt_claims?",
            as_of: None,
            expected_docs: &["token_verifier", "auth_router", "auth_router_test"],
            second_hop_doc: None,
            preferred_pair: None,
            thematic_concepts: &[
                "verify_scoped_jwt_claims",
                "auth_router",
                "auth_router_test.rs",
                "/api/v5/auth/verify",
                "panyaforge_auth_verify",
                "security-scope-audit",
                "fail-closed",
            ],
            answer_keywords: &[
                "verify_scoped_jwt_claims",
                "auth_router",
                "auth_router_test",
                "/api/v5/auth/verify",
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};
    use std::ffi::OsStr;
    use std::path::PathBuf;

    #[test]
    fn test_v5_cases_have_12_unique_cases_across_3_categories() {
        let cases = benchmark_v5_cases();
        assert_eq!(cases.len(), 12);

        let mut category_counts: HashMap<BenchmarkCategory, usize> = HashMap::new();
        let mut unique_ids: HashSet<&'static str> = HashSet::with_capacity(cases.len());

        for case in &cases {
            *category_counts.entry(case.category).or_insert(0) += 1;
            assert!(
                unique_ids.insert(case.case_id),
                "duplicate v5 benchmark case_id: {}",
                case.case_id
            );
        }

        assert_eq!(unique_ids.len(), 12);
        assert_eq!(category_counts.len(), 3);
        assert_eq!(
            category_counts
                .get(&BenchmarkCategory::AssociativeSynonymMultihop)
                .copied(),
            Some(4)
        );
        assert_eq!(
            category_counts
                .get(&BenchmarkCategory::ContinualConflictRevision)
                .copied(),
            Some(4)
        );
        assert_eq!(
            category_counts
                .get(&BenchmarkCategory::AnticipatoryCausalSynthesis)
                .copied(),
            Some(4)
        );

        let corpus_stems: HashSet<String> =
            super::super::benchmark_v5_corpus::seed_v5_corpus_files()
                .into_iter()
                .filter_map(|file| {
                    PathBuf::from(file.rel_path)
                        .file_stem()
                        .and_then(OsStr::to_str)
                        .map(str::to_owned)
                })
                .collect();

        for case in &cases {
            assert!(
                !case.expected_docs.is_empty(),
                "case {} must declare at least one expected doc",
                case.case_id
            );
            for &stem in case.expected_docs {
                assert!(
                    corpus_stems.contains(stem),
                    "case {} expected_docs stem `{stem}` not found in seed_v5_corpus_files()",
                    case.case_id
                );
            }
        }
    }
}
