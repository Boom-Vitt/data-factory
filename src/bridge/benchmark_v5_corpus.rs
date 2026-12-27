//! Phase 47 Benchmark v5 Corpus, Standing-Rule Memories, and Hebbian Plasticity Seeding.
//!
//! Provides deterministic bilingual (English + Thai + Rust code) seed documents,
//! standing-rule decision memories, and continual-learning `UserCorrection`
//! feedback events for the 3 Phase 47 HippoRAG v2/v3 stress categories:
//! - Category 5 (`v5_assoc/`): Associative Synonym & Unwritten CA3 Structural Multi-Hop
//! - Category 6 (`v5_conflict/`): Continual Conflict Revision, Hub Distractors & Bi-Temporal `as_of`
//! - Category 7 (`v5_causal/`): Anticipatory Causal ADR Lineage, Workflows & Code Blast-Radius

use crate::brain::memory::remember;
use crate::brain::types::{BrainChunk, BrainDocument, MemoryKind, RememberRequest};
use crate::bridge::flywheel::{log_retrieval_feedback, FeedbackKind, LogFeedbackRequest};
use crate::config::StorePaths;
use crate::graphrag::hippo::{train_plasticity_from_store, PlasticityTrainRequest};
use anyhow::Result;
use std::collections::{BTreeSet, HashSet};

const BENCH_V5_NAMESPACE: &str = "benchmark";
const BENCH_V5_SEEDER_AGENT: &str = "benchmark_v5_seeder";

/// A deterministic benchmark v5 corpus file written into the isolated scratch store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedFileV5 {
    pub rel_path: &'static str,
    pub content: &'static str,
}

/// Returns the deterministic bilingual (EN + TH + Rust) Phase 47 v5 stress corpus
/// across `v5_assoc/`, `v5_conflict/`, and `v5_causal/`.
pub fn seed_v5_corpus_files() -> Vec<SeedFileV5> {
    vec![
        // --------------------------------------------------------------------
        // Category 5 (`v5_assoc/`): Associative Synonym & Unwritten CA3 Multi-Hop
        // 8 docs (4 pairs)
        // --------------------------------------------------------------------
        SeedFileV5 {
            rel_path: "v5_assoc/edge_gateway_ca3.md",
            content: r#"---
title: EdgeGateway Rate-Limiting Architecture
date: 2026-04-02
status: active
tags: [assoc, ca3, gateway, rate_limit]
---
# EdgeGateway Rate-Limiting Architecture

[[EdgeGateway]] uses [[TokenBucket]]. [[EdgeGateway]] uses [[RedisCluster]].
Ingress request admission at [[EdgeGateway]] tracks sliding window counters across regional shards before routing upstream traffic.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_assoc/quota_enforcer_ca3.md",
            content: r#"---
title: QuotaEnforcer Tenant Burst Policy
date: 2026-04-03
status: active
tags: [assoc, ca3, quota, rate_limit]
---
# QuotaEnforcer Tenant Burst Policy

[[QuotaEnforcer]] depends on [[TokenBucket]]. [[QuotaEnforcer]] depends on [[RedisCluster]].
[[QuotaEnforcer]] enforces 1200 req/min burst ceiling per tenant shard and emits throttle telemetry when shared counters saturate.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_assoc/thai_db_router.md",
            content: r#"---
title: เอกสารสถาปัตยกรรมฐานข้อมูลหลักของระบบชำระเงิน
date: 2026-04-04
status: active
tags: [assoc, thai, database, pooling]
---
# เอกสารสถาปัตยกรรมฐานข้อมูลหลักของระบบชำระเงิน

เอกสารสถาปัตยกรรมฐานข้อมูลหลักของระบบชำระเงิน เชื่อมต่อผ่าน [[PgBouncer]] และจัดการ connection pooling
บริการธุรกรรมทั้งหมดส่งคำขอไปยัง [[ฐานข้อมูล]] ผ่าน [[PgBouncer]] เพื่อควบคุมจำนวนการเชื่อมต่อพร้อมกันให้เสถียร
"#,
        },
        SeedFileV5 {
            rel_path: "v5_assoc/pgbouncer_pool_en.md",
            content: r#"---
title: PgBouncer Transaction Pooling Specification
date: 2026-04-05
status: active
tags: [assoc, database, pooling, postgres]
---
# PgBouncer Transaction Pooling Specification

[[PgBouncer]] transaction pooling runs max_client_conn 2500 with default_pool_size 64 for PostgreSQL 17 clusters.
[[PgBouncer]] serves as the primary [[database]] connection pooling proxy for high-throughput transaction workloads.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_assoc/queue_thai_producer.md",
            content: r#"---
title: ระบบคิวงาน TaskQueueThai และนโยบายการส่งซ้ำ
date: 2026-04-06
status: active
tags: [assoc, thai, queue, ca3]
---
# ระบบคิวงาน TaskQueueThai

ระบบคิวงาน [[TaskQueueThai]] ส่งงานที่ล้มเหลวผ่าน [[RetryBroker]] และ [[BackoffPolicy]]
[[TaskQueueThai]] ขึ้นอยู่กับ [[RetryBroker]] และ [[TaskQueueThai]] ขึ้นอยู่กับ [[BackoffPolicy]] เพื่อควบคุมจังหวะการส่งงานซ้ำอย่างเป็นระบบ
"#,
        },
        SeedFileV5 {
            rel_path: "v5_assoc/deadletter_worker_en.md",
            content: r#"---
title: DeadLetterWorker Quarantine Pipeline
date: 2026-04-07
status: active
tags: [assoc, queue, ca3, reliability]
---
# DeadLetterWorker Quarantine Pipeline

[[DeadLetterWorker]] consumes from [[RetryBroker]] and [[BackoffPolicy]] with 300s poison-pill quarantine into AuditBucket-7.
[[DeadLetterWorker]] depends on [[RetryBroker]]. [[DeadLetterWorker]] depends on [[BackoffPolicy]].
"#,
        },
        SeedFileV5 {
            rel_path: "v5_assoc/audit_gateway_ca3.md",
            content: r#"---
title: AuditGateway Payload Signing Flow
date: 2026-04-08
status: active
tags: [assoc, ca3, audit, security]
---
# AuditGateway Payload Signing Flow

[[AuditGateway]] signs payloads via [[MerkleSigner]] and [[PolicyEngine]].
[[AuditGateway]] uses [[MerkleSigner]]. [[AuditGateway]] uses [[PolicyEngine]].
Every ingress envelope receives a deterministic digest before leaving the perimeter boundary.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_assoc/compliance_ledger_ca3.md",
            content: r#"---
title: ComplianceLedger Proof Verification
date: 2026-04-09
status: active
tags: [assoc, ca3, compliance, security]
---
# ComplianceLedger Proof Verification

[[ComplianceLedger]] verifies [[MerkleSigner]] and [[PolicyEngine]] proofs using SHA-384 chained checkpoints.
[[ComplianceLedger]] depends on [[MerkleSigner]]. [[ComplianceLedger]] depends on [[PolicyEngine]].
"#,
        },
        // --------------------------------------------------------------------
        // Category 6 (`v5_conflict/`): Continual Conflict Revision,
        // Hub Distractors & Bi-Temporal `as_of` (9 docs)
        // --------------------------------------------------------------------
        SeedFileV5 {
            rel_path: "v5_conflict/cache_runbook_legacy.md",
            content: r#"---
title: CacheEvictionPolicy LatencyBudget Operations Runbook
date: 2025-05-01
status: active
tags: [active, cache, runbook, latency]
---
# CacheEvictionPolicy LatencyBudget Runbook

This CacheEvictionPolicy LatencyBudget runbook configures CacheEvictionPolicy LatencyBudget tiers with LegacyFIFO-128MB queues.
Under strict CacheEvictionPolicy LatencyBudget rules, services apply LegacyFIFO-128MB as the default [[CacheEvictionPolicy]] for [[LatencyBudget]] enforcement.
Operators tuning CacheEvictionPolicy LatencyBudget defaults historically pinned LegacyFIFO-128MB across edge caches.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_conflict/cache_runbook_verified.md",
            content: r#"---
title: Verified Cache Eviction Policy (2026)
date: 2026-04-10
status: active
tags: [active, verified, cache, runbook]
---
# Verified Cache Eviction Policy (2026)

Production clusters enforce AdaptiveW-TinyLFU-512MB for [[CacheEvictionPolicy]] to satisfy the p99 [[LatencyBudget]] target.
AdaptiveW-TinyLFU-512MB replaces legacy FIFO eviction with frequency-aware admission filtering.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_conflict/backend_q1_fastapi.md",
            content: r#"---
title: CoreApiService Runtime Architecture (Q1 2026)
date: 2026-01-15
status: superseded
superseded_by: backend_q4_axum
tags: [superseded, backend, api, bitemporal]
---
# CoreApiService Q1 2026 Runtime

2026-01-15: [[CoreApiService]] runs on [[FastAPI]] with Uvicorn workers in Q1 2026.
During Q1 2026, [[CoreApiService]] uses [[FastAPI]] ASGI worker pools for all REST endpoints.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_conflict/backend_q4_axum.md",
            content: r#"---
title: CoreApiService Runtime Migration to Axum 0.8 (Q4 2026)
date: 2026-10-15
status: active
tags: [active, migration, backend, api, bitemporal]
---
# CoreApiService Q4 2026 Runtime

2026-10-15: [[CoreApiService]] migrated from [[FastAPI]] to [[Axum]] 0.8 on Tokio runtime in Q4 2026.
[[CoreApiService]] now runs compiled Rust handlers on [[Axum]] 0.8 with Tokio multi-threaded executors.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_conflict/kube_hub_distractor_1.md",
            content: r#"---
title: Kubernetes Cluster Overview and Canary Rollout Mesh Notes
date: 2026-03-01
status: active
tags: [kubernetes, overview, cluster, distractor]
---
# Kubernetes Cluster Overview

Our [[Kubernetes]] platform hosts multi-region workloads using standard Kubernetes canary rollout mesh conventions and Kubernetes canary rollout mesh dashboards.
Teams reviewing [[Kubernetes]] namespaces inspect Kubernetes canary rollout mesh pod labels, Kubernetes canary rollout mesh HPA metrics, and general cluster capacity graphs.
Routine [[Kubernetes]] node upgrades drain worker pools gracefully while preserving daemonset scheduling across availability zones.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_conflict/kube_hub_distractor_2.md",
            content: r#"---
title: Kubernetes Fleet Operations and Canary Rollout Mesh Guide
date: 2026-03-05
status: active
tags: [kubernetes, operations, cluster, distractor]
---
# Kubernetes Fleet Operations Guide

Fleet engineers operate [[Kubernetes]] clusters with automated Kubernetes canary rollout mesh probes and Kubernetes canary rollout mesh observability panels.
During weekly [[Kubernetes]] maintenance windows, Kubernetes canary rollout mesh checklists verify kubelet versions, CSI volume mounts, and Kubernetes canary rollout mesh DNS health.
Standard [[Kubernetes]] RBAC templates separate staging and production control planes across clusters.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_conflict/kube_ingress_canary_rule.md",
            content: r#"---
title: KubeIngressMesh Canary Traffic Split Policy
date: 2026-04-12
status: active
tags: [kubernetes, ingress, canary, slo]
---
# KubeIngressMesh Canary Policy

[[KubeIngressMesh]] enforces 5% canary traffic split with 99.95% SLO rollback gate via [[EnvoyFilter]].
"#,
        },
        SeedFileV5 {
            rel_path: "v5_conflict/auth_thai_legacy.md",
            content: r#"---
title: ระบบยืนยันตัวตนมือถือ มาตรฐาน OAuth1Legacy (เวอร์ชันเก่า 2025)
date: 2025-04-01
status: deprecated
superseded_by: auth_thai_pkce_2026
tags: [deprecated, legacy, thai, auth]
---
# ระบบยืนยันตัวตนมือถือ (2025 เดิม)

ระบบยืนยันตัวตนมือถือ เดิมกำหนดให้แอปพลิเคชันใช้ OAuth1Legacy สำหรับระบบยืนยันตัวตนมือถือทุกรุ่น
คู่มือระบบยืนยันตัวตนมือถือ ปี 2025 อ้างอิงลายเซ็น OAuth1Legacy เป็นมาตรฐานหลักของระบบยืนยันตัวตนมือถือ
ทุกการเชื่อมต่อของ ระบบยืนยันตัวตนมือถือ ในรุ่นเก่าผ่านเกตเวย์ OAuth1Legacy เท่านั้น
"#,
        },
        SeedFileV5 {
            rel_path: "v5_conflict/auth_thai_pkce_2026.md",
            content: r#"---
title: ระบบยืนยันตัวตนมือถือ PKCEAuth2026 (2026 ปัจจุบัน)
date: 2026-05-01
status: active
tags: [active, migration, thai, auth]
---
# ระบบยืนยันตัวตนมือถือ PKCEAuth2026

2026-05-01: ระบบยืนยันตัวตนมือถือเปลี่ยนมาใช้ [[PKCEAuth2026]] พร้อม S256 challenge แทน OAuth1Legacy
การยืนยันตัวตนผ่าน [[PKCEAuth2026]] บังคับตรวจสอบ code_verifier แบบ S256 challenge ทุกครั้งเพื่อป้องกันการดักจับสิทธิ์
"#,
        },
        // --------------------------------------------------------------------
        // Category 7 (`v5_causal/`): Anticipatory Causal ADR Lineage,
        // Workflows & Code Blast-Radius (6 docs: 3 markdown + 3 Rust files)
        // --------------------------------------------------------------------
        SeedFileV5 {
            rel_path: "v5_causal/adr_012_axum_router.md",
            content: r#"---
title: ADR-012 Axum Router Selection
date: 2026-04-15
status: active
tags: [adr, decision, rust, axum, router]
---
# ADR-012: Axum Router Selection

ADR-012: We chose Axum over Actix-Web because zero-macro Tower middleware avoids lifetime explosion; rejected Actix-Web and Rocket. Related files: v5_causal/token_verifier.rs, v5_causal/auth_router.rs.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_causal/adr_014_postgres_thai.md",
            content: r#"---
title: ADR-014 การตัดสินใจย้ายฐานข้อมูล PostgreSQL 17
date: 2026-04-16
status: active
tags: [adr, decision, thai, postgres, deployment]
---
# ADR-014 การตัดสินใจย้ายฐานข้อมูล

ADR-014 การตัดสินใจย้ายฐานข้อมูล: เหตุผลเนื่องจาก PostgreSQL 17 รองรับ ACID และ pgvector ได้เสถียรกว่า จึงเลือก PostgreSQL แทนที่จะใช้ MongoDB 5.0; ก่อน deploy ต้องรันขั้นตอน pg_dump snapshot แล้วรัน schema_migrate_check
"#,
        },
        SeedFileV5 {
            rel_path: "v5_causal/shard_router_runbook.md",
            content: r#"---
title: ShardRouter Timeout Runbook and ADR-015
date: 2026-04-17
status: active
tags: [runbook, workflow, adr, sharding]
---
# ShardRouter Timeout Recovery & ADR-015

Error: ShardRouter timeout exceeded -> Fixed by enabling jittered_backoff_ms=250 and circuit_breaker_limit=5. ADR-015 chose consistent_hashing over modulo_sharding because zero-downtime rebalance.
"#,
        },
        SeedFileV5 {
            rel_path: "v5_causal/token_verifier.rs",
            content: r#"//! Scoped JWT claims verifier for Phase 47 causal blast-radius tests.
//!
//! Standing rule: fail-closed empty scope rejection is mandatory whenever
//! allowed scopes or requested claims are empty.

/// Result of scoped JWT claim verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedClaimsVerdict {
    pub allowed: bool,
    pub namespace: String,
    pub reason: &'static str,
}

/// Verifies scoped JWT claims under strict fail-closed empty scope semantics.
pub fn verify_scoped_jwt_claims(
    subject_claim: &str,
    requested_namespace: &str,
    allowed_scopes: &[&str],
) -> ScopedClaimsVerdict {
    // Standing rule: fail-closed empty scope rejection.
    if allowed_scopes.is_empty()
        || subject_claim.trim().is_empty()
        || requested_namespace.trim().is_empty()
    {
        return ScopedClaimsVerdict {
            allowed: false,
            namespace: String::new(),
            reason: "fail-closed empty scope",
        };
    }

    let ns = requested_namespace.trim();
    let permitted = allowed_scopes
        .iter()
        .any(|scope| scope.trim().eq_ignore_ascii_case(ns));

    ScopedClaimsVerdict {
        allowed: permitted,
        namespace: if permitted {
            ns.to_string()
        } else {
            String::new()
        },
        reason: if permitted {
            "scope_verified"
        } else {
            "scope_denied"
        },
    }
}
"#,
        },
        SeedFileV5 {
            rel_path: "v5_causal/auth_router.rs",
            content: r#"//! Axum v5 auth verification route and MCP tool handler calling `verify_scoped_jwt_claims`.

use crate::token_verifier::verify_scoped_jwt_claims;

/// Handles `/api/v5/auth/verify` requests with fail-closed scope verification.
pub fn handle_auth_verify_route(
    subject_claim: &str,
    namespace: &str,
    allowed_scopes: &[&str],
) -> String {
    let verdict = verify_scoped_jwt_claims(subject_claim, namespace, allowed_scopes);
    if !verdict.allowed {
        return format!("403 Forbidden: {}", verdict.reason);
    }
    format!("200 OK: {}", verdict.namespace)
}

/// Registers the `/api/v5/auth/verify` HTTP route and `panyaforge_auth_verify` MCP tool.
pub fn register_v5_auth_routes() -> (&'static str, &'static str) {
    let _route_bind = router.route("/api/v5/auth/verify", handle_auth_verify_route);
    let mcp_name = "panyaforge_auth_verify";
    ("/api/v5/auth/verify", mcp_name)
}
"#,
        },
        SeedFileV5 {
            rel_path: "v5_causal/auth_router_test.rs",
            content: r#"//! Integration test suite covering `token_verifier` and `auth_router`.

use crate::auth_router::handle_auth_verify_route;
use crate::token_verifier::verify_scoped_jwt_claims;

pub fn test_verify_scoped_jwt_claims_and_auth_router() {
    let denied = verify_scoped_jwt_claims("svc-worker", "benchmark", &[]);
    assert!(!denied.allowed);

    let allowed = verify_scoped_jwt_claims("svc-worker", "benchmark", &["benchmark"]);
    assert!(allowed.allowed);

    let resp = handle_auth_verify_route("svc-worker", "benchmark", &["benchmark"]);
    assert!(resp.starts_with("200 OK:"));
}
"#,
        },
    ]
}

fn path_matches_filename(path_or_id: &str, filename: &str, stem: &str) -> bool {
    let normalized = path_or_id.replace('\\', "/");
    let lower = normalized.to_ascii_lowercase();
    let filename_lower = filename.to_ascii_lowercase();
    let stem_lower = stem.to_ascii_lowercase();

    lower == filename_lower
        || lower.ends_with(&format!("/{filename_lower}"))
        || lower.contains(&stem_lower)
}

fn find_chunk_ids_for_file(
    docs: &[BrainDocument],
    chunks: &[BrainChunk],
    filename: &str,
) -> Vec<String> {
    let stem = filename
        .rsplit_once('.')
        .map_or(filename, |(base, _)| base);

    let matched_doc_ids: HashSet<&str> = docs
        .iter()
        .filter(|doc| {
            doc.source_path
                .as_deref()
                .is_some_and(|p| path_matches_filename(p, filename, stem))
                || path_matches_filename(&doc.id, filename, stem)
        })
        .map(|doc| doc.id.as_str())
        .collect();

    let mut chunk_ids: BTreeSet<String> = BTreeSet::new();
    for chunk in chunks {
        let matched_by_path = chunk
            .source_path
            .as_deref()
            .is_some_and(|p| path_matches_filename(p, filename, stem));
        let matched_by_doc = matched_doc_ids.contains(chunk.doc_id.as_str())
            || path_matches_filename(&chunk.doc_id, filename, stem);

        if (matched_by_path || matched_by_doc) && !chunk.id.trim().is_empty() {
            chunk_ids.insert(chunk.id.clone());
        }
    }

    chunk_ids.into_iter().collect()
}

/// Seeds Phase 47 standing-rule decision memories, genuine `UserCorrection`
/// retrieval feedback events, and Hebbian synaptic plasticity weights into the
/// isolated `"benchmark"` namespace.
pub fn seed_v5_memories_and_plasticity(
    bench_paths: &StorePaths,
    docs: &[BrainDocument],
    chunks: &[BrainChunk],
) -> Result<()> {
    // 1. Record 2 standing-rule decision memories in the "benchmark" namespace.
    let _ = remember(
        bench_paths,
        RememberRequest {
            content: "Before deploying PostgreSQL 17 schema migrations, always run pg_dump snapshot and schema_migrate_check.".to_string(),
            title: Some("Standing Rule: PostgreSQL 17 Migration Preflight".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some(BENCH_V5_NAMESPACE.to_string()),
            tags: vec![
                "standing_rule".to_string(),
                "postgres".to_string(),
                "deployment".to_string(),
            ],
            source_agent: Some(BENCH_V5_SEEDER_AGENT.to_string()),
            source_ref: Some("v5_causal/adr_014_postgres_thai.md".to_string()),
            importance: Some(0.95),
            pinned: true,
            ..RememberRequest::default()
        },
    )?;

    let _ = remember(
        bench_paths,
        RememberRequest {
            content: "When modifying verify_scoped_jwt_claims in token_verifier.rs, always enforce fail-closed empty scope rejection, complete security-scope-audit, and run auth_router_test.rs.".to_string(),
            title: Some("Standing Rule: Fail-Closed JWT Scope Verification".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some(BENCH_V5_NAMESPACE.to_string()),
            tags: vec![
                "standing_rule".to_string(),
                "security".to_string(),
                "auth".to_string(),
            ],
            source_agent: Some(BENCH_V5_SEEDER_AGENT.to_string()),
            source_ref: Some("v5_causal/token_verifier.rs".to_string()),
            importance: Some(0.95),
            pinned: true,
            ..RememberRequest::default()
        },
    )?;

    // 2. Locate verified vs legacy chunk IDs for continual-learning feedback.
    let cache_verified_ids = find_chunk_ids_for_file(docs, chunks, "cache_runbook_verified.md");
    let cache_legacy_ids = find_chunk_ids_for_file(docs, chunks, "cache_runbook_legacy.md");
    let auth_pkce_ids = find_chunk_ids_for_file(docs, chunks, "auth_thai_pkce_2026.md");
    let auth_legacy_ids = find_chunk_ids_for_file(docs, chunks, "auth_thai_legacy.md");

    // 3. Log 3 genuine UserCorrection feedback events (2 cache runbook + 1 Thai PKCE auth).
    let _ = log_retrieval_feedback(
        bench_paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: "CacheEvictionPolicy LatencyBudget recommended eviction algorithm".to_string(),
            namespace: Some(BENCH_V5_NAMESPACE.to_string()),
            expected_answer: Some(
                "Use AdaptiveW-TinyLFU-512MB for CacheEvictionPolicy to satisfy LatencyBudget."
                    .to_string(),
            ),
            correct_chunk_ids: cache_verified_ids.clone(),
            wrong_chunk_ids: cache_legacy_ids.clone(),
            bad_answer: Some("LegacyFIFO-128MB".to_string()),
            top_score: None,
            agent_id: Some(BENCH_V5_SEEDER_AGENT.to_string()),
            note: Some(
                "UserCorrection 1: verified 2026 CacheEvictionPolicy runbook supersedes LegacyFIFO-128MB."
                    .to_string(),
            ),
        },
    )?;

    let _ = log_retrieval_feedback(
        bench_paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: "What CacheEvictionPolicy satisfies our p99 LatencyBudget target?".to_string(),
            namespace: Some(BENCH_V5_NAMESPACE.to_string()),
            expected_answer: Some(
                "AdaptiveW-TinyLFU-512MB is the verified CacheEvictionPolicy for p99 LatencyBudget."
                    .to_string(),
            ),
            correct_chunk_ids: cache_verified_ids,
            wrong_chunk_ids: cache_legacy_ids,
            bad_answer: Some("LegacyFIFO-128MB".to_string()),
            top_score: None,
            agent_id: Some(BENCH_V5_SEEDER_AGENT.to_string()),
            note: Some(
                "UserCorrection 2: reinforce AdaptiveW-TinyLFU-512MB and depress LegacyFIFO-128MB."
                    .to_string(),
            ),
        },
    )?;

    let _ = log_retrieval_feedback(
        bench_paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: "ระบบยืนยันตัวตนมือถือ ปัจจุบันใช้มาตรฐานใดแทน OAuth1Legacy".to_string(),
            namespace: Some(BENCH_V5_NAMESPACE.to_string()),
            expected_answer: Some(
                "ระบบยืนยันตัวตนมือถือเปลี่ยนมาใช้ PKCEAuth2026 พร้อม S256 challenge แทน OAuth1Legacy"
                    .to_string(),
            ),
            correct_chunk_ids: auth_pkce_ids,
            wrong_chunk_ids: auth_legacy_ids,
            bad_answer: Some("OAuth1Legacy".to_string()),
            top_score: None,
            agent_id: Some(BENCH_V5_SEEDER_AGENT.to_string()),
            note: Some(
                "UserCorrection: Thai mobile auth uses PKCEAuth2026 with S256 challenge."
                    .to_string(),
            ),
        },
    )?;

    // 4. Train Hebbian Synaptic Plasticity from logged retrieval feedback.
    let _ = train_plasticity_from_store(
        bench_paths,
        &PlasticityTrainRequest {
            namespace: Some(BENCH_V5_NAMESPACE.to_string()),
            ..Default::default()
        },
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::redact::redact_secrets;

    #[test]
    fn test_v5_corpus_files_unique_paths_and_non_empty() {
        let files = seed_v5_corpus_files();
        assert_eq!(files.len(), 23);

        let mut seen_paths: HashSet<&str> = HashSet::with_capacity(files.len());
        let mut assoc_count = 0usize;
        let mut conflict_count = 0usize;
        let mut causal_count = 0usize;

        for file in &files {
            assert!(
                !file.rel_path.trim().is_empty(),
                "rel_path must not be empty"
            );
            assert!(
                !file.rel_path.starts_with('/') && !file.rel_path.contains(".."),
                "rel_path must be a safe relative path: {}",
                file.rel_path
            );
            assert!(
                seen_paths.insert(file.rel_path),
                "duplicate rel_path detected: {}",
                file.rel_path
            );
            assert!(
                !file.content.trim().is_empty(),
                "content must not be empty for {}",
                file.rel_path
            );

            let (redacted, redaction_count) = redact_secrets(file.content);
            assert_eq!(
                redaction_count, 0,
                "secret-like pattern detected in {}",
                file.rel_path
            );
            assert_eq!(
                redacted, file.content,
                "redactor modified content of {}",
                file.rel_path
            );

            if file.rel_path.starts_with("v5_assoc/") {
                assoc_count += 1;
            } else if file.rel_path.starts_with("v5_conflict/") {
                conflict_count += 1;
            } else if file.rel_path.starts_with("v5_causal/") {
                causal_count += 1;
            } else {
                panic!("unexpected v5 corpus directory for {}", file.rel_path);
            }
        }

        assert_eq!(assoc_count, 8);
        assert_eq!(conflict_count, 9);
        assert_eq!(causal_count, 6);

        // Verify unwritten CA3 bridge isolation invariants.
        let find_content = |path: &str| -> &str {
            files
                .iter()
                .find(|f| f.rel_path == path)
                .map(|f| f.content)
                .unwrap_or_else(|| panic!("missing seed file {path}"))
        };

        assert!(
            !find_content("v5_assoc/edge_gateway_ca3.md")
                .to_ascii_lowercase()
                .contains("quotaenforcer"),
            "edge_gateway_ca3.md must never mention QuotaEnforcer"
        );
        assert!(
            !find_content("v5_assoc/queue_thai_producer.md")
                .to_ascii_lowercase()
                .contains("deadletterworker"),
            "queue_thai_producer.md must never mention DeadLetterWorker"
        );
        assert!(
            !find_content("v5_assoc/audit_gateway_ca3.md")
                .to_ascii_lowercase()
                .contains("complianceledger"),
            "audit_gateway_ca3.md must never mention ComplianceLedger"
        );
        assert!(
            !find_content("v5_conflict/cache_runbook_legacy.md")
                .to_ascii_lowercase()
                .contains("status: deprecated"),
            "cache_runbook_legacy.md must not be marked deprecated in frontmatter"
        );
    }
}
