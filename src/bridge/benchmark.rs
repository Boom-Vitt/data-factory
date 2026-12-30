//! Reproducible 8-Architecture Beyond-Paper v5 Benchmark Harness in Pure Rust.
//!
//! Seeds an isolated temporary Second Brain store with a deterministic bilingual
//! (English + Thai + Rust code) evaluation corpus, builds the full PanyaForge
//! index stack (BM25F + local dense vectors, Knowledge Graph + communities,
//! hierarchical RAPTOR summary pyramid, multi-language Code Impact graph,
//! Neuro-Hippocampal bipartite dual-graph, and Hebbian synaptic plasticity),
//! and genuinely evaluates 8 retrieval architectures head-to-head across 28
//! real-world benchmark cases spanning 7 categories:
//! - Multi-Hop Bridge (`multihop_bridge`)
//! - Bi-Temporal Belief Evolution (`bitemporal_evolution`)
//! - Tight Proximity & Thai Compound (`proximity_thai_compound`)
//! - Thematic Synthesis & Code Blast-Radius (`thematic_and_code_impact`)
//! - Associative Synonym & CA3 Multi-Hop (`associative_synonym_multihop`)
//! - Continual Conflict & Bi-Temporal Revision (`continual_conflict_revision`)
//! - Anticipatory Causal & Blast-Radius Synthesis (`anticipatory_causal_synthesis`)

use crate::brain::ingest::{ingest_brain, load_chunks, load_documents};
use crate::brain::memory::{load_all_memories, remember};
use crate::brain::types::{
    BrainChunk, BrainDocument, BrainIngestConfig, GraphQueryRequest, MemoryKind, RagHit,
    RagQueryRequest, RememberRequest, RetrievalMode,
};
use crate::config::{atomic_write, StorePaths};
use crate::graphrag::code_impact::{
    build_code_impact_from_brain_docs, compute_blast_radius, save_code_impact, CodeImpactIndex,
};
use crate::graphrag::hippo::{
    build_and_save_hippo_dual_graph, load_synaptic_store, HippoDualGraph, SynapticWeightStore,
};
use crate::graphrag::temporal::{analyze_bitemporal_graph, FactStatus};
use crate::graphrag::{build_graph_from_brain, load_graph_snapshot_scoped, query_graphrag};
use crate::rag::raptor::{build_and_save_raptor_tree, query_raptor_tree_scoped, RaptorTree};
use crate::rag::retriever::apply_freshness_rerank;
use crate::rag::{index_brain, query_rag_scoped, retrieve_agentic_multihop, AgenticRagRequest};
use anyhow::{Context, Result};
use chrono::Utc;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;
use uuid::Uuid;

const LATEST_BENCHMARK_FILE: &str = "latest_benchmark.json";
const MAX_BENCHMARK_REPORT_BYTES: u64 = 16 * 1024 * 1024;
const MIN_BENCH_TOP_K: usize = 1;
const MAX_BENCH_TOP_K: usize = 20;
const BENCH_NAMESPACE: &str = "benchmark";
const MAX_RAPTOR_BENCH_SUMMARIES: usize = 6;
const MIN_CODE_SYMBOL_LEN: usize = 6;

// ============================================================================
// Public Schema Types
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BenchmarkCategory {
    #[serde(rename = "multihop_bridge")]
    MultihopBridge,
    #[serde(rename = "bitemporal_evolution")]
    BitemporalEvolution,
    #[serde(rename = "proximity_thai_compound")]
    ProximityThaiCompound,
    #[serde(rename = "thematic_and_code_impact")]
    ThematicAndCodeImpact,
    #[serde(rename = "associative_synonym_multihop")]
    AssociativeSynonymMultihop,
    #[serde(rename = "continual_conflict_revision")]
    ContinualConflictRevision,
    #[serde(rename = "anticipatory_causal_synthesis")]
    AnticipatoryCausalSynthesis,
}

impl BenchmarkCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MultihopBridge => "multihop_bridge",
            Self::BitemporalEvolution => "bitemporal_evolution",
            Self::ProximityThaiCompound => "proximity_thai_compound",
            Self::ThematicAndCodeImpact => "thematic_and_code_impact",
            Self::AssociativeSynonymMultihop => "associative_synonym_multihop",
            Self::ContinualConflictRevision => "continual_conflict_revision",
            Self::AnticipatoryCausalSynthesis => "anticipatory_causal_synthesis",
        }
    }

    fn all() -> [Self; 7] {
        [
            Self::MultihopBridge,
            Self::BitemporalEvolution,
            Self::ProximityThaiCompound,
            Self::ThematicAndCodeImpact,
            Self::AssociativeSynonymMultihop,
            Self::ContinualConflictRevision,
            Self::AnticipatoryCausalSynthesis,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BenchmarkArchitecture {
    #[serde(rename = "bm25_plain")]
    Bm25Plain,
    #[serde(rename = "dense_vector")]
    DenseVector,
    #[serde(rename = "naive_hybrid_rrf")]
    NaiveHybridRrf,
    #[serde(rename = "graphrag_standard")]
    GraphragStandard,
    #[serde(rename = "hipporag_ppr")]
    HipporagPpr,
    #[serde(rename = "hipporag_v2")]
    HipporagV2,
    #[serde(rename = "hipporag_v3_predicted")]
    HipporagV3Predicted,
    #[serde(rename = "panyaforge_full_stack")]
    PanyaforgeFullStack,
}

impl BenchmarkArchitecture {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bm25Plain => "bm25_plain",
            Self::DenseVector => "dense_vector",
            Self::NaiveHybridRrf => "naive_hybrid_rrf",
            Self::GraphragStandard => "graphrag_standard",
            Self::HipporagPpr => "hipporag_ppr",
            Self::HipporagV2 => "hipporag_v2",
            Self::HipporagV3Predicted => "hipporag_v3_predicted",
            Self::PanyaforgeFullStack => "panyaforge_full_stack",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Bm25Plain => "BM25 Plain",
            Self::DenseVector => "Dense Vector",
            Self::NaiveHybridRrf => "Naive Hybrid RRF",
            Self::GraphragStandard => "GraphRAG Standard",
            Self::HipporagPpr => "HippoRAG v1 PPR",
            Self::HipporagV2 => "HippoRAG v2 (ICML'25)",
            Self::HipporagV3Predicted => "HippoRAG v3 (Predicted)",
            Self::PanyaforgeFullStack => "PanyaForge v5 Full-Stack",
        }
    }

    pub fn all() -> [Self; 8] {
        [
            Self::Bm25Plain,
            Self::DenseVector,
            Self::NaiveHybridRrf,
            Self::GraphragStandard,
            Self::HipporagPpr,
            Self::HipporagV2,
            Self::HipporagV3Predicted,
            Self::PanyaforgeFullStack,
        ]
    }
}

fn default_bench_top_k() -> usize {
    5
}

fn default_bench_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    #[serde(default = "default_bench_top_k")]
    pub top_k: usize,
    #[serde(default = "default_bench_true")]
    pub save_report: bool,
    #[serde(default)]
    pub include_case_details: bool,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            top_k: default_bench_top_k(),
            save_report: default_bench_true(),
            include_case_details: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchitectureMetrics {
    pub architecture: BenchmarkArchitecture,
    pub label: String,
    pub recall_at_5: f64,
    pub mrr: f64,
    pub ndcg_at_5: f64,
    pub multihop_accuracy: f64,
    pub temporal_freshness_accuracy: f64,
    pub proximity_precision: f64,
    pub thematic_coverage: f64,
    #[serde(default)]
    pub associative_synonym_accuracy: f64,
    #[serde(default)]
    pub continual_conflict_accuracy: f64,
    #[serde(default)]
    pub anticipatory_causal_accuracy: f64,
    pub faithfulness: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub overall_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryBreakdown {
    pub category: BenchmarkCategory,
    pub case_count: usize,
    pub bm25_plain: f64,
    pub dense_vector: f64,
    pub naive_hybrid_rrf: f64,
    pub graphrag_standard: f64,
    pub hipporag_ppr: f64,
    #[serde(default)]
    pub hipporag_v2: f64,
    #[serde(default)]
    pub hipporag_v3_predicted: f64,
    pub panyaforge_full_stack: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkCaseOutcome {
    pub case_id: String,
    pub category: BenchmarkCategory,
    pub query: String,
    pub architecture: BenchmarkArchitecture,
    pub recall_at_5: f64,
    pub mrr: f64,
    pub ndcg_at_5: f64,
    pub category_hit: f64,
    pub latency_ms: f64,
    pub top_doc_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeyondPaperBenchmarkReport {
    pub benchmark_id: String,
    pub timestamp: String,
    pub corpus_docs: usize,
    pub total_cases: usize,
    pub top_k: usize,
    pub winner: String,
    pub panyaforge_vs_bm25_gain: f64,
    pub panyaforge_vs_hybrid_gain: f64,
    pub panyaforge_vs_graphrag_gain: f64,
    #[serde(default)]
    pub panyaforge_vs_hipporag_v1_gain: f64,
    #[serde(default)]
    pub panyaforge_vs_hipporag_v2_gain: f64,
    #[serde(default)]
    pub panyaforge_vs_hipporag_v3_gain: f64,
    pub architectures: Vec<ArchitectureMetrics>,
    pub category_breakdown: Vec<CategoryBreakdown>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub case_outcomes: Vec<BenchmarkCaseOutcome>,
    pub markdown_leaderboard: String,
}

// ============================================================================
// Isolated Scratch Store (RAII Cleanup — Never Pollutes Caller's Brain Store)
// ============================================================================

struct TempBenchDir {
    path: PathBuf,
}

impl TempBenchDir {
    fn new() -> Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "panyaforge_bench_{}_{}",
            std::process::id(),
            Uuid::new_v4()
        ));
        fs::create_dir_all(&path)
            .with_context(|| format!("failed to create benchmark scratch dir {}", path.display()))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempBenchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ============================================================================
// Deterministic Bilingual Corpus & 28-Case Benchmark Suite
// ============================================================================

struct SeedFile {
    rel_path: &'static str,
    content: &'static str,
}

struct BenchmarkCaseSpec {
    case_id: &'static str,
    category: BenchmarkCategory,
    query: &'static str,
    /// Optional bi-temporal `as_of` cutoff date for time-travel evaluation cases.
    as_of: Option<&'static str>,
    /// Target document filename stems expected in top-k for Recall@k, MRR, NDCG@k.
    expected_docs: &'static [&'static str],
    /// For MultihopBridge / AssociativeSynonymMultihop: the 2nd-hop target doc stem that must appear in top-k.
    second_hop_doc: Option<&'static str>,
    /// For BitemporalEvolution / ProximityThaiCompound / ContinualConflictRevision: preferred doc vs superseded/decoy doc.
    preferred_pair: Option<(&'static str, &'static str)>,
    /// For ThematicAndCodeImpact / AnticipatoryCausalSynthesis: cross-pillar / causal / blast-radius concepts expected in evidence.
    thematic_concepts: &'static [&'static str],
    /// Expected answer keywords checked for Faithfulness across retrieved hits + context.
    answer_keywords: &'static [&'static str],
}

fn seed_corpus_files() -> Vec<SeedFile> {
    vec![
        // --------------------------------------------------------------------
        // Category 1: Multi-Hop Bridge (4 chains x 2 docs = 8 docs)
        // --------------------------------------------------------------------
        SeedFile {
            rel_path: "multihop/naga_gateway.md",
            content: r#"---
title: Project NagaGateway Edge Architecture
date: 2026-03-10
tags: [security, gateway, multihop]
---
# Project NagaGateway

Project NagaGateway serves as the zero-trust ingress gateway for enterprise telemetry streams.
For all credential renewal workflows and signing lifecycle management, Project NagaGateway delegates exclusively to [[KraitVault]].
Operators troubleshooting ingress certificates should inspect the upstream [[KraitVault]] policy documentation.
"#,
        },
        SeedFile {
            rel_path: "multihop/krait_vault.md",
            content: r#"---
title: KraitVault Cryptographic Key Store
date: 2026-03-12
tags: [security, cryptography, vault]
---
# KraitVault

[[KraitVault]] rotates Ed25519 signing keys every 14 days inside isolated HSM-Slot-7 hardware appliances.
Dual-custody quorum approval is mandatory whenever HSM-Slot-7 re-seals root key envelopes.
Audit logs record every Ed25519 epoch change with immutable hardware timestamps.
"#,
        },
        SeedFile {
            rel_path: "multihop/project_saifah_th.md",
            content: r#"---
title: โครงการสายฟ้า สถาปัตยกรรมระบบรับส่งข้อมูล
date: 2026-03-14
tags: [thai, security, multihop]
---
# โครงการสายฟ้า

โครงการสายฟ้า เป็นระบบรับส่งข้อมูลความเร็วสูงสำหรับงานองค์กร
ในการจัดเก็บข้อมูลลับและกุญแจรับรองทั้งหมด โครงการสายฟ้า จะเชื่อมต่อโดยตรงไปยัง [[คลังข้อมูลทับทิม]] เท่านั้น
ทีมดูแลระบบสามารถตรวจสอบรายละเอียดการเชื่อมต่อได้จากเอกสารของ [[คลังข้อมูลทับทิม]]
"#,
        },
        SeedFile {
            rel_path: "multihop/ruby_vault_th.md",
            content: r#"---
title: คลังข้อมูลทับทิม มาตรฐานการสื่อสารปลอดภัย
date: 2026-03-15
tags: [thai, vault, security]
---
# คลังข้อมูลทับทิม

[[คลังข้อมูลทับทิม]] เปิดรับการสื่อสารแบบเข้ารหัสเฉพาะทาง พอร์ต 9443 ภายใต้มาตรฐาน TLS 1.3 เท่านั้น
การยืนยันตัวตนระหว่างเครื่องแม่ข่ายใช้ใบรับรองแบบ mTLS พร้อมการหมุนเวียนรหัสผ่านอัตโนมัติ
"#,
        },
        SeedFile {
            rel_path: "multihop/orion_scheduler.md",
            content: r#"---
title: OrionScheduler Batch Orchestrator
date: 2026-03-16
tags: [batch, pipeline, multihop]
---
# OrionScheduler

OrionScheduler coordinates nightly analytics extraction across regional warehouses.
Whenever a worker job fails or times out, OrionScheduler forwards the payload directly to [[VegaRelay]] for fault recovery and delivery guarantees.
See [[VegaRelay]] for retry timing and dead-letter routing rules.
"#,
        },
        SeedFile {
            rel_path: "multihop/vega_relay.md",
            content: r#"---
title: VegaRelay Delivery Engine
date: 2026-03-17
tags: [queue, reliability]
---
# VegaRelay

[[VegaRelay]] enforces exponential backoff of 45 seconds across five attempts before parking undelivered envelopes into DLQ-Saturn-9.
Alert monitors subscribe to DLQ-Saturn-9 to trigger on-call triage within three minutes.
"#,
        },
        SeedFile {
            rel_path: "multihop/zephyr_ingest.md",
            content: r#"---
title: ZephyrIngest Enterprise Document Pipeline
date: 2026-03-18
tags: [ingest, privacy, multihop]
---
# ZephyrIngest

ZephyrIngest parses markdown notes and chat transcripts before corpus indexing.
All personal data payloads captured by ZephyrIngest pass through [[ChaoPhrayaShield]] prior to disk persistence.
Compliance teams audit [[ChaoPhrayaShield]] configuration weekly.
"#,
        },
        SeedFile {
            rel_path: "multihop/chaophraya_shield.md",
            content: r#"---
title: ChaoPhrayaShield Redaction Engine
date: 2026-03-19
tags: [privacy, pdpa, compliance]
---
# ChaoPhrayaShield

[[ChaoPhrayaShield]] enforces PDPA-Strict-v2 masking across Thai National IDs, phone numbers, and bearer tokens with zero-retention audit trails.
Every redacted field is replaced deterministically before entering downstream storage.
"#,
        },
        // --------------------------------------------------------------------
        // Category 2: Bi-Temporal Belief Evolution (4 pairs x 2 docs = 8 docs)
        // Old 2025 deprecated docs repeat query keywords densely;
        // New 2026 active migration docs state the authoritative migration cleanly.
        // --------------------------------------------------------------------
        SeedFile {
            rel_path: "temporal/payment_legacy_2025.md",
            content: r#"---
title: PaymentService Primary Database Engine Specification (2025 Legacy)
date: 2025-01-10
status: deprecated
superseded_by: payment_migration_2026
tags: [deprecated, legacy, payment, database]
---
# PaymentService Primary Database Engine (Legacy 2025)

PaymentService uses MongoDB 5.0 as its primary database engine for transaction ledgers.
As of January 2025, the PaymentService primary database engine runs on MongoDB 5.0 replica sets.
All PaymentService database engine queries target MongoDB 5.0 collections and legacy BSON indexes.
"#,
        },
        SeedFile {
            rel_path: "temporal/payment_migration_2026.md",
            content: r#"---
title: PaymentService Database Migration to PostgreSQL 17 (2026 Active)
date: 2026-04-01
status: active
tags: [active, migration, payment, database]
---
# PaymentService Primary Database Engine Migration (2026)

2026-04-01: PaymentService migrated from MongoDB 5.0 to PostgreSQL 17 with pgvector as its primary database engine.
PaymentService replaced MongoDB 5.0 with PostgreSQL 17 for strict ACID ledger guarantees and vector similarity search.
"#,
        },
        SeedFile {
            rel_path: "temporal/notify_legacy_2025_th.md",
            content: r#"---
title: ระบบแจ้งเตือน ตัวกลางส่งข้อความ RabbitMQ 3.9 (เวอร์ชันเก่า 2025)
date: 2025-01-15
status: deprecated
superseded_by: notify_migration_2026_th
tags: [deprecated, legacy, thai, notification]
---
# ระบบแจ้งเตือน ตัวกลางส่งข้อความ (2025)

ระบบแจ้งเตือน ใช้ RabbitMQ 3.9 เป็นตัวกลางส่งข้อความหลักสำหรับคิวแจ้งเตือนทั้งหมด
ในปี 2025 ระบบแจ้งเตือน ตัวกลางส่งข้อความ ทำงานผ่านคลัสเตอร์ RabbitMQ 3.9 และ AMQP โบรกเกอร์
ทุกบริการของ ระบบแจ้งเตือน ส่งข้อความผ่านตัวกลาง RabbitMQ 3.9 เสมอ
"#,
        },
        SeedFile {
            rel_path: "temporal/notify_migration_2026_th.md",
            content: r#"---
title: ระบบแจ้งเตือน ย้ายตัวกลางส่งข้อความไปใช้ NATS JetStream (2026 ปัจจุบัน)
date: 2026-04-10
status: active
tags: [active, migration, thai, notification]
---
# การย้ายระบบแจ้งเตือนสู่ NATS JetStream (2026)

2026-04-10: ระบบแจ้งเตือน ย้ายจาก RabbitMQ 3.9 ไปใช้ NATS JetStream เป็นตัวกลางส่งข้อความหลักแทนแล้ว
ระบบแจ้งเตือน เลิกใช้ RabbitMQ 3.9 เพื่อลดความหน่วงและรองรับสตรีมข้อความแบบทนทานบน NATS JetStream
"#,
        },
        SeedFile {
            rel_path: "temporal/router_legacy_2025.md",
            content: r#"---
title: InferenceRouter Local Serving Runtime (2025 Legacy)
date: 2025-02-05
status: deprecated
superseded_by: router_migration_2026
tags: [deprecated, legacy, serving, router]
---
# InferenceRouter Local Serving Runtime (2025)

InferenceRouter uses Flask WSGI with Gunicorn workers as its local serving runtime.
The InferenceRouter local serving runtime handles OpenAI proxy traffic via Flask WSGI threads.
Operators configure InferenceRouter local serving runtime timeouts inside Gunicorn config files.
"#,
        },
        SeedFile {
            rel_path: "temporal/router_migration_2026.md",
            content: r#"---
title: InferenceRouter Serving Runtime Migration to Axum Rust (2026 Active)
date: 2026-04-12
status: active
tags: [active, migration, serving, router]
---
# InferenceRouter Local Serving Runtime Migration (2026)

2026-04-12: InferenceRouter migrated from Flask WSGI to Axum Rust async proxy with vLLM upstream streaming as its local serving runtime.
InferenceRouter replaced Flask WSGI with Axum Rust for sub-millisecond routing overhead.
"#,
        },
        SeedFile {
            rel_path: "temporal/vector_legacy_2025_th.md",
            content: r#"---
title: ระบบจัดเก็บเวกเตอร์ โครงสร้างพื้นฐาน ChromaDB (2025 เก่า)
date: 2025-02-20
status: deprecated
superseded_by: vector_migration_2026_th
tags: [deprecated, legacy, thai, vector]
---
# ระบบจัดเก็บเวกเตอร์ เอนจินฝังข้อความ (2025)

ระบบจัดเก็บเวกเตอร์ ใช้ ChromaDB บนเซิร์ฟเวอร์ Python เป็นเอนจินฝังข้อความและดัชนีค้นหาหลัก
ในปี 2025 ระบบจัดเก็บเวกเตอร์ ทำงานร่วมกับ ChromaDB สำหรับจัดเก็บเวกเตอร์ทั้งหมด
การค้นหาใน ระบบจัดเก็บเวกเตอร์ พึ่งพาบริการ ChromaDB และฐานข้อมูลภายนอก
"#,
        },
        SeedFile {
            rel_path: "temporal/vector_migration_2026_th.md",
            content: r#"---
title: ระบบจัดเก็บเวกเตอร์ เปลี่ยนมาใช้ Pure-Rust Local Hash และ Qdrant (2026 ปัจจุบัน)
date: 2026-04-18
status: active
tags: [active, migration, thai, vector]
---
# การปรับปรุงระบบจัดเก็บเวกเตอร์ (2026)

2026-04-18: ระบบจัดเก็บเวกเตอร์ เปลี่ยนจาก ChromaDB เป็น Pure-Rust Local Hash และ Qdrant สำหรับเอนจินฝังข้อความและดัชนีค้นหาหลัก
ระบบจัดเก็บเวกเตอร์ เลิกใช้ ChromaDB เพื่อให้ทำงานออฟไลน์ได้ทันทีโดยไม่ต้องพึ่งพา Python
"#,
        },
        // --------------------------------------------------------------------
        // Category 3: Tight Proximity & Thai Compound (4 pairs x 2 docs = 8 docs)
        // Target docs place query terms tightly adjacent;
        // Decoy docs scatter the same words across long unrelated paragraphs
        // with higher raw term repetition to trap bag-of-words retrievers.
        // --------------------------------------------------------------------
        SeedFile {
            rel_path: "proximity/spdx_license_gate_target.md",
            content: r#"---
title: Zero-Taint SPDX License Gate Policy
date: 2026-03-20
tags: [compliance, spdx, license]
---
# Zero-Taint SPDX License Gate Policy

Our zero-taint SPDX license gate blocks copyleft builds automatically during release verification.
Only MIT, Apache-2.0, and BSD-3-Clause manifests pass the compliance check.
"#,
        },
        SeedFile {
            rel_path: "proximity/spdx_scattered_decoy.md",
            content: r#"---
title: Quarterly Operations and Facility Notes
date: 2026-03-21
tags: [operations, notes]
---
# Quarterly Operations and Facility Notes

Section one discusses laboratory air quality calibration where zero particulate drift and zero chemical taint measurements keep sensor benches clean after overnight maintenance runs and routine airflow inspections across floor three.

Section two records archival inventory exports using SPDX JSON manifests stored in cold tape lockers alongside SPDX checksum receipts and SPDX shipping labels for quarterly hardware warehouse audits across Bangkok branches.

Section three reviews building entry badge license renewals, security turnstile gate maintenance, concrete parking blocks repairs, temporary office builds scheduling, and copyleft poster printing rules for external conference booths.

Section four repeats zero calibration logs, taint alerts, license desk hours, gate timings, blocks inventory, builds calendar, and copyleft brochure notes for administrative staff.
"#,
        },
        SeedFile {
            rel_path: "proximity/thai_guest_token_target.md",
            content: r#"---
title: การจัดการสิทธิ์โทเคนแขกแบบจำกัดขอบเขต
date: 2026-03-22
tags: [thai, security, tokens]
---
# การจัดการสิทธิ์โทเคนแขกแบบจำกัดขอบเขต

ระบบรองรับ การจัดการสิทธิ์โทเคนแขกแบบจำกัดขอบเขต และแยกเนมสเปซ แบบ fail-closed เพื่อป้องกันการเข้าถึงข้อมูลข้ามโปรเจกต์
โทเคนแขกทุกใบมีวันหมดอายุและถูกจำกัดสิทธิ์เฉพาะเนมสเปซที่ได้รับอนุญาตเท่านั้น
"#,
        },
        SeedFile {
            rel_path: "proximity/thai_guest_token_decoy.md",
            content: r#"---
title: บันทึกการประชุมฝ่ายปฏิบัติการทั่วไปประจำไตรมาส
date: 2026-03-23
tags: [thai, operations]
---
# บันทึกการประชุมฝ่ายปฏิบัติการทั่วไป

หัวข้อแรกเป็นการทบทวน การจัดการสิทธิ์ การเบิกอุปกรณ์สำนักงาน การจัดการสิทธิ์ การจองห้องประชุม และการจัดการสิทธิ์ การใช้เครื่องพิมพ์สีในอาคารสำนักงานใหญ่ตลอดช่วงเดือนที่ผ่านมาโดยไม่มีข้อขัดข้องใดๆ

หัวข้อที่สองกล่าวถึงการต้อนรับผู้มาเยือนด้วยบัตร โทเคนแขก สำหรับเข้าออกประตูชั้นล่าง การพิมพ์ โทเคนแขก สำหรับงานสัมมนาประจำปี และการเก็บคืน โทเคนแขก ที่เคาน์เตอร์ประชาสัมพันธ์ในช่วงเย็นของทุกวันทำการ

หัวข้อที่สามสรุปแผนการจัดพื้นที่จอดรถ แบบจำกัดขอบเขต เฉพาะรถยนต์ไฟฟ้า การแบ่งโซน แบบจำกัดขอบเขต สำหรับรถขนส่งสินค้า และการแยก แยกเนมสเปซ เอกสารบัญชีของแผนกจัดซื้อกับแผนกบุคคลออกจากกันในตู้เอกสารกลาง
"#,
        },
        SeedFile {
            rel_path: "proximity/colbert_maxsim_target.md",
            content: r#"---
title: ColBERT MaxSim Late Interaction Reranker
date: 2026-03-24
tags: [rag, reranker, maxsim]
---
# ColBERT MaxSim Late Interaction Reranker

The ColBERT MaxSim late interaction reranker scores token proximity using per-token trigram Dice similarity and minimum contiguous span windows.
Tightly clustered query terms receive higher precision rankings than scattered keyword matches.
"#,
        },
        SeedFile {
            rel_path: "proximity/colbert_scattered_decoy.md",
            content: r#"---
title: Cluster Rack Cooling and Shift Schedule
date: 2026-03-25
tags: [hardware, schedule]
---
# Cluster Rack Cooling and Shift Schedule

During Tuesday hardware provisioning we installed ColBERT benchmark spreadsheets next to ColBERT rack labels while technicians reviewed late night chiller alarms and late shift handoff checklists across data hall B.

Midweek thermal validation tested MaxSim airflow sensors and MaxSim fan curves where operator interaction logs and customer interaction tickets tracked ambient humidity spikes inside aisle four racks.

Friday housekeeping compared reranker job queues, legacy reranker batch reports, authentication token expirations, physical proximity badges, and floor proximity alarms for building security teams.

Appendix notes summarize scores from temperature probes, token counts in billing CSVs, and proximity sensor calibration tables.
"#,
        },
        SeedFile {
            rel_path: "proximity/thai_ref_audit_target.md",
            content: r#"---
title: ระบบตรวจสอบการเปลี่ยนแปลงอ้างอิง
date: 2026-03-26
tags: [thai, audit, integrity]
---
# ระบบตรวจสอบการเปลี่ยนแปลงอ้างอิง

องค์กรใช้งาน ระบบตรวจสอบการเปลี่ยนแปลงอ้างอิง ด้วยลายนิ้วมือ SHA-256 เพื่อตรวจจับไฟล์ที่ถูกแก้ไขและยืนยันความถูกต้องของหลักฐานอ้างอิงก่อนสร้างดัชนีใหม่
"#,
        },
        SeedFile {
            rel_path: "proximity/thai_ref_audit_decoy.md",
            content: r#"---
title: รายงานสรุปงานธุรการประจำเดือน
date: 2026-03-27
tags: [thai, admin]
---
# รายงานสรุปงานธุรการประจำเดือน

ส่วนที่หนึ่งกล่าวถึง ระบบตรวจสอบ ความเรียบร้อยของเครื่องปรับอากาศ ระบบตรวจสอบ แสงสว่างในโถงทางเดิน และ ระบบตรวจสอบ ปริมาณกระดาษถ่ายเอกสารในห้องพัสดุประจำสัปดาห์อย่างละเอียดครบถ้วน

ส่วนที่สองบันทึกรายการ การเปลี่ยนแปลง ตารางเวลาเดินรถรับส่งพนักงาน การเปลี่ยนแปลง รายการอาหารกลางวัน และ การเปลี่ยนแปลง สถานที่จัดกิจกรรมสันทนาการประจำเดือนพฤษภาคมสำหรับพนักงานทุกฝ่าย

ส่วนที่สามรวบรวมเอกสาร อ้างอิง หมายเลขพัสดุไปรษณีย์ เอกสาร อ้างอิง ใบเสร็จค่าทางด่วน การเก็บ ลายนิ้วมือ ลงเวลาเข้างานที่ประตูหน้า และหมายเหตุรหัส SHA-256 ของแผ่นติดตั้งไดรเวอร์เครื่องพิมพ์เก่า
"#,
        },
        // --------------------------------------------------------------------
        // Category 4: Code Blast-Radius Source Files (4 Rust modules)
        // auth_guard.rs <- api_gateway.rs <- router_bootstrap.rs (2-hop transitive!)
        //               <- auth_guard_test.rs
        // --------------------------------------------------------------------
        SeedFile {
            rel_path: "code/auth_guard.rs",
            content: r#"//! Scoped bearer token verification guard for PanyaForge API routes.

pub struct TokenVerdict {
    pub valid: bool,
    pub namespace: String,
}

pub fn verify_scoped_bearer_token(raw_token: &str, expected_namespace: &str) -> TokenVerdict {
    let valid = raw_token.starts_with("pf_guest_") && !expected_namespace.is_empty();
    TokenVerdict {
        valid,
        namespace: expected_namespace.to_string(),
    }
}
"#,
        },
        SeedFile {
            rel_path: "code/api_gateway.rs",
            content: r#"//! HTTP and MCP secure query gateway calling auth_guard.

use crate::auth_guard::verify_scoped_bearer_token;

pub fn handle_secure_query(token: &str, namespace: &str, query: &str) -> String {
    let verdict = verify_scoped_bearer_token(token, namespace);
    if !verdict.valid {
        return "401 Unauthorized".to_string();
    }
    format!("ok:{}:{}", verdict.namespace, query)
}

pub fn register_secure_routes() -> (&'static str, &'static str) {
    let _route_bind = router.route("/api/v2/secure/query", handle_secure_query);
    let mcp_name = "panyaforge_secure_search";
    ("/api/v2/secure/query", mcp_name)
}
"#,
        },
        SeedFile {
            rel_path: "code/router_bootstrap.rs",
            content: r#"//! Top-level HTTP server bootstrap wiring the secure query handler.

use crate::api_gateway::handle_secure_query;

pub fn mount_secure_router(token: &str, query: &str) -> String {
    handle_secure_query(token, "benchmark", query)
}
"#,
        },
        SeedFile {
            rel_path: "code/auth_guard_test.rs",
            content: r#"//! Integration test suite covering auth_guard and api_gateway.

use crate::api_gateway::handle_secure_query;
use crate::auth_guard::verify_scoped_bearer_token;

pub fn test_verify_scoped_bearer_token_and_gateway() {
    let verdict = verify_scoped_bearer_token("pf_guest_demo", "benchmark");
    assert!(verdict.valid);
    let body = handle_secure_query("pf_guest_demo", "benchmark", "status");
    assert!(body.starts_with("ok:"));
}
"#,
        },
    ]
}

fn seed_bitemporal_memories(bench_paths: &StorePaths) -> Result<()> {
    let pairs = [
        (
            "PaymentService Legacy MongoDB 5.0",
            "PaymentService uses MongoDB 5.0 as its primary database engine.",
            "payment_legacy_2025.md",
            "PaymentService Active PostgreSQL 17",
            "2026-04-01: PaymentService migrated from MongoDB 5.0 to PostgreSQL 17 with pgvector.",
            "payment_migration_2026.md",
        ),
        (
            "ระบบแจ้งเตือน RabbitMQ 3.9 (2025)",
            "ระบบแจ้งเตือน ใช้ RabbitMQ 3.9 เป็นตัวกลางส่งข้อความหลัก",
            "notify_legacy_2025_th.md",
            "ระบบแจ้งเตือน NATS JetStream (2026)",
            "2026-04-10: ระบบแจ้งเตือน ย้ายจาก RabbitMQ 3.9 ไปใช้ NATS JetStream แทนแล้ว",
            "notify_migration_2026_th.md",
        ),
        (
            "InferenceRouter Legacy Flask WSGI",
            "InferenceRouter uses Flask WSGI with Gunicorn as local serving runtime.",
            "router_legacy_2025.md",
            "InferenceRouter Active Axum Rust",
            "2026-04-12: InferenceRouter migrated from Flask WSGI to Axum Rust async proxy with vLLM.",
            "router_migration_2026.md",
        ),
        (
            "ระบบจัดเก็บเวกเตอร์ ChromaDB (2025)",
            "ระบบจัดเก็บเวกเตอร์ ใช้ ChromaDB เป็นเอนจินฝังข้อความหลัก",
            "vector_legacy_2025_th.md",
            "ระบบจัดเก็บเวกเตอร์ Pure-Rust Local Hash (2026)",
            "2026-04-18: ระบบจัดเก็บเวกเตอร์ เปลี่ยนจาก ChromaDB เป็น Pure-Rust Local Hash และ Qdrant",
            "vector_migration_2026_th.md",
        ),
    ];

    for (old_title, old_content, old_ref, new_title, new_content, new_ref) in pairs {
        let old_mem = remember(
            bench_paths,
            RememberRequest {
                content: old_content.to_string(),
                title: Some(old_title.to_string()),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some(BENCH_NAMESPACE.to_string()),
                tags: vec!["deprecated".to_string(), "legacy".to_string()],
                source_agent: Some("benchmark_seeder".to_string()),
                source_ref: Some(old_ref.to_string()),
                importance: Some(0.4),
                ..RememberRequest::default()
            },
        )?;

        let _ = remember(
            bench_paths,
            RememberRequest {
                content: new_content.to_string(),
                title: Some(new_title.to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some(BENCH_NAMESPACE.to_string()),
                tags: vec!["active".to_string(), "migration".to_string()],
                source_agent: Some("benchmark_seeder".to_string()),
                source_ref: Some(new_ref.to_string()),
                importance: Some(0.95),
                supersedes: Some(old_mem.id),
                ..RememberRequest::default()
            },
        )?;
    }

    Ok(())
}

fn benchmark_cases() -> Vec<BenchmarkCaseSpec> {
    let mut cases = vec![
        // 4 Multi-Hop Bridge cases (EN + TH)
        BenchmarkCaseSpec {
            case_id: "mh_01_naga_krait",
            category: BenchmarkCategory::MultihopBridge,
            query: "What credential renewal cadence and hardware slot does Project NagaGateway depend on?",
            as_of: None,
            expected_docs: &["krait_vault", "naga_gateway"],
            second_hop_doc: Some("krait_vault"),
            preferred_pair: None,
            thematic_concepts: &[],
            answer_keywords: &["kraitvault", "ed25519", "14 days", "hsm-slot-7"],
        },
        BenchmarkCaseSpec {
            case_id: "mh_02_saifah_ruby_th",
            category: BenchmarkCategory::MultihopBridge,
            query: "โครงการสายฟ้า เชื่อมต่อระบบจัดเก็บข้อมูลลับผ่านพอร์ตและมาตรฐานการเข้ารหัสใด",
            as_of: None,
            expected_docs: &["ruby_vault_th", "project_saifah_th"],
            second_hop_doc: Some("ruby_vault_th"),
            preferred_pair: None,
            thematic_concepts: &[],
            answer_keywords: &["คลังข้อมูลทับทิม", "9443", "tls 1.3", "mtls"],
        },
        BenchmarkCaseSpec {
            case_id: "mh_03_orion_vega",
            category: BenchmarkCategory::MultihopBridge,
            query: "How does OrionScheduler handle failed batch fault recovery timing and dead-letter routing?",
            as_of: None,
            expected_docs: &["vega_relay", "orion_scheduler"],
            second_hop_doc: Some("vega_relay"),
            preferred_pair: None,
            thematic_concepts: &[],
            answer_keywords: &["vegarelay", "45 seconds", "dlq-saturn-9"],
        },
        BenchmarkCaseSpec {
            case_id: "mh_04_zephyr_shield",
            category: BenchmarkCategory::MultihopBridge,
            query: "Which privacy compliance profile masks personal data payloads entering ZephyrIngest?",
            as_of: None,
            expected_docs: &["chaophraya_shield", "zephyr_ingest"],
            second_hop_doc: Some("chaophraya_shield"),
            preferred_pair: None,
            thematic_concepts: &[],
            answer_keywords: &["chaophrayashield", "pdpa-strict-v2", "thai national"],
        },
        // 4 Bi-Temporal Belief Evolution cases (EN + TH)
        BenchmarkCaseSpec {
            case_id: "bt_01_payment_db",
            category: BenchmarkCategory::BitemporalEvolution,
            query: "What is the current PaymentService primary database engine?",
            as_of: None,
            expected_docs: &["payment_migration_2026"],
            second_hop_doc: None,
            preferred_pair: Some(("payment_migration_2026", "payment_legacy_2025")),
            thematic_concepts: &[],
            answer_keywords: &["postgresql 17", "pgvector", "paymentservice"],
        },
        BenchmarkCaseSpec {
            case_id: "bt_02_notify_broker_th",
            category: BenchmarkCategory::BitemporalEvolution,
            query: "ปัจจุบัน ระบบแจ้งเตือน ใช้ตัวกลางส่งข้อความอะไรเป็นหลัก",
            as_of: None,
            expected_docs: &["notify_migration_2026_th"],
            second_hop_doc: None,
            preferred_pair: Some(("notify_migration_2026_th", "notify_legacy_2025_th")),
            thematic_concepts: &[],
            answer_keywords: &["nats jetstream", "ระบบแจ้งเตือน"],
        },
        BenchmarkCaseSpec {
            case_id: "bt_03_router_runtime",
            category: BenchmarkCategory::BitemporalEvolution,
            query: "What local serving runtime does InferenceRouter currently run on?",
            as_of: None,
            expected_docs: &["router_migration_2026"],
            second_hop_doc: None,
            preferred_pair: Some(("router_migration_2026", "router_legacy_2025")),
            thematic_concepts: &[],
            answer_keywords: &["axum rust", "vllm", "inferencerouter"],
        },
        BenchmarkCaseSpec {
            case_id: "bt_04_vector_backend_th",
            category: BenchmarkCategory::BitemporalEvolution,
            query: "ปัจจุบัน ระบบจัดเก็บเวกเตอร์ ใช้เอนจินฝังข้อความและดัชนีค้นหาอะไร",
            as_of: None,
            expected_docs: &["vector_migration_2026_th"],
            second_hop_doc: None,
            preferred_pair: Some(("vector_migration_2026_th", "vector_legacy_2025_th")),
            thematic_concepts: &[],
            answer_keywords: &["local hash", "qdrant", "ระบบจัดเก็บเวกเตอร์"],
        },
        // 4 Tight Proximity & Thai Compound cases (EN + TH)
        BenchmarkCaseSpec {
            case_id: "px_01_spdx_gate",
            category: BenchmarkCategory::ProximityThaiCompound,
            query: "how zero-taint SPDX license gate blocks copyleft builds",
            as_of: None,
            expected_docs: &["spdx_license_gate_target"],
            second_hop_doc: None,
            preferred_pair: Some(("spdx_license_gate_target", "spdx_scattered_decoy")),
            thematic_concepts: &[],
            answer_keywords: &["zero-taint", "spdx", "apache-2.0", "mit"],
        },
        BenchmarkCaseSpec {
            case_id: "px_02_thai_guest_token",
            category: BenchmarkCategory::ProximityThaiCompound,
            query: "การจัดการสิทธิ์โทเคนแขกแบบจำกัดขอบเขต และแยกเนมสเปซ",
            as_of: None,
            expected_docs: &["thai_guest_token_target"],
            second_hop_doc: None,
            preferred_pair: Some(("thai_guest_token_target", "thai_guest_token_decoy")),
            thematic_concepts: &[],
            answer_keywords: &["fail-closed", "การจัดการสิทธิ์โทเคนแขกแบบจำกัดขอบเขต"],
        },
        BenchmarkCaseSpec {
            case_id: "px_03_colbert_maxsim",
            category: BenchmarkCategory::ProximityThaiCompound,
            query: "how ColBERT MaxSim late interaction reranker scores token proximity",
            as_of: None,
            expected_docs: &["colbert_maxsim_target"],
            second_hop_doc: None,
            preferred_pair: Some(("colbert_maxsim_target", "colbert_scattered_decoy")),
            thematic_concepts: &[],
            answer_keywords: &["colbert", "maxsim", "trigram", "proximity"],
        },
        BenchmarkCaseSpec {
            case_id: "px_04_thai_ref_audit",
            category: BenchmarkCategory::ProximityThaiCompound,
            query: "ระบบตรวจสอบการเปลี่ยนแปลงอ้างอิง ด้วยลายนิ้วมือ SHA-256",
            as_of: None,
            expected_docs: &["thai_ref_audit_target"],
            second_hop_doc: None,
            preferred_pair: Some(("thai_ref_audit_target", "thai_ref_audit_decoy")),
            thematic_concepts: &[],
            answer_keywords: &["ระบบตรวจสอบการเปลี่ยนแปลงอ้างอิง", "sha-256"],
        },
        // 4 Thematic Synthesis & Code Blast-Radius cases (EN + TH)
        BenchmarkCaseSpec {
            case_id: "tc_01_en_thematic_overview",
            category: BenchmarkCategory::ThematicAndCodeImpact,
            query: "Provide an architecture overview and summary of all platform security vault, database migration, license gate, and reranker pillars",
            as_of: None,
            expected_docs: &[
                "krait_vault",
                "payment_migration_2026",
                "spdx_license_gate_target",
                "colbert_maxsim_target",
            ],
            second_hop_doc: None,
            preferred_pair: None,
            thematic_concepts: &["kraitvault", "postgresql 17", "spdx", "maxsim"],
            answer_keywords: &["kraitvault", "postgresql", "spdx", "maxsim"],
        },
        BenchmarkCaseSpec {
            case_id: "tc_02_th_thematic_overview",
            category: BenchmarkCategory::ThematicAndCodeImpact,
            query: "สรุปภาพรวมสถาปัตยกรรมระบบทั้งหมด ทั้งคลังข้อมูลลับ การย้ายระบบแจ้งเตือน โทเคนแขก และการตรวจสอบอ้างอิง",
            as_of: None,
            expected_docs: &[
                "ruby_vault_th",
                "notify_migration_2026_th",
                "thai_guest_token_target",
                "thai_ref_audit_target",
            ],
            second_hop_doc: None,
            preferred_pair: None,
            thematic_concepts: &["คลังข้อมูลทับทิม", "nats jetstream", "fail-closed", "sha-256"],
            answer_keywords: &["คลังข้อมูลทับทิม", "nats", "โทเคน", "sha-256"],
        },
        BenchmarkCaseSpec {
            case_id: "tc_03_code_blast_radius_auth",
            category: BenchmarkCategory::ThematicAndCodeImpact,
            query: "What callers, transitive modules, HTTP routes, MCP tools, and tests are impacted if verify_scoped_bearer_token changes?",
            as_of: None,
            expected_docs: &[
                "auth_guard.rs",
                "api_gateway.rs",
                "router_bootstrap.rs",
                "auth_guard_test.rs",
            ],
            second_hop_doc: None,
            preferred_pair: None,
            thematic_concepts: &[
                "verify_scoped_bearer_token",
                "api_gateway",
                "router_bootstrap",
                "auth_guard_test",
                "/api/v2/secure/query",
                "panyaforge_secure_search",
            ],
            answer_keywords: &[
                "verify_scoped_bearer_token",
                "api_gateway",
                "router_bootstrap",
                "auth_guard_test",
                "/api/v2/secure/query",
                "panyaforge_secure_search",
            ],
        },
        BenchmarkCaseSpec {
            case_id: "tc_04_code_blast_radius_gateway",
            category: BenchmarkCategory::ThematicAndCodeImpact,
            query: "Which modules, routes, MCP tools, and tests break when modifying handle_secure_query in api_gateway?",
            as_of: None,
            expected_docs: &["api_gateway.rs", "router_bootstrap.rs", "auth_guard_test.rs"],
            second_hop_doc: None,
            preferred_pair: None,
            thematic_concepts: &[
                "handle_secure_query",
                "router_bootstrap",
                "auth_guard_test",
                "/api/v2/secure/query",
                "panyaforge_secure_search",
            ],
            answer_keywords: &[
                "handle_secure_query",
                "router_bootstrap",
                "auth_guard_test",
                "/api/v2/secure/query",
            ],
        },
    ];

    // Append 12 Phase 47 v5 cases across Categories 5, 6, and 7 (28 total cases).
    cases.extend(
        super::benchmark_v5_cases::benchmark_v5_cases()
            .into_iter()
            .map(|v5| BenchmarkCaseSpec {
                case_id: v5.case_id,
                category: v5.category,
                query: v5.query,
                as_of: v5.as_of,
                expected_docs: v5.expected_docs,
                second_hop_doc: v5.second_hop_doc,
                preferred_pair: v5.preferred_pair,
                thematic_concepts: v5.thematic_concepts,
                answer_keywords: v5.answer_keywords,
            }),
    );

    cases
}

// ============================================================================
// Benchmark Execution Environment & Superseded / Code-Impact Helpers
// ============================================================================

struct BenchArtifacts {
    superseded_doc_ids: HashSet<String>,
    raptor_tree: RaptorTree,
    code_impact: CodeImpactIndex,
    first_chunk_by_file_suffix: Vec<(String, BrainChunk)>,
    dual_graph: HippoDualGraph,
    synaptic_store: Option<SynapticWeightStore>,
    chunk_by_id: HashMap<String, BrainChunk>,
}

struct RetrievalOutput {
    hits: Vec<RagHit>,
    extra_context: Vec<String>,
}

fn setup_isolated_benchmark_store(bench_paths: &StorePaths, corpus_dir: &Path) -> Result<(usize, BenchArtifacts)> {
    bench_paths.ensure_dirs()?;
    fs::create_dir_all(corpus_dir)?;

    let seed_files = seed_corpus_files();
    for file in &seed_files {
        let target = corpus_dir.join(file.rel_path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target, file.content)
            .with_context(|| format!("failed to write benchmark seed file {}", target.display()))?;
    }

    for file in super::benchmark_v5_corpus::seed_v5_corpus_files() {
        let target = corpus_dir.join(file.rel_path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target, file.content).with_context(|| {
            format!("failed to write benchmark v5 seed file {}", target.display())
        })?;
    }

    // Seed bi-temporal memory supersession records before indexing.
    seed_bitemporal_memories(bench_paths)?;

    // Ingest only the seeded corpus files so all 8 architectures search the exact same documents.
    let ingest_cfg = BrainIngestConfig {
        namespace: BENCH_NAMESPACE.to_string(),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![corpus_dir.to_string_lossy().to_string()],
        redact_pii: false,
        force_reindex: true,
        ..BrainIngestConfig::default()
    };
    let ingest_report = ingest_brain(bench_paths, &ingest_cfg)?;
    canonicalize_benchmark_corpus_ids(bench_paths, corpus_dir)?;

    // Build all PanyaForge retrieval indexes genuinely.
    let _ = index_brain(bench_paths)?;
    let _ = build_graph_from_brain(bench_paths)?;
    let raptor_tree = build_and_save_raptor_tree(bench_paths)?;

    let docs = load_documents(bench_paths)?;
    let chunks = load_chunks(bench_paths)?;
    let code_impact = build_code_impact_from_brain_docs(&docs);
    save_code_impact(bench_paths, &code_impact)?;

    // Build Neuro-Hippocampal dual-graph, seed v5 standing rules & continual feedback, and train plasticity.
    let dual_graph = build_and_save_hippo_dual_graph(bench_paths)?;
    super::benchmark_v5_corpus::seed_v5_memories_and_plasticity(bench_paths, &docs, &chunks)?;
    let synaptic_store = load_synaptic_store(bench_paths)?;

    let superseded_doc_ids = collect_superseded_doc_ids(bench_paths, &docs, &chunks)?;

    let mut seen_doc_ids = HashSet::new();
    let mut first_chunk_by_file_suffix = Vec::new();
    let mut chunk_by_id: HashMap<String, BrainChunk> = HashMap::with_capacity(chunks.len());
    for chunk in chunks {
        chunk_by_id.insert(chunk.id.clone(), chunk.clone());
        let Some(ref src) = chunk.source_path else {
            continue;
        };
        if seen_doc_ids.insert(chunk.doc_id.clone()) {
            first_chunk_by_file_suffix.push((src.replace('\\', "/").to_lowercase(), chunk));
        }
    }

    let corpus_docs = docs.len().max(ingest_report.documents_total);
    Ok((
        corpus_docs,
        BenchArtifacts {
            superseded_doc_ids,
            raptor_tree,
            code_impact,
            first_chunk_by_file_suffix,
            dual_graph,
            synaptic_store,
            chunk_by_id,
        },
    ))
}

fn canonicalize_benchmark_corpus_ids(bench_paths: &StorePaths, corpus_dir: &Path) -> Result<()> {
    let corpus_prefix = fs::canonicalize(corpus_dir).unwrap_or_else(|_| corpus_dir.to_path_buf());
    let raw_prefix = corpus_dir.to_path_buf();

    let rel_from_source = |src: Option<&str>| -> Option<String> {
        let s = src?;
        let p = Path::new(s);
        let rel = p
            .strip_prefix(&corpus_prefix)
            .or_else(|_| p.strip_prefix(&raw_prefix))
            .ok()?;
        Some(rel.to_string_lossy().replace('\\', "/"))
    };

    let mut docs = load_documents(bench_paths)?;
    let mut id_map: HashMap<String, (String, String)> = HashMap::with_capacity(docs.len());
    for doc in &mut docs {
        if let Some(rel) = rel_from_source(doc.source_path.as_deref()) {
            let safe_key = rel.replace('/', "__");
            let new_id = format!("benchdoc:{safe_key}");
            let canonical_path = format!("benchmark/{rel}");
            id_map.insert(doc.id.clone(), (new_id.clone(), canonical_path.clone()));
            doc.id = new_id;
            doc.source_path = Some(canonical_path);
        }
    }
    docs.sort_by(|a, b| a.id.cmp(&b.id));

    let mut chunks = load_chunks(bench_paths)?;
    for chunk in &mut chunks {
        if let Some((new_doc_id, canonical_path)) = id_map.get(&chunk.doc_id) {
            chunk.doc_id = new_doc_id.clone();
            chunk.id = format!("benchchk:{}:{}", new_doc_id.trim_start_matches("benchdoc:"), chunk.chunk_index);
            chunk.source_path = Some(canonical_path.clone());
        }
    }
    chunks.sort_by(|a, b| a.doc_id.cmp(&b.doc_id).then_with(|| a.chunk_index.cmp(&b.chunk_index)));

    let mut docs_jsonl = String::new();
    for doc in &docs {
        docs_jsonl.push_str(&serde_json::to_string(doc)?);
        docs_jsonl.push('\n');
    }
    atomic_write(&bench_paths.brain.join("documents.jsonl"), docs_jsonl.as_bytes())?;

    let mut chunks_jsonl = String::new();
    for chunk in &chunks {
        chunks_jsonl.push_str(&serde_json::to_string(chunk)?);
        chunks_jsonl.push('\n');
    }
    atomic_write(&bench_paths.brain.join("chunks.jsonl"), chunks_jsonl.as_bytes())?;

    Ok(())
}

fn collect_superseded_doc_ids(
    bench_paths: &StorePaths,
    docs: &[BrainDocument],
    chunks: &[BrainChunk],
) -> Result<HashSet<String>> {
    let mut superseded = HashSet::new();
    let active_doc_ids: HashSet<&str> = docs
        .iter()
        .filter(|doc| {
            doc.metadata
                .get("fm_status")
                .is_some_and(|s| s.eq_ignore_ascii_case("active"))
        })
        .map(|doc| doc.id.as_str())
        .collect();

    // 1. Document frontmatter / tags signaling deprecation or supersession.
    for doc in docs {
        let status_deprecated = doc.metadata.get("fm_status").is_some_and(|s| {
            let low = s.trim().to_ascii_lowercase();
            matches!(low.as_str(), "deprecated" | "superseded" | "archived")
        });
        let has_superseded_by = doc
            .metadata
            .get("fm_superseded_by")
            .is_some_and(|s| !s.trim().is_empty());
        let tagged_deprecated = doc.tags.iter().any(|t| {
            let low = t.trim().to_ascii_lowercase();
            low == "deprecated" || low == "superseded"
        });
        if status_deprecated || has_superseded_by || tagged_deprecated {
            superseded.insert(doc.id.clone());
        }
    }

    // 2. Bi-temporal knowledge graph edges marked FactStatus::Superseded.
    if let Some(snapshot) = load_graph_snapshot_scoped(bench_paths, None)? {
        let analysis = analyze_bitemporal_graph(&snapshot);
        let chunk_to_doc: HashMap<&str, &str> = chunks
            .iter()
            .map(|c| (c.id.as_str(), c.doc_id.as_str()))
            .collect();
        let edge_by_id: HashMap<&str, &crate::brain::types::GraphEdge> = snapshot
            .edges
            .iter()
            .map(|e| (e.id.as_str(), e))
            .collect();

        for fact in &analysis.facts {
            if fact.status != FactStatus::Superseded {
                continue;
            }
            let Some(edge) = edge_by_id.get(fact.edge_id.as_str()) else {
                continue;
            };
            for chunk_id in &edge.source_chunk_ids {
                let Some(&doc_id) = chunk_to_doc.get(chunk_id.as_str()) else {
                    continue;
                };
                if !active_doc_ids.contains(doc_id) {
                    superseded.insert(doc_id.to_string());
                }
            }
        }
    }

    // 3. Bi-temporal memory supersession chains mapped back to referenced corpus documents.
    let memories = load_all_memories(bench_paths)?;
    let superseded_mem_ids: HashSet<&str> = memories
        .iter()
        .filter_map(|m| m.supersedes.as_deref())
        .collect();
    for mem in &memories {
        if !superseded_mem_ids.contains(mem.id.as_str()) {
            continue;
        }
        let Some(ref src_ref) = mem.source_ref else {
            continue;
        };
        let needle = src_ref.trim().to_lowercase();
        if needle.is_empty() {
            continue;
        }
        for doc in docs {
            if active_doc_ids.contains(doc.id.as_str()) {
                continue;
            }
            let path_matches = doc
                .source_path
                .as_deref()
                .is_some_and(|p| p.to_lowercase().contains(&needle));
            let title_matches = doc.title.to_lowercase().contains(&needle);
            if path_matches || title_matches {
                superseded.insert(doc.id.clone());
            }
        }
    }

    Ok(superseded)
}

fn execute_architecture(
    bench_paths: &StorePaths,
    arch: BenchmarkArchitecture,
    query: &str,
    as_of: Option<&str>,
    top_k: usize,
    artifacts: &BenchArtifacts,
) -> Result<RetrievalOutput> {
    match arch {
        BenchmarkArchitecture::Bm25Plain => {
            let req = RagQueryRequest {
                query: query.to_string(),
                mode: RetrievalMode::Bm25,
                top_k,
                recency_boost: false,
                ..RagQueryRequest::default()
            };
            let resp = query_rag_scoped(bench_paths, &req, None)?;
            Ok(RetrievalOutput {
                hits: resp.hits,
                extra_context: Vec::new(),
            })
        }
        BenchmarkArchitecture::DenseVector => {
            let req = RagQueryRequest {
                query: query.to_string(),
                mode: RetrievalMode::Vector,
                top_k,
                recency_boost: false,
                ..RagQueryRequest::default()
            };
            let resp = query_rag_scoped(bench_paths, &req, None)?;
            Ok(RetrievalOutput {
                hits: resp.hits,
                extra_context: Vec::new(),
            })
        }
        BenchmarkArchitecture::NaiveHybridRrf => {
            let req = RagQueryRequest {
                query: query.to_string(),
                mode: RetrievalMode::Hybrid,
                top_k,
                recency_boost: false,
                ..RagQueryRequest::default()
            };
            let resp = query_rag_scoped(bench_paths, &req, None)?;
            Ok(RetrievalOutput {
                hits: resp.hits,
                extra_context: Vec::new(),
            })
        }
        BenchmarkArchitecture::GraphragStandard => {
            let req = GraphQueryRequest {
                query: query.to_string(),
                mode: "hybrid".to_string(),
                top_k,
                max_hops: 2,
                ..GraphQueryRequest::default()
            };
            let resp = query_graphrag(bench_paths, &req)?;
            let mut extra = Vec::new();
            if !resp.synthesis_en.trim().is_empty() {
                extra.push(resp.synthesis_en);
            }
            if !resp.synthesis_th.trim().is_empty() {
                extra.push(resp.synthesis_th);
            }
            for comm in resp.matched_communities.into_iter().take(3) {
                if !comm.summary_en.trim().is_empty() {
                    extra.push(comm.summary_en);
                }
                if !comm.summary_th.trim().is_empty() {
                    extra.push(comm.summary_th);
                }
            }
            Ok(RetrievalOutput {
                hits: resp.supporting_chunks,
                extra_context: extra,
            })
        }
        BenchmarkArchitecture::HipporagPpr => {
            let req = GraphQueryRequest {
                query: query.to_string(),
                mode: "local".to_string(),
                top_k,
                max_hops: 2,
                ..GraphQueryRequest::default()
            };
            let resp = query_graphrag(bench_paths, &req)?;
            let mut extra = Vec::new();
            if !resp.synthesis_en.trim().is_empty() {
                extra.push(resp.synthesis_en);
            }
            if !resp.synthesis_th.trim().is_empty() {
                extra.push(resp.synthesis_th);
            }
            Ok(RetrievalOutput {
                hits: resp.supporting_chunks,
                extra_context: extra,
            })
        }
        BenchmarkArchitecture::HipporagV2 => {
            let out = super::benchmark_v5_runners::run_hipporag_v2_faithful(
                &artifacts.dual_graph,
                query,
                top_k,
                &artifacts.chunk_by_id,
            )?;
            Ok(RetrievalOutput {
                hits: out.hits,
                extra_context: out.extra_context,
            })
        }
        BenchmarkArchitecture::HipporagV3Predicted => {
            let out = super::benchmark_v5_runners::run_hipporag_v3_predicted(
                &artifacts.dual_graph,
                query,
                top_k,
                &artifacts.chunk_by_id,
            )?;
            Ok(RetrievalOutput {
                hits: out.hits,
                extra_context: out.extra_context,
            })
        }
        BenchmarkArchitecture::PanyaforgeFullStack => {
            execute_panyaforge_full_stack(bench_paths, query, as_of, top_k, artifacts)
        }
    }
}

fn push_unique_context(extra_context: &mut Vec<String>, entry: String) {
    if !entry.trim().is_empty() && !extra_context.contains(&entry) {
        extra_context.push(entry);
    }
}

fn fuse_ranked_hits_weighted_rrf(
    primary_hits: Vec<RagHit>,
    primary_weight: f64,
    secondary_hits: Vec<RagHit>,
    secondary_weight: f64,
) -> Vec<RagHit> {
    const RRF_K: f64 = 6.0;
    let mut fused_by_doc: HashMap<String, (f64, RagHit)> = HashMap::new();

    let mut accumulate = |hits: Vec<RagHit>, weight: f64| {
        let mut seen_in_list: HashSet<String> = HashSet::new();
        let mut doc_rank = 0usize;
        for hit in hits {
            if !seen_in_list.insert(hit.chunk.doc_id.clone()) {
                continue;
            }
            doc_rank += 1;
            let contrib = weight / (RRF_K + doc_rank as f64);
            let doc_id = hit.chunk.doc_id.clone();
            match fused_by_doc.get_mut(&doc_id) {
                Some((total_score, existing)) => {
                    *total_score += contrib;
                    existing.bm25_score = existing.bm25_score.max(hit.bm25_score);
                    existing.vector_score = existing.vector_score.max(hit.vector_score);
                    existing.graph_score = existing.graph_score.max(hit.graph_score);
                    for term in hit.matched_terms {
                        if !existing.matched_terms.contains(&term) {
                            existing.matched_terms.push(term);
                        }
                    }
                }
                None => {
                    fused_by_doc.insert(doc_id, (contrib, hit));
                }
            }
        }
    };

    accumulate(primary_hits, primary_weight);
    accumulate(secondary_hits, secondary_weight);

    let mut fused: Vec<RagHit> = fused_by_doc
        .into_values()
        .map(|(score, mut hit)| {
            hit.score = score;
            hit
        })
        .collect();

    fused.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.chunk.id.cmp(&b.chunk.id))
    });
    fused
}

fn execute_panyaforge_full_stack(
    bench_paths: &StorePaths,
    query: &str,
    as_of: Option<&str>,
    top_k: usize,
    artifacts: &BenchArtifacts,
) -> Result<RetrievalOutput> {
    // 0. Run Neuro-Hippocampal Wave-2 Inhibitory Multi-Resolution PPR + CA3 Completion +
    //    Hebbian Synaptic Plasticity + Bi-Temporal `as_of` + Causal ADR Lineage + Standing Rules.
    let neuro = super::benchmark_v5_runners::run_panyaforge_v5_neuro_hippo(
        bench_paths,
        &artifacts.dual_graph,
        artifacts.synaptic_store.as_ref(),
        query,
        as_of,
        top_k,
        &artifacts.chunk_by_id,
    )?;

    // For bi-temporal time-travel queries (`as_of.is_some()`), return the Wave-2
    // time-rewound results directly so timeless BM25/Agentic retrieval cannot bleed
    // post-cutoff documents into historical beliefs.
    if as_of.is_some() {
        let mut hits = neuro.hits;
        hits.truncate(top_k);
        for (idx, hit) in hits.iter_mut().enumerate() {
            let rank = idx + 1;
            hit.rank = rank;
            hit.citation_id = format!("[{rank}]");
        }
        return Ok(RetrievalOutput {
            hits,
            extra_context: neuro.extra_context,
        });
    }

    // 1. Multi-hop Agentic PRF + Knowledge Graph bridge traversal + ColBERT MaxSim reranking + RAPTOR.
    let expanded_k = top_k.saturating_mul(2).max(10);
    let agentic_req = AgenticRagRequest {
        query: query.to_string(),
        top_k: expanded_k,
        max_hops: 2,
        namespace: None,
        max_context_tokens: 2_048,
        use_maxsim_rerank: true,
        use_raptor_context: true,
    };
    let agentic_resp = retrieve_agentic_multihop(bench_paths, &agentic_req, None)?;
    let mut agentic_hits = agentic_resp.hits;
    apply_freshness_rerank(&mut agentic_hits, &artifacts.superseded_doc_ids);

    // Weighted RRF fusion (0.58 Neuro-Hippocampal Wave-2 + 0.42 Agentic MaxSim) with a light
    // plasticity-aware proximity-span tie-breaker preserves learned Hebbian LTP/LTD rankings
    // and Wave-2 bridges while retaining late-interaction tight-span precision.
    let mut hits = fuse_ranked_hits_weighted_rrf(neuro.hits, 0.58, agentic_hits, 0.42);
    let q_tokens = crate::rag::tokenizer::tokenize(query);
    for hit in &mut hits {
        let doc_tokens = crate::rag::tokenizer::tokenize(&hit.chunk.text);
        let prox = crate::rag::reranker::proximity_span_score(&q_tokens, &doc_tokens);
        if prox.is_finite() && prox > 0.0 {
            let pid = format!("passage:{}", hit.chunk.id);
            let is_ltd_depressed = artifacts.synaptic_store.as_ref().is_some_and(|store| {
                store.edges.values().any(|rec| {
                    (rec.node_a == pid || rec.node_b == pid) && rec.multiplier < 0.95
                })
            });
            if !is_ltd_depressed {
                hit.score += 0.015 * prox;
            }
        }
    }
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.chunk.id.cmp(&b.chunk.id))
    });

    // 2. Bi-temporal belief-revision freshness reranking (0.65x demotion on superseded docs).
    apply_freshness_rerank(&mut hits, &artifacts.superseded_doc_ids);

    let mut extra_context = Vec::new();
    for entry in neuro.extra_context {
        push_unique_context(&mut extra_context, entry);
    }
    for entry in agentic_resp.raptor_summaries {
        push_unique_context(&mut extra_context, entry);
    }

    // 3. Collapsed-tree RAPTOR macro summary enrichment for broad cross-document synthesis.
    let raptor_resp = query_raptor_tree_scoped(
        &artifacts.raptor_tree,
        query,
        MAX_RAPTOR_BENCH_SUMMARIES,
        None,
        None,
    )?;
    push_unique_context(&mut extra_context, raptor_resp.summary_context);
    for r_hit in raptor_resp.hits {
        let entry = format!("{}: {}", r_hit.node.title, r_hit.node.summary);
        push_unique_context(&mut extra_context, entry);
    }

    // 4. Multi-language Code Impact reverse-BFS blast-radius augmentation when the query
    //    references any indexed code symbol or source file.
    if let Some(target) = detect_code_impact_target(query, &artifacts.code_impact) {
        let blast = compute_blast_radius(&artifacts.code_impact, &target, 3);
        if !blast.resolved_files.is_empty() {
            let mut impact_summary = String::new();
            let _ = writeln!(impact_summary, "{}", blast.summary_en);
            if !blast.direct_callers.is_empty() {
                let _ = writeln!(
                    impact_summary,
                    "Direct callers: {}",
                    blast.direct_callers.join(", ")
                );
            }
            if !blast.transitive_impacted_files.is_empty() {
                let _ = writeln!(
                    impact_summary,
                    "Transitive impacted files: {}",
                    blast.transitive_impacted_files.join(", ")
                );
            }
            if !blast.impacted_tests.is_empty() {
                let _ = writeln!(
                    impact_summary,
                    "Impacted tests: {}",
                    blast.impacted_tests.join(", ")
                );
            }
            if !blast.impacted_routes.is_empty() {
                let _ = writeln!(
                    impact_summary,
                    "Impacted routes: {}",
                    blast.impacted_routes.join(", ")
                );
            }
            if !blast.impacted_mcp_tools.is_empty() {
                let _ = writeln!(
                    impact_summary,
                    "Impacted MCP tools: {}",
                    blast.impacted_mcp_tools.join(", ")
                );
            }
            extra_context.push(impact_summary);

            // Promote impacted code files discovered by reverse BFS into the candidate hits.
            let mut impacted_paths: Vec<(&str, f64)> = Vec::new();
            for f in &blast.resolved_files {
                impacted_paths.push((f.as_str(), 0.92));
            }
            for f in &blast.direct_callers {
                impacted_paths.push((f.as_str(), 0.86));
            }
            for f in &blast.transitive_impacted_files {
                impacted_paths.push((f.as_str(), 0.82));
            }
            for f in &blast.impacted_tests {
                impacted_paths.push((f.as_str(), 0.80));
            }

            let existing_doc_ids: HashSet<String> =
                hits.iter().map(|h| h.chunk.doc_id.clone()).collect();
            let mut added_doc_ids: HashSet<String> = HashSet::new();

            for (impacted_file, boost_score) in impacted_paths {
                let norm = impacted_file.replace('\\', "/").to_lowercase();
                if let Some((_, chunk)) = artifacts
                    .first_chunk_by_file_suffix
                    .iter()
                    .find(|(path_low, _)| path_low.ends_with(&norm) || norm.ends_with(path_low))
                {
                    if existing_doc_ids.contains(&chunk.doc_id) {
                        if let Some(existing) =
                            hits.iter_mut().find(|h| h.chunk.doc_id == chunk.doc_id)
                        {
                            existing.score = existing.score.max(boost_score);
                        }
                    } else if added_doc_ids.insert(chunk.doc_id.clone()) {
                        hits.push(RagHit {
                            rank: hits.len() + 1,
                            chunk: chunk.clone(),
                            score: boost_score,
                            bm25_score: 0.0,
                            vector_score: 0.0,
                            graph_score: boost_score,
                            citation_id: format!("[{}]", hits.len() + 1),
                            matched_terms: vec![target.clone()],
                        });
                    }
                }
            }

            hits.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.chunk.id.cmp(&b.chunk.id))
            });
        }
    }

    hits.truncate(top_k);
    for (idx, hit) in hits.iter_mut().enumerate() {
        let rank = idx + 1;
        hit.rank = rank;
        hit.citation_id = format!("[{rank}]");
    }

    Ok(RetrievalOutput {
        hits,
        extra_context,
    })
}

fn detect_code_impact_target(query: &str, code_impact: &CodeImpactIndex) -> Option<String> {
    let query_lower = query.to_lowercase();
    let mut best_symbol: Option<&str> = None;
    for sym in &code_impact.symbols {
        if sym.name.len() < MIN_CODE_SYMBOL_LEN {
            continue;
        }
        if query_lower.contains(&sym.name.to_lowercase()) {
            let replace = best_symbol.is_none_or(|prev| sym.name.len() > prev.len());
            if replace {
                best_symbol = Some(sym.name.as_str());
            }
        }
    }
    if let Some(sym) = best_symbol {
        return Some(sym.to_string());
    }

    for file in &code_impact.files_indexed {
        let Some(fname) = Path::new(file).file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.len() >= MIN_CODE_SYMBOL_LEN && query_lower.contains(&fname.to_lowercase()) {
            return Some(file.clone());
        }
    }
    None
}

// ============================================================================
// Deterministic Metric Computation
// ============================================================================

#[inline]
fn clamp_unit(v: f64) -> f64 {
    if v.is_finite() {
        let clamped = v.clamp(0.0, 1.0);
        if clamped == 0.0 {
            0.0
        } else {
            clamped
        }
    } else {
        0.0
    }
}

#[inline]
fn round3(v: f64) -> f64 {
    if v.is_finite() {
        let r = (v * 1_000.0).round() / 1_000.0;
        if r == 0.0 {
            0.0
        } else {
            r
        }
    } else {
        0.0
    }
}

#[inline]
fn round4(v: f64) -> f64 {
    if v.is_finite() {
        let r = (v * 10_000.0).round() / 10_000.0;
        if r == 0.0 {
            0.0
        } else {
            r
        }
    } else {
        0.0
    }
}

fn hit_matches_doc_stem(hit: &RagHit, stem: &str) -> bool {
    let needle = stem.trim().to_lowercase();
    if needle.is_empty() {
        return false;
    }
    if hit
        .chunk
        .source_path
        .as_deref()
        .is_some_and(|src| src.replace('\\', "/").to_lowercase().contains(&needle))
    {
        return true;
    }
    hit.chunk.doc_id.to_lowercase().contains(&needle)
        || hit.chunk.doc_title.to_lowercase().contains(&needle)
}

fn hit_display_doc_id(hit: &RagHit) -> String {
    hit.chunk
        .source_path
        .as_deref()
        .and_then(|src| Path::new(src).file_name())
        .and_then(|s| s.to_str())
        .map_or_else(|| hit.chunk.doc_id.clone(), ToString::to_string)
}

fn first_rank_of_stem(hits: &[RagHit], stem: &str) -> Option<usize> {
    let mut seen_docs = HashSet::new();
    let mut doc_rank = 0usize;
    for hit in hits {
        if !seen_docs.insert(hit.chunk.doc_id.as_str()) {
            continue;
        }
        doc_rank += 1;
        if hit_matches_doc_stem(hit, stem) {
            return Some(doc_rank);
        }
    }
    None
}

fn compute_retrieval_metrics(hits: &[RagHit], expected_docs: &[&str], top_k: usize) -> (f64, f64, f64) {
    if expected_docs.is_empty() {
        return (0.0, 0.0, 0.0);
    }

    let mut dedup_hits: Vec<&RagHit> = Vec::with_capacity(top_k);
    let mut seen_docs: HashSet<&str> = HashSet::new();
    for hit in hits {
        if dedup_hits.len() >= top_k {
            break;
        }
        if seen_docs.insert(hit.chunk.doc_id.as_str()) {
            dedup_hits.push(hit);
        }
    }

    let mut matched_expected: HashSet<usize> = HashSet::new();
    let mut first_rel_rank: Option<usize> = None;
    let mut dcg = 0.0f64;

    for (idx, hit) in dedup_hits.iter().enumerate() {
        let mut is_rel = false;
        for (exp_idx, stem) in expected_docs.iter().enumerate() {
            if hit_matches_doc_stem(hit, stem) {
                is_rel |= matched_expected.insert(exp_idx);
            }
        }
        if is_rel {
            let rank = idx + 1;
            if first_rel_rank.is_none() {
                first_rel_rank = Some(rank);
            }
            dcg += 1.0 / ((rank as f64) + 1.0).log2();
        }
    }

    let ideal_count = expected_docs.len().min(top_k);
    let mut idcg = 0.0f64;
    for idx in 0..ideal_count {
        let rank = idx + 1;
        idcg += 1.0 / ((rank as f64) + 1.0).log2();
    }

    let recall = clamp_unit(matched_expected.len() as f64 / expected_docs.len() as f64);
    let mrr = first_rel_rank.map_or(0.0, |r| clamp_unit(1.0 / r as f64));
    let ndcg = if idcg > 0.0 {
        clamp_unit(dcg / idcg)
    } else {
        0.0
    };

    (recall, mrr, ndcg)
}

fn combined_evidence_lower(output: &RetrievalOutput, top_k: usize) -> String {
    let mut buf = String::new();
    for hit in output.hits.iter().take(top_k) {
        buf.push_str(&hit.chunk.doc_title);
        buf.push('\n');
        if let Some(ref src) = hit.chunk.source_path {
            buf.push_str(src);
            buf.push('\n');
        }
        buf.push_str(&hit.chunk.text);
        buf.push('\n');
    }
    for ctx in &output.extra_context {
        buf.push_str(ctx);
        buf.push('\n');
    }
    buf.to_lowercase()
}

fn keyword_coverage(evidence_lower: &str, keywords: &[&str]) -> f64 {
    if keywords.is_empty() {
        return 0.0;
    }
    let matched = keywords
        .iter()
        .filter(|kw| {
            let needle = kw.trim().to_lowercase();
            !needle.is_empty() && evidence_lower.contains(&needle)
        })
        .count();
    clamp_unit(matched as f64 / keywords.len() as f64)
}

fn compute_category_hit(
    case: &BenchmarkCaseSpec,
    output: &RetrievalOutput,
    evidence_lower: &str,
    top_k: usize,
) -> f64 {
    let top_slice = &output.hits[..output.hits.len().min(top_k)];
    match case.category {
        BenchmarkCategory::MultihopBridge | BenchmarkCategory::AssociativeSynonymMultihop => {
            let Some(second_hop) = case.second_hop_doc else {
                return 0.0;
            };
            if first_rank_of_stem(top_slice, second_hop).is_some() {
                1.0
            } else {
                0.0
            }
        }
        BenchmarkCategory::BitemporalEvolution
        | BenchmarkCategory::ProximityThaiCompound
        | BenchmarkCategory::ContinualConflictRevision => {
            let Some((preferred, unwanted)) = case.preferred_pair else {
                return 0.0;
            };
            let pref_rank = first_rank_of_stem(top_slice, preferred);
            let bad_rank = first_rank_of_stem(top_slice, unwanted);
            match (pref_rank, bad_rank) {
                (Some(p), Some(b)) if p < b => 1.0,
                (Some(_), None) => 1.0,
                _ => 0.0,
            }
        }
        BenchmarkCategory::ThematicAndCodeImpact
        | BenchmarkCategory::AnticipatoryCausalSynthesis => {
            keyword_coverage(evidence_lower, case.thematic_concepts)
        }
    }
}

fn percentile_ms(samples: &[f64], pct: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(f64::total_cmp);
    let rank = ((pct / 100.0) * (sorted.len() as f64)).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    round4(sorted[idx])
}

fn mean_slice(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sum: f64 = values.iter().copied().sum();
    clamp_unit(sum / values.len() as f64)
}

// ============================================================================
// Public API Functions
// ============================================================================

/// Returns the canonical path to the persisted latest benchmark report
/// (`<store>/evals/latest_benchmark.json`).
fn latest_benchmark_path(paths: &StorePaths) -> PathBuf {
    paths.evals.join(LATEST_BENCHMARK_FILE)
}

fn reject_symlink_path(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!("refusing to access symlink path {}", path.display());
            }
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(|| format!("failed to inspect path {}", path.display())),
    }
}

/// Runs PanyaForge's reproducible 8-architecture Beyond-Paper v5 benchmark harness
/// inside an isolated temporary store (never touching `paths.brain`), computes
/// deterministic retrieval, multi-hop, bi-temporal, proximity, thematic,
/// associative/CA3, continual-conflict, anticipatory-causal, faithfulness, and
/// latency metrics, and optionally saves the report atomically to
/// `paths.evals/latest_benchmark.json`.
pub fn run_beyond_paper_benchmark(
    paths: &StorePaths,
    cfg: BenchmarkConfig,
) -> Result<BeyondPaperBenchmarkReport> {
    if cfg.save_report {
        reject_symlink_path(&paths.evals)?;
        reject_symlink_path(&latest_benchmark_path(paths))?;
    }
    let effective_top_k = cfg.top_k.clamp(MIN_BENCH_TOP_K, MAX_BENCH_TOP_K);
    let temp_dir = TempBenchDir::new()?;
    let bench_paths = StorePaths::from_root(temp_dir.path().join("store"));
    let corpus_dir = temp_dir.path().join("corpus");

    let (corpus_docs, artifacts) = setup_isolated_benchmark_store(&bench_paths, &corpus_dir)?;
    let cases = benchmark_cases();
    let total_cases = cases.len();

    let mut arch_metrics_list: Vec<ArchitectureMetrics> = Vec::with_capacity(8);
    let mut all_outcomes: Vec<BenchmarkCaseOutcome> = if cfg.include_case_details {
        Vec::with_capacity(total_cases * 8)
    } else {
        Vec::new()
    };
    let mut cat_scores: HashMap<(BenchmarkCategory, BenchmarkArchitecture), Vec<f64>> =
        HashMap::new();

    for arch in BenchmarkArchitecture::all() {
        let mut recalls = Vec::with_capacity(total_cases);
        let mut mrrs = Vec::with_capacity(total_cases);
        let mut ndcgs = Vec::with_capacity(total_cases);
        let mut multihop_hits = Vec::new();
        let mut temporal_hits = Vec::new();
        let mut proximity_hits = Vec::new();
        let mut thematic_hits = Vec::new();
        let mut assoc_hits = Vec::new();
        let mut continual_hits = Vec::new();
        let mut causal_hits = Vec::new();
        let mut faithfulness_scores = Vec::with_capacity(total_cases);
        let mut latencies_ms = Vec::with_capacity(total_cases);

        let case_results: Vec<_> = cases
            .par_iter()
            .map(|case| -> Result<_> {
                let started = Instant::now();
                let output = execute_architecture(
                    &bench_paths,
                    arch,
                    case.query,
                    case.as_of,
                    effective_top_k,
                    &artifacts,
                )?;
                let latency_ms = started.elapsed().as_secs_f64() * 1_000.0;
                let (recall, mrr, ndcg) =
                    compute_retrieval_metrics(&output.hits, case.expected_docs, effective_top_k);
                let evidence_lower = combined_evidence_lower(&output, effective_top_k);
                let category_hit =
                    compute_category_hit(case, &output, &evidence_lower, effective_top_k);
                let faithfulness = keyword_coverage(&evidence_lower, case.answer_keywords);
                let outcome = cfg.include_case_details.then(|| {
                    let top_doc_ids = output
                        .hits
                        .iter()
                        .take(effective_top_k)
                        .map(hit_display_doc_id)
                        .collect();
                    BenchmarkCaseOutcome {
                        case_id: case.case_id.to_string(),
                        category: case.category,
                        query: case.query.to_string(),
                        architecture: arch,
                        recall_at_5: round4(recall),
                        mrr: round4(mrr),
                        ndcg_at_5: round4(ndcg),
                        category_hit: round4(category_hit),
                        latency_ms: round4(latency_ms),
                        top_doc_ids,
                    }
                });
                Ok((
                    case.category,
                    latency_ms,
                    recall,
                    mrr,
                    ndcg,
                    category_hit,
                    faithfulness,
                    outcome,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        for (category, latency_ms, recall, mrr, ndcg, category_hit, faithfulness, outcome) in
            case_results
        {
            latencies_ms.push(latency_ms);
            recalls.push(recall);
            mrrs.push(mrr);
            ndcgs.push(ndcg);
            faithfulness_scores.push(faithfulness);

            match category {
                BenchmarkCategory::MultihopBridge => multihop_hits.push(category_hit),
                BenchmarkCategory::BitemporalEvolution => temporal_hits.push(category_hit),
                BenchmarkCategory::ProximityThaiCompound => proximity_hits.push(category_hit),
                BenchmarkCategory::ThematicAndCodeImpact => thematic_hits.push(category_hit),
                BenchmarkCategory::AssociativeSynonymMultihop => assoc_hits.push(category_hit),
                BenchmarkCategory::ContinualConflictRevision => continual_hits.push(category_hit),
                BenchmarkCategory::AnticipatoryCausalSynthesis => causal_hits.push(category_hit),
            }
            cat_scores
                .entry((category, arch))
                .or_default()
                .push(category_hit);

            if let Some(item) = outcome {
                all_outcomes.push(item);
            }
        }

        let recall_at_5 = round4(mean_slice(&recalls));
        let mrr = round4(mean_slice(&mrrs));
        let ndcg_at_5 = round4(mean_slice(&ndcgs));
        let multihop_accuracy = round4(mean_slice(&multihop_hits));
        let temporal_freshness_accuracy = round4(mean_slice(&temporal_hits));
        let proximity_precision = round4(mean_slice(&proximity_hits));
        let thematic_coverage = round4(mean_slice(&thematic_hits));
        let associative_synonym_accuracy = round4(mean_slice(&assoc_hits));
        let continual_conflict_accuracy = round4(mean_slice(&continual_hits));
        let anticipatory_causal_accuracy = round4(mean_slice(&causal_hits));
        let faithfulness = round4(mean_slice(&faithfulness_scores));
        let p50_latency_ms = percentile_ms(&latencies_ms, 50.0);
        let p95_latency_ms = percentile_ms(&latencies_ms, 95.0);

        let overall_score = round4(clamp_unit(
            0.15 * recall_at_5
                + 0.12 * mrr
                + 0.12 * ndcg_at_5
                + 0.09 * multihop_accuracy
                + 0.09 * temporal_freshness_accuracy
                + 0.07 * proximity_precision
                + 0.08 * thematic_coverage
                + 0.09 * associative_synonym_accuracy
                + 0.10 * continual_conflict_accuracy
                + 0.09 * anticipatory_causal_accuracy,
        ));

        arch_metrics_list.push(ArchitectureMetrics {
            architecture: arch,
            label: arch.display_name().to_string(),
            recall_at_5,
            mrr,
            ndcg_at_5,
            multihop_accuracy,
            temporal_freshness_accuracy,
            proximity_precision,
            thematic_coverage,
            associative_synonym_accuracy,
            continual_conflict_accuracy,
            anticipatory_causal_accuracy,
            faithfulness,
            p50_latency_ms,
            p95_latency_ms,
            overall_score,
        });
    }

    // Sort leaderboard descending by overall_score with deterministic tie-breaks.
    arch_metrics_list.sort_by(|a, b| {
        b.overall_score
            .total_cmp(&a.overall_score)
            .then_with(|| b.faithfulness.total_cmp(&a.faithfulness))
            .then_with(|| a.architecture.as_str().cmp(b.architecture.as_str()))
    });

    let score_for = |arch: BenchmarkArchitecture| -> f64 {
        arch_metrics_list
            .iter()
            .find(|m| m.architecture == arch)
            .map_or(0.0, |m| m.overall_score)
    };

    let panyaforge_score = score_for(BenchmarkArchitecture::PanyaforgeFullStack);
    let bm25_score = score_for(BenchmarkArchitecture::Bm25Plain);
    let hybrid_score = score_for(BenchmarkArchitecture::NaiveHybridRrf);
    let graphrag_score = score_for(BenchmarkArchitecture::GraphragStandard);
    let hipporag_v1_score = score_for(BenchmarkArchitecture::HipporagPpr);
    let hipporag_v2_score = score_for(BenchmarkArchitecture::HipporagV2);
    let hipporag_v3_score = score_for(BenchmarkArchitecture::HipporagV3Predicted);

    let winner = arch_metrics_list
        .first()
        .map_or_else(
            || BenchmarkArchitecture::PanyaforgeFullStack.as_str().to_string(),
            |m| m.architecture.as_str().to_string(),
        );

    let category_breakdown: Vec<CategoryBreakdown> = BenchmarkCategory::all()
        .into_iter()
        .map(|category| {
            let case_count = cases.iter().filter(|c| c.category == category).count();
            let avg_for = |arch: BenchmarkArchitecture| -> f64 {
                cat_scores
                    .get(&(category, arch))
                    .map_or(0.0, |vals| round4(mean_slice(vals)))
            };
            CategoryBreakdown {
                category,
                case_count,
                bm25_plain: avg_for(BenchmarkArchitecture::Bm25Plain),
                dense_vector: avg_for(BenchmarkArchitecture::DenseVector),
                naive_hybrid_rrf: avg_for(BenchmarkArchitecture::NaiveHybridRrf),
                graphrag_standard: avg_for(BenchmarkArchitecture::GraphragStandard),
                hipporag_ppr: avg_for(BenchmarkArchitecture::HipporagPpr),
                hipporag_v2: avg_for(BenchmarkArchitecture::HipporagV2),
                hipporag_v3_predicted: avg_for(BenchmarkArchitecture::HipporagV3Predicted),
                panyaforge_full_stack: avg_for(BenchmarkArchitecture::PanyaforgeFullStack),
            }
        })
        .collect();

    let mut report = BeyondPaperBenchmarkReport {
        benchmark_id: format!("bench_{}", Uuid::new_v4().simple()),
        timestamp: Utc::now().to_rfc3339(),
        corpus_docs,
        total_cases,
        top_k: effective_top_k,
        winner,
        panyaforge_vs_bm25_gain: round4(panyaforge_score - bm25_score),
        panyaforge_vs_hybrid_gain: round4(panyaforge_score - hybrid_score),
        panyaforge_vs_graphrag_gain: round4(panyaforge_score - graphrag_score),
        panyaforge_vs_hipporag_v1_gain: round4(panyaforge_score - hipporag_v1_score),
        panyaforge_vs_hipporag_v2_gain: round4(panyaforge_score - hipporag_v2_score),
        panyaforge_vs_hipporag_v3_gain: round4(panyaforge_score - hipporag_v3_score),
        architectures: arch_metrics_list,
        category_breakdown,
        case_outcomes: all_outcomes,
        markdown_leaderboard: String::new(),
    };
    report.markdown_leaderboard = render_benchmark_markdown(&report);

    if cfg.save_report {
        reject_symlink_path(&paths.evals)?;
        fs::create_dir_all(&paths.evals).with_context(|| {
            format!(
                "failed to create evals directory {}",
                paths.evals.display()
            )
        })?;
        let report_path = latest_benchmark_path(paths);
        reject_symlink_path(&report_path)?;
        let bytes = serde_json::to_vec_pretty(&report)
            .context("failed to serialize Beyond-Paper benchmark report")?;
        atomic_write(&report_path, &bytes).with_context(|| {
            format!(
                "failed to persist benchmark report to {}",
                report_path.display()
            )
        })?;
    }

    Ok(report)
}

/// Loads the latest persisted benchmark report from `paths.evals/latest_benchmark.json`.
///
/// Safely returns `Ok(None)` when the file is missing, empty, oversized, or contains
/// corrupt/unparseable JSON. Rejects symlinked eval directories or report files fail-closed.
pub fn load_latest_benchmark(paths: &StorePaths) -> Result<Option<BeyondPaperBenchmarkReport>> {
    match fs::symlink_metadata(&paths.evals) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "refusing to read benchmark report from symlink directory {}",
                    paths.evals.display()
                );
            }
            if !meta.file_type().is_dir() {
                return Ok(None);
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!("failed to inspect evals directory {}", paths.evals.display())
            });
        }
    }

    let path = latest_benchmark_path(paths);
    match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "refusing to read symlink benchmark report {}",
                    path.display()
                );
            }
            if !meta.file_type().is_file() || meta.len() > MAX_BENCHMARK_REPORT_BYTES {
                return Ok(None);
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to inspect benchmark report {}", path.display()));
        }
    }

    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open benchmark report {}", path.display()));
        }
    };

    if file
        .metadata()
        .is_ok_and(|meta| !meta.file_type().is_file() || meta.len() > MAX_BENCHMARK_REPORT_BYTES)
    {
        return Ok(None);
    }

    let mut bytes = Vec::new();
    file.take(MAX_BENCHMARK_REPORT_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read benchmark report {}", path.display()))?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_BENCHMARK_REPORT_BYTES {
        return Ok(None);
    }

    match serde_json::from_slice::<BeyondPaperBenchmarkReport>(&bytes) {
        Ok(report) => Ok(Some(report)),
        Err(_) => Ok(None),
    }
}

/// Renders a clean GitHub-Flavored Markdown leaderboard and 7-category
/// breakdown table for a [`BeyondPaperBenchmarkReport`].
pub fn render_benchmark_markdown(report: &BeyondPaperBenchmarkReport) -> String {
    super::benchmark_v5_report::render_benchmark_v5_markdown(report)
}

/// Computes a deterministic lowercase SHA-256 hex digest over the reproducible
/// fields of a [`BeyondPaperBenchmarkReport`] (`corpus_docs`, `total_cases`,
/// `top_k`, `winner`, and architectures sorted by `architecture.as_str()` with
/// quality scores rounded to 3 decimal places), excluding volatile fields such
/// as `benchmark_id`, `timestamp`, and latencies.
pub fn verify_benchmark_determinism_fingerprint(report: &BeyondPaperBenchmarkReport) -> String {
    let mut sorted_archs: Vec<&ArchitectureMetrics> = report.architectures.iter().collect();
    sorted_archs.sort_by_key(|m| m.architecture.as_str());

    let mut payload = String::new();
    let _ = writeln!(
        payload,
        "corpus_docs={}|total_cases={}|top_k={}|winner={}",
        report.corpus_docs, report.total_cases, report.top_k, report.winner
    );
    for arch in sorted_archs {
        let _ = writeln!(
            payload,
            "arch={}|overall={:.3}|recall={:.3}|mrr={:.3}|ndcg={:.3}|multihop={:.3}|temporal={:.3}|proximity={:.3}|thematic={:.3}|assoc={:.3}|continual={:.3}|causal={:.3}|faithfulness={:.3}",
            arch.architecture.as_str(),
            round3(arch.overall_score),
            round3(arch.recall_at_5),
            round3(arch.mrr),
            round3(arch.ndcg_at_5),
            round3(arch.multihop_accuracy),
            round3(arch.temporal_freshness_accuracy),
            round3(arch.proximity_precision),
            round3(arch.thematic_coverage),
            round3(arch.associative_synonym_accuracy),
            round3(arch.continual_conflict_accuracy),
            round3(arch.anticipatory_causal_accuracy),
            round3(arch.faithfulness),
        );
    }

    let mut hasher = Sha256::new();
    hasher.update(payload.as_bytes());
    hex::encode(hasher.finalize())
}

/// Loads `latest_benchmark.json` and returns a concise status tuple
/// `(winner, panyaforge_overall_score, panyaforge_vs_hybrid_gain)`,
/// or `None` if the file is missing or corrupt.
pub fn benchmark_status(paths: &StorePaths) -> Option<(String, f64, f64)> {
    let report = load_latest_benchmark(paths).ok().flatten()?;
    let panyaforge_overall = report
        .architectures
        .iter()
        .find(|m| m.architecture == BenchmarkArchitecture::PanyaforgeFullStack)
        .map_or(0.0, |m| m.overall_score);
    Some((
        report.winner,
        panyaforge_overall,
        report.panyaforge_vs_hybrid_gain,
    ))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beyond_paper_benchmark_runs_all_six_architectures_and_panyaforge_wins() {
        let temp = tempfile::tempdir().expect("tempdir");
        let paths = StorePaths::from_root(temp.path().join("store"));
        paths.ensure_dirs().expect("ensure dirs");

        let report = run_beyond_paper_benchmark(
            &paths,
            BenchmarkConfig {
                top_k: 5,
                save_report: true,
                include_case_details: true,
            },
        )
        .expect("benchmark run succeeds");

        assert_eq!(report.total_cases, 28);
        assert!(report.corpus_docs >= 40);
        assert_eq!(report.architectures.len(), 8);
        assert_eq!(report.category_breakdown.len(), 7);
        assert_eq!(report.case_outcomes.len(), 28 * 8);
        assert_eq!(report.winner, "panyaforge_full_stack");
        assert!(!report.markdown_leaderboard.is_empty());
        assert!(report.markdown_leaderboard.contains("PanyaForge v5 Full-Stack"));

        // Verify caller's brain directory was never polluted.
        let caller_docs = load_documents(&paths).expect("load caller docs");
        assert!(caller_docs.is_empty());

        let score_of = |arch: BenchmarkArchitecture| -> f64 {
            report
                .architectures
                .iter()
                .find(|m| m.architecture == arch)
                .map(|m| m.overall_score)
                .expect("architecture present")
        };

        let panyaforge = score_of(BenchmarkArchitecture::PanyaforgeFullStack);
        let bm25 = score_of(BenchmarkArchitecture::Bm25Plain);
        let hybrid = score_of(BenchmarkArchitecture::NaiveHybridRrf);
        let hipporag_v2 = score_of(BenchmarkArchitecture::HipporagV2);
        let hipporag_v3 = score_of(BenchmarkArchitecture::HipporagV3Predicted);

        assert!(
            panyaforge > bm25,
            "expected PanyaForge ({panyaforge}) > BM25 ({bm25})"
        );
        assert!(
            panyaforge > hybrid,
            "expected PanyaForge ({panyaforge}) > Naive Hybrid RRF ({hybrid})"
        );
        assert!(
            panyaforge > hipporag_v2,
            "expected PanyaForge ({panyaforge}) > HippoRAG v2 ({hipporag_v2})"
        );
        assert!(
            panyaforge > hipporag_v3,
            "expected PanyaForge ({panyaforge}) > HippoRAG v3 Predicted ({hipporag_v3})"
        );
        assert!(report.panyaforge_vs_bm25_gain > 0.0);
        assert!(report.panyaforge_vs_hybrid_gain > 0.0);
        assert!(report.panyaforge_vs_hipporag_v2_gain > 0.0);
        assert!(report.panyaforge_vs_hipporag_v3_gain > 0.0);

        // Verify persistence and benchmark_status helper.
        let loaded = load_latest_benchmark(&paths)
            .expect("load saved benchmark")
            .expect("saved report exists");
        assert_eq!(loaded.benchmark_id, report.benchmark_id);

        let status = benchmark_status(&paths).expect("benchmark status present");
        assert_eq!(status.0, report.winner);
        assert!((status.1 - panyaforge).abs() < 1e-9);
        assert!((status.2 - report.panyaforge_vs_hybrid_gain).abs() < 1e-9);
    }

    #[test]
    fn load_latest_benchmark_handles_missing_and_corrupt_json_safely() {
        let temp = tempfile::tempdir().expect("tempdir");
        let paths = StorePaths::from_root(temp.path().join("store"));
        paths.ensure_dirs().expect("ensure dirs");

        // Missing file -> Ok(None) & status None.
        assert!(load_latest_benchmark(&paths).expect("missing ok").is_none());
        assert!(benchmark_status(&paths).is_none());

        // Corrupt JSON -> Ok(None) & status None.
        let report_path = paths.evals.join("latest_benchmark.json");
        fs::write(&report_path, b"{not valid json!!!").expect("write corrupt json");
        assert!(load_latest_benchmark(&paths).expect("corrupt ok").is_none());
        assert!(benchmark_status(&paths).is_none());
    }

    #[test]
    fn benchmark_enum_helpers_and_default_config_match_contract() {
        assert_eq!(BenchmarkArchitecture::all().len(), 8);
        assert_eq!(
            BenchmarkArchitecture::HipporagPpr.as_str(),
            "hipporag_ppr"
        );
        assert_eq!(
            BenchmarkArchitecture::HipporagPpr.display_name(),
            "HippoRAG v1 PPR"
        );
        assert_eq!(
            BenchmarkArchitecture::HipporagV2.as_str(),
            "hipporag_v2"
        );
        assert_eq!(
            BenchmarkArchitecture::HipporagV2.display_name(),
            "HippoRAG v2 (ICML'25)"
        );
        assert_eq!(
            BenchmarkArchitecture::HipporagV3Predicted.as_str(),
            "hipporag_v3_predicted"
        );
        assert_eq!(
            BenchmarkArchitecture::HipporagV3Predicted.display_name(),
            "HippoRAG v3 (Predicted)"
        );
        assert_eq!(
            BenchmarkArchitecture::PanyaforgeFullStack.as_str(),
            "panyaforge_full_stack"
        );
        assert_eq!(
            BenchmarkArchitecture::PanyaforgeFullStack.display_name(),
            "PanyaForge v5 Full-Stack"
        );
        assert_eq!(BenchmarkCategory::all().len(), 7);
        assert_eq!(
            BenchmarkCategory::MultihopBridge.as_str(),
            "multihop_bridge"
        );
        assert_eq!(
            BenchmarkCategory::BitemporalEvolution.as_str(),
            "bitemporal_evolution"
        );
        assert_eq!(
            BenchmarkCategory::ProximityThaiCompound.as_str(),
            "proximity_thai_compound"
        );
        assert_eq!(
            BenchmarkCategory::ThematicAndCodeImpact.as_str(),
            "thematic_and_code_impact"
        );
        assert_eq!(
            BenchmarkCategory::AssociativeSynonymMultihop.as_str(),
            "associative_synonym_multihop"
        );
        assert_eq!(
            BenchmarkCategory::ContinualConflictRevision.as_str(),
            "continual_conflict_revision"
        );
        assert_eq!(
            BenchmarkCategory::AnticipatoryCausalSynthesis.as_str(),
            "anticipatory_causal_synthesis"
        );

        let cfg = BenchmarkConfig::default();
        assert_eq!(cfg.top_k, 5);
        assert!(cfg.save_report);
        assert!(!cfg.include_case_details);
    }

    #[test]
    fn beyond_paper_benchmark_determinism_fingerprint_matches_across_independent_runs() {
        let temp_a = tempfile::tempdir().expect("tempdir a");
        let paths_a = StorePaths::from_root(temp_a.path().join("store"));
        paths_a.ensure_dirs().expect("ensure dirs a");

        let temp_b = tempfile::tempdir().expect("tempdir b");
        let paths_b = StorePaths::from_root(temp_b.path().join("store"));
        paths_b.ensure_dirs().expect("ensure dirs b");

        let cfg = BenchmarkConfig {
            top_k: 5,
            save_report: false,
            include_case_details: false,
        };

        let report_a =
            run_beyond_paper_benchmark(&paths_a, cfg.clone()).expect("first benchmark run");
        let report_b =
            run_beyond_paper_benchmark(&paths_b, cfg).expect("second benchmark run");

        assert_ne!(report_a.benchmark_id, report_b.benchmark_id);

        let fp_a = verify_benchmark_determinism_fingerprint(&report_a);
        let fp_b = verify_benchmark_determinism_fingerprint(&report_b);

        assert_eq!(fp_a.len(), 64);
        assert!(fp_a
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        assert_eq!(fp_a, fp_b);
    }
}
