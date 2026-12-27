# PanyaForge Beyond-Paper Architecture (Phases 25–38)
# สถาปัตยกรรม Beyond-Paper ของ PanyaForge: ทำไมจึงเหนือกว่าเปเปอร์วิชาการแบบสถิตในการพัฒนาซอฟต์แวร์จริง

> **Pure-Rust · Zero-LLM-Dependency Retrieval & Verification · Bi-Temporal · Fail-Closed Scoped · Offline-First · Bilingual Thai + English + Code**
>
> เอกสารฉบับนี้อธิบายหลักการออกแบบเชิงวิศวกรรมของสถาปัตยกรรม **Beyond-Paper (Phases 25–38)** ใน PanyaForge พร้อมตารางเปรียบเทียบช่องว่างระหว่างงานวิจัย (Academic Papers) กับระบบผลิตจริง (Production Engineering), ผังสถาปัตยกรรมครบทั้ง **12 Pillars**, ผลวัดประสิทธิภาพจริงแบบทำซ้ำได้บน **6-Architecture Benchmark Leaderboard**, และคู่มือคำสั่ง CLI / MCP ที่รันตรวจสอบได้ทันที
>
> **Related Guides / เอกสารที่เกี่ยวข้อง:** [ARCHITECTURE.md](ARCHITECTURE.md) · [HYBRID_RAG_AND_GRAPHRAG.md](HYBRID_RAG_AND_GRAPHRAG.md) · [SECOND_BRAIN_MCP.md](SECOND_BRAIN_MCP.md) · [BRAIN_TO_FINETUNE_BRIDGE.md](BRAIN_TO_FINETUNE_BRIDGE.md) · [MCP_AND_MIGRATION.md](MCP_AND_MIGRATION.md) · [vps.md](vps.md)

---

## Table of Contents / สารบัญ

1. [Executive Thesis: Why Static Academic Papers Break in Daily Engineering](#1-executive-thesis-why-static-academic-papers-break-in-daily-engineering)
2. [Paper-vs-Production Gap Analysis](#2-paper-vs-production-gap-analysis)
3. [The 12 Beyond-Paper Pillars Architecture](#3-the-12-beyond-paper-pillars-architecture)
4. [Measured 6-Architecture Benchmark Leaderboard](#4-measured-6-architecture-benchmark-leaderboard)
5. [Security, Fail-Closed Isolation & Integrity Invariants](#5-security-fail-closed-isolation--integrity-invariants)
6. [Reproducible CLI & MCP Quickstart](#6-reproducible-cli--mcp-quickstart)
7. [Part II: PanyaForge v5 Neuro-Hippocampal Architecture (Phases 41–50)](#7-the-6-neuro-hippocampal-pillars-phases-41-46)
   - [The 6 Neuro-Hippocampal Pillars (Phases 41–46)](#7-the-6-neuro-hippocampal-pillars-phases-41-46)
   - [Measured 8-Architecture x 7-Category Release-Mode Benchmark Leaderboard](#8-measured-8-architecture-x-7-category-release-mode-benchmark-leaderboard)
   - [PanyaForge v5 CLI & MCP Quickstart](#9-panyaforge-v5-cli--mcp-quickstart)

---

## 1. Executive Thesis: Why Static Academic Papers Break in Daily Engineering

Academic RAG and agent-memory papers optimize for **frozen snapshots, single-language English prose, and unbounded LLM-call budgets**. Real daily software engineering is the exact opposite:

งานวิจัยด้าน RAG และหน่วยความจำของ AI ส่วนใหญ่มักออกแบบภายใต้สมมติฐานโลกอุดมคติ — คลังเอกสารคงที่ (static corpus), ภาษาอังกฤษล้วน, ไม่มีข้อจำกัดด้านต้นทุนการเรียก LLM ซ้ำหลายรอบ, และไม่มีการแยกสิทธิ์ผู้ใช้งาน แต่ในงานวิศวกรรมซอฟต์แวร์จริงทุกวัน เรากำลังเผชิญสภาพแวดล้อมที่ตรงกันข้ามโดยสิ้นเชิง:

- **Knowledge Mutates Continuously / ความรู้เปลี่ยนตลอดเวลา:** Code files, ADRs, incident findings, and database migrations evolve hourly. Rebuilding an entire GraphRAG or RAPTOR index via hundreds of LLM extraction calls on every `git commit` is economically and operationally impossible.
- **Truth Has Two Clocks / ความจริงมีสองแกนเวลา:** "We migrated from MongoDB to PostgreSQL 17 on 2026-03-01" invalidates older beliefs without erasing history. Vector similarity cannot distinguish a *superseded* fact from an *active* production rule — it happily returns stale advice with `0.91` cosine similarity.
- **Codebases Are Structural Graphs, Not Flat Prose / โค้ดเบสคือกราฟเชิงโครงสร้าง ไม่ใช่บทความเรียบแบน:** Answering "what breaks if I change `verify_answer_scoped`?" requires multi-language import/call blast-radius analysis, Tarjan SCC cycle detection, and minimal test recommendations — not approximate chunk retrieval.
- **Bilingual Thai + English + Identifiers Break Vanilla Tokenizers / ภาษาไทย + อังกฤษ + สัญลักษณ์โค้ดทำให้ตัวตัดคำทั่วไปพัง:** Thai has no spaces between words, combines vowel/tone marks (`U+0E31`, `U+0E33..=U+0E3A`, `U+0E47..=U+0E4E`), and mixes seamlessly with `CamelCase` / `snake_case` symbols.
- **LLM-as-a-Judge Cannot Sit on the Hot Path / ไม่สามารถใช้ LLM ตรวจคำตอบทุกครั้งบนเส้นทางหลัก:** Calling an external LLM judge (like RAGAS) per agent turn adds seconds of latency, non-deterministic variance, token cost, and privacy leakage.
- **Multi-Agent Teams Need Live Coordination & Closed-Loop Learning / ทีม Agent หลายตัวต้องประสานงานและเรียนรู้จากความผิดพลาดได้จริง:** Claude Code, Codex, Cursor, Windsurf, Gemini CLI, and Antigravity working concurrently on one repo need a shared blackboard, portable signed CRDT sync, and an automated hard-negative flywheel that turns retrieval misses into fine-tuning datasets.

**PanyaForge's Design Principle (หลักการออกแบบของ PanyaForge):** Every indexing, temporal reasoning, multi-hop planning, reranking, code-impact, verification, and consolidation stage runs **100% deterministically in Pure Rust with zero LLM calls, zero external native runtimes, sub-millisecond hot paths, and fail-closed namespace isolation**. The LLM is reserved strictly for reasoning and generation — fed by a mathematically verified, budget-packed Second Brain context.

---

## 2. Paper-vs-Production Gap Analysis

ตารางเปรียบเทียบเชิงลึก ระหว่างข้อจำกัดของเปเปอร์วิชาการชั้นนำ 7 แนวทาง กับการออกแบบระดับ Production ใน PanyaForge (Pure-Rust, Zero-LLM-Dependency):

| Academic Paper / Framework | Core Paper Idea / แนวคิดหลักในเปเปอร์ | Production Failure Mode in Daily Engineering / จุดพังเมื่อใช้งานจริง | PanyaForge Beyond-Paper Implementation (Pure Rust, Zero LLM) | Source Module(s) |
|---|---|---|---|---|
| **Microsoft GraphRAG** *(Edge et al., 2024)* | Extract entity/relation graph + Leiden communities + LLM-generated community summaries for Global/Local Q&A. | Full-corpus LLM extraction costs hundreds of calls per rebuild; static snapshot goes stale immediately after code edits; no concept of fact supersession or time-travel. | **Living Incremental Graph Patching** (`O(Δ)` eviction + re-extraction for changed docs only) + 2-level LPA communities + Local/Global/DRIFT Hybrid search + live file watcher (`(size, mtime)` + lazy SHA-256). Zero LLM calls. | [patch.rs](../src/graphrag/patch.rs), [watcher.rs](../src/brain/watcher.rs), [graph.rs](../src/graphrag/graph.rs), [search.rs](../src/graphrag/search.rs) |
| **HippoRAG** *(Gutiérrez et al., 2024)* | Neurobiologically inspired Personalized PageRank (PPR) over a KG to solve multi-hop associative recall. | Relies on LLM OpenIE triple extraction; pure PPR degrades badly on broad thematic synthesis (`0.525` on Thematic benchmark) and has no awareness of bi-temporal belief invalidation (`0.500` on Temporal). | **Weighted PageRank/PPR fused with Agentic Multi-Hop PRF** (EN/TH query decomposition + unseen wikilink/identifier/1-hop KG bridge expansion) + RAPTOR macro summaries + temporal active-belief filtering. | [planner.rs](../src/rag/planner.rs), [graph.rs](../src/graphrag/graph.rs), [search.rs](../src/graphrag/search.rs) |
| **ColBERTv2** *(Santhanam et al., 2022)* | Token-level late interaction (**MaxSim**) across dense contextualized token matrices for fine-grained matching. | Requires heavy PyTorch/ONNX transformer weights, GPU/CPU matrix decompression, large residual vector indexes, and weak Thai compound-word + code-identifier handling. | **Pure-Rust Zero-Weight MaxSim + Proximity-Span Reranker** operating directly in-memory over bilingual EN/TH/CJK/code tokens, combining lexical/bigram/sub-token MaxSim with tight-span proximity bonuses (`1.000` on Proximity benchmark). | [reranker.rs](../src/rag/reranker.rs), [tokenizer.rs](../src/rag/tokenizer.rs) |
| **RAPTOR** *(Sarthi et al., 2024)* | Recursive UMAP + GMM clustering and abstractive LLM summarization into a multi-level tree for thematic retrieval. | Expensive non-deterministic LLM summarization per cluster; mixing documents across tenants/namespaces during clustering causes cross-scope data leakage. | **Deterministic 3-Level Extractive Summary Pyramid** (`Leaf → Document → Cluster`): corpus-wide TF-IDF sentence salience with `1.25x` opening/heading boost, Thai grapheme safety, and **strictly per-namespace Level-2 clustering** (zero cross-namespace leakage). | [raptor.rs](../src/rag/raptor.rs) |
| **Zep / Graphiti** *(Rasmussen et al., 2025)* | Bi-temporal KG separating event/valid time (`t_valid`) and ingestion/transaction time (`t_ingested`) via LLM edge invalidation. | Requires external Neo4j/FalkorDB graph database + LLM calls on every episode to classify contradictions; quadratic pairwise comparison explodes on large graphs. | **Embedded Pure-Rust Bi-Temporal Belief-Revision Engine** using a byte-level **Aho-Corasick** entity matcher + `TimeBucket` **`O(E log E)`** supersession & contradiction (`Disputed`) detector, `as_of` point-in-time queries, and `diff_beliefs_between(t1, t2)`. Zero DB, zero LLM. | [temporal.rs](../src/graphrag/temporal.rs), [lineage.rs](../src/graphrag/lineage.rs) |
| **MemGPT / Letta** *(Packer et al., 2023; Sleep-Time Compute, 2025)* | OS-style tiered memory management + background sleep-time LLM agents that rewrite and consolidate memory blocks. | Sleep-time LLM loops silently drift, hallucinate edits to critical rules, burn background API quota, and lack cross-machine conflict-free sync or shared multi-agent leasing. | **Deterministic Sleep Consolidation & Procedural Skill Miner** using **Union-Find** near-duplicate clustering + **Ebbinghaus forgetting curve** (pinned standing rules immune: `retention = 1.0`, `stability = 3650d`) + **Multi-Agent Blackboard** with TTL leases + **Signed SHA-256 CRDT Sync Bundle**. | [consolidate.rs](../src/brain/consolidate.rs), [blackboard.rs](../src/brain/blackboard.rs), [sync_bundle.rs](../src/brain/sync_bundle.rs) |
| **RAGAS** *(Es et al., 2023)* | LLM-as-a-Judge faithfulness, context precision, and answer relevance evaluation. | Seconds of latency per evaluation, non-reproducible judge drift, token spend on every check, blind to prompt-injection Unicode spoofing (BiDi/ZWSP) against standing rules. | **Sub-Millisecond Deterministic Claim-Level Citation Verifier** decomposing EN/TH/code answers into up to `200` atomic claims, verifying `[n]` citations, Thai 3-gram recall, exact numbers/versions/symbols, and **BiDi/ZWSP-hardened standing-rule contradiction detection** (`1.000` Faithfulness). | [verifier.rs](../src/rag/verifier.rs) |

---

## 3. The 12 Beyond-Paper Pillars Architecture

### 3.1 System Architecture Flowchart / ผังสถาปัตยกรรม 12 เสาหลัก

```mermaid
flowchart TD
    Ingest["Sources: Repo Code, Obsidian, ADRs, AI Sessions, Memories"]

    subgraph P12["Real-Time Living Brain & Coordination"]
        P1["1. Live Watcher & Incremental Patching (watcher.rs + patch.rs)"]
        P2["2. Multi-Agent Shared Blackboard (blackboard.rs)"]
    end

    subgraph P34["Temporal Memory & Sleep Consolidation"]
        P3["3. Bi-Temporal KG: Aho-Corasick + TimeBucket O(E log E) (temporal.rs)"]
        P4["4. Ebbinghaus Sleep Consolidation & Union-Find Skills (consolidate.rs)"]
    end

    subgraph P567["Beyond-Paper Retrieval Trio"]
        P5["5. ColBERT-Style MaxSim + Proximity Reranker (reranker.rs)"]
        P6["6. RAPTOR 3-Level Summary Pyramid (raptor.rs)"]
        P7["7. Agentic Multi-Hop Planner + PRF Retriever (planner.rs)"]
    end

    subgraph P89["Engineering Structure & Provenance"]
        P8["8. Multi-Lang Code Impact, Tarjan SCC & Test Recommender (code_impact.rs)"]
        P9["9. Causal Decision Lineage: Problem-Evidence-Decision-Outcome (lineage.rs)"]
    end

    subgraph P1011["Context Packing, Sync & Verification Guardrails"]
        P10["10. Adaptive 4K-128K Budget Optimizer & Signed CRDT Sync (budget.rs + sync_bundle.rs)"]
        P11["11. Sub-ms Claim Verifier & BiDi/ZWSP Rule Guardrail (verifier.rs)"]
    end

    subgraph P12X["Closed-Loop Evolution & Visual Workbench"]
        P12A["12a. Hard-Negative Flywheel & A/B Ledger (flywheel.rs)"]
        P12B["12b. Zero-LLM Workflow Miner & Gap Detector (workflows.rs)"]
        P12C["12c. Studio UI v4 Workbench & 6-Arch SVG Arena (web/studio_beyond_paper.js)"]
    end

    Ingest --> P1
    P1 --> P3
    P1 --> P6
    P1 --> P8
    P2 --> P10

    P3 --> P4
    P3 --> P9
    P3 --> P7
    P4 --> P10

    P6 --> P7
    P7 --> P5
    P5 --> P10
    P8 --> P10
    P9 --> P10

    P10 --> P11
    P11 --> P12A
    P11 --> P12B
    P12A --> P5
    P12B --> P2
    P12A --> P12C
    P12B --> P12C
    P3 --> P12C
    P8 --> P12C
```

### 3.2 Pillar-by-Pillar Engineering Deep Dive / เจาะลึกเทคนิคทั้ง 12 เสาหลัก

#### 1. Real-Time Living Brain (`watcher.rs` + `patch.rs`)
- **Zero-Read Change Detection:** [watcher.rs](../src/brain/watcher.rs) tracks watched directories and files via lightweight `(size_bytes, modified_epoch_ms)` metadata polling, invoking SHA-256 content hashing lazily only when metadata changes (`0` content reads for unchanged files), enforcing `exclude.json` rules and bounded non-symlink traversal.
- **Incremental `O(Δ)` Graph Patching:** Instead of rebuilding the entire Knowledge Graph on every edit, [patch.rs](../src/graphrag/patch.rs) evicts stale entity/edge/claim contributions for modified/deleted doc IDs only, re-extracts changed documents, merges canonical entity IDs, recomputes node degrees and weighted PageRank, and refreshes hierarchical communities atomically.

#### 2. Multi-Agent Shared Blackboard (`blackboard.rs`)
- **Cross-Agent Live Working Memory:** [blackboard.rs](../src/brain/blackboard.rs) persists `<store>/brain/blackboard.json` so concurrent agents (Claude Code, Codex, Cursor, Windsurf, Gemini CLI, Antigravity) share live mid-session findings, claim tasks with **lease TTLs**, warn peers about landmines, publish artifacts, ask questions, and resolve items — with automatic secret redaction and fail-closed scoped guest isolation.

#### 3. Bi-Temporal Knowledge Graph & Belief Revision (`temporal.rs`)
- **Dual Temporal Axes:** [temporal.rs](../src/graphrag/temporal.rs) tracks both **Valid Time** (`valid_from` / `valid_to`) and **Transaction Time** (`recorded_at`) for graph edges and beliefs.
- **Sub-Quadratic Scaling:** Uses a custom byte-level **Aho-Corasick automaton** to detect entity target needles and groups edges into **`TimeBucket`** structures so supersession (e.g., `MongoDB → PostgreSQL 17`) and simultaneous contradiction (`Disputed`) analysis run in **`O(E log E)`** time instead of `O(E^2)`.
- **Point-in-Time & Belief Diffs:** Supports exact `as_of` time-travel queries (`YYYY-MM-DD` or RFC3339) and `diff_beliefs_between(from_iso, to_iso)` to audit what the organization believed at any two historical dates.

#### 4. Ebbinghaus Sleep Consolidation & Procedural Skill Mining (`consolidate.rs`)
- **Deterministic Sleep-Time Compute:** [consolidate.rs](../src/brain/consolidate.rs) clusters near-duplicate memories using path-compressed **Union-Find** over token Jaccard similarity, merges redundant notes, and computes **Ebbinghaus forgetting-curve retention** (`R = e^{-t / S}` reinforced by access count and importance).
- **Pinned Immunity:** Pinned memories and standing rules never decay (`retention = 1.0`, `stability_days = 3650.0`).
- **Procedural Playbook Mining:** Extracts reusable engineering playbooks/skills from recurring `BugFix` and workflow memories into `<store>/brain/skills.json` with zero LLM calls.

#### 5. ColBERT-Style Late-Interaction MaxSim + Proximity-Span Reranker (`reranker.rs`)
- **Zero-Weight Token-Level Precision:** [reranker.rs](../src/rag/reranker.rs) computes query-to-passage late interaction (`MaxSim`) over bilingual EN/TH/CJK/code tokens plus a **minimum-span proximity bonus** when query terms appear tightly clustered together (solving Thai compound terms and multi-token technical symbols without loading any neural reranker model).

#### 6. Hierarchical RAPTOR-Style 3-Level Summary Pyramid (`raptor.rs`)
- **Multi-Resolution Thematic Synthesis:** [raptor.rs](../src/rag/raptor.rs) compiles `<store>/rag/raptor_tree.json` in three deterministic levels:
  - **Level 0 (`Leaf`):** Raw structure-aware `BrainChunk` passages.
  - **Level 1 (`Document`):** Per-document extractive summaries scored by corpus-wide TF-IDF sentence salience with a **`1.25x` opening/heading boost**, preserving original reading order and Thai grapheme clusters.
  - **Level 2 (`Cluster`):** Strictly **per-namespace** topic cluster super-summaries (or executive summary when a namespace has `<= 3` docs), guaranteeing zero cross-tenant information leakage.

#### 7. Agentic Multi-Hop Query Planner & PRF Retriever (`planner.rs`)
- **Multi-Hop Reasoning Without LLM Planning Overhead:** [planner.rs](../src/rag/planner.rs) decomposes comparative and conjunctive EN/TH queries into focused sub-queries, runs fail-closed scoped Hybrid RAG with Reciprocal Rank Fusion (RRF), extracts unseen **Pseudo-Relevance Feedback (PRF)** bridge terms (wikilinks, `CamelCase`/`snake_case` symbols, salient EN/TH concepts, and 1-hop scoped KG neighbors) for follow-up hops, reranks with MaxSim, and optionally attaches persisted RAPTOR macro summaries (read-only, no writes on read).

#### 8. Deep Repo Intelligence & Code Impact Graph (`code_impact.rs`)
- **Multi-Language Pure-Rust Static Analyzer:** [code_impact.rs](../src/graphrag/code_impact.rs) builds `<store>/graph/code_impact.json` across Rust (`.rs`), Python (`.py`), TypeScript/JavaScript (`.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`), and Go (`.go`) with zero external AST runtimes.
- **5 Engineering Superpowers:**
  1. **Blast-Radius Traversal** (`1..=6` hops) with impacted HTTP route & MCP tool attribution.
  2. **Coupling Hotspots & Iterative Tarjan SCC** (`tarjan_scc_iterative`) to detect circular dependencies without stack overflow on deep graphs.
  3. **Git-Diff Minimal Test Recommender** (`recommend_tests_for_changed_files`) mapping modified files to exact test targets.
  4. **Symbol Call-Chain Tracer** (`trace_symbol_call_chain`) tracing shortest dependency/call paths between `--target` and `--to`.
  5. **Orphan Symbol Detection** flagging unreferenced code definitions.

#### 9. Causal Decision Lineage ("Why?") Provenance Engine (`lineage.rs`)
- **Counterfactual Architectural Memory:** [lineage.rs](../src/graphrag/lineage.rs) reconstructs the full causal chain **`Problem → Evidence / Rationale → Decision → Rejected Alternative → Outcome & Status (Active / Superseded / Disputed)`** across explicit memories, ADR/architecture docs, and the bi-temporal Knowledge Graph — answering "Why did we choose X over Y?" natively in English and Thai.

#### 10. Adaptive Context Budget Optimizer & Signed Portable CRDT Sync (`budget.rs` + `sync_bundle.rs`)
- **6-Stratum 4K–128K Token Rollover Packer:** [budget.rs](../src/rag/budget.rs) allocates any target context window (`4K`–`128K`, default `8,192`) across six retrieval strata — `standing_rules`, `blackboard`, `causal_decisions`, `raptor_summaries`, `code_impact`, and `evidence_chunks` — using window- and profile-adaptive weights (`balanced`, `coding`, `research`, `compact`), bilingual Thai/CJK/Latin token estimation, and **full unused-budget rollover** into `evidence_chunks` so zero prompt capacity is wasted.
- **Signed Portable CRDT Sync Bundle:** [sync_bundle.rs](../src/brain/sync_bundle.rs) exports, verifies, and CRDT-merges portable JSON bundles (`format_version = 1`, bounded `32 MiB`) containing memories, blackboard entries, and skills with canonical **SHA-256 integrity hashing**, **Last-Write-Wins (LWW) by timestamp** preserving monotonic `pinned` and `supersedes` links, secret redaction on both export and import, and zero-write `--dry-run` preview.

#### 11. Deterministic Sub-Millisecond Claim-Level Citation Verifier (`verifier.rs`)
- **Zero-LLM Groundedness Gate:** [verifier.rs](../src/rag/verifier.rs) splits any candidate answer into up to `MAX_CLAIMS_VERIFIED = 200` atomic EN/TH/code claims and scores every claim against retrieved or supplied evidence via token overlap, Thai character 3-gram recall, exact critical number/version/symbol checks, and inline `[n]` citation validation.
- **BiDi / ZWSP Security Hardening:** Before checking standing-rule and migration contradictions, `strip_zero_width_and_bidi` strips zero-width characters (`U+200B..=U+200D`, `U+FEFF`, `U+00AD`) and Unicode BiDi override/isolate controls (`U+202A..=U+202E`, `U+2066..=U+2069`, `U+200E`, `U+200F`, `U+061C`) so adversarial or obfuscated strings like `Mongo\u{200B}DB` or `M\u{202E}ongoDB` cannot bypass a standing rule like *"Never use MongoDB in production; use PostgreSQL 17 instead"*.

#### 12. Closed-Loop Feedback Flywheel, Workflow Miner, Gap Detector & Studio UI v4 (`flywheel.rs` + `workflows.rs` + `web/studio_beyond_paper.js`)
- **Self-Improving Feedback Flywheel:** [flywheel.rs](../src/bridge/flywheel.rs) logs retrieval misses, wrong citations, user corrections, and positive signals into `retrieval_feedback.jsonl`, mines scope-isolated **Hard-Negative Embedding Triplets**, **Correction-DPO pairs**, and **Grounded Retrieval SFT** exports (`flywheel_*.jsonl`), and enforces an **A/B non-regression gate** recorded in an append-only `flywheel_ledger.jsonl`.
- **Zero-LLM Workflow Miner & Gap Detector:** [workflows.rs](../src/brain/workflows.rs) mines recurring developer command workflows / error-to-fix playbooks and surfaces actionable cross-session **knowledge gaps** (repeated retrieval misses, undocumented coupling hotspots, and unresolved disputed beliefs).
- **Studio UI v4 Visual Workbench:** [studio_beyond_paper.js](../web/studio_beyond_paper.js) delivers an interactive web workbench for Bi-Temporal Time-Travel & Belief Diffs, Multi-Agent Blackboard, Sleep Consolidation & Skills, Agentic Multi-Hop & RAPTOR inspection, Code Impact Blast-Radius & Decision Lineage, Flywheel Ledger, and an inline **SVG 6-Architecture Benchmark Arena**.

---

## 4. Measured 6-Architecture Benchmark Leaderboard

All numbers below are **real, directly measured outputs** from PanyaForge's deterministic Rust benchmark harness ([benchmark.rs](../src/bridge/benchmark.rs)) executed via:

```bash
panyaforge bridge benchmark --action run --no-save --markdown
```

### 4.1 Evaluation Protocol / เงื่อนไขการทดสอบที่ทำซ้ำได้ 100%

- **Isolated Reproducible Corpus:** 28 bilingual documents (English + Thai prose + Rust source code) seeded into an isolated temporary Second Brain store, indexed with full BM25F + local dense vectors + Knowledge Graph + RAPTOR 3-level pyramid + Code Impact graph, tagged with a deterministic **SHA-256 corpus fingerprint**.
- **16 Real-World Engineering Cases across 4 Categories:**
  1. `multihop_bridge` — Cross-document associative & symbol bridge queries
  2. `bitemporal_evolution` — Superseded architecture migrations & point-in-time beliefs
  3. `proximity_thai_compound` — Tight-span technical phrases & unspaced Thai compound terms
  4. `thematic_and_code_impact` — High-level architectural synthesis & code blast-radius queries
- **Cutoff:** `top_k = 5`, deterministic claim-level faithfulness scored by [verifier.rs](../src/rag/verifier.rs).

### 4.2 Official Head-to-Head Leaderboard / ตารางคะแนนวัดผลจริง 6 สถาปัตยกรรม

| Rank | Architecture | Overall | Recall@5 | MRR | NDCG@5 | Multi-Hop | Temporal | Proximity | Thematic | Faithfulness |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **PanyaForge Full-Stack** | **`0.933`** | **`0.938`** | `0.958` | **`0.929`** | **`0.750`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** |
| #2 | GraphRAG Standard | `0.877` | `0.906` | **`0.969`** | `0.877` | `0.750` | `0.750` | `1.000` | `0.938` | `0.943` |
| #3 | HippoRAG PPR | `0.752` | `0.833` | `0.859` | `0.774` | `0.750` | `0.500` | `1.000` | `0.525` | `0.833` |
| #4 | BM25 Plain | `0.724` | `0.823` | `0.781` | `0.718` | `0.750` | `0.250` | `1.000` | `0.846` | `0.875` |
| #5 | Naive Hybrid RRF | `0.644` | `0.766` | `0.781` | `0.688` | `0.500` | `0.000` | `1.000` | `0.958` | `0.828` |
| #6 | Dense Vector | `0.570` | `0.604` | `0.750` | `0.605` | `0.500` | `0.000` | `1.000` | `0.713` | `0.693` |

### 4.3 Measured Delta Summary / ส่วนต่างคะแนนที่เหนือกว่าคู่แข่ง

- **`+0.056` Overall vs. GraphRAG Standard** (`0.933` vs. `0.877`) — Driven by **+0.250 on Temporal** (`1.000` vs. `0.750`), **+0.062 on Thematic** (`1.000` vs. `0.938`), **+0.057 on Faithfulness** (`1.000` vs. `0.943`), and **+0.052 on NDCG@5**.
- **`+0.181` Overall vs. HippoRAG PPR** (`0.933` vs. `0.752`) — Driven by **+0.500 on Temporal** and **+0.475 on Thematic**.
- **`+0.209` Overall vs. BM25 Plain** (`0.933` vs. `0.724`) — Driven by **+0.750 on Temporal**, **+0.211 on NDCG@5**, and **+0.154 on Thematic**.
- **`+0.289` Overall vs. Naive Hybrid RRF** (`0.933` vs. `0.644`) — Naive RRF blindly fuses weak dense embeddings with BM25, dragging Temporal to `0.000` and Multi-Hop down to `0.500`.
- **`+0.363` Overall vs. Dense Vector** (`0.933` vs. `0.570`) — Pure dense vectors collapse on exact identifiers, bi-temporal migrations (`0.000`), and grounded faithfulness (`0.693`).

### 4.4 Forensic Takeaways: Why Each Baseline Fails / วิเคราะห์สาเหตุเชิงลึก

1. **The Temporal Cliff (`0.000` → `1.000`):** Dense Vector (`0.000`), Naive Hybrid RRF (`0.000`), and BM25 Plain (`0.250`) have no representation of valid-time supersession. When an older design doc matches more query tokens than a newer migration ADR, flat retrieval ranks obsolete truth first. PanyaForge's Bi-Temporal KG filters superseded edges and elevates active beliefs to **`1.000`**.
2. **Why Naive Hybrid RRF (`0.644`) Loses to BM25 Plain (`0.724`):** Uncalibrated rank fusion gives equal vote to noisy dense neighbors on bilingual code/identifier queries, actively demoting exact lexical hits (`Recall@5` drops from `0.823` to `0.766`). PanyaForge fixes this with **late-interaction MaxSim + proximity reranking** and **Multi-Hop PRF**.
3. **Why HippoRAG PPR Collapses on Thematic (`0.525`):** Personalized PageRank concentrates probability mass around narrow seed entities; it lacks a hierarchical macro-summary layer. PanyaForge pairs graph traversal with its **3-level RAPTOR pyramid** and **Code Impact graph** to hit **`1.000` Thematic**.
4. **Why GraphRAG Standard Edges Slightly on MRR (`0.969` vs `0.958`) Yet Loses Overall (`0.877` vs `0.933`):** Standard GraphRAG frequently places one relevant hit at rank 1, but misses secondary multi-faceted evidence (`Recall@5` `0.906` vs `0.938`, `NDCG@5` `0.877` vs `0.929`) and admits stale claims (`Faithfulness` `0.943` vs `1.000`). PanyaForge Full-Stack delivers complete, temporally valid, citation-verified context across all 5 slots.

---

## 5. Security, Fail-Closed Isolation & Integrity Invariants

สถาปัตยกรรม Beyond-Paper ไม่ได้เน้นแค่ความแม่นยำ แต่บังคับใช้กฎความปลอดภัยแบบ **Fail-Closed** ในทุกชั้นของระบบ:

- **Fail-Closed Namespace / Guest Token Scoping:** Every Beyond-Paper subsystem (`temporal.rs`, `raptor.rs`, `planner.rs`, `budget.rs`, `verifier.rs`, `sync_bundle.rs`, `flywheel.rs`, `workflows.rs`, `blackboard.rs`) enforces scope intersection via `narrow_scopes` ([tokens.rs](../src/brain/tokens.rs)). Scoped guest tokens can never read, cluster, or sync cross-namespace data.
- **Mandatory Secret Redaction:** Every blackboard entry, feedback log, sync bundle export/import, and verifier diagnostic passes through `redact_secrets` ([redact.rs](../src/redact.rs)) before persistence or return.
- **Unicode Spoofing Immunity:** Standing-rule enforcement in [verifier.rs](../src/rag/verifier.rs) strips invisible ZWSP/joiners and BiDi control characters before matching prohibited technologies or mandatory policies.
- **Atomic & Bounded Persistence:** All JSON/JSONL writes use atomic write-and-rename; sync bundles enforce canonical SHA-256 checksum verification and a hard `32 MiB` ceiling against decompression/memory abuse.

---

## 6. Reproducible CLI & MCP Quickstart

ทุกคำสั่งด้านล่างอ้างอิงตรงจาก [cli_brain.rs](../src/cli_brain.rs) และ [mcp_brain.rs](../src/mcp_brain.rs) สามารถรันตรวจสอบผลลัพธ์จริงได้ทันที

### 6.1 Reproduce the 6-Architecture Benchmark / รันทดสอบ Benchmark ซ้ำด้วยตัวเอง

```bash
# Run the full 6-architecture benchmark and print the Markdown leaderboard (no disk write)
panyaforge bridge benchmark --action run --no-save --markdown

# Run with per-case breakdown and JSON output, saving the report to disk
panyaforge bridge benchmark --action run --details --json

# Inspect the most recently saved benchmark report
panyaforge bridge benchmark --action latest --markdown
```

### 6.2 Deterministic Claim Verification & Budget Packing / ตรวจความถูกต้องคำตอบและจัดงบ Token

```bash
# Verify every claim, [n] citation, and standing rule in a candidate answer (zero LLM calls)
panyaforge rag verify \
  --answer "Production uses PostgreSQL 17 [1] after migrating away from MongoDB." \
  --query "production database migration" \
  --top-k 6 \
  --json

# Pack 6-stratum Second Brain context optimally within an 8K or 32K coding token budget
panyaforge rag budget-pack \
  --query "How does bi-temporal belief revision interact with code impact?" \
  --budget 8192 \
  --profile coding \
  --json
```

### 6.3 Deep Repo Intelligence & Decision Lineage / วิเคราะห์ผลกระทบโค้ดและที่มาการตัดสินใจ

```bash
# Build the multi-language Code Impact Graph from the local repository
panyaforge graph code-impact --action build --repo-dir . --json

# Rank coupling hotspots and detect circular dependencies via iterative Tarjan SCC
panyaforge graph code-impact --action hotspots --top-k 15 --json

# Compute blast radius for a file or symbol (1..=6 hops)
panyaforge graph code-impact --action blast-radius --target src/rag/verifier.rs --max-hops 3

# Recommend minimal test files for a comma-separated git diff file list
panyaforge graph code-impact --action recommend-tests --files src/rag/verifier.rs,src/graphrag/temporal.rs

# Trace shortest call/dependency chain between two files or symbols
panyaforge graph code-impact --action trace --target src/cli_brain.rs --to src/rag/verifier.rs

# Reconstruct causal decision lineage ("Why was X chosen?")
panyaforge graph why "PostgreSQL 17" --json

# Query Bi-Temporal Knowledge Graph as of a historical date
panyaforge graph time-travel "database engine" --as-of 2026-02-01 --mode hybrid --json
```

### 6.4 Portable Signed CRDT Sync, Workflow Mining, Knowledge Gaps & Flywheel

```bash
# Export, verify, and CRDT-merge a signed portable Second Brain sync bundle
panyaforge brain sync-bundle --action export --file ./brain-delta.json
panyaforge brain sync-bundle --action verify --file ./brain-delta.json --json
panyaforge brain sync-bundle --action import --file ./brain-delta.json --dry-run --json

# Mine recurring developer workflows & error-to-fix playbooks (zero LLM calls)
panyaforge brain workflows --min-occurrences 2 --limit 20 --json

# Detect cross-session knowledge gaps (retrieval misses, undocumented hotspots, disputed beliefs)
panyaforge brain gaps --limit 10 --json

# Run the closed-loop Hard-Negative / DPO Fine-Tune Flywheel & inspect the A/B ledger
panyaforge bridge flywheel --action run --max-eval-cases 16 --dry-run --json
panyaforge bridge flywheel --action mine --json
panyaforge bridge flywheel --action ledger --limit 20 --json
```

### 6.5 MCP Tool Mapping for AI Agents / ตาราง MCP Tools สำหรับเชื่อมต่อ AI Agents

AI agents connected via PanyaForge MCP ([SECOND_BRAIN_MCP.md](SECOND_BRAIN_MCP.md)) can invoke every Beyond-Paper pillar directly:

| Pillar / Capability | MCP Tool Name (`src/mcp_brain.rs`) | CLI Equivalent (`src/cli_brain.rs`) |
|---|---|---|
| 6-Architecture Benchmark | `panyaforge_run_benchmark` | `panyaforge bridge benchmark` |
| Claim & Standing-Rule Verifier | `panyaforge_verify_answer` | `panyaforge rag verify` |
| 6-Stratum Budget Optimizer | `panyaforge_budget_pack` | `panyaforge rag budget-pack` |
| Code Impact / Hotspots / Trace | `panyaforge_code_impact` | `panyaforge graph code-impact` |
| Causal Decision Lineage ("Why?") | `panyaforge_explain_why` | `panyaforge graph why` |
| Bi-Temporal Time-Travel | `panyaforge_graph_time_travel` | `panyaforge graph time-travel` |
| Agentic Multi-Hop PRF Search | `panyaforge_rag_agentic` | `panyaforge rag agentic` |
| RAPTOR Summary Pyramid | `panyaforge_raptor_query` | `panyaforge rag raptor` |
| Sleep Consolidation & Skills | `panyaforge_brain_consolidate`, `panyaforge_brain_skills` | `panyaforge brain consolidate`, `panyaforge brain skills` |
| Live Watcher Sync & Blackboard | `panyaforge_brain_watch_sync`, `panyaforge_blackboard_post`, `panyaforge_blackboard_read` | `panyaforge brain watch`, `panyaforge brain blackboard` |
| Signed CRDT Sync Bundle | `panyaforge_sync_bundle` | `panyaforge brain sync-bundle` |
| Feedback & Fine-Tune Flywheel | `panyaforge_feedback_log`, `panyaforge_flywheel_run` | `panyaforge bridge feedback`, `panyaforge bridge flywheel` |

---

## Part II: PanyaForge v5 Neuro-Hippocampal Architecture (Phases 41–50 — Beating HippoRAG v2 ICML'25 & Predicted HippoRAG v3)

> **Neuro-Hippocampal Bipartite Dual-Graph · Deterministic Recognition Memory · Dentate-Gyrus Pattern Separation · 7-Intent Conductance · CA3 Pattern Completion · Hebbian Synaptic Plasticity · Wave-2 Inhibitory PPR & Prospective Prefetch**
>
> Part I (Phases 25–38) established PanyaForge's zero-LLM Beyond-Paper foundation over static RAG and GraphRAG baselines. **Part II (Phases 41–50)** introduces the **PanyaForge v5 Neuro-Hippocampal Retrieval Engine** — built specifically to surpass **HippoRAG v2 (ICML'25)** and even a strong **Predicted HippoRAG v3** baseline (Dual-Graph + Supernodes + Intent Conductance + Hub Inhibition, static single-wave) across bilingual multi-hop, temporal, associative, continual-learning, and causal reasoning workloads — while remaining **100% Pure Rust, zero-LLM on the retrieval path, fail-closed scoped, and SHA-256 deterministic**.

```mermaid
flowchart TD
    Query["Bilingual EN/TH/Code Query + Optional as_of & active_file"]

    subgraph P41["Phase 41: Bipartite Dual-Graph & O(Δ) Patching"]
        DG["hippo_dual_graph.json: Phrases + Passages + Triples + 48 EN-TH & 50 Acronym Synonymy"]
    end

    subgraph P42["Phase 42: Recognition Memory & CSR PPR"]
        RM["Deterministic Recognition Memory (Triple + Passage Seeder)"]
        PPR["Dual-Seeded CSR PPR (HippoV2Faithful vs PanyaForgeEnhanced)"]
    end

    subgraph P43["Phase 43: Dentate-Gyrus, Conductance & Time-Travel"]
        DGPS["Dentate-Gyrus Pattern Separation (Hub Inhibition + Greedy Orthogonalization)"]
        COND["7-Intent Relation-Typed Conductance + Bi-Temporal as_of inside PPR"]
    end

    subgraph P44["Phase 44: Supernodes & CA3 Pattern Completion"]
        SUP["Per-Namespace Multi-Resolution Community Supernodes"]
        CA3["CA3 Latent Bridges (Adamic-Adar + Resource Allocation + Synonym Triangles)"]
    end

    subgraph P45["Phase 45: Hebbian Synaptic Plasticity"]
        HEBB["BCM/Oja Soft-Bounded LTP <=2.20x / LTD >=0.25x + Ebbinghaus Decay (synaptic_weights.json)"]
    end

    subgraph P46["Phase 46: Wave-2 Inhibitory PPR & Prospective Prefetch"]
        SUFF["Evidence-Sufficiency Gate (Facet Coverage, PPR Entropy, unexplored_hop2_bridge)"]
        W2["Wave-2 Inhibitory Re-Seeded PPR"]
        PROSP["Prospective Next-Hop Context Prefetch (panyaforge_prospective_prefetch)"]
    end

    Query --> RM
    DG --> RM
    RM --> COND
    HEBB --> COND
    SUP --> COND
    CA3 --> COND
    COND --> PPR
    PPR --> DGPS
    DGPS --> SUFF
    SUFF -->|Insufficient| W2
    W2 --> DGPS
    SUFF -->|Sufficient| PROSP
    CA3 --> PROSP
```

### 7. The 6 Neuro-Hippocampal Pillars (Phases 41-46)

#### Phase 41: Bipartite Phrase + Passage + Triple + Bilingual Synonymy Dual-Graph
- **Unified Bipartite Representation:** Unlike flat chunk stores or entity-only KGs, PanyaForge v5 builds a unified bipartite graph persisted atomically to `<store>/graph/hippo_dual_graph.json` ([builder.rs](../src/graphrag/hippo/builder.rs), [persistence.rs](../src/graphrag/hippo/persistence.rs), [types.rs](../src/graphrag/hippo/types.rs)) combining:
  - **Phrase Nodes** (`phrase_index.rs`) with canonical normalization and corpus IDF weighting,
  - **Passage Nodes** (`passage_nodes.rs`) anchored to structure-aware Second Brain chunks,
  - **Factual Triples** (`triples.rs`) linking canonical phrases with relation types and provenance,
  - **Containment & Bilingual Synonymy Edges** (`synonymy.rs`) powered by **48 EN↔TH semantic equivalence groups** and **50 technical acronym groups** so Thai prose, English concepts, and engineering abbreviations bridge seamlessly inside the graph.
- **`O(Δ)` Incremental Patcher & Fail-Closed Scoping:** [patch.rs](../src/graphrag/hippo/patch.rs) (`patch_hippo_dual_graph_for_docs`) incrementally updates only modified or deleted document subgraphs without rebuilding the full corpus. [scoping.rs](../src/graphrag/hippo/scoping.rs) (`filter_hippo_dual_graph_by_scopes`) enforces fail-closed namespace isolation with zero disk writes for scoped guest requests.

#### Phase 42: Deterministic Recognition Memory + Dual-Seeded CSR PPR
- **Zero-LLM Recognition Memory:** HippoRAG v2 relies on LLM calls to filter candidate triples during recognition memory. PanyaForge replaces that bottleneck with deterministic lexical, IDF, and structural scoring over factual triples ([triple_scorer.rs](../src/graphrag/hippo/triple_scorer.rs), [recognition.rs](../src/graphrag/hippo/recognition.rs)) paired with dense/lexical passage seeding ([passage_seeder.rs](../src/graphrag/hippo/passage_seeder.rs)).
- **Dual-Seeded CSR Personalized PageRank:** [adjacency.rs](../src/graphrag/hippo/adjacency.rs) and [ppr.rs](../src/graphrag/hippo/ppr.rs) execute deterministic power-iteration PPR over a compact Compressed Sparse Row (CSR) adjacency matrix seeded jointly from recognized phrase nodes and top passage nodes (`passage_weight` default `0.22`).
- **Dual Retrieval Modes (`HippoRetrievalMode`):** [query.rs](../src/graphrag/hippo/query.rs) and [query_types.rs](../src/graphrag/hippo/query_types.rs) expose both **`HippoV2Faithful`** (faithful zero-LLM HippoRAG v2 formulation for apples-to-apples benchmarking) and **`PanyaForgeEnhanced`** (bi-temporal active-belief aware, integrated with Phases 43–46).

#### Phase 43: Dentate-Gyrus Pattern Separation, 7-Intent Relation-Typed Conductance & Bi-Temporal `as_of` Time-Travel inside PPR
- **Dentate-Gyrus Pattern Separation:** [pattern_separation.rs](../src/graphrag/hippo/pattern_separation.rs) prevents generic high-degree hub nodes (e.g., `"rust"`, `"database"`) from hijacking PPR mass via **hub inhibition** (`compute_hub_inhibition_map`, default `hub_inhibition = 0.65`) and eliminates redundant near-duplicate top passages via **greedy orthogonalization** (`orthogonalize_ranked_hits`).
- **7-Intent Relation-Typed Conductance:** [intent.rs](../src/graphrag/hippo/intent.rs) classifies every query into one of 7 intents — `temporal`, `causal`, `multihop`, `thematic`, `code`, `procedural`, or `balanced` — and [conductance.rs](../src/graphrag/hippo/conductance.rs) modulates per-relation edge transition conductance dynamically during PPR diffusion so causal queries flow along decision/evidence edges while code queries flow along call/module edges.
- **Bi-Temporal `as_of` Time-Travel inside PPR:** [temporal_filter.rs](../src/graphrag/hippo/temporal_filter.rs) applies point-in-time `as_of` (`YYYY-MM-DD` or RFC3339) valid-time and transaction-time pruning *directly inside the dual-graph prior to PPR diffusion*, preventing superseded historical beliefs from absorbing or leaking random-walk probability mass (`1.000` Temporal accuracy).

#### Phase 44: Per-Namespace Multi-Resolution Community Supernodes & CA3 Structural Pattern Completion
- **Per-Namespace Multi-Resolution Community Supernodes:** [supernodes.rs](../src/graphrag/hippo/supernodes.rs) and [multires.rs](../src/graphrag/hippo/multires.rs) attach hierarchical macro community supernodes computed **strictly per namespace** (guarded by `verify_overlay_scope_isolation`), giving PPR macro thematic reach (`1.000` Thematic) with zero cross-tenant leakage.
- **CA3 Structural Pattern Completion:** [completion.rs](../src/graphrag/hippo/completion.rs) and [completion_types.rs](../src/graphrag/hippo/completion_types.rs) reconstruct unwritten latent associations when direct edges do not yet exist by combining **Adamic-Adar**, **Resource Allocation**, and **Synonym-Triangle latent bridges** (`predict_latent_bridges`, `predict_links_for_phrase`, `predict_links_scoped`).

#### Phase 45: Hebbian Synaptic Plasticity Engine
- **Soft-Bounded BCM/Oja LTP & LTD:** [plasticity.rs](../src/graphrag/hippo/plasticity.rs) and [plasticity_types.rs](../src/graphrag/hippo/plasticity_types.rs) adapt dual-graph edge multipliers directly from retrieval feedback and verifier groundings (`extract_feedback_plasticity_signals`, `extract_verification_plasticity_signals`) using soft-bounded BCM/Oja plasticity:
  - **Long-Term Potentiation (LTP):** softly bounded at **`<= 2.20x`** for consistently helpful, verified retrieval pathways.
  - **Long-Term Depression (LTD):** softly bounded at **`>= 0.25x`** for contradicted, superseded, or noisy pathways (`1.000` Continual conflict resolution).
- **Ebbinghaus Homeostatic Decay:** `apply_homeostatic_decay` gradually relaxes idle synaptic weights back toward `1.0x`, preventing stale reinforcement from locking out newer facts.
- **Atomic Mutex-Locked Store & Deep-Purge on Exclude:** [plasticity_store.rs](../src/graphrag/hippo/plasticity_store.rs) persists weights atomically under an in-process mutex to `<store>/graph/synaptic_weights.json`, restricts `plasticity_train` / `plasticity_reset` to master or local access, and **deep-purges all synaptic edges referencing excluded passages on `brain exclude`** (`purge_synaptic_edges_for_passages`) so excluded content leaves zero weight-level residue.

#### Phase 46: Iterative Evidence-Sufficiency Wave-2 Inhibitory Re-Seeded PPR & Prospective / Anticipatory Next-Hop Context Prefetch
- **Iterative Evidence-Sufficiency Wave-2 Inhibitory Re-Seeded PPR:** [sufficiency.rs](../src/rag/sufficiency.rs) diagnoses whether Wave-1 evidence is complete by inspecting **facet coverage**, **PPR entropy**, and **`unexplored_hop2_bridge`** signals. When evidence is insufficient, [wave2_ppr.rs](../src/rag/wave2_ppr.rs) applies inhibitory suppression to already-retrieved Wave-1 passages/hubs and launches a targeted Wave-2 re-seeded PPR diffusion to uncover missing second-hop evidence.
- **Prospective / Anticipatory Next-Hop Context Prefetch:** [prospective.rs](../src/rag/prospective.rs) and [prospective_types.rs](../src/rag/prospective_types.rs) power `panyaforge_prospective_prefetch` (CLI: `panyaforge rag prospective`), proactively assembling the next-hop context an agent will need next — fusing Wave-2 PPR hits, CA3 latent bridges, causal decision ADRs, recurring developer workflows, and repository code blast-radius around `--active-file`, strictly under fail-closed guest scoping.

---

### 8. Measured 8-Architecture x 7-Category Release-Mode Benchmark Leaderboard

The Phase 47 benchmark harness ([benchmark_v5_corpus.rs](../src/bridge/benchmark_v5_corpus.rs), [benchmark_v5_cases.rs](../src/bridge/benchmark_v5_cases.rs), [benchmark_v5_runners.rs](../src/bridge/benchmark_v5_runners.rs), [benchmark_v5_report.rs](../src/bridge/benchmark_v5_report.rs)) expands the Part I arena to **8 architectures across 7 engineering categories** in release mode (`51` bilingual documents, `28` bilingual EN/TH/code cases, **SHA-256 deterministic** corpus fingerprint, `top_k = 5`).

#### 8.1 Full 8-Architecture Release-Mode Leaderboard

| Rank | Architecture | Overall | PanyaForge v5 Gain (`+Δ`) | P50 Latency (ms) |
|---:|---|---:|---:|---:|
| **#1** | **PanyaForge v5 Full-Stack** | **`0.896`** | `baseline` | `117.60 ms` *(P95: `151.70 ms`)* |
| #2 | HippoRAG v2 (ICML'25) | `0.792` | **`+0.104`** | `16.31 ms` |
| #3 | HippoRAG v3 (Predicted)* | `0.791` | **`+0.104`** | `19.66 ms` |
| #4 | HippoRAG v1 PPR | `0.705` | **`+0.191`** | `2.29 ms` |
| #5 | Naive Hybrid RRF | `0.669` | **`+0.227`** | `1.22 ms` |
| #6 | BM25 Plain | `0.663` | **`+0.233`** | `0.97 ms` |
| #7 | GraphRAG Standard | `0.652` | **`+0.244`** | `13.81 ms` |
| #8 | Dense Vector | `0.594` | **`+0.302`** | `1.16 ms` |

*\*`HippoRAG v3 (Predicted)` = Dual-Graph + Community Supernodes + Intent Conductance + Hub Inhibition (static single-wave without Hebbian plasticity, Wave-2 inhibitory re-seeding, or full-stack bi-temporal/CA3/verifier fusion).*

#### 8.2 `#1 PanyaForge v5 Full-Stack` Detailed 7-Category & Quality Profile

| Metric / Category | Measured Release-Mode Score | Engineering Driver |
|---|---:|---|
| **Overall Composite** | **`0.896`** | `#1` across all 8 architectures (`+0.104` ahead of both HippoRAG v2 & Predicted v3) |
| **Recall@5** | **`0.911`** | Dual-seeded CSR PPR + Wave-2 inhibitory re-seeding + MaxSim reranking |
| **MRR** | **`0.929`** | Recognition memory + 7-intent relation-typed conductance |
| **NDCG@5** | **`0.877`** | Dentate-Gyrus pattern separation (hub inhibition + greedy orthogonalization) |
| **Multi-Hop** | **`0.750`** | Bipartite phrase-passage dual-graph + `unexplored_hop2_bridge` Wave-2 PPR |
| **Temporal** | **`1.000`** | Bi-temporal `as_of` graph filtering directly inside PPR + active-belief revision |
| **Proximity** | **`1.000`** | Zero-weight bilingual EN/TH/code MaxSim + tight-span proximity reranker |
| **Thematic** | **`1.000`** | Per-namespace multi-resolution community supernodes + 3-level RAPTOR pyramid |
| **Assoc / CA3** | **`0.500`** | 48 EN↔TH + 50 acronym synonymy edges + CA3 Adamic-Adar / RA / Synonym-Triangle bridges |
| **Continual** | **`1.000`** | Soft-bounded Hebbian BCM/Oja LTP (`<=2.20x`) / LTD (`>=0.25x`) + Ebbinghaus decay |
| **Causal** | **`1.000`** | Causal intent conductance + Decision Lineage (`Problem → Evidence → Decision → Outcome`) |
| **Faithfulness** | **`0.973`** | Sub-millisecond deterministic claim/citation verifier + BiDi/ZWSP rule guardrail |
| **Latency (P50 / P95)** | **`117.60 ms` / `151.70 ms`** | Full-stack neuro-hippocampal + Wave-2 + verification budget still well under 160 ms on local CPU with zero LLM latency |

#### 8.3 Why PanyaForge v5 Beats HippoRAG v2 (ICML'25) & Predicted HippoRAG v3 by `+0.104`

1. **Static Single-Wave vs. Adaptive Closed-Loop Memory:** Both HippoRAG v2 (`0.792`) and Predicted HippoRAG v3 (`0.791`) run a single static pass over a frozen graph. When beliefs mutate, feedback exposes a noisy bridge, or Wave-1 misses a second-hop facet, static PPR cannot self-correct. PanyaForge v5 combines **bi-temporal `as_of` PPR pruning**, **Hebbian LTP/LTD synaptic plasticity (`1.000` Continual)**, and **Wave-2 inhibitory re-seeded PPR** to close the `+0.104` gap deterministically.
2. **Zero-LLM Full-Stack Latency Budget:** While pure single-pass baselines run in `1–20 ms`, they sacrifice `+0.104` to `+0.302` in composite accuracy and still require external LLM extraction/recognition calls in their paper formulations. PanyaForge v5 delivers **`0.896` overall and `0.973` faithfulness in `117.60 ms` P50 (`151.70 ms` P95)** locally in Pure Rust with **zero external LLM calls**.

---

### 9. PanyaForge v5 CLI & MCP Quickstart

```bash
# Build or inspect the Phase 41 bipartite phrase+passage+synonymy dual-graph
panyaforge graph hippo-build --json
panyaforge graph hippo-build --dry-run --namespace core --json

# Query via Phase 42-46 Dual-Seeded PPR (with 7-intent conductance, as_of time-travel, and Wave-2)
panyaforge graph hippo-query "Why did we replace MongoDB with PostgreSQL 17?" \
  --mode enhanced --conductance --wave2 --as-of 2026-03-15 --json

# Predict unwritten latent bridges via Phase 44 CA3 Structural Pattern Completion
panyaforge graph predict-links --target "PostgreSQL 17" --top-k 10 --json

# Inspect, train (LTP/LTD + Ebbinghaus decay), or reset Phase 45 Hebbian Synaptic Plasticity
panyaforge graph plasticity --action stats --json
panyaforge graph plasticity --action train --json

# Prefetch Phase 46 anticipatory next-hop context for an active file & task
panyaforge rag prospective "Refactor bi-temporal PPR conductance" \
  --active-file src/graphrag/hippo/conductance.rs --json

# Reproduce the full 8-Architecture x 7-Category benchmark leaderboard
panyaforge bridge benchmark --action run --no-save --markdown
```

| Phase 41–47 Capability | MCP Tool Name (`src/mcp_brain.rs`) | CLI Equivalent (`src/cli_brain.rs`) |
|---|---|---|
| Dual-Graph Build / Stats / Query / Conductance / Wave-2 / CA3 / Supernodes / Plasticity | `panyaforge_hippo_graph` *(actions: `stats`, `build`, `query`, `conductance`, `wave2`, `predict_links`, `supernodes`, `plasticity`, `plasticity_train`, `plasticity_reset`)* | `panyaforge graph hippo-build`, `hippo-query`, `predict-links`, `plasticity` |
| Anticipatory Next-Hop Context Prefetch | `panyaforge_prospective_prefetch` | `panyaforge rag prospective` |
| 8-Architecture × 7-Category Benchmark Arena | `panyaforge_run_benchmark` | `panyaforge bridge benchmark` |

---

*Built in 100% Pure Rust for offline-first, verifiable, multi-agent engineering teams. For full API payloads and deployment guides, see [SECOND_BRAIN_MCP.md](SECOND_BRAIN_MCP.md), [HYBRID_RAG_AND_GRAPHRAG.md](HYBRID_RAG_AND_GRAPHRAG.md), [BRAIN_TO_FINETUNE_BRIDGE.md](BRAIN_TO_FINETUNE_BRIDGE.md), and [vps.md](vps.md).*
