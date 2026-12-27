# Brain-to-Fine-Tune Bridge Guide · คู่มือเชื่อมต่อ Second Brain สู่ Fine-Tuning, RAGAS Eval และ OpenAI Proxy

> **EN:** Turn PanyaForge's shared **Universal Second Brain** (explicit memories + multi-source documents + Hybrid RAG + Knowledge Graph / GraphRAG) directly into schema-validated fine-tuning datasets, evaluate retrieval and grounding quality with Pure-Rust RAGAS metrics, and serve any local LLM behind a Second-Brain-augmented OpenAI-compatible proxy.
>
> **TH:** เปลี่ยน **Universal Second Brain** ของ PanyaForge (ความทรงจำส่วนตัว + เอกสาร/โค้ด/โน้ต + Hybrid RAG + Knowledge Graph / GraphRAG) ให้กลายเป็นชุดข้อมูล Fine-Tuning ที่ผ่านการตรวจสคีมาและลบข้อมูลลับอัตโนมัติ พร้อมประเมินผลด้วยตัวชี้วัด RAGAS แบบ Pure-Rust และเปิด OpenAI-Compatible Proxy เสริมบริบทให้โมเดล LLM ในเครื่องแบบครบวงจร

---

## Table of Contents · สารบัญ

1. [Closed-Loop Vision · วิสัยทัศน์ระบบปิดแบบครบวงจร](#1-closed-loop-vision--วิสัยทัศน์ระบบปิดแบบครบวงจร)
2. [6-Track Dataset Synthesizer · ระบบสังเคราะห์ชุดข้อมูล Fine-Tuning 6 เส้นทาง](#2-6-track-dataset-synthesizer--ระบบสังเคราะห์ชุดข้อมูล-fine-tuning-6-เส้นทาง)
   - [2.1 Overview of All 6 Tracks · ภาพรวมทั้ง 6 เส้นทาง](#21-overview-of-all-6-tracks--ภาพรวมทั้ง-6-เส้นทาง)
   - [2.2 Track-by-Track Schemas & Synthesis Logic · สคีมา JSONL และหลักการทำงานรายเส้นทาง](#22-track-by-track-schemas--synthesis-logic--สคีมา-jsonl-และหลักการทำงานรายเส้นทาง)
   - [2.3 Defense-in-Depth Redaction, Validation & Deterministic Splitting · การลบข้อมูลลับ ตรวจสคีมา และแบ่งข้อมูล](#23-defense-in-depth-redaction-validation--deterministic-splitting--การลบข้อมูลลับ-ตรวจสคีมา-และแบ่งข้อมูล)
   - [2.4 1-Click Full Suite Export (`panyaforge bridge suite`) · ส่งออกครบ 6 เส้นทางในคำสั่งเดียว](#24-1-click-full-suite-export-panyaforge-bridge-suite--ส่งออกครบ-6-เส้นทางในคำสั่งเดียว)
   - [2.5 Hardware-Aware Recommendations (`/api/finetune/recommend-from-brain`) · แนะนำคอนฟิกเทรนตามฮาร์ดแวร์](#25-hardware-aware-recommendations-apifinetunerecommend-from-brain--แนะนำคอนฟิกเทรนตามฮาร์ดแวร์)
3. [Pure-Rust RAGAS Evaluation & Mode Comparator · ระบบประเมินผล RAGAS และเปรียบเทียบโหมดค้นคืน](#3-pure-rust-ragas-evaluation--mode-comparator--ระบบประเมินผล-ragas-และเปรียบเทียบโหมดค้นคืน)
   - [3.1 All 8 Bounded Metrics · ตัวชี้วัดทั้ง 8 ตัว](#31-all-8-bounded-metrics--ตัวชี้วัดทั้ง-8-ตัว)
   - [3.2 Zero-Label Self-Eval Generation · สร้างชุดทดสอบอัตโนมัติโดยไม่ต้องติดป้ายเอง](#32-zero-label-self-eval-generation--สร้างชุดทดสอบอัตโนมัติโดยไม่ต้องติดป้ายเอง)
   - [3.3 6-Mode Retrieval Comparator · เปรียบเทียบโหมดค้นคืนทั้ง 6 โหมด](#33-6-mode-retrieval-comparator--เปรียบเทียบโหมดค้นคืนทั้ง-6-โหมด)
   - [3.4 Bilingual Diagnostics · ระบบวินิจฉัยปัญหาและแนวทางแก้ไข](#34-bilingual-diagnostics--ระบบวินิจฉัยปัญหาและแนวทางแก้ไข)
   - [3.5 50-Entry History, Regression Diffing & Markdown Export · ประวัติ 50 รอบ การเทียบ Regression และส่งออก Markdown](#35-50-entry-history-regression-diffing--markdown-export--ประวัติ-50-รอบ-การเทียบ-regression-และส่งออก-markdown)
4. [OpenAI-Compatible Second Brain Proxy · พร็อกซีมาตรฐาน OpenAI ที่เสริมบริบท Second Brain](#4-openai-compatible-second-brain-proxy--พร็อกซีมาตรฐาน-openai-ที่เสริมบริบท-second-brain)
   - [4.1 Endpoints (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`)](#41-endpoints-v1chatcompletions-v1embeddings-v1models)
   - [4.2 Model Alias Routing · การเลือกโหมดค้นคืนผ่านชื่อโมเดล](#42-model-alias-routing--การเลือกโหมดค้นคืนผ่านชื่อโมเดล)
   - [4.3 `"auto"` Local Engine Discovery · ค้นหาเซิร์ฟเวอร์โมเดลในเครื่องอัตโนมัติ](#43-auto-local-engine-discovery--ค้นหาเซิร์ฟเวอร์โมเดลในเครื่องอัตโนมัติ)
   - [4.4 Multi-Turn Follow-Up Contextualizer · ระบบเชื่อมบริบทคำถามต่อเนื่องหลายรอบ](#44-multi-turn-follow-up-contextualizer--ระบบเชื่อมบริบทคำถามต่อเนื่องหลายรอบ)
   - [4.5 `dry_run` Inspection Mode & Prompt-Boundary Isolation · โหมดตรวจสอบ `dry_run` และขอบเขตป้องกัน Prompt Injection](#45-dry_run-inspection-mode--prompt-boundary-isolation--โหมดตรวจสอบ-dry_run-และขอบเขตป้องกัน-prompt-injection)
   - [4.6 SSRF & Secret-Leakage Hardening · การป้องกัน SSRF และข้อมูลลับรั่วไหล](#46-ssrf--secret-leakage-hardening--การป้องกัน-ssrf-และข้อมูลลับรั่วไหล)
   - [4.7 Concrete Usage Examples (`curl` & Python `openai` SDK) · ตัวอย่างการใช้งานจริง](#47-concrete-usage-examples-curl--python-openai-sdk--ตัวอย่างการใช้งานจริง)
5. [CLI, HTTP API & Storage Reference · สรุปคำสั่ง CLI, API และตำแหน่งไฟล์](#5-cli-http-api--storage-reference--สรุปคำสั่ง-cli-api-และตำแหน่งไฟล์)
6. [Closed-Loop Self-Improving Flywheel, Verifier Feedback & Benchmark Harness (Phases 28–38) · วงจร Flywheel พัฒนาตัวเอง ฟีดแบ็กจาก Verifier และชุด Benchmark 6 สถาปัตยกรรม](#6-closed-loop-self-improving-flywheel-verifier-feedback--benchmark-harness-phases-2838--วงจร-flywheel-พัฒนาตัวเอง-ฟีดแบ็กจาก-verifier-และชุด-benchmark-6-สถาปัตยกรรม)
   - [6.1 Retrieval Feedback Telemetry & Automatic Capture · ระบบเก็บ Telemetry และจับข้อผิดพลาดอัตโนมัติ](#61-retrieval-feedback-telemetry--automatic-capture--ระบบเก็บ-telemetry-และจับข้อผิดพลาดอัตโนมัติ)
   - [6.2 Automatic Hard-Negative Mining, Causal Decision-Lineage SFT & Workflow Skill SFT · การขุด Hard Negative และสังเคราะห์ชุดฝึกเชิงเหตุผลและเวิร์กโฟลว์](#62-automatic-hard-negative-mining-causal-decision-lineage-sft--workflow-skill-sft--การขุด-hard-negative-และสังเคราะห์ชุดฝึกเชิงเหตุผลและเวิร์กโฟลว์)
   - [6.3 Closed-Loop A/B Regression Gate & Cycle Ledger · เกณฑ์ตรวจ Regression แบบ A/B และสมุดบัญชีรอบ Flywheel](#63-closed-loop-ab-regression-gate--cycle-ledger--เกณฑ์ตรวจ-regression-แบบ-ab-และสมุดบัญชีรอบ-flywheel)
   - [6.4 Reproducible 6-Architecture Benchmark Harness · ชุดทดสอบ 6 สถาปัตยกรรมแบบทำซ้ำได้](#64-reproducible-6-architecture-benchmark-harness--ชุดทดสอบ-6-สถาปัตยกรรมแบบทำซ้ำได้)
7. [Dual Continual-Learning Loop (Non-Parametric Hebbian Plasticity + Parametric Fine-Tune Flywheel) · วงจรเรียนรู้ต่อเนื่องแบบคู่](#7-dual-continual-learning-loop-non-parametric-hebbian-plasticity--parametric-fine-tune-flywheel--วงจรเรียนรู้ต่อเนื่องแบบคู่)

---

## 1. Closed-Loop Vision · วิสัยทัศน์ระบบปิดแบบครบวงจร

**EN:** Most AI workflows treat memory/RAG and fine-tuning as disconnected islands: your notes and coding decisions sit in a vector store, while your local LLM remains generic, uncalibrated on citations, and blind to your architecture. PanyaForge's `src/bridge/` layer closes that loop in **pure Rust**:

**TH:** ระบบ AI ทั่วไปมักแยกคลังความรู้ (RAG/Memory) ออกจากกระบวนการ Fine-Tuning ทำให้โมเดลในเครื่องยังคงตอบแบบกว้างๆ อ้างอิงแหล่งข้อมูลผิดพลาด หรือไม่เข้าใจกติกาเฉพาะของโปรเจกต์ ชั้น `src/bridge/` ของ PanyaForge จึงเชื่อมทั้ง 4 ขั้นตอนเข้าด้วยกันเป็นวงจรพัฒนาตัวเองแบบ **Pure Rust**:

```mermaid
flowchart LR
    B["1. Universal Second Brain<br/>Memories · Docs · Sessions · Code<br/>Hybrid RAG + GraphRAG"] --> D["2. 6-Track Dataset Synthesizer<br/>rag_sft · graph_sft · embedding_triplets<br/>rag_dpo · memory_sft · mcp_tool_calling"]
    D --> F["Fine-Tuning Studio<br/>/api/finetune/recommend-from-brain<br/>MLX · Unsloth · TRL · DeepSpeed"]
    F --> S["Local Serving Engine<br/>vLLM · SGLang · MLX · Ollama · llama.cpp"]
    B --> E["3. Pure-Rust RAGAS Eval<br/>8 Metrics · 6-Mode Compare<br/>50-Run History · Diff · MD Export"]
    E -->|"Diagnostics guide<br/>RAG-SFT / DPO / graph build"| D
    B --> P["4. OpenAI Second Brain Proxy<br/>/v1/chat/completions · /v1/embeddings<br/>Model Aliases · auto Discovery · SSRF Guard"]
    S <-->|"Augmented Prompt<br/>& Grounded Reply"| P
    P -->|"New sessions &<br/>durable decisions"| B
```

### How the 4 Stages Reinforce Each Other · วงจรเสริมพลังทั้ง 4 ขั้นตอน

1. **Accumulate Knowledge (สะสมความรู้):** Store durable preferences/decisions (`panyaforge brain remember`) and ingest notes, repositories, AI sessions, and OCR/ASR outputs (`panyaforge brain sync`).
2. **Synthesize Training Curricula (สังเคราะห์ชุดฝึก):** Export 6 complementary JSONL tracks (`src/bridge/datasets.rs`) covering grounded RAG citations, multi-hop graph CoT, hard-negative embeddings, anti-hallucination DPO, personal memory distillation, and MCP tool-calling trajectories.
3. **Measure & Diagnose (วัดผลและวินิจฉัย):** Run zero-label Pure-Rust RAGAS benchmarks (`src/bridge/eval.rs`) across all 6 retrieval modes; low citation accuracy or faithfulness automatically points you to `rag_sft`/`rag_dpo`, while low entity coverage points to `panyaforge graph build`.
4. **Serve with Live Context (ให้บริการพร้อมบริบทสด):** Point any OpenAI-compatible client (Cursor, Continue, Cline, Open WebUI, custom Python apps) to PanyaForge's `/v1` proxy (`src/bridge/proxy.rs`) to combine your newly fine-tuned local model with live Hybrid RAG / GraphRAG retrieval.

---

## 2. 6-Track Dataset Synthesizer · ระบบสังเคราะห์ชุดข้อมูล Fine-Tuning 6 เส้นทาง

Implemented in [`src/bridge/datasets.rs`](../src/bridge/datasets.rs) and exposed via [`src/cli_brain.rs`](../src/cli_brain.rs) and [`src/server/routes_brain.rs`](../src/server/routes_brain.rs).

### 2.1 Overview of All 6 Tracks · ภาพรวมทั้ง 6 เส้นทาง

| # | Format ID | Rust Source | Catalog `recommended_paradigm` | Validator / Trainer Paradigm | Default Output Directory | Core Purpose (EN / TH) |
|---:|---|---|---|---|---|---|
| 1 | `rag_sft` | `BrainDatasetFormat::RagSft` | `sft_chatml` | `sft_chatml` | `<store>/exports/brain_rag_sft/` | Citation-grounded ChatML RAG + ~15% abstention negatives · ตอบอ้างอิง `[1]` และปฏิเสธเมื่อไม่มีหลักฐาน |
| 2 | `graph_sft` | `BrainDatasetFormat::GraphSft` | `reasoning_cot` | `sft_chatml` *(with `<think>` blocks)* | `<store>/exports/brain_graph_sft/` | Multi-hop paths, community synthesis & entity-claim CoT · ให้เหตุผลหลายช่วงจากกราฟความรู้ใน `<think>...</think>` |
| 3 | `embedding_triplets` | `BrainDatasetFormat::EmbeddingTriplets` | `embedding` | `embeddings` | `<store>/exports/brain_embedding_triplets/` | Contrastive `(query, positive, negative)` with BM25/lexical hard negatives · ปรับจูนโมเดลค้นหา (เช่น BGE-M3) |
| 4 | `rag_dpo` | `BrainDatasetFormat::RagDpo` | `dpo` | `dpo` | `<store>/exports/brain_rag_dpo/` | Grounded/abstention `chosen` vs hallucinated `rejected` pairs · คัดกรองลดอาการแต่งเรื่องหลังทำ SFT |
| 5 | `memory_sft` | `BrainDatasetFormat::MemorySft` | `sft_chatml` | `sft_chatml` | `<store>/exports/brain_memory_sft/` | Distills pinned rules, preferences, ADRs & bug fixes · กลั่นความทรงจำและมาตรฐานส่วนตัวของเจ้าของระบบ |
| 6 | `mcp_tool_calling` | `export_mcp_tool_calling_dataset` | `tool_calling` | `tool_calling` | `<store>/exports/brain_mcp_tool_calling/` | Multi-turn OpenAI function-calling across all 5 PanyaForge MCP tools · ฝึกเอเจนต์เลือกเรียกเครื่องมือ MCP เอง |

> **Inspect the full bilingual catalog at runtime:** `GET /api/finetune/brain-formats` returns `brain_dataset_formats_catalog()` with EN/TH titles, descriptions, schema previews, and ideal use cases for all 6 tracks.
>
> **Note on `graph_sft` paradigm naming:** The catalog labels `graph_sft` as `"reasoning_cot"` to distinguish `<think>...</think>` reasoning data, while schema validation (`validation_paradigm`) and `/api/finetune/recommend-from-brain` map it to `FinetuneParadigm::SftChatml` (`"sft_chatml"`) with `max_seq_len = 4096` so standard ChatML trainers consume it directly.

---

### 2.2 Track-by-Track Schemas & Synthesis Logic · สคีมา JSONL และหลักการทำงานรายเส้นทาง

All tracks automatically detect Thai-dominant text (`is_thai_dominant`: `thai >= 4 && thai * 3 >= latin`) and switch system/user/assistant templates between Thai and English accordingly.

#### Track 1: `rag_sft` — Grounded RAG + Abstention ChatML SFT

- **Inputs:** Namespace-filtered `BrainChunk`s (or synthesized directly from `BrainDocument`s if chunks are not built yet; minimum 12 non-NUL trimmed characters).
- **Grounded examples:** Formats the target chunk as `[1]` plus 1 hard distractor passage `[2]` mined via BM25 -> lexical overlap (with 3-char sliding Thai shingles) -> deterministic distinct fallback. The assistant answers strictly from `[1]` with inline citation `[1]`.
- **Abstention negatives (~15%):** When `include_abstention_negatives: true` (default; disable via `--no-abstention`), reserves ~15% (`ABSTENTION_RATIO = 0.15`) of the budget for questions paired only with 2 **unrelated** distractors (lowest lexical overlap from distinct docs), teaching the model to refuse rather than hallucinate.

```json
{
  "messages": [
    { "role": "system", "content": "You are a grounded Second Brain assistant. Answer the user's question strictly using the numbered context passages [1], [2], ... Cite supporting passages inline like [1]. If the provided passages do not contain the answer, clearly state that the context does not contain enough information instead of guessing." },
    { "role": "user", "content": "Context:\n[1] (Architecture Notes > Hybrid RAG)\nHybrid search fuses BM25F with vector embeddings via RRF.\n\n[2] (Backup Guide)\nRun nightly snapshots...\n\nQuestion: What are the key details explained about \"Architecture Notes (Hybrid RAG)\" in the provided context?" },
    { "role": "assistant", "content": "According to \"Architecture Notes (Hybrid RAG)\", Hybrid search fuses BM25F with vector embeddings via RRF. [1]" }
  ],
  "source": "brain_rag_sft",
  "namespace": "default",
  "doc_id": "doc-1",
  "chunk_id": "chunk-1",
  "abstention": false
}
```

#### Track 2: `graph_sft` — Knowledge Graph Multi-Hop CoT SFT

- **Inputs:** `KnowledgeGraphSnapshot` (entities, directed edges, verified claims, communities) loaded or built via `load_or_build_graph`, optionally filtered by `namespace`.
- **3 Reasoning Trace Sub-Types** (all emit `<think>...</think>` followed by a concise grounded final answer):
  1. `reasoning_type: "multi_hop"` (`hops: 2`, `entities: [src, mid, dst]`): 2-hop directed chains `A --[r1]--> B --[r2]--> C` prioritized by entity PageRank & degree, enriched with edge evidence snippets, claims, and community context.
  2. `reasoning_type: "community_synthesis"` (`hops: 1`, `community_id: N`): Global cluster synthesis ordered by `rank_score`, combining top entities, dominant relations, key findings, member claims, and EN/TH summaries.
  3. `reasoning_type: "entity_claims"` (`hops: 0 | 1`, `entities: [ent]`): Entity role analysis combining outgoing/incoming relations, verified claims with confidence scores, and community placement.

```json
{
  "messages": [
    { "role": "system", "content": "You are a Knowledge Graph reasoning assistant. Walk through entities, directed relations, verified claims, and community summaries inside <think>...</think> tags, then provide a concise, grounded final answer." },
    { "role": "user", "content": "Knowledge Graph Subgraph:\nEntities:\n- Proxy [symbol]: ...\nDirected Relations:\n1. Proxy --[calls]--> HybridRAG (weight=2.00)\n2. HybridRAG --[reads]--> Bm25Index (weight=1.50)\nQuestion: Trace how \"Proxy\" connects to \"Bm25Index\" across the knowledge graph, citing intermediate entities, relations, and claims." },
    { "role": "assistant", "content": "<think>\n1. Start at entity 'Proxy' (symbol).\n2. Hop 1: 'Proxy' --[calls]--> 'HybridRAG' (symbol).\n3. Hop 2: 'HybridRAG' --[reads]--> 'Bm25Index' (symbol).\n</think>\n\n\"Proxy\" connects to \"Bm25Index\" in 2 hops via \"HybridRAG\": Proxy --[calls]--> HybridRAG --[reads]--> Bm25Index." }
  ],
  "source": "brain_graph_sft",
  "reasoning_type": "multi_hop",
  "hops": 2,
  "entities": ["ent-proxy", "ent-hybrid", "ent-bm25"]
}
```

#### Track 3: `embedding_triplets` — Contrastive Embedding Triplets

- **Inputs:** Requires at least **2 distinct chunks** (`chunks.len() >= 2`). Texts are cleaned and truncated to `1,600` chars (`TRIPLET_TEXT_MAX_CHARS`).
- **3-Tier Hard-Negative Mining (`mining_strategy`):**
  1. `bm25_hard_negative`: Top BM25 hit from a **different document** (`cand.doc_id != anchor.doc_id`) with distinct text — high lexical overlap, wrong document.
  2. `lexical_hard_negative`: Highest token/Thai-shingle Jaccard overlap from a distinct document when BM25 yields no alternate-doc hit.
  3. `distinct_fallback`: Deterministic FNV-1a rotation across remaining distinct chunks.

```json
{
  "query": "Hybrid RAG — bm25 vector: Hybrid search fuses BM25F lexical scores with dense embeddings via RRF.",
  "positive": "Hybrid search fuses BM25F lexical scores with dense embeddings via RRF.",
  "negative": "Configure nightly cron backups for local snapshots.",
  "doc_id": "doc-rag",
  "chunk_id": "chunk-rag-0",
  "negative_doc_id": "doc-ops",
  "negative_chunk_id": "chunk-ops-0",
  "mining_strategy": "bm25_hard_negative",
  "source": "brain_embedding_triplets"
}
```

#### Track 4: `rag_dpo` — Faithfulness Alignment DPO

- **Inputs:** Namespace-filtered chunks & documents. Uses the same hard-distractor selection and ~15% abstention budget as `rag_sft`.
- **Grounded preference pairs (`abstention: false`):** `chosen` is the `[1]`-cited grounded answer; `rejected` claims the wrong distractor excerpt without citing `[1]` (or states generic defaults when no distractor exists).
- **Abstention preference pairs (`abstention: true`):** `chosen` honestly states the context lacks the answer; `rejected` confidently hallucinates using an unrelated distractor passage `[1]`.

```json
{
  "prompt": "You are a grounded Second Brain assistant...\n\nContext:\n[1] (Auth Design)\nTokens expire after 15 minutes.\n\n[2] (Cache Policy)\nRedis TTL is 6 hours.\n\nQuestion: Based on the passages, how is \"Auth Design\" specified or handled?",
  "chosen": "According to \"Auth Design\", Tokens expire after 15 minutes. [1]",
  "rejected": "Regarding \"Auth Design\", the answer is simply: Redis TTL is 6 hours. (no citation needed).",
  "format": "dpo",
  "source": "brain_rag_dpo",
  "namespace": "default",
  "doc_id": "doc-auth",
  "chunk_id": "chunk-auth-0",
  "abstention": false
}
```

#### Track 5: `memory_sft` — Personal Memory Distillation SFT

- **Inputs:** Active (non-expired) `MemoryItem`s sorted by `pinned DESC`, `importance DESC`, `updated_at DESC`, `id ASC`.
- **Kind-Aware Prompts:** Generates tailored EN/TH questions and answers for all 8 `MemoryKind` values (`preference`, `decision`, `procedural`, `project_fact`, `bug_fix`, `bookmark`, `episodic`, `semantic`), preserving `source_ref` and `tags`.

```json
{
  "messages": [
    { "role": "system", "content": "You are a personalized Second Brain assistant distilled from the user's own preferences, architectural decisions, workflows, and project conventions. Apply their remembered rules consistently and directly." },
    { "role": "user", "content": "What technical or architectural decision did we record for \"Atomic Writes\" in namespace \"panyaforge\"?" },
    { "role": "assistant", "content": "Recorded decision for \"Atomic Writes\": Always persist JSON/JSONL files via config::atomic_write to avoid partial writes. [Tags: rust, storage]" }
  ],
  "source": "brain_memory_sft",
  "memory_id": "mem-abc123",
  "memory_kind": "decision",
  "namespace": "panyaforge",
  "pinned": true,
  "importance": 0.95
}
```

#### Track 6: `mcp_tool_calling` — Agentic MCP Tool-Calling SFT

- **Inputs:** Combines memories, chunks/documents, and the Knowledge Graph snapshot, then **round-robin interleaves** 5 balanced trajectory buckets so every PanyaForge MCP tool is represented:
  1. `panyaforge_brain_recall` — Recalling user preferences, rules, workflows, and pinned decisions.
  2. `panyaforge_rag_query` — Searching notes/code with `mode: "hybrid"` and synthesizing `[1]`-cited answers.
  3. `panyaforge_graph_query` — Global community architecture overviews (`mode: "global"`) and entity neighborhood/claim inspection (`mode: "hybrid"`).
  4. `panyaforge_graph_path` — Multi-hop 2-hop path tracing (with automatic 1-hop fallback on small graphs).
  5. `panyaforge_brain_remember` — Persisting durable decisions/preferences/workflows/bug fixes (prioritized by `Decision -> Preference -> Procedural -> ProjectFact -> BugFix`).

```json
{
  "tools": [
    { "type": "function", "function": { "name": "panyaforge_brain_recall", "parameters": { "...": "..." } } },
    { "type": "function", "function": { "name": "panyaforge_rag_query", "parameters": { "...": "..." } } },
    { "type": "function", "function": { "name": "panyaforge_graph_query", "parameters": { "...": "..." } } },
    { "type": "function", "function": { "name": "panyaforge_graph_path", "parameters": { "...": "..." } } },
    { "type": "function", "function": { "name": "panyaforge_brain_remember", "parameters": { "...": "..." } } }
  ],
  "messages": [
    { "role": "system", "content": "You are an agentic Second Brain assistant equipped with PanyaForge MCP tools..." },
    { "role": "user", "content": "Search our project notes and code for details on \"Hybrid RAG\"." },
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "id": "call_1",
          "type": "function",
          "function": {
            "name": "panyaforge_rag_query",
            "arguments": "{\"mode\":\"hybrid\",\"query\":\"Hybrid RAG\",\"top_k\":5}"
          }
        }
      ]
    },
    {
      "role": "tool",
      "tool_call_id": "call_1",
      "name": "panyaforge_rag_query",
      "content": "{\"hits\":[...],\"mode\":\"hybrid\",\"packed_context\":\"[1] ...\",\"total_hits\":2}"
    },
    { "role": "assistant", "content": "According to \"Hybrid RAG\", ... [1]" }
  ],
  "source": "brain_mcp_tool_calling",
  "tool_name": "panyaforge_rag_query",
  "namespace": "default"
}
```

---

### 2.3 Defense-in-Depth Redaction, Validation & Deterministic Splitting · การลบข้อมูลลับ ตรวจสคีมา และแบ่งข้อมูล

Every row exported by `src/bridge/datasets.rs` passes through a hardened multi-layer pipeline:

1. **Multi-Pass Secret & PII Redaction (`sanitize_and_redact_value`):**
   - Strips NUL bytes (`\0`), normalizes `\r\n`/`\r` to `\n`, and runs `crate::redact::redact(...)` recursively across every JSON string value (including serialized tool arguments and results) **during synthesis, before schema validation, and again after schema repair**.
2. **Schema Validation & Auto-Repair (`validate_and_repair_record`):**
   - Validates every synthesized record against its target `FinetuneParadigm` (`SftChatml`, `Embeddings`, `Dpo`, or `ToolCalling`), auto-repairing minor issues and dropping malformed rows. Counts (`checked`, `valid`, `repaired`, `dropped`) are reported in `notes_en` / `notes_th`.
3. **Deterministic Train/Val Split (`deterministic_train_val_split`):**
   - Uses 64-bit FNV-1a hashing (`panyaforge_brain_split_v1` + row key + index) for reproducible splits across runs.
   - `val_ratio` defaults to `0.1` and is clamped to `[0.0, 0.4]`; `max_examples` is capped at `50,000` (`MAX_SYNTHESIS_EXAMPLES`).
4. **Safe Path & Atomic JSONL Writing (`validate_export_path` + `write_jsonl_atomic`):**
   - Rejects NUL bytes, newline control characters, and `..` path traversal in custom `--out` / `output_dir` paths.
   - Escapes Unicode line/paragraph separators (`\u{2028}`, `\u{2029}`), verifies no raw newlines/NULs exist in serialized rows, and writes via `config::atomic_write`.

---

### 2.4 1-Click Full Suite Export (`panyaforge bridge suite`) · ส่งออกครบ 6 เส้นทางในคำสั่งเดียว

Instead of running 6 separate exports, use **`export_full_second_brain_suite`** (`panyaforge bridge suite`):

- Exports all 5 `BrainDatasetFormat` tracks (`rag_sft`, `graph_sft`, `embedding_triplets`, `rag_dpo`, `memory_sft`) **plus** the 6th `mcp_tool_calling` track.
- Cleanly skips any track with 0 valid rows without aborting the remaining tracks.
- Atomically writes a `FullSecondBrainSuiteReport` manifest to `<store>/exports/second_brain_suite_manifest.json` containing `formats_exported`, `total_train_examples`, `total_val_examples`, `results[]`, and `manifest_path`.

```bash
# Export all 6 tracks + manifest in one command (default: 300 examples/format)
panyaforge bridge suite --max-per-format 500 --namespace my-project --json

# Or export only the 5 BrainDatasetFormat tracks (without MCP tool-calling)
panyaforge bridge export-all --max-per-format 300 --json

# Or export a single track
panyaforge bridge export-dataset --format rag_sft --max-examples 500 --val-ratio 0.1
panyaforge bridge export-mcp-sft --max-examples 300
```

HTTP equivalents:
- `POST /api/bridge/export-dataset` — single `BrainDatasetFormat` (`rag_sft` | `graph_sft` | `embedding_triplets` | `rag_dpo` | `memory_sft`)
- `POST /api/bridge/export-all` — all 5 `BrainDatasetFormat` tracks
- `POST /api/bridge/export-mcp-sft` — 6th `mcp_tool_calling` track

---

### 2.5 Hardware-Aware Recommendations (`/api/finetune/recommend-from-brain`) · แนะนำคอนฟิกเทรนตามฮาร์ดแวร์

`POST /api/finetune/recommend-from-brain` (`src/server/routes_train.rs` -> `finetune::recommend_finetune_from_brain_dataset`) inspects your local machine (`hardware::detect_hardware`) and returns a ready-to-run `FinetuneConfig` tuned to both the Second Brain dataset format and your GPU/Apple Silicon RAM.

#### Format-Specific Hyperparameter Defaults

| `format` | Target `paradigm` | `max_seq_len` | `learning_rate` | `epochs` |
|---|---|---:|---:|---:|
| `rag_sft` *(default when body omitted)* | `sft_chatml` | `4096` | `2e-4` | `3` |
| `graph_sft` | `sft_chatml` | `4096` | `2e-4` | `3` |
| `memory_sft` | `sft_chatml` | `2048` | `2e-4` | `4` |
| `rag_dpo` | `dpo` | `2048` | `5e-5` | `2` |
| `embedding_triplets` | `embeddings` | `1024` | `3e-5` | `3` |

#### Hardware-Tier Selection Matrix

| Detected Hardware Tier | Chat / Graph / Memory (`sft_chatml`) | Alignment (`dpo`) | Contrastive (`embeddings`) |
|---|---|---|---|
| **Datacenter NVIDIA** (`>= 70 GB` VRAM, `>= 2` GPUs, or A100/H100/H200/B200) | `deepspeed` · LoRA (`r=32, α=64`) · `Qwen/Qwen2.5-14B-Instruct` | `deepspeed` · LoRA (`r=32, α=64`) · `Qwen/Qwen2.5-14B-Instruct` | `deepspeed` · LoRA (`r=32, α=64`) · `BAAI/bge-m3` |
| **Desktop NVIDIA (`>= 16 GB` VRAM)** | `unsloth` · DoRA (`>=24 GB`) / QLoRA (`16–23 GB`) · `Qwen/Qwen2.5-7B-Instruct` | `unsloth` · QLoRA (`r=16, α=32`) · `Qwen/Qwen2.5-7B-Instruct` | `trl` · LoRA (`r=16, α=32`) · `BAAI/bge-m3` |
| **Entry NVIDIA (`< 16 GB` VRAM)** | `trl` · QLoRA (`r=8, α=16`) · `scb10x/typhoon2.1-gemma3-4b` | `trl` · QLoRA (`r=8, α=16`) · `scb10x/typhoon2.1-gemma3-4b` | `trl` · LoRA (`r=8, α=16`) · `BAAI/bge-m3` |
| **Apple Silicon (Unified Memory)** | `mlx` · QLoRA `mlx-community/Qwen2.5-7B-Instruct-4bit` (`>=16 GB`) or LoRA `scb10x/typhoon2.1-gemma3-4b` (`<16 GB`) | `trl` · LoRA (`r=16, α=32`) · `scb10x/typhoon2.1-gemma3-4b` | `trl` · LoRA (`r=16, α=32`) · `BAAI/bge-m3` |
| **AMD ROCm** | `trl` · LoRA `Qwen/Qwen2.5-7B-Instruct` (`>=24 GB`) / QLoRA `scb10x/typhoon2.1-gemma3-4b` (`<24 GB`) | Same as SFT tier | `trl` · LoRA (`r=16, α=32`) · `BAAI/bge-m3` |
| **CPU-Only Fallback** | `trl` · LoRA (`r=8, α=16`) · `Qwen/Qwen2.5-1.5B-Instruct` | `trl` · LoRA (`r=8, α=16`) · `Qwen/Qwen2.5-1.5B-Instruct` | `trl` · LoRA (`r=8, α=16`) · `BAAI/bge-m3` |

```bash
curl -sS -X POST http://127.0.0.1:8765/api/finetune/recommend-from-brain \
  -H 'Content-Type: application/json' \
  -d '{"format": "rag_sft"}' | jq .
```

---

## 3. Pure-Rust RAGAS Evaluation & Mode Comparator · ระบบประเมินผล RAGAS และเปรียบเทียบโหมดค้นคืน

Implemented in [`src/bridge/eval.rs`](../src/bridge/eval.rs). Runs 100% locally in pure Rust with zero LLM-judge API calls — every metric is deterministic and clamped strictly to `[0.0, 1.0]`.

### 3.1 All 8 Bounded Metrics · ตัวชี้วัดทั้ง 8 ตัว

| Category | Metric | Report Field | Formula / Computation (Grounded in `src/bridge/eval.rs`) |
|---|---|---|---|
| **Retrieval** | **Recall@k** | `mean_recall_at_k` | Fraction of unique `expected_doc_ids` found in top-`k` hits (or fraction of unique `expected_keywords` matched across hit title/section/text/tags when `expected_doc_ids` is empty). |
| **Retrieval** | **Precision@k** | `mean_precision_at_k` | `relevant_hits_in_top_k / hits_k.len()`. |
| **Retrieval** | **MRR** | `mean_mrr` | Reciprocal rank of the first relevant hit: `1.0 / (first_rel_idx + 1)` (`0.0` if none). |
| **Retrieval** | **NDCG@k** | `mean_ndcg_at_k` | Binary `DCG@k / IDCG@k` where each relevant hit at 0-based `idx` contributes `1 / log2(idx + 2)`. |
| **Grounding** | **Faithfulness** | `mean_faithfulness` | Fraction of unique tokens in `candidate_text` (with `[N]` citation markers stripped) that appear in retrieved evidence tokens (hit chunks + matched graph entities + community summaries + claims). |
| **Grounding** | **Answer Relevance** | `mean_answer_relevance` | Without `reference_answer`: `0.7 * query_token_coverage + 0.3 * query_token_cosine`. With `reference_answer`: `0.35 * query_token_coverage + 0.65 * (0.5 * ref_token_multiset_F1 + 0.5 * ref_token_cosine)`. |
| **Grounding** | **Citation Accuracy** | `mean_citation_accuracy` | Fraction of single-bracket `[N]` citation spans (ignoring Obsidian `[[N]]` wikilinks) whose integer `N` is a valid retrieved hit or packed-context citation index (`1.0` when no `[N]` spans exist and both evidence & candidate are non-empty). |
| **GraphRAG** | **Graph Entity Coverage** | `mean_graph_entity_coverage` | Fraction of query entities extracted by `extract_query_entities(&query)` (falling back to non-stopword tokens when empty) covered by matched graph entities (name, `canonical_key`, aliases), retrieved hit text, or matched community summaries. |

> **Candidate Text Resolution Order (`resolve_candidate_text`):** Uses `case.candidate_answer` if provided -> otherwise `evidence.packed_context.text` -> otherwise GraphRAG `synthesis_text` (`synthesis_en` / `synthesis_th`) -> otherwise concatenated hit chunk texts. `top_k` is clamped to `1..=100` (`MAX_EVAL_TOP_K`).

---

### 3.2 Zero-Label Self-Eval Generation · สร้างชุดทดสอบอัตโนมัติโดยไม่ต้องติดป้ายเอง

`generate_self_eval_cases(paths, max_cases)` (capped at `MAX_SELF_EVAL_CASES = 200`) builds a deterministic benchmark directly from your indexed `BrainChunk`s with no manual labeling:

1. Filters English (`EN_STOPWORDS`) and Thai (`TH_STOPWORDS`) stopwords, preserving English identifiers and Thai runs (`extract_surface_terms`).
2. Ranks terms per chunk by smooth TF-IDF weight: `(1 + ln(tf)) * (ln((N + 1) / (df + 1)) + 1)`.
3. Selects the **richest chunk per distinct `doc_id` first** for cross-document diversity, then secondary chunks in deterministic `(doc_id, chunk_index, id)` order.
4. Emits each `RagEvalCase` with `query`, `expected_doc_ids` (`[chunk.doc_id]`), up to 5 `expected_keywords`, and a 240-char `reference_answer` snippet.

You can also pass a custom JSON file of `Vec<RagEvalCase>` via CLI (`--cases-file`) or HTTP (`cases: [...]` in `POST /api/bridge/eval`).

```bash
# Auto-generate 20 self-eval cases and evaluate Hybrid mode at k=5
panyaforge bridge eval --mode hybrid --top-k 5 --max-cases 20

# Evaluate custom labeled cases (with optional candidate_answer / reference_answer)
panyaforge bridge eval --mode graph_hybrid --top-k 8 --cases-file eval_cases.json --json
```

---

### 3.3 6-Mode Retrieval Comparator · เปรียบเทียบโหมดค้นคืนทั้ง 6 โหมด

`compare_retrieval_modes(paths, cases, top_k)` evaluates the exact same benchmark cases (auto-generating up to **12 cases** when `cases` is empty) across all 6 `RetrievalMode`s:

`bm25` · `vector` · `hybrid` · `graph_local` · `graph_global` · `graph_hybrid`

Modes are ranked descending by **Composite Score**:

$$\text{composite\_score} = 0.35 \cdot \text{NDCG@k} + 0.25 \cdot \text{MRR} + 0.20 \cdot \text{Recall@k} + 0.20 \cdot \text{Faithfulness}$$

The response identifies `best_mode` and lists every mode's composite and per-metric averages.

```bash
# CLI side-by-side benchmark across all 6 modes
panyaforge bridge compare-modes --top-k 5 --max-cases 12

# HTTP API equivalent
curl -sS -X POST http://127.0.0.1:8765/api/bridge/compare-modes \
  -H 'Content-Type: application/json' \
  -d '{"top_k": 5, "max_cases": 12}' | jq .
```

---

### 3.4 Bilingual Diagnostics · ระบบวินิจฉัยปัญหาและแนวทางแก้ไข

`diagnose_eval_report(&report)` inspects a `RagEvalReport` and emits structured `EvalDiagnostic` items (`severity`, `category`, `query`, `message_en`, `message_th`, `action`):

| Condition | Severity | Category | Recommended Action (EN / TH) |
|---|---|---|---|
| Any case with `recall_at_k <= 0.0` | `error` | `retrieval` | Verify ingestion coverage, raise `top_k`, or switch to `hybrid`/`graph_hybrid` · ตรวจการนำเข้าเอกสาร เพิ่ม `top_k` หรือใช้โหมด `hybrid`/`graph_hybrid` |
| `mean_faithfulness < 0.50` | `error` | `faithfulness` | Use a stricter citation-grounding system prompt and lower sampling temperature (`0.0–0.2`) · ใช้ system prompt บังคับอ้างอิงและลด temperature |
| `mean_citation_accuracy < 0.80` | `warning` | `citation` | Fine-tune with `rag_sft` or `rag_dpo` via `panyaforge bridge export-dataset` · ปรับจูนโมเดลด้วย `rag_sft` หรือ `rag_dpo` |
| `mean_graph_entity_coverage < 0.50` | `warning` | `graph_coverage` | Run `panyaforge graph build` to refresh entities, relations, and communities · รัน `panyaforge graph build` เพื่อสร้างกราฟความรู้ใหม่ |
| No errors/warnings & `mean_recall >= 0.80` & `mean_faithfulness >= 0.70` | `ok` | `health` | Pipeline healthy; keep monitoring metrics · ระบบอยู่ในเกณฑ์ดี |

---

### 3.5 50-Entry History, Regression Diffing & Markdown Export · ประวัติ 50 รอบ การเทียบ Regression และส่งออก Markdown

1. **Atomic Persistence & Bounded 50-Entry History:**
   - Every `evaluate_rag_cases` run atomically saves the full report (with per-case rows) to `<store>/evals/latest_rag_eval.json` (loaded via `load_latest_rag_eval`).
   - Simultaneously appends a compact snapshot (`cases` cleared) to `<store>/evals/rag_eval_history.jsonl`, automatically trimmed to the latest **50 entries** (`MAX_RAG_EVAL_HISTORY = 50`).
   - `load_rag_eval_history(paths, limit)` reads snapshots newest-first while safely skipping blank, truncated, non-UTF-8, or malformed lines.
2. **Report Regression Diffing (`compare_eval_reports(previous, current)` -> `RagEvalDelta`):**
   - Computes 7 metric deltas: `recall_delta`, `precision_delta`, `mrr_delta`, `ndcg_delta`, `faithfulness_delta`, `citation_delta`, `entity_coverage_delta`.
   - Flags `regressed = true` if `core_delta < -0.005`, `mean_delta < -0.005`, or any single metric drops by `<= -0.02` (`EVAL_SINGLE_METRIC_THRESHOLD`).
   - Flags `improved = true` if not regressed and `core_delta > 0.005`, `mean_delta > 0.005`, or any single metric rises by `>= +0.02`.
   - Emits bilingual `summary_en` and `summary_th` strings (e.g., `Improved (bm25 -> hybrid): ...` / `คุณภาพดีขึ้น (bm25 -> hybrid): ...`).
3. **GitHub- & Obsidian-Ready Markdown Export (`render_rag_eval_markdown(&report, &diagnostics)`):**
   - Renders a bilingual `# RAG Evaluation Report / รายงานประเมินผล RAG` document containing:
     - Run metadata (`Mode`, `Top-K`, `Total Cases`, `Evaluated At`)
     - **Summary Metrics / สรุปตัวชี้วัด** table (all 8 metrics with 3-decimal score + percentage)
     - **Per-Case Results / ผลลัพธ์รายเคส** table (pipes `|` escaped, control chars stripped, UTF-8 truncated to 64 chars)
     - **Diagnostics / การวินิจฉัย (EN / TH)** rendered as native GitHub/Obsidian callouts (`> [!CAUTION]`, `> [!WARNING]`, `> [!TIP]`, `> [!NOTE]`).

---

## 4. OpenAI-Compatible Second Brain Proxy · พร็อกซีมาตรฐาน OpenAI ที่เสริมบริบท Second Brain

Implemented in [`src/bridge/proxy.rs`](../src/bridge/proxy.rs) and mounted by [`src/server/routes_brain.rs`](../src/server/routes_brain.rs).

> **Port Note · หมายเหตุเรื่องพอร์ต:** `panyaforge serve` defaults to port `7860`, and accepts any local port via `--port`, e.g. `panyaforge serve --port 8765 --no-open`. All examples below use `http://127.0.0.1:8765/v1`.

### 4.1 Endpoints (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`)

| Method & Path | Purpose | Key Request / Response Details |
|---|---|---|
| `GET /v1/models` | List available proxy, embedding & local models | Returns 5 core virtual proxy models (`panyaforge-brain`, `panyaforge-rag`, `panyaforge-graphrag`, `panyaforge-graph-local`, `panyaforge-graph-global`), 6 Beyond-Paper virtual proxy models (`panyaforge-agentic`, `panyaforge-raptor`, `panyaforge-architect`, `panyaforge-budget`, `panyaforge-hippo`, `panyaforge-prospective`), 1 offline embedding model (`panyaforge-local-hash-256`), plus all local models discovered by `hf::local::list_local_models`. |
| `POST /v1/chat/completions` | Second-Brain-augmented chat completions | Accepts standard OpenAI fields (`model`, `messages`, `temperature`, `max_tokens`) plus PanyaForge extensions (`upstream_base_url`, `retrieval_mode`, `namespace`, `top_k` default `6`, `max_context_tokens` default `2048`, `dry_run`). Attaches `panyaforge_context` metadata (citations, mode, query, latency, augmented messages) to every response. |
| `POST /v1/embeddings` | Offline deterministic embeddings | Pure-Rust signed feature-hashing (`embed_local_hash`), default model `panyaforge-local-hash-256`, `dimensions` `32..=2048` (default `256`), accepts single string or array up to `128` strings (`MAX_EMBEDDING_INPUTS`). |

---

### 4.2 Model Alias Routing · การเลือกโหมดค้นคืนผ่านชื่อโมเดล

Any OpenAI SDK client can switch retrieval strategy simply by changing the `model` string — no custom headers or extra parameters required.

Verified exact routing in `resolve_mode_from_model_alias(model, requested_mode)` (`src/bridge/proxy.rs`):

| `model` Alias (case-insensitive) | Resolved `RetrievalMode` | Listed in `GET /v1/models`? | Best For |
|---|---|---|---|
| `panyaforge-brain` *(default)* | `hybrid` | Yes | General Second Brain Q&A (BM25F + Vector RRF + MMR) |
| `panyaforge-rag` | `hybrid` | Yes | Document/code hybrid retrieval |
| `panyaforge-hybrid` *(or any local model ID)* | `hybrid` *(default fallthrough)* | Local model IDs listed | Forwarding a specific served model name with default Hybrid RAG |
| `panyaforge-bm25` | `bm25` | Shorthand alias | Exact keyword, error code, symbol, and identifier lookups |
| `panyaforge-vector` | `vector` | Shorthand alias | Semantic similarity / paraphrase queries |
| `panyaforge-graphrag` · `panyaforge-drift` | `graph_hybrid` | `panyaforge-graphrag` Yes (`panyaforge-drift` alias) | Multi-hop architecture reasoning combining local entities + global communities (DRIFT) |
| `panyaforge-graph-local` · `panyaforge-local` | `graph_local` | `panyaforge-graph-local` Yes (`panyaforge-local` alias) | Focused entity neighborhood & verified claims |
| `panyaforge-graph-global` · `panyaforge-global` | `graph_global` | `panyaforge-graph-global` Yes (`panyaforge-global` alias) | High-level thematic summaries across detected communities |

> **Precedence Rule:** Alias routing applies only when `retrieval_mode` is left at its default (`hybrid`). Passing an explicit non-default `retrieval_mode` (e.g. `"retrieval_mode": "graph_local"` alongside `"model": "Qwen/Qwen2.5-7B-Instruct"`) **always takes precedence** so you can send the real model ID expected by vLLM/Ollama while choosing any retrieval mode.

---

### 4.3 `"auto"` Local Engine Discovery · ค้นหาเซิร์ฟเวอร์โมเดลในเครื่องอัตโนมัติ

Set `"upstream_base_url": "auto"` to let PanyaForge automatically route augmented prompts to your most recently configured local serving deployment without hardcoding ports:

1. `discover_local_upstream_url(paths)` scans `<store>/deployments/serve_*.json` ordered by **most recently modified** (with reverse filename as deterministic tie-breaker).
2. Deserializes valid `DeployConfig` manifests across all 9 PanyaForge-supported engines:
   - **OpenAI `/v1` engines:** `vllm`, `sglang`, `tensorrt_llm`, `mlx`, `llama_cpp`, `ollama`, `exllama_v2`, `onnx_genai` -> `http://127.0.0.1:<port>/v1` (or `http://[::1]:<port>/v1` for IPv6 loopback).
   - **OpenVINO Model Server:** `openvino` -> `http://127.0.0.1:<port>/v3`.
3. Enforces strict loopback-only SSRF validation (`validate_upstream_url(&candidate, false)`) on every discovered endpoint.
4. **Graceful fallback:** If no valid `serve_*.json` file exists, `"auto"` never crashes — it automatically falls back to `dry_run` context-only mode with a bilingual `upstream_mode` explanation (`auto_fallback_dry_run: ...`).

---

### 4.4 Multi-Turn Follow-Up Contextualizer · ระบบเชื่อมบริบทคำถามต่อเนื่องหลายรอบ

In multi-turn chat, short follow-up questions like *"แล้วเรื่อง timeout ล่ะ?"* or *"What about caching?"* lack standalone search terms. Before querying RAG/GraphRAG, `contextualize_followup_query(&messages)` automatically expands follow-ups **for retrieval only** (without altering the conversation sent to the LLM):

- Extracts the latest non-empty `user` turn.
- Triggers expansion when a preceding non-empty `user` turn exists (distinct from the latest) **and** any of these holds:
  - Latest query length `<= 80` characters (`FOLLOWUP_SHORT_QUERY_CHARS`), **OR**
  - Contains English follow-up cues: `it`, `that`, `this`, `they`, `them`, `those`, `these`, `also`, `what about`, `how about`, **OR**
  - Contains Thai follow-up cues: `แล้ว`, `อันนั้น`, `อันนี้`, `มัน`, `ต่อ`, `เพิ่มเติม`.
- Prepends the immediately preceding `user` turn (whitespace-collapsed and UTF-8 safely truncated to `160` chars) separated by `\n`, and exposes the exact resolved query in `panyaforge_context.retrieval_query`.

---

### 4.5 `dry_run` Inspection Mode & Prompt-Boundary Isolation · โหมดตรวจสอบ `dry_run` และขอบเขตป้องกัน Prompt Injection

- **Prompt-Boundary Isolation (`build_augmented_messages`):**
  - Strips C0/DEL/C1 control characters and Unicode bidirectional override/isolate characters (`U+061C`, `U+200E`–`U+200F`, `U+202A`–`U+202E`, `U+2066`–`U+2069`) from all messages and retrieved context.
  - Wraps retrieved passages and citation sources inside `<second_brain_context>...</second_brain_context>`, escaping any nested `<second_brain_context>` or `</second_brain_context>` tags inside ingested documents (`&lt;...&gt;`) to prevent prompt-boundary breakout.
  - Merges cleanly into an existing leading `system` message or prepends a new `system` message without mutating normal `user`/`assistant` turns.
- **`dry_run` Inspection Mode (`dry_run: true` or omitted `upstream_base_url`):**
  - Requires **zero upstream LLM** — runs 100% locally in milliseconds.
  - Returns a valid OpenAI `chat.completion` object where `choices[0].message.content` contains the packed Second Brain context + formatted citations, and `panyaforge_context` exposes `citations`, `mode`, `retrieved_mode`, `retrieval_query`, `chunks_included`, `token_estimate`, `upstream_mode`, `latency_ms`, and the exact `augmented_messages` array that would be forwarded upstream.

---

### 4.6 SSRF & Secret-Leakage Hardening · การป้องกัน SSRF และข้อมูลลับรั่วไหล

`validate_upstream_url(url, allow_remote)` runs **fail-fast before retrieval** whenever an explicit `upstream_base_url` is supplied:

| Protection Layer | Enforced Policy |
|---|---|
| **Scheme & Syntax** | Only `http://` and `https://` with explicit `://`. Rejects embedded credentials (`user:pass@`), backslashes, percent-encoded authority characters, query strings (`?`), fragments (`#`), whitespace, control, and bidi characters. |
| **Canonical IPv4 Only** | Rejects alternate numeric/obfuscated IPv4 notations (decimal, hexadecimal `0x...`, octal, short dotted forms). |
| **Loopback-Only Default** | Allows only `localhost`, `127.0.0.0/8`, and `::1`. Non-loopback hosts are rejected unless `PANYAFORGE_ALLOW_REMOTE_PROXY=1` (or `true`) is explicitly set in the server environment. |
| **Always-Blocked SSRF Ranges** *(even when `PANYAFORGE_ALLOW_REMOTE_PROXY=1`)* | Cloud metadata & link-local (`169.254.0.0/16`, `fe80::/10`, `fec0::/10`), CGNAT / Alibaba metadata (`100.64.0.0/10` incl. `100.100.100.200`), IPv6 ULA (`fc00::/7` incl. AWS EC2 IMDSv2 `fd00:ec2::254`), unspecified (`0.0.0.0/8`, `::`), broadcast/multicast/reserved (`>= 240.0.0.0/4`), IPv4-mapped/embedded/NAT64 IPv6 (`::ffff:0:0/96`, `::/96`, `::ffff:0:0:0/96`, `64:ff9b::/96`, `64:ff9b:1::/48`), and metadata hostnames (`metadata`, `instance-data`, `metadata.google.internal`, `metadata.goog`, `instance-data.ec2.internal`, `metadata.azure.internal`, `metadata.tencentyun.com`, `metadata.aliyun.internal`). |
| **Redirect & Timeout Guard** | Upstream `reqwest::Client` uses `redirect::Policy::none()` (prevents 302 SSRF redirect hops) and a `60s` timeout (`UPSTREAM_TIMEOUT_SECS`). |
| **Request Bounds & Error Redaction** | Caps `messages <= 128`, each message `<= 200,000` chars, `top_k` clamped `1..=50`, `max_context_tokens` clamped `128..=32,000`, `max_tokens` clamped `1..=32,768`, `temperature` clamped `0.0..=2.0`. Redacts API keys, `Bearer` tokens, and URL credentials from all upstream error messages (`redact_error_text`). |

---

### 4.7 Concrete Usage Examples (`curl` & Python `openai` SDK) · ตัวอย่างการใช้งานจริง

First, start the PanyaForge local server on port `8765`:

```bash
panyaforge serve --port 8765 --no-open
```

#### A. List Virtual Proxy, Embedding & Local Models (`curl`)

```bash
curl -sS http://127.0.0.1:8765/v1/models | jq '.data[] | {id, kind: .panyaforge.kind, mode: .panyaforge.default_retrieval_mode}'
```

#### B. Dry-Run Context Inspection (`curl` — Zero LLM Needed)

```bash
curl -sS -X POST http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "panyaforge-graphrag",
    "messages": [
      {"role": "user", "content": "How does our Hybrid RAG pipeline connect to GraphRAG?"}
    ],
    "top_k": 6,
    "dry_run": true
  }' | jq '{answer: .choices[0].message.content, mode: .panyaforge_context.mode, citations: .panyaforge_context.citations}'
```

#### C. Forward to Auto-Discovered Local Engine (`curl` — vLLM / SGLang / MLX / Ollama / llama.cpp)

```bash
curl -sS -X POST http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "panyaforge-brain",
    "upstream_base_url": "auto",
    "namespace": "default",
    "top_k": 6,
    "max_context_tokens": 2048,
    "temperature": 0.2,
    "messages": [
      {"role": "user", "content": "สรุปกฎการเขียนไฟล์แบบ atomic ในโปรเจกต์ของเราพร้อมอ้างอิงแหล่งที่มา"}
    ]
  }' | jq .
```

#### D. Offline Local Embeddings (`curl`)

```bash
curl -sS -X POST http://127.0.0.1:8765/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "panyaforge-local-hash-256",
    "dimensions": 256,
    "input": [
      "Hybrid BM25 and vector retrieval with RRF",
      "การค้นหาเอกสารสองภาษาไทย-อังกฤษด้วย Second Brain"
    ]
  }' | jq '{model, count: (.data | length), dim: (.data[0].embedding | length), usage}'
```

#### E. Python `openai` SDK (`base_url="http://127.0.0.1:8765/v1"`)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8765/v1",
    api_key="panyaforge-local",  # local proxy does not require a real API key
)

# 1. Inspect available proxy & local models
models = [m.id for m in client.models.list().data]
print("Models:", models)

# 2. Multi-turn chat routed via model alias ("panyaforge-graphrag" -> graph_hybrid)
#    with "auto" local engine discovery (falls back cleanly to dry-run if none running)
resp = client.chat.completions.create(
    model="panyaforge-graphrag",
    temperature=0.2,
    messages=[
        {"role": "user", "content": "How does PanyaForge handle SSRF protection in the proxy?"},
        {"role": "assistant", "content": "It validates upstream URLs strictly before retrieval."},
        {"role": "user", "content": "What about cloud metadata IPs?"},  # auto-contextualized!
    ],
    extra_body={
        "upstream_base_url": "auto",      # or explicit "http://127.0.0.1:8000/v1"
        "namespace": "default",
        "top_k": 6,
        "max_context_tokens": 2048,
        "dry_run": False,
    },
)
print("Answer:\n", resp.choices[0].message.content)
print("PanyaForge Context:", resp.model_extra.get("panyaforge_context"))

# 3. Use a specific served model ID while explicitly overriding retrieval_mode
explicit_resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Summarize our pinned architecture rules."}],
    extra_body={
        "upstream_base_url": "http://127.0.0.1:8000/v1",
        "retrieval_mode": "graph_local",  # overrides default hybrid
        "top_k": 5,
    },
)
print("Served Model Reply:\n", explicit_resp.choices[0].message.content)

# 4. Generate offline pure-Rust embeddings
emb = client.embeddings.create(
    model="panyaforge-local-hash-256",
    dimensions=256,
    input=["Second Brain fine-tuning bridge", "ระบบเชื่อม Second Brain สู่ Fine-Tuning"],
)
print("Embedding vector dim:", len(emb.data[0].embedding))
```

---

## 5. CLI, HTTP API & Storage Reference · สรุปคำสั่ง CLI, API และตำแหน่งไฟล์

### CLI Subcommands (`panyaforge bridge ...`)

| Command | Description | Key Flags |
|---|---|---|
| `panyaforge bridge export-dataset` | Export 1 of the 5 `BrainDatasetFormat` tracks | `--format` (`rag_sft`\|`graph_sft`\|`embedding_triplets`\|`rag_dpo`\|`memory_sft`), `--namespace`, `--max-examples` (500), `--val-ratio` (0.1), `--no-abstention`, `--out`, `--json` |
| `panyaforge bridge export-all` | Export all 5 `BrainDatasetFormat` tracks | `--namespace`, `--max-per-format` (300), `--json` |
| `panyaforge bridge export-mcp-sft` | Export 6th agentic MCP tool-calling track | `--namespace`, `--max-examples` (300), `--out`, `--json` |
| `panyaforge bridge suite` | 1-click export of all 6 tracks + JSON manifest | `--namespace`, `--max-per-format` (300), `--json` |
| `panyaforge bridge eval` | Run Pure-Rust RAGAS eval (8 metrics) | `--mode` (`bm25`\|`vector`\|`hybrid`\|`graph_local`\|`graph_global`\|`graph_hybrid`), `--top-k` (5), `--max-cases` (20), `--cases-file`, `--json` |
| `panyaforge bridge compare-modes` | Benchmark all 6 retrieval modes side-by-side | `--top-k` (5), `--max-cases` (12), `--json` |
| `panyaforge bridge feedback` | Log or inspect retrieval feedback telemetry events | `--action` (`list`\|`log`), `--query`, `--kind`, `--expected-answer`, `--bad-answer`, `--namespace`, `--correct-chunks`, `--wrong-chunks`, `--note`, `--limit` (50), `--json` |
| `panyaforge bridge flywheel` | Run closed-loop hard-negative mining, A/B regression gate & cycle ledger | `--action` (`run`\|`mine`\|`ledger`), `--namespace`, `--max-eval-cases` (16), `--dry-run`, `--limit` (20), `--json` |
| `panyaforge bridge benchmark` | Run or inspect the reproducible 8-architecture Beyond-Paper benchmark suite | `--action` (`run`\|`latest`), `--top-k` (5), `--no-save`, `--details`, `--markdown`, `--json` |

### HTTP Endpoints

| Endpoint | Method | Module | Purpose |
|---|---|---|---|
| `/api/finetune/brain-formats` | `GET` | `routes_train.rs` | Bilingual metadata catalog for all 6 dataset tracks |
| `/api/finetune/recommend-from-brain` | `POST` | `routes_train.rs` | Hardware-aware `FinetuneConfig` recommendation for a Brain dataset format |
| `/api/bridge/export-dataset` | `POST` | `routes_brain.rs` | Synthesize, validate, redact & export a single dataset track |
| `/api/bridge/export-all` | `POST` | `routes_brain.rs` | Batch export all 5 `BrainDatasetFormat` tracks |
| `/api/bridge/export-mcp-sft` | `POST` | `routes_brain.rs` | Export agentic MCP `tool_calling` track |
| `/api/bridge/eval` | `POST` | `routes_brain.rs` | Run Pure-Rust 8-metric RAGAS evaluation (auto or custom cases) |
| `/api/bridge/compare-modes` | `POST` | `routes_brain.rs` | Benchmark all 6 retrieval modes and return ranked composite scores |
| `/api/bridge/feedback` | `GET` / `POST` | `routes_brain.rs` | List or log scoped, secret-redacted retrieval feedback telemetry events |
| `/api/bridge/flywheel/run` | `POST` | `routes_brain.rs` | Master-only trigger for full flywheel mining + A/B regression gate cycle |
| `/api/bridge/flywheel/ledger` | `GET` | `routes_brain.rs` | Inspect historical flywheel cycle ledger (strictly scoped for guests) |
| `/api/bridge/benchmark` | `POST` | `routes_brain.rs` | Master-only execution of the 8-architecture Beyond-Paper benchmark suite |
| `/api/bridge/benchmark/latest` | `GET` | `routes_brain.rs` | Read the latest persisted benchmark report (**Master / Admin only**, `403` for scoped guests) |
| `/v1/models` | `GET` | `routes_brain.rs` | OpenAI-compatible list of virtual proxy, embedding & local models |
| `/v1/chat/completions` | `POST` | `routes_brain.rs` | Second-Brain-augmented chat completions (`dry_run`, `"auto"`, or explicit upstream) |
| `/v1/embeddings` | `POST` | `routes_brain.rs` | Offline deterministic feature-hashing embeddings (`32..=2048` dims) |

### Persisted Store Artifacts

| Artifact Path (under `<PANYAFORGE_HOME>`) | Produced By | Contents |
|---|---|---|
| `exports/brain_<format>/{train,val}.jsonl` | `export_brain_dataset` / `export_all_brain_datasets` | Schema-validated, redacted JSONL splits (`rag_sft`, `graph_sft`, `embedding_triplets`, `rag_dpo`, `memory_sft`) |
| `exports/brain_mcp_tool_calling/{train,val}.jsonl` | `export_mcp_tool_calling_dataset` | Schema-validated OpenAI tool-calling trajectories across all 5 MCP tools |
| `exports/flywheel_hard_negatives.jsonl` | `mine_hard_negatives_from_feedback` / `bridge suite` | Contrastive `(anchor, positive, hard_negative)` triplets mined from feedback |
| `exports/flywheel_correction_dpo.jsonl` | `mine_hard_negatives_from_feedback` / `bridge suite` | Preference `(prompt, chosen, rejected)` DPO pairs from user/verifier corrections |
| `exports/flywheel_retrieval_sft.jsonl` | `mine_hard_negatives_from_feedback` / `bridge suite` | Grounded `(instruction, context, response)` retrieval SFT samples |
| `exports/workflow_skill_sft.jsonl` | `synthesize_workflow_skill_sft` / `bridge suite` | Procedural recurring-workflow and error-fix ChatML SFT records |
| `exports/second_brain_suite_manifest.json` | `export_full_second_brain_suite` (`bridge suite`) | Atomic JSON manifest summarizing all tracks, flywheel/workflow counts & license governance |
| `evals/latest_rag_eval.json` | `evaluate_rag_cases` | Latest full `RagEvalReport` including all per-case scores |
| `evals/rag_eval_history.jsonl` | `evaluate_rag_cases` | Bounded 50-entry JSONL history of compact `RagEvalReport` snapshots |
| `evals/retrieval_feedback.jsonl` | `log_retrieval_feedback_scoped` / verifier / proxy hook | Bounded 2,000-entry secret-redacted JSONL stream of retrieval feedback events |
| `evals/flywheel_ledger.jsonl` | `run_flywheel_cycle` | Bounded 200-entry append-only ledger of flywheel A/B regression gate cycles |
| `evals/latest_benchmark.json` | `run_beyond_paper_benchmark` | Latest persisted 8-architecture Beyond-Paper benchmark suite report (16 MiB read cap) |
| `deployments/serve_*.json` | Deploy Hub / `panyaforge deploy` | Local serving `DeployConfig` manifests inspected by proxy `"auto"` discovery |

---

## 6. Closed-Loop Self-Improving Flywheel, Verifier Feedback & Benchmark Harness (Phases 28–38) · วงจร Flywheel พัฒนาตัวเอง ฟีดแบ็กจาก Verifier และชุด Benchmark 6 สถาปัตยกรรม

**EN:** Phases 28–38 upgrade the Brain-to-Fine-Tune Bridge from a one-way exporter into an **autonomous closed-loop self-improving system** implemented in [`src/bridge/flywheel.rs`](../src/bridge/flywheel.rs), [`src/bridge/datasets.rs`](../src/bridge/datasets.rs), [`src/bridge/proxy.rs`](../src/bridge/proxy.rs), and [`src/bridge/benchmark.rs`](../src/bridge/benchmark.rs). Every retrieval miss, user correction, and citation-verifier failure is captured automatically, mined into hard-negative / DPO / SFT datasets alongside causal decision-lineage and procedural workflow tracks, gated by an A/B regression check, and verified against a reproducible 6-architecture benchmark suite. For the broader Beyond-Paper retrieval architecture (Agentic Multi-Hop, Bi-Temporal Graph, RAPTOR, Code Impact, and Token Budget Packing), see [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md).

**TH:** ใน Phase 28–38 ระบบ Bridge ถูกยกระดับจากตัวส่งออกชุดข้อมูลทางเดียวให้กลายเป็น **วงจรพัฒนาตัวเองแบบปิด (Closed-Loop Self-Improving Flywheel)** ที่เก็บสัญญาณข้อผิดพลาดจากการค้นหาและตัวตรวจสอบคำตอบโดยอัตโนมัติ นำมาขุดเป็นชุดฝึก Hard Negatives / DPO / SFT ควบคู่กับชุดฝึกสายเหตุผลของการตัดสินใจ (Causal Decision-Lineage) และทักษะเวิร์กโฟลว์ (Workflow Skill) พร้อมตรวจ Regression แบบ A/B และพิสูจน์ผลด้วยชุด Benchmark 6 สถาปัตยกรรมที่ทำซ้ำได้ ดูรายละเอียดสถาปัตยกรรมเชิงลึกทั้งหมดใน [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md)

```mermaid
flowchart LR
    P["Live Proxy & MCP Queries<br/>maybe_log_proxy_low_confidence"] --> FB["evals/retrieval_feedback.jsonl<br/>Bounded 2,000 · Secret-Redacted"]
    V["Citation Verifier<br/>log_verification_failures_as_feedback"] --> FB
    U["User / Agent Signals<br/>bridge feedback · panyaforge_feedback_log"] --> FB
    FB --> M["Hard-Negative Miner<br/>flywheel_hard_negatives.jsonl<br/>flywheel_correction_dpo.jsonl<br/>flywheel_retrieval_sft.jsonl"]
    G["Causal ADRs & Workflows<br/>decision_lineage_sft · workflow_skill_sft.jsonl"] --> FT["Fine-Tuning & Reranker Updates"]
    M --> GATE["A/B Regression Gate<br/>run_flywheel_cycle<br/>Hybrid vs agentic_reranked"]
    GATE -->|"promote_and_finetune"| FT
    GATE --> L["evals/flywheel_ledger.jsonl<br/>Bounded 200 · Scoped"]
    FT --> B["6-Architecture Benchmark<br/>bridge benchmark · SHA-256 Fingerprint<br/>Full-Stack 0.933"]
```

---

### 6.1 Retrieval Feedback Telemetry & Automatic Capture · ระบบเก็บ Telemetry และจับข้อผิดพลาดอัตโนมัติ

- **Bounded, Secret-Redacted Telemetry Store (`evals/retrieval_feedback.jsonl`):** Every feedback event (`RetrievalFeedbackEvent`) is validated, secret-redacted via `redact_secrets`, scope-checked fail-closed via `narrow_scopes`, and persisted atomically with bounded FIFO retention (`MAX_FEEDBACK_EVENTS = 2,000`). Excluded or dangling chunk references are pruned automatically during brain exclusion sweeps (`src/brain/exclude.rs`).
- **Four Canonical `FeedbackKind` Signals:**
  - `low_confidence_miss` — retrieval returned no hits or top score fell below confidence threshold.
  - `user_correction` — explicit user/agent correction or rule contradiction with expected answer.
  - `wrong_citation` — retrieved or cited passage did not support the attributed claim.
  - `positive_signal` — confirmed high-quality grounded retrieval.
- **Explicit Logging Interfaces:**
  - **CLI:** `panyaforge bridge feedback --action log --kind wrong_citation --query "..." --expected-answer "..." --bad-answer "..." --wrong-chunks chk_12` (or `--action list --limit 50`).
  - **MCP Tool:** `panyaforge_feedback_log` (`action: "log" | "list"`, fail-closed namespace scoping for guest tokens, `limit` clamped `1..=200`).
  - **HTTP API:** `POST /api/bridge/feedback` and `GET /api/bridge/feedback`.
- **Automatic Low-Confidence Miss Capture (`maybe_log_proxy_low_confidence` in [`src/bridge/proxy.rs`](../src/bridge/proxy.rs)):** Best-effort telemetry hook invoked during OpenAI proxy retrieval. Whenever retrieval produces zero hits or the top hit's score is below `min_score`, it records a secret-redacted `FeedbackKind::LowConfidenceMiss` event (`agent_id: "openai_proxy"`, up to 3 `wrong_chunk_ids`, and `top_score`) via `log_retrieval_feedback_scoped`. Blank queries, high-confidence hits (`score >= min_score`), and out-of-scope writes are safely skipped without interrupting serving.
- **Automatic Verifier-Failure Capture (`log_verification_failures_as_feedback` in [`src/bridge/flywheel.rs`](../src/bridge/flywheel.rs)):** Closes the loop between claim-level citation verification (`src/rag/verifier.rs`) and training data collection. Given a `VerificationReport`, it logs up to `5` actionable flagged claims per call (`MAX_VERIFICATION_FEEDBACK_CLAIMS = 5`, `agent_id: "citation_verifier"`, note `verdict:<verdict> groundedness:<score>`), mapping each failure status directly to a flywheel signal:

| `ClaimStatus` (Verifier) | Mapped `FeedbackKind` | Captured Payload |
|---|---|---|
| `MisattributedCitation` | `wrong_citation` | Flagged claim as `bad_answer`; `suggested_fix` (or `contradiction_detail`) as `expected_answer` |
| `ContradictsRule` | `user_correction` | Contradicting claim as `bad_answer`; rule fix/detail as `expected_answer` |
| `Unsupported` | `low_confidence_miss` | Unsupported claim as `bad_answer`; `suggested_fix` if available |
| `Supported` / `PartiallySupported` | *(skipped)* | Not logged as failure telemetry |

---

### 6.2 Automatic Hard-Negative Mining, Causal Decision-Lineage SFT & Workflow Skill SFT · การขุด Hard Negative และสังเคราะห์ชุดฝึกเชิงเหตุผลและเวิร์กโฟลว์

#### A. Automatic Hard-Negative, DPO & Retrieval SFT Mining (`mine_hard_negatives_scoped`)

Scanning `evals/retrieval_feedback.jsonl` with strict fail-closed chunk-scope enforcement (`chunk_allowed_in_scopes`) and secret redaction on every field, the miner synthesizes three complementary JSONL files under `<PANYAFORGE_HOME>/exports/`:

| Export File | Rust Record Type | Core Fields | Mining Logic |
|---|---|---|---|
| `exports/flywheel_hard_negatives.jsonl` | `HardNegativeTriplet` | `anchor`, `positive`, `hard_negative`, `positive_chunk_id`, `hard_negative_chunk_id`, `source_kind` | Resolves `positive` from permitted `correct_chunk_ids` (fallback: `expected_answer`) and `hard_negative` from permitted `wrong_chunk_ids` (fallback: top distinct scoped Hybrid RAG distractor, then `bad_answer`). |
| `exports/flywheel_correction_dpo.jsonl` | `CorrectionDpoPair` | `prompt`, `chosen`, `rejected`, `source_kind` | Pairs `expected_answer`/positive as `chosen` against `bad_answer`/hard negative as `rejected`. Pure `positive_signal` events are skipped unless a distinct `bad_answer` is supplied. |
| `exports/flywheel_retrieval_sft.jsonl` | `RetrievalSftSample` | `instruction`, `context`, `response`, `source_kind` | Emits grounded retrieval SFT examples pairing the query (`instruction`) and positive chunk context (or top scoped Hybrid RAG passage) with the verified `response`. |

#### B. Causal Decision-Lineage SFT (`synthesize_decision_lineage_sft`)

Implemented in [`src/bridge/datasets.rs`](../src/bridge/datasets.rs) (`source: "brain_decision_lineage_sft"`), this synthesizer reads scoped `DecisionRecord`s via `list_decision_timeline_scoped` (up to `1,000` records, fail-closed guest isolation) and produces bilingual EN/TH ChatML SFT examples validated through `validate_and_repair_record` (`FinetuneParadigm::SftChatml`). Instead of memorizing static facts, the fine-tuned model learns **architectural causality**:
- **Why** each technical decision was adopted (`summary` & `rationale`) and what problem triggered it (`triggered_by_problems`).
- **Which alternatives were rejected** (`rejected_alternatives`) and which codebase files are affected (`related_files`).
- **Decision lifecycle status** (`active`, `disputed`, or `superseded` with explicit `superseded_by` lineage and evidence quotes).

#### C. Procedural Workflow & Error-Fix Skill SFT (`exports/workflow_skill_sft.jsonl`)

Implemented by `synthesize_workflow_skill_sft` in [`src/bridge/datasets.rs`](../src/bridge/datasets.rs) (`track: "workflow_skill_sft"`), this track queries `mine_recurring_workflows_scoped` to distill two procedural skill families into redacted, ChatML-validated SFT rows:
- **`kind: "workflow"`:** Multi-step recurring engineering procedures and generated skill markdown (`suggested_skill_markdown` + numbered steps).
- **`kind: "error_fix"`:** Recurring error signatures paired with their verified troubleshooting fixes (`error_signature` → `fix_summary`).

> **Automatic Suite Integration:** Running `panyaforge bridge suite` (`export_full_second_brain_suite`) now automatically executes both `mine_hard_negatives_from_feedback` and `synthesize_workflow_skill_sft`, writing `flywheel_*.jsonl` and `exports/workflow_skill_sft.jsonl` alongside the 6 core tracks and recording `flywheel_triplets_count`, `flywheel_dpo_pairs_count`, `flywheel_sft_samples_count`, `workflow_skill_sft_count`, and `license_governance` (`origin: "local_second_brain"`, `distillation_taint_risk: false`, `pii_redaction_applied: true`) in `exports/second_brain_suite_manifest.json`.

---

### 6.3 Closed-Loop A/B Regression Gate & Cycle Ledger · เกณฑ์ตรวจ Regression แบบ A/B และสมุดบัญชีรอบ Flywheel

Before mined datasets are promoted into a fine-tuning run, `run_flywheel_cycle` ([`src/bridge/flywheel.rs`](../src/bridge/flywheel.rs)) runs an automated A/B regression gate configured by `FlywheelRunConfig` (`namespace`, `max_eval_cases` default `16` / max `64`, `min_gain_threshold` default `-0.02`, `write_datasets` default `true`, `dry_run` default `false`):

1. **Mine Datasets:** Extracts hard-negative triplets, DPO pairs, and retrieval SFT samples (persisted only when `write_datasets && !dry_run`).
2. **Assemble Eval Set:** Deduplicates evaluation cases combining logged feedback queries with corpus self-eval cases (`build_flywheel_eval_cases`).
3. **Run Head-to-Head A/B Eval (`top_k = 5`):** Evaluates baseline `RetrievalMode::Hybrid` (`evaluate_rag_cases_scoped`) against candidate `agentic_reranked` (`evaluate_agentic_reranked_mode`, Agentic MaxSim-reranked retrieval).
4. **Apply Regression Gate:** Computes a 6-metric composite `overall_score` (mean of `Recall@K`, `MRR`, `NDCG@K`, `Faithfulness`, `Answer Relevance`, and `Citation Accuracy`) and checks `score_delta >= min_gain_threshold`:
   - `promote_and_finetune` — gate passed and at least 1 training sample was mined.
   - `collect_more_feedback` — gate passed, but 0 samples were mined yet.
   - `hold_regression` — candidate regressed below `min_gain_threshold`; hold promotion and inspect diffs.
5. **Persist Audit Ledger (`evals/flywheel_ledger.jsonl`):** Appends a `FlywheelLedgerEntry` (`cycle_id: "fw_..."`) atomically with bounded FIFO retention (`MAX_LEDGER_ENTRIES = 200`; skipped on `dry_run: true`).

```bash
# Preview mined counts & A/B regression delta without writing files or ledger
panyaforge bridge flywheel --action run --dry-run

# Execute a live cycle (Master-only on HTTP/MCP) and inspect recent ledger entries
panyaforge bridge flywheel --action run --max-eval-cases 16
panyaforge bridge flywheel --action ledger --limit 20
```

- **MCP & Access Control:** Exposed via `panyaforge_flywheel_run` (`action: "run" | "mine" | "ledger"`) and MCP Resource `panyaforge://brain/flywheel/ledger`. Full cycle execution (`POST /api/bridge/flywheel/run` and MCP `action="run"`) is **Master-only**; guest reads via `GET /api/bridge/flywheel/ledger` or `list_flywheel_ledger_scoped` are fail-closed and return only entries matching `allowed_scopes` (global `namespace: None` entries are never leaked to scoped guests).

---

### 6.4 Reproducible 6-Architecture Benchmark Harness · ชุดทดสอบ 6 สถาปัตยกรรมแบบทำซ้ำได้

Implemented in [`src/bridge/benchmark.rs`](../src/bridge/benchmark.rs) (`run_beyond_paper_benchmark`), the benchmark harness provides an objective, zero-side-effect evaluation of PanyaForge's full retrieval stack against five reference architectures:

- **Isolated Scratch Execution:** Seeds a fresh RAII temporary store (`TempBenchDir` — never touches or pollutes the caller's live Second Brain) with a deterministic bilingual corpus (English + Thai + Rust code), builds the full index stack (BM25F + local dense vectors, Knowledge Graph + communities, hierarchical RAPTOR summary tree, and multi-language Code Impact graph), and evaluates **6 architectures** across **16 real-world cases** spanning **4 categories**:
  - **6 Architectures:** `bm25_plain` (BM25 Plain), `dense_vector` (Dense Vector), `naive_hybrid_rrf` (Naive Hybrid RRF), `graphrag_standard` (GraphRAG Standard), `hipporag_ppr` (HippoRAG PPR), and `panyaforge_full_stack` (PanyaForge Full-Stack).
  - **4 Categories:** `multihop_bridge`, `bitemporal_evolution`, `proximity_thai_compound`, and `thematic_and_code_impact`.
- **Composite Scoring & Measured Full-Stack Result:** Each architecture's `overall_score` combines 7 quality dimensions (with `faithfulness`, `p50_latency_ms`, and `p95_latency_ms` reported alongside):
  $$\text{overall\_score} = 0.20\cdot\text{Recall@5} + 0.15\cdot\text{MRR} + 0.15\cdot\text{NDCG@5} + 0.15\cdot\text{Multi-Hop} + 0.15\cdot\text{Temporal} + 0.10\cdot\text{Proximity} + 0.10\cdot\text{Thematic}$$
  On the reproducible 6-architecture suite, **`panyaforge_full_stack` achieves a measured `0.933` overall score**, ranking #1 across the combined multi-hop, bi-temporal, Thai/proximity, and thematic/code-impact tasks.
- **SHA-256 Determinism Fingerprint (`verify_benchmark_determinism_fingerprint`):** Computes a canonical lowercase SHA-256 hex digest over `corpus_docs`, `total_cases`, `top_k`, `winner`, and all architectures sorted by `architecture.as_str()` with quality scores rounded to 3 decimal places—deliberately excluding volatile fields (`benchmark_id`, `timestamp`, and wall-clock latencies)—so anyone can independently re-run the suite and confirm bit-identical quality metrics.
- **CLI, HTTP & MCP Interfaces:**
  - **CLI:**
    ```bash
    # Run the 6-architecture suite and persist evals/latest_benchmark.json
    panyaforge bridge benchmark --action run --top-k 5 --markdown

    # Read the latest persisted report as JSON (no re-run)
    panyaforge bridge benchmark --action latest --json
    ```
  - **MCP Tool:** `panyaforge_run_benchmark` (`action: "latest" | "run"`, `top_k` clamped `1..=20`, `save_report`, `include_case_details`). Running (`action: "run"`) is **Master-only**; reading (`action: "latest"`) is available to Master and valid scoped guests.
  - **HTTP API:** `POST /api/bridge/benchmark` (Master / Admin only) and `GET /api/bridge/benchmark/latest` (**Master / Admin only**, `403` for scoped guests via `require_admin_auth`).
- **Further Reading:** See [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md) for the complete architecture specification, per-category benchmark breakdown, and Beyond-Paper retrieval design.

---

## 7. Dual Continual-Learning Loop (Non-Parametric Hebbian Plasticity + Parametric Fine-Tune Flywheel) · วงจรเรียนรู้ต่อเนื่องแบบคู่

**EN:** PanyaForge pairs **fast non-parametric memory adaptation** with **slow parametric model fine-tuning** over the same bounded, secret-redacted feedback stream (`evals/retrieval_feedback.jsonl`). Retrieval corrections immediately reshape Hippocampal dual-graph routing via bounded Hebbian Long-Term Potentiation / Depression (LTP/LTD) weights without waiting for GPU retraining, while the parametric flywheel periodically consolidates those same signals into hard-negative, DPO, and SFT datasets for local model updates.

**TH:** PanyaForge ผสาน **การปรับน้ำหนักไซแนปส์แบบ Non-Parametric (Hebbian Plasticity)** ที่เห็นผลทันทีหลังได้รับฟีดแบ็ก เข้ากับ **วงจร Fine-Tune Flywheel แบบ Parametric** ที่นำฟีดแบ็กชุดเดียวกันไปขุดเป็นชุดฝึก Hard Negatives / DPO / SFT เพื่อปรับปรุงโมเดลระยะยาว

```mermaid
flowchart LR
    FB["evals/retrieval_feedback.jsonl<br/>Proxy · Verifier · User Signals"] -->|"Fast Loop (Non-Parametric)<br/>sync_flywheel_feedback_to_plasticity"| PL["graph/synaptic_weights.json<br/>Bounded Hebbian LTP/LTD + Decay"]
    PL -->|"Immediate routing shift"| HIP["Neuro-Hippocampal PPR<br/>Conductance · Multi-Res · Wave-2"]
    FB -->|"Slow Loop (Parametric)<br/>mine_hard_negatives_scoped"| FT["Hard-Negative / DPO / SFT Tracks<br/>A/B Gate -> Local Fine-Tuning"]
    HIP --> EV["run_hippo_ablation_matrix_scoped<br/>4-Gen Zero-Write Ablation"]
    FT --> ARENA["8-Architecture x 7-Category Arena<br/>PanyaForge v5: 0.896"]
    HIP --> ARENA
```

### Fast-Loop Bridge & CLI Controls (`sync_flywheel_feedback_to_plasticity` & `panyaforge graph plasticity`)

- **Flywheel-to-Plasticity Bridge ([`src/bridge/flywheel.rs`](../src/bridge/flywheel.rs)):** `sync_flywheel_feedback_to_plasticity(paths, namespace, decay_only)` builds a `PlasticityTrainRequest` and invokes `crate::graphrag::hippo::train_plasticity_from_store` ([`src/graphrag/hippo/plasticity.rs`](../src/graphrag/hippo/plasticity.rs)). It translates persisted retrieval feedback into bounded LTP/LTD edge multipliers (or applies Ebbinghaus homeostatic decay only when `decay_only = true`), atomically persisting `<PANYAFORGE_HOME>/graph/synaptic_weights.json` and returning a `PlasticityUpdateSummary`.
- **CLI Subcommand ([`src/cli_brain.rs`](../src/cli_brain.rs)):** Manage synaptic weights directly with `panyaforge graph plasticity --action stats|train|reset`:
  ```bash
  # Read-only scoped inspection (zero disk writes; alias: status)
  panyaforge graph plasticity --action stats --namespace default --json

  # Apply feedback-driven LTP/LTD updates (or add --decay-only for homeostatic decay; alias: consolidate)
  panyaforge graph plasticity --action train --namespace default
  panyaforge graph plasticity --action train --namespace default --decay-only

  # Reset tracked synaptic edge weights globally or for a single namespace (alias: clear)
  panyaforge graph plasticity --action reset --namespace default
  ```
- **HTTP & MCP Governance ([`src/server/routes_brain.rs`](../src/server/routes_brain.rs), [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md)):**
  - **Read-Only Scoped (zero writes):** `GET /api/graph/hippo/plasticity` and MCP `panyaforge_hippo_graph` (`action="plasticity"`).
  - **Admin / Master-Only Writes:** `POST /api/graph/hippo/plasticity/train`, `POST /api/graph/hippo/plasticity/reset`, and MCP `panyaforge_hippo_graph` (`action="plasticity_train" | "plasticity_reset"`).

### 4-Generation Zero-Write Ablation Matrix (`run_hippo_ablation_matrix_scoped`)

Implemented in [`src/bridge/eval.rs`](../src/bridge/eval.rs), `run_hippo_ablation_matrix_scoped(paths, cases, top_k, allowed_scopes)` evaluates an identical set of `RagEvalCase`s across the four progressive Neuro-Hippocampal retrieval generations (`HIPPO_ABLATION_MODES`) in deterministic order, returning `Vec<(String, RagEvalReport)>`:

1. `hippo_v2` — Bipartite Phrase+Passage+Synonymy dual-graph with Recognition Memory + Dual-Seeded PPR.
2. `hippo_conductance` — Relation-Typed Bi-Temporal Conductance + Dentate-Gyrus Pattern Separation PPR.
3. `hippo_multires` — Multi-Resolution Community Supernodes modulated by Hebbian Synaptic Plasticity weights.
4. `hippo_wave2` — Iterative Evidence-Sufficiency Wave-2 Inhibitory Re-Seeded PPR.

The ablation runner enforces fail-closed namespace narrowing via `narrow_scopes` and performs **zero disk writes** (neither graph stores nor evaluation files are modified).

### 8-Architecture × 7-Category Benchmark Arena

Implemented in [`src/bridge/benchmark.rs`](../src/bridge/benchmark.rs), the reproducible benchmark harness extends the earlier 6-architecture suite (Section 6.4) into an isolated, deterministic **8-Architecture × 7-Category (28-case)** Neuro-Hippocampal Benchmark Arena verified by SHA-256 determinism fingerprinting:

- **8 Architectures Evaluated:** `bm25_plain` (BM25 Plain), `dense_vector` (Dense Vector), `naive_hybrid_rrf` (Naive Hybrid RRF), `graphrag_standard` (GraphRAG Standard), `hipporag_ppr` (HippoRAG v1 PPR), `hipporag_v2` (HippoRAG v2, ICML'25), `hipporag_v3_predicted` (Predicted HippoRAG v3), and `panyaforge_full_stack` (PanyaForge v5 Full-Stack).
- **7 Categories (28 Cases):** `multihop_bridge`, `bitemporal_evolution`, `proximity_thai_compound`, `thematic_and_code_impact`, `associative_synonym_multihop`, `continual_conflict_revision`, and `anticipatory_causal_synthesis`.
- **Headline Arena Comparison:**

| Architecture | Overall Score | PanyaForge v5 Gain |
|---|---:|---:|
| **PanyaForge v5 Full-Stack** (`panyaforge_full_stack`) | **`0.896`** | *(baseline winner)* |
| HippoRAG v2 (ICML'25) (`hipporag_v2`) | `0.792` | **`+0.104`** |
| Predicted HippoRAG v3 (`hipporag_v3_predicted`) | `0.791` | **`+0.104`** |

Run or inspect the arena via `panyaforge bridge benchmark --action run --top-k 5 --markdown`, `POST /api/bridge/benchmark`, or MCP `panyaforge_run_benchmark`. See [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md) for the full Neuro-Hippocampal v5 design and per-category analysis.
