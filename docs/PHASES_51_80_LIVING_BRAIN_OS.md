# PanyaForge Phases 51–80: Pure Rust Living Brain OS Architecture Reference
# สถาปัตยกรรมระบบปฏิบัติการสมองมีชีวิต PanyaForge ระยะที่ 51–80 (Pure Rust 100%)

> **Version:** PanyaForge Living Brain OS (Phases 51–80)  
> **Runtime Stack:** 100% Pure Rust (`0` JavaScript files, `0` Python files, `script-src 'none'` SSR + Inline SVG)  
> **MCP Contract:** Strictly **62 MCP Tools** (zero tool-surface bloat across all 30 phases)  
> **Orchestration Model:** 20 Parallel Non-Overlapping Subagents (`SA-01`..`SA-20`), 29 Core Library Modules + 1 Unified E2E Showcase

---

## 1. Executive Overview / ภาพรวมสถาปัตยกรรม (EN + TH)

### English
Phases 51 through 80 elevate **PanyaForge** from a single-agent Second Brain into a complete, deterministic, **100% Pure Rust Living Brain OS** capable of orchestrating 20+ concurrent autonomous agents with zero runtime scripting dependencies (zero Node.js, zero Python, zero browser JavaScript).

The 30-phase architecture is organized into **five tightly composable vertical layers**:
1. **Layer 1 — Multi-Agent Cognitive OS (Phases 51–60):** Distributed hierarchical resource lease arbitration with monotonic fencing tokens, typed priority-FIFO inter-agent mailboxes, causal episodic replay, bounded attention-weighted working memory rings with spillover, hierarchical Goal DAG wave planning & critical-path analysis, adaptive EN↔TH topic drift guards, AGM belief revision with transitive falsification cascades, bilingual contradiction matrices with non-destructive playbooks, zero-loss Ebbinghaus memory tiering with SHA-256 cold archives, and tamper-evident cryptographic audit chains.
2. **Layer 2 — Neuro-RAG & GraphRAG Intelligence (Phases 61–70):** Query complexity routing under latency budgets, calibrated multi-signal score fusion (RRF / CombMNZ / Z-Score) with EN+TH MMR diversification, Pure Rust Thai-English morphological tokenization v2, dynamic glossary mining & hop-decayed expansion, atomic claim decomposition with UTF-8 span grounding, multi-factor Shannon-entropy abstention calibration, bi-temporal multi-hop causal & blast-radius reasoning, temporal knowledge-graph structural diffing, cross-lingual EN↔TH entity canonicalization with weight conservation, and multi-language code symbol blast-radius indexing.
3. **Layer 3 — Foundry Curriculum & Deterministic Eval v6 (Phases 71–72):** Difficulty-stratified 4-stage curriculum learning shard builder with secret/PII hygiene and SimHash deduplication, paired with deterministic Multi-Agent Eval Harness v6 with regression delta verification and SHA-256 manifests.
4. **Layer 4 — Security, Anti-Entropy Sync, SLO & Autonomous Autopilot (Phases 73–77):** Fail-closed capability policy engine & bilingual EN+TH prompt-injection firewall, `O(log N)` Merkle-tree anti-entropy delta sync with CRDT merging & cryptographic inclusion proofs, zero-dependency OpenMetrics/Prometheus histograms & SLO burn-rate budgets, `SKILL.md` parser/safety-linter/dependency registry with quarantine gates, and safe-by-default (`dry_run = true`) autonomous maintenance scheduling.
5. **Layer 5 — Pure Rust Zero-JS SSR Visuals, Deployment Gate & Unified Showcase (Phases 78–80):** Four deterministic inline `<svg>` visualizers (Goal DAG, Swarm Topology, SLO Latency Histogram, Merkle Sync Diff) operating under `Content-Security-Policy: script-src 'none'`, native Pure Rust binary GGUF v2/v3 & Safetensors header inspection with hardware memory readiness gating, and full 30-phase end-to-end integration verification.

### ภาษาไทย
ระยะที่ 51 ถึง 80 ยกระดับ **PanyaForge** จากระบบความจำสำรองสำหรับเอเจนต์เดี่ยว ให้กลายเป็น **ระบบปฏิบัติการสมองมีชีวิต (Living Brain OS) ภาษา Rust แท้ 100%** ที่สามารถประสานงานฝูงเอเจนต์อัตโนมัติพร้อมกันได้มากกว่า 20 ตัว โดยปราศจากการพึ่งพา JavaScript หรือ Python ทั้งฝั่งเซิร์ฟเวอร์และหน้าเว็บ

สถาปัตยกรรมทั้ง 30 ระยะถูกออกแบบเป็น **5 ชั้นหลักที่ทำงานร่วมกันอย่างแม่นยำ (Deterministic & Composable)**:
1. **ชั้นที่ 1 — ระบบปฏิบัติการปัญญาแบบหลายเอเจนต์ (Phases 51–60):** จัดการสิทธิ์ครอบครองไฟล์แบบลำดับชั้นพร้อม Fencing Token, กล่องข้อความระหว่างเอเจนต์แบบมีลำดับความสำคัญ, ระบบบันทึกและรีเพลย์เหตุการณ์เชิงสาเหตุ, วงแหวนความจำทำงานแบบถ่วงน้ำหนักความสนใจ, กราฟเป้าหมาย DAG และเส้นทางวิกฤต, ระบบป้องกันการหลุดประเด็นสองภาษาไทย-อังกฤษ, สมุดบัญชีปรับปรุงความเชื่อแบบ AGM พร้อมการส่งต่อสถานะล้าสมัยเมื่อถูกหักล้าง, เมทริกซ์ตรวจจับข้อขัดแย้งแบบไม่ทำลายข้อมูล, การจัดชั้นความจำ Ebbinghaus พร้อมคลังเก็บเย็นตรวจสอบ SHA-256 และห่วงโซ่ตรวจสอบบัญชีที่ป้องกันการปลอมแปลง
2. **ชั้นที่ 2 — ระบบสืบค้น Neuro-RAG และกราฟความรู้ GraphRAG (Phases 61–70):** ตัวเลือกกลยุทธ์การสืบค้นตามความซับซ้อนและงบเวลา, การรวมคะแนนหลายสัญญาณ (RRF/CombMNZ/Z-Score) พร้อม MMR ลดความซ้ำซ้อน, ตัวตัดคำไทย-อังกฤษ v2 ใน Rust แท้, การขยายคำศัพท์อัตโนมัติแบบลดทอนตามระยะกระโดด, การแยกข้อเท็จจริงและผูกตำแหน่งอ้างอิงระดับไบต์ UTF-8, การตัดสินใจงดตอบเมื่อหลักฐานไม่พอด้วยเอนโทรปีแชนนอน, การให้เหตุผลเชิงสาเหตุหลายขั้น, การตรวจจับความเปลี่ยนแปลงโครงสร้างกราฟตามเวลา, การรวมเอนทิตีสองภาษาไทย-อังกฤษ และกราฟสัญลักษณ์โค้ดหลายภาษาเพื่อวิเคราะห์รัศมีผลกระทบ
3. **ชั้นที่ 3 — โรงหล่อหลักสูตรฝึกโมเดลและการประเมินผล v6 (Phases 71–72):** ตัวสร้างชุดข้อมูลหลักสูตร 4 ระดับความยากพร้อมล้างความลับและตัดข้อมูลซ้ำ และชุดทดสอบการถดถอยสำหรับระบบหลายเอเจนต์ v6 ที่ให้ผลลัพธ์ตรงกันทุกบิต
4. **ชั้นที่ 4 — ความปลอดภัย การซิงค์แบบ Merkle การวัด SLO และระบบดูแลตัวเองอัตโนมัติ (Phases 73–77):** นโยบายสิทธิ์แบบ Fail-Closed และไฟร์วอลล์ป้องกัน Prompt Injection สองภาษา, การซิงค์ส่วนต่างแบบ Merkle Tree + CRDT พร้อมหลักฐานการมีอยู่ทางวิทยาการเข้ารหัส, ฮิสโตแกรม OpenMetrics/Prometheus และงบ SLO ไร้ไลบรารีภายนอก, ทะเบียนตรวจสอบความปลอดภัย `SKILL.md` พร้อมระบบกักกัน, และตารางบำรุงรักษาอัตโนมัติที่ปลอดภัยเป็นค่าเริ่มต้น (`dry_run = true`)
5. **ชั้นที่ 5 — กราฟิก SVG ไร้ JavaScript ประตูตรวจสอบไฟล์โมเดล และการทดสอบบูรณาการครบ 30 ระยะ (Phases 78–80):** ตัวเรนเดอร์ `<svg>` อินไลน์ 4 รูปแบบภายใต้ `script-src 'none'`, ตัวตรวจโครงสร้างไบนารี GGUF/Safetensors และความพร้อมของ RAM/VRAM บนเครื่องเป้าหมาย และชุดทดสอบบูรณาการปลายทางครบทั้ง 29 โมดูล

---

## 2. Five-Layer Architecture Flow / แผนผังสถาปัตยกรรม 5 ชั้น

```mermaid
flowchart TD
    L1["Layer 1: Multi-Agent Cognitive OS (Phases 51-60)<br/>lease_arbiter · mailbox · episodic_replay · working_ring · goal_dag<br/>drift_guard · belief_revision · contradiction_matrix · memory_tiering · audit_chain"]
    L2["Layer 2: Neuro-RAG & GraphRAG Intelligence (Phases 61-70)<br/>thai_morph · glossary_expand · query_router · score_fusion · claim_grounder<br/>abstention_calibrator · causal_reasoner · graph_diff · entity_canonicalizer · symbol_graph"]
    L3["Layer 3: Foundry Curriculum & Eval v6 (Phases 71-72)<br/>preprocess::curriculum · bridge::eval_v6"]
    L4["Layer 4: Security, Sync, SLO & Autopilot (Phases 73-77)<br/>policy_firewall · merkle_sync · metrics_slo · skill_registry · maintenance_scheduler"]
    L5["Layer 5: Zero-JS SSR Visuals, Artifact Gate & Unified E2E (Phases 78-80)<br/>ui_visuals · deploy::artifact_gate · phase80_full_system_e2e_tests"]

    L1 -->|"Scoped memories, beliefs, episodes & leases"| L2
    L1 -->|"Events, telemetry & audit hashes"| L4
    L2 -->|"Grounded corpora, causal chains & entity graphs"| L3
    L2 -->|"Latency, grounding & contradiction metrics"| L4
    L3 -->|"Verified JSONL shards & v6 eval manifests"| L5
    L4 -->|"Merkle diffs, SLO snapshots, firewall & maintenance health"| L5
    L1 -->|"Goal DAG waves & 20-agent swarm leases"| L5
```

```text
+======================================================================================+
|                     PANYAFORGE LIVING BRAIN OS (PHASES 51-80)                        |
|               100% Pure Rust · Zero JS · Zero Python · 62 MCP Tools                  |
+======================================================================================+
| [Layer 1: Multi-Agent Cognitive OS]                                  (Phases 51-60)  |
|   lease_arbiter <-> mailbox <-> goal_dag <-> drift_guard                             |
|   working_ring ==(eviction spillover)==> episodic_replay                             |
|   belief_revision <-> contradiction_matrix -> memory_tiering -> audit_chain (SHA256) |
+------------------------------------------+-------------------------------------------+
                                           |
                                           v
+--------------------------------------------------------------------------------------+
| [Layer 2: Neuro-RAG & GraphRAG Intelligence]                         (Phases 61-70)  |
|   thai_morph -> glossary_expand -> query_router -> score_fusion (+MMR)               |
|   -> claim_grounder -> abstention_calibrator                                         |
|   causal_reasoner <-> graph_diff <-> entity_canonicalizer <-> symbol_graph           |
+-----------------------------------+------+-------------------------------------------+
                                    |      |
                     +--------------+      +---------------+
                     v                                     v
+--------------------------------------+  +--------------------------------------------+
| [Layer 3: Foundry & Eval v6] (71-72) |  | [Layer 4: Security, Sync & Ops] (73-77)    |
|   preprocess::curriculum (4 stages)  |  |   policy_firewall (EN+TH injection block)  |
|   bridge::eval_v6 (4 dimensions)     |  |   merkle_sync (O(log N) diff + CRDT merge) |
|                                      |  |   metrics_slo (OpenMetrics + SLO budgets)  |
|                                      |  |   skill_registry (SKILL.md lint + trust)   |
|                                      |  |   maintenance_scheduler (dry_run default)  |
+-------------------+------------------+  +---------------------+----------------------+
                    |                                           |
                    +---------------------+---------------------+
                                          v
+======================================================================================+
| [Layer 5: Pure Rust SSR Visuals, Artifact Gate & E2E Showcase]       (Phases 78-80)  |
|   ui_visuals (4 inline <svg> renderers, script-src 'none')                           |
|   deploy::artifact_gate (GGUF v2/v3 + Safetensors binary parser & RAM/VRAM gate)     |
|   tests/phase80_full_system_e2e_tests.rs + docs/PHASES_51_80_LIVING_BRAIN_OS.md      |
+======================================================================================+
```

---

## 3. Complete 30-Phase & 20-Subagent Non-Overlapping Claim Matrix / ตารางครบทั้ง 30 ระยะและผู้รับผิดชอบ 20 Subagents

Every phase between 51 and 80 was implemented under a strict exclusive-ownership claim contract across 20 parallel subagents (`SA-01`..`SA-20`) with zero overlapping file edits.

| Phase | Title (EN / TH) | Owner | Pure Rust Module Path | Integration Test File | Core Guarantees |
|---:|---|---|---|---|---|
| **51** | Distributed File & Resource Lease Arbitration / ระบบอนุญาโตตุลาการสิทธิ์ครอบครองทรัพยากร | `SA-01` | `src/brain/lease_arbiter.rs` | `tests/phase51_52_lease_mailbox_tests.rs` | Hierarchical path overlap detection, `Exclusive`/`Shared` modes, monotonic fencing tokens, wait-for cycle deadlock rejection, atomic lockfile persistence. |
| **52** | Typed Inter-Agent Mailbox & Handoff Protocol / กล่องข้อความระหว่างเอเจนต์แบบมีประเภท | `SA-01` | `src/brain/mailbox.rs` | `tests/phase51_52_lease_mailbox_tests.rs` | Typed `MessageKind`, `PriorityFifo` triage, correlated threads & `Ack` receipts, bounded eviction, mandatory secret redaction & fail-closed scope isolation. |
| **53** | Episodic Timeline Segmentation & Narrative Replay / การแบ่งช่วงเหตุการณ์และรีเพลย์เรื่องราว | `SA-02` | `src/brain/episodic_replay.rs` | `tests/phase53_54_episodic_working_tests.rs` | Deterministic boundary segmentation (gap/agent/task/topic), causal-degree keyframe extraction, loss-bounded bilingual narrative compression. |
| **54** | Bounded Attention-Weighted Working Memory Ring / วงแหวนความจำทำงานถ่วงน้ำหนักความสนใจ | `SA-02` | `src/brain/working_ring.rs` | `tests/phase53_54_episodic_working_tests.rs` | Fixed slot & token budgets, exponential recency decay + salience scoring, pin protection, automatic spillover to `EpisodeEvent`. |
| **55** | Hierarchical Goal DAG, Waves & Critical Path / กราฟเป้าหมาย DAG แผนคลื่นงานและเส้นทางวิกฤต | `SA-03` | `src/brain/goal_dag.rs` | `tests/phase55_56_goal_drift_tests.rs` | Cycle-free dependency & parent validation, deterministic parallel execution waves, weighted critical-path & bottleneck detection, atomic goal claim/unlock. |
| **56** | Adaptive Bilingual Drift Guard v2 / ระบบเฝ้าระวังการหลุดประเด็นสองภาษา v2 | `SA-03` | `src/brain/drift_guard.rs` | `tests/phase55_56_goal_drift_tests.rs` | EN↔TH cross-lingual concept anchoring, sliding-window velocity tracking, sub-question suppression, 4-tier bilingual pullback (`OnTrack`→`CheckpointAndReturn`). |
| **57** | AGM Belief Revision Ledger & Falsification Cascade / สมุดบัญชีความเชื่อ AGM และการหักล้างเชิงลูกโซ่ | `SA-04` | `src/brain/belief_revision.rs` | `tests/phase57_58_belief_contradiction_tests.rs` | Noisy-OR Bayesian reinforcement, AGM superseding revision, cycle-safe transitive `derived_from` falsification & confidence decay, immutable `Falsified` warnings. |
| **58** | Bilingual EN↔TH Contradiction Matrix / เมทริกซ์ตรวจจับข้อขัดแย้งไทย-อังกฤษ | `SA-04` | `src/brain/contradiction_matrix.rs` | `tests/phase57_58_belief_contradiction_tests.rs` | Pairwise `NumericMismatch`/`PolarityFlip`/`TemporalOverlap`/`PolicyConflict` detection across memories & beliefs, non-destructive bilingual resolution playbooks. |
| **59** | Zero-Loss Memory Tiering & Cold Archive / การจัดชั้นความจำไร้การสูญหายและคลังเก็บเย็น | `SA-05` | `src/brain/memory_tiering.rs` | `tests/phase59_60_tiering_audit_tests.rs` | Ebbinghaus Hot/Warm/Cold/Frozen tiering, strict protection for pinned/standing-rule/falsified records, SHA-256 checksummed reversible archive & thaw. |
| **60** | Tamper-Evident Cryptographic Audit Chain / ห่วงโซ่ตรวจสอบบัญชีเข้ารหัสป้องกันการปลอมแปลง | `SA-05` | `src/brain/audit_chain.rs` | `tests/phase59_60_tiering_audit_tests.rs` | Append-only JSONL SHA-256 hash chain (`GENESIS`→head), line-accurate corruption & tamper reporting (EN+TH), fail-closed scoped querying & secret redaction. |
| **61** | Query Complexity Router & Latency Budgeting / ตัวจัดเส้นทางคำถามตามความซับซ้อนและงบเวลา | `SA-06` | `src/rag/query_router.rs` | `tests/phase61_62_router_fusion_tests.rs` | Deterministic 6-strategy selector (`Bm25Fast`..`RaptorThematic`), Thai/EN/Mixed script detection, automatic latency-budget downgrade & fallback chains. |
| **62** | Calibrated Score Fusion & EN+TH MMR / การรวมคะแนนหลายสัญญาณและ MMR สองภาษา | `SA-06` | `src/rag/score_fusion.rs` | `tests/phase61_62_router_fusion_tests.rs` | Weighted RRF, CombMNZ, and Z-Score Sigmoid fusion, NaN/Inf sanitization, provenance attribution, and EN+TH token-aware Maximal Marginal Relevance. |
| **63** | Pure Rust Thai-English Morph Tokenizer v2 / ตัวตัดคำไทย-อังกฤษ v2 ภาษา Rust แท้ | `SA-07` | `src/rag/thai_morph.rs` | `tests/phase63_64_thai_glossary_tests.rs` | Linear-time DP lexicon trie segmentation, stealth Unicode stripping, UTF-8 byte-span preservation for `ThaiWord`/`EnglishWord`/`CodeIdentifier`/`MixedCompound`. |
| **64** | Dynamic Bilingual Glossary & Query Expansion / พจนานุกรมไดนามิกและการขยายคำค้นสองภาษา | `SA-07` | `src/rag/glossary_expand.rs` | `tests/phase63_64_thai_glossary_tests.rs` | Built-in + corpus-mined + custom scoped glossary entries, hop-decayed multi-hop expansion with hard drift cap, provenance precedence & secret redaction. |
| **65** | Atomic Claim Decomposition & Span Grounding / การแยกข้อเท็จจริงและผูกหลักฐานระดับไบต์ | `SA-08` | `src/rag/claim_grounder.rs` | `tests/phase65_66_grounding_abstention_tests.rs` | Deterministic atomic claim splitting (EN+TH), UTF-8 char-boundary span anchors, strict verification of numbers, semver versions, and file paths. |
| **66** | Multi-Factor Calibrated Abstention Gate / ประตูตัดสินใจงดตอบแบบปรับเทียบหลายปัจจัย | `SA-08` | `src/rag/abstention_calibrator.rs` | `tests/phase65_66_grounding_abstention_tests.rs` | Normalized Shannon entropy + top1/top2 margin + facet coverage + Phase 65 grounding + contradiction penalty → `Answer`/`PartialWithCaveat`/`Abstain`. |
| **67** | Multi-Hop Bi-Temporal Causal Reasoner / ตัวให้เหตุผลเชิงสาเหตุหลายขั้นสองมิติเวลา | `SA-09` | `src/graphrag/causal_reasoner.rs` | `tests/phase67_68_causal_diff_tests.rs` | Cycle-free forward blast-radius & backward root-cause path search, hop-decayed confidence, `as_of` temporal filtering, bilingual chain formatting. |
| **68** | Temporal Graph Structural Diff & Drift Detector / ตัวตรวจจับความเปลี่ยนแปลงโครงสร้างกราฟตามเวลา | `SA-09` | `src/graphrag/graph_diff.rs` | `tests/phase67_68_causal_diff_tests.rs` | Deterministic snapshot diffing: added/removed/modified nodes & edges, weight drift, emergent hubs, broken bridges, decay hotspots & drift severity band. |
| **69** | Cross-Lingual EN↔TH Entity Canonicalizer / ตัวรวมเอนทิตีสองภาษาไทย-อังกฤษและสุขอนามัยกราฟ | `SA-10` | `src/graphrag/entity_canonicalizer.rs` | `tests/phase69_70_canonical_symbol_tests.rs` | Union-Find entity deduplication (exact, alias, EN↔TH concept, trigram+Levenshtein with numeric-conflict guard), edge weight conservation & self-loop cleanup. |
| **70** | Multi-Language Symbol & Call-Graph Indexer / ตัวทำดัชนีสัญลักษณ์โค้ดหลายภาษาและรัศมีผลกระทบ | `SA-10` | `src/graphrag/symbol_graph.rs` | `tests/phase69_70_canonical_symbol_tests.rs` | Pure Rust regex/structural indexing for Rust, Go, TS, JS, Python, SQL, Markdown; cycle-safe reverse caller blast radius & recommended test discovery. |
| **71** | Curriculum Learning Stratified Dataset Builder / ตัวสร้างชุดข้อมูลหลักสูตรแบ่งชั้นความยาก | `SA-11` | `src/preprocess/curriculum.rs` | `tests/phase71_curriculum_tests.rs` | 4-domain (`English`/`Thai`/`Bilingual`/`Code`) × 4-stage difficulty stratification, secret/PII hygiene, refusal filtering, exact+SimHash dedup, SHA-256 shard manifest. |
| **72** | Deterministic Multi-Agent Eval Harness v6 / ชุดประเมินผลและการถดถอยหลายเอเจนต์ v6 | `SA-12` | `src/bridge/eval_v6.rs` | `tests/phase72_eval_v6_tests.rs` | Isolated sandbox evaluation across 4 dimensions (ownership, task stack, topic drift, temp memory), F1/FPR scoring, regression delta gate & deterministic manifest SHA-256. |
| **73** | Capability Policy & Bilingual Prompt Firewall / เครื่องยนต์นโยบายสิทธิ์และไฟร์วอลล์พรอมพ์สองภาษา | `SA-13` | `src/brain/policy_firewall.rs` | `tests/phase73_policy_firewall_tests.rs` | Fail-closed RBAC capability rules (explicit `Deny` overrides `Allow`), EN+TH prompt-injection, XML smuggling, Unicode BiDi/homoglyph stealth & shell-escape blocking. |
| **74** | Merkle-Tree Anti-Entropy Sync & CRDT Engine / การซิงค์ส่วนต่าง Merkle Tree และ CRDT | `SA-14` | `src/brain/merkle_sync.rs` | `tests/phase74_merkle_sync_tests.rs` | Deterministic radix-2 SHA-256 Merkle trees, `O(log N)` subtree-pruned diffing, verifiable inclusion proofs, LWW+tag-union CRDT merge with tombstone protection. |
| **75** | Zero-Dependency OpenMetrics & SLO Engine / ระบบวัดผล OpenMetrics และงบ SLO ไร้ไลบรารีเสริม | `SA-15` | `src/brain/metrics_slo.rs` | `tests/phase75_metrics_slo_tests.rs` | Lock-safe latency histograms (p50/p95/p99), Prometheus/OpenMetrics text exposition with fail-closed guest scope filtering, SLO burn-rate alerts (EN+TH). |
| **76** | `SKILL.md` Validator, Linter & Trust Registry / ระบบตรวจสอบ ลินต์ และทะเบียนความน่าเชื่อถือสกิล | `SA-16` | `src/brain/skill_registry.rs` | `tests/phase76_skill_registry_tests.rs` | YAML frontmatter + procedure parser, dangerous shell/stealth safety linter auto-quarantining to `Lv0Quarantined`, topological dependency DAG, Laplace trust promotion. |
| **77** | Autonomous Maintenance Scheduler & Autopilot / ตารางบำรุงรักษาและซ่อมแซมตัวเองอัตโนมัติ | `SA-17` | `src/brain/maintenance_scheduler.rs` | `tests/phase77_maintenance_scheduler_tests.rs` | Double opt-in safety (`dry_run = true` default, zero writes unless `live + commit`), cooldown governance with critical bypass, integrated `BrainHeal` & atomic history log. |
| **78** | Pure Rust Zero-JS Inline SVG Visualizers / ตัวเรนเดอร์กราฟิก SVG ภาษา Rust แท้ไร้ JS | `SA-18` | `src/ui_visuals.rs` | `tests/phase78_ui_visuals_tests.rs` | 4 self-contained inline `<svg>` renderers (Goal DAG, Swarm Topology, SLO Histogram, Merkle Sync Diff), bilingual EN+TH labels, strict XML escaping & `is_safe_zero_js_svg`. |
| **79** | Pure Rust GGUF/Safetensors Artifact Gate / ตัวตรวจไบนารี GGUF/Safetensors และประตูฮาร์ดแวร์ | `SA-19` | `src/deploy/artifact_gate.rs` | `tests/phase79_artifact_gate_tests.rs` | Zero-copy bounded binary parser for GGUF v2/v3 & Safetensors headers, symlink-escape protection, weights+KV-cache RAM/VRAM budget gating (`Ready`/`Blocked*`). |
| **80** | Unified 30-Phase E2E Showcase & Architecture Docs / ชุดทดสอบบูรณาการครบ 30 ระยะและเอกสารสถาปัตยกรรม | `SA-20` | `docs/PHASES_51_80_LIVING_BRAIN_OS.md` | `tests/phase80_full_system_e2e_tests.rs` | Cross-layer E2E pipelines composing all 29 modules (Phases 51–79), fail-closed security matrix, zero-secret-leakage proof, and complete EN+TH architecture reference. |

---

## 4. Non-Negotiable System Invariants / กฎเหล็กของระบบ (Strict Invariants)

Every module in Phases 51–80 enforces the following six architectural invariants:

### 4.1 100% Pure Rust Runtime (Zero JS, Zero Python)
- **Invariant:** No `.js`, `.mjs`, `.ts`, `.py`, `package.json`, or `pyproject.toml` files exist anywhere in the runtime or build pipeline.
- **Verification:** All binary parsing (GGUF v2/v3, Safetensors), Thai morphological tokenization, SimHash deduplication, SHA-256 Merkle proofs, OpenMetrics exposition, and SVG rendering execute natively in compiled Rust using existing `Cargo.toml` dependencies only.

### 4.2 Strict 62 MCP Tools Surface Contract
- **Invariant:** Phases 51–80 add **zero** new top-level MCP tool definitions to `src/mcp.rs` or `src/mcp_brain.rs`. The public MCP contract remains strictly **62 tools**, keeping LLM tool-selection accuracy high and KV-cache prefix stability intact.
- **Design:** New Living Brain OS capabilities integrate cleanly underneath existing Second Brain, Workspace, RAG, Foundry, and Telemetry surfaces without bloating agent tool schemas.

### 4.3 Fail-Closed Guest Scope Isolation
- **Invariant:** Every scoped read and write path routes through `crate::brain::tokens::narrow_scopes` (and/or module-level `scope_allows`).
- **Guarantees:**
  - An empty guest allowlist (`Some(&[])`) always fails closed with an authorization error.
  - Requesting a scope outside `allowed_scopes` (e.g., `"secret-tenant"` when only `["work"]` is permitted) is rejected before any disk mutation or cross-tenant data leakage.
  - Path-traversal (`../`), NUL bytes, wildcards, and Unicode BiDi stealth characters in scope or actor identifiers are rejected fail-closed.

### 4.4 Mandatory Secret Redaction
- **Invariant:** All untrusted text ingested, stored, logged, exported, or rendered passes through `crate::redact::redact_secrets`.
- **Coverage:** Inter-agent mailbox messages, episodic summaries, working ring slots, beliefs, contradiction snippets, cryptographic audit chains, curriculum JSONL shards, Merkle sync records, `SKILL.md` bodies, and inline SVG labels never leak API keys, bearer tokens, or private credentials.

### 4.5 Deterministic, Bit-Identical Outputs
- **Invariant:** All collections serialized or hashed use ordered structures (`BTreeMap`, `BTreeSet`) or explicit deterministic sort comparators; floating-point inputs sanitize `NaN`/`Inf` before scoring.
- **Result:** Repeated executions produce bit-identical SHA-256 manifests (`curriculum_manifest.json`, `EvalV6Report::manifest_sha256`, `MerkleTree::root_hash`, `AuditEntry::entry_hash`, `ColdArchiveManifest::payload_sha256`) and identical `<svg>` markup.

### 4.6 Zero-JS `script-src 'none'` SVG Visualizers
- **Invariant:** All Phase 78 visualizations (`render_goal_dag_svg`, `render_swarm_topology_svg`, `render_slo_histogram_svg`, `render_merkle_sync_svg`) emit pure declarative `<svg>` with strict XML/HTML escaping and pass `is_safe_zero_js_svg(...)` (zero `<script>`, zero `javascript:` URIs, zero `on*=` event handlers).

---

## 5. Verification Command / คำสั่งตรวจสอบทั้งระบบ

```bash
# Run Phase 80 Unified 30-Phase E2E Integration Showcase
cargo test --profile ci-test --test phase80_full_system_e2e_tests

# Lint Phase 80 E2E suite with zero warnings allowed
cargo clippy --test phase80_full_system_e2e_tests -- -D warnings

# Run all Phases 51-80 integration suites together
cargo test --profile ci-test --tests
```
