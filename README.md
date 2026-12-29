<p align="center"><img src="assets/noseknows-brain.jpg" alt="PanyaForge · ปัญญาฟอร์จ: สมองที่สอง AI และโรงงานปั้นโมเดลในเครื่องที่ Claude, Codex, Gemini CLI, Cursor และ Local AI ใช้ร่วมกัน" width="100%"></p>

<h1 align="center">PanyaForge · ปัญญาฟอร์จ (โรงงานปัญญา)</h1>

<p align="center">
  <strong>ไทย</strong> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <strong>Local-First Living AI Second Brain &amp; Model Foundry</strong><br>
  <em>สมองที่สอง AI มีชีวิตและโรงงานปั้นโมเดลบนเครื่องคุณเอง — รวมแชต เอกสาร และวิดีโอ → วิวัฒนาการ GraphRAG &amp; Living Cortex Skill Brain ให้ AI ทุกตัวใช้ร่วมกันผ่าน MCP/API → กลั่นความรู้และสกิลไปไฟน์จูนและเสิร์ฟโมเดลครบวงจรในระบบเดียว</em>
</p>

<p align="center">
  <code>v0.3.0 · PanyaForge v5 Neuro-Hippocampal + Video-to-Skill Living Cortex</code> · <code>Pure Rust Core + Thin Python Bridges</code> · <code>62 MCP Tools · 31 Static Resources (+5 Templates) · 19 Prompts</code> · <code>6 Beyond-Paper OpenAI Proxy Models</code> · <code>12 Local + 10 Remote VPS Clients</code> · <code>15 Fine-Tuning Paradigms</code> · <code>9 Serving Engines</code> · <code>MIT License</code>
</p>

---

**PanyaForge** (*ปัญญาฟอร์จ · โรงงานปัญญา*) คือระบบ **Living AI Second Brain & Model Foundry** แบบ Local-First ในไบนารี Rust เดียว ที่รวมทุกขั้นตอนของความรู้และโมเดล AI เป็นสายน้ำเดียวแบบไร้รอยต่อ (One Continuous Flow):

1. **Capture (รวมความรู้จากทุกแหล่งบนเครื่อง)** — ดึงบทสนทนาจาก AI coding agents (Claude Code, Codex, Gemini CLI, Antigravity, Cursor, ChatGPT/Claude exports), โน้ต Markdown / Obsidian, โค้ดรีโป, เอกสาร OCR/ASR และวิดีโอ/SRT/YouTube captions เข้าคลังส่วนตัว `~/.panyaforge` พร้อมปิดบังความลับ/PII อัตโนมัติ
2. **Evolve & Share (สมอง AI มีชีวิตที่ทุกเครื่องมือใช้ร่วมกัน)** — วิวัฒนาการความรู้ด้วย **Neuro-Hippocampal Hybrid RAG & Bi-Temporal Dual-Graph GraphRAG**, **Video-to-Skill Distillation** (`Lv.0–Lv.3` พร้อม **Living Cortex 3D**), **Hebbian Plasticity** และแชร์ให้ AI ทุกตัวผ่าน **Universal MCP Hub** (`62 tools / 31 static resources + 5 templates / 19 prompts` ทั้ง stdio และ Streamable HTTP `/mcp` สำหรับ 12 แอปในเครื่อง + 10 ไคลเอนต์ VPS) และ **OpenAI-Compatible Proxy (`/v1`)** ที่มี **6 Beyond-Paper Virtual Models**
3. **Distill, Fine-Tune & Serve (กลั่นความรู้สู่โมเดลส่วนตัวของคุณ)** — กลั่นความจำ โน้ต และสกิลที่ตรวจสอบแล้วเป็นชุดฝึก **6-track curriculum** ประเมินผลด้วย **RAGAS Eval** และ **8-Architecture Benchmark Arena**, คลีน/แบ่งชุดข้อมูล, เทรนได้ครบ **15 paradigms × 4 methods × 9 backends**, โหลดโมเดลจาก HuggingFace แบบ resumable + SHA-256 และดีพลอยผ่าน **9 serving engines** บน NVIDIA RTX, Apple Silicon, AMD ROCm และ CPU/NPU ทั้งหมดควบคุมได้จาก **8-Tab 3D Studio UI (EN/TH)**

ข้อมูลทุกอย่างอยู่บนดิสก์ของคุณ ไม่ต้องสมัครคลาวด์ ไม่มี telemetry และไม่ฝัง hook ในเครื่องมือ AI

<p align="center"><img src="assets/noseknows-demo.gif" alt="ภาพเคลื่อนไหวจำลอง PanyaForge: บอก Claude Code ครั้งเดียวว่างาน Birch ต้องขออนุมัติก่อน deploy แล้ว Codex ก็รู้กฎนั้นโดยไม่เห็นกฎของลูกค้าอื่น ส่วน Gemini CLI ตอบราคาล่าสุด ไม่ใช่ราคาเก่า" width="100%"></p>

---

## One Continuous Flow · ภาพรวมสถาปัตยกรรม (Rust-First)

```text
  12 Local + 10 Remote VPS AI Clients (Claude Desktop/Code, Codex, Cursor, Windsurf, Antigravity, Cline, Roo Code, Zed, VS Code, Gemini CLI, OpenCode)
           ▲                                           ▲                                          │
           │ Stdio (`panyaforge mcp`)                  │ OpenAI-Compatible RAG Proxy              │ Chats, Docs, Videos,
           │ Streamable HTTP (`/mcp` + VPS Bearer)     │ `/v1/chat/completions`, `/v1/embeddings` │ OCR, ASR, Imports
  ┌────────┴───────────────────────────────────────────┴──────────────────────────────────────────▼────────┐
  │                 PanyaForge Core Binary (Rust · v5 Neuro-Hippocampal + Living Cortex)                   │
  │                                                                                                        │
  │  1. CAPTURE & GOVERNANCE                                                                               │
  │     • Parallel Collectors (rayon), Markdown Vault Sync, Video-to-Skill (Paxa ASR/OCR + MCP AI reuse)   │
  │     • Secret/PII Redaction, SimHash Dedup, Thai Unicode Normalization, Exclusions & Zero-Taint Gate    │
  │                                                                                                        │
  │  2. EVOLVE & SHARE (LIVING AI SECOND BRAIN, GRAPHRAG & UNIVERSAL MCP HUB)                              │
  │     • Memory Vault (8 kinds, namespaces, pins, TTL, Hebbian LTP/LTD + Ebbinghaus decay, CRDT sync,     │
  │       blackboard, Evidence-Gated Skills Lv.0–Lv.3, recurring workflow & knowledge-gap mining)          │
  │     • Beyond-Paper RAG (Thai/EN BM25F + Vector + RRF + MMR + Agentic Multi-Hop + MaxSim Rerank +       │
  │       RAPTOR Pyramid + Wave-2 Inhibitory PPR + Prospective Next-Hop Prefetch + Citation Verifier)      │
  │     • Neuro-Hippocampal Dual-Graph (Bipartite Entity↔Passage + Synonymy, Recognition Memory,           │
  │       Dual-Seeded PPR, DG Pattern Separation, Bi-Temporal `as_of`, Community Supernodes, CA3 Links)    │
  │     • Universal MCP: 62 tools, 31 static resources + 5 URI templates (`panyaforge://`), 19 prompts,    │
  │       scoped VPS guest tokens (ReadOnly / ReadWrite), 6 Beyond-Paper OpenAI Proxy Models               │
  │                                                                                                        │
  │  3. DISTILL, FINE-TUNE & SERVE (LOCAL MODEL FOUNDRY)                                                   │
  │     • Knowledge-to-Model Distillation (6-track suite) + Self-Improving Flywheel + 8-Arch Benchmark     │
  │     • 15 Fine-Tuning Paradigms × 4 Methods × 9 Backends + 9 Multi-Platform Serving Engines             │
  │     • Pure-Rust HuggingFace Hub Client (Resumable HTTP Range Downloads + SHA-256 Verification)         │
  │     • Axum HTTP/SSE Server (:7860) + Embedded 8-Tab 3D Studio UI & Living Cortex 3D Canvas (EN/TH)     │
  └──────────────────────────┬─────────────────────────────────────────────┬───────────────────────────────┘
                             │ JSON / SSE                                  │ OpenAI-Compatible API
                             ▼                                             ▼
              bridges/train_bridge.py                           bridges/serve_bridge.py
        (Optional thin Python launcher for                (Optional thin Python launcher for
         MLX, TRL, Unsloth, Axolotl, verl…)                vLLM, SGLang, TensorRT-LLM, MLX…)
```

> **ทำไมต้องสถาปัตยกรรม Rust-First?** งานเก็บแชตและเอกสารหลายพันไฟล์ ปิดบังความลับ/PII คัดซ้ำ SimHash ปรับสระ-วรรณยุกต์ภาษาไทย ค้นหา Neuro-Hippocampal Hybrid RAG สร้าง Dual-Graph Knowledge Graph ทำ RAGAS Eval รัน MCP ทั้ง stdio และ Streamable HTTP โหลดโมเดล HuggingFace พร้อมตรวจ SHA-256 และรันสตูดิโอ 3 มิติ + Living Cortex 3D ทำงานจบในไบนารีเดียวระดับมิลลิวินาที โดยใช้สคริปต์ Python บาง ๆ (`bridges/`) เฉพาะตอนสั่งเทรนและรันโมเดลบน GPU/Apple Silicon หรือถอดเสียง/OCR วิดีโอด้วย Paxa

<p align="center"><img src="assets/factory-brain-web.webp" alt="หน้าเว็บ PanyaForge Studio บนเครื่อง: สายพานรับความรู้จาก AI ทางซ้าย เชื่อมเป็นวงจรเดียวกับสมอง Living Cortex 3D ทางขวา" width="100%"></p>

---

## Quick Start · เริ่มใช้งานใน 30 วินาที

### 1. ติดตั้ง 1 บรรทัด แล้วพิมพ์ `panyaforge`

```bash
# Option A: ผ่าน npm / npx (ใช้ได้ทั้ง macOS / Linux / Windows)
npm install -g panyaforge
panyaforge                  # เปิดเว็บ PanyaForge Studio + MCP (/mcp) + OpenAI API (/v1) ทันที!
# หรือรันเลยไม่ต้องติดตั้ง:
npx panyaforge

# Option B: ผ่าน CLI 1 บรรทัด (macOS / Linux)
curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
panyaforge

# Option C: ผ่าน PowerShell 1 บรรทัด (Windows)
# irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
```

<details>
<summary>หรือบิลด์เองจากซอร์สโค้ด Rust (Build from source)</summary>

```bash
git clone https://github.com/Boom-Vitt/panyaforge
cd panyaforge
cargo install --path . --locked
panyaforge
```

</details>

### 2. เชื่อมต่อ AI ทุกตัว & ตั้งค่า MCP / API ใน 1 คลิก

เมื่อพิมพ์ `panyaforge` เบราว์เซอร์จะเปิด **`http://127.0.0.1:7860`** อัตโนมัติ พร้อมใช้งานทันที:
- **โหมดง่าย (Easy) · 1 คลิกหน้าแรก:** กด **"เชื่อม AI อัตโนมัติ (1 คลิก)"** เพื่อต่อ Claude Code, Claude Desktop, Codex, Gemini CLI, Cursor, Windsurf, Antigravity, Zed และ OpenCode ทันที ไม่ต้องก๊อปไฟล์ JSON เอง
- **ตั้งค่า & ทดสอบ MCP / API ในหน้าเว็บ:** เปิดการ์ด **MCP & API Hub** ในแท็บ *สมอง AI & GraphRAG* เพื่อกด **ทดสอบ MCP ตอนนี้**, **ทดสอบ API /v1 ตอนนี้**, เลือก Upstream LLM (Ollama / LM Studio / vLLM / MLX / OpenAI / OpenRouter) หรือสร้าง API Key ได้ใน 1 คลิก
- **Streamable HTTP MCP:** `http://127.0.0.1:7860/mcp` (เช็กสถานะสดที่ `/mcp/info`)
- **OpenAI-Compatible RAG/GraphRAG API:** `http://127.0.0.1:7860/v1/chat/completions`, `/v1/embeddings`, `/v1/models`

### 3. คำสั่ง CLI ที่ใช้บ่อย

```bash
# เปิดหน้าเว็บ Studio + MCP + API (เหมือนพิมพ์ panyaforge เปล่าๆ)
panyaforge serve

# เชื่อม MCP เข้าแอป AI ทุกตัวในเครื่องจาก CLI
panyaforge install --all-clients

# รวมแชตเก่า + ซิงก์โน้ตเข้าสมอง + สร้าง GraphRAG
panyaforge collect
panyaforge brain sync --path ~/notes --namespace work

# ค้นหา Hybrid RAG และ GraphRAG
panyaforge rag query "architecture decisions for auth" --mode hybrid --top-k 8
panyaforge graph query "how do auth modules connect to token rotation?" --mode hybrid --hops 2

# กลั่นความรู้จากสมองเป็นชุดฝึก 6-track พร้อม manifest
panyaforge bridge suite --max-per-format 300

# พิมพ์สคริปต์เชื่อมต่อ MCP ทั้ง 12 แอป หรือตรวจสุขภาพระบบ
panyaforge mcp-config
panyaforge doctor
```

> ใช้ `--port 8080` หรือ `--no-open` สำหรับโหมดเซิร์ฟเวอร์, `panyaforge show` สำหรับสร้างไฟล์ HTML แบบสแตติก หรือ `npx -y panyaforge mcp` เพื่อรันเป็น stdio MCP server ได้ทันทีโดยไม่ต้องติดตั้งก่อน

---

## Highlights · จุดเด่น PanyaForge v5 Neuro-Hippocampal & `v0.3.0` Living Cortex

### ✨ New in `v0.3.0`: Video-to-Skill (Paxa + Connected AI) & Living Cortex 3D Evolving Brain
- **Video / Transcript → Executable Skill (`src/brain/video_skill.rs` + `bridges/paxa_bridge.py`):** ป้อนลิงก์ YouTube captions (`--yes`), SRT/WebVTT, transcript หรือไฟล์วิดีโอผ่าน browser `<video>`+`<canvas>` keyframe sampler (ไม่เขียนไฟล์ภาพดิบลงดิสก์) พร้อมค่าเริ่มต้นสายไทย-อังกฤษ **Paxa** (`paxalabs/paxa-poopeyasr-50m` ASR 50M + `wayu-ai/wayu-paxa-ocr-zero` OCR 0.9B) โดยให้ความสำคัญกับการใช้ **MCP Host AI (Claude / Gemini / Codex / Cursor / Antigravity)** หรือ **Local AI ที่ต่ออยู่แล้ว** ก่อน และแจ้งสถานะ `video_supported` / `image_frames_supported` + `capability_notice` ชัดเจนใน MCP
- **Evidence-Gated Skill Levels (`Lv.0`–`Lv.3`) & Safety Guard:** แยก Provenance (`My SOP` → `Lv.2 Trusted`, `External Video` → `Lv.1 [unverified]`) ออกจากเลเวลจริง, กักกันร่างอันตราย (`rm -rf`, `curl | sh`, prompt injection) ไว้ที่ `Lv.0` ใน `brain/skill_drafts.jsonl` พร้อมกล่องยืนยันสีแดง, รวมสกิลแบบไม่เขียนทับ (`upsert_merge_skills`), และ export `SKILL.md` ผ่าน MCP / Copy-Download โดยไม่แก้ไฟล์นอก store
- **Living Cortex 3D (`web/factory3d.js`):** โหลดคู่ `/api/graph/snapshot?max_nodes=60` + `/api/brain/skills` (≤20 สกิลในโควตา 80 โหนดเดิม, 0 shader ใหม่) กลีบสมองบานจริงเมื่ออนุมัติสกิล (`pf:skill-approved`), เส้นประสาทสว่างตาม `plasticity` จริงจากปุ่ม `✓ Worked` / `✗ Outdated`, และจาง/แดงเมื่อเสื่อมหรือขัดแย้ง (ไม่มีหลอด XP หลอก)

### Neuro-Hippocampal Retrieval & Beyond-Paper Architecture (Phases 1–50)
- **Bipartite Dual-Graph + Synonymy** *(กราฟสองฝ่าย + ขอบคำพ้องความหมาย)* — รวมโหนดเอนทิตีและพาสเสจไว้ในกราฟสองฝ่ายเดียว พร้อมขอบคำพ้องไทย-อังกฤษให้ค้นข้ามสำนวนได้แม่นยำ
- **Recognition Memory + Dual-Seeded PPR** *(ความจำแบบรู้จำ + Personalized PageRank หว่านเมล็ดคู่)* — กรองทริปเปิลด้วย recognition gating และหว่านเมล็ด PPR พร้อมกันจากเอนทิตีและพาสเสจความมั่นใจสูง
- **Dentate-Gyrus Pattern Separation & Bi-Temporal `as_of` Conductance** — แยกความจำใกล้เคียงข้ามโปรเจกต์/ลูกค้าอย่างชัดเจน และถ่วงน้ำหนักขอบกราฟตามเวลาจริง `as_of` ให้ความแม่นยำ Temporal `1.000` และ Continual `1.000`
- **Multi-Resolution Community Supernodes & CA3 Latent Link Prediction** — เชื่อมซูเปอร์โหนดชุมชนหลายระดับกับเส้นเชื่อมแฝง CA3 สำหรับความสัมพันธ์ข้ามเอกสาร
- **Hebbian Synaptic Plasticity (LTP/LTD + Ebbinghaus Decay)** — เส้นทางที่ถูกใช้งานจริงจะแข็งแรงขึ้น (LTP) ขณะที่ข้อมูลเก่าหรือขัดแย้งจะค่อย ๆ จางลง (LTD + Ebbinghaus)
- **Wave-2 Inhibitory PPR & Prospective Next-Hop Prefetch** — ลดสัญญาณรบกวนจากฮับใหญ่ในคลื่นที่สองและดึงบริบทขั้นถัดไปล่วงหน้า

### 8-Architecture × 7-Category Neuro-Hippocampal Benchmark Arena (Release Mode, 51 Docs, 28 Bilingual Cases)

วัดผลบนชุดทดสอบ pure-Rust แบบทำซ้ำได้ (`panyaforge bridge benchmark --action run --markdown`) เหนือกว่า HippoRAG v2 (ICML'25), HippoRAG v3, GraphRAG และ hybrid baselines ถึง **`+0.103` ถึง `+0.302`** โดยไม่ต้องพึ่งฐานข้อมูลภายนอกหรือคลาวด์:

| Rank | Architecture | Overall | PanyaForge v5 Gain | Verified Release-Mode Metrics (51 Docs · 28 Bilingual Cases) |
| :---: | --- | :---: | :---: | --- |
| **#1** | **PanyaForge v5 Full-Stack** | **`0.894`** | **#1 Winner** | Recall@5 **`0.920`** · MRR **`0.905`** · Temporal **`1.000`** · Proximity **`1.000`** · Thematic/Code **`1.000`** · Continual **`1.000`** · Causal **`1.000`** · Faithfulness **`0.973`** · P50 `83.25 ms` |
| **#2** | **HippoRAG v2 (ICML'25)** | `0.790` | **`+0.103`** | Recall@5 `0.893` · MRR `0.929` · Temporal `0.750` · Continual `0.500` · Faithfulness `0.899` · P50 `10.39 ms` |
| **#3** | **HippoRAG v3 (Predicted)** | `0.790` | **`+0.103`** | Recall@5 `0.893` · MRR `0.929` · Temporal `0.750` · Continual `0.500` · Faithfulness `0.899` · P50 `12.96 ms` |
| **#4** | **HippoRAG v1 PPR** | `0.705` | **`+0.191`** | Single-graph Personalized PageRank associative retrieval baseline |
| **#5** | **Naive Hybrid RRF** | `0.669` | **`+0.227`** | Unweighted BM25 + dense vector reciprocal rank fusion baseline |
| **#6** | **BM25 Plain** | `0.663` | **`+0.233`** | Lexical term-matching baseline |
| **#7** | **GraphRAG Standard** | `0.652` | **`+0.244`** | Standard entity & community graph grounding baseline |
| **#8** | **Dense Vector** | `0.594` | **`+0.302`** | Embedding-only retrieval baseline |

```bash
# คำสั่งลัด Beyond-Paper v5
panyaforge bridge benchmark --action run --markdown
panyaforge rag verify --answer "Auth uses RS256 [1]." --query "auth signing"
panyaforge rag budget-pack --query "token rotation" --budget 8192 --profile coding
panyaforge graph code-impact --action hotspots --top-k 10
panyaforge brain sync-bundle --action export --file ./brain-sync.json
panyaforge brain workflows
panyaforge brain gaps
```

---

## Stage 1 · Living AI Second Brain, GraphRAG & Universal MCP Hub

### 1. Memory Vault & Evolving Skills (`panyaforge brain`)

คลังความจำระยะยาวข้ามทุกเครื่องมือ AI รองรับ **8 memory kinds** (`semantic`, `episodic`, `procedural`, `decision`, `preference`, `project_fact`, `bug_fix`, `bookmark`), namespaces, pinning, TTL expiry, secret redaction อัตโนมัติ, ตรวจจับความจำขัดแย้ง, ซิงก์คลังโน้ต Markdown (Obsidian-compatible) และสำรอง/กู้คืนเป็น JSON

| CLI Command | What It Does |
| --- | --- |
| `panyaforge brain remember "<text>" --kind decision --namespace work --pin` | บันทึกความจำพร้อมประเภท แท็ก ความสำคัญ ปักหมุด หรือ `--ttl-days` |
| `panyaforge brain recall "<query>" --namespace work --top-k 10` | เรียกคืนความจำที่เกี่ยวข้อง (รองรับ `--kind`, `--pinned-only`) |
| `panyaforge brain update <id>` / `pin <id>` / `forget <id>` | แก้ไข ปักหมุด หรือลบความจำตาม ID |
| `panyaforge brain sync [--path <dir>]` / `ingest` / `prune` | ซิงก์แชต ความจำ OCR/ASR และไฟล์ในเครื่องเข้าสู่คลัง + RAG + Graph |
| `panyaforge brain timeline` / `status` / `tags` / `conflicts` | ดูไทม์ไลน์ สถานะคลัง แท็ก และความจำที่ขัดแย้งกัน |
| `panyaforge brain export-md` / `backup --out <file>` / `restore --file <file>` | ส่งออก Markdown หรือสำรอง/กู้คืนแบบ JSON |

### 2. Pure-Rust Hybrid RAG (`panyaforge rag`) & GraphRAG (`panyaforge graph`)

- **Hybrid RAG (`panyaforge rag`):** รวม BM25F + dense vectors (`local_hash` 256-dim ออฟไลน์ หรือ `openai_compat` embeddings), RRF + MMR, ColBERT-style MaxSim reranking, RAPTOR summary pyramid, Agentic multi-hop และ token-budget packing พร้อมอ้างอิง `[1]`, `[2]`
- **Knowledge Graph & GraphRAG (`panyaforge graph`):** สกัด **12 entity types** (`concept`, `project`, `file`, `symbol`, `tool`, `model`, `person`, `decision`, `bug`, `tag`, `organization`, `url`), ตรวจกลุ่มชุมชน (PageRank Label Propagation), รองรับโหมด `local`, `global`, `hybrid` (**DRIFT**), `neighbors`, `path`, `bridges`, `temporal`, `code-impact`, `decisions`, `why`, `hippo`, และส่งออก `mermaid` / `graphml`

### 3. Universal MCP Hub — 62 Tools · 31 Static Resources (+5 Templates) · 19 Prompts · 12 Local + 10 Remote VPS Clients

เชื่อมต่อครั้งเดียวผ่าน **stdio** (`panyaforge mcp`) หรือ **Streamable HTTP** (`http://127.0.0.1:7860/mcp` หรือ remote HTTPS `/mcp` พร้อม scoped Bearer guest tokens):

| Capability | Count | Highlights |
| --- | :---: | --- |
| **MCP Tools** | **62** | Core Capture & Foundry (`panyaforge_log`, `panyaforge_search`, `panyaforge_show`, `panyaforge_status`, `panyaforge_preprocess`, `panyaforge_export`, `panyaforge_deploy_plan`, `panyaforge_hf_catalog`, `panyaforge_local_models`, corpus catalog/overview) + Living Brain, Evolving Skills, Hybrid/Agentic/MaxSim/RAPTOR/Budget-Pack/Verify/Prospective-Prefetch RAG, Dual-Graph GraphRAG, Code Impact, CRDT Sync, Flywheel และ 8-Arch Benchmark Arena |
| **Static Resources** | **31** | `panyaforge://brain/overview`, `profile`, `recent`, `graph/summary`, `graph/mermaid`, `graph/health`, `graph/bridges`, `graph/hippo-stats`, `graph/predicted-links`, `graph/plasticity`, `rag/prospective-readiness`, `memories`, `memories/markdown`, `memory-stats`, `conflicts`, `readiness`, `start`, `drafts`, `blackboard`, `contradictions`, `skills`, `raptor/summary`, `decisions`, `flywheel/ledger`, `benchmark/latest`, `budget/profiles`, `code/hotspots`, `guardrails/rules`, `workflows`, `gaps`, และ `panyaforge://corpus/catalog` |
| **URI Templates** | **5** | `panyaforge://brain/memories/{namespace}`, `entity/{key}`, `document/{id}`, `community/{id}`, `similar/{chunk_id}` |
| **Slash Prompts** | **19** | `second-brain-briefing`, `graphrag-deep-dive`, `rag-grounded-answer`, `finetune-from-brain`, `project-handoff`, `daily-second-brain-digest`, `debug-with-brain`, `obsidian-knowledge-synthesis`, `session-start-briefing`, `review-learned-rules`, `resolve-belief-contradictions`, `sleep-consolidation-review`, `pre-edit-blast-radius`, `close-feedback-flywheel`, `benchmark-beyond-paper`, `sync-brain-bundle`, `pr-change-risk-and-tests`, `verify-claims-and-citations`, `close-knowledge-gaps` |
| **AI Clients** | **12 Local + 10 Remote VPS** | **Local (12):** Claude Desktop, Claude Code, OpenAI Codex CLI, Cursor, Windsurf, Google Antigravity, Cline, Roo Code, Zed, VS Code Copilot, Gemini CLI, OpenCode · **Remote VPS HTTP + Bearer (10):** Claude Code, Codex CLI, Cursor, Windsurf, Antigravity, Cline, Roo Code, VS Code Copilot, Gemini CLI, OpenCode |

### 4. OpenAI-Compatible RAG / GraphRAG & Embeddings Proxy (`/v1/*`)

ชี้แอปหรือ IDE ที่รองรับ OpenAI API มาที่ `http://127.0.0.1:7860/v1`:
- **`GET /v1/models`** — แสดง **6 Beyond-Paper OpenAI Proxy Models** (`panyaforge-agentic`, `panyaforge-raptor`, `panyaforge-architect`, `panyaforge-budget`, `panyaforge-hippo`, `panyaforge-prospective`), โมเดลหลัก (`panyaforge-brain`, `panyaforge-rag`, `panyaforge-graphrag`, `panyaforge-graph-local`, `panyaforge-graph-global`) และโมเดลที่รันอยู่ในเครื่อง
- **`POST /v1/chat/completions`** — ดึงบริบทจาก PanyaForge Brain อัตโนมัติแล้วส่งต่อไปยัง Local Upstream LLM (vLLM, MLX, Ollama, llama.cpp ฯลฯ ที่ผ่านการตรวจ SSRF) หรือทำงานแบบ context-only dry-run เมื่อออฟไลน์
- **`POST /v1/embeddings`** — เวกเตอร์ออฟไลน์ (`panyaforge-local-hash-256`, ปรับได้ 32–2048 มิติ) ไม่เรียก API ภายนอก

---

## Stage 2 · Knowledge-to-Model Distillation, Fine-Tuning & Multi-Platform Serving Foundry

### 1. Knowledge-to-Model Distillation & Pure-Rust RAGAS Eval (`panyaforge bridge`)

เปลี่ยนความรู้ สกิล และบทสนทนาในสมองให้กลายเป็นชุดฝึกคุณภาพสูงในขั้นตอนเดียว:

| Command | Capability |
| --- | --- |
| `panyaforge bridge suite` | ส่งออกชุดข้อมูลฝึกครบ **6 แทร็ก** พร้อม JSON manifest: `rag_sft` (grounded QA + abstention), `graph_sft` (multi-hop GraphRAG reasoning), `embedding_triplets`, `rag_dpo`, `memory_sft`, และ `mcp_sft` (agentic `tool_calling`) |
| `panyaforge bridge export-dataset --format <fmt>` | ส่งออกทีละแทร็ก หรือใช้ `export-all` / `export-mcp-sft` |
| `panyaforge bridge eval --mode hybrid --top-k 5` | ประเมินคุณภาพ RAGAS แบบ pure-Rust: `Recall@k`, `Precision@k`, `MRR`, `NDCG@k`, `Faithfulness`, `Answer Relevance` |
| `panyaforge bridge compare-modes` | เทียบคุณภาพทั้ง **6 โหมดสืบค้น** (`bm25`, `vector`, `hybrid`, `graph_local`, `graph_global`, `graph_hybrid`) |

### 2. Pre-Processing, Post-Processing & Eval Lab

นำเข้าประวัติแชตภายนอก (`panyaforge import <file>` รองรับ ChatGPT, Claude.ai, ShareGPT, ChatML, Alpaca, JSONL) และสื่อมัลติโมดอล (`panyaforge ocr <dir>`, `panyaforge asr <dir>`) แล้วทำความสะอาดและตรวจสอบในเครื่อง:

| Stage | CLI Command | Key Capabilities |
| --- | --- | --- |
| **Pre-Processing** | `panyaforge preprocess` | Exact + SimHash near-dedup, ปิดบังความลับ/PII, ปรับสระ-วรรณยุกต์ภาษาไทย, กรองภาษา (`all`/`th`/`en`/`mixed`/`code`), คะแนนคุณภาพ, แบ่งชังก์, แบ่งชุด train/val/test แบบ deterministic |
| **Post-Processing** | `panyaforge postprocess` | ตรวจและซ่อมสคีมา JSONL, ลินต์ chat template (`chatml`, `gemma`, `llama3`, `mistral`, `typhoon`, `deepseek`), จำกัดความยาวเอาต์พุต, ปรับสมดุลคลาส (`router`, `kto`) |
| **Eval Lab** | `panyaforge eval <samples.json>` | เทียบ Base vs. Tuned: Exact Match, Token F1, ROUGE-L, JSON validity, refusal rate และ diff รายตัวอย่าง |
| **Model Card** | `panyaforge model-card` | สร้าง HuggingFace `README.md` สองภาษา (EN + TH) พร้อมสถิติชุดข้อมูลและเมทาดาต้าการเทรน |

### 3. All 15 Fine-Tuning Paradigms × 4 Methods × 9 Backends

| Dimension | Supported Options |
| --- | --- |
| **15 Paradigms** | **SFT (4):** `sft_chatml`, `sft_sharegpt`, `sft_alpaca`, `sft_completions` · **Preference Alignment (4):** `dpo`, `orpo`, `simpo`, `kto` · **Reasoning RL (1):** `grpo` (RLVR) · **Pre-Training (1):** `cpt` · **Agents & Routing (2):** `tool_calling`, `router` · **Retrieval & Multimodal (3):** `embeddings`, `vision_ocr`, `speech_asr` |
| **4 Adaptation Methods** | `lora` · `qlora` (4-bit) · `dora` · `full` |
| **9 Training Backends** | `mlx` (Apple Silicon) · `trl` · `unsloth` · `llama_factory` · `axolotl` · `torchtune` · `verl` · `deepspeed` · `ms_swift` |

```bash
panyaforge export --paradigm sft_chatml --backend unsloth --method qlora --base-model scb10x/typhoon2.1-gemma3-4b
panyaforge finetune --paradigm dpo --backend mlx --method qlora --dry-run
```

### 4. Multi-Platform Serving — 9 Production & Local Engines

| Engine (`--engine`) | Target Hardware | Highlights & Quantization |
| --- | --- | --- |
| **vLLM** (`vllm`) | NVIDIA RTX 30xx/40xx/50xx (Blackwell), L40S/H100, AMD ROCm | PagedAttention, hot-loaded LoRA adapters, NVFP4 / FP8 / AWQ / GPTQ |
| **SGLang** (`sglang`) | NVIDIA RTX 30xx/40xx/50xx, Datacenter GPU, AMD ROCm | RadixAttention prefix caching, structured JSON decoding, FP8 / AWQ |
| **TensorRT-LLM** (`tensorrt_llm`) | NVIDIA RTX 30xx/40xx/50xx (Blackwell), H100 | Peak NVIDIA throughput with NVFP4 / FP8 / INT4-AWQ / SmoothQuant |
| **MLX** (`mlx`) | Apple Silicon (M1–M4 Unified Memory) | Native Metal 4-bit/8-bit serving & seamless MLX LoRA adapter loading |
| **llama.cpp** (`llama_cpp`) | CPU, Apple Metal, NVIDIA CUDA, AMD Vulkan/ROCm | Universal GGUF (`Q4_K_M`, `Q6_K`, `Q8_0`) with OpenAI-compatible server |
| **Ollama** (`ollama`) | macOS, Linux, Windows (GPU + CPU) | One-command `Modelfile` generation and local model registry serving |
| **ExLlamaV2** (`exllama_v2`) | NVIDIA RTX 8GB–24GB+ | Ultra-fast EXL2 (`exl2_4bpw`, etc.) quantization for consumer RTX VRAM |
| **ONNX Runtime GenAI** (`onnx_genai`) | DirectML, CUDA, CPU, Edge/NPU | Cross-platform INT4/FP16 ONNX serving (great for ASR & compact LLMs) |
| **OpenVINO** (`openvino`) | Intel CPU, iGPU, NPU | INT4 (`int4_ov`) & FP16 optimized deployment on Intel hardware |

```bash
panyaforge deploy --list-engines
panyaforge deploy --engine vllm --model Qwen/Qwen2.5-7B-Instruct-AWQ --gpu-profile rtx_4090_24g
panyaforge serve-model --engine mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8000
```

### 5. Pure-Rust HuggingFace Hub Downloader (`panyaforge hf`)

ค้นหาและดาวน์โหลดโมเดลไทยและสากล (Typhoon 2.1, Typhoon OCR/ASR, Qwen 2.5, Gemma 3, DeepSeek-R1-Distill, MLX 4-bit, GGUF และโมเดล Embeddings/Reranker เช่น `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`) พร้อม HTTP range resume และตรวจ SHA-256 โดยไม่ต้องลง `huggingface-cli`:

```bash
panyaforge hf catalog
panyaforge hf search "typhoon" --limit 10
panyaforge hf download bartowski/gemma-3-4b-it-GGUF --pattern "*Q4_K_M*.gguf"
panyaforge hf local
```

> ตั้งค่า `HF_TOKEN` (หรือส่ง `--token`) สำหรับโมเดลแบบ gated เช่น `meta-llama/Llama-3.2-3B-Instruct`

### 6. Embedded 8-Tab 3D Studio UI (`panyaforge serve`)

รัน `panyaforge` หรือ `panyaforge serve` เพื่อเปิดเว็บสตูดิโอในเครื่อง (`http://127.0.0.1:7860`) รองรับ **EN / TH**, ธีมมืด/สว่าง, โหมด **Easy / Guided / Pro** และสตรีม SSE ครบ **8 แท็บ**:
1. **PanyaForge Studio** — ภาพรวม 3D + **Living Cortex 3D**, การ์ดเริ่มต้น 1 คลิก (เชื่อม AI, ถามสมอง, สอนกฎถาวร, ดึงแชต, และ Video-to-Skill) และความพร้อมชุดฝึก
2. **Living Brain & GraphRAG** — Memory Vault, Evolving Skills (`Lv.0–Lv.3`), Hybrid RAG & Dual-Graph, Interactive Knowledge Graph Canvas, Beyond-Paper Workbench, 8-Arch Benchmark Arena, Governance & Markdown Vault Sync และ MCP & API Hub
3. **HuggingFace Hub** — แคตตาล็อกโมเดลไทย/RTX/MLX/GGUF/Multimodal พร้อมโหลด 1 คลิก
4. **Pre-Processing** — ลบซ้ำ, ปรับภาษาไทย, ปิดบัง PII/ความลับ, กรองคุณภาพ และแบ่ง split
5. **Fine-Tuning** — 15 paradigms × 4 methods × 9 backends พร้อมล็อกสดและ dry-run
6. **Post-Process & Eval** — ตรวจซ่อมสคีมา, พรีวิว chat template, Eval Lab และสร้าง Model Card สองภาษา
7. **Deploy & Serve** — วางแผน VRAM และรันเซิร์ฟเวอร์ 9 เอนจิน
8. **Explorer** — ค้นหาข้อความเต็มไทย/อังกฤษ และนำเข้าไฟล์แชต/OCR/ASR

---

## Documentation Guides · คู่มือเจาะลึก

### Living Brain, GraphRAG, MCP & VPS
| Guide | Topic |
| --- | --- |
| [Beyond-Paper Architecture (Phases 1–50)](docs/BEYOND_PAPER_ARCHITECTURE.md) | สถาปัตยกรรม Neuro-Hippocampal v5: Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Hebbian Plasticity, Wave-2 Inhibitory PPR, Prospective Prefetch, Agentic MaxSim, RAPTOR, Verifier, Code Impact, Flywheel และ 8-Arch Benchmark Arena |
| [VPS Deployment & Scoped Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md) | การเปิดใช้บน VPS ผ่าน Streamable HTTP `/mcp` พร้อม scoped guest tokens และคอนฟิก 10 ไคลเอนต์ |
| [Second Brain & Universal MCP Hub](docs/SECOND_BRAIN_MCP.md) | Memory Vault, 62 MCP tools, 31 static resources + 5 templates, 19 prompts และการต่อ 12 แอปในเครื่อง + 10 VPS clients |
| [Hybrid RAG & Knowledge Graph (GraphRAG)](docs/HYBRID_RAG_AND_GRAPHRAG.md) | BM25F + Vector + RRF + MMR, 12 entity types, ชุมชนกราฟ, Local/Global/DRIFT GraphRAG และการส่งออก Mermaid/GraphML |
| [Brain-to-Fine-Tune Bridge, RAGAS Eval & OpenAI Proxy](docs/BRAIN_TO_FINETUNE_BRIDGE.md) | ชุดฝึก 6-track, RAGAS Eval, 8-Arch Benchmark Arena และ 6 Beyond-Paper OpenAI proxy models |
| [MCP & Legacy Migration Guide](docs/MCP_AND_MIGRATION.md) | การเชื่อมต่อ MCP และรายละเอียดความเข้ากันได้ย้อนหลัง |

### Model Foundry, Fine-Tuning, Serving & Architecture
| Guide | Topic |
| --- | --- |
| [System Architecture](docs/ARCHITECTURE.md) | โครงสร้างโมดูล Rust, โครงสร้างไฟล์ใน store, Axum/SSE Studio และสัญญาเชื่อมต่อ Python bridges |
| [Pre-Processing, Post-Processing & Eval Lab](docs/PRE_POST_PROCESSING.md) | Dedup, การจัดมาตรฐานภาษาไทย, PII/secret redaction, template linting, Base-vs-Tuned Eval และ Model Cards |
| [Fine-Tuning Guide (15 Paradigms × 9 Backends)](docs/FINETUNING_GUIDE.md) | แนวทางเลือก paradigm, สูตร LoRA/QLoRA/DoRA/Full บน Apple Silicon MLX และ NVIDIA RTX |
| [Multi-Platform Serving Guide (9 Engines)](docs/MULTI_PLATFORM_SERVING.md) | vLLM, SGLang, TensorRT-LLM, ROCm, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX GenAI, OpenVINO |
| [HuggingFace Hub & Model Downloader](docs/HUGGINGFACE_HUB.md) | แคตตาล็อกโมเดลไทย/สากล, การดาวน์โหลด 1 คลิก, glob patterns และ SHA-256 resume |

คู่มือเสริม (ไทย): [Agents](docs/agents.md) · [Notes](docs/brain.md) · [Conversations](docs/conversations.md) · [VPS](docs/vps.md) · [Corpus tools](docs/corpus.md)

---

## Verification & Testing · การทดสอบ

ชุดทดสอบทั้งหมดรันในโฟลเดอร์ชั่วคราวแบบแยกส่วน ไม่แตะคลังข้อมูลจริงของคุณ:

```bash
# Rust core, CLI, Living Brain, Hybrid RAG, GraphRAG, Bridge, MCP, HF, Fine-Tuning & Deploy tests
cargo test --all-targets

# End-to-end PanyaForge CLI & MCP compatibility suite
python3 tests/test_panyaforge_compat.py

# Zero-dependency Python verification suites
python3 test_factory.py && python3 test_brain.py && python3 test_web.py && python3 eval_brain.py
```

---

## Privacy & Security · ความเป็นส่วนตัวและความปลอดภัย

### ความเป็นส่วนตัว

- **Local-first by design:** ข้อมูลทั้งหมดเก็บอยู่นอกรีโปที่ `~/.panyaforge` (ปรับพาธได้ผ่าน `PANYAFORGE_HOME`) ไม่มีบัญชีคลาวด์ ไม่มี telemetry และไม่อัปโหลดข้อมูลโดยไม่ได้รับอนุญาต
- **Loopback & SSRF defense:** `panyaforge serve` ผูกพอร์ตที่ `127.0.0.1` เป็นค่าเริ่มต้น พร้อม localhost `Origin`/CSRF guards, security headers (`nosniff`, `DENY`, `no-referrer`) และการตรวจ SSRF สำหรับ upstream LLM URLs
- **Defense in depth:** รูปแบบความลับทั่วไป (API keys, bearer tokens, JWTs, private keys) และ PII จะถูกปิดบังเป็น `[REDACTED]` ในขั้นตอน ingest, export, MCP และสร้างชุดฝึก โปรดตรวจสอบชุดข้อมูลอ่อนไหวก่อนเผยแพร่โมเดลเสมอ
- **License:** [MIT](LICENSE)

---

<details>
<summary>Backward Compatibility Note · ความเข้ากันได้ย้อนหลัง (Legacy Store, MCP Aliases &amp; Python Entrypoints)</summary>

PanyaForge รักษาความเข้ากันได้ย้อนหลัง 100% แบบเงียบภายใต้ระบบ (silent fallbacks) สำหรับผู้ใช้และสคริปต์เดิมจากยุค `data-factory` และ `noseknows`:
- **Store & Environment Fallbacks:** หากมีคลังเดิมที่ `~/.data-factory` หรือ `~/.noseknows` หรือมีการตั้งค่า `DATA_FACTORY_HOME` / `NOSEKNOWS_HOME` ระบบจะอ่านและใช้งานต่อได้ทันทีโดยไม่ต้องย้ายข้อมูลด้วยมือ (การติดตั้งใหม่จะใช้ `~/.panyaforge` และ `PANYAFORGE_HOME` เป็นค่าเริ่มต้น)
- **Legacy MCP Aliases:** ชื่อเครื่องมือเดิม `factory_log`, `factory_search` และ `factory_show` ยังทำงานร่วมกับ `panyaforge_*` ครบทั้ง 62 MCP tools
- **Python CLI Entrypoints:** สคริปต์ Python standard-library (`python3 factory.py`, `brain.py`, `noseknows` CLI) และคำสั่ง `panyaforge brain ingest-noseknows` / `export-noseknows` ยังคงใช้งานได้ตามปกติเพื่อไม่ให้เวิร์กโฟลว์เดิมเสียหาย

</details>
