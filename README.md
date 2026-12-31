<p align="center"><img src="assets/noseknows-brain.jpg" alt="PanyaForge: ระบบความจำกลางในเครื่องสำหรับเครื่องมือ AI ทุกตัว (Claude, Codex, Cursor, Gemini และ Local AI)" width="100%"></p>

<h1 align="center">PanyaForge · ปัญญาฟอร์จ</h1>

<p align="center">
  <strong>ไทย</strong> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <a href="https://github.com/Boom-Vitt/panyaforge/actions/workflows/test.yml"><img src="https://github.com/Boom-Vitt/panyaforge/actions/workflows/test.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Boom-Vitt/panyaforge/releases/latest"><img src="https://img.shields.io/github/v/release/Boom-Vitt/panyaforge?color=orange" alt="Release"></a>
  <img src="https://img.shields.io/badge/core-Pure%20Rust-f97316" alt="Pure Rust">
  <img src="https://img.shields.io/badge/os-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey" alt="OS">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"></a>
</p>

<h3 align="center">ระบบความจำกลางบนเครื่องสำหรับเครื่องมือ AI ทุกตัวที่คุณใช้งาน — บันทึกครั้งเดียว แบ่งปันบริบทได้ทุกไคลเอนต์ พร้อมตรวจสอบความถูกต้องตามช่วงเวลา</h3>

<p align="center">
  <strong>PanyaForge</strong> ไม่ใช่โมเดล LLM ตัวใหม่ แต่คือ <strong>ระบบคลังความรู้กราฟกลาง (GraphRAG Second Brain) และชุดเครื่องมือสร้างโมเดล (Model Foundry)</strong> แบบโอเพนซอร์สที่พัฒนาด้วย Rust ล้วน ทำงานบนเครื่องของคุณโดยตรง เชื่อมต่อกับแอปพลิเคชัน AI ได้ผ่าน <strong>MCP</strong> และ <strong>OpenAI-Compatible API</strong>
</p>

---

## PanyaForge ช่วยแก้ปัญหาอะไร

| ปัญหาที่พบในการทำงานจริง | แนวทางแก้ปัญหาของ PanyaForge |
| --- | --- |
| **เปลี่ยนเครื่องมือ AI แล้วต้องอธิบายบริบทซ้ำตั้งแต่ต้น** | **คลังความจำกลางที่ใช้ร่วมกันทุกไคลเอนต์** — เชื่อมต่อ Claude, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, Zed, OpenCode และ Local AI เข้ากับฐานความรู้ชุดเดียวกันผ่าน MCP หรือ `/v1` API พร้อมซิงก์ข้ามเครื่องแบบ Cursor Delta Sync |
| **AI อ้างอิงข้อมูลล้าสมัย หรือค้นหาโน้ตข้ามภาษาไม่พบ** | **ระบบความจำที่คำนึงถึงช่วงเวลาและค้นข้ามภาษา ไทย↔อังกฤษ** — รองรับการย้อนดูสถานะข้อมูล ณ เวลาใดก็ได้ (`as_of`), ตรวจจับและซ่อมแซมความจำล้าสมัย (MemShift), ระบบตรวจสุขภาพและบำรุงรักษาความจำอัตโนมัติ (Self-Healing Engine) และแยกขอบเขตข้อมูล (scope) ตามโปรเจกต์หรือลูกค้าอย่างชัดเจน |
| **ขั้นตอนการทำงานในวิดีโอหรือบทเรียนยาวๆ นำมาใช้ซ้ำได้ยาก** | **Video-to-Skill และสมอง 3 มิติที่เติบโตตามหลักฐานการใช้งาน** — นำเข้าลิงก์ YouTube (ต้องยืนยัน `--yes` เมื่อดึงข้อมูลภายนอก), ไฟล์ SRT/Transcript หรือบันทึกหน้าจอ เพื่อสกัดเป็นคู่มือ `SKILL.md` (ผ่าน AI ที่เชื่อมต่ออยู่หรือโมเดล **Paxa** รองรับไทย+อังกฤษ) พร้อมระดับความน่าเชื่อถือตามผลการทดสอบจริง (`Lv.0–Lv.3`) |
| **ความรู้ที่คัดกรองแล้วไม่ได้ถูกนำไปต่อยอดสร้างโมเดลเฉพาะทาง** | **Model Foundry สำหรับ Fine-Tuning และ Local Serving ในตัว** — แปลงความจำและสกิลที่ตรวจสอบแล้วเป็นชุดข้อมูลเทรน 15 รูปแบบ ดาวน์โหลดโมเดลจาก HuggingFace และเตรียมการรันบน Apple Silicon (MLX) หรือ NVIDIA GPU (vLLM / SGLang / TensorRT-LLM / Ollama / llama.cpp) |

<p align="center"><img src="assets/noseknows-demo.gif" alt="ตัวอย่างการใช้งานจริง: บันทึกกฎการทำงานผ่าน Claude ครั้งเดียว จากนั้น Codex และ Gemini สามารถเรียกคืนข้อมูลล่าสุดร่วมกันได้ทันที" width="100%"></p>

---

## เริ่มต้นใช้งานอย่างรวดเร็ว (ไม่ต้องติดตั้ง Rust)

### 1. ติดตั้งด้วยคำสั่งเดียว

**macOS / Linux (แนะนำ — ดาวน์โหลดไบนารีสำเร็จรูปพร้อมตรวจสอบ SHA-256 อัตโนมัติ):**
```bash
curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
panyaforge
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
panyaforge
```

**หรือรันผ่าน npm / npx (ดาวน์โหลดไบนารีจาก GitHub Release พร้อมตรวจสอบ SHA-256):**
```bash
npx github:Boom-Vitt/panyaforge
```

*(หรือดาวน์โหลดไฟล์ไบนารีพร้อม `SHA256SUMS.txt` ได้โดยตรงจาก [GitHub Releases](https://github.com/Boom-Vitt/panyaforge/releases/latest) — รองรับ macOS ARM64/Intel, Linux x64/ARM64 และ Windows x64 · อัปเดตเวอร์ชันใหม่ได้ด้วยคำสั่ง `panyaforge update`)*

### 2. เปิดเว็บอินเทอร์เฟซและเชื่อมต่อ AI ในคลิกเดียว

เมื่อรันคำสั่ง `panyaforge` ระบบจะเปิดหน้าเว็บ **`http://127.0.0.1:7860`** ในโหมด **Simple** ที่ใช้งานง่าย (พร้อมเซิร์ฟเวอร์ MCP `/mcp`, OpenAI-Compatible API `/v1` และสามารถสลับเข้าโหมด **Pro** เพื่อดู Live Telemetry และ Model Foundry ได้ทุกเมื่อ):

1. **เลือก "เชื่อม AI อัตโนมัติ (1 คลิก)"** — เชื่อมต่อ Claude Code, Claude Desktop, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, Zed และ OpenCode โดยอัตโนมัติโดยไม่ต้องแก้ไขไฟล์ JSON ด้วยตนเอง
2. **นำเข้าความรู้เข้าสู่คลังความจำ** — ดึงประวัติบทสนทนาหรือโฟลเดอร์โน้ตในเครื่อง (เช่น Obsidian) หรือนำเข้าลิงก์ YouTube / ไฟล์บทถอดความเข้าสู่การ์ด **Video-to-Skill**
3. **ใช้งานร่วมกันได้ทุกไคลเอนต์ทันที** — สนทนากับเครื่องมือ AI ที่เชื่อมต่อไว้ได้ทั้งภาษาไทยและภาษาอังกฤษ โดยระบบจะดึงความจำและสกิลล่าสุดจากคลังกลางมาประกอบบริบทให้อัตโนมัติ

<p align="center"><img src="assets/factory-brain-web.webp" alt="หน้าเว็บ PanyaForge Studio พร้อมการแสดงผลกราฟความจำ 3 มิติ Living Cortex" width="100%"></p>

---

<!-- AUTO:WHATS_NEW:START -->
## ล่าสุดใน `v0.6.1`: Cloud Delta Sync, ข้ามภาษา EN↔TH, Self-Healing & Live Telemetry

- **ใหม่ใน `v0.6.1` (Performance & Docs Automation):** เร่งความเร็ว 8-Architecture Benchmark ขึ้น **3.58x** ด้วยการประเมินเคสแบบขนานผ่าน `rayon` (คงคะแนนและ SHA-256 fingerprint เหมือนเดิม 100%), เพิ่มระบบซิงก์ `README.md` / `README.en.md` จากซอร์สโค้ดอัตโนมัติ (`scripts/sync_readme.py` + GitHub Actions), และปรับ Rust CI แบบ lean (`[profile.ci-test]` + `lld` + PR path scoping) ลดเวลารัน CI ลงกว่า 2 เท่า
- **Cloud & Multi-Machine Second Brain (Cursor Delta Sync + Auto-Bootstrap):** ซิงก์ความจำข้ามเครื่องแบบ incremental cursor (`POST /api/brain/sync/delta` และ MCP `panyaforge_sync_bundle`) พร้อมตรวจ SHA-256, ลบความลับอัตโนมัติ, เก็บแชต Antigravity/Jetski (`src/collect/mod.rs`) และสคริปต์ `scripts/panyaforge_mcp.sh` ที่โหลดไบนารีพร้อมตรวจ `SHA256SUMS.txt` แบบ fail-closed
- **ค้นข้ามภาษา ไทย↔อังกฤษ (147 กลุ่มแนวคิด) + ย้อนเวลาความจำ (`as_of`):** ถามภาษาไทยเจอโน้ตภาษาอังกฤษ (และกลับกัน) ด้วยสะพานแนวคิด `xl:<concept>` ใน Rust ล้วนระดับ sub-millisecond รองรับ auto-discover embedding ในเครื่อง (Ollama / LM Studio / vLLM) และย้อนดูความจริง ณ เวลาใดก็ได้ผ่าน `valid_from` / `valid_until` / `as_of`
- **Autonomous Brain Health & Self-Healing Engine (Zero-LLM):** คำนวณคะแนนสุขภาพสมอง `0–100` (เกรด `A–F`), ตรวจความจำล้าสมัย (MemShift Repair Briefs), จับความขัดแย้ง EN+TH, บีบอัดความจำซ้ำโดยปกป้องกฎหลัก/ความจำที่ปักหมุด/การ์ด `Falsified`, ล้าง TTL หมดอายุ และมี `dry_run=true` ที่ไม่เขียนดิสก์เลยเป็นค่าเริ่มต้น (`POST /api/brain/heal`)
- **หน้าเว็บ Studio Simple/Pro + แผง Live Telemetry & 1-Click Self-Updater:** โหมด Simple สะอาดตา 3 ปุ่มหลัก สลับเข้าโหมด Pro เพื่อดู Health Score, KV-cache hit ratio, คิวซ่อมความจำ MemShift แบบคลิกเดียว และปุ่มอัปเดตอัตโนมัติจาก GitHub Release (`panyaforge update`) รองรับ 2 ภาษาเต็มรูปแบบ (838/838 คีย์)

<details>
<summary>ดูฟีเจอร์เด่นจากรุ่นก่อนหน้า (<code>v0.5.0</code> Anti-Rot / KV-Cache / Self-Updater และ <code>v0.3.0</code> Video-to-Skill 3D Brain)</summary>

### ใน `v0.5.0` (+ แกน `v0.4` KV-Cache & Concept Lineage)
- **MemShift Stale Detection & Typed Repair:** ตรวจความจำที่อ้างอิงกฎ/ข้อมูลเก่าแบบ read-only และสั่งซ่อมแบบระบุสาเหตุชัดเจน
- **FlexA-Mem Timeline-of-Notes + In-Place Raw Expansion:** ย่อบริบทเป็นไทม์ไลน์ประหยัด token และขยายเฉพาะโน้ตที่อนุญาตใน scope
- **LongMemEval Abstention Gate + EN/TH Calendar Anchoring:** งดเดามั่วเมื่อหลักฐานไม่พอ (`[ABSTAIN_GUARD]`) และแปลงคำบอกเวลาสัมพัทธ์ไทย/อังกฤษเป็นวันที่ ISO โดยไม่แก้ข้อความต้นฉบับ
- **MemLeak Selective Forgetting & SeCom Bilingual TextTiling:** กวาดล้างความจำที่รั่วไหลผ่านความสัมพันธ์ลูกโซ่ และตัดแบ่งบทสนทนาหลายหัวข้อแบบอัตโนมัติ
- **KV-Cache-Stable Context Packer (`panyaforge-kvcache`) + Concept Lineage + 1-Click Self-Updater:** คง prefix นิ่งเพื่อประหยัด KV-cache, บันทึกทางตัน `Falsified` ไม่ให้ AI เดินซ้ำรอยเดิม, และอัปเดตไบนารีผ่าน `panyaforge update`

### ใน `v0.3.0`: Video-to-Skill + สมอง 3D โตตามเลเวลจริง
- **แปลงวิดีโอเป็น `SKILL.md` ได้เลย:** รองรับ YouTube captions (`--yes`), SRT/WebVTT, transcript หรือคัดเฟรมผ่านเบราว์เซอร์โดยไม่เขียนไฟล์ภาพดิบลงดิสก์ เลือกใช้ AI ที่ต่ออยู่แล้วหรือ **Paxa** (`bridges/paxa_bridge.py`)
- **สมอง 3D Living Cortex (`Lv.0–Lv.3`):** กักกันคำสั่งอันตรายใน `Lv.0`, ร่างจากคลิปนอก `Lv.1` (`0.6x`), SOP ที่เชื่อถือได้ `Lv.2` (`1.0x`), และใช้งานจริงผ่านแล้ว `Lv.3` ด้วยปุ่ม `✓ Worked` / `✗ Outdated`

</details>
<!-- AUTO:WHATS_NEW:END -->

---

## ผลประเมินภายใน (Pure-Rust Reference & Ablation Benchmark · `v0.6.1`)

ชุดทดสอบนี้เป็น **ชุดประเมินเชิงอ้างอิงและแยกส่วนประกอบ (reference/ablation harness) แบบกำหนดผลได้แน่นอนที่พัฒนาด้วย Rust ล้วนภายในรีโพซิทอรีนี้** บนชุดข้อมูลสังเคราะห์สองภาษา (**51 เอกสาร** ประกอบด้วยภาษาอังกฤษ ภาษาไทย และโค้ด Rust · **28 กรณีทดสอบ** ครอบคลุม **7 หมวดหมู่** หมวดละ 4 กรณี · `Top-K = 5` · ไม่มีการเรียก LLM ภายนอก) สถาปัตยกรรมคู่เทียบทั้งหมดเป็นการอิมพลีเมนต์เชิงอ้างอิง/ablation ภายในรีโพซิทอรีนี้ ไม่ใช่โค้ดต้นฉบับของงานวิจัยภายนอกหรือชุดทดสอบมาตรฐานสาธารณะ

- **คำสั่งสำหรับทำซ้ำผลทดสอบ:** `panyaforge bridge benchmark --action run --markdown`
- **Deterministic SHA-256 Fingerprint (`v0.6.1`):** `1314a22e9b8803198ae873fcfd9b6bc97ea867506939b937679f88108715a96b`

| อันดับ | สถาปัตยกรรม (Internal Ref. / Ablation) | คะแนนรวม (3 / 4 ตำแหน่ง) | ส่วนต่าง (v5 − คู่เทียบ) | รายละเอียดสำคัญ |
| :---: | --- | :---: | :---: | --- |
| **#1** | **PanyaForge v5 Full-Stack** | **`0.895`** (`0.8951`) | — | Recall@5 `0.920` · Temporal `1.000` · Continual Conflict Revision `1.000` · Faithfulness `0.973` |
| #2 | HippoRAG v2 (ICML'25 ref.) | `0.790` (`0.7904`) | `+0.105` | คู่เทียบอ้างอิงภายใน |
| #3 | HippoRAG v3 (Predicted ablation) | `0.790` (`0.7904`) | `+0.105` | รุ่น ablation ภายใน |
| #4 | HippoRAG v1 PPR | `0.705` (`0.7049`) | `+0.190` | คะแนนสูงในหมวด `associative_synonym_multihop` (`1.000`) |
| #5 | Naive Hybrid RRF | `0.664` (`0.6639`) | `+0.231` | ผสาน BM25 + Vector แบบพื้นฐาน |
| #6 | BM25 Plain | `0.642` (`0.6416`) | `+0.254` | ค้นคำหลักแบบขั้นตอนเดียว |
| #7 | GraphRAG Standard | `0.626` (`0.6258`) | `+0.269` | กราฟมาตรฐานภายใน |
| #8 | Dense Vector | `0.594` (`0.5942`) | `+0.301` | เวกเตอร์แบบขั้นตอนเดียว |

**ข้อแลกเปลี่ยนและข้อจำกัดที่ควรพิจารณา:**
- **ความหน่วงต่อคำถาม (Latency) ขึ้นอยู่กับฮาร์ดแวร์และซีพียู:** การค้นคืนแบบเต็มระบบหลายขั้นตอนใช้เวลามากกว่าคู่เทียบแบบขั้นตอนเดียว ตัวอย่างบนเครื่อง Linux VPS ขนาด 4 vCPU ค่า P50 ของ PanyaForge v5 Full-Stack อยู่ที่ประมาณ `190–208 ms` เทียบกับประมาณ `24–32 ms` สำหรับ HippoRAG v2 (ref.) และประมาณ `3–9 ms` สำหรับ BM25 Plain / Dense Vector สามารถรันคำสั่งด้านบนเพื่อตรวจสอบคะแนนที่ตรงกันทุกบิตและวัดความหน่วงจริงบนเครื่องของคุณได้
- **ข้อแลกเปลี่ยนด้านตัวชี้วัดและขอบเขตชุดทดสอบ:** สถาปัตยกรรมพื้นฐานที่เรียบง่ายกว่าทำคะแนนได้สูงกว่าในตัวชี้วัด MRR (`0.929` เทียบกับ `0.911`) และในหมวด `associative_synonym_multihop` (HippoRAG v1 PPR ได้ `1.000` เทียบกับ `0.500`) ขณะที่บางหมวดในชุดทดสอบนี้ออกแบบมาเพื่อประเมินความสามารถเฉพาะของ PanyaForge v5 เช่น การอ้างอิงตามช่วงเวลา การแก้ทับข้อมูลขัดแย้ง และผลกระทบระดับโค้ด

---

## คำสั่ง CLI ที่ใช้บ่อย

<!-- AUTO:CLI_COMMANDS:START -->
```bash
panyaforge                               # เปิดหน้าเว็บ Studio + MCP (/mcp) + OpenAI API (/v1)
panyaforge install --all-clients         # เชื่อม MCP เข้าแอป AI ทุกตัวในเครื่อง
panyaforge collect                       # เก็บประวัติแชตจาก Claude / Codex / Cursor / Gemini / Antigravity เข้าสมอง
panyaforge search "docker compose"       # ค้นหาข้ามแชต โน้ต และโค้ด
panyaforge rag query "ราคาล่าสุด" --mode hybrid   # ค้นแบบ Hybrid + GraphRAG + EN↔TH
panyaforge doctor                        # ตรวจสุขภาพระบบและสถานะการเชื่อมต่อทั้งหมด
panyaforge update --check                # เช็กและอัปเดตเป็น GitHub Release ล่าสุด (ตรวจ SHA-256)
```

<details>
<summary>ดูคำสั่ง CLI ทั้งหมด 26 คำสั่ง (ดึงจาก <code>src/main.rs</code> อัตโนมัติ)</summary>

| คำสั่ง | หน้าที่ |
| --- | --- |
| `panyaforge collect` | Collect local AI coding agent transcripts into the store and refresh dashboard |
| `panyaforge import` | Import ChatGPT, Claude.ai, ShareGPT, ChatML, Alpaca, or JSONL exports |
| `panyaforge ocr` | Index image + ground-truth text manifests for Vision OCR fine-tuning |
| `panyaforge asr` | Index audio + transcript datasets for Speech ASR fine-tuning |
| `panyaforge preprocess` | Clean, normalize, redact, deduplicate, and split conversation pairs |
| `panyaforge postprocess` | Validate, repair, and deduplicate an exported JSONL training dataset |
| `panyaforge eval` | Evaluate Base vs Tuned model outputs from a JSON samples file |
| `panyaforge model-card` | Generate a HuggingFace-compatible bilingual Model Card (README.md) |
| `panyaforge export` | Export training datasets, backend configs, and launch scripts |
| `panyaforge finetune` | Launch and stream a local fine-tuning job |
| `panyaforge deploy` | Generate multi-platform quantization, serving, and Docker deployment plans |
| `panyaforge serve-model` | Start a local OpenAI-compatible model server via the serve bridge |
| `panyaforge hf` | Browse, search, inspect, and download HuggingFace Hub models |
| `panyaforge search` | Full-text search across collected conversation sessions |
| `panyaforge serve` | Launch the interactive PanyaForge local web UI and HTTP/SSE API server |
| `panyaforge show` | Rebuild the static HTML dashboard and print its path |
| `panyaforge brain` | Living AI Second Brain memory vault, evolving skills & multi-source knowledge ingestion |
| `panyaforge rag` | Pure-Rust Hybrid RAG indexing & BM25 + Vector + RRF + MMR retrieval |
| `panyaforge graph` | Pure-Rust Knowledge Graph & GraphRAG (Local, Global, Hybrid/DRIFT, Paths, Communities) |
| `panyaforge bridge` | Distill PanyaForge Brain & GraphRAG knowledge into Fine-Tuning datasets, RAGAS eval & benchmarks |
| `panyaforge corpus` | Inspect PanyaForge Thai/multilingual corpus catalog, zero-taint License Gate, and OCR tools |
| `panyaforge mcp-config` | Print copy-paste MCP connection snippets for 12 AI clients (Claude, Codex, Cursor, Windsurf, Antigravity, etc.) |
| `panyaforge mcp` | Run PanyaForge as a JSON-RPC stdio MCP server |
| `panyaforge install` | Connect PanyaForge MCP server to local AI clients (Claude Code, Codex, Gemini CLI, Claude Desktop) |
| `panyaforge doctor` | Inspect store paths, hardware, Python environments, backends, models, MCP clients, and dataset profile |
| `panyaforge update` | Check for or install the latest PanyaForge GitHub Release (SHA-256 verified) |

</details>
<!-- AUTO:CLI_COMMANDS:END -->

---

## ความเป็นส่วนตัวและความปลอดภัย

- **ทำงานแบบ Local-First เป็นค่าเริ่มต้น:** ข้อมูลทั้งหมดจัดเก็บบนดิสก์ของคุณเอง ไม่ต้องสมัครบัญชี ไม่มี telemetry และการเชื่อมต่อเครือข่ายภายนอกต้องเกิดจากการเรียกใช้งานหรือการยืนยันโดยชัดแจ้ง (เช่น การระบุ `--yes` หรือการตั้งค่า endpoint ภายนอก/การซิงก์ด้วยตนเอง)
- **ปกปิดความลับอัตโนมัติ (Best-Effort Redaction):** ระบบตรวจจับและแทนที่รูปแบบความลับที่พบบ่อย (API Key, Token, JWT, Private Key และข้อมูลส่วนบุคคลบางประเภท) ด้วย `[REDACTED]` ก่อนจัดเก็บ ซิงก์ หรือส่งออก พร้อมสแกนการรั่วไหลข้ามความสัมพันธ์ด้วย MemLeak และรองรับการลบข้อมูลลึกถึงกราฟและน้ำหนักความจำด้วย `brain exclude`
- **มาตรการความปลอดภัยแบบ Fail-Closed:** ผูกเซิร์ฟเวอร์เฉพาะ `127.0.0.1` เป็นค่าเริ่มต้น (การเปิดรับการเชื่อมต่อจากภายนอกต้องกำหนดทั้ง `PANYAFORGE_TOKEN` และ `PANYAFORGE_ALLOW_REMOTE_BIND=1`), มีการตรวจสอบ `Host` ป้องกัน DNS rebinding, Origin/CSRF check, SSRF guard, ป้องกัน symlink escape และ path traversal, ตรวจสอบ `SHA256SUMS.txt` พร้อมกัน tar-slip/zip-slip/symlink ในทุกช่องทางติดตั้งและอัปเดต (`install.sh`, `install.ps1`, `panyaforge_mcp.sh`, `panyaforge update`), และรองรับ Scoped Guest Token แยกสิทธิ์ `ReadOnly` (ไม่เขียนดิสก์เลย) / `ReadWrite` สำหรับการใช้งานบน VPS
- **ข้อจำกัดที่ควรทราบ (ดูรายละเอียดเพิ่มเติมใน [SECURITY.md](SECURITY.md)):**
  - การแทนที่ความลับด้วย `[REDACTED]` เป็นการกรองตามรูปแบบที่พบบ่อยแบบ best-effort เท่านั้น ไม่สามารถรับประกันว่าจะตรวจจับความลับทุกรูปแบบได้ ผู้ใช้ควรตรวจสอบเนื้อหาที่ละเอียดอ่อนก่อนจัดเก็บหรือส่งออกเสมอ
  - ระบบขอบเขตข้อมูล (scopes) ในเครื่องช่วยควบคุมการเข้าถึงระหว่างไคลเอนต์และ guest token แต่ไม่ได้ป้องกันการเข้าถึงจากโปรแกรมหรือโปรเซสอื่นที่ทำงานภายใต้บัญชีผู้ใช้ระบบปฏิบัติการ (OS user account) เดียวกันบนเครื่องของคุณ
  - เมื่อเปิดใช้งานผ่านเครือข่าย (เช่น `mcp --http` หรือบน VPS) ควรใช้งานผ่าน HTTPS ร่วมกับ token แบบสุ่มที่มีความยาวเหมาะสม และเปลี่ยน token ทันทีหากสงสัยว่ารั่วไหล

---

<!-- AUTO:TECH_SPECS:START -->
<details>
<summary>สำหรับสาย Dev &amp; รายละเอียดเชิงลึก (<code>v0.6.1</code> · 62 MCP Tools · 12 OpenAI Models · 15 Fine-Tuning · 9 Serving Engines · คู่มือ 16 บท)</summary>

### สถานะโค้ดล่าสุด (อัปเดตอัตโนมัติจากซอร์สโค้ด)

| มิติ | ค่าจริงจากโค้ดล่าสุด |
| --- | --- |
| **เวอร์ชันปัจจุบัน** | `v0.6.1` (`Cargo.toml` & `package.json`, ใช้ 22 Rust runtime crates) |
| **MCP Surface** | **62 Tools** (12 core + 50 brain) · **31 Static Resources** (+5 URI Templates) · **19 Prompts** |
| **OpenAI-Compatible Proxy** | **12 Virtual Models** (`panyaforge-brain`, `panyaforge-rag`, `panyaforge-graphrag`, `panyaforge-graph-local`, `panyaforge-graph-global`, `panyaforge-agentic`, `panyaforge-raptor`, `panyaforge-architect`, `panyaforge-budget`, `panyaforge-hippo`, `panyaforge-prospective`, `panyaforge-kvcache`) + `panyaforge-local-hash-256` |
| **AI Clients ที่รองรับ** | **9 แอปแบบ 1-Click Auto-Connect** (Claude Code, Claude Desktop, Codex, Gemini CLI, Cursor, Windsurf, Antigravity, Zed, OpenCode) · **12 แอปผ่าน `mcp-config`** |
| **CLI & HTTP API** | **26 CLI Subcommands** · **172 HTTP/SSE/MCP Routes** |
| **Cross-Lingual & Web Studio** | **147 กลุ่มแนวคิด EN↔TH** (`xl:<concept>`) · **9 Web Studio JS Modules** · **838/838 คีย์แปล TH↔EN** |
| **Model Foundry** | **15 Fine-Tuning Paradigms** (LoRA, QLoRA, DoRA, Full · 9 Backends: MLX, TRL, Unsloth, LLaMA-Factory, Axolotl, torchtune, veRL, DeepSpeed, MS-Swift) · **9 Serving Engines** (vLLM, SGLang, TensorRT-LLM, MLX, llama.cpp, Ollama, ExLlamaV2, ONNX GenAI, OpenVINO) |
| **ชุดทดสอบอัตโนมัติ** | **43 Rust Integration Suites** (`tests/*.rs`) + Python/Node Security & Compat Suites |

### ภาพรวมสถาปัตยกรรมเชิงลึกในไบนารี Rust ตัวเดียว
- **Second Brain & Neuro-Hippocampal GraphRAG:** Bipartite Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Bi-Temporal `valid_from`/`valid_until`/`as_of` Time-Travel, Hebbian Plasticity (LTP/LTD + Ebbinghaus decay), Wave-2 Inhibitory PPR, Prospective Prefetch, Deterministic Citation Verifier, AST Code Impact
- **v0.4–v0.6 Anti-Rot, Cross-Lingual & Self-Healing:** KV-Cache-Stable Stratified Packer (`panyaforge-kvcache`), Surprise-Gated Memory & Concept Lineage (`Falsified` dead-ends), MemShift Stale Repair, FlexA-Mem Timeline/Expansion, LongMemEval Calibrated Abstention + EN/TH Calendar Anchoring, MemLeak Correlation Forgetting, SeCom Bilingual TextTiling, Cursor Delta Sync, 147 EN↔TH Concept Groups, และ Zero-LLM Autonomous Self-Healing Engine
- **Model Foundry:** สังเคราะห์ชุดข้อมูล 6 แทร็กจากความจำจริง, RAGAS Eval, โหลดโมเดล HuggingFace พร้อม SHA-256 resume, และ thin Python bridges (`bridges/`)

### คู่มือเจาะลึกทั้งหมด (16 บท)
- [Beyond-Paper Architecture](docs/BEYOND_PAPER_ARCHITECTURE.md)
- [Second Brain & Universal MCP Hub](docs/SECOND_BRAIN_MCP.md)
- [Hybrid RAG & Knowledge Graph (GraphRAG)](docs/HYBRID_RAG_AND_GRAPHRAG.md)
- [VPS Deployment & Scoped Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md)
- [Brain-to-Fine-Tune Bridge, RAGAS Eval & OpenAI Proxy](docs/BRAIN_TO_FINETUNE_BRIDGE.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [MCP & Zero-Data-Loss Migration](docs/MCP_AND_MIGRATION.md)
- [Pre/Post-Processing & Eval Lab](docs/PRE_POST_PROCESSING.md)
- [Fine-Tuning Guide](docs/FINETUNING_GUIDE.md)
- [Multi-Platform Serving Guide](docs/MULTI_PLATFORM_SERVING.md)
- [HuggingFace Hub Guide](docs/HUGGINGFACE_HUB.md)
- **คู่มือภาษาไทยฉบับกระชับ:** [คู่มือสมอง AI (Second Brain)](docs/brain.md) · [คู่มือเชื่อมต่อ AI Agents](docs/agents.md) · [คู่มือเก็บ ค้น และส่งออกบทสนทนา](docs/conversations.md) · [คู่มือเก็บ Corpus และ License Gate](docs/corpus.md) · [คู่มือตั้งสมองบน VPS](docs/vps.md)

### การทดสอบ & ซิงก์ README อัตโนมัติ
```bash
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
python3 tests/test_panyaforge_compat.py
python3 scripts/sync_readme.py --check   # ตรวจว่า README ตรงกับโค้ดล่าสุด
```

### Backward Compatibility (สำหรับผู้ใช้รุ่นเก่า)
PanyaForge รักษาความเข้ากันได้ย้อนหลัง 100% กับโฟลเดอร์ `~/.data-factory` / `~/.noseknows`, ตัวแปร `DATA_FACTORY_HOME` / `NOSEKNOWS_HOME`, ชื่อเครื่องมือ `factory_*` เดิม และสคริปต์ Python (`factory.py`, `brain.py`, `noseknows`) โดยอัตโนมัติ

</details>
<!-- AUTO:TECH_SPECS:END -->

---

**License:** [MIT](LICENSE) · พัฒนาโดย [BoomBigNose](https://github.com/Boom-Vitt)
