<p align="center"><img src="assets/noseknows-brain.jpg" alt="PanyaForge: สมองกลางในเครื่องสำหรับ AI ทุกตัวที่คุณใช้ (Claude, Codex, Cursor, Gemini และ Local AI)" width="100%"></p>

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

<h3 align="center">สมองกลางในเครื่องสำหรับ AI ทุกตัวที่คุณใช้ — บอกตัวเดียว จำได้ทุกค่าย ไม่หลอนข้อมูลเก่า</h3>

<p align="center">
  ไม่ใช่โมเดล AI Open-Weight ตัวใหม่ แต่คือ <strong>สมองกราฟกลาง (GraphRAG) + โรงงานปั้นความรู้/โมเดล</strong> ที่เขียนด้วย Rust ล้วน รันบนเครื่องคุณ 100% ฟรี ไม่มีรายเดือน เชื่อมต่อผ่าน <strong>MCP</strong> และ <strong>OpenAI API</strong> ได้ทุกแอป
</p>

---

## PanyaForge ช่วยแก้ปัญหาอะไร?

| ปัญหาที่เจอทุกวัน | สิ่งที่ PanyaForge ทำให้ |
| --- | --- |
| **สลับแอป AI ทีไร ต้องเล่าบริบทใหม่ตั้งแต่ต้น** | **บอกตัวเดียว จำได้ทุกค่าย** — เชื่อม Claude, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, Zed, OpenCode และ Local AI ใช้สมองก้อนเดียวกันผ่าน MCP / `/v1` API พร้อมซิงก์ข้ามเครื่องแบบ Cursor Delta Sync |
| **AI หยิบราคาเก่า กฎเก่า หรือค้นข้ามภาษาไม่เจอ** | **ไม่หลอนข้อมูลเก่า + ค้นข้ามภาษา ไทย↔อังกฤษ** — ย้อนเวลาความจำ (`as_of`), ตรวจความจำล้าสมัย (MemShift), กดซ่อม/ทำความสะอาดสมองอัตโนมัติ (Self-Healing Engine) และแยกโฟลเดอร์ลูกค้าไม่ให้ข้อมูลปนกัน |
| **ดูคลิปสอนยาวๆ แล้วอยากให้ AI ทำตามได้เลย** | **Video-to-Skill + สมอง 3D โตตามหลักฐานจริง** — โยนลิงก์ YouTube, SRT/Transcript หรือคลิปอัดหน้าจอ สกัดเป็น `SKILL.md` (ใช้ AI ที่ต่ออยู่แล้วหรือ **Paxa** ไทย+อังกฤษ) และสมอง 3D โตขึ้นตามการทดสอบจริง (`Lv.0–Lv.3`) |
| **อยากเอาความรู้ของตัวเองไป Fine-tune โมเดลส่วนตัว** | **ต่อยอดสู่ Fine-Tune & Local AI ในที่เดียว** — แปลงความจำและสกิลที่คัดกรองแล้วเป็นชุดข้อมูลเทรน 15 แบบ โหลดโมเดล HuggingFace และรันบน Mac (MLX) หรือการ์ดจอ RTX (vLLM / SGLang / TensorRT-LLM / Ollama / llama.cpp) |

<p align="center"><img src="assets/noseknows-demo.gif" alt="ตัวอย่างการใช้งานจริง: บอก Claude ครั้งเดียวเรื่องกฎงานลูกค้า Codex และ Gemini ก็จำและตอบข้อมูลล่าสุดได้ทันที" width="100%"></p>

---

## เริ่มใช้งานใน 30 วินาที (ไม่ต้องลง Rust เอง)

### 1. ติดตั้ง 1 บรรทัด

**macOS / Linux (แนะนำ — โหลดไฟล์สำเร็จรูปพร้อมตรวจ SHA-256 อัตโนมัติ):**
```bash
curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
panyaforge
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
panyaforge
```

**หรือรันผ่าน npm / npx (โหลดจาก GitHub Release พร้อมตรวจ SHA-256):**
```bash
npx github:Boom-Vitt/panyaforge
```

*(หรือโหลดไฟล์ binary พร้อม `SHA256SUMS.txt` จาก [GitHub Releases](https://github.com/Boom-Vitt/panyaforge/releases/latest) — รองรับ Mac ARM64/Intel, Linux x64/ARM64 และ Windows x64 · อัปเดตเวอร์ชันใหม่ได้ในคำสั่งเดียวด้วย `panyaforge update`)*

### 2. เปิดเว็บแล้วกดเชื่อม AI ใน 1 คลิก

พอพิมพ์ `panyaforge` ระบบจะเปิดหน้าเว็บ **`http://127.0.0.1:7860`** ให้อัตโนมัติในโหมด **Simple** ที่สะอาดตา (พร้อมเซิร์ฟเวอร์ MCP `/mcp`, OpenAI API `/v1` และสลับเข้าโหมด **Pro** เพื่อดู Live Telemetry / Model Foundry ได้ตลอดเวลา):

1. **กดปุ่ม "เชื่อม AI อัตโนมัติ (1 คลิก)"** — เชื่อม Claude Code, Claude Desktop, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, Zed และ OpenCode ให้ทันทีโดยไม่ต้องแก้ไฟล์ JSON เอง
2. **เติมความรู้เข้าสมอง** — กดดึงประวัติแชตเก่า/โฟลเดอร์โน้ต (เช่น Obsidian) หรือโยนลิงก์ YouTube / คลิปสอนเข้าการ์ด **Video-to-Skill**
3. **ใช้งานได้ทุกแอปทันที** — คุยกับ AI ตัวไหนก็ได้ ทั้งภาษาไทยและอังกฤษ มันจะดึงความจำและสกิลล่าสุดจากสมองกลางของคุณมาตอบให้โดยอัตโนมัติ

<p align="center"><img src="assets/factory-brain-web.webp" alt="หน้าเว็บ PanyaForge Studio พร้อมสมอง 3D Living Cortex" width="100%"></p>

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

## ความแม่นยำและความเร็ว (เทสต์จริงด้วย Rust ล้วน)

วัดผลด้วยชุดทดสอบแบบทำซ้ำได้บนเครื่องจริง (**51 เอกสาร · 28 เคส ไทย+อังกฤษ+โค้ด · แข่ง 8 สถาปัตยกรรม**):

| อันดับ | สถาปัตยกรรม | คะแนนรวม | ความเร็วกลาง (P50) | จุดเด่นที่วัดได้ |
| :---: | --- | :---: | :---: | --- |
| **#1** | **PanyaForge v5 (Full-Stack)** | **`0.894`** | **`83 ms`** | Recall@5 `0.920` · แม่นยำข้ามเวลา `1.000` · แก้ทับข้อมูลเก่า `1.000` · Faithfulness `0.973` |
| #2 | HippoRAG v2 (ICML'25) | `0.790` | `10 ms` | PanyaForge ชนะ **`+0.103`** โดยเฉพาะเคสแก้ข้อมูลใหม่ทับเก่าและข้อมูลตามเวลา |
| #3 | GraphRAG มาตรฐาน | `0.652` | — | PanyaForge ชนะ **`+0.244`** |
| #4 | Dense Vector RAG ทั่วไป | `0.594` | — | PanyaForge ชนะ **`+0.302`** |

<details>
<summary>ดูตารางผลทดสอบครบทั้ง 8 สถาปัตยกรรม และคำสั่งรันเทสต์ซ้ำเอง</summary>

```bash
panyaforge bridge benchmark --action run --markdown
```

| Rank | Architecture | Overall | Gain |
| :---: | --- | :---: | :---: |
| 1 | **PanyaForge v5 Full-Stack** | **`0.894`** | — |
| 2 | HippoRAG v2 (ICML'25) | `0.790` | `+0.103` |
| 3 | HippoRAG v3 (Predicted) | `0.790` | `+0.103` |
| 4 | HippoRAG v1 PPR | `0.705` | `+0.191` |
| 5 | Naive Hybrid RRF | `0.669` | `+0.227` |
| 6 | BM25 Plain | `0.663` | `+0.233` |
| 7 | GraphRAG Standard | `0.652` | `+0.244` |
| 8 | Dense Vector | `0.594` | `+0.302` |

</details>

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

- **ข้อมูลอยู่บนเครื่อง 100%:** ไม่ต้องสมัครบัญชี ไม่มี telemetry ไม่ส่งข้อมูลขึ้นคลาวด์โดยไม่สั่ง (`--yes`)
- **ลบความลับอัตโนมัติ:** กรอง API Key, Token, JWT, Private Key และ PII ก่อนบันทึก ซิงก์ หรือส่งออก พร้อมสแกนความจำรั่วไหลแบบลูกโซ่ (MemLeak)
- **ปลอดภัยระดับ Production (Fail-Closed):** ผูกเซิร์ฟเวอร์เฉพาะ `127.0.0.1` เป็นค่าเริ่มต้น, มี DNS rebinding `Host` guard, Origin/CSRF check, SSRF guard, ตรวจ `SHA256SUMS.txt` + กัน tar-slip/zip-slip/symlink ทุกจุดที่โหลดไบนารี (`install.sh`, `install.ps1`, `panyaforge_mcp.sh`, `panyaforge update`) และรองรับ Scoped Guest Token แยกสิทธิ์ ReadOnly / ReadWrite แบบ fail-closed เมื่อรันบน VPS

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

**License:** [MIT](LICENSE) · สร้างโดย [BoomBigNose](https://github.com/Boom-Vitt)
