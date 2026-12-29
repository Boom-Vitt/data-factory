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
| **สลับแอป AI ทีไร ต้องเล่าบริบทใหม่ตั้งแต่ต้น** | **บอกตัวเดียว จำได้ทุกค่าย** — เชื่อม Claude, Cursor, Codex, Gemini CLI, Windsurf, Antigravity และ Local AI ใช้สมองก้อนเดียวกันผ่าน MCP / API |
| **AI หยิบราคาเก่า กฎเก่า หรือโค้ดเก่ามาตอบมั่ว** | **ไม่หลอนข้อมูลเก่า** — อัปเดตความจำตามเวลาจริง แก้กฎหรือราคาใหม่เมื่อไหร่ ระบบทับของเก่าทันที พร้อมแยกโฟลเดอร์ลูกค้าไม่ให้ข้อมูลปนกัน |
| **ดูคลิปสอนยาวๆ แล้วอยากให้ AI ทำตามได้เลย** | **Video-to-Skill (`v0.3.0`)** — โยนลิงก์ YouTube, SRT/Transcript หรือคลิปอัดหน้าจอ สกัดเป็น `SKILL.md` (ใช้ **Paxa** ไทย+อังกฤษ หรือใช้ AI ที่คุณต่ออยู่แล้ว) และสมอง 3D โตขึ้นตามระดับการทดสอบจริง (`Lv.0–Lv.3`) |
| **อยากเอาความรู้ของตัวเองไป Fine-tune โมเดลส่วนตัว** | **ต่อยอดสู่ Fine-Tune & Local AI ในที่เดียว** — แปลงความจำและสกิลที่คัดกรองแล้วเป็นชุดข้อมูลเทรน โหลดโมเดล HuggingFace และรันบน Mac (MLX) หรือการ์ดจอ RTX (vLLM / SGLang / TensorRT-LLM / Ollama) |

<p align="center"><img src="assets/noseknows-demo.gif" alt="ตัวอย่างการใช้งานจริง: บอก Claude ครั้งเดียวเรื่องกฎงานลูกค้า Codex และ Gemini ก็จำและตอบข้อมูลล่าสุดได้ทันที" width="100%"></p>

---

## เริ่มใช้งานใน 30 วินาที (ไม่ต้องลง Rust เอง)

### 1. ติดตั้ง 1 บรรทัด

**macOS / Linux (แนะนำ — โหลดไฟล์สำเร็จรูปพร้อมใช้ทันที):**
```bash
curl -fsSL https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.sh | sh
panyaforge
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/Boom-Vitt/panyaforge/main/install.ps1 | iex
panyaforge
```

*(หรือโหลดไฟล์ binary เองจาก [GitHub Releases](https://github.com/Boom-Vitt/panyaforge/releases/latest) — รองรับ Mac ARM64/Intel, Linux x64/ARM64 และ Windows x64)*

### 2. เปิดเว็บแล้วกดเชื่อม AI ใน 1 คลิก

พอพิมพ์ `panyaforge` ระบบจะเปิดหน้าเว็บ **`http://127.0.0.1:7860`** ให้อัตโนมัติ (พร้อมเซิร์ฟเวอร์ MCP `/mcp` และ OpenAI API `/v1` ในตัว):

1. **กดปุ่ม "เชื่อม AI อัตโนมัติ (1 คลิก)"** — เชื่อม Claude Code, Claude Desktop, Cursor, Codex, Gemini CLI, Windsurf, Antigravity, Zed และ OpenCode ให้ทันทีโดยไม่ต้องแก้ไฟล์ JSON เอง
2. **เติมความรู้เข้าสมอง** — กดดึงประวัติแชตเก่า/โฟลเดอร์โน้ต (เช่น Obsidian) หรือโยนลิงก์ YouTube / คลิปสอนเข้าการ์ด **Video-to-Skill**
3. **ใช้งานได้ทุกแอปทันที** — คุยกับ AI ตัวไหนก็ได้ มันจะดึงความจำและสกิลจากสมองกลางของคุณมาตอบให้โดยอัตโนมัติ

<p align="center"><img src="assets/factory-brain-web.webp" alt="หน้าเว็บ PanyaForge Studio พร้อมสมอง 3D Living Cortex" width="100%"></p>

---

## ใหม่ใน `v0.3.0`: Video-to-Skill + สมอง 3D โตตามเลเวลจริง

- **แปลงวิดีโอเป็น `SKILL.md` ได้เลย:** รองรับ YouTube captions (`--yes`), SRT/WebVTT, ข้อความ transcript หรือคัดเฟรมคลิปผ่านเบราว์เซอร์โดย**ไม่เขียนไฟล์ภาพดิบลงดิสก์**
- **ไม่ต้องลงโมเดลซ้ำซ้อน:** ถ้าต่อผ่าน **MCP (Claude / Gemini / Codex / Cursor / Antigravity)** หรือ **Local AI** อยู่แล้ว ระบบจะเรียกใช้ AI ตัวนั้นก่อน และมี **Paxa** (`paxalabs/paxa-poopeyasr-50m` ถอดเสียงไทย-อังกฤษ + `wayu-ai/wayu-paxa-ocr-zero` อ่านข้อความบนเฟรม ผ่าน `bridges/paxa_bridge.py`) เป็นทางเลือก local ขนาดเบา พร้อมแจ้งสถานะความรองรับ video/image frame ชัดเจนใน MCP
- **สมอง 3D Living Cortex โตตามหลักฐานจริง (ไม่มีหลอด XP หลอก):**
  - **Lv.0 (กักกัน):** ร่างที่เพิ่งสกัดหรือติดคำสั่งอันตราย (`rm -rf`, `curl | sh`, prompt injection) จะถูกซ่อนจาก AI จนกว่าคุณจะตรวจและยืนยัน
  - **Lv.1 (ร่างจากคลิปนอก):** อนุมัติแล้วเข้าสมองด้วยน้ำหนัก `0.6x` พร้อมป้าย `[unverified]`
  - **Lv.2 (เชื่อถือได้ / My SOP):** คลิป SOP ของคุณเองหรือสกิลที่ยืนยันจากหลายแหล่ง เข้าสมองเต็ม `1.0x` + เชื่อมเข้า Knowledge Graph + export `SKILL.md` ได้ทันที
  - **Lv.3 (ใช้งานจริงผ่านแล้ว):** กด `✓ Worked` / `✗ Outdated` เพื่อเพิ่มหรือลดความแรงไซแนปส์จริง กลีบสมอง 3D จะสว่างขึ้นเมื่อสกิลแข็งแรง และจาง/แจ้งเตือนสีแดงเมื่อข้อมูลล้าสมัยหรือขัดแย้ง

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

```bash
panyaforge                               # เปิดหน้าเว็บ Studio + MCP (/mcp) + OpenAI API (/v1)
panyaforge install --all-clients         # เชื่อม MCP เข้าแอป AI ทุกตัวในเครื่อง
panyaforge collect                       # เก็บประวัติแชตจาก Claude / Codex / Cursor / Gemini เข้าสมอง
panyaforge search "docker compose"       # ค้นหาข้ามแชต โน้ต และโค้ด
panyaforge rag query "ราคาล่าสุด" --mode hybrid   # ค้นแบบ Hybrid + GraphRAG
panyaforge doctor                        # ตรวจสุขภาพระบบและสถานะการเชื่อมต่อทั้งหมด
```

---

## ความเป็นส่วนตัวและความปลอดภัย

- **ข้อมูลอยู่บนเครื่อง 100%:** ไม่ต้องสมัครบัญชี ไม่มี telemetry ไม่ส่งข้อมูลขึ้นคลาวด์โดยไม่สั่ง (`--yes`)
- **ลบความลับอัตโนมัติ:** กรอง API Key, Token, JWT, Private Key และ PII ก่อนบันทึกหรือส่งออก
- **ปลอดภัยระดับ Production:** เซิร์ฟเวอร์ผูกเฉพาะ `127.0.0.1`, มี SSRF guard, CSRF/Origin check และรองรับ Scoped Guest Token แยกสิทธิ์ ReadOnly / ReadWrite เมื่อรันบน VPS

---

<details>
<summary>สำหรับสาย Dev & รายละเอียดเชิงลึก (สถาปัตยกรรม, 62 MCP Tools, Fine-Tuning 15 แบบ, 9 Serving Engines, คู่มือทั้ง 11 บท)</summary>

### ภาพรวมความสามารถเชิงลึกในไบนารี Rust ตัวเดียว
- **Second Brain & Neuro-Hippocampal GraphRAG:** Bipartite Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Bi-Temporal `as_of`, Hebbian Plasticity (LTP/LTD + Ebbinghaus decay), Wave-2 Inhibitory PPR, Prospective Prefetch, Deterministic Citation Verifier, Token-Budget Packer, CRDT Sync Bundles และ AST Code Impact
- **Universal MCP & OpenAI Proxy:** **62 MCP Tools · 31 Static Resources (+5 Templates) · 19 Prompts** (stdio + Streamable HTTP `/mcp` + Remote VPS Guest Tokens) และ **6 OpenAI Proxy Models** (`/v1/chat/completions`, `/v1/embeddings`)
- **Model Foundry (Fine-Tuning & Serving):** สังเคราะห์ชุดข้อมูล 6 แทร็กจากความจำจริง, RAGAS Eval, โหลดโมเดล HuggingFace พร้อม SHA-256 resume, รองรับ **15 Fine-Tuning Paradigms** (SFT, LoRA/QLoRA/DoRA, DPO/ORPO/GRPO ฯลฯ) และ **9 Serving Engines** (vLLM, SGLang, TensorRT-LLM, MLX, llama.cpp, Ollama, ROCm, ExLlamaV2, ONNX/OpenVINO) ผ่าน thin bridges (`bridges/`)

### คู่มือเจาะลึกทั้งหมด
- [Beyond-Paper Architecture (Phases 1–50)](docs/BEYOND_PAPER_ARCHITECTURE.md)
- [Second Brain & Universal MCP Hub](docs/SECOND_BRAIN_MCP.md)
- [Hybrid RAG & Knowledge Graph (GraphRAG)](docs/HYBRID_RAG_AND_GRAPHRAG.md)
- [VPS Deployment & Scoped Guest Tokens](docs/VPS_AND_GUEST_TOKENS.md)
- [Brain-to-Fine-Tune Bridge, RAGAS Eval & OpenAI Proxy](docs/BRAIN_TO_FINETUNE_BRIDGE.md)
- [System Architecture](docs/ARCHITECTURE.md) · [MCP & Migration](docs/MCP_AND_MIGRATION.md)
- [Pre/Post-Processing & Eval Lab](docs/PRE_POST_PROCESSING.md) · [Fine-Tuning Guide](docs/FINETUNING_GUIDE.md) · [Multi-Platform Serving](docs/MULTI_PLATFORM_SERVING.md) · [HuggingFace Hub](docs/HUGGINGFACE_HUB.md)

### การทดสอบ
```bash
cargo test --all-targets
python3 tests/test_panyaforge_compat.py
```

### Backward Compatibility (สำหรับผู้ใช้รุ่นเก่า)
PanyaForge รักษาความเข้ากันได้ย้อนหลัง 100% กับโฟลเดอร์ `~/.data-factory`, ตัวแปร `DATA_FACTORY_HOME` / `NOSEKNOWS_HOME`, ชื่อเครื่องมือ `factory_*` เดิม และสคริปต์ Python (`factory.py`, `brain.py`, `noseknows`) โดยอัตโนมัติ

</details>

---

**License:** [MIT](LICENSE) · สร้างโดย [BoomBigNose](https://github.com/Boom-Vitt)
