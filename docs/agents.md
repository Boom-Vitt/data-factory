[← กลับหน้าแรก](../README.md)

# ต่อ agent ของคุณ

ตัวอย่างในหน้านี้ใช้คำสั่ง `noseknows` ถ้าใช้แบบ clone ให้แทนด้วย `python3 noseknows/factory.py`

## ต่อด้วยคำสั่งเดียว

คำสั่งเดียวต่อโรงงานเข้ากับ AI client ทุกตัวที่เจอในเครื่องคุณ:

```bash
noseknows install
```

```text
Claude Code     connected. Start a new session to use it.
Codex           connected. Start a new session to use it.
Gemini CLI      connected. Start a new session to use it.
Claude desktop  connected. Quit and reopen the app to load it. (previous config saved as claude_desktop_config.json.bak)
```

client ที่ไม่ได้ติดตั้งจะถูกข้าม ถ้าจะต่อแค่ตัวเดียว ให้ระบุชื่อ: `noseknows install codex`

จากนั้น client แต่ละตัวจะมี tool เจ็ดตัว: `factory_log`, `factory_search` และ `factory_show` สำหรับบทสนทนาของคุณ และ `brain_start`, `brain_save`, `brain_search` และ `brain_graph` สำหรับ [Second Brain](brain.md) ของคุณ client จะโหลด MCP server ตอนเริ่ม session จึงต้องเปิด session ใหม่ก่อนจะมองหา tool เหล่านี้

| Client | ดูได้ที่ไหน |
| --- | --- |
| Claude Code | พิมพ์ `/mcp` ใน session ใหม่ |
| Codex | `codex mcp list` |
| Gemini CLI | `gemini mcp list` |
| แอป Claude desktop | อยู่รวมกับ local MCP server ของแอป หลังรีสตาร์ต |

**agent เห็นกฎของคุณตั้งแต่เปิด session** โดยไม่ต้องสั่ง เพราะ server ส่งข้อความเดียวกับ `brain_start` ไปใน MCP `instructions` ด้วย ลองจริงเมื่อ 2026-12-25 โดยดักดูคำขอที่แต่ละตัวส่งถึงโมเดล:

| Client | เห็นกฎตอนเปิด session | tool พร้อมใช้ |
| --- | --- | --- |
| Claude Code 2.1.358 | เห็น | พร้อม |
| Codex CLI 0.180.0 | เห็น | พร้อม |
| Gemini CLI 0.74.1 | เห็น ในโฟลเดอร์ที่กด trust แล้ว | แบบสั่งครั้งเดียว (`gemini -p`) จะไม่มี tool เพราะไม่มีใครกดอนุญาต ถ้าต้องใช้ ให้เพิ่ม server ด้วย `gemini mcp add -s user --trust noseknows noseknows mcp` ซึ่งแปลว่า Gemini จะเรียก tool ของ server นี้โดยไม่ถามอีก |

client อื่นที่ไม่ส่ง `instructions` ให้โมเดล ให้ใส่บรรทัดนี้ในไฟล์คำสั่งของมัน: "เรียก `brain_start` ก่อนเริ่มงานทุกครั้ง แล้วทำตามกฎที่ได้"

การเรียก tool ครั้งแรกในแต่ละ session ของ agent จะเปิดหน้าโรงงาน (`~/.noseknows/index.html`) ในเบราว์เซอร์ของคุณ: พื้นโรงงาน 3D ที่ลากหมุนได้ มีเครื่องจักรหนึ่งเครื่องต่อหนึ่ง agent สายพานลำเลียงบทสนทนาเข้ามา และลังคู่ข้อมูลสำหรับเทรนส่งออกไป พร้อมตารางยอดรวมและ session ล่าสุดของคุณ ใต้พื้นโรงงานจะบอกว่าข้อมูลของคุณเอาไปเทรนอะไรได้บ้าง (การค้น, ชุดทดสอบ, prompt router, การเขียนรายงาน, การสรุป, ผู้ช่วยภาษาไทย, OCR, เสียงพูด) แต่ละอย่างมีตัวอย่างกี่ชิ้น และควรเริ่มจาก open model ตัวไหน การเรียกครั้งถัดไปทุกครั้งจะอัปเดตหน้านี้ และแท็บที่เปิดอยู่จะรีโหลดเอง หน้านี้เป็นไฟล์บนเครื่อง ไม่มีอะไรถูก serve หรืออัปโหลด

<details>
<summary>ตั้งค่าเอง หรือใช้กับ MCP client ตัวอื่น</summary>

client ไหนก็ได้ที่เปิด MCP server แบบ local (stdio) ได้ ใช้ได้หมด คำสั่งคือ `noseknows mcp`

```bash
claude mcp add --scope user noseknows -- noseknows mcp
```

```bash
codex mcp add noseknows -- noseknows mcp
```

```bash
gemini mcp add -s user noseknows noseknows mcp
```

สำหรับ client ที่ตั้งค่าด้วย JSON (`claude_desktop_config.json` ของ Claude desktop, Cursor และอื่นๆ) ใส่ path เต็มจาก `which noseknows` เพราะแอปบน desktop มักไม่เห็น `PATH` ของ shell:

```json
{ "mcpServers": { "noseknows": { "command": "/home/you/.local/bin/noseknows", "args": ["mcp"] } } }
```

</details>

**ทำไมไม่อยู่ใต้ Connectors ใน Claude?** Connectors คือ server ระยะไกลบนอินเทอร์เน็ตที่คลาวด์ของ Claude เป็นฝ่ายเรียก ส่วนโรงงานนี้เป็นโปรแกรมบนเครื่องที่อ่านไฟล์บนดิสก์ของคุณเอง และนั่นคือจุดประสงค์: บทสนทนาของคุณไม่เคยออกจากเครื่อง การทำให้มันเป็น Connector หมายถึงการเปิดที่เก็บข้อมูลของคุณไว้ที่ address สาธารณะ

## สั่ง agent ได้เลย

- "เปิดโรงงานให้ดูหน่อย"
- "ค้นในโรงงานว่าเดือนที่แล้วเราแก้บั๊ก Supabase auth ยังไง"
- "บันทึกคำถามนี้และคำตอบของคุณลงโรงงาน"

## ติดตั้งเป็น plugin ของ Claude Code

```bash
claude plugin marketplace add Boom-Vitt/noseknows
```

```bash
claude plugin install noseknows@noseknows
```

หรือทำในขั้นตอนเดียว ภายใน session ของ Claude Code:

```text
/plugin install noseknows --marketplace Boom-Vitt/noseknows
```

เริ่ม session ใหม่ plugin นี้มาพร้อม MCP server ของ noseknows ที่มีครบทั้งเจ็ด tool และ skill ชื่อ `second-brain` ที่บอก Claude ว่าเมื่อไหร่ควรค้นในสมอง และเมื่อไหร่ควรบันทึกลงไป server รันด้วย `python3` จึงต้องมี `python3` อยู่ใน `PATH` ถ้าคุณเคยต่อ Claude Code ด้วย `factory.py install` ไว้แล้ว ให้ลบตัวนั้นออก tool จะได้ไม่ขึ้นซ้ำสองชุด: `claude mcp remove noseknows -s user`

Codex, Gemini CLI และแอป Claude desktop ใช้ server ตัวเดียวกัน: ต่อด้วย [`factory.py install`](#ต่อ-agent-ของคุณ)

## PanyaForge Universal 60-Tool MCP Hub

PanyaForge ขยายการเชื่อมต่อจาก local MCP พื้นฐานเป็น **Universal 60-Tool MCP Hub** ให้ AI client ทั้ง 12 ตัว (Claude Desktop, Claude Code, Codex, Cursor, Windsurf, Antigravity, Cline, Roo Code, Zed, VS Code Copilot, Gemini CLI, OpenCode) เชื่อมต่อผ่าน **stdio** (`panyaforge mcp`) หรือ **Streamable HTTP** (`/mcp`) เพื่อใช้ความสามารถต่อไปนี้ร่วมกันบนเครื่อง:

- **Multi-Agent Blackboard** — กระดานกลางแชร์สถานะงาน ข้อค้นพบ และ handoff ระหว่าง agent ข้าม client
- **Code Blast-Radius & Causal Lineage** — ประเมินขอบเขตผลกระทบจากการแก้โค้ดและติดตามสายเหตุ-ผลของการตัดสินใจย้อนกลับได้
- **Adaptive Budget Pack** — จัดชุดบริบทให้พอดีกับ token budget ของแต่ละ client โดยยังคงสาระสำคัญครบถ้วน
- **Claim-Level Citation Verification** — ตรวจสอบและผูกหลักฐานอ้างอิงระดับ claim เข้ากับแหล่งข้อมูลต้นทางโดยอัตโนมัติ

อ่านคู่มือเชื่อมต่อและใช้งานเต็มได้ที่ [SECOND_BRAIN_MCP.md](SECOND_BRAIN_MCP.md) และรายละเอียดสถาปัตยกรรมเชิงลึกที่ [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md)

> **อัปเดต PanyaForge v5:** ขณะนี้ขยายความสามารถเป็น **62 MCP tools** ครบชุด (รวมถึง `panyaforge_hippo_graph` สำหรับกราฟความจำเชื่อมโยง และ `panyaforge_prospective_prefetch` สำหรับดึงบริบทล่วงหน้าตามเป้าหมายงาน) ดูรายละเอียดและการตั้งค่าทั้งหมดได้ที่ [SECOND_BRAIN_MCP.md](SECOND_BRAIN_MCP.md)
