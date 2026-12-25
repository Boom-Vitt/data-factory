<p align="center"><img src="assets/noseknows-brain.jpg" alt="NoseKnows จมูกรู้ทุกเรื่อง: ความจำชุดเดียวที่ Claude, Codex, Gemini CLI, Hermes และ Local AI ใช้ร่วมกัน" width="100%"></p>

# NoseKnows · จมูกรู้ทุกเรื่อง

[![test](https://github.com/Boom-Vitt/noseknows/actions/workflows/test.yml/badge.svg)](https://github.com/Boom-Vitt/noseknows/actions/workflows/test.yml)

### ความจำชุดเดียวที่ AI ทุกตัวของคุณใช้ร่วมกัน เก็บบนเครื่องคุณเอง

โดย [BoomBigNose](https://github.com/Boom-Vitt)

<p align="center"><img src="assets/noseknows-demo.gif" alt="ภาพเคลื่อนไหวจำลอง: บอก Claude Code ครั้งเดียวว่างาน Birch ต้องขออนุมัติก่อน deploy แล้ว Codex ก็รู้กฎนั้นโดยไม่เห็นกฎของลูกค้าอื่น ส่วน Gemini CLI ตอบราคาล่าสุด ไม่ใช่ราคาเก่า" width="100%"></p>

บอก AI ตัวหนึ่งครั้งเดียว ตัวอื่นก็รู้ด้วย ลูกค้าแต่ละรายแยกกัน และข้อมูลเก่าที่ถูกแทนแล้วจะไม่กลับมาอยู่ในคำตอบ ทั้งหมดเป็นไฟล์ `.md` บนเครื่องคุณ

repo นี้มีสองส่วน ใช้คู่กันหรือเลือกใช้ส่วนเดียวก็ได้:

| ส่วน | ได้อะไร | เริ่มตรงไหน |
| --- | --- | --- |
| **โรงงาน** (`factory.py`) | รวมบทสนทนาจาก Claude Code, Codex, Gemini, ChatGPT และ agent อื่นไว้บนดิสก์ของคุณ ค้นได้ และเอาไป fine-tune ต่อได้ | [เริ่มใช้งานเร็ว](#เริ่มใช้งานเร็ว) |
| **สมอง AI** (Second Brain) | เก็บความรู้ของคุณเป็นโน้ต `.md` ค้นแบบ GraphRAG ให้ทั้ง AI บนคลาวด์และ Local AI อ่านและบันทึกผ่าน MCP วางบนเครื่องตัวเองหรือบน VPS ก็ได้ | [Second Brain](#second-brain) |

สองส่วนเก็บข้อมูลแยกกัน บทสนทนาไม่ได้ไหลเข้าสมองเอง คุณหรือ agent เป็นคนเลือกว่าจะบันทึกอะไรลงสมอง

คุณคุยกับ Claude Code, Codex, Gemini, Antigravity, ChatGPT, Grok และ agent อื่นอีกนับสิบตัว ทุกคำถาม ทุกคำตอบ และทุกงานที่ทำเสร็จ กระจายอยู่ในโฟลเดอร์ซ่อนหลายสิบรูปแบบ หรือถูกล็อกไว้ในคลาวด์ของคนอื่น

`noseknows` ดึงทั้งหมดมารวมเป็นที่เก็บ JSONL ธรรมดาที่เดียวบนดิสก์ของคุณเอง วันนี้ค้นได้ทันที และพร้อมใช้ fine-tune โมเดล local ของคุณเองในวันหน้า

- **ไม่ต้องลงอะไรเพิ่ม** ใช้แค่ standard library ของ Python (3.9 ขึ้นไป) clone มาแล้วรันได้เลยบน macOS, Linux และ Windows
- **ไม่มีอะไรออกจากเครื่องคุณ** ถ้าคุณไม่สั่ง ไม่ต้องมีบัญชี ไม่มี server ไม่มีการส่งข้อมูลการใช้งาน (telemetry) ข้อยกเว้นคือ `label --yes` และ `brain learn --yes` ซึ่งจะใช้หรือไม่ใช้ก็ได้
- **คุณเลือกเองว่าจะเก็บอะไร** ระบุโฟลเดอร์ไหน โฟลเดอร์นั้นจะไม่ถูกอ่านอีกเลย
- **ไม่ต้องติดตั้ง hook** มันอ่าน transcript (บันทึกบทสนทนา) ที่ agent ของคุณเขียนไว้อยู่แล้ว
- **MCP server ตัวเดียว** ต่อกับ agent ทุกตัวของคุณได้ด้วยคำสั่งเดียว (MCP คือมาตรฐานที่ให้ agent เรียกใช้ tool ภายนอกได้)
- **หน้าเดียว** ที่แสดงโรงงานทั้งหมดของคุณ เปิดขึ้นมาในเบราว์เซอร์ทุกครั้งที่ agent ใช้งานมัน

## ดูโรงงานกับสมองในหน้าเดียว

```bash
python3 noseknows/factory.py web
```

<p align="center"><img src="assets/factory-brain-web.webp" alt="หน้าเว็บบนเครื่อง: โรงงานที่รับบทสนทนาจาก AI ห้าตัวอยู่ทางซ้าย เชื่อมเป็นวงจรกับสมอง 3D ทางขวาที่แต่ละจุดคือหนึ่งโน้ต (ข้อมูลตัวอย่างสมมุติ)" width="100%"></p>

เบราว์เซอร์จะเปิด `http://127.0.0.1:8766/` ให้เอง จุดสว่างหนึ่งจุดคือโน้ตหนึ่งใบ เส้นคือลิงก์และเรื่องที่โน้ตมีร่วมกัน ลากเพื่อหมุน เลื่อนล้อเพื่อซูม คลิกจุดหรือเลือกจากรายการเพื่อดูตอนต้นของโน้ตกับโน้ตที่เชื่อมกัน เพิ่มโน้ตแล้วโหลดหน้าใหม่ก็เห็นทันที เส้นประสองเส้นบอกว่าสองส่วนใช้คู่กันอย่างไร ไม่ได้แปลว่าบทสนทนาไหลเข้าสมองเอง หยุดด้วย Ctrl+C เปลี่ยน port ได้ด้วย `--port`

หน้านี้อ่านอย่างเดียว และเปิดได้จากเครื่องของคุณเท่านั้น ข้างในคือโน้ตและบทสนทนาส่วนตัว **ห้ามเอาขึ้นอินเทอร์เน็ต** ไม่ว่าผ่าน proxy หรือ tunnel ถ้าสมองอยู่บน VPS ให้ดึงโน้ตลงมาก่อนด้วยคำสั่งสำรองโน้ตใน[ตั้งไว้บน VPS](#ตั้งไว้บน-vps) แล้วเปิดจากโฟลเดอร์นั้น: `python3 noseknows/factory.py web --notes ~/brain-backup` (แบบ Docker โฟลเดอร์คือ `brain-backup` ที่ดึงลงมา)

## เริ่มใช้งานเร็ว

```bash
git clone https://github.com/Boom-Vitt/noseknows
```

```bash
python3 noseknows/factory.py collect
```

```text
claude-code    3125 sessions found,   3006 updated,    39325 messages written
codex            62 sessions found,     62 updated,     1343 messages written
gemini            2 sessions found,      0 updated,        0 messages written
antigravity      12 sessions found,     12 updated,      751 messages written
```

รันซ้ำได้ทุกเมื่อ ระบบจะเขียนใหม่เฉพาะ session ที่เปลี่ยนไป จึงตั้งให้รันตามเวลาได้อย่างปลอดภัย:

```bash
(crontab -l 2>/dev/null; echo "0 * * * * python3 $PWD/noseknows/factory.py collect") | crontab -
```

บน Windows ทำแบบเดียวกันด้วย Task Scheduler:

```bash
schtasks /create /sc hourly /tn noseknows /tr "python C:\path\to\noseknows\factory.py collect"
```

### เลือกว่าจะเก็บอะไร

กันโฟลเดอร์ไม่ให้เข้าโรงงาน เช่น งานของลูกค้า:

```bash
python3 noseknows/factory.py exclude ~/work/client-project
```

คำสั่งนี้จะลบบทสนทนาจากโฟลเดอร์นั้น (และทุกอย่างข้างใน) ที่เก็บไว้แล้ว พร้อมรูปและไฟล์ที่วางไว้ในบทสนทนาเหล่านั้น สร้างไฟล์สำหรับเทรนใหม่โดยไม่มีข้อมูลพวกนี้ และข้ามโฟลเดอร์นั้นในการ collect ทุกครั้งหลังจากนี้ `exclude` แบบไม่ระบุโฟลเดอร์จะแสดงรายการ และ `exclude FOLDER --remove` จะเอาโฟลเดอร์ออกจากรายการ รายการนี้เป็นไฟล์ธรรมดา คือ `~/.noseknows/exclude.txt`

ใช้ได้กับ agent ที่บันทึกว่าบทสนทนาเกิดในโฟลเดอร์ไหน คือ Claude Code, Codex, Gemini CLI รุ่นปัจจุบัน และรายการจาก `factory_log` (นับตามโฟลเดอร์ที่ agent เปิดอยู่) ส่วน Antigravity, Gemini CLI รุ่นเก่า, ไฟล์ export จากเว็บ และรายการ `factory_log` ที่เก็บไว้ก่อนรุ่นนี้ ไม่มีข้อมูลโฟลเดอร์ จึงกันออกด้วยวิธีนี้ไม่ได้

ถ้าไม่อยากให้หน้าโรงงานเปิดในเบราว์เซอร์ ให้ตั้ง `NOSEKNOWS_NO_OPEN=1` ให้กับ MCP server

### ให้ AI agent ติดป้ายคำขอของคุณ (ไม่บังคับ)

กฎแบบ keyword แยกได้ว่าข้อความไหนคุณพิมพ์เอง ข้อความไหนเป็นของเครื่อง แต่บอกไม่ได้ว่าคำขอนั้นทำไปเพื่ออะไร หรือคำตอบดีหรือไม่ AI agent บอกได้ คำสั่งนี้ส่งข้อความของคุณออกไปที่อื่น (มีอีกคำสั่งเดียวที่ทำแบบนี้คือ `brain learn --yes`) จึงปิดไว้จนกว่าคุณจะสั่ง:

```bash
python3 noseknows/factory.py label
```

```text
0 of 1,222 typed requests are labelled; 1,222 are not.
This run would send 50 requests and the end of their answers (about 25,634 tokens of your text) to claude in 5 calls. Excluded folders are never in this set.
Nothing was sent. Add --yes to send, --limit N to change how many.
```

เติม `--yes` เพื่อส่งชุดนั้น คำขอแต่ละข้อจะได้ประเภทงาน ความยาก ภาษา และคำตัดสินคำตอบ (good, bad หรือ unsure) บันทึกใน `~/.noseknows/labels.jsonl` และคัดลอกไปไว้ในบรรทัดที่ตรงกันของ `train.jsonl` เป็นฟิลด์ `"labels"` การรันครั้งต่อไปจะส่งเฉพาะที่ยังไม่มีป้าย

- ใช้ agent CLI ที่คุณมีและล็อกอินไว้แล้ว คือ `claude`, `codex` หรือ `gemini` (เลือกด้วย `--with`) การใช้งานจะนับกับบัญชีนั้น
- `--limit N` จำกัดจำนวนต่อการรันหนึ่งครั้ง ค่าเริ่มต้นคือ 50 คำขอ
- `--command your-program args` ใช้โปรแกรมอะไรก็ได้ที่อ่านคำสั่งจาก standard input แล้วพิมพ์คำตอบออกมา เช่น โมเดลที่รันบนเครื่องของคุณเอง
- ส่งไปเฉพาะ 1,200 ตัวอักษรแรกของแต่ละคำขอ และ 1,200 ตัวอักษรสุดท้ายของคำตอบ ความลับถูกแทนที่ไปแล้วตั้งแต่ตอนเก็บเข้า โดยมีข้อจำกัดตามที่เขียนไว้ในหัวข้อความเป็นส่วนตัว

### ต่อ agent ของคุณ

คำสั่งเดียวต่อโรงงานเข้ากับ AI client ทุกตัวที่เจอในเครื่องคุณ:

```bash
python3 noseknows/factory.py install
```

```text
Claude Code     connected. Start a new session to use it.
Codex           connected. Start a new session to use it.
Gemini CLI      connected. Start a new session to use it.
Claude desktop  connected. Quit and reopen the app to load it. (previous config saved as claude_desktop_config.json.bak)
```

client ที่ไม่ได้ติดตั้งจะถูกข้าม ถ้าจะต่อแค่ตัวเดียว ให้ระบุชื่อ: `factory.py install codex`

จากนั้น client แต่ละตัวจะมี tool เจ็ดตัว: `factory_log`, `factory_search` และ `factory_show` สำหรับบทสนทนาของคุณ และ `brain_start`, `brain_save`, `brain_search` และ `brain_graph` สำหรับ [Second Brain](#second-brain) ของคุณ client จะโหลด MCP server ตอนเริ่ม session จึงต้องเปิด session ใหม่ก่อนจะมองหา tool เหล่านี้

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
| Gemini CLI 0.74.1 | เห็น ในโฟลเดอร์ที่กด trust แล้ว | แบบสั่งครั้งเดียว (`gemini -p`) จะไม่มี tool เพราะไม่มีใครกดอนุญาต ถ้าต้องใช้ ให้เพิ่ม server ด้วย `gemini mcp add -s user --trust noseknows python3 /path/to/noseknows/factory.py mcp` ซึ่งแปลว่า Gemini จะเรียก tool ของ server นี้โดยไม่ถามอีก |

client อื่นที่ไม่ส่ง `instructions` ให้โมเดล ให้ใส่บรรทัดนี้ในไฟล์คำสั่งของมัน: "เรียก `brain_start` ก่อนเริ่มงานทุกครั้ง แล้วทำตามกฎที่ได้"

การเรียก tool ครั้งแรกในแต่ละ session ของ agent จะเปิดหน้าโรงงาน (`~/.noseknows/index.html`) ในเบราว์เซอร์ของคุณ: พื้นโรงงาน 3D ที่ลากหมุนได้ มีเครื่องจักรหนึ่งเครื่องต่อหนึ่ง agent สายพานลำเลียงบทสนทนาเข้ามา และลังคู่ข้อมูลสำหรับเทรนส่งออกไป พร้อมตารางยอดรวมและ session ล่าสุดของคุณ ใต้พื้นโรงงานจะบอกว่าข้อมูลของคุณเอาไปเทรนอะไรได้บ้าง (การค้น, ชุดทดสอบ, prompt router, การเขียนรายงาน, การสรุป, ผู้ช่วยภาษาไทย, OCR, เสียงพูด) แต่ละอย่างมีตัวอย่างกี่ชิ้น และควรเริ่มจาก open model ตัวไหน การเรียกครั้งถัดไปทุกครั้งจะอัปเดตหน้านี้ และแท็บที่เปิดอยู่จะรีโหลดเอง หน้านี้เป็นไฟล์บนเครื่อง ไม่มีอะไรถูก serve หรืออัปโหลด

<details>
<summary>ตั้งค่าเอง หรือใช้กับ MCP client ตัวอื่น</summary>

client ไหนก็ได้ที่เปิด MCP server แบบ local (stdio) ได้ ใช้ได้หมด คำสั่งคือ `python3 /path/to/noseknows/factory.py mcp`

```bash
claude mcp add --scope user noseknows -- python3 /path/to/noseknows/factory.py mcp
```

```bash
codex mcp add noseknows -- python3 /path/to/noseknows/factory.py mcp
```

```bash
gemini mcp add -s user noseknows python3 /path/to/noseknows/factory.py mcp
```

สำหรับ client ที่ตั้งค่าด้วย JSON (`claude_desktop_config.json` ของ Claude desktop, Cursor และอื่นๆ):

```json
{ "mcpServers": { "noseknows": { "command": "python3", "args": ["/path/to/noseknows/factory.py", "mcp"] } } }
```

</details>

**ทำไมไม่อยู่ใต้ Connectors ใน Claude?** Connectors คือ server ระยะไกลบนอินเทอร์เน็ตที่คลาวด์ของ Claude เป็นฝ่ายเรียก ส่วนโรงงานนี้เป็นโปรแกรมบนเครื่องที่อ่านไฟล์บนดิสก์ของคุณเอง และนั่นคือจุดประสงค์: บทสนทนาของคุณไม่เคยออกจากเครื่อง การทำให้มันเป็น Connector หมายถึงการเปิดที่เก็บข้อมูลของคุณไว้ที่ address สาธารณะ

### สั่ง agent ได้เลย

- "เปิดโรงงานให้ดูหน่อย"
- "ค้นในโรงงานว่าเดือนที่แล้วเราแก้บั๊ก Supabase auth ยังไง"
- "บันทึกคำถามนี้และคำตอบของคุณลงโรงงาน"

### ใช้ผ่าน terminal

```bash
python3 noseknows/factory.py show
```

```bash
python3 noseknows/factory.py search "docker compose"
```

```bash
python3 noseknows/factory.py import ~/Downloads/chatgpt-export.zip
```

```bash
python3 noseknows/factory.py ocr ~/my-ocr-dataset
```

```bash
python3 noseknows/factory.py export
```

`ocr` ทำดัชนีทุก record `{"image": ..., "text": ...}` ในไฟล์ manifest แบบ JSONL ใต้โฟลเดอร์ เป็นคู่รูปภาพกับข้อความที่ถูกต้อง สำหรับเทรนโมเดล OCR มันบันทึกตำแหน่งของรูปแต่ละรูปแทนการคัดลอก และแยกทุกอย่างที่อยู่ใต้ path ชื่อ `test` ไว้เป็นชุดทดสอบต่างหาก

`export` เขียนไฟล์สองไฟล์ในรูปแบบแชต `messages` ที่เครื่องมือ fine-tune (MLX, Unsloth, Axolotl, llama.cpp) รับได้ หนึ่งบรรทัดคือหนึ่ง prompt พร้อมคำตอบเต็ม คำสั่งนี้รันตอนท้ายของ `collect` ทุกครั้งด้วย ไฟล์จึงเป็นปัจจุบันเสมอ

| ไฟล์ | ข้างในมีอะไร |
| --- | --- |
| `train.jsonl` | คำขอที่คุณพิมพ์เอง (ยาว 60 ตัวอักษรขึ้นไป) |
| `train_briefs.jsonl` | brief ที่ AI ตัวหนึ่งเขียนให้อีกตัว พร้อมรายงานที่ได้กลับมา แยกไว้ต่างหากเพราะทั้งสองฝั่งเขียนโดยเครื่อง |

ที่ไม่ใส่ในทั้งสองไฟล์: คำสั่งสั้นๆ ("done?", "continue"), ข้อความระหว่าง agent กับ agent, สรุป context, การเรียก OCR อัตโนมัติ และ prompt ที่ซ้ำกันเป๊ะ การคัดแยกใช้กฎแบบ keyword จึงควรสุ่มตรวจก่อนเอาไปเทรน

## Second Brain

คลังความรู้กลางของสิ่งที่คุณรู้: โน้ต การตัดสินใจ ผู้คน และความเชื่อมโยงระหว่างกัน noseknows เก็บไว้เป็น Markdown ธรรมดาบนดิสก์ของคุณเอง และให้ agent ทุกตัวที่คุณใช้ ค้นและเพิ่มโน้ตได้ด้วยวิธีเดียวกัน

- **ไฟล์ `.md` ธรรมดา** โน้ตอยู่ใน `~/.noseknows/brain/notes` เปิดโฟลเดอร์นี้เป็น Obsidian vault ได้ แก้โน้ตด้วย editor ไหนก็ได้ และสำรองได้เหมือนโฟลเดอร์ทั่วไป
- **ค้นแบบ GraphRAG** การค้นจะหา passage (ท่อนข้อความ) จากตัวอักษร (และจากความหมาย ถ้าคุณรัน embedding model บนเครื่อง) แล้วตาม `[[links]]`, `#tags` และ relation ที่ตั้งชื่อไว้ ไปยัง passage ที่เชื่อมกัน แต่ละ passage กลับมาพร้อมชื่อไฟล์ เลขบรรทัด และลิงก์ที่พามาถึง สมองส่งหลักฐานกลับมา ส่วน agent ของคุณเป็นคนเขียนคำตอบ
- **ไม่มีโมเดลไหนสร้าง graph** ลิงก์ แท็ก หัวข้อ และ frontmatter เป็นตัวสร้าง agent ที่บันทึกโน้ตจะใส่ entity (สิ่งที่ถูกพูดถึง เช่น คนหรือโปรเจกต์) และ relation ที่มันสังเกตเห็นเพิ่มเข้าไป
- **โน้ตคือต้นฉบับ** ดัชนี (index) เป็นไฟล์ SQLite ไฟล์เดียวที่สร้างจากโน้ต ลบทิ้งแล้วรัน `brain build` ก็ได้คำตอบเหมือนเดิม โน้ตที่คุณแก้เองจะถูกอ่านในการค้นครั้งถัดไป

### ติดตั้งเป็น plugin ของ Claude Code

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

### ใช้ผ่าน terminal

นำโน้ตที่มีอยู่แล้วเข้ามา: ไฟล์ `.md` หรือ `.txt` ไฟล์เดียว หรือทั้งโฟลเดอร์ รวมถึง Obsidian vault

```bash
python3 noseknows/factory.py brain add my-notes
```

```text
4 notes from /home/you/my-notes: 4 copied, 0 already in the brain
Indexed 4 notes: 5 passages, 6 entities, 9 edges. No embedding backend is set, so search uses FTS + graph.
Notes: /home/you/.noseknows/brain/notes
```

ไฟล์จะถูกคัดลอกเข้ามา ไม่ใช่ย้าย และโน้ตที่มีอยู่ในสมองแล้วจะไม่ถูกเขียนทับ โฟลเดอร์ซ่อนอย่าง `.obsidian` จะถูกข้าม ถ้าในโฟลเดอร์มี `scopes/<ชื่อ>/` โน้ตข้างในจะยังเป็นของงานนั้น

ถ้าจะกู้สมองจากโฟลเดอร์สำรอง ไม่ต้องใช้ `brain add` ให้คัดลอกเนื้อในกลับไปที่ `~/.noseknows/brain/notes` ตรงๆ path จะเหมือนเดิม กฎและ `supersedes` จึงใช้ได้ต่อ

```bash
python3 noseknows/factory.py brain search "Who do I talk to about the Falcon flight software?"
```

```text
FTS + graph. No embedding backend is set, so vectors were skipped: set NOSEKNOWS_EMBED_URL and NOSEKNOWS_EMBED_MODEL to a local /v1/embeddings server to add them.
Notes: /home/you/.noseknows/brain/notes
Scope: none, so shared notes only

1. my-notes/Project Falcon.md:4  score 1.00  text match
   # Project Falcon
   Project Falcon is our delivery drone. Its flight software runs on the [[Kestrel Engine]].

2. my-notes/Project Falcon.md:8  score 0.98  text match
   ## Status
   Test flights start in spring. #roadmap

3. my-notes/Kestrel Engine.md:1  score 0.50  1 hop away
   via my-notes/Project Falcon.md:4 -links_to-> Kestrel Engine
   # Kestrel Engine
   A small real-time scheduler, written by [[Mira Okafor]]. It runs every task on a fixed 5 ms tick.

4. my-notes/people/Mira Okafor.md:1  score 0.25  2 hops away
   via my-notes/Project Falcon.md:4 -links_to-> Kestrel Engine; my-notes/Kestrel Engine.md:1 -links_to-> Mira Okafor
   # Mira Okafor
   Mira keeps the on-call rota. Ask her before changing anything with a timer in it.
```

โน้ตเรื่อง Mira ไม่มีคำไหนตรงกับคำถามเลย graph เป็นตัวหามันเจอ โดยห่างออกไปสองลิงก์ ผลลัพธ์ครึ่งหนึ่งเป็นการตรงกันโดยตรง ที่เหลือมาจาก graph ถ้ามี ใส่ `-n 12` จะได้ผลมากขึ้น

```bash
python3 noseknows/factory.py brain graph "Kestrel Engine"
```

```text
Kestrel Engine: note my-notes/Kestrel Engine.md, 2 edges
  Kestrel Engine -links_to-> Mira Okafor     my-notes/Kestrel Engine.md:3
  Project Falcon -links_to-> Kestrel Engine  my-notes/Project Falcon.md:6
```

`brain graph` แบบไม่ใส่ชื่อ จะแสดง entity ที่เชื่อมโยงมากที่สุด `brain build` สร้างดัชนีใหม่จากโน้ต ให้รันหลังเปลี่ยนการตั้งค่า embedding ด้านล่าง

### สั่ง agent ได้เลย

- "จำไว้ว่าเราเลื่อนการทดสอบบินของ Falcon ไปเดือนพฤษภาคม"
- "ฉันรู้อะไรเกี่ยวกับ Kestrel Engine บ้าง?"
- "ค้นในสมองว่าใครดูแลตารางเวร on-call และบอกด้วยว่าเขียนไว้ที่ไหน"

| Tool | ทำอะไร |
| --- | --- |
| `brain_start` | สิ่งที่ agent ควรรู้ก่อนเริ่มงาน ไม่เกิน 2,000 ตัวอักษร: กฎทุกข้อของงานนี้ บทเรียนที่ใกล้ที่สุดหนึ่งข้อ และโน้ตใหม่ล่าสุด |
| `brain_save` | เขียนไฟล์ `<title>.md` พร้อม frontmatter แล้วทำดัชนี รับ `title`, `content` และใส่ `tags`, `entities` และ `relations` (`{"source": ..., "relation": ..., "target": ...}`) เพิ่มได้ถ้าต้องการ ถ้ามีโน้ตชื่อเดียวกันอยู่แล้ว ตัวใหม่จะเป็น `<title> 2.md` ไม่มีอะไรถูกเขียนทับ |
| `brain_search` | passage ที่จัดอันดับแล้วสำหรับคำถาม แต่ละอันมี `path:line` บอกว่าเจอด้วยวิธีไหน (ตัวอักษร, vector หรือห่างกี่ hop) และ edge ที่เชื่อมมันเข้ามา |
| `brain_graph` | entity ที่เชื่อมโยงมากที่สุด หรือทุก edge ของ entity หนึ่งตัว พร้อมบรรทัดที่แต่ละ edge มาจาก |

ตัวอย่างโน้ตที่ agent บันทึก:

```markdown
---
title: "Kestrel Benchmarks"
created: "2026-12-23T09:14:02+00:00"
tags: ["perf"]
entities: ["Kestrel Engine"]
relations:
  - "Kestrel Benchmarks -> measures -> Kestrel Engine"
---
Kestrel schedules 10k tasks per second on one core.
```

### แยกความจำของลูกค้าแต่ละราย

โน้ตใน `notes/scopes/<ชื่อ>/` ใช้เฉพาะงานนั้น โน้ตที่เหลือใช้ร่วมทุกงาน บอกว่าโฟลเดอร์ไหนเป็นงานอะไรใน `~/.noseknows/scopes.txt` แล้ว agent ที่ทำงานในโฟลเดอร์นั้นจะได้ scope เองโดยไม่ต้องสั่ง (ถ้าซ้อนกัน โฟลเดอร์ที่ลึกที่สุดชนะ):

```text
~/work/acme = acme
~/work/birch = birch
```

- ถามในงาน birch จะไม่เห็นโน้ต ลิงก์ หรือบทสนทนาของ acme (ข้อความที่พิมพ์จากโฟลเดอร์ที่ไม่มี scope นับเป็นของงานก่อนหน้าในบทสนทนาเดียวกัน) ถ้าไม่มี scope จะเห็นแค่โน้ตร่วม และได้รู้แค่ชื่อ scope อื่นที่มีคำตรงกัน
- บทสนทนาจาก Antigravity, Gemini CLI รุ่นเก่า และเว็บไม่ได้บันทึกโฟลเดอร์ไว้ จึงแยกไม่ได้และนับเป็นของร่วม
- scope กันการหยิบผิด ไม่ใช่กำแพงความปลอดภัย: agent บนเครื่องคุณขอดู scope อื่นได้ถ้าระบุชื่อ ถ้าจะให้คนอื่นใช้ ให้ใช้ [token แยกตามงาน](#token-แยกตามงาน)

### กฎ บทเรียน และข้อมูลที่เปลี่ยนไป

- **กฎ** (`type: rule`) แสดงให้ agent เห็นทุกครั้งที่เริ่มงาน ไม่ต้องรอให้ค้นเจอ กฎใน vault ที่คุณนำเข้ามาทั้งโฟลเดอร์จะไม่ถูกใช้เป็นคำสั่ง
- **บทเรียน** (`type: lesson`) แสดงข้อเดียวที่ใกล้งานที่สุด
- **ข้อมูลใหม่แทนของเก่า** ใส่ `supersedes` เป็น path ของโน้ตเก่า โน้ตเก่าจะไม่ถูกแก้และไม่ถูกค้นเจออีก ลบโน้ตใหม่เมื่อไหร่ ของเก่าก็กลับมา
- **ที่มา** ใส่ `source` กับ `quote` แล้ว NoseKnows จะเช็กว่ามีคำพูดนั้นในบทสนทนาจริง ถ้าไม่มีจะไม่บันทึก และบอกว่าคุณพูดเองหรือ AI เป็นคนพูด
- ถ้าย้ายหรือเปลี่ยนชื่อไฟล์โน้ตเก่า ให้แก้ path ใน `supersedes` ตาม ไม่อย่างนั้นของเก่าจะกลับมา
- โน้ตแนว "ไม่ต้องถามก่อน" บันทึกเป็นของร่วมไม่ได้ และโน้ตไม่เคยแทนการอนุมัติของคุณเรื่องจ่ายเงิน ลบ ส่ง เผยแพร่ หรือ deploy

### เรียนจากตอนที่คุณแก้ agent

```bash
python3 noseknows/factory.py brain learn
```

คำสั่งนี้หาจุดที่คุณแก้ agent ("ไม่ใช่", "บอกแล้วว่า", "don't…") แล้วบอกว่าจะส่งอะไร โดยยังไม่ส่ง เติม `--yes` เพื่อให้ agent CLI ของคุณร่างเป็นกฎหรือบทเรียน ร่างที่ไม่มีคำพูดจริงของคุณรองรับจะถูกทิ้ง ที่เหลือรอให้คุณอนุมัติทีละข้อ:

```bash
python3 noseknows/factory.py brain review
```

### เช็กว่าสมองหยิบโน้ตถูกไหม

เขียนคำถามจากงานจริงลงไฟล์ บรรทัดละข้อ แล้วรัน `python3 noseknows/eval_brain.py cases.jsonl` จะได้สัดส่วนที่เจอโน้ตถูก และที่มีโน้ตต้องห้ามหลุดมา เทียบกับการค้นคำธรรมดา:

```json
{"q": "แพ็กเกจ Pro ราคาเท่าไร", "scope": "acme", "want": ["Price 2027.md"], "not": ["Price.md"]}
```

### อะไรสร้าง graph

| ในโน้ต | กลายเป็น |
| --- | --- |
| `[[Note]]`, `[[Note\|label]]`, `[[Note#Heading]]` | edge `links_to` จาก passage นั้นไปยังโน้ตชื่อ `Note` (จับคู่จากชื่อไฟล์ เหมือนที่ Obsidian ทำ) |
| `#tag` ในข้อความ, `tags:` ใน frontmatter | edge `tagged` |
| `entities:` ใน frontmatter | edge `mentions` จากทุก passage ที่เอ่ยชื่อ entity นั้น |
| `relations:` ใน frontmatter, `"A -> relation -> B"` | edge ระหว่าง entity สองตัวนั้น |
| หัวข้อ (heading) | ขอบเขตของ passage: แต่ละ section คือหนึ่ง passage และโน้ต `contains` passage เหล่านั้น |

การค้นเริ่มจาก passage ที่ตรงกับคำถาม ข้าม entity ได้ไม่เกินสองตัว และให้คะแนนแต่ละ hop เป็นครึ่งหนึ่งของ hop ก่อนหน้า

### ค้นตามความหมาย (ไม่บังคับ)

การค้นด้วยตัวอักษรหาเจอแค่คำที่ตรงกัน ถ้าจะหา passage ที่ความหมายเดียวกันแต่ใช้คำต่างกันด้วย ให้รัน embedding model (โมเดลที่แปลงข้อความเป็นตัวเลขตามความหมาย) บนเครื่อง ผ่าน endpoint `/v1/embeddings` ที่เข้ากันได้กับ OpenAI: [Ollama](https://ollama.com), LM Studio และ `llama-server` ของ llama.cpp ทำได้ทั้งหมด ตัวอย่างกับ Ollama:

```bash
ollama pull bge-m3
export NOSEKNOWS_EMBED_URL=http://localhost:11434/v1/embeddings
export NOSEKNOWS_EMBED_MODEL=bge-m3
python3 noseknows/factory.py brain build
```

LM Studio ให้ endpoint เดียวกันที่ `http://localhost:1234/v1/embeddings` ใช้ชื่อ embedding model ตามที่มันแสดง จากนั้นบรรทัดแรกของ `brain build` จะลงท้ายด้วย `..., 5 vectors from bge-m3.` และผลการค้นจะขึ้นต้นด้วย `vectors + FTS + graph`

`brain build` บันทึก URL และโมเดลไว้ในดัชนี ดังนั้น MCP server ซึ่ง agent เปิดขึ้นมาโดยไม่มีตัวแปรจาก shell ของคุณ ก็จะ embed คำถามด้วยโมเดลเดียวกัน ตัวแปรที่ตั้งไว้จะใช้แทนค่าที่บันทึกไว้ vector จากโมเดลหนึ่งจะไม่ถูกเทียบกับของอีกโมเดล: หลังเปลี่ยนโมเดล ให้รัน `brain build` ถ้า embedding server ล่ม การค้นจะกลับไปใช้ FTS + graph และบอกไว้ในบรรทัดแรก passage จะถูก embed ครั้งเดียวและเก็บไว้ตามเนื้อหา การสร้างใหม่จึง embed เฉพาะส่วนที่เปลี่ยน

ภาษาไทยเขียนติดกันโดยไม่เว้นวรรคระหว่างคำ การค้นด้วยตัวอักษรจึงตัดภาษาไทยเป็นชิ้นละสามตัวอักษรที่ซ้อนกัน embedding model หลายภาษาอย่าง `bge-m3` ช่วยได้มากที่สุดในกรณีนี้

### ตั้งไว้บน VPS

รันสมองไว้บน server แล้ว agent ที่คุณใช้บนเครื่องไหนก็ตามจะใช้โน้ตชุดเดียวกัน เป็นคลังความรู้กลางที่เดียว แอปจะต่อได้ถ้ามันเรียก MCP server ด้วย URL พร้อม bearer token แบบคงที่ได้ (token คือรหัสลับยาวๆ ที่ส่งไปกับทุกคำขอ) แอปที่รับเฉพาะ OAuth ต่อไม่ได้ เพราะ server นี้ใช้ token ไม่มีการล็อกอินแบบ OAuth

| แอป | ต่อได้ไหม | วิธี | ที่มา |
|---|---|---|---|
| Claude Code | ได้ | `claude mcp add` พร้อม header ด้านล่าง | รันกับ server นี้แล้ว |
| แอป Claude | ได้ | custom connector ที่ตั้ง request header `authorization` เป็น `Bearer <token>` ได้ทุกแพ็กเกจ server ต้องเข้าถึงได้จากอินเทอร์เน็ตที่ port 443 | [เอกสาร](https://claude.com/docs/connectors/custom/add-unlisted) |
| Codex CLI และ IDE extension | ได้ | `bearer_token_env_var` ด้านล่าง | รันแล้ว: codex-cli 0.179.0 กับบรรทัดด้านล่าง แสดง tool ครบทั้งสามตัวที่มีตอนนั้น (ก่อนเพิ่ม `brain_start`) |
| แอป ChatGPT desktop | ผ่าน Codex | ใช้การตั้งค่า MCP ร่วมกับ Codex บนเครื่องเดียวกัน | [เอกสาร](https://learn.chatgpt.com/docs/extend/mcp) |
| Gemini CLI | ได้ | `gemini mcp add` พร้อม header ด้านล่าง | รันกับ server นี้แล้ว |
| Hermes Agent | ได้ | `url` และ `headers` ใต้ `mcp_servers` ใน `config.yaml` | รันแล้ว: `hermes mcp test` กับ v1.0.8 ต่อได้และแสดง tool ครบทั้งสามตัวที่มีตอนนั้น (ก่อนเพิ่ม `brain_start`) ([เอกสาร](https://hermes-agent.nousresearch.com/docs/reference/mcp-config-reference)) |
| Local AI: โมเดลจาก [Hugging Face](https://huggingface.co/models) ที่รันบนเครื่องคุณ | ได้ | LM Studio: `url` และ `headers` ใน `mcp.json` ด้านล่าง หรือ MCP client ของ `huggingface_hub` | รันแล้ว: Qwen3.5 9B บน `llama-server` ผ่าน `huggingface_hub` 2.8.0 เรียก `brain_search` และตอบจากโน้ตได้ ส่วน LM Studio มาจาก[เอกสาร](https://lmstudio.ai/docs/app/mcp) |
| ChatGPT บนเว็บ | ไม่ได้ | custom MCP server ที่นั่นรับแค่ OAuth หรือไม่มีการยืนยันตัวตนเลย | [เอกสาร](https://developers.openai.com/api/docs/guides/custom-mcp-server) |
| แอป Gemini | ไม่ได้ | ต้องใช้ OAuth และ custom app เปิดให้เฉพาะผู้ใช้ในสหรัฐอเมริกา | [เอกสาร](https://support.google.com/gemini/answer/17209137) |

แถวที่เขียนว่ารันแล้ว คือต่อกับ server นี้จริง ส่วนแถวอื่นมาจากเอกสารของผู้ให้บริการแต่ละราย อ่านเมื่อ 2026-12-23 (LM Studio: 2026-12-24)

ลองบนเครื่องตัวเองก่อนได้ กด Ctrl+C เพื่อหยุด:

```bash
export NOSEKNOWS_TOKEN=$(openssl rand -hex 32)
python3 noseknows/factory.py mcp --http
```

```text
noseknows MCP over HTTP at http://127.0.0.1:8765/mcp: brain tools only, bearer token required
```

- server นี้ใช้ MCP แบบ Streamable HTTP และเปิดให้ใช้แค่ `brain_start`, `brain_save`, `brain_search` และ `brain_graph` ส่วน tool สำหรับบทสนทนาอยู่กับ stdio server บนเครื่องเท่านั้น บทสนทนาของคุณจึงไม่ขึ้นออนไลน์เลย
- server ฟังที่ 127.0.0.1 เว้นแต่ `--host` จะบอกเป็นอย่างอื่น และจะไม่ยอมฟังที่ address อื่นตราบใดที่ยังไม่ได้ตั้ง `NOSEKNOWS_TOKEN` เมื่อตั้ง token แล้ว ทุกคำขอต้องมี `Authorization: Bearer <token>` (คำว่า Bearer จะพิมพ์ตัวใหญ่หรือเล็กก็ได้) คำขออื่นจะได้ 401 และไม่ถึง tool เลย
- คำขอจากหน้าเว็บ (ซึ่งมี header `Origin`) จะได้ 403 และระหว่างที่ยังไม่ตั้ง token คำขอที่ proxy ใส่ `X-Forwarded-For` หรือ `Forwarded` มา (อย่างที่ Caddy ทำ) ก็ได้ 403 เช่นกัน ส่วน proxy หรือ tunnel ที่ไม่ใส่ header ทั้งสองตัวจะไม่ถูกตรวจเจอ จึงต้องตั้ง token ทุกครั้งที่มีอะไรส่งต่อคำขอมายัง server คำขอหนึ่งครั้งคือหนึ่งข้อความ ขนาดไม่เกิน 1 MB

มีสองแบบ: ถ้า VPS มี Docker กับ Traefik อยู่แล้ว ใช้[แบบ Docker](#vps-ที่มี-docker-กับ-traefik-อยู่แล้ว) ซึ่งสั้นกว่า ถ้าเป็น Ubuntu เปล่า ทำตามนี้

#### VPS ที่เป็น Ubuntu เปล่า

ใช้ Ubuntu 24.04 และเตรียมสามอย่างก่อน: โดเมนที่ชี้ (A record) มาที่ IP ของ VPS, port 80 กับ 443 ที่เปิดอยู่ และ Caddy ที่[ติดตั้งแล้ว](https://caddyserver.com/docs/install#debian-ubuntu-raspbian) server ของเรารับแค่ HTTP ธรรมดา ส่วน HTTPS เป็นหน้าที่ของ Caddy ซึ่งขอใบรับรองให้เองอัตโนมัติ เปลี่ยน `brain.example.com` เป็นโดเมนของคุณ และ `you` เป็น user ที่คุณใช้ล็อกอิน

**1. วางโค้ด และสร้าง token** โค้ดรันด้วย user แยกชื่อ `brain` ส่วน token อยู่ในไฟล์ที่อ่านได้เฉพาะ root บรรทัดสุดท้ายแสดง token ให้คัดลอกเฉพาะส่วนหลังเครื่องหมาย `=` ไปใช้บนเครื่องของคุณ

```bash
sudo git clone https://github.com/Boom-Vitt/noseknows /opt/noseknows
sudo useradd -m brain
echo "NOSEKNOWS_TOKEN=$(openssl rand -hex 32)" | sudo install -m 600 /dev/stdin /etc/noseknows.env
sudo cat /etc/noseknows.env
```

**2. ให้รันตลอดเวลา** สร้างไฟล์ `/etc/systemd/system/noseknows.service`:

```ini
[Unit]
Description=noseknows Second Brain
After=network.target

[Service]
EnvironmentFile=/etc/noseknows.env
ExecStart=/usr/bin/python3 /opt/noseknows/factory.py mcp --http
User=brain
Restart=always

[Install]
WantedBy=multi-user.target
```

แล้วเปิดใช้:

```bash
sudo systemctl enable --now noseknows
```

**3. เปิด HTTPS** เพิ่มบล็อกนี้ต่อท้ายไฟล์ `/etc/caddy/Caddyfile`:

```text
brain.example.com {
	reverse_proxy 127.0.0.1:8765
}
```

```bash
sudo systemctl reload caddy
```

ถ้า port 80 หรือ 443 มี proxy ตัวอื่นใช้อยู่ ให้ตั้งตัวนั้นส่งต่อมาที่ `127.0.0.1:8765` แทน Caddy

**4. เช็กจากเครื่องของคุณ** ได้ `401` แปลว่าออนไลน์แล้ว และคนที่ไม่มี token เข้าไม่ได้ ถ้าได้ `000` ให้เช็กโดเมนกับ port แล้วดู log บน server ด้วย `sudo journalctl -u caddy`:

```bash
curl -s -o /dev/null -w '%{http_code}\n' -X POST https://brain.example.com/mcp
```

**5. ใส่โน้ตที่มีอยู่** (ข้ามได้) ต้องสั่งด้วย user `brain` ถ้าสั่งด้วย user อื่น โน้ตจะไปอยู่ในสมองอีกชุดที่ server มองไม่เห็น:

```bash
scp -r my-notes you@brain.example.com:/tmp/
ssh -t you@brain.example.com 'chmod -R a+rX /tmp/my-notes && sudo -u brain python3 /opt/noseknows/factory.py brain add /tmp/my-notes && rm -rf /tmp/my-notes'
```

สำรองโน้ต สั่งจากเครื่องของคุณ (ดัชนีไม่ต้องสำรอง สร้างใหม่จากโน้ตได้เสมอ) ถ้าล็อกอินเป็น root ให้ตัด `--rsync-path` ออก ถ้าเป็น user อื่น user นั้นต้องใช้ `sudo` ได้โดยไม่ถามรหัสผ่าน:

```bash
rsync -a --rsync-path="sudo rsync" you@brain.example.com:/home/brain/.noseknows/brain/notes/ ~/brain-backup/
```

อัปเดตโค้ดเป็นรุ่นล่าสุด สั่งบน server:

```bash
sudo git -C /opt/noseknows pull && sudo systemctl restart noseknows
```

#### VPS ที่มี Docker กับ Traefik อยู่แล้ว

Traefik ใช้ port 80 กับ 443 อยู่แล้ว จึงใช้แบบนี้แทนขั้นที่ 1 ถึง 3 ด้านบน ไม่ต้องลง Caddy และไม่ต้อง clone repo ใช้แค่ไฟล์ [`docker-compose.yml`](docker-compose.yml) กับสองค่า: `BRAIN_HOST` คือโดเมนของคุณ และ `NOSEKNOWS_TOKEN` คือ token ถ้า VPS มีหน้าจัดการ Docker ก็วางไฟล์นี้กับสองค่าในหน้านั้นได้เลย ถ้าใช้ terminal ให้เปลี่ยน `brain.example.com` ก่อนรัน (ถ้าไม่ใช่ root และไม่ได้อยู่ในกลุ่ม `docker` ให้ใส่ `sudo` หน้า `docker` ทุกคำสั่ง):

```bash
mkdir -p second-brain && cd second-brain
curl -O https://raw.githubusercontent.com/Boom-Vitt/noseknows/main/docker-compose.yml
(umask 077 && printf 'BRAIN_HOST=brain.example.com\nNOSEKNOWS_TOKEN=%s\n' "$(openssl rand -hex 32)" > .env)
docker compose up -d
cat .env
```

ไฟล์นี้ใช้ entrypoint `websecure` กับ certresolver `letsencrypt` ของ Traefik ถ้าของคุณตั้งชื่ออื่น ให้แก้สอง label นั้น และถ้า Traefik ไม่ได้รันแบบ `network_mode: host` ให้ต่อ service นี้เข้า network เดียวกับ Traefik ด้วย จากนั้นเช็กด้วยขั้นที่ 4 ด้านบน คำสั่งที่เหลือรันในโฟลเดอร์เดียวกัน

ใส่โน้ตที่มีอยู่ ส่งขึ้น server จากเครื่องของคุณก่อนด้วย `scp -r my-notes you@brain.example.com:second-brain/` แล้วสั่งบน server:

```bash
docker compose cp my-notes brain:/tmp/
docker compose exec brain python factory.py brain add /tmp/my-notes
```

สำรองโน้ต สั่งบน server แล้วดึงลงเครื่องของคุณด้วย `scp -r you@brain.example.com:second-brain/brain-backup .`:

```bash
docker compose cp brain:/data/brain/notes/. ./brain-backup
```

อัปเดตโค้ดเป็นรุ่นล่าสุด:

```bash
docker compose restart
```

ทั้งสองแบบลองครบทุกคำสั่งแล้วในเครื่องทดลอง (Ubuntu 24.04 กับ Caddy 2.11 และ Docker กับ Traefik 3.8) ด้วยใบรับรองทดสอบ ยกเว้นคำสั่ง `scp` และ `brain build` ที่เพิ่มทีหลัง ยังไม่ได้ลองกับโดเมนจริง

#### ต่อ agent เข้ากับ server

ต่อ agent แต่ละตัวด้วย URL โดยมี token จากขั้นที่ 1 (แบบ Docker อยู่ใน `.env`) อยู่ใน shell ของคุณ:

```bash
export NOSEKNOWS_TOKEN="<token>"
```

```bash
claude mcp add --scope user --transport http brain https://brain.example.com/mcp --header "Authorization: Bearer $NOSEKNOWS_TOKEN"
```

```bash
codex mcp add brain --url https://brain.example.com/mcp --bearer-token-env-var NOSEKNOWS_TOKEN
```

```bash
gemini mcp add -s user -t http -H "Authorization: Bearer $NOSEKNOWS_TOKEN" brain https://brain.example.com/mcp
```

Local AI ใน LM Studio: เปิดแท็บ Program แล้วกด Install > Edit mcp.json ใส่ server นี้ และเลือกโมเดลที่เรียก tool ได้

```json
{ "mcpServers": { "brain": { "url": "https://brain.example.com/mcp", "headers": { "Authorization": "Bearer <token>" } } } }
```

`--scope user` ทำให้ Claude Code เห็น server นี้ในทุกโฟลเดอร์ ส่วน Codex อ่าน token จาก `NOSEKNOWS_TOKEN` ทุกครั้งที่เริ่ม จึงต้อง export ไว้ใน shell ที่คุณใช้รัน Codex ทั้ง Claude Code และ Gemini CLI เก็บ header ไว้ใน config ของตัวเอง และ Gemini CLI จะเปิดใช้ MCP server เฉพาะในโฟลเดอร์ที่คุณกด trust แล้ว client อื่นที่รับ Streamable HTTP URL และ header ได้ ก็ต่อด้วยวิธีเดียวกัน

server ไม่รู้ว่า agent เปิดอยู่ในโฟลเดอร์ไหน `scopes.txt` จึงไม่มีผลกับการต่อแบบนี้ ตอนเปิด session agent จะเห็นแค่กฎร่วม ถ้าเป็นงานของลูกค้ารายเดียว ให้ใช้ token ที่มี scope เดียวด้านล่าง แล้ว agent จะเห็นกฎของงานนั้นเอง หรือสั่ง agent ให้ระบุ `scope`

#### Token แยกตามงาน

`NOSEKNOWS_TOKEN` คือ token ของเจ้าของ เห็นทุกอย่าง ถ้าจะให้ลูกค้าหรือทีมใช้ ให้สร้าง token คนละตัวใน `tokens.txt` ในโฟลเดอร์เก็บข้อมูลของ server (`/home/brain/.noseknows/` หรือ `/data/` ใน Docker) ตัว token ต้องยาวอย่างน้อย 32 ตัวอักษร:

```text
<token ของลูกค้า> = acme
<token ของทีม> = birch, shared
```

แต่ละ token อ่านและเขียนได้เฉพาะ scope ที่ระบุ โน้ตร่วมจะเห็นก็ต่อเมื่อใส่ `shared` ลบบรรทัดเมื่อไหร่ token นั้นใช้ไม่ได้ทันที ตั้งสิทธิ์ไฟล์เป็น `600` ด้วย ถ้ามี `tokens.txt` แต่ไม่มี token ของเจ้าของ server จะไม่ยอมเปิด

ถ้าจะค้นตามความหมายบน server ให้รัน embedding model บน server ด้วย และเพิ่มตัวแปร `NOSEKNOWS_EMBED_` ทั้งสองตัวลงใน `/etc/noseknows.env` แล้วสั่ง `sudo systemctl restart noseknows` แบบ Docker ให้ใส่ใต้ `environment` ใน `docker-compose.yml` แล้วสั่ง `docker compose up -d` (ใน container `localhost` คือตัว container เอง ไม่ใช่ VPS) จากนั้นรัน `brain build` หนึ่งครั้ง ไม่อย่างนั้นการค้นจะยังไม่ใช้ vector: บน Ubuntu ใช้ `sudo -u brain env NOSEKNOWS_EMBED_URL=... NOSEKNOWS_EMBED_MODEL=... python3 /opt/noseknows/factory.py brain build` ส่วน Docker ใช้ `docker compose exec brain python factory.py brain build`

### เก็บไว้ที่ไหน

```text
~/.noseknows/brain/
  notes/      your notes, one .md file each: an Obsidian vault, and the source of truth
  index.db    passages, vectors, full-text index, graph nodes and edges, all rebuilt from notes/
  index.lock  empty lock file; safe to delete when nothing has the brain open
```

`notes/` คือโน้ตของคุณ ไฟล์ `.md` ละหนึ่งโน้ต เปิดเป็น Obsidian vault ได้ และเป็นต้นฉบับจริง ส่วน `index.db` เก็บ passage, vector, ดัชนีค้นข้อความ และ node กับ edge ของ graph ทั้งหมดนี้สร้างใหม่จาก `notes/` ได้

`NOSEKNOWS_HOME` ย้ายสมองไปพร้อมกับที่เก็บข้อมูลส่วนอื่น ไฟล์ `graph_vector.db` ที่คุณมีจากเครื่องมืออื่นจะไม่ถูกเปิดเลย

ถ้าจะลบสมอง ให้ลบ `~/.noseknows/brain` ถ้าจะเก็บโน้ตไว้และลบแค่ดัชนี ให้ลบ `index.db`

### ความเป็นส่วนตัวของสมอง

- สมองไม่ส่งอะไรออกไปไหนเอง เมื่อตั้ง `NOSEKNOWS_EMBED_URL` ไว้ หรือ `brain build` บันทึกไว้ ข้อความในโน้ตและคำถามจะถูกส่งไปที่ server นั้น จึงควรชี้ไปที่ server บนเครื่องของคุณเอง ถ้าจะหยุด ให้ยกเลิกตัวแปรและลบ `index.db`
- `brain_save` และ `brain add` แทนที่ความลับรูปแบบที่พบบ่อยด้วย `[REDACTED]` ตอนเก็บเข้า โดยมีข้อจำกัดตามที่เขียนไว้ใน[ความเป็นส่วนตัว](#ความเป็นส่วนตัว) ไฟล์ที่คุณนำเข้าจะไม่ถูกแก้
- `mcp --http` เอาโน้ตของคุณขึ้นเครือข่าย: ใครก็ตามที่มี token อ่านและแก้โน้ตได้ ใช้ HTTPS ใช้ token ที่ยาวและสุ่ม และเปลี่ยน token ใหม่ทันทีถ้าหลุด วิธีเปลี่ยน: แก้ `/etc/noseknows.env` แล้วสั่ง `sudo systemctl restart noseknows` แบบ Docker แก้ `.env` แล้วสั่ง `docker compose up -d` (ถ้าสั่งแค่ `docker compose restart` token เดิมจะยังใช้ได้)
- agent บันทึกทุกอย่างที่ถูกสั่งให้จำ เปิดดูโฟลเดอร์โน้ตเป็นระยะ เหมือนโฟลเดอร์อื่นที่เครื่องมือของคุณเขียนลงไป

## เก็บอะไรบ้าง

| Agent | วิธี | อ่านจากที่ไหน |
| --- | --- | --- |
| Claude Code (CLI, desktop, IDE, Orca workers) | `collect` | `~/.claude/projects` |
| Codex (CLI, app, Orca workers) | `collect` | `~/.codex/sessions` |
| Gemini CLI | `collect` | `~/.gemini/tmp/*/chats` |
| Antigravity | `collect` | `~/.gemini/antigravity/brain` |
| ChatGPT | `import` | ไฟล์ export ข้อมูลของคุณ (`.zip`) |
| Claude.ai chat | `import` | ไฟล์ export ข้อมูลของคุณ (`conversations.json`) |
| Grok, Cowork และอะไรก็ได้ที่มี MCP | tool `factory_log` | agent บันทึกบทสนทนาของตัวเอง |

## ทำงานอย่างไร

ทุกข้อความกลายเป็นหนึ่งบรรทัด:

```json
{"source": "codex", "session": "rollout-…", "role": "user", "text": "…", "ts": "2026-11-14T09:42:06Z", "model": "…", "cwd": "/path/to/project"}
```

เก็บเป็น `~/.noseknows/sessions/<source>/<session>.jsonl` (ตั้ง `NOSEKNOWS_HOME` เพื่อย้ายที่) การเรียก tool, ผลลัพธ์จาก tool และข้อความจาก harness ถูกตัดทิ้ง สิ่งที่เหลือจึงเป็นสิ่งที่คุณถาม และสิ่งที่ agent ตอบคุณ

รูปภาพและไฟล์ที่คุณวางในแชตก็ถูกเก็บด้วย (Claude Code และ Codex) แต่ละไฟล์ถูกบันทึกครั้งเดียวใต้ `~/.noseknows/media/` ตั้งชื่อตาม hash ของเนื้อหา และข้อความที่แนบไฟล์นั้นจะมีฟิลด์ `"media": ["ab/abcd….png"]` เพิ่มขึ้น รูปที่ agent อ่านเองผ่าน tool เช่น screenshot นับเป็นผลลัพธ์จาก tool และไม่ถูกเก็บ

## ความเป็นส่วนตัว

บทสนทนาของคุณมีโค้ด ข้อมูลลูกค้า และ key ของคุณอยู่ข้างใน ดังนั้น:

- ที่เก็บข้อมูลอยู่**นอก** repository นี้ และไม่เคยถูก commit
- ความลับรูปแบบที่พบบ่อย (API key, token, JWT, private key) ถูกแทนที่ด้วย `[REDACTED]` ตอนเก็บเข้า นี่เป็นตาข่ายกันพลาด ไม่ใช่การรับประกัน: ใช้เครื่องมือสแกนจริงก่อนแชร์หรือเอาข้อมูลไปเทรน
- รูปและไฟล์ที่วางไว้ถูกเก็บตามเดิมทุกอย่าง ไม่มีการ redact อะไรในรูป screenshot ของรหัสผ่านก็ยังเป็น screenshot ของรหัสผ่าน
- `label --yes` และ `brain learn --yes` ส่งคำขอและคำตอบที่เลือกไปยังผู้ให้บริการ AI ของ agent ที่คุณเลือก นอกจากสองคำสั่งนี้ ไม่มีส่วนไหนของเครื่องมือนี้ส่งอะไรออกไปเลย
- เก็บเฉพาะบทสนทนาที่คุณมีสิทธิ์เก็บ และ `exclude` โฟลเดอร์ที่ไม่ควรเก็บ
- ผู้ให้บริการ AI บางรายห้ามเอาผลลัพธ์จากโมเดลของเขาไปเทรนโมเดลอื่น ตรวจเงื่อนไขของบริการที่คุณใช้ก่อนเอาข้อมูลนี้ไปเทรน

## คำถามที่พบบ่อย

**มันจับ prompt ทันทีที่ฉันส่งไหม?** ไม่ มันกวาดอ่าน transcript ที่ agent บันทึกไว้อยู่แล้ว จึงควรตั้งให้ `collect` ทุกชั่วโมง ข้อดีคือไม่มี hook อยู่ใน agent ของคุณ และไม่มีอะไรพังตอน agent อัปเดต

**ทำไมเป็นไฟล์ JSONL ไม่ใช่ database?** `grep`, `jq`, pandas และเครื่องมือเทรนทุกตัวอ่านได้โดยตรง ค่อยเพิ่ม database เมื่อมี query จริงที่ต้องใช้

**ไม่มี agent ที่ฉันใช้** แหล่งข้อมูลหนึ่งแหล่งคือ glob หนึ่งตัวกับ parser ประมาณ 6 บรรทัดใน `SOURCES` ใน `factory.py` ยินดีรับ pull request และช่วยเพิ่มหนึ่งบรรทัดใน `test_factory.py` ด้วย

**รูปแบบข้อมูลคงที่ไหม?** เจ็ดฟิลด์ด้านบนคงที่ รวมถึงรายการ `media` ที่มีหรือไม่มีก็ได้ แต่รูปแบบ transcript ของ agent ไม่คงที่ และเปลี่ยนได้โดยไม่บอกล่วงหน้า ถ้าแหล่งไหนจู่ๆ เก็บอะไรไม่ได้เลย ให้เปิด issue

## เก็บ corpus อัตโนมัติและตรวจ license

นอกจากเก็บ transcript ของ agent บนเครื่องแล้ว `noseknows` ยังมี **Corpus Factory** (`corpus_factory.py`) ที่ไม่ต้องลงอะไรเพิ่ม ใช้ดึงข้อมูล ตัดตัวซ้ำ ตรวจ license และจัดระเบียบ dataset, งานวิจัยล่าสุด และ repo โอเพนซอร์ส สำหรับ **RAG** และ **Fine-tuning** แยกตามหมวด:

- **หมวด**: `rag_frontier`, `cyber_blue`, `cyber_red`, `cyber_purple`, `cyber_yellow`, `devsecops_coding`, `thai_ocr`, `thai_speech`, `thai_nlp_code`
- **ด่านตรวจ license แบบเข้มงวด**:
  - **ฟรี / ใช้เชิงพาณิชย์ได้แบบ permissive** (`MIT`, `Apache-2.0`, `CC0`, `CC-BY`, `BSD`, `NVIDIA Open Model License`) -> ส่งออกไปทั้ง `rag/<category>/chunks.jsonl` และ `finetune/<category>/sft.jsonl`
  - **ShareAlike / Copyleft** (`CC-BY-SA`, `GPL`) -> เก็บใน `rag/` (ติดธงไว้) และไม่ใส่ใน `finetune/` โดยค่าเริ่มต้น
  - **เสียเงิน / ห้ามใช้เชิงพาณิชย์ / RAIL-M / ต้องขอสิทธิ์ / ไม่ทราบ license** -> ไม่ใส่ใน pool ฟรี และบันทึกลง `to_buy/to_buy_list.jsonl` และ `to_buy/TO_BUY_LIST.md`
  - **license รายแถว**: แถวที่บอก license ของตัวเองต้องเป็นแบบฟรีด้วย จะเขียนเป็นรหัส ชื่อเต็ม หรือรายการก็ได้ ชื่อที่ไม่รู้จักถือว่าใช้ไม่ได้ และถ้าอ่านการ์ดของ dataset ไม่สำเร็จ (นอกจากไม่มีการ์ดจริง ๆ) จะข้ามไปก่อนแล้วลองใหม่รอบหน้า
- **ตัดตัวซ้ำทั้งระบบ**: canonical ID ใน SQLite, hash SHA-256 ของเนื้อหาและชื่อเรื่อง และตัวกรองข้อมูลที่ใกล้เคียงกันด้วย 3-gram Jaccard กันไม่ให้ซ้ำข้ามรอบที่ตั้งเวลาไว้ทุก 5 ชั่วโมง
- **ตรวจสิทธิ์ distillation ของ open-weight model**: ส่งออกสิทธิ์ distillation และสิทธิ์ข้อมูลสังเคราะห์เชิงพาณิชย์ที่ตรวจแล้ว (`distillation/DISTILLATION_AUDIT.md`)
- **เก็บไว้ในเครื่อง**: เลือกโฟลเดอร์ได้ด้วย `--staging-dir` หรือตัวแปร `NOSEKNOWS_STAGING`

```bash
# รันการดึงข้อมูลหนึ่งรอบ: ตัดตัวซ้ำ ผ่านด่าน license และให้สภา 10 บอตตรวจ
python3 noseknows/factory.py scrape --staging-dir ~/noseknows-corpus

# ส่งออกรายงานสิทธิ์ distillation และข้อมูลสังเคราะห์ของ open-weight model
python3 noseknows/factory.py distillation
```

## ร่วมพัฒนา

```bash
python3 test_factory.py
python3 test_corpus_factory.py
python3 test_brain.py
python3 test_web.py
python3 eval_brain.py
```

การทดสอบรันกับ home ปลอมชั่วคราว และไม่แตะข้อมูลของคุณเลย การตรวจเดียวกันนี้รันบน Linux ทุก pull request

## ย้ายมาจาก data-factory

repo นี้เคยชื่อ data-factory ของเดิมใช้ต่อได้: ถ้ามี `~/.data-factory` อยู่แล้วและยังไม่มี `~/.noseknows` จะใช้โฟลเดอร์เดิม และตัวแปร `DATA_FACTORY_...` ยังอ่านได้ ที่ต้องทำเองมีสามอย่าง:

1. รัน `python3 noseknows/factory.py install` อีกครั้ง จะลบ MCP server ชื่อเดิมให้ด้วย
2. ถ้าใช้ plugin ให้ถอนตัวเดิมแล้วติดตั้ง `noseknows@noseknows`
3. ถ้ารันบน VPS ด้วย Docker ให้โหลด `docker-compose.yml` ใหม่แล้วสั่ง `docker compose up -d` เพราะไฟล์เดิมชี้ไปโฟลเดอร์ชื่อเก่า ไฟล์ `.env` เดิมใช้ต่อได้

## License

MIT
