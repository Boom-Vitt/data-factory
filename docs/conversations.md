[← กลับหน้าแรก](../README.md)

# โรงงาน: เก็บ ค้น และส่งออกบทสนทนา

ตัวอย่างในหน้านี้ใช้คำสั่ง `noseknows` ถ้าใช้แบบ clone ให้แทนด้วย `python3 noseknows/factory.py`

## ตั้งให้เก็บเองทุกชั่วโมง

`noseknows collect` รันซ้ำได้ทุกเมื่อ ระบบจะเขียนใหม่เฉพาะ session ที่เปลี่ยนไป จึงตั้งให้รันตามเวลาได้อย่างปลอดภัย:

```bash
(crontab -l 2>/dev/null; echo "0 * * * * $(command -v noseknows) collect") | crontab -
```

บน Windows ทำแบบเดียวกันด้วย Task Scheduler (รันใน Command Prompt):

```bash
schtasks /create /sc hourly /tn noseknows /tr "%USERPROFILE%\.local\bin\noseknows.exe collect"
```

## เลือกว่าจะเก็บอะไร

กันโฟลเดอร์ไม่ให้เข้าโรงงาน เช่น งานของลูกค้า:

```bash
noseknows exclude ~/work/client-project
```

คำสั่งนี้จะลบบทสนทนาจากโฟลเดอร์นั้น (และทุกอย่างข้างใน) ที่เก็บไว้แล้ว พร้อมรูปและไฟล์ที่วางไว้ในบทสนทนาเหล่านั้น สร้างไฟล์สำหรับเทรนใหม่โดยไม่มีข้อมูลพวกนี้ และข้ามโฟลเดอร์นั้นในการ collect ทุกครั้งหลังจากนี้ `exclude` แบบไม่ระบุโฟลเดอร์จะแสดงรายการ และ `exclude FOLDER --remove` จะเอาโฟลเดอร์ออกจากรายการ รายการนี้เป็นไฟล์ธรรมดา คือ `~/.noseknows/exclude.txt`

ใช้ได้กับ agent ที่บันทึกว่าบทสนทนาเกิดในโฟลเดอร์ไหน คือ Claude Code, Codex, Gemini CLI รุ่นปัจจุบัน และรายการจาก `factory_log` (นับตามโฟลเดอร์ที่ agent เปิดอยู่) ส่วน Antigravity, Gemini CLI รุ่นเก่า, ไฟล์ export จากเว็บ และรายการ `factory_log` ที่เก็บไว้ก่อนรุ่นนี้ ไม่มีข้อมูลโฟลเดอร์ จึงกันออกด้วยวิธีนี้ไม่ได้

ถ้าไม่อยากให้หน้าโรงงานเปิดในเบราว์เซอร์ ให้ตั้ง `NOSEKNOWS_NO_OPEN=1` ให้กับ MCP server

## ให้ AI agent ติดป้ายคำขอของคุณ (ไม่บังคับ)

กฎแบบ keyword แยกได้ว่าข้อความไหนคุณพิมพ์เอง ข้อความไหนเป็นของเครื่อง แต่บอกไม่ได้ว่าคำขอนั้นทำไปเพื่ออะไร หรือคำตอบดีหรือไม่ AI agent บอกได้ คำสั่งนี้ส่งข้อความของคุณออกไปที่อื่น (มีอีกคำสั่งเดียวที่ทำแบบนี้คือ `brain learn --yes`) จึงปิดไว้จนกว่าคุณจะสั่ง:

```bash
noseknows label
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

## ใช้ผ่าน terminal

```bash
noseknows show
```

```bash
noseknows search "docker compose"
```

```bash
noseknows import ~/Downloads/chatgpt-export.zip
```

```bash
noseknows ocr ~/my-ocr-dataset
```

```bash
noseknows export
```

`ocr` ทำดัชนีทุก record `{"image": ..., "text": ...}` ในไฟล์ manifest แบบ JSONL ใต้โฟลเดอร์ เป็นคู่รูปภาพกับข้อความที่ถูกต้อง สำหรับเทรนโมเดล OCR มันบันทึกตำแหน่งของรูปแต่ละรูปแทนการคัดลอก และแยกทุกอย่างที่อยู่ใต้ path ชื่อ `test` ไว้เป็นชุดทดสอบต่างหาก

`export` เขียนไฟล์สองไฟล์ในรูปแบบแชต `messages` ที่เครื่องมือ fine-tune (MLX, Unsloth, Axolotl, llama.cpp) รับได้ หนึ่งบรรทัดคือหนึ่ง prompt พร้อมคำตอบเต็ม คำสั่งนี้รันตอนท้ายของ `collect` ทุกครั้งด้วย ไฟล์จึงเป็นปัจจุบันเสมอ

| ไฟล์ | ข้างในมีอะไร |
| --- | --- |
| `train.jsonl` | คำขอที่คุณพิมพ์เอง (ยาว 60 ตัวอักษรขึ้นไป) |
| `train_briefs.jsonl` | brief ที่ AI ตัวหนึ่งเขียนให้อีกตัว พร้อมรายงานที่ได้กลับมา แยกไว้ต่างหากเพราะทั้งสองฝั่งเขียนโดยเครื่อง |

ที่ไม่ใส่ในทั้งสองไฟล์: คำสั่งสั้นๆ ("done?", "continue"), ข้อความระหว่าง agent กับ agent, สรุป context, การเรียก OCR อัตโนมัติ และ prompt ที่ซ้ำกันเป๊ะ การคัดแยกใช้กฎแบบ keyword จึงควรสุ่มตรวจก่อนเอาไปเทรน

## ดูโรงงานกับสมองในหน้าเดียว

```bash
noseknows web
```

<p align="center"><img src="../assets/factory-brain-web.webp" alt="หน้าเว็บบนเครื่อง: โรงงานที่รับบทสนทนาจาก AI ห้าตัวอยู่ทางซ้าย เชื่อมเป็นวงจรกับสมอง 3D ทางขวาที่แต่ละจุดคือหนึ่งโน้ต (ข้อมูลตัวอย่างสมมุติ)" width="100%"></p>

เบราว์เซอร์จะเปิด `http://127.0.0.1:8766/` ให้เอง จุดสว่างหนึ่งจุดคือโน้ตหนึ่งใบ เส้นคือลิงก์และเรื่องที่โน้ตมีร่วมกัน ลากเพื่อหมุน เลื่อนล้อเพื่อซูม คลิกจุดหรือเลือกจากรายการเพื่อดูตอนต้นของโน้ตกับโน้ตที่เชื่อมกัน เพิ่มโน้ตแล้วโหลดหน้าใหม่ก็เห็นทันที เส้นประสองเส้นบอกว่าสองส่วนใช้คู่กันอย่างไร ไม่ได้แปลว่าบทสนทนาไหลเข้าสมองเอง หยุดด้วย Ctrl+C เปลี่ยน port ได้ด้วย `--port`

หน้านี้อ่านอย่างเดียว และเปิดได้จากเครื่องของคุณเท่านั้น ข้างในคือโน้ตและบทสนทนาส่วนตัว **ห้ามเอาขึ้นอินเทอร์เน็ต** ไม่ว่าผ่าน proxy หรือ tunnel ถ้าสมองอยู่บน VPS ให้ดึงโน้ตลงมาก่อนด้วยคำสั่งสำรองโน้ตใน[ตั้งไว้บน VPS](vps.md#ตั้งไว้บน-vps) แล้วเปิดจากโฟลเดอร์นั้น: `noseknows web --notes ~/brain-backup` (แบบ Docker โฟลเดอร์คือ `brain-backup` ที่ดึงลงมา)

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

> **อัปเดต PanyaForge v5:** บทสนทนา (transcripts) ที่เก็บรวบรวมไว้จะไหลเข้าสู่ **Neuro-Hippocampal Dual-Graph** และระบบ **Prospective Prefetch** ของ PanyaForge v5 โดยตรง เพื่อเชื่อมโยงความจำระยะยาวและดึงบริบทที่เกี่ยวข้องล่วงหน้าให้ตรงกับงานปัจจุบัน
> ดูรายละเอียดสถาปัตยกรรมและการทำงานเพิ่มเติมได้ที่ [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md)
