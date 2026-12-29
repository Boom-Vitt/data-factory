[← กลับหน้าแรก](../README.md)

# สมอง AI (Second Brain)

ตัวอย่างในหน้านี้ใช้คำสั่ง `noseknows` ถ้าใช้แบบ clone ให้แทนด้วย `python3 noseknows/factory.py`

คลังความรู้กลางของสิ่งที่คุณรู้: โน้ต การตัดสินใจ ผู้คน และความเชื่อมโยงระหว่างกัน noseknows เก็บไว้เป็น Markdown ธรรมดาบนดิสก์ของคุณเอง และให้ agent ทุกตัวที่คุณใช้ ค้นและเพิ่มโน้ตได้ด้วยวิธีเดียวกัน

- **ไฟล์ `.md` ธรรมดา** โน้ตอยู่ใน `~/.noseknows/brain/notes` เปิดโฟลเดอร์นี้เป็น Obsidian vault ได้ แก้โน้ตด้วย editor ไหนก็ได้ และสำรองได้เหมือนโฟลเดอร์ทั่วไป
- **ค้นแบบ GraphRAG** การค้นจะหา passage (ท่อนข้อความ) จากตัวอักษร (และจากความหมาย ถ้าคุณรัน embedding model บนเครื่อง) แล้วตาม `[[links]]`, `#tags` และ relation ที่ตั้งชื่อไว้ ไปยัง passage ที่เชื่อมกัน แต่ละ passage กลับมาพร้อมชื่อไฟล์ เลขบรรทัด และลิงก์ที่พามาถึง สมองส่งหลักฐานกลับมา ส่วน agent ของคุณเป็นคนเขียนคำตอบ
- **ไม่มีโมเดลไหนสร้าง graph** ลิงก์ แท็ก หัวข้อ และ frontmatter เป็นตัวสร้าง agent ที่บันทึกโน้ตจะใส่ entity (สิ่งที่ถูกพูดถึง เช่น คนหรือโปรเจกต์) และ relation ที่มันสังเกตเห็นเพิ่มเข้าไป
- **โน้ตคือต้นฉบับ** ดัชนี (index) เป็นไฟล์ SQLite ไฟล์เดียวที่สร้างจากโน้ต ลบทิ้งแล้วรัน `brain build` ก็ได้คำตอบเหมือนเดิม โน้ตที่คุณแก้เองจะถูกอ่านในการค้นครั้งถัดไป

## ใช้ผ่าน terminal

นำโน้ตที่มีอยู่แล้วเข้ามา: ไฟล์ `.md` หรือ `.txt` ไฟล์เดียว หรือทั้งโฟลเดอร์ รวมถึง Obsidian vault

```bash
noseknows brain add my-notes
```

```text
4 notes from /home/you/my-notes: 4 copied, 0 already in the brain
Indexed 4 notes: 5 passages, 6 entities, 9 edges. No embedding backend is set, so search uses FTS + graph.
Notes: /home/you/.noseknows/brain/notes
```

ไฟล์จะถูกคัดลอกเข้ามา ไม่ใช่ย้าย และโน้ตที่มีอยู่ในสมองแล้วจะไม่ถูกเขียนทับ โฟลเดอร์ซ่อนอย่าง `.obsidian` จะถูกข้าม ถ้าในโฟลเดอร์มี `scopes/<ชื่อ>/` โน้ตข้างในจะยังเป็นของงานนั้น

ถ้าจะกู้สมองจากโฟลเดอร์สำรอง ไม่ต้องใช้ `brain add` ให้คัดลอกเนื้อในกลับไปที่ `~/.noseknows/brain/notes` ตรงๆ path จะเหมือนเดิม กฎและ `supersedes` จึงใช้ได้ต่อ

```bash
noseknows brain search "Who do I talk to about the Falcon flight software?"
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
noseknows brain graph "Kestrel Engine"
```

```text
Kestrel Engine: note my-notes/Kestrel Engine.md, 2 edges
  Kestrel Engine -links_to-> Mira Okafor     my-notes/Kestrel Engine.md:3
  Project Falcon -links_to-> Kestrel Engine  my-notes/Project Falcon.md:6
```

`brain graph` แบบไม่ใส่ชื่อ จะแสดง entity ที่เชื่อมโยงมากที่สุด `brain build` สร้างดัชนีใหม่จากโน้ต ให้รันหลังเปลี่ยนการตั้งค่า embedding ด้านล่าง

## สั่ง agent ได้เลย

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

## แยกความจำของลูกค้าแต่ละราย

โน้ตใน `notes/scopes/<ชื่อ>/` ใช้เฉพาะงานนั้น โน้ตที่เหลือใช้ร่วมทุกงาน บอกว่าโฟลเดอร์ไหนเป็นงานอะไรใน `~/.noseknows/scopes.txt` แล้ว agent ที่ทำงานในโฟลเดอร์นั้นจะได้ scope เองโดยไม่ต้องสั่ง (ถ้าซ้อนกัน โฟลเดอร์ที่ลึกที่สุดชนะ):

```text
~/work/acme = acme
~/work/birch = birch
```

- ถามในงาน birch จะไม่เห็นโน้ต ลิงก์ หรือบทสนทนาของ acme (ข้อความที่พิมพ์จากโฟลเดอร์ที่ไม่มี scope นับเป็นของงานก่อนหน้าในบทสนทนาเดียวกัน) ถ้าไม่มี scope จะเห็นแค่โน้ตร่วม และได้รู้แค่ชื่อ scope อื่นที่มีคำตรงกัน
- บทสนทนาจาก Antigravity, Gemini CLI รุ่นเก่า และเว็บไม่ได้บันทึกโฟลเดอร์ไว้ จึงแยกไม่ได้และนับเป็นของร่วม
- scope กันการหยิบผิด ไม่ใช่กำแพงความปลอดภัย: agent บนเครื่องคุณขอดู scope อื่นได้ถ้าระบุชื่อ ถ้าจะให้คนอื่นใช้ ให้ใช้ [token แยกตามงาน](vps.md#token-แยกตามงาน)

## กฎ บทเรียน และข้อมูลที่เปลี่ยนไป

- **กฎ** (`type: rule`) แสดงให้ agent เห็นทุกครั้งที่เริ่มงาน ไม่ต้องรอให้ค้นเจอ กฎใน vault ที่คุณนำเข้ามาทั้งโฟลเดอร์จะไม่ถูกใช้เป็นคำสั่ง
- **บทเรียน** (`type: lesson`) แสดงข้อเดียวที่ใกล้งานที่สุด
- **ข้อมูลใหม่แทนของเก่า** ใส่ `supersedes` เป็น path ของโน้ตเก่า โน้ตเก่าจะไม่ถูกแก้และไม่ถูกค้นเจออีก ลบโน้ตใหม่เมื่อไหร่ ของเก่าก็กลับมา
- **ที่มา** ใส่ `source` กับ `quote` แล้ว NoseKnows จะเช็กว่ามีคำพูดนั้นในบทสนทนาจริง ถ้าไม่มีจะไม่บันทึก และบอกว่าคุณพูดเองหรือ AI เป็นคนพูด
- ถ้าย้ายหรือเปลี่ยนชื่อไฟล์โน้ตเก่า ให้แก้ path ใน `supersedes` ตาม ไม่อย่างนั้นของเก่าจะกลับมา
- โน้ตแนว "ไม่ต้องถามก่อน" บันทึกเป็นของร่วมไม่ได้ และโน้ตไม่เคยแทนการอนุมัติของคุณเรื่องจ่ายเงิน ลบ ส่ง เผยแพร่ หรือ deploy

## เรียนจากตอนที่คุณแก้ agent

```bash
noseknows brain learn
```

คำสั่งนี้หาจุดที่คุณแก้ agent ("ไม่ใช่", "บอกแล้วว่า", "don't…") แล้วบอกว่าจะส่งอะไร โดยยังไม่ส่ง เติม `--yes` เพื่อให้ agent CLI ของคุณร่างเป็นกฎหรือบทเรียน ร่างที่ไม่มีคำพูดจริงของคุณรองรับจะถูกทิ้ง ที่เหลือรอให้คุณอนุมัติทีละข้อ:

```bash
noseknows brain review
```

## เช็กว่าสมองหยิบโน้ตถูกไหม

เขียนคำถามจากงานจริงลงไฟล์ บรรทัดละข้อ แล้วรัน `python3 noseknows/eval_brain.py cases.jsonl` (ไฟล์นี้อยู่ใน repo จึงต้อง clone มาก่อน) จะได้สัดส่วนที่เจอโน้ตถูก และที่มีโน้ตต้องห้ามหลุดมา เทียบกับการค้นคำธรรมดา:

```json
{"q": "แพ็กเกจ Pro ราคาเท่าไร", "scope": "acme", "want": ["Price 2027.md"], "not": ["Price.md"]}
```

## อะไรสร้าง graph

| ในโน้ต | กลายเป็น |
| --- | --- |
| `[[Note]]`, `[[Note\|label]]`, `[[Note#Heading]]` | edge `links_to` จาก passage นั้นไปยังโน้ตชื่อ `Note` (จับคู่จากชื่อไฟล์ เหมือนที่ Obsidian ทำ) |
| `#tag` ในข้อความ, `tags:` ใน frontmatter | edge `tagged` |
| `entities:` ใน frontmatter | edge `mentions` จากทุก passage ที่เอ่ยชื่อ entity นั้น |
| `relations:` ใน frontmatter, `"A -> relation -> B"` | edge ระหว่าง entity สองตัวนั้น |
| หัวข้อ (heading) | ขอบเขตของ passage: แต่ละ section คือหนึ่ง passage และโน้ต `contains` passage เหล่านั้น |

การค้นเริ่มจาก passage ที่ตรงกับคำถาม ข้าม entity ได้ไม่เกินสองตัว และให้คะแนนแต่ละ hop เป็นครึ่งหนึ่งของ hop ก่อนหน้า

## ค้นตามความหมาย (ไม่บังคับ)

การค้นด้วยตัวอักษรหาเจอแค่คำที่ตรงกัน ถ้าจะหา passage ที่ความหมายเดียวกันแต่ใช้คำต่างกันด้วย ให้รัน embedding model (โมเดลที่แปลงข้อความเป็นตัวเลขตามความหมาย) บนเครื่อง ผ่าน endpoint `/v1/embeddings` ที่เข้ากันได้กับ OpenAI: [Ollama](https://ollama.com), LM Studio และ `llama-server` ของ llama.cpp ทำได้ทั้งหมด ตัวอย่างกับ Ollama:

```bash
ollama pull bge-m3
export NOSEKNOWS_EMBED_URL=http://localhost:11434/v1/embeddings
export NOSEKNOWS_EMBED_MODEL=bge-m3
noseknows brain build
```

LM Studio ให้ endpoint เดียวกันที่ `http://localhost:1234/v1/embeddings` ใช้ชื่อ embedding model ตามที่มันแสดง จากนั้นบรรทัดแรกของ `brain build` จะลงท้ายด้วย `..., 5 vectors from bge-m3.` และผลการค้นจะขึ้นต้นด้วย `vectors + FTS + graph`

`brain build` บันทึก URL และโมเดลไว้ในดัชนี ดังนั้น MCP server ซึ่ง agent เปิดขึ้นมาโดยไม่มีตัวแปรจาก shell ของคุณ ก็จะ embed คำถามด้วยโมเดลเดียวกัน ตัวแปรที่ตั้งไว้จะใช้แทนค่าที่บันทึกไว้ vector จากโมเดลหนึ่งจะไม่ถูกเทียบกับของอีกโมเดล: หลังเปลี่ยนโมเดล ให้รัน `brain build` ถ้า embedding server ล่ม การค้นจะกลับไปใช้ FTS + graph และบอกไว้ในบรรทัดแรก passage จะถูก embed ครั้งเดียวและเก็บไว้ตามเนื้อหา การสร้างใหม่จึง embed เฉพาะส่วนที่เปลี่ยน

ภาษาไทยเขียนติดกันโดยไม่เว้นวรรคระหว่างคำ การค้นด้วยตัวอักษรจึงตัดภาษาไทยเป็นชิ้นละสามตัวอักษรที่ซ้อนกัน embedding model หลายภาษาอย่าง `bge-m3` ช่วยได้มากที่สุดในกรณีนี้

## เก็บไว้ที่ไหน

```text
~/.noseknows/brain/
  notes/      your notes, one .md file each: an Obsidian vault, and the source of truth
  index.db    passages, vectors, full-text index, graph nodes and edges, all rebuilt from notes/
  index.lock  empty lock file; safe to delete when nothing has the brain open
```

`notes/` คือโน้ตของคุณ ไฟล์ `.md` ละหนึ่งโน้ต เปิดเป็น Obsidian vault ได้ และเป็นต้นฉบับจริง ส่วน `index.db` เก็บ passage, vector, ดัชนีค้นข้อความ และ node กับ edge ของ graph ทั้งหมดนี้สร้างใหม่จาก `notes/` ได้

`NOSEKNOWS_HOME` ย้ายสมองไปพร้อมกับที่เก็บข้อมูลส่วนอื่น ไฟล์ `graph_vector.db` ที่คุณมีจากเครื่องมืออื่นจะไม่ถูกเปิดเลย

ถ้าจะลบสมอง ให้ลบ `~/.noseknows/brain` ถ้าจะเก็บโน้ตไว้และลบแค่ดัชนี ให้ลบ `index.db`

## ความเป็นส่วนตัวของสมอง

- สมองไม่ส่งอะไรออกไปไหนเอง เมื่อตั้ง `NOSEKNOWS_EMBED_URL` ไว้ หรือ `brain build` บันทึกไว้ ข้อความในโน้ตและคำถามจะถูกส่งไปที่ server นั้น จึงควรชี้ไปที่ server บนเครื่องของคุณเอง ถ้าจะหยุด ให้ยกเลิกตัวแปรและลบ `index.db`
- `brain_save` และ `brain add` แทนที่ความลับรูปแบบที่พบบ่อยด้วย `[REDACTED]` ตอนเก็บเข้า โดยมีข้อจำกัดตามที่เขียนไว้ใน[ความเป็นส่วนตัวและความปลอดภัย](../README.md#ความเป็นส่วนตัวและความปลอดภัย) ไฟล์ที่คุณนำเข้าจะไม่ถูกแก้
- `mcp --http` เอาโน้ตของคุณขึ้นเครือข่าย: ใครก็ตามที่มี token อ่านและแก้โน้ตได้ ใช้ HTTPS ใช้ token ที่ยาวและสุ่ม และเปลี่ยน token ใหม่ทันทีถ้าหลุด วิธีเปลี่ยน: แก้ `/etc/noseknows.env` แล้วสั่ง `sudo systemctl restart noseknows` แบบ Docker แก้ `.env` แล้วสั่ง `docker compose up -d` (ถ้าสั่งแค่ `docker compose restart` token เดิมจะยังใช้ได้)
- agent บันทึกทุกอย่างที่ถูกสั่งให้จำ เปิดดูโฟลเดอร์โน้ตเป็นระยะ เหมือนโฟลเดอร์อื่นที่เครื่องมือของคุณเขียนลงไป

## PanyaForge Rust Beyond-Paper Interop

PanyaForge's Rust knowledge engine interoperates with the NoseKnows Markdown vault (`~/.noseknows/brain/notes/`) via bidirectional Markdown sync so both tools share notes, wikilinks, tags, and frontmatter:

- `brain ingest-noseknows`: imports NoseKnows Markdown notes and frontmatter into the PanyaForge Rust brain store.
- `brain export-noseknows`: exports PanyaForge brain entries back to NoseKnows-compatible Markdown so `notes/` remains an editable vault.
- Architecture & Rust beyond-paper design: [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md)
- Second Brain MCP tools & workflows: [SECOND_BRAIN_MCP.md](SECOND_BRAIN_MCP.md)
- VPS hosting & guest token access: [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md)

## ความสามารถเพิ่มเติมใน PanyaForge v5 (Neuro-Hippocampal)

เมื่อใช้งานสมองร่วมกับเอนจิน PanyaForge v5 สามารถใช้ความสามารถด้านกราฟความจำและ RAG รุ่นใหม่เพิ่มเติมจากคำสั่งพื้นฐานได้ดังนี้:

- **Neuro-Hippocampal Dual-Graph (`graph hippo-query --conductance --as-of --wave2`)** — ค้นคืนความจำผ่านโครงสร้างกราฟคู่แบบฮิปโปแคมปัส รองรับการถ่วงน้ำหนักด้วย conductance การย้อนดูสถานะความรู้ ณ ช่วงเวลาที่กำหนด (`--as-of`) และการขยายผลรอบสอง (`--wave2`)
- **CA3 Latent Link Prediction (`graph predict-links`)** — ทำนายความเชื่อมโยงแฝงระหว่างโน้ตหรือ entity ที่ยังไม่ได้เชื่อมกันโดยตรง
- **Hebbian Plasticity (`graph plasticity`)** — ปรับน้ำหนักเส้นเชื่อมในกราฟตามรูปแบบการใช้งานและการถูกเรียกคืนร่วมกัน เพื่อให้เส้นทางความรู้ที่ถูกใช้บ่อยเด่นขึ้น
- **Prospective Prefetch (`rag prospective`)** — ดึงและเตรียมบริบทที่คาดว่าจะต้องใช้ล่วงหน้าสำหรับการค้นคืนแบบ RAG

อ่านรายละเอียดสถาปัตยกรรมเพิ่มเติมได้ที่ [BEYOND_PAPER_ARCHITECTURE.md](BEYOND_PAPER_ARCHITECTURE.md)
