<p align="center"><img src="assets/noseknows-brain.jpg" alt="NoseKnows จมูกรู้ทุกเรื่อง: ความจำชุดเดียวที่ Claude, Codex, Gemini CLI, Hermes และ Local AI ใช้ร่วมกัน" width="100%"></p>

# NoseKnows · จมูกรู้ทุกเรื่อง

**ไทย** · [English](README.en.md)

[![test](https://github.com/Boom-Vitt/noseknows/actions/workflows/test.yml/badge.svg)](https://github.com/Boom-Vitt/noseknows/actions/workflows/test.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![macOS, Linux, Windows](https://img.shields.io/badge/os-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)
[![MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

### ความจำชุดเดียวที่ AI ทุกตัวของคุณใช้ร่วมกัน เก็บบนเครื่องคุณเอง

บอก AI ตัวหนึ่งครั้งเดียว ตัวอื่นก็รู้ด้วย ลูกค้าแต่ละรายแยกกัน และข้อมูลเก่าที่ถูกแทนแล้วจะไม่กลับมาอยู่ในคำตอบ ทั้งหมดเป็นไฟล์ `.md` บนเครื่องคุณ ใช้ได้กับ Claude Code, Codex, Gemini CLI, Claude desktop และทุกแอปที่ต่อ MCP ได้

<p align="center"><img src="assets/noseknows-demo.gif" alt="ภาพเคลื่อนไหวจำลอง: บอก Claude Code ครั้งเดียวว่างาน Birch ต้องขออนุมัติก่อน deploy แล้ว Codex ก็รู้กฎนั้นโดยไม่เห็นกฎของลูกค้าอื่น ส่วน Gemini CLI ตอบราคาล่าสุด ไม่ใช่ราคาเก่า" width="100%"></p>

## เริ่มใช้งานเร็ว

ติดตั้งด้วย [uv](https://docs.astral.sh/uv/getting-started/installation/) (หรือ `pipx install` กับ URL เดียวกัน):

```bash
uv tool install git+https://github.com/Boom-Vitt/noseknows
```

ต่อเข้ากับ AI ทุกตัวที่เจอในเครื่อง แล้วเปิด session ใหม่:

```bash
noseknows install
```

ลองบอก AI ตัวหนึ่งว่า "จำไว้ว่าฉันใช้ pnpm ไม่ใช้ npm บันทึกเป็นกฎ" แล้วเปิดอีกตัวถามว่า "จะลง package เพิ่มต้องสั่งอะไร"

รวมบทสนทนาเก่าจากทุกตัวมาไว้ที่เดียว ค้นได้ทันที:

```bash
noseknows collect
noseknows search "docker compose"
```

<details>
<summary>ไม่อยากติดตั้งอะไรเลย</summary>

ใช้แค่ standard library ของ Python clone แล้วรันได้เลย ใส่ `python3 noseknows/factory.py` แทนคำว่า `noseknows` ในทุกคำสั่ง:

```bash
git clone https://github.com/Boom-Vitt/noseknows
python3 noseknows/factory.py install
```

ใช้แค่กับ Claude Code? [ติดตั้งเป็น plugin](docs/agents.md#ติดตั้งเป็น-plugin-ของ-claude-code) ก็ได้

</details>

## ได้อะไรบ้าง

| เรื่อง | รายละเอียด |
| --- | --- |
| **กฎที่ AI เห็นตั้งแต่เปิด session** | ไม่ต้องสั่ง ไม่ต้องรอให้มันค้นเจอ ลองจริงแล้วกับ Claude Code, Codex และ Gemini CLI ([ผลและเลขรุ่น](docs/agents.md)) |
| **แยกตามลูกค้า** | โฟลเดอร์ไหนเป็นงานใคร AI ที่ทำงานในนั้นก็เห็นแค่ของงานนั้นกับของร่วม ([วิธีตั้ง](docs/brain.md#แยกความจำของลูกค้าแต่ละราย)) |
| **ข้อมูลใหม่แทนของเก่า** | ราคาใหม่เข้ามา ราคาเก่าเลิกโผล่ในคำตอบ แต่โน้ตเดิมยังอยู่ครบ |
| **ค้นแบบ GraphRAG** | หาจากคำ จากความหมาย (ถ้ามี embedding model บนเครื่อง) แล้วเดินตามลิงก์ไปโน้ตที่เกี่ยวกัน ทุกผลบอกไฟล์และบรรทัด |
| **ไฟล์ของคุณจริงๆ** | โน้ตเป็น `.md` เปิดเป็น Obsidian vault ได้ ไม่มีโน้ตไหนถูกเขียนทับ |
| **ทุกบทสนทนาอยู่ที่เดียว** | อ่าน transcript ที่ agent เขียนไว้อยู่แล้ว ไม่ต้องมี hook ค้นได้ และส่งออกไป fine-tune ได้ ([โรงงาน](docs/conversations.md)) |
| **ใช้จากหลายเครื่อง** | วางไว้บน VPS แล้วแจก token แยกตามงานได้ ([ตั้งบน VPS](docs/vps.md)) |

สมองกับโรงงานเก็บข้อมูลแยกกัน บทสนทนาไม่ได้ไหลเข้าสมองเอง คุณหรือ agent เป็นคนเลือกว่าจะบันทึกอะไร

## ดูทั้งหมดในหน้าเดียว

```bash
noseknows web
```

<p align="center"><img src="assets/factory-brain-web.webp" alt="หน้าเว็บบนเครื่อง: โรงงานที่รับบทสนทนาจาก AI ห้าตัวอยู่ทางซ้าย เชื่อมเป็นวงจรกับสมอง 3D ทางขวาที่แต่ละจุดคือหนึ่งโน้ต (ข้อมูลตัวอย่างสมมุติ)" width="100%"></p>

หนึ่งจุดคือโน้ตหนึ่งใบ ลากเพื่อหมุน คลิกเพื่ออ่าน หน้านี้อ่านอย่างเดียว เปิดได้จากเครื่องของคุณเท่านั้น และ[ห้ามเอาขึ้นอินเทอร์เน็ต](docs/conversations.md#ดูโรงงานกับสมองในหน้าเดียว)

## หยิบโน้ตถูกแค่ไหน

`eval_brain.py` ถาม 7 คำถามกับโน้ตสมมุติของลูกค้าสองราย ทั้งไทยและอังกฤษ ที่จงใจให้สับสน: ราคาเก่ากับใหม่ และกฎของคนละเจ้า

| | เจอโน้ตที่ถูก | มีโน้ตที่ไม่ควรเห็นหลุดมา |
| --- | --- | --- |
| ค้นคำธรรมดา | 86% | 86% |
| NoseKnows | 100% | 0% |

ชุดนี้เล็กและเขียนขึ้นเอง ใช้กันของพังมากกว่าใช้โฆษณา ถ้าอยากรู้ผลกับงานจริง [วัดกับโน้ตของคุณเอง](docs/brain.md#เช็กว่าสมองหยิบโน้ตถูกไหม)

## คู่มือ

| หน้า | มีอะไร |
| --- | --- |
| [ต่อ agent ของคุณ](docs/agents.md) | Claude Code, Codex, Gemini CLI, Claude desktop, plugin และ MCP client อื่น |
| [สมอง AI](docs/brain.md) | เพิ่มและค้นโน้ต, scope, กฎและบทเรียน, graph, ค้นตามความหมาย |
| [โรงงาน](docs/conversations.md) | เก็บบทสนทนาอะไรบ้าง, กันโฟลเดอร์, ติดป้าย, ส่งออกไปเทรน |
| [ตั้งไว้บน VPS](docs/vps.md) | Ubuntu กับ Caddy หรือ Docker กับ Traefik, token แยกตามงาน |
| [Corpus และ license](docs/corpus.md) | เครื่องมือแยกต่างหากสำหรับรวบรวม dataset ที่ใช้ได้ถูกต้อง |

## ความเป็นส่วนตัว

บทสนทนาของคุณมีโค้ด ข้อมูลลูกค้า และ key ของคุณอยู่ข้างใน ดังนั้น:

- ที่เก็บข้อมูลอยู่**นอก** repository นี้ และไม่เคยถูก commit
- ความลับรูปแบบที่พบบ่อย (API key, token, JWT, private key) ถูกแทนที่ด้วย `[REDACTED]` ตอนเก็บเข้า นี่เป็นตาข่ายกันพลาด ไม่ใช่การรับประกัน: ใช้เครื่องมือสแกนจริงก่อนแชร์หรือเอาข้อมูลไปเทรน
- รูปและไฟล์ที่วางไว้ถูกเก็บตามเดิมทุกอย่าง ไม่มีการ redact อะไรในรูป screenshot ของรหัสผ่านก็ยังเป็น screenshot ของรหัสผ่าน
- `label --yes` และ `brain learn --yes` ส่งคำขอและคำตอบที่เลือกไปยังผู้ให้บริการ AI ของ agent ที่คุณเลือก นอกจากนี้จะมีแค่ embedding server ที่คุณตั้งเอง ซึ่งได้รับข้อความในโน้ตกับคำถาม จึงควรเป็นเครื่องของคุณเอง
- เก็บเฉพาะบทสนทนาที่คุณมีสิทธิ์เก็บ และ `exclude` โฟลเดอร์ที่ไม่ควรเก็บ
- ผู้ให้บริการ AI บางรายห้ามเอาผลลัพธ์จากโมเดลของเขาไปเทรนโมเดลอื่น ตรวจเงื่อนไขของบริการที่คุณใช้ก่อนเอาข้อมูลนี้ไปเทรน

## คำถามที่พบบ่อย

**มันจับ prompt ทันทีที่ฉันส่งไหม?** ไม่ มันกวาดอ่าน transcript ที่ agent บันทึกไว้อยู่แล้ว จึงควรตั้งให้ `collect` ทุกชั่วโมง ข้อดีคือไม่มี hook อยู่ใน agent ของคุณ และไม่มีอะไรพังตอน agent อัปเดต

**ทำไมเป็นไฟล์ JSONL ไม่ใช่ database?** `grep`, `jq`, pandas และเครื่องมือเทรนทุกตัวอ่านได้โดยตรง ค่อยเพิ่ม database เมื่อมี query จริงที่ต้องใช้

**ไม่มี agent ที่ฉันใช้** แหล่งข้อมูลหนึ่งแหล่งคือ glob หนึ่งตัวกับ parser ประมาณ 6 บรรทัดใน `SOURCES` ของ `factory.py` ยินดีรับ pull request และช่วยเพิ่มหนึ่งบรรทัดใน `test_factory.py` ด้วย

**รูปแบบข้อมูลคงที่ไหม?** เจ็ดฟิลด์ใน[รูปแบบที่เก็บ](docs/conversations.md#ทำงานอย่างไร)คงที่ รวมถึงรายการ `media` ที่มีหรือไม่มีก็ได้ แต่รูปแบบ transcript ของ agent ไม่คงที่ และเปลี่ยนได้โดยไม่บอกล่วงหน้า ถ้าแหล่งไหนจู่ๆ เก็บอะไรไม่ได้เลย ให้เปิด issue

**เคยใช้ตอนชื่อ data-factory** ของเดิมใช้ต่อได้: ถ้ามี `~/.data-factory` อยู่แล้วและยังไม่มี `~/.noseknows` จะใช้โฟลเดอร์เดิม และตัวแปร `DATA_FACTORY_...` ยังอ่านได้ ที่ต้องทำเองมีสามอย่าง:

1. รัน `noseknows install` อีกครั้ง จะลบ MCP server ชื่อเดิมให้ด้วย
2. ถ้าใช้ plugin ให้ถอนตัวเดิมแล้วติดตั้ง `noseknows@noseknows`
3. ถ้ารันบน VPS ด้วย Docker ให้โหลด `docker-compose.yml` ใหม่แล้วสั่ง `docker compose up -d` เพราะไฟล์เดิมชี้ไปโฟลเดอร์ชื่อเก่า ไฟล์ `.env` เดิมใช้ต่อได้

## ร่วมพัฒนา

ยินดีรับ issue และ pull request ทั้งภาษาไทยและอังกฤษ เริ่มที่ [CONTRIBUTING.md](CONTRIBUTING.md) ส่วนช่องโหว่ความปลอดภัยดู [SECURITY.md](SECURITY.md)

## License

[MIT](LICENSE) โดย [BoomBigNose](https://github.com/Boom-Vitt)
