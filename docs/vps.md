[← กลับหน้าแรก](../README.md)

# ตั้งสมองไว้บน VPS

## ตั้งไว้บน VPS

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

## VPS ที่เป็น Ubuntu เปล่า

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

## VPS ที่มี Docker กับ Traefik อยู่แล้ว

Traefik ใช้ port 80 กับ 443 อยู่แล้ว จึงใช้แบบนี้แทนขั้นที่ 1 ถึง 3 ด้านบน ไม่ต้องลง Caddy และไม่ต้อง clone repo ใช้แค่ไฟล์ [`docker-compose.yml`](../docker-compose.yml) กับสองค่า: `BRAIN_HOST` คือโดเมนของคุณ และ `NOSEKNOWS_TOKEN` คือ token ถ้า VPS มีหน้าจัดการ Docker ก็วางไฟล์นี้กับสองค่าในหน้านั้นได้เลย ถ้าใช้ terminal ให้เปลี่ยน `brain.example.com` ก่อนรัน (ถ้าไม่ใช่ root และไม่ได้อยู่ในกลุ่ม `docker` ให้ใส่ `sudo` หน้า `docker` ทุกคำสั่ง):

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

## ต่อ agent เข้ากับ server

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

## Token แยกตามงาน

`NOSEKNOWS_TOKEN` คือ token ของเจ้าของ เห็นทุกอย่าง ถ้าจะให้ลูกค้าหรือทีมใช้ ให้สร้าง token คนละตัวใน `tokens.txt` ในโฟลเดอร์เก็บข้อมูลของ server (`/home/brain/.noseknows/` หรือ `/data/` ใน Docker) ตัว token ต้องยาวอย่างน้อย 32 ตัวอักษร:

```text
<token ของลูกค้า> = acme
<token ของทีม> = birch, shared
```

แต่ละ token อ่านและเขียนได้เฉพาะ scope ที่ระบุ โน้ตร่วมจะเห็นก็ต่อเมื่อใส่ `shared` ลบบรรทัดเมื่อไหร่ token นั้นใช้ไม่ได้ทันที ตั้งสิทธิ์ไฟล์เป็น `600` ด้วย ถ้ามี `tokens.txt` แต่ไม่มี token ของเจ้าของ server จะไม่ยอมเปิด

ถ้าจะค้นตามความหมายบน server ให้รัน embedding model บน server ด้วย และเพิ่มตัวแปร `NOSEKNOWS_EMBED_` ทั้งสองตัวลงใน `/etc/noseknows.env` แล้วสั่ง `sudo systemctl restart noseknows` แบบ Docker ให้ใส่ใต้ `environment` ใน `docker-compose.yml` แล้วสั่ง `docker compose up -d` (ใน container `localhost` คือตัว container เอง ไม่ใช่ VPS) จากนั้นรัน `brain build` หนึ่งครั้ง ไม่อย่างนั้นการค้นจะยังไม่ใช้ vector: บน Ubuntu ใช้ `sudo -u brain env NOSEKNOWS_EMBED_URL=... NOSEKNOWS_EMBED_MODEL=... python3 /opt/noseknows/factory.py brain build` ส่วน Docker ใช้ `docker compose exec brain python factory.py brain build`

## PanyaForge Rust VPS & Guest Tokens

For deploying the **PanyaForge** Rust server on a VPS instead of the Python server above, see the dedicated guide in [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md) and the container build in [Dockerfile.panyaforge](../Dockerfile.panyaforge).

- **Fail-closed remote hosting**: Non-loopback binds are refused unless both `PANYAFORGE_TOKEN` (owner bearer token) and `PANYAFORGE_ALLOW_REMOTE_BIND=1` are set.
- **Scoped guest tokens**: Issue per-client or per-team guest tokens restricted to specific scopes with either `ReadOnly` or `ReadWrite` permissions, keeping the owner token private.
- **Container & TLS proxy**: Build with [Dockerfile.panyaforge](../Dockerfile.panyaforge) and terminate TLS in front of the server (e.g., Caddy or Traefik); full setup and token configuration steps are documented in [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md).

> **หมายเหตุ (PanyaForge v5 — Neuro-Hippocampal & Prospective):** สำหรับ Guest Token แบบจำกัด scope ระบบเปิดให้เรียกเส้นทางอ่านอย่างปลอดภัยเฉพาะใน scope ของตน (และไม่เขียนดิสก์สำหรับ `ReadOnly`) ได้แก่ `GET /api/graph/hippo/{stats,supernodes,plasticity}`, `POST /api/graph/hippo/{query,conductance,predict-links,wave2}`, `POST /api/rag/prospective`, โมเดลเสมือน `panyaforge-hippo` / `panyaforge-prospective` และ MCP read tools (`panyaforge_hippo_graph` โหมดอ่าน, `panyaforge_prospective_prefetch`) ส่วนคำสั่งแก้ไขโครงสร้างกราฟและ plasticity อย่าง `POST /api/graph/hippo/build`, `POST /api/graph/hippo/plasticity/{train,reset}` (รวมถึง MCP action `build`, `plasticity_train`, `plasticity_reset`) สงวนไว้สำหรับสิทธิ์ผู้ดูแล (Master/Local) เท่านั้น และจะปฏิเสธ Guest Token ด้วย `403` ดูตารางสิทธิ์ฉบับเต็มได้ที่ [VPS_AND_GUEST_TOKENS.md](VPS_AND_GUEST_TOKENS.md)
