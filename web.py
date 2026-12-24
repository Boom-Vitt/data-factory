"""The factory and the brain in 3D, side by side in one scene, on a small web server for this computer only.

  factory.py web                    open http://127.0.0.1:8766/
  factory.py web --notes FOLDER     draw the notes in FOLDER instead, e.g. a backup of a brain on a VPS

The notes and conversations are private, so it listens on 127.0.0.1 and nowhere else, answers only GET and HEAD for the
routes in serve(), and writes nothing: every load reads the store and the notes as they are. The pages load nothing
from outside, and their Content-Security-Policy lets no script run but their own.
"""
import base64, hashlib, html, json, os, shlex, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import brain
import factory

# the factory page's words in Thai: those that fill it, then those in its template
THAI = {
    "nothing collected yet": "ยังไม่ได้เก็บอะไร", "{n:,} messages": "{n:,} ข้อความ", "{n:,} messages stored": "เก็บไว้ {n:,} ข้อความ",
    "Training pairs": "คู่ข้อมูลเทรน", "{n:,} ready": "พร้อมใช้ {n:,} คู่", "{n} AI agent": "AI {n} ตัว", "{n} AI agents": "AI {n} ตัว",
    "(no prompt)": "(ไม่มีคำถาม)", "No conversations yet.": "ยังไม่มีบทสนทนา",
    "Nothing collected yet. Run: factory.py collect": "ยังไม่ได้เก็บอะไร รันคำสั่ง factory.py collect",
    " It also indexes {n:,} images with their correct text for OCR training.": " มีรูปพร้อมข้อความที่ถูกต้องสำหรับเทรน OCR อีก {n:,} รูป",
    " {n:,} images and files you pasted into chats are kept too.": " และเก็บรูปกับไฟล์ที่คุณวางในแชตไว้ {n:,} ไฟล์",
    "An AI agent has labelled {n:,} of your typed requests by task, difficulty and answer quality.":
        "AI ติดป้ายคำขอที่คุณพิมพ์ไว้แล้ว {n:,} ข้อ ตามประเภทงาน ความยาก และคุณภาพคำตอบ",
    "None of your requests are labelled yet; <code>factory.py label</code> shows what labelling would send, and sends nothing.":
        "ยังไม่มีคำขอที่ติดป้าย <code>factory.py label</code> จะแสดงว่าต้องส่งอะไรบ้าง โดยยังไม่ส่งอะไรออกไป",
    "Ready now": "พร้อมใช้", "Needs preparation": "ต้องเตรียมข้อมูลก่อน", "Needs more examples": "ต้องมีตัวอย่างเพิ่ม",
    "Not collected yet": "ยังไม่ได้เก็บ", "Not recommended": "ไม่แนะนำ",
    "{have:,} examples; {target:,} is enough": "มี {have:,} ตัวอย่าง ({target:,} ก็พอ)", "{have:,} of {target:,} examples": "มี {have:,} จาก {target:,} ตัวอย่าง",
    "{n:,} messages to search": "ค้นได้ {n:,} ข้อความ",
    "Search everything you ever asked": "ค้นทุกเรื่องที่เคยถาม",
    "Find any past question or answer by meaning, in Thai or English.": "หาคำถามหรือคำตอบเก่าตามความหมาย ทั้งไทยและอังกฤษ",
    "Use BGE-M3 or SEA-Embedding as they are": "ใช้ BGE-M3 หรือ SEA-Embedding ได้เลย",
    "No training. Index the store with an embedding model and search it.": "ไม่ต้องเทรน ทำดัชนีด้วย embedding model แล้วค้นได้",
    "A test to judge any model before you switch": "ชุดทดสอบไว้ตัดสินโมเดลก่อนเปลี่ยน",
    "Your own real requests, replayed on a candidate model, show whether it is good enough for you.": "เอาคำขอจริงของคุณไปถามโมเดลใหม่ แล้วดูว่าดีพอสำหรับคุณไหม",
    "Works with any model": "ใช้ได้กับทุกโมเดล", "Set 200 varied requests aside and never train on them.": "แยกคำขอที่หลากหลายไว้ 200 ข้อ และอย่าเอาไปเทรน",
    "Send easy prompts to a cheap model": "ส่งคำถามง่ายไปให้โมเดลราคาถูก",
    "A tiny model reads each prompt and decides whether it needs the expensive model at all.": "โมเดลจิ๋วอ่านคำถาม แล้วตัดสินว่าต้องใช้โมเดลแพงหรือไม่",
    "Start from Gemma 4 E2B, the smallest current Gemma, as a classifier": "เริ่มจาก Gemma 4 E2B ซึ่งเป็น Gemma ตัวเล็กที่สุด ใช้เป็นตัวจำแนก",
    "Label each prompt easy or hard. A large model can label them in one pass.": "ติดป้ายว่าคำถามง่ายหรือยาก ให้โมเดลใหญ่ทำรอบเดียวได้",
    "Write reports in your format": "เขียนรายงานในรูปแบบของคุณ",
    "Turn a task brief into a structured findings report in the style your agents already use.": "เปลี่ยนโจทย์งานเป็นรายงานผลที่มีโครงสร้าง ตามแบบที่ AI ของคุณใช้อยู่",
    "Start from Qwen3.5-9B or Gemma 4 12B with LoRA. For speed: Nemotron 3.5 Lightning (3B active)": "เริ่มจาก Qwen3.5-9B หรือ Gemma 4 12B ด้วย LoRA ถ้าเน้นเร็วใช้ Nemotron 3.5 Lightning (3B active)",
    "This teaches the format, not the investigation: the tool use behind each report is not stored.": "สอนได้แค่รูปแบบ ไม่ใช่วิธีสืบค้น เพราะไม่ได้เก็บการใช้ tool เบื้องหลังรายงาน",
    "Summarise long sessions": "สรุปบทสนทนายาว",
    "Compress a long conversation into the short summary an agent needs to carry on.": "ย่อบทสนทนายาวให้เหลือสรุปสั้นที่ AI ใช้ทำงานต่อได้",
    "Start from Gemma 4 E4B or Qwen3.5-9B with LoRA": "เริ่มจาก Gemma 4 E4B หรือ Qwen3.5-9B ด้วย LoRA",
    "Link each stored summary to the conversation it summarises.": "จับคู่สรุปแต่ละอันกับบทสนทนาต้นทาง",
    "A Thai assistant in your own words": "ผู้ช่วยภาษาไทยในแบบของคุณ",
    "Answers Thai requests the way you ask and the way you like them answered.": "ตอบคำขอภาษาไทยตามวิธีที่คุณถาม และแบบที่คุณชอบ",
    "Start from Qwen3.5-9B or Gemma 4 12B with LoRA": "เริ่มจาก Qwen3.5-9B หรือ Gemma 4 12B ด้วย LoRA",
    "Keep collecting, and import your ChatGPT and Gemini history.": "เก็บต่อไปเรื่อยๆ และนำเข้าประวัติจาก ChatGPT กับ Gemini",
    "Read Thai text from images (OCR)": "อ่านข้อความไทยจากรูป (OCR)",
    "A small vision model that replaces paid OCR calls. The factory saw {n:,} of them.": "โมเดลอ่านภาพตัวเล็ก ใช้แทน OCR ที่ต้องจ่ายเงิน โรงงานเจอการเรียกแบบนี้ {n:,} ครั้ง",
    "Start from Typhoon OCR2 (2B) or dots.mocr with LoRA. Smaller: PaddleOCR-VL-1.6 (0.9B) or Nemotron 3.5 Parse (0.6B); test their Thai first":
        "เริ่มจาก Typhoon OCR2 (2B) หรือ dots.mocr ด้วย LoRA ตัวเล็กกว่านั้นมี PaddleOCR-VL-1.6 (0.9B) กับ Nemotron 3.5 Parse (0.6B) แต่ให้ทดสอบภาษาไทยก่อน",
    "{n:,} more pairs are held out as a test set. Never train on those.": "แยกไว้เป็นชุดทดสอบอีก {n:,} คู่ อย่าเอาไปเทรน",
    "Index a folder of images and their correct text: factory.py ocr FOLDER": "ทำดัชนีโฟลเดอร์รูปพร้อมข้อความที่ถูกต้อง: factory.py ocr FOLDER",
    "Thai speech to text": "ถอดเสียงพูดภาษาไทย", "Transcribe Thai speech and dialects without a paid service.": "ถอดเสียงภาษาไทยและภาษาถิ่นโดยไม่ต้องจ่ายค่าบริการ",
    "Start from Typhoon ASR Real-time (115M) or Typhoon Whisper Turbo; Typhoon Isan for the Isan dialect": "เริ่มจาก Typhoon ASR Real-time (115M) หรือ Typhoon Whisper Turbo ถ้าเป็นภาษาอีสานใช้ Typhoon Isan",
    "Add audio clips together with their correct transcripts.": "เพิ่มไฟล์เสียงพร้อมข้อความถอดเสียงที่ถูกต้อง",
    "Replace your coding agent": "แทนที่ AI เขียนโค้ดของคุณ",
    "A local model that edits code and runs tools the way Claude Code or Codex does.": "โมเดลบนเครื่องที่แก้โค้ดและใช้ tool ได้แบบ Claude Code หรือ Codex",
    "Tool calls are not stored, and no model you can host yourself matches these agents yet.": "ไม่ได้เก็บการเรียก tool ไว้ และยังไม่มีโมเดลที่รันเองได้ตัวไหนเทียบเท่า",
    "<b>ChatGPT:</b> ask for your data export in its settings, then run <code>python3 {me} import export.zip</code>":
        "<b>ChatGPT:</b> ขอไฟล์ export ข้อมูลในหน้าตั้งค่า แล้วรัน <code>python3 {me} import export.zip</code>",
    "<b>Claude chat:</b> export your data in its settings, then run <code>python3 {me} import conversations.json</code>":
        "<b>Claude chat:</b> export ข้อมูลในหน้าตั้งค่า แล้วรัน <code>python3 {me} import conversations.json</code>",
    "<b>Grok, Cowork and others:</b> connect this factory to them as an MCP server and ask them to save each answer with <code>factory_log</code>":
        "<b>Grok, Cowork และตัวอื่น:</b> ต่อโรงงานนี้เป็น MCP server แล้วสั่งให้บันทึกทุกคำตอบด้วย <code>factory_log</code>",
    "Every agent this factory knows about is already sending conversations in.": "AI ทุกตัวที่โรงงานรู้จักส่งบทสนทนาเข้ามาแล้ว",
}
WORDS = {
    '<html lang="en">': '<html lang="th">', "</style>":  # condensed Latin faces have no Thai letters, and their tight lines cut the tone marks
        'h1,h2,h3,.tag b,.n,.chip{font-family:system-ui,-apple-system,"Sukhumvit Set",Thonburi,"Leelawadee UI","Noto Sans Thai",sans-serif}h1{line-height:1.5}.tag:last-child b{line-height:1.7}</style>',
    "RelativeTimeFormat('en'": "RelativeTimeFormat('th'", "<h1>data-factory</h1>": "<h1>โรงงานข้อมูล</h1>",
    "Your factory holds __SESSIONS__ conversations (__MESSAGES__ messages) from __NSOURCES__, and has packed __PAIRS__ question-and-answer pairs for training.":
        "โรงงานของคุณมี __SESSIONS__ บทสนทนา (__MESSAGES__ ข้อความ) จาก __NSOURCES__ และแพ็กคู่ถามตอบสำหรับเทรนไว้แล้ว __PAIRS__ คู่",
    "Updated __NOW__. Everything on this page stays on your computer.": "อัปเดต __NOW__ ทุกอย่างในหน้านี้อยู่บนเครื่องของคุณเท่านั้น",
    "3D factory floor: each AI agent is a machine sending crates of conversations into the factory, which ships training pairs. The same numbers are in the tables below.":
        "พื้นโรงงาน 3 มิติ: AI แต่ละตัวคือเครื่องจักรที่ส่งลังบทสนทนาเข้าโรงงาน และโรงงานส่งออกเป็นคู่ข้อมูลสำหรับเทรน ตัวเลขเดียวกันอยู่ในตารางด้านล่าง",
    "Each machine is one AI agent: taller means more messages, a faster belt means a busier agent. Drag the floor to look around.":
        "เครื่องจักรหนึ่งเครื่องคือ AI หนึ่งตัว ยิ่งสูงยิ่งมีข้อความมาก สายพานยิ่งเร็วยิ่งใช้งานบ่อย ลากพื้นเพื่อหมุนดูรอบๆ",
    ">Turn left<": ">หมุนซ้าย<", ">Turn right<": ">หมุนขวา<", ">Reset view<": ">มุมเริ่มต้น<",
    "What you can train with this data": "ข้อมูลนี้เอาไปเทรนอะไรได้บ้าง",
    "Counted from your own conversations. The bar shows how many examples you have against a sensible minimum. Fine-tuning needs a GPU; searching and testing do not.":
        "นับจากบทสนทนาของคุณเอง แถบแสดงจำนวนตัวอย่างที่มีเทียบกับจำนวนขั้นต่ำที่ควรมี การ fine-tune ต้องใช้ GPU ส่วนการค้นและการทดสอบไม่ต้อง",
    "Add more conversations": "เพิ่มบทสนทนา", "More agents in the factory means better answers above.": "ยิ่งมี AI หลายตัวในโรงงาน ข้อมูลด้านบนยิ่งแม่นขึ้น",
    "What each agent sent in": "AI แต่ละตัวส่งอะไรเข้ามา", '<th>Agent</th><th class="n">Conversations</th><th class="n">Messages</th>': '<th>AI</th><th class="n">บทสนทนา</th><th class="n">ข้อความ</th>',
    "Latest conversations": "บทสนทนาล่าสุด", "<th>Last activity</th><th>Agent</th><th>It started with</th>": "<th>ใช้งานล่าสุด</th><th>AI</th><th>เริ่มด้วย</th>",
    "Stored in __STORE__": "เก็บไว้ที่ __STORE__",
}

BACK = '<p style="margin:0 0 14px"><a href="/" style="color:inherit">← กลับไปหน้ารวม</a></p>'

# what "/" adds to the brain page: the factory floor in the same scene, and the path between them
BOTH_CSS = """
:root{--bg:transparent;--ink:#e6eefc;--dim:#6f8fc4;--floor:transparent;--joint:rgba(90,140,220,.17);--wall:#566b95;--belt:#0a1730;
--hazard:#ffb020;--glow:#ffd98a;--tag:rgba(6,17,34,.86);--rz:40deg;--rx:58deg;--s:1}
""" + factory.FLOOR_CSS + """
.both .top{padding-bottom:4px}.both h1{font-size:30px}.both .top a{color:#ffc35c}
.both main{display:grid;grid-template-columns:1fr 1fr;overflow:hidden}
.floor{display:flex;flex-direction:column;min-width:0;min-height:0}.floor .room{flex:1;display:flex;flex-direction:column;justify-content:center;min-height:0}.floor .bar{position:relative;z-index:3}
.both .tag:last-child b{line-height:1.7}.both .stage{margin:0;border:0;overflow:visible;z-index:1}
.both .ground{-webkit-mask-image:radial-gradient(closest-side,#000 35%,transparent 92%);mask-image:radial-gradient(closest-side,#000 35%,transparent 92%);pointer-events:none}
#flow{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2}
#flow path{fill:none;stroke-width:2.5;stroke-dasharray:3 9;stroke-linecap:round;opacity:.75}
.say{position:absolute;left:0;top:0;z-index:3;pointer-events:none;padding:3px 12px 4px;border-radius:12px;background:#071528;border:1px solid;font-size:15px;line-height:1.4;text-align:center;max-width:210px}
#keep,#toBrain{color:#ffc35c;stroke:#ffb020}#recall,#toAgents{color:#9cc4ff;stroke:#7fb0ff}
@media(max-width:860px){body.both{height:auto;overflow:auto}.both main{grid-template-columns:1fr;flex:none}.floor .room{padding:30px 0 0}.floor .bar{padding-bottom:64px}.brain{height:68vh;height:68svh}
}
"""

FLOOR = """<section class="floor" aria-label="โรงงานข้อมูล"><div class="room"><div class="stage" role="img" aria-label="พื้นโรงงาน 3 มิติ เครื่องจักรหนึ่งเครื่องคือ AI หนึ่งตัวที่ส่งบทสนทนาเข้าโรงงาน"><div class="world"><div class="ground"></div>__SCENE__</div></div></div>
<div class="bar ctl"><a href="/factory">ดูรายละเอียดโรงงาน</a><button type="button" data-d="-30">หมุนซ้าย</button><button type="button" data-d="30">หมุนขวา</button><button type="button" data-d="0">มุมเริ่มต้น</button></div></section>
<svg id="flow" aria-hidden="true"><path id="toBrain"/><path id="toAgents"/></svg>
<span class="say" id="keep">คุณหรือ AI เลือกเรื่องที่ควรจำ</span><span class="say" id="recall">AI ค้นความรู้กลับไปใช้ต่อ</span>"""

BRAIN = r"""<!doctype html><html lang="th"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>สมอง AI</title><style>
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;height:100vh;height:100dvh;display:flex;flex-direction:column;overflow:hidden;color:#e6eefc;
font:16px/1.55 system-ui,-apple-system,"Sukhumvit Set",Thonburi,"Leelawadee UI","Noto Sans Thai",sans-serif;
background:#040a14 radial-gradient(90vmax 70vmax at 50% 44%,#173c74 0%,#0d2342 38%,#071528 68%,#040a14 100%) fixed}
.top{padding:16px 20px 0}h1{font-size:26px;line-height:1.3;margin:0}.top p{margin:0;color:#a9bbda}
main{position:relative;flex:1;min-height:0}.brain{display:flex;flex-direction:column;height:100%;min-width:0;min-height:0;position:relative}
.view{position:relative;flex:1;min-height:0}
canvas{position:absolute;inset:0;width:100%;height:100%;cursor:grab;touch-action:pan-y}canvas:active{cursor:grabbing}
canvas:focus-visible{outline:3px solid #ffb020;outline-offset:-4px}
#names{position:absolute;inset:0;overflow:hidden;pointer-events:none}
#names span{position:absolute;left:0;top:0;max-width:230px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding:1px 9px 2px;
border-radius:9px;background:rgba(6,17,34,.8);font-size:14px;visibility:hidden}
#names .on{background:#ffb020;color:#14171a;font-weight:600}
#card{position:absolute;z-index:4;right:16px;bottom:calc(var(--bar,62px) + 8px);width:min(350px,calc(100% - 32px));max-height:40%;overflow:auto;
padding:14px 18px 16px;background:#071225;border-radius:14px;border:1px solid #2c4a78}
#card h2{font-size:19px;line-height:1.4;margin:0 32px 0 0;overflow-wrap:anywhere}
#card h3{font-size:15px;margin:12px 0 2px}#card p{margin:6px 0 0;overflow-wrap:anywhere}#card .path{color:#a9bbda;font-size:13px;margin:0}
#card ul{list-style:none;margin:0;padding:0}
#card li button{width:100%;text-align:left;background:none;border:0;border-top:1px solid #1d3558;border-radius:0;padding:6px 2px;overflow-wrap:anywhere}
#card li small{display:block;color:#a9bbda}#card li button:hover{color:#ffc35c}
#close{position:absolute;right:10px;top:10px;width:34px;padding:2px 0}
.bar{display:flex;flex-wrap:wrap;gap:8px;padding:10px 20px 16px;align-items:center}
button,select{font:inherit;font-size:15px;color:inherit;background:#0f2747;border:1px solid #34588c;border-radius:9px;padding:5px 12px;cursor:pointer}.bar a{color:#ffc35c;margin-right:auto}
select{flex:1 1 190px;min-width:0;max-width:340px}button:hover,select:hover{border-color:#ffb020}
button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #ffb020;outline-offset:2px}
#empty{position:absolute;z-index:4;left:50%;top:50%;transform:translate(-50%,-50%);width:min(560px,calc(100% - 32px));max-height:100%;overflow:auto;
padding:20px 24px;background:rgba(6,17,34,.9);border:1px solid #2c4a78;border-radius:14px}
#empty h2{margin:0;font-size:22px}#empty p{margin:8px 0 0}
code{display:block;margin-top:6px;padding:9px 12px;background:#020711;border-radius:8px;font:14px/1.5 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere;user-select:all}
@media(max-width:560px){.top{padding:12px 16px 0}.bar{padding:8px 16px 12px}select{flex-basis:100%;max-width:none}#card{position:relative;inset:auto;width:auto;flex:none;max-height:44%;margin:0 12px}}
__CSS__
@media(max-height:480px){body{height:auto;overflow:auto}main{flex:none}.brain{height:440px}}
</style><body class="__KIND__">
<div class="top">__HEAD__<p>__TOTALS__<span id="count"></span></p></div>
<main>__FLOOR__<section class="brain" aria-label="สมอง AI"><div class="view"><canvas tabindex="0" role="application" aria-label="สมอง 3 มิติ จุดสว่างแต่ละจุดคือหนึ่งโน้ต ปุ่มลูกศรใช้หมุน บวกและลบใช้ซูม เลือกโน้ตได้จากรายการถัดไป"></canvas>
<div id="names" aria-hidden="true"></div>
<div id="empty" hidden><h2>สมองยังว่างอยู่ เริ่มจากโน้ตแรกได้เลย</h2>
<div id="how"><p>เปลี่ยน <b>my-notes</b> เป็นไฟล์ .md, .txt หรือโฟลเดอร์โน้ตของคุณ แล้วรันคำสั่งนี้</p><code id="cmd"></code></div>
<p>หรือวางไฟล์ .md ลงในโฟลเดอร์นี้โดยตรง</p><code id="dir"></code><p>เสร็จแล้วโหลดหน้านี้ใหม่ จุดแรกจะสว่างขึ้นในสมอง</p></div></div>
<div id="card" role="region" aria-label="โน้ตที่เลือก" aria-live="polite" hidden><button id="close" type="button" aria-label="ปิด">✕</button>
<h2></h2><p class="path"></p><p class="text"></p><h3></h3><ul></ul></div>
<div class="bar">__ALONE__<select aria-label="เลือกโน้ต"><option value="">เลือกโน้ต</option></select>
<button id="spin" type="button"></button><button id="in" type="button" aria-label="ซูมเข้า">+</button><button id="out" type="button" aria-label="ซูมออก">−</button>
<button id="reset" type="button">มุมเริ่มต้น</button></div></section></main>
<noscript>หน้านี้ต้องเปิด JavaScript ในเบราว์เซอร์</noscript>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $=q=>document.querySelector(q),D=JSON.parse($('#data').textContent),notes=D.notes,n=notes.length;
const cv=$('canvas'),card=$('#card'),pick=$('select'),still=matchMedia('(prefers-reduced-motion:reduce)');
const num=x=>x.toLocaleString('th-TH');

// --- the notes: who is linked to whom, directly or through an entity both name
const near=notes.map(()=>new Map()),deg=notes.map(()=>0);
for(const [a,b] of D.links){near[a].set(b,[]);near[b].set(a,[]);deg[a]++;deg[b]++}
const share=(a,[label,who])=>{for(const b of who)if(a!==b){const via=near[a].get(b);if(!via)near[a].set(b,[label]);else if(via.length&&!via.includes(label))via.push(label)}};
for(const s of D.shared)for(const a of s[1]){deg[a]++;if(s[1].length<=200)share(a,s)}  // more would be too many pairs: choose() adds those of one note
$('#count').textContent=num(n)+' โน้ต, '+num(D.links.length)+' ลิงก์ระหว่างโน้ต, '+num(D.shared.length)+' เรื่องที่โน้ตมีร่วมกัน'+
  (D.unread?' (อ่านไม่ได้ '+num(D.unread)+' ไฟล์)':'');
notes.map((o,i)=>[o.title,i]).sort((a,b)=>a[0].localeCompare(b[0],'th')).forEach(([t,i])=>pick.add(new Option(t,i)));
if(!n){$('#empty').hidden=false;$('.brain .bar').hidden=true;$('#names').hidden=true;$('#cmd').textContent=D.command;$('#how').hidden=!D.command;$('#dir').textContent=D.folder}

// --- the brain: a union of ellipsoids with folds; x is left-right, y is up, z is front-back
let seed=20261223;  // the same brain on every load
const R=()=>{seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const PARTS=[
  {c:[0,.10,.02],r:[.60,.47,.76],n:1250,lobe:1},{c:[0,.03,.42],r:[.50,.39,.42],n:480,lobe:0},{c:[0,.05,-.50],r:[.47,.37,.36],n:380,lobe:2},
  {c:[.40,-.20,.14],r:[.22,.19,.44],n:230,lobe:3},{c:[-.40,-.20,.14],r:[.22,.19,.44],n:230,lobe:3},
  {c:[0,-.33,-.50],r:[.40,.19,.26],n:360,lobe:4},{c:[0,-.54,-.20],r:[.10,.24,.10],n:90,lobe:5}];
const LOBE=[[1,.48,.10],[.33,.60,1],[.22,.86,.80],[.72,.55,1],[1,.80,.35],[.85,.90,1]];
const fold=p=>Math.sin(13*p[2]+2.6*Math.sin(6.5*p[1]+3*p[0])+1.8*Math.sin(9*p[0]-4*p[1]));
const inside=(p,q)=>{let s=0;for(let k=0;k<3;k++)s+=((p[k]-q.c[k])/(q.r[k]*.97))**2;return s<1};
const d2=(a,b)=>(a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2;
const cells=[];
for(const part of PARTS)for(let made=0,guard=0;made<part.n&&guard<part.n*60;guard++){
  const u=R()*2-1,th=R()*6.2832,s=Math.sqrt(1-u*u),shell=R()<.8?1:.35+.6*Math.cbrt(R());
  const p=[part.c[0]+part.r[0]*s*Math.cos(th)*shell,part.c[1]+part.r[1]*u*shell,part.c[2]+part.r[2]*s*Math.sin(th)*shell];
  if(shell===1&&PARTS.some(q=>q!==part&&inside(p,q)))continue;            // keep the outer surface only
  if(part.lobe<=2){
    if(p[1]>-.02&&Math.abs(p[0])<.036)continue;                           // the gap between the two hemispheres
    p[1]-=.17*Math.exp(-p[0]*p[0]/.0072)*Math.max(0,p[1]+.1);             // and the groove along it
    if(p[1]<-.22)p[1]=-.22+(p[1]+.22)*.4;                                 // flatter underside
  }
  if(shell===1&&part.lobe<=3&&Math.abs(fold(p))<.36)continue;
  cells.push({p,surf:shell===1,lobe:part.lobe>2?part.lobe:p[2]>.24?0:p[2]<-.36?2:1});made++;
}
const web=[];  // the faint net under the notes: near neighbours
{const seen=new Set(),N=cells.length;
for(let i=0;i<N;i++){const best=[];for(let j=0;j<N;j++){const d=j===i?1:d2(cells[i].p,cells[j].p);if(d<.022)best.push([d,j])}
  for(const [,j] of best.sort((a,b)=>a[0]-b[0]).slice(0,5)){const k=Math.min(i,j)*N+Math.max(i,j);if(!seen.has(k)){seen.add(k);web.push([i,j])}}}}

// --- a place on the surface for each note: spread evenly, linked notes side by side
const at=[],lobe=[];
{const surf=cells.filter(c=>c.surf&&c.lobe<5),want=Math.min(surf.length,Math.ceil(n*1.15)+6),far=surf.map(()=>9),spots=[];
for(let i=surf.findIndex(c=>c.lobe===1&&c.p[0]>.4);spots.length<want;){
  spots.push(surf[i]);let top=0;
  surf.forEach((c,j)=>{far[j]=Math.min(far[j],d2(c.p,surf[i].p));if(far[j]>far[top])top=j});i=top}
let free=spots.slice();
for(const i of notes.map((_,i)=>i).sort((a,b)=>deg[b]-deg[a]||a-b)){
  if(!free.length)free=spots.slice();                                     // more notes than places: share, a little apart
  const by=[...near[i].keys()].filter(j=>at[j]),q=[0,0,0];
  for(const j of by)for(let k=0;k<3;k++)q[k]+=at[j][k]/by.length;
  let b=0;if(by.length)free.forEach((c,j)=>{if(d2(c.p,q)<d2(free[b].p,q))b=j});
  const c=free.splice(b,1)[0];at[i]=c.p.map(x=>x*1.02+(n>want?(R()-.5)*.03:0));lobe[i]=c.lobe}}
const hubs=D.shared.map(([,who])=>[0,1,2].map(k=>who.reduce((s,i)=>s+at[i][k],0)/who.length*.8));
const lines=D.links.map(([a,b])=>[at[a],at[b],a,b]);                       // what is drawn: from, to, and the notes at each end
D.shared.forEach(([,who],h)=>who.forEach(i=>lines.push([at[i],hubs[h],i,-1-h])));

// --- drawing: every buffer is [xyz, rgb, size]; light adds up, so the page background shows through
let gl=null,P1,P2,B={},sel=-1,over=-1;
const VERT=`attribute vec3 p;attribute vec3 c;attribute float s;uniform mat3 r;uniform vec2 f;uniform float d,px,t;varying vec3 v;
void main(){vec3 e=r*p;float z=d-e.z;gl_Position=vec4(e.xy*f,0.,z);
v=c*clamp(.5+e.z*.42,.13,1.)*(.86+.14*sin(t*2.2+p.x*90.+p.y*50.));gl_PointSize=min(s*px*3.2/z,90.*px);}`;
const DOT='precision mediump float;varying vec3 v;void main(){vec2 q=gl_PointCoord*2.-1.;float d=dot(q,q);if(d>1.)discard;vec3 c=v*(.85*exp(-d*4.5)+1.15*exp(-d*36.));gl_FragColor=vec4(c,max(c.r,max(c.g,c.b)));}';
const LINE='precision mediump float;varying vec3 v;void main(){gl_FragColor=vec4(v,max(v.r,max(v.g,v.b)));}';
const prog=fs=>{const p=gl.createProgram();
  for(const [type,src] of [[gl.VERTEX_SHADER,VERT],[gl.FRAGMENT_SHADER,fs]]){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);gl.attachShader(p,s)}
  ['p','c','s'].forEach((a,i)=>gl.bindAttribLocation(p,i,a));gl.linkProgram(p);
  if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(p));
  p.u={};for(const u of ['r','f','d','px','t'])p.u[u]=gl.getUniformLocation(p,u);return p};
const fill=(name,data)=>{const b=B[name]||(B[name]={id:gl.createBuffer()});b.n=data.length/7;
  gl.bindBuffer(gl.ARRAY_BUFFER,b.id);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.DYNAMIC_DRAW)};
const draw=(p,name,mode)=>{const b=B[name];if(!b||!b.n)return;gl.bindBuffer(gl.ARRAY_BUFFER,b.id);
  [[3,0],[3,12],[1,24]].forEach(([size,off],i)=>{gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,size,gl.FLOAT,false,28,off)});gl.drawArrays(mode,0,b.n)};
const tint=(c,k)=>[c[0]*k,c[1]*k,c[2]*k],HOT=[1,.5,.08],WHITE=[.92,.96,1];
const crowd=Math.min(1,Math.sqrt(70/Math.max(n,1))),thin=Math.min(1,Math.sqrt(90/Math.max(lines.length,1)));
function paint(){  // the notes and their lines, lit for the chosen note
  if(!gl)return;
  const pts=[],ls=[],mine=sel>=0?near[sel]:null,on=i=>!mine||i===sel||mine.has(i);
  notes.forEach((_,i)=>{const c=i===sel?HOT:LOBE[lobe[i]].map((x,k)=>x*.62+WHITE[k]*.38);
    pts.push(...at[i],...tint(c,on(i)?1.25:.3),(17+7*Math.sqrt(Math.min(deg[i],16)))*(.45+.55*crowd)*(i===sel?1.4:1))});
  hubs.forEach((p,h)=>pts.push(...p,...tint([1,.72,.3],!mine||D.shared[h][1].includes(sel)?.55:.12),7));
  for(const [a,b,i,j] of lines){const lit=mine&&(i===sel||j===sel||(j<0&&D.shared[-1-j][1].includes(sel)));
    const c=tint(lit?HOT:j<0?[.62,.52,.36]:[.36,.60,1],lit?.95:(mine?.1:.9*thin));ls.push(...a,...c,0,...b,...c,0)}
  fill('notes',pts);fill('links',ls);
}
function setup(){
  gl=cv.getContext('webgl',{alpha:true,premultipliedAlpha:true,antialias:true});
  if(!gl)throw new Error('no WebGL');
  B={};P1=prog(DOT);P2=prog(LINE);gl.disable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);gl.clearColor(0,0,0,0);
  fill('cells',cells.flatMap(c=>[...c.p,...tint(LOBE[c.lobe],n?.3:.55),7.5]));
  fill('web',web.flatMap(([i,j])=>[i,j].flatMap(k=>[...cells[k].p,...tint(LOBE[cells[k].lobe],n?.075:.16),0])));
  paint();
}

// --- the view
const VIEW={yaw:-1.2,pitch:.2,dist:3.4};
let {yaw,pitch,dist}=VIEW,goal=null,spin=!still.matches,W=1,H=1,px=1,F=[1,1],last=0,clock=0,queued=false,M=[];
const wake=()=>{if(!queued){queued=true;requestAnimationFrame(frame)}};
const eye=p=>{const [x,y,z]=[0,1,2].map(r=>M[r]*p[0]+M[r+3]*p[1]+M[r+6]*p[2]),d=dist-z;return[(x*F[0]/d+1)*W/2,(1-y*F[1]/d)*H/2,z]};  // on screen, and how near
function size(){W=cv.clientWidth||1;H=cv.clientHeight||1;px=Math.min(devicePixelRatio||1,2);cv.width=Math.round(W*px);cv.height=Math.round(H*px);
  $('.brain').style.setProperty('--bar',$('.brain .bar').offsetHeight+'px');  // it wraps on a narrow screen: the card stays above it
  const fit=3.7*Math.min(1,W/H*.95);F=[fit*H/W,fit];wake()}
function frame(now){
  queued=false;const dt=Math.min(.05,(now-last)/1000||0);last=now;
  if(goal){const k=still.matches?1:1-Math.exp(-dt*6);let turn=(goal.yaw-yaw)%6.2832;turn-=6.2832*Math.round(turn/6.2832);
    yaw+=turn*k;pitch+=(goal.pitch-pitch)*k;dist+=(goal.dist-dist)*k;
    if(Math.abs(turn)+Math.abs(goal.pitch-pitch)+Math.abs(goal.dist-dist)<.002)goal=null}
  else if(spin&&sel<0)yaw+=dt*.13;
  if(!still.matches)clock+=dt;
  const c=Math.cos(yaw),s=Math.sin(yaw),C=Math.cos(pitch),S=Math.sin(pitch);
  M=[c,S*s,-C*s,0,C,S,s,-S*c,C*c];
  if(gl&&!gl.isContextLost()){
    gl.viewport(0,0,cv.width,cv.height);gl.clear(gl.COLOR_BUFFER_BIT);
    const run=[];  // sparks travelling along the real lines
    if(!still.matches)for(let i=0,m=Math.min(lines.length,140);i<m;i++){const l=lines[Math.floor(i*lines.length/m)],k=(clock*(.16+i%7*.03)+i*.618)%1;
      if(sel<0||l[2]===sel||l[3]===sel)run.push(...l[0].map((x,a)=>x+(l[1][a]-x)*k),...tint([1,.66,.3],Math.sin(k*3.1416)),8)}
    fill('sparks',run);
    for(const [p,names,mode] of [[P2,['web','links'],gl.LINES],[P1,['cells','sparks','notes'],gl.POINTS]]){
      gl.useProgram(p);gl.uniformMatrix3fv(p.u.r,false,M);gl.uniform2fv(p.u.f,F);gl.uniform1f(p.u.d,dist);gl.uniform1f(p.u.px,px);gl.uniform1f(p.u.t,clock);
      names.forEach(b=>draw(p,b,mode))}
  }
  place();if($('#flow'))flow();
  if(goal||!still.matches)wake();
}

// --- names beside the points: the chosen note and its links, or the most linked notes; never one over another
let tags=[];
const busy=notes.map((_,i)=>i).sort((a,b)=>deg[b]-deg[a]||a-b).slice(0,60);
function label(){
  const list=[...new Set([sel,over,...(sel>=0?[...near[sel].keys()].slice(0,8):busy)])].filter(i=>i>=0);
  $('#names').replaceChildren(...list.map(i=>{const e=document.createElement('span');e.textContent=notes[i].title;e.className=i===sel||i===over?'on':'';return e}));
  tags=list.map((i,k)=>{const e=$('#names').children[k];return{i,e,w:e.offsetWidth,h:e.offsetHeight}});wake();
}
function place(){
  const used=[];let room=sel>=0?99:10;
  for(const {i,e,w,h} of tags){const [x,y,z]=eye(at[i]),l=Math.max(4,Math.min(W-w-4,x+12)),t=y-h/2,must=i===sel||i===over;
    const ok=must||(room>0&&z>.05&&t>0&&t+h<H&&!used.some(u=>l<u[0]+u[2]+4&&u[0]<l+w+4&&t<u[1]+u[3]+2&&u[1]<t+h+2));
    e.style.visibility=ok?'visible':'hidden';if(ok){room--;used.push([l,t,w,h]);e.style.transform='translate('+l.toFixed(1)+'px,'+t.toFixed(1)+'px)'}}
}

// --- the path between the factory and the brain, wherever both are turned to
let beads=[];
function flow(){
  const o=$('main').getBoundingClientRect(),mid=q=>{const r=$(q).getBoundingClientRect();return[(r.left+r.right)/2-o.left,(r.top+r.bottom)/2-o.top]};
  const v=cv.getBoundingClientRect(),cx=v.left-o.left+W/2,cy=v.top-o.top+H/2,k=F[1]*H/2/dist,stacked=v.left-o.left<9;
  const a=mid('.zone'),b=stacked?[cx-k*.1,cy-k*.42]:[cx-k*.42,cy+k*.16],c=stacked?[cx+k*.4,cy-k*.38]:[cx-k*.3,cy-k*.4],d=mid('.stage .tag');d[1]-=18;
  const up=stacked?0:Math.min(c[1],d[1])-60;
  $('#toBrain').setAttribute('d',stacked?`M${a}C${a[0]},${a[1]+90} ${b[0]},${b[1]-90} ${b}`:`M${a}C${a[0]+90},${a[1]+70} ${b[0]-150},${b[1]+90} ${b}`);
  $('#toAgents').setAttribute('d',stacked?`M${c}C${o.width-6},${c[1]-120} ${o.width+30},${d[1]-40} ${d}`:`M${c}C${c[0]-60},${up} ${d[0]+120},${up} ${d}`);
  for(const [p,s,where] of [['#toBrain','#keep',stacked?.72:.5],['#toAgents','#recall',stacked?.7:.5]]){const e=$(s),path=$(p),q=path.getPointAtLength(path.getTotalLength()*where);
    e.style.transform=`translate(${Math.max(6,Math.min(o.width-e.offsetWidth-6,q.x-e.offsetWidth/2))}px,${q.y-e.offsetHeight/2}px)`}
  if(still.matches){beads.forEach(e=>e.remove());beads=[];return}
  if(!beads.length)for(let i=0;i<10;i++){const e=document.createElementNS('http://www.w3.org/2000/svg','circle');e.setAttribute('r',4.5);e.setAttribute('fill',i%2?'#9cc4ff':'#ffc35c');$('#flow').append(e);beads.push(e)}
  beads.forEach((e,i)=>{const path=$(i%2?'#toAgents':'#toBrain'),q=path.getPointAtLength(path.getTotalLength()*((clock*.13+(i>>1)/5)%1));e.setAttribute('cx',q.x);e.setAttribute('cy',q.y)});
}

// --- choosing a note
function choose(i){
  sel=i;pick.value=i<0?'':i;card.hidden=i<0;
  if(i>=0){
    for(const s of D.shared)if(s[1].length>200&&s[1].includes(i))share(i,s);
    const o=notes[i],p=at[i],side=Math.hypot(p[0],p[2]);
    $('#card h2').textContent=o.title;$('#card .path').textContent=o.path;$('#card .text').textContent=o.text||'(โน้ตนี้ยังไม่มีเนื้อหา)';
    const all=[...near[i]].sort((a,b)=>(a[1].length>0)-(b[1].length>0)||b[1].length-a[1].length||deg[b[0]]-deg[a[0]]);
    $('#card h3').textContent=all.length?'เชื่อมกับ '+num(all.length)+' โน้ต':'ยังไม่เชื่อมกับโน้ตอื่น';
    $('#card ul').replaceChildren(...all.slice(0,60).map(([j,via])=>{const li=document.createElement('li'),b=document.createElement('button'),s=document.createElement('small');
      b.type='button';b.textContent=notes[j].title;s.textContent=via.length?'มีเรื่องร่วมกัน: '+via.slice(0,4).join(', '):'ลิงก์ถึงกัน';b.append(s);
      b.onclick=()=>{choose(j);pick.focus()};li.append(b);return li}));
    card.scrollTop=0;
    goal={yaw:Math.atan2(-p[0],p[2]),pitch:Math.max(-.5,Math.min(.7,Math.atan2(p[1],side))),dist:Math.min(dist,$('#flow')?3.4:3)};
  }
  paint();label();
}
const shut=()=>{const inside=card.contains(document.activeElement);choose(-1);if(inside)pick.focus()};
const zoom=k=>{goal={yaw,pitch,...goal,dist:Math.max(1.5,Math.min(5,(goal?goal.dist:dist)*k))};wake()};
const turn=(a,b)=>{goal=null;yaw+=a;pitch=Math.max(-1.3,Math.min(1.3,pitch+b));wake()};
const reset=()=>{choose(-1);goal={...VIEW};wake()};
const spinText=()=>{$('#spin').textContent=spin?'หยุดหมุน':'หมุนต่อ'};
pick.onchange=()=>choose(pick.value===''?-1:+pick.value);
$('#close').onclick=shut;$('#in').onclick=()=>zoom(.8);$('#out').onclick=()=>zoom(1.25);$('#reset').onclick=reset;
$('#spin').onclick=()=>{spin=!spin;if(spin&&sel>=0)choose(-1);spinText();wake()};
$('#spin').hidden=still.matches;spinText();
still.onchange=()=>{spin=!still.matches;$('#spin').hidden=still.matches;spinText();wake()};
addEventListener('keydown',e=>{if(e.key==='Escape'&&sel>=0)shut()});
cv.onkeydown=e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;
  const act={ArrowLeft:()=>turn(-.15,0),ArrowRight:()=>turn(.15,0),ArrowUp:()=>turn(0,-.12),ArrowDown:()=>turn(0,.12),
    '+':()=>zoom(.8),'=':()=>zoom(.8),'-':()=>zoom(1.25),'0':reset}[e.key];if(act){act();e.preventDefault()}};
const hit=e=>{const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,reach=e.pointerType==='touch'?26:16;let best=-1,score=1e9;
  at.forEach((p,i)=>{const [a,b,z]=eye(p),d=Math.hypot(a-x,b-y);if(d<reach&&d-z*14<score){score=d-z*14;best=i}});return best};  // the nearest, front first
const fingers=new Map();let moved=0,gap=0;
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);fingers.set(e.pointerId,[e.clientX,e.clientY]);if(fingers.size===1)moved=0;gap=0};
cv.onpointermove=e=>{
  const f=fingers.get(e.pointerId);
  if(!f){const i=hit(e);if(i!==over){over=i;cv.style.cursor=i<0?'':'pointer';label()}return}
  const dx=e.clientX-f[0],dy=e.clientY-f[1];moved+=Math.abs(dx)+Math.abs(dy);fingers.set(e.pointerId,[e.clientX,e.clientY]);
  if(fingers.size===2){const [a,b]=[...fingers.values()],g=Math.hypot(a[0]-b[0],a[1]-b[1]);if(gap)zoom(gap/g);gap=g}
  else turn(dx*.007,dy*.006)};
cv.onpointerup=e=>{if(fingers.delete(e.pointerId)&&!fingers.size&&moved<6)choose(hit(e))};
cv.onpointercancel=e=>{fingers.delete(e.pointerId);moved=99};
cv.onpointerleave=()=>{if(over>=0){over=-1;label()}};
cv.addEventListener('wheel',e=>{const next=dist*Math.exp(e.deltaY*.0012);
  if(next>1.5&&next<5){e.preventDefault();goal=null;dist=next;wake()}},{passive:false});  // at the limit the page scrolls again
cv.addEventListener('webglcontextlost',e=>e.preventDefault());cv.addEventListener('webglcontextrestored',()=>{setup();wake()});
try{setup()}catch(e){gl=null;$('#count').textContent+=' (เบราว์เซอร์นี้แสดงภาพ 3 มิติไม่ได้ แต่ยังเลือกอ่านโน้ตจากรายการได้)'}
__FLOORJS__
if($('#flow'))new MutationObserver(wake).observe(document.documentElement,{attributes:true});  // the floor was turned: move the path with it
new ResizeObserver(size).observe(cv);size();label();
</script></html>"""


def thai(text, **values):
    return THAI.get(text, text).format(**values)


def brain_page(notes, floor=False):
    """The brain, and with floor the factory in front of it in one scene."""
    folder = notes or brain.NOTES
    data = {**brain.overview(folder), "folder": os.path.abspath(folder), "command": ""}
    if not notes:
        me, home = str(Path(__file__).resolve().with_name("factory.py")), os.environ.get("DATA_FACTORY_HOME")
        data["command"] = (f'python "{me}" brain add my-notes' if os.name == "nt" else
                           (f"DATA_FACTORY_HOME={shlex.quote(os.path.abspath(home))} " if home else "") + f"python3 {shlex.quote(me)} brain add my-notes")
    fill = {"__CSS__": "", "__KIND__": "", "__HEAD__": BACK + "<h1>สมอง AI</h1>", "__TOTALS__": "", "__FLOOR__": "", "__ALONE__": "", "__FLOORJS__": "",
            # a note may hold any text: without a "<" it cannot close the script tag that carries it
            "__DATA__": json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")}
    if floor:
        facts = factory.facts(factory.tally, thai)
        fill.update({
            "__CSS__": factory.render(facts, BOTH_CSS), "__KIND__": "both", "__HEAD__": "<h1>Data Factory × สมอง AI</h1>",
            "__TOTALS__": factory.render(facts, "__SESSIONS__ บทสนทนาจาก __NSOURCES__ เชื่อมกับสมองที่มี "), "__FLOOR__": factory.render(facts, FLOOR),
            "__ALONE__": '<a href="/brain">เปิดสมองเต็มหน้า</a>', "__FLOORJS__": "{" + factory.render(facts, factory.FLOOR_JS) + "}"})
    return factory.render(fill, BRAIN)


def factory_page():
    page = factory.PAGE
    for text, th in WORDS.items():
        page = page.replace(text, th)
    return factory.render(factory.facts(factory.tally, thai), page.replace("<main>", "<main>" + BACK, 1))


def headers(page):
    """What the browser may do with a page: run its own last script, and nothing that reaches outside."""
    script = page.rpartition("<script>")[2].partition("</script>")[0] if "<script>" in page else ""
    allow = "'sha256-%s'" % base64.b64encode(hashlib.sha256(script.encode("utf-8", "replace")).digest()).decode() if script else "'none'"
    return [("Content-Security-Policy", f"default-src 'none'; script-src {allow}; style-src 'unsafe-inline'; "
                                        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
            ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"), ("Cache-Control", "no-store"),
            ("Cross-Origin-Resource-Policy", "same-origin")]


def serve(port=8766, notes=None):
    if notes:
        notes = Path(notes).expanduser().resolve()
        if not os.path.isdir(notes):  # before Python 3.14, Path.is_dir() raises for a path in a folder it may not enter
            sys.exit(f"no such folder: {notes}")
    routes = {"/": lambda: brain_page(notes, floor=True), "/factory": factory_page, "/brain": lambda: brain_page(notes),
              "/favicon.ico": lambda: ""}  # browsers ask for it; an empty answer keeps their console clean

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # a client that stops sending mid-request is dropped

        def reply(self, code, page, extra=()):
            data = page.encode("utf-8", "replace")
            try:
                self.send_response(code)
                for k, v in [("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(data))), *headers(page), *extra]:
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
            except ConnectionError:  # the tab was closed or reloaded meanwhile
                pass

        def allowed(self):
            """Only a browser on this computer that asked for this computer: another site's name pointed at 127.0.0.1
            (DNS rebinding) arrives with that name as Host, and a proxy would open the page to other people."""
            names = ["localhost", "127.0.0.1", "[::1]"]
            hosts = {f"{h}:{self.server.server_address[1]}" for h in names} | set(names if self.server.server_address[1] == 80 else ())
            asked = self.headers.get_all("Host") or []
            return (len(asked) == 1 and asked[0].strip().lower() in hosts
                    and not (self.headers.get("X-Forwarded-For") or self.headers.get("Forwarded")))

        def do_GET(self):
            path = self.path.partition("?")[0]
            if not self.allowed():
                return self.reply(403, "forbidden")
            if path not in routes:
                return self.reply(404, "not found")
            try:
                page = routes[path]()
            except Exception as e:  # a file that cannot be read: say so, keep serving
                print(f"{path}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                return self.reply(500, '<!doctype html><html lang="th"><meta charset="utf-8"><body style="background:#071528;color:#e6eefc;font:18px sans-serif;padding:24px">'
                                       f"อ่านข้อมูลไม่สำเร็จ ({html.escape(type(e).__name__)}) ไม่มีอะไรถูกแก้หรือลบ ดูรายละเอียดใน terminal แล้วลองโหลดหน้านี้ใหม่")
            self.reply(200, page)

        do_HEAD = do_GET

        def refuse(self):
            self.reply(405 if self.allowed() else 403, "read only", [("Allow", "GET, HEAD")])
            factory.drain(self.connection)

        do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = refuse

        def log_message(self, *a):
            pass

    class Server(ThreadingHTTPServer):
        allow_reuse_address = os.name != "nt"  # on Windows it would share a port already in use instead of failing

    try:
        server = Server(("127.0.0.1", port), Handler)
    except (OSError, OverflowError) as e:
        taken = getattr(e, "errno", None) in (48, 98, 10048)  # macOS, Linux, Windows
        sys.exit(f"port {port} is already in use: close what uses it, or choose another with --port" if taken
                 else f"cannot listen on 127.0.0.1 port {port}: {e}")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"factory and brain: {url} (this computer only; Ctrl+C stops it)", flush=True)
    if not os.environ.get("DATA_FACTORY_NO_OPEN"):
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()  # some browsers block until closed
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
