"""Run: python test_factory.py  (uses a temp store and a fake home; touches nothing real).
Runs in CI."""
import base64, json, os, re, subprocess, sys, tempfile, zipfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
os.environ["NOSEKNOWS_HOME"] = str(tmp / "store")
os.environ["NOSEKNOWS_NO_OPEN"] = "1"  # never pop a browser from the test
import factory as f

KEY = "sk-" + "a" * 30
PNG, JPG, SHOT = (base64.b64encode(b).decode() for b in (b"pasted png", b"pasted jpg", b"tool screenshot"))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n", encoding="utf-8")


home = tmp / "home"
write(home / ".claude/projects/p/s1.jsonl", [
    {"type": "user", "timestamp": "t1", "cwd": "/w", "message": {"role": "user", "content": f"hi {KEY}"}},
    {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}},
    {"type": "user", "message": {"role": "user", "content": "<task-notification>done</task-notification>"}},
    {"type": "user", "isMeta": True, "message": {"role": "user", "content": "injected"}},
    {"type": "assistant", "message": {"role": "assistant", "model": "m", "content": [
        {"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "hello"}]}},
    {"type": "api-request-blob", "message": {"role": "user", "content": "noise"}},
])
write(home / ".codex/sessions/2026/01/01/r1.jsonl", [
    {"type": "session_meta", "payload": {"cwd": "/c"}},
    {"type": "response_item", "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "sys"}]}},
    {"type": "response_item", "timestamp": "t", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]}},
    {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a"}]}},
])
write(home / ".gemini/tmp/x/chats/g1.jsonl", [
    {"sessionId": "g"}, {"type": "user", "content": [{"text": "gq"}]}, {"type": "gemini", "content": "ga"}])
write(home / ".gemini/tmp/proj/chats/g2.jsonl", [{"type": "user", "content": [{"text": "gq2"}]}])
(home / ".gemini/tmp/proj/.project_root").write_text("/g/proj", encoding="utf-8")  # current versions name the folder here
write(home / ".gemini/antigravity/brain/B1/.system_generated/logs/transcript_full.jsonl", [
    {"source": "SYSTEM", "content": "sys"}, {"source": "USER_EXPLICIT", "content": "aq"}, {"source": "MODEL", "content": "aa"}])
# pasted images: stored once by content, even when pasted twice; what a tool read is not stored
image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}
write(home / ".claude/projects/p/s2.jsonl", [
    {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "look at this"}, image]}},
    {"type": "user", "message": {"role": "user", "content": [image]}},
    {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": SHOT}}]}]}},
    {"type": "user", "message": {"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "not base64 !!"}}]}},
])
write(home / ".codex/sessions/2026/01/01/r2.jsonl", [
    {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "see"}, {"type": "input_image", "image_url": f"data:image/jpeg;base64,{JPG}"}]}},
])

f.collect(home)


def read(rel):
    return list(f.lines(f.SESSIONS / rel))


c = read("claude-code/s1.jsonl")
assert [(r["role"], r["text"]) for r in c] == [("user", "hi [REDACTED]"), ("assistant", "hello")], c
assert c[0]["cwd"] == "/w" and c[1]["model"] == "m"
x = read("codex/r1.jsonl")
assert [(r["role"], r["text"], r["cwd"]) for r in x] == [("user", "q", "/c"), ("assistant", "a", "/c")], x
assert [r["text"] for r in read("gemini/g1.jsonl")] == ["gq", "ga"]
assert [r["cwd"] for r in read("gemini/g1.jsonl") + read("gemini/g2.jsonl")] == [None, None, "/g/proj"], "exclude and scopes need the folder"
assert [r["text"] for r in read("antigravity/B1.jsonl")] == ["aq", "aa"]

s2 = read("claude-code/s2.jsonl")
assert [r["text"] for r in s2] == ["look at this", ""] and s2[0]["media"] == s2[1]["media"], s2
stored = sorted(p.name[-4:] for p in f.MEDIA.glob("*/*"))
assert stored == [".jpg", ".png"], stored
assert (f.MEDIA / s2[0]["media"][0]).read_bytes() == b"pasted png"
assert read("codex/r2.jsonl")[0]["media"][0].endswith(".jpg") and "media" not in c[0]

# unchanged sources are skipped on the next run
before = (f.SESSIONS / "codex/r1.jsonl").stat().st_mtime_ns
f.collect(home)
assert (f.SESSIONS / "codex/r1.jsonl").stat().st_mtime_ns == before

# a store written by an older version is re-read once, even though nothing looks changed
(f.STORE / "version").unlink()
(f.SESSIONS / "codex/r1.jsonl").write_text("", encoding="utf-8")
os.utime(f.SESSIONS / "codex/r1.jsonl", ns=(before, before))
f.collect(home)
assert len(read("codex/r1.jsonl")) == 2 and (f.STORE / "version").read_text(encoding="utf-8") == f.VERSION

# web exports: ChatGPT (zip) and Claude.ai (json)
z = tmp / "chatgpt.zip"
with zipfile.ZipFile(z, "w") as zf:
    zf.writestr("conversations.json", json.dumps([{"id": "c1", "mapping": {
        "b": {"message": {"author": {"role": "assistant"}, "create_time": 2, "content": {"parts": ["A"]}}},
        "a": {"message": {"author": {"role": "user"}, "create_time": 1, "content": {"parts": ["Q", {"img": 1}]}}},
        "root": {"message": None}}}]))
f.import_export(z)
assert [(r["role"], r["text"]) for r in read("chatgpt/c1.jsonl")] == [("user", "Q"), ("assistant", "A")]
j = tmp / "conversations.json"
j.write_text(json.dumps([{"uuid": "u1", "chat_messages": [
    {"sender": "human", "text": "cq"}, {"sender": "assistant", "text": "ca"}]}]), encoding="utf-8")
f.import_export(j)
assert [(r["role"], r["text"]) for r in read("claude-chat/u1.jsonl")] == [("user", "cq"), ("assistant", "ca")]

# turns -> training pairs
assert list(f.pairs([{"role": "user", "text": "lost"}, {"role": "user", "text": "q"},
                     {"role": "assistant", "text": "a1"}, {"role": "assistant", "text": "a2"},
                     {"role": "user", "text": "unanswered"}])) == [("q", "a1\n\na2")]
f.export()
assert not list(f.lines(f.STORE / "train.jsonl")), "every prompt so far is a short steer, which is not training data"

# MCP round trip, including a hostile source name and a secret
reqs = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "factory_log", "arguments": {
        "source": "../../Grok", "prompt": "needle question <script>alert(1)</script>", "response": f"answer {KEY}"}}},
    {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "factory_search", "arguments": {"query": "NEEDLE"}}},
    {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "factory_log", "arguments": {}}},
    {"jsonrpc": "2.0", "id": 6, "method": "nope"},
    {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "factory_show"}},
]
out = subprocess.run([sys.executable, str(Path(f.__file__).resolve()), "mcp"], capture_output=True, text=True,
                     input="".join(json.dumps(r) + "\n" for r in reqs) + "garbage\n", check=True).stdout
r = {m["id"]: m for m in map(json.loads, out.splitlines())}
assert len(r) == 7 and r[1]["result"]["serverInfo"]["name"] == "noseknows"
assert {t["name"] for t in r[2]["result"]["tools"]} == {"factory_log", "factory_search", "factory_show", "brain_save", "brain_search", "brain_start", "brain_graph"}
assert "needle question" in r[4]["result"]["content"][0]["text"]
assert r[5]["error"]["code"] == -32602 and r[6]["error"]["code"] == -32601
logged = list((f.SESSIONS / "grok").glob("mcp-*.jsonl"))
assert len(logged) == 1 and KEY not in logged[0].read_text(encoding="utf-8"), "source must stay inside the store, secrets redacted"
assert not [p for p in tmp.rglob("*.jsonl") if f.STORE not in p.parents and home not in p.parents]

# the factory page: rebuilt by collect and by every tool call, prompt text escaped
page = (f.STORE / "index.html").read_text(encoding="utf-8")
assert "index.html" in r[7]["result"]["content"][0]["text"]
assert "Claude Code" in page and "Grok" in page and not re.search(r"__[A-Z]+__", page), "every placeholder filled"
assert "&lt;script&gt;alert(1)" in page and "<script>alert" not in page
assert page.count('class="rec ') == 9 and "Gemma 4" in page and "Claude Code" in page
prof = json.loads((f.STORE / "profile.json").read_text(encoding="utf-8"))
assert prof["asked"] == 0 and prof["steer"] >= 4, prof  # every fixture prompt is a short one
assert "import export.zip" not in page and "factory_log" not in page, "tips only for agents not yet collected"
assert page.count('class="rider"') == 3 * 7 + 3, "three crates per agent belt plus the outbound belt"

# export: requests you typed go to train.jsonl, agent briefs to their own file; noise and duplicates are dropped
LONG = "please explain in detail how the conveyor belt scheduler decides which crate goes first"


def turn(prompt, cwd=None, media=()):
    return [("user", prompt, None, None, cwd, list(media)), ("assistant", "an answer", None, None, cwd)]


f.save("codex", "typed", turn(LONG) + turn("done?")
       + turn("This session is being continued from a previous conversation that ran out of context. Summary follows.")
       + turn("Another Claude session sent a message: <teammate-message> idle notification from a worker </teammate-message>"))
f.save("codex", "typed2", turn(LONG.upper() + "  "))  # the same request again: a duplicate
f.save("claude-code", "agent-7", turn("Investigate the failing importer and report every root cause you can confirm"))
f.export()
train = list(f.lines(f.STORE / "train.jsonl"))
briefs = list(f.lines(f.STORE / "train_briefs.jsonl"))
assert [(x["kind"], x["messages"][0]["content"]) for x in train] == [("asked", LONG)], train
assert [x["kind"] for x in briefs] == ["brief"] and briefs[0]["source"] == "claude-code", briefs

# labelling: a dry run sends nothing; --yes sends, keeps only well-formed labels, and they reach train.jsonl
LONG2 = "write a short note to the night shift about the broken sorter on line four and what to check"
f.save("codex", "typed3", turn(LONG2))
f.export()
fake, sent = tmp / "fake_labeller.py", tmp / "sent.txt"
fake.write_text("""import json, pathlib, sys
text = sys.stdin.read()
pathlib.Path(sys.argv[1]).write_text(text, encoding="utf-8")
rows = [{"n": 1, "task": "explaining", "difficulty": "easy", "language": "english", "quality": "good"},
        {"n": 2, "task": "world domination", "difficulty": "easy", "language": "english", "quality": "good"},
        {"n": 99, "task": "coding", "difficulty": "easy", "language": "english", "quality": "good"}]
print("Sure, here are the labels:\\n" + json.dumps(rows[: text.count("### Example ") + 1]) + "\\nDone.")
""", encoding="utf-8")
agent = [sys.executable, str(fake), str(sent)]
f.label(command=agent)
assert not sent.exists() and not (f.STORE / "labels.jsonl").exists(), "without yes, nothing is sent or written"
f.label(command=agent, yes=True)
asked = sent.read_text(encoding="utf-8")
assert LONG in asked and LONG2 in asked and "### Example 2" in asked and "an answer" in asked
by_prompt = {x["messages"][0]["content"]: x.get("labels") for x in f.lines(f.STORE / "train.jsonl")}
assert by_prompt == {LONG: {"task": "explaining", "difficulty": "easy", "language": "english", "quality": "good"},
                     LONG2: None}, by_prompt
f.label(command=agent, yes=True)  # a second run sends only what is still unlabelled
asked = sent.read_text(encoding="utf-8")
assert LONG2 in asked and LONG not in asked and "### Example 2" not in asked
sent.unlink()
f.label(command=agent, yes=True, limit=0)
assert not sent.exists() and f.parse_labels("no json here", 3) == {} and f.parse_labels("[1, 2", 3) == {}

# exclude: removes what is stored from that folder, blocks re-collection, leaves a sibling folder alone
app, sibling = tmp / "work" / "app", tmp / "work" / "app2"
secret_pic, shared_pic = (("image/png", base64.b64encode(b).decode()) for b in (b"client diagram", b"pasted png"))
f.save("codex", "inside", turn("q", str(app / "sub"), [secret_pic, shared_pic]))
f.save("codex", "sibling", turn("q", str(sibling)))
assert len(list(f.MEDIA.glob("*/*"))) == 3
f.exclude(str(app))
assert not (f.SESSIONS / "codex/inside.jsonl").exists() and (f.SESSIONS / "codex/sibling.jsonl").exists()
left = sorted(p.read_bytes() for p in f.MEDIA.glob("*/*"))
assert left == [b"pasted jpg", b"pasted png"], "its own image is deleted; one another conversation still uses is kept"
assert f.save("codex", "inside", turn("q", str(app / "sub"), [secret_pic])) == 0 and len(list(f.MEDIA.glob("*/*"))) == 2
assert f.save("codex", "inside", turn("q", str(app / "sub"))) == 0 and not (f.SESSIONS / "codex/inside.jsonl").exists()
assert f.save("codex", "inside", turn("q", str(app.resolve() / "x"))) == 0, "the resolved form of the folder is excluded too"
assert f.save("codex", "nofolder", turn("q")) == 2, "records without a folder are never excluded"
f.exclude(str(app), remove=True)
assert f.excluded() == [] and f.save("codex", "inside", turn("q", str(app / "sub"))) == 2

# OCR pairs: indexed by path, test beats train on overlap, missing images and prediction files ignored
ds = tmp / "ocrset"
for name in ("a.jpg", "b.jpg", "sub/c.jpg", "raw/z.jpg"):
    (ds / name).parent.mkdir(parents=True, exist_ok=True)
    (ds / name).write_bytes(b"img")
write(ds / "train_manifest.jsonl", [{"image": "a.jpg", "text": "ก"}, {"image": str(ds / "b.jpg"), "text": "ข", "source": "s"},
                                    {"image": "gone.jpg", "text": "x"}, {"image": "a.jpg", "text": ""}])
write(ds / "eval/test_set/manifest.jsonl", [{"image": "../../b.jpg", "text": "ข"}])
write(ds / "sub/val.jsonl", [{"image": "c.jpg", "text": "ค"}])
write(ds / "preds/model.jsonl", [{"id": 1, "pred": "x"}])
write(ds / "raw/dump.jsonl", [{"image": "z.jpg", "text": "z"}])
f.add_ocr(ds)
got = {Path(r["image"]).name: r["split"] for r in f.lines(f.STORE / "ocr/ocrset.jsonl")}
assert got == {"a.jpg": "train", "b.jpg": "test", "c.jpg": "val"}, got
prof = json.loads((f.STORE / "profile.json").read_text(encoding="utf-8"))
assert (prof["ocr_pairs"], prof["ocr_test"]) == (2, 1), prof
assert "2 of 2,000 examples" in (f.STORE / "index.html").read_text(encoding="utf-8")

# install: registers with the CLIs it finds, merges into the desktop config without losing other servers
fake = tmp / "fakehome"
bindir = tmp / "bin"
bindir.mkdir()
for exe in ("claude", "codex"):  # no gemini: must be reported as not installed
    if os.name == "nt":
        (bindir / f"{exe}.cmd").write_text('@echo %~n0 %*>> "%USERPROFILE%\\calls.log"\r\n', encoding="utf-8")
    else:
        (bindir / exe).write_text('#!/bin/sh\necho "$(basename "$0") $@" >> "$HOME/calls.log"\n', encoding="utf-8")
        (bindir / exe).chmod(0o755)
desk = [fake / "Library/Application Support/Claude", fake / ".config/Claude"]
for d in desk:
    d.mkdir(parents=True)
    (d / "claude_desktop_config.json").write_text(
        json.dumps({"mcpServers": {"other": {"command": "x"}, "data-factory": {"command": "old"}}, "preferences": {"a": 1}}), encoding="utf-8")
# a bare environment: the real claude/codex/gemini on this machine must not be reachable
system = [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")] if os.name == "nt" else ["/usr/bin", "/bin"]
env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "COMSPEC", "PATHEXT", "TEMP", "TMP")}
env.update(HOME=str(fake), USERPROFILE=str(fake), APPDATA=str(fake / ".config"), PATH=os.pathsep.join([str(bindir), *system]))
script = str(Path(f.__file__).resolve())
out = subprocess.run([sys.executable, script, "install"], capture_output=True, text=True, env=env, check=True).stdout
calls = (fake / "calls.log").read_text(encoding="utf-8")
assert "claude mcp add --scope user noseknows --" in calls and "codex mcp add noseknows --" in calls, calls
assert calls.count(script + " mcp") == 2 and "Gemini CLI      not installed" in out, out
cfg = next(d for d in desk if (d / "claude_desktop_config.json.bak").exists()) / "claude_desktop_config.json"
merged = json.loads(cfg.read_text(encoding="utf-8"))
assert set(merged["mcpServers"]) == {"other", "noseknows"} and merged["preferences"] == {"a": 1}, merged
assert merged["mcpServers"]["noseknows"]["args"] == [script, "mcp"]
assert "claude mcp remove data-factory" in calls and "codex mcp remove data-factory" in calls, "the entry under the old name goes"
# a store and settings made under the old name are found; once there is a new store, that one wins
where = lambda **e: subprocess.run([sys.executable, "-c", "import factory; print(factory.STORE)"], capture_output=True, text=True,
                                   env={**env, **e}, cwd=Path(script).parent, check=True).stdout.strip()
assert where() == str(fake / ".noseknows")
(fake / ".data-factory").mkdir()
assert where() == str(fake / ".data-factory") and where(DATA_FACTORY_HOME="/old") == str(Path("/old"))
(fake / ".noseknows").mkdir()  # only settings in it: the notes are still in the old store
assert where() == str(fake / ".data-factory")
(fake / ".noseknows/brain").mkdir()
assert where() == str(fake / ".noseknows") and where(DATA_FACTORY_HOME="/old", NOSEKNOWS_HOME="/new") == str(Path("/new"))
cfg.write_text("{ broken", encoding="utf-8")  # an unreadable config must be left alone
out = subprocess.run([sys.executable, script, "install", "desktop"], capture_output=True, text=True, env=env, check=True).stdout
assert "config left untouched" in out and cfg.read_text(encoding="utf-8") == "{ broken" and "Codex" not in out, out

# --- search: words in any order, Thai too, one client's conversations never shown for another
ZA = os.path.abspath("/work/za")  # with a drive letter on Windows, as an agent there records it
f.save("codex", "za", [("user", "How did we fix the Supabase auth redirect bug?", "2026-12-01T00:00:00Z", None, ZA),
                       ("assistant", "The URL was missing from the allow list. แก้ที่หน้าตั้งค่า", "2026-12-01T00:01:00Z", "m", ZA)])
(f.STORE / "scopes.txt").write_text(f"{ZA} = za\n", encoding="utf-8")
assert len(f.search("redirect Supabase", scope="za")) == 1 and len(f.search("หน้าตั้งค่า", scope="za")) == 1
assert f.search("zebra Supabase redirect", scope="za"), "falls back to any of the words"
other = "\n".join(f.search("redirect Supabase", scope="yo"))
assert "matches in za" in other and "allow list" not in other and "auth" not in other, other
import brain
brain.save("Redirect fix", "Check the allow list first.", scope="za", source="codex za", said="missing from the allow list")
assert "from codex za, said by the ai" in brain.search("allow list", scope="za")
assert f.heard("codex za", "Supabase auth redirect") == "user"
for bad in ({"source": "codex za", "said": "words nobody said"}, {"source": "codex nope", "said": "allow list"},
            {"source": "codex za"}, {"source": "../../x y", "said": "a"}, {"source": "codex za", "said": "allow list", "remote": True}):
    try:
        brain.save("Refused", "text", **bad)
        raise SystemExit(f"accepted {bad}")
    except ValueError:
        pass
assert b"supabase" in (f.STORE / "sessions.db").read_bytes()
# scopes.txt as people really write it: saved by Notepad, pointing at a link, in another case, for a session that moves on
real = tmp / "real" / "zc"
real.mkdir(parents=True)
try:
    os.symlink(real, tmp / "zc", target_is_directory=True)
except OSError:  # Windows without developer mode cannot make symlinks
    os.rename(real, tmp / "zc")
    real = tmp / "zc"
f.save("codex", "zc", [("user", "quokka budget is secret", "", None, str(real)), ("assistant", "quokka noted", "", "m", str(tmp))])
(f.STORE / "scopes.txt").write_text(f"{tmp / 'zc'} = ZC\n{ZA} = za\n", encoding="utf-8-sig")
assert f.scope_here(str(real)) == f.scope_here(str(tmp / "zc" / "api")) == "zc"
assert "quokka" not in " ".join(f.search("quokka", scope="za")) and len(f.search("quokka", scope="Zc")) == 2
(f.STORE / "scopes.txt").write_text(f"/w/a = a\n/w/a/app = app\n{ZA} = za\n", encoding="utf-8")
f.save("codex", "two", [("user", "numbat one", "", None, "/w/a"), ("user", "numbat two", "", None, "/w/a/app"), ("user", "numbat three", "", None, "/tmp")])
assert [len(f.search("numbat", scope=s)) for s in ("a", "app")] == [2, 3], "each scope finds its own part, and a line about the rest"
assert "three" not in " ".join(f.search("numbat", scope="a")) and "one" not in " ".join(f.search("numbat", scope="app"))
real_platform, sys.platform = sys.platform, "darwin"
assert f.is_excluded("/Work/Acme/api", [Path("/work/acme")]) and not f.is_excluded("/work/acme2", [Path("/work/acme")])
sys.platform = real_platform
assert f.search("สินค้า") == [] and f.save("codex", "zd", [("user", "กินยาแล้ว ซื้อยา", "", None, None)]) and len(f.search("ยา")) == 1
assert f.save("codex", "ze", [("user", "half an emoji \ud83d here", "", None, None)]) == 1, "one odd character must not stop collect"
(f.STORE / "sessions.db").write_bytes(b"damaged " * 500)
assert f.search("redirect Supabase", scope="za"), "a damaged index is rebuilt"
whole = (f.STORE / "sessions.db").read_bytes()
for act in (lambda: f.search("redirect Supabase", scope="za"), lambda: f.forget_index() or True):
    (f.STORE / "sessions.db").write_bytes(whole[:8192] + b"x" * (len(whole) - 8192))  # damaged further in
    assert act()

# what an agent logs belongs to the folder it works in: the client's scope applies, and an excluded folder is not stored
call = lambda name, **a: f.handle("tools/call", {"name": name, "arguments": a})["content"][0]["text"]
(tmp / "zf").mkdir()
(tmp / "zg").mkdir()
(f.STORE / "scopes.txt").write_text(f"{tmp / 'zf'} = zf\n{ZA} = za\n", encoding="utf-8")
for folder, animal in (("zf", "okapi"), ("zg", "tapir")):
    os.environ["CLAUDE_PROJECT_DIR"] = str(tmp / folder)
    call("factory_log", source="grok", prompt=f"{animal} launch code", response="noted")
assert "tapir launch" in call("factory_search", query="tapir") and "okapi launch" not in call("factory_search", query="okapi")
assert "okapi launch" in call("factory_search", query="okapi", scope="zf")
f.exclude(str(tmp / "zf"))
assert not f.search("okapi", scope="zf") and f.search("tapir"), "only what was logged from that folder goes"
os.environ["CLAUDE_PROJECT_DIR"] = str(tmp / "zf")
assert "not saved" in call("factory_log", source="grok", prompt="okapi again", response="noted") and not f.search("okapi", scope="zf")
del os.environ["CLAUDE_PROJECT_DIR"]
f.exclude(str(tmp / "zf"), remove=True)

# --- brain learn: corrections only, nothing sent without --yes, invented quotes dropped, you approve each note
import io, contextlib, learn
f.save("codex", "zb", [("user", "Write the caption for the clip please, short and in Thai language for the page", "", None, ZA),
                       ("assistant", "Here is an English caption.", "", "m", ZA),
                       ("user", "ไม่ใช่ บอกแล้วว่าแคปชั่นต้องเป็นภาษาไทยเสมอ", "", None, ZA), ("assistant", "Sorry.", "", "m", ZA),
                       ("user", "thanks, looks great now", "", None, ZA)])
assert [c["scope"] for c in learn.corrections()] == ["za"], learn.corrections()
f.save("codex", "a newer one", [("assistant", "Done.", "", "m", None), ("user", "No, that is the wrong file", "", None, None)])
os.utime(f.SESSIONS / "codex/zb.jsonl", (1, 1))
assert [c["source"] for c in learn.corrections()] == ["codex zb", "codex a newer one"], "oldest first, whatever the names: learn sends the newest"
(f.SESSIONS / "codex/a-newer-one.jsonl").unlink()
fake_agent = tmp / "agent.py"
fake_agent.write_text("""import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(sys.stdin.buffer.read().decode("utf-8"), encoding="utf-8")
d = {"n": 1, "type": "rule", "title": "Captions in Thai", "content": "Captions are always in Thai."}
sys.stdout.buffer.write(json.dumps([{**d, "quote": sys.argv[2]}]).encode())""", encoding="utf-8")
got, cmd = tmp / "asked.txt", lambda quote: [sys.executable, str(fake_agent), str(tmp / "asked.txt"), quote]
with contextlib.redirect_stdout(io.StringIO()) as said:
    learn.learn(command=cmd("x"))
assert "Nothing was sent" in said.getvalue() and not got.exists()
with contextlib.redirect_stdout(io.StringIO()):
    learn.learn(yes=True, command=cmd("words the user never said"))
assert "ต้องเป็นภาษาไทย" in got.read_text(encoding="utf-8") and not learn.prune() and not learn.corrections()
learn.SEEN.unlink()
with contextlib.redirect_stdout(io.StringIO()):
    learn.learn(yes=True, command=cmd("ต้องเป็นภาษาไทยเสมอ"))
assert len(learn.prune()) == 1 and "Captions" not in brain.start("caption", "za"), "a draft is not a rule yet"
with contextlib.redirect_stdout(io.StringIO()):
    learn.review(lambda _: "s")
    assert len(learn.prune()) == 1
    learn.review(lambda _: "y")
assert not learn.prune() and "RULE Captions are always in Thai." in brain.start("", "za") and "Captions" not in brain.start()
learn.write([{"title": "t", "content": "c", "kind": "rule", "scope": "za", "source": "codex zb", "said": "บอกแล้ว"}])
(f.STORE / "sessions.db").write_bytes(b"damaged " * 500)
with contextlib.redirect_stdout(io.StringIO()) as said:
    f.exclude(ZA)
assert "still quotes a removed conversation" in said.getvalue() and "Redirect fix.md" in said.getvalue()
assert not learn.DRAFTS.read_text(encoding="utf-8"), "exclude drops drafts made from that folder"
assert b"supabase" not in (f.STORE / "sessions.db").read_bytes() and not f.search("redirect Supabase", scope="za"), "excluded text leaves the index too"

# every link in the docs lands on a file, and on a heading that is there
md = {p: p.read_text(encoding="utf-8") for g in ("*.md", "docs/*.md") for p in Path(script).parent.glob(g)}
slug = lambda h: re.sub(r"[^\w\- \u0e00-\u0e7f]", "", h.strip().lower()).replace(" ", "-")
heads = {p.resolve(): {slug(h) for h in re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```", "", t, flags=re.M | re.S), re.M)} for p, t in md.items()}
for p, t in md.items():
    for link in re.findall(r"\]\(([^)\s]+)\)|src=\"([^\"]+)\"", re.sub(r"^```.*?^```|`[^`\n]*`", "", t, flags=re.M | re.S)):
        to, _, part = "".join(link).partition("#")
        if "://" not in to:
            there = (p.parent / to).resolve() if to else p.resolve()
            assert there.exists() and (not part or part in heads[there]), f"{p.name}: broken link {''.join(link)}"
# one version number, wherever it is written
versions = [json.loads((Path(script).parent / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))["version"],
            re.search(r'^version = "(.+)"', (Path(script).parent / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1],
            f.handle("initialize", {})["serverInfo"]["version"]]
assert len(set(versions)) == 1, versions

print("ok")
