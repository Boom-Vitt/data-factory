"""Run: python test_web.py  (uses a temp store; touches nothing real). Runs in CI.
Every note and conversation here is synthetic."""
import base64, hashlib, http.client, json, os, re, shutil, socket, subprocess, sys, tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
os.environ["DATA_FACTORY_HOME"] = str(tmp / "store")
os.environ["DATA_FACTORY_NO_OPEN"] = "1"
# an embedding server that must never be called by looking at a page
trap = socket.create_server(("127.0.0.1", 0))
trap.settimeout(0)
os.environ["DATA_FACTORY_EMBED_URL"] = f"http://127.0.0.1:{trap.getsockname()[1]}/v1/embeddings"
os.environ["DATA_FACTORY_EMBED_MODEL"] = "never"
import brain
import factory as f
import web

ROOT = Path(__file__).resolve().parent
procs = []


def serve(*args):
    p = subprocess.Popen([sys.executable, str(ROOT / "factory.py"), "web", "--port", "0", *args], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, encoding="utf-8")
    procs.append(p)
    line = p.stdout.readline()
    assert line.startswith("factory and brain: http://127.0.0.1:"), line + (p.stderr.read() if p.poll() is not None else "")
    return int(re.search(r":(\d+)/", line)[1])


def ask(port, path="/", method="GET", host=None, headers=(), body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.putrequest(method, path, skip_host=True)
    for h in [host or f"127.0.0.1:{port}"] if not isinstance(host, list) else host:
        c.putheader("Host", h)
    for k, v in headers:
        c.putheader(k, v)
    if body is not None:
        c.putheader("Content-Length", str(len(body)))
    c.endheaders(body)
    r = c.getresponse()
    out = r.status, r.headers, r.read().decode("utf-8")
    c.close()
    return out


def data(page):
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)[1])


def files():
    return {p.relative_to(f.STORE).as_posix(): p.read_bytes() for p in f.STORE.rglob("*") if p.is_file()} if f.STORE.exists() else None


try:
    # --- an empty brain: a friendly message with the command that adds the first note, and nothing created on disk
    port = serve()
    for path in ("/", "/brain"):
        code, _, page = ask(port, path)
        d = data(page)
        assert code == 200 and d["notes"] == [] and d["command"].endswith("brain add my-notes"), (code, d)
        assert "สมองยังว่างอยู่" in page and str(ROOT / "factory.py") in d["command"] and d["folder"] == str(brain.NOTES)
    code, _, page = ask(port, "/factory")
    assert code == 200 and "ยังไม่ได้เก็บอะไร" in page
    assert files() is None, "looking at the pages must not create a store"

    # --- notes appear on the next load: Thai, links, shared tags; untrusted text stays text; hidden notes stay out
    evil = "</script><img src=x onerror=alert(1)>"
    n = brain.NOTES
    (n / "งาน").mkdir(parents=True)
    (n / ".trash").mkdir()
    (n / "ภาษีมูลค่าเพิ่ม.md").write_text("---\ntags: [ภาษี]\n---\n# หัวข้อ\n\nยื่นทุกเดือน ดู [[ใบกำกับภาษี]]\n", encoding="utf-8")
    (n / "งาน" / "ใบกำกับภาษี.md").write_text("เก็บให้ครบ #ภาษี\n", encoding="utf-8")
    (n / "evil.md").write_text(f'---\ntitle: "{evil}"\ntags: ["{evil}", ภาษี]\n---\n{evil} <!-- __DATA__ __SCENE__ {evil}\n', encoding="utf-8")
    (n / "evil 2.md").write_text(f'---\ntags: ["{evil}"]\n---\nkey sk-{"b" * 30}\n', encoding="utf-8")
    (n / ".trash" / "gone.md").write_text("HIDDENNOTE", encoding="utf-8")
    (n / "not a note.json").write_text("HIDDENNOTE", encoding="utf-8")
    f.save("codex", "s1", [("user", evil + " please look at this conversation and tell me what it does", None, None, None),
                           ("assistant", "ok", None, None, None)])
    before = files()
    for path in ("/", "/brain"):
        code, _, page = ask(port, path)
        d = data(page)
        at = {o["path"]: i for i, o in enumerate(d["notes"])}
        assert set(at) == {"ภาษีมูลค่าเพิ่ม.md", "งาน/ใบกำกับภาษี.md", "evil.md", "evil 2.md"}, at
        vat, bill, bad, bad2 = (at[k] for k in ("ภาษีมูลค่าเพิ่ม.md", "งาน/ใบกำกับภาษี.md", "evil.md", "evil 2.md"))
        assert d["notes"][vat]["title"] == "ภาษีมูลค่าเพิ่ม" and d["notes"][vat]["text"] == "ยื่นทุกเดือน ดู ใบกำกับภาษี"
        assert d["links"] == [sorted((vat, bill))], d["links"]
        shared = {label: who for label, who in d["shared"]}
        assert shared["#ภาษี"] == sorted((vat, bill, bad)) and shared["#" + evil] == sorted((bad, bad2)), shared
        assert d["notes"][bad]["title"] == evil and d["notes"][bad]["text"].startswith(evil), "kept as it was written, as text"
        assert "<img" not in page and "HIDDENNOTE" not in page and "sk-bbb" not in page
        assert page.count("</script>") == 2 and not re.search(r"innerHTML|insertAdjacentHTML|document\.write", page)
    code, _, page = ask(port, "/factory")
    assert code == 200 and "<img" not in page and "&lt;img" in page and "โรงงานข้อมูล" in page

    # --- each page allows its own script and nothing from outside
    for path in ("/", "/brain", "/factory"):
        code, h, page = ask(port, path)
        csp, script = h["Content-Security-Policy"], page.rpartition("<script>")[2].partition("</script>")[0]
        assert f"script-src 'sha256-{base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()}'" in csp, csp
        assert csp.startswith("default-src 'none'") and "frame-ancestors 'none'" in csp and "Access-Control-Allow-Origin" not in h
        assert h["Cache-Control"] == "no-store" and not re.search(r"(src|href)=[\"']?(https?:)?//|url\(|@import|fetch\(", page), path
        got = ask(port, path, "HEAD")
        assert got[0] == 200 and got[2] == "" and int(got[1]["Content-Length"]) > 1000
    assert all('href="/"' in ask(port, path)[2] for path in ("/brain", "/factory")), "a way back"

    # --- a broken index neither breaks the page nor is touched by it
    for broken in (b"this is not a database\n" * 200, b""):
        brain.DB.write_bytes(broken)
        assert len(data(ask(port, "/brain")[2])["notes"]) == 4 and brain.DB.read_bytes() == broken
    brain.DB.unlink()
    assert files() == before, "the pages write nothing"

    # --- a note that cannot be read, or stops the indexer halfway, is counted and hides no other note
    (n / "half.md").write_text('---\ntags: [ok, "\\ud83d"]\n---\nsee [[evil]]\n', encoding="utf-8")  # half an emoji, after a link
    (n / "locked").mkdir()
    (n / "locked" / "x.md").write_text("x", encoding="utf-8")
    (n / "locked").chmod(0o444)  # listed but not entered, as after chmod -R 644; Windows and root ignore it
    code, _, page = ask(port, "/brain")
    (n / "locked").chmod(0o755)
    shutil.rmtree(n / "locked")
    (n / "half.md").unlink()
    assert code == 200 and data(page)["unread"] and {o["path"] for o in data(page)["notes"]} - {"locked/x.md"} == set(at), page[-300:]
    if os.name != "nt" and os.geteuid():  # Windows and root ignore these permissions
        n.chmod(0)
        code, _, page = ask(port, "/brain")
        n.chmod(0o755)
        assert code == 500 and "PermissionError" in page, "a brain that may not be read must not look empty"

    # --- only this computer, asked for by its own name, and only to read
    for host in (f"localhost:{port}", f"LOCALHOST:{port}", f"[::1]:{port}"):
        assert ask(port, host=host)[0] == 200, host
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1", "localhost:1", f"localhost:{port}.evil.example", f"127.0.0.1:{port}@evil.example",
                 [], [f"127.0.0.1:{port}", "evil.example"]):
        for path in ("/", "/brain", "/factory", "/nope"):
            code, _, page = ask(port, path, host=host)
            assert code == 403 and page == "forbidden", (host, path, code)
    assert ask(port, headers=[("X-Forwarded-For", "203.0.113.9")])[0] == 403, "a proxy would open it to other people"
    for path in ("/nope", "/index.html", "/brain/", "/../factory.py", "/%2e%2e/factory.py", "/brain/notes/evil.md", "http://evil.example/"):
        assert ask(port, path)[0] == 404, path
    for method in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
        code, h, _ = ask(port, "/brain", method, body=b"x" * 200_000)
        assert code == 405 and h["Allow"] == "GET, HEAD", (method, code)
        assert ask(port, "/brain", method, host="evil.example", body=b"x")[0] == 403
    assert files() == before
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:  # no packet is sent: this only finds the address other machines would use
        probe.connect(("192.0.2.1", 9))
        outside = probe.getsockname()[0]
    except OSError:
        outside = "127.0.0.1"
    probe.close()
    if not outside.startswith("127."):
        with socket.socket() as s:
            s.settimeout(3)
            assert s.connect_ex((outside, port)) != 0, "listening beyond this computer"

    # --- a port in use, and a missing folder, are one plain line
    for args, said in ((["--port", str(port)], f"port {port} is already in use"), (["--port", "99999"], "cannot listen"),
                       (["--notes", str(tmp / "nowhere")], "no such folder")):
        r = subprocess.run([sys.executable, str(ROOT / "factory.py"), "web", *args], capture_output=True, encoding="utf-8", timeout=60)
        assert r.returncode == 1 and said in r.stderr and len(r.stderr.strip().splitlines()) == 1, r.stderr
    r = subprocess.run([sys.executable, str(ROOT / "factory.py"), "web", "--host", "0.0.0.0"], capture_output=True, encoding="utf-8", timeout=60)
    assert r.returncode == 2, "there is no way to listen elsewhere"

    # --- a copied notes folder, e.g. a backup from a VPS, is only read
    copy = tmp / "brain-backup"
    copy.mkdir()
    (copy / "โน้ตจาก VPS.md").write_text("สำรองไว้แล้ว\n", encoding="utf-8")
    (copy / ".obsidian").mkdir()
    (copy / ".obsidian" / "x.md").write_text("HIDDENNOTE", encoding="utf-8")
    d = data(ask(serve("--notes", str(copy)), "/brain")[2])
    assert [o["title"] for o in d["notes"]] == ["โน้ตจาก VPS"] and d["command"] == "" and len(list(copy.rglob("*"))) == 3

    # --- every word of the factory page has its Thai, and the file:// page keeps its English
    said = []

    def thai(text, **values):
        said.append(web.thai(text, **values))
        return said[-1]

    none = dict.fromkeys(("asked", "thai", "steer", "brief", "review", "summary", "ocr", "ocr_pairs", "ocr_test"), 0)
    for counts in (none, {**none, "ocr": 5, "ocr_pairs": 9, "ocr_test": 2, "asked": 9999, "steer": 9999, "summary": 999}):
        f.recommendations(counts, 5, thai)
        f.facts(lambda: counts, thai)
    f.more_sources((), thai)
    f.more_sources(("chatgpt", "claude-chat", "grok"), thai)
    assert len(said) > 100 and not [t for t in said if t and not f.THAI.search(t)], [t for t in said if not f.THAI.search(t)]
    assert all(text in f.PAGE for text in web.WORDS), [t for t in web.WORDS if t not in f.PAGE]
    page = f.dashboard().read_text(encoding="utf-8")
    assert "What you can train with this data" in page and "โรงงานข้อมูล" not in page and 'href="/"' not in page

    try:
        trap.accept()
        raise AssertionError("a page called the embedding server")
    except BlockingIOError:
        pass
finally:
    for p in procs:
        p.kill()
        p.communicate()
print("ok")
