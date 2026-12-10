#!/usr/bin/env python3
"""Phase 2 harvester: one generic engine + a source table. Resumable, license-gated, NAS-throttled.

Run:  ~/.venvs/phase2/bin/python phase2_harvest.py --only llm,coding   (default: all)
      --dry-run  (no NAS writes, tiny sample)     --selfcheck  (offline unit checks)
Layout: <NAS>/phase2/<category>/<subcategory>/<source>-<run>-<n>.jsonl (+ media tar shards, raw/)
State : ~/data-factory-staging/phase2_state.sqlite (mirrored to <NAS>/phase2/state/). No launchd/cron.
"""
import argparse, glob, gzip, hashlib, io, json, os, re, shutil, sqlite3, statistics, subprocess, sys, tarfile
import time, unicodedata, zlib, zipfile
from datetime import datetime, timezone
from pathlib import Path

NAS = Path(os.environ.get("DF_NAS", "~/nas-models/data-factory")).expanduser()
P2 = NAS / "phase2"
STAGE = Path(os.environ.get("DF_STAGE", "~/data-factory-staging")).expanduser()
PROBE = NAS / "handoffs/thai-ocr-pilot-20261203/nas_probe.py"
RUN = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M")
GiB = 1 << 30
MAX_ADD, MIN_FREE, MAX_STAGE = 1024 * GiB, int(1.5 * 1024 * GiB), 30 * GiB
DRY = False

# ---- license gate (Phase 1 set + ODC-By + public-domain gov + permissive-custom feeds) ----
OK_LIC = {"mit", "apache-2.0", "cc0-1.0", "cc-by-4.0", "cc-by-3.0", "odc-by", "bsd-3-clause", "bsd-2-clause",
          "isc", "unlicense", "ofl-1.1", "us-gov-pd", "cve-terms-of-use", "mitre-tou"}
CODE_LIC = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0", "0bsd"}
SHAREALIKE = ("sa", "gpl", "agpl", "lgpl")
CC_YT = "creative commons"

# ---- source table: id -> spec. kind: hfp (parquet stream) | hfj (json/jsonl) | fleurs | yt | cyber_* ----
def S(id, cat, sub, kind, lic, **kw): return dict(id=id, category=cat, subcategory=sub, kind=kind, license=lic, **kw)
SOURCES = [
 S("fineweb2_tha", "llm", "web_th", "hfp", "odc-by", repo="HuggingFaceFW/fineweb-2", files=["data/tha_Thai/train/000_00000.parquet"],
   langs={"th"}, max_rows=150000, min_len=300, long_at=4000, url_col="url"),
 S("fineweb_edu_en", "llm", "web_en", "hfp", "odc-by", repo="HuggingFaceFW/fineweb-edu", files=["sample/10BT/000_00000.parquet"],
   langs={"en"}, max_rows=150000, min_len=500, long_at=4000, url_col="url"),
 S("numina_math", "llm", "reasoning_math", "hfp", "apache-2.0", repo="AI-MO/NuminaMath-CoT", files=["data/train-00000-of-00005.parquet"],
   langs={"en"}, max_rows=60000, min_len=80, mapper="qa:problem:solution"),
 S("code_instructions_122k", "coding", "instruct", "hfj", "apache-2.0", repo="TokenBender/code_instructions_122k_alpaca_style",
   files=["code_instructions_120k.json"], langs={"en"}, max_rows=120000, min_len=40, mapper="alpaca", code=True),
 S("react_code_instructions", "coding", "instruct_frontend", "hfj", "mit", repo="cfahlgren1/react-code-instructions",
   files=["data/data_ed7e68fb-44fe-47fc-b603-0279f2f8a7ca.jsonl"], langs={"en"}, max_rows=20000, min_len=100, code=True),
 S("stack_smol_readable", "coding", "pretrain_code", "hfp", "odc-by", repo="BEE-spoke-data/the-stack-smol-xl-readable",
   files=["data/train-00000-of-00003-3debaf16ce325fe6.parquet"], langs=None, max_rows=100000, min_len=200, long_at=6000,
   text_col="text", code=True, row_lic="max_stars_repo_licenses"),
 S("iapp_th_handwriting", "ocr", "handwriting_th", "hfp", "apache-2.0", repo="iapp/thai_handwriting_dataset",
   files=["train-0000.parquet", "train-0001.parquet"], langs=None, max_rows=20000, min_len=1, text_col="text", media_col="image"),
 S("docvqa_single_page", "vlm", "document_vqa", "hfp", "mit", repo="pixparse/docvqa-single-page-questions",
   files=["data/train-00000-of-00036.parquet"], langs=None, max_rows=6000, min_len=1, mapper="qa:question:answers", media_col="image"),
 S("chartqapro", "vlm", "chart_qa", "hfp", "mit", repo="ahmed-masry/ChartQAPro", files=["data/test-00000-of-00001.parquet"],
   langs=None, max_rows=3000, min_len=1, mapper="qa:Question:Answer", media_col="image"),
 S("website_screenshots", "vlm", "screenshots_ui", "hfp", "mit", repo="Zexanima/website_screenshots_image_dataset",
   files=["data/train-00000-of-00001.parquet"], langs=None, max_rows=3000, min_len=0, mapper="objects", media_col="image"),
 S("fleurs_th_en", "asr", "speech_th_en", "fleurs", "cc-by-4.0", repo="google/fleurs", sets=[("th_th", "th"), ("en_us", "en")], splits=["dev", "test", "train"],
   max_gb=4.0),
 S("yt_boombignose", "asr", "youtube_owner", "yt", "owner-own-content", channel="https://www.youtube.com/@boombignose/videos", max_videos=40, mode="owner"),
 S("yt_cc_th", "asr", "youtube_cc", "yt", "youtube-cc-by", mode="cc", max_videos=30, max_dur=1500,
   queries=["สอนภาษาไทย บรรยาย", "สัมภาษณ์ ภาษาไทย", "ข่าว ภาษาไทย", "thai lecture", "tutorial thai programming"]),
 S("nvd", "cyber", "cve_nvd", "cyber_nvd", "us-gov-pd", url="https://services.nvd.nist.gov/rest/json/cves/2.0"),
 S("cvelistv5", "cyber", "cve_list", "cyber_cvelist", "cve-terms-of-use", url="https://github.com/CVEProject/cvelistV5"),
 S("cwe", "cyber", "cwe", "cyber_cwe", "mitre-tou", url="https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"),
 S("capec", "cyber", "capec", "cyber_capec", "mitre-tou", url="https://capec.mitre.org/data/xml/capec_latest.xml"),
 S("attack", "cyber", "mitre_attack", "cyber_attack", "mitre-tou",
   url="https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"),
 S("cisa_kev", "cyber", "kev", "cyber_kev", "us-gov-pd", url="https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"),
 S("ghsa", "cyber", "advisories_ghsa", "cyber_ghsa", "cc-by-4.0", url="https://codeload.github.com/github/advisory-database/tar.gz/refs/heads/main"),
 S("osv", "cyber", "advisories_osv", "cyber_osv", "cc-by-4.0", ecosystems=["PyPI", "npm", "Go", "crates.io", "Maven", "RubyGems", "Packagist", "NuGet"]),
]
TO_BUY_NOTES = [  # unclear / restricted: recorded as notes, not data
 ("exploit-db", "GPL + working exploit code: out of scope (defensive-only rule)"),
 ("common_voice (HF mirrors)", "gated / account login required; Phase 1 already holds 21k CC0 Thai clips"),
 ("hotdogs/thai-speech-20k", "CC-BY card but transcripts look machine-garbled: quality fail"),
 ("wikipedia, singletongue/*, Thai wiki", "CC-BY-SA -> ShareAlike area only; not harvested in round 1"),
 ("iapp/thai_handwriting_dataset shards 2+", "licensed OK, deferred for size (9 GB total)"),
 ("DuckerMaster/Thai-Synth-Receipts", "MIT, but 45k tiny files; needs pair-packer, round 2"),
 ("YouTube non-CC third-party channels", "ToS / copyright: not downloaded by rule"),
]

# ---- text preprocessing ----
sys.path.insert(0, str(Path(__file__).parent))
from corpus_factory import redact as _redact  # Phase 1 PII/secret/unicode scrub (stdlib only)
PHONE_RE = re.compile(r"(?<!\d)(?:\+66|0)[\s-]?[1-9]\d?[\s-]?\d{3}[\s-]?\d{3,4}(?!\d)")
TH_ID_RE = re.compile(r"(?<!\d)\d{13}(?!\d)")
TH_RE = re.compile(r"[฀-๿]")
LAT_RE = re.compile(r"[A-Za-z]")
EN_STOP = {"the", "of", "and", "to", "in", "is", "that", "for", "with", "on", "as", "are", "this", "was", "it"}
THAI_FIX = [("ํา", "ำ"), ("ํ า", "ำ")]

def th_id_ok(s):
    return s.isdigit() and (11 - sum(int(s[i]) * (13 - i) for i in range(12)) % 11) % 10 == int(s[12])

def normalize(t):
    t = unicodedata.normalize("NFC", t or "")
    for a, b in THAI_FIX: t = t.replace(a, b)
    t = _redact(t)
    t = PHONE_RE.sub("[PHONE_REDACTED]", t)
    t = TH_ID_RE.sub(lambda m: "[TH_ID_REDACTED]" if th_id_ok(m.group()) else m.group(), t)
    return re.sub(r"[ \t]+\n", "\n", t).strip()

def lang_id(t):
    s = t[:3000]; th, la = len(TH_RE.findall(s)), len(LAT_RE.findall(s))
    if th + la < 20: return "other"
    if th / (th + la) > 0.3: return "th"
    w = re.findall(r"[a-z]+", s.lower())
    return "en" if w and sum(x in EN_STOP for x in w) / len(w) > 0.08 else "other"

def quality(t, spec):
    if len(t) < spec.get("min_len", 1): return "too_short"
    if len(t) > 400_000: return "too_long"
    if spec.get("code") or spec["kind"].startswith("cyber"): return None
    letters = sum(c.isalpha() for c in t[:5000])
    if t and letters / min(len(t), 5000) < 0.5 and not spec.get("media_col"): return "low_alpha"
    lines = [l for l in t.split("\n") if l.strip()]
    if len(lines) > 8 and len(set(lines)) / len(lines) < 0.5: return "repetitive"
    return None

def simhash(t):
    s = re.sub(r"\s+", " ", t[:800]); v = [0] * 64
    for i in range(0, max(len(s) - 4, 1), 2):
        g = s[i:i + 5].encode(); h = zlib.crc32(g) | (zlib.crc32(g, 7) << 32)
        for b in range(64): v[b] += 1 if h >> b & 1 else -1
    return sum(1 << b for b in range(64) if v[b] > 0)

# ---- state: dedup, cursors, manifest, NAS stats ----
class State:
    def __init__(s, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        s.c = sqlite3.connect(path); s.c.execute("pragma journal_mode=wal")
        s.c.executescript("""create table if not exists seen(sha text primary key, source text);
        create table if not exists sim(b0 int,b1 int,b2 int,b3 int,h text);
        create index if not exists i0 on sim(b0);create index if not exists i1 on sim(b1);
        create index if not exists i2 on sim(b2);create index if not exists i3 on sim(b3);
        create table if not exists cursor(source text primary key, v text);
        create table if not exists manifest(source text primary key, category text, subcategory text, license text, url text,
          rows int default 0, bytes int default 0, files int default 0, hours real default 0, rejects text default '{}', updated text);
        create table if not exists kv(k text primary key, v text);""")
        s.p1 = set()
        for f in ["state/row_dedup.db", "catalog/rows_dedup.sqlite"]:
            try:
                c = sqlite3.connect(f"file:{NAS / f}?mode=ro", uri=True)
                s.p1 |= {r[0] for r in c.execute("select text_sha256 from rows")}
            except Exception: pass
        try:
            c = sqlite3.connect(f"file:{NAS / 'state/dedup.sqlite'}?mode=ro", uri=True)
            s.p1 |= {r[0] for r in c.execute("select content_sha256 from items")}
        except Exception: pass
    def get(s, k, d=None):
        r = s.c.execute("select v from kv where k=?", (k,)).fetchone(); return json.loads(r[0]) if r else d
    def put(s, k, v): s.c.execute("insert or replace into kv values(?,?)", (k, json.dumps(v))); s.c.commit()
    def cur(s, src): r = s.c.execute("select v from cursor where source=?", (src,)).fetchone(); return json.loads(r[0]) if r else {}
    def setcur(s, src, v): s.c.execute("insert or replace into cursor values(?,?)", (src, json.dumps(v))); s.c.commit()
    def dup(s, sha, text, near):
        if sha in s.p1: return "dup_phase1"
        if s.c.execute("select 1 from seen where sha=?", (sha,)).fetchone(): return "dup_exact"
        if near and len(text) >= 200:
            h = simhash(text); b = [(h >> (16 * i)) & 0xFFFF for i in range(4)]
            for r in s.c.execute("select h from sim where b0=? or b1=? or b2=? or b3=?", b):
                if bin(int(r[0]) ^ h).count("1") <= 3: return "dup_near"
            s.c.execute("insert into sim values(?,?,?,?,?)", (*b, str(h)))
        return None
    def mark(s, sha, src): s.c.execute("insert or ignore into seen values(?,?)", (sha, src))
    def manifest(s, spec, rows=0, bytes_=0, files=0, hours=0.0, rej=None):
        r = s.c.execute("select rows,bytes,files,hours,rejects from manifest where source=?", (spec["id"],)).fetchone()
        o = json.loads(r[4]) if r else {}
        for k, v in (rej or {}).items(): o[k] = o.get(k, 0) + v
        R = (r[0] if r else 0) + rows, (r[1] if r else 0) + bytes_, (r[2] if r else 0) + files, (r[3] if r else 0) + hours
        s.c.execute("insert or replace into manifest values(?,?,?,?,?,?,?,?,?,?,?)", (spec["id"], spec["category"], spec["subcategory"],
                    spec["license"], spec.get("url") or spec.get("repo") or spec.get("channel", ""), *R, json.dumps(o), RUN))
        s.c.commit()

# ---- NAS protection ----
class Nas:
    def __init__(s, st):
        s.st, s.bad, s.last, s.base = st, 0, 0.0, st.get("nas_base")
        s.worst = st.get("nas_worst", 0.0); s.pauses = st.get("nas_pauses", 0)
    def p50(s):
        try:
            o = subprocess.run([sys.executable if False else "/usr/bin/python3", str(PROBE)], capture_output=True, text=True, timeout=120).stdout
            return float(re.search(r"p50=([\d.]+)ms", o).group(1))
        except Exception: return 9999.0
    def baseline(s):
        if DRY: s.base = 25.0; return
        s.base = statistics.median(s.p50() for _ in range(3)); s.st.put("nas_base", s.base); s.st.put("nas_base_run", RUN)
        print(f"nas baseline p50={s.base}ms", flush=True)
    def gate(s, force=False):
        if DRY or (not force and time.time() - s.last < 180): return
        while True:
            v = s.p50(); s.last = time.time(); s.worst = max(s.worst, v if v < 9999 else s.worst)
            s.st.put("nas_worst", s.worst)
            if v > 3 * s.base or v > 100: s.bad += 1
            else: s.bad = 0; break
            if s.bad >= 2:
                s.pauses += 1; s.st.put("nas_pauses", s.pauses); print(f"NAS PAUSE p50={v}ms", flush=True); time.sleep(120)
            else: time.sleep(20)
        du = shutil.disk_usage(NAS)
        if du.free < MIN_FREE: sys.exit(f"NAS free {du.free / GiB:.0f}GiB < 1.5TiB: stop")
        if s.st.get("added", 0) > MAX_ADD: sys.exit("phase2 1TiB cap reached")
    def put(s, local, rel):
        """copy staging file to NAS (tmp + rename), verify size, delete staging."""
        local = Path(local); sz = local.stat().st_size
        if DRY: local.unlink(); return sz
        s.gate(); dst = P2 / rel; dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + ".part")
        with open(local, "rb") as a, open(tmp, "wb") as b:
            while ch := a.read(8 << 20): b.write(ch); time.sleep(0.02)
        if tmp.stat().st_size != sz: sys.exit(f"verify failed {rel}")
        os.replace(tmp, dst); local.unlink(); s.st.put("added", s.st.get("added", 0) + sz); return sz

def stage_used(): return sum(f.stat().st_size for f in STAGE.rglob("*") if f.is_file()) if STAGE.exists() else 0

# ---- sink: shards of rows (+ media tars) per source ----
class Sink:
    def __init__(s, spec, st, nas):
        s.spec, s.st, s.nas, s.n, s.rej, s.rows, s.bytes, s.files, s.hours = spec, st, nas, 0, {}, 0, 0, 0, 0.0
        s.dir = STAGE / spec["id"]; s.dir.mkdir(parents=True, exist_ok=True); s.fh = s.tar = None; s.k = 0; s.mk = 0
        s.limit = 20 if DRY else spec.get("max_rows", 10**9)
        s.prev = (st.c.execute("select rows from manifest where source=?", (spec["id"],)).fetchone() or [0])[0]
    def full(s): return s.rows >= s.limit
    def reject(s, why): s.rej[why] = s.rej.get(why, 0) + 1
    def _rel(s, ext):
        sp = s.spec; return f"{sp['category']}/{sp['subcategory']}/{sp['id']}-{RUN}-{s.k:04d}{ext}"
    def add(s, text, fields=None, media=None, ext="jpg", url="", lic=None, sub=None, extra=None, near=True, rec_lang=None):
        sp = s.spec
        text = normalize(text) if text else ""
        if not text and not media: return s.reject("empty")
        why = quality(text, sp) if text else None
        lg = rec_lang or ("code" if sp.get("code") else lang_id(text) if text else "other")
        if not why and sp.get("langs") and lg not in sp["langs"] and text and not sp.get("code"): why = "lang_mismatch"
        if why: return s.reject(why)
        sha = hashlib.sha256((text + "\0").encode() + (media or b"")).hexdigest()
        why = s.st.dup(sha, text, near and not media)
        if why: return s.reject(why)
        s.st.mark(sha, sp["id"])
        sub = sub or sp["subcategory"]
        if sp.get("long_at") and len(text) >= sp["long_at"]: sub = "long_form"  # "MTP" interpretation: long-form clean text/code
        rec = dict(id=f"{sp['id']}:{sha[:16]}", category=sp["category"], subcategory=sub, source=sp["id"], license=lic or sp["license"],
                   url=url or sp.get("url", ""), sha256=sha, lang=lg)
        if text: rec["text"] = text
        if fields: rec["fields"] = fields
        if extra: rec.update(extra)
        if media:
            if s.tar is None:
                s.mk += 1; s.tarp = s.dir / f"{sp['id']}-{RUN}-m{s.mk:04d}.tar"; s.tar = tarfile.open(s.tarp, "w")
            name = f"{sha[:24]}.{ext}"; ti = tarfile.TarInfo(name); ti.size = len(media); s.tar.addfile(ti, io.BytesIO(media))
            rec["media"] = f"phase2/{sp['category']}/{sp['subcategory']}/{s.tarp.name}#{name}"
            if s.tar.fileobj.tell() > (256 << 20): s._close_tar()
        if s.fh is None: s.jp = s.dir / f"{sp['id']}-{RUN}-{s.k:04d}.jsonl"; s.fh = open(s.jp, "w")
        s.fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); s.rows += 1
        if s.fh.tell() > (64 << 20): s.flush()
    def _close_tar(s):
        if s.tar:
            s.tar.close(); s.tar = None
            s.bytes += s.nas.put(s.tarp, f"{s.spec['category']}/{s.spec['subcategory']}/{s.tarp.name}"); s.files += 1
    def flush(s):
        if s.fh:
            s.fh.close(); s.fh = None; s.bytes += s.nas.put(s.jp, s._rel(".jsonl")); s.files += 1; s.k += 1
    def close(s):
        s.flush(); s._close_tar()
        s.st.manifest(s.spec, s.rows, s.bytes, s.files, s.hours, s.rej)
        print(f"[{s.spec['id']}] +{s.rows} rows rej={s.rej} bytes={s.bytes >> 20}MB", flush=True)
        shutil.rmtree(s.dir, ignore_errors=True)

# ---- generic row mapping ----
def row_text(r, spec):
    m = spec.get("mapper", "")
    if m.startswith("qa:"):
        _, q, a = m.split(":"); qv, av = r.get(q), r.get(a)
        qv = qv[0] if isinstance(qv, list) and qv else qv; av = av[0] if isinstance(av, list) and av else av
        return f"Question: {qv}\nAnswer: {av}", {"question": qv, "answer": av}
    if m == "alpaca":
        i = r.get("instruction", ""); inp = r.get("input", ""); o = r.get("output", "")
        return f"{i}\n{inp}\n\n{o}".strip(), {"instruction": i, "input": inp, "output": o}
    if m == "objects": return "", {"objects": json.dumps(r.get("objects"), ensure_ascii=False)[:2000], "w": r.get("width"), "h": r.get("height")}
    tc = spec.get("text_col")
    if tc: return r.get(tc) or "", None
    if "messages" in r and r["messages"]:
        return "\n".join(f"{x.get('role', x.get('from', ''))}: {x.get('content', x.get('value', ''))}" for x in r["messages"]), None
    for k in ("text", "content", "output"):
        if r.get(k): return r[k], None
    return " ".join(str(v) for v in r.values() if isinstance(v, str)), None

def lic_row_ok(spec, r):
    col = spec.get("row_lic")
    if not col: return True
    ls = [x.lower() for x in (r.get(col) or [])]
    return bool(ls) and all(x in CODE_LIC for x in ls)

def check_repo_license(spec):
    from huggingface_hub import HfApi
    i = HfApi().dataset_info(spec["repo"]); lic = [t[8:] for t in i.tags if t.startswith("license:")]
    if i.gated or not lic or lic[0] not in OK_LIC or any(x in lic[0] for x in SHAREALIKE) or lic[0] != spec["license"]:
        raise RuntimeError(f"license gate: {spec['repo']} card={lic} gated={i.gated}")

def harvest_hf(spec, st, nas):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download
    check_repo_license(spec); sk = Sink(spec, st, nas); cur = st.cur(spec["id"]); fs = HfFileSystem()
    mc = spec.get("media_col"); fi0, rg0 = cur.get("file", 0), cur.get("rg", 0)
    try:
        for fi, f in enumerate(spec["files"]):
            if fi < fi0: continue
            if spec["kind"] == "hfp":
                pf = pq.ParquetFile(fs.open(f"datasets/{spec['repo']}/{f}"))
                for rg in range(rg0 if fi == fi0 else 0, pf.num_row_groups):
                    nas.gate()
                    for r in pf.read_row_group(rg).to_pylist():
                        if sk.full(): break
                        feed(spec, sk, r, mc)
                    st.setcur(spec["id"], {"file": fi, "rg": rg + 1})
                    if sk.full(): break
            else:
                p = hf_hub_download(spec["repo"], f, repo_type="dataset", local_dir=str(STAGE / "dl"))
                rows = json.load(open(p)) if p.endswith(".json") else (json.loads(l) for l in open(p))
                for n, r in enumerate(rows):
                    if sk.full(): break
                    if n < cur.get("row", 0) and fi == fi0: continue
                    feed(spec, sk, r, mc)
                os.unlink(p)
            if sk.full(): break
            st.setcur(spec["id"], {"file": fi + 1, "rg": 0})
    finally: sk.close()

def feed(spec, sk, r, mc):
    if not lic_row_ok(spec, r): return sk.reject("row_license")
    text, fields = row_text(r, spec); media = None; ext = "jpg"
    if mc:
        v = r.get(mc); media = v.get("bytes") if isinstance(v, dict) else v
        if not media: return sk.reject("no_media")
        ext = "png" if media[:4] == b"\x89PNG" else "jpg"
    sk.add(text, fields, media, ext, url=r.get(sk.spec.get("url_col", "-"), "") or "")

# ---- ASR: FLEURS ----
def harvest_fleurs(spec, st, nas):
    from huggingface_hub import hf_hub_download
    check_repo_license(spec); sk = Sink(spec, st, nas); done = st.cur(spec["id"]).get("done", [])
    try:
        for loc, lg in spec["sets"]:
            for sp in spec["splits"]:
                key = f"{loc}/{sp}"
                if key in done or (lg == "en" and sp == "train") or (DRY and done): continue
                tsv = hf_hub_download(spec["repo"], f"data/{loc}/{sp}.tsv", repo_type="dataset", local_dir=str(STAGE / "dl"))
                tr = {}
                for l in open(tsv, encoding="utf8"):
                    c = l.rstrip("\n").split("\t")
                    if len(c) >= 4: tr[c[1]] = c[3]  # file name -> normalized transcript (col 3 raw: c[2])
                tp = hf_hub_download(spec["repo"], f"data/{loc}/audio/{sp}.tar.gz", repo_type="dataset", local_dir=str(STAGE / "dl"))
                with tarfile.open(tp) as t:
                    for m in t:
                        if not m.isfile() or not m.name.endswith(".wav"): continue
                        wav = t.extractfile(m).read(); fn = os.path.basename(m.name); dur = max(len(wav) - 44, 0) / 32000.0
                        add_audio(sk, tr.get(fn, ''), wav, dur, lg, sp, loc)
                        if DRY and sk.rows >= 5: break
                os.unlink(tp); st.setcur(spec["id"], {"done": done + [key]}); done.append(key)
    finally: sk.close()

def add_audio(sk, text, wav, dur, lg, sp, loc):
    """store 16k mono flac via ffmpeg (FLEURS wavs are already 16 kHz mono)."""
    flac = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "flac", "pipe:1"], input=wav, capture_output=True).stdout
    before = sk.rows; sk.add(text, {"duration_s": round(dur, 2), "split": sp, "locale": loc}, flac, "flac", url="https://huggingface.co/datasets/google/fleurs", near=False, rec_lang=lg)
    if sk.rows > before: sk.hours += dur / 3600

# ---- ASR: YouTube (owner channel + CC-licensed only; audio only; no cookies) ----
YT = ["yt-dlp", "--no-warnings", "--no-cookies", "--sleep-requests", "1", "--sleep-interval", "5", "--max-sleep-interval", "15", "--limit-rate", "2M"]
CC_SP = "EgIwAQ%253D%253D"  # YouTube search filter: Creative Commons
def yt_json(url, n=None):
    a = YT + ["--flat-playlist", "-J"] + (["--playlist-end", str(n)] if n else []) + [url]
    o = subprocess.run(a, capture_output=True, text=True).stdout
    return json.loads(o) if o.strip().startswith("{") else {}

def harvest_yt(spec, st, nas):
    sk = Sink(spec, st, nas); done = set(st.cur(spec["id"]).get("done", [])); n = 0; cap = 2 if DRY else spec["max_videos"]
    cands = []
    if spec["mode"] == "owner": cands = [e["id"] for e in yt_json(spec["channel"], cap + len(done)).get("entries", []) if e]
    else:
        for q in spec["queries"]:
            u = f"https://www.youtube.com/results?search_query={q.replace(' ', '+')}&sp={CC_SP}"
            cands += [e["id"] for e in yt_json(u, 15).get("entries", []) if e and e.get("id")]
    try:
        for vid in dict.fromkeys(cands):
            if n >= cap: break
            if vid in done: continue
            meta = json.loads(subprocess.run(YT + ["-J", "--skip-download", f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True).stdout or "{}")
            lic = (meta.get("license") or "").lower()
            if spec["mode"] == "cc" and (CC_YT not in lic or (meta.get("duration") or 0) > spec["max_dur"]): sk.reject("yt_not_cc_or_long"); done.add(vid); continue
            if spec["mode"] == "owner" and "boombignose" not in (meta.get("channel") or "").lower(): sk.reject("yt_not_owner"); done.add(vid); continue
            d = STAGE / "yt" / vid; d.mkdir(parents=True, exist_ok=True)
            subprocess.run(YT + ["-f", "bestaudio", "-x", "--audio-format", "flac", "--postprocessor-args", "ExtractAudio:-ar 16000 -ac 1",
                                 "--write-subs", "--sub-langs", "th,en", "--sub-format", "vtt/srt", "-o", str(d / "%(id)s.%(ext)s"),
                                 f"https://www.youtube.com/watch?v={vid}"], capture_output=True)
            fl = d / f"{vid}.flac"
            if not fl.exists(): sk.reject("yt_download_failed"); shutil.rmtree(d, ignore_errors=True); continue
            sub = [str(p.name) for p in d.glob("*.vtt")] + [str(p.name) for p in d.glob("*.srt")]
            base = f"{spec['category']}/{spec['subcategory']}/{vid}"
            sz = nas.put(fl, base + ".flac"); fz = 1
            for p in d.iterdir(): sz += nas.put(p, f"{base}.{p.name.split('.', 1)[1]}"); fz += 1
            dur = float(meta.get("duration") or 0)
            rec = dict(id=f"{spec['id']}:{vid}", category="asr", subcategory=spec["subcategory"], source=spec["id"], license=meta.get("license") or spec["license"],
                       url=f"https://www.youtube.com/watch?v={vid}", sha256=hashlib.sha256(vid.encode()).hexdigest(), lang=meta.get("language") or "",
                       audio=f"phase2/{base}.flac", subtitles=[f"phase2/{base}.{s.split('.', 1)[1]}" for s in sub],
                       fields=dict(channel=meta.get("channel"), channel_id=meta.get("channel_id"), video_id=vid, upload_date=meta.get("upload_date"),
                                   duration_s=dur, title=meta.get("title"), yt_license=meta.get("license")))
            if sk.fh is None: sk.jp = sk.dir / f"{spec['id']}-{RUN}-{sk.k:04d}.jsonl"; sk.fh = open(sk.jp, "w")
            sk.fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); sk.rows += 1; sk.hours += dur / 3600; sk.bytes += sz; sk.files += fz
            shutil.rmtree(d, ignore_errors=True); done.add(vid); n += 1; st.setcur(spec["id"], {"done": sorted(done)})
    finally:
        st.setcur(spec["id"], {"done": sorted(done)}); sk.close()

# ---- cyber feeds (defensive metadata only: descriptions, mappings; no exploit code) ----
import requests
UA = {"User-Agent": "data-factory-phase2/1.0"}
def get(url, **kw):
    for i in range(4):
        r = requests.get(url, headers=UA, timeout=120, **kw)
        if r.status_code in (403, 429, 503): time.sleep(8 * (i + 1)); continue
        r.raise_for_status(); return r
    raise RuntimeError(f"GET failed {url}")

def dl(url, name):
    p = STAGE / "dl" / name; p.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=UA, stream=True, timeout=120) as r, open(p, "wb") as f:
        r.raise_for_status()
        for ch in r.iter_content(1 << 20): f.write(ch)
    return p

def keep_raw(nas, p, spec):  # raw copy of the feed onto the NAS (staging is deleted after verified copy)
    return nas.put(p, f"{spec['category']}/{spec['subcategory']}/raw/{RUN}-{p.name}")

def cve_row(cid, desc, meta): return f"{cid}: {desc}\n" + "\n".join(f"{k}: {v}" for k, v in meta.items() if v)

def harvest_cyber(spec, st, nas):
    sk = Sink(spec, st, nas); k = spec["kind"]
    try:
        if k == "cyber_nvd":
            cur = st.cur("nvd"); idx = 0; since = cur.get("last")
            q = {"resultsPerPage": 2000}
            if since: q.update(lastModStartDate=since, lastModEndDate=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000"))
            raw = STAGE / "dl" / f"nvd-{RUN}.jsonl.gz"; raw.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(raw, "wt") as rf:
                while True:
                    nas.gate(); d = get(spec["url"], params={**q, "startIndex": idx}).json()
                    for v in d.get("vulnerabilities", []):
                        c = v["cve"]; rf.write(json.dumps(c) + "\n")
                        desc = next((x["value"] for x in c.get("descriptions", []) if x["lang"] == "en"), "")
                        m = c.get("metrics", {}); cv = next((x[0]["cvssData"] for key, x in m.items() if x and "cvssData" in x[0]), {})
                        cw = sorted({w["value"] for p in c.get("weaknesses", []) for w in p["description"]})
                        sk.add(cve_row(c["id"], desc, {"Published": c.get("published", "")[:10], "CVSS": cv.get("baseScore"), "Severity": cv.get("baseSeverity"),
                               "CWE": ", ".join(cw), "Status": c.get("vulnStatus")}), {"cve": c["id"], "cwe": cw, "cvss": cv.get("baseScore")},
                               url=f"https://nvd.nist.gov/vuln/detail/{c['id']}", near=False, rec_lang="en")
                    idx += d.get("resultsPerPage", 2000)
                    if idx >= d.get("totalResults", 0) or DRY: break
                    time.sleep(6.5)
            sk.bytes += keep_raw(nas, raw, spec); st.setcur("nvd", {"last": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000")})
        elif k == "cyber_cvelist":
            rel = get("https://api.github.com/repos/CVEProject/cvelistV5/releases/latest").json()
            a = next(x for x in rel["assets"] if x["name"].endswith("_all_CVEs_at_midnight.zip.zip"))
            if st.cur("cvelistv5").get("asset") == a["name"] and not DRY: print("cvelistv5 up to date"); return
            p = dl(a["browser_download_url"], a["name"])
            with zipfile.ZipFile(p) as z0:
                inner = io.BytesIO(z0.read(z0.namelist()[0])) if z0.namelist()[0].endswith(".zip") else None
                z = zipfile.ZipFile(inner) if inner else z0
                for nm in z.namelist():
                    if not (nm.endswith(".json") and "/cves/" in nm) or sk.full(): continue
                    j = json.loads(z.read(nm)); cn = j.get("containers", {}).get("cna", {}); md = j.get("cveMetadata", {})
                    if md.get("state") != "PUBLISHED": continue
                    desc = next((x["value"] for x in cn.get("descriptions", []) if x.get("lang", "en").startswith("en")), "")
                    cw = sorted({d.get("cweId") for pt in cn.get("problemTypes", []) for d in pt.get("descriptions", []) if d.get("cweId")})
                    aff = "; ".join(f"{x.get('vendor', '')} {x.get('product', '')}".strip() for x in cn.get("affected", [])[:5])
                    sk.add(cve_row(md["cveId"], desc, {"Published": (md.get("datePublished") or "")[:10], "Assigner": md.get("assignerShortName"),
                           "CWE": ", ".join(cw), "Affected": aff}), {"cve": md["cveId"], "cwe": cw}, url=f"https://www.cve.org/CVERecord?id={md['cveId']}", near=False, rec_lang="en")
            sk.bytes += keep_raw(nas, p, spec); st.setcur("cvelistv5", {"asset": a["name"]})
        elif k == "cyber_cwe":
            import xml.etree.ElementTree as ET
            p = dl(spec["url"], "cwec.zip"); z = zipfile.ZipFile(p); x = ET.fromstring(z.read(z.namelist()[0]))
            tx = lambda e: " ".join("".join(e.itertext()).split()) if e is not None else ""
            for w in x.iter():
                if w.tag.endswith("}Weakness"):
                    ns = w.tag.split("}")[0] + "}"; cid = "CWE-" + w.get("ID")
                    sk.add(cve_row(cid, tx(w.find(ns + "Description")), {"Name": w.get("Name"), "Detail": tx(w.find(ns + "Extended_Description")),
                           "Mitigations": tx(w.find(ns + "Potential_Mitigations"))[:1500], "Detection": tx(w.find(ns + "Detection_Methods"))[:800]}),
                           {"cwe": cid}, url=f"https://cwe.mitre.org/data/definitions/{w.get('ID')}.html", near=False, rec_lang="en")
            sk.bytes += keep_raw(nas, p, spec)
        elif k == "cyber_capec":
            import xml.etree.ElementTree as ET
            p = dl(spec["url"], "capec.xml"); x = ET.parse(p).getroot()
            tx = lambda e: " ".join("".join(e.itertext()).split()) if e is not None else ""
            for w in x.iter():
                if w.tag.endswith("}Attack_Pattern"):
                    ns = w.tag.split("}")[0] + "}"; cid = "CAPEC-" + w.get("ID")  # examples deliberately omitted
                    sk.add(cve_row(cid, tx(w.find(ns + "Description")), {"Name": w.get("Name"), "Prerequisites": tx(w.find(ns + "Prerequisites"))[:800],
                           "Mitigations": tx(w.find(ns + "Mitigations"))[:1500], "Severity": tx(w.find(ns + "Typical_Severity"))}),
                           {"capec": cid}, url=f"https://capec.mitre.org/data/definitions/{w.get('ID')}.html", near=False, rec_lang="en")
            sk.bytes += keep_raw(nas, p, spec)
        elif k == "cyber_attack":
            p = dl(spec["url"], "enterprise-attack.json")
            for o in json.load(open(p))["objects"]:
                if o.get("type") in ("attack-pattern", "course-of-action", "intrusion-set", "x-mitre-tactic") and not o.get("revoked") and not o.get("x_mitre_deprecated"):
                    ext = next((e for e in o.get("external_references", []) if e.get("source_name") == "mitre-attack"), {})
                    sk.add(cve_row(ext.get("external_id", o["id"]), o.get("description", ""), {"Name": o.get("name"), "Type": o["type"],
                           "Detection": o.get("x_mitre_detection"), "Platforms": ", ".join(o.get("x_mitre_platforms", []))}),
                           {"attack_id": ext.get("external_id"), "stix_type": o["type"]}, url=ext.get("url", ""), near=False, rec_lang="en")
            sk.bytes += keep_raw(nas, p, spec)
        elif k == "cyber_kev":
            p = dl(spec["url"], "kev.json")
            for v in json.load(open(p))["vulnerabilities"]:
                sk.add(cve_row(v["cveID"], v["shortDescription"], {"Vendor": v["vendorProject"], "Product": v["product"], "Name": v["vulnerabilityName"],
                       "Added": v["dateAdded"], "Required action": v["requiredAction"], "Ransomware use": v.get("knownRansomwareCampaignUse"), "CWE": ", ".join(v.get("cwes", []))}),
                       {"cve": v["cveID"]}, url=f"https://nvd.nist.gov/vuln/detail/{v['cveID']}", near=False, rec_lang="en")
            sk.bytes += keep_raw(nas, p, spec)
        elif k == "cyber_ghsa":
            p = dl(spec["url"], "ghsa.tar.gz")
            with tarfile.open(p) as t:
                for m in t:
                    if m.isfile() and "/advisories/github-reviewed/" in m.name and m.name.endswith(".json"):
                        j = json.load(t.extractfile(m)); pk = ", ".join(sorted({f"{a['package']['ecosystem']}:{a['package']['name']}" for a in j.get("affected", [])}))
                        sk.add(cve_row(j["id"], (j.get("summary", "") + "\n" + j.get("details", "")).strip(), {"Aliases": ", ".join(j.get("aliases", [])), "Packages": pk,
                               "Severity": j.get("database_specific", {}).get("severity"), "CWE": ", ".join(j.get("database_specific", {}).get("cwe_ids", [])), "Published": j.get("published", "")[:10]}),
                               {"ghsa": j["id"], "aliases": j.get("aliases", [])}, url=f"https://github.com/advisories/{j['id']}", near=False, rec_lang="en")
            sk.bytes += keep_raw(nas, p, spec)
        elif k == "cyber_osv":
            for eco in spec["ecosystems"]:
                p = dl(f"https://osv-vulnerabilities.storage.googleapis.com/{eco}/all.zip", f"osv-{eco}.zip")
                with zipfile.ZipFile(p) as z:
                    for nm in z.namelist():
                        j = json.loads(z.read(nm))
                        if j["id"].startswith("GHSA-"): sk.reject("covered_by_ghsa"); continue
                        sk.add(cve_row(j["id"], (j.get("summary", "") + "\n" + j.get("details", "")).strip(), {"Aliases": ", ".join(j.get("aliases", [])), "Ecosystem": eco,
                               "Packages": ", ".join(sorted({a.get("package", {}).get("name", "") for a in j.get("affected", [])}))[:300], "Published": j.get("published", "")[:10]}),
                               {"osv": j["id"], "ecosystem": eco}, url=f"https://osv.dev/vulnerability/{j['id']}", near=False, rec_lang="en")
                sk.bytes += keep_raw(nas, p, spec)
                if DRY: break
    finally: sk.close()

def run_source(spec, st, nas):
    k = spec["kind"]; f = harvest_hf if k in ("hfp", "hfj") else harvest_fleurs if k == "fleurs" else harvest_yt if k == "yt" else harvest_cyber
    t = time.time()
    try: f(spec, st, nas)
    except Exception as e: print(f"[{spec['id']}] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
    print(f"[{spec['id']}] {time.time() - t:.0f}s stage={stage_used() >> 20}MB", flush=True)

# ---- category index ----
def build_index(st):
    cats = {}
    for s, c, sub, lic, url, rows, by, fl, hrs, rej, upd in st.c.execute("select * from manifest"):
        e = cats.setdefault(c, {}).setdefault(sub, {"sources": []})
        e["sources"].append(dict(source=s, license=lic, url=url, rows=rows, bytes=by, files=fl, hours=round(hrs, 2), rejected=json.loads(rej), updated=upd))
    idx = dict(generated=RUN, root=str(P2), phase1_untouched=True, categories=cats, to_buy_notes=[{"item": a, "note": b} for a, b in TO_BUY_NOTES],
               nas=dict(baseline_p50_ms=st.get("nas_base"), worst_p50_ms=st.get("nas_worst"), pauses=st.get("nas_pauses", 0), added_bytes=st.get("added", 0)))
    out = STAGE / "CATEGORY_INDEX.json"; out.write_text(json.dumps(idx, indent=1, ensure_ascii=False))
    if not DRY:
        for c, v in cats.items(): (STAGE / f"i-{c}.json").write_text(json.dumps(v, indent=1)); nas_put_plain(STAGE / f"i-{c}.json", f"{c}/INDEX.json")
        nas_put_plain(out, "catalog/CATEGORY_INDEX.json")
        (P2 / 'state').mkdir(parents=True, exist_ok=True); st.c.commit(); shutil.copyfile(STAGE / 'phase2_state.sqlite', P2 / 'state/phase2_state.sqlite')
    return idx

def nas_put_plain(src, rel):
    d = P2 / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, d); os.unlink(src)

def selfcheck():
    assert normalize("ทำํา a@b.com 0812345678") .count("REDACTED") >= 2
    assert lang_id("สวัสดีครับ วันนี้อากาศดีมาก เราไปเที่ยวกัน") == "th" and lang_id("the cat is on the mat and it is that of the dog") == "en"
    assert th_id_ok("1101700230732") and not th_id_ok("1234567890123")
    assert simhash("hello world " * 30) == simhash("hello world " * 30)
    assert all(s["license"] in OK_LIC or s["license"] in ("owner-own-content", "youtube-cc-by") for s in SOURCES)
    print("selfcheck ok")

def main():
    global DRY, RUN
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--source", default="")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--selfcheck", action="store_true"); a = ap.parse_args()
    if a.selfcheck: return selfcheck()
    DRY = a.dry_run; STAGE.mkdir(parents=True, exist_ok=True)
    st = State(STAGE / ("phase2_state_dry.sqlite" if DRY else "phase2_state.sqlite")); nas = Nas(st)
    if not DRY: P2.mkdir(parents=True, exist_ok=True)
    nas.baseline(); only = set(filter(None, a.only.split(","))); one = set(filter(None, a.source.split(",")))
    for spec in SOURCES:
        if (only and spec["category"] not in only) or (one and spec["id"] not in one): continue
        if stage_used() > MAX_STAGE: sys.exit("staging cap")
        run_source(spec, st, nas)
    idx = build_index(st); print("index:", P2 / "catalog/CATEGORY_INDEX.json", "worst p50", nas.worst, "pauses", nas.pauses)

if __name__ == "__main__":
    main()
