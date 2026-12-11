#!/usr/bin/env python3
"""Phase 2 augmentation stage: grounded synthetic data from harvested, commercial-safe rows, made with a LOCAL open-weight model
whose license allows using its outputs to train other models (Apache-2.0 / MIT only; verified against the license text).

  --verify-generators   fetch + check generator licenses (+ excluded providers' terms), write synth_generators.json (and NAS copy)
  --trigger             exit 0 iff the stage may start (tiers 1-3 done on A and B, last full incremental round < 1% new rows, NAS above floor)
  --dry-run             ~20 rows, reads seeds, no NAS writes, no state writes
  --loop                the background stage (started by runner A's supervisor once --trigger holds)
Output: <NAS>/synthetic/<category>/*.jsonl + <NAS>/synthetic/catalog/SYNTH_INDEX.json. Every row: synthetic=true, generator_model/version/license, seed_id, prompt_template_id.
Local only: mlx_lm.server on 127.0.0.1 (or any local OpenAI-compatible endpoint via SYNTH_BASE_URL). No accounts, keys, or hosted providers.
"""
import argparse, glob, hashlib, json, os, random, re, signal, sqlite3, subprocess, sys, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).parent))
import phase2_harvest as H  # normalize / lang_id / quality / Nas / State.nearcheck / OK_LIC / CODE_LIC

HERE = Path(__file__).resolve().parent
NAS, STAGE, GiB = H.NAS, H.STAGE, H.GiB
SY = NAS / "synthetic"
BASE = os.environ.get("SYNTH_BASE_URL", "http://127.0.0.1:8099/v1")
PERMISSIVE_TAGS = {"apache-2.0", "mit"}

# ---- generators: id -> HF repo (license source of truth) + local MLX build. `allowed` is re-derived by --verify-generators, never trusted from here ----
CANDIDATES = {  # candidate generators (run locally)
    "qwen3-4b-instruct-2507": dict(repo="Qwen/Qwen3-4B-Instruct-2507", mlx="mlx-community/Qwen3-4B-Instruct-2507-4bit", note="default: ~2.5 GB, Thai capable"),
    "qwen2.5-7b-instruct": dict(repo="Qwen/Qwen2.5-7B-Instruct", mlx="mlx-community/Qwen2.5-7B-Instruct-4bit", note="optional: ~4.5 GB, only when RAM is free"),
}
EXCLUDED = {  # models / providers NOT used, with the reason and (for hosted providers) the terms page we check
    "meta-llama/Llama-3.2-3B-Instruct": "custom Llama license: naming + AUP conditions",
    "google/gemma-3-4b-it": "custom Gemma terms: use restrictions flow down to derivatives",
    "Qwen/Qwen2.5-3B-Instruct": "qwen-research license (non-commercial)",
    "deepseek-ai/DeepSeek-V3": "custom DeepSeek license with use-based restrictions; too large for 16 GB anyway",
}
HOSTED_TERMS = {"Anthropic Claude API": "https://www.anthropic.com/legal/commercial-terms", "OpenAI API": "https://openai.com/policies/terms-of-use",
                "Google Gemini API": "https://ai.google.dev/gemini-api/terms"}


def http(url, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "data-factory-phase2/1.0"}), timeout=timeout).read().decode("utf8", "replace")


def verify_generators(write=True):
    out = dict(verified_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), generators={}, excluded={}, hosted_not_used={})
    for gid, g in CANDIDATES.items():
        rec = dict(g, ok=False)
        try:
            api = json.loads(http(f"https://huggingface.co/api/models/{g['repo']}")); m = json.loads(http(f"https://huggingface.co/api/models/{g['mlx']}"))
            tag = (api.get("cardData") or {}).get("license"); mtag = (m.get("cardData") or {}).get("license")
            lic = http(f"https://huggingface.co/{g['repo']}/raw/main/LICENSE")
            text_ok = bool(re.search(r"Apache License\s+Version 2\.0", lic)) if tag == "apache-2.0" else bool(re.search(r"MIT License|Permission is hereby granted", lic)) if tag == "mit" else False
            rec.update(version=api.get("sha"), license=tag, license_url=f"https://huggingface.co/{g['repo']}/blob/main/LICENSE", license_sha256=hashlib.sha256(lic.encode()).hexdigest(),
                       mlx_version=m.get("sha"), mlx_license=mtag, url=f"https://huggingface.co/{g['repo']}",
                       ok=tag in PERMISSIVE_TAGS and mtag in PERMISSIVE_TAGS and text_ok)
        except Exception as e: rec["error"] = f"{type(e).__name__}: {str(e)[:100]}"
        out["generators"][gid] = rec
    for repo, why in EXCLUDED.items():
        try: tag = (json.loads(http(f"https://huggingface.co/api/models/{repo}")).get("cardData") or {}).get("license")
        except Exception as e: tag = f"unknown ({type(e).__name__})"
        out["excluded"][repo] = dict(reason=why, license_tag=tag, used=False)
    for name, url in HOSTED_TERMS.items():
        try:
            t = re.sub(r"<[^>]+>", " ", http(url)); hit = re.search(r"[^.]{0,160}\bcompet\w*[^.]{0,160}", t)
            out["hosted_not_used"][name] = dict(url=url, clause_found=bool(hit), snippet=re.sub(r"\s+", " ", hit.group(0)).strip()[:300] if hit else None)
        except Exception as e: out["hosted_not_used"][name] = dict(url=url, clause_found=None, error=f"{type(e).__name__}: could not fetch; excluded by default (no hosted providers are used)")
    if write:
        (HERE / "synth_generators.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        if not H.DRY and SY.parent.exists(): SY.mkdir(parents=True, exist_ok=True); (SY / "GENERATORS.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def pick_generator():
    gid = os.environ.get("SYNTH_GENERATOR", "qwen3-4b-instruct-2507"); f = HERE / "synth_generators.json"
    v = json.loads(f.read_text()) if f.exists() else {}
    fresh = v and (datetime.now(timezone.utc) - datetime.fromisoformat(v["verified_at"])).days < 7
    if not fresh: v = verify_generators(write=not H.DRY)
    g = v["generators"].get(gid)
    if not g or not g.get("ok"): sys.exit(f"generator {gid} not license-verified (permissive + output-training allowed): refusing to run")
    return gid, g


# ---- templates: category dir -> seed pool + prompt + checks ----
def cut(t, n=1500):
    t = t.strip()
    if len(t) <= n: return t
    c = max(t.rfind("\n", 0, n), t.rfind(" ", 0, n), t.rfind("।", 0, n)); return t[: c if c > n // 2 else n]
SYS = "You write training data grounded strictly in the given source text. Do not add facts that are not in it. Follow the output format exactly. No preamble."
TEMPL = {
    "qa_th": dict(tid="qa_th_v1", seeds=[("llm", "web_th")], lang="th", kind="qa", min_seed=400,
                  prompt=lambda t: f"จากข้อความต่อไปนี้ เขียนคำถาม 1 ข้อ และคำตอบที่ถูกต้อง ครบถ้วน อ้างอิงจากข้อความเท่านั้น เป็นภาษาไทย\nรูปแบบ:\nคำถาม: ...\nคำตอบ: ...\n\nข้อความ:\n{cut(t)}"),
    "qa_law_th": dict(tid="qa_th_v1", seeds=[("llm", "law_th")], lang="th", kind="qa", min_seed=400,
                      prompt=lambda t: f"จากข้อความกฎหมายต่อไปนี้ เขียนคำถาม 1 ข้อ และคำตอบที่ถูกต้อง อ้างอิงจากข้อความเท่านั้น เป็นภาษาไทย\nรูปแบบ:\nคำถาม: ...\nคำตอบ: ...\n\nข้อความ:\n{cut(t)}"),
    "translation": dict(tid="tr_v1", seeds=[("llm", "web_th"), ("llm", "web_en")], lang=None, kind="tr", min_seed=200,
                        prompt=lambda t: ("Translate the following Thai text into natural English. Output only the translation.\n\n" if H.lang_id(t) == "th" else "แปลข้อความต่อไปนี้เป็นภาษาไทยที่เป็นธรรมชาติ ตอบเฉพาะคำแปล\n\n") + cut(t, 700)),
    "paraphrase_th": dict(tid="para_th_v1", seeds=[("llm", "web_th")], lang="th", kind="para", min_seed=200,
                          prompt=lambda t: f"เขียนข้อความต่อไปนี้ใหม่ด้วยถ้อยคำของคุณเอง ความหมายและข้อเท็จจริงเท่าเดิม เป็นภาษาไทย ตอบเฉพาะข้อความที่เขียนใหม่\n\n{cut(t, 700)}"),
    "code_explain": dict(tid="code_explain_v1", seeds=[("coding", "pretrain_code"), ("coding", "instruct")], lang="en", kind="expl", min_seed=150, code=True,
                         prompt=lambda t: f"Explain in clear English what the following code does, step by step, for a junior developer. Only describe what is in the code.\n\n{cut(t, 2500)}"),
    "cyber_defense_qa": dict(tid="cyber_qa_v1", seeds=[("cyber", "cve_list"), ("cyber", "cve_nvd"), ("cyber", "cwe"), ("cyber", "advisories_ghsa")], lang="en", kind="cyber", min_seed=150,
                             prompt=lambda t: f"From this vulnerability / weakness description, write 1 defensive question (what it is, how to detect it, how to mitigate or patch) and a grounded answer. No exploit code, no payloads, no attack steps.\nFormat:\nQuestion: ...\nAnswer: ...\n\nSource:\n{cut(t, 1800)}"),
}
REFUSAL = re.compile(r"(?i)\b(as an ai|i (?:can(?:no|')t|am unable|'m sorry|am sorry)|i apologi[sz]e|here(?:'s| is| are) (?:the|a|your)|sure[,!])|ขออภัย|ฉันไม่สามารถ|ในฐานะ(?:ปัญญาประดิษฐ์|โมเดล)|<think>|^ต่อไปนี้คือ")
UNSAFE = re.compile(r"(?i)```|\b(shellcode|payload|reverse shell|metasploit|msfvenom|proof[- ]of[- ]concept|working exploit|exploit code)\b")
def grams(t, n=4): t = re.sub(r"\s+", "", t); return {t[i:i + n] for i in range(max(len(t) - n + 1, 1))}
def overlap(a, b): ga = grams(a); return len(ga & grams(b)) / max(len(ga), 1)


def parse(kind, out):
    out = re.sub(r"(?s)<think>.*?</think>", "", out).strip()
    if kind in ("qa", "cyber"):
        m = re.search(r"(?s)(?:คำถาม|Question)\s*[:：]\s*(.+?)\s*(?:คำตอบ|Answer)\s*[:：]\s*(.+)$", out)
        return (m.group(1).strip(), m.group(2).strip()) if m else None
    return None, out


def check(tp, seed, prompt_q, resp):
    """text filters -> reject reason or None (the same normalize/quality as the harvest, plus refusal/language/length/grounding)."""
    if not resp or REFUSAL.search(resp[:300]): return "refusal_boilerplate"
    if tp["kind"] == "cyber" and UNSAFE.search((prompt_q or "") + resp): return "unsafe_cyber"
    if tp["kind"] == "tr": want = "en" if H.lang_id(seed) == "th" else "th"
    else: want = tp["lang"]
    lg = H.lang_id(resp)
    if lg != want and not (want == "en" and tp.get("code")): return "lang_mismatch"
    lo, hi = {"qa": (20, 1500), "tr": (30, 3000), "para": (60, 1500), "expl": (150, 2500), "cyber": (120, 2500)}[tp["kind"]]
    if not lo <= len(resp) <= hi: return "length"
    if prompt_q is not None and not 10 <= len(prompt_q) <= 400: return "length"
    if tp["kind"] == "tr" and not 0.3 <= len(resp) / max(len(cut(seed, 700)), 1) <= 3: return "length_ratio"
    if tp["kind"] == "para" and (not 0.6 <= len(resp) / max(len(cut(seed, 700)), 1) <= 1.6 or overlap(resp, cut(seed, 700)) > 0.9): return "copy_or_ratio"
    if tp["kind"] in ("qa", "cyber", "expl") and overlap(resp, seed) < (0.15 if tp["kind"] == "cyber" else 0.25): return "ungrounded"
    return H.quality(resp, {"min_len": lo, "kind": "synthetic", "code": False}, lg)


# ---- state ----
class Ctx:
    def __init__(s, dry):
        s.dry = dry; p = ":memory:" if dry else str(STAGE / "synth_state.sqlite")
        s.c = sqlite3.connect(p, timeout=60, isolation_level=None)
        s.c.executescript("create table if not exists used(tmpl text, seed text, primary key(tmpl,seed)); create table if not exists seen(sha text primary key);"
                          "create table if not exists cnt(cat text primary key, n int); create table if not exists kv(k text primary key, v text);")
        s.real = H.State.__new__(H.State); s.real.p1 = set()
        s.real.c = sqlite3.connect(f"file:{STAGE / 'phase2_state.sqlite'}?mode=ro", uri=True, timeout=60)  # read-only view of the harvest state
    def get(s, k, d=None): r = s.c.execute("select v from kv where k=?", (k,)).fetchone(); return json.loads(r[0]) if r else d
    def put(s, k, v): s.c.execute("insert or replace into kv values(?,?)", (k, json.dumps(v)))
    def real_rows(s, seeds):
        return sum((s.real.c.execute("select coalesce(sum(rows),0) from manifest where category=? and subcategory=?", x).fetchone()[0] for x in seeds))
    def dup(s, text):
        sha = hashlib.sha256((text + "\0").encode()).hexdigest()
        if s.real.c.execute("select 1 from seen where sha=?", (sha,)).fetchone() or s.c.execute("select 1 from seen where sha=?", (sha,)).fetchone(): return None, "dup_exact"
        if len(text) >= 200 and s.real.nearcheck(text, insert=False): return None, "dup_near_real"
        return sha, None


def seeds_for(tp, ctx, rng, cat):
    """yield (row) seeds: commercial-safe phase2/ rows only (never the isolated areas), license on the allow-list, unused for this template."""
    files = [f for cs in tp["seeds"] for f in glob.glob(str(H.P2 / cs[0] / cs[1] / "*.jsonl"))]
    rng.shuffle(files)
    ok_lic = H.CODE_LIC if tp.get("code") else H.OK_LIC
    for f in files:
        sz = os.path.getsize(f)
        try:
            with open(f, "rb") as fh:
                fh.seek(rng.randrange(0, max(sz - 1, 1))); fh.readline(); n = 0
                for line in fh:
                    n += 1
                    if n > 300: break
                    try: r = json.loads(line)
                    except Exception: continue
                    t = r.get("text") or ""
                    if r.get("license") not in ok_lic or len(t) < tp["min_seed"] or r.get("fields", {}).get("restricted"): continue
                    if tp["kind"] == "qa" and tp["seeds"][0][1] == "web_th" and r.get("lang") != "th": continue
                    if ctx.c.execute("select 1 from used where tmpl=? and seed=?", (cat, r["id"])).fetchone(): continue
                    yield r
        except OSError: continue


def chat(model, prompt):
    body = json.dumps(dict(model=model, messages=[{"role": "system", "content": SYS}, {"role": "user", "content": prompt}], temperature=0.3, max_tokens=700)).encode()
    req = urllib.request.Request(BASE + "/chat/completions", body, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["message"]["content"]


server = None
def ensure_server(g):
    """local only: refuse any non-loopback endpoint (no hosted providers); start mlx_lm.server when nothing is listening."""
    global server
    u = urlparse(BASE)
    if u.hostname not in ("127.0.0.1", "localhost", "::1"): sys.exit("SYNTH_BASE_URL must be local: hosted providers are not used")
    def up():
        try: urllib.request.urlopen(BASE + "/models", timeout=3); return True
        except Exception: return False
    if up(): return
    server = subprocess.Popen([sys.executable, "-m", "mlx_lm.server", "--model", g["mlx"], "--host", "127.0.0.1", "--port", str(u.port or 8099)], stdout=open(STAGE / "synth_server.log", "a"), stderr=subprocess.STDOUT)
    for _ in range(360):
        if up(): return
        if server.poll() is not None: sys.exit("mlx_lm.server exited; see synth_server.log")
        time.sleep(5)
    sys.exit("mlx_lm.server did not come up")


def ram_free_pct():
    try: return int(re.search(r"(\d+)%", subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout).group(1))
    except Exception: return 100
def ram_gate():
    while ram_free_pct() < 10: print("RAM PRESSURE: pausing", flush=True); time.sleep(60)


def trigger(ctx=None):
    """(ok, reason). All of: tiers 1-3 done on A and B, last full incremental round < 1% new rows, NAS above the floor."""
    c = sqlite3.connect(f"file:{STAGE / 'phase2_state.sqlite'}?mode=ro", uri=True, timeout=60)
    try:
        for n in "AB":
            r = c.execute("select v from kv where k=?", (f"loop_{n}",)).fetchone(); S = json.loads(r[0]) if r else {}
            if S.get("phase") != "rounds" or sorted(S.get("done", [])) != [1, 2, 3]: return False, f"{n}: queue not done"
            if not S.get("rounds"): return False, f"{n}: no full incremental round yet"
            if S["rounds"][-1]["new_frac"] >= 0.01: return False, f"{n}: last round added {S['rounds'][-1]['new_frac']:.2%}"
    except sqlite3.Error as e: return False, f"state unreadable: {e}"
    finally: c.close()
    if os.path.exists(os.path.expanduser("~/data-factory-staging/SYNTH_STOP")): return False, "SYNTH_STOP present"
    if __import__("shutil").disk_usage(NAS).free < H.MIN_FREE: return False, "NAS below floor"
    return True, "ok"


def write_index(ctx, gid, g):
    idx = dict(updated=datetime.now(timezone.utc).isoformat(timespec="seconds"), generator=dict(id=gid, model=g["repo"], version=g["version"], license=g["license"], url=g["url"]), categories={})
    for cat, tp in TEMPL.items():
        n = (ctx.c.execute("select n from cnt where cat=?", (cat,)).fetchone() or [0])[0]
        idx["categories"][cat] = dict(rows=n, cap=ctx.real_rows(tp["seeds"]), template=tp["tid"], seeds=[f"{a}/{b}" for a, b in tp["seeds"]])
    (SY / "catalog").mkdir(parents=True, exist_ok=True); (SY / "catalog" / "SYNTH_INDEX.json").write_text(json.dumps(idx, indent=1))


def generate(ctx, gid, g, per_cat, nas=None, out_dir=None, only=None):
    """one pass over the categories: up to per_cat accepted rows each. Returns rows made."""
    rng = random.Random(); made = 0; run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M")
    for cat, tp in TEMPL.items():
        if only and cat not in only: continue
        cap = ctx.real_rows(tp["seeds"]); have = (ctx.c.execute("select n from cnt where cat=?", (cat,)).fetchone() or [0])[0]
        if cap == 0: print(f"[{cat}] no real seed rows yet", flush=True); continue
        if have >= cap: print(f"[{cat}] at cap {have}/{cap}", flush=True); continue
        rows, rej, tries = [], {}, 0
        for seed in seeds_for(tp, ctx, rng, cat):
            if len(rows) >= per_cat or have + len(rows) >= cap or stop or tries > per_cat * 8: break
            tries += 1
            if not ctx.dry:
                ram_gate()
                if H.shutil.disk_usage(NAS).free < H.MIN_FREE: print("NAS floor", flush=True); sys.exit(H.EXIT_FLOOR)
            ctx.c.execute("insert or ignore into used values(?,?)", (cat, seed["id"]))
            try: out = chat(os.environ.get("SYNTH_MODEL", g["mlx"]), tp["prompt"](seed["text"]))
            except Exception as e: rej["gen_error"] = rej.get("gen_error", 0) + 1; print("gen error", type(e).__name__, str(e)[:80]); time.sleep(10); continue
            q, a = parse(tp["kind"], out) if tp["kind"] in ("qa", "cyber") else (None, re.sub(r"(?s)<think>.*?</think>", "", out).strip())
            if tp["kind"] in ("qa", "cyber") and not q: rej["parse"] = rej.get("parse", 0) + 1; continue
            a = H.normalize(a); q = H.normalize(q) if q else q
            why = check(tp, seed["text"], q, a)
            if not why: sha, why = ctx.dup((q or "") + "\n" + a)
            if why: rej[why] = rej.get(why, 0) + 1; continue
            ctx.c.execute("insert or ignore into seen values(?)", (sha,))
            prompt = q or tp["prompt"](seed["text"])
            rows.append(dict(id=f"synth:{cat}:{sha[:16]}", synthetic=True, category="synthetic", subcategory=cat, lang=H.lang_id(a), prompt=prompt, response=a, text=a,
                             generator_model=g["repo"], generator_version=g["version"], generator_license=g["license"], generator_url=g["url"], generator_runtime=g["mlx"],
                             seed_id=seed["id"], seed_source=seed.get("source"), seed_license=seed.get("license"), seed_url=seed.get("url", ""),
                             prompt_template_id=tp["tid"], license=seed.get("license"), sha256=sha))
        print(f"[{cat}] +{len(rows)} rejected={rej}", flush=True); made += len(rows)
        if not rows: continue
        if ctx.dry:
            with open(STAGE / "synth_dry_sample.jsonl", "a") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in rows]  # local staging only
            continue
        d = STAGE / "synth"; d.mkdir(parents=True, exist_ok=True); p = d / f"synth-{cat}-{run}-{int(time.time())}.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        nas.put(p, f"synthetic/{cat}/{p.name}")
        ctx.c.execute("insert into cnt values(?,?) on conflict(cat) do update set n=n+?", (cat, len(rows), len(rows))); write_index(ctx, gid, g)
    return made


stop = False
def main():
    global stop
    ap = argparse.ArgumentParser(); [ap.add_argument(f, action="store_true") for f in ("--verify-generators", "--trigger", "--dry-run", "--loop", "--selfcheck")]; a = ap.parse_args()
    if a.selfcheck:
        assert parse("qa", "คำถาม: ทดสอบ?\nคำตอบ: ใช่ครับ")[1] == "ใช่ครับ" and REFUSAL.search("I'm sorry, I cannot") and UNSAFE.search("```py")
        assert check(TEMPL["qa_th"], "ก" * 10, "q" * 12, "Sure, here") == "refusal_boilerplate"; return print("synth selfcheck ok")
    if a.verify_generators: return print(json.dumps(verify_generators(), indent=1, ensure_ascii=False)[:3000])
    if a.trigger: ok, why = trigger(); print(why); sys.exit(0 if ok else 1)
    signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
    H.DRY = a.dry_run; gid, g = pick_generator(); ctx = Ctx(a.dry_run)
    print(f"generator {gid}: {g['repo']} @ {g['version'][:8]} license={g['license']} ({g['license_url']})", flush=True)
    if a.dry_run:
        try: ensure_server(g); n = generate(ctx, gid, g, per_cat=4); print(f"DRY-RUN rows={n} (sample: {STAGE / 'synth_dry_sample.jsonl'}), no NAS writes"); return
        finally:
            if server: server.terminate()
    if not a.loop: sys.exit("use --loop (or --dry-run)")
    nas = H.Nas(ctx); nas.baseline(); (STAGE / "synth").mkdir(parents=True, exist_ok=True)
    try:
        while not stop:
            ok, why = trigger()
            if not ok: print("trigger not met:", why, flush=True); time.sleep(3600); continue
            ensure_server(g); n = generate(ctx, gid, g, per_cat=100, nas=nas)
            if n == 0: time.sleep(6 * 3600)  # all categories at cap / no seeds: check again later
    finally:
        if server: server.terminate()


if __name__ == "__main__":
    main()
