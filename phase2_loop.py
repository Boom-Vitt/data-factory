#!/usr/bin/env python3
"""Long-run supervisor for one Phase 2 runner (A or B). Started by phase2_run.sh (which exec's it, so the pid in <STAGE>/<NAME>.pid is this process).

  queue   : tier 1 -> tier 2 -> tier 3 (owner's order), each as a resumable phase2_harvest.py child.
  rounds  : once the queue is done, incremental rounds: cyber daily, everything else weekly (--refresh).
  synth   : runner A starts the augmentation stage (phase2_synth.py --loop) when phase2_synth.py --trigger says so.
Exits only on: graceful SIGTERM (0) | NAS free floor (3) | crash / 6 consecutive child failures (1).
YouTube 429/bot-check never exits: the harvester sleeps through the back-off itself.
State lives in kv key loop_<NAME> of phase2_state.sqlite, so a restart resumes where it was.
"""
import json, os, shutil, signal, sqlite3, subprocess, sys, time
from pathlib import Path

NAME, ONLY = sys.argv[1], sys.argv[2]
HERE = Path(__file__).resolve().parent
PY = os.environ.get("DF_PY", str(Path("~/.venvs/phase2/bin/python").expanduser()))
STAGE = Path(os.environ.get("DF_STAGE", "~/data-factory-staging")).expanduser()
NAS = Path(os.environ.get("DF_NAS", "~/nas-models/data-factory")).expanduser()
MIN_FREE = 1024 << 30
DAY = 86400
EXIT_FLOOR = 3
stop = False; child = None; synth = None


def log(*a): print(time.strftime("%Y-%m-%dT%H:%M:%S"), f"[loop {NAME}]", *a, flush=True)
def db(): return sqlite3.connect(STAGE / "phase2_state.sqlite", timeout=300)
def kv_get(k, d=None):
    c = db()
    try:
        r = c.execute("select v from kv where k=?", (k,)).fetchone(); return json.loads(r[0]) if r else d
    except sqlite3.OperationalError: return d  # harvester has not created the table yet
    finally: c.close()
def kv_put(k, v):
    c = db(); c.execute("create table if not exists kv(k text primary key, v text)"); c.execute("insert or replace into kv values(?,?)", (k, json.dumps(v))); c.commit(); c.close()
def rows(cats):
    c = db()
    try: return c.execute(f"select coalesce(sum(rows),0) from manifest where category in ({','.join('?' * len(cats))})", cats).fetchone()[0]
    except sqlite3.OperationalError: return 0
    finally: c.close()
def floor_ok(): return shutil.disk_usage(NAS).free >= MIN_FREE
def on_term(*_):
    global stop; stop = True
    for p in (child, synth):
        if p and p.poll() is None: p.send_signal(signal.SIGTERM)  # graceful: sinks flush, state resumable
signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)


def run_child(args):
    """one phase2_harvest.py pass. Returns its exit code (None when we were told to stop)."""
    global child
    logf = Path("~/nas-models/data-factory/phase2/logs").expanduser(); logf.mkdir(parents=True, exist_ok=True)
    with open(logf / f"{NAME}-{time.strftime('%Y%m%d')}.log", "a") as f:
        child = subprocess.Popen([PY, str(HERE / "phase2_harvest.py"), *args], stdout=f, stderr=subprocess.STDOUT)
        while child.poll() is None:
            time.sleep(5)
        rc = child.returncode; child = None
    return None if stop else rc


def run_pass(args, label):
    """run a pass until it succeeds. Returns 'ok' | 'partial' | 'floor' | 'stop'. 6 consecutive crashes -> exit 1."""
    fails = partial = 0
    while not stop:
        if not floor_ok(): return "floor"
        rc = run_child(args)
        if rc is None: return "stop"
        if rc == 0: return "ok"
        if rc == EXIT_FLOOR: return "floor"
        if rc == 4:  # some sources failed inside an otherwise healthy pass: retry a few times, then move on
            partial += 1; log(label, "partial pass", partial)
            if partial >= 3: return "partial"
            fails = 0
        else:
            fails += 1; log(label, f"child failed rc={rc} ({fails}/6)")
            if fails >= 6: log("giving up: 6 consecutive failures"); sys.exit(1)
        sleep(300 * min(fails + 1, 6))
    return "stop"


def sleep(sec):
    """interruptible sleep that also supervises the synth child (runner A) and the NAS floor."""
    global synth
    end = time.time() + sec; last_check = 0
    while not stop and time.time() < end:
        time.sleep(min(5, max(0, end - time.time())))
        if time.time() - last_check > 600:
            last_check = time.time()
            if not floor_ok(): finish("floor")
            if NAME == "A" and kv_get("loop_A", {}).get("phase") == "rounds": supervise_synth()


def supervise_synth():
    global synth
    if synth and synth.poll() is None: return
    if synth: log("synth exited rc", synth.returncode); synth = None
    r = subprocess.run([PY, str(HERE / "phase2_synth.py"), "--trigger"], capture_output=True, text=True)
    if r.returncode == 0:
        log("augmentation trigger met -> starting phase2_synth.py --loop"); Path(STAGE / "S.pid").write_text("")
        synth = subprocess.Popen([PY, str(HERE / "phase2_synth.py"), "--loop"], stdout=open(Path("~/nas-models/data-factory/phase2/logs").expanduser() / f"S-{time.strftime('%Y%m%d')}.log", "a"), stderr=subprocess.STDOUT)
        Path(STAGE / "S.pid").write_text(str(synth.pid))


def finish(why):
    if synth and synth.poll() is None:
        synth.send_signal(signal.SIGTERM)
        try: synth.wait(600)
        except Exception: pass
    log("exit:", why); sys.exit({"stop": 0, "floor": EXIT_FLOOR}[why])


def main():
    cats = [c for c in ONLY.split(",") if c]
    S = kv_get(f"loop_{NAME}", {"phase": "queue", "done": []}); log("start", S)
    # --- queue: tiers in the owner's order ---
    for t in (1, 2, 3):
        if t in S["done"]: continue
        if stop: finish("stop")
        res = run_pass(["--only", ONLY, "--tier", str(t)], f"tier{t}")
        if res in ("floor", "stop"): finish(res)
        S["done"].append(t); S["tier_end_" + str(t)] = time.time(); S["tier_result_" + str(t)] = res; kv_put(f"loop_{NAME}", S); log(f"tier {t} done ({res})")
    if S["phase"] == "queue":
        S.update(phase="rounds", queue_done=time.time(), next_cyber=time.time() + DAY, next_full=time.time() + 7 * DAY, rounds=[]); kv_put(f"loop_{NAME}", S)
    # --- incremental rounds ---
    cyber = [c for c in cats if c == "cyber"]
    while not stop:
        now = time.time()
        if now >= S["next_full"]:
            before = rows(cats); res = run_pass(["--only", ONLY, "--tier", "1,2,3", "--refresh"], "round-full")  # includes cyber
            if res in ("floor", "stop"): finish(res)
            after = rows(cats); S["rounds"] = (S.get("rounds", []) + [dict(at=time.time(), before=before, after=after, new_frac=(after - before) / max(before, 1))])[-12:]
            S["next_full"] = time.time() + 7 * DAY; S["next_cyber"] = time.time() + DAY; kv_put(f"loop_{NAME}", S); log("full round", S["rounds"][-1])
        elif cyber and now >= S["next_cyber"]:
            res = run_pass(["--only", "cyber", "--tier", "1,2,3", "--refresh"], "round-cyber")
            if res in ("floor", "stop"): finish(res)
            S["next_cyber"] = time.time() + DAY; kv_put(f"loop_{NAME}", S); log("cyber round done")
        else: sleep(300)
    finish("stop")


if __name__ == "__main__":
    try: main()
    except SystemExit: raise
    except Exception as e: log("CRASH", type(e).__name__, e); raise
