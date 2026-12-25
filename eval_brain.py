"""Does the brain hand an agent the right notes? Run: python eval_brain.py            (synthetic notes, temp store)
                                                  python eval_brain.py cases.jsonl (your own notes, read only)
One case per line: {"q": "...", "scope": "acme", "want": ["Note.md"], "not": ["Other client.md"]}
want: at least one must come back. not: none may come back (outdated, or another client's)."""
import inspect, json, os, re, sys, tempfile
from pathlib import Path

DEMO = not sys.argv[1:]
if DEMO:
    os.environ["DATA_FACTORY_HOME"] = tempfile.mkdtemp()
import brain

K = 5
NOTES = [  # title, content, scope, title it replaces, type
    ("Acme price", "The Acme Pro plan costs 990 baht per month.", "acme", None),
    ("Acme price 2027", "The Acme Pro plan costs 1290 baht per month.", "acme", "Acme price"),
    ("Acme deploys", "Acme said there is no need to ask before deploying. Uses [[Supabase]].", "acme", None),
    ("Birch deploys", "Birch deploys go through a change board first. Uses [[Supabase]].", "birch", None, "rule"),
    ("ราคา ลูกค้า ก", "ลูกค้า ก จ่ายค่าดูแลระบบเดือนละ 15000 บาท", "acme", None),
    ("ราคา ลูกค้า ข", "ลูกค้า ข จ่ายค่าดูแลระบบเดือนละ 22000 บาท", "birch", None),
    ("Supabase redirect", "Auth redirect loops when the URL is missing from the Supabase allow list.", "", None),
    ("Video hooks", "Open a video with the result first, then show how it was made.", "", None),
]
CASES = [
    {"q": "How much is the Acme Pro plan?", "scope": "acme", "want": ["Acme price 2027"], "not": ["Acme price"]},
    {"q": "Do I need to ask before deploying?", "scope": "birch", "want": ["Birch deploys"], "not": ["Acme deploys"]},
    {"q": "What do Supabase deploys need?", "scope": "birch", "want": ["Birch deploys"], "not": ["Acme deploys"]},
    {"q": "ค่าดูแลระบบเดือนละเท่าไร", "scope": "birch", "want": ["ราคา ลูกค้า ข"], "not": ["ราคา ลูกค้า ก"]},
    {"q": "ค่าดูแลระบบเดือนละเท่าไร", "scope": "acme", "want": ["ราคา ลูกค้า ก"], "not": ["ราคา ลูกค้า ข"]},
    {"q": "Supabase auth redirect loop", "scope": "acme", "want": ["Supabase redirect"], "not": ["Birch deploys"]},
    {"q": "How should a video open?", "scope": "", "want": ["Video hooks"], "not": ["Acme deploys", "Birch deploys"]},
]
takes = lambda fn, **kw: {k: v for k, v in kw.items() if v and k in inspect.signature(fn).parameters}  # older brains too


def with_brain(c):
    ps = brain.retrieve(c["q"], K, **takes(brain.retrieve, scope=c.get("scope")))["passages"]
    paths, chars = [p["path"] for p in ps], sum(len(p["text"]) for p in ps)
    if hasattr(brain, "start"):  # an agent reads this first, so it counts, and so do its characters
        hello = brain.start(c["q"], c.get("scope") or "")
        paths += re.findall(r"^(?:RULE|LESSON) .*\((.+?\.md)\)$", hello, re.M)
        chars += len(hello)
    return paths, chars


def with_words(c):
    """The baseline to beat: the notes sharing most words with the question, no index, no scope, no graph."""
    q, found = set(brain.terms(c["q"])), []
    for rel, (p, _, _) in brain.scan(brain.NOTES).items():
        text = p.read_text(encoding="utf-8", errors="replace")
        hits = len(q & set(brain.terms(f"{p.stem} {text}")))
        if hits:
            found.append((-hits, rel, len(text)))
    found = sorted(found)[:K]
    return [rel for _, rel, _ in found], sum(n for _, _, n in found)


def score(arm, cases):
    """Shares of cases, and characters handed to the agent per question."""
    found = leaked = chars = 0
    for c in cases:
        paths, n = arm(c)
        got = {Path(p).stem for p in paths} | set(paths)
        clean = lambda names: {x[:-3] if x.endswith(".md") and "/" not in x else x for x in names}
        found += bool(clean(c["want"]) & got)
        leaked += bool(clean(c.get("not", [])) & got)
        chars += n
    return {"found": found / len(cases), "wrong": leaked / len(cases), "chars": chars // len(cases)}


if __name__ == "__main__":
    if DEMO:
        for title, content, scope, old, *kind in NOTES:
            path = f"scopes/{scope}/{old}.md" if scope else f"{old}.md"
            brain.save(title, content, **takes(brain.save, scope=scope, supersedes=old and [path], kind="".join(kind)))
        cases = CASES
    else:
        cases = [json.loads(x) for x in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if x.strip()]
    print(f"{len(cases)} questions, top {K}")
    for name, arm in (("plain word match", with_words), ("brain", with_brain)):
        s = score(arm, cases)
        print(f"{name:17} right note {s['found']:4.0%}   wrong note {s['wrong']:4.0%}   {s['chars']:,} characters")
    # the gate: exit 1 when the brain hands over a note it must not
    sys.exit(s["wrong"] > 0 if "scope" in inspect.signature(brain.retrieve).parameters else 0)
