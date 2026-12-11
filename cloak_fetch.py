"""Runs INSIDE the pinned cloakhq/cloakbrowser container (keyless 0.6.5). Reads /work/in.json {url}, writes /work/out.json {status, final, html}.
One page, headless, no proxy, no cookies/login (fresh profile each run). robots.txt is checked by the host before this is called."""
import json
from cloakbrowser import launch
url = json.load(open("/work/in.json"))["url"]
b = launch(headless=True)
try:
    p = b.new_page(); r = p.goto(url, wait_until="commit", timeout=60000)
    try: p.wait_for_load_state("domcontentloaded", timeout=45000)
    except Exception: pass
    p.wait_for_timeout(3000)
    json.dump({"status": r.status if r else 0, "final": p.url, "html": p.content()[:3_000_000]}, open("/work/out.json", "w"))
finally: b.close()
