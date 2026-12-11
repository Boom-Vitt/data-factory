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
MIN_FREE, MAX_STAGE = 1024 * GiB, 30 * GiB  # owner 2026-12-10: harvest until NAS free < 1 TiB
DRY = False
EXIT_FLOOR, EXIT_PARTIAL = 3, 4  # exit codes the loop supervisor understands: NAS floor reached / some source failed

# ---- license gate (Phase 1 set + ODC-By + public-domain gov + permissive-custom feeds) ----
OK_LIC = {"mit", "apache-2.0", "cc0-1.0", "cc-by-4.0", "cc-by-3.0", "odc-by", "bsd-3-clause", "bsd-2-clause",
          "isc", "unlicense", "ofl-1.1", "us-gov-pd", "cve-terms-of-use", "mitre-tou"}
CODE_LIC = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0", "0bsd"}
SHAREALIKE = ("sa", "gpl", "agpl", "lgpl")
CC_YT = "creative commons"

# ---- source table: id -> spec. kind: hfp (parquet stream) | hfj (json/jsonl) | fleurs | yt | cyber_* ----
TIER2 = {"pantip_qa_200k", "pantip_qa_1k", "wongnai_reviews", "wisesight_social", "reddit_tech"}  # 3rd-party dumps of restricted platforms
TIER3 = {"yt_standard", "thai_news_blogs_crawl"}  # other-channel YouTube + live crawling: only on explicit --tier 3
def S(id, cat, sub, kind, lic, **kw): return dict(id=id, category=cat, subcategory=sub, kind=kind, license=lic, tier=3 if id in TIER3 else 2 if id in TIER2 else 1, **kw)
FW2 = "data/tha_Thai/train/*.parquet"
def PR(id, plat, repo, files, **kw): return S(id, "platform_restricted", plat, "hfp", "platform-tos", repo=repo, files=files, **{"restricted": True, "langs": {"th", "en"}, "min_len": 40, **kw})
SOURCES = [
 # --- cyber first: small, high value, quick ---
 S("nvd", "cyber", "cve_nvd", "cyber_nvd", "us-gov-pd", url="https://services.nvd.nist.gov/rest/json/cves/2.0"),
 S("cvelistv5", "cyber", "cve_list", "cyber_cvelist", "cve-terms-of-use", url="https://github.com/CVEProject/cvelistV5"),
 S("cwe", "cyber", "cwe", "cyber_cwe", "mitre-tou", url="https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"),
 S("capec", "cyber", "capec", "cyber_capec", "mitre-tou", url="https://capec.mitre.org/data/xml/capec_latest.xml"),
 S("attack", "cyber", "mitre_attack", "cyber_attack", "mitre-tou", url="https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"),
 S("cisa_kev", "cyber", "kev", "cyber_kev", "us-gov-pd", url="https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"),
 S("ghsa", "cyber", "advisories_ghsa", "cyber_ghsa", "cc-by-4.0", url="https://codeload.github.com/github/advisory-database/tar.gz/refs/heads/main"),
 S("osv", "cyber", "advisories_osv", "cyber_osv", "cc-by-4.0", ecosystems=["PyPI", "npm", "Go", "crates.io", "Maven", "RubyGems", "Packagist", "NuGet", "Pub", "Hex"]),
 # --- llm (Thai/English clean text; long_form bucket = "MTP" long-form text/code) ---
 S("fineweb2_tha", "llm", "web_th", "hfp", "odc-by", repo="HuggingFaceFW/fineweb-2", files=[FW2], langs={"th"}, max_rows=6_000_000, min_len=300, long_at=4000, url_col="url"),
 S("fineweb_edu_en", "llm", "web_en", "hfp", "odc-by", repo="HuggingFaceFW/fineweb-edu", files=["sample/10BT/*.parquet"], langs={"en"}, max_rows=4_000_000, min_len=500, long_at=4000, url_col="url"),
 S("thai_law_ratchakitcha", "llm", "law_th", "hfp", "auto", repo="open-law-data-thailand/soc-ratchakitcha", files=["**/*.parquet"], langs={"th", "en"}, max_rows=500000, min_len=200, long_at=4000),
 S("thai_law_krisdika", "llm", "law_th", "hfp", "auto", repo="open-law-data-thailand/ocs-krisdika", files=["**/*.parquet"], langs={"th", "en"}, max_rows=200000, min_len=200, long_at=4000),
 S("pg19_books", "llm", "books_en", "hfp", "auto", repo="emozilla/pg19", files=["data/train-*.parquet"], langs={"en"}, max_rows=60000, min_len=2000, long_at=4000),
 S("numina_math", "llm", "reasoning_math", "hfp", "apache-2.0", repo="AI-MO/NuminaMath-CoT", files=["data/train-*.parquet"], langs={"en"}, max_rows=900000, min_len=80, mapper="qa:problem:solution"),
 # --- coding ---
 S("code_instructions_122k", "coding", "instruct", "hfj", "apache-2.0", repo="TokenBender/code_instructions_122k_alpaca_style", files=["code_instructions_120k.json"], max_rows=120000, min_len=40, mapper="alpaca", code=True),
 S("react_code_instructions", "coding", "instruct_frontend", "hfj", "mit", repo="cfahlgren1/react-code-instructions", files=["data/*.jsonl"], max_rows=50000, min_len=100, code=True),
 S("stack_smol_readable", "coding", "pretrain_code", "hfp", "odc-by", repo="BEE-spoke-data/the-stack-smol-xl-readable", files=["data/train-*.parquet"], max_rows=400000, min_len=200, long_at=6000, text_col="text", code=True, row_lic="max_stars_repo_licenses"),
 S("github_code_clean", "coding", "pretrain_code", "hfp", "per-row", repo="codeparrot/github-code-clean", files=["**/*.parquet"], max_rows=2_000_000, min_len=200, long_at=6000, text_col="code", code=True, row_lic="license"),
 S("opencodeinstruct", "coding", "instruct", "hfp", "auto", repo="nvidia/OpenCodeInstruct", files=["**/*.parquet"], max_rows=1_500_000, min_len=60, code=True),
 S("magicoder_oss", "coding", "instruct", "hfp", "auto", repo="ise-uiuc/Magicoder-OSS-Instruct-75K", files=["**/*.jsonl", "**/*.parquet"], max_rows=80000, min_len=60, code=True),
 S("magicoder_evol", "coding", "instruct", "hfp", "auto", repo="ise-uiuc/Magicoder-Evol-Instruct-110K", files=["**/*.jsonl", "**/*.parquet"], max_rows=120000, min_len=60, code=True),
 S("codefeedback", "coding", "instruct", "hfp", "auto", repo="m-a-p/CodeFeedback-Filtered-Instruction", files=["**/*.jsonl", "**/*.parquet"], max_rows=200000, min_len=60, code=True),
 S("acecode", "coding", "instruct", "hfp", "auto", repo="TIGER-Lab/AceCode-87K", files=["**/*.parquet"], max_rows=90000, min_len=60, code=True),
 S("codeforces_cots", "coding", "reasoning_code", "hfp", "auto", repo="open-r1/codeforces-cots", files=["**/*.parquet"], max_rows=100000, min_len=100, code=True),
 # --- ocr / vlm (min 64 px, decodable, caption required, perceptual-hash dedup) ---
 S("iapp_th_handwriting", "ocr", "handwriting_th", "hfp", "apache-2.0", repo="iapp/thai_handwriting_dataset", files=["train-*.parquet"], max_rows=250000, min_len=1, text_col="text", media_col="image"),
 S("arxiv_2023_ocr", "ocr", "documents_en", "hfp", "auto", repo="SlowGuess/Arxiv_2023_OCR", files=["**/*.parquet"], max_rows=30000, min_len=1, media_col="auto"),
 S("arxiv_2024_ocr", "ocr", "documents_en", "hfp", "auto", repo="SlowGuess/Arxiv_2024_OCR", files=["**/*.parquet"], max_rows=30000, min_len=1, media_col="auto"),
 S("jp_money_ocr", "ocr", "documents_ja", "hfp", "auto", repo="Isamu136/Japanese-Political-Money-OCR-with-Qwen", files=["**/*.parquet"], max_rows=30000, min_len=1, media_col="auto"),
 S("docvqa_single_page", "vlm", "document_vqa", "hfp", "mit", repo="pixparse/docvqa-single-page-questions", files=["data/train-*.parquet"], max_rows=60000, min_len=1, mapper="qa:question:answers", media_col="image"),
 S("tr_docvqa_synth", "vlm", "document_vqa", "hfp", "auto", repo="Ethosoft/TR-DocVQA-Synth", files=["**/*.parquet"], max_rows=30000, min_len=1, media_col="auto"),
 S("chartqapro", "vlm", "chart_qa", "hfp", "mit", repo="ahmed-masry/ChartQAPro", files=["data/*.parquet"], max_rows=5000, min_len=1, mapper="qa:Question:Answer", media_col="image"),
 S("chartography", "vlm", "chart_qa", "hfp", "auto", repo="surgeai/Chartography-v1.1", files=["**/*.parquet"], max_rows=20000, min_len=1, media_col="auto"),
 S("chartm60k", "vlm", "chart_qa", "hfp", "auto", repo="RuiyangLiang/ChartM60k", files=["**/*.parquet"], max_rows=60000, min_len=1, media_col="auto"),
 S("website_screenshots", "vlm", "screenshots_ui", "hfp", "mit", repo="Zexanima/website_screenshots_image_dataset", files=["data/*.parquet"], max_rows=10000, min_len=0, mapper="objects", media_col="image"),
 S("screenshot_training", "vlm", "screenshots_ui", "hfp", "auto", repo="Chrisyichuan/screenshot-training-natural-filtered-4o-40k", files=["**/*.parquet"], max_rows=40000, min_len=1, media_col="auto"),
 # --- asr ---
 S("fleurs_th_en", "asr", "speech_th_en", "fleurs", "cc-by-4.0", repo="google/fleurs", sets=[("th_th", "th"), ("en_us", "en")], splits=["dev", "test", "train"], fleurs=True),
 S("yt_boombignose", "asr", "youtube_owner", "yt", "owner-own-content", channel="https://www.youtube.com/@boombignose/videos", max_videos=1000, mode="owner", langs={"th", "en"}),
 S("yt_cc", "asr", "youtube_cc", "yt", "youtube-cc-by", mode="cc", max_videos=800, max_dur=3600, langs={"th", "en"},
   queries=["สอนภาษาไทย บรรยาย", "สัมภาษณ์ ภาษาไทย", "ข่าว ภาษาไทย", "thai lecture", "บรรยาย วิชาการ", "สอนโปรแกรม ภาษาไทย", "python tutorial", "security talk", "machine learning lecture"]),
 S("yt_standard", "youtube_standard", "speech", "yt", "youtube-standard", mode="std", max_videos=100000, langs={"th", "en"}),
 # --- ShareAlike area (isolated: <NAS>/rag_sharealike/phase2) ---
 S("thwiki_clean", "sharealike", "wikipedia_th", "hfp", "cc-by-sa-3.0", repo="pythainlp/thai_wikipedia_clean_20230101", files=["data/*.parquet"], sa=True, langs={"th", "en"}, max_rows=2_000_000, min_len=200, long_at=4000),
 S("stackexchange_prefs", "sharealike", "stackexchange_qa", "hfp", "cc-by-sa-4.0", repo="HuggingFaceH4/stack-exchange-preferences", files=["data/Stackoverflow.com/*.parquet", "data/security.stackexchange.com/*.parquet", "data/serverfault.com/*.parquet", "data/superuser.com/*.parquet", "data/unix.stackexchange.com/*.parquet", "data/softwareengineering.stackexchange.com/*.parquet", "data/datascience.stackexchange.com/*.parquet", "data/ai.stackexchange.com/*.parquet", "data/thai.stackexchange.com/*.parquet"], sa=True, langs=None, max_rows=3_000_000, min_len=200, mapper="se"),
 # --- platform_restricted (license=platform-tos, isolated, usernames stripped, tox/nsfw tagged) ---
 PR("pantip_qa_200k", "pantip", "amitysolution/Pantip_QA_200000_20220220", ["*.csv"], max_rows=300000),
 PR("pantip_qa_1k", "pantip", "Adun/pantip_qa_1000", ["*.csv"], max_rows=5000),
 PR("wongnai_reviews", "wongnai", "Wongnai/wongnai_reviews", ["data/train-*.parquet"], max_rows=100000),
 PR("wisesight_social", "wisesight", "pythainlp/wisesight_sentiment", ["wisesight_sentiment/train-*.parquet"], max_rows=100000, min_len=15),
 PR("reddit_tech", "reddit", "HuggingFaceGECLM/REDDIT_comments", ["data/programming-*.parquet", "data/netsec-*.parquet", "data/sysadmin-*.parquet", "data/LocalLLaMA-*.parquet", "data/MachineLearning-*.parquet",
    "data/learnprogramming-*.parquet", "data/cybersecurity-*.parquet", "data/AskNetsec-*.parquet", "data/Thailand-*.parquet", "data/thailand-*.parquet", "data/askscience-*.parquet", "data/explainlikeimfive-*.parquet"], max_rows=3_000_000),
 PR("hackernews", "hackernews", "open-index/hacker-news", ["data/20*/*.parquet"], max_rows=2_000_000, text_col="text"),
 S("thai_news_blogs_crawl", "platform_restricted", "web_crawl", "crawl", "platform-tos", restricted=True, cloak=True, langs={"th", "en"}, min_len=300, max_pages=20000,
   sites=["www.blognone.com", "prachatai.com", "www.thaipbs.or.th", "www.gotoknow.org", "www.bangkokpost.com", "techsauce.co", "www.beartai.com", "brandinside.globish.co.th", "thestandard.co",
          "www.khaosod.co.th", "www.matichon.co.th", "www.thairath.co.th", "www.sanook.com", "www.kapook.com", "mgronline.com", "pantip.com", "www.dek-d.com", "blockdit.com", "www.jeban.com", "www.wongnai.com",
          "www.ncsa.or.th", "www.thaicert.or.th", "data.go.th", "www.ratchakitcha.soc.go.th", "www.krisdika.go.th"]),
]
TO_BUY_NOTES = [  # unclear / restricted: recorded as notes, not data
 ("exploit-db", "GPL + working exploit code: out of scope (defensive-only rule)"),
 ("common_voice (HF mirrors)", "gated / account login required; Phase 1 already holds 21k CC0 Thai clips"),
 ("hotdogs/thai-speech-20k", "CC-BY card but transcripts look machine-garbled: quality fail"),
 ("Facebook, X/Twitter, Instagram, TikTok, LINE OpenChat/VOOM, member-only areas", "need an account/login: not collected"),
 ("Shopee / Lazada reviews", "anti-bot / robots disallow: not collected"),
 ("Reddit live crawl", "robots.txt disallows; only archive dumps (HF mirrors) used"),
 ("Thai podcasts (RSS)", "audio + show notes but no transcripts: no ASR pairs; round 2 if a transcript source is found"),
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
    if th / (th + la) > 0.5: return "th"  # confidence threshold: >50% Thai letters
    w = re.findall(r"[a-z]+", s.lower())
    return "en" if w and sum(x in EN_STOP for x in w) / len(w) > 0.08 else "other"

SPAM = re.compile(r"สล็อต|บาคาร่า|เว็บพนัน|แทงบอล|หวยออนไลน์|คาสิโน|ufabet|slot gacor|viagra|cialis|porn|xxx|casino|betting|lorem ipsum|เว็บตรง", re.I)
BOILER = re.compile(r"cookie policy|accept all cookies|enable javascript|all rights reserved|privacy policy|terms of use|subscribe to our newsletter|คุกกี้|นโยบายความเป็นส่วนตัว", re.I)
GEN_MARK = re.compile(r"auto-?generated|do not edit|generated by|@generated|this file was generated|DO NOT MODIFY", re.I)
CODE_BAD_EXT = {"json", "csv", "tsv", "xml", "txt", "svg", "lock", "log", "sql", "ipynb", "md", "rst", "yaml", "yml", "toml", "min.js"}

def quality(t, spec, lg="en"):
    """Gopher/C4-style rule filter. Returns reject reason or None."""
    if len(t) < spec.get("min_len", 1): return "too_short"
    if len(t) > 400_000: return "too_long"
    if spec.get("code"): return code_quality(t)
    if spec["kind"].startswith("cyber") or spec.get("media_col") or spec.get("fleurs"): return None
    if SPAM.search(t[:20000]): return "spam"
    if len(BOILER.findall(t[:20000])) >= 3: return "boilerplate"
    s = t[:20000]; letters = sum(c.isalpha() for c in s)
    if letters / len(s) < 0.5: return "low_alpha"
    if (s.count("#") + s.count("...") + s.count("…")) / max(len(s.split()), 1) > 0.1: return "symbol_ratio"
    lines = [l.strip() for l in t.split("\n") if l.strip()]
    if len(lines) > 8:
        if len(set(lines)) / len(lines) < 0.5: return "repetitive"
        if sum(l[:1] in "-*•·" for l in lines) / len(lines) > 0.9: return "bullet_list"
        if sum(l.endswith(("...", "…")) for l in lines) / len(lines) > 0.3: return "truncated_lines"
    if lg == "en":
        w = s.split()
        if len(w) >= 50 and sum(any(c.isalpha() for c in x) for x in w) / len(w) < 0.8: return "non_word_ratio"
        if not 3 <= sum(len(x) for x in w) / max(len(w), 1) <= 10: return "mean_word_len"
        if sum(x.lower() in EN_STOP for x in w) < 2: return "no_stopwords"  # machine-garbled / not prose
    if lg == "th" and len(TH_RE.findall(s)) / max(letters, 1) < 0.6: return "mixed_script"
    return None

def code_quality(t):
    ls = t.split("\n"); mx = max(map(len, ls)); n = len(t)
    if mx > 1000 or n / len(ls) > 100: return "minified_or_long_lines"
    if GEN_MARK.search(t[:1500]): return "autogenerated"
    if not 0.25 <= sum(c.isalnum() for c in t) / n <= 0.9: return "alnum_ratio"
    return None

_MASKS = [(zlib.crc32(b"mh%d" % i) * 2654435761) & 0xFFFFFFFF for i in range(32)]
def minhash(t):
    s = re.sub(r"\s+", " ", t[:3000]); g = {zlib.crc32(s[i:i + 5].encode()) for i in range(0, max(len(s) - 4, 1), 2)}
    return [min(x ^ m for x in g) for m in _MASKS]

def img_check(b):
    """min 64px side, decodable, 9x8 dHash. Returns hash hex or '!reason'."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(b)); w, h = im.size
        if min(w, h) < 64: return "!low_resolution"
        g = im.convert("L").resize((9, 8)); px = list(g.getdata())
        return "%016x" % sum(1 << (r * 8 + c) for r in range(8) for c in range(8) if px[r * 9 + c] > px[r * 9 + c + 1])
    except Exception: return "!broken_image"

MENTION = re.compile(r"(?<![\w])/?(?:u|r/u|user)/[\w-]+|@[\w.]{2,30}|\bคุณ\s?[\w]+:\s", re.I)
BOTSPAM = re.compile(r"i am a bot|this action was performed automatically|^\[(deleted|removed)\]$|ติดต่อสอบถาม.*line|add line @|แอดไลน์", re.I | re.M)
ILLEGAL = re.compile(r"child (porn|sexual abuse material)|\bcsam\b|เด็ก.{0,10}(โป๊|อนาจาร)", re.I)
TOXIC = re.compile(r"\b(fuck|shit|bitch|asshole|cunt)\b|เหี้ย|สัส|ควย|ไอ้สัตว์|อีดอก", re.I)
NSFW = re.compile(r"\b(porn|nsfw|nude|sex)\b|โป๊|เซ็กส์|ภาพเปลือย", re.I)
def platform_clean(t):
    """restricted-area text: drop usernames/@mentions, drop deleted/bot/spam/illegal, tag toxic/nsfw (tag, don't delete)."""
    if ILLEGAL.search(t): return None, "illegal", []
    if BOTSPAM.search(t): return None, "deleted_or_bot", []
    if SPAM.search(t): return None, "spam", []
    t = MENTION.sub("", t); tags = (["toxic"] if TOXIC.search(t) else []) + (["nsfw"] if NSFW.search(t) else [])
    return t, ("too_short" if len(t) < 40 else None), tags

# ---- state: dedup, cursors, manifest, NAS stats ----
class State:
    def __init__(s, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        s.c = sqlite3.connect(path, timeout=300, isolation_level=None); s.c.execute("pragma journal_mode=wal"); s.c.execute("pragma synchronous=normal")  # autocommit: several processes share this DB
        s.c.executescript("""create table if not exists seen(sha text primary key, source text);
        create table if not exists sim(b0 int,b1 int,b2 int,b3 int,h text);
        create table if not exists mh(k int, d int);create index if not exists imh on mh(k);create index if not exists imd on mh(d);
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
        if near and len(text) >= 200: return s.nearcheck(text)
        return None
    def nearcheck(s, text, insert=True):
        sig = minhash(text); ks = [(i << 32) | zlib.crc32(repr(sig[i * 4:i * 4 + 4]).encode()) for i in range(8)]
        hits = {}
        for k in ks:
            for (d,) in s.c.execute("select d from mh where k=?", (k,)): hits[d] = hits.get(d, 0) + 1
        if any(v >= 2 for v in hits.values()): return "dup_near"
        if insert:
            did = (s.c.execute("select coalesce(max(d),0)+1 from mh").fetchone()[0]); s.c.executemany("insert into mh values(?,?)", [(k, did) for k in ks])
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
        if du.free < MIN_FREE: print(f"NAS free {du.free / GiB:.0f}GiB < 1TiB: stop", flush=True); sys.exit(EXIT_FLOOR)
        try: s.st.c.execute("pragma wal_checkpoint(PASSIVE)")  # keep the WAL from growing without bound
        except Exception: pass
        while stage_used() > MAX_STAGE: print("staging cap, waiting", flush=True); time.sleep(60)
    def put(s, local, rel):
        """copy staging file to NAS (tmp + rename), verify size, delete staging."""
        local = Path(local); sz = local.stat().st_size
        if DRY: local.unlink(); return sz
        s.gate(); dst = root_for(rel); dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + ".part")
        with open(local, "rb") as a, open(tmp, "wb") as b:
            while ch := a.read(8 << 20): b.write(ch); time.sleep(0.02)
        if tmp.stat().st_size != sz: sys.exit(f"verify failed {rel}")
        os.replace(tmp, dst); local.unlink(); s.st.put("added", s.st.get("added", 0) + sz); return sz

def root_for(rel):
    """isolation: ShareAlike / youtube_standard / platform_restricted live outside the commercial-safe phase2/ tree."""
    if rel.startswith(("youtube_standard/", "platform_restricted/", "synthetic/")): return NAS / rel
    if rel.startswith("sharealike/"): return NAS / "rag_sharealike" / "phase2" / rel[len("sharealike/"):]
    return P2 / rel
def nas_rel(rel): return str(root_for(rel).relative_to(NAS))
AREAS = {"phase2": P2 / "catalog" / "CATEGORY_INDEX.json", "youtube_standard": NAS / "youtube_standard" / "INDEX.json",
         "platform_restricted": NAS / "platform_restricted" / "INDEX.json", "sharealike": NAS / "rag_sharealike" / "phase2" / "INDEX.json"}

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
        if sp.get("restricted") and text:
            text, why, tags = platform_clean(text)
            if why: return s.reject(why)
            if tags: fields = {**(fields or {}), "tags": tags}
        if not text and not media: return s.reject("empty")
        lg = rec_lang or ("code" if sp.get("code") else lang_id(text) if text else "other")
        why = quality(text, sp, lg) if text else None
        if not why and sp.get("langs") and lg not in sp["langs"] and text and not sp.get("code"): why = "lang_mismatch"
        if why: return s.reject(why)
        ph = None
        if media and ext in ("jpg", "png"):
            ph = img_check(media)
            if ph.startswith("!"): return s.reject(ph[1:])
            if s.st.c.execute("select 1 from seen where sha=?", ("ph:" + ph,)).fetchone(): return s.reject("dup_image_phash")
        sha = hashlib.sha256((text + "\0").encode() + (media or b"")).hexdigest()
        why = s.st.dup(sha, text, near and not media)
        if why: return s.reject(why)
        s.st.mark(sha, sp["id"])
        if ph: s.st.mark("ph:" + ph, sp["id"])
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
            rec["media"] = nas_rel(f"{rec['category']}/{sub}/{s.tarp.name}") + "#" + name
            if s.tar.fileobj.tell() > (256 << 20): s._close_tar()
        if s.fh is None: s.jp = s.dir / f"{sp['id']}-{RUN}-{s.k:04d}.jsonl"; s.fh = open(s.jp, "w")
        s.fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); s.rows += 1
        if s.rows % 500 == 0: s.st.c.commit()  # short write txns: several processes share the state DB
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
PAIRS = [("instruction", "output"), ("instruction", "response"), ("query", "response"), ("problem", "solution"), ("question", "answer"),
         ("prompt", "completion"), ("prompt", "response"), ("Question", "Answer"), ("question", "answers"), ("query", "answer")]
def row_text(r, spec):
    m = spec.get("mapper", "")
    if m.startswith("qa:"):
        _, q, a = m.split(":"); qv, av = r.get(q), r.get(a)
        qv = qv[0] if isinstance(qv, list) and qv else qv; av = av[0] if isinstance(av, list) and av else av
        return f"Question: {qv}\nAnswer: {av}", {"question": qv, "answer": av}
    if m == "alpaca":
        i = r.get("instruction", ""); inp = r.get("input", ""); o = r.get("output", "")
        return f"{i}\n{inp}\n\n{o}".strip(), {"instruction": i, "input": inp, "output": o}
    if m == "se":
        strip = lambda x: re.sub(r"<[^>]+>", " ", x or "")
        an = sorted(r.get("answers") or [], key=lambda a: -(a.get("pm_score") or 0))
        if not an: return "", None
        return f"Question: {strip(r.get('question'))}\n\nAnswer: {strip(an[0].get('text'))}", {"date": r.get("date")}
    if m == "objects": return "", {"objects": json.dumps(r.get("objects"), ensure_ascii=False)[:2000], "w": r.get("width"), "h": r.get("height")}
    tc = spec.get("text_col")
    if tc: return r.get(tc) or "", None
    for k in ("messages", "conversations"):
        if r.get(k) and isinstance(r[k], list):
            return "\n".join(f"{x.get('role', x.get('from', ''))}: {x.get('content', x.get('value', ''))}" for x in r[k]), None
    for q, a in PAIRS:
        if r.get(q) and r.get(a):
            qv = r[q][0] if isinstance(r[q], list) else r[q]; av = r[a][0] if isinstance(r[a], list) else r[a]
            return f"{qv}\n\n{av}", {"question": str(qv)[:2000]}
    for k in ("text", "content", "code", "output", "caption", "ocr", "body", "comment", "review_body", "message"):
        if isinstance(r.get(k), str) and r[k]: return r[k], None
    return " ".join(v for k, v in r.items() if isinstance(v, str) and not re.search(r"author|user|name|(^|_)id$|link|url|flair|permalink|license", k, re.I))[:20000], None

def lic_row_ok(spec, r):
    col = spec.get("row_lic")
    if not col: return True
    v = r.get(col); ls = [x.lower() for x in ([v] if isinstance(v, str) else (v or []))]
    return bool(ls) and all(x in CODE_LIC for x in ls)

def check_repo_license(spec):
    from huggingface_hub import HfApi
    i = HfApi().dataset_info(spec["repo"]); lic = [t[8:] for t in i.tags if t.startswith("license:")]
    card = lic[0] if lic else None
    if spec.get("restricted") or spec.get("sa"):  # isolated areas: only gated=False required; card license recorded, label forced
        if i.gated: raise RuntimeError(f"gated {spec['repo']}")
        if spec.get("sa") and card not in ("cc-by-sa-3.0", "cc-by-sa-4.0"): raise RuntimeError(f"sa gate {card}")
        spec["card_license"] = card; return
    if i.gated or (card not in OK_LIC and not spec.get("row_lic")) or (card and any(x in card for x in SHAREALIKE)):
        raise RuntimeError(f"license gate: {spec['repo']} card={lic} gated={i.gated}")
    if spec["license"] == "auto": spec["license"] = card or "per-row"
    elif card and card != spec["license"] and not spec.get("row_lic"): raise RuntimeError(f"license mismatch {spec['repo']} {card}")

def expand(spec, fs):
    out = []
    for f in spec["files"]:
        if "*" in f:
            g = sorted(x.split(spec["repo"] + "/", 1)[1] for x in fs.glob(f"datasets/{spec['repo']}/{f}"))
            if any("train" in x for x in g): g = [x for x in g if "train" in x]
            out += g
        else: out.append(f)
    return [x for x in out if x.endswith((".parquet", ".json", ".jsonl", ".csv"))]

def harvest_hf(spec, st, nas):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download
    check_repo_license(spec); sk = Sink(spec, st, nas); cur = st.cur(spec["id"]); fs = HfFileSystem()
    mc = spec.get("media_col"); fi0, rg0 = cur.get("file", 0), cur.get("rg", 0)
    try:
        files = expand(spec, fs); print(f"[{spec['id']}] {len(files)} files from {fi0}", flush=True)
        for fi, f in enumerate(files):
            if fi < fi0 or sk.full(): continue
            try:
                if f.endswith(".parquet"):
                    pf = pq.ParquetFile(fs.open(f"datasets/{spec['repo']}/{f}"))
                    for rg in range(rg0 if fi == fi0 else 0, pf.num_row_groups):
                        nas.gate()
                        for b in pf.iter_batches(batch_size=512, row_groups=[rg]):
                            for r in b.to_pylist():
                                if sk.full(): break
                                feed(spec, sk, r, mc)
                        st.setcur(spec["id"], {"file": fi, "rg": rg + 1})
                        if sk.full(): break
                else:
                    p = hf_hub_download(spec["repo"], f, repo_type="dataset", local_dir=str(STAGE / "dl"))
                    if p.endswith(".csv"): import csv; csv.field_size_limit(10**8); rows = csv.DictReader(open(p, encoding="utf8", errors="ignore"))
                    else: rows = json.load(open(p)) if p.endswith(".json") else (json.loads(l) for l in open(p))
                    for r in rows:
                        if sk.full(): break
                        feed(spec, sk, r, mc)
                    os.unlink(p)
            except Exception as e: print(f"[{spec['id']}] file {f} skipped: {type(e).__name__} {str(e)[:100]}", flush=True)
            st.setcur(spec["id"], {"file": fi + 1, "rg": 0})
    finally: sk.close()

def feed(spec, sk, r, mc):
    if not lic_row_ok(spec, r): return sk.reject("row_license")
    if spec.get("code") and str(r.get("ext", "")).lower().lstrip(".") in CODE_BAD_EXT: return sk.reject("data_file")
    text, fields = row_text(r, spec); media = None; ext = "jpg"
    if mc:
        v = r.get(mc) if mc != "auto" else next((x for k, x in r.items() if k in ("image", "img", "images", "picture", "png") and x), None)
        if isinstance(v, list) and v: v = v[0]
        media = v.get("bytes") if isinstance(v, dict) else v
        if not isinstance(media, (bytes, bytearray)) or not media: return sk.reject("no_media")
        ext = "png" if media[:4] == b"\x89PNG" else "jpg"
        if not text.strip(): return sk.reject("no_caption")
    sk.add(text, fields, media, ext, url=r.get(sk.spec.get("url_col", "-"), "") or "")

# ---- ASR filters ----
import wave, array
def speech_ok(raw):
    """raw 16 kHz mono s16le. 1-30 s, >=30% active 20 ms frames (cheap energy VAD). Returns (reason|None, seconds)."""
    pcm = array.array("h"); pcm.frombytes(raw[: len(raw) // 2 * 2]); sec = len(pcm) / 16000
    if not 1 <= sec <= 30: return "duration_out_of_range", sec
    fr = [(sum(x * x for x in pcm[i:i + 320]) / 320) ** 0.5 for i in range(0, len(pcm) - 320, 320)]
    thr = max(150, 0.15 * sorted(fr)[int(len(fr) * 0.95)]) if fr else 1e9
    return (None if fr and sum(f > thr for f in fr) / len(fr) >= 0.3 else "silence"), sec

def add_audio(sk, text, wav, dur, lg, sp, loc):
    """FLEURS: transcript required, duration/VAD gate, stored as 16k mono flac."""
    ff = ["ffmpeg", "-v", "error"]
    raw = subprocess.run(ff + ["-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"], input=wav, capture_output=True).stdout
    why, sec = speech_ok(raw)
    if why: return sk.reject(why)
    if not text.strip(): return sk.reject("no_transcript")
    flac = subprocess.run(ff + ["-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0", "-f", "flac", "pipe:1"], input=raw, capture_output=True).stdout
    before = sk.rows; sk.add(text, {"duration_s": round(sec, 2), "split": sp, "locale": loc}, flac, "flac", url="https://huggingface.co/datasets/google/fleurs", near=False, rec_lang=lg)
    if sk.rows > before: sk.hours += sec / 3600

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
                    if len(c) >= 4: tr[c[1]] = c[3]
                tp = hf_hub_download(spec["repo"], f"data/{loc}/audio/{sp}.tar.gz", repo_type="dataset", local_dir=str(STAGE / "dl"))
                with tarfile.open(tp) as t:
                    for m in t:
                        if not m.isfile() or not m.name.endswith(".wav"): continue
                        wav = t.extractfile(m).read(); fn = os.path.basename(m.name)
                        add_audio(sk, tr.get(fn, ""), wav, 0, lg, sp, loc)
                        if DRY and sk.rows >= 5: break
                os.unlink(tp); st.setcur(spec["id"], {"done": done + [key]}); done.append(key)
    finally: sk.close()

# ---- ASR: YouTube. owner + CC -> commercial-safe asr/; standard-license channels -> isolated youtube_standard/ ----
YT = ["yt-dlp", "--no-warnings", "--no-cookies", "--sleep-requests", "1", "--sleep-interval", "5", "--max-sleep-interval", "15", "--limit-rate", "2M"]
CC_SP = "EgIwAQ%253D%253D"  # YouTube search filter: Creative Commons
BOT = re.compile(r"sign in to confirm|not a bot|HTTP Error 429|Too Many Requests|confirm you.re not", re.I)
class Blocked(Exception): pass
def yt(args, retry=True):
    """one yt-dlp call, no cookies. On bot-check/429: sleep through the back-off (3 h, doubling to 12 h; no evasion) and retry. Only DRY gives up."""
    wait = 3 * 3600
    while True:
        r = subprocess.run(YT + args, capture_output=True, text=True)
        if not BOT.search(r.stderr or ""): return r
        print(f"YT_BACKOFF {datetime.now(timezone.utc):%Y%m%dT%H%M} sleep {wait // 3600}h: {r.stderr[-120:].strip()}", flush=True)
        if DRY: raise Blocked()
        time.sleep(wait); wait = min(wait * 2, 12 * 3600)
def yt_json(url, n=None):
    r = yt(["--flat-playlist", "-J"] + (["--playlist-end", str(n)] if n else []) + [url]); o = r.stdout
    return json.loads(o) if o.strip().startswith("{") else {}

STD_QUERIES = ["บรรยาย ภาษาไทย", "สัมภาษณ์ ภาษาไทย", "พอดแคสต์ ภาษาไทย", "ข่าว ภาษาไทย", "สารคดี ภาษาไทย", "เล่าเรื่อง ภาษาไทย", "TEDx Thailand", "สอนเขียนโปรแกรม",
    "สอน python ภาษาไทย", "AI ภาษาไทย", "ความปลอดภัยไซเบอร์ ภาษาไทย", "สอนทำอาหาร", "ธุรกิจ การเงิน ภาษาไทย", "สุขภาพ แพทย์ ให้ความรู้", "cybersecurity conference talk",
    "python tutorial", "DEF CON talk", "CVE explained", "kubernetes talk", "LLM tutorial", "machine learning lecture", "secure coding talk", "reverse engineering lecture (defensive)", "devsecops talk"]

def seg_events(path):
    ev = []
    for e in json.load(open(path)).get("events", []):
        t = "".join(x.get("utf8", "") for x in e.get("segs", [])).replace("\n", " ").strip()
        if t and "tStartMs" in e: ev.append((e["tStartMs"] / 1000, (e["tStartMs"] + e.get("dDurationMs", 0)) / 1000, t))
    ev.sort(); out = []
    for s0, e0, t in ev:
        if out and s0 - out[-1][1] < 0.6 and e0 - out[-1][0] <= 20: out[-1] = (out[-1][0], max(out[-1][1], e0), out[-1][2] + " " + t)
        else: out.append((s0, e0, t))
    return [x for x in out if 1 <= x[1] - x[0] <= 30]

def silences(path):
    o = subprocess.run(["ffmpeg", "-i", str(path), "-af", "silencedetect=noise=-35dB:d=0.4", "-f", "null", "-"], capture_output=True, text=True).stderr
    st_, out = None, []
    for l in o.splitlines():
        m = re.search(r"silence_start: ([\d.]+)", l)
        if m: st_ = float(m.group(1))
        m = re.search(r"silence_end: ([\d.]+)", l)
        if m and st_ is not None: out.append((st_, float(m.group(1)))); st_ = None
    return out

def process_video(spec, sk, st, nas, vid, meta, mode):
    """download audio (+subs), cut subtitle-aligned 1-30 s opus segments, VAD-gate, store."""
    sub_m, sub_a = meta.get("subtitles") or {}, meta.get("automatic_captions") or {}
    hint = (meta.get("language") or "")[:2]
    pick = next(((lg, True) for lg in [hint, "th", "en"] if lg in ("th", "en") and lg in sub_m), None) or next(((lg, False) for lg in [hint, "th", "en"] if lg in ("th", "en") and lg in sub_a), None)
    if not pick: return sk.reject("yt_no_subtitles")
    lg, manual = pick; d = STAGE / "yt" / vid; d.mkdir(parents=True, exist_ok=True)
    try:
        yt(["-x", "--audio-format", "opus", "--postprocessor-args", "ExtractAudio:-ar 16000 -ac 1", "--write-subs" if manual else "--write-auto-subs", "--sub-langs", lg,
            "--sub-format", "json3", "-o", str(d / "%(id)s.%(ext)s"), f"https://www.youtube.com/watch?v={vid}"])
        au, sj = d / f"{vid}.opus", d / f"{vid}.{lg}.json3"
        if not au.exists() or not sj.exists(): return sk.reject("yt_download_failed")
        sil = silences(au); sub = spec["subcategory"]; sl = sub + ("" if manual else "_auto")
        for s0, e0, t in seg_events(sj):
            ov = sum(max(0, min(e0, b) - max(s0, a)) for a, b in sil)
            if ov / (e0 - s0) > 0.7: sk.reject("silence_or_music"); continue
            opus = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{s0:.2f}", "-t", f"{e0 - s0:.2f}", "-i", str(au), "-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", "32k", "-f", "ogg", "pipe:1"], capture_output=True).stdout
            before = sk.rows
            sk.add(t, dict(channel=meta.get("channel"), channel_id=meta.get("channel_id"), video_id=vid, upload_date=meta.get("upload_date"), start=round(s0, 2), end=round(e0, 2),
                           duration_s=round(e0 - s0, 2), yt_license=meta.get("license"), auto_caption=not manual, sub_lang=lg, title=(meta.get("title") or "")[:200]),
                   opus, "opus", url=f"https://www.youtube.com/watch?v={vid}", lic=("youtube-standard" if mode == "std" else meta.get("license") or spec["license"]),
                   sub=sl, near=False)
            if sk.rows > before: sk.hours += (e0 - s0) / 3600; sk.rej["_hours_manual"] = sk.rej.get("_hours_manual", 0) + ((e0 - s0) / 3600 if manual else 0)
        nas.put(sj, f"{spec['category']}/{sl}/subs/{vid}.{lg}.json3")
    finally: shutil.rmtree(d, ignore_errors=True)

def video_ok(meta, mode, spec):
    if meta.get("availability") not in (None, "public", "unlisted") : return "yt_not_public"
    if (meta.get("age_limit") or 0) >= 18: return "yt_age_gated"
    if meta.get("is_live") or meta.get("live_status") in ("is_live", "is_upcoming"): return "yt_live"
    if (meta.get("duration") or 0) > spec.get("max_dur", 7200): return "yt_too_long"
    lic = (meta.get("license") or "").lower()
    if mode == "cc" and CC_YT not in lic: return "yt_not_cc"
    if mode == "owner" and "boombignose" not in (meta.get("channel") or "").lower(): return "yt_not_owner"
    return None

def harvest_yt(spec, st, nas):
    sk = Sink(spec, st, nas); mode = spec["mode"]; cap = 2 if DRY else spec["max_videos"]; n = 0
    def todo(vids):
        return [v for v in vids if not st.c.execute("select 1 from seen where sha=?", ("yt:" + v,)).fetchone()]
    try:
        if mode == "owner": groups = [("owner", yt_json(spec["channel"], cap)["entries"])]
        else:
            chans = st.get(f"yt_ch_{mode}", {})
            for q in (spec["queries"] if mode == "cc" else STD_QUERIES)[: (1 if DRY else 99)]:
                u = f"https://www.youtube.com/results?search_query={q.replace(' ', '+')}" + (f"&sp={CC_SP}" if mode == "cc" else "")
                for e in yt_json(u, 30).get("entries", []):
                    if e and e.get("id"):
                        cid = e.get("channel_id") or e["id"]; c = chans.setdefault(cid, {"name": e.get("channel"), "vids": [], "manual": None}); c["vids"].append(e["id"])
            st.put(f"yt_ch_{mode}", chans)
            def prio(kv):  # manual-subtitle channels first (probe one video per channel)
                c = kv[1]
                if c["manual"] is None and c["vids"]:
                    m = json.loads(yt(["-J", "--skip-download", f"https://www.youtube.com/watch?v={c['vids'][0]}"]).stdout or "{}")
                    c["manual"] = any(l in (m.get("subtitles") or {}) for l in ("th", "en"))
                return not c["manual"]
            order = sorted(chans.items(), key=prio) if mode == "std" else list(chans.items())
            st.put(f"yt_ch_{mode}", chans)
            groups = []
            for cid, c in order:
                vids = c["vids"] if mode == "cc" else [x["id"] for x in yt_json(f"https://www.youtube.com/channel/{cid}/videos", 500).get("entries", []) if x]
                groups.append((cid, [{"id": v} for v in vids]))
        for gname, ents in groups:
            for e in todo([x["id"] for x in ents if x]):
                if n >= cap: return
                meta = json.loads(yt(["-J", "--skip-download", f"https://www.youtube.com/watch?v={e}"]).stdout or "{}")
                why = video_ok(meta, mode, spec) if meta else "yt_meta_failed"
                if why: sk.reject(why)
                else: process_video(spec, sk, st, nas, e, meta, mode); n += 1
                st.mark("yt:" + e, spec["id"]); st.c.commit()
    except Blocked: print(f"[{spec['id']}] stopped: YouTube bot-check/429, resume later", flush=True)
    finally: sk.close()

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
                    if not (nm.endswith(".json") and "cves/" in nm) or sk.full(): continue
                    try:
                        j = json.loads(z.read(nm)); cn = j.get("containers", {}).get("cna", {}); md = j.get("cveMetadata", {})
                        if md.get("state") != "PUBLISHED": continue
                        desc = next((x["value"] for x in cn.get("descriptions", []) if x.get("lang", "en").startswith("en")), "")
                        cw = sorted({d.get("cweId") for pt in cn.get("problemTypes", []) for d in pt.get("descriptions", []) if d.get("cweId")})
                        aff = "; ".join(f"{x.get('vendor', '')} {x.get('product', '')}".strip() for x in cn.get("affected", [])[:5])
                        sk.add(cve_row(md["cveId"], desc, {"Published": (md.get("datePublished") or "")[:10], "Assigner": md.get("assignerShortName"),
                               "CWE": ", ".join(cw), "Affected": aff}), {"cve": md["cveId"], "cwe": cw}, url=f"https://www.cve.org/CVERecord?id={md['cveId']}", near=False, rec_lang="en")
                    except Exception: sk.reject("schema_invalid")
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

# ---- polite robots-aware crawler for public no-login sites (restricted area, platform-tos) ----
from html.parser import HTMLParser
from urllib import robotparser
CRAWL_UA = "DataFactoryResearchBot/1.0 (polite; honors robots.txt)"
class _Txt(HTMLParser):
    def __init__(s): super().__init__(); s.skip = 0; s.out = []; s.title = ""; s.t = False; s.date = ""
    def handle_starttag(s, tag, a):
        if tag in ("script", "style", "nav", "footer", "header", "aside", "form", "noscript"): s.skip += 1
        if tag == "title": s.t = True
        if tag == "meta" and dict(a).get("property") in ("article:published_time", "og:published_time"): s.date = dict(a).get("content", "")[:10]
    def handle_endtag(s, tag):
        if tag in ("script", "style", "nav", "footer", "header", "aside", "form", "noscript") and s.skip: s.skip -= 1
        if tag == "title": s.t = False
        if tag in ("p", "h1", "h2", "h3", "li", "br"): s.out.append("\n")
    def handle_data(s, d):
        if s.t: s.title += d
        elif not s.skip: s.out.append(d)
def page_text(html):
    p = _Txt(); p.feed(html); body = "\n".join(l.strip() for l in "".join(p.out).split("\n") if len(l.strip()) > 30)
    return p.title.strip(), body, p.date

# ---- CloakBrowser fallback (owner-approved 2026-12-11). Only for pages plain HTTP cannot load (403/503/captcha wall, JS-only shell). ----
# Isolation: pinned keyless image (0.6.5; 0.7+ need a key), one container at a time, no host mounts except <STAGE>/cloak, no proxy, no cookies, fresh profile per page.
CLOAK_IMG = "cloakhq/cloakbrowser:0.6.5@sha256:d25e539dd029d899734aa6e2a706ccc7fa4014cc5654dc07cb5afcfe1048c4e9"
CAPTCHA = re.compile(r"captcha|are you a robot|verify you are human|just a moment|attention required|access denied", re.I)
def ram_free_pct():
    try: return int(re.search(r"(\d+)%", subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout).group(1))
    except Exception: return 100
def cloak_fetch(url):
    """-> (status, html) or None (docker/image unavailable, timeout, or redirected off the robots-checked host)."""
    d = STAGE / "cloak"; (d / "cache").mkdir(parents=True, exist_ok=True)
    while ram_free_pct() < 12: print("CLOAK waiting: RAM pressure", flush=True); time.sleep(60)
    (d / "cloak_fetch.py").write_text(Path(__file__).with_name("cloak_fetch.py").read_text()); (d / "in.json").write_text(json.dumps({"url": url})); (d / "out.json").unlink(missing_ok=True)
    cmd = ["docker", "run", "--rm", "--name", "phase2-cloak", "--memory", "1500m", "--cpus", "2", "--shm-size", "512m", "--pids-limit", "512", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:size=512m", "-e", "CLOAKBROWSER_CACHE_DIR=/work/cache", "-v", f"{d}:/work", "--entrypoint", "python", CLOAK_IMG, "/work/cloak_fetch.py"]
    try: subprocess.run(cmd, capture_output=True, text=True, timeout=150 if any((d / "cache").iterdir()) else 600)
    except Exception as e: print(f"CLOAK failed {type(e).__name__}", flush=True); subprocess.run(["docker", "rm", "-f", "phase2-cloak"], capture_output=True); return None
    try: o = json.loads((d / "out.json").read_text())
    except Exception: return None
    from urllib.parse import urlparse
    if urlparse(o["final"]).hostname != urlparse(url).hostname: return None  # never follow off the host we checked robots for
    return o["status"], o["html"]
def needs_js(html): return len(html) > 2000 and len(page_text(html)[1]) < 200

def harvest_crawl(spec, st, nas):
    sk = Sink(spec, st, nas); cap = 3 if DRY else spec["max_pages"]; sites = {}
    try:
        for dom in spec["sites"]:
            rp = robotparser.RobotFileParser(f"https://{dom}/robots.txt")
            try: rp.read()
            except Exception: sk.reject(f"robots_unreadable:{dom}"); continue
            if not rp.can_fetch(CRAWL_UA, f"https://{dom}/"): sk.reject(f"robots_disallow:{dom}"); continue
            maps = (rp.site_maps() or []) or [f"https://{dom}/sitemap.xml"]; urls = []
            for m in maps[:3]:
                try:
                    for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", get(m).text)[:20000]:
                        if loc.endswith(".xml") or "sitemap" in loc:
                            try: urls += re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", get(loc).text)[:5000]
                            except Exception: pass
                        else: urls.append(loc)
                except Exception: pass
            sites[dom] = dict(rp=rp, q=[u for u in dict.fromkeys(urls) if rp.can_fetch(CRAWL_UA, u) and not st.c.execute("select 1 from seen where sha=?", ("url:" + u,)).fetchone()][:cap], last=0.0, n=0)
            print(f"[crawl] {dom}: {len(sites[dom]['q'])} urls queued", flush=True)
        while any(v["q"] and not v.get("stop") for v in sites.values()):
            for dom, v in sites.items():
                if not v["q"] or v.get("stop"): continue
                nas.gate(); wait = 6 - (time.time() - v["last"])  # >=6 s between requests per site, one at a time
                if wait > 0: time.sleep(wait)
                u = v["q"].pop(0); v["last"] = time.time(); st.mark("url:" + u, spec["id"])
                try:
                    r = requests.get(u, headers={"User-Agent": CRAWL_UA}, timeout=30); fetcher = "http"; code, html = r.status_code, r.text
                    ctype = r.headers.get("content-type", "")
                    if code != 429 and spec.get("cloak") and (code in (403, 503) or CAPTCHA.search(html[:3000]) or (code == 200 and "html" in ctype and needs_js(html))):
                        c = cloak_fetch(u)  # fallback only; same robots-checked URL, same pacing
                        if c: code, html, ctype, fetcher = c[0], c[1], "text/html", "cloakbrowser"
                    if code in (403, 429, 503) or CAPTCHA.search(html[:3000]):  # ban / challenge we cannot pass: back off 3 h, then skip the site (no solver, no proxy)
                        print(f"CRAWL_BACKOFF {dom} {code}", flush=True); sk.reject(f"blocked:{dom}")
                        if v.get("bo"): v["stop"] = True
                        else: v["bo"] = True; v["q"].insert(0, u); v["last"] = time.time() + 3 * 3600
                        continue
                    if code != 200 or "html" not in ctype: sk.reject("http_error"); continue
                    title, body, date = page_text(html); fs = st.get("crawl_fetchers", {}); fs.setdefault(dom, {}); fs[dom][fetcher] = fs[dom].get(fetcher, 0) + 1; st.put("crawl_fetchers", fs)
                    sk.add(f"{title}\n\n{body}", {"platform": dom, "created": date, "fetcher": fetcher, "subforum": u.split("/")[3] if u.count("/") > 3 else ""}, url=u, sub=dom.replace("www.", ""))
                except Exception as e: sk.reject("fetch_error")
    finally: sk.close()

def run_source(spec, st, nas):
    k = spec["kind"]; f = harvest_crawl if k == "crawl" else harvest_hf if k in ("hfp", "hfj") else harvest_fleurs if k == "fleurs" else harvest_yt if k == "yt" else harvest_cyber
    t = time.time(); ok = True
    try: f(spec, st, nas)
    except Exception as e: print(f"[{spec['id']}] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True); ok = False
    print(f"[{spec['id']}] {time.time() - t:.0f}s stage={stage_used() >> 20}MB", flush=True); return ok

# ---- category index (one per isolation area; restricted areas never appear in the commercial-safe index) ----
def build_index(st):
    areas = {k: {} for k in AREAS}
    for s_, c, sub, lic, url, rows, by, fl, hrs, rej, upd in st.c.execute("select * from manifest"):
        area = c if c in ("youtube_standard", "platform_restricted", "sharealike") else "phase2"
        e = areas[area].setdefault(c, {}).setdefault(sub, {"sources": []})
        e["sources"].append(dict(source=s_, license=lic, url=url, rows=rows, bytes=by, files=fl, hours=round(hrs, 2), rejected=json.loads(rej), updated=upd))
    out = {}
    for area, cats in areas.items():
        idx = dict(generated=RUN, area=area, commercial_safe=(area == "phase2"), categories=cats)
        if area == "phase2":
            idx.update(phase1_untouched=True, to_buy_notes=[{"item": a, "note": b} for a, b in TO_BUY_NOTES],
                       nas=dict(baseline_p50_ms=st.get("nas_base"), worst_p50_ms=st.get("nas_worst"), pauses=st.get("nas_pauses", 0), added_bytes=st.get("added", 0)))
        out[area] = idx
        if not DRY and cats:
            AREAS[area].parent.mkdir(parents=True, exist_ok=True); AREAS[area].write_text(json.dumps(idx, indent=1, ensure_ascii=False))
    if not DRY:
        (P2 / "state").mkdir(parents=True, exist_ok=True); st.c.commit(); shutil.copyfile(STAGE / "phase2_state.sqlite", P2 / "state/phase2_state.sqlite")
    return out

def nas_put_plain(src, rel):
    d = P2 / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, d); os.unlink(src)

def report():
    st = State(STAGE / "phase2_state.sqlite"); tier = {x["id"]: x["tier"] for x in SOURCES}; L = []
    L += ["# Phase 2 harvest report", f"generated {RUN} UTC. Commercial-safe tree: `{P2}` (index `catalog/CATEGORY_INDEX.json`). Isolated: `youtube_standard/`, `platform_restricted/<platform>/`, `rag_sharealike/phase2/`.",
          f"NAS probe p50 baseline {st.get('nas_base')} ms, worst {st.get('nas_worst')} ms, pauses {st.get('nas_pauses', 0)}.", "",
          "| tier | category/sub | source | license | rows | GB | hours | rejected (top) |", "|---|---|---|---|---:|---:|---:|---|"]
    for s_, c, sub, lic, url, rows, by, fl, hrs, rej, upd in sorted(st.c.execute("select * from manifest"), key=lambda r: (tier.get(r[0], 1), r[1], r[0])):
        rj = {k: v for k, v in json.loads(rej).items() if not k.startswith("_")}; top = ", ".join(f"{k}:{v}" for k, v in sorted(rj.items(), key=lambda x: -x[1])[:3])
        L.append(f"| {tier.get(s_, 1)} | {c}/{sub} | {s_} | {lic} | {rows} | {by / 1e9:.2f} | {hrs:.1f} | {top} |")
    out = "\n".join(L); (P2.parent / "PHASE2_HARVEST_REPORT.md").write_text(out + "\n"); print(out)

def refresh_skip(spec, st):
    """Incremental round: True = nothing new for this source, skip it. HF sources re-run only when the dataset revision changed (cursor reset; row dedup absorbs overlap)."""
    k = spec["kind"]
    if k == "fleurs": return True  # static benchmark
    if k in ("hfp", "hfj"):
        try:
            from huggingface_hub import HfApi
            rev = HfApi().dataset_info(spec["repo"]).sha
        except Exception: return True
        if st.get("rev_" + spec["id"]) == rev: return True
        if st.get("rev_" + spec["id"]) is not None: st.setcur(spec["id"], {})  # new revision: rescan from the start
        st.put("rev_" + spec["id"], rev)
    return False

def selfcheck():
    assert normalize("ทำํา a@b.com 0812345678") .count("REDACTED") >= 2
    assert lang_id("สวัสดีครับ วันนี้อากาศดีมาก เราไปเที่ยวกัน") == "th" and lang_id("the cat is on the mat and it is that of the dog") == "en"
    assert th_id_ok("1101700230732") and not th_id_ok("1234567890123")
    assert minhash("hello world " * 30) == minhash("hello world " * 30) and quality("buy casino slots now" * 5, {"min_len": 1, "kind": "hfp"}) == "spam"
    assert code_quality("x=1\n" * 5) is None and code_quality("# auto-generated\nx=1") == "autogenerated"
    assert len({x["id"] for x in SOURCES}) == len(SOURCES)
    print("selfcheck ok")

def main():
    global DRY, RUN
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--source", default="")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--selfcheck", action="store_true"); ap.add_argument("--seed-phase1", action="store_true"); ap.add_argument("--report", action="store_true"); ap.add_argument("--tier", default="1,2")
    ap.add_argument("--exclude", default="", help="categories to skip"); ap.add_argument("--refresh", action="store_true", help="incremental round: re-check HF revisions, re-run feeds"); a = ap.parse_args()
    if a.selfcheck: return selfcheck()
    if a.report: return report()
    import signal; signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))  # graceful stop: sinks flush in finally
    DRY = a.dry_run; STAGE.mkdir(parents=True, exist_ok=True)
    st = State(STAGE / ("phase2_state_dry.sqlite" if DRY else "phase2_state.sqlite")); nas = Nas(st)
    if not DRY: P2.mkdir(parents=True, exist_ok=True)
    if a.seed_phase1:  # one-time: put Phase 1 text into the MinHash index so Phase 2 near-dedups against it
        n = 0
        for f in sorted(glob.glob(str(NAS / "datasets/*/*.jsonl"))):
            for l in open(f, encoding="utf8", errors="ignore"):
                try: t = json.loads(l).get("text") or ""
                except Exception: continue
                if len(t) >= 200: st.nearcheck(normalize(t)); n += 1
                if n % 500 == 0: st.c.commit()
        st.c.commit(); st.put("phase1_seeded", n); return print("seeded", n)
    nas.baseline(); only = set(filter(None, a.only.split(","))); one = set(filter(None, a.source.split(","))); excl = set(filter(None, a.exclude.split(","))); failed = []
    for spec in sorted(SOURCES, key=lambda x: x["tier"]):
        if str(spec["tier"]) not in a.tier.split(","): continue
        if (only and spec["category"] not in only) or (one and spec["id"] not in one) or spec["category"] in excl: continue
        if a.refresh and refresh_skip(spec, st): continue
        while stage_used() > MAX_STAGE: print("staging cap, waiting", flush=True); time.sleep(60)
        if not run_source(spec, st, nas): failed.append(spec["id"])
    build_index(st); print("index:", AREAS["phase2"], "worst p50", nas.worst, "pauses", nas.pauses, "failed", failed, flush=True)
    if failed: sys.exit(EXIT_PARTIAL)

if __name__ == "__main__":
    main()
