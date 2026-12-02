#!/usr/bin/env python3
"""Self-Evolution & Autonomous Discovery Engine for Data Factory.

Analyzes yield, category gaps, rejection patterns, and high-performing permissive
organizations in `dedup.sqlite` to:
  1) Identify the most under-represented categories for priority boosting
  2) Auto-discover sibling datasets/repos from top verified `free_commercial` authors/orgs
  3) Synthesize fresh non-duplicate search queries into `queries/auto_evolved_queries.json`
  4) Publish `catalog/MEGA_STATS.json` and `catalog/SELF_EVOLUTION.md`
"""
import collections
import json
import os
import re
import sqlite3
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import corpus_factory as cf

try:
    import bulk_harvester as _bh
except Exception:
    _bh = None

DEFAULT_STAGING = Path.home() / "OpenBot" / "Shared" / "data-factory-nas"
DEFAULT_REPO = Path(__file__).resolve().parent

_CHAT_TEMPLATE_LEAK_RE = re.compile(r"<\|(?:im_start|im_end|im_back|eot_id|start_header_id|end_header_id|start|end|user|assistant|system)\|>\s*(?:system|user|assistant)?\s*")
_ZERO_WIDTH_STRIP_RE = re.compile(r"[\u200b\u200c\u2060\ufeff\u202a-\u202e\u2066-\u2069]")


def enforce_sft_hygiene(staging_dir):
    """Strip excluded, quarantined, ShareAlike, RAG-only, and darkknight25 rows (including #synth-v1) from finetune/*/{sft,sft_synthesized}.jsonl."""
    staging = Path(staging_dir).expanduser()
    blocked_cids = (
        {k.lower() for k in cf.SFT_WEIGHT_TRAP_EXCLUSIONS}
        | {k.lower() for k in cf.QUARANTINED_REUPLOADS}
        | {k.lower() for k in cf.VERIFIED_SHAREALIKE_ITEMS}
    )
    if _bh is not None:
        blocked_cids |= {f"hf-dataset:{ds.lower()}" for ds in getattr(_bh, "RAG_ONLY_HF_ROW_SOURCES", ())}

    db_path = staging / "state" / "dedup.sqlite"
    if db_path.exists():
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            for (cid,) in conn.execute("SELECT canonical_id FROM items WHERE bucket != 'free_commercial'"):
                if cid:
                    blocked_cids.add(str(cid).strip().lower())
            conn.close()
        except Exception:
            pass

    pruned_total = 0
    sanitized_total = 0
    ft_root = staging / "finetune"
    if ft_root.exists():
        for fname in ("sft.jsonl", "sft_synthesized.jsonl"):
            for fpath in sorted(ft_root.glob(f"*/{fname}")):
                try:
                    raw_lines = fpath.read_text(encoding="utf-8", errors="replace").split("\n")
                except Exception:
                    continue
                kept = []
                seen_ids = set()
                dirty = False
                for ln in raw_lines:
                    if not ln.strip():
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        dirty = True
                        pruned_total += 1
                        continue
                    rid = str(obj.get("id") or "").strip()
                    base_id = rid.split("#", 1)[0].strip().lower()
                    src_lo = str(obj.get("source") or "").strip().lower()
                    src_ds = src_lo.split("hf-rows:", 1)[-1] if src_lo.startswith("hf-rows:") else src_lo
                    if (
                        base_id in blocked_cids
                        or base_id.startswith("hf-dataset:darkknight25/")
                        or "darkknight25/" in src_lo
                        or (src_ds and f"hf-dataset:{src_ds}" in blocked_cids)
                        or (rid and rid in seen_ids)
                    ):
                        dirty = True
                        pruned_total += 1
                        continue
                    if rid:
                        seen_ids.add(rid)
                    msgs = obj.get("messages")
                    if isinstance(msgs, list):
                        for m in msgs:
                            if isinstance(m, dict) and isinstance(m.get("content"), str):
                                cleaned = _ZERO_WIDTH_STRIP_RE.sub("", _CHAT_TEMPLATE_LEAK_RE.sub("", m["content"])).strip()
                                if cleaned != m["content"]:
                                    m["content"] = cleaned
                                    dirty = True
                                    sanitized_total += 1
                    kept.append(json.dumps(obj, ensure_ascii=False))
                if dirty:
                    tmp_p = fpath.with_suffix(".jsonl.hygiene_tmp")
                    tmp_p.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
                    os.replace(tmp_p, fpath)
    return {"pruned": pruned_total, "sanitized": sanitized_total}

STOPWORDS = {
    "dataset", "datasets", "model", "models", "using", "based", "data", "system", "systems",
    "paper", "papers", "benchmark", "benchmarks", "framework", "learning", "large", "language",
    "open", "source", "github", "huggingface", "repository", "description", "abstract", "title",
    "training", "evaluation", "analysis", "study", "method", "methods", "approach", "novel",
    "multi", "agent", "agents", "code", "thai", "security", "cyber", "cybersecurity",
    "with", "from", "that", "this", "into", "over", "under", "toward", "towards", "through",
    "across", "between", "beyond", "about", "after", "before", "without", "within", "during",
    "against", "among", "their", "your", "more", "most", "some", "such", "only", "very",
    "just", "also", "then", "than", "when", "where", "what", "which", "while", "does",
    "have", "been", "being", "were", "will", "would", "could", "should",
}


def _http_json(url, headers=None, timeout=15):
    hdrs = {"User-Agent": cf.USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def run_self_evolution(staging_dir=None, repo_dir=None, harvest_org_siblings=True):
    staging = Path(staging_dir or os.environ.get("DATA_FACTORY_STAGING") or DEFAULT_STAGING).expanduser()
    repo = Path(repo_dir or DEFAULT_REPO).expanduser()
    db_path = staging / "state" / "dedup.sqlite"
    if not db_path.exists():
        return {"ok": False, "reason": "dedup.sqlite not found"}

    hygiene_stats = enforce_sft_hygiene(staging)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cat_counts = {c: 0 for c in cf.CATEGORIES}
    bucket_totals = collections.Counter()
    for cat, bucket, cnt in conn.execute("SELECT category, bucket, COUNT(*) FROM items GROUP BY category, bucket"):
        bucket_totals[bucket] += cnt
        if bucket == "free_commercial" and cat in cat_counts:
            cat_counts[cat] = cnt

    # Rank categories from smallest free_commercial pool -> largest (gap-first priority)
    priority_categories = [cat for cat, _ in sorted(cat_counts.items(), key=lambda kv: kv[1])]

    # Mine prolific free_commercial HF & GitHub owners
    top_hf_orgs = collections.Counter()
    top_gh_orgs = collections.Counter()
    high_score_titles = []
    known_ids = set()

    for cid, cat, title, qscore in conn.execute(
        "SELECT canonical_id, category, title, quality_score FROM items WHERE bucket = 'free_commercial'"
    ):
        known_ids.add(cid.lower())
        if qscore and qscore >= 85:
            high_score_titles.append((cat, title))
            if "/" in title:
                owner = title.split("/", 1)[0].strip()
                if cid.startswith("hf-dataset:"):
                    top_hf_orgs[(cat, owner)] += 1
                elif cid.startswith("github:"):
                    top_gh_orgs[(cat, owner)] += 1
    conn.close()

    # Load existing auto_evolved_queries.json
    evolved_path = repo / "queries" / "auto_evolved_queries.json"
    evolved = {}
    if evolved_path.exists():
        try:
            evolved = json.loads(evolved_path.read_text(encoding="utf-8"))
        except Exception:
            evolved = {}

    # Mine high-signal 2-word technical phrases per category from top-scoring titles
    cat_phrases = collections.defaultdict(collections.Counter)
    for cat, title in high_score_titles:
        clean_t = title.split("/", 1)[-1] if "/" in title else title
        words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", clean_t) if w.lower() not in STOPWORDS]
        for i in range(len(words) - 1):
            bg = f"{words[i]} {words[i + 1]}"
            if len(bg) >= 9:
                cat_phrases[cat][bg] += 1

    new_queries_added = 0
    for cat in cf.CATEGORIES:
        slot = evolved.setdefault(cat, {"arxiv": [], "hf_datasets": [], "github": []})
        existing_hf = {json.dumps(x, sort_keys=True) for x in slot["hf_datasets"]}
        existing_gh = set(slot["github"])

        for phrase, freq in cat_phrases[cat].most_common(6):
            if freq < 2:
                continue
            q_obj = {"search": phrase, "sort": "downloads", "limit": 12}
            ser = json.dumps(q_obj, sort_keys=True)
            if ser not in existing_hf and len(slot["hf_datasets"]) < 40:
                slot["hf_datasets"].append(q_obj)
                existing_hf.add(ser)
                new_queries_added += 1

            gh_q = f'"{phrase}" stars:>25 pushed:>2024-06-01'
            if gh_q not in existing_gh and len(slot["github"]) < 35:
                slot["github"].append(gh_q)
                existing_gh.add(gh_q)
                new_queries_added += 1

    # Add prolific author/org targeted HF queries
    for (cat, owner), cnt in top_hf_orgs.most_common(20):
        if cnt < 2:
            continue
        slot = evolved.setdefault(cat, {"arxiv": [], "hf_datasets": [], "github": []})
        q_obj = {"author": owner, "sort": "downloads", "limit": 20}
        ser = json.dumps(q_obj, sort_keys=True)
        if ser not in {json.dumps(x, sort_keys=True) for x in slot["hf_datasets"]}:
            slot["hf_datasets"].append(q_obj)
            new_queries_added += 1

    evolved_path.parent.mkdir(parents=True, exist_ok=True)
    evolved_path.write_text(json.dumps(evolved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Also mirror to staging state so corpus_factory always sees it
    (staging / "state" / "auto_evolved_queries.json").write_text(
        json.dumps(evolved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Load previous self-evolution state so --no-siblings preserves scouted_hf_orgs
    state_file = staging / "state" / "self_evolution.json"
    prev_state = {}
    if state_file.exists():
        try:
            prev_state = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}
    org_denylist = {"darkknight25", "infinite-dataset-hub", "stindardlogic"}
    scouted_orgs = {
        s for s in (prev_state.get("scouted_hf_orgs") or [])
        if str(s).split(":", 1)[-1].strip().lower() not in org_denylist
    }

    # Optionally scout unseen sibling datasets directly from top permissive HF orgs
    sibling_ingested = 0
    if harvest_org_siblings:
        seed_orgs = [
            ("thai_ocr", "iapp"),
            ("thai_ocr", "DuckerMaster"),
            ("thai_nlp_code", "pythainlp"),
            ("thai_nlp_code", "VISAI-AI"),
            ("thai_nlp_code", "airesearch"),
            ("thai_speech", "typhoon-ai"),
            ("rag_frontier", "vidore"),
            ("rag_frontier", "KaLM-Embedding"),
            ("cyber_yellow", "CIRCL"),
            ("devsecops_coding", "SWE-bench"),
        ]
        for (cat, owner), _ in top_hf_orgs.most_common(25):
            seed_orgs.append((cat, owner))

        candidates = []
        checked_this_turn = 0
        for cat, owner in seed_orgs:
            if owner.lower() in org_denylist:
                continue
            key = f"{cat}:{owner}"
            if key in scouted_orgs:
                continue
            scouted_orgs.add(key)
            checked_this_turn += 1
            candidates.extend(cf.scrape_hf_datasets(cat, {"author": owner}, max_results=20, offset=0, sort_override="downloads"))
            if checked_this_turn >= 4:
                break

        if candidates:
            res = cf.run_scrape_round(staging_dir=staging, offline_candidates=candidates)
            sibling_ingested = res.get("last_round_stats", {}).get("approved_free_commercial", 0)

    # Compute Mega Factory Telemetry across Catalog + Bulk Rows + OCR Images
    harvest_rows = 0
    harvest_by_cat = {}
    hdb = staging / "state" / "harvest_dedup.sqlite"
    if hdb.exists():
        try:
            hc = sqlite3.connect(f"file:{hdb}?mode=ro", uri=True)
            harvest_rows = int(hc.execute("SELECT COUNT(*) FROM rows").fetchone()[0])
            harvest_by_cat = {c: n for c, n in hc.execute("SELECT category, COUNT(*) FROM rows GROUP BY category")}
            hc.close()
        except Exception:
            pass

    synth_ocr_count = 0
    synth_lbl = staging / "ocr_images" / "synthetic_thai_cc0" / "labels.jsonl"
    if synth_lbl.exists():
        with open(synth_lbl, "rb") as f:
            synth_ocr_count = sum(1 for _ in f)

    real_ocr_rows = 0
    real_ocr_dir = staging / "ocr_images" / "real_commercial"
    if real_ocr_dir.exists():
        for lbl_path in real_ocr_dir.glob("*/labels.jsonl"):
            try:
                with open(lbl_path, "rb") as f:
                    real_ocr_rows += sum(1 for _ in f)
            except Exception:
                pass
    if real_ocr_rows == 0:
        ocr_st_path = staging / "state" / "ocr_harvest_state.json"
        if ocr_st_path.exists():
            try:
                ost = json.loads(ocr_st_path.read_text(encoding="utf-8"))
                real_ocr_rows = sum(int(v.get("total_rows", 0)) for v in ost.values() if isinstance(v, dict))
            except Exception:
                pass

    mega = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "catalog_unique_indexed": sum(bucket_totals.values()),
        "catalog_free_commercial": bucket_totals.get("free_commercial", 0),
        "catalog_free_sharealike": bucket_totals.get("free_sharealike", 0),
        "catalog_to_buy": bucket_totals.get("to_buy_or_restricted", 0),
        "bulk_harvested_dataset_rows": harvest_rows,
        "bulk_rows_by_category": harvest_by_cat,
        "thai_ocr_real_labeled_images": real_ocr_rows,
        "thai_ocr_synthetic_cc0_images": synth_ocr_count,
        "total_thai_ocr_samples": real_ocr_rows + synth_ocr_count,
        "priority_gap_categories": priority_categories[:4],
        "auto_evolved_queries_added": new_queries_added,
        "org_sibling_approved_added": sibling_ingested,
        "scouted_hf_orgs": sorted(scouted_orgs),
    }

    (staging / "state" / "self_evolution.json").write_text(json.dumps(mega, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cat_dir = repo / "catalog"
    cat_dir.mkdir(parents=True, exist_ok=True)
    (cat_dir / "MEGA_STATS.json").write_text(json.dumps(mega, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_lines = [
        "# Data Factory — Autonomous Self-Evolution & Mega Volume Telemetry",
        "",
        f"- **Updated**: `{mega['updated_at']}`",
        f"- **Catalog Indexed Items**: `{mega['catalog_unique_indexed']:,}` (`{mega['catalog_free_commercial']:,}` Free Commercial | `{mega['catalog_free_sharealike']:,}` ShareAlike)",
        f"- **Full Dataset Rows Harvested**: `{mega['bulk_harvested_dataset_rows']:,}` clean, deduplicated rows",
        f"- **Thai OCR & Handwriting Corpus**: `{mega['total_thai_ocr_samples']:,}` total image-text samples (`{mega['thai_ocr_real_labeled_images']:,}` real handwritten/document rows + `{mega['thai_ocr_synthetic_cc0_images']:,}` CC0 CoreText synthetic Thai handwriting/receipts/forms/tables)",
        f"- **Current Priority Gap Categories**: `{', '.join(mega['priority_gap_categories'])}`",
        f"- **Auto-Evolved Queries Added This Cycle**: `{new_queries_added}`",
        "",
        "## Category Breakdown (Catalog Free Commercial vs Bulk Harvested Rows)",
        "",
        "| Category | Catalog Free Commercial | Bulk Dataset Rows |",
        "|---|---:|---:|",
    ]
    for cat in cf.CATEGORIES:
        md_lines.append(f"| `{cat}` | {cat_counts.get(cat, 0):,} | {harvest_by_cat.get(cat, 0):,} |")
    (cat_dir / "SELF_EVOLUTION.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return mega


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Run Data Factory self-evolution & mega telemetry.")
    ap.add_argument("--staging-dir")
    ap.add_argument("--repo-dir")
    ap.add_argument("--no-siblings", action="store_true")
    args = ap.parse_args()
    res = run_self_evolution(args.staging_dir, args.repo_dir, harvest_org_siblings=not args.no_siblings)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
