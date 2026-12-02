#!/usr/bin/env python3
r"""Non-stop 24/7 Autonomous Data Factory Continuous Runner.

Continuously loops:
  1. Real Thai OCR & Handwriting Parquet/image harvesting
  2. CoreText CC0 Synthetic Thai Handwriting, Receipt, Form & Table generation
  3. Bulk dataset row streaming (HF datasets + CISA KEV + MITRE ATT&CK + GitHub Advisories)
  4. Autonomous query self-evolution & gap-priority catalog scraping
  5. Userspace SMB3 incremental upload to UGREEN NAS (\\169.254.12.20\models\data-factory)
  6. Periodic safe GitHub catalog & telemetry sync (Boom-Vitt/data-factory)

Continues running locally with zero LLM token consumption even while AI agents wait
for 5-hour quota resets.
"""
import fcntl
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import bulk_harvester
import corpus_factory as cf
import nas_smb_turbo
import self_improver
import thai_ocr_forge

DEFAULT_STAGING = Path.home() / "OpenBot" / "Shared" / "data-factory-nas"
DEFAULT_MIRROR = Path.home() / "OpenBot" / "Shared" / "data-factory-council"


def _log(msg, log_path=None):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _safe_git_catalog_push(staging, repo_dir, log_path=None):
    try:
        # Check if another agent has dirty code edits outside catalog/ and queries/
        st = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo_dir), capture_output=True, text=True, timeout=15)
        dirty_other = [
            ln for ln in st.stdout.splitlines()
            if ln.strip() and not any(p in ln for p in ("catalog/", "queries/auto_evolved_queries.json"))
        ]
        if dirty_other:
            _log(f"Skipping git push while teammate edits active: {dirty_other[:2]}", log_path)
            return False

        subprocess.run(["git", "pull", "--rebase", "--autostash", "origin", "main"], cwd=str(repo_dir), capture_output=True, text=True, timeout=30)
        cf.export_repo_catalog(staging, repo_dir=repo_dir)
        self_improver.run_self_evolution(staging, repo_dir=repo_dir, harvest_org_siblings=False)

        subprocess.run(["git", "add", "catalog/", "queries/auto_evolved_queries.json"], cwd=str(repo_dir), check=False, timeout=15)
        diff_chk = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(repo_dir), timeout=10)
        if diff_chk.returncode == 0:
            return True

        mega_file = Path(repo_dir) / "catalog" / "MEGA_STATS.json"
        mega = json.loads(mega_file.read_text(encoding="utf-8")) if mega_file.exists() else {}
        msg = (
            f"Autonomous Data Factory mega-cycle sync: "
            f"{mega.get('catalog_unique_indexed', 0)} catalog, "
            f"{mega.get('bulk_harvested_dataset_rows', 0)} rows, "
            f"{mega.get('total_thai_ocr_samples', 0)} Thai OCR samples\n\n"
            f"Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>"
        )
        subprocess.run(["git", "commit", "-m", msg], cwd=str(repo_dir), capture_output=True, text=True, timeout=20)
        pr = subprocess.run(["git", "push", "origin", "main"], cwd=str(repo_dir), capture_output=True, text=True, timeout=45)
        if pr.returncode == 0:
            _log("GitHub Boom-Vitt/data-factory catalog & mega stats pushed.", log_path)
            return True
        _log(f"Git push non-zero: {pr.stderr.strip()[:200]}", log_path)
    except Exception as e:
        _log(f"Git sync warning: {e}", log_path)
    return False


def run_one_mega_cycle(staging_dir=None, repo_dir=None, synth_ocr_count=350, rows_per_dataset=300, do_git_push=True, log_path=None):
    staging = Path(staging_dir or DEFAULT_STAGING).expanduser()
    repo = Path(repo_dir or REPO_DIR).expanduser()
    staging.mkdir(parents=True, exist_ok=True)

    for _mod in (cf, bulk_harvester, thai_ocr_forge, self_improver, nas_smb_turbo):
        try:
            importlib.reload(_mod)
        except Exception as _re_err:
            _log(f"Module reload warning ({getattr(_mod, '__name__', _mod)}): {_re_err}", log_path)

    _log("=== Starting Mega Cycle ===", log_path)

    # 1. Real Thai OCR & Handwriting Datasets
    ocr_real = {}
    try:
        ocr_real = thai_ocr_forge.harvest_real_thai_ocr(staging)
        _log(
            f"Real Thai OCR: +{ocr_real.get('new_parquet_shards', 0)} shards, "
            f"+{ocr_real.get('new_image_files', 0)} images, +{ocr_real.get('new_labeled_rows', 0)} labels",
            log_path,
        )
    except Exception as e:
        _log(f"Real Thai OCR error: {e}", log_path)

    # 2. Synthetic CoreText Thai Handwriting, Receipts, Forms & Tables
    ocr_synth = {}
    try:
        ocr_synth = thai_ocr_forge.generate_synthetic_thai_ocr(staging, count=synth_ocr_count)
        _log(f"Synthetic Thai OCR (CC0 CoreText): +{ocr_synth.get('generated_images', 0)} images & Parquet shard", log_path)
    except Exception as e:
        _log(f"Synthetic Thai OCR error: {e}", log_path)

    # 3. Bulk Dataset Row & Threat-Intel Corpus Harvest
    bulk_res = {}
    try:
        bulk_res = bulk_harvester.run_bulk_harvest(staging, rows_per_dataset=rows_per_dataset, max_hf_datasets=12, ghsa_pages=3)
        _log(
            f"Bulk Harvester: +{bulk_res.get('new_rows_this_run', 0)} rows "
            f"(total rows={bulk_res.get('total_unique_harvested_rows', 0)})",
            log_path,
        )
    except Exception as e:
        _log(f"Bulk Harvester error: {e}", log_path)

    # 4. Self-Evolution & Gap-First Priority Catalog Scrape
    evo_res = {}
    scrape_res = {}
    try:
        evo_res = self_improver.run_self_evolution(staging, repo_dir=repo, harvest_org_siblings=True)
        gap_cats = evo_res.get("priority_gap_categories", [])[:3]
        if gap_cats:
            scrape_res = cf.run_scrape_round(staging_dir=staging, categories=gap_cats, max_per_query=10, mirror_dir=DEFAULT_MIRROR)
            st = scrape_res.get("last_round_stats", {})
            _log(
                f"Gap Scrape ({','.join(gap_cats)}): +{st.get('approved_free_commercial', 0)} free, "
                f"+{st.get('approved_sharealike', 0)} SA (total catalog={scrape_res.get('total_unique_indexed', 0)})",
                log_path,
            )
        evo_res = self_improver.run_self_evolution(staging, repo_dir=repo, harvest_org_siblings=False)
    except Exception as e:
        _log(f"Self-evolution/scrape error: {e}", log_path)

    # 5. Userspace SMB3 NAS Upload
    nas_res = {}
    try:
        nas_res = nas_smb_turbo.sync_to_nas_smb3(staging, offload_over_gb=30.0)
        _log(nas_res.get("message", "NAS sync completed"), log_path)
    except Exception as e:
        _log(f"NAS SMB3 sync error: {e}", log_path)

    # 6. GitHub Catalog & Telemetry Sync
    if do_git_push:
        _safe_git_catalog_push(staging, repo, log_path=log_path)

    return {
        "real_thai_ocr": ocr_real,
        "synthetic_thai_ocr": ocr_synth,
        "bulk_harvest": bulk_res,
        "self_evolution": evo_res,
        "nas_sync": nas_res,
    }


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Continuous 24/7 Data Factory runner.")
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING))
    ap.add_argument("--repo-dir", default=str(REPO_DIR))
    ap.add_argument("--interval-sec", type=int, default=420, help="Seconds between cycles in daemon mode")
    ap.add_argument("--synth-count", type=int, default=350)
    ap.add_argument("--rows-per-dataset", type=int, default=300)
    ap.add_argument("--once", action="store_true", help="Run one mega-cycle and exit")
    args = ap.parse_args()

    staging = Path(args.staging_dir).expanduser()
    staging.mkdir(parents=True, exist_ok=True)
    log_path = staging / "state" / "continuous_runner.log"

    if args.once:
        res = run_one_mega_cycle(
            staging_dir=staging,
            repo_dir=args.repo_dir,
            synth_ocr_count=args.synth_count,
            rows_per_dataset=args.rows_per_dataset,
            do_git_push=False,
            log_path=log_path,
        )
        print(json.dumps(res, ensure_ascii=False))
        return

    lock_file = staging / "state" / "continuous_runner.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_file, "w", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another continuous_runner instance is already active; exiting cleanly.")
        return
    fh.write(f"{os.getpid()}\n")
    fh.flush()

    cycle_num = 0
    while True:
        cycle_num += 1
        do_git = (cycle_num % 3 == 1)
        try:
            run_one_mega_cycle(
                staging_dir=staging,
                repo_dir=args.repo_dir,
                synth_ocr_count=args.synth_count,
                rows_per_dataset=args.rows_per_dataset,
                do_git_push=do_git,
                log_path=log_path,
            )
        except Exception:
            _log("Cycle exception:\n" + traceback.format_exc(), log_path)
        time.sleep(max(60, int(args.interval_sec)))


if __name__ == "__main__":
    main()
