#!/usr/bin/env python3
"""High-throughput incremental Userspace SMB3 uploader & verifier for UGREEN NAS.

Bypasses macOS kernel smbfs mount locks by speaking SMB3 directly over TCP/445
via `smbprotocol` (`smbclient`) inside `.df-venv`, tracking immutable synced shards
in `state/nas_synced_manifest.json` so syncing tens of thousands of OCR images,
Parquet shards, and JSONL corpora stays fast and atomic.
"""
import fcntl
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_STAGING = Path.home() / "OpenBot" / "Shared" / "data-factory-nas"
VENV_PY = Path.home() / "OpenBot" / "Shared" / ".df-venv" / "bin" / "python"
MOUNT_SH = Path.home() / "opt" / "nas" / "mount-models.sh"

IMMUTABLE_EXTS = {".parquet", ".png", ".jpg", ".jpeg", ".webp", ".tar", ".gz", ".wav", ".flac", ".opus"}


def _ensure_venv_python():
    if "smbclient" in sys.modules:
        return True
    try:
        import smbclient  # noqa: F401
        return True
    except ImportError:
        return False


def _load_nas_credentials(mount_sh=None):
    u = os.environ.get("SMB_USER")
    pw = os.environ.get("SMB_PASS") or os.environ.get("SMB_PASSWORD")
    if u and pw:
        return u, pw
    p = Path(mount_sh or MOUNT_SH)
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"//([^:]+):([^@]+)@", txt)
        if m:
            return urllib.parse.unquote(m.group(1)), urllib.parse.unquote(m.group(2))
    raise RuntimeError("NAS SMB credentials not found in environment or ~/opt/nas/mount-models.sh")


def sync_to_nas_smb3(
    staging_dir=None,
    nas_host="169.254.12.20",
    share="models",
    subdir="data-factory",
    offload_over_gb=60.0,
    timeout_sec=600,
    allow_shrink=False,
):
    """Incrementally upload new/changed files from staging_dir to \\\\nas_host\\share\\subdir."""
    staging = Path(staging_dir or os.environ.get("DATA_FACTORY_STAGING") or DEFAULT_STAGING).expanduser()
    if not staging.exists():
        return {"ok": True, "copied": 0, "bytes_copied": 0, "message": f"No staging dir at {staging}"}

    if not _ensure_venv_python():
        if not VENV_PY.exists():
            return {"ok": False, "copied": 0, "bytes_copied": 0, "message": f"Missing venv at {VENV_PY}"}
        cmd = [
            str(VENV_PY),
            str(Path(__file__).resolve()),
            "sync",
            "--staging-dir", str(staging),
            "--nas-host", nas_host,
            "--share", share,
            "--subdir", subdir,
            "--offload-over-gb", str(offload_over_gb),
            "--json",
        ]
        if allow_shrink:
            cmd.append("--allow-shrink")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        if r.returncode == 0 and r.stdout.strip():
            try:
                return json.loads(r.stdout.strip().splitlines()[-1])
            except ValueError:
                pass
        return {"ok": False, "copied": 0, "bytes_copied": 0, "message": (r.stderr or r.stdout or "SMB3 subprocess failed").strip()[:400]}

    import smbclient

    lock_path = staging / "state" / "nas_sync.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = open(lock_path, "w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        return _sync_to_nas_smb3_locked(staging, nas_host, share, subdir, offload_over_gb, smbclient, allow_shrink=allow_shrink)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


def _sync_to_nas_smb3_locked(staging, nas_host, share, subdir, offload_over_gb, smbclient, allow_shrink=False):
    u, pw = _load_nas_credentials()
    smbclient.register_session(nas_host, username=u, password=pw, connection_timeout=45)
    base = f"\\\\{nas_host}\\{share}\\{subdir}"
    smbclient.makedirs(base, exist_ok=True, connection_timeout=45)
    for stale_rel in ("state\\scrape.lock", "state\\continuous_runner.lock", "state\\.smb_sync.lock", "state\\nas_sync.lock", "index.sqlite", "state\\catalog.sqlite"):
        try:
            smbclient.remove(f"{base}\\{stale_rel}")
        except OSError:
            pass

    manifest_path = staging / "state" / "nas_synced_manifest.json"
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    made_dirs = {base}
    copied = 0
    bytes_copied = 0
    total_local_bytes = 0
    offload_candidates = []

    all_files = [p for p in staging.rglob("*") if p.is_file()]
    for src in all_files:
        if ".hf_row_cache" in src.parts or ".hf_ocr_cache" in src.parts:
            continue
        if src.name in ("scrape.lock", "harvest.lock", "ocr.lock", "nas_sync.lock", "continuous_runner.lock", "nas_synced_manifest.json"):
            continue
        if src.suffix in (".tmp", ".part", ".lock") or "-journal" in src.name or "-wal" in src.name or "-shm" in src.name:
            continue
        try:
            lstat = src.stat()
        except OSError:
            continue
        total_local_bytes += lstat.st_size
        rel_posix = src.relative_to(staging).as_posix()
        ext = src.suffix.lower()

        # Fast O(1) skip for immutable binary files already verified on NAS
        prev = manifest.get(rel_posix)
        if prev and ext in IMMUTABLE_EXTS and prev[0] == lstat.st_size and prev[1] == lstat.st_mtime_ns:
            if ext in (".parquet", ".tar") and lstat.st_size >= 5 * 1024 * 1024:
                offload_candidates.append((lstat.st_mtime, lstat.st_size, src))
            continue
        if prev and ext not in (".json", ".md", ".sqlite", ".jsonl", ".csv") and prev[0] == lstat.st_size and prev[1] == lstat.st_mtime_ns:
            if ext in (".parquet", ".tar") and lstat.st_size >= 5 * 1024 * 1024 and not rel_posix.startswith("ocr_images/real_commercial/"):
                offload_candidates.append((lstat.st_mtime, lstat.st_size, src))
            continue
        if prev and ext in (".jsonl", ".csv") and prev[0] == lstat.st_size and prev[1] == lstat.st_mtime_ns:
            continue

        rel_win = rel_posix.replace("/", "\\")
        dst = f"{base}\\{rel_win}"
        parent = dst.rsplit("\\", 1)[0]
        if parent not in made_dirs:
            smbclient.makedirs(parent, exist_ok=True, connection_timeout=45)
            made_dirs.add(parent)

        # If not in local manifest yet, check remote size once for immutable shards
        if ext in IMMUTABLE_EXTS and not prev:
            try:
                rst = smbclient.stat(dst, connection_timeout=30)
                if rst.st_size == lstat.st_size:
                    manifest[rel_posix] = [lstat.st_size, lstat.st_mtime_ns]
                    continue
            except OSError:
                pass

        read_path = src
        tmp_snap = None
        expected_size = lstat.st_size
        if ext == ".sqlite":
            fd, tpath = tempfile.mkstemp(suffix=".sqlite")
            os.close(fd)
            tmp_snap = Path(tpath)
            sconn = sqlite3.connect(str(src), timeout=60.0)
            sconn.execute("PRAGMA busy_timeout=60000")
            dconn = sqlite3.connect(str(tmp_snap))
            sconn.backup(dconn)
            dconn.close()
            sconn.close()
            read_path = tmp_snap
            expected_size = tmp_snap.stat().st_size

        if ext in (".sqlite", ".jsonl"):
            try:
                rst = smbclient.stat(dst, connection_timeout=30)
                if expected_size == 0 and rst.st_size > 0:
                    if tmp_snap is not None:
                        tmp_snap.unlink(missing_ok=True)
                    continue
                if not allow_shrink and rst.st_size > expected_size:
                    if tmp_snap is not None:
                        tmp_snap.unlink(missing_ok=True)
                    continue
            except OSError:
                pass

        try:
            tmp_dst = f"{dst}.part.{os.getpid()}"
            with open(read_path, "rb") as rf, smbclient.open_file(tmp_dst, mode="wb", connection_timeout=45) as wf:
                while True:
                    chunk = rf.read(1024 * 1024)
                    if not chunk:
                        break
                    wf.write(chunk)
            try:
                smbclient.replace(tmp_dst, dst, connection_timeout=30)
            except Exception:
                try:
                    smbclient.remove(dst, connection_timeout=20)
                except OSError:
                    pass
                smbclient.rename(tmp_dst, dst, connection_timeout=30)

            rst = smbclient.stat(dst, connection_timeout=30)
            if rst.st_size == expected_size or ext == ".sqlite":
                manifest[rel_posix] = [lstat.st_size, lstat.st_mtime_ns]
                copied += 1
                bytes_copied += expected_size
                if ext in (".parquet", ".tar") and lstat.st_size >= 5 * 1024 * 1024 and not rel_posix.startswith("ocr_images/real_commercial/"):
                    offload_candidates.append((lstat.st_mtime, lstat.st_size, src))
        finally:
            if tmp_snap is not None:
                tmp_snap.unlink(missing_ok=True)

    # Optional SSD cap protection: offload oldest verified heavy binary shards if staging exceeds threshold
    offloaded = 0
    limit_bytes = int(float(offload_over_gb) * (1024 ** 3))
    if limit_bytes > 0 and total_local_bytes > limit_bytes and offload_candidates:
        offload_candidates.sort(key=lambda x: x[0])
        for _, sz, src in offload_candidates:
            if total_local_bytes <= int(limit_bytes * 0.85):
                break
            rel_win = src.relative_to(staging).as_posix().replace("/", "\\")
            dst = f"{base}\\{rel_win}"
            try:
                rst = smbclient.stat(dst, connection_timeout=20)
                if rst.st_size == sz:
                    src.unlink(missing_ok=True)
                    total_local_bytes -= sz
                    offloaded += 1
            except OSError:
                continue

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_tmp = manifest_path.with_suffix(f".json.tmp.{os.getpid()}")
    manifest_tmp.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)

    return {
        "ok": True,
        "copied": copied,
        "bytes_copied": bytes_copied,
        "mb_copied": round(bytes_copied / 1048576.0, 2),
        "offloaded_shards": offloaded,
        "target": base,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "message": f"Synced {copied} file(s) ({bytes_copied / 1048576.0:.2f} MB) -> {base} via Userspace SMB3",
    }


def inspect_nas_smb3(nas_host="169.254.12.20", share="models", subdir="data-factory"):
    """Walk \\\\nas_host\\share\\subdir via Userspace SMB3 and return exact file/size breakdown."""
    if not _ensure_venv_python():
        cmd = [str(VENV_PY), str(Path(__file__).resolve()), "inspect", "--nas-host", nas_host, "--share", share, "--subdir", subdir]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        return json.loads(r.stdout.strip().splitlines()[-1])

    import smbclient

    u, pw = _load_nas_credentials()
    smbclient.register_session(nas_host, username=u, password=pw, connection_timeout=45)
    base = f"\\\\{nas_host}\\{share}\\{subdir}"
    summary = {"target": base, "total_files": 0, "total_bytes": 0, "by_top_dir": {}}

    def _walk(path, top_key=None):
        try:
            entries = list(smbclient.scandir(path, connection_timeout=45))
        except OSError:
            return
        for entry in entries:
            key = top_key or entry.name
            if entry.is_dir():
                _walk(entry.path, key)
            else:
                sz = entry.stat().st_size
                summary["total_files"] += 1
                summary["total_bytes"] += sz
                slot = summary["by_top_dir"].setdefault(key, {"files": 0, "bytes": 0})
                slot["files"] += 1
                slot["bytes"] += sz

    _walk(base, None)
    summary["total_mb"] = round(summary["total_bytes"] / 1048576.0, 2)
    for v in summary["by_top_dir"].values():
        v["mb"] = round(v["bytes"] / 1048576.0, 2)
    return summary


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Incremental Userspace SMB3 NAS sync & inspector.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("sync")
    s1.add_argument("--staging-dir")
    s1.add_argument("--nas-host", default="169.254.12.20")
    s1.add_argument("--share", default="models")
    s1.add_argument("--subdir", default="data-factory")
    s1.add_argument("--offload-over-gb", type=float, default=60.0)
    s1.add_argument("--allow-shrink", action="store_true")
    s1.add_argument("--json", action="store_true")

    s2 = sub.add_parser("inspect")
    s2.add_argument("--nas-host", default="169.254.12.20")
    s2.add_argument("--share", default="models")
    s2.add_argument("--subdir", default="data-factory")

    args = ap.parse_args()
    if args.cmd == "sync":
        res = sync_to_nas_smb3(
            staging_dir=args.staging_dir,
            nas_host=args.nas_host,
            share=args.share,
            subdir=args.subdir,
            offload_over_gb=args.offload_over_gb,
            allow_shrink=args.allow_shrink,
        )
        print(json.dumps(res, ensure_ascii=False) if args.json else res["message"])
        if not res.get("ok"):
            sys.exit(1)
    elif args.cmd == "inspect":
        print(json.dumps(inspect_nas_smb3(args.nas_host, args.share, args.subdir), ensure_ascii=False))


if __name__ == "__main__":
    main()
