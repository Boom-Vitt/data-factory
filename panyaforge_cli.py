#!/usr/bin/env python3
"""PanyaForge (ปัญญาฟอร์จ · โรงงานปัญญา) official Python CLI wrapper.

Invokes the compiled Rust `panyaforge` binary directly (for scripts, crontabs,
and stdio MCP configs) with zero overhead and zero stdout pollution, while
`factory.py` remains the upstream NoseKnows Python CLI.

Environment variables preserved automatically:
  DATA_FACTORY_HOME, DATA_FACTORY_NO_OPEN, DATA_FACTORY_TOKEN,
  PANYAFORGE_HOME, PANYAFORGE_NO_OPEN, PANYAFORGE_TOKEN,
  PANYAFORGE_ALLOW_REMOTE_BIND, PANYAFORGE_ALLOW_REMOTE_PROXY,
  PANYAFORGE_ALLOW_REMOTE_EMBEDDINGS,
  NOSEKNOWS_HOME, NOSEKNOWS_TOKEN, HF_TOKEN

Discovery & build controls:
  PANYAFORGE_BIN           Explicit path to a `panyaforge` executable
  PANYAFORGE_NO_AUTOBUILD  Set to 1 to disable automatic `cargo build --release`
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NoReturn, Optional, Sequence

REPO_DIR = Path(__file__).resolve().parent
EXE_SUFFIX = ".exe" if os.name == "nt" else ""
PRESERVED_ENV_VARS = (
    "DATA_FACTORY_HOME",
    "DATA_FACTORY_NO_OPEN",
    "DATA_FACTORY_TOKEN",
    "PANYAFORGE_HOME",
    "PANYAFORGE_NO_OPEN",
    "PANYAFORGE_TOKEN",
    "PANYAFORGE_ALLOW_REMOTE_BIND",
    "PANYAFORGE_ALLOW_REMOTE_PROXY",
    "PANYAFORGE_ALLOW_REMOTE_EMBEDDINGS",
    "NOSEKNOWS_HOME",
    "NOSEKNOWS_TOKEN",
    "HF_TOKEN",
)


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _autobuild_disabled() -> bool:
    return os.environ.get("PANYAFORGE_NO_AUTOBUILD", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def find_panyaforge_bin(repo_dir: Optional[Path] = None) -> Optional[str]:
    """Locate the compiled `panyaforge` binary in priority order."""
    repo = repo_dir or REPO_DIR

    env_bin = os.environ.get("PANYAFORGE_BIN", "").strip()
    if env_bin:
        candidate = Path(os.path.expanduser(env_bin))
        if _is_executable(candidate):
            return str(candidate)
        if os.sep not in env_bin and (os.altsep is None or os.altsep not in env_bin):
            resolved = shutil.which(env_bin)
            if resolved:
                return resolved
        _eprint(
            f"[panyaforge] PANYAFORGE_BIN={env_bin!r} does not point to an executable binary.\n"
            f"[panyaforge] ตัวแปร PANYAFORGE_BIN={env_bin!r} ไม่ชี้ไปยังไบนารีที่รันได้"
        )
        raise SystemExit(1)

    candidates: list[tuple[int, int, str]] = []
    for priority, profile in enumerate(("release", "debug")):
        candidate = repo / "target" / profile / f"panyaforge{EXE_SUFFIX}"
        if _is_executable(candidate):
            try:
                mtime_ns = candidate.stat().st_mtime_ns
            except OSError:
                mtime_ns = 0
            # Prefer the newer build; tie-break in favor of `release`.
            candidates.append((mtime_ns, -priority, str(candidate)))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][2]

    return shutil.which("panyaforge")


def _rust_bin_dirs() -> list[Path]:
    """Return candidate Rust toolchain bin directories in priority order."""
    home = Path.home()
    dirs: list[Path] = []

    cargo_home = os.environ.get("CARGO_HOME", "").strip()
    if cargo_home:
        dirs.append(Path(os.path.expanduser(cargo_home)) / "bin")
    dirs.append(home / ".cargo" / "bin")

    rustup_roots: list[Path] = []
    rustup_home = os.environ.get("RUSTUP_HOME", "").strip()
    if rustup_home:
        rustup_roots.append(Path(os.path.expanduser(rustup_home)))
    rustup_roots.append(home / ".rustup")

    seen_roots: set[str] = set()
    for root in rustup_roots:
        root_key = os.path.normpath(str(root))
        if root_key in seen_roots:
            continue
        seen_roots.add(root_key)
        toolchains_dir = root / "toolchains"
        if not toolchains_dir.is_dir():
            continue
        try:
            entries = list(toolchains_dir.iterdir())
        except OSError:
            continue
        toolchain_bins = sorted(
            (p / "bin" for p in entries if p.is_dir() and (p / "bin").is_dir()),
            key=lambda p: (not p.parent.name.startswith("stable"), p.parent.name),
        )
        dirs.extend(toolchain_bins)

    unique: list[Path] = []
    seen_dirs: set[str] = set()
    for d in dirs:
        key = os.path.normpath(str(d))
        if key not in seen_dirs:
            seen_dirs.add(key)
            unique.append(d)
    return unique


def _autobuild_env() -> dict[str, str]:
    """Return subprocess env with Rust toolchain bin dirs ensured on PATH."""
    env = os.environ.copy()
    existing = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    seen = {os.path.normpath(p) for p in existing}
    for bin_dir in _rust_bin_dirs():
        entry = str(bin_dir)
        key = os.path.normpath(entry)
        if key not in seen:
            existing.append(entry)
            seen.add(key)
    env["PATH"] = os.pathsep.join(existing)
    return env


def find_cargo() -> Optional[str]:
    """Locate `cargo` on PATH, in ~/.cargo/bin, or in ~/.rustup/toolchains/*/bin."""
    in_path = shutil.which("cargo")
    if in_path:
        return in_path
    for bin_dir in _rust_bin_dirs():
        candidate = bin_dir / f"cargo{EXE_SUFFIX}"
        if _is_executable(candidate):
            return str(candidate)
    return None


def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _die_missing_binary(reason_en: str, reason_th: str, repo: Path) -> NoReturn:
    _eprint(
        f"[panyaforge] {reason_en}\n"
        f"[panyaforge] {reason_th}\n"
        "\n"
        "To install Rust & build PanyaForge / วิธีติดตั้ง Rust และคอมไพล์ PanyaForge:\n"
        "  1. Install Rust (rustup): https://rustup.rs\n"
        "     curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh\n"
        f"  2. Build release binary / คอมไพล์ไบนารี:\n"
        f"     cd {repo} && cargo build --release\n"
        "  3. Or point PANYAFORGE_BIN to an existing binary / หรือตั้งค่า PANYAFORGE_BIN ชี้ไปยังไฟล์ไบนารี"
    )
    raise SystemExit(1)


def autobuild_panyaforge(repo_dir: Optional[Path] = None) -> str:
    """Build `panyaforge` via `cargo build --release`, keeping stdout clean."""
    repo = repo_dir or REPO_DIR
    if not (repo / "Cargo.toml").is_file():
        _die_missing_binary(
            f"Compiled `panyaforge` binary not found and Cargo.toml is missing in {repo}.",
            f"ไม่พบไบนารี `panyaforge` และไม่พบ Cargo.toml ใน {repo}",
            repo,
        )

    cargo = find_cargo()
    if not cargo:
        _die_missing_binary(
            "Compiled `panyaforge` binary not found and `cargo` is not installed.",
            "ไม่พบไบนารี `panyaforge` และยังไม่ได้ติดตั้ง `cargo` (Rust toolchain)",
            repo,
        )

    _eprint(
        "[panyaforge] Binary not found; running `cargo build --release`... "
        "(ไม่พบไบนารี กำลังคอมไพล์ `panyaforge` แบบ release...)"
    )
    # Redirect cargo stdout->stderr and detach stdin so `panyaforge_cli.py mcp` JSON-RPC stdio stays pure.
    result = subprocess.run(
        [cargo, "build", "--release"],
        cwd=str(repo),
        env=_autobuild_env(),
        stdin=subprocess.DEVNULL,
        stdout=sys.stderr,
        stderr=sys.stderr,
    )
    if result.returncode != 0:
        _eprint(
            f"[panyaforge] `cargo build --release` failed with exit code {result.returncode}.\n"
            f"[panyaforge] การคอมไพล์ `cargo build --release` ล้มเหลว (exit code {result.returncode})"
        )
        raise SystemExit(result.returncode)

    built = repo / "target" / "release" / f"panyaforge{EXE_SUFFIX}"
    if not _is_executable(built):
        _die_missing_binary(
            f"`cargo build --release` succeeded but {built} was not produced.",
            f"คอมไพล์สำเร็จแต่ไม่พบไฟล์ไบนารีที่ {built}",
            repo,
        )
    return str(built)


def exec_panyaforge(bin_path: str, args: Sequence[str]) -> NoReturn:
    """Hand off execution to `panyaforge` while preserving env, stdio, and exit code.

    Because argv[0] is the compiled `panyaforge` path, subcommands like
    `panyaforge_cli.py install ...` (with or without `--tag`) register the compiled
    `panyaforge` binary directly without relying on the Python wrapper.
    """
    cmd = [bin_path, *args]
    sys.stdout.flush()
    sys.stderr.flush()

    if os.name != "nt":
        os.execv(bin_path, cmd)

    try:
        completed = subprocess.run(cmd)
    except KeyboardInterrupt:
        raise SystemExit(130)
    raise SystemExit(completed.returncode)


def main(argv: Optional[Sequence[str]] = None) -> NoReturn:
    try:
        args = list(sys.argv[1:] if argv is None else argv)
        bin_path = find_panyaforge_bin()
        if not bin_path:
            if _autobuild_disabled():
                _die_missing_binary(
                    "Compiled `panyaforge` binary not found and PANYAFORGE_NO_AUTOBUILD=1 is set.",
                    "ไม่พบไบนารี `panyaforge` และมีการตั้งค่า PANYAFORGE_NO_AUTOBUILD=1 ปิดการคอมไพล์อัตโนมัติ",
                    REPO_DIR,
                )
            bin_path = autobuild_panyaforge(REPO_DIR)

        exec_panyaforge(bin_path, args)
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
