#!/usr/bin/env python3
"""PanyaForge (ปัญญาฟอร์จ · โรงงานปัญญา) official Python CLI wrapper.

Invokes the compiled Rust `panyaforge` binary directly (for scripts, crontabs,
and stdio MCP configs) with zero overhead and zero stdout pollution, while
`factory.py` remains the upstream NoseKnows Python CLI.

Round 3 + Round 4 Beyond-Paper Rust commands (forwarded directly to `panyaforge`):
  brain:  workflows, gaps, sync-bundle, watch, blackboard, consolidate, skills
  rag:    agentic, rerank, raptor, budget-pack, verify, prospective
  graph:  code-impact, why, decisions, time-travel, contradictions, hippo-build, hippo-query, predict-links, plasticity
  bridge: feedback, flywheel, benchmark

Environment variables preserved automatically:
  DATA_FACTORY_DIR, DATA_FACTORY_HOME, DATA_FACTORY_NO_OPEN, DATA_FACTORY_TOKEN,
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
    "DATA_FACTORY_DIR",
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

# Round 3 + Round 4 Beyond-Paper Rust subcommands (group, subcommand) -> description.
BEYOND_PAPER_COMMANDS: dict[tuple[str, str], str] = {
    ("brain", "workflows"): "Mine recurring developer command workflows & error-to-fix playbooks",
    ("brain", "gaps"): "Detect actionable cross-session knowledge gaps & undocumented hotspots",
    ("brain", "sync-bundle"): "Export, verify, or CRDT-merge signed portable Second Brain sync bundles",
    ("brain", "watch"): "Watch vault/repo folders and incrementally sync RAG & Knowledge Graph",
    ("brain", "blackboard"): "Multi-agent shared working memory blackboard (list, post, resolve, prune)",
    ("brain", "consolidate"): "Run sleep-time active memory consolidation & Ebbinghaus retention audit",
    ("brain", "skills"): "Inspect or manage mined procedural skill playbooks from recurring workflows",
    ("rag", "agentic"): "Multi-step agentic query decomposition, PRF multi-hop retrieval & MaxSim rerank",
    ("rag", "rerank"): "Query Hybrid RAG with ColBERT-style late-interaction MaxSim + proximity reranking",
    ("rag", "raptor"): "Build or query the hierarchical RAPTOR multi-resolution summary pyramid",
    ("rag", "budget-pack"): "Pack multi-stratum Second Brain context optimally within a target token budget",
    ("rag", "verify"): "Deterministically verify claims, inline [n] citations, and standing-rule guardrails",
    ("rag", "prospective"): "Predict anticipatory next-hop context via Wave-2 Inhibitory PPR, CA3 bridges, ADRs, workflows & code blast-radius",
    ("graph", "code-impact"): "Build or query the multi-language Code Dependency & Blast-Radius Impact Graph",
    ("graph", "why"): "Reconstruct causal decision lineage ('Why was X chosen?') with rationales",
    ("graph", "decisions"): "List chronological architectural decision records (ADR timeline)",
    ("graph", "time-travel"): "Query bi-temporal Knowledge Graph beliefs as of a historical timestamp",
    ("graph", "contradictions"): "Audit bi-temporal Knowledge Graph supersessions and disputed beliefs",
    ("graph", "hippo-build"): "Build HippoRAG Personalized PageRank associative memory index over the Knowledge Graph",
    ("graph", "hippo-query"): "Query multi-hop associative memory via HippoRAG Personalized PageRank over the Knowledge Graph",
    ("graph", "predict-links"): "Predict unwritten structural latent links via Hippocampal CA3 pattern completion over the Knowledge Graph",
    ("graph", "plasticity"): "Inspect, train (Hebbian LTP/LTD + Ebbinghaus decay), or reset Neuro-Hippocampal synaptic weights",
    ("bridge", "feedback"): "Log or list Second Brain retrieval feedback events for closed-loop learning",
    ("bridge", "flywheel"): "Run the closed-loop self-improving fine-tune flywheel (hard negatives, A/B eval)",
    ("bridge", "benchmark"): "Run or inspect the reproducible 8-Architecture × 7-Category Neuro-Hippocampal Benchmark Arena (BM25, Dense, Hybrid RRF, GraphRAG, HippoRAG v1/v2/Predicted v3 vs PanyaForge v5 Full-Stack)",
}

# Top-level command groups implemented exclusively in the compiled Rust `panyaforge` binary.
RUST_ONLY_TOP_COMMANDS = frozenset(
    {
        "asr",
        "brain",
        "bridge",
        "corpus",
        "deploy",
        "doctor",
        "eval",
        "finetune",
        "graph",
        "hf",
        "mcp-config",
        "model-card",
        "postprocess",
        "preprocess",
        "rag",
        "serve",
        "serve-model",
    }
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


def classify_command(args: Sequence[str]) -> Optional[tuple[str, Optional[str]]]:
    """Return `(command, subcommand)` from the first two non-flag CLI tokens."""
    tokens = [a for a in args if a and not a.startswith("-")]
    if not tokens:
        return None
    return (tokens[0], tokens[1] if len(tokens) > 1 else None)


def is_beyond_paper_command(args: Sequence[str]) -> bool:
    """Return True when `args` targets a Round 3 + Round 4 Beyond-Paper Rust command."""
    classified = classify_command(args)
    if not classified or classified[1] is None:
        return False
    return (classified[0], classified[1]) in BEYOND_PAPER_COMMANDS


def is_rust_only_command(args: Sequence[str]) -> bool:
    """Return True when `args` targets a command implemented only in the Rust binary."""
    classified = classify_command(args)
    if not classified:
        return False
    cmd, sub = classified
    if sub is not None and (cmd, sub) in BEYOND_PAPER_COMMANDS:
        return True
    return cmd in RUST_ONLY_TOP_COMMANDS


def _format_command_label(args: Sequence[str]) -> Optional[str]:
    classified = classify_command(args)
    if not classified:
        return None
    cmd, sub = classified
    return f"{cmd} {sub}" if sub else cmd


def format_beyond_paper_help() -> str:
    """Return a concise reference section for Round 3 + Round 4 Beyond-Paper Rust commands."""
    lines = ["Beyond-Paper Rust Commands (Round 3 + Round 4 — forwarded directly to `panyaforge`):"]
    for (group, sub), desc in BEYOND_PAPER_COMMANDS.items():
        lines.append(f"  {f'{group} {sub}':<20} {desc}")
    return "\n".join(lines)


def format_wrapper_help() -> str:
    """Return full wrapper banner & help when invoked standalone or before Rust build."""
    env_list = ", ".join(PRESERVED_ENV_VARS)
    return (
        "PanyaForge (ปัญญาฟอร์จ · โรงงานปัญญา) — Official Python CLI Wrapper\n"
        "\n"
        "Usage: python3 panyaforge_cli.py <COMMAND> [ARGS...]\n"
        "       python3 panyaforge_cli.py --wrapper-help\n"
        "\n"
        "Forwards all commands directly to the compiled Rust `panyaforge` binary\n"
        "with zero stdout pollution (safe for `mcp` JSON-RPC stdio and `--json`).\n"
        "\n"
        f"{format_beyond_paper_help()}\n"
        "\n"
        "Discovery & Build Controls:\n"
        "  PANYAFORGE_BIN           Explicit path to a compiled `panyaforge` executable\n"
        "  PANYAFORGE_NO_AUTOBUILD  Set to 1 to disable automatic `cargo build --release`\n"
        "\n"
        "Preserved Environment Variables:\n"
        f"  {env_list}\n"
    )


def _prepare_exec_env() -> dict[str, str]:
    """Return full environment for `panyaforge`, propagating legacy `DATA_FACTORY_DIR`."""
    env = os.environ.copy()
    legacy_dir = env.get("DATA_FACTORY_DIR", "").strip()
    if (
        legacy_dir
        and not env.get("PANYAFORGE_HOME", "").strip()
        and not env.get("DATA_FACTORY_HOME", "").strip()
    ):
        env["DATA_FACTORY_HOME"] = legacy_dir
    return env


def _die_missing_binary(
    reason_en: str,
    reason_th: str,
    repo: Path,
    *,
    command: Optional[str] = None,
    rust_only: bool = False,
    beyond_paper: bool = False,
) -> NoReturn:
    cmd_note = ""
    if rust_only and command:
        tier = "Round 3/4 Beyond-Paper Rust-only" if beyond_paper else "Rust-only"
        cmd_note = (
            f"[panyaforge] `{command}` is a {tier} command and requires the compiled "
            "`panyaforge` binary (no Python fallback in factory.py).\n"
            f"[panyaforge] คำสั่ง `{command}` ต้องใช้งานผ่านไบนารี Rust `panyaforge` เท่านั้น\n"
        )
    _eprint(
        f"[panyaforge] {reason_en}\n"
        f"[panyaforge] {reason_th}\n"
        f"{cmd_note}"
        "\n"
        "To install Rust & build PanyaForge / วิธีติดตั้ง Rust และคอมไพล์ PanyaForge:\n"
        "  1. Install Rust (rustup): https://rustup.rs\n"
        "     curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh\n"
        f"  2. Build release binary / คอมไพล์ไบนารี:\n"
        f"     cd {repo} && cargo build --release\n"
        "  3. Or point PANYAFORGE_BIN to an existing binary / หรือตั้งค่า PANYAFORGE_BIN ชี้ไปยังไฟล์ไบนารี"
    )
    raise SystemExit(1)


def autobuild_panyaforge(
    repo_dir: Optional[Path] = None,
    *,
    command: Optional[str] = None,
    rust_only: bool = False,
    beyond_paper: bool = False,
) -> str:
    """Build `panyaforge` via `cargo build --release`, keeping stdout clean."""
    repo = repo_dir or REPO_DIR
    if not (repo / "Cargo.toml").is_file():
        _die_missing_binary(
            f"Compiled `panyaforge` binary not found and Cargo.toml is missing in {repo}.",
            f"ไม่พบไบนารี `panyaforge` และไม่พบ Cargo.toml ใน {repo}",
            repo,
            command=command,
            rust_only=rust_only,
            beyond_paper=beyond_paper,
        )

    cargo = find_cargo()
    if not cargo:
        _die_missing_binary(
            "Compiled `panyaforge` binary not found and `cargo` is not installed.",
            "ไม่พบไบนารี `panyaforge` และยังไม่ได้ติดตั้ง `cargo` (Rust toolchain)",
            repo,
            command=command,
            rust_only=rust_only,
            beyond_paper=beyond_paper,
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
            command=command,
            rust_only=rust_only,
            beyond_paper=beyond_paper,
        )
    return str(built)


def exec_panyaforge(bin_path: str, args: Sequence[str]) -> NoReturn:
    """Hand off execution to `panyaforge` while preserving env, stdio, and exit code.

    Because argv[0] is the compiled `panyaforge` path, subcommands like
    `panyaforge_cli.py install ...` (with or without `--tag`) register the compiled
    `panyaforge` binary directly without relying on the Python wrapper.
    """
    cmd = [bin_path, *args]
    env = _prepare_exec_env()
    sys.stdout.flush()
    sys.stderr.flush()

    if os.name != "nt":
        os.execve(bin_path, cmd, env)

    try:
        completed = subprocess.run(cmd, env=env)
    except KeyboardInterrupt:
        raise SystemExit(130)
    raise SystemExit(completed.returncode)


def _is_top_level_help(args: Sequence[str]) -> bool:
    return len(args) == 1 and args[0] in ("-h", "--help", "help")


def main(argv: Optional[Sequence[str]] = None) -> NoReturn:
    try:
        args = list(sys.argv[1:] if argv is None else argv)
        if args == ["--wrapper-help"]:
            print(format_wrapper_help(), end="")
            raise SystemExit(0)

        bin_path = find_panyaforge_bin()

        if _is_top_level_help(args):
            if not bin_path:
                print(format_wrapper_help(), end="")
                raise SystemExit(0)
            completed = subprocess.run([bin_path, *args], env=_prepare_exec_env())
            if completed.returncode == 0:
                print(f"\n{format_beyond_paper_help()}")
            raise SystemExit(completed.returncode)

        if not bin_path:
            cmd_label = _format_command_label(args)
            rust_only = is_rust_only_command(args)
            beyond_paper = is_beyond_paper_command(args)
            if _autobuild_disabled():
                _die_missing_binary(
                    "Compiled `panyaforge` binary not found and PANYAFORGE_NO_AUTOBUILD=1 is set.",
                    "ไม่พบไบนารี `panyaforge` และมีการตั้งค่า PANYAFORGE_NO_AUTOBUILD=1 ปิดการคอมไพล์อัตโนมัติ",
                    REPO_DIR,
                    command=cmd_label,
                    rust_only=rust_only,
                    beyond_paper=beyond_paper,
                )
            bin_path = autobuild_panyaforge(
                REPO_DIR,
                command=cmd_label,
                rust_only=rust_only,
                beyond_paper=beyond_paper,
            )

        exec_panyaforge(bin_path, args)
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
