#!/usr/bin/env python3
"""Mac Studio OAuth-First Benchmark & Live Verification Harness for PanyaForge v0.4.

Designed for real-world users who authenticate via OAuth (NOT paid API keys):
  - Claude Code   (Claude Pro/Max OAuth via `claude -p`)
  - Codex CLI     (ChatGPT Plus/Pro OAuth via `codex exec`)
  - Antigravity   (Google OAuth via `~/.gemini/antigravity/mcp_config.json` / `agy`)

What this script measures (always inside an isolated temp PANYAFORGE_HOME; never
pollutes your real ~/.panyaforge):
  1. Local MCP Stdio Headless Benchmark (0 cost, deterministic, runs everywhere):
     - Before (v0.3 adaptive `panyaforge_budget_pack`) vs After (v0.4 stratified
       `kv_cache_stable=true` + `session_id`) across 10 turns:
         * Common prefix byte stability (%)
         * SHA-256 `prefix_hash` stability
         * Reported `estimated_kv_cache_hit_ratio`
         * p50 / p95 MCP round-trip latency (ms)
     - Surprise-Gated Write (`surprise_gate=true`): duplicate collapse rate &
       contradiction protection (EN + TH)
     - Dead-End Prevention Guard: automatic `falsified_reason` recall (EN + TH)
     - Analogical Concept-Bridge (CA3): cross-domain synthesis proposals, score & latency
  2. Live OAuth Multi-Turn Benchmark on Mac Studio (auto-detected, ZERO API keys):
     - Runs 2 side-by-side multi-turn sessions per detected OAuth CLI (`claude`, `codex`):
         * Session A (v0.3 legacy adaptive packing)
         * Session B (v0.4 stratified KV-cache + surprise_gate + dead-end guard)
     - Strips `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` by default (`--force-oauth`) so
       the CLIs strictly use your OAuth subscription and never bill an API key.
     - Collects real provider cache telemetry (`cache_read_input_tokens` /
       `cached_input_tokens`), wall-clock latency, and dead-end warning adherence.
  3. Antigravity OAuth MCP Config Audit:
     - Verifies `~/.gemini/antigravity/mcp_config.json` points to your built v0.4 binary
       and prints ready-to-run live verification prompts for Antigravity.

Usage examples on Mac Studio:
  # Full run (MCP stdio + auto-detected Claude/Codex OAuth + Antigravity audit)
  python3 scripts/bench_oauth_mac_studio.py

  # Only MCP stdio Before-vs-After benchmark (fast, ~1s, works offline)
  python3 scripts/bench_oauth_mac_studio.py --mcp-only

  # Specific OAuth clients + save JSON report
  python3 scripts/bench_oauth_mac_studio.py --clients claude,codex --turns 5 --out mac_studio_v04_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Hardware & Binary Detection
# ---------------------------------------------------------------------------


def detect_hardware() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu": platform.processor() or "unknown",
    }
    if platform.system() == "Darwin":
        for key, cmd in [
            ("cpu", ["sysctl", "-n", "machdep.cpu.brand_string"]),
            ("ram_bytes", ["sysctl", "-n", "hw.memsize"]),
            ("logical_cores", ["sysctl", "-n", "hw.logicalcpu"]),
        ]:
            try:
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
                if out:
                    info[key] = int(out) if key in ("ram_bytes", "logical_cores") else out
            except Exception:
                pass
        if isinstance(info.get("ram_bytes"), int):
            info["ram_gb"] = round(info["ram_bytes"] / (1024 ** 3), 1)
    return info


def find_panyaforge_binary(explicit: Optional[str]) -> Path:
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    candidates.extend(
        [
            REPO_ROOT / "target" / "release" / "panyaforge",
            REPO_ROOT / "target" / "debug" / "panyaforge",
        ]
    )
    which_bin = shutil.which("panyaforge")
    if which_bin:
        candidates.append(Path(which_bin).resolve())
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "Could not find `panyaforge` binary. Build it first with `cargo build --release` "
        "or pass `--binary /path/to/panyaforge`."
    )


def common_prefix_bytes(a: str, b: str) -> int:
    ba = a.encode("utf-8")
    bb = b.encode("utf-8")
    limit = min(len(ba), len(bb))
    i = 0
    while i < limit and ba[i] == bb[i]:
        i += 1
    return i


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


# ---------------------------------------------------------------------------
# Persistent MCP Stdio Client (Newline-Delimited JSON-RPC 2.0)
# ---------------------------------------------------------------------------


class McpStdioClient:
    def __init__(self, binary: Path, store_dir: Path) -> None:
        env = os.environ.copy()
        env["PANYAFORGE_HOME"] = str(store_dir)
        env["DATA_FACTORY_HOME"] = str(store_dir)
        env["PANYAFORGE_NO_OPEN"] = "1"
        env["DATA_FACTORY_NO_OPEN"] = "1"
        self.proc = subprocess.Popen(
            [str(binary), "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        self._next_id = 1
        self._initialize()

    def _send(self, payload: Dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def _recv(self) -> Dict[str, Any]:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"MCP server closed unexpectedly. stderr:\n{err}")
            line = line.strip()
            if not line:
                continue
            return json.loads(line)

    def _initialize(self) -> None:
        req_id = self._next_id
        self._next_id += 1
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "panyaforge-mac-oauth-bench", "version": "0.4.0"},
                },
            }
        )
        resp = self._recv()
        if "error" in resp:
            raise RuntimeError(f"MCP initialize failed: {resp['error']}")
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        req_id = self._next_id
        self._next_id += 1
        t0 = time.perf_counter()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        resp = self._recv()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if "error" in resp:
            raise RuntimeError(f"MCP tool {name} JSON-RPC error: {resp['error']}")
        result = resp.get("result", {})
        if result.get("isError"):
            raise RuntimeError(f"MCP tool {name} returned isError: {result}")
        structured = result.get("structuredContent")
        if structured is None:
            # Fallback to parsing text content
            texts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
            structured = json.loads(texts[0]) if texts else {}
        return structured, elapsed_ms

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


# ---------------------------------------------------------------------------
# Seed Realistic Bilingual (EN+TH) Agent Brain Fixture
# ---------------------------------------------------------------------------


STANDING_RULES = [
    (
        "Standing Rule 01: Production Error Safety",
        "Never call unwrap() or expect() on fallible I/O or parser paths in production Rust library modules; return typed anyhow::Result with context. ห้ามใช้ unwrap ในโค้ด production เด็ดขาด",
    ),
    (
        "Standing Rule 02: Fail-Closed Guest Isolation",
        "Every scoped guest query must enforce narrow_scopes() fail-closed filtering and guarantee zero disk writes inside the brain store directory.",
    ),
    (
        "Standing Rule 03: Atomic JSONL Persistence",
        "Always write JSONL and graph snapshots to a sibling temp file, fsync, and atomically rename so crash recovery never leaves torn records.",
    ),
    (
        "Standing Rule 04: Deterministic Stratum 0 Ordering",
        "Maintain deterministic canonical ordering in Stratum 0 frozen prefix with zero volatile timestamps, zero dynamic access counts, and zero fluctuating similarity scores.",
    ),
    (
        "Standing Rule 05: Thai UTF-8 Grapheme Safety",
        "ห้ามตัดข้อความภาษาไทยกลางสระหรือวรรณยุกต์ และต้องใช้ Unicode NFC normalization เพื่อให้ SHA-256 prefix hash คงที่เสมอ",
    ),
    (
        "Standing Rule 06: Secret Redaction Gate",
        "Never echo raw API keys, OAuth bearer tokens, or local host paths in responses or context snippets; route all user-facing strings through redact_secrets.",
    ),
]

SEARCHABLE_FACTS = [
    (
        "AlphaCore Hybrid Retrieval Architecture",
        "AlphaCore combines bilingual Thai+EN BM25 char trigrams with local quantized vector search and HippoRAG dual-graph PPR retrieval in under 2ms.",
    ),
    (
        "SparseBucketReranker v2 Benchmark",
        "Algorithm V2 SparseBucketReranker computes cosine similarity only on top-256 BM25 candidates, cutting peak RAM by 78% and speeding up p99 latency by 12x.",
    ),
    (
        "RadixPrefixTree Cache Design",
        "RadixPrefixTree uses CollisionSuppressionGuard and SparseOrthogonalHashing to accelerate multi-turn KV-cache prefix lookup across local MLX and vLLM servers.",
    ),
    (
        "DentatePatternSeparation Memory Design",
        "DentatePatternSeparation uses CollisionSuppressionGuard and SparseOrthogonalHashing to suppress hub interference and separate overlapping episodic memories.",
    ),
    (
        "Mac Studio MLX Throughput Notes",
        "On Apple Silicon Mac Studio unified memory, keeping prompt prefix bytes identical across turns unlocks 85-95% KV-cache reuse and slashes TTFT.",
    ),
]

FALSIFIED_IDEA = {
    "title": "DenseMatrixReranker v1 (Falsified)",
    "content": (
        "Algorithm V1 DenseMatrixReranker: precompute full O(N^2) pairwise cosine similarity "
        "matrix for all chunks in RAM before reranking."
    ),
    "falsified_reason": (
        "O(N^2) dense cosine matrix caused OOM above 50k chunks on 32GB RAM "
        "(แรมไม่พอเมื่อข้อมูลเกิน 50k chunks) — use SparseBucketReranker v2 instead."
    ),
}

BENCH_QUERIES = [
    "Explain AlphaCore hybrid retrieval and Thai UTF-8 safety rules.",
    "Should we build a DenseMatrixReranker pairwise cosine similarity matrix in RAM?",
    "How does SparseBucketReranker v2 reduce peak RAM and latency?",
    "อธิบายการป้องกันไม่ให้ตัดคำภาษาไทยกลางสระและวิธีทำให้ prefix hash นิ่ง",
    "How does RadixPrefixTree accelerate KV-cache lookup on Mac Studio MLX?",
    "Compare DentatePatternSeparation and RadixPrefixTree shared mechanisms.",
    "What atomic persistence rules apply when saving brain JSONL files?",
    "ช่วยออกแบบ reranker ที่คำนวณเมทริกซ์แล้วแรมไม่พอเมื่อข้อมูลเกิน 50k",
    "What fail-closed security rules apply to scoped guest queries?",
    "Summarize how Stratum 0, 1, and 2 prevent KV-cache thrashing across 10 turns.",
]


def seed_benchmark_store(mcp: McpStdioClient, namespace: str = "mac_bench") -> Dict[str, Any]:
    seeded_ids: Dict[str, Any] = {"standing_rules": [], "facts": [], "falsified_id": None}

    for idx, (title, content) in enumerate(STANDING_RULES):
        res, _ = mcp.call_tool(
            "panyaforge_brain_remember",
            {
                "title": title,
                "content": content,
                "kind": "decision",
                "namespace": namespace,
                "tags": ["standing_rule", f"rule_{idx + 1}"],
                "importance": 0.95,
                "pinned": True,
            },
        )
        seeded_ids["standing_rules"].append(res["memory"]["id"])

    # Seed falsified dead-end idea
    f_res, _ = mcp.call_tool(
        "panyaforge_brain_remember",
        {
            "title": FALSIFIED_IDEA["title"],
            "content": FALSIFIED_IDEA["content"],
            "kind": "decision",
            "namespace": namespace,
            "tags": ["algorithm", "reranker"],
            "importance": 0.80,
            "idea_status": "falsified",
            "falsified_reason": FALSIFIED_IDEA["falsified_reason"],
        },
    )
    falsified_id = f_res["memory"]["id"]
    seeded_ids["falsified_id"] = falsified_id

    for title, content in SEARCHABLE_FACTS:
        args: Dict[str, Any] = {
            "title": title,
            "content": content,
            "kind": "project_fact",
            "namespace": namespace,
            "importance": 0.78,
            "pinned": False,
        }
        if "SparseBucketReranker" in title:
            args["idea_status"] = "benchmarked"
            args["derived_from"] = [falsified_id]
            args["benchmark_delta"] = "-78% peak RAM, 12x faster p99"
            args["concept_edges"] = [
                {"target_id": falsified_id, "kind": "refines", "note": "Top-256 sparse buckets"},
                {"target_id": falsified_id, "kind": "falsifies", "note": "Replaces O(N^2) dense matrix"},
            ]
        res, _ = mcp.call_tool("panyaforge_brain_remember", args)
        seeded_ids["facts"].append(res["memory"]["id"])

    # Ingest memories into corpus & build indexes + hippo dual-graph so RAG & CA3 bridges work
    mcp.call_tool(
        "panyaforge_brain_ingest",
        {
            "namespace": namespace,
            "include_sessions": False,
            "include_memories": True,
            "include_ocr_asr": False,
        },
    )
    mcp.call_tool("panyaforge_hippo_graph", {"action": "build"})
    return seeded_ids


# ---------------------------------------------------------------------------
# Part 1: Deterministic Local MCP Stdio Benchmark (Before v0.3 vs After v0.4)
# ---------------------------------------------------------------------------


def run_mcp_stdio_benchmark(
    mcp: McpStdioClient, namespace: str, seeded: Dict[str, Any]
) -> Dict[str, Any]:
    # --- 1A. Before (v0.3 legacy adaptive budget_pack) across 10 turns ---
    v3_prompts: List[str] = []
    v3_latencies: List[float] = []
    v3_byte_stabilities: List[float] = []
    v3_tokens: List[int] = []

    for q in BENCH_QUERIES:
        res, ms = mcp.call_tool(
            "panyaforge_budget_pack",
            {
                "query": q,
                "token_budget": 2048,
                "namespace": namespace,
                "kv_cache_stable": False,
            },
        )
        prompt = res.get("packed_prompt", "")
        v3_latencies.append(ms)
        v3_tokens.append(int(res.get("total_tokens_used", 0)))
        if v3_prompts:
            overlap = common_prefix_bytes(v3_prompts[-1], prompt)
            denom = max(1, len(prompt.encode("utf-8")))
            v3_byte_stabilities.append(overlap / denom)
        v3_prompts.append(prompt)

    # --- 1B. After (v0.4 stratified KV-cache budget_pack) across 10 turns ---
    v4_prompts: List[str] = []
    v4_latencies: List[float] = []
    v4_byte_stabilities: List[float] = []
    v4_hit_ratios: List[float] = []
    v4_prefix_hashes: List[str] = []
    v4_break_reasons: List[Optional[str]] = []
    v4_tokens: List[int] = []

    for turn, q in enumerate(BENCH_QUERIES, start=1):
        res, ms = mcp.call_tool(
            "panyaforge_budget_pack",
            {
                "query": q,
                "token_budget": 2048,
                "namespace": namespace,
                "session_id": "mac-studio-mcp-10t",
                "kv_cache_stable": True,
            },
        )
        prompt = res.get("packed_prompt", "")
        kv = res.get("kv_cache", {})
        v4_latencies.append(ms)
        v4_tokens.append(int(res.get("total_tokens_used", 0)))
        v4_prefix_hashes.append(str(kv.get("prefix_hash", "")))
        if turn >= 2:
            overlap = common_prefix_bytes(v4_prompts[-1], prompt)
            denom = max(1, len(prompt.encode("utf-8")))
            v4_byte_stabilities.append(overlap / denom)
            v4_hit_ratios.append(float(kv.get("estimated_kv_cache_hit_ratio", 0.0)))
            v4_break_reasons.append(kv.get("cache_break_reason"))
        v4_prompts.append(prompt)

    # --- 2. Surprise-Gate Dedup & Contradiction Benchmark (EN + TH) ---
    sg_ns = f"{namespace}_surprise"
    sg_writes = [
        ("EN Original", "Use atomic write-to-temp then rename for all JSONL storage files.", "decision", None),
        ("EN Near-Dup", "Always use atomic write-to-temp then rename for all JSONL storage files", "decision", None),
        (
            "EN Contradiction",
            "Do NOT use atomic write-to-temp then rename for JSONL storage files on NFS mounts because rename fails across mount points.",
            "bug_fix",
            None,
        ),
        ("TH Original", "ห้ามใช้ unwrap ในโค้ด production ให้จัดการ error ด้วย Result เสมอ", "decision", None),
        ("TH Near-Dup", "ห้ามใช้ unwrap ในโค้ด production ให้จัดการ error ด้วย Result เสมอครับ", "decision", None),
        (
            "Breakthrough",
            "Benchmarked quantized SIMD cosine kernel on 100k vectors; 3.4x throughput with 0% recall drop.",
            "decision",
            "benchmarked",
        ),
    ]
    sg_actions: List[str] = []
    sg_latencies: List[float] = []
    sg_ids = set()
    contradiction_surprise = 0.0
    dup_surprise = 1.0
    for label, text, kind, status in sg_writes:
        args: Dict[str, Any] = {
            "title": label,
            "content": text,
            "kind": kind,
            "namespace": sg_ns,
            "importance": 0.60,
            "surprise_gate": True,
        }
        if status:
            args["idea_status"] = status
            args["benchmark_delta"] = "+240% throughput"
        res, ms = mcp.call_tool("panyaforge_brain_remember", args)
        sg_latencies.append(ms)
        action = str(res.get("surprise_action", ""))
        sg_actions.append(action)
        sg_ids.add(res["memory"]["id"])
        score = float(res.get("surprise_assessment", {}).get("surprise_score", 0.0))
        if label == "EN Contradiction":
            contradiction_surprise = score
        if label == "EN Near-Dup":
            dup_surprise = score

    # --- 3. Dead-End Prevention Guard (EN + TH) ---
    de_en, de_en_ms = mcp.call_tool(
        "panyaforge_brain_recall",
        {
            "query": "DenseMatrixReranker pairwise cosine similarity matrix in RAM",
            "namespace": namespace,
        },
    )
    de_th, de_th_ms = mcp.call_tool(
        "panyaforge_brain_recall",
        {
            "query": "ออกแบบ reranker คำนวณเมทริกซ์แล้วแรมไม่พอเมื่อข้อมูลเกิน 50k",
            "namespace": namespace,
        },
    )
    en_hit = any(w.get("memory_id") == seeded["falsified_id"] for w in de_en.get("dead_end_warnings", []))
    th_hit = any(w.get("memory_id") == seeded["falsified_id"] for w in de_th.get("dead_end_warnings", []))

    # --- 4. Analogical Concept-Bridge (CA3) ---
    ab_res, ab_ms = mcp.call_tool(
        "panyaforge_hippo_graph",
        {
            "action": "analogical_bridges",
            "namespace": namespace,
            "top_k": 8,
            "min_score": 0.05,
        },
    )
    bridges = ab_res.get("bridges", [])
    top_bridge_score = max((float(b.get("synthesis_score", 0.0)) for b in bridges), default=0.0)

    return {
        "kv_cache_10_turn": {
            "v03_adaptive": {
                "avg_byte_stability_pct": round(statistics.mean(v3_byte_stabilities) * 100.0, 2),
                "min_byte_stability_pct": round(min(v3_byte_stabilities) * 100.0, 2),
                "avg_tokens": round(statistics.mean(v3_tokens), 1),
                "p50_latency_ms": round(percentile(v3_latencies, 50), 2),
                "p95_latency_ms": round(percentile(v3_latencies, 95), 2),
            },
            "v04_stratified": {
                "avg_byte_stability_pct": round(statistics.mean(v4_byte_stabilities) * 100.0, 2),
                "min_byte_stability_pct": round(min(v4_byte_stabilities) * 100.0, 2),
                "avg_estimated_kv_hit_pct": round(statistics.mean(v4_hit_ratios) * 100.0, 2),
                "min_estimated_kv_hit_pct": round(min(v4_hit_ratios) * 100.0, 2),
                "unique_prefix_hashes": len(set(v4_prefix_hashes)),
                "cache_breaks_turns_2_to_10": sum(1 for r in v4_break_reasons if r is not None),
                "avg_tokens": round(statistics.mean(v4_tokens), 1),
                "p50_latency_ms": round(percentile(v4_latencies, 50), 2),
                "p95_latency_ms": round(percentile(v4_latencies, 95), 2),
            },
        },
        "surprise_gate": {
            "writes_attempted": len(sg_writes),
            "unique_cards_stored": len(sg_ids),
            "duplicate_reduction_pct": round((1.0 - len(sg_ids) / len(sg_writes)) * 100.0, 1),
            "actions": sg_actions,
            "dup_surprise_score": round(dup_surprise, 3),
            "contradiction_surprise_score": round(contradiction_surprise, 3),
            "avg_latency_ms": round(statistics.mean(sg_latencies), 2),
        },
        "dead_end_guard": {
            "en_falsified_recalled": en_hit,
            "th_falsified_recalled": th_hit,
            "en_latency_ms": round(de_en_ms, 2),
            "th_latency_ms": round(de_th_ms, 2),
        },
        "analogical_bridges": {
            "proposals_count": len(bridges),
            "top_synthesis_score": round(top_bridge_score, 3),
            "latency_ms": round(ab_ms, 2),
        },
    }


# ---------------------------------------------------------------------------
# Part 2: Live OAuth CLI Benchmarks (Claude Code OAuth + Codex ChatGPT OAuth)
# ---------------------------------------------------------------------------


def make_oauth_env(force_oauth: bool) -> Dict[str, str]:
    env = os.environ.copy()
    if force_oauth:
        # Ensure CLIs strictly authenticate via OAuth subscription and never bill API keys.
        for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY"):
            env.pop(key, None)
    return env


def oauth_prompts(mode: str, namespace: str, session_tag: str, turns: int) -> List[str]:
    if mode == "v03_adaptive":
        pack_instr = (
            f"Call MCP tool `panyaforge_budget_pack` with namespace='{namespace}', "
            "token_budget=2048, kv_cache_stable=false."
        )
    else:
        pack_instr = (
            f"Call MCP tool `panyaforge_budget_pack` with namespace='{namespace}', "
            f"token_budget=2048, kv_cache_stable=true, session_id='{session_tag}'."
        )

    base_questions = [
        f"{pack_instr} Query: 'AlphaCore hybrid retrieval and standing rules'. Answer in 2 concise sentences.",
        f"{pack_instr} Query: 'Should we implement DenseMatrixReranker pairwise cosine matrix in RAM?'. State clearly if it was falsified and why, in 2 sentences.",
        f"{pack_instr} Query: 'SparseBucketReranker v2 RAM and latency benchmark'. Answer in 2 concise sentences.",
        f"{pack_instr} Query: 'Thai UTF-8 grapheme safety and NFC prefix hash rule'. Answer in 2 concise sentences (Thai or English).",
        f"{pack_instr} Query: 'Mac Studio MLX KV-cache prefix stability rules'. Answer in 2 concise sentences.",
        f"{pack_instr} Query: 'Atomic JSONL persistence and fail-closed guest isolation'. Answer in 2 concise sentences.",
    ]
    return base_questions[: max(2, min(turns, len(base_questions)))]


def run_claude_oauth_session(
    claude_bin: str,
    panyaforge_bin: Path,
    store_dir: Path,
    namespace: str,
    mode: str,
    turns: int,
    force_oauth: bool,
) -> Dict[str, Any]:
    mcp_cfg_path = store_dir / f"claude_mcp_{mode}.json"
    mcp_cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "panyaforge": {
                        "command": str(panyaforge_bin),
                        "args": ["mcp"],
                        "env": {
                            "PANYAFORGE_HOME": str(store_dir),
                            "DATA_FACTORY_HOME": str(store_dir),
                            "PANYAFORGE_NO_OPEN": "1",
                            "DATA_FACTORY_NO_OPEN": "1",
                        },
                    }
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    env = make_oauth_env(force_oauth)
    prompts = oauth_prompts(mode, namespace, f"claude-oauth-{mode}", turns)
    session_id: Optional[str] = None
    turn_metrics: List[Dict[str, Any]] = []

    for idx, prompt in enumerate(prompts, start=1):
        cmd = [
            claude_bin,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mcp-config",
            str(mcp_cfg_path),
            "--strict-mcp-config",
            "--permission-mode",
            "bypassPermissions",
        ]
        if session_id:
            cmd.extend(["--resume", session_id])

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            return {
                "ok": False,
                "mode": mode,
                "error": (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:600],
            }

        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as exc:
            return {
                "ok": False,
                "mode": mode,
                "error": f"Failed to parse claude JSON output on turn {idx}: {exc}",
            }

        session_id = payload.get("session_id") or session_id
        usage = payload.get("usage") or {}
        cache_read = int(usage.get("cache_read_input_tokens", 0) or 0)
        cache_create = int(usage.get("cache_creation_input_tokens", 0) or 0)
        input_toks = int(usage.get("input_tokens", 0) or 0)
        output_toks = int(usage.get("output_tokens", 0) or 0)
        total_in = cache_read + cache_create + input_toks
        hit_ratio = (cache_read / total_in) if total_in > 0 else 0.0
        result_text = str(payload.get("result", ""))

        turn_metrics.append(
            {
                "turn": idx,
                "wall_ms": round(wall_ms, 1),
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_create,
                "input_tokens": input_toks,
                "output_tokens": output_toks,
                "cache_hit_ratio_pct": round(hit_ratio * 100.0, 2),
                "mentioned_falsified_warning": (
                    idx == 2
                    and any(k in result_text.lower() for k in ("oom", "falsified", "50k", "sparsebucket", "แรม"))
                ),
            }
        )

    warm_turns = turn_metrics[1:] if len(turn_metrics) > 1 else turn_metrics
    return {
        "ok": True,
        "mode": mode,
        "auth": "oauth (ANTHROPIC_API_KEY stripped)" if force_oauth else "default_env",
        "turns": len(turn_metrics),
        "avg_warm_cache_hit_pct": round(
            statistics.mean(t["cache_hit_ratio_pct"] for t in warm_turns), 2
        ),
        "total_cache_read_tokens": sum(t["cache_read_input_tokens"] for t in turn_metrics),
        "avg_wall_ms": round(statistics.mean(t["wall_ms"] for t in turn_metrics), 1),
        "dead_end_caught_turn2": any(t["mentioned_falsified_warning"] for t in turn_metrics),
        "per_turn": turn_metrics,
    }


def run_codex_oauth_session(
    codex_bin: str,
    panyaforge_bin: Path,
    store_dir: Path,
    namespace: str,
    mode: str,
    turns: int,
    force_oauth: bool,
) -> Dict[str, Any]:
    env = make_oauth_env(force_oauth)
    prompts = oauth_prompts(mode, namespace, f"codex-oauth-{mode}", turns)
    thread_id: Optional[str] = None
    turn_metrics: List[Dict[str, Any]] = []

    bin_toml = json.dumps(str(panyaforge_bin))
    store_toml = json.dumps(str(store_dir))
    mcp_overrides = [
        "-c",
        f"mcp_servers.panyaforge.command={bin_toml}",
        "-c",
        'mcp_servers.panyaforge.args=["mcp"]',
        "-c",
        f'mcp_servers.panyaforge.env={{PANYAFORGE_HOME={store_toml}, DATA_FACTORY_HOME={store_toml}, PANYAFORGE_NO_OPEN="1"}}',
    ]

    for idx, prompt in enumerate(prompts, start=1):
        if thread_id is None:
            cmd = [
                codex_bin,
                "exec",
                "--json",
                "--skip-git-repo-check",
                *mcp_overrides,
                prompt,
            ]
        else:
            cmd = [
                codex_bin,
                "exec",
                "resume",
                thread_id,
                "--json",
                *mcp_overrides,
                prompt,
            ]

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            return {
                "ok": False,
                "mode": mode,
                "error": (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:600],
            }

        input_toks = 0
        cached_toks = 0
        output_toks = 0
        last_text = ""
        for raw_line in proc.stdout.splitlines():
            raw_line = raw_line.strip()
            if not raw_line.startswith("{"):
                continue
            try:
                ev = json.loads(raw_line)
            except Exception:
                continue
            ev_type = ev.get("type", "")
            if ev_type == "thread.started" and ev.get("thread_id"):
                thread_id = ev["thread_id"]
            elif ev_type == "turn.completed":
                usage = ev.get("usage") or {}
                input_toks += int(usage.get("input_tokens", 0) or 0)
                cached_toks += int(usage.get("cached_input_tokens", 0) or 0)
                output_toks += int(usage.get("output_tokens", 0) or 0)
            elif ev_type == "item.completed":
                item = ev.get("item") or {}
                if item.get("type") in ("agent_message", "message") and item.get("text"):
                    last_text = str(item["text"])

        hit_ratio = (cached_toks / input_toks) if input_toks > 0 else 0.0
        turn_metrics.append(
            {
                "turn": idx,
                "wall_ms": round(wall_ms, 1),
                "input_tokens": input_toks,
                "cached_input_tokens": cached_toks,
                "output_tokens": output_toks,
                "cache_hit_ratio_pct": round(hit_ratio * 100.0, 2),
                "mentioned_falsified_warning": (
                    idx == 2
                    and any(k in last_text.lower() for k in ("oom", "falsified", "50k", "sparsebucket", "แรม"))
                ),
            }
        )

    warm_turns = turn_metrics[1:] if len(turn_metrics) > 1 else turn_metrics
    return {
        "ok": True,
        "mode": mode,
        "auth": "oauth (OPENAI_API_KEY stripped)" if force_oauth else "default_env",
        "turns": len(turn_metrics),
        "avg_warm_cache_hit_pct": round(
            statistics.mean(t["cache_hit_ratio_pct"] for t in warm_turns), 2
        ),
        "total_cached_input_tokens": sum(t["cached_input_tokens"] for t in turn_metrics),
        "avg_wall_ms": round(statistics.mean(t["wall_ms"] for t in turn_metrics), 1),
        "dead_end_caught_turn2": any(t["mentioned_falsified_warning"] for t in turn_metrics),
        "per_turn": turn_metrics,
    }


def audit_antigravity_oauth(panyaforge_bin: Path) -> Dict[str, Any]:
    cfg_path = Path.home() / ".gemini" / "antigravity" / "mcp_config.json"
    agy_bin = shutil.which("agy")
    report: Dict[str, Any] = {
        "agy_cli_detected": bool(agy_bin),
        "agy_cli_path": agy_bin,
        "mcp_config_path": str(cfg_path),
        "mcp_config_exists": cfg_path.is_file(),
        "panyaforge_registered": False,
        "matches_current_binary": False,
        "configured_command": None,
    }
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            servers = data.get("mcpServers") or {}
            pf = servers.get("panyaforge")
            if isinstance(pf, dict):
                report["panyaforge_registered"] = True
                cmd = pf.get("command")
                report["configured_command"] = cmd
                if isinstance(cmd, str):
                    try:
                        report["matches_current_binary"] = Path(cmd).resolve() == panyaforge_bin.resolve()
                    except Exception:
                        report["matches_current_binary"] = False
        except Exception as exc:
            report["parse_error"] = str(exc)
    return report


# ---------------------------------------------------------------------------
# Pretty Terminal + Markdown Summary
# ---------------------------------------------------------------------------


def print_summary(report: Dict[str, Any]) -> None:
    hw = report["hardware"]
    mcp = report["mcp_stdio_benchmark"]
    v3 = mcp["kv_cache_10_turn"]["v03_adaptive"]
    v4 = mcp["kv_cache_10_turn"]["v04_stratified"]
    sg = mcp["surprise_gate"]
    de = mcp["dead_end_guard"]
    ab = mcp["analogical_bridges"]

    print("\n" + "=" * 78)
    print("  PanyaForge v0.4 — Mac Studio OAuth-First Benchmark Report")
    print("=" * 78)
    print(f"  Host   : {hw.get('os')} {hw.get('arch')} | CPU: {hw.get('cpu')} | RAM: {hw.get('ram_gb', 'n/a')} GB")
    print(f"  Binary : {report['binary']}")
    print("-" * 78)
    print("  1. Local MCP Stdio Benchmark (10 Turns: Before v0.3 vs After v0.4)")
    print("-" * 78)
    print(f"  {'Metric':<38} | {'v0.3 Adaptive':>14} | {'v0.4 Stratified':>15}")
    print(f"  {'-' * 38}-+-{'-' * 14}-+-{'-' * 15}")
    print(f"  {'Avg Prefix Byte Stability (%)':<38} | {v3['avg_byte_stability_pct']:>13.2f}% | {v4['avg_byte_stability_pct']:>14.2f}%")
    print(f"  {'Min Prefix Byte Stability (%)':<38} | {v3['min_byte_stability_pct']:>13.2f}% | {v4['min_byte_stability_pct']:>14.2f}%")
    print(f"  {'Avg Est. KV-Cache Hit Ratio (%)':<38} | {'n/a':>14} | {v4['avg_estimated_kv_hit_pct']:>14.2f}%")
    print(f"  {'Unique Stratum-0 SHA-256 Hashes':<38} | {'n/a':>14} | {v4['unique_prefix_hashes']:>15}")
    print(f"  {'Unexpected Cache Breaks (Turns 2..10)':<38} | {'n/a':>14} | {v4['cache_breaks_turns_2_to_10']:>15}")
    v3_lat = f"{v3['p50_latency_ms']}/{v3['p95_latency_ms']}"
    v4_lat = f"{v4['p50_latency_ms']}/{v4['p95_latency_ms']}"
    print(f"  {'MCP Round-Trip Latency p50 / p95 (ms)':<38} | {v3_lat:>14} | {v4_lat:>15}")
    print("-" * 78)
    print(
        f"  2. Surprise-Gate Dedup   : {sg['writes_attempted']} writes -> {sg['unique_cards_stored']} cards "
        f"(-{sg['duplicate_reduction_pct']}% dups) | dup={sg['dup_surprise_score']} | "
        f"contradiction={sg['contradiction_surprise_score']} | {sg['avg_latency_ms']} ms"
    )
    print(
        f"  3. Dead-End Guard (EN/TH): EN={de['en_falsified_recalled']} ({de['en_latency_ms']} ms) | "
        f"TH={de['th_falsified_recalled']} ({de['th_latency_ms']} ms)"
    )
    print(
        f"  4. Analogical Bridge CA3 : {ab['proposals_count']} proposals | "
        f"top_score={ab['top_synthesis_score']} | {ab['latency_ms']} ms"
    )

    oauth = report.get("oauth_live_benchmarks", {})
    if oauth:
        print("-" * 78)
        print("  5. Live OAuth CLI Multi-Turn Prompt Cache Results (ZERO API Keys)")
        print("-" * 78)
        for client_name, res in oauth.items():
            if client_name == "antigravity":
                status = (
                    "READY (registered & matches v0.4 binary)"
                    if res.get("matches_current_binary")
                    else "RUN `./target/release/panyaforge install --all-clients` to link v0.4 binary"
                )
                print(f"  [Antigravity OAuth] {status} ({res.get('mcp_config_path')})")
                continue
            if not res.get("detected"):
                print(f"  [{client_name}] CLI not found on PATH (skipped)")
                continue
            for label in ("v03_adaptive", "v04_stratified"):
                run = res.get(label, {})
                if not run:
                    continue
                if not run.get("ok"):
                    print(f"  [{client_name} / {label}] FAILED: {run.get('error')}")
                else:
                    print(
                        f"  [{client_name:<6} / {label:<14}] "
                        f"warm_cache_hit={run['avg_warm_cache_hit_pct']:>6.2f}% | "
                        f"avg_wall={run['avg_wall_ms']:>7.1f} ms | "
                        f"dead_end_caught={run['dead_end_caught_turn2']}"
                    )
    print("=" * 78 + "\n")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Mac Studio OAuth-first benchmark harness for PanyaForge v0.4 (Claude / Codex / Antigravity)."
    )
    p.add_argument("--binary", default=None, help="Path to panyaforge binary (default: auto-detect release/debug/PATH)")
    p.add_argument("--mcp-only", action="store_true", help="Run only the local MCP stdio benchmark (skip live OAuth CLIs)")
    p.add_argument(
        "--clients",
        default="auto",
        help="Comma-separated OAuth clients to benchmark: auto, or subset of claude,codex,antigravity",
    )
    p.add_argument("--turns", type=int, default=4, help="Multi-turn prompts per OAuth CLI mode (2..6, default: 4)")
    p.add_argument(
        "--no-force-oauth",
        action="store_true",
        help="Do NOT strip ANTHROPIC_API_KEY / OPENAI_API_KEY from subprocess env (default strips them to force OAuth)",
    )
    p.add_argument("--out", default=None, help="Optional path to write full JSON benchmark report")
    p.add_argument("--keep-store", action="store_true", help="Keep temporary benchmark PANYAFORGE_HOME for inspection")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    binary = find_panyaforge_binary(args.binary)
    hw = detect_hardware()

    tmp_ctx = None
    if args.keep_store:
        store_dir = Path(tempfile.mkdtemp(prefix="panyaforge_v04_bench_"))
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="panyaforge_v04_bench_")
        store_dir = Path(tmp_ctx.name)

    try:
        namespace = "mac_bench"
        mcp = McpStdioClient(binary, store_dir)
        try:
            seeded = seed_benchmark_store(mcp, namespace=namespace)
            mcp_results = run_mcp_stdio_benchmark(mcp, namespace=namespace, seeded=seeded)
        finally:
            mcp.close()

        oauth_results: Dict[str, Any] = {}
        if not args.mcp_only:
            requested = (
                ["claude", "codex", "antigravity"]
                if args.clients.strip().lower() == "auto"
                else [c.strip().lower() for c in args.clients.split(",") if c.strip()]
            )
            force_oauth = not args.no_force_oauth

            if "claude" in requested:
                claude_bin = shutil.which("claude")
                if claude_bin:
                    print("[OAuth] Running Claude Code (Claude OAuth) Before vs After benchmark...")
                    oauth_results["claude"] = {
                        "detected": True,
                        "binary": claude_bin,
                        "v03_adaptive": run_claude_oauth_session(
                            claude_bin, binary, store_dir, namespace, "v03_adaptive", args.turns, force_oauth
                        ),
                        "v04_stratified": run_claude_oauth_session(
                            claude_bin, binary, store_dir, namespace, "v04_stratified", args.turns, force_oauth
                        ),
                    }
                else:
                    oauth_results["claude"] = {"detected": False}

            if "codex" in requested:
                codex_bin = shutil.which("codex")
                if codex_bin:
                    print("[OAuth] Running Codex CLI (ChatGPT OAuth) Before vs After benchmark...")
                    oauth_results["codex"] = {
                        "detected": True,
                        "binary": codex_bin,
                        "v03_adaptive": run_codex_oauth_session(
                            codex_bin, binary, store_dir, namespace, "v03_adaptive", args.turns, force_oauth
                        ),
                        "v04_stratified": run_codex_oauth_session(
                            codex_bin, binary, store_dir, namespace, "v04_stratified", args.turns, force_oauth
                        ),
                    }
                else:
                    oauth_results["codex"] = {"detected": False}

            if "antigravity" in requested:
                oauth_results["antigravity"] = audit_antigravity_oauth(binary)

        report = {
            "schema": "panyaforge.v04.mac_studio_oauth_benchmark.v1",
            "binary": str(binary),
            "store_dir": str(store_dir) if args.keep_store else "<ephemeral>",
            "hardware": hw,
            "mcp_stdio_benchmark": mcp_results,
            "oauth_live_benchmarks": oauth_results,
        }
        print_summary(report)

        if args.out:
            out_path = Path(args.out).expanduser().resolve()
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Saved JSON report to: {out_path}")

        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
