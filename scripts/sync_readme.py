#!/usr/bin/env python3
"""Synchronize README.md (Thai) and README.en.md (English) with live codebase facts.

Pure Python 3.9+ standard library only (macOS, Linux, Windows; full Thai UTF-8).
Introspects Cargo.toml, package.json, src/, web/, scripts/, tests/, and docs/
to keep auto-managed marker blocks (`<!-- AUTO:NAME:START -->` ... `<!-- AUTO:NAME:END -->`)
accurate and deterministic.

Usage:
    python3 scripts/sync_readme.py          # Update README.md and README.en.md in place
    python3 scripts/sync_readme.py --check  # Exit 1 with diff if either README is stale
    python3 scripts/sync_readme.py --json   # Print introspected codebase facts as JSON
    python3 scripts/sync_readme.py --status # Print concise repository status summary
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_MARKERS = ("WHATS_NEW", "CLI_COMMANDS", "TECH_SPECS")

ENGINE_LABELS = {
    "vllm": "vLLM",
    "sglang": "SGLang",
    "tensorrt_llm": "TensorRT-LLM",
    "mlx": "MLX",
    "llama_cpp": "llama.cpp",
    "ollama": "Ollama",
    "exllama_v2": "ExLlamaV2",
    "onnx_genai": "ONNX GenAI",
    "openvino": "OpenVINO",
}

METHOD_LABELS = {
    "lora": "LoRA",
    "qlora": "QLoRA",
    "dora": "DoRA",
    "full": "Full",
}

BACKEND_LABELS = {
    "mlx": "MLX",
    "trl": "TRL",
    "unsloth": "Unsloth",
    "llama_factory": "LLaMA-Factory",
    "axolotl": "Axolotl",
    "torchtune": "torchtune",
    "verl": "veRL",
    "deepspeed": "DeepSpeed",
    "ms_swift": "MS-Swift",
}

CLIENT_LABELS = {
    "claude_code": "Claude Code",
    "claude_desktop": "Claude Desktop",
    "codex": "Codex",
    "gemini_cli": "Gemini CLI",
    "cursor": "Cursor",
    "windsurf": "Windsurf",
    "antigravity": "Antigravity",
    "zed": "Zed",
    "opencode": "OpenCode",
    "cline": "Cline",
    "roo_code": "Roo Code",
    "vscode_copilot": "VS Code Copilot",
}

CANONICAL_DEEP_DIVE_GUIDES = [
    ("docs/BEYOND_PAPER_ARCHITECTURE.md", "Beyond-Paper Architecture", "Beyond-Paper Architecture (Phases 1–50)"),
    ("docs/SECOND_BRAIN_MCP.md", "Second Brain & Universal MCP Hub", "Second Brain & MCP"),
    ("docs/HYBRID_RAG_AND_GRAPHRAG.md", "Hybrid RAG & Knowledge Graph (GraphRAG)", "Hybrid RAG & GraphRAG"),
    ("docs/VPS_AND_GUEST_TOKENS.md", "VPS Deployment & Scoped Guest Tokens", "VPS & Guest Tokens"),
    ("docs/BRAIN_TO_FINETUNE_BRIDGE.md", "Brain-to-Fine-Tune Bridge, RAGAS Eval & OpenAI Proxy", "Brain-to-Fine-Tune Bridge"),
    ("docs/ARCHITECTURE.md", "System Architecture", "System Architecture"),
    ("docs/MCP_AND_MIGRATION.md", "MCP & Zero-Data-Loss Migration", "MCP & Migration"),
    ("docs/PRE_POST_PROCESSING.md", "Pre/Post-Processing & Eval Lab", "Pre/Post-Processing"),
    ("docs/FINETUNING_GUIDE.md", "Fine-Tuning Guide", "Fine-Tuning"),
    ("docs/MULTI_PLATFORM_SERVING.md", "Multi-Platform Serving Guide", "Multi-Platform Serving"),
    ("docs/HUGGINGFACE_HUB.md", "HuggingFace Hub Guide", "HuggingFace Hub"),
]

CANONICAL_CORE_TH_GUIDES = [
    ("docs/brain.md", "คู่มือระบบความจำกลาง (Second Brain)", "Second Brain Guide (TH)"),
    ("docs/agents.md", "คู่มือการเชื่อมต่อ AI Agents", "Connecting AI Agents (TH)"),
    ("docs/conversations.md", "คู่มือการจัดเก็บ ค้นหา และส่งออกบทสนทนา", "Conversations & Export (TH)"),
    ("docs/corpus.md", "คู่มือการจัดการ Corpus และ License Gate", "Corpus & License Gate (TH)"),
    ("docs/vps.md", "คู่มือการติดตั้งบน VPS", "VPS Hosting Guide (TH)"),
]

KNOWN_CURATED_VERSIONS = {"0.6.1", "0.6.0", "0.5.0", "0.3.0"}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def strip_rust_test_module(src: str) -> str:
    """Return production Rust source before any top-level `#[cfg(test)] mod tests` block."""
    match = re.search(r"(?m)^#\[cfg\(test\)\]\s*\n\s*(?:pub\s+)?mod\s+\w+", src)
    return src[: match.start()] if match else src


def camel_to_kebab(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1-\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", s1).lower()


def extract_rust_brace_block(text: str, start_brace_idx: int) -> str:
    """Extract text inside Rust `{ ... }`, handling comments, strings, raw strings, and lifetimes."""
    depth = 1
    pos = start_brace_idx + 1
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "/" and pos + 1 < n and text[pos + 1] == "/":
            nl = text.find("\n", pos + 2)
            pos = n if nl == -1 else nl + 1
            continue
        if ch == "/" and pos + 1 < n and text[pos + 1] == "*":
            bdepth = 1
            pos += 2
            while pos < n and bdepth > 0:
                if text[pos] == "/" and pos + 1 < n and text[pos + 1] == "*":
                    bdepth += 1
                    pos += 2
                elif text[pos] == "*" and pos + 1 < n and text[pos + 1] == "/":
                    bdepth -= 1
                    pos += 2
                else:
                    pos += 1
            continue
        if ch == "r" and pos + 1 < n and text[pos + 1] in ("#", '"'):
            j = pos + 1
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == '"':
                closing = '"' + ("#" * hashes)
                end = text.find(closing, j + 1)
                pos = n if end == -1 else end + len(closing)
                continue
        if ch == '"':
            pos += 1
            while pos < n:
                if text[pos] == "\\":
                    pos += 2
                    continue
                if text[pos] == '"':
                    pos += 1
                    break
                pos += 1
            continue
        if ch == "'":
            if pos + 2 < n and text[pos + 1] != "\\" and text[pos + 2] == "'":
                pos += 3
                continue
            if pos + 1 < n and text[pos + 1] == "\\":
                end_q = text.find("'", pos + 2)
                if end_q != -1 and end_q - pos <= 12:
                    pos = end_q + 1
                    continue
            pos += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    return text[start_brace_idx + 1 : pos - 1]


def extract_js_brace_block(text: str, start_brace_idx: int) -> str:
    """Extract text inside JS `{ ... }`, handling comments and single/double/template strings."""
    depth = 1
    pos = start_brace_idx + 1
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "/" and pos + 1 < n and text[pos + 1] == "/":
            nl = text.find("\n", pos + 2)
            pos = n if nl == -1 else nl + 1
            continue
        if ch == "/" and pos + 1 < n and text[pos + 1] == "*":
            end = text.find("*/", pos + 2)
            pos = n if end == -1 else end + 2
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            pos += 1
            while pos < n:
                if text[pos] == "\\":
                    pos += 2
                    continue
                if text[pos] == quote:
                    pos += 1
                    break
                pos += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    return text[start_brace_idx + 1 : pos - 1]


def parse_rust_enum_variants(src: str, enum_name: str) -> list[str]:
    m = re.search(rf"\b(?:pub\s+)?enum\s+{re.escape(enum_name)}\s*\{{", src)
    if not m:
        return []
    body = extract_rust_brace_block(src, m.end() - 1)
    variants: list[str] = []
    depth = 0
    for line in body.splitlines():
        stripped = line.strip()
        if depth == 0 and stripped and not stripped.startswith(("//", "#")):
            vm = re.match(r"^([A-Z][A-Za-z0-9_]*)\b", stripped)
            if vm:
                variants.append(vm.group(1))
        depth += stripped.count("{") - stripped.count("}")
    return variants


def parse_cli_commands(main_rs: str) -> list[dict[str, str]]:
    prod = strip_rust_test_module(main_rs)
    m = re.search(r"\benum\s+Commands\s*\{", prod)
    if not m:
        return []
    body = extract_rust_brace_block(prod, m.end() - 1)
    commands: list[dict[str, str]] = []
    doc_lines: list[str] = []
    depth = 0
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if depth == 0:
            if line.startswith("///"):
                doc_lines.append(line[3:].strip())
            elif line.startswith("#["):
                pass
            elif not line or line.startswith("//"):
                if not line:
                    doc_lines = []
            else:
                vm = re.match(r"^([A-Z][A-Za-z0-9_]*)\b", line)
                if vm:
                    variant = vm.group(1)
                    commands.append(
                        {
                            "variant": variant,
                            "name": camel_to_kebab(variant),
                            "description": " ".join(doc_lines).strip(),
                        }
                    )
                    doc_lines = []
        depth += line.count("{") - line.count("}")
    return commands


def parse_cargo_metadata(cargo_toml: str) -> tuple[str, list[str]]:
    pkg_match = re.search(r"(?ms)^\[package\]\s*\n(.*?)(?=^\[|\Z)", cargo_toml)
    version = "0.0.0"
    if pkg_match:
        vm = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pkg_match.group(1))
        if vm:
            version = vm.group(1)
    dep_match = re.search(r"(?ms)^\[dependencies\]\s*\n(.*?)(?=^\[|\Z)", cargo_toml)
    deps: list[str] = []
    if dep_match:
        for line in dep_match.group(1).splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                deps.append(s.split("=", 1)[0].strip())
    return version, sorted(deps)


def parse_pyproject_version(pyproject_toml: str) -> str:
    vm = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject_toml)
    return vm.group(1) if vm else "0.0.0"


def parse_mcp_surface(repo_root: Path) -> dict[str, Any]:
    mcp_rs = strip_rust_test_module(read_text(repo_root / "src/mcp.rs"))
    m_core = re.search(r"pub fn tools_list\s*\([^)]*\)[^{]*\{", mcp_rs)
    core_tools: list[str] = []
    if m_core:
        body = extract_rust_brace_block(mcp_rs, m_core.end() - 1)
        core_tools = re.findall(r'"name"\s*:\s*"([^"]+)"', body)

    mcp_brain_rs = strip_rust_test_module(read_text(repo_root / "src/mcp_brain.rs"))
    m_brain = re.search(r"pub fn brain_tool_definitions\s*\([^)]*\)[^{]*\{", mcp_brain_rs)
    brain_tools: list[str] = []
    if m_brain:
        body = extract_rust_brace_block(mcp_brain_rs, m_brain.end() - 1)
        brain_tools = re.findall(r'"name"\s*:\s*"([^"]+)"', body)

    res_rs = strip_rust_test_module(read_text(repo_root / "src/mcp_resources.rs"))
    m_res = re.search(r"pub fn resources_list\s*\([^)]*\)[^{]*\{", res_rs)
    static_resources = (
        re.findall(r'"uri"\s*:\s*"([^"]+)"', extract_rust_brace_block(res_rs, m_res.end() - 1))
        if m_res
        else []
    )
    m_tmpl = re.search(r"pub fn resource_templates_list\s*\([^)]*\)[^{]*\{", res_rs)
    resource_templates = (
        re.findall(
            r'"uriTemplate"\s*:\s*"([^"]+)"', extract_rust_brace_block(res_rs, m_tmpl.end() - 1)
        )
        if m_tmpl
        else []
    )

    prompts_rs = strip_rust_test_module(read_text(repo_root / "src/mcp_prompts.rs"))
    prompt_consts = dict(
        re.findall(r'(?m)^const\s+(PROMPT_[A-Z0-9_]+)\s*:\s*&str\s*=\s*"([^"]+)"\s*;', prompts_rs)
    )
    m_pr = re.search(r"pub fn prompts_list\s*\([^)]*\)[^{]*\{", prompts_rs)
    prompts: list[str] = []
    if m_pr:
        body = extract_rust_brace_block(prompts_rs, m_pr.end() - 1)
        for const_name in re.findall(r'"name"\s*:\s*(PROMPT_[A-Z0-9_]+)', body):
            prompts.append(prompt_consts.get(const_name, const_name))
        if not prompts:
            prompts = list(prompt_consts.values())

    return {
        "core_tools_count": len(core_tools),
        "brain_tools_count": len(brain_tools),
        "total_tools_count": len(core_tools) + len(brain_tools),
        "static_resources_count": len(static_resources),
        "resource_templates_count": len(resource_templates),
        "prompts_count": len(prompts),
        "core_tools": core_tools,
        "brain_tools": brain_tools,
        "prompts": prompts,
    }


def parse_proxy_models(repo_root: Path) -> dict[str, Any]:
    proxy_rs = strip_rust_test_module(read_text(repo_root / "src/bridge/proxy.rs"))
    m = re.search(r"pub fn list_proxy_models\s*\([^)]*\)[^{]*\{", proxy_rs)
    models: list[dict[str, str]] = []
    if m:
        body = extract_rust_brace_block(proxy_rs, m.end() - 1)
        vm = re.search(r"let\s+virtual_models\s*=\s*\[(.*?)\];", body, re.S)
        if vm:
            for model_id, mode, desc in re.findall(
                r'\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,?\s*\)', vm.group(1)
            ):
                models.append({"id": model_id, "mode": mode, "description": desc})
    emb_m = re.search(r'DEFAULT_EMBEDDING_MODEL\s*:\s*&str\s*=\s*"([^"]+)"', proxy_rs)
    return {
        "virtual_models": models,
        "virtual_models_count": len(models),
        "embedding_model": emb_m.group(1) if emb_m else "panyaforge-local-hash-256",
    }


def parse_install_clients(repo_root: Path) -> dict[str, Any]:
    inst_rs = strip_rust_test_module(read_text(repo_root / "src/install.rs"))
    m_det = re.search(r"pub fn detect_all_mcp_clients\s*\([^)]*\)[^{]*\{", inst_rs)
    auto_connect = (
        re.findall(
            r'\bclient_id\s*:\s*"([^"]+)"', extract_rust_brace_block(inst_rs, m_det.end() - 1)
        )
        if m_det
        else []
    )
    m_cfg = re.search(r"pub fn generate_mcp_client_configs\s*\([^)]*\)[^{]*\{", inst_rs)
    cfg_ids: list[str] = []
    cfg_names: list[str] = []
    if m_cfg:
        body = extract_rust_brace_block(inst_rs, m_cfg.end() - 1)
        cfg_ids = re.findall(r'\bclient_id\s*:\s*"([^"]+)"', body)
        cfg_names = re.findall(r'\bname\s*:\s*"([^"]+)"', body)
    return {
        "auto_connect_ids": auto_connect,
        "auto_connect_count": len(auto_connect),
        "auto_connect_labels": [CLIENT_LABELS.get(c, c) for c in auto_connect],
        "config_ids": cfg_ids,
        "config_names": cfg_names,
        "config_count": len(cfg_ids),
    }


def parse_types_foundry(repo_root: Path) -> dict[str, Any]:
    types_rs = strip_rust_test_module(read_text(repo_root / "src/types.rs"))

    def snake_list(enum_name: str) -> list[str]:
        return [
            re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", v).lower()
            for v in parse_rust_enum_variants(types_rs, enum_name)
        ]

    # Normalize special serde rename ("OpenVino" -> "openvino", "DeepSpeed" -> "deepspeed")
    paradigms = snake_list("FinetuneParadigm")
    methods = snake_list("FinetuneMethod")
    backends = [
        "deepspeed" if b == "deep_speed" else b for b in snake_list("FinetuneBackend")
    ]
    engines = [
        "openvino" if e == "open_vino" else e for e in snake_list("DeployEngine")
    ]

    return {
        "paradigms": paradigms,
        "paradigms_count": len(paradigms),
        "methods": methods,
        "methods_count": len(methods),
        "method_labels": [METHOD_LABELS.get(m, m) for m in methods],
        "backends": backends,
        "backends_count": len(backends),
        "backend_labels": [BACKEND_LABELS.get(b, b) for b in backends],
        "deploy_engines": engines,
        "deploy_engines_count": len(engines),
        "deploy_engine_labels": [ENGINE_LABELS.get(e, e) for e in engines],
    }


def parse_http_routes_count(repo_root: Path) -> int:
    total = 0
    route_files = sorted((repo_root / "src/server").glob("*.rs"))
    mcp_http = repo_root / "src/mcp_http.rs"
    if mcp_http.exists():
        route_files.append(mcp_http)
    for path in route_files:
        prod = strip_rust_test_module(read_text(path))
        total += len(re.findall(r'\.route\(\s*"[^"]+"', prod))
    return total


def parse_crosslingual_groups(repo_root: Path) -> int:
    xl_path = repo_root / "src/rag/crosslingual.rs"
    if not xl_path.exists():
        return 0
    prod = strip_rust_test_module(read_text(xl_path))
    return len(re.findall(r"(?m)^\s*ConceptGroup\s*\{", prod))


def count_js_object_keys(js_src: str, key_name: str) -> int:
    m = re.search(rf"(?m)^\s*{re.escape(key_name)}\s*:\s*\{{", js_src)
    if not m:
        return 0
    body = extract_js_brace_block(js_src, m.end() - 1)
    return len(
        re.findall(r"""(?m)^\s*(?:'[^']+'|"[^"]+"|[A-Za-z0-9_.$ -]+)\s*:""", body)
    )


def parse_web_studio(repo_root: Path) -> dict[str, Any]:
    web_dir = repo_root / "web"
    js_modules = sorted(p.name for p in web_dir.glob("*.js")) if web_dir.exists() else []
    i18n_path = web_dir / "i18n.js"
    en_keys = th_keys = 0
    if i18n_path.exists():
        i18n_src = read_text(i18n_path)
        en_keys = count_js_object_keys(i18n_src, "en")
        th_keys = count_js_object_keys(i18n_src, "th")
    return {
        "js_modules": js_modules,
        "js_modules_count": len(js_modules),
        "i18n_en_keys": en_keys,
        "i18n_th_keys": th_keys,
        "i18n_parity": en_keys > 0 and en_keys == th_keys,
    }


def parse_benchmark_meta(repo_root: Path) -> dict[str, Any]:
    bench_path = repo_root / "src/bridge/benchmark.rs"
    if not bench_path.exists():
        return {"architectures_count": 0, "categories_count": 0}
    prod = strip_rust_test_module(read_text(bench_path))
    archs = parse_rust_enum_variants(prod, "BenchmarkArchitecture")
    cats = parse_rust_enum_variants(prod, "BenchmarkCategory")
    return {
        "architectures": archs,
        "architectures_count": len(archs),
        "categories": cats,
        "categories_count": len(cats),
    }


def parse_docs_guides(repo_root: Path) -> dict[str, list[dict[str, str]]]:
    docs_dir = repo_root / "docs"
    if not docs_dir.exists():
        return {"deep_dive": [], "core_th": [], "extra": []}

    available: dict[str, str] = {}
    for p in sorted(docs_dir.glob("*.md")):
        if "DRAFT" in p.name.upper():
            continue
        rel = f"docs/{p.name}"
        heading = p.stem.replace("_", " ").title()
        for line in read_text(p).splitlines():
            s = line.strip()
            if s.startswith("# "):
                heading = s[2:].strip()
                break
        available[rel] = heading

    seen: set[str] = set()
    deep_dive: list[dict[str, str]] = []
    for rel, th_label, en_label in CANONICAL_DEEP_DIVE_GUIDES:
        if rel in available:
            seen.add(rel)
            deep_dive.append({"path": rel, "th": th_label, "en": en_label})

    core_th: list[dict[str, str]] = []
    for rel, th_label, en_label in CANONICAL_CORE_TH_GUIDES:
        if rel in available:
            seen.add(rel)
            core_th.append({"path": rel, "th": th_label, "en": en_label})

    extra: list[dict[str, str]] = []
    for rel, heading in sorted(available.items()):
        if rel not in seen:
            extra.append({"path": rel, "th": heading, "en": heading})

    return {"deep_dive": deep_dive, "core_th": core_th, "extra": extra}


def detect_capabilities(repo_root: Path) -> dict[str, bool]:
    def has_text(rel: str, needle: str) -> bool:
        p = repo_root / rel
        return p.exists() and needle in read_text(p)

    return {
        "video_skill": (repo_root / "src/brain/video_skill.rs").exists(),
        "paxa_bridge": (repo_root / "bridges/paxa_bridge.py").exists(),
        "self_updater": (repo_root / "src/updater.rs").exists(),
        "kvcache_packer": has_text("src/bridge/proxy.rs", '"panyaforge-kvcache"'),
        "concept_lineage": (repo_root / "src/graphrag/concept_lineage.rs").exists(),
        "memshift_repair": has_text("src/brain/types.rs", "enum RepairState"),
        "flexamem_timeline": has_text("src/rag/budget.rs", "include_timeline"),
        "abstention_gate": has_text("src/rag/retriever.rs", "calibrate_retrieval_evidence"),
        "memleak_forgetting": has_text("src/brain/memory.rs", "scan_correlated_leaks_scoped"),
        "secom_texttiling": has_text("src/brain/chunker.rs", "segment_session_by_topic"),
        "cloud_auto_bootstrap": has_text("scripts/panyaforge_mcp.sh", "verify_sha256_file"),
        "jetski_collector": has_text("src/collect/mod.rs", "jetski"),
        "cursor_delta_sync": has_text("src/brain/sync_bundle.rs", "since_cursor"),
        "crosslingual_bridge": (repo_root / "src/rag/crosslingual.rs").exists(),
        "temporal_time_travel": has_text("src/brain/types.rs", "valid_until"),
        "self_healing_engine": (repo_root / "src/brain/heal.rs").exists(),
        "web_telemetry_panel": (repo_root / "web/studio_telemetry.js").exists(),
        "security_host_guard": has_text("src/server/mod.rs", "localhost_host_guard"),
    }


def collect_unlisted_release_commits(repo_root: Path, version: str) -> list[str]:
    """For future versions not yet in curated highlights, read feat/security commits since previous tag."""
    if version in KNOWN_CURATED_VERSIONS:
        return []
    try:
        tags_res = subprocess.run(
            ["git", "tag", "--sort=-v:refname", "v*"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        tags = [t.strip() for t in tags_res.stdout.splitlines() if t.strip()]
        current_tag = f"v{version}"
        prev_tag = next((t for t in tags if t != current_tag), None)
        rev_range = f"{prev_tag}..HEAD" if prev_tag else "HEAD~15..HEAD"
        log_res = subprocess.run(
            ["git", "log", rev_range, "--no-merges", "--pretty=format:%s"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        commits: list[str] = []
        for subject in log_res.stdout.splitlines():
            s = subject.strip()
            if not s or s.startswith(("chore(deps)", "chore(release)", "docs(readme)")):
                continue
            commits.append(s)
        return commits[:8]
    except OSError:
        return []


def collect_repo_facts(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    cargo_version, rust_crates = parse_cargo_metadata(read_text(repo_root / "Cargo.toml"))
    pkg_json = json.loads(read_text(repo_root / "package.json"))
    pkg_version = str(pkg_json.get("version", "0.0.0"))
    pyproject_path = repo_root / "pyproject.toml"
    py_compat_version = (
        parse_pyproject_version(read_text(pyproject_path)) if pyproject_path.exists() else "0.0.0"
    )

    rust_src_files = sorted((repo_root / "src").rglob("*.rs"))
    rust_test_suites = sorted((repo_root / "tests").glob("*.rs"))
    cli_commands = parse_cli_commands(read_text(repo_root / "src/main.rs"))
    mcp = parse_mcp_surface(repo_root)
    proxy = parse_proxy_models(repo_root)
    clients = parse_install_clients(repo_root)
    foundry = parse_types_foundry(repo_root)
    http_routes_count = parse_http_routes_count(repo_root)
    crosslingual_groups = parse_crosslingual_groups(repo_root)
    web_studio = parse_web_studio(repo_root)
    benchmark = parse_benchmark_meta(repo_root)
    docs_guides = parse_docs_guides(repo_root)
    capabilities = detect_capabilities(repo_root)
    total_guides = (
        len(docs_guides["deep_dive"]) + len(docs_guides["core_th"]) + len(docs_guides["extra"])
    )

    return {
        "version": cargo_version,
        "package_json_version": pkg_version,
        "version_parity": cargo_version == pkg_version,
        "python_compat_version": py_compat_version,
        "rust_crates": rust_crates,
        "rust_crates_count": len(rust_crates),
        "rust_source_files_count": len(rust_src_files),
        "rust_test_suites_count": len(rust_test_suites),
        "cli_commands": cli_commands,
        "cli_commands_count": len(cli_commands),
        "mcp": mcp,
        "proxy": proxy,
        "clients": clients,
        "foundry": foundry,
        "http_routes_count": http_routes_count,
        "crosslingual_groups_count": crosslingual_groups,
        "web_studio": web_studio,
        "benchmark": benchmark,
        "docs_guides": docs_guides,
        "docs_guides_count": total_guides,
        "capabilities": capabilities,
        "unlisted_release_commits": collect_unlisted_release_commits(repo_root, cargo_version),
    }


def render_th_whats_new(facts: dict[str, Any]) -> str:
    ver = facts["version"]
    xl = facts["crosslingual_groups_count"]
    i18n_th = facts["web_studio"]["i18n_th_keys"]
    i18n_en = facts["web_studio"]["i18n_en_keys"]
    caps = facts["capabilities"]

    lines: list[str] = []
    if ver not in KNOWN_CURATED_VERSIONS:
        lines.append(f"## สรุปการเปลี่ยนแปลงในรุ่น `v{ver}`")
        lines.append("")
        commits = facts.get("unlisted_release_commits") or []
        if commits:
            for c in commits:
                lines.append(f"- {c}")
        else:
            lines.append(
                f"- อัปเดตรุ่นเป็น `v{ver}` (ตรวจสอบจากซอร์สโค้ดโดยอัตโนมัติ: "
                f"{facts['mcp']['total_tools_count']} MCP Tools · "
                f"{facts['proxy']['virtual_models_count']} OpenAI Proxy Models · "
                f"{facts['cli_commands_count']} CLI Commands · "
                f"{facts['http_routes_count']} HTTP Routes)"
            )
        lines.append("")
        lines.append("### ความสามารถสำคัญตั้งแต่รุ่น `v0.6.0`")
        lines.append("")
    else:
        lines.append(
            f"## สรุปการเปลี่ยนแปลงในรุ่น `v{ver}`: Cloud Delta Sync, การค้นหาข้ามภาษา EN↔TH, Self-Healing และ Live Telemetry"
        )
        lines.append("")
        if ver == "0.6.1":
            lines.append(
                "- **การปรับปรุงประสิทธิภาพและระบบเอกสารอัตโนมัติในรุ่น `v0.6.1`:** "
                "เพิ่มความเร็วการรันชุดทดสอบเปรียบเทียบ 8 สถาปัตยกรรมขึ้น **3.58 เท่า** ด้วยการประเมินแบบขนานผ่าน `rayon` "
                "(ยังคงผลคะแนนและค่า SHA-256 fingerprint เดิมทุกประการ), "
                "เพิ่มระบบปรับปรุงเนื้อหา `README.md` และ `README.en.md` ให้สอดคล้องกับซอร์สโค้ดโดยอัตโนมัติ (`scripts/sync_readme.py` และ GitHub Actions), "
                "และปรับโครงสร้าง Rust CI (`[profile.ci-test]`, `lld` และ PR path scoping) เพื่อลดระยะเวลาการทำงานของชุดทดสอบอัตโนมัติ"
            )

    if caps["cloud_auto_bootstrap"] or caps["cursor_delta_sync"]:
        lines.append(
            "- **การซิงก์ความจำข้ามเครื่องและระบบติดตั้งอัตโนมัติ (Cursor Delta Sync & Auto-Bootstrap):** "
            "รองรับการซิงก์ข้อมูลความจำแบบเพิ่มส่วนด้วย cursor (`POST /api/brain/sync/delta` และ MCP `panyaforge_sync_bundle`) "
            "พร้อมตรวจสอบความถูกต้องด้วย SHA-256, กรองข้อมูลความลับโดยอัตโนมัติ, รวบรวมประวัติบทสนทนาจาก Antigravity/Jetski (`src/collect/mod.rs`) "
            "และมีสคริปต์ `scripts/panyaforge_mcp.sh` สำหรับดาวน์โหลดไบนารีพร้อมตรวจสอบ `SHA256SUMS.txt` แบบ fail-closed"
        )
    if caps["crosslingual_bridge"] or caps["temporal_time_travel"]:
        lines.append(
            f"- **การค้นหาข้ามภาษาไทย↔อังกฤษ ({xl} กลุ่มแนวคิด) และการสืบค้นตามช่วงเวลา (`as_of`):** "
            "รองรับการค้นหาข้อมูลระหว่างภาษาไทยและภาษาอังกฤษผ่านดัชนีแนวคิด `xl:<concept>` ที่พัฒนาด้วย Rust ล้วนในระดับต่ำกว่ามิลลิวินาที, "
            "ค้นหาบริการ embedding ภายในเครื่องโดยอัตโนมัติ (Ollama / LM Studio / vLLM) และตรวจสอบสถานะข้อมูล ณ จุดเวลาที่ต้องการผ่าน `valid_from`, `valid_until` และ `as_of`"
        )
    if caps["self_healing_engine"]:
        lines.append(
            "- **ระบบประเมินสุขภาพและบำรุงรักษาความจำอัตโนมัติ (Zero-LLM Self-Healing Engine):** "
            "คำนวณคะแนนความสมบูรณ์ของคลังความจำ `0–100` (ระดับ `A–F`), ตรวจสอบรายการที่อ้างอิงข้อมูลล้าสมัย (MemShift Repair Briefs), "
            "ตรวจจับข้อมูลที่ขัดแย้งกันทั้งภาษาไทยและภาษาอังกฤษ, รวมรายการซ้ำโดยสงวนกฎหลัก บันทึกที่ปักหมุด และรายการ `Falsified`, "
            "ล้างรายการที่หมดอายุ TTL และกำหนดโหมด `dry_run=true` (ไม่แก้ไขข้อมูลบนดิสก์) เป็นค่าเริ่มต้นผ่าน `POST /api/brain/heal`"
        )
    if caps["web_telemetry_panel"]:
        lines.append(
            f"- **ส่วนติดต่อผู้ใช้ Studio (โหมด Simple/Pro), แผง Live Telemetry และระบบอัปเดตอัตโนมัติ:** "
            f"จัดวางโหมด Simple ให้ใช้งานได้ชัดเจนด้วยคำสั่งหลัก 3 รายการ และสามารถสลับเป็นโหมด Pro เพื่อดูคะแนนสุขภาพคลังความจำ, อัตรา KV-cache hit ratio, "
            f"รายการซ่อมแซมความจำ MemShift รวมถึงอัปเดตเวอร์ชันจาก GitHub Releases (`panyaforge update`) พร้อมรองรับทั้งภาษาไทยและภาษาอังกฤษครบถ้วน ({i18n_th}/{i18n_en} คีย์)"
        )

    lines.extend(
        [
            "",
            "<details>",
            "<summary>รายละเอียดความสามารถจากรุ่นก่อนหน้า (<code>v0.5.0</code> ระบบบำรุงรักษาความจำ / KV-Cache / Self-Updater และ <code>v0.3.0</code> Video-to-Skill &amp; การจัดระดับทักษะ)</summary>",
            "",
            "### รุ่น `v0.5.0` (และแกนหลัก `v0.4` KV-Cache & Concept Lineage)",
            "- **MemShift Stale Detection & Typed Repair:** ตรวจสอบบันทึกความจำที่อ้างอิงกฎหรือข้อมูลเดิมแบบ read-only และสั่งซ่อมแซมโดยระบุประเภทการเปลี่ยนแปลงอย่างชัดเจน",
            "- **FlexA-Mem Timeline-of-Notes & Scoped Raw Expansion:** สรุปบริบทเป็นลำดับเวลาเพื่อลดการใช้โทเค็น และขยายอ่านบันทึกต้นฉบับเฉพาะรายการที่ได้รับอนุญาตในขอบเขต",
            "- **LongMemEval Abstention Gate & EN/TH Calendar Anchoring:** งดตอบเมื่อหลักฐานไม่เพียงพอ (`[ABSTAIN_GUARD]`) และผูกคำระบุเวลาสัมพัทธ์ทั้งภาษาไทยและภาษาอังกฤษเป็นวันที่มาตรฐาน ISO โดยไม่แก้ไขข้อความต้นฉบับ",
            "- **MemLeak Selective Forgetting & SeCom Bilingual TextTiling:** ตรวจสอบและลบข้อมูลที่อาจเชื่อมโยงต่อเนื่องจากการลบความจำ พร้อมแบ่งส่วนบทสนทนาหลายหัวข้อโดยอัตโนมัติ",
            "- **KV-Cache-Stable Context Packer (`panyaforge-kvcache`), Concept Lineage และ Self-Updater:** จัดโครงสร้าง prefix ให้คงที่เพื่อเพิ่มประสิทธิภาพ KV-cache, บันทึกแนวทางที่พิสูจน์แล้วว่าไม่ถูกต้อง (`Falsified`) เพื่อป้องกันการทดลองซ้ำ และรองรับการอัปเดตไบนารีที่ตรวจสอบ SHA-256 ผ่าน `panyaforge update`",
            "",
            "### รุ่น `v0.3.0`: Video-to-Skill และการจัดระดับทักษะตามหลักฐานการใช้งาน",
            "- **การสกัดขั้นตอนจากวิดีโอเป็น `SKILL.md`:** รองรับการนำเข้าจากคำบรรยาย YouTube (`--yes`), ไฟล์ SRT/WebVTT, ข้อความถอดเสียง หรือการคัดเลือกเฟรมภาพในหน่วยความจำผ่านเบราว์เซอร์โดยไม่เขียนไฟล์ภาพดิบลงดิสก์ สามารถใช้โมเดล AI ที่เชื่อมต่ออยู่หรือ **Paxa** (`bridges/paxa_bridge.py`)",
            "- **การจัดระดับทักษะ Living Cortex (`Lv.0–Lv.3`):** กักกันคำสั่งที่อาจไม่ปลอดภัยในระดับ `Lv.0`, ฉบับร่างจากแหล่งภายนอกระดับ `Lv.1` (`0.6x`), ขั้นตอนมาตรฐานที่เชื่อถือได้ระดับ `Lv.2` (`1.0x`) และระดับ `Lv.3` ที่ผ่านการตรวจสอบจากการใช้งานจริงผ่านสถานะ `✓ Worked` / `✗ Outdated`",
            "",
            "</details>",
        ]
    )
    return "\n".join(lines)


def render_en_whats_new(facts: dict[str, Any]) -> str:
    ver = facts["version"]
    xl = facts["crosslingual_groups_count"]
    i18n_en = facts["web_studio"]["i18n_en_keys"]
    i18n_th = facts["web_studio"]["i18n_th_keys"]
    caps = facts["capabilities"]

    lines: list[str] = []
    if ver not in KNOWN_CURATED_VERSIONS:
        lines.append(f"## Release Notes: `v{ver}`")
        lines.append("")
        commits = facts.get("unlisted_release_commits") or []
        if commits:
            for c in commits:
                lines.append(f"- {c}")
        else:
            lines.append(
                f"- Updated to `v{ver}` (verified from source: "
                f"{facts['mcp']['total_tools_count']} MCP Tools · "
                f"{facts['proxy']['virtual_models_count']} OpenAI Proxy Models · "
                f"{facts['cli_commands_count']} CLI Commands · "
                f"{facts['http_routes_count']} HTTP Routes)"
            )
        lines.append("")
        lines.append("### Key Capabilities Since `v0.6.0`")
        lines.append("")
    else:
        lines.append(
            f"## Release Summary (`v{ver}`): Cloud Delta Sync, EN↔TH Cross-Lingual Retrieval, Self-Healing & Live Telemetry"
        )
        lines.append("")
        if ver == "0.6.1":
            lines.append(
                "- **Performance & Documentation Automation (`v0.6.1`):** "
                "**3.58x** faster 8-architecture benchmark execution via deterministic `rayon` parallel case evaluation "
                "(preserving identical metrics and SHA-256 fingerprint), "
                "automated bilingual source-to-README synchronization (`scripts/sync_readme.py` and GitHub Actions), "
                "and streamlined Rust CI (`[profile.ci-test]`, `lld`, and PR path scoping) to reduce build and test latency."
            )

    if caps["cloud_auto_bootstrap"] or caps["cursor_delta_sync"]:
        lines.append(
            "- **Multi-Machine Memory Synchronization & Bootstrap (Cursor Delta Sync):** "
            "Incremental cursor-based synchronization (`POST /api/brain/sync/delta` and MCP `panyaforge_sync_bundle`) "
            "with SHA-256 integrity verification, automatic secret redaction, Antigravity/Jetski transcript ingestion (`src/collect/mod.rs`), "
            "and fail-closed binary bootstrapping (`scripts/panyaforge_mcp.sh` verified against `SHA256SUMS.txt`)."
        )
    if caps["crosslingual_bridge"] or caps["temporal_time_travel"]:
        lines.append(
            f"- **EN↔TH Cross-Lingual Retrieval ({xl} Concept Groups) & Bi-Temporal Queries (`as_of`):** "
            "Sub-millisecond pure-Rust `xl:<concept>` concept indexing, loopback-only local embedding endpoint discovery "
            "(Ollama, LM Studio, vLLM), and point-in-time historical retrieval via `valid_from`, `valid_until`, and `as_of`."
        )
    if caps["self_healing_engine"]:
        lines.append(
            "- **Deterministic Health Audit & Self-Healing Engine (Zero-LLM):** "
            "Deterministic `0–100` integrity score (`A–F` grade), MemShift stale-dependency repair briefs with live upstream excerpts, "
            "bilingual EN/TH contradiction detection, near-duplicate compaction that preserves standing rules, pinned records, and `Falsified` records, "
            "TTL expiration cleanup, and read-only `dry_run=true` audits by default (`POST /api/brain/heal`)."
        )
    if caps["web_telemetry_panel"]:
        lines.append(
            f"- **Simple/Pro Studio Interface, Live Telemetry & Verified Self-Updater:** "
            f"Focused 3-action Simple mode paired with a Pro-mode Telemetry and Maintenance panel (health score, observed KV-cache hit ratio, MemShift repair queue), "
            f"SHA-256-verified GitHub Release updates (`panyaforge update`), and full EN↔TH localization parity ({i18n_en}/{i18n_th} keys)."
        )

    lines.extend(
        [
            "",
            "<details>",
            "<summary>Earlier release milestones (<code>v0.5.0</code> Memory Maintenance / KV-Cache / Self-Updater and <code>v0.3.0</code> Video-to-Skill &amp; Skill Tiers)</summary>",
            "",
            "### `v0.5.0` (with `v0.4` KV-Cache & Concept Lineage Core)",
            "- **MemShift Stale Detection & Typed Repair:** Read-only dependency drift detection with cycle-safe cascade invalidation and explicit typed repair.",
            "- **FlexA-Mem Timeline-of-Notes & Scoped Raw Expansion:** Compact chronological headers in KV-cache-stable Stratum 1 with fail-closed scoped expansion into Stratum 2.",
            "- **LongMemEval Abstention Gate & EN/TH Calendar Anchoring:** Calibrated abstention (`[ABSTAIN_GUARD]`) when supporting evidence is insufficient, paired with non-destructive EN/TH relative-date ISO anchoring.",
            "- **MemLeak Selective Forgetting & SeCom Bilingual TextTiling:** Correlated leak scanning across derived, summary, and overlap channels, plus automatic multi-topic conversation segmentation.",
            "- **KV-Cache-Stable Context Packer (`panyaforge-kvcache`), Concept Lineage & Self-Updater:** Prefix-stable context strata, `Falsified` records to avoid repeating disproven approaches, and SHA-256-verified updates via `panyaforge update`.",
            "",
            "### `v0.3.0`: Video-to-Skill & Evidence-Gated Skill Tiers",
            "- **In-Memory Video Distillation:** Convert YouTube captions (`--yes`), SRT/WebVTT subtitles, transcripts, or in-memory browser keyframes into `SKILL.md` procedures without writing raw image frames to disk, using a connected MCP/local model or **Paxa** (`bridges/paxa_bridge.py`).",
            "- **Evidence-Gated Skill Tiers (`Lv.0–Lv.3`):** Quarantined safety tier (`Lv.0`), unverified external draft (`Lv.1`, `0.6x`), trusted procedure (`Lv.2`, `1.0x`), and execution-verified tier (`Lv.3`) updated via `✓ Worked` / `✗ Outdated` feedback.",
            "",
            "</details>",
        ]
    )
    return "\n".join(lines)


def render_cli_section(facts: dict[str, Any], lang: str) -> str:
    cmds = facts["cli_commands"]
    count = facts["cli_commands_count"]
    if lang == "th":
        lines = [
            "```bash",
            "panyaforge                               # เปิด PanyaForge Studio พร้อมเซิร์ฟเวอร์ MCP (/mcp) และ OpenAI API (/v1)",
            "panyaforge install --all-clients         # เชื่อมต่อเซิร์ฟเวอร์ MCP กับแอปพลิเคชัน AI ที่ตรวจพบในเครื่อง",
            "panyaforge collect                       # รวบรวมประวัติบทสนทนาจาก Claude / Codex / Cursor / Gemini / Antigravity",
            'panyaforge search "docker compose"       # ค้นหาข้ามบทสนทนา บันทึก และซอร์สโค้ด',
            'panyaforge rag query "ราคาล่าสุด" --mode hybrid   # สืบค้นแบบ Hybrid RAG, GraphRAG และข้ามภาษา EN↔TH',
            "panyaforge doctor                        # ตรวจสอบความพร้อมของระบบและสถานะการเชื่อมต่อทั้งหมด",
            "panyaforge update --check                # ตรวจสอบหรืออัปเดตจาก GitHub Releases ล่าสุด (ยืนยัน SHA-256)",
            "```",
            "",
            "<details>",
            f"<summary>รายการคำสั่ง CLI ทั้งหมด {count} คำสั่ง (ซิงก์อัตโนมัติจาก <code>src/main.rs</code>)</summary>",
            "",
            "| คำสั่ง | คำอธิบาย |",
            "| --- | --- |",
        ]
    else:
        lines = [
            "```bash",
            "panyaforge                               # Launch Studio Web UI, MCP (/mcp), and OpenAI API (/v1)",
            "panyaforge install --all-clients         # Configure MCP for all detected local AI clients",
            "panyaforge collect                       # Ingest local AI transcripts (Claude, Codex, Cursor, Gemini, Antigravity)",
            'panyaforge search "docker compose"       # Search across conversations, notes, and code',
            'panyaforge rag query "latest pricing" --mode hybrid  # Hybrid RAG, GraphRAG, and EN↔TH retrieval',
            "panyaforge doctor                        # Inspect environment health and MCP/API connectivity",
            "panyaforge update --check                # Check for or install SHA-256-verified GitHub Releases",
            "```",
            "",
            "<details>",
            f"<summary>Complete reference of all {count} CLI subcommands (auto-synced from <code>src/main.rs</code>)</summary>",
            "",
            "| Command | Description |",
            "| --- | --- |",
        ]

    for cmd in cmds:
        desc = cmd["description"].replace("|", "\\|")
        lines.append(f"| `panyaforge {cmd['name']}` | {desc} |")
    lines.extend(["", "</details>"])
    return "\n".join(lines)


def render_tech_specs(facts: dict[str, Any], lang: str) -> str:
    ver = facts["version"]
    mcp = facts["mcp"]
    proxy = facts["proxy"]
    clients = facts["clients"]
    foundry = facts["foundry"]
    web = facts["web_studio"]
    xl = facts["crosslingual_groups_count"]
    routes = facts["http_routes_count"]
    cmds_count = facts["cli_commands_count"]
    test_suites = facts["rust_test_suites_count"]
    crates = facts["rust_crates_count"]
    guides_count = facts["docs_guides_count"]
    guides = facts["docs_guides"]

    proxy_ids = ", ".join(f"`{m['id']}`" for m in proxy["virtual_models"])
    engine_list = ", ".join(foundry["deploy_engine_labels"])
    method_list = ", ".join(foundry["method_labels"])
    backend_list = ", ".join(foundry["backend_labels"])
    client_auto = ", ".join(clients["auto_connect_labels"])

    if lang == "th":
        lines = [
            "<details>",
            (
                f"<summary>สำหรับนักพัฒนาและรายละเอียดเชิงเทคนิค "
                f"(<code>v{ver}</code> · {mcp['total_tools_count']} MCP Tools · "
                f"{proxy['virtual_models_count']} OpenAI Models · "
                f"{foundry['paradigms_count']} Fine-Tuning · "
                f"{foundry['deploy_engines_count']} Serving Engines · "
                f"คู่มือ {guides_count} ฉบับ)</summary>"
            ),
            "",
            "### ข้อมูลจำเพาะจากซอร์สโค้ดปัจจุบัน (ซิงก์อัตโนมัติ)",
            "",
            "| รายการ | ข้อมูลที่ตรวจสอบจากซอร์สโค้ด |",
            "| --- | --- |",
            f"| **เวอร์ชันปัจจุบัน** | `v{ver}` (`Cargo.toml` และ `package.json`, ใช้ {crates} Rust runtime crates) |",
            f"| **MCP Surface** | **{mcp['total_tools_count']} Tools** ({mcp['core_tools_count']} core + {mcp['brain_tools_count']} brain) · **{mcp['static_resources_count']} Static Resources** (+{mcp['resource_templates_count']} URI Templates) · **{mcp['prompts_count']} Prompts** |",
            f"| **OpenAI-Compatible Proxy** | **{proxy['virtual_models_count']} Virtual Models** ({proxy_ids}) + `{proxy['embedding_model']}` |",
            f"| **AI Clients ที่รองรับ** | **{clients['auto_connect_count']} ไคลเอนต์แบบเชื่อมต่ออัตโนมัติ** ({client_auto}) · **{clients['config_count']} ไคลเอนต์ผ่าน `mcp-config`** |",
            f"| **CLI & HTTP API** | **{cmds_count} CLI Subcommands** · **{routes} HTTP/SSE/MCP Routes** |",
            f"| **Cross-Lingual & Web Studio** | **{xl} กลุ่มแนวคิด EN↔TH** (`xl:<concept>`) · **{web['js_modules_count']} Web Studio JS Modules** · **{web['i18n_th_keys']}/{web['i18n_en_keys']} คีย์ภาษา TH↔EN** |",
            f"| **Model Foundry** | **{foundry['paradigms_count']} Fine-Tuning Paradigms** ({method_list} · {foundry['backends_count']} Backends: {backend_list}) · **{foundry['deploy_engines_count']} Serving Engines** ({engine_list}) |",
            f"| **ชุดทดสอบอัตโนมัติ** | **{test_suites} Rust Integration Suites** (`tests/*.rs`) และชุดทดสอบ Python/Node ด้านความปลอดภัยและความเข้ากันได้ |",
            "",
            "### ภาพรวมสถาปัตยกรรมภายในไบนารี Rust",
            "- **Second Brain & Neuro-Hippocampal GraphRAG:** Bipartite Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Bi-Temporal `valid_from`/`valid_until`/`as_of` Time-Travel, Hebbian Plasticity (LTP/LTD + Ebbinghaus decay), Wave-2 Inhibitory PPR, Prospective Prefetch, Deterministic Citation Verifier และ AST Code Impact",
            f"- **v0.4–v0.6 Memory Maintenance, Cross-Lingual & Self-Healing:** KV-Cache-Stable Stratified Packer (`panyaforge-kvcache`), Surprise-Gated Memory & Concept Lineage (`Falsified` records), MemShift Stale Repair, FlexA-Mem Timeline/Expansion, LongMemEval Calibrated Abstention + EN/TH Calendar Anchoring, MemLeak Correlation Forgetting, SeCom Bilingual TextTiling, Cursor Delta Sync, {xl} EN↔TH Concept Groups และ Zero-LLM Deterministic Self-Healing Engine",
            "- **Model Foundry:** การสังเคราะห์ชุดข้อมูล 6 แนวทางจากคลังความจำ, การประเมินผลด้วย RAGAS, การดาวน์โหลดโมเดลจาก HuggingFace พร้อมการตรวจสอบ SHA-256 และรองรับการดาวน์โหลดต่อ รวมถึงตัวเชื่อมต่อ Python (`bridges/`)",
            "",
            f"### เอกสารคู่มือเชิงเทคนิคทั้งหมด ({guides_count} ฉบับ)",
        ]
        for g in guides["deep_dive"]:
            lines.append(f"- [{g['th']}]({g['path']})")
        if guides["core_th"]:
            th_links = " · ".join(f"[{g['th']}]({g['path']})" for g in guides["core_th"])
            lines.append(f"- **คู่มือภาษาไทย:** {th_links}")
        for g in guides["extra"]:
            lines.append(f"- [{g['th']}]({g['path']})")

        lines.extend(
            [
                "",
                "### การทดสอบและการตรวจสอบความสอดคล้องของเอกสาร",
                "```bash",
                "cargo clippy --all-targets -- -D warnings",
                "cargo test --all-targets",
                "python3 tests/test_panyaforge_compat.py",
                "python3 scripts/sync_readme.py --check   # ตรวจสอบว่าเอกสาร README สอดคล้องกับซอร์สโค้ดปัจจุบัน",
                "```",
                "",
                "### ความเข้ากันได้ย้อนหลัง (Backward Compatibility)",
                "PanyaForge รองรับความเข้ากันได้ย้อนหลังกับโฟลเดอร์ `~/.data-factory` และ `~/.noseknows`, ตัวแปรสภาพแวดล้อม `DATA_FACTORY_HOME` และ `NOSEKNOWS_HOME`, ชื่อเครื่องมือ `factory_*` เดิม รวมถึงสคริปต์ Python (`factory.py`, `brain.py`, `noseknows`) โดยอัตโนมัติ",
                "",
                "</details>",
            ]
        )
        return "\n".join(lines)

    lines = [
        "<details>",
        (
            f"<summary>Technical Specifications &amp; Documentation ({guides_count} Guides · "
            f"<code>v{ver}</code> · {mcp['total_tools_count']} MCP Tools · "
            f"{proxy['virtual_models_count']} OpenAI Models · "
            f"{foundry['paradigms_count']} Fine-Tuning · "
            f"{foundry['deploy_engines_count']} Serving Engines)</summary>"
        ),
        "",
        "### Codebase Inventory (Auto-Synced from Source)",
        "",
        "| Component | Verified Value |",
        "| --- | --- |",
        f"| **Current Version** | `v{ver}` (`Cargo.toml` & `package.json`, {crates} Rust runtime crates) |",
        f"| **MCP Surface** | **{mcp['total_tools_count']} Tools** ({mcp['core_tools_count']} core + {mcp['brain_tools_count']} brain) · **{mcp['static_resources_count']} Static Resources** (+{mcp['resource_templates_count']} URI Templates) · **{mcp['prompts_count']} Prompts** |",
        f"| **OpenAI-Compatible Proxy** | **{proxy['virtual_models_count']} Virtual Models** ({proxy_ids}) + `{proxy['embedding_model']}` |",
        f"| **Supported AI Clients** | **{clients['auto_connect_count']} auto-configured** ({client_auto}) · **{clients['config_count']} via `mcp-config`** |",
        f"| **CLI & HTTP API** | **{cmds_count} CLI Subcommands** · **{routes} HTTP/SSE/MCP Routes** |",
        f"| **Cross-Lingual & Web Studio** | **{xl} EN↔TH Concept Groups** (`xl:<concept>`) · **{web['js_modules_count']} Web Studio JS Modules** · **{web['i18n_en_keys']}/{web['i18n_th_keys']} EN↔TH i18n Keys** |",
        f"| **Model Foundry** | **{foundry['paradigms_count']} Fine-Tuning Paradigms** ({method_list} · {foundry['backends_count']} Backends: {backend_list}) · **{foundry['deploy_engines_count']} Serving Engines** ({engine_list}) |",
        f"| **Automated Verification** | **{test_suites} Rust Integration Suites** (`tests/*.rs`) + Python & Node Security/Compat Suites |",
        "",
        "- **Architecture:** Pure-Rust Neuro-Hippocampal Dual-Graph + Synonymy, Recognition Memory, Dual-Seeded PPR, Bi-Temporal `valid_from`/`valid_until`/`as_of` Time-Travel, Hebbian Plasticity (LTP/LTD + Ebbinghaus decay), Wave-2 Inhibitory PPR, Prospective Prefetch, Deterministic Citation Verifier, AST Code Impact, KV-Cache-Stable Stratified Packer (`panyaforge-kvcache`), Surprise-Gated Memory & Concept Lineage (`Falsified` records), MemShift Stale Repair, FlexA-Mem Timeline/Expansion, LongMemEval Calibrated Abstention + EN/TH Calendar Anchoring, MemLeak Selective Forgetting, SeCom Bilingual TextTiling, Cursor Delta Sync, and Deterministic Self-Healing Engine.",
        f"- **Guides ({guides_count} total):** "
        + " · ".join(f"[{g['en']}]({g['path']})" for g in guides["deep_dive"] + guides["core_th"] + guides["extra"]),
        "- **Verification & README Sync:** Run `cargo test --all-targets`, `python3 tests/test_panyaforge_compat.py`, and `python3 scripts/sync_readme.py --check`.",
        "- **Backward Compatibility:** Preserves compatibility with existing `~/.data-factory` and `~/.noseknows` stores, `DATA_FACTORY_HOME` and `NOSEKNOWS_HOME`, legacy `factory_*` MCP aliases, and Python entrypoints (`factory.py`, `brain.py`, `noseknows`).",
        "",
        "</details>",
    ]
    return "\n".join(lines)


def replace_marker_block(content: str, marker: str, body: str) -> str:
    start_tag = f"<!-- AUTO:{marker}:START -->"
    end_tag = f"<!-- AUTO:{marker}:END -->"
    pattern = re.compile(
        rf"({re.escape(start_tag)})(.*?)({re.escape(end_tag)})",
        re.DOTALL,
    )
    matches = list(pattern.finditer(content))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 marker pair for AUTO:{marker}, found {len(matches)}"
        )
    replacement = f"{start_tag}\n{body.rstrip()}\n{end_tag}"
    return pattern.sub(lambda _m: replacement, content, count=1)


def render_document(content: str, sections: dict[str, str]) -> str:
    updated = content
    for marker in REQUIRED_MARKERS:
        updated = replace_marker_block(updated, marker, sections[marker])
    return updated


def build_sections(facts: dict[str, Any], lang: str) -> dict[str, str]:
    if lang == "th":
        return {
            "WHATS_NEW": render_th_whats_new(facts),
            "CLI_COMMANDS": render_cli_section(facts, "th"),
            "TECH_SPECS": render_tech_specs(facts, "th"),
        }
    return {
        "WHATS_NEW": render_en_whats_new(facts),
        "CLI_COMMANDS": render_cli_section(facts, "en"),
        "TECH_SPECS": render_tech_specs(facts, "en"),
    }


def sync_readmes(repo_root: Path = REPO_ROOT, check_only: bool = False) -> tuple[bool, list[str]]:
    """Sync or check README.md and README.en.md.

    Returns (changed_or_drifted, diff_messages).
    """
    facts = collect_repo_facts(repo_root)
    targets = [
        (repo_root / "README.md", "th"),
        (repo_root / "README.en.md", "en"),
    ]
    changed = False
    diffs: list[str] = []

    for path, lang in targets:
        original = read_text(path)
        sections = build_sections(facts, lang)
        rendered = render_document(original, sections)
        if rendered != original:
            changed = True
            diff_text = "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    rendered.splitlines(keepends=True),
                    fromfile=f"a/{path.name}",
                    tofile=f"b/{path.name}",
                )
            )
            diffs.append(diff_text)
            if not check_only:
                path.write_text(rendered, encoding="utf-8", newline="\n")

    return changed, diffs


def format_status_summary(facts: dict[str, Any]) -> str:
    mcp = facts["mcp"]
    proxy = facts["proxy"]
    foundry = facts["foundry"]
    clients = facts["clients"]
    web = facts["web_studio"]
    return "\n".join(
        [
            f"PanyaForge v{facts['version']} (package.json: v{facts['package_json_version']}, parity: {facts['version_parity']})",
            f"  Rust codebase : {facts['rust_source_files_count']} src files, {facts['rust_test_suites_count']} integration suites, {facts['rust_crates_count']} runtime crates",
            f"  CLI & HTTP    : {facts['cli_commands_count']} CLI commands, {facts['http_routes_count']} HTTP/MCP routes",
            f"  MCP Surface   : {mcp['total_tools_count']} tools ({mcp['core_tools_count']} core + {mcp['brain_tools_count']} brain), {mcp['static_resources_count']} resources (+{mcp['resource_templates_count']} templates), {mcp['prompts_count']} prompts",
            f"  OpenAI Proxy  : {proxy['virtual_models_count']} virtual models + {proxy['embedding_model']}",
            f"  AI Clients    : {clients['auto_connect_count']} auto-connect, {clients['config_count']} config-supported",
            f"  Cross-Lingual : {facts['crosslingual_groups_count']} EN<->TH concept groups",
            f"  Web Studio    : {web['js_modules_count']} JS modules, i18n {web['i18n_en_keys']} EN / {web['i18n_th_keys']} TH (parity: {web['i18n_parity']})",
            f"  Model Foundry : {foundry['paradigms_count']} paradigms, {foundry['methods_count']} methods, {foundry['backends_count']} backends, {foundry['deploy_engines_count']} serving engines",
            f"  Docs Guides   : {facts['docs_guides_count']} guides indexed",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synchronize README.md and README.en.md with live PanyaForge source code."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root path (defaults to repo containing this script).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether README.md and README.en.md are up to date without modifying files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print introspected codebase facts as JSON and exit.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print concise codebase status summary and exit.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    facts = collect_repo_facts(root)
    if args.json:
        print(json.dumps(facts, indent=2, ensure_ascii=False))
        return 0
    if args.status:
        print(format_status_summary(facts))
        return 0

    changed, diffs = sync_readmes(root, check_only=args.check)
    if args.check:
        if changed:
            print("README.md / README.en.md are out of sync with the codebase:", file=sys.stderr)
            for diff_text in diffs:
                sys.stderr.write(diff_text)
            print("\nRun `python3 scripts/sync_readme.py` to update them.", file=sys.stderr)
            return 1
        print(f"ok: README.md and README.en.md are up to date with v{facts['version']}.")
        return 0

    if changed:
        print(f"Updated README files to match v{facts['version']}.")
        print(format_status_summary(facts))
    else:
        print(f"No changes needed: README.md and README.en.md already match v{facts['version']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
