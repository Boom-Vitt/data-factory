#!/usr/bin/env python3
"""PanyaForge model-serving bridge.

Stdlib-only (Python 3.9+) thin wrapper invoked by Rust `src/deploy/runner.rs` to:
1. Probe installed external serving runtimes (`--probe`) as compact JSON.
2. Preview exact launch commands cleanly without spawning (`--config PATH --dry-run`).
3. Launch serving runtimes in an isolated process group (`start_new_session=True`),
   forward SIGTERM/SIGINT cleanly to terminate the child group, and stream output.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SERVE_PREFIX = "[PANYAFORGE_SERVE] "

ENGINE_ALIASES: Dict[str, str] = {
    "vllm": "vllm",
    "sglang": "sglang",
    "slang": "sglang",
    "tensorrt_llm": "tensorrt_llm",
    "tensorrt": "tensorrt_llm",
    "trtllm": "tensorrt_llm",
    "trt_llm": "tensorrt_llm",
    "trt": "tensorrt_llm",
    "trtllm_serve": "tensorrt_llm",
    "mlx": "mlx",
    "mlx_lm": "mlx",
    "llama_cpp": "llama_cpp",
    "llamacpp": "llama_cpp",
    "llama_server": "llama_cpp",
    "gguf": "llama_cpp",
    "ollama": "ollama",
    "exllama_v2": "exllama_v2",
    "exllamav2": "exllama_v2",
    "exl2": "exllama_v2",
    "tabbyapi": "exllama_v2",
    "onnx_genai": "onnx_genai",
    "onnxruntime_genai": "onnx_genai",
    "onnx": "onnx_genai",
    "directml": "onnx_genai",
    "openvino": "openvino",
    "open_vino": "openvino",
    "ovms": "openvino",
    "openvino_genai": "openvino",
}

INSTALL_HINTS: Dict[str, str] = {
    "vllm": "pip install vllm",
    "sglang": "pip install 'sglang[all]'",
    "tensorrt_llm": "pip install tensorrt_llm",
    "mlx": "pip install mlx-lm",
    "llama_cpp": "brew install llama.cpp  # or build llama-server from ggml-org/llama.cpp",
    "ollama": "Install Ollama from https://ollama.com/download",
    "exllama_v2": "pip install exllamav2  # or install TabbyAPI for OpenAI-compatible serving",
    "onnx_genai": "pip install onnxruntime-genai",
    "openvino": "Install OpenVINO Model Server (ovms): https://docs.openvino.ai/2024/ovms_what_is_openvino_model_server.html",
}


# --- Helpers -----------------------------------------------------------------


def emit_serve_event(payload: Dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    sys.stdout.write(f"{SERVE_PREFIX}{line}\n")
    sys.stdout.flush()


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError, AttributeError):
        return False


def resolve_cli(name: str) -> Optional[str]:
    """Prefer binaries co-located with sys.executable (active venv), else PATH."""
    exe_dir = Path(sys.executable).resolve().parent
    candidate = exe_dir / name
    if candidate.is_file() and os.access(str(candidate), os.X_OK):
        return str(candidate)
    return shutil.which(name)


def normalize_token(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    target_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((target_host, port), timeout=timeout):
            return True
    except OSError:
        return False


def format_host_port(host: str, port: int) -> str:
    h = host.strip()
    if ":" in h and not (h.startswith("[") and h.endswith("]")):
        return f"[{h}]:{port}"
    return f"{h}:{port}"


def openai_url_for(engine: str, host: str, port: int) -> str:
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    host_port = format_host_port(display_host, port)
    if engine == "openvino":
        return f"http://{host_port}/v3"
    return f"http://{host_port}/v1"


# --- Environment Probe -------------------------------------------------------


def probe_engines() -> Dict[str, Any]:
    clis: Dict[str, Optional[str]] = {
        "vllm": resolve_cli("vllm"),
        "sglang": resolve_cli("sglang"),
        "trtllm-serve": resolve_cli("trtllm-serve"),
        "mlx_lm": resolve_cli("mlx_lm") or resolve_cli("mlx_lm.server"),
        "llama-server": resolve_cli("llama-server"),
        "ollama": resolve_cli("ollama"),
        "exllamav2": resolve_cli("exllamav2") or resolve_cli("tabbyapi"),
        "onnxruntime_genai": resolve_cli("onnxruntime_genai") or resolve_cli("onnxruntime-genai"),
        "ovms": resolve_cli("ovms"),
    }
    modules: Dict[str, bool] = {
        "vllm": has_module("vllm"),
        "sglang": has_module("sglang"),
        "tensorrt_llm": has_module("tensorrt_llm"),
        "mlx_lm": has_module("mlx_lm"),
        "llama_cpp": has_module("llama_cpp"),
        "exllamav2": has_module("exllamav2"),
        "onnxruntime_genai": has_module("onnxruntime_genai"),
        "openvino_genai": has_module("openvino_genai"),
    }

    engines: Dict[str, Dict[str, Any]] = {
        "vllm": {
            "installed": bool(clis["vllm"] or modules["vllm"]),
            "cli": clis["vllm"],
            "module": modules["vllm"],
        },
        "sglang": {
            "installed": bool(modules["sglang"] or clis["sglang"]),
            "cli": clis["sglang"],
            "module": modules["sglang"],
        },
        "tensorrt_llm": {
            "installed": bool(clis["trtllm-serve"] or modules["tensorrt_llm"]),
            "cli": clis["trtllm-serve"],
            "module": modules["tensorrt_llm"],
        },
        "mlx": {
            "installed": bool(modules["mlx_lm"] or clis["mlx_lm"]),
            "cli": clis["mlx_lm"],
            "module": modules["mlx_lm"],
        },
        "llama_cpp": {
            "installed": bool(clis["llama-server"]),
            "cli": clis["llama-server"],
            "module": modules["llama_cpp"],
        },
        "ollama": {
            "installed": bool(clis["ollama"]),
            "cli": clis["ollama"],
            "module": False,
        },
        "exllama_v2": {
            "installed": bool(modules["exllamav2"] or clis["exllamav2"]),
            "cli": clis["exllamav2"],
            "module": modules["exllamav2"],
        },
        "onnx_genai": {
            "installed": bool(modules["onnxruntime_genai"] or clis["onnxruntime_genai"]),
            "cli": clis["onnxruntime_genai"],
            "module": modules["onnxruntime_genai"],
        },
        "openvino": {
            "installed": bool(clis["ovms"] or modules["openvino_genai"]),
            "cli": clis["ovms"],
            "module": modules["openvino_genai"],
        },
    }

    available = [name for name, info in engines.items() if info["installed"]]
    return {
        "ok": True,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "available_engines": available,
        "engines": engines,
        "clis": clis,
        "modules": modules,
    }


# --- Config Loading & Command Construction -----------------------------------


class ConfigValidationError(ValueError):
    """Raised when the serve config is missing, malformed, or fails validation."""


def _parse_int_field(name: str, value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise ConfigValidationError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ConfigValidationError(f"{name} must be an integer, got {value!r}") from exc
    raise ConfigValidationError(f"{name} must be an integer, got {value!r}")


def _parse_float_field(name: str, value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise ConfigValidationError(f"{name} must be a number, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(parsed):
        raise ConfigValidationError(f"{name} must be a finite number, got {value!r}")
    return parsed


def load_and_validate_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path).expanduser()
    if not path.is_file():
        raise ConfigValidationError(f"config file does not exist: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigValidationError(f"failed to parse config JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigValidationError("config JSON must be an object")

    engine_raw = normalize_token(raw.get("engine") or "vllm")
    if engine_raw not in ENGINE_ALIASES:
        raise ConfigValidationError(f"unsupported serving engine: {raw.get('engine')!r}")
    engine = ENGINE_ALIASES[engine_raw]

    model_path_raw = raw.get("model_path")
    model_path = model_path_raw.strip() if isinstance(model_path_raw, str) else ""
    if not model_path:
        raise ConfigValidationError("model_path is required and must be a non-empty string")

    adapter_raw = raw.get("adapter_path")
    adapter_path: Optional[str] = None
    if adapter_raw is not None:
        cleaned = str(adapter_raw).strip()
        if cleaned:
            adapter_path = cleaned

    served_model_name = str(raw.get("served_model_name") or "").strip() or "panyaforge-model"
    quantization = normalize_token(raw.get("quantization") or "auto")
    host = str(raw.get("host") or "").strip() or "127.0.0.1"

    port = _parse_int_field("port", raw.get("port", 8000))
    if port <= 0 or port > 65535:
        raise ConfigValidationError(f"port must be in 1..65535, got {port}")

    tensor_parallel = _parse_int_field("tensor_parallel", raw.get("tensor_parallel", 1))
    if tensor_parallel < 1:
        raise ConfigValidationError(f"tensor_parallel must be >= 1, got {tensor_parallel}")

    gpu_memory_utilization = _parse_float_field(
        "gpu_memory_utilization", raw.get("gpu_memory_utilization", 0.90)
    )
    if not (0.05 <= gpu_memory_utilization <= 1.0):
        raise ConfigValidationError(
            f"gpu_memory_utilization must be in [0.05, 1.0], got {gpu_memory_utilization}"
        )

    max_model_len = _parse_int_field("max_model_len", raw.get("max_model_len", 8192))
    if max_model_len < 1:
        raise ConfigValidationError(f"max_model_len must be >= 1, got {max_model_len}")

    def _bool(key: str, default: bool) -> bool:
        val = raw.get(key)
        return default if val is None else bool(val)

    return {
        "engine": engine,
        "model_path": model_path,
        "adapter_path": adapter_path,
        "served_model_name": served_model_name,
        "quantization": quantization,
        "host": host,
        "port": port,
        "tensor_parallel": tensor_parallel,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "enable_lora": _bool("enable_lora", True),
        "enable_prefix_caching": _bool("enable_prefix_caching", True),
        "enable_tool_calling": _bool("enable_tool_calling", True),
    }


def _match_model_family(text: str) -> Optional[str]:
    low = text.lower()
    if "qwen" in low or "qwq" in low:
        return "qwen"
    if any(tok in low for tok in ("mistral", "mixtral", "ministral", "pixtral", "devstral")):
        return "mistral"
    if "llama" in low or "typhoon" in low:
        return "llama3"
    return None


def _is_deepseek_r1(model_path: str, served_model_name: str = "") -> bool:
    norm = f"{model_path} {served_model_name}".lower().replace("_", "-").replace(" ", "-")
    return "deepseek-r1" in norm or "r1-distill" in norm


def _infer_vllm_tool_parser(model_path: str, served_model_name: str = "") -> str:
    family = _match_model_family(model_path) or _match_model_family(served_model_name)
    if family == "llama3":
        return "llama3_json"
    if family == "mistral":
        return "mistral"
    return "hermes"


def _infer_sglang_tool_parser(model_path: str, served_model_name: str = "") -> str:
    family = _match_model_family(model_path) or _match_model_family(served_model_name)
    if family == "llama3":
        return "llama3"
    if family == "mistral":
        return "mistral"
    return "qwen25"


def _map_quantization(engine: str, quantization: str) -> Optional[str]:
    if quantization in ("", "none", "auto", "full", "bf16", "fp16", "fp32"):
        return None
    if engine in ("vllm", "sglang"):
        mapping = {
            "int4_awq": "awq",
            "awq": "awq",
            "gptq": "gptq",
            "fp8": "fp8",
            "4bit": "bitsandbytes",
            "bitsandbytes": "bitsandbytes",
        }
        return mapping.get(quantization, quantization)
    return quantization


def build_serve_command(cfg: Dict[str, Any]) -> Tuple[List[str], Dict[str, str]]:
    """Build exact argv list and extra environment variables for the engine."""
    engine = cfg["engine"]
    model_path = cfg["model_path"]
    adapter_path = cfg["adapter_path"]
    served_model_name = cfg["served_model_name"]
    quantization = cfg["quantization"]
    host = cfg["host"]
    port = cfg["port"]
    tp = cfg["tensor_parallel"]
    mem_util = cfg["gpu_memory_utilization"]
    max_len = cfg["max_model_len"]
    enable_lora = cfg["enable_lora"]
    enable_prefix_caching = cfg["enable_prefix_caching"]
    enable_tool_calling = cfg["enable_tool_calling"]

    py = sys.executable or "python3"
    extra_env: Dict[str, str] = {}

    if engine == "vllm":
        cmd: List[str] = [
            resolve_cli("vllm") or "vllm",
            "serve",
            model_path,
            "--host",
            host,
            "--port",
            str(port),
            "--served-model-name",
            served_model_name,
            "--tensor-parallel-size",
            str(tp),
            "--gpu-memory-utilization",
            f"{mem_util:.2f}",
            "--max-model-len",
            str(max_len),
            "--enable-chunked-prefill",
        ]
        mapped_q = _map_quantization(engine, quantization)
        if mapped_q:
            cmd.extend(["--quantization", mapped_q])
        if enable_lora or adapter_path:
            cmd.append("--enable-lora")
            if adapter_path:
                cmd.extend(["--lora-modules", f"{served_model_name}={adapter_path}"])
        if enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        if _is_deepseek_r1(model_path, served_model_name):
            cmd.extend(["--enable-reasoning", "--reasoning-parser", "deepseek_r1"])
        if enable_tool_calling:
            cmd.extend(
                [
                    "--enable-auto-tool-choice",
                    "--tool-call-parser",
                    _infer_vllm_tool_parser(model_path, served_model_name),
                ]
            )
        return cmd, extra_env

    if engine == "sglang":
        cmd = [
            py,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_path,
            "--host",
            host,
            "--port",
            str(port),
            "--served-model-name",
            served_model_name,
            "--tp",
            str(tp),
            "--context-length",
            str(max_len),
            "--mem-fraction-static",
            f"{mem_util:.2f}",
        ]
        mapped_q = _map_quantization(engine, quantization)
        if mapped_q:
            cmd.extend(["--quantization", mapped_q])
        if adapter_path:
            cmd.extend(["--lora-paths", f"{served_model_name}={adapter_path}"])
        if not enable_prefix_caching:
            cmd.append("--disable-radix-cache")
        if _is_deepseek_r1(model_path, served_model_name):
            cmd.extend(["--reasoning-parser", "deepseek-r1"])
        if enable_tool_calling:
            cmd.extend(
                [
                    "--tool-call-parser",
                    _infer_sglang_tool_parser(model_path, served_model_name),
                ]
            )
        return cmd, extra_env

    if engine == "tensorrt_llm":
        cmd = [
            resolve_cli("trtllm-serve") or "trtllm-serve",
            model_path,
            "--host",
            host,
            "--port",
            str(port),
        ]
        if tp > 1:
            cmd.extend(["--tp_size", str(tp)])
        if max_len > 0:
            cmd.extend(["--max_seq_len", str(max_len)])
        return cmd, extra_env

    if engine == "mlx":
        cmd = [
            py,
            "-m",
            "mlx_lm",
            "server",
            "--model",
            model_path,
            "--host",
            host,
            "--port",
            str(port),
        ]
        if adapter_path:
            cmd.extend(["--adapter-path", adapter_path])
        return cmd, extra_env

    if engine == "llama_cpp":
        cmd = [
            resolve_cli("llama-server") or "llama-server",
            "-m",
            model_path,
            "--host",
            host,
            "--port",
            str(port),
            "-c",
            str(max_len),
            "-ngl",
            "99",
            "--flash-attn",
            "--metrics",
        ]
        if served_model_name:
            cmd.extend(["--alias", served_model_name])
        if adapter_path:
            cmd.extend(["--lora", adapter_path])
        if enable_tool_calling:
            cmd.append("--jinja")
        return cmd, extra_env

    if engine == "ollama":
        cmd = [resolve_cli("ollama") or "ollama", "serve"]
        extra_env["OLLAMA_HOST"] = format_host_port(host, port)
        return cmd, extra_env

    if engine == "exllama_v2":
        tabby = resolve_cli("tabbyapi")
        if tabby:
            cmd = [
                tabby,
                "--host",
                host,
                "--port",
                str(port),
                "--model-dir",
                model_path,
            ]
        else:
            cmd = [
                py,
                "-m",
                "exllamav2.server",
                "--model-dir",
                model_path,
                "--host",
                host,
                "--port",
                str(port),
                "--max-seq-len",
                str(max_len),
            ]
            if adapter_path:
                cmd.extend(["--lora", adapter_path])
        return cmd, extra_env

    if engine == "onnx_genai":
        cli = resolve_cli("onnxruntime_genai") or resolve_cli("onnxruntime-genai")
        if cli:
            cmd = [cli, "--model", model_path, "--host", host, "--port", str(port)]
        else:
            cmd = [
                py,
                "-m",
                "onnxruntime_genai",
                "--model",
                model_path,
                "--host",
                host,
                "--port",
                str(port),
            ]
        return cmd, extra_env

    if engine == "openvino":
        cmd = [
            resolve_cli("ovms") or "ovms",
            "--rest_bind_address",
            host,
            "--rest_port",
            str(port),
            "--source_model",
            model_path,
            "--model_name",
            served_model_name,
            "--task",
            "text_generation",
        ]
        return cmd, extra_env

    raise ValueError(f"unsupported serving engine: {engine!r}")


# --- Execution ---------------------------------------------------------------


def terminate_process_group(proc: subprocess.Popen[str], sig: int = signal.SIGTERM) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), sig)
        else:
            proc.terminate()
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return

    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass


def run_dry_run(cfg: Dict[str, Any]) -> int:
    cmd, extra_env = build_serve_command(cfg)
    probe = probe_engines()
    installed = bool(probe["engines"].get(cfg["engine"], {}).get("installed", False))
    payload: Dict[str, Any] = {
        "status": "dry_run",
        "engine": cfg["engine"],
        "command": cmd,
        "host": cfg["host"],
        "port": cfg["port"],
        "model_path": cfg["model_path"],
        "served_model_name": cfg["served_model_name"],
        "openai_url": openai_url_for(cfg["engine"], cfg["host"], cfg["port"]),
        "installed": installed,
    }
    if extra_env:
        payload["env"] = extra_env
    emit_serve_event(payload)
    return 0


def run_live(cfg: Dict[str, Any]) -> int:
    engine = cfg["engine"]
    host = cfg["host"]
    port = cfg["port"]
    url = openai_url_for(engine, host, port)
    cmd, extra_env = build_serve_command(cfg)

    if engine == "ollama" and is_port_open(host, port):
        emit_serve_event(
            {
                "status": "already_running",
                "engine": engine,
                "host": host,
                "port": port,
                "openai_url": url,
                "command": cmd,
            }
        )
        return 0

    probe = probe_engines()
    engine_info = probe["engines"].get(engine, {})
    if not engine_info.get("installed", False):
        emit_serve_event(
            {
                "status": "not_installed",
                "engine": engine,
                "command": cmd,
                "error": f"serving runtime '{engine}' is not installed on this machine",
                "install_hint": INSTALL_HINTS.get(engine, ""),
            }
        )
        return 127

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.update(extra_env)

    emit_serve_event(
        {
            "status": "starting",
            "engine": engine,
            "host": host,
            "port": port,
            "openai_url": url,
            "command": cmd,
        }
    )

    child: Optional[subprocess.Popen[str]] = None
    received_signal: List[int] = []

    def handle_signal(signum: int, _frame: Any) -> None:
        first = not received_signal
        received_signal.append(signum)
        if child is not None:
            sig_to_send = signum if first else signal.SIGKILL
            terminate_process_group(child, sig_to_send)

    prev_sigterm = signal.signal(signal.SIGTERM, handle_signal)
    prev_sigint = signal.signal(signal.SIGINT, handle_signal)

    try:
        try:
            child = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                start_new_session=(os.name == "posix"),
            )
        except FileNotFoundError as exc:
            emit_serve_event(
                {
                    "status": "failed",
                    "engine": engine,
                    "exit_code": 127,
                    "command": cmd,
                    "error": f"command not found: {cmd[0]} ({exc})",
                    "install_hint": INSTALL_HINTS.get(engine, ""),
                }
            )
            return 127

        emit_serve_event(
            {
                "status": "running",
                "engine": engine,
                "pid": child.pid,
                "host": host,
                "port": port,
                "openai_url": url,
                "command": cmd,
            }
        )

        assert child.stdout is not None
        for raw_line in child.stdout:
            sys.stdout.write(raw_line)
            sys.stdout.flush()

        exit_code = child.wait()
        if received_signal:
            sig = received_signal[0]
            emit_serve_event(
                {
                    "status": "stopped",
                    "engine": engine,
                    "signal": sig,
                    "exit_code": 128 + sig,
                    "command": cmd,
                }
            )
            return 128 + sig

        status = "exited" if exit_code == 0 else "failed"
        payload: Dict[str, Any] = {
            "status": status,
            "engine": engine,
            "exit_code": exit_code,
            "command": cmd,
        }
        if exit_code != 0:
            payload["error"] = f"{engine} exited with code {exit_code}"
        emit_serve_event(payload)
        return exit_code
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


# --- CLI Entrypoint ----------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PanyaForge model-serving bridge")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Probe installed serving engines and print compact JSON to stdout.",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="Path to the JSON DeployConfig written by PanyaForge.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, print planned launch command as [PANYAFORGE_SERVE] JSON, and exit 0.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.probe:
        payload = probe_engines()
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        return 0

    if not args.config:
        emit_serve_event(
            {
                "status": "error",
                "exit_code": 2,
                "error": "either --probe or --config PATH is required",
            }
        )
        return 2

    try:
        cfg = load_and_validate_config(args.config)
        if args.dry_run:
            return run_dry_run(cfg)
        return run_live(cfg)
    except ConfigValidationError as exc:
        emit_serve_event({"status": "error", "exit_code": 2, "error": str(exc)})
        return 2
    except Exception as exc:
        emit_serve_event({"status": "error", "exit_code": 1, "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
