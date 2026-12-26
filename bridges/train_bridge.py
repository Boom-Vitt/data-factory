#!/usr/bin/env python3
"""PanyaForge ML training bridge.

Stdlib-only (Python 3.9+) process wrapper invoked by Rust `src/trainer.rs` to:
1. Probe Python ML environments (`--check-env`) safely without crashing.
2. Validate configs/datasets and preview exact launch commands (`--dry-run`).
3. Execute fine-tuning across MLX, TRL, Unsloth, LLaMA-Factory, Axolotl,
   torchtune, veRL, DeepSpeed, and ms-swift while streaming normalized
   `[PANYAFORGE_EVENT]` JSON progress lines and handling SIGTERM/SIGINT cleanly.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

EVENT_PREFIX = "[PANYAFORGE_EVENT] "

PROBED_MODULES: Tuple[str, ...] = (
    "mlx_lm",
    "torch",
    "transformers",
    "trl",
    "peft",
    "unsloth",
    "llamafactory",
    "axolotl",
    "torchtune",
    "verl",
    "deepspeed",
    "swift",
    "vllm",
    "sglang",
    "tensorrt_llm",
)

PROBED_CLIS: Tuple[str, ...] = (
    "mlx_lm",
    "mlx_lm.lora",
    "llamafactory-cli",
    "axolotl",
    "accelerate",
    "tune",
    "deepspeed",
    "swift",
    "vllm",
    "sglang",
    "trtllm-serve",
    "nvidia-smi",
    "rocm-smi",
    "llama-server",
    "ollama",
)

BACKEND_ALIASES: Dict[str, str] = {
    "mlx": "mlx",
    "mlx_lm": "mlx",
    "trl": "trl",
    "hf": "trl",
    "huggingface": "trl",
    "unsloth": "unsloth",
    "llama_factory": "llama_factory",
    "llamafactory": "llama_factory",
    "axolotl": "axolotl",
    "torchtune": "torchtune",
    "verl": "verl",
    "openrlhf": "verl",
    "deepspeed": "deepspeed",
    "fsdp": "deepspeed",
    "ms_swift": "ms_swift",
    "swift": "ms_swift",
}

PARADIGM_ALIASES: Dict[str, str] = {
    "sft_chatml": "sft_chatml",
    "sft": "sft_chatml",
    "chatml": "sft_chatml",
    "openai": "sft_chatml",
    "sft_sharegpt": "sft_sharegpt",
    "sharegpt": "sft_sharegpt",
    "sft_alpaca": "sft_alpaca",
    "alpaca": "sft_alpaca",
    "sft_completions": "sft_completions",
    "completions": "sft_completions",
    "dpo": "dpo",
    "orpo": "orpo",
    "simpo": "simpo",
    "kto": "kto",
    "grpo": "grpo",
    "rlvr": "grpo",
    "cpt": "cpt",
    "pretrain": "cpt",
    "continued_pretraining": "cpt",
    "tool_calling": "tool_calling",
    "tools": "tool_calling",
    "function_calling": "tool_calling",
    "router": "router",
    "classification": "router",
    "classifier": "router",
    "embeddings": "embeddings",
    "embedding": "embeddings",
    "reranker": "embeddings",
    "vision_ocr": "vision_ocr",
    "ocr": "vision_ocr",
    "vlm": "vision_ocr",
    "vision": "vision_ocr",
    "speech_asr": "speech_asr",
    "asr": "speech_asr",
    "speech": "speech_asr",
    "whisper": "speech_asr",
}

METHOD_ALIASES: Dict[str, str] = {
    "lora": "lora",
    "qlora": "qlora",
    "dora": "dora",
    "full": "full",
    "full_ft": "full",
}


# --- Helpers -----------------------------------------------------------------


def emit_event(payload: Dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    sys.stdout.write(f"{EVENT_PREFIX}{line}\n")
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
    found = shutil.which(name)
    return found


def is_python_script(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(128)
        return head.startswith(b"#!") and b"python" in head.lower()
    except OSError:
        return False


def resolve_ms_swift_cli() -> Optional[str]:
    """Resolve ModelScope ms-swift CLI while ignoring Apple's /usr/bin/swift compiler."""
    candidate = resolve_cli("swift")
    if candidate and is_python_script(candidate):
        return candidate
    return None


def normalize_token(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def probe_accelerators(modules: Dict[str, bool]) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_devices": [],
        "cuda_version": None,
        "mps_available": False,
        "rocm_version": None,
        "mlx_available": bool(modules.get("mlx_lm") or has_module("mlx")),
    }
    if not modules.get("torch"):
        return info
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_ok
        info["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        info["rocm_version"] = getattr(getattr(torch, "version", None), "hip", None)
        if cuda_ok:
            count = int(torch.cuda.device_count())
            info["cuda_device_count"] = count
            devices: List[str] = []
            for idx in range(count):
                try:
                    devices.append(str(torch.cuda.get_device_name(idx)))
                except Exception:
                    devices.append(f"cuda:{idx}")
            info["cuda_devices"] = devices

        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None) if backends is not None else None
        if mps is not None:
            info["mps_available"] = bool(mps.is_available())
    except BaseException as exc:  # pragma: no cover - defensive against broken torch installs
        info["torch_probe_error"] = str(exc)
    return info


def check_env() -> Dict[str, Any]:
    modules: Dict[str, bool] = {name: has_module(name) for name in PROBED_MODULES}
    clis: Dict[str, Optional[str]] = {
        name: (resolve_ms_swift_cli() if name == "swift" else resolve_cli(name))
        for name in PROBED_CLIS
    }
    accelerators = probe_accelerators(modules)

    available_backends: List[str] = []
    if modules["mlx_lm"] or clis["mlx_lm.lora"] or clis["mlx_lm"]:
        available_backends.append("mlx")
    if modules["torch"] and modules["transformers"] and modules["trl"]:
        available_backends.append("trl")
    if modules["unsloth"]:
        available_backends.append("unsloth")
    if modules["llamafactory"] or clis["llamafactory-cli"]:
        available_backends.append("llama_factory")
    if modules["axolotl"] or clis["axolotl"]:
        available_backends.append("axolotl")
    if modules["torchtune"] or clis["tune"]:
        available_backends.append("torchtune")
    if modules["verl"]:
        available_backends.append("verl")
    if modules["deepspeed"] or clis["deepspeed"]:
        available_backends.append("deepspeed")
    if modules["swift"] or clis["swift"]:
        available_backends.append("ms_swift")

    return {
        "ok": True,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "modules": modules,
        "clis": clis,
        "accelerators": accelerators,
        "available_backends": available_backends,
    }


# --- Config Loading & Validation ---------------------------------------------


def count_nonempty_jsonl_lines(
    path_str: str,
    validate_first_n: int = 0,
) -> Tuple[Path, int]:
    """Validate train_path exists, optionally check the first N non-empty JSON objects, and count rows."""
    p = Path(path_str).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"train_path does not exist: {p}")
    target = p / "train.jsonl" if p.is_dir() else p
    if not target.is_file():
        raise FileNotFoundError(f"training dataset file not found: {target}")
    count = 0
    with target.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            count += 1
            if validate_first_n > 0 and count <= validate_first_n:
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"corrupt JSONL in {target} at line {line_no}: {exc.msg} (column {exc.colno})"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"invalid JSONL row in {target} at line {line_no}: "
                        f"expected JSON object, got {type(parsed).__name__}"
                    )
    return target, count


def load_and_validate_config(config_json_path: str) -> Dict[str, Any]:
    cfg_path = Path(config_json_path).expanduser()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config file does not exist: {cfg_path}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config JSON must be an object")

    backend_raw = normalize_token(raw.get("backend") or "mlx")
    if backend_raw not in BACKEND_ALIASES:
        raise ValueError(f"unsupported backend: {raw.get('backend')!r}")
    backend = BACKEND_ALIASES[backend_raw]

    paradigm_raw = normalize_token(raw.get("paradigm") or "sft_chatml")
    if paradigm_raw not in PARADIGM_ALIASES:
        raise ValueError(f"unsupported paradigm: {raw.get('paradigm')!r}")
    paradigm = PARADIGM_ALIASES[paradigm_raw]

    method_raw = normalize_token(raw.get("method") or "qlora")
    if method_raw not in METHOD_ALIASES:
        raise ValueError(f"unsupported method: {raw.get('method')!r}")
    method = METHOD_ALIASES[method_raw]

    base_model = str(raw.get("base_model") or "").strip()
    if not base_model:
        raise ValueError("config missing required non-empty field: base_model")

    train_path = str(raw.get("train_path") or raw.get("dataset_path") or "").strip()
    if not train_path:
        raise ValueError("config missing required non-empty field: train_path")

    val_path = str(raw.get("val_path") or "").strip() or None
    output_dir = str(raw.get("output_dir") or "").strip()
    if not output_dir:
        output_dir = str(cfg_path.resolve().parent / "output")

    config_path = str(raw.get("config_path") or "").strip() or None

    epochs = max(1, int(raw.get("epochs", 3)))
    learning_rate = float(raw.get("learning_rate", 2e-4))
    batch_size = max(1, int(raw.get("batch_size", 2)))
    grad_accum = max(1, int(raw.get("grad_accum", 4)))
    max_seq_len = max(64, int(raw.get("max_seq_len", 4096)))
    lora_r = max(1, int(raw.get("lora_r", 16)))
    lora_alpha = max(1, int(raw.get("lora_alpha", 32)))
    lora_dropout = float(raw.get("lora_dropout", 0.05))
    use_4bit = bool(raw.get("use_4bit", method == "qlora"))
    num_gpus = max(1, int(raw.get("num_gpus", 1)))

    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}")
    if not (0.0 <= lora_dropout < 1.0):
        raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")

    total_steps_hint = raw.get("total_steps") or raw.get("max_steps") or raw.get("iters")
    total_steps = int(total_steps_hint) if total_steps_hint and int(total_steps_hint) > 0 else None

    return {
        "backend": backend,
        "paradigm": paradigm,
        "method": method,
        "base_model": base_model,
        "train_path": train_path,
        "val_path": val_path,
        "output_dir": output_dir,
        "config_path": config_path,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_seq_len": max_seq_len,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "use_4bit": use_4bit,
        "num_gpus": num_gpus,
        "total_steps": total_steps,
        "job_config_path": str(cfg_path.resolve()),
    }


def estimate_total_steps(cfg: Dict[str, Any], train_rows: int) -> int:
    if cfg.get("total_steps"):
        return int(cfg["total_steps"])
    eff_batch = max(1, cfg["batch_size"] * cfg["grad_accum"] * max(1, cfg["num_gpus"]))
    steps_per_epoch = max(1, math.ceil(max(1, train_rows) / eff_batch))
    return max(1, steps_per_epoch * max(1, cfg["epochs"]))


# --- Generated Runner Scripts (TRL / Unsloth / DeepSpeed) --------------------


TRL_RUNNER_SOURCE = r'''#!/usr/bin/env python3
"""Auto-generated PanyaForge TRL/PEFT training runner."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List


def filter_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def load_jsonl_dataset(path: str, paradigm: str):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=path, split="train")

    if paradigm == "sft_sharegpt":
        def _conv(ex: Dict[str, Any]) -> Dict[str, Any]:
            convs = ex.get("conversations") or []
            role_map = {"human": "user", "gpt": "assistant", "system": "system"}
            msgs = [
                {"role": role_map.get(c.get("from", "user"), c.get("from", "user")), "content": c.get("value", "")}
                for c in convs
                if isinstance(c, dict)
            ]
            return {"messages": msgs}
        if "conversations" in ds.column_names and "messages" not in ds.column_names:
            ds = ds.map(_conv)
    elif paradigm == "sft_alpaca":
        def _alpaca(ex: Dict[str, Any]) -> Dict[str, Any]:
            inst = str(ex.get("instruction") or "")
            inp = str(ex.get("input") or "")
            out = str(ex.get("output") or "")
            prompt = f"{inst}\n\n{inp}".strip() if inp else inst
            return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": out}]}
        if "instruction" in ds.column_names and "messages" not in ds.column_names:
            ds = ds.map(_alpaca)
    elif paradigm == "sft_completions":
        def _comp(ex: Dict[str, Any]) -> Dict[str, Any]:
            return {"text": f"{ex.get('prompt', '')}{ex.get('completion', '')}"}
        if "prompt" in ds.column_names and "completion" in ds.column_names and "text" not in ds.column_names:
            ds = ds.map(_comp)
    return ds


def build_grpo_reward_fn():
    def reward_func(completions: List[Any], **kwargs: Any) -> List[float]:
        truths = kwargs.get("ground_truth") or kwargs.get("answer") or kwargs.get("expected") or []
        rewards: List[float] = []
        for idx, comp in enumerate(completions):
            text = comp if isinstance(comp, str) else str(comp[-1].get("content", "") if isinstance(comp, list) and comp else comp)
            score = 0.0
            if text.strip():
                score += 0.1
            if idx < len(truths) and truths[idx] is not None:
                expected = str(truths[idx]).strip()
                if expected and expected in text:
                    score += 1.0
            rewards.append(score)
        return rewards
    return reward_func


def apply_seq_len_args(
    cfg_cls: Any,
    common_args: Dict[str, Any],
    paradigm: str,
    max_seq_len: int,
) -> None:
    sig = inspect.signature(cfg_cls.__init__).parameters
    half_len = max(32, max_seq_len // 2)
    comp_len = max(32, max_seq_len - half_len)
    if paradigm == "grpo":
        common_args["max_prompt_length"] = half_len
        common_args["max_completion_length"] = comp_len
    elif paradigm in ("dpo", "orpo", "simpo", "kto"):
        common_args["max_length"] = max_seq_len
        common_args["max_prompt_length"] = half_len
        common_args["max_completion_length"] = comp_len
    else:
        if "max_length" in sig:
            common_args["max_length"] = max_seq_len
        elif "max_seq_length" in sig:
            common_args["max_seq_length"] = max_seq_len
        else:
            common_args["max_length"] = max_seq_len


def select_trl_classes(trl_mod: Any, paradigm: str, common_args: Dict[str, Any]):
    if paradigm == "dpo":
        return trl_mod.DPOConfig, trl_mod.DPOTrainer
    if paradigm == "orpo":
        return trl_mod.ORPOConfig, trl_mod.ORPOTrainer
    if paradigm == "simpo":
        if hasattr(trl_mod, "CPOTrainer") and hasattr(trl_mod, "CPOConfig"):
            common_args["loss_type"] = "simpo"
            return trl_mod.CPOConfig, trl_mod.CPOTrainer
        return trl_mod.ORPOConfig, trl_mod.ORPOTrainer
    if paradigm == "kto":
        return trl_mod.KTOConfig, trl_mod.KTOTrainer
    if paradigm == "grpo":
        return trl_mod.GRPOConfig, trl_mod.GRPOTrainer
    return trl_mod.SFTConfig, trl_mod.SFTTrainer


def attach_tokenizer_kwarg(tr_cls: Any, trainer_kwargs: Dict[str, Any], tokenizer: Any) -> None:
    sig = inspect.signature(tr_cls.__init__).parameters
    if "processing_class" in sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig:
        trainer_kwargs["tokenizer"] = tokenizer
    else:
        trainer_kwargs["processing_class"] = tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--deepspeed", default=None)
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paradigm = str(cfg.get("paradigm", "sft_chatml")).strip().lower().replace("-", "_")
    method = str(cfg.get("method", "qlora")).strip().lower().replace("-", "_")
    base_model = cfg["base_model"]
    output_dir = cfg["output_dir"]
    max_seq_len = max(64, int(cfg.get("max_seq_len", 4096)))
    lora_r = max(1, int(cfg.get("lora_r", 16)))
    lora_alpha = max(1, int(cfg.get("lora_alpha", 32)))
    lora_dropout = float(cfg.get("lora_dropout", 0.05))
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    fp16 = bool(torch.cuda.is_available() and not bf16)
    compute_dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)

    quant_config = None
    if method != "full" and (method == "qlora" or bool(cfg.get("use_4bit", False))):
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {"trust_remote_code": True, "torch_dtype": compute_dtype}
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    if method == "qlora" and hasattr(model, "config"):
        model.config.use_cache = False

    peft_config = None
    if method != "full":
        from peft import LoraConfig

        lora_kwargs: Dict[str, Any] = {
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": "all-linear",
        }
        if method == "dora":
            lora_kwargs["use_dora"] = True
        peft_config = LoraConfig(**filter_kwargs(LoraConfig, lora_kwargs))

    train_ds = load_jsonl_dataset(cfg["train_path"], paradigm)
    val_ds = (
        load_jsonl_dataset(cfg["val_path"], paradigm)
        if cfg.get("val_path") and Path(cfg["val_path"]).is_file() and Path(cfg["val_path"]).stat().st_size > 0
        else None
    )

    common_args: Dict[str, Any] = {
        "output_dir": output_dir,
        "num_train_epochs": int(cfg.get("epochs", 3)),
        "learning_rate": float(cfg.get("learning_rate", 2e-4)),
        "per_device_train_batch_size": int(cfg.get("batch_size", 2)),
        "gradient_accumulation_steps": int(cfg.get("grad_accum", 4)),
        "logging_steps": 1,
        "save_strategy": "epoch",
        "bf16": bf16,
        "fp16": fp16,
        "report_to": "none",
    }
    if method == "qlora":
        common_args["gradient_checkpointing"] = True
        common_args["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        common_args["optim"] = "paged_adamw_8bit"
    if args.deepspeed:
        common_args["deepspeed"] = args.deepspeed

    import trl

    cfg_cls, tr_cls = select_trl_classes(trl, paradigm, common_args)
    apply_seq_len_args(cfg_cls, common_args, paradigm, max_seq_len)

    training_args = cfg_cls(**filter_kwargs(cfg_cls, common_args))

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": peft_config,
    }
    attach_tokenizer_kwarg(tr_cls, trainer_kwargs, tokenizer)
    if paradigm == "grpo":
        trainer_kwargs["reward_funcs"] = [build_grpo_reward_fn()]

    trainer = tr_cls(**filter_kwargs(tr_cls, trainer_kwargs))
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
'''


UNSLOTH_RUNNER_SOURCE = r'''#!/usr/bin/env python3
"""Auto-generated PanyaForge Unsloth training runner (SFT / DPO / ORPO / SimPO / KTO / GRPO)."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List


def filter_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def load_jsonl_dataset(path: str, paradigm: str):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=path, split="train")

    if paradigm == "sft_sharegpt":
        def _conv(ex: Dict[str, Any]) -> Dict[str, Any]:
            convs = ex.get("conversations") or []
            role_map = {"human": "user", "gpt": "assistant", "system": "system"}
            msgs = [
                {"role": role_map.get(c.get("from", "user"), c.get("from", "user")), "content": c.get("value", "")}
                for c in convs
                if isinstance(c, dict)
            ]
            return {"messages": msgs}
        if "conversations" in ds.column_names and "messages" not in ds.column_names:
            ds = ds.map(_conv)
    elif paradigm == "sft_alpaca":
        def _alpaca(ex: Dict[str, Any]) -> Dict[str, Any]:
            inst = str(ex.get("instruction") or "")
            inp = str(ex.get("input") or "")
            out = str(ex.get("output") or "")
            prompt = f"{inst}\n\n{inp}".strip() if inp else inst
            return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": out}]}
        if "instruction" in ds.column_names and "messages" not in ds.column_names:
            ds = ds.map(_alpaca)
    elif paradigm == "sft_completions":
        def _comp(ex: Dict[str, Any]) -> Dict[str, Any]:
            return {"text": f"{ex.get('prompt', '')}{ex.get('completion', '')}"}
        if "prompt" in ds.column_names and "completion" in ds.column_names and "text" not in ds.column_names:
            ds = ds.map(_comp)
    return ds


def build_grpo_reward_fn():
    def reward_func(completions: List[Any], **kwargs: Any) -> List[float]:
        truths = kwargs.get("ground_truth") or kwargs.get("answer") or kwargs.get("expected") or []
        rewards: List[float] = []
        for idx, comp in enumerate(completions):
            text = comp if isinstance(comp, str) else str(comp[-1].get("content", "") if isinstance(comp, list) and comp else comp)
            score = 0.1 if text.strip() else 0.0
            if idx < len(truths) and truths[idx] is not None:
                expected = str(truths[idx]).strip()
                if expected and expected in text:
                    score += 1.0
            rewards.append(score)
        return rewards
    return reward_func


def apply_seq_len_args(
    cfg_cls: Any,
    common_args: Dict[str, Any],
    paradigm: str,
    max_seq_len: int,
) -> None:
    sig = inspect.signature(cfg_cls.__init__).parameters
    half_len = max(32, max_seq_len // 2)
    comp_len = max(32, max_seq_len - half_len)
    if paradigm == "grpo":
        common_args["max_prompt_length"] = half_len
        common_args["max_completion_length"] = comp_len
    elif paradigm in ("dpo", "orpo", "simpo", "kto"):
        common_args["max_length"] = max_seq_len
        common_args["max_prompt_length"] = half_len
        common_args["max_completion_length"] = comp_len
    else:
        if "max_length" in sig:
            common_args["max_length"] = max_seq_len
        elif "max_seq_length" in sig:
            common_args["max_seq_length"] = max_seq_len
        else:
            common_args["max_length"] = max_seq_len


def select_trl_classes(trl_mod: Any, paradigm: str, common_args: Dict[str, Any]):
    if paradigm == "dpo":
        return trl_mod.DPOConfig, trl_mod.DPOTrainer
    if paradigm == "orpo":
        return trl_mod.ORPOConfig, trl_mod.ORPOTrainer
    if paradigm == "simpo":
        if hasattr(trl_mod, "CPOTrainer") and hasattr(trl_mod, "CPOConfig"):
            common_args["loss_type"] = "simpo"
            return trl_mod.CPOConfig, trl_mod.CPOTrainer
        return trl_mod.ORPOConfig, trl_mod.ORPOTrainer
    if paradigm == "kto":
        return trl_mod.KTOConfig, trl_mod.KTOTrainer
    if paradigm == "grpo":
        return trl_mod.GRPOConfig, trl_mod.GRPOTrainer
    return trl_mod.SFTConfig, trl_mod.SFTTrainer


def attach_tokenizer_kwarg(tr_cls: Any, trainer_kwargs: Dict[str, Any], tokenizer: Any) -> None:
    sig = inspect.signature(tr_cls.__init__).parameters
    if "processing_class" in sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig:
        trainer_kwargs["tokenizer"] = tokenizer
    else:
        trainer_kwargs["processing_class"] = tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paradigm = str(cfg.get("paradigm", "sft_chatml")).strip().lower().replace("-", "_")
    method = str(cfg.get("method", "qlora")).strip().lower().replace("-", "_")
    base_model = cfg["base_model"]
    output_dir = cfg["output_dir"]
    max_seq_len = max(64, int(cfg.get("max_seq_len", 4096)))
    lora_r = max(1, int(cfg.get("lora_r", 16)))
    lora_alpha = max(1, int(cfg.get("lora_alpha", 32)))
    lora_dropout = float(cfg.get("lora_dropout", 0.05))
    load_in_4bit = bool(method == "qlora" or (method != "full" and cfg.get("use_4bit", False)))
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    import torch
    from unsloth import FastLanguageModel

    if paradigm == "grpo":
        try:
            from unsloth import PatchFastRL
            PatchFastRL("GRPO", FastLanguageModel)
        except Exception:
            pass
    elif paradigm in ("dpo", "orpo", "simpo", "kto"):
        try:
            from unsloth import PatchDPOTrainer
            PatchDPOTrainer()
        except Exception:
            pass

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_len,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    if method == "qlora" and hasattr(model, "config"):
        model.config.use_cache = False

    if method != "full":
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth",
        )

    train_ds = load_jsonl_dataset(cfg["train_path"], paradigm)
    val_ds = (
        load_jsonl_dataset(cfg["val_path"], paradigm)
        if cfg.get("val_path") and Path(cfg["val_path"]).is_file() and Path(cfg["val_path"]).stat().st_size > 0
        else None
    )

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    fp16 = bool(torch.cuda.is_available() and not bf16)

    import trl

    common_args: Dict[str, Any] = {
        "output_dir": output_dir,
        "num_train_epochs": int(cfg.get("epochs", 3)),
        "learning_rate": float(cfg.get("learning_rate", 2e-4)),
        "per_device_train_batch_size": int(cfg.get("batch_size", 2)),
        "gradient_accumulation_steps": int(cfg.get("grad_accum", 4)),
        "logging_steps": 1,
        "save_strategy": "epoch",
        "optim": "paged_adamw_8bit" if method == "qlora" else "adamw_8bit",
        "bf16": bf16,
        "fp16": fp16,
        "report_to": "none",
    }
    if method == "qlora":
        common_args["gradient_checkpointing"] = True

    cfg_cls, tr_cls = select_trl_classes(trl, paradigm, common_args)
    apply_seq_len_args(cfg_cls, common_args, paradigm, max_seq_len)

    training_args = cfg_cls(**filter_kwargs(cfg_cls, common_args))
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
    }
    attach_tokenizer_kwarg(tr_cls, trainer_kwargs, tokenizer)
    if paradigm == "grpo":
        trainer_kwargs["reward_funcs"] = [build_grpo_reward_fn()]

    trainer = tr_cls(**filter_kwargs(tr_cls, trainer_kwargs))
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
'''


DEFAULT_DEEPSPEED_ZERO2: Dict[str, Any] = {
    "bf16": {"enabled": "auto"},
    "fp16": {"enabled": "auto"},
    "zero_optimization": {
        "stage": 2,
        "allgather_partitions": True,
        "allgather_bucket_size": 2e8,
        "overlap_comm": True,
        "reduce_scatter": True,
        "reduce_bucket_size": 2e8,
        "contiguous_gradients": True,
    },
    "gradient_accumulation_steps": "auto",
    "train_micro_batch_size_per_gpu": "auto",
}


# --- Backend Command Builders ------------------------------------------------


def write_runner_if_needed(path: Path, content: str, materialize: bool) -> str:
    if materialize:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        try:
            path.chmod(0o755)
        except OSError:
            pass
    return str(path)


def build_backend_command(cfg: Dict[str, Any], materialize: bool) -> List[str]:
    backend = cfg["backend"]
    paradigm = cfg["paradigm"]
    method = cfg["method"]
    output_dir = Path(cfg["output_dir"]).expanduser()
    config_path = cfg.get("config_path")
    num_gpus = int(cfg["num_gpus"])

    if backend == "mlx":
        if has_module("mlx_lm.__main__") or (not has_module("mlx_lm.lora") and not resolve_cli("mlx_lm.lora")):
            base_cmd = [sys.executable, "-m", "mlx_lm", "lora"]
        elif has_module("mlx_lm.lora"):
            base_cmd = [sys.executable, "-m", "mlx_lm.lora"]
        else:
            base_cmd = [resolve_cli("mlx_lm.lora") or "mlx_lm.lora"]

        if config_path:
            return base_cmd + ["--config", config_path]
        data_dir = str(Path(cfg["train_path"]).expanduser().parent)
        return base_cmd + [
            "--model",
            cfg["base_model"],
            "--train",
            "--data",
            data_dir,
            "--adapter-path",
            str(output_dir),
            "--batch-size",
            str(cfg["batch_size"]),
            "--learning-rate",
            str(cfg["learning_rate"]),
            "--max-seq-length",
            str(cfg["max_seq_len"]),
        ]

    if backend == "trl":
        runner = write_runner_if_needed(output_dir / "panyaforge_trl_runner.py", TRL_RUNNER_SOURCE, materialize)
        if num_gpus > 1:
            accel = resolve_cli("accelerate") or "accelerate"
            return [accel, "launch", "--num_processes", str(num_gpus), runner, "--config", cfg["job_config_path"]]
        return [sys.executable, runner, "--config", cfg["job_config_path"]]

    if backend == "unsloth":
        runner = write_runner_if_needed(output_dir / "panyaforge_unsloth_runner.py", UNSLOTH_RUNNER_SOURCE, materialize)
        return [sys.executable, runner, "--config", cfg["job_config_path"]]

    if backend == "llama_factory":
        cli = resolve_cli("llamafactory-cli") or "llamafactory-cli"
        target_cfg = config_path or str(output_dir / "llamafactory.yaml")
        if not config_path and materialize:
            stage = "dpo" if paradigm == "dpo" else ("orpo" if paradigm == "orpo" else ("kto" if paradigm == "kto" else ("pt" if paradigm == "cpt" else "sft")))
            yaml_lines = [
                f"model_name_or_path: {cfg['base_model']}",
                f"stage: {stage}",
                "do_train: true",
                f"finetuning_type: {'full' if method == 'full' else 'lora'}",
                f"lora_rank: {cfg['lora_r']}",
                f"lora_alpha: {cfg['lora_alpha']}",
                f"lora_dropout: {cfg['lora_dropout']}",
                f"output_dir: {output_dir}",
                f"per_device_train_batch_size: {cfg['batch_size']}",
                f"gradient_accumulation_steps: {cfg['grad_accum']}",
                f"learning_rate: {cfg['learning_rate']}",
                f"num_train_epochs: {cfg['epochs']}",
                f"cutoff_len: {cfg['max_seq_len']}",
                "logging_steps: 1",
            ]
            if method == "qlora" or cfg["use_4bit"]:
                yaml_lines.append("quantization_bit: 4")
            write_runner_if_needed(Path(target_cfg), "\n".join(yaml_lines) + "\n", True)
        return [cli, "train", target_cfg]

    if backend == "axolotl":
        accel = resolve_cli("accelerate") or "accelerate"
        target_cfg = config_path or str(output_dir / "axolotl.yaml")
        cmd = [accel, "launch"]
        if num_gpus > 1:
            cmd.extend(["--num_processes", str(num_gpus)])
        cmd.extend(["-m", "axolotl.cli.train", target_cfg])
        return cmd

    if backend == "torchtune":
        tune_cli = resolve_cli("tune") or "tune"
        if paradigm == "dpo":
            recipe = "dpo_distributed" if num_gpus > 1 else "dpo_single_device"
        elif method == "full":
            recipe = "full_finetune_distributed" if num_gpus > 1 else "full_finetune_single_device"
        else:
            recipe = "lora_finetune_distributed" if num_gpus > 1 else "lora_finetune_single_device"
        cmd = [tune_cli, "run"]
        if num_gpus > 1:
            cmd.extend(["--nproc_per_node", str(num_gpus)])
        cmd.append(recipe)
        if config_path:
            cmd.extend(["--config", config_path])
        else:
            cmd.extend([
                f"output_dir={output_dir}",
                f"epochs={cfg['epochs']}",
                f"batch_size={cfg['batch_size']}",
                f"gradient_accumulation_steps={cfg['grad_accum']}",
            ])
        return cmd

    if backend == "verl":
        half_len = max(128, cfg["max_seq_len"] // 2)
        cmd = [
            sys.executable,
            "-m",
            "verl.trainer.main_ppo",
            "algorithm.adv_estimator=grpo",
            f"data.train_files={cfg['train_path']}",
            f"actor_rollout_ref.model.path={cfg['base_model']}",
            f"actor_rollout_ref.actor.optim.lr={cfg['learning_rate']}",
            f"data.train_batch_size={cfg['batch_size']}",
            f"data.max_prompt_length={half_len}",
            f"data.max_response_length={half_len}",
            f"trainer.total_epochs={cfg['epochs']}",
            f"trainer.n_gpus_per_node={num_gpus}",
            f"trainer.default_local_dir={output_dir}",
        ]
        if cfg.get("val_path"):
            cmd.append(f"data.val_files={cfg['val_path']}")
        if config_path:
            cp = Path(config_path)
            cmd.extend(["--config-path", str(cp.parent), "--config-name", cp.stem])
        return cmd

    if backend == "deepspeed":
        ds_cli = resolve_cli("deepspeed") or "deepspeed"
        runner = write_runner_if_needed(output_dir / "panyaforge_trl_runner.py", TRL_RUNNER_SOURCE, materialize)
        ds_cfg = config_path or str(output_dir / "ds_zero2.json")
        if config_path and Path(config_path).is_file():
            try:
                wrapper = json.loads(Path(config_path).read_text(encoding="utf-8"))
                nested = wrapper.get("deepspeed_config_file") if isinstance(wrapper, dict) else None
                if isinstance(nested, str) and nested.strip():
                    ds_cfg = nested.strip()
            except (OSError, ValueError):
                pass
        if not config_path and materialize:
            write_runner_if_needed(
                Path(ds_cfg),
                json.dumps(DEFAULT_DEEPSPEED_ZERO2, indent=2) + "\n",
                True,
            )
        return [
            ds_cli,
            f"--num_gpus={num_gpus}",
            runner,
            "--config",
            cfg["job_config_path"],
            "--deepspeed",
            ds_cfg,
        ]

    if backend == "ms_swift":
        swift_cli = resolve_ms_swift_cli() or "swift"
        if paradigm in ("dpo", "orpo", "simpo", "kto", "grpo"):
            subcmd = "rlhf"
        elif paradigm == "cpt":
            subcmd = "pt"
        else:
            subcmd = "sft"

        cmd = [
            swift_cli,
            subcmd,
            "--model",
            cfg["base_model"],
            "--dataset",
            cfg["train_path"],
            "--train_type",
            "full" if method == "full" else "lora",
            "--num_train_epochs",
            str(cfg["epochs"]),
            "--learning_rate",
            str(cfg["learning_rate"]),
            "--per_device_train_batch_size",
            str(cfg["batch_size"]),
            "--gradient_accumulation_steps",
            str(cfg["grad_accum"]),
            "--max_length",
            str(cfg["max_seq_len"]),
            "--output_dir",
            str(output_dir),
            "--logging_steps",
            "1",
        ]
        if subcmd == "rlhf":
            cmd.extend(["--rlhf_type", paradigm])
        if cfg.get("val_path"):
            cmd.extend(["--val_dataset", str(cfg["val_path"])])
        if method != "full":
            cmd.extend([
                "--lora_rank",
                str(cfg["lora_r"]),
                "--lora_alpha",
                str(cfg["lora_alpha"]),
                "--lora_dropout",
                str(cfg["lora_dropout"]),
            ])
        if method == "qlora" or cfg["use_4bit"]:
            cmd.extend(["--quant_bits", "4"])
        if method == "dora":
            cmd.extend(["--use_dora", "true"])
        return cmd

    raise ValueError(f"unsupported backend: {backend}")


# --- Progress & Loss Log Parser ----------------------------------------------


RE_MLX_TRAIN = re.compile(
    r"\bIter\s+(\d+)\s*:\s*Train\s+loss\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
RE_MLX_VAL = re.compile(
    r"\bIter\s+(\d+)\s*:\s*Val\s+loss\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
RE_STEP_TOTAL = re.compile(
    r"\b(?:step|iter|iteration)\s*[:=]?\s*(\d+)\s*/\s*(\d+)\b",
    re.IGNORECASE,
)
RE_TQDM_FRAC = re.compile(r"\b(\d+)%\s*\|[^|]*\|\s*(\d+)\s*/\s*(\d+)\b")
RE_STEP_ONLY = re.compile(r"\b(?:global_step|step|iter)\s*[:=]\s*(\d+)\b", re.IGNORECASE)
RE_LOSS_KV = re.compile(
    r"\b(?:train[_/])?loss\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
RE_DICT_BLOCK = re.compile(
    r"\{[^{}]*(?:'loss'|\"loss\"|'train_loss'|\"train_loss\"|'eval_loss'|\"eval_loss\")[^{}]*\}"
)


def _to_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


class ProgressTracker:
    def __init__(self, estimated_total: int, total_epochs: int) -> None:
        self.step: int = 0
        self.total: int = max(1, estimated_total)
        self.total_epochs: int = max(1, total_epochs)
        self.last_loss: Optional[float] = None

    def parse_line(self, line: str) -> Optional[Dict[str, Any]]:
        step: Optional[int] = None
        total: Optional[int] = None
        loss: Optional[float] = None
        val_loss: Optional[float] = None

        # 1. MLX format: "Iter 10: Train loss 1.234, ..." / "Iter 10: Val loss 1.123"
        m = RE_MLX_TRAIN.search(line)
        if m:
            step = int(m.group(1))
            loss = _to_float(m.group(2))
        else:
            mv = RE_MLX_VAL.search(line)
            if mv:
                step = int(mv.group(1))
                val_loss = _to_float(mv.group(2))

        # 2. Dict log format: "{'loss': 0.98, 'learning_rate': 1e-4, 'epoch': 0.5}"
        dm = RE_DICT_BLOCK.search(line)
        if dm:
            parsed: Optional[Dict[str, Any]] = None
            blob = dm.group(0)
            try:
                candidate = ast.literal_eval(blob)
                if isinstance(candidate, dict):
                    parsed = candidate
            except Exception:
                try:
                    candidate = json.loads(blob)
                    if isinstance(candidate, dict):
                        parsed = candidate
                except Exception:
                    parsed = None
            if parsed is not None:
                loss = _to_float(parsed.get("loss", parsed.get("train_loss")))
                if "eval_loss" in parsed:
                    val_loss = _to_float(parsed.get("eval_loss"))
                if "step" in parsed or "global_step" in parsed:
                    try:
                        step = int(parsed.get("step", parsed.get("global_step")))
                    except (TypeError, ValueError):
                        pass
                elif "epoch" in parsed and self.total > 0:
                    ep = _to_float(parsed.get("epoch"))
                    if ep is not None and ep >= 0:
                        inferred = int(round((ep / float(self.total_epochs)) * self.total))
                        step = max(self.step + 1, inferred)
                if step is None and loss is not None:
                    step = self.step + 1

        # 3. Explicit step/total or tqdm bar: "step 5/100" or "50%|...| 50/100"
        sm = RE_STEP_TOTAL.search(line)
        if sm:
            step = int(sm.group(1))
            total = int(sm.group(2))
        else:
            tm = RE_TQDM_FRAC.search(line)
            if tm:
                step = int(tm.group(2))
                total = int(tm.group(3))
            elif step is None:
                so = RE_STEP_ONLY.search(line)
                if so:
                    step = int(so.group(1))

        if loss is None:
            lm = RE_LOSS_KV.search(line)
            if lm:
                loss = _to_float(lm.group(1))

        if step is None and loss is None and val_loss is None:
            return None

        if total is not None and total > 0:
            self.total = total
        if step is not None and step >= 0:
            self.step = step
        elif loss is not None:
            self.step += 1

        if loss is not None:
            self.last_loss = loss

        effective_total = max(self.total, self.step, 1)
        pct = round(min(100.0, (self.step / float(effective_total)) * 100.0), 2)
        event: Dict[str, Any] = {
            "event": "step",
            "step": self.step,
            "total": effective_total,
            "loss": loss if loss is not None else self.last_loss,
            "progress_pct": pct,
        }
        if val_loss is not None:
            event["val_loss"] = val_loss
        return event


# --- Execution ---------------------------------------------------------------


def terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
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
    train_file, train_rows = count_nonempty_jsonl_lines(cfg["train_path"], validate_first_n=5)
    cmd = build_backend_command(cfg, materialize=False)

    emit_event({
        "event": "start",
        "backend": cfg["backend"],
        "paradigm": cfg["paradigm"],
        "method": cfg["method"],
        "dry_run": True,
        "train_path": str(train_file),
        "train_rows": train_rows,
        "total": 2,
        "command": cmd,
    })
    emit_event({
        "event": "step",
        "step": 1,
        "total": 2,
        "loss": None,
        "progress_pct": 50.0,
        "message": f"Validated config and dataset ({train_rows} non-empty rows)",
    })
    emit_event({
        "event": "step",
        "step": 2,
        "total": 2,
        "loss": None,
        "progress_pct": 100.0,
        "message": f"Planned {cfg['backend']} launch command",
    })
    emit_event({
        "event": "done",
        "status": "completed",
        "dry_run": True,
        "exit_code": 0,
        "train_rows": train_rows,
        "output_dir": cfg["output_dir"],
        "command": cmd,
    })
    return 0


def run_training(cfg: Dict[str, Any]) -> int:
    train_file, train_rows = count_nonempty_jsonl_lines(cfg["train_path"])
    Path(cfg["output_dir"]).expanduser().mkdir(parents=True, exist_ok=True)
    cmd = build_backend_command(cfg, materialize=True)
    est_total = estimate_total_steps(cfg, train_rows)

    emit_event({
        "event": "start",
        "backend": cfg["backend"],
        "paradigm": cfg["paradigm"],
        "method": cfg["method"],
        "dry_run": False,
        "train_path": str(train_file),
        "train_rows": train_rows,
        "total": est_total,
        "command": cmd,
    })

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    child: Optional[subprocess.Popen[str]] = None
    received_signal: List[int] = []

    def handle_signal(signum: int, _frame: Any) -> None:
        if not received_signal:
            received_signal.append(signum)
        if child is not None:
            terminate_process_group(child)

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
            emit_event({"event": "error", "message": f"command not found: {cmd[0]} ({exc})"})
            emit_event({
                "event": "done",
                "status": "failed",
                "dry_run": False,
                "exit_code": 127,
                "command": cmd,
                "output_dir": cfg["output_dir"],
                "error": f"command not found: {cmd[0]}",
            })
            return 127

        tracker = ProgressTracker(est_total, cfg["epochs"])
        assert child.stdout is not None
        for raw_line in child.stdout:
            line = raw_line.rstrip("\r\n")
            if line:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
                ev = tracker.parse_line(line)
                if ev is not None:
                    emit_event(ev)

        exit_code = child.wait()
        if received_signal:
            sig = received_signal[0]
            emit_event({
                "event": "done",
                "status": "cancelled",
                "dry_run": False,
                "exit_code": 128 + sig,
                "signal": sig,
                "command": cmd,
                "output_dir": cfg["output_dir"],
            })
            return 128 + sig

        status = "completed" if exit_code == 0 else "failed"
        done_payload: Dict[str, Any] = {
            "event": "done",
            "status": status,
            "dry_run": False,
            "exit_code": exit_code,
            "command": cmd,
            "output_dir": cfg["output_dir"],
            "last_step": tracker.step,
            "last_loss": tracker.last_loss,
        }
        if exit_code != 0:
            done_payload["error"] = f"{cfg['backend']} exited with code {exit_code}"
        emit_event(done_payload)
        return exit_code
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


# --- CLI Entrypoint ----------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PanyaForge ML training bridge")
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Probe available ML Python libraries, CLIs, and accelerators as compact JSON.",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="Path to the JSON job config written by PanyaForge.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config & dataset, emit planned launch command and dry-run events, then exit 0.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.check_env:
        payload = check_env()
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        return 0

    if not args.config:
        sys.stderr.write("error: either --check-env or --config PATH is required\n")
        return 2

    try:
        cfg = load_and_validate_config(args.config)
        if args.dry_run:
            return run_dry_run(cfg)
        return run_training(cfg)
    except Exception as exc:
        emit_event({"event": "error", "message": str(exc)})
        emit_event({"event": "done", "status": "failed", "exit_code": 1, "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
