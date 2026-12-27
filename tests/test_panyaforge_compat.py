"""End-to-end CLI test suite for PanyaForge via `python3 panyaforge_cli.py ...`.

Run: python3 tests/test_panyaforge_compat.py
Uses an isolated temp store (`PANYAFORGE_HOME` / `DATA_FACTORY_HOME`), a fake
home directory, and `DATA_FACTORY_NO_OPEN=1` / `PANYAFORGE_NO_OPEN=1`; never
touches real `~/.data-factory` or `~/.panyaforge`.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
FACTORY_PY = REPO_DIR / "panyaforge_cli.py"
KEY = "sk-" + "a" * 30


def write_jsonl(path: Path, rows, trailing: str = "not json\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(body + trailing, encoding="utf-8")


def read_jsonl(path: Path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def build_base_env(store: Path) -> dict:
    iso_home = store / "_isolated_home"
    iso_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PANYAFORGE_HOME"] = str(store)
    env["DATA_FACTORY_HOME"] = str(store)
    env["PANYAFORGE_NO_OPEN"] = "1"
    env["DATA_FACTORY_NO_OPEN"] = "1"
    env["HOME"] = str(iso_home)
    env["USERPROFILE"] = str(iso_home)
    env["HF_HOME"] = str(iso_home / "hf")
    env["XDG_CONFIG_HOME"] = str(iso_home / ".config")
    return env


def run_cli(args, env, stdin_text=None, check=True):
    res = subprocess.run(
        [sys.executable, str(FACTORY_PY), *args],
        env=env,
        input=stdin_text,
        capture_output=True,
        text=True,
    )
    if check and res.returncode != 0:
        raise AssertionError(
            f"CLI failed ({res.returncode}): panyaforge_cli.py {' '.join(args)}\n"
            f"--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
        )
    return res


def run_json(args, env):
    res = run_cli(args, env)
    try:
        return json.loads(res.stdout)
    except ValueError as exc:
        raise AssertionError(
            f"Expected JSON from panyaforge_cli.py {' '.join(args)}: {exc}\n"
            f"--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
        ) from exc


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="panyaforge-test-")).resolve()
    try:
        _run_suite(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ok")


def _run_suite(tmp: Path) -> None:
    store = tmp / "store"
    sessions = store / "sessions"
    home = tmp / "home"
    env = build_base_env(store)

    # ------------------------------------------------------------------
    # 1. collect --home <fake_home>
    # ------------------------------------------------------------------
    # Legacy backward-compatibility fixtures + Thai normalization / PII / GRPO fixtures
    write_jsonl(
        home / ".claude/projects/p/s1.jsonl",
        [
            {
                "type": "user",
                "timestamp": "t1",
                "cwd": "/w",
                "message": {"role": "user", "content": f"hi {KEY}"},
            },
            {
                "type": "user",
                "message": {"role": "user", "content": [{"type": "tool_result", "content": "x"}]},
            },
            {
                "type": "user",
                "message": {"role": "user", "content": "<task-notification>done</task-notification>"},
            },
            {
                "type": "user",
                "isMeta": True,
                "message": {"role": "user", "content": "injected"},
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "model": "m",
                    "content": [
                        {"type": "thinking", "thinking": "hm"},
                        {"type": "text", "text": "hello"},
                    ],
                },
            },
            {"type": "api-request-blob", "message": {"role": "user", "content": "noise"}},
        ],
    )
    write_jsonl(
        home / ".claude/projects/p/s2_thai.jsonl",
        [
            {
                "type": "user",
                "timestamp": "2026-12-20T10:00:00Z",
                "cwd": "/workspace/thai",
                "message": {
                    "role": "user",
                    "content": (
                        "ช่วยอธิบายหลักการทำงานของ QLoRA และการจัดการ VRAM บนการ์ดจอ RTX "
                        f"พร้อมส่งรายงานไปที่ thai.admin@example.co.th ด้วยคีย์ {KEY}"
                    ),
                },
            },
            {
                "type": "assistant",
                "timestamp": "2026-12-20T10:00:05Z",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "QLoRA บีบอัดโมเดลฐานเป็น 4-bit NF4 แล้วฝึกอะแดปเตอร์ LoRA "
                                "ทำให้ผลลัพธ์\u0E40\u0E40ม่นยำและช่วยลดน\u0E33\u0E49หนักของหน่วยความจำ VRAM "
                                "บนการ์ดจอ RTX ได้มากกว่าครึ่ง ติดต่อผู้ดูแลได้ที่ thai.admin@example.co.th "
                                "หรือโทร 081-234-5678 เพื่อรับสคริปต์ตั้งค่าเพิ่มเติมครับ"
                            ),
                        }
                    ],
                },
            },
            {
                "type": "user",
                "timestamp": "2026-12-20T10:01:00Z",
                "cwd": "/workspace/thai",
                "message": {
                    "role": "user",
                    "content": "Calculate 17 * 24 and return the exact integer.",
                },
            },
            {
                "type": "assistant",
                "timestamp": "2026-12-20T10:01:02Z",
                "message": {
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {
                            "type": "text",
                            "text": "To compute 17 * 24 step by step: 17 * 20 = 340 and 17 * 4 = 68, so the exact integer answer is 408.",
                        }
                    ],
                },
            },
        ],
    )
    write_jsonl(
        home / ".codex/sessions/2026/01/01/r1.jsonl",
        [
            {"type": "session_meta", "payload": {"cwd": "/c"}},
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "sys"}],
                },
            },
            {
                "type": "response_item",
                "timestamp": "t",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "q"}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "a"}],
                },
            },
        ],
    )
    write_jsonl(
        home / ".codex/sessions/2026/01/02/r2_rust.jsonl",
        [
            {"type": "session_meta", "payload": {"cwd": "/repo/rust", "model": "gpt-5-codex"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-21T08:00:00Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Explain how the Rust borrow checker prevents mutable aliasing bugs at compile time.",
                        }
                    ],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-21T08:00:04Z",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": (
                                "The Rust borrow checker enforces aliasing XOR mutability across every reference lifetime:\n\n"
                                "- Multiple shared immutable references (`&T`) may coexist safely.\n"
                                "- Only one exclusive mutable reference (`&mut T`) may exist at a time, eliminating data races before compilation finishes."
                            ),
                        }
                    ],
                },
            },
        ],
    )
    write_jsonl(
        home / ".gemini/tmp/x/chats/g1.jsonl",
        [
            {"sessionId": "g"},
            {"type": "user", "content": [{"text": "gq"}]},
            {"type": "gemini", "content": "ga"},
        ],
    )
    write_jsonl(
        home / ".gemini/antigravity/brain/B1/.system_generated/logs/transcript_full.jsonl",
        [
            {"source": "SYSTEM", "content": "sys"},
            {"source": "USER_EXPLICIT", "content": "aq"},
            {"source": "MODEL", "content": "aa"},
        ],
    )

    run_cli(["collect", "--home", str(home)], env)

    c1 = read_jsonl(sessions / "claude-code/s1.jsonl")
    assert [(r["role"], r["text"]) for r in c1] == [
        ("user", "hi [REDACTED]"),
        ("assistant", "hello"),
    ], c1
    assert c1[0]["cwd"] == "/w" and c1[0]["ts"] == "t1" and c1[1]["model"] == "m", c1

    c2 = read_jsonl(sessions / "claude-code/s2_thai.jsonl")
    assert len(c2) == 4 and "QLoRA" in c2[0]["text"] and "ช่วยอธิบาย" in c2[0]["text"], c2
    assert KEY not in json.dumps(c2) and "[REDACTED]" in c2[0]["text"], c2

    x1 = read_jsonl(sessions / "codex/r1.jsonl")
    assert [(r["role"], r["text"], r["cwd"]) for r in x1] == [
        ("user", "q", "/c"),
        ("assistant", "a", "/c"),
    ], x1
    assert [r["text"] for r in read_jsonl(sessions / "gemini/g1.jsonl")] == ["gq", "ga"]
    assert [r["text"] for r in read_jsonl(sessions / "antigravity/B1.jsonl")] == ["aq", "aa"]

    # Unchanged sources must be skipped on the next incremental collect run (mtime preserved)
    before_mtime = (sessions / "codex/r1.jsonl").stat().st_mtime_ns
    run_cli(["collect", "--home", str(home)], env)
    assert (sessions / "codex/r1.jsonl").stat().st_mtime_ns == before_mtime

    # ------------------------------------------------------------------
    # 2. import ChatGPT .zip and Claude.ai .json
    # ------------------------------------------------------------------
    shared_prompt = "How should I prevent train/test leakage when splitting conversational datasets?"
    chatgpt_zip = tmp / "chatgpt.zip"
    with zipfile.ZipFile(chatgpt_zip, "w") as zf:
        zf.writestr(
            "conversations.json",
            json.dumps(
                [
                    {
                        "id": "c1",
                        "mapping": {
                            "b": {
                                "message": {
                                    "author": {"role": "assistant"},
                                    "create_time": 2,
                                    "content": {"parts": ["A"]},
                                }
                            },
                            "a": {
                                "message": {
                                    "author": {"role": "user"},
                                    "create_time": 1,
                                    "content": {"parts": ["Q", {"img": 1}]},
                                }
                            },
                            "root": {"message": None},
                        },
                    },
                    {
                        "id": "c2",
                        "mapping": {
                            "u": {
                                "message": {
                                    "author": {"role": "user"},
                                    "create_time": 10,
                                    "content": {"parts": [shared_prompt]},
                                }
                            },
                            "a": {
                                "message": {
                                    "author": {"role": "assistant"},
                                    "create_time": 20,
                                    "content": {
                                        "parts": [
                                            "Group every turn by session identifier using a deterministic hash before assigning train, val, and test splits so no multi-turn conversation ever appears in both training and evaluation."
                                        ]
                                    },
                                }
                            },
                        },
                    },
                ],
                ensure_ascii=False,
            ),
        )
    run_cli(["import", str(chatgpt_zip)], env)
    assert [(r["role"], r["text"]) for r in read_jsonl(sessions / "chatgpt/c1.jsonl")] == [
        ("user", "Q"),
        ("assistant", "A"),
    ]
    assert len(read_jsonl(sessions / "chatgpt/c2.jsonl")) == 2

    claude_json = tmp / "conversations.json"
    claude_json.write_text(
        json.dumps(
            [
                {
                    "uuid": "u1",
                    "chat_messages": [
                        {"sender": "human", "text": "cq"},
                        {"sender": "assistant", "text": "ca"},
                    ],
                },
                {
                    "uuid": "u2",
                    "chat_messages": [
                        {"sender": "human", "text": shared_prompt},
                        {
                            "sender": "assistant",
                            "text": "Split randomly by line after shuffling.",
                        },
                    ],
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    run_cli(["import", str(claude_json)], env)
    assert [(r["role"], r["text"]) for r in read_jsonl(sessions / "claude-chat/u1.jsonl")] == [
        ("user", "cq"),
        ("assistant", "ca"),
    ]
    assert len(read_jsonl(sessions / "claude-chat/u2.jsonl")) == 2

    # ------------------------------------------------------------------
    # 3. ocr folder with train/val/test overlap
    # ------------------------------------------------------------------
    ds = tmp / "ocrset"
    for name in ("a.jpg", "b.jpg", "sub/c.jpg", "raw/z.jpg"):
        (ds / name).parent.mkdir(parents=True, exist_ok=True)
        (ds / name).write_bytes(b"img")
    write_jsonl(
        ds / "train_manifest.jsonl",
        [
            {"image": "a.jpg", "text": "ก"},
            {"image": str(ds / "b.jpg"), "text": "ข", "source": "s"},
            {"image": "gone.jpg", "text": "x"},
            {"image": "a.jpg", "text": ""},
        ],
    )
    write_jsonl(ds / "eval/test_set/manifest.jsonl", [{"image": "../../b.jpg", "text": "ข"}])
    write_jsonl(ds / "sub/val.jsonl", [{"image": "c.jpg", "text": "ค"}])
    write_jsonl(ds / "preds/model.jsonl", [{"id": 1, "pred": "x"}])
    write_jsonl(ds / "raw/dump.jsonl", [{"image": "z.jpg", "text": "z"}])
    write_jsonl(ds / "ignored_raw.jsonl", [{"image": "a.jpg", "text": "should-ignore"}])

    run_cli(["ocr", str(ds)], env)
    ocr_rows = read_jsonl(store / "ocr/ocrset.jsonl")
    got_splits = {Path(r["image"]).name: r["split"] for r in ocr_rows}
    assert got_splits == {"a.jpg": "train", "b.jpg": "test", "c.jpg": "val"}, got_splits
    prof = json.loads((store / "profile.json").read_text(encoding="utf-8"))
    assert (prof["ocr_pairs"], prof["ocr_test"]) == (2, 1), prof

    # 3b. asr folder with train/val/test overlap + sidecar .txt
    asr_ds = tmp / "asrset"
    for name in ("clip_a.wav", "clip_b.flac", "val/clip_c.mp3"):
        (asr_ds / name).parent.mkdir(parents=True, exist_ok=True)
        (asr_ds / name).write_bytes(b"audio")
    (asr_ds / "clip_a.txt").write_text("สวัสดีครับ\n", encoding="utf-8")
    write_jsonl(
        asr_ds / "train_manifest.jsonl",
        [
            {"audio": "clip_b.flac", "text": "ทดสอบเสียง"},
            {"audio": "missing.wav", "text": "skip"},
        ],
    )
    write_jsonl(
        asr_ds / "eval/test_set/manifest.jsonl",
        [{"audio": "../../clip_b.flac", "text": "ทดสอบเสียง"}],
    )
    write_jsonl(
        asr_ds / "val/val.jsonl",
        [{"audio": "clip_c.mp3", "text": "เสียงตรวจสอบ"}],
    )

    run_cli(["asr", str(asr_ds)], env)
    asr_rows = read_jsonl(store / "asr/asrset.jsonl")
    got_asr_splits = {Path(r["audio"]).name: r["split"] for r in asr_rows}
    assert got_asr_splits == {
        "clip_a.wav": "train",
        "clip_b.flac": "test",
        "clip_c.mp3": "val",
    }, got_asr_splits
    prof = json.loads((store / "profile.json").read_text(encoding="utf-8"))
    assert (prof["asr_pairs"], prof["asr_test"]) == (2, 1), prof

    # ------------------------------------------------------------------
    # 4. preprocess --json
    # ------------------------------------------------------------------
    prep = run_json(["preprocess", "--json"], env)
    assert prep["input_records"] >= 4, prep
    assert prep["output_records"] >= 1, prep
    assert prep["thai_normalizations"] >= 1, prep
    assert prep["pii_redactions"] >= 1, prep
    assert isinstance(prep.get("split_counts"), dict), prep
    assert sum(prep["split_counts"].values()) == prep["output_records"], prep

    proc_train = store / "processed/train.jsonl"
    proc_all = store / "processed/all_clean.jsonl"
    assert proc_train.is_file() and proc_train.stat().st_size > 0
    assert (store / "reports/preprocess_report.json").is_file()
    all_clean_text = proc_all.read_text(encoding="utf-8")
    assert "แม่นยำ" in all_clean_text and "น้ำหนัก" in all_clean_text, all_clean_text
    assert "[EMAIL]" in all_clean_text and "thai.admin@example.co.th" not in all_clean_text
    assert KEY not in all_clean_text

    # ------------------------------------------------------------------
    # 5. export --paradigm ... --json
    # ------------------------------------------------------------------
    for paradigm in ("sft_chatml", "dpo", "grpo", "vision_ocr", "speech_asr"):
        exp = run_json(["export", "--paradigm", paradigm, "--json"], env)
        assert exp["paradigm"] == paradigm, exp
        for key in ("train_path", "val_path", "test_path", "config_path", "script_path"):
            p = Path(exp[key])
            assert p.is_file(), f"missing {key} for {paradigm}: {p}"

        total_exported = exp["train_count"] + exp["val_count"] + exp["test_count"]
        if paradigm == "sft_chatml":
            assert exp["train_count"] >= 1, exp
            legacy_train = store / "train.jsonl"
            assert legacy_train.is_file(), "legacy train.jsonl must be written for sft_chatml"
            legacy_rows = read_jsonl(legacy_train)
            assert len(legacy_rows) == total_exported and len(legacy_rows) >= 1, legacy_rows
            assert all("messages" in row and len(row["messages"]) >= 2 for row in legacy_rows)
        elif paradigm == "dpo":
            assert total_exported >= 1, exp
            dpo_rows = (
                read_jsonl(Path(exp["train_path"]))
                + read_jsonl(Path(exp["val_path"]))
                + read_jsonl(Path(exp["test_path"]))
            )
            assert len(dpo_rows) == total_exported and all(
                r.get("prompt") and r.get("chosen") and r.get("rejected") and r["chosen"] != r["rejected"]
                for r in dpo_rows
            ), dpo_rows
        elif paradigm == "grpo":
            assert total_exported >= 1, exp
            grpo_rows = (
                read_jsonl(Path(exp["train_path"]))
                + read_jsonl(Path(exp["val_path"]))
                + read_jsonl(Path(exp["test_path"]))
            )
            assert len(grpo_rows) == total_exported and all(
                r.get("prompt") and r.get("ground_truth") and r.get("verifier")
                for r in grpo_rows
            ), grpo_rows
        elif paradigm == "vision_ocr":
            assert (exp["train_count"], exp["val_count"], exp["test_count"]) == (1, 1, 1), exp
            train_ocr_txt = Path(exp["train_path"]).read_text(encoding="utf-8")
            test_ocr_txt = Path(exp["test_path"]).read_text(encoding="utf-8")
            assert "b.jpg" in test_ocr_txt and "b.jpg" not in train_ocr_txt
        elif paradigm == "speech_asr":
            assert (exp["train_count"], exp["val_count"], exp["test_count"]) == (1, 1, 1), exp
            train_asr_txt = Path(exp["train_path"]).read_text(encoding="utf-8")
            test_asr_txt = Path(exp["test_path"]).read_text(encoding="utf-8")
            assert "clip_b.flac" in test_asr_txt and "clip_b.flac" not in train_asr_txt

    # ------------------------------------------------------------------
    # 6. postprocess --paradigm sft_chatml --json
    # ------------------------------------------------------------------
    post = run_json(["postprocess", "--paradigm", "sft_chatml", "--json"], env)
    assert post["input_rows"] >= 1 and post["valid_rows"] >= 1, post
    assert post["valid_rows"] <= post["input_rows"], post
    post_out = Path(post["output_path"])
    assert post_out.is_file() and len(read_jsonl(post_out)) == post["valid_rows"], post
    assert (store / "reports/postprocess_report.json").is_file()

    # ------------------------------------------------------------------
    # 7. deploy --list-engines --json & --engine ... --json (RTX + Apple Silicon)
    # ------------------------------------------------------------------
    engines = run_json(["deploy", "--list-engines", "--json"], env)
    assert isinstance(engines, list), engines
    expected_engines = {
        "vllm",
        "sglang",
        "tensorrt_llm",
        "mlx",
        "llama_cpp",
        "ollama",
        "exllama_v2",
        "onnx_genai",
        "openvino",
    }
    engine_ids = {e["id"] for e in engines}
    assert engine_ids == expected_engines and len(engines) == 9, engines

    deploy_cases = [
        ("vllm", "Qwen/Qwen2.5-7B-Instruct", "rtx_4090_24g"),
        ("sglang", "Qwen/Qwen2.5-7B-Instruct", "rtx_4090_24g"),
        ("tensorrt_llm", "Qwen/Qwen2.5-7B-Instruct", "rtx_4090_24g"),
        ("mlx", "mlx-community/Qwen2.5-7B-Instruct-4bit", "apple_silicon"),
    ]
    for engine, model, gpu_profile in deploy_cases:
        plan = run_json(
            [
                "deploy",
                "--engine",
                engine,
                "--model",
                model,
                "--gpu-profile",
                gpu_profile,
                "--json",
            ],
            env,
        )
        assert plan["engine"] == engine, plan
        assert plan["estimated_vram_gb"] > 0, plan
        assert plan["serve_command"].strip(), plan
        assert "http" in plan["openai_endpoint"], plan
        assert isinstance(plan["config_files"], dict) and len(plan["config_files"]) >= 1, plan
        if engine in ("vllm", "sglang", "tensorrt_llm"):
            assert plan.get("docker_command"), f"expected docker_command for {engine}: {plan}"
            assert "4090" in plan["target_hardware"] or "RTX" in plan["target_hardware"], plan
        else:
            assert "mlx_lm" in plan["serve_command"], plan
            assert len(plan.get("quantize_commands") or []) >= 1, plan
            assert "Apple" in plan["target_hardware"] or "MLX" in plan["title"], plan

    # ------------------------------------------------------------------
    # 7b. hf catalog --json & hf local --json
    # ------------------------------------------------------------------
    catalog = run_json(["hf", "catalog", "--json"], env)
    assert isinstance(catalog, list) and len(catalog) >= 15, (
        f"expected >= 15 curated models, got {len(catalog)}"
    )
    catalog_ids = [m["id"].lower() for m in catalog]
    for marker in ("typhoon", "awq", "mlx", "gguf"):
        assert any(marker in mid for mid in catalog_ids), (
            f"hf catalog missing {marker} entry: {catalog_ids}"
        )
    local_models = run_json(["hf", "local", "--json"], env)
    assert isinstance(local_models, list), local_models

    # ------------------------------------------------------------------
    # 8. mcp stdio JSON-RPC round-trip
    # ------------------------------------------------------------------
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "factory_log",
                "arguments": {
                    "source": "../../Grok",
                    "prompt": "needle question <script>alert(1)</script>",
                    "response": f"answer {KEY}",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "factory_search", "arguments": {"query": "NEEDLE"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "factory_show", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "panyaforge_status", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_deploy_plan",
                "arguments": {
                    "engine": "vllm",
                    "model_path": "Qwen/Qwen2.5-7B-Instruct",
                    "gpu_profile": "rtx_4090_24g",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "factory_log", "arguments": {}},
        },
        {"jsonrpc": "2.0", "id": 9, "method": "nope"},
        {"jsonrpc": "2.0", "id": 10, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 11, "method": "prompts/list"},
    ]
    mcp_in = "".join(json.dumps(req) + "\n" for req in reqs) + "garbage\n"
    mcp_res = run_cli(["mcp"], env, stdin_text=mcp_in)
    replies = {m["id"]: m for m in map(json.loads, mcp_res.stdout.splitlines()) if "id" in m}
    assert len(replies) == 11, replies
    assert replies[1]["result"]["serverInfo"]["name"] == "panyaforge", replies[1]

    tool_names = {t["name"] for t in replies[2]["result"]["tools"]}
    expected_tools = {
        "factory_log",
        "factory_search",
        "factory_show",
        "panyaforge_status",
        "panyaforge_deploy_plan",
        "panyaforge_feedback_log",
        "panyaforge_flywheel_run",
        "panyaforge_run_benchmark",
        "panyaforge_sync_bundle",
        "panyaforge_budget_pack",
        "panyaforge_verify_answer",
        "panyaforge_hippo_graph",
        "panyaforge_prospective_prefetch",
    }
    assert len(tool_names) == 62, f"expected 62 MCP tools, got {len(tool_names)}"
    assert expected_tools.issubset(tool_names), tool_names

    resource_uris = {r["uri"] for r in replies[10]["result"]["resources"]}
    assert len(resource_uris) == 31, f"expected 31 MCP resources, got {len(resource_uris)}"
    assert "panyaforge://brain/graph/hippo-stats" in resource_uris, resource_uris
    assert "panyaforge://brain/graph/predicted-links" in resource_uris, resource_uris
    assert "panyaforge://brain/graph/plasticity" in resource_uris, resource_uris
    assert "panyaforge://brain/rag/prospective-readiness" in resource_uris, resource_uris
    assert "panyaforge://brain/flywheel/ledger" in resource_uris, resource_uris
    assert "panyaforge://brain/benchmark/latest" in resource_uris, resource_uris
    assert "panyaforge://brain/budget/profiles" in resource_uris, resource_uris
    assert "panyaforge://brain/code/hotspots" in resource_uris, resource_uris
    assert "panyaforge://brain/guardrails/rules" in resource_uris, resource_uris
    assert "panyaforge://brain/workflows" in resource_uris, resource_uris
    assert "panyaforge://brain/gaps" in resource_uris, resource_uris

    prompt_names = {p["name"] for p in replies[11]["result"]["prompts"]}
    assert len(prompt_names) == 19, f"expected 19 MCP prompts, got {len(prompt_names)}"
    assert "close-feedback-flywheel" in prompt_names, prompt_names
    assert "benchmark-beyond-paper" in prompt_names, prompt_names
    assert "sync-brain-bundle" in prompt_names, prompt_names
    assert "pr-change-risk-and-tests" in prompt_names, prompt_names
    assert "verify-claims-and-citations" in prompt_names, prompt_names
    assert "close-knowledge-gaps" in prompt_names, prompt_names

    assert "result" in replies[3], replies[3]
    assert "needle question" in replies[4]["result"]["content"][0]["text"], replies[4]
    assert "index.html" in replies[5]["result"]["content"][0]["text"], replies[5]

    status_payload = json.loads(replies[6]["result"]["content"][0]["text"])
    assert status_payload["store"]["total_sessions"] >= 1, status_payload
    assert "hardware" in status_payload, status_payload

    mcp_deploy = json.loads(replies[7]["result"]["content"][0]["text"])
    assert mcp_deploy["engine"] == "vllm" and mcp_deploy["serve_command"], mcp_deploy

    assert replies[8]["error"]["code"] == -32602, replies[8]
    assert replies[9]["error"]["code"] == -32601, replies[9]

    # Traversal guard & secret redaction check
    logged = list((sessions / "grok").glob("mcp-*.jsonl"))
    assert len(logged) == 1, logged
    assert KEY not in logged[0].read_text(encoding="utf-8"), "secret must be redacted in MCP log"
    allowed_roots = (store, home, ds, asr_ds)
    escaped = [
        p
        for p in tmp.rglob("*.jsonl")
        if not any(root in p.parents for root in allowed_roots)
    ]
    assert not escaped, f"hostile source escaped store: {escaped}"

    # XSS escaping in index.html rebuilt by MCP tool calls
    mcp_page = (store / "index.html").read_text(encoding="utf-8")
    assert "&lt;script&gt;alert(1)" in mcp_page and "<script>alert(1)" not in mcp_page

    # ------------------------------------------------------------------
    # 9. show --no-open
    # ------------------------------------------------------------------
    run_cli(["show", "--no-open"], env)
    page = (store / "index.html").read_text(encoding="utf-8")
    assert "PanyaForge" in page, "index.html must contain PanyaForge branding"
    assert "ปัญญาฟอร์จ" in page, "index.html must contain Thai brand text (ปัญญาฟอร์จ)"
    expected_tabs = (
        "tab-factory",
        "tab-brain",
        "tab-hf",
        "tab-preprocess",
        "tab-finetune",
        "tab-postprocess",
        "tab-deploy",
        "tab-explore",
    )
    missing_tabs = [tab for tab in expected_tabs if f'id="{tab}"' not in page]
    assert not missing_tabs, f"index.html missing studio tab panels: {missing_tabs}"
    assert 'id="brain-graph-canvas"' in page, (
        "index.html missing Second Brain knowledge graph canvas (brain-graph-canvas)"
    )
    assert "Second Brain · MCP" in page, (
        "index.html missing Second Brain · MCP 3D floor bay label"
    )
    for ctrl in ('id="hf-repo-input"', 'id="btn-hf-direct-download"', "data-hf-download"):
        assert ctrl in page, f"index.html missing HuggingFace download control: {ctrl}"
    assert "&lt;script&gt;alert(1)" in page and "<script>alert(1)" not in page
    assert "Claude Code" in page and "Grok" in page
    server_template_tokens = (
        "__STYLES__",
        "__SCRIPTS__",
        "__NOW__",
        "__APP_VERSION__",
        "__LIVE_MODE__",
        "__SESSIONS__",
        "__MESSAGES__",
        "__PAIRS__",
        "__NSOURCES__",
        "__STORE__",
        "__OCRLINE__",
        "__SCENE__",
        "__GW__",
        "__GD__",
        "__SH__",
        "__FIT__",
        "__RECS__",
        "__MORE__",
        "__SOURCES__",
        "__RECENT__",
    )
    unreplaced_server = [tok for tok in server_template_tokens if tok in page]
    assert not unreplaced_server, (
        f"unreplaced server template tokens in index.html: {unreplaced_server}"
    )
    # Also catch any other unreplaced __TOKEN__ while ignoring intentional JS window.__PF_* globals
    unreplaced = [
        tok
        for tok in re.findall(r"__[A-Za-z0-9_]+__", page)
        if not tok.startswith("__PF_")
    ]
    assert not unreplaced, f"unreplaced template tokens in index.html: {unreplaced}"

    # ------------------------------------------------------------------
    # 10. install on fake HOME & fake bin/claude, bin/codex (missing gemini)
    # ------------------------------------------------------------------
    fake_home = tmp / "fakehome"
    bindir = tmp / "bin"
    bindir.mkdir(parents=True)
    for exe in ("claude", "codex"):  # intentionally omit gemini
        exe_path = bindir / exe
        exe_path.write_text('#!/bin/sh\necho "${0##*/} $@" >> "$HOME/calls.log"\n', encoding="utf-8")
        exe_path.chmod(0o755)

    desk_dirs = [
        fake_home / "Library/Application Support/Claude",
        fake_home / ".config/Claude",
    ]
    original_cfg = {"mcpServers": {"other": {"command": "x"}}, "preferences": {"a": 1}}
    for d in desk_dirs:
        d.mkdir(parents=True)
        (d / "claude_desktop_config.json").write_text(json.dumps(original_cfg), encoding="utf-8")

    install_env = {
        "HOME": str(fake_home),
        "PATH": f"{bindir}:/usr/bin:/bin",
        "APPDATA": str(fake_home / ".config"),
        "PANYAFORGE_HOME": str(store),
        "DATA_FACTORY_HOME": str(store),
        "PANYAFORGE_NO_OPEN": "1",
        "DATA_FACTORY_NO_OPEN": "1",
    }
    for passthrough in ("PANYAFORGE_BIN", "PANYAFORGE_NO_AUTOBUILD"):
        if passthrough in os.environ:
            install_env[passthrough] = os.environ[passthrough]

    install_out = run_cli(["install"], install_env).stdout
    calls = (fake_home / "calls.log").read_text(encoding="utf-8")
    assert "claude mcp add --scope user " in calls and "codex mcp add " in calls, calls
    assert calls.count(" mcp") >= 2, calls
    assert "Gemini CLI" in install_out and "not installed" in install_out, install_out

    bak_dirs = [d for d in desk_dirs if (d / "claude_desktop_config.json.bak").exists()]
    assert len(bak_dirs) == 1, f"expected .bak creation in Claude Desktop config dir: {install_out}"
    cfg_path = bak_dirs[0] / "claude_desktop_config.json"
    merged = json.loads(cfg_path.read_text(encoding="utf-8"))
    servers = merged["mcpServers"]
    assert "other" in servers and len(servers) == 2, merged
    assert merged["preferences"] == {"a": 1}, merged
    added_key = next(k for k in servers if k != "other")
    assert added_key in ("panyaforge", "data-factory"), merged
    assert servers[added_key]["args"][-1] == "mcp", merged

    # Broken JSON config must be left untouched
    cfg_path.write_text("{ broken", encoding="utf-8")
    broken_out = run_cli(["install", "desktop"], install_env).stdout
    assert "config left untouched" in broken_out, broken_out
    assert cfg_path.read_text(encoding="utf-8") == "{ broken"
    assert "Codex" not in broken_out, broken_out

    # ------------------------------------------------------------------
    # 11. doctor --json
    # ------------------------------------------------------------------
    doc = run_json(["doctor", "--json"], env)
    assert isinstance(doc, dict), doc
    doc_dump = json.dumps(doc)
    assert "hardware" in doc and isinstance(doc["hardware"], dict), doc
    assert doc["hardware"].get("os") and doc["hardware"].get("arch"), doc["hardware"]
    assert doc["hardware"].get("cpu_cores", 0) >= 1, doc["hardware"]
    assert str(store) in doc_dump, f"doctor --json missing store path {store}: {doc}"

    # ------------------------------------------------------------------
    # 12. brain status --json & mcp-config --json
    # ------------------------------------------------------------------
    brain_status = run_json(["brain", "status", "--json"], env)
    assert isinstance(brain_status, dict), brain_status
    for count_key in (
        "memories_count",
        "pinned_memories",
        "documents_count",
        "chunks_count",
        "rag_indexed_chunks",
        "rag_vocab_size",
        "rag_embedding_dim",
        "graph_entities",
        "graph_edges",
        "graph_communities",
    ):
        val = brain_status.get(count_key)
        assert isinstance(val, int) and not isinstance(val, bool) and val >= 0, (
            f"brain status --json invalid {count_key}: {brain_status}"
        )
    assert isinstance(brain_status.get("namespaces"), list), brain_status
    assert isinstance(brain_status.get("connected_sources"), list), brain_status
    assert isinstance(brain_status.get("rag_embedding_provider"), str), brain_status

    mcp_clients = run_json(["mcp-config", "--json"], env)
    assert isinstance(mcp_clients, list), mcp_clients
    expected_mcp_clients = {
        "claude_desktop",
        "claude_code",
        "codex",
        "cursor",
        "windsurf",
        "antigravity",
        "cline",
        "roo_code",
        "zed",
        "vscode_copilot",
        "gemini_cli",
        "opencode",
    }
    got_client_ids = {c.get("client_id") for c in mcp_clients if isinstance(c, dict)}
    assert len(mcp_clients) == 12 and got_client_ids == expected_mcp_clients, (
        f"mcp-config --json expected 12 AI clients {sorted(expected_mcp_clients)}, "
        f"got {len(mcp_clients)}: {sorted(str(x) for x in got_client_ids)}"
    )
    assert all(
        isinstance(c, dict)
        and c.get("name")
        and c.get("transport")
        and c.get("config_path_hint")
        and c.get("snippet")
        for c in mcp_clients
    ), mcp_clients

    # ------------------------------------------------------------------
    # 13. Round 3 CLI additions
    # ------------------------------------------------------------------
    r3_doc = run_json(["doctor", "--json"], env)
    assert isinstance(r3_doc, dict), r3_doc
    mcp_caps = r3_doc.get("mcp_capabilities")
    assert isinstance(mcp_caps, dict), r3_doc
    assert mcp_caps.get("tools") == 62, mcp_caps
    assert mcp_caps.get("resources") == 31, mcp_caps
    assert mcp_caps.get("prompts") == 19, mcp_caps
    assert isinstance(r3_doc.get("governance"), dict), r3_doc

    brain_start = run_json(["brain", "start", "--json"], env)
    assert isinstance(brain_start, dict), brain_start
    assert "standing_rules" in brain_start and isinstance(
        brain_start["standing_rules"], list
    ), brain_start
    assert "rendered_markdown" in brain_start and isinstance(
        brain_start["rendered_markdown"], str
    ), brain_start

    brain_tokens = run_json(["brain", "token", "--action", "list", "--json"], env)
    if isinstance(brain_tokens, dict):
        assert isinstance(brain_tokens.get("tokens"), list), brain_tokens
    else:
        assert isinstance(brain_tokens, list), brain_tokens

    license_check = run_json(
        [
            "corpus",
            "license-check",
            "--dataset",
            "sample",
            "--license",
            "Apache-2.0",
            "--json",
        ],
        env,
    )
    assert isinstance(license_check, dict), license_check
    assert license_check.get("allowed_for_training") is True, license_check
    assert license_check.get("tier") == "free_commercial", license_check

    # ------------------------------------------------------------------
    # 14. Phase 25 CLI additions
    # ------------------------------------------------------------------
    bb_post = run_json(
        [
            "brain",
            "blackboard",
            "--action",
            "post",
            "--title",
            "Compat check",
            "--content",
            "Live board works",
            "--scope",
            "default",
            "--json",
        ],
        env,
    )
    assert isinstance(bb_post, dict) and "id" in bb_post, bb_post

    bb_list = run_json(["brain", "blackboard", "--action", "list", "--json"], env)
    if isinstance(bb_list, dict):
        bb_entries = bb_list.get("entries")
        assert isinstance(bb_entries, list) and len(bb_entries) >= 1, bb_list
    else:
        assert isinstance(bb_list, list) and len(bb_list) >= 1, bb_list

    # ------------------------------------------------------------------
    # 15. Phase 26 CLI additions
    # ------------------------------------------------------------------
    consolidate = run_json(["brain", "consolidate", "--json"], env)
    assert isinstance(consolidate, dict), consolidate
    assert consolidate.get("dry_run") is True, consolidate
    assert "total_active_memories" in consolidate, consolidate

    skills = run_json(["brain", "skills", "--json"], env)
    if isinstance(skills, dict):
        assert isinstance(skills.get("skills"), list), skills
    else:
        assert isinstance(skills, list), skills

    contradictions = run_json(["graph", "contradictions", "--json"], env)
    assert isinstance(contradictions, dict), contradictions
    assert isinstance(contradictions.get("contradictions"), list), contradictions

    # ------------------------------------------------------------------
    # 16. Phase 27 CLI additions
    # ------------------------------------------------------------------
    raptor_build = run_json(["rag", "raptor", "--action", "build", "--json"], env)
    assert isinstance(raptor_build, dict), raptor_build
    assert isinstance(raptor_build.get("nodes"), list), raptor_build

    raptor_query = run_json(
        ["rag", "raptor", "--action", "query", "--query", "test", "--json"], env
    )
    assert isinstance(raptor_query, dict), raptor_query
    assert isinstance(raptor_query.get("hits"), list), raptor_query

    agentic = run_json(["rag", "agentic", "test architecture", "--json"], env)
    assert isinstance(agentic, dict), agentic
    assert isinstance(agentic.get("sub_queries"), list), agentic
    assert isinstance(agentic.get("hops"), list), agentic

    # ------------------------------------------------------------------
    # 17. Phase 28 CLI additions
    # ------------------------------------------------------------------
    decisions = run_json(["graph", "decisions", "--json"], env)
    if isinstance(decisions, dict):
        assert isinstance(decisions.get("decisions"), list), decisions
    else:
        assert isinstance(decisions, list), decisions

    why = run_json(["graph", "why", "architecture", "--json"], env)
    assert isinstance(why, dict), why
    assert "topic" in why, why
    assert isinstance(why.get("causal_chain"), list), why

    code_impact = run_json(
        [
            "graph",
            "code-impact",
            "--action",
            "blast-radius",
            "--target",
            "main.rs",
            "--json",
        ],
        env,
    )
    assert isinstance(code_impact, dict), code_impact
    assert "risk_level" in code_impact, code_impact

    # ------------------------------------------------------------------
    # 18. Phase 29 CLI additions (closed-loop feedback & flywheel)
    # ------------------------------------------------------------------
    fb_log = run_json(
        [
            "bridge",
            "feedback",
            "--action",
            "log",
            "--query",
            "How does PanyaForge run the closed-loop feedback flywheel?",
            "--expected-answer",
            "It mines hard negatives and DPO pairs from retrieval feedback and gates regressions.",
            "--bad-answer",
            "It discards all user feedback without storing a ledger.",
            "--namespace",
            "compat",
            "--json",
        ],
        env,
    )
    assert isinstance(fb_log, dict) and fb_log, fb_log

    fb_list = run_json(
        ["bridge", "feedback", "--action", "list", "--namespace", "compat", "--json"],
        env,
    )
    if isinstance(fb_list, dict):
        fb_items = next(
            (
                fb_list[k]
                for k in ("events", "feedback", "entries", "items")
                if isinstance(fb_list.get(k), list)
            ),
            next((v for v in fb_list.values() if isinstance(v, list)), None),
        )
        assert isinstance(fb_items, list) and len(fb_items) >= 1, fb_list
    else:
        assert isinstance(fb_list, list) and len(fb_list) >= 1, fb_list

    fw_run = run_json(["bridge", "flywheel", "--action", "run", "--json"], env)
    assert isinstance(fw_run, dict) and fw_run, fw_run

    fw_ledger = run_json(["bridge", "flywheel", "--action", "ledger", "--json"], env)
    if isinstance(fw_ledger, dict):
        ledger_entries = next(
            (
                fw_ledger[k]
                for k in ("entries", "ledger", "cycles", "runs", "items")
                if isinstance(fw_ledger.get(k), list)
            ),
            next((v for v in fw_ledger.values() if isinstance(v, list)), None),
        )
        assert isinstance(ledger_entries, list) and len(ledger_entries) >= 1, fw_ledger
    else:
        assert isinstance(fw_ledger, list) and len(fw_ledger) >= 1, fw_ledger

    # ------------------------------------------------------------------
    # 19. Phase 30 CLI additions (Beyond-Paper architecture benchmark)
    # ------------------------------------------------------------------
    bench_run = run_json(["bridge", "benchmark", "--action", "run", "--json"], env)
    assert isinstance(bench_run, dict), bench_run
    report = bench_run["report"] if isinstance(bench_run.get("report"), dict) else bench_run
    assert isinstance(report.get("architectures"), list), bench_run
    assert len(report["architectures"]) == 8, report
    assert isinstance(report.get("total_cases"), int) and report["total_cases"] == 28, report

    bench_latest = run_json(["bridge", "benchmark", "--action", "latest", "--json"], env)
    assert isinstance(bench_latest, dict), bench_latest
    assert bench_latest.get("has_report") is True, bench_latest

    # ------------------------------------------------------------------
    # 20. Phase 31 Studio UI v4 Beyond-Paper Workbench assets
    # ------------------------------------------------------------------
    bp_js_path = REPO_DIR / "web" / "studio_beyond_paper.js"
    assert bp_js_path.is_file(), f"missing {bp_js_path}"
    bp_js = bp_js_path.read_text(encoding="utf-8")
    assert "PF.beyondPaper" in bp_js and re.search(r"\bPF\.beyondPaper\s*=", bp_js), (
        "web/studio_beyond_paper.js must define PF.beyondPaper"
    )
    bp_js_lower = bp_js.lower()
    assert "</script" not in bp_js_lower, (
        "web/studio_beyond_paper.js must not contain literal '</script'"
    )
    assert "</style" not in bp_js_lower, (
        "web/studio_beyond_paper.js must not contain literal '</style'"
    )

    index_html_path = REPO_DIR / "web" / "index.html"
    assert index_html_path.is_file(), f"missing {index_html_path}"
    index_html = index_html_path.read_text(encoding="utf-8")
    assert "bp-workbench" in index_html, "web/index.html missing bp-workbench"
    expected_bp_panels = (
        "bp-bitemporal-panel",
        "bp-blackboard-panel",
        "bp-consolidate-panel",
        "bp-agentic-panel",
        "bp-code-impact-panel",
        "bp-benchmark-panel",
    )
    missing_bp_panels = [
        pid
        for pid in expected_bp_panels
        if f'id="{pid}"' not in index_html and f"id='{pid}'" not in index_html
    ]
    assert not missing_bp_panels, (
        f"web/index.html missing Beyond-Paper panel IDs: {missing_bp_panels}"
    )

    i18n_path = REPO_DIR / "web" / "i18n.js"
    assert i18n_path.is_file(), f"missing {i18n_path}"
    i18n_js = i18n_path.read_text(encoding="utf-8")
    en_match = re.search(r"(?m)^\s*en\s*:\s*\{", i18n_js)
    th_match = re.search(r"(?m)^\s*th\s*:\s*\{", i18n_js)
    assert en_match and th_match and en_match.end() < th_match.start(), (
        "web/i18n.js must define both en and th dictionary blocks"
    )
    en_block = i18n_js[en_match.end() : th_match.start()]
    dict_end = re.search(r"(?m)^\s*\}\s*;\s*$", i18n_js[th_match.end() :])
    assert dict_end is not None, "web/i18n.js missing closing delimiter for DICT"
    th_block = i18n_js[th_match.end() : th_match.end() + dict_end.start()]
    bp_key_re = re.compile(r"""['"](bp\.[^'"]+)['"]\s*:""")
    en_bp_keys = set(bp_key_re.findall(en_block))
    th_bp_keys = set(bp_key_re.findall(th_block))
    assert en_bp_keys, "web/i18n.js EN dictionary missing bp.* keys"
    assert th_bp_keys, "web/i18n.js TH dictionary missing bp.* keys"
    assert en_bp_keys == th_bp_keys, (
        f"web/i18n.js bp.* keys mismatch between EN and TH: {sorted(en_bp_keys ^ th_bp_keys)}"
    )

    # ------------------------------------------------------------------
    # 21. Phase 32 CLI additions (portable sync bundle & adaptive budget pack)
    # ------------------------------------------------------------------
    sync_export = run_json(
        ["brain", "sync-bundle", "--action", "export", "--json"], env
    )
    assert isinstance(sync_export, dict), sync_export
    bundle = (
        sync_export["bundle"]
        if isinstance(sync_export.get("bundle"), dict)
        else sync_export
    )
    sha256_val = bundle.get("sha256") or sync_export.get("sha256")
    assert isinstance(sha256_val, str) and re.fullmatch(
        r"[0-9a-fA-F]{64}", sha256_val
    ), sync_export
    format_version = (
        bundle.get("format_version")
        if "format_version" in bundle
        else sync_export.get("format_version")
    )
    assert format_version == 1, sync_export

    budget_pack = run_json(
        [
            "rag",
            "budget-pack",
            "--query",
            "test",
            "--budget",
            "4096",
            "--profile",
            "balanced",
            "--json",
        ],
        env,
    )
    assert isinstance(budget_pack, dict), budget_pack
    pack_result = (
        budget_pack["result"]
        if isinstance(budget_pack.get("result"), dict)
        else budget_pack
    )
    total_tokens_used = pack_result.get("total_tokens_used")
    assert (
        isinstance(total_tokens_used, int)
        and not isinstance(total_tokens_used, bool)
        and 0 <= total_tokens_used <= 4096
    ), budget_pack

    # ------------------------------------------------------------------
    # 22. Phase 33 CLI additions (code-impact hotspots & circular dependencies)
    # ------------------------------------------------------------------
    code_hotspots = run_json(
        ["graph", "code-impact", "--action", "hotspots", "--json"],
        env,
    )
    assert isinstance(code_hotspots, dict), code_hotspots
    assert isinstance(code_hotspots.get("hotspots"), list), code_hotspots
    assert isinstance(
        code_hotspots.get("circular_dependencies"), list
    ), code_hotspots

    # ------------------------------------------------------------------
    # 23. Phase 34 CLI additions (answer claim verification & citation guardrails)
    # ------------------------------------------------------------------
    verify_resp = run_json(
        ["rag", "verify", "--answer", "Rust workspace verified.", "--json"],
        env,
    )
    assert isinstance(verify_resp, dict), verify_resp
    verify_report = (
        verify_resp["report"]
        if isinstance(verify_resp.get("report"), dict)
        else verify_resp["result"]
        if isinstance(verify_resp.get("result"), dict)
        else verify_resp
    )
    verdict = verify_report.get("verdict")
    assert isinstance(verdict, str) and bool(verdict.strip()), verify_resp
    groundedness_score = verify_report.get("groundedness_score")
    assert (
        isinstance(groundedness_score, (int, float))
        and not isinstance(groundedness_score, bool)
        and 0.0 <= groundedness_score <= 1.0
    ), verify_resp

    # ------------------------------------------------------------------
    # 24. Phase 35 CLI additions (workflows & knowledge gaps)
    # ------------------------------------------------------------------
    workflows_resp = run_json(["brain", "workflows", "--json"], env)
    if isinstance(workflows_resp, dict):
        workflows_obj = (
            workflows_resp["report"]
            if isinstance(workflows_resp.get("report"), dict)
            else workflows_resp
        )
        assert isinstance(workflows_obj.get("workflows"), list), workflows_resp
    else:
        assert isinstance(workflows_resp, list), workflows_resp

    gaps_resp = run_json(["brain", "gaps", "--json"], env)
    if isinstance(gaps_resp, dict):
        gaps_obj = (
            gaps_resp["report"]
            if isinstance(gaps_resp.get("report"), dict)
            else gaps_resp
        )
        assert isinstance(gaps_obj.get("gaps"), list), gaps_resp
    else:
        assert isinstance(gaps_resp, list), gaps_resp

    # ------------------------------------------------------------------
    # 25. Phase 36 CLI help, doctor beyond_paper summary & compact skill
    # ------------------------------------------------------------------
    help_res = run_cli(["--help"], env)
    assert help_res.returncode == 0, help_res
    help_out = f"{help_res.stdout}\n{help_res.stderr}"
    for subcmd in ("brain", "rag", "graph", "bridge"):
        assert re.search(rf"\b{subcmd}\b", help_out, re.IGNORECASE), (
            f"panyaforge_cli.py --help missing {subcmd!r}: {help_out}"
        )

    bp_doc = run_json(["doctor", "--json"], env)
    assert isinstance(bp_doc, dict), bp_doc
    beyond_paper = bp_doc.get("beyond_paper")
    assert isinstance(beyond_paper, dict), bp_doc
    edition = beyond_paper.get("edition")
    assert isinstance(edition, str) and bool(edition.strip()), beyond_paper
    for num_key in ("workflows_mined", "knowledge_gaps"):
        val = beyond_paper.get(num_key)
        assert (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and val >= 0
        ), f"doctor --json beyond_paper.{num_key} must be non-negative numeric: {beyond_paper}"

    second_brain_skill = REPO_DIR / "skills" / "second-brain" / "SKILL.md"
    assert second_brain_skill.is_file(), f"missing {second_brain_skill}"
    skill_lines = second_brain_skill.read_text(encoding="utf-8").splitlines()
    assert 0 < len(skill_lines) < 60, (
        f"skills/second-brain/SKILL.md must have < 60 lines, got {len(skill_lines)}"
    )


if __name__ == "__main__":
    main()
