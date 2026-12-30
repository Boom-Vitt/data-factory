#!/usr/bin/env python3
"""Thin local Paxa media bridge for PanyaForge v0.3+ Video-to-Skill.

Supports:
  - ASR (Audio -> Timestamped Transcript): `paxalabs/paxa-poopeyasr-50m`
    (50.5M Thai+EN code-switching ASR; gated on HF -> uses HF_TOKEN or local
    OpenAI-compatible `/v1/audio/transcriptions` endpoint via PANYAFORGE_PAXA_ASR_URL).
  - Frame OCR (Keyframe -> Layout-ordered Thai+EN text): `wayu-ai/wayu-paxa-ocr-zero`
    (0.9B PaddleOCR-VL-1.6 region recognizer; uses PaddleOCRVL v1.6 pipeline or
    local OpenAI-compatible vLLM endpoint via PANYAFORGE_PAXA_OCR_URL).

Usage:
  python3 bridges/paxa_bridge.py check
  python3 bridges/paxa_bridge.py asr <audio.wav> [--model paxalabs/paxa-poopeyasr-50m]
  python3 bridges/paxa_bridge.py ocr <frame.png> [--model wayu-ai/wayu-paxa-ocr-zero]
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import mimetypes
import os
import re
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_ASR_MODEL = "paxalabs/paxa-poopeyasr-50m"
DEFAULT_OCR_MODEL = "wayu-ai/wayu-paxa-ocr-zero"
TRUSTED_REMOTE_CODE_MODELS = {DEFAULT_ASR_MODEL}
_REVISION_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _validate_http_endpoint(raw_url: str, label: str) -> str:
    cleaned = raw_url.strip()
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError(f"{label} must not contain whitespace or control characters")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"{label} must use an http:// or https:// URL with a valid host")
    return cleaned


def _validate_revision(revision: str | None) -> str | None:
    if revision is None:
        return None
    cleaned = revision.strip()
    if not cleaned:
        return None
    if cleaned in (".", "..") or ".." in cleaned or not _REVISION_RE.match(cleaned):
        raise ValueError(f"invalid --revision value {cleaned!r}: expected commit SHA or ref without path separators")
    return cleaned


def _resolve_trust_remote_code(model: str, explicit_flag: bool = False) -> bool:
    return (
        bool(explicit_flag)
        or os.environ.get("PANYAFORGE_PAXA_TRUST_REMOTE_CODE", "").strip() == "1"
        or model in TRUSTED_REMOTE_CODE_MODELS
    )


def _sanitize_header_filename(name: str) -> str:
    return name.replace("\r", "").replace("\n", "").replace('"', "_").replace("\\", "_")


def _safe_api_key_header() -> str | None:
    api_key = os.environ.get("PANYAFORGE_PAXA_API_KEY", "").strip()
    if not api_key:
        return None
    if any(ch in ("\r", "\n") or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in api_key):
        raise ValueError("PANYAFORGE_PAXA_API_KEY must not contain control characters")
    return f"Bearer {api_key}"


class _SafeHttpRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_http_endpoint(newurl, "redirect target")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_http(req: urllib.request.Request, timeout: int = 180):
    opener = urllib.request.build_opener(_SafeHttpRedirectHandler())
    return opener.open(req, timeout=timeout)


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _fmt_ts(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "00:00"
    total = int(sec)
    mm, ss = divmod(total, 60)
    return f"{mm:02d}:{ss:02d}"


def _cmd_check() -> int:
    asr_url = os.environ.get("PANYAFORGE_PAXA_ASR_URL", "").strip()
    ocr_url = os.environ.get("PANYAFORGE_PAXA_OCR_URL", "").strip()
    if asr_url:
        asr_url = _validate_http_endpoint(asr_url, "PANYAFORGE_PAXA_ASR_URL")
    if ocr_url:
        ocr_url = _validate_http_endpoint(ocr_url, "PANYAFORGE_PAXA_OCR_URL")
    has_tf = _has_pkg("transformers")
    has_torch = _has_pkg("torch")
    has_paddle = _has_pkg("paddleocr")
    hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    payload = {
        "bridge": "bridges/paxa_bridge.py",
        "asr_model": DEFAULT_ASR_MODEL,
        "ocr_model": DEFAULT_OCR_MODEL,
        "asr_ready": bool(asr_url) or (has_tf and has_torch),
        "ocr_ready": bool(ocr_url) or has_paddle,
        "has_transformers": has_tf,
        "has_torch": has_torch,
        "has_paddleocr": has_paddle,
        "hf_token_present": hf_token,
        "local_asr_endpoint": asr_url,
        "local_ocr_endpoint": ocr_url,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _asr_via_openai_compat(wav_path: Path, endpoint: str, model: str) -> str:
    endpoint = _validate_http_endpoint(endpoint, "PANYAFORGE_PAXA_ASR_URL")
    boundary = f"----PanyaForgePaxaBoundary{secrets.token_hex(12)}"
    audio_bytes = wav_path.read_bytes()
    safe_name = _sanitize_header_filename(wav_path.name)
    parts = [
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'.encode("utf-8"),
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="response_format"\r\n\r\nverbose_json\r\n'.encode("utf-8"),
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        + audio_bytes
        + b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    url = endpoint.rstrip("/")
    if not url.endswith("/audio/transcriptions"):
        url = url + "/v1/audio/transcriptions" if not url.endswith("/v1") else url + "/audio/transcriptions"
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    auth_header = _safe_api_key_header()
    if auth_header:
        headers["Authorization"] = auth_header
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with _open_http(req, timeout=180) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()
    segments = data.get("segments")
    if isinstance(segments, list) and segments:
        lines = []
        for seg in segments:
            text = str(seg.get("text", "")).strip()
            if text:
                lines.append(f"[{_fmt_ts(seg.get('start'))}] {text}")
        if lines:
            return "\n".join(lines)
    return str(data.get("text", "")).strip()


def _cmd_asr(
    wav_path: Path,
    model: str,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> int:
    if not wav_path.is_file():
        print(f"error: audio file not found: {wav_path}", file=sys.stderr)
        return 2

    pinned_rev = _validate_revision(revision or os.environ.get("PANYAFORGE_PAXA_ASR_REVISION"))

    endpoint = os.environ.get("PANYAFORGE_PAXA_ASR_URL", "").strip()
    if endpoint:
        print(_asr_via_openai_compat(wav_path, endpoint, model))
        return 0

    if not (_has_pkg("transformers") and _has_pkg("torch")):
        print(
            f"error: Paxa ASR ({model}) needs `transformers` + `torch` (e.g. `pip install transformers torch soundfile`) "
            f"or set PANYAFORGE_PAXA_ASR_URL to a local OpenAI-compatible /v1/audio/transcriptions server.",
            file=sys.stderr,
        )
        return 1

    allow_remote_code = _resolve_trust_remote_code(model, explicit_flag=trust_remote_code)

    try:
        from transformers import pipeline  # type: ignore

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
        pipe_kwargs = {
            "model": model,
            "token": token,
            "trust_remote_code": allow_remote_code,
        }
        if pinned_rev:
            pipe_kwargs["revision"] = pinned_rev
        asr = pipeline("automatic-speech-recognition", **pipe_kwargs)
        out = asr(str(wav_path), return_timestamps=True)
        chunks = out.get("chunks") if isinstance(out, dict) else None
        if isinstance(chunks, list) and chunks:
            lines = []
            for ch in chunks:
                text = str(ch.get("text", "")).strip()
                ts = ch.get("timestamp")
                start = ts[0] if isinstance(ts, (list, tuple)) and ts else 0.0
                if text:
                    lines.append(f"[{_fmt_ts(start)}] {text}")
            if lines:
                print("\n".join(lines))
                return 0
        text = out.get("text", "") if isinstance(out, dict) else str(out)
        print(str(text).strip())
        return 0
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        if "401" in msg or "403" in msg or "gated" in msg.lower() or "restricted" in msg.lower():
            print(
                f"error: {model} is a gated Hugging Face model. Accept access at "
                f"https://huggingface.co/{model} and export HF_TOKEN (or run `huggingface-cli login`).",
                file=sys.stderr,
            )
            return 1
        print(f"error: Paxa ASR failed: {msg}", file=sys.stderr)
        return 1


def _ocr_via_openai_compat(image_path: Path, endpoint: str, model: str) -> str:
    endpoint = _validate_http_endpoint(endpoint, "PANYAFORGE_PAXA_OCR_URL")
    mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    url = endpoint.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/v1/chat/completions" if not url.endswith("/v1") else url + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe all visible Thai/English text, commands, and UI labels verbatim."},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    auth_header = _safe_api_key_header()
    if auth_header:
        headers["Authorization"] = auth_header
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with _open_http(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = data.get("choices") or []
    if choices:
        return str(choices[0].get("message", {}).get("content", "")).strip()
    return ""


def _cmd_ocr(image_path: Path, model: str) -> int:
    if not image_path.is_file():
        print(f"error: image file not found: {image_path}", file=sys.stderr)
        return 2

    ocr_url = os.environ.get("PANYAFORGE_PAXA_OCR_URL", "").strip()
    if ocr_url:
        ocr_url = _validate_http_endpoint(ocr_url, "PANYAFORGE_PAXA_OCR_URL")
    # Official Wayu-Paxa-OCR-Zero path: PaddleOCRVL v1.6 (PP-DocLayoutV3 + 0.9B recognizer)
    if _has_pkg("paddleocr"):
        try:
            from paddleocr import PaddleOCRVL  # type: ignore

            kwargs = {"pipeline_version": "v1.6"}
            if ocr_url:
                kwargs["vl_rec_backend"] = "vllm-server"
                kwargs["vl_rec_server_url"] = ocr_url
            pipe = PaddleOCRVL(**kwargs)
            res = pipe.predict([str(image_path)], use_queues=False, temperature=0.1)[0]
            md = res.markdown.get("markdown_texts") if hasattr(res, "markdown") and isinstance(res.markdown, dict) else None
            if md:
                print(str(md).strip())
                return 0
            print(str(res))
            return 0
        except Exception as exc:  # noqa: BLE001
            if not ocr_url:
                print(f"error: PaddleOCRVL ({model}) failed: {exc}", file=sys.stderr)
                return 1

    if ocr_url:
        # When calling raw vLLM/OpenAI-compat endpoint without PaddleOCRVL
        served = os.environ.get("PANYAFORGE_PAXA_OCR_SERVED_MODEL", "PaddleOCR-VL-1.6-0.9B")
        print(_ocr_via_openai_compat(image_path, ocr_url, served))
        return 0

    print(
        f"error: Paxa Frame OCR ({model}) requires `paddleocr[doc-parser]>=3.6.0` (PP-DocLayoutV3 + PaddleOCR-VL-1.6) "
        f"or set PANYAFORGE_PAXA_OCR_URL to a local vLLM/OpenAI-compatible vision server.",
        file=sys.stderr,
    )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="PanyaForge thin Paxa ASR/OCR bridge")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="Report local Paxa ASR/OCR readiness as JSON")

    p_asr = sub.add_parser("asr", help="Transcribe WAV audio with Paxa PoopeyASR")
    p_asr.add_argument("audio", type=Path)
    p_asr.add_argument("--model", default=DEFAULT_ASR_MODEL)
    p_asr.add_argument("--revision", default=None, help="Optional pinned Hugging Face commit revision")
    p_asr.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Explicitly allow custom model code for non-default Hugging Face models",
    )

    p_ocr = sub.add_parser("ocr", help="Run Wayu-Paxa-OCR-Zero on a keyframe image")
    p_ocr.add_argument("image", type=Path)
    p_ocr.add_argument("--model", default=DEFAULT_OCR_MODEL)

    args = parser.parse_args()
    try:
        if args.cmd == "check":
            return _cmd_check()
        if args.cmd == "asr":
            return _cmd_asr(
                args.audio,
                args.model,
                revision=args.revision,
                trust_remote_code=args.trust_remote_code,
            )
        if args.cmd == "ocr":
            return _cmd_ocr(args.image, args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
