#!/usr/bin/env python3
"""Focused security & CLI tests for bridges/paxa_bridge.py."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_PATH = REPO_ROOT / "bridges" / "paxa_bridge.py"


def _load_bridge():
    spec = importlib.util.spec_from_file_location("paxa_bridge", BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bridge = _load_bridge()


class PaxaBridgeSecurityTests(unittest.TestCase):
    def test_validate_http_endpoint_allows_http_and_https(self):
        self.assertEqual(
            bridge._validate_http_endpoint("http://127.0.0.1:8000/v1", "test"),
            "http://127.0.0.1:8000/v1",
        )
        self.assertEqual(
            bridge._validate_http_endpoint("https://api.example.com/v1", "test"),
            "https://api.example.com/v1",
        )

    def test_validate_http_endpoint_blocks_file_ssrf_and_malformed_urls(self):
        for bad in [
            "file:///etc/passwd",
            "FILE:///etc/shadow",
            "ftp://127.0.0.1/secret",
            "gopher://127.0.0.1:6379/_INFO",
            "http://127.0.0.1:8000/v1\r\nX-Injected: 1",
            "http://127.0.0.1:8000/with space",
            "http:///no-host",
            "not-a-url",
            "",
        ]:
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                bridge._validate_http_endpoint(bad, "endpoint")

    def test_redirect_handler_blocks_non_http_redirect_targets(self):
        handler = bridge._SafeHttpRedirectHandler()
        for bad_target in ["file:///etc/passwd", "ftp://example.com/a"]:
            with self.assertRaises(ValueError):
                handler.redirect_request(None, None, 302, "Found", {}, bad_target)

    def test_trust_remote_code_guard(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            # Default trusted model is allowed
            self.assertTrue(bridge._resolve_trust_remote_code(bridge.DEFAULT_ASR_MODEL, False))
            # Untrusted custom model defaults to False
            self.assertFalse(bridge._resolve_trust_remote_code("evil/custom-asr", False))
            # Explicit CLI flag opts in
            self.assertTrue(bridge._resolve_trust_remote_code("evil/custom-asr", True))

        with mock.patch.dict(os.environ, {"PANYAFORGE_PAXA_TRUST_REMOTE_CODE": "1"}, clear=True):
            self.assertTrue(bridge._resolve_trust_remote_code("evil/custom-asr", False))

    def test_revision_validation(self):
        self.assertIsNone(bridge._validate_revision(None))
        self.assertIsNone(bridge._validate_revision("   "))
        self.assertEqual(bridge._validate_revision("a1b2c3d4e5f6"), "a1b2c3d4e5f6")
        self.assertEqual(bridge._validate_revision("v1.0.0-rc1"), "v1.0.0-rc1")
        for bad in ["../escape", "main/sub", "rev with space", "rev\nline", ".."]:
            with self.assertRaises(ValueError, msg=f"expected invalid revision {bad!r}"):
                bridge._validate_revision(bad)

    def test_sanitize_header_filename_and_api_key_header(self):
        self.assertEqual(
            bridge._sanitize_header_filename('evil"\r\nX-Inject: 1\\foo.wav'),
            "evil_X-Inject: 1_foo.wav",
        )
        with mock.patch.dict(os.environ, {"PANYAFORGE_PAXA_API_KEY": "bad\r\nkey"}, clear=True):
            with self.assertRaises(ValueError):
                bridge._safe_api_key_header()

    def test_cli_blocks_file_scheme_ssrf_and_bad_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "sample.wav"
            wav.write_bytes(b"RIFF0000WAVE")
            img = Path(tmp) / "frame.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")

            env_asr = {**os.environ, "PANYAFORGE_PAXA_ASR_URL": "file:///etc/passwd"}
            res_check = subprocess.run(
                [sys.executable, str(BRIDGE_PATH), "check"],
                env=env_asr,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_check.returncode, 2)
            self.assertIn("http:// or https://", res_check.stderr)

            res_asr = subprocess.run(
                [sys.executable, str(BRIDGE_PATH), "asr", str(wav)],
                env=env_asr,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_asr.returncode, 2)
            self.assertIn("http:// or https://", res_asr.stderr)

            env_ocr = {**os.environ, "PANYAFORGE_PAXA_OCR_URL": "file:///etc/passwd"}
            res_ocr = subprocess.run(
                [sys.executable, str(BRIDGE_PATH), "ocr", str(img)],
                env=env_ocr,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ocr.returncode, 2)
            self.assertIn("http:// or https://", res_ocr.stderr)

            res_rev = subprocess.run(
                [sys.executable, str(BRIDGE_PATH), "asr", str(wav), "--revision", "../bad"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_rev.returncode, 2)
            self.assertIn("invalid --revision", res_rev.stderr)


if __name__ == "__main__":
    unittest.main()
