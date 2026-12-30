#!/usr/bin/env python3
"""Unit and integration tests for scripts/sync_readme.py and README automation."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import sync_readme  # noqa: E402


class SyncReadmeParserTests(unittest.TestCase):
    def test_rust_brace_extractor_handles_lifetimes_chars_raw_strings_and_comments(self) -> None:
        src = """
        pub fn demo<'a>(x: &'static str) -> &'a str {
            // comment with stray } and {
            /* block /* nested } */ comment */
            let c1 = '{';
            let c2 = '}';
            let c3 = '\\'';
            let raw = r#"not a brace }"#;
            let s = "quoted }";
            x
        }
        """
        idx = src.index("{")
        body = sync_readme.extract_rust_brace_block(src, idx)
        self.assertIn('let raw = r#"not a brace }"#;', body)
        self.assertIn('let s = "quoted }";', body)
        self.assertTrue(body.strip().endswith("x"))

    def test_js_brace_extractor_handles_quotes_templates_and_comments(self) -> None:
        src = """
        en: {
            // } stray in comment
            'a.key': 'value with } brace',
            "b.key": "another { brace",
            c_key: `template } literal`,
        },
        """
        self.assertEqual(sync_readme.count_js_object_keys(src, "en"), 3)

    def test_live_repo_introspection_invariants(self) -> None:
        facts = sync_readme.collect_repo_facts(REPO_ROOT)

        self.assertTrue(facts["version_parity"], "Cargo.toml and package.json versions must match")
        self.assertRegex(facts["version"], r"^\d+\.\d+\.\d+")
        self.assertGreaterEqual(facts["rust_crates_count"], 15)
        self.assertGreaterEqual(facts["rust_source_files_count"], 100)
        self.assertGreaterEqual(facts["rust_test_suites_count"], 40)
        self.assertGreaterEqual(facts["cli_commands_count"], 26)
        self.assertGreaterEqual(facts["http_routes_count"], 165)

        mcp = facts["mcp"]
        self.assertEqual(mcp["core_tools_count"] + mcp["brain_tools_count"], mcp["total_tools_count"])
        self.assertGreaterEqual(mcp["total_tools_count"], 62)
        self.assertGreaterEqual(mcp["static_resources_count"], 31)
        self.assertGreaterEqual(mcp["resource_templates_count"], 5)
        self.assertGreaterEqual(mcp["prompts_count"], 19)

        proxy = facts["proxy"]
        self.assertGreaterEqual(proxy["virtual_models_count"], 12)
        model_ids = {m["id"] for m in proxy["virtual_models"]}
        self.assertIn("panyaforge-kvcache", model_ids)
        self.assertIn("panyaforge-hippo", model_ids)

        clients = facts["clients"]
        self.assertGreaterEqual(clients["auto_connect_count"], 9)
        self.assertGreaterEqual(clients["config_count"], 12)

        foundry = facts["foundry"]
        self.assertGreaterEqual(foundry["paradigms_count"], 15)
        self.assertGreaterEqual(foundry["methods_count"], 4)
        self.assertGreaterEqual(foundry["backends_count"], 9)
        self.assertGreaterEqual(foundry["deploy_engines_count"], 9)

        self.assertGreaterEqual(facts["crosslingual_groups_count"], 140)

        web = facts["web_studio"]
        self.assertGreaterEqual(web["js_modules_count"], 9)
        self.assertTrue(web["i18n_parity"], "EN and TH i18n key counts must stay equal")
        self.assertGreaterEqual(web["i18n_en_keys"], 800)

        # Every indexed guide exists and excludes *DRAFT* files
        all_guides = (
            facts["docs_guides"]["deep_dive"]
            + facts["docs_guides"]["core_th"]
            + facts["docs_guides"]["extra"]
        )
        self.assertEqual(len(all_guides), facts["docs_guides_count"])
        self.assertGreaterEqual(len(all_guides), 16)
        for guide in all_guides:
            self.assertNotIn("DRAFT", guide["path"].upper())
            self.assertTrue((REPO_ROOT / guide["path"]).is_file(), f"missing guide: {guide['path']}")

    def test_live_readmes_markers_balanced_and_synced(self) -> None:
        for name in ("README.md", "README.en.md"):
            content = (REPO_ROOT / name).read_text(encoding="utf-8")
            for marker in sync_readme.REQUIRED_MARKERS:
                self.assertEqual(
                    content.count(f"<!-- AUTO:{marker}:START -->"),
                    1,
                    f"{name} must contain exactly one AUTO:{marker}:START",
                )
                self.assertEqual(
                    content.count(f"<!-- AUTO:{marker}:END -->"),
                    1,
                    f"{name} must contain exactly one AUTO:{marker}:END",
                )

        # Preserve anchor referenced by docs/brain.md
        th_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## ความเป็นส่วนตัวและความปลอดภัย", th_readme)

        # Verify sync check exits 0 and JSON output is valid
        check_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/sync_readme.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(check_res.returncode, 0, check_res.stderr)

        json_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/sync_readme.py"), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(json_res.stdout)
        self.assertEqual(parsed["version"], sync_readme.collect_repo_facts(REPO_ROOT)["version"])

    def test_synthetic_repo_drift_detection_sync_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pf-readme-sync-") as td:
            root = Path(td)
            (root / "src/server").mkdir(parents=True)
            (root / "src/bridge").mkdir(parents=True)
            (root / "src/rag").mkdir(parents=True)
            (root / "src/brain").mkdir(parents=True)
            (root / "web").mkdir(parents=True)
            (root / "docs").mkdir(parents=True)
            (root / "tests").mkdir(parents=True)

            (root / "Cargo.toml").write_text(
                '[package]\nname = "panyaforge"\nversion = "0.7.0"\n\n[dependencies]\naxum = "0.8"\ntokio = "1"\n',
                encoding="utf-8",
            )
            (root / "package.json").write_text(
                json.dumps({"name": "panyaforge", "version": "0.7.0"}),
                encoding="utf-8",
            )
            (root / "pyproject.toml").write_text('[project]\nversion = "0.1.0"\n', encoding="utf-8")
            (root / "src/main.rs").write_text(
                """
                enum Commands {
                    /// Run local studio
                    Serve,
                    /// New synthetic command
                    SyncMemory,
                }
                """,
                encoding="utf-8",
            )
            (root / "src/mcp.rs").write_text(
                'pub fn tools_list() -> Value { json!([{"name": "panyaforge_status"}]) }\n',
                encoding="utf-8",
            )
            (root / "src/mcp_brain.rs").write_text(
                'pub fn brain_tool_definitions() -> Vec<Value> { vec![json!({"name": "panyaforge_brain_recall"})] }\n',
                encoding="utf-8",
            )
            (root / "src/mcp_resources.rs").write_text(
                'pub fn resources_list() -> Value { json!({"resources": [{"uri": "panyaforge://a"}]}) }\n'
                'pub fn resource_templates_list() -> Value { json!({"resourceTemplates": [{"uriTemplate": "panyaforge://b/{id}"}]}) }\n',
                encoding="utf-8",
            )
            (root / "src/mcp_prompts.rs").write_text(
                'const PROMPT_A: &str = "alpha";\n'
                'pub fn prompts_list() -> Value { json!({"prompts": [{"name": PROMPT_A}]}) }\n',
                encoding="utf-8",
            )
            (root / "src/bridge/proxy.rs").write_text(
                'const DEFAULT_EMBEDDING_MODEL: &str = "panyaforge-local-hash-256";\n'
                'pub fn list_proxy_models() -> Value {\n'
                '  let virtual_models = [("panyaforge-kvcache", "kv_cache", "KV proxy")];\n'
                '  json!(virtual_models)\n'
                '}\n',
                encoding="utf-8",
            )
            (root / "src/install.rs").write_text(
                'pub fn detect_all_mcp_clients() -> Vec<X> { vec![X { client_id: "claude_code".into() }] }\n'
                'pub fn generate_mcp_client_configs() -> Vec<Y> { vec![Y { client_id: "claude_code".into(), name: "Claude Code".into() }] }\n',
                encoding="utf-8",
            )
            (root / "src/types.rs").write_text(
                'pub enum FinetuneParadigm { SftChatml, Dpo }\n'
                'pub enum FinetuneMethod { Lora, Qlora }\n'
                'pub enum FinetuneBackend { Mlx, DeepSpeed }\n'
                'pub enum DeployEngine { Vllm, OpenVino }\n',
                encoding="utf-8",
            )
            (root / "src/server/mod.rs").write_text(
                'pub fn router() { Router::new().route("/api/health", get(h)) }\n'
                '#[cfg(test)]\nmod tests { fn t() { Router::new().route("/test-only", get(h)); } }\n',
                encoding="utf-8",
            )
            (root / "src/rag/crosslingual.rs").write_text(
                'const CONCEPT_LEXICON: &[ConceptGroup] = &[\n  ConceptGroup { id: "a" },\n  ConceptGroup { id: "b" },\n];\n',
                encoding="utf-8",
            )
            (root / "web/i18n.js").write_text(
                "const DICT = {\n  en: {\n    'k1': 'One',\n    'k2': 'Two',\n  },\n  th: {\n    'k1': 'หนึ่ง',\n    'k2': 'สอง',\n  },\n};\n",
                encoding="utf-8",
            )
            (root / "docs/NEW_GUIDE.md").write_text("# New Feature Guide\n", encoding="utf-8")
            (root / "docs/PROMO_DRAFT.md").write_text("# Draft should be ignored\n", encoding="utf-8")
            (root / "tests/sample_tests.rs").write_text("#[test] fn ok() {}\n", encoding="utf-8")

            skeleton = (
                "# Header\n\n"
                "<!-- AUTO:WHATS_NEW:START -->\nold\n<!-- AUTO:WHATS_NEW:END -->\n\n"
                "<!-- AUTO:CLI_COMMANDS:START -->\nold\n<!-- AUTO:CLI_COMMANDS:END -->\n\n"
                "## ความเป็นส่วนตัวและความปลอดภัย\n\n"
                "<!-- AUTO:TECH_SPECS:START -->\nold\n<!-- AUTO:TECH_SPECS:END -->\n"
            )
            (root / "README.md").write_text(skeleton, encoding="utf-8")
            (root / "README.en.md").write_text(skeleton, encoding="utf-8")

            # 1. --check must detect drift
            drifted, diffs = sync_readme.sync_readmes(root, check_only=True)
            self.assertTrue(drifted)
            self.assertEqual(len(diffs), 2)

            # 2. sync updates both files cleanly
            changed, _ = sync_readme.sync_readmes(root, check_only=False)
            self.assertTrue(changed)

            th_out = (root / "README.md").read_text(encoding="utf-8")
            en_out = (root / "README.en.md").read_text(encoding="utf-8")
            for text in (th_out, en_out):
                self.assertIn("`v0.7.0`", text)
                self.assertIn("`panyaforge sync-memory`", text)
                self.assertIn("**2 Tools** (1 core + 1 brain)", text)
                self.assertIn("`panyaforge-kvcache`", text)
                self.assertIn("New Feature Guide", text)
                self.assertNotIn("PROMO_DRAFT", text)
                self.assertIn("1 HTTP/SSE/MCP Routes", text)
                self.assertIn("## ความเป็นส่วนตัวและความปลอดภัย", text)

            # 3. idempotent on second run
            drifted_after, diffs_after = sync_readme.sync_readmes(root, check_only=True)
            self.assertFalse(drifted_after, diffs_after)

    def test_missing_marker_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            sync_readme.replace_marker_block("no markers here", "WHATS_NEW", "hello")

    def test_readme_sync_workflow_hardening(self) -> None:
        wf = (REPO_ROOT / ".github/workflows/readme-sync.yml").read_text(encoding="utf-8")
        # All third-party/official GitHub Actions must be pinned to 40-char commit SHAs
        for uses_ref in re.findall(r"uses:\s*([^\s#]+)", wf):
            if uses_ref.startswith("./"):
                continue
            self.assertRegex(
                uses_ref,
                r"@[0-9a-f]{40}$",
                f"GitHub Action must be SHA-pinned: {uses_ref}",
            )
        # Ensure no ${{ ... }} expression interpolation inside shell run blocks
        run_blocks = re.findall(r"run:\s*\|\n((?:[ \t]+.*\n?)*)", wf)
        self.assertGreaterEqual(len(run_blocks), 3)
        for block in run_blocks:
            self.assertNotIn("${{", block, f"Avoid inline expression in shell run block:\n{block}")


if __name__ == "__main__":
    unittest.main()
