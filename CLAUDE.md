# NoseKnows: for agents working on this repo

One memory for every AI agent the user has, on their own disk. `brain.py` indexes and searches `.md` notes, `factory.py` stores conversations and serves MCP, `learn.py` drafts rules from corrections, `web.py` is the local page. The corpus tools (`corpus_factory.py` and what imports it) are separate.

Run before every commit; all must end in `ok`, and the last must show `wrong note 0%`:

    python test_factory.py && python test_brain.py && python test_web.py && python test_corpus_factory.py && python eval_brain.py

Rules that tests cannot see:

- Standard library only, Python 3.9 and up, on macOS, Linux and Windows. Thai must work.
- Notes are the user's. Never edit, overwrite or delete one. `index.db` and `sessions.db` are derived: change what goes in them, then raise `SCHEMA`.
- Every read goes through `narrow()` (notes) or `scopes_of()` (conversations). Never query `main.gv_*` for text an agent will see.
- Nothing leaves the machine without `--yes`.
- README.md and docs/ are in Thai, README.en.md in English. When behaviour changes, change them in the same commit.
- A bug fix comes with the assertion that fails without it.
- Work on a branch and open a pull request. Commit as the owner or Claude, with no other bot credited.

## PanyaForge Rust Dual-Stack & Beyond-Paper Notes

- Preserve upstream Python invariants: `0.1.0` version parity across `.claude-plugin/plugin.json`, `pyproject.toml`, and `factory.py`; `skills/second-brain/SKILL.md` `< 60` lines; valid Markdown links and anchors verified by `test_factory.py`.
- PanyaForge v5 (Phases 1–50) Rust dual-stack MCP surface: **62 tools (12 core + 50 brain)**, **31 static resources + 5 URI templates**, and **19 prompts**.
- Proxy models: 6 Beyond-Paper models (`panyaforge-agentic`, `panyaforge-raptor`, `panyaforge-architect`, `panyaforge-budget`, `panyaforge-hippo`, `panyaforge-prospective`).
- Key v5 modules: `src/graphrag/hippo/`, `src/rag/{prospective_types,sufficiency,wave2_ppr,prospective}.rs`, `src/bridge/benchmark_v5_*.rs`.
- Benchmark Arena: 8 Architectures × 7 Categories (28 cases), Release PanyaForge v5 `0.896` vs HippoRAG v2 `0.792` (`+0.104`) & Predicted HippoRAG v3 `0.791` (`+0.104`).
- Hard engineering rule: NEVER write contiguous fake credential literals in Rust tests — always use `concat!(...)` so GitHub Secret Scanning stays at 0 alerts.

Run the Rust verification gate alongside the Python suite:

    node --check web/*.js && cargo clippy --all-targets -- -D warnings && cargo test --all-targets && python3 tests/test_panyaforge_compat.py
