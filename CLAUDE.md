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
- Rust dual-stack surface covers 60 MCP tools, 27 static resources, and 19 prompts.

Run the Rust verification gate alongside the Python suite:

    node --check web/*.js && cargo clippy --all-targets -- -D warnings && cargo test --all-targets && python3 tests/test_panyaforge_compat.py
