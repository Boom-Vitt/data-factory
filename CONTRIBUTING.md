# Contributing

Thai or English, both are fine. ใช้ภาษาไทยหรืออังกฤษก็ได้

## Run the tests

Nothing to install. They use a temporary home and never touch your data:

```bash
python3 test_factory.py
python3 test_brain.py
python3 test_web.py
python3 test_corpus_factory.py
python3 eval_brain.py
```

Each ends in `ok`, and `eval_brain.py` must show `wrong note 0%`. Every pull request runs them on macOS, Linux and Windows, on the oldest supported Python (3.9, or 3.10 on macOS) and the newest.

## Dual-Stack Verification Checklist (Rust + JS + Python)

Before opening a pull request, run the full dual-stack verification commands and target impacted tests:

```bash
# JS syntax check
for f in web/*.js; do node --check "$f"; done

# Rust lint & test suite
cargo clippy --all-targets -- -D warnings
cargo test --all-targets -- --test-threads=4

# Full Python suite + PanyaForge compatibility tests
python3 test_factory.py && python3 test_brain.py && python3 test_web.py && python3 test_corpus_factory.py && python3 test_mega_factory.py && python3 eval_brain.py && python3 tests/test_panyaforge_compat.py

# Recommend additional targeted tests for changed files before opening a PR
panyaforge graph code-impact --action recommend-tests --files <changed>
```

## PanyaForge v5 Verification Checklist

Before merging PanyaForge v5 changes, confirm every gate below passes:

- [ ] **Web JS syntax**:
  ```bash
  for f in web/*.js; do node --check "$f"; done
  ```
- [ ] **Rust clippy (zero warnings)**:
  ```bash
  cargo clippy --all-targets -- -D warnings
  ```
- [ ] **Rust test suite**:
  ```bash
  cargo test --all-targets
  ```
- [ ] **All 7 Python CI suites** (`eval_brain.py` must report `wrong note 0%`):
  ```bash
  python3 test_factory.py && python3 test_brain.py && python3 test_web.py && python3 test_corpus_factory.py && python3 test_mega_factory.py && python3 eval_brain.py && python3 tests/test_panyaforge_compat.py
  ```
- [ ] **Zero-raw-credential `concat!()` hygiene**: Never put literal API key or token strings in tests or fixtures. Construct synthetic secrets with `concat!()` (for example `concat!("sk-", ...)` or `concat!("ghp", ...)`) so push protection and redaction checks never trigger on test data.
- [ ] **Zero-disk-write checks for `ReadOnly` guest routes**: Confirm every `TokenPermission::ReadOnly` HTTP/MCP/resource route rejects mutations and performs zero disk writes (no index, graph, or state file writes on guest reads; verified in [deploy_server_tests.rs](tests/deploy_server_tests.rs) and [security_penetration_tests.rs](tests/security_penetration_tests.rs)).

## What a change needs

- Python standard library only, 3.9 and up. It has to work with Thai text.
- A bug fix comes with an assertion that fails without it.
- When behaviour changes, change the docs in the same pull request: `README.md` and `docs/` in Thai, `README.en.md` in English. If you write only one of the two languages, say so and we will do the other.
- Notes belong to the user. No code may edit, overwrite or delete one.
- Nothing leaves the user's computer without `--yes`.

[CLAUDE.md](CLAUDE.md) says the same to coding agents.

## Add an agent

A good first change. A source is one glob and a parser of about six lines in `SOURCES` in `factory.py`, plus a line in `test_factory.py`. Use a made-up transcript in the test, never a real one.

## Where things are

| File | What it does |
| --- | --- |
| `factory.py` | The command line, the conversation store and the MCP server |
| `brain.py` | Indexing and searching the notes |
| `learn.py` | Drafting rules from corrections |
| `web.py` | The local page |
| `corpus_factory.py` and what it works with | The separate dataset tools |
