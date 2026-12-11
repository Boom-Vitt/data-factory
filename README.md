<p align="center"><img src="assets/banner.svg" alt="data-factory: every AI conversation you have ever had, in one factory on your own disk" width="100%"></p>

# data-factory

[![test](https://github.com/Boom-Vitt/data-factory/actions/workflows/test.yml/badge.svg)](https://github.com/Boom-Vitt/data-factory/actions/workflows/test.yml)

### One factory for every AI conversation you have ever had.

You talk to Claude Code, Codex, Gemini, Antigravity, ChatGPT, Grok and a dozen other agents. Every question, every answer and every piece of finished work is scattered across hidden folders in a dozen formats, or locked in someone else's cloud.

`data-factory` pulls all of it into one plain JSONL store on your own disk: searchable today, ready to fine-tune your own local model tomorrow.

- **One file, zero dependencies.** `factory.py` is plain Python standard library (3.9 or newer) and runs on macOS, Linux and Windows.
- **Nothing leaves your machine** unless you ask for it. No account, no server, no telemetry. The one exception is the optional `label --yes` command below.
- **You choose what is collected.** Name a folder and it is never read again.
- **No hooks to install.** It reads the transcripts your agents already write.
- **One MCP server**, connected to all your agents with one command.
- **One page** that shows your whole factory, popped up in your browser whenever an agent uses it.

## Quick start

```bash
git clone https://github.com/Boom-Vitt/data-factory
```

```bash
python3 data-factory/factory.py collect
```

```text
claude-code    3125 sessions found,   3006 updated,    39325 messages written
codex            62 sessions found,     62 updated,     1343 messages written
gemini            2 sessions found,      0 updated,        0 messages written
antigravity      12 sessions found,     12 updated,      751 messages written
```

Run it again any time. Only sessions that changed are rewritten, so it is safe to put on a timer:

```bash
(crontab -l 2>/dev/null; echo "0 * * * * python3 $PWD/data-factory/factory.py collect") | crontab -
```

On Windows, the same with Task Scheduler:

```bash
schtasks /create /sc hourly /tn data-factory /tr "python C:\path\to\data-factory\factory.py collect"
```

### Choose what is collected

Keep a folder out of the factory, for example client work:

```bash
python3 data-factory/factory.py exclude ~/work/client-project
```

This deletes the conversations already stored from that folder (and everything inside it) together with the images and files pasted into them, rebuilds the training files without them, and skips the folder on every later collect. `exclude` with no folder shows the list, and `exclude FOLDER --remove` takes one off again. The list is a plain file, `~/.data-factory/exclude.txt`.

It works for agents that record which folder a conversation happened in: Claude Code and Codex. Gemini CLI, Antigravity, web exports and `factory_log` entries carry no folder, so they cannot be excluded this way.

To stop the factory page opening in your browser, set `DATA_FACTORY_NO_OPEN=1` for the MCP server.

### Label your requests with an AI agent (optional)

Keyword rules can tell a request you typed from machine chatter, but not what the request was for or whether the answer was any good. An AI agent can. This is the only command that sends your text anywhere, so it is off unless you say otherwise:

```bash
python3 data-factory/factory.py label
```

```text
0 of 1,222 typed requests are labelled; 1,222 are not.
This run would send 50 requests and the end of their answers (about 25,634 tokens of your text) to claude in 5 calls. Excluded folders are never in this set.
Nothing was sent. Add --yes to send, --limit N to change how many.
```

Add `--yes` to send that batch. Each request gets a task, a difficulty, a language and a verdict on its answer (good, bad or unsure), saved in `~/.data-factory/labels.jsonl` and copied onto the matching lines of `train.jsonl` as `"labels"`. Later runs only send what is still unlabelled.

- It uses the agent CLI you already have and are signed in to: `claude`, `codex` or `gemini` (pick one with `--with`). The usage counts against that account.
- `--limit N` caps one run; the default is 50 requests.
- `--command your-program args` uses any program that reads the instructions on standard input and prints a reply, for example a model running on your own machine.
- Only the first 1,200 characters of each request and the last 1,200 of its answer are sent. Secrets were already replaced on the way in, with the limits described under Privacy.

### Connect your agents

One command connects the factory to every AI client it finds on your machine:

```bash
python3 data-factory/factory.py install
```

```text
Claude Code     connected. Start a new session to use it.
Codex           connected. Start a new session to use it.
Gemini CLI      connected. Start a new session to use it.
Claude desktop  connected. Quit and reopen the app to load it. (previous config saved as claude_desktop_config.json.bak)
```

Clients that are not installed are skipped. To connect just one, name it: `factory.py install codex`.

Each client then has three tools: `factory_log`, `factory_search` and `factory_show`. Clients load MCP servers when a session starts, so open a new session before you look for them.

| Client | Where to see it |
| --- | --- |
| Claude Code | type `/mcp` in a new session |
| Codex | `codex mcp list` |
| Gemini CLI | `gemini mcp list` |
| Claude desktop app | with the app's local MCP servers, after a restart |

The first tool call in each agent session opens the factory page (`~/.data-factory/index.html`) in your browser: a 3D factory floor you can drag to turn, with one machine per agent, conveyor belts carrying conversations in and crates of training pairs coming out, plus tables of totals and your latest sessions. Under the floor it lists what your data can train (search, a test set, a prompt router, report writing, summaries, a Thai assistant, OCR, speech), how many examples you have for each, and which open model to start from. Every later call refreshes it, and the open tab reloads itself. It is a local file; nothing is served or uploaded.

<details>
<summary>Set it up by hand, or in another MCP client</summary>

Any client that can launch a local (stdio) MCP server works. The command is `python3 /path/to/data-factory/factory.py mcp`.

```bash
claude mcp add --scope user data-factory -- python3 /path/to/data-factory/factory.py mcp
```

```bash
codex mcp add data-factory -- python3 /path/to/data-factory/factory.py mcp
```

```bash
gemini mcp add -s user data-factory python3 /path/to/data-factory/factory.py mcp
```

For clients configured with JSON (Claude desktop's `claude_desktop_config.json`, Cursor, and others):

```json
{ "mcpServers": { "data-factory": { "command": "python3", "args": ["/path/to/data-factory/factory.py", "mcp"] } } }
```

</details>

**Why is it not under Connectors in Claude?** Connectors are remote servers on the internet that Claude's cloud calls. The factory is a local program that reads files on your own disk, which is the point: your conversations never leave your machine. Turning it into a Connector would mean publishing your store at a public address.

### Ask your agent

- "Show me the factory."
- "Search the factory for how we fixed the Supabase auth bug last month."
- "Save this question and your answer to the factory."

### Use the terminal

```bash
python3 factory.py show
```

```bash
python3 factory.py search "docker compose"
```

```bash
python3 factory.py import ~/Downloads/chatgpt-export.zip
```

```bash
python3 factory.py ocr ~/my-ocr-dataset
```

```bash
python3 factory.py export
```

`ocr` indexes every `{"image": ..., "text": ...}` record in the JSONL manifests under a folder, as image + correct-text pairs for training an OCR model. It records where each image is rather than copying it, and keeps anything under a `test` path apart as a held-out test set.

`export` writes two files in the chat `messages` format that fine-tuning tools (MLX, Unsloth, Axolotl, llama.cpp) accept, one prompt and its full answer per line. It also runs at the end of every `collect`, so they are always current.

| File | What is in it |
| --- | --- |
| `train.jsonl` | Requests you typed yourself (60 characters or longer) |
| `train_briefs.jsonl` | Briefs one AI wrote for another, with the report that came back. Kept apart because both sides are machine-written |

Left out of both: short steers ("done?", "continue"), agent-to-agent messages, context summaries, automated OCR calls, and exact repeats of a prompt. The sorting is by keyword rules, so check a sample before training on it.

## What gets collected

| Agent | How | Where it is read from |
| --- | --- | --- |
| Claude Code (CLI, desktop, IDE, Orca workers) | `collect` | `~/.claude/projects` |
| Codex (CLI, app, Orca workers) | `collect` | `~/.codex/sessions` |
| Gemini CLI | `collect` | `~/.gemini/tmp/*/chats` |
| Antigravity | `collect` | `~/.gemini/antigravity/brain` |
| ChatGPT | `import` | your data export (`.zip`) |
| Claude.ai chat | `import` | your data export (`conversations.json`) |
| Grok, Cowork, anything else with MCP | `factory_log` tool | the agent saves its own turns |

## How it works

Every message becomes one line:

```json
{"source": "codex", "session": "rollout-…", "role": "user", "text": "…", "ts": "2026-11-14T09:42:06Z", "model": "…", "cwd": "/path/to/project"}
```

Stored as `~/.data-factory/sessions/<source>/<session>.jsonl` (set `DATA_FACTORY_HOME` to move it). Tool calls, tool output and harness chatter are dropped, so what remains is what you asked and what the agent told you.

Images and files you pasted into a chat are kept too (Claude Code and Codex). Each is saved once under `~/.data-factory/media/`, named by its content hash, and the message that carried it gains a `"media": ["ab/abcd….png"]` field. Images an agent read by itself through a tool, such as screenshots, are tool output and are not stored.

## Privacy

Your conversations contain your code, your clients and your keys. So:

- The store lives **outside** this repository and is never committed.
- Common secret shapes (API keys, tokens, JWTs, private keys) are replaced with `[REDACTED]` on the way in. This is a safety net, not a guarantee: run a real scanner before you share or train on the data.
- Pasted images and files are stored exactly as they were. Nothing inside a picture is redacted, so a screenshot of a password stays a screenshot of a password.
- `label --yes` sends requests and answers to the AI provider behind the agent you choose. Nothing else in this tool sends anything.
- Only collect conversations you have the right to keep, and `exclude` the folders you should not.
- Some AI providers restrict using their models' output to train other models. Check the terms of the services you use before you train on this data.

## FAQ

**Does it capture a prompt the moment I send it?** No. It sweeps the transcripts agents already save, so schedule `collect` hourly. That means no hooks inside your agents and nothing to break when they update.

**Why JSONL files and not a database?** `grep`, `jq`, pandas and every training tool read them directly. Add a database when a real query needs one.

**An agent is missing.** A source is one glob and one ~6-line parser in `SOURCES` in `factory.py`. Pull requests welcome; please include a line in `test_factory.py`.

**Is the format stable?** The seven fields above are, plus the optional `media` list. Agent transcript formats are not, and they change without notice: if a source suddenly collects nothing, open an issue.

## Automated Corpus Scraping, License Gate & NAS Data Factory

In addition to collecting local agent transcripts, `data-factory` includes a zero-dependency **Corpus Factory** (`corpus_factory.py`) that scrapes, deduplicates, license-audits, and organizes datasets, frontier papers, and open-source repos for **RAG** and **Fine-tuning** by category:

- **Categories**: `rag_frontier`, `cyber_blue`, `cyber_red`, `cyber_purple`, `cyber_yellow`, `devsecops_coding`, `thai_ocr`, `thai_speech`, `thai_nlp_code`
- **Strict License Gate**:
  - **Free / Permissive Commercial** (`MIT`, `Apache-2.0`, `CC0`, `CC-BY`, `BSD`, `NVIDIA Open Model License`) -> exported to both `rag/<category>/chunks.jsonl` and `finetune/<category>/sft.jsonl`
  - **ShareAlike / Copyleft** (`CC-BY-SA`, `GPL`) -> stored in `rag/` (flagged) and excluded from `finetune/` by default
  - **Paid / Non-Commercial / RAIL-M / Gated / Unknown** -> excluded from the free pool and logged into `to_buy/to_buy_list.jsonl` & `to_buy/TO_BUY_LIST.md`
- **Global Deduplication**: SQLite canonical-ID, SHA-256 content/title hashing, and 3-gram Jaccard near-duplicate filtering prevent repeats across scheduled 5-hour rounds.
- **Open-Weight Distillation Audit**: exports verified commercial distillation & synthetic data rights (`distillation/DISTILLATION_AUDIT.md`).
- **NAS Storage with Safe Fallback**: writes directly to `DATA_FACTORY_NAS` (default `~/nas-models/data-factory`) when mounted and responsive, or stages locally and syncs later via `nas-sync`.

```bash
# Run one deduplicated, license-gated scrape & 10-bot council audit round
python3 factory.py scrape --nas-dir ~/nas-models/data-factory

# Export the Open-Weight Model Distillation & Synthetic Data Rights audit
python3 factory.py distillation

# Sync locally staged data onto NAS once mounted
python3 factory.py nas-sync
```

## Contributing

```bash
python3 test_factory.py
python3 test_corpus_factory.py
```

It runs against a temporary fake home and touches none of your data. The same check runs on Linux, macOS and Windows for every pull request.

## License

MIT

## Phase 2 harvest (`phase2_harvest.py`)
Generic, resumable, license-gated harvester: asr (FLEURS, YouTube owner + CC only), coding, ocr, vlm, llm (+long-form "MTP" bucket), cyber (NVD, cvelistV5, CWE, CAPEC, ATT&CK, KEV, GHSA, OSV).
Output: `<NAS>/phase2/<category>/<subcategory>/…`, index `<NAS>/phase2/catalog/CATEGORY_INDEX.json`, state `~/data-factory-staging/phase2_state.sqlite`.
Setup: `python3.14 -m venv ~/.venvs/phase2 && ~/.venvs/phase2/bin/pip install pyarrow huggingface_hub requests`.
Next round: `~/.venvs/phase2/bin/python phase2_harvest.py [--only cyber,llm] [--source id]`; checks: `--selfcheck`, `--dry-run`.
Add sources by appending to `SOURCES`; NAS writes are throttled via `nas_probe.py` (pause at p50 > 3x baseline or > 100 ms twice).
Long-run (unattended, no agent): `phase2_run.sh` execs `phase2_loop.py`, so `~/data-factory-staging/{A,B}.pid` is a long-lived supervisor.
Tier order 1 (legit/permissive) -> 2 (3rd-party dumps) -> 3 (other-channel YouTube + polite robots-honoring crawl; plain HTTP first, CloakBrowser in Docker only as fallback; no proxies, no logins, no captcha solvers), then incremental rounds forever: cyber daily, everything else weekly (`--refresh`: HF sources re-scan only when the dataset revision changed).
It exits only on SIGTERM (0), NAS free floor (3) or a crash / 6 consecutive failed passes (1). YouTube 429/bot-check is slept through (3 h doubling to 12 h), never an exit.
`nohup ./phase2_run.sh A cyber,llm,coding,ocr,vlm,sharealike,platform_restricted >/dev/null 2>&1 & disown; nohup ./phase2_run.sh B asr,youtube_standard >/dev/null 2>&1 & disown`
Starting it again takes over the pid file and winds the old runner down gracefully. Progress: `tail -3 <NAS>/phase2/logs/A-*.log` · `phase2_harvest.py --report` · Stop: `kill -TERM $(cat ~/data-factory-staging/A.pid)` · Resume: rerun the same command (state-driven).

### Augmentation stage (`phase2_synth.py`)
Starts by itself (inside runner A's supervisor) only when tiers 1-3 are done on A and B, the last full incremental round added < 1% new rows, and the NAS is above the floor (`phase2_synth.py --trigger` says why not). `touch ~/data-factory-staging/SYNTH_STOP` pauses it.
Generators must be open-weight, Apache-2.0/MIT, license text verified (`--verify-generators` -> `synth_generators.json`); local `mlx_lm.server` on 127.0.0.1 only, no accounts/keys/hosted providers. Seeds are commercial-safe `phase2/` rows only.
Output `<NAS>/synthetic/<category>/` + `catalog/SYNTH_INDEX.json`; rows carry `synthetic=true`, generator model/version/license, `seed_id`, `prompt_template_id`; capped per category at the real row count. Check it works: `phase2_synth.py --dry-run` (~20 rows, no NAS writes).

### CloakBrowser fallback (tier 3 crawl only; owner-approved 2026-12-11)
Plain HTTP stays the default. Only when it gets 403/503, a challenge page, or a JS-only shell does `cloak_fetch()` run **one page** in `cloakhq/cloakbrowser:0.6.5` (digest-pinned, keyless; 0.7+ and 0.8 need a license key, so they are not used). The container sees only `~/data-factory-staging/cloak` (no home, keychain, browser profiles, NAS or credentials), has no proxy, cookies or login, a fresh profile per page, 1.5 GB RAM cap, one at a time, and waits while host free RAM < 12%. robots.txt is checked on the host for every URL, redirects off-host are dropped, pacing is unchanged (>= 6 s/site). A challenge or ban it cannot pass, or 429, triggers the usual 3 h back-off and then the site is skipped. Per-site fetcher counts: state key `crawl_fetchers`; each row has `fields.fetcher`.
