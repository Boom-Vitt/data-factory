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
- **A Second Brain**: your notes as plain `.md` files, with GraphRAG search that every agent can use. See [Second Brain](#second-brain).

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

Each client then has six tools: `factory_log`, `factory_search` and `factory_show` for your conversations, and `brain_save`, `brain_search` and `brain_graph` for your [Second Brain](#second-brain). Clients load MCP servers when a session starts, so open a new session before you look for them.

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

## Second Brain

One place for what you know: notes, decisions, people, and how they connect. data-factory keeps it as plain Markdown on your own disk and gives every agent you use the same way to search it and add to it.

- **Plain `.md` files.** Notes live in `~/.data-factory/brain/notes`. Open that folder as an Obsidian vault, edit notes in any editor, back them up like any folder.
- **GraphRAG search.** Search finds passages by text (and by meaning, if you run a local embedding model), then follows `[[links]]`, `#tags` and named relations to the passages connected to them. Each passage comes back with its file and line and the links that led to it. The brain returns evidence; your agent writes the answer.
- **No model builds the graph.** Links, tags, headings and frontmatter do. An agent saving a note adds the entities and relations it noticed.
- **The notes are the truth.** The index is one SQLite file built from them. Delete it, run `brain build`, and you get the same answers. Notes you edit by hand are picked up by the next search.

### Install it as a Claude Code plugin

```bash
claude plugin marketplace add Boom-Vitt/data-factory
```

```bash
claude plugin install data-factory@data-factory
```

Or, inside a Claude Code session, in one step:

```text
/plugin install data-factory --marketplace Boom-Vitt/data-factory
```

Start a new session. The plugin brings the data-factory MCP server with all six tools, and a `second-brain` skill that tells Claude when to search the brain and when to save to it. The server runs with `python3`, so that must be on your `PATH`. If you already connected Claude Code with `factory.py install`, remove that copy so the tools are not listed twice: `claude mcp remove data-factory -s user`.

Codex, Gemini CLI and the Claude desktop app use the same server: connect them with [`factory.py install`](#connect-your-agents).

### Use the terminal

Bring in notes you already have: one `.md` or `.txt` file, or a whole folder, Obsidian vault included.

```bash
python3 data-factory/factory.py brain add my-notes
```

```text
4 notes from /home/you/my-notes: 4 copied, 0 already in the brain
Indexed 4 notes: 5 passages, 6 entities, 9 edges. No embedding backend is set, so search uses FTS + graph.
Notes: /home/you/.data-factory/brain/notes
```

Files are copied in, never moved; a note already in the brain is never replaced. Hidden folders such as `.obsidian` are skipped.

```bash
python3 data-factory/factory.py brain search "Who do I talk to about the Falcon flight software?"
```

```text
FTS + graph. No embedding backend is set, so vectors were skipped: set DATA_FACTORY_EMBED_URL and DATA_FACTORY_EMBED_MODEL to a local /v1/embeddings server to add them.
Notes: /home/you/.data-factory/brain/notes

1. my-notes/Project Falcon.md:4  score 1.00  text match
   # Project Falcon
   Project Falcon is our delivery drone. Its flight software runs on the [[Kestrel Engine]].

2. my-notes/Project Falcon.md:8  score 0.98  text match
   ## Status
   Test flights start in spring. #roadmap

3. my-notes/Kestrel Engine.md:1  score 0.50  1 hop away
   via my-notes/Project Falcon.md:4 -links_to-> Kestrel Engine
   # Kestrel Engine
   A small real-time scheduler, written by [[Mira Okafor]]. It runs every task on a fixed 5 ms tick.

4. my-notes/people/Mira Okafor.md:1  score 0.25  2 hops away
   via my-notes/Project Falcon.md:4 -links_to-> Kestrel Engine; my-notes/Kestrel Engine.md:1 -links_to-> Mira Okafor
   # Mira Okafor
   Mira keeps the on-call rota. Ask her before changing anything with a timer in it.
```

The note about Mira shares no words with the question. The graph found it two links away. Half the passages are direct matches and the rest come through the graph, when it has any; `-n 12` returns more.

```bash
python3 data-factory/factory.py brain graph "Kestrel Engine"
```

```text
Kestrel Engine: note my-notes/Kestrel Engine.md, 2 edges
  Kestrel Engine -links_to-> Mira Okafor     my-notes/Kestrel Engine.md:3
  Project Falcon -links_to-> Kestrel Engine  my-notes/Project Falcon.md:6
```

`brain graph` with no name lists the most connected entities. `brain build` rebuilds the index from the notes; run it after changing the embedding settings below.

### Ask your agent

- "Remember that we moved the Falcon test flights to May."
- "What do I know about the Kestrel Engine?"
- "Search my brain for who owns the on-call rota, and show me where it says so."

| Tool | What it does |
| --- | --- |
| `brain_save` | Writes `<title>.md` with frontmatter and indexes it. Takes `title`, `content`, and optionally `tags`, `entities` and `relations` (`{"source": ..., "relation": ..., "target": ...}`). A second note with the same title becomes `<title> 2.md`; nothing is overwritten. |
| `brain_search` | Ranked passages for a question, each with its `path:line`, how it was found (text, vector, or how many hops away) and the edges that connected it. |
| `brain_graph` | The most connected entities, or every edge of one entity with the line each comes from. |

A note an agent saved:

```markdown
---
title: "Kestrel Benchmarks"
created: "2026-12-23T09:14:02+00:00"
tags: ["perf"]
entities: ["Kestrel Engine"]
relations:
  - "Kestrel Benchmarks -> measures -> Kestrel Engine"
---
Kestrel schedules 10k tasks per second on one core.
```

### What builds the graph

| In a note | Becomes |
| --- | --- |
| `[[Note]]`, `[[Note\|label]]`, `[[Note#Heading]]` | a `links_to` edge from that passage to the note named `Note` (matched on the file name, as Obsidian does) |
| `#tag` in the text, `tags:` in the frontmatter | a `tagged` edge |
| `entities:` in the frontmatter | a `mentions` edge from each passage that names the entity |
| `relations:` in the frontmatter, `"A -> relation -> B"` | an edge between the two entities |
| headings | passage boundaries: each section is one passage, and the note `contains` them |

Search starts from the passages that match the question, crosses at most two entities, and scores each hop at half the one before.

### Search by meaning (optional)

Text search finds words. To also find passages that mean the same thing in other words, run a local embedding model behind an OpenAI-compatible `/v1/embeddings` endpoint: [Ollama](https://ollama.com), LM Studio and llama.cpp's `llama-server` all serve one. With Ollama:

```bash
ollama pull bge-m3
export DATA_FACTORY_EMBED_URL=http://localhost:11434/v1/embeddings
export DATA_FACTORY_EMBED_MODEL=bge-m3
python3 data-factory/factory.py brain build
```

LM Studio serves the same endpoint at `http://localhost:1234/v1/embeddings`; use the embedding model's name as it lists it. The first line of `brain build` then ends `..., 5 vectors from bge-m3.` and search results start with `vectors + FTS + graph`.

`brain build` records the URL and model in the index, so the MCP server, which your agent starts without your shell's variables, embeds questions with the same model. The variables override what was recorded. Vectors from one model are never compared with another's: after changing the model, run `brain build`. When the embedding server is down, search falls back to FTS + graph and says so in its first line. Passages are embedded once and kept by content, so a rebuild only embeds what changed.

Thai is written without spaces between words, so text search splits Thai into overlapping three-letter pieces. A multilingual embedding model such as `bge-m3` helps most here.

### Host it on a VPS

Run the brain on a server and the agents you use on any machine talk to the same notes. An app connects if it can reach an MCP server by URL with a fixed bearer token; an app that accepts only OAuth cannot, because this server has a token, not an OAuth login.

| App | Connects | How | Source |
|---|---|---|---|
| Claude Code | Yes | `claude mcp add` with a header, below | Run against this server |
| Claude app | Yes | A custom connector with the request header `authorization` set to `Bearer <token>`, on all plans. The server must be reachable from the internet on port 443. | [Docs](https://claude.com/docs/connectors/custom/add-unlisted) |
| Codex CLI and IDE extension | Yes | `bearer_token_env_var`, below | Run: codex-cli 0.179.0 with the line below listed all three tools |
| ChatGPT desktop app | Through Codex | It shares Codex's MCP configuration on the same machine. | [Docs](https://learn.chatgpt.com/docs/extend/mcp) |
| Gemini CLI | Yes | `gemini mcp add` with a header, below | Run against this server |
| Hermes Agent | Yes | `url` and `headers` under `mcp_servers` in `config.yaml` | Run: `hermes mcp test` with v1.0.8 connected and listed all three tools ([docs](https://hermes-agent.nousresearch.com/docs/reference/mcp-config-reference)) |
| ChatGPT on the web | No | A custom MCP server there takes OAuth or no authentication. | [Docs](https://developers.openai.com/api/docs/guides/custom-mcp-server) |
| Gemini app | No | It needs OAuth, and custom apps are open only to users in the US. | [Docs](https://support.google.com/gemini/answer/17209137) |

Rows marked Run were connected to this server; the others come from each vendor's documentation, read on 2026-12-23.

```bash
export DATA_FACTORY_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
python3 data-factory/factory.py mcp --http
```

```text
data-factory MCP over HTTP at http://127.0.0.1:8765/mcp: brain tools only, bearer token required
```

- It speaks MCP Streamable HTTP and offers only `brain_save`, `brain_search` and `brain_graph`. The conversation tools stay on the local stdio server, so your conversations never go online.
- It listens on 127.0.0.1 unless `--host` says otherwise, and it refuses any other address while `DATA_FACTORY_TOKEN` is unset. With the token set, every request must carry `Authorization: Bearer <token>` (the word Bearer in any case); anything else gets 401 and never reaches a tool.
- Requests from web pages (they carry an `Origin` header) get 403. While no token is set, so does a request that a proxy marked with `X-Forwarded-For` or `Forwarded`, as Caddy does; a proxy or tunnel that adds neither goes unnoticed, so set the token whenever anything forwards to the server. One request is one message of at most 1 MB.

The server speaks plain HTTP; TLS is the reverse proxy's job. [Caddy](https://caddyserver.com) fetches a certificate by itself:

```bash
caddy reverse-proxy --from brain.example.com --to 127.0.0.1:8765
```

To keep it running, a systemd service is enough. Create its user with `sudo useradd -m brain`, and put `DATA_FACTORY_TOKEN=...` in `/etc/data-factory.env`, readable only by root:

```ini
[Unit]
Description=data-factory Second Brain
After=network.target

[Service]
EnvironmentFile=/etc/data-factory.env
ExecStart=/usr/bin/python3 /opt/data-factory/factory.py mcp --http
User=brain
Restart=always

[Install]
WantedBy=multi-user.target
```

Then connect each agent by URL, with the same token in your shell:

```bash
claude mcp add --transport http brain https://brain.example.com/mcp --header "Authorization: Bearer $DATA_FACTORY_TOKEN"
```

```bash
codex mcp add brain --url https://brain.example.com/mcp --bearer-token-env-var DATA_FACTORY_TOKEN
```

```bash
gemini mcp add -s user -t http -H "Authorization: Bearer $DATA_FACTORY_TOKEN" brain https://brain.example.com/mcp
```

Codex reads the token from `DATA_FACTORY_TOKEN` each time it starts, so export it in the shell you run Codex from; Claude Code and Gemini CLI store the header in their config. Any other client that takes a Streamable HTTP URL and a header connects the same way.

Back up the notes folder; the index rebuilds from it. From your own machine:

```bash
rsync -a brain@brain.example.com:.data-factory/brain/notes/ ~/brain-backup/
```

For search by meaning on the server, run the embedding model there too and add the two `DATA_FACTORY_EMBED_` variables to `/etc/data-factory.env`.

### Where it lives

```text
~/.data-factory/brain/
  notes/      your notes, one .md file each: an Obsidian vault, and the source of truth
  index.db    passages, vectors, full-text index, graph nodes and edges, all rebuilt from notes/
```

`DATA_FACTORY_HOME` moves it along with the rest of the store. Any `graph_vector.db` you have from other tools is never opened.

To remove the brain, delete `~/.data-factory/brain`. To keep the notes and drop only the index, delete `index.db`.

### Privacy

- The brain sends nothing anywhere by itself. With `DATA_FACTORY_EMBED_URL` set, or recorded by `brain build`, note text and questions go to that server, so point it at one on your own machine. To stop, unset the variables and delete `index.db`.
- `brain_save` and `brain add` replace common secret shapes with `[REDACTED]` on the way in, with the limits described under [Privacy](#privacy). The files you import are not changed.
- `mcp --http` puts your notes on the network: anyone with the token can read and change them. Use HTTPS, a long random token, and a new token if one leaks.
- An agent saves whatever it is told to remember. Read your notes folder now and then, as you would any folder your tools write to.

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
python3 test_brain.py
```

It runs against a temporary fake home and touches none of your data. The same check runs on Linux, macOS and Windows for every pull request.

## License

MIT
