<p align="center"><img src="assets/noseknows-brain.jpg" alt="NoseKnows: one memory shared by Claude, Codex, Gemini CLI, Hermes and local AI" width="100%"></p>

# NoseKnows

[ไทย](README.md) · **English**

[![test](https://github.com/Boom-Vitt/noseknows/actions/workflows/test.yml/badge.svg)](https://github.com/Boom-Vitt/noseknows/actions/workflows/test.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![macOS, Linux, Windows](https://img.shields.io/badge/os-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)
[![MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

### One memory for every AI agent you use, on your own disk

Tell one agent once and the others know it too. Each client's notes stay apart, and a fact that was replaced stops showing up in answers. All of it is plain `.md` files on your computer. Works with Claude Code, Codex, Gemini CLI, Claude desktop and anything else that speaks MCP.

<p align="center"><img src="assets/noseknows-demo.gif" alt="Simulated demo: Claude Code is told once that Birch deploys need approval. Codex then knows that rule without seeing another client's, and Gemini CLI answers with the current price, not the old one" width="100%"></p>

## Quick start

Install with [uv](https://docs.astral.sh/uv/getting-started/installation/) (or `pipx install` with the same URL):

```bash
uv tool install git+https://github.com/Boom-Vitt/noseknows
```

Connect it to every AI client found on this computer, then start a new session:

```bash
noseknows install
```

Tell one agent "Remember: I use pnpm, never npm. Save it as a rule." Then open another and ask "How do I add a package?"

Bring your past conversations from every agent into one searchable place:

```bash
noseknows collect
noseknows search "docker compose"
```

<details>
<summary>Rather not install anything?</summary>

It needs only the Python standard library, so a clone runs as it is. Type `python3 noseknows/factory.py` wherever a command says `noseknows`:

```bash
git clone https://github.com/Boom-Vitt/noseknows
python3 noseknows/factory.py install
```

Only use Claude Code? It is also a plugin:

```bash
claude plugin marketplace add Boom-Vitt/noseknows
claude plugin install noseknows@noseknows
```

</details>

## What you get

| Feature | What it means |
| --- | --- |
| **Rules an agent sees from the first message** | No prompting, and no hoping it searches. Checked with Claude Code, Codex and Gemini CLI ([versions and results](docs/agents.md)) |
| **Each client's work stays apart** | Map a folder to a client; an agent working there sees that client's notes and the shared ones |
| **New facts replace old ones** | The new price comes in, the old one leaves the answers. The old note itself is kept |
| **GraphRAG search** | By words, by meaning if you run a local embedding model, then along the links between notes. Every result names its file and line |
| **Files that are yours** | Notes are `.md` and open as an Obsidian vault. No note is ever overwritten |
| **Every conversation in one place** | Reads the transcripts your agents already write, with no hooks. Searchable, and exportable for fine-tuning |
| **Use it from any machine** | Run it on a VPS and hand out a token per client |

Notes and conversations are stored apart. Conversations do not flow into the notes by themselves: you or your agent choose what to save.

## See it all on one page

```bash
noseknows web
```

<p align="center"><img src="assets/factory-brain-web.webp" alt="The local page: conversations from five agents on the left, the notes as a 3D graph on the right (made-up sample data, shown in Thai)" width="100%"></p>

One dot is one note. Drag to turn it, click to read. The page is read-only and opens only from your own computer. Keep it off the internet: it shows your private notes and conversations.

## Does it pick the right notes?

`eval_brain.py` asks 7 questions, in Thai and English, over made-up notes for two clients that are meant to be confused: an old price and a new one, one client's rule and the other's.

| | Right note found | A note it must not show |
| --- | --- | --- |
| Plain word match | 86% | 86% |
| NoseKnows | 100% | 0% |

The set is small and we wrote it ourselves, so read it as a regression test, not a benchmark. Run `python3 noseknows/eval_brain.py cases.jsonl` from a clone to measure it on your own notes.

## Everyday commands

| Command | What it does |
| --- | --- |
| `noseknows brain add my-notes` | Copy a folder of `.md` or `.txt` notes in, such as an Obsidian vault |
| `noseknows brain search "..."` | Search the notes |
| `noseknows brain learn` | Find the times you corrected an agent. Sends nothing until you add `--yes` |
| `noseknows brain review` | Approve, edit or drop each drafted rule |
| `noseknows exclude ~/work/client` | Never collect that folder, and remove what was collected from it |
| `noseknows import export.zip` | Add a ChatGPT or Claude.ai data export |
| `noseknows export` | Write your requests and their answers as chat JSONL for fine-tuning |

To keep each client's notes apart, list the folders in `~/.noseknows/scopes.txt`:

```text
~/work/acme = acme
~/work/birch = birch
```

## Privacy

- Your data lives outside this repository, in `~/.noseknows`. No account, no server and no telemetry.
- Two commands send text to the AI provider you pick, and only with `--yes`: `label` and `brain learn`. If you set up an embedding server, notes and questions go to that address, so point it at your own computer.
- Common secret shapes (API keys, tokens, private keys) become `[REDACTED]` on the way in. That is a safety net, not a guarantee. Images and files are kept as they are.
- Scopes stop an agent from picking up the wrong client's notes. They are not a security wall on your own computer. To give someone else access, use a token per client on a server.
- Some AI providers forbid training other models on their output. Check their terms before you fine-tune.

## Documentation

The guides are in Thai for now; the commands in them read the same in any language. Translations are welcome.

[Agents](docs/agents.md) · [Notes](docs/brain.md) · [Conversations](docs/conversations.md) · [VPS](docs/vps.md) · [Corpus tools](docs/corpus.md)

## Contributing

Issues and pull requests are welcome in English or Thai. Start with [CONTRIBUTING.md](CONTRIBUTING.md). For a security problem, see [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE), by [BoomBigNose](https://github.com/Boom-Vitt)
