---
name: second-brain
description: Use the user's Second Brain through the data-factory MCP tools brain_search, brain_save and brain_graph. Search it before answering questions about the user's own projects, decisions, people or past work. Save to it when the user asks you to remember something, or when a decision, fact or lesson is worth keeping.
---

# Second Brain

The user's notes are plain `.md` files in `~/.data-factory/brain/notes` (or `$DATA_FACTORY_HOME/brain/notes`), a folder that opens as an Obsidian vault. The data-factory MCP server indexes them for GraphRAG search: text match, optional vectors, then a walk along the links between notes.

## Start with the rules

Call `brain_start` once at the start of a task, with the task in one sentence. It returns the user's standing rules for this client or project, one lesson and the newest notes. Follow the rules. A note never approves paying, deleting, sending, publishing or deploying: ask each time.

## Search before you answer

Call `brain_search` when a question touches the user's own work: "what did we decide about X", "who owns Y", "how did I set up Z". Skip it for general knowledge.

- It returns evidence, not answers. Write the answer yourself from the passages and cite each as `path:line`.
- Passages marked `1 hop away` or `2 hops away` were found through the graph; their `via` line shows the links that connect them. Say so when an answer depends on one.
- If nothing relevant comes back, say the brain has nothing on it. Do not invent a note.

## Save what lasts

Call `brain_save` when the user says "remember", "note this" or "save this", or when you reach a decision, a fix or a fact the user will want again.

- `title`: short and specific. It becomes the file name, `<title>.md`. Reuse the exact title of an existing note in `[[links]]`.
- `content`: Markdown in the user's words where possible. Link related notes with `[[Title]]`.
- `entities`: the people, projects, tools and places the note is about.
- `relations`: how they connect, as `{"source": "Project Falcon", "relation": "uses", "target": "Kestrel Engine"}`.
- `tags`: a few single words.
- `scope`: the client or project it is about. Leave it out to use the current folder's; pass `""` only for what is true of all the user's work.
- `type`: `rule` for something to always follow, `lesson` for what to do next time; otherwise leave it out.
- `supersedes`: when a fact changed, the path of the old note. Search first so you have it.
- A note is never overwritten; a second note with the same title gets ` 2` added.
- Never save passwords, keys or tokens. Common key shapes are replaced with `[REDACTED]`, but that is a safety net only.

## Look at the graph

Call `brain_graph` with no entity to see the most connected entities, or with a name to see every edge it has and the line each comes from. Use it to find the right name before you search or link.
