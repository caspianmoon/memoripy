# Memory for Claude Code and Codex

Claude Code and Codex start every session from zero. Memoripy gives them one
shared, local memory: it reads your past sessions, keeps what should still
hold (rules, decisions, facts, preferences), tracks how those change, and
hands the agent a short brief instead of making it re-read old work.

```bash
pip install "memoripy[mcp]"
memoripy setup claude        # MCP server + session hooks for Claude Code
memoripy setup codex         # MCP server + AGENTS.md instructions for Codex
memoripy ingest --since 30   # read the last 30 days of sessions
memoripy ui                  # open the memory map
```

## No API key

Memory extraction runs through the agents you already sign in to:

| Provider | How it is called | Sign-in |
|---|---|---|
| Claude Code | `claude -p --tools "" --strict-mcp-config --no-session-persistence` | your Claude Code sign-in |
| Codex | `codex exec --ephemeral --sandbox read-only --ignore-user-config` | `codex login` with ChatGPT |
| none | rule-based parser only | nothing |

`auto` (the default) uses Claude Code when it is installed, then Codex. Pick one
with `memoripy config --provider codex` or per run with `--provider`. If
`codex` is not on your PATH, Memoripy finds the copy bundled with the ChatGPT
app or the VS Code extension; set `MEMORIPY_CODEX_BIN` or `MEMORIPY_CLAUDE_BIN`
to point elsewhere. Model calls run with no tools and no saved session, so they
never show up in the transcripts Memoripy reads.

## What gets remembered

* Only what **you** typed becomes evidence. Tool output, injected system text,
  subagent threads and Codex's automatic review threads are skipped. The
  assistant's replies are shown to the model as context, never stored.
* One model call reads a whole session (or a large chunk) and proposes
  memories, each with the exact words from your message that state it. The
  engine checks every quote, reads a rule's direction ("never", "must") from
  your words, and admits it through the same policy as any other memory.
* A memory whose wording was only partly supported by your quote is held as
  **pending** until you confirm it in the UI's Review screen.
* Each memory belongs to its project (the git repository; worktrees count as
  the same project) or to you personally, as the model judges.
* A newer value replaces the older one: "we moved the database to Neon"
  closes "we use Postgres on Railway". The old version stays in the memory's
  history with the date it stopped being true.
* Sessions are read once; a resumed session only adds its new turns.

## What the agent receives

| When | Claude Code | Codex |
|---|---|---|
| Session start | the project brief, through the `SessionStart` hook | `memoripy_brief`, as told in `~/.codex/AGENTS.md` |
| Each prompt | matching memories, through the `UserPromptSubmit` hook | `memoripy_recall` when needed |
| On demand | MCP tools `memoripy_brief`, `memoripy_recall`, `memoripy_remember`, `memoripy_explain` | same tools |
| After a session | `SessionEnd` reads it in the background | read in the background when the MCP server starts |

The brief is capped (`memoripy config --context-tokens 900`) and ordered rules
first, then decisions, procedures, facts and preferences. `memoripy brief`
prints exactly what an agent gets, with its token count next to the size of the
raw conversations it replaces.

## The memory map

`memoripy ui` serves a local app on `127.0.0.1:8777`: the memory map (projects
and memories by kind, with history), recall with the reasons each memory was
found, your sessions, and the review inbox. The API needs the per-run token
from the printed URL, only answers loopback host names, and refuses
state-changing calls from other origins. See `docs/agents-ui-api.md`.

## Files

Everything lives in `$MEMORIPY_HOME` (default `~/.memoripy`): `store/` is the
memory store (SQLite, WAL, FTS5), `agents.db` tracks imported sessions, and
`config.json` holds the provider settings. `memoripy setup … --remove` takes the
hooks, MCP entries and AGENTS.md block out again; every edited file is backed
up first (`*.memoripy-backup-<time>`).

## Commands

| Command | What it does |
|---|---|
| `memoripy ingest [--source claude|codex|all] [--since DAYS] [--no-model]` | read sessions into memory |
| `memoripy brief [--cwd DIR]` | print the project brief |
| `memoripy recall "question" [--cwd DIR]` | search memory |
| `memoripy remember "your words"` | remember something now |
| `memoripy ui` | open the memory map |
| `memoripy setup claude|codex|all [--remove] [--dry-run]` | connect the agents |
| `memoripy doctor` | check the store, sign-ins and connections |
| `memoripy config [--provider …] [--model …]` | settings |

## Limits

* The SQLite bundled with some Python builds predates the 3.51.3 WAL-reset fix.
  The agent profile accepts it (one local writer) and `memoripy doctor` says so.
* Extraction quality depends on the model. Haiku is the Claude default; pass
  `--model sonnet` for more careful reading at a higher cost.
* Pasted documents are read as your words. The prompt tells the model not to
  turn specs inside them into rules, but review what it keeps.
