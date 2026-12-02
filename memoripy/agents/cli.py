"""Command-line entry points for agent memory."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

AGENT_COMMANDS = ("ingest", "brief", "recall", "remember", "ui", "setup", "hook", "agent-mcp", "doctor", "config")


def add_agent_commands(subparsers: Any) -> None:
    ingest = subparsers.add_parser("ingest", help="Read Claude Code and Codex sessions into memory.")
    ingest.add_argument("--source", choices=("all", "claude", "codex"), default="all")
    ingest.add_argument("--since", type=float, help="Only sessions changed in the last N days.")
    ingest.add_argument("--path", action="append", help="Read only this transcript (repeatable).")
    ingest.add_argument("--limit", type=int, help="Read at most N sessions (the most recent).")
    ingest.add_argument("--no-model", action="store_true", help="Use the rule-based parser only, no model calls.")
    ingest.add_argument("--provider", choices=("auto", "claude", "codex"), help="Model behind extraction.")
    ingest.add_argument("--model", help="Model name for the provider, e.g. haiku.")
    ingest.add_argument("--parallel", type=int, default=4, help="Sessions sent to the model at once.")
    ingest.add_argument("--quiet", action="store_true")
    ingest.add_argument("--json", action="store_true")

    brief = subparsers.add_parser("brief", help="Print the memory an agent gets at session start.")
    brief.add_argument("--cwd", default=None)
    brief.add_argument("--tokens", type=int, default=None)

    recall = subparsers.add_parser("recall", help="Search memory.")
    recall.add_argument("query")
    recall.add_argument("--cwd", default=None)
    recall.add_argument("--json", action="store_true")

    remember = subparsers.add_parser("remember", help="Remember something, in your own words.")
    remember.add_argument("text")
    remember.add_argument("--cwd", default=None)

    ui = subparsers.add_parser("ui", help="Open the memory map in your browser.")
    ui.add_argument("--port", type=int, default=8777)
    ui.add_argument("--no-open", action="store_true")

    setup = subparsers.add_parser("setup", help="Connect Memoripy to Claude Code or Codex.")
    setup.add_argument("target", choices=("claude", "codex", "all"))
    setup.add_argument("--remove", action="store_true")
    setup.add_argument("--dry-run", action="store_true")

    hook = subparsers.add_parser("hook", help=argparse.SUPPRESS)
    hook.add_argument("event", choices=("session-start", "prompt", "session-end"))

    subparsers.add_parser("agent-mcp", help="Run the MCP server for Claude Code and Codex (stdio).")
    subparsers.add_parser("doctor", help="Check the store, models and integrations.")

    config = subparsers.add_parser("config", help="Show or change agent-memory settings.")
    config.add_argument("--provider", choices=("auto", "claude", "codex", "none"))
    config.add_argument("--model")
    config.add_argument("--owner")
    config.add_argument("--context-tokens", type=int)


def run_agent_command(args: argparse.Namespace) -> int:
    command = args.command
    if command == "ingest":
        return _ingest(args)
    if command == "brief":
        from .api import AgentMemory
        from .home import project_for_path

        project = project_for_path(args.cwd or os.getcwd())
        pack = AgentMemory().project_brief(project[0] if project else None, max_tokens=args.tokens, log=False)
        print(pack["markdown"])
        print(f"({pack['tokens']} tokens, {pack['items']} memories; raw transcripts: {pack['baseline_tokens']} tokens)",
              file=sys.stderr)
        return 0
    if command == "recall":
        from .api import AgentMemory
        from .home import project_for_path

        project = project_for_path(args.cwd or os.getcwd())
        result = AgentMemory().recall(args.query, project=project[0] if project else None)
        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            print(result["pack"]["markdown"])
            for item in result["items"]:
                print(f"  · {item['why']}")
        return 0
    if command == "remember":
        from .api import AgentMemory

        result = AgentMemory().remember(args.text, cwd=args.cwd or os.getcwd(), app="manual")
        if not result.get("ok"):
            print(result.get("error"), file=sys.stderr)
            return 1
        for card in result["memories"]:
            print(f"remembered: {card['statement']} [{card['kind']}, {card['status']}]")
        if not result["memories"]:
            print("Nothing durable found in that; it was kept as evidence.")
        return 0
    if command == "ui":
        from .server import serve_ui

        serve_ui(port=args.port, open_browser=not args.no_open)
        return 0
    if command == "setup":
        from .setup import setup_claude, setup_codex

        targets = ("claude", "codex") if args.target == "all" else (args.target,)
        for target in targets:
            steps = (setup_claude if target == "claude" else setup_codex)(remove=args.remove, dry_run=args.dry_run)
            print(f"{target}:")
            for step in steps:
                print(f"  - {step}")
        if not args.remove and not args.dry_run:
            print("Done. Start a new Claude Code or Codex session to use the memory. "
                  "Run `memoripy ingest --since 30` to read your recent sessions now.")
        return 0
    if command == "hook":
        from .setup import run_hook

        return run_hook(args.event)
    if command == "agent-mcp":
        from .mcp import run_agent_mcp
        from .setup import maybe_catch_up

        if not os.environ.get("MEMORIPY_INTERNAL"):
            maybe_catch_up()
        run_agent_mcp()
        return 0
    if command == "doctor":
        return _doctor()
    if command == "config":
        from .home import load_config, save_config

        config = load_config()
        changed = False
        for key, value in (("provider", args.provider), ("model", args.model), ("owner", args.owner),
                           ("context_tokens", args.context_tokens)):
            if value is not None:
                config[key] = value
                changed = True
        if changed:
            save_config(config)
        print(json.dumps(config, indent=2))
        return 0
    return 1


def _ingest(args: argparse.Namespace) -> int:
    from .ingest import ingest

    def progress(event: dict[str, Any]) -> None:
        if not args.quiet and event.get("log"):
            print(f"[{event.get('done', 0)}/{event.get('total', 0)}] {event['log']}", flush=True)

    summary = ingest(
        source=args.source, since_days=args.since, use_model=not args.no_model, provider=args.provider,
        model=args.model, paths=args.path, limit=args.limit, parallel=args.parallel, progress=progress,
    )
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2))
    elif not args.quiet:
        print(f"{summary.memories_added} new memories from {summary.sessions_read} session(s) in {summary.seconds}s"
              + (f" · {summary.provider} used {summary.provider_tokens} tokens" if summary.provider else ""))
        for error in summary.errors[:5]:
            print(f"  ! {error}")
    return 0


def _doctor() -> int:
    from .home import memoripy_home
    from .llm import ClaudeCodeModel, CodexModel
    from .setup import integration_status
    from .store import open_memory

    home = memoripy_home()
    print(f"home: {home}")
    try:
        memory = open_memory(home)
        health = memory.health()
        memory.close()
        sqlite = health.get("sqlite") or {}
        print(f"store: ok (SQLite {sqlite.get('version', '?')}; problems: {', '.join(sqlite.get('problems') or []) or 'none'})")
    except Exception as exc:  # noqa: BLE001
        print(f"store: FAILED ({exc})")
    for model in (ClaudeCodeModel(), CodexModel()):
        status = model.status()
        print(f"{status['name']}: {'signed in' if status['signed_in'] else 'not ready'} · {status['detail']}")
    status = integration_status()
    print(f"Claude Code connected: {'yes' if status['claude_code'] else 'no (memoripy setup claude)'}")
    print(f"Codex connected: {'yes' if status['codex'] else 'no (memoripy setup codex)'}")
    return 0
