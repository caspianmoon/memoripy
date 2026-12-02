"""Connect Memoripy to Claude Code and Codex, and the Claude Code hooks.

``memoripy setup claude`` registers the MCP server at user scope and adds
three hooks to Claude Code's user settings:

* SessionStart: hands Claude the project's standing memory (rules, decisions,
  facts, preferences) before the first prompt;
* UserPromptSubmit: adds memories that match the prompt, when there are any;
* SessionEnd: reads the finished session into memory in the background.

``memoripy setup codex`` adds the MCP server to ``~/.codex/config.toml`` and a
short block to ``~/.codex/AGENTS.md`` so Codex asks Memoripy at the start of a
task. Codex sessions are read in the background whenever the MCP server
starts. Every file is backed up before it is changed, and ``--remove`` takes
everything out again.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .home import INTERNAL_ENV, memoripy_home, project_for_path
from .llm import find_claude

MARK_START = "# >>> memoripy (managed by `memoripy setup codex`)"
MARK_END = "# <<< memoripy"
AGENTS_START = "<!-- memoripy:start -->"
AGENTS_END = "<!-- memoripy:end -->"
HOOK_MARK = "-m memoripy hook"


def _python() -> str:
    return sys.executable


def _home_env() -> dict[str, str]:
    value = os.environ.get("MEMORIPY_HOME")
    return {"MEMORIPY_HOME": str(Path(value).expanduser())} if value else {}


def claude_dir() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return Path(base) if base else Path.home() / ".claude"


def claude_user_config() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return Path(base) / ".claude.json" if base else Path.home() / ".claude.json"


def codex_dir() -> Path:
    base = os.environ.get("CODEX_HOME")
    return Path(base) if base else Path.home() / ".codex"


def _backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    target = path.with_name(f"{path.name}.memoripy-backup-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(path, target)
    return target


def _hook_command(event: str) -> str:
    prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in _home_env().items())
    command = f"{shlex.quote(_python())} -m memoripy hook {event}"
    return f"{prefix} {command}".strip()


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def integration_status() -> dict[str, bool]:
    claude = False
    try:
        config = json.loads(claude_user_config().read_text(encoding="utf-8"))
        claude = "memoripy" in (config.get("mcpServers") or {})
    except (OSError, json.JSONDecodeError):
        claude = False
    if not claude:
        try:
            settings = (claude_dir() / "settings.json").read_text(encoding="utf-8")
            claude = HOOK_MARK in settings
        except OSError:
            pass
    codex = False
    try:
        codex = MARK_START in (codex_dir() / "config.toml").read_text(encoding="utf-8")
    except OSError:
        codex = False
    return {"claude_code": claude, "codex": codex}


# ---------------------------------------------------------------------------
# Claude Code
# ---------------------------------------------------------------------------


def _without_memoripy_hooks(hooks: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for event, groups in (hooks or {}).items():
        kept_groups = []
        for group in groups or []:
            entries = [entry for entry in group.get("hooks", []) if HOOK_MARK not in str(entry.get("command", ""))]
            if entries:
                kept_groups.append({**group, "hooks": entries})
        if kept_groups:
            cleaned[event] = kept_groups
    return cleaned


def setup_claude(*, remove: bool = False, dry_run: bool = False) -> list[str]:
    steps: list[str] = []
    settings_path = claude_dir() / "settings.json"
    settings: dict[str, Any] = {}
    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding="utf-8") or "{}")
    hooks = _without_memoripy_hooks(settings.get("hooks") or {})
    if not remove:
        for event, name, timeout in (("SessionStart", "session-start", 15), ("UserPromptSubmit", "prompt", 10),
                                     ("SessionEnd", "session-end", 10)):
            hooks.setdefault(event, []).append({"hooks": [{"type": "command", "command": _hook_command(name), "timeout": timeout}]})
    new_settings = {**settings, "hooks": hooks} if hooks else {key: value for key, value in settings.items() if key != "hooks"}
    steps.append(f"{'remove' if remove else 'add'} Memoripy hooks in {settings_path}")
    if not dry_run:
        backup = _backup(settings_path)
        if backup:
            steps.append(f"backed up the old settings to {backup}")
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(new_settings, indent=2) + "\n", encoding="utf-8")

    claude = find_claude()
    if claude is None:
        steps.append("Claude Code was not found: add the MCP server later with `memoripy setup claude`")
        return steps
    if remove:
        command = [claude, "mcp", "remove", "--scope", "user", "memoripy"]
    else:
        command = [claude, "mcp", "add", "--scope", "user"]
        for key, value in _home_env().items():
            command += ["-e", f"{key}={value}"]
        command += ["memoripy", "--", _python(), "-m", "memoripy", "agent-mcp"]
    steps.append("run " + " ".join(shlex.quote(part) for part in command))
    if not dry_run:
        env = dict(os.environ)
        env[INTERNAL_ENV] = "1"
        if not remove:
            subprocess.run([claude, "mcp", "remove", "--scope", "user", "memoripy"], capture_output=True, text=True, env=env)
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        if result.returncode != 0 and not remove:
            steps.append(f"claude mcp add failed: {(result.stderr or result.stdout).strip()[:300]}")
    return steps


# ---------------------------------------------------------------------------
# Codex
# ---------------------------------------------------------------------------


def _toml_string(value: str) -> str:
    return json.dumps(value)


def _codex_block() -> str:
    lines = [MARK_START, "[mcp_servers.memoripy]", f"command = {_toml_string(_python())}",
             'args = ["-m", "memoripy", "agent-mcp"]', "startup_timeout_sec = 20"]
    env = _home_env()
    if env:
        lines.append("[mcp_servers.memoripy.env]")
        lines += [f"{key} = {_toml_string(value)}" for key, value in env.items()]
    lines.append(MARK_END)
    return "\n".join(lines) + "\n"


AGENTS_BLOCK = f"""{AGENTS_START}
## Memory (Memoripy)
You have long-term memory across Claude Code and Codex sessions through the `memoripy` MCP server.
- At the start of a task, call `memoripy_brief` with the working directory and follow the rules it returns.
- Before asking me to repeat a decision, rule, preference or fact, call `memoripy_recall`.
- When I state something that should hold in future sessions, you may call `memoripy_remember` with my exact words (it waits for my approval).
{AGENTS_END}
"""


def _strip_block(text: str, start: str, end: str) -> str:
    while start in text and end in text:
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        text = head.rstrip("\n") + ("\n" if head.strip() else "") + tail.lstrip("\n")
    return text


def setup_codex(*, remove: bool = False, dry_run: bool = False) -> list[str]:
    steps: list[str] = []
    base = codex_dir()
    config_path = base / "config.toml"
    agents_path = base / "AGENTS.md"
    config = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    agents = agents_path.read_text(encoding="utf-8") if agents_path.exists() else ""
    if "[mcp_servers.memoripy]" in _strip_block(config, MARK_START, MARK_END):
        steps.append(f"{config_path} already defines [mcp_servers.memoripy] outside Memoripy's block; left as is")
        new_config = config
    else:
        new_config = _strip_block(config, MARK_START, MARK_END)
        if not remove:
            new_config = new_config.rstrip("\n") + ("\n\n" if new_config.strip() else "") + _codex_block()
    new_agents = _strip_block(agents, AGENTS_START, AGENTS_END)
    if not remove:
        new_agents = new_agents.rstrip("\n") + ("\n\n" if new_agents.strip() else "") + AGENTS_BLOCK
    steps.append(f"{'remove' if remove else 'add'} the memoripy MCP server in {config_path}")
    steps.append(f"{'remove' if remove else 'add'} the memory instructions in {agents_path}")
    if not dry_run:
        base.mkdir(parents=True, exist_ok=True)
        for path, text in ((config_path, new_config), (agents_path, new_agents)):
            backup = _backup(path)
            if backup:
                steps.append(f"backed up {path.name} to {backup}")
            path.write_text(text, encoding="utf-8")
    return steps


# ---------------------------------------------------------------------------
# Claude Code hooks
# ---------------------------------------------------------------------------


def _read_hook_input() -> dict[str, Any]:
    try:
        data = sys.stdin.read()
        return json.loads(data) if data.strip() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _emit(event: str, context: str) -> None:
    if context.strip():
        print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": context}}))


def spawn_background_ingest(paths: list[str] | None = None, *, since_days: float | None = None) -> None:
    """Read sessions into memory in a detached process, logging to $MEMORIPY_HOME/logs."""

    home = memoripy_home()
    logs = home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    command = [_python(), "-m", "memoripy", "ingest", "--quiet"]
    for path in paths or []:
        command += ["--path", path]
    if since_days is not None:
        command += ["--since", str(since_days)]
    env = dict(os.environ)
    env[INTERNAL_ENV] = "1"
    with open(logs / "ingest.log", "a", encoding="utf-8") as log:
        subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=env, start_new_session=True)


def maybe_catch_up(min_interval_seconds: int = 1800) -> bool:
    """Start a background read of recent sessions unless one ran lately."""

    stamp = memoripy_home() / "last-catch-up"
    try:
        if stamp.exists() and time.time() - stamp.stat().st_mtime < min_interval_seconds:
            return False
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(str(time.time()), encoding="utf-8")
    except OSError:
        return False
    spawn_background_ingest(since_days=7)
    return True


_STOP = frozenset("""about above after again against also because been before being below between both could does doing
down during each from further have having here into just more most must need only other over same should some such than that
their them then there these they this those through under until very want were what when where which while will with would
your yours please make sure thing things like into okay yeah also really still""".split())


def _content_words(text: str) -> set[str]:
    import re

    return {word for word in re.findall(r"[a-z0-9][a-z0-9_.-]{3,}", text.lower()) if word not in _STOP}


def run_hook(event: str) -> int:
    if os.environ.get(INTERNAL_ENV):
        return 0          # our own model calls must not recurse into memory
    payload = _read_hook_input()
    cwd = payload.get("cwd") or os.getcwd()
    try:
        from .api import AgentMemory

        memory = AgentMemory()
        project = project_for_path(cwd)
        project_id = project[0] if project else None
        if event == "session-start":
            pack = memory.project_brief(project_id, app="claude-code")
            if pack["items"]:
                _emit("SessionStart", pack["markdown"])
            maybe_catch_up()
        elif event == "prompt":
            prompt = str(payload.get("prompt") or "")
            # Short typed requests only: long pasted documents and agent reports share words with everything.
            if 12 <= len(prompt.strip()) <= 2000:
                result = memory.recall(prompt, project=project_id, limit=5)
                words = _content_words(prompt)
                # Only memories that share at least two meaningful words with the prompt: a single shared
                # word ("plugin") is how unrelated memories sneak into every turn.
                def related(item: dict) -> bool:
                    shared = words & _content_words(item["statement"])
                    return len(shared) >= 2 and len(shared) / max(1, len(_content_words(item["statement"]))) >= 0.25

                strong = [item for item in result["items"] if item.get("tier") in (None, "applicable") and related(item)]
                if strong:
                    lines = ["Memoripy found memories that may matter for this request:"]
                    lines += [f"- {item['statement']}" + (f" (since {item['valid_from'][:10]})" if item.get("valid_from") else "")
                              for item in strong[:5]]
                    _emit("UserPromptSubmit", "\n".join(lines))
        elif event == "session-end":
            transcript = payload.get("transcript_path")
            if transcript and Path(transcript).exists():
                spawn_background_ingest([transcript])
    except Exception as exc:  # noqa: BLE001 - a memory problem must never block the agent
        print(f"memoripy hook {event}: {exc}", file=sys.stderr)
    return 0
