"""Read Claude Code and Codex session transcripts from disk.

Only what people typed and what the assistant said back is kept. Tool calls,
tool output, injected system text, subagent threads and Codex's automatic
review threads are skipped: they are noise for memory, and tool output is
untrusted content that must never become a remembered instruction.
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

APP_CLAUDE = "claude-code"
APP_CODEX = "codex"

_INJECTED_BLOCKS = re.compile(
    r"<(?P<tag>system-reminder|ide_selection|ide_opened_file|ide_diagnostics|command-message|command-name|"
    r"command-args|command-contents|local-command-stdout|local-command-stderr|local-command-caveat|"
    r"task-notification|user-prompt-submit-hook|environment_context|user_instructions|turn_aborted|"
    r"artifact-view-context|bash-input|bash-stdout|bash-stderr)\b[^>]*>.*?</(?P=tag)>",
    re.S,
)
_WRAPPER_TAGS = re.compile(r"</?(?:pasted_content|ide_selection)[^>]*>")
_SKIP_PREFIXES = (
    "[Request interrupted",
    "Caveat: The messages below",
    "This session is being continued from a previous conversation",
    "<command-",
    "# AGENTS.md instructions",
)
MAX_TURN_CHARS = 6000


@dataclass
class Turn:
    role: str            # "user" | "assistant"
    text: str
    at: str | None
    ref: str             # stable id inside the session (line uuid or index)


@dataclass
class Session:
    app: str
    session_id: str
    path: str
    cwd: str | None = None
    title: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    turns: list[Turn] = field(default_factory=list)
    raw_chars: int = 0   # everything an agent would have to re-read: messages, tool calls, tool output
    file_size: int = 0
    file_mtime: float = 0.0

    @property
    def user_turns(self) -> list[Turn]:
        return [turn for turn in self.turns if turn.role == "user"]

    @property
    def assistant_turns(self) -> list[Turn]:
        return [turn for turn in self.turns if turn.role == "assistant"]

    @property
    def raw_tokens(self) -> int:
        """Tokens of the conversation itself (what was typed and answered), the
        honest baseline for "re-read the history instead of using memory"."""

        chars = sum(len(turn.text) for turn in self.turns)
        return (chars + 3) // 4 if chars else 0

    @property
    def transcript_tokens(self) -> int:
        """Everything in the transcript, tool calls and output included."""

        return (self.raw_chars + 3) // 4 if self.raw_chars else 0

    def display_title(self) -> str:
        if self.title:
            return self.title
        for turn in self.user_turns:
            line = turn.text.strip().splitlines()[0] if turn.text.strip() else ""
            if line:
                return line[:90]
        return self.session_id


def clean_text(text: str) -> str:
    text = _INJECTED_BLOCKS.sub("", text or "")
    text = _WRAPPER_TAGS.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if any(text.startswith(prefix) for prefix in _SKIP_PREFIXES):
        return ""
    return text[:MAX_TURN_CHARS]


def _blocks_text(content: object, *, kinds: tuple[str, ...]) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") in kinds:
            value = block.get("text")
            if isinstance(value, str):
                parts.append(value)
    return "\n".join(parts)


def _raw_chars(content: object) -> int:
    """Characters of everything in a message, tool calls and results included."""

    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for block in content:
            if not isinstance(block, dict):
                continue
            for key in ("text", "content", "input", "thinking"):
                value = block.get(key)
                if isinstance(value, str):
                    total += len(value)
                elif value is not None:
                    total += len(json.dumps(value, ensure_ascii=False))
        return total
    return 0


# ---------------------------------------------------------------------------
# Claude Code: ~/.claude/projects/<encoded cwd>/<session id>.jsonl
# ---------------------------------------------------------------------------


def claude_root() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(base) if base else Path.home() / ".claude") / "projects"


def discover_claude(root: Path | None = None) -> list[Path]:
    root = root or claude_root()
    if not root.is_dir():
        return []
    # Top-level transcripts only: <session>/subagents/*.jsonl are sidechains.
    return sorted(Path(path) for path in glob.glob(str(root / "*" / "*.jsonl")))


def parse_claude(path: str | Path) -> Session:
    path = Path(path)
    stat = path.stat()
    session = Session(app=APP_CLAUDE, session_id=path.stem, path=str(path), file_size=stat.st_size, file_mtime=stat.st_mtime)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            kind = record.get("type")
            if kind == "ai-title" and record.get("aiTitle"):
                session.title = str(record["aiTitle"])[:120]
                continue
            if kind not in ("user", "assistant") or record.get("isSidechain"):
                continue
            message = record.get("message") or {}
            content = message.get("content")
            session.raw_chars += _raw_chars(content)
            at = record.get("timestamp")
            if at:
                session.started_at = session.started_at or at
                session.ended_at = at
            if record.get("cwd") and not session.cwd:
                session.cwd = record["cwd"]
            if record.get("sessionId"):
                session.session_id = record["sessionId"]
            ref = record.get("uuid") or f"line-{index}"
            if kind == "user":
                if record.get("isMeta") or record.get("isCompactSummary"):
                    continue
                text = clean_text(_blocks_text(content, kinds=("text",)))
                if text:
                    session.turns.append(Turn("user", text, at, ref))
            else:
                text = clean_text(_blocks_text(content, kinds=("text",)))
                if text:
                    session.turns.append(Turn("assistant", text, at, ref))
    return session


# ---------------------------------------------------------------------------
# Codex: ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl
# ---------------------------------------------------------------------------


def codex_root() -> Path:
    base = os.environ.get("CODEX_HOME")
    return (Path(base) if base else Path.home() / ".codex") / "sessions"


def discover_codex(root: Path | None = None) -> list[Path]:
    root = root or codex_root()
    if not root.is_dir():
        return []
    return sorted(Path(path) for path in glob.glob(str(root / "**" / "*.jsonl"), recursive=True))


def codex_is_user_thread(meta: dict) -> bool:
    source = meta.get("source")
    if isinstance(source, dict):      # {"subagent": …}: guardian reviews and spawned helpers
        return False
    thread_source = meta.get("thread_source")
    return thread_source in (None, "user")


def parse_codex(path: str | Path) -> Session | None:
    """``None`` for Codex threads that a person did not start."""

    path = Path(path)
    stat = path.stat()
    session: Session | None = None
    fallback: list[Turn] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            kind = record.get("type")
            payload = record.get("payload") or {}
            if kind == "session_meta":
                if session is not None:      # later metadata lines (resume, fork) keep the first thread's identity
                    continue
                if not codex_is_user_thread(payload):
                    return None
                session = Session(
                    app=APP_CODEX,
                    session_id=str(payload.get("id") or path.stem),
                    path=str(path),
                    cwd=payload.get("cwd"),
                    started_at=payload.get("timestamp") or record.get("timestamp"),
                    file_size=stat.st_size,
                    file_mtime=stat.st_mtime,
                )
                continue
            if session is None:
                continue
            at = record.get("timestamp")
            if kind == "response_item" and payload.get("type") in ("message", "function_call", "function_call_output",
                                                                  "custom_tool_call", "custom_tool_call_output"):
                session.raw_chars += _raw_chars(payload.get("content")) + len(str(payload.get("output") or "")) + len(
                    str(payload.get("arguments") or payload.get("input") or ""))
            if kind == "turn_context" and payload.get("cwd") and not session.cwd:
                session.cwd = payload["cwd"]
            if kind == "response_item" and payload.get("type") == "message" and payload.get("role") in ("user", "assistant"):
                # Older rollouts carry the conversation only as response items.
                role = payload["role"]
                text = clean_text(_blocks_text(payload.get("content"), kinds=("input_text", "output_text", "text")))
                if text:
                    fallback.append(Turn(role, text, at, f"line-{index}"))
                continue
            if kind != "event_msg":
                continue
            event = payload.get("type")
            if event not in ("user_message", "agent_message"):
                continue
            text = clean_text(str(payload.get("message") or ""))
            if not text:
                continue
            if at:
                session.ended_at = at
            session.turns.append(Turn("user" if event == "user_message" else "assistant", text, at, f"line-{index}"))
    if session is not None and not session.turns and fallback:
        session.turns = fallback
        session.ended_at = fallback[-1].at or session.ended_at
    return session


def iter_sessions(app: str = "all", *, claude_dir: Path | None = None, codex_dir: Path | None = None) -> Iterator[Path]:
    if app in ("all", "claude", APP_CLAUDE):
        yield from discover_claude(claude_dir)
    if app in ("all", "codex", APP_CODEX):
        yield from discover_codex(codex_dir)


def parse_any(path: str | Path) -> Session | None:
    path = Path(path)
    if "rollout-" in path.name or (path.parent.name.isdigit() and len(path.parent.name) == 2):
        return parse_codex(path)
    return parse_claude(path)
