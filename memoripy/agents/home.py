"""Where agent memory lives, its settings, and how projects are named.

Everything is local: ``$MEMORIPY_HOME`` (default ``~/.memoripy``) holds the
memory store, a small bookkeeping database for imported sessions, and
``config.json``.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import sqlite3
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "owner": None,              # store owner id; defaults to the OS user name
    "provider": "auto",         # auto | claude | codex | none
    "model": None,              # provider model override, e.g. "haiku" or "gpt-6-luna"
    "assistant_label": "Assistant",
    "context_tokens": 900,      # size of the pack handed to an agent at session start
    "profile": "agents",        # agents | aeo (a brand's memory inside KNWN, memoripy/aeo)
}

INTERNAL_ENV = "MEMORIPY_INTERNAL"   # set on our own model calls so our hooks skip them


def memoripy_home() -> Path:
    return Path(os.environ.get("MEMORIPY_HOME") or (Path.home() / ".memoripy")).expanduser()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", value.strip().lower()).strip("-.")
    return slug[:64] or "project"


def load_config(home: Path | None = None) -> dict[str, Any]:
    home = home or memoripy_home()
    config = dict(DEFAULT_CONFIG)
    path = home / "config.json"
    if path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                config.update({key: value for key, value in stored.items() if key in DEFAULT_CONFIG})
        except (OSError, json.JSONDecodeError):
            pass
    if not config.get("owner"):
        config["owner"] = _slug(getpass.getuser() or "owner")
    return config


def save_config(config: dict[str, Any], home: Path | None = None) -> None:
    home = home or memoripy_home()
    home.mkdir(parents=True, exist_ok=True)
    payload = {key: config.get(key) for key in DEFAULT_CONFIG}
    tmp = home / "config.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(home / "config.json")


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------

_PROJECT_CACHE: dict[str, tuple[str, str, str] | None] = {}
_PROJECT_LOCK = threading.Lock()
_WORKTREE = re.compile(r"^(?P<base>.+?)-worktrees/[^/]+(?:/.*)?$")


def _git_root(path: str) -> str | None:
    if not Path(path).is_dir():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", path, "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    common = Path(result.stdout.strip())
    # The common dir of a worktree is the main repository's .git directory,
    # so every worktree of a repository is one project.
    return str(common.parent if common.name == ".git" else common)


_TEMP_ROOTS = ("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/")
_SCRATCH = re.compile(r"^(?P<root>.+/Claude/scratch-workspaces)/")


def is_temporary_path(cwd: str | None) -> bool:
    """Sessions run inside temp folders are scripted or test runs, not project work."""

    if not cwd:
        return False
    path = os.path.normpath(cwd) + "/"
    roots = list(_TEMP_ROOTS)
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        roots.append(os.path.normpath(tmpdir) + "/")
    return any(path.startswith(root) for root in roots)


def project_for_path(cwd: str | None) -> tuple[str, str, str] | None:
    """``(project_id, name, root_path)`` for a working directory.

    Git worktrees map to their main repository, and so do the
    ``<repo>-worktrees/<name>`` folders some tools create. The Claude app's
    throwaway scratch workspaces share one project.
    """

    if not cwd:
        return None
    cwd = os.path.normpath(cwd)
    scratch = _SCRATCH.match(cwd + "/")
    if scratch:
        return ("scratch", "Scratch workspaces", scratch.group("root"))
    with _PROJECT_LOCK:
        if cwd in _PROJECT_CACHE:
            return _PROJECT_CACHE[cwd]
    root = _git_root(cwd)
    if root is None:
        match = _WORKTREE.match(cwd)
        root = match.group("base") if match else cwd
    else:
        match = _WORKTREE.match(root)
        if match:
            root = match.group("base")
    name = Path(root).name or root
    result = (_slug(name), name, root)
    with _PROJECT_LOCK:
        _PROJECT_CACHE[cwd] = result
    return result


# ---------------------------------------------------------------------------
# Bookkeeping database (imported sessions, served packs)
# ---------------------------------------------------------------------------

_SCHEMA = """
create table if not exists sessions (
  app text not null,
  session_id text not null,
  path text,
  project_id text,
  project_name text,
  project_path text,
  title text,
  started_at text,
  ended_at text,
  user_turns integer default 0,
  assistant_turns integer default 0,
  raw_tokens integer default 0,
  file_size integer default 0,
  file_mtime real default 0,
  turns_ingested integer default 0,
  ingested_at text,
  memories_added integer default 0,
  provider text,
  provider_tokens integer,
  status text default 'pending',
  error text,
  primary key (app, session_id)
);
create table if not exists projects (
  project_id text primary key,
  name text,
  path text,
  first_seen text,
  last_seen text
);
create table if not exists packs (
  id integer primary key autoincrement,
  at text not null,
  project_id text,
  app text,
  tokens integer not null,
  baseline_tokens integer not null,
  items integer not null
);
create table if not exists memory_summary (
  memory_id text primary key,
  summary text not null,
  quote text
);
create table if not exists quote_summary (
  quote_key text primary key,
  summary text not null
);
create table if not exists proposals (
  id text primary key,
  statement text not null,
  cwd text,
  app text,
  at text not null,
  state text not null default 'open'
);
create table if not exists dismissed (
  item_id text primary key,
  at text not null
);
create table if not exists memory_origin (
  memory_id text primary key,
  app text,
  session_id text,
  project_id text,
  first_seen text
);
"""


def bookkeeping(home: Path | None = None) -> sqlite3.Connection:
    home = home or memoripy_home()
    home.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(home / "agents.db", timeout=10, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("pragma journal_mode=wal")
    connection.executescript(_SCHEMA)
    return connection


def estimate_tokens(text: str) -> int:
    """Rough token count (about four characters per token for English and code)."""

    return max(1, (len(text) + 3) // 4) if text else 0
