"""Turn Claude Code and Codex sessions into memory.

Each session is read once; when a transcript grows (a resumed session), only
the new turns are read. What the user typed is captured as the owner's own
words. The assistant's closing reply to each request is shown to the
extraction model as context only and never stored as evidence.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .extract import DistilledExtraction, distill_session, identity_for, text_key
from .home import bookkeeping, is_temporary_path, load_config, memoripy_home, project_for_path, utc_now
from .llm import choose_model
from .sessions import Session, Turn, iter_sessions, parse_any
from .store import open_memory, owner_authority, read_only

MAX_EVENTS = 60
Progress = Callable[[dict[str, Any]], None]


@dataclass
class IngestSummary:
    sessions_seen: int = 0
    sessions_read: int = 0
    sessions_skipped: int = 0
    sessions_failed: int = 0
    turns_captured: int = 0
    memories_added: int = 0
    provider: str | None = None
    provider_tokens: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def selected_turns(session: Session) -> list[Turn]:
    """Every user turn, plus the assistant's last reply before the next user turn."""

    output: list[Turn] = []
    pending: Turn | None = None
    for turn in session.turns:
        if turn.role == "user":
            if pending is not None:
                output.append(pending)
                pending = None
            output.append(turn)
        else:
            pending = turn
    if pending is not None:
        output.append(pending)
    return output


def _register_project(db, project: tuple[str, str, str] | None, at: str | None) -> None:
    if project is None:
        return
    project_id, name, path = project
    db.execute(
        """insert into projects(project_id, name, path, first_seen, last_seen) values(?,?,?,?,?)
           on conflict(project_id) do update set
             last_seen = max(coalesce(projects.last_seen, ''), coalesce(excluded.last_seen, '')),
             first_seen = min(coalesce(projects.first_seen, excluded.first_seen), coalesce(excluded.first_seen, projects.first_seen)),
             path = coalesce(projects.path, excluded.path)""",
        (project_id, name, path, at, at),
    )


def _changed_memories(home: Path, since: str) -> list[str]:
    connection = read_only(home)
    if connection is None:
        return []
    try:
        return [row[0] for row in connection.execute("select memory_id from memories where updated_at >= ?", (since,))]
    finally:
        connection.close()


def _max_memory_rowid(home: Path) -> int:
    connection = read_only(home)
    if connection is None:
        return 0
    try:
        row = connection.execute("select coalesce(max(rowid), 0) from memories").fetchone()
        return int(row[0])
    finally:
        connection.close()


def _new_memories(home: Path, after_rowid: int) -> list[str]:
    connection = read_only(home)
    if connection is None:
        return []
    try:
        return [row[0] for row in connection.execute("select memory_id from memories where rowid > ? order by rowid", (after_rowid,))]
    finally:
        connection.close()


def _save_summaries(db, home: Path, memory_ids: list[str], candidates: list[dict[str, Any]]) -> None:
    """Keep the model's standalone sentence for each new memory, for display."""

    if not memory_ids or not candidates:
        return
    connection = read_only(home)
    if connection is None:
        return
    try:
        marks = ",".join("?" for _ in memory_ids)
        rows = connection.execute(f"select memory_id, statement from memories where memory_id in ({marks})", memory_ids).fetchall()
    finally:
        connection.close()
    for row in rows:
        statement = " ".join((row["statement"] or "").split())
        for candidate in candidates:
            quote = " ".join(str(candidate.get("quote") or "").split())
            summary = str(candidate.get("summary") or "").strip()
            if summary and quote and (statement == quote or statement in quote or quote in statement):
                db.execute(
                    "insert or replace into memory_summary(memory_id, summary, quote) values(?,?,?)",
                    (row["memory_id"], summary[:400], quote[:600]),
                )
                # Versions are shown by their own statement, so earlier versions keep their sentence too.
                db.execute("insert or replace into quote_summary(quote_key, summary) values(?,?)",
                           (text_key(statement), summary[:400]))
                break


def _apply_scopes(memory: Any, authority: Any, home: Path, memory_ids: list[str], scopes: dict[str, str],
                  project_id: str | None) -> None:
    """Move a memory to the scope the model judged: this project only, or every project."""

    if not memory_ids or not scopes:
        return
    connection = read_only(home)
    if connection is None:
        return
    try:
        marks = ",".join("?" for _ in memory_ids)
        rows = connection.execute(
            f"select memory_id, statement, scope_kind, scope_ref from memories where memory_id in ({marks}) and status in ('active','pending')",
            memory_ids,
        ).fetchall()
    finally:
        connection.close()
    for row in rows:
        statement = " ".join((row["statement"] or "").split())
        wanted = next((scope for quote, scope in scopes.items() if statement and (statement in quote or quote in statement)), None)
        request = None
        if wanted == "personal" and row["scope_kind"] == "project":
            request = {"memory_id": row["memory_id"], "scope": "personal", "reason": "applies in every project"}
        elif wanted == "project" and row["scope_kind"] == "personal" and project_id:
            request = {"memory_id": row["memory_id"], "scope": "project", "project_ids": [project_id],
                       "reason": "applies to this project only"}
        if request is None:
            continue
        try:
            memory.update_applicability(authority, request)
        except Exception:  # noqa: BLE001 - scope is a refinement; the memory stays as captured
            continue


def ingest(
    *,
    home: Path | None = None,
    source: str = "all",
    since_days: float | None = None,
    use_model: bool = True,
    provider: str | None = None,
    model: str | None = None,
    paths: list[str] | None = None,
    limit: int | None = None,
    parallel: int = 4,
    progress: Progress | None = None,
    claude_dir: Path | None = None,
    codex_dir: Path | None = None,
) -> IngestSummary:
    home = home or memoripy_home()
    config = load_config(home)
    started = time.monotonic()
    summary = IngestSummary()
    llm = choose_model(provider or config.get("provider") or "auto", model or config.get("model")) if use_model else None
    if llm is not None and not llm.available():
        llm = None
    summary.provider = llm.name if llm else None
    extraction = DistilledExtraction(identity_for(llm)) if llm else None

    candidates = [Path(path) for path in paths] if paths else list(iter_sessions(source, claude_dir=claude_dir, codex_dir=codex_dir))
    if since_days is not None and not paths:
        cutoff = time.time() - since_days * 86400
        candidates = [path for path in candidates if path.stat().st_mtime >= cutoff]
    # Oldest first, so a later statement supersedes an earlier one in time order.
    candidates.sort(key=lambda path: path.stat().st_mtime)

    db = bookkeeping(home)
    todo: list[Path] = []
    for path in candidates:
        stat = path.stat()
        row = db.execute("select file_size, file_mtime, status from sessions where path = ?", (str(path),)).fetchone()
        if row and row["status"] in ("ingested", "skipped") and row["file_size"] == stat.st_size and abs(row["file_mtime"] - stat.st_mtime) < 1e-6:
            continue
        todo.append(path)
    if limit is not None:
        todo = todo[-limit:] if limit > 0 else []
    summary.sessions_seen = len(candidates)
    total = len(todo)

    def report(**event: Any) -> None:
        if progress:
            progress({"total": total, **event})

    report(done=0, current=None, log=f"{total} session(s) to read" + (f" with {llm.name}" if llm else " (no model)"))
    if not todo:
        db.close()
        summary.seconds = round(time.monotonic() - started, 2)
        return summary

    # 1. Parse every session (fast) and work out which turns are new.
    plans: list[dict[str, Any]] = []
    for path in todo:
        try:
            session = parse_any(path)
        except (OSError, UnicodeDecodeError) as exc:
            summary.sessions_failed += 1
            summary.errors.append(f"{path.name}: {exc}")
            continue
        if session is not None and is_temporary_path(session.cwd):
            session = None    # scripted or test runs in temp folders are not project work
        if session is None:
            stat = path.stat()
            db.execute(
                """insert into sessions(app, session_id, path, file_size, file_mtime, status, ingested_at)
                   values(?, ?, ?, ?, ?, 'skipped', ?)
                   on conflict(app, session_id) do update set file_size=excluded.file_size,
                   file_mtime=excluded.file_mtime, status='skipped'""",
                ("codex" if "rollout-" in path.name else "claude-code", path.stem, str(path), stat.st_size,
                 stat.st_mtime, utc_now()),
            )
            summary.sessions_skipped += 1
            continue
        previous = db.execute(
            "select turns_ingested, memories_added, provider_tokens from sessions where app = ? and session_id = ?",
            (session.app, session.session_id),
        ).fetchone()
        turns = selected_turns(session)
        already = int(previous["turns_ingested"]) if previous else 0
        plans.append({
            "path": path, "session": session, "project": project_for_path(session.cwd), "turns": turns,
            "new": turns[already:], "previous": previous,
        })
    db.commit()
    if summary.sessions_skipped:
        report(done=0, current=None, log=f"skipped {summary.sessions_skipped} session(s): Codex threads you did not start "
                                          "and scripted runs in temp folders")

    # 2. Ask the model about every session in parallel; capture stays in time order below.
    futures: dict[int, Future] = {}
    pool = ThreadPoolExecutor(max_workers=max(1, parallel)) if llm is not None else None
    if pool is not None:
        for index, plan in enumerate(plans):
            if any(turn.role == "user" for turn in plan["new"]):
                project = plan["project"]
                futures[index] = pool.submit(
                    distill_session, llm, plan["session"], plan["new"], project_name=project[1] if project else None
                )

    memory = open_memory(home, extraction=extraction)
    authority = owner_authority(home)
    try:
        for index, plan in enumerate(plans):
            session: Session = plan["session"]
            project = plan["project"]
            previous = plan["previous"]
            new_turns: list[Turn] = plan["new"]
            title = session.display_title()
            report(done=index, current=title, log=f"reading {session.app} · {title[:70]}")
            memories_before = int(previous["memories_added"] or 0) if previous else 0
            memories_added = memories_before
            provider_tokens = int(previous["provider_tokens"] or 0) if previous and previous["provider_tokens"] else 0
            error = None
            proposed: list[dict[str, Any]] = []
            scopes: dict[str, str] = {}
            if new_turns:
                if index in futures:
                    try:
                        distilled = futures.pop(index).result()
                    except Exception as exc:  # noqa: BLE001 - one session's failure must not stop the rest
                        distilled = None
                        error = f"model call failed: {exc}"
                    if distilled is not None:
                        extraction.add(distilled.candidates)
                        proposed = [item for items in distilled.candidates.values() for item in items]
                        scopes = distilled.scopes
                        provider_tokens += distilled.tokens
                        summary.provider_tokens += distilled.tokens
                        if distilled.errors and not distilled.calls:
                            error = distilled.errors[0]
                before = _max_memory_rowid(home)
                since = utc_now()
                origin: dict[str, Any] = {"session_id": session.session_id, "application": session.app}
                if project:
                    origin.update({"project_id": project[0], "project_name": project[1]})
                fallback_time = session.started_at or utc_now()
                # Only the user's own words become evidence. The assistant's
                # replies were context for the model above; captured, they
                # would add "I'll push it" commitments and nothing durable.
                user_turns = [turn for turn in new_turns if turn.role == "user"]
                for start in range(0, len(user_turns), MAX_EVENTS):
                    batch = user_turns[start : start + MAX_EVENTS]
                    events = [
                        {
                            "source_event_id": f"{session.app}:{session.session_id}:{turn.ref}",
                            "source_class": "owner_message",
                            "content": turn.text,
                            "occurred_at": turn.at or fallback_time,
                            "speaker": "owner",
                        }
                        for turn in batch
                    ]
                    memory.capture(authority, {"events": events, "origin": origin})
                memory.process_pending(timeout=120)
                created = _new_memories(home, before)
                for memory_id in created:
                    db.execute(
                        "insert or ignore into memory_origin(memory_id, app, session_id, project_id, first_seen) values(?,?,?,?,?)",
                        (memory_id, session.app, session.session_id, project[0] if project else None, utc_now()),
                    )
                # New memories and new versions of existing ones (a fact that changed) both get the
                # model's sentence for their current statement.
                touched = list(dict.fromkeys(created + _changed_memories(home, since)))
                _apply_scopes(memory, authority, home, touched, scopes, project[0] if project else None)
                _save_summaries(db, home, touched, proposed)
                memories_added += len(created)
                summary.memories_added += len(created)
                summary.turns_captured += len(new_turns)
                if extraction is not None:
                    extraction.cache.clear()
            _register_project(db, project, session.ended_at or session.started_at)
            stat = plan["path"].stat()
            db.execute(
                """insert into sessions(app, session_id, path, project_id, project_name, project_path, title, started_at,
                     ended_at, user_turns, assistant_turns, raw_tokens, file_size, file_mtime, turns_ingested, ingested_at,
                     memories_added, provider, provider_tokens, status, error)
                   values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   on conflict(app, session_id) do update set path=excluded.path, project_id=excluded.project_id,
                     project_name=excluded.project_name, project_path=excluded.project_path, title=excluded.title,
                     started_at=excluded.started_at, ended_at=excluded.ended_at, user_turns=excluded.user_turns,
                     assistant_turns=excluded.assistant_turns, raw_tokens=excluded.raw_tokens, file_size=excluded.file_size,
                     file_mtime=excluded.file_mtime, turns_ingested=excluded.turns_ingested, ingested_at=excluded.ingested_at,
                     memories_added=excluded.memories_added, provider=excluded.provider,
                     provider_tokens=excluded.provider_tokens, status=excluded.status, error=excluded.error""",
                (
                    session.app, session.session_id, str(plan["path"]), project[0] if project else None,
                    project[1] if project else None, project[2] if project else None, title[:200],
                    session.started_at, session.ended_at, len(session.user_turns), len(session.assistant_turns),
                    session.raw_tokens, stat.st_size, stat.st_mtime, len(plan["turns"]), utc_now(), memories_added,
                    llm.name if llm else None, provider_tokens or None, "ingested", error,
                ),
            )
            db.commit()
            summary.sessions_read += 1
            if error:
                summary.errors.append(f"{title[:60]}: {error}")
            note = f" · {error}" if error else ""
            report(done=index + 1, current=title, log=f"done {title[:60]} · +{memories_added - memories_before} memories{note}")
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        memory.close()
        db.close()
    summary.seconds = round(time.monotonic() - started, 2)
    report(done=total, current=None, log=f"finished: {summary.memories_added} new memories from {summary.sessions_read} session(s)")
    return summary
