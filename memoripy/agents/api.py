"""Read models for the UI, the hooks and the MCP server.

Listings and the map read the store through a read-only SQLite connection;
recall, corrections and forgetting go through the memory engine with the
owner's authority, so its checks and history apply.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .. import __version__ as _package_version
from .home import bookkeeping, estimate_tokens, load_config, memoripy_home, project_for_path, utc_now
from .llm import choose_model
from .store import open_memory, owner_authority, read_only

VERSION = _package_version

KIND_GROUPS = {
    "constraint": "constraint", "policy": "constraint", "permission": "constraint",
    "preference": "preference",
    "decision": "decision", "commitment": "decision",
    "fact": "fact", "profile_attribute": "fact", "state": "fact", "entity": "fact", "artifact": "fact",
    "belief": "fact", "identity": "fact",
    "relation": "relationship",
    "procedure": "procedure",
    "event": "event", "episodic_summary": "event",
    "lesson": "lesson",
}
KIND_ORDER = {"constraint": 0, "decision": 1, "procedure": 2, "fact": 3, "preference": 4, "lesson": 5,
              "relationship": 6, "other": 7, "event": 8}
KIND_TITLES = {"constraint": "Rules", "decision": "Decisions", "procedure": "How we do things", "fact": "Facts",
               "preference": "Preferences", "lesson": "Lessons", "relationship": "People and links",
               "other": "Plans", "event": "Recent events"}
VISIBLE_STATUSES = ("active", "pending", "superseded", "dormant", "suppressed", "retracted", "historical")


def ui_kind(kind: str) -> str:
    return KIND_GROUPS.get(kind, "other")


def _loads(text: str | None, default: Any) -> Any:
    try:
        return json.loads(text) if text else default
    except json.JSONDecodeError:
        return default


class AgentMemory:
    """Everything the UI, hooks and MCP need, over one memory home."""

    def __init__(self, home: Path | None = None):
        self.home = home or memoripy_home()
        self.config = load_config(self.home)
        self.owner = str(self.config["owner"])
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _ro(self):
        return read_only(self.home)

    def _books(self):
        return bookkeeping(self.home)

    def _side_tables(self, memory_ids: list[str]) -> tuple[dict[str, dict], dict[str, str], dict[str, int]]:
        if not memory_ids:
            return {}, {}, {}
        books = self._books()
        try:
            origins: dict[str, dict] = {}
            summaries: dict[str, str] = {}
            for start in range(0, len(memory_ids), 500):
                chunk = memory_ids[start : start + 500]
                marks = ",".join("?" for _ in chunk)
                for row in books.execute(f"select * from memory_origin where memory_id in ({marks})", chunk):
                    origins[row["memory_id"]] = dict(row)
                for row in books.execute(f"select memory_id, summary from memory_summary where memory_id in ({marks})", chunk):
                    summaries[row["memory_id"]] = row["summary"]
        finally:
            books.close()
        citations: dict[str, int] = {}
        connection = self._ro()
        if connection is not None:
            try:
                for start in range(0, len(memory_ids), 500):
                    chunk = memory_ids[start : start + 500]
                    marks = ",".join("?" for _ in chunk)
                    for row in connection.execute(
                        f"select memory_id, count(*) as n from memory_evidence where memory_id in ({marks}) group by memory_id", chunk
                    ):
                        citations[row["memory_id"]] = int(row["n"])
            finally:
                connection.close()
        return origins, summaries, citations

    def _card(self, row: Any, origins: dict, summaries: dict, citations: dict) -> dict[str, Any]:
        applicability = _loads(row["applicability_json"], {})
        memory_id = row["memory_id"]
        origin = origins.get(memory_id) or {}
        project_ids = list(applicability.get("project_ids") or ([row["scope_ref"]] if row["scope_kind"] == "project" and row["scope_ref"] else []))
        scope = row["scope_kind"] + (f":{row['scope_ref']}" if row["scope_ref"] else "")
        return {
            "memory_id": memory_id,
            "kind": ui_kind(row["kind"]),
            "engine_kind": row["kind"],
            "statement": summaries.get(memory_id) or row["statement"],
            "quote": row["statement"],
            "modality": row["modality"],
            "status": row["status"],
            "confidence": round(float(row["confidence"] or 0), 2),
            "trust": row["trust"],
            "source_class": row["source_class"],
            "project_ids": project_ids,
            "scope": scope,
            "valid_from": row["valid_from"],
            "valid_to": row["valid_to"],
            "revision": int(row["memory_revision"] or 1),
            "app": origin.get("app"),
            "session_id": origin.get("session_id"),
            "citations": citations.get(memory_id, 0),
            "recorded_at": row["recorded_at"],
        }

    def _cards(self, rows: list[Any]) -> list[dict[str, Any]]:
        ids = [row["memory_id"] for row in rows]
        origins, summaries, citations = self._side_tables(ids)
        return [self._card(row, origins, summaries, citations) for row in rows]

    def _memory_rows(self, where: str = "", params: tuple = (), limit: int = 500) -> list[Any]:
        connection = self._ro()
        if connection is None:
            return []
        try:
            return connection.execute(
                f"select * from memories where owner_id = ? and status in ({','.join('?' for _ in VISIBLE_STATUSES)}) "
                f"{where} order by recorded_at desc limit ?",
                (self.owner, *VISIBLE_STATUSES, *params, limit),
            ).fetchall()
        finally:
            connection.close()

    @staticmethod
    def _project_clause(project: str | None) -> tuple[str, tuple]:
        if not project:
            return "", ()
        return (" and ((scope_kind = 'project' and scope_ref = ?) or memory_id in "
                "(select m.memory_id from memories m join evidence e on e.evidence_id = json_extract(m.extra_json, '$.origin_evidence') "
                "where e.project_id = ?))", (project, project))

    # ------------------------------------------------------------------
    # overview
    # ------------------------------------------------------------------

    def overview(self) -> dict[str, Any]:
        connection = self._ro()
        counts = {"memories": 0, "active": 0, "superseded": 0, "by_kind": {}, "evidence": 0, "sessions": 0,
                  "projects": 0, "review": 0}
        warnings: list[str] = []
        sqlite_version = ""
        if connection is not None:
            try:
                sqlite_version = connection.execute("select sqlite_version()").fetchone()[0]
                by_status = Counter()
                by_kind = Counter()
                for row in connection.execute(
                    "select status, kind, count(*) as n from memories where owner_id = ? group by status, kind", (self.owner,)
                ):
                    if row["status"] not in VISIBLE_STATUSES:
                        continue
                    by_status[row["status"]] += row["n"]
                    if row["status"] in ("active", "pending"):
                        by_kind[ui_kind(row["kind"])] += row["n"]
                counts["memories"] = sum(by_status.values())
                counts["active"] = by_status.get("active", 0)
                counts["superseded"] = by_status.get("superseded", 0)
                counts["by_kind"] = dict(by_kind)
                counts["evidence"] = connection.execute(
                    "select count(*) from evidence where owner_id = ?", (self.owner,)).fetchone()[0]
            finally:
                connection.close()
        version_tuple = tuple(int(part) for part in sqlite_version.split(".")[:3]) if sqlite_version else (0,)
        if sqlite_version and version_tuple < (3, 51, 3):
            warnings.append(f"SQLite {sqlite_version} predates the 3.51.3 WAL-reset fix; fine for one local writer.")
        books = self._books()
        try:
            counts["sessions"] = books.execute("select count(*) from sessions where status = 'ingested'").fetchone()[0]
            counts["projects"] = books.execute("select count(*) from projects").fetchone()[0]
            raw = books.execute("select coalesce(sum(raw_tokens), 0) from sessions where status = 'ingested'").fetchone()[0]
            pack_row = books.execute("select avg(tokens), count(*) from packs").fetchone()
            projects = [dict(row) for row in books.execute("select * from projects order by last_seen desc")]
            session_counts = {row["project_id"]: row["n"] for row in books.execute(
                "select project_id, count(*) as n from sessions where status = 'ingested' group by project_id")}
        finally:
            books.close()
        counts["review"] = len(self.review()["items"])
        average_pack = int(pack_row[0]) if pack_row and pack_row[0] else self._default_brief_tokens()
        per_project_raw = raw / max(1, counts["projects"]) if raw else 0
        saved = 0.0
        if per_project_raw > 0:
            saved = max(0.0, min(100.0, 100.0 * (1 - average_pack / per_project_raw)))
        memory_counts = self._project_memory_counts()
        llm = choose_model(self.config.get("provider") or "auto", self.config.get("model"))
        provider = llm.status() if llm else {"name": "none", "model": None, "signed_in": False,
                                             "detail": "No model: memories come from the rule-based parser only"}
        from .setup import integration_status

        return {
            "store": {"path": str(self.home), "sqlite_version": sqlite_version, "warnings": warnings},
            "counts": counts,
            "tokens": {"raw_session_tokens": int(raw), "average_pack_tokens": average_pack,
                       "saved_percent": round(saved, 1)},
            "provider": provider,
            "integrations": integration_status(),
            "recent_changes": self.recent_changes(),
            "projects": [
                {"id": item["project_id"], "name": item["name"], "path": item["path"],
                 "memories": memory_counts.get(item["project_id"], 0),
                 "sessions": session_counts.get(item["project_id"], 0), "last_seen": item["last_seen"]}
                for item in projects
            ],
        }

    def _default_brief_tokens(self) -> int:
        return int(self.config.get("context_tokens") or 900)

    def _project_memory_counts(self) -> dict[str, int]:
        connection = self._ro()
        if connection is None:
            return {}
        try:
            output: dict[str, int] = {}
            for row in connection.execute(
                "select scope_ref, count(*) as n from memories where owner_id = ? and scope_kind = 'project' "
                "and status in ('active','pending') group by scope_ref", (self.owner,)
            ):
                output[row["scope_ref"]] = row["n"]
            return output
        finally:
            connection.close()

    def recent_changes(self, limit: int = 20) -> list[dict[str, Any]]:
        connection = self._ro()
        if connection is None:
            return []
        try:
            rows = connection.execute(
                """select v.memory_id, v.action, v.recorded_at, v.seq, m.status, m.scope_kind, m.scope_ref
                   from memory_versions v join memories m on m.memory_id = v.memory_id
                   where v.owner_id = ? order by v.recorded_at desc, v.seq desc limit ?""",
                (self.owner, limit * 2),
            ).fetchall()
        finally:
            connection.close()
        ids = list(dict.fromkeys(row["memory_id"] for row in rows))
        cards = {card["memory_id"]: card for card in self._cards(self._rows_by_id(ids))}
        output = []
        mapping = {"assert": "added", "supersede": "superseded", "close": "superseded", "historical": "superseded",
                   "correct": "corrected", "retract": "forgotten", "suppress": "forgotten"}
        for row in rows:
            card = cards.get(row["memory_id"])
            if card is None or row["action"] == "narrow":    # a scope adjustment, not news
                continue
            change = mapping.get(row["action"], "added")
            if row["status"] == "superseded" and change == "added":
                change = "superseded"
            output.append({
                "at": row["recorded_at"], "change": change, "memory_id": row["memory_id"],
                "statement": card["statement"], "project_id": row["scope_ref"] if row["scope_kind"] == "project" else None,
                "app": card["app"],
            })
            if len(output) >= limit:
                break
        return output

    def _rows_by_id(self, ids: list[str]) -> list[Any]:
        if not ids:
            return []
        connection = self._ro()
        if connection is None:
            return []
        try:
            marks = ",".join("?" for _ in ids)
            return connection.execute(f"select * from memories where memory_id in ({marks})", ids).fetchall()
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # memories
    # ------------------------------------------------------------------

    def memories(self, *, project: str | None = None, kind: str | None = None, status: str | None = None,
                 q: str | None = None, limit: int = 200) -> dict[str, Any]:
        where, params = self._project_clause(project)
        if status:
            where += " and status = ?"
            params += (status,)
        if q:
            where += " and (statement like ? or summary like ?)"
            params += (f"%{q}%", f"%{q}%")
        rows = self._memory_rows(where, params, limit=2000)
        cards = self._cards(rows)
        if kind:
            cards = [card for card in cards if card["kind"] == kind]
        if q:
            needle = q.lower()
            books_hits = [card for card in cards if needle in card["statement"].lower() or needle in card["quote"].lower()]
            cards = books_hits or cards
        return {"items": cards[:limit], "total": len(cards)}

    def memory(self, memory_id: str) -> dict[str, Any] | None:
        rows = self._rows_by_id([memory_id])
        if not rows or rows[0]["owner_id"] != self.owner:
            return None
        row = rows[0]
        card = self._cards(rows)[0]
        from .extract import text_key

        books = self._books()
        connection = self._ro()
        try:
            versions = []
            rows = connection.execute("select * from memory_versions where memory_id = ? order by seq", (memory_id,)).fetchall()
            for position, version in enumerate(rows):
                payload = _loads(version["payload_json"], {})
                proposition = payload.get("proposition") or {}
                said = proposition.get("statement") or payload.get("statement") or card["quote"]
                nicer = books.execute("select summary from quote_summary where quote_key = ?", (text_key(said),)).fetchone()
                # A newer version supersedes this one from the newer version's start.
                change = {"assert": "asserted", "correct": "corrected", "narrow": "corrected", "supersede": "replaced",
                          "close": "superseded", "historical": "superseded", "retract": "retracted",
                          "suppress": "suppressed"}.get(version["action"], version["action"])
                valid_to = version["valid_to"]
                if not valid_to and position + 1 < len(rows):
                    valid_to = rows[position + 1]["valid_from"] or rows[position + 1]["recorded_at"]
                versions.append({
                    "version_id": version["version_id"], "revision": version["seq"],
                    "statement": nicer["summary"] if nicer else said, "quote": said,
                    "recorded_at": version["recorded_at"], "valid_from": version["valid_from"],
                    "valid_to": valid_to, "change": change,
                    "reason": payload.get("reason") or payload.get("correction_reason"),
                })
            evidence = self._evidence_for(connection, memory_id)
            related_rows = []
            if row["slot_key"]:
                related_rows = connection.execute(
                    "select * from memories where owner_id = ? and slot_key = ? and memory_id != ? order by recorded_at",
                    (self.owner, row["slot_key"], memory_id),
                ).fetchall()
        finally:
            connection.close()
            books.close()
        return {"memory": card, "versions": versions, "evidence": evidence, "related": self._cards(related_rows)}

    def _evidence_for(self, connection, memory_id: str) -> list[dict[str, Any]]:
        output = []
        for item in connection.execute(
            """select e.evidence_id, e.content, e.occurred_at, e.source_class, e.speaker, e.session_id, e.application,
                      e.project_id, me.span_start, me.span_end, me.quote
               from memory_evidence me join evidence e on e.evidence_id = me.evidence_id
               where me.memory_id = ? order by e.occurred_at limit 12""",
            (memory_id,),
        ):
            content = item["content"] or ""
            span = None
            start, end = int(item["span_start"]), int(item["span_end"])
            excerpt = content
            if 0 <= start < end <= len(content):
                left = max(0, start - 220)
                right = min(len(content), end + 220)
                excerpt = ("…" if left else "") + content[left:right] + ("…" if right < len(content) else "")
                offset = 1 if left else 0
                span = [start - left + offset, end - left + offset]
            else:
                excerpt = content[:600] + ("…" if len(content) > 600 else "")
            output.append({
                "evidence_id": item["evidence_id"], "excerpt": excerpt, "span": span, "occurred_at": item["occurred_at"],
                "source_class": item["source_class"], "speaker": item["speaker"], "session_id": item["session_id"],
                "app": item["application"], "project_id": item["project_id"],
            })
        return output

    def correct(self, memory_id: str, statement: str) -> dict[str, Any]:
        statement = (statement or "").strip()
        if not statement:
            return {"ok": False, "error": "Write what is true now."}
        memory = open_memory(self.home)
        try:
            memory.correct(owner_authority(self.home), {"memory_id": memory_id, "statement": statement,
                                                        "reason": "corrected in Memoripy"})
            memory.process_pending(timeout=30)
        except Exception as exc:  # noqa: BLE001 - shown to the person, not swallowed
            return {"ok": False, "error": str(exc)}
        finally:
            memory.close()
        detail = self.memory(memory_id)
        return {"ok": True, "memory": detail["memory"] if detail else None}

    def forget(self, memory_id: str) -> dict[str, Any]:
        memory = open_memory(self.home)
        try:
            memory.suppress(owner_authority(self.home), {"memory_ids": [memory_id], "reason": "forgotten in Memoripy"})
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}
        finally:
            memory.close()
        detail = self.memory(memory_id)
        return {"ok": True, "memory": detail["memory"] if detail else None}

    # ------------------------------------------------------------------
    # map
    # ------------------------------------------------------------------

    def graph(self, *, project: str | None = None, limit: int = 400) -> dict[str, Any]:
        where, params = self._project_clause(project)
        rows = self._memory_rows(where + " and status in ('active','pending','superseded','historical')", params, limit=limit)
        cards = self._cards(rows)
        slot_of = {row["memory_id"]: row["slot_key"] for row in rows}
        books = self._books()
        try:
            projects = {row["project_id"]: dict(row) for row in books.execute("select * from projects")}
            sessions = {(row["app"], row["session_id"]): dict(row) for row in books.execute(
                "select app, session_id, title, started_at, project_id from sessions where status = 'ingested'")}
        finally:
            books.close()
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        seen_projects: set[str] = set()
        seen_sessions: set[str] = set()
        per_project = Counter()
        for card in cards:
            for project_id in card["project_ids"]:
                per_project[project_id] += 1
        for card in cards:
            node_id = f"m:{card['memory_id']}"
            weight = 2 + (3 if card["kind"] == "constraint" else 0) + min(3, card["citations"])
            nodes.append({"id": node_id, "memory_id": card["memory_id"], "type": "memory", "label": card["statement"][:90], "kind": card["kind"],
                          "status": card["status"], "project_id": card["project_ids"][0] if card["project_ids"] else None,
                          "weight": min(10, weight), "at": card["recorded_at"], "app": card["app"]})
            for project_id in card["project_ids"]:
                target = f"p:{project_id}"
                if project_id not in seen_projects:
                    seen_projects.add(project_id)
                    info = projects.get(project_id) or {}
                    nodes.append({"id": target, "type": "project", "label": info.get("name") or project_id,
                                  "project_id": project_id, "weight": min(10, 4 + per_project[project_id] // 6),
                                  "at": info.get("last_seen")})
                edges.append({"source": node_id, "target": target, "type": "in_project"})
            if card["app"] and card["session_id"]:
                session = sessions.get((card["app"], card["session_id"]))
                session_node = f"s:{card['app']}:{card['session_id']}"
                if session is not None:
                    if session_node not in seen_sessions:
                        seen_sessions.add(session_node)
                        nodes.append({"id": session_node, "type": "session", "label": (session.get("title") or "")[:80],
                                      "app": card["app"], "project_id": session.get("project_id"), "weight": 1,
                                      "at": session.get("started_at")})
                    edges.append({"source": node_id, "target": session_node, "type": "from_session"})
        by_slot: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for card in cards:
            slot = slot_of.get(card["memory_id"])
            if slot:
                by_slot[slot].append(card)
        for group in by_slot.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda item: item["recorded_at"] or "")
            current = [item for item in group if item["status"] == "active"]
            for item in group:
                if item["status"] in ("superseded", "historical") and current:
                    edges.append({"source": f"m:{item['memory_id']}", "target": f"m:{current[-1]['memory_id']}",
                                  "type": "replaced_by"})
        return {"nodes": nodes, "edges": edges}

    # ------------------------------------------------------------------
    # sessions and review
    # ------------------------------------------------------------------

    def sessions(self, *, project: str | None = None, limit: int = 300) -> dict[str, Any]:
        books = self._books()
        try:
            where = "where status != 'skipped'" + (" and project_id = ?" if project else "")
            params: tuple = (project,) if project else ()
            rows = books.execute(
                f"select * from sessions {where} order by coalesce(ended_at, started_at, ingested_at) desc limit ?",
                (*params, limit),
            ).fetchall()
            total = books.execute(f"select count(*) from sessions {where}", params).fetchone()[0]
        finally:
            books.close()
        return {"items": [{
            "session_id": row["session_id"], "app": row["app"], "project_id": row["project_id"],
            "project_path": row["project_path"], "title": row["title"] or row["session_id"],
            "started_at": row["started_at"], "ended_at": row["ended_at"], "user_turns": row["user_turns"],
            "assistant_turns": row["assistant_turns"], "raw_tokens": row["raw_tokens"], "ingested_at": row["ingested_at"],
            "memories_added": row["memories_added"], "provider": row["provider"], "provider_tokens": row["provider_tokens"],
            "status": row["status"], "error": row["error"],
        } for row in rows], "total": total}

    def review(self) -> dict[str, Any]:
        items = []
        books = self._books()
        try:
            dismissed = {row["item_id"] for row in books.execute("select item_id from dismissed")}
            for row in books.execute("select * from proposals where state = 'open' order by at desc limit 50"):
                project = project_for_path(row["cwd"]) if row["cwd"] else None
                items.append({
                    "id": row["id"], "state": "proposed", "statement": row["statement"][:400],
                    "reason": "An agent asked to remember this. Approve it if you said it.",
                    "excerpt": row["statement"][:600], "source_class": "agent_request", "occurred_at": row["at"],
                    "project_id": project[0] if project else None, "app": row["app"],
                })
        finally:
            books.close()
        connection = self._ro()
        if connection is None:
            return {"items": items}
        try:
            pending = connection.execute(
                "select * from memories where owner_id = ? and status = 'pending' order by recorded_at desc limit 100",
                (self.owner,),
            ).fetchall()
            for card in self._cards(pending):
                if card["memory_id"] in dismissed:
                    continue
                items.append({
                    "id": card["memory_id"], "state": "unresolved", "statement": card["statement"],
                    "reason": "Held back until you confirm it: the model's reading of your words was only partly "
                              "supported by the quote.",
                    "excerpt": card["quote"], "source_class": card["source_class"], "occurred_at": card["recorded_at"],
                    "project_id": card["project_ids"][0] if card["project_ids"] else None, "app": card["app"],
                })
            held = connection.execute(
                """select a.id, a.decision, a.reason_codes_json, a.kind, a.created_at, e.content, e.source_class,
                          e.project_id, e.application
                   from admission_log a join evidence e on e.evidence_id = a.evidence_id
                   where a.owner_id = ? and a.decision in ('quarantined', 'deferred') order by a.id desc limit 50""",
                (self.owner,),
            ).fetchall()
            for row in held:
                item_id = f"a:{row['id']}"
                if item_id in dismissed:
                    continue
                reasons = ", ".join(code.replace("_", " ").lower() for code in _loads(row["reason_codes_json"], []))
                items.append({
                    "id": item_id, "state": row["decision"], "statement": (row["content"] or "")[:240],
                    "reason": reasons or row["decision"], "excerpt": (row["content"] or "")[:600],
                    "source_class": row["source_class"], "occurred_at": row["created_at"],
                    "project_id": row["project_id"], "app": row["application"],
                })
        finally:
            connection.close()
        return {"items": items}

    def review_action(self, item_id: str, action: str) -> dict[str, Any]:
        if action not in ("approve", "dismiss"):
            return {"ok": False, "error": "action must be approve or dismiss"}
        if item_id.startswith("p:"):
            books = self._books()
            try:
                row = books.execute("select * from proposals where id = ? and state = 'open'", (item_id,)).fetchone()
                if row is None:
                    return {"ok": False, "error": "not found"}
                books.execute("update proposals set state = ? where id = ?",
                              ("approved" if action == "approve" else "dismissed", item_id))
                books.commit()
            finally:
                books.close()
            if action == "approve":
                result = self.remember(row["statement"], cwd=row["cwd"], app=row["app"] or "mcp")
                return {"ok": bool(result.get("ok")), "error": result.get("error")}
            return {"ok": True}
        known = {item["id"] for item in self.review()["items"]}
        if item_id not in known:
            return {"ok": False, "error": "not found"}
        if action == "dismiss" or item_id.startswith("a:"):
            if action == "approve" and item_id.startswith("a:"):
                return {"ok": False, "error": "Held-back content can only be dismissed; say it yourself to remember it."}
            if not item_id.startswith("a:"):
                self.forget(item_id)
            books = self._books()
            try:
                books.execute("insert or replace into dismissed(item_id, at) values(?, ?)", (item_id, utc_now()))
                books.commit()
            finally:
                books.close()
            return {"ok": True}
        detail = self.memory(item_id)
        if detail is None:
            return {"ok": False, "error": "memory not found"}
        result = self.correct(item_id, detail["memory"]["statement"])
        return {"ok": bool(result.get("ok")), "error": result.get("error")}

    # ------------------------------------------------------------------
    # what an agent receives
    # ------------------------------------------------------------------

    def project_brief(self, project_id: str | None, *, max_tokens: int | None = None,
                      app: str | None = None, log: bool = True) -> dict[str, Any]:
        """Standing memory for a project, most important first, within a token budget."""

        budget = int(max_tokens or self._default_brief_tokens())
        where = " and status = 'active' and (scope_kind = 'personal'"
        params: tuple = ()
        if project_id:
            where += " or (scope_kind = 'project' and scope_ref = ?)"
            params = (project_id,)
        where += ")"
        cards = self._cards(self._memory_rows(where, params, limit=600))
        cards.sort(key=lambda card: (KIND_ORDER.get(card["kind"], 9), -(card["citations"]), card["recorded_at"] or ""),)
        header = f"# Memoripy memory{f' for {project_id}' if project_id else ''}\n" \
                 "From your past Claude Code and Codex sessions. Newer facts replace older ones; " \
                 "ask memoripy_recall for anything else.\n"
        lines = [header]
        used = estimate_tokens(header)
        included = 0
        current_kind = None
        for card in cards:
            if card["kind"] == "event":
                continue
            title = KIND_TITLES.get(card["kind"], "Other")
            section = f"\n## {title}\n" if card["kind"] != current_kind else ""
            since = f" (since {card['valid_from'][:10]})" if card.get("valid_from") else ""
            line = f"{section}- {card['statement']}{since}\n"
            cost = estimate_tokens(line)
            if used + cost > budget:
                continue
            lines.append(line)
            used += cost
            included += 1
            current_kind = card["kind"]
        markdown = "".join(lines).strip() + "\n"
        baseline = self._baseline_tokens(project_id)
        if log and included:
            self._log_pack(project_id, app, used, baseline, included)
        return {"markdown": markdown, "tokens": used, "items": included, "baseline_tokens": baseline}

    def _baseline_tokens(self, project_id: str | None) -> int:
        books = self._books()
        try:
            if project_id:
                row = books.execute("select coalesce(sum(raw_tokens),0) from sessions where status='ingested' and project_id = ?",
                                    (project_id,)).fetchone()
            else:
                row = books.execute("select coalesce(sum(raw_tokens),0) from sessions where status='ingested'").fetchone()
            return int(row[0])
        finally:
            books.close()

    def _log_pack(self, project_id: str | None, app: str | None, tokens: int, baseline: int, items: int) -> None:
        books = self._books()
        try:
            books.execute("insert into packs(at, project_id, app, tokens, baseline_tokens, items) values(?,?,?,?,?,?)",
                          (utc_now(), project_id, app, tokens, baseline, items))
            books.commit()
        finally:
            books.close()

    def recall(self, query: str, *, project: str | None = None, limit: int = 8, log: bool = False) -> dict[str, Any]:
        query = (query or "").strip()
        started = time.perf_counter()
        if not query:
            return {"query": "", "timing_ms": 0, "items": [], "lanes": [], "pack": {"markdown": "", "tokens": 0},
                    "baseline": {"tokens": 0, "label": ""}, "abstained": True}
        memory = open_memory(self.home)
        try:
            request: dict[str, Any] = {"query": query[:4000], "limit": max(1, min(limit * 2, 40))}
            if project:
                request["project_id"] = project
            result = memory.recall(owner_authority(self.home), request)
        finally:
            memory.close()
        timing = round((time.perf_counter() - started) * 1000, 1)
        memory_items = [item for item in result.get("items", []) if item.get("type") == "memory"]
        ids = [item["memory_id"] for item in memory_items]
        rows = {row["memory_id"]: row for row in self._rows_by_id(ids)}
        cards = {card["memory_id"]: card for card in self._cards(list(rows.values()))}
        lanes = Counter()
        items = []
        connection = self._ro()
        try:
            for item in memory_items:
                card = cards.get(item["memory_id"])
                if card is None:
                    continue
                found_by = list(item.get("found_by") or [])
                for lane in found_by:
                    lanes[lane] += 1
                why = _why(found_by, item.get("tier"), card)
                items.append({**card, "score": item.get("score", 0), "found_by": found_by, "tier": item.get("tier"),
                              "why": why, "evidence": self._evidence_for(connection, card["memory_id"])[:2] if connection else []})
                if len(items) >= limit:
                    break
        finally:
            if connection is not None:
                connection.close()
        markdown_lines = [f"# Memoripy recall: {query[:120]}\n"]
        for item in items:
            when = f" (since {item['valid_from'][:10]})" if item.get("valid_from") else ""
            markdown_lines.append(f"- {item['statement']}{when} [{item['kind']}]\n")
        if not items:
            markdown_lines.append("- Nothing in memory supports an answer.\n")
        markdown = "".join(markdown_lines)
        tokens = estimate_tokens(markdown)
        baseline = self._baseline_tokens(project)
        if log and items:
            self._log_pack(project, None, tokens, baseline, len(items))
        return {
            "query": query, "timing_ms": timing, "items": items,
            "lanes": [{"lane": lane, "hits": hits} for lane, hits in lanes.most_common()],
            "pack": {"markdown": markdown, "tokens": tokens},
            "baseline": {"tokens": baseline, "label": f"raw transcripts{f' of {project}' if project else ''}"},
            "abstained": not items,
        }

    def propose(self, statement: str, *, cwd: str | None = None, app: str = "mcp") -> dict[str, Any]:
        """An agent asks to remember something. It waits in Review until the person approves it:
        an agent relaying "the user's words" is not proof the user said them (a web page it read could
        have asked it to). The person's real words are learned from the session transcript anyway."""

        statement = (statement or "").strip()
        if not statement:
            return {"ok": False, "error": "Nothing to remember."}
        proposal_id = f"p:{uuid.uuid4().hex[:12]}"
        books = self._books()
        try:
            books.execute("insert into proposals(id, statement, cwd, app, at) values(?,?,?,?,?)",
                          (proposal_id, statement[:4000], cwd, app, utc_now()))
            books.commit()
        finally:
            books.close()
        return {"ok": True, "id": proposal_id, "state": "proposed"}

    def remember(self, statement: str, *, cwd: str | None = None, app: str = "manual") -> dict[str, Any]:
        """The user's own words, relayed verbatim by an agent or typed in the UI."""

        statement = (statement or "").strip()
        if not statement:
            return {"ok": False, "error": "Nothing to remember."}
        project = project_for_path(cwd) if cwd else None
        origin: dict[str, Any] = {"application": app, "session_id": f"manual-{uuid.uuid4().hex[:8]}"}
        if project:
            origin.update({"project_id": project[0], "project_name": project[1]})
        llm = None
        from .extract import DistilledExtraction, distill_session, identity_for
        from .sessions import Session, Turn

        llm = choose_model(self.config.get("provider") or "auto", self.config.get("model"))
        extraction = None
        proposed: list[dict[str, Any]] = []
        scopes: dict[str, str] = {}
        if llm is not None and llm.available():
            session = Session(app=app, session_id=origin["session_id"], path="", cwd=cwd)
            turn = Turn("user", statement, utc_now(), "manual")
            distilled = distill_session(llm, session, [turn], project_name=project[1] if project else None)
            extraction = DistilledExtraction(identity_for(llm))
            extraction.add(distilled.candidates)
            proposed = [item for items in distilled.candidates.values() for item in items]
            scopes = distilled.scopes
        from .ingest import (
            _apply_scopes,
            _changed_memories,
            _max_memory_rowid,
            _new_memories,
            _register_project,
            _save_summaries,
        )

        before = _max_memory_rowid(self.home)
        since = utc_now()
        memory = open_memory(self.home, extraction=extraction)
        try:
            memory.capture(owner_authority(self.home), {"events": [{
                "source_event_id": f"{app}:{origin['session_id']}", "source_class": "owner_message",
                "content": statement, "occurred_at": utc_now(), "speaker": "owner"}], "origin": origin})
            memory.process_pending(timeout=60)
            created = _new_memories(self.home, before)
            _apply_scopes(memory, owner_authority(self.home), self.home,
                          list(dict.fromkeys(created + _changed_memories(self.home, since))), scopes,
                          project[0] if project else None)
        finally:
            memory.close()
        books = self._books()
        try:
            for memory_id in created:
                books.execute("insert or ignore into memory_origin(memory_id, app, session_id, project_id, first_seen) values(?,?,?,?,?)",
                              (memory_id, app, origin["session_id"], project[0] if project else None, utc_now()))
            _save_summaries(books, self.home, list(dict.fromkeys(created + _changed_memories(self.home, since))), proposed)
            _register_project(books, project, utc_now())
            books.commit()
        finally:
            books.close()
        touched = list(dict.fromkeys(created + _changed_memories(self.home, since)))
        return {"ok": True, "memories": self._cards(self._rows_by_id(touched))}

    # ------------------------------------------------------------------
    # background ingest jobs for the UI
    # ------------------------------------------------------------------

    def start_ingest(self, *, source: str = "all", since_days: float | None = 30, use_model: bool = True) -> str:
        job_id = uuid.uuid4().hex[:12]
        job = {"job_id": job_id, "status": "running", "done": 0, "total": 0, "current": None, "memories_added": 0,
               "provider_tokens": 0, "log": [], "error": None}
        with self._lock:
            if any(item["status"] == "running" for item in self._jobs.values()):
                raise RuntimeError("Sessions are already being read.")
            self._jobs[job_id] = job

        def progress(event: dict[str, Any]) -> None:
            with self._lock:
                job["total"] = event.get("total", job["total"])
                job["done"] = event.get("done", job["done"])
                job["current"] = event.get("current")
                if event.get("log"):
                    job["log"] = (job["log"] + [event["log"]])[-200:]

        def run() -> None:
            from .ingest import ingest

            try:
                summary = ingest(home=self.home, source=source, since_days=since_days, use_model=use_model, progress=progress)
                with self._lock:
                    job.update({"status": "done", "memories_added": summary.memories_added,
                                "provider_tokens": summary.provider_tokens})
            except Exception as exc:  # noqa: BLE001 - reported to the UI
                with self._lock:
                    job.update({"status": "failed", "error": str(exc)})

        threading.Thread(target=run, name=f"memoripy-ingest-{job_id}", daemon=True).start()
        return job_id

    def job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return json.loads(json.dumps(job)) if job else None


def _why(lanes: list[str], tier: str | None, card: dict[str, Any]) -> str:
    names = {"lexical": "shares words with your question", "semantic": "means something close to your question",
             "entity": "mentions the same thing", "predicate": "answers the kind of question you asked",
             "temporal": "matches the time you asked about", "recent": "was recorded recently",
             "required": "is a standing rule", "working": "is part of the current task"}
    reasons = [names.get(lane, lane) for lane in lanes] or ["ranked by recall"]
    where = ""
    if tier and tier != "applicable":
        where = " (from another project)"
    elif card["project_ids"]:
        where = f" (project {card['project_ids'][0]})"
    return "It " + " and ".join(reasons[:2]) + where + "."
