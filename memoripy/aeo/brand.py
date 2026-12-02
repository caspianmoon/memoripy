"""A brand's AEO memory: the brand's own facts and what AI engines say about them.

Campaigns are the hubs (Memoripy projects). Each campaign message is the brand's truth, captured as
owner configuration with its versions, so a changed fact supersedes the old one and keeps its dates.
Each collected AI answer is a session: KNWN attests what the engine said about each message
(``application_observation``), so every engine gets its own memory per message ("what ChatGPT says
about Pro's price") with its own history, and it can never overwrite the brand's truth.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any

from ..agents.api import AgentMemory
from ..agents.extract import DistilledExtraction, text_key
from ..agents.home import estimate_tokens, load_config, save_config, utc_now
from ..agents.ingest import _changed_memories, _max_memory_rowid, _new_memories, _register_project, _save_summaries
from ..agents.store import aeo_authority, open_memory, read_only
from ..aiva.providers import ProviderIdentity

VERDICTS = ("current", "outdated", "wrong")
_SAFE = re.compile(r"[^a-zA-Z0-9_.-]+")

_EXTRA_SCHEMA = """
create table if not exists aeo_claims (
  memory_id text primary key,
  speaker text,
  engine text,
  verdict text,
  quote text,
  summary text,
  message_key text,
  sample_id text,
  campaign_id text,
  at text
);
create table if not exists aeo_actions (
  memory_id text primary key,
  action_id text,
  title text,
  status text,
  live_at text,
  hub text,
  outcomes_json text,
  value_json text,
  at text
);
create table if not exists aeo_events (
  event_id text primary key,
  campaign_id text,
  sample_id text,
  engine text,
  speaker text,
  claims_json text
);
"""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:60]


def _action_hub(action: dict[str, Any]) -> tuple[str, str]:
    """Where an action sits on the map: its campaign, else its topic, else one "Actions" hub."""

    campaign = str(action.get("campaign_id") or "")[:60]
    if campaign:
        return campaign, str(action.get("campaign_name") or campaign)[:120]
    topic = " ".join(str(action.get("topic") or "").split())[:120]
    if topic and _slug(topic):
        return "topic-" + _slug(topic), topic
    return "actions", "Actions"


def _action_view(action: dict[str, Any]) -> dict[str, Any]:
    return {"id": action["action_id"], "title": action["title"], "status": action["status"], "live_at": action["live_at"],
            "outcomes": action["outcomes"], "value": action["value"]}


def message_key(subject: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", (subject or "").lower()).strip("_")
    return key[:60] or "fact"


class BrandMemory(AgentMemory):
    """One brand's memory, in its own folder (``<root>/brands/<brand id>``)."""

    def __init__(self, root: Path, brand_id: str, *, brand_name: str | None = None, domain: str | None = None):
        safe = _SAFE.sub("-", brand_id).strip("-.")[:120]
        if not safe:
            raise ValueError("brand id is required")
        home = Path(root) / "brands" / safe
        home.mkdir(parents=True, exist_ok=True)
        config = load_config(home)
        changed = False
        for key, value in (("owner", "brand-" + safe), ("profile", "aeo")):
            if config.get(key) != value:
                config[key] = value
                changed = True
        if changed:
            save_config(config, home)
        super().__init__(home)
        self.brand_id = brand_id
        self.brand_name = brand_name or brand_id
        self.domain = domain
        self.write_lock = threading.Lock()
        books = self._books()
        try:
            books.executescript(_EXTRA_SCHEMA)
            books.commit()
        finally:
            books.close()

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------

    def set_truth(self, campaign_id: str, name: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """The campaign's facts, oldest version first, so a later version supersedes an earlier one."""

        extraction = DistilledExtraction(ProviderIdentity("knwn", "campaign-truth", None, "remote"))
        events: list[dict[str, Any]] = []
        for message in messages[:12]:
            # KNWN sends each message's own id as its key, so a renamed subject keeps its history.
            key = message_key(message.get("key") or message.get("subject") or "")
            versions = [*(message.get("history") or []), {"statement": message.get("statement"), "validFrom": message.get("validFrom")}]
            for version in versions:
                statement = " ".join(str(version.get("statement") or "").split())[:600]
                valid_from = str(version.get("validFrom") or "")[:10]
                if not statement or not re.match(r"^\d{4}-\d{2}-\d{2}$", valid_from):
                    continue
                event_id = f"truth:{campaign_id}:{key}:{valid_from}:{text_key(statement)[:12]}"
                extraction.add({text_key(statement): [{
                    "kind": "fact", "key": key, "value": statement, "quote": statement, "confidence": 0.95,
                    "subject": self.brand_name, "summary": statement, "valid_from": valid_from + "T00:00:00Z",
                }]})
                events.append({"source_event_id": event_id, "source_class": "owner_configuration", "content": statement,
                               "occurred_at": valid_from + "T00:00:00Z", "speaker": "owner"})
        events.sort(key=lambda event: event["occurred_at"])
        with self.write_lock:
            books = self._books()
            try:
                _register_project(books, (campaign_id, name, None), utc_now())
                books.execute("update projects set name = ? where project_id = ?", (name, campaign_id))
                books.commit()
            finally:
                books.close()
            if not events:
                return {"ok": True, "memories": 0}
            since, before = utc_now(), _max_memory_rowid(self.home)
            memory = open_memory(self.home, extraction=extraction)
            try:
                for event in events:
                    memory.capture(aeo_authority(self.owner), {"events": [event], "origin": {
                        "project_id": campaign_id, "project_name": name, "session_id": "truth:" + campaign_id, "application": "knwn"}})
                    memory.process_pending(timeout=60)
            finally:
                memory.close()
            touched = list(dict.fromkeys(_new_memories(self.home, before) + _changed_memories(self.home, since)))
            books = self._books()
            try:
                candidates = [item for items in extraction.cache.values() for item in items]
                _save_summaries(books, self.home, touched, candidates)
                books.commit()
            finally:
                books.close()
        return {"ok": True, "memories": len(touched)}

    def capture_answers(self, campaign_id: str, name: str, answers: list[dict[str, Any]]) -> dict[str, Any]:
        """Collected answers as sessions. ``claims``: what the answer states about each message, with
        the exact quote and KNWN's verdict against the truth."""

        added = 0
        with self.write_lock:
            books = self._books()
            try:
                _register_project(books, (campaign_id, name, None), utc_now())
                books.commit()
            finally:
                books.close()
            since, before = utc_now(), _max_memory_rowid(self.home)
            memory = open_memory(self.home)
            records: dict[str, dict[str, Any]] = {}
            try:
                for answer in answers[:50]:
                    sample = str(answer.get("sampleId") or "")[:120]
                    engine = str(answer.get("engine") or "")[:40]
                    speaker = str(answer.get("engineLabel") or engine or "AI engine")[:80]
                    text = str(answer.get("text") or "")[:20_000]
                    if not sample or not text:
                        continue
                    claims = [claim for claim in (answer.get("claims") or [])[:12]
                              if claim.get("verdict") in VERDICTS and str(claim.get("value") or "").strip()]
                    attested = {message_key(claim.get("messageKey") or claim.get("subject") or ""): " ".join(str(claim["value"]).split())[:500]
                                for claim in claims}
                    event_id = f"answer:{sample}:{campaign_id}"
                    records[event_id] = {"sample": sample, "engine": engine, "speaker": speaker,
                                         "claims": {message_key(claim.get("messageKey") or claim.get("subject") or ""): claim for claim in claims}}
                    at = str(answer.get("capturedAt") or utc_now())
                    memory.capture(aeo_authority(self.owner), {"events": [{
                        "source_event_id": event_id, "source_class": "application_observation", "content": text,
                        "occurred_at": at, "speaker": speaker, "attested": attested,
                    }], "origin": {"project_id": campaign_id, "project_name": name, "session_id": sample, "application": engine or "engine"}})
                    books = self._books()
                    try:
                        books.execute(
                            """insert into sessions(app, session_id, path, project_id, project_name, title, started_at, ended_at,
                                 user_turns, assistant_turns, raw_tokens, turns_ingested, ingested_at, memories_added, provider, status)
                               values(?,?,?,?,?,?,?,?,1,1,?,1,?,0,?, 'ingested')
                               on conflict(app, session_id) do update set project_id=excluded.project_id, title=excluded.title,
                                 started_at=excluded.started_at, ended_at=excluded.ended_at, raw_tokens=excluded.raw_tokens,
                                 ingested_at=excluded.ingested_at, provider=excluded.provider, status='ingested'""",
                            (engine or "engine", sample, None, campaign_id, name, str(answer.get("promptText") or "")[:200], at, at,
                             estimate_tokens(text), utc_now(), speaker),
                        )
                        books.execute("insert or replace into aeo_events(event_id, campaign_id, sample_id, engine, speaker, claims_json) values(?,?,?,?,?,?)",
                                      (event_id, campaign_id, sample, engine, speaker, json.dumps(records[event_id]["claims"])))
                        books.commit()
                    finally:
                        books.close()
                memory.process_pending(timeout=120)
            finally:
                memory.close()
            touched = list(dict.fromkeys(_new_memories(self.home, before) + _changed_memories(self.home, since)))
            added = len(_new_memories(self.home, before))
            self._link_claims(touched, records)
        return {"ok": True, "answers": len(records), "memories_added": added, "memories_touched": len(touched)}

    def capture_actions(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        """What the brand did on KNWN and what followed. Each action is one memory, attested by KNWN
        (``application_observation``, speaker "KNWN") under its campaign or topic hub; a changed outcome
        ("too early" → "up 12 points") is a new version of the same memory, so its history is the
        action's progress. ``summary``: one sentence KNWN wrote from the measured outcome."""

        captured: dict[str, dict[str, Any]] = {}
        with self.write_lock:
            hubs: dict[str, str] = {}
            for action in actions[:300]:
                hub, hub_name = _action_hub(action)
                hubs[hub] = hub_name
            books = self._books()
            try:
                for hub, hub_name in hubs.items():
                    _register_project(books, (hub, hub_name, None), utc_now())
                books.commit()
            finally:
                books.close()
            since, before = utc_now(), _max_memory_rowid(self.home)
            memory = open_memory(self.home)
            try:
                for action in actions[:300]:
                    action_id = str(action.get("id") or "")[:400]
                    title = " ".join(str(action.get("title") or "").split())[:300]
                    summary = " ".join(str(action.get("summary") or "").split())[:500]
                    if not action_id or not title or not summary:
                        continue
                    hub, hub_name = _action_hub(action)
                    ref = text_key(action_id)[:16]
                    event_id = f"action:{ref}:{text_key(summary)[:12]}"
                    captured[event_id] = {"action_id": action_id, "title": title, "summary": summary, "status": str(action.get("status") or "")[:20],
                                          "live_at": str(action.get("live_at") or "")[:10] or None, "hub": hub,
                                          "outcomes": (action.get("outcomes") or [])[:20], "value": action.get("value")}
                    memory.capture(aeo_authority(self.owner), {"events": [{
                        "source_event_id": event_id, "source_class": "application_observation", "content": f"{title}. {summary}",
                        "occurred_at": utc_now(), "speaker": "KNWN", "attested": {"action_" + ref: summary},
                    }], "origin": {"project_id": hub, "project_name": hub_name, "session_id": "action:" + ref, "application": "knwn"}})
                memory.process_pending(timeout=120)
            finally:
                memory.close()
            touched = list(dict.fromkeys(_new_memories(self.home, before) + _changed_memories(self.home, since)))
            self._link_actions(touched, captured)
        return {"ok": True, "actions": len(captured), "memories_touched": len(touched)}

    def _link_actions(self, memory_ids: list[str], captured: dict[str, dict[str, Any]]) -> None:
        if not memory_ids:
            return
        connection = read_only(self.home)
        if connection is None:
            return
        try:
            marks = ",".join("?" for _ in memory_ids)
            rows = connection.execute(
                f"""select m.memory_id, m.statement, e.source_event_id, e.occurred_at
                    from memories m join memory_evidence me on me.memory_id = m.memory_id
                    join evidence e on e.evidence_id = me.evidence_id
                    where m.memory_id in ({marks}) and e.source_event_id like 'action:%'
                    order by e.occurred_at""", memory_ids).fetchall()
        finally:
            connection.close()
        books = self._books()
        try:
            for row in rows:
                record = captured.get(row["source_event_id"])
                if record is None:
                    continue
                books.execute(
                    """insert or replace into aeo_actions(memory_id, action_id, title, status, live_at, hub, outcomes_json, value_json, at)
                       values(?,?,?,?,?,?,?,?,?)""",
                    (row["memory_id"], record["action_id"], record["title"], record["status"], record["live_at"], record["hub"],
                     json.dumps(record["outcomes"]), json.dumps(record["value"]), row["occurred_at"]),
                )
                books.execute("insert or replace into quote_summary(quote_key, summary) values(?,?)",
                              (text_key(row["statement"]), f"{record['title']}: {record['summary']}"))
                books.execute("insert or replace into memory_summary(memory_id, summary, quote) values(?,?,?)",
                              (row["memory_id"], f"{record['title']}: {record['summary']}", record["summary"]))
            books.commit()
        finally:
            books.close()

    def _actions(self, memory_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not memory_ids:
            return {}
        books = self._books()
        try:
            output = {}
            for start in range(0, len(memory_ids), 500):
                chunk = memory_ids[start:start + 500]
                marks = ",".join("?" for _ in chunk)
                for row in books.execute(f"select * from aeo_actions where memory_id in ({marks})", chunk):
                    item = dict(row)
                    item["outcomes"] = json.loads(item.pop("outcomes_json") or "[]")
                    item["value"] = json.loads(item.pop("value_json") or "null")
                    output[row["memory_id"]] = item
            return output
        finally:
            books.close()

    def _link_claims(self, memory_ids: list[str], records: dict[str, dict[str, Any]]) -> None:
        if not memory_ids:
            return
        connection = read_only(self.home)
        if connection is None:
            return
        try:
            marks = ",".join("?" for _ in memory_ids)
            rows = connection.execute(
                f"""select m.memory_id, m.predicate, m.statement, e.source_event_id, e.occurred_at
                    from memories m join memory_evidence me on me.memory_id = m.memory_id
                    join evidence e on e.evidence_id = me.evidence_id
                    where m.memory_id in ({marks}) and e.source_event_id like 'answer:%'
                    order by e.occurred_at""", memory_ids).fetchall()
        finally:
            connection.close()
        books = self._books()
        try:
            for row in rows:
                record = records.get(row["source_event_id"])
                if record is None:
                    continue
                claim = record["claims"].get(row["predicate"])
                if claim is None:
                    continue
                summary = str(claim.get("summary") or f"{record['speaker']} says {claim.get('value')}")[:400]
                books.execute(
                    """insert or replace into aeo_claims(memory_id, speaker, engine, verdict, quote, summary, message_key,
                         sample_id, campaign_id, at) values(?,?,?,?,?,?,?,?,?,?)""",
                    (row["memory_id"], record["speaker"], record["engine"], claim.get("verdict"), str(claim.get("quote") or "")[:600],
                     summary, row["predicate"], record["sample"], None, row["occurred_at"]),
                )
                books.execute("insert or replace into quote_summary(quote_key, summary) values(?,?)", (text_key(row["statement"]), summary))
            books.commit()
        finally:
            books.close()

    def remove_campaign(self, campaign_id: str) -> dict[str, Any]:
        with self.write_lock:
            cards = self.memories(project=campaign_id, limit=2000)["items"]
            for card in cards:
                if card["status"] in ("active", "pending"):
                    super().forget(card["memory_id"])
            books = self._books()
            try:
                books.execute("delete from projects where project_id = ?", (campaign_id,))
                books.execute("delete from sessions where project_id = ?", (campaign_id,))
                books.commit()
            finally:
                books.close()
        return {"ok": True, "removed": len(cards)}

    def erase(self) -> None:
        shutil.rmtree(self.home, ignore_errors=True)

    # ------------------------------------------------------------------
    # reads, in AEO words
    # ------------------------------------------------------------------

    def _claims(self, memory_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not memory_ids:
            return {}
        books = self._books()
        try:
            output = {}
            for start in range(0, len(memory_ids), 500):
                chunk = memory_ids[start:start + 500]
                marks = ",".join("?" for _ in chunk)
                for row in books.execute(f"select * from aeo_claims where memory_id in ({marks})", chunk):
                    output[row["memory_id"]] = dict(row)
            return output
        finally:
            books.close()

    def _cards(self, rows: list[Any]) -> list[dict[str, Any]]:
        cards = super()._cards(rows)
        claims = self._claims([card["memory_id"] for card in cards])
        actions = self._actions([card["memory_id"] for card in cards])
        for card in cards:
            claim = claims.get(card["memory_id"])
            action = actions.get(card["memory_id"])
            card["action"] = _action_view(action) if action else None
            truth = card["source_class"] in ("owner_configuration", "owner_correction", "owner_message")
            card.update({"truth": truth, "speaker": claim["speaker"] if claim else None, "engine": claim["engine"] if claim else None,
                         "verdict": claim["verdict"] if claim else None, "message_id": claim["message_key"] if claim else None,
                         **({"speaker": "KNWN"} if card.get("action") else {})})
            if claim:
                card["statement"] = claim["summary"] or card["statement"]
                card["quote"] = claim["quote"] or card["quote"]
                card["app"] = claim["engine"] or card["app"]
                # The newest answer behind the claim, so KNWN can open it and list the pages it cited.
                card["session_id"] = claim["sample_id"] or card.get("session_id")
            elif truth:
                card["app"] = None
        return cards

    def overview(self) -> dict[str, Any]:
        base = super().overview()
        base.pop("integrations", None)
        base.pop("provider", None)
        books = self._books()
        try:
            by_verdict = {row["verdict"]: row["n"] for row in books.execute(
                "select verdict, count(*) as n from aeo_claims group by verdict")}
            action_count = books.execute("select count(distinct action_id) as n from aeo_actions").fetchone()["n"]
            engines = [dict(row) for row in books.execute(
                "select app as engine, provider as engine_label, count(*) as answers from sessions where status = 'ingested' group by app, provider order by answers desc")]
        finally:
            books.close()
        base.update({"mode": "aeo", "brand": {"name": self.brand_name, "domain": self.domain},
                     "verdicts": {verdict: int(by_verdict.get(verdict, 0)) for verdict in VERDICTS}, "engines": engines,
                     "actions": int(action_count or 0)})
        return base

    def sessions(self, *, project: str | None = None, limit: int = 300) -> dict[str, Any]:
        result = super().sessions(project=project, limit=limit)
        for item in result["items"]:
            item["engine_label"] = item.pop("provider", None) or item["app"]
            item["provider_tokens"] = None
        return result

    def graph(self, *, project: str | None = None, limit: int = 400) -> dict[str, Any]:
        result = super().graph(project=project, limit=limit)
        ids = [node["memory_id"] for node in result["nodes"] if node["type"] == "memory"]
        claims = self._claims(ids)
        actions = self._actions(ids)
        rows = {row["memory_id"]: row for row in self._rows_by_id(ids)}
        for node in result["nodes"]:
            if node["type"] != "memory":
                continue
            claim = claims.get(node["memory_id"])
            action = actions.get(node["memory_id"])
            node["action"] = _action_view(action) if action else None
            if action:
                node["label"] = action["title"][:90]
            row = rows.get(node["memory_id"])
            node["truth"] = bool(row and row["source_class"] in ("owner_configuration", "owner_correction", "owner_message"))
            node["verdict"] = claim["verdict"] if claim else None
            node["speaker"] = claim["speaker"] if claim else None
            if claim:
                node["label"] = (claim["summary"] or node["label"])[:90]
                node["app"] = claim["engine"]
            if node["truth"]:
                node["app"] = None
        return result

    def recall(self, query: str, *, project: str | None = None, limit: int = 8, log: bool = False) -> dict[str, Any]:
        result = super().recall(query, project=project, limit=limit, log=log)
        result["baseline"]["label"] = "the raw answers" + (" in this campaign" if project else "")
        return result
