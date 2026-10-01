"""Owner control: inspection, correction, suppression, erasure, and restore.

Three different operations with different receipts:

* **Correct** changes the current interpretation with evidence and history.
* **Suppress** stops normal retrieval while keeping owner-inspectable
  history. It is not erasure and its receipt says so.
* **Erase** removes stored content within an explicit boundary. It is a
  preview/commit protocol bound to an immutable request digest. Commit first
  fences the material (excluded from reads, jobs cancelled, privacy epoch
  bumped, content-free revocation tokens written), then purges evidence,
  versions, derived items, edges, entities, embeddings, full-text entries,
  working-set copies, job payloads, idempotency responses, and managed
  backups/exports, truncates the WAL, and verifies the result against the
  actual files. The receipt distinguishes what was done inside the boundary
  from copies outside it (host snapshots, provider retention, context already
  delivered to a model), which cannot be recalled.

Physical erasure from SSD media, OS swap, or host snapshots is outside what
this process controls and is never claimed.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..authority import CallerAuthority, Capability, SourceClass
from ..repositories.sqlite import (
    BACKUP_DIR,
    DB_NAME,
    EXPORT_DIR,
    LEDGER_NAME,
    SECRET_NAME,
    SQLiteReadView,
    SQLiteUnitOfWork,
    dumps,
    loads,
)
from ..semantics import ParseContext, Proposition, Target, parse_propositions
from ..temporal import canonical_in, canonical_now, canonical_timestamp
from ..utils import generate_id, stable_hash, tokenize
from .contracts import (
    ApplicabilityUpdate,
    CorrectionRequest,
    ErasePreviewRequest,
    IdempotencyConflictError,
    InvalidRequestError,
    NotFoundError,
    PermissionDeniedError,
    StaleRevisionError,
    StoreUnavailableError,
    SuppressRequest,
)
from .memories import MemoryWriter, PropositionInput, evidence_fts_text, proposition_from_row
from .recall import evidence_item, memory_item

if TYPE_CHECKING:
    from .facade import AivaMemory

ErasureExecute = Callable[[str, Iterable[Any]], Any]


def _iso_in(seconds: float) -> str:
    return canonical_in(seconds)


class Privacy:
    def __init__(self, memory: AivaMemory):
        self.memory = memory

    # ------------------------------------------------------------------
    # inspection
    # ------------------------------------------------------------------

    def _load(self, view: SQLiteReadView, authority: CallerAuthority, memory_id: str) -> Any:
        row = view.memory(authority.owner_id, memory_id)
        if row is None:
            raise NotFoundError("memory not found", details={"memory_id": memory_id})
        applicability = loads(row["applicability_json"], {})
        for project in applicability.get("project_ids") or []:
            if not authority.project_allowed(project):
                raise NotFoundError("memory not found", details={"memory_id": memory_id})
        return row

    def inspect(self, authority: CallerAuthority, memory_id: str) -> dict[str, Any]:
        authority.require(Capability.INSPECT)
        with self.memory.store.reader() as view:
            row = self._load(view, authority, memory_id)
            state = view.owner_state(authority.owner_id)
            if row["status"] == "erased":
                return {"memory_id": memory_id, "status": "erased", "content": None, "revision": state.revision, "privacy_epoch": state.privacy_epoch}
            item = memory_item(row)
            item["citations"] = self.memory.citations(view, authority.owner_id, [memory_id]).get(memory_id, [])
            relations = [
                {"relation": edge["relation"], "src_id": edge["src_id"], "dst_id": edge["dst_id"]}
                for edge in view.relations_for(authority.owner_id, [memory_id])
            ]
            lesson = view.lesson(authority.owner_id, memory_id)
            derived_from = [
                {"kind": source["source_kind"], "id": source["source_id"]} for source in view.derivation_sources(authority.owner_id, [memory_id])
            ]
            dependents = [row_["derived_id"] for row_ in view.dependents(authority.owner_id, "memory", [memory_id])]
            feedback = [
                {"kind": event["kind"], "at": event["created_at"], "task_ref": event["task_ref"]}
                for event in view.feedback_for(authority.owner_id, [memory_id])
            ]
            usage = view.usage(authority.owner_id, [f"m:{memory_id}"]).get(f"m:{memory_id}")
            return {
                "memory": item,
                "relations": relations,
                "lesson": _lesson_payload(lesson),
                "derived_from": derived_from,
                "dependents": dependents,
                "feedback": feedback,
                "usage": {"retrieved": usage["retrieved"], "included": usage["included"]} if usage else {"retrieved": 0, "included": 0},
                "revision": state.revision,
                "privacy_epoch": state.privacy_epoch,
            }

    def history(self, authority: CallerAuthority, memory_id: str) -> dict[str, Any]:
        authority.require(Capability.INSPECT)
        with self.memory.store.reader() as view:
            row = self._load(view, authority, memory_id)
            versions = view.versions(authority.owner_id, memory_id)
            events = view.version_events(authority.owner_id, [version["version_id"] for version in versions])
            state = view.owner_state(authority.owner_id)
        by_version: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            by_version.setdefault(event["version_id"], []).append(
                {"event": event["event"], "effective_at": event["effective_at"], "recorded_at": event["recorded_at"], "related_version_id": event["related_version_id"]}
            )
        output = []
        for version in versions:
            if version["erased"]:
                output.append({"version_id": version["version_id"], "seq": version["seq"], "erased": True})
                continue
            payload = loads(version["payload_json"], {})
            proposition = Proposition.from_dict(payload["proposition"])
            output.append(
                {
                    "version_id": version["version_id"],
                    "seq": version["seq"],
                    "action": version["action"],
                    "statement": proposition.statement,
                    "summary": proposition.render(),
                    "modality": proposition.modality,
                    "polarity": proposition.polarity,
                    "epistemic": payload.get("epistemic"),
                    "valid_from": version["valid_from"],
                    "valid_to": version["valid_to"],
                    "recorded_at": version["recorded_at"],
                    "source_class": version["source_class"],
                    "caused_by": version["caused_by"],
                    "events": by_version.get(version["version_id"], []),
                    "current": version["version_id"] == row["current_version_id"],
                }
            )
        return {"memory_id": memory_id, "status": row["status"], "versions": output, "revision": state.revision, "privacy_epoch": state.privacy_epoch}

    def explain(self, authority: CallerAuthority, memory_id: str) -> dict[str, Any]:
        authority.require(Capability.INSPECT)
        memory = self.memory
        with memory.store.reader() as view:
            row = self._load(view, authority, memory_id)
            state = view.owner_state(authority.owner_id)
            if row["status"] == "erased":
                return {"memory_id": memory_id, "status": "erased", "sources": [], "revision": state.revision}
            current_version = row["current_version_id"]

            def earlier(link: Any) -> bool:
                return link["version_id"] is not None and link["version_id"] != current_version

            # Evidence for the current version first; evidence that supported
            # a superseded or corrected value is kept, labelled as such.
            links = sorted(view.memory_evidence(authority.owner_id, [memory_id]), key=earlier)
            evidence = {item["evidence_id"]: item for item in view.evidence_many(authority.owner_id, [link["evidence_id"] for link in links])}
            sources = []
            seen = set()
            for link in links:
                if link["evidence_id"] in seen:
                    continue
                seen.add(link["evidence_id"])
                role = "supported_earlier_version" if earlier(link) else link["role"]
                source = evidence.get(link["evidence_id"])
                if source is None or source["content_state"] == "erased":
                    sources.append({"evidence_id": link["evidence_id"], "status": "erased", "content": None, "role": role})
                    continue
                quote = None
                if link["span_start"] >= 0 and source["content"]:
                    quote = source["content"][link["span_start"] : link["span_end"]]
                sources.append(
                    {
                        **evidence_item(source),
                        "role": role,
                        "quote": quote,
                        "span": [link["span_start"], link["span_end"]] if link["span_start"] >= 0 else None,
                        "provenance_root": link["provenance_root"],
                        "claim_type": "direct_observation" if source["source_class"] == SourceClass.APPLICATION_OBSERVATION.value and loads(source["attested_json"], {}) else "source_claim",
                    }
                )
            admission = [
                {"evidence_id": entry["evidence_id"], "decision": entry["decision"], "reason_codes": loads(entry["reason_codes_json"], []), "kind": entry["kind"]}
                for entry in view.admission_for(authority.owner_id, list(seen))
            ]
            derived_from = []
            for source in view.derivation_sources(authority.owner_id, [memory_id]):
                status = None
                if source["source_kind"] == "evidence":
                    found = view.evidence(authority.owner_id, source["source_id"])
                    status = None if found is None else found["status"]
                elif source["source_kind"] == "memory":
                    found = view.memory(authority.owner_id, source["source_id"])
                    status = None if found is None else found["status"]
                else:
                    status = "recorded"
                derived_from.append({"kind": source["source_kind"], "id": source["source_id"], "status": status or "erased"})
            versions = view.versions(authority.owner_id, memory_id)
            extra = loads(row["extra_json"], {})
        epistemic = row["epistemic"]
        nature = {
            "claim": "claim made by the cited source",
            "confirmed": "stated or confirmed by the owner",
            "observation": "observation attested by an application adapter",
            "inference": "inference derived from other memories or evidence",
            "hypothesis": "hypothesis kept visibly uncertain",
            "disputed": "disputed: competing claims exist and need clarification",
            "retracted": "retracted",
        }.get(epistemic, epistemic)
        return {
            "memory": memory_item(row),
            "nature": {"epistemic": epistemic, "description": nature, "derived": bool(derived_from)},
            "sources": sources,
            "derived_from": derived_from,
            "admission": admission,
            "reconciliation": {
                "version_actions": [version["action"] for version in versions],
                "admission_reasons": extra.get("admission_reasons", []),
                "established_by": row["established_by"],
                "established_at": row["established_at"],
                "support_roots": row["support_roots"],
            },
            "limits": [
                "a matching quote shows attribution, not that the claim is true",
                "repeated retrieval is not additional evidence",
            ],
            "revision": state.revision,
            "privacy_epoch": state.privacy_epoch,
        }

    # ------------------------------------------------------------------
    # correction and applicability
    # ------------------------------------------------------------------

    def correct(self, authority: CallerAuthority, request: CorrectionRequest | dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        authority.require(Capability.CORRECT)
        if not isinstance(request, CorrectionRequest):
            request = CorrectionRequest.from_dict(request)
        memory = self.memory
        owner = authority.owner_id
        digest = stable_hash("correct", request.__dict__)
        now = canonical_now()
        source_event_id = request.source_event_id or f"correction:{request.memory_id}:{stable_hash(request.statement, now)[:12]}"
        evidence_id = "ev_" + hmac.new(memory.store.secret, f"evidence\x00{owner}\x00{source_event_id}".encode(), hashlib.sha256).hexdigest()[:24]

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            replay = _idempotency_check(uow, authority, "correct", idempotency_key, digest)
            if replay is not None:
                return replay
            row = uow.memory(owner, request.memory_id)
            if row is None or row["status"] == "erased":
                raise NotFoundError("memory not found", details={"memory_id": request.memory_id})
            _check_projects(authority, row)
            if request.expected_revision is not None and int(row["memory_revision"]) != request.expected_revision:
                raise StaleRevisionError(
                    "memory changed since it was read",
                    details={"memory_revision": row["memory_revision"], "expected_revision": request.expected_revision},
                )
            previous = proposition_from_row(uow.row("SELECT payload_json FROM memory_versions WHERE version_id = ?", (row["current_version_id"],)))
            proposition = _corrected_proposition(previous, request.statement, row)
            writer = MemoryWriter(uow, owner, generation_id=(memory.embedding_generation() or {}).get("generation_id"), now=now)
            rowid = uow.insert(
                "evidence",
                {
                    "evidence_id": evidence_id,
                    "owner_id": owner,
                    "source_event_id": source_event_id,
                    "caller_id": authority.principal_id,
                    "source_class": SourceClass.OWNER_CORRECTION.value,
                    "speaker": "owner",
                    "occurred_at": now,
                    "ingested_at": now,
                    "content": request.statement,
                    "content_hash": hashlib.sha256(request.statement.encode("utf-8")).hexdigest(),
                    "content_state": "original",
                    "modality": "text",
                    "retention_policy": "standard",
                    "provenance_roots_json": dumps([evidence_id]),
                    "trust": "user_stated",
                    "status": "active",
                    "ingest_revision": writer.revision,
                },
            )
            uow.index_text("evidence_fts", rowid, evidence_fts_text(uow.store.owner_token(owner), request.statement, "owner"))
            item = PropositionInput(
                proposition=proposition,
                source_class=SourceClass.OWNER_CORRECTION.value,
                trust="user_stated",
                occurred_at=now,
                epistemic="confirmed",
                evidence_id=evidence_id,
                provenance_roots=frozenset({evidence_id}),
                spans=[{"start": 0, "end": len(request.statement)}],
                kind_override=row["kind"] if row["kind"] in ("identity", "lesson", "episode_summary") else None,
                extra={"valid_from": request.valid_from or row["valid_from"], "correction_reason": request.reason},
                caused_by=evidence_id,
            )
            writer._new_version(row, item, action="correct", effective_from=request.valid_from or row["valid_from"],
                                close_previous=False, retract_previous=True, epistemic="confirmed")
            if row["status"] == "superseded":
                uow.update("memories", {"status": "active"}, "owner_id = ? AND memory_id = ?", (owner, request.memory_id))
            resolved = []
            for edge in uow.relations_for(owner, [request.memory_id], "conflicts_with"):
                other_id = edge["dst_id"] if edge["src_id"] == request.memory_id else edge["src_id"]
                other = uow.memory(owner, other_id)
                if other is not None and other["status"] in ("active", "pending") and other_id not in resolved:
                    writer._close(other, effective_at=now, reason="memory.superseded")
                    resolved.append(other_id)
            uow.execute("DELETE FROM relations WHERE owner_id = ? AND relation = 'conflicts_with' AND (src_id = ? OR dst_id = ?)", (owner, request.memory_id, request.memory_id))
            stale = memory.learning.mark_dependents_stale(uow, owner, source_kind="memory", source_ids=[request.memory_id], reason="source_corrected")
            working_sets = int(uow.scalar("SELECT count(*) FROM working_set_entries WHERE owner_id = ? AND ref_id = ?", (owner, request.memory_id)) or 0)
            pending = int(uow.scalar("SELECT count(*) FROM jobs WHERE owner_id = ? AND kind = 'extract' AND status IN ('pending','leased')", (owner,)) or 0)
            writer.flush_changes()
            current = uow.memory(owner, request.memory_id)
            result = {
                "memory_id": request.memory_id,
                "outcome": "corrected",
                "revision": writer.revision,
                "memory_revision": current["memory_revision"],
                "version_id": current["current_version_id"],
                "memory": memory_item(current),
                "affected": {
                    "derived_marked_stale": stale,
                    "working_set_references": working_sets,
                    "conflicts_resolved": resolved,
                    "pending_extraction_jobs_will_reconcile": pending,
                    "unrelated_evidence_erased": 0,
                },
            }
            _idempotency_store(uow, authority, "correct", idempotency_key, digest, result)
            return result

        return memory.store_write(unit, label="correct")

    def update_applicability(self, authority: CallerAuthority, request: ApplicabilityUpdate | dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        authority.require(Capability.CORRECT)
        if not isinstance(request, ApplicabilityUpdate):
            request = ApplicabilityUpdate.from_dict(request)
        for project in request.project_ids:
            if not authority.project_allowed(project):
                raise PermissionDeniedError(f"caller may not access project {project!r}")
        memory = self.memory
        owner = authority.owner_id
        digest = stable_hash("applicability", request.__dict__)

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            replay = _idempotency_check(uow, authority, "applicability.update", idempotency_key, digest)
            if replay is not None:
                return replay
            row = uow.memory(owner, request.memory_id)
            if row is None or row["status"] == "erased":
                raise NotFoundError("memory not found", details={"memory_id": request.memory_id})
            _check_projects(authority, row)
            if request.expected_revision is not None and int(row["memory_revision"]) != request.expected_revision:
                raise StaleRevisionError("memory changed since it was read", details={"memory_revision": row["memory_revision"]})
            previous = proposition_from_row(uow.row("SELECT payload_json FROM memory_versions WHERE version_id = ?", (row["current_version_id"],)))
            from dataclasses import replace

            applicability = replace(
                previous.applicability,
                scope=request.scope,
                project_ids=tuple(request.project_ids) if request.scope == "project" else (),
                project_names=(),
                activity_id=request.activity_id if request.scope == "activity" else None,
                session_id=request.session_id if request.scope == "session" else None,
                valid_to=request.valid_to or previous.applicability.valid_to,
                explicit=True,
                resolved=True,
            )
            proposition = replace(previous, applicability=applicability, interpretation=previous.interpretation)
            writer = MemoryWriter(uow, owner, generation_id=(memory.embedding_generation() or {}).get("generation_id"))
            item = PropositionInput(
                proposition=proposition,
                source_class=SourceClass.OWNER_CORRECTION.value,
                trust=row["trust"],
                occurred_at=writer.now,
                epistemic=row["epistemic"],
                kind_override=row["kind"] if row["kind"] in ("identity", "lesson", "episode_summary") else None,
                extra={"valid_from": row["valid_from"], "applicability_reason": request.reason},
                caused_by=f"applicability:{request.memory_id}",
            )
            writer._new_version(row, item, action="narrow", effective_from=row["valid_from"], close_previous=False, retract_previous=True, epistemic=row["epistemic"])
            uow.execute("DELETE FROM working_set_entries WHERE owner_id = ? AND ref_id = ? AND activity_id NOT IN (SELECT activity_id FROM working_sets WHERE owner_id = ? AND (project_id IS NULL OR ? = 'personal' OR project_id IN (SELECT value FROM json_each(?))))",
                        (owner, request.memory_id, owner, request.scope, dumps(list(request.project_ids))))
            writer.flush_changes()
            current = uow.memory(owner, request.memory_id)
            result = {
                "memory_id": request.memory_id,
                "outcome": "applicability_updated",
                "revision": writer.revision,
                "memory_revision": current["memory_revision"],
                "applicability": loads(current["applicability_json"], {}),
            }
            _idempotency_store(uow, authority, "applicability.update", idempotency_key, digest, result)
            return result

        return memory.store_write(unit, label="applicability.update")

    # ------------------------------------------------------------------
    # suppression
    # ------------------------------------------------------------------

    def suppress(self, authority: CallerAuthority, request: SuppressRequest | dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        authority.require(Capability.SUPPRESS)
        if not isinstance(request, SuppressRequest):
            request = SuppressRequest.from_dict(request)
        memory = self.memory
        owner = authority.owner_id
        digest = stable_hash("suppress", request.__dict__)

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            replay = _idempotency_check(uow, authority, "suppress", idempotency_key, digest)
            if replay is not None:
                return replay
            writer = MemoryWriter(uow, owner, generation_id=(memory.embedding_generation() or {}).get("generation_id"))
            memory_ids = list(request.memory_ids)
            evidence_ids = list(request.evidence_ids)
            for evidence_id in evidence_ids:
                row = uow.evidence(owner, evidence_id)
                if row is None or row["status"] == "erased":
                    raise NotFoundError("evidence not found", details={"evidence_id": evidence_id})
                uow.update("evidence", {"status": "active" if request.restore else "suppressed"}, "owner_id = ? AND evidence_id = ?", (owner, evidence_id))
                for link in uow.memories_citing(owner, [evidence_id]):
                    others = uow.rows(
                        "SELECT DISTINCT e.evidence_id FROM memory_evidence l JOIN evidence e ON e.evidence_id = l.evidence_id "
                        "WHERE l.memory_id = ? AND l.role = 'support' AND e.status = 'active' AND e.evidence_id != ?",
                        (link["memory_id"], evidence_id),
                    )
                    if not others and link["memory_id"] not in memory_ids:
                        memory_ids.append(link["memory_id"])
            changed = []
            for memory_id in dict.fromkeys(memory_ids):
                row = uow.memory(owner, memory_id)
                if row is None or row["status"] == "erased":
                    raise NotFoundError("memory not found", details={"memory_id": memory_id})
                _check_projects(authority, row)
                if request.restore:
                    if row["status"] != "suppressed":
                        continue
                    uow.update("memories", {"status": "active"}, "owner_id = ? AND memory_id = ?", (owner, memory_id))
                    writer.refresh_projection(memory_id)
                    writer._mark("memory.unsuppressed", memory_id)
                else:
                    uow.update(
                        "memories",
                        {"status": "suppressed", "required": 0, "revision": writer.revision, "memory_revision": int(row["memory_revision"]) + 1, "updated_at": writer.now},
                        "owner_id = ? AND memory_id = ?",
                        (owner, memory_id),
                    )
                    if row["current_version_id"]:
                        writer._event(row["current_version_id"], "suppressed", related=None, effective_at=writer.now)
                    uow.execute("DELETE FROM working_set_entries WHERE owner_id = ? AND ref_id = ?", (owner, memory_id))
                    writer._mark("memory.suppressed", memory_id)
                changed.append(memory_id)
            stale = []
            if not request.restore:
                stale = memory.learning.mark_dependents_stale(uow, owner, source_kind="memory", source_ids=changed, reason="source_suppressed")
                stale += memory.learning.mark_dependents_stale(uow, owner, source_kind="evidence", source_ids=evidence_ids, reason="source_suppressed")
            if evidence_ids:
                writer._mark("source.suppressed" if not request.restore else "source.unsuppressed", ",".join(evidence_ids))
            writer.flush_changes()
            result = {
                "operation": "unsuppress" if request.restore else "suppress",
                "memory_ids": changed,
                "evidence_ids": evidence_ids,
                "derived_marked_stale": stale,
                "retained": [] if request.restore else ["evidence content", "memory versions", "full-text and vector entries", "owner-inspectable history"],
                "note": None
                if request.restore
                else "Suppression is not erasure: it stops normal retrieval only. Content remains stored and owner-inspectable; use erase.preview and erase.commit to remove it.",
                "revision": writer.revision,
            }
            _idempotency_store(uow, authority, "suppress", idempotency_key, digest, result)
            return result

        result = memory.store_write(unit, label="suppress")
        memory.invalidate_caches(owner)
        return result

    # ------------------------------------------------------------------
    # erasure
    # ------------------------------------------------------------------

    def _resolve_targets(self, view: SQLiteReadView, owner: str, request: ErasePreviewRequest) -> dict[str, Any]:
        kind, value = next(iter(request.boundary.items()))
        evidence_ids: set[str] = set()
        memory_ids: set[str] = set()
        episode_ids: set[str] = set()
        project_scope: str | None = None
        session_scope: str | None = None
        everything = False
        if kind == "memory_ids":
            for memory_id in value:
                row = view.memory(owner, memory_id)
                if row is None:
                    raise NotFoundError("memory not found", details={"memory_id": memory_id})
                memory_ids.add(memory_id)
        elif kind in ("evidence_ids", "source_event_ids"):
            for identifier in value:
                row = view.evidence(owner, identifier) if kind == "evidence_ids" else view.evidence_by_source_event(owner, identifier)
                if row is None:
                    raise NotFoundError("evidence not found", details={kind: identifier})
                evidence_ids.add(row["evidence_id"])
        elif kind == "episode_id":
            episode = view.episode(owner, value)
            if episode is None:
                raise NotFoundError("episode not found", details={"episode_id": value})
            episode_ids.add(value)
            evidence_ids.update(row["evidence_id"] for row in view.rows("SELECT evidence_id FROM evidence WHERE owner_id = ? AND episode_id = ?", (owner, value)))
        elif kind == "session_id":
            session_scope = value
            evidence_ids.update(row["evidence_id"] for row in view.rows("SELECT evidence_id FROM evidence WHERE owner_id = ? AND session_id = ?", (owner, value)))
            memory_ids.update(row["memory_id"] for row in view.rows("SELECT memory_id FROM memories WHERE owner_id = ? AND scope_kind = 'session' AND scope_ref = ?", (owner, value)))
            episode_ids.update(row["episode_id"] for row in view.rows("SELECT episode_id FROM episodes WHERE owner_id = ? AND session_id = ?", (owner, value)))
        elif kind == "project_id":
            project_scope = value
            evidence_ids.update(row["evidence_id"] for row in view.rows("SELECT evidence_id FROM evidence WHERE owner_id = ? AND project_id = ?", (owner, value)))
            memory_ids.update(
                row["memory_id"]
                for row in view.rows(
                    "SELECT m.memory_id FROM memories m JOIN memory_applicability a ON a.memory_rowid = m.rowid "
                    "WHERE m.owner_id = ? AND a.scope_kind = 'project' AND a.scope_ref = ?",
                    (owner, value),
                )
            )
            episode_ids.update(row["episode_id"] for row in view.rows("SELECT episode_id FROM episodes WHERE owner_id = ? AND project_id = ?", (owner, value)))
        elif kind == "time_range":
            evidence_ids.update(
                row["evidence_id"]
                for row in view.rows(
                    "SELECT evidence_id FROM evidence WHERE owner_id = ? AND occurred_at >= ? AND occurred_at < ?",
                    (owner, canonical_timestamp(value["start"]), canonical_timestamp(value["end"])),
                )
            )
        elif kind == "all":
            everything = True
            evidence_ids.update(row["evidence_id"] for row in view.rows("SELECT evidence_id FROM evidence WHERE owner_id = ?", (owner,)))
            memory_ids.update(row["memory_id"] for row in view.rows("SELECT memory_id FROM memories WHERE owner_id = ?", (owner,)))
            episode_ids.update(row["episode_id"] for row in view.rows("SELECT episode_id FROM episodes WHERE owner_id = ?", (owner,)))
        shared_evidence: set[str] = set()
        other_affected: set[str] = set()
        redactions: dict[str, list[tuple[int, int]]] = {}
        unredactable: set[str] = set()
        # Evidence behind targeted memories: exclusive evidence goes with the
        # memory; shared evidence follows the explicit shared-evidence policy.
        if memory_ids:
            links = view.memory_evidence(owner, sorted(memory_ids))
            for evidence_id in {link["evidence_id"] for link in links}:
                citing = {row["memory_id"] for row in view.memories_citing(owner, [evidence_id])}
                others = citing - memory_ids
                live_others = [row for row in view.memories(owner, sorted(others)) if row["status"] != "erased"]
                if live_others:
                    shared_evidence.add(evidence_id)
                    if request.shared_evidence == "whole_source":
                        evidence_ids.add(evidence_id)
                        other_affected.update(row["memory_id"] for row in live_others)
                    elif request.shared_evidence == "partial_redaction":
                        spans = sorted(
                            {
                                (int(link["span_start"]), int(link["span_end"]))
                                for link in links
                                if link["evidence_id"] == evidence_id and int(link["span_start"]) >= 0
                            }
                        )
                        if spans:
                            redactions[evidence_id] = spans
                        else:
                            unredactable.add(evidence_id)
                else:
                    evidence_ids.add(evidence_id)
        # Memories that depend only on targeted evidence are derived from it.
        if evidence_ids:
            for link in view.memories_citing(owner, sorted(evidence_ids)):
                if link["memory_id"] in memory_ids:
                    continue
                support = {
                    row["evidence_id"]
                    for row in view.rows(
                        "SELECT evidence_id FROM memory_evidence WHERE owner_id = ? AND memory_id = ? AND role IN ('support', 'restatement')",
                        (owner, link["memory_id"]),
                    )
                }
                if support <= evidence_ids:
                    memory_ids.add(link["memory_id"])
                else:
                    other_affected.add(link["memory_id"])
        derived_erase: set[str] = set()
        derived_stale: set[str] = set()
        if request.include_derived:
            frontier = set(memory_ids)
            for _ in range(5):
                dependents = {
                    row["derived_id"]
                    for row in [*view.dependents(owner, "memory", sorted(frontier)), *view.dependents(owner, "evidence", sorted(evidence_ids))]
                }
                dependents -= memory_ids | derived_erase
                if not dependents:
                    break
                frontier = set()
                quoting = {
                    row["memory_id"]
                    for row in view.memories(owner, sorted(dependents))
                    if row["kind"] in QUOTING_DERIVATIONS
                }
                for derived_id in dependents:
                    sources = view.derivation_sources(owner, [derived_id])
                    if derived_id in quoting and any(
                        source["source_kind"] == "evidence" and source["source_id"] in evidence_ids for source in sources
                    ):
                        # A summary quotes its evidence: it cannot outlive an
                        # erased source, even if other sources remain. The
                        # episode is summarized again from what is left.
                        derived_erase.add(derived_id)
                        frontier.add(derived_id)
                        continue
                    remaining = [
                        source
                        for source in sources
                        if not (
                            (source["source_kind"] == "evidence" and source["source_id"] in evidence_ids)
                            or (source["source_kind"] == "memory" and source["source_id"] in memory_ids | derived_erase)
                        )
                        and source["source_kind"] != "attempt"
                    ]
                    if not remaining:
                        derived_erase.add(derived_id)
                        frontier.add(derived_id)
                    else:
                        derived_stale.add(derived_id)
        memory_ids |= derived_erase
        other_affected -= memory_ids
        return {
            "kind": kind,
            "evidence_ids": sorted(evidence_ids),
            "memory_ids": sorted(memory_ids),
            "episode_ids": sorted(episode_ids),
            "derived_erased": sorted(derived_erase),
            "derived_stale": sorted(derived_stale - memory_ids),
            "shared_evidence": sorted(shared_evidence),
            "partial_redactions": {key: [list(span) for span in value] for key, value in redactions.items()},
            "unredactable_shared_evidence": sorted(unredactable),
            "other_memories_losing_support": sorted(other_affected),
            "project_scope": project_scope,
            "session_scope": session_scope,
            "everything": everything,
        }

    def _counts(self, view: SQLiteReadView, owner: str, targets: dict[str, Any]) -> dict[str, int]:
        evidence_ids = targets["evidence_ids"]
        memory_ids = targets["memory_ids"]

        def count(sql: str, ids: list[str]) -> int:
            if not ids:
                return 0
            marks = ",".join("?" * len(ids))
            return int(view.scalar(sql.format(marks=marks), (owner, *ids)) or 0)

        earliest = view.scalar(
            f"SELECT min(ingested_at) FROM evidence WHERE owner_id = ? AND evidence_id IN ({','.join('?' * len(evidence_ids)) or 'NULL'})",
            (owner, *evidence_ids),
        )
        backups = [row for row in view.backups() if row["status"] == "active" and (earliest is None or row["created_at"] >= earliest)]
        return {
            "evidence": len(evidence_ids),
            "memories": len(memory_ids),
            "versions": count("SELECT count(*) FROM memory_versions WHERE owner_id = ? AND memory_id IN ({marks})", memory_ids),
            "embeddings": count(
                "SELECT count(*) FROM embeddings e JOIN memories m ON m.rowid = e.item_rowid AND e.item_kind = 'memory' WHERE m.owner_id = ? AND m.memory_id IN ({marks})",
                memory_ids,
            )
            + count(
                "SELECT count(*) FROM embeddings e JOIN evidence v ON v.rowid = e.item_rowid AND e.item_kind = 'evidence' WHERE v.owner_id = ? AND v.evidence_id IN ({marks})",
                evidence_ids,
            ),
            "relations": count("SELECT count(*) FROM relations WHERE owner_id = ? AND src_id IN ({marks})", memory_ids)
            + count("SELECT count(*) FROM relations WHERE owner_id = ? AND dst_id IN ({marks})", memory_ids),
            "working_set_entries": count("SELECT count(*) FROM working_set_entries WHERE owner_id = ? AND ref_id IN ({marks})", memory_ids),
            "managed_backups": len(backups),
            "episodes": len(targets["episode_ids"]),
        }

    def erase_preview(self, authority: CallerAuthority, request: ErasePreviewRequest | dict[str, Any]) -> dict[str, Any]:
        authority.require(Capability.ERASE)
        if not isinstance(request, ErasePreviewRequest):
            request = ErasePreviewRequest.from_dict(request)
        if request.broad:
            authority.require(Capability.ERASE_BROAD)
        boundary_kind = next(iter(request.boundary))
        if boundary_kind == "project_id" and not authority.project_allowed(request.boundary["project_id"]):
            raise PermissionDeniedError("caller may not erase that project")
        memory = self.memory
        owner = authority.owner_id
        with memory.store.reader() as view:
            targets = self._resolve_targets(view, owner, request)
            counts = self._counts(view, owner, targets)
            state = view.owner_state(owner)
        request_id = generate_id("erase")
        expires_at = _iso_in(memory.config.erasure_preview_ttl_seconds)
        digest = stable_hash(
            "erasure-request-v1",
            owner,
            request_id,
            request.boundary,
            request.shared_evidence,
            request.include_derived,
            targets["evidence_ids"],
            targets["memory_ids"],
            expires_at,
        )
        audit_id = generate_id("aud")

        def unit(uow: SQLiteUnitOfWork) -> None:
            uow.ensure_owner(owner)
            uow.insert(
                "erasure_requests",
                {
                    "request_id": request_id,
                    "owner_id": owner,
                    "digest": digest,
                    "boundary_json": dumps({"boundary": request.boundary, "shared_evidence": request.shared_evidence, "include_derived": request.include_derived}),
                    "targets_json": dumps({key: targets[key] for key in ("evidence_ids", "memory_ids", "episode_ids")}),
                    "status": "previewed",
                    "requested_by": authority.principal_id,
                    "created_at": canonical_now(),
                    "expires_at": expires_at,
                    "audit_id": audit_id,
                },
            )

        memory.store_write(unit, label="erase.preview")
        return {
            "request_id": request_id,
            "digest": digest,
            "expires_at": expires_at,
            "boundary": request.boundary,
            "shared_evidence_policy": request.shared_evidence,
            "counts": counts,
            "targets": {key: targets[key] for key in ("evidence_ids", "memory_ids", "episode_ids", "derived_erased")},
            "derived_to_revalidate": targets["derived_stale"],
            "shared_evidence": targets["shared_evidence"],
            "partial_redactions": {key: len(value) for key, value in targets["partial_redactions"].items()},
            "unredactable_shared_evidence": targets["unredactable_shared_evidence"],
            "other_memories_losing_support": targets["other_memories_losing_support"],
            "outside_boundary": self._outside_boundary(),
            "note": "Commit with erase.commit(request_id, digest) before expires_at. Broad boundaries require memory.erase.broad.",
            "revision": state.revision,
            "privacy_epoch": state.privacy_epoch,
        }

    def _outside_boundary(self) -> list[dict[str, Any]]:
        declared = [dict(item, managed=False) for item in self.memory.config.external_retention]
        return [
            *declared,
            {
                "system": "delivered_model_context",
                "description": "Context already delivered to a model provider cannot be recalled by memory erasure.",
                "managed": False,
                "required_action": "Apply the provider's own retention or deletion controls if needed.",
            },
            {
                "system": "source_systems",
                "description": "Source emails, files, or chats outside the memory store are not deleted by erasing their memory copies.",
                "managed": False,
                "required_action": "Delete them in the source application if intended.",
            },
        ]

    def erase_commit(self, authority: CallerAuthority, request_id: str, digest: str) -> dict[str, Any]:
        authority.require(Capability.ERASE)
        memory = self.memory
        owner = authority.owner_id
        with memory.store.reader() as view:
            row = view.erasure_request(owner, request_id)
            if row is None:
                raise NotFoundError("erasure request not found", details={"request_id": request_id})
        if row["status"] != "previewed":
            if row["status"] in ("complete", "incomplete"):
                return loads(row["receipt_json"], {})
            raise InvalidRequestError(f"erasure request is {row['status']}")
        if not hmac.compare_digest(str(row["digest"]), str(digest)):
            raise PermissionDeniedError("erasure digest does not match the previewed request")
        if row["expires_at"] < canonical_now():
            raise InvalidRequestError("erasure preview expired; preview again", details={"expired_at": row["expires_at"]})
        stored = loads(row["boundary_json"], {})
        request = ErasePreviewRequest(boundary=stored["boundary"], shared_evidence=stored["shared_evidence"], include_derived=stored["include_derived"])
        if request.broad:
            authority.require(Capability.ERASE_BROAD)
        with memory.store.reader() as view:
            targets = self._resolve_targets(view, owner, request)
            previewed = loads(row["targets_json"], {})
            targets["evidence_ids"] = sorted(set(targets["evidence_ids"]) | set(previewed.get("evidence_ids", [])))
            targets["memory_ids"] = sorted(set(targets["memory_ids"]) | set(previewed.get("memory_ids", [])))
            probes = self._probes(view, owner, targets)
            vocabulary = self._vocab_baseline(view, owner, targets)
        return self._execute_erasure(owner, request_id, row["audit_id"], request, targets, probes, vocabulary)

    def _probes(self, view: SQLiteReadView, owner: str, targets: dict[str, Any]) -> list[str]:
        """Distinctive strings used to verify the files no longer contain
        erased content. They exist only in memory during the operation."""

        probes: list[str] = []
        for row in view.evidence_many(owner, targets["evidence_ids"]):
            content = row["content"] or ""
            if len(content) >= 12:
                probes.append(content)
                probes.extend(content[index : index + 24] for index in range(0, max(len(content) - 24, 1), 24) if len(content[index : index + 24]) >= 16)
        for row in view.memories(owner, targets["memory_ids"]):
            if len(row["statement"] or "") >= 12:
                probes.append(row["statement"])
            for version in view.versions(owner, row["memory_id"]):
                statement = (loads(version["payload_json"], {}).get("proposition") or {}).get("statement") or ""
                if len(statement) >= 12:
                    probes.append(statement)
        for evidence_id, spans in targets.get("partial_redactions", {}).items():
            row = view.evidence(owner, evidence_id)
            content = (row["content"] or "") if row is not None else ""
            for start, end in spans:
                if end - start >= 12:
                    probes.append(content[start:end])
        return list(dict.fromkeys(probes))[:2000]

    def _vocab_baseline(self, view: SQLiteReadView, owner: str, targets: dict[str, Any]) -> dict[str, Any]:
        tokens: set[str] = set()
        for row in view.evidence_many(owner, targets["evidence_ids"]):
            tokens.update(token for token in tokenize(row["content"] or "") if len(token) >= 5)
        for row in view.memories(owner, targets["memory_ids"]):
            tokens.update(token for token in tokenize(row["statement"] or "") if len(token) >= 5)
        return {"tokens": sorted(tokens)[:500]}

    def _execute_erasure(
        self,
        owner: str,
        request_id: str,
        audit_id: str,
        request: ErasePreviewRequest,
        targets: dict[str, Any],
        probes: list[str],
        vocabulary: dict[str, Any],
    ) -> dict[str, Any]:
        memory = self.memory
        store = memory.store
        evidence_ids = targets["evidence_ids"]
        memory_ids = targets["memory_ids"]
        started = time.monotonic()

        # Phase 1: fence. After this commit no read, job, cache, or replay can
        # surface the targets, even if the purge below is interrupted.
        def fence(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            epoch = uow.bump_privacy_epoch(owner)
            revision = uow.bump_revision(owner)
            tokens = []
            for row in uow.evidence_many(owner, evidence_ids):
                tokens.append(("source_event", row["source_event_id"]))
                tokens.append(("evidence", row["evidence_id"]))
                if row["content_hash"]:
                    tokens.append(("content", row["content_hash"]))
                uow.update("evidence", {"status": "erased"}, "owner_id = ? AND evidence_id = ?", (owner, row["evidence_id"]))
                uow.unindex_text("evidence_fts", int(row["rowid"]))
                deleted = uow.execute(
                    "DELETE FROM embeddings WHERE owner_id = ? AND item_kind = 'evidence' AND item_rowid = ?", (owner, int(row["rowid"]))
                ).rowcount
                if deleted:
                    uow.log_index(owner, generation_id=None, item_kind="evidence", item_rowid=int(row["rowid"]), op="delete")
            for row in uow.memories(owner, memory_ids):
                tokens.append(("memory", row["memory_id"]))
                uow.update("memories", {"status": "erased", "required": 0}, "owner_id = ? AND memory_id = ?", (owner, row["memory_id"]))
                uow.unindex_text("memory_fts", int(row["rowid"]))
                deleted = uow.execute(
                    "DELETE FROM embeddings WHERE owner_id = ? AND item_kind = 'memory' AND item_rowid = ?", (owner, int(row["rowid"]))
                ).rowcount
                if deleted:
                    uow.log_index(owner, generation_id=None, item_kind="memory", item_rowid=int(row["rowid"]), op="delete")
                uow.execute("DELETE FROM working_set_entries WHERE owner_id = ? AND ref_id = ?", (owner, row["memory_id"]))
            for evidence_id, spans in targets.get("partial_redactions", {}).items():
                row = uow.evidence(owner, evidence_id)
                if row is None or not row["content"]:
                    continue
                tokens.append(("content", row["content_hash"]))
                content = redact_spans(row["content"], spans)
                redactions = loads(row["redactions_json"], {})
                redactions["erased_spans"] = int(redactions.get("erased_spans", 0)) + len(spans)
                uow.update(
                    "evidence",
                    {
                        "content": content,
                        "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                        "content_state": "redacted",
                        "redactions_json": dumps(redactions),
                    },
                    "owner_id = ? AND evidence_id = ?",
                    (owner, evidence_id),
                )
                uow.index_text("evidence_fts", int(row["rowid"]), evidence_fts_text(store.owner_token(owner), content, row["speaker"]))
                if uow.execute("DELETE FROM embeddings WHERE owner_id = ? AND item_kind = 'evidence' AND item_rowid = ?", (owner, int(row["rowid"]))).rowcount:
                    uow.log_index(owner, generation_id=None, item_kind="evidence", item_rowid=int(row["rowid"]), op="delete")
            cancelled = memory.jobs.cancel_for_evidence(uow, owner, set(evidence_ids), "source_erased")
            now = canonical_now()
            for kind, value in tokens:
                token = store.revocation_token(owner, kind, value)
                uow.execute(
                    "INSERT OR IGNORE INTO revocations(token, owner_id, kind, privacy_epoch, audit_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (token, owner, kind, epoch, audit_id, now),
                )
            for other in targets["other_memories_losing_support"]:
                uow.execute(
                    f"DELETE FROM memory_evidence WHERE owner_id = ? AND memory_id = ? AND evidence_id IN ({','.join('?' * len(evidence_ids)) or 'NULL'})",
                    (owner, other, *evidence_ids),
                )
            stale = memory.learning.mark_dependents_stale(uow, owner, source_kind="memory", source_ids=[m for m in memory_ids], reason="source_erased")
            stale += memory.learning.mark_dependents_stale(uow, owner, source_kind="evidence", source_ids=evidence_ids, reason="source_erased")
            if memory_ids:
                uow.add_change(owner, reason="memory.erased", changed_ids=memory_ids, scope={})
            if evidence_ids:
                uow.add_change(owner, reason="source.erased", changed_ids=evidence_ids, scope={})
            uow.update("erasure_requests", {"status": "fenced", "committed_at": now}, "request_id = ?", (request_id,))
            return {"privacy_epoch": epoch, "revision": revision, "tokens": [(kind, store.revocation_token(owner, kind, value)) for kind, value in tokens], "cancelled_jobs": cancelled, "stale": stale}

        fenced = memory.store_write(fence, label="erase.fence")
        memory.invalidate_caches(owner)
        self._append_ledger(owner, fenced["tokens"], fenced["privacy_epoch"], audit_id)

        # Phase 2: purge content from the active store.
        def purge(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            purged = purge_targets(
                uow.execute,
                owner,
                evidence_ids=evidence_ids,
                memory_ids=memory_ids,
                episode_ids=targets["episode_ids"],
                shared_redactions={},
                everything=targets["everything"],
                project_scope=targets["project_scope"],
            )
            uow.update("erasure_requests", {"status": "purging"}, "request_id = ?", (request_id,))
            return purged

        purged = memory.store_write(purge, label="erase.purge")
        checkpoint = {}
        for _ in range(5):
            checkpoint = store.checkpoint("TRUNCATE")
            if not checkpoint.get("busy") and checkpoint.get("wal_bytes", 1) == 0:
                break
            time.sleep(0.05)
        backups = self._purge_backups(owner, evidence_ids, memory_ids, targets)
        verification = self._verify(probes, vocabulary, owner, backups)
        outside = self._outside_boundary()
        declared_external = [item for item in outside if item.get("system") not in ("delivered_model_context", "source_systems")]
        in_boundary_ok = (
            verification["file_residue"] == []
            and verification["term_residue"] == []
            and verification["fts_vocabulary"] in ("verified", "not_applicable")
            and checkpoint.get("wal_bytes", 1) == 0
            and all(item["action"] in ("rewritten", "deleted", "not_affected") for item in backups)
        )
        status = "complete" if in_boundary_ok and not declared_external else "incomplete"
        receipt = {
            "receipt_type": "erasure",
            "request_id": request_id,
            "audit_id": audit_id,
            "boundary": {
                "kind": targets["kind"],
                "counts": {
                    "evidence": len(evidence_ids),
                    "memories": len(memory_ids),
                    "episodes": len(targets["episode_ids"]),
                    "partially_redacted_evidence": len(targets.get("partial_redactions", {})),
                },
                "shared_evidence_policy": request.shared_evidence,
                "shared_evidence_kept": [item for item in targets["shared_evidence"] if item not in evidence_ids and item not in targets.get("partial_redactions", {})],
            },
            "status": status,
            "steps": {
                "immediate_exclusion": "done",
                "revocation_tokens_written": len(fenced["tokens"]),
                "jobs_cancelled": len(fenced["cancelled_jobs"]),
                "active_store_purge": "done",
                "purged_rows": purged,
                "derived_marked_stale": fenced["stale"],
                "wal_checkpoint": "truncated" if checkpoint.get("wal_bytes", 1) == 0 else f"incomplete:{checkpoint}",
                "managed_backups": backups,
            },
            "verification": verification,
            "outside_boundary": outside,
            "limitations": [
                "Physical erasure from SSD media, filesystem journals, OS page cache, or swap is not controlled by this process.",
                "Host or VM snapshots taken outside the memory service are not managed here.",
                "Information already delivered to a model provider cannot be recalled.",
            ],
            "privacy_epoch": fenced["privacy_epoch"],
            "revision": fenced["revision"],
            "duration_ms": int((time.monotonic() - started) * 1000),
        }

        def finish(uow: SQLiteUnitOfWork) -> None:
            uow.update("erasure_requests", {"status": status, "receipt_json": dumps(receipt)}, "request_id = ?", (request_id,))

        memory.store_write(finish, label="erase.finish")
        return receipt

    def _purge_backups(self, owner: str, evidence_ids: list[str], memory_ids: list[str], targets: dict[str, Any]) -> list[dict[str, Any]]:
        store = self.memory.store
        results = []
        with store.reader() as view:
            backups = [dict(row) for row in view.backups() if row["status"] == "active"]
            # Every revocation so far, not only this request's: a backup may
            # hold the same content under ids the live store never had.
            ledger = {row[0] for row in view.rows("SELECT token FROM revocations")}
        for backup in backups:
            path = store.backup_dir / backup["file_name"] if not backup["file_name"].startswith(EXPORT_DIR + "/") else store.directory / backup["file_name"]
            if not path.exists():
                results.append({"backup_id": backup["backup_id"], "action": "missing"})
                continue
            if backup["file_name"].endswith(".json"):
                # Managed exports cannot be partially rewritten safely.
                contains = _file_contains_any(path, evidence_ids + memory_ids)
                if contains:
                    path.unlink()
                    self._mark_backup(backup["backup_id"], "deleted", "contained erased identifiers")
                    results.append({"backup_id": backup["backup_id"], "kind": "export", "action": "deleted"})
                else:
                    results.append({"backup_id": backup["backup_id"], "kind": "export", "action": "not_affected"})
                continue
            try:
                connection = sqlite3.connect(str(path), isolation_level=None)
                try:
                    connection.execute("PRAGMA secure_delete=ON")
                    connection.execute("PRAGMA foreign_keys=ON")
                    connection.execute("BEGIN IMMEDIATE")
                    purge_targets(
                        lambda sql, params=(), connection=connection: connection.execute(sql, tuple(params)),
                        owner,
                        evidence_ids=evidence_ids,
                        memory_ids=memory_ids,
                        episode_ids=targets["episode_ids"],
                        shared_redactions={},
                        everything=targets["everything"],
                        project_scope=targets["project_scope"],
                        fts_rows=True,
                    )
                    apply_revocations(connection, store.revocation_token, ledger)
                    connection.execute("COMMIT")
                    connection.execute("VACUUM")
                finally:
                    connection.close()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self._mark_backup(backup["backup_id"], "active", None, checksum=digest)
                results.append({"backup_id": backup["backup_id"], "kind": "sqlite_backup", "action": "rewritten"})
            except sqlite3.Error as exc:
                with contextlib.suppress(OSError):
                    path.unlink()
                self._mark_backup(backup["backup_id"], "deleted", f"rewrite failed: {type(exc).__name__}")
                results.append({"backup_id": backup["backup_id"], "kind": "sqlite_backup", "action": "deleted", "reason": "rewrite_failed"})
        return results

    def _mark_backup(self, backup_id: str, status: str, note: str | None, *, checksum: str | None = None) -> None:
        def unit(uow: SQLiteUnitOfWork) -> None:
            values: dict[str, Any] = {"status": status}
            if note is not None:
                values["note"] = note
            if status == "deleted":
                values["purged_at"] = canonical_now()
            if checksum is not None:
                values["checksum"] = checksum
            uow.update("backups", values, "backup_id = ?", (backup_id,))

        self.memory.store_write(unit, label="backup.mark")

    def _verify(self, probes: list[str], vocabulary: dict[str, Any], owner: str, backups: list[dict[str, Any]]) -> dict[str, Any]:
        store = self.memory.store
        files = [store.db_path, Path(str(store.db_path) + "-wal")]
        for backup in backups:
            if backup["action"] == "rewritten":
                with store.reader() as view:
                    row = view.row("SELECT file_name FROM backups WHERE backup_id = ?", (backup["backup_id"],))
                if row is not None:
                    files.append(store.backup_dir / row["file_name"])
        residue = []
        encoded = [probe.encode("utf-8") for probe in probes if len(probe.encode("utf-8")) >= 16]
        for path in files:
            if not path.exists():
                continue
            data = path.read_bytes()
            hits = sum(1 for probe in encoded if probe in data)
            if hits:
                residue.append({"file": path.name, "probe_hits": hits})
        fts_status = "not_applicable"
        remaining_terms = []
        orphan_terms: list[str] = []
        if vocabulary.get("tokens"):
            connection = sqlite3.connect(str(store.db_path))
            try:
                for table in ("memory_fts", "evidence_fts"):
                    connection.execute(f"CREATE VIRTUAL TABLE temp.vocab_{table} USING fts5vocab(main, {table}, 'row')")
                # Terms that no longer occur anywhere in the index. Their
                # bytes must be gone too; a MATCH cannot show that.
                orphan_terms = [
                    token
                    for token in vocabulary["tokens"]
                    if len(token.encode("utf-8")) >= TERM_RESIDUE_MIN_BYTES
                    and not any(
                        connection.execute(f"SELECT 1 FROM temp.vocab_{table} WHERE term = ?", (token,)).fetchone()
                        for table in ("memory_fts", "evidence_fts")
                    )
                ]
                owner_token = store.owner_token(owner)
                for token in vocabulary["tokens"]:
                    for table in ("memory_fts", "evidence_fts"):
                        match = connection.execute(
                            f"SELECT count(*) FROM {table} WHERE {table} MATCH ?", (f'"{owner_token}" AND "{token}"',)
                        ).fetchone()[0]
                        if match:
                            remaining_terms.append(token)
                fts_status = "verified"
            except sqlite3.Error as exc:
                fts_status = f"unverified:{type(exc).__name__}"
            finally:
                connection.close()
        # Erased terms that no longer occur in the index vocabulary must not
        # remain in the index's own storage. (The same words may legitimately
        # appear elsewhere, in ids, dates, or retained memories, so the whole
        # file is covered by the content probes above, not by single terms.)
        term_residue = []
        encoded_terms = [term.encode("utf-8") for term in orphan_terms]
        for path in files:
            if not encoded_terms or not path.exists() or path.name.endswith("-wal"):
                continue
            blobs = _fulltext_storage(path)
            hits = sum(1 for term in encoded_terms if term in blobs)
            if hits:
                term_residue.append({"file": path.name, "term_hits": hits})
        return {
            "method": "byte scan of database, WAL, and rewritten backups for erased content; scan of full-text index storage "
            "for erased terms that left the index vocabulary; FTS match check for erased terms",
            "probes_checked": len(encoded),
            "index_terms_checked": len(encoded_terms),
            "files_scanned": [path.name for path in files if path.exists()],
            "file_residue": residue,
            "term_residue": term_residue,
            "fts_vocabulary": fts_status,
            "terms_still_matching_other_owner_content": len(set(remaining_terms)),
            "secure_delete": "sqlite_secure_delete=ON; fulltext=" + fulltext_cleanup_method(store),
        }

    def _append_ledger(self, owner: str, tokens: list[tuple[str, str]], epoch: int, audit_id: str) -> None:
        """Append content-free revocation tokens to a tamper-evident ledger.

        The ledger lives beside the database so that a restore can still
        apply revocations if the live database is lost.
        """

        store = self.memory.store
        path = store.ledger_path
        previous = b""
        if path.exists():
            lines = path.read_bytes().splitlines()
            if lines:
                previous = json.loads(lines[-1]).get("mac", "").encode()
        owner_ref = hmac.new(store.secret, b"ledger-owner\x00" + owner.encode(), hashlib.sha256).hexdigest()[:32]
        with open(path, "ab") as handle:
            for kind, token in tokens:
                entry = {"owner_ref": owner_ref, "owner_id_hash": owner_ref, "kind": kind, "token": token, "privacy_epoch": epoch, "audit_id": audit_id, "at": canonical_now()}
                body = json.dumps(entry, sort_keys=True).encode()
                mac = hmac.new(store.secret, previous + body, hashlib.sha256).hexdigest()
                entry["mac"] = mac
                handle.write(json.dumps(entry, sort_keys=True).encode() + b"\n")
                previous = mac.encode()
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)

    def erase_status(self, authority: CallerAuthority, request_id: str) -> dict[str, Any]:
        authority.require(Capability.ERASE)
        with self.memory.store.reader() as view:
            row = view.erasure_request(authority.owner_id, request_id)
        if row is None:
            raise NotFoundError("erasure request not found", details={"request_id": request_id})
        return {
            "request_id": request_id,
            "status": row["status"],
            "expires_at": row["expires_at"],
            "committed_at": row["committed_at"],
            "receipt": loads(row["receipt_json"], None),
        }

    def resume_pending_erasures(self) -> list[str]:
        """Finish erasures that were fenced but interrupted before the purge."""

        with self.memory.store.reader() as view:
            pending = [dict(row) for row in view.pending_erasures()]
        resumed = []
        for row in pending:
            targets_payload = loads(row["targets_json"], {})
            stored = loads(row["boundary_json"], {})
            request = ErasePreviewRequest(boundary=stored["boundary"], shared_evidence=stored["shared_evidence"], include_derived=stored["include_derived"])
            with self.memory.store.reader() as view:
                targets = self._resolve_targets(view, row["owner_id"], request)
            targets["evidence_ids"] = sorted(set(targets["evidence_ids"]) | set(targets_payload.get("evidence_ids", [])))
            targets["memory_ids"] = sorted(set(targets["memory_ids"]) | set(targets_payload.get("memory_ids", [])))

            def purge(uow: SQLiteUnitOfWork, row: dict[str, Any] = row, targets: dict[str, Any] = targets) -> None:
                purge_targets(
                    uow.execute,
                    row["owner_id"],
                    evidence_ids=targets["evidence_ids"],
                    memory_ids=targets["memory_ids"],
                    episode_ids=targets["episode_ids"],
                    shared_redactions={},
                    everything=targets["everything"],
                    project_scope=targets["project_scope"],
                    fts_rows=True,
                )
                receipt = {
                    "receipt_type": "erasure",
                    "request_id": row["request_id"],
                    "audit_id": row["audit_id"],
                    "status": "incomplete",
                    "steps": {"immediate_exclusion": "done", "active_store_purge": "done_after_restart"},
                    "verification": {"file_residue": "not_verified_after_restart", "reason": "verification probes are never persisted"},
                    "outside_boundary": self._outside_boundary(),
                }
                uow.update("erasure_requests", {"status": "incomplete", "receipt_json": dumps(receipt)}, "request_id = ?", (row["request_id"],))

            self.memory.store_write(purge, label="erase.resume")
            resumed.append(row["request_id"])
        if resumed:
            self.memory.store.checkpoint("TRUNCATE")
        return resumed

    def purge_memory(self, uow: SQLiteUnitOfWork, owner: str, memory_id: str, *, compact: bool = True) -> None:
        """Erase one derived memory (used when its sources are gone).

        Callers purging several memories pass ``compact=False`` and call
        :func:`compact_fulltext` once afterwards."""

        row = uow.memory(owner, memory_id)
        if row is None:
            return
        uow.unindex_text("memory_fts", int(row["rowid"]))
        if uow.execute("DELETE FROM embeddings WHERE owner_id = ? AND item_kind = 'memory' AND item_rowid = ?", (owner, int(row["rowid"]))).rowcount:
            uow.log_index(owner, generation_id=None, item_kind="memory", item_rowid=int(row["rowid"]), op="delete")
        purge_targets(
            uow.execute, owner, evidence_ids=[], memory_ids=[memory_id], episode_ids=[], shared_redactions={}, everything=False,
            project_scope=None, compact=compact,
        )

    # ------------------------------------------------------------------
    # backups, restore, export
    # ------------------------------------------------------------------

    def create_backup(self, authority: CallerAuthority, *, note: str | None = None) -> dict[str, Any]:
        authority.require(Capability.ADMIN)
        store = self.memory.store
        backup_id = generate_id("bak")
        file_name = f"{backup_id}.sqlite3"
        info = store.backup_to(store.backup_dir / file_name)
        with store.reader() as view:
            revisions = {owner: {"revision": view.owner_state(owner).revision, "privacy_epoch": view.owner_state(owner).privacy_epoch} for owner in view.owner_ids()}

        def unit(uow: SQLiteUnitOfWork) -> None:
            uow.insert(
                "backups",
                {
                    "backup_id": backup_id,
                    "file_name": file_name,
                    "created_at": canonical_now(),
                    "revisions_json": dumps(revisions),
                    "checksum": info["sha256"],
                    "status": "active",
                    "note": note,
                },
            )

        self.memory.store_write(unit, label="backup.create")
        self._prune_backups()
        return {"backup_id": backup_id, "file_name": file_name, "sha256": info["sha256"], "bytes": info["bytes"], "revisions": revisions}

    def _prune_backups(self) -> None:
        store = self.memory.store
        keep = self.memory.config.backup_retention
        with store.reader() as view:
            active = [dict(row) for row in view.backups() if row["status"] == "active" and row["file_name"].endswith(".sqlite3")]
        for row in active[:-keep] if keep > 0 else []:
            with contextlib.suppress(OSError):
                (store.backup_dir / row["file_name"]).unlink()
            self._mark_backup(row["backup_id"], "deleted", "retention")

    def export(self, authority: CallerAuthority, *, include_evidence: bool = True, managed: bool = False) -> dict[str, Any]:
        authority.require(Capability.EXPORT)
        owner = authority.owner_id
        with self.memory.store.reader() as view:
            state = view.owner_state(owner)
            memories = [dict(row) for row in view.rows("SELECT * FROM memories WHERE owner_id = ? AND status != 'erased'", (owner,))]
            ids = [row["memory_id"] for row in memories]
            versions = [dict(row) for row in view.rows("SELECT * FROM memory_versions WHERE owner_id = ? AND erased = 0", (owner,))]
            events = [dict(row) for row in view.rows("SELECT * FROM version_events WHERE owner_id = ?", (owner,))]
            links = view.memory_evidence(owner, ids)
            evidence = [dict(row) for row in view.rows("SELECT * FROM evidence WHERE owner_id = ? AND status != 'erased'", (owner,))] if include_evidence else []
            lessons = [dict(row) for row in view.lessons(owner)]
            relations = [dict(row) for row in view.rows("SELECT * FROM relations WHERE owner_id = ?", (owner,))]
        for row in memories:
            row.pop("rowid", None)
        for row in evidence:
            row.pop("rowid", None)
        payload = {
            "format": "memoripy-aiva-export",
            "format_version": 1,
            "storage_schema": 5,
            "owner": owner,
            "revision": state.revision,
            "privacy_epoch": state.privacy_epoch,
            "exported_at": canonical_now(),
            "memories": memories,
            "versions": versions,
            "version_events": events,
            "memory_evidence": [dict(row) for row in links],
            "evidence": evidence,
            "lessons": lessons,
            "relations": relations,
        }
        if managed:
            store = self.memory.store
            export_id = generate_id("exp")
            file_name = f"{EXPORT_DIR}/{export_id}.json"
            path = store.directory / file_name
            descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            self.memory.store_write(
                lambda uow: uow.insert(
                    "backups",
                    {
                        "backup_id": export_id,
                        "file_name": file_name,
                        "created_at": canonical_now(),
                        "revisions_json": dumps({owner: {"revision": state.revision, "privacy_epoch": state.privacy_epoch}}),
                        "checksum": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "status": "active",
                        "note": "managed_export",
                    },
                ),
                label="export.catalog",
            )
            payload["managed_export_id"] = export_id
        return payload


# ----------------------------------------------------------------------
# restore
# ----------------------------------------------------------------------


def restore_backup(directory: str | Path, backup_id: str) -> dict[str, Any]:
    """Restore a managed backup into a *stopped* store.

    The current revocation ledger (database table and ledger file) is applied
    to the restored copy before it is activated, so erased material cannot
    come back. If the ledger cannot be read and verified, activation is
    refused.

    The current database's erasure receipts and backup catalog are carried
    into the restored copy, so receipts survive and later erasures still
    reach every managed backup. The database being replaced becomes a managed
    backup itself (``pre-restore``), so a later erasure rewrites it too.
    """

    directory = Path(directory)
    db_path = directory / DB_NAME
    secret_path = directory / SECRET_NAME
    ledger_path = directory / LEDGER_NAME
    if not secret_path.exists():
        raise StoreUnavailableError("store secret key missing; the revocation ledger cannot be verified")
    secret = secret_path.read_bytes()
    tokens: dict[str, dict[str, Any]] = {}
    ledger_sources = []
    receipts: list[tuple[Any, ...]] = []
    catalog_rows: list[tuple[Any, ...]] = []
    catalog = None
    if db_path.exists():
        try:
            connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                for row in connection.execute("SELECT token, owner_id, kind, privacy_epoch FROM revocations"):
                    tokens[row[0]] = {"owner_id": row[1], "kind": row[2], "privacy_epoch": row[3]}
                catalog = connection.execute("SELECT file_name, status FROM backups WHERE backup_id = ?", (backup_id,)).fetchone()
                receipts = connection.execute(f"SELECT {_RECEIPT_COLUMNS} FROM erasure_requests WHERE status != 'previewed'").fetchall()
                catalog_rows = connection.execute(f"SELECT {_CATALOG_COLUMNS} FROM backups").fetchall()
            finally:
                connection.close()
            ledger_sources.append("database")
        except sqlite3.Error:
            catalog = None
    file_tokens = _read_ledger(ledger_path, secret)
    if file_tokens is not None:
        ledger_sources.append("ledger_file")
        for token, entry in file_tokens.items():
            tokens.setdefault(token, entry)
    if not ledger_sources:
        raise StoreUnavailableError("revocation ledger cannot be checked; restore activation refused")
    backup_path = directory / BACKUP_DIR / (catalog[0] if catalog else f"{backup_id}.sqlite3")
    if not backup_path.exists():
        raise NotFoundError("backup not found", details={"backup_id": backup_id})
    staging = directory / f".restore-{backup_id}.sqlite3"
    shutil.copyfile(backup_path, staging)
    os.chmod(staging, 0o600)
    applied: dict[str, int] = {"evidence": 0, "memories": 0}
    snapshot = _snapshot_before_restore(directory, db_path) if db_path.exists() else None
    try:
        connection = sqlite3.connect(str(staging), isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("BEGIN IMMEDIATE")
            def token_for(owner: str, kind: str, value: str) -> str:
                return hmac.new(secret, b"revocation\x00" + f"{owner}\x00{kind}\x00{value}".encode(), hashlib.sha256).hexdigest()

            applied = apply_revocations(connection, token_for, set(tokens))
            owners = [row[0] for row in connection.execute("SELECT owner_id FROM owners")]
            for owner in owners:
                epochs = [entry["privacy_epoch"] for entry in tokens.values() if entry.get("owner_id") in (owner, None)]
                if epochs:
                    connection.execute("UPDATE owners SET privacy_epoch = max(privacy_epoch, ?) + 1 WHERE owner_id = ?", (max(epochs), owner))
            for token_value, entry in tokens.items():
                if entry.get("owner_id"):
                    connection.execute(
                        "INSERT OR IGNORE INTO revocations(token, owner_id, kind, privacy_epoch, audit_id, created_at) VALUES (?, ?, ?, ?, 'restore', ?)",
                        (token_value, entry["owner_id"], entry["kind"], entry["privacy_epoch"], canonical_now()),
                    )
            marks = ",".join("?" * len(_RECEIPT_COLUMNS.split(", ")))
            connection.executemany(f"INSERT OR REPLACE INTO erasure_requests({_RECEIPT_COLUMNS}) VALUES ({marks})", receipts)
            marks = ",".join("?" * len(_CATALOG_COLUMNS.split(", ")))
            connection.executemany(f"INSERT OR REPLACE INTO backups({_CATALOG_COLUMNS}) VALUES ({marks})", catalog_rows)
            if snapshot is not None and snapshot.get("backup_id"):
                connection.execute(
                    "INSERT OR REPLACE INTO backups(backup_id, file_name, created_at, revisions_json, checksum, status, note) "
                    "VALUES (?, ?, ?, '{}', ?, 'active', ?)",
                    (snapshot["backup_id"], snapshot["file_name"], canonical_now(), snapshot["sha256"], f"pre-restore snapshot before restoring {backup_id}"),
                )
            connection.execute("COMMIT")
            connection.execute("VACUUM")
            check = connection.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            connection.close()
        if check != "ok":
            raise StoreUnavailableError("restored copy failed its integrity check; activation refused")
        if snapshot is not None and snapshot.get("unmanaged"):
            # The old database could not be copied consistently; keep its
            # files aside instead of discarding them, and say so.
            for suffix in ("", "-wal", "-shm"):
                source = Path(str(db_path) + suffix)
                if source.exists():
                    shutil.move(str(source), str(directory / BACKUP_DIR / (snapshot["file_name"] + suffix)))
        else:
            for suffix in ("", "-wal", "-shm"):
                with contextlib.suppress(FileNotFoundError):
                    Path(str(db_path) + suffix).unlink()
        shutil.move(str(staging), str(db_path))
    except BaseException:
        if snapshot is not None and snapshot.get("backup_id"):
            with contextlib.suppress(OSError):
                (directory / BACKUP_DIR / snapshot["file_name"]).unlink()
        raise
    finally:
        with contextlib.suppress(OSError):
            staging.unlink()
    return {
        "restored_backup_id": backup_id,
        "ledger_sources": ledger_sources,
        "revocations_applied": len(tokens),
        "purged_from_restored_copy": applied,
        "erasure_receipts_carried": len(receipts),
        "backup_catalog_entries_carried": len(catalog_rows),
        "previous_database": snapshot,
    }


_RECEIPT_COLUMNS = (
    "request_id, owner_id, digest, boundary_json, targets_json, status, requested_by, created_at, expires_at, committed_at, receipt_json, audit_id"
)
_CATALOG_COLUMNS = "backup_id, file_name, created_at, revisions_json, checksum, status, purged_at, note"


def apply_revocations(connection: sqlite3.Connection, token_for: Callable[[str, str, str], str], tokens: set[str]) -> dict[str, int]:
    """Purge everything a revocation token covers from a database copy.

    Used for a restored copy before activation and for every managed backup
    during erasure. Matching is by evidence id, source event id, content hash,
    and memory id, so the same content captured under another id in an older
    copy is purged too. Runs inside the caller's transaction."""

    applied = {"evidence": 0, "memories": 0}
    if not tokens:
        return applied
    previous_factory = connection.row_factory
    connection.row_factory = sqlite3.Row
    try:
        owners = [row[0] for row in connection.execute("SELECT owner_id FROM owners")]
        for owner in owners:
            evidence_ids = [
                row["evidence_id"]
                for row in connection.execute("SELECT evidence_id, source_event_id, content_hash FROM evidence WHERE owner_id = ?", (owner,))
                if token_for(owner, "evidence", row["evidence_id"]) in tokens
                or token_for(owner, "source_event", row["source_event_id"]) in tokens
                or (row["content_hash"] and token_for(owner, "content", row["content_hash"]) in tokens)
            ]
            memory_ids = [
                row["memory_id"]
                for row in connection.execute("SELECT memory_id FROM memories WHERE owner_id = ?", (owner,))
                if token_for(owner, "memory", row["memory_id"]) in tokens
            ]
            if evidence_ids:
                marks = ",".join("?" * len(evidence_ids))
                memory_ids.extend(
                    row[0]
                    for row in connection.execute(
                        f"SELECT DISTINCT memory_id FROM memory_evidence WHERE owner_id = ? AND evidence_id IN ({marks}) "
                        f"AND memory_id NOT IN (SELECT memory_id FROM memory_evidence WHERE owner_id = ? AND evidence_id NOT IN ({marks}))",
                        (owner, *evidence_ids, owner, *evidence_ids),
                    )
                )
            if not evidence_ids and not memory_ids:
                continue
            purge_targets(
                lambda sql, params=(): connection.execute(sql, tuple(params)),
                owner,
                evidence_ids=evidence_ids,
                memory_ids=sorted(set(memory_ids)),
                episode_ids=[],
                shared_redactions={},
                everything=False,
                project_scope=None,
                fts_rows=True,
            )
            applied["evidence"] += len(evidence_ids)
            applied["memories"] += len(set(memory_ids))
    finally:
        connection.row_factory = previous_factory
    return applied


def _snapshot_before_restore(directory: Path, db_path: Path) -> dict[str, Any]:
    """Copy the database being replaced into the managed backup directory.

    The online backup API produces one consistent file that includes any
    committed WAL content. If the old database cannot be read, its files are
    kept aside as an *unmanaged* copy, which the restore report names."""

    backup_id = generate_id("bak")
    file_name = f"pre-restore-{backup_id}.sqlite3"
    target = directory / BACKUP_DIR / file_name
    target.parent.mkdir(mode=0o700, exist_ok=True)
    try:
        source = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            descriptor = os.open(str(target), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(descriptor)
            destination = sqlite3.connect(str(target))
            try:
                source.backup(destination)
            finally:
                destination.close()
        finally:
            source.close()
    except sqlite3.Error as exc:
        with contextlib.suppress(OSError):
            target.unlink()
        return {
            "unmanaged": True,
            "file_name": f"pre-restore-unreadable-{backup_id}.sqlite3",
            "reason": type(exc).__name__,
            "note": "The previous database could not be read; its files were moved to the backup directory unmanaged. "
            "Later erasures cannot rewrite them; inspect and delete them deliberately.",
        }
    return {"backup_id": backup_id, "file_name": file_name, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "managed": True}


def _read_ledger(path: Path, secret: bytes) -> dict[str, dict[str, Any]] | None:
    if not path.exists():
        return {}
    tokens: dict[str, dict[str, Any]] = {}
    previous = b""
    try:
        for line in path.read_bytes().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            mac = entry.pop("mac", "")
            body = json.dumps(entry, sort_keys=True).encode()
            expected = hmac.new(secret, previous + body, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(mac, expected):
                return None
            previous = mac.encode()
            tokens[entry["token"]] = {"owner_id": None, "kind": entry["kind"], "privacy_epoch": entry["privacy_epoch"]}
    except (OSError, ValueError, KeyError):
        return None
    return tokens


# ----------------------------------------------------------------------
# purge primitives (shared by erasure, revalidation, backups, restore)
# ----------------------------------------------------------------------


def purge_targets(
    execute: ErasureExecute,
    owner: str,
    *,
    evidence_ids: list[str],
    memory_ids: list[str],
    episode_ids: list[str],
    shared_redactions: dict[str, Any],
    everything: bool,
    project_scope: str | None,
    fts_rows: bool = False,
    compact: bool = True,
) -> dict[str, int]:
    counts = {"evidence": 0, "memories": 0, "versions": 0, "relations": 0, "entities": 0, "episodes": 0, "attempts": 0, "lessons": 0}

    def marks(values: list[str]) -> str:
        return ",".join("?" * len(values)) or "NULL"

    if memory_ids:
        if fts_rows:
            for row in execute(f"SELECT rowid FROM memories WHERE owner_id = ? AND memory_id IN ({marks(memory_ids)})", (owner, *memory_ids)).fetchall():
                execute("DELETE FROM memory_fts WHERE rowid = ?", (row[0],))
                execute("DELETE FROM embeddings WHERE owner_id = ? AND item_kind = 'memory' AND item_rowid = ?", (owner, row[0]))
        counts["versions"] = execute(
            f"DELETE FROM memory_versions WHERE owner_id = ? AND memory_id IN ({marks(memory_ids)})", (owner, *memory_ids)
        ).rowcount
        execute(f"DELETE FROM memory_evidence WHERE owner_id = ? AND memory_id IN ({marks(memory_ids)})", (owner, *memory_ids))
        execute(
            f"DELETE FROM memory_applicability WHERE owner_id = ? AND memory_rowid IN (SELECT rowid FROM memories WHERE owner_id = ? AND memory_id IN ({marks(memory_ids)}))",
            (owner, owner, *memory_ids),
        )
        counts["relations"] = execute(
            f"DELETE FROM relations WHERE owner_id = ? AND (src_id IN ({marks(memory_ids)}) OR dst_id IN ({marks(memory_ids)}))",
            (owner, *memory_ids, *memory_ids),
        ).rowcount
        execute(f"DELETE FROM entity_mentions WHERE owner_id = ? AND item_kind = 'memory' AND item_id IN ({marks(memory_ids)})", (owner, *memory_ids))
        execute(f"DELETE FROM derivations WHERE owner_id = ? AND (derived_id IN ({marks(memory_ids)}) OR (source_kind = 'memory' AND source_id IN ({marks(memory_ids)})))", (owner, *memory_ids, *memory_ids))
        counts["lessons"] = execute(f"DELETE FROM lessons WHERE owner_id = ? AND memory_id IN ({marks(memory_ids)})", (owner, *memory_ids)).rowcount
        execute(f"DELETE FROM feedback_events WHERE owner_id = ? AND memory_id IN ({marks(memory_ids)})", (owner, *memory_ids))
        execute(f"DELETE FROM usage_counters WHERE owner_id = ? AND item_id IN ({marks(['m:' + item for item in memory_ids])})", (owner, *['m:' + item for item in memory_ids]))
        execute(f"DELETE FROM working_set_entries WHERE owner_id = ? AND ref_id IN ({marks(memory_ids)})", (owner, *memory_ids))
        execute(f"DELETE FROM episode_items WHERE owner_id = ? AND item_kind = 'memory' AND item_id IN ({marks(memory_ids)})", (owner, *memory_ids))
        execute(f"UPDATE episodes SET summary_memory_id = NULL WHERE owner_id = ? AND summary_memory_id IN ({marks(memory_ids)})", (owner, *memory_ids))
        counts["memories"] = execute(
            f"UPDATE memories SET status = 'erased', subject = 'erased', predicate = 'erased', object_json = '{{}}', object_key = '', "
            f"conditions_json = '[]', exceptions_json = '[]', identity_key = 'erased:' || memory_id, slot_key = 'erased:' || memory_id, "
            f"dimension_key = NULL, applicability_json = '{{}}', scope_ref = '', statement = '', summary = '[erased]', extra_json = '{{}}', "
            f"current_version_id = NULL, required = 0, next_change_at = NULL, promotion = NULL, language = NULL "
            f"WHERE owner_id = ? AND memory_id IN ({marks(memory_ids)})",
            (owner, *memory_ids),
        ).rowcount
    if evidence_ids:
        if fts_rows:
            for row in execute(f"SELECT rowid FROM evidence WHERE owner_id = ? AND evidence_id IN ({marks(evidence_ids)})", (owner, *evidence_ids)).fetchall():
                execute("DELETE FROM evidence_fts WHERE rowid = ?", (row[0],))
                execute("DELETE FROM embeddings WHERE owner_id = ? AND item_kind = 'evidence' AND item_rowid = ?", (owner, row[0]))
        execute(f"DELETE FROM memory_evidence WHERE owner_id = ? AND evidence_id IN ({marks(evidence_ids)})", (owner, *evidence_ids))
        execute(f"DELETE FROM admission_log WHERE owner_id = ? AND evidence_id IN ({marks(evidence_ids)})", (owner, *evidence_ids))
        counts["attempts"] = execute(f"DELETE FROM attempts WHERE owner_id = ? AND evidence_id IN ({marks(evidence_ids)})", (owner, *evidence_ids)).rowcount
        execute(f"DELETE FROM entity_mentions WHERE owner_id = ? AND item_kind = 'evidence' AND item_id IN ({marks(evidence_ids)})", (owner, *evidence_ids))
        execute(f"DELETE FROM episode_items WHERE owner_id = ? AND item_kind = 'evidence' AND item_id IN ({marks(evidence_ids)})", (owner, *evidence_ids))
        execute(f"DELETE FROM derivations WHERE owner_id = ? AND source_kind = 'evidence' AND source_id IN ({marks(evidence_ids)})", (owner, *evidence_ids))
        execute(f"DELETE FROM usage_counters WHERE owner_id = ? AND item_id IN ({marks(['e:' + item for item in evidence_ids])})", (owner, *['e:' + item for item in evidence_ids]))
        counts["evidence"] = execute(
            f"UPDATE evidence SET status = 'erased', content = NULL, content_hash = NULL, content_state = 'erased', speaker = NULL, author = NULL, "
            f"source_event_id = 'erased:' || evidence_id, redactions_json = '{{}}', source_refs_json = '[]', provenance_roots_json = '[]', "
            f"attested_json = '{{}}', attestor_id = NULL, outcome_json = NULL, application = NULL, connector = NULL, source_document = NULL "
            f"WHERE owner_id = ? AND evidence_id IN ({marks(evidence_ids)})",
            (owner, *evidence_ids),
        ).rowcount
    all_ids = memory_ids + evidence_ids
    if all_ids:
        for row in execute("SELECT owner_id, caller_id, operation, idem_key, response_json FROM idempotency WHERE owner_id = ?", (owner,)).fetchall():
            response = row[4] or ""
            if any(identifier in response for identifier in all_ids):
                execute(
                    "UPDATE idempotency SET response_json = ? WHERE owner_id = ? AND caller_id = ? AND operation = ? AND idem_key = ?",
                    (json.dumps({"erased": True, "note": "response withheld after erasure"}), row[0], row[1], row[2], row[3]),
                )
        for row in execute("SELECT capture_id, evidence_ids_json, memory_ids_json FROM captures WHERE owner_id = ?", (owner,)).fetchall():
            evidence_list = [item for item in json.loads(row[1] or "[]") if item not in evidence_ids]
            memory_list = [item for item in json.loads(row[2] or "[]") if item not in memory_ids]
            if len(evidence_list) != len(json.loads(row[1] or "[]")) or len(memory_list) != len(json.loads(row[2] or "[]")):
                execute("UPDATE captures SET evidence_ids_json = ?, memory_ids_json = ?, outcome_json = NULL WHERE capture_id = ?", (json.dumps(evidence_list), json.dumps(memory_list), row[0]))
    if episode_ids:
        execute(f"DELETE FROM episode_items WHERE owner_id = ? AND episode_id IN ({marks(episode_ids)})", (owner, *episode_ids))
        counts["episodes"] = execute(f"DELETE FROM episodes WHERE owner_id = ? AND episode_id IN ({marks(episode_ids)})", (owner, *episode_ids)).rowcount
    if everything or project_scope:
        if everything:
            execute("DELETE FROM attempts WHERE owner_id = ?", (owner,))
            execute("DELETE FROM working_set_entries WHERE owner_id = ?", (owner,))
            execute("DELETE FROM working_sets WHERE owner_id = ?", (owner,))
            execute("DELETE FROM feedback_events WHERE owner_id = ?", (owner,))
            execute("DELETE FROM usage_counters WHERE owner_id = ?", (owner,))
            execute("DELETE FROM projects WHERE owner_id = ?", (owner,))
        else:
            execute("DELETE FROM attempts WHERE owner_id = ? AND project_id = ?", (owner, project_scope))
            for row in execute("SELECT activity_id FROM working_sets WHERE owner_id = ? AND project_id = ?", (owner, project_scope)).fetchall():
                execute("DELETE FROM working_set_entries WHERE owner_id = ? AND activity_id = ?", (owner, row[0]))
            execute("DELETE FROM working_sets WHERE owner_id = ? AND project_id = ?", (owner, project_scope))
            execute("DELETE FROM projects WHERE owner_id = ? AND project_id = ?", (owner, project_scope))
    # Entity names are content: remove entities no longer mentioned anywhere.
    counts["entities"] = execute(
        "DELETE FROM entities WHERE owner_id = ? AND entity_id NOT IN (SELECT entity_id FROM entity_mentions WHERE owner_id = ?)",
        (owner, owner),
    ).rowcount
    if compact:
        compact_fulltext(execute)
    return counts


def _fulltext_storage(path: Path) -> bytes:
    """The raw bytes of the full-text index shadow tables of one database."""

    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        chunks = []
        for table in ("memory_fts", "evidence_fts"):
            for (block,) in connection.execute(f"SELECT block FROM {table}_data"):
                if block is not None:
                    chunks.append(bytes(block))
            for (term,) in connection.execute(f"SELECT term FROM {table}_idx"):
                if term is not None:
                    chunks.append(bytes(term) if isinstance(term, (bytes, bytearray)) else str(term).encode("utf-8"))
        return b"\x00".join(chunks)
    except sqlite3.Error:
        return b""
    finally:
        connection.close()


def compact_fulltext(execute: ErasureExecute) -> None:
    """Rewrite the full-text indexes after erased rows were removed.

    An FTS5 delete never guarantees that the erased *terms* leave the file.
    Without ``secure-delete`` (SQLite < 3.42, or a store created there) a
    delete only appends a tombstone and the terms stay in older segments.
    With ``secure-delete`` the row's entries are removed, but a term whose
    doclist became empty can keep its key bytes in a leaf page. MATCH and
    fts5vocab find nothing in either case, yet the bytes remain.

    ``optimize`` merges every segment into a new one built only from live
    entries; the old segment rows are deleted, and ``PRAGMA secure_delete=ON``
    zeroes the freed space. The cost is proportional to the index size, and it
    is paid only by erasure.
    """

    for table in ("memory_fts", "evidence_fts"):
        execute(f"INSERT INTO {table}({table}) VALUES('optimize')", ())


def fulltext_cleanup_method(store: Any) -> str:
    with store.reader() as view:
        enabled = view.meta("fts_secure_delete") == "1"
    return ("fts5_secure_delete+" if enabled else "") + "segment_merge_after_purge"


REDACTION_FILL = "\u2588"
# Erased index terms shorter than this are not byte-scanned: short tokens
# occur inside unrelated words and would report false residue.
TERM_RESIDUE_MIN_BYTES = 7
# Derived memory kinds whose text quotes their source evidence.
QUOTING_DERIVATIONS = frozenset({"episode_summary"})


def redact_spans(content: str, spans: Iterable[tuple[int, int]]) -> str:
    """Length-preserving redaction.

    Each erased span is replaced by the same number of U+2588 characters so
    that other memories' code point offsets into the same source stay valid.
    The filler is not a word character and produces no full-text tokens.
    """

    characters = list(content)
    for start, end in spans:
        start = max(0, min(int(start), len(characters)))
        end = max(start, min(int(end), len(characters)))
        for index in range(start, end):
            characters[index] = REDACTION_FILL
    return "".join(characters)


def _file_contains_any(path: Path, identifiers: list[str]) -> bool:
    try:
        data = path.read_text(encoding="utf-8")
    except OSError:
        return True
    return any(identifier in data for identifier in identifiers)


def _check_projects(authority: CallerAuthority, row: Any) -> None:
    applicability = loads(row["applicability_json"], {})
    for project in applicability.get("project_ids") or []:
        if not authority.project_allowed(project):
            raise NotFoundError("memory not found", details={"memory_id": row["memory_id"]})


def _lesson_payload(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "method": row["method"],
        "situation": loads(row["situation_json"], {}),
        "limitations": loads(row["limitations_json"], []),
        "promotion": row["promotion"],
        "support": loads(row["support_json"], []),
        "counterexamples": loads(row["counterexamples_json"], []),
        "capability_refs": loads(row["capability_refs_json"], []),
        "evaluation": loads(row["evaluation_json"], {}),
        "note": "A remembered method is not proof that an executable capability passed the registry's tests.",
    }


def _corrected_proposition(previous: Proposition, statement: str, row: Any) -> Proposition:
    """Interpret an owner correction in the context of the memory it fixes."""

    from dataclasses import replace

    context = ParseContext(
        speaker="owner",
        project_id=(previous.applicability.project_ids or (None,))[0],
        activity_id=previous.applicability.activity_id,
        session_id=previous.applicability.session_id,
    )
    parsed = parse_propositions(statement, context)
    compatible = [item for item in parsed if item.family == previous.family and item.subject == previous.subject]
    if compatible:
        chosen = compatible[0]
        applicability = chosen.applicability if chosen.applicability.explicit else previous.applicability
        return replace(chosen, applicability=applicability, revision=True, span=None, value_span=None)
    if previous.cardinality == "one" or previous.value is not None:
        value = statement.strip().rstrip(".")
        return replace(previous, value=value, statement=statement, revision=True, span=None, value_span=None, interpretation="resolved")
    target = previous.target
    if target is not None:
        target = Target(text=statement.strip().rstrip("."), head=target.head, qualifiers=target.qualifiers)
    return replace(previous, target=target, statement=statement, revision=True, span=None, value_span=None, interpretation="unresolved",
                   notes=(*previous.notes, "owner_correction_not_parsed_original_wording_preserved"))


def _idempotency_check(uow: SQLiteUnitOfWork, authority: CallerAuthority, operation: str, key: str | None, digest: str) -> dict[str, Any] | None:
    if not key:
        return None
    row = uow.idempotency(authority.owner_id, authority.principal_id, operation, key)
    if row is None:
        return None
    if row["request_digest"] != digest:
        raise IdempotencyConflictError("idempotency key reused with a different payload", details={"idempotency_key": key})
    return {**loads(row["response_json"], {}), "replayed": True}


def _idempotency_store(uow: SQLiteUnitOfWork, authority: CallerAuthority, operation: str, key: str | None, digest: str, result: dict[str, Any]) -> None:
    if not key:
        return
    minimized = {name: value for name, value in result.items() if name not in ("memory",)}
    uow.insert(
        "idempotency",
        {
            "owner_id": authority.owner_id,
            "caller_id": authority.principal_id,
            "operation": operation,
            "idem_key": key,
            "request_digest": digest,
            "response_json": dumps(minimized),
            "created_at": canonical_now(),
            "privacy_epoch": uow.owner_state(authority.owner_id).privacy_epoch,
        },
    )

