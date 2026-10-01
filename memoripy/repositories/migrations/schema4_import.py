"""Explicit, offline importer for Memoripy schema-4 snapshots.

New AIVA installations never need this: the AIVA store starts empty. The
importer exists for owners who want to bring a legacy Memoripy v4 export
into their AIVA memory, and it is deliberately conservative:

* ``preview`` reports what would be imported, what is skipped (other users,
  deleted, quarantined, retrieved-memory copies), and which records are
  ambiguous. It returns a digest that ``commit`` must present.
* Constraints and profile attributes are reinterpreted from the retained
  original evidence text. Schema-4 stores built before modality preservation
  kept only a normalized action ("overwrite original files"); that meaning is
  never guessed. If the original evidence does not settle it, the record is
  imported as a pending memory with ``interpretation = unresolved``.
* Imported evidence keeps its original text (with secrets redacted) and is
  labelled ``imported``; it is not treated as a fresh owner statement.
* ``commit`` runs in one transaction. Any failure rolls back everything.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import TYPE_CHECKING, Any

from ...authority import CallerAuthority, Capability, SourceClass
from ...repository import EngineState, MemoryCorruptionError
from ...semantics import (
    Applicability,
    ParseContext,
    Proposition,
    PropositionKind,
    Target,
    cardinality_for,
    parse_propositions,
)
from ...sensitive import redact_secrets
from ...temporal import canonical_now, canonical_timestamp
from ...utils import normalize_key, stable_hash
from ..sqlite import SQLiteUnitOfWork, dumps

if TYPE_CHECKING:
    from ...aiva.facade import AivaMemory

_LEGACY_PROFILE = {
    "name": ("has_name",),
    "age": ("has_age",),
    "location": ("lives_in", "is_from"),
    "origin": ("is_from",),
    "birthplace": ("born_in",),
    "employer": ("works_at",),
    "occupation": ("occupation",),
}
_SPEAKER = {"user": "owner", "assistant": "assistant", "system": "owner", "tool": "external"}
_IMPORTABLE_STATES = ("active", "dormant", "superseded")


class Schema4Importer:
    def __init__(self, memory: AivaMemory):
        self.memory = memory

    # ------------------------------------------------------------------
    def _analyse(self, snapshot: dict[str, Any], legacy_user_id: str | None) -> dict[str, Any]:
        from ...aiva.contracts import InvalidRequestError

        if not isinstance(snapshot, dict):
            raise InvalidRequestError("snapshot must be an object")
        try:
            state = EngineState.from_dict(snapshot)
        except (MemoryCorruptionError, KeyError, TypeError, ValueError) as exc:
            raise InvalidRequestError(f"snapshot is not a valid schema-4 export: {exc}") from exc
        users = sorted({record.scope.user_id for record in state.memories.values() if record.scope.user_id})
        if legacy_user_id is None:
            if len(users) > 1:
                raise InvalidRequestError(
                    "snapshot contains several users; pass legacy_user_id to choose whose memory to import",
                    details={"users": users},
                )
            legacy_user_id = users[0] if users else None
        plan: list[dict[str, Any]] = []
        skipped: dict[str, int] = {}
        ambiguous: list[dict[str, Any]] = []
        for record in state.memories.values():
            if record.scope.user_id != legacy_user_id:
                skipped["other_user"] = skipped.get("other_user", 0) + 1
                continue
            if record.state not in _IMPORTABLE_STATES:
                skipped[f"state_{record.state}"] = skipped.get(f"state_{record.state}", 0) + 1
                continue
            if record.source_type in ("retrieved_memory", "generated_summary"):
                skipped["derived_copy"] = skipped.get("derived_copy", 0) + 1
                continue
            if record.layer == "episodic":
                skipped["episodic_copy"] = skipped.get("episodic_copy", 0) + 1
                continue
            evidence = [state.evidence[item] for item in record.citation_evidence_ids or record.evidence_ids if item in state.evidence]
            proposition, status, note = self._interpret(record, evidence)
            entry = {
                "legacy_id": record.record_id,
                "proposition": proposition,
                "status": status,
                "note": note,
                "evidence": [
                    {
                        "legacy_evidence_id": item.evidence_id,
                        "text": item.text,
                        "role": item.role,
                        "occurred_at": item.occurred_at or item.created_at,
                        "source_type": item.source_type,
                    }
                    for item in evidence
                ],
                "valid_from": record.valid_from,
                "valid_to": record.valid_to if record.state != "superseded" else (record.valid_to or record.updated_at),
            }
            if note:
                ambiguous.append({"legacy_id": record.record_id, "kind": record.kind, "key": record.key, "reason": note})
            plan.append(entry)
        digest = stable_hash("schema4-import-v1", snapshot.get("schema_version"), legacy_user_id, [entry["legacy_id"] for entry in plan], stable_hash(snapshot))
        return {"legacy_user_id": legacy_user_id, "plan": plan, "skipped": skipped, "ambiguous": ambiguous, "digest": digest, "users": users}

    def _interpret(self, record: Any, evidence: list[Any]) -> tuple[Proposition, str, str | None]:
        stored = record.metadata.get("proposition") if isinstance(record.metadata, dict) else None
        if isinstance(stored, dict) and stored.get("kind"):
            proposition = Proposition.from_dict(stored)
            return _strip_spans(proposition), "active", None
        texts = [item.text for item in evidence if item.text]
        parsed: list[Proposition] = []
        for text in texts:
            parsed.extend(parse_propositions(text, ParseContext(speaker="owner", task_imperatives=False)))
        value_key = normalize_key(record.value)
        if record.kind in ("constraint", "policy"):
            matches = [
                item
                for item in parsed
                if item.kind in (PropositionKind.CONSTRAINT.value, PropositionKind.PERMISSION.value)
                and item.target is not None
                and (normalize_key(item.target.text) in value_key or value_key in normalize_key(item.statement))
            ]
            modalities = {item.modality for item in matches}
            if len(modalities) == 1:
                return _strip_spans(matches[0]), "active", None
            proposition = Proposition(
                kind=PropositionKind.CONSTRAINT.value,
                subject="owner",
                predicate=normalize_key(record.value).split(" ")[0] if record.value else "unknown",
                modality="asserted",
                target=Target(text=record.value, head=normalize_key(record.value).split(" ")[-1] if record.value else "", qualifiers=()),
                applicability=Applicability(),
                statement=record.value,
                interpretation="unresolved",
                confidence=0.5,
                notes=("legacy_constraint_modality_not_recoverable",),
            )
            reason = "modality_conflicting_in_original_evidence" if len(modalities) > 1 else "modality_lost_and_original_evidence_does_not_settle_it"
            return proposition, "pending", reason
        if record.kind == "profile_attribute" and normalize_key(record.key) in _LEGACY_PROFILE:
            candidates = _LEGACY_PROFILE[normalize_key(record.key)]
            matches = [item for item in parsed if item.predicate in candidates and normalize_key(item.value or "") == value_key]
            predicates = {item.predicate for item in matches}
            if len(predicates) == 1:
                return _strip_spans(matches[0]), "active", None
            if len(candidates) == 1:
                predicate = candidates[0]
                return _value_proposition(PropositionKind.PROFILE_ATTRIBUTE.value, predicate, record.value), "active", None
            return (
                _value_proposition(PropositionKind.PROFILE_ATTRIBUTE.value, candidates[0], record.value, unresolved=True),
                "pending",
                "legacy_location_key_mixed_residence_and_origin",
            )
        if record.kind == "preference":
            key = normalize_key(record.key)
            if key.startswith("favorite_"):
                return _value_proposition(PropositionKind.PREFERENCE.value, "favorite:" + key.removeprefix("favorite_").replace("_", " "), record.value), "active", None
            polarity = "negative" if record.metadata.get("sentiment") == "negative" else "positive"
            return (
                Proposition(
                    kind=PropositionKind.PREFERENCE.value,
                    subject="owner",
                    predicate="prefer",
                    modality="prefer",
                    polarity=polarity,
                    target=Target(text=record.value, head=normalize_key(record.value).split(" ")[-1] if record.value else "", qualifiers=()),
                    statement=record.summary or record.value,
                    confidence=min(float(record.confidence or 0.8), 0.9),
                ),
                "active",
                None,
            )
        kind = record.kind if record.kind in {item.value for item in PropositionKind} else PropositionKind.FACT.value
        return _value_proposition(kind, normalize_key(record.key).replace(" ", "_")[:80] or kind, record.value), "active", None

    # ------------------------------------------------------------------
    def preview(self, authority: CallerAuthority, snapshot: dict[str, Any], *, legacy_user_id: str | None = None) -> dict[str, Any]:
        authority.require(Capability.IMPORT)
        analysis = self._analyse(snapshot, legacy_user_id)
        return {
            "digest": analysis["digest"],
            "legacy_user_id": analysis["legacy_user_id"],
            "users_in_snapshot": analysis["users"],
            "would_import": {
                "memories": len(analysis["plan"]),
                "active": sum(1 for entry in analysis["plan"] if entry["status"] == "active"),
                "pending_unresolved": sum(1 for entry in analysis["plan"] if entry["status"] == "pending"),
                "evidence": len({item["legacy_evidence_id"] for entry in analysis["plan"] for item in entry["evidence"]}),
            },
            "skipped": analysis["skipped"],
            "ambiguous": analysis["ambiguous"],
            "note": "Imported evidence is labelled 'imported'. Unresolved legacy meanings are kept pending for owner clarification.",
        }

    def commit(self, authority: CallerAuthority, snapshot: dict[str, Any], digest: str, *, legacy_user_id: str | None = None) -> dict[str, Any]:
        authority.require(Capability.IMPORT)
        from ...aiva.contracts import PermissionDeniedError
        from ...aiva.memories import MemoryWriter, PropositionInput, evidence_fts_text

        analysis = self._analyse(snapshot, legacy_user_id)
        if not hmac.compare_digest(analysis["digest"], digest):
            raise PermissionDeniedError("import digest does not match the preview")
        memory = self.memory
        owner = authority.owner_id
        store = memory.store

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            uow.ensure_owner(owner)
            writer = MemoryWriter(uow, owner, generation_id=None)
            now = writer.now
            evidence_map: dict[str, str] = {}
            revoked_skipped = 0
            imported = []
            for entry in analysis["plan"]:
                evidence_ids = []
                roots = set()
                for item in entry["evidence"]:
                    legacy_id = item["legacy_evidence_id"]
                    if legacy_id in evidence_map:
                        evidence_ids.append(evidence_map[legacy_id])
                        roots.add(evidence_map[legacy_id])
                        continue
                    redaction = redact_secrets(item["text"])
                    content = redaction.text
                    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
                    source_event_id = f"import:{legacy_id}"
                    tokens = [
                        store.revocation_token(owner, "source_event", source_event_id),
                        store.revocation_token(owner, "content", content_hash),
                    ]
                    if uow.revoked_tokens(owner, tokens):
                        revoked_skipped += 1
                        continue
                    existing = uow.evidence_by_source_event(owner, source_event_id)
                    if existing is not None:
                        evidence_map[legacy_id] = existing["evidence_id"]
                        evidence_ids.append(existing["evidence_id"])
                        roots.add(existing["evidence_id"])
                        continue
                    evidence_id = "ev_" + hmac.new(store.secret, f"evidence\x00{owner}\x00{source_event_id}".encode(), hashlib.sha256).hexdigest()[:24]
                    rowid = uow.insert(
                        "evidence",
                        {
                            "evidence_id": evidence_id,
                            "owner_id": owner,
                            "source_event_id": source_event_id,
                            "caller_id": authority.principal_id,
                            "source_class": SourceClass.IMPORTED.value,
                            "speaker": _SPEAKER.get(item["role"] or "user", "external"),
                            "occurred_at": canonical_timestamp(item["occurred_at"]) or now,
                            "ingested_at": now,
                            "content": content,
                            "content_hash": content_hash,
                            "content_state": "redacted" if redaction.redacted else "original",
                            "redactions_json": dumps(redaction.to_dict()),
                            "modality": "text",
                            "retention_policy": "standard",
                            "source_refs_json": dumps([{"kind": "legacy_evidence", "ref": legacy_id, "label": item["source_type"]}]),
                            "provenance_roots_json": dumps([evidence_id]),
                            "trust": "derived",
                            "status": "active",
                            "ingest_revision": writer.revision,
                        },
                    )
                    uow.index_text("evidence_fts", rowid, evidence_fts_text(store.owner_token(owner), content, None))
                    evidence_map[legacy_id] = evidence_id
                    evidence_ids.append(evidence_id)
                    roots.add(evidence_id)
                if entry["evidence"] and not evidence_ids:
                    continue
                result = writer.apply(
                    PropositionInput(
                        proposition=entry["proposition"],
                        source_class=SourceClass.IMPORTED.value,
                        trust="derived",
                        occurred_at=entry["valid_from"] or now,
                        admission_state=entry["status"],
                        admission_reasons=["LEGACY_IMPORT"] + ([entry["note"]] if entry["note"] else []),
                        epistemic="claim" if entry["status"] == "active" else "hypothesis",
                        evidence_id=evidence_ids[0] if evidence_ids else None,
                        provenance_roots=frozenset(roots),
                        extra={"legacy_id": entry["legacy_id"], "valid_from": entry["valid_from"], "valid_to": entry["valid_to"]},
                    )
                )
                for extra_evidence in evidence_ids[1:]:
                    uow.execute(
                        "INSERT OR IGNORE INTO memory_evidence(memory_id, version_id, evidence_id, owner_id, role, span_start, span_end, provenance_root) VALUES (?, NULL, ?, ?, 'support', -1, -1, ?)",
                        (result.memory_id, extra_evidence, owner, extra_evidence),
                    )
                imported.append({"legacy_id": entry["legacy_id"], "memory_id": result.memory_id, "status": result.status})
            writer.flush_changes()
            uow.add_change(owner, reason="import.committed", changed_ids=[item["memory_id"] for item in imported], scope={"source": "schema4"})
            return {
                "outcome": "imported",
                "imported": len(imported),
                "pending_unresolved": sum(1 for item in imported if item["status"] == "pending"),
                "evidence": len(evidence_map),
                "skipped": analysis["skipped"],
                "revoked_skipped": revoked_skipped,
                "records": imported,
                "revision": writer.revision,
                "at": canonical_now(),
            }

        return memory.store_write(unit, label="import.schema4")


def _strip_spans(proposition: Proposition) -> Proposition:
    from dataclasses import replace

    return replace(proposition, span=None, value_span=None)


def _value_proposition(kind: str, predicate: str, value: str, *, unresolved: bool = False) -> Proposition:
    return Proposition(
        kind=kind,
        subject="owner",
        predicate=predicate,
        modality="prefer" if kind == PropositionKind.PREFERENCE.value else "asserted",
        value=value,
        cardinality=cardinality_for(kind, predicate),
        statement=value,
        interpretation="unresolved" if unresolved else "resolved",
        confidence=0.8,
        notes=("legacy_import",) + (("legacy_meaning_ambiguous",) if unresolved else ()),
    )
