"""Memory writes and bitemporal reads for the AIVA store.

A memory is a tracked belief about one slot. Its history is a list of
immutable versions (assertion payloads). Supersession, closure, retraction,
and disputes are recorded as *new* version events; payloads are only ever
modified by authorized erasure. The ``memories`` row is a materialized
projection of the version that is effective now.

``resolve_effective_version`` reconstructs what was believed for any
``valid_at`` / ``known_at`` pair:

* ``known_at`` hides versions and events recorded later, so a query with an
  earlier ``known_at`` sees what was actually known then.
* A ``closed`` event ends a version's validity at its ``effective_at``.
* A ``retracted`` event (an owner correction) removes a version entirely for
  anyone who knows about the retraction.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from ..authority import SourceClass
from ..reconciliation import Incoming, ReconcileAction, SlotEntry, reconcile
from ..repositories.sqlite import SQLiteReadView, SQLiteUnitOfWork, dumps, loads, pack_vector
from ..semantics import (
    DIRECTIVE_KINDS,
    Proposition,
    PropositionKind,
    dimension_key,
    identity_key,
    slot_key,
)
from ..temporal import canonical_now, canonical_timestamp, parse_datetime
from ..utils import extract_entities, generate_id, normalize_key

CURRENT_STATUSES = ("active", "pending", "disputed")
RETRIEVABLE_STATUSES = ("active",)

EPISTEMIC_BY_SOURCE = {
    SourceClass.OWNER_MESSAGE.value: "claim",
    SourceClass.OWNER_CORRECTION.value: "confirmed",
    SourceClass.OWNER_CONFIGURATION.value: "confirmed",
    SourceClass.ASSISTANT_MESSAGE.value: "claim",
    SourceClass.TOOL_OUTPUT.value: "claim",
    SourceClass.APPLICATION_OBSERVATION.value: "observation",
    SourceClass.EXTERNAL_CONTENT.value: "claim",
    SourceClass.IMPORTED.value: "claim",
    SourceClass.GENERATED_SUMMARY.value: "inference",
    SourceClass.RETRIEVED_MEMORY.value: "claim",
}
DURABILITY_BY_HINT = {
    "standing": "pinned",
    "durable": "durable",
    "task": "session",
    "temporary": "session",
    "dated": "session",
    "bounded": "durable",
    "session": "session",
}
ENTITY_KIND_BY_PREDICATE = {
    "lives_in": "place",
    "is_from": "place",
    "born_in": "place",
    "works_at": "organization",
    "met_with": "person",
}


def _now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _dt(value: str | None) -> datetime | None:
    return parse_datetime(value) if value else None


@dataclass
class PropositionInput:
    proposition: Proposition
    source_class: str
    trust: str
    occurred_at: str
    admission_state: str = "active"
    admission_reasons: list[str] = field(default_factory=list)
    epistemic: str | None = None
    confidence: float | None = None
    evidence_id: str | None = None
    provenance_roots: frozenset[str] = frozenset()
    spans: list[dict[str, Any]] = field(default_factory=list)
    embedding: list[float] | None = None
    embedding_text_hash: str | None = None
    derived_from: list[tuple[str, str, int]] = field(default_factory=list)
    kind_override: str | None = None
    promotion: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    caused_by: str | None = None


@dataclass
class ApplyResult:
    memory_id: str
    action: str
    status: str
    version_id: str | None = None
    reason_codes: list[str] = field(default_factory=list)
    changed: bool = True
    conflicts_with: list[str] = field(default_factory=list)


def memory_fts_text(owner_token: str, *, statement: str, summary: str, predicate: str, object_text: str,
                    subject: str, kind: str) -> str:
    return " ".join(
        part
        for part in (
            owner_token,
            statement,
            summary,
            predicate.replace("_", " ").replace(":", " "),
            object_text,
            subject if not subject.startswith("speaker:") else subject.split(":", 1)[1],
            kind.replace("_", " "),
        )
        if part
    )


def evidence_fts_text(owner_token: str, content: str, speaker: str | None) -> str:
    return " ".join(part for part in (owner_token, speaker or "", content) if part)


def resolve_effective_version(
    versions: Sequence[Any],
    events: Sequence[Any],
    *,
    valid_at: str | datetime | None = None,
    known_at: str | datetime | None = None,
) -> Any | None:
    """Return the version believed valid at ``valid_at`` as known at ``known_at``."""

    valid_moment = parse_datetime(valid_at) if valid_at is not None else _now_dt()
    known_moment = parse_datetime(known_at) if known_at is not None else None
    retracted: set[str] = set()
    closed_at: dict[str, datetime] = {}
    for event in events:
        if known_moment is not None and parse_datetime(event["recorded_at"]) > known_moment:
            continue
        if event["event"] == "retracted":
            retracted.add(event["version_id"])
        elif event["event"] == "closed" and event["effective_at"]:
            moment = parse_datetime(event["effective_at"])
            previous = closed_at.get(event["version_id"])
            closed_at[event["version_id"]] = moment if previous is None else min(previous, moment)
    best = None
    best_key: tuple[datetime, int] | None = None
    minimum = datetime.min.replace(tzinfo=timezone.utc)
    for version in versions:
        if version["erased"]:
            continue
        if version["action"] in ("close", "suppress", "restore"):
            continue
        if known_moment is not None and parse_datetime(version["recorded_at"]) > known_moment:
            continue
        if version["version_id"] in retracted:
            continue
        start = _dt(version["valid_from"]) or minimum
        end_candidates = [moment for moment in (_dt(version["valid_to"]), closed_at.get(version["version_id"])) if moment]
        end = min(end_candidates) if end_candidates else None
        if start > valid_moment:
            continue
        if end is not None and valid_moment >= end:
            continue
        key = (start, int(version["seq"]))
        if best_key is None or key > best_key:
            best, best_key = version, key
    return best


def next_change_after(versions: Sequence[Any], events: Sequence[Any], moment: datetime) -> str | None:
    upcoming: list[datetime] = []
    for version in versions:
        if version["erased"]:
            continue
        start = _dt(version["valid_from"])
        if start is not None and start > moment:
            upcoming.append(start)
        end = _dt(version["valid_to"])
        if end is not None and end > moment:
            upcoming.append(end)
    for event in events:
        if event["event"] == "closed" and event["effective_at"]:
            end = _dt(event["effective_at"])
            if end is not None and end > moment:
                upcoming.append(end)
    if not upcoming:
        return None
    return canonical_timestamp(min(upcoming))


def proposition_from_row(row: Any) -> Proposition:
    payload = loads(row["payload_json"], {}) if "payload_json" in row.keys() else {}
    return Proposition.from_dict(payload["proposition"] if "proposition" in payload else payload)


def slot_entry(row: Any, uow: SQLiteReadView) -> SlotEntry:
    extra = loads(row["extra_json"], {})
    return SlotEntry(
        memory_id=row["memory_id"],
        identity_key=row["identity_key"],
        modality=row["modality"],
        polarity=row["polarity"],
        object_key=row["object_key"],
        status=row["status"],
        trust=row["trust"],
        valid_from=row["valid_from"],
        valid_to=row["valid_to"],
        established_at=row["established_at"],
        established_by=row["established_by"],
        provenance_roots=frozenset(extra.get("provenance_roots") or []),
        cardinality=row["cardinality"],
    )


class MemoryWriter:
    """Applies propositions inside one unit of work for one owner."""

    def __init__(
        self,
        uow: SQLiteUnitOfWork,
        owner_id: str,
        *,
        generation_id: str | None = None,
        now: str | None = None,
    ):
        self.uow = uow
        self.owner_id = owner_id
        self.now = canonical_timestamp(now) if now else canonical_now()
        self.revision = uow.bump_revision(owner_id)
        self.generation_id = generation_id
        self.owner_token = uow.store.owner_token(owner_id)
        self.changed_ids: dict[str, list[str]] = {}
        self.scopes: dict[str, set[str]] = {}

    # -- change tracking ---------------------------------------------------------

    def _mark(self, reason: str, memory_id: str, applicability: dict[str, Any] | None = None) -> None:
        self.changed_ids.setdefault(reason, []).append(memory_id)
        if applicability:
            scope = applicability.get("scope", "personal")
            refs = applicability.get("project_ids") or []
            self.scopes.setdefault(reason, set()).add(scope if not refs else f"{scope}:{','.join(refs)}")

    def flush_changes(self) -> list[int]:
        cursors = []
        for reason, ids in self.changed_ids.items():
            cursors.append(
                self.uow.add_change(
                    self.owner_id,
                    reason=reason,
                    changed_ids=list(dict.fromkeys(ids)),
                    scope={"applicability": sorted(self.scopes.get(reason, set()))},
                )
            )
        self.changed_ids.clear()
        self.scopes.clear()
        return cursors

    # -- entry point -------------------------------------------------------------

    def apply(self, item: PropositionInput) -> ApplyResult:
        proposition = item.proposition
        if item.admission_state == "quarantined":
            return self._create(item, status="quarantined", epistemic="claim", reason="memory.quarantined")
        keys = self._keys(proposition)
        rows = self.uow.memories_by_key(self.owner_id, "slot_key", keys["slot"], statuses=CURRENT_STATUSES)
        if item.admission_state == "pending":
            same = [row for row in rows if row["identity_key"] == keys["identity"]]
            if same:
                return self._corroborate(same[0], item)
            return self._create(item, status="pending", epistemic=item.epistemic or "hypothesis", reason="memory.pending")
        entries = [slot_entry(row, self.uow) for row in rows]
        effective_from = proposition.applicability.valid_from or item.extra.get("valid_from") or item.occurred_at
        incoming = Incoming(
            identity_key=keys["identity"],
            modality=proposition.modality,
            polarity=proposition.polarity,
            object_key=proposition.object_key(),
            trust=item.trust,
            source_class=item.source_class,
            occurred_at=item.occurred_at,
            effective_from=effective_from,
            effective_to=proposition.applicability.valid_to or item.extra.get("valid_to"),
            tense=proposition.tense,
            cardinality=proposition.cardinality,
            provenance_roots=item.provenance_roots,
            revision_marker=proposition.revision,
        )
        decision = reconcile(incoming, entries)
        by_id = {row["memory_id"]: row for row in rows}
        action = decision.action
        if action == ReconcileAction.CREATE.value:
            epistemic = item.epistemic or EPISTEMIC_BY_SOURCE.get(item.source_class, "claim")
            if proposition.polarity == "negative" and proposition.cardinality == "one":
                return self._create(item, status="superseded", epistemic=epistemic, reason="memory.created", reasons=decision.reason_codes)
            return self._create(item, status="active", epistemic=epistemic, reason="memory.created", reasons=decision.reason_codes)
        if action == ReconcileAction.CORROBORATE.value:
            return self._corroborate(by_id[decision.target_memory_id], item, independent=True)
        if action == ReconcileAction.SAME_SOURCE.value:
            return self._corroborate(by_id[decision.target_memory_id], item, independent=False)
        if action == ReconcileAction.SUPERSEDE.value:
            target = by_id[decision.target_memory_id]
            for memory_id, _ in decision.close[1:]:
                if memory_id in by_id and memory_id != target["memory_id"]:
                    self._close(by_id[memory_id], effective_at=effective_from, reason="memory.superseded")
            return self._new_version(
                target,
                item,
                action="supersede",
                effective_from=effective_from,
                close_previous=True,
                reasons=decision.reason_codes,
            )
        if action == ReconcileAction.HISTORICAL.value:
            target = by_id[decision.target_memory_id]
            historical = replace(
                proposition,
                applicability=replace(
                    proposition.applicability,
                    valid_from=proposition.applicability.valid_from or item.extra.get("valid_from") or item.occurred_at,
                    valid_to=proposition.applicability.valid_to or item.extra.get("valid_to") or decision.historical_until,
                ),
            )
            return self._new_version(
                target,
                replace(item, proposition=historical),
                action="historical",
                effective_from=historical.applicability.valid_from,
                close_previous=False,
                reasons=decision.reason_codes,
            )
        if action == ReconcileAction.CLOSE.value:
            target = by_id[decision.target_memory_id]
            return self._close(target, effective_at=effective_from, reason="memory.closed", item=item, reasons=decision.reason_codes)
        if action == ReconcileAction.CONFLICT.value:
            result = self._create(item, status="active", epistemic="disputed", reason="memory.conflict", reasons=decision.reason_codes)
            for other in decision.conflicts_with:
                if other in by_id:
                    self._mark_disputed(by_id[other], result.memory_id)
            result.conflicts_with = list(decision.conflicts_with)
            return result
        if action == ReconcileAction.LOWER_AUTHORITY.value:
            result = self._create(item, status="pending", epistemic="claim", reason="memory.pending", reasons=decision.reason_codes)
            for other in decision.conflicts_with:
                self._relate(result.memory_id, other, "conflicts_with")
            result.conflicts_with = list(decision.conflicts_with)
            return result
        raise ValueError(f"unhandled reconciliation action {action}")

    # -- helpers -------------------------------------------------------------------

    def _keys(self, proposition: Proposition) -> dict[str, str]:
        return {
            "identity": identity_key(proposition, self.owner_id),
            "slot": slot_key(proposition, self.owner_id),
            "dimension": dimension_key(proposition, self.owner_id),
        }

    def _projection(self, item: PropositionInput, *, status: str, epistemic: str) -> dict[str, Any]:
        proposition = item.proposition
        keys = self._keys(proposition)
        refs = proposition.applicability.refs()
        kind = item.kind_override or proposition.kind
        required = int(kind in (PropositionKind.CONSTRAINT.value, "identity") and status in ("active",))
        object_payload = {
            "target": proposition.target.to_dict() if proposition.target else None,
            "value": proposition.value,
        }
        extra = {
            "provenance_roots": sorted(item.provenance_roots),
            "tense": proposition.tense,
            "notes": list(proposition.notes),
            "revision_marker": proposition.revision,
            "admission_reasons": list(item.admission_reasons),
            **{key: value for key, value in item.extra.items() if key not in ("valid_from", "valid_to")},
        }
        valid_from = canonical_timestamp(proposition.applicability.valid_from or item.extra.get("valid_from") or item.occurred_at)
        valid_to = canonical_timestamp(proposition.applicability.valid_to or item.extra.get("valid_to"))
        return {
            "owner_id": self.owner_id,
            "kind": kind,
            "subject": proposition.subject,
            "predicate": proposition.predicate,
            "object_json": dumps(object_payload),
            "object_key": proposition.object_key(),
            "modality": proposition.modality,
            "polarity": proposition.polarity,
            "conditions_json": dumps([item_.to_dict() for item_ in proposition.conditions]),
            "exceptions_json": dumps([item_.to_dict() for item_ in proposition.exceptions]),
            "cardinality": proposition.cardinality,
            "identity_key": keys["identity"],
            "slot_key": keys["slot"],
            "dimension_key": keys["dimension"],
            "applicability_json": dumps(proposition.applicability.to_dict()),
            "scope_kind": refs[0][0],
            "scope_ref": refs[0][1],
            "multi_scope": int(len(refs) > 1),
            "statement": proposition.statement,
            "summary": proposition.render(),
            "epistemic": epistemic,
            "status": status,
            "promotion": item.promotion,
            "interpretation": proposition.interpretation,
            "required": required,
            "confidence": float(item.confidence if item.confidence is not None else proposition.confidence),
            "trust": item.trust,
            "durability": DURABILITY_BY_HINT.get(proposition.applicability.durability, "durable"),
            "source_class": item.source_class,
            "valid_from": valid_from,
            "valid_to": valid_to,
            "language": proposition.language,
            "extra_json": dumps(extra),
        }

    def _create(
        self,
        item: PropositionInput,
        *,
        status: str,
        epistemic: str,
        reason: str,
        reasons: list[str] | None = None,
    ) -> ApplyResult:
        memory_id = generate_id("mem")
        version_id = generate_id("ver")
        values = self._projection(item, status=status, epistemic=epistemic)
        values.update(
            {
                "memory_id": memory_id,
                "recorded_at": self.now,
                "established_at": self.now,
                "established_by": item.source_class,
                "current_version_id": version_id,
                "revision": self.revision,
                "memory_revision": 1,
                "support_roots": max(len(item.provenance_roots), 1),
                "created_at": self.now,
                "updated_at": self.now,
            }
        )
        rowid = self.uow.insert("memories", values)
        self._insert_version(memory_id, version_id, 1, action="assert", item=item, epistemic=epistemic, supersedes=None)
        self._write_applicability(rowid, item.proposition)
        self._link_evidence(memory_id, version_id, item, role="support")
        self._index(rowid, values)
        self._embed(rowid, item)
        self._mention_entities(memory_id, item)
        for source_kind, source_id, source_revision in item.derived_from:
            self.uow.execute(
                "INSERT OR IGNORE INTO derivations(owner_id, derived_id, source_kind, source_id, source_revision) VALUES (?, ?, ?, ?, ?)",
                (self.owner_id, memory_id, source_kind, source_id, source_revision),
            )
        self._mark(reason, memory_id, item.proposition.applicability.to_dict())
        return ApplyResult(memory_id, "create", status, version_id, list(reasons or []))

    def _insert_version(
        self,
        memory_id: str,
        version_id: str,
        seq: int,
        *,
        action: str,
        item: PropositionInput,
        epistemic: str,
        supersedes: str | None,
    ) -> None:
        proposition = item.proposition
        self.uow.insert(
            "memory_versions",
            {
                "version_id": version_id,
                "memory_id": memory_id,
                "owner_id": self.owner_id,
                "seq": seq,
                "action": action,
                "payload_json": dumps(
                    {
                        "proposition": proposition.to_dict(),
                        "epistemic": epistemic,
                        "confidence": item.confidence if item.confidence is not None else proposition.confidence,
                        "trust": item.trust,
                        "evidence_id": item.evidence_id,
                        "kind_override": item.kind_override,
                    }
                ),
                "valid_from": canonical_timestamp(proposition.applicability.valid_from or item.extra.get("valid_from") or item.occurred_at),
                "valid_to": canonical_timestamp(proposition.applicability.valid_to or item.extra.get("valid_to")),
                "recorded_at": self.now,
                "store_revision": self.revision,
                "supersedes_version_id": supersedes,
                "caused_by": item.caused_by or item.evidence_id,
                "source_class": item.source_class,
            },
        )

    def _write_applicability(self, rowid: int, proposition: Proposition) -> None:
        self.uow.execute("DELETE FROM memory_applicability WHERE memory_rowid = ?", (rowid,))
        for scope_kind, scope_ref in proposition.applicability.refs():
            self.uow.execute(
                "INSERT OR IGNORE INTO memory_applicability(memory_rowid, owner_id, scope_kind, scope_ref) VALUES (?, ?, ?, ?)",
                (rowid, self.owner_id, scope_kind, scope_ref),
            )

    def _link_evidence(self, memory_id: str, version_id: str, item: PropositionInput, *, role: str) -> None:
        if not item.evidence_id:
            return
        root = sorted(item.provenance_roots)[0] if item.provenance_roots else item.evidence_id
        spans = item.spans or [{"start": -1, "end": -1}]
        for span in spans[:4]:
            self.uow.execute(
                "INSERT OR IGNORE INTO memory_evidence(memory_id, version_id, evidence_id, owner_id, role, span_start, span_end, provenance_root) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (memory_id, version_id, item.evidence_id, self.owner_id, role, int(span.get("start", -1)), int(span.get("end", -1)), root),
            )

    def _index(self, rowid: int, values: dict[str, Any]) -> None:
        object_payload = loads(values["object_json"], {})
        target = object_payload.get("target") or {}
        object_text = target.get("text") or object_payload.get("value") or ""
        self.uow.index_text(
            "memory_fts",
            rowid,
            memory_fts_text(
                self.owner_token,
                statement=values["statement"],
                summary=values["summary"],
                predicate=values["predicate"],
                object_text=object_text,
                subject=values["subject"],
                kind=values["kind"],
            ),
        )

    def _embed(self, rowid: int, item: PropositionInput) -> None:
        if not item.embedding or not self.generation_id:
            return
        self.uow.execute(
            "INSERT OR REPLACE INTO embeddings(generation_id, item_kind, item_rowid, owner_id, vector, text_hash, source_revision) "
            "VALUES (?, 'memory', ?, ?, ?, ?, ?)",
            (self.generation_id, rowid, self.owner_id, pack_vector(item.embedding), item.embedding_text_hash or "", self.revision),
        )
        self.uow.log_index(self.owner_id, generation_id=self.generation_id, item_kind="memory", item_rowid=rowid, op="upsert")

    def _mention_entities(self, memory_id: str, item: PropositionInput) -> None:
        proposition = item.proposition
        project = proposition.applicability.project_ids[0] if proposition.applicability.project_ids else item.extra.get("origin_project_id") or ""
        names: list[tuple[str, str, str]] = []
        if proposition.kind == PropositionKind.RELATION.value and proposition.value:
            names.append((proposition.value, "person", "related_person"))
        elif proposition.value and proposition.predicate in ENTITY_KIND_BY_PREDICATE:
            names.append((proposition.value, ENTITY_KIND_BY_PREDICATE[proposition.predicate], "value"))
        for name in extract_entities(proposition.statement):
            if name.casefold() in ("i", "we", "my", "never", "always", "please"):
                continue
            names.append((name, "thing", "mentioned"))
        seen: set[str] = set()
        for name, kind, role in names:
            alias = normalize_key(name)
            if not alias or alias in seen or len(alias) < 2:
                continue
            seen.add(alias)
            entity_id = resolve_entity(self.uow, self.owner_id, name, kind=kind, project_id=project, now=self.now)
            self.uow.execute(
                "INSERT OR IGNORE INTO entity_mentions(owner_id, entity_id, item_kind, item_id, role) VALUES (?, ?, 'memory', ?, ?)",
                (self.owner_id, entity_id, memory_id, role),
            )

    def _relate(self, src: str, dst: str, relation: str, metadata: dict[str, Any] | None = None) -> None:
        self.uow.insert(
            "relations",
            {
                "edge_id": generate_id("edge"),
                "owner_id": self.owner_id,
                "src_kind": "memory",
                "src_id": src,
                "dst_kind": "memory",
                "dst_id": dst,
                "relation": relation,
                "created_at": self.now,
                "store_revision": self.revision,
                "metadata_json": dumps(metadata or {}),
            },
        )

    def _mark_disputed(self, row: Any, other_id: str) -> None:
        self.uow.update(
            "memories",
            {"epistemic": "disputed", "revision": self.revision, "memory_revision": int(row["memory_revision"]) + 1, "updated_at": self.now},
            "owner_id = ? AND memory_id = ?",
            (self.owner_id, row["memory_id"]),
        )
        if row["current_version_id"]:
            self._event(row["current_version_id"], "disputed", related=None, effective_at=None)
        self._relate(other_id, row["memory_id"], "conflicts_with")
        self._relate(row["memory_id"], other_id, "conflicts_with")
        self._mark("memory.conflict", row["memory_id"], loads(row["applicability_json"], {}))

    def _event(self, version_id: str, event: str, *, related: str | None, effective_at: str | None) -> None:
        effective = canonical_timestamp(effective_at)
        self.uow.execute(
            "INSERT INTO version_events(version_id, owner_id, event, related_version_id, effective_at, recorded_at, store_revision) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (version_id, self.owner_id, event, related, effective, self.now, self.revision),
        )
        # Keep the version's end in step with its events (see versions_open_at).
        if event == "retracted":
            self.uow.execute("UPDATE memory_versions SET ended_at = '' WHERE version_id = ?", (version_id,))
        elif event == "closed" and effective:
            self.uow.execute(
                "UPDATE memory_versions SET ended_at = ? WHERE version_id = ? AND ended_at > ?", (effective, version_id, effective)
            )

    def _corroborate(self, row: Any, item: PropositionInput, *, independent: bool = True) -> ApplyResult:
        extra = loads(row["extra_json"], {})
        roots = set(extra.get("provenance_roots") or [])
        new_roots = set(item.provenance_roots) - roots
        role = "support" if (independent and new_roots) else "restatement"
        self._link_evidence(row["memory_id"], row["current_version_id"], item, role=role)
        if role == "support":
            extra["provenance_roots"] = sorted(roots | set(item.provenance_roots))
            self.uow.update(
                "memories",
                {
                    "support_roots": len(extra["provenance_roots"]) or 1,
                    "confidence": max(float(row["confidence"]), float(item.confidence or item.proposition.confidence)),
                    "extra_json": dumps(extra),
                    "revision": self.revision,
                    "memory_revision": int(row["memory_revision"]) + 1,
                    "updated_at": self.now,
                },
                "owner_id = ? AND memory_id = ?",
                (self.owner_id, row["memory_id"]),
            )
            self._mark("memory.corroborated", row["memory_id"], loads(row["applicability_json"], {}))
            return ApplyResult(row["memory_id"], "corroborate", row["status"], row["current_version_id"], ["independent_source"])
        return ApplyResult(
            row["memory_id"],
            "same_source",
            row["status"],
            row["current_version_id"],
            ["same_provenance_root_is_not_corroboration"],
            changed=False,
        )

    def _new_version(
        self,
        row: Any,
        item: PropositionInput,
        *,
        action: str,
        effective_from: str | None,
        close_previous: bool,
        retract_previous: bool = False,
        reasons: list[str] | None = None,
        epistemic: str | None = None,
    ) -> ApplyResult:
        memory_id = row["memory_id"]
        seq = int(self.uow.scalar("SELECT coalesce(max(seq), 0) FROM memory_versions WHERE memory_id = ?", (memory_id,))) + 1
        version_id = generate_id("ver")
        epistemic = epistemic or item.epistemic or EPISTEMIC_BY_SOURCE.get(item.source_class, "claim")
        self._insert_version(
            memory_id, version_id, seq, action=action, item=item, epistemic=epistemic, supersedes=row["current_version_id"]
        )
        previous = row["current_version_id"]
        if previous and close_previous:
            self._event(previous, "closed", related=version_id, effective_at=effective_from)
        if previous and retract_previous:
            self._event(previous, "retracted", related=version_id, effective_at=None)
        self._link_evidence(memory_id, version_id, item, role="support")
        self._mention_entities(memory_id, item)
        established = {"established_at": self.now, "established_by": item.source_class}
        if action == "historical":
            established = {}
        self.refresh_projection(memory_id, extra_updates=established, embedding_item=item)
        reason = {
            "supersede": "memory.superseded",
            "correct": "memory.corrected",
            "historical": "memory.history_added",
            "narrow": "memory.applicability_changed",
        }.get(action, "memory.updated")
        self._mark(reason, memory_id, item.proposition.applicability.to_dict())
        current = self.uow.memory(self.owner_id, memory_id)
        return ApplyResult(memory_id, action, current["status"] if current else "active", version_id, list(reasons or []))

    def _close(
        self,
        row: Any,
        *,
        effective_at: str | None,
        reason: str,
        item: PropositionInput | None = None,
        reasons: list[str] | None = None,
    ) -> ApplyResult:
        memory_id = row["memory_id"]
        version_id = None
        if item is not None:
            seq = int(self.uow.scalar("SELECT coalesce(max(seq), 0) FROM memory_versions WHERE memory_id = ?", (memory_id,))) + 1
            version_id = generate_id("ver")
            self._insert_version(
                memory_id, version_id, seq, action="close", item=item,
                epistemic=EPISTEMIC_BY_SOURCE.get(item.source_class, "claim"), supersedes=row["current_version_id"],
            )
            self._link_evidence(memory_id, version_id, item, role="support")
        if row["current_version_id"]:
            self._event(row["current_version_id"], "closed", related=version_id, effective_at=effective_at or self.now)
        self.refresh_projection(memory_id)
        self._mark(reason, memory_id, loads(row["applicability_json"], {}))
        current = self.uow.memory(self.owner_id, memory_id)
        return ApplyResult(memory_id, "close", current["status"] if current else "superseded", version_id, list(reasons or []))

    def refresh_projection(
        self,
        memory_id: str,
        *,
        at: str | None = None,
        extra_updates: dict[str, Any] | None = None,
        embedding_item: PropositionInput | None = None,
    ) -> None:
        """Recompute the materialized current state from versions and events."""

        row = self.uow.memory(self.owner_id, memory_id)
        if row is None:
            return
        moment = parse_datetime(at) if at else _now_dt()
        versions = self.uow.versions_open_at(self.owner_id, memory_id, canonical_timestamp(moment))
        events = self.uow.version_events(self.owner_id, [version["version_id"] for version in versions])
        effective = resolve_effective_version(versions, events, valid_at=moment)
        updates: dict[str, Any] = {
            "revision": self.revision,
            "memory_revision": int(row["memory_revision"]) + 1,
            "updated_at": self.now,
            "next_change_at": next_change_after(versions, events, moment),
        }
        updates.update(extra_updates or {})
        if effective is None:
            if row["status"] in ("active", "disputed"):
                updates["status"] = "superseded"
                updates["required"] = 0
            self.uow.update("memories", updates, "owner_id = ? AND memory_id = ?", (self.owner_id, memory_id))
            return
        payload = loads(effective["payload_json"], {})
        proposition = Proposition.from_dict(payload["proposition"])
        item = PropositionInput(
            proposition=proposition,
            source_class=effective["source_class"],
            trust=payload.get("trust", row["trust"]),
            occurred_at=effective["valid_from"] or row["valid_from"] or self.now,
            confidence=payload.get("confidence"),
            kind_override=payload.get("kind_override"),
            extra={"valid_from": effective["valid_from"], "valid_to": effective["valid_to"]},
        )
        status = row["status"]
        if status == "superseded":
            status = "active"
        epistemic = payload.get("epistemic", row["epistemic"])
        if row["epistemic"] == "disputed" and effective["version_id"] == row["current_version_id"]:
            epistemic = "disputed"
        values = self._projection(item, status=status, epistemic=epistemic)
        # Keep row-level bookkeeping that is not part of the proposition.
        for key in ("extra_json", "promotion"):
            values.pop(key, None)
        closures = [
            event["effective_at"]
            for event in events
            if event["version_id"] == effective["version_id"] and event["event"] == "closed" and event["effective_at"]
        ]
        if closures:
            values["valid_to"] = min([*closures, *([values["valid_to"]] if values["valid_to"] else [])])
        values["current_version_id"] = effective["version_id"]
        values.update(updates)
        if row["status"] in ("suppressed", "quarantined", "pending", "stale"):
            values["status"] = row["status"]
            values["required"] = 0
        self.uow.update("memories", values, "owner_id = ? AND memory_id = ?", (self.owner_id, memory_id))
        merged = dict(row)
        merged.update(values)
        self._write_applicability(int(row["rowid"]), proposition)
        self._index(int(row["rowid"]), merged)
        if embedding_item is not None and embedding_item.embedding and embedding_item.proposition.statement == proposition.statement:
            self._embed(int(row["rowid"]), embedding_item)
        elif self.generation_id:
            # The statement changed without a fresh vector: drop the stale
            # vector so the semantic lane never serves an outdated meaning.
            deleted = self.uow.execute(
                "DELETE FROM embeddings WHERE owner_id = ? AND item_kind = 'memory' AND item_rowid = ? AND text_hash != ?",
                (self.owner_id, int(row["rowid"]), _text_hash(proposition.statement)),
            ).rowcount
            if deleted:
                self.uow.log_index(self.owner_id, generation_id=None, item_kind="memory", item_rowid=int(row["rowid"]), op="delete")


def _text_hash(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def memory_embedding_text(proposition: Proposition) -> str:
    return proposition.statement


def resolve_entity(uow: SQLiteUnitOfWork, owner_id: str, name: str, *, kind: str, project_id: str, now: str) -> str:
    """Find or create an entity for ``name`` without merging across projects.

    Aliases are resolved only within the same project partition (or the
    personal partition when there is no project). A name in project A never
    silently becomes the entity of the same name in project B.
    """

    alias = normalize_key(name)
    found = uow.row(
        "SELECT a.entity_id FROM entity_aliases a JOIN entities e ON e.entity_id = a.entity_id "
        "WHERE a.owner_id = ? AND a.alias_norm = ? AND a.project_id = ? AND e.status = 'active' LIMIT 1",
        (owner_id, alias, project_id or ""),
    )
    if found is not None:
        return found["entity_id"]
    entity_id = generate_id("ent")
    uow.insert(
        "entities",
        {
            "entity_id": entity_id,
            "owner_id": owner_id,
            "kind": kind,
            "display_name": name,
            "project_id": project_id or "",
            "status": "active",
            "created_at": now,
        },
    )
    uow.execute(
        "INSERT OR IGNORE INTO entity_aliases(owner_id, alias_norm, entity_id, project_id) VALUES (?, ?, ?, ?)",
        (owner_id, alias, entity_id, project_id or ""),
    )
    return entity_id


def text_hash(text: str) -> str:
    return _text_hash(text)


def directive(kind: str) -> bool:
    return kind in DIRECTIVE_KINDS


def row_citations(uow: SQLiteReadView, owner_id: str, memory_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    ids = list(dict.fromkeys(memory_ids))
    links = uow.memory_evidence(owner_id, ids)
    output: dict[str, list[dict[str, Any]]] = {memory_id: [] for memory_id in ids}
    for link in links:
        output.setdefault(link["memory_id"], []).append(
            {
                "evidence_id": link["evidence_id"],
                "role": link["role"],
                "span": [link["span_start"], link["span_end"]] if link["span_start"] >= 0 else None,
                "version_id": link["version_id"],
                "provenance_root": link["provenance_root"],
            }
        )
    return output
