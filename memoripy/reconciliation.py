"""Reconciliation of an incoming proposition against what is already known.

This module is pure decision logic over plain values. Storage layers read the
competing entries inside their write transaction, ask :func:`reconcile` what
to do, and apply the decision. Keeping the rules here lets the legacy engine
and the AIVA store share one definition of "same", "changed", "older", and
"in conflict".

Rules, in order:

* The same identity from the same provenance root adds no support (a
  re-ingested, quoted, or summarised copy is not corroboration). A new root
  corroborates.
* Ingest order alone never decides truth. For a single-valued slot the later
  *effective* time wins, provided the incoming source has at least the
  authority of the current one. An older effective time becomes history.
* A value established by an explicit owner correction cannot be replaced by
  evidence that was said before the correction (stale extraction output).
* For multi-valued slots, a different modality, polarity, condition, or
  exception is a conflict that stays visible unless the statement carries an
  explicit revision marker ("from now on", "no longer", "instead").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from .types import TrustLevel
from .utils import parse_timestamp

TRUST_RANK = {
    TrustLevel.QUARANTINED.value: 0,
    TrustLevel.UNTRUSTED_EXTERNAL.value: 1,
    TrustLevel.DERIVED.value: 2,
    TrustLevel.OBSERVED.value: 3,
    TrustLevel.USER_STATED.value: 4,
    TrustLevel.AUTHORITATIVE.value: 5,
}


class ReconcileAction(str, Enum):
    CREATE = "create"
    CORROBORATE = "corroborate"
    SAME_SOURCE = "same_source"
    SUPERSEDE = "supersede"
    HISTORICAL = "historical"
    CLOSE = "close"
    CONFLICT = "conflict"
    LOWER_AUTHORITY = "lower_authority"


@dataclass(frozen=True)
class SlotEntry:
    """A current memory competing for the same slot."""

    memory_id: str
    identity_key: str
    modality: str
    polarity: str
    object_key: str
    status: str
    trust: str
    valid_from: str | None
    valid_to: str | None
    established_at: str
    established_by: str
    provenance_roots: frozenset[str] = frozenset()
    cardinality: str = "many"


@dataclass(frozen=True)
class Incoming:
    identity_key: str
    modality: str
    polarity: str
    object_key: str
    trust: str
    source_class: str
    occurred_at: str
    effective_from: str | None
    effective_to: str | None
    tense: str
    cardinality: str
    provenance_roots: frozenset[str] = frozenset()
    revision_marker: bool = False


@dataclass
class ReconcileDecision:
    action: str
    target_memory_id: str | None = None
    close: list[tuple[str, str]] = field(default_factory=list)
    conflicts_with: list[str] = field(default_factory=list)
    historical_until: str | None = None
    reason_codes: list[str] = field(default_factory=list)


_OPPOSITE_MODALITIES = {
    frozenset({"must", "must_not"}),
    frozenset({"may", "must_not"}),
}
_CURRENT_STATUSES = frozenset({"active", "pending", "disputed"})


def _time(value: str | None) -> datetime | None:
    return parse_timestamp(value) if value else None


def _effective(incoming: Incoming) -> datetime:
    return _time(incoming.effective_from) or _time(incoming.occurred_at) or datetime.now(timezone.utc)


def opposite(left_modality: str, left_polarity: str, right_modality: str, right_polarity: str) -> bool:
    if frozenset({left_modality, right_modality}) in _OPPOSITE_MODALITIES:
        return True
    return left_modality == right_modality and left_polarity != right_polarity


def reconcile(incoming: Incoming, entries: list[SlotEntry]) -> ReconcileDecision:
    current = [entry for entry in entries if entry.status in _CURRENT_STATUSES]

    same = [entry for entry in current if entry.identity_key == incoming.identity_key]
    if same:
        target = same[0]
        if incoming.provenance_roots and incoming.provenance_roots <= target.provenance_roots:
            return ReconcileDecision(
                ReconcileAction.SAME_SOURCE.value,
                target.memory_id,
                reason_codes=["same_provenance_root_is_not_corroboration"],
            )
        return ReconcileDecision(
            ReconcileAction.CORROBORATE.value,
            target.memory_id,
            reason_codes=["independent_source_confirms_same_proposition"],
        )

    incoming_rank = TRUST_RANK.get(incoming.trust, 0)
    effective = _effective(incoming)
    occurred = _time(incoming.occurred_at) or effective

    if incoming.cardinality == "one":
        competitors = [entry for entry in current if entry.status != "pending"]
        if not competitors:
            if incoming.polarity == "negative":
                return ReconcileDecision(ReconcileAction.CREATE.value, reason_codes=["negative_statement_without_current_value"])
            return ReconcileDecision(ReconcileAction.CREATE.value, reason_codes=["new_slot"])
        head = max(competitors, key=lambda entry: _time(entry.valid_from) or datetime.min.replace(tzinfo=timezone.utc))
        head_from = _time(head.valid_from) or _time(head.established_at)
        head_rank = TRUST_RANK.get(head.trust, 0)

        if incoming.polarity == "negative":
            if incoming.object_key == head.object_key:
                return ReconcileDecision(
                    ReconcileAction.CLOSE.value,
                    head.memory_id,
                    close=[(head.memory_id, incoming.effective_from or incoming.occurred_at)],
                    reason_codes=["explicit_end_of_current_value"],
                )
            return ReconcileDecision(ReconcileAction.CREATE.value, reason_codes=["negative_statement_about_other_value"])

        if incoming.tense == "past" or (
            incoming.effective_to is not None
            and head_from is not None
            and (_time(incoming.effective_to) or effective) <= head_from
        ):
            return ReconcileDecision(
                ReconcileAction.HISTORICAL.value,
                head.memory_id,
                historical_until=incoming.effective_to or head.valid_from,
                reason_codes=["past_statement_recorded_as_history"],
            )

        if head.established_by == "owner_correction":
            corrected_at = _time(head.established_at)
            if corrected_at is not None and occurred < corrected_at:
                return ReconcileDecision(
                    ReconcileAction.HISTORICAL.value,
                    head.memory_id,
                    historical_until=head.established_at,
                    reason_codes=["said_before_owner_correction_cannot_replace_it"],
                )

        if head_from is not None and effective < head_from:
            return ReconcileDecision(
                ReconcileAction.HISTORICAL.value,
                head.memory_id,
                historical_until=head.valid_from,
                reason_codes=["late_arriving_older_evidence_preserved_as_history"],
            )

        if incoming_rank < head_rank:
            return ReconcileDecision(
                ReconcileAction.LOWER_AUTHORITY.value,
                head.memory_id,
                conflicts_with=[head.memory_id],
                reason_codes=["lower_authority_claim_kept_pending"],
            )

        return ReconcileDecision(
            ReconcileAction.SUPERSEDE.value,
            head.memory_id,
            close=[(head.memory_id, incoming.effective_from or incoming.occurred_at)],
            reason_codes=["later_effective_value_replaces_current"],
        )

    # Multi-valued slots: different identity in the same slot.
    competing = [entry for entry in current if entry.identity_key != incoming.identity_key]
    if not competing:
        return ReconcileDecision(ReconcileAction.CREATE.value, reason_codes=["new_slot"])
    if incoming.revision_marker:
        replaceable = [entry for entry in competing if TRUST_RANK.get(entry.trust, 0) <= incoming_rank]
        if replaceable:
            return ReconcileDecision(
                ReconcileAction.SUPERSEDE.value,
                replaceable[0].memory_id,
                close=[(entry.memory_id, incoming.effective_from or incoming.occurred_at) for entry in replaceable],
                reason_codes=["explicit_revision_replaces_previous_statement"],
            )
    higher = [entry for entry in competing if TRUST_RANK.get(entry.trust, 0) > incoming_rank]
    if higher:
        return ReconcileDecision(
            ReconcileAction.LOWER_AUTHORITY.value,
            None,
            conflicts_with=[entry.memory_id for entry in higher],
            reason_codes=["contradicts_higher_authority"],
        )
    return ReconcileDecision(
        ReconcileAction.CONFLICT.value,
        None,
        conflicts_with=[entry.memory_id for entry in competing],
        reason_codes=[
            "opposite_modality_or_polarity"
            if any(opposite(entry.modality, entry.polarity, incoming.modality, incoming.polarity) for entry in competing)
            else "different_conditions_in_same_slot"
        ],
    )
