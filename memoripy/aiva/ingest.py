"""Two-stage durable capture.

Stage 1 (``capture``): verify the caller, validate the envelope, redact
secrets, and persist accepted evidence plus a durable extraction job in one
short transaction. The receipt says the *evidence* is durable; memory
extraction is reported separately as pending.

Stage 2 (``run_extract_job``): read the evidence, run deterministic and
optional model-assisted extraction and embeddings outside any transaction,
then re-read and reconcile inside one short transaction that first checks the
job lease and the owner's privacy epoch, so stale work cannot resurrect
erased material or overwrite a newer correction.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from ..admission import AdmissionConfig, DefaultAdmissionPolicy
from ..assisted import AssistedExtractionConfig, AssistedMemoryExtractor, StructuredExtractionError
from ..authority import (
    LEGACY_SOURCE_TYPE,
    SPEAKER_FOR_SOURCE,
    CallerAuthority,
    Capability,
    SourceClass,
    trust_for,
)
from ..extractors import MemoryCandidate
from ..repositories.sqlite import SQLiteUnitOfWork, dumps, loads, pack_vector
from ..semantics import (
    DIRECTIVE_KINDS,
    Applicability,
    ParseContext,
    Proposition,
    PropositionKind,
    Target,
    cardinality_for,
    identity_key,
    parse_propositions,
)
from ..sensitive import redact_secrets
from ..spans import Span
from ..temporal import canonical_in, canonical_now, infer_temporal_bounds
from ..types import EvidenceItem, MemoryAction, MemoryScope
from ..utils import generate_id, normalize_key, stable_hash
from .config import JOB_PRIORITY, REFLECT_PRIORITY
from .contracts import (
    CaptureEvent,
    CaptureRequest,
    IdempotencyConflictError,
    PermissionDeniedError,
)
from .jobs import LeasedJob
from .memories import MemoryWriter, PropositionInput, evidence_fts_text, resolve_entity, text_hash
from .providers import ProviderError, identity_of

if TYPE_CHECKING:
    from .facade import AivaMemory

OWNER_SOURCES = frozenset(
    {SourceClass.OWNER_MESSAGE.value, SourceClass.OWNER_CORRECTION.value, SourceClass.OWNER_CONFIGURATION.value}
)
VERIFICATION_BY_SOURCE = {
    SourceClass.OWNER_MESSAGE.value: "owner_reported",
    SourceClass.OWNER_CORRECTION.value: "owner_reported",
    SourceClass.OWNER_CONFIGURATION.value: "owner_reported",
    SourceClass.ASSISTANT_MESSAGE.value: "assistant_claim",
    SourceClass.TOOL_OUTPUT.value: "unverified",
    SourceClass.EXTERNAL_CONTENT.value: "unverified",
    SourceClass.IMPORTED.value: "unverified",
}
VERIFIED_OUTCOMES = frozenset({"attested", "owner_reported"})
_KIND_TO_LEGACY = {
    "constraint": "constraint",
    "permission": "permission",
    "preference": "preference",
    "profile_attribute": "profile_attribute",
    "relation": "relation",
    "decision": "decision",
    "commitment": "commitment",
}


@dataclass
class PreparedEvent:
    event: CaptureEvent
    evidence_id: str
    content: str
    content_hash: str
    redactions: dict[str, Any]
    trust: str
    speaker: str | None
    source_event_token: str
    rejected_reason: str | None = None
    attested: dict[str, Any] = field(default_factory=dict)


class Ingestor:
    def __init__(self, memory: AivaMemory):
        self.memory = memory
        self.admission = DefaultAdmissionPolicy(AdmissionConfig())

    # ------------------------------------------------------------------
    # Stage 1
    # ------------------------------------------------------------------

    def capture(
        self,
        authority: CallerAuthority,
        request: CaptureRequest | dict[str, Any],
        *,
        idempotency_key: str | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        memory = self.memory
        config = memory.config
        authority.require(Capability.CAPTURE)
        if not isinstance(request, CaptureRequest):
            request = CaptureRequest.from_dict(
                request, max_events=config.max_events_per_capture, max_content=config.max_evidence_chars
            )
        origin = request.origin
        if origin.project_id is not None:
            try:
                authority.require_project(origin.project_id)
            except PermissionError as exc:
                raise PermissionDeniedError(str(exc)) from exc
        for event in request.events:
            try:
                authority.require_source(event.source_class)
            except PermissionError as exc:
                raise PermissionDeniedError(str(exc), details={"source_class": event.source_class}) from exc
            if event.source_class == SourceClass.OWNER_CORRECTION.value and not authority.has(Capability.CORRECT):
                raise PermissionDeniedError("owner corrections require memory.correct")
            if event.source_class == SourceClass.OWNER_CONFIGURATION.value and not authority.has(Capability.WRITE_STRUCTURED):
                raise PermissionDeniedError("owner configuration requires memory.write.structured")
            if event.attested:
                if event.source_class != SourceClass.APPLICATION_OBSERVATION.value:
                    raise PermissionDeniedError("only application observations may carry attested fields")
                if not authority.has(Capability.ATTEST) or not authority.attestor_id:
                    raise PermissionDeniedError("attested fields require memory.attest and an attestor identity")
        owner = authority.owner_id
        digest = stable_hash("capture", request.to_dict())
        prepared = [self._prepare(owner, event, origin, authority) for event in request.events]

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            uow.ensure_owner(owner)
            if idempotency_key:
                existing = uow.idempotency(owner, authority.principal_id, "capture", idempotency_key)
                if existing is not None:
                    if existing["request_digest"] != digest:
                        raise IdempotencyConflictError(
                            "idempotency key reused with a different capture payload",
                            details={"idempotency_key": idempotency_key},
                        )
                    return {**loads(existing["response_json"], {}), "replayed": True}
            revoked = uow.revoked_tokens(owner, [item.source_event_token for item in prepared])
            revision = uow.bump_revision(owner)
            now = canonical_now()
            capture_id = generate_id("cap")
            if origin.project_id:
                uow.upsert_project(owner, origin.project_id, origin.project_name)
            results: list[dict[str, Any]] = []
            accepted: list[str] = []
            redaction_report: list[dict[str, Any]] = []
            outcome_projects: set[str] = set()
            for item in prepared:
                event = item.event
                if item.source_event_token in revoked:
                    results.append(
                        {"source_event_id": event.source_event_id, "status": "rejected", "reason": "revoked_source"}
                    )
                    continue
                if item.rejected_reason:
                    results.append(
                        {"source_event_id": event.source_event_id, "status": "rejected", "reason": item.rejected_reason}
                    )
                    continue
                existing = uow.evidence_by_source_event(owner, event.source_event_id)
                if existing is not None:
                    if existing["content_hash"] == item.content_hash:
                        results.append(
                            {
                                "source_event_id": event.source_event_id,
                                "evidence_id": existing["evidence_id"],
                                "status": "duplicate",
                            }
                        )
                    else:
                        results.append(
                            {
                                "source_event_id": event.source_event_id,
                                "status": "rejected",
                                "reason": "source_event_id_reused_with_different_content",
                            }
                        )
                    continue
                roots = self._provenance_roots(uow, owner, item)
                episode_id = self._episode_for(uow, owner, event, origin, now=now, revision=revision)
                rowid = uow.insert(
                    "evidence",
                    {
                        "evidence_id": item.evidence_id,
                        "owner_id": owner,
                        "source_event_id": event.source_event_id,
                        "caller_id": authority.principal_id,
                        "source_class": event.source_class,
                        "speaker": item.speaker,
                        "author": event.author,
                        "session_id": origin.session_id,
                        "activity_id": origin.activity_id,
                        "project_id": origin.project_id,
                        "application": origin.application,
                        "connector": origin.connector,
                        "source_document": origin.source_document,
                        "episode_id": episode_id,
                        "occurred_at": event.occurred_at,
                        "occurred_precision": event.occurred_precision,
                        "source_timezone": event.source_timezone,
                        "ingested_at": now,
                        "content": item.content,
                        "content_hash": item.content_hash,
                        "content_state": "redacted" if item.redactions.get("redacted") else "original",
                        "redactions_json": dumps(item.redactions),
                        "modality": event.modality,
                        "retention_policy": event.retention,
                        "source_refs_json": dumps([dict(ref) for ref in event.source_refs] + [{"kind": "artifact", "ref": ref} for ref in event.artifact_refs]),
                        "provenance_roots_json": dumps(sorted(roots)),
                        "attested_json": dumps(item.attested),
                        "attestor_id": authority.attestor_id if item.attested else None,
                        "outcome_json": dumps(event.outcome.to_dict()) if event.outcome else None,
                        "trust": item.trust,
                        "status": "active",
                        "capture_id": capture_id,
                        "ingest_revision": revision,
                    },
                )
                uow.index_text("evidence_fts", rowid, evidence_fts_text(uow.store.owner_token(owner), item.content, item.speaker))
                self._append_episode_item(uow, owner, episode_id, "evidence", item.evidence_id, "event", now)
                for participant in event.participants:
                    entity_id = resolve_entity(uow, owner, participant, kind="person", project_id=origin.project_id or "", now=now)
                    uow.execute(
                        "INSERT OR IGNORE INTO entity_mentions(owner_id, entity_id, item_kind, item_id, role) VALUES (?, ?, 'evidence', ?, 'participant')",
                        (owner, entity_id, item.evidence_id),
                    )
                if event.outcome is not None:
                    verification = self._verification(event, item)
                    self._record_attempt(uow, owner, event, item, origin, episode_id, verification, now)
                    if verification in VERIFIED_OUTCOMES and origin.project_id:
                        outcome_projects.add(origin.project_id)
                    elif verification in VERIFIED_OUTCOMES:
                        outcome_projects.add("")
                if item.redactions.get("redacted"):
                    redaction_report.append({"evidence_id": item.evidence_id, "kinds": item.redactions.get("kinds", [])})
                accepted.append(item.evidence_id)
                results.append(
                    {"source_event_id": event.source_event_id, "evidence_id": item.evidence_id, "status": "accepted"}
                )
            job_ids: list[str] = []
            if accepted:
                priority = min(JOB_PRIORITY.get(item.event.source_class, 50) for item in prepared if item.evidence_id in accepted)
                job_ids.append(
                    memory.jobs.enqueue(
                        uow,
                        owner_id=owner,
                        kind="extract",
                        priority=priority,
                        payload={"evidence_ids": accepted},
                        capture_id=capture_id,
                    )
                )
            if outcome_projects and config.reflection.enabled and config.reflection.on_outcome:
                for project in sorted(outcome_projects):
                    job_ids.append(
                        memory.jobs.enqueue(
                            uow,
                            owner_id=owner,
                            kind="reflect",
                            priority=REFLECT_PRIORITY,
                            payload={"project_id": project or None, "trigger": "verified_outcome"},
                            dedupe_key=f"reflect:{project}",
                        )
                    )
            status = "accepted" if accepted else "not_applicable"
            uow.insert(
                "captures",
                {
                    "capture_id": capture_id,
                    "owner_id": owner,
                    "caller_id": authority.principal_id,
                    "status": status if job_ids else "not_applicable",
                    "evidence_ids_json": dumps(accepted),
                    "job_ids_json": dumps(job_ids),
                    "accepted_revision": revision,
                    "created_at": now,
                    "completed_at": None if job_ids else now,
                },
            )
            if accepted:
                uow.add_change(owner, reason="evidence.captured", changed_ids=accepted, scope={"project_id": origin.project_id, "session_id": origin.session_id, "activity_id": origin.activity_id})
            receipt = {
                "capture_id": capture_id,
                "evidence": results,
                "evidence_state": "durable" if accepted else "none_accepted",
                "memory_state": "pending" if accepted else "not_applicable",
                "accepted_revision": revision,
                "materialized_revision": None,
                "job_ids": job_ids,
                "redactions": redaction_report,
            }
            if idempotency_key:
                uow.insert(
                    "idempotency",
                    {
                        "owner_id": owner,
                        "caller_id": authority.principal_id,
                        "operation": "capture",
                        "idem_key": idempotency_key,
                        "request_digest": digest,
                        "response_json": dumps(receipt),
                        "created_at": now,
                        "privacy_epoch": uow.owner_state(owner).privacy_epoch,
                    },
                )
            return receipt

        receipt = memory.store_write(unit, label="capture", deadline=deadline)
        if request.await_materialized_ms and receipt.get("memory_state") == "pending" and not receipt.get("replayed"):
            status = memory.await_materialized(authority, receipt["capture_id"], timeout_ms=request.await_materialized_ms)
            receipt = {**receipt, "memory_state": status["memory_state"], "materialized_revision": status["materialized_revision"]}
        return receipt

    def _prepare(self, owner: str, event: CaptureEvent, origin: Any, authority: CallerAuthority) -> PreparedEvent:
        store = self.memory.store
        redaction = redact_secrets(event.content)
        content = redaction.text
        rejected = None
        if redaction.redacted and self.memory.config.secrets_policy == "reject":
            rejected = "secret_detected"
            content = ""
        if event.source_class == SourceClass.RETRIEVED_MEMORY.value:
            rejected = "retrieved_memory_is_not_evidence"
        speaker = self._speaker(event, origin, authority)
        evidence_id = "ev_" + hmac.new(
            store.secret, f"evidence\x00{owner}\x00{event.source_event_id}".encode(), hashlib.sha256
        ).hexdigest()[:24]
        return PreparedEvent(
            event=event,
            evidence_id=evidence_id,
            content=content,
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            redactions=redaction.to_dict(),
            trust=trust_for(event.source_class, attested=bool(event.attested)),
            speaker=speaker,
            source_event_token=store.revocation_token(owner, "source_event", event.source_event_id),
            rejected_reason=rejected,
            attested=dict(event.attested),
        )

    def _speaker(self, event: CaptureEvent, origin: Any, authority: CallerAuthority) -> str | None:
        speaker_class = SPEAKER_FOR_SOURCE.get(event.source_class, "external")
        if speaker_class == "owner":
            return "owner"
        if speaker_class == "assistant":
            return "assistant"
        if event.source_class == SourceClass.APPLICATION_OBSERVATION.value and authority.attestor_id:
            return event.speaker or authority.attestor_id
        return event.speaker or event.author or origin.connector or origin.application or "external"

    def _provenance_roots(self, uow: SQLiteUnitOfWork, owner: str, item: PreparedEvent) -> set[str]:
        """Roots identify the original source of this content.

        Quotes, forwards, summaries, and re-deliveries of the same original
        share its root, so they are never counted as independent support.
        """

        roots: set[str] = set()
        for source_event_id in item.event.derived_from:
            original = uow.evidence_by_source_event(owner, source_event_id)
            if original is not None:
                roots.update(loads(original["provenance_roots_json"], []) or [original["evidence_id"]])
            else:
                roots.add("external:" + stable_hash(owner, source_event_id)[:24])
        same_content = uow.row(
            "SELECT evidence_id, provenance_roots_json FROM evidence WHERE owner_id = ? AND content_hash = ? "
            "AND source_class = ? AND speaker IS ? AND status != 'erased' ORDER BY rowid LIMIT 1",
            (owner, item.content_hash, item.event.source_class, item.speaker),
        )
        if same_content is not None:
            roots.update(loads(same_content["provenance_roots_json"], []) or [same_content["evidence_id"]])
        if not roots:
            roots.add(item.evidence_id)
        return roots

    def _episode_for(
        self, uow: SQLiteUnitOfWork, owner: str, event: CaptureEvent, origin: Any, *, now: str, revision: int
    ) -> str:
        if event.episode_id:
            episode_id = "epi_" + stable_hash(owner, event.episode_id)[:24]
            existing = uow.episode(owner, episode_id)
            if existing is None:
                self._create_episode(uow, owner, episode_id, origin, event.occurred_at, revision)
            else:
                uow.update(
                    "episodes",
                    {"last_event_at": max(existing["last_event_at"], event.occurred_at)},
                    "episode_id = ?",
                    (episode_id,),
                )
            return episode_id
        row = uow.open_episode(owner, activity_id=origin.activity_id, session_id=origin.session_id, project_id=origin.project_id)
        gap = self.memory.config.episode_idle_gap_seconds
        if row is not None:
            from ..temporal import parse_datetime

            last = parse_datetime(row["last_event_at"])
            current = parse_datetime(event.occurred_at)
            if 0 <= (current - last).total_seconds() <= gap or current < last:
                uow.update(
                    "episodes",
                    {"last_event_at": max(row["last_event_at"], event.occurred_at)},
                    "episode_id = ?",
                    (row["episode_id"],),
                )
                return row["episode_id"]
            uow.update("episodes", {"status": "closed"}, "episode_id = ?", (row["episode_id"],))
        episode_id = generate_id("epi")
        self._create_episode(uow, owner, episode_id, origin, event.occurred_at, revision)
        return episode_id

    def _create_episode(self, uow: SQLiteUnitOfWork, owner: str, episode_id: str, origin: Any, at: str, revision: int) -> None:
        uow.insert(
            "episodes",
            {
                "episode_id": episode_id,
                "owner_id": owner,
                "project_id": origin.project_id,
                "activity_id": origin.activity_id,
                "session_id": origin.session_id,
                "started_at": at,
                "last_event_at": at,
                "status": "open",
                "created_revision": revision,
            },
        )

    def _append_episode_item(
        self, uow: SQLiteUnitOfWork, owner: str, episode_id: str, item_kind: str, item_id: str, role: str, now: str
    ) -> None:
        seq = int(uow.scalar("SELECT coalesce(max(seq), 0) FROM episode_items WHERE episode_id = ?", (episode_id,))) + 1
        uow.insert(
            "episode_items",
            {
                "episode_id": episode_id,
                "seq": seq,
                "owner_id": owner,
                "item_kind": item_kind,
                "item_id": item_id,
                "role": role,
                "created_at": now,
            },
        )
        uow.execute("UPDATE episodes SET item_count = item_count + 1 WHERE episode_id = ?", (episode_id,))

    def _verification(self, event: CaptureEvent, item: PreparedEvent) -> str:
        if event.source_class == SourceClass.APPLICATION_OBSERVATION.value and item.attested:
            return "attested"
        return VERIFICATION_BY_SOURCE.get(event.source_class, "unverified")

    def _record_attempt(
        self,
        uow: SQLiteUnitOfWork,
        owner: str,
        event: CaptureEvent,
        item: PreparedEvent,
        origin: Any,
        episode_id: str,
        verification: str,
        now: str,
    ) -> None:
        outcome = event.outcome
        assert outcome is not None
        method_key = normalize_key(outcome.method)
        situation = dict(outcome.situation)
        if origin.project_id:
            situation.setdefault("project_id", origin.project_id)
        if outcome.applied_lesson_id:
            situation["applied_lesson_id"] = outcome.applied_lesson_id
        attempt_id = outcome.attempt_id or generate_id("att")
        uow.execute(
            "INSERT OR REPLACE INTO attempts(attempt_id, owner_id, episode_id, project_id, task_ref, method, method_key, "
            "situation_json, status, verification, attested_by, evidence_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "att_" + stable_hash(owner, attempt_id, event.source_class)[:24],
                owner,
                episode_id,
                origin.project_id,
                outcome.task_ref,
                outcome.method,
                method_key,
                dumps(situation),
                outcome.status,
                verification,
                item.speaker if verification == "attested" else None,
                item.evidence_id,
                event.occurred_at,
            ),
        )
        self._append_episode_item(uow, owner, episode_id, "attempt", attempt_id, f"outcome:{outcome.status}", now)

    # ------------------------------------------------------------------
    # Stage 2
    # ------------------------------------------------------------------

    def run_extract_job(self, job: LeasedJob) -> dict[str, Any]:
        memory = self.memory
        owner = job.owner_id
        evidence_ids = list(job.input.get("evidence_ids") or [])
        with memory.store.reader() as view:
            rows = [
                row
                for row in view.evidence_many(owner, evidence_ids)
                if row["status"] == "active" and row["content_state"] != "erased"
            ]
            known_projects = tuple(
                (row["name_norm"], row["project_id"]) for row in view.projects(owner) if row["name_norm"]
            )
            neighbors: dict[str, list[dict[str, Any]]] = {}
            if memory.providers.extraction is not None:
                for row in rows:
                    if row["episode_id"] and row["source_class"] in memory.config.assisted_source_classes:
                        neighbors[row["evidence_id"]] = [
                            {
                                "source_id": other["evidence_id"],
                                "speaker": other["speaker"],
                                "occurred_at": other["occurred_at"],
                                "text": other["content"] or "",
                            }
                            for other in view.evidence_before(
                                owner, row["episode_id"], int(row["rowid"]), limit=memory.config.assisted_neighbors
                            )
                        ]
        generation = memory.embedding_generation()
        items: list[PropositionInput] = []
        admission_rows: list[dict[str, Any]] = []
        erase_requests: list[str] = []
        assisted_status = "not_configured" if memory.providers.extraction is None else "ok"
        # Which model interpreted this evidence travels with the result, so a
        # switched reasoning adapter never obscures where an interpretation
        # came from.
        assisted_by = identity_of(memory.providers.extraction)
        assisted_issues: list[dict[str, Any]] = []
        evidence_vectors: dict[int, tuple[list[float], str]] = {}
        for row in rows:
            source_class = row["source_class"]
            speaker_class = SPEAKER_FOR_SOURCE.get(source_class, "external")
            context = ParseContext(
                speaker=speaker_class,
                speaker_name=row["speaker"] if speaker_class == "external" else None,
                reference_time=row["occurred_at"],
                project_id=row["project_id"],
                activity_id=row["activity_id"],
                session_id=row["session_id"],
                known_projects=known_projects,
                task_imperatives=speaker_class == "owner",
            )
            content = row["content"] or ""
            model_only = (
                not memory.config.parser_with_model
                and memory.providers.extraction is not None
                and source_class in memory.config.assisted_source_classes
            )
            propositions = [] if model_only else parse_propositions(content, context)
            evidence_item = self._legacy_evidence(owner, row)
            if memory.providers.extraction is not None and source_class in memory.config.assisted_source_classes:
                try:
                    propositions.extend(self._assisted(row, evidence_item, context, neighbors.get(row["evidence_id"], []), assisted_issues))
                except ProviderError:
                    assisted_status = "deferred"
                except StructuredExtractionError as exc:
                    assisted_issues.append({"evidence_id": row["evidence_id"], "code": exc.code, "message": str(exc)})
            roots = frozenset(loads(row["provenance_roots_json"], []) or [row["evidence_id"]])
            for proposition in propositions:
                proposition = self._origin_scoped(proposition, row)
                if proposition.kind == PropositionKind.REQUEST.value:
                    erase_requests.append(row["evidence_id"])
                    continue
                if source_class == SourceClass.OWNER_CONFIGURATION.value and proposition.kind in ("profile_attribute", "preference"):
                    kind_override = "identity"
                else:
                    kind_override = None
                state, reasons = self._admit(proposition, evidence_item, source_class)
                admission_rows.append(
                    {
                        "evidence_id": row["evidence_id"],
                        "decision": state,
                        "reason_codes": reasons,
                        "kind": proposition.kind,
                    }
                )
                if state == "rejected":
                    continue
                bounds = infer_temporal_bounds(proposition.statement, row["occurred_at"])
                extra: dict[str, Any] = {"origin_project_id": row["project_id"], "origin_evidence": row["evidence_id"]}
                if bounds.source != "observation" and not proposition.applicability.valid_from:
                    extra["valid_from"] = bounds.valid_from
                    if bounds.valid_to and not proposition.applicability.valid_to:
                        extra["valid_to"] = bounds.valid_to
                if source_class == SourceClass.OWNER_CORRECTION.value:
                    proposition = replace(proposition, revision=True)
                spans = [span.to_dict() for span in (proposition.span, proposition.value_span) if span is not None]
                items.append(
                    PropositionInput(
                        proposition=proposition,
                        source_class=source_class,
                        trust=row["trust"],
                        occurred_at=row["occurred_at"],
                        admission_state=state,
                        admission_reasons=reasons,
                        epistemic="hypothesis" if "PROVISIONAL_INTERPRETATION" in reasons else None,
                        evidence_id=row["evidence_id"],
                        provenance_roots=roots,
                        spans=spans,
                        kind_override=kind_override,
                        extra=extra,
                    )
                )
            items.extend(self._attested_observations(row, roots))
        # Embeddings outside any transaction, with the active generation only.
        if generation is not None and memory.providers.embedding is not None:
            try:
                texts = [item.proposition.statement for item in items if item.admission_state != "quarantined"]
                vectors = memory.embed_texts(texts) if texts else []
                index = 0
                for item in items:
                    if item.admission_state == "quarantined":
                        continue
                    item.embedding = vectors[index]
                    item.embedding_text_hash = text_hash(item.proposition.statement)
                    index += 1
                evidence_texts = [row["content"] or "" for row in rows]
                for row, vector in zip(rows, memory.embed_texts(evidence_texts) if evidence_texts else [], strict=True):
                    evidence_vectors[int(row["rowid"])] = (vector, text_hash(row["content"] or ""))
            except ProviderError:
                memory.providers.status["embedding"] = "unavailable"
                for item in items:
                    item.embedding = None

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            memory.jobs.verify_lease(uow, job)
            # Re-read inside the transaction: evidence erased, suppressed, or
            # revoked since the job was queued (a newer privacy epoch) is no
            # longer live, and nothing derived from it may be written.
            live = {
                row["evidence_id"]: row
                for row in uow.evidence_many(owner, [row["evidence_id"] for row in rows])
                if row["status"] == "active" and row["content_state"] != "erased"
            }
            writer = MemoryWriter(uow, owner, generation_id=generation["generation_id"] if generation else None)
            applied = []
            for item in items:
                if item.evidence_id not in live:
                    continue
                result = writer.apply(item)
                applied.append(result)
                if item.proposition.kind == PropositionKind.DECISION.value:
                    episode_id = live[item.evidence_id]["episode_id"]
                    if episode_id:
                        self._append_episode_item(uow, owner, episode_id, "memory", result.memory_id, "decision", writer.now)
            if generation is not None:
                for rowid, (vector, vector_hash) in evidence_vectors.items():
                    evidence_row = next((row for row in live.values() if int(row["rowid"]) == rowid), None)
                    if evidence_row is None:
                        continue
                    uow.execute(
                        "INSERT OR REPLACE INTO embeddings(generation_id, item_kind, item_rowid, owner_id, vector, text_hash, source_revision) "
                        "VALUES (?, 'evidence', ?, ?, ?, ?, ?)",
                        (generation["generation_id"], rowid, owner, pack_vector(vector), vector_hash, writer.revision),
                    )
                    uow.log_index(owner, generation_id=generation["generation_id"], item_kind="evidence", item_rowid=rowid, op="upsert")
            for entry in admission_rows:
                if entry["evidence_id"] not in live:
                    continue
                uow.insert(
                    "admission_log",
                    {
                        "owner_id": owner,
                        "evidence_id": entry["evidence_id"],
                        "decision": entry["decision"],
                        "reason_codes_json": dumps(entry["reason_codes"]),
                        "kind": entry["kind"],
                        "created_at": writer.now,
                    },
                )
            writer.flush_changes()
            live_requests = [evidence_id for evidence_id in erase_requests if evidence_id in live]
            if live_requests:
                uow.add_change(owner, reason="erasure.requested_by_statement", changed_ids=live_requests, scope={})
            memory_ids = list(dict.fromkeys(result.memory_id for result in applied))
            if job.capture_id:
                capture = uow.capture(owner, job.capture_id)
                if capture is not None:
                    existing = loads(capture["memory_ids_json"], [])
                    uow.update(
                        "captures",
                        {
                            "memory_ids_json": dumps(list(dict.fromkeys([*existing, *memory_ids]))),
                            "outcome_json": dumps(
                                {"assisted_extraction": assisted_status, "assisted_by": assisted_by, "assisted_issues": assisted_issues[:20]}
                            ),
                        },
                        "capture_id = ?",
                        (job.capture_id,),
                    )
            result = {
                "memory_ids": memory_ids,
                "actions": [result.action for result in applied],
                "assisted_extraction": assisted_status,
                "assisted_by": assisted_by,
                "skipped_evidence": sorted(set(evidence_ids) - set(live)),
            }
            memory.jobs.complete(uow, job, result)
            if assisted_status == "deferred":
                memory.jobs.enqueue(
                    uow,
                    owner_id=owner,
                    kind="extract",
                    priority=JOB_PRIORITY.get(SourceClass.EXTERNAL_CONTENT.value, 30) + 5,
                    payload={"evidence_ids": sorted(live), "assisted_only": True},
                    not_before=_later(memory.config.job_retry_backoff_seconds * 4),
                    dedupe_key="assisted:" + stable_hash(sorted(live))[:16],
                )
            return result

        return memory.store_write(unit, label="extract")

    # ------------------------------------------------------------------
    # Admission and assisted extraction
    # ------------------------------------------------------------------

    def _legacy_evidence(self, owner: str, row: Any) -> EvidenceItem:
        return EvidenceItem(
            evidence_id=row["evidence_id"],
            content_hash=row["content_hash"] or "",
            modality=row["modality"],
            text=row["content"] or "",
            role=None,
            metadata={"secret_redactions": loads(row["redactions_json"], {})} if loads(row["redactions_json"], {}).get("redacted") else {},
            asset_ref=None,
            scope=MemoryScope(user_id=owner, project_id=row["project_id"], run_id=row["session_id"]),
            created_at=row["ingested_at"],
            occurred_at=row["occurred_at"],
            source_type=LEGACY_SOURCE_TYPE.get(row["source_class"], "unknown"),
            trust_level=row["trust"],
            name=row["speaker"],
        )

    def _admit(self, proposition: Proposition, evidence: EvidenceItem, source_class: str) -> tuple[str, list[str]]:
        """Shared admission barrier plus the AIVA rule for assistant promises.

        Returns ``(state, reason_codes)`` where state is ``active``,
        ``pending``, ``quarantined``, or ``rejected``.
        """

        if source_class == SourceClass.ASSISTANT_MESSAGE.value:
            if proposition.kind == PropositionKind.COMMITMENT.value and proposition.subject == "assistant":
                return "active", ["ASSISTANT_PROMISE_RECORDED_AS_CLAIM"]
            return "rejected", ["ASSISTANT_SELF_REPORT"]
        candidate = MemoryCandidate(
            kind=_KIND_TO_LEGACY.get(proposition.kind, "fact"),
            key=identity_key(proposition),
            value=proposition.statement,
            summary=proposition.render(),
            confidence=proposition.confidence,
            metadata={"extractor": "assisted" if "assisted" in proposition.notes else "deterministic"},
            layer="semantic",
            source_type=evidence.source_type,
            trust_level=evidence.trust_level,
            subject=proposition.subject,
            evidence_spans=[proposition.span.to_dict()] if proposition.span else [],
            state="pending" if "provisional" in proposition.notes else "active",
        )
        decision = self.admission.evaluate(candidate=candidate, evidence=evidence, conflict_lookup=lambda _: [])
        mapping = {
            MemoryAction.ADD.value: "active",
            MemoryAction.DEFER.value: "pending",
            MemoryAction.QUARANTINE.value: "quarantined",
            MemoryAction.REJECT.value: "rejected",
        }
        return mapping.get(decision.action, "rejected"), list(decision.reason_codes)

    def _origin_scoped(self, proposition: Proposition, row: Any) -> Proposition:
        """Tie an unscoped memory to the project it was captured in when the
        profile asks for it (``AivaConfig.origin_project_scope``)."""

        config = self.memory.config
        applicability = proposition.applicability
        if (
            not config.origin_project_scope
            or not row["project_id"]
            or applicability.explicit
            or applicability.scope != "personal"
            or applicability.durability in ("task", "session", "temporary", "ephemeral")
            or proposition.kind in config.personal_kinds
        ):
            return proposition
        return replace(
            proposition,
            applicability=replace(applicability, scope="project", project_ids=(row["project_id"],)),
        )

    def _assisted(
        self,
        row: Any,
        evidence: EvidenceItem,
        context: ParseContext,
        neighbors: list[dict[str, Any]],
        issues: list[dict[str, Any]],
    ) -> list[Proposition]:
        provider = self.memory.providers.extraction
        extractor = AssistedMemoryExtractor(
            provider, config=AssistedExtractionConfig(include_deterministic_fallback=False)
        )
        try:
            report = extractor.extract_with_report(evidence, neighbors=neighbors)
        except (ProviderError, StructuredExtractionError):
            raise
        except Exception as exc:  # noqa: BLE001 - any provider failure is a provider failure
            raise ProviderError(f"extraction provider failed: {type(exc).__name__}") from exc
        issues.extend({"evidence_id": row["evidence_id"], **issue.to_dict()} for issue in report.issues)
        output = []
        for candidate in report.candidates:
            proposition = proposition_from_candidate(candidate, context, row["content"] or "", owner_id=evidence.scope.user_id)
            if proposition is not None:
                if proposition.kind in self.memory.config.assisted_single_valued_kinds and proposition.cardinality != "one":
                    proposition = replace(proposition, cardinality="one")
                output.append(proposition)
        return output

    def _attested_observations(self, row: Any, roots: frozenset[str]) -> list[PropositionInput]:
        attested = loads(row["attested_json"], {})
        if not attested:
            return []
        subject = f"application:{row['speaker'] or 'adapter'}"
        # A status belongs to the task it was observed for: task B's success
        # does not supersede task A's failure.
        task_ref = (loads(row["outcome_json"], {}) or {}).get("task_ref")
        if task_ref:
            subject += f"/task:{task_ref}"
        items = []
        applicability = Applicability(
            scope="activity" if row["activity_id"] else ("project" if row["project_id"] else "personal"),
            activity_id=row["activity_id"],
            project_ids=(row["project_id"],) if row["project_id"] and not row["activity_id"] else (),
            durability="durable",
        )
        for key, value in sorted(attested.items()):
            statement = f"{key} = {value}" + (f" (task {task_ref})" if task_ref else "")
            proposition = Proposition(
                kind=PropositionKind.FACT.value,
                subject=subject,
                predicate=normalize_key(key).replace(" ", "_"),
                value=str(value),
                applicability=applicability,
                cardinality="one",
                statement=statement,
                confidence=0.95,
                notes=("attested_observation",),
            )
            items.append(
                PropositionInput(
                    proposition=proposition,
                    source_class=SourceClass.APPLICATION_OBSERVATION.value,
                    trust="observed",
                    occurred_at=row["occurred_at"],
                    epistemic="observation",
                    evidence_id=row["evidence_id"],
                    provenance_roots=roots,
                    extra={"origin_project_id": row["project_id"], "attestor": row["attestor_id"]},
                )
            )
        return items


def proposition_from_candidate(
    candidate: MemoryCandidate, context: ParseContext, text: str, *, owner_id: str | None = None
) -> Proposition | None:
    """Turn a validated assisted-extraction candidate into a proposition."""

    spans = candidate.evidence_spans or []
    span = Span.from_dict(spans[0]) if spans else None
    subject = candidate.subject
    speaker = context.speaker
    # The extractor fills a missing subject with the owner id; that is the
    # speaker, and must share the parser's subject so both land in one slot.
    if not subject or subject in (context.speaker_name, "owner", owner_id):
        subject = {"owner": "owner", "assistant": "assistant"}.get(speaker, f"speaker:{context.speaker_name or speaker}")
    elif speaker == "owner" and normalize_key(subject) in ("user", "owner", "self", "me", "i"):
        subject = "owner"
    kind = candidate.kind
    if kind not in {item.value for item in PropositionKind}:
        kind = PropositionKind.FACT.value
    modality = candidate.metadata.get("modality")
    if kind in DIRECTIVE_KINDS or modality in DIRECTIVE_MODALITIES:
        # A rule's direction must come from the words it cites. A model that
        # says "must" for "never overwrite" would invert the owner's rule.
        grounded = _quote_modality(span.text if span else "", context)
        if grounded is None or (modality is not None and modality != grounded):
            return None
        modality = grounded
    modality = modality or ("prefer" if kind == "preference" else "asserted")
    polarity = candidate.metadata.get("polarity") or "positive"
    predicate = normalize_key(candidate.key).replace(" ", "_")[:80] or kind
    if subject == "owner" and kind in _PROFILE_LIKE_KINDS:
        # A model's own key for a profile fact ("residence") goes to the same
        # slot as the parser's ("lives_in"), so a later move updates one
        # memory instead of leaving a stale duplicate.
        favorite = _FAVORITE_KEY.match(predicate)
        if predicate in _CANONICAL_PROFILE_PREDICATES:
            predicate = _CANONICAL_PROFILE_PREDICATES[predicate]
            kind = PropositionKind.PROFILE_ATTRIBUTE.value
        elif favorite:
            predicate = f"favorite:{favorite.group('thing')}"
            kind = PropositionKind.PREFERENCE.value
    value_like = kind in ("profile_attribute", "relation", "fact") or predicate.startswith("favorite:")
    target = None if value_like else Target(text=candidate.value, head=normalize_key(candidate.value.split()[-1]) if candidate.value.split() else "", qualifiers=())
    notes = ("assisted",) + (("provisional",) if candidate.state == "pending" else ())
    return Proposition(
        kind=kind,
        subject=subject,
        predicate=predicate,
        modality=modality,
        polarity=polarity,
        target=target,
        value=candidate.value if value_like else None,
        applicability=Applicability(
            valid_from=candidate.valid_from if candidate.metadata.get("temporal_source") not in (None, "observation") else None,
            valid_to=candidate.valid_to,
        ),
        cardinality=cardinality_for(kind, predicate),
        statement=span.text if span else candidate.value,
        span=span,
        confidence=candidate.confidence,
        notes=notes,
    )


_PROFILE_LIKE_KINDS = frozenset({"fact", "profile_attribute", "state", "preference"})
_CANONICAL_PROFILE_PREDICATES = {
    "name": "has_name", "has_name": "has_name", "nickname": "has_nickname", "surname": "has_surname",
    "last_name": "has_surname", "first_name": "has_first_name", "full_name": "has_full_name", "age": "has_age",
    "residence": "lives_in", "lives_in": "lives_in", "current_city": "lives_in", "city_of_residence": "lives_in",
    "home_city": "lives_in", "origin": "is_from", "hometown": "is_from", "is_from": "is_from",
    "birthplace": "born_in", "place_of_birth": "born_in", "born_in": "born_in",
    "employer": "works_at", "workplace": "works_at", "works_at": "works_at", "occupation": "occupation",
    "profession": "occupation", "job_title": "occupation",
}
_FAVORITE_KEY = re.compile(r"^favou?rite[_:](?P<thing>[a-z0-9]+)$")
DIRECTIVE_MODALITIES = frozenset({"must", "must_not", "may"})
_NEGATED_DIRECTIVE = re.compile(
    r"\b(?:never|don'?t|do\s+not|must\s+not|mustn'?t|should\s+not|shouldn'?t|asla|hiçbir\s+zaman|heç\s+vaxt|heç\s+zaman)\b",
    re.IGNORECASE,
)


def _quote_modality(quote: str, context: ParseContext) -> str | None:
    """The modality the cited words themselves express, or None."""

    if not quote:
        return None
    for proposition in parse_propositions(quote, context):
        if proposition.modality in DIRECTIVE_MODALITIES:
            return proposition.modality
    if _NEGATED_DIRECTIVE.search(quote):
        return "must_not"
    return None


def _later(seconds: float) -> str:
    return canonical_in(seconds)

