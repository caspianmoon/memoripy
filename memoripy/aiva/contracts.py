"""Typed request contracts and errors for the AIVA memory API (IPC v1).

Requests are parsed strictly: unknown fields are rejected, timestamps must be
valid ISO-8601 with an offset, and fields that could carry authority
(``owner``, ``trust_level``, ``metadata.memory`` ...) are refused. Owner and
authority always come from the caller's verified :class:`CallerAuthority`,
never from a request body.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from ..authority import PRIVILEGED_FIELDS, SOURCE_CLASSES, find_privileged_fields
from ..temporal import TemporalValidationError, parse_timestamp_strict

API_VERSION = 1


class ErrorCode(str, Enum):
    PERMISSION_DENIED = "permission_denied"
    INVALID_REQUEST = "invalid_request"
    INVALID_EVIDENCE = "invalid_evidence"
    STALE_REVISION = "stale_revision"
    SCOPE_CONFLICT = "scope_conflict"
    INSUFFICIENT_CONTEXT_BUDGET = "insufficient_context_budget"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    EXTRACTION_PENDING = "extraction_pending"
    STORE_UNAVAILABLE = "store_unavailable"
    STORAGE_FULL = "storage_full"
    ERASURE_INCOMPLETE = "erasure_incomplete"
    NOT_FOUND = "not_found"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CANCELLED = "cancelled"
    OVERLOADED = "overloaded"
    REVOKED_SOURCE = "revoked_source"
    UNSUPPORTED = "unsupported"
    INTERNAL = "internal"


class AivaError(Exception):
    code = ErrorCode.INTERNAL.value
    retryable = False

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details, "retryable": self.retryable}


class PermissionDeniedError(AivaError):
    code = ErrorCode.PERMISSION_DENIED.value


class InvalidRequestError(AivaError):
    code = ErrorCode.INVALID_REQUEST.value


class InvalidEvidenceError(AivaError):
    code = ErrorCode.INVALID_EVIDENCE.value


class StaleRevisionError(AivaError):
    code = ErrorCode.STALE_REVISION.value
    retryable = True


class ScopeConflictError(AivaError):
    code = ErrorCode.SCOPE_CONFLICT.value


class InsufficientContextBudgetError(AivaError):
    code = ErrorCode.INSUFFICIENT_CONTEXT_BUDGET.value


class ProviderUnavailableError(AivaError):
    code = ErrorCode.PROVIDER_UNAVAILABLE.value
    retryable = True


class ExtractionPendingError(AivaError):
    code = ErrorCode.EXTRACTION_PENDING.value
    retryable = True


class StoreUnavailableError(AivaError):
    code = ErrorCode.STORE_UNAVAILABLE.value


class StorageFullError(AivaError):
    code = ErrorCode.STORAGE_FULL.value
    retryable = True


class ErasureIncompleteError(AivaError):
    code = ErrorCode.ERASURE_INCOMPLETE.value


class NotFoundError(AivaError):
    code = ErrorCode.NOT_FOUND.value


class IdempotencyConflictError(AivaError):
    code = ErrorCode.IDEMPOTENCY_CONFLICT.value


class DeadlineExceededError(AivaError):
    code = ErrorCode.DEADLINE_EXCEEDED.value
    retryable = True


class CancelledError(AivaError):
    code = ErrorCode.CANCELLED.value


class OverloadedError(AivaError):
    code = ErrorCode.OVERLOADED.value
    retryable = True


class RevokedSourceError(AivaError):
    code = ErrorCode.REVOKED_SOURCE.value


class UnsupportedError(AivaError):
    code = ErrorCode.UNSUPPORTED.value


# ---------------------------------------------------------------------------
# Field helpers
# ---------------------------------------------------------------------------

MAX_ID_LENGTH = 200
MAX_TEXT_LENGTH = 20000
MAX_SHORT_TEXT = 500


def _reject_unknown(payload: Mapping[str, Any], allowed: set[str], where: str) -> None:
    privileged = [name for name in payload if name in PRIVILEGED_FIELDS and name not in allowed]
    if privileged:
        raise PermissionDeniedError(
            f"{where} may not carry authority-bearing fields: {', '.join(sorted(privileged))}",
            details={"fields": sorted(privileged)},
        )
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise InvalidRequestError(f"{where} has unknown fields: {', '.join(unknown)}", details={"fields": unknown})


def _string(payload: Mapping[str, Any], name: str, *, required: bool = False, max_length: int = MAX_ID_LENGTH,
            where: str = "request") -> str | None:
    value = payload.get(name)
    if value is None:
        if required:
            raise InvalidRequestError(f"{where}.{name} is required", details={"field": name})
        return None
    if not isinstance(value, str):
        raise InvalidRequestError(f"{where}.{name} must be a string", details={"field": name})
    if required and not value.strip():
        raise InvalidRequestError(f"{where}.{name} must not be empty", details={"field": name})
    if len(value) > max_length:
        raise InvalidRequestError(f"{where}.{name} exceeds {max_length} characters", details={"field": name})
    return value


def _int(payload: Mapping[str, Any], name: str, *, minimum: int = 0, maximum: int = 10**9,
         default: int | None = None, where: str = "request") -> int | None:
    value = payload.get(name, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidRequestError(f"{where}.{name} must be an integer", details={"field": name})
    if not minimum <= value <= maximum:
        raise InvalidRequestError(f"{where}.{name} must be between {minimum} and {maximum}", details={"field": name})
    return value


def _default(value: int | None, default: int) -> int:
    """``default`` only when the value is absent; an explicit 0 stays 0."""

    return default if value is None else value


def _bool(payload: Mapping[str, Any], name: str, *, default: bool = False, where: str = "request") -> bool:
    value = payload.get(name, default)
    if not isinstance(value, bool):
        raise InvalidRequestError(f"{where}.{name} must be a boolean", details={"field": name})
    return value


def _string_list(payload: Mapping[str, Any], name: str, *, max_items: int = 64, max_length: int = MAX_ID_LENGTH,
                 where: str = "request") -> tuple[str, ...]:
    value = payload.get(name)
    if value is None:
        return ()
    if not isinstance(value, list) or len(value) > max_items:
        raise InvalidRequestError(f"{where}.{name} must be a list of at most {max_items} strings", details={"field": name})
    output = []
    for item in value:
        if not isinstance(item, str) or not item or len(item) > max_length:
            raise InvalidRequestError(f"{where}.{name} items must be non-empty strings", details={"field": name})
        output.append(item)
    return tuple(output)


def _timestamp(payload: Mapping[str, Any], name: str, *, required: bool = False, where: str = "request") -> str | None:
    value = payload.get(name)
    if value is None:
        if required:
            raise InvalidRequestError(f"{where}.{name} is required", details={"field": name})
        return None
    try:
        return parse_timestamp_strict(value, field=f"{where}.{name}").utc
    except TemporalValidationError as exc:
        raise InvalidRequestError(str(exc), details={"field": name, "code": exc.code}) from exc


def _object(payload: Mapping[str, Any], name: str, where: str = "request") -> dict[str, Any] | None:
    value = payload.get(name)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise InvalidRequestError(f"{where}.{name} must be an object", details={"field": name})
    return value


def _scalar_mapping(value: Any, name: str, *, max_items: int = 32, where: str = "request") -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict) or len(value) > max_items:
        raise InvalidRequestError(f"{where}.{name} must be an object with at most {max_items} entries")
    output = {}
    for key, item in value.items():
        if not isinstance(key, str) or len(key) > 100:
            raise InvalidRequestError(f"{where}.{name} keys must be short strings")
        if item is not None and not isinstance(item, (str, int, float, bool)):
            raise InvalidRequestError(f"{where}.{name}.{key} must be a scalar")
        if isinstance(item, str) and len(item) > MAX_SHORT_TEXT:
            raise InvalidRequestError(f"{where}.{name}.{key} is too long")
        output[key] = item
    return output


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

MODALITIES = frozenset({"text", "image", "audio", "video", "document"})
RETENTION_POLICIES = frozenset({"standard", "session", "ephemeral", "bounded"})
OUTCOME_STATUSES = frozenset({"success", "failure", "partial", "unknown"})


@dataclass(frozen=True)
class Origin:
    session_id: str | None = None
    activity_id: str | None = None
    project_id: str | None = None
    project_name: str | None = None
    application: str | None = None
    connector: str | None = None
    source_document: str | None = None

    FIELDS = frozenset(
        {"session_id", "activity_id", "project_id", "project_name", "application", "connector", "source_document"}
    )

    @classmethod
    def from_dict(cls, payload: Any) -> Origin:
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise InvalidRequestError("origin must be an object")
        _reject_unknown(payload, set(cls.FIELDS), "origin")
        return cls(**{name: _string(payload, name, where="origin") for name in cls.FIELDS})

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in sorted(self.FIELDS)}


@dataclass(frozen=True)
class Outcome:
    method: str
    status: str
    task_ref: str | None = None
    attempt_id: str | None = None
    situation: dict[str, Any] = field(default_factory=dict)
    applied_lesson_id: str | None = None

    @classmethod
    def from_dict(cls, payload: Any, where: str) -> Outcome | None:
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise InvalidRequestError(f"{where}.outcome must be an object")
        _reject_unknown(payload, {"method", "status", "task_ref", "attempt_id", "situation", "applied_lesson_id"}, f"{where}.outcome")
        status = _string(payload, "status", required=True, where=f"{where}.outcome")
        if status not in OUTCOME_STATUSES:
            raise InvalidRequestError(f"{where}.outcome.status must be one of {sorted(OUTCOME_STATUSES)}")
        return cls(
            method=_string(payload, "method", required=True, max_length=MAX_SHORT_TEXT, where=f"{where}.outcome") or "",
            status=status or "unknown",
            task_ref=_string(payload, "task_ref", where=f"{where}.outcome"),
            attempt_id=_string(payload, "attempt_id", where=f"{where}.outcome"),
            situation=_scalar_mapping(payload.get("situation"), "situation", where=f"{where}.outcome"),
            applied_lesson_id=_string(payload, "applied_lesson_id", where=f"{where}.outcome"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CaptureEvent:
    source_event_id: str
    source_class: str
    content: str
    occurred_at: str
    occurred_precision: str = "instant"
    source_timezone: str | None = None
    speaker: str | None = None
    author: str | None = None
    modality: str = "text"
    source_refs: tuple[dict[str, Any], ...] = ()
    derived_from: tuple[str, ...] = ()
    attested: dict[str, Any] = field(default_factory=dict)
    outcome: Outcome | None = None
    participants: tuple[str, ...] = ()
    artifact_refs: tuple[str, ...] = ()
    retention: str = "standard"
    episode_id: str | None = None
    language: str | None = None

    FIELDS = frozenset(
        {
            "source_event_id", "source_class", "content", "occurred_at", "speaker", "author", "modality",
            "source_refs", "derived_from", "attested", "outcome", "participants", "artifact_refs", "retention",
            "episode_id", "language",
        }
    )

    @classmethod
    def from_dict(cls, payload: Any, index: int, *, max_content: int = MAX_TEXT_LENGTH) -> CaptureEvent:
        where = f"events[{index}]"
        if not isinstance(payload, dict):
            raise InvalidRequestError(f"{where} must be an object")
        privileged = find_privileged_fields(payload)
        if privileged:
            raise PermissionDeniedError(
                f"{where} may not carry authority-bearing fields: {', '.join(privileged)}",
                details={"fields": privileged},
            )
        _reject_unknown(payload, set(cls.FIELDS), where)
        source_class = _string(payload, "source_class", required=True, where=where) or ""
        if source_class not in SOURCE_CLASSES:
            raise InvalidEvidenceError(f"{where}.source_class {source_class!r} is not a known source class")
        content = payload.get("content")
        if not isinstance(content, str):
            raise InvalidEvidenceError(f"{where}.content must be a string")
        if not content.strip():
            raise InvalidEvidenceError(f"{where}.content must not be empty")
        if len(content) > max_content:
            raise InvalidEvidenceError(f"{where}.content exceeds {max_content} characters")
        raw_time = payload.get("occurred_at")
        try:
            parsed = parse_timestamp_strict(raw_time, field=f"{where}.occurred_at")
        except TemporalValidationError as exc:
            raise InvalidEvidenceError(str(exc), details={"field": "occurred_at", "code": exc.code}) from exc
        modality = _string(payload, "modality", where=where) or "text"
        if modality not in MODALITIES:
            raise InvalidEvidenceError(f"{where}.modality must be one of {sorted(MODALITIES)}")
        retention = _string(payload, "retention", where=where) or "standard"
        if retention not in RETENTION_POLICIES:
            raise InvalidEvidenceError(f"{where}.retention must be one of {sorted(RETENTION_POLICIES)}")
        refs = payload.get("source_refs") or []
        if not isinstance(refs, list) or len(refs) > 16:
            raise InvalidEvidenceError(f"{where}.source_refs must be a list of at most 16 objects")
        source_refs = []
        for ref_index, ref in enumerate(refs):
            if not isinstance(ref, dict):
                raise InvalidEvidenceError(f"{where}.source_refs[{ref_index}] must be an object")
            _reject_unknown(ref, {"kind", "ref", "label"}, f"{where}.source_refs[{ref_index}]")
            source_refs.append(
                {
                    "kind": _string(ref, "kind", required=True, where=f"{where}.source_refs[{ref_index}]"),
                    "ref": _string(ref, "ref", required=True, max_length=1000, where=f"{where}.source_refs[{ref_index}]"),
                    "label": _string(ref, "label", max_length=MAX_SHORT_TEXT, where=f"{where}.source_refs[{ref_index}]"),
                }
            )
        return cls(
            source_event_id=_string(payload, "source_event_id", required=True, where=where) or "",
            source_class=source_class,
            content=content,
            occurred_at=parsed.utc,
            occurred_precision=parsed.precision,
            source_timezone=parsed.source_timezone,
            speaker=_string(payload, "speaker", where=where),
            author=_string(payload, "author", where=where),
            modality=modality,
            source_refs=tuple(source_refs),
            derived_from=_string_list(payload, "derived_from", where=where),
            attested=_scalar_mapping(payload.get("attested"), "attested", where=where),
            outcome=Outcome.from_dict(payload.get("outcome"), where),
            participants=_string_list(payload, "participants", max_items=32, where=where),
            artifact_refs=_string_list(payload, "artifact_refs", max_items=32, max_length=1000, where=where),
            retention=retention,
            episode_id=_string(payload, "episode_id", where=where),
            language=_string(payload, "language", max_length=16, where=where),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["outcome"] = self.outcome.to_dict() if self.outcome else None
        payload["source_refs"] = [dict(item) for item in self.source_refs]
        return payload


@dataclass(frozen=True)
class CaptureRequest:
    events: tuple[CaptureEvent, ...]
    origin: Origin = field(default_factory=Origin)
    await_materialized_ms: int | None = None

    @classmethod
    def from_dict(cls, payload: Any, *, max_events: int = 64, max_content: int = MAX_TEXT_LENGTH) -> CaptureRequest:
        if not isinstance(payload, dict):
            raise InvalidRequestError("capture request must be an object")
        privileged = [name for name in payload if name in PRIVILEGED_FIELDS]
        if privileged:
            raise PermissionDeniedError(
                "capture request may not carry authority-bearing fields: " + ", ".join(sorted(privileged)),
                details={"fields": sorted(privileged)},
            )
        _reject_unknown(payload, {"events", "origin", "await_materialized_ms"}, "capture")
        events = payload.get("events")
        if not isinstance(events, list) or not events:
            raise InvalidRequestError("capture.events must be a non-empty list")
        if len(events) > max_events:
            raise InvalidRequestError(f"capture.events has more than {max_events} events")
        parsed = tuple(CaptureEvent.from_dict(item, index, max_content=max_content) for index, item in enumerate(events))
        ids = [event.source_event_id for event in parsed]
        if len(ids) != len(set(ids)):
            raise InvalidEvidenceError("capture.events repeat a source_event_id")
        return cls(
            events=parsed,
            origin=Origin.from_dict(payload.get("origin")),
            await_materialized_ms=_int(payload, "await_materialized_ms", maximum=120_000, where="capture"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "events": [event.to_dict() for event in self.events],
            "origin": self.origin.to_dict(),
            "await_materialized_ms": self.await_materialized_ms,
        }


# ---------------------------------------------------------------------------
# Recall and context
# ---------------------------------------------------------------------------

RECALL_MODES = frozenset({"normal", "historical", "overview"})


@dataclass(frozen=True)
class ScopeHints:
    """Where the current activity is. These are hints within the caller's
    authority, never permission grants."""

    project_id: str | None = None
    activity_id: str | None = None
    session_id: str | None = None
    include_other_projects: bool = True
    other_project_ids: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], where: str) -> ScopeHints:
        return cls(
            project_id=_string(payload, "project_id", where=where),
            activity_id=_string(payload, "activity_id", where=where),
            session_id=_string(payload, "session_id", where=where),
            include_other_projects=_bool(payload, "include_other_projects", default=True, where=where),
            other_project_ids=_string_list(payload, "other_project_ids", where=where),
        )


@dataclass(frozen=True)
class RecallRequest:
    query: str
    scope: ScopeHints = field(default_factory=ScopeHints)
    limit: int = 10
    kinds: tuple[str, ...] = ()
    mode: str = "normal"
    valid_at: str | None = None
    known_at: str | None = None
    min_revision: int | None = None
    include_debug: bool = False
    include_pending: bool = False

    FIELDS = {
        "query", "project_id", "activity_id", "session_id", "include_other_projects", "other_project_ids", "limit",
        "kinds", "mode", "valid_at", "known_at", "min_revision", "include_debug", "include_pending",
    }

    @classmethod
    def from_dict(cls, payload: Any) -> RecallRequest:
        if not isinstance(payload, dict):
            raise InvalidRequestError("recall request must be an object")
        _reject_unknown(payload, cls.FIELDS, "recall")
        mode = _string(payload, "mode", where="recall") or "normal"
        if mode not in RECALL_MODES:
            raise InvalidRequestError(f"recall.mode must be one of {sorted(RECALL_MODES)}")
        return cls(
            query=_string(payload, "query", required=True, max_length=4000, where="recall") or "",
            scope=ScopeHints.from_dict(payload, "recall"),
            limit=_int(payload, "limit", minimum=1, maximum=100, default=10, where="recall") or 10,
            kinds=_string_list(payload, "kinds", where="recall"),
            mode=mode,
            valid_at=_timestamp(payload, "valid_at", where="recall"),
            known_at=_timestamp(payload, "known_at", where="recall"),
            min_revision=_int(payload, "min_revision", where="recall"),
            include_debug=_bool(payload, "include_debug", where="recall"),
            include_pending=_bool(payload, "include_pending", where="recall"),
        )


@dataclass(frozen=True)
class ContextRequest:
    scope: ScopeHints = field(default_factory=ScopeHints)
    focus: str = ""
    task_ref: str | None = None
    resource_ids: tuple[str, ...] = ()
    max_tokens: int = 1200
    min_revision: int | None = None
    mode: str = "normal"
    include_debug: bool = False
    tokenizer: str | None = None
    token_counter: Callable[[str], int] | None = None
    relevant_limit: int = 12

    FIELDS = {
        "project_id", "activity_id", "session_id", "include_other_projects", "other_project_ids", "focus", "task_ref",
        "resource_ids", "max_tokens", "min_revision", "mode", "include_debug", "tokenizer", "relevant_limit",
    }

    @classmethod
    def from_dict(cls, payload: Any, *, token_counter: Callable[[str], int] | None = None) -> ContextRequest:
        if not isinstance(payload, dict):
            raise InvalidRequestError("context request must be an object")
        _reject_unknown(payload, cls.FIELDS, "context")
        mode = _string(payload, "mode", where="context") or "normal"
        if mode not in RECALL_MODES:
            raise InvalidRequestError(f"context.mode must be one of {sorted(RECALL_MODES)}")
        return cls(
            scope=ScopeHints.from_dict(payload, "context"),
            focus=_string(payload, "focus", max_length=8000, where="context") or "",
            task_ref=_string(payload, "task_ref", where="context"),
            resource_ids=_string_list(payload, "resource_ids", where="context"),
            max_tokens=_int(payload, "max_tokens", minimum=16, maximum=200_000, default=1200, where="context") or 1200,
            min_revision=_int(payload, "min_revision", where="context"),
            mode=mode,
            include_debug=_bool(payload, "include_debug", where="context"),
            tokenizer=_string(payload, "tokenizer", where="context"),
            token_counter=token_counter,
            relevant_limit=_default(_int(payload, "relevant_limit", minimum=0, maximum=100, default=12, where="context"), 12),
        )


# ---------------------------------------------------------------------------
# Mutation requests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkingSetUpdate:
    activity_id: str
    project_id: str | None = None
    session_id: str | None = None
    task_ref: str | None = None
    focus: str | None = None
    resource_refs: tuple[dict[str, Any], ...] = ()
    add: tuple[dict[str, Any], ...] = ()
    remove: tuple[str, ...] = ()
    ttl_seconds: int | None = None
    acknowledge_cursor: int | None = None
    expected_revision: int | None = None

    @classmethod
    def from_dict(cls, payload: Any) -> WorkingSetUpdate:
        if not isinstance(payload, dict):
            raise InvalidRequestError("working_set.update request must be an object")
        _reject_unknown(
            payload,
            {"activity_id", "project_id", "session_id", "task_ref", "focus", "resource_refs", "add", "remove",
             "ttl_seconds", "acknowledge_cursor", "expected_revision"},
            "working_set",
        )
        resource_refs = []
        for index, ref in enumerate(payload.get("resource_refs") or []):
            if not isinstance(ref, dict):
                raise InvalidRequestError(f"working_set.resource_refs[{index}] must be an object")
            _reject_unknown(ref, {"kind", "id", "volatile", "label"}, f"working_set.resource_refs[{index}]")
            resource_refs.append(
                {
                    "kind": _string(ref, "kind", required=True, where="resource_ref"),
                    "id": _string(ref, "id", required=True, max_length=1000, where="resource_ref"),
                    "volatile": _bool(ref, "volatile", default=False, where="resource_ref"),
                    "label": _string(ref, "label", max_length=MAX_SHORT_TEXT, where="resource_ref"),
                }
            )
        additions = []
        for index, item in enumerate(payload.get("add") or []):
            if not isinstance(item, dict):
                raise InvalidRequestError(f"working_set.add[{index}] must be an object")
            _reject_unknown(item, {"memory_id", "pinned", "ttl_seconds", "reason"}, f"working_set.add[{index}]")
            additions.append(
                {
                    "memory_id": _string(item, "memory_id", required=True, where="working_set.add"),
                    "pinned": _bool(item, "pinned", default=False, where="working_set.add"),
                    "ttl_seconds": _int(item, "ttl_seconds", minimum=1, maximum=10**8, where="working_set.add"),
                    "reason": _string(item, "reason", max_length=MAX_SHORT_TEXT, where="working_set.add"),
                }
            )
        return cls(
            activity_id=_string(payload, "activity_id", required=True, where="working_set") or "",
            project_id=_string(payload, "project_id", where="working_set"),
            session_id=_string(payload, "session_id", where="working_set"),
            task_ref=_string(payload, "task_ref", where="working_set"),
            focus=_string(payload, "focus", max_length=4000, where="working_set"),
            resource_refs=tuple(resource_refs),
            add=tuple(additions),
            remove=_string_list(payload, "remove", where="working_set"),
            ttl_seconds=_int(payload, "ttl_seconds", minimum=1, maximum=10**8, where="working_set"),
            acknowledge_cursor=_int(payload, "acknowledge_cursor", where="working_set"),
            expected_revision=_int(payload, "expected_revision", where="working_set"),
        )


@dataclass(frozen=True)
class CorrectionRequest:
    memory_id: str
    statement: str
    expected_revision: int | None = None
    reason: str | None = None
    valid_from: str | None = None
    source_event_id: str | None = None

    @classmethod
    def from_dict(cls, payload: Any) -> CorrectionRequest:
        if not isinstance(payload, dict):
            raise InvalidRequestError("correct request must be an object")
        _reject_unknown(payload, {"memory_id", "statement", "expected_revision", "reason", "valid_from", "source_event_id"}, "correct")
        return cls(
            memory_id=_string(payload, "memory_id", required=True, where="correct") or "",
            statement=_string(payload, "statement", required=True, max_length=MAX_TEXT_LENGTH, where="correct") or "",
            expected_revision=_int(payload, "expected_revision", where="correct"),
            reason=_string(payload, "reason", max_length=MAX_SHORT_TEXT, where="correct"),
            valid_from=_timestamp(payload, "valid_from", where="correct"),
            source_event_id=_string(payload, "source_event_id", where="correct"),
        )


APPLICABILITY_SCOPES = frozenset({"personal", "project", "activity", "session"})


@dataclass(frozen=True)
class ApplicabilityUpdate:
    memory_id: str
    scope: str
    project_ids: tuple[str, ...] = ()
    activity_id: str | None = None
    session_id: str | None = None
    valid_to: str | None = None
    expected_revision: int | None = None
    reason: str | None = None

    @classmethod
    def from_dict(cls, payload: Any) -> ApplicabilityUpdate:
        if not isinstance(payload, dict):
            raise InvalidRequestError("applicability.update request must be an object")
        _reject_unknown(
            payload,
            {"memory_id", "scope", "project_ids", "activity_id", "session_id", "valid_to", "expected_revision", "reason"},
            "applicability",
        )
        scope = _string(payload, "scope", required=True, where="applicability") or ""
        if scope not in APPLICABILITY_SCOPES:
            raise InvalidRequestError(f"applicability.scope must be one of {sorted(APPLICABILITY_SCOPES)}")
        request = cls(
            memory_id=_string(payload, "memory_id", required=True, where="applicability") or "",
            scope=scope,
            project_ids=_string_list(payload, "project_ids", where="applicability"),
            activity_id=_string(payload, "activity_id", where="applicability"),
            session_id=_string(payload, "session_id", where="applicability"),
            valid_to=_timestamp(payload, "valid_to", where="applicability"),
            expected_revision=_int(payload, "expected_revision", where="applicability"),
            reason=_string(payload, "reason", max_length=MAX_SHORT_TEXT, where="applicability"),
        )
        if scope == "project" and not request.project_ids:
            raise InvalidRequestError("applicability.project_ids is required for project scope")
        if scope == "activity" and not request.activity_id:
            raise InvalidRequestError("applicability.activity_id is required for activity scope")
        if scope == "session" and not request.session_id:
            raise InvalidRequestError("applicability.session_id is required for session scope")
        return request


@dataclass(frozen=True)
class SuppressRequest:
    memory_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    reason: str | None = None
    restore: bool = False

    @classmethod
    def from_dict(cls, payload: Any) -> SuppressRequest:
        if not isinstance(payload, dict):
            raise InvalidRequestError("suppress request must be an object")
        _reject_unknown(payload, {"memory_ids", "evidence_ids", "reason", "restore"}, "suppress")
        request = cls(
            memory_ids=_string_list(payload, "memory_ids", where="suppress"),
            evidence_ids=_string_list(payload, "evidence_ids", where="suppress"),
            reason=_string(payload, "reason", max_length=MAX_SHORT_TEXT, where="suppress"),
            restore=_bool(payload, "restore", where="suppress"),
        )
        if not request.memory_ids and not request.evidence_ids:
            raise InvalidRequestError("suppress requires memory_ids or evidence_ids")
        return request


ERASE_BOUNDARIES = frozenset(
    {"memory_ids", "evidence_ids", "source_event_ids", "episode_id", "session_id", "project_id", "time_range", "all"}
)
SHARED_EVIDENCE_POLICIES = frozenset({"whole_source", "partial_redaction", "keep_shared"})


@dataclass(frozen=True)
class ErasePreviewRequest:
    boundary: dict[str, Any]
    shared_evidence: str = "keep_shared"
    include_derived: bool = True

    @classmethod
    def from_dict(cls, payload: Any) -> ErasePreviewRequest:
        if not isinstance(payload, dict):
            raise InvalidRequestError("erase.preview request must be an object")
        _reject_unknown(payload, {"boundary", "shared_evidence", "include_derived"}, "erase.preview")
        boundary = _object(payload, "boundary", "erase.preview")
        if not boundary:
            raise InvalidRequestError("erase.preview.boundary is required")
        _reject_unknown(boundary, set(ERASE_BOUNDARIES), "erase.preview.boundary")
        if len(boundary) != 1:
            raise InvalidRequestError("erase.preview.boundary must name exactly one boundary type")
        kind, value = next(iter(boundary.items()))
        if kind in ("memory_ids", "evidence_ids", "source_event_ids"):
            if not isinstance(value, list) or not value or len(value) > 1000 or not all(isinstance(item, str) for item in value):
                raise InvalidRequestError(f"boundary.{kind} must be a non-empty list of ids")
        elif kind in ("episode_id", "session_id", "project_id"):
            if not isinstance(value, str) or not value:
                raise InvalidRequestError(f"boundary.{kind} must be a non-empty string")
        elif kind == "time_range":
            if not isinstance(value, dict):
                raise InvalidRequestError("boundary.time_range must be an object")
            _reject_unknown(value, {"start", "end"}, "boundary.time_range")
            _timestamp(value, "start", required=True, where="boundary.time_range")
            _timestamp(value, "end", required=True, where="boundary.time_range")
        elif kind == "all":
            if value is not True:
                raise InvalidRequestError("boundary.all must be true")
        shared = _string(payload, "shared_evidence", where="erase.preview") or "keep_shared"
        if shared not in SHARED_EVIDENCE_POLICIES:
            raise InvalidRequestError(f"shared_evidence must be one of {sorted(SHARED_EVIDENCE_POLICIES)}")
        return cls(boundary=boundary, shared_evidence=shared, include_derived=_bool(payload, "include_derived", default=True, where="erase.preview"))

    @property
    def broad(self) -> bool:
        kind = next(iter(self.boundary))
        return kind in ("session_id", "project_id", "time_range", "all", "episode_id")


FEEDBACK_KINDS = frozenset({"used", "success", "failure", "correction", "confirmation", "rejection"})


@dataclass(frozen=True)
class FeedbackRequest:
    kind: str
    memory_ids: tuple[str, ...] = ()
    context_pack_id: str | None = None
    task_ref: str | None = None
    method: str | None = None
    situation: dict[str, Any] = field(default_factory=dict)
    note: str | None = None

    @classmethod
    def from_dict(cls, payload: Any) -> FeedbackRequest:
        if not isinstance(payload, dict):
            raise InvalidRequestError("feedback request must be an object")
        _reject_unknown(payload, {"kind", "memory_ids", "context_pack_id", "task_ref", "method", "situation", "note"}, "feedback")
        kind = _string(payload, "kind", required=True, where="feedback") or ""
        if kind not in FEEDBACK_KINDS:
            raise InvalidRequestError(f"feedback.kind must be one of {sorted(FEEDBACK_KINDS)}")
        return cls(
            kind=kind,
            memory_ids=_string_list(payload, "memory_ids", where="feedback"),
            context_pack_id=_string(payload, "context_pack_id", where="feedback"),
            task_ref=_string(payload, "task_ref", where="feedback"),
            method=_string(payload, "method", max_length=MAX_SHORT_TEXT, where="feedback"),
            situation=_scalar_mapping(payload.get("situation"), "situation", where="feedback"),
            note=_string(payload, "note", max_length=MAX_SHORT_TEXT, where="feedback"),
        )


@dataclass(frozen=True)
class ReflectRequest:
    project_id: str | None = None
    episode_id: str | None = None
    max_items: int = 200
    budget_ms: int = 500

    @classmethod
    def from_dict(cls, payload: Any) -> ReflectRequest:
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise InvalidRequestError("maintenance.reflect request must be an object")
        _reject_unknown(payload, {"project_id", "episode_id", "max_items", "budget_ms"}, "maintenance.reflect")
        return cls(
            project_id=_string(payload, "project_id", where="reflect"),
            episode_id=_string(payload, "episode_id", where="reflect"),
            max_items=_int(payload, "max_items", minimum=1, maximum=5000, default=200, where="reflect") or 200,
            budget_ms=_int(payload, "budget_ms", minimum=10, maximum=60_000, default=500, where="reflect") or 500,
        )
