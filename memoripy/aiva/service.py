"""Transport-independent request handling for the AIVA memory service.

The UDS server (:mod:`memoripy.aiva.protocol`) and any future D-Bus bridge
call :meth:`AivaService.call` with a verified :class:`CallerAuthority`. The
handlers never import code, run SQL from requests, accept filesystem paths,
or grant authority from request bodies.

Every response carries the API version, request ID, effective owner, the
owner's revision and privacy epoch, and an explicit outcome.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ..authority import PRIVILEGED_FIELDS, CallerAuthority, Capability, PermissionDenied
from .contracts import (
    API_VERSION,
    AivaError,
    CancelledError,
    DeadlineExceededError,
    ErrorCode,
    InvalidRequestError,
    PermissionDeniedError,
    StoreUnavailableError,
    UnsupportedError,
)
from .facade import AivaMemory
from .schema import SchemaValidationError, validate_params

RPC_CODES = {
    ErrorCode.INVALID_REQUEST.value: -32602,
    ErrorCode.INVALID_EVIDENCE.value: -32602,
    ErrorCode.PERMISSION_DENIED.value: -32001,
    ErrorCode.NOT_FOUND.value: -32004,
    ErrorCode.STALE_REVISION.value: -32009,
    ErrorCode.SCOPE_CONFLICT.value: -32010,
    ErrorCode.INSUFFICIENT_CONTEXT_BUDGET.value: -32011,
    ErrorCode.PROVIDER_UNAVAILABLE.value: -32012,
    ErrorCode.EXTRACTION_PENDING.value: -32013,
    ErrorCode.STORE_UNAVAILABLE.value: -32014,
    ErrorCode.STORAGE_FULL.value: -32015,
    ErrorCode.ERASURE_INCOMPLETE.value: -32016,
    ErrorCode.IDEMPOTENCY_CONFLICT.value: -32017,
    ErrorCode.DEADLINE_EXCEEDED.value: -32018,
    ErrorCode.CANCELLED.value: -32019,
    ErrorCode.OVERLOADED.value: -32020,
    ErrorCode.REVOKED_SOURCE.value: -32021,
    ErrorCode.UNSUPPORTED.value: -32022,
    ErrorCode.INTERNAL.value: -32603,
}

Handler = Callable[[dict[str, Any], CallerAuthority, dict[str, Any]], dict[str, Any]]


class RequestContext:
    def __init__(self, *, request_id: str, deadline: float | None, cancelled: Callable[[], bool]):
        self.request_id = request_id
        self.deadline = deadline
        self.cancelled = cancelled

    def checkpoint(self) -> None:
        if self.cancelled():
            raise CancelledError("request was cancelled")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise DeadlineExceededError("request deadline passed before completion")


class AivaService:
    def __init__(self, memory: AivaMemory):
        self.memory = memory
        self.handlers: dict[str, Handler] = {
            "capture": self._capture,
            "capture.status": lambda p, a, m: self.memory.capture_status(a, p["capture_id"]),
            "capture.await": self._capture_await,
            "recall": lambda p, a, m: self.memory.recall(a, p),
            "context.build": lambda p, a, m: self.memory.build_context(a, p),
            "working_set.update": lambda p, a, m: self.memory.update_working_set(a, p),
            "working_set.get": lambda p, a, m: self.memory.get_working_set(a, p["activity_id"]),
            "inspect": lambda p, a, m: self.memory.inspect(a, p["memory_id"]),
            "history": lambda p, a, m: self.memory.history(a, p["memory_id"]),
            "explain": lambda p, a, m: self.memory.explain(a, p["memory_id"]),
            "correct": lambda p, a, m: self.memory.privacy.correct(a, p, idempotency_key=m.get("idempotency_key")),
            "applicability.update": lambda p, a, m: self.memory.privacy.update_applicability(a, p, idempotency_key=m.get("idempotency_key")),
            "suppress": lambda p, a, m: self.memory.privacy.suppress(a, p, idempotency_key=m.get("idempotency_key")),
            "erase.preview": lambda p, a, m: self.memory.erase_preview(a, p),
            "erase.commit": lambda p, a, m: self.memory.erase_commit(a, p["request_id"], p["digest"]),
            "erase.status": lambda p, a, m: self.memory.erase_status(a, p["request_id"]),
            "feedback": lambda p, a, m: self.memory.feedback(a, p),
            "maintenance.reflect": lambda p, a, m: self.memory.reflect(a, p),
            "maintenance.status": lambda p, a, m: self.memory.maintenance_status(a),
            "changes.read": lambda p, a, m: self.memory.read_changes(a, p.get("cursor", 0), limit=p.get("limit", 100), project_id=p.get("project_id")),
            "export": lambda p, a, m: self.memory.export(a, include_evidence=p.get("include_evidence", True), managed=p.get("managed", False)),
            "import.preview": lambda p, a, m: self.memory.import_preview(a, p["snapshot"], legacy_user_id=p.get("legacy_user_id")),
            "import.commit": lambda p, a, m: self.memory.import_commit(a, p["snapshot"], p["digest"], legacy_user_id=p.get("legacy_user_id")),
            "backup.create": lambda p, a, m: self.memory.create_backup(a, note=p.get("note")),
            "health": self._health,
            "capabilities": lambda p, a, m: self.memory.capabilities(),
        }

    @property
    def methods(self) -> list[str]:
        return sorted(self.handlers)

    def call(
        self,
        method: str,
        params: Any,
        authority: CallerAuthority,
        *,
        request_id: str,
        deadline: float | None = None,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> dict[str, Any]:
        """Execute one request and return the ``result`` envelope.

        Raises :class:`AivaError` subclasses; :meth:`error_payload` turns them
        into the error envelope.
        """

        handler = self.handlers.get(method)
        if handler is None:
            raise UnsupportedError(f"unknown method {method!r}")
        params = dict(params or {})
        privileged = sorted(name for name in params if name in PRIVILEGED_FIELDS)
        if privileged:
            raise PermissionDeniedError(
                "request parameters may not carry authority-bearing fields: " + ", ".join(privileged),
                details={"fields": privileged},
            )
        try:
            validate_params(method, params)
        except SchemaValidationError as exc:
            raise InvalidRequestError(str(exc), details={"path": exc.path}) from exc
        meta = params.pop("meta", {}) or {}
        if meta.get("deadline_ms"):
            requested = time.monotonic() + meta["deadline_ms"] / 1000.0
            deadline = requested if deadline is None else min(deadline, requested)
        context = RequestContext(request_id=meta.get("request_id") or request_id, deadline=deadline, cancelled=cancelled)
        context.checkpoint()
        meta["deadline"] = deadline
        meta["context"] = context
        try:
            data = handler(params, authority, meta)
        except PermissionDenied as exc:
            raise PermissionDeniedError(str(exc)) from exc
        return self.result_envelope(data, authority, request_id=context.request_id, method=method)

    def result_envelope(self, data: dict[str, Any], authority: CallerAuthority, *, request_id: str, method: str) -> dict[str, Any]:
        state = self._owner_state(authority.owner_id)
        return {
            "api_version": API_VERSION,
            "request_id": request_id,
            "owner": authority.owner_id,
            "revision": state[0],
            "privacy_epoch": state[1],
            "outcome": outcome_for(method, data),
            "data": data,
        }

    def error_payload(self, exc: BaseException, *, request_id: str, authority: CallerAuthority | None) -> dict[str, Any]:
        if not isinstance(exc, AivaError):
            if isinstance(exc, PermissionDenied):
                exc = PermissionDeniedError(str(exc))
            else:
                exc = AivaError("internal error")
        state = self._owner_state(authority.owner_id) if authority is not None else (None, None)
        return {
            "code": RPC_CODES.get(exc.code, -32603),
            "message": exc.message,
            "data": {
                "api_version": API_VERSION,
                "request_id": request_id,
                "owner": authority.owner_id if authority is not None else None,
                "revision": state[0],
                "privacy_epoch": state[1],
                "outcome": "error",
                "error_code": exc.code,
                "details": _safe_details(exc.details),
                "retryable": bool(getattr(exc, "retryable", False)),
            },
        }

    def _owner_state(self, owner_id: str) -> tuple[int | None, int | None]:
        try:
            with self.memory.store.reader() as view:
                state = view.owner_state(owner_id)
            return state.revision, state.privacy_epoch
        except Exception:  # noqa: BLE001 - envelope metadata must not mask the real outcome
            return None, None

    # -- handlers ----------------------------------------------------------------

    def _capture(self, params: dict[str, Any], authority: CallerAuthority, meta: dict[str, Any]) -> dict[str, Any]:
        return self.memory.capture(authority, params, idempotency_key=meta.get("idempotency_key"), deadline=meta.get("deadline"))

    def _capture_await(self, params: dict[str, Any], authority: CallerAuthority, meta: dict[str, Any]) -> dict[str, Any]:
        """Wait in short slices so cancellation and deadlines are honoured."""

        context: RequestContext = meta["context"]
        timeout_at = time.monotonic() + params.get("timeout_ms", 5000) / 1000.0
        deadline_binds = context.deadline is not None and context.deadline <= timeout_at
        until = context.deadline if deadline_binds else timeout_at
        while True:
            context.checkpoint()
            remaining_ms = int((until - time.monotonic()) * 1000)
            status = self.memory.await_materialized(authority, params["capture_id"], timeout_ms=max(min(remaining_ms, 100), 0))
            if status["memory_state"] != "pending":
                return status
            if remaining_ms <= 0:
                # Running out of the request's deadline is an error, not a
                # pending answer; running out of the caller's own timeout_ms
                # returns the pending status.
                if deadline_binds:
                    raise DeadlineExceededError("request deadline passed before completion")
                return status

    def _health(self, params: dict[str, Any], authority: CallerAuthority, meta: dict[str, Any]) -> dict[str, Any]:
        health = self.memory.health()
        if not authority.has(Capability.ADMIN):
            # Non-admin callers get status and capability-relevant fields only.
            return {key: health[key] for key in ("api_version", "status", "degraded", "embedding", "boot_id")}
        return health


def outcome_for(method: str, data: dict[str, Any]) -> str:
    if method == "recall":
        return data.get("outcome", "ok")
    if method == "context.build":
        return data.get("outcome", "ok")
    if method == "capture":
        return "accepted" if data.get("evidence_state") == "durable" else "not_accepted"
    if method in ("capture.status", "capture.await"):
        return data.get("memory_state", "ok")
    if method in ("erase.commit",):
        return "ok" if data.get("status") == "complete" else ErrorCode.ERASURE_INCOMPLETE.value
    if method == "erase.status":
        receipt = data.get("receipt") or {}
        if receipt and receipt.get("status") != "complete":
            return ErrorCode.ERASURE_INCOMPLETE.value
        return data.get("status", "ok")
    return "ok"


def _safe_details(details: dict[str, Any]) -> dict[str, Any]:
    """Keep error details to identifiers and codes; never echo content."""

    output = {}
    for key, value in (details or {}).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            output[key] = value if not isinstance(value, str) else value[:200]
        elif isinstance(value, list):
            output[key] = [item if isinstance(item, (int, float, bool)) else str(item)[:200] for item in value[:50]]
    return output


def ensure_available(memory: AivaMemory | None) -> AivaMemory:
    if memory is None:
        raise StoreUnavailableError("memory store is not open")
    return memory
