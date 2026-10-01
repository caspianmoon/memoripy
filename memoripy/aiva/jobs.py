"""Durable, memory-only background jobs.

Jobs are rows in the store. A worker leases a job in one short transaction,
does its work outside any transaction, and commits its results *and* the job
completion in a second short transaction that first verifies it still holds
the lease. A killed worker leaves either nothing (crash before commit) or a
completed job (crash after commit); an expired lease is re-leased and the
re-run reaches the same semantic result because reconciliation treats the
same provenance root as a restatement, not new support.

Job kinds form a closed set. A job handler can only read and write memory;
there is no mechanism for a job to run code or OS actions.
"""

from __future__ import annotations

import secrets
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..repositories.sqlite import SQLiteUnitOfWork, dumps, loads
from ..temporal import canonical_in, canonical_now
from ..utils import generate_id

if TYPE_CHECKING:
    from .facade import AivaMemory

JOB_KINDS = frozenset({"extract", "embed", "reflect", "revalidate", "reembed", "maintenance"})


class StaleLease(RuntimeError):
    """The job was re-leased or cancelled while this worker was working."""


@dataclass(frozen=True)
class LeasedJob:
    job_id: str
    owner_id: str
    kind: str
    input: dict[str, Any]
    input_revision: int
    privacy_epoch: int
    capture_id: str | None
    lease_token: str
    attempts: int
    max_attempts: int


def _iso_in(seconds: float) -> str:
    return canonical_in(seconds)


class JobQueue:
    def __init__(self, memory: AivaMemory):
        self.memory = memory
        self.handlers: dict[str, Callable[[LeasedJob], Any]] = {}
        self.worker_id = f"worker-{secrets.token_hex(4)}"
        self._wake = threading.Condition()
        self._completed = threading.Condition()
        self._threads: list[threading.Thread] = []
        self._stopping = threading.Event()
        self.failures: list[dict[str, Any]] = []

    # -- enqueue ---------------------------------------------------------------

    def enqueue(
        self,
        uow: SQLiteUnitOfWork,
        *,
        owner_id: str,
        kind: str,
        priority: int,
        payload: dict[str, Any],
        capture_id: str | None = None,
        not_before: str | None = None,
        max_attempts: int | None = None,
        dedupe_key: str | None = None,
    ) -> str:
        if kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind {kind!r}")
        if dedupe_key is not None:
            existing = uow.row(
                "SELECT job_id FROM jobs WHERE owner_id = ? AND kind = ? AND status IN ('pending', 'leased') "
                "AND json_extract(input_json, '$.dedupe_key') = ?",
                (owner_id, kind, dedupe_key),
            )
            if existing is not None:
                return existing["job_id"]
            payload = {**payload, "dedupe_key": dedupe_key}
        state = uow.owner_state(owner_id)
        job_id = generate_id("job")
        now = canonical_now()
        uow.insert(
            "jobs",
            {
                "job_id": job_id,
                "owner_id": owner_id,
                "kind": kind,
                "status": "pending",
                "priority": priority,
                "capture_id": capture_id,
                "input_json": dumps(payload),
                "input_revision": state.revision,
                "privacy_epoch": state.privacy_epoch,
                "not_before": not_before,
                "max_attempts": max_attempts or self.memory.config.job_max_attempts,
                "created_at": now,
                "updated_at": now,
            },
        )
        uow.notify_after_commit("job_enqueued", {"job_id": job_id})
        return job_id

    # -- lease / complete / fail ------------------------------------------------

    def lease(self, *, job_ids: list[str] | None = None, kinds: tuple[str, ...] | None = None) -> LeasedJob | None:
        lease_seconds = self.memory.config.job_lease_seconds
        token = secrets.token_hex(12)

        def unit(uow: SQLiteUnitOfWork) -> LeasedJob | None:
            now = canonical_now()
            clauses = [
                "(status = 'pending' AND (not_before IS NULL OR not_before <= ?)) OR (status = 'leased' AND lease_expires_at < ?)"
            ]
            params: list[Any] = [now, now]
            sql = f"SELECT * FROM jobs WHERE ({clauses[0]})"
            if job_ids:
                sql += f" AND job_id IN ({','.join('?' * len(job_ids))})"
                params.extend(job_ids)
            if kinds:
                sql += f" AND kind IN ({','.join('?' * len(kinds))})"
                params.extend(kinds)
            sql += " ORDER BY priority, created_at LIMIT 1"
            row = None
            for _ in range(50):
                row = uow.row(sql, params)
                if row is None:
                    return None
                if int(row["attempts"]) < int(row["max_attempts"]):
                    break
                # An expired lease on a job that already used every attempt:
                # the previous worker died repeatedly. Record the failure.
                uow.update(
                    "jobs",
                    {"status": "failed", "error_code": "max_attempts_exceeded", "updated_at": now, "lease_token": None},
                    "job_id = ?",
                    (row["job_id"],),
                )
                self._settle_capture(uow, row["capture_id"])
                row = None
            if row is None:
                return None
            uow.update(
                "jobs",
                {
                    "status": "leased",
                    "lease_owner": self.worker_id,
                    "lease_token": token,
                    "lease_expires_at": _iso_in(lease_seconds),
                    "attempts": int(row["attempts"]) + 1,
                    "updated_at": now,
                },
                "job_id = ?",
                (row["job_id"],),
            )
            return LeasedJob(
                job_id=row["job_id"],
                owner_id=row["owner_id"],
                kind=row["kind"],
                input=loads(row["input_json"], {}),
                input_revision=int(row["input_revision"]),
                privacy_epoch=int(row["privacy_epoch"]),
                capture_id=row["capture_id"],
                lease_token=token,
                attempts=int(row["attempts"]) + 1,
                max_attempts=int(row["max_attempts"]),
            )

        return self.memory.store.write(unit, label="job.lease")

    def verify_lease(self, uow: SQLiteUnitOfWork, job: LeasedJob) -> None:
        row = uow.row("SELECT status, lease_token FROM jobs WHERE job_id = ?", (job.job_id,))
        if row is None or row["status"] != "leased" or row["lease_token"] != job.lease_token:
            raise StaleLease(f"job {job.job_id} is no longer leased by this worker")

    def complete(self, uow: SQLiteUnitOfWork, job: LeasedJob, result: dict[str, Any], *, status: str = "done") -> None:
        self.verify_lease(uow, job)
        uow.update(
            "jobs",
            {
                "status": status,
                "result_json": dumps(result),
                "lease_token": None,
                "lease_owner": None,
                "lease_expires_at": None,
                "updated_at": canonical_now(),
            },
            "job_id = ?",
            (job.job_id,),
        )
        self._settle_capture(uow, job.capture_id)
        uow.notify_after_commit("job_completed", {"job_id": job.job_id, "capture_id": job.capture_id})

    def fail(self, job: LeasedJob, *, error_code: str, retryable: bool) -> None:
        backoff = self.memory.config.job_retry_backoff_seconds * (2 ** max(job.attempts - 1, 0))

        def unit(uow: SQLiteUnitOfWork) -> None:
            row = uow.row("SELECT status, lease_token FROM jobs WHERE job_id = ?", (job.job_id,))
            if row is None or row["lease_token"] != job.lease_token:
                return
            final = not retryable or job.attempts >= job.max_attempts
            uow.update(
                "jobs",
                {
                    "status": "failed" if final else "pending",
                    "error_code": error_code,
                    "not_before": None if final else _iso_in(backoff),
                    "lease_token": None,
                    "lease_owner": None,
                    "lease_expires_at": None,
                    "updated_at": canonical_now(),
                },
                "job_id = ?",
                (job.job_id,),
            )
            if final:
                self._settle_capture(uow, job.capture_id)
            uow.notify_after_commit("job_completed", {"job_id": job.job_id, "capture_id": job.capture_id})

        self.memory.store.write(unit, label="job.fail")

    def cancel_for_evidence(self, uow: SQLiteUnitOfWork, owner_id: str, evidence_ids: set[str], reason: str) -> list[str]:
        """Cancel pending or leased jobs whose inputs reference erased material.

        The job input is scrubbed so that no identifier list of erased
        evidence survives in a cancelled payload.
        """

        cancelled = []
        for row in uow.rows(
            "SELECT job_id, input_json FROM jobs WHERE owner_id = ? AND status IN ('pending', 'leased')", (owner_id,)
        ):
            payload = loads(row["input_json"], {})
            referenced = set(payload.get("evidence_ids") or []) | set(payload.get("source_evidence_ids") or [])
            if referenced & evidence_ids:
                uow.update(
                    "jobs",
                    {
                        "status": "cancelled",
                        "cancelled_reason": reason,
                        "input_json": dumps({"scrubbed": True}),
                        "lease_token": None,
                        "updated_at": canonical_now(),
                    },
                    "job_id = ?",
                    (row["job_id"],),
                )
                cancelled.append(row["job_id"])
        return cancelled

    def _settle_capture(self, uow: SQLiteUnitOfWork, capture_id: str | None) -> None:
        if not capture_id:
            return
        counts = {
            row["status"]: int(row["n"])
            for row in uow.rows("SELECT status, count(*) AS n FROM jobs WHERE capture_id = ? GROUP BY status", (capture_id,))
        }
        open_jobs = counts.get("pending", 0) + counts.get("leased", 0)
        if open_jobs:
            return
        status = "materialized"
        if counts.get("failed"):
            status = "failed" if not counts.get("done") else "partial"
        if counts.get("cancelled") and not counts.get("done"):
            status = "cancelled"
        state_row = uow.row("SELECT owner_id FROM captures WHERE capture_id = ?", (capture_id,))
        if state_row is None:
            return
        revision = uow.owner_state(state_row["owner_id"]).revision
        uow.update(
            "captures",
            {"status": status, "materialized_revision": revision, "completed_at": canonical_now()},
            "capture_id = ?",
            (capture_id,),
        )

    # -- running -----------------------------------------------------------------

    def run_one(self, *, job_ids: list[str] | None = None, kinds: tuple[str, ...] | None = None) -> bool:
        job = self.lease(job_ids=job_ids, kinds=kinds)
        if job is None:
            return False
        handler = self.handlers.get(job.kind)
        if handler is None:
            self.fail(job, error_code="unknown_job_kind", retryable=False)
            return True
        try:
            handler(job)
        except StaleLease:
            pass
        except Exception as exc:  # noqa: BLE001 - failures are recorded and retried
            from .providers import ProviderError

            retryable = isinstance(exc, ProviderError) or getattr(exc, "retryable", False)
            code = getattr(exc, "code", None) or type(exc).__name__
            self.failures.append(
                {"job_id": job.job_id, "kind": job.kind, "code": code, "trace": traceback.format_exc(limit=3)}
            )
            del self.failures[:-50]
            self.fail(job, error_code=str(code), retryable=retryable)
        return True

    def process_pending(self, *, max_jobs: int | None = None, timeout: float | None = None,
                        job_ids: list[str] | None = None) -> int:
        deadline = time.monotonic() + timeout if timeout is not None else None
        processed = 0
        while max_jobs is None or processed < max_jobs:
            if deadline is not None and time.monotonic() > deadline:
                break
            if not self.run_one(job_ids=job_ids):
                break
            processed += 1
        return processed

    def notify(self, event: str, payload: dict[str, Any]) -> None:
        if event == "job_enqueued":
            with self._wake:
                self._wake.notify_all()
        elif event == "job_completed":
            with self._completed:
                self._completed.notify_all()

    def wait_for_completion(self, timeout: float) -> None:
        with self._completed:
            self._completed.wait(timeout=timeout)

    def start(self, count: int, *, maintenance: Callable[[], None] | None = None, interval: float = 1.0) -> None:
        for index in range(count):
            thread = threading.Thread(
                target=self._loop, args=(maintenance if index == 0 else None, interval), name=f"aiva-memory-job-{index}", daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def _loop(self, maintenance: Callable[[], None] | None, interval: float) -> None:
        last_maintenance = 0.0
        while not self._stopping.is_set():
            worked = False
            try:
                worked = self.run_one()
            except Exception:  # noqa: BLE001 - keep the worker alive; state is in the store
                time.sleep(interval)
            if maintenance is not None and time.monotonic() - last_maintenance > interval * 5:
                last_maintenance = time.monotonic()
                try:
                    maintenance()
                except Exception:  # noqa: BLE001
                    pass
            if not worked:
                with self._wake:
                    self._wake.wait(timeout=interval)

    def stop(self) -> None:
        self._stopping.set()
        with self._wake:
            self._wake.notify_all()
        for thread in self._threads:
            thread.join(timeout=10)
        self._threads.clear()
