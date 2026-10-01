"""``AivaMemory``: the AIVA profile facade over the shared Memoripy core.

The facade holds no memory logic of its own. It wires the incremental SQLite
store to the shared semantics (proposition parsing, admission,
reconciliation, fusion, rendering) and to the AIVA-specific orchestration
modules: ingestion, recall, context, learning, and privacy.

In-process use is a trusted embedding boundary: the host constructs the
:class:`CallerAuthority` for each call. The daemon builds authorities only
from verified capability tokens.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..authority import CallerAuthority, Capability
from ..repositories.errors import (
    DeadlineExceeded,
    StoreError,
)
from ..repositories.errors import (
    StorageFullError as RepoStorageFullError,
)
from ..repositories.errors import (
    StoreUnavailableError as RepoStoreUnavailableError,
)
from ..repositories.sqlite import SQLiteMemoryStore, SQLiteReadView, SQLiteUnitOfWork, loads
from ..repositories.sqlite_runtime import SQLiteRuntimeError
from ..temporal import canonical_in, canonical_now
from ..utils import generate_id
from .config import EMBED_PRIORITY, MAINTENANCE_PRIORITY, AivaConfig
from .contracts import (
    API_VERSION,
    AivaError,
    CaptureRequest,
    ContextRequest,
    DeadlineExceededError,
    NotFoundError,
    RecallRequest,
    StorageFullError,
    StoreUnavailableError,
)
from .ingest import Ingestor
from .jobs import JobQueue, LeasedJob
from .providers import ProviderError, ProviderSet, normalize, validate_vectors
from .recall import Recaller
from .vectors import VectorCache, numpy_available


class TelemetryQueue:
    """Bounded, best-effort retrieval telemetry.

    Telemetry is not evidence and not feedback. When the queue is full new
    events are dropped and counted; recall never blocks on telemetry.
    """

    def __init__(self, maxsize: int):
        self.maxsize = max(int(maxsize), 1)
        self._events: deque[tuple[str, str, str]] = deque()
        self._lock = threading.Lock()
        self.dropped = 0
        self.accepted = 0
        self.flushed = 0

    def _offer(self, owner_id: str, kind: str, ids: list[str]) -> int:
        dropped = 0
        with self._lock:
            for item_id in ids:
                if len(self._events) >= self.maxsize:
                    dropped += 1
                    continue
                self._events.append((owner_id, kind, item_id))
                self.accepted += 1
            self.dropped += dropped
        return dropped

    def offer_retrieval(self, owner_id: str, ids: list[str]) -> int:
        return self._offer(owner_id, "retrieved", ids)

    def offer_inclusion(self, owner_id: str, ids: list[str]) -> int:
        return self._offer(owner_id, "included", ids)

    def drain(self, limit: int = 5000) -> list[tuple[str, str, str]]:
        with self._lock:
            items = [self._events.popleft() for _ in range(min(limit, len(self._events)))]
        return items

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"queued": len(self._events), "capacity": self.maxsize, "accepted": self.accepted, "dropped": self.dropped, "flushed": self.flushed}


class AivaMemory:
    """Memory component for the AIVA OS. Open with :meth:`open`."""

    def __init__(self, store: SQLiteMemoryStore, config: AivaConfig, providers: ProviderSet):
        self.store = store
        self.config = config
        self.providers = providers
        self.boot_id = uuid.uuid4().hex
        self.vectors = VectorCache()
        self.telemetry = TelemetryQueue(config.telemetry_queue_size)
        self.jobs = JobQueue(self)
        self.ingestor = Ingestor(self)
        self.recaller = Recaller(self)
        from .context import ContextBuilder, WorkingSets
        from .learning import Learning
        from .privacy import Privacy

        self.context_builder = ContextBuilder(self)
        self.working_sets = WorkingSets(self)
        self.learning = Learning(self)
        self.privacy = Privacy(self)
        self._context_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._context_cache_lock = threading.Lock()
        self._generation: dict[str, Any] | None = None
        self._generation_lock = threading.Lock()
        self.jobs.handlers.update(
            {
                "extract": self.ingestor.run_extract_job,
                "reflect": self.learning.run_reflect_job,
                "revalidate": self.learning.run_revalidate_job,
                "reembed": self._run_reembed_job,
                "embed": self._run_reembed_job,
                "maintenance": lambda job: self._run_maintenance_job(job),
            }
        )
        store.after_commit_listeners.append(self._after_commit)
        self._closed = False

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        config: AivaConfig | None = None,
        providers: ProviderSet | None = None,
        create: bool = True,
    ) -> AivaMemory:
        config = config or AivaConfig()
        try:
            store = SQLiteMemoryStore.open(path, config.store, create=create)
        except SQLiteRuntimeError as exc:
            raise StoreUnavailableError(str(exc), details={"sqlite": exc.report.to_dict() if exc.report else None}) from exc
        except StoreError as exc:
            raise StoreUnavailableError(str(exc), details={"store_code": exc.code}) from exc
        memory = cls(store, config, providers or ProviderSet())
        memory._ensure_generation()
        memory.privacy.resume_pending_erasures()
        if config.workers > 0:
            memory.jobs.start(config.workers, maintenance=memory.maintenance)
        return memory

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.jobs.stop()
        try:
            self.flush_telemetry()
        except AivaError:
            pass
        self.store.close()

    def __enter__(self) -> AivaMemory:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def bind(self, authority: CallerAuthority) -> AivaSession:
        return AivaSession(self, authority)

    # ------------------------------------------------------------------
    # store access with typed errors
    # ------------------------------------------------------------------

    def store_write(self, fn: Callable[[SQLiteUnitOfWork], Any], *, label: str, deadline: float | None = None) -> Any:
        try:
            return self.store.write(fn, label=label, deadline=deadline)
        except AivaError:
            raise
        except DeadlineExceeded as exc:
            raise DeadlineExceededError(str(exc)) from exc
        except RepoStorageFullError as exc:
            raise StorageFullError(str(exc)) from exc
        except (RepoStoreUnavailableError, StoreError) as exc:
            raise StoreUnavailableError(str(exc)) from exc

    def _after_commit(self, event: str, payload: dict[str, Any]) -> None:
        if event in ("job_enqueued", "job_completed"):
            self.jobs.notify(event, payload)
        if event in ("change", "index"):
            owner = payload.get("owner_id")
            with self._context_cache_lock:
                for key in [key for key in self._context_cache if key[0] == owner]:
                    self._context_cache.pop(key, None)

    # ------------------------------------------------------------------
    # public API (authority passed explicitly)
    # ------------------------------------------------------------------

    def capture(self, authority: CallerAuthority, request: CaptureRequest | dict[str, Any], *,
                idempotency_key: str | None = None, deadline: float | None = None) -> dict[str, Any]:
        return self.ingestor.capture(authority, request, idempotency_key=idempotency_key, deadline=deadline)

    def capture_status(self, authority: CallerAuthority, capture_id: str) -> dict[str, Any]:
        authority.require(Capability.READ) if not authority.has(Capability.CAPTURE) else None
        with self.store.reader() as view:
            row = view.capture(authority.owner_id, capture_id)
            if row is None:
                raise NotFoundError("capture not found", details={"capture_id": capture_id})
            jobs = view.jobs_for_capture(capture_id)
            state = view.owner_state(authority.owner_id)
        status = row["status"]
        memory_state = {
            "accepted": "pending",
            "materialized": "materialized",
            "partial": "partially_materialized",
            "failed": "failed",
            "cancelled": "cancelled",
            "not_applicable": "not_applicable",
        }.get(status, status)
        return {
            "capture_id": capture_id,
            "evidence_state": "durable",
            "memory_state": memory_state,
            "accepted_revision": row["accepted_revision"],
            "materialized_revision": row["materialized_revision"],
            "memory_ids": loads(row["memory_ids_json"], []),
            "jobs": [
                {"job_id": job["job_id"], "kind": job["kind"], "status": job["status"], "attempts": job["attempts"], "error_code": job["error_code"]}
                for job in jobs
            ],
            "details": loads(row["outcome_json"], {}),
            "revision": state.revision,
        }

    def await_materialized(self, authority: CallerAuthority, capture_id: str, *, timeout_ms: int = 5000) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_ms / 1000.0
        while True:
            status = self.capture_status(authority, capture_id)
            if status["memory_state"] != "pending":
                return status
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {**status, "timed_out": True}
            if self.config.workers == 0:
                job_ids = [job["job_id"] for job in status["jobs"] if job["status"] in ("pending", "leased")]
                if not self.jobs.process_pending(job_ids=job_ids, max_jobs=len(job_ids) or 1, timeout=remaining):
                    time.sleep(min(0.05, max(remaining, 0)))
            else:
                self.jobs.wait_for_completion(min(remaining, 0.25))

    def recall(self, authority: CallerAuthority, request: RecallRequest | dict[str, Any]) -> dict[str, Any]:
        return self.recaller.recall(authority, request)

    def build_context(self, authority: CallerAuthority, request: ContextRequest | dict[str, Any]) -> dict[str, Any]:
        return self.context_builder.build(authority, request)

    def update_working_set(self, authority: CallerAuthority, request: Any) -> dict[str, Any]:
        return self.working_sets.update(authority, request)

    def get_working_set(self, authority: CallerAuthority, activity_id: str) -> dict[str, Any]:
        return self.working_sets.get(authority, activity_id)

    def inspect(self, authority: CallerAuthority, memory_id: str) -> dict[str, Any]:
        return self.privacy.inspect(authority, memory_id)

    def history(self, authority: CallerAuthority, memory_id: str) -> dict[str, Any]:
        return self.privacy.history(authority, memory_id)

    def explain(self, authority: CallerAuthority, memory_id: str) -> dict[str, Any]:
        return self.privacy.explain(authority, memory_id)

    def correct(self, authority: CallerAuthority, request: Any) -> dict[str, Any]:
        return self.privacy.correct(authority, request)

    def update_applicability(self, authority: CallerAuthority, request: Any) -> dict[str, Any]:
        return self.privacy.update_applicability(authority, request)

    def suppress(self, authority: CallerAuthority, request: Any) -> dict[str, Any]:
        return self.privacy.suppress(authority, request)

    def erase_preview(self, authority: CallerAuthority, request: Any) -> dict[str, Any]:
        return self.privacy.erase_preview(authority, request)

    def erase_commit(self, authority: CallerAuthority, request_id: str, digest: str) -> dict[str, Any]:
        return self.privacy.erase_commit(authority, request_id, digest)

    def erase_status(self, authority: CallerAuthority, request_id: str) -> dict[str, Any]:
        return self.privacy.erase_status(authority, request_id)

    def feedback(self, authority: CallerAuthority, request: Any) -> dict[str, Any]:
        return self.learning.feedback(authority, request)

    def reflect(self, authority: CallerAuthority, request: Any = None) -> dict[str, Any]:
        return self.learning.reflect(authority, request)

    def maintenance_status(self, authority: CallerAuthority) -> dict[str, Any]:
        authority.require(Capability.READ)
        with self.store.reader() as view:
            counts = view.job_counts(authority.owner_id)
            oldest = view.oldest_pending_job(authority.owner_id)
            state = view.owner_state(authority.owner_id)
            stale = view.scalar("SELECT count(*) FROM memories WHERE owner_id = ? AND status = 'stale'", (authority.owner_id,))
        return {
            "jobs": counts,
            "oldest_pending_job_at": oldest,
            "stale_derived_memories": int(stale or 0),
            "telemetry": self.telemetry.stats(),
            "embedding": self.embedding_status(),
            "revision": state.revision,
            "privacy_epoch": state.privacy_epoch,
        }

    def read_changes(self, authority: CallerAuthority, cursor: int = 0, *, limit: int = 100,
                     project_id: str | None = None) -> dict[str, Any]:
        authority.require(Capability.CHANGES) if not authority.has(Capability.READ) else None
        with self.store.reader() as view:
            rows = view.changes_since(authority.owner_id, cursor, limit=min(max(limit, 1), 1000))
            head = view.change_head(authority.owner_id)
            state = view.owner_state(authority.owner_id)
        signals = []
        for row in rows:
            scope = loads(row["scope_json"], {})
            if project_id is not None and scope.get("project_id") not in (None, project_id):
                continue
            signals.append(
                {
                    "cursor": row["cursor"],
                    "revision": row["store_revision"],
                    "privacy_epoch": row["privacy_epoch"],
                    "reason": row["reason"],
                    "changed_ids": loads(row["changed_ids_json"], []),
                    "scope": scope,
                    "at": row["created_at"],
                }
            )
        next_cursor = rows[-1]["cursor"] if rows else cursor
        return {"signals": signals, "next_cursor": next_cursor, "head": head, "revision": state.revision, "privacy_epoch": state.privacy_epoch}

    def export(self, authority: CallerAuthority, **kwargs: Any) -> dict[str, Any]:
        return self.privacy.export(authority, **kwargs)

    def import_preview(self, authority: CallerAuthority, snapshot: dict[str, Any], *, legacy_user_id: str | None = None) -> dict[str, Any]:
        from ..repositories.migrations.schema4_import import Schema4Importer

        return Schema4Importer(self).preview(authority, snapshot, legacy_user_id=legacy_user_id)

    def import_commit(self, authority: CallerAuthority, snapshot: dict[str, Any], digest: str, *,
                      legacy_user_id: str | None = None) -> dict[str, Any]:
        from ..repositories.migrations.schema4_import import Schema4Importer

        return Schema4Importer(self).commit(authority, snapshot, digest, legacy_user_id=legacy_user_id)

    def create_backup(self, authority: CallerAuthority, *, note: str | None = None) -> dict[str, Any]:
        return self.privacy.create_backup(authority, note=note)

    def process_pending(self, *, max_jobs: int | None = None, timeout: float | None = None) -> int:
        processed = self.jobs.process_pending(max_jobs=max_jobs, timeout=timeout)
        self.flush_telemetry()
        return processed

    # ------------------------------------------------------------------
    # embeddings
    # ------------------------------------------------------------------

    def _identity_matches(self, generation: Any) -> bool:
        provider = self.providers.embedding
        if provider is None or generation is None:
            return False
        identity = provider.identity
        return (
            generation["provider"] == identity.provider
            and generation["model"] == identity.model
            and (generation["model_version"] or None) == (identity.version or None)
            and int(generation["dimensions"]) == int(provider.dimensions)
            and generation["normalization"] == getattr(provider, "normalization", "unit")
            and generation["metric"] == getattr(provider, "metric", "cosine")
        )

    def _ensure_generation(self) -> None:
        provider = self.providers.embedding
        if provider is None:
            self.providers.status.setdefault("embedding", "not_configured")
            return
        identity = provider.identity

        def unit(uow: SQLiteUnitOfWork) -> None:
            generations = uow.generations()
            active = uow.active_generation()
            matching = [row for row in generations if self._identity_matches(row) and row["status"] in ("active", "building")]
            if matching:
                target = matching[0]
            else:
                generation_id = generate_id("gen")
                uow.insert(
                    "embedding_generations",
                    {
                        "generation_id": generation_id,
                        "provider": identity.provider,
                        "model": identity.model,
                        "model_version": identity.version,
                        "dimensions": int(provider.dimensions),
                        "normalization": getattr(provider, "normalization", "unit"),
                        "metric": getattr(provider, "metric", "cosine"),
                        "status": "building" if active is not None else "active",
                        "created_at": canonical_now(),
                        "activated_at": None if active is not None else canonical_now(),
                    },
                )
                target = uow.row("SELECT * FROM embedding_generations WHERE generation_id = ?", (generation_id,))
            owners = uow.owner_ids()
            for owner in owners:
                self.jobs.enqueue(
                    uow,
                    owner_id=owner,
                    kind="reembed",
                    priority=EMBED_PRIORITY,
                    payload={"generation_id": target["generation_id"]},
                    dedupe_key=f"reembed:{target['generation_id']}",
                )

        self.store_write(unit, label="embedding.generation")
        self._generation = None
        self.providers.status["embedding"] = "ok"

    def embedding_generation(self) -> dict[str, Any] | None:
        """The generation new vectors are written to (the provider's own)."""

        provider = self.providers.embedding
        if provider is None:
            return None
        with self._generation_lock:
            if self._generation is not None:
                return self._generation
            with self.store.reader() as view:
                for row in view.generations():
                    if self._identity_matches(row) and row["status"] in ("active", "building"):
                        self._generation = dict(row)
                        return self._generation
        return None

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        provider = self.providers.embedding
        if provider is None:
            raise ProviderError("no embedding provider configured")
        try:
            vectors = provider.embed(list(texts))
        except ProviderError:
            self.providers.status["embedding"] = "unavailable"
            raise
        except Exception as exc:  # noqa: BLE001 - normalized to ProviderError
            self.providers.status["embedding"] = "unavailable"
            raise ProviderError(f"embedding provider failed: {type(exc).__name__}") from exc
        checked = validate_vectors(vectors, count=len(texts), dimensions=int(provider.dimensions))
        self.providers.status["embedding"] = "ok"
        return [normalize(vector) for vector in checked]

    def query_embedding(self, text: str) -> tuple[list[float] | None, str]:
        """Embed a query only in the *active* generation's space.

        During a re-embedding the active generation may belong to a model
        that is no longer configured; queries then run in explicitly
        degraded lexical mode rather than mixing vector spaces.
        """

        if self.providers.embedding is None:
            return None, "not_configured"
        generation = self.embedding_generation()
        if generation is None or generation.get("status") != "active":
            return None, "degraded:reembedding_in_progress"
        try:
            return self.embed_texts([text])[0], "ok"
        except ProviderError:
            return None, "degraded:provider_unavailable"

    def semantic_floor(self) -> float:
        if self.providers.semantic_relevance_floor is not None:
            return float(self.providers.semantic_relevance_floor)
        return float(self.config.semantic_relevance_floor)

    def embedding_status(self) -> dict[str, Any]:
        provider = self.providers.embedding
        with self.store.reader() as view:
            generations = [dict(row) for row in view.generations()]
            counts = {row["generation_id"]: view.embedding_count(row["generation_id"]) for row in generations}
            items = int(view.scalar("SELECT count(*) FROM memories WHERE status IN ('active','pending','disputed')") or 0) + int(
                view.scalar("SELECT count(*) FROM evidence WHERE status = 'active'") or 0
            )
        current = self.embedding_generation()
        return {
            "configured": provider is not None,
            "provider": provider.identity.to_dict() if provider is not None else None,
            "status": self.providers.status.get("embedding", "not_configured"),
            "generation": current["generation_id"] if current else None,
            "generation_status": current["status"] if current else None,
            "generations": [
                {key: row[key] for key in ("generation_id", "provider", "model", "dimensions", "status", "created_at")}
                | {"vectors": counts.get(row["generation_id"], 0)}
                for row in generations
            ],
            "items_indexable": items,
            "vector_cache": self.vectors.stats(),
            "search": "exact" + ("+numpy" if numpy_available() else "+python"),
        }

    def _run_reembed_job(self, job: LeasedJob) -> dict[str, Any]:
        """Fill a generation incrementally; activate it when coverage is complete."""

        generation_id = job.input.get("generation_id")
        batch = 64
        # Batches walk forward by rowid, so filling a generation costs one pass
        # over the store rather than one scan per batch.
        after_memory = int(job.input.get("after_memory_rowid") or 0)
        after_evidence = int(job.input.get("after_evidence_rowid") or 0)
        with self.store.reader() as view:
            generation = view.row("SELECT * FROM embedding_generations WHERE generation_id = ?", (generation_id,))
            if generation is None or not self._identity_matches(generation):
                self.store_write(lambda uow: self.jobs.complete(uow, job, {"skipped": "generation_not_configured"}), label="reembed.skip")
                return {"skipped": True}
            memories = view.rows(
                "SELECT m.rowid, m.statement FROM memories m WHERE m.owner_id = ? AND m.rowid > ? "
                "AND m.status IN ('active','pending','disputed','superseded') "
                "AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.generation_id = ? AND e.item_kind = 'memory' AND e.item_rowid = m.rowid) "
                "ORDER BY m.rowid LIMIT ?",
                (job.owner_id, after_memory, generation_id, batch),
            )
            evidence = view.rows(
                "SELECT v.rowid, v.content FROM evidence v WHERE v.owner_id = ? AND v.rowid > ? AND v.status = 'active' AND v.content IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.generation_id = ? AND e.item_kind = 'evidence' AND e.item_rowid = v.rowid) "
                "ORDER BY v.rowid LIMIT ?",
                (job.owner_id, after_evidence, generation_id, batch),
            )
            exhausted = len(memories) < batch and len(evidence) < batch
            restart = False
            if exhausted and (after_memory or after_evidence):
                # Items written behind the cursor while it advanced: one
                # completeness check before the generation can be activated.
                behind = view.scalar(
                    "SELECT EXISTS (SELECT 1 FROM memories m WHERE m.owner_id = ? AND m.status IN ('active','pending','disputed','superseded') "
                    "AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.generation_id = ? AND e.item_kind = 'memory' AND e.item_rowid = m.rowid)) "
                    "OR EXISTS (SELECT 1 FROM evidence v WHERE v.owner_id = ? AND v.status = 'active' AND v.content IS NOT NULL "
                    "AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.generation_id = ? AND e.item_kind = 'evidence' AND e.item_rowid = v.rowid))",
                    (job.owner_id, generation_id, job.owner_id, generation_id),
                )
                restart = bool(behind)
                exhausted = not behind
        next_cursor = (
            {"after_memory_rowid": 0, "after_evidence_rowid": 0}
            if restart
            else {
                "after_memory_rowid": int(memories[-1]["rowid"]) if memories else after_memory,
                "after_evidence_rowid": int(evidence[-1]["rowid"]) if evidence else after_evidence,
            }
        )
        from ..repositories.sqlite import pack_vector
        from .memories import text_hash

        memory_vectors = self.embed_texts([row["statement"] for row in memories]) if memories else []
        evidence_vectors = self.embed_texts([row["content"] for row in evidence]) if evidence else []
        more = not exhausted

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            self.jobs.verify_lease(uow, job)
            revision = uow.owner_state(job.owner_id).revision
            written = 0
            for kind, rows, vectors, column in (("memory", memories, memory_vectors, "statement"), ("evidence", evidence, evidence_vectors, "content")):
                for row, vector in zip(rows, vectors, strict=True):
                    table = "memories" if kind == "memory" else "evidence"
                    current = uow.row(f"SELECT {column} FROM {table} WHERE rowid = ? AND owner_id = ?", (row["rowid"], job.owner_id))
                    if current is None or current[column] != row[column]:
                        continue
                    uow.execute(
                        "INSERT OR REPLACE INTO embeddings(generation_id, item_kind, item_rowid, owner_id, vector, text_hash, source_revision) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (generation_id, kind, int(row["rowid"]), job.owner_id, pack_vector(vector), text_hash(row[column] or ""), revision),
                    )
                    uow.log_index(job.owner_id, generation_id=generation_id, item_kind=kind, item_rowid=int(row["rowid"]), op="upsert")
                    written += 1
            if more:
                self.jobs.complete(uow, job, {"written": written, "continued": True})
                self.jobs.enqueue(uow, owner_id=job.owner_id, kind="reembed", priority=EMBED_PRIORITY,
                                  payload={"generation_id": generation_id, **next_cursor})
            else:
                self.jobs.complete(uow, job, {"written": written, "complete": True})
                pending = uow.scalar(
                    "SELECT count(*) FROM jobs WHERE kind = 'reembed' AND status IN ('pending','leased') AND job_id != ? "
                    "AND json_extract(input_json, '$.generation_id') = ?",
                    (job.job_id, generation_id),
                )
                if not pending:
                    status = uow.scalar("SELECT status FROM embedding_generations WHERE generation_id = ?", (generation_id,))
                    if status == "building":
                        uow.execute("UPDATE embedding_generations SET status = 'retired', retired_at = ? WHERE status = 'active'", (canonical_now(),))
                        uow.execute(
                            "UPDATE embedding_generations SET status = 'active', activated_at = ? WHERE generation_id = ?",
                            (canonical_now(), generation_id),
                        )
                        uow.add_change(job.owner_id, reason="index.generation_activated", changed_ids=[generation_id], scope={})
            return {"written": written}

        result = self.store_write(unit, label="reembed")
        with self._generation_lock:
            self._generation = None
        return result

    # ------------------------------------------------------------------
    # maintenance
    # ------------------------------------------------------------------

    def warm(self) -> dict[str, int]:
        """Load the active generation's vector partitions for every owner.

        At a few hundred thousand vectors the first load reads hundreds of
        megabytes; the daemon calls this in the background after it starts
        so the first queries do not pay for it. Safe to call at any time."""

        generation = self.embedding_generation()
        if generation is None:
            return {}
        loaded: dict[str, int] = {}
        with self.store.reader() as view:
            for owner in view.owner_ids():
                for kind in ("memory", "evidence"):
                    loaded[f"{owner}:{kind}"] = self.vectors.preload(
                        view, owner_id=owner, generation_id=generation["generation_id"],
                        dimensions=int(generation["dimensions"]), item_kind=kind,
                    )
        return loaded

    def flush_telemetry(self) -> int:
        events = self.telemetry.drain()
        if not events:
            return 0
        now = canonical_now()

        def unit(uow: SQLiteUnitOfWork) -> int:
            for owner_id, kind, item_id in events:
                column = "retrieved" if kind == "retrieved" else "included"
                uow.execute(
                    f"INSERT INTO usage_counters(owner_id, item_id, {column}, last_retrieved_at) VALUES (?, ?, 1, ?) "
                    f"ON CONFLICT(owner_id, item_id) DO UPDATE SET {column} = {column} + 1, last_retrieved_at = excluded.last_retrieved_at",
                    (owner_id, item_id, now),
                )
            return len(events)

        try:
            count = self.store_write(unit, label="telemetry")
        except AivaError:
            self.telemetry.dropped += len(events)
            return 0
        self.telemetry.flushed += count
        return count

    def maintenance(self) -> dict[str, Any]:
        """Bounded memory-only upkeep; never runs a model on its own."""

        refreshed = self.refresh_due_projections()
        flushed = self.flush_telemetry()
        pruned = self._prune_index_log()
        jobs_pruned = self._prune_finished_jobs()
        expired = self.working_sets.expire()
        statistics = self.store.refresh_statistics()
        checkpoint = self.store.checkpoint("PASSIVE")
        return {"projections_refreshed": refreshed, "telemetry_flushed": flushed, "index_log_pruned": pruned, "jobs_pruned": jobs_pruned,
                "working_sets_expired": expired, "planner_statistics": statistics, "checkpoint": checkpoint}

    def _run_maintenance_job(self, job: LeasedJob) -> dict[str, Any]:
        result = self.maintenance()
        self.store_write(lambda uow: self.jobs.complete(uow, job, result), label="maintenance.complete")
        return result

    def refresh_due_projections(self, *, now: str | None = None) -> int:
        """Advance projections whose valid-time boundary has passed."""

        moment = now or canonical_now()
        with self.store.reader() as view:
            due = view.rows(
                "SELECT owner_id, memory_id FROM memories WHERE next_change_at IS NOT NULL AND next_change_at <= ? LIMIT 500",
                (moment,),
            )
        if not due:
            return 0
        from .memories import MemoryWriter

        by_owner: dict[str, list[str]] = {}
        for row in due:
            by_owner.setdefault(row["owner_id"], []).append(row["memory_id"])

        def unit(uow: SQLiteUnitOfWork) -> int:
            count = 0
            for owner, ids in by_owner.items():
                writer = MemoryWriter(uow, owner, generation_id=(self.embedding_generation() or {}).get("generation_id"))
                for memory_id in ids:
                    writer.refresh_projection(memory_id, at=moment)
                    writer._mark("memory.valid_time_transition", memory_id)
                    count += 1
                writer.flush_changes()
            return count

        return self.store_write(unit, label="projection.refresh")

    def _prune_index_log(self) -> int:
        keep = self.config.index_log_retention

        def unit(uow: SQLiteUnitOfWork) -> int:
            head = int(uow.scalar("SELECT coalesce(max(seq), 0) FROM index_log") or 0)
            if head <= keep:
                return 0
            return uow.execute("DELETE FROM index_log WHERE seq <= ?", (head - keep,)).rowcount

        return self.store_write(unit, label="index_log.prune")

    def _prune_finished_jobs(self, batch: int = 5000) -> int:
        cutoff = canonical_in(-self.config.job_retention_days * 86400)

        def unit(uow: SQLiteUnitOfWork) -> int:
            return uow.execute(
                "DELETE FROM jobs WHERE rowid IN (SELECT rowid FROM jobs WHERE status IN ('done', 'cancelled') AND updated_at < ? LIMIT ?)",
                (cutoff, batch),
            ).rowcount

        return self.store_write(unit, label="jobs.prune")

    def schedule_maintenance(self, owner_id: str) -> None:
        self.store_write(
            lambda uow: self.jobs.enqueue(uow, owner_id=owner_id, kind="maintenance", priority=MAINTENANCE_PRIORITY, payload={}, dedupe_key="maintenance"),
            label="maintenance.enqueue",
        )

    # ------------------------------------------------------------------
    # shared helpers
    # ------------------------------------------------------------------

    def citations(self, view: SQLiteReadView, owner_id: str, memory_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Evidence references for memories; erased sources stay visible as
        explicit ``erased`` references instead of disappearing.

        Evidence that supported an earlier version (a value since superseded
        or corrected) keeps its link but is labelled
        ``supported_earlier_version``, so it is never presented as support for
        the current value."""

        current = {
            row["memory_id"]: row["current_version_id"]
            for row in view.rows(
                f"SELECT memory_id, current_version_id FROM memories WHERE +owner_id = ? AND memory_id IN ({','.join('?' * len(memory_ids)) or 'NULL'})",
                (owner_id, *memory_ids),
            )
        }

        def earlier(link: Any) -> bool:
            return link["version_id"] is not None and current.get(link["memory_id"]) not in (None, link["version_id"])

        links = sorted(view.memory_evidence(owner_id, memory_ids), key=earlier)
        evidence = {row["evidence_id"]: row for row in view.evidence_metadata(owner_id, list({link["evidence_id"] for link in links}))}
        output: dict[str, list[dict[str, Any]]] = {memory_id: [] for memory_id in memory_ids}
        seen: set[tuple[str, str]] = set()
        for link in links:
            key = (link["memory_id"], link["evidence_id"])
            if key in seen:
                continue
            seen.add(key)
            role = "supported_earlier_version" if earlier(link) else link["role"]
            row = evidence.get(link["evidence_id"])
            if row is None or row["content_state"] == "erased":
                output[link["memory_id"]].append({"evidence_id": link["evidence_id"], "status": "erased", "role": role})
                continue
            output[link["memory_id"]].append(
                {
                    "evidence_id": link["evidence_id"],
                    "role": role,
                    "source_class": row["source_class"],
                    "speaker": row["speaker"],
                    "occurred_at": row["occurred_at"],
                    "status": row["status"],
                    "span": [link["span_start"], link["span_end"]] if link["span_start"] >= 0 else None,
                }
            )
        return output

    def context_cache_get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        with self._context_cache_lock:
            value = self._context_cache.get(key)
            if value is not None:
                self._context_cache.move_to_end(key)
            return value

    def context_cache_put(self, key: tuple[Any, ...], value: dict[str, Any]) -> None:
        with self._context_cache_lock:
            self._context_cache[key] = value
            while len(self._context_cache) > self.config.context_cache_size:
                self._context_cache.popitem(last=False)

    def invalidate_context_cache(self, owner_id: str | None = None) -> None:
        with self._context_cache_lock:
            if owner_id is None:
                self._context_cache.clear()
            else:
                for key in [key for key in self._context_cache if key[0] == owner_id]:
                    self._context_cache.pop(key, None)

    def invalidate_caches(self, owner_id: str | None = None) -> None:
        """Drop cached context packs and the in-memory vector partitions."""

        self.invalidate_context_cache(owner_id)
        self.vectors.invalidate(owner_id)

    def health(self) -> dict[str, Any]:
        diagnostics = self.store.diagnostics()
        with self.store.reader() as view:
            counts = view.job_counts()
            oldest = view.oldest_pending_job()
        degraded = dict(diagnostics["degraded"])
        runtime = diagnostics["sqlite"]
        for problem in runtime.get("problems", []):
            degraded[f"sqlite:{problem}"] = "present"
        embedding = self.embedding_status()
        if embedding["configured"] and embedding["status"] != "ok":
            degraded["embedding"] = embedding["status"]
        if self.telemetry.dropped:
            degraded["telemetry_dropped"] = str(self.telemetry.dropped)
        status = "ok" if not degraded else "degraded"
        return {
            "api_version": API_VERSION,
            "status": status,
            "degraded": degraded,
            "store": {
                "schema_version": diagnostics["schema_version"],
                "store_id": diagnostics["store_id"],
                "fts_variant": diagnostics["fts_variant"],
                "synchronous": diagnostics["synchronous"],
                "files": diagnostics["files"],
                "pragmas": diagnostics["pragmas"],
                "writer_queue_depth": diagnostics["writer_queue_depth"],
                "write_stats": diagnostics["write_stats"],
            },
            "sqlite": runtime,
            "jobs": counts,
            "oldest_pending_job_at": oldest,
            "telemetry": self.telemetry.stats(),
            "embedding": embedding,
            "providers": self.providers.describe(),
            "boot_id": self.boot_id,
        }

    def capabilities(self) -> dict[str, Any]:
        embedding = self.embedding_status()
        return {
            "api_version": API_VERSION,
            "storage_schema": 5,
            "modes": {
                "offline": True,
                "semantic_retrieval": "ok" if embedding["configured"] and embedding["status"] == "ok" else ("degraded" if embedding["configured"] else "not_configured"),
                "assisted_extraction": "configured" if self.providers.extraction is not None else "not_configured",
                "reflection_provider": "configured" if self.providers.reflection is not None else "deterministic_only",
                "vector_search": embedding["search"],
            },
            "config": self.config.describe(),
            "limits": {
                "max_events_per_capture": self.config.max_events_per_capture,
                "max_evidence_chars": self.config.max_evidence_chars,
            },
        }


class AivaSession:
    """Convenience wrapper that binds one caller authority."""

    def __init__(self, memory: AivaMemory, authority: CallerAuthority):
        self.memory = memory
        self.authority = authority

    def __getattr__(self, name: str) -> Any:
        target = getattr(self.memory, name)
        if not callable(target) or name in ("health", "capabilities", "process_pending", "close", "maintenance"):
            return target

        def bound(*args: Any, **kwargs: Any) -> Any:
            return target(self.authority, *args, **kwargs)

        return bound
