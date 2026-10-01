"""Incremental SQLite storage for the AIVA profile (storage schema 5).

Design:

* One writer thread owns the only write connection. Mutations are submitted
  as short units of work to a bounded queue and run inside ``BEGIN
  IMMEDIATE`` ... ``COMMIT``. A task whose deadline passes before it starts
  is never executed. Model calls, embeddings, and IPC never run inside a
  write transaction; callers compute outside and submit the result.
* Readers use independent per-thread connections with ``query_only`` and a
  deferred transaction, giving each read a consistent WAL snapshot without
  blocking the writer.
* WAL mode with ``synchronous=FULL`` by default, foreign keys on,
  ``secure_delete`` on, temporary storage in memory, bounded busy handling.
* Full-text indexes are FTS5 tables maintained row by row in the same
  transaction as the rows they index.
* The store fails closed: a missing database, missing key, identity mismatch,
  or failed integrity check raises instead of creating an empty store.
"""

from __future__ import annotations

import array
import concurrent.futures
import contextlib
import hashlib
import hmac
import json
import os
import queue
import secrets
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from ..temporal import canonical_now
from ..utils import generate_id
from .errors import (
    CancelledError,
    DeadlineExceeded,
    StorageFullError,
    StoreCorruptedError,
    StoreError,
    StoreUnavailableError,
)
from .migrations.schema5 import COLUMNS, INDEXES, SCHEMA_VERSION, STORE_PROFILE, TABLES, fts_statements
from .sqlite_runtime import SQLiteRuntimeReport, enforce_policy, probe_sqlite

T = TypeVar("T")

DB_NAME = "memory.sqlite3"
MANIFEST_NAME = "store.json"
SECRET_NAME = "secret.key"
LEDGER_NAME = "revocations.ledger"
BACKUP_DIR = "backups"
EXPORT_DIR = "exports"


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)


def loads(value: str | None, default: Any = None) -> Any:
    if value is None or value == "":
        return default
    return json.loads(value)


def pack_vector(values: Sequence[float]) -> bytes:
    data = array.array("f", (float(value) for value in values))
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


def unpack_vector(blob: bytes) -> list[float]:
    data = array.array("f")
    data.frombytes(blob)
    if sys.byteorder != "little":
        data.byteswap()
    return list(data)


# Written at a clean close with the database's size and mtime; see
# SQLiteMemoryStore._take_clean_shutdown_marker.
CLEAN_SHUTDOWN_MARKER = "clean-shutdown.json"


@dataclass
class SQLiteStoreConfig:
    sqlite_policy: str = "strict"
    sqlite_attestation: dict[str, Any] | None = None
    synchronous: str = "FULL"
    busy_timeout_ms: int = 5000
    writer_queue_size: int = 512
    default_write_timeout_s: float = 30.0
    journal_size_limit_bytes: int = 64 * 1024 * 1024
    wal_autocheckpoint_pages: int = 1000
    # Optional page quota. Also used by tests to exercise the disk-full path
    # without filling a real filesystem.
    max_page_count: int | None = None
    quick_check_on_open: bool = True
    # Run quick_check on every open, even after a verified clean shutdown.
    quick_check_always: bool = False
    tokenizer: str = "unicode61 remove_diacritics 2"

    def __post_init__(self) -> None:
        if self.synchronous.upper() not in ("FULL", "EXTRA", "NORMAL"):
            raise ValueError("synchronous must be FULL, EXTRA, or NORMAL")


@dataclass(frozen=True)
class OwnerState:
    owner_id: str
    revision: int
    privacy_epoch: int


@dataclass
class WriteStats:
    writes: int = 0
    rows_changed: int = 0
    last_rows_changed: int = 0
    last_label: str = ""
    deadline_drops: int = 0
    storage_full: int = 0
    failures: int = 0
    max_rows_changed: int = 0
    per_label: dict[str, dict[str, int]] = field(default_factory=dict)

    def record(self, label: str, rows: int) -> None:
        self.writes += 1
        self.rows_changed += rows
        self.last_rows_changed = rows
        self.last_label = label
        self.max_rows_changed = max(self.max_rows_changed, rows)
        entry = self.per_label.setdefault(label, {"writes": 0, "rows_changed": 0, "max_rows": 0})
        entry["writes"] += 1
        entry["rows_changed"] += rows
        entry["max_rows"] = max(entry["max_rows"], rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "writes": self.writes,
            "rows_changed": self.rows_changed,
            "last_rows_changed": self.last_rows_changed,
            "last_label": self.last_label,
            "max_rows_changed": self.max_rows_changed,
            "deadline_drops": self.deadline_drops,
            "storage_full": self.storage_full,
            "failures": self.failures,
            "per_label": {key: dict(value) for key, value in self.per_label.items()},
        }


class _WriteTask:
    __slots__ = ("fn", "label", "deadline", "future")

    def __init__(self, fn: Callable[[Any], Any], label: str, deadline: float | None):
        self.fn = fn
        self.label = label
        self.deadline = deadline
        self.future: concurrent.futures.Future[Any] = concurrent.futures.Future()


def map_sqlite_error(exc: BaseException) -> BaseException:
    if isinstance(exc, StoreError):
        return exc
    if isinstance(exc, sqlite3.Error):
        message = str(exc).lower()
        if "database or disk is full" in message or "disk i/o error" in message and "full" in message:
            return StorageFullError("storage is full; the write was rolled back and nothing was acknowledged")
        if "malformed" in message or "not a database" in message or "corrupt" in message:
            return StoreCorruptedError(f"database integrity failure: {exc}")
        if "database is locked" in message or "busy" in message:
            error = StoreUnavailableError(f"database busy: {exc}")
            error.retryable = True  # type: ignore[attr-defined]
            return error
    return exc


class SQLiteMemoryStore:
    """Owner-partitioned incremental store. Open with :meth:`open`."""

    def __init__(self, directory: Path, config: SQLiteStoreConfig, runtime: SQLiteRuntimeReport):
        self.directory = directory
        self.config = config
        self.runtime = runtime
        self.db_path = directory / DB_NAME
        self.manifest_path = directory / MANIFEST_NAME
        self.secret_path = directory / SECRET_NAME
        self.ledger_path = directory / LEDGER_NAME
        self.backup_dir = directory / BACKUP_DIR
        self.export_dir = directory / EXPORT_DIR
        self.store_id = ""
        self.fts_variant = ""
        self.secret = b""
        self.stats = WriteStats()
        self.degraded: dict[str, str] = {}
        self._local = threading.local()
        self._readers: list[sqlite3.Connection] = []
        self._readers_lock = threading.Lock()
        self._queue: queue.Queue[_WriteTask | None] = queue.Queue(maxsize=max(config.writer_queue_size, 1))
        self._writer_thread: threading.Thread | None = None
        self._writer_conn: sqlite3.Connection | None = None
        self._writer_ready = threading.Event()
        self._writer_error: BaseException | None = None
        self._closed = False
        self._last_checkpoint: dict[str, Any] = {}
        self.after_commit_listeners: list[Callable[[str, dict[str, Any]], None]] = []

    # ------------------------------------------------------------------
    # opening
    # ------------------------------------------------------------------

    @classmethod
    def open(cls, directory: str | Path, config: SQLiteStoreConfig | None = None, *, create: bool = True) -> SQLiteMemoryStore:
        config = config or SQLiteStoreConfig()
        runtime = probe_sqlite(config.sqlite_attestation)
        enforce_policy(runtime, config.sqlite_policy)
        path = Path(directory).expanduser()
        store = cls(path, config, runtime)
        store._open(create=create)
        return store

    def _open(self, *, create: bool) -> None:
        directory = self.directory
        if directory.exists() and not directory.is_dir():
            raise StoreUnavailableError(f"store path {directory} is not a directory")
        clean_shutdown = self._take_clean_shutdown_marker()
        manifest_exists = self.manifest_path.exists()
        db_exists = self.db_path.exists()
        if manifest_exists:
            manifest = self._read_manifest()
            if not db_exists:
                raise StoreUnavailableError(
                    "the store manifest exists but the database is missing; refusing to start an empty replacement"
                )
            if not self.secret_path.exists():
                raise StoreUnavailableError("the store secret key is missing; revocation tokens cannot be verified")
            if int(manifest.get("schema_version", 0)) != SCHEMA_VERSION:
                raise StoreUnavailableError(
                    f"store schema {manifest.get('schema_version')} is not supported by this build (expects {SCHEMA_VERSION})"
                )
            self.store_id = str(manifest["store_id"])
            self.fts_variant = str(manifest["fts_variant"])
            if self.fts_variant == "contentless_delete" and not self.runtime.contentless_delete:
                raise StoreUnavailableError(
                    "this store was created with FTS5 contentless_delete, which the linked SQLite does not support"
                )
        else:
            if db_exists:
                raise StoreUnavailableError(
                    "a database exists without a store manifest; refusing to adopt an unidentified database"
                )
            if not create:
                raise StoreUnavailableError(f"no AIVA memory store exists at {directory}")
            self._initialize_directory()
        self.secret = self.secret_path.read_bytes()
        if len(self.secret) < 32:
            raise StoreUnavailableError("the store secret key is truncated")
        self._start_writer()
        with self.reader() as view:
            meta_id = view.meta("store_id")
            meta_schema = view.meta("schema_version")
        if meta_id != self.store_id or meta_schema != str(SCHEMA_VERSION):
            self.close()
            raise StoreCorruptedError("database identity does not match the store manifest")
        if manifest_exists:
            self.write(_ensure_indexes, label="schema.indexes")
            self.write(lambda uow: _refresh_statistics(uow, first=True), label="schema.statistics")
        # A full quick_check reads the whole file (about a minute for 2 GB).
        # It is skipped only when the last close was clean and the files are
        # byte-for-byte where that close left them; after a crash, a restore,
        # or any outside change, it runs.
        if self.config.quick_check_on_open and (self.config.quick_check_always or not clean_shutdown):
            problems = self.integrity_check(quick=True)
            if problems:
                self.close()
                raise StoreCorruptedError("integrity check failed: " + "; ".join(problems[:5]))

    def _initialize_directory(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            os.chmod(self.directory, 0o700)
        for sub in (self.backup_dir, self.export_dir):
            sub.mkdir(exist_ok=True, mode=0o700)
            with contextlib.suppress(OSError):
                os.chmod(sub, 0o700)
        self.store_id = generate_id("store")
        self.fts_variant = self.runtime.fts_variant or "regular"
        _write_private_file(self.secret_path, secrets.token_bytes(32))
        # Pre-create the database with private permissions; SQLite creates
        # its -wal and -shm files with the same mode.
        descriptor = os.open(str(self.db_path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(descriptor)
        connection = self._connect(writer=True)
        try:
            connection.execute("BEGIN IMMEDIATE")
            for statement in TABLES:
                connection.execute(statement)
            for statement in fts_statements(self.fts_variant, self.config.tokenizer):
                connection.execute(statement)
            if self.runtime.fts5_secure_delete:
                connection.execute("INSERT INTO memory_fts(memory_fts, rank) VALUES('secure-delete', 1)")
                connection.execute("INSERT INTO evidence_fts(evidence_fts, rank) VALUES('secure-delete', 1)")
            now = canonical_now()
            meta = {
                "store_id": self.store_id,
                "schema_version": str(SCHEMA_VERSION),
                "profile": STORE_PROFILE,
                "created_at": now,
                "fts_variant": self.fts_variant,
                "fts_secure_delete": "1" if self.runtime.fts5_secure_delete else "0",
                "sqlite_version_at_creation": self.runtime.version,
            }
            connection.executemany("INSERT INTO store_meta(key, value) VALUES (?, ?)", list(meta.items()))
            connection.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                connection.execute("ROLLBACK")
            connection.close()
            with contextlib.suppress(OSError):
                self.db_path.unlink()
            raise
        connection.close()
        manifest = {
            "store_id": self.store_id,
            "schema_version": SCHEMA_VERSION,
            "profile": STORE_PROFILE,
            "created_at": canonical_now(),
            "fts_variant": self.fts_variant,
            "database": DB_NAME,
        }
        _write_private_file(self.manifest_path, json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))

    def _read_manifest(self) -> dict[str, Any]:
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StoreUnavailableError(f"store manifest is unreadable: {exc}") from exc
        if not isinstance(manifest, dict) or "store_id" not in manifest or "fts_variant" not in manifest:
            raise StoreUnavailableError("store manifest is incomplete")
        return manifest

    def _connect(self, *, writer: bool) -> sqlite3.Connection:
        try:
            connection = sqlite3.connect(
                str(self.db_path),
                isolation_level=None,
                check_same_thread=False,
                timeout=self.config.busy_timeout_ms / 1000.0,
            )
        except sqlite3.Error as exc:
            raise map_sqlite_error(exc) from exc
        connection.row_factory = sqlite3.Row
        pragmas = [
            f"PRAGMA busy_timeout={int(self.config.busy_timeout_ms)}",
            "PRAGMA foreign_keys=ON",
            "PRAGMA secure_delete=ON",
            "PRAGMA temp_store=MEMORY",
            "PRAGMA trusted_schema=OFF",
            f"PRAGMA synchronous={self.config.synchronous.upper()}",
        ]
        try:
            for pragma in pragmas:
                connection.execute(pragma)
            if writer:
                mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                if str(mode).lower() != "wal":
                    raise StoreUnavailableError(f"could not enable WAL mode (got {mode!r})")
                connection.execute(f"PRAGMA journal_size_limit={int(self.config.journal_size_limit_bytes)}")
                connection.execute(f"PRAGMA wal_autocheckpoint={int(self.config.wal_autocheckpoint_pages)}")
                if self.config.max_page_count:
                    connection.execute(f"PRAGMA max_page_count={int(self.config.max_page_count)}")
            else:
                # Term statistics for the full-text indexes, in this
                # connection's temp schema (created before query_only).
                for table in ("memory_fts", "evidence_fts"):
                    with contextlib.suppress(sqlite3.Error):
                        connection.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS temp.{table}_terms USING fts5vocab(main, {table}, 'row')")
                connection.execute("PRAGMA query_only=ON")
        except sqlite3.Error as exc:
            connection.close()
            raise map_sqlite_error(exc) from exc
        return connection

    # ------------------------------------------------------------------
    # writer
    # ------------------------------------------------------------------

    def _start_writer(self) -> None:
        thread = threading.Thread(target=self._writer_loop, name=f"aiva-memory-writer-{self.store_id[-6:]}", daemon=True)
        self._writer_thread = thread
        thread.start()
        self._writer_ready.wait(timeout=30)
        if self._writer_error is not None:
            raise self._writer_error
        if self._writer_conn is None:
            raise StoreUnavailableError("writer connection did not start")

    def _writer_loop(self) -> None:
        try:
            self._writer_conn = self._connect(writer=True)
        except BaseException as exc:  # noqa: BLE001
            self._writer_error = exc
            self._writer_ready.set()
            return
        self._writer_ready.set()
        connection = self._writer_conn
        while True:
            task = self._queue.get()
            if task is None:
                break
            if not task.future.set_running_or_notify_cancel():
                continue
            if task.deadline is not None and time.monotonic() > task.deadline:
                self.stats.deadline_drops += 1
                task.future.set_exception(DeadlineExceeded(f"write {task.label!r} was not started before its deadline"))
                continue
            before = connection.total_changes
            unit = SQLiteUnitOfWork(self, connection)
            try:
                connection.execute("BEGIN IMMEDIATE")
                result = task.fn(unit)
                connection.execute("COMMIT")
            except BaseException as exc:  # noqa: BLE001 - every failure must reach the caller
                with contextlib.suppress(sqlite3.Error):
                    if connection.in_transaction:
                        connection.execute("ROLLBACK")
                mapped = map_sqlite_error(exc)
                if isinstance(mapped, StorageFullError):
                    self.stats.storage_full += 1
                    self.degraded["storage"] = "full"
                elif isinstance(mapped, StoreCorruptedError):
                    self.degraded["integrity"] = "failed"
                self.stats.failures += 1
                task.future.set_exception(mapped)
                continue
            rows = connection.total_changes - before
            self.stats.record(task.label, rows)
            if self.degraded.get("storage") == "full":
                self.degraded.pop("storage", None)
            for event, payload in unit.after_commit_events:
                if event == "__checkpoint__":
                    self._run_checkpoint(connection, str(payload["mode"]))
            task.future.set_result(result)
            for event, payload in unit.after_commit_events:
                if event.startswith("__"):
                    continue
                for listener in list(self.after_commit_listeners):
                    with contextlib.suppress(Exception):
                        listener(event, payload)
        # Leave the store compact for the next open: refresh planner
        # statistics where needed and fold the WAL back into the database.
        with contextlib.suppress(sqlite3.Error):
            connection.execute("PRAGMA optimize")
        with contextlib.suppress(sqlite3.Error):
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with contextlib.suppress(sqlite3.Error):
            connection.close()

    def write(
        self,
        fn: Callable[[SQLiteUnitOfWork], T],
        *,
        label: str,
        deadline: float | None = None,
        timeout: float | None = None,
    ) -> T:
        """Run ``fn`` in one short write transaction on the writer thread.

        ``deadline`` is an absolute :func:`time.monotonic` value. A task still
        queued when its deadline passes is dropped and never executed. Once a
        task has started it runs to commit or rollback.
        """

        if self._closed:
            raise StoreUnavailableError("store is closed")
        if threading.current_thread() is self._writer_thread:
            raise RuntimeError("nested write submitted from inside a write transaction")
        if deadline is None:
            deadline = time.monotonic() + (timeout if timeout is not None else self.config.default_write_timeout_s)
        task = _WriteTask(fn, label, deadline)
        try:
            self._queue.put(task, timeout=max(deadline - time.monotonic(), 0.0))
        except queue.Full as exc:
            raise StoreUnavailableError("writer queue is full (backpressure)") from exc
        while True:
            remaining = deadline - time.monotonic()
            try:
                return task.future.result(timeout=max(remaining, 0.01))
            except concurrent.futures.TimeoutError:
                if task.future.cancel():
                    self.stats.deadline_drops += 1
                    raise DeadlineExceeded(f"write {label!r} timed out before it started") from None
                # Already running: it is a short transaction; wait for it.
                deadline = time.monotonic() + 5.0
            except concurrent.futures.CancelledError as exc:
                raise CancelledError(f"write {label!r} was cancelled") from exc

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    # ------------------------------------------------------------------
    # readers
    # ------------------------------------------------------------------

    def _reader_connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = self._connect(writer=False)
            self._local.connection = connection
            self._local.depth = 0
            with self._readers_lock:
                self._readers.append(connection)
        return connection

    @contextlib.contextmanager
    def reader(self) -> Iterator[SQLiteReadView]:
        if self._closed:
            raise StoreUnavailableError("store is closed")
        connection = self._reader_connection()
        depth = getattr(self._local, "depth", 0)
        if depth == 0:
            try:
                connection.execute("BEGIN")
            except sqlite3.Error as exc:
                raise map_sqlite_error(exc) from exc
        self._local.depth = depth + 1
        try:
            yield SQLiteReadView(self, connection)
        except sqlite3.Error as exc:
            raise map_sqlite_error(exc) from exc
        finally:
            self._local.depth -= 1
            if self._local.depth == 0:
                with contextlib.suppress(sqlite3.Error):
                    connection.execute("COMMIT")

    # ------------------------------------------------------------------
    # maintenance
    # ------------------------------------------------------------------

    def integrity_check(self, *, quick: bool = True) -> list[str]:
        connection = self._connect(writer=False)
        try:
            pragma = "PRAGMA quick_check(20)" if quick else "PRAGMA integrity_check(20)"
            rows = [row[0] for row in connection.execute(pragma)]
        except sqlite3.DatabaseError as exc:
            return [str(exc)]
        finally:
            connection.close()
        return [] if rows == ["ok"] else rows

    def checkpoint(self, mode: str = "PASSIVE") -> dict[str, Any]:
        """Run a WAL checkpoint on the writer connection, outside any transaction."""

        mode = mode.upper()
        if mode not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            raise ValueError("invalid checkpoint mode")
        self.write(lambda unit: unit.defer_checkpoint(mode), label="checkpoint")
        return dict(self._last_checkpoint)

    def _run_checkpoint(self, connection: sqlite3.Connection, mode: str) -> None:
        try:
            busy, log_frames, checkpointed = connection.execute(f"PRAGMA wal_checkpoint({mode})").fetchone()
        except sqlite3.Error as exc:
            self._last_checkpoint = {"mode": mode, "error": str(exc)}
            return
        wal_path = Path(str(self.db_path) + "-wal")
        self._last_checkpoint = {
            "mode": mode,
            "busy": bool(busy),
            "log_frames": log_frames,
            "checkpointed_frames": checkpointed,
            "wal_bytes": wal_path.stat().st_size if wal_path.exists() else 0,
        }

    def backup_to(self, destination: Path) -> dict[str, Any]:
        """Consistent copy through SQLite's online backup API (includes WAL)."""

        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor = os.open(str(destination), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(descriptor)
        source = self._connect(writer=False)
        target = sqlite3.connect(str(destination))
        try:
            source.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")
        finally:
            target.close()
            source.close()
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        return {"path": str(destination), "sha256": digest, "bytes": destination.stat().st_size}

    def file_sizes(self) -> dict[str, int]:
        sizes = {}
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(self.db_path) + suffix)
            sizes[DB_NAME + suffix] = path.stat().st_size if path.exists() else 0
        return sizes

    def refresh_statistics(self) -> str:
        return self.write(_refresh_statistics, label="statistics")

    def diagnostics(self) -> dict[str, Any]:
        with self.reader() as view:
            pragmas = {
                "journal_mode": view.scalar("PRAGMA journal_mode"),
                "page_size": view.scalar("PRAGMA page_size"),
                "page_count": view.scalar("PRAGMA page_count"),
                "freelist_count": view.scalar("PRAGMA freelist_count"),
            }
        return {
            "store_id": self.store_id,
            "schema_version": SCHEMA_VERSION,
            "fts_variant": self.fts_variant,
            "synchronous": self.config.synchronous.upper(),
            "sqlite": self.runtime.to_dict(),
            "files": self.file_sizes(),
            "pragmas": pragmas,
            "writer_queue_depth": self.queue_depth,
            "write_stats": self.stats.to_dict(),
            "degraded": dict(self.degraded),
        }

    def owner_token(self, owner_id: str) -> str:
        """Alphanumeric FTS term that restricts full-text matches to one owner."""

        return "zzo" + hmac.new(self.secret, b"fts-owner\x00" + owner_id.encode("utf-8"), hashlib.sha256).hexdigest()[:24]

    def revocation_token(self, owner_id: str, kind: str, value: str) -> str:
        return hmac.new(
            self.secret, b"revocation\x00" + f"{owner_id}\x00{kind}\x00{value}".encode(), hashlib.sha256
        ).hexdigest()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._queue.put(None)
            self._writer_thread.join(timeout=30)
        with self._readers_lock:
            for connection in self._readers:
                with contextlib.suppress(sqlite3.Error):
                    connection.close()
            self._readers.clear()
        if self._writer_error is None and self.store_id:
            with contextlib.suppress(OSError):
                _write_private_file(self.directory / CLEAN_SHUTDOWN_MARKER, json.dumps(self._file_fingerprint()).encode("utf-8"))

    def _file_fingerprint(self) -> dict[str, Any]:
        wal = Path(str(self.db_path) + "-wal")
        info = self.db_path.stat()
        return {
            "store_id": self.store_id,
            "size": info.st_size,
            "mtime_ns": info.st_mtime_ns,
            "wal_bytes": wal.stat().st_size if wal.exists() else 0,
        }

    def _take_clean_shutdown_marker(self) -> bool:
        """Read and remove the clean-shutdown marker. True only if it matches
        the files exactly (so a crash, which leaves no marker, or any change
        since the close, means False)."""

        marker = self.directory / CLEAN_SHUTDOWN_MARKER
        if not marker.exists():
            return False
        try:
            recorded = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recorded = None
        with contextlib.suppress(OSError):
            marker.unlink()
        if not isinstance(recorded, dict) or not self.db_path.exists():
            return False
        try:
            current = self._file_fingerprint() | {"store_id": recorded.get("store_id")}
        except OSError:
            return False
        return current == recorded and recorded.get("wal_bytes") == 0

    def __enter__(self) -> SQLiteMemoryStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _ensure_indexes(uow: Any) -> int:
    created = 0
    for table, column, add, backfill in COLUMNS:
        columns = {row[1] for row in uow.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            uow.execute(add)
            for statement in backfill:
                uow.execute(statement)
            created += 1
    existing = {row[0] for row in uow.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()}
    for statement in INDEXES:
        name = statement.split("EXISTS", 1)[1].split()[0]
        if name not in existing:
            uow.execute(statement)
            created += 1
    return created


def _refresh_statistics(uow: Any, *, first: bool = False) -> str:
    """Keep planner statistics current (SQLite's recommended practice).

    The analysis is bounded by ``analysis_limit``. A store that has never
    been analysed gets one ANALYZE; afterwards ``PRAGMA optimize`` re-analyses
    only tables whose contents changed enough to matter."""

    uow.execute("PRAGMA analysis_limit=1000")
    analysed = uow.execute("SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchone() is not None
    if not analysed:
        uow.execute("ANALYZE")
        return "analyzed"
    uow.execute("PRAGMA optimize=0x10002" if first else "PRAGMA optimize")
    return "optimized"


def _write_private_file(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    descriptor = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(descriptor, data)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)
    with contextlib.suppress(OSError):
        directory = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


# ----------------------------------------------------------------------
# Row types
# ----------------------------------------------------------------------


@dataclass
class Eligibility:
    """Which memories a query may consider.

    ``scopes`` lists allowed applicability refs as ``(scope_kind, ref)``
    pairs, for example ``("personal", "")`` or ``("project", "p1")``. ``None``
    means no applicability filter (owner-wide inspection); the owner filter
    is always applied regardless.
    """

    statuses: tuple[str, ...] = ("active",)
    scopes: tuple[tuple[str, str], ...] | None = (("personal", ""),)
    valid_at: str | None = None
    kinds: tuple[str, ...] | None = None
    exclude_kinds: tuple[str, ...] = ()

    def sql(self, alias: str = "m") -> tuple[str, list[Any]]:
        clauses = [f"{alias}.status IN ({','.join('?' * len(self.statuses))})"]
        params: list[Any] = list(self.statuses)
        if self.valid_at:
            # Almost every memory is valid now, so these filters must never
            # steer the planner away from a selective index (unary plus).
            clauses.append(f"(+{alias}.valid_from IS NULL OR +{alias}.valid_from <= ?)")
            clauses.append(f"(+{alias}.valid_to IS NULL OR +{alias}.valid_to > ?)")
            params.extend([self.valid_at, self.valid_at])
        if self.kinds:
            clauses.append(f"{alias}.kind IN ({','.join('?' * len(self.kinds))})")
            params.extend(self.kinds)
        if self.exclude_kinds:
            clauses.append(f"{alias}.kind NOT IN ({','.join('?' * len(self.exclude_kinds))})")
            params.extend(self.exclude_kinds)
        if self.scopes is not None:
            if not self.scopes:
                clauses.append("0")
            else:
                values = ",".join("(?,?)" for _ in self.scopes)
                # Single-scope memories (the common case) use the indexed
                # primary scope columns; multi-scope memories are checked
                # against the applicability table.
                clauses.append(
                    f"(({alias}.multi_scope = 0 AND ({alias}.scope_kind, {alias}.scope_ref) IN (VALUES {values})) OR "
                    f"({alias}.multi_scope = 1 AND EXISTS (SELECT 1 FROM memory_applicability a "
                    f"WHERE a.memory_rowid = {alias}.rowid AND (a.scope_kind, a.scope_ref) IN (VALUES {values}))))"
                )
                for kind, ref in self.scopes:
                    params.extend([kind, ref])
                for kind, ref in self.scopes:
                    params.extend([kind, ref])
        return " AND ".join(clauses), params


class SQLiteReadView:
    """Query-oriented read access. Every method takes the owner explicitly.

    Lookups by a unique key or rowid write the owner check as
    ``+owner_id = ?``: the unary plus keeps the check but stops the planner
    from choosing an owner-prefixed index, which would visit every row the
    owner has instead of the few requested."""

    def __init__(self, store: SQLiteMemoryStore, connection: sqlite3.Connection):
        self.store = store
        self.connection = connection

    # generic ----------------------------------------------------------------
    def rows(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self.connection.execute(sql, tuple(params)).fetchall()

    def row(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self.connection.execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        found = self.connection.execute(sql, tuple(params)).fetchone()
        return found[0] if found is not None else None

    def meta(self, key: str) -> str | None:
        return self.scalar("SELECT value FROM store_meta WHERE key = ?", (key,))

    # owners -----------------------------------------------------------------
    def owner_state(self, owner_id: str) -> OwnerState:
        found = self.row("SELECT revision, privacy_epoch FROM owners WHERE owner_id = ?", (owner_id,))
        if found is None:
            return OwnerState(owner_id, 0, 0)
        return OwnerState(owner_id, int(found["revision"]), int(found["privacy_epoch"]))

    def owner_ids(self) -> list[str]:
        return [row[0] for row in self.rows("SELECT owner_id FROM owners ORDER BY owner_id")]

    def projects(self, owner_id: str) -> list[sqlite3.Row]:
        return self.rows("SELECT * FROM projects WHERE owner_id = ? ORDER BY project_id", (owner_id,))

    # evidence ---------------------------------------------------------------
    def evidence(self, owner_id: str, evidence_id: str) -> sqlite3.Row | None:
        return self.row("SELECT * FROM evidence WHERE +owner_id = ? AND evidence_id = ?", (owner_id, evidence_id))

    def evidence_many(self, owner_id: str, evidence_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not evidence_ids:
            return []
        marks = ",".join("?" * len(evidence_ids))
        return self.rows(
            f"SELECT * FROM evidence WHERE +owner_id = ? AND evidence_id IN ({marks})", (owner_id, *evidence_ids)
        )

    def evidence_metadata(self, owner_id: str, evidence_ids: Sequence[str]) -> list[sqlite3.Row]:
        """Citation fields only; never the evidence text."""

        if not evidence_ids:
            return []
        marks = ",".join("?" * len(evidence_ids))
        return self.rows(
            "SELECT evidence_id, source_class, speaker, occurred_at, status, content_state FROM evidence "
            f"WHERE +owner_id = ? AND evidence_id IN ({marks})",
            (owner_id, *evidence_ids),
        )

    def evidence_by_rowids(self, owner_id: str, rowids: Sequence[int]) -> list[sqlite3.Row]:
        if not rowids:
            return []
        marks = ",".join("?" * len(rowids))
        return self.rows(f"SELECT * FROM evidence WHERE +owner_id = ? AND rowid IN ({marks})", (owner_id, *rowids))

    def evidence_by_source_event(self, owner_id: str, source_event_id: str) -> sqlite3.Row | None:
        return self.row(
            "SELECT * FROM evidence WHERE owner_id = ? AND source_event_id = ?", (owner_id, source_event_id)
        )

    def evidence_for_episode(self, owner_id: str, episode_id: str, *, limit: int = 50) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM evidence WHERE owner_id = ? AND episode_id = ? ORDER BY occurred_at, rowid LIMIT ?",
            (owner_id, episode_id, limit),
        )

    def evidence_before(self, owner_id: str, episode_id: str, rowid: int, *, limit: int) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM evidence WHERE owner_id = ? AND episode_id = ? AND rowid < ? AND status = 'active' "
            "ORDER BY rowid DESC LIMIT ?",
            (owner_id, episode_id, rowid, limit),
        )

    def evidence_fts(
        self,
        owner_id: str,
        match: str,
        *,
        project_filter: tuple[str, ...] | None,
        time_range: tuple[str, str] | None = None,
        limit: int = 50,
    ) -> list[sqlite3.Row]:
        clauses = ["e.owner_id = ?", "e.status = 'active'", "e.content_state != 'erased'"]
        params: list[Any] = [owner_id]
        if project_filter is not None:
            marks = ",".join("?" * len(project_filter)) or "NULL"
            clauses.append(f"(e.project_id IS NULL OR e.project_id IN ({marks}))")
            params.extend(project_filter)
        if time_range is not None:
            clauses.append("e.occurred_at >= ? AND e.occurred_at < ?")
            params.extend(time_range)
        sql = (
            "SELECT e.rowid AS rowid, e.evidence_id AS evidence_id, bm25(evidence_fts) AS score "
            "FROM evidence_fts JOIN evidence e ON e.rowid = evidence_fts.rowid "
            f"WHERE evidence_fts MATCH ? AND {' AND '.join(clauses)} ORDER BY score LIMIT ?"
        )
        return self.rows(sql, (match, *params, limit))

    def evidence_in_range(
        self,
        owner_id: str,
        start: str,
        end: str,
        *,
        project_filter: tuple[str, ...] | None,
        limit: int = 50,
    ) -> list[sqlite3.Row]:
        clauses = ["owner_id = ?", "status = 'active'", "occurred_at >= ?", "occurred_at < ?"]
        params: list[Any] = [owner_id, start, end]
        if project_filter is not None:
            marks = ",".join("?" * len(project_filter)) or "NULL"
            clauses.append(f"(project_id IS NULL OR project_id IN ({marks}))")
            params.extend(project_filter)
        return self.rows(
            f"SELECT * FROM evidence WHERE {' AND '.join(clauses)} ORDER BY occurred_at DESC LIMIT ?", (*params, limit)
        )

    # memories -----------------------------------------------------------------
    def memory(self, owner_id: str, memory_id: str) -> sqlite3.Row | None:
        return self.row("SELECT * FROM memories WHERE +owner_id = ? AND memory_id = ?", (owner_id, memory_id))

    def memories(self, owner_id: str, memory_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not memory_ids:
            return []
        marks = ",".join("?" * len(memory_ids))
        return self.rows(f"SELECT * FROM memories WHERE +owner_id = ? AND memory_id IN ({marks})", (owner_id, *memory_ids))

    def memories_by_rowids(self, owner_id: str, rowids: Sequence[int]) -> list[sqlite3.Row]:
        if not rowids:
            return []
        marks = ",".join("?" * len(rowids))
        return self.rows(f"SELECT * FROM memories WHERE +owner_id = ? AND rowid IN ({marks})", (owner_id, *rowids))

    def memories_by_key(
        self, owner_id: str, column: str, key: str, statuses: Sequence[str] | None = None
    ) -> list[sqlite3.Row]:
        if column not in ("identity_key", "slot_key", "dimension_key"):
            raise ValueError("invalid key column")
        sql = f"SELECT * FROM memories WHERE owner_id = ? AND {column} = ?"
        params: list[Any] = [owner_id, key]
        if statuses:
            sql += f" AND status IN ({','.join('?' * len(statuses))})"
            params.extend(statuses)
        return self.rows(sql + " ORDER BY created_at", params)

    def eligible_memories(
        self,
        owner_id: str,
        eligibility: Eligibility,
        *,
        extra_sql: str = "",
        extra_params: Sequence[Any] = (),
        order: str = "m.updated_at DESC",
        limit: int = 200,
    ) -> list[sqlite3.Row]:
        where, params = eligibility.sql("m")
        sql = f"SELECT m.* FROM memories m WHERE m.owner_id = ? AND {where}"
        if extra_sql:
            sql += f" AND ({extra_sql})"
        sql += f" ORDER BY {order} LIMIT ?"
        return self.rows(sql, (owner_id, *params, *extra_params, limit))

    def document_frequencies(self, table: str, terms: Sequence[tuple[str, bool]]) -> dict[str, int]:
        """Documents containing each term (``(term, is_prefix)``), from the
        index's own vocabulary. Range lookups only: an equality lookup on
        fts5vocab scans the whole vocabulary."""

        if table not in ("memory_fts", "evidence_fts"):
            raise ValueError("invalid fts table")
        output: dict[str, int] = {}
        for term, is_prefix in terms:
            upper = term + "\uffff" if is_prefix else term
            try:
                row = self.connection.execute(
                    f"SELECT coalesce(sum(doc), 0) FROM temp.{table}_terms WHERE term >= ? AND term <= ?", (term, upper)
                ).fetchone()
            except sqlite3.Error:
                return {}
            output[term] = int(row[0] or 0)
        return output

    def memory_fts(
        self, owner_id: str, match: str, eligibility: Eligibility, *, limit: int = 100
    ) -> list[sqlite3.Row]:
        where, params = eligibility.sql("m")
        sql = (
            "SELECT m.rowid AS rowid, m.memory_id AS memory_id, bm25(memory_fts) AS score "
            "FROM memory_fts JOIN memories m ON m.rowid = memory_fts.rowid "
            f"WHERE memory_fts MATCH ? AND m.owner_id = ? AND {where} ORDER BY score LIMIT ?"
        )
        return self.rows(sql, (match, owner_id, *params, limit))

    def applicability(self, owner_id: str, memory_rowids: Sequence[int]) -> dict[int, list[tuple[str, str]]]:
        if not memory_rowids:
            return {}
        marks = ",".join("?" * len(memory_rowids))
        output: dict[int, list[tuple[str, str]]] = {}
        for row in self.rows(
            f"SELECT memory_rowid, scope_kind, scope_ref FROM memory_applicability WHERE owner_id = ? AND memory_rowid IN ({marks})",
            (owner_id, *memory_rowids),
        ):
            output.setdefault(int(row["memory_rowid"]), []).append((row["scope_kind"], row["scope_ref"]))
        return output

    def versions(self, owner_id: str, memory_id: str) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM memory_versions WHERE owner_id = ? AND memory_id = ? ORDER BY seq", (owner_id, memory_id)
        )

    def versions_open_at(self, owner_id: str, memory_id: str, moment: str) -> list[sqlite3.Row]:
        """Versions of a memory that can be effective at or after ``moment``.

        A version that is erased, retracted, ended (``valid_to``) at or before
        ``moment``, or closed at or before it can never be the effective
        version at ``moment`` and adds no future change point, so a projection
        refresh does not need to read it. This keeps a long-lived slot with a
        long history cheap to update.
        """

        return self.rows(
            "SELECT * FROM memory_versions v WHERE v.memory_id = ? AND v.ended_at > ? AND +v.owner_id = ? AND v.erased = 0 "
            "AND (v.valid_to IS NULL OR v.valid_to > ?) ORDER BY v.seq",
            (memory_id, moment, owner_id, moment),
        )

    def version_events(self, owner_id: str, version_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not version_ids:
            return []
        marks = ",".join("?" * len(version_ids))
        return self.rows(
            f"SELECT * FROM version_events WHERE +owner_id = ? AND version_id IN ({marks}) ORDER BY event_id",
            (owner_id, *version_ids),
        )

    def memory_evidence(self, owner_id: str, memory_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not memory_ids:
            return []
        marks = ",".join("?" * len(memory_ids))
        return self.rows(
            f"SELECT * FROM memory_evidence WHERE +owner_id = ? AND memory_id IN ({marks})", (owner_id, *memory_ids)
        )

    def memories_citing(self, owner_id: str, evidence_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not evidence_ids:
            return []
        marks = ",".join("?" * len(evidence_ids))
        return self.rows(
            f"SELECT DISTINCT memory_id, evidence_id FROM memory_evidence WHERE owner_id = ? AND evidence_id IN ({marks})",
            (owner_id, *evidence_ids),
        )

    # relations, entities, derivations --------------------------------------
    def relations_for(self, owner_id: str, ids: Sequence[str], relation: str | None = None) -> list[sqlite3.Row]:
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        sql = f"SELECT * FROM relations WHERE owner_id = ? AND (src_id IN ({marks}) OR dst_id IN ({marks}))"
        params: list[Any] = [owner_id, *ids, *ids]
        if relation:
            sql += " AND relation = ?"
            params.append(relation)
        return self.rows(sql, params)

    def entities_by_alias(self, owner_id: str, aliases: Sequence[str]) -> list[sqlite3.Row]:
        if not aliases:
            return []
        marks = ",".join("?" * len(aliases))
        return self.rows(
            "SELECT a.alias_norm, a.project_id AS alias_project, e.* FROM entity_aliases a "
            "JOIN entities e ON e.entity_id = a.entity_id "
            f"WHERE a.owner_id = ? AND a.alias_norm IN ({marks}) AND e.status = 'active'",
            (owner_id, *aliases),
        )

    def entity_mentions(self, owner_id: str, entity_ids: Sequence[str], *, limit: int = 200) -> list[sqlite3.Row]:
        if not entity_ids:
            return []
        marks = ",".join("?" * len(entity_ids))
        return self.rows(
            f"SELECT * FROM entity_mentions WHERE owner_id = ? AND entity_id IN ({marks}) LIMIT ?",
            (owner_id, *entity_ids, limit),
        )

    def mentions_of_items(self, owner_id: str, item_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not item_ids:
            return []
        marks = ",".join("?" * len(item_ids))
        return self.rows(
            f"SELECT * FROM entity_mentions WHERE owner_id = ? AND item_id IN ({marks})", (owner_id, *item_ids)
        )

    def dependents(self, owner_id: str, source_kind: str, source_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not source_ids:
            return []
        marks = ",".join("?" * len(source_ids))
        return self.rows(
            f"SELECT * FROM derivations WHERE owner_id = ? AND source_kind = ? AND source_id IN ({marks})",
            (owner_id, source_kind, *source_ids),
        )

    def derivation_sources(self, owner_id: str, derived_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not derived_ids:
            return []
        marks = ",".join("?" * len(derived_ids))
        return self.rows(
            f"SELECT * FROM derivations WHERE +owner_id = ? AND derived_id IN ({marks})", (owner_id, *derived_ids)
        )

    # embeddings ---------------------------------------------------------------
    def generations(self) -> list[sqlite3.Row]:
        return self.rows("SELECT * FROM embedding_generations ORDER BY created_at")

    def active_generation(self) -> sqlite3.Row | None:
        return self.row("SELECT * FROM embedding_generations WHERE status = 'active' ORDER BY activated_at DESC LIMIT 1")

    def embedding_rows(self, owner_id: str, generation_id: str, item_kind: str) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT item_rowid, vector, text_hash FROM embeddings WHERE owner_id = ? AND generation_id = ? AND item_kind = ?",
            (owner_id, generation_id, item_kind),
        )

    def embedding_count(self, generation_id: str) -> int:
        return int(self.scalar("SELECT count(*) FROM embeddings WHERE generation_id = ?", (generation_id,)) or 0)

    def index_log_since(self, owner_id: str, seq: int, *, limit: int = 10000) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM index_log WHERE owner_id = ? AND seq > ? ORDER BY seq LIMIT ?", (owner_id, seq, limit)
        )

    def index_log_head(self, owner_id: str) -> int:
        return int(self.scalar("SELECT coalesce(max(seq), 0) FROM index_log WHERE owner_id = ?", (owner_id,)) or 0)

    # jobs and captures --------------------------------------------------------
    def job(self, job_id: str) -> sqlite3.Row | None:
        return self.row("SELECT * FROM jobs WHERE job_id = ?", (job_id,))

    def jobs_for_capture(self, capture_id: str) -> list[sqlite3.Row]:
        return self.rows("SELECT * FROM jobs WHERE capture_id = ? ORDER BY created_at", (capture_id,))

    def job_counts(self, owner_id: str | None = None, *, statuses: Sequence[str] | None = None) -> dict[str, int]:
        """Jobs by status; with ``statuses`` only those are counted, which an
        index answers without visiting the (pruned but large) finished jobs."""

        where, params = [], []
        if owner_id is not None:
            where.append("owner_id = ?")
            params.append(owner_id)
        if statuses:
            where.append(f"status IN ({','.join('?' * len(statuses))})")
            params.extend(statuses)
        sql = "SELECT status, count(*) AS n FROM jobs" + (" WHERE " + " AND ".join(where) if where else "") + " GROUP BY status"
        return {row["status"]: int(row["n"]) for row in self.rows(sql, params)}

    def oldest_pending_job(self, owner_id: str | None = None) -> str | None:
        if owner_id is None:
            return self.scalar("SELECT min(created_at) FROM jobs WHERE status IN ('pending', 'leased')")
        return self.scalar(
            "SELECT min(created_at) FROM jobs WHERE owner_id = ? AND status IN ('pending', 'leased')", (owner_id,)
        )

    def capture(self, owner_id: str, capture_id: str) -> sqlite3.Row | None:
        return self.row("SELECT * FROM captures WHERE owner_id = ? AND capture_id = ?", (owner_id, capture_id))

    def idempotency(self, owner_id: str, caller_id: str, operation: str, key: str) -> sqlite3.Row | None:
        return self.row(
            "SELECT * FROM idempotency WHERE owner_id = ? AND caller_id = ? AND operation = ? AND idem_key = ?",
            (owner_id, caller_id, operation, key),
        )

    # changes, working sets, feedback ----------------------------------------
    def changes_since(self, owner_id: str, cursor: int, *, limit: int = 100) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM changes WHERE owner_id = ? AND cursor > ? ORDER BY cursor LIMIT ?", (owner_id, cursor, limit)
        )

    def change_head(self, owner_id: str) -> int:
        return int(self.scalar("SELECT coalesce(max(cursor), 0) FROM changes WHERE owner_id = ?", (owner_id,)) or 0)

    def working_set(self, owner_id: str, activity_id: str) -> sqlite3.Row | None:
        return self.row("SELECT * FROM working_sets WHERE owner_id = ? AND activity_id = ?", (owner_id, activity_id))

    def working_set_entries(self, owner_id: str, activity_id: str) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM working_set_entries WHERE owner_id = ? AND activity_id = ? ORDER BY pinned DESC, added_at",
            (owner_id, activity_id),
        )

    def feedback_for(self, owner_id: str, memory_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not memory_ids:
            return []
        marks = ",".join("?" * len(memory_ids))
        return self.rows(
            f"SELECT * FROM feedback_events WHERE owner_id = ? AND memory_id IN ({marks}) ORDER BY created_at",
            (owner_id, *memory_ids),
        )

    # episodes, attempts, lessons ---------------------------------------------
    def episode(self, owner_id: str, episode_id: str) -> sqlite3.Row | None:
        return self.row("SELECT * FROM episodes WHERE owner_id = ? AND episode_id = ?", (owner_id, episode_id))

    def episode_items(self, owner_id: str, episode_id: str) -> list[sqlite3.Row]:
        return self.rows(
            "SELECT * FROM episode_items WHERE owner_id = ? AND episode_id = ? ORDER BY seq", (owner_id, episode_id)
        )

    def open_episode(
        self, owner_id: str, *, activity_id: str | None, session_id: str | None, project_id: str | None
    ) -> sqlite3.Row | None:
        return self.row(
            "SELECT * FROM episodes WHERE owner_id = ? AND status = 'open' AND activity_id IS ? AND session_id IS ? "
            "AND project_id IS ? ORDER BY last_event_at DESC LIMIT 1",
            (owner_id, activity_id, session_id, project_id),
        )

    def attempts(self, owner_id: str, *, method_key: str | None = None, limit: int = 500) -> list[sqlite3.Row]:
        """The most recent ``limit`` attempts, in chronological order."""

        if method_key is None:
            return self.rows(
                "SELECT * FROM (SELECT * FROM attempts WHERE owner_id = ? ORDER BY created_at DESC, attempt_id DESC LIMIT ?) "
                "ORDER BY created_at, attempt_id",
                (owner_id, limit),
            )
        return self.rows(
            "SELECT * FROM (SELECT * FROM attempts WHERE owner_id = ? AND method_key = ? ORDER BY created_at DESC, attempt_id DESC LIMIT ?) "
            "ORDER BY created_at, attempt_id",
            (owner_id, method_key, limit),
        )

    def lesson(self, owner_id: str, memory_id: str) -> sqlite3.Row | None:
        return self.row("SELECT * FROM lessons WHERE +owner_id = ? AND memory_id = ?", (owner_id, memory_id))

    def lessons(self, owner_id: str, *, method_key: str | None = None) -> list[sqlite3.Row]:
        if method_key is None:
            return self.rows("SELECT * FROM lessons WHERE owner_id = ?", (owner_id,))
        return self.rows("SELECT * FROM lessons WHERE owner_id = ? AND method_key = ?", (owner_id, method_key))

    # privacy -------------------------------------------------------------------
    def erasure_request(self, owner_id: str, request_id: str) -> sqlite3.Row | None:
        return self.row("SELECT * FROM erasure_requests WHERE owner_id = ? AND request_id = ?", (owner_id, request_id))

    def pending_erasures(self) -> list[sqlite3.Row]:
        return self.rows("SELECT * FROM erasure_requests WHERE status IN ('fenced', 'purging')")

    def revoked_tokens(self, owner_id: str, tokens: Sequence[str]) -> set[str]:
        if not tokens:
            return set()
        marks = ",".join("?" * len(tokens))
        return {
            row[0]
            for row in self.rows(
                f"SELECT token FROM revocations WHERE owner_id = ? AND token IN ({marks})", (owner_id, *tokens)
            )
        }

    def all_revocations(self) -> list[sqlite3.Row]:
        return self.rows("SELECT * FROM revocations ORDER BY created_at")

    def backups(self) -> list[sqlite3.Row]:
        return self.rows("SELECT * FROM backups ORDER BY created_at")

    def admission_for(self, owner_id: str, evidence_ids: Sequence[str]) -> list[sqlite3.Row]:
        if not evidence_ids:
            return []
        marks = ",".join("?" * len(evidence_ids))
        return self.rows(
            f"SELECT * FROM admission_log WHERE owner_id = ? AND evidence_id IN ({marks}) ORDER BY id",
            (owner_id, *evidence_ids),
        )

    def usage(self, owner_id: str, item_ids: Sequence[str]) -> dict[str, sqlite3.Row]:
        if not item_ids:
            return {}
        marks = ",".join("?" * len(item_ids))
        return {
            row["item_id"]: row
            for row in self.rows(
                f"SELECT * FROM usage_counters WHERE owner_id = ? AND item_id IN ({marks})", (owner_id, *item_ids)
            )
        }


class SQLiteUnitOfWork(SQLiteReadView):
    """Write access inside one transaction on the writer thread."""

    def __init__(self, store: SQLiteMemoryStore, connection: sqlite3.Connection):
        super().__init__(store, connection)
        self.after_commit_events: list[tuple[str, dict[str, Any]]] = []
        self._revisions: dict[str, int] = {}

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        return self.connection.execute(sql, tuple(params))

    def notify_after_commit(self, event: str, payload: dict[str, Any]) -> None:
        self.after_commit_events.append((event, payload))

    def defer_checkpoint(self, mode: str) -> None:
        # Runs after COMMIT on the writer thread (see after-commit listener).
        self.after_commit_events.append(("__checkpoint__", {"mode": mode}))

    # owners ------------------------------------------------------------------
    def ensure_owner(self, owner_id: str) -> OwnerState:
        now = canonical_now()
        self.execute(
            "INSERT INTO owners(owner_id, revision, privacy_epoch, created_at, updated_at) VALUES (?, 0, 0, ?, ?) "
            "ON CONFLICT(owner_id) DO NOTHING",
            (owner_id, now, now),
        )
        return self.owner_state(owner_id)

    def bump_revision(self, owner_id: str) -> int:
        """Increment the owner's memory revision once per transaction."""

        if owner_id in self._revisions:
            return self._revisions[owner_id]
        self.ensure_owner(owner_id)
        self.execute(
            "UPDATE owners SET revision = revision + 1, updated_at = ? WHERE owner_id = ?", (canonical_now(), owner_id)
        )
        revision = int(self.scalar("SELECT revision FROM owners WHERE owner_id = ?", (owner_id,)))
        self._revisions[owner_id] = revision
        return revision

    def bump_privacy_epoch(self, owner_id: str) -> int:
        self.ensure_owner(owner_id)
        self.execute(
            "UPDATE owners SET privacy_epoch = privacy_epoch + 1, updated_at = ? WHERE owner_id = ?",
            (canonical_now(), owner_id),
        )
        return int(self.scalar("SELECT privacy_epoch FROM owners WHERE owner_id = ?", (owner_id,)))

    def upsert_project(self, owner_id: str, project_id: str, display_name: str | None) -> None:
        from ..utils import normalize_key

        self.execute(
            "INSERT INTO projects(owner_id, project_id, display_name, name_norm, first_seen_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(owner_id, project_id) DO UPDATE SET display_name = coalesce(excluded.display_name, display_name), "
            "name_norm = coalesce(excluded.name_norm, name_norm)",
            (owner_id, project_id, display_name, normalize_key(display_name) if display_name else None, canonical_now()),
        )

    # full-text ----------------------------------------------------------------
    def index_text(self, table: str, rowid: int, text: str) -> None:
        if table not in ("memory_fts", "evidence_fts"):
            raise ValueError("invalid fts table")
        self.execute(f"DELETE FROM {table} WHERE rowid = ?", (rowid,))
        self.execute(f"INSERT INTO {table}(rowid, text) VALUES (?, ?)", (rowid, text))

    def unindex_text(self, table: str, rowid: int) -> None:
        if table not in ("memory_fts", "evidence_fts"):
            raise ValueError("invalid fts table")
        self.execute(f"DELETE FROM {table} WHERE rowid = ?", (rowid,))

    # generic insert/update helpers -----------------------------------------------
    def insert(self, table: str, values: dict[str, Any]) -> int:
        _check_identifier(table)
        columns = list(values)
        for column in columns:
            _check_identifier(column)
        cursor = self.execute(
            f"INSERT INTO {table}({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
            [values[column] for column in columns],
        )
        return int(cursor.lastrowid or 0)

    def update(self, table: str, values: dict[str, Any], where: str, params: Iterable[Any]) -> int:
        _check_identifier(table)
        for column in values:
            _check_identifier(column)
        assignments = ",".join(f"{column} = ?" for column in values)
        cursor = self.execute(f"UPDATE {table} SET {assignments} WHERE {where}", [*values.values(), *params])
        return cursor.rowcount

    def add_change(
        self, owner_id: str, *, reason: str, changed_ids: Sequence[str], scope: dict[str, Any] | None = None
    ) -> int:
        state = self.owner_state(owner_id)
        cursor = self.execute(
            "INSERT INTO changes(owner_id, store_revision, privacy_epoch, reason, changed_ids_json, scope_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (owner_id, state.revision, state.privacy_epoch, reason, dumps(list(changed_ids)), dumps(scope or {}), canonical_now()),
        )
        self.notify_after_commit("change", {"owner_id": owner_id, "reason": reason})
        return int(cursor.lastrowid or 0)

    def log_index(self, owner_id: str, *, generation_id: str | None, item_kind: str, item_rowid: int, op: str) -> None:
        state = self.owner_state(owner_id)
        self.execute(
            "INSERT INTO index_log(owner_id, generation_id, item_kind, item_rowid, op, store_revision) VALUES (?, ?, ?, ?, ?, ?)",
            (owner_id, generation_id, item_kind, item_rowid, op, state.revision),
        )
        self.notify_after_commit("index", {"owner_id": owner_id})


_IDENTIFIER_CHARS = set("abcdefghijklmnopqrstuvwxyz_0123456789")


def _check_identifier(name: str) -> None:
    if not name or not set(name) <= _IDENTIFIER_CHARS:
        raise ValueError(f"invalid SQL identifier {name!r}")
