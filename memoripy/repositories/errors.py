from __future__ import annotations


class StoreError(RuntimeError):
    """Base class for storage failures. ``code`` maps to an IPC error code."""

    code = "store_unavailable"
    retryable = False


class StoreUnavailableError(StoreError):
    """The store cannot serve requests (missing files, bad runtime, closed)."""

    code = "store_unavailable"


class StoreCorruptedError(StoreUnavailableError):
    """Integrity checks failed. The store is never replaced with an empty one."""

    code = "store_unavailable"


class StorageFullError(StoreError):
    """The filesystem or configured page limit is full; reads keep working."""

    code = "storage_full"
    retryable = True


class DeadlineExceeded(StoreError):
    """A write was not started before its deadline and was not executed."""

    code = "deadline_exceeded"
    retryable = True


class CancelledError(StoreError):
    code = "cancelled"
