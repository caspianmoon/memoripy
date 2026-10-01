"""Query-oriented storage for the AIVA profile.

``memoripy.repository`` (singular) keeps the legacy snapshot repositories
used by :class:`memoripy.MemoryClient`. This package holds the incremental
SQLite store used by :mod:`memoripy.aiva`.
"""

from .errors import (
    DeadlineExceeded,
    StorageFullError,
    StoreCorruptedError,
    StoreError,
    StoreUnavailableError,
)
from .sqlite_runtime import SQLiteRuntimeError, SQLiteRuntimeReport, probe_sqlite

__all__ = [
    "DeadlineExceeded",
    "SQLiteRuntimeError",
    "SQLiteRuntimeReport",
    "StorageFullError",
    "StoreCorruptedError",
    "StoreError",
    "StoreUnavailableError",
    "probe_sqlite",
]
