"""Validation of the SQLite library actually linked into this Python process.

The AIVA store relies on WAL, FTS5, FTS5 ``contentless_delete`` (SQLite
3.43+), and FTS5 ``secure-delete`` (SQLite 3.42+). The official WAL
documentation describes a WAL-reset corruption bug present from 3.7.0
through 3.51.2, fixed in 3.51.3, with backports in 3.44.6 and 3.50.7.

A Python version says nothing about the SQLite build it links, so the
library is probed directly. Distribution builds that carry the fix under an
older version number are accepted only through an explicit operator
attestation, which is recorded verbatim in diagnostics. This module never
downloads or replaces SQLite.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any

WAL_RESET_FIX_VERSION = (3, 51, 3)
WAL_RESET_BUG_FIRST = (3, 7, 0)
# (major, minor) series -> first patched patch-level in that series.
WAL_RESET_BACKPORTS = {(3, 44): 6, (3, 50): 7}
CONTENTLESS_DELETE_VERSION = (3, 43, 0)
FTS5_SECURE_DELETE_VERSION = (3, 42, 0)


class SQLiteRuntimeError(RuntimeError):
    """The linked SQLite does not meet the configured policy."""

    code = "store_unavailable"

    def __init__(self, message: str, report: SQLiteRuntimeReport | None = None):
        super().__init__(message)
        self.report = report


@dataclass
class SQLiteRuntimeReport:
    version: str
    version_info: tuple[int, int, int]
    source_id: str
    compile_options: list[str]
    fts5: bool
    contentless_delete: bool
    fts5_secure_delete: bool
    wal_reset_fix: str
    wal_reset_detail: str
    attestation: dict[str, Any] | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def fts_variant(self) -> str | None:
        if not self.fts5:
            return None
        return "contentless_delete" if self.contentless_delete else "regular"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "source_id": self.source_id,
            "fts5": self.fts5,
            "contentless_delete": self.contentless_delete,
            "fts5_secure_delete": self.fts5_secure_delete,
            "fts_variant": self.fts_variant,
            "wal_reset_fix": self.wal_reset_fix,
            "wal_reset_detail": self.wal_reset_detail,
            "attestation": dict(self.attestation) if self.attestation else None,
            "compile_options": list(self.compile_options),
            "problems": list(self.problems),
            "python_sqlite3_module": sqlite3.__name__,
        }


def _version_tuple(text: str) -> tuple[int, int, int]:
    parts = [int(part) for part in text.split(".")[:3]]
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def classify_wal_reset_fix(version: tuple[int, int, int], attestation: dict[str, Any] | None = None) -> tuple[str, str]:
    if version >= WAL_RESET_FIX_VERSION:
        return "fixed", f"SQLite {'.'.join(map(str, version))} >= 3.51.3"
    if version < WAL_RESET_BUG_FIRST:
        return "not_applicable", "SQLite predates WAL"
    series = version[:2]
    if series in WAL_RESET_BACKPORTS and version[2] >= WAL_RESET_BACKPORTS[series]:
        return "backport", f"SQLite {'.'.join(map(str, version))} carries the upstream backport"
    if attestation and attestation.get("includes_wal_reset_fix") is True:
        package = attestation.get("package") or attestation.get("distribution") or "distribution build"
        reference = attestation.get("reference") or "no reference given"
        return "attested", f"operator attests that {package} includes the WAL-reset fix ({reference})"
    return "unverified", (
        f"SQLite {'.'.join(map(str, version))} is in the affected range 3.7.0-3.51.2 and no backport or attestation "
        "was found"
    )


def probe_sqlite(attestation: dict[str, Any] | None = None) -> SQLiteRuntimeReport:
    connection = sqlite3.connect(":memory:")
    try:
        version = connection.execute("select sqlite_version()").fetchone()[0]
        source_id = connection.execute("select sqlite_source_id()").fetchone()[0]
        options = [row[0] for row in connection.execute("pragma compile_options")]
        fts5 = _probe(connection, "create virtual table temp.probe_fts5 using fts5(x)")
        contentless = fts5 and _probe(
            connection, "create virtual table temp.probe_cd using fts5(x, content='', contentless_delete=1)"
        )
        secure = fts5 and _probe(connection, "insert into temp.probe_fts5(probe_fts5, rank) values('secure-delete', 1)")
    finally:
        connection.close()
    version_info = _version_tuple(version)
    status, detail = classify_wal_reset_fix(version_info, attestation)
    report = SQLiteRuntimeReport(
        version=version,
        version_info=version_info,
        source_id=source_id,
        compile_options=options,
        fts5=fts5,
        contentless_delete=contentless,
        fts5_secure_delete=secure,
        wal_reset_fix=status,
        wal_reset_detail=detail,
        attestation=dict(attestation) if attestation else None,
    )
    if not fts5:
        report.problems.append("fts5_unavailable")
    if not contentless:
        report.problems.append("fts5_contentless_delete_unavailable")
    if not secure:
        report.problems.append("fts5_secure_delete_unavailable")
    if status == "unverified":
        report.problems.append("wal_reset_fix_unverified")
    return report


def enforce_policy(report: SQLiteRuntimeReport, policy: str) -> None:
    """``strict`` refuses any problem; ``permissive`` refuses only missing FTS5."""

    if policy not in ("strict", "permissive"):
        raise ValueError("sqlite policy must be 'strict' or 'permissive'")
    if not report.fts5:
        raise SQLiteRuntimeError("SQLite was built without FTS5; the AIVA store requires it", report)
    if policy == "strict" and report.problems:
        raise SQLiteRuntimeError(
            "SQLite runtime does not meet the strict AIVA policy: " + ", ".join(report.problems),
            report,
        )


def _probe(connection: sqlite3.Connection, statement: str) -> bool:
    try:
        connection.execute(statement)
        return True
    except sqlite3.Error:
        return False
