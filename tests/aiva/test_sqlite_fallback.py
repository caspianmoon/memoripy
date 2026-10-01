"""The store on an SQLite without ``contentless_delete`` or FTS5 ``secure-delete``.

Some supported interpreters link an older SQLite (CPython 3.10 on Windows
bundles one older than 3.42). The store then uses regular FTS5 tables, where
a delete leaves a tombstone and the erased terms stay in older index
segments. These tests force that configuration on any SQLite and rerun the
erasure, restore, recall, and capture suites against it.
"""

from __future__ import annotations

import dataclasses
import sqlite3
import unittest
from unittest import mock

from memoripy.repositories import sqlite as sqlite_store
from memoripy.repositories.sqlite_runtime import probe_sqlite

from . import test_capture, test_privacy, test_recall
from .helpers import StoreTestCase, event

TERM = "zqxvortexmarker"


def _old_sqlite(*args, **kwargs):
    report = probe_sqlite(*args, **kwargs)
    return dataclasses.replace(report, contentless_delete=False, fts5_secure_delete=False)


class OldSQLiteMixin:
    def setUp(self) -> None:
        patcher = mock.patch.object(sqlite_store, "probe_sqlite", _old_sqlite)
        patcher.start()
        self.addCleanup(patcher.stop)
        super().setUp()


def _segments_contain(connection: sqlite3.Connection, term: bytes) -> bool:
    return any(
        term in bytes(block)
        for table in ("memory_fts_data", "evidence_fts_data")
        for (block,) in connection.execute(f"SELECT block FROM {table}")
        if block is not None
    )


class FallbackConfigurationTests(OldSQLiteMixin, StoreTestCase):
    def test_store_records_the_fallback(self):
        with self.memory.store.reader() as view:
            self.assertEqual(view.meta("fts_variant"), "regular")
            self.assertEqual(view.meta("fts_secure_delete"), "0")

    def test_plain_fts5_delete_leaves_terms_behind(self):
        """Negative control: the premise the compaction step exists for."""

        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE VIRTUAL TABLE t USING fts5(text)")
        connection.execute("INSERT INTO t(rowid, text) VALUES (1, ?)", (f"my nickname is {TERM}",))
        connection.execute("INSERT INTO t(rowid, text) VALUES (2, 'unrelated filler')")
        connection.execute("DELETE FROM t WHERE rowid = 1")
        self.assertEqual(connection.execute("SELECT count(*) FROM t WHERE t MATCH ?", (TERM,)).fetchone()[0], 0)
        blocks = b"".join(bytes(block) for (block,) in connection.execute("SELECT block FROM t_data") if block)
        self.assertIn(TERM.encode(), blocks)
        connection.execute("INSERT INTO t(t) VALUES('optimize')")
        blocks = b"".join(bytes(block) for (block,) in connection.execute("SELECT block FROM t_data") if block)
        self.assertNotIn(TERM.encode(), blocks)
        connection.close()

    def test_erasure_removes_terms_from_index_segments(self):
        receipt = self.memory.capture(self.core, {"events": [event("m1", f"My nickname is {TERM.capitalize()}.")]})
        self.memory.capture(self.core, {"events": [event("m2", "My favorite color is teal.")]})
        self.memory.process_pending()
        connection = sqlite3.connect(str(self.memory.store.db_path))
        self.addCleanup(connection.close)
        self.assertTrue(_segments_contain(connection, TERM.encode()), "fixture must index the term first")
        evidence_id = receipt["evidence"][0]["evidence_id"]
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [evidence_id]}})
        erased = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.assertEqual(erased["status"], "complete", erased)
        self.assertIn("segment_merge_after_purge", erased["verification"]["secure_delete"])
        self.assertFalse(_segments_contain(connection, TERM.encode()))
        self.assertEqual(self.memory.recall(self.owner, {"query": "favorite color"})["items"][0]["value"], "teal")


class FallbackErasureTests(OldSQLiteMixin, test_privacy.SuppressionAndErasureTests):
    pass


class FallbackRestoreTests(OldSQLiteMixin, test_privacy.RestoreTests):
    pass


class FallbackScopeTests(OldSQLiteMixin, test_recall.ScopeTests):
    pass


class FallbackTemporalTests(OldSQLiteMixin, test_recall.TemporalTests):
    pass


class FallbackIsolationTests(OldSQLiteMixin, test_recall.IsolationTests):
    pass


class FallbackCaptureTests(OldSQLiteMixin, test_capture.CaptureReceiptTests):
    pass


if __name__ == "__main__":
    unittest.main()
