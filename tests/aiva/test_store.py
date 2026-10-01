from __future__ import annotations

import os
import stat
import threading
import time
import unittest

from memoripy.aiva.contracts import StorageFullError, StoreUnavailableError
from memoripy.repositories.errors import DeadlineExceeded
from memoripy.repositories.sqlite import SQLiteMemoryStore, SQLiteStoreConfig
from memoripy.repositories.sqlite_runtime import (
    SQLiteRuntimeError,
    classify_wal_reset_fix,
    enforce_policy,
    probe_sqlite,
)

from .helpers import StoreTestCase, event


class RuntimeValidationTests(unittest.TestCase):
    def test_wal_reset_fix_classification(self):
        self.assertEqual(classify_wal_reset_fix((3, 53, 0))[0], "fixed")
        self.assertEqual(classify_wal_reset_fix((3, 51, 3))[0], "fixed")
        self.assertEqual(classify_wal_reset_fix((3, 51, 2))[0], "unverified")
        self.assertEqual(classify_wal_reset_fix((3, 50, 7))[0], "backport")
        self.assertEqual(classify_wal_reset_fix((3, 50, 6))[0], "unverified")
        self.assertEqual(classify_wal_reset_fix((3, 44, 6))[0], "backport")
        self.assertEqual(classify_wal_reset_fix((3, 45, 1))[0], "unverified")
        attested = classify_wal_reset_fix((3, 46, 1), {"includes_wal_reset_fix": True, "package": "libsqlite3-0 3.46.1-4+deb13u1", "reference": "DSA-test"})
        self.assertEqual(attested[0], "attested")
        self.assertIn("libsqlite3-0", attested[1])

    def test_probe_reports_actual_runtime(self):
        report = probe_sqlite()
        self.assertTrue(report.fts5)
        self.assertEqual(report.to_dict()["version"], report.version)
        self.assertTrue(report.source_id)

    def test_strict_policy_refuses_unverified_runtime(self):
        report = probe_sqlite()
        report.problems.append("wal_reset_fix_unverified")
        with self.assertRaises(SQLiteRuntimeError):
            enforce_policy(report, "strict")
        enforce_policy(report, "permissive")


class VectorRankingTests(unittest.TestCase):
    def partition(self, use_numpy: bool):
        from memoripy.aiva.vectors import ExactVectorPartition, numpy_available

        if use_numpy and not numpy_available():
            self.skipTest("numpy is not installed")
        partition = ExactVectorPartition(3, use_numpy=use_numpy)
        for rowid in range(1, 701):
            partition.upsert(rowid, [1.0, 0.01 * (rowid % 7), 0.0])  # many strong matches
        partition.upsert(9001, [0.6, 0.0, 0.8])  # a weaker match
        partition.upsert(9002, [0.0, 0.0, 1.0])  # below the floor
        partition.remove(5)
        return partition

    def test_numpy_and_python_rank_identically_and_apply_the_floor(self):
        rankings = []
        for use_numpy in (True, False):
            rowids, scores = self.partition(use_numpy).ranked([1.0, 0.0, 0.0], floor=0.5)
            rankings.append(([int(r) for r in rowids], [round(float(x), 5) for x in scores]))
        self.assertEqual(rankings[0][0][:50], rankings[1][0][:50])
        self.assertNotIn(5, rankings[0][0])
        self.assertNotIn(9002, rankings[0][0])
        self.assertEqual(rankings[0][1], sorted(rankings[0][1], reverse=True))

    def test_bulk_load_matches_per_vector_upserts(self):
        from memoripy.aiva.vectors import ExactVectorPartition
        from memoripy.repositories.sqlite import pack_vector

        rows = [(rowid, pack_vector([0.1 * rowid, 1.0 - 0.05 * rowid, 0.5])) for rowid in range(1, 40)]
        rows.append((7, pack_vector([0.0, 0.0, 1.0])))  # a later row for the same item wins
        rows.append((99, b"short"))  # wrong size: skipped
        for use_numpy in (True, False):
            bulk = ExactVectorPartition(3, use_numpy=use_numpy)
            bulk.load_packed(rows)
            single = ExactVectorPartition(3, use_numpy=use_numpy)
            for rowid, blob in rows[:-1]:
                from memoripy.repositories.sqlite import unpack_vector

                single.upsert(rowid, unpack_vector(blob))
            self.assertEqual(len(bulk), 39)
            query = [0.3, 0.6, 0.7]
            self.assertEqual([r for r, _ in bulk.search(query, allowed=None, k=10)], [r for r, _ in single.search(query, allowed=None, k=10)])

    def test_eligible_walk_passes_more_ineligible_items_than_one_chunk(self):
        from memoripy.aiva.vectors import VectorCache, numpy_available

        cache = VectorCache()
        partition = self.partition(numpy_available())
        cache._sync = lambda view, key, dimensions: partition  # the walk, not the sync, is under test
        checked = []

        def eligible(rowids):
            checked.append(len(rowids))
            return {rowid: f"id{rowid}" for rowid in rowids if rowid >= 9000}

        found = cache.search_eligible(None, owner_id="o", generation_id="g", dimensions=3, item_kind="memory",
                                      query=[1.0, 0.0, 0.0], k=5, floor=0.5, eligible=eligible, chunk=256)
        self.assertEqual([rowid for rowid, _, _ in found], [9001])
        self.assertGreater(len(checked), 1, "the walk must continue past the first chunk")


class StoreBehaviourTests(StoreTestCase):
    def test_wal_full_sync_and_private_files(self):
        diagnostics = self.memory.store.diagnostics()
        self.assertEqual(diagnostics["pragmas"]["journal_mode"], "wal")
        self.assertEqual(diagnostics["synchronous"], "FULL")
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o700)
        for name in ("memory.sqlite3", "secret.key", "store.json"):
            self.assertEqual(stat.S_IMODE(os.stat(os.path.join(self.path, name)).st_mode), 0o600, name)

    def test_restart_preserves_state_and_revision(self):
        receipt = self.capture(event("m1", "I live in Istanbul."))
        revision = self.memory.recall(self.core, {"query": "where do I live"})["revision"]
        self.reopen()
        result = self.recall("Where do I live?")
        self.assertEqual(result["revision"], revision)
        self.assertEqual([item["value"] for item in result["items"] if item["type"] == "memory"], ["Istanbul"])
        status = self.memory.capture_status(self.core, receipt["capture_id"])
        self.assertEqual(status["memory_state"], "materialized")

    def test_a26_corrupted_database_is_never_replaced_with_an_empty_store(self):
        self.capture(event("m1", "I live in Istanbul."))
        self.memory.close()
        db = os.path.join(self.path, "memory.sqlite3")
        size = os.path.getsize(db)
        with open(db, "r+b") as handle:
            handle.write(b"\x00" * 4096)
        with self.assertRaises(StoreUnavailableError):
            self.memory = self.open()
        self.assertEqual(os.path.getsize(db), size)
        with open(db, "rb") as handle:
            self.assertEqual(handle.read(16), b"\x00" * 16)
        self.memory = _Closed()

    def test_a26_missing_database_with_manifest_refuses_to_start_empty(self):
        self.memory.close()
        os.unlink(os.path.join(self.path, "memory.sqlite3"))
        with self.assertRaises(StoreUnavailableError) as caught:
            self.memory = self.open()
        self.assertIn("refusing to start an empty replacement", str(caught.exception))
        self.assertFalse(os.path.exists(os.path.join(self.path, "memory.sqlite3")))
        self.memory = _Closed()

    def test_a26_disk_full_is_visible_and_reads_keep_working(self):
        self.capture(event("m1", "I live in Istanbul."))
        self.memory.close()
        with SQLiteMemoryStore.open(self.path, SQLiteStoreConfig(sqlite_policy="permissive")) as store:
            with store.reader() as view:
                pages = view.scalar("PRAGMA page_count")
        self.memory = self.open(store={"max_page_count": int(pages) + 2})
        big = "Leyla is my accountant. " + ("lorem ipsum dolor sit amet " * 2000)
        with self.assertRaises(StorageFullError):
            for index in range(20):
                self.memory.capture(self.core, {"events": [event(f"big{index}", big[:19000])]})
        self.assertEqual(self.memory.health()["degraded"].get("storage"), "full")
        result = self.recall("Where do I live?")
        self.assertEqual(result["outcome"], "ok")
        self.reopen()
        self.assertNotIn("storage", self.memory.health()["degraded"])

    def test_single_update_touches_bounded_rows(self):
        for index in range(40):
            self.capture(event(f"m{index}", f"My favorite color number {index} is shade{index}."), process=False)
        self.memory.process_pending()
        stats = self.memory.store.stats
        before_rows = stats.rows_changed
        memory_id = self.memories("favorite color number 7")[0]["memory_id"]
        self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "My favorite color number 7 is teal"})
        rows = stats.rows_changed - before_rows
        self.assertLess(rows, 40, "a single correction must not rewrite unrelated memories")
        self.assertEqual(stats.last_label, "correct")

    def test_concurrent_readers_during_writes(self):
        errors: list[BaseException] = []
        revisions: dict[int, list[int]] = {}
        stop = threading.Event()

        def reader(index: int) -> None:
            seen = revisions.setdefault(index, [])
            try:
                while not stop.is_set():
                    seen.append(self.recall("favorite color")["revision"])
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=reader, args=(index,)) for index in range(4)]
        for thread in threads:
            thread.start()
        for index in range(25):
            self.capture(event(f"w{index}", f"My favorite color number {index} is shade{index}."))
        stop.set()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(errors, [])
        for seen in revisions.values():
            self.assertEqual(seen, sorted(seen), "each reader must observe monotonic revisions")

    def test_write_deadline_drops_unstarted_work(self):
        store = self.memory.store
        gate = threading.Event()
        started = threading.Event()

        def slow(unit):
            started.set()
            gate.wait(timeout=5)
            return "slow"

        results: list[str] = []
        thread = threading.Thread(target=lambda: results.append(store.write(slow, label="slow")))
        thread.start()
        started.wait(timeout=5)
        executed = []
        with self.assertRaises(DeadlineExceeded):
            store.write(lambda unit: executed.append(1), label="late", deadline=time.monotonic() + 0.05)
        gate.set()
        thread.join(timeout=10)
        time.sleep(0.1)
        self.assertEqual(executed, [])
        self.assertEqual(results, ["slow"])

    def test_online_backup_is_consistent(self):
        self.capture(event("m1", "I live in Istanbul."))
        info = self.memory.create_backup(_admin())
        path = os.path.join(self.path, "backups", info["file_name"])
        self.assertTrue(os.path.exists(path))
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        import sqlite3

        connection = sqlite3.connect(path)
        try:
            self.assertEqual(connection.execute("PRAGMA quick_check").fetchone()[0], "ok")
            self.assertEqual(connection.execute("SELECT count(*) FROM evidence").fetchone()[0], 1)
        finally:
            connection.close()

    def test_health_reports_sqlite_provenance(self):
        health = self.memory.health()
        self.assertIn(health["sqlite"]["wal_reset_fix"], ("fixed", "backport", "attested", "unverified"))
        self.assertTrue(health["sqlite"]["source_id"])
        self.assertEqual(health["store"]["schema_version"], 5)


class _Closed:
    def close(self) -> None:
        return None


def _admin():
    from .helpers import admin_authority

    return admin_authority()


if __name__ == "__main__":
    unittest.main()


class JobRetentionTests(StoreTestCase):
    def test_maintenance_prunes_only_old_finished_jobs(self):
        from .helpers import event

        self.capture(event("m1", "I prefer tea."))
        self.capture(event("m2", "I prefer coffee."))
        with self.memory.store.reader() as view:
            done = [row["job_id"] for row in view.rows("SELECT job_id FROM jobs WHERE status = 'done' ORDER BY created_at")]
        self.assertGreaterEqual(len(done), 2)
        old = done[:1]
        self.memory.store_write(
            lambda uow: uow.execute("UPDATE jobs SET updated_at = '2020-01-01T00:00:00.000000Z' WHERE job_id = ?", (old[0],)),
            label="test.age",
        )
        result = self.memory.maintenance()
        self.assertEqual(result["jobs_pruned"], 1)
        with self.memory.store.reader() as view:
            remaining = {row["job_id"] for row in view.rows("SELECT job_id FROM jobs")}
        self.assertNotIn(old[0], remaining)
        self.assertTrue(set(done[1:]) <= remaining)


class OpenIntegrityCheckTests(StoreTestCase):
    def opened_with_check(self, **store) -> bool:
        from unittest import mock

        calls = []
        original = SQLiteMemoryStore.integrity_check

        def record(store_self, *args, **kwargs):
            calls.append(1)
            return original(store_self, *args, **kwargs)

        with mock.patch.object(SQLiteMemoryStore, "integrity_check", record):
            self.memory = self.open(store=store) if store else self.open()
        return bool(calls)

    def test_check_is_skipped_only_after_a_verified_clean_close(self):
        from .helpers import event

        self.capture(event("m1", "I prefer tea."))
        self.memory.close()
        self.assertFalse(self.opened_with_check(), "clean close, untouched files")
        self.memory.close()
        db = os.path.join(self.path, "memory.sqlite3")
        stat_before = os.stat(db)
        os.utime(db, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 1_000_000))
        self.assertTrue(self.opened_with_check(), "file changed after the clean close")
        self.memory.close()
        os.unlink(os.path.join(self.path, "clean-shutdown.json"))
        self.assertTrue(self.opened_with_check(), "no marker: as after a crash")
        self.memory.close()
        self.assertTrue(self.opened_with_check(quick_check_always=True), "configured to always check")
