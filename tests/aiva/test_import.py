from __future__ import annotations

import unittest

from memoripy import MemoryClient
from memoripy.aiva.contracts import InvalidRequestError, PermissionDeniedError

from .helpers import StoreTestCase, admin_authority, event


def legacy_snapshot() -> dict:
    client = MemoryClient()
    client.capture(messages=[{"role": "user", "content": "My name is Leyla. I live in Istanbul."}], user_id="u1")
    client.capture(messages=[{"role": "user", "content": "Never overwrite original files."}], user_id="u1")
    client.capture(messages=[{"role": "user", "content": "My name is Bob."}], user_id="u2")
    return client.export()


def pre_modality_snapshot() -> dict:
    """Simulate a schema-4 store written before modality preservation."""

    snapshot = legacy_snapshot()
    for record in snapshot["memories"].values():
        if record["kind"] == "constraint":
            record["value"] = "overwrite original files"
            record["summary"] = "Constraint: overwrite original files"
            record["metadata"].pop("proposition", None)
            record["metadata"].pop("modality", None)
    return snapshot


class ImportTests(StoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.admin = admin_authority()

    def test_preview_requires_choosing_a_user_and_reports_skips(self):
        snapshot = legacy_snapshot()
        with self.assertRaises(InvalidRequestError):
            self.memory.import_preview(self.admin, snapshot)
        preview = self.memory.import_preview(self.admin, snapshot, legacy_user_id="u1")
        self.assertEqual(preview["users_in_snapshot"], ["u1", "u2"])
        self.assertEqual(preview["skipped"]["other_user"], 2)
        self.assertEqual(preview["would_import"]["memories"], 3)

    def test_commit_preserves_sources_and_modality(self):
        snapshot = legacy_snapshot()
        preview = self.memory.import_preview(self.admin, snapshot, legacy_user_id="u1")
        result = self.memory.import_commit(self.admin, snapshot, preview["digest"], legacy_user_id="u1")
        self.assertEqual(result["imported"], 3)
        pack = self.memory.build_context(self.core, {"focus": "files", "max_tokens": 1000})
        self.assertEqual([item["modality"] for item in pack["required"]], ["must_not"])
        explained = self.memory.explain(self.owner, pack["required"][0]["memory_id"])
        self.assertEqual(explained["sources"][0]["source_class"], "imported")
        self.assertEqual(self.recall("What is Bob's name?")["outcome"], "insufficient_evidence")

    def test_lost_modality_is_reinterpreted_from_original_evidence(self):
        snapshot = pre_modality_snapshot()
        preview = self.memory.import_preview(self.admin, snapshot, legacy_user_id="u1")
        self.assertEqual(preview["ambiguous"], [])
        self.memory.import_commit(self.admin, snapshot, preview["digest"], legacy_user_id="u1")
        pack = self.memory.build_context(self.core, {"focus": "files", "max_tokens": 1000})
        self.assertEqual([item["modality"] for item in pack["required"]], ["must_not"])

    def test_unrecoverable_modality_is_marked_unresolved_not_guessed(self):
        snapshot = pre_modality_snapshot()
        for evidence in snapshot["evidence"].values():
            if "overwrite" in evidence["text"]:
                evidence["text"] = "Something about overwrite original files."
        preview = self.memory.import_preview(self.admin, snapshot, legacy_user_id="u1")
        self.assertEqual(preview["ambiguous"][0]["reason"], "modality_lost_and_original_evidence_does_not_settle_it")
        self.memory.import_commit(self.admin, snapshot, preview["digest"], legacy_user_id="u1")
        pack = self.memory.build_context(self.core, {"focus": "overwrite original files", "max_tokens": 2000})
        self.assertEqual(pack["required"], [])
        hypotheses = pack["uncertain"]["hypotheses"]
        self.assertEqual(len(hypotheses), 1)
        self.assertEqual(hypotheses[0]["interpretation"], "unresolved")

    def test_digest_binding_and_capability(self):
        snapshot = legacy_snapshot()
        preview = self.memory.import_preview(self.admin, snapshot, legacy_user_id="u1")
        with self.assertRaises(PermissionDeniedError):
            self.memory.import_commit(self.admin, snapshot, "0" * 64, legacy_user_id="u1")
        with self.assertRaises(PermissionError):
            self.memory.import_preview(self.core, snapshot, legacy_user_id="u1")
        del preview

    def test_failed_import_rolls_back_completely(self):
        snapshot = legacy_snapshot()
        preview = self.memory.import_preview(self.admin, snapshot, legacy_user_id="u1")
        from memoripy.aiva import memories

        original = memories.MemoryWriter.apply
        calls = {"count": 0}

        def failing(self_, item):
            calls["count"] += 1
            if calls["count"] == 2:
                raise RuntimeError("simulated failure mid-import")
            return original(self_, item)

        memories.MemoryWriter.apply = failing
        try:
            with self.assertRaises(RuntimeError):
                self.memory.import_commit(self.admin, snapshot, preview["digest"], legacy_user_id="u1")
        finally:
            memories.MemoryWriter.apply = original
        with self.memory.store.reader() as view:
            self.assertEqual(view.scalar("SELECT count(*) FROM memories"), 0)
            self.assertEqual(view.scalar("SELECT count(*) FROM evidence"), 0)

    def test_erased_content_is_not_reimported(self):
        snapshot = legacy_snapshot()
        preview = self.memory.import_preview(self.admin, snapshot, legacy_user_id="u1")
        self.memory.import_commit(self.admin, snapshot, preview["digest"], legacy_user_id="u1")
        with self.memory.store.reader() as view:
            evidence_ids = [row["evidence_id"] for row in view.rows("SELECT evidence_id FROM evidence WHERE content LIKE '%Istanbul%'")]
        erase = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": evidence_ids}})
        self.memory.erase_commit(self.owner, erase["request_id"], erase["digest"])
        again = self.memory.import_preview(self.admin, snapshot, legacy_user_id="u1")
        result = self.memory.import_commit(self.admin, snapshot, again["digest"], legacy_user_id="u1")
        self.assertGreaterEqual(result["revoked_skipped"], 1)
        self.assertEqual(self.recall("Where do I live?")["outcome"], "insufficient_evidence")

    def test_fresh_store_needs_no_import(self):
        self.capture(event("m1", "I live in Istanbul."))
        self.assertEqual(self.recall("Where do I live?")["outcome"], "ok")


if __name__ == "__main__":
    unittest.main()
