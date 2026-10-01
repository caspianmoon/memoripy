from __future__ import annotations

import glob
import json
import os
import sqlite3
import unittest
from unittest import mock

from memoripy.aiva import CallerAuthority
from memoripy.aiva import privacy as privacy_module
from memoripy.aiva.contracts import (
    InvalidRequestError,
    NotFoundError,
    PermissionDeniedError,
    StoreUnavailableError,
)
from memoripy.aiva.privacy import restore_backup

from .helpers import StoreTestCase, admin_authority, event, ts

CANARY = "CanaryZebra7431Quokka"


def files_containing(directory: str, needle: str) -> list[str]:
    """Files holding ``needle`` as written or case-folded (the form full-text
    indexes store)."""

    forms = {needle.encode(), needle.casefold().encode()}
    hits = []
    for path in glob.glob(os.path.join(directory, "**", "*"), recursive=True):
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                data = handle.read()
            if any(form in data for form in forms):
                hits.append(os.path.relpath(path, directory))
    return hits


class InspectionTests(StoreTestCase):
    def test_explain_distinguishes_claim_and_shows_sources(self):
        self.capture(event("m1", "I live in Istanbul."))
        memory_id = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"][0]["memory_id"]
        explained = self.memory.explain(self.owner, memory_id)
        self.assertEqual(explained["nature"]["epistemic"], "claim")
        self.assertEqual(explained["sources"][0]["quote"], "I live in Istanbul")
        self.assertEqual(explained["sources"][0]["claim_type"], "source_claim")
        self.assertEqual(explained["admission"][0]["decision"], "active")

    def test_inspection_requires_capability(self):
        self.capture(event("m1", "I live in Istanbul."))
        memory_id = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"][0]["memory_id"]
        reader = CallerAuthority(principal_id="r", owner_id=self.core.owner_id, capabilities=frozenset({"memory.read"}))
        with self.assertRaises(PermissionError):
            self.memory.explain(reader, memory_id)

    def test_correction_returns_dependency_summary_and_keeps_unrelated_evidence(self):
        self.capture(event("m1", "I live in Istanbul. I prefer tea."))
        memory_id = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"][0]["memory_id"]
        result = self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "I live in Izmir", "reason": "moved"})
        self.assertEqual(result["affected"]["unrelated_evidence_erased"], 0)
        self.assertEqual(result["memory"]["epistemic"], "confirmed")
        explained = self.memory.explain(self.owner, memory_id)
        roles = sorted(source["source_class"] for source in explained["sources"])
        self.assertEqual(roles, ["owner_correction", "owner_message"])
        self.assertTrue([item for item in self.memories("tea") if item["kind"] == "preference"])

    def test_applicability_can_be_narrowed_with_history(self):
        self.capture(event("m1", "I prefer detailed commit messages."))
        memory_id = [item for item in self.memories("commit messages") if item["kind"] == "preference"][0]["memory_id"]
        self.memory.update_applicability(self.owner, {"memory_id": memory_id, "scope": "project", "project_ids": ["borealis"]})
        self.assertEqual([item for item in self.memories("commit messages", project_id="alpha") if item["kind"] == "preference"], [])
        self.assertTrue([item for item in self.memories("commit messages", project_id="borealis") if item["kind"] == "preference"])
        actions = [version["action"] for version in self.memory.history(self.owner, memory_id)["versions"]]
        self.assertEqual(actions, ["assert", "narrow"])


class SuppressionAndErasureTests(StoreTestCase):
    def test_a30_suppress_is_not_erase(self):
        self.capture(event("m1", f"My nickname is {CANARY}."))
        memory_id = [item for item in self.memories("nickname") if CANARY in item["statement"]][0]["memory_id"]
        receipt = self.memory.suppress(self.owner, {"memory_ids": [memory_id]})
        self.assertEqual(receipt["operation"], "suppress")
        self.assertIn("not erasure", receipt["note"])
        self.assertEqual([item for item in self.memories("nickname") if item.get("memory_id") == memory_id], [])
        self.assertEqual(self.memory.inspect(self.owner, memory_id)["memory"]["status"], "suppressed")
        self.memory.store.checkpoint("TRUNCATE")
        self.assertTrue(files_containing(self.path, CANARY), "suppression keeps content by design")
        self.memory.suppress(self.owner, {"memory_ids": [memory_id], "restore": True})
        self.assertTrue([item for item in self.memories("nickname") if item.get("memory_id") == memory_id])

    def test_erased_index_terms_leave_the_file(self):
        receipt = self.capture(event("m1", f"My nickname is {CANARY}."))
        self.capture(event("m2", "I prefer tea. Never overwrite the original scans."))
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [receipt["evidence"][0]["evidence_id"]]}})
        result = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.assertEqual(result["status"], "complete", result["verification"])
        self.assertEqual(result["verification"]["term_residue"], [])
        self.assertGreaterEqual(result["verification"]["index_terms_checked"], 1)
        self.assertNotIn(CANARY.casefold().encode(), open(os.path.join(self.path, "memory.sqlite3"), "rb").read())
        self.assertTrue([item for item in self.memories("tea") if item["kind"] == "preference"])

    def test_receipt_reports_index_term_residue(self):
        """Negative control: an FTS5 delete (even with secure-delete) can
        leave erased term bytes in index pages; without the segment merge the
        receipt must say the erasure is incomplete instead of claiming it."""

        receipt = self.capture(event("m1", f"My nickname is {CANARY}."))
        self.capture(event("m2", "I prefer tea. Never overwrite the original scans."))
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [receipt["evidence"][0]["evidence_id"]]}})
        with mock.patch.object(privacy_module, "compact_fulltext", lambda execute: None):
            result = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        if not result["verification"]["term_residue"]:
            self.skipTest("this SQLite build removed the term bytes without a segment merge")
        self.assertEqual(result["status"], "incomplete")

    def test_erasure_removes_canary_from_every_file_and_surface(self):
        receipt = self.capture(event("m1", f"My nickname is {CANARY}. I prefer tea."), origin={"session_id": "s1"})
        memory_id = [item for item in self.memories("nickname") if CANARY in item["statement"]][0]["memory_id"]
        self.memory.update_working_set(self.core, {"activity_id": "a1", "add": [{"memory_id": memory_id}]})
        backup = self.memory.create_backup(admin_authority())
        managed_export = self.memory.export(self.owner, managed=True)
        self.assertIn(CANARY, json.dumps(managed_export))
        evidence_id = receipt["evidence"][0]["evidence_id"]
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [evidence_id]}})
        self.assertEqual(preview["counts"]["evidence"], 1)
        self.assertEqual(preview["counts"]["managed_backups"], 2)
        result = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.assertEqual(result["status"], "complete", result)
        self.assertEqual(result["verification"]["file_residue"], [])
        self.assertEqual(result["steps"]["wal_checkpoint"], "truncated")
        actions = {item["backup_id"]: item["action"] for item in result["steps"]["managed_backups"]}
        self.assertEqual(actions[backup["backup_id"]], "rewritten")
        self.assertEqual(actions[managed_export["managed_export_id"]], "deleted")
        self.assertEqual(files_containing(self.path, CANARY), [])
        self.assertEqual(self.recall(CANARY)["outcome"], "insufficient_evidence")
        self.assertEqual(self.memory.inspect(self.owner, memory_id)["status"], "erased")
        self.assertNotIn(CANARY, json.dumps(self.memory.export(self.owner)))
        self.assertEqual(self.memory.get_working_set(self.core, "a1")["entries"], [])
        self.assertNotIn(CANARY, json.dumps(self.memory.read_changes(self.core, 0)))
        self.assertNotIn(CANARY, json.dumps(self.memory.erase_status(self.owner, preview["request_id"])))
        replay = self.capture(event("m1", f"My nickname is {CANARY}. I prefer tea."))
        self.assertEqual(replay["evidence"][0]["reason"], "revoked_source")

    def test_a28_erase_source_with_derived_lesson_and_pending_index_job(self):
        renderer = CallerAuthority.tool_adapter(self.core.owner_id, principal_id="aiva.adapter.render", attestor_id="render-service")
        for index, status in enumerate(("success", "success")):
            self.capture(
                event(f"r{index}", f"render t{index} {status} {CANARY}", source_class="application_observation",
                      attested={"render.status": status}, outcome={"method": "two-pass render", "status": status, "task_ref": f"t{index}",
                                                                   "situation": {"artifact": "video"}}, occurred_at=ts(index + 1)),
                authority=renderer,
                origin={"project_id": "trailer"},
            )
        with self.memory.store.reader() as view:
            lesson_id = view.scalar("SELECT memory_id FROM lessons")
            evidence_ids = [row["evidence_id"] for row in view.rows("SELECT evidence_id FROM evidence ORDER BY rowid")]
        self.capture(event("late", f"{CANARY} follow-up note", source_class="tool_output"), authority=renderer, process=False)
        with self.memory.store.reader() as view:
            pending_job = view.scalar("SELECT job_id FROM jobs WHERE status = 'pending' AND kind = 'extract'")
            late_evidence = view.evidence_by_source_event(self.core.owner_id, "late")["evidence_id"]
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [*evidence_ids, late_evidence]}})
        self.assertIn(lesson_id, preview["targets"]["derived_erased"])
        result = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.assertGreaterEqual(result["steps"]["jobs_cancelled"], 1)
        with self.memory.store.reader() as view:
            job = view.job(pending_job)
            self.assertEqual(job["status"], "cancelled")
            self.assertEqual(json.loads(job["input_json"]), {"scrubbed": True})
            self.assertIsNone(view.scalar("SELECT memory_id FROM lessons"))
            self.assertEqual(view.scalar("SELECT count(*) FROM attempts"), 0)
        self.memory.process_pending()
        self.assertEqual(self.memory.inspect(self.owner, lesson_id)["status"], "erased")
        self.assertEqual(files_containing(self.path, CANARY), [])

    def test_stale_job_cannot_resurrect_erased_evidence(self):
        receipt = self.capture(event("m1", f"My nickname is {CANARY}."), process=False)
        job = self.memory.jobs.lease()
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [receipt["evidence"][0]["evidence_id"]]}})
        self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        from memoripy.aiva.jobs import StaleLease

        with self.assertRaises(StaleLease):
            self.memory.ingestor.run_extract_job(job)
        with self.memory.store.reader() as view:
            self.assertEqual(view.scalar("SELECT count(*) FROM memories WHERE status != 'erased'"), 0)
        self.assertEqual(files_containing(self.path, CANARY), [])

    def test_idempotency_responses_do_not_keep_erased_content(self):
        self.capture(event("m1", "My favorite drink is tea."))
        memory_id = [item for item in self.memories("favorite drink") if item["predicate"] == "favorite:drink"][0]["memory_id"]
        self.memory.privacy.correct(self.owner, {"memory_id": memory_id, "statement": f"My favorite drink is {CANARY}."}, idempotency_key="fix-1")
        preview = self.memory.erase_preview(self.owner, {"boundary": {"memory_ids": [memory_id]}, "shared_evidence": "whole_source"})
        self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        with self.memory.store.reader() as view:
            response = view.scalar("SELECT response_json FROM idempotency WHERE idem_key = 'fix-1'")
        self.assertIn("erased", response)
        self.assertEqual(files_containing(self.path, CANARY), [])

    def test_shared_evidence_policies(self):
        self.capture(event("m1", f"I live in {CANARY}. I prefer tea."))
        memory_id = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"][0]["memory_id"]
        keep = self.memory.erase_preview(self.owner, {"boundary": {"memory_ids": [memory_id]}})
        self.assertEqual(keep["counts"]["evidence"], 0)
        self.assertEqual(len(keep["shared_evidence"]), 1)
        partial = self.memory.erase_preview(self.owner, {"boundary": {"memory_ids": [memory_id]}, "shared_evidence": "partial_redaction"})
        result = self.memory.erase_commit(self.owner, partial["request_id"], partial["digest"])
        self.assertEqual(result["boundary"]["counts"]["partially_redacted_evidence"], 1)
        self.assertEqual(files_containing(self.path, CANARY), [])
        tea = [item for item in self.memories("tea") if item["kind"] == "preference"]
        self.assertEqual(len(tea), 1)
        cited = self.memory.explain(self.owner, tea[0]["memory_id"])["sources"][0]
        self.assertEqual(cited["quote"], "I prefer tea")

    def test_commit_binding_expiry_and_broad_authority(self):
        self.capture(event("m1", "I live in Istanbul."), origin={"project_id": "p1"})
        preview = self.memory.erase_preview(self.owner, {"boundary": {"project_id": "p1"}})
        with self.assertRaises(PermissionDeniedError):
            self.memory.erase_commit(self.owner, preview["request_id"], "0" * 64)
        narrow = CallerAuthority(principal_id="n", owner_id=self.core.owner_id, capabilities=frozenset({"memory.erase"}))
        with self.assertRaises(PermissionError):
            self.memory.erase_preview(narrow, {"boundary": {"project_id": "p1"}})
        with self.assertRaises(PermissionError):
            self.memory.erase_commit(narrow, preview["request_id"], preview["digest"])
        self.memory.close()
        self.memory = self.open(erasure_preview_ttl_seconds=0)
        expired = self.memory.erase_preview(self.owner, {"boundary": {"project_id": "p1"}})
        import time

        time.sleep(0.01)
        with self.assertRaises(InvalidRequestError):
            self.memory.erase_commit(self.owner, expired["request_id"], expired["digest"])
        with self.assertRaises(PermissionDeniedError):
            self.memory.erase_preview(CallerAuthority.owner_console(self.core.owner_id, principal_id="x"), {"boundary": {"memory_ids": ["m"]}, "confirmed": True})

    def test_a31_outside_boundary_retention_makes_receipt_incomplete(self):
        self.reopen(external_retention=({"system": "host_vm_snapshots", "description": "Hourly VM snapshots by the hosting provider", "required_action": "Delete snapshots in the provider console"},))
        receipt = self.capture(event("m1", f"My nickname is {CANARY}."))
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [receipt["evidence"][0]["evidence_id"]]}})
        result = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.assertEqual(result["status"], "incomplete")
        systems = [item["system"] for item in result["outside_boundary"]]
        self.assertIn("host_vm_snapshots", systems)
        self.assertIn("delivered_model_context", systems)
        self.assertEqual(result["verification"]["file_residue"], [])

    def test_all_boundary_erases_owner_but_not_other_owner(self):
        self.capture(event("m1", f"My nickname is {CANARY}."))
        bob = CallerAuthority.conversation_core("owner:bob")
        self.memory.capture(bob, {"events": [event("b1", "My nickname is Bobster.")]})
        self.memory.process_pending()
        preview = self.memory.erase_preview(self.owner, {"boundary": {"all": True}})
        self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.assertEqual(files_containing(self.path, CANARY), [])
        self.assertEqual(self.recall("nickname", authority=bob)["outcome"], "ok")


class RestoreTests(StoreTestCase):
    def test_a29_restore_applies_revocations_before_activation(self):
        receipt = self.capture(event("m1", f"My nickname is {CANARY}."))
        self.capture(event("m2", "I prefer tea."))
        backup = self.memory.create_backup(admin_authority())
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [receipt["evidence"][0]["evidence_id"]]}})
        result = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.assertEqual(result["status"], "complete")
        # Simulate an unmanaged copy of the old backup being put back.
        old_copy = os.path.join(self._dir, "old.sqlite3")
        connection = sqlite3.connect(os.path.join(self.path, "memory.sqlite3"))
        connection.close()
        self.memory.close()
        import shutil

        shutil.copyfile(os.path.join(self.path, "backups", backup["file_name"]), old_copy)
        # The managed backup was rewritten during erasure; restore from a
        # pre-erasure copy placed back into the backup directory.
        shutil.copyfile(old_copy, os.path.join(self.path, "backups", backup["file_name"]))
        restored = restore_backup(self.path, backup["backup_id"])
        self.assertGreaterEqual(restored["revocations_applied"], 1)
        self.memory = self.open()
        self.assertEqual(self.recall(CANARY)["outcome"], "insufficient_evidence")
        self.assertTrue([item for item in self.memories("tea") if item["kind"] == "preference"])
        live = files_containing(self.path, CANARY)
        self.assertFalse([name for name in live if name.startswith("memory.sqlite3")])

    def test_restore_keeps_receipts_catalog_and_manages_the_replaced_database(self):
        first = self.capture(event("m1", f"My nickname is {CANARY}."))
        older = self.memory.create_backup(admin_authority())
        self.capture(event("m2", "My favorite drink is TidepoolMatcha91."))
        newer = self.memory.create_backup(admin_authority())
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [first["evidence"][0]["evidence_id"]]}})
        erased = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.memory.close()
        report = restore_backup(self.path, older["backup_id"])
        self.assertGreaterEqual(report["erasure_receipts_carried"], 1)
        self.assertGreaterEqual(report["backup_catalog_entries_carried"], 2)
        self.assertTrue(report["previous_database"]["managed"])
        self.memory = self.open()
        self.assertEqual(self.memory.erase_status(self.owner, preview["request_id"])["receipt"]["audit_id"], erased["audit_id"])
        with self.memory.store.reader() as view:
            catalog = {row["backup_id"]: row for row in view.backups()}
        self.assertIn(newer["backup_id"], catalog, "backups newer than the restored one stay managed")
        self.assertIn(report["previous_database"]["backup_id"], catalog)
        # The restored copy predates m2, but the replaced database and the
        # newer backup still hold it. Erasing it must reach both.
        self.assertTrue([name for name in files_containing(self.path, "TidepoolMatcha91") if name.startswith("backups")])
        self.capture(event("m3", "My favorite drink is TidepoolMatcha91."))
        evidence_id = self.memory.recall(self.owner, {"query": "TidepoolMatcha91"})["items"]
        targets = [item["evidence_id"] for item in evidence_id if item["type"] == "evidence"]
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": targets}})
        receipt = self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        actions = {item["backup_id"]: item["action"] for item in receipt["steps"]["managed_backups"]}
        self.assertEqual(actions.get(report["previous_database"]["backup_id"]), "rewritten")
        self.assertEqual(actions.get(newer["backup_id"]), "rewritten")
        self.assertEqual(files_containing(self.path, "TidepoolMatcha91"), [])

    def test_a29_restore_refused_when_ledger_cannot_be_checked(self):
        self.capture(event("m1", "I prefer tea."))
        backup = self.memory.create_backup(admin_authority())
        self.memory.close()
        with open(os.path.join(self.path, "revocations.ledger"), "w") as handle:
            handle.write('{"token": "forged", "kind": "evidence", "privacy_epoch": 1, "mac": "bad"}\n')
        os.unlink(os.path.join(self.path, "memory.sqlite3"))
        with self.assertRaises(StoreUnavailableError):
            restore_backup(self.path, backup["backup_id"])
        self.memory = _Closed()

    def test_interrupted_erasure_is_resumed_on_open(self):
        receipt = self.capture(event("m1", f"My nickname is {CANARY}."))
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [receipt["evidence"][0]["evidence_id"]]}})
        original = self.memory.store_write

        def crash_on_purge(fn, *, label, deadline=None):
            if label == "erase.purge":
                raise RuntimeError("simulated crash after fence")
            return original(fn, label=label, deadline=deadline)

        self.memory.store_write = crash_on_purge
        with self.assertRaises(RuntimeError):
            self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.memory.store_write = original
        self.assertEqual(self.recall(CANARY)["outcome"], "insufficient_evidence")
        self.reopen()
        status = self.memory.erase_status(self.owner, preview["request_id"])
        self.assertEqual(status["status"], "incomplete")
        self.assertEqual(status["receipt"]["verification"]["reason"], "verification probes are never persisted")
        self.memory.store.checkpoint("TRUNCATE")
        self.assertFalse([name for name in files_containing(self.path, CANARY) if name.startswith("memory.sqlite3")])


class _Closed:
    def close(self) -> None:
        return None


class NotFoundTests(StoreTestCase):
    def test_unknown_ids(self):
        with self.assertRaises(NotFoundError):
            self.memory.erase_status(self.owner, "erase_missing")
        with self.assertRaises(NotFoundError):
            self.memory.erase_preview(self.owner, {"boundary": {"memory_ids": ["mem_missing"]}})


if __name__ == "__main__":
    unittest.main()
