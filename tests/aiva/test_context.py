from __future__ import annotations

import json
import unittest

from memoripy.aiva.context import select_relevant

from .helpers import StoreTestCase, event, ts


def ranked(*sections: str) -> list[dict]:
    return [{"id": f"i{index}", "section": section} for index, section in enumerate(sections)]


class RelevantSelectionTests(unittest.TestCase):
    def test_every_section_gets_its_best_item_before_quotes_fill_up(self):
        pool = ranked(*(["experiences"] * 12), "procedures", "preferences")
        chosen = select_relevant(pool, 12)
        sections = [item["section"] for item in chosen]
        self.assertIn("procedures", sections)
        self.assertIn("preferences", sections)
        self.assertLessEqual(sections.count("experiences"), 6)

    def test_rank_order_is_kept_and_limit_respected(self):
        pool = ranked("facts", "experiences", "procedures", "facts", "experiences", "facts")
        chosen = select_relevant(pool, 4)
        self.assertEqual(len(chosen), 4)
        positions = [int(item["id"][1:]) for item in chosen]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(select_relevant(pool, 0), [])

    def test_experiences_fill_remaining_room_up_to_their_cap(self):
        self.assertEqual(len(select_relevant(ranked(*(["experiences"] * 10)), 12)), 6)


class RequiredContextTests(StoreTestCase):
    def test_relevant_limit_zero_refreshes_required_state_only(self):
        self.capture(event("c1", "Never overwrite original files. I prefer warm color grading."))
        pack = self.memory.build_context(self.core, {"focus": "color grading", "relevant_limit": 0, "max_tokens": 800})
        self.assertEqual([item["statement"] for item in pack["required"]], ["Never overwrite original files"])
        self.assertEqual(pack["relevant"], {})

    def test_required_constraints_do_not_compete_with_relevance(self):
        self.capture(event("c1", "Never overwrite original files."))
        for index in range(20):
            self.capture(event(f"p{index}", f"I prefer color palette number {index} for posters."), process=False)
        self.memory.process_pending()
        pack = self.memory.build_context(self.core, {"focus": "which poster palette should we use", "relevant_limit": 3, "max_tokens": 4000})
        self.assertEqual(pack["outcome"], "ok")
        self.assertEqual([item["modality"] for item in pack["required"]], ["must_not"])
        self.assertIn("MUST NOT overwrite original files", pack["prompt_text"])

    def test_a22_required_constraints_exceeding_budget_are_reported_not_dropped(self):
        for index in range(12):
            self.capture(event(f"c{index}", f"Never publish draft number {index} before the client signs off on it."), process=False)
        self.memory.process_pending()
        pack = self.memory.build_context(self.core, {"focus": "publish drafts", "max_tokens": 60})
        self.assertEqual(pack["outcome"], "insufficient_context_budget")
        details = pack["insufficient_context_budget"]
        self.assertGreater(details["required_tokens"], 60)
        self.assertEqual(len(details["affected_ids"]), 12)
        self.assertEqual(pack["prompt_text"], "")
        self.assertEqual(pack["required"], [])
        self.assertIn("still apply", details["note"])

    def test_token_accounting_is_exact_or_labelled_estimate(self):
        self.capture(event("c1", "Never overwrite original files."))
        estimated = self.memory.build_context(self.core, {"focus": "files", "max_tokens": 500})
        self.assertEqual(estimated["token_accounting"]["method"], "estimated")
        self.assertEqual(estimated["token_accounting"]["safety_margin"], 0.15)
        from memoripy.aiva import ContextRequest

        counted = []

        def counter(text: str) -> int:
            counted.append(text)
            return len(text.split())

        exact = self.memory.build_context(self.core, ContextRequest.from_dict({"focus": "files", "max_tokens": 500, "tokenizer": "whitespace"}, token_counter=counter))
        self.assertEqual(exact["token_accounting"]["method"], "exact")
        self.assertEqual(exact["token_accounting"]["tokenizer"], "whitespace")
        self.assertEqual(exact["token_accounting"]["safety_margin"], 0.0)
        self.assertTrue(counted)

    def test_a02_approval_requirement_is_visible_and_not_a_grant(self):
        self.capture(event("c1", "Do not overwrite the originals unless I explicitly approve this copy."))
        pack = self.memory.build_context(self.core, {"focus": "can I overwrite the original?", "max_tokens": 800})
        item = pack["required"][0]
        self.assertIn("approval_must_come_from_the_os_not_memory", item["labels"])
        self.assertIn("approval must come from the OS; memory does not grant it", pack["prompt_text"])

    def test_opposite_constraints_are_both_required_and_flagged_as_conflict(self):
        self.capture(event("c1", "Never overwrite original files.", occurred_at=ts(1)))
        self.capture(event("c2", "Always overwrite original files.", occurred_at=ts(2)))
        pack = self.memory.build_context(self.core, {"focus": "overwrite files", "max_tokens": 1500})
        modalities = sorted(item["modality"] for item in pack["required"])
        self.assertEqual(modalities, ["must", "must_not"])
        self.assertTrue(all(item["epistemic"] == "disputed" for item in pack["required"]))
        self.assertEqual(len(pack["uncertain"]["conflicts"]), 1)
        self.assertIn("CONFLICT", pack["prompt_text"])

    def test_explicit_revision_replaces_instead_of_conflicting(self):
        self.capture(event("c1", "Never overwrite original files.", occurred_at=ts(1)))
        self.capture(event("c2", "From now on, always overwrite original files.", occurred_at=ts(2)))
        pack = self.memory.build_context(self.core, {"focus": "overwrite files", "max_tokens": 1500})
        self.assertEqual([item["modality"] for item in pack["required"]], ["must"])
        self.assertEqual(pack["uncertain"]["conflicts"], [])

    def test_task_constraints_apply_only_to_their_activity(self):
        self.capture(event("t1", "Keep the original scene. Only change the copy."), origin={"activity_id": "edit-1", "project_id": "ad"})
        in_task = self.memory.build_context(self.core, {"activity_id": "edit-1", "project_id": "ad", "focus": "edit", "max_tokens": 1500})
        self.assertEqual(len(in_task["required"]), 2)
        other = self.memory.build_context(self.core, {"activity_id": "edit-2", "project_id": "ad", "focus": "edit", "max_tokens": 1500})
        self.assertEqual(other["required"], [])

    def test_a06_project_exception_overrides_only_in_its_project(self):
        self.capture(event("g", "I prefer concise commit messages."), origin={"project_id": "alpha", "project_name": "Alpha"})
        self.capture(event("x", "For project Borealis, I prefer detailed commit messages."), origin={"project_id": "borealis", "project_name": "Borealis"})
        in_b = self.memory.build_context(self.core, {"project_id": "borealis", "focus": "commit messages", "max_tokens": 2000})
        preferences = {item["summary"]: item for item in in_b["relevant"].get("preferences", [])}
        detailed = [item for summary, item in preferences.items() if "detailed" in summary][0]
        concise = [item for summary, item in preferences.items() if "concise" in summary][0]
        self.assertIn(concise["id"], detailed["overrides"])
        self.assertIn(detailed["id"], concise["overridden_by"])
        in_a = self.memory.build_context(self.core, {"project_id": "alpha", "focus": "commit messages", "max_tokens": 2000})
        summaries = [item["summary"] for item in in_a["relevant"].get("preferences", [])]
        self.assertTrue(any("concise" in summary for summary in summaries))
        self.assertFalse(any("detailed" in summary for summary in summaries))
        self.assertEqual(self.memory.history(self.owner, concise["memory_id"])["versions"][0]["events"], [])

    def test_context_build_is_read_only(self):
        self.capture(event("c1", "Never overwrite original files. I live in Istanbul."))
        before = self.memory.store.stats.writes
        for _ in range(3):
            self.memory.build_context(self.core, {"focus": "where do I live", "max_tokens": 800})
            self.recall("where do I live")
        self.assertEqual(self.memory.store.stats.writes, before)
        self.assertGreater(self.memory.telemetry.stats()["queued"], 0)

    def test_context_revision_tracks_corrections_and_cache_invalidates(self):
        self.capture(event("m1", "My favorite drink is tea."))
        first = self.memory.build_context(self.core, {"focus": "favorite drink", "max_tokens": 800})
        cached = self.memory.build_context(self.core, {"focus": "favorite drink", "max_tokens": 800})
        self.assertTrue(cached.get("cached"))
        memory_id = first["relevant"]["preferences"][0]["memory_id"]
        result = self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "My favorite drink is mate."})
        second = self.memory.build_context(self.core, {"focus": "favorite drink", "max_tokens": 800, "min_revision": result["revision"]})
        self.assertFalse(second.get("cached"))
        self.assertGreater(second["context_revision"], first["context_revision"])
        self.assertIn("mate", second["prompt_text"])


class WorkingSetTests(StoreTestCase):
    def test_working_set_references_canonical_memory_and_survives_restart(self):
        self.capture(event("m1", "We decided to keep the original scene."), origin={"activity_id": "edit-1"})
        decision = [item for item in self.memories("original scene decision") if item["kind"] == "decision"][0]
        state = self.memory.update_working_set(
            self.core,
            {
                "activity_id": "edit-1",
                "project_id": None,
                "focus": "trailer edit",
                "resource_refs": [{"kind": "window", "id": "win-42", "volatile": True}, {"kind": "file", "id": "/projects/ad/master.mov"}],
                "add": [{"memory_id": decision["memory_id"], "pinned": True, "reason": "current decision"}],
            },
        )
        self.assertEqual(state["ws_revision"], 1)
        pack = self.memory.build_context(self.core, {"activity_id": "edit-1", "max_tokens": 1500})
        self.assertEqual(pack["working"][0]["memory_id"], decision["memory_id"])
        self.memory.correct(self.owner, {"memory_id": decision["memory_id"], "statement": "We decided to keep the original scene and the original music."})
        pack = self.memory.build_context(self.core, {"activity_id": "edit-1", "max_tokens": 1500})
        self.assertIn("original music", pack["working"][0]["summary"])
        self.assertTrue(pack["working"][0].get("changed_since_last_context"))
        self.reopen()
        state = self.memory.get_working_set(self.core, "edit-1")
        refs = {ref["id"]: ref for ref in state["resource_refs"]}
        self.assertTrue(refs["win-42"]["needs_revalidation"])
        self.assertFalse(refs["/projects/ad/master.mov"]["needs_revalidation"])
        self.assertEqual(state["entries"][0]["memory_id"], decision["memory_id"])

    def test_expected_revision_and_scope_checks(self):
        from memoripy.aiva.contracts import ScopeConflictError, StaleRevisionError

        self.capture(event("m1", "For this project, never publish drafts."), origin={"project_id": "p1"})
        constraint = [item for item in self.memories("publish drafts", project_id="p1") if item["kind"] == "constraint"][0]
        self.memory.update_working_set(self.core, {"activity_id": "a", "project_id": "p1"})
        with self.assertRaises(StaleRevisionError):
            self.memory.update_working_set(self.core, {"activity_id": "a", "expected_revision": 5})
        with self.assertRaises(ScopeConflictError):
            self.memory.update_working_set(self.core, {"activity_id": "b", "project_id": "p2", "add": [{"memory_id": constraint["memory_id"]}]})

    def test_ttl_expiry(self):
        self.capture(event("m1", "We decided to keep the original scene."))
        decision = [item for item in self.memories("original scene decision") if item["kind"] == "decision"][0]
        self.memory.update_working_set(self.core, {"activity_id": "a", "add": [{"memory_id": decision["memory_id"], "ttl_seconds": 1}]})
        import time

        time.sleep(1.2)
        self.memory.maintenance()
        self.assertEqual(self.memory.get_working_set(self.core, "a")["entries"], [])


class ChangeSignalTests(StoreTestCase):
    def test_signals_are_cursor_based_and_content_free(self):
        self.capture(event("m1", "My favorite drink is tea. SecretPhraseXYZ is my password hint."))
        first = self.memory.read_changes(self.core, 0)
        self.assertTrue(first["signals"])
        reasons = {signal["reason"] for signal in first["signals"]}
        self.assertIn("memory.created", reasons)
        self.assertNotIn("SecretPhraseXYZ", json.dumps(first))
        self.assertNotIn("tea", json.dumps(first))
        memory_id = [item for item in self.memories("favorite drink") if item["predicate"] == "favorite:drink"][0]["memory_id"]
        self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "My favorite drink is mate."})
        later = self.memory.read_changes(self.core, first["next_cursor"])
        self.assertEqual([signal["reason"] for signal in later["signals"] if signal["reason"].startswith("memory.")], ["memory.corrected"])
        self.assertEqual(later["signals"][-1]["changed_ids"], [memory_id])
        self.assertEqual(self.memory.read_changes(self.core, later["next_cursor"])["signals"], [])

    def test_erasure_request_statement_is_a_signal_not_an_action(self):
        self.capture(event("m1", "I live in Istanbul."))
        self.capture(event("m2", "You can forget that now. Delete the stored details too."))
        reasons = [signal["reason"] for signal in self.memory.read_changes(self.core, 0)["signals"]]
        self.assertIn("erasure.requested_by_statement", reasons)
        self.assertTrue([item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"])


if __name__ == "__main__":
    unittest.main()
