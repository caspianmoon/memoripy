from __future__ import annotations

import unittest

from memoripy.aiva import CallerAuthority

from .helpers import StoreTestCase, event, ts


class LearningTests(StoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.renderer = CallerAuthority.tool_adapter(self.core.owner_id, principal_id="aiva.adapter.render", attestor_id="render-service")

    def outcome(self, source_event_id: str, *, status: str, task: str, method: str = "two-pass render", project: str = "trailer",
                situation: dict | None = None, applied: str | None = None, day: int = 1) -> None:
        payload = {"method": method, "status": status, "task_ref": task, "situation": situation or {"artifact": "video", "codec": "h264"}}
        if applied:
            payload["applied_lesson_id"] = applied
        self.capture(
            event(source_event_id, f"render {task} finished with status {status}", source_class="application_observation",
                  attested={"render.status": status}, outcome=payload, occurred_at=ts(day)),
            authority=self.renderer,
            origin={"project_id": project},
        )

    def lessons(self, project: str = "trailer") -> list[dict]:
        with self.memory.store.reader() as view:
            rows = view.rows("SELECT memory_id FROM lessons WHERE owner_id = ?", (self.core.owner_id,))
        return [self.memory.inspect(self.owner, row["memory_id"]) for row in rows]

    def test_a17_assistant_claim_does_not_override_attested_failure(self):
        self.capture(
            event("a1", "The render succeeded.", source_class="assistant_message",
                  outcome={"method": "two-pass render", "status": "success", "task_ref": "t1"}),
            origin={"project_id": "trailer"},
        )
        self.outcome("r1", status="failure", task="t1")
        with self.memory.store.reader() as view:
            attempts = {row["verification"]: row["status"] for row in view.attempts(self.core.owner_id)}
        self.assertEqual(attempts, {"assistant_claim": "success", "attested": "failure"})
        lessons = self.lessons()
        self.assertEqual(len(lessons), 1)
        self.assertEqual(lessons[0]["memory"]["polarity"], "negative")
        self.assertNotIn("worked", lessons[0]["memory"]["statement"])

    def test_a34_one_success_with_counterexample_is_scoped_and_provisional(self):
        self.outcome("r1", status="success", task="t1", situation={"artifact": "video", "codec": "h264"})
        self.outcome("r2", status="failure", task="t2", situation={"artifact": "video", "codec": "prores"}, day=2)
        lesson = self.lessons()[0]
        self.assertEqual(lesson["lesson"]["promotion"], "proposed")
        self.assertEqual(lesson["memory"]["applicability"]["project_ids"], ["trailer"])
        self.assertEqual(len(lesson["lesson"]["counterexamples"]), 1)
        self.assertIn("codec", lesson["lesson"]["counterexamples"][0]["differs_on"])
        self.assertIn("one successful task is not general learning", lesson["lesson"]["limitations"])
        self.assertIn("remembered_method_is_not_a_verified_capability", lesson["memory"]["labels"])

    def test_promotion_requires_distinct_tasks_and_held_out_success(self):
        self.outcome("r1", status="success", task="t1")
        self.outcome("r2", status="success", task="t1", day=2)
        self.assertEqual(self.lessons()[0]["lesson"]["promotion"], "proposed")
        self.outcome("r3", status="success", task="t2", day=3)
        lesson = self.lessons()[0]
        self.assertEqual(lesson["lesson"]["promotion"], "supported")
        lesson_id = lesson["memory"]["memory_id"]
        self.outcome("r4", status="success", task="t9", applied=lesson_id, day=4)
        lesson = self.lessons()[0]
        self.assertEqual(lesson["lesson"]["promotion"], "validated")
        self.assertEqual(lesson["lesson"]["evaluation"]["capability_registry_verified"], False)
        history = self.memory.history(self.owner, lesson_id)["versions"]
        self.assertGreaterEqual(len(history), 3)

    def test_held_out_case_benefits_without_cross_project_rule_transfer(self):
        self.outcome("r1", status="success", task="t1")
        self.outcome("r2", status="success", task="t2", day=2)
        same_project = self.memory.build_context(
            self.core, {"project_id": "trailer", "focus": "render the new teaser video", "task_ref": "t3", "max_tokens": 3000}
        )
        procedures = same_project["relevant"].get("procedures", [])
        self.assertEqual(len(procedures), 1)
        self.assertEqual(procedures[0]["promotion"], "supported")
        other_project = self.memory.build_context(
            self.core, {"project_id": "podcast", "focus": "render the new teaser video", "max_tokens": 3000}
        )
        for item in other_project["relevant"].get("procedures", []):
            self.assertIn("from_another_project_not_applied_as_rule_here", item["labels"])
        self.assertNotIn("procedures", other_project["required"])

    def test_repeated_retrieval_and_inclusion_do_not_create_success(self):
        self.outcome("r1", status="success", task="t1")
        for _ in range(10):
            self.memory.build_context(self.core, {"project_id": "trailer", "focus": "render video", "max_tokens": 2000})
            self.recall("render video", project_id="trailer")
        self.memory.process_pending()
        with self.memory.store.reader() as view:
            self.assertEqual(view.scalar("SELECT count(*) FROM attempts"), 1)
        self.assertEqual(self.lessons()[0]["lesson"]["promotion"], "proposed")

    def test_feedback_credits_only_named_memories(self):
        self.capture(event("m1", "I prefer warm color grading. I prefer wide shots."))
        pack = self.memory.build_context(self.core, {"focus": "color grading shots", "max_tokens": 2000})
        result = self.memory.feedback(self.core, {"kind": "success", "context_pack_id": pack["context_id"], "task_ref": "t1"})
        self.assertEqual(result["credited_memory_ids"], [])
        self.assertIn("without crediting", result["note"])
        target = pack["relevant"]["preferences"][0]["memory_id"]
        result = self.memory.feedback(self.core, {"kind": "confirmation", "memory_ids": [target]})
        self.assertEqual(result["credited_memory_ids"], [target])
        used = self.memory.feedback(self.core, {"kind": "used", "memory_ids": [target]})
        self.assertFalse(used["durable"])

    def test_reflection_is_fenced_against_concurrent_correction(self):
        self.outcome("r1", status="success", task="t1")
        lesson_id = self.lessons()[0]["memory"]["memory_id"]
        self.outcome("r2", status="success", task="t2", day=2)
        original = self.memory.store_write
        injected = {"done": False}

        def hooked(fn, *, label, deadline=None):
            if label == "reflect" and not injected["done"]:
                injected["done"] = True
                self.memory.correct(self.owner, {"memory_id": lesson_id, "statement": "Two-pass render only works for short clips."})
            return original(fn, label=label, deadline=deadline)

        self.memory.store_write = hooked
        try:
            self.memory.reflect(self.core, {"project_id": "trailer"})
        finally:
            self.memory.store_write = original
        inspected = self.memory.inspect(self.owner, lesson_id)
        self.assertIn("short clips", inspected["memory"]["statement"])
        with self.memory.store.reader() as view:
            results = [row["result_json"] for row in view.rows("SELECT result_json FROM jobs WHERE kind = 'reflect' AND status = 'done'")]
        self.assertTrue(any(lesson_id in (result or "") and "stale_discarded" in (result or "") for result in results))

    def test_episode_summary_keeps_lineage_and_is_invalidated_by_erasure(self):
        for index, text in enumerate(
            ["Let's look at the trailer cut.", "The opening is too slow.", "We decided to trim the opening by ten seconds.", "Export the draft tonight."]
        ):
            self.capture(event(f"e{index}", text, occurred_at=ts(1, 10, index)), origin={"project_id": "trailer", "session_id": "s1"})
        result = self.memory.reflect(self.core, {"project_id": "trailer"})
        applied = [item for item in result["result"]["applied"] if item["kind"] == "episode_summary"]
        self.assertEqual(len(applied), 1)
        summary_id = applied[0]["memory_id"]
        explained = self.memory.explain(self.owner, summary_id)
        self.assertEqual(explained["nature"]["epistemic"], "inference")
        sources = {item["kind"] for item in explained["derived_from"]}
        self.assertEqual(sources, {"evidence", "memory"})
        with self.memory.store.reader() as view:
            evidence_id = view.evidence_by_source_event(self.core.owner_id, "e1")["evidence_id"]
        preview = self.memory.erase_preview(self.owner, {"boundary": {"evidence_ids": [evidence_id]}})
        self.assertIn(summary_id, preview["derived_to_revalidate"] + preview["targets"]["derived_erased"])
        self.memory.erase_commit(self.owner, preview["request_id"], preview["digest"])
        self.memory.process_pending()
        self.assertEqual(self.memory.inspect(self.owner, summary_id)["status"], "erased")

    def test_each_episode_gets_its_own_summary(self):
        for session in ("s1", "s2"):
            for index, text in enumerate(["We reviewed the storyboard.", "The pacing feels slow.", "We decided to cut scene four."]):
                self.capture(event(f"{session}-{index}", text, occurred_at=ts(1, 10, index)), origin={"project_id": "trailer", "session_id": session})
        result = self.memory.reflect(self.core, {"project_id": "trailer"})
        summaries = [item["memory_id"] for item in result["result"]["applied"] if item["kind"] == "episode_summary"]
        self.assertEqual(len(summaries), 2)
        self.assertEqual(len(set(summaries)), 2, "two episodes must not merge into one summary memory")

    def test_new_outcomes_are_seen_after_many_older_attempts(self):
        from memoripy.aiva.config import ReflectionConfig

        self.reopen(reflection=ReflectionConfig(max_items=4))
        for index in range(8):
            self.outcome(f"old{index}", status="failure", task=f"t{index}", method="proxy edit", day=1)
        self.outcome("new1", status="success", task="n1", method="two-pass render", day=2)
        self.outcome("new2", status="success", task="n2", method="two-pass render", day=3)
        methods = {lesson["lesson"]["method"]: lesson["lesson"]["promotion"] for lesson in self.lessons()}
        self.assertEqual(methods.get("two-pass render"), "supported", methods)

    def test_attested_status_is_per_task(self):
        self.outcome("r1", status="failure", task="t1")
        self.outcome("r2", status="success", task="t2", day=2)
        with self.memory.store.reader() as view:
            rows = view.rows("SELECT subject, statement, status FROM memories WHERE owner_id = ? AND predicate = 'render.status'", (self.core.owner_id,))
        statuses = {row["subject"]: (row["statement"], row["status"]) for row in rows}
        self.assertEqual(len(statuses), 2, statuses)
        self.assertEqual(sorted(statement for statement, _ in statuses.values()), ["render.status = failure (task t1)", "render.status = success (task t2)"])
        self.assertEqual({status for _, status in statuses.values()}, {"active"})

    def test_a36_telemetry_overflow_is_visible_and_does_not_block(self):
        self.reopen(telemetry_queue_size=3)
        self.capture(event("m1", "I prefer warm color grading. I prefer wide shots. I prefer long takes."))
        for _ in range(5):
            self.assertEqual(self.recall("prefer shots grading takes")["outcome"], "ok")
        stats = self.memory.maintenance_status(self.core)["telemetry"]
        self.assertGreater(stats["dropped"], 0)
        self.assertIn("telemetry_dropped", self.memory.health()["degraded"])
        memory_id = self.memories("wide shots")[0]["memory_id"]
        self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "I prefer medium shots."})
        self.reopen()
        self.assertIn("medium shots", self.memory.inspect(self.owner, memory_id)["memory"]["statement"])


if __name__ == "__main__":
    unittest.main()


class ReflectionEmbeddingTests(StoreTestCase):
    def make_providers(self):
        from memoripy.aiva import ProviderSet
        from memoripy.aiva.providers import HashingEmbeddingProvider

        return ProviderSet(embedding=HashingEmbeddingProvider(64))

    def test_derived_memories_are_embedded_when_written(self):
        renderer = CallerAuthority.tool_adapter(self.core.owner_id, principal_id="aiva.adapter.render", attestor_id="render-service")
        for index, text in enumerate(["We reviewed the storyboard.", "The pacing feels slow.", "We decided to cut scene four."]):
            self.capture(event(f"s{index}", text, occurred_at=ts(1, 10, index)), origin={"project_id": "trailer", "session_id": "s1"})
        self.capture(event("r1", "render t1 finished with status success", source_class="application_observation",
                           attested={"render.status": "success"},
                           outcome={"method": "two-pass render", "status": "success", "task_ref": "t1", "situation": {"codec": "h264"}}),
                     authority=renderer, origin={"project_id": "trailer"})
        self.memory.reflect(self.core, {"project_id": "trailer"})
        with self.memory.store.reader() as view:
            generation = view.active_generation()["generation_id"]
            missing = view.rows(
                "SELECT m.kind FROM memories m WHERE m.owner_id = ? AND m.kind IN ('episode_summary', 'lesson') AND NOT EXISTS "
                "(SELECT 1 FROM embeddings e WHERE e.generation_id = ? AND e.item_kind = 'memory' AND e.item_rowid = m.rowid)",
                (self.core.owner_id, generation),
            )
            derived = view.scalar("SELECT count(*) FROM memories WHERE owner_id = ? AND kind IN ('episode_summary', 'lesson')", (self.core.owner_id,))
        self.assertGreaterEqual(derived, 2)
        self.assertEqual([row["kind"] for row in missing], [])
