from __future__ import annotations

import os
import unittest
from datetime import datetime, timedelta, timezone

from memoripy.aiva import CallerAuthority, ProviderSet
from memoripy.aiva.contracts import NotFoundError, PermissionDeniedError, StaleRevisionError

from .helpers import FixtureEmbedder, StoreTestCase, event, owner_authority, ts


def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


NOW = datetime.now(timezone.utc)


class ScopeTests(StoreTestCase):
    def test_a07_preference_learned_in_one_session_is_used_in_another(self):
        self.capture(event("m1", "I prefer dark mode in every editor."), origin={"session_id": "run-a"})
        items = self.memories("Which color theme do I prefer?", session_id="run-b")
        self.assertEqual([item["summary"] for item in items if item["kind"] == "preference"], ["Owner prefers dark mode in every editor"])

    def test_a08_irrelevant_narrow_records_do_not_hide_relevant_broader_record(self):
        self.capture(event("m0", "I prefer Vim as my editor."))
        for index in range(30):
            self.capture(event(f"n{index}", f"For this project, keep weather note {index} in the log."), origin={"project_id": "p1", "activity_id": "a1"}, process=False)
        self.memory.process_pending()
        result = self.recall("Which editor do I use?", project_id="p1", activity_id="a1", include_debug=True)
        memories = [item for item in result["items"] if item["type"] == "memory"]
        self.assertEqual(memories[0]["summary"], "Owner prefers Vim as my editor")
        self.assertFalse(any("weather" in item["statement"] for item in memories))

    def test_other_projects_are_an_explicit_expansion_tier(self):
        self.capture(event("x1", "We decided to render the trailer with the fast preset."), origin={"project_id": "p-old"})
        self.capture(event("x2", "Keep the palette warm."), origin={"project_id": "p-new", "activity_id": "a2"})
        result = self.recall("Which render preset did we choose?", project_id="p-new", include_debug=True)
        tiers = {tier["tier"]: tier for tier in result["trace"]["tiers"]}
        self.assertTrue(tiers["other_projects"]["searched"])
        cross = [item for item in result["items"] if item.get("tier") == "other_projects"]
        self.assertTrue(cross)
        self.assertIn("from_another_project_not_applied_as_rule_here", cross[0]["labels"])
        restricted = self.recall(
            "Which render preset did we choose?", authority=CallerAuthority.conversation_core(self.core.owner_id, projects=["p-new"]),
            project_id="p-new", include_debug=True,
        )
        self.assertEqual([item for item in restricted["items"] if item.get("tier") == "other_projects"], [])
        self.assertFalse({tier["tier"]: tier for tier in restricted["trace"]["tiers"]}["other_projects"]["searched"])
        with self.assertRaises(PermissionDeniedError):
            self.recall("anything", authority=CallerAuthority.conversation_core(self.core.owner_id, projects=["p-new"]), project_id="p-old")

    def test_a10_unanswerable_query_returns_insufficient_evidence(self):
        for index in range(8):
            self.capture(event(f"c{index}", f"Never send invoice batch {index} without review."))
        result = self.recall("What is the capital of Mongolia?", include_debug=True)
        self.assertEqual(result["outcome"], "insufficient_evidence")
        self.assertEqual(result["items"], [])
        self.assertIn("applicable", result["insufficient_evidence"]["searched_tiers"])

    def test_a11_same_names_in_different_projects_and_owners_are_not_merged(self):
        self.capture(event("p1", "For this project, Nigar is my designer."), origin={"project_id": "p1"})
        self.capture(event("p2", "For this project, Nigar is my accountant."), origin={"project_id": "p2"})
        bob = CallerAuthority.conversation_core("owner:bob")
        self.memory.capture(bob, {"events": [event("b1", "Nigar is my lawyer.")]})
        self.memory.process_pending()
        with self.memory.store.reader() as view:
            entities = view.rows(
                "SELECT e.owner_id, e.project_id FROM entities e JOIN entity_aliases a USING(entity_id) "
                "WHERE a.alias_norm = 'nigar' ORDER BY e.owner_id, e.project_id"
            )
        self.assertEqual([(row["owner_id"], row["project_id"]) for row in entities], [("owner:alice", "p1"), ("owner:alice", "p2"), ("owner:bob", "")])
        p1_only = CallerAuthority.conversation_core(self.core.owner_id, projects=["p1"])
        summaries = [item["summary"] for item in self.recall("Who is Nigar?", authority=p1_only, project_id="p1")["items"] if item["type"] == "memory"]
        self.assertEqual(summaries, ["Nigar is the owner's designer [applies: project:p1; durable]"])
        bob_items = self.recall("Who is Nigar?", authority=bob)["items"]
        self.assertTrue(all("lawyer" in (item.get("summary") or item.get("excerpt")) for item in bob_items))


class TemporalTests(StoreTestCase):
    def test_a12_late_arriving_old_statement_does_not_replace_current(self):
        self.capture(event("m1", "I live in Istanbul.", occurred_at=ts(10)))
        self.capture(event("old", "I live in Paris.", occurred_at=ts(5, month=1)))
        current = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"]
        self.assertEqual([item["value"] for item in current], ["Istanbul"])
        history = self.memory.history(self.owner, current[0]["memory_id"])["versions"]
        historical = [version for version in history if version["action"] == "historical"][0]
        self.assertEqual(historical["statement"], "I live in Paris")
        self.assertEqual(historical["valid_to"], ts(10))
        at_old = [item for item in self.memories("Where do I live?", valid_at=ts(1, month=3)) if item["predicate"] == "lives_in"]
        self.assertEqual([item["value"] for item in at_old], ["Paris"])

    def test_later_effective_change_supersedes_and_keeps_history(self):
        self.capture(event("m1", "I live in Paris.", occurred_at=ts(1, month=3)))
        self.capture(event("m2", "I moved to Istanbul.", occurred_at=ts(10)))
        current = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"]
        self.assertEqual([item["value"] for item in current], ["Istanbul"])
        history = self.memory.history(self.owner, current[0]["memory_id"])["versions"]
        self.assertEqual([version["action"] for version in history], ["assert", "supersede"])
        self.assertEqual(history[0]["events"][0]["event"], "closed")

    def test_origin_statement_never_changes_residence(self):
        self.capture(event("m1", "I live in Istanbul.", occurred_at=ts(10)))
        self.capture(event("m2", "I am from Baku.", occurred_at=ts(11)))
        values = {item["predicate"]: item["value"] for item in self.memories("Where do I live and where am I from?")}
        self.assertEqual(values.get("lives_in"), "Istanbul")
        self.assertEqual(values.get("is_from"), "Baku")

    def test_a13_future_effective_change_and_known_at(self):
        future = NOW + timedelta(days=60)
        self.capture(event("m1", "I live in Istanbul.", occurred_at=iso(NOW - timedelta(days=30))))
        before_move_recorded = iso(datetime.now(timezone.utc))
        self.capture(event("m2", f"Starting {future.date().isoformat()} I will live in Rome.", occurred_at=iso(NOW - timedelta(days=1))))
        now_values = [item["value"] for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"]
        self.assertEqual(now_values, ["Istanbul"])
        later = iso(future + timedelta(days=1))
        future_values = [item["value"] for item in self.memories("Where do I live?", valid_at=later) if item["predicate"] == "lives_in"]
        self.assertEqual(future_values, ["Rome"])
        known_then = [item["value"] for item in self.memories("Where do I live?", valid_at=later, known_at=before_move_recorded) if item["predicate"] == "lives_in"]
        self.assertEqual(known_then, ["Istanbul"])

    def test_a13_expiring_preference(self):
        self.capture(event("m1", "For the next two weeks, send me summaries in Turkish.", occurred_at=iso(NOW)))
        self.assertTrue([item for item in self.memories("summaries language") if "Turkish" in item["statement"]])
        later = iso(NOW + timedelta(days=20))
        self.assertFalse([item for item in self.memories("summaries language", valid_at=later) if "Turkish" in item["statement"]])

    def test_whole_second_capture_is_visible_to_an_immediate_recall(self):
        # Regression: ISO strings with and without fractional seconds do not
        # sort as text; a memory recorded at "...:49Z" was invisible to a
        # query at "...:49.1Z". All stored times now use one fixed width.
        whole_second = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        self.capture(event("m1", "Never force-push to main.", occurred_at=whole_second))
        pack = self.memory.build_context(self.core, {"focus": "git", "max_tokens": 800})
        self.assertEqual([item["statement"] for item in pack["required"]], ["Never force-push to main"])

    def test_a23_read_your_writes_through_returned_revision(self):
        self.capture(event("m1", "My favorite drink is tea."))
        memory_id = [item for item in self.memories("favorite drink") if item["predicate"] == "favorite:drink"][0]["memory_id"]
        result = self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "My favorite drink is mate."})
        after = self.recall("favorite drink", min_revision=result["revision"])
        self.assertEqual([item["value"] for item in after["items"] if item["type"] == "memory"][0], "mate")
        with self.assertRaises(StaleRevisionError):
            self.recall("favorite drink", min_revision=result["revision"] + 100)

    def test_temporal_query_finds_the_person_from_last_tuesday(self):
        tuesday = NOW - timedelta(days=(NOW.weekday() - 1) % 7 or 7)
        other_day = tuesday - timedelta(days=2)
        self.capture(event("t1", "We met with Leyla about the budget.", occurred_at=iso(tuesday.replace(hour=15)), participants=["Leyla"]))
        self.capture(event("t2", "We met with Farid about the trailer.", occurred_at=iso(other_day.replace(hour=15)), participants=["Farid"]))
        result = self.recall("No, I meant the person we spoke to last Tuesday.", include_debug=True)
        excerpts = [item.get("excerpt") for item in result["items"] if item["type"] == "evidence"]
        self.assertTrue(excerpts)
        self.assertIn("Leyla", excerpts[0])
        self.assertFalse(any("Farid" in (text or "") for text in excerpts))


class LexicalMatchingTests(StoreTestCase):
    def test_short_words_are_not_chopped_into_other_words(self):
        self.capture(event("m1", "We considered serious newsletters for the release notes."))
        self.assertEqual(self.recall("What is the serial number of my telescope?")["outcome"], "insufficient_evidence")

    def test_plural_and_inflected_forms_still_match(self):
        self.capture(event("m1", "I prefer warm ochre palettes."))
        self.assertTrue([item for item in self.memories("Which palette do I like?") if "palettes" in item["statement"]])


class SelectiveTermTests(unittest.TestCase):
    class View:
        def __init__(self, counts):
            self.counts = counts

        def document_frequencies(self, table, terms):
            return {term: self.counts.get(term, 0) for term, _ in terms}

    def test_common_terms_are_left_out_of_large_indexes(self):
        from memoripy.aiva.recall import selective_terms

        view = self.View({"tok": 200_000, "pref": 33_000, "style": 5_000, "zudrati": 47, "grade": 5_059})  # keyed by lookup stem
        self.assertEqual(selective_terms(view, "evidence_fts", ["prefer", "style", "grade", "zudrati"], "tok"), ["zudrati"])
        # every term common: keep the rarest
        self.assertEqual(selective_terms(view, "evidence_fts", ["prefer", "style"], "tok"), ["style"])
        # small stores are untouched
        small = self.View({"tok": 900, "pref": 800, "zudrati": 1})
        self.assertEqual(selective_terms(small, "evidence_fts", ["prefer", "zudrati"], "tok"), ["prefer", "zudrati"])


class PredicateLaneTests(StoreTestCase):
    def test_topic_matching_preference_beats_newer_unrelated_ones(self):
        adjectives = ["warm", "narrow", "concise", "bold", "quiet", "dense", "glossy", "muted", "playful", "layered"]
        nouns = ["palettes", "chapters", "archives", "headings", "playlists", "tables", "diagrams", "recipes", "sketches", "fonts"]
        places = ["Kelradra", "Isekmor", "Ekkelti", "Orbribri", "Venkaya", "Loqukel", "Umanum", "Oranlo", "Zuquor", "Kelnoqu"]
        events = []
        for index in range(30):
            text = f"I prefer {adjectives[index % 10]} {nouns[(index * 3) % 10]} for the workshop agenda in {places[index % 10]}."
            events.append(event(f"d{index}", text, occurred_at=ts(1 + index % 28, 9 + index // 28)))
        events.insert(15, event("target", "I prefer formal commit messages.", occurred_at=ts(15, 12)))
        for item in events:
            self.capture(item)
        top = [item for item in self.recall("What commit messages do I prefer?")["items"] if item["type"] == "memory"][0]
        self.assertIn("commit messages", top["statement"])


class OverrideRankingTests(StoreTestCase):
    def test_a06_project_override_ranks_first_inside_its_project_only(self):
        self.capture(event("m1", "I prefer detailed commit messages."))
        self.capture(event("m2", "For this project, I prefer concise commit messages."), origin={"project_id": "borealis"})
        inside = [item for item in self.memories("What commit messages do I prefer?", project_id="borealis") if item["kind"] == "preference"]
        self.assertIn("concise", inside[0]["statement"])
        self.assertEqual(inside[0]["overrides"], [inside[1]["id"]])
        self.assertEqual(inside[1]["overridden_by"], [inside[0]["id"]])
        elsewhere = [item for item in self.memories("What commit messages do I prefer?", project_id="aurora") if item["kind"] == "preference"]
        self.assertEqual([item["statement"] for item in elsewhere], ["I prefer detailed commit messages"])
        self.assertNotIn("overridden_by", elsewhere[0])


class LongHistoryTests(StoreTestCase):
    def test_open_versions_resolve_like_the_full_history(self):
        from memoripy.aiva.memories import next_change_after, resolve_effective_version
        from memoripy.temporal import parse_datetime

        cities = ["Lisbon", "Oslo", "Quito", "Tokyo", "Accra", "Hanoi", "Porto", "Riga"]
        for index in range(24):
            self.capture(event(f"m{index}", f"I live in {cities[index % len(cities)]}.", occurred_at=ts(1 + index % 28, 9, index % 60, month=1 + index // 28)))
        self.capture(event("late", "I live in Bergen.", occurred_at=ts(3, 9, 0, month=1)))
        self.capture(event("future", "Starting 2027-03-01 I will live in Kyoto.", occurred_at=ts(5)))
        memory_id = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"][0]["memory_id"]
        with self.memory.store.reader() as view:
            everything = view.versions(self.core.owner_id, memory_id)
            all_events = view.version_events(self.core.owner_id, [row["version_id"] for row in everything])
            self.assertGreater(len(everything), 20)
            for moment in ("2026-01-02T00:00:00.000000Z", "2026-06-01T00:00:00.000000Z", "2026-10-01T00:00:00.000000Z",
                           "2027-02-28T23:59:59.000000Z", "2027-03-01T00:00:00.000000Z", "2028-01-01T00:00:00.000000Z"):
                open_versions = view.versions_open_at(self.core.owner_id, memory_id, moment)
                open_events = view.version_events(self.core.owner_id, [row["version_id"] for row in open_versions])
                full = resolve_effective_version(everything, all_events, valid_at=moment)
                fast = resolve_effective_version(open_versions, open_events, valid_at=moment)
                self.assertEqual(None if full is None else full["version_id"], None if fast is None else fast["version_id"], moment)
                self.assertLessEqual(len(open_versions), len(everything))
                at = parse_datetime(moment)
                full_next, fast_next = next_change_after(everything, all_events, at), next_change_after(open_versions, open_events, at)
                # Filtering may only drop change points of versions that can never take effect.
                if fast_next is not None:
                    self.assertGreaterEqual(fast_next, full_next)


class VersionEndMigrationTests(StoreTestCase):
    def test_store_without_version_ends_is_migrated_and_backfilled(self):
        import sqlite3

        for index, city in enumerate(["Lisbon", "Oslo", "Quito", "Tokyo"]):
            self.capture(event(f"m{index}", f"I live in {city}.", occurred_at=ts(1 + index)))
        memory_id = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"][0]["memory_id"]
        with self.memory.store.reader() as view:
            before = {row["version_id"]: row["ended_at"] for row in view.versions(self.core.owner_id, memory_id)}
        self.memory.close()
        connection = sqlite3.connect(os.path.join(self.path, "memory.sqlite3"))
        connection.execute("DROP INDEX memory_versions_open")
        connection.execute("ALTER TABLE memory_versions DROP COLUMN ended_at")
        connection.commit()
        connection.close()
        self.memory = self.open()
        with self.memory.store.reader() as view:
            after = {row["version_id"]: row["ended_at"] for row in view.versions(self.core.owner_id, memory_id)}
            self.assertIsNotNone(view.row("SELECT 1 FROM sqlite_master WHERE name = 'memory_versions_open'"))
        self.assertEqual(after, before)
        self.assertEqual(sum(1 for value in after.values() if value.startswith("9999")), 1)
        self.assertEqual([item["value"] for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"], ["Tokyo"])


class SupersededEvidenceTests(StoreTestCase):
    def test_corrected_wording_is_labelled_and_never_cited_as_current_support(self):
        self.capture(event("m1", "My favorite drink is tea.", occurred_at=ts(1)))
        memory_id = [item for item in self.memories("favorite drink") if item["predicate"] == "favorite:drink"][0]["memory_id"]
        self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "My favorite drink is mate."})
        items = self.recall("favorite drink tea mate")["items"]
        memory = [item for item in items if item.get("memory_id") == memory_id][0]
        self.assertEqual(memory["value"], "mate")
        roles = {citation["role"] for citation in memory["citations"]}
        self.assertIn("supported_earlier_version", roles)
        self.assertIn("support", roles)
        old = [item for item in items if item["type"] == "evidence" and "tea" in item["excerpt"]]
        self.assertTrue(old)
        self.assertIn("interpretation_superseded", old[0]["labels"])
        self.assertEqual(old[0]["superseded_in"], [memory_id])
        pack = self.memory.build_context(self.core, {"focus": "favorite drink tea", "max_tokens": 2000})
        for line in pack["prompt_text"].splitlines():
            if '"My favorite drink is tea."' in line:
                self.assertIn("superseded since", line)
        explained = self.memory.explain(self.owner, memory_id)
        self.assertEqual({source["role"] for source in explained["sources"] if "tea" in (source.get("excerpt") or "")}, {"supported_earlier_version"})

    def test_historical_recall_does_not_label_evidence_superseded(self):
        self.capture(event("m1", "My favorite drink is tea.", occurred_at=ts(1)))
        memory_id = [item for item in self.memories("favorite drink") if item["predicate"] == "favorite:drink"][0]["memory_id"]
        self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "My favorite drink is mate."})
        items = self.recall("favorite drink tea", valid_at=ts(2))["items"]
        for item in items:
            if item["type"] == "evidence":
                self.assertNotIn("interpretation_superseded", item["labels"])


class SemanticTests(StoreTestCase):
    embedder: FixtureEmbedder

    def make_providers(self) -> ProviderSet:
        self.embedder = FixtureEmbedder()
        return ProviderSet(embedding=self.embedder, semantic_relevance_floor=0.5)

    def test_a09_dense_retrieval_without_shared_keywords(self):
        self.capture(event("m1", "We decided to buy an automobile."), event("m2", "We decided to adopt a kitten."))
        result = self.recall("Did we pick a vehicle?", include_debug=True)
        memories = [item for item in result["items"] if item["type"] == "memory"]
        self.assertEqual(memories[0]["statement"], "We decided to buy an automobile")
        self.assertEqual(memories[0]["found_by"], ["semantic"])
        self.assertFalse(any("kitten" in item["statement"] for item in memories))

    def test_a24_embedding_model_change_uses_coherent_generation(self):
        self.capture(event("m1", "We decided to buy an automobile."))
        with self.memory.store.reader() as view:
            first = view.active_generation()["generation_id"]
        self.memory.close()
        self.embedder = FixtureEmbedder(model="fixture-concepts-v2")
        from memoripy.aiva import AivaConfig, AivaMemory
        from memoripy.repositories.sqlite import SQLiteStoreConfig

        self.memory = AivaMemory.open(self.path, config=AivaConfig(store=SQLiteStoreConfig(sqlite_policy="permissive")),
                                      providers=ProviderSet(embedding=self.embedder, semantic_relevance_floor=0.5))
        during = self.recall("Did we pick a vehicle?", include_debug=True)
        self.assertEqual(during["trace"]["semantic"], "degraded:reembedding_in_progress")
        self.memory.process_pending()
        with self.memory.store.reader() as view:
            generations = {row["generation_id"]: row["status"] for row in view.generations()}
            active = view.active_generation()["generation_id"]
            counts = {row["generation_id"]: row["n"] for row in view.rows("SELECT generation_id, count(*) AS n FROM embeddings GROUP BY generation_id")}
        self.assertNotEqual(active, first)
        self.assertEqual(generations[first], "retired")
        self.assertGreater(counts[active], 0)
        after = self.recall("Did we pick a vehicle?", include_debug=True)
        self.assertEqual(after["trace"]["semantic"], "ok")
        self.assertIn("semantic", after["items"][0]["found_by"])

    def test_warm_loads_partitions_before_the_first_query(self):
        self.capture(event("m1", "We decided to buy an automobile."))
        self.reopen()
        self.assertEqual(self.memory.vectors.stats()["full_loads"], 0)
        loaded = self.memory.warm()
        self.assertGreaterEqual(sum(loaded.values()), 2)
        loads = self.memory.vectors.stats()["full_loads"]
        self.recall("Did we pick a vehicle?")
        self.assertEqual(self.memory.vectors.stats()["full_loads"], loads)

    def test_reembedding_walks_the_store_once(self):
        self.capture(*[event(f"m{index}", f"I prefer layout variant {index} for the poster.") for index in range(60)])
        self.capture(*[event(f"n{index}", f"We decided to buy automobile number {index}.") for index in range(60)])
        with self.memory.store.reader() as view:
            items = view.scalar("SELECT count(*) FROM memories WHERE status = 'active'") + view.scalar("SELECT count(*) FROM evidence")
        self.memory.close()
        from memoripy.aiva import AivaConfig, AivaMemory
        from memoripy.repositories.sqlite import SQLiteStoreConfig

        self.embedder = FixtureEmbedder(model="fixture-concepts-v3")
        self.memory = AivaMemory.open(self.path, config=AivaConfig(store=SQLiteStoreConfig(sqlite_policy="permissive")),
                                      providers=ProviderSet(embedding=self.embedder, semantic_relevance_floor=0.5))
        self.memory.process_pending()
        with self.memory.store.reader() as view:
            active = view.active_generation()["generation_id"]
            embedded = view.scalar("SELECT count(*) FROM embeddings WHERE generation_id = ?", (active,))
            batches = view.scalar("SELECT count(*) FROM jobs WHERE kind = 'reembed' AND json_extract(input_json, '$.generation_id') = ?", (active,))
        self.assertEqual(embedded, items)
        self.assertLessEqual(batches, items // 64 + 2, "each batch continues from the previous one")

    def test_a24_a33_provider_unavailable_degrades_explicitly(self):
        self.capture(event("m1", "I live in Istanbul. We decided to buy an automobile."))
        memory_id = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"][0]["memory_id"]
        self.embedder.fail = True
        result = self.recall("Where do I live?", include_debug=True)
        self.assertEqual(result["trace"]["semantic"], "degraded:provider_unavailable")
        self.assertEqual([item["value"] for item in result["items"] if item["type"] == "memory"][0], "Istanbul")
        corrected = self.memory.correct(self.owner, {"memory_id": memory_id, "statement": "I live in Ankara"})
        self.assertEqual(corrected["memory"]["value"], "Ankara")
        receipt = self.capture(event("m2", "I prefer tea."))
        self.assertEqual(self.memory.capture_status(self.core, receipt["capture_id"])["memory_state"], "materialized")
        self.assertEqual(self.memory.health()["degraded"].get("embedding"), "unavailable")
        with self.memory.store.reader() as view:
            vectors = view.scalar("SELECT count(*) FROM embeddings e JOIN memories m ON m.rowid = e.item_rowid AND e.item_kind='memory' WHERE m.statement LIKE '%tea%'")
        self.assertEqual(vectors, 0, "no substitute vectors are written while the provider is down")


class IsolationTests(StoreTestCase):
    def test_a32_by_id_surfaces_have_the_same_isolation_as_search(self):
        receipt = self.capture(event("m1", "I live in Istanbul."))
        memory_id = [item for item in self.memories("Where do I live?") if item["predicate"] == "lives_in"][0]["memory_id"]
        bob = owner_authority("owner:bob")
        for call in (
            lambda: self.memory.inspect(bob, memory_id),
            lambda: self.memory.history(bob, memory_id),
            lambda: self.memory.explain(bob, memory_id),
            lambda: self.memory.correct(bob, {"memory_id": memory_id, "statement": "I live in Oslo"}),
            lambda: self.memory.suppress(bob, {"memory_ids": [memory_id]}),
            lambda: self.memory.erase_preview(bob, {"boundary": {"memory_ids": [memory_id]}}),
            lambda: self.memory.capture_status(bob, receipt["capture_id"]),
            lambda: self.memory.feedback(bob, {"kind": "success", "memory_ids": [memory_id]}),
            lambda: self.memory.update_working_set(bob, {"activity_id": "a", "add": [{"memory_id": memory_id}]}),
        ):
            with self.assertRaises(NotFoundError):
                call()
        exported = self.memory.export(bob)
        self.assertEqual(exported["memories"], [])
        self.assertEqual(exported["evidence"], [])
        self.assertEqual(self.memory.read_changes(bob)["signals"], [])
        debug = self.recall("Where do I live?", authority=bob, include_debug=True)
        self.assertNotIn(memory_id, str(debug))

    def test_project_restricted_caller_cannot_read_other_project_memory_by_id(self):
        self.capture(event("m1", "For this project, never publish drafts."), origin={"project_id": "secret"})
        memory_id = [item for item in self.memories("publish drafts", project_id="secret") if item["kind"] == "constraint"][0]["memory_id"]
        limited = CallerAuthority(principal_id="limited", owner_id=self.core.owner_id, capabilities=owner_authority().capabilities, projects=frozenset({"other"}))
        with self.assertRaises(NotFoundError):
            self.memory.inspect(limited, memory_id)


if __name__ == "__main__":
    unittest.main()
