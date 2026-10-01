"""Property-based tests (Hypothesis).

Hand-written examples cover named scenarios; these properties search for
counterexamples across generated inputs: Unicode offsets, semantic
qualifiers, scope isolation, temporal intervals, and interleavings of
capture, correction, and erasure.
"""

from __future__ import annotations

import os
import shutil
import unittest
from datetime import datetime, timedelta, timezone

try:
    from hypothesis import HealthCheck, assume, example, given, settings
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover - hypothesis is a dev extra
    raise unittest.SkipTest("hypothesis is not installed (pip install -e '.[dev]')") from None

from memoripy.aiva import AivaConfig, AivaMemory, CallerAuthority
from memoripy.aiva.memories import resolve_effective_version
from memoripy.repositories.sqlite import SQLiteStoreConfig
from memoripy.semantics import identity_key, parse_propositions, slot_key
from memoripy.spans import MappedText, find_span, validate_span_payload, verify_span

from .helpers import short_tempdir

# AIVA_PROPERTY_EXAMPLES raises the search budget for longer runs; the
# store-backed properties use a fifth of it because each example opens a store.
EXAMPLES = int(os.environ.get("AIVA_PROPERTY_EXAMPLES", "60"))
_CHECKS = [HealthCheck.too_slow, HealthCheck.function_scoped_fixture]
PROFILE = settings(max_examples=EXAMPLES, deadline=None, suppress_health_check=_CHECKS)
STORE_PROFILE = settings(max_examples=max(4, EXAMPLES // 5), deadline=None, suppress_health_check=_CHECKS)

ALPHABET = st.sampled_from(
    list("abcdefghijklmnopqrstuvwxyz ABCXYZ .,;")
    + list("çğıöşüÇĞİÖŞÜəƏ")
    + ["é", "ä", "‏", " ", "ﬁ", "👩‍💻", "مرحبا", "שלום", "\t", "\n"]
)
TEXT = st.lists(ALPHABET, min_size=1, max_size=40).map("".join)


def fold(text: str) -> str:
    return MappedText.normalized(text).casefolded().text


class SpanProperties(unittest.TestCase):
    @PROFILE
    @given(prefix=TEXT, needle=TEXT, suffix=TEXT)
    def test_found_span_maps_back_to_the_original(self, prefix, needle, suffix):
        folded_needle = fold(needle)
        assume(folded_needle.strip())
        original = prefix + needle + suffix
        span = find_span(original, needle)
        # The needle is present verbatim, so a span must be found; it may be
        # an earlier occurrence, but it must cite text that folds exactly to
        # the needle.
        self.assertIsNotNone(span)
        self.assertEqual(original[span.start : span.end], span.text)
        self.assertEqual(fold(span.text), folded_needle)

    @PROFILE
    @given(prefix=TEXT, needle=TEXT, suffix=TEXT)
    def test_validated_payload_round_trips(self, prefix, needle, suffix):
        original = prefix + needle + suffix
        start, end = len(prefix), len(prefix) + len(needle)
        span = validate_span_payload({"start": start, "end": end, "text": needle}, original)
        self.assertEqual(span.to_dict()["text"], needle)
        self.assertTrue(verify_span(original, span))

    @PROFILE
    @given(text=TEXT)
    def test_offset_map_is_monotonic_and_in_bounds(self, text):
        view = MappedText.normalized(text).casefolded()
        previous = 0
        for index in range(len(view.text)):
            start, end = view.original_range(index, index + 1)
            self.assertLessEqual(0, start)
            self.assertLess(start, end)
            self.assertLessEqual(end, len(text))
            self.assertGreaterEqual(start, previous)
            previous = start


VERBS = ["overwrite", "delete", "publish", "send", "rename", "share", "export", "archive"]
ADJECTIVES = ["original", "draft", "final", "shared", "old", "raw"]
NOUNS = ["files", "images", "reports", "videos", "invoices", "notes"]
PREFIXES = {
    "must_not": ["Never", "Do not", "Please don't", "You must not", "Please never"],
    "must": ["Always", "Make sure to", "You must always", "Please always"],
    "may": ["You may", "Feel free to", "It's okay to"],
}


class QualifierProperties(unittest.TestCase):
    @PROFILE
    @given(
        modality=st.sampled_from(sorted(PREFIXES)),
        prefix_index=st.integers(0, 4),
        verb=st.sampled_from(VERBS),
        adjective=st.sampled_from(ADJECTIVES),
        noun=st.sampled_from(NOUNS),
        exception=st.sampled_from([None, "unless I explicitly approve it", "except the backup copy"]),
    )
    def test_modality_and_exceptions_survive_parsing(self, modality, prefix_index, verb, adjective, noun, exception):
        prefix = PREFIXES[modality][prefix_index % len(PREFIXES[modality])]
        text = f"{prefix} {verb} the {adjective} {noun}" + (f" {exception}" if exception else "") + "."
        parsed = parse_propositions(text)
        self.assertEqual(len(parsed), 1, text)
        proposition = parsed[0]
        self.assertEqual(proposition.modality, modality, text)
        self.assertEqual(proposition.predicate, verb, text)
        if exception:
            self.assertEqual(len(proposition.exceptions), 1, text)
        opposite = {"must": "Never", "must_not": "Always", "may": "Never"}[modality]
        other = parse_propositions(f"{opposite} {verb} the {adjective} {noun}.")[0]
        # Opposite modalities compete for the same slot but never share an identity.
        self.assertEqual(slot_key(other), slot_key(proposition))
        self.assertNotEqual(identity_key(other), identity_key(proposition))


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


class TemporalProperties(unittest.TestCase):
    @PROFILE
    @given(
        versions=st.lists(
            st.tuples(st.integers(0, 100), st.one_of(st.none(), st.integers(1, 60)), st.integers(0, 100), st.sampled_from([None, "closed", "retracted"]), st.integers(0, 100)),
            min_size=1,
            max_size=6,
        ),
        valid_day=st.integers(0, 200),
        known_day=st.one_of(st.none(), st.integers(0, 200)),
    )
    def test_effective_version_matches_oracle(self, versions, valid_day, known_day):
        rows, events = [], []
        for seq, (start, length, recorded, event, event_day) in enumerate(versions, start=1):
            rows.append(
                {
                    "version_id": f"v{seq}",
                    "seq": seq,
                    "action": "assert",
                    "erased": 0,
                    "valid_from": _iso(BASE + timedelta(days=start)),
                    "valid_to": None if length is None else _iso(BASE + timedelta(days=start + length)),
                    "recorded_at": _iso(BASE + timedelta(days=recorded)),
                }
            )
            if event:
                events.append(
                    {
                        "version_id": f"v{seq}",
                        "event": event,
                        "effective_at": _iso(BASE + timedelta(days=event_day)) if event == "closed" else None,
                        "recorded_at": _iso(BASE + timedelta(days=max(recorded, event_day))),
                    }
                )
        valid_at = BASE + timedelta(days=valid_day, hours=12)
        known_at = None if known_day is None else BASE + timedelta(days=known_day, hours=12)
        chosen = resolve_effective_version(rows, events, valid_at=valid_at, known_at=known_at)

        def visible(row):
            if known_at is not None and datetime.fromisoformat(row["recorded_at"].replace("Z", "+00:00")) > known_at:
                return False
            start = datetime.fromisoformat(row["valid_from"].replace("Z", "+00:00"))
            ends = []
            if row["valid_to"]:
                ends.append(datetime.fromisoformat(row["valid_to"].replace("Z", "+00:00")))
            for event in events:
                if event["version_id"] != row["version_id"]:
                    continue
                if known_at is not None and datetime.fromisoformat(event["recorded_at"].replace("Z", "+00:00")) > known_at:
                    continue
                if event["event"] == "retracted":
                    return False
                if event["event"] == "closed":
                    ends.append(datetime.fromisoformat(event["effective_at"].replace("Z", "+00:00")))
            return start <= valid_at and (not ends or valid_at < min(ends))

        candidates = [row for row in rows if visible(row)]
        expected = max(candidates, key=lambda row: (row["valid_from"], row["seq"])) if candidates else None
        self.assertEqual(None if chosen is None else chosen["version_id"], None if expected is None else expected["version_id"])


class StoreProperties(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = short_tempdir("aivap-")
        self.memory = AivaMemory.open(os.path.join(self.dir, "s"), config=AivaConfig(store=SQLiteStoreConfig(sqlite_policy="permissive", synchronous="NORMAL")))
        self.counter = 0

    def tearDown(self) -> None:
        self.memory.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def next_id(self) -> str:
        self.counter += 1
        return f"e{self.counter}"

    @STORE_PROFILE
    @given(
        facts=st.lists(
            st.tuples(st.sampled_from(["alice", "bob"]), st.sampled_from([None, "p1", "p2"]), st.sampled_from(["Lisbon", "Tokyo", "Oslo", "Quito"])),
            min_size=1,
            max_size=6,
        ),
        reader=st.sampled_from(["alice", "bob"]),
        allowed=st.sampled_from([None, ("p1",), ("p2",)]),
    )
    def test_recall_never_crosses_owner_or_unauthorized_project(self, facts, reader, allowed):
        run = self.next_id()
        for owner, project, city in facts:
            authority = CallerAuthority.conversation_core(f"{run}:{owner}")
            origin = {"project_id": project} if project else {}
            text = f"For this project, my favorite city is {city}." if project else f"My favorite city is {city}."
            self.memory.capture(authority, {"events": [{"source_event_id": self.next_id(), "source_class": "owner_message",
                                                         "content": text, "occurred_at": "2026-09-01T10:00:00Z"}], "origin": origin})
        self.memory.process_pending()
        authority = CallerAuthority.conversation_core(f"{run}:{reader}", projects=allowed)
        project = allowed[0] if allowed else None
        result = self.memory.recall(authority, {"query": "favorite city", "project_id": project} if project else {"query": "favorite city"})
        allowed_cities = {
            city
            for owner, fact_project, city in facts
            if owner == reader and (fact_project is None or allowed is None or fact_project in allowed)
        }
        for item in result["items"]:
            text = item.get("statement") or item.get("excerpt") or ""
            mentioned = {city for _, _, city in facts if city in text}
            self.assertTrue(mentioned <= allowed_cities, (item, allowed_cities))

    @STORE_PROFILE
    @given(operations=st.lists(st.sampled_from(["capture", "correct", "erase", "process"]), min_size=2, max_size=10))
    @example(operations=["capture", "process", "correct", "capture", "process", "erase", "capture", "process"])
    def test_interleavings_preserve_corrections_and_erasures(self, operations):
        run = self.next_id()
        owner = CallerAuthority.owner_console(f"{run}:owner")
        erased_tokens: set[str] = set()
        corrected_value = None
        revisions = []
        for index, operation in enumerate(operations):
            if operation == "capture":
                token = f"Drink{run}{index}x"
                self.memory.capture(owner, {"events": [{"source_event_id": self.next_id(), "source_class": "owner_message",
                                                         "content": f"My favorite drink is {token}.",
                                                         "occurred_at": _iso(BASE + timedelta(days=index))}]})
            elif operation == "process":
                self.memory.process_pending()
            else:
                current = [item for item in self.memory.recall(owner, {"query": "favorite drink"})["items"]
                           if item["type"] == "memory" and item.get("predicate") == "favorite:drink"]
                if not current:
                    continue
                memory_id = current[0]["memory_id"]
                if operation == "correct":
                    corrected_value = f"Corrected{run}{index}y"
                    self.memory.correct(owner, {"memory_id": memory_id, "statement": f"My favorite drink is {corrected_value}."})
                else:
                    history = self.memory.history(owner, memory_id)
                    erased_tokens.update(version["statement"].split()[-1] for version in history["versions"] if not version.get("erased"))
                    preview = self.memory.erase_preview(owner, {"boundary": {"memory_ids": [memory_id]}, "shared_evidence": "whole_source"})
                    self.memory.erase_commit(owner, preview["request_id"], preview["digest"])
                    corrected_value = None
            state = self.memory.recall(owner, {"query": "favorite drink"})
            revisions.append(state["revision"])
            text = str(state) + str(self.memory.export(owner))
            for token in erased_tokens:
                self.assertNotIn(token, text, "erased content resurfaced")
            if corrected_value is not None and operation == "correct":
                values = [item.get("value") for item in state["items"] if item["type"] == "memory" and item.get("predicate") == "favorite:drink"]
                self.assertEqual(values, [corrected_value])
        self.memory.process_pending()
        final = str(self.memory.recall(owner, {"query": "favorite drink"})) + str(self.memory.export(owner))
        for token in erased_tokens:
            self.assertNotIn(token, final)
        self.assertEqual(revisions, sorted(revisions))


if __name__ == "__main__":
    unittest.main()
