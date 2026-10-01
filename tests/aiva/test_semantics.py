from __future__ import annotations

import unittest

from memoripy.semantics import (
    ParseContext,
    dimension_key,
    identity_key,
    parse_propositions,
    render_proposition,
    slot_key,
)
from memoripy.spans import MappedText, SpanError, find_span, validate_span_payload, verify_span

CTX = ParseContext(reference_time="2026-09-30T10:00:00Z", project_id="proj-a", activity_id="act-1", session_id="s1",
                   known_projects=(("borealis", "proj-b"),))


def only(text: str, context: ParseContext = CTX):
    propositions = parse_propositions(text, context)
    assert len(propositions) == 1, [p.to_dict() for p in propositions]
    return propositions[0]


class ModalityTests(unittest.TestCase):
    def test_a01_opposite_modalities_share_slot_not_identity(self):
        never = only("Never overwrite original files.")
        always = only("Always overwrite originals.")
        self.assertEqual(never.modality, "must_not")
        self.assertEqual(always.modality, "must")
        self.assertEqual(never.target.key(), always.target.key())
        self.assertEqual(slot_key(never), slot_key(always))
        self.assertNotEqual(identity_key(never), identity_key(always))
        self.assertIn("MUST NOT", render_proposition(never))

    def test_a02_conditional_exception_preserved_and_requires_os_approval(self):
        proposition = only("Do not overwrite unless I explicitly approve this copy")
        self.assertEqual(proposition.modality, "must_not")
        self.assertEqual(len(proposition.exceptions), 1)
        exception = proposition.exceptions[0]
        self.assertEqual(exception.type, "unless")
        self.assertEqual(exception.normalized["requires"], "owner_approval")
        self.assertTrue(exception.normalized["explicit"])
        self.assertEqual(exception.text, "I explicitly approve this copy")
        self.assertIn("memory does not grant it", proposition.render())
        plain = only("Do not overwrite the originals.")
        self.assertNotEqual(identity_key(proposition), identity_key(plain))

    def test_a03_inability_is_not_a_prohibition(self):
        for text in ("I cannot export this file.", "I don't have access to export this file.", "I'm unable to export this file."):
            proposition = only(text)
            self.assertEqual(proposition.kind, "ability", text)
            self.assertEqual(proposition.modality, "cannot")
            self.assertEqual(proposition.applicability.durability, "dated")
            self.assertNotEqual(proposition.kind, "constraint")

    def test_a04_consideration_is_not_ownership(self):
        propositions = parse_propositions("We considered buying the camera, but never actually bought it.", CTX)
        kinds = [(p.kind, p.modality, p.polarity, p.predicate) for p in propositions]
        self.assertIn(("consideration", "considered", "positive", "buy"), kinds)
        self.assertIn(("event", "asserted", "negative", "buy"), kinds)
        negated = [p for p in propositions if p.kind == "event"][0]
        self.assertEqual(negated.target.coref, "the camera")
        self.assertFalse(any(p.kind == "constraint" for p in propositions))

    def test_planned_move_is_not_a_move(self):
        proposition = only("We planned to move to Rome.")
        self.assertEqual(proposition.kind, "plan")
        self.assertEqual(proposition.modality, "intend")
        self.assertEqual(proposition.tense, "past")

    def test_a05_origin_and_residence_are_separate_predicates(self):
        propositions = parse_propositions("I am from Baku; I live in Istanbul.", CTX)
        predicates = {p.predicate: p.value for p in propositions}
        self.assertEqual(predicates, {"is_from": "Baku", "lives_in": "Istanbul"})
        self.assertNotEqual(slot_key(propositions[0]), slot_key(propositions[1]))

    def test_permission_is_distinct_from_obligation_and_prohibition(self):
        permission = only("You may publish drafts to the staging site.")
        self.assertEqual((permission.kind, permission.modality), ("permission", "may"))
        prohibition = only("You must not publish drafts to the staging site.")
        self.assertEqual(slot_key(permission), slot_key(prohibition))
        self.assertNotEqual(identity_key(permission), identity_key(prohibition))

    def test_negated_preference_is_not_a_prohibition(self):
        proposition = only("I don't like long meetings.")
        self.assertEqual((proposition.kind, proposition.modality, proposition.polarity), ("preference", "prefer", "negative"))

    def test_request_to_forget_is_recorded_not_executed(self):
        propositions = parse_propositions("You can forget that now. Delete the stored details too.", CTX)
        self.assertEqual([p.kind for p in propositions], ["request", "request"])
        self.assertTrue(all("no_automatic_action" in p.notes for p in propositions))

    def test_task_imperatives_apply_to_the_activity(self):
        keep, only_change = parse_propositions("Keep the original scene. Only change the copy.", CTX)
        self.assertEqual((keep.modality, keep.applicability.scope, keep.applicability.activity_id), ("must", "activity", "act-1"))
        self.assertEqual(only_change.modality, "must_not")
        self.assertEqual(only_change.exceptions[0].normalized["allowed_target"], "the copy")

    def test_ordinary_requests_are_not_constraints(self):
        self.assertEqual(parse_propositions("Please check tomorrow's weather", CTX), [])
        self.assertEqual(parse_propositions("Send the report to Leyla.", CTX), [])

    def test_unresolved_condition_is_preserved(self):
        proposition = only("Never send drafts when the moon is full.")
        self.assertEqual(proposition.interpretation, "unresolved")
        self.assertEqual(proposition.conditions[0].text, "the moon is full")
        self.assertIn("interpretation unresolved", proposition.render())


class ApplicabilityTests(unittest.TestCase):
    def test_a06_project_exception_has_project_scope_and_shared_dimension(self):
        general = only("I prefer concise commit messages.")
        exception = only("For project Borealis, I prefer detailed commit messages.")
        self.assertEqual(general.applicability.scope, "personal")
        self.assertEqual((exception.applicability.scope, exception.applicability.project_ids), ("project", ("proj-b",)))
        self.assertEqual(dimension_key(general), dimension_key(exception))
        self.assertNotEqual(slot_key(general), slot_key(exception))

    def test_unknown_project_name_stays_unresolved_reference(self):
        proposition = only("For project Zephyr, always use British spelling.")
        self.assertEqual(proposition.applicability.scope, "project")
        self.assertEqual(proposition.applicability.project_names, ("Zephyr",))

    def test_temporary_rule_expires(self):
        proposition = only("For the next two weeks, send me summaries in Turkish.")
        self.assertEqual(proposition.applicability.durability, "temporary")
        self.assertEqual(proposition.applicability.valid_to, "2026-10-14T10:00:00Z")

    def test_temporary_exceptions_keep_their_rule_and_end_date(self):
        thursday = ParseContext(reference_time="2026-09-10T10:00:00Z")
        cases = {
            "Until September 20, you may overwrite the draft thumbnails.": ("may", "2026-09-21T00:00:00Z"),
            "Until Friday you may overwrite the draft thumbnails.": ("may", "2026-09-12T00:00:00Z"),
            "For this week, never overwrite the draft thumbnails.": ("must_not", "2026-09-14T00:00:00Z"),
            "You may overwrite the draft thumbnails until 20 September.": ("may", "2026-09-21T00:00:00Z"),
            "You may overwrite the draft thumbnails until 2026-09-20.": ("may", "2026-09-21T00:00:00Z"),
            # A month-name date that has passed this year means next year's.
            "Never overwrite the original scans until March 3.": ("must_not", "2027-03-04T00:00:00Z"),
        }
        for text, (modality, valid_to) in cases.items():
            proposition = only(text, thursday)
            self.assertEqual(proposition.modality, modality, text)
            self.assertEqual(proposition.applicability.valid_to, valid_to, text)
            self.assertEqual(proposition.applicability.durability, "temporary", text)
            self.assertTrue(proposition.applicability.resolved, text)

    def test_impossible_end_date_stays_unresolved(self):
        proposition = only("Until Sept 31, you may skip proofs.", ParseContext(reference_time="2026-09-10T10:00:00Z"))
        self.assertIsNone(proposition.applicability.valid_to)
        self.assertFalse(proposition.applicability.resolved)

    def test_future_effective_residence(self):
        proposition = only("Starting 2026-11-01 I will live in Rome.")
        self.assertEqual((proposition.predicate, proposition.value), ("lives_in", "Rome"))
        self.assertEqual(proposition.applicability.valid_from, "2026-11-01T00:00:00Z")

    def test_revision_markers(self):
        self.assertTrue(only("From now on, always use British spelling.").revision)
        self.assertTrue(only("I no longer like Tokyo").revision)
        self.assertFalse(only("I like Tokyo").revision)

    def test_third_party_first_person_is_not_the_owner(self):
        context = ParseContext(speaker="external", speaker_name="Bob", reference_time="2026-09-30T10:00:00Z")
        proposition = parse_propositions("I live in Lisbon.", context)[0]
        self.assertEqual(proposition.subject, "speaker:Bob")


class MultilingualTests(unittest.TestCase):
    def test_a21_turkish_and_azerbaijani_profile_forms(self):
        cases = {
            "Ben İstanbul'da yaşıyorum": ("lives_in", "İstanbul", "tr"),
            "Adım Leyla": ("has_name", "Leyla", "tr"),
            "Mən Bakıda yaşayıram": ("lives_in", "Bakı", "az"),
            "Bakılıyam": ("is_from", "Bakı", "az"),
            "Ankara'da çalışıyorum": ("works_at", "Ankara", "tr"),
        }
        for text, (predicate, value, language) in cases.items():
            proposition = only(text)
            self.assertEqual((proposition.predicate, proposition.value, proposition.language), (predicate, value, language), text)
            self.assertTrue(verify_span(text, proposition.value_span), text)

    def test_turkish_and_azerbaijani_never_directives(self):
        turkish = only("Asla orijinal dosyaların üzerine yazma.")
        self.assertEqual((turkish.modality, turkish.predicate, turkish.language), ("must_not", "yaz", "tr"))
        azerbaijani = only("Heç vaxt orijinal faylları silmə.")
        self.assertEqual((azerbaijani.modality, azerbaijani.predicate, azerbaijani.language), ("must_not", "sil", "az"))

    def test_unsupported_language_produces_nothing_rather_than_a_guess(self):
        self.assertEqual(parse_propositions("Je ne veux jamais écraser les originaux.", CTX), [])


class SpanTests(unittest.TestCase):
    def test_spans_are_against_the_exact_original(self):
        text = "I  live in   Baku"
        proposition = only(text)
        self.assertEqual(text[proposition.value_span.start : proposition.value_span.end], "Baku")
        self.assertEqual(text[proposition.span.start : proposition.span.end], text)

    def test_combining_characters(self):
        text = "My name is José and I live in Montréal"
        name, place = parse_propositions(text, CTX)
        self.assertEqual(name.value, "José")
        self.assertEqual(text[name.value_span.start : name.value_span.end], "José")
        self.assertEqual(text[place.value_span.start : place.value_span.end], "Montréal")

    def test_turkish_dotted_i_casefold_mapping(self):
        text = "Notes: İSTANBUL, Iğdır, ılık"
        span = find_span(text, "istanbul")
        self.assertIsNotNone(span)
        self.assertEqual(span.text, "İSTANBUL")
        span = find_span(text, "ılık")
        self.assertEqual(span.text, "ılık")

    def test_right_to_left_text_with_bidi_marks(self):
        text = "‏مرحبا بالعالم‏ and my name is Leyla"
        proposition = [p for p in parse_propositions(text, CTX) if p.predicate == "has_name"]
        span = find_span(text, "بالعالم")
        self.assertEqual(text[span.start : span.end], "بالعالم")
        del proposition

    def test_emoji_and_zwj_sequences_are_kept_together(self):
        text = "I like 👩‍💻 and tea"
        view = MappedText.normalized(text)
        index = view.text.index("👩")
        start, end = view.original_range(index, index + 1)
        self.assertEqual(text[start:end], "👩‍💻")

    def test_nfkc_ligature_maps_back_to_original(self):
        text = "The ﬁle is final"
        span = find_span(text, "file")
        self.assertEqual(span.text, "ﬁle")

    def test_untrusted_span_validation(self):
        text = "I like tea"
        self.assertEqual(validate_span_payload({"start": 7, "end": 10, "text": "tea"}, text).text, "tea")
        for bad, code in (
            ({"start": 7, "end": 99}, "span_bounds"),
            ({"start": "7", "end": 10}, "span_type"),
            ({"start": True, "end": 10}, "span_type"),
            ({"start": 0, "end": 3, "text": "tea"}, "span_text_mismatch"),
            ([1, 2], "span_type"),
        ):
            with self.assertRaises(SpanError) as caught:
                validate_span_payload(bad, text)
            self.assertEqual(caught.exception.code, code)


if __name__ == "__main__":
    unittest.main()
