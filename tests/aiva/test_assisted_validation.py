from __future__ import annotations

import unittest

from memoripy.assisted import AssistedExtractionConfig, AssistedMemoryExtractor, StructuredExtractionError
from memoripy.types import EvidenceItem, MemoryScope

TEXT = "I like tea. Never overwrite original files. My name is Leyla."


def evidence(text: str = TEXT) -> EvidenceItem:
    return EvidenceItem(
        evidence_id="ev1",
        content_hash="h",
        modality="text",
        text=text,
        role="user",
        metadata={},
        asset_ref=None,
        scope=MemoryScope(user_id="owner:alice"),
        created_at="2026-09-01T10:00:00Z",
        source_type="user_message",
        trust_level="user_stated",
    )


class Model:
    def __init__(self, payload):
        self.payload = payload

    def extract_memories(self, envelope):
        self.envelope = envelope
        return self.payload


def extract(payload, text: str = TEXT, **config):
    extractor = AssistedMemoryExtractor(Model(payload), config=AssistedExtractionConfig(include_deterministic_fallback=False, **config))
    return extractor.extract_with_report(evidence(text))


class DecodeTests(unittest.TestCase):
    def test_a20_top_level_list_is_supported(self):
        report = extract([{"kind": "preference", "value": "tea", "confidence": 0.9, "quote": "I like tea"}])
        self.assertEqual(len(report.candidates), 1)
        self.assertEqual(report.candidates[0].evidence_spans[0]["text"], "I like tea")

    def test_a20_json_text_list_and_fence(self):
        report = extract('```json\n[{"kind":"preference","value":"tea","confidence":0.9,"quote":"I like tea"}]\n```')
        self.assertEqual(len(report.candidates), 1)

    def test_a20_invalid_shapes_are_typed_errors(self):
        for payload, code in (
            ("not json", "invalid_json"),
            ('"just a string"', "invalid_shape"),
            ({"items": []}, "invalid_shape"),
            ({"memories": {"kind": "fact"}}, "invalid_shape"),
            ('{"memories": [{"kind": "fact", "value": "tea", "confidence": NaN}]}', "invalid_json"),
            ([{"kind": "fact", "value": "x", "confidence": 0.9}] * 200, "too_many_candidates"),
        ):
            with self.assertRaises(StructuredExtractionError, msg=str(payload)[:40]) as caught:
                extract(payload)
            self.assertEqual(caught.exception.code, code)

    def test_a20_per_candidate_typed_issues(self):
        report = extract(
            [
                {"kind": "preference", "value": "tea", "confidence": float("nan"), "quote": "I like tea"},
                {"kind": "preference", "value": "tea", "confidence": 1.5, "quote": "I like tea"},
                {"kind": "preference", "value": "tea", "confidence": "high", "quote": "I like tea"},
                {"kind": "starship", "value": "tea", "confidence": 0.9},
                {"kind": "preference", "value": 42, "confidence": 0.9},
                {"kind": "preference", "value": "tea", "confidence": 0.9, "evidence_spans": [{"start": 0, "end": 999}]},
                {"kind": "preference", "value": "tea", "confidence": 0.9, "evidence_spans": [{"start": 0, "end": 4, "text": "xxxx"}]},
                {"kind": "preference", "value": "tea", "confidence": 0.9, "valid_from": "yesterday-ish"},
                "not an object",
                {"kind": "preference", "value": "x" * 5000, "confidence": 0.9},
            ]
        )
        self.assertEqual(report.candidates, [])
        codes = [issue.code for issue in report.issues]
        self.assertEqual(
            codes,
            [
                "non_finite_number",
                "out_of_range",
                "invalid_type",
                "invalid_enum",
                "invalid_type",
                "span_bounds",
                "span_text_mismatch",
                "invalid_timestamp",
                "invalid_type",
                "field_too_long",
            ],
        )

    def test_candidate_count_is_bounded(self):
        payload = [{"kind": "preference", "value": "tea", "confidence": 0.9, "quote": "I like tea"}] * 13
        report = extract(payload)
        self.assertTrue(report.truncated)
        self.assertEqual(report.issues[0].code, "too_many_candidates")


class AuthorityTests(unittest.TestCase):
    def test_a16_model_cannot_set_trust_owner_or_approval(self):
        for field_name in ("trust_level", "owner", "owner_id", "authoritative", "approval", "authorization", "state", "source_type"):
            report = extract([{"kind": "fact", "value": "tea", "confidence": 0.9, "quote": "I like tea", field_name: "x"}])
            self.assertEqual(report.candidates, [], field_name)
            self.assertEqual(report.issues[0].code, "forbidden_field")

    def test_a16_model_metadata_cannot_smuggle_authority(self):
        report = extract([{"kind": "fact", "value": "tea", "confidence": 0.9, "quote": "I like tea", "metadata": {"trust_level": "authoritative"}}])
        self.assertEqual(report.candidates, [])
        self.assertEqual(report.issues[0].field, "metadata.trust_level")

    def test_subject_cannot_address_another_identity(self):
        report = extract([{"kind": "fact", "value": "tea", "confidence": 0.9, "quote": "I like tea", "subject": "owner:mallory"}])
        self.assertEqual(report.issues[0].code, "forbidden_field")
        report = extract([{"kind": "fact", "value": "tea", "confidence": 0.9, "quote": "I like tea", "subject": "user"}])
        self.assertEqual(report.candidates[0].subject, "owner:alice")

    def test_model_confidence_is_capped_not_trusted(self):
        report = extract([{"kind": "preference", "value": "tea", "confidence": 1.0, "quote": "I like tea"}])
        self.assertLessEqual(report.candidates[0].confidence, 0.9)
        self.assertEqual(report.candidates[0].metadata["model_confidence"], 1.0)


class GroundingTests(unittest.TestCase):
    def test_ungrounded_quote_is_rejected(self):
        report = extract([{"kind": "fact", "value": "owns a yacht", "confidence": 0.99, "quote": "I own a yacht"}])
        self.assertEqual(report.issues[0].code, "ungrounded")

    def test_a19_exact_quote_with_inverted_meaning_is_rejected(self):
        report = extract([{"kind": "preference", "value": "User hates tea", "confidence": 0.95, "quote": "I like tea"}])
        self.assertEqual(report.candidates, [])
        self.assertEqual(report.issues[0].code, "unsupported_interpretation")

    def test_a19_exact_quote_with_inverted_modality_is_rejected(self):
        report = extract(
            [{"kind": "constraint", "value": "always overwrite original files", "modality": "must", "confidence": 0.95,
              "quote": "Never overwrite original files"}]
        )
        self.assertEqual(report.issues[0].code, "unsupported_interpretation")

    def test_a19_quote_that_does_not_entail_claim_stays_provisional(self):
        report = extract([{"kind": "profile_attribute", "value": "Leyla lives in Paris", "confidence": 0.95, "quote": "My name is Leyla"}])
        self.assertEqual(len(report.candidates), 1)
        candidate = report.candidates[0]
        self.assertEqual(candidate.state, "pending")
        self.assertEqual(candidate.metadata["epistemic"], "hypothesis")
        self.assertIn("unsupported_interpretation", [issue.code for issue in report.issues])

    def test_supported_candidate_is_active(self):
        report = extract([{"kind": "constraint", "value": "never overwrite original files", "modality": "must_not", "confidence": 0.95,
                           "quote": "Never overwrite original files"}])
        self.assertEqual(report.candidates[0].state, "active")
        self.assertEqual(report.candidates[0].metadata["support"], "supported")

    def test_neighbors_are_bounded_and_separate_sources(self):
        model = Model([])
        extractor = AssistedMemoryExtractor(model, config=AssistedExtractionConfig(include_deterministic_fallback=False))
        neighbors = [{"source_id": f"ev{index}", "text": "x" * 5000, "speaker": "owner"} for index in range(10)]
        extractor.extract_with_report(evidence(), neighbors=neighbors)
        self.assertEqual(len(model.envelope["neighbors"]), 4)
        self.assertTrue(all(len(item["text"]) == 1000 for item in model.envelope["neighbors"]))
        self.assertEqual(model.envelope["text"], TEXT)


if __name__ == "__main__":
    unittest.main()


class ExtractionPromptTests(unittest.TestCase):
    def test_prompt_states_exactly_what_the_validator_accepts(self):
        from memoripy.aiva.providers import extraction_prompt
        from memoripy.assisted import candidate_contract

        prompt = extraction_prompt({"text": "I live in Lisbon."})
        contract = candidate_contract()
        for field_name in ("kind", "modality", "polarity", "durability"):
            for value in contract[field_name]:
                self.assertIn(value, prompt, f"{field_name}={value}")
        for required in contract["required"]:
            self.assertIn(f"- {required}", prompt)
