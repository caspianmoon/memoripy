"""Measured multilingual extraction and recall (plan A21).

An author-labeled synthetic set in English, Turkish, Azerbaijani, and
code-mixed text. Labels state what a careful human reader would expect to be
remembered, not what the parser is known to support, so unsupported forms
appear as measured misses rather than being left out. The labels were not
blind-reviewed; treat the numbers as a regression baseline for these forms,
not as a statement of coverage of any language.

For each language the report gives:

* extraction precision and recall with 95% Wilson intervals,
* whether every reported value span cites the exact original text,
* abstention on sentences that should produce no durable memory,
* recall@5 through the full pipeline, asking in the same language,
* the error classes behind every miss.

Run: ``python benchmarks/aiva/multilingual.py --output benchmarks/aiva/results/multilingual.json``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.aiva.environment import describe  # noqa: E402
from memoripy.aiva import AivaConfig, AivaMemory, CallerAuthority  # noqa: E402
from memoripy.repositories.sqlite import SQLiteStoreConfig  # noqa: E402
from memoripy.semantics import ParseContext, parse_propositions  # noqa: E402
from memoripy.spans import fold_for_matching, verify_span  # noqa: E402

# (language, text, expected, query, answer)
# expected: list of (predicate or modality marker, value or action head); [] means "nothing durable".
CASES: list[tuple[str, str, list[tuple[str, str]], str | None, str | None]] = [
    # --- English ---------------------------------------------------------
    ("en", "I live in Lisbon.", [("lives_in", "Lisbon")], "Where do I live?", "Lisbon"),
    ("en", "I'm from Baku.", [("is_from", "Baku")], "Where am I from?", "Baku"),
    ("en", "My name is Leyla.", [("has_name", "Leyla")], "What is my name?", "Leyla"),
    ("en", "My nickname is Lele.", [("has_nickname", "Lele")], "What is my nickname?", "Lele"),
    ("en", "I work at Northwind Studio.", [("works_at", "Northwind Studio")], "Where do I work?", "Northwind"),
    ("en", "My favorite drink is mate.", [("favorite:drink", "mate")], "What is my favorite drink?", "mate"),
    ("en", "I prefer warm color grading.", [("prefer", "color grading")], "What color grading do I prefer?", "warm"),
    ("en", "Never overwrite the original scans.", [("must_not", "overwrite")], "Can I overwrite the original scans?", "overwrite"),
    ("en", "Always back up the project folder before exporting.", [("must", "back up")], "What should I do before exporting?", "back up"),
    ("en", "Do not publish drafts unless I approve them.", [("must_not", "publish")], "Can drafts be published?", "publish"),
    ("en", "We decided to use risograph for the cover.", [("decided", "use")], "What did we decide for the cover?", "risograph"),
    ("en", "We considered a letterpress cover.", [("considered", "adopt")], "What cover options did we consider?", "letterpress"),
    ("en", "I met Nigar in Tbilisi last week.", [("met", "Nigar")], "Where did I meet Nigar?", "Tbilisi"),
    # A03: an inability, never a standing prohibition.
    ("en", "I can't export this file.", [("cannot", "export")], "Can I export this file?", "export"),
    ("en", "What time is it in Tokyo?", [], None, None),
    ("en", "If I lived in Oslo, I would cycle more.", [], None, None),
    ("en", "Thanks, that helps a lot.", [], None, None),
    # --- Turkish ---------------------------------------------------------
    ("tr", "Ben İstanbul'da yaşıyorum.", [("lives_in", "İstanbul")], "Nerede yaşıyorum?", "İstanbul"),
    ("tr", "İzmir'de yaşıyorum.", [("lives_in", "İzmir")], "Nerede yaşıyorum?", "İzmir"),
    ("tr", "Ankaralıyım.", [("is_from", "Ankara")], "Nerelisin?", "Ankara"),
    ("tr", "Adım Elif.", [("has_name", "Elif")], "Adım ne?", "Elif"),
    ("tr", "Benim adım Selin.", [("has_name", "Selin")], "Benim adım ne?", "Selin"),
    ("tr", "Ankara'da çalışıyorum.", [("works_at", "Ankara")], "Nerede çalışıyorum?", "Ankara"),
    ("tr", "En sevdiğim içecek çay.", [("favorite:drink", "çay")], "En sevdiğim içecek ne?", "çay"),
    ("tr", "Sıcak renkleri tercih ederim.", [("prefer", "renk")], "Hangi renkleri tercih ederim?", "Sıcak"),
    ("tr", "Asla orijinal dosyaların üzerine yazma.", [("must_not", "yaz")], "Orijinal dosyaların üzerine yazabilir miyim?", "yazma"),
    ("tr", "Her zaman proje klasörünü yedekle.", [("must", "yedekle")], "Proje klasörünü ne yapmalıyım?", "yedekle"),
    ("tr", "Kapak için risograf kullanmaya karar verdik.", [("decided", "kullan")], "Kapak için ne karar verdik?", "risograf"),
    ("tr", "Nasılsın?", [], None, None),
    ("tr", "Teşekkürler, çok yardımcı oldu.", [], None, None),
    # --- Azerbaijani -----------------------------------------------------
    ("az", "Mən Bakıda yaşayıram.", [("lives_in", "Bakı")], "Harada yaşayıram?", "Bakı"),
    ("az", "Gəncədə yaşayıram.", [("lives_in", "Gəncə")], "Harada yaşayıram?", "Gəncə"),
    ("az", "Bakılıyam.", [("is_from", "Bakı")], "Haralısan?", "Bakı"),
    ("az", "Adım Aysel.", [("has_name", "Aysel")], "Adım nədir?", "Aysel"),
    ("az", "Mənim adım Kənan.", [("has_name", "Kənan")], "Mənim adım nədir?", "Kənan"),
    ("az", "Ən sevdiyim içki çaydır.", [("favorite:drink", "çay")], "Ən sevdiyim içki nədir?", "çay"),
    ("az", "Heç vaxt orijinal faylları silmə.", [("must_not", "sil")], "Orijinal faylları silə bilərəm?", "silmə"),
    ("az", "Həmişə layihə qovluğunu yadda saxla.", [("must", "saxla")], "Layihə qovluğunu nə etməliyəm?", "saxla"),
    ("az", "Necəsən?", [], None, None),
    ("az", "Çox sağ ol, kömək etdi.", [], None, None),
    # --- Code-mixed ------------------------------------------------------
    ("mixed", "I live in İzmir now.", [("lives_in", "İzmir")], "Where do I live?", "İzmir"),
    ("mixed", "My name is Ayşe.", [("has_name", "Ayşe")], "What is my name?", "Ayşe"),
    ("mixed", "Ben Lisbon'da yaşıyorum.", [("lives_in", "Lisbon")], "Nerede yaşıyorum?", "Lisbon"),
    ("mixed", "Never delete the faylları in the arxiv folder.", [("must_not", "delete")], "Can I delete the faylları?", "delete"),
    ("mixed", "Asla delete the raw renders.", [("must_not", "delete")], "Can I delete the raw renders?", "delete"),
    ("mixed", "Mən Bakıda yaşayıram but I work in Ganja.", [("lives_in", "Bakı")], "Harada yaşayıram?", "Bakı"),
    ("mixed", "Okay, sağ ol!", [], None, None),
]


def wilson(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, centre - margin), 3), round(min(1.0, centre + margin), 3)]


def _matches(expected: tuple[str, str], proposition: Any) -> bool:
    marker, value = expected
    fold = fold_for_matching
    if marker in ("must", "must_not", "may", "cannot"):
        return proposition.modality == marker and fold(value) in fold((proposition.predicate or "").replace("_", " "))
    if marker in ("decided", "considered", "met"):
        haystack = fold(" ".join(filter(None, [proposition.predicate, proposition.value, proposition.target.text if proposition.target else ""])))
        kind_ok = {"decided": proposition.kind == "decision", "considered": proposition.kind == "consideration", "met": True}[marker]
        return kind_ok and fold(value) in haystack
    if marker == "prefer":
        target = proposition.target.text if proposition.target else (proposition.value or "")
        return proposition.kind == "preference" and fold(value) in fold(target)
    candidate = proposition.value or (proposition.target.text if proposition.target else "")
    return proposition.predicate == marker and fold(value) in fold(candidate)


def evaluate_extraction() -> dict[str, Any]:
    per_language: dict[str, Counter[str]] = defaultdict(Counter)
    errors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for language, text, expected, _, _ in CASES:
        propositions = parse_propositions(text, ParseContext(speaker="owner", reference_time="2026-09-10T10:00:00Z"))
        counts = per_language[language]
        counts["sentences"] += 1
        counts["produced"] += len(propositions)
        counts["expected"] += len(expected)
        if not expected:
            counts["negatives"] += 1
            if not propositions:
                counts["abstained_correctly"] += 1
            else:
                errors[language].append({"text": text, "class": "spurious_on_negative", "produced": [p.statement for p in propositions]})
            continue
        matched = set()
        for item in expected:
            hit = next((index for index, proposition in enumerate(propositions) if index not in matched and _matches(item, proposition)), None)
            if hit is None:
                kind = "missed" if not propositions else "wrong_interpretation"
                errors[language].append({"text": text, "class": kind, "expected": list(item),
                                         "produced": [[p.kind, p.modality, p.predicate, p.value] for p in propositions]})
                continue
            matched.add(hit)
            counts["true_positive"] += 1
            proposition = propositions[hit]
            span = proposition.value_span or proposition.span
            if span is not None:
                counts["spans_checked"] += 1
                if verify_span(text, span):
                    counts["spans_exact"] += 1
        counts["extra_propositions"] += max(0, len(propositions) - len(matched))
    report = {}
    for language, counts in per_language.items():
        tp, produced, expected = counts["true_positive"], counts["produced"], counts["expected"]
        report[language] = {
            "sentences": counts["sentences"],
            "expected_items": expected,
            "produced_items": produced,
            "true_positive": tp,
            "precision": round(tp / produced, 3) if produced else None,
            "precision_ci95": wilson(tp, produced),
            "recall": round(tp / expected, 3) if expected else None,
            "recall_ci95": wilson(tp, expected),
            "spans_exact": f"{counts['spans_exact']}/{counts['spans_checked']}",
            "negatives_abstained": f"{counts['abstained_correctly']}/{counts['negatives']}",
            "errors": errors.get(language, []),
        }
    return report


def evaluate_recall() -> dict[str, Any]:
    directory = Path(tempfile.mkdtemp(prefix="aiva-ml-"))
    report: dict[str, Counter[str]] = defaultdict(Counter)
    misses: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, (language, text, expected, query, answer) in enumerate(CASES):
        if not expected or query is None:
            continue
        # One store per sentence: the question must be answered from this
        # memory, not from a neighbor that happens to share words.
        memory = AivaMemory.open(directory / f"s{index}", config=AivaConfig(store=SQLiteStoreConfig(sqlite_policy="permissive")))
        try:
            core = CallerAuthority.conversation_core("owner:ml")
            memory.capture(core, {"events": [
                {"source_event_id": "fill-1", "source_class": "owner_message", "content": "Thanks, the meeting went well.", "occurred_at": "2026-09-01T09:00:00Z"},
                {"source_event_id": "fill-2", "source_class": "owner_message", "content": "Let me check the schedule later.", "occurred_at": "2026-09-01T09:05:00Z"},
                {"source_event_id": "case", "source_class": "owner_message", "content": text, "occurred_at": "2026-09-01T10:00:00Z"},
            ]})
            memory.process_pending()
            result = memory.recall(core, {"query": query, "limit": 5})
        finally:
            memory.close()
        counts = report[language]
        counts["questions"] += 1
        top = result["items"][:5]
        found_memory = any(fold_for_matching(answer) in fold_for_matching(json.dumps(item, ensure_ascii=False)) for item in top if item["type"] == "memory")
        found_any = any(fold_for_matching(answer) in fold_for_matching(json.dumps(item, ensure_ascii=False)) for item in top)
        counts["answered_by_memory"] += int(found_memory)
        counts["answered_by_memory_or_evidence"] += int(found_any)
        if not found_any:
            misses[language].append({"query": query, "answer": answer, "outcome": result["outcome"],
                                     "top": [item.get("statement") or item.get("excerpt") for item in top]})
    output = {}
    for language, counts in report.items():
        questions = counts["questions"]
        output[language] = {
            "questions": questions,
            "recall_at_5_structured_memory": round(counts["answered_by_memory"] / questions, 3),
            "recall_at_5_structured_memory_ci95": wilson(counts["answered_by_memory"], questions),
            "recall_at_5_memory_or_evidence": round(counts["answered_by_memory_or_evidence"] / questions, 3),
            "recall_at_5_memory_or_evidence_ci95": wilson(counts["answered_by_memory_or_evidence"], questions),
            "misses": misses.get(language, []),
        }
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AIVA multilingual extraction and recall")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    results = {
        "benchmark": "aiva-multilingual",
        "environment": describe(),
        "dataset": {
            "cases": len(CASES),
            "by_language": dict(Counter(case[0] for case in CASES)),
            "labeling": "author-labeled synthetic sentences; not blind-reviewed; expectations include forms the parser may not support",
        },
        "extractor": "deterministic parser (no assisted extraction model)",
        "extraction": evaluate_extraction(),
        "recall": evaluate_recall(),
        "limits": [
            "A few dozen sentences per language is a regression baseline, not a coverage claim for any language.",
            "Only the listed Turkish and Azerbaijani forms are targeted by the parser; other forms are expected to be missed and are reported.",
        ],
    }
    text = json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    summary = {
        language: {
            "precision": data["precision"], "recall": data["recall"], "spans": data["spans_exact"],
            "abstained": data["negatives_abstained"],
            "recall@5_structured": results["recall"].get(language, {}).get("recall_at_5_structured_memory"),
        }
        for language, data in results["extraction"].items()
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
