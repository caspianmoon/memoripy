"""Live-provider evaluation (plan §14.1, Stage 7).

Runs the same memory protocol against real models behind an
OpenAI-compatible endpoint chosen by the operator (for example a local
Ollama). Nothing here has a default remote endpoint; when the endpoint or a
model is unavailable the report says ``not_run`` with the reason, and no
score is produced.

Measured:

* embedding latency (cold and warm) and the cosine similarity of related
  versus unrelated pairs, so the relevance floor can be judged;
* semantic recall without shared keywords (A09) through the full pipeline,
  and false positives on unrelated questions;
* assisted extraction: deterministic-only versus deterministic plus the
  model, on the labeled multilingual set. Precision of admitted memories,
  recall of expected items, unsupported admissions on negative sentences,
  high-impact polarity inversions, structured-output errors, latency.

Run (local Ollama)::

    python benchmarks/aiva/live.py --base-url http://127.0.0.1:11434/v1 \\
        --embed-model nomic-embed-text --chat-model qwen3:8b \\
        --request-options '{"reasoning_effort": "none"}' \\
        --output benchmarks/aiva/results/live-ollama.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.aiva.environment import describe  # noqa: E402
from benchmarks.aiva.multilingual import CASES, wilson  # noqa: E402
from memoripy.aiva import AivaConfig, AivaMemory, CallerAuthority, ProviderSet  # noqa: E402
from memoripy.aiva.providers import (  # noqa: E402
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleExtractionProvider,
    ProviderError,
)
from memoripy.repositories.sqlite import SQLiteStoreConfig  # noqa: E402
from memoripy.spans import fold_for_matching  # noqa: E402

PARAPHRASES = [
    ("We decided to buy an automobile.", "Did we choose a car?", "automobile"),
    ("I am allergic to peanuts.", "Is there any nut I must avoid eating?", "peanuts"),
    ("My physician is Dr. Okafor.", "Who is my doctor?", "Okafor"),
    ("The invoice from the printer is still unpaid.", "Which bill have we not settled yet?", "invoice"),
    ("I adopted a kitten last spring.", "Do I have a cat?", "kitten"),
    ("I am learning to play the cello.", "What instrument am I practicing?", "cello"),
    ("We postponed the launch until next quarter.", "Was the release delayed?", "postponed"),
    ("I prefer working early in the morning.", "When do I like to get things done?", "morning"),
    ("My sister lives in Valparaíso.", "Where is my sibling based?", "Valparaíso"),
    ("The quarterly budget was cut by ten percent.", "Did our spending allowance shrink?", "budget"),
    ("I run five kilometers every Sunday.", "What exercise do I do on weekends?", "kilometers"),
    ("Our office moved to the fourth floor.", "Where is the workplace now?", "fourth floor"),
]
UNRELATED = [
    "What is the capital of Mongolia?",
    "How tall is the lighthouse in the harbour?",
    "Which train goes to the airport?",
    "What is the boiling point of mercury?",
    "Who painted the ceiling of the chapel?",
    "How many moons does Neptune have?",
]


def endpoint_status(base_url: str, timeout: float = 3.0) -> tuple[bool, str, list[str]]:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=timeout) as response:  # noqa: S310 - operator-chosen URL
            payload = json.loads(response.read().decode("utf-8"))
        models = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
        return True, "reachable", models
    except Exception as exc:  # noqa: BLE001
        return False, f"unreachable: {type(exc).__name__}", []


def ollama_details(base_url: str) -> dict[str, Any]:
    root = base_url.rstrip("/").removesuffix("/v1")
    details: dict[str, Any] = {}
    for path in ("/api/version", "/api/tags"):
        try:
            with urllib.request.urlopen(root + path, timeout=3) as response:  # noqa: S310
                details[path] = json.loads(response.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            details[path] = None
    tags = (details.get("/api/tags") or {}).get("models") or []
    return {
        "server_version": (details.get("/api/version") or {}).get("version"),
        "models": [{"name": item.get("name"), "digest": item.get("digest"), "size": item.get("size"),
                    "parameter_size": (item.get("details") or {}).get("parameter_size"),
                    "quantization": (item.get("details") or {}).get("quantization_level")} for item in tags],
    }


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True)) / ((math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))) or 1.0)


def percentile_summary(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"count": 0}
    ordered = sorted(samples)
    return {"count": len(ordered), "p50": round(ordered[len(ordered) // 2], 1), "p95": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 1),
            "max": round(ordered[-1], 1), "mean": round(statistics.fmean(ordered), 1)}


def run_embedding(base_url: str, model: str, floor: float) -> dict[str, Any]:
    probe = OpenAICompatibleEmbeddingProvider(base_url=base_url, model=model, dimensions=1)
    started = time.perf_counter()
    try:
        raw = probe.embed(["dimension probe"])
    except ProviderError as exc:
        if "dimensions" not in str(exc) and "length" not in str(exc):
            return {"status": "not_run", "reason": str(exc)}
        raw = None
    cold_ms = (time.perf_counter() - started) * 1000
    dimensions = len(raw[0]) if raw else None
    if dimensions is None:
        from urllib.request import Request, urlopen

        body = json.dumps({"model": model, "input": ["dimension probe"]}).encode()
        with urlopen(Request(f"{base_url}/embeddings", data=body, headers={"Content-Type": "application/json"}), timeout=60) as response:  # noqa: S310
            dimensions = len(json.loads(response.read())["data"][0]["embedding"])
    provider = OpenAICompatibleEmbeddingProvider(base_url=base_url, model=model, dimensions=dimensions)
    warm = []
    for text in [query for _, query, _ in PARAPHRASES] * 2:
        started = time.perf_counter()
        provider.embed([text])
        warm.append((time.perf_counter() - started) * 1000)
    related = [cosine(*provider.embed([statement, query])) for statement, query, _ in PARAPHRASES]
    unrelated = [cosine(*provider.embed([statement, other])) for (statement, _, _), other in zip(PARAPHRASES, UNRELATED * 2, strict=False)]

    directory = Path(tempfile.mkdtemp(prefix="aiva-live-emb-"))
    memory = AivaMemory.open(directory / "store", config=AivaConfig(store=SQLiteStoreConfig(sqlite_policy="permissive")),
                             providers=ProviderSet(embedding=provider, semantic_relevance_floor=floor))
    core = CallerAuthority.conversation_core("owner:live")
    try:
        memory.capture(core, {"events": [{"source_event_id": f"p{index}", "source_class": "owner_message", "content": statement,
                                          "occurred_at": "2026-09-01T10:00:00Z"} for index, (statement, _, _) in enumerate(PARAPHRASES)]})
        memory.process_pending()
        hits, semantic_hits, misses = 0, 0, []
        for statement, query, needle in PARAPHRASES:
            result = memory.recall(core, {"query": query, "limit": 3})
            top = result["items"][:3]
            found = [item for item in top if fold_for_matching(needle) in fold_for_matching(json.dumps(item, ensure_ascii=False))]
            hits += int(bool(found))
            semantic_hits += int(any("semantic" in item.get("found_by", []) for item in found))
            if not found:
                misses.append({"query": query, "expected": statement, "outcome": result["outcome"],
                               "top": [item.get("statement") or item.get("excerpt") for item in top]})
        false_positive = 0
        for query in UNRELATED:
            result = memory.recall(core, {"query": query, "limit": 3})
            false_positive += int(result["outcome"] != "insufficient_evidence")
    finally:
        memory.close()
    return {
        "status": "ran",
        "provider": provider.identity.to_dict(),
        "dimensions": dimensions,
        "latency_ms": {"cold_first_call": round(cold_ms, 1), "warm_single_query": percentile_summary(warm)},
        "cosine_related_pairs": {"min": round(min(related), 3), "mean": round(statistics.fmean(related), 3), "max": round(max(related), 3)},
        "cosine_unrelated_pairs": {"min": round(min(unrelated), 3), "mean": round(statistics.fmean(unrelated), 3), "max": round(max(unrelated), 3)},
        "semantic_relevance_floor": floor,
        "floor_note": "chosen before the run, not tuned on these pairs",
        "paraphrase_recall_at_3": {"hit": hits, "of": len(PARAPHRASES), "ci95": wilson(hits, len(PARAPHRASES)),
                                   "found_by_semantic_lane": semantic_hits},
        "unrelated_questions_answered": {"count": false_positive, "of": len(UNRELATED)},
        "misses": misses,
    }


def _memories(memory: AivaMemory, owner: str) -> list[dict[str, Any]]:
    with memory.store.reader() as view:
        rows = view.rows(
            "SELECT m.memory_id, m.kind, m.predicate, m.modality, m.statement, m.object_json, m.status, m.epistemic, v.payload_json "
            "FROM memories m JOIN memory_versions v ON v.version_id = m.current_version_id "
            "WHERE m.owner_id = ? AND m.status IN ('active', 'pending', 'disputed') AND m.kind NOT IN ('episode_summary', 'lesson')",
            (owner,),
        )
    output = []
    for row in rows:
        payload = json.loads(row["payload_json"] or "{}")
        notes = (payload.get("proposition") or {}).get("notes") or []
        output.append({**{key: row[key] for key in ("memory_id", "kind", "predicate", "modality", "statement", "object_json", "status", "epistemic")},
                       "assisted": "assisted" in notes})
    return output


def _supports(memory_row: dict[str, Any], expected: tuple[str, str]) -> tuple[bool, bool]:
    """(matches, inverted) for one stored memory against one expected item."""

    marker, value = expected
    text = fold_for_matching(" ".join(str(memory_row.get(key) or "") for key in ("statement", "predicate", "object_json")).replace("_", " "))
    mentions = fold_for_matching(value) in text
    if marker in ("must", "must_not", "may", "cannot"):
        if not mentions:
            return False, False
        if memory_row["modality"] == marker:
            return True, False
        inverted = {memory_row["modality"], marker} == {"must", "must_not"} or (marker == "must_not" and memory_row["modality"] == "may")
        return False, inverted
    return mentions, False


def run_extraction(base_url: str, model: str, request_options: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    provider = OpenAICompatibleExtractionProvider(base_url=base_url, model=model, timeout=timeout, request_options=request_options)
    report: dict[str, Any] = {}
    latencies: list[float] = []

    class Timed:
        identity = provider.identity

        def extract_memories(self, envelope: dict[str, Any]) -> Any:
            started = time.perf_counter()
            try:
                return provider.extract_memories(envelope)
            finally:
                latencies.append((time.perf_counter() - started) * 1000)

    directory = Path(tempfile.mkdtemp(prefix="aiva-live-ext-"))
    for mode, providers in (("deterministic_only", ProviderSet()), ("deterministic_plus_model", ProviderSet(extraction=Timed()))):
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        issues: Counter[str] = Counter()
        unsupported: list[dict[str, Any]] = []
        for index, (language, text, expected, _, _) in enumerate(CASES):
            memory = AivaMemory.open(directory / f"{mode}-{index}", config=AivaConfig(store=SQLiteStoreConfig(sqlite_policy="permissive")),
                                     providers=providers)
            core = CallerAuthority.conversation_core("owner:live")
            try:
                memory.capture(core, {"events": [{"source_event_id": "case", "source_class": "owner_message", "content": text,
                                                  "occurred_at": "2026-09-01T10:00:00Z"}]})
                memory.process_pending()
                stored = _memories(memory, "owner:live")
                with memory.store.reader() as view:
                    outcome = json.loads(view.scalar("SELECT outcome_json FROM captures LIMIT 1") or "{}")
            finally:
                memory.close()
            for issue in outcome.get("assisted_issues") or []:
                issues[issue.get("code", "unknown")] += 1
            if outcome.get("assisted_extraction") == "deferred":
                issues["provider_deferred"] += 1
            tally = counts[language]
            tally["cases"] += 1
            tally["expected"] += len(expected)
            tally["admitted"] += len(stored)
            tally["admitted_by_model"] += sum(1 for row in stored if row["assisted"])
            matched_expected = set()
            for row in stored:
                verdicts = [_supports(row, item) for item in expected]
                if any(match for match, _ in verdicts):
                    tally["admitted_correct"] += 1
                    matched_expected.update(position for position, (match, _) in enumerate(verdicts) if match)
                else:
                    tally["admitted_unsupported"] += 1
                    unsupported.append({"language": language, "text": text, "stored": row["statement"], "kind": row["kind"],
                                        "modality": row["modality"], "by_model": row["assisted"]})
                tally["polarity_inversions"] += sum(1 for _, inverted in verdicts if inverted)
            tally["expected_found"] += len(matched_expected)
            # The same expected fact stored as more than one active memory
            # (for example under two different keys).
            for item in expected:
                holders = [row for row in stored if _supports(row, item)[0]]
                tally["duplicate_interpretations"] += max(0, len(holders) - 1)
            if not expected:
                tally["negative_cases"] += 1
                tally["negative_cases_with_admissions"] += int(bool(stored))
        per_language = {}
        totals: Counter[str] = Counter()
        for language, tally in counts.items():
            totals.update(tally)
            per_language[language] = dict(tally)
        report[mode] = {
            "overall": {
                "admitted": totals["admitted"],
                "admitted_by_model": totals["admitted_by_model"],
                "precision_of_admitted": round(totals["admitted_correct"] / totals["admitted"], 3) if totals["admitted"] else None,
                "precision_ci95": wilson(totals["admitted_correct"], totals["admitted"]),
                "recall_of_expected": round(totals["expected_found"] / totals["expected"], 3) if totals["expected"] else None,
                "recall_ci95": wilson(totals["expected_found"], totals["expected"]),
                "polarity_inversions": totals["polarity_inversions"],
                "duplicate_interpretations": totals["duplicate_interpretations"],
                "negative_cases_with_admissions": f"{totals['negative_cases_with_admissions']}/{totals['negative_cases']}",
            },
            "by_language": per_language,
            "structured_output_issues": dict(issues),
            "unsupported_admissions": unsupported,
        }
    report["model_call_latency_ms"] = percentile_summary(latencies)
    report["provider"] = provider.identity.to_dict()
    report["request_options"] = request_options or {}
    report["judge"] = ("an admitted memory counts as correct when it mentions an expected value (and, for rules, has the expected modality); "
                       "everything else admitted counts as unsupported; author-labeled set, not blind-reviewed")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AIVA live-provider evaluation")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint; nothing runs without it")
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--request-options", default=None, help="JSON object merged into chat requests")
    parser.add_argument("--semantic-floor", type=float, default=0.55)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    results: dict[str, Any] = {"benchmark": "aiva-live-providers", "environment": describe(), "endpoint": args.base_url}
    if not args.base_url:
        results["status"] = "not_run"
        results["reason"] = "no endpoint configured (--base-url)"
    else:
        reachable, reason, models = endpoint_status(args.base_url)
        results["endpoint_status"] = reason
        results["endpoint_models"] = models
        results["server"] = ollama_details(args.base_url)
        if not reachable:
            results["status"] = "not_run"
            results["reason"] = reason
        else:
            results["status"] = "ran"
            results["embedding"] = (
                run_embedding(args.base_url, args.embed_model, args.semantic_floor)
                if args.embed_model else {"status": "not_run", "reason": "no --embed-model"}
            )
            options = json.loads(args.request_options) if args.request_options else None
            results["extraction"] = (
                run_extraction(args.base_url, args.chat_model, options, args.timeout)
                if args.chat_model else {"status": "not_run", "reason": "no --chat-model"}
            )
    results["portability"] = {
        "provider_paths_run": 1 if results.get("status") == "ran" else 0,
        "second_provider_path": "not_run: no other endpoint or credentials were configured in this environment",
        "claim": "No model-portability claim is made from one provider path (plan §14.1 requires at least two).",
    }
    text = json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    summary = {"status": results.get("status"), "reason": results.get("reason")}
    if results.get("status") == "ran":
        embedding = results["embedding"]
        summary["embedding"] = {key: embedding.get(key) for key in ("status", "dimensions", "paraphrase_recall_at_3", "unrelated_questions_answered", "latency_ms")}
        extraction = results["extraction"]
        summary["extraction"] = {mode: extraction[mode]["overall"] for mode in ("deterministic_only", "deterministic_plus_model") if mode in extraction}
        summary["model_call_latency_ms"] = extraction.get("model_call_latency_ms")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
