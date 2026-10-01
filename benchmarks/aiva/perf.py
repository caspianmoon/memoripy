"""AIVA memory performance benchmark (plan §14.2).

Builds a synthetic store through the real capture pipeline (parsing,
admission, reconciliation, FTS and vector indexing), then measures:

* working-context refresh from pinned/required state (no relevance search),
* durable structured correction acknowledgment,
* recall, and recall plus context assembly,
* a concurrent workload (four recall clients at 5 recalls/s in total, one
  small evidence event per second with background extraction, and bounded
  maintenance), including indexing lag and WAL growth,
* write amplification (rows changed and WAL pages per write),
* query plans of every statement on the recall/context path,
* service RSS in a fresh process, with process-cold first-query latency.

Run from the repository root::

    python benchmarks/aiva/perf.py --memories 10000 --output benchmarks/aiva/results/perf-10k.json
    python benchmarks/aiva/perf.py --memories 100000 --store /tmp/aiva-bench-100k --output ...

``--store`` keeps the built store so later runs can reuse it with
``--reuse``. Results include hardware, software, configuration, and commit
metadata. Targets are the plan's proposed targets; this machine is not the
reference environment, and the report says so.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.aiva.corpus import SyntheticCorpus  # noqa: E402
from benchmarks.aiva.environment import describe  # noqa: E402
from memoripy.aiva import AivaConfig, AivaMemory, CallerAuthority, ProviderSet  # noqa: E402
from memoripy.aiva.providers import HashingEmbeddingProvider  # noqa: E402
from memoripy.repositories.sqlite import SQLiteStoreConfig  # noqa: E402

TARGETS_MS = {
    "working_context_refresh_p95": 75,
    "correction_ack_p95": 150,
    "recall_plus_context_10k_p95": 250,
    "recall_plus_context_100k_p95": 750,
}
RSS_TARGET_BYTES = 1024**3
# Event ids written by measurement phases are unique per run, so measuring a
# reused store never hits capture deduplication.
RUN_ID = f"{int(time.time())}-{os.getpid()}"
LARGE_TABLES = ("memories", "evidence", "memory_versions", "memory_evidence", "version_events", "embeddings", "derivations", "changes")


def percentiles(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"count": 0}
    ordered = sorted(samples)

    def pick(fraction: float) -> float:
        return round(ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))], 3)

    return {
        "count": len(ordered),
        "p50": pick(0.50),
        "p95": pick(0.95),
        "p99": pick(0.99),
        "max": round(ordered[-1], 3),
        "mean": round(statistics.fmean(ordered), 3),
    }


def wal_bytes(store: Any) -> int:
    return int(store.file_sizes().get(Path(store.db_path).name + "-wal", 0) or 0)


def timed(fn, *args, **kwargs) -> tuple[float, Any]:
    started = time.perf_counter()
    result = fn(*args, **kwargs)
    return (time.perf_counter() - started) * 1000.0, result


def make_config(*, workers: int = 0, autocheckpoint: int = 1000) -> AivaConfig:
    return AivaConfig(
        store=SQLiteStoreConfig(sqlite_policy="permissive", synchronous="FULL", wal_autocheckpoint_pages=autocheckpoint),
        workers=workers,
    )


def make_providers(dimensions: int) -> ProviderSet:
    return ProviderSet(embedding=HashingEmbeddingProvider(dimensions)) if dimensions else ProviderSet()


def authorities(owner: str) -> dict[str, CallerAuthority]:
    return {
        "core": CallerAuthority.conversation_core(owner),
        "worker": CallerAuthority.tool_adapter(owner, principal_id="bench.worker"),
        "adapter": CallerAuthority.tool_adapter(owner, principal_id="bench.adapter", attestor_id="bench-adapter"),
        "owner": CallerAuthority.owner_console(owner),
    }


AUTHORITY_FOR_SOURCE = {
    "owner_message": "core",
    "assistant_message": "core",
    "tool_output": "worker",
    "external_content": "worker",
    "application_observation": "adapter",
}


# ----------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------


def build_store(path: Path, target_memories: int, *, seed: int, dimensions: int, log) -> tuple[dict[str, Any], SyntheticCorpus]:
    corpus = SyntheticCorpus(seed=seed)
    memory = AivaMemory.open(path, config=make_config(), providers=make_providers(dimensions))
    auth = {owner: authorities(owner) for owner in (corpus.MAIN_OWNER, corpus.OTHER_OWNER)}
    events = corpus.events()
    first_at = None
    lengths: list[int] = []
    kinds: Counter[str] = Counter()
    ingested = 0
    capture_ms = 0.0
    process_ms = 0.0
    started = time.perf_counter()
    batch: list[Any] = []
    batch_key: tuple[Any, ...] | None = None

    def flush() -> None:
        nonlocal capture_ms, batch, batch_key
        if not batch:
            return
        first = batch[0]
        origin = {key: value for key, value in (("project_id", first.project_id), ("session_id", first.session_id)) if value}
        elapsed, _ = timed(
            memory.capture,
            auth[first.owner][AUTHORITY_FOR_SOURCE[first.source_class]],
            {"events": [item.to_event() for item in batch], "origin": origin},
        )
        capture_ms += elapsed
        batch, batch_key = [], None

    def memory_count() -> int:
        with memory.store.reader() as view:
            return int(view.scalar("SELECT count(*) FROM memories WHERE status != 'erased'"))

    count = 0
    while count < target_memories:
        for _ in range(2000):
            item = next(events)
            key = (item.owner, AUTHORITY_FOR_SOURCE[item.source_class], item.project_id, item.session_id)
            if key != batch_key or len(batch) >= 64:
                flush()
                batch_key = key
            batch.append(item)
            first_at = first_at or item.occurred_at
            lengths.append(len(item.content))
            kinds[item.kind] += 1
            ingested += 1
        flush()
        elapsed, _ = timed(memory.process_pending)
        process_ms += elapsed
        count = memory_count()
        log(f"  ingested {ingested} events -> {count} memories ({(time.perf_counter() - started):.0f}s)")
    with memory.store.reader() as view:
        tables = {
            table: int(view.scalar(f"SELECT count(*) FROM {table}"))
            for table in ("evidence", "memories", "memory_versions", "memory_evidence", "embeddings", "lessons", "attempts", "episodes", "entities")
        }
        by_kind = {row["kind"]: row["n"] for row in view.rows("SELECT kind, count(*) AS n FROM memories GROUP BY kind ORDER BY n DESC")}
        by_status = {row["status"]: row["n"] for row in view.rows("SELECT status, count(*) AS n FROM memories GROUP BY status")}
        by_owner = {row["owner_id"]: row["n"] for row in view.rows("SELECT owner_id, count(*) AS n FROM memories GROUP BY owner_id")}
    memory.close()
    ordered = sorted(lengths)
    report = {
        "events_ingested": ingested,
        "event_mix": dict(kinds),
        "evidence_chars": {
            "p50": ordered[len(ordered) // 2],
            "p95": ordered[int(len(ordered) * 0.95)],
            "max": ordered[-1],
            "mean": round(statistics.fmean(ordered), 1),
        },
        "rows": tables,
        "memories_by_kind": by_kind,
        "memories_by_status": by_status,
        "memories_by_owner": by_owner,
        "corpus_time_span": [first_at, corpus.clock.strftime("%Y-%m-%dT%H:%M:%SZ")],
        "elapsed_s": round(time.perf_counter() - started, 1),
        "capture_ack_rate_events_per_s": round(ingested / (capture_ms / 1000.0), 1) if capture_ms else None,
        "processing_rate_events_per_s": round(ingested / (process_ms / 1000.0), 1) if process_ms else None,
        "path": "real capture pipeline (parse, admission, reconciliation, FTS, vectors); deterministic extractor; no live model",
    }
    return report, corpus


# ----------------------------------------------------------------------
# Measurements
# ----------------------------------------------------------------------


def sample_memories(memory: AivaMemory, owner: str, kinds: tuple[str, ...], count: int, rng: random.Random,
                    *, personal_only: bool = False) -> list[dict[str, Any]]:
    marks = ",".join("?" * len(kinds))
    scope = " AND scope_kind = 'personal'" if personal_only else ""
    with memory.store.reader() as view:
        rows = [dict(row) for row in view.rows(
            f"SELECT memory_id, kind, statement FROM memories WHERE owner_id = ? AND status = 'active' AND kind IN ({marks}){scope}",
            (owner, *kinds),
        )]
    rng.shuffle(rows)
    return rows[:count]


def working_context(memory: AivaMemory, corpus: SyntheticCorpus, rng: random.Random, iterations: int) -> dict[str, Any]:
    auth = authorities(corpus.MAIN_OWNER)
    pinned = sample_memories(memory, corpus.MAIN_OWNER, ("preference", "constraint", "decision", "fact"), 10, rng, personal_only=True)
    project = corpus.state.projects[0]
    memory.update_working_set(auth["core"], {
        "activity_id": "bench-activity", "project_id": project,
        "add": [{"memory_id": row["memory_id"], "pinned": True} for row in pinned],
    })
    request = {"project_id": project, "activity_id": "bench-activity", "relevant_limit": 0, "max_tokens": 1500}
    for _ in range(5):
        memory.build_context(auth["core"], request)
    uncached, cached = [], []
    for _ in range(iterations):
        memory.invalidate_context_cache(corpus.MAIN_OWNER)
        elapsed, pack = timed(memory.build_context, auth["core"], request)
        uncached.append(elapsed)
        elapsed, _ = timed(memory.build_context, auth["core"], request)
        cached.append(elapsed)
    return {
        "request": request,
        "pinned_items": len(pinned),
        "required_items": len(pack["required"]),
        "working_items": len(pack["working"]),
        "context_cache_invalidated": percentiles(uncached),
        "context_cache_hit": percentiles(cached),
        "note": "measured value is context_cache_invalidated; SQLite page cache warm",
    }


def corrections(memory: AivaMemory, corpus: SyntheticCorpus, rng: random.Random, count: int) -> dict[str, Any]:
    auth = authorities(corpus.MAIN_OWNER)
    targets = [row for row in sample_memories(memory, corpus.MAIN_OWNER, ("preference",), count * 3, rng)
               if row["statement"].startswith("I prefer")][:count]
    latencies, failures = [], Counter()
    for row in targets:
        words = row["statement"].split()
        words[2] = rng.choice([word for word in ("warm", "cool", "muted", "bright", "quiet", "bold") if word != words[2]])
        try:
            elapsed, _ = timed(memory.correct, auth["owner"], {"memory_id": row["memory_id"], "statement": " ".join(words) + "."})
            latencies.append(elapsed)
        except Exception as exc:  # noqa: BLE001 - reported, not hidden
            failures[type(exc).__name__] += 1
    return {"durability": "synchronous=FULL, WAL", "latency_ms": percentiles(latencies), "failures": dict(failures)}


def recall_and_context(memory: AivaMemory, corpus: SyntheticCorpus, queries: list[dict[str, Any]]) -> dict[str, Any]:
    auth = authorities(corpus.MAIN_OWNER)
    for query in queries[:10]:
        memory.recall(auth["core"], {"query": query["query"]})
    recall_ms, context_ms, embed_ms = [], [], []
    outcomes: Counter[str] = Counter()
    for query in queries:
        memory.invalidate_context_cache(corpus.MAIN_OWNER)
        elapsed, result = timed(memory.recall, auth["core"], {"query": query["query"]})
        recall_ms.append(elapsed)
        outcomes[result["outcome"]] += 1
        memory.invalidate_context_cache(corpus.MAIN_OWNER)
        elapsed, _ = timed(memory.build_context, auth["core"], {"focus": query["query"], "max_tokens": 1500})
        context_ms.append(elapsed)
        if memory.providers.embedding is not None:
            elapsed, _ = timed(memory.providers.embedding.embed, [query["query"]])
            embed_ms.append(elapsed)
    return {
        "queries": len(queries),
        "recall_ms": percentiles(recall_ms),
        "recall_plus_context_ms": percentiles(context_ms),
        "query_embedding_ms": percentiles(embed_ms),
        "query_embedding_note": "in-process hashing embedder, not a live model; live inference is measured by benchmarks/aiva/live.py",
        "outcomes": dict(outcomes),
        "note": "recall_plus_context is one context.build with a focus (required + working + relevance search + packing); caches invalidated per call",
    }


def query_plans(memory: AivaMemory, corpus: SyntheticCorpus, query: str) -> dict[str, Any]:
    auth = authorities(corpus.MAIN_OWNER)
    statements: list[str] = []
    with memory.store.reader() as view:
        connection = view.connection
        connection.set_trace_callback(statements.append)
        try:
            memory.invalidate_context_cache(corpus.MAIN_OWNER)
            memory.build_context(auth["core"], {"focus": query, "max_tokens": 1500})
        finally:
            connection.set_trace_callback(None)
        plans, full_scans = [], []
        for sql in dict.fromkeys(statements):
            head = sql.lstrip().split(None, 1)[0].upper()
            if head not in ("SELECT", "WITH"):
                continue
            try:
                plan = [row[3] for row in connection.execute("EXPLAIN QUERY PLAN " + sql)]
            except Exception as exc:  # noqa: BLE001
                plan = [f"unexplained: {type(exc).__name__}"]
            scans = [step for step in plan if step.startswith("SCAN ") and step.split()[1] in LARGE_TABLES and "USING" not in step]
            plans.append({"sql": sql[:300], "plan": plan})
            full_scans.extend({"sql": sql[:300], "step": step} for step in scans)
    return {
        "statements": len(plans),
        "full_scans_of_large_tables": full_scans,
        "plans": plans,
        "note": "Python's sqlite3 module cannot report rows visited per statement; query plans are recorded instead",
    }


def write_amplification(path: Path, corpus: SyntheticCorpus, dimensions: int, rng: random.Random, count: int) -> dict[str, Any]:
    memory = AivaMemory.open(path, config=make_config(autocheckpoint=10**7), providers=make_providers(dimensions))
    try:
        # Opening queues a catch-up embedding sweep; drain it so it is not
        # counted against the writes being measured.
        memory.process_pending()
        auth = authorities(corpus.MAIN_OWNER)
        store = memory.store
        page_size = int(store.diagnostics()["pragmas"]["page_size"])
        targets = [row for row in sample_memories(memory, corpus.MAIN_OWNER, ("preference",), count * 3, rng)
                   if row["statement"].startswith("I prefer")][:count]
        with store.reader() as view:
            before = {row["memory_id"]: row["updated_at"] for row in view.rows("SELECT memory_id, updated_at FROM memories")}
        store.checkpoint("TRUNCATE")
        rows_before = store.stats.rows_changed
        first = targets[0]
        memory.correct(auth["owner"], {"memory_id": first["memory_id"], "statement": "I prefer quiet " + " ".join(first["statement"].split()[3:]).rstrip(".") + "."})
        with store.reader() as view:
            after = {row["memory_id"]: row["updated_at"] for row in view.rows("SELECT memory_id, updated_at FROM memories")}
        touched = sorted(memory_id for memory_id, stamp in after.items() if before.get(memory_id) != stamp)
        for row in targets[1:]:
            words = row["statement"].split()
            words[2] = "bold" if words[2] != "bold" else "soft"
            memory.correct(auth["owner"], {"memory_id": row["memory_id"], "statement": " ".join(words) + "."})
        wal = wal_bytes(store)
        frames = max(0, (wal - 32) // (page_size + 24))
        corrections_rows = store.stats.rows_changed - rows_before
        store.checkpoint("TRUNCATE")
        captured_rows_before = store.stats.rows_changed
        labels_before = {label: dict(stats) for label, stats in store.stats.per_label.items()}
        for index in range(count):
            memory.capture(auth["core"], {"events": [{"source_event_id": f"amp-{RUN_ID}-{index}", "source_class": "owner_message",
                                                      "content": f"Quick note number {index}: the proof looks fine.",
                                                      "occurred_at": "2026-09-01T10:00:00Z"}]})
            memory.process_pending()
        capture_wal = wal_bytes(store)
        capture_frames = max(0, (capture_wal - 32) // (page_size + 24))
        return {
            "page_size": page_size,
            "corrections": len(targets),
            "memories_rewritten_by_one_correction": len(touched),
            "rows_changed_per_correction": round(corrections_rows / max(1, len(targets)), 1),
            "wal_pages_per_correction": round(frames / max(1, len(targets)), 1),
            "captures": count,
            "rows_changed_per_capture_and_extraction": round((store.stats.rows_changed - captured_rows_before) / max(1, count), 1),
            "wal_pages_per_capture_and_extraction": round(capture_frames / max(1, count), 1),
            "rows_by_label_during_captures": {
                label: stats["rows_changed"] - labels_before.get(label, {}).get("rows_changed", 0)
                for label, stats in store.stats.per_label.items()
                if stats["rows_changed"] - labels_before.get(label, {}).get("rows_changed", 0)
            },
        }
    finally:
        memory.close()


def concurrent(path: Path, corpus: SyntheticCorpus, queries: list[dict[str, Any]], dimensions: int, duration_s: float) -> dict[str, Any]:
    memory = AivaMemory.open(path, config=make_config(workers=1), providers=make_providers(dimensions))
    memory.process_pending()  # drain the startup catch-up sweep first
    auth = authorities(corpus.MAIN_OWNER)
    stop = threading.Event()
    recall_ms: list[float] = []
    lag_ms: list[float] = []
    errors: Counter[str] = Counter()
    wal_samples: list[int] = []
    maintenance_runs = []
    lock = threading.Lock()

    def recaller(index: int) -> None:
        rng = random.Random(index)
        interval = 4 / 5.0  # four clients, 5 recalls/s in total
        next_at = time.perf_counter() + rng.random() * interval
        while not stop.is_set():
            delay = next_at - time.perf_counter()
            if delay > 0:
                stop.wait(delay)
                if stop.is_set():
                    break
            next_at += interval
            query = rng.choice(queries)["query"]
            try:
                elapsed, _ = timed(memory.recall, auth["core"], {"query": query})
                with lock:
                    recall_ms.append(elapsed)
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errors[f"recall:{type(exc).__name__}"] += 1

    def ingester() -> None:
        index = 0
        next_at = time.perf_counter()
        while not stop.is_set():
            delay = next_at - time.perf_counter()
            if delay > 0:
                stop.wait(delay)
                if stop.is_set():
                    break
            next_at += 1.0
            index += 1
            try:
                started = time.perf_counter()
                receipt = memory.capture(auth["core"], {"events": [{
                    "source_event_id": f"live-{RUN_ID}-{index}", "source_class": "owner_message",
                    "content": f"I prefer {random.choice(['warm', 'cool'])} lighting for take {index}.",
                    "occurred_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }]})
                status = memory.await_materialized(auth["core"], receipt["capture_id"], timeout_ms=10000)
                if status.get("memory_state") == "materialized":
                    with lock:
                        lag_ms.append((time.perf_counter() - started) * 1000.0)
                else:
                    with lock:
                        errors[f"ingest:{status.get('memory_state')}"] += 1
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errors[f"ingest:{type(exc).__name__}"] += 1

    def maintainer() -> None:
        while not stop.wait(10.0):
            try:
                elapsed, _ = timed(memory.maintenance)
                maintenance_runs.append(round(elapsed, 1))
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errors[f"maintenance:{type(exc).__name__}"] += 1

    def sampler() -> None:
        while not stop.wait(1.0):
            wal_samples.append(wal_bytes(memory.store))

    threads = [threading.Thread(target=recaller, args=(index,), daemon=True) for index in range(4)]
    threads += [threading.Thread(target=fn, daemon=True) for fn in (ingester, maintainer, sampler)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    time.sleep(duration_s)
    stop.set()
    for thread in threads:
        thread.join(timeout=30)
    elapsed = time.perf_counter() - started
    memory.close()
    return {
        "duration_s": round(elapsed, 1),
        "recall_clients": 4,
        "recall_rate_target_per_s": 5,
        "recall_rate_achieved_per_s": round(len(recall_ms) / elapsed, 2),
        "recall_ms": percentiles(recall_ms),
        "evidence_rate_target_per_s": 1,
        "evidence_rate_achieved_per_s": round(len(lag_ms) / elapsed, 2),
        "indexing_lag_ms": percentiles(lag_ms),
        "indexing_lag_definition": "capture call to durable memory materialization (extraction by a background worker, FTS and vector indexing committed)",
        "maintenance_runs_ms": maintenance_runs,
        "wal_bytes": {"max": max(wal_samples) if wal_samples else None, "last": wal_samples[-1] if wal_samples else None},
        "errors": dict(errors),
    }


def rss_probe(path: Path, dimensions: int, queries_file: Path, warm: bool = False) -> dict[str, Any]:
    """Run in a fresh process: open the store, answer queries, report RSS.
    With ``warm`` the vector partitions are loaded first, as the daemon does
    in the background after it starts."""

    def maxrss() -> int:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value if sys.platform == "darwin" else value * 1024

    baseline = maxrss()
    queries = json.loads(queries_file.read_text())
    opened_ms, memory = timed(AivaMemory.open, path, config=make_config(), providers=make_providers(dimensions))
    memory.process_pending()
    warm_ms = None
    if warm:
        warm_ms, _ = timed(memory.warm)
    after_open = maxrss()
    owner = SyntheticCorpus.MAIN_OWNER
    auth = authorities(owner)
    cold = []
    for query in queries[:5]:
        elapsed, _ = timed(memory.build_context, auth["core"], {"focus": query["query"], "max_tokens": 1500})
        cold.append(round(elapsed, 1))
    for query in queries:
        memory.build_context(auth["core"], {"focus": query["query"], "max_tokens": 1500})
    after_queries = maxrss()
    vectors = memory.vectors.stats()
    memory.close()
    return {
        "open_ms": round(opened_ms, 1),
        "warm_ms": None if warm_ms is None else round(warm_ms, 1),
        "process_cold_first_context_ms": cold,
        "max_rss_bytes_before_open": baseline,
        "max_rss_bytes_after_open": after_open,
        "max_rss_bytes_after_queries": after_queries,
        "vector_index": vectors,
        "note": "process-cold: new process and SQLite cache; the OS page cache was not dropped",
    }


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------


def evaluate(results: dict[str, Any], memories: int) -> dict[str, Any]:
    checks = {}
    wc = results["working_context"]["context_cache_invalidated"].get("p95")
    checks["working_context_refresh_p95_ms"] = {"target": TARGETS_MS["working_context_refresh_p95"], "measured": wc}
    ca = results["corrections"]["latency_ms"].get("p95")
    checks["correction_ack_p95_ms"] = {"target": TARGETS_MS["correction_ack_p95"], "measured": ca}
    key = "recall_plus_context_100k_p95" if memories >= 100_000 else "recall_plus_context_10k_p95"
    rc = results["recall_and_context"]["recall_plus_context_ms"].get("p95")
    checks[key + "_ms"] = {"target": TARGETS_MS[key], "measured": rc}
    rss = results.get("rss", {}).get("max_rss_bytes_after_queries")
    if memories >= 100_000:
        checks["service_rss_bytes"] = {"target": RSS_TARGET_BYTES, "measured": rss}
    for check in checks.values():
        check["met_on_this_machine"] = check["measured"] is not None and check["measured"] <= check["target"]
    return {
        "checks": checks,
        "caveat": "Measured on this machine, not the 2 vCPU / 4 GiB reference environment. Meeting a target here does not "
        "demonstrate it on the reference environment.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--memories", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dimensions", type=int, default=256, help="hashing-embedder dimensions; 0 disables vectors")
    parser.add_argument("--store", type=Path, default=None)
    parser.add_argument("--reuse", action="store_true", help="reuse an existing --store built with the same seed")
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--corrections", type=int, default=100)
    parser.add_argument("--concurrent-seconds", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--rss-probe", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--queries-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--warm", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.rss_probe:
        print(json.dumps(rss_probe(args.rss_probe, args.dimensions, args.queries_file, warm=args.warm)))
        return 0

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    temporary = None
    store_path = args.store
    if store_path is None:
        temporary = tempfile.mkdtemp(prefix="aiva-bench-")
        store_path = Path(temporary) / "store"
    rng = random.Random(args.seed)
    results: dict[str, Any] = {
        "benchmark": "aiva-perf",
        "environment": describe(store_path.parent if store_path.parent.exists() else ROOT),
        "configuration": {
            "target_memories": args.memories,
            "seed": args.seed,
            "embedding": f"memoripy hashing-v1-{args.dimensions} (deterministic, not semantic)" if args.dimensions else "none",
            "vector_index": "exact (brute force) over an in-memory partition; numpy when installed",
            "synchronous": "FULL",
            "journal_mode": "WAL",
            "workers": "0 (inline) except the concurrent phase (1 background worker)",
        },
    }
    try:
        if args.reuse and store_path.exists():
            log(f"reusing store at {store_path}")
            corpus = SyntheticCorpus(seed=args.seed)
            events = corpus.events()
            # Replay the generator to rebuild planted facts for queries.
            manifest = json.loads((store_path / "bench-build.json").read_text())
            for _ in range(manifest["events_ingested"]):
                next(events)
            results["build"] = {**manifest, "reused": True}
        else:
            if store_path.exists():
                shutil.rmtree(store_path)
            log(f"building {args.memories} memories at {store_path}")
            build, corpus = build_store(store_path, args.memories, seed=args.seed, dimensions=args.dimensions, log=log)
            (store_path / "bench-build.json").write_text(json.dumps(build))
            results["build"] = {**build, "reused": False}
        queries = corpus.queries(args.queries)
        with AivaMemory.open(store_path, config=make_config(), providers=make_providers(args.dimensions)) as memory:
            memory.process_pending()  # drain the startup catch-up sweep first
            results["store_files_bytes"] = memory.store.file_sizes()
            log("measuring query plans")
            results["query_plans"] = query_plans(memory, corpus, queries[0]["query"])
            log("measuring working-context refresh")
            results["working_context"] = working_context(memory, corpus, rng, args.iterations)
            log("measuring recall and context")
            results["recall_and_context"] = recall_and_context(memory, corpus, queries)
            log("measuring corrections")
            results["corrections"] = corrections(memory, corpus, rng, args.corrections)
        log("measuring write amplification")
        results["write_amplification"] = write_amplification(store_path, corpus, args.dimensions, rng, 20)
        log(f"running concurrent workload for {args.concurrent_seconds:.0f}s")
        results["concurrent"] = concurrent(store_path, corpus, queries, args.dimensions, args.concurrent_seconds)
        log("measuring RSS in a fresh process")
        queries_file = store_path / "bench-queries.json"
        queries_file.write_text(json.dumps(queries[:100]))
        probe = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--rss-probe", str(store_path), "--dimensions", str(args.dimensions),
             "--queries-file", str(queries_file)],
            capture_output=True, text=True, cwd=ROOT, timeout=1800,
        )
        results["rss"] = json.loads(probe.stdout) if probe.returncode == 0 else {"error": probe.stderr[-2000:]}
        log("measuring a fresh process that warms vector partitions first")
        probe = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--rss-probe", str(store_path), "--dimensions", str(args.dimensions),
             "--queries-file", str(queries_file), "--warm"],
            capture_output=True, text=True, cwd=ROOT, timeout=1800,
        )
        results["rss_warmed"] = json.loads(probe.stdout) if probe.returncode == 0 else {"error": probe.stderr[-2000:]}
        results["evaluation"] = evaluate(results, args.memories)
    finally:
        if temporary:
            shutil.rmtree(temporary, ignore_errors=True)
    text = json.dumps(results, indent=2, sort_keys=True, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        log(f"wrote {args.output}")
    summary = {
        "memories": results["build"].get("rows", {}).get("memories"),
        "working_context_p95_ms": results["working_context"]["context_cache_invalidated"].get("p95"),
        "correction_p95_ms": results["corrections"]["latency_ms"].get("p95"),
        "recall_p95_ms": results["recall_and_context"]["recall_ms"].get("p95"),
        "recall_plus_context_p95_ms": results["recall_and_context"]["recall_plus_context_ms"].get("p95"),
        "concurrent_recall_p95_ms": results["concurrent"]["recall_ms"].get("p95"),
        "indexing_lag_p95_ms": results["concurrent"]["indexing_lag_ms"].get("p95"),
        "rss_after_queries_mib": round((results["rss"].get("max_rss_bytes_after_queries") or 0) / 2**20, 1),
        "full_scans": len(results["query_plans"]["full_scans_of_large_tables"]),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
