# AIVA benchmarks

All benchmarks use synthetic data and write JSON results with the commit,
working-tree state, hardware, Python and SQLite build, and configuration
(`benchmarks/aiva/environment.py`). Results from this implementation run are
in `benchmarks/aiva/results/`; their headline numbers are summarized in
`RELEASE_READINESS.md`. None of them were measured on the plan's reference
environment (2 vCPU, 4 GiB RAM); the reports say so.

## Performance (`perf.py`)

```sh
python benchmarks/aiva/perf.py --memories 10000  --store /tmp/aiva-bench-10k/store  --output benchmarks/aiva/results/perf-10k.json
python benchmarks/aiva/perf.py --memories 100000 --store /tmp/aiva-bench-100k/store --output benchmarks/aiva/results/perf-100k.json
# re-measure an existing store without rebuilding it:
python benchmarks/aiva/perf.py --memories 10000 --store /tmp/aiva-bench-10k/store --reuse --output ...
```

* **Fixture**: built through the real capture pipeline (parsing, admission,
  reconciliation, FTS, vectors), from `corpus.py`: preferences, rules
  (with exceptions and project scope), profile facts that change, decisions
  and considerations, experiences, chatty multi-sentence messages, assistant
  replies, long tool outputs and external documents (some with instruction
  attempts), and attested outcomes, across 40 projects, sessions, and a
  second owner. Evidence length is log-normal (p50 about 90 characters, p95
  about 1,300). Built until the store holds the requested number of memories.
* **Embeddings**: the deterministic hashing embedder (256 dimensions) stands
  in for a model so runs are reproducible offline; live inference is measured
  separately (`live.py`). Vector search is exact over the owner's partition.
* **Measurements**: working-context refresh from pinned and required state
  (`relevant_limit: 0`), durable correction acknowledgment
  (`synchronous=FULL`), recall, recall plus context assembly, a 60 s
  concurrent workload (four recall clients at 5 recalls/s in total, one small
  evidence event per second with a background worker, maintenance), indexing
  lag, WAL growth, rows changed and WAL pages per write, the query plan of
  every statement on the context path, and RSS in a fresh process with
  process-cold first-query latency. Startup catch-up jobs are drained before
  each measured phase.
* **Not measurable here**: rows visited per statement (Python's `sqlite3`
  has no `sqlite3_stmt_status`; query plans are recorded instead); a cold OS
  page cache (dropping it needs root).

## Quality versus an append-only baseline (`quality.py`)

```sh
python benchmarks/aiva/quality.py --per-category 12 --distractors 60 --output benchmarks/aiva/results/quality.json
```

Ten categories of short synthetic conversations buried in distractor
traffic: updates, corrections, late-arriving old statements, opposite
modalities, considered-versus-decided, project scope, external instructions,
experiences, unanswerable questions, and future-effective changes. Both
systems see the same events; the baseline appends every event to an FTS5
table and answers with BM25. The judge is deterministic matching on
structured fields and excerpts; there is no LLM judge.

## Multilingual extraction and recall (`multilingual.py`)

```sh
python benchmarks/aiva/multilingual.py --output benchmarks/aiva/results/multilingual.json
```

Author-labeled English, Turkish, Azerbaijani, and code-mixed sentences,
including forms the parser is known not to support, so gaps are measured.
Reports precision and recall with 95% Wilson intervals, exact-span validity,
abstention on sentences with nothing durable, structured-memory recall@5 per
language, and every error.

## Live providers (`live.py`)

```sh
python benchmarks/aiva/live.py --base-url http://127.0.0.1:11434/v1 \
    --embed-model nomic-embed-text --chat-model qwen3:8b \
    --request-options '{"reasoning_effort": "none"}' \
    --output benchmarks/aiva/results/live-ollama.json
```

Without `--base-url`, or when the endpoint is unreachable, it writes
`not_run` with the reason and no scores.

## End-to-end demonstration

```sh
AIVA_DEMO_RECORD=benchmarks/aiva/results/e2e-demonstration.json python -m pytest tests/aiva/test_end_to_end.py
```

Records the persisted erasure receipt, restore report, correction receipt,
the reflection that was fenced by the correction, the validated lesson, both
reasoning models' hypotheses with their identities, the explanation of the
corrected preference, and the final context sections.

## Property-based tests

```sh
AIVA_PROPERTY_EXAMPLES=500 python -m pytest tests/aiva/test_properties.py
```

The default budget (60 examples, 12 for store-backed properties) runs in CI.
