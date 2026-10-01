# Memoripy AIVA: implementation status

Plan: `memoripy_aiva_codex_plan.md`. Branch `master`, baseline commit
`42316ca5d49f7df3d91afbf93e65871b33c588ad`. All work is **uncommitted** in
the working tree; nothing was committed, pushed, merged, published, or
deployed. The package version is still `0.4.0` (see "Decisions for the owner"
in `RELEASE_READINESS.md`).

Every result below comes from a command that was run on the machine described
in `baseline.md` (Apple M3 Pro, macOS, CPython 3.13.2, SQLite 3.53.0), unless
stated otherwise. Nothing is marked complete because a class or endpoint
exists; each item names the tests or measurements that show it working.

## Stages

| Stage | Status | Evidence |
|---|---|---|
| 0 Baseline and executable contracts | Done | `baseline.md` (commands, reproductions of every issue in plan §2), ADR 0001 |
| 1 Semantics and source authority | Done | `memoripy/semantics.py`, `spans.py`, `authority.py`, `admission.py`, `assisted.py`, `extractors.py`; `tests/aiva/test_semantics.py`, `test_assisted_validation.py`, `test_legacy_regressions.py`, `test_capture.py` |
| 2 Incremental storage and durable processing | Done | `memoripy/repositories/` (SQLite schema 5, single writer, WAL, durable jobs with leases), `memoripy/aiva/jobs.py`; `test_store.py`, `test_capture.py` (A25, A26, A27) |
| 3 Recall and active context | Done | `memoripy/aiva/recall.py`, `context.py`, `vectors.py`; `test_recall.py`, `test_context.py` |
| 4 Grounded experiences and learning | Done | `memoripy/aiva/learning.py`; `test_learning.py` |
| 5 Privacy and owner control | Done | `memoripy/aiva/privacy.py`; `test_privacy.py`, `test_sqlite_fallback.py`, `test_import.py` |
| 6 Local service and integration example | Done | `aiva-memoryd`, `aiva-memory`, `schemas/aiva/v1`, `examples/aiva/rust-client`, `packaging/systemd`; `test_service.py`, `test_daemon.py` (real daemon process, Rust client) |
| 7 Scale, quality, packaging | Done, with measured gaps | `benchmarks/aiva/`, `tests/aiva/test_properties.py`, `test_end_to_end.py`, wheel build and clean install; see results and known gaps below |

## Acceptance scenarios (plan §13)

All 36 have automated tests in `tests/aiva/`; every one passes.

| ID | Test(s) | Notes |
|---|---|---|
| A01 | `test_semantics.test_a01_opposite_modalities_share_slot_not_identity` | also a property test over generated rules |
| A02 | `test_a02_conditional_exception_preserved_and_requires_os_approval`, `test_a02_approval_requirement_is_visible_and_not_a_grant` | |
| A03 | `test_a03_inability_is_not_a_prohibition` | |
| A04 | `test_a04_consideration_is_not_ownership` | |
| A05 | `test_a05_origin_and_residence_are_separate_predicates` | |
| A06 | `test_a06_project_exception_has_project_scope_and_shared_dimension`, `test_a06_project_exception_overrides_only_in_its_project`, `test_a06_project_override_ranks_first_inside_its_project_only` | the ranking test was added after the quality benchmark found the override ranked second |
| A07 | `test_a07_preference_learned_in_one_session_is_used_in_another` | |
| A08 | `test_a08_irrelevant_narrow_records_do_not_hide_relevant_broader_record`, `test_store.VectorRankingTests` | |
| A09 | `test_a09_dense_retrieval_without_shared_keywords` | fixture embedder; live: 10/12 paraphrases with nomic-embed-text |
| A10 | `test_a10_unanswerable_query_returns_insufficient_evidence`, `LexicalMatchingTests` | |
| A11 | `test_a11_same_names_in_different_projects_and_owners_are_not_merged` | property test over owners and projects |
| A12 | `test_a12_late_arriving_old_statement_does_not_replace_current` | |
| A13 | `test_a13_future_effective_change_and_known_at`, `test_a13_expiring_preference` | temporal oracle property test |
| A14 | `test_a14_correction_during_extraction_wins`, `test_reflection_is_fenced_against_concurrent_correction` | and the end-to-end demonstration |
| A15 | `test_a15_external_email_inside_tool_result_cannot_become_owner_policy` | |
| A16 | four `test_a16_*` tests | |
| A17 | `test_a17_assistant_claim_does_not_override_attested_failure` | |
| A18 | `test_a18_reingestion_and_recall_do_not_corroborate` | |
| A19 | three `test_a19_*` tests | |
| A20 | four `test_a20_*` tests | |
| A21 | `test_a21_turkish_and_azerbaijani_profile_forms`, span property tests | measured report: `benchmarks/aiva/results/multilingual.json` |
| A22 | `test_a22_required_constraints_exceeding_budget_are_reported_not_dropped` | |
| A23 | `test_a23_read_your_writes_through_returned_revision` | |
| A24 | `test_a24_embedding_model_change_uses_coherent_generation`, `test_reembedding_walks_the_store_once` | |
| A25 | `test_a25_killed_worker_resumes_without_loss_or_duplication` | kills a real subprocess |
| A26 | three `test_a26_*` tests | disk full via page quota |
| A27 | `test_a27_idempotency_key_conflict` | |
| A28 | `test_a28_erase_source_with_derived_lesson_and_pending_index_job` | |
| A29 | `test_a29_restore_applies_revocations_before_activation`, `test_a29_restore_refused_when_ledger_cannot_be_checked`, `test_restore_keeps_receipts_catalog_and_manages_the_replaced_database` | |
| A30 | `test_a30_suppress_is_not_erase` | |
| A31 | `test_a31_outside_boundary_retention_makes_receipt_incomplete` | |
| A32 | `test_a32_by_id_surfaces_have_the_same_isolation_as_search` | |
| A33 | `test_a24_a33_provider_unavailable_degrades_explicitly` | |
| A34 | `test_a34_one_success_with_counterexample_is_scoped_and_provisional` | |
| A35 | `test_a35_worker_token_is_limited_to_its_profile`, token tests | a separate-UID sandbox needs root and was not tested; documented in `threat-model.md` |
| A36 | `test_a36_telemetry_overflow_is_visible_and_does_not_block` | |

## Final end-to-end demonstration (plan §15)

`tests/aiva/test_end_to_end.py`, run 10 times consecutively on the final code
without failure.
A synthetic zine project: alternatives considered and one decided; a
project rule protecting the original scans; a temporary exception that
expires; an external message with useful information and an instruction
attempt (kept as labelled external evidence, never policy); a worker failure
then successes, giving a negative and a supported lesson; a preference
correction landing while reflection runs (the stale episode summary is
discarded and later regenerated with "[corrected since: …]"); a restart with a
different reasoning-model adapter (no re-embedding; each model's hypothesis
records its identity); the right project context; the learned method applied
to a held-out task (validated); erasure of one message and of a pending job
referencing it, then proof that it does not return through recall, context,
summaries, exports, jobs, raw files, or restoring an older managed backup.
The erasure receipt is `complete`, its outside-boundary list names delivered
model context and source systems, and it survives the restore. The recorded
receipts are in `benchmarks/aiva/results/e2e-demonstration.json`.

## Defects found and fixed during Stage 7

Found by the property tests, the demonstration, the benchmarks, or the live
run. Correctness fixes have a regression test or a demonstration assertion (a
mutation check confirmed the test fails without the fix where marked ✓);
performance fixes are covered by the benchmarks, not by tests:

* Span finder could cite half of a ligature (`ﬁ`→`fi`); spans now cover whole
  clusters (property test).
* Python client opened two sessions for `with Client(...).connect()` and
  leaked the socket of a rejected hello.
* Leading "Until <date>," and "For this week," dropped the whole rule;
  month-name and weekday end dates added; `until` makes a rule temporary.
* Episode summaries of different episodes merged into one memory ✓.
* A correction made during reflection did not fence episode summaries
  derived from the corrected memory's evidence.
* Citations and `explain` presented evidence of a superseded value as
  support for the current one; superseded quotes were unlabelled.
* Context selection let raw quotes crowd out the procedure a task needed
  (flaky in about 1 of 4 runs).
* Episode summaries quoting erased evidence were only marked stale, leaving
  the text in the database and backups until a later job.
* FTS5 deletes leave erased terms in index pages, with and without
  `secure-delete`; erasure now rewrites the index, and verification checks
  index storage ✓ (negative control in both SQLite configurations).
* Old-SQLite fallback (no `contentless_delete`/`secure-delete`) had no tests;
  the erasure, restore, recall, and capture suites now also run in that mode.
* Restore dropped erasure receipts and the catalog of newer backups, and left
  the replaced database as an unmanaged file outside later erasures.
* Backup rewrites matched only the ids being erased, not other copies of the
  same content; they now apply the whole revocation ledger.
* Recall ranked a general preference above the project's own override (A06).
* Lexical stemming chopped "serial" into "seri", matching "serious".
* Semantic search fetched every eligible rowid per query (O(store)); id
  lookups used owner-prefixed indexes; required-rules query could not use an
  index; no planner statistics. At 10k memories recall p95 went from 172 ms
  to about 30 ms and working-context refresh p95 from 269 ms to about 35–40 ms
  (see `RELEASE_READINESS.md`).
* Reflection read the *oldest* N attempts, so new outcomes stopped being
  learned once an owner had more than N ✓.
* Attested statuses of different tasks superseded each other in one slot.
* Re-embedding rescanned the store for every batch (quadratic).
* A model omitting a rule's modality stored `must` for "never …" ✓.
* The extraction prompt did not state the accepted values; every live-model
  candidate was rejected. Model memories used the owner id as subject and
  their own keys, duplicating parser memories in separate slots.
* `relevant_limit: 0` was silently turned into 12.
* Reflection wrote episode summaries and lessons without embeddings; they
  were invisible to semantic recall until the next restart, whose catch-up
  sweep then paid the whole backlog (51 s on a 31k store) ✓.
* Projection refresh decoded a memory's entire version history on every
  update; it now reads only versions that can still take effect (an
  equivalence test compares both at many moments). With the other ingestion
  fixes, extraction at about 32k memories went from 24 s to 7.5 s per 1,000
  events.
* `capture.await` could return a pending result instead of
  `deadline_exceeded` when the request deadline expired between two checks
  (seen as a 1-in-4 test failure; now a deterministic test).

The first complete 100k run (recorded below as superseded) missed the recall
and context targets badly: recall p95 5.4 s, recall plus context p95 6.6 s,
working-context refresh p95 214 ms, and an open time of 25–69 s. Profiling
that store found, and these changes fixed:

* Full-text queries ORed every content word, so words present in a sixth of
  all documents ("prefer") made each query score and sort tens of thousands
  of rows. Words in more than 2% of the owner's documents are now left out
  of the full-text query (the rarest is kept if all are common); they still
  count for coverage. Document frequencies come from `fts5vocab` with range
  lookups (an equality lookup scans the vocabulary).
* The predicate lane ("what do I prefer") loaded and sorted every
  preference; the planner also chose the `valid_from` index because the
  validity filter looked indexable. Validity filters now never drive index
  choice, and an `(owner, predicate, updated_at)` index serves the lane.
* Inside the predicate lane every preference had the same score, so an
  unrelated preference could outrank the one the question named (the
  quality benchmark's occasional miss). Candidates are now ordered by how
  much of the question they cover ✓.
* Required rules were all loaded and sorted on every context build; an
  `(owner, required, kind, created_at)` index lets the query stop after the
  first 500 applicable rules.
* Finished jobs were never deleted (over 300,000 rows), and the context's
  freshness check counted all of them; finished jobs are now pruned after
  `job_retention_days` (7) and only active statuses are counted.
* Every open ran `PRAGMA quick_check` over the whole file (59 s at 1.9 GB).
  A clean close now records the database's size and mtime; the next open
  skips the check only if they match exactly, so a crash, a restore, or any
  outside change still triggers it.
* Projection refresh used a per-version subquery to find open versions,
  which cost 90 ms on a slot with 2,000 versions; versions now record when
  they ended (`ended_at`, kept by the writer, backfilled by an additive
  migration) and an index makes "open at T" a range scan.

The benchmark corpus also had to be fixed: its clock advanced past the real
present at 100k scale (future-dated statements are future-effective
memories), and its templates repeated so much that most events only
corroborated old memories. It now starts in 2019 and uses generated names,
so 95% of owner statements are distinct.
* The unused `bounded_retention_days` setting was removed rather than
  documented as if it worked.

## Commands run and results (final state)

Run from the repository root with `.venv` (CPython 3.13.2, `pip install -e '.[dev]'` plus numpy) unless noted.

| Command | Result |
|---|---|
| `python -m pytest` | 347 passed, 1 skipped (`test_mcp_integration`, optional `mcp` extra) |
| `python -m unittest discover -s tests` (the CI command) | 348 tests OK, 1 skipped |
| same, CPython 3.10.16 venv without numpy | 348 tests OK, 2 skipped (MCP; numpy/python ranking parity needs numpy) |
| `python -m pytest tests/aiva` | 260 passed |
| `AIVA_PROPERTY_EXAMPLES=500 python -m pytest tests/aiva/test_properties.py` | 7 passed (pure properties also run once at 1,500 examples) |
| `python -m pytest tests/aiva/test_end_to_end.py`, 10 consecutive runs on the final code | 10/10 passed |
| `python -m pytest -W error::ResourceWarning tests/aiva/test_service.py tests/aiva/test_daemon.py` | passed (no leaked sockets or pipes) |
| `ruff check` on all new AIVA code, tests, and benchmarks | all checks passed |
| `ruff check memoripy tests` | 45 findings, all pre-existing in legacy files (baseline: 48) |
| `python -m memoripy eval` | 5/5 contracts passed |
| `python -m build` and `twine check dist/*` (output outside the repo) | wheel and sdist built; both PASSED |
| clean venv: `pip install memoripy-0.4.0-py3-none-any.whl`, then `aiva-memoryd init-key`, `issue-token`, `serve`, `aiva-memory capture`/`recall`/`health`, SIGTERM; `python -m memoripy eval` | ready, recall answered "I live in Porto", clean stop, no WAL left, eval 5/5 |
| `cargo build` and run of `examples/aiva/rust-client` against the daemon (in `test_daemon.py`) | passed (cargo 1.85.1) |
| `python benchmarks/aiva/quality.py --per-category 12 --distractors 60` | AIVA top-1 1.000 (132/132) vs baseline 0.530 (see `RELEASE_READINESS.md`) |
| `python benchmarks/aiva/multilingual.py` | see `results/multilingual.json` |
| `python benchmarks/aiva/live.py --base-url http://127.0.0.1:11434/v1 …` | ran against local Ollama 0.34.4; see `providers.md` |
| `python benchmarks/aiva/live.py` (no endpoint) and with an unreachable endpoint | `not_run` with the reason, no scores |
| `python benchmarks/aiva/perf.py --memories 10000 …` (build, then two runs with `--reuse`) | all targets met; see `RELEASE_READINESS.md` |
| `python benchmarks/aiva/perf.py --memories 100000 …` (build, then the final measurement with `--reuse`) | all targets met (recall + context p95 150 ms, refresh p95 45 ms, correction p95 22 ms, RSS 899 MiB); see `RELEASE_READINESS.md` |
| `git status --porcelain .github` | empty: workflows unchanged |

## Known failures and gaps

* **Reference environment not used.** All performance numbers come from an
  Apple M3 Pro laptop, not the 2 vCPU / 4 GiB reference environment.
* **Run-to-run variance and cold starts.** Latencies on this laptop vary
  between runs (one excluded 10k run, taken while a local 8B model was
  resident, was several times slower). At 100k the first query in a fresh
  process waits 7–10 s for the vector partitions to load from a cold file;
  the daemon warms them in the background after it starts.
* **Windows**: the CI matrix includes Windows; the IPC tests skip there, and
  the store tests were not run on Windows here.
* **A35** with a real second UID was not tested (needs root).
* **Model portability**: one live provider path only; no claim made.
* **Assisted extraction duplicates**: a model's re-worded rule or preference
  is stored next to the parser's version (8 in the live set); profile facts
  are merged.
* **Turkish and Azerbaijani coverage** is limited to the listed forms;
  favorites, Turkish "tercih ederim" preferences, and "karar verdik"
  decisions are not parsed (measured misses).
* **Version chains**: projection refresh reads a memory's whole version
  history; a single slot with thousands of versions gets slower. Attested
  statuses are now per task, which removed the case that produced long chains
  in the benchmark corpus.
* **Rows visited** per statement cannot be measured from Python's `sqlite3`;
  query plans are recorded instead.

## Remaining work

Nothing in the plan's scope is left unimplemented. What remains is outside
what could be done or decided here:

1. Measure on the reference environment (2 vCPU, 4 GiB) and on Linux with a
   distribution SQLite.
2. Run the live suite against a second provider path; build a blind-reviewed
   labeled set for quality claims.
3. Run the test suite on Windows (CI will) and decide whether Windows is a
   supported target for the in-process store.
4. Decide the version, review, commit on a branch, and open a PR (see
   `RELEASE_READINESS.md`).
5. Optional improvements: merge re-worded model rules into the parser's
   slot; extend Turkish and Azerbaijani forms; bound version-history reads
   for very long slots; add an AIVA smoke step to CI.
