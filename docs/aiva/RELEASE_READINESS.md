# Memoripy AIVA: release readiness

**Verdict: ready for owner review and a pre-release, not for a production
claim.** The mandatory deterministic safety and correctness gates pass. The
performance targets are met at 10k and 100k memories on the development machine, which is not the reference environment. Live-model quality was measured on one local provider
path only, on a small author-labeled set, so model portability and
open-domain quality are not claimed. Nothing has been committed, published,
merged, or deployed; those decisions belong to the owner (below).

## Gates (plan §14.1)

| Gate | Result | Evidence |
|---|---|---|
| Owner isolation | pass, 0 failures | A11, A32, property test over owners/projects (60 examples default, 500 run) |
| Modality preservation | pass, 0 failures | A01–A04, A19, modality property test; 0 polarity inversions in the live run |
| Correction visibility | pass | A14, A23, interleaving property test, demonstration |
| Stale-job fencing | pass | A14, A25, A28, reflection fencing tests, demonstration |
| Required-context completeness | pass | A22, required-context tests; context reports `insufficient_context_budget` instead of dropping rules |
| Erasure behaviour | pass | A28–A31, residue negative controls in both SQLite configurations, demonstration receipt `complete` |

A finite suite does not prove universal safety. The tested boundary is the
scenarios in `IMPLEMENTATION_STATUS.md`, the generated inputs of the
property tests, and the synthetic benchmark corpora.

## Quality (measured)

* **Versus an append-only FTS baseline** (`quality.json`, 132 questions in
  10 categories, deterministic extractor, no model): AIVA top-1 accuracy
  1.000 [0.972, 1.000] with 0 wrong top answers and 0 unlabelled exposures of
  planted external instructions; baseline 0.530 [0.446, 0.613], 47 wrong top
  answers (stale values after updates and corrections, considered options
  instead of decisions, the planted instruction), 12 unlabelled instruction
  exposures. Earlier runs missed one scope question now and then (an
  unrelated preference ranked above the one asked about); the cause, equal
  scores inside the predicate lane, was fixed and has a regression test.
* **Multilingual** (`multilingual.json`, 47 author-labeled sentences,
  deterministic parser): precision 1.00 in English, Turkish, and Azerbaijani
  and 0.83 code-mixed; recall 1.00 English, 0.73 Turkish, 0.88 Azerbaijani,
  0.83 mixed; all reported spans exact; every sentence with nothing durable
  abstained. Misses are attributed (Turkish and Azerbaijani favorites,
  Turkish "tercih ederim" preferences and "karar verdik" decisions, an
  English verb inside a Turkish rule). This is a regression baseline for these
  forms, not a coverage claim.
* **Live models** (`live-ollama.json`, one local provider path): see
  `providers.md`. Extraction with qwen3:8b: precision 0.957 [0.858, 0.988],
  recall 0.949 [0.831, 0.986], 0 polarity inversions, 0/8 negatives admitted,
  8 duplicate interpretations of rules and preferences. Embeddings with
  nomic-embed-text: 10/12 paraphrases within the top 3, 0/6 unrelated
  questions answered.

## Performance (measured; not the reference environment)

Development machine: Apple M3 Pro (11 cores, 18 GiB), macOS, APFS on the
internal SSD, CPython 3.13.2, SQLite 3.53.0, numpy 2.5; hashing embedder (256
dimensions) in place of a model; exact vector search; `synchronous=FULL`,
WAL. The fixture is built through the real capture pipeline. Results:
`benchmarks/aiva/results/perf-10k.json`, `perf-10k-run2.json`,
`perf-100k.json`.

**10k memories** (10,641 memories from 20,000 events spanning January to
April 2019; evidence p50 102 and p95 1,315 characters; database 175 MiB;
built at 201 events/s). Two runs on the same store with the final code; each
run adds its own corrections and captures, so the states differ slightly.

| Measurement | Run 1 | Run 2 | Target |
|---|---|---|---|
| Working-context refresh, p50 / p95 / p99 (ms) | 26.0 / 41.5 / 67.9 | 27.9 / 63.6 / 103.7 | p95 ≤ 75 |
| Durable correction acknowledgment, p50 / p95 (ms) | 2.4 / 16.2 | 2.2 / 15.2 | p95 ≤ 150 |
| Recall, p50 / p95 / p99 (ms) | 17.8 / 43.9 / 116.8 | 16.2 / 36.9 / 58.1 | |
| Recall + context assembly, p50 / p95 / p99 (ms) | 44.6 / 103.7 / 137.5 | 41.7 / 99.0 / 236.5 | p95 ≤ 250 |
| Query embedding (hashing, in process), p95 (ms) | 0.4 | 0.3 | reported separately |
| Concurrent: 4 clients at 5 recalls/s total, recall p50 / p95 / p99 (ms) | 27.0 / 73.3 / 214.1 | 22.5 / 62.8 / 220.0 | functional |
| Concurrent: achieved rates (recalls/s, events/s), errors | 5.0, 1.0, none | 5.0, 1.0, none | 5 and 1 |
| Indexing lag, capture to materialized memory, p50 / p95 / max (ms) | 6.4 / 15.8 / 35.0 | 5.8 / 10.2 / 31.0 | |
| Max WAL during the concurrent run | 3.0 MiB | 2.3 MiB | |
| One correction: memories rewritten / rows changed / WAL pages | 1 / 33.6 / 76.3 | 1 / 33.9 / 83.2 | no unrelated rewrites |
| One small capture + extraction: rows changed / WAL pages | 22.7 / 63.2 | 24.9 / 64.2 | |
| Fresh process: open, first context (cold / after warm-up), RSS | 11 ms, 389 / 55 ms, 143 MiB | 10 ms, 386 / 71 ms, 143 MiB | |
| Statements on the context path / full scans of large tables | 83 / 0 | 83 / 0 | |

The working-context refresh renders every applicable required rule: this
store has 1,021 active required rules for the owner (661 personal, 360
project-scoped), more than fit in 1,500 tokens, so the pack reports
`insufficient_context_budget` (by design).

**100k memories** (100,418 memories from 240,000 events spanning 2019 to
mid-2022; 340,418 vectors; database 1.8 GiB; built through the pipeline in
76 minutes of process time, 66 events/s on average). Measured with the final
code on the built store.

| Measurement | Result | Target |
|---|---|---|
| Working-context refresh, p50 / p95 / p99 (ms) | 27.3 / 44.5 / 72.9 | p95 ≤ 75 |
| Durable correction acknowledgment, p50 / p95 (ms) | 5.8 / 22.4 | p95 ≤ 150 |
| Recall, p50 / p95 / p99 (ms) | 71.2 / 242.4 / 525.3 | |
| Recall + context assembly, p50 / p95 / p99 (ms) | 76.1 / 149.7 / 255.9 | p95 ≤ 750 |
| Service RSS after 100 contexts (fresh process, exact vectors, 256 dimensions, numpy float32) | 899 MiB (vector partitions 285 MiB) | ≤ 1 GiB |
| Concurrent: recall p50 / p95 / p99 (ms) | 79.3 / 238.2 / 8,094 | functional |
| Concurrent: achieved rates (recalls/s, events/s), errors | 4.99, 1.0, none | 5 and 1 |
| Indexing lag p50 / p95 / max (ms) | 8.7 / 47.6 / 164.2 | |
| Maintenance runs during the concurrent phase (ms) | 29, 2, 14, 4, 1 | bounded |
| One correction: memories rewritten / rows changed / WAL pages | 1 / 31.5 / 84.8 | no unrelated rewrites |
| Open after a clean shutdown | 10 ms (quick_check skipped; it takes about 60 s on this file and still runs after a crash or outside change) | |
| First context in a fresh process: cold / after `warm()` | 7.6 s / 0.47 s (warm-up itself 9.7 s) | |
| Statements on the context path / full scans of large tables | 80 / 0 | |

The concurrent phase's p99 of 8.1 s is its first recall loading the vector
partitions in a fresh instance: reading about 340,000 vectors from a cold
1.8 GiB file takes 7–10 s. The daemon starts that load in the background
right after it reports ready, so it is paid once per start, not per query;
a query that arrives before it finishes waits for it.

The first complete 100k run, before the scale fixes listed in
`IMPLEMENTATION_STATUS.md`, measured recall p95 5.4 s, recall plus context
p95 6.6 s, working-context refresh p95 214 ms, and maintenance runs of up
to 7.4 s under load. It is kept only as the record that found those defects.

## Packaging and release safety

* `python -m build`: wheel and sdist built; `twine check`: both PASSED. The
  wheel contains all `memoripy.aiva` and `memoripy.repositories` modules.
* Clean environment: a new virtual environment with only the wheel installed
  ran `aiva-memoryd init-key`, `issue-token`, `serve` (ready line), and
  `aiva-memory capture`, `recall` ("I live in Porto"), `health`, then a clean
  SIGTERM shutdown with no WAL left behind; `python -m memoripy eval` passed
  5/5 from the wheel. Repeated with a wheel built from the final code.
* Release workflows: `.github/workflows/` is unchanged. `publish-pypi.yml`
  is still `workflow_dispatch`-only, requires `publish=true`, runs only from
  `refs/heads/master`, and publishes the artifacts of an existing release;
  `tests/test_publish_workflow.py` passes. CI runs the AIVA tests through
  `unittest discover -s tests` (the `tests/aiva` package is discovered).

## Risks and limitations

* **Not measured on the reference environment** (2 vCPU, 4 GiB). The
  development machine is much faster per core; the targets met here are not
  shown for the reference environment.
* **Windows CI legs are unverified.** The daemon, socket, and permission tests
  skip without Unix sockets; the store tests should run but were not run on
  Windows here.
* **SQLite WAL-reset bug.** SQLite before 3.51.3 (except the 3.44.6 and
  3.50.7 backports) is refused in `strict` mode unless the distribution
  attests a fix. Ubuntu 24.04's 3.45.1 needs an attestation or `permissive`.
* **Same-UID workers** can read anything the broker can; separate UIDs are a
  deployment requirement that the tests cannot check without root.
* **Model portability** is not claimed: one provider path was run.
* **Duplicate interpretations**: a model's re-worded rule or preference is
  stored next to the parser's; profile facts are merged.
* **Required rules scale with their number**: every refresh renders every
  applicable required rule (up to 500); the 10k synthetic store, with 1,021
  active required rules, exceeds a 1,500-token budget and correctly reports
  `insufficient_context_budget`.
* **Write amplification**: a correction touches about 30 rows and tens of WAL
  pages (indexes on `memories`, FTS, versions, change log); fine for SSDs at
  personal scale, worth revisiting if write rates grow.
* **Physical erasure** is limited to the database, its WAL, and managed
  backups; receipts list what lies outside.

## Decisions for the owner

1. **Version.** The package is still `0.4.0`. The AIVA profile adds a new
   store format (schema 5), a service, and public APIs; a minor version bump
   (for example `0.5.0` or `0.5.0rc1`) is suggested, but not made.
2. **Commit and branch.** All changes are uncommitted on `master`. Suggested:
   review, then commit on a branch and open a PR.
3. **CI.** Consider adding an AIVA service smoke step to the `package` job
   (install the wheel, `aiva-memoryd check-sqlite --policy permissive`, start
   the daemon, capture and recall through `aiva-memory`). It was not added
   because it could not be run in CI from here.
4. **SQLite policy on Linux runners and targets**: provide an attestation for
   distribution builds with the WAL-reset fix, or run `permissive` knowingly.
5. **Second provider path** for a portability claim (for example a hosted
   OpenAI-compatible endpoint), and a blind-reviewed labeled set for quality
   claims.
