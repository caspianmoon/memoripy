# Memoripy AIVA baseline (Stage 0)

This file records the state of the repository before any AIVA change was made.
Every result below was produced by a command that was actually run; nothing
here is estimated.

## Checkout

| Item | Value |
|---|---|
| Repository | `caspianmoon/memoripy_aiva` (`origin`), upstream `caspianmoon/memoripy` |
| Branch | `master` (tracking `origin/master`) |
| Baseline commit | `42316ca5d49f7df3d91afbf93e65871b33c588ad` — "Harden exact-artifact PyPI publishing" (2026-08-17) |
| Dirty files at start | `memoripy_aiva_codex_plan.md` (untracked plan file only) |
| Package version | `0.4.0` (`pyproject.toml`, `memoripy.__version__`) |
| Python used for baseline | CPython 3.13.2 (Homebrew), macOS 26.7.1 arm64 (Apple M3 Pro, 11 CPUs, 18 GiB) |
| Other local interpreters | CPython 3.10.16, 3.11.15, 3.12.9 (Homebrew) |
| SQLite linked by all local interpreters | 3.53.0, source id `2026-04-09 11:41:38 4525003a53a7fc63ca75c59b22c79608659ca12f0131f52c18637f829977f20b` |
| FTS5 | compiled in (`ENABLE_FTS5`); `contentless_delete=1` and FTS5 `secure-delete` both probe successfully |

The baseline checkout already diverges from the plan's inspected baseline only
by the untracked plan file; no newer commits were found.

## Commands and results

All commands were run from the repository root inside a fresh virtual
environment (`python3.13 -m venv .venv && .venv/bin/python -m pip install -e '.[dev]'`).

| Command | Result |
|---|---|
| `python -m unittest discover -s tests -v` (the CI command) | 88 tests, OK, 1 skipped (`test_mcp_integration`: optional `mcp` extra not installed), 0.37 s |
| `python -m pytest` | 87 passed, 1 skipped, 0.47 s |
| `ruff check memoripy tests` (ruff 0.16.9) | 48 findings, exit 1 (26 UP037, 9 I001, 6 UP035, 4 F401, 2 B905, 1 B023). CI does not run ruff. These pre-existing findings are recorded, not fixed, because they are unrelated to AIVA. |
| `python -m memoripy eval` | 5/5 memory contracts passed |

Note: the plan lists `python -m pytest` and `ruff check` as project commands,
but CI (`.github/workflows/ci.yml`) runs `python -m unittest discover -s tests`.
New AIVA tests are written as `unittest.TestCase` classes inside packages so
that both runners discover them.

## Test tree inspected

`tests/test_memoripy_v4.py`, `tests/test_memoripy_v3.py`,
`tests/test_memoripy_v2.py`, `tests/test_benchmarks.py`,
`tests/test_mcp_tools.py`, `tests/test_mcp_integration.py`,
`tests/test_assisted_temporal.py`, `tests/test_pipeline_features.py`,
`tests/test_publish_workflow.py`, `tests/test_tenant_gateway.py`,
`tests/test_tuning_comparisons.py`. There are no test subdirectories and no
`__init__.py` in `tests/`.

## Reproduction of the plan's verified issues

A reproduction script was run against the unchanged baseline. Each row is an
observed result, not an inference from reading the source.

| Plan issue | Reproduction | Observed on baseline | Classification |
|---|---|---|---|
| Constraint patterns drop modality (`extractors.py`) | Extract "Never overwrite original files." and "Always overwrite original files." | Both produce key `constraint_93ec44ebe2da5073` and value `overwrite original files`; through the engine the second capture is reported as `merged` into the first (1 record, 1 version) | Confirmed bug (A01) |
| Constraint pattern matches mid-sentence negation | "I don't have access to export this file." | Stored as a *constraint* with value `have access to export this file` | Confirmed bug (A03) |
| Consideration read as constraint | "We considered buying the camera, but never actually bought it." | Stored as a *constraint* `actually bought it` | Confirmed bug (A04) |
| Origin and residence conflated | "I am from Baku; I live in Istanbul." | Both become `profile_attribute` key `location`; the second supersedes the first | Confirmed bug (A05) |
| Assisted top-level list (`assisted.py`) | Model returns `[{"kind": "fact", ...}]` | `AttributeError: 'list' object has no attribute 'get'` | Confirmed bug (A20) |
| Assisted NaN confidence | Model returns `"confidence": NaN` | Candidate accepted with confidence `NaN` | Confirmed bug (A20) |
| Model controls subject/state/metadata | Model returns `subject="owner:other"`, `metadata.trust_level="authoritative"` | Candidate keeps model-supplied subject and metadata | Confirmed bug (A16) |
| Offsets interpreted against another string | Evidence text `"I  live in   Baku"` | Span `{start: 10, end: 14}` slices `"   B"` from the original text | Confirmed bug (A21) |
| Count-based scope expansion (`retrieval.py`) | 1 relevant user-scope memory ("Vim") + 5 irrelevant run-scope memories, query "Which editor do I use?" | Only tier `exact_run` searched; results are the 5 irrelevant notes; `Vim` never considered | Confirmed bug (A08) |
| Unanswerable query padded | 6 unrelated high-trust policies, query "What is the capital of Mongolia?" | 5 results returned, `abstained=false` | Confirmed bug (A10) |
| Recall uses write transactions (`engine.py`) | Default `search` + `context.build` | 2 repository write transactions | Confirmed bug |
| `forget` is not erasure | Capture "My name is CanaryZebra42", then `forget` | Canary still present in `export()` (versions and evidence) | Confirmed (documented legacy semantics, not an erasure operation) |
| Idempotency conflict | Same idempotency key, different payload | Second call silently returns the first call's result | Confirmed bug (A27) |
| Privilege through nested metadata (`admission.py`) | User message with `metadata.memory={kind: policy, trust_level: authoritative, ...}` | Stored as `policy` with trust `authoritative` | Confirmed bug (A16) |
| Caller-declared trust | Capture item with `trust_level=authoritative`, `source_type=explicit_application_write` | Stored as authoritative explicit write | Confirmed for untrusted RPC bodies (legacy HTTP service passes bodies straight through) |
| Full-snapshot persistence (`repository.py`) | 50 explicit writes to a file store, then 1 more | `state.json` is 532,501 bytes and is rewritten (plus a full backup copy) on every write; 1 small write took 49 ms | Confirmed |
| SQL adapter is not incremental (`postgres_repository.py`) | Source inspection | Deletes and reinserts the projection table and stores canonical state as one JSON payload on every transaction | Confirmed by inspection; PostgreSQL was not run |
| Silent hashed-embedding fallback | Embedding model raises on every call | Memory stored with a 128-dim hashed vector; no status change | Confirmed bug (A24) |

Unverified risks at baseline (not reproduced, recorded for later checks):

- Behaviour of the legacy file store under concurrent processes beyond the
  file lock (not exercised).
- PostgreSQL adapter behaviour (PostgreSQL not available locally).
- MCP integration test (optional `mcp` extra not installed; skipped).

## Existing services and compatibility APIs (inventory)

- `memoripy.MemoryClient` / `Memory` / `AsyncMemoryClient` over `MemoryEngine`
  (`engine.py`) with `InMemoryRepository`, `FileMemoryRepository`,
  optional `PostgresRepository`.
- `MemoryService` stdlib HTTP service (`/v1`, `/v3`, `/v4` routes), optional
  FastAPI app, `TenantMemoryGateway` with hashed tenant keys, inspector,
  optional MCP v2 server (`mcp_server.py`).
- CLI `memoripy` (`audit`, `inspect`, `eval`, `recover`, `serve`,
  `inspector`, `gateway`, `key`, `mcp`, `tune`, `compare`).
- Legacy v1 `MemoryManager`/`JSONStorage`/`InMemoryStorage`.
- Release: `publish-pypi.yml` is `workflow_dispatch`-only, requires
  `publish=true`, `refs/heads/master`, an existing non-draft GitHub release,
  and uses trusted publishing; `tests/test_publish_workflow.py` guards it.
