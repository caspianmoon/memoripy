# AIVA memory protocol, version 1

`aiva-memoryd` speaks JSON-RPC 2.0 over a Unix-domain socket. There is no TCP
listener. Schemas for every method, the envelopes, and the token claims are
exported to `schemas/aiva/v1/` (`python -m memoripy.aiva.schema --write
schemas/aiva/v1`; a test fails if the files drift from the code). Clients:
`memoripy.aiva.client.AivaMemoryClient` (Python) and
`examples/aiva/rust-client` (Rust, standard library only).

## Framing

Each message is a 4-byte big-endian unsigned length followed by that many
bytes of UTF-8 JSON. Frames larger than the server's limit get an
`invalid_request` error and the connection is closed.

## Session

The first request on a connection must be

```json
{"jsonrpc": "2.0", "id": 1, "method": "session.hello",
 "params": {"api_version": 1, "capability": "amc1.<claims>.<mac>"}}
```

The server verifies the token against the peer's kernel credentials (a token
bound to a UID works only from that UID). Any other first request gets
`permission_denied`. The result describes the session: owner, principal,
capabilities, source classes, projects, expiry.

## Envelope

Results:

```json
{"jsonrpc": "2.0", "id": 7, "result": {
  "api_version": 1, "outcome": "ok", "owner": "owner:alice",
  "revision": 42, "privacy_epoch": 0, "data": {...}, "meta": {"duration_ms": 3}}}
```

`outcome` is a domain outcome (`ok`, `accepted`, `insufficient_evidence`,
`insufficient_context_budget`, `degraded`, …), not an error. Errors use
JSON-RPC errors with `data.error_code`:

| error_code | JSON-RPC code |
|---|---|
| invalid_request, invalid_evidence | -32602 |
| permission_denied | -32001 |
| not_found | -32004 |
| stale_revision | -32009 |
| scope_conflict | -32010 |
| insufficient_context_budget | -32011 |
| provider_unavailable | -32012 |
| extraction_pending | -32013 |
| store_unavailable | -32014 |
| storage_full | -32015 |
| erasure_incomplete | -32016 |
| idempotency_conflict | -32017 |
| deadline_exceeded | -32018 |
| cancelled | -32019 |
| overloaded | -32020 |
| revoked_source | -32021 |
| unsupported | -32022 |
| internal | -32603 |

## Deadlines, cancellation, backpressure

* `params.meta.deadline_ms` (or the server default) bounds a request; writes
  that have not started by their deadline are never executed.
* `{"jsonrpc": "2.0", "method": "$/cancel", "params": {"id": 7}}` cancels an
  in-flight request; it answers `cancelled`.
* Requests beyond `max_inflight_per_connection` or `max_inflight_total` get
  `overloaded` immediately instead of queueing without bound.

## Methods

| Method | Capability | Purpose |
|---|---|---|
| `session.hello` | token | open the session |
| `capabilities`, `health` | any / filtered for non-admin | service description and status |
| `capture` | `memory.capture` + allowed source classes | record events; durable acknowledgment before interpretation |
| `capture.status`, `capture.await` | `memory.capture` or `memory.read` | follow a capture to materialization |
| `recall` | `memory.read` | search with scope, valid/known time, `min_revision` |
| `context.build` | `memory.read` | required + working + relevant + uncertain context with token accounting |
| `working_set.get`, `working_set.update` | `memory.working_set` | activity working sets |
| `changes.read` | `memory.changes` or `memory.read` | change signals after a cursor |
| `inspect`, `history`, `explain` | `memory.inspect` | one memory, its versions, its sources and reasoning |
| `correct` | `memory.correct` | new current version, history kept; idempotency keys |
| `applicability.update` | `memory.correct` | change where a memory applies |
| `suppress` | `memory.suppress` | exclude from retrieval without erasing (reversible) |
| `erase.preview`, `erase.commit`, `erase.status` | `memory.erase` (+ `memory.erase.broad`) | auditable erasure |
| `export` | `memory.export` | the owner's memory as JSON |
| `feedback` | `memory.feedback` | credit named memories; never invents success |
| `maintenance.reflect` | `memory.reflect` | run reflection now |
| `maintenance.status` | `memory.read` | job and telemetry status |
| `backup.create` | `memory.admin` | managed backup |
| `import.preview`, `import.commit` | `memory.import` | schema-4 import |

Unknown methods answer `unsupported`. Parameters are validated against the
schemas; unknown fields and privileged fields (`owner`, `trust`,
`authority`, `confirmed`, `force`, …) are refused.

## Read-your-writes

Writes are committed before they are acknowledged and return the owner
revision they produced. A read given that revision as `min_revision` either
reflects it or fails with `stale_revision`; it never answers from an older
state (A23).

## Idempotency

`capture` deduplicates by `source_event_id`. `correct` and other writes accept
an `idempotency_key`; replaying the same key and body returns the original
result with `replayed: true`, and the same key with a different body fails
with `idempotency_conflict` (A27).
