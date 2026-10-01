# ADR 0001: Owner, origin, applicability, epistemic status, and caller authority

Status: accepted for AIVA IPC v1 and storage schema 5.

## Context

Memoripy v4 stores a single `MemoryScope` (user, agent, run, project,
organization, namespace) that is used at the same time as the record's origin,
its applicability, and an access filter. An empty scope means "unrestricted".
Callers can declare their own trust level, source type, and explicit-write
metadata. The baseline reproduction (`docs/aiva/baseline.md`) shows the
consequences: a preference captured in run A is invisible in run B, a nested
`metadata.memory` in a user message becomes an authoritative policy, and a
model can choose the subject of an extracted memory.

## Decision

The AIVA profile stores four separate concepts in separate fields.

1. **Owner and access.** Every row carries a mandatory `owner_id`. The owner is
   never taken from a request body; it is derived from the caller's verified
   authority (a broker-issued capability token at the daemon boundary, or a
   `CallerAuthority` constructed by trusted in-process code). An empty or
   missing owner is an error, never "all owners". Read by ID, history, explain,
   export, change signals, traces, relations, and erasure use the same owner
   predicate as search. Objects of another owner are reported as `not_found`
   so that IDs are not an existence oracle.
2. **Origin.** Where information came from: session, activity, project,
   application, connector, source document, speaker, observation time. Origin
   is provenance. It never restricts or widens where a memory applies.
3. **Applicability.** Where and when a memory should influence behaviour:
   `personal` (every context of the owner), `project:<id>`, `activity:<id>`
   (a task), or `session:<id>`, plus a valid-time interval. Durable preferences
   and standing constraints default to `personal` even when stated inside a
   project; explicit phrases ("for this project", "for now", "this time")
   narrow them. Plain imperatives about the current task ("Keep the original
   scene") apply to the originating activity.
4. **Epistemic status.** `claim`, `observation`, `inference`, `hypothesis`,
   `confirmed`, `disputed`, or `retracted`. It is independent of lifecycle
   status (`active`, `pending`, `superseded`, `suppressed`, `erased`,
   `quarantined`, `stale`) and of lesson promotion (`proposed`, `supported`,
   `validated`, `deprecated`).

Caller authority is a set of capabilities (for example `memory.read`,
`memory.capture`, `memory.correct`, `memory.erase`, `memory.erase.broad`,
`memory.attest`, `memory.admin`) plus the source classes the caller may submit
and the projects it may read. The service derives trust from the source class,
never from a supplied `trust_level`, `authoritative` flag, writer ID, nested
`metadata.memory`, or an imported record. Tool output is an origin, not an
endorsement: a trusted adapter may attest specific structured fields, while
free text inside tool output remains external content.

A remembered permission is not an executable grant, a remembered task is not
the scheduler's source of truth, and a stored procedure is not proof that a
capability passed the registry's tests. Memory results carry these labels
explicitly.

## Consequences

- A preference learned in session A is visible in session B (applicability
  `personal`), while a project-B exception never appears in project A.
- A compromised or confused model can propose content, but cannot choose the
  owner, trust, approval, or authorization of what is stored.
- Legacy `MemoryScope` stays unchanged for `MemoryClient`; the legacy engine
  receives the shared semantic and admission fixes, but keeps its scope model.
- Peer UID alone does not authenticate a caller. The deployment must keep
  untrusted same-UID code away from the socket, the store directory, and the
  broker key (see `docs/aiva/threat-model.md`).
