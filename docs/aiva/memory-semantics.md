# AIVA memory semantics

This document describes what the AIVA profile of Memoripy stores, how it
interprets owner statements, and how stored memory changes over time. The
behaviour described here is implemented in `memoripy/semantics.py`,
`memoripy/reconciliation.py`, `memoripy/aiva/memories.py`, and
`memoripy/aiva/learning.py`, and is exercised by `tests/aiva/`.

## Evidence first

Every capture first stores **evidence**: the exact text an event carried,
who it came from (`source_class`, `speaker`), when it happened
(`occurred_at`), and where it happened (`project_id`, `session_id`,
`activity_id`). Evidence is durable before any interpretation runs. Memories
are interpretations of evidence and always cite it with exact spans
(zero-based, half-open Unicode code point offsets into the stored text).

## Four separate questions about a memory

A memory record keeps four properties apart (ADR 0001):

| Property | Question | Values |
|---|---|---|
| Owner | Whose memory is it? | Taken from the caller's verified authority, never from request text |
| Origin | Where did it come from? | `source_class`, speaker, origin project/session |
| Applicability | Where and when does it apply? | `personal`, `project`, `activity`, `session` scope; `valid_from`/`valid_to`; durability (`standing`, `durable`, `bounded`, `temporary`, `task`, `dated`) |
| Epistemic status | How much do we know? | `claim`, `observation`, `inference`, `hypothesis`, `confirmed`, `disputed`, `retracted` |

Saying something in a project does not make it project-scoped. A statement
applies to a project only when the owner says so ("For this project, …",
"For project Borealis, …") or when the memory kind is inherently task-bound.
Lifecycle status (`active`, `pending`, `disputed`, `quarantined`,
`suppressed`, `superseded`, `stale`, `erased`) is separate again.

## Propositions

The parser turns text into propositions with a subject, predicate,
**modality**, polarity, target or value, conditions, exceptions, and
applicability.

* Modalities: `asserted`, `must`, `must_not`, `may`, `prefer`, `cannot`,
  `intend`, `considered`. "Never overwrite originals" (`must_not`) and
  "Always overwrite originals" (`must`) share a slot but never an identity,
  so they cannot merge (A01).
* Conditions and exceptions are kept as structured qualifiers. "Do not
  overwrite unless I explicitly approve this copy" stores an
  `unless: owner_approval` exception; remembering it never grants approval
  (A02).
* "I cannot export this file" is an inability (`cannot`, durability
  `dated`), not a standing prohibition (A03).
* "We considered buying it" is a consideration, labelled
  `planned_or_considered_not_done` (A04).
* Origin (`is_from`) and residence (`lives_in`) are different predicates
  (A05).
* Temporary rules carry an end: "For the next two weeks, …", "Until
  September 20, …", "For this week, …", "… until 2026-09-20". A month-name
  date without a year means the next such date on or after the statement.
  An impossible date ("Sept 31") leaves the rule unresolved and provisional
  rather than guessed.

Identity, slot, and dimension keys decide how propositions relate:

* **identity**: the same claim (includes modality, polarity, conditions,
  exceptions, applicability);
* **slot**: competing answers to one question (single-valued predicates such
  as `lives_in`, or one rule target);
* **dimension**: the same question across scopes, used to show that a
  narrower-scope memory overrides a broader one in context (A06). In recall
  and context the narrower memory ranks first and both are labelled
  (`overrides` / `overridden_by`); neither memory is changed.

Unsupported languages produce nothing rather than a guess. Turkish and
Azerbaijani forms for residence, origin, name, and never/always rules are
supported; others are measured as misses in
`benchmarks/aiva/results/multilingual.json`.

## Authority of sources

Who said something decides what it can become:

* Rules (`constraint`, `permission`) are only admitted from owner sources
  (`owner_message`, `owner_correction`, `owner_configuration`). The same
  words in an email, tool output, or assistant message are quarantined as
  external content (A15).
* Assistant messages are what AIVA said, labelled
  `what_aiva_said_not_verified_fact`; an assistant's promise is remembered as
  a claim (commitment) by the assistant.
* Attested application observations (`application_observation` with an
  attestor) are observations. A status belongs to the task it was observed
  for: `render.status = success (task t2)` does not supersede
  `render.status = failure (task t1)`.
* Request bodies and model output can never set trust, owner, approval, or
  authority (A16).
* Model-proposed rules must point the same way as the words they cite: a
  model that labels "never overwrite the original scans" as `must`, or omits
  the modality, cannot store a `must` rule. The modality is read from the
  quote; if it cannot be, the rule is not stored.

## Time

Each memory has versions. A version has valid time (`valid_from`,
`valid_to`) and known time (`recorded_at`); events close, retract, dispute,
or suppress versions. The current value is the version effective now, chosen
by effective time, not ingest order, so a late-arriving old statement does
not replace a newer one (A12). Queries can ask "as of" a valid time and a
known time (A13). A future-effective change becomes current at its start
time; `next_change_at` drives projection refreshes.

All stored timestamps use one fixed-width UTC form
(`YYYY-MM-DDTHH:MM:SS.ffffffZ`) so that SQL comparisons are correct.

## Reconciliation

When a new proposition meets an existing slot:

* same identity from a new root: corroboration (support count rises);
* same identity from the same root (re-ingestion, recall): nothing changes
  (A18);
* a different value with an effective time after the current one: a new
  version; the old one is closed at that time;
* an opposite modality without a revision marker ("actually", "no longer",
  "from now on"): a conflict, both disputed and shown as uncertain;
* an owner correction: always wins and fences any in-flight job that read
  the old revision (A14).

## Corrections, history, and superseded wording

`correct` writes a new version and keeps the old one in history. Evidence
that supported an earlier version keeps its link with the role
`supported_earlier_version`, so it is never presented as support for the
current value, and raw evidence whose interpretation was superseded is
labelled `interpretation_superseded` in recall and context ("superseded
since, current: m:…"). The quote stays accurate as a record of what was
said.

## Experiences and lessons

* **Attempts** are recorded from outcomes with `verification` =
  `attested` (from an attesting adapter) or `assistant_claim`. An assistant
  saying a render succeeded never overrides an attested failure (A17).
* **Lessons** are derived by reflection from verified attempts. Promotion:
  - `proposed`: one success, or any counterexample, or model-proposed;
  - `supported`: successes on at least `supported_min_distinct_tasks`
    (default 2) distinct tasks and no unexplained counterexample;
  - `validated`: a later success where the lesson was applied to a held-out
    task (`applied_lesson_id`);
  - `deprecated`: after `deprecate_after_failures` (default 2) later failures.
  Lessons are scoped to their project, carry counterexamples with the
  situation keys they differ on, and are labelled
  `remembered_method_is_not_a_verified_capability` (A34).
* Reflection re-evaluates every method group touched by recent attempts
  from that group's own recent history (at most
  `max_attempts_per_method`, default 500), so new outcomes are always seen.
* A model-proposed lesson is a `hypothesis` and records which model proposed
  it (`evaluation.proposed_by`).
* **Episode summaries** are inferences with lineage to their evidence and
  decisions. Every memory interpreted from the episode's evidence fences the
  summary: a correction made while reflection runs discards the summary
  instead of letting it restate old text. A regenerated summary shows
  corrections next to the original wording ("[corrected since: …]"). Each
  episode has its own summary memory.

## Context packs

`context.build` returns:

* **required**: owner rules and identity that apply in scope. They never
  compete with relevance. If they do not fit the budget the result is
  `insufficient_context_budget` with what was omitted, not a silent drop
  (A22).
* **working**: the activity's pinned and working-set memories.
* **relevant**: a section-aware selection from a ranked pool: every section
  present (preferences, procedures, decisions, facts, experiences, …) first
  gets its best item, raw quotes are capped at half the limit, and the rest is
  filled by rank. `relevant_limit: 0` skips the search.
* **uncertain**: conflicts, hypotheses (including model-proposed lessons),
  pending extraction, stale derived memories, unresolved interpretations.
* **changes**: change signals since the caller's cursor.

The prompt text renders modality, scope, exceptions, uncertainty, and
sources; its header states that memory does not grant permissions.

## Recall

Lanes: predicate, exact, lexical (FTS5 BM25, owner-partitioned), semantic
(exact vectors over the owner's partition; eligibility is checked for ranked
candidates only, so out-of-scope items are never returned), entity, temporal,
and procedure. Results are fused with reciprocal rank fusion and gated: a
result must be found by a relevance lane, a named-entity question only
accepts memories that mention the entity, and when nothing relevant is found
the outcome is `insufficient_evidence` (A10). Lexical matching tolerates
inflection without chopping short words into other words ("serial" does not
match "serious").
