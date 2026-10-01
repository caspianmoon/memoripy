"""Grounded learning: episodes, attempts, lessons, and bounded reflection.

Learning distinguishes:

* an owner's statement of preference (a memory from the owner's words),
* an observed pattern (an ``inference`` that may depend on context),
* a proposed method that has not been evaluated (lesson ``proposed``),
* a procedure with independent verified outcomes (``supported``), and
* a procedure that succeeded again on a held-out case (``validated``).

Only verified outcomes count: outcomes attested by an application adapter
or reported by the owner. What the assistant said about an outcome, repeated
retrieval, and context inclusion never count as success. Promotion state is
separate from truth and visibility. Reflection never runs on every turn; it
is triggered explicitly, by a verified outcome, or by configured idle
maintenance, and it is bounded by item and time budgets.

Every lesson keeps derivation links to its source attempts and evidence. If a
source changes or is erased, the lesson is marked stale and revalidated
instead of pretending a stale summary is fresh.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from ..authority import CallerAuthority, Capability, SourceClass
from ..repositories.sqlite import SQLiteUnitOfWork, dumps, loads
from ..semantics import Applicability, Proposition, Target
from ..temporal import canonical_now, parse_datetime
from ..utils import generate_id, normalize_key, stable_hash
from .config import REFLECT_PRIORITY
from .contracts import FeedbackRequest, NotFoundError, ReflectRequest
from .jobs import LeasedJob, StaleLease
from .memories import MemoryWriter, PropositionInput, text_hash
from .privacy import compact_fulltext
from .providers import ProviderError, identity_of

if TYPE_CHECKING:
    from .facade import AivaMemory

VERIFIED = ("attested", "owner_reported")
DURABLE_FEEDBACK = frozenset({"success", "failure", "correction", "confirmation", "rejection"})


class Learning:
    def __init__(self, memory: AivaMemory):
        self.memory = memory

    # ------------------------------------------------------------------
    # feedback
    # ------------------------------------------------------------------

    def feedback(self, authority: CallerAuthority, request: FeedbackRequest | dict[str, Any]) -> dict[str, Any]:
        authority.require(Capability.FEEDBACK)
        if not isinstance(request, FeedbackRequest):
            request = FeedbackRequest.from_dict(request)
        owner = authority.owner_id
        if request.kind == "used":
            dropped = self.memory.telemetry.offer_inclusion(owner, [f"m:{memory_id}" for memory_id in request.memory_ids])
            return {"recorded": "telemetry", "durable": False, "dropped": dropped}
        owner_voice = authority.can_submit(SourceClass.OWNER_MESSAGE.value) or authority.can_submit(SourceClass.OWNER_CORRECTION.value)
        verification = "owner_reported" if owner_voice else "unverified"

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            uow.ensure_owner(owner)
            revision = uow.bump_revision(owner)
            now = canonical_now()
            for memory_id in request.memory_ids:
                row = uow.memory(owner, memory_id)
                if row is None or row["status"] == "erased":
                    raise NotFoundError("memory not found", details={"memory_id": memory_id})
            targets = list(request.memory_ids) or [None]
            events = []
            for memory_id in targets:
                event_id = generate_id("fb")
                uow.insert(
                    "feedback_events",
                    {
                        "event_id": event_id,
                        "owner_id": owner,
                        "kind": request.kind,
                        "memory_id": memory_id,
                        "context_pack_id": request.context_pack_id,
                        "task_ref": request.task_ref,
                        "caller_id": authority.principal_id,
                        "attested": 0,
                        "note": request.note,
                        "created_at": now,
                        "store_revision": revision,
                    },
                )
                events.append(event_id)
            attempt_id = None
            if request.kind in ("success", "failure") and request.method:
                attempt_id = "att_" + stable_hash(owner, request.task_ref, request.method, now)[:24]
                situation = dict(request.situation)
                uow.insert(
                    "attempts",
                    {
                        "attempt_id": attempt_id,
                        "owner_id": owner,
                        "project_id": situation.get("project_id"),
                        "task_ref": request.task_ref,
                        "method": request.method,
                        "method_key": normalize_key(request.method),
                        "situation_json": dumps(situation),
                        "status": request.kind,
                        "verification": verification,
                        "created_at": now,
                    },
                )
                if verification in VERIFIED and self.memory.config.reflection.on_outcome:
                    self.memory.jobs.enqueue(
                        uow,
                        owner_id=owner,
                        kind="reflect",
                        priority=REFLECT_PRIORITY,
                        payload={"project_id": situation.get("project_id"), "trigger": "feedback_outcome"},
                        dedupe_key=f"reflect:{situation.get('project_id') or ''}",
                    )
            uow.add_change(owner, reason="feedback.recorded", changed_ids=[memory_id for memory_id in targets if memory_id], scope={})
            return {
                "recorded": "durable",
                "durable": True,
                "event_ids": events,
                "attempt_id": attempt_id,
                "verification": verification if attempt_id else None,
                "credited_memory_ids": list(request.memory_ids),
                "note": None
                if request.memory_ids
                else "pack-level outcome recorded without crediting individual memories",
                "revision": revision,
            }

        return self.memory.store_write(unit, label="feedback")

    # ------------------------------------------------------------------
    # reflection
    # ------------------------------------------------------------------

    def reflect(self, authority: CallerAuthority, request: ReflectRequest | dict[str, Any] | None = None) -> dict[str, Any]:
        authority.require(Capability.REFLECT)
        if not isinstance(request, ReflectRequest):
            request = ReflectRequest.from_dict(request)
        if request.project_id is not None and not authority.project_allowed(request.project_id):
            from .contracts import PermissionDeniedError

            raise PermissionDeniedError(f"caller may not access project {request.project_id!r}")
        owner = authority.owner_id
        job_id = self.memory.store_write(
            lambda uow: self.memory.jobs.enqueue(
                uow,
                owner_id=owner,
                kind="reflect",
                priority=REFLECT_PRIORITY,
                payload={
                    "project_id": request.project_id,
                    "episode_id": request.episode_id,
                    "max_items": request.max_items,
                    "budget_ms": request.budget_ms,
                    "trigger": "explicit",
                },
            ),
            label="reflect.enqueue",
        )
        result: dict[str, Any] = {"job_id": job_id, "status": "queued"}
        if self.memory.config.workers == 0:
            self.memory.jobs.process_pending(max_jobs=5, timeout=max(request.budget_ms / 1000.0 * 4, 1.0))
            with self.memory.store.reader() as view:
                row = view.job(job_id)
            result = {
                "job_id": job_id,
                "status": row["status"] if row else "unknown",
                "result": loads(row["result_json"], None) if row else None,
            }
        return result

    def run_reflect_job(self, job: LeasedJob) -> dict[str, Any]:
        memory = self.memory
        config = memory.config.reflection
        owner = job.owner_id
        project_id = job.input.get("project_id")
        max_items = int(job.input.get("max_items") or config.max_items)
        budget_s = float(job.input.get("budget_ms") or config.budget_ms) / 1000.0
        started = time.monotonic()
        with memory.store.reader() as view:
            # Groups touched by recent attempts are re-evaluated from each
            # group's own recent history, so new outcomes are always seen no
            # matter how many attempts the owner has accumulated.
            groups = {
                row["method_key"]
                for row in view.attempts(owner, limit=max_items)
                if row["verification"] in VERIFIED and (not project_id or row["project_id"] == project_id)
            }
            attempts = [
                dict(row)
                for method_key in sorted(groups)
                for row in view.attempts(owner, method_key=method_key, limit=config.max_attempts_per_method)
                if row["verification"] in VERIFIED and (not project_id or row["project_id"] == project_id)
            ]
            existing_lessons = {row["memory_id"]: dict(row) for row in view.lessons(owner)}
            lesson_rows = {row["memory_id"]: dict(row) for row in view.memories(owner, list(existing_lessons))}
            episodes = view.rows(
                "SELECT * FROM episodes WHERE owner_id = ? AND summary_memory_id IS NULL AND item_count >= 3 "
                + ("AND project_id = ? " if project_id else "")
                + "ORDER BY last_event_at LIMIT 20",
                (owner, project_id) if project_id else (owner,),
            )
            episode_material = []
            for episode in episodes:
                if time.monotonic() - started > budget_s:
                    break
                idle = (parse_datetime(canonical_now()) - parse_datetime(episode["last_event_at"])).total_seconds()
                if episode["status"] != "closed" and idle < memory.config.episode_idle_gap_seconds and job.input.get("trigger") != "explicit":
                    continue
                items = [dict(item) for item in view.evidence_for_episode(owner, episode["episode_id"], limit=20) if item["status"] == "active"]
                decisions = view.rows(
                    "SELECT m.memory_id, m.summary, m.memory_revision FROM episode_items i JOIN memories m ON m.memory_id = i.item_id "
                    "WHERE i.episode_id = ? AND i.item_kind = 'memory' AND m.status = 'active'",
                    (episode["episode_id"],),
                )
                # Every memory interpreted from this episode's evidence fences
                # the summary: a correction made while reflection runs makes
                # the summary stale instead of letting it restate old text.
                evidence_ids = [item["evidence_id"] for item in items]
                interpreted = view.rows(
                    "SELECT DISTINCT me.evidence_id, m.memory_id, m.statement, m.memory_revision, "
                    # The evidence supported an earlier version, and the
                    # current one is an owner correction.
                    "(me.version_id IS NOT NULL AND me.version_id != m.current_version_id AND "
                    "(SELECT cur.action FROM memory_versions cur WHERE cur.version_id = m.current_version_id) = 'correct') AS corrected "
                    "FROM memory_evidence me JOIN memories m ON m.memory_id = me.memory_id "
                    f"WHERE me.owner_id = ? AND me.evidence_id IN ({','.join('?' * len(evidence_ids)) or 'NULL'}) "
                    "AND m.kind NOT IN ('episode_summary', 'lesson') AND m.status IN ('active', 'provisional')",
                    (owner, *evidence_ids),
                )
                episode_material.append((dict(episode), items, [dict(row) for row in decisions], [dict(row) for row in interpreted]))
        proposals = self._lesson_proposals(attempts, existing_lessons, lesson_rows)
        summaries = [self._episode_summary(*material) for material in episode_material]
        summaries = [summary for summary in summaries if summary is not None]
        if memory.providers.reflection is not None and attempts:
            proposals.extend(self._provider_proposals(attempts, existing_lessons))
        # Derived memories are searchable semantically as soon as they exist,
        # not only after the next restart's catch-up sweep.
        vectors = self._embed_statements(
            [proposal["statement"] for proposal in proposals] + [summary["input"].proposition.statement for summary in summaries]
        )
        for summary in summaries:
            _attach_vector(summary["input"], vectors)

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            memory.jobs.verify_lease(uow, job)
            writer = MemoryWriter(uow, owner, generation_id=(memory.embedding_generation() or {}).get("generation_id"))
            applied = []
            stale = []
            for proposal in proposals:
                existing_id = proposal.get("existing_memory_id")
                if existing_id:
                    current = uow.memory(owner, existing_id)
                    expected = proposal.get("expected_revision")
                    if current is None or current["status"] in ("erased", "suppressed") or (
                        expected is not None and int(current["memory_revision"]) != int(expected)
                    ):
                        # A correction, suppression, or erasure happened
                        # while reflection was running: discard.
                        stale.append(existing_id)
                        continue
                live_sources = [
                    evidence_id
                    for evidence_id in proposal["evidence_ids"]
                    if (row := uow.evidence(owner, evidence_id)) is not None and row["status"] == "active"
                ]
                if proposal["evidence_ids"] and len(live_sources) != len(proposal["evidence_ids"]):
                    stale.append(existing_id or proposal["method_key"])
                    continue
                applied.append(self._apply_lesson(uow, writer, owner, proposal, vectors))
            for summary in summaries:
                live = [
                    evidence_id
                    for evidence_id in summary["evidence_ids"]
                    if (row := uow.evidence(owner, evidence_id)) is not None and row["status"] == "active"
                ]
                if len(live) != len(summary["evidence_ids"]):
                    stale.append(summary["episode_id"])
                    continue
                if any(
                    (row := uow.memory(owner, memory_id)) is None or int(row["memory_revision"]) != revision
                    for memory_id, revision in summary["memory_revisions"].items()
                ):
                    stale.append(summary["episode_id"])
                    continue
                current = uow.episode(owner, summary["episode_id"])
                if current is None or current["summary_memory_id"]:
                    continue
                result = writer.apply(summary["input"])
                uow.update("episodes", {"summary_memory_id": result.memory_id}, "episode_id = ?", (summary["episode_id"],))
                applied.append({"memory_id": result.memory_id, "kind": "episode_summary"})
            writer.flush_changes()
            result = {"applied": applied, "stale_discarded": stale, "attempts_considered": len(attempts), "episodes_considered": len(summaries)}
            memory.jobs.complete(uow, job, result)
            return result

        return memory.store_write(unit, label="reflect")

    def _lesson_proposals(
        self, attempts: list[dict[str, Any]], existing: dict[str, dict[str, Any]], lesson_rows: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        config = self.memory.config.reflection
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for attempt in attempts:
            groups[(attempt["method_key"], attempt["project_id"] or "")].append(attempt)
        by_key = {(row["method_key"], _lesson_project(row)): memory_id for memory_id, row in existing.items()}
        proposals = []
        for (method_key, project), group in sorted(groups.items()):
            successes = [attempt for attempt in group if attempt["status"] == "success"]
            failures = [attempt for attempt in group if attempt["status"] == "failure"]
            if not successes and not failures:
                continue
            method = group[0]["method"]
            existing_id = by_key.get((method_key, project))
            existing_row = existing.get(existing_id) if existing_id else None
            situation = _common_situation([attempt for attempt in (successes or failures)])
            counterexamples = []
            for failure in failures if successes else []:
                failure_situation = loads(failure["situation_json"], {})
                differing = sorted(key for key in set(failure_situation) | set(situation) if failure_situation.get(key) != situation.get(key) and key not in ("project_id",))
                counterexamples.append({"attempt_id": failure["attempt_id"], "task_ref": failure["task_ref"], "differs_on": differing[:8]})
            held_out = []
            if existing_row is not None:
                prior_support = set(loads(existing_row["support_json"], []))
                held_out = [
                    attempt
                    for attempt in successes
                    if loads(attempt["situation_json"], {}).get("applied_lesson_id") == existing_id
                    and attempt["attempt_id"] not in prior_support
                ]
            distinct_tasks = {attempt["task_ref"] or attempt["attempt_id"] for attempt in successes if attempt not in held_out}
            if not successes:
                promotion = "proposed"
            elif held_out and len(held_out) >= len([f for f in failures if f["created_at"] > (existing_row or {}).get("updated_at", "")]):
                promotion = "validated"
            elif len(distinct_tasks) >= config.supported_min_distinct_tasks and not counterexamples:
                promotion = "supported"
            else:
                promotion = "proposed"
            if existing_row is not None and existing_row["promotion"] in ("supported", "validated"):
                later_failures = [f for f in failures if f["created_at"] > existing_row["updated_at"]]
                if len(later_failures) >= config.deprecate_after_failures and len(later_failures) > len(held_out):
                    promotion = "deprecated"
            where = f"project {project}" if project else "several projects"
            situation_text = ", ".join(f"{key}={value}" for key, value in sorted(situation.items()) if key != "project_id") or "the recorded situations"
            if successes:
                statement = f"Method '{method}' worked for {len(distinct_tasks) or len(successes)} verified task(s) in {where} when {situation_text}"
                if counterexamples:
                    statement += f"; it failed {len(counterexamples)} time(s) in differing situations"
                polarity = "positive"
            else:
                statement = f"Method '{method}' failed in {len(failures)} verified attempt(s) in {where} when {situation_text}"
                polarity = "negative"
            limitations = [f"evidence from {len(group)} verified attempt(s) only", f"scoped to {where}"]
            if len(distinct_tasks) < 2 and successes:
                limitations.append("one successful task is not general learning")
            if counterexamples:
                limitations.append("counterexamples recorded; do not apply where they differ")
            capability_refs = sorted(
                {
                    f"{situation_value}"
                    for attempt in group
                    for key, situation_value in loads(attempt["situation_json"], {}).items()
                    if key in ("capability_id", "capability")
                }
            )
            proposals.append(
                {
                    "method": method,
                    "method_key": method_key,
                    "project_id": project or None,
                    "situation": situation,
                    "statement": statement,
                    "polarity": polarity,
                    "promotion": promotion,
                    "limitations": limitations,
                    "support": sorted(attempt["attempt_id"] for attempt in successes),
                    "counterexamples": counterexamples,
                    "held_out": [attempt["attempt_id"] for attempt in held_out],
                    "capability_refs": capability_refs,
                    "evidence_ids": sorted({attempt["evidence_id"] for attempt in group if attempt["evidence_id"]}),
                    "attempt_ids": sorted(attempt["attempt_id"] for attempt in group),
                    "existing_memory_id": existing_id,
                    "expected_revision": lesson_rows.get(existing_id, {}).get("memory_revision") if existing_id else None,
                    "source": "deterministic_reflection",
                }
            )
        return proposals

    def _provider_proposals(self, attempts: list[dict[str, Any]], existing: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        provider = self.memory.providers.reflection
        envelope = {
            "attempts": [
                {"attempt_id": attempt["attempt_id"], "method": attempt["method"], "status": attempt["status"], "situation": loads(attempt["situation_json"], {})}
                for attempt in attempts[:100]
            ]
        }
        try:
            output = provider.reflect(envelope)
        except Exception:  # noqa: BLE001 - reflection by a provider is optional
            self.memory.providers.status["reflection"] = "unavailable"
            return []
        known = {attempt["attempt_id"]: attempt for attempt in attempts}
        proposals = []
        for item in (output or {}).get("lessons", [])[:10] if isinstance(output, dict) else []:
            if not isinstance(item, dict):
                continue
            cited = [attempt_id for attempt_id in item.get("attempt_ids", []) if attempt_id in known]
            if not cited or not isinstance(item.get("statement"), str):
                continue
            method = str(item.get("method") or known[cited[0]]["method"])[:200]
            proposals.append(
                {
                    "method": method,
                    "method_key": normalize_key(method),
                    "project_id": known[cited[0]]["project_id"],
                    "situation": {},
                    "statement": item["statement"][:500],
                    "polarity": "positive",
                    "promotion": "proposed",
                    "limitations": ["proposed by a reflection model; not promoted without verified outcomes"],
                    "support": cited,
                    "counterexamples": [],
                    "held_out": [],
                    "capability_refs": [],
                    "evidence_ids": sorted({known[attempt_id]["evidence_id"] for attempt_id in cited if known[attempt_id]["evidence_id"]}),
                    "attempt_ids": cited,
                    "existing_memory_id": None,
                    "expected_revision": None,
                    "source": "reflection_provider",
                    "proposed_by": identity_of(provider),
                    "epistemic": "hypothesis",
                }
            )
        return proposals

    def _embed_statements(self, texts: list[str]) -> dict[str, list[float]]:
        if not texts or self.memory.embedding_generation() is None:
            return {}
        unique = list(dict.fromkeys(texts))
        try:
            return dict(zip(unique, self.memory.embed_texts(unique), strict=True))
        except ProviderError:
            # The startup catch-up sweep embeds them once the provider is back.
            return {}

    def _apply_lesson(
        self, uow: SQLiteUnitOfWork, writer: MemoryWriter, owner: str, proposal: dict[str, Any], vectors: dict[str, list[float]] | None = None
    ) -> dict[str, Any]:
        project = proposal["project_id"]
        applicability = Applicability(
            scope="project" if project else "personal",
            project_ids=(project,) if project else (),
            durability="bounded" if proposal["polarity"] == "negative" else "durable",
        )
        proposition = Proposition(
            kind="lesson",
            subject="owner",
            predicate="method",
            polarity=proposal["polarity"],
            target=Target(text=proposal["method"], head=proposal["method_key"], qualifiers=tuple(sorted(f"{k}={v}" for k, v in proposal["situation"].items() if k != "project_id"))),
            applicability=applicability,
            cardinality="many",
            statement=proposal["statement"],
            confidence=0.7 if proposal["promotion"] == "proposed" else 0.85,
            notes=(proposal["source"],),
        )
        epistemic = proposal.get("epistemic", "inference")
        now = writer.now
        existing_id = proposal.get("existing_memory_id")
        derived = [("evidence", evidence_id, 0) for evidence_id in proposal["evidence_ids"]] + [
            ("attempt", attempt_id, 0) for attempt_id in proposal["attempt_ids"]
        ]
        item = PropositionInput(
            proposition=proposition,
            source_class=SourceClass.GENERATED_SUMMARY.value,
            trust="derived",
            occurred_at=now,
            epistemic=epistemic,
            derived_from=derived,
            kind_override="lesson",
            promotion=proposal["promotion"],
            extra={"method_key": proposal["method_key"]},
        )
        _attach_vector(item, vectors or {})
        if existing_id:
            row = uow.memory(owner, existing_id)
            previous = uow.lesson(owner, existing_id)
            changed = row["statement"] != proposal["statement"] or (previous is not None and previous["promotion"] != proposal["promotion"])
            if changed:
                writer._new_version(row, item, action="supersede", effective_from=now, close_previous=True, reasons=["reflection_update"])
            memory_id = existing_id
            promoted = previous is not None and previous["promotion"] != proposal["promotion"]
        else:
            memory_id = writer.apply(item).memory_id
            promoted = False
        uow.update("memories", {"promotion": proposal["promotion"]}, "owner_id = ? AND memory_id = ?", (owner, memory_id))
        for source_kind, source_id, revision in derived:
            uow.execute(
                "INSERT OR IGNORE INTO derivations(owner_id, derived_id, source_kind, source_id, source_revision) VALUES (?, ?, ?, ?, ?)",
                (owner, memory_id, source_kind, source_id, revision),
            )
        uow.execute(
            "INSERT OR REPLACE INTO lessons(memory_id, owner_id, method, method_key, situation_json, limitations_json, promotion, "
            "support_json, counterexamples_json, capability_refs_json, evaluation_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                memory_id,
                owner,
                proposal["method"],
                proposal["method_key"],
                dumps(proposal["situation"]),
                dumps(proposal["limitations"]),
                proposal["promotion"],
                dumps(proposal["support"]),
                dumps(proposal["counterexamples"]),
                dumps(proposal["capability_refs"]),
                dumps(
                    {
                        "held_out_successes": proposal["held_out"],
                        "capability_registry_verified": False,
                        "proposed_by": proposal.get("proposed_by") or {"kind": proposal["source"]},
                    }
                ),
                now,
            ),
        )
        writer._mark("lesson.promoted" if promoted else "lesson.available", memory_id)
        return {"memory_id": memory_id, "kind": "lesson", "promotion": proposal["promotion"]}

    def _episode_summary(
        self,
        episode: dict[str, Any],
        items: list[dict[str, Any]],
        decisions: list[dict[str, Any]],
        interpreted: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        if len(items) < 3:
            return None
        interpreted = interpreted or []
        corrections: dict[str, list[str]] = defaultdict(list)
        for row in interpreted:
            if row["corrected"]:
                corrections[row["evidence_id"]].append(row["statement"])
        parts = []
        for item in items[:6]:
            speaker = {"owner": "owner", "assistant": "AIVA"}.get(item["speaker"], item["speaker"] or item["source_class"])
            text = " ".join((item["content"] or "").split())
            first = text.split(". ")[0][:160]
            # The summary records what was said; a later correction is shown
            # next to it so the old wording is never mistaken for current.
            for corrected in corrections.get(item["evidence_id"], [])[:2]:
                first += f" [corrected since: {corrected[:120]}]"
            parts.append(f"{speaker}: {first}")
        for decision in decisions[:3]:
            parts.append(decision["summary"])
        day = episode["started_at"][:10]
        where = f" in project {episode['project_id']}" if episode["project_id"] else ""
        statement = f"Episode on {day}{where}: " + " | ".join(parts)
        applicability = Applicability(
            scope="project" if episode["project_id"] else "personal",
            project_ids=(episode["project_id"],) if episode["project_id"] else (),
            durability="durable",
        )
        proposition = Proposition(
            kind="episode_summary",
            subject="we",
            predicate="experienced",
            # The episode id is part of the target key: summaries of different
            # episodes are different memories, never corroborations of one.
            target=Target(text=f"episode {episode['episode_id']}", head="episode", qualifiers=(f"episode={episode['episode_id']}",)),
            applicability=applicability,
            cardinality="many",
            statement=statement[:2000],
            confidence=0.8,
            notes=("deterministic_episode_summary",),
        )
        evidence_ids = [item["evidence_id"] for item in items]
        return {
            "episode_id": episode["episode_id"],
            "evidence_ids": evidence_ids,
            "memory_revisions": {
                **{row["memory_id"]: int(row["memory_revision"]) for row in interpreted},
                **{decision["memory_id"]: int(decision["memory_revision"]) for decision in decisions},
            },
            "input": PropositionInput(
                proposition=proposition,
                source_class=SourceClass.GENERATED_SUMMARY.value,
                trust="derived",
                occurred_at=episode["last_event_at"],
                epistemic="inference",
                derived_from=[("evidence", evidence_id, 0) for evidence_id in evidence_ids]
                + [("memory", decision["memory_id"], int(decision["memory_revision"])) for decision in decisions],
                kind_override="episode_summary",
                extra={"episode_id": episode["episode_id"], "valid_from": episode["started_at"]},
            ),
        }

    # ------------------------------------------------------------------
    # dependency invalidation
    # ------------------------------------------------------------------

    def mark_dependents_stale(self, uow: SQLiteUnitOfWork, owner: str, *, source_kind: str, source_ids: list[str], reason: str) -> list[str]:
        """Mark derived memories stale and queue a bounded revalidation."""

        dependents = sorted({row["derived_id"] for row in uow.dependents(owner, source_kind, source_ids)})
        stale = []
        revision = uow.owner_state(owner).revision
        for memory_id in dependents[:500]:
            row = uow.memory(owner, memory_id)
            if row is None or row["status"] in ("erased", "stale"):
                continue
            uow.update(
                "memories",
                {"status": "stale", "required": 0, "revision": revision, "memory_revision": int(row["memory_revision"]) + 1, "updated_at": canonical_now()},
                "owner_id = ? AND memory_id = ?",
                (owner, memory_id),
            )
            stale.append(memory_id)
        if stale:
            uow.add_change(owner, reason="derived.stale", changed_ids=stale, scope={"cause": reason})
            self.memory.jobs.enqueue(
                uow,
                owner_id=owner,
                kind="revalidate",
                priority=REFLECT_PRIORITY,
                payload={"memory_ids": stale, "reason": reason},
                dedupe_key="revalidate:" + stable_hash(stale)[:16],
            )
        return stale

    def run_revalidate_job(self, job: LeasedJob) -> dict[str, Any]:
        """Revalidate stale derived memories from their remaining sources.

        A derived memory whose sources are all gone is erased; one whose
        sources remain is restored after re-running reflection for its
        method, which replaces the statement if the evidence now says
        something different.
        """

        owner = job.owner_id
        memory_ids = list(job.input.get("memory_ids") or [])[:100]
        with self.memory.store.reader() as view:
            rows = {row["memory_id"]: dict(row) for row in view.memories(owner, memory_ids)}
            sources = defaultdict(list)
            for row in view.derivation_sources(owner, memory_ids):
                sources[row["derived_id"]].append(dict(row))
            live_evidence = {
                row["evidence_id"]
                for row in view.evidence_many(owner, [item["source_id"] for items in sources.values() for item in items if item["source_kind"] == "evidence"])
                if row["status"] == "active"
            }
            live_memories = {
                row["memory_id"]
                for row in view.memories(owner, [item["source_id"] for items in sources.values() for item in items if item["source_kind"] == "memory"])
                if row["status"] in ("active", "superseded")
            }

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            self.memory.jobs.verify_lease(uow, job)
            restored, erased = [], []
            for memory_id in rows:
                current = uow.memory(owner, memory_id)
                if current is None or current["status"] != "stale":
                    continue
                items = sources.get(memory_id, [])
                alive = [
                    item
                    for item in items
                    if (item["source_kind"] == "evidence" and item["source_id"] in live_evidence)
                    or (item["source_kind"] == "memory" and item["source_id"] in live_memories)
                    or (
                        item["source_kind"] == "attempt"
                        and uow.row("SELECT 1 FROM attempts WHERE attempt_id = ? AND owner_id = ?", (item["source_id"], owner)) is not None
                    )
                ]
                if not alive:
                    self.memory.privacy.purge_memory(uow, owner, memory_id, compact=False)
                    erased.append(memory_id)
                    continue
                if current["kind"] == "episode_summary":
                    # Summaries are regenerated from remaining evidence by
                    # the next reflection; until then they stay excluded.
                    self.memory.privacy.purge_memory(uow, owner, memory_id, compact=False)
                    uow.execute("UPDATE episodes SET summary_memory_id = NULL WHERE owner_id = ? AND summary_memory_id = ?", (owner, memory_id))
                    erased.append(memory_id)
                    continue
                uow.update(
                    "memories",
                    {"status": "active", "updated_at": canonical_now(), "memory_revision": int(current["memory_revision"]) + 1},
                    "owner_id = ? AND memory_id = ?",
                    (owner, memory_id),
                )
                restored.append(memory_id)
            if erased:
                compact_fulltext(uow.execute)
            if restored or erased:
                uow.bump_revision(owner)
                uow.add_change(owner, reason="derived.revalidated", changed_ids=[*restored, *erased], scope={})
            if restored:
                self.memory.jobs.enqueue(
                    uow, owner_id=owner, kind="reflect", priority=REFLECT_PRIORITY, payload={"trigger": "revalidation"}, dedupe_key="reflect:revalidation"
                )
            result = {"restored_pending_reflection": restored, "erased_unsupported": erased}
            self.memory.jobs.complete(uow, job, result)
            return result

        try:
            return self.memory.store_write(unit, label="revalidate")
        except StaleLease:
            return {"stale": True}


def _attach_vector(item: PropositionInput, vectors: dict[str, list[float]]) -> None:
    vector = vectors.get(item.proposition.statement)
    if vector is not None:
        item.embedding = vector
        item.embedding_text_hash = text_hash(item.proposition.statement)


def _common_situation(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    situations = [loads(attempt["situation_json"], {}) for attempt in attempts]
    if not situations:
        return {}
    common = {key: value for key, value in situations[0].items() if key != "applied_lesson_id"}
    for situation in situations[1:]:
        common = {key: value for key, value in common.items() if situation.get(key) == value}
    return common


def _lesson_project(row: dict[str, Any]) -> str:
    situation = loads(row["situation_json"], {})
    return str(situation.get("project_id") or "")
