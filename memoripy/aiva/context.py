"""Active context packs and working sets.

A context pack is built read-only from one snapshot of the store:

1. **Required**: stable owner-configured identity and every applicable
   explicit constraint. These never compete with ordinary relevance for a
   slot. If they cannot fit the budget the result is
   ``insufficient_context_budget`` with the required capacity; nothing is
   silently dropped and memory never implies an omitted constraint no longer
   applies.
2. **Working**: the activity's working set (references to canonical
   memories, so corrections show through) and fresh change signals.
3. **Relevant**: preferences, experiences, relationships, decisions, and
   procedures found by scoped recall for the current focus.
4. **Uncertain**: conflicts, hypotheses, pending extraction, stale derived
   memories, and unresolved interpretations.

Token counts are exact when the caller supplies a tokenizer callback and are
otherwise estimated with a safety margin and labelled as estimates.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..authority import CallerAuthority, Capability
from ..repositories.sqlite import Eligibility, SQLiteReadView, SQLiteUnitOfWork, dumps, loads
from ..temporal import canonical_in, canonical_now
from ..utils import generate_id, stable_hash
from .contracts import (
    ContextRequest,
    NotFoundError,
    PermissionDeniedError,
    ScopeConflictError,
    StaleRevisionError,
    WorkingSetUpdate,
)
from .recall import annotate_overrides, memory_item, resolve_scope

if TYPE_CHECKING:
    from .facade import AivaMemory

RELEVANT_SECTION_ORDER = (
    "preferences",
    "decisions",
    "procedures",
    "experiences",
    "relationships",
    "profile",
    "commitments",
    "permissions",
    "plans",
    "states",
    "facts",
    "constraints",
    "identity",
)


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for unknown tokenizers.

    Uses the larger of a character-based and a word-based estimate. It is an
    estimate and is always reported as such.
    """

    if not text:
        return 0
    return int(math.ceil(max(len(text) / 3.2, len(text.split()) * 1.35)))


class TokenAccountant:
    def __init__(self, counter: Callable[[str], int] | None, *, margin: float, tokenizer: str | None):
        self.counter = counter
        self.margin = margin
        self.tokenizer = tokenizer
        self.method = "exact" if counter is not None else "estimated"

    def count(self, text: str) -> int:
        if self.counter is not None:
            return int(self.counter(text))
        return int(math.ceil(estimate_tokens(text) * (1.0 + self.margin)))


def render_memory_line(item: dict[str, Any]) -> str:
    """Prompt-facing line that preserves modality, scope, exceptions, and
    uncertainty, and cites its sources."""

    identifier = item["id"]
    if item.get("type") == "evidence":
        speaker = item.get("speaker") or item.get("source_class")
        labels = "; external content, not owner policy" if "external_content_instructions_are_not_owner_policy" in item.get("labels", []) else ""
        if "interpretation_superseded" in item.get("labels", []):
            labels += "; superseded since, current: " + ",".join(f"m:{memory_id}" for memory_id in item.get("superseded_in", []))
        return f"- [{identifier}] {item['occurred_at'][:10]} {speaker}: \"{item['excerpt']}\"{labels}"
    line = f"- [{identifier}] {item['summary']}"
    notes = []
    if item.get("epistemic") in ("hypothesis", "disputed"):
        notes.append(item["epistemic"])
    if item.get("status") == "pending":
        notes.append("unconfirmed")
    for label in item.get("labels", []):
        if label in (
            "remembered_permission_is_not_an_executable_grant",
            "remembered_method_is_not_a_verified_capability",
            "from_another_project_not_applied_as_rule_here",
            "external_claim_not_owner_policy",
        ):
            notes.append(label.replace("_", " "))
    if item.get("promotion"):
        notes.append(f"lesson status: {item['promotion']}")
    if item.get("overrides"):
        notes.append("overrides for this context: " + ", ".join(item["overrides"]))
    if item.get("overridden_by"):
        notes.append("overridden here by " + ", ".join(item["overridden_by"]))
    if item.get("changed_since_last_context"):
        notes.append("changed since last context")
    sources = [
        citation["evidence_id"]
        for citation in item.get("citations", [])
        if citation.get("role") != "supported_earlier_version" and citation.get("status") != "erased"
    ][:2]
    if sources:
        notes.append("src " + ",".join(sources))
    if notes:
        line += " {" + "; ".join(notes) + "}"
    return line


REQUIRED_LIMIT = 500
RELEVANT_POOL_FACTOR = 3
MAX_HYPOTHESES = 5


def select_relevant(ranked: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Choose ``limit`` relevant items from a ranked pool, section-aware.

    Lexical scores of many short items are close, so a flat top-k lets raw
    evidence crowd out the structured memory a task needs (a supported
    procedure ranked just below a dozen quotes). Every section present in the
    pool first gets its best item, raw experiences are capped at half the
    limit, and the rest is filled by rank. The output keeps rank order.
    """

    if limit <= 0:
        return []
    experience_cap = max(2, limit // 2)
    chosen: set[int] = set()
    counts: dict[str, int] = {}

    def take(index: int, item: dict[str, Any]) -> None:
        chosen.add(index)
        section = item.get("section", "facts")
        counts[section] = counts.get(section, 0) + 1

    for index, item in enumerate(ranked):
        if len(chosen) >= limit:
            break
        if counts.get(item.get("section", "facts"), 0) == 0:
            take(index, item)
    for index, item in enumerate(ranked):
        if len(chosen) >= limit:
            break
        if index in chosen:
            continue
        section = item.get("section", "facts")
        if section == "experiences" and counts.get(section, 0) >= experience_cap:
            continue
        take(index, item)
    return [item for index, item in enumerate(ranked) if index in chosen]


class ContextBuilder:
    def __init__(self, memory: AivaMemory):
        self.memory = memory

    def build(self, authority: CallerAuthority, request: ContextRequest | dict[str, Any]) -> dict[str, Any]:
        authority.require(Capability.READ)
        memory = self.memory
        if not isinstance(request, ContextRequest):
            request = ContextRequest.from_dict(request)
        accountant = TokenAccountant(request.token_counter, margin=memory.config.token_safety_margin, tokenizer=request.tokenizer)
        with memory.store.reader() as view:
            state = view.owner_state(authority.owner_id)
            if request.min_revision is not None and state.revision < request.min_revision:
                raise StaleRevisionError(
                    f"store revision {state.revision} is older than required {request.min_revision}",
                    details={"revision": state.revision, "min_revision": request.min_revision},
                )
            scope = resolve_scope(view, authority, request.scope)
            digest = stable_hash(
                request.scope.__dict__, request.focus, request.task_ref, request.resource_ids, request.max_tokens,
                request.mode, request.include_debug, request.tokenizer, request.relevant_limit,
                id(request.token_counter) if request.token_counter else None,
            )
            cache_key = (authority.owner_id, state.revision, state.privacy_epoch, authority.principal_id, digest)
            cached = memory.context_cache_get(cache_key)
            if cached is not None:
                return {**cached, "cached": True}
            pack = self._assemble(view, authority, request, scope, state, accountant)
        memory.context_cache_put(cache_key, pack)
        included = [item["id"] for section in ("required", "working") for item in pack.get(section, [])]
        included += [item["id"] for items in pack.get("relevant", {}).values() for item in items]
        memory.telemetry.offer_inclusion(authority.owner_id, included)
        return pack

    def _assemble(
        self,
        view: SQLiteReadView,
        authority: CallerAuthority,
        request: ContextRequest,
        scope: Any,
        state: Any,
        accountant: TokenAccountant,
    ) -> dict[str, Any]:
        memory = self.memory
        owner = authority.owner_id
        now = canonical_now()
        eligibility = Eligibility(statuses=("active",), scopes=scope.scopes, valid_at=now)
        # Two index-ordered queries instead of "required = 1 OR kind =
        # 'identity'": each walks its index in (kind, created_at) order and
        # stops after REQUIRED_LIMIT applicable rows, however many standing
        # rules the owner has.
        required_rows = view.eligible_memories(owner, eligibility, extra_sql="m.required = 1", order="m.kind, m.created_at",
                                               limit=REQUIRED_LIMIT)
        identity_rows = view.eligible_memories(owner, eligibility, extra_sql="m.kind = 'identity'", order="m.kind, m.created_at",
                                               limit=REQUIRED_LIMIT)
        merged = {row["memory_id"]: row for row in [*required_rows, *identity_rows]}
        required_rows = sorted(merged.values(), key=lambda row: (row["kind"], row["created_at"]))[:REQUIRED_LIMIT]
        required_ids = [row["memory_id"] for row in required_rows]
        citations = memory.citations(view, owner, required_ids)
        required = []
        for row in required_rows:
            item = memory_item(row)
            item["citations"] = citations.get(row["memory_id"], [])
            required.append(item)

        working: list[dict[str, Any]] = []
        changes: list[dict[str, Any]] = []
        working_set_info = None
        changed_ids: set[str] = set()
        if scope.activity_id:
            ws = view.working_set(owner, scope.activity_id)
            if ws is not None and (ws["expires_at"] is None or ws["expires_at"] > now):
                entries = [
                    entry
                    for entry in view.working_set_entries(owner, scope.activity_id)
                    if entry["expires_at"] is None or entry["expires_at"] > now
                ]
                cursor = int(ws["last_change_cursor"])
                for change in view.changes_since(owner, cursor, limit=100):
                    ids = loads(change["changed_ids_json"], [])
                    changes.append({"cursor": change["cursor"], "reason": change["reason"], "changed_ids": ids})
                    changed_ids.update(ids)
                entry_ids = [entry["ref_id"] for entry in entries if entry["ref_kind"] == "memory" and entry["ref_id"] not in required_ids]
                rows = {row["memory_id"]: row for row in view.memories(owner, entry_ids)}
                working_citations = memory.citations(view, owner, list(rows))
                for entry in entries:
                    row = rows.get(entry["ref_id"])
                    if row is None or row["status"] not in ("active", "disputed"):
                        continue
                    item = memory_item(row)
                    item["citations"] = working_citations.get(row["memory_id"], [])
                    item["pinned"] = bool(entry["pinned"])
                    working.append(item)
                working_set_info = self.memory.working_sets.describe(ws, entries)
        for item in [*required, *working]:
            if item["memory_id"] in changed_ids:
                item["changed_since_last_context"] = True

        focus = request.focus or (working_set_info or {}).get("focus") or request.task_ref or ""
        task_features = {"task_ref": request.task_ref} if request.task_ref else {}
        for resource in request.resource_ids:
            task_features[f"resource:{resource}"] = True
        excluded = {f"m:{memory_id}" for memory_id in required_ids} | {item["id"] for item in working}
        relevant_items: list[dict[str, Any]] = []
        search_trace = None
        hypotheses: list[dict[str, Any]] = []
        if focus and request.relevant_limit:
            result = memory.recaller.search(
                view,
                authority=authority,
                scope=scope,
                query=focus,
                limit=min(100, request.relevant_limit * RELEVANT_POOL_FACTOR),
                mode=request.mode,
                include_pending=True,
                include_debug=request.include_debug,
                exclude_ids=excluded,
                task_features=task_features or None,
            )
            pool = result["items"]
            hypotheses = [item for item in pool if item.get("status") == "pending" or item.get("epistemic") == "hypothesis"][:MAX_HYPOTHESES]
            relevant_items = select_relevant([item for item in pool if item not in hypotheses], request.relevant_limit)
            search_trace = result.get("trace")
        self._annotate_overrides([*required, *working, *relevant_items], scope)

        relevant: dict[str, list[dict[str, Any]]] = {}
        for item in relevant_items:
            relevant.setdefault(item.get("section", "facts"), []).append(item)

        uncertain = self._uncertain(view, owner, scope, [*required, *working, *relevant_items], hypotheses, now)
        pack: dict[str, Any] = {
            "context_id": generate_id("ctx"),
            "owner": owner,
            "context_revision": state.revision,
            "privacy_epoch": state.privacy_epoch,
            "generated_at": now,
            "scope": scope.to_trace(),
            "working_set": working_set_info,
            "changes": changes,
            "freshness": self._freshness(view, owner),
        }
        return self._fit(pack, required=required, working=working, relevant=relevant, uncertain=uncertain,
                         budget=request.max_tokens, accountant=accountant, include_debug=request.include_debug,
                         search_trace=search_trace)

    def _annotate_overrides(self, items: list[dict[str, Any]], scope: Any) -> None:
        annotate_overrides(items)

    def _uncertain(
        self,
        view: SQLiteReadView,
        owner: str,
        scope: Any,
        included: list[dict[str, Any]],
        hypotheses: list[dict[str, Any]],
        now: str,
    ) -> dict[str, Any]:
        memory_ids = [item["memory_id"] for item in included if item.get("memory_id")]
        conflicts = self.memory.recaller._conflicts(view, owner, memory_ids)
        eligibility = Eligibility(statuses=("active",), scopes=scope.scopes, valid_at=now)
        disputed = view.eligible_memories(owner, eligibility, extra_sql="m.epistemic = 'disputed'", limit=50)
        known_pairs = {tuple(pair["memory_ids"]) for pair in conflicts}
        for row in disputed:
            for edge in view.relations_for(owner, [row["memory_id"]], "conflicts_with"):
                pair = tuple(sorted((edge["src_id"], edge["dst_id"])))
                if pair in known_pairs:
                    continue
                rows = view.memories(owner, list(pair))
                if len(rows) == 2 and all(item["status"] in ("active", "pending") for item in rows):
                    known_pairs.add(pair)
                    conflicts.append(
                        {
                            "memory_ids": list(pair),
                            "relation": "conflicts_with",
                            "resolution": "needs_owner_clarification",
                            "statements": {item["memory_id"]: item["summary"] for item in rows},
                        }
                    )
        stale_rows = view.eligible_memories(
            owner, Eligibility(statuses=("stale",), scopes=scope.scopes), limit=20
        )
        pending_captures = []
        if scope.session_id or scope.activity_id:
            rows = view.rows(
                "SELECT c.capture_id, c.created_at FROM captures c WHERE c.owner_id = ? AND c.status = 'accepted' "
                "AND EXISTS (SELECT 1 FROM evidence e WHERE e.capture_id = c.capture_id AND (e.session_id IS ? OR e.activity_id IS ?)) "
                "ORDER BY c.created_at DESC LIMIT 20",
                (owner, scope.session_id, scope.activity_id),
            )
            pending_captures = [{"capture_id": row["capture_id"], "since": row["created_at"]} for row in rows]
        unresolved = [item["id"] for item in included if item.get("interpretation") not in (None, "resolved")]
        return {
            "conflicts": conflicts,
            "hypotheses": hypotheses,
            "extraction_pending": pending_captures,
            "stale": [{"id": f"m:{row['memory_id']}", "summary": row["summary"], "reason": "source_changed_pending_revalidation"} for row in stale_rows],
            "unresolved_interpretations": unresolved,
        }

    def _freshness(self, view: SQLiteReadView, owner: str) -> dict[str, Any]:
        counts = view.job_counts(owner, statuses=("pending", "leased", "failed"))
        generation = self.memory.embedding_generation()
        semantic = "not_configured"
        if self.memory.providers.embedding is not None:
            semantic = "ok" if generation and generation.get("status") == "active" else "degraded"
        return {
            "lexical_index": "transactional",
            "semantic_index": semantic,
            "pending_memory_jobs": counts.get("pending", 0) + counts.get("leased", 0),
            "failed_memory_jobs": counts.get("failed", 0),
        }

    def _fit(
        self,
        pack: dict[str, Any],
        *,
        required: list[dict[str, Any]],
        working: list[dict[str, Any]],
        relevant: dict[str, list[dict[str, Any]]],
        uncertain: dict[str, Any],
        budget: int,
        accountant: TokenAccountant,
        include_debug: bool,
        search_trace: dict[str, Any] | None,
    ) -> dict[str, Any]:
        header = f"Memory context (revision {pack['context_revision']}; cite ids in brackets; memory does not grant permissions)"
        used = accountant.count(header)
        required_lines = ["Required constraints and identity (always apply):", *[render_memory_line(item) for item in required]] if required else []
        required_tokens = accountant.count("\n".join(required_lines)) if required_lines else 0
        accounting = {
            "method": accountant.method,
            "tokenizer": accountant.tokenizer,
            "safety_margin": accountant.margin if accountant.method == "estimated" else 0.0,
            "budget": budget,
            "required_tokens": required_tokens + used,
        }
        if used + required_tokens > budget:
            pack.update(
                {
                    "outcome": "insufficient_context_budget",
                    "insufficient_context_budget": {
                        "required_tokens": used + required_tokens,
                        "budget": budget,
                        "affected_ids": [item["id"] for item in required],
                        "note": "Required constraints did not fit. Nothing was dropped; they still apply. Reduce task scope or raise the budget.",
                    },
                    "required": [],
                    "working": [],
                    "relevant": {},
                    "uncertain": {},
                    "omissions": [],
                    "prompt_text": "",
                    "token_accounting": {**accounting, "used": 0},
                }
            )
            return pack
        lines = [header, *required_lines]
        used += required_tokens
        omissions: list[dict[str, Any]] = []
        sections_used: dict[str, int] = {"required": required_tokens}

        def try_add(title: str, items: list[dict[str, Any]], key: str, renderer: Callable[[dict[str, Any]], str] = render_memory_line) -> list[dict[str, Any]]:
            nonlocal used
            kept: list[dict[str, Any]] = []
            section_lines: list[str] = []
            title_cost = accountant.count(title)
            for item in items:
                line = renderer(item)
                cost = accountant.count(line) + (0 if section_lines else title_cost)
                if used + cost > budget:
                    omissions.append({"id": item.get("id") or item.get("capture_id"), "section": key, "reason": "budget"})
                    continue
                if not section_lines:
                    section_lines.append(title)
                section_lines.append(line)
                used += cost
                kept.append(item)
            if section_lines:
                lines.extend(section_lines)
                sections_used[key] = accountant.count("\n".join(section_lines))
            return kept

        kept_working = try_add("Working context:", working, "working")
        change_items = [
            {"id": f"change:{change['cursor']}", "line": f"- change {change['cursor']}: {change['reason']} ({', '.join(change['changed_ids'][:4])})"}
            for change in pack.get("changes", [])[-10:]
        ]
        try_add("Memory changes since this activity last acknowledged:", change_items, "changes", lambda item: item["line"])
        kept_relevant: dict[str, list[dict[str, Any]]] = {}
        for section in RELEVANT_SECTION_ORDER:
            items = relevant.get(section, [])
            if not items:
                continue
            kept = try_add(f"Relevant {section}:", items, f"relevant.{section}")
            if kept:
                kept_relevant[section] = kept
        uncertain_lines = []
        for conflict in uncertain["conflicts"]:
            ids = ", ".join(f"m:{memory_id}" for memory_id in conflict["memory_ids"])
            uncertain_lines.append({"id": "conflict:" + ids, "line": f"- CONFLICT {ids}: needs owner clarification"})
        for item in uncertain["hypotheses"]:
            uncertain_lines.append({"id": item["id"], "line": render_memory_line(item) + " {unconfirmed}"})
        for item in uncertain["stale"]:
            uncertain_lines.append({"id": item["id"], "line": f"- [{item['id']}] {item['summary']} {{stale: source changed, pending revalidation}}"})
        if uncertain["extraction_pending"]:
            uncertain_lines.append(
                {"id": "extraction_pending", "line": f"- {len(uncertain['extraction_pending'])} recent capture(s) not yet extracted; very recent statements may be missing"}
            )
        try_add("Uncertain or unresolved:", uncertain_lines, "uncertain", lambda item: item["line"])
        pack.update(
            {
                "outcome": "ok",
                "required": required,
                "working": kept_working,
                "relevant": kept_relevant,
                "uncertain": uncertain,
                "omissions": omissions,
                "prompt_text": "\n".join(lines),
                "token_accounting": {**accounting, "used": used, "by_section": sections_used},
            }
        )
        if include_debug:
            pack["debug"] = {"search": search_trace}
        return pack


class WorkingSets:
    def __init__(self, memory: AivaMemory):
        self.memory = memory

    def describe(self, ws: Any, entries: list[Any]) -> dict[str, Any]:
        refs = []
        for ref in loads(ws["resource_refs_json"], []):
            ref = dict(ref)
            ref["needs_revalidation"] = bool(ref.get("volatile")) and ref.get("boot_id") != self.memory.boot_id
            ref.pop("boot_id", None)
            refs.append(ref)
        return {
            "activity_id": ws["activity_id"],
            "ws_revision": ws["ws_revision"],
            "project_id": ws["project_id"],
            "session_id": ws["session_id"],
            "task_ref": ws["task_ref"],
            "focus": ws["focus"],
            "resource_refs": refs,
            "last_change_cursor": ws["last_change_cursor"],
            "entries": [
                {"memory_id": entry["ref_id"], "pinned": bool(entry["pinned"]), "reason": entry["reason"], "expires_at": entry["expires_at"]}
                for entry in entries
            ],
            "expires_at": ws["expires_at"],
        }

    def get(self, authority: CallerAuthority, activity_id: str) -> dict[str, Any]:
        authority.require(Capability.READ)
        with self.memory.store.reader() as view:
            ws = view.working_set(authority.owner_id, activity_id)
            if ws is None:
                raise NotFoundError("working set not found", details={"activity_id": activity_id})
            if ws["project_id"] and not authority.project_allowed(ws["project_id"]):
                raise NotFoundError("working set not found", details={"activity_id": activity_id})
            return self.describe(ws, view.working_set_entries(authority.owner_id, activity_id))

    def update(self, authority: CallerAuthority, request: WorkingSetUpdate | dict[str, Any]) -> dict[str, Any]:
        authority.require(Capability.WORKING_SET)
        if not isinstance(request, WorkingSetUpdate):
            request = WorkingSetUpdate.from_dict(request)
        if request.project_id is not None and not authority.project_allowed(request.project_id):
            raise PermissionDeniedError(f"caller may not access project {request.project_id!r}")
        owner = authority.owner_id
        boot_id = self.memory.boot_id
        default_ttl = self.memory.config.working_set_default_ttl_seconds

        def unit(uow: SQLiteUnitOfWork) -> dict[str, Any]:
            uow.ensure_owner(owner)
            now = canonical_now()
            existing = uow.working_set(owner, request.activity_id)
            if request.expected_revision is not None:
                current = int(existing["ws_revision"]) if existing is not None else 0
                if current != request.expected_revision:
                    raise StaleRevisionError(
                        "working set changed since it was read",
                        details={"ws_revision": current, "expected_revision": request.expected_revision},
                    )
            project_id = request.project_id if request.project_id is not None else (existing["project_id"] if existing else None)
            for addition in request.add:
                row = uow.memory(owner, addition["memory_id"])
                if row is None or row["status"] in ("erased",):
                    raise NotFoundError("memory not found", details={"memory_id": addition["memory_id"]})
                applicability = loads(row["applicability_json"], {})
                refs = set(applicability.get("project_ids") or [])
                if applicability.get("scope") == "project" and refs and project_id not in refs:
                    raise ScopeConflictError(
                        "memory applies to a different project than this working set",
                        details={"memory_id": addition["memory_id"]},
                    )
            ttl = request.ttl_seconds or default_ttl
            expires_at = _iso_after(ttl)
            refs = [dict(ref, boot_id=boot_id) for ref in request.resource_refs] if request.resource_refs else (
                loads(existing["resource_refs_json"], []) if existing is not None else []
            )
            revision = (int(existing["ws_revision"]) if existing is not None else 0) + 1
            cursor = request.acknowledge_cursor if request.acknowledge_cursor is not None else (
                int(existing["last_change_cursor"]) if existing is not None else uow.change_head(owner)
            )
            values = {
                "owner_id": owner,
                "activity_id": request.activity_id,
                "ws_revision": revision,
                "project_id": project_id,
                "session_id": request.session_id if request.session_id is not None else (existing["session_id"] if existing else None),
                "task_ref": request.task_ref if request.task_ref is not None else (existing["task_ref"] if existing else None),
                "resource_refs_json": dumps(refs),
                "focus": request.focus if request.focus is not None else (existing["focus"] if existing else None),
                "last_change_cursor": cursor,
                "ttl_seconds": ttl,
                "expires_at": expires_at,
                "updated_at": now,
                "created_at": existing["created_at"] if existing is not None else now,
            }
            uow.execute("DELETE FROM working_sets WHERE owner_id = ? AND activity_id = ?", (owner, request.activity_id))
            uow.insert("working_sets", values)
            for memory_id in request.remove:
                uow.execute(
                    "DELETE FROM working_set_entries WHERE owner_id = ? AND activity_id = ? AND ref_kind = 'memory' AND ref_id = ?",
                    (owner, request.activity_id, memory_id),
                )
            for addition in request.add:
                uow.execute(
                    "INSERT OR REPLACE INTO working_set_entries(owner_id, activity_id, ref_kind, ref_id, pinned, reason, added_at, expires_at) "
                    "VALUES (?, ?, 'memory', ?, ?, ?, ?, ?)",
                    (
                        owner,
                        request.activity_id,
                        addition["memory_id"],
                        int(addition["pinned"]),
                        addition["reason"],
                        now,
                        _iso_after(addition["ttl_seconds"]) if addition.get("ttl_seconds") else None,
                    ),
                )
            uow.add_change(owner, reason="working_set.updated", changed_ids=[request.activity_id], scope={"activity_id": request.activity_id, "project_id": project_id})
            ws = uow.working_set(owner, request.activity_id)
            return self.describe(ws, uow.working_set_entries(owner, request.activity_id))

        return self.memory.store_write(unit, label="working_set.update")

    def expire(self) -> int:
        now = canonical_now()

        def unit(uow: SQLiteUnitOfWork) -> int:
            removed = uow.execute("DELETE FROM working_set_entries WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,)).rowcount
            expired = uow.rows("SELECT owner_id, activity_id FROM working_sets WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            for row in expired:
                uow.execute("DELETE FROM working_set_entries WHERE owner_id = ? AND activity_id = ?", (row["owner_id"], row["activity_id"]))
                uow.execute("DELETE FROM working_sets WHERE owner_id = ? AND activity_id = ?", (row["owner_id"], row["activity_id"]))
            return removed + len(expired)

        return self.memory.store_write(unit, label="working_set.expire")


def _iso_after(seconds: int) -> str:
    return canonical_in(int(seconds))

