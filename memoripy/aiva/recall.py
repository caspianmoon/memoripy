"""Scoped recall over the incremental store.

Pipeline:

1. Resolve the authorized owner and applicable scopes: personal memory, the
   active project, the activity (task), and the session. Other projects are a
   separate, authorized expansion tier.
2. Apply state and temporal eligibility in SQL (status, valid time), before
   any ranking. Historical mode reconstructs versions for ``valid_at`` and
   ``known_at`` instead of using the current projection.
3. Run independent lanes: predicate/exact, lexical (FTS5), semantic (exact
   vectors), entity, temporal range, and experience (evidence) lanes.
4. Fuse with reciprocal-rank fusion (shared with the legacy engine) and keep
   only items found by a relevance lane. Authority and recency only reorder.
5. If relevant coverage is insufficient and other projects are authorized,
   search them as an explicit expansion tier and say so in the trace.
6. If nothing relevant remains, return ``insufficient_evidence``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from ..authority import CallerAuthority, Capability
from ..repositories.sqlite import Eligibility, SQLiteReadView, loads
from ..retrieval import analyze_query, covered_facets, fuse_lanes, lexical_overlap, prefix_stem
from ..semantics import Proposition
from ..temporal import canonical_now, canonical_timestamp, parse_datetime, resolve_query_time_range
from ..utils import normalize_key, tokenize
from .contracts import NotFoundError, PermissionDeniedError, RecallRequest, StaleRevisionError
from .memories import resolve_effective_version

if TYPE_CHECKING:
    from .facade import AivaMemory

RELEVANCE_LANES = frozenset({"predicate", "exact", "lexical", "semantic", "entity", "temporal", "procedure", "working_set"})
TRUST_BONUS = {
    "authoritative": 0.004,
    "user_stated": 0.0035,
    "observed": 0.003,
    "derived": 0.002,
    "untrusted_external": 0.0005,
    "quarantined": 0.0,
}
KIND_SECTION = {
    "constraint": "constraints",
    "permission": "permissions",
    "identity": "identity",
    "preference": "preferences",
    "profile_attribute": "profile",
    "relation": "relationships",
    "decision": "decisions",
    "commitment": "commitments",
    "lesson": "procedures",
    "procedure": "procedures",
    "episode_summary": "experiences",
    "event": "experiences",
    "plan": "plans",
    "consideration": "plans",
    "ability": "states",
    "state": "states",
    "fact": "facts",
}
LABELS_BY_KIND = {
    "permission": ["remembered_permission_is_not_an_executable_grant"],
    "commitment": ["remembered_task_is_not_the_scheduler_source_of_truth"],
    "lesson": ["remembered_method_is_not_a_verified_capability"],
    "procedure": ["remembered_method_is_not_a_verified_capability"],
    "ability": ["dated_statement_not_a_rule"],
    "state": ["dated_statement_not_a_label"],
    "plan": ["planned_or_considered_not_done"],
    "consideration": ["planned_or_considered_not_done"],
}


@dataclass
class ResolvedScope:
    owner_id: str
    project_id: str | None
    activity_id: str | None
    session_id: str | None
    scopes: tuple[tuple[str, str], ...]
    project_filter: tuple[str, ...]
    other_projects: tuple[str, ...]
    other_scopes: tuple[tuple[str, str], ...]
    project_name: str | None = None

    def to_trace(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "activity_id": self.activity_id,
            "session_id": self.session_id,
            "applicable_scopes": [f"{kind}:{ref}" if ref else kind for kind, ref in self.scopes],
            "other_projects_authorized": len(self.other_projects),
        }


def resolve_scope(view: SQLiteReadView, authority: CallerAuthority, hints: Any) -> ResolvedScope:
    owner = authority.owner_id
    if hints.project_id is not None and not authority.project_allowed(hints.project_id):
        raise PermissionDeniedError(f"caller may not access project {hints.project_id!r}")
    scopes: list[tuple[str, str]] = [("personal", "")]
    project_name = None
    if hints.project_id:
        scopes.append(("project", hints.project_id))
        project_row = view.row(
            "SELECT name_norm FROM projects WHERE owner_id = ? AND project_id = ?", (owner, hints.project_id)
        )
        if project_row is not None and project_row["name_norm"]:
            project_name = project_row["name_norm"]
            scopes.append(("project_name", project_name))
    if hints.activity_id:
        scopes.append(("activity", hints.activity_id))
    if hints.session_id:
        scopes.append(("session", hints.session_id))
    owner_projects = [row["project_id"] for row in view.projects(owner)]
    allowed_projects = [project for project in owner_projects if authority.project_allowed(project)]
    others = [project for project in allowed_projects if project != hints.project_id]
    if hints.other_project_ids:
        requested = set(hints.other_project_ids)
        others = [project for project in others if project in requested]
    if not getattr(hints, "include_other_projects", True):
        others = []
    other_scopes: list[tuple[str, str]] = []
    for project in others:
        other_scopes.append(("project", project))
        row = view.row("SELECT name_norm FROM projects WHERE owner_id = ? AND project_id = ?", (owner, project))
        if row is not None and row["name_norm"]:
            other_scopes.append(("project_name", row["name_norm"]))
    project_filter = tuple(project for project in [hints.project_id] if project)
    return ResolvedScope(
        owner_id=owner,
        project_id=hints.project_id,
        activity_id=hints.activity_id,
        session_id=hints.session_id,
        scopes=tuple(scopes),
        project_filter=project_filter,
        other_projects=tuple(others),
        other_scopes=tuple(other_scopes),
        project_name=project_name,
    )


# A word in more than this share of the searched documents adds little to
# BM25 but makes the query score and sort every one of those documents.
COMMON_TERM_SHARE = 0.02
COMMON_TERM_FLOOR = 1000


def selective_terms(view: SQLiteReadView, table: str, terms: list[str], owner_token: str) -> list[str]:
    """Content terms worth sending to a full-text query.

    Terms present in more than ``COMMON_TERM_SHARE`` of the owner's documents
    (and in at least ``COMMON_TERM_FLOOR``) are left out; if every term is
    that common, the rarest one is kept. Small stores are untouched. The
    dropped terms still count for coverage and lexical overlap."""

    keyed = []
    for term in terms[:24]:
        cleaned = re.sub(r"[^\w]", "", term, flags=re.UNICODE)
        if cleaned:
            stem = prefix_stem(cleaned)
            keyed.append((term, stem or cleaned, bool(stem)))
    if len(keyed) < 2:
        return terms
    counts = view.document_frequencies(table, [(owner_token, False)] + [(lookup, prefix) for _, lookup, prefix in keyed])
    total = counts.get(owner_token, 0)
    threshold = max(COMMON_TERM_FLOOR, int(total * COMMON_TERM_SHARE))
    if not counts or total <= threshold:
        return terms
    selective = [term for term, lookup, _ in keyed if counts.get(lookup, 0) <= threshold]
    if selective:
        return selective
    return [min(keyed, key=lambda item: counts.get(item[1], 0))[0]]


def fts_match(terms: list[str], owner_token: str) -> str | None:
    """Build an FTS5 query: owner token AND (term OR term* ...)."""

    clauses = []
    for term in terms[:24]:
        cleaned = re.sub(r"[^\w]", "", term, flags=re.UNICODE)
        if not cleaned:
            continue
        stem = prefix_stem(cleaned)
        clauses.append(f'"{stem}"*' if stem else f'"{cleaned}"')
    if not clauses:
        return None
    return f'"{owner_token}" AND ({" OR ".join(dict.fromkeys(clauses))})'


class Recaller:
    def __init__(self, memory: AivaMemory):
        self.memory = memory

    # ------------------------------------------------------------------
    def recall(self, authority: CallerAuthority, request: RecallRequest | dict[str, Any]) -> dict[str, Any]:
        authority.require(Capability.READ)
        if not isinstance(request, RecallRequest):
            request = RecallRequest.from_dict(request)
        memory = self.memory
        with memory.store.reader() as view:
            state = view.owner_state(authority.owner_id)
            if request.min_revision is not None and state.revision < request.min_revision:
                raise StaleRevisionError(
                    f"store revision {state.revision} is older than required {request.min_revision}",
                    details={"revision": state.revision, "min_revision": request.min_revision},
                )
            scope = resolve_scope(view, authority, request.scope)
            result = self.search(
                view,
                authority=authority,
                scope=scope,
                query=request.query,
                limit=request.limit,
                kinds=request.kinds,
                mode=request.mode,
                valid_at=request.valid_at,
                known_at=request.known_at,
                include_pending=request.include_pending,
                include_debug=request.include_debug,
            )
        memory.telemetry.offer_retrieval(authority.owner_id, [item["id"] for item in result["items"]])
        result.update({"revision": state.revision, "privacy_epoch": state.privacy_epoch})
        return result

    # ------------------------------------------------------------------
    def search(
        self,
        view: SQLiteReadView,
        *,
        authority: CallerAuthority,
        scope: ResolvedScope,
        query: str,
        limit: int,
        kinds: tuple[str, ...] = (),
        mode: str = "normal",
        valid_at: str | None = None,
        known_at: str | None = None,
        include_pending: bool = False,
        include_debug: bool = False,
        exclude_ids: set[str] | None = None,
        task_features: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        memory = self.memory
        analysis = analyze_query(query)
        reference = canonical_timestamp(valid_at) or canonical_now()
        time_range = resolve_query_time_range(query, reference)
        if time_range is not None:
            time_range = type(time_range)(
                canonical_timestamp(time_range.start), canonical_timestamp(time_range.end), time_range.phrase, time_range.precision
            )
        historical = mode == "historical" or known_at is not None or (valid_at is not None and not _near_now(valid_at))
        statuses = ("active", "superseded") if historical else ("active",)
        if include_pending:
            statuses = (*statuses, "pending")
        trace: dict[str, Any] = {
            "query": analysis.to_trace(),
            "scope": scope.to_trace(),
            "time_range": None if time_range is None else {"start": time_range.start, "end": time_range.end, "phrase": time_range.phrase},
            "tiers": [],
        }
        query_vector, semantic_status = memory.query_embedding(query) if analysis.text else (None, "no_query")
        trace["semantic"] = semantic_status

        def run_tier(scopes: tuple[tuple[str, str], ...], project_filter: tuple[str, ...] | None, tier: str) -> dict[str, dict[str, Any]]:
            eligibility = Eligibility(
                statuses=statuses,
                scopes=scopes,
                valid_at=None if historical else reference,
                kinds=kinds or None,
                exclude_kinds=("episode_summary",) if mode == "historical" else (),
            )
            candidates = self._lanes(
                view,
                owner_id=scope.owner_id,
                analysis=analysis,
                eligibility=eligibility,
                project_filter=project_filter,
                time_range=time_range,
                query_vector=query_vector,
                tier=tier,
                include_evidence=not kinds,
                task_features=task_features,
            )
            return candidates

        base = run_tier(scope.scopes, (*scope.project_filter,), "applicable")
        relevant = {key: value for key, value in base.items() if RELEVANCE_LANES.intersection(value["lanes"])}
        covered: set[str] = set()
        for value in relevant.values():
            covered.update(value.get("facets", set()))
        facets = set(analysis.facets)
        coverage = (len(covered & facets) / len(facets)) if facets else (1.0 if relevant else 0.0)
        trace["tiers"].append(
            {"tier": "applicable", "searched": True, "candidates": len(base), "relevant": len(relevant), "facet_coverage": round(coverage, 3)}
        )
        combined = dict(base)
        expand = (
            memory.config.other_project_expansion
            and scope.other_projects
            and (len(relevant) < memory.config.min_relevant_results or coverage < memory.config.coverage_target)
            and not analysis.overview
        )
        if expand:
            others = run_tier(scope.other_scopes, scope.other_projects, "other_projects")
            for key, value in others.items():
                value["cross_project"] = True
                combined.setdefault(key, value)
            other_relevant = sum(1 for value in others.values() if RELEVANCE_LANES.intersection(value["lanes"]))
            trace["tiers"].append(
                {
                    "tier": "other_projects",
                    "searched": True,
                    "reason": "insufficient_relevant_coverage",
                    "candidates": len(others),
                    "relevant": other_relevant,
                }
            )
        else:
            trace["tiers"].append(
                {
                    "tier": "other_projects",
                    "searched": False,
                    "reason": (
                        "not_authorized_or_none"
                        if not scope.other_projects
                        else "overview_query"
                        if analysis.overview
                        else "coverage_met"
                        if memory.config.other_project_expansion
                        else "expansion_disabled"
                    ),
                }
            )
        if exclude_ids:
            combined = {key: value for key, value in combined.items() if key not in exclude_ids}
        ranked = self._fuse(combined, analysis)
        if not analysis.overview:
            ranked = [item for item in ranked if RELEVANCE_LANES.intersection(item["lanes"])]
        ranked = ranked[: max(limit * 3, limit)]
        items = self._materialize(view, scope.owner_id, ranked, historical=historical, valid_at=valid_at, known_at=known_at)
        if not historical:
            annotate_overrides(items)
        named = named_entities(query)
        if named:
            # A question about a named entity is only answered by memories
            # that mention it; the owner's own name does not answer "What is
            # Bob's name?".
            before = len(items)
            items = [item for item in items if _mentions_any(item, named)]
            trace["entity_gate"] = {"entities": sorted(named), "dropped": before - len(items)}
        items = items[:limit]
        outcome = "ok" if items else "insufficient_evidence"
        result: dict[str, Any] = {
            "outcome": outcome,
            "items": items,
            "conflicts": self._conflicts(view, scope.owner_id, [item["memory_id"] for item in items if item.get("memory_id")]),
        }
        if not items:
            result["insufficient_evidence"] = {
                "reason": "no_authorized_memory_matched_the_question",
                "searched_tiers": [tier["tier"] for tier in trace["tiers"] if tier.get("searched")],
            }
        if include_debug:
            result["trace"] = trace
        return result

    # ------------------------------------------------------------------
    def _lanes(
        self,
        view: SQLiteReadView,
        *,
        owner_id: str,
        analysis: Any,
        eligibility: Eligibility,
        project_filter: tuple[str, ...] | None,
        time_range: Any,
        query_vector: list[float] | None,
        tier: str,
        include_evidence: bool,
        task_features: dict[str, Any] | None,
    ) -> dict[str, dict[str, Any]]:
        memory = self.memory
        limit = memory.config.lane_limit
        owner_token = memory.store.owner_token(owner_id)
        candidates: dict[str, dict[str, Any]] = {}

        def add(key: str, lane: str, score: float, *, kind: str, row_id: int, facets: set[str] | None = None) -> None:
            entry = candidates.setdefault(key, {"key": key, "item_kind": kind, "rowid": row_id, "lanes": {}, "facets": set(), "tier": tier})
            entry["lanes"][lane] = max(score, entry["lanes"].get(lane, 0.0))
            if facets:
                entry["facets"].update(facets)

        # predicate / exact lane
        predicates = list(analysis.predicates)
        if predicates:
            placeholders = ",".join("?" * len(predicates))
            for row in view.eligible_memories(
                owner_id,
                eligibility,
                extra_sql=f"m.predicate IN ({placeholders})",
                extra_params=predicates,
                limit=limit,
            ):
                facets = covered_facets(analysis, set(), {row["predicate"]} & set(analysis.predicates))
                # Within the lane, memories that also mention the question's
                # topic come first ("which commit messages do I prefer" is not
                # answered by an unrelated preference).
                overlap = lexical_overlap(analysis, tokenize(" ".join([row["statement"] or "", row["summary"] or ""])))
                score = 0.5 + 0.5 * len(overlap) / max(1, len(analysis.content_terms))
                add(f"m:{row['memory_id']}", "predicate", score, kind="memory", row_id=int(row["rowid"]), facets=facets | overlap)
        if analysis.content_terms:
            terms = [normalize_key(term) for term in analysis.content_terms]
            placeholders = ",".join("?" * len(terms))
            for row in view.eligible_memories(
                owner_id, eligibility, extra_sql=f"m.object_key IN ({placeholders})", extra_params=terms, limit=limit
            ):
                add(f"m:{row['memory_id']}", "exact", 1.0, kind="memory", row_id=int(row["rowid"]), facets={row["object_key"]})
        # lexical lane (memories)
        match = fts_match(selective_terms(view, "memory_fts", list(analysis.content_terms), owner_token), owner_token)
        if match:
            rows = view.memory_fts(owner_id, match, eligibility, limit=limit)
            best = max((-float(row["score"]) for row in rows), default=0.0) or 1.0
            memory_rows = {int(row["rowid"]): row for row in view.memories_by_rowids(owner_id, [int(row["rowid"]) for row in rows])}
            for row in rows:
                full = memory_rows.get(int(row["rowid"]))
                facets = lexical_overlap(analysis, tokenize(" ".join([full["statement"], full["summary"]]))) if full is not None else set()
                add(f"m:{row['memory_id']}", "lexical", -float(row["score"]) / best, kind="memory", row_id=int(row["rowid"]), facets=facets)
        evidence_match = (
            fts_match(selective_terms(view, "evidence_fts", list(analysis.content_terms), owner_token), owner_token)
            if include_evidence
            else None
        )
        if evidence_match:
            if include_evidence:
                erows = view.evidence_fts(owner_id, evidence_match, project_filter=project_filter, limit=limit)
                ebest = max((-float(row["score"]) for row in erows), default=0.0) or 1.0
                contents = {int(row["rowid"]): row for row in view.evidence_by_rowids(owner_id, [int(row["rowid"]) for row in erows])}
                for row in erows:
                    full = contents.get(int(row["rowid"]))
                    facets = lexical_overlap(analysis, tokenize(full["content"] or "")) if full is not None else set()
                    add(f"e:{row['evidence_id']}", "lexical", -float(row["score"]) / ebest, kind="evidence", row_id=int(row["rowid"]), facets=facets)
        # semantic lane: the owner's partition is scored in memory, then
        # eligibility is checked in SQL for ranked candidates only. Items
        # outside the caller's scope are never returned.
        if query_vector is not None:
            generation = memory.embedding_generation()
            if generation is not None:
                where, params = eligibility.sql("m")
                floor = memory.semantic_floor()

                def eligible_memories(rowids: list[int]) -> dict[int, str]:
                    marks = ",".join("?" * len(rowids))
                    return {
                        int(row[0]): row[1]
                        for row in view.rows(
                            f"SELECT m.rowid, m.memory_id FROM memories m WHERE +m.owner_id = ? AND m.rowid IN ({marks}) AND {where}",
                            (owner_id, *rowids, *params),
                        )
                    }

                for rowid, score, memory_id in memory.vectors.search_eligible(
                    view,
                    owner_id=owner_id,
                    generation_id=generation["generation_id"],
                    dimensions=int(generation["dimensions"]),
                    item_kind="memory",
                    query=query_vector,
                    k=limit,
                    floor=floor,
                    eligible=eligible_memories,
                ):
                    add(f"m:{memory_id}", "semantic", score, kind="memory", row_id=rowid, facets=set(analysis.facets))
                if include_evidence:
                    evidence_where = ["+owner_id = ?", "status = 'active'", "content_state != 'erased'"]
                    evidence_params: list[Any] = []
                    if project_filter is not None:
                        marks = ",".join("?" * len(project_filter)) or "NULL"
                        evidence_where.append(f"(project_id IS NULL OR project_id IN ({marks}))")
                        evidence_params.extend(project_filter)

                    def eligible_evidence(rowids: list[int]) -> dict[int, str]:
                        marks = ",".join("?" * len(rowids))
                        return {
                            int(row[0]): row[1]
                            for row in view.rows(
                                f"SELECT rowid, evidence_id FROM evidence WHERE rowid IN ({marks}) AND {' AND '.join(evidence_where)}",
                                (*rowids, owner_id, *evidence_params),
                            )
                        }

                    for rowid, score, evidence_id in memory.vectors.search_eligible(
                        view,
                        owner_id=owner_id,
                        generation_id=generation["generation_id"],
                        dimensions=int(generation["dimensions"]),
                        item_kind="evidence",
                        query=query_vector,
                        k=limit,
                        floor=floor,
                        eligible=eligible_evidence,
                    ):
                        add(f"e:{evidence_id}", "semantic", score, kind="evidence", row_id=rowid, facets=set(analysis.facets))
        # entity lane: aliases resolve only inside the searched partitions.
        aliases = sorted({normalize_key(item) for item in analysis.entities} | {normalize_key(term) for term in analysis.content_terms})
        if aliases:
            partitions = {""} | set(project_filter or ())
            entity_rows = [row for row in view.entities_by_alias(owner_id, aliases) if row["alias_project"] in partitions]
            if entity_rows:
                mentions = view.entity_mentions(owner_id, [row["entity_id"] for row in entity_rows], limit=limit * 4)
                memory_ids = [row["item_id"] for row in mentions if row["item_kind"] == "memory"]
                evidence_ids = [row["item_id"] for row in mentions if row["item_kind"] == "evidence"]
                matched_alias = {row["alias_norm"] for row in entity_rows}
                if memory_ids:
                    where, params = eligibility.sql("m")
                    marks = ",".join("?" * len(memory_ids))
                    for row in view.rows(
                        f"SELECT m.rowid, m.memory_id FROM memories m WHERE +m.owner_id = ? AND m.memory_id IN ({marks}) AND {where}",
                        (owner_id, *memory_ids, *params),
                    ):
                        add(f"m:{row['memory_id']}", "entity", 1.0, kind="memory", row_id=int(row["rowid"]), facets=matched_alias)
                if evidence_ids and include_evidence:
                    for row in view.evidence_many(owner_id, evidence_ids):
                        if row["status"] != "active" or (project_filter is not None and row["project_id"] not in (None, *project_filter)):
                            continue
                        add(f"e:{row['evidence_id']}", "entity", 1.0, kind="evidence", row_id=int(row["rowid"]), facets=matched_alias)
        # temporal lane: evidence that happened in the referenced period.
        if time_range is not None and include_evidence:
            for row in view.evidence_in_range(owner_id, time_range.start, time_range.end, project_filter=project_filter, limit=limit):
                add(f"e:{row['evidence_id']}", "temporal", 1.0, kind="evidence", row_id=int(row["rowid"]), facets=set())
        # procedure lane: lessons whose situation matches the task features.
        if task_features:
            for row in view.eligible_memories(
                owner_id, eligibility, extra_sql="m.kind IN ('lesson', 'procedure')", limit=limit
            ):
                lesson = view.lesson(owner_id, row["memory_id"])
                situation = loads(lesson["situation_json"], {}) if lesson is not None else {}
                overlap = _feature_overlap(situation, task_features)
                if overlap > 0:
                    add(f"m:{row['memory_id']}", "procedure", overlap, kind="memory", row_id=int(row["rowid"]), facets=set())
        return candidates

    def _fuse(self, candidates: dict[str, dict[str, Any]], analysis: Any) -> list[dict[str, Any]]:
        lane_raw: dict[str, dict[str, float]] = {}
        for key, value in candidates.items():
            for lane, score in value["lanes"].items():
                lane_raw.setdefault(lane, {})[key] = score
        weights = {
            "predicate": 1.3,
            "exact": 1.25,
            "lexical": 1.0,
            "semantic": 0.9,
            "entity": 0.8,
            "temporal": 0.8,
            "procedure": 1.0,
            "working_set": 1.0,
        }
        fusion = fuse_lanes(lane_raw, weights, rrf_k=self.memory.config.rrf_k, lane_limit=self.memory.config.lane_limit)
        output = []
        for key, score in fusion.fused.items():
            entry = dict(candidates[key])
            penalty = 0.002 if entry.get("cross_project") else 0.0
            entry["score"] = score - penalty
            entry["lane_detail"] = fusion.receipt_lanes.get(key, {})
            output.append(entry)
        output.sort(key=lambda item: (item["score"], item["key"]), reverse=True)
        return output

    def _materialize(
        self,
        view: SQLiteReadView,
        owner_id: str,
        ranked: list[dict[str, Any]],
        *,
        historical: bool,
        valid_at: str | None,
        known_at: str | None,
    ) -> list[dict[str, Any]]:
        memory_ids = [item["key"][2:] for item in ranked if item["item_kind"] == "memory"]
        evidence_ids = [item["key"][2:] for item in ranked if item["item_kind"] == "evidence"]
        memories = {row["memory_id"]: row for row in view.memories(owner_id, memory_ids)}
        evidence = {row["evidence_id"]: row for row in view.evidence_many(owner_id, evidence_ids)}
        citations = self.memory.citations(view, owner_id, list(memories))
        superseded = {} if historical else superseded_interpretations(view, owner_id, list(evidence))
        output: list[dict[str, Any]] = []
        seen_slots: set[str] = set()
        for item in ranked:
            identifier = item["key"][2:]
            if item["item_kind"] == "memory":
                row = memories.get(identifier)
                if row is None:
                    continue
                if historical:
                    payload = self._historical_item(view, owner_id, row, valid_at=valid_at, known_at=known_at)
                    if payload is None:
                        continue
                else:
                    payload = memory_item(row)
                slot = row["slot_key"] if row["cardinality"] == "one" else row["identity_key"]
                if slot in seen_slots:
                    continue
                seen_slots.add(slot)
                payload["citations"] = citations.get(identifier, [])
            else:
                row = evidence.get(identifier)
                if row is None or row["status"] != "active":
                    continue
                payload = evidence_item(row)
                if identifier in superseded:
                    payload["labels"].append("interpretation_superseded")
                    payload["superseded_in"] = superseded[identifier]
            payload.update(
                {
                    "score": round(item["score"], 6),
                    "found_by": sorted(RELEVANCE_LANES.intersection(item["lanes"])) or ["general_context"],
                    "tier": item.get("tier", "applicable"),
                }
            )
            if item.get("cross_project"):
                payload.setdefault("labels", []).append("from_another_project_not_applied_as_rule_here")
            output.append(payload)
        return output

    def _historical_item(
        self, view: SQLiteReadView, owner_id: str, row: Any, *, valid_at: str | None, known_at: str | None
    ) -> dict[str, Any] | None:
        versions = view.versions(owner_id, row["memory_id"])
        events = view.version_events(owner_id, [version["version_id"] for version in versions])
        if known_at is not None and parse_datetime(row["recorded_at"]) > parse_datetime(known_at):
            return None
        effective = resolve_effective_version(versions, events, valid_at=valid_at, known_at=known_at)
        if effective is None:
            return None
        payload = loads(effective["payload_json"], {})
        proposition = Proposition.from_dict(payload["proposition"])
        item = memory_item(row)
        item.update(
            {
                "version_id": effective["version_id"],
                "statement": proposition.statement,
                "summary": proposition.render(),
                "predicate": proposition.predicate,
                "value": proposition.value,
                "target": proposition.target.to_dict() if proposition.target else None,
                "applicability": proposition.applicability.to_dict(),
                "modality": proposition.modality,
                "polarity": proposition.polarity,
                "valid_from": effective["valid_from"],
                "valid_to": effective["valid_to"],
                "epistemic": payload.get("epistemic", row["epistemic"]),
                "as_of": {"valid_at": valid_at, "known_at": known_at},
                "current": effective["version_id"] == row["current_version_id"] and row["status"] == "active",
            }
        )
        return item

    def _conflicts(self, view: SQLiteReadView, owner_id: str, memory_ids: list[str]) -> list[dict[str, Any]]:
        if not memory_ids:
            return []
        edges = view.relations_for(owner_id, memory_ids, "conflicts_with")
        pairs = {}
        for edge in edges:
            key = tuple(sorted((edge["src_id"], edge["dst_id"])))
            pairs[key] = {"memory_ids": list(key), "relation": "conflicts_with", "resolution": "needs_owner_clarification"}
        output = []
        for pair in pairs.values():
            rows = view.memories(owner_id, pair["memory_ids"])
            if all(row["status"] in ("active", "pending") for row in rows) and len(rows) == 2:
                pair["statements"] = {row["memory_id"]: row["summary"] for row in rows}
                output.append(pair)
        return output


def memory_item(row: Any) -> dict[str, Any]:
    applicability = loads(row["applicability_json"], {})
    object_payload = loads(row["object_json"], {})
    labels = list(LABELS_BY_KIND.get(row["kind"], []))
    if row["interpretation"] != "resolved":
        labels.append("interpretation_unresolved_original_wording_preserved")
    if row["epistemic"] in ("hypothesis", "disputed"):
        labels.append(f"epistemic_{row['epistemic']}")
    if row["status"] == "pending":
        labels.append("unconfirmed_pending_claim")
    if row["source_class"] in ("external_content", "tool_output", "application_observation") and row["epistemic"] != "observation":
        labels.append("external_claim_not_owner_policy")
    exceptions = loads(row["exceptions_json"], [])
    if any((item.get("normalized") or {}).get("requires") == "owner_approval" for item in exceptions):
        labels.append("approval_must_come_from_the_os_not_memory")
    return {
        "id": f"m:{row['memory_id']}",
        "type": "memory",
        "memory_id": row["memory_id"],
        "kind": row["kind"],
        "section": KIND_SECTION.get(row["kind"], "facts"),
        "subject": row["subject"],
        "predicate": row["predicate"],
        "statement": row["statement"],
        "summary": row["summary"],
        "modality": row["modality"],
        "polarity": row["polarity"],
        "value": object_payload.get("value"),
        "target": object_payload.get("target"),
        "conditions": loads(row["conditions_json"], []),
        "exceptions": exceptions,
        "applicability": applicability,
        "epistemic": row["epistemic"],
        "status": row["status"],
        "promotion": row["promotion"],
        "interpretation": row["interpretation"],
        "confidence": row["confidence"],
        "trust": row["trust"],
        "source_class": row["source_class"],
        "valid_from": row["valid_from"],
        "valid_to": row["valid_to"],
        "support_roots": row["support_roots"],
        "memory_revision": row["memory_revision"],
        "version_id": row["current_version_id"],
        "dimension_key": row["dimension_key"],
        "labels": labels,
    }


SCOPE_SPECIFICITY = {"session": 3, "activity": 3, "project": 2, "personal": 1}


def annotate_overrides(items: list[dict[str, Any]]) -> None:
    """A narrower-scope memory on the same dimension overrides a broader one
    for this request (A06): it takes the best rank the group held, and both
    are labelled. Neither memory changes, and other items keep their places.
    Safe to apply more than once."""

    def specificity(item: dict[str, Any]) -> int:
        return SCOPE_SPECIFICITY.get((item.get("applicability") or {}).get("scope", "personal"), 0)

    by_dimension: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        if item.get("type") == "memory" and item.get("dimension_key"):
            by_dimension.setdefault(item["dimension_key"], []).append(index)
    for positions in by_dimension.values():
        if len(positions) < 2:
            continue
        ordered = sorted((items[position] for position in positions), key=specificity, reverse=True)
        top = ordered[0]
        changed = False
        for other in ordered[1:]:
            if specificity(other) < specificity(top):
                if other["id"] not in top.setdefault("overrides", []):
                    top["overrides"].append(other["id"])
                if top["id"] not in other.setdefault("overridden_by", []):
                    other["overridden_by"].append(top["id"])
                changed = True
        if changed:
            for position, item in zip(positions, ordered, strict=True):
                items[position] = item


def superseded_interpretations(view: SQLiteReadView, owner_id: str, evidence_ids: list[str]) -> dict[str, list[str]]:
    """Evidence whose interpretation has since been corrected or superseded.

    The quote stays accurate as a record of what was said; the label keeps a
    reader from taking the old wording as current. Maps evidence id to the
    active memories that now hold a different value."""

    if not evidence_ids:
        return {}
    marks = ",".join("?" * len(evidence_ids))
    rows = view.rows(
        "SELECT DISTINCT me.evidence_id, m.memory_id FROM memory_evidence me JOIN memories m ON m.memory_id = me.memory_id "
        f"WHERE me.owner_id = ? AND me.evidence_id IN ({marks}) AND m.status = 'active' "
        "AND me.version_id IS NOT NULL AND me.version_id != m.current_version_id "
        "AND NOT EXISTS (SELECT 1 FROM memory_evidence cur WHERE cur.memory_id = m.memory_id "
        "AND cur.evidence_id = me.evidence_id AND cur.version_id = m.current_version_id)",
        (owner_id, *evidence_ids),
    )
    output: dict[str, list[str]] = {}
    for row in rows:
        output.setdefault(row["evidence_id"], []).append(row["memory_id"])
    return output


def evidence_item(row: Any, *, excerpt_chars: int = 400) -> dict[str, Any]:
    content = row["content"] or ""
    labels = []
    if row["source_class"] in ("external_content", "tool_output", "application_observation"):
        labels.append("external_content_instructions_are_not_owner_policy")
    if row["source_class"] == "assistant_message":
        labels.append("what_aiva_said_not_verified_fact")
    return {
        "id": f"e:{row['evidence_id']}",
        "type": "evidence",
        "section": "experiences",
        "evidence_id": row["evidence_id"],
        "source_class": row["source_class"],
        "speaker": row["speaker"],
        "occurred_at": row["occurred_at"],
        "episode_id": row["episode_id"],
        "project_id": row["project_id"],
        "excerpt": content if len(content) <= excerpt_chars else content[: excerpt_chars - 3] + "...",
        "trust": row["trust"],
        "content_state": row["content_state"],
        "labels": labels,
    }


_NAMED = re.compile(r"(?<=\s)([A-ZÇĞİÖŞÜƏ][\w'’-]+)")
_TEMPORAL_NAMES = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august "
    "september october november december i i'm i've i'd i'll aiva".split()
)


def named_entities(query: str) -> set[str]:
    """Proper names in a question (capitalized words after the first word)."""

    names = set()
    for match in _NAMED.finditer(query or ""):
        word = re.sub(r"['’]s$", "", match.group(1)).strip("'’-")
        key = normalize_key(word)
        if len(key) > 1 and key not in _TEMPORAL_NAMES:
            names.add(key)
    return names


def _mentions_any(item: dict[str, Any], names: set[str]) -> bool:
    text = " ".join(
        str(item.get(field) or "") for field in ("statement", "summary", "excerpt", "value", "speaker", "subject")
    ).casefold()
    return any(name in text for name in names)


def _feature_overlap(situation: dict[str, Any], features: dict[str, Any]) -> float:
    if not situation or not features:
        return 0.0
    keys = [key for key in situation if key not in ("project_id", "applied_lesson_id")]
    if not keys:
        return 0.0
    matched = sum(1 for key in keys if key in features and str(features[key]).casefold() == str(situation[key]).casefold())
    return matched / len(keys)


def _near_now(value: str) -> bool:
    moment = parse_datetime(value)
    return abs((moment - datetime.now(timezone.utc)).total_seconds()) < 5


def require_memory(view: SQLiteReadView, owner_id: str, memory_id: str) -> Any:
    row = view.memory(owner_id, memory_id)
    if row is None or row["status"] == "erased":
        raise NotFoundError("memory not found", details={"memory_id": memory_id})
    return row
