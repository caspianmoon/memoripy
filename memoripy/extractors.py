from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .semantics import (
    ParseContext,
    Proposition,
    PropositionKind,
    identity_key,
    parse_propositions,
)
from .temporal import infer_temporal_bounds
from .types import (
    Durability,
    EventType,
    EvidenceItem,
    MemoryKind,
    MemoryLayer,
    MemoryState,
    SourceType,
    TrustLevel,
)
from .utils import extract_entities, normalize_key, normalize_text, stable_hash, summarize_text, tokenize


@dataclass
class MemoryCandidate:
    kind: str
    key: str
    value: str
    summary: str
    confidence: float
    state: str = MemoryState.ACTIVE.value
    metadata: dict[str, Any] = field(default_factory=dict)
    entity_names: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    layer: str = MemoryLayer.SEMANTIC.value
    salience: float = 0.0
    source_type: str = SourceType.UNKNOWN.value
    trust_level: str = TrustLevel.DERIVED.value
    durability: str = Durability.DURABLE.value
    subject: str | None = None
    observed_at: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    evidence_spans: list[dict[str, Any]] = field(default_factory=list)
    proposition: dict[str, Any] | None = None

    def canonical_value(self) -> str:
        return normalize_key(self.value)


# Legacy (v4) key names for profile predicates, kept so existing stores and
# callers keep their slots. "is_from" used to share the "location" key with
# residence; origin and residence are now separate predicates.
_LEGACY_PROFILE_KEYS = {
    "has_name": "name",
    "has_nickname": "nickname",
    "has_surname": "surname",
    "has_first_name": "first_name",
    "has_full_name": "full_name",
    "has_age": "age",
    "lives_in": "location",
    "is_from": "origin",
    "born_in": "birthplace",
    "works_at": "employer",
    "occupation": "occupation",
}
_SPEAKER_BY_SOURCE = {
    SourceType.USER_MESSAGE.value: "owner",
    SourceType.SYSTEM_INSTRUCTION.value: "owner",
    SourceType.EXPLICIT_APPLICATION_WRITE.value: "owner",
    SourceType.ASSISTANT_MESSAGE.value: "assistant",
    SourceType.ASSISTANT_ACTION.value: "assistant",
    SourceType.EXTERNAL_DOCUMENT.value: "external",
    SourceType.TOOL_RESULT.value: "tool",
    SourceType.TOOL_CALL.value: "tool",
    SourceType.RETRIEVED_MEMORY.value: "external",
    SourceType.GENERATED_SUMMARY.value: "external",
    SourceType.IMPORTED_RECORD.value: "external",
}


def parse_context_for_evidence(evidence: EvidenceItem, *, task_imperatives: bool = False) -> ParseContext:
    return ParseContext(
        speaker=_SPEAKER_BY_SOURCE.get(evidence.source_type, "external"),
        speaker_name=evidence.name if evidence.source_type == SourceType.EXTERNAL_DOCUMENT.value else None,
        reference_time=evidence.occurred_at or evidence.created_at,
        project_id=evidence.scope.project_id,
        session_id=evidence.scope.run_id,
        task_imperatives=task_imperatives,
    )


class DefaultMemoryExtractor:
    """
    Transparent, deterministic extraction for common statements.

    It is intentionally conservative. Structured propositions come from
    :mod:`memoripy.semantics`, which keeps modality, negation, conditions,
    exceptions, and exact spans. Applications that need broad semantic
    extraction should provide a custom extractor through MemoryPipelineConfig.
    """

    RELATION_PATTERN = re.compile(
        r"\b(?P<left>[^,.!?;]{2,60}?)\s+"
        r"(?P<relation>works at|knows|likes|visited|is friends with|is married to|is dating)\s+"
        r"(?P<right>[^,.!?;]{2,60})",
        re.IGNORECASE | re.UNICODE,
    )
    _FIRST_PERSON = re.compile(r"^(?:i|we|my|our|ben|mən)\b", re.IGNORECASE)

    def extract_semantic(self, evidence: EvidenceItem) -> list[MemoryCandidate]:
        text = evidence.text or ""
        if not normalize_text(text):
            return []

        explicit = self._explicit_candidate(evidence)
        if explicit is not None:
            return [explicit]

        subject = str(evidence.metadata.get("subject") or evidence.scope.user_id or "user")
        candidates: list[MemoryCandidate] = []
        for proposition in parse_propositions(text, parse_context_for_evidence(evidence)):
            candidate = self.candidate_from_proposition(proposition, evidence, default_subject=subject)
            if candidate is not None:
                candidates.append(candidate)
        candidates.extend(self._third_person_relations(evidence, subject))
        return self._dedupe_candidates(candidates)

    def candidate_from_proposition(
        self, proposition: Proposition, evidence: EvidenceItem, *, default_subject: str
    ) -> MemoryCandidate | None:
        kind = proposition.kind
        if kind == PropositionKind.REQUEST.value:
            return None
        statement = proposition.statement.rstrip(" .!?;")
        value = proposition.value
        target_text = proposition.target.text if proposition.target is not None else ""
        sentiment = "negative" if proposition.polarity == "negative" else "positive"
        metadata: dict[str, Any] = {
            "extractor": "deterministic",
            "proposition": proposition.to_dict(),
            "modality": proposition.modality,
            "polarity": proposition.polarity,
        }
        durability = Durability.DURABLE.value
        salience = 0.7
        confidence = proposition.confidence
        tags: list[str]
        if kind == PropositionKind.PROFILE_ATTRIBUTE.value:
            key_name = _LEGACY_PROFILE_KEYS.get(proposition.predicate, proposition.predicate)
            memory_kind = MemoryKind.PROFILE_ATTRIBUTE.value
            key = key_name
            value = value or ""
            summary = f"{key_name.replace('_', ' ').title()}: {value}"
            if proposition.polarity == "negative":
                summary = f"No longer {key_name.replace('_', ' ')}: {value}"
            metadata["topic"] = key_name
            salience = 0.9
            tags = [memory_kind, key_name]
        elif kind == PropositionKind.PREFERENCE.value and proposition.predicate.startswith("favorite:"):
            raw_key = proposition.predicate.split(":", 1)[1]
            memory_kind = MemoryKind.PREFERENCE.value
            key = f"favorite_{raw_key}"
            value = value or ""
            summary = f"Favorite {raw_key}: {value}"
            metadata.update({"sentiment": "positive", "topic": normalize_key(key)})
            salience = 0.86
            tags = ["preference", raw_key, "positive"]
        elif kind == PropositionKind.PREFERENCE.value:
            memory_kind = MemoryKind.PREFERENCE.value
            value = target_text
            key = f"preference_{stable_hash(normalize_key(value))[:16]}"
            summary = f"{sentiment.title()} preference: {value}"
            metadata.update({"sentiment": sentiment, "topic": normalize_key(value)})
            salience = 0.76
            tags = ["preference", sentiment]
        elif kind in (PropositionKind.CONSTRAINT.value, PropositionKind.PERMISSION.value):
            memory_kind = MemoryKind.CONSTRAINT.value
            value = statement
            key = f"constraint_{identity_key(proposition)[3:19]}"
            summary = f"Constraint: {proposition.render()}"
            metadata["topic"] = normalize_key(proposition.predicate + " " + target_text)
            durability = (
                Durability.PINNED.value
                if proposition.applicability.durability == "standing"
                else Durability.SESSION.value
            )
            salience = 0.92
            tags = [memory_kind, proposition.modality]
        elif kind == PropositionKind.DECISION.value:
            memory_kind = MemoryKind.DECISION.value
            value = target_text or statement
            key = f"decision_{stable_hash(normalize_key(value))[:16]}"
            summary = f"Decision: {value}"
            salience = 0.84
            tags = [memory_kind]
        elif kind == PropositionKind.COMMITMENT.value:
            memory_kind = MemoryKind.COMMITMENT.value
            value = statement
            key = f"commitment_{stable_hash(normalize_key(value))[:16]}"
            summary = f"Commitment: {value}"
            metadata["commitment_state"] = "open"
            durability = Durability.SESSION.value
            salience = 0.82
            tags = [memory_kind]
        elif kind == PropositionKind.RELATION.value:
            memory_kind = MemoryKind.RELATION.value
            value = value or ""
            key = f"{normalize_key(default_subject)}::{proposition.predicate}::{normalize_key(value)}"
            summary = f"Relation: {proposition.render()}"
            salience = 0.78
            tags = ["relation", proposition.predicate]
        else:
            memory_kind = MemoryKind.FACT.value
            value = statement
            key = f"{kind}_{identity_key(proposition)[3:19]}"
            summary = proposition.render()
            durability = (
                Durability.SESSION.value
                if kind in (PropositionKind.ABILITY.value, PropositionKind.STATE.value)
                else Durability.DURABLE.value
            )
            salience = 0.72
            tags = [kind, proposition.modality]
        if not value:
            return None
        temporal = infer_temporal_bounds(proposition.statement, evidence.occurred_at or evidence.created_at)
        spans = [item.to_dict() for item in (proposition.span, proposition.value_span) if item is not None]
        subject = default_subject if proposition.subject in ("owner", "we") else proposition.subject
        return MemoryCandidate(
            kind=memory_kind,
            key=normalize_key(key).replace(" ", "_"),
            value=value,
            summary=summary,
            confidence=confidence,
            metadata=metadata,
            entity_names=list(dict.fromkeys(extract_entities(evidence.text) + extract_entities(value))),
            tags=list(dict.fromkeys(tags)),
            layer=MemoryLayer.SEMANTIC.value,
            salience=salience,
            source_type=evidence.source_type,
            trust_level=evidence.trust_level,
            durability=durability,
            subject=subject,
            observed_at=evidence.occurred_at or evidence.created_at,
            valid_from=(
                evidence.metadata.get("valid_from")
                or proposition.applicability.valid_from
                or temporal.valid_from
            ),
            valid_to=evidence.metadata.get("valid_to") or proposition.applicability.valid_to or temporal.valid_to,
            evidence_spans=spans,
            proposition=proposition.to_dict(),
        )

    def _third_person_relations(self, evidence: EvidenceItem, subject: str) -> list[MemoryCandidate]:
        text = evidence.text
        temporal = infer_temporal_bounds(text, evidence.occurred_at or evidence.created_at)
        candidates: list[MemoryCandidate] = []
        for match in self.RELATION_PATTERN.finditer(text):
            left = self._clean_captured_value(match.group("left"))
            right = self._clean_captured_value(match.group("right"))
            relation = normalize_key(match.group("relation")).replace(" ", "_")
            if not left or not right or self._FIRST_PERSON.match(left):
                continue
            candidates.append(
                MemoryCandidate(
                    kind=MemoryKind.RELATION.value,
                    key=f"{normalize_key(left)}::{relation}::{normalize_key(right)}",
                    value=f"{left} {relation.replace('_', ' ')} {right}",
                    summary=f"Relation: {left} {relation.replace('_', ' ')} {right}",
                    confidence=0.84,
                    metadata={
                        "extractor": "deterministic",
                        "left": left,
                        "right": right,
                        "relation": relation,
                    },
                    entity_names=[left, right],
                    tags=["relation", relation],
                    layer=MemoryLayer.SEMANTIC.value,
                    salience=0.78,
                    source_type=evidence.source_type,
                    trust_level=evidence.trust_level,
                    durability=Durability.DURABLE.value,
                    subject=subject,
                    observed_at=evidence.occurred_at or evidence.created_at,
                    valid_from=evidence.metadata.get("valid_from") or temporal.valid_from,
                    valid_to=evidence.metadata.get("valid_to") or temporal.valid_to,
                    evidence_spans=[{"start": match.start(), "end": match.end(), "text": match.group(0)}],
                )
            )
        return candidates

    def build_episode_candidate(self, evidence: EvidenceItem) -> MemoryCandidate | None:
        text = normalize_text(evidence.text)
        if not text:
            return None
        token_count = len(tokenize(text))
        base_salience = min(0.1 + (token_count / 40.0), 0.82)
        if evidence.source_type == SourceType.TOOL_RESULT.value:
            base_salience = max(base_salience, 0.78)
        elif evidence.source_type == SourceType.TOOL_CALL.value:
            base_salience = max(base_salience, 0.58)
        elif evidence.source_type == SourceType.ASSISTANT_ACTION.value:
            base_salience = max(base_salience, 0.65)
        elif evidence.source_type == SourceType.USER_MESSAGE.value:
            base_salience = max(base_salience, 0.4)
        elif evidence.source_type in (
            SourceType.RETRIEVED_MEMORY.value,
            SourceType.GENERATED_SUMMARY.value,
        ):
            return None
        if base_salience < 0.38:
            return None
        temporal = infer_temporal_bounds(text, evidence.occurred_at or evidence.created_at)
        generic_key = stable_hash(
            text[:300],
            evidence.modality,
            evidence.event_type,
            evidence.name,
            evidence.scope.to_dict(),
        )[:20]
        prefix = {
            SourceType.TOOL_CALL.value: "Tool call",
            SourceType.TOOL_RESULT.value: "Tool result",
            SourceType.ASSISTANT_ACTION.value: "Assistant action",
            SourceType.EXTERNAL_DOCUMENT.value: "External evidence",
        }.get(evidence.source_type, "Episode")
        return MemoryCandidate(
            kind=MemoryKind.EPISODIC_SUMMARY.value,
            key=f"episode_{generic_key}",
            value=text,
            summary=f"{prefix}: {summarize_text(text, max_words=22)}",
            confidence=min(0.55 + (base_salience * 0.4), 0.92),
            state=MemoryState.ACTIVE.value,
            metadata={
                "extractor": "deterministic",
                "modality": evidence.modality,
                "event_type": evidence.event_type,
                "name": evidence.name,
            },
            entity_names=extract_entities(text),
            tags=["episodic", evidence.modality, evidence.event_type],
            layer=MemoryLayer.EPISODIC.value,
            salience=base_salience,
            source_type=evidence.source_type,
            trust_level=evidence.trust_level,
            durability=(
                Durability.EPHEMERAL.value
                if evidence.source_type == SourceType.TOOL_RESULT.value
                else Durability.SESSION.value
            ),
            subject=str(evidence.metadata.get("subject") or evidence.scope.user_id or "user"),
            observed_at=evidence.occurred_at or evidence.created_at,
            valid_from=evidence.metadata.get("valid_from") or temporal.valid_from,
            valid_to=evidence.metadata.get("valid_to") or temporal.valid_to,
            evidence_spans=[{"start": 0, "end": len(evidence.text), "text": evidence.text}],
        )

    def extract(self, evidence: EvidenceItem) -> list[MemoryCandidate]:
        semantic = self.extract_semantic(evidence)
        episode = self.build_episode_candidate(evidence)
        return [*semantic, *([episode] if episode is not None else [])]

    def _explicit_candidate(self, evidence: EvidenceItem) -> MemoryCandidate | None:
        # Only an explicit application write may carry a structured memory.
        # Nested ``metadata.memory`` on a user message, tool result, or
        # external document is ordinary data, never an authority-bearing write.
        if evidence.source_type != SourceType.EXPLICIT_APPLICATION_WRITE.value:
            return None
        if evidence.event_type != EventType.EXPLICIT_WRITE.value:
            return None
        metadata = dict(evidence.metadata or {})
        explicit = metadata.get("memory")
        if not isinstance(explicit, dict):
            if not metadata.get("memory_type") and not metadata.get("memory_key"):
                return None
            explicit = metadata
        value = normalize_text(str(explicit.get("value") or evidence.text))
        if not value:
            return None
        kind = str(explicit.get("kind") or explicit.get("memory_type") or MemoryKind.FACT.value)
        key = str(explicit.get("key") or explicit.get("memory_key") or f"fact_{stable_hash(value)[:16]}")
        summary = normalize_text(str(explicit.get("summary") or f"{kind.replace('_', ' ').title()}: {value}"))
        layer = str(explicit.get("layer") or MemoryLayer.SEMANTIC.value)
        return MemoryCandidate(
            kind=kind,
            key=key,
            value=value,
            summary=summary,
            confidence=float(explicit.get("confidence", 1.0)),
            state=str(explicit.get("state", MemoryState.ACTIVE.value)),
            metadata={"extractor": "explicit", **dict(explicit.get("metadata") or {})},
            entity_names=list(explicit.get("entity_names") or extract_entities(value)),
            tags=list(explicit.get("tags") or [kind]),
            layer=layer,
            salience=float(explicit.get("salience", 1.0)),
            source_type=evidence.source_type,
            trust_level=str(explicit.get("trust_level") or evidence.trust_level),
            durability=str(explicit.get("durability") or Durability.DURABLE.value),
            subject=explicit.get("subject") or evidence.metadata.get("subject") or evidence.scope.user_id,
            observed_at=explicit.get("observed_at") or evidence.occurred_at or evidence.created_at,
            valid_from=explicit.get("valid_from") or evidence.occurred_at or evidence.created_at,
            valid_to=explicit.get("valid_to"),
            evidence_spans=[{"start": 0, "end": len(evidence.text), "text": evidence.text}],
        )

    CLAUSE_BOUNDARY_PATTERN = re.compile(
        r"\s+(?:and|but|because|while|although|though|then|ve|ama|çünkü)\s+"
        r"(?=(?:i\b|i'm\b|i’d\b|my\b|we\b|our\b|he\b|she\b|they\b|the\b|a\b|an\b|ben\b|biz\b))",
        re.IGNORECASE | re.UNICODE,
    )
    TRAILING_JOINER_PATTERN = re.compile(r"\b(?:and|but|or|ve|ama|ya da)$", re.IGNORECASE | re.UNICODE)

    def _clean_captured_value(self, value: str) -> str:
        cleaned = normalize_text(value)
        if not cleaned:
            return ""
        cleaned = self.CLAUSE_BOUNDARY_PATTERN.split(cleaned, maxsplit=1)[0]
        cleaned = cleaned.strip(" ,.!?;:()[]{}\"'")
        cleaned = self.TRAILING_JOINER_PATTERN.sub("", cleaned).strip()
        return normalize_text(cleaned)

    def _dedupe_candidates(self, candidates: list[MemoryCandidate]) -> list[MemoryCandidate]:
        seen: set[tuple[str, str, str]] = set()
        output: list[MemoryCandidate] = []
        for candidate in candidates:
            key = (candidate.kind, normalize_key(candidate.key), normalize_key(candidate.value))
            if key in seen:
                continue
            seen.add(key)
            output.append(candidate)
        return output
