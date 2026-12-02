"""Deterministic proposition parsing for narrow, tested statement forms.

The parser turns a piece of evidence into structured propositions that keep
modality (``must``, ``must_not``, ``may``, ``prefer``, ``cannot``, ``intend``,
``considered``), polarity, conditions, exceptions, applicability, and exact
source spans. It is intentionally conservative: text that does not match one
of the supported forms produces no proposition rather than a guess.

Coverage is English first, with a small set of Turkish and Azerbaijani forms
(name, residence, origin, workplace, and ``never``/``always`` directives).
It is not a general natural-language parser; model-assisted extraction covers
broader language through an injected provider.

Offsets follow :data:`memoripy.spans.SPAN_CONVENTION` against the exact
original text passed to :func:`parse_propositions`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

from .spans import MappedText, Span
from .utils import normalize_key, stable_hash


class Modality(str, Enum):
    ASSERTED = "asserted"
    MUST = "must"
    MUST_NOT = "must_not"
    MAY = "may"
    PREFER = "prefer"
    CANNOT = "cannot"
    INTEND = "intend"
    CONSIDERED = "considered"


class Polarity(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


class PropositionKind(str, Enum):
    CONSTRAINT = "constraint"
    PERMISSION = "permission"
    PREFERENCE = "preference"
    PROFILE_ATTRIBUTE = "profile_attribute"
    FACT = "fact"
    RELATION = "relation"
    DECISION = "decision"
    COMMITMENT = "commitment"
    PLAN = "plan"
    CONSIDERATION = "consideration"
    ABILITY = "ability"
    EVENT = "event"
    STATE = "state"
    REQUEST = "request"


class ApplicabilityScope(str, Enum):
    PERSONAL = "personal"
    PROJECT = "project"
    ACTIVITY = "activity"
    SESSION = "session"


DIRECTIVE_KINDS = frozenset({PropositionKind.CONSTRAINT.value, PropositionKind.PERMISSION.value})
SINGLE_VALUED_PREDICATES = frozenset(
    {"has_name", "has_nickname", "has_surname", "has_first_name", "has_full_name", "has_age", "lives_in", "is_from",
     "born_in", "works_at", "occupation"}
)
MODALITIES = frozenset(item.value for item in Modality)
POLARITIES = frozenset(item.value for item in Polarity)
KINDS = frozenset(item.value for item in PropositionKind)


@dataclass(frozen=True)
class Qualifier:
    """A condition or exception attached to a proposition."""

    type: str
    text: str
    span: Span | None = None
    normalized: dict[str, Any] | None = None
    resolved: bool = False

    def key(self) -> str:
        if self.resolved and self.normalized:
            return f"{self.type}:" + stable_hash(self.normalized)[:16]
        return f"{self.type}:" + normalize_key(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "text": self.text,
            "span": self.span.to_dict() if self.span else None,
            "normalized": dict(self.normalized) if self.normalized else None,
            "resolved": self.resolved,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Qualifier:
        span = payload.get("span")
        return cls(
            type=str(payload.get("type", "condition")),
            text=str(payload.get("text", "")),
            span=Span.from_dict(span) if isinstance(span, dict) else None,
            normalized=dict(payload["normalized"]) if isinstance(payload.get("normalized"), dict) else None,
            resolved=bool(payload.get("resolved", False)),
        )


@dataclass(frozen=True)
class Applicability:
    """Where and when a proposition should influence behaviour."""

    scope: str = ApplicabilityScope.PERSONAL.value
    project_ids: tuple[str, ...] = ()
    project_names: tuple[str, ...] = ()
    activity_id: str | None = None
    session_id: str | None = None
    durability: str = "standing"
    explicit: bool = False
    valid_from: str | None = None
    valid_to: str | None = None
    resolved: bool = True

    def key(self) -> str:
        if self.scope == ApplicabilityScope.PROJECT.value:
            refs = sorted(self.project_ids) or sorted("name:" + normalize_key(name) for name in self.project_names)
            return "project:" + ",".join(refs)
        if self.scope == ApplicabilityScope.ACTIVITY.value:
            return f"activity:{self.activity_id or ''}"
        if self.scope == ApplicabilityScope.SESSION.value:
            return f"session:{self.session_id or ''}"
        return "personal"

    def refs(self) -> list[tuple[str, str]]:
        if self.scope == ApplicabilityScope.PROJECT.value:
            refs = [("project", item) for item in self.project_ids]
            refs.extend(("project_name", normalize_key(item)) for item in self.project_names)
            return refs or [("project", "")]
        if self.scope == ApplicabilityScope.ACTIVITY.value:
            return [("activity", self.activity_id or "")]
        if self.scope == ApplicabilityScope.SESSION.value:
            return [("session", self.session_id or "")]
        return [("personal", "")]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "project_ids": list(self.project_ids),
            "project_names": list(self.project_names),
            "activity_id": self.activity_id,
            "session_id": self.session_id,
            "durability": self.durability,
            "explicit": self.explicit,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "resolved": self.resolved,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> Applicability:
        payload = payload or {}
        return cls(
            scope=str(payload.get("scope", ApplicabilityScope.PERSONAL.value)),
            project_ids=tuple(str(item) for item in payload.get("project_ids") or ()),
            project_names=tuple(str(item) for item in payload.get("project_names") or ()),
            activity_id=payload.get("activity_id"),
            session_id=payload.get("session_id"),
            durability=str(payload.get("durability", "standing")),
            explicit=bool(payload.get("explicit", False)),
            valid_from=payload.get("valid_from"),
            valid_to=payload.get("valid_to"),
            resolved=bool(payload.get("resolved", True)),
        )


@dataclass(frozen=True)
class Target:
    text: str
    head: str
    qualifiers: tuple[str, ...] = ()
    coref: str | None = None

    def key(self) -> str:
        return " ".join(sorted(self.qualifiers)) + "|" + self.head

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "class": self.head,
            "qualifiers": list(self.qualifiers),
            "coref": self.coref,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> Target | None:
        if not payload:
            return None
        return cls(
            text=str(payload.get("text", "")),
            head=str(payload.get("class") or payload.get("head") or ""),
            qualifiers=tuple(str(item) for item in payload.get("qualifiers") or ()),
            coref=payload.get("coref"),
        )


@dataclass(frozen=True)
class Proposition:
    kind: str
    subject: str
    predicate: str
    modality: str = Modality.ASSERTED.value
    polarity: str = Polarity.POSITIVE.value
    target: Target | None = None
    value: str | None = None
    conditions: tuple[Qualifier, ...] = ()
    exceptions: tuple[Qualifier, ...] = ()
    applicability: Applicability = field(default_factory=Applicability)
    cardinality: str = "many"
    interpretation: str = "resolved"
    revision: bool = False
    tense: str = "present"
    statement: str = ""
    span: Span | None = None
    value_span: Span | None = None
    confidence: float = 0.8
    language: str = "en"
    notes: tuple[str, ...] = ()

    @property
    def family(self) -> str:
        return kind_family(self.kind)

    def object_key(self) -> str:
        if self.value is not None:
            return normalize_key(self.value)
        if self.target is not None:
            return self.target.key()
        return ""

    def render(self) -> str:
        return render_proposition(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "subject": self.subject,
            "predicate": self.predicate,
            "modality": self.modality,
            "polarity": self.polarity,
            "target": self.target.to_dict() if self.target else None,
            "value": self.value,
            "conditions": [item.to_dict() for item in self.conditions],
            "exceptions": [item.to_dict() for item in self.exceptions],
            "applicability": self.applicability.to_dict(),
            "cardinality": self.cardinality,
            "interpretation": self.interpretation,
            "revision": self.revision,
            "tense": self.tense,
            "statement": self.statement,
            "span": self.span.to_dict() if self.span else None,
            "value_span": self.value_span.to_dict() if self.value_span else None,
            "confidence": self.confidence,
            "language": self.language,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Proposition:
        span = payload.get("span")
        value_span = payload.get("value_span")
        return cls(
            kind=str(payload["kind"]),
            subject=str(payload.get("subject", "owner")),
            predicate=str(payload.get("predicate", "")),
            modality=str(payload.get("modality", Modality.ASSERTED.value)),
            polarity=str(payload.get("polarity", Polarity.POSITIVE.value)),
            target=Target.from_dict(payload.get("target")),
            value=payload.get("value"),
            conditions=tuple(Qualifier.from_dict(item) for item in payload.get("conditions") or ()),
            exceptions=tuple(Qualifier.from_dict(item) for item in payload.get("exceptions") or ()),
            applicability=Applicability.from_dict(payload.get("applicability")),
            cardinality=str(payload.get("cardinality", "many")),
            interpretation=str(payload.get("interpretation", "resolved")),
            revision=bool(payload.get("revision", False)),
            tense=str(payload.get("tense", "present")),
            statement=str(payload.get("statement", "")),
            span=Span.from_dict(span) if isinstance(span, dict) else None,
            value_span=Span.from_dict(value_span) if isinstance(value_span, dict) else None,
            confidence=float(payload.get("confidence", 0.8)),
            language=str(payload.get("language", "en")),
            notes=tuple(str(item) for item in payload.get("notes") or ()),
        )


@dataclass(frozen=True)
class ParseContext:
    """Who said the text and where it was said.

    ``speaker`` is ``owner``, ``assistant``, ``external``, or ``tool``. It
    decides whose first person "I" refers to; a third party's "I" never
    becomes the owner.
    """

    speaker: str = "owner"
    speaker_name: str | None = None
    reference_time: str | None = None
    project_id: str | None = None
    activity_id: str | None = None
    session_id: str | None = None
    known_projects: tuple[tuple[str, str], ...] = ()
    task_imperatives: bool = True


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def kind_family(kind: str) -> str:
    return "directive" if kind in DIRECTIVE_KINDS else kind


def cardinality_for(kind: str, predicate: str) -> str:
    if predicate in SINGLE_VALUED_PREDICATES or predicate.startswith("favorite:"):
        return "one"
    if kind == PropositionKind.RELATION.value and predicate.startswith("has_"):
        return "one"
    return "many"


def slot_key(proposition: Proposition, owner_id: str = "") -> str:
    """Propositions in one slot compete for the same current answer."""

    object_part = proposition.object_key() if proposition.cardinality == "many" else ""
    return "slot_" + stable_hash(
        owner_id,
        proposition.family,
        normalize_key(proposition.subject),
        proposition.predicate,
        object_part,
        proposition.applicability.key(),
    )[:32]


def identity_key(proposition: Proposition, owner_id: str = "") -> str:
    """Two propositions with the same identity say the same thing.

    Modality, polarity, conditions, and exceptions are part of identity, so
    "never X" and "always X" can never merge as the same memory.
    """

    return "id_" + stable_hash(
        owner_id,
        proposition.family,
        normalize_key(proposition.subject),
        proposition.predicate,
        proposition.object_key(),
        proposition.modality,
        proposition.polarity,
        sorted(item.key() for item in proposition.conditions),
        sorted(item.key() for item in proposition.exceptions),
        proposition.applicability.key(),
    )[:32]


def dimension_key(proposition: Proposition, owner_id: str = "") -> str:
    """Scope-independent dimension used to detect narrower overrides."""

    head = proposition.target.head if proposition.target is not None else ""
    if proposition.cardinality == "one":
        head = ""
    return "dim_" + stable_hash(
        owner_id,
        proposition.family,
        normalize_key(proposition.subject),
        proposition.predicate,
        head,
    )[:32]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_MODALITY_LABEL = {
    Modality.MUST.value: "MUST",
    Modality.MUST_NOT.value: "MUST NOT",
    Modality.MAY.value: "MAY",
}
_PROFILE_TEMPLATE = {
    "has_name": ("{s}'s name is {v}", "{s}'s name is no longer {v}", "{s}'s name was {v}"),
    "has_nickname": ("{s}'s nickname is {v}", "{s}'s nickname is no longer {v}", "{s}'s nickname was {v}"),
    "has_surname": ("{s}'s surname is {v}", "{s}'s surname is no longer {v}", "{s}'s surname was {v}"),
    "has_first_name": ("{s}'s first name is {v}", "{s}'s first name is no longer {v}", "{s}'s first name was {v}"),
    "has_full_name": ("{s}'s full name is {v}", "{s}'s full name is no longer {v}", "{s}'s full name was {v}"),
    "has_age": ("{s} is {v} years old", "{s} is not {v} years old", "{s} was {v} years old"),
    "lives_in": ("{s} lives in {v}", "{s} no longer lives in {v}", "{s} used to live in {v} (past)"),
    "is_from": ("{s} is from {v}", "{s} is not from {v}", "{s} is from {v}"),
    "born_in": ("{s} was born in {v}", "{s} was not born in {v}", "{s} was born in {v}"),
    "works_at": ("{s} works at {v}", "{s} no longer works at {v}", "{s} used to work at {v} (past)"),
    "occupation": ("{s} works as {v}", "{s} no longer works as {v}", "{s} used to work as {v} (past)"),
}


ASSISTANT_LABEL = "AIVA"


def set_assistant_label(label: str) -> None:
    """Name used for the assistant in rendered summaries (default ``AIVA``)."""

    global ASSISTANT_LABEL
    ASSISTANT_LABEL = label.strip() or "AIVA"


def _subject_label(subject: str) -> str:
    if subject == "owner":
        return "Owner"
    if subject == "assistant":
        return ASSISTANT_LABEL
    if subject == "we":
        return f"Owner and {ASSISTANT_LABEL}"
    if subject.startswith("speaker:"):
        return subject.split(":", 1)[1] or "External speaker"
    return subject


def render_proposition(proposition: Proposition) -> str:
    """Human-readable line that keeps modality, conditions, and scope."""

    subject = _subject_label(proposition.subject)
    action = proposition.predicate.replace("_", " ")
    target = proposition.target.text if proposition.target is not None else (proposition.value or "")
    negative = proposition.polarity == Polarity.NEGATIVE.value
    kind = proposition.kind
    if kind in DIRECTIVE_KINDS:
        label = _MODALITY_LABEL.get(proposition.modality, proposition.modality.upper())
        line = f"{label} {action} {target}".strip()
    elif kind == PropositionKind.PREFERENCE.value:
        if proposition.predicate.startswith("favorite:"):
            line = f"{subject} favorite {proposition.predicate.split(':', 1)[1]}: {proposition.value}"
        else:
            verb = "does not like" if negative else "prefers"
            line = f"{subject} {verb} {target}".strip()
    elif kind == PropositionKind.PROFILE_ATTRIBUTE.value:
        templates = _PROFILE_TEMPLATE.get(proposition.predicate)
        if templates is None:
            line = f"{subject} {action}: {proposition.value}"
        else:
            template = templates[1] if negative else templates[2] if proposition.tense == "past" else templates[0]
            line = template.format(s=subject, v=proposition.value)
        if proposition.tense == "future" and proposition.applicability.valid_from:
            line += f" (effective from {proposition.applicability.valid_from})"
    elif kind == PropositionKind.PLAN.value:
        line = f"{subject} planned or intended to {action} {target} (not done)".strip()
    elif kind == PropositionKind.CONSIDERATION.value:
        line = f"{subject} considered doing: {action} {target} (not done)".strip()
    elif kind == PropositionKind.ABILITY.value:
        line = f"{subject} reported being unable to {action} {target} (dated statement, not a rule)".strip()
    elif kind == PropositionKind.EVENT.value:
        verb = "did not " + action if negative else action + " (past)"
        line = f"{subject} {verb} {target}".strip()
    elif kind == PropositionKind.STATE.value:
        line = f"{subject} said they felt {proposition.value} (dated statement)"
    elif kind == PropositionKind.DECISION.value:
        line = f"Decision by {subject}: {target}".strip()
    elif kind == PropositionKind.COMMITMENT.value:
        line = f"Commitment by {subject}: {action} {target}".strip()
    elif kind == PropositionKind.RELATION.value:
        role = proposition.predicate.removeprefix("has_").replace("_", " ")
        owner_label = "the owner's" if subject == "Owner" else f"{subject}'s"
        line = f"{proposition.value} is {owner_label} {role}"
    elif kind == PropositionKind.REQUEST.value:
        line = f"{subject} asked AIVA to forget or delete something (request, not an executed erasure)"
    else:
        line = f"{subject} {action} {target}".strip()
    extras: list[str] = []
    for item in proposition.exceptions:
        extras.append(f"{item.type}: {item.text}")
        if item.normalized and item.normalized.get("requires") == "owner_approval":
            extras.append("approval must come from the OS; memory does not grant it")
    for item in proposition.conditions:
        extras.append(f"{item.type}: {item.text}")
    if extras:
        line += " (" + "; ".join(extras) + ")"
    scope = proposition.applicability
    if scope.scope != ApplicabilityScope.PERSONAL.value or scope.durability in ("task", "temporary"):
        line += f" [applies: {scope.key()}; {scope.durability}]"
    if proposition.interpretation != "resolved":
        line += " [interpretation unresolved; original wording preserved]"
    return line


# ---------------------------------------------------------------------------
# Lexical helpers
# ---------------------------------------------------------------------------

_IRREGULAR_PAST = {
    "ate": "eat", "began": "begin", "bit": "bite", "bought": "buy", "broke": "break", "brought": "bring",
    "built": "build", "came": "come", "caught": "catch", "chose": "choose", "cut": "cut", "did": "do",
    "drank": "drink", "drew": "draw", "drove": "drive", "fed": "feed", "felt": "feel", "fled": "flee",
    "flew": "fly", "forgot": "forget", "fought": "fight", "found": "find", "gave": "give", "got": "get",
    "grew": "grow", "had": "have", "held": "hold", "hid": "hide", "hung": "hang", "kept": "keep",
    "knew": "know", "laid": "lay", "led": "lead", "left": "leave", "lent": "lend", "lit": "light",
    "lost": "lose", "made": "make", "meant": "mean", "met": "meet", "overwrote": "overwrite", "paid": "pay",
    "ran": "run", "rang": "ring", "rewrote": "rewrite", "rode": "ride", "rose": "rise", "said": "say",
    "sang": "sing", "sat": "sit", "saw": "see", "sent": "send", "shook": "shake", "slept": "sleep",
    "sold": "sell", "spent": "spend", "spoke": "speak", "stole": "steal", "stood": "stand", "struck": "strike",
    "swam": "swim", "taught": "teach", "thought": "think", "threw": "throw", "told": "tell", "took": "take",
    "tore": "tear", "understood": "understand", "undid": "undo", "was": "be", "went": "go", "were": "be",
    "withdrew": "withdraw", "woke": "wake", "won": "win", "wore": "wear", "wrote": "write",
    "been": "be", "broken": "break", "chosen": "choose", "done": "do", "driven": "drive", "eaten": "eat",
    "forgotten": "forget", "given": "give", "gone": "go", "known": "know", "overwritten": "overwrite",
    "seen": "see", "shown": "show", "spoken": "speak", "taken": "take", "written": "write",
}
_ED_BASE = frozenset(
    {"need", "feed", "seed", "embed", "shred", "exceed", "proceed", "succeed", "bleed", "speed", "breed",
     "heed", "plead", "spread", "shed", "wed", "bed", "weed", "red"}
)
_ING_BASE = frozenset({"bring", "sing", "ring", "sting", "swing", "string", "wing", "spring", "cling", "fling"})
_ING_LEMMA = {
    "using": "use", "writing": "write", "overwriting": "overwrite", "making": "make", "taking": "take",
    "giving": "give", "deleting": "delete", "saving": "save", "changing": "change", "sharing": "share",
    "scheduling": "schedule", "moving": "move", "removing": "remove", "replacing": "replace",
    "creating": "create", "updating": "update", "leaving": "leave", "having": "have", "coming": "come",
    "storing": "store", "including": "include", "closing": "close", "sending": "send", "adding": "add",
    "buying": "buy", "liking": "like", "loving": "love", "hiring": "hire", "renaming": "rename",
    "publishing": "publish", "emailing": "email", "calling": "call", "booking": "book",
}
_ADVERBS = frozenset(
    {"actually", "really", "ever", "just", "even", "still", "also", "please", "kindly", "truly",
     "absolutely", "definitely", "certainly", "simply", "again"}
)
_DETERMINERS = frozenset(
    {"the", "a", "an", "my", "our", "your", "their", "his", "her", "its", "this", "that", "these", "those",
     "any", "all", "some", "every", "each", "of", "to", "for", "with", "in", "on", "at"}
)
_PHRASAL_PARTICLES = frozenset({"up", "down", "off", "on", "out", "over", "away", "back"})
_PHRASAL_VERBS = frozenset(
    {("turn", "off"), ("turn", "on"), ("set", "up"), ("back", "up"), ("clean", "up"), ("sign", "up"),
     ("log", "out"), ("log", "in"), ("throw", "away"), ("give", "up"), ("write", "down"), ("print", "out"),
     ("send", "out"), ("roll", "back"), ("hand", "over"), ("carry", "over")}
)
_TARGET_ALIASES = {
    "originals": ("file", ("original",)),
    "original": ("file", ("original",)),
}
_COREF_PRONOUNS = frozenset({"it", "them", "that", "this", "those", "these"})
_COPULAS = frozenset({"is", "are", "was", "were", "has", "have", "had", "will", "would", "can", "could", "should", "'s"})
_TASK_IMPERATIVE_VERBS = (
    "keep", "preserve", "retain", "maintain", "leave", "use", "include", "exclude", "respect", "follow",
    "match", "limit", "stick to", "reply", "respond", "answer", "sign", "mention", "cite", "format",
)
_RELATION_ROLES = (
    "accountant", "lawyer", "attorney", "doctor", "dentist", "therapist", "manager", "boss", "colleague",
    "coworker", "co-worker", "friend", "best friend", "partner", "wife", "husband", "spouse", "sister",
    "brother", "mother", "mom", "father", "dad", "son", "daughter", "client", "landlord", "designer",
    "editor", "assistant", "coach", "teacher", "mentor", "agent", "producer", "director", "neighbor",
    "neighbour", "cousin", "aunt", "uncle", "grandmother", "grandfather", "fiance", "fiancee",
)
_FEELINGS = (
    "stressed", "tired", "exhausted", "happy", "sad", "anxious", "excited", "overwhelmed", "frustrated",
    "worried", "calm", "sick", "ill", "angry", "upset", "nervous", "bored", "relieved", "burned out",
    "burnt out", "lonely", "motivated",
)
_PAST_EVENT_VERBS = frozenset(
    {"bought", "purchased", "sold", "moved", "started", "finished", "completed", "cancelled", "canceled",
     "visited", "hired", "fired", "signed", "shipped", "released", "launched", "published", "sent",
     "received", "delivered", "rendered", "installed", "deleted", "exported", "booked", "paid"}
)


def _lemma(token: str) -> str:
    token = token.strip("'\".,;:!?")
    if token in _IRREGULAR_PAST:
        return _IRREGULAR_PAST[token]
    if token in _ING_LEMMA:
        return _ING_LEMMA[token]
    if token.endswith("ing") and len(token) > 5 and token not in _ING_BASE:
        stem = token[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in "ls":
            stem = stem[:-1]
        return stem
    if token.endswith("ied") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ed") and len(token) > 4 and token not in _ED_BASE:
        stem = token[:-2]
        if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in "ls":
            stem = stem[:-1]
        return stem
    return token


def _is_past_form(token: str) -> bool:
    token = token.strip("'\".,;:!?")
    if token in _IRREGULAR_PAST:
        return token not in {"cut", "hit", "let", "put", "set", "shut", "read", "fed", "bit", "lit"} or False
    return token.endswith("ed") and len(token) > 3 and token not in _ED_BASE


def _is_base_verb(token: str) -> bool:
    token = token.strip("'\".,;:!?")
    if not token or not token.replace("-", "").isalpha():
        return False
    if token in _IRREGULAR_PAST and token not in {"cut", "hit", "let", "put", "set", "shut", "read", "spread"}:
        return False
    if token.endswith("ed") and token not in _ED_BASE and len(token) > 3:
        return False
    if token.endswith("ing") and token not in _ING_BASE and len(token) > 4:
        return False
    if token in _DETERMINERS or token in {"i", "you", "we", "he", "she", "they", "it"}:
        return False
    return True


def _singularize(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("sses", "xes", "ches", "shes", "zes"):
        if token.endswith(suffix) and len(token) > len(suffix) + 1:
            return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")) and len(token) > 3:
        return token[:-1]
    return token


_PREPOSITIONS = frozenset(
    {"before", "after", "in", "on", "at", "for", "to", "from", "with", "without", "about", "during", "of", "into",
     "onto", "over", "under", "between", "via", "through", "within"}
)
_OBJECT_PRONOUNS = frozenset({"me", "us", "you", "him", "her"})
_TR_AZ_POSTPOSITIONS = frozenset({"üzerine", "üstüne", "için", "ile", "hakkında", "altına", "üçün", "haqqında", "ilə"})
_TR_AZ_NOUN_SUFFIX = re.compile(r"(?:larının|lerinin|ların|lerin|ları|leri|lar|ler|nın|nin|nun|nün|ın|in|un|ün|nı|ni|nu|nü|ı|i|u|ü)$")


def _tr_az_stem(token: str) -> str:
    stem = _TR_AZ_NOUN_SUFFIX.sub("", token)
    return stem if len(stem) >= 3 else token


def _target_from_text(text: str, previous: Target | None = None, *, language: str = "en") -> Target | None:
    cleaned = " ".join(text.split()).strip(" ,.;:!?\"'")
    if not cleaned:
        return None
    tokens = [token.strip(",.;:!?\"'") for token in cleaned.split()]
    tokens = [token for token in tokens if token]
    if language in ("tr", "az"):
        content = [token for token in tokens if token not in _TR_AZ_POSTPOSITIONS]
        if not content:
            return Target(text=cleaned, head=tokens[-1], qualifiers=())
        return Target(
            text=cleaned,
            head=_tr_az_stem(content[-1]),
            qualifiers=tuple(dict.fromkeys(_tr_az_stem(token) for token in content[:-1])),
        )
    while tokens and tokens[0] in _PREPOSITIONS:
        tokens = tokens[1:]
    if not tokens:
        return Target(text=cleaned, head=cleaned, qualifiers=())
    phrase_qualifier: str | None = None
    for index, token in enumerate(tokens[1:], start=1):
        if token in _PREPOSITIONS:
            remainder = [item for item in tokens[index + 1 :] if item not in _DETERMINERS or item in _PREPOSITIONS]
            phrase_qualifier = " ".join([token, *[item for item in remainder if item not in _DETERMINERS]]).strip()
            tokens = tokens[:index]
            break
    content = [token for token in tokens if token not in _DETERMINERS and token not in _OBJECT_PRONOUNS]
    if len(content) == 1 and content[0] in _COREF_PRONOUNS and phrase_qualifier is None:
        if previous is not None:
            return Target(text=cleaned, head=previous.head, qualifiers=previous.qualifiers, coref=previous.text)
        return Target(text=cleaned, head=content[0], qualifiers=(), coref=None)
    extra = (phrase_qualifier,) if phrase_qualifier else ()
    if not content:
        return Target(text=cleaned, head=_singularize(tokens[-1]), qualifiers=extra)
    if len(content) == 1 and content[0] in _TARGET_ALIASES:
        head, qualifiers = _TARGET_ALIASES[content[0]]
        return Target(text=cleaned, head=head, qualifiers=tuple(qualifiers) + extra)
    head = _singularize(content[-1])
    qualifiers = tuple(dict.fromkeys(_singularize(token) for token in content[:-1])) + extra
    return Target(text=cleaned, head=head, qualifiers=qualifiers)


def _split_action(action: str) -> tuple[str, str]:
    """Split an action phrase into (predicate lemma, remainder)."""

    tokens = action.split()
    index = 0
    while index < len(tokens) and tokens[index] in _ADVERBS:
        index += 1
    if index >= len(tokens):
        return "", ""
    verb = _lemma(tokens[index])
    rest_start = index + 1
    if rest_start < len(tokens) and (verb, tokens[rest_start]) in _PHRASAL_VERBS:
        verb = f"{verb}_{tokens[rest_start]}"
        rest_start += 1
    return verb, " ".join(tokens[rest_start:])


# ---------------------------------------------------------------------------
# Clause segmentation
# ---------------------------------------------------------------------------

_SENTENCE_BOUNDARY = re.compile(r"[.!?;]+(?=\s|$)|\n")
_COORD_SPLIT = re.compile(
    r"(?:\s*,\s*|\s+)(?:and|but|or|so|then|ve|ama|fakat|amma|və|lakin|ancaq)\s+"
    r"(?=(?:i|i'm|i'd|i've|i'll|my|we|we're|we've|we'll|our|you|please|never|always|don't|do not|dont|"
    r"didn't|did not|also|ben|benim|biz|mən|mənim|lütfen|asla|heç|həmişə|her)\b)"
)
_COMMA_SUBJECT_SPLIT = re.compile(r"\s*,\s*(?=(?:i|i'm|my|we|we're|our)\s)")
_REVISION_PREFIX = re.compile(
    r"^(?:(?:no|nope|actually|correction|sorry|wait|scratch\s+that|i\s+mean|update|oops|"
    r"i(?:'ve|\s+have)?\s+changed\s+my\s+mind|change\s+of\s+plans?)[,:!\s-]+)+"
)
_FILLER_PREFIX = re.compile(
    r"^(?:(?:oh|well|ok|okay|so|also|and|but|yeah|yes|hey|btw|by\s+the\s+way|anyway|hmm|honestly|frankly|basically|"
    r"to\s+be\s+honest|just\s+so\s+you\s+know|fyi|for\s+the\s+record|as\s+a\s+matter\s+of\s+fact)[,:\s]+)+"
)
_SUBJECT_PREFIX = re.compile(r"^(?P<subj>i|we|my|our)(?:\b|')")

_LEADING_APPLICABILITY = re.compile(
    r"^(?P<phrase>(?:from\s+now\s+on|going\s+forward|in\s+general|generally|for\s+now|for\s+the\s+time\s+being|"
    r"this\s+time|for\s+today|today\s+only|temporarily|for\s+the\s+moment|"
    r"(?:for|in|on|within)\s+(?:this|the\s+current)\s+(?:project|repo|repository)|"
    r"(?:for|in|on)\s+(?:the\s+)?project\s+[^\s,]+|"
    r"(?:for|in)\s+(?:this|the\s+current)\s+(?:task|job|edit|render|draft|document|file|scene)|"
    r"(?:for|in)\s+this\s+(?:session|conversation|chat)|"
    r"for\s+the\s+next\s+(?:\d+|one|two|three|four|five|six|seven|a\s+few)\s+(?:minutes?|hours?|days?|weeks?|months?))"
    r")\s*,?\s+"
)
_TRAILING_APPLICABILITY = re.compile(
    r"\s*,?\s+(?P<phrase>from\s+now\s+on|going\s+forward|in\s+general|for\s+now|for\s+the\s+time\s+being|"
    r"this\s+time|for\s+today|today\s+only|temporarily|for\s+the\s+moment|"
    r"(?:for|in|on|within)\s+(?:this|the\s+current)\s+(?:project|repo|repository)|"
    r"(?:for|in|on)\s+(?:the\s+)?project\s+[^\s,]+|"
    r"(?:for|in)\s+(?:this|the\s+current)\s+(?:task|job|edit|render|draft|document|file|scene)|"
    r"(?:for|in)\s+this\s+(?:session|conversation|chat)|"
    r"for\s+the\s+next\s+(?:\d+|one|two|three|four|five|six|seven|a\s+few)\s+(?:minutes?|hours?|days?|weeks?|months?))$"
)
_MONTH_NAMES = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_WEEKDAY_NAMES = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
# End-date phrases an "until" can take. Month-name dates without a year mean
# the next such date on or after the reference time.
_END_DATE = (
    r"(?:\d{4}-\d{2}-\d{2}|tomorrow|today|tonight|next\s+(?:week|month)|"
    r"the\s+end\s+of\s+(?:the\s+|this\s+)?(?:day|week|month)|"
    r"(?:next\s+|this\s+)?" + _WEEKDAY_NAMES + r"|"
    + _MONTH_NAMES + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTH_NAMES + r"\.?(?:,?\s+\d{4})?)"
)
_LEADING_TEMPORAL = re.compile(
    r"^(?P<phrase>(?:starting|beginning|from|as\s+of|effective)\s+(?:on\s+)?"
    r"(?:\d{4}-\d{2}-\d{2}|next\s+(?:week|month|year)|tomorrow|today)|"
    r"(?:until|till)\s+" + _END_DATE + r"|"
    r"for\s+(?:this|the\s+rest\s+of\s+(?:the|this))\s+(?:day|week|weekend|month))\s*,?\s+"
)
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "a few": 3}


@dataclass
class _Clause:
    view: MappedText
    start: int
    end: int
    inherited_subject: str | None = None
    revision: bool = False
    applicability_phrases: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.view.text[self.start : self.end]

    def span(self, start: int | None = None, end: int | None = None) -> Span:
        absolute_start = self.start if start is None else self.start + start
        absolute_end = self.end if end is None else self.start + end
        return self.view.span(absolute_start, absolute_end)


def _strip_range(text: str, start: int, end: int, chars: str = " ,.;:!?\"'") -> tuple[int, int]:
    while start < end and (text[start] in chars or text[start].isspace()):
        start += 1
    while end > start and (text[end - 1] in chars or text[end - 1].isspace()):
        end -= 1
    return start, end


def _segment(view: MappedText) -> list[_Clause]:
    text = view.text
    clauses: list[_Clause] = []
    sentence_start = 0
    boundaries = [(match.start(), match.end()) for match in _SENTENCE_BOUNDARY.finditer(text)]
    boundaries.append((len(text), len(text)))
    for boundary_start, boundary_end in boundaries:
        start, end = _strip_range(text, sentence_start, boundary_start)
        sentence_start = boundary_end
        if start >= end:
            continue
        revision = False
        prefix = _REVISION_PREFIX.match(text, start, end)
        if prefix and prefix.end() < end:
            revision = True
            start = prefix.end()
        filler = _FILLER_PREFIX.match(text, start, end)
        if filler and filler.end() < end:
            start = filler.end()
        sentence_phrases: list[str] = []
        while True:
            leading = _LEADING_APPLICABILITY.match(text, start, end) or _LEADING_TEMPORAL.match(text, start, end)
            if not leading or leading.end() >= end:
                break
            sentence_phrases.append(leading.group("phrase"))
            start = leading.end()
        pieces: list[tuple[int, int]] = []
        cursor = start
        splitters = sorted(
            [match for match in _COORD_SPLIT.finditer(text, start, end)]
            + [match for match in _COMMA_SUBJECT_SPLIT.finditer(text, start, end)],
            key=lambda item: item.start(),
        )
        for match in splitters:
            if match.start() <= cursor:
                continue
            pieces.append((cursor, match.start()))
            cursor = match.end()
        pieces.append((cursor, end))
        subject: str | None = None
        for piece_start, piece_end in pieces:
            piece_start, piece_end = _strip_range(text, piece_start, piece_end)
            if piece_start >= piece_end:
                continue
            filler = _FILLER_PREFIX.match(text, piece_start, piece_end)
            if filler and filler.end() < piece_end:
                piece_start = filler.end()
            clause = _Clause(
                view,
                piece_start,
                piece_end,
                inherited_subject=subject,
                revision=revision,
                applicability_phrases=list(sentence_phrases),
            )
            own_subject = _SUBJECT_PREFIX.match(clause.text)
            if own_subject:
                subject = {"i": "i", "my": "i", "we": "we", "our": "we"}[own_subject.group("subj")]
            clauses.append(clause)
    return clauses


def _peel_applicability(clause: _Clause) -> None:
    changed = True
    while changed:
        changed = False
        leading = _LEADING_APPLICABILITY.match(clause.text)
        if leading and clause.start + leading.end() < clause.end:
            clause.applicability_phrases.append(leading.group("phrase"))
            clause.start += leading.end()
            changed = True
        trailing = _TRAILING_APPLICABILITY.search(clause.text)
        if trailing and trailing.start() > 0:
            clause.applicability_phrases.append(trailing.group("phrase"))
            clause.end = clause.start + trailing.start()
            changed = True
    start, end = _strip_range(clause.view.text, clause.start, clause.end)
    clause.start, clause.end = start, end


# ---------------------------------------------------------------------------
# Value cleanup
# ---------------------------------------------------------------------------

_VALUE_CUTS = re.compile(
    r"\s+(?:because|since|although|though|while|whereas|which|who|so\s+that|and\s+then|but|except|unless)\b"
)
_TRAILING_TEMPORAL = re.compile(
    r"\s+(?:(?:last|next|this)\s+(?:week|month|year|weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"yesterday|today|tomorrow|now|currently|anymore|any\s+more|these\s+days|recently|lately|nowadays|"
    r"\d+\s+(?:day|week|month|year)s?\s+ago|"
    r"(?:since|from|until|till|by|starting|as\s+of|in|on)\s+\d{4}(?:-\d{2}(?:-\d{2})?)?(?:\s+(?:to|until|through)\s+\d{4}(?:-\d{2}(?:-\d{2})?)?)?|"
    r"(?:starting|from|as\s+of)\s+(?:next|this)\s+(?:week|month|year)|"
    r"in\s+\d+\s+(?:day|week|month|year)s?)$"
)


def _clean_value(clause: _Clause, start: int, end: int) -> tuple[int, int] | None:
    text = clause.text
    cut = _VALUE_CUTS.search(text, start, end)
    if cut:
        end = cut.start()
    while True:
        trailing = _TRAILING_TEMPORAL.search(text, start, end)
        if not trailing or trailing.start() <= start:
            break
        end = trailing.start()
    start, end = _strip_range(text, start, end, " ,.;:!?\"'()[]{}")
    if start >= end:
        return None
    return start, end


# ---------------------------------------------------------------------------
# Qualifiers
# ---------------------------------------------------------------------------

_QUALIFIER_MARKER = re.compile(
    r"\s*,?\s+(?P<marker>unless\s+and\s+until|unless|except\s+(?:for|when|if|where)|except|other\s+than|"
    r"only\s+if|only\s+when|if\s+and\s+only\s+if|if|when|whenever|until|till|as\s+long\s+as|"
    r"provided\s+(?:that\s+)?|without)\s+"
)
_APPROVAL = re.compile(
    r"^(?:i|the\s+owner|you\s+ask\s+me\s+and\s+i|i've|i\s+have)\s+(?P<explicit>explicitly\s+|first\s+|personally\s+)?"
    r"(?:approve[sd]?|confirm(?:ed|s)?|say\s+so|said\s+so|agree[sd]?|give\s+(?:you\s+)?(?:permission|approval)|"
    r"ok\s+it|okay\s+it|sign\s+off)(?:\s+(?:on\s+)?(?P<object>.+))?$"
)
_ASK_FIRST = re.compile(r"^(?:asking|checking\s+with|confirming\s+with|consulting)\s+(?:me|the\s+owner)(?:\s+first)?$")
_ISO_DATE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})(?:[t ]\d{2}:\d{2}(?::\d{2})?(?:z|[+-]\d{2}:?\d{2})?)?$")
_UNTIL_RELATIVE = re.compile(r"^(?P<phrase>tomorrow|today|tonight|next\s+week|next\s+month|the\s+end\s+of\s+(?:the\s+)?(?:day|week|month))$")


def _reference(context: ParseContext) -> datetime:
    from .temporal import parse_datetime

    return parse_datetime(context.reference_time)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _relative_until(phrase: str, reference: datetime) -> datetime | None:
    start_of_day = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    phrase = " ".join(phrase.split())
    if phrase in ("today", "tonight", "the end of the day", "the end of day"):
        return start_of_day + timedelta(days=1)
    if phrase == "tomorrow":
        return start_of_day + timedelta(days=2)
    if phrase in ("next week", "the end of the week", "the end of week"):
        return start_of_day + timedelta(days=7 - start_of_day.weekday())
    if phrase in ("next month", "the end of the month", "the end of month"):
        if start_of_day.month == 12:
            return start_of_day.replace(year=start_of_day.year + 1, month=1, day=1)
        return start_of_day.replace(month=start_of_day.month + 1, day=1)
    return None


_MONTH_NUMBER = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_WEEKDAY_NUMBER = {name: index for index, name in enumerate(("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"))}
_MONTH_DAY = re.compile(
    r"^(?:(?P<month1>" + _MONTH_NAMES + r")\.?\s+(?P<day1>\d{1,2})(?:st|nd|rd|th)?|"
    r"(?P<day2>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month2>" + _MONTH_NAMES + r")\.?)(?:,?\s+(?P<year>\d{4}))?$"
)


def _until_end(body: str, reference: datetime) -> datetime | None:
    """Exclusive end of an "until <date>" phrase: the start of the day after
    the named day. Returns None when the phrase names no date."""

    body = " ".join(body.split()).strip(" ,.;:!?")
    iso = _ISO_DATE.match(body)
    if iso:
        from .temporal import parse_datetime

        return parse_datetime(iso.group("date")) + timedelta(days=1)
    relative = _UNTIL_RELATIVE.match(body)
    if relative:
        return _relative_until(relative.group("phrase"), reference)
    start_of_day = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    weekday = re.match(r"^(?P<next>next\s+|this\s+)?(?P<day>" + _WEEKDAY_NAMES + r")$", body)
    if weekday:
        ahead = (_WEEKDAY_NUMBER[weekday.group("day")] - start_of_day.weekday()) % 7
        if weekday.group("next") and weekday.group("next").startswith("next") and ahead == 0:
            ahead = 7
        return start_of_day + timedelta(days=ahead + 1)
    dated = _MONTH_DAY.match(body)
    if dated:
        month = _MONTH_NUMBER[(dated.group("month1") or dated.group("month2"))[:3]]
        day = int(dated.group("day1") or dated.group("day2"))
        year = int(dated.group("year")) if dated.group("year") else start_of_day.year
        try:
            named = start_of_day.replace(year=year, month=month, day=day)
            if not dated.group("year") and named < start_of_day:
                named = named.replace(year=year + 1)
        except ValueError:
            return None
        return named + timedelta(days=1)
    return None


def _normalize_qualifier(marker: str, text: str, context: ParseContext) -> tuple[str, dict[str, Any] | None, bool]:
    marker = " ".join(marker.split())
    kind = {
        "unless and until": "unless",
        "unless": "unless",
        "except": "except",
        "except for": "except",
        "except when": "except",
        "except if": "except",
        "except where": "except",
        "other than": "except",
        "only if": "only_if",
        "only when": "only_if",
        "if and only if": "only_if",
        "if": "if",
        "when": "when",
        "whenever": "when",
        "until": "until",
        "till": "until",
        "as long as": "only_if",
        "provided": "only_if",
        "provided that": "only_if",
        "without": "unless",
    }.get(marker, marker.replace(" ", "_"))
    body = " ".join(text.split()).strip(" ,.;:!?")
    if marker == "without":
        if _ASK_FIRST.match(body) or _APPROVAL.match(body):
            return kind, {"requires": "owner_approval", "explicit": True, "object": None}, True
        return kind, None, False
    approval = _APPROVAL.match(body)
    if approval and kind in ("unless", "only_if", "if", "when"):
        return kind, {
            "requires": "owner_approval",
            "explicit": bool(approval.group("explicit")),
            "object": (approval.group("object") or None),
        }, True
    if kind == "until":
        end = _until_end(body, _reference(context))
        if end is not None:
            return kind, {"valid_to": _iso(end)}, True
        return kind, None, False
    if kind == "except" and marker in ("except", "except for", "other than"):
        return kind, {"excluded_target": body}, True
    return kind, None, False


def _split_qualifiers(
    clause: _Clause, start: int, end: int, context: ParseContext
) -> tuple[tuple[int, int], list[Qualifier], list[Qualifier]]:
    text = clause.text
    markers = list(_QUALIFIER_MARKER.finditer(text, start, end))
    if not markers:
        return (start, end), [], []
    core_end = markers[0].start()
    conditions: list[Qualifier] = []
    exceptions: list[Qualifier] = []
    for index, marker in enumerate(markers):
        body_start = marker.end()
        body_end = markers[index + 1].start() if index + 1 < len(markers) else end
        body_start, body_end = _strip_range(text, body_start, body_end)
        if body_start >= body_end:
            continue
        kind, normalized, resolved = _normalize_qualifier(marker.group("marker"), text[body_start:body_end], context)
        span = clause.span(body_start, body_end)
        qualifier = Qualifier(type=kind, text=span.text, span=span, normalized=normalized, resolved=resolved)
        if kind in ("unless", "except"):
            exceptions.append(qualifier)
        else:
            conditions.append(qualifier)
    return (start, core_end), conditions, exceptions


# ---------------------------------------------------------------------------
# Applicability
# ---------------------------------------------------------------------------


def _applicability(
    clause: _Clause, context: ParseContext, *, default_durability: str
) -> Applicability:
    durability = default_durability
    scope = ApplicabilityScope.PERSONAL.value
    project_ids: tuple[str, ...] = ()
    project_names: tuple[str, ...] = ()
    activity_id = None
    session_id = None
    explicit = False
    valid_from = None
    valid_to = None
    resolved = True
    reference = _reference(context)
    for phrase in clause.applicability_phrases:
        phrase = " ".join(phrase.split())
        if re.match(r"(?:starting|beginning|from|as\s+of|effective)\s+(?!now\s+on)", phrase):
            valid_from = _start_of(phrase, reference)
            continue
        explicit = True
        if re.match(r"(?:until|till)\s+", phrase):
            durability = "temporary"
            end = _until_end(re.sub(r"^(?:until|till)\s+", "", phrase), reference)
            if end is not None:
                valid_to = _iso(end)
            else:
                resolved = False
            continue
        rest_of = re.match(r"for\s+(?:this|the\s+rest\s+of\s+(?:the|this))\s+(?P<unit>day|week|weekend|month)$", phrase)
        if rest_of:
            durability = "temporary"
            unit = {"weekend": "week"}.get(rest_of.group("unit"), rest_of.group("unit"))
            end = _relative_until(f"the end of the {unit}", reference)
            valid_to = _iso(end) if end is not None else None
            continue
        if phrase in ("from now on", "going forward", "in general", "generally"):
            durability = "standing"
            scope = ApplicabilityScope.PERSONAL.value
        elif re.match(r"(?:for|in|on|within)\s+(?:this|the current)\s+(?:project|repo|repository)$", phrase):
            scope = ApplicabilityScope.PROJECT.value
            if context.project_id:
                project_ids = (context.project_id,)
            else:
                resolved = False
        elif re.match(r"(?:for|in|on)\s+(?:the\s+)?project\s+", phrase):
            name = re.sub(r"^(?:for|in|on)\s+(?:the\s+)?project\s+", "", phrase)
            scope = ApplicabilityScope.PROJECT.value
            known = dict(context.known_projects)
            if normalize_key(name) in known:
                project_ids = (known[normalize_key(name)],)
            else:
                original = clause.view.original
                located = re.search(re.escape(name), original, re.IGNORECASE)
                project_names = (original[located.start() : located.end()] if located else name,)
        elif re.match(r"(?:for|in)\s+(?:this|the current)\s+(?:task|job|edit|render|draft|document|file|scene)$", phrase):
            durability = "task"
            if context.activity_id:
                scope = ApplicabilityScope.ACTIVITY.value
                activity_id = context.activity_id
            elif context.session_id:
                scope = ApplicabilityScope.SESSION.value
                session_id = context.session_id
            else:
                resolved = False
        elif re.match(r"(?:for|in)\s+this\s+(?:session|conversation|chat)$", phrase):
            durability = "temporary"
            scope = ApplicabilityScope.SESSION.value
            session_id = context.session_id
            resolved = context.session_id is not None
        elif phrase.startswith("for the next"):
            match = re.match(r"for the next\s+(?P<count>\d+|one|two|three|four|five|six|seven|a few)\s+(?P<unit>\w+)", phrase)
            durability = "temporary"
            if match:
                count_text = match.group("count")
                count = int(count_text) if count_text.isdigit() else _NUMBER_WORDS.get(count_text, 1)
                unit = match.group("unit").rstrip("s")
                delta = {
                    "minute": timedelta(minutes=count),
                    "hour": timedelta(hours=count),
                    "day": timedelta(days=count),
                    "week": timedelta(weeks=count),
                    "month": timedelta(days=30 * count),
                }.get(unit)
                if delta is not None:
                    valid_to = _iso(reference + delta)
        else:
            durability = "temporary"
            if phrase in ("for today", "today only"):
                valid_to = _iso(_relative_until("today", reference) or reference)
            elif context.session_id:
                scope = ApplicabilityScope.SESSION.value
                session_id = context.session_id
            elif context.activity_id:
                scope = ApplicabilityScope.ACTIVITY.value
                activity_id = context.activity_id
            else:
                valid_to = _iso(_relative_until("today", reference) or reference)
    if durability == "task" and not explicit:
        if context.activity_id:
            scope = ApplicabilityScope.ACTIVITY.value
            activity_id = context.activity_id
        elif context.session_id:
            scope = ApplicabilityScope.SESSION.value
            session_id = context.session_id
        elif context.project_id:
            scope = ApplicabilityScope.PROJECT.value
            project_ids = (context.project_id,)
        else:
            resolved = False
    return Applicability(
        scope=scope,
        project_ids=project_ids,
        project_names=project_names,
        activity_id=activity_id,
        session_id=session_id,
        durability=durability,
        explicit=explicit,
        valid_from=valid_from,
        valid_to=valid_to,
        resolved=resolved,
    )


def _start_of(phrase: str, reference: datetime) -> str | None:
    body = re.sub(r"^(?:starting|beginning|from|as\s+of|effective)\s+(?:on\s+)?", "", phrase).strip()
    day = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    date = _ISO_DATE.match(body)
    if date:
        from .temporal import parse_datetime

        return _iso(parse_datetime(date.group("date")))
    if body == "today":
        return _iso(day)
    if body == "tomorrow":
        return _iso(day + timedelta(days=1))
    if body == "next week":
        return _iso(day + timedelta(days=7 - day.weekday()))
    if body == "next month":
        if day.month == 12:
            return _iso(day.replace(year=day.year + 1, month=1, day=1))
        return _iso(day.replace(month=day.month + 1, day=1))
    if body == "next year":
        return _iso(day.replace(year=day.year + 1, month=1, day=1))
    return None


# ---------------------------------------------------------------------------
# Matchers
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, text: str, context: ParseContext):
        self.original = text
        self.context = context
        self.view = MappedText.normalized(text, keep_newlines=True).casefolded()
        self.previous_target: Target | None = None
        self.output: list[Proposition] = []

    # subject -------------------------------------------------------------
    def _subject(self, token: str | None, clause: _Clause) -> str | None:
        token = (token or "").strip()
        if not token:
            token = clause.inherited_subject or ""
        if token in ("i", "i'm", "i'd", "i've", "i'll", "my", "me", "ben", "benim", "mən", "mənim"):
            return self._first_person()
        if token in ("we", "we're", "we've", "we'll", "our", "biz"):
            if self.context.speaker in ("owner", "assistant"):
                return "we"
            return self._first_person()
        return None

    def _first_person(self) -> str:
        speaker = self.context.speaker
        if speaker == "owner":
            return "owner"
        if speaker == "assistant":
            return "assistant"
        return f"speaker:{self.context.speaker_name or speaker}"

    # proposition factory ---------------------------------------------------
    def _emit(
        self,
        clause: _Clause,
        *,
        kind: str,
        subject: str,
        predicate: str,
        modality: str = Modality.ASSERTED.value,
        polarity: str = Polarity.POSITIVE.value,
        target_range: tuple[int, int] | None = None,
        value_range: tuple[int, int] | None = None,
        conditions: list[Qualifier] | None = None,
        exceptions: list[Qualifier] | None = None,
        durability: str = "durable",
        tense: str = "present",
        confidence: float = 0.8,
        language: str = "en",
        revision: bool = False,
        notes: tuple[str, ...] = (),
        cardinality: str | None = None,
        target_override: Target | None = None,
        value_override: str | None = None,
    ) -> Proposition | None:
        value = value_override
        value_span = None
        if value_range is not None:
            cleaned = _clean_value(clause, *value_range)
            if cleaned is None:
                return None
            value_span = clause.span(*cleaned)
            value = value_span.text
        target = target_override
        if target_range is not None and target is None:
            cleaned = _clean_value(clause, *target_range) if target_range[0] < target_range[1] else None
            if cleaned is not None:
                target_text = clause.text[cleaned[0] : cleaned[1]]
                target = _target_from_text(target_text, self.previous_target)
                value_span = clause.span(*cleaned)
                if target is not None:
                    target = Target(
                        text=value_span.text if target.coref is None else target.text,
                        head=target.head,
                        qualifiers=target.qualifiers,
                        coref=target.coref,
                    )
        if target is not None and target.coref is None and target.head not in _COREF_PRONOUNS:
            self.previous_target = target
        extra_notes = list(notes)
        if target is not None and target.coref is not None:
            extra_notes.append(f"coreference:{target.text}->{target.coref}")
        conditions = list(conditions or [])
        exceptions = list(exceptions or [])
        applicability = _applicability(clause, self.context, default_durability=durability)
        valid_to = applicability.valid_to
        for qualifier in conditions:
            if qualifier.type == "until" and qualifier.resolved and qualifier.normalized:
                valid_to = qualifier.normalized.get("valid_to") or valid_to
        if valid_to != applicability.valid_to:
            durability_after = "temporary" if applicability.durability in ("standing", "durable") else applicability.durability
            applicability = replace(applicability, valid_to=valid_to, durability=durability_after)
        unresolved = any(not item.resolved for item in [*conditions, *exceptions]) or not applicability.resolved
        span = clause.span()
        proposition = Proposition(
            kind=kind,
            subject=subject,
            predicate=predicate,
            modality=modality,
            polarity=polarity,
            target=target,
            value=value,
            conditions=tuple(conditions),
            exceptions=tuple(exceptions),
            applicability=applicability,
            cardinality=cardinality or cardinality_for(kind, predicate),
            interpretation="unresolved" if unresolved else "resolved",
            revision=revision or clause.revision or "from now on" in clause.applicability_phrases,
            tense=tense,
            statement=span.text,
            span=span,
            value_span=value_span,
            confidence=confidence,
            language=language,
            notes=tuple(extra_notes),
        )
        self.output.append(proposition)
        return proposition

    # entry point -----------------------------------------------------------
    def parse(self) -> list[Proposition]:
        for clause in _segment(self.view):
            _peel_applicability(clause)
            if clause.start >= clause.end:
                continue
            for matcher in (
                self._request,
                self._profile_en,
                self._profile_tr_az,
                self._directive_tr_az,
                self._preference,
                self._inability,
                self._consideration,
                self._plan,
                self._decision,
                self._future_residence,
                self._commitment,
                self._negated_event,
                self._directive,
                self._restriction,
                self._relation,
                self._meeting,
                self._state,
                self._past_event,
                self._imperative,
            ):
                if matcher(clause):
                    break
        return self.output

    # individual forms -----------------------------------------------------
    _REQUEST = re.compile(
        r"^(?:you\s+can\s+|you\s+may\s+|please\s+|go\s+ahead\s+and\s+|now\s+)*(?:forget|delete|erase|remove|wipe)\s+"
        r"(?:that|this|it|everything|all\s+of\s+(?:that|it|this)|the\s+stored\s+(?:details|data|copy|copies|information)|"
        r"what\s+i\s+(?:said|told\s+you))\b"
    )

    def _request(self, clause: _Clause) -> bool:
        if not self._REQUEST.match(clause.text):
            return False
        subject = self._first_person() if self.context.speaker != "owner" else "owner"
        self._emit(
            clause,
            kind=PropositionKind.REQUEST.value,
            subject=subject,
            predicate="erase_request",
            durability="dated",
            confidence=0.85,
            notes=("no_automatic_action",),
        )
        return True

    _PROFILE_PATTERNS: tuple[tuple[re.Pattern[str], str, str, float, bool, str], ...] = (
        (re.compile(r"^(?:my\s+name\s+is|my\s+name's|i\s+am\s+called|i'm\s+called|(?:please\s+)?call\s+me|you\s+can\s+call\s+me)\s+(?P<value>.+)$"), "has_name", "present", 0.94, False, "positive"),
        (re.compile(r"^my\s+nick\s*name\s+is\s+(?P<value>.+)$"), "has_nickname", "present", 0.92, False, "positive"),
        (re.compile(r"^my\s+(?:last\s+name|surname|family\s+name)\s+is\s+(?P<value>.+)$"), "has_surname", "present", 0.92, False, "positive"),
        (re.compile(r"^my\s+(?:first\s+name|given\s+name)\s+is\s+(?P<value>.+)$"), "has_first_name", "present", 0.92, False, "positive"),
        (re.compile(r"^my\s+full\s+name\s+is\s+(?P<value>.+)$"), "has_full_name", "present", 0.92, False, "positive"),
        (re.compile(r"^(?:i\s+am|i'm)\s+(?P<value>\d{1,3})(?:\s+years?\s+old|\s+y/?o)?$"), "has_age", "present", 0.94, False, "positive"),
        (re.compile(r"^(?P<subj>i|we)\s+(?:currently\s+|now\s+|still\s+)?(?:live|reside|am\s+living|are\s+living)\s+in\s+(?P<value>.+)$"), "lives_in", "present", 0.94, False, "positive"),
        (re.compile(r"^(?P<subj>i'm|we're)\s+(?:currently\s+|now\s+)?living\s+in\s+(?P<value>.+)$"), "lives_in", "present", 0.94, False, "positive"),
        (re.compile(r"^(?:(?P<subj>i|we)\s+am|(?P<subj2>i'm|we're)|we\s+are)\s+(?:currently\s+|now\s+)?(?:based|located)\s+in\s+(?P<value>.+)$"), "lives_in", "present", 0.9, False, "positive"),
        (re.compile(r"^(?P<subj>i|we)\s+(?:have\s+|just\s+|recently\s+|finally\s+)*(?:moved|relocated)\s+to\s+(?P<value>.+)$"), "lives_in", "present", 0.94, True, "positive"),
        (re.compile(r"^(?P<subj>i|we)\s+(?:no\s+longer|don't|do\s+not)\s+live\s+in\s+(?P<value>.+?)(?:\s+any\s*more)?$"), "lives_in", "present", 0.9, True, "negative"),
        (re.compile(r"^(?P<subj>i|we)\s+(?:used\s+to\s+live|lived)\s+in\s+(?P<value>.+)$"), "lives_in", "past", 0.9, False, "positive"),
        (re.compile(r"^(?:i\s+am|i'm|we\s+are|we're)\s+(?:originally\s+)?from\s+(?P<value>.+)$"), "is_from", "present", 0.94, False, "positive"),
        (re.compile(r"^(?P<subj>i|we)\s+(?:originally\s+)?come\s+from\s+(?P<value>.+)$"), "is_from", "present", 0.9, False, "positive"),
        (re.compile(r"^(?:i\s+was|i've\s+been)\s+born\s+in\s+(?P<value>.+)$"), "born_in", "past", 0.94, False, "positive"),
        (re.compile(r"^(?P<subj>i|we)\s+(?:currently\s+|now\s+)?work\s+(?:at|for)\s+(?P<value>.+)$"), "works_at", "present", 0.94, False, "positive"),
        (re.compile(r"^(?:i\s+am|i'm)\s+(?:employed\s+(?:at|by)|working\s+(?:at|for))\s+(?P<value>.+)$"), "works_at", "present", 0.9, False, "positive"),
        (re.compile(r"^(?P<subj>i|we)\s+(?:no\s+longer|don't|do\s+not)\s+work\s+(?:at|for)\s+(?P<value>.+?)(?:\s+any\s*more)?$"), "works_at", "present", 0.9, True, "negative"),
        (re.compile(r"^(?:i\s+work\s+as|i'm\s+working\s+as|i\s+am\s+working\s+as|my\s+job\s+is|my\s+occupation\s+is|my\s+profession\s+is)\s+(?:an?\s+)?(?P<value>.+)$"), "occupation", "present", 0.9, False, "positive"),
    )

    def _profile_en(self, clause: _Clause) -> bool:
        for pattern, predicate, tense, confidence, revision, polarity in self._PROFILE_PATTERNS:
            match = pattern.match(clause.text)
            if not match:
                continue
            subject = self._first_person()
            proposition = self._emit(
                clause,
                kind=PropositionKind.PROFILE_ATTRIBUTE.value,
                subject=subject,
                predicate=predicate,
                polarity=polarity,
                value_range=(match.start("value"), match.end("value")),
                durability="durable",
                tense=tense,
                confidence=confidence,
                revision=revision,
            )
            return proposition is not None
        return False

    _PROFILE_TR_AZ: tuple[tuple[re.Pattern[str], str, str], ...] = (
        (re.compile(r"^(?:benim\s+)?adım\s+(?P<value>.+?)(?:'?(?:dır|dir|dur|dür|tır|tir|tur|tür))?$"), "has_name", "tr"),
        (re.compile(r"^(?:ben\s+)?(?P<value>.+?)'?(?:da|de|ta|te)\s+yaşıyorum$"), "lives_in", "tr"),
        (re.compile(r"^(?:ben\s+)?(?P<value>.+?)'?(?:lıyım|liyim|luyum|lüyüm)$"), "is_from", "tr"),
        (re.compile(r"^(?:ben\s+)?(?P<value>.+?)'?(?:dan|den|tan|ten)\s+geliyorum$"), "is_from", "tr"),
        (re.compile(r"^(?:ben\s+)?(?P<value>.+?)'?(?:da|de|ta|te)\s+çalışıyorum$"), "works_at", "tr"),
        (re.compile(r"^(?:mənim\s+)?adım\s+(?P<value>.+?)(?:dır|dir|dur|dür)?$"), "has_name", "az"),
        (re.compile(r"^(?:mən\s+)?(?P<value>.+?)-?(?:da|də)\s+yaşayıram$"), "lives_in", "az"),
        (re.compile(r"^(?:mən\s+)?(?P<value>.+?)-?(?:lıyam|liyəm|luyam|lüyəm|danam|dənəm)$"), "is_from", "az"),
        (re.compile(r"^(?:mən\s+)?(?P<value>.+?)-?(?:da|də)\s+işləyirəm$"), "works_at", "az"),
    )

    def _profile_tr_az(self, clause: _Clause) -> bool:
        text = clause.text
        for pattern, predicate, language in self._PROFILE_TR_AZ:
            match = pattern.match(text)
            if not match:
                continue
            if predicate == "has_name" and language == "az" and "ı" not in text and "ə" not in text and "adım" not in text:
                continue
            value = match.group("value").strip()
            if not value or len(value.split()) > 4:
                continue
            if language == "tr" and ("ə" in text):
                continue
            proposition = self._emit(
                clause,
                kind=PropositionKind.PROFILE_ATTRIBUTE.value,
                subject=self._first_person(),
                predicate=predicate,
                value_range=(match.start("value"), match.end("value")),
                confidence=0.9,
                language=language,
            )
            return proposition is not None
        return False

    _DIRECTIVE_TR_AZ: tuple[tuple[re.Pattern[str], str, str], ...] = (
        (re.compile(r"^(?:lütfen\s+)?(?:asla|hiçbir\s+zaman|hiç\s+bir\s+zaman)\s+(?P<action>.+)$"), Modality.MUST_NOT.value, "tr"),
        (re.compile(r"^(?:lütfen\s+)?(?:her\s+zaman|daima|mutlaka)\s+(?P<action>.+)$"), Modality.MUST.value, "tr"),
        (re.compile(r"^(?:zəhmət\s+olmasa\s+)?(?:heç\s+vaxt|heç\s+zaman)\s+(?P<action>.+)$"), Modality.MUST_NOT.value, "az"),
        (re.compile(r"^(?:zəhmət\s+olmasa\s+)?(?:həmişə|mütləq)\s+(?P<action>.+)$"), Modality.MUST.value, "az"),
    )
    _TR_AZ_NEG_IMPERATIVE = re.compile(r"(?:mayın(?:ız)?|meyin(?:iz)?|mayin|məyin|ma|me|mə)$")
    _TR_AZ_POLITE = re.compile(r"(?:ın(?:ız)?|in(?:iz)?|un(?:uz)?|ün(?:üz)?|yın|yin|yun|yün)$")

    def _directive_tr_az(self, clause: _Clause) -> bool:
        if self.context.speaker != "owner":
            return False
        for pattern, modality, language in self._DIRECTIVE_TR_AZ:
            match = pattern.match(clause.text)
            if not match:
                continue
            action = match.group("action")
            tokens = action.split()
            if not tokens:
                return False
            verb = tokens[-1]
            if modality == Modality.MUST_NOT.value:
                verb = self._TR_AZ_NEG_IMPERATIVE.sub("", verb) or verb
            else:
                verb = self._TR_AZ_POLITE.sub("", verb) or verb
            target = None
            if len(tokens) > 1:
                target_start = match.start("action")
                target_end = target_start + len(" ".join(tokens[:-1]))
                target_text = clause.span(target_start, target_end).text
                target = _target_from_text(" ".join(tokens[:-1]), language=language)
                if target is not None:
                    target = Target(text=target_text, head=target.head, qualifiers=target.qualifiers)
            self._emit(
                clause,
                kind=PropositionKind.CONSTRAINT.value,
                subject="owner",
                predicate=verb,
                modality=modality,
                target_override=target,
                durability="standing",
                confidence=0.82,
                language=language,
                notes=("sov_verb_final",),
            )
            return True
        return False

    _PREF_POSITIVE = re.compile(
        r"^i\s+(?:really\s+|also\s+|still\s+|do\s+|truly\s+|absolutely\s+|definitely\s+)*"
        r"(?:like|love|enjoy|prefer|adore|am\s+fond\s+of)\s+(?P<obj>.+)$"
    )
    _PREF_POSITIVE_CONTRACTED = re.compile(r"^i'm\s+(?:really\s+|very\s+)?fond\s+of\s+(?P<obj>.+)$")
    _PREF_NEGATIVE = re.compile(
        r"^i\s+(?:really\s+|also\s+|still\s+|truly\s+|absolutely\s+)*"
        r"(?:(?P<change>no\s+longer|stopped|have\s+stopped)\s+(?:really\s+)?(?:like|love|enjoy|want|liking|loving|enjoying)|"
        r"(?:do\s+not|don't|dont|never)\s+(?:really\s+)?(?:like|love|enjoy|want)|"
        r"dislike|hate|detest|can't\s+stand|cannot\s+stand|am\s+not\s+a\s+fan\s+of)\s+(?P<obj>.+)$"
    )
    _PREF_NEGATIVE_CONTRACTED = re.compile(r"^i'm\s+not\s+(?:a\s+)?(?:big\s+)?fan\s+of\s+(?P<obj>.+)$")
    _PREF_RATHER = re.compile(r"^i(?:\s+would|'d)\s+(?:rather|prefer)\s+(?P<neg>not\s+)?(?:to\s+)?(?P<obj>.+)$")
    _PREF_NOT = re.compile(r"^i\s+prefer\s+not\s+to\s+(?P<obj>.+)$")
    _FAVORITE = re.compile(
        r"^(?P<subj>my|our)\s+(?:all[- ]time\s+)?(?:favou?rite|preferred)\s+(?P<key>.+?)\s+(?P<verb>is|are|was)\s+(?P<value>.+)$"
    )

    def _preference(self, clause: _Clause) -> bool:
        text = clause.text
        favorite = self._FAVORITE.match(text)
        if favorite:
            key = " ".join(favorite.group("key").split())
            proposition = self._emit(
                clause,
                kind=PropositionKind.PREFERENCE.value,
                subject=self._first_person() if favorite.group("subj") == "my" else "we",
                predicate=f"favorite:{key}",
                modality=Modality.PREFER.value,
                value_range=(favorite.start("value"), favorite.end("value")),
                tense="past" if favorite.group("verb") == "was" else "present",
                confidence=0.9,
                cardinality="one",
            )
            return proposition is not None
        negative_only = self._PREF_NOT.match(text)
        if negative_only:
            return self._emit_preference(clause, negative_only, Polarity.NEGATIVE.value, 0.82) is not None
        rather = self._PREF_RATHER.match(text)
        if rather:
            polarity = Polarity.NEGATIVE.value if rather.group("neg") else Polarity.POSITIVE.value
            return self._emit_preference(clause, rather, polarity, 0.8) is not None
        negative = self._PREF_NEGATIVE.match(text) or self._PREF_NEGATIVE_CONTRACTED.match(text)
        if negative:
            revision = bool(negative.groupdict().get("change"))
            return self._emit_preference(clause, negative, Polarity.NEGATIVE.value, 0.82, revision=revision) is not None
        positive = self._PREF_POSITIVE.match(text) or self._PREF_POSITIVE_CONTRACTED.match(text)
        if positive:
            return self._emit_preference(clause, positive, Polarity.POSITIVE.value, 0.82) is not None
        return False

    def _emit_preference(
        self, clause: _Clause, match: re.Match[str], polarity: str, confidence: float, *, revision: bool = False
    ) -> Proposition | None:
        start, end = match.start("obj"), match.end("obj")
        (core_start, core_end), conditions, exceptions = _split_qualifiers(clause, start, end, self.context)
        return self._emit(
            clause,
            kind=PropositionKind.PREFERENCE.value,
            subject=self._first_person(),
            predicate="prefer",
            modality=Modality.PREFER.value,
            polarity=polarity,
            target_range=(core_start, core_end),
            conditions=conditions,
            exceptions=exceptions,
            durability="standing",
            confidence=confidence,
            revision=revision,
        )

    _INABILITY = re.compile(
        r"^(?:(?P<subj>i|we)\s+(?:really\s+|still\s+|just\s+)?(?:cannot|can't|can\s+not|am\s+unable\s+to|are\s+unable\s+to|"
        r"was\s+unable\s+to|were\s+unable\s+to|couldn't|could\s+not|(?:do\s+not|don't|dont)\s+have\s+(?:the\s+)?"
        r"(?:access|permission|rights?|ability)\s+to|have\s+no\s+(?:access|permission|way)\s+to|am\s+not\s+able\s+to|"
        r"are\s+not\s+able\s+to)|(?P<subj2>i'm|we're)\s+(?:unable|not\s+able)\s+to)\s+(?P<action>.+)$"
    )

    def _inability(self, clause: _Clause) -> bool:
        match = self._INABILITY.match(clause.text)
        if not match:
            return False
        subject = self._subject(match.group("subj") or match.group("subj2"), clause) or self._first_person()
        predicate, _ = _split_action(match.group("action"))
        action_start = match.start("action")
        offset = clause.text.find(" ", action_start)
        target_start = offset + 1 if offset >= 0 else match.end("action")
        self._emit(
            clause,
            kind=PropositionKind.ABILITY.value,
            subject=subject,
            predicate=predicate or "do",
            modality=Modality.CANNOT.value,
            target_range=(target_start, match.end("action")) if target_start < match.end("action") else None,
            durability="dated",
            confidence=0.8,
            notes=("inability_not_prohibition",),
        )
        return True

    _CONSIDERATION = re.compile(
        r"^(?:(?P<subj>i|we)\s+(?:(?:have|had)\s+)?(?:considered|were\s+considering|was\s+considering|are\s+considering|"
        r"am\s+considering|thought\s+about|were\s+thinking\s+(?:about|of)|looked\s+(?:at|into)|weighed)|"
        r"(?P<subj2>i'm|we're|we've|i've)\s+(?:been\s+)?considering)\s+(?P<action>.+)$"
    )

    def _consideration(self, clause: _Clause) -> bool:
        match = self._CONSIDERATION.match(clause.text)
        if not match:
            return False
        subject = self._subject(match.group("subj") or match.group("subj2"), clause) or self._first_person()
        action = match.group("action")
        first = action.split()[0] if action.split() else ""
        if first.endswith("ing") or first in _ING_LEMMA:
            predicate, _ = _split_action(action)
            object_start = match.start("action") + len(first)
        else:
            predicate, object_start = "adopt", match.start("action")
        tense = "past" if re.match(r"^(?:i|we)\s+(?:considered|were|was|had|thought|looked|weighed)", clause.text) else "present"
        self._emit(
            clause,
            kind=PropositionKind.CONSIDERATION.value,
            subject=subject,
            predicate=predicate,
            modality=Modality.CONSIDERED.value,
            target_range=(object_start, match.end("action")),
            durability="bounded",
            tense=tense,
            confidence=0.8,
            notes=("not_a_completed_action",),
        )
        return True

    _PLAN = re.compile(
        r"^(?:(?P<subj>i|we)\s+(?P<aux>plan(?:ned)?\s+to|are\s+planning\s+to|am\s+planning\s+to|was\s+planning\s+to|"
        r"were\s+planning\s+to|intend(?:ed)?\s+to|might|may|could|would\s+like\s+to|want(?:ed)?\s+to|hope\s+to|hoped\s+to|"
        r"am\s+thinking\s+(?:about|of)|are\s+thinking\s+(?:about|of)|are\s+going\s+to|am\s+going\s+to)|"
        r"(?P<subj2>i'm|we're|i'd|we'd)\s+(?P<aux2>planning\s+to|thinking\s+(?:about|of)|going\s+to|like\s+to))\s+(?P<action>.+)$"
    )

    def _plan(self, clause: _Clause) -> bool:
        match = self._PLAN.match(clause.text)
        if not match:
            return False
        subject = self._subject(match.group("subj") or match.group("subj2"), clause) or self._first_person()
        aux = match.group("aux") or match.group("aux2") or ""
        predicate, _ = _split_action(match.group("action"))
        if not predicate:
            return False
        tokens_start = match.start("action")
        first_token = match.group("action").split()[0]
        target_start = tokens_start + len(first_token)
        tense = "past" if re.search(r"(?:planned|intended|wanted|hoped|was|were)", aux) else "present"
        self._emit(
            clause,
            kind=PropositionKind.PLAN.value,
            subject=subject,
            predicate=predicate,
            modality=Modality.INTEND.value,
            target_range=(target_start, match.end("action")) if target_start < match.end("action") else None,
            durability="bounded",
            tense=tense,
            confidence=0.78,
            notes=("hypothetical_or_planned_not_done",),
        )
        return True

    _DECISION = re.compile(
        r"^(?:(?P<subj>we|i)\s+(?:have\s+|finally\s+|just\s+)*(?:decided|agreed|settled)\s+(?:to|that|on)\s+|"
        r"(?P<subj2>we|i)\s+(?:have\s+)?(?:chose|chosen|picked|went\s+with|are\s+going\s+with|will\s+go\s+with)\s+|"
        r"(?P<subj3>we'll|we're|i'll)\s+go(?:ing)?\s+with\s+|"
        r"let's\s+(?:go\s+with|use|keep|stick\s+with)\s+|"
        r"(?:the\s+)?(?:final\s+)?decision\s+is\s+(?:to\s+)?)(?P<obj>.+)$"
    )

    def _decision(self, clause: _Clause) -> bool:
        match = self._DECISION.match(clause.text)
        if not match:
            return False
        token = match.group("subj") or match.group("subj2") or match.group("subj3") or "we"
        subject = self._subject(token, clause) or "we"
        self._emit(
            clause,
            kind=PropositionKind.DECISION.value,
            subject=subject,
            predicate="decided",
            target_range=(match.start("obj"), match.end("obj")),
            durability="durable",
            confidence=0.84,
        )
        return True

    _FUTURE_RESIDENCE = re.compile(
        r"^(?P<subj>i|we|i'll|we'll|i'm|we're)\s+(?:will\s+|am\s+|are\s+)?(?:going\s+to\s+)?(?:be\s+)?"
        r"(?:live|living|move|moving|relocate|relocating)\s+(?:in|to)\s+(?P<value>.+)$"
    )
    _EXPLICIT_START = re.compile(
        r"\b(?:starting|from|as\s+of|on|in)\s+(?P<date>\d{4}-\d{2}-\d{2})\b|\b(?:starting|from)\s+(?P<rel>next\s+(?:week|month|year))\b"
    )

    def _future_residence(self, clause: _Clause) -> bool:
        match = self._FUTURE_RESIDENCE.match(clause.text)
        if not match or self.context.speaker != "owner":
            return False
        valid_from = None
        for phrase in clause.applicability_phrases:
            if re.match(r"(?:starting|beginning|from|as\s+of|effective)\s+(?!now\s+on)", phrase):
                valid_from = _start_of(" ".join(phrase.split()), _reference(self.context))
        in_text = self._EXPLICIT_START.search(clause.text)
        if valid_from is None and in_text:
            phrase = in_text.group(0)
            valid_from = _start_of("starting " + (in_text.group("date") or in_text.group("rel") or ""), _reference(self.context))
            del phrase
        if valid_from is None:
            proposition = self._emit(
                clause,
                kind=PropositionKind.PLAN.value,
                subject=self._first_person(),
                predicate="move",
                modality=Modality.INTEND.value,
                target_range=(match.start("value"), match.end("value")),
                durability="bounded",
                tense="future",
                confidence=0.76,
                notes=("no_effective_date",),
            )
            return proposition is not None
        proposition = self._emit(
            clause,
            kind=PropositionKind.PROFILE_ATTRIBUTE.value,
            subject=self._first_person(),
            predicate="lives_in",
            value_range=(match.start("value"), match.end("value")),
            durability="durable",
            tense="future",
            confidence=0.86,
            revision=True,
            notes=("future_effective",),
        )
        if proposition is not None:
            self.output[-1] = replace(
                proposition,
                applicability=replace(proposition.applicability, valid_from=valid_from),
            )
        return proposition is not None

    _COMMITMENT = re.compile(
        r"^(?:(?P<subj>i|we)\s+(?:will|promise\s+to|commit\s+to|am\s+going\s+to\s+make\s+sure\s+to)|(?P<subj2>i'll|we'll))\s+(?P<action>.+)$"
    )
    _REMIND = re.compile(r"^(?:please\s+)?remind\s+me\s+(?:to|about)\s+(?P<action>.+)$")

    def _commitment(self, clause: _Clause) -> bool:
        remind = self._REMIND.match(clause.text)
        if remind and self.context.speaker == "owner":
            predicate, rest = _split_action(remind.group("action"))
            first = remind.group("action").split()[0]
            target_start = remind.start("action") + len(first)
            self._emit(
                clause,
                kind=PropositionKind.COMMITMENT.value,
                subject="assistant",
                predicate="remind_owner_to_" + (predicate or "do"),
                target_range=(target_start, remind.end("action")) if rest else None,
                durability="session",
                confidence=0.8,
                notes=("requested_by_owner",),
            )
            return True
        match = self._COMMITMENT.match(clause.text)
        if not match:
            return False
        subject = self._subject(match.group("subj") or match.group("subj2"), clause) or self._first_person()
        predicate, rest = _split_action(match.group("action"))
        if not predicate or not _is_base_verb(predicate.split("_")[0]):
            return False
        first = match.group("action").split()[0]
        target_start = match.start("action") + len(first)
        self._emit(
            clause,
            kind=PropositionKind.COMMITMENT.value,
            subject=subject,
            predicate=predicate,
            target_range=(target_start, match.end("action")) if rest else None,
            durability="session",
            tense="future",
            confidence=0.8,
        )
        return True

    _NEGATED_EVENT = re.compile(
        r"^(?:(?P<subj>i|we)\s+)?(?:(?:have|had)\s+)?(?:never|didn't|did\s+not|haven't|have\s+not|hadn't|had\s+not)\s+"
        r"(?:(?:actually|really|ever|even|once)\s+)*(?P<verb>[^\s]+)(?P<rest>(?:\s+.*)?)$"
    )

    def _negated_event(self, clause: _Clause) -> bool:
        match = self._NEGATED_EVENT.match(clause.text)
        if not match:
            return False
        verb = match.group("verb")
        explicit_subject = match.group("subj")
        subject = self._subject(explicit_subject, clause)
        did_form = bool(re.match(r"^(?:(?:i|we)\s+)?(?:didn't|did\s+not)", clause.text))
        if subject is None:
            return False
        if not (_is_past_form(verb) or (did_form and _is_base_verb(verb))):
            return False
        rest_start = match.start("rest")
        self._emit(
            clause,
            kind=PropositionKind.EVENT.value,
            subject=subject,
            predicate=_lemma(verb),
            polarity=Polarity.NEGATIVE.value,
            target_range=(rest_start, match.end("rest")) if match.group("rest").strip() else None,
            durability="durable",
            tense="past",
            confidence=0.8,
            notes=("explicit_non_completion",),
        )
        return True

    _DIRECTIVE_PREFIXES: tuple[tuple[re.Pattern[str], str, bool], ...] = (
        (re.compile(r"^(?:you\s+)?(?:must|should)\s+never\s+"), Modality.MUST_NOT.value, False),
        (re.compile(r"^(?:i\s+)?never\s+want\s+you\s+to\s+"), Modality.MUST_NOT.value, False),
        (re.compile(r"^i\s+(?:do\s+not|don't|dont)\s+want\s+you\s+to\s+"), Modality.MUST_NOT.value, False),
        (re.compile(r"^under\s+no\s+circumstances\s+(?:should\s+you\s+|may\s+you\s+|do\s+|are\s+you\s+to\s+)?"), Modality.MUST_NOT.value, False),
        (re.compile(
            r"^(?:please\s+)?(?:never\s+ever|never|do\s+not|don't|dont|must\s+not|mustn't|should\s+not|shouldn't|"
            r"you\s+must\s+not|you\s+mustn't|you\s+should\s+not|you\s+shouldn't|you\s+may\s+not|you\s+can't|you\s+cannot|"
            r"you\s+can\s+not|you\s+are\s+not\s+allowed\s+to|you're\s+not\s+allowed\s+to|you\s+aren't\s+allowed\s+to)\s+"
        ), Modality.MUST_NOT.value, False),
        (re.compile(r"^(?:please\s+)?(?:avoid|stop|quit)\s+"), Modality.MUST_NOT.value, True),
        (re.compile(
            r"^(?:please\s+)?(?:always|make\s+sure\s+(?:to|you|that\s+you)|be\s+sure\s+to|you\s+must\s+always|"
            r"you\s+should\s+always|you\s+must|ensure\s+(?:that\s+)?you|remember\s+to|i\s+(?:want|need)\s+you\s+to\s+always|"
            r"i\s+always\s+want\s+you\s+to)\s+"
        ), Modality.MUST.value, False),
        (re.compile(
            r"^(?:you\s+(?:may|can|are\s+allowed\s+to|are\s+permitted\s+to)|you're\s+allowed\s+to|feel\s+free\s+to|"
            r"it's\s+(?:ok|okay|fine|alright)\s+(?:for\s+you\s+)?to|it\s+is\s+(?:ok|okay|fine|alright)\s+(?:for\s+you\s+)?to|"
            r"i\s+allow\s+you\s+to|you\s+have\s+my\s+permission\s+to)\s+"
        ), Modality.MAY.value, False),
    )

    def _directive(self, clause: _Clause) -> bool:
        text = clause.text
        for pattern, modality, gerund in self._DIRECTIVE_PREFIXES:
            prefix = pattern.match(text)
            if not prefix or prefix.end() >= len(text):
                continue
            if clause.inherited_subject:
                return False
            action_start = prefix.end()
            (core_start, core_end), conditions, exceptions = _split_qualifiers(clause, action_start, len(text), self.context)
            core = text[core_start:core_end]
            tokens = core.split()
            index = 0
            while index < len(tokens) and tokens[index] in _ADVERBS:
                index += 1
            if index >= len(tokens):
                return False
            first = tokens[index]
            if gerund:
                if not (first.endswith("ing") or first in _ING_LEMMA):
                    predicate, target_offset = "use", 0
                else:
                    predicate, _ = _split_action(" ".join(tokens[index:]))
                    target_offset = None
            else:
                if not _is_base_verb(first):
                    return False
                predicate, _ = _split_action(" ".join(tokens[index:]))
                target_offset = None
            if target_offset is None:
                consumed = tokens[: index + 1 + (1 if "_" in predicate else 0)]
                target_start = core_start + len(" ".join(consumed))
            else:
                target_start = core_start
            kind = PropositionKind.PERMISSION.value if modality == Modality.MAY.value else PropositionKind.CONSTRAINT.value
            self._emit(
                clause,
                kind=kind,
                subject=self._directive_subject(),
                predicate=predicate,
                modality=modality,
                target_range=(target_start, core_end) if target_start < core_end else None,
                conditions=conditions,
                exceptions=exceptions,
                durability="standing",
                confidence=0.88,
            )
            return True
        return False

    def _directive_subject(self) -> str:
        if self.context.speaker == "owner":
            return "owner"
        return self._first_person()

    _RESTRICTION = re.compile(r"^(?:please\s+)?only\s+(?P<verb>[a-z]+)\s+(?P<target>.+)$")

    def _restriction(self, clause: _Clause) -> bool:
        if self.context.speaker != "owner" or not self.context.task_imperatives:
            return False
        match = self._RESTRICTION.match(clause.text)
        if not match or not _is_base_verb(match.group("verb")):
            return False
        cleaned = _clean_value(clause, match.start("target"), match.end("target"))
        if cleaned is None:
            return False
        allowed = clause.span(*cleaned)
        exception = Qualifier(
            type="except",
            text=allowed.text,
            span=allowed,
            normalized={"allowed_target": allowed.text},
            resolved=True,
        )
        self._emit(
            clause,
            kind=PropositionKind.CONSTRAINT.value,
            subject="owner",
            predicate=_lemma(match.group("verb")),
            modality=Modality.MUST_NOT.value,
            target_override=Target(text="anything else", head="*", qualifiers=()),
            exceptions=[exception],
            durability="task",
            confidence=0.82,
            notes=("restriction_only",),
        )
        return True

    _IMPERATIVE = re.compile(
        r"^(?:please\s+)?(?P<verb>" + "|".join(verb.replace(" ", r"\s+") for verb in _TASK_IMPERATIVE_VERBS) + r")\s+(?P<target>.+)$"
    )

    _GENERAL_IMPERATIVE = re.compile(r"^(?:please\s+)?(?P<verb>[a-z]+)\s+(?P<target>.+)$")

    def _imperative(self, clause: _Clause) -> bool:
        if self.context.speaker != "owner" or clause.inherited_subject:
            return False
        rule_phrases = [
            phrase
            for phrase in clause.applicability_phrases
            if not re.match(r"(?:starting|beginning|from|as\s+of|effective)\s+(?!now\s+on)", phrase)
        ]
        match = self._IMPERATIVE.match(clause.text) if self.context.task_imperatives else None
        if not match and rule_phrases:
            # A request with an explicit standing or temporary scope ("for the
            # next two weeks, send me summaries in Turkish") is a rule.
            general = self._GENERAL_IMPERATIVE.match(clause.text)
            if general and _is_base_verb(general.group("verb")) and general.group("verb") not in _ADVERBS:
                following = general.group("target").split()[0] if general.group("target").split() else ""
                verb_original = clause.span(general.start("verb"), general.end("verb")).text
                capitalized_mid_sentence = verb_original[:1].isupper() and clause.start > 0
                if following not in _COPULAS and not capitalized_mid_sentence:
                    match = general
        if not match:
            return False
        (core_start, core_end), conditions, exceptions = _split_qualifiers(
            clause, match.start("target"), match.end("target"), self.context
        )
        durability = "task"
        if any(" ".join(phrase.split()) in ("from now on", "going forward", "in general", "generally") for phrase in rule_phrases):
            durability = "standing"
        elif rule_phrases:
            durability = "temporary"
        self._emit(
            clause,
            kind=PropositionKind.CONSTRAINT.value,
            subject="owner",
            predicate=_lemma(match.group("verb").split()[0]),
            modality=Modality.MUST.value,
            target_range=(core_start, core_end),
            conditions=conditions,
            exceptions=exceptions,
            durability=durability,
            confidence=0.78,
            notes=("task_imperative",),
        )
        return True

    _RELATION_A = re.compile(
        r"^(?P<name>[^\s,]+(?:\s+[^\s,]+)?)\s+is\s+(?P<subj>my|our)\s+(?:new\s+)?(?P<role>" + "|".join(re.escape(role) for role in _RELATION_ROLES) + r")$"
    )
    _RELATION_B = re.compile(
        r"^(?P<subj>my|our)\s+(?:new\s+)?(?P<role>" + "|".join(re.escape(role) for role in _RELATION_ROLES) + r")\s+is\s+(?:called\s+|named\s+)?(?P<name>[^\s,]+(?:\s+[^\s,]+)?)$"
    )

    def _relation(self, clause: _Clause) -> bool:
        match = self._RELATION_A.match(clause.text) or self._RELATION_B.match(clause.text)
        if not match:
            return False
        name_span = clause.span(match.start("name"), match.end("name"))
        if not name_span.text[:1].isupper():
            return False
        role = " ".join(match.group("role").split()).replace(" ", "_").replace("-", "_")
        self._emit(
            clause,
            kind=PropositionKind.RELATION.value,
            subject=self._first_person() if match.group("subj") == "my" else "we",
            predicate=f"has_{role}",
            value_range=(match.start("name"), match.end("name")),
            durability="durable",
            confidence=0.82,
            cardinality="many",
        )
        return True

    _MEETING = re.compile(
        r"^(?P<subj>i|we)\s+(?:(?:just|also)\s+)?(?:spoke|talked|met|had\s+a\s+(?:call|meeting|chat))\s+(?:with|to)?\s*(?P<name>.+?)"
        r"(?:\s+(?:about|regarding|on)\s+(?P<topic>.+))?$"
    )

    def _meeting(self, clause: _Clause) -> bool:
        match = self._MEETING.match(clause.text)
        if not match:
            return False
        subject = self._subject(match.group("subj"), clause)
        if subject is None:
            return False
        proposition = self._emit(
            clause,
            kind=PropositionKind.EVENT.value,
            subject=subject,
            predicate="met_with",
            value_range=(match.start("name"), match.end("name")),
            durability="durable",
            tense="past",
            confidence=0.75,
            notes=(f"topic:{match.group('topic')}",) if match.group("topic") else (),
        )
        return proposition is not None

    _STATE = re.compile(
        r"^(?:i\s+am|i'm|i\s+feel|i'm\s+feeling|i\s+am\s+feeling)\s+(?:so\s+|really\s+|very\s+|a\s+bit\s+|a\s+little\s+|quite\s+|extremely\s+|pretty\s+)*"
        r"(?P<value>" + "|".join(item.replace(" ", r"\s+") for item in _FEELINGS) + r")\b"
    )

    def _state(self, clause: _Clause) -> bool:
        if self.context.speaker != "owner":
            return False
        match = self._STATE.match(clause.text)
        if not match:
            return False
        proposition = self._emit(
            clause,
            kind=PropositionKind.STATE.value,
            subject="owner",
            predicate="feels",
            value_range=(match.start("value"), match.end("value")),
            durability="dated",
            confidence=0.75,
            notes=("dated_statement_not_a_label",),
        )
        if proposition is not None:
            reference = _reference(self.context)
            end = _relative_until("today", reference)
            self.output[-1] = replace(
                proposition,
                applicability=replace(proposition.applicability, valid_to=_iso(end) if end else None),
            )
        return proposition is not None

    _PAST_EVENT = re.compile(r"^(?P<subj>i|we)\s+(?:just\s+|finally\s+|already\s+)?(?P<verb>[a-z]+)\s+(?P<rest>.+)$")

    def _past_event(self, clause: _Clause) -> bool:
        match = self._PAST_EVENT.match(clause.text)
        if not match or match.group("verb") not in _PAST_EVENT_VERBS:
            return False
        subject = self._subject(match.group("subj"), clause)
        if subject is None:
            return False
        self._emit(
            clause,
            kind=PropositionKind.EVENT.value,
            subject=subject,
            predicate=_lemma(match.group("verb")),
            target_range=(match.start("rest"), match.end("rest")),
            durability="durable",
            tense="past",
            confidence=0.72,
            notes=("reported_by_speaker",),
        )
        return True


def parse_propositions(text: str, context: ParseContext | None = None) -> list[Proposition]:
    """Parse ``text`` into propositions with spans against ``text`` itself."""

    if not text or not text.strip():
        return []
    return _Parser(text, context or ParseContext()).parse()


_QUERY_PREDICATES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("lives_in", re.compile(
        r"\b(?:live|lives|living|lived|reside|resides|residence|based|address|yaşıyorum|yaşıyor|yaşıyorsun|"
        r"yaşadığım|yaşayıram|yaşayır|yaşayırsan)\b"
    )),
    ("is_from", re.compile(r"\b(?:from|originally|origin|hometown|nereli\w*|haralı\w*)\b")),
    ("born_in", re.compile(r"\b(?:born|birthplace|doğdu\w*|doğum\w*)\b")),
    ("has_name", re.compile(r"\b(?:name|called|adım|adın|ismim|ismin|adımı|adı)\b")),
    ("has_nickname", re.compile(r"\b(?:nickname|nick)\b")),
    ("has_surname", re.compile(r"\b(?:surname|last\s+name|family\s+name|soyadım|soyadı)\b")),
    ("has_age", re.compile(r"\b(?:old|age|yaşındayım|yaşında|yaşım|yaşın)\b")),
    ("works_at", re.compile(r"\b(?:work|works|working|employer|employed|company|çalışıyorum|çalışıyor|işləyirəm|işləyir)\b")),
    ("occupation", re.compile(r"\b(?:occupation|profession|job|living|meslek\w*|peşə\w*)\b")),
    ("prefer", re.compile(r"\b(?:prefer|prefers|preference|like|likes|love|enjoy|dislike|hate|sever\w*|sevir\w*)\b")),
)
_QUERY_FAVORITE = re.compile(r"\bfavou?rite\s+(?P<key>[^\s?.!,]+)")


def query_predicates(text: str) -> dict[str, list[str]]:
    """Predicates a question asks about, with the words that triggered them.

    This lets "Where do I live?" or "Nerede yaşıyorum?" reach a stored
    ``lives_in`` memory without relying on shared keywords.
    """

    view = MappedText.normalized(text).casefolded().text
    found: dict[str, list[str]] = {}
    for predicate, pattern in _QUERY_PREDICATES:
        for match in pattern.finditer(view):
            found.setdefault(predicate, []).append(match.group(0))
    for match in _QUERY_FAVORITE.finditer(view):
        found.setdefault(f"favorite:{match.group('key')}", []).append(match.group(0).split()[-1])
    return found


def revision_markers_present(text: str) -> bool:
    view = MappedText.normalized(text).casefolded().text
    return bool(
        _REVISION_PREFIX.match(view)
        or re.search(r"\b(?:from\s+now\s+on|instead|no\s+longer|any\s*more|changed\s+my\s+mind|going\s+forward)\b", view)
    )
