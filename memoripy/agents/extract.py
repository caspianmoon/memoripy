"""Session-level memory extraction with Claude Code or Codex.

One model call reads a whole session (or a large chunk of it) and proposes
durable memories, each with the exact words of the user message that states
it. The proposals are handed to the memory engine per message through
:class:`DistilledExtraction`, so they still pass the engine's own checks: the
quote must appear in the message, a rule's direction is read from the quoted
words, and admission policy decides what becomes memory.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..aiva.providers import ProviderIdentity
from ..assisted import candidate_contract
from .llm import ClaudeCodeModel, CodexModel, ModelCallError
from .sessions import Session, Turn

MAX_USER_CHARS = 1800
MAX_ASSISTANT_CHARS = 280
MAX_PROMPT_CHARS = 48000

SYSTEM = (
    "You extract long-term memory for a coding assistant from one of its past work sessions. "
    "Output JSON only."
)


def text_key(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").split()).encode("utf-8")).hexdigest()


def _prompt(session: Session, project_name: str | None, turns: list[tuple[int, Turn]]) -> str:
    contract = candidate_contract()
    lines = []
    for number, turn in turns:
        if turn.role == "user":
            lines.append(f"[{number}] USER: {turn.text[:MAX_USER_CHARS]}")
        else:
            lines.append(f"     assistant: {turn.text[:MAX_ASSISTANT_CHARS]}")
    transcript = "\n".join(lines)
    return f"""Session from {session.app} in project "{project_name or 'unknown'}".

Read the numbered USER messages (assistant lines are context only) and list what a coding assistant should still
know in a FUTURE session: decisions ("we use Neon for the database"), rules and constraints ("never push to main
without asking"), the user's preferences about how to work, facts about the project (architecture, where things
live, names, versions, prices, accounts), procedures ("deploy by pushing to main"), and corrections of earlier
facts ("we moved from X to Y").

Skip: one-off task requests ("fix this bug", "add a button", "read this file and implement it"), questions,
greetings, thanks, complaints with no lasting rule, anything only true during this session, anything said only by
the assistant, and steps or specs inside pasted documents unless the user adopts them as lasting rules. In pasted
text, "I" may be someone other than the user: do not attribute it to the user.

Return {{"memories": [...]}} (an empty list is a good answer when nothing is durable). Each item:
- message: the [number] of the USER message that states it
- kind: one of {", ".join(contract["kind"])}
- key: short snake_case name for what it is about, e.g. database, deploy_process, commit_style
- quote: the complete sentence(s) of that USER message that state it, copied EXACTLY character for character
- value: the memory in the user's own words from the quote (keep their wording and any "never"/"not"/"no longer");
  add nothing that is not in the quote
- summary: the same memory as one clear standalone sentence a future assistant understands without the session,
  e.g. "The project's database is Neon; Railway Postgres is retired."
- scope: "project" when it only matters in this project, "personal" when it is about how the user works in every
  project (e.g. "keep commit messages short")
- confidence: 0 to 1
- modality (optional): one of {", ".join(contract["modality"])} (must/must_not for rules, prefer for preferences)
- polarity (optional): positive or negative
- durability (optional): one of {", ".join(contract["durability"])}
At most 12 items, most important first. Never invent a quote.

Transcript:
{transcript}
"""


def _chunks(turns: list[tuple[int, Turn]]) -> list[list[tuple[int, Turn]]]:
    chunks: list[list[tuple[int, Turn]]] = []
    current: list[tuple[int, Turn]] = []
    size = 0
    for item in turns:
        _, turn = item
        cost = min(len(turn.text), MAX_USER_CHARS if turn.role == "user" else MAX_ASSISTANT_CHARS) + 24
        if current and size + cost > MAX_PROMPT_CHARS:
            chunks.append(current)
            current, size = [], 0
        current.append(item)
        size += cost
    if current:
        chunks.append(current)
    return [chunk for chunk in chunks if any(turn.role == "user" for _, turn in chunk)]


_JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def _decode(text: str) -> list[dict[str, Any]]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJECT.search(text)
        if not match:
            raise ModelCallError("the model did not return JSON") from None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ModelCallError("the model did not return valid JSON") from exc
    items = payload.get("memories") if isinstance(payload, dict) else payload
    return [item for item in items or [] if isinstance(item, dict)]


@dataclass
class DistillResult:
    candidates: dict[str, list[dict[str, Any]]] = field(default_factory=dict)   # text_key -> candidates
    scopes: dict[str, str] = field(default_factory=dict)                        # normalized quote -> project | personal
    proposed: int = 0
    tokens: int = 0
    calls: int = 0
    errors: list[str] = field(default_factory=list)


def distill_session(
    model: ClaudeCodeModel | CodexModel,
    session: Session,
    turns: list[Turn],
    *,
    project_name: str | None = None,
) -> DistillResult:
    """Ask the model for durable memories in ``turns`` (the new part of a session)."""

    result = DistillResult()
    numbered: list[tuple[int, Turn]] = []
    by_number: dict[int, Turn] = {}
    number = 0
    for turn in turns:
        if turn.role == "user":
            number += 1
            by_number[number] = turn
            numbered.append((number, turn))
        else:
            numbered.append((0, turn))
    for chunk in _chunks(numbered):
        try:
            completion = model.complete(_prompt(session, project_name, chunk), system=SYSTEM)
        except ModelCallError as exc:
            result.errors.append(str(exc))
            continue
        result.calls += 1
        result.tokens += completion.tokens
        try:
            items = _decode(completion.text)
        except ModelCallError as exc:
            result.errors.append(str(exc))
            continue
        for item in items[:12]:
            try:
                turn = by_number.get(int(item.get("message")))
            except (TypeError, ValueError):
                turn = None
            quote = str(item.get("quote") or "")
            if turn is None or not quote or quote not in turn.text:
                continue
            candidate = {
                key: item[key]
                for key in ("kind", "key", "value", "summary", "confidence", "quote", "modality", "polarity", "durability")
                if key in item and item[key] not in (None, "")
            }
            result.candidates.setdefault(text_key(turn.text), []).append(candidate)
            if item.get("scope") in ("project", "personal"):
                result.scopes[" ".join(quote.split())] = item["scope"]
            result.proposed += 1
    return result


class DistilledExtraction:
    """Extraction provider that answers from session-level model output.

    The memory engine asks it once per captured message; it returns the
    candidates the model proposed for that exact message, or none.
    """

    def __init__(self, identity: ProviderIdentity):
        self.identity = identity
        self.cache: dict[str, list[dict[str, Any]]] = {}

    def add(self, candidates: dict[str, list[dict[str, Any]]]) -> None:
        for key, items in candidates.items():
            self.cache.setdefault(key, []).extend(items)

    def extract_memories(self, envelope: dict[str, Any]) -> Any:
        return {"memories": list(self.cache.get(text_key(str(envelope.get("text") or "")), []))}


def identity_for(model: ClaudeCodeModel | CodexModel) -> ProviderIdentity:
    return ProviderIdentity(model.name, model.model or "default", None, "remote")
