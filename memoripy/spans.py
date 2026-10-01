"""Exact evidence spans over Unicode text.

Convention: offsets are zero-based Unicode code point indices into the exact
stored evidence string, as half-open intervals ``[start, end)``. This is the
indexing Python ``str`` uses, so ``text[start:end]`` returns the span text.

Matching often happens on a transformed view of the evidence (NFKC
normalization, collapsed whitespace, case folding). :class:`MappedText` keeps
a per-character map from every code point of the transformed view back to the
original ``[start, end)`` range that produced it, so a match found in the
view is always reported against the original string and never against a
different string.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

SPAN_CONVENTION = "unicode_code_points:zero_based:half_open"

# Invisible formatting characters that are ignored when matching. They are
# still part of the original text and are covered by any span that encloses
# them.
_IGNORED_FORMAT_CHARS = frozenset(
    "­"  # soft hyphen
    "​"  # zero width space
    "‎‏"  # LRM, RLM
    "‪‫‬‭‮"  # bidi embeddings and overrides
    "⁦⁧⁨⁩"  # bidi isolates
    "﻿"  # byte order mark / zero width no-break space
)
_APOSTROPHES = {"‘": "'", "’": "'", "ʼ": "'", "‛": "'", "`": "'"}
_QUOTES = {"“": '"', "”": '"', "„": '"', "«": '"', "»": '"'}
_ZWJ = "‍"


class SpanError(ValueError):
    """A span is malformed or does not match the text it claims to cite."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str
    source_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"start": self.start, "end": self.end, "text": self.text}
        if self.source_id is not None:
            payload["source_id"] = self.source_id
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Span:
        return cls(
            start=int(payload["start"]),
            end=int(payload["end"]),
            text=str(payload.get("text", "")),
            source_id=payload.get("source_id"),
        )

    def with_source(self, source_id: str | None) -> Span:
        return Span(self.start, self.end, self.text, source_id)


def _clusters(text: str) -> list[tuple[int, int]]:
    """Split text into base characters with their attached marks.

    Combining marks, variation selectors, and zero-width-joiner sequences stay
    with the preceding character so that normalizing a cluster never needs a
    neighbour.
    """

    clusters: list[tuple[int, int]] = []
    index = 0
    length = len(text)
    while index < length:
        cursor = index + 1
        while cursor < length:
            char = text[cursor]
            previous = text[cursor - 1]
            if (
                unicodedata.combining(char)
                or unicodedata.category(char) in ("Mn", "Mc", "Me")
                or 0xFE00 <= ord(char) <= 0xFE0F
                or char == _ZWJ
                or previous == _ZWJ
            ):
                cursor += 1
                continue
            break
        clusters.append((index, cursor))
        index = cursor
    return clusters


class MappedText:
    """A transformed view of ``original`` with an offset map back to it."""

    __slots__ = ("original", "text", "_starts", "_ends")

    def __init__(self, original: str, text: str, starts: list[int], ends: list[int]):
        if not (len(text) == len(starts) == len(ends)):
            raise ValueError("offset map length must equal transformed text length")
        self.original = original
        self.text = text
        self._starts = starts
        self._ends = ends

    @classmethod
    def identity(cls, original: str) -> MappedText:
        return cls(original, original, list(range(len(original))), list(range(1, len(original) + 1)))

    @classmethod
    def normalized(cls, original: str, *, keep_newlines: bool = False) -> MappedText:
        """NFKC per cluster, ignored format characters removed, whitespace
        runs collapsed to one space, leading and trailing whitespace removed.

        With ``keep_newlines`` a whitespace run that contains a line break
        collapses to ``"\\n"`` instead of a space, so line structure survives.
        """

        chars: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        pending_space: list[int] | None = None
        pending_newline = False
        for start, end in _clusters(original):
            chunk = "".join(char for char in original[start:end] if char not in _IGNORED_FORMAT_CHARS)
            if not chunk:
                continue
            normalized = unicodedata.normalize("NFKC", chunk)
            if not normalized.strip():
                if pending_space is None:
                    pending_space = [start, end]
                else:
                    pending_space[1] = end
                if keep_newlines and any(char in "\n\r  \x0b\x0c\x85" for char in chunk):
                    pending_newline = True
                continue
            if pending_space is not None:
                if chars:
                    chars.append("\n" if pending_newline else " ")
                    starts.append(pending_space[0])
                    ends.append(pending_space[1])
                pending_space = None
                pending_newline = False
            for char in normalized:
                chars.append(char)
                starts.append(start)
                ends.append(end)
        return cls(original, "".join(chars), starts, ends)

    def casefolded(self) -> MappedText:
        """Unicode case folding with Turkish dotted capital I folded to ``i``.

        Typographic apostrophes and quotes are unified so that patterns can be
        written with ASCII punctuation.
        """

        chars: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        for char, start, end in zip(self.text, self._starts, self._ends, strict=True):
            if char == "İ":
                folded = "i"
            elif char in _APOSTROPHES:
                folded = _APOSTROPHES[char]
            elif char in _QUOTES:
                folded = _QUOTES[char]
            else:
                folded = char.casefold()
            for item in folded:
                chars.append(item)
                starts.append(start)
                ends.append(end)
        return MappedText(self.original, "".join(chars), starts, ends)

    def original_range(self, start: int, end: int) -> tuple[int, int]:
        if not (0 <= start < end <= len(self.text)):
            raise SpanError("span_bounds", f"view range [{start}, {end}) is outside the view")
        return self._starts[start], self._ends[end - 1]

    def span(self, start: int, end: int, source_id: str | None = None) -> Span:
        original_start, original_end = self.original_range(start, end)
        return Span(original_start, original_end, self.original[original_start:original_end], source_id)

    def aligned(self, start: int, end: int) -> bool:
        """True when ``[start, end)`` covers whole original clusters.

        A single original character can expand to several view characters
        (``"ﬁ"`` → ``"fi"``, ``"ß"`` → ``"ss"``). A match that begins or ends
        inside such an expansion cannot be cited exactly, because the original
        span would say more than the match did.
        """

        starts_on_boundary = start == 0 or self._starts[start - 1] != self._starts[start]
        ends_on_boundary = end == len(self.text) or self._starts[end] != self._starts[end - 1]
        return starts_on_boundary and ends_on_boundary

    def view_index_for_original(self, original_index: int) -> int:
        """First view position whose source range starts at or after
        ``original_index``."""

        for position, start in enumerate(self._starts):
            if start >= original_index:
                return position
        return len(self.text)


def matching_view(original: str) -> MappedText:
    """The standard matching view: normalized and case folded."""

    return MappedText.normalized(original).casefolded()


def fold_for_matching(text: str) -> str:
    return matching_view(text).text


def find_span(
    original: str,
    needle: str,
    *,
    casefold: bool = True,
    whole_word: bool = False,
    start: int = 0,
    source_id: str | None = None,
) -> Span | None:
    """Locate ``needle`` in ``original``, tolerant of normalization, spacing,
    and (optionally) case, and return the span in original coordinates."""

    view = MappedText.normalized(original)
    target = MappedText.normalized(needle).text
    if casefold:
        view = view.casefolded()
        target = MappedText.normalized(needle).casefolded().text
    if not target:
        return None
    position = view.view_index_for_original(start) if start else 0
    while True:
        index = view.text.find(target, position)
        if index < 0:
            return None
        end = index + len(target)
        if not view.aligned(index, end) or (whole_word and not _is_word_boundary(view.text, index, end)):
            position = index + 1
            continue
        return view.span(index, end, source_id)


def _is_word_boundary(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return not (before.isalnum() or before == "_") and not (after.isalnum() or after == "_")


def verify_span(original: str, span: Span) -> bool:
    return 0 <= span.start <= span.end <= len(original) and original[span.start : span.end] == span.text


def validate_span_payload(payload: Any, original: str, *, source_id: str | None = None) -> Span:
    """Validate an untrusted span dictionary against the exact original text."""

    if not isinstance(payload, dict):
        raise SpanError("span_type", "span must be an object")
    start = payload.get("start")
    end = payload.get("end")
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
        raise SpanError("span_type", "span start and end must be integers")
    if not (0 <= start < end <= len(original)):
        raise SpanError("span_bounds", f"span [{start}, {end}) is outside the evidence text")
    claimed = payload.get("text")
    actual = original[start:end]
    if claimed is not None and claimed != actual:
        raise SpanError("span_text_mismatch", "span text does not match the evidence at those offsets")
    return Span(start, end, actual, source_id)


def trim_span(original: str, span: Span, strip_chars: str = " \t\r\n,.!?;:()[]{}\"'’”") -> Span | None:
    start, end = span.start, span.end
    while start < end and (original[start] in strip_chars or original[start].isspace()):
        start += 1
    while end > start and (original[end - 1] in strip_chars or original[end - 1].isspace()):
        end -= 1
    if start >= end:
        return None
    return Span(start, end, original[start:end], span.source_id)
