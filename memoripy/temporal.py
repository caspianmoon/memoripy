from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any


_ISO_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2}(?:[T ][0-9:]{5,8}(?:Z|[+-]\d{2}:?\d{2})?)?)\b")
_RANGE_PATTERN = re.compile(
    r"\bfrom\s+(?P<start>\d{4}-\d{2}-\d{2})\s+(?:to|until|through)\s+(?P<end>\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_AGO_PATTERN = re.compile(r"\b(?P<count>\d+)\s+(?P<unit>day|week|month|year)s?\s+ago\b", re.IGNORECASE)
_IN_PATTERN = re.compile(r"\bin\s+(?P<count>\d+)\s+(?P<unit>day|week|month|year)s?\b", re.IGNORECASE)
_SINCE_PATTERN = re.compile(r"\bsince\s+(?P<date>\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)
_UNTIL_PATTERN = re.compile(r"\buntil\s+(?P<date>\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)


@dataclass(frozen=True)
class TemporalBounds:
    observed_at: str
    valid_from: str
    valid_to: str | None = None
    precision: str = "instant"
    source: str = "observation"

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_at": self.observed_at,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "precision": self.precision,
            "source": self.source,
        }


def parse_datetime(value: str | datetime | None, *, default: datetime | None = None) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif value:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            parsed = default or datetime.now(timezone.utc)
    else:
        parsed = default or datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def isoformat(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def infer_temporal_bounds(text: str, reference_time: str | datetime | None = None) -> TemporalBounds:
    reference = parse_datetime(reference_time)
    observed = isoformat(reference)
    normalized = " ".join((text or "").split())
    lower = normalized.casefold()

    range_match = _RANGE_PATTERN.search(normalized)
    if range_match:
        start = parse_datetime(range_match.group("start"), default=reference)
        end = parse_datetime(range_match.group("end"), default=reference) + timedelta(days=1)
        return TemporalBounds(observed, isoformat(start), isoformat(end), "day", "explicit_range")

    since_match = _SINCE_PATTERN.search(normalized)
    if since_match:
        start = parse_datetime(since_match.group("date"), default=reference)
        return TemporalBounds(observed, isoformat(start), None, "day", "explicit_since")

    until_match = _UNTIL_PATTERN.search(normalized)
    if until_match:
        end = parse_datetime(until_match.group("date"), default=reference) + timedelta(days=1)
        return TemporalBounds(observed, observed, isoformat(end), "day", "explicit_until")

    ago_match = _AGO_PATTERN.search(normalized)
    if ago_match:
        start = _shift(reference, -int(ago_match.group("count")), ago_match.group("unit"))
        return TemporalBounds(observed, isoformat(start), None, _precision(ago_match.group("unit")), "relative_ago")

    in_match = _IN_PATTERN.search(normalized)
    if in_match:
        start = _shift(reference, int(in_match.group("count")), in_match.group("unit"))
        return TemporalBounds(observed, isoformat(start), None, _precision(in_match.group("unit")), "relative_future")

    relative = {
        "today": reference,
        "yesterday": reference - timedelta(days=1),
        "tomorrow": reference + timedelta(days=1),
        "last week": reference - timedelta(days=7),
        "next week": reference + timedelta(days=7),
        "last month": _shift_months(reference, -1),
        "next month": _shift_months(reference, 1),
        "last year": _shift_years(reference, -1),
        "next year": _shift_years(reference, 1),
    }
    for phrase, value in relative.items():
        if phrase in lower:
            precision = "day" if phrase in {"today", "yesterday", "tomorrow"} else phrase.split()[-1]
            return TemporalBounds(observed, isoformat(value), None, precision, f"relative_{phrase.replace(' ', '_')}")

    iso_match = _ISO_PATTERN.search(normalized)
    if iso_match:
        start = parse_datetime(iso_match.group(1), default=reference)
        return TemporalBounds(observed, isoformat(start), None, "day", "explicit_date")

    return TemporalBounds(observed, observed, None, "instant", "observation")


def _shift(value: datetime, count: int, unit: str) -> datetime:
    unit = unit.casefold()
    if unit == "day":
        return value + timedelta(days=count)
    if unit == "week":
        return value + timedelta(weeks=count)
    if unit == "month":
        return _shift_months(value, count)
    if unit == "year":
        return _shift_years(value, count)
    return value


def _shift_months(value: datetime, count: int) -> datetime:
    month_index = (value.year * 12 + value.month - 1) + count
    year, month_zero = divmod(month_index, 12)
    month = month_zero + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def _shift_years(value: datetime, count: int) -> datetime:
    year = value.year + count
    day = min(value.day, calendar.monthrange(year, value.month)[1])
    return value.replace(year=year, day=day)


def _precision(unit: str) -> str:
    return {"day": "day", "week": "week", "month": "month", "year": "year"}.get(unit.casefold(), "instant")


# ---------------------------------------------------------------------------
# Strict timestamps and intervals (AIVA profile)
#
# All stored times are UTC ISO-8601 strings ending in ``Z``. Validity is the
# half-open interval ``[valid_from, valid_to)``: a memory with
# ``valid_to == T`` is no longer valid at ``T``. A missing ``valid_from``
# means "since an unknown earlier time" and a missing ``valid_to`` means
# "open ended". Inputs without an offset are rejected at the service boundary
# rather than guessed; the original offset is kept separately as
# ``source_timezone`` so the local wall-clock meaning is not lost.
# ---------------------------------------------------------------------------

_STRICT_TIMESTAMP = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:[Zz]|[+-]\d{2}:?\d{2}))?$"
)
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)


CANONICAL_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def canonical_timestamp(value: str | datetime | None) -> str | None:
    """Fixed-precision UTC form used for every timestamp the AIVA store
    writes or compares (``YYYY-MM-DDTHH:MM:SS.ffffffZ``).

    ISO strings with and without fractional seconds do not sort correctly as
    text (``...:49Z`` sorts after ``...:49.5Z``); a single fixed width makes
    SQL string comparison match time order.
    """

    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    else:
        text = str(value).strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as exc:
            raise TemporalValidationError(f"not a valid timestamp: {str(value)[:40]!r}") from exc
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime(CANONICAL_FORMAT)


def canonical_now() -> str:
    return datetime.now(timezone.utc).strftime(CANONICAL_FORMAT)


def canonical_in(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).strftime(CANONICAL_FORMAT)


class TemporalValidationError(ValueError):
    """A timestamp or interval supplied by a caller is invalid."""

    code = "invalid_timestamp"

    def __init__(self, message: str, *, field: str | None = None):
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class ParsedTimestamp:
    utc: str
    source_timezone: str | None
    precision: str


def parse_timestamp_strict(value: Any, *, field: str = "timestamp", require_offset: bool = True) -> ParsedTimestamp:
    """Parse an ISO-8601 timestamp or date without silently defaulting.

    A date without a time (``2026-09-22``) has day precision and is anchored
    at 00:00 UTC. A date-time must carry an explicit offset or ``Z`` unless
    ``require_offset`` is false, in which case it is treated as UTC and the
    source timezone is recorded as ``unknown``.
    """

    if isinstance(value, datetime):
        if value.tzinfo is None:
            if require_offset:
                raise TemporalValidationError(f"{field} must include a timezone offset", field=field)
            value = value.replace(tzinfo=timezone.utc)
        return ParsedTimestamp(canonical_timestamp(value), _offset_name(value), "instant")
    if not isinstance(value, str) or not value.strip():
        raise TemporalValidationError(f"{field} must be a non-empty ISO-8601 string", field=field)
    text = value.strip()
    if not _STRICT_TIMESTAMP.match(text):
        raise TemporalValidationError(f"{field} is not a valid ISO-8601 timestamp: {text[:40]!r}", field=field)
    date_only = len(text) == 10
    has_offset = text[-1] in "Zz" or bool(re.search(r"[+-]\d{2}:?\d{2}$", text[10:]))
    if not date_only and not has_offset and require_offset:
        raise TemporalValidationError(f"{field} must include a timezone offset or Z", field=field)
    normalized = text[:-1] + "+00:00" if text[-1] in "Zz" else text
    normalized = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", normalized)
    try:
        parsed = datetime.fromisoformat(normalized.replace("t", "T"))
    except ValueError as exc:
        raise TemporalValidationError(f"{field} is not a real calendar time: {text[:40]!r}", field=field) from exc
    source_timezone = None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
        source_timezone = "unknown" if not date_only else None
    else:
        source_timezone = _offset_name(parsed)
    return ParsedTimestamp(canonical_timestamp(parsed), source_timezone, "day" if date_only else "instant")


def _offset_name(value: datetime) -> str | None:
    offset = value.utcoffset()
    if offset is None:
        return None
    minutes = int(offset.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    minutes = abs(minutes)
    return f"{sign}{minutes // 60:02d}:{minutes % 60:02d}"


def validate_interval(valid_from: str | None, valid_to: str | None) -> None:
    if valid_from and valid_to and parse_datetime(valid_to) <= parse_datetime(valid_from):
        raise TemporalValidationError("valid_to must be later than valid_from", field="valid_to")


def interval_contains(valid_from: str | None, valid_to: str | None, at: str | datetime) -> bool:
    moment = parse_datetime(at)
    if valid_from and parse_datetime(valid_from) > moment:
        return False
    if valid_to and parse_datetime(valid_to) <= moment:
        return False
    return True


def intervals_overlap(
    left_from: str | None, left_to: str | None, right_from: str | None, right_to: str | None
) -> bool:
    minimum = datetime.min.replace(tzinfo=timezone.utc)
    maximum = datetime.max.replace(tzinfo=timezone.utc)
    left_start = parse_datetime(left_from) if left_from else minimum
    left_end = parse_datetime(left_to) if left_to else maximum
    right_start = parse_datetime(right_from) if right_from else minimum
    right_end = parse_datetime(right_to) if right_to else maximum
    return left_start < right_end and right_start < left_end


@dataclass(frozen=True)
class QueryTimeRange:
    start: str
    end: str
    phrase: str
    precision: str


def resolve_query_time_range(text: str, reference_time: str | datetime | None = None) -> QueryTimeRange | None:
    """Resolve the first calendar reference in a question to a UTC range.

    Supports ``today``, ``yesterday``, ``last <weekday>``, ``on <weekday>``,
    ``this/last week``, ``this/last month``, ``N days ago``, ``in <month>``,
    and explicit ISO dates. Weekday references resolve to the most recent
    past occurrence strictly before the reference day for ``last``.
    """

    reference = parse_datetime(reference_time)
    day = reference.replace(hour=0, minute=0, second=0, microsecond=0)
    lower = " ".join((text or "").casefold().split())

    iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", lower)
    if iso:
        try:
            start = parse_datetime(iso.group(1) + "T00:00:00+00:00")
        except ValueError:
            start = None
        if start is not None:
            return QueryTimeRange(isoformat(start), isoformat(start + timedelta(days=1)), iso.group(1), "day")

    weekday = re.search(r"\b(?:(last|this past|past|on|this)\s+)?(" + "|".join(_WEEKDAYS) + r")\b", lower)
    if weekday:
        target = _WEEKDAYS.index(weekday.group(2))
        qualifier = weekday.group(1) or ""
        delta = (day.weekday() - target) % 7
        if qualifier in ("last", "this past", "past", "on", "") and delta == 0:
            delta = 7
        start = day - timedelta(days=delta)
        return QueryTimeRange(isoformat(start), isoformat(start + timedelta(days=1)), weekday.group(0), "day")

    if re.search(r"\btoday\b", lower):
        return QueryTimeRange(isoformat(day), isoformat(day + timedelta(days=1)), "today", "day")
    if re.search(r"\byesterday\b", lower):
        return QueryTimeRange(isoformat(day - timedelta(days=1)), isoformat(day), "yesterday", "day")
    ago = _AGO_PATTERN.search(lower)
    if ago:
        start = _shift(day, -int(ago.group("count")), ago.group("unit"))
        span = {"day": timedelta(days=1), "week": timedelta(weeks=1)}.get(ago.group("unit").casefold(), timedelta(days=31))
        return QueryTimeRange(isoformat(start), isoformat(start + span), ago.group(0), _precision(ago.group("unit")))
    week = re.search(r"\b(this|last)\s+week\b", lower)
    if week:
        start = day - timedelta(days=day.weekday())
        if week.group(1) == "last":
            start -= timedelta(days=7)
        return QueryTimeRange(isoformat(start), isoformat(start + timedelta(days=7)), week.group(0), "week")
    month_ref = re.search(r"\b(this|last)\s+month\b", lower)
    if month_ref:
        start = day.replace(day=1)
        if month_ref.group(1) == "last":
            start = _shift_months(start, -1)
        return QueryTimeRange(isoformat(start), isoformat(_shift_months(start, 1)), month_ref.group(0), "month")
    named_month = re.search(r"\bin\s+(" + "|".join(_MONTHS) + r")(?:\s+(\d{4}))?\b", lower)
    if named_month:
        month = _MONTHS.index(named_month.group(1)) + 1
        year = int(named_month.group(2)) if named_month.group(2) else reference.year
        if not named_month.group(2) and month > reference.month:
            year -= 1
        start = datetime(year, month, 1, tzinfo=timezone.utc)
        return QueryTimeRange(isoformat(start), isoformat(_shift_months(start, 1)), named_month.group(0), "month")
    return None
