"""Secret detection and redaction applied before durable storage.

Regex detection is defence in depth, not a guarantee: it recognises common
credential shapes (private keys, provider API keys, cloud access keys, bearer
tokens, JWTs, ``password=...`` assignments, and Luhn-valid card numbers). A
secret that does not look like any of these can still reach storage, so
callers must not rely on this module as their only control.

Findings never contain the secret text itself; only its kind and offsets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

REDACTION_TEMPLATE = "[REDACTED:{kind}]"

_PATTERNS: tuple[tuple[str, re.Pattern[str], str | None], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY(?: BLOCK)?-----"
            r"[\s\S]*?(?:-----END (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY(?: BLOCK)?-----|\Z)"
        ),
        None,
    ),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"), None),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}"), None),
    ("aws_access_key_id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), None),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b"), None),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"), None),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), None),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"), None),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), None),
    ("bearer_token", re.compile(r"(?i)\b(?:authorization\s*:\s*)?bearer\s+(?P<secret>[A-Za-z0-9._~+/=-]{16,})"), "secret"),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:api[_ -]?key|secret(?:[_ -]?key)?|client[_ -]?secret|password|passwd|pwd|passphrase|"
            r"access[_ -]?token|auth[_ -]?token|private[_ -]?key|aws_secret_access_key)\b\s*(?:is\s+|[:=]\s*)"
            r"[\"']?(?P<secret>[^\s\"',;]{4,})"
        ),
        "secret",
    ),
)
_CARD_CANDIDATE = re.compile(r"(?<![\d-])(?:\d[ -]?){13,19}(?![\d-])")


def _luhn_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


@dataclass(frozen=True)
class SecretFinding:
    kind: str
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "start": self.start, "end": self.end}


@dataclass
class RedactionResult:
    text: str
    findings: list[SecretFinding] = field(default_factory=list)

    @property
    def redacted(self) -> bool:
        return bool(self.findings)

    def kinds(self) -> list[str]:
        return sorted({item.kind for item in self.findings})

    def to_dict(self) -> dict[str, Any]:
        """Content-free description of what was removed."""

        return {"redacted": self.redacted, "kinds": self.kinds(), "count": len(self.findings)}


def find_secrets(text: str) -> list[SecretFinding]:
    """Return non-overlapping secret findings in ``text`` (original offsets)."""

    findings: list[SecretFinding] = []
    for kind, pattern, group in _PATTERNS:
        for match in pattern.finditer(text):
            start, end = (match.start(group), match.end(group)) if group else (match.start(), match.end())
            if start < end:
                findings.append(SecretFinding(kind, start, end))
    for match in _CARD_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_valid(digits) and len(set(digits)) > 2:
            findings.append(SecretFinding("payment_card", match.start(), match.end()))
    findings.sort(key=lambda item: (item.start, -(item.end - item.start)))
    merged: list[SecretFinding] = []
    for finding in findings:
        if merged and finding.start < merged[-1].end:
            previous = merged[-1]
            if finding.end > previous.end:
                merged[-1] = SecretFinding(previous.kind, previous.start, finding.end)
            continue
        merged.append(finding)
    return merged


def contains_secret(text: str) -> bool:
    return bool(find_secrets(text or ""))


def redact_secrets(text: str) -> RedactionResult:
    """Replace every detected secret with ``[REDACTED:<kind>]``.

    The returned findings refer to offsets in the *original* text so that
    callers can report what was removed without keeping the secret.
    """

    findings = find_secrets(text or "")
    if not findings:
        return RedactionResult(text=text or "", findings=[])
    parts: list[str] = []
    cursor = 0
    for finding in findings:
        parts.append(text[cursor : finding.start])
        parts.append(REDACTION_TEMPLATE.format(kind=finding.kind))
        cursor = finding.end
    parts.append(text[cursor:])
    return RedactionResult(text="".join(parts), findings=findings)
