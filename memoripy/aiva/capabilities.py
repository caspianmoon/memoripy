"""Broker-issued capability tokens for the memory daemon.

AIVA's broker (the component that decides which processes may use memory)
mints tokens with a key it shares only with ``aiva-memoryd``. A token binds:
the principal, the owner, the capabilities, the source classes the caller may
submit, the projects it may read, an optional attestor identity, an expiry,
and optionally the peer UID of the connecting process.

The owner is always taken from a verified token, never from request
parameters. Peer UID alone is never treated as authentication: a malicious
process running as the same UID could connect to the socket, so it still
needs a valid token, and deployments must keep untrusted workers away from
the socket, the broker key, and the store directory (see
``docs/aiva/threat-model.md``).

Format: ``amc1.<base64url(claims JSON)>.<base64url(HMAC-SHA256)>``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import stat
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..authority import CallerAuthority, PermissionDenied
from .schema import CAPABILITY_CLAIMS, SchemaValidationError, validate

TOKEN_PREFIX = "amc1"
AUDIENCE = "aiva-memoryd"
KEY_BYTES = 32


class TokenError(PermissionDenied):
    code = "permission_denied"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def create_key(path: str | Path) -> Path:
    """Create a broker key readable only by its owner (mode 0600)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(descriptor, secrets.token_bytes(KEY_BYTES))
    finally:
        os.close(descriptor)
    return target


def load_key(path: str | Path, *, allow_group_read: bool = False) -> bytes:
    """Load the broker key, refusing files other users could read."""

    target = Path(path)
    info = target.stat()
    mode = stat.S_IMODE(info.st_mode)
    forbidden = 0o007 | (0 if allow_group_read else 0o070)
    if mode & forbidden:
        raise TokenError(f"broker key {target} is accessible to other users (mode {oct(mode)})")
    data = target.read_bytes()
    if len(data) < KEY_BYTES:
        raise TokenError("broker key is too short")
    return data


def issue_token(
    key: bytes,
    *,
    principal: str,
    owner: str,
    capabilities: Iterable[str],
    source_classes: Iterable[str] = (),
    projects: Iterable[str] | None = None,
    attestor: str | None = None,
    ttl_seconds: int = 3600,
    peer_uid: int | None = None,
    now: int | None = None,
) -> str:
    issued = int(now if now is not None else time.time())
    claims = {
        "v": 1,
        "sub": principal,
        "own": owner,
        "caps": sorted(set(capabilities)),
        "src": sorted(set(source_classes)),
        "prj": None if projects is None else sorted(set(projects)),
        "att": attestor,
        "uid": peer_uid,
        "iat": issued,
        "exp": issued + int(ttl_seconds),
        "jti": secrets.token_hex(12),
        "aud": AUDIENCE,
    }
    validate(claims, CAPABILITY_CLAIMS)
    # Building the authority validates capability and source-class names.
    _authority_from_claims(claims, peer=None)
    payload = _b64(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    signature = hmac.new(key, f"{TOKEN_PREFIX}.{payload}".encode("ascii"), hashlib.sha256).digest()
    return f"{TOKEN_PREFIX}.{payload}.{_b64(signature)}"


def verify_token(
    key: bytes,
    token: str,
    *,
    peer: dict[str, Any] | None = None,
    now: int | None = None,
    revoked: Iterable[str] = (),
) -> CallerAuthority:
    if not isinstance(token, str) or token.count(".") != 2:
        raise TokenError("malformed capability token")
    prefix, payload, signature = token.split(".")
    if prefix != TOKEN_PREFIX:
        raise TokenError("unsupported capability token version")
    expected = hmac.new(key, f"{prefix}.{payload}".encode("ascii"), hashlib.sha256).digest()
    try:
        supplied = _unb64(signature)
        claims = json.loads(_unb64(payload))
    except (ValueError, TypeError) as exc:
        raise TokenError("malformed capability token") from exc
    if not hmac.compare_digest(expected, supplied):
        raise TokenError("capability token signature is invalid")
    try:
        validate(claims, CAPABILITY_CLAIMS)
    except SchemaValidationError as exc:
        raise TokenError(f"capability token claims are invalid: {exc}") from exc
    moment = int(now if now is not None else time.time())
    if claims["exp"] <= moment:
        raise TokenError("capability token expired")
    if claims["iat"] > moment + 60:
        raise TokenError("capability token issued in the future")
    if claims["jti"] in set(revoked):
        raise TokenError("capability token was revoked")
    if claims.get("uid") is not None:
        peer_uid = (peer or {}).get("uid")
        if peer_uid is None or int(peer_uid) != int(claims["uid"]):
            raise TokenError("capability token is bound to a different peer UID")
    return _authority_from_claims(claims, peer=peer)


def _authority_from_claims(claims: dict[str, Any], *, peer: dict[str, Any] | None) -> CallerAuthority:
    return CallerAuthority(
        principal_id=claims["sub"],
        owner_id=claims["own"],
        capabilities=frozenset(claims["caps"]),
        source_classes=frozenset(claims["src"]),
        projects=None if claims.get("prj") is None else frozenset(claims["prj"]),
        attestor_id=claims.get("att"),
        token_id=claims["jti"],
        peer=dict(peer) if peer else None,
        expires_at=float(claims["exp"]),
    )


# Reference capability profiles for AIVA components. The broker decides which
# profile each process receives; these are conveniences, not policy.
PROFILES: dict[str, dict[str, Any]] = {
    "conversation-core": {
        "capabilities": ["memory.read", "memory.capture", "memory.feedback", "memory.working_set", "memory.changes", "memory.reflect", "memory.inspect"],
        "source_classes": ["owner_message", "assistant_message", "external_content", "tool_output"],
    },
    "owner-console": {
        "capabilities": [
            "memory.read", "memory.capture", "memory.write.structured", "memory.correct", "memory.suppress", "memory.erase",
            "memory.erase.broad", "memory.feedback", "memory.working_set", "memory.reflect", "memory.changes", "memory.inspect",
            "memory.export",
        ],
        "source_classes": ["owner_message", "owner_correction", "owner_configuration", "assistant_message"],
    },
    "tool-worker": {"capabilities": ["memory.capture"], "source_classes": ["tool_output", "external_content"]},
    "app-adapter": {
        "capabilities": ["memory.capture", "memory.attest"],
        "source_classes": ["tool_output", "external_content", "application_observation"],
    },
    "admin": {"capabilities": ["memory.admin"], "source_classes": []},
}
