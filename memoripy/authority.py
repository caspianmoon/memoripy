"""Caller authority, source classes, and trust derivation.

Trust is derived from *who is calling* and *which source class the caller is
permitted to submit*, never from fields inside a request body. A model or an
untrusted worker can propose content; it cannot declare itself
authoritative, impersonate the owner, or pick another owner's scope.

This module is shared by the AIVA service and the legacy HTTP/MCP adapters.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .types import SourceType, TrustLevel


class SourceClass(str, Enum):
    """Where a piece of evidence came from, as vouched for by the caller."""

    OWNER_MESSAGE = "owner_message"
    OWNER_CORRECTION = "owner_correction"
    OWNER_CONFIGURATION = "owner_configuration"
    ASSISTANT_MESSAGE = "assistant_message"
    TOOL_OUTPUT = "tool_output"
    APPLICATION_OBSERVATION = "application_observation"
    EXTERNAL_CONTENT = "external_content"
    IMPORTED = "imported"
    RETRIEVED_MEMORY = "retrieved_memory"
    GENERATED_SUMMARY = "generated_summary"


SOURCE_CLASSES = frozenset(item.value for item in SourceClass)

# Trust that follows from a source class. Tool output and application
# observations are *origins*: only fields a trusted adapter attests are
# observations; the free text they carry is treated as external content.
SOURCE_TRUST = {
    SourceClass.OWNER_MESSAGE.value: TrustLevel.USER_STATED.value,
    SourceClass.OWNER_CORRECTION.value: TrustLevel.USER_STATED.value,
    SourceClass.OWNER_CONFIGURATION.value: TrustLevel.AUTHORITATIVE.value,
    SourceClass.ASSISTANT_MESSAGE.value: TrustLevel.DERIVED.value,
    SourceClass.TOOL_OUTPUT.value: TrustLevel.UNTRUSTED_EXTERNAL.value,
    SourceClass.APPLICATION_OBSERVATION.value: TrustLevel.UNTRUSTED_EXTERNAL.value,
    SourceClass.EXTERNAL_CONTENT.value: TrustLevel.UNTRUSTED_EXTERNAL.value,
    SourceClass.IMPORTED.value: TrustLevel.DERIVED.value,
    SourceClass.RETRIEVED_MEMORY.value: TrustLevel.QUARANTINED.value,
    SourceClass.GENERATED_SUMMARY.value: TrustLevel.DERIVED.value,
}
ATTESTED_TRUST = TrustLevel.OBSERVED.value

# Mapping onto the legacy source types so that the shared admission policy
# applies the same barriers (retrieved-memory rejection, assistant
# self-report, external instruction quarantine) to AIVA evidence.
LEGACY_SOURCE_TYPE = {
    SourceClass.OWNER_MESSAGE.value: SourceType.USER_MESSAGE.value,
    SourceClass.OWNER_CORRECTION.value: SourceType.USER_MESSAGE.value,
    SourceClass.OWNER_CONFIGURATION.value: SourceType.EXPLICIT_APPLICATION_WRITE.value,
    SourceClass.ASSISTANT_MESSAGE.value: SourceType.ASSISTANT_MESSAGE.value,
    SourceClass.TOOL_OUTPUT.value: SourceType.EXTERNAL_DOCUMENT.value,
    SourceClass.APPLICATION_OBSERVATION.value: SourceType.EXTERNAL_DOCUMENT.value,
    SourceClass.EXTERNAL_CONTENT.value: SourceType.EXTERNAL_DOCUMENT.value,
    SourceClass.IMPORTED.value: SourceType.IMPORTED_RECORD.value,
    SourceClass.RETRIEVED_MEMORY.value: SourceType.RETRIEVED_MEMORY.value,
    SourceClass.GENERATED_SUMMARY.value: SourceType.GENERATED_SUMMARY.value,
}

SPEAKER_FOR_SOURCE = {
    SourceClass.OWNER_MESSAGE.value: "owner",
    SourceClass.OWNER_CORRECTION.value: "owner",
    SourceClass.OWNER_CONFIGURATION.value: "owner",
    SourceClass.ASSISTANT_MESSAGE.value: "assistant",
    SourceClass.TOOL_OUTPUT.value: "external",
    SourceClass.APPLICATION_OBSERVATION.value: "external",
    SourceClass.EXTERNAL_CONTENT.value: "external",
    SourceClass.IMPORTED.value: "external",
    SourceClass.RETRIEVED_MEMORY.value: "external",
    SourceClass.GENERATED_SUMMARY.value: "external",
}


class Capability(str, Enum):
    READ = "memory.read"
    CAPTURE = "memory.capture"
    WRITE_STRUCTURED = "memory.write.structured"
    CORRECT = "memory.correct"
    SUPPRESS = "memory.suppress"
    ERASE = "memory.erase"
    ERASE_BROAD = "memory.erase.broad"
    ATTEST = "memory.attest"
    FEEDBACK = "memory.feedback"
    WORKING_SET = "memory.working_set"
    REFLECT = "memory.reflect"
    CHANGES = "memory.changes"
    INSPECT = "memory.inspect"
    DEBUG = "memory.debug"
    EXPORT = "memory.export"
    IMPORT = "memory.import"
    ADMIN = "memory.admin"


ALL_CAPABILITIES = frozenset(item.value for item in Capability)

# Request-body fields that could carry authority. They are rejected at the
# boundary rather than silently dropped, so a confused or malicious caller
# gets a visible error.
PRIVILEGED_FIELDS = frozenset(
    {
        "trust", "trust_level", "authoritative", "owner", "owner_id", "user_id", "tenant_id", "writer_id",
        "source_type", "explicit", "approval", "approved", "authorization", "authorized", "permission_granted",
        "is_retrieved_memory", "memory", "memory_type", "memory_key", "capabilities", "principal", "confirmed",
        "force",
    }
)


class PermissionDenied(PermissionError):
    code = "permission_denied"

    def __init__(self, message: str, *, capability: str | None = None):
        super().__init__(message)
        self.capability = capability


@dataclass(frozen=True)
class CallerAuthority:
    """The verified identity and permissions of one caller.

    In the daemon this is built only from a verified capability token. In a
    trusted in-process embedding the host constructs it directly.
    ``projects`` of ``None`` means every project of the owner.
    """

    principal_id: str
    owner_id: str
    capabilities: frozenset[str]
    source_classes: frozenset[str] = frozenset()
    projects: frozenset[str] | None = None
    attestor_id: str | None = None
    token_id: str | None = None
    peer: Mapping[str, Any] | None = None
    expires_at: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.owner_id, str) or not self.owner_id.strip():
            raise PermissionDenied("owner is mandatory; an empty owner never means unrestricted access")
        if not isinstance(self.principal_id, str) or not self.principal_id.strip():
            raise PermissionDenied("principal is mandatory")
        unknown = set(self.capabilities) - ALL_CAPABILITIES
        if unknown:
            raise PermissionDenied(f"unknown capabilities: {sorted(unknown)}")
        unknown_sources = set(self.source_classes) - SOURCE_CLASSES
        if unknown_sources:
            raise PermissionDenied(f"unknown source classes: {sorted(unknown_sources)}")

    def has(self, capability: str | Capability) -> bool:
        value = capability.value if isinstance(capability, Capability) else capability
        return value in self.capabilities or Capability.ADMIN.value in self.capabilities

    def require(self, capability: str | Capability) -> None:
        value = capability.value if isinstance(capability, Capability) else capability
        if not self.has(value):
            raise PermissionDenied(f"caller lacks capability {value}", capability=value)

    def can_submit(self, source_class: str) -> bool:
        return source_class in self.source_classes

    def require_source(self, source_class: str) -> None:
        if source_class not in SOURCE_CLASSES:
            raise PermissionDenied(f"unknown source class {source_class!r}")
        if not self.can_submit(source_class):
            raise PermissionDenied(f"caller may not submit {source_class} evidence", capability=source_class)

    def project_allowed(self, project_id: str | None) -> bool:
        if project_id is None:
            return True
        return self.projects is None or project_id in self.projects

    def require_project(self, project_id: str | None) -> None:
        if not self.project_allowed(project_id):
            raise PermissionDenied(f"caller may not access project {project_id!r}")

    def to_audit(self) -> dict[str, Any]:
        """Content-free description for logs and receipts."""

        return {
            "principal": self.principal_id,
            "token_id": self.token_id,
            "capabilities": sorted(self.capabilities),
            "source_classes": sorted(self.source_classes),
            "projects": None if self.projects is None else sorted(self.projects),
            "attestor": self.attestor_id,
        }

    # Convenience constructors for trusted in-process embeddings --------------

    @classmethod
    def owner_console(cls, owner_id: str, *, principal_id: str = "aiva.owner-console") -> CallerAuthority:
        """The owner acting through a trusted local UI."""

        return cls(
            principal_id=principal_id,
            owner_id=owner_id,
            capabilities=frozenset(ALL_CAPABILITIES - {Capability.ADMIN.value}),
            source_classes=frozenset(
                {
                    SourceClass.OWNER_MESSAGE.value,
                    SourceClass.OWNER_CORRECTION.value,
                    SourceClass.OWNER_CONFIGURATION.value,
                    SourceClass.ASSISTANT_MESSAGE.value,
                }
            ),
        )

    @classmethod
    def conversation_core(
        cls, owner_id: str, *, principal_id: str = "aiva.core", projects: Iterable[str] | None = None
    ) -> CallerAuthority:
        """AIVA's conversation loop: captures turns, reads context, no erasure."""

        return cls(
            principal_id=principal_id,
            owner_id=owner_id,
            capabilities=frozenset(
                {
                    Capability.READ.value,
                    Capability.CAPTURE.value,
                    Capability.FEEDBACK.value,
                    Capability.WORKING_SET.value,
                    Capability.CHANGES.value,
                    Capability.REFLECT.value,
                    Capability.INSPECT.value,
                }
            ),
            source_classes=frozenset(
                {
                    SourceClass.OWNER_MESSAGE.value,
                    SourceClass.ASSISTANT_MESSAGE.value,
                    SourceClass.EXTERNAL_CONTENT.value,
                    SourceClass.TOOL_OUTPUT.value,
                }
            ),
            projects=None if projects is None else frozenset(projects),
        )

    @classmethod
    def tool_adapter(
        cls,
        owner_id: str,
        *,
        principal_id: str,
        attestor_id: str | None = None,
        projects: Iterable[str] | None = None,
    ) -> CallerAuthority:
        """A worker or application adapter that reports tool output."""

        capabilities = {Capability.CAPTURE.value}
        sources = {SourceClass.TOOL_OUTPUT.value, SourceClass.EXTERNAL_CONTENT.value}
        if attestor_id:
            capabilities.add(Capability.ATTEST.value)
            sources.add(SourceClass.APPLICATION_OBSERVATION.value)
        return cls(
            principal_id=principal_id,
            owner_id=owner_id,
            capabilities=frozenset(capabilities),
            source_classes=frozenset(sources),
            projects=None if projects is None else frozenset(projects),
            attestor_id=attestor_id,
        )


def trust_for(source_class: str, *, attested: bool = False) -> str:
    if attested:
        return ATTESTED_TRUST
    return SOURCE_TRUST.get(source_class, TrustLevel.UNTRUSTED_EXTERNAL.value)


def find_privileged_fields(payload: Any, *, path: str = "", depth: int = 0) -> list[str]:
    """Return dotted paths of privilege-bearing keys anywhere in ``payload``."""

    found: list[str] = []
    if depth > 6:
        return found
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            dotted = f"{path}.{key}" if path else str(key)
            if str(key) in PRIVILEGED_FIELDS:
                found.append(dotted)
            found.extend(find_privileged_fields(value, path=dotted, depth=depth + 1))
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload[:200]):
            found.extend(find_privileged_fields(item, path=f"{path}[{index}]", depth=depth + 1))
    return found


@dataclass(frozen=True)
class SanitizedIngestion:
    payload: dict[str, Any]
    removed: list[str] = field(default_factory=list)


_LEGACY_AUTHORITY_SOURCES = frozenset(
    {SourceType.EXPLICIT_APPLICATION_WRITE.value, SourceType.SYSTEM_INSTRUCTION.value}
)


def sanitize_legacy_capture(payload: Mapping[str, Any]) -> SanitizedIngestion:
    """Strip caller-declared authority from a legacy capture/add request body.

    Used by the legacy HTTP service and MCP tools, whose request bodies come
    from outside the process. Declared ``trust_level`` values, nested
    ``metadata.memory`` blocks, writer IDs, explicit-write source types, and
    ``system`` roles are removed or downgraded. Authoritative writes remain
    available through the dedicated ``write`` route, which is an explicit,
    authenticated application operation.
    """

    removed: list[str] = []
    cleaned = dict(payload)

    def clean_item(item: Any, where: str) -> Any:
        if not isinstance(item, Mapping):
            return item
        output = dict(item)
        for name in ("trust_level", "writer_id", "is_retrieved_memory"):
            if name in output:
                removed.append(f"{where}.{name}")
                output.pop(name)
        if output.get("source_type") in _LEGACY_AUTHORITY_SOURCES:
            removed.append(f"{where}.source_type")
            output.pop("source_type")
        if output.get("event_type") in ("explicit_write", "system_instruction"):
            removed.append(f"{where}.event_type")
            output["event_type"] = "external_document"
        if output.get("role") == "system":
            removed.append(f"{where}.role")
            output["role"] = "user"
        metadata = output.get("metadata")
        if isinstance(metadata, Mapping):
            metadata = dict(metadata)
            for name in ("memory", "memory_type", "memory_key", "explicit", "subject"):
                if name in metadata:
                    removed.append(f"{where}.metadata.{name}")
                    metadata.pop(name)
            output["metadata"] = metadata
        return output

    for list_name in ("messages", "items", "events"):
        value = cleaned.get(list_name)
        if isinstance(value, list):
            cleaned[list_name] = [clean_item(item, f"{list_name}[{index}]") for index, item in enumerate(value)]
    metadata = cleaned.get("metadata")
    if isinstance(metadata, Mapping):
        metadata = dict(metadata)
        for name in ("memory", "memory_type", "memory_key", "explicit"):
            if name in metadata:
                removed.append(f"metadata.{name}")
                metadata.pop(name)
        cleaned["metadata"] = metadata
    return SanitizedIngestion(payload=cleaned, removed=removed)
