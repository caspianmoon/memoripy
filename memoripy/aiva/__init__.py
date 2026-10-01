"""Memoripy AIVA profile: memory for the AIVA operating system.

``AivaMemory`` is a typed facade and configuration over the shared Memoripy
core (semantics, admission, reconciliation, retrieval fusion) with an
incremental SQLite store. It is a memory component, not an agent runtime:
it never runs the conversation, schedules tasks, sends messages, or executes
OS actions.
"""

from ..authority import CallerAuthority, Capability, SourceClass
from .config import AivaConfig, ReflectionConfig
from .contracts import (
    API_VERSION,
    AivaError,
    ApplicabilityUpdate,
    CaptureEvent,
    CaptureRequest,
    ContextRequest,
    CorrectionRequest,
    ErasePreviewRequest,
    ErrorCode,
    FeedbackRequest,
    Origin,
    RecallRequest,
    ReflectRequest,
    SuppressRequest,
    WorkingSetUpdate,
)
from .facade import AivaMemory, AivaSession
from .providers import (
    EmbeddingProvider,
    ExtractionProvider,
    HashingEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleExtractionProvider,
    ProviderError,
    ProviderIdentity,
    ProviderSet,
    ReflectionProvider,
)

__all__ = [
    "API_VERSION",
    "AivaConfig",
    "AivaError",
    "AivaMemory",
    "AivaSession",
    "ApplicabilityUpdate",
    "CallerAuthority",
    "Capability",
    "CaptureEvent",
    "CaptureRequest",
    "ContextRequest",
    "CorrectionRequest",
    "EmbeddingProvider",
    "ErasePreviewRequest",
    "ErrorCode",
    "ExtractionProvider",
    "FeedbackRequest",
    "HashingEmbeddingProvider",
    "OpenAICompatibleEmbeddingProvider",
    "OpenAICompatibleExtractionProvider",
    "Origin",
    "ProviderError",
    "ProviderIdentity",
    "ProviderSet",
    "RecallRequest",
    "ReflectRequest",
    "ReflectionProvider",
    "ReflectionConfig",
    "SourceClass",
    "SuppressRequest",
    "WorkingSetUpdate",
]
