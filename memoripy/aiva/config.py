"""AIVA profile configuration: budgets, retention, workers, and boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..authority import SourceClass
from ..repositories.sqlite import SQLiteStoreConfig

# Lower numbers run first. An explicit owner correction must never wait
# behind a slow background extraction.
JOB_PRIORITY = {
    SourceClass.OWNER_CORRECTION.value: 0,
    SourceClass.OWNER_CONFIGURATION.value: 0,
    SourceClass.OWNER_MESSAGE.value: 10,
    SourceClass.APPLICATION_OBSERVATION.value: 20,
    SourceClass.ASSISTANT_MESSAGE.value: 20,
    SourceClass.TOOL_OUTPUT.value: 30,
    SourceClass.EXTERNAL_CONTENT.value: 30,
    SourceClass.IMPORTED.value: 40,
    SourceClass.GENERATED_SUMMARY.value: 40,
    SourceClass.RETRIEVED_MEMORY.value: 90,
}
REFLECT_PRIORITY = 60
EMBED_PRIORITY = 50
MAINTENANCE_PRIORITY = 80


@dataclass
class ReflectionConfig:
    enabled: bool = True
    # Run a bounded reflection when a verified outcome arrives.
    on_outcome: bool = True
    # Idle maintenance is off unless the host configures it explicitly.
    idle_after_seconds: int | None = None
    max_items: int = 200
    # Each touched (method) group is re-evaluated from at most this many of
    # its most recent attempts.
    max_attempts_per_method: int = 500
    budget_ms: int = 500
    # Promotion thresholds (see docs/aiva/memory-semantics.md).
    supported_min_distinct_tasks: int = 2
    deprecate_after_failures: int = 2


@dataclass
class AivaConfig:
    store: SQLiteStoreConfig = field(default_factory=SQLiteStoreConfig)
    max_events_per_capture: int = 64
    max_evidence_chars: int = 20000
    # "redact" stores evidence with secrets replaced; "reject" refuses it.
    secrets_policy: str = "redact"
    episode_idle_gap_seconds: int = 7200
    job_lease_seconds: float = 60.0
    job_max_attempts: int = 5
    job_retry_backoff_seconds: float = 2.0
    # Background worker threads. 0 means callers drive jobs with
    # ``AivaMemory.process_pending`` (tests, CLI, single-threaded embeddings).
    workers: int = 0
    assisted_source_classes: frozenset[str] = frozenset(
        {SourceClass.OWNER_MESSAGE.value, SourceClass.EXTERNAL_CONTENT.value, SourceClass.TOOL_OUTPUT.value}
    )
    assisted_neighbors: int = 3
    telemetry_queue_size: int = 1024
    context_cache_size: int = 256
    default_context_tokens: int = 1200
    token_safety_margin: float = 0.15
    lane_limit: int = 50
    rrf_k: int = 60
    semantic_relevance_floor: float = 0.35
    coverage_target: float = 1.0
    min_relevant_results: int = 1
    other_project_expansion: bool = True
    # Coding-agent profile: a memory captured inside a project, with no
    # explicit "for this project" / "from now on" phrase, belongs to that
    # project unless its kind is about the owner as a person.
    origin_project_scope: bool = False
    personal_kinds: frozenset[str] = frozenset({"preference", "profile_attribute", "identity"})
    # When a model extracts memories, also keep the deterministic parser's
    # output for the same evidence. Chat transcripts full of task requests
    # read better with the model alone.
    parser_with_model: bool = True
    # Kinds whose model-named key is one attribute with one current value
    # ("database", "deploy_process"): a newer value supersedes the older one.
    assisted_single_valued_kinds: frozenset[str] = frozenset()
    reflection: ReflectionConfig = field(default_factory=ReflectionConfig)
    erasure_preview_ttl_seconds: int = 900
    # Copies outside the memory boundary that erasure cannot reach, declared
    # by the operator (VM snapshots, provider retention, sync services).
    external_retention: tuple[dict[str, Any], ...] = ()
    backup_retention: int = 5
    working_set_default_ttl_seconds: int = 86400
    index_log_retention: int = 50000
    # Finished and cancelled jobs are deleted after this many days.
    job_retention_days: int = 7

    def __post_init__(self) -> None:
        if self.secrets_policy not in ("redact", "reject"):
            raise ValueError("secrets_policy must be 'redact' or 'reject'")
        if not 0 <= self.token_safety_margin < 1:
            raise ValueError("token_safety_margin must be in [0, 1)")

    def describe(self) -> dict[str, Any]:
        return {
            "sqlite_policy": self.store.sqlite_policy,
            "synchronous": self.store.synchronous,
            "secrets_policy": self.secrets_policy,
            "workers": self.workers,
            "lane_limit": self.lane_limit,
            "semantic_relevance_floor": self.semantic_relevance_floor,
            "coverage_target": self.coverage_target,
            "other_project_expansion": self.other_project_expansion,
            "origin_project_scope": self.origin_project_scope,
            "reflection": {
                "enabled": self.reflection.enabled,
                "on_outcome": self.reflection.on_outcome,
                "idle_after_seconds": self.reflection.idle_after_seconds,
            },
            "external_retention": [dict(item) for item in self.external_retention],
        }
