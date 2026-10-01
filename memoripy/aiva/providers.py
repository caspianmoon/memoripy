"""Memory-only provider adapters.

AIVA owns model selection. It hands Memoripy narrow adapters that are used
only for memory jobs: extraction, embeddings, and reflection. Every adapter
declares its identity; switching the reasoning (extraction/reflection) model
does not require re-embedding, while changing the embedding identity starts
a new embedding generation.

There is no silent fallback: a provider that fails raises
:class:`ProviderError`, the job is retried or deferred, and the store reports
the degraded state. Nothing here downloads models or opens network
connections unless the host constructs a network adapter explicitly.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib import error as urlerror
from urllib import request as urlrequest

from ..utils import hashed_embedding


class ProviderError(RuntimeError):
    """A provider call failed. Callers must not substitute another provider."""

    code = "provider_unavailable"


@dataclass(frozen=True)
class ProviderIdentity:
    provider: str
    model: str
    version: str | None = None
    locality: str = "local"

    def to_dict(self) -> dict[str, Any]:
        return {"provider": self.provider, "model": self.model, "version": self.version, "locality": self.locality}


class ExtractionProvider(Protocol):
    identity: ProviderIdentity

    def extract_memories(self, envelope: dict[str, Any]) -> Any:
        """Return JSON-like model output for :class:`AssistedMemoryExtractor`."""


class EmbeddingProvider(Protocol):
    identity: ProviderIdentity
    dimensions: int
    normalization: str
    metric: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class ReflectionProvider(Protocol):
    identity: ProviderIdentity

    def reflect(self, envelope: dict[str, Any]) -> Any:
        ...


@dataclass
class ProviderSet:
    extraction: ExtractionProvider | None = None
    embedding: EmbeddingProvider | None = None
    reflection: ReflectionProvider | None = None
    # Relevance floor for the configured embedding space. Cosine similarity
    # distributions differ between models, so the floor travels with them.
    semantic_relevance_floor: float | None = None
    status: dict[str, str] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        def entry(provider: Any) -> dict[str, Any] | None:
            if provider is None:
                return None
            payload = provider.identity.to_dict()
            if hasattr(provider, "dimensions"):
                payload.update(
                    {
                        "dimensions": provider.dimensions,
                        "normalization": getattr(provider, "normalization", "unit"),
                        "metric": getattr(provider, "metric", "cosine"),
                    }
                )
            return payload

        return {
            "extraction": entry(self.extraction),
            "embedding": entry(self.embedding),
            "reflection": entry(self.reflection),
            "status": dict(self.status),
        }


def identity_of(provider: Any) -> dict[str, Any] | None:
    """The declared identity of a provider, recorded with what it produced."""

    if provider is None:
        return None
    identity = getattr(provider, "identity", None)
    return identity.to_dict() if isinstance(identity, ProviderIdentity) else {"provider": "undeclared", "class": type(provider).__name__}


def validate_vectors(vectors: Any, *, count: int, dimensions: int) -> list[list[float]]:
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ProviderError("embedding provider returned the wrong number of vectors")
    output = []
    for vector in vectors:
        if not isinstance(vector, (list, tuple)) or len(vector) != dimensions:
            raise ProviderError("embedding provider returned a vector with the wrong dimensions")
        values = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in values):
            raise ProviderError("embedding provider returned non-finite values")
        output.append(values)
    return output


def normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


class HashingEmbeddingProvider:
    """Deterministic, offline lexical-hash embedding space.

    It is a weak semantic signal (character n-grams and tokens), but it is a
    real, stable, clearly-labelled space. Use it only when the operator
    chooses offline lexical-hash semantics; it is never substituted for a
    neural provider that failed.
    """

    normalization = "unit"
    metric = "cosine"

    def __init__(self, dimensions: int = 256):
        self.dimensions = int(dimensions)
        self.identity = ProviderIdentity("memoripy", f"hashing-v1-{self.dimensions}", "1", "local")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [hashed_embedding(text, dimensions=self.dimensions) for text in texts]


class OpenAICompatibleEmbeddingProvider:
    """Embeddings from an OpenAI-compatible HTTP endpoint chosen by the owner.

    The endpoint is used only when the host constructs this adapter; there
    is no default endpoint and no fallback.
    """

    normalization = "unit"
    metric = "cosine"

    def __init__(self, *, base_url: str, model: str, dimensions: int, api_key: str | None = None, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimensions = int(dimensions)
        self.api_key = api_key
        self.timeout = timeout
        locality = "local" if self.base_url.startswith(("http://127.0.0.1", "http://localhost")) else "remote"
        self.identity = ProviderIdentity("openai-compatible", model, None, locality)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        payload = _post_json(
            f"{self.base_url}/embeddings",
            {"model": self.model, "input": list(texts)},
            self.api_key,
            self.timeout,
        )
        data = payload.get("data")
        if not isinstance(data, list):
            raise ProviderError("embedding endpoint returned no data")
        vectors = [item.get("embedding") for item in sorted(data, key=lambda item: item.get("index", 0))]
        return [normalize(vector) for vector in validate_vectors(vectors, count=len(texts), dimensions=self.dimensions)]


class OpenAICompatibleExtractionProvider:
    """Chat-completions based extraction for memory jobs only."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        json_mode: bool = True,
        request_options: dict[str, Any] | None = None,
    ):
        """``json_mode`` asks the endpoint for a JSON object response.
        ``request_options`` are merged into every request body, for
        provider-specific settings the operator chooses (for example
        ``{"reasoning_effort": "none"}`` to turn off a model's thinking
        output). They cannot override the model, messages, or temperature."""

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.json_mode = json_mode
        self.request_options = {
            key: value for key, value in (request_options or {}).items() if key not in ("model", "messages", "temperature")
        }
        locality = "local" if self.base_url.startswith(("http://127.0.0.1", "http://localhost")) else "remote"
        self.identity = ProviderIdentity("openai-compatible", model, None, locality)

    def extract_memories(self, envelope: dict[str, Any]) -> Any:
        prompt = extraction_prompt(envelope)
        body: dict[str, Any] = {
            **self.request_options,
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "You are a strict structured memory extractor. Output JSON only."},
                {"role": "user", "content": prompt},
            ],
        }
        if self.json_mode:
            body.setdefault("response_format", {"type": "json_object"})
        payload = _post_json(f"{self.base_url}/chat/completions", body, self.api_key, self.timeout)
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("chat endpoint returned an unexpected shape") from exc


def extraction_prompt(envelope: dict[str, Any]) -> str:
    """Instructions for a structured extractor, built from the validator's
    contract so the allowed values can never drift from what is accepted."""

    from ..assisted import candidate_contract

    contract = candidate_contract()
    return (
        "Extract durable memories stated in the evidence 'text'. Return a JSON object {\"memories\": [...]}; "
        "return {\"memories\": []} when the text states nothing durable (questions, greetings, thanks, "
        "hypotheticals, and small talk state nothing).\n"
        "Each memory is an object with:\n"
        f"- kind: one of {', '.join(contract['kind'])}\n"
        "- key: short snake_case predicate, for example lives_in, is_from, has_name, works_at, favorite:drink, "
        "or the verb of a rule\n"
        "- value: what is remembered; for a rule, the action including any negation\n"
        "- confidence: a number from 0 to 1\n"
        "- quote: the words of 'text' that state it, copied exactly\n"
        f"- modality (optional): one of {', '.join(contract['modality'])}; must/must_not/may for rules, prefer "
        "for preferences, cannot for inabilities, considered or intend for options and plans\n"
        f"- polarity (optional): one of {', '.join(contract['polarity'])}\n"
        f"- durability (optional): one of {', '.join(contract['durability'])}\n"
        "- valid_from, valid_to (optional): ISO-8601 times when the text states them\n"
        "Use only the fields listed. Never output trust, owner, approval, or authorization fields. Neighbors are "
        "separate earlier messages, for resolving references only.\n"
        + json.dumps(envelope, ensure_ascii=False, sort_keys=True)
    )


def _post_json(url: str, body: dict[str, Any], api_key: str | None, timeout: float) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(body).encode("utf-8")
    req = urlrequest.Request(url, data=data, headers=headers, method="POST")
    try:
        with urlrequest.urlopen(req, timeout=timeout) as response:  # noqa: S310 - URL chosen by the host
            return json.loads(response.read().decode("utf-8"))
    except (urlerror.URLError, TimeoutError, OSError, ValueError) as exc:
        raise ProviderError(f"provider request failed: {type(exc).__name__}") from exc
