from __future__ import annotations

import os
import shutil
import socket
import tempfile
import unittest
from typing import Any

from memoripy.aiva import AivaConfig, AivaMemory, CallerAuthority, ProviderIdentity, ProviderSet
from memoripy.authority import ALL_CAPABILITIES, SOURCE_CLASSES
from memoripy.repositories.sqlite import SQLiteStoreConfig

T0 = "2026-09-01T10:00:00Z"


def ts(day: int, hour: int = 10, minute: int = 0, month: int = 9, year: int = 2026) -> str:
    """Canonical fixed-precision UTC timestamp, the form the store writes."""

    return f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:00.000000Z"


class FixtureEmbedder:
    """Deterministic test double for a semantic embedding model.

    It maps a few concept families onto orthogonal axes so tests can show
    that dense retrieval works without shared keywords. It is a fixture, not
    a real model, and is never used for quality claims.
    """

    normalization = "unit"
    metric = "cosine"
    CONCEPTS = (
        ("vehicle", "automobile", "car", "truck", "sedan"),
        ("physician", "doctor", "medic", "clinician"),
        ("feline", "cat", "kitten"),
        ("invoice", "bill", "payment", "receipt"),
        ("spelling", "orthography"),
    )

    def __init__(self, *, model: str = "fixture-concepts", dimensions: int = 8, fail: bool = False):
        self.dimensions = dimensions
        self.identity = ProviderIdentity("tests", model, "1", "local")
        self.fail = fail
        self.calls = 0

    def embed(self, texts):
        from memoripy.aiva.providers import ProviderError

        self.calls += 1
        if self.fail:
            raise ProviderError("fixture provider offline")
        vectors = []
        for text in texts:
            lower = text.casefold()
            vector = [0.0] * self.dimensions
            for index, family in enumerate(self.CONCEPTS):
                if any(word in lower for word in family):
                    vector[index] = 1.0
            if not any(vector):
                vector[self.dimensions - 1] = 1.0
            vectors.append(vector)
        return vectors


def owner_authority(owner: str = "owner:alice", **kwargs: Any) -> CallerAuthority:
    return CallerAuthority.owner_console(owner, **kwargs)


def core_authority(owner: str = "owner:alice", projects=None) -> CallerAuthority:
    return CallerAuthority.conversation_core(owner, projects=projects)


def admin_authority(owner: str = "owner:alice") -> CallerAuthority:
    return CallerAuthority(
        principal_id="aiva.admin",
        owner_id=owner,
        capabilities=frozenset(ALL_CAPABILITIES),
        source_classes=frozenset(SOURCE_CLASSES),
    )


def event(source_event_id: str, content: str, *, source_class: str = "owner_message", occurred_at: str = T0, **extra: Any) -> dict[str, Any]:
    payload = {"source_event_id": source_event_id, "source_class": source_class, "content": content, "occurred_at": occurred_at}
    payload.update(extra)
    return payload


# The daemon, its Unix socket, peer credentials, and POSIX file modes are
# Linux/macOS features. The in-process store runs everywhere CI runs.
POSIX_IPC = os.name == "posix" and hasattr(socket, "AF_UNIX")
requires_posix_ipc = unittest.skipUnless(POSIX_IPC, "requires Unix domain sockets and POSIX permissions")


def short_tempdir(prefix: str) -> str:
    """A private temporary directory with a short path.

    Unix socket paths are limited to about 104 bytes on macOS, and the default
    macOS temporary directory is long, so /tmp is used when it exists.
    """

    return tempfile.mkdtemp(prefix=prefix, dir="/tmp" if os.path.isdir("/tmp") else None)


class StoreTestCase(unittest.TestCase):
    """Creates a fresh AIVA store per test in a private temporary directory."""

    providers: ProviderSet | None = None

    def setUp(self) -> None:
        self._dir = short_tempdir("aiva-")
        self.path = os.path.join(self._dir, "store")
        self.memory = self.open()
        self.owner = owner_authority()
        self.core = core_authority()

    def open(self, **config_kwargs: Any) -> AivaMemory:
        store_kwargs = config_kwargs.pop("store", {})
        config = AivaConfig(store=SQLiteStoreConfig(sqlite_policy="permissive", **store_kwargs), **config_kwargs)
        return AivaMemory.open(self.path, config=config, providers=self.make_providers())

    def make_providers(self) -> ProviderSet:
        return ProviderSet()

    def reopen(self, **config_kwargs: Any) -> AivaMemory:
        self.memory.close()
        self.memory = self.open(**config_kwargs)
        return self.memory

    def tearDown(self) -> None:
        try:
            self.memory.close()
        finally:
            shutil.rmtree(self._dir, ignore_errors=True)

    def capture(self, *events: dict[str, Any], authority: CallerAuthority | None = None, origin: dict[str, Any] | None = None,
                process: bool = True, **kwargs: Any) -> dict[str, Any]:
        receipt = self.memory.capture(authority or self.core, {"events": list(events), "origin": origin or {}}, **kwargs)
        if process:
            self.memory.process_pending()
        return receipt

    def recall(self, query: str, authority: CallerAuthority | None = None, **kwargs: Any) -> dict[str, Any]:
        return self.memory.recall(authority or self.core, {"query": query, **kwargs})

    def memories(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        return [item for item in self.recall(query, **kwargs)["items"] if item["type"] == "memory"]

    def find(self, predicate: str, **kwargs: Any) -> list[dict[str, Any]]:
        with self.memory.store.reader() as view:
            rows = view.rows(
                "SELECT memory_id FROM memories WHERE owner_id = ? AND predicate = ?",
                (kwargs.get("owner", self.core.owner_id), predicate),
            )
        return [self.memory.inspect(self.owner if kwargs.get("owner") is None else owner_authority(kwargs["owner"]), row["memory_id"])["memory"] for row in rows]
