"""Open the agent memory store with the coding-agent profile."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from ..aiva.config import AivaConfig
from ..aiva.facade import AivaMemory
from ..aiva.providers import ProviderSet
from ..authority import ALL_CAPABILITIES, CallerAuthority, Capability
from ..repositories.sqlite import DB_NAME, SQLiteStoreConfig
from ..semantics import set_assistant_label
from .home import load_config, memoripy_home


def store_dir(home: Path | None = None) -> Path:
    return (home or memoripy_home()) / "store"


def open_memory(home: Path | None = None, *, extraction: Any = None, create: bool = True, profile: str | None = None) -> AivaMemory:
    home = home or memoripy_home()
    config = load_config(home)
    profile = profile or str(config.get("profile") or "agents")
    set_assistant_label(str(config.get("assistant_label") or "Assistant"))
    aiva_config = AivaConfig(
        workers=0,
        # The strict policy refuses SQLite builds older than the 3.51.3 WAL-reset
        # fix. A personal store on one machine with one writer accepts that;
        # `memoripy doctor` and the UI show the warning.
        store=SQLiteStoreConfig(sqlite_policy="permissive", synchronous="NORMAL"),
        origin_project_scope=True,
        parser_with_model=False,
        # AEO (memoripy/aeo): the brand's own facts are owner configuration, read by the model's candidates.
        assisted_source_classes=frozenset({"owner_message", "owner_configuration", "external_content", "tool_output"})
        if profile == "aeo" else frozenset({"tool_output", "external_content", "owner_message"}),
        assisted_single_valued_kinds=frozenset({"fact", "state", "decision", "procedure", "profile_attribute"}),
    )
    return AivaMemory.open(store_dir(home), config=aiva_config, providers=ProviderSet(extraction=extraction), create=create)


def owner_authority(home: Path | None = None) -> CallerAuthority:
    config = load_config(home)
    if config.get("profile") == "aeo":
        return aeo_authority(str(config["owner"]))
    return CallerAuthority.owner_console(str(config["owner"]), principal_id="memoripy.agents")


def aeo_authority(owner: str) -> CallerAuthority:
    """The brand's memory as KNWN writes it: the brand's own facts, and what AI engines were observed
    to say, attested by KNWN (it collected the answer)."""

    capabilities = set(ALL_CAPABILITIES) - {Capability.ADMIN.value}
    return CallerAuthority(
        principal_id="knwn.aeo", owner_id=owner, capabilities=frozenset(capabilities),
        source_classes=frozenset({"owner_configuration", "owner_message", "owner_correction", "application_observation",
                                  "external_content"}),
        attestor_id="knwn",
    )


def read_only(home: Path | None = None) -> sqlite3.Connection | None:
    """A read-only connection to the store for listings and the map."""

    path = store_dir(home) / DB_NAME
    if not path.exists():
        return None
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection
