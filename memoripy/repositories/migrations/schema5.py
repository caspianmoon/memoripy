"""Storage schema 5: the incremental AIVA profile store.

Every table carries ``owner_id`` and every query filters on it. JSON columns
hold bounded structured payloads (a proposition, applicability, a receipt),
never the whole store. Full-text indexes are maintained row by row inside the
same transaction as the primary rows they describe.
"""

from __future__ import annotations

SCHEMA_VERSION = 5
STORE_PROFILE = "aiva"

TABLES: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS store_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS owners (
        owner_id TEXT PRIMARY KEY,
        revision INTEGER NOT NULL DEFAULT 0,
        privacy_epoch INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS projects (
        owner_id TEXT NOT NULL REFERENCES owners(owner_id),
        project_id TEXT NOT NULL,
        display_name TEXT,
        name_norm TEXT,
        first_seen_at TEXT NOT NULL,
        PRIMARY KEY (owner_id, project_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS evidence (
        rowid INTEGER PRIMARY KEY,
        evidence_id TEXT NOT NULL UNIQUE,
        owner_id TEXT NOT NULL REFERENCES owners(owner_id),
        source_event_id TEXT NOT NULL,
        caller_id TEXT NOT NULL,
        source_class TEXT NOT NULL,
        speaker TEXT,
        author TEXT,
        session_id TEXT,
        activity_id TEXT,
        project_id TEXT,
        application TEXT,
        connector TEXT,
        source_document TEXT,
        episode_id TEXT,
        occurred_at TEXT NOT NULL,
        occurred_precision TEXT NOT NULL DEFAULT 'instant',
        source_timezone TEXT,
        ingested_at TEXT NOT NULL,
        content TEXT,
        content_hash TEXT,
        content_state TEXT NOT NULL,
        redactions_json TEXT NOT NULL DEFAULT '{}',
        modality TEXT NOT NULL,
        retention_policy TEXT NOT NULL,
        retain_until TEXT,
        source_refs_json TEXT NOT NULL DEFAULT '[]',
        provenance_roots_json TEXT NOT NULL DEFAULT '[]',
        attested_json TEXT NOT NULL DEFAULT '{}',
        attestor_id TEXT,
        outcome_json TEXT,
        trust TEXT NOT NULL,
        status TEXT NOT NULL,
        capture_id TEXT,
        ingest_revision INTEGER NOT NULL,
        UNIQUE (owner_id, source_event_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS evidence_owner_time ON evidence(owner_id, occurred_at)",
    "CREATE INDEX IF NOT EXISTS evidence_owner_project ON evidence(owner_id, project_id, occurred_at)",
    "CREATE INDEX IF NOT EXISTS evidence_owner_session ON evidence(owner_id, session_id)",
    "CREATE INDEX IF NOT EXISTS evidence_owner_episode ON evidence(owner_id, episode_id)",
    "CREATE INDEX IF NOT EXISTS evidence_owner_hash ON evidence(owner_id, content_hash)",
    "CREATE INDEX IF NOT EXISTS evidence_owner_status ON evidence(owner_id, status)",
    """
    CREATE TABLE IF NOT EXISTS memories (
        rowid INTEGER PRIMARY KEY,
        memory_id TEXT NOT NULL UNIQUE,
        owner_id TEXT NOT NULL REFERENCES owners(owner_id),
        kind TEXT NOT NULL,
        subject TEXT NOT NULL,
        predicate TEXT NOT NULL,
        object_json TEXT NOT NULL DEFAULT '{}',
        object_key TEXT NOT NULL DEFAULT '',
        modality TEXT NOT NULL,
        polarity TEXT NOT NULL,
        conditions_json TEXT NOT NULL DEFAULT '[]',
        exceptions_json TEXT NOT NULL DEFAULT '[]',
        cardinality TEXT NOT NULL,
        identity_key TEXT NOT NULL,
        slot_key TEXT NOT NULL,
        dimension_key TEXT,
        applicability_json TEXT NOT NULL,
        scope_kind TEXT NOT NULL,
        scope_ref TEXT NOT NULL DEFAULT '',
        multi_scope INTEGER NOT NULL DEFAULT 0,
        statement TEXT NOT NULL,
        summary TEXT NOT NULL,
        epistemic TEXT NOT NULL,
        status TEXT NOT NULL,
        promotion TEXT,
        sensitivity TEXT NOT NULL DEFAULT 'normal',
        interpretation TEXT NOT NULL DEFAULT 'resolved',
        required INTEGER NOT NULL DEFAULT 0,
        confidence REAL NOT NULL,
        trust TEXT NOT NULL,
        durability TEXT NOT NULL,
        source_class TEXT NOT NULL,
        valid_from TEXT,
        valid_to TEXT,
        next_change_at TEXT,
        recorded_at TEXT NOT NULL,
        established_at TEXT NOT NULL,
        established_by TEXT NOT NULL,
        current_version_id TEXT,
        revision INTEGER NOT NULL,
        memory_revision INTEGER NOT NULL DEFAULT 1,
        support_roots INTEGER NOT NULL DEFAULT 1,
        language TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        extra_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX IF NOT EXISTS memories_owner_status ON memories(owner_id, status, kind)",
    "CREATE INDEX IF NOT EXISTS memories_owner_identity ON memories(owner_id, identity_key)",
    "CREATE INDEX IF NOT EXISTS memories_owner_slot ON memories(owner_id, slot_key)",
    "CREATE INDEX IF NOT EXISTS memories_owner_dimension ON memories(owner_id, dimension_key)",
    "CREATE INDEX IF NOT EXISTS memories_owner_subject ON memories(owner_id, subject, predicate)",
    "CREATE INDEX IF NOT EXISTS memories_owner_valid ON memories(owner_id, valid_from, valid_to)",
    "CREATE INDEX IF NOT EXISTS memories_owner_required ON memories(owner_id, required, status)",
    "CREATE INDEX IF NOT EXISTS memories_owner_next_change ON memories(owner_id, next_change_at)",
    "CREATE INDEX IF NOT EXISTS memories_owner_scope ON memories(owner_id, scope_kind, scope_ref, status)",
    "CREATE INDEX IF NOT EXISTS memories_owner_predicate_time ON memories(owner_id, predicate, updated_at)",
    "CREATE INDEX IF NOT EXISTS memories_owner_required_order ON memories(owner_id, required, kind, created_at)",
    "CREATE INDEX IF NOT EXISTS memories_owner_object ON memories(owner_id, object_key, status)",
    "CREATE INDEX IF NOT EXISTS memories_owner_disputed ON memories(owner_id, status) WHERE epistemic = 'disputed'",
    """
    CREATE TABLE IF NOT EXISTS memory_applicability (
        memory_rowid INTEGER NOT NULL REFERENCES memories(rowid) ON DELETE CASCADE,
        owner_id TEXT NOT NULL,
        scope_kind TEXT NOT NULL,
        scope_ref TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (memory_rowid, scope_kind, scope_ref)
    )
    """,
    "CREATE INDEX IF NOT EXISTS applicability_lookup ON memory_applicability(owner_id, scope_kind, scope_ref)",
    """
    CREATE TABLE IF NOT EXISTS memory_versions (
        version_id TEXT PRIMARY KEY,
        memory_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
        owner_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        action TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        valid_from TEXT,
        valid_to TEXT,
        recorded_at TEXT NOT NULL,
        store_revision INTEGER NOT NULL,
        supersedes_version_id TEXT,
        caused_by TEXT,
        source_class TEXT NOT NULL,
        erased INTEGER NOT NULL DEFAULT 0,
        -- When the version stopped being able to take effect: the earliest
        -- close, or OPEN_ENDED. A retracted version has ''. Kept by the
        -- writer so "versions open at T" is an index range scan.
        ended_at TEXT NOT NULL DEFAULT '9999-12-31T23:59:59.999999Z',
        UNIQUE (memory_id, seq)
    )
    """,
    "CREATE INDEX IF NOT EXISTS versions_owner_memory ON memory_versions(owner_id, memory_id)",
    "CREATE INDEX IF NOT EXISTS memory_versions_open ON memory_versions(memory_id, ended_at)",
    """
    CREATE TABLE IF NOT EXISTS version_events (
        event_id INTEGER PRIMARY KEY,
        version_id TEXT NOT NULL REFERENCES memory_versions(version_id) ON DELETE CASCADE,
        owner_id TEXT NOT NULL,
        event TEXT NOT NULL,
        related_version_id TEXT,
        effective_at TEXT,
        recorded_at TEXT NOT NULL,
        store_revision INTEGER NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS version_events_version ON version_events(version_id)",
    """
    CREATE TABLE IF NOT EXISTS memory_evidence (
        memory_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
        version_id TEXT,
        evidence_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        role TEXT NOT NULL,
        span_start INTEGER NOT NULL DEFAULT -1,
        span_end INTEGER NOT NULL DEFAULT -1,
        quote TEXT,
        provenance_root TEXT,
        PRIMARY KEY (memory_id, evidence_id, role, span_start)
    )
    """,
    "CREATE INDEX IF NOT EXISTS memory_evidence_by_evidence ON memory_evidence(owner_id, evidence_id)",
    """
    CREATE TABLE IF NOT EXISTS relations (
        edge_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        src_kind TEXT NOT NULL,
        src_id TEXT NOT NULL,
        dst_kind TEXT NOT NULL,
        dst_id TEXT NOT NULL,
        relation TEXT NOT NULL,
        created_at TEXT NOT NULL,
        store_revision INTEGER NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX IF NOT EXISTS relations_src ON relations(owner_id, src_id)",
    "CREATE INDEX IF NOT EXISTS relations_dst ON relations(owner_id, dst_id)",
    """
    CREATE TABLE IF NOT EXISTS entities (
        entity_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        display_name TEXT NOT NULL,
        project_id TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS entity_aliases (
        owner_id TEXT NOT NULL,
        alias_norm TEXT NOT NULL,
        entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
        project_id TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (owner_id, alias_norm, entity_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS entity_mentions (
        owner_id TEXT NOT NULL,
        entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
        item_kind TEXT NOT NULL,
        item_id TEXT NOT NULL,
        role TEXT NOT NULL,
        PRIMARY KEY (entity_id, item_kind, item_id, role)
    )
    """,
    "CREATE INDEX IF NOT EXISTS entity_mentions_item ON entity_mentions(owner_id, item_kind, item_id)",
    """
    CREATE TABLE IF NOT EXISTS derivations (
        owner_id TEXT NOT NULL,
        derived_id TEXT NOT NULL,
        source_kind TEXT NOT NULL,
        source_id TEXT NOT NULL,
        source_revision INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (derived_id, source_kind, source_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS derivations_source ON derivations(owner_id, source_kind, source_id)",
    """
    CREATE TABLE IF NOT EXISTS embedding_generations (
        generation_id TEXT PRIMARY KEY,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        model_version TEXT,
        dimensions INTEGER NOT NULL,
        normalization TEXT NOT NULL,
        metric TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        activated_at TEXT,
        retired_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS embeddings (
        generation_id TEXT NOT NULL REFERENCES embedding_generations(generation_id),
        item_kind TEXT NOT NULL,
        item_rowid INTEGER NOT NULL,
        owner_id TEXT NOT NULL,
        vector BLOB NOT NULL,
        text_hash TEXT NOT NULL,
        source_revision INTEGER NOT NULL,
        PRIMARY KEY (generation_id, item_kind, item_rowid)
    )
    """,
    "CREATE INDEX IF NOT EXISTS embeddings_owner ON embeddings(owner_id, generation_id, item_kind)",
    """
    CREATE TABLE IF NOT EXISTS index_log (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        generation_id TEXT,
        item_kind TEXT NOT NULL,
        item_rowid INTEGER NOT NULL,
        op TEXT NOT NULL,
        store_revision INTEGER NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS index_log_owner ON index_log(owner_id, seq)",
    """
    CREATE TABLE IF NOT EXISTS jobs (
        job_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        priority INTEGER NOT NULL,
        capture_id TEXT,
        input_json TEXT NOT NULL,
        input_revision INTEGER NOT NULL,
        privacy_epoch INTEGER NOT NULL,
        not_before TEXT,
        deadline TEXT,
        budget_json TEXT NOT NULL DEFAULT '{}',
        lease_owner TEXT,
        lease_token TEXT,
        lease_expires_at TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 5,
        result_json TEXT,
        error_code TEXT,
        cancelled_reason TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(status, priority, created_at)",
    "CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner_id, status)",
    "CREATE INDEX IF NOT EXISTS jobs_capture ON jobs(capture_id)",
    # Retention pruning reads only finished jobs older than the cutoff.
    "CREATE INDEX IF NOT EXISTS jobs_finished ON jobs(status, updated_at)",
    """
    CREATE TABLE IF NOT EXISTS captures (
        capture_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        caller_id TEXT NOT NULL,
        status TEXT NOT NULL,
        evidence_ids_json TEXT NOT NULL,
        job_ids_json TEXT NOT NULL,
        accepted_revision INTEGER NOT NULL,
        materialized_revision INTEGER,
        memory_ids_json TEXT NOT NULL DEFAULT '[]',
        outcome_json TEXT,
        created_at TEXT NOT NULL,
        completed_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS captures_owner ON captures(owner_id, created_at)",
    "CREATE INDEX IF NOT EXISTS captures_owner_status ON captures(owner_id, status, created_at)",
    """
    CREATE TABLE IF NOT EXISTS idempotency (
        owner_id TEXT NOT NULL,
        caller_id TEXT NOT NULL,
        operation TEXT NOT NULL,
        idem_key TEXT NOT NULL,
        request_digest TEXT NOT NULL,
        response_json TEXT,
        created_at TEXT NOT NULL,
        privacy_epoch INTEGER NOT NULL,
        PRIMARY KEY (owner_id, caller_id, operation, idem_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS changes (
        cursor INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        store_revision INTEGER NOT NULL,
        privacy_epoch INTEGER NOT NULL,
        reason TEXT NOT NULL,
        changed_ids_json TEXT NOT NULL,
        scope_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS changes_owner ON changes(owner_id, cursor)",
    """
    CREATE TABLE IF NOT EXISTS working_sets (
        owner_id TEXT NOT NULL,
        activity_id TEXT NOT NULL,
        ws_revision INTEGER NOT NULL,
        project_id TEXT,
        session_id TEXT,
        task_ref TEXT,
        resource_refs_json TEXT NOT NULL DEFAULT '[]',
        focus TEXT,
        last_change_cursor INTEGER NOT NULL DEFAULT 0,
        ttl_seconds INTEGER,
        expires_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (owner_id, activity_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS working_set_entries (
        owner_id TEXT NOT NULL,
        activity_id TEXT NOT NULL,
        ref_kind TEXT NOT NULL,
        ref_id TEXT NOT NULL,
        pinned INTEGER NOT NULL DEFAULT 0,
        reason TEXT,
        added_at TEXT NOT NULL,
        expires_at TEXT,
        PRIMARY KEY (owner_id, activity_id, ref_kind, ref_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ws_entries_ref ON working_set_entries(owner_id, ref_kind, ref_id)",
    """
    CREATE TABLE IF NOT EXISTS feedback_events (
        event_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        memory_id TEXT,
        context_pack_id TEXT,
        task_ref TEXT,
        caller_id TEXT NOT NULL,
        attested INTEGER NOT NULL DEFAULT 0,
        evidence_id TEXT,
        note TEXT,
        created_at TEXT NOT NULL,
        store_revision INTEGER NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS feedback_owner_memory ON feedback_events(owner_id, memory_id)",
    """
    CREATE TABLE IF NOT EXISTS usage_counters (
        owner_id TEXT NOT NULL,
        item_id TEXT NOT NULL,
        retrieved INTEGER NOT NULL DEFAULT 0,
        included INTEGER NOT NULL DEFAULT 0,
        last_retrieved_at TEXT,
        PRIMARY KEY (owner_id, item_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS episodes (
        episode_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        project_id TEXT,
        activity_id TEXT,
        session_id TEXT,
        title TEXT,
        started_at TEXT NOT NULL,
        last_event_at TEXT NOT NULL,
        status TEXT NOT NULL,
        summary_memory_id TEXT,
        item_count INTEGER NOT NULL DEFAULT 0,
        created_revision INTEGER NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS episodes_owner ON episodes(owner_id, last_event_at)",
    "CREATE INDEX IF NOT EXISTS episodes_awaiting_summary ON episodes(owner_id, project_id, last_event_at) WHERE summary_memory_id IS NULL",
    "CREATE INDEX IF NOT EXISTS episodes_open ON episodes(owner_id, status, activity_id, session_id, project_id)",
    """
    CREATE TABLE IF NOT EXISTS episode_items (
        episode_id TEXT NOT NULL REFERENCES episodes(episode_id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        owner_id TEXT NOT NULL,
        item_kind TEXT NOT NULL,
        item_id TEXT NOT NULL,
        role TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (episode_id, seq)
    )
    """,
    "CREATE INDEX IF NOT EXISTS episode_items_item ON episode_items(owner_id, item_kind, item_id)",
    """
    CREATE TABLE IF NOT EXISTS attempts (
        attempt_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        episode_id TEXT,
        project_id TEXT,
        task_ref TEXT,
        method TEXT NOT NULL,
        method_key TEXT NOT NULL,
        situation_json TEXT NOT NULL,
        status TEXT NOT NULL,
        verification TEXT NOT NULL,
        attested_by TEXT,
        evidence_id TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS attempts_owner_method ON attempts(owner_id, method_key)",
    "CREATE INDEX IF NOT EXISTS attempts_owner_recent ON attempts(owner_id, created_at)",
    "CREATE INDEX IF NOT EXISTS attempts_owner_method_recent ON attempts(owner_id, method_key, created_at)",
    """
    CREATE TABLE IF NOT EXISTS lessons (
        memory_id TEXT PRIMARY KEY REFERENCES memories(memory_id) ON DELETE CASCADE,
        owner_id TEXT NOT NULL,
        method TEXT NOT NULL,
        method_key TEXT NOT NULL,
        situation_json TEXT NOT NULL,
        limitations_json TEXT NOT NULL DEFAULT '[]',
        promotion TEXT NOT NULL,
        support_json TEXT NOT NULL DEFAULT '[]',
        counterexamples_json TEXT NOT NULL DEFAULT '[]',
        capability_refs_json TEXT NOT NULL DEFAULT '[]',
        evaluation_json TEXT NOT NULL DEFAULT '{}',
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS lessons_owner_method ON lessons(owner_id, method_key)",
    """
    CREATE TABLE IF NOT EXISTS erasure_requests (
        request_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        digest TEXT NOT NULL,
        boundary_json TEXT NOT NULL,
        targets_json TEXT NOT NULL,
        status TEXT NOT NULL,
        requested_by TEXT NOT NULL,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        committed_at TEXT,
        receipt_json TEXT,
        audit_id TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS revocations (
        token TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        privacy_epoch INTEGER NOT NULL,
        audit_id TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS backups (
        backup_id TEXT PRIMARY KEY,
        file_name TEXT NOT NULL,
        created_at TEXT NOT NULL,
        revisions_json TEXT NOT NULL,
        checksum TEXT NOT NULL,
        status TEXT NOT NULL,
        purged_at TEXT,
        note TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admission_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        evidence_id TEXT NOT NULL,
        memory_id TEXT,
        decision TEXT NOT NULL,
        reason_codes_json TEXT NOT NULL,
        kind TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS admission_owner_evidence ON admission_log(owner_id, evidence_id)",
)


OPEN_ENDED = "9999-12-31T23:59:59.999999Z"

# Additive changes for stores created by an earlier schema-5 build: columns
# are added (with a backfill) before indexes are created. Nothing is ever
# dropped or rewritten this way.
COLUMNS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "memory_versions",
        "ended_at",
        f"ALTER TABLE memory_versions ADD COLUMN ended_at TEXT NOT NULL DEFAULT '{OPEN_ENDED}'",
        (
            "UPDATE memory_versions SET ended_at = coalesce((SELECT min(e.effective_at) FROM version_events e "
            "WHERE e.version_id = memory_versions.version_id AND e.event = 'closed' AND e.effective_at IS NOT NULL), ended_at)",
            "UPDATE memory_versions SET ended_at = '' WHERE EXISTS (SELECT 1 FROM version_events e "
            "WHERE e.version_id = memory_versions.version_id AND e.event = 'retracted')",
        ),
    ),
)
INDEXES: tuple[str, ...] = tuple(statement for statement in TABLES if statement.lstrip().startswith("CREATE INDEX"))


def fts_statements(variant: str, tokenizer: str = "unicode61 remove_diacritics 2") -> tuple[str, ...]:
    """DDL for the full-text indexes.

    ``contentless_delete`` (SQLite >= 3.43) keeps no copy of indexed text and
    supports DELETE; ``regular`` stores a copy that is removed on delete. Both
    are created with FTS5 ``secure-delete`` enabled when supported.
    """

    if variant == "contentless_delete":
        options = f"text, content='', contentless_delete=1, tokenize='{tokenizer}'"
    elif variant == "regular":
        options = f"text, tokenize='{tokenizer}'"
    else:
        raise ValueError(f"unknown FTS variant {variant!r}")
    return (
        f"CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5({options})",
        f"CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5({options})",
    )
