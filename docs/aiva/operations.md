# Operating aiva-memoryd

## Install

```sh
python -m pip install 'memoripy[aiva]'      # numpy for faster exact vector search (optional)
aiva-memoryd check-sqlite                   # what the linked SQLite supports
```

The core has no required third-party dependencies. Python 3.10+.

## SQLite requirements

`aiva-memoryd check-sqlite [--policy strict|permissive] [--attestation FILE]`
probes the SQLite that Python links:

* **Required**: WAL, FTS5, foreign keys.
* **Preferred**: FTS5 `contentless_delete` (3.43+; the index keeps no copy of
  text) and FTS5 `secure-delete` (3.42+). Without them the store uses regular
  FTS5 tables and still rewrites the index after every erasure, so erased
  terms leave the file in both configurations (tested on both).
* **WAL-reset fix**: SQLite before 3.51.3 has a WAL-reset bug that can lose
  committed data under specific concurrent checkpoint patterns. 3.51.3+ and
  the 3.44.6 and 3.50.7 backports are classified `fixed`. `strict` policy
  refuses other versions unless an attestation file states that the
  distribution patched the build (`{"includes_wal_reset_fix": true,
  "package": "...", "reference": "..."}`, recorded verbatim in diagnostics);
  `permissive` starts and reports the risk in `health`.

## Separated-identity deployment (systemd)

Files in `packaging/systemd/`:

* `aiva-memory.sysusers.conf`: the `aiva-memory` service user and the
  `aiva-memory-clients` group. Add only the AIVA broker account to the group.
* `aiva-memoryd.socket`: socket activation at
  `%t/aiva-memory/memory.sock`, mode `0660`, group `aiva-memory-clients`.
* `aiva-memoryd.service`: runs as `aiva-memory`, state in
  `/var/lib/aiva-memory/store` (`0700`), configuration and broker key in
  `/etc/aiva-memory` (key readable by the service and the broker group only),
  `Type=notify`, no TCP (`RestrictAddressFamilies=AF_UNIX`,
  `IPAddressDeny=any`), read-only system, no capabilities, system-call filter.
  If you configure a remote model provider, allow only that address.
* `config.example.json`: starting configuration.

```sh
systemd-sysusers packaging/systemd/aiva-memory.sysusers.conf
aiva-memoryd init-key --broker-key /etc/aiva-memory/broker.key --allow-group-read-key
systemctl enable --now aiva-memoryd.socket
```

The broker mints tokens with the shared key; for manual use:

```sh
aiva-memoryd issue-token --broker-key KEY --owner owner:alice \
    --principal aiva.core --profile conversation-core --uid "$(id -u aiva)" --ttl 3600
```

Untrusted workers must run under a different UID outside
`aiva-memory-clients` (see `threat-model.md`).

## Configuration (`--config`, JSON)

| Key | Default | Meaning |
|---|---|---|
| `sqlite_policy` | `strict` | see above |
| `sqlite_attestation` | none | WAL-reset attestation object |
| `synchronous` | `FULL` | `FULL`, `EXTRA`, or `NORMAL` |
| `workers` | 2 | background job threads (extraction, embeddings, reflection, revalidation, maintenance) |
| `secrets_policy` | `redact` | `redact` or `reject` credential-like text |
| `backup_retention` | 5 | managed backups kept |
| `other_project_expansion` | true | allow coverage-based expansion to other authorized projects (labelled) |
| `reflection` | on outcome | `enabled`, `on_outcome`, `idle_after_seconds`, thresholds |
| `external_retention` | `[]` | copies erasure cannot reach (VM snapshots, sync); listed in receipts |
| `embedding` | none | `{"kind": "hashing", "dimensions": 256}` or `{"kind": "openai-compatible", "base_url", "model", "dimensions", "api_key_env"}`, plus `semantic_relevance_floor` |
| `extraction` | none | `{"kind": "openai-compatible", "base_url", "model", "api_key_env", "timeout_s", "json_mode", "request_options"}` |
| `server` | | `max_connections`, `max_inflight_per_connection`, `max_inflight_total`, `handler_threads`, `default_deadline_ms` |

API keys are read from the environment variable named by `api_key_env`,
never from the file.

## Running by hand

```sh
aiva-memoryd serve --store DIR --socket PATH --broker-key KEY [--config FILE] \
    [--workers N] [--allowed-uid UID ...] [--socket-mode 600] [--sqlite-policy strict]
```

On start it prints one JSON line `{"event": "ready", ...}` and notifies
systemd. SIGTERM stops accepting connections, shuts the server down, stops
the workers, checkpoints, prints `{"event": "stopped"}`, and exits 0. A
second daemon on the same store is refused (`daemon.lock`).

Owner CLI (`aiva-memory`, reads `AIVA_MEMORY_SOCKET` and
`AIVA_MEMORY_TOKEN`): `capture`, `recall`, `context`, `inspect`, `history`,
`explain`, `correct`, `narrow`, `suppress`, `erase preview|commit|status`,
`changes`, `health`.

## Health and maintenance

`health` reports store status, SQLite runtime and WAL-reset classification,
degraded subsystems (provider unavailable, re-embedding in progress,
telemetry dropped, storage full), queue depth, and job counts; non-admin
callers get a filtered view. Maintenance runs on the first job worker about
every five seconds (`workers > 0`, as in the daemon); an in-process host with
`workers = 0` calls `AivaMemory.maintenance()` itself. It refreshes due
projections (a future-effective change becomes current), flushes telemetry,
prunes the index log, expires working sets, refreshes planner statistics
(`PRAGMA optimize`, bounded by `analysis_limit`), and runs a passive WAL
checkpoint. It never runs a model. `maintenance.status` reports job and
telemetry state. On shutdown the writer runs `PRAGMA optimize` and a
`TRUNCATE` checkpoint.

## Backups and restore

* `backup.create` (admin) writes a consistent copy with the SQLite backup
  API into `STORE/backups/` and records it in the catalog.
* Restore with the service stopped:
  `aiva-memoryd restore --store DIR --backup-id bak_…`. Current revocations
  are applied before activation; restore is refused if the ledger cannot be
  verified. The replaced database becomes a managed backup. Exit code 2
  means the store is in use.

## Failure behaviour

| Situation | Behaviour |
|---|---|
| Disk full | writes fail with `storage_full`; reads keep working; `health` degraded (A26) |
| Corrupted database | open fails `store_unavailable`/corrupted; never replaced with an empty store (A26) |
| Manifest without database, database without manifest, missing secret | refuses to start |
| Killed during extraction | durable jobs are leased; an expired lease is retried; results are fenced by lease token, so no duplicate effects (A25) |
| Model provider unavailable | captures are acknowledged and evidence stored; assisted extraction is deferred and retried; recall uses lexical lanes and reports `degraded` (A33) |
| Embedding model changed | a new generation is built in the background; recall reports `reembedding_in_progress` and never mixes vector spaces (A24) |
| Overload | requests beyond in-flight limits fail fast with `overloaded` |

## Offline behaviour

Nothing requires the network. With no providers configured the service uses
deterministic extraction, lexical recall, and deterministic reflection. A
hashing embedder is available for an offline semantic-ish lane; it is labelled
as lexical-hash, not semantic. Configured remote providers are used only for
memory jobs (extraction, embeddings, reflection), and their failure degrades
the service explicitly instead of failing captures.

## Schema-4 import

See `importer.md`. New installs never need it.
