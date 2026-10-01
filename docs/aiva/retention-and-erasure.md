# Retention, correction, suppression, and erasure

Three owner operations change what memory says; they are deliberately
different and produce different receipts (A30).

| Operation | What changes | What is kept | Receipt |
|---|---|---|---|
| `correct` | a new current version | full history, the original evidence | the new memory and revision |
| `suppress` | excluded from normal retrieval and context | everything; reversible with `restore: true` | `operation: suppress`, note "Suppression is not erasure" |
| `erase` | content removed from the store, indexes, managed backups | content-free revocation tokens and an audit record | erasure receipt with verification and outside-boundary list |

## Erasure protocol

1. **Preview** (`erase.preview`): resolves the boundary (evidence ids,
   memory ids, a source event, a session, a project, or everything) into
   targets, lists derived memories that will be erased or revalidated, shared
   evidence and how it will be handled (`whole_source` or
   `partial_redaction`, length-preserving with U+2588), and returns a digest.
   Broad boundaries need `memory.erase.broad`. Previews expire (15 min).
2. **Commit** (`erase.commit`) with the digest:
   * **Fence**: revocation tokens (HMAC of owner, kind, value) for evidence
     ids, source event ids, content hashes, and memory ids; privacy epoch
     bump; pending jobs touching the targets are cancelled and their inputs
     scrubbed; dependents are marked stale. Reads exclude the targets from
     this moment, and the tokens are appended to a tamper-evident ledger file.
   * **Purge**: rows, versions, links, embeddings, entity mentions, and
     full-text entries are deleted. Episode summaries that quote erased
     evidence are erased with it and regenerated from what remains.
   * **Full-text rewrite**: the FTS5 indexes are merged (`optimize`). An FTS5
     delete does not guarantee that erased *terms* leave the file: without
     FTS5 `secure-delete` (SQLite < 3.42) the terms stay in old segments; with
     it, a term whose doclist became empty can keep its key bytes in a leaf
     page. The merge rewrites the index from live entries only and
     `PRAGMA secure_delete=ON` zeroes the freed pages. This was found and
     verified on SQLite 3.53.0 (`tests/aiva/test_privacy.py`, negative
     control included).
   * **WAL checkpoint** (`TRUNCATE`).
   * **Managed backups**: each active managed backup is rewritten with the
     same purge plus the full revocation ledger (matching by evidence id,
     source event id, content hash, and memory id, so an older copy of the
     same content under another id is purged too) and vacuumed; a backup that
     cannot be rewritten is deleted and reported.
   * **Verify**: byte scan of the database, WAL, and rewritten backups for
     erased content (probes of 16 bytes or more), a check that erased terms
     no longer in the index vocabulary are absent from the file bytes, and an
     FTS match check.
3. **Receipt**: `status` is `complete` only if no residue was found, the WAL
   was truncated, every backup was handled, and no operator-declared
   external copies exist. Otherwise `incomplete`, with the reason. Receipts
   include counts, steps, verification details, `outside_boundary`
   (delivered model context, source systems, declared external retention
   such as VM snapshots), and limitations. `erase.status` returns the
   persisted receipt; receipts survive a restore.

An erasure interrupted after the fence is resumed on the next open; its
receipt says `incomplete` because verification probes are never persisted.

## Restore

`aiva-memoryd restore --store … --backup-id …` (service stopped):

* reads the revocation ledger from the database and the ledger file; if
  neither can be read and verified, activation is refused (A29);
* copies the backup to a staging file and applies every revocation before it
  can be opened;
* carries the current erasure receipts and backup catalog into the restored
  copy, so receipts survive and later erasures still reach every managed
  backup, including ones newer than the restored backup;
* turns the database being replaced into a managed backup
  (`pre-restore-<id>.sqlite3`, copied with the SQLite backup API so committed
  WAL content is included), so a later erasure rewrites it too.

## Retention

* `backup_retention` (default 5) managed backups are kept.
* A working set expires, with its entries, `working_set_default_ttl_seconds`
  (default one day) after its last update, or after its own `ttl_seconds`;
  an entry can be given a shorter TTL of its own. `pinned` is a flag
  returned to the caller; it does not change expiry.
* Memories with an end (`valid_to`) stop applying at that time but stay in
  history. There is no automatic age-based deletion of memories; removing
  content is always an explicit erasure.
* The index log keeps `index_log_retention` entries; vector caches older
  than the log are rebuilt.

## What erasure cannot do

It cannot reach SSD wear-levelled blocks, filesystem journals, swap, host or
VM snapshots, sync services, model providers that already received the text,
or the source systems. Declare known external copies in the configuration
(`external_retention`); they make receipts `incomplete` with the required
action.
