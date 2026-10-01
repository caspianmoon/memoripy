# Importing a Memoripy schema-4 snapshot

New AIVA installations never need this: an AIVA store starts empty. The
importer is for an owner who wants to bring a legacy Memoripy v4 export into
AIVA memory. It is explicit, offline, and conservative
(`memoripy/repositories/migrations/schema4_import.py`, tested in
`tests/aiva/test_import.py`).

## Flow

1. `import.preview` (capability `memory.import`, which no default token
   profile includes: issue it deliberately, for example
   `aiva-memoryd issue-token … --profile owner-console --capability memory.import`) with the
   snapshot and, if the snapshot holds several users, `legacy_user_id`.
   It returns the plan: counts to import, records that would become pending
   because their meaning cannot be recovered, skipped records by reason
   (`other_user`, `state_deleted`, `state_quarantined`, `derived_copy`
   (retrieved-memory copies), `episodic_copy`), ambiguous records, and a
   digest.
2. `import.commit` with the same snapshot and the digest. The import runs in
   one transaction; any failure rolls back everything. A changed snapshot or
   digest is refused.

## What is preserved and what is not guessed

* Imported evidence keeps its original text (with secrets redacted) and is
  labelled `imported`. It is never treated as a fresh owner statement.
* Constraints and profile attributes are reinterpreted from the retained
  original evidence. Schema-4 stores built before modality preservation kept
  only a normalized action ("overwrite original files"); that meaning is
  never guessed. If the original evidence does not settle it, the record is
  imported as a pending memory with `interpretation = unresolved` for the
  owner to clarify.
* Records whose evidence was erased in AIVA (a matching revocation token)
  are skipped and counted.
* Imported records use the source class `imported`, whatever the legacy
  record claimed, so an import cannot raise its own authority.
