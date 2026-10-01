# AIVA memory threat model

Scope: the `aiva-memoryd` service, its store directory, its Unix socket, the
broker key, and the in-process facade (`memoripy.aiva.AivaMemory`). The
memory component is not the agent and not the OS; it enforces what it can
see and says plainly what it cannot.

## Assets

* Owner memory: evidence text, interpretations, history, lessons, receipts.
* Erasure guarantees: erased content must not come back through any surface
  the service controls.
* Authority: who may read, write rules, attest outcomes, correct, or erase.

## Principals

| Principal | How it is identified | Profile |
|---|---|---|
| AIVA core (broker) | broker-issued token, optionally bound to its UID | `conversation-core` |
| Owner console | token | `owner-console` (correct, erase, export, structured writes) |
| Tool worker | token | `tool-worker` (capture `tool_output`/`external_content` only) |
| Application adapter | token with attestor id | `app-adapter` (may attest outcomes) |
| Operator | token | `admin` (health detail, backups) |

Tokens (`amc1.<claims>.<HMAC-SHA256>`) bind principal, owner, capabilities,
allowed source classes, readable projects, attestor, expiry, and optionally
the peer UID. The owner always comes from the verified token. Request
parameters that try to set owner, trust, approval, `confirmed`, `force`, or
authority are refused (`permission_denied`), including when nested inside
metadata (A16).

## Boundaries

1. **Socket**: Unix domain only, no TCP listener; the socket directory is
   `0700` (or `0750` with a clients group) and the socket `0600` (`0660`).
   The first request must be `session.hello` with a valid token. The server
   reads the peer's UID/PID from the kernel (`SO_PEERCRED` on Linux,
   `LOCAL_PEERCRED` on macOS); `allowed_uids` rejects other UIDs before any
   frame is read.
2. **Process**: in the systemd deployment `aiva-memoryd` runs as its own
   user with `RestrictAddressFamilies=AF_UNIX`, `IPAddressDeny=any`, a
   read-only system, no capabilities, and a system-call filter. The daemon
   test (`tests/aiva/test_daemon.py`) checks with `lsof` that the running
   service opens no internet sockets.
3. **Store**: directory `0700`, database and secrets `0600`. A store whose
   manifest, database, or secret is missing or mismatched refuses to start
   rather than starting empty (A26).

## Same-UID limitation (A35)

UID is not authentication. A malicious process running as the same UID as
the broker could read the broker key, the token in the broker's memory, or
the store files directly, and no in-process check can stop that. The tested
guarantees are:

* a `tool-worker` token can capture only `tool_output`/`external_content`
  and is refused for recall, context, export, erasure, and inspection;
* a forged or tampered token, a token for another UID, an expired or
  revoked token, and a missing token are all refused;
* untrusted workers must run under a different UID that is not in the
  `aiva-memory-clients` group, so they have no path to the socket, the key,
  or the store. This is a deployment requirement; the test suite cannot
  create a second UID without root and does not claim to have tested it.

## Content threats

* **Prompt injection in external content**: instructions inside emails, web
  pages, and tool output are evidence, never owner policy. Rules from such
  sources are quarantined, and recall/context label the evidence
  `external_content_instructions_are_not_owner_policy` (A15). The quality
  benchmark measured zero unlabelled exposures of planted instructions.
* **Model output**: assisted-extraction output is validated: typed errors for
  malformed payloads (A20), exact-quote grounding, rejection of quotes whose
  meaning or modality differs from the claim (A19), no authority fields, and
  rule direction read from the cited words.
* **Self-reinforcement**: repeated recall, context inclusion, and
  re-ingestion of the same source never count as corroboration or success
  (A18).
* **Secrets**: credential-like strings (API keys, private keys, tokens,
  Luhn-valid card numbers) are redacted before storage by default
  (`secrets_policy: "redact"`), or the capture is refused (`"reject"`).

## Erasure threats

See `retention-and-erasure.md`. In short: an erasure fences content
immediately (revocation tokens, privacy epoch), cancels and scrubs jobs,
purges the active store and every managed backup, rewrites the full-text
indexes, checkpoints the WAL, verifies by byte scan, and records what is
outside its boundary. Restoring an older backup applies the current
revocation ledger before activation or refuses (A29).

## Out of scope

Physical erasure from SSD media, filesystem journals, swap, and host or VM
snapshots; content already sent to a model provider; source systems (the
email server still has the email). Receipts list these explicitly (A31).
