# Memoripy for AIVA

The AIVA profile of Memoripy is the memory component of AIVA: it remembers
and revises the owner's experience, keeps evidence for everything it
believes, and lets the owner inspect, correct, suppress, and erase. It is not
the agent, the scheduler, or the OS.

It is one engine with one AIVA configuration: the AIVA facade
(`memoripy.aiva`) shares the semantics (`memoripy.semantics`), admission,
reconciliation, and assisted-extraction validation with the rest of
Memoripy, and adds an incremental SQLite store (`memoripy.repositories`), a
local service (`aiva-memoryd`), and an owner CLI (`aiva-memory`).

## Documents

| Document | Contents |
|---|---|
| [memory-semantics.md](memory-semantics.md) | what is stored, modality, scope, time, reconciliation, lessons, context packs, recall |
| [threat-model.md](threat-model.md) | principals, tokens, boundaries, the same-UID limitation, content threats |
| [retention-and-erasure.md](retention-and-erasure.md) | correct vs suppress vs erase, the erasure protocol, receipts, restore |
| [operations.md](operations.md) | install, SQLite requirements, systemd deployment, configuration, failure and offline behaviour |
| [protocol.md](protocol.md) | IPC v1: framing, session, envelopes, errors, methods |
| [providers.md](providers.md) | model providers, embedding generations, live-provider results |
| [importer.md](importer.md) | the explicit schema-4 importer |
| [benchmarks.md](benchmarks.md) | how to run the benchmarks and what they measured |
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | per-stage status, acceptance scenarios, commands run, known failures |
| [RELEASE_READINESS.md](RELEASE_READINESS.md) | release gates, measured results, risks, decisions for the owner |
| [baseline.md](baseline.md) | the starting point and reproduced issues |
| [decisions/](decisions/) | architecture decision records |

## Quick start (in process)

```python
from memoripy.aiva import AivaMemory, CallerAuthority

memory = AivaMemory.open("/path/to/store")
core = CallerAuthority.conversation_core("owner:alice")
owner = CallerAuthority.owner_console("owner:alice")

memory.capture(core, {"events": [{
    "source_event_id": "m1", "source_class": "owner_message",
    "content": "I live in Lisbon. Never overwrite the original scans.",
    "occurred_at": "2026-09-01T10:00:00Z"}]})
memory.process_pending()          # or AivaConfig(workers=2) for background jobs

memory.recall(core, {"query": "Where do I live?"})
pack = memory.build_context(core, {"focus": "prepare the scans", "max_tokens": 1200})
print(pack["prompt_text"])
memory.close()
```

## Quick start (service)

```sh
aiva-memoryd init-key --broker-key ./broker.key
TOKEN=$(aiva-memoryd issue-token --broker-key ./broker.key --owner owner:alice \
         --principal me --profile owner-console)
aiva-memoryd serve --store ./store --socket ./run/memory.sock --broker-key ./broker.key &
export AIVA_MEMORY_SOCKET=./run/memory.sock AIVA_MEMORY_TOKEN=$TOKEN
aiva-memory capture "I live in Porto."
aiva-memory recall "Where do I live?"
```

## Tests

```sh
python -m pip install -e '.[dev]'
python -m pytest tests/aiva                 # the AIVA suites
python -m unittest discover -s tests        # everything, as CI runs it
```

`tests/aiva/test_end_to_end.py` is the plan's final demonstration as
assertions; set `AIVA_DEMO_RECORD=out.json` to keep its receipts.
