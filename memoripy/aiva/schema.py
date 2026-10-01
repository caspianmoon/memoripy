"""JSON Schemas for the AIVA memory IPC contract, version 1.

The schemas are defined here once and exported to ``schemas/aiva/v1`` with
``python -m memoripy.aiva.schema --write schemas/aiva/v1``; a test checks the
exported files stay in sync. The daemon validates every request's params
against these schemas before dispatch, and the typed contracts in
:mod:`memoripy.aiva.contracts` validate again with semantic checks
(timestamps, enum combinations, authority-bearing fields).

The validator implements the subset of JSON Schema 2020-12 used here:
``type``, ``properties``, ``required``, ``additionalProperties``, ``items``,
``enum``, ``const``, ``minLength``, ``maxLength``, ``minimum``, ``maximum``,
``minItems``, ``maxItems``, ``minProperties``, ``maxProperties``, ``pattern``,
``anyOf``, ``$ref`` to ``#/$defs``, and ``format: date-time``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from ..authority import ALL_CAPABILITIES, SOURCE_CLASSES
from .contracts import (
    API_VERSION,
    APPLICABILITY_SCOPES,
    FEEDBACK_KINDS,
    MODALITIES,
    OUTCOME_STATUSES,
    RECALL_MODES,
    RETENTION_POLICIES,
    SHARED_EVIDENCE_POLICIES,
    ErrorCode,
)

SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
BASE_ID = "https://memoripy.dev/schemas/aiva/v1/"

ID = {"type": "string", "minLength": 1, "maxLength": 200}
SHORT = {"type": "string", "maxLength": 500}
TIMESTAMP = {"type": "string", "format": "date-time", "maxLength": 64}
NONNEG = {"type": "integer", "minimum": 0}
ID_LIST = {"type": "array", "items": ID, "maxItems": 1000}
META = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 200},
        "deadline_ms": {"type": "integer", "minimum": 1, "maximum": 600000},
        "request_id": ID,
    },
}
SCALAR_MAP = {
    "type": "object",
    "maxProperties": 32,
    "additionalProperties": {"type": ["string", "number", "boolean", "null"], "maxLength": 500},
}


def _object(properties: dict[str, Any], required: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    properties = {"meta": {"$ref": "#/$defs/meta"}, **properties}
    schema: dict[str, Any] = {"type": "object", "additionalProperties": False, "properties": properties}
    if required:
        schema["required"] = required
    schema.update(extra)
    return schema


SCOPE_HINTS = {
    "project_id": ID,
    "activity_id": ID,
    "session_id": ID,
    "include_other_projects": {"type": "boolean"},
    "other_project_ids": {"type": "array", "items": ID, "maxItems": 64},
}

CAPTURE_EVENT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["source_event_id", "source_class", "content", "occurred_at"],
    "properties": {
        "source_event_id": ID,
        "source_class": {"enum": sorted(SOURCE_CLASSES)},
        "content": {"type": "string", "minLength": 1, "maxLength": 20000},
        "occurred_at": TIMESTAMP,
        "speaker": ID,
        "author": ID,
        "modality": {"enum": sorted(MODALITIES)},
        "source_refs": {
            "type": "array",
            "maxItems": 16,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "ref"],
                "properties": {"kind": ID, "ref": {"type": "string", "minLength": 1, "maxLength": 1000}, "label": SHORT},
            },
        },
        "derived_from": {"type": "array", "items": ID, "maxItems": 64},
        "attested": SCALAR_MAP,
        "outcome": {
            "type": "object",
            "additionalProperties": False,
            "required": ["method", "status"],
            "properties": {
                "method": {"type": "string", "minLength": 1, "maxLength": 500},
                "status": {"enum": sorted(OUTCOME_STATUSES)},
                "task_ref": ID,
                "attempt_id": ID,
                "situation": SCALAR_MAP,
                "applied_lesson_id": ID,
            },
        },
        "participants": {"type": "array", "items": ID, "maxItems": 32},
        "artifact_refs": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 1000}, "maxItems": 32},
        "retention": {"enum": sorted(RETENTION_POLICIES)},
        "episode_id": ID,
        "language": {"type": "string", "maxLength": 16},
    },
}

METHODS: dict[str, dict[str, Any]] = {
    "session.hello": _object(
        {"api_version": {"const": API_VERSION}, "capability": {"type": "string", "minLength": 10, "maxLength": 8192}},
        ["api_version", "capability"],
    ),
    "capture": _object(
        {
            "events": {"type": "array", "minItems": 1, "maxItems": 64, "items": {"$ref": "#/$defs/capture_event"}},
            "origin": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "session_id": ID,
                    "activity_id": ID,
                    "project_id": ID,
                    "project_name": ID,
                    "application": ID,
                    "connector": ID,
                    "source_document": ID,
                },
            },
            "await_materialized_ms": {"type": "integer", "minimum": 0, "maximum": 120000},
        },
        ["events"],
    ),
    "capture.status": _object({"capture_id": ID}, ["capture_id"]),
    "capture.await": _object({"capture_id": ID, "timeout_ms": {"type": "integer", "minimum": 0, "maximum": 120000}}, ["capture_id"]),
    "recall": _object(
        {
            "query": {"type": "string", "minLength": 1, "maxLength": 4000},
            **SCOPE_HINTS,
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            "kinds": {"type": "array", "items": ID, "maxItems": 64},
            "mode": {"enum": sorted(RECALL_MODES)},
            "valid_at": TIMESTAMP,
            "known_at": TIMESTAMP,
            "min_revision": NONNEG,
            "include_debug": {"type": "boolean"},
            "include_pending": {"type": "boolean"},
        },
        ["query"],
    ),
    "context.build": _object(
        {
            **SCOPE_HINTS,
            "focus": {"type": "string", "maxLength": 8000},
            "task_ref": ID,
            "resource_ids": {"type": "array", "items": ID, "maxItems": 64},
            "max_tokens": {"type": "integer", "minimum": 16, "maximum": 200000},
            "min_revision": NONNEG,
            "mode": {"enum": sorted(RECALL_MODES)},
            "include_debug": {"type": "boolean"},
            "tokenizer": ID,
            "relevant_limit": {"type": "integer", "minimum": 0, "maximum": 100},
        }
    ),
    "working_set.update": _object(
        {
            "activity_id": ID,
            "project_id": ID,
            "session_id": ID,
            "task_ref": ID,
            "focus": {"type": "string", "maxLength": 4000},
            "resource_refs": {
                "type": "array",
                "maxItems": 64,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "id"],
                    "properties": {"kind": ID, "id": {"type": "string", "minLength": 1, "maxLength": 1000}, "volatile": {"type": "boolean"}, "label": SHORT},
                },
            },
            "add": {
                "type": "array",
                "maxItems": 64,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["memory_id"],
                    "properties": {"memory_id": ID, "pinned": {"type": "boolean"}, "ttl_seconds": {"type": "integer", "minimum": 1}, "reason": SHORT},
                },
            },
            "remove": {"type": "array", "items": ID, "maxItems": 64},
            "ttl_seconds": {"type": "integer", "minimum": 1},
            "acknowledge_cursor": NONNEG,
            "expected_revision": NONNEG,
        },
        ["activity_id"],
    ),
    "working_set.get": _object({"activity_id": ID}, ["activity_id"]),
    "inspect": _object({"memory_id": ID}, ["memory_id"]),
    "history": _object({"memory_id": ID}, ["memory_id"]),
    "explain": _object({"memory_id": ID}, ["memory_id"]),
    "correct": _object(
        {
            "memory_id": ID,
            "statement": {"type": "string", "minLength": 1, "maxLength": 20000},
            "expected_revision": NONNEG,
            "reason": SHORT,
            "valid_from": TIMESTAMP,
            "source_event_id": ID,
        },
        ["memory_id", "statement"],
    ),
    "applicability.update": _object(
        {
            "memory_id": ID,
            "scope": {"enum": sorted(APPLICABILITY_SCOPES)},
            "project_ids": {"type": "array", "items": ID, "maxItems": 64},
            "activity_id": ID,
            "session_id": ID,
            "valid_to": TIMESTAMP,
            "expected_revision": NONNEG,
            "reason": SHORT,
        },
        ["memory_id", "scope"],
    ),
    "suppress": _object(
        {"memory_ids": ID_LIST, "evidence_ids": ID_LIST, "reason": SHORT, "restore": {"type": "boolean"}},
        anyOf=[{"required": ["memory_ids"]}, {"required": ["evidence_ids"]}],
    ),
    "erase.preview": _object(
        {
            "boundary": {
                "type": "object",
                "additionalProperties": False,
                "minProperties": 1,
                "maxProperties": 1,
                "properties": {
                    "memory_ids": {**ID_LIST, "minItems": 1},
                    "evidence_ids": {**ID_LIST, "minItems": 1},
                    "source_event_ids": {**ID_LIST, "minItems": 1},
                    "episode_id": ID,
                    "session_id": ID,
                    "project_id": ID,
                    "time_range": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["start", "end"],
                        "properties": {"start": TIMESTAMP, "end": TIMESTAMP},
                    },
                    "all": {"const": True},
                },
            },
            "shared_evidence": {"enum": sorted(SHARED_EVIDENCE_POLICIES)},
            "include_derived": {"type": "boolean"},
        },
        ["boundary"],
    ),
    "erase.commit": _object({"request_id": ID, "digest": {"type": "string", "pattern": "^[0-9a-f]{64}$"}}, ["request_id", "digest"]),
    "erase.status": _object({"request_id": ID}, ["request_id"]),
    "feedback": _object(
        {
            "kind": {"enum": sorted(FEEDBACK_KINDS)},
            "memory_ids": {"type": "array", "items": ID, "maxItems": 64},
            "context_pack_id": ID,
            "task_ref": ID,
            "method": SHORT,
            "situation": SCALAR_MAP,
            "note": SHORT,
        },
        ["kind"],
    ),
    "maintenance.reflect": _object(
        {"project_id": ID, "episode_id": ID, "max_items": {"type": "integer", "minimum": 1, "maximum": 5000}, "budget_ms": {"type": "integer", "minimum": 10, "maximum": 60000}}
    ),
    "maintenance.status": _object({}),
    "changes.read": _object({"cursor": NONNEG, "limit": {"type": "integer", "minimum": 1, "maximum": 1000}, "project_id": ID}),
    "export": _object({"include_evidence": {"type": "boolean"}, "managed": {"type": "boolean"}}),
    "import.preview": _object({"snapshot": {"type": "object"}, "legacy_user_id": ID}, ["snapshot"]),
    "import.commit": _object({"snapshot": {"type": "object"}, "digest": {"type": "string", "pattern": "^[0-9a-f]{64}$"}, "legacy_user_id": ID}, ["snapshot", "digest"]),
    "backup.create": _object({"note": SHORT}),
    "health": _object({}),
    "capabilities": _object({}),
}

DEFS = {"meta": META, "capture_event": CAPTURE_EVENT}

REQUEST_ENVELOPE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["jsonrpc", "method"],
    "properties": {
        "jsonrpc": {"const": "2.0"},
        "id": {"type": ["string", "integer"], "maxLength": 200},
        "method": {"type": "string", "minLength": 1, "maxLength": 64},
        "params": {"type": "object"},
    },
}

RESPONSE_ENVELOPE = {
    "type": "object",
    "required": ["jsonrpc", "id"],
    "properties": {
        "jsonrpc": {"const": "2.0"},
        "id": {"type": ["string", "integer", "null"]},
        "result": {
            "type": "object",
            "required": ["api_version", "request_id", "owner", "revision", "privacy_epoch", "outcome", "data"],
            "properties": {
                "api_version": {"const": API_VERSION},
                "request_id": {"type": "string"},
                "owner": {"type": ["string", "null"]},
                "revision": {"type": ["integer", "null"]},
                "privacy_epoch": {"type": ["integer", "null"]},
                "outcome": {"type": "string"},
                "data": {"type": "object"},
            },
        },
        "error": {
            "type": "object",
            "required": ["code", "message", "data"],
            "properties": {
                "code": {"type": "integer"},
                "message": {"type": "string"},
                "data": {
                    "type": "object",
                    "required": ["api_version", "request_id", "outcome", "error_code"],
                    "properties": {
                        "api_version": {"const": API_VERSION},
                        "request_id": {"type": "string"},
                        "owner": {"type": ["string", "null"]},
                        "revision": {"type": ["integer", "null"]},
                        "privacy_epoch": {"type": ["integer", "null"]},
                        "outcome": {"const": "error"},
                        "error_code": {"enum": sorted(item.value for item in ErrorCode)},
                        "details": {"type": "object"},
                        "retryable": {"type": "boolean"},
                    },
                },
            },
        },
    },
}

CAPABILITY_CLAIMS = {
    "type": "object",
    "additionalProperties": False,
    "required": ["v", "sub", "own", "caps", "src", "iat", "exp", "jti", "aud"],
    "properties": {
        "v": {"const": 1},
        "sub": ID,
        "own": ID,
        "caps": {"type": "array", "items": {"enum": sorted(ALL_CAPABILITIES)}, "maxItems": 32},
        "src": {"type": "array", "items": {"enum": sorted(SOURCE_CLASSES)}, "maxItems": 16},
        "prj": {"type": ["array", "null"], "items": ID, "maxItems": 256},
        "att": {"type": ["string", "null"], "maxLength": 200},
        "uid": {"type": ["integer", "null"], "minimum": 0},
        "iat": {"type": "integer", "minimum": 0},
        "exp": {"type": "integer", "minimum": 0},
        "jti": ID,
        "aud": {"const": "aiva-memoryd"},
    },
}


class SchemaValidationError(ValueError):
    def __init__(self, path: str, message: str):
        super().__init__(f"{path or '$'}: {message}")
        self.path = path or "$"


_TYPE_CHECKS = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "null": lambda value: value is None,
}


def validate(value: Any, schema: dict[str, Any], *, defs: dict[str, Any] | None = None, path: str = "") -> None:
    defs = defs if defs is not None else DEFS
    if "$ref" in schema:
        name = schema["$ref"].removeprefix("#/$defs/")
        validate(value, defs[name], defs=defs, path=path)
        return
    if "anyOf" in schema:
        errors = []
        for option in schema["anyOf"]:
            try:
                validate(value, option, defs=defs, path=path)
                break
            except SchemaValidationError as exc:
                errors.append(str(exc))
        else:
            raise SchemaValidationError(path, "does not match any allowed form")
    if "const" in schema and value != schema["const"]:
        raise SchemaValidationError(path, f"must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaValidationError(path, "is not an allowed value")
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_TYPE_CHECKS[name](value) for name in types):
            raise SchemaValidationError(path, f"must be of type {'/'.join(types)}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            raise SchemaValidationError(path, "is too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaValidationError(path, "is too long")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            raise SchemaValidationError(path, "does not match the required pattern")
        if schema.get("format") == "date-time":
            from ..temporal import TemporalValidationError, parse_timestamp_strict

            try:
                parse_timestamp_strict(value, field=path or "value")
            except TemporalValidationError as exc:
                raise SchemaValidationError(path, str(exc)) from exc
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaValidationError(path, f"must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaValidationError(path, f"must be <= {schema['maximum']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            raise SchemaValidationError(path, "has too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaValidationError(path, "has too many items")
        if "items" in schema:
            for index, item in enumerate(value):
                validate(item, schema["items"], defs=defs, path=f"{path}[{index}]")
    if isinstance(value, dict):
        if len(value) < schema.get("minProperties", 0):
            raise SchemaValidationError(path, "has too few properties")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            raise SchemaValidationError(path, "has too many properties")
        for name in schema.get("required", []):
            if name not in value:
                raise SchemaValidationError(f"{path}.{name}" if path else name, "is required")
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for name, item in value.items():
            child = f"{path}.{name}" if path else name
            if name in properties:
                validate(item, properties[name], defs=defs, path=child)
            elif additional is False:
                raise SchemaValidationError(child, "is not an allowed field")
            elif isinstance(additional, dict):
                validate(item, additional, defs=defs, path=child)


def validate_params(method: str, params: Any) -> None:
    schema = METHODS.get(method)
    if schema is None:
        raise KeyError(method)
    validate(params, schema)


def document(name: str, schema: dict[str, Any], *, include_defs: bool = False) -> dict[str, Any]:
    payload = {"$schema": SCHEMA_DIALECT, "$id": f"{BASE_ID}{name}.json", "title": name}
    payload.update(schema)
    if include_defs:
        payload["$defs"] = DEFS
    return payload


def all_documents() -> dict[str, dict[str, Any]]:
    documents = {
        "request-envelope": document("request-envelope", REQUEST_ENVELOPE),
        "response-envelope": document("response-envelope", RESPONSE_ENVELOPE),
        "capability-claims": document("capability-claims", CAPABILITY_CLAIMS),
    }
    for method, schema in METHODS.items():
        name = "params." + method
        documents[name] = document(name, schema, include_defs=True)
    return documents


def write(directory: str | Path) -> list[Path]:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for name, payload in sorted(all_documents().items()):
        path = target / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export AIVA IPC v1 JSON Schemas")
    parser.add_argument("--write", metavar="DIRECTORY", required=True)
    args = parser.parse_args(argv)
    for path in write(args.write):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
