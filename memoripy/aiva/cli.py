"""``aiva-memory``: owner-facing command line client for ``aiva-memoryd``.

Every operation is explicit: correct, narrow, suppress, and the
preview/commit/status erase workflow are separate commands, never one
ambiguous "forget" button. The socket and capability token come from
``--socket``/``--token`` or ``AIVA_MEMORY_SOCKET``/``AIVA_MEMORY_TOKEN``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from typing import Any

from .client import AivaClientError, AivaMemoryClient


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aiva-memory", description="Inspect and control AIVA memory.")
    parser.add_argument("--socket", default=os.environ.get("AIVA_MEMORY_SOCKET", "/run/aiva-memory/memory.sock"))
    parser.add_argument("--token", default=os.environ.get("AIVA_MEMORY_TOKEN"))
    sub = parser.add_subparsers(dest="command", required=True)

    capture = sub.add_parser("capture", help="record an owner statement as evidence")
    capture.add_argument("text")
    capture.add_argument("--source-class", default="owner_message")
    capture.add_argument("--project")
    capture.add_argument("--session")
    capture.add_argument("--wait-ms", type=int, default=5000)

    recall = sub.add_parser("recall")
    recall.add_argument("query")
    recall.add_argument("--project")
    recall.add_argument("--limit", type=int, default=10)
    recall.add_argument("--debug", action="store_true")

    context = sub.add_parser("context")
    context.add_argument("--focus", default="")
    context.add_argument("--project")
    context.add_argument("--activity")
    context.add_argument("--max-tokens", type=int, default=1200)

    for name in ("inspect", "explain", "history"):
        item = sub.add_parser(name)
        item.add_argument("memory_id")

    correct = sub.add_parser("correct", help="change the current interpretation, keeping history")
    correct.add_argument("memory_id")
    correct.add_argument("statement")
    correct.add_argument("--expected-revision", type=int)
    correct.add_argument("--reason")

    narrow = sub.add_parser("narrow", help="change where a memory applies")
    narrow.add_argument("memory_id")
    narrow.add_argument("--scope", required=True, choices=("personal", "project", "activity", "session"))
    narrow.add_argument("--project", action="append", default=[])
    narrow.add_argument("--activity")
    narrow.add_argument("--session")
    narrow.add_argument("--expected-revision", type=int)

    suppress = sub.add_parser("suppress", help="stop normal retrieval without erasing")
    suppress.add_argument("--memory", action="append", default=[])
    suppress.add_argument("--evidence", action="append", default=[])
    suppress.add_argument("--restore", action="store_true")

    erase = sub.add_parser("erase", help="explicit, auditable erasure")
    erase_sub = erase.add_subparsers(dest="erase_command", required=True)
    preview = erase_sub.add_parser("preview")
    target = preview.add_mutually_exclusive_group(required=True)
    target.add_argument("--memory", action="append")
    target.add_argument("--evidence", action="append")
    target.add_argument("--session")
    target.add_argument("--project")
    target.add_argument("--episode")
    target.add_argument("--all", action="store_true")
    preview.add_argument("--shared-evidence", choices=("keep_shared", "partial_redaction", "whole_source"), default="keep_shared")
    commit = erase_sub.add_parser("commit")
    commit.add_argument("request_id")
    commit.add_argument("digest")
    status = erase_sub.add_parser("status")
    status.add_argument("request_id")

    changes = sub.add_parser("changes")
    changes.add_argument("--cursor", type=int, default=0)

    sub.add_parser("health")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not args.token:
        raise SystemExit("aiva-memory: a capability token is required (--token or AIVA_MEMORY_TOKEN)")
    with AivaMemoryClient(args.socket, args.token) as client:
        command = args.command
        if command == "capture":
            params: dict[str, Any] = {
                "events": [
                    {
                        "source_event_id": f"cli:{uuid.uuid4().hex}",
                        "source_class": args.source_class,
                        "content": args.text,
                        "occurred_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    }
                ],
                "await_materialized_ms": args.wait_ms,
            }
            origin = {key: value for key, value in (("project_id", args.project), ("session_id", args.session)) if value}
            if origin:
                params["origin"] = origin
            return client.call("capture", params)
        if command == "recall":
            params = {"query": args.query, "limit": args.limit, "include_debug": args.debug}
            if args.project:
                params["project_id"] = args.project
            return client.call("recall", params)
        if command == "context":
            params = {"focus": args.focus, "max_tokens": args.max_tokens}
            if args.project:
                params["project_id"] = args.project
            if args.activity:
                params["activity_id"] = args.activity
            return client.call("context.build", params)
        if command in ("inspect", "explain", "history"):
            return client.call(command, {"memory_id": args.memory_id})
        if command == "correct":
            params = {"memory_id": args.memory_id, "statement": args.statement}
            if args.expected_revision is not None:
                params["expected_revision"] = args.expected_revision
            if args.reason:
                params["reason"] = args.reason
            return client.call("correct", params)
        if command == "narrow":
            params = {"memory_id": args.memory_id, "scope": args.scope}
            if args.project:
                params["project_ids"] = args.project
            if args.activity:
                params["activity_id"] = args.activity
            if args.session:
                params["session_id"] = args.session
            if args.expected_revision is not None:
                params["expected_revision"] = args.expected_revision
            return client.call("applicability.update", params)
        if command == "suppress":
            params = {"restore": args.restore}
            if args.memory:
                params["memory_ids"] = args.memory
            if args.evidence:
                params["evidence_ids"] = args.evidence
            return client.call("suppress", params)
        if command == "erase":
            if args.erase_command == "preview":
                if args.memory:
                    boundary: dict[str, Any] = {"memory_ids": args.memory}
                elif args.evidence:
                    boundary = {"evidence_ids": args.evidence}
                elif args.session:
                    boundary = {"session_id": args.session}
                elif args.project:
                    boundary = {"project_id": args.project}
                elif args.episode:
                    boundary = {"episode_id": args.episode}
                else:
                    boundary = {"all": True}
                return client.call("erase.preview", {"boundary": boundary, "shared_evidence": args.shared_evidence})
            if args.erase_command == "commit":
                return client.call("erase.commit", {"request_id": args.request_id, "digest": args.digest})
            return client.call("erase.status", {"request_id": args.request_id})
        if command == "changes":
            return client.call("changes.read", {"cursor": args.cursor})
        return client.call("health")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _print(run(args))
    except AivaClientError as exc:
        _print({"error": exc.code, "message": exc.message, "details": exc.data.get("details", {})})
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
