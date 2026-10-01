"""``aiva-memoryd``: the AIVA memory service executable.

The process hosts memory only. It does not run AIVA's conversation loop, a
personality, an agent harness, or a general task scheduler; its background
workers run memory jobs (extraction, embeddings, reflection, revalidation,
maintenance) and nothing else.

Subcommands::

    aiva-memoryd serve        --store DIR --socket PATH --broker-key FILE [--config FILE]
    aiva-memoryd init-key     --broker-key FILE
    aiva-memoryd issue-token  --broker-key FILE --owner ID --principal ID --profile NAME [--ttl S] [--uid N]
    aiva-memoryd check-sqlite [--policy strict|permissive] [--attestation FILE]
    aiva-memoryd restore      --store DIR --backup-id ID     (service must be stopped)
    aiva-memoryd health       --socket PATH --token TOKEN
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import socket
import sys
import threading
from pathlib import Path
from typing import Any

from ..repositories.sqlite import SQLiteStoreConfig
from ..repositories.sqlite_runtime import enforce_policy, probe_sqlite
from .capabilities import PROFILES, create_key, issue_token, load_key
from .config import AivaConfig, ReflectionConfig
from .facade import AivaMemory
from .protocol import MemoryServer, ServerConfig
from .providers import (
    HashingEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleExtractionProvider,
    ProviderSet,
)
from .service import AivaService

LOCK_NAME = "daemon.lock"


class StoreLock:
    """Exclusive advisory lock so only one daemon serves a store."""

    def __init__(self, directory: Path):
        self.path = directory / LOCK_NAME
        self._handle: Any = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle = open(self.path, "a+")
        try:
            if os.name == "nt":  # pragma: no cover - the daemon targets Linux; Windows is best effort
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise SystemExit(f"aiva-memoryd: store {self.path.parent} is already served by another process") from exc
        self._handle = handle

    def held_elsewhere(self) -> bool:
        try:
            self.acquire()
        except SystemExit:
            return True
        self.release()
        return False

    def release(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def load_config(path: str | None) -> tuple[AivaConfig, ProviderSet, dict[str, Any]]:
    raw: dict[str, Any] = {}
    if path:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    store = SQLiteStoreConfig(
        sqlite_policy=raw.get("sqlite_policy", "strict"),
        sqlite_attestation=raw.get("sqlite_attestation"),
        synchronous=raw.get("synchronous", "FULL"),
    )
    reflection = ReflectionConfig(**raw.get("reflection", {}))
    config = AivaConfig(
        store=store,
        workers=int(raw.get("workers", 2)),
        secrets_policy=raw.get("secrets_policy", "redact"),
        external_retention=tuple(raw.get("external_retention", ())),
        reflection=reflection,
        backup_retention=int(raw.get("backup_retention", 5)),
        other_project_expansion=bool(raw.get("other_project_expansion", True)),
    )
    providers = ProviderSet()
    embedding = raw.get("embedding")
    if embedding:
        kind = embedding.get("kind")
        if kind == "hashing":
            providers.embedding = HashingEmbeddingProvider(int(embedding.get("dimensions", 256)))
        elif kind == "openai-compatible":
            providers.embedding = OpenAICompatibleEmbeddingProvider(
                base_url=embedding["base_url"],
                model=embedding["model"],
                dimensions=int(embedding["dimensions"]),
                api_key=os.environ.get(embedding.get("api_key_env", "")) if embedding.get("api_key_env") else None,
            )
        else:
            raise SystemExit(f"unknown embedding provider kind {kind!r}")
        if "semantic_relevance_floor" in embedding:
            providers.semantic_relevance_floor = float(embedding["semantic_relevance_floor"])
    extraction = raw.get("extraction")
    if extraction:
        if extraction.get("kind") != "openai-compatible":
            raise SystemExit(f"unknown extraction provider kind {extraction.get('kind')!r}")
        providers.extraction = OpenAICompatibleExtractionProvider(
            base_url=extraction["base_url"],
            model=extraction["model"],
            api_key=os.environ.get(extraction.get("api_key_env", "")) if extraction.get("api_key_env") else None,
            timeout=float(extraction.get("timeout_s", 60.0)),
            json_mode=bool(extraction.get("json_mode", True)),
            request_options=extraction.get("request_options") or None,
        )
    return config, providers, raw.get("server", {})


def _warm_quietly(memory: AivaMemory) -> None:
    with contextlib.suppress(Exception):
        memory.warm()


def _notify_systemd(message: str) -> None:
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    with contextlib.suppress(OSError), socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.connect(address)
        sock.sendall(message.encode("utf-8"))


def serve(args: argparse.Namespace) -> int:
    store_dir = Path(args.store)
    config, providers, server_raw = load_config(args.config)
    if args.workers is not None:
        config.workers = args.workers
    if args.sqlite_policy:
        config.store.sqlite_policy = args.sqlite_policy
    lock = StoreLock(store_dir)
    lock.acquire()
    key = load_key(args.broker_key, allow_group_read=args.allow_group_read_key)
    memory = AivaMemory.open(store_dir, config=config, providers=providers)
    allowed = frozenset(int(uid) for uid in (args.allowed_uid or server_raw.get("allowed_uids", []))) or None
    server_config = ServerConfig(
        socket_path=args.socket,
        socket_mode=int(str(args.socket_mode), 8),
        max_connections=int(server_raw.get("max_connections", 64)),
        max_inflight_per_connection=int(server_raw.get("max_inflight_per_connection", 16)),
        max_inflight_total=int(server_raw.get("max_inflight_total", 64)),
        handler_threads=int(server_raw.get("handler_threads", 8)),
        default_deadline_ms=int(server_raw.get("default_deadline_ms", 30000)),
        allowed_uids=allowed,
        revoked_token_ids=set(server_raw.get("revoked_token_ids", [])),
    )
    server = MemoryServer(AivaService(memory), key, server_config)
    server.bind()
    stop = threading.Event()

    def handle_signal(signum: int, frame: Any) -> None:
        del signum, frame
        stop.set()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    server.start()
    health = memory.health()
    print(
        json.dumps(
            {
                "event": "ready",
                "socket": args.socket,
                "store_id": health["store"]["store_id"],
                "sqlite": health["sqlite"]["version"],
                "wal_reset_fix": health["sqlite"]["wal_reset_fix"],
                "status": health["status"],
                "pid": os.getpid(),
            }
        ),
        flush=True,
    )
    _notify_systemd("READY=1\nSTATUS=serving memory")
    # Load vector partitions in the background; queries are served meanwhile.
    threading.Thread(target=_warm_quietly, args=(memory,), name="aiva-memory-warm", daemon=True).start()
    try:
        while not stop.wait(1.0):
            pass
    finally:
        _notify_systemd("STOPPING=1")
        server.shutdown()
        memory.close()
        lock.release()
        print(json.dumps({"event": "stopped"}), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aiva-memoryd", description="AIVA memory service (memory only).")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_parser = sub.add_parser("serve")
    serve_parser.add_argument("--store", required=True)
    serve_parser.add_argument("--socket", required=True)
    serve_parser.add_argument("--broker-key", required=True)
    serve_parser.add_argument("--config")
    serve_parser.add_argument("--workers", type=int)
    serve_parser.add_argument("--allowed-uid", type=int, action="append")
    serve_parser.add_argument("--socket-mode", default="600")
    serve_parser.add_argument("--sqlite-policy", choices=("strict", "permissive"))
    serve_parser.add_argument("--allow-group-read-key", action="store_true", help="for the separated-identity deployment")

    key_parser = sub.add_parser("init-key")
    key_parser.add_argument("--broker-key", required=True)

    token_parser = sub.add_parser("issue-token")
    token_parser.add_argument("--broker-key", required=True)
    token_parser.add_argument("--owner", required=True)
    token_parser.add_argument("--principal", required=True)
    token_parser.add_argument("--profile", choices=sorted(PROFILES))
    token_parser.add_argument("--capability", action="append", default=[])
    token_parser.add_argument("--source", action="append", default=[])
    token_parser.add_argument("--project", action="append")
    token_parser.add_argument("--attestor")
    token_parser.add_argument("--ttl", type=int, default=3600)
    token_parser.add_argument("--uid", type=int)
    token_parser.add_argument("--allow-group-read-key", action="store_true")

    sqlite_parser = sub.add_parser("check-sqlite")
    sqlite_parser.add_argument("--policy", choices=("strict", "permissive"), default="strict")
    sqlite_parser.add_argument("--attestation")

    restore_parser = sub.add_parser("restore")
    restore_parser.add_argument("--store", required=True)
    restore_parser.add_argument("--backup-id", required=True)

    health_parser = sub.add_parser("health")
    health_parser.add_argument("--socket", required=True)
    health_parser.add_argument("--token", default=os.environ.get("AIVA_MEMORY_TOKEN"))

    args = parser.parse_args(argv)
    if args.command == "serve":
        return serve(args)
    if args.command == "init-key":
        create_key(args.broker_key)
        print(json.dumps({"broker_key": args.broker_key, "mode": "0600"}))
        return 0
    if args.command == "issue-token":
        key = load_key(args.broker_key, allow_group_read=args.allow_group_read_key)
        profile = PROFILES.get(args.profile or "", {"capabilities": [], "source_classes": []})
        token = issue_token(
            key,
            principal=args.principal,
            owner=args.owner,
            capabilities=[*profile["capabilities"], *args.capability],
            source_classes=[*profile["source_classes"], *args.source],
            projects=args.project,
            attestor=args.attestor,
            ttl_seconds=args.ttl,
            peer_uid=args.uid,
        )
        print(token)
        return 0
    if args.command == "check-sqlite":
        attestation = json.loads(Path(args.attestation).read_text()) if args.attestation else None
        report = probe_sqlite(attestation)
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        try:
            enforce_policy(report, args.policy)
        except Exception as exc:  # noqa: BLE001
            print(f"policy {args.policy}: FAIL ({exc})", file=sys.stderr)
            return 1
        return 0
    if args.command == "restore":
        from .privacy import restore_backup

        if StoreLock(Path(args.store)).held_elsewhere():
            print("aiva-memoryd: stop the service before restoring", file=sys.stderr)
            return 2
        print(json.dumps(restore_backup(args.store, args.backup_id), indent=2, sort_keys=True))
        return 0
    if args.command == "health":
        from .client import AivaMemoryClient

        with AivaMemoryClient(args.socket, args.token) as client:
            print(json.dumps(client.health(), indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
