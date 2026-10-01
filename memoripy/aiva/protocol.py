"""Versioned JSON-RPC 2.0 over a Unix-domain socket.

Framing: every message is a 4-byte big-endian unsigned length followed by
that many bytes of UTF-8 JSON. Frames larger than ``max_frame_bytes`` close
the connection. There is no TCP listener.

Session: the first request on a connection must be ``session.hello`` with a
broker-issued capability token. The server reads the peer's UID/PID from the
kernel (``SO_PEERCRED`` on Linux, ``LOCAL_PEERCRED`` on macOS) and passes it
to token verification; a token bound to a UID only works from that UID. The
optional ``allowed_uids`` list rejects other UIDs before any frame is read.

Concurrency and backpressure: each connection may have at most
``max_inflight_per_connection`` requests running; the server as a whole at
most ``max_inflight_total``. Requests beyond either limit get an immediate
``overloaded`` error instead of queueing without bound. Each request carries
a deadline (``meta.deadline_ms`` or the server default) and can be cancelled
with a ``$/cancel`` notification naming its id; handlers check both at safe
points, and writes that have not started are never executed after their
deadline.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import stat
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from ..authority import CallerAuthority
from .capabilities import TokenError, verify_token
from .contracts import API_VERSION, AivaError, InvalidRequestError, OverloadedError, PermissionDeniedError
from .schema import REQUEST_ENVELOPE, SchemaValidationError, validate
from .service import AivaService

HEADER = struct.Struct(">I")
DEFAULT_MAX_FRAME = 1 << 20


class FrameError(Exception):
    pass


def encode_frame(payload: Any) -> bytes:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    return HEADER.pack(len(body)) + body


def read_exact(stream: BinaryIO, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise FrameError("connection closed mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream: BinaryIO, max_bytes: int = DEFAULT_MAX_FRAME) -> Any | None:
    header = stream.read(HEADER.size)
    if not header:
        return None
    if len(header) < HEADER.size:
        header += read_exact(stream, HEADER.size - len(header))
    (length,) = HEADER.unpack(header)
    if length > max_bytes:
        raise FrameError(f"frame of {length} bytes exceeds the {max_bytes} byte limit")
    body = read_exact(stream, length)
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise FrameError("frame is not valid UTF-8 JSON") from exc


def peer_credentials(sock: socket.socket) -> dict[str, Any]:
    """Kernel-reported credentials of the connected peer."""

    try:
        if hasattr(socket, "SO_PEERCRED"):
            data = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            pid, uid, gid = struct.unpack("3i", data)
            return {"pid": pid, "uid": uid, "gid": gid, "source": "SO_PEERCRED"}
        if sys.platform == "darwin":
            sol_local = 0
            local_peercred = getattr(socket, "LOCAL_PEERCRED", 0x001)
            data = sock.getsockopt(sol_local, local_peercred, 4 + 4 + 2 + 2 + 16 * 4)
            _version, uid = struct.unpack_from("II", data, 0)
            pid = None
            with contextlib.suppress(OSError):
                pid = struct.unpack("i", sock.getsockopt(sol_local, 0x002, 4))[0]
            return {"pid": pid, "uid": uid, "source": "LOCAL_PEERCRED"}
    except OSError:
        return {}
    return {}


@dataclass
class ServerConfig:
    socket_path: str
    socket_mode: int = 0o600
    max_frame_bytes: int = DEFAULT_MAX_FRAME
    max_connections: int = 64
    max_inflight_per_connection: int = 16
    max_inflight_total: int = 64
    handler_threads: int = 8
    default_deadline_ms: int = 30000
    idle_timeout_s: float = 600.0
    allowed_uids: frozenset[int] | None = None
    revoked_token_ids: set[str] = field(default_factory=set)


class MemoryServer:
    def __init__(self, service: AivaService, broker_key: bytes, config: ServerConfig):
        self.service = service
        self.broker_key = broker_key
        self.config = config
        self._socket: socket.socket | None = None
        self._executor = ThreadPoolExecutor(max_workers=max(config.handler_threads, 1), thread_name_prefix="aiva-memory-rpc")
        self._connections: set[_Connection] = set()
        self._lock = threading.Lock()
        self._inflight = 0
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = {"connections": 0, "rejected_connections": 0, "requests": 0, "errors": 0, "overloaded": 0}

    # -- socket ------------------------------------------------------------------

    def bind(self) -> None:
        listen_fds = os.environ.get("LISTEN_FDS")
        if listen_fds and os.environ.get("LISTEN_PID") == str(os.getpid()):
            # systemd socket activation: the listening socket is fd 3.
            self._socket = socket.socket(fileno=3)
            return
        path = Path(self.config.socket_path)
        parent = path.parent
        if not parent.exists():
            parent.mkdir(parents=True, mode=0o700)
        mode = stat.S_IMODE(parent.stat().st_mode)
        if mode & 0o002:
            raise PermissionError(f"socket directory {parent} is world-writable; refusing to bind")
        if path.exists() or path.is_symlink():
            if not stat.S_ISSOCK(path.lstat().st_mode):
                raise FileExistsError(f"{path} exists and is not a socket")
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(str(path))
                raise FileExistsError(f"another server is listening on {path}")
            except (ConnectionRefusedError, FileNotFoundError):
                path.unlink()
            finally:
                probe.close()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        previous = os.umask(0o177)
        try:
            sock.bind(str(path))
        finally:
            os.umask(previous)
        os.chmod(path, self.config.socket_mode)
        sock.listen(min(self.config.max_connections, 128))
        self._socket = sock

    def start(self) -> None:
        if self._socket is None:
            self.bind()
        self._thread = threading.Thread(target=self.serve_forever, name="aiva-memory-accept", daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        if self._socket is None:
            self.bind()
        assert self._socket is not None
        self._socket.settimeout(0.5)
        while not self._stopping.is_set():
            try:
                client, _ = self._socket.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._stopping.is_set():
                    break
                raise
            peer = peer_credentials(client)
            with self._lock:
                too_many = len(self._connections) >= self.config.max_connections
            if too_many or (self.config.allowed_uids is not None and peer.get("uid") not in self.config.allowed_uids):
                self.stats["rejected_connections"] += 1
                with contextlib.suppress(OSError):
                    client.close()
                continue
            connection = _Connection(self, client, peer)
            with self._lock:
                self._connections.add(connection)
            self.stats["connections"] += 1
            threading.Thread(target=connection.run, name="aiva-memory-conn", daemon=True).start()

    def shutdown(self) -> None:
        self._stopping.set()
        if self._socket is not None:
            with contextlib.suppress(OSError):
                self._socket.close()
        with self._lock:
            connections = list(self._connections)
        for connection in connections:
            connection.close()
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._thread is not None:
            self._thread.join(timeout=5)
        if not os.environ.get("LISTEN_FDS"):
            with contextlib.suppress(FileNotFoundError, OSError):
                path = Path(self.config.socket_path)
                if path.exists() and stat.S_ISSOCK(path.lstat().st_mode):
                    path.unlink()

    # -- admission of in-flight work -------------------------------------------------

    def _acquire(self) -> bool:
        with self._lock:
            if self._inflight >= self.config.max_inflight_total:
                return False
            self._inflight += 1
            return True

    def _release(self) -> None:
        with self._lock:
            self._inflight -= 1

    def _forget(self, connection: _Connection) -> None:
        with self._lock:
            self._connections.discard(connection)


class _Connection:
    def __init__(self, server: MemoryServer, sock: socket.socket, peer: dict[str, Any]):
        self.server = server
        self.sock = sock
        self.peer = peer
        self.authority: CallerAuthority | None = None
        self._send_lock = threading.Lock()
        self._inflight: dict[Any, threading.Event] = {}
        self._inflight_lock = threading.Lock()
        self._closed = threading.Event()

    def run(self) -> None:
        stream = self.sock.makefile("rb")
        self.sock.settimeout(self.server.config.idle_timeout_s)
        try:
            while not self._closed.is_set():
                try:
                    message = read_frame(stream, self.server.config.max_frame_bytes)
                except FrameError as exc:
                    self._send_error(None, InvalidRequestError(str(exc)))
                    break
                except (TimeoutError, OSError):
                    break
                if message is None:
                    break
                self._dispatch(message)
        finally:
            with contextlib.suppress(OSError):
                stream.close()
            self.close()

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        with self._inflight_lock:
            for event in self._inflight.values():
                event.set()
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self.sock.close()
        self.server._forget(self)

    def _send(self, payload: dict[str, Any]) -> None:
        frame = encode_frame(payload)
        with self._send_lock:
            with contextlib.suppress(OSError):
                self.sock.sendall(frame)

    def _send_error(self, request_id: Any, exc: BaseException) -> None:
        self.server.stats["errors"] += 1
        error = self.server.service.error_payload(exc, request_id=str(request_id) if request_id is not None else "none", authority=self.authority)
        self._send({"jsonrpc": "2.0", "id": request_id, "error": error})

    def _dispatch(self, message: Any) -> None:
        request_id = message.get("id") if isinstance(message, dict) else None
        try:
            validate(message, REQUEST_ENVELOPE)
        except SchemaValidationError as exc:
            self._send_error(request_id, InvalidRequestError(f"invalid JSON-RPC envelope: {exc}"))
            return
        method = message["method"]
        params = message.get("params") or {}
        if method == "$/cancel":
            target = params.get("id")
            with self._inflight_lock:
                event = self._inflight.get(target)
            if event is not None:
                event.set()
            return
        if request_id is None:
            return  # notifications other than $/cancel are ignored
        if method == "session.hello":
            self._hello(request_id, params)
            return
        if self.authority is None:
            self._send_error(request_id, PermissionDeniedError("session.hello with a capability token is required first"))
            return
        if self.authority.expires_at is not None and self.authority.expires_at <= time.time():
            self.authority = None
            self._send_error(request_id, PermissionDeniedError("capability token expired; send session.hello again"))
            return
        with self._inflight_lock:
            busy = len(self._inflight) >= self.server.config.max_inflight_per_connection or request_id in self._inflight
            if not busy:
                self._inflight[request_id] = threading.Event()
                cancel = self._inflight[request_id]
        if busy:
            self.server.stats["overloaded"] += 1
            self._send_error(request_id, OverloadedError("too many requests in flight on this connection"))
            return
        if not self.server._acquire():
            with self._inflight_lock:
                self._inflight.pop(request_id, None)
            self.server.stats["overloaded"] += 1
            self._send_error(request_id, OverloadedError("memory service is at capacity; retry later"))
            return
        deadline = time.monotonic() + self.server.config.default_deadline_ms / 1000.0
        authority = self.authority
        try:
            self.server._executor.submit(self._execute, request_id, method, params, authority, deadline, cancel)
        except RuntimeError:
            self.server._release()
            with self._inflight_lock:
                self._inflight.pop(request_id, None)
            self._send_error(request_id, OverloadedError("memory service is shutting down"))

    def _execute(self, request_id: Any, method: str, params: dict[str, Any], authority: CallerAuthority, deadline: float,
                 cancel: threading.Event) -> None:
        self.server.stats["requests"] += 1
        try:
            result = self.server.service.call(
                method, params, authority, request_id=str(request_id), deadline=deadline, cancelled=cancel.is_set
            )
            self._send({"jsonrpc": "2.0", "id": request_id, "result": result})
        except AivaError as exc:
            self._send_error(request_id, exc)
        except PermissionError as exc:
            self._send_error(request_id, PermissionDeniedError(str(exc)))
        except Exception as exc:  # noqa: BLE001 - never leak internals to the client
            self._send_error(request_id, AivaError(f"internal error ({type(exc).__name__})"))
        finally:
            self.server._release()
            with self._inflight_lock:
                self._inflight.pop(request_id, None)

    def _hello(self, request_id: Any, params: dict[str, Any]) -> None:
        try:
            from .schema import validate_params

            validate_params("session.hello", params)
            authority = verify_token(
                self.server.broker_key,
                params["capability"],
                peer=self.peer,
                revoked=self.server.config.revoked_token_ids,
            )
        except (SchemaValidationError, TokenError, PermissionError, ValueError) as exc:
            self.authority = None
            self._send_error(request_id, PermissionDeniedError(f"session rejected: {exc}"))
            return
        self.authority = authority
        self._send(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": self.server.service.result_envelope(
                    {
                        "principal": authority.principal_id,
                        "capabilities": sorted(authority.capabilities),
                        "source_classes": sorted(authority.source_classes),
                        "projects": None if authority.projects is None else sorted(authority.projects),
                        "expires_at": authority.expires_at,
                        "peer_uid": self.peer.get("uid"),
                        "api_version": API_VERSION,
                        "methods": self.server.service.methods,
                    },
                    authority,
                    request_id=str(request_id),
                    method="session.hello",
                ),
            }
        )
