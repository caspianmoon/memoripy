"""Reference Python client for ``aiva-memoryd`` (IPC v1).

The client speaks length-prefixed JSON-RPC over the daemon's Unix socket
and presents a capability token issued by AIVA's broker. It is synchronous:
one request is in flight per client at a time. Open several clients for
parallel requests.
"""

from __future__ import annotations

import itertools
import socket
from typing import Any

from .contracts import API_VERSION
from .protocol import DEFAULT_MAX_FRAME, FrameError, encode_frame, read_frame


class AivaClientError(Exception):
    """A typed error returned by the memory service."""

    def __init__(self, error: dict[str, Any]):
        data = error.get("data") or {}
        super().__init__(f"{data.get('error_code', 'error')}: {error.get('message', '')}")
        self.code = data.get("error_code", "internal")
        self.rpc_code = error.get("code")
        self.message = error.get("message", "")
        self.data = data
        self.retryable = bool(data.get("retryable"))


class AivaMemoryClient:
    def __init__(self, socket_path: str, token: str, *, timeout: float = 30.0, max_frame_bytes: int = DEFAULT_MAX_FRAME):
        self.socket_path = socket_path
        self.token = token
        self.timeout = timeout
        self.max_frame_bytes = max_frame_bytes
        self._ids = itertools.count(1)
        self._sock: socket.socket | None = None
        self._stream: Any = None
        self.session: dict[str, Any] | None = None

    def connect(self) -> AivaMemoryClient:
        """Open the session. Connecting an open client is a no-op, so
        ``with AivaMemoryClient(...).connect():`` holds one session, not two."""

        if self._sock is not None:
            return self
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout)
            sock.connect(self.socket_path)
            self._sock = sock
            self._stream = sock.makefile("rb")
            self.session = self.call("session.hello", {"api_version": API_VERSION, "capability": self.token})
        except BaseException:
            self.close()
            sock.close()
            raise
        return self

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
        if self._sock is not None:
            self._sock.close()
        self._sock = None
        self._stream = None
        self.session = None

    def __enter__(self) -> AivaMemoryClient:
        return self.connect()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def send(self, method: str, params: dict[str, Any] | None = None, *, request_id: Any = None) -> Any:
        if self._sock is None:
            raise ConnectionError("client is not connected")
        request_id = request_id if request_id is not None else next(self._ids)
        self._sock.sendall(encode_frame({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}))
        return request_id

    def receive(self) -> dict[str, Any]:
        message = read_frame(self._stream, self.max_frame_bytes)
        if message is None:
            raise ConnectionError("memory service closed the connection")
        return message

    def cancel(self, request_id: Any) -> None:
        assert self._sock is not None
        self._sock.sendall(encode_frame({"jsonrpc": "2.0", "method": "$/cancel", "params": {"id": request_id}}))

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
        deadline_ms: int | None = None,
    ) -> dict[str, Any]:
        params = dict(params or {})
        meta = {}
        if idempotency_key:
            meta["idempotency_key"] = idempotency_key
        if deadline_ms:
            meta["deadline_ms"] = deadline_ms
        if meta:
            params["meta"] = meta
        request_id = self.send(method, params)
        while True:
            try:
                message = self.receive()
            except FrameError as exc:
                raise ConnectionError(str(exc)) from exc
            if message.get("id") != request_id:
                continue
            if "error" in message:
                raise AivaClientError(message["error"])
            return message["result"]

    # -- conveniences -------------------------------------------------------------

    def capture(self, events: list[dict[str, Any]], *, origin: dict[str, Any] | None = None,
                await_materialized_ms: int | None = None, idempotency_key: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"events": events}
        if origin:
            params["origin"] = origin
        if await_materialized_ms is not None:
            params["await_materialized_ms"] = await_materialized_ms
        return self.call("capture", params, idempotency_key=idempotency_key)

    def recall(self, query: str, **kwargs: Any) -> dict[str, Any]:
        return self.call("recall", {"query": query, **kwargs})

    def context(self, **kwargs: Any) -> dict[str, Any]:
        return self.call("context.build", kwargs)

    def correct(self, memory_id: str, statement: str, **kwargs: Any) -> dict[str, Any]:
        idempotency_key = kwargs.pop("idempotency_key", None)
        return self.call("correct", {"memory_id": memory_id, "statement": statement, **kwargs}, idempotency_key=idempotency_key)

    def changes(self, cursor: int = 0, **kwargs: Any) -> dict[str, Any]:
        return self.call("changes.read", {"cursor": cursor, **kwargs})

    def health(self) -> dict[str, Any]:
        return self.call("health")
