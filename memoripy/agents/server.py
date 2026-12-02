"""`memoripy ui`: the memory map and API on 127.0.0.1.

Every API call needs the per-run token printed in the URL, the Host header
must be the loopback address (no DNS-rebinding access from web pages), and
state-changing calls must come from the app's own origin.
"""

from __future__ import annotations

import json
import mimetypes
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .api import VERSION, AgentMemory

STATIC = Path(__file__).with_name("ui_static")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]"}

_FALLBACK = """<!doctype html><meta charset="utf-8"><title>Memoripy</title>
<body style="font:16px system-ui;margin:48px;max-width:640px">
<h1>Memoripy</h1><p>The UI bundle is missing. Build it with <code>cd ui && npm install && npm run build</code>,
or install a released package. The JSON API is running at <code>/api</code>.</p></body>"""


def make_handler(memory: AgentMemory, token: str, port: int):
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "Memoripy"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
            return

        # -- plumbing -----------------------------------------------------
        def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"), "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in _LOOPBACK_HOSTS

        def _authorized(self) -> bool:
            return secrets.compare_digest(self.headers.get("X-Memoripy-Token") or "", token)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 1_000_000:
                return {}
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}
            return payload if isinstance(payload, dict) else {}

        # -- static -------------------------------------------------------
        def _static(self, path: str) -> None:
            relative = unquote(path).lstrip("/") or "index.html"
            target = (STATIC / relative).resolve()
            if not str(target).startswith(str(STATIC.resolve())) or not target.is_file():
                target = STATIC / "index.html"
            if not target.is_file():
                self._send(HTTPStatus.OK, _FALLBACK.encode("utf-8"), "text/html; charset=utf-8")
                return
            content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
                content_type += "; charset=utf-8"
            csp = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                   "script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self._send(HTTPStatus.OK, target.read_bytes(), content_type, {"Content-Security-Policy": csp})

        # -- routes -------------------------------------------------------
        def do_HEAD(self) -> None:  # noqa: N802 - stdlib name
            self.do_GET()

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                self._json(HTTPStatus.FORBIDDEN, {"error": "bad host"})
                return
            url = urlparse(self.path)
            if not url.path.startswith("/api/"):
                self._static(url.path)
                return
            if url.path == "/api/health":
                self._json(HTTPStatus.OK, {"ok": True, "version": VERSION})
                return
            if not self._authorized():
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "missing or wrong token"})
                return
            query = {key: values[-1] for key, values in parse_qs(url.query).items()}
            parts = [unquote(part) for part in url.path.split("/") if part][1:]
            try:
                if parts == ["overview"]:
                    self._json(HTTPStatus.OK, memory.overview())
                elif parts == ["memories"]:
                    self._json(HTTPStatus.OK, memory.memories(
                        project=query.get("project") or None, kind=query.get("kind") or None,
                        status=query.get("status") or None, q=query.get("q") or None,
                        limit=max(1, min(int(query.get("limit") or 200), 2000))))
                elif len(parts) == 2 and parts[0] == "memories":
                    detail = memory.memory(parts[1])
                    self._json(HTTPStatus.OK if detail else HTTPStatus.NOT_FOUND, detail or {"error": "not found"})
                elif parts == ["graph"]:
                    self._json(HTTPStatus.OK, memory.graph(project=query.get("project") or None))
                elif parts == ["recall"]:
                    self._json(HTTPStatus.OK, memory.recall(query.get("q") or "", project=query.get("project") or None))
                elif parts == ["sessions"]:
                    self._json(HTTPStatus.OK, memory.sessions(project=query.get("project") or None))
                elif parts == ["review"]:
                    self._json(HTTPStatus.OK, memory.review())
                elif len(parts) == 2 and parts[0] == "ingest":
                    job = memory.job(parts[1])
                    self._json(HTTPStatus.OK if job else HTTPStatus.NOT_FOUND, job or {"error": "not found"})
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except Exception as exc:  # noqa: BLE001 - reported to the local UI
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok():
                self._json(HTTPStatus.FORBIDDEN, {"error": "bad host"})
                return
            origin = self.headers.get("Origin")
            if origin and origin not in allowed_origins:
                self._json(HTTPStatus.FORBIDDEN, {"error": "bad origin"})
                return
            if not self._authorized():
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "missing or wrong token"})
                return
            url = urlparse(self.path)
            parts = [unquote(part) for part in url.path.split("/") if part][1:]
            body = self._body()
            try:
                if len(parts) == 3 and parts[0] == "memories" and parts[2] == "correct":
                    self._json(HTTPStatus.OK, memory.correct(parts[1], str(body.get("statement") or "")))
                elif len(parts) == 3 and parts[0] == "memories" and parts[2] == "forget":
                    self._json(HTTPStatus.OK, memory.forget(parts[1]))
                elif len(parts) == 2 and parts[0] == "review":
                    self._json(HTTPStatus.OK, memory.review_action(parts[1], str(body.get("action") or "")))
                elif parts == ["ingest"]:
                    since = body.get("since_days", 30)
                    job_id = memory.start_ingest(
                        source=str(body.get("source") or "all"),
                        since_days=float(since) if since not in (None, "") else None,
                        use_model=bool(body.get("use_model", True)),
                    )
                    self._json(HTTPStatus.OK, {"job_id": job_id})
                elif parts == ["remember"]:
                    self._json(HTTPStatus.OK, memory.remember(str(body.get("statement") or ""), cwd=body.get("cwd")))
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except RuntimeError as exc:
                self._json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    return Handler


def serve_ui(*, port: int = 8777, open_browser: bool = True, token: str | None = None, home=None) -> None:
    memory = AgentMemory(home)
    token = token or secrets.token_urlsafe(24)
    if port == 0:
        import socket

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(memory, token, port))
    actual = server.server_address[1]
    url = f"http://127.0.0.1:{actual}/?token={token}"
    print(f"Memoripy is running at {url}\nPress Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
