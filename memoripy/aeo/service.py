"""The AEO memory service: one Memoripy memory per brand, behind a bearer token.

KNWN calls it over its private network; KNWN checks who may see which brand, then passes the brand id
in the path. Run with ``python -m memoripy.aeo.service`` (``MEMORIPY_SERVICE_TOKEN``, ``MEMORIPY_DATA``
default /data, ``PORT`` default 8080).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .brand import BrandMemory

VERSION = "aeo-1"
_BRAND = re.compile(r"^[A-Za-z0-9_.:-]{1,120}$")
_MAX_BODY = 8_000_000


class Brands:
    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.Lock()
        self._open: dict[str, BrandMemory] = {}

    def get(self, brand_id: str, *, name: str | None = None, domain: str | None = None) -> BrandMemory:
        with self._lock:
            memory = self._open.get(brand_id)
            if memory is None:
                memory = BrandMemory(self.root, brand_id, brand_name=name, domain=domain)
                self._open[brand_id] = memory
                if len(self._open) > 200:
                    self._open.pop(next(iter(self._open)))
            if name:
                memory.brand_name = name
            if domain:
                memory.domain = domain
            return memory

    def drop(self, brand_id: str) -> None:
        with self._lock:
            self._open.pop(brand_id, None)


def make_handler(brands: Brands, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MemoripyAEO"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            header = self.headers.get("Authorization") or ""
            return bool(token) and secrets.compare_digest(header, "Bearer " + token)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            if length > _MAX_BODY:
                raise ValueError("request too large")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("request body must be an object")
            return payload

        def _route(self, method: str) -> None:
            url = urlparse(self.path)
            if url.path == "/health":
                self._json(HTTPStatus.OK, {"ok": True, "version": VERSION})
                return
            if not self._authorized():
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return
            parts = [unquote(part) for part in url.path.split("/") if part]
            if len(parts) < 3 or parts[0] != "v1" or parts[1] != "brands" or not _BRAND.match(parts[2]):
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            brand_id, rest = parts[2], parts[3:]
            query = {key: values[-1] for key, values in parse_qs(url.query).items()}
            try:
                body = self._body() if method in ("POST", "PATCH", "DELETE") else {}
                if method == "DELETE" and not rest:
                    brands.get(brand_id).erase()
                    brands.drop(brand_id)
                    self._json(HTTPStatus.OK, {"ok": True})
                    return
                memory = brands.get(brand_id, name=query.get("brand") or body.get("brand"), domain=query.get("domain") or body.get("domain"))
                campaign = query.get("campaign") or None
                if method == "GET" and rest == ["overview"]:
                    self._json(HTTPStatus.OK, memory.overview())
                elif method == "GET" and rest == ["memories"]:
                    self._json(HTTPStatus.OK, memory.memories(project=campaign, kind=query.get("kind") or None,
                                                              status=query.get("status") or None, q=query.get("q") or None,
                                                              limit=max(1, min(int(query.get("limit") or 200), 2000))))
                elif method == "GET" and len(rest) == 2 and rest[0] == "memories":
                    detail = memory.memory(rest[1])
                    self._json(HTTPStatus.OK if detail else HTTPStatus.NOT_FOUND, detail or {"error": "not found"})
                elif method == "POST" and len(rest) == 3 and rest[0] == "memories" and rest[2] == "correct":
                    self._json(HTTPStatus.OK, memory.correct(rest[1], str(body.get("statement") or "")))
                elif method == "POST" and len(rest) == 3 and rest[0] == "memories" and rest[2] == "forget":
                    self._json(HTTPStatus.OK, memory.forget(rest[1]))
                elif method == "GET" and rest == ["graph"]:
                    self._json(HTTPStatus.OK, memory.graph(project=campaign))
                elif method == "GET" and rest == ["recall"]:
                    self._json(HTTPStatus.OK, memory.recall(query.get("q") or "", project=campaign))
                elif method == "GET" and rest == ["sessions"]:
                    self._json(HTTPStatus.OK, memory.sessions(project=campaign))
                elif method == "GET" and rest == ["review"]:
                    self._json(HTTPStatus.OK, memory.review())
                elif method == "POST" and len(rest) == 2 and rest[0] == "review":
                    self._json(HTTPStatus.OK, memory.review_action(rest[1], str(body.get("action") or "")))
                elif method == "POST" and len(rest) == 3 and rest[0] == "campaigns" and rest[2] == "truth":
                    self._json(HTTPStatus.OK, memory.set_truth(rest[1], str(body.get("name") or rest[1])[:120], list(body.get("messages") or [])))
                elif method == "POST" and len(rest) == 3 and rest[0] == "campaigns" and rest[2] == "answers":
                    self._json(HTTPStatus.OK, memory.capture_answers(rest[1], str(body.get("name") or rest[1])[:120], list(body.get("answers") or [])))
                elif method == "POST" and rest == ["actions"]:
                    self._json(HTTPStatus.OK, memory.capture_actions(list(body.get("actions") or [])))
                elif method == "DELETE" and len(rest) == 2 and rest[0] == "campaigns":
                    self._json(HTTPStatus.OK, memory.remove_campaign(rest[1]))
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)[:300]})
            except Exception as exc:  # noqa: BLE001 - reported to KNWN, which logs it
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {str(exc)[:300]}"})

        def do_GET(self) -> None:  # noqa: N802
            self._route("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._route("POST")

        def do_DELETE(self) -> None:  # noqa: N802
            self._route("DELETE")

    return Handler


def serve(*, host: str = "::", port: int = 8080, root: Path | None = None, token: str | None = None) -> None:
    token = token or os.environ.get("MEMORIPY_SERVICE_TOKEN") or ""
    if len(token) < 24:
        raise SystemExit("MEMORIPY_SERVICE_TOKEN must be set (24 characters or more)")
    root = root or Path(os.environ.get("MEMORIPY_DATA") or "/data")
    root.mkdir(parents=True, exist_ok=True)

    class Server(ThreadingHTTPServer):
        address_family = __import__("socket").AF_INET6 if ":" in host else __import__("socket").AF_INET
        daemon_threads = True

    server = Server((host, port), make_handler(Brands(root), token))
    print(f"Memoripy AEO service on {host}:{port}, data in {root}", flush=True)
    server.serve_forever()


def main() -> None:
    serve(host=os.environ.get("HOST", "::"), port=int(os.environ.get("PORT") or 8080))


if __name__ == "__main__":
    main()
