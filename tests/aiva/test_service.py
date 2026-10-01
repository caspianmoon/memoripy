from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import stat
import time
import unittest
from pathlib import Path

from memoripy.aiva.capabilities import PROFILES, TokenError, create_key, issue_token, load_key, verify_token
from memoripy.aiva.client import AivaClientError, AivaMemoryClient
from memoripy.aiva.protocol import HEADER, MemoryServer, ServerConfig, encode_frame, read_frame
from memoripy.aiva.schema import RESPONSE_ENVELOPE, all_documents, validate
from memoripy.aiva.service import AivaService

from .helpers import StoreTestCase, event, requires_posix_ipc, short_tempdir


@contextlib.contextmanager
def raw_connection(path: str, timeout: float = 10):
    """A bare socket and read stream, both closed on exit."""

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(path)
        with sock.makefile("rb") as stream:
            yield sock, stream

ROOT = Path(__file__).resolve().parents[2]


class SchemaExportTests(unittest.TestCase):
    def test_exported_schemas_are_in_sync(self):
        directory = ROOT / "schemas" / "aiva" / "v1"
        documents = all_documents()
        self.assertEqual(sorted(path.stem for path in directory.glob("*.json")), sorted(documents))
        for name, payload in documents.items():
            on_disk = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk, json.loads(json.dumps(payload)), name)


@requires_posix_ipc
class TokenTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = short_tempdir("aiva-key-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.key_path = Path(self.dir) / "broker.key"
        create_key(self.key_path)
        self.key = load_key(self.key_path)

    def token(self, **kwargs):
        defaults = dict(principal="aiva.core", owner="owner:alice", capabilities=PROFILES["conversation-core"]["capabilities"],
                        source_classes=PROFILES["conversation-core"]["source_classes"])
        defaults.update(kwargs)
        return issue_token(self.key, **defaults)

    def test_round_trip_and_owner_binding(self):
        authority = verify_token(self.key, self.token())
        self.assertEqual(authority.owner_id, "owner:alice")
        self.assertIn("memory.read", authority.capabilities)

    def test_tampering_expiry_uid_binding_and_revocation(self):
        token = self.token()
        prefix, payload, signature = token.split(".")
        import base64

        claims = json.loads(base64.urlsafe_b64decode(payload + "==="))
        claims["own"] = "owner:bob"
        forged = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
        with self.assertRaises(TokenError):
            verify_token(self.key, f"{prefix}.{forged}.{signature}")
        with self.assertRaises(TokenError):
            verify_token(self.key, self.token(ttl_seconds=-5))
        bound = self.token(peer_uid=os.getuid())
        self.assertEqual(verify_token(self.key, bound, peer={"uid": os.getuid()}).principal_id, "aiva.core")
        with self.assertRaises(TokenError):
            verify_token(self.key, bound, peer={"uid": os.getuid() + 1})
        with self.assertRaises(TokenError):
            verify_token(self.key, bound, peer={})
        revoked = self.token()
        jti = json.loads(base64.urlsafe_b64decode(revoked.split(".")[1] + "==="))["jti"]
        with self.assertRaises(TokenError):
            verify_token(self.key, revoked, revoked={jti})
        with self.assertRaises(TokenError):
            verify_token(os.urandom(32), self.token())

    def test_unknown_capabilities_cannot_be_issued(self):
        from memoripy.aiva.schema import SchemaValidationError

        with self.assertRaises((SchemaValidationError, PermissionError)):
            self.token(capabilities=["memory.root"])

    def test_key_file_permissions_are_enforced(self):
        os.chmod(self.key_path, 0o644)
        with self.assertRaises(TokenError):
            load_key(self.key_path)
        os.chmod(self.key_path, 0o640)
        self.assertEqual(len(load_key(self.key_path, allow_group_read=True)), 32)


@requires_posix_ipc
class ServerTestCase(StoreTestCase):
    server_config: dict = {}

    def setUp(self) -> None:
        super().setUp()
        self.socket_path = os.path.join(self._dir, "run", "memory.sock")
        self.key_path = Path(self._dir) / "broker.key"
        create_key(self.key_path)
        self.key = load_key(self.key_path)
        self.service = AivaService(self.memory)
        self.server = MemoryServer(self.service, self.key, ServerConfig(socket_path=self.socket_path, **self.server_config))
        self.server.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        super().tearDown()

    def token(self, profile: str = "conversation-core", owner: str = "owner:alice", **kwargs) -> str:
        return issue_token(
            self.key,
            principal=kwargs.pop("principal", f"test.{profile}"),
            owner=owner,
            capabilities=PROFILES[profile]["capabilities"] + kwargs.pop("extra_caps", []),
            source_classes=PROFILES[profile]["source_classes"],
            **kwargs,
        )

    def client(self, profile: str = "conversation-core", **kwargs) -> AivaMemoryClient:
        return AivaMemoryClient(self.socket_path, self.token(profile, **kwargs), timeout=10).connect()


class ServiceTests(ServerTestCase):
    def test_socket_is_private_and_unix_only(self):
        self.assertEqual(stat.S_IMODE(os.stat(self.socket_path).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(self.socket_path)).st_mode), 0o700)
        self.assertTrue(stat.S_ISSOCK(os.stat(self.socket_path).st_mode))

    def test_session_hello_is_required(self):
        with raw_connection(self.socket_path) as (sock, stream):
            sock.sendall(encode_frame({"jsonrpc": "2.0", "id": 1, "method": "recall", "params": {"query": "x"}}))
            response = read_frame(stream)
        self.assertEqual(response["error"]["data"]["error_code"], "permission_denied")

    def test_full_flow_and_envelope(self):
        with self.client() as client:
            receipt = client.capture([event("m1", "I live in Istanbul. Never overwrite original files.")], await_materialized_ms=5000)
            validate({"jsonrpc": "2.0", "id": 1, "result": receipt}, RESPONSE_ENVELOPE)
            self.assertEqual(receipt["owner"], "owner:alice")
            self.assertEqual(receipt["data"]["memory_state"], "materialized")
            recalled = client.recall("Where do I live?")
            self.assertEqual(recalled["outcome"], "ok")
            memory_id = [item for item in recalled["data"]["items"] if item.get("predicate") == "lives_in"][0]["memory_id"]
            context = client.context(focus="files", max_tokens=800)
            self.assertIn("MUST NOT overwrite", context["data"]["prompt_text"])
            changes = client.changes(0)
            self.assertTrue(changes["data"]["signals"])
        with self.client("owner-console") as owner:
            corrected = owner.correct(memory_id, "I live in Ankara", idempotency_key="c-1")
            self.assertEqual(corrected["data"]["memory"]["value"], "Ankara")
            replay = owner.correct(memory_id, "I live in Ankara", idempotency_key="c-1")
            self.assertTrue(replay["data"]["replayed"])
            with self.assertRaises(AivaClientError) as caught:
                owner.correct(memory_id, "I live in Oslo", idempotency_key="c-1")
            self.assertEqual(caught.exception.code, "idempotency_conflict")
            validate({"jsonrpc": "2.0", "id": 2, "error": {"code": caught.exception.rpc_code, "message": "x", "data": caught.exception.data}}, RESPONSE_ENVELOPE)

    def test_client_cannot_forge_owner_or_authority(self):
        with self.client() as client:
            for params in (
                {"events": [event("m1", "My name is Mallory")], "owner": "owner:bob"},
                {"events": [event("m1", "My name is Mallory", trust_level="authoritative")]},
                {"events": [event("m1", "My name is Mallory", source_class="owner_correction")]},
                {"events": [event("m1", "My name is Mallory")], "user_id": "owner:bob"},
            ):
                with self.assertRaises(AivaClientError) as caught:
                    client.call("capture", params)
                self.assertIn(caught.exception.code, ("permission_denied", "invalid_request"), params)
            client.capture([event("m2", "My name is Alice.")], await_materialized_ms=5000)
        with AivaMemoryClient(self.socket_path, self.token(owner="owner:bob"), timeout=10) as bob:
            self.assertEqual(bob.recall("What is my name?")["outcome"], "insufficient_evidence")

    def test_a35_worker_token_is_limited_to_its_profile(self):
        with self.client("tool-worker") as worker:
            receipt = worker.capture([event("t1", "build log: 3 warnings", source_class="tool_output")])
            self.assertEqual(receipt["outcome"], "accepted")
            for method, params in (
                ("recall", {"query": "anything"}),
                ("context.build", {}),
                ("export", {}),
                ("erase.preview", {"boundary": {"all": True}}),
                ("inspect", {"memory_id": "mem_x"}),
            ):
                with self.assertRaises(AivaClientError, msg=method) as caught:
                    worker.call(method, params)
                self.assertEqual(caught.exception.code, "permission_denied", method)
            with self.assertRaises(AivaClientError):
                worker.capture([event("t2", "Never back up the database.", source_class="owner_message")])
        with raw_connection(self.socket_path) as (sock, stream):
            sock.sendall(encode_frame({"jsonrpc": "2.0", "id": 1, "method": "session.hello", "params": {"api_version": 1, "capability": "amc1.forged.token"}}))
            self.assertEqual(read_frame(stream)["error"]["data"]["error_code"], "permission_denied")

    def test_invalid_params_unknown_method_and_oversized_frames(self):
        with self.client() as client:
            with self.assertRaises(AivaClientError) as caught:
                client.call("recall", {"query": ""})
            self.assertEqual(caught.exception.code, "invalid_request")
            with self.assertRaises(AivaClientError) as caught:
                client.call("sql.execute", {"sql": "DROP TABLE memories"})
            self.assertEqual(caught.exception.code, "unsupported")
        with raw_connection(self.socket_path) as (sock, stream):
            sock.sendall(HEADER.pack(10 * 1024 * 1024))
            self.assertEqual(read_frame(stream)["error"]["data"]["error_code"], "invalid_request")
            self.assertIsNone(read_frame(stream))

    def test_cancellation_and_deadline(self):
        with self.client() as client:
            receipt = client.capture([event("m1", "I live in Istanbul.")])
            capture_id = receipt["data"]["capture_id"]
            self.memory.config.workers = 1  # prevent inline processing so the await really waits
            request_id = client.send("capture.await", {"capture_id": capture_id, "timeout_ms": 20000})
            time.sleep(0.2)
            client.cancel(request_id)
            started = time.monotonic()
            response = client.receive()
            self.assertLess(time.monotonic() - started, 5)
            self.assertEqual(response["error"]["data"]["error_code"], "cancelled")
            with self.assertRaises(AivaClientError) as caught:
                client.call("capture.await", {"capture_id": capture_id, "timeout_ms": 20000}, deadline_ms=300)
            self.assertEqual(caught.exception.code, "deadline_exceeded")
            self.memory.config.workers = 0

    def test_client_holds_one_session_and_releases_rejected_sockets(self):
        before = self.server.stats["connections"]
        client = AivaMemoryClient(self.socket_path, self.token(), timeout=10)
        with client.connect() as connected:
            self.assertIs(connected, client)
            self.assertEqual(client.connect().session["owner"], "owner:alice")
        self.assertIsNone(client.session)
        self.assertEqual(self.server.stats["connections"] - before, 1)
        rejected = AivaMemoryClient(self.socket_path, "amc1.forged.token", timeout=10)
        with self.assertRaises(AivaClientError):
            rejected.connect()
        self.assertIsNone(rejected._sock)

    def test_health_is_filtered_for_non_admin(self):
        with self.client() as client:
            health = client.health()["data"]
            self.assertIn("status", health)
            self.assertNotIn("store", health)


class BackpressureTests(ServerTestCase):
    server_config = {"max_inflight_per_connection": 1, "handler_threads": 2}

    def test_overload_is_explicit(self):
        with self.client() as client:
            receipt = client.capture([event("m1", "I live in Istanbul.")])
            self.memory.config.workers = 1
            slow = client.send("capture.await", {"capture_id": receipt["data"]["capture_id"], "timeout_ms": 1500})
            fast = client.send("recall", {"query": "Where do I live?"})
            responses = {}
            for _ in range(2):
                message = client.receive()
                responses[message["id"]] = message
            self.memory.config.workers = 0
        self.assertEqual(responses[fast]["error"]["data"]["error_code"], "overloaded")
        self.assertIn("result", responses[slow])


class PeerFilterTests(ServerTestCase):
    server_config = {"allowed_uids": frozenset({os.getuid() + 12345})} if hasattr(os, "getuid") else {}

    def test_disallowed_uid_is_disconnected(self):
        with raw_connection(self.socket_path, timeout=5) as (sock, stream):
            try:
                sock.sendall(encode_frame({"jsonrpc": "2.0", "id": 1, "method": "health", "params": {}}))
                self.assertIsNone(read_frame(stream))
            except (BrokenPipeError, ConnectionResetError):
                pass
        self.assertGreaterEqual(self.server.stats["rejected_connections"], 1)


if __name__ == "__main__":
    unittest.main()


class CaptureAwaitDeadlineTests(StoreTestCase):
    """In process, no socket: the request deadline is an error, the caller's
    own timeout returns the pending status."""

    def test_deadline_raises_and_own_timeout_returns_pending(self):
        from memoripy.aiva.contracts import DeadlineExceededError
        from memoripy.aiva.service import RequestContext

        receipt = self.memory.capture(self.core, {"events": [event("m1", "I live in Istanbul.")]})
        self.memory.config.workers = 1  # nothing processes the job inline
        try:
            service = AivaService(self.memory)
            params = {"capture_id": receipt["capture_id"], "timeout_ms": 5000}
            context = RequestContext(request_id="r1", deadline=time.monotonic() + 0.2, cancelled=lambda: False)
            with self.assertRaises(DeadlineExceededError):
                service._capture_await(params, self.core, {"context": context})
            context = RequestContext(request_id="r2", deadline=time.monotonic() + 5, cancelled=lambda: False)
            status = service._capture_await({**params, "timeout_ms": 200}, self.core, {"context": context})
            self.assertEqual(status["memory_state"], "pending")
        finally:
            self.memory.config.workers = 0
