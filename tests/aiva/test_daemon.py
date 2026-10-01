"""End-to-end test of the real aiva-memoryd process (Stage 6 exit criteria)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import unittest
from pathlib import Path

from memoripy.aiva.client import AivaMemoryClient

from .helpers import requires_posix_ipc, short_tempdir

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "examples" / "aiva" / "rust-client"


def run(*args: str, env: dict | None = None) -> str:
    completed = subprocess.run([sys.executable, "-m", "memoripy.aiva.daemon", *args], capture_output=True, text=True, timeout=60,
                               cwd=ROOT, env=env)
    if completed.returncode != 0:
        raise AssertionError(completed.stderr)
    return completed.stdout.strip()


@requires_posix_ipc
class DaemonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = short_tempdir("aivad-")
        self.store = os.path.join(self.dir, "store")
        self.socket = os.path.join(self.dir, "run", "m.sock")
        self.key = os.path.join(self.dir, "broker.key")
        self.config = os.path.join(self.dir, "config.json")
        Path(self.config).write_text(json.dumps({"sqlite_policy": "permissive", "workers": 1, "embedding": {"kind": "hashing", "dimensions": 128}}))
        self.env = {**os.environ, "PYTHONPATH": str(ROOT)}
        run("init-key", "--broker-key", self.key, env=self.env)
        self.core = run("issue-token", "--broker-key", self.key, "--owner", "owner:alice", "--principal", "aiva.core",
                        "--profile", "conversation-core", "--uid", str(os.getuid()), env=self.env)
        self.console = run("issue-token", "--broker-key", self.key, "--owner", "owner:alice", "--principal", "aiva.console",
                           "--profile", "owner-console", env=self.env)
        self.process = None

    def start(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-m", "memoripy.aiva.daemon", "serve", "--store", self.store, "--socket", self.socket,
             "--broker-key", self.key, "--config", self.config],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT, env=self.env,
        )
        line = self.process.stdout.readline()
        self.assertTrue(line, self.process.stderr.read() if self.process.poll() is not None else "no ready line")
        ready = json.loads(line)
        self.assertEqual(ready["event"], "ready")

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            self.process.wait(timeout=30)
            self.assertEqual(self.process.returncode, 0, self.process.stderr.read())
        self._release()

    def _release(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=10)
            self.process.stdout.close()
            self.process.stderr.close()
        self.process = None

    def tearDown(self) -> None:
        self._release()
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_clean_service_lifecycle(self):
        self.start()
        with AivaMemoryClient(self.socket, self.core) as core:
            receipt = core.capture(
                [{"source_event_id": "m1", "source_class": "owner_message", "content": "I live in Istanbul. Never overwrite original files.",
                  "occurred_at": "2026-09-01T10:00:00Z"}],
                await_materialized_ms=10000,
            )
            self.assertEqual(receipt["data"]["memory_state"], "materialized")
            context = core.context(focus="where do I live", max_tokens=800)
            self.assertIn("MUST NOT overwrite original files", context["data"]["prompt_text"])
            memory_id = [item for item in core.recall("Where do I live?")["data"]["items"] if item.get("predicate") == "lives_in"][0]["memory_id"]
            cursor = core.changes(0)["data"]["next_cursor"]
        with AivaMemoryClient(self.socket, self.console) as console:
            corrected = console.correct(memory_id, "I live in Ankara")
            self.assertEqual(corrected["data"]["memory"]["value"], "Ankara")
        with AivaMemoryClient(self.socket, self.core) as core:
            signals = core.changes(cursor)["data"]["signals"]
            self.assertIn("memory.corrected", [signal["reason"] for signal in signals])
        if shutil.which("lsof"):
            listing = subprocess.run(["lsof", "-a", "-p", str(self.process.pid), "-i"], capture_output=True, text=True)
            self.assertEqual(listing.stdout.strip(), "", "the service must not open internet sockets")
        self.stop()
        self.start()
        with AivaMemoryClient(self.socket, self.core) as core:
            values = [item["value"] for item in core.recall("Where do I live?")["data"]["items"] if item.get("predicate") == "lives_in"]
            self.assertEqual(values, ["Ankara"])
        self.stop()

    def test_second_daemon_on_same_store_is_refused(self):
        self.start()
        other = subprocess.run(
            [sys.executable, "-m", "memoripy.aiva.daemon", "serve", "--store", self.store, "--socket", self.socket + "2",
             "--broker-key", self.key, "--config", self.config],
            capture_output=True, text=True, cwd=ROOT, env=self.env, timeout=60,
        )
        self.assertNotEqual(other.returncode, 0)
        self.assertIn("already served", other.stderr)
        restore = subprocess.run(
            [sys.executable, "-m", "memoripy.aiva.daemon", "restore", "--store", self.store, "--backup-id", "bak_x"],
            capture_output=True, text=True, cwd=ROOT, env=self.env, timeout=60,
        )
        self.assertEqual(restore.returncode, 2)
        self.stop()

    @unittest.skipUnless(shutil.which("cargo"), "cargo is not installed")
    def test_rust_interoperability_example(self):
        build = subprocess.run(["cargo", "build", "--quiet"], cwd=RUST, capture_output=True, text=True, timeout=600)
        self.assertEqual(build.returncode, 0, build.stderr)
        self.start()
        binary = RUST / "target" / "debug" / "aiva-memory-client-example"
        result = subprocess.run([str(binary), self.socket], capture_output=True, text=True, timeout=60,
                                env={**os.environ, "AIVA_MEMORY_TOKEN": self.core})
        self.stop()
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertIn("session owner=owner:alice", lines)
        self.assertIn("capture outcome=accepted memory_state=materialized", lines)
        self.assertTrue(any(line.startswith("recall outcome=ok") for line in lines), lines)
        self.assertTrue(any("MUST NOT force-push" in line or "required=1" in line for line in lines), lines)

    def test_cli_erase_workflow(self):
        self.start()
        env = {**self.env, "AIVA_MEMORY_SOCKET": self.socket, "AIVA_MEMORY_TOKEN": self.console}

        def cli(*args: str) -> dict:
            completed = subprocess.run([sys.executable, "-m", "memoripy.aiva.cli", *args], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            return json.loads(completed.stdout)

        captured = cli("capture", "My nickname is QuokkaCanary99.")
        evidence_id = captured["data"]["evidence"][0]["evidence_id"]
        preview = cli("erase", "preview", "--evidence", evidence_id)
        receipt = cli("erase", "commit", preview["data"]["request_id"], preview["data"]["digest"])
        self.assertEqual(receipt["data"]["status"], "complete")
        status = cli("erase", "status", preview["data"]["request_id"])
        self.assertEqual(status["data"]["status"], "complete")
        self.assertEqual(cli("recall", "QuokkaCanary99")["outcome"], "insufficient_evidence")
        self.stop()


if __name__ == "__main__":
    unittest.main()
