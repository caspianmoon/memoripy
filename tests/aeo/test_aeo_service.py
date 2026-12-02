"""AEO memory: brand truth with versions, per-engine claims with their own history, verdicts, and the service."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from memoripy.aeo import BrandMemory
from memoripy.aeo.service import Brands, make_handler

TRUTH = [{"subject": "Pro plan price", "statement": "Acme Pro costs $99 a month.", "validFrom": "2026-11-19",
          "history": [{"statement": "Acme Pro costs $79 a month.", "validFrom": "2026-10-01", "validTo": "2026-11-19"}]}]


def answer(sample, engine, label, text, at, value=None, verdict=None, quote=None):
    claims = [] if value is None else [{"subject": "Pro plan price", "value": value, "verdict": verdict, "quote": quote or value,
                                        "summary": f"{label} says {value}"}]
    return {"sampleId": sample, "engine": engine, "engineLabel": label, "promptText": "How much is Acme Pro?", "text": text,
            "capturedAt": at, "claims": claims}


class BrandMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.memory = BrandMemory(self.root, "project-1", brand_name="Acme", domain="acme.example")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_truth_versions_and_engine_history(self) -> None:
        self.memory.set_truth("cmp_pricing", "Pricing 2027", TRUTH)
        truth = [card for card in self.memory.memories(project="cmp_pricing")["items"] if card["truth"]]
        self.assertEqual([card["statement"] for card in truth if card["status"] == "active"], ["Acme Pro costs $99 a month."])
        detail = self.memory.memory(truth[0]["memory_id"])
        self.assertEqual([version["statement"] for version in detail["versions"]], ["Acme Pro costs $79 a month.", "Acme Pro costs $99 a month."])

        self.memory.capture_answers("cmp_pricing", "Pricing 2027", [
            answer("s1", "chatgpt", "ChatGPT", "Acme Pro costs $79 a month and includes reports.", "2026-11-20T10:00:00Z",
                   "Acme Pro costs $79 a month", "outdated"),
            answer("s2", "gemini", "Gemini", "Acme Pro is $99 per month.", "2026-11-21T10:00:00Z", "Acme Pro is $99 per month", "current"),
            answer("s3", "perplexity", "Perplexity", "Acme makes analytics software.", "2026-11-21T10:00:00Z"),
        ])
        self.memory.capture_answers("cmp_pricing", "Pricing 2027", [
            answer("s4", "chatgpt", "ChatGPT", "Acme Pro costs $99 a month.", "2026-11-28T10:00:00Z", "Acme Pro costs $99 a month", "current"),
        ])
        claims = [card for card in self.memory.memories(project="cmp_pricing")["items"] if not card["truth"]]
        by_engine = {card["speaker"]: card for card in claims if card["status"] == "active"}
        self.assertEqual(set(by_engine), {"ChatGPT", "Gemini"})
        self.assertEqual(by_engine["ChatGPT"]["verdict"], "current")
        self.assertEqual(by_engine["ChatGPT"]["statement"], "ChatGPT says Acme Pro costs $99 a month")
        history = self.memory.memory(by_engine["ChatGPT"]["memory_id"])
        self.assertEqual([version["statement"] for version in history["versions"]],
                         ["ChatGPT says Acme Pro costs $79 a month", "ChatGPT says Acme Pro costs $99 a month"])
        # The engine's claim never replaced the brand's truth.
        self.assertTrue(any(card["truth"] and card["status"] == "active" and "$99" in card["statement"]
                            for card in self.memory.memories(project="cmp_pricing")["items"]))
        overview = self.memory.overview()
        self.assertEqual(overview["mode"], "aeo")
        self.assertEqual(overview["counts"]["sessions"], 4)
        self.assertEqual([item["id"] for item in overview["projects"]], ["cmp_pricing"])
        sessions = self.memory.sessions(project="cmp_pricing")["items"]
        self.assertEqual({item["engine_label"] for item in sessions}, {"ChatGPT", "Gemini", "Perplexity"})
        graph = self.memory.graph()
        verdicts = {node.get("verdict") for node in graph["nodes"] if node["type"] == "memory"}
        self.assertIn("current", verdicts)
        self.assertTrue(any(node.get("truth") for node in graph["nodes"] if node["type"] == "memory"))
        recall = self.memory.recall("what does ChatGPT say about Acme Pro price?", project="cmp_pricing")
        self.assertFalse(recall["abstained"])

    def test_messages_are_keyed_by_their_id(self) -> None:
        self.memory.set_truth("cmp_ar", "Arabic", [{"key": "m_price01", "subject": "سعر الخطة", "statement": "الخطة الاحترافية بسعر 99 دولارًا.", "validFrom": "2026-11-19"},
                                                  {"key": "m_city001", "subject": "المدينة", "statement": "المقر في الرياض.", "validFrom": "2026-11-19"}])
        self.memory.capture_answers("cmp_ar", "Arabic", [{"sampleId": "a1", "engine": "chatgpt", "engineLabel": "ChatGPT", "promptText": "كم السعر؟",
            "text": "الخطة الاحترافية بسعر 79 دولارًا.", "capturedAt": "2026-11-20T10:00:00Z",
            "claims": [{"messageKey": "m_price01", "subject": "سعر الخطة", "value": "الخطة بسعر 79 دولارًا", "verdict": "outdated", "quote": "بسعر 79 دولارًا"}]}])
        cards = self.memory.memories(project="cmp_ar")["items"]
        truths = {card["statement"] for card in cards if card["truth"] and card["status"] == "active"}
        self.assertEqual(len(truths), 2, "two subjects without Latin letters stay two facts")
        claim = next(card for card in cards if not card["truth"])
        self.assertEqual((claim["message_id"], claim["verdict"], claim["speaker"], claim["session_id"]), ("m_price01", "outdated", "ChatGPT", "a1"))

    def test_actions_keep_their_progress(self) -> None:
        action = {"id": "intent:pricing:update", "title": "Update /pricing to answer “How much is Acme Pro?”", "status": "done",
                  "live_at": "2026-11-02", "topic": "Pricing", "summary": "Live since 2026-11-02; too early to read ChatGPT (from 2026-11-23).",
                  "outcomes": [{"engine": "chatgpt", "engine_label": "ChatGPT", "verdict": "too_early"}]}
        first = self.memory.capture_actions([action])
        self.assertEqual(first["actions"], 1)
        # The same outcome again changes nothing.
        self.memory.capture_actions([action])
        later = {**action, "summary": "Live since 2026-11-02; ChatGPT mentions Acme 12 points more often than on control prompts (95% range 4 to 20).",
                 "outcomes": [{"engine": "chatgpt", "engine_label": "ChatGPT", "verdict": "up", "delta": {"value": 12, "low": 4, "high": 20}}]}
        self.memory.capture_actions([later])
        cards = [card for card in self.memory.memories(project="topic-pricing")["items"] if card["action"]]
        active = [card for card in cards if card["status"] == "active"]
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["speaker"], "KNWN")
        self.assertEqual(active[0]["action"]["outcomes"][0]["verdict"], "up")
        self.assertEqual(active[0]["action"]["id"], "intent:pricing:update")
        versions = self.memory.memory(active[0]["memory_id"])["versions"]
        self.assertEqual(len(versions), 2)
        self.assertIn("too early", versions[0]["statement"])
        self.assertEqual(self.memory.overview()["actions"], 1)
        self.assertTrue(active[0]["statement"].startswith("Update /pricing to answer “How much is Acme Pro?”: Live since"))
        recalled = self.memory.recall("what worked for pricing", project="topic-pricing")
        self.assertTrue(any(item["statement"].startswith("Update /pricing") for item in recalled["items"]), recalled["items"])
        nodes = [node for node in self.memory.graph(project="topic-pricing")["nodes"] if node.get("action")]
        self.assertTrue(nodes and nodes[0]["label"].startswith("Update /pricing"))

    def test_remove_campaign(self) -> None:
        self.memory.set_truth("cmp_x", "X", TRUTH)
        self.memory.remove_campaign("cmp_x")
        self.assertEqual([card for card in self.memory.memories(project="cmp_x")["items"] if card["status"] == "active"], [])
        self.assertEqual(self.memory.overview()["projects"], [])


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        from http.server import ThreadingHTTPServer

        self.tmp = tempfile.TemporaryDirectory()
        self.token = "t" * 32
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Brands(Path(self.tmp.name)), self.token))
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def call(self, method, path, body=None, token=None):
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method,
                                         data=json.dumps(body).encode() if body is not None else None)
        if token is not False:
            request.add_header("Authorization", "Bearer " + (token or self.token))
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"null")

    def test_token_brand_isolation_and_erasure(self) -> None:
        self.assertEqual(self.call("GET", "/v1/brands/b1/overview", token=False)[0], 401)
        self.assertEqual(self.call("GET", "/v1/brands/b1/overview", token="x" * 32)[0], 401)
        self.assertEqual(self.call("GET", "/health", token=False)[0], 200)
        status, _ = self.call("POST", "/v1/brands/b1/campaigns/c1/truth", {"name": "Pricing", "brand": "Acme", "messages": TRUTH})
        self.assertEqual(status, 200)
        self.assertEqual(self.call("GET", "/v1/brands/b1/overview")[1]["counts"]["memories"] > 0, True)
        # Another brand sees nothing of the first one.
        self.assertEqual(self.call("GET", "/v1/brands/b2/overview")[1]["counts"]["memories"], 0)
        self.assertEqual(self.call("GET", "/v1/brands/..%2Fb1/overview")[0], 404)
        self.assertEqual(self.call("DELETE", "/v1/brands/b1", {})[0], 200)
        self.assertEqual(self.call("GET", "/v1/brands/b1/overview")[1]["counts"]["memories"], 0)


if __name__ == "__main__":
    unittest.main()
