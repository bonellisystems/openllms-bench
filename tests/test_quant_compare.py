"""Local HTTP contract, paired grading and offline gallery regression tests."""
import asyncio
import copy
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import quant_compare as qc
import quant_panels as panels
from quant_gallery import gallery


def item(area, target):
    return {"area": area, "id": area + "/1", "prompt": area, "target": target}


ITEMS = [item("finqa", 0.125), item("crux", "yes"), item("science", "C"), item("bbeh", -12)]


class FakeAPI(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body))
        area = body["messages"][0]["content"]
        answer = {"finqa": "0.12500", "crux": '"yes"', "science": "A", "bbeh": "-12"}[area]
        finish = "stop"
        if body["model"] == "candidate":
            if area == "science":
                answer = "thinking\nFINAL: C"
            if area == "bbeh":
                finish = "length"
        if body["model"] == "down":
            self.send_error(503)
            return
        response = {"choices": [{"message": {"content": answer}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10,
                              "completion_tokens_details": {"reasoning_tokens": 4}}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())


class QuantTests(unittest.TestCase):
    def test_strict_extraction(self):
        self.assertEqual(qc.grade(ITEMS[0], "0.125009"), "pass")
        self.assertEqual(qc.grade(ITEMS[0], "12.5"), "wrong")
        self.assertEqual(qc.grade(ITEMS[0], "NaN"), "format")
        self.assertEqual(qc.grade(ITEMS[1], "yes"), "format")
        self.assertEqual(qc.grade(item("crux", 1), "true"), "wrong")
        self.assertEqual(qc.grade(ITEMS[1], 'FINAL: "yes "'), "wrong")
        self.assertEqual(qc.grade(ITEMS[2], "A or C"), "format")
        self.assertEqual(qc.grade(ITEMS[2], "FINAL: A\nFINAL: C"), "format")
        self.assertEqual(qc.grade(ITEMS[2], "C"), "pass")
        self.assertEqual(qc.grade(ITEMS[3], "FINAL: -12"), "pass")
        self.assertEqual(qc.grade(ITEMS[3], ""), "empty")
        self.assertEqual(qc.grade(ITEMS[3], "12 -12"), "format")

    def test_missing_usage_and_terminal_states(self):
        reply = qc.parse_reply({"choices": [{"finish_reason": "stop", "message": {"content": "C"}}]})
        self.assertIsNone(qc.total([{"output": 13}, reply], "output"))
        self.assertIsNone(qc.total([], "output"))
        self.assertEqual(qc.outcome(ITEMS[2], dict(reply, finish="length")), "cut")
        self.assertEqual(qc.outcome(ITEMS[2], {"finish": "timeout"}), "timeout")
        with self.assertRaises(ValueError):
            qc.parse_reply({"choices": []})

    def test_exact_mcnemar_and_ties(self):
        win, loss = {"status": "pass"}, {"status": "wrong"}
        self.assertEqual(qc.paired([(win, win)] * 5)["exact_mcnemar_p"], 1)
        self.assertEqual(qc.paired([(loss, win)] * 6)["exact_mcnemar_p"], 0.03125)
        self.assertEqual(qc.paired([(win, win)] * 10 + [(win, loss), (loss, loss)])["exact_mcnemar_p"], 1)

    def test_no_loss_does_not_imply_zero_risk(self):
        self.assertAlmostEqual(qc.loss_upper(64, 0), 1 - 0.05**(1/64))
        self.assertAlmostEqual(qc.loss_upper(2, 1), 0.95**0.5)
        self.assertEqual(qc.loss_upper(2, 2), 1)

    def test_paired_endpoint(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
        server.calls = []
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        args = SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/v1", max_tokens=256,
                               temperature=0, top_p=1, effort="off", machine="test", engine="same",
                               base_revision="base1", settings="template1", timeout=3, concurrency=2,
                               panel="test", pack="reference", model="reference")
        with patch.dict(qc.PANELS, test=qc.digest(ITEMS)):
            ref = asyncio.run(qc.run(ITEMS, args))
            args.pack = args.model = "candidate"
            cand = asyncio.run(qc.run(ITEMS, args))
            diff = qc.compare(ref, cand)
            self.assertEqual(diff["overall"]["losses"], 1)
            self.assertEqual(diff["overall"]["gains"], 1)
            self.assertEqual(diff["overall"]["delta_pp"], 0)
            self.assertEqual(diff["reference"]["output_tokens"], 40)
            self.assertEqual(diff["candidate"]["reasoning_tokens"], 16)
            self.assertEqual(diff["candidate"]["outcomes"]["cut"], 1)
            self.assertTrue(diff["budget_failures"])
            self.assertEqual(diff["both_solved"]["candidate"]["output_tokens"], 20)
            with self.assertRaisesRegex(ValueError, "fresh generations"):
                qc.compare(ref, copy.deepcopy(ref))
            altered = copy.deepcopy(cand)
            altered["rows"][0]["output"] = 1
            with self.assertRaisesRegex(ValueError, "checksum"):
                qc.compare(ref, altered)
            self.assertEqual(len(server.calls), 8)
            for endpoint, body in server.calls:
                self.assertEqual(endpoint, "/v1/chat/completions")
                self.assertEqual(body["reasoning_effort"], "none")
                self.assertNotIn("target", str(body))
            for change in ("order", "settings", "missing", "score", "prompt"):
                invalid = copy.deepcopy(cand)
                if change == "order":
                    invalid["rows"].reverse()
                if change == "settings":
                    invalid["config"]["concurrency"] += 1
                if change == "missing":
                    invalid["rows"].pop()
                if change == "score":
                    invalid["rows"][0]["status"] = "wrong"
                if change == "prompt":
                    invalid["items"][0]["prompt"] += "?"
                with self.assertRaises(ValueError, msg=change):
                    qc.compare(ref, invalid)
            args.model = "down"
            down = asyncio.run(qc.run(ITEMS, args))
            self.assertEqual(qc.summary(down)["outcomes"], {"error": 4})
            with self.assertRaises(ValueError):
                qc.compare(ref, down)

    def test_gallery_uses_inert_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = qc.prepare("svg", Path(tmp))
            qc.validate_panel("svg", items)
            attack = '<svg onload="alert(1)"></svg>'
            fake = {"pack": "<bad>", "items": items,
                    "rows": [{"answer": attack, "status": "review", "seconds": 1}] * len(items)}
            dest = Path(tmp) / "pairs.html"
            gallery(fake, fake, dest)
            page = dest.read_text("utf-8")
            self.assertNotIn(attack, page)
            self.assertNotIn("<bad>", page)
            self.assertEqual(page.count('<img src="data:image/svg+xml;base64,'), 16)
            self.assertEqual(page.count('data-role="Reference"'), 8)
            self.assertEqual(page.count('data-role="Candidate"'), 8)


if __name__ == "__main__":
    unittest.main()
