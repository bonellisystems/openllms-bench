"""Fast contract tests. Real source and Docker controls are separate in mac_bench.py check."""
import base64
import copy
import json
import pickle
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import mac_bench as mb
import mac_enterprise
import mac_grading
import mac_load
import mac_panels
import mac_report
import quant_compare as qc


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, content):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(content).encode())

    def do_GET(self):
        self.send({"data": [{"id": "stub"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.calls.append(body)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in [
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [{"delta": {"content": "<svg/>"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"completion_tokens": 20, "prompt_tokens": 80}},
            ]:
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self.send({"choices": [{"message": {"role": "assistant", "content": "1"}, "finish_reason": "stop"}],
                   "usage": {"completion_tokens": 3, "prompt_tokens": 4}})


class MacBench(unittest.TestCase):
    def test_pinned_encoding_rejects_objects(self):
        def encode(obj):
            return base64.b64encode(zlib.compress(pickle.dumps(obj))).decode()

        self.assertEqual(mac_panels.decode_cases(encode('[{"input":"one"}]')), [{"input": "one"}])
        with self.assertRaises(ValueError):
            mac_panels.decode_cases(encode(Path))

    def test_ratio_is_separate_from_signed_correctness(self):
        self.assertEqual(mac_grading.cad_grade({"target": -5}, "5"), {"status": "wrong", "ratio": 1})
        self.assertEqual(mac_grading.cad_grade({"target": 10}, "5")["ratio"], .5)
        self.assertEqual(mac_grading.cad_grade({"target": 0}, "0")["status"], "pass")
        for value in ("NaN", "inf", "2 or 3"):
            self.assertEqual(mac_grading.cad_grade({"target": 2}, value)["status"], "format")

    def test_pending_grades_and_misses(self):
        for finish, status in (("length", "cut"), ("timeout", "timeout"), ("error", "error")):
            self.assertEqual(mac_grading.pending({}, {"finish": finish}), status)
        row = {"status": "pending", "answer": "an answer"}
        mac_grading.grade("omniscience", {}, row)
        self.assertEqual(row["status"], "review")
        summary = mb.overview({"panel": "omniscience", "model": "stub", "pack": "x", "wall_s": 1,
                               "rows": [dict(row, seconds=.01)]})
        self.assertNotIn("solved", summary)
        self.assertNotIn("pass_pct", summary)

    def test_coverage(self):
        self.assertTrue({"ifbench", "omniscience", "benchcad", "codeedit", "livecode", "enterprise",
                         "science", "terminal", "svg"} <= set(mb.select("all")))
        self.assertEqual(sum(mac_panels.COUNTS[key] for key in mb.select("core")), 150)
        with self.assertRaises(ValueError):
            mb.select("core,screen")

    def test_cad_report(self):
        row = dict(instruction="<tag>", target_svg="YWJj", baseline=0.2, iou=1, improvement=1,
                   status="pass", seconds=.1, predicted_svg="YWJj")
        failed = dict(row, status="cut", iou=0, improvement=0, predicted_svg=None)
        run = dict(panel="codeedit", pack="p", model="m", wall_s=.4, rows=[row, failed])
        report = mb.overview(run)
        self.assertEqual(report["mean_improvement_pct"], 50)
        self.assertEqual(report["solved"], 1)
        html = mac_report.drawings([run], ["1"])
        self.assertNotIn("<tag>", html)
        self.assertEqual(html.count("data:image/svg+xml;base64,"), 3)

    def test_single_svg_review_cannot_inline_a_submission(self):
        row = dict(id="1", status="review", answer="<script>alert('oops')</script>")
        html = mac_report.drawings([dict(panel="svg", rows=[row])], ["1"])
        self.assertNotIn("<script>", html)
        self.assertIn("data:image/svg+xml;base64,", html)

    def test_batch_metrics_require_a_complete_stream(self):
        rows = [dict(id=str(i), output=20, offset_s=0, seconds=1, ttft_s=.25, status="review") for i in range(8)]
        run = dict(rows=rows, background=[], config={"concurrency": 8}, wall_s=1)
        self.assertTrue(mac_load.metrics(run)["slo_pass"])
        rows[0]["status"] = "cut"
        self.assertFalse(mac_load.metrics(run)["slo_pass"])
        rows[0]["status"] = "review"
        rows[0]["ttft_s"] = None
        self.assertFalse(mac_load.metrics(run)["slo_pass"])
        rows[0]["ttft_s"] = 0.3
        rows[0]["output"] = None
        self.assertFalse(mac_load.metrics(run)["slo_pass"])

    def test_visual_load_sweep(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        server.calls = []
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        address = f"http://127.0.0.1:{server.server_port}/v1"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            items = mac_panels.build("svg", root)
            batches = []
            for n in (8, 12):
                args = SimpleNamespace(panel="svg-load", engine="a", settings="b", max_tokens=32, timeout=10,
                                       machine="test", base_revision="v1", pack="pack", model="model",
                                       url=address, effort="off", top_p=1, temperature=0, concurrency=n,
                                       cache=root, out=root/str(n))
                r = mb.execute(items, args, False)
                mb.finalize(r)
                self.assertEqual(r["summary"]["load"]["batch_output_tokens"], 20 * n)
                self.assertEqual([row["id"] for row in r["rows"]], [item["id"] for item in items])
                self.assertTrue(all(row["answer"] == "<svg/>" for row in r["rows"]))
                qc.write(args.out/"svg-load.json", r)
                batches.append(r)
            with self.assertRaises(ValueError):
                mb.compare(*batches)
            self.assertEqual(len(server.calls), 20)
            mb.report(SimpleNamespace(runs=[root/"8", root/"12"], cross_model=False, load_sweep=True, out=root/"report"))
            self.assertTrue((root/"report/blind-1.html").exists())
            self.assertIn("p95 TTFT", (root/"report/index.html").read_text("utf8"))

    @patch.dict(mac_panels.LAYOUTS)
    def test_matched_report(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        server.calls = []
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        address, model = mb.connect(f"http://127.0.0.1:{server.server_port}", "auto")
        self.assertEqual(model, "stub")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(panel="screen", engine="a", settings="b", max_tokens=32, timeout=5,
                                   machine="test", base_revision="v1", pack="<b>pack", model=model,
                                   url=address, effort="off", top_p=1, temperature=0, concurrency=2,
                                   cache=root, out=root)
            items = [{"id": "check", "area": "bbeh", "target": 1, "prompt": "unpublished prompt"}]
            r = mb.execute(items, args, False)
            mac_panels.LAYOUTS["screen"] = mb.digest([mb.digest(items), ["check"], ["bbeh"]])
            mb.finalize(r)
            self.assertEqual(r["summary"]["solved"], 1)
            self.assertNotIn("target", json.dumps(server.calls))
            other = copy.deepcopy(r)
            other["config"]["base_revision"] = "v2"
            mb.finalize(other)
            with self.assertRaises(ValueError):
                mb.compare(r, other)
            self.assertEqual(mb.compare(r, other, True)["overall"]["both_pass"], 1)
            qc.write(root / "one/screen.json", r)
            qc.write(root / "two/screen.json", other)
            mb.report(SimpleNamespace(runs=[root / "one", root / "two"], cross_model=True, out=root / "report"))
            page = (root / "report/index.html").read_text("utf8")
            self.assertNotIn("unpublished prompt", page)
            self.assertIn("&lt;b&gt;pack", page)
            other["config"]["concurrency"] = 1
            mb.finalize(other)
            with self.assertRaises(ValueError):
                mb.compare(r, other, True)
            other["rows"][0]["seconds"] = -1
            with self.assertRaisesRegex(ValueError, "duration"):
                mb.validate(other)
            other["rows"].clear()
            with self.assertRaises(ValueError):
                mb.validate(other)

    @patch.dict(mac_panels.LAYOUTS)
    def test_replay_rechecks_saved_answer_even_when_summary_matches(self):
        items = [dict(id="number", area="bbeh", target=1, prompt="test")]
        row = dict(id="number", finish="stop", answer="1", status="pass", seconds=.1)
        run = {"schema": mb.VERSION, "panel": "screen", "pack": "test", "model": "test",
               "panel_sha256": mb.digest(items), "config": {"smoke": False}, "wall_s": 1,
               "rows": [row], "ids": ["number"], "areas": ["bbeh"]}
        mac_panels.LAYOUTS["screen"] = mb.digest([mb.digest(items), ["number"], ["bbeh"]])
        mb.finalize(run)
        with tempfile.TemporaryDirectory() as temp, patch.object(mac_panels, "build", return_value=items):
            root = Path(temp)
            qc.write(root/"original.json", run)
            mb.replay(root/"original.json", root)
            row["answer"] = "2"
            mb.finalize(run)
            qc.write(root/"changed.json", run)
            with self.assertRaisesRegex(ValueError, "Replay disagreed"):
                mb.replay(root/"changed.json", root)

    def test_allowlisted_calls_only(self):
        def post(url, **kwargs):
            message = {"role": "assistant", "content": "done"}
            if len(kwargs["json"]["messages"]) == 2:
                message["tool_calls"] = [{"id": "t", "function": {"name": "forbidden", "arguments": "{}"}}]
            reply = {"choices": [{"finish_reason": "stop", "message": message}]}
            return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: reply))

        row = mac_enterprise.agent({"id": "1", "prompt": "", "system": ""}, SimpleNamespace(post=post),
                                   SimpleNamespace(model="test", url="", timeout=1), {}, [],
                                   lambda *_: self.fail("Unexpected tool"))
        self.assertEqual(row["turns"], 2)
        self.assertIn("Invalid tool", row["transcript"][1]["content"])


if __name__ == "__main__":
    unittest.main()
