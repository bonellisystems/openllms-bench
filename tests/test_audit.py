"""Adversarial regressions for the local benchmark. No inference or downloads."""
import asyncio
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import httpx
import bench_concurrency as ladder
import mac_bench as mb
import mac_enterprise as ops
import mac_grading as grading
import mac_load as load
import mac_panels as panels
import quant_compare as qc
import quant_panels as qp


class DataQuality(unittest.TestCase):
    def test_cad_ratio_with_more_precision_than_the_key(self):
        # Flange diameter 22, thread diameter 6. The key stores 3.6667.
        self.assertEqual(grading.cad_grade({"target": 3.6667}, "3.66666667")["status"], "pass")
        self.assertEqual(grading.cad_grade({"target": 3.6667}, "3.6666")["status"], "wrong")

    def test_cad_rejects_python_number_separators(self):
        self.assertEqual(grading.cad_grade({"target": 10}, "1_0")["status"], "format")

    @unittest.skipUnless((Path("results/quant-cache") / qp.SOURCES["science"][1]).exists(),
                         "Requires the cached pinned science file")
    def test_no_omitted_figure_or_screen_to_holdout_leak(self):
        root = Path("results/quant-cache")
        if not all((root / sha).is_file() for _, sha in qp.SOURCES.values()):
            self.skipTest("Requires all four cached files")
        screen, holdout = [qp.prepare(name, root) for name in ("screen", "holdout")]
        for r in screen + holdout:
            if r["area"] == "science":
                with self.subTest(task=r["id"]):
                    self.assertNotRegex(r["prompt"], r"(?i)\b(?:as shown|figure|diagram)\b")
        self.assertEqual(len({r["prompt"] for r in screen + holdout}), 320)
        self.assertEqual(len({r["id"] for r in screen + holdout}), 320)
        self.assertEqual({r["area"] for r in screen}, {"finqa", "crux", "science", "bbeh"})


class Integrity(unittest.TestCase):
    @staticmethod
    def make_run():
        items = qp.prepare("svg", Path("."))
        run = dict(schema=mb.VERSION, model="stub", pack="base", panel="svg",
                   panel_sha256=mb.digest(items), items=items, wall_s=2, grade_s=0,
                   expected_panels=["svg"], batch_id="drawing-fixture",
                   config=dict(smoke=False, concurrency=8, engine="e", settings="s",
                               base_revision="a", machine="m", timeout_s=10,
                               request=dict(temperature=0, top_p=1, max_tokens=10)),
                   ids=[r["id"] for r in items], areas=["svg"] * 8,
                   rows=[dict(id=r["id"], seconds=1, status="review",
                              answer='<svg xmlns="http://www.w3.org/2000/svg"><circle r="5"/></svg>',
                              finish="stop") for r in items])
        with tempfile.TemporaryDirectory() as td:
            mb.save(Path(td), run)
            return qc.read(Path(td)/"svg.json")

    def test_report_rejects_changed_answer_even_with_equal_summary(self):
        run = self.make_run()
        mb.validate(run)
        run["rows"][0]["answer"] = "different"
        with self.assertRaises(ValueError):
            mb.validate(run)

    def test_report_rejects_a_consistently_shortened_batch(self):
        run = self.make_run()
        for key in ("ids", "areas", "items", "rows"):
            run[key].pop()
        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
            mb.save(Path(td), run)
            mb.validate(run)

    def test_duplicate_input_is_not_a_repeat(self):
        run = self.make_run()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            qc.write(d/"svg.json", run)
            with self.assertRaises(ValueError):
                mb.report(SimpleNamespace(runs=[d, d], out=d/"report", cross_model=False))

    def test_previous_schema_cannot_be_dropped_from_a_report(self):
        run = self.make_run()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            qc.write(d/"svg.json", run)
            qc.write(d/"screen.json", {"schema": "openllms-mac/0", "panel": "screen"})
            with self.assertRaises(ValueError):
                mb.report(SimpleNamespace(runs=[d], out=d/"report", cross_model=False))

    def test_infrastructure_failure_cannot_be_ranked(self):
        run = dict(panel="screen", pack="p", model="m", wall_s=120,
                   rows=[dict(status="timeout", seconds=120)])
        self.assertEqual(mb.overview(run)["state"], "invalid")

    def test_smoke_cannot_silently_tag_full_panels(self):
        with self.assertRaises(ValueError):
            mb.select("smoke,holdout")


class Measurement(unittest.TestCase):
    def test_positive_text_cannot_get_zero_or_impossible_token_cost(self):
        for n, reasoning in [(0, 0), (5, 9), (True, 0), (-2, 0)]:
            with self.subTest(n=n, reasoning=reasoning):
                response = {"choices": [{"finish_reason": "stop", "message": {"content": "Yes"}}],
                            "usage": {"completion_tokens": n,
                                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}
                self.assertIsNone(qc.parse_reply(response)["output"])

    def test_agent_preserves_missing_usage_and_rejects_multiple_choices(self):
        choice = {"finish_reason": "stop", "message": {"content": "ok"}}
        body = {"choices": [choice], "usage": {"completion_tokens": -1}}
        client = SimpleNamespace(post=lambda *a, **k: httpx.Response(200, json=body, request=httpx.Request("POST", "https://invalid.local")))
        args = SimpleNamespace(timeout=3, url="", model="local")

        def trial():
            return ops.agent({"id": "test", "system": "", "prompt": ""}, client, args, {}, [], None)
        self.assertIsNone(trial()["output"])
        body["choices"].append(choice)
        multi = trial()
        self.assertEqual(multi["status"], "error")
        self.assertEqual(multi["error"], "MultipleChoices")

    def test_agent_tools_do_not_execute_after_a_truncated_turn(self):
        msg = {"tool_calls": [{"id": "call", "function": {"name": "t", "arguments": "{}"}}]}
        body = {"choices": [{"finish_reason": "content_filter", "message": msg}]}
        client = SimpleNamespace(post=lambda *a, **k: httpx.Response(200, json=body, request=httpx.Request("POST", "https://invalid.local")))
        row = ops.agent({"id": "test", "system": "", "prompt": ""}, client,
                        SimpleNamespace(timeout=2, url="", model="local"), {}, [{"function":{"name": "t"}}],
                        lambda *args: self.fail("Executed filtered tool call"))
        self.assertEqual(row["status"], "content_filter")

    def test_multi_turn_limits_are_budget_failures(self):
        for status in ("turn_limit", "case_timeout"):
            pair = ({"status": "pass"}, {"status": status})
            self.assertTrue(qc.compare_graded_rows([pair], ["x"], ["area"])["budget_failures"])

    def test_batch_slo_rejects_impossible_clock(self):
        rows = [dict(id=str(i), output=20, offset_s=0, seconds=.1, ttft_s=.8, status="review") for i in range(8)]
        run = dict(rows=rows, background=[], config={"concurrency": 8}, wall_s=1)
        with self.assertRaises(ValueError):
            load.metrics(run)

    def test_leaderboard_does_not_reward_timed_out_omniscience(self):
        run = dict(panel="omniscience", judge={"model":"other"}, model="local", pack="p", wall_s=120,
                   rows=[dict(status="timeout", seconds=120),dict(status="pass", seconds=.1)])
        summary = mb.overview(run)
        self.assertEqual(summary["state"], "invalid")
        self.assertNotIn("pass_pct", summary)
        self.assertNotIn("net_pct", summary)

    def test_slo_ladder_rejects_missing_completion_or_partial_stream(self):
        import io
        for content, finish, tokens, expected in [
                ("answer", "stop", 3, True), ("answer", "length", 256, True),
                ("answer", "length", 3, False), ("answer", None, 20, False),
                ("", "stop", 40, False), ("answer", "error", 6, False),
                ("answer", "stop", 20000, False), ("answer", "stop", True, False)]:
            with self.subTest(finish=finish, tokens=tokens):
                event = {"choices":[{"delta":{"content":content},"finish_reason":finish}],
                         "usage":{"completion_tokens":tokens}}
                stream = io.BytesIO(("data: "+json.dumps(event)+"\n\ndata: [DONE]\n\n").encode())
                with patch.object(ladder.urllib.request, "urlopen", return_value=stream):
                    r = ladder.one_stream("http://example.invalid", "stub", 1, max_tok=256)
                self.assertEqual(r["ok"], expected)

    def test_non_svg_response_is_not_a_drawing(self):
        for body in ("Here it is", "<svg>", "<svg/>", "<html><svg/></html>"):
            self.assertNotEqual(qp.grade({"area":"svg","target":None}, body), "review")
        self.assertEqual(qp.grade({"area":"svg","target":None},
                                 '<svg xmlns="http://www.w3.org/2000/svg"><circle r="7"/></svg>'), "review")


class GraderControls(unittest.TestCase):
    def test_cad_control_requires_zero_credit_for_unchanged_code(self):
        import mac_cad
        # A small positive normalized score still carries partial credit in the aggregate.
        items = [{"id":"task", "original":"unchanged", "reference":"fixed"}]
        with patch.object(mac_cad, "build", return_value="local-image"), patch.object(
                mac_cad, "grade", side_effect=[{"status":"pass","improvement":1},
                                              {"status":"wrong","improvement":0.000299}]):
            with self.assertRaises(ValueError):
                mac_cad.check(items, None)

    def test_holm_adjusts_across_panels_and_candidates(self):
        # Three ordered tests. The second adjusted p-value cannot drop below the first.
        contrasts = [{"a":{"overall":{"exact_mcnemar_p":.02}}, "b":{"state":"review"}},
                     {"a":{"overall":{"exact_mcnemar_p":.4}}, "b":{"overall":{"exact_mcnemar_p":.025}}}]
        self.assertTrue(hasattr(mb, "adjust_paired_tests"))
        mb.adjust_paired_tests(contrasts)
        self.assertEqual(contrasts[0]["a"]["overall"]["holm_p"], .06)
        self.assertEqual(contrasts[1]["b"]["overall"]["holm_p"], .06)
        self.assertEqual(contrasts[1]["a"]["overall"]["holm_p"], .4)

    def test_one_loss_on_twelve_pairs_leaves_a_wide_bound(self):
        # 12/12 vs 11/12 has only one discordance. A tie on the test
        # statistic doesn't mean a tight upper bound on actual regressions.
        pair = ({"status": "pass"}, {"status":"pass"})
        summary = qc.paired([pair]*11 + [({"status":"pass"},{"status":"wrong"})])
        self.assertEqual(summary["exact_mcnemar_p"], 1)
        self.assertAlmostEqual(summary["loss_rate_upper95_pct_iid"], 33.867, places=2)

    def test_single_event_has_no_measurable_decode_interval(self):
        import io
        payload = b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n'
        with patch.object(ladder.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
            result = ladder.one_stream("http://example.invalid", "stub", 1)
        self.assertTrue(result["ok"])
        self.assertEqual(result["decode_s"], 0)


class RunBoundaries(unittest.TestCase):
    def test_missing_whole_panel_stops_reporting(self):
        run = Integrity.make_run()
        run["expected_panels"] = ["svg", "livecode"]
        mb.finalize(run)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            qc.write(root/"svg.json", run)
            with self.assertRaises(ValueError):
                mb.report(SimpleNamespace(runs=[root], out=root/"report", cross_model=False))


class EdgeConditions(unittest.TestCase):
    def test_exact_zero_cannot_pass_and_have_zero_magnitude_credit(self):
        value = grading.cad_grade({"target":0}, "0.00004")
        self.assertEqual(value, {"status":"wrong", "ratio":0})

    def test_omitted_usage_is_not_an_estimate(self):
        run = dict(model="x", pack="p", wall_s=2, panel="screen", rows=[
            dict(status="pass", seconds=1, output=5), dict(status="wrong", seconds=1)])
        self.assertIsNone(mb.overview(run)["output_per_solve"])

    def test_judging_time_is_accounted_for_in_the_dashboard(self):
        import mac_report
        run = Integrity.make_run()
        run.update(panel="omniscience", judge={"model":"matcher", "revision":"r"}, judge_wall_s=12.50)
        with tempfile.TemporaryDirectory() as td:
            report = Path(td)/"report.html"
            mac_report.render([{"omniscience":run}], [], False, report)
            self.assertIn("12.50",report.read_text("utf8"))
