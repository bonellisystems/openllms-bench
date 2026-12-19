"""Second-pass measurement regressions. No real accounts, servers or model weights."""
import asyncio
import copy
import io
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
import mac_load as load
import mac_panels as mp
import quant_compare as qc
import quant_panels as qp


class SyntheticServices(unittest.TestCase):
    def test_sql_count_needs_one_integer_cell(self):
        service = ops.Service.__new__(ops.Service)
        service.url, service.headers, service.db = "", {}, "synthetic"
        rule = dict(query="SELECT COUNT(*) FROM demo", expected_value=1, comparison_type="equals")
        for cells in ([], [[1, 2]], [[1], [1]], [[True]], [{"cnt": "1"}], [[None]]):
            with self.subTest(cells=cells):
                response = httpx.Response(200, request=httpx.Request("POST", "http://invalid.local"),
                                          json={"data": cells})
                service.client = SimpleNamespace(post=lambda *a, **kw: response)
                with self.assertRaises(ValueError):
                    service.check(rule)

    def test_malformed_batch_cannot_partially_change_state(self):
        good = {"id": "one", "function": {"name": "write", "arguments": "{}"}}
        for bad in (good, {"function": good["function"]}, {"id": "two", "type": "other"}):
            with self.subTest(bad=bad):
                msg = {"tool_calls": [good, bad]}
                body = {"choices": [{"message": msg, "finish_reason": "tool_calls"}]}
                response = httpx.Response(200, request=httpx.Request("POST", "http://invalid.local"), json=body)
                client = SimpleNamespace(post=lambda *a, **kw: response)
                row = ops.agent(dict(id="1", prompt="", system=""), client,
                                SimpleNamespace(timeout=10, model="m", url=""), {},
                                [{"function": {"name": "write"}}],
                                lambda *_: self.fail("Tool ran before batch validation"))
                self.assertEqual(row["status"], "format")

    def test_pop_request_applies_to_enabled_seed(self):
        cache = Path("results/quant-cache")
        if not all((cache / mp.SOURCES[key][1]).exists()
                   for key in ("calendar", "email", "drive", "hybrid", "seeds")):
            self.skipTest("Optional cached enterprise data")
        task = next(t for t in mp.enterprise(cache) if t["id"].endswith("77dd7cbb"))
        self.assertNotIn("if its off", task["prompt"])
        self.assertIn("ALL my mails", task["prompt"])


def fixture(panel="omniscience", n=2):
    items = [dict(id=f"item/{i}", area="local", question="Which number?", target="7") for i in range(n)]
    ids, areas = [x["id"] for x in items], ["local"] * n
    mp.LAYOUTS[panel] = mb.digest([mb.digest(items), ids, areas])
    run = dict(schema=mb.VERSION, model="m", pack="p", ids=ids, areas=areas, panel=panel,
               expected_panels=[panel], batch_id="source", wall_s=n, grade_s=0,
               config=dict(smoke=False, concurrency=1, engine="e", settings="s",
                           base_revision="a", machine="m", timeout_s=10,
                           request=dict(temperature=0, top_p=1, max_tokens=10)),
               rows=[dict(id=k, seconds=.5, finish="stop", answer="9", status="review") for k in ids],
               panel_sha256=mb.digest(items))
    mb.finalize(run)
    return items, run


@patch.dict(mp.LAYOUTS)
class RunIntegrity(unittest.TestCase):
    def test_constant_judge_cannot_award_full_marks(self):
        items, run = fixture()

        async def constant(questions, *a, **kw):
            return dict(wall_s=1, rows=[dict(id=q["id"], answer="A", finish="stop", status="pending")
                                        for q in questions])
        with tempfile.TemporaryDirectory() as td, patch.object(mp, "build", return_value=items), \
                patch.object(mp, "aa_template", return_value="{question} {target} {predicted_answer}"), \
                patch.object(qc, "run", constant):
            root = Path(td)
            qc.write(root/"unjudged.json", run)
            args = SimpleNamespace(cache=root, run=root/"unjudged.json", out=root/"graded", url="unused",
                                   judge_model="stub", judge_revision="v1", concurrency=1)
            with self.assertRaisesRegex(ValueError, "control"):
                mb.judge(args)
            self.assertFalse((args.out/"omniscience.json").exists())

    def test_changed_grading_duration_is_not_an_independent_run(self):
        _, run = fixture()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            qc.write(root/"one"/"omniscience.json", run)
            run["grade_s"] += 0.1
            mb.finalize(run)
            qc.write(root/"two"/"omniscience.json", run)
            with self.assertRaisesRegex(ValueError, "fresh generations"):
                mb.report(SimpleNamespace(runs=[root/"one", root/"two"], out=root/"out", cross_model=False))

    def test_overlapping_subsets_are_rejected(self):
        for suite in ("core,omniscience-all", "ifbench-all,ifbench", "science-one,science",
                      "benchcad,benchcad-all"):
            with self.subTest(suite=suite), self.assertRaises(ValueError):
                mb.select(suite)

    def test_inconsistent_grades_even_with_updated_checksum(self):
        for panel, fields in (("screen", dict(finish="length")), ("enterprise", dict(checks=[True, False])),
                              ("terminal", dict(reward=0)), ("ifbench", dict(strict=False, loose=False)),
                              ("codeedit", dict(improvement=0)), ("omniscience", {})):
            with self.subTest(panel=panel):
                _, run = fixture(panel, 1)
                run["rows"][0].update(status="pass", **fields)
                mb.finalize(run)
                with self.assertRaises(ValueError):
                    mb.validate(run)

    def test_token_efficiency_cannot_be_reported_from_partial_agent_usage(self):
        rows = [dict(status="wrong", output=2), dict(status="timeout", output=None)]
        self.assertIsNone(qc.total(rows, "output"))

    def test_http_errors_and_tool_responses_cannot_pass_as_answers(self):
        for extra, message in [({"error": {"message": "failed"}}, {}), ({}, {"tool_calls": [{"id": "x"}]}),
                               ({}, {"function_call": {"name": "x"}})]:
            choice = dict(finish_reason="stop", message=dict(content="42", **message))
            with self.subTest(reply=message), self.assertRaises(ValueError):
                qc.parse_reply(dict(choices=[choice], **extra))


@patch.dict(mp.LAYOUTS)
class ScoreDeltas(unittest.TestCase):
    def test_cad_ratio_delta_uses_raw_scores_including_unfinished_items(self):
        _, a = fixture("benchcad", 3)
        b = copy.deepcopy(a)
        b["batch_id"] = "other"
        for run, n in [(a, 1), (b, 2)]:
            for i, r in enumerate(run["rows"]):
                r.update(status="pass" if i < n else "wrong", ratio=int(i < n))
            mb.finalize(run)
        self.assertAlmostEqual(mb.compare(a, b)["mean_ratio_delta_pp"], 100/3)

    def test_model_switch_is_an_infrastructure_failure(self):
        _, run = fixture()
        for r in run["rows"]:
            r["served_model"] = r["id"]
        mb.finalize(run)
        with self.assertRaises(ValueError):
            mb.validate(run)

    def test_incomplete_output_cannot_receive_partial_credit(self):
        _, a = fixture("benchcad", 1)
        a["rows"][0].update(finish="length", status="cut", ratio=1)
        mb.finalize(a)
        with self.assertRaises(ValueError):
            mb.validate(a)
