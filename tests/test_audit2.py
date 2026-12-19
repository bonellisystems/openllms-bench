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

    def test_invalid_arguments_block_the_batch_and_allow_a_retry(self):
        for bad in ("{", "[]", '{"n": NaN}', '{"a": 1, "a": 2}'):
            with self.subTest(bad=bad):
                msg = {"tool_calls": [
                    {"id": str(i), "function": {"name": "write", "arguments": args}}
                    for i, args in enumerate(("{}", bad))]}

                def post(*a, **kw):
                    first = len(kw["json"]["messages"]) == 2
                    choice = dict(message=msg if first else {"content": "done"},
                                  finish_reason="tool_calls" if first else "stop")
                    return httpx.Response(200, request=httpx.Request("POST", "http://invalid.local"),
                                          json={"choices": [choice]})
                row = ops.agent(dict(id="1", prompt="", system=""), SimpleNamespace(post=post),
                                SimpleNamespace(timeout=10, model="m", url=""), {},
                                [{"function": {"name": "write"}}],
                                lambda *_: self.fail("Partial tool batch executed"))
                self.assertEqual(row["turns"], 2)
                self.assertEqual([m["tool_call_id"] for m in row["transcript"] if "tool_call_id" in m], ["0", "1"])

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


class StreamIntegrity(unittest.TestCase):
    def test_contradictory_streams_cannot_satisfy_either_gate(self):
        def event(text, finish=None, key="first"):
            return dict(id=key, choices=[{"delta": {"content": text}, "finish_reason": finish}])

        usage = {"choices": [], "usage": {"completion_tokens": 12}}
        for chunks in ([event("abc", "error"), event("def", "stop")],
                       [event("abc", "stop"), event("def")],
                       [event("abc"), event("def", "stop", "other")],
                       [event("abc", "stop"), event("", "stop")],
                       [event("abc", "stop"), {"usage": {"completion_tokens": 13}}]):
            with self.subTest(events=chunks):
                raw = "".join("data: " + json.dumps(x) + "\n\n" for x in [*chunks, usage]) + "data: [DONE]\n"
                with patch.object(ladder.urllib.request, "urlopen", return_value=io.BytesIO(raw.encode())):
                    self.assertFalse(ladder.one_stream("http://example.invalid", "m", 1)["ok"])

                async def check():
                    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=raw))
                    async with httpx.AsyncClient(transport=transport) as client:
                        await load.stream(client, "http://example.invalid", {"max_tokens": 64}, 0)
                with self.assertRaises(ValueError):
                    asyncio.run(check())

    def test_whitespace_is_not_a_successful_ladder_completion(self):
        event = dict(choices=[dict(delta=dict(content="  "), finish_reason="stop")],
                     usage=dict(completion_tokens=30))
        raw = "data: " + json.dumps(event) + "\n\ndata: [DONE]\n"
        with patch.object(ladder.urllib.request, "urlopen", return_value=io.BytesIO(raw.encode())):
            self.assertFalse(ladder.one_stream("http://example.invalid", "m", 1)["ok"])

    def test_svg_gate_looks_for_standalone_static_drawing(self):
        def status(body):
            return qp.svg_status(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>')
        visible = '<circle r="5"/>'
        for fragment in ('<path/>', '<rect width="100" height="0"/>', '<circle r="0"/>',
                         '<text> </text>', '<defs>' + visible + '</defs>', '<use href="#missing"/>',
                         '<g display="none">' + visible + '</g>', '<script/>' + visible,
                         '<animate attributeName="x"/>' + visible, '<image href="https://example.invalid/a"/>'):
            with self.subTest(fragment=fragment):
                self.assertEqual(status(fragment), "invalid_svg")
        self.assertEqual(status('<defs><circle r="5" id="c"/></defs><use href="#c"/>'), "review")
        self.assertEqual(status('<path d="M0,0 L10,10 Z"/>'), "review")


class NetworkAccounting(unittest.TestCase):
    def test_visual_summary_counts_background_failures_and_tokens(self):
        items = qp.prepare("svg", Path("."))
        all_rows = [dict(id=item["id"], offset_s=0, seconds=1, status="review", output=20, ttft_s=.1)
                    for item in load.batch(items, 9)]
        anchors = [r for r in all_rows if r["id"].startswith("svg/")]
        other = [r for r in all_rows if r not in anchors]
        other[0]["status"] = "timeout"
        sheet = mb.overview(dict(panel="svg-load", model="m", pack="p", wall_s=1,
                                 rows=anchors, background=other, config={"concurrency": 9}))
        self.assertEqual(sheet["budget_misses"], 1)
        self.assertEqual(sheet["attempts"], 9)
        self.assertEqual(sheet["output_tokens"], 180)
        self.assertFalse(sheet["load"]["slo_pass"])

    def test_incomplete_final_usage_is_not_credited_as_full_output(self):
        state = ladder.StreamState(100)
        state.accept({"choices": [{"delta": {"content": "hello"}}], "usage": {"completion_tokens": 1}})
        state.accept({"choices": [{"delta": {"content": " more"}, "finish_reason": "stop"}]})
        self.assertIsNone(state.usage.get("completion_tokens"))
        state.accept({"usage": {"completion_tokens": 2}, "choices": []})
        self.assertEqual(state.usage["completion_tokens"], 2)


class ReasoningAudit(unittest.TestCase):
    def test_dyck_keys_use_the_first_incorrect_stack(self):
        cache = Path("results/quant-cache")
        if not all((cache / sha).is_file() for _, sha in qp.SOURCES.values()):
            self.skipTest("Optional cached reasoning datasets")
        total = 0
        for panel in ("screen", "holdout"):
            for row in qp.prepare(panel, cache):
                text = row["prompt"]
                if not text.startswith("You are an expert in a language called dyck"):
                    continue
                total += 1
                stack = ""
                for i, symbol in enumerate(text.split("Input: ")[1].splitlines()[0].split(), 3):
                    line = next(s for s in text.splitlines() if s.startswith(f"Thought {i}: "))
                    stack = stack + symbol if symbol in "([{<" else stack[:-1]
                    actual = line.split("stack: ")[1].replace(" ", "").replace("empty", "")
                    if line.split(": ")[1][0] != symbol or stack != actual:
                        self.assertEqual(i, row["target"], row["id"])
                        break
                else:
                    self.fail(f"No stack error found for {row['id']}")
        self.assertEqual(total, 15)


    def test_flagged_word_letter_errors_have_an_actual_mismatch(self):
        import re
        cache = Path("results/quant-cache")
        if not all((cache / sha).is_file() for _, sha in qp.SOURCES.values()):
            self.skipTest("Optional cached reasoning datasets")
        for panel in ("screen", "holdout"):
            for row in qp.prepare(panel, cache):
                if "You are an expert in word sorting." not in row["prompt"]:
                    continue
                lines = row["prompt"].splitlines()
                step = next(s for s in lines if s.startswith(f"Thought {row['target']}: "))
                if "by looking at their" in step:
                    index = ("first", "second", "third").index(step.split("by looking at their ")[1].split()[0])
                    claims = re.findall(r'"(\w+)": "(\w)" \((\d+)\)', step)
                    with self.subTest(item=row["id"]):
                        self.assertTrue(any(word[index] != letter or ord(letter) - 96 != int(number)
                                            for word, letter, number in claims))


    def test_position_puzzles_have_unambiguous_property_names(self):
        cache = Path("results/quant-cache")
        if not all((cache / sha).is_file() for _, sha in qp.SOURCES.values()):
            self.skipTest("Optional cached reasoning datasets")
        count = 0
        for panel in ("screen", "holdout"):
            for row in qp.prepare(panel, cache):
                if row["area"] != "bbeh" or not row["prompt"].startswith("There are "):
                    continue
                count += 1
                values = [v for s in row["prompt"].splitlines() if s.startswith("Everyone ")
                          for v in s.split(": ")[1].rstrip(".").split(", ")]
                with self.subTest(item=row["id"]):
                    self.assertEqual(len(values), len(set(values)))
        self.assertEqual(count, 14)
