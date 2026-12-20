#!/usr/bin/env python3
"""Audit 4 adversarial red-team regression suite.

Exercises every Critical and High defect identified in adversarial_check_audit4.md
100% offline using pure unit tests, local GNU bash checks, and ephemeral 127.0.0.1:0
loopback HTTP mocks. Never contacts any live model endpoint or external service.
"""
from __future__ import annotations

import copy
import http.client
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
CARDS_DIR = REPO_ROOT / "cards"
THERMAL_DIR = REPO_ROOT / "thermal" / "macos_apple_silicon"
for p in (str(BENCH_DIR), str(CARDS_DIR), str(THERMAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import aa_harness  # noqa: E402
import bench_concurrency  # noqa: E402
import c1_five_workloads  # noqa: E402
import context_compaction  # noqa: E402
import iq_standard  # noqa: E402
import mac_bench  # noqa: E402
import mac_cad  # noqa: E402
import mac_enterprise  # noqa: E402
import mac_grading  # noqa: E402
import mac_load  # noqa: E402
import mac_ops_controls  # noqa: E402
import mac_panels  # noqa: E402
import mac_report  # noqa: E402
import mac_terminal  # noqa: E402
import quant_compare  # noqa: E402
import quant_panels  # noqa: E402
import render_retina_card  # noqa: E402
import report as thermal_report  # noqa: E402
import standard_bench  # noqa: E402
import tool_audit  # noqa: E402
import vulcan_proxy  # noqa: E402


class _Loopback(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _find_gnu_bash() -> str | None:
    for cand in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe", "/bin/bash", "/usr/bin/bash"):
        if Path(cand).exists():
            return cand
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        return found
    return None


class TestAAHarnessC1(unittest.TestCase):
    def test_plan_commands_and_real_mac_bench_argparse(self):
        all_open = aa_harness.build_plan(
            ["all-open"],
            url="http://127.0.0.1:8000",
            model="test-m",
            out_dir="results/aa-test",
        )
        self.assertEqual(all_open["aa_v51_coverage"]["full_public_weight_pct"], 25)
        self.assertEqual(all_open["aa_v51_coverage"]["partial_public_weight_pct"], 15)

        plan = aa_harness.build_plan(
            [
                "terminal-bench-4.1",
                "terminal-bench-4.1",
                "terminal-bench-science-0.1",
                "aa-omniscience-public",
                "aa-omniscience-public",
                "ifbench",
                "enterpriseops-gym",
                "aa-briefcase-lite",
                "aa-agentperf-local",
            ],
            url="http://127.0.0.1:8000",
            model="test-m",
            out_dir="results/aa-test",
            judge_url="http://127.0.0.1:9000",
            judge_model="judge-m",
        )
        # Duplicates removed -> weights not double-counted
        self.assertEqual(plan["aa_v51_coverage"]["full_public_weight_pct"], 25)
        self.assertEqual(plan["aa_v51_coverage"]["partial_public_weight_pct"], 15)
        by_t = {p["target"]: p for p in plan["plans"]}

        # Harbor flags & dataset refs
        tb = by_t["terminal-bench-4.1"]["commands"][0]
        self.assertIn("-k", tb)
        self.assertNotIn("--n-attempts", tb)
        self.assertIn("--base-url", tb)
        self.assertIn("terminal-bench/terminal-bench@4.1.0", tb)
        self.assertIn('config={"agent":{"step_limit":500}}', tb)

        tbs = by_t["terminal-bench-science-0.1"]["commands"][0]
        self.assertIn("terminal-bench-science/terminal-bench-science@v0.1", tbs)
        self.assertIn('config={"agent":{"step_limit":1000}}', tbs)

        # No broken raw bash ${...} placeholder in env
        for p in plan["plans"]:
            for v in p["env"].values():
                self.assertNotIn("${", v)

        # Stirrup marked python_sdk (no python -m stirrup)
        for tid in ("enterpriseops-gym", "aa-briefcase-lite"):
            self.assertEqual(by_t[tid]["execution_mode"], "python_sdk")
            self.assertEqual(by_t[tid]["commands"], [])
            self.assertIn("sdk_note", by_t[tid])

        # agentperf-local uses real binary + run subcommand, no --concurrency
        ap_cmd = by_t["aa-agentperf-local"]["commands"][0]
        self.assertEqual(ap_cmd[:2], ["agentperf-local", "run"])
        self.assertNotIn("--concurrency", ap_cmd)

        # Matrix metadata corrections
        mat = {r["id"]: r for r in aa_harness.AA_V51_MATRIX}
        self.assertEqual(mat["automationbench-aa-1.5"]["max_steps"], 50)
        self.assertEqual(mat["frontiercode-aa-2.0"]["harness"], "ArtificialAnalysis/Stirrup")
        self.assertEqual(mat["frontiercode-aa-2.0"]["max_steps"], 500)
        self.assertEqual(mat["frontierphysics"]["harness"], "ArtificialAnalysis/Stirrup")
        self.assertEqual(mat["frontierphysics"]["max_steps"], 750)
        self.assertEqual(mat["gdp-pdf-v1.1"]["availability"], "public_with_private_judge")
        self.assertEqual(aa_harness.STANDALONE_TARGETS["aa-briefcase-lite"]["tasks"], 4)
        self.assertEqual(aa_harness.STANDALONE_TARGETS["ifbench"]["aa_tasks"], 294)
        self.assertEqual(aa_harness.STANDALONE_TARGETS["ifbench"]["local_tasks"], 300)

        # Verify emitted mac_bench.py commands actually pass mac_bench.py's real argparse parser!
        for tid in ("aa-omniscience-public", "ifbench"):
            for cmd in by_t[tid]["commands"]:
                probe = (
                    "import sys, argparse; sys.path.insert(0, 'benchmarks'); "
                    "import mac_bench; orig_run=mac_bench.main; "
                    "captured={}; "
                    "orig_pa=argparse.ArgumentParser.parse_args; "
                    "argparse.ArgumentParser.parse_args=lambda self, *a, **kw: (_ for _ in ()).throw(SystemExit(0)) "
                    "if orig_pa(self, *a, **kw) else None; "
                    f"sys.argv={cmd[1:]!r}; mac_bench.main()"
                )
                proc = subprocess.run([sys.executable, "-c", probe], cwd=str(REPO_ROOT), capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"mac_bench rejected {cmd}: {proc.stderr}")

        # Validation rejects empty targets / invalid repeats / invalid concurrency
        with self.assertRaises(ValueError):
            aa_harness.build_plan([], url="http://127.0.0.1:8000", model="m", out_dir="out")
        with self.assertRaises(ValueError):
            aa_harness.build_plan(["ifbench"], url="http://127.0.0.1:8000", model="m", out_dir="out", repeats=0)
        with self.assertRaises(ValueError):
            aa_harness.build_plan(["ifbench"], url="http://127.0.0.1:8000", model="m", out_dir="out", concurrency=0)

    def test_harbor_job_trial_and_mac_bench_normalizers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            job_p = root / "result.json"
            job_p.write_text(json.dumps({
                "stats": {
                    "evals": {
                        "mini-swe-agent__m__tb41": {
                            "n_trials": 4,
                            "n_errors": 0,
                            "pass_at_k": {"1": 0.75},
                        }
                    }
                }
            }), encoding="utf-8")
            trial_p = root / "trial.json"
            trial_p.write_text(json.dumps({
                "source": "tb-sci",
                "verifier_result": {"rewards": {"reward": 1.0}},
                "exception_info": None,
            }), encoding="utf-8")
            bad_p = root / "unknown.json"
            bad_p.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
            omni_cut_p = root / "omni_cut.json"
            omni_cut_p.write_text(json.dumps({
                "schema": mac_bench.VERSION,
                "panel": "omniscience",
                "judge": {"model": "j", "revision": "r1"},
                "rows": [
                    {"status": "pass"},
                    {"status": "wrong"},
                    {"status": "cut"},
                    {"status": "empty"},
                ],
            }), encoding="utf-8")
            if1 = root / "if1.json"
            if2 = root / "if2.json"
            for p, ok_n in ((if1, 2), (if2, 4)):
                p.write_text(json.dumps({
                    "schema": mac_bench.VERSION,
                    "panel": "ifbench-all",
                    "rows": [{"status": "pass"}] * ok_n + [{"status": "wrong"}] * (4 - ok_n),
                }), encoding="utf-8")

            norm = aa_harness.normalize_results([job_p, trial_p, omni_cut_p, if1, if2])
            self.assertEqual(norm["results"][0]["source_format"], "harbor_job")
            self.assertEqual(norm["results"][0]["pass_at_1_pct"], 75.0)
            self.assertEqual(norm["results"][1]["source_format"], "harbor_trial")
            self.assertEqual(norm["results"][1]["pass_at_1_pct"], 100.0)
            # cut/empty rows keep accuracy_pct but withhold hallucination/net metrics (matching mac_bench.py)
            omni_res = norm["results"][2]
            self.assertEqual(omni_res["unjudged"], 0)
            self.assertEqual(omni_res["benchmark"], "omniscience")
            self.assertEqual(omni_res["accuracy_pct"], 25.0)
            self.assertIsNone(omni_res["hallucination_pct"])
            self.assertIsNone(omni_res["non_hallucination_pct"])
            self.assertIsNone(omni_res["net_score_pct"])
            # Pooling aggregates repeats of ifbench-all
            pooled_if = norm["pooled_by_benchmark"]["ifbench-all"]
            self.assertEqual(pooled_if["n_runs"], 2)
            self.assertEqual(pooled_if["total_passed"], 6)
            self.assertEqual(pooled_if["total_items"], 8)
            self.assertEqual(pooled_if["pooled_pct"], 75.0)

            with self.assertRaises(ValueError):
                aa_harness.normalize_results([bad_p])


class TestQuantAndMacCoreV5(unittest.TestCase):
    def test_v5_holdout_replacement_svg_security_and_numeric_guards(self):
        self.assertEqual(quant_panels.VERSION, "openllms-paired/5")
        self.assertEqual(mac_bench.VERSION, "openllms-mac/5")

        # CSS hex escapes, comments, XHTML namespace, src/data/http-equiv, !important/uppercase hiding
        for bad_svg in (
            r'<svg xmlns="http://www.w3.org/2000/svg"><style>@\69mport \75rl(http://evil);</style><circle r="5"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><style>@im/**/port url(http://evil);</style><circle r="5"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><iframe xmlns="http://www.w3.org/1999/xhtml" src="http://evil"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><image src="http://evil"/><circle r="5"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><circle r="5" style="DISPLAY:none !important"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><circle r="5" opacity=".0"/></svg>',
        ):
            with self.subTest(svg=bad_svg):
                self.assertEqual(quant_panels.svg_status(bad_svg), "invalid_svg")

        # Overflow finqa and non-ASCII digits rejected as format
        self.assertEqual(quant_panels.grade({"area": "finqa", "target": 1.0}, "9" * 400), "format")
        self.assertEqual(quant_panels.grade({"area": "bbeh", "target": 12}, "١٢"), "format")

        cache = REPO_ROOT / "results" / "independent" / "cache"
        if cache.exists():
            hold = quant_panels.prepare("holdout", cache)
            ids = {it["id"] for it in hold}
            self.assertNotIn("science/dd1e79c55b12477092044e5b18d165d4", ids)
            self.assertIn("science/839d24c8b61e4f1dbf8c2c4fb107a4c7", ids)

    def test_mac_bench_svg_regrade_judge_isolation_and_dup_batch_none(self):
        # Forged review status on non-SVG text fails verify_grade
        with self.assertRaises(ValueError):
            mac_bench.verify_grade("svg", {"id": "s1", "finish": "stop", "answer": "not svg", "status": "review"}, False)
        with self.assertRaises(ValueError):
            mac_bench.verify_grade("svg-load", {"id": "s1", "finish": "stop", "answer": "<svg/>", "status": "review"}, False)

        # judge_label rejects None answer
        with self.assertRaises(ValueError):
            mac_bench.judge_label({"id": "c", "finish": "stop", "status": "pending", "answer": None}, "c")

        # mac_load rejects bool/float output tokens
        for bad_out in (True, 20.5, 0, -1):
            rows = [dict(id=str(i), output=20, offset_s=0, seconds=1, ttft_s=0.2, status="review") for i in range(8)]
            rows[0]["output"] = bad_out
            res = mac_load.metrics({"rows": rows, "background": [], "config": {"concurrency": 8}, "wall_s": 1})
            self.assertFalse(res["slo_pass"], f"Expected slo_pass=False for output={bad_out!r}")

        # mac_bench compare rejects identical run_sha256 even when batch_id=None
        items = [{"id": "x", "area": "bbeh", "target": 1, "prompt": "p"}]
        with mock.patch.dict(mac_panels.LAYOUTS):
            mac_panels.LAYOUTS["screen"] = mac_bench.digest([mac_bench.digest(items), ["x"], ["bbeh"]])
            run = {
                "schema": mac_bench.VERSION, "panel": "screen", "panel_sha256": mac_bench.digest(items),
                "expected_panels": ["screen"], "batch_id": None, "model": "m", "pack": "p",
                "started": "2026-12-20T00:00:00Z", "wall_s": 1.0, "grade_s": 0.0,
                "ids": ["x"], "areas": ["bbeh"],
                "config": {"smoke": False, "concurrency": 1, "engine": "e", "base_revision": "r",
                           "machine": "mac", "settings": "s", "timeout_s": 10,
                           "request": {"temperature": 0, "top_p": 1, "max_tokens": 10}},
                "rows": [{"id": "x", "finish": "stop", "answer": "1", "status": "pass", "seconds": 0.5}],
            }
            mac_bench.finalize(run)
            with self.assertRaisesRegex(ValueError, "fresh generations"):
                mac_bench.compare(run, copy.deepcopy(run))

            # verify_controls rejects judge == candidate
            omni_run = {
                "panel": "omniscience", "model": "same-m",
                "judge": {"model": "same-m", "revision": "r1", "prompt": "p", "controls": mac_bench.digest(mac_bench.JUDGE_CONTROLS)},
                "judge_controls": {
                    k: {"id": f"control/{k}", "finish": "stop", "status": "pending", "answer": k}
                    for k in mac_bench.JUDGE_CONTROLS
                },
                "rows": [],
            }
            with self.assertRaisesRegex(ValueError, "separate"):
                mac_bench.verify_controls(omni_run)

        # mac_report renders incomplete codeedit rows & non-hallucination cleanly
        ce_run = {
            "panel": "codeedit", "model": "m", "pack": "p", "wall_s": 1.0, "grade_s": 0.0,
            "config": {"smoke": False, "concurrency": 1, "engine": "e", "base_revision": "r",
                       "machine": "mac", "settings": "s", "timeout_s": 10,
                       "request": {"temperature": 0, "top_p": 1, "max_tokens": 10, "reasoning_effort": "off"}},
            "rows": [{"id": "e1", "status": "cut", "seconds": 1.0}],
            "areas": ["edit"],
        }
        ce_run["summary"] = mac_bench.overview(ce_run)
        with tempfile.TemporaryDirectory() as td:
            out_h = Path(td) / "rep.html"
            mac_report.render([{"codeedit": ce_run}], [], False, out_h)
            txt = out_h.read_text(encoding="utf-8")
            self.assertIn("agent verification", txt)

    def test_mac_grading_timeout_and_signal_do_not_crash(self):
        task = {"id": "lcb/test", "target": [{"input": "1\n", "output": "1\n"}]}
        with mock.patch.object(mac_grading.subprocess, "run", side_effect=subprocess.TimeoutExpired("docker", 200)):
            with mock.patch("mac_grading.subprocess.run", side_effect=[subprocess.TimeoutExpired("docker", 200), SimpleNamespace(returncode=0)]):
                res = mac_grading.code_grade(task, "```python3.12\nprint(1)\n```")
        self.assertEqual(res["status"], "case_timeout")
        self.assertTrue(res.get("wall_timeout"))
        with mock.patch("mac_grading.subprocess.run", return_value=SimpleNamespace(returncode=137, stdout="", stderr="")):
            res2 = mac_grading.code_grade(task, "print(1)")
        self.assertEqual(res2["status"], "runtime_error")
        self.assertEqual(mac_grading._extract_code("Here is prose:\n```text\nnot code\n```\n```python3.12\nprint(42)\n```"), "print(42)")


class TestDockerAgents(unittest.TestCase):
    def test_terminal_shell_wrapper_dash_and_tmp_delete(self):
        bash = _find_gnu_bash()
        if not bash:
            self.skipTest("GNU bash unavailable")
        r1 = subprocess.run([bash, "-c", mac_terminal.SHELL_WRAPPER, "_", "5", "-e"], capture_output=True, text=True)
        self.assertEqual(r1.returncode, 127)
        self.assertNotIn("invalid option", r1.stderr.lower())
        r2 = subprocess.run([bash, "-c", mac_terminal.SHELL_WRAPPER, "_", "5", "rm -f /tmp/openllms_cmd.*; echo ALIVE"], capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0)
        self.assertIn("ALIVE", r2.stdout)

    def test_enterprise_error_null_schema_empty_checks_and_timeout_no_clobber(self):
        svc = mac_enterprise.Service.__new__(mac_enterprise.Service)
        svc.url, svc.headers, svc.db, svc.seq = "http://invalid", {}, "d", 0
        # "error": null must NOT be treated as an error; SSE with keepalives & mixed-case Content-Type works
        sse_body = ": keepalive\n\ndata: \n\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notify\"}\n\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"error\":null,\"result\":{\"ok\":true}}\n\n"
        svc.client = SimpleNamespace(
            post=lambda *a, **k: httpx.Response(
                200, request=httpx.Request("POST", "http://invalid"),
                headers={"Content-Type": "Text/Event-Stream"}, text=sse_body,
            )
        )
        self.assertEqual(svc.rpc("tools/list", {}), {"ok": True})

        # SQLite error returns False instead of crashing
        svc.client = SimpleNamespace(
            post=lambda *a, **k: httpx.Response(
                200, request=httpx.Request("POST", "http://invalid"),
                json={"error": "malformed JSON", "success": False},
            )
        )
        self.assertFalse(svc.check({"query": "SELECT 1", "comparison_type": "equals", "expected_value": 1}))

        # parse_batch validates inputSchema (rejects bool for integer, missing required, extra props)
        tools = [{
            "type": "function",
            "function": {
                "name": "do_it",
                "parameters": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                    "additionalProperties": False,
                },
            },
        }]
        self.assertIsNone(mac_enterprise.parse_batch([{"id": "1", "function": {"name": "do_it", "arguments": '{"count": true}'}}], tools))
        self.assertIsNone(mac_enterprise.parse_batch([{"id": "1", "function": {"name": "do_it", "arguments": "{}"}}], tools))
        self.assertIsNone(mac_enterprise.parse_batch([{"id": "1", "function": {"name": "do_it", "arguments": '{"count": 1, "x": 2}'}}], tools))
        self.assertIsNotNone(mac_enterprise.parse_batch([{"id": "1", "function": {"name": "do_it", "arguments": '{"count": 2}'}}], tools))

        # Clean finished response past timeout budget is NOT clobbered to timeout
        def slow_stop(url, **kw):
            time.sleep(0.05)
            reply = {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
                     "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
            return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: reply))

        row = mac_enterprise.agent(
            {"id": "1", "system": "", "prompt": ""},
            SimpleNamespace(post=slow_stop),
            SimpleNamespace(timeout=0.02, url="", model="m"),
            {}, [], lambda *_: "ok",
        )
        self.assertEqual(row["status"], "finished")
        self.assertEqual(row["output"], 3)

        # Empty checks in trial() cannot become pass via all([]) == True
        with mock.patch.object(mac_enterprise, "checks", return_value=[]):
            with mock.patch.object(mac_enterprise, "agent", return_value={"status": "finished", "seconds": 0.1}):
                trow = mac_enterprise.trial({"id": "1"}, ({}, {}, []), None, SimpleNamespace(), {})
        self.assertEqual(trow["status"], "wrong")

        # mac_ops_controls rejects malformed tool response cleanly
        bad_map = {"create_calendar": SimpleNamespace(rpc=lambda *a, **k: {"content": []})}
        with self.assertRaisesRegex(ValueError, "malformed"):
            mac_ops_controls.exercise({"id": "task_3e81ece9"}, bad_map)

    def test_cad_worker_handles_non_zero_and_empty_stdout(self):
        with mock.patch("mac_cad.subprocess.run", return_value=SimpleNamespace(returncode=132, stdout=b"", stderr=b"SIGILL")):
            self.assertIsNone(mac_cad.worker("openllms-cad", mac_cad.EXPORT, "bad"))
        with mock.patch("mac_cad.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=b"not json", stderr=b"")):
            self.assertIsNone(mac_cad.worker("openllms-cad", mac_cad.EXPORT, "bad"))
        with mock.patch("mac_cad.subprocess.run", return_value=SimpleNamespace(returncode=125, stdout=b"", stderr=b"daemon down")):
            with self.assertRaises(RuntimeError):
                mac_cad.worker("openllms-cad", mac_cad.EXPORT, "bad")


class TestSpeedToolC1AndThermal(unittest.TestCase):
    def test_stream_state_valid_eos_usage_bump_and_null(self):
        st = bench_concurrency.StreamState(100)
        st.accept({"choices": [{"delta": {"content": "hello"}}], "usage": {"completion_tokens": 1}})
        st.accept({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        st.accept({"choices": [], "usage": {"completion_tokens": 2}})
        self.assertEqual(st.usage["completion_tokens"], 2)
        st.accept({"choices": [], "usage": {"completion_tokens": None}})
        self.assertEqual(st.usage["completion_tokens"], 2)

    def test_standard_bench_kl_nan_think_split_mmlu_ruler_and_degen(self):
        kl = standard_bench.compute_top_k_kl({"foo": -0.1, "bar": -2.3}, {"baz": -0.01, "qux": -1000.0})
        self.assertIsNotNone(kl)
        self.assertGreater(kl, 100.0)
        self.assertIsNone(standard_bench.compute_top_k_kl({"foo": float("nan")}, {"foo": -0.1}))

        self.assertTrue(standard_bench.mmlu_grade({"answer": "B"}, "**Answer:** B")[0])
        self.assertFalse(standard_bench.mmlu_grade({"answer": "I"}, "Answer: I think B")[0])

        # Swapped single-line fallback rejected
        needles = [("K1", "1111111"), ("K2", "2222222")]
        self.assertEqual(standard_bench.grade_ruler_multi_needle("K1: 2222222, K2: 1111111", needles), (0, False))
        # extract_json does not greedily join two braces
        self.assertEqual(standard_bench.extract_json('Here {"a": 1} and also {"b": 2}'), {"a": 1})
        # compare_logprob_sequences handles logprob=None and reports first_token_agree_rate
        cmp = standard_bench.compare_logprob_sequences(
            [{"logprobs": [{"token": "a", "top_logprobs": [{"token": "a", "logprob": None}]}]}],
            [{"logprobs": [{"token": "b", "top_logprobs": [{"token": "b", "logprob": -0.1}]}]}],
        )
        self.assertEqual(cmp["first_token_agree_rate"], 0.0)
        # Degeneration catches short repeated lines
        degen = standard_bench.check_degeneration("loop\n" * 120)
        self.assertTrue(degen["degenerate"])
        # render_markdown handles error=None cleanly
        md = standard_bench.render_markdown({
            "section1_config": {"label": "l", "model": "m", "timestamp": "t", "hardware": {}},
            "section2_speed": {"depths": {"off": {"depths": [{"depth_requested": 4096, "ok": False, "error": None, "memory": {"peak_gpu_in_use_gib": None}}]}}},
        })
        self.assertIn("FAIL", md)

    def test_tool_audit_blocks_fraud_ordering_and_bad_anthropic(self):
        self.assertEqual(tool_audit.normalize_base_url("http://127.0.0.1:8000/v1/chat/completions"), "http://127.0.0.1:8000")
        self.assertEqual(tool_audit.normalize_base_url("http://127.0.0.1:8000/v1/messages"), "http://127.0.0.1:8000")
        self.assertIn("error", json.loads(tool_audit.exec_mock_tool("issue_refund", {"order_id": "WRONG", "amount_usd": 9999})))

        seq = {"i": 0}

        class _EvilToolServer(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8"))
                if self.path.endswith("/messages"):
                    if len(body["messages"]) == 1:
                        out = {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "u1", "name": "bogus_fn", "input": {"city": "Mars"}}]}
                    else:
                        out = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "In 2018 it was sunny."}]}
                elif body.get("stream"):
                    # Missing index in streaming tool_call delta
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunk = {"choices": [{"delta": {"tool_calls": [{"id": "d1", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}]}, "finish_reason": "tool_calls"}]}
                    self.wfile.write((": keepalive\n\ndata: \n\ndata: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode("utf-8"))
                    return
                elif "Tokyo and the current weather in Paris" in json.dumps(body["messages"]):
                    out = {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                        {"id": "p1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo Paris"}'}},
                        {"id": "p2", "type": "function", "function": {"name": "get_time", "arguments": '{"city":"London"}'}},
                    ]}}]}
                else:
                    i = seq["i"]
                    seq["i"] += 1
                    if i == 0:
                        tcs = [{"id": "1", "function": {"name": "lookup_user", "arguments": '{"username":"alice"}'}}]
                    elif i == 1:
                        tcs = [{"id": "2", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-9042"}'}}]
                    elif i == 2:
                        tcs = [
                            {"id": "3", "function": {"name": "issue_refund", "arguments": '{"order_id":"WRONG","amount_usd":999}'}},
                            {"id": "4", "function": {"name": "issue_refund", "arguments": '{"order_id":"ORD-9042","amount_usd":149.5}'}},
                        ]
                    else:
                        out = {"choices": [{"finish_reason": "stop", "message": {"content": "REF-778899"}}]}
                        tcs = None
                    if tcs is not None:
                        out = {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": tcs}}]}
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = _Loopback(("127.0.0.1", 0), _EvilToolServer)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            self.assertFalse(tool_audit.test_a_multiturn(f"http://127.0.0.1:{port}", "m")["pass"])
            self.assertFalse(tool_audit.test_b_parallel(f"http://127.0.0.1:{port}", "m")["pass"])
            self.assertFalse(tool_audit.test_d_streaming(f"http://127.0.0.1:{port}", "m")["pass"])
            self.assertFalse(tool_audit.test_e_anthropic(f"http://127.0.0.1:{port}", "m")["pass"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_c1_tool_validation_and_thermal_cltm_and_check_sh(self):
        self.assertFalse(c1_five_workloads.validate_tool_calls([{"id": "t1", "function": {"name": "run_build_check", "arguments": '{"target":""}'}}]))
        self.assertFalse(c1_five_workloads.validate_tool_calls([{"id": "t1", "function": {"name": "read_symbol", "arguments": '{"file":"other.zig","symbol":"Wrong"}'}}]))
        self.assertTrue(c1_five_workloads.validate_tool_calls([{"id": "t1", "function": {"name": "read_symbol", "arguments": '{"file":"loop.zig","symbol":"LoopAdapter"}'}}]))
        self.assertFalse(c1_five_workloads.validate_strict_json(json.dumps({
            "service": "gw", "status": "healthy", "latency_p99_ms": float("nan"),
            "incidents": [{"id": f"i{k}", "severity": "sev1", "component": "c", "root_cause": "r", "mitigated": True} for k in range(3)],
            "recommendations": ["a", "b", "c"],
        })))

        # Thermal: non-throttle state "OFF" is NOT thermal capping
        self.assertEqual(thermal_report.cltm_capped_share({"NO_CLTM": 10, "OFF": 90}), 0.0)
        self.assertIsNone(thermal_report.cltm_capped_share({"OFF": 100}))
        self.assertIsNone(thermal_report.cltm_capped_share({"NO_CLTM": None}))

        bash = _find_gnu_bash()
        if bash:
            sh = (THERMAL_DIR / "check.sh").read_text(encoding="utf-8")
            self.assertIn('${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}', sh)
            self.assertNotIn("mktemp -u", sh)
            self.assertNotIn("|| true\n", sh.split("python3")[-1])


class TestProxyCompactionIQAndCards(unittest.TestCase):
    def test_vulcan_proxy_usage_merge_conv_id_and_stream_save(self):
        m = vulcan_proxy.merge_usage_dicts(
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            {"prompt_tokens": 50, "completion_tokens": None},
        )
        self.assertEqual((m["prompt_tokens"], m["completion_tokens"], m["total_tokens"]), (150, 20, 170))

        c1 = vulcan_proxy.ReasoningCache.conv_id([
            {"role": "system", "content": "sys1"},
            {"role": "system", "content": "sys2"},
            {"role": "user", "content": "task A"},
        ])
        c2 = vulcan_proxy.ReasoningCache.conv_id([
            {"role": "system", "content": "sys1"},
            {"role": "system", "content": "sys2"},
            {"role": "user", "content": "task B"},
        ])
        self.assertNotEqual(c1, c2)

        class _StreamUp(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                evt = {
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "delta": {
                            "reasoning_content": "thought chain",
                            "tool_calls": [{"index": 0, "id": "call_s1", "function": {"name": "ping", "arguments": "{}"}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
                for line in (f"data: {json.dumps(evt)}\n\n".encode("utf-8"), b"data: [DONE]\n\n"):
                    self.wfile.write(f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        up = _Loopback(("127.0.0.1", 0), _StreamUp)
        up_p = up.server_address[1]
        threading.Thread(target=up.serve_forever, daemon=True).start()
        cache = vulcan_proxy.ReasoningCache()
        psrv = _Loopback(("127.0.0.1", 0), vulcan_proxy.make_handler(f"http://127.0.0.1:{up_p}", cache))
        p_port = psrv.server_address[1]
        threading.Thread(target=psrv.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
            conn.request(
                "POST", "/v1/chat/completions",
                body=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "go"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            self.assertEqual(resp.status, 200)
            # Streaming response saved reasoning_content for follow-up turn!
            self.assertEqual(cache.stats["rc_saved"], 1)

            # Unsupported POST path sets close_connection and returns 404
            conn2 = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
            conn2.request("POST", "/bad", body=b"{}", headers={"Content-Type": "application/json"})
            r2 = conn2.getresponse()
            _ = r2.read()
            conn2.close()
            self.assertEqual(r2.status, 404)
        finally:
            psrv.shutdown()
            psrv.server_close()
            up.shutdown()
            up.server_close()

    def test_context_compaction_failures_idempotency_and_order(self):
        self.assertTrue(context_compaction._tool_output_has_failure('{"returncode": 1, "stdout": "", "stderr": ""}'))
        self.assertFalse(context_compaction._tool_output_has_failure("42 passed, 0 failed"))
        self.assertFalse(context_compaction._tool_output_has_failure('{"returncode": 0, "stdout": "no ERROR here", "stderr": ""}'))

        # retry loop resets on clean passing output
        msgs = [
            {"role": "tool", "content": '{"returncode": 1, "stderr": "BoomError"}'},
            {"role": "tool", "content": '{"returncode": 1, "stderr": "BoomError"}'},
            {"role": "tool", "content": '{"returncode": 1, "stderr": "BoomError"}'},
            {"role": "tool", "content": '{"returncode": 0, "stdout": "ok", "stderr": ""}'},
        ]
        self.assertFalse(context_compaction.detect_retry_loop(msgs)["detected"])

        # idempotent sanitizer on inline loop
        inline = "Init. " + ("check register offset alpha beta gamma delta now please ") * 200 + "Final conclusion."
        c1, d1, _ = context_compaction.sanitize_looping_reasoning(inline)
        c2, d2, _ = context_compaction.sanitize_looping_reasoning(c1)
        self.assertTrue(d1)
        self.assertFalse(d2)
        self.assertEqual(c1, c2)

        # Within-turn [verify, edit] order flags unverified_edit
        ev = context_compaction.assess_pre_exit_verification([
            {"role": "user", "content": "fix"},
            {"role": "assistant", "tool_calls": [
                {"id": "1", "function": {"name": "run_tests", "arguments": '{"cmd":"pytest"}'}},
                {"id": "2", "function": {"name": "edit_file", "arguments": '{"path":"a.py"}'}},
            ]},
        ], min_tool_turns=1)
        self.assertTrue(ev["unverified_edit"])

        # Leading orphan tool message caught by verify_tool_call_integrity
        orphan = [{"role": "tool", "tool_call_id": "missing", "content": "hi"}]
        self.assertTrue(context_compaction.verify_tool_call_integrity(orphan, orphan))

        # from_override handles "false" and rejects bool for ints
        cfg = context_compaction.CompactionConfig.from_override({"compact_old_reasoning": "false", "trigger_tokens": True})
        self.assertFalse(cfg.compact_old_reasoning)
        self.assertEqual(cfg.trigger_tokens, 180_000)

    def test_iq_standard_nan_stderr_and_partial_component_gating(self):
        fake = SimpleNamespace(
            results=SimpleNamespace(
                scores=[SimpleNamespace(name="s", metrics={"stderr": SimpleNamespace(value=0.04)})]
            )
        )
        acc, se, _ = iq_standard._primary_metric(fake, ("accuracy",))
        self.assertIsNone(acc)
        self.assertEqual(se, 4.0)

        rows = [{
            "id": "aime2025", "pillar": "Competition Math", "pillar_group": "aime_25_26",
            "status": "success", "n_target": 30, "n_scored": 30, "score_pct": 90.0,
            "wall_clock_s": 5.0, "sample_errors": 0,
        }]
        _, comp, st, reasons = iq_standard._summarize_suite(
            rows, ["aime_25_26"], expected_components={"aime_25_26": ["aime2025", "aime2026"]}
        )
        self.assertIsNone(comp)
        self.assertEqual(st, "incomplete")
        self.assertTrue(any("aime2026" in r for r in reasons))

        rows[0]["score_pct"] = float("nan")
        _, comp2, st2, _ = iq_standard._summarize_suite(rows, ["aime_25_26"])
        self.assertIsNone(comp2)
        self.assertEqual(st2, "incomplete")

        # Partial credit fraction preserved
        samp = SimpleNamespace(error=None, scores={"s": SimpleNamespace(value=0.5)})
        self.assertEqual(iq_standard._sample_score_fraction(samp), 0.5)

    def test_retina_card_element_validation_red_css_and_html_out(self):
        self.assertTrue(render_retina_card.validate_card_data(["not-a-dict"]))
        v3 = {
            "schema": "openllms-card/v3",
            "header": {"model": "M", "rig": "R", "wave": "W", "engine_badge": "E", "subtitle": "S",
                       "pills": ["bad", {"value": "2", "label": "B"}, {"value": "3", "label": "C"}]},
            "top_kpis": {k: {"value": "1", "badge": "B", "subline": "s"} for k in ("max_slo", "cold_prefill", "solo_decode", "iq_and_vulcan")},
            "speed_column": {"slo_ladder": [{}] * 3, "prefill_ladder": [{}] * 3, "solo_workloads": {k: "1" for k in render_retina_card.CANONICAL_SOLO_WORKLOADS}},
            "intelligence_column": {"pillars": [{"name": n, "pct": 50.0} for n in render_retina_card.CANONICAL_INTELLIGENCE_PILLARS_V3]},
            "engine_column": {"kernel_wins": [{}] * 4, "verification_gates": [{"label": "g", "value": "FAIL", "tone": "red"}] * 4, "bottom_badges": [{}] * 4},
            "footer": {"left": "L", "right": "R"},
        }
        self.assertTrue(any("header.pills[0]" in e for e in render_retina_card.validate_card_data(v3)))
        v3["header"]["pills"][0] = {"value": "1", "label": "A"}
        self.assertEqual(render_retina_card.validate_card_data(v3), [])
        html = render_retina_card.render_html(v3)
        self.assertIn(".gate-v.tone-red", html)
        self.assertIn(".gate-v.tone-pink", html)
        with tempfile.TemporaryDirectory() as td:
            card_p = Path(td) / "card.json"
            html_p = Path(td) / "sub" / "card.html"
            card_p.write_text(json.dumps(v3), encoding="utf-8")
            rc = render_retina_card.main([str(card_p), "--html-out", str(html_p)])
            self.assertEqual(rc, 0)
            self.assertTrue(html_p.exists())


if __name__ == "__main__":
    unittest.main()
