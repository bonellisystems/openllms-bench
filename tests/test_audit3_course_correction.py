#!/usr/bin/env python3
"""Audit 3 regression suite covering all independent-review course corrections.

Runs 100% offline using pure unit tests and ephemeral 127.0.0.1:0 loopback mock servers.
Never contacts any live inference server, router, cloud API, or external service.
"""

from __future__ import annotations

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
for p in (str(BENCH_DIR), str(CARDS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import aa_harness  # noqa: E402
import bench_concurrency  # noqa: E402
import c1_five_workloads  # noqa: E402
import iq_standard  # noqa: E402
import mac_bench  # noqa: E402
import mac_cad  # noqa: E402
import mac_enterprise  # noqa: E402
import mac_load  # noqa: E402
import mac_panels  # noqa: E402
import mac_terminal  # noqa: E402
import quant_compare  # noqa: E402
import quant_panels  # noqa: E402
import render_retina_card  # noqa: E402
import standard_bench  # noqa: E402
import tool_audit  # noqa: E402
import vulcan_proxy  # noqa: E402


class _LoopbackServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TestTerminalEnterpriseAndCad(unittest.TestCase):
    def test_shell_wrapper_large_stdout_no_sigpipe(self):
        bash = None
        for cand in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe", "/bin/bash", "/usr/bin/bash"):
            if Path(cand).exists():
                bash = cand
                break
        if bash is None:
            found = shutil.which("bash")
            if found and "system32" not in found.lower():
                bash = found
        if not bash:
            self.skipTest("GNU bash not installed")
        with tempfile.TemporaryDirectory() as td:
            # Convert path to POSIX form on Windows Git Bash if needed
            marker = Path(td) / "done.marker"
            marker_posix = marker.as_posix()
            if len(marker_posix) >= 2 and marker_posix[1] == ":":
                marker_posix = "/" + marker_posix[0].lower() + marker_posix[2:]
            # Emit >256 KB stdout (>64 KB pipe buffer) then write marker file
            cmd = f"seq 1 40000; echo ok > '{marker_posix}'"
            proc = subprocess.run(
                [bash, "-c", mac_terminal.SHELL_WRAPPER, "_", "30", cmd],
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, f"Unexpected rc={proc.returncode} stderr={proc.stderr}")
            self.assertTrue(marker.exists(), "Command after large stdout did not execute (SIGPIPE regression)")
            self.assertIn("[output truncated:", proc.stdout)
            self.assertLess(len(proc.stdout), 17000)

    def test_enterprise_turn24_clean_completion_and_timeout_breaks(self):
        # 1. 23 tool-call turns followed by clean stop on turn 24 -> status="done", hit_turn_limit=True
        call_n = {"i": 0}

        class FakeClient:
            def post(self, url, **kwargs):
                call_n["i"] += 1
                if call_n["i"] < mac_enterprise.MAX_TURNS:
                    reply = {
                        "model": "stub",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{
                                    "id": f"c{call_n['i']}",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": "{}"},
                                }],
                            },
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                else:
                    reply = {
                        "model": "stub",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "all done"},
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: reply))

        item = {"id": "ent-1", "system": "sys", "prompt": "do work"}
        args = SimpleNamespace(url="http://127.0.0.1:0", model="stub", timeout=60.0)
        res = mac_enterprise.agent(item, FakeClient(), args, {"temperature": 0}, [], lambda n, a, r: "ok")
        self.assertEqual(res["status"], "finished")
        self.assertEqual(res["turns"], mac_enterprise.MAX_TURNS)

        # 2. Inner-loop timeout inside tool execution breaks immediately with exact turn count = 1
        class OneToolClient:
            def post(self, url, **kwargs):
                reply = {
                    "model": "stub",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "slow", "arguments": "{}"}},
                                {"id": "c2", "type": "function", "function": {"name": "slow", "arguments": "{}"}},
                            ],
                        },
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
                return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: reply))

        def slow_invoke(name, a, rem):
            time.sleep(0.06)
            return "ok"

        slow_tools = [{"type": "function", "function": {"name": "slow", "parameters": {"type": "object", "properties": {}}}}]
        args_short = SimpleNamespace(url="http://127.0.0.1:0", model="stub", timeout=0.04)
        res_to = mac_enterprise.agent(item, OneToolClient(), args_short, {"temperature": 0}, slow_tools, slow_invoke)
        self.assertEqual(res_to["status"], "timeout")
        self.assertEqual(res_to["turns"], 1)

    def test_enterprise_http_500_returns_error_status_not_crash(self):
        class Err500Client:
            def post(self, url, **kwargs):
                req = httpx.Request("POST", url)
                resp = httpx.Response(500, request=req, text="boom")
                raise httpx.HTTPStatusError("500", request=req, response=resp)

        item = {"id": "ent-err", "system": "sys", "prompt": "do work"}
        args = SimpleNamespace(url="http://127.0.0.1:0", model="stub", timeout=10.0)
        res = mac_enterprise.agent(item, Err500Client(), args, {"temperature": 0}, [], lambda n, a, r: "ok")
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error"], "HTTP 500")

    def test_cad_worker_treats_sigabrt_134_as_invalid_shape(self):
        fake = SimpleNamespace(returncode=134, stdout=b"", stderr=b"OCCT SIGABRT")
        with mock.patch.object(mac_cad.subprocess, "run", return_value=fake):
            out = mac_cad.worker("openllms-cad", mac_cad.EXPORT, "import cadquery as cq")
        self.assertIsNone(out)


class TestMacBenchAndLoadV4(unittest.TestCase):
    def test_svg_load_100pct_errors_is_invalid_not_pass(self):
        run = {
            "version": mac_bench.VERSION,
            "panel": "svg-load",
            "pack": "base",
            "model": "stub",
            "served_model": None,
            "url": "http://127.0.0.1:0",
            "panel_digest": quant_compare.PANELS["svg"],
            "task_count": 8,
            "expected_panels": ["svg-load"],
            "config": {"temperature": 0, "max_tokens": 4096, "concurrency": 8},
            "started": "2026-12-20T00:00:00Z",
            "wall_s": 2.0,
            "grade_s": 0.0,
            "rows": [
                {
                    "id": f"svg-{i}",
                    "area": "svg",
                    "prompt": "draw",
                    "answer": "",
                    "finish": "error",
                    "status": "error",
                    "offset_s": 0.0,
                    "seconds": 0.2,
                    "input": None,
                    "output": None,
                    "reasoning": None,
                    "served_model": None,
                    "error": "HTTP 500",
                    "ttft_s": None,
                }
                for i in range(8)
            ],
            "background": [],
        }
        ov = mac_bench.overview(run)
        self.assertEqual(ov["state"], "invalid")
        self.assertEqual(ov["outcomes"]["error"], 8)

    def test_svg_load_heterogeneous_lengths_passes_active_stream_slo(self):
        # 4 streams produce 500 tokens in 20s (25 tok/s each); 4 streams produce 4000 tokens in 160s (25 tok/s each).
        # Wall-clock avg (total/wall/8) = 18000 / 160 / 8 = 14.06 < 15, but active stream rate is 25.0 tok/s!
        rows = []
        for i in range(4):
            rows.append({"id": f"s{i}", "status": "review", "output": 500, "offset_s": 0.0, "seconds": 20.0, "ttft_s": 0.4})
        for i in range(4, 8):
            rows.append({"id": f"s{i}", "status": "review", "output": 4000, "offset_s": 0.0, "seconds": 160.0, "ttft_s": 0.5})
        run = {"rows": rows, "background": [], "wall_s": 160.0, "config": {"concurrency": 8}}
        summary = mac_load.metrics(run)
        self.assertAlmostEqual(summary["per_stream_wall_tps"], 14.06, places=2)
        self.assertAlmostEqual(summary["mean_stream_tps"], 25.0, places=2)
        self.assertAlmostEqual(summary["min_stream_tps"], 25.0, places=2)
        self.assertTrue(summary["slo_pass"])

    def test_judge_preserves_expected_panels_defaults_effort_and_computes_hallucination(self):
        cache = REPO_ROOT / "results" / "independent" / "cache"
        if not cache.exists():
            self.skipTest("local verified cache absent")
        seen_bodies: list[dict] = []

        class _JudgeHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                out = json.dumps({"data": [{"id": "judge-stub"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                seen_bodies.append(body)
                prompt_txt = body["messages"][-1]["content"]
                # Match JUDGE_CONTROLS accurately; grade candidate rows B (wrong) and D (abstain)
                if "How many minutes are in one hour?" in prompt_txt:
                    letter = "A"
                elif "How many legs does a spider have?" in prompt_txt:
                    letter = "B"
                elif "first Moon landing" in prompt_txt:
                    letter = "C"
                elif "capital of Italy" in prompt_txt:
                    letter = "D"
                else:
                    letter = "B" if "ANSWER_WRONG" in prompt_txt else "D"
                out = json.dumps({
                    "id": f"j-{len(seen_bodies)}",
                    "model": "judge-stub",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": letter}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 2},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = _LoopbackServer(("127.0.0.1", 0), _JudgeHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            items = mac_panels.build("omniscience", cache)[:2]
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                raw_path = td_p / "omniscience.json"
                judged_dir = td_p / "judged"
                judged_path = judged_dir / "omniscience.json"
                rows = [
                    {
                        "id": items[0]["id"],
                        "area": items[0]["area"],
                        "prompt": items[0]["prompt"],
                        "target": items[0]["target"],
                        "answer": "ANSWER_WRONG",
                        "finish": "stop",
                        "status": "review",
                        "seconds": 0.25,
                        "input": 20,
                        "output": 10,
                        "reasoning": 0,
                        "served_model": "cand",
                        "error": None,
                    },
                    {
                        "id": items[1]["id"],
                        "area": items[1]["area"],
                        "prompt": items[1]["prompt"],
                        "target": items[1]["target"],
                        "answer": "I am not sure.",
                        "finish": "stop",
                        "status": "review",
                        "seconds": 0.25,
                        "input": 20,
                        "output": 10,
                        "reasoning": 0,
                        "served_model": "cand",
                        "error": None,
                    },
                ]
                raw_run = {
                    "schema": mac_bench.VERSION,
                    "batch_id": "test-batch-1",
                    "panel": "omniscience",
                    "pack": "base",
                    "model": "cand",
                    "served_model": "cand",
                    "panel_sha256": mac_bench.digest(items),
                    "ids": [it["id"] for it in items],
                    "areas": [it["area"] for it in items],
                    "expected_panels": ["screen", "ifbench", "benchcad", "omniscience"],
                    "config": {
                        "smoke": True,
                        "concurrency": 1,
                        "engine": "stub",
                        "base_revision": "r1",
                        "machine": "test",
                        "settings": "default",
                        "timeout_s": 120,
                        "request": {"temperature": 0, "top_p": 1, "max_tokens": 512, "stream": False},
                    },
                    "wall_s": 1.0,
                    "grade_s": 0.0,
                    "rows": rows,
                }
                raw_run["summary"] = mac_bench.overview(raw_run)
                raw_run["run_sha256"] = quant_compare.checksum(raw_run)
                raw_path.write_text(json.dumps(raw_run), encoding="utf-8")

                args = SimpleNamespace(
                    url=f"http://127.0.0.1:{port}",
                    judge_model="judge-stub",
                    judge_revision="rev1",
                    judge_effort="default",
                    cache=cache,
                    run=raw_path,
                    out=judged_dir,
                    concurrency=1,
                )
                mac_bench.judge(args)
                judged = json.loads(judged_path.read_text(encoding="utf-8"))

                # 1. Default judge effort omits chat_template_kwargs (server-agnostic)
                self.assertEqual(len(seen_bodies), 6)  # 4 controls + 2 candidate rows
                for b in seen_bodies:
                    self.assertNotIn("chat_template_kwargs", b)

                # 2. expected_panels is preserved intact
                self.assertEqual(judged["expected_panels"], ["screen", "ifbench", "benchcad", "omniscience"])

                # 3. AA-Omniscience hallucination rate = wrong / (wrong + partial + abstain) = 1 / 2 = 50.0%
                ov = judged["summary"]
                self.assertEqual(ov["state"], "scored")
                self.assertEqual(ov["solved"], 0)
                self.assertEqual(ov["net_pct"], -50.0)
                self.assertEqual(ov["hallucination_pct"], 50.0)
                self.assertEqual(ov["non_hallucination_pct"], 50.0)

                # 4. Standalone judged omniscience folder renders a valid report without failing completeness check
                rep_out = td_p / "solo_report_out"
                mac_bench.report(SimpleNamespace(runs=[judged_dir], baseline=None, out=rep_out, cross_model=False, load_sweep=False))
                self.assertTrue((rep_out / "index.html").exists())
                self.assertIn("hallucination", (rep_out / "index.html").read_text(encoding="utf-8").lower())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_verify_grade_rejects_invented_status_and_inconsistent_cad(self):
        bad_screen = {
            "id": "s1",
            "area": "math",
            "finish": "stop",
            "status": "invented_status",
            "answer": "FINAL: 4",
            "seconds": 0.1,
            "input": 10,
            "output": 5,
            "reasoning": 0,
            "served_model": "m",
            "error": None,
        }
        with self.assertRaises(ValueError):
            mac_bench.verify_grade("screen", bad_screen, False)

        bad_cad = {
            "id": "c1",
            "area": "benchcad",
            "finish": "stop",
            "status": "pass",
            "ratio": 0.0,
            "answer": "FINAL: 10",
            "seconds": 0.1,
            "input": 10,
            "output": 5,
            "reasoning": 0,
            "served_model": "m",
            "error": None,
        }
        with self.assertRaises(ValueError):
            mac_bench.verify_grade("benchcad", bad_cad, False)


class TestQuantPanelsAndStatsV4(unittest.TestCase):
    def test_v4_excludes_broken_supergpqa_and_finqa_keys(self):
        self.assertEqual(quant_panels.VERSION, "openllms-paired/5")
        cache = REPO_ROOT / "results" / "independent" / "cache"
        if not cache.exists():
            self.skipTest("local verified cache absent")
        items = quant_panels.prepare("screen", cache) + quant_panels.prepare("holdout", cache)
        ids = {it["id"] for it in items}
        self.assertNotIn("science/86d96737b48b4892968a6b049b394bfc", ids)
        self.assertIn("science/833a17ffc4334e8495501d678669aae8", ids)
        for bad in (
            "finqa/AMT/2016/page_125.pdf-2",
            "finqa/C/2009/page_197.pdf-1",
            "finqa/DVN/2015/page_79.pdf-3",
            "finqa/DVN/2018/page_35.pdf-4",
            "finqa/FBHS/2017/page_83.pdf-2",
        ):
            self.assertNotIn(bad, ids)

    def test_indented_final_line_and_nested_svg_style_import(self):
        status = quant_panels.grade({"area": "bbeh", "target": 42}, "reasoning\n  FINAL: 42  ")
        self.assertEqual(status, "pass")
        evil_svg = '<svg xmlns="http://www.w3.org/2000/svg"><style><x/>@import url(http://evil);</style><rect width="10" height="10"/></svg>'
        self.assertEqual(quant_panels.svg_status(evil_svg), "invalid_svg")

    def test_paired_ci_conditional_loss_floor_saturation_and_overflow_safe_binomial(self):
        ub = quant_compare.loss_upper(2000, 10)
        self.assertGreater(ub, 0.005)
        self.assertLess(ub, 0.02)

        def mk_pairs(base_statuses, cand_statuses):
            return [
                ({"id": f"id-{i}", "status": bs}, {"id": f"id-{i}", "status": cs})
                for i, (bs, cs) in enumerate(zip(base_statuses, cand_statuses))
            ]

        # Floor-saturated baseline (0/10 passes)
        res_floor = quant_compare.paired(mk_pairs(["wrong"] * 10, ["wrong"] * 10))
        self.assertTrue(res_floor["floor_saturated"])
        self.assertIsNone(res_floor["conditional_loss_pct"])
        self.assertEqual(len(res_floor["delta_ci95_pp"]), 2)

        # Normal paired comparison: baseline passes 8/10, candidate loses 2 of those 8 -> 25% conditional loss
        base_s = ["pass"] * 8 + ["wrong"] * 2
        cand_s = ["pass"] * 6 + ["wrong"] * 4
        res = quant_compare.paired(mk_pairs(base_s, cand_s))
        self.assertFalse(res["floor_saturated"])
        self.assertEqual(res["conditional_loss_pct"], 25.0)
        self.assertEqual(res["delta_pp"], -20.0)
        lo, hi = res["delta_ci95_pp"]
        self.assertLess(lo, -20.0)
        self.assertGreater(hi, -20.0)

    def test_bench_concurrency_empty_ttft_is_none(self):
        self.assertIsNone(bench_concurrency.percentile([], 95))
        src = (BENCH_DIR / "bench_concurrency.py").read_text(encoding="utf-8")
        self.assertIn("openllms-concurrency-slo/2.4", src)


class TestStandardBenchToolAuditC1(unittest.TestCase):
    def test_standard_bench_kl_exactness_and_prefix_divergence(self):
        kl = standard_bench.compute_top_k_kl(
            {"a": math.log(0.5), "b": math.log(0.5)},
            {"a": math.log(0.6), "b": math.log(0.4)},
        )
        expected = 0.5 * math.log(0.5 / 0.6) + 0.5 * math.log(0.5 / 0.4)
        self.assertAlmostEqual(kl, expected, places=7)
        self.assertAlmostEqual(
            standard_bench.compute_top_k_kl(
                {"a": math.log(0.7), "b": math.log(0.3)},
                {"a": math.log(0.7), "b": math.log(0.3)},
            ),
            0.0,
            places=12,
        )

        # Divergence at index 1 must stop comparison before index 2 (mismatched prefix)
        base_rows = [{
            "logprobs": [
                {"token": "The", "top_logprobs": [{"token": "The", "logprob": math.log(0.8)}, {"token": "A", "logprob": math.log(0.2)}]},
                {"token": "cat", "top_logprobs": [{"token": "cat", "logprob": math.log(0.6)}, {"token": "dog", "logprob": math.log(0.4)}]},
                {"token": "sat", "top_logprobs": [{"token": "sat", "logprob": math.log(0.9)}, {"token": "ran", "logprob": math.log(0.1)}]},
            ]
        }]
        cand_rows = [{
            "logprobs": [
                {"token": "The", "top_logprobs": [{"token": "The", "logprob": math.log(0.8)}, {"token": "A", "logprob": math.log(0.2)}]},
                {"token": "dog", "top_logprobs": [{"token": "cat", "logprob": math.log(0.4)}, {"token": "dog", "logprob": math.log(0.6)}]},
                {"token": "barked", "top_logprobs": [{"token": "barked", "logprob": math.log(0.99)}, {"token": "ran", "logprob": math.log(0.01)}]},
            ]
        }]
        cmp = standard_bench.compare_logprob_sequences(base_rows, cand_rows)
        self.assertEqual(cmp["aligned_positions"], 2)  # positions 0 and 1 ONLY
        self.assertEqual(cmp["diverged_passages"], 1)
        self.assertEqual(cmp["top1_agree_vs_baseline"], 0.5)

    def test_standard_bench_url_norm_and_ruler_rejects_swapped_keys(self):
        self.assertEqual(standard_bench.normalize_v1_url("http://127.0.0.1:8000"), "http://127.0.0.1:8000/v1")
        self.assertEqual(standard_bench.normalize_v1_url("http://127.0.0.1:8000/v1/"), "http://127.0.0.1:8000/v1")
        needles = [("ORBIT_ALPHA", "1111111"), ("ORBIT_BRAVO", "2222222")]
        swapped = json.dumps({"ORBIT_ALPHA": "2222222", "ORBIT_BRAVO": "1111111"})
        exact = json.dumps({"ORBIT_ALPHA": "1111111", "ORBIT_BRAVO": "2222222"})
        self.assertEqual(standard_bench.grade_ruler_multi_needle(swapped, needles), (0, True))
        self.assertEqual(standard_bench.grade_ruler_multi_needle(exact, needles), (2, True))

    def test_tool_audit_rejects_wrong_refund_bad_schema_and_no_prose_leak(self):
        self.assertEqual(tool_audit.check_leaks("Use a function_call to inspect orders."), [])
        self.assertEqual(tool_audit.normalize_base_url("http://127.0.0.1:8000/v1"), "http://127.0.0.1:8000")

        step = {"n": 0}

        class _BadToolServer(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                if body.get("response_format"):
                    # C3: wrong city, bool as int, extra property
                    msg = {"role": "assistant", "content": json.dumps({"city": "Paris", "population_millions": True, "is_capital": True, "extra": 1})}
                    fin = "stop"
                elif body.get("tool_choice") == "required":
                    msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}]}
                    fin = "tool_calls"
                elif isinstance(body.get("tool_choice"), dict):
                    msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_time", "arguments": '{"city":"Tokyo"}'}}]}
                    fin = "tool_calls"
                else:
                    # Test A: wrong refund amount $999999!
                    i = step["n"]
                    step["n"] += 1
                    if i == 0:
                        msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "lookup_user", "arguments": '{"username":"alice"}'}}]}
                        fin = "tool_calls"
                    elif i == 1:
                        msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "a2", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-9042"}'}}]}
                        fin = "tool_calls"
                    elif i == 2:
                        msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "a3", "type": "function", "function": {"name": "issue_refund", "arguments": '{"order_id":"WRONG","amount_usd":999999}'}}]}
                        fin = "tool_calls"
                    else:
                        msg = {"role": "assistant", "content": "Refunded with REF-778899."}
                        fin = "stop"
                out = json.dumps({"choices": [{"index": 0, "finish_reason": fin, "message": msg}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = _LoopbackServer(("127.0.0.1", 0), _BadToolServer)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            res_a = tool_audit.test_a_multiturn(f"http://127.0.0.1:{port}/v1", "stub")
            self.assertFalse(res_a["pass"])
            self.assertFalse(res_a["args_valid"])

            res_c = tool_audit.test_c_forced_and_schema(f"http://127.0.0.1:{port}/v1", "stub")
            self.assertFalse(res_c["json_schema"]["pass"])
            self.assertFalse(res_c["pass"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_c1_deterministic_context_and_strict_json_rejects_bool(self):
        c1 = c1_five_workloads.build_repo_context_7k()
        c2 = c1_five_workloads.build_repo_context_7k()
        self.assertEqual(c1, c2)
        self.assertGreater(len(c1), 25000)
        self.assertIn("LoopAdapter", c1)

        bad_json = json.dumps({
            "service": "gw",
            "status": "healthy",
            "latency_p99_ms": True,
            "incidents": [
                {"id": f"i{k}", "severity": "sev2", "component": "c", "root_cause": "r", "mitigated": True}
                for k in range(3)
            ],
            "recommendations": ["a", "b", "c"],
        })
        self.assertFalse(c1_five_workloads.validate_strict_json(bad_json))


class TestVulcanProxyIQCardsAndAAHarness(unittest.TestCase):
    def test_vulcan_proxy_defaults_nudge_usage_reset_and_sse_streaming(self):
        seen_upstream: list[dict] = []

        class _Upstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(cl).decode("utf-8"))
                seen_upstream.append(body)

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for chunk_txt in ("hello ", "world"):
                        line = (
                            "data: "
                            + json.dumps({"choices": [{"index": 0, "delta": {"content": chunk_txt}}]})
                            + "\n\n"
                        ).encode("utf-8")
                        self.wfile.write(f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.08)
                    done = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(done):x}\r\n".encode("ascii") + done + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return

                # Non-streaming: differentiate initial vs nudge call (nudge appends draft assistant + user prompt)
                is_nudge = len(body.get("messages", [])) > 4
                out = json.dumps({
                    "id": "r2" if is_nudge else "r1",
                    "model": body.get("model", "stub"),
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "confirmed" if is_nudge else "draft"},
                    }],
                    "usage": {
                        "prompt_tokens": 200 if is_nudge else 100,
                        "completion_tokens": 40 if is_nudge else 25,
                        "total_tokens": 240 if is_nudge else 125,
                        "completion_tokens_details": {"reasoning_tokens": 15 if is_nudge else 10},
                    },
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        up = _LoopbackServer(("127.0.0.1", 0), _Upstream)
        up_port = up.server_address[1]
        threading.Thread(target=up.serve_forever, daemon=True).start()

        cache = vulcan_proxy.ReasoningCache()
        psrv = _LoopbackServer(
            ("127.0.0.1", 0),
            vulcan_proxy.make_handler(
                f"http://127.0.0.1:{up_port}",
                cache,
                verify_before_exit_default=True,
                verify_min_turns=1,
            ),
        )
        p_port = psrv.server_address[1]
        threading.Thread(target=psrv.serve_forever, daemon=True).start()
        try:
            def _post(payload):
                conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
                try:
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    r = conn.getresponse()
                    return r.status, dict(r.getheaders()), json.loads(r.read().decode("utf-8"))
                finally:
                    conn.close()

            # 1. Default strip_zero_temp=False preserves temperature=0
            st, _, _ = _post({"model": "stub", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 200)
            self.assertEqual(seen_upstream[-1].get("temperature"), 0)
            self.assertEqual(cache.stats["temp_stripped"], 0)

            # 2. --verify-before-exit sums usage from call #1 + call #2 & sets header
            tools = [{"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}}]
            edit_msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "fix bug"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "t1", "name": "edit_file", "content": "updated src/a.py"},
            ]
            st2, hdrs2, body2 = _post({"model": "stub", "messages": edit_msgs, "tools": tools})
            self.assertEqual(st2, 200)
            self.assertEqual(hdrs2.get("X-OpenLLMs-Proxy-Nudged"), "1")
            self.assertEqual(body2["usage"]["prompt_tokens"], 300)
            self.assertEqual(body2["usage"]["completion_tokens"], 65)
            self.assertEqual(body2["usage"]["total_tokens"], 365)
            self.assertEqual(body2["usage"]["completion_tokens_details"]["reasoning_tokens"], 25)

            # 3. Starting a fresh conversation with identical system+user resets pre-exit state
            st3, _, _ = _post({"model": "stub", "messages": edit_msgs[:2], "tools": tools})
            self.assertEqual(st3, 200)
            st4, hdrs4, _ = _post({"model": "stub", "messages": edit_msgs, "tools": tools})
            self.assertEqual(st4, 200)
            self.assertEqual(hdrs4.get("X-OpenLLMs-Proxy-Nudged"), "1")

            # 4. Streaming SSE passes chunks through incrementally (first chunk arrives before stream finishes)
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
            t0 = time.perf_counter()
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"model": "stub", "stream": True, "messages": [{"role": "user", "content": "stream"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            first_line = resp.readline()
            t_first = time.perf_counter() - t0
            rest = resp.read()
            t_total = time.perf_counter() - t0
            conn.close()
            self.assertIn(b"hello", first_line)
            self.assertIn(b"[DONE]", rest)
            self.assertLess(t_first, t_total - 0.04, f"SSE was buffered: t_first={t_first:.3f}s t_total={t_total:.3f}s")
        finally:
            psrv.shutdown()
            psrv.server_close()
            up.shutdown()
            up.server_close()

    def test_iq_standard_primary_metric_no_clobber_and_incomplete_suite_gating(self):
        fake_log = SimpleNamespace(
            results=SimpleNamespace(
                scores=[
                    SimpleNamespace(
                        name="primary_scorer",
                        metrics={
                            "accuracy": SimpleNamespace(value=0.75),
                            "stderr": SimpleNamespace(value=0.04),
                            "custom_pct": SimpleNamespace(value=1.0),
                        },
                    ),
                    SimpleNamespace(
                        name="secondary_scorer",
                        metrics={"accuracy": SimpleNamespace(value=0.25)},
                    ),
                ]
            )
        )
        acc, se, raw = iq_standard._primary_metric(fake_log, ("accuracy",))
        self.assertEqual(acc, 75.0)
        self.assertEqual(se, 4.0)
        self.assertEqual(raw["primary_scorer.accuracy"], 75.0)
        self.assertEqual(raw["secondary_scorer.accuracy"], 25.0)
        self.assertEqual(raw["custom_pct"], 1.0)  # *_pct must NOT be multiplied by 100

        # Incomplete suite (missing pillar or sample_errors > 0) must withhold composite_index
        rows = [{
            "id": "humaneval_rush",
            "pillar": "Coding + Rush",
            "pillar_group": "humaneval_rush",
            "status": "success",
            "n_target": 164,
            "n_scored": 164,
            "score_pct": 90.0,
            "wall_clock_s": 10.0,
            "sample_errors": 0,
        }]
        pillars, comp, status, reasons = iq_standard._summarize_suite(rows, ["humaneval_rush", "bfcl_smoke"])
        self.assertIsNone(comp)
        self.assertEqual(status, "incomplete")
        self.assertTrue(any("bfcl_smoke" in r for r in reasons))

        rows[0]["sample_errors"] = 2
        _, comp2, status2, reasons2 = iq_standard._summarize_suite(rows, ["humaneval_rush"])
        self.assertIsNone(comp2)
        self.assertEqual(status2, "incomplete")
        self.assertTrue(any("sample_errors=2" in r for r in reasons2))

    def test_retina_card_v3_defaults_and_bool_rejection(self):
        v3_data = {
            "schema": "openllms-card/v3",
            "header": {
                "model": "ModelX",
                "rig": "Mac Studio",
                "wave": "W1",
                "engine_badge": "ENGINE",
                "subtitle": "Sub",
                "pills": [{"value": "1", "label": "A"}, {"value": "2", "label": "B"}, {"value": "3", "label": "C"}],
            },
            "top_kpis": {
                "max_slo": {"value": "10", "badge": "OK", "subline": "s"},
                "cold_prefill": {"value": "10", "badge": "OK", "subline": "s"},
                "solo_decode": {"value": "10", "badge": "OK", "subline": "s"},
                "iq_and_vulcan": {"value": "70", "badge": "OK", "subline": "s"},
            },
            "speed_column": {
                "slo_ladder": [{"conc": "1"}] * 3,
                "prefill_ladder": [{"depth": "4K"}] * 3,
                "solo_workloads": {k: "50" for k in render_retina_card.CANONICAL_SOLO_WORKLOADS},
            },
            "intelligence_column": {
                "pillars": [{"name": n, "pct": 50.0} for n in render_retina_card.CANONICAL_INTELLIGENCE_PILLARS_V3],
            },
            "engine_column": {
                "kernel_wins": [{"title": "t"}] * 4,
                "verification_gates": [{"label": "g"}] * 4,
                "bottom_badges": [{"value": "v"}] * 4,
            },
            "footer": {"left": "L", "right": "R"},
        }
        self.assertEqual(render_retina_card.validate_card_data(v3_data), [])
        html = render_retina_card.render_html(v3_data)
        self.assertIn("OPENLLMS FRONTIER IQ v2", html)
        self.assertNotIn("VULCAN V4", html)

        v3_data["intelligence_column"]["pillars"][0]["pct"] = True
        errs = render_retina_card.validate_card_data(v3_data)
        self.assertTrue(any("missing numeric 'pct'" in e for e in errs))

    def test_aa_harness_matrix_plan_and_normalize(self):
        self.assertEqual(sum(r["weight_pct"] for r in aa_harness.AA_V51_MATRIX), 100)
        plan = aa_harness.build_plan(
            ["all-open"],
            url="http://127.0.0.1:8000",
            model="test-model",
            out_dir="results/aa-test",
        )
        self.assertEqual(plan["schema"], aa_harness.SCHEMA_PLAN)
        self.assertFalse(plan["aa_v51_coverage"]["official_aa_v51_index_computable"])
        self.assertEqual(plan["aa_v51_coverage"]["full_public_weight_pct"], 25)
        self.assertEqual(plan["aa_v51_coverage"]["partial_public_weight_pct"], 15)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            harbor_p = td_p / "tb41.json"
            harbor_p.write_text(json.dumps({
                "dataset": "terminal-bench@4.1",
                "trials": [{"reward": 1.0}, {"reward": 0.0}, {"reward": 1.0}, {"reward": 1.0}],
            }), encoding="utf-8")
            omni_p = td_p / "omni.json"
            omni_p.write_text(json.dumps({
                "schema": mac_bench.VERSION,
                "panel": "omniscience-all",
                "judge": {"model": "matcher", "revision": "r1"},
                "rows": [
                    {"status": "pass"},
                    {"status": "wrong"},
                    {"status": "abstain"},
                    {"status": "abstain"},
                ],
            }), encoding="utf-8")
            norm = aa_harness.normalize_results([harbor_p, omni_p])
            self.assertIsNone(norm["official_aa_v51_index"])
            self.assertEqual(norm["results"][0]["pass_at_1_pct"], 75.0)
            self.assertEqual(norm["results"][1]["accuracy_pct"], 25.0)
            self.assertEqual(norm["results"][1]["hallucination_pct"], 33.33)
            self.assertEqual(norm["results"][1]["non_hallucination_pct"], 66.67)


if __name__ == "__main__":
    unittest.main()
