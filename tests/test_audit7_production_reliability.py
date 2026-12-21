#!/usr/bin/env python3
"""Regression tests for Audit 7 production scorecard reliability fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_concurrency  # noqa: E402
import c1_five_workloads  # noqa: E402
import iq_standard  # noqa: E402
import standard_bench  # noqa: E402
import tool_audit  # noqa: E402


class TestIqStandardProductionDefaults(unittest.TestCase):
    def test_zero_docker_default_effort_map_apps_temp_and_only_exit(self) -> None:
        src = (BENCH_DIR / "iq_standard.py").read_text(encoding="utf-8")
        self.assertIn('default="local"', src)
        self.assertIn('choices=("local", "docker")', src)
        self.assertIn('effort_map = {"off": "none"}', src)
        self.assertIn('apps_sliced.config = apps_cfg.model_copy(update={"temperature": None})', src)
        self.assertIn('suite_status = "partial_complete"', src)
        self.assertIn('if suite_status not in ("complete", "partial_complete"):', src)
        self.assertIn('"canary" in low', src)
        self.assertIn('"aime_2025" in low', src)
        self.assertIn('"mmlu-pro" in low', src)
        self.assertIn('"/bbeh" in low', src)
        self.assertIn('"/livebench" in low', src)
        # No hard exit-2 gate blocking --sandbox local
        self.assertNotIn("ERROR: --sandbox local executes untrusted", src)


class TestBenchConcurrencyStreamState(unittest.TestCase):
    def test_cumulative_usage_survives_empty_final_finish_chunk(self) -> None:
        st = bench_concurrency.StreamState(256)
        st.accept({
            "id": "c1", "model": "m",
            "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
            "usage": {"completion_tokens": 5},
        })
        st.accept({
            "id": "c1", "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        })
        self.assertEqual(st.finish, "stop")
        self.assertEqual(st.usage.get("completion_tokens"), 5)

    def test_eos_usage_bump_still_allowed_and_mutation_after_finish_usage_rejected(self) -> None:
        st = bench_concurrency.StreamState(100)
        st.accept({"choices": [{"delta": {"content": "hi"}}], "usage": {"completion_tokens": 1}})
        st.accept({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        st.accept({"choices": [], "usage": {"completion_tokens": 2}})
        self.assertEqual(st.usage["completion_tokens"], 2)
        with self.assertRaises(ValueError):
            st.accept({"choices": [], "usage": {"completion_tokens": 3}})

    def test_no_reasoning_effort_omits_field(self) -> None:
        seen_bodies = []

        class Capture(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                seen_bodies.append(json.loads(self.rfile.read(n).decode("utf-8")))
                body = (
                    b'data: {"id":"1","model":"m","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}],"usage":{"completion_tokens":2}}\n\n'
                    b'data: {"id":"1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                    b'data: [DONE]\n\n'
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), Capture)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            r = bench_concurrency.one_stream(
                f"http://127.0.0.1:{srv.server_address[1]}", "m", 0,
                max_tok=64, thinking="off", no_template_kwargs=True, no_reasoning_effort=True,
            )
            self.assertTrue(r["ok"])
            self.assertEqual(r["toks"], 2)
            self.assertNotIn("reasoning_effort", seen_bodies[0])
            self.assertNotIn("chat_template_kwargs", seen_bodies[0])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_error_samples_surfaced_in_source(self) -> None:
        src = (BENCH_DIR / "bench_concurrency.py").read_text(encoding="utf-8")
        self.assertIn('row["error_samples"] = err_samples', src)
        self.assertIn("RLIMIT_NOFILE", src)


class TestToolAuditReliability(unittest.TestCase):
    def test_c1_empty_city_18c_reasoning_echo_and_null_guards(self) -> None:
        # C1 allows schema-valid empty city on "Say hello."
        c1_resp = (200, {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
            {"id": "c1", "function": {"name": "get_weather", "arguments": '{"city":""}'}}
        ]}}]}, 0.1)
        c2_resp = (200, {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
            {"id": "c2", "function": {"name": "get_time", "arguments": '{"city":"Tokyo"}'}}
        ]}}]}, 0.1)
        c3_resp = (200, {"choices": [{"finish_reason": "stop", "message": {
            "content": '{"city":"Tokyo","population_millions":14,"is_capital":true}'
        }}]}, 0.1)
        with mock.patch.object(tool_audit, "http_json", side_effect=[c1_resp, c2_resp, c3_resp]):
            res_c = tool_audit.test_c_forced_and_schema("http://127.0.0.1:0", "m")
        self.assertTrue(res_c["required"]["pass"])
        self.assertTrue(res_c["pass"])

        # E_anthropic accepts "18C", handles text:null, and uses raised max_tokens
        seen_max = []

        def fake_anth(url, payload, headers=None, timeout=180):
            seen_max.append(payload.get("max_tokens"))
            if len(seen_max) == 1:
                return 200, {"stop_reason": "tool_use", "content": [
                    {"type": "text", "text": None},
                    {"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "Tokyo"}},
                ]}, 0.1
            return 200, {"stop_reason": "end_turn", "content": [
                {"type": "text", "text": None},
                {"type": "text", "text": "The weather in Tokyo is 18C and clear."},
            ]}, 0.1

        with mock.patch.object(tool_audit, "http_json", side_effect=fake_anth):
            res_e = tool_audit.test_e_anthropic("http://127.0.0.1:0", "m", max_tokens=1024)
        self.assertTrue(res_e["pass"])
        self.assertEqual(seen_max, [1024, 1024])

        # Reject 180 / 118
        with mock.patch.object(tool_audit, "http_json", side_effect=[
            (200, {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "Tokyo"}}]}, 0.1),
            (200, {"stop_reason": "end_turn", "content": [{"type": "text", "text": "It is 180C."}]}, 0.1),
        ]):
            self.assertFalse(tool_audit.test_e_anthropic("http://127.0.0.1:0", "m")["pass"])

        # Multi-turn preserves `reasoning` field and bumps max_tokens when enable_thinking=True
        mt_payloads = []

        def fake_mt(url, payload, headers=None, timeout=180):
            mt_payloads.append(payload)
            idx = len(mt_payloads)
            if idx == 1:
                return 200, {"choices": [{"finish_reason": "tool_calls", "message": {
                    "reasoning": "step1 thought",
                    "tool_calls": [{"id": "1", "function": {"name": "lookup_user", "arguments": '{"username":"alice"}'}}],
                }}]}, 0.1
            if idx == 2:
                return 200, {"choices": [{"finish_reason": "tool_calls", "message": {
                    "tool_calls": [{"id": "2", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-9042"}'}}],
                }}]}, 0.1
            if idx == 3:
                return 200, {"choices": [{"finish_reason": "tool_calls", "message": {
                    "tool_calls": [{"id": "3", "function": {"name": "issue_refund", "arguments": '{"order_id":"ORD-9042","amount_usd":149.50}'}}],
                }}]}, 0.1
            return 200, {"choices": [{"finish_reason": "stop", "message": {"content": "Confirmed REF-778899"}}]}, 0.1

        with mock.patch.object(tool_audit, "http_json", side_effect=fake_mt):
            res_a = tool_audit.test_a_multiturn("http://127.0.0.1:0", "m", {"chat_template_kwargs": {"enable_thinking": True}})
        self.assertTrue(res_a["pass"])
        self.assertEqual(mt_payloads[0]["max_tokens"], 2048)
        self.assertEqual(mt_payloads[1]["messages"][2].get("reasoning"), "step1 thought")

        # test_d_streaming survives non-dict SSE chunk cleanly
        with mock.patch.object(tool_audit, "http_sse", return_value=(200, [None, "bad"], 0.1)):
            res_d = tool_audit.test_d_streaming("http://127.0.0.1:0", "m")
        self.assertFalse(res_d["pass"])
        self.assertTrue(res_d["parse_errors"])


class TestStandardBenchAndC1Reliability(unittest.TestCase):
    def test_stream_chat_data_null_non_sse_error_and_no_template_kwargs(self) -> None:
        seen_body = {}

        class WeirdServer(BaseHTTPRequestHandler):
            mode = "data_null"
            def log_message(self, fmt, *args):
                return
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                seen_body.clear()
                seen_body.update(json.loads(self.rfile.read(n).decode("utf-8")))
                self.send_response(200)
                if self.mode == "data_null":
                    body = (
                        b"data: null\n\n"
                        b'data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    self.send_header("Content-Type", "text/event-stream")
                else:
                    body = b'{"error":"bad request"}'
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), WeirdServer)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            r_ok = standard_bench.stream_chat(url, "m", [{"role": "user", "content": "hi"}], 64, send_template_kwargs=False)
            self.assertTrue(r_ok["ok"])
            self.assertNotIn("chat_template_kwargs", seen_body)

            WeirdServer.mode = "json_err"
            r_err = standard_bench.stream_chat(url, "m", [{"role": "user", "content": "hi"}], 64)
            self.assertFalse(r_err["ok"])
            self.assertIn("bad request", r_err["error"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_linux_swap_none_when_unavailable_and_docker_fallback_to_local(self) -> None:
        with mock.patch.object(standard_bench.sys, "platform", "win32"):
            self.assertIsNone(standard_bench.probe_swap_mb())
        agg = standard_bench.aggregate_memory({"s": {"peak_gpu_in_use_gib": None, "swap_delta_mb": None}})
        self.assertIsNone(agg["max_swap_delta_mb"])

        # Linux auto falls back to local python -I when docker says permission denied
        def fake_run(cmd, **kwargs):
            if cmd[0] == "docker":
                return subprocess.CompletedProcess(cmd, 125, b"", b"permission denied while trying to connect to the Docker daemon socket")
            return subprocess.CompletedProcess(cmd, 0, f"__OPENLLMS_PASS_{cmd[-1]}__\n".encode(), b"")

        with (
            mock.patch.object(standard_bench.sys, "platform", "linux"),
            mock.patch.object(standard_bench.shutil, "which", return_value="/usr/bin/docker"),
            mock.patch.object(standard_bench.subprocess, "run", side_effect=fake_run),
        ):
            ok, msg = standard_bench.eval_python_sandbox("```python\nx = 1\n```", "assert x == 1", sandbox_mode="auto")
            self.assertTrue(ok, msg)
            ok_strict, msg_strict = standard_bench.eval_python_sandbox("```python\nx = 1\n```", "assert x == 1", sandbox_mode="docker")
            self.assertFalse(ok_strict)
            self.assertIn("sandbox_unavailable", msg_strict)

    def test_c1_five_workloads_flags_and_kl_inf_guard(self) -> None:
        c1_src = (BENCH_DIR / "c1_five_workloads.py").read_text(encoding="utf-8")
        self.assertIn("--no-template-kwargs", c1_src)
        self.assertIn("--max-effort", c1_src)
        self.assertIn("all_ok = total_ok == total_planned and total_planned > 0 and total_leaks == 0 and strict_valid_ok", c1_src)
        self.assertIn("return 0 if all_ok else 1", c1_src)

        # run_ppl_kl ignores -inf logprobs
        fake_r = {"ok": True, "logprobs": [{"logprob": float("-inf")}, {"logprob": -0.5}], "content_text": "ab"}
        args = types.SimpleNamespace(url="http://127.0.0.1:0", model="m", timeout=5, save_logprobs="", baseline_logprobs="", label="l")
        with mock.patch.object(standard_bench, "stream_chat", return_value=fake_r):
            pk = standard_bench.run_ppl_kl(args, {"temperature": 0.0})
        self.assertEqual(pk["self_mean_nll"], 0.5)
        json.dumps(pk, allow_nan=False)

    def test_long_output_thinking_short_content_with_long_reasoning_passes(self) -> None:
        c_txt = " ".join(f"word_{i}" for i in range(54))  # 54 unique words (< 100)
        r_txt = " ".join(f"thought_{i}" for i in range(400))  # 400 words
        c_deg = standard_bench.check_degeneration(c_txt)
        r_deg = standard_bench.check_degeneration(r_txt, allow_short=True)
        self.assertEqual(c_deg.get("reason"), "too_short")
        self.assertGreaterEqual(c_deg["words"] + r_deg["words"], 100)
        c_deg_re = standard_bench.check_degeneration(c_txt, allow_short=True)
        self.assertFalse(c_deg_re["degenerate"])
        self.assertFalse(r_deg["degenerate"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
