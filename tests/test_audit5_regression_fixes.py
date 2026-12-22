#!/usr/bin/env python3
"""Regression tests for Audit 5 fixes across openllms-bench."""

from __future__ import annotations

import base64
import http.client
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
CARDS_DIR = REPO_ROOT / "cards"
THERMAL_DIR = REPO_ROOT / "thermal" / "macos_apple_silicon"
for _p in (str(BENCH_DIR), str(CARDS_DIR), str(THERMAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aa_harness  # noqa: E402
import bench_concurrency  # noqa: E402
import c1_five_workloads  # noqa: E402
import context_compaction as cc  # noqa: E402
import iq_standard  # noqa: E402
import mac_bench  # noqa: E402
import mac_enterprise  # noqa: E402
import mac_grading  # noqa: E402
import mac_load  # noqa: E402
import mac_report  # noqa: E402
import mac_terminal  # noqa: E402
import quant_gallery  # noqa: E402
import quant_panels  # noqa: E402
import render_retina_card as rrc  # noqa: E402
import report as thermal_report  # noqa: E402
import standard_bench  # noqa: E402
import tool_audit  # noqa: E402
import vulcan_proxy  # noqa: E402


class TestStep1SvgQuantMacAndAgents(unittest.TestCase):
    def test_svg_leading_whitespace_xml_decl_accepted_everywhere(self) -> None:
        svg_ws = (
            '\n<?xml version="1.0" encoding="UTF-8"?>\n'
            '<svg xmlns="http://www.w3.org/2000/svg"><circle r="5"/></svg>\n'
        )
        g_status = quant_panels.grade({"area": "svg", "target": ""}, svg_ws)
        self.assertEqual(g_status, "review")
        self.assertEqual(quant_panels.svg_status(svg_ws), "review")
        self.assertEqual(quant_panels.svg_status(None), "invalid_svg")
        row = {"id": "svg/1", "finish": "stop", "answer": svg_ws, "status": g_status, "output": 10, "seconds": 1.0}
        mac_bench.verify_grade("svg", row, False)

        html_out = mac_report.drawings([{"panel": "svg", "rows": [row]}], ["pack"])
        expected_b64 = base64.b64encode(svg_ws.strip().encode()).decode()
        self.assertIn(expected_b64, html_out)

        fig_out = quant_gallery.figure({"pack": "p"}, row, "A", "Reference")
        self.assertIn(expected_b64, fig_out)

    def test_css_crlf_and_cr_hex_escapes_blocked(self) -> None:
        for payload in (
            '<svg xmlns="http://www.w3.org/2000/svg"><style>@\\69&#13;\nmport "http://evil";</style><circle r="5"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><circle r="5" style="background: \\75&#13;&#10;rl(http://evil)"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><style>@im\\\rport "http://evil";</style><circle r="5"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><style>@im\\\fport "http://evil";</style><circle r="5"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><style title="/*">@\\69mport "https://evil.example/x.css";</style><circle r="5"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><circle r="5" id="/*" style="background: \\75rl(https://evil.example/x.png)"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><circle r="5" a="/*" style="background: \\75rl(https://evil.example/x.png)" b="*/"/></svg>',
            '<svg xmlns="http://www.w3.org/2000/svg"><style>.a{content:"/*"} .b{background:\\75rl(https://evil.example/x.png)}</style><circle r="5"/></svg>',
        ):
            self.assertEqual(quant_panels.svg_status(payload), "invalid_svg", payload)
        # Benign unclosed comment with no forbidden directive does not fail XML parsing
        self.assertEqual(
            quant_panels.svg_status('<svg xmlns="http://www.w3.org/2000/svg"><style>/* harmless</style><circle r="5"/></svg>'),
            "review",
        )

    def test_verify_grade_and_verify_controls_type_guards(self) -> None:
        with self.assertRaises(ValueError):
            mac_bench.verify_grade("screen", {"id": "x", "finish": "stop", "answer": None, "status": "empty"}, False)
        with self.assertRaises(ValueError):
            mac_bench.verify_grade("screen", {"id": "x", "finish": "stop", "answer": 123, "status": "wrong"}, False)

        for bad_controls in (None, ["A", "B", "C", "D"], "bad"):
            run = {
                "panel": "omniscience",
                "model": "cand",
                "judge": {"model": "j", "revision": "r", "prompt": "p", "controls": "c"},
                "judge_controls": bad_controls,
                "rows": [],
            }
            with self.assertRaises(ValueError):
                mac_bench.verify_controls(run)

    def test_extract_code_preceding_tagged_non_python_block(self) -> None:
        ans = "Trace:\n```text\n1 2\n```\nSolution:\n```\nprint(3)\n```"
        self.assertEqual(mac_grading._extract_code(ans), "print(3)")
        ans_py = "Trace:\n```text\n1 2\n```\n```py\nprint(1)\n```\n```\nprint(2)\n```"
        self.assertEqual(mac_grading._extract_code(ans_py), "print(1)")
        self.assertEqual(mac_grading._extract_code("no fence"), "no fence")
        # Inline backticks or echoed ```python phrase in prose must not consume the real fence
        self.assertEqual(
            mac_grading._extract_code("Note: do not output ``` in stdout.\n```python\nprint(42)\n```"),
            "print(42)",
        )
        self.assertEqual(
            mac_grading._extract_code("Here is the ```python code block:\n\n```python\nprint(99)\n```\n"),
            "print(99)",
        )
        self.assertEqual(
            mac_grading._extract_code("````python\nx = '```'\nprint(x)\n````"),
            "x = '```'\nprint(x)",
        )

    def test_mac_terminal_shell_wrapper_in_bash(self) -> None:
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        bash = str(git_bash) if git_bash.exists() else shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        r1 = subprocess.run(
            [bash, "-c", mac_terminal.SHELL_WRAPPER, "_", "5", "echo hello; exit 42"],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(r1.returncode, 42)
        self.assertEqual(r1.stdout, "hello\n")

        py_posix = sys.executable.replace("\\", "/")
        r2 = subprocess.run(
            [bash, "-c", mac_terminal.SHELL_WRAPPER, "_", "5",
             f'"{py_posix}" -c "import sys; sys.stdout.write(\'X\'*20000); sys.exit(7)"'],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(r2.returncode, 7)
        self.assertTrue(r2.stdout.startswith("X" * 16000))
        self.assertIn("[output truncated: 20000 bytes total]", r2.stdout)

        r3 = subprocess.run(
            [bash, "-c", mac_terminal.SHELL_WRAPPER, "_", "1", "sleep 5"],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(r3.returncode, 124)

        # Background child must not hang temp-file capture waiting on inherited pipe FD
        t0 = time.perf_counter()
        r_bg = subprocess.run(
            [bash, "-c", mac_terminal.SHELL_WRAPPER, "_", "5", "sleep 5 & echo started"],
            capture_output=True, text=True, timeout=5,
        )
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertEqual(r_bg.returncode, 0)
        self.assertEqual(r_bg.stdout, "started\n")

        t0 = time.perf_counter()
        r_bg2 = subprocess.run(
            [bash, "-c", mac_terminal.SHELL_WRAPPER, "_", "5",
             f'sleep 5 & "{py_posix}" -c "import sys; sys.stdout.write(\'Y\'*20000)"'],
            capture_output=True, text=True, timeout=5,
        )
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertEqual(r_bg2.returncode, 0)
        self.assertIn("[output truncated: 20000 bytes total]", r_bg2.stdout)

    def test_mac_terminal_verifier_failures_and_nop_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            task_dir = cache / "tasks" / "demo"
            task_dir.mkdir(parents=True)
            (task_dir / "task.toml").write_text(
                'artifacts = ["/out.txt"]\n[verifier]\ntimeout_sec = 5\n', encoding="utf-8"
            )
            item = {"id": "demo", "path": "tasks/demo", "command_s": 5}
            args = types.SimpleNamespace(cache=cache, timeout=10, max_tokens=128)

            def fake_isolated(img, cfg, verifier=False):
                ctx = mock.MagicMock()
                ctx.__enter__.return_value = "verifier-c" if verifier else "work-c"
                ctx.__exit__.return_value = False
                return ctx

            # 1) nop control must raise when test.sh fails or crashes
            with (
                mock.patch.object(mac_terminal, "isolated", side_effect=fake_isolated),
                mock.patch.object(mac_terminal, "docker", side_effect=["", "0"]),
                mock.patch.object(mac_terminal, "transfer", return_value=True),
                mock.patch.object(
                    mac_terminal.subprocess, "run",
                    return_value=subprocess.CompletedProcess(["docker"], 2, b"", b"boom"),
                ),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    mac_terminal.trial(item, args, mock.MagicMock(), {}, "nop", ["env", "tests"])

            # 2) model run marks non-timeout verifier crash as status="error"
            with (
                mock.patch.object(mac_terminal, "isolated", side_effect=fake_isolated),
                mock.patch.object(mac_terminal, "docker", side_effect=["", "not-a-float"]),
                mock.patch.object(mac_terminal, "transfer", return_value=True),
                mock.patch.object(mac_terminal, "agent", return_value={"id": "demo", "status": "finished", "seconds": 0.2}),
                mock.patch.object(
                    mac_terminal.subprocess, "run",
                    return_value=subprocess.CompletedProcess(["docker"], 0, b"", b""),
                ),
            ):
                row = mac_terminal.trial(item, args, mock.MagicMock(), {}, "model", ["env", "tests"])
            self.assertEqual(row["status"], "error")
            self.assertEqual(row["reward"], 0.0)
            self.assertEqual(row["verifier_error"], "ValueError")

            # 3) model run scores verifier TimeoutExpired as wrong (reward 0.0)
            with (
                mock.patch.object(mac_terminal, "isolated", side_effect=fake_isolated),
                mock.patch.object(mac_terminal, "docker", return_value=""),
                mock.patch.object(mac_terminal, "transfer", return_value=True),
                mock.patch.object(mac_terminal, "agent", return_value={"id": "demo", "status": "finished", "seconds": 0.2}),
                mock.patch.object(
                    mac_terminal.subprocess, "run",
                    side_effect=subprocess.TimeoutExpired(["docker"], 5),
                ),
            ):
                row = mac_terminal.trial(item, args, mock.MagicMock(), {}, "model", ["env", "tests"])
            self.assertEqual(row["status"], "wrong")
            self.assertEqual(row["reward"], 0.0)
            self.assertEqual(row["verifier_error"], "TimeoutExpired")

            # 4) run() rejects nop row carrying verifier_error
            bad_row = {"id": "demo", "status": "error", "reward": 0.0, "seconds": 0.1, "verifier_error": "CalledProcessError"}
            with (
                mock.patch.object(mac_terminal, "check_docker_daemon", return_value=(True, "29.5.3")),
                mock.patch.object(mac_terminal, "build", return_value="img"),
                mock.patch.object(mac_terminal, "trial", return_value=bad_row),
            ):
                with self.assertRaises(ValueError):
                    mac_terminal.run([item], args, {}, "controls")

            # 5) cat reward.txt TimeoutExpired and test.sh OSError mark status="error" on model and raise on nop
            with (
                mock.patch.object(mac_terminal, "isolated", side_effect=fake_isolated),
                mock.patch.object(mac_terminal, "docker", side_effect=["", subprocess.TimeoutExpired(["docker"], 300)]),
                mock.patch.object(mac_terminal, "transfer", return_value=True),
                mock.patch.object(mac_terminal, "agent", return_value={"id": "demo", "status": "finished", "seconds": 0.2}),
                mock.patch.object(
                    mac_terminal.subprocess, "run",
                    return_value=subprocess.CompletedProcess(["docker"], 0, b"", b""),
                ),
            ):
                row_cat_to = mac_terminal.trial(item, args, mock.MagicMock(), {}, "model", ["env", "tests"])
            self.assertEqual(row_cat_to["status"], "error")
            self.assertEqual(row_cat_to["verifier_error"], "TimeoutExpired")

            with (
                mock.patch.object(mac_terminal, "isolated", side_effect=fake_isolated),
                mock.patch.object(mac_terminal, "docker", return_value=""),
                mock.patch.object(mac_terminal, "transfer", return_value=True),
                mock.patch.object(mac_terminal, "agent", return_value={"id": "demo", "status": "finished", "seconds": 0.2}),
                mock.patch.object(mac_terminal.subprocess, "run", side_effect=OSError("docker missing")),
            ):
                row_os = mac_terminal.trial(item, args, mock.MagicMock(), {}, "model", ["env", "tests"])
            self.assertEqual(row_os["status"], "error")
            self.assertEqual(row_os["verifier_error"], "OSError")

            with (
                mock.patch.object(mac_terminal, "isolated", side_effect=fake_isolated),
                mock.patch.object(mac_terminal, "docker", return_value=""),
                mock.patch.object(mac_terminal, "transfer", return_value=True),
                mock.patch.object(mac_terminal.subprocess, "run", side_effect=OSError("docker missing")),
            ):
                with self.assertRaises(OSError):
                    mac_terminal.trial(item, args, mock.MagicMock(), {}, "nop", ["env", "tests"])

    def test_mac_enterprise_malformed_choices_and_message(self) -> None:
        args = types.SimpleNamespace(timeout=10, model="stub", url="http://127.0.0.1:0/v1")
        for body in (
            {"choices": None},
            {"choices": []},
            {"choices": [{"index": 0, "finish_reason": "stop", "message": None}]},
            {"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]},
        ):
            def _handler(request, _body=body):
                return httpx.Response(200, json=_body)

            transport = httpx.MockTransport(_handler)
            with httpx.Client(transport=transport, base_url="http://127.0.0.1:0/v1") as client:
                row = mac_enterprise.agent(
                    {"id": "ent/1", "system": "sys", "prompt": "hi"},
                    client, args, {"model": "stub"}, [],
                    lambda name, arguments, remaining: {},
                )
            self.assertEqual(row["status"], "error")
            self.assertEqual(row["error"], "MalformedBody")

    def test_half_open_concurrency_sweep_mac_load_and_bench_concurrency(self) -> None:
        rows = [
            {"id": f"r{i}", "status": "review", "output": 100, "seconds": 1.0, "ttft_s": 0.1,
             "offset_s": 0.0 if i < 4 else 1.0}
            for i in range(8)
        ]
        m = mac_load.metrics({"wall_s": 2.0, "config": {"concurrency": 8}, "rows": rows[:4], "background": rows[4:]})
        self.assertEqual(m["peak_client_requests"], 4)
        self.assertFalse(m["slo_pass"])

        events = [(0.0, 1)] * 4 + [(1.0, -1)] * 4 + [(1.0, 1)] * 4 + [(2.0, -1)] * 4
        active = peak = 0
        for _, change in sorted(events, key=lambda x: (x[0], x[1])):
            active += change
            peak = max(peak, active)
        self.assertEqual(peak, 4)
        # Ensure bench_concurrency source uses half-open sort key `(x[0], x[1])`
        src = (BENCH_DIR / "bench_concurrency.py").read_text(encoding="utf-8")
        self.assertIn("sorted(events, key=lambda x: (x[0], x[1]))", src)


class TestStep2CompactionAndProxy(unittest.TestCase):
    def test_md_table_sep_redos_is_linear(self) -> None:
        t0 = time.perf_counter()
        self.assertIsNone(cc._MD_TABLE_SEP_RE.fullmatch("-" * 60 + " Section 1"))
        self.assertIsNone(cc._MD_TABLE_SEP_RE.fullmatch("---" + " " * 40000 + "abcdefghijklmnopqrstuvwxyz"))
        self.assertIsNone(cc._MD_TABLE_SEP_RE.fullmatch(" " * 1000 + "---" + " " * 1000 + "x"))
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.05)
        self.assertIsNotNone(cc._MD_TABLE_SEP_RE.fullmatch("| --- | :---: | ---: |"))
        self.assertIsNotNone(cc._MD_TABLE_SEP_RE.fullmatch("------------------------"))

    def test_from_override_handles_inf_and_noid_verify_offsets(self) -> None:
        base = cc.CompactionConfig(trigger_tokens=12_345)
        self.assertEqual(cc.CompactionConfig.from_override({"trigger_tokens": float("inf")}, base=base).trigger_tokens, 12_345)

        for label, msgs in (
            ("edit_then_noid_fail", [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "edit_file", "arguments": "{}"}},
                    {"function": {"name": "run_tests", "arguments": '{"cmd":"pytest"}'}},
                ]},
                {"role": "tool", "content": "wrote file"},
                {"role": "tool", "content": "exit_code: 1"},
            ]),
            ("noid_pass_then_noid_fail", [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "run_tests", "arguments": '{"cmd":"ruff"}'}},
                    {"function": {"name": "run_tests", "arguments": '{"cmd":"pytest"}'}},
                ]},
                {"role": "tool", "content": "exit_code: 0"},
                {"role": "tool", "content": "exit_code: 1"},
            ]),
            ("id_pass_then_noid_fail", [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "v1", "function": {"name": "run_tests", "arguments": '{"cmd":"ruff"}'}},
                    {"function": {"name": "run_tests", "arguments": '{"cmd":"pytest"}'}},
                ]},
                {"role": "tool", "tool_call_id": "v1", "content": "exit_code: 0"},
                {"role": "tool", "content": "exit_code: 1"},
            ]),
        ):
            res = cc.assess_pre_exit_verification(msgs, min_tool_turns=1)
            self.assertTrue(res["unresolved_failure"], label)
            self.assertTrue(res["should_nudge"], label)

    def test_parallel_verification_preserves_failure(self) -> None:
        msgs = [
            {"role": "user", "content": "Fix bug"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "v1", "type": "function", "function": {"name": "run_tests", "arguments": '{"cmd":"pytest"}'}},
                {"id": "v2", "type": "function", "function": {"name": "run_tests", "arguments": '{"cmd":"ruff check"}'}},
            ]},
            {"role": "tool", "tool_call_id": "v1", "content": "FAILED 3 tests\nexit_code: 1"},
            {"role": "tool", "tool_call_id": "v2", "content": "All checks passed\nexit_code: 0"},
        ]
        res = cc.assess_pre_exit_verification(msgs, min_tool_turns=1)
        self.assertTrue(res["unresolved_failure"])
        self.assertTrue(res["should_nudge"])

    def test_rewind_clamp_resets_has_prev_epoch(self) -> None:
        tracker = cc.CompactionTracker()
        cfg = cc.CompactionConfig(
            trigger_tokens=50, trigger_tool_msgs=2, keep_recent_turns=1,
            keep_recent_reasoning_turns=1, epoch_stride=12,
        )
        big_tool = "x" * 2000
        run1 = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "r", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": big_tool},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "r", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t2", "content": big_tool},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t3", "type": "function", "function": {"name": "r", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t3", "content": big_tool},
        ]
        r1 = tracker.compact(run1, cfg)
        self.assertTrue(r1.compacted)
        # Rewind to [sys, user] -> watermark must reset to 0 so Run 2 compacts immediately
        r_rewind = tracker.compact(run1[:2], cfg)
        self.assertEqual(r_rewind.watermark_idx, 0)
        r2 = tracker.compact(run1, cfg)
        self.assertTrue(r2.compacted)
        self.assertTrue(r2.epoch_advanced)

    def test_is_compaction_requested_and_fingerprint_and_from_override(self) -> None:
        self.assertFalse(cc.is_compaction_requested({"compact_context": {"enabled": "false"}})[0])
        self.assertTrue(cc.is_compaction_requested({"compact_context": {"enabled": "true"}})[0])
        self.assertFalse(cc.is_compaction_requested({"compact_context": {"enabled": 0}})[0])

        f_a = cc.conversation_fingerprint([
            {"role": "system", "content": "s1"},
            {"role": "system", "content": "s2"},
            {"role": "developer", "content": "d1"},
            {"role": "user", "content": "A"},
        ])
        f_b = cc.conversation_fingerprint([
            {"role": "system", "content": "s1"},
            {"role": "system", "content": "s2"},
            {"role": "developer", "content": "d1"},
            {"role": "user", "content": "B"},
        ])
        self.assertNotEqual(f_a, f_b)
        f_asst1 = cc.conversation_fingerprint([{"role": "system", "content": "s1"}, {"role": "assistant", "content": "a"}])
        f_asst2 = cc.conversation_fingerprint([
            {"role": "system", "content": "s1"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "u"},
        ])
        self.assertEqual(f_asst1, f_asst2)

        base = cc.CompactionConfig(trigger_tokens=12_345)
        merged = cc.CompactionConfig.from_override({"trigger_tokens": True}, base=base)
        self.assertEqual(merged.trigger_tokens, 12_345)

    def test_vulcan_proxy_close_header_413_and_malformed_sse_survival(self) -> None:
        class Upstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, fmt, *args):
                return
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(n)
                chunks = [
                    b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":"NOT_A_DICT"}]}}]}\n\n',
                    b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
                    b'data: [DONE]\n\n',
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        up = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        up_t = threading.Thread(target=up.serve_forever, daemon=True)
        up_t.start()
        handler = vulcan_proxy.make_handler(
            f"http://127.0.0.1:{up.server_address[1]}",
            vulcan_proxy.ReasoningCache(),
            default_compact_cfg=cc.CompactionConfig(trigger_tokens=50_000),
        )
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        px_t = threading.Thread(target=proxy.serve_forever, daemon=True)
        px_t.start()
        try:
            # 1) 404 / 413 emit Connection: close header
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=5)
            conn.request("POST", "/bad", body=b"{}", headers={"Content-Length": "2"})
            r404 = conn.getresponse()
            _ = r404.read()
            self.assertEqual(r404.status, 404)
            self.assertEqual((r404.getheader("Connection") or "").lower(), "close")
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=5)
            conn.request(
                "POST", "/v1/chat/completions", body=b"",
                headers={"Content-Length": "999999999999999999999999"},
            )
            r413 = conn.getresponse()
            _ = r413.read()
            self.assertEqual(r413.status, 413)
            self.assertEqual((r413.getheader("Connection") or "").lower(), "close")
            conn.close()

            # 2) Malformed SSE delta survives to clean terminating chunk
            #    and valid JSON 1e500 (inf) in compact_context does not crash proxy with OverflowError
            body = json.dumps({
                "model": "m", "stream": True,
                "compact_context": {"enabled": False, "trigger_tokens": 1e500},
                "messages": [{"role": "user", "content": "hi"}],
            }).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=5)
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("[DONE]", raw)
            conn.close()
        finally:
            proxy.shutdown()
            proxy.server_close()
            up.shutdown()
            up.server_close()


class TestStep3SpeedToolC1IqAaThermalCards(unittest.TestCase):
    def test_standard_bench_short_reasoning_mmlu_and_docker_cleanup(self) -> None:
        r_short = standard_bench.check_degeneration("Plan: build AVL tree with insert and search.", allow_short=True)
        self.assertFalse(r_short["degenerate"])
        self.assertEqual(r_short["reason"], "ok")
        self.assertTrue(standard_bench.check_degeneration("Too short.")["degenerate"])

        for txt in ("Answer: B (42)", "Answer: B - Paris", "Answer: B—Paris", "Answer: B, which is 42", "Answer: B: Paris", "**Answer:** B"):
            self.assertEqual(standard_bench.mmlu_grade({"answer": "B"}, txt)[0], True, txt)
        for bad in ("Answer: A cat jumped", "Answer: Apple", "Answer: A/B", "Answer: A-B", "Answer: A-bomb was tested."):
            self.assertEqual(standard_bench.mmlu_grade({"answer": "A"}, bad)[0], False, bad)
        for bad_e in ("Answer: B-cell lymphoma is option E.", "Answer: C-section rate is option E."):
            self.assertEqual(standard_bench.mmlu_grade({"answer": "E"}, bad_e)[1], None, bad_e)

        # Inline backticks and 4-backtick outer fences in eval_python_sandbox
        self.assertEqual(
            standard_bench._parse_fenced_blocks("Here is the ```python code block:\n\n```python\nprint(1)\n```\n"),
            [("python", "print(1)")],
        )
        self.assertEqual(
            standard_bench._parse_fenced_blocks("````python\nx = '```'\nprint(x)\n````"),
            [("python", "x = '```'\nprint(x)")],
        )
        # Empty content_text + short reasoning_text must fail long-output check
        c_txt = ""
        r_txt = "Let me think briefly about this."
        c_deg = standard_bench.check_degeneration(c_txt) if c_txt.strip() else None
        r_deg = standard_bench.check_degeneration(r_txt, allow_short=bool(c_txt.strip())) if r_txt.strip() else None
        self.assertTrue((c_deg or r_deg)["degenerate"])
        self.assertEqual((c_deg or r_deg)["reason"], "too_short")

        ans = "Trace:\n```text\n1 2\n```\nSolution:\n```\nprint(42)\n```"
        calls = []

        def fake_run(cmd, env=None, **kwargs):
            calls.append((cmd, env))
            if cmd[1] == "run":
                raise subprocess.TimeoutExpired(cmd, 20)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with (
            mock.patch.dict(os.environ, {"DOCKER_HOST": "unix:///tmp/test.sock", "XDG_RUNTIME_DIR": "/run/user/1000"}),
            mock.patch.object(standard_bench.sys, "platform", "linux"),
            mock.patch.object(standard_bench.shutil, "which", return_value="/usr/bin/docker"),
            mock.patch.object(standard_bench.subprocess, "run", side_effect=fake_run),
        ):
            ok, msg = standard_bench.eval_python_sandbox(ans, "assert True")
        self.assertFalse(ok)
        self.assertEqual(msg, "timeout")
        self.assertEqual(len(calls), 2)
        self.assertIn("--name", calls[0][0])
        cname = calls[0][0][calls[0][0].index("--name") + 1]
        self.assertEqual(calls[0][1].get("DOCKER_HOST"), "unix:///tmp/test.sock")
        self.assertEqual(calls[0][1].get("XDG_RUNTIME_DIR"), "/run/user/1000")
        self.assertEqual(calls[1][0][:4], ["docker", "rm", "-f", cname])

    def test_tool_audit_multiturn_parallel_and_streaming_leaks(self) -> None:
        # Parallel city substring acceptance
        par_resp = {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {"tool_calls": [
                    {"id": "1", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo, Japan"}'}},
                    {"id": "2", "function": {"name": "get_weather", "arguments": '{"city":"Paris, France"}'}},
                ]},
            }]
        }
        with mock.patch.object(tool_audit, "http_json", return_value=(200, par_resp, 0.1)):
            self.assertTrue(tool_audit.test_b_parallel("http://127.0.0.1:0", "m")["pass"])

        # Streaming reasoning leak detected
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "<tool_call>bad", "tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}
            ]}, "finish_reason": "tool_calls"}]},
        ]
        with mock.patch.object(tool_audit, "http_sse", return_value=(200, chunks, 0.1)):
            res_s = tool_audit.test_d_streaming("http://127.0.0.1:0", "m")
            self.assertFalse(res_s["pass"])
            self.assertTrue(res_s["leaks"])

        # Multi-turn rejects all 3 calls in parallel on turn 0
        mt_resp = [
            (200, {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"id": "1", "function": {"name": "lookup_user", "arguments": '{"username":"alice"}'}},
                {"id": "2", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-9042"}'}},
                {"id": "3", "function": {"name": "issue_refund", "arguments": '{"order_id":"ORD-9042","amount_usd":149.50}'}},
            ]}}]}, 0.1),
            (200, {"choices": [{"finish_reason": "stop", "message": {"content": "Confirmed REF-778899"}}]}, 0.1),
        ]
        with mock.patch.object(tool_audit, "http_json", side_effect=mt_resp):
            self.assertFalse(tool_audit.test_a_multiturn("http://127.0.0.1:0", "m")["pass"])

    def test_c1_five_workloads_non_sse_empty_and_http_exception(self) -> None:
        class FlakyServer(BaseHTTPRequestHandler):
            mode = "json_err"
            def log_message(self, fmt, *args):
                return
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(n)
                self.send_response(200)
                if self.mode == "json_err":
                    body = b'{"error":"overloaded"}'
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = b"data: [DONE]\n\n"
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), FlakyServer)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            r_err = c1_five_workloads.stream_request(url, {"model": "m", "messages": []})
            self.assertFalse(r_err["ok"])
            self.assertIn("overloaded", r_err["error"])

            FlakyServer.mode = "empty_sse"
            r_empty = c1_five_workloads.stream_request(url, {"model": "m", "messages": []})
            self.assertFalse(r_empty["ok"])
            self.assertEqual(r_empty["error"], "empty stream")
            self.assertIsNone(r_empty["ttft_ms"])
            self.assertIsNone(r_empty["decode_tps"])
        finally:
            srv.shutdown()
            srv.server_close()

        with mock.patch.object(
            c1_five_workloads.urllib.request, "urlopen",
            side_effect=http.client.IncompleteRead(b"part"),
        ):
            r_inc = c1_five_workloads.stream_request("http://127.0.0.1:0", {"model": "m", "messages": []})
        self.assertFalse(r_inc["ok"])
        self.assertIn("IncompleteRead", r_inc["error"])

    def test_iq_standard_score_fraction_and_source_invariants(self) -> None:
        self.assertIsNone(iq_standard._sample_score_fraction(types.SimpleNamespace(scores={"a": types.SimpleNamespace(value=None)})))
        self.assertIsNone(iq_standard._sample_score_fraction(types.SimpleNamespace(scores={"a": types.SimpleNamespace(value=float("nan"))})))
        self.assertIsNone(iq_standard._sample_score_fraction(types.SimpleNamespace(scores={"a": types.SimpleNamespace(value="UNKNOWN")})))
        self.assertEqual(iq_standard._sample_score_fraction(types.SimpleNamespace(scores={"a": types.SimpleNamespace(value="C")})), 1.0)
        self.assertEqual(iq_standard._sample_score_fraction(types.SimpleNamespace(scores={"a": types.SimpleNamespace(value="I")})), 0.0)
        self.assertEqual(iq_standard._sample_score_fraction(types.SimpleNamespace(scores={"a": types.SimpleNamespace(value="N")})), 0.0)
        self.assertEqual(iq_standard._sample_score_fraction(types.SimpleNamespace(scores={"a": types.SimpleNamespace(value="P")})), 0.5)

        src = (BENCH_DIR / "iq_standard.py").read_text(encoding="utf-8")
        self.assertIn('low.startswith("ifeval") or low.endswith("/ifeval")', src)
        self.assertIn('rush_tps_s = f"{rush_tps:.1f} comp tok/s" if rush_tps is not None else "n/a comp tok/s"', src)
        self.assertIn('tot_samples = sum(r["n_samples"] for r in benchmark_rows)', src)
        self.assertNotIn('stage_kwargs["sandbox"] = args.sandbox', src)
        self.assertNotIn('eval_kwargs["sandbox"] = spec["sandbox"]', src)

    def test_aa_harness_plan_repeats_harbor_and_mac_bench(self) -> None:
        p = aa_harness.build_plan(["all-open", "aa-briefcase-lite"], url="http://127.0.0.1:8000", model="m", out_dir="out")
        targets = [x["target"] for x in p["plans"]]
        self.assertEqual(len(targets), 7)
        self.assertIn("aa-briefcase-lite", targets)
        with self.assertRaises(ValueError):
            aa_harness.build_plan(["all-open", "totally-invalid"], url="http://127.0.0.1:8000", model="m", out_dir="out")

        omni_plan = aa_harness.build_target_plan(
            "aa-omniscience-public", url="http://127.0.0.1:8000", model="m", out_dir="out",
            repeats=3, judge_url="http://127.0.0.1:9000", judge_model="j",
        )
        self.assertIn("--repeat", omni_plan["commands"][0])
        self.assertIn("3", omni_plan["commands"][0])
        self.assertEqual(len(omni_plan["commands"]), 4)
        self.assertIn("run-3", omni_plan["commands"][3][3])

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_empty = d / "h_empty.json"
            p_empty.write_text(json.dumps({"stats": {"evals": {"tb": {"n_trials": 66, "n_errors": 0, "pass_at_k": {"2": 0.8}, "metrics": []}}}}))
            r_empty = aa_harness.normalize_results([p_empty])
            self.assertIsNone(r_empty["results"][0]["pass_at_1_pct"])
            self.assertIsNone(r_empty["pooled_by_benchmark"]["tb"]["pooled_pct"])

            p_rstats = d / "h_rstats.json"
            p_rstats.write_text(json.dumps({"stats": {"evals": {"tb": {"n_trials": 4, "n_errors": 0, "reward_stats": {"reward": {"1.0": ["a", "b", "c"], "0.0": ["d"]}}}}}}))
            r_rs = aa_harness.normalize_results([p_rstats])
            self.assertEqual(r_rs["results"][0]["pass_at_1_pct"], 75.0)

            p_err = d / "h_err.json"
            p_err.write_text(json.dumps({"stats": {"evals": {"tb": {"n_trials": 5, "n_errors": 5, "metrics": [{"mean": 1.0}]}}}}))
            r_err = aa_harness.normalize_results([p_err])
            self.assertIsNone(r_err["results"][0]["pass_at_1_pct"])
            self.assertIsNone(r_err["pooled_by_benchmark"]["tb"]["mean_run_pct"])

            p_omni_cut = d / "omni_cut.json"
            p_omni_cut.write_text(json.dumps({
                "schema": "openllms-mac/5", "panel": "omniscience-all", "judge": {"model": "j"},
                "rows": [{"status": "wrong"}] + [{"status": "cut"}] * 99,
            }))
            r_oc = aa_harness._normalize_mac_bench_result(p_omni_cut)
            self.assertEqual(r_oc["accuracy_pct"], 0.0)
            self.assertIsNone(r_oc["hallucination_pct"])
            self.assertIsNone(r_oc["non_hallucination_pct"])
            self.assertIsNone(r_oc["net_score_pct"])

            p_omni_null = d / "omni_null.json"
            p_omni_null.write_text(json.dumps({
                "schema": "openllms-mac/5", "panel": "omniscience", "judge": None,
                "rows": [{"status": "pass"}, {"status": "wrong"}],
            }))
            self.assertFalse(aa_harness._normalize_mac_bench_result(p_omni_null)["judged"])
            self.assertIsNone(aa_harness._normalize_mac_bench_result(p_omni_null)["accuracy_pct"])

            p_svg = d / "svg.json"
            p_svg.write_text(json.dumps({"schema": "openllms-mac/5", "panel": "svg", "rows": [{"status": "review"}]}))
            self.assertIsNone(aa_harness._normalize_mac_bench_result(p_svg)["pass_at_1_pct"])

            # Audit 6: errored trial in trial_results, passed=None preservation, reward_stats bounds/fractions, invalid non-omni
            p_tr_err = d / "h_tr_err.json"
            p_tr_err.write_text(json.dumps({
                "stats": {"evals": {"tb": {"n_trials": 2, "n_errors": 1}}},
                "trial_results": [
                    {"exception_info": {"type": "Timeout"}, "reward": 1.0},
                    {"reward": 0.0},
                ],
            }))
            r_te = aa_harness.normalize_results([p_tr_err])
            self.assertEqual(r_te["results"][0]["n_errors"], 1)
            self.assertEqual(r_te["results"][0]["passed"], 0)
            self.assertIsNone(r_te["results"][0]["pass_at_1_pct"])

            self.assertIsNone(r_empty["pooled_by_benchmark"]["tb"]["total_passed"])

            p_frac = d / "h_frac.json"
            p_frac.write_text(json.dumps({"stats": {"evals": {"tb": {"n_trials": 3, "n_errors": 0, "reward_stats": {"reward": {"0.5": ["a", "b", "c"]}}}}}}))
            r_fr = aa_harness.normalize_results([p_frac])
            self.assertIsNone(r_fr["results"][0]["passed"])
            self.assertEqual(r_fr["results"][0]["pass_at_1_pct"], 50.0)
            self.assertEqual(r_fr["pooled_by_benchmark"]["tb"]["mean_run_pct"], 50.0)
            self.assertEqual(r_fr["pooled_by_benchmark"]["tb"]["pooled_pct"], 50.0)

            p_oob = d / "h_oob.json"
            p_oob.write_text(json.dumps({"stats": {"evals": {"tb": {"n_trials": 2, "n_errors": 0, "reward_stats": {"reward": {"2.0": ["a", "b"]}}}}}}))
            r_oob = aa_harness.normalize_results([p_oob])
            self.assertIsNone(r_oob["results"][0]["pass_at_1_pct"])

            p_inv = d / "if_inv.json"
            p_inv.write_text(json.dumps({"schema": "openllms-mac/5", "panel": "ifbench-all", "rows": [{"status": "pass"}, {"status": "invalid"}]}))
            self.assertIsNone(aa_harness._normalize_mac_bench_result(p_inv)["pass_at_1_pct"])

    def test_thermal_report_nan_bool_and_bad_dt(self) -> None:
        self.assertIsNone(thermal_report.hottest_hid_die({"die": True}))
        res = thermal_report.analyze_samples(
            [
                {"t": 0.0, "dt": "bad", "gpu_w": 60.0, "smc": {"TVS1": float("nan"), "TVDG": float("inf")}, "hid": {"die": True}},
                {"t": 0.5, "dt": 0.5, "gpu_w": 60.0, "smc": {"TVS1": 72.5, "TVDG": 65.0}, "hid": {"die": 60.0}},
            ],
            {},
        )
        self.assertEqual(res["max_tvs1"], 72.5)
        self.assertEqual(res["max_tvdg"], 65.0)
        json.dumps(res, allow_nan=False)

    def test_render_retina_card_nameless_and_unhashable_pillars(self) -> None:
        ex = json.loads((CARDS_DIR / "examples" / "qwen4_mac_studio_m5_ultra_w20.json").read_text(encoding="utf-8"))
        ex_extra = json.loads(json.dumps(ex))
        ex_extra["intelligence_column"]["pillars"].append({"pct": 50.0})
        errs_extra = rrc.validate_card_data(ex_extra)
        self.assertTrue(any("missing non-empty string 'name'" in e for e in errs_extra))
        # render_html ignores malformed extra pillar dicts instead of raising KeyError
        rrc.render_html(ex_extra)

        ex_list = json.loads(json.dumps(ex))
        ex_list["intelligence_column"]["pillars"][0]["name"] = ["unhashable"]
        errs_list = rrc.validate_card_data(ex_list)
        self.assertTrue(any("missing non-empty string 'name'" in e for e in errs_list))


if __name__ == "__main__":
    unittest.main(verbosity=2)
