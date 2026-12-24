"""Regression tests for cloud frontier API compatibility and Windows LiveBench AMPS_Hard."""
from __future__ import annotations

import asyncio
import email.utils
import io
import json
import os
import sys
import threading
import unittest
import urllib.error
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
for p in (str(ROOT), str(BENCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks import cli_provider_bridge as bridge
from benchmarks import iq_standard
from benchmarks import quant_compare as qc


class _FakeUrlopenResp:
    def __init__(self, body: dict) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Retry429Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or "0"))
        self.server.calls += 1
        if self.server.calls == 1:
            self.send_response(429)
            self.send_header("Retry-After", "0")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"rate limit"}')
            return
        resp = {
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "C"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(resp).encode("utf-8"))


class TestCloudFrontierCompat(unittest.TestCase):
    def test_anthropic_adaptive_thinking_and_legacy_fallback(self) -> None:
        seen: list[dict] = []

        def _fake_urlopen(req, timeout=None):
            seen.append(json.loads(req.data.decode("utf-8")))
            return _FakeUrlopenResp({
                "model": seen[-1]["model"],
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "OK"}],
                "usage": {"input_tokens": 5, "output_tokens": 2},
            })

        st = bridge._BridgeState(mode="anthropic", token="t", default_model="claude-opus-5-5", api_key="k" * 20)
        with mock.patch.object(bridge.urllib.request, "urlopen", side_effect=_fake_urlopen):
            code, _ = st.handle_anthropic({
                "model": "claude-opus-5-5",
                "max_tokens": 1024,
                "temperature": 0.0,
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(code, 200)
            sent_55 = seen[-1]
            self.assertEqual(sent_55["thinking"], {"type": "adaptive"})
            self.assertEqual(sent_55["output_config"], {"effort": "medium"})
            self.assertNotIn("temperature", sent_55)
            self.assertNotIn("top_p", sent_55)

            code_min, _ = st.handle_anthropic({
                "model": "claude-sonnet-5-5",
                "max_tokens": 512,
                "reasoning_effort": "minimal",
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(code_min, 200)
            self.assertEqual(seen[-1]["output_config"], {"effort": "low"})

            code_leg, _ = st.handle_anthropic({
                "model": "claude-3-7-sonnet",
                "max_tokens": 4096,
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(code_leg, 200)
            self.assertEqual(seen[-1]["thinking"], {"type": "enabled", "budget_tokens": 3072})
            self.assertNotIn("output_config", seen[-1])

    def test_anthropic_retries_transient_429_and_529(self) -> None:
        calls = 0

        def _flaky_urlopen(req, timeout=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, io.BytesIO(b"rate"))
            if calls == 2:
                raise urllib.error.HTTPError(req.full_url, 529, "Overloaded", {}, io.BytesIO(b"busy"))
            return _FakeUrlopenResp({
                "model": "claude-opus-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "OK"}],
                "usage": {"input_tokens": 3, "output_tokens": 1},
            })

        st = bridge._BridgeState(mode="anthropic", token="t", default_model="claude-opus-5-5", api_key="k" * 20)
        with (
            mock.patch.object(bridge.urllib.request, "urlopen", side_effect=_flaky_urlopen),
            mock.patch.object(bridge.time, "sleep", return_value=None),
        ):
            code, resp = st.handle_anthropic({
                "model": "claude-opus-5-5",
                "max_tokens": 1024,
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "hi"}],
            })
        self.assertEqual(code, 200)
        self.assertEqual(calls, 3)
        self.assertEqual(resp["choices"][0]["message"]["content"], "OK")

    def test_quant_compare_request_options_and_retry(self) -> None:
        oai_args = SimpleNamespace(
            provider="openai", model="gpt-6.3-astra", temperature=0.0, top_p=1.0,
            max_tokens=2048, effort="medium", no_template_kwargs=True,
        )
        oai_req = qc.request_options(oai_args)
        self.assertEqual(oai_req["max_completion_tokens"], 2048)
        self.assertNotIn("max_tokens", oai_req)
        self.assertNotIn("temperature", oai_req)
        self.assertNotIn("top_p", oai_req)
        self.assertEqual(oai_req["reasoning_effort"], "medium")
        self.assertNotIn("chat_template_kwargs", oai_req)

        subq_args = SimpleNamespace(
            provider="openai-compat", model="subq-savant-latest", temperature=None, top_p=1.0,
            max_tokens=2048, effort="medium", no_template_kwargs=True,
        )
        subq_req = qc.request_options(subq_args)
        self.assertEqual(subq_req["max_tokens"], 2048)
        self.assertNotIn("temperature", subq_req)
        self.assertEqual(subq_req["top_p"], 1.0)
        self.assertEqual(subq_req["reasoning_effort"], "medium")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Retry429Handler)
        srv.calls = 0
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        items = [{"area": "science", "id": "science/1", "prompt": "Pick C", "target": "C"}]
        run_args = SimpleNamespace(
            url=f"http://127.0.0.1:{srv.server_port}/v1", max_tokens=64,
            temperature=None, top_p=1.0, effort="medium", no_template_kwargs=True,
            provider="openai-compat", machine="test", engine="e", base_revision="r",
            settings="s", timeout=20, concurrency=1, panel="test", pack="p", model="subq-savant-latest",
        )
        with mock.patch.dict(qc.PANELS, test=qc.digest(items)):
            res = asyncio.run(qc.run(items, run_args))
        self.assertEqual(srv.calls, 2)
        self.assertEqual(res["rows"][0]["status"], "pass")

    def test_iq_standard_livebench_clears_temperature_when_unset(self) -> None:
        args = SimpleNamespace(
            sandbox="local", apps_token_limit=32768, temperature=None, apps_n=30,
            max_tokens=8192, mmlu_n=200, bfcl_n=256, ifeval_n=200,
            bbeh_n=230, livebench_n=150, musr_n=150,
        )
        specs = iq_standard._build_tasks("2", args)
        lb = next(s for s in specs if s["id"] == "livebench")
        self.assertIsNone(lb["task"].config.temperature)

    def test_anthropic_strips_deprecated_sampling_on_claude_5_even_without_thinking(self) -> None:
        seen: list[dict] = []

        def _fake_urlopen(req, timeout=None):
            seen.append(json.loads(req.data.decode("utf-8")))
            return _FakeUrlopenResp({
                "model": seen[-1]["model"],
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "A"}],
                "usage": {"input_tokens": 4, "output_tokens": 1},
            })

        st = bridge._BridgeState(mode="anthropic", token="t", default_model="claude-haiku-5-5", api_key="k" * 20)
        with mock.patch.object(bridge.urllib.request, "urlopen", side_effect=_fake_urlopen):
            code, _ = st.handle_anthropic({
                "model": "claude-haiku-5-5",
                "max_tokens": 32,
                "temperature": 0.0,
                "top_p": 1.0,
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(code, 200)
            self.assertNotIn("temperature", seen[-1])
            self.assertNotIn("top_p", seen[-1])

            code_nan, _ = st.handle_anthropic({
                "model": "claude-haiku-5-5",
                "max_tokens": 32,
                "temperature": float("nan"),
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(code_nan, 400)

            code_leg, _ = st.handle_anthropic({
                "model": "claude-3-7-sonnet",
                "max_tokens": 32,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(code_leg, 200)
            self.assertEqual(seen[-1]["temperature"], 0.0)

    def test_orchestrator_gambit_judge_without_url(self) -> None:
        from dashboard import orchestrator as dorch

        run_rec = {
            "provider": "local",
            "auth_mode": "api_key",
            "model": "DeepSeek-V4.1-Flash-1214",
            "pack": "p",
            "wave": "w",
            "options": {
                "effort": "low",
                "judge_provider": "anthropic",
                "judge_url": "",
                "judge_model": "claude-haiku-5-5",
                "judge_api_key_env": "ANTHROPIC_API_KEY",
            },
        }
        rig = {"id": "spark-4x", "base_url": "http://127.0.0.1:8888/v1", "api_key_env": ""}
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-dummy"}, clear=False):
            cmd, _ = dorch.build_stage_command("aa_lcr", run_rec, rig, Path("/tmp/run"), Path("/tmp/p.jsonl"))
        self.assertIn("--judge-model", cmd)
        self.assertEqual(cmd[cmd.index("--judge-model") + 1], "claude-haiku-5-5")
        self.assertIn("--judge-provider", cmd)
        self.assertEqual(cmd[cmd.index("--judge-provider") + 1], "anthropic")
        self.assertIn("--judge-api-key-env", cmd)
        self.assertEqual(cmd[cmd.index("--judge-api-key-env") + 1], "ANTHROPIC_API_KEY")
        self.assertNotIn("--judge-url", cmd)

    def test_pandas_read_html_lxml_available(self) -> None:
        import pandas as pd

        tables = pd.read_html(io.StringIO("<table><tr><th>a</th></tr><tr><td>1</td></tr></table>"))
        self.assertEqual(len(tables), 1)
        self.assertEqual(int(tables[0]["a"].iloc[0]), 1)

    def test_iq_standard_defaults_fit_small_slot(self) -> None:
        src = Path(iq_standard.__file__).read_text("utf-8")
        self.assertIn('ap.add_argument("--max-tokens", type=int, default=16384', src)
        self.assertIn('ap.add_argument("--apps-token-limit", type=int, default=24576', src)

    def test_runtime_effective_max_tokens_thinking_budget_and_cap(self) -> None:
        from benchmarks.suites.runtime import OpenAICompatClient

        with OpenAICompatClient("http://127.0.0.1:8080/v1", "m", effort="low") as c_low:
            self.assertEqual(c_low.effective_max_tokens(512), 12288)
            self.assertEqual(c_low.effective_max_tokens(8192), 16384)
        with OpenAICompatClient("http://127.0.0.1:8080/v1", "m", effort="low", max_tokens=20000) as c_cap:
            self.assertEqual(c_cap.effective_max_tokens(20000), 24576)
        with OpenAICompatClient("http://127.0.0.1:8080/v1", "m", effort="off") as c_off:
            self.assertEqual(c_off.effective_max_tokens(8192), 8192)
        with OpenAICompatClient("http://127.0.0.1:8080/v1", "m", effort="low", max_tokens=1024, explicit_max_tokens=True) as c_exp:
            self.assertEqual(c_exp.effective_max_tokens(8192), 1024)

    def test_bench_concurrency_thinking_budget_and_reasoning_only_rules(self) -> None:
        from benchmarks import bench_concurrency

        class _FakeSSEResp:
            def __init__(self, lines: list[bytes]) -> None:
                self._lines = lines

            def __iter__(self):
                return iter(self._lines)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        len_full = [
            b'data: {"choices":[{"delta":{"reasoning_content":"step 1..."}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"completion_tokens":16,"completion_tokens_details":{"reasoning_tokens":16}}}\n',
            b"data: [DONE]\n",
        ]
        stop_early = [
            b'data: {"choices":[{"delta":{"reasoning_content":"step 1..."}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":5,"completion_tokens_details":{"reasoning_tokens":5}}}\n',
            b"data: [DONE]\n",
        ]
        with mock.patch.object(bench_concurrency.urllib.request, "urlopen", return_value=_FakeSSEResp(len_full)):
            ok_think = bench_concurrency.one_stream("http://127.0.0.1:9999/v1", "m", 0, max_tok=16, thinking="low")
        self.assertTrue(ok_think["ok"])
        self.assertEqual(ok_think["toks"], 16)

        with mock.patch.object(bench_concurrency.urllib.request, "urlopen", return_value=_FakeSSEResp(stop_early)):
            bad_stop = bench_concurrency.one_stream("http://127.0.0.1:9999/v1", "m", 0, max_tok=16, thinking="low")
        self.assertFalse(bad_stop["ok"])

        with mock.patch.object(bench_concurrency.urllib.request, "urlopen", return_value=_FakeSSEResp(len_full)):
            bad_off = bench_concurrency.one_stream("http://127.0.0.1:9999/v1", "m", 0, max_tok=16, thinking="off")
        self.assertFalse(bad_off["ok"])

    def test_iq_standard_timeout_and_retry_defaults(self) -> None:
        src = Path(iq_standard.__file__).read_text("utf-8")
        self.assertIn('ap.add_argument("--timeout", type=int, default=3600', src)
        self.assertEqual(src.count('"retry_on_error": 2'), 3)
        self.assertIn("completed=n_scored,\n            total=spec[\"n_target\"]", src)

    def test_mac_bench_options_thinking_timeout_floor(self) -> None:
        from benchmarks import mac_bench as mb

        low_args = SimpleNamespace(effort="low", max_tokens=None, timeout=None, concurrency=8)
        off_args = SimpleNamespace(effort="off", max_tokens=None, timeout=None, concurrency=8)
        self.assertGreaterEqual(mb.options(low_args, "holdout").timeout, 900)
        self.assertEqual(mb.options(off_args, "holdout").timeout, 120)

    def test_orchestrator_continues_after_stage_failure_and_writes_partial_scorecard(self) -> None:
        import tempfile
        import time
        from dashboard import config as dcfg, orchestrator as dorch, state as dstate

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            reg = dcfg.RigRegistry(tmp / "rigs.json")
            store = dstate.DashboardStore(tmp / "state.db")
            seen_stages: list[str] = []

            def _exec(stage, rec, rig, run_dir, progress_file, cancel_ev, on_event):
                seen_stages.append(stage)
                if stage == "quant_screen":
                    return 1, str(run_dir / "missing_screen.json"), "boom"
                art = run_dir / f"{stage}.json"
                art.write_text(json.dumps({
                    "schema": "openllms-mac/5", "panel": "ifbench-all", "model": rec["model"], "pack": rec["pack"],
                    "summary": {"state": "scored", "attempts": 300, "pass_pct": 80.0, "strict_pct": 72.0},
                }), encoding="utf-8")
                return 0, str(art), ""

            try:
                orch = dorch.Orchestrator(reg, store, runs_root=tmp / "runs", stage_executor=_exec)
                orch.start()
                rec = orch.submit_run({
                    "rig_id": "spark-1", "model": "m", "pack": "p",
                    "stages": ["quant_screen", "ifbench_all"],
                })
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    cur = store.get_run(rec["id"])
                    if cur and cur["status"] in ("done", "failed", "cancelled"):
                        break
                    time.sleep(0.05)
                cur = store.get_run(rec["id"])
                self.assertEqual(seen_stages, ["quant_screen", "ifbench_all"])
                self.assertEqual(cur["status"], "failed")
                sp_map = {s["stage"]: s["status"] for s in cur["stage_progress"]}
                self.assertEqual(sp_map["quant_screen"], "failed")
                self.assertEqual(sp_map["ifbench_all"], "done")
                self.assertTrue((Path(cur["run_dir"]) / "frontier_scorecard.json").is_file())
                self.assertEqual(dorch.build_leaderboard(store), [])
            finally:
                orch.shutdown()
                store.close()

    def test_upstream_truncated_empty_grades_as_cut_not_infra_error(self) -> None:
        from benchmarks.suites import GAMBIT_CATALOG
        from benchmarks.suites.runtime import summarize_rows
        from benchmarks.suites import upstream_public as up

        src = Path(up.__file__).read_text("utf-8")
        self.assertNotIn('"status": "error", "error": trunc_err', src)
        self.assertGreaterEqual(src.count('"status": trunc_err[0], "reason": trunc_err[1]'), 9)
        res = summarize_rows(
            "mmmu_pro",
            [
                {"id": "1", "status": "pass", "completion_tokens": 100, "leaks": 0},
                {"id": "2", "status": "cut", "reason": "truncated_empty", "completion_tokens": 12288, "leaks": 0},
                {"id": "3", "status": "refused", "reason": "content_filter", "completion_tokens": 0, "leaks": 0},
            ],
            10.0,
            meta=GAMBIT_CATALOG["mmmu_pro"],
            expected_n=3,
        )
        self.assertEqual(res["summary"]["state"], "scored")
        self.assertEqual(res["summary"]["score_pct"], 33.33)
        self.assertEqual(res["summary"]["cuts"], 1)
        self.assertEqual(res["summary"]["refusals"], 1)
        self.assertEqual(res["summary"]["errors"], 0)

    def test_mac_report_renders_without_temperature_or_max_tokens(self) -> None:
        import tempfile
        from benchmarks import mac_report

        batch = {
            "screen": {
                "panel": "screen",
                "pack": "p",
                "model": "gpt-6.3-astra",
                "grade_s": 0.1,
                "wall_s": 1.0,
                "areas": ["a"],
                "ids": ["q1"],
                "rows": [{"id": "q1", "status": "pass", "seconds": 1.0, "input": 10, "output": 5, "reasoning": 0}],
                "summary": {
                    "attempts": 1, "solved": 1, "pass_pct": 100.0, "outcomes": {"pass": 1},
                    "budget_misses": 0, "wall_s": 1.0, "median_s": 1.0, "p95_s": 1.0,
                    "input_tokens": 10, "output_tokens": 5, "reasoning_tokens": 0,
                    "wall_output_tps": 5.0, "solved_per_hour": 3600.0, "output_per_solve": 5.0,
                },
                "config": {
                    "smoke": False, "machine": "m", "engine": "e", "base_revision": "r",
                    "settings": "s", "concurrency": 1, "timeout_s": 900,
                    "request": {"max_completion_tokens": 2048, "reasoning_effort": "medium"},
                },
            }
        }
        with tempfile.TemporaryDirectory() as td:
            out_html = Path(td) / "index.html"
            mac_report.render([batch], [], False, out_html)
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("2,048 tokens per request", html)
            self.assertIn("temperature default", html)
            self.assertIn("top p default", html)

    def test_anthropic_bridge_shrinks_oversized_base64_image(self) -> None:
        import base64
        from PIL import Image

        # Create a noisy high-entropy RGB PNG > 100 KB so JPEG compression meaningfully shrinks it
        buf = io.BytesIO()
        noise = os.urandom(512 * 512 * 3)
        img = Image.frombytes("RGB", (512, 512), noise)
        img.save(buf, format="PNG")
        big_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        self.assertGreater(len(big_b64), 500_000)
        mime, shrunk = bridge._fit_anthropic_base64_image("image/png", big_b64, max_b64_bytes=200_000)
        self.assertEqual(mime, "image/jpeg")
        self.assertLessEqual(len(shrunk), 200_000)
        self.assertLess(len(shrunk), len(big_b64))

        # Small image passes through untouched
        tiny_mime, tiny_b64 = bridge._fit_anthropic_base64_image("image/png", "AAAA", max_b64_bytes=200_000)
        self.assertEqual(tiny_mime, "image/png")
        self.assertEqual(tiny_b64, "AAAA")

    def test_full_gambit_judge_max_tokens_2048(self) -> None:
        src = (BENCH / "full_gambit.py").read_text("utf-8")
        self.assertIn("max_tokens=2048,", src)

    @unittest.skipUnless(os.name == "nt", "Windows AMPS_Hard multiprocessing spawn fix")
    def test_windows_livebench_amps_hard_no_closure_pickle_error(self) -> None:
        iq_standard._configure_windows_livebench_compat()
        from livebench.process_results.math.AMPS_Hard import utils as amps_utils

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            score = amps_utils.amps_hard_process_results(r"\frac{1}{2}", r"\boxed{0.5}")
        bad = [str(w.message) for w in caught if "Can't get local object" in str(w.message)]
        self.assertEqual(bad, [])
        self.assertEqual(score, 1)

    def test_forensic_fixes_mcq_judge_cad_tokens_rubric(self) -> None:
        from benchmarks import mac_bench, mac_grading
        from benchmarks.suites import GAMBIT_CATALOG, runtime as rt, upstream_public as up

        # 1. extract_mcq handles Opus-style leading bold/formatted letter followed by multilingual explanation
        self.assertEqual(rt.extract_mcq("**A**\n\nDarwin desconocía la existencia de los genes.", "ABCD"), "A")
        self.assertEqual(rt.extract_mcq("B.\nExplanation follows here.", "ABCD"), "B")
        self.assertEqual(rt.extract_mcq("C\nBecause of Newton's law.", "ABCD"), "C")
        self.assertIsNone(rt.extract_mcq("I\nthink this question is underspecified.", "ABCDEFGHIJ"))

        # 2. judge_answer accepts standalone first-line YES/NO + explanation, still rejects inline hedging
        fake_j = mock.MagicMock()
        fake_j.max_tokens = 2048
        fake_j.chat.return_value = {"content": "YES\n\nThe candidate answer matches the reference.", "finish_reason": "stop"}
        self.assertTrue(rt.judge_answer("Q?", "ref", "pred", fake_j))
        fake_j.chat.return_value = {"content": "**NO**\nMissing required value.", "finish_reason": "stop"}
        self.assertFalse(rt.judge_answer("Q?", "ref", "pred", fake_j))
        fake_j.chat.return_value = {"content": "YES, but actually wrong", "finish_reason": "stop"}
        with self.assertRaises(RuntimeError):
            rt.judge_answer("Q?", "ref", "pred", fake_j)

        # 3. judge_rubric_criteria chunking, truncation retry & HealthBench continuous scoring
        fake_j.chat.reset_mock()
        fake_j.chat.side_effect = [
            {"content": "", "finish_reason": "length"},
            {"content": '{"results": [{"idx": 0, "met": true}, {"idx": 1, "met": false}, {"idx": 2, "met": false}]}', "finish_reason": "stop"},
        ]
        rubrics = [{"criterion": "a", "points": 10}, {"criterion": "b", "points": 5}, {"criterion": "bad", "points": -8}]
        flags = rt.judge_rubric_criteria([{"role": "user", "content": "hi"}], "resp", rubrics, fake_j)
        self.assertEqual(flags, [True, False, False])
        self.assertEqual(fake_j.chat.call_count, 2)
        self.assertEqual(fake_j.chat.call_args_list[1].kwargs["max_tokens"], 8192)
        fake_j.chat.side_effect = None
        # Verify >12 criteria chunk into two separate judge calls
        big_rubrics = [{"criterion": f"c{i}", "points": 1} for i in range(15)]
        fake_j.chat.side_effect = [
            {"content": json.dumps({"results": [{"idx": i, "met": True} for i in range(12)]}), "finish_reason": "stop"},
            {"content": json.dumps({"results": [{"idx": i, "met": False} for i in range(3)]}), "finish_reason": "stop"},
        ]
        big_flags = rt.judge_rubric_criteria([{"role": "user", "content": "hi"}], "resp", big_rubrics, fake_j)
        self.assertEqual(big_flags, [True] * 12 + [False] * 3)
        fake_j.chat.side_effect = None
        sc = up.score_healthbench_rubrics(rubrics, flags)
        self.assertAlmostEqual(sc, 0.6667, places=4)
        hb_sum = rt.summarize_rows(
            "healthbench",
            [{"id": "1", "status": "pass", "rubric_score": 0.8}, {"id": "2", "status": "wrong", "rubric_score": 0.2}],
            5.0,
            meta=GAMBIT_CATALOG["healthbench"],
            expected_n=2,
        )
        self.assertEqual(hb_sum["summary"]["score_pct"], 50.0)

        # 4. cad_grade handles markdown bold & standalone numeric lines while keeping strict rejections
        self.assertEqual(mac_grading.cad_grade({"target": 3.9364}, "**3.9364**")["status"], "pass")
        self.assertEqual(mac_grading.cad_grade({"target": 1.7136}, "**1.7136**\n\nExplanation here.")["status"], "pass")
        self.assertEqual(mac_grading.cad_grade({"target": 0}, "Reasoning...\n\n**0**")["status"], "pass")
        for bad_val in ("NaN", "inf", "2 or 3", "1_0"):
            self.assertEqual(mac_grading.cad_grade({"target": 2}, bad_val)["status"], "format")

        # 5. mac_bench.judge_label accepts leading-line formatted A/B/C/D and rejects invalid
        self.assertEqual(
            mac_bench.judge_label({"id": "aa/1", "finish": "stop", "status": "pending", "answer": "**A**\nExact match."}, "aa/1"),
            "A",
        )
        with self.assertRaises(ValueError):
            mac_bench.judge_label({"id": "aa/1", "finish": "stop", "status": "pending", "answer": "A or B"}, "aa/1")

        # 6. Cloud effective_max_tokens allows 32768 while local caps at 24576
        with rt.OpenAICompatClient("http://127.0.0.1:8888/v1", "m", provider="anthropic", effort="medium") as c_cloud:
            self.assertEqual(c_cloud.effective_max_tokens(16384), 32768)
        with rt.OpenAICompatClient("http://127.0.0.1:8888/v1", "m", provider="local", effort="low") as c_loc:
            self.assertEqual(c_loc.effective_max_tokens(16384), 24576)

        # 7. extract_code_block recovers unclosed trailing python fence
        self.assertEqual(rt.extract_code_block("Here is the code:\n```python\nprint(42)\n", "python"), "print(42)")

        # 8. svg_status extracts fenced ```svg``` pelican drawings while still rejecting scripts/DOCTYPE
        from benchmarks import quant_panels as qp
        fenced_svg = 'Here is a pelican:\n```svg\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="20"/></svg>\n```'
        self.assertEqual(qp.svg_status(fenced_svg), "review")
        self.assertTrue(qp.extract_svg_markup(fenced_svg).startswith("<svg"))
        evil_doctype = '<!DOCTYPE svg [<!ENTITY xxe "boom">]><svg xmlns="http://www.w3.org/2000/svg"><circle cx="10" cy="10" r="5"/></svg>'
        self.assertEqual(qp.svg_status(evil_doctype), "invalid_svg")

        # 9. grade_livecode_local scales stdout_limit_bytes dynamically for >128KB legitimate AtCoder outputs
        big_expected = " ".join(str(i) for i in range(40_000)) + "\n"
        self.assertGreater(len(big_expected), 200_000)
        big_prog = "```python\nprint(' '.join(str(i) for i in range(40_000)))\n```"
        self.assertEqual(up.grade_livecode_local(big_prog, [{"input": "", "output": big_expected}])["status"], "pass")

    def test_orchestrator_swaps_self_judge_for_haiku_5_5(self) -> None:
        import tempfile
        from dashboard import config as dcfg, orchestrator as dorch, state as dstate

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            reg = dcfg.RigRegistry(tmp / "rigs.json")
            store = dstate.DashboardStore(tmp / "state.db")
            orch = dorch.Orchestrator(reg, store, runs_root=tmp / "runs")
            try:
                with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-dummy"}, clear=False):
                    _, _, opts, _, _, _ = orch._validate_run_spec({
                        "rig_id": "anthropic-api",
                        "model": "claude-haiku-5-5",
                        "stages": ["omniscience_all"],
                        "options": {"judge_model": "claude-haiku-5-5", "judge_provider": "anthropic", "judge_api_key_env": "ANTHROPIC_API_KEY"},
                    })
                self.assertEqual(opts["judge_model"], "claude-haiku-4-5-20251001")
            finally:
                orch.shutdown()
                store.close()

    def test_mac_bench_options_thinking_floors(self) -> None:
        from benchmarks import mac_bench as mb

        cloud_med = SimpleNamespace(effort="medium", provider="anthropic", max_tokens=None, timeout=None, concurrency=4)
        local_med = SimpleNamespace(effort="medium", provider="local", max_tokens=None, timeout=None, concurrency=4)
        cloud_off = SimpleNamespace(effort="off", provider="anthropic", max_tokens=None, timeout=None, concurrency=4)
        explicit = SimpleNamespace(effort="medium", provider="anthropic", max_tokens=4096, timeout=None, concurrency=4)

        self.assertEqual(mb.options(cloud_med, "ifbench-all").max_tokens, 16384)
        self.assertEqual(mb.options(cloud_med, "holdout").max_tokens, 16384)
        self.assertEqual(mb.options(local_med, "ifbench-all").max_tokens, 12288)
        self.assertEqual(mb.options(local_med, "holdout").max_tokens, 12288)
        self.assertEqual(mb.options(cloud_med, "svg").max_tokens, 24576)
        self.assertEqual(mb.options(local_med, "svg").max_tokens, 16384)
        self.assertEqual(mb.options(cloud_off, "ifbench-all").max_tokens, 2048)
        self.assertEqual(mb.options(cloud_off, "holdout").max_tokens, 1024)
        self.assertEqual(mb.options(cloud_off, "svg").max_tokens, 8192)
        self.assertEqual(mb.options(explicit, "ifbench-all").max_tokens, 4096)

    def test_patch5_judge_final_line_max_tokens_and_mlcr_skip(self) -> None:
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        from benchmarks.suites import GAMBIT_CATALOG, runtime as rt, upstream_public as up

        # 1. judge_answer: multi-line reasoning ending with bare verdict or Final verdict, assistant+user retry, strict rejection
        fake_j = mock.MagicMock()
        fake_j.max_tokens = 2048
        fake_j.model = "judge-m"
        fake_j.chat.return_value = {"content": "Comparing reference and candidate...\nNO", "finish_reason": "stop"}
        self.assertFalse(rt.judge_answer("Q?", "ref", "pred", fake_j))
        fake_j.chat.return_value = {"content": "Checking equivalence.\nFinal verdict: **YES**", "finish_reason": "stop"}
        self.assertTrue(rt.judge_answer("Q?", "ref", "pred", fake_j))
        # Retry with assistant + user turn breaks deterministic prose prefix
        fake_j.chat.reset_mock()
        fake_j.chat.side_effect = [
            {"content": "I need to determine if the candidate matches the reference.", "finish_reason": "stop"},
            {"content": "YES", "finish_reason": "stop"},
        ]
        self.assertTrue(rt.judge_answer("Q?", "ref", "pred", fake_j))
        self.assertEqual(fake_j.chat.call_count, 2)
        retry_msgs = fake_j.chat.call_args_list[1].args[0]
        self.assertEqual(retry_msgs[-2]["role"], "assistant")
        self.assertEqual(retry_msgs[-1]["role"], "user")
        fake_j.chat.side_effect = None
        # Single-line hedging must still fail
        fake_j.chat.return_value = {"content": "YES, but wrong", "finish_reason": "stop"}
        with self.assertRaises(RuntimeError):
            rt.judge_answer("Q?", "ref", "pred", fake_j)

        # 2. Cloud effective_max_tokens(32768) -> 49152 while local stays capped at 24576
        with rt.OpenAICompatClient("http://127.0.0.1:8888/v1", "m", provider="anthropic", effort="medium") as c_cloud:
            self.assertEqual(c_cloud.effective_max_tokens(32768), 49152)
            self.assertEqual(c_cloud.effective_max_tokens(16384), 32768)
        with rt.OpenAICompatClient("http://127.0.0.1:8888/v1", "m", provider="local", effort="medium") as c_loc:
            self.assertEqual(c_loc.effective_max_tokens(32768), 24576)

        # 3. run_mlcr_aa skips incomplete upstream cases and scores clean cases
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            gdir = cdir / "gambit"
            gdir.mkdir(parents=True)
            pq.write_table(
                pa.table({
                    "case_uuid": ["good-1", "bad-1", "bad-1"],
                    "summary_file": ["001.txt", "001.txt", "002.txt"],
                    "summary_text": ["Patient note ok.", "Valid visit.", ""],
                }),
                gdir / "mlcr_cases_summaries.parquet",
            )
            pq.write_table(
                pa.table({
                    "case_uuid": ["good-1", "bad-1"],
                    "prompt_id": ["p1", "p2"],
                    "difficulty": ["Tier 2", "Tier 2"],
                    "question": ["What is the note?", "Bad case Q?"],
                    "answer": ["ok", "nope"],
                }),
                gdir / "mlcr_questions.parquet",
            )
            fake_cand = mock.MagicMock()
            fake_cand.provider = "anthropic"
            fake_cand.timeout_s = 60.0
            fake_cand.effective_max_tokens.return_value = 1536
            fake_cand.chat.return_value = {"content": "ok", "finish_reason": "stop", "prompt_tokens": 50, "completion_tokens": 5, "leaks": 0}
            fake_judge = mock.MagicMock()
            fake_judge.model = "judge-m"
            fake_judge.max_tokens = 256
            fake_judge.chat.return_value = {"content": "YES", "finish_reason": "stop"}
            with (
                mock.patch.dict(GAMBIT_CATALOG["mlcr_aa"], {"fast_n": 1}),
                mock.patch.object(up, "download_cached", side_effect=lambda _u, d, filename="": Path(d) / filename),
            ):
                res = up.run_mlcr_aa(fake_cand, fast=True, cache_dir=cdir, judge_client=fake_judge)
            self.assertEqual(res["summary"]["state"], "scored")
            self.assertEqual(res["summary"]["score_pct"], 100.0)
            self.assertEqual(res["extra"]["skipped_incomplete_cases"], 1)


if __name__ == "__main__":
    unittest.main()
