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


if __name__ == "__main__":
    unittest.main()
