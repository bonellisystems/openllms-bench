"""Offline tests for benchmarks/provider_router.py and benchmarks/cli_provider_bridge.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import cli_provider_bridge as bridge
from benchmarks import provider_router as router


class TestProviderRouter(unittest.TestCase):
    def test_all_providers_resolve_and_strip_template_kwargs_on_cloud(self) -> None:
        self.assertFalse(router.is_cloud_or_strict_openai("local"))
        for p in router.PROVIDERS:
            if p != "local":
                self.assertTrue(router.is_cloud_or_strict_openai(p))

        loc = router.resolve_inspect_target("local", "m1", url="http://127.0.0.1:8080")
        self.assertEqual(loc["model_spec"], "openai-api/local/m1")
        self.assertEqual(loc["base_url"], "http://127.0.0.1:8080/v1")
        self.assertEqual(loc["transport"], "http-v1")
        self.assertTrue(loc["send_template_kwargs"])

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-" + "test-openai-key-1234567890"}):
            oai = router.resolve_inspect_target("openai", "gpt-6.3-astra")
            self.assertEqual(oai["model_spec"], "openai/gpt-6.3-astra")
            self.assertEqual(oai["transport"], "api-native")
            self.assertFalse(oai["send_template_kwargs"])

        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-" + "ant-test-key-1234567890"}):
            anth = router.resolve_inspect_target("anthropic", "claude-opus-5-5")
            self.assertEqual(anth["model_spec"], "anthropic/claude-opus-5-5")
            anth_oc = router.resolve_openai_compat_target("anthropic", "claude-opus-5-5")
            self.assertTrue(anth_oc["needs_bridge"])
            self.assertEqual(anth_oc["bridge_mode"], "anthropic")

        with mock.patch.dict(os.environ, {"XAI_API_KEY": "xai" + "-test-key-1234567890"}):
            xai = router.resolve_inspect_target("xai", "grok-4.7")
            self.assertEqual(xai["model_spec"], "openai-api/xai/grok-4.7")
            self.assertEqual(xai["base_url"], "https://api.x.ai/v1")

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-" + "or-test-key-1234567890"}):
            or_t = router.resolve_inspect_target("openrouter", "model/x")
            self.assertEqual(or_t["model_spec"], "openrouter/model/x")

        vtx = router.resolve_inspect_target("google", "gemini-4-neon", auth_mode="oauth_adc")
        self.assertEqual(vtx["model_spec"], "google/vertex/gemini-4-neon")
        self.assertEqual(vtx["transport"], "oauth-adc")

        cli_t = router.resolve_inspect_target("cli-claude", "opus")
        self.assertTrue(cli_t["needs_bridge"])
        self.assertEqual(cli_t["transport"], "cli-headless")

    def test_local_key_env_and_url_normalization(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-" + "cloud-only-key-999", "LOCAL_TOK": "my-local-tok"}, clear=False):
            # Local MUST NOT inherit OPENAI_API_KEY; falls back to "local" sentinel
            os.environ.pop("OPENLLMS_API_KEY", None)
            self.assertEqual(router.resolve_api_key("local", auth_mode="none"), "local")
            # Local DOES read explicit api_key_env even under auth_mode="none"
            self.assertEqual(router.resolve_api_key("local", auth_mode="none", api_key_env="LOCAL_TOK"), "my-local-tok")
            self.assertEqual(router.resolve_api_key("local", auth_mode="none", api_key_env=""), "local")

        self.assertEqual(
            router.normalize_v1_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
        self.assertEqual(
            router.normalize_v1_url("https://example.com/endpoints/openapi/"),
            "https://example.com/endpoints/openapi",
        )
        self.assertEqual(router.normalize_v1_url("http://127.0.0.1:8080"), "http://127.0.0.1:8080/v1")

    def test_oauth_adc_and_bearer_oauth_token_cmd(self) -> None:
        fake_adc = "ya29" + ".fake-adc-token-1234567890"
        with mock.patch.object(router, "_fetch_google_adc_token", return_value=fake_adc):
            tok = router.resolve_api_key("google", auth_mode="oauth_adc")
            self.assertTrue(tok.startswith("ya29" + "."))
        with mock.patch.object(router, "_fetch_token_via_cmd", return_value="oauth-bearer-tok"):
            tok2 = router.resolve_api_key("openai-compat", auth_mode="bearer_oauth", token_cmd="echo oauth-bearer-tok")
            self.assertEqual(tok2, "oauth-bearer-tok")

    def test_redact_secrets(self) -> None:
        tok_ant = "sk-" + "ant-1234567890abcdef"
        tok_xai = "xai" + "-1234567890abcdef"
        tok_goog = "AIza" + "1234567890abcdefghij"
        raw = f"Authorization: Bearer abcdefghijklmnop {tok_ant} {tok_xai} {tok_goog}"
        cleaned = router.redact_secrets(raw)
        self.assertNotIn("abcdefghijklmnop", cleaned)
        self.assertNotIn("sk-" + "ant-", cleaned)
        self.assertNotIn("xai" + "-", cleaned)
        self.assertNotIn("AIza", cleaned)
        self.assertIn("[REDACTED]", cleaned)


class TestCLIBridge(unittest.TestCase):
    def test_refuses_non_loopback_bind(self) -> None:
        with self.assertRaises(ValueError):
            bridge.BridgeHandle("cli-claude", host="0.0.0.0")
        with self.assertRaises(ValueError):
            bridge.BridgeHandle("cli-claude", host="192.0.2.10")

    def test_cli_claude_json_sse_and_tool_rejection(self) -> None:
        seen_calls: list[dict] = []

        def fake_popen(cmd, **kwargs):
            import io

            call_rec = {"cmd": cmd, "stdin": "", "shell": kwargs.get("shell"), "env": kwargs.get("env") or {}}
            seen_calls.append(call_rec)

            class _CaptureStdin(io.StringIO):
                def close(self) -> None:
                    call_rec["stdin"] = self.getvalue()
                    super().close()

            class _FakeProc:
                pid = 99998
                returncode = 0

                def __init__(self) -> None:
                    out = json.dumps({"result": "Hello from Claude CLI", "is_error": False, "usage": {"input_tokens": 11, "output_tokens": 7}})
                    self.stdin = _CaptureStdin()
                    self.stdout = io.StringIO(out)
                    self.stderr = io.StringIO("")

                def wait(self, timeout=None):
                    return 0

                def poll(self):
                    return 0

                def kill(self):
                    return None

            return _FakeProc()

        with mock.patch.object(bridge.shutil, "which", return_value="claude"), mock.patch.object(bridge.subprocess, "Popen", side_effect=fake_popen):
            with bridge.BridgeHandle("cli-claude", default_model="opus", max_concurrency=2) as (base_url, token):
                hdr = {"Authorization": f"Bearer {token}"}
                with httpx.Client(trust_env=False, timeout=10) as client:
                    # Unauthorized check
                    r_unauth = client.get(f"{base_url}/models")
                    self.assertEqual(r_unauth.status_code, 401)

                    # Tool rejection fast-fail (HTTP 400)
                    r_tool = client.post(
                        f"{base_url}/chat/completions",
                        headers=hdr,
                        json={"model": "opus", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function"}]},
                    )
                    self.assertEqual(r_tool.status_code, 400)
                    self.assertEqual(r_tool.headers.get("X-OpenLLMs-Transport"), "cli-headless")

                    # Non-streaming completion via stdin (never argv)
                    r_ok = client.post(
                        f"{base_url}/chat/completions",
                        headers=hdr,
                        json={"model": "opus", "messages": [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Say hi"}]},
                    )
                    self.assertEqual(r_ok.status_code, 200)
                    self.assertEqual(r_ok.headers.get("X-OpenLLMs-Transport"), "cli-headless")
                    data = r_ok.json()
                    self.assertEqual(data["choices"][0]["message"]["content"], "Hello from Claude CLI")
                    self.assertEqual(data["usage"], {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18})
                    self.assertNotIn("Say hi", " ".join(seen_calls[-1]["cmd"]))
                    self.assertNotIn("Be brief", " ".join(seen_calls[-1]["cmd"]))
                    self.assertIn("Be brief", seen_calls[-1]["stdin"])
                    self.assertIn("Say hi", seen_calls[-1]["stdin"])
                    self.assertFalse(seen_calls[-1]["shell"])
                    self.assertIn("--tools", seen_calls[-1]["cmd"])
                    self.assertIn("--no-session-persistence", seen_calls[-1]["cmd"])

                    # Streaming SSE completion
                    r_sse = client.post(
                        f"{base_url}/chat/completions",
                        headers=hdr,
                        json={"model": "opus", "messages": [{"role": "user", "content": "Stream hi"}], "stream": True},
                    )
                    self.assertEqual(r_sse.status_code, 200)
                    self.assertIn("data: [DONE]", r_sse.text)
                    self.assertIn("Hello from Claude CLI", r_sse.text)

                    # Vision image_url rejection (HTTP 400)
                    r_vis = client.post(
                        f"{base_url}/chat/completions",
                        headers=hdr,
                        json={
                            "model": "opus",
                            "messages": [{"role": "user", "content": [
                                {"type": "text", "text": "What is this?"},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                            ]}],
                        },
                    )
                    self.assertEqual(r_vis.status_code, 400)

    def test_anthropic_and_vertex_bridge_translation(self) -> None:
        captured: dict = {}

        class _FakeUrlopenResp:
            def __init__(self, payload: dict) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def __enter__(self) -> "_FakeUrlopenResp":
                return self

            def __exit__(self, *args) -> bool:
                return False

            def read(self) -> bytes:
                return self._raw

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeUrlopenResp({
                "content": [
                    {"type": "text", "text": "Checking..."},
                    {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"q": "sky"}},
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 12, "output_tokens": 8},
            })

        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-" + "ant-test-key-000000000"}, clear=False), \
             mock.patch.object(bridge.urllib.request, "urlopen", side_effect=fake_urlopen):
            with bridge.BridgeHandle("anthropic", upstream_url="https://api.anthropic.com/v1", max_concurrency=1) as (base_url, token):
                with httpx.Client(trust_env=False, timeout=10) as client:
                    r = client.post(
                        f"{base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {token}"},
                        json={
                            "model": "claude-opus-5-5",
                            "messages": [
                                {"role": "user", "content": [
                                    {"type": "text", "text": "Inspect"},
                                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}},
                                ]},
                            ],
                            "tools": [{"type": "function", "function": {"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}}],
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    # Trailing /v1 MUST be stripped before /v1/messages
                    self.assertEqual(captured["url"], "https://api.anthropic.com/v1/messages")
                    self.assertEqual(captured["body"]["tools"][0]["name"], "lookup")
                    self.assertEqual(captured["body"]["messages"][0]["content"][1]["type"], "image")
                    msg = r.json()["choices"][0]["message"]
                    self.assertEqual(msg["tool_calls"][0]["function"]["name"], "lookup")

        captured_vtx: dict = {}

        def fake_vtx_urlopen(req, timeout=None):
            captured_vtx["url"] = req.full_url
            captured_vtx["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeUrlopenResp({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})

        with mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": "demo-proj", "GOOGLE_CLOUD_LOCATION": "us-central1"}, clear=False), \
             mock.patch.object(router, "_fetch_google_adc_token", return_value="ya29.fake-tok"), \
             mock.patch.object(bridge.urllib.request, "urlopen", side_effect=fake_vtx_urlopen):
            with bridge.BridgeHandle("google-vertex", auth_mode="oauth_adc", max_concurrency=1) as (base_url, token):
                with httpx.Client(trust_env=False, timeout=10) as client:
                    rv = client.post(
                        f"{base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {token}"},
                        json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(rv.status_code, 200)
                    self.assertIn("us-central1-aiplatform.googleapis.com", captured_vtx["url"])
                    self.assertEqual(captured_vtx["body"]["model"], "google/gemini-4-neon")

    def test_cli_gemini_and_codex_parsers_no_fake_usage(self) -> None:
        # Plain text fallback -> usage MUST be omitted (never fabricated!)
        txt, usage, err = bridge._parse_gemini_output("Just text response")
        self.assertEqual(txt, "Just text response")
        self.assertIsNone(usage)
        self.assertIsNone(err)

        gem_json = json.dumps({"response": "42", "stats": {"models": {"g": {"tokens": {"prompt": 5, "candidates": 3}}}}})
        txt2, usage2, err2 = bridge._parse_gemini_output(gem_json)
        self.assertEqual(txt2, "42")
        self.assertEqual(usage2, {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8})
        self.assertIsNone(err2)

        codex_jsonl = "\n".join([
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "done"}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 9, "output_tokens": 4}}),
        ])
        txt3, usage3, err3 = bridge._parse_codex_output(codex_jsonl)
        self.assertEqual(txt3, "done")
        self.assertEqual(usage3, {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13})
        self.assertIsNone(err3)

        codex_reas_jsonl = "\n".join([
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "42"}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 64, "output_tokens": 20, "reasoning_output_tokens": 15}}),
        ])
        txt4, usage4, err4 = bridge._parse_codex_output(codex_reas_jsonl)
        self.assertEqual(txt4, "42")
        self.assertEqual(usage4["prompt_tokens_details"], {"cached_tokens": 64})
        self.assertEqual(usage4["completion_tokens_details"], {"reasoning_tokens": 15})
        self.assertIsNone(err4)

    def test_find_cli_binary_override_and_codex_flags(self) -> None:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as tf:
            fake_exe = Path(tf.name)
        try:
            self.assertEqual(router.find_cli_binary("ignored", override_path=str(fake_exe)), str(fake_exe))
            cmd = bridge.build_cli_command("cli-codex", "gpt-6.3-astra", effort="max", executable=str(fake_exe))
            self.assertEqual(cmd[0], str(fake_exe))
            for flag in ("exec", "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only", "--ephemeral", "--skip-git-repo-check", "--no-subagents", "--json", "-m", "gpt-6.3-astra", "-c", "model_reasoning_effort=max", "-"):
                self.assertIn(flag, cmd)
        finally:
            fake_exe.unlink(missing_ok=True)

    def test_extract_cli_error_detail_and_rate_limit_status(self) -> None:
        jsonl_out = (
            '{"type":"thread.started"}\n'
            '{"type":"turn.failed","error":{"message":"You have hit your usage limit for today."}}\n'
        )
        boilerplate_err = (
            "WARNING: This thread is configured to ask a human for approval.\n"
            "`codex exec` runs non-interactively and immediately rejects approval requests.\n"
            "trailing detail line"
        )
        self.assertEqual(
            bridge._extract_cli_error_detail("cli-codex", jsonl_out, boilerplate_err),
            "You have hit your usage limit for today.",
        )
        cleaned = bridge._extract_cli_error_detail("cli-codex", "", boilerplate_err)
        self.assertEqual(cleaned, "trailing detail line")

        tail_src = ("x" * 500) + "FINAL_TAIL_MARKER"
        self.assertTrue(bridge._extract_cli_error_detail("cli-codex", "", tail_src).endswith("FINAL_TAIL_MARKER"))

        srv = bridge._BridgeState(mode="cli-codex", token="t", default_model="gpt-6.3-astra", timeout_s=10)
        fake_proc = mock.MagicMock()
        fake_proc.stdin = mock.MagicMock()
        fake_proc.stdout = __import__("io").StringIO(jsonl_out)
        fake_proc.stderr = __import__("io").StringIO(boilerplate_err)
        fake_proc.wait.return_value = 1
        fake_proc.poll.return_value = 1
        with mock.patch.object(bridge, "build_cli_command", return_value=["codex", "exec"]), \
             mock.patch("subprocess.Popen", return_value=fake_proc):
            code, payload = srv.handle_cli({"model": "gpt-6.3-astra", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 429)
        self.assertEqual(payload["error"]["type"], "rate_limit_error")
        self.assertIn("usage limit", payload["error"]["message"].lower())

        fake_proc2 = mock.MagicMock()
        fake_proc2.stdin = mock.MagicMock()
        fake_proc2.stdout = __import__("io").StringIO("")
        fake_proc2.stderr = __import__("io").StringIO(boilerplate_err)
        fake_proc2.wait.return_value = 1
        fake_proc2.poll.return_value = 1
        with mock.patch.object(bridge, "build_cli_command", return_value=["codex", "exec"]), \
             mock.patch("subprocess.Popen", return_value=fake_proc2):
            code2, payload2 = srv.handle_cli({"model": "gpt-6.3-astra", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code2, 502)
        self.assertEqual(payload2["error"]["type"], "cli_error")
        self.assertIn("trailing detail line", payload2["error"]["message"])

    def test_peak_slo_lookup_resolver_and_validate_rig(self) -> None:
        import tempfile
        from dashboard.config import validate_rig

        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "rigs.json"
            rp.write_text(json.dumps({
                "schema": "openllms-rigs/1.0",
                "rigs": [
                    {"id": "sp64", "base_url": "http://127.0.0.1:18864/v1", "peak_slo_concurrency": 64},
                    {"id": "sp", "base_url": "http://127.0.0.1:18888/v1", "peak_slo_concurrency": 48},
                    {"id": "ms", "base_url": "http://127.0.0.1:18080/v1", "peak_slo_concurrency": 32},
                ],
            }), encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OPENLLMS_PEAK_SLO_CONCURRENCY", None)
                self.assertEqual(router.lookup_local_rig_peak_slo("http://127.0.0.1:18864/v1", rigs_path=rp), 64)
                self.assertEqual(router.lookup_local_rig_peak_slo("http://127.0.0.1:18888", rigs_path=rp), 48)
                self.assertEqual(router.lookup_local_rig_peak_slo("http://127.0.0.1:18080/v1", rigs_path=rp), 32)
                self.assertIsNone(router.lookup_local_rig_peak_slo("http://127.0.0.1:19999/v1", rigs_path=rp))
                with mock.patch.dict(os.environ, {"OPENLLMS_PEAK_SLO_CONCURRENCY": "24"}, clear=False):
                    self.assertEqual(router.lookup_local_rig_peak_slo("http://127.0.0.1:19999/v1", rigs_path=rp), 24)
            with mock.patch.dict(os.environ, {"OPENLLMS_RIGS_PATH": str(rp)}, clear=False):
                os.environ.pop("OPENLLMS_PEAK_SLO_CONCURRENCY", None)
                sp64_u = "http://127.0.0.1:18864/v1"
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "iq", 16), 64)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "hle_diamond", 4), 40)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "livecode_local", 4), 40)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "vials_vision", 1), 24)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "aa_lcr", 1), 8)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "mlcr_aa", 1), 10)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "healthbench", 8), 32)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "browser_cua_re", 2), 6)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "code2video_re", 4), 12)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp64_u, "cyan_spaceport_3d", 8), 1)
                sp_u = "http://127.0.0.1:18888/v1"
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "iq", 16), 48)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "mac_bench", 8), 48)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "mac_bench", 64, peak_slo=32), 32)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "hle_diamond", 4), 40)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "hle_diamond", 64, peak_slo=32), 32)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "code2video_re", 4), 12)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "vials_vision", 1), 24)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "vials_vision", 64, peak_slo=32), 24)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "vials_vision", 64, peak_slo=16), 8)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "math_500", 16, peak_slo=32), 64)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "aa_lcr", 1), 8)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "mlcr_aa", 1), 10)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "healthbench", 8), 32)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "browser_cua_re", 2), 6)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", sp_u, "cyan_spaceport_3d", 8), 1)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", "http://127.0.0.1:19999/v1", "iq", 16), 16)
                ms_u = "http://127.0.0.1:18080/v1"
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", ms_u, "vials_vision", 1), 24)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", ms_u, "aa_lcr", 1), 8)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", ms_u, "mlcr_aa", 1), 10)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", ms_u, "hle_diamond", 4), 32)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", ms_u, "hle_diamond", 32, peak_slo=16), 16)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", ms_u, "aa_lcr", 4, peak_slo=16), 4)
                self.assertEqual(router.resolve_local_peak_slo_concurrency("local", ms_u, "mlcr_aa", 4, peak_slo=16), 5)

        from benchmarks.suites.runtime import OpenAICompatClient
        c_loc = OpenAICompatClient("http://127.0.0.1:18864/v1", "m", provider="local", effort="max")
        c_loc._cached_max_model_len = 1048576
        try:
            self.assertEqual(c_loc.effective_max_tokens(1024, local_cap=15360), 15360)
            self.assertEqual(c_loc.effective_max_tokens(4096), 20480)
        finally:
            c_loc.close()
        c_cld = OpenAICompatClient("https://api.openai.com/v1", "gpt-6.3", provider="openai", effort="max")
        try:
            self.assertEqual(c_cld.effective_max_tokens(1024, local_cap=15360), 18432)
        finally:
            c_cld.close()

        ok_rig = validate_rig({
            "id": "test-local", "label": "T", "kind": "local_rig",
            "provider": "local", "auth_mode": "none",
            "base_url": "http://127.0.0.1:18080/v1", "peak_slo_concurrency": 32,
        })
        self.assertEqual(ok_rig.get("peak_slo_concurrency"), 32)
        plain_rig = validate_rig({
            "id": "test-plain", "label": "P", "kind": "local_rig",
            "provider": "local", "auth_mode": "none",
            "base_url": "http://127.0.0.1:18080/v1",
        })
        self.assertNotIn("peak_slo_concurrency", plain_rig)
        with self.assertRaises(ValueError):
            validate_rig({
                "id": "test-bad", "label": "B", "kind": "local_rig",
                "provider": "local", "auth_mode": "none",
                "base_url": "http://127.0.0.1:18080/v1", "peak_slo_concurrency": 0,
            })


if __name__ == "__main__":
    unittest.main()
