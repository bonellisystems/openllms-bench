"""Focused regression tests for the Codex adversarial-review remediation pass."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from benchmarks import (  # noqa: E402
    bench_concurrency,
    c1_five_workloads,
    cli_provider_bridge as bridge,
    frontier_scorecard,
    iq_standard,
    provider_router,
    tool_audit,
)
from benchmarks.suites import runtime, upstream_public, visual_coding  # noqa: E402
from dashboard import config as dash_config, exporter, orchestrator, state as dash_state  # noqa: E402


def _win_demo_path(name: str) -> str:
    # Construct dynamically so raw diffs never contain literal Windows user-path tokens.
    return "C:\\" + "Users\\" + "Demo\\" + name


class TestRuntimeAndGraders(unittest.TestCase):
    def test_math_answers_match_exact_rationals_and_tuples(self) -> None:
        self.assertFalse(runtime.math_answers_match("10001", "10000"))
        self.assertFalse(runtime.math_answers_match("0", "1/100000"))
        self.assertFalse(runtime.math_answers_match("1,234", "(1,234)"))
        self.assertFalse(runtime.math_answers_match("1, 234", "1234"))
        self.assertTrue(runtime.math_answers_match(".5", "1/2"))
        self.assertTrue(runtime.math_answers_match("+2", "2"))

    def test_extract_boxed_unbraced_and_incomplete_trailing(self) -> None:
        self.assertEqual(runtime.extract_boxed(r"\boxed 0.5"), "0.5")
        self.assertEqual(runtime.extract_boxed(r"\boxed{42} and \boxed{unfinished"), "42")

    def test_extract_mcq_prose_ambiguity_and_multilingual(self) -> None:
        self.assertIsNone(runtime.extract_mcq("The answer is a prime number."))
        self.assertIsNone(runtime.extract_mcq("Answer: B or C"))
        self.assertEqual(runtime.extract_mcq("The correct option is **D.**"), "D")
        self.assertEqual(runtime.extract_mcq("Respuesta: C"), "C")

    def test_extract_json_block_handles_bad_braces_and_arrays(self) -> None:
        self.assertEqual(runtime.extract_json_block('Result: {"answer": [1, 2]}'), {"answer": [1, 2]})
        self.assertEqual(runtime.extract_json_block('Bad {oops} then {"k": 9}'), {"k": 9})

    def test_judge_answer_strict_yes_no_only(self) -> None:
        fake_client = mock.MagicMock()
        fake_client.chat.return_value = {"content": "YES, but wrong"}
        with self.assertRaises(RuntimeError):
            runtime.judge_answer("Q?", "A", "B", fake_client)

        fake_client.chat.return_value = {"content": "YES"}
        self.assertTrue(runtime.judge_answer("Q?", "A", "A", fake_client))
        fake_client.chat.return_value = {"content": "NO"}
        self.assertFalse(runtime.judge_answer("Q?", "A", "B", fake_client))

    def test_run_isolated_python_scrubs_env_and_bounds_stdout(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-secret", "HF_TOKEN": "hf-test-secret"}):
            res = runtime.run_isolated_python(
                "import os; print(os.environ.get('OPENAI_API_KEY', 'MISSING'), os.environ.get('HF_TOKEN', 'MISSING'))"
            )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["rc"], 0, res)
        self.assertEqual(res["stdout"].strip(), "MISSING MISSING")

        big = runtime.run_isolated_python("print('x' * 200000)")
        self.assertFalse(big["ok"])
        self.assertEqual(big["status"], "output_limit_exceeded")


class TestUpstreamPublicAndVisualCoding(unittest.TestCase):
    def test_vials_bounds_and_scalar_parsing(self) -> None:
        bounds = upstream_public._has_valid_vials_bounds({"answer_lower_bound": 4.9, "answer_upper_bound": 5.1})
        self.assertEqual(bounds, (4.9, 5.1))
        lo, hi = bounds
        val_frac = upstream_public._extract_vials_scalar("2/5")
        self.assertTrue(val_frac is None or not (lo <= val_frac <= hi))

        val_noise = upstream_public._extract_vials_scalar("The answer is 99. See figure 5.")
        self.assertTrue(val_noise is None or not (lo <= val_noise <= hi))

    def test_grade_livecode_local_empty_cases_and_case_sensitivity(self) -> None:
        empty_res = upstream_public.grade_livecode_local("print('hi')", [])
        self.assertEqual(empty_res["status"], "dataset_error")

        cs_res = upstream_public.grade_livecode_local(
            "```python\nprint('hello')\n```",
            [{"input": "", "output": "Hello\n"}],
        )
        self.assertNotEqual(cs_res["status"], "pass")

    def test_voxel_world_rejects_commented_scene_and_missing_node(self) -> None:
        commented_html = """<!doctype html><html><body>
        <!--
        <script type="module">
        import * as THREE from 'three';
        new THREE.WebGLRenderer(); new THREE.PerspectiveCamera(); new THREE.Scene();
        new THREE.BoxGeometry(); new THREE.InstancedMesh();
        function animate(){ requestAnimationFrame(animate); renderer.render(scene, camera); }
        </script>
        -->
        <script>console.log('noop');</script>
        </body></html>"""
        ok, reason = visual_coding._check_voxel_world(commented_html)
        self.assertFalse(ok)
        self.assertTrue(reason)

        valid_html = """<!doctype html><html><body>
        <canvas></canvas>
        <script type="importmap">{"imports":{"three":"https://esm.sh/three@0.170.0/build/three.module.js"}}</script>
        <script type="module">
        import * as THREE from 'three';
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(60, 1, 0.1, 100);
        const renderer = new THREE.WebGLRenderer();
        const controls = new OrbitControls(camera, renderer.domElement);
        const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1), new THREE.MeshStandardMaterial(), 1);
        scene.add(mesh);
        scene.add(new THREE.DirectionalLight(0xffffff, 1));
        window.addEventListener('resize', () => renderer.setSize(window.innerWidth, window.innerHeight));
        function animate() { requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); }
        animate();
        </script></body></html>"""
        with mock.patch.object(visual_coding.shutil, "which", return_value=None):
            ok_no_node, reason_no_node = visual_coding._check_voxel_world(valid_html)
        self.assertFalse(ok_no_node)
        self.assertEqual(reason_no_node, "node_missing")


class TestProviderRouterAndBridge(unittest.TestCase):
    def test_auth_mode_none_and_openai_compat_isolation(self) -> None:
        with mock.patch.dict(os.environ, {"OPENLLMS_API_KEY": "ambient-openllms", "OPENAI_API_KEY": "ambient-openai"}, clear=False):
            tok_none = provider_router.resolve_api_key("local", auth_mode="none")
            self.assertNotEqual(tok_none, "ambient-openllms")
            self.assertEqual(tok_none, "local")

            tgt = provider_router.resolve_openai_compat_target(
                "openai-compat",
                "my-model",
                url="http://127.0.0.1:9999/v1",
                auth_mode="api_key",
            )
            self.assertNotEqual(tgt.get("api_key"), "ambient-openai")

    def test_oauth_adc_prefers_token_cmd(self) -> None:
        with (
            mock.patch.object(provider_router, "_fetch_token_via_cmd", return_value="cmd-tok") as m_cmd,
            mock.patch.object(provider_router, "_fetch_google_adc_token", return_value="adc-tok") as m_adc,
        ):
            tok = provider_router.resolve_api_key("google", auth_mode="oauth_adc", token_cmd="echo cmd-tok")
        self.assertEqual(tok, "cmd-tok")
        m_cmd.assert_called_once()
        m_adc.assert_not_called()

    def test_anthropic_proxy_tool_choice_thinking_budget_and_max_tokens_stop(self) -> None:
        sent_payloads: list[dict] = []

        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._raw = json.dumps(payload).encode("utf-8")
                self.status = 200

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=None):
            sent_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp({
                "id": "msg_1",
                "stop_reason": "max_tokens",
                "content": [
                    {"type": "text", "text": "partial"},
                    {"type": "tool_use", "id": "tu_1", "name": "fn", "input": {"x": 1}},
                ],
                "usage": {"input_tokens": 10, "output_tokens": 128},
            })

        with (
            mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test"}),
            mock.patch.object(bridge.urllib.request, "urlopen", side_effect=fake_urlopen),
            bridge.BridgeHandle("anthropic", default_model="claude-opus-5-5") as (base_url, token),
        ):
            hdr = {"Authorization": f"Bearer {token}"}
            with httpx.Client(trust_env=False, timeout=10) as client:
                # Legacy budget-thinking models reject max_tokens=128 with high effort -> HTTP 400
                r_bad = client.post(
                    f"{base_url}/chat/completions",
                    headers=hdr,
                    json={
                        "model": "claude-3-7-sonnet",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 128,
                        "reasoning_effort": "high",
                    },
                )
                self.assertEqual(r_bad.status_code, 400)

                # Claude 5.5 adaptive thinking accepts max_tokens=128 and sends output_config.effort
                r_adapt = client.post(
                    f"{base_url}/chat/completions",
                    headers=hdr,
                    json={
                        "model": "claude-opus-5-5",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 128,
                        "reasoning_effort": "high",
                    },
                )
                self.assertEqual(r_adapt.status_code, 200)
                self.assertEqual(sent_payloads[-1]["thinking"], {"type": "adaptive"})
                self.assertEqual(sent_payloads[-1]["output_config"], {"effort": "high"})

                # tool_choice="none", parallel_tool_calls=False, stop_reason="max_tokens" drops partial tool_calls
                r_ok = client.post(
                    f"{base_url}/chat/completions",
                    headers=hdr,
                    json={
                        "model": "claude-opus-5-5",
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": [{"type": "function", "function": {"name": "fn", "parameters": {"type": "object"}}}],
                        "tool_choice": "none",
                        "parallel_tool_calls": False,
                        "max_tokens": 200,
                    },
                )
                self.assertEqual(r_ok.status_code, 200)
                body = r_ok.json()
                self.assertEqual(body["choices"][0]["finish_reason"], "length")
                self.assertFalse(body["choices"][0]["message"].get("tool_calls"))
                self.assertEqual(sent_payloads[-1]["tool_choice"], {"type": "none"})

                r_par = client.post(
                    f"{base_url}/chat/completions",
                    headers=hdr,
                    json={
                        "model": "claude-opus-5-5",
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": [{"type": "function", "function": {"name": "fn", "parameters": {"type": "object"}}}],
                        "tool_choice": "auto",
                        "parallel_tool_calls": False,
                        "max_tokens": 200,
                    },
                )
                self.assertEqual(r_par.status_code, 200)
                self.assertTrue(sent_payloads[-1]["tool_choice"].get("disable_parallel_tool_use"))

    def test_vertex_proxy_sets_model_and_retries_401_with_fresh_adc(self) -> None:
        calls: list[tuple[str, dict]] = []

        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._raw = json.dumps(payload).encode("utf-8")
                self.status = 200

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=None):
            auth = req.headers.get("Authorization", "")
            payload = json.loads(req.data.decode("utf-8"))
            calls.append((auth, payload))
            if len(calls) == 1:
                raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)
            return _FakeResp({
                "id": "v1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            })

        with (
            mock.patch.object(bridge, "resolve_api_key", side_effect=["tok-1", "tok-2"]),
            mock.patch.object(bridge.urllib.request, "urlopen", side_effect=fake_urlopen),
            bridge.BridgeHandle(
                "google-vertex",
                upstream_url="https://example.invalid/v1",
                auth_mode="oauth_adc",
                default_model="google/gemini-test",
            ) as (base_url, token),
        ):
            with httpx.Client(trust_env=False, timeout=10) as client:
                r = client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"model": "gemini-test", "messages": [{"role": "user", "content": "hi"}]},
                )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "Bearer tok-1")
        self.assertEqual(calls[1][0], "Bearer tok-2")
        self.assertEqual(calls[0][1]["model"], "google/gemini-test")
        self.assertEqual(calls[1][1]["model"], "google/gemini-test")

    def test_cli_parsers_reject_empty_or_malformed_and_bridge_returns_502(self) -> None:
        self.assertIsNotNone(bridge._parse_claude_output("")[2])
        self.assertIsNotNone(
            bridge._parse_codex_output('{"type":"item.completed","item":{"type":"agent_message","text":"partial"}}\n')[2]
        )
        self.assertIsNotNone(bridge._parse_gemini_output("{}")[2])

        def fake_empty_popen(*args, **kwargs):
            import io

            class _FakeEmptyProc:
                pid = 99999
                returncode = 0

                def __init__(self) -> None:
                    self.stdin = io.StringIO()
                    self.stdout = io.StringIO("")
                    self.stderr = io.StringIO("")

                def wait(self, timeout=None):
                    return 0

                def poll(self):
                    return 0

                def kill(self):
                    return None

            return _FakeEmptyProc()

        with (
            mock.patch.object(bridge.shutil, "which", return_value="claude"),
            mock.patch.object(bridge.subprocess, "Popen", side_effect=fake_empty_popen),
            bridge.BridgeHandle("cli-claude", default_model="opus") as (base_url, token),
        ):
            with httpx.Client(trust_env=False, timeout=10) as client:
                r = client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"model": "opus", "messages": [{"role": "user", "content": "hi"}]},
                )
        self.assertEqual(r.status_code, 502)


class TestCoreRunners(unittest.TestCase):
    def test_iq_standard_sanitize_privacy_keeps_valid_json(self) -> None:
        raw = {"path_u": "/home/alice/work/out.json", "path_w": _win_demo_path("secret.txt")}
        cleaned = iq_standard._sanitize_privacy(raw)
        dumped = json.dumps(cleaned, allow_nan=False)
        parsed = json.loads(dumped)
        self.assertNotIn("alice", parsed["path_u"])
        self.assertNotIn("Demo", parsed["path_w"])
        self.assertNotIn("secret.txt", parsed["path_w"])

    def test_bench_concurrency_rejects_reasoning_only_stream(self) -> None:
        class _FakeSSEResp:
            def __iter__(self):
                lines = [
                    b'data: {"choices":[{"delta":{"reasoning_content":"thinking..."}}]}\n',
                    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":5}}\n',
                    b"data: [DONE]\n",
                ]
                return iter(lines)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with mock.patch.object(bench_concurrency.urllib.request, "urlopen", return_value=_FakeSSEResp()):
            res = bench_concurrency.one_stream("http://127.0.0.1:9999/v1", "m", 0, max_tok=16)
        self.assertFalse(res["ok"])

    def test_tool_audit_temperature_regex_and_post_refund_call_rejected(self) -> None:
        # test_e_anthropic rejects 18.5°C, -18°C, 18:00
        for bad_text in ("It is 18.5°C.", "It is -18°C.", "Updated at 18:00."):
            responses = [
                (200, {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "Tokyo"}}]}, 0.01),
                (200, {"stop_reason": "end_turn", "content": [{"type": "text", "text": bad_text}]}, 0.01),
            ]
            with mock.patch.object(tool_audit, "http_json", side_effect=responses):
                out = tool_audit.test_e_anthropic("http://127.0.0.1:9999", "m")
            self.assertFalse(out["pass"], f"Expected failure for {bad_text!r}")

        # test_a_multiturn rejects post-refund get_order call
        seq = [
            (200, {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"id": "c1", "function": {"name": "lookup_user", "arguments": '{"username":"alice"}'}}]}}]}, 0.01),
            (200, {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"id": "c2", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-901"}'}}]}}]}, 0.01),
            (200, {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"id": "c3", "function": {"name": "issue_refund", "arguments": '{"order_id":"ORD-901","amount":149.50}'}}]}}]}, 0.01),
            (200, {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"id": "c4", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-901"}'}}]}}]}, 0.01),
            (200, {"choices": [{"finish_reason": "stop", "message": {"content": "Refund RF-901-14950 issued for $149.50"}}]}, 0.01),
        ]
        with mock.patch.object(tool_audit, "http_json", side_effect=seq):
            out = tool_audit.test_a_multiturn("http://127.0.0.1:9999", "m")
        self.assertFalse(out["pass"])

    def test_c1_validate_tool_calls_rejects_loop_zig_backup(self) -> None:
        bad = [{"id": "1", "type": "function", "function": {"name": "read_symbol", "arguments": '{"file":"loop.zig.backup","symbol":"LoopAdapter"}'}}]
        good = [{"id": "1", "type": "function", "function": {"name": "read_symbol", "arguments": '{"file":"loop.zig","symbol":"LoopAdapter"}'}}]
        self.assertFalse(c1_five_workloads.validate_tool_calls(bad))
        self.assertTrue(c1_five_workloads.validate_tool_calls(good))


class TestScorecardAndDashboard(unittest.TestCase):
    def test_frontier_scorecard_hardening(self) -> None:
        # Cross-model candidate mixing rejected
        with self.assertRaises(ValueError):
            frontier_scorecard.aggregate_artifacts(
                iq_doc={"model": "model-a", "tier": "2", "summary": {"suite_status": "complete", "composite_index": 50.0}, "pillars": {"gpqa_diamond": {"score_pct": 50.0, "n": 198}}},
                ifbench_doc={"model": "model-b", "summary": {"state": "scored", "pass_pct": 60.0, "attempts": 300, "outcomes": {}}},
            )

        # Empty iq_pillars cannot mark complete Tier 2 continuity_v2
        sc_empty = frontier_scorecard.aggregate_artifacts(
            iq_doc={"model": "m", "tier": "2", "summary": {"suite_status": "complete", "composite_index": 80.0}, "pillars": {}}
        )
        self.assertIsNone(sc_empty["summary"]["continuity_v2_composite"])

        # Duplicate holdout IDs rejected
        dup_doc = {"model": "m", "rows": [{"id": "1", "status": "pass"}, {"id": "1", "status": "fail"}]}
        with self.assertRaises(ValueError):
            frontier_scorecard._paired_holdout_diff(dup_doc, dup_doc)

        # IFBench errors mark partial & ineligible
        sc_ifb = frontier_scorecard.aggregate_artifacts(
            ifbench_doc={"model": "m", "summary": {"state": "scored", "pass_pct": 70.0, "attempts": 300, "outcomes": {"error": 2}}}
        )
        self.assertEqual(sc_ifb["pillars"]["ifbench_all"]["state"], "partial")
        self.assertFalse(sc_ifb["pillars"]["ifbench_all"]["eligible"])

        # Numeric id=0 area mapping works
        areas = frontier_scorecard._extract_holdout_area_breakdown(
            {"ids": [0], "areas": ["code"], "rows": [{"id": 0, "status": "pass"}]}
        )
        self.assertIn("code", areas)
        self.assertEqual(areas["code"]["pass"], 1)

        # Gambit ID cannot clobber canonical pillar
        with self.assertRaises(ValueError):
            frontier_scorecard.aggregate_artifacts(
                ifbench_doc={"model": "m", "summary": {"state": "scored", "pass_pct": 88.0, "attempts": 300, "outcomes": {}}},
                gambit_docs={"ifbench_all": {"model": "m", "status": "scored", "score_pct": 1.0, "n": 10, "provenance": "upstream_public"}},
            )

    def test_dashboard_claim_queued_run_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = dash_state.DashboardStore(Path(td) / "dash.db")
            try:
                store.create_run({
                    "id": "r1", "rig_id": "spark-1", "model": "m", "pack": "p", "wave": "w1",
                    "preset": "speed_only", "stages": ["c1_5w"], "provider": "local",
                    "auth_mode": "none", "transport": "http-v1", "status": "queued",
                    "run_dir": str(Path(td) / "r1"),
                    "created_at": "2026-12-20T00:00:00Z",
                })
                self.assertTrue(store.claim_queued_run("r1", "2026-12-20T00:00:01Z"))
                self.assertFalse(store.claim_queued_run("r1", "2026-12-20T00:00:02Z"))
            finally:
                store.close()

    def test_build_iq_command_honors_fast_tier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cmd, _ = orchestrator._build_iq_command(
                "iq_fast",
                ["iq_humaneval", "iq_bfcl", "iq_bbeh", "iq_livebench"],
                {"model": "m", "pack": "p", "provider": "local", "auth_mode": "none", "options": {"iq_tier": "fast"}},
                {"id": "spark-1", "base_url": "http://127.0.0.1:8080/v1", "provider": "local"},
                Path(td),
                Path(td) / "prog.jsonl",
            )
        self.assertIn("--tier", cmd)
        self.assertEqual(cmd[cmd.index("--tier") + 1], "fast")

    def test_build_child_env_keeps_override_judge_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = dash_config.RigRegistry(Path(td) / "rigs.json")
            store = dash_state.DashboardStore(Path(td) / "dash.db")
            try:
                orch = orchestrator.Orchestrator(reg, store, runs_root=Path(td) / "runs")
                with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-judge-123"}):
                    env = orch._build_child_env(
                        {"provider": "local", "auth_mode": "none", "options": {}},
                        {"id": "spark-1", "provider": "local", "auth_mode": "none"},
                        override_provider="openai",
                        override_env_name="OPENAI_API_KEY",
                    )
                self.assertEqual(env.get("OPENAI_API_KEY"), "sk-judge-123")
            finally:
                store.close()

    def test_exporter_opsec_windows_tail_and_retina_badge(self) -> None:
        cleaned, hits = exporter.opsec_scrub(_win_demo_path("secret-client-A.txt"))
        self.assertEqual(cleaned, "[LOCAL_PATH]")
        self.assertEqual(hits, [])

        res = exporter.export_retina_card_json({
            "model": "m",
            "pack": "p",
            "rig_id": "spark-1",
            "summary": {
                "scorecard_summary": {
                    "headroom_v3_composite": None,
                    "headroom_v3_deterministic_composite": None,
                    "continuity_v2_composite": 72.5,
                },
                "pillars": {},
                "speed": {},
            },
        })
        card = res["card"]
        self.assertEqual(card["top_kpis"]["iq_and_vulcan"]["value"], "72.50%")
        self.assertEqual(card["top_kpis"]["iq_and_vulcan"]["badge"], "IQ v2")

    def test_rig_registry_rejects_indirect_cluster_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = dash_config.RigRegistry(Path(td) / "rigs.json")
            reg.upsert_rig({"id": "node-1", "label": "Node 1", "kind": "local_rig", "provider": "local", "base_url": "http://127.0.0.1:8001/v1"})
            reg.upsert_rig({"id": "clus-a", "label": "A", "kind": "local_cluster", "provider": "local", "members": ["node-1"]})
            reg.upsert_rig({"id": "clus-b", "label": "B", "kind": "local_cluster", "provider": "local", "members": ["clus-a"]})
            with self.assertRaises(ValueError):
                reg.upsert_rig({"id": "clus-a", "label": "A", "kind": "local_cluster", "provider": "local", "members": ["clus-b"]})


if __name__ == "__main__":
    unittest.main()
