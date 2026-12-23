"""Regression tests covering Waves 1-4 of the 4-LLM adversarial audit remediation."""
from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from benchmarks import cli_provider_bridge as bridge
from benchmarks import frontier_scorecard as fs
from benchmarks import mac_grading as mg
from benchmarks import standard_bench as sb
from benchmarks import tool_audit as ta
from benchmarks.suites import runtime as rt
from benchmarks.suites import upstream_public as up
from benchmarks.suites import visual_coding as vc
from cards import render_retina_card as rrc
from dashboard import config as dcfg
from dashboard import exporter as dex
from dashboard import orchestrator as dorch
from dashboard import server as dsrv
from dashboard import state as dstate


def _make_valid_card_v3_1() -> dict:
    pillars = [
        {"name": pname, "pct": 50.0, "display_pct": "50.0%"}
        for pname in rrc.CANONICAL_INTELLIGENCE_PILLARS_V3_1
    ]
    return {
        "schema": rrc.SCHEMA_VERSION_V3_1,
        "header": {
            "model": "test-model",
            "rig": "test-rig",
            "wave": "Wave 1",
            "engine_badge": "http-v1",
            "subtitle": "Stock test-model · http-v1",
            "pills": [
                {"label": "HEADROOM v3", "value": "50.0%", "tone": "green"},
                {"label": "DET 5-PILLAR", "value": "50.0%", "tone": "cyan"},
                {"label": "IQ v2", "value": "50.0%", "tone": None},
            ],
        },
        "top_kpis": {
            k: {"value": "50", "badge": "OK", "subline": "test", "tone": None}
            for k in ("max_slo", "cold_prefill", "solo_decode", "iq_and_vulcan")
        },
        "speed_column": {
            "slo_ladder": [
                {"conc": "c=1", "agg_tps": "100", "per_stream": "100", "p95_ttft": "0.1s", "mem_or_kv": "1G", "status": "PASS"},
                {"conc": "c=2", "agg_tps": "150", "per_stream": "75", "p95_ttft": "0.2s", "mem_or_kv": "2G", "status": "—"},
                {"conc": "c=4", "agg_tps": "200", "per_stream": "50", "p95_ttft": "0.3s", "mem_or_kv": "4G", "status": "CLIFF"},
            ],
            "prefill_ladder": [
                {"depth": "4K", "tok_s": "1000", "note": "ok"},
                {"depth": "128K", "tok_s": "2000", "note": "ok"},
                {"depth": "1M", "tok_s": "3000", "note": "ok"},
            ],
            "solo_workloads": {wk: "100.0" for wk in rrc.CANONICAL_SOLO_WORKLOADS},
        },
        "intelligence_column": {"pillars": pillars},
        "engine_column": {
            "kernel_wins": [{"title": f"W{i}", "metric": "1x", "detail": "ok"} for i in range(4)],
            "verification_gates": [{"label": f"G{i}", "value": "PASS", "tone": None} for i in range(4)],
            "bottom_badges": [{"label": f"B{i}", "value": "ok"} for i in range(4)],
        },
        "footer": {"left": "left", "right": "right"},
    }


class TestWave1AndWave2(unittest.TestCase):
    def test_opsec_scrub_and_cmd_redaction(self) -> None:
        win_path = ":\\".join(["C", "Users"]) + "\\" + "\\".join(["demo", "file.txt"])
        win_slash = ":/".join(["D", "work", "notes.md"])
        unc = "\\\\" + "\\".join(["filesrv", "share", "doc.json"])
        lan = ".".join(["192", "168", "0", "42"])
        ip6 = "fe80" + "::1234:abcd"
        node = "sp" + "ark" + "2"
        url_cred = "https://" + "alice" + ":" + "s3cr3tpass" + "@example.com/v1"
        raw = f"{win_path} | {win_slash} | {unc} | {lan} | {ip6} | {node} | {url_cred}"
        scrubbed, remaining = dex.opsec_scrub(raw)
        self.assertEqual(remaining, [])
        for forbidden in ("demo", "notes.md", "filesrv", lan, ip6, node, "s3cr3tpass"):
            self.assertNotIn(forbidden, scrubbed)

        cmd = ["python", "run.py", "--api-key=abc1234567890", "--api-key", "xyz9876543210", "--token-cmd=get-tok", "--url", url_cred]
        safe_cmd = dorch._sanitize_cmd_str(cmd)
        for forbidden in ("abc1234567890", "xyz9876543210", "get-tok", "s3cr3tpass"):
            self.assertNotIn(forbidden, safe_cmd)

    def test_state_json_dumps_safe_handles_non_finite(self) -> None:
        out = dstate._json_dumps_safe({"a": float("nan"), "b": float("inf"), "c": [float("-inf"), 1.5]})
        parsed = json.loads(out)
        self.assertEqual(parsed, {"a": None, "b": None, "c": [None, 1.5]})

    def test_child_env_override_does_not_leak_candidate_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = dcfg.RigRegistry(Path(td) / "rigs.json")
            store = dstate.DashboardStore(Path(td) / "state.db")
            try:
                orch = dorch.Orchestrator(reg, store, runs_root=Path(td) / "runs")
                rec = {"provider": "openai", "auth_mode": "api_key", "options": {"api_key_env": "OPENAI_API_KEY"}}
                rig = {"id": "openai-api", "api_key_env": "OPENAI_API_KEY"}
                fake_env = {
                    "OPENAI_API_KEY": "sk-" + "oai" + "1" * 20,
                    "ANTHROPIC_API_KEY": "sk-" + "ant-" + "2" * 20,
                    "OPENLLMS_BRIDGE_TOKEN": "bridge-" + "3" * 20,
                    "JUDGE_CUSTOM_KEY": "judge-" + "4" * 20,
                }
                with mock.patch.dict(os.environ, fake_env, clear=False):
                    env = orch._build_child_env(
                        rec, rig,
                        override_provider="local",
                        override_env_name="JUDGE_CUSTOM_KEY",
                        override_auth_mode="api_key",
                    )
                self.assertNotIn("OPENAI_API_KEY", env)
                self.assertNotIn("ANTHROPIC_API_KEY", env)
                self.assertNotIn("OPENLLMS_BRIDGE_TOKEN", env)
                self.assertEqual(env["OPENLLMS_API_KEY"], fake_env["JUDGE_CUSTOM_KEY"])
            finally:
                store.close()

    def test_omniscience_non_finite_and_tool_audit_leaks(self) -> None:
        with self.assertRaises(ValueError):
            fs.compute_aa_omniscience_index(float("nan"), 1.0)
        with self.assertRaises(ValueError):
            fs.compute_aa_omniscience_index(1.0, float("inf"))
        leaks = ta.check_leaks("bad <|DSML|function_calls> and <INVOKE name='foo'>")
        self.assertGreaterEqual(len(leaks), 2)

    def test_scorecard_rejects_bool_and_non_finite_c1_speeds(self) -> None:
        sc = fs.aggregate_artifacts(
            model="m", pack="p", machine="r",
            c1_doc={
                "workloads": {
                    "JSON": {"modes": {"off": {"median_tps": True}}},
                    "Code": {"modes": {"off": {"median_tps": float("nan")}}},
                }
            },
        )
        self.assertEqual(sc["speed"]["c1_off_tps"], {"JSON": None, "Code": None})
        self.assertIsNone(sc["speed"]["c1_off_median_tps"])


class TestWave3Graders(unittest.TestCase):
    def test_math_mcq_html_json_helpers(self) -> None:
        self.assertFalse(rt.math_answers_match("1 2", "12"))
        self.assertTrue(rt.math_answers_match(r"\frac{\sqrt{2}}{2}", r"\sqrt{2}/2"))
        self.assertTrue(rt.math_answers_match(r"\frac43", "4/3"))
        self.assertTrue(rt.math_answers_match(r"11\sqrt2", r"11\sqrt{2}"))
        self.assertTrue(rt.math_answers_match("(3, 4]", "(3,4]"))
        self.assertFalse(rt.math_answers_match("(3, 4]", "[3, 4)"))
        self.assertTrue(rt.math_answers_match(r"\{1, 2\}", r"\{1,2\}"))
        self.assertFalse(rt.math_answers_match(r"\{1, 2\}", "(1, 2)"))
        self.assertTrue(rt.math_answers_match(r"\$36", "36"))
        self.assertTrue(rt.math_answers_match(r"50\%", "0.5"))
        self.assertTrue(rt.math_answers_match(r"-\frac{2\pi}{3}", r"-2\pi/3"))
        self.assertFalse(rt.math_answers_match("1.4142", r"\sqrt{2}"))
        self.assertTrue(rt.math_answers_match(r"2\sqrt{3}", "3.4641016"))
        self.assertFalse(rt.math_answers_match("1)/2", "0.5"))

        self.assertEqual(rt.extract_mcq("**Answer:** B"), "B")
        self.assertIsNone(rt.extract_mcq("Answer: I need more information"))
        self.assertIsNone(rt.extract_mcq("Answer: A, B"))
        self.assertEqual(rt.extract_mcq("Jawabannya: D"), "D")
        self.assertEqual(rt.extract_mcq("Resposta: C"), "C")
        self.assertEqual(rt.extract_mcq(r"\boxed{\text{B}}"), "B")

        html_doc = "<!DOCTYPE html><html><body>ß</body></html>"
        self.assertEqual(rt.extract_html_document(html_doc), html_doc)
        self.assertIsNone(rt.extract_json_block("42"))
        self.assertEqual(rt.extract_json_block('{"ok": true}\n[1]'), {"ok": True})

    def test_strict_match_voxel_comments_and_standard_bench(self) -> None:
        self.assertFalse(up._strict_answer_match("5 mW", "5 MW"))
        self.assertFalse(up._strict_answer_match("Co", "CO"))
        self.assertTrue(up._strict_answer_match("hello", "HELLO"))

        code_only, comments = vc._strip_js_comments_and_strings("const x = 1; // THREE.WebGLRenderer new THREE.Scene()")
        self.assertNotIn("WebGLRenderer", code_only)
        self.assertTrue(any("WebGLRenderer" in cm for cm in comments))
        code_url, url_comments = vc._strip_js_comments_and_strings("const u = 'https://cdn.example.com/lib.js';")
        self.assertEqual(url_comments, [])
        self.assertIn("const u", code_url)

        p_big = sb.sign_test_two_sided(300, 300)
        self.assertTrue(0.0 <= p_big <= 1.0)
        degen = sb.check_degeneration("====\n" * 40 + "Good answer here with enough content to pass length checks cleanly.")
        self.assertEqual(degen["max_consec_line"], 0)
        self.assertEqual(degen["repeat16_ratio"], 0.0)
        self.assertTrue(degen["too_short"])
        self.assertIsNone(sb.extract_json('{"x": NaN}'))

        self.assertEqual(mg.cad_grade({"target": 0.005}, "0.00504")["status"], "pass")
        self.assertEqual(mg.cad_grade({"target": 0.005}, "0.00506")["status"], "wrong")
        self.assertEqual(mg.cad_grade({"target": 1.0}, "-1.0")["status"], "wrong")


class TestWave4BridgeCardsAndDashboard(unittest.TestCase):
    def test_cli_parsers_and_env_scrub(self) -> None:
        self.assertEqual(bridge._parse_gemini_output("Just text response"), ("Just text response", None, None))
        _, _, err = bridge._parse_gemini_output('warning\n{\n  "error": "rate limit"\n}')
        self.assertIn("rate limit", err or "")
        usage = bridge._extract_usage_from_gemini(
            {"stats": {"models": {"g": {"tokens": {"prompt": 10, "candidates": 5, "thoughts": 7}}}}}
        )
        self.assertEqual(
            usage,
            {
                "prompt_tokens": 10,
                "completion_tokens": 12,
                "total_tokens": 22,
                "completion_tokens_details": {"reasoning_tokens": 7},
            },
        )
        self.assertIsNotNone(bridge._parse_codex_output("plain non-json output")[2])

        with self.assertRaises(ValueError):
            bridge.build_cli_command("cli-claude", "--evil-flag")
        with mock.patch.object(bridge, "find_cli_binary", return_value="codex"):
            c_min = bridge.build_cli_command("cli-codex", "gpt-test", effort="minimal")
            c_max = bridge.build_cli_command("cli-codex", "gpt-test", effort="max")
        self.assertIn("model_reasoning_effort=low", c_min)
        self.assertIn("model_reasoning_effort=high", c_max)

        with mock.patch.dict(os.environ, {"OPENLLMS_BRIDGE_TOKEN": "tok", "OPENAI_API_KEY": "oai", "ANTHROPIC_API_KEY": "ant"}, clear=False):
            env_claude = bridge._build_cli_env("cli-claude")
            self.assertNotIn("OPENLLMS_BRIDGE_TOKEN", env_claude)
            self.assertNotIn("OPENAI_API_KEY", env_claude)
            self.assertNotIn("ANTHROPIC_API_KEY", env_claude)
            env_explicit = bridge._build_cli_env("cli-claude", api_key_env="ANTHROPIC_API_KEY")
            self.assertEqual(env_explicit.get("ANTHROPIC_API_KEY"), "ant")
            self.assertNotIn("OPENAI_API_KEY", env_explicit)

    def test_anthropic_bridge_defaults_thinking_replay_and_stop(self) -> None:
        seen_payloads: list[dict] = []

        class _FakeResp:
            def __init__(self, body: dict) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=None):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp({
                "model": "claude-test",
                "stop_reason": "pause_turn",
                "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "sig1"},
                    {"type": "redacted_thinking", "data": "abc"},
                    {"type": "text", "text": "partial"},
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            })

        st = bridge._BridgeState(mode="anthropic", token="t", default_model="claude-test", api_key="k" * 20)
        with mock.patch.object(bridge.urllib.request, "urlopen", side_effect=_fake_urlopen):
            code, resp = st.handle_anthropic({
                "messages": [{
                    "role": "assistant",
                    "reasoning_details": [
                        {"type": "thinking", "thinking": "prev", "signature": "sig0"},
                        {"type": "redacted_thinking", "data": "red0"},
                    ],
                    "content": "hello",
                }],
                "reasoning_effort": "low",
                "tools": [{"type": "invalid"}],
                "tool_choice": "none",
                "stop": ["", "END", ""],
            })
        self.assertEqual(code, 200)
        sent = seen_payloads[-1]
        self.assertEqual(sent["max_tokens"], 16384)
        self.assertEqual(sent["thinking"], {"type": "enabled", "budget_tokens": 2048})
        self.assertNotIn("tool_choice", sent)
        self.assertEqual(sent["stop_sequences"], ["END"])
        types_order = [b["type"] for b in sent["messages"][0]["content"]]
        self.assertEqual(types_order, ["thinking", "redacted_thinking", "text"])
        self.assertEqual(resp["choices"][0]["finish_reason"], "length")
        self.assertEqual(len(resp["choices"][0]["message"]["reasoning_details"]), 2)

        code_bad, _ = st.handle_anthropic({"messages": [{"role": "user", "content": "hi"}], "temperature": float("nan")})
        self.assertEqual(code_bad, 400)

    def test_vertex_compare_clear_and_query_url_and_non_ascii_auth(self) -> None:
        st = bridge._BridgeState(mode="google-vertex", token="secret", default_model="g", upstream_url="http://127.0.0.1:9999/v1?alt=json")
        st._adc_token = "tok-new"
        st._adc_expiry = 1e12
        st._invalidate_adc_token("tok-old")
        self.assertEqual(st._adc_token, "tok-new")
        st._invalidate_adc_token("tok-new")
        self.assertEqual(st._adc_token, "")

        seen_url: list[str] = []

        class _EmptyChoicesResp:
            def read(self) -> bytes:
                return json.dumps({"model": "g", "choices": []}).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=None):
            seen_url.append(req.full_url)
            return _EmptyChoicesResp()

        with (
            mock.patch.object(bridge, "resolve_api_key", return_value="tok-1"),
            mock.patch.object(bridge.urllib.request, "urlopen", side_effect=_fake_urlopen),
            bridge.BridgeHandle("google-vertex", default_model="g", upstream_url="http://127.0.0.1:9999/v1?alt=json") as (base_url, token),
        ):
            with httpx.Client(trust_env=False, timeout=10) as client:
                import socket
                from urllib.parse import urlparse

                parsed = urlparse(base_url)
                with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 80), timeout=5) as sock:
                    sock.sendall(
                        b"GET /v1/models HTTP/1.1\r\n"
                        b"Host: 127.0.0.1\r\n"
                        b"Authorization: Bearer \xe9\r\n"
                        b"Connection: close\r\n\r\n"
                    )
                    raw_resp = sock.recv(4096)
                self.assertTrue(raw_resp.startswith(b"HTTP/1.0 401") or raw_resp.startswith(b"HTTP/1.1 401"), raw_resp[:80])
                r_stream = client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"model": "g", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                self.assertEqual(r_stream.status_code, 502)
        self.assertEqual(seen_url[0], "http://127.0.0.1:9999/v1/chat/completions?alt=json")

    def test_retina_card_slate_gate_and_display_pct_validation(self) -> None:
        self.assertEqual(rrc._pill_cls(None), "slate")
        self.assertEqual(rrc._pill_cls(""), "slate")
        card = _make_valid_card_v3_1()
        self.assertEqual(rrc.validate_card_data(card), [])
        html = rrc.render_html(card)
        self.assertIn("VERIFICATION &amp; FIDELITY GATE", html)
        self.assertNotIn("ZERO-COMPROMISE VERIFICATION GATE", html)
        self.assertIn("st-muted", html)
        self.assertIn("tone-slate", html)

        card_bad = _make_valid_card_v3_1()
        card_bad["intelligence_column"]["pillars"][0]["display_pct"] = "Not run"
        errs = rrc.validate_card_data(card_bad)
        self.assertTrue(any("display_pct" in e for e in errs))

    def test_state_reconcile_queued_and_receipt_keys_uncapped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = dstate.DashboardStore(Path(td) / "state.db")
            try:
                store.create_run({
                    "id": "r-orph", "rig_id": "rig1", "provider": "local", "auth_mode": "none",
                    "transport": "http-v1", "model": "m", "pack": "p", "stages": ["s1", "s2"],
                    "status": "running", "run_dir": td,
                })
                store.upsert_stage("r-orph", "s1", status="running")
                recovered = store.reconcile_orphaned_runs()
                self.assertEqual(recovered, ["r-orph"])
                st_map = {s["stage"]: s["status"] for s in store.get_run("r-orph")["stage_progress"]}
                self.assertEqual(st_map, {"s1": "failed", "s2": "failed"})

                for i in range(505):
                    store.create_run({
                        "id": f"r-{i}", "rig_id": "rig1", "provider": "local", "auth_mode": "none",
                        "transport": "http-v1", "model": "m", "pack": "p", "stages": [],
                        "status": "done", "run_dir": td,
                        "summary": {"receipt_paths": {"f": f"results/f_{i}.json"}},
                    })
                keys = store.list_all_receipt_keys()
                self.assertGreaterEqual(len(keys), 505)
            finally:
                store.close()

    def test_orchestrator_iq_fast_validation_temp_and_import_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            reg = dcfg.RigRegistry(td_path / "rigs.json")
            reg.upsert_rig({"id": "cli-c", "label": "CLI", "kind": "cli_headless", "provider": "cli-claude", "auth_mode": "cli_headless"})
            reg.upsert_rig({"id": "cld-url", "label": "Cloud URL", "kind": "cloud_api", "provider": "openai", "auth_mode": "api_key", "base_url": "https://api.example.com/v1"})
            reg.upsert_rig({"id": "loc-1", "label": "Local 1", "kind": "local_rig", "provider": "local", "auth_mode": "none", "base_url": "http://127.0.0.1:8080/v1"})
            store = dstate.DashboardStore(td_path / "state.db")
            try:
                runs_root = td_path / "results" / "runs"
                orch = dorch.Orchestrator(reg, store, runs_root=runs_root)

                # Reject vision on cli_headless
                with self.assertRaises(ValueError):
                    orch._validate_run_spec({"rig_id": "cli-c", "model": "opus", "stages": ["mmmu_pro"]})
                # Reject local_only on cloud_api even with URL
                with self.assertRaises(ValueError):
                    orch._validate_run_spec({"rig_id": "cld-url", "model": "gpt-x", "stages": ["c1_5w"]})
                # Preserve iq_tier on subset of tier1_fast_quant & snapshot rig
                _, _, opts, _, _, _ = orch._validate_run_spec({
                    "rig_id": "loc-1", "model": "m", "preset": "tier1_fast_quant", "stages": ["iq_bfcl", "iq_bbeh"],
                })
                self.assertEqual(opts.get("iq_tier"), "fast")
                self.assertEqual(opts["_rig_snapshot"]["kind"], "local_rig")

                # Fast IQ maps bfcl -> bfcl_smoke; mixed non-fast forces tier 2
                cmd_fast, _ = dorch._build_iq_command(
                    "iq_subset", ["iq_bfcl", "iq_bbeh"],
                    {"provider": "local", "auth_mode": "none", "model": "m", "pack": "p", "options": {"iq_tier": "fast"}},
                    reg.get_rig("loc-1"), td_path, td_path / "p.jsonl",
                )
                self.assertIn("fast", cmd_fast)
                self.assertIn("bfcl_smoke,bbeh_extra_hard", cmd_fast)

                cmd_t2, _ = dorch._build_iq_command(
                    "iq_subset", ["iq_bfcl", "iq_aime"],
                    {"provider": "local", "auth_mode": "none", "model": "m", "pack": "p", "options": {"iq_tier": "fast"}},
                    reg.get_rig("loc-1"), td_path, td_path / "p.jsonl",
                )
                self.assertEqual(cmd_t2[cmd_t2.index("--tier") + 1], "2")

                # Omit --temperature when None for mac_bench and full_gambit
                cmd_mac, _ = dorch.build_stage_command(
                    "ifbench_all",
                    {"provider": "local", "auth_mode": "none", "model": "m", "pack": "p", "options": {"temperature": None}},
                    reg.get_rig("loc-1"), td_path, td_path / "p.jsonl",
                )
                self.assertNotIn("--temperature", cmd_mac)
                cmd_gam, _ = dorch.build_stage_command(
                    "math_500",
                    {"provider": "local", "auth_mode": "none", "model": "m", "pack": "p", "options": {"temperature": None}},
                    reg.get_rig("loc-1"), td_path, td_path / "p.jsonl",
                )
                self.assertNotIn("--temperature", cmd_gam)

                # Import skips runs_root, failed scorecards, empty IQ, and sanitizes receipt_paths
                res_root = td_path / "results"
                (runs_root / "run-x").mkdir(parents=True, exist_ok=True)
                good_sc = {
                    "schema": "openllms-frontier-scorecard/3.1",
                    "model": "m", "pack": "p", "machine": "loc-1",
                    "summary": {"headroom_v3_composite": 55.0},
                    "pillars": {"ifbench_all": {"score_pct": 55.0}},
                    "speed": {},
                    "receipt_paths": {"outside": str(td_path / "outside.json"), "inside": str(res_root / "ok.json")},
                }
                (runs_root / "run-x" / "sc_in_runs.json").write_text(json.dumps(good_sc), encoding="utf-8")
                bad_sc = dict(good_sc, status="failed")
                (res_root / "sc_failed.json").write_text(json.dumps(bad_sc), encoding="utf-8")
                (res_root / "sc_good.json").write_text(json.dumps(good_sc), encoding="utf-8")
                empty_iq = {"schema": "openllms-iq-standard/2", "summary": {"suite_status": "complete"}, "benchmarks": []}
                (res_root / "iq_empty.json").write_text(json.dumps(empty_iq), encoding="utf-8")

                imported = orch.import_existing_results(res_root, allowed_roots=(res_root,))
                self.assertEqual(len(imported), 1)
                rp = imported[0]["summary"]["receipt_paths"]
                self.assertNotIn("outside", rp)
                self.assertIn("inside", rp)
            finally:
                store.close()

    def test_exporter_nested_prefill_none_handling_and_compare_metadata(self) -> None:
        run = {
            "id": "r1", "model": "   ", "rig_id": "", "wave": "  ", "pack": "p1", "provider": "local",
            "transport": "http-v1", "auth_mode": "none", "status": "done",
            "options": {"effort": "high", "iq_tier": "fast", "fast_mode": True},
            "summary": {
                "scorecard_summary": {"dsml_leaks": None, "sample_errors": None},
                "pillars": {"ifbench_all": {"score_pct": 60.0}},
                "speed": {
                    "c1_off_tps": {"JSON": 100.0, "Code": True, "Prose": float("nan")},
                    "max_slo_concurrency": None,
                    "cliff_concurrency": None,
                    "prefill_depths": {
                        "off": {
                            "depths": [
                                {"depth_requested": 4096, "ok": True, "cold": {"prefill_tps": 12000.0, "ttft_s": 0.34}},
                                {"depth_requested": 131072, "ok": True, "cold": {"prefill_tps": 15000.0, "ttft_s": 8.7}},
                                {"depth_requested": 1024000, "ok": True, "cold": {"prefill_tps": 14000.0, "ttft_s": 73.1}},
                            ]
                        }
                    },
                },
            },
        }
        exp = dex.export_retina_card_json(run)
        pf = {row["depth"]: row["tok_s"] for row in exp["card"]["speed_column"]["prefill_ladder"]}
        self.assertEqual(pf["4K Cold"], "12000.00")
        self.assertEqual(pf["128K Cold"], "15000.00")
        self.assertEqual(pf["1M Cold"], "14000.00")
        self.assertEqual(exp["card"]["header"]["model"], "model")
        self.assertEqual(exp["card"]["engine_column"]["kernel_wins"][2]["metric"], "—")
        self.assertEqual(exp["validation_errors"], [])

        with tempfile.TemporaryDirectory() as td:
            store = dstate.DashboardStore(Path(td) / "state.db")
            try:
                store.create_run({
                    "id": "cmp1", "rig_id": "rig1", "provider": "local", "auth_mode": "none",
                    "transport": "http-v1", "model": "m", "pack": "p", "stages": [],
                    "status": "done", "run_dir": td, "options": run["options"], "summary": run["summary"],
                })
                lb = dorch.build_leaderboard(store)
                self.assertEqual(lb[0]["effort"], "high")
                self.assertEqual(lb[0]["iq_tier"], "fast")
                self.assertTrue(lb[0]["fast_mode"])
                code, cmp_doc = dsrv._compare_runs(store, "cmp1", "cmp1")
                self.assertEqual(code, 200)
                self.assertEqual(cmp_doc["reference"]["effort"], "high")
                self.assertEqual(cmp_doc["candidate"]["iq_tier"], "fast")
                self.assertTrue(cmp_doc["candidate"]["fast_mode"])
            finally:
                store.close()

    def test_windows_livebench_sigalrm_compat_shim(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only LiveBench SIGALRM shim check")
        import signal
        from benchmarks import iq_standard as iq_std

        with mock.patch.dict(os.environ, {"PYTHONPATH": ""}, clear=False):
            iq_std._configure_windows_livebench_compat()
            self.assertEqual(os.environ.get("OPENLLMS_WIN_SIGALRM_SHIM"), "1")
            parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
            self.assertIn(iq_std._WIN_COMPAT_SITE, parts)
        self.assertTrue(hasattr(signal, "SIGALRM"))
        self.assertIsNone(signal.signal(signal.SIGALRM, lambda *_: None))
        self.assertEqual(signal.alarm(5), 0)

    def test_tool_audit_c2_wrong_or_empty_calls_no_unbound_local(self) -> None:
        c1_ok = (200, {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}],
                },
            }],
        }, 0.05)
        c3_ok = (200, {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": '{"city": "Tokyo", "population_millions": 14, "is_capital": true}'},
            }],
        }, 0.05)
        c2_empty = (200, {"choices": [{"finish_reason": "stop", "message": {"content": "Tokyo is nice."}}]}, 0.05)
        c2_wrong = (200, {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}],
                },
            }],
        }, 0.05)

        for c2_resp in (c2_empty, c2_wrong):
            with mock.patch.object(ta, "http_json", side_effect=[c1_ok, c2_resp, c3_ok]):
                res = ta.test_c_forced_and_schema("http://127.0.0.1:0", "m")
            self.assertFalse(res["named"]["pass"])
            self.assertTrue(res["json_schema"]["pass"])
            self.assertFalse(res["pass"])

    def test_run_math_500_scores_text_rows_without_vision_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jsonl = Path(td) / "math_500_test.jsonl"
            jsonl.write_text(
                json.dumps({"unique_id": "m1", "problem": "1+1", "answer": "2"}) + "\n"
                + json.dumps({"unique_id": "m2", "problem": "2+2", "answer": "4"}) + "\n",
                encoding="utf-8",
            )

            class _StubMathClient:
                def effective_max_tokens(self, n: int) -> int:
                    return n

                def chat(self, msgs, max_tokens=1024, **kw):
                    return {"content": r"\boxed{2}", "finish_reason": "stop", "completion_tokens": 3, "leaks": 0}

            with (
                mock.patch.dict(up.GAMBIT_CATALOG["math_500"], {"fast_n": 2}),
                mock.patch.object(up, "download_cached", return_value=jsonl),
            ):
                res = up.run_math_500(_StubMathClient(), fast=True, cache_dir=Path(td))
            self.assertEqual(res["summary"]["state"], "scored")
            self.assertEqual(res["summary"]["n"], 2)
            self.assertEqual(res["summary"]["passed"], 1)
            self.assertEqual(res["summary"]["errors"], 0)

    def test_is_completed_gate_receipt_real_c1_and_tool_audit_schemas(self) -> None:
        c1_ok_partial = {
            "model": "m",
            "reps": 1,
            "workloads": {
                "Prose": {"valid_count": 0, "total_runs": 1, "modes": {"off": {"runs": [{"ok": True}]}}},
                "Chat": {"valid_count": 0, "total_runs": 1, "modes": {"off": {"runs": [{"ok": False}]}}},
            },
        }
        c1_all_dead = {
            "model": "m",
            "reps": 1,
            "workloads": {
                "Prose": {"valid_count": 0, "total_runs": 1, "modes": {"off": {"runs": [{"ok": False}]}}},
            },
        }
        self.assertTrue(dorch._is_completed_gate_receipt("c1_5w", c1_ok_partial)[0])
        self.assertFalse(dorch._is_completed_gate_receipt("c1_5w", c1_all_dead)[0])
        self.assertFalse(dorch._is_completed_gate_receipt("c1_5w", {"off": {"workloads": {}}})[0])

        ta_partial = {"summary": {"passed": 5, "total": 6}, "tests": {"A": {"pass": True}}}
        ta_dead = {"summary": {"passed": 0, "total": 6}, "tests": {"A": {"pass": False, "error": "HTTP 503"}}}
        self.assertTrue(dorch._is_completed_gate_receipt("tool_audit", ta_partial)[0])
        self.assertFalse(dorch._is_completed_gate_receipt("tool_audit", ta_dead)[0])


if __name__ == "__main__":
    unittest.main()
