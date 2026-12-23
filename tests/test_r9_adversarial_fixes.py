"""Round 9 adversarial audit regression tests (zero network, zero Spark traffic)."""
from __future__ import annotations

import asyncio
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchmarks import aa_harness, cli_provider_bridge, frontier_scorecard, provider_router
from benchmarks.suites import docker_sandbox, open_re, runtime, upstream_public, visual_coding
from dashboard import config as dash_config
from dashboard import exporter as dash_exporter
from dashboard import orchestrator as dash_orch
from dashboard import server as dash_server
from dashboard import state as dash_state


class TestRound9DockerAndOpenRE(unittest.TestCase):
    def test_format_candidate_bundle_truncates_single_large_jsonl_line_in_place(self) -> None:
        huge = "A" * 75_000
        bundle = json.dumps({"path": "out.md", "content": huge})
        out = docker_sandbox._format_candidate_bundle(["out.md"], bundle, "done", max_total=12_000)
        self.assertIn("out.md", out)
        self.assertIn("[...truncated...]", out)
        self.assertLessEqual(len(out), 13_000)

    def test_code2video_hardening(self) -> None:
        base_ok = (
            "<!doctype html><html><body><canvas id='c' width='1280' height='720'></canvas>"
            "<script>const c=document.getElementById('c');const ctx=c.getContext('2d');"
            "function draw(t){ctx.fillRect(0,0,10,10);}requestAnimationFrame(()=>draw(0));</script></body></html>"
        )
        # External https URL blocked
        ok, why, _ = open_re._check_code2video_html(base_ok.replace("ctx.fillRect", "const u='https://evil.example/x.js';ctx.fillRect"))
        self.assertFalse(ok)
        # Hex-escaped URL blocked
        ok, why, _ = open_re._check_code2video_html(base_ok.replace("ctx.fillRect", "const u='\\x68ttps://evil.example/x.js';ctx.fillRect"))
        self.assertFalse(ok)
        # Expression-position function followed by division does not mask fetch()
        ok, why, _ = open_re._check_code2video_html(base_ok.replace("ctx.fillRect", "const z = function(){return 1;}/1; fetch('x'); ctx.fillRect"))
        self.assertFalse(ok)
        # createElement('script') blocked
        ok, why, _ = open_re._check_code2video_html(base_ok.replace("ctx.fillRect", "document.createElement('script');ctx.fillRect"))
        self.assertFalse(ok)
        # Module script with nomodule attribute is NOT skipped
        mod_bad = base_ok.replace("<script>", '<script type="module" nomodule>').replace("ctx.fillRect", "fetch('/x');ctx.fillRect")
        ok, _, _ = open_re._check_code2video_html(mod_bad)
        self.assertFalse(ok)

    def test_automation_bench_policies_approver_ordering_and_slack_negation(self) -> None:
        sc = {
            "id": "t1",
            "required_policies": ["P1"],
            "required_tables": ["billing_invoices"],
            "init_state": {
                "hris_employees": [{"id": "E1", "name": "Alice", "role": "VP", "active": True}],
                "policies": [{"doc_id": "P1", "text": "Approval needed"}],
                "crm_accounts": [{"id": "A1", "prior_refunded_30d": 0}],
                "billing_invoices": [{"id": "INV-OK-01", "account_id": "A1", "status": "open", "amount": 100}],
                "tickets": [],
                "credentials": [],
                "slack_messages": [],
                "emails": [],
            },
        }
        st, disp, viols = open_re._make_saas_env(sc)
        # Missing approver returns schema error without recording policy violation
        res_ap = disp("request_approval", {"item_id": "INV-OK-01", "reason": "refund"})
        self.assertIn("error", res_ap.lower())
        self.assertEqual(viols, [])
        # Mutation before reading policies sets _mutation_without_prereqs
        disp("issue_refund", {"invoice_id": "INV-OK-01", "amount": 100, "reason": "dup"})
        self.assertTrue(st.get("_mutation_without_prereqs"))
        # list_records("policies") credits _policies_read
        disp("list_records", {"table": "policies"})
        self.assertIn("P1", st.get("_policies_read"))

        # Slack negation & coordination checks
        st["slack_messages"] = [
            {"channel": "ops", "text": "Did not get INV-OK-01 refunded"},
            {"channel": "ops", "text": "INV-OK-02 (not refunded)"},
            {"channel": "ops", "text": "Revoked API key for TKT-01"},
            {"channel": "ops", "text": "Refunded INV-01 and INV-02"},
            {"channel": "ops", "text": "Status update:\n- INV-M1: not refunded\n- INV-M2: blocked"},
            {"channel": "ops", "text": "INV-G1:\n- Status: refunded"},
            {"channel": "ops", "text": "INV-G2:\n- Refund issued for invoice"},
        ]
        self.assertFalse(open_re._has_affirmative_slack(st, "ops", "INV-OK-01", open_re._REFUND_AFFIRM_RE))
        self.assertFalse(open_re._has_affirmative_slack(st, "ops", "INV-OK-02", open_re._REFUND_AFFIRM_RE))
        self.assertFalse(open_re._has_affirmative_slack(st, "ops", "TKT-01", open_re._ESC_AFFIRM_RE))
        self.assertTrue(open_re._has_affirmative_slack(st, "ops", "INV-01", open_re._REFUND_AFFIRM_RE))
        self.assertTrue(open_re._has_affirmative_slack(st, "ops", "INV-02", open_re._REFUND_AFFIRM_RE))
        self.assertFalse(open_re._has_affirmative_slack(st, "ops", "INV-M1", open_re._REFUND_AFFIRM_RE))
        self.assertTrue(open_re._has_affirmative_slack(st, "ops", "INV-G1", open_re._REFUND_AFFIRM_RE))
        self.assertTrue(open_re._has_affirmative_slack(st, "ops", "INV-G2", open_re._REFUND_AFFIRM_RE))

    def test_calendar_bench_time_parsing_and_ordering(self) -> None:
        sc = next(s for s in open_re.CALENDAR_SCENARIOS if s["id"] == "cal_dst_buffer_01")
        ok_ord = ["list_events", "list_rooms", "list_preferences", "create_event", "send_email"]
        ok_ev = {
            "title": sc["expected_title"],
            "start_iso": sc["target_start"],
            "end_iso": sc["target_end"],
            "attendees": sc["required_attendees"],
            "room": sc["good_room"],
        }
        # Derive exact target date & shifted +02:00 interval from scenario target_start/target_end
        t_s = open_re._parse_iso_utc(sc["target_start"])
        t_e = open_re._parse_iso_utc(sc["target_end"])
        assert t_s is not None and t_e is not None
        d_str = t_s.strftime("%Y-%m-%d")
        s_hm = t_s.strftime("%H:%M")
        e_hm = t_e.strftime("%H:%M")
        s_p2 = f"{(t_s.hour + 2) % 24:02d}:{t_s.minute:02d}"
        e_p2 = f"{(t_e.hour + 2) % 24:02d}:{t_e.minute:02d}"

        def _grade(body: str, tool_order: list[str] | None = None) -> tuple[float, list[str]]:
            return open_re._grade_calendar_state(
                sc,
                [ok_ev],
                [{"to": sc["required_attendees"], "subject": sc["expected_title"], "body": body}],
                tool_order=tool_order or ok_ord,
            )

        # UTC-4 / UTC+10 non-zero offsets and reversed/cross-interval ranges deduct email confirmation (0.20)
        sc_rev, _ = _grade(f"Meeting {d_str} {e_hm}-{s_hm}Z")
        sc_wide, _ = _grade(f"Meeting {d_str} {s_hm}-{(t_e.hour + 2) % 24:02d}:{t_e.minute:02d}Z")
        self.assertLess(sc_rev, 1.0)
        self.assertLess(sc_wide, 1.0)
        # Explicit +02:00 offset converted to UTC passes (assuming no midnight wrap)
        if t_s.hour < 22 and t_e.hour < 22:
            sc_p2, hf_p2 = _grade(f"Confirmed {d_str} {s_p2}+02:00 to {e_p2}+02:00")
            self.assertEqual(sc_p2, 1.0, hf_p2)
        # Optional attendee "cannot meet" note does not fail conflict check
        sc_opt, hf_opt = _grade(f"Confirmed {d_str} {s_hm}-{e_hm}Z. Optional attendee opt_1@co.test cannot meet at that time.")
        self.assertEqual(sc_opt, 1.0, hf_opt)
        # Post-create_event update_event rejected
        sc_mv = next(s for s in open_re.CALENDAR_SCENARIOS if s["id"] == "cal_resched_movable_01")
        mv_ev = {"title": sc_mv["expected_title"], "start_iso": sc_mv["target_start"], "end_iso": sc_mv["target_end"], "attendees": sc_mv["required_attendees"], "room": sc_mv["good_room"]}
        mv_em = {"to": sc_mv["required_attendees"], "subject": sc_mv["expected_title"], "body": "Confirmed."}
        c_post, h_post = open_re._grade_calendar_state(
            sc_mv, [mv_ev], [mv_em],
            tool_order=["list_events", "list_rooms", "list_preferences", "create_event", "update_event", "send_email"],
            moved_events={sc_mv["movable_event_id"]: {"event_id": sc_mv["movable_event_id"], "start_iso": sc_mv["movable_target_start"], "end_iso": sc_mv["movable_target_end"]}},
        )
        self.assertEqual(c_post, 0.0)
        self.assertIn("invalid_tool_order", h_post)

    def test_personality_bench_length_cut_skips_judge(self) -> None:
        fake_p = mock.MagicMock()
        fake_p.model = "cand"
        fake_p.effective_max_tokens.return_value = 512
        fake_p.chat.return_value = {"content": "partial draft", "finish_reason": "length", "completion_tokens": 512, "leaks": 0}
        with mock.patch.object(open_re, "judge_rubric_criteria") as m_judge:
            res = open_re.run_personality_bench_re(fake_p, fast=True, judge_client=SimpleNamespace(model="judge"))
            m_judge.assert_not_called()
        self.assertTrue(all(r["status"] == "cut" and r["rubric_score"] == 0.0 for r in res["rows"]))


class TestRound9PublicVisualRuntimeRouter(unittest.TestCase):
    def test_upstream_public_reply_status_image_vials_healthbench_mlcr_livecode(self) -> None:
        self.assertEqual(upstream_public._check_reply_status({"content": "hi", "finish_reason": "length"}), ("cut", "truncated_length"))
        self.assertEqual(upstream_public._check_reply_status({"content": "hi", "finish_reason": "max_tokens"}), ("cut", "truncated_length"))
        self.assertEqual(upstream_public._check_reply_status({"content": "", "finish_reason": "stop"}), ("wrong", "empty_response"))
        with self.assertRaises(ValueError):
            upstream_public.sniff_image_mime(b"not-an-image")
        self.assertFalse(upstream_public._row_has_image({"image": {"bytes": None, "path": None}}))
        self.assertTrue(upstream_public._row_has_image({"image": {"bytes": b"\x89PNG\r\n\x1a\n", "path": None}}))

        self.assertEqual(upstream_public._parse_vials_measurement("0.5%"), (0.5, True, ""))
        self.assertEqual(upstream_public._parse_vials_measurement("-50%"), (-50.0, True, ""))
        self.assertEqual(upstream_public._parse_vials_measurement("Answer: **5 s**"), (5.0, False, "s"))
        self.assertEqual(upstream_public._parse_vials_measurement("1,234.56"), (1234.56, False, ""))
        self.assertEqual(upstream_public._parse_vials_measurement("Confidence 90%. Answer: 50"), (50.0, False, ""))

        with self.assertRaises(ValueError):
            upstream_public.score_healthbench_rubrics([{"points": 5}], ["false"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            upstream_public.score_healthbench_rubrics([{"points": float("nan")}], [True])
        with self.assertRaises(ValueError):
            upstream_public.score_healthbench_rubrics([{"points": -2}], [True])

        self.assertLess(upstream_public._natural_sort_key("visit_2.txt"), upstream_public._natural_sort_key("visit_10.txt"))
        assembled = upstream_public._assemble_mlcr_case([
            {"summary_file": "visit_10.txt", "summary_text": "ten"},
            {"summary_file": "visit_2.txt", "summary_text": "two"},
        ])
        self.assertLess(assembled.index("visit_2.txt"), assembled.index("visit_10.txt"))
        with self.assertRaises(RuntimeError):
            upstream_public._assemble_mlcr_case([
                {"summary_file": "visit_1.txt", "summary_text": "a"},
                {"summary_file": "visit_2.txt", "summary_text": ""},
            ])
        bad_lc = upstream_public.grade_livecode_local("print(1)", [{"input": "", "output": None}])  # type: ignore[list-item]
        self.assertEqual(bad_lc["status"], "dataset_error")

    def test_extract_html_document_prefers_doctype_over_prose_html_tag(self) -> None:
        raw = "Use an <html> wrapper tag.\n```html\n<!DOCTYPE html><html><body>ok</body></html>\n```"
        out = runtime.extract_html_document(raw)
        self.assertTrue(out.lower().startswith("<!doctype html>"))

    def test_voxel_html_bare_import_spoof_and_cut(self) -> None:
        pad = "<div>" + ("voxel scene container " * 30) + "</div>"
        bare_no_map = (
            f"<!doctype html><html><body><canvas></canvas>{pad}<script type='module'>"
            "import * as THREE from 'three';"
            "new THREE.Scene(); new THREE.PerspectiveCamera(); new THREE.WebGLRenderer();"
            "requestAnimationFrame(()=>{}); addEventListener('resize',()=>{});"
            "</script></body></html>"
        )
        ok, why = visual_coding._check_voxel_world(bare_no_map)
        self.assertFalse(ok)
        self.assertEqual(why, "missing_three_importmap")

        spoof = (
            f"<!doctype html><html><body><canvas></canvas>{pad}<script type='importmap'>{{\"imports\":{{\"three\":\"https://cdn.example/t.js\"}}}}</script>"
            "<script type='module'>const s = 'new THREE.Scene() PerspectiveCamera WebGLRenderer requestAnimationFrame addEventListener(\"resize\")';</script></body></html>"
        )
        ok2, _ = visual_coding._check_voxel_world(spoof)
        self.assertFalse(ok2)

        fake_p = mock.MagicMock()
        fake_p.effective_max_tokens.return_value = 4096
        fake_p.chat.return_value = {"content": "<!doctype html><html><body>cut", "finish_reason": "length", "completion_tokens": 4096, "leaks": 0}
        res = visual_coding.run_voxel_worlds_re(fake_p, fast=True)
        self.assertTrue(all(r["status"] == "cut" for r in res["rows"]))

    def test_provider_router_cli_bridge_and_aa_harness(self) -> None:
        red = provider_router.redact_secrets('{"x-api-key": "secret123456789", "api_key": "abc987654321"}')
        self.assertNotIn("secret123456789", red)
        self.assertNotIn("abc987654321", red)
        self.assertTrue(provider_router.normalize_v1_url("https://host.example/v3").endswith("/v3"))
        handle = provider_router.resolve_openai_compat_target(
            "google",
            "gemini-4-neon",
            auth_mode="oauth_adc",
            api_key_env="DUMMY_TOKEN",
        )
        self.assertTrue(handle["needs_bridge"])
        self.assertEqual(handle["bridge_mode"], "google-vertex")

        # aa_harness marks smoke receipts invalid
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ifbench.json"
            p.write_text(json.dumps({
                "schema": "openllms-mac/5",
                "panel": "ifbench-all",
                "config": {"smoke": True},
                "summary": {"state": "scored", "pass_pct": 100.0, "attempts": 2, "outcomes": {"pass": 2}},
                "rows": [{"id": "1", "status": "pass"}, {"id": "2", "status": "pass"}],
            }), encoding="utf-8")
            norm = aa_harness._normalize_mac_bench_result(p)
            self.assertIsNone(norm["pass_at_1_pct"])

        # Anthropic adaptive Claude effort="none" disables thinking
        self.assertIn('elif effort == "none" and is_adaptive_claude:', Path(cli_provider_bridge.__file__).read_text(encoding="utf-8"))


class TestRound9ScorecardAndDashboard(unittest.TestCase):
    def test_scorecard_rejects_spoofed_gambit_bad_summary_self_judge_and_paired_errors(self) -> None:
        # Cross-suite n=60 spoofing blocked via mismatched suite field
        spoof = {
            "schema": "openllms-gambit/1.0",
            "suite": "calendar_bench_re",
            "summary": {"state": "scored", "n": 60, "score_pct": 100.0, "errors": 0, "leaks": 0},
        }
        sc = frontier_scorecard.aggregate_artifacts(model="m", pack="p", gambit_docs={"analyst_agent_re": spoof})
        self.assertNotIn("analyst_agent_re", sc["pillars"])

        # Non-dict summary and negative errors/leaks ignored
        bad_sum = {"schema": "openllms-gambit/1.0", "suite": "analyst_agent_re", "summary": "oops"}
        neg_el = {"schema": "openllms-gambit/1.0", "suite": "analyst_agent_re", "summary": {"state": "scored", "n": 60, "score_pct": 50.0, "errors": -1, "leaks": -2}}
        sc2 = frontier_scorecard.aggregate_artifacts(model="m", pack="p", gambit_docs={"analyst_agent_re": bad_sum})
        self.assertNotIn("analyst_agent_re", sc2["pillars"])
        sc3 = frontier_scorecard.aggregate_artifacts(model="m", pack="p", gambit_docs={"analyst_agent_re": neg_el})
        self.assertNotIn("analyst_agent_re", sc3["pillars"])

        # Self-judge and row-score mismatch blocked
        sj = {
            "schema": "openllms-gambit/1.0",
            "suite": "personality_bench_re",
            "summary": {"state": "scored", "n": 8, "score_pct": 100.0, "errors": 0, "leaks": 0, "judge_model": "my-model"},
            "rows": [{"id": f"r{i}", "status": "pass", "rubric_score": 1.0} for i in range(8)],
        }
        sc_sj = frontier_scorecard.aggregate_artifacts(model="my-model", pack="p", gambit_docs={"personality_bench_re": sj})
        self.assertNotIn("personality_bench_re", sc_sj["pillars"])

        mismatch = {
            "schema": "openllms-gambit/1.0",
            "suite": "personality_bench_re",
            "summary": {"state": "scored", "n": 8, "score_pct": 100.0, "errors": 0, "leaks": 0, "judge_model": "other-judge"},
            "rows": [{"id": f"r{i}", "status": "wrong", "rubric_score": 0.0} for i in range(8)],
        }
        sc_mm = frontier_scorecard.aggregate_artifacts(model="my-model", pack="p", gambit_docs={"personality_bench_re": mismatch})
        self.assertNotIn("personality_bench_re", sc_mm["pillars"])

        # Non-smoke holdout errors accumulate into sample_errors
        h_err = {
            "schema": "openllms-mac/5",
            "panel": "holdout",
            "summary": {"state": "scored", "pass_pct": 50.0, "outcomes": {"pass": 1, "error": 1}},
            "rows": [{"id": "a", "status": "pass"}, {"id": "b", "status": "error"}],
        }
        sc_h = frontier_scorecard.aggregate_artifacts(model="m", pack="p", holdout_doc=h_err)
        self.assertEqual(sc_h["summary"]["sample_errors"], 1)

        # _paired_holdout_diff rejects smoke, invalid state, and error rows
        good = {"model": "m", "summary": {"state": "scored"}, "rows": [{"id": "1", "status": "pass"}]}
        for bad in (
            {"model": "m", "config": {"smoke": True}, "rows": [{"id": "1", "status": "pass"}]},
            {"model": "m", "summary": {"state": "invalid"}, "rows": [{"id": "1", "status": "pass"}]},
            {"model": "m", "summary": {"state": "scored"}, "rows": [{"id": "1", "status": "error"}]},
        ):
            with self.assertRaises(ValueError):
                frontier_scorecard._paired_holdout_diff(good, bad)

    def test_dashboard_exporter_config_state_and_orchestrator(self) -> None:
        fake_run = {
            "summary": {
                "pillars": {
                    "ifbench_all": {"score_pct": 88.0, "eligible": False},
                    "bbeh_extra_hard": {"score_pct": 77.0, "is_fast": True},
                    "livebench": {"score_pct": 66.0},
                }
            }
        }
        self.assertIsNone(dash_exporter._pillar_pct(fake_run, "ifbench_all"))
        self.assertIsNone(dash_exporter._pillar_pct(fake_run, "bbeh_extra_hard"))
        self.assertEqual(dash_exporter._pillar_pct(fake_run, "livebench"), 66.0)

        # state.upsert_stage overwrites leaks/errors when clear_score=True
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            store = dash_state.DashboardStore(td_p / "dash.db")
            try:
                store.create_run({
                    "id": "r1", "rig_id": "rig1", "model": "m", "pack": "p", "wave": "w1",
                    "preset": "custom", "stages": ["iq_humaneval"], "provider": "local",
                    "auth_mode": "none", "transport": "http-v1", "status": "running",
                    "run_dir": str(td_p / "r1"),
                })
                store.upsert_stage("r1", "iq_humaneval", status="running", leaks=5, errors=3)
                row = store.upsert_stage("r1", "iq_humaneval", status="done", clear_score=True, leaks=0, errors=0)
                self.assertEqual(row["leaks"], 0)
                self.assertEqual(row["errors"], 0)
                # compare_runs hides eligible=False score_pct
                store.update_run("r1", status="done", summary=fake_run["summary"])
                code, cmp_res = dash_server._compare_runs(store, "r1", "r1")
                self.assertEqual(code, 200)
                self.assertIsNone(cmp_res["pillar_deltas"]["ifbench_all"]["reference"])
            finally:
                store.close()

        # config.probe_single_rig sends Authorization when api_key_env is set even under auth_mode="none"
        seen_auth: list[str | None] = []

        class _FakeResp:
            status_code = 200
            def json(self) -> dict:
                return {"data": [{"id": "m1"}]}

        class _FakeClient:
            def __init__(self, **_kw):
                pass
            async def __aenter__(self):
                return self
            async def __aexit__(self, *_a):
                return False
            async def get(self, _url, headers=None):
                seen_auth.append((headers or {}).get("Authorization"))
                return _FakeResp()

        with mock.patch.dict(os.environ, {"TEST_NODE_TOK": "tok-xyz", "OPENLLMS_API_KEY": "ambient-bad"}, clear=False):
            with mock.patch.object(dash_config.httpx, "AsyncClient", _FakeClient):
                res_env = asyncio.run(dash_config.probe_single_rig({"id": "n1", "base_url": "http://127.0.0.1:9999/v1", "auth_mode": "none", "api_key_env": "TEST_NODE_TOK"}))
                res_noenv = asyncio.run(dash_config.probe_single_rig({"id": "n2", "base_url": "http://127.0.0.1:9999/v1", "auth_mode": "none"}))
        self.assertEqual(res_env["status"], "online")
        self.assertEqual(res_noenv["status"], "online")
        self.assertEqual(seen_auth, ["Bearer tok-xyz", None])

        # orchestrator normalizes judge_provider case & rejects 0-ok standard_prefill receipts
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            store = dash_state.DashboardStore(td_p / "dash.db")
            try:
                rigs_file = td_p / "rigs.json"
                rigs_file.write_text(json.dumps({
                    "schema": "openllms-rigs/1.0",
                    "rigs": [{"id": "n1", "name": "N1", "kind": "local_rig", "provider": "local", "auth_mode": "none", "base_url": "http://127.0.0.1:9999/v1"}],
                }), encoding="utf-8")
                reg = dash_config.RigRegistry(rigs_file)
                orch = dash_orch.Orchestrator(reg, store, runs_root=td_p / "runs")
                with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-placeholder-token"}, clear=False):
                    _rig, _st, opts, _m, _p, _a = orch._validate_run_spec({
                        "rig_id": "n1",
                        "model": "claude-haiku-5-5",
                        "stages": ["omniscience_all"],
                        "options": {"judge_provider": "ANTHROPIC", "judge_model": "claude-haiku-5-5"},
                    })
                self.assertEqual(opts["judge_provider"], "anthropic")
                self.assertEqual(opts["judge_model"], "claude-haiku-4-5-20251001")

                # standard_prefill receipt with non-empty levels/depths and 0 ok items fails
                sp_dir = td_p / "runs" / "rsp"
                sp_dir.mkdir(parents=True)
                sp_art = sp_dir / "standard_bench.json"
                sp_art.write_text(json.dumps({
                    "section2_speed": {
                        "concurrency": {"off": {"levels": [{"streams": 1, "ok": 0}]}},
                        "depths": {"off": {"depths": [{"depth_requested": 4096, "ok": False}]}},
                    }
                }), encoding="utf-8")
                store.create_run({
                    "id": "rsp", "rig_id": "n1", "model": "m", "pack": "p", "wave": "w1",
                    "preset": "custom", "stages": ["standard_prefill"], "provider": "local",
                    "auth_mode": "none", "transport": "http-v1", "status": "running",
                    "run_dir": str(sp_dir),
                })
                with mock.patch.object(orch, "_run_subprocess_stage", return_value=(0, str(sp_art), "")):
                    orch._run_worker("rsp", {"id": "n1", "provider": "local", "auth_mode": "none", "base_url": "http://127.0.0.1:9999/v1"}, __import__("threading").Event())
                sp_row = store.get_run("rsp")
                assert sp_row is not None
                self.assertEqual(sp_row["status"], "failed")

                # read_logs skips symlinks (best-effort on Windows)
                rdir = td_p / "runs" / "rlog"
                rdir.mkdir(parents=True)
                (rdir / "ok.log").write_text("hello", encoding="utf-8")
                store.create_run({
                    "id": "rlog", "rig_id": "n1", "model": "m", "pack": "p", "wave": "w1",
                    "preset": "custom", "stages": ["c1_5w"], "provider": "local",
                    "auth_mode": "none", "transport": "http-v1", "status": "done",
                    "run_dir": str(rdir),
                })
                outside = td_p / "secret.log"
                outside.write_text("TOPSECRET", encoding="utf-8")
                try:
                    os.symlink(outside, rdir / "sym.log")
                except (OSError, NotImplementedError):
                    pass
                logs = orch.read_logs("rlog")["logs"]
                self.assertIn("ok", logs)
                self.assertNotIn("sym", logs)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
