"""Offline tests for the clean 8-suite zero-Docker Full Gambit, graders, scorecard v3.1, and 28-stage Dashboard."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.cli_provider_bridge import build_cli_command
from benchmarks.frontier_scorecard import aggregate_artifacts
from benchmarks.suites import GAMBIT_CATALOG, get_self_checks
from benchmarks.suites.runtime import (
    extract_boxed,
    extract_html_document,
    extract_json_block,
    extract_mcq,
    math_answers_match,
    run_isolated_python,
    run_parallel,
    summarize_rows,
)
from benchmarks.suites.upstream_public import (
    _build_vision_messages,
    _eval_math_500_row,
    grade_livecode_local,
    run_hle_diamond,
)
from benchmarks.suites.visual_coding import VOXEL_WORLD_TASKS, run_voxel_worlds_re
from dashboard.orchestrator import STAGES, build_stage_command
from dashboard.server import DashboardServerHandle


class TestFullGambitRuntimeAndSuites(unittest.TestCase):
    def test_all_11_self_checks_pass_oracle_and_negative_control(self) -> None:
        checks = get_self_checks()
        self.assertEqual(
            sorted(checks.keys()),
            [
                "aa_3d_re",
                "analyst_agent_re",
                "automation_bench_re",
                "browser_cua_re",
                "calendar_bench_re",
                "code2video_re",
                "cyan_spaceport_3d",
                "docker_workspace_extractors",
                "healthbench_rubric",
                "livecode_local",
                "math_grader",
                "mcq_json_vision_parsers",
                "mlcr_aa_assembly",
                "screenspot_pro",
                "swebench_verified_docker",
                "voxel_worlds_re",
            ],
        )
        for sid, fn in sorted(checks.items()):
            pos, neg = fn()
            self.assertTrue(pos, f"Oracle failed for {sid}")
            self.assertTrue(neg, f"Negative control falsely passed for {sid}")

    def test_math_mcq_json_and_summarize_fixes(self) -> None:
        self.assertEqual(extract_boxed("First \\boxed{1}, final \\boxed{\\frac{3}{4}}"), "\\frac{3}{4}")
        self.assertEqual(extract_boxed("Answer: \\boxed 5"), "5")
        self.assertTrue(math_answers_match("\\frac{3}{4}", "0.75"))
        self.assertTrue(math_answers_match("-\\frac{1}{2}", "-0.5"))
        self.assertTrue(math_answers_match("(1, 2)", "(1,2)"))
        self.assertFalse(math_answers_match("(1, 2)", "(2, 1)"))
        self.assertTrue(math_answers_match("1,234", "1234"))
        self.assertTrue(math_answers_match("45^\\circ", "45"))
        self.assertTrue(math_answers_match("2\\sqrt{3}", "3.4641016"))
        self.assertTrue(_eval_math_500_row({"answer": "42"}, "Final: \\boxed{42}"))

        self.assertEqual(extract_mcq("Reasoning...\nThe answer is G."), "G")
        self.assertEqual(extract_mcq("La respuesta es D"), "D")
        self.assertEqual(extract_json_block('Draft {"a": 1}\nFinal {"a": 2, "ok": true}'), {"a": 2, "ok": True})

        invalid = summarize_rows(
            "math_500",
            [{"status": "pass"}, {"status": "error"}],
            1.5,
            meta=GAMBIT_CATALOG["math_500"],
        )
        self.assertEqual(invalid["summary"]["state"], "invalid")
        self.assertIsNone(invalid["summary"]["score_pct"])
        self.assertEqual(invalid["summary"]["scored_n"], 1)

    def test_isolated_python_and_livecode_local(self) -> None:
        res_to = run_isolated_python("while True: pass", timeout_s=0.4)
        self.assertFalse(res_to["ok"])
        self.assertEqual(res_to["status"], "timeout")

        cases = [{"input": "2 3\n", "output": "5\n"}, {"input": "10 20\n", "output": "30\n"}]
        good = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
        self.assertEqual(grade_livecode_local(good, cases)["status"], "pass")
        self.assertEqual(grade_livecode_local("print(0)", cases)["status"], "wrong")
        self.assertEqual(grade_livecode_local("def broken(:", cases)["status"], "compile_error")

    def test_vision_message_and_hle_token_guard(self) -> None:
        msgs = _build_vision_messages("Describe", [b"\x89PNG\r\n\x1a\nbytes"])
        self.assertEqual(msgs[0]["content"][1]["type"], "image_url")
        self.assertTrue(msgs[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
            with self.assertRaises(RuntimeError) as ctx:
                run_hle_diamond(mock.MagicMock(), cache_dir=Path(tempfile.gettempdir()))
            self.assertIn("HF_TOKEN", str(ctx.exception))

    def test_scorecard_v3_1_separates_upstream_and_reconstructed(self) -> None:
        gambit_docs = {
            "math_500": {"schema": "openllms-gambit/1.0", "name": "MATH-500", "family": "Math & Science", "provenance": "upstream_public", "diagnostic_trait": False, "summary": {"state": "scored", "n": 100, "score_pct": 80.0, "leaks": 0}},
            "livecode_local": {"schema": "openllms-gambit/1.0", "name": "LiveCodeBench", "family": "Coding & Terminal", "provenance": "local_sandbox_public", "diagnostic_trait": False, "summary": {"state": "scored", "n": 40, "score_pct": 60.0, "leaks": 0}},
            "voxel_worlds_re": {"schema": "openllms-gambit/1.0", "name": "Voxel Worlds", "family": "Visual Coding & 3D", "provenance": "open_reconstructed", "diagnostic_trait": False, "summary": {"state": "scored", "n": 8, "score_pct": 75.0, "leaks": 0}},
        }
        sc = aggregate_artifacts(model="m", pack="p", gambit_docs=gambit_docs)
        self.assertEqual(sc["schema"], "openllms-frontier-scorecard/3.1")
        self.assertEqual(sc["summary"]["gambit_upstream_composite"], 70.0)
        self.assertEqual(sc["summary"]["gambit_reconstructed_composite"], 75.0)
        self.assertEqual(sc["summary"]["family_scores"]["Math & Science"], 80.0)
        self.assertNotIn("Visual Coding & 3D", sc["summary"]["family_scores"])
        self.assertEqual(sc["summary"]["family_scores_reconstructed"]["Visual Coding & 3D"], 75.0)

    def test_dashboard_exposes_46_atomic_zero_overlap_stages_with_docker_and_open_re(self) -> None:
        self.assertEqual(len(GAMBIT_CATALOG), 23)
        self.assertEqual(len(STAGES), 47)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with DashboardServerHandle(
                rigs_path=tmp / "rigs.json",
                dotenv_path=tmp / ".env",
                db_path=tmp / "state.db",
                runs_root=tmp / "runs",
            ) as base_url, httpx.Client(base_url=base_url, trust_env=False, timeout=10.0) as client:
                data = client.get("/api/presets").json()
                stages = data["stages"]
                presets = data["presets"]
                self.assertEqual(len(stages), 47)
                for sid in GAMBIT_CATALOG:
                    self.assertIn(sid, stages)
                for removed in ("iq_v2", "iq_fast", "iq_headroom", "benchcad_all", "scicode", "enterprise_ops_local"):
                    self.assertNotIn(removed, stages)
                for pkey in ("full_gambit_all", "full_gambit_with_docker", "docker_agentic_aa", "full_gambit_text", "visual_coding", "computer_use_and_3d"):
                    self.assertIn(pkey, presets)
                # Zero-Docker preset must stay strictly free of Docker stages; docker_agentic_aa holds all 8.
                for sid in presets["full_gambit_all"]["stages"]:
                    self.assertFalse(stages[sid].get("requires_docker"), f"Unexpected Docker stage {sid} in full_gambit_all")
                docker_ids = {sid for sid, st in stages.items() if st.get("requires_docker")}
                self.assertEqual(
                    docker_ids,
                    {"mac_terminal", "mac_science", "mac_enterprise", "mac_codeedit", "gdpval_docker", "aa_briefcase_lite", "atlas_finance_docker", "swebench_verified_docker"},
                )
                self.assertEqual(set(presets["docker_agentic_aa"]["stages"]), docker_ids)
                # /api/env must expose HF_TOKEN, and /api/docker/status must return a boolean.
                env_vars = client.get("/api/env").json()["vars"]
                self.assertIn("HF_TOKEN", env_vars)
                ds = client.get("/api/docker/status").json()
                self.assertIsInstance(ds["available"], bool)
                self.assertIsInstance(ds["detail"], str)

    def test_voxel_worlds_saves_clean_html_and_run_parallel_order(self) -> None:
        done_counts: list[int] = []

        def _worker(idx: int, val: str) -> dict[str, object]:
            if idx == 1:
                time.sleep(0.05)
            return {"id": val, "status": "pass"}

        out_ser = run_parallel(["a", "b", "c"], _worker, concurrency=1)
        self.assertEqual([r["id"] for r in out_ser], ["a", "b", "c"])
        out_par = run_parallel(
            ["a", "b", "c", "d"],
            _worker,
            concurrency=4,
            on_item_done=lambda d, _t, _r: done_counts.append(d),
        )
        self.assertEqual([r["id"] for r in out_par], ["a", "b", "c", "d"])
        self.assertEqual(done_counts, [1, 2, 3, 4])

        fenced_voxel = (
            "Here is your scene:\n```html\n"
            "<!DOCTYPE html><html><head><title>Voxel</title>"
            "<script type=\"importmap\">{\"imports\":{\"three\":\"https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js\"}}</script>"
            "</head><body><div id='hud'>Controls</div><script type='module'>"
            "import * as THREE from 'three';"
            "const scene=new THREE.Scene();const camera=new THREE.PerspectiveCamera(60,1,0.1,500);"
            "const renderer=new THREE.WebGLRenderer();const sun=new THREE.DirectionalLight(0xffffff,1);"
            "scene.add(sun);scene.add(new THREE.AmbientLight(0x404040));"
            "const geo=new THREE.BoxGeometry(1,1,1);const mat=new THREE.MeshStandardMaterial({color:0x44aa88});"
            "const toDouble=2;const mesh=new THREE.InstancedMesh(geo,mat,16);scene.add(mesh);"
            "const controls=new THREE.OrbitControls(camera,renderer.domElement);"
            "window.addEventListener('resize',()=>{});"
            "function anim(){requestAnimationFrame(anim);renderer.render(scene,camera);}anim();"
            "</script></body></html>\n```\n"
        )
        self.assertTrue(extract_html_document(fenced_voxel).startswith("<!DOCTYPE html>"))
        self.assertNotIn("```", extract_html_document(fenced_voxel))

        fake_client = mock.MagicMock()
        fake_client.effective_max_tokens.return_value = 4096
        fake_client.chat.return_value = {"content": fenced_voxel, "completion_tokens": 500, "leaks": 0}
        with tempfile.TemporaryDirectory() as td:
            vis = Path(td) / "visuals"
            res = run_voxel_worlds_re(fake_client, fast=True, concurrency=4, visuals_dir=vis, render_verify=False)
            self.assertEqual(res["summary"]["passed"], 8)
            self.assertEqual([r["id"] for r in res["rows"]], [t["id"] for t in VOXEL_WORLD_TASKS[:8]])
            for r in res["rows"]:
                p = vis / r["artifact"]
                self.assertTrue(p.is_file())
                txt = p.read_text(encoding="utf-8")
                self.assertTrue(txt.startswith("<!DOCTYPE html>"))
                self.assertNotIn("```", txt)

    def test_build_stage_command_and_full_gambit_defaults(self) -> None:
        from benchmarks import full_gambit

        # Ensure CLI parser defaults --auth-mode to ""
        ap = mock.MagicMock()
        with mock.patch("sys.argv", ["full_gambit.py", "--list"]):
            self.assertEqual(full_gambit.main(), 0)

        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            pf = rd / "progress.jsonl"
            rig_local = {"id": "spark-4x", "base_url": "http://127.0.0.1:8888/v1"}
            rec_local = {
                "model": "m", "pack": "p", "wave": "w1", "provider": "local", "auth_mode": "none",
                "options": {"effort": "xhigh", "temperature": 0.0, "concurrency": 12},
            }
            cmd_vox, _ = build_stage_command("voxel_worlds_re", rec_local, rig_local, rd, pf)
            self.assertIn("xhigh", cmd_vox)
            self.assertEqual(cmd_vox[cmd_vox.index("--concurrency") + 1], "12")
            self.assertEqual(cmd_vox[cmd_vox.index("--visuals-dir") + 1], str(rd / "visuals"))

            cmd_lcr, _ = build_stage_command("aa_lcr", rec_local, rig_local, rd, pf)
            self.assertEqual(cmd_lcr[cmd_lcr.index("--concurrency") + 1], "1")

            cmd_vis, _ = build_stage_command("mmmu_pro", rec_local, rig_local, rd, pf)
            self.assertEqual(cmd_vis[cmd_vis.index("--concurrency") + 1], "1")

            rec_cli = {
                "model": "opus", "pack": "p", "wave": "w1", "provider": "cli-claude", "auth_mode": "cli_headless",
                "options": {"effort": "minimal", "temperature": 0.0, "concurrency": 8},
            }
            cmd_cli, _ = build_stage_command("math_500", rec_cli, {"id": "cli-claude"}, rd, pf)
            self.assertEqual(cmd_cli[cmd_cli.index("--concurrency") + 1], "2")
            self.assertEqual(cmd_cli[cmd_cli.index("--effort") + 1], "minimal")

            with mock.patch("benchmarks.cli_provider_bridge.find_cli_binary", return_value="claude"):
                argv = build_cli_command("cli-claude", "opus", effort="minimal")
                self.assertEqual(argv[argv.index("--effort") + 1], "low")

    def test_dashboard_visual_gallery_csp_and_traversal_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            srv = DashboardServerHandle(
                rigs_path=tmp / "rigs.json",
                dotenv_path=tmp / ".env",
                db_path=tmp / "state.db",
                runs_root=tmp / "runs",
            )
            with srv as base_url, httpx.Client(base_url=base_url, trust_env=False, timeout=10.0) as client:
                run_dir = tmp / "runs" / "run-vis-test"
                vox_dir = run_dir / "visuals" / "voxel_worlds_re"
                vox_dir.mkdir(parents=True, exist_ok=True)
                (vox_dir / "vox_floating_island.html").write_text("<!DOCTYPE html><html><body>ok</body></html>", encoding="utf-8")
                (run_dir / "voxel_worlds_re.json").write_text(json.dumps({
                    "rows": [{"id": "vox_floating_island", "title": "Floating Medieval Island", "theme": "medieval", "status": "pass", "completion_tokens": 1234}],
                }), encoding="utf-8")
                svg_dir = run_dir / "mac_svg_visual"
                svg_dir.mkdir(parents=True, exist_ok=True)
                valid_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="30" fill="orange"/></svg>'
                bad_svg = '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><circle cx="10" cy="10" r="5"/></svg>'
                (svg_dir / "svg.json").write_text(json.dumps({
                    "items": [
                        {"id": "pelican", "prompt": "A pelican riding a bicycle."},
                        {"id": "empty_prompt", "prompt": ""},
                        {"id": "evil", "prompt": "Bad SVG test."},
                    ],
                    "rows": [
                        {"id": "pelican", "status": "review", "output": 420, "seconds": 1.2, "answer": valid_svg},
                        {"id": "empty_prompt", "status": "review", "output": 100, "seconds": 0.5, "answer": valid_svg},
                        {"id": "evil", "status": "invalid_svg", "output": 50, "seconds": 0.4, "answer": bad_svg},
                    ],
                }), encoding="utf-8")
                srv.store.create_run({
                    "id": "run-vis-test", "rig_id": "spark-4x", "provider": "local", "auth_mode": "none",
                    "transport": "http-v1", "model": "m", "pack": "p", "wave": "w1", "preset": "",
                    "stages": [], "status": "done", "is_frontier_baseline": False,
                    "options": {}, "summary": {}, "run_dir": str(run_dir),
                })

                gal = client.get("/api/runs/run-vis-test/visuals")
                self.assertEqual(gal.status_code, 200)
                items = gal.json()["items"]
                by_id = {it["id"]: it for it in items}
                self.assertEqual(by_id["vox_floating_island"]["kind"], "html_3d")
                self.assertEqual(by_id["vox_floating_island"]["title"], "Floating Medieval Island")
                self.assertEqual(by_id["empty_prompt"]["title"], "empty_prompt")
                self.assertIsNotNone(by_id["pelican"]["svg_b64"])
                self.assertIsNone(by_id["evil"]["svg_b64"])

                html_res = client.get(by_id["vox_floating_island"]["url"])
                self.assertEqual(html_res.status_code, 200)
                self.assertIn("text/html", html_res.headers.get("content-type", ""))
                csp = html_res.headers.get("content-security-policy", "")
                self.assertIn("sandbox allow-scripts", csp)
                self.assertIn("connect-src data: blob:", csp)

                self.assertEqual(client.get("/api/runs/run-vis-test/visuals/voxel_worlds_re/..%2Fsecret.html").status_code, 400)
                self.assertEqual(client.get("/api/runs/run-vis-test/visuals/..%2Fetc/passwd.html").status_code, 400)
                self.assertEqual(client.get("/api/runs/run-vis-test/visuals/voxel_worlds_re/notes.txt").status_code, 400)

    def test_timeout_concurrency_caps_tool_audit_gate_and_ui_labels(self) -> None:
        import types
        from benchmarks import full_gambit as fg
        from benchmarks import mac_bench as mb
        from dashboard.orchestrator import Orchestrator

        # mac_bench caps: xai >=900s & c<=4; cli-codex svg/ifbench-all high+ >=1800s
        a_xai = types.SimpleNamespace(
            effort="medium", provider="xai", url="", api_key_env="XAI_API_KEY",
            model="grok-4.7", concurrency=10, max_tokens=None, timeout=None,
        )
        o_xai = mb.options(a_xai, "screen")
        self.assertGreaterEqual(o_xai.timeout, 900)
        self.assertLessEqual(o_xai.concurrency, 4)

        a_codex = types.SimpleNamespace(
            effort="high", provider="cli-codex", url="", api_key_env="",
            model="gpt-6.3-astra", concurrency=6, max_tokens=None, timeout=None,
        )
        self.assertGreaterEqual(mb.options(a_codex, "svg").timeout, 1800)
        self.assertGreaterEqual(mb.options(a_codex, "ifbench-all").timeout, 1800)

        # full_gambit.py captures expected timeout & concurrency caps
        seen_client_kw: dict[str, object] = {}
        seen_run_c: list[int] = []

        class _StubClient:
            def __init__(self, *args, **kwargs):
                seen_client_kw.clear()
                seen_client_kw.update(kwargs)
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def _make_stub_runner(sid_out: str):
            def _r(client, **kw):
                seen_run_c.append(kw["concurrency"])
                return {"summary": {"state": "scored", "n": 1, "passed": 1, "errors": 0, "leaks": 0, "score_pct": 100.0, "tps": 10.0}}
            return _r

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "out.json"
            for argv, exp_to, exp_c in [
                (["full_gambit.py", "--suite", "code2video_re", "--model", "m", "--provider", "local", "--url", "http://127.0.0.1:8080/v1", "--concurrency", "16", "--out", str(out_p)], 1800, 4),
                (["full_gambit.py", "--suite", "hle_diamond", "--model", "m", "--provider", "local", "--url", "http://127.0.0.1:8080/v1", "--effort", "low", "--concurrency", "16", "--out", str(out_p)], 1200, 4),
                (["full_gambit.py", "--suite", "hle_diamond", "--model", "m", "--provider", "local", "--url", "http://127.0.0.1:8080/v1", "--effort", "high", "--concurrency", "16", "--out", str(out_p)], 1800, 4),
                (["full_gambit.py", "--suite", "hle_diamond", "--model", "grok-4.7", "--provider", "xai", "--concurrency", "10", "--out", str(out_p)], 1200, 3),
                (["full_gambit.py", "--suite", "livecode_local", "--model", "grok-4.7", "--provider", "xai", "--concurrency", "10", "--out", str(out_p)], 1200, 3),
            ]:
                seen_run_c.clear()
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test", "XAI_API_KEY": "xai-test"}, clear=False), \
                     mock.patch.object(fg, "OpenAICompatClient", _StubClient), \
                     mock.patch.object(fg, "get_stage_runner", return_value=_make_stub_runner("s")):
                    rc = fg.main()
                self.assertEqual(rc, 0, argv)
                self.assertEqual(seen_client_kw["timeout_s"], float(exp_to), argv)
                self.assertEqual(seen_run_c[-1], exp_c, argv)

        # Orchestrator marks completed tool_audit 5/6 gate receipt as done with score_pct=83.33
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            run_dir = tmp / "runs" / "r-ta"
            run_dir.mkdir(parents=True, exist_ok=True)
            ta_path = run_dir / "tool_audit.json"
            ta_path.write_text(json.dumps({
                "summary": {"passed": 5, "total": 6},
                "tests": {"C_forced_schema": {"named": {"pass": False, "http": 200}}},
            }), encoding="utf-8")
            import threading
            from dashboard.orchestrator import DashboardStore, RigRegistry
            reg = RigRegistry(tmp / "rigs.json")
            st = DashboardStore(tmp / "state.db")
            try:
                orch = Orchestrator(reg, st, runs_root=tmp / "runs")
                st.create_run({
                    "id": "r-ta", "rig_id": "mac-studio", "provider": "local", "auth_mode": "none",
                    "transport": "http-v1", "model": "m", "pack": "p", "wave": "w1", "preset": "",
                    "stages": ["tool_audit"], "status": "queued", "is_frontier_baseline": False,
                    "options": {}, "summary": {}, "run_dir": str(run_dir),
                })
                rig = reg.get_rig("mac-studio")
                with mock.patch.object(orch, "_run_subprocess_cmd", return_value=(1, str(ta_path), "exit 1")):
                    orch._run_worker("r-ta", rig, threading.Event())
                done_run = st.get_run("r-ta")
                self.assertEqual(done_run["status"], "done")
                ta_sp = done_run["stage_progress"][0]
                self.assertEqual(ta_sp["status"], "done")
                self.assertEqual(ta_sp["score_pct"], 83.33)
                self.assertEqual(ta_sp["message"], "5/6 passed (gate failed)")
            finally:
                if hasattr(st, "close"):
                    st.close()
                elif hasattr(st, "_conn"):
                    st._conn.close()

        # UI contains _mxStatusLabel and partial badge logic
        html = (ROOT / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("function _mxStatusLabel(", html)
        self.assertIn("partial (${doneCount}/${totalCount})", html)
        self.assertIn("${entry.stages_done}/${entry.stages_total} partial", html)

    def test_full_gambit_applies_peak_slo_env_override_and_1800s_timeout(self) -> None:
        from benchmarks import full_gambit as fg

        seen_kw: dict[str, object] = {}
        seen_c: dict[str, int] = {}

        class _StubClient:
            def __init__(self, *args, **kwargs):
                seen_kw.clear()
                seen_kw.update(kwargs)
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def _stub_runner(sid_name: str):
            def _r(client, **kw):
                seen_c[sid_name] = kw["concurrency"]
                return {"summary": {"state": "scored", "n": 1, "passed": 1, "errors": 0, "leaks": 0, "score_pct": 100.0, "tps": 10.0}}
            return _r

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            for sid, exp_c in [("math_500", 64), ("hle_diamond", 40), ("code2video_re", 12), ("vials_vision", 24), ("aa_lcr", 8)]:
                argv = ["full_gambit.py", "--suite", sid, "--model", "m", "--provider", "local", "--url", "http://127.0.0.1:8080/v1", "--concurrency", "1", "--out", str(out_dir / f"{sid}.json")]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.dict(os.environ, {"OPENLLMS_PEAK_SLO_CONCURRENCY": "48", "HF_TOKEN": "hf_test"}, clear=False), \
                     mock.patch.object(fg, "OpenAICompatClient", _StubClient), \
                     mock.patch.object(fg, "get_stage_runner", return_value=_stub_runner(sid)):
                    rc = fg.main()
                self.assertEqual(rc, 0, sid)
                self.assertEqual(seen_c[sid], exp_c, sid)
                if sid != "math_500":
                    self.assertGreaterEqual(seen_kw["timeout_s"], 1800.0, sid)
                self.assertGreaterEqual(seen_kw["max_connections"], 64, sid)

            # High/max effort Peak SLO 3D/code2video/hle_diamond/vials_vision gets 4500s timeout floor
            for sid_hi, exp_c_hi in [("code2video_re", 12), ("hle_diamond", 40), ("vials_vision", 24)]:
                argv_hi = ["full_gambit.py", "--suite", sid_hi, "--model", "m", "--provider", "local", "--url", "http://127.0.0.1:8080/v1", "--effort", "high" if sid_hi == "hle_diamond" else "max", "--concurrency", "1", "--out", str(out_dir / f"{sid_hi}_hi.json")]
                with mock.patch.object(sys, "argv", argv_hi), \
                     mock.patch.dict(os.environ, {"OPENLLMS_PEAK_SLO_CONCURRENCY": "48", "HF_TOKEN": "hf_test"}, clear=False), \
                     mock.patch.object(fg, "OpenAICompatClient", _StubClient), \
                     mock.patch.object(fg, "get_stage_runner", return_value=_stub_runner(f"{sid_hi}_hi")):
                    rc = fg.main()
                self.assertEqual(rc, 0, sid_hi)
                self.assertEqual(seen_c[f"{sid_hi}_hi"], exp_c_hi, sid_hi)
                self.assertGreaterEqual(seen_kw["timeout_s"], 4500.0, sid_hi)

        # Regression: build_stage_command for mac_bench stages with peak_slo_concurrency must set --suite and --concurrency
        rig_slo = {
            "id": "spark-4x", "provider": "local", "auth_mode": "none",
            "base_url": "http://127.0.0.1:8888/v1", "peak_slo_concurrency": 48,
        }
        run_rec = {
            "id": "r-slo", "provider": "local", "auth_mode": "none", "model": "m",
            "pack": "p", "wave": "w", "options": {"effort": "high", "concurrency": 16},
        }
        with tempfile.TemporaryDirectory() as td:
            for st_key, exp_suite in [
                ("quant_screen", "screen"),
                ("quant_holdout", "holdout"),
                ("ifbench_all", "ifbench-all"),
                ("omniscience_all", "omniscience-all"),
                ("benchcad", "benchcad"),
                ("svg_visual", "svg"),
            ]:
                cmd, out_p = build_stage_command(st_key, run_rec, rig_slo, Path(td), Path(td) / f"{st_key}.jsonl")
                self.assertIn("--suite", cmd)
                self.assertEqual(cmd[cmd.index("--suite") + 1], exp_suite)
                self.assertEqual(cmd[cmd.index("--concurrency") + 1], "48")
                self.assertTrue(out_p.endswith(f"{exp_suite}.json"))
            # Regression: peak_slo_override=32 clamps options.concurrency=64 down to 32/32/24
            rig_slo64 = {**rig_slo, "peak_slo_concurrency": 64}
            run_rec_c64 = {**run_rec, "options": {"effort": "max", "concurrency": 64}}
            cmd_ov, _ = build_stage_command("ifbench_all", run_rec_c64, rig_slo64, Path(td), Path(td) / "ifb.jsonl", peak_slo_override=32)
            self.assertEqual(cmd_ov[cmd_ov.index("--concurrency") + 1], "32")
            cmd_hv, _ = build_stage_command("hle_diamond", run_rec_c64, rig_slo64, Path(td), Path(td) / "hle.jsonl", peak_slo_override=32)
            self.assertEqual(cmd_hv[cmd_hv.index("--concurrency") + 1], "32")
            cmd_vv, _ = build_stage_command("vials_vision", run_rec_c64, rig_slo64, Path(td), Path(td) / "vv.jsonl", peak_slo_override=32)
            self.assertEqual(cmd_vv[cmd_vv.index("--concurrency") + 1], "24")


if __name__ == "__main__":
    unittest.main()
