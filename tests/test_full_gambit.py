"""Offline tests for the zero-Docker Full Gambit 28-suite expansion, scorecard v3.1, and Dashboard registry."""
from __future__ import annotations

import json
import os
import sqlite3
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
from benchmarks.suites.open_reconstructed_domains import (
    VOXEL_WORLD_TASKS,
    run_aa_3d_code2video_re,
    run_voxel_worlds_re,
)
from benchmarks.suites.runtime import (
    SafeWorkspace,
    extract_boxed,
    extract_html_document,
    extract_mcq,
    math_answers_match,
    run_isolated_python,
    run_parallel,
)
from benchmarks.suites.upstream_public import (
    _build_vision_message,
    _eval_math_500_row,
    evaluate_sql_verifiers,
    grade_livecode_local,
    run_hle_diamond,
)
from dashboard.orchestrator import build_stage_command
from dashboard.server import DashboardServerHandle


class TestFullGambitRuntimeAndSuites(unittest.TestCase):
    def test_all_20_reconstructed_self_checks_pass_oracle_and_negative_control(self) -> None:
        checks = get_self_checks()
        self.assertEqual(len(checks), 20)
        self.assertIn("voxel_worlds_re", checks)
        for sid, fn in sorted(checks.items()):
            pos, neg = fn()
            self.assertTrue(pos, f"Oracle failed for {sid}")
            self.assertTrue(neg, f"Negative control falsely passed for {sid}")

    def test_safe_workspace_blocks_traversal_and_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = SafeWorkspace(Path(td))
            ws.write_file("sub/ok.txt", "hello")
            self.assertEqual(ws.read_file("sub/ok.txt"), "hello")
            for bad in ("../escape.txt", "sub/../../escape.txt", str(Path(td).resolve())):
                with self.assertRaises(ValueError):
                    ws.resolve(bad)

    def test_isolated_python_timeout_and_livecode_local_grader(self) -> None:
        res_to = run_isolated_python("while True: pass", timeout_s=0.4)
        self.assertFalse(res_to["ok"])
        self.assertEqual(res_to["status"], "timeout")

        cases = [{"input": "2 3\n", "output": "5\n"}, {"input": "10 20\n", "output": "30\n"}]
        good = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
        self.assertEqual(grade_livecode_local(good, cases)["status"], "pass")
        self.assertEqual(grade_livecode_local("print(0)", cases)["status"], "wrong")
        self.assertEqual(grade_livecode_local("def broken(:", cases)["status"], "compile_error")

    def test_upstream_helpers_math_vision_sqlite_and_hle_guard(self) -> None:
        self.assertEqual(extract_boxed("Work... \\boxed{\\frac{3}{4}}"), "\\frac{3}{4}")
        self.assertTrue(math_answers_match("\\frac{3}{4}", "0.75"))
        self.assertTrue(_eval_math_500_row({"answer": "42"}, "Final: \\boxed{42}"))
        self.assertEqual(extract_mcq("Reasoning...\nAnswer: G"), "G")

        msgs = _build_vision_message("Describe", b"pngbytes")
        self.assertEqual(msgs[0]["content"][1]["type"], "image_url")
        self.assertTrue(msgs[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "g.db"
            c = sqlite3.connect(str(db))
            c.execute("CREATE TABLE items(name TEXT, qty INT)")
            c.execute("INSERT INTO items VALUES('widget', 3)")
            c.commit(); c.close()
            rules = [
                {"gym_name": "inv", "validation_config": {"query": "SELECT qty FROM items WHERE name='widget'", "comparison_type": "equals", "expected_value": 3}},
                {"gym_name": "inv", "validation_config": {"query": "SELECT qty FROM items WHERE name='widget'", "comparison_type": "greater_than", "expected_value": 5}},
            ]
            self.assertEqual(evaluate_sql_verifiers({"inv": db}, rules), [True, False])

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
            with self.assertRaises(RuntimeError) as ctx:
                run_hle_diamond(mock.MagicMock(), cache_dir=Path(tempfile.gettempdir()))
            self.assertIn("HF_TOKEN", str(ctx.exception))

    def test_scorecard_v3_1_separates_upstream_reconstructed_and_excludes_traits(self) -> None:
        gambit_docs = {
            "math_500": {"schema": "openllms-gambit/1.0", "name": "MATH-500", "family": "Math & Science", "provenance": "upstream_public", "diagnostic_trait": False, "summary": {"state": "scored", "n": 50, "score_pct": 80.0, "leaks": 0}},
            "enterprise_ops_local": {"schema": "openllms-gambit/1.0", "name": "EnterpriseOps", "family": "Agentic & Enterprise", "provenance": "local_sandbox_public", "diagnostic_trait": False, "summary": {"state": "scored", "n": 12, "score_pct": 60.0, "leaks": 0}},
            "tau_banking_re": {"schema": "openllms-gambit/1.0", "name": "Banking RE", "family": "Agentic & Enterprise", "provenance": "open_reconstructed", "diagnostic_trait": False, "summary": {"state": "scored", "n": 10, "score_pct": 50.0, "leaks": 0}},
            "personality_bench_re": {"schema": "openllms-gambit/1.0", "name": "Personality RE", "family": "Domain Specialists", "provenance": "open_reconstructed", "diagnostic_trait": True, "summary": {"state": "scored", "n": 16, "score_pct": 100.0, "leaks": 0}},
        }
        sc = aggregate_artifacts(model="m", pack="p", gambit_docs=gambit_docs)
        self.assertEqual(sc["schema"], "openllms-frontier-scorecard/3.1")
        # Upstream avg = (80 + 60) / 2 = 70.0
        self.assertEqual(sc["summary"]["gambit_upstream_composite"], 70.0)
        # Reconstructed avg MUST exclude personality_bench_re trait -> 50.0 (not 75.0!)
        self.assertEqual(sc["summary"]["gambit_reconstructed_composite"], 50.0)
        self.assertEqual(sc["summary"]["family_scores"]["Agentic & Enterprise"], 55.0)
        self.assertNotIn("Domain Specialists", sc["summary"]["family_scores"])

    def test_dashboard_exposes_40_plus_zero_docker_stages_and_full_gambit_presets(self) -> None:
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
                self.assertGreaterEqual(len(stages), 45)
                for sid in GAMBIT_CATALOG:
                    self.assertIn(sid, stages)
                self.assertIn("full_gambit_all", presets)
                self.assertIn("full_gambit_text", presets)
                self.assertIn("full_gambit_fast", presets)
                self.assertIn("aa_full_coverage", presets)
                # Ensure strictly zero Docker stages registered
                for st in stages.values():
                    self.assertNotIn("docker", st.get("provenance", "").lower())
                    self.assertNotIn("mac_terminal", st.get("script", ""))
                self.assertIn("voxel_worlds_re", stages)
                self.assertEqual(stages["svg_visual"]["family"], "Visual Coding & 3D")
                self.assertIn("Pelican", stages["svg_visual"]["label"])

    def test_visual_worlds_save_clean_html_and_run_parallel_order(self) -> None:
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
            "<!DOCTYPE html><html><head><title>Voxel</title></head><body>"
            "<div id='hud'>Controls</div><script>"
            "const scene=new THREE.Scene();const camera=new THREE.PerspectiveCamera(60,1,0.1,500);"
            "const renderer=new THREE.WebGLRenderer();const sun=new THREE.DirectionalLight(0xffffff,1);"
            "scene.add(sun);scene.add(new THREE.AmbientLight(0x404040));"
            "const geo=new THREE.BoxGeometry(1,1,1);const mat=new THREE.MeshStandardMaterial({color:0x44aa88});"
            "const mesh=new THREE.InstancedMesh(geo,mat,16);scene.add(mesh);"
            "const controls=new OrbitControls(camera,renderer.domElement);"
            "window.addEventListener('resize',()=>{});"
            "function anim(){requestAnimationFrame(anim);renderer.render(scene,camera);}anim();"
            "</script></body></html>\n```\n"
        )
        self.assertTrue(extract_html_document(fenced_voxel).startswith("<!DOCTYPE html>"))
        self.assertNotIn("```", extract_html_document(fenced_voxel))

        fake_client = mock.MagicMock()
        fake_client.max_tokens = 2048
        fake_client.chat.return_value = {"content": fenced_voxel, "completion_tokens": 500, "leaks": 0}
        with tempfile.TemporaryDirectory() as td:
            vis = Path(td) / "visuals"
            res = run_voxel_worlds_re(fake_client, fast=True, concurrency=4, visuals_dir=vis)
            self.assertEqual(res["summary"]["passed"], 4)
            self.assertEqual([r["id"] for r in res["rows"]], [t["id"] for t in VOXEL_WORLD_TASKS[:4]])
            for r in res["rows"]:
                p = vis / r["artifact"]
                self.assertTrue(p.is_file())
                txt = p.read_text(encoding="utf-8")
                self.assertTrue(txt.startswith("<!DOCTYPE html>"))
                self.assertNotIn("```", txt)

            res_3d = run_aa_3d_code2video_re(fake_client, fast=True, concurrency=2, visuals_dir=vis)
            self.assertEqual(res_3d["summary"]["passed"], 4)
            for r in res_3d["rows"]:
                self.assertTrue((vis / r["artifact"]).is_file())

    def test_build_stage_command_concurrency_effort_and_caps(self) -> None:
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

    def test_dashboard_visual_gallery_and_traversal_guards(self) -> None:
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
                        {"id": "evil", "prompt": "Bad SVG test."},
                    ],
                    "rows": [
                        {"id": "pelican", "status": "review", "output": 420, "seconds": 1.2, "answer": valid_svg},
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
                self.assertIsNotNone(by_id["pelican"]["svg_b64"])
                self.assertIsNone(by_id["evil"]["svg_b64"])

                html_res = client.get(by_id["vox_floating_island"]["url"])
                self.assertEqual(html_res.status_code, 200)
                self.assertIn("text/html", html_res.headers.get("content-type", ""))
                self.assertIn("connect-src 'none'", html_res.headers.get("content-security-policy", ""))

                self.assertEqual(client.get("/api/runs/run-vis-test/visuals/voxel_worlds_re/..%2Fsecret.html").status_code, 400)
                self.assertEqual(client.get("/api/runs/run-vis-test/visuals/..%2Fetc/passwd.html").status_code, 400)
                self.assertEqual(client.get("/api/runs/run-vis-test/visuals/voxel_worlds_re/notes.txt").status_code, 400)


if __name__ == "__main__":
    unittest.main()
