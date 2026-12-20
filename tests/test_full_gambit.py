"""Offline tests for the zero-Docker Full Gambit 28-suite expansion, scorecard v3.1, and Dashboard registry."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.frontier_scorecard import aggregate_artifacts
from benchmarks.suites import GAMBIT_CATALOG, get_self_checks
from benchmarks.suites.runtime import (
    SafeWorkspace,
    extract_boxed,
    extract_mcq,
    math_answers_match,
    run_isolated_python,
)
from benchmarks.suites.upstream_public import (
    _build_vision_message,
    _eval_math_500_row,
    evaluate_sql_verifiers,
    grade_livecode_local,
    run_hle_diamond,
)
from dashboard.server import DashboardServerHandle


class TestFullGambitRuntimeAndSuites(unittest.TestCase):
    def test_all_19_reconstructed_self_checks_pass_oracle_and_negative_control(self) -> None:
        checks = get_self_checks()
        self.assertEqual(len(checks), 19)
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


if __name__ == "__main__":
    unittest.main()
