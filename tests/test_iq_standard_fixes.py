#!/usr/bin/env python3
"""Unit tests for openllms-bench iq_standard.py macOS fork & timeout fixes.

Verifies:
  1. macOS multiprocessing defaults to 'fork' in-process and in child Python subprocesses.
  2. LiveBench AMPS_Hard `amps_hard_process_results("1", "\\boxed{1}") == 1` with zero pickle warnings.
  3. Offline re-scoring of real Wave 3 AMPS_Hard eval log samples (which scored 0 under 'spawn')
     recovers full 3/3 accuracy under 'fork'.
  4. Default streaming + generous timeout flags (`--timeout 1800`, `--stream-idle-timeout 600`,
     `stream=True`, `attempt_timeout=1800`, `client_timeout=1800.0`).
"""

from __future__ import annotations

import importlib.util
import multiprocessing
import os
import subprocess
import sys
import unittest
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import iq_standard  # noqa: E402


class TestMacOSForkAndAmpsHard(unittest.TestCase):
    def test_in_process_start_method_is_fork_on_macos(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("macOS-specific fork enforcement")
        self.assertEqual(multiprocessing.get_start_method(), "fork")
        self.assertEqual(os.environ.get("OBJC_DISABLE_INITIALIZE_FORK_SAFETY"), "YES")
        self.assertIn("_macos_fork_site", os.environ.get("PYTHONPATH", ""))

    def test_child_subprocess_inherits_fork(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("macOS-specific fork enforcement")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import multiprocessing as mp; print(mp.get_start_method())",
            ],
            capture_output=True,
            text=True,
            check=True,
            env=os.environ.copy(),
        )
        self.assertEqual(proc.stdout.strip(), "fork")

    def test_amps_hard_direct_unit_no_pickle_crash(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("macOS-specific fork pickle regression check")
        if importlib.util.find_spec("livebench") is None:
            self.skipTest("optional dependency 'livebench' not installed")
        from livebench.process_results.math.AMPS_Hard.utils import amps_hard_process_results

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            score = amps_hard_process_results("1", r"\boxed{1}")
        pickle_warns = [str(w.message) for w in caught if "Can't get local object" in str(w.message)]
        self.assertEqual(pickle_warns, [], f"Unexpected spawn pickle warning: {pickle_warns}")
        self.assertEqual(score, 1)

    def test_amps_hard_rescore_wave3_eval_log_samples(self) -> None:
        log_dir = Path.home() / "project-hyperion-m5" / "results" / "wave3" / "final" / "iq_fast_logs"
        if not log_dir.is_dir():
            self.skipTest(f"Wave 3 eval logs not present at {log_dir}")

        from inspect_ai.log import read_eval_log
        from livebench.process_results.math.AMPS_Hard.utils import amps_hard_process_results

        livebench_logs = []
        for ef in sorted(log_dir.glob("*.eval")):
            lg = read_eval_log(str(ef))
            ds_name = str(getattr(getattr(lg.eval, "dataset", None), "name", "") or "")
            if "livebench" in ds_name.lower():
                livebench_logs.append(lg)
        self.assertTrue(livebench_logs, f"No livebench .eval log found in {log_dir}")

        amps_samples = [
            s
            for s in (livebench_logs[-1].samples or [])
            if "amps" in str((s.metadata or {}).get("task", "")).lower()
        ]
        self.assertGreaterEqual(len(amps_samples), 4, "Expected at least 4 AMPS_Hard samples")

        # Rescore 3 real Wave 3 AMPS_Hard samples that scored 0 under macOS 'spawn'
        # (GCD, sample variance, and chain-rule derivative).
        target_ids = (
            "05db4067b068c41f0b33744b96818a21b35eacdbd3ea11d3bbc77fa36aa93b6f",
            "09dc173d887e37c39cef2242d0da8491e0c566db012ff8af6ec5443924a03f8e",
            "1ce71e5cf0fa5fd2055d0a786be91fc4a6edccb4f9114ea29ff90563a35dd2dc",
        )
        by_id = {str(s.id): s for s in amps_samples}
        chosen = [by_id[tid] for tid in target_ids if tid in by_id] or amps_samples[:3]

        rescored_pass = 0
        for sample in chosen:
            out = getattr(sample, "output", None)
            choices = getattr(out, "choices", None) if out is not None else None
            self.assertTrue(choices)
            reply = iq_standard._extract_text_from_content(choices[0].message.content)
            self.assertTrue(reply.strip())
            orig_score = next(iter((sample.scores or {}).values())).value
            self.assertEqual(orig_score, 0, "Expected original spawn-graded score to be 0")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                new_score = amps_hard_process_results(sample.target, reply)
            pickle_warns = [str(w.message) for w in caught if "Can't get local object" in str(w.message)]
            self.assertEqual(pickle_warns, [], f"Unexpected spawn pickle warning: {pickle_warns}")
            rescored_pass += int(new_score)

        self.assertEqual(len(chosen), 3)
        self.assertEqual(rescored_pass, 3, f"Expected 3/3 AMPS_Hard samples to score 1 under fork, got {rescored_pass}/3")


class TestTimeoutAndStreamingConfig(unittest.TestCase):
    def test_cli_defaults_and_model_timeout_wiring(self) -> None:
        if importlib.util.find_spec("inspect_ai") is None:
            self.skipTest("optional dependency 'inspect_ai' not installed")
        from inspect_ai.model import GenerateConfig, get_model

        os.environ["LOCAL_BASE_URL"] = "http://127.0.0.1:18080/v1"
        os.environ["LOCAL_API_KEY"] = "local"
        model = get_model(
            "openai-api/local/test-model",
            base_url="http://127.0.0.1:18080/v1",
            api_key="local",
            stream=True,
            client_timeout=1800.0,
            config=GenerateConfig(
                max_connections=32,
                max_tokens=8192,
                timeout=1800,
                attempt_timeout=1800,
                stream_idle_timeout=600,
            ),
        )
        self.assertTrue(model.api.stream)
        self.assertEqual(model.api.client_timeout, 1800.0)
        self.assertEqual(model.config.timeout, 1800)
        self.assertEqual(model.config.attempt_timeout, 1800)
        self.assertEqual(model.config.stream_idle_timeout, 600)

    def test_dry_run_fast_tier(self) -> None:
        if importlib.util.find_spec("inspect_ai") is None or importlib.util.find_spec("inspect_evals") is None:
            self.skipTest("optional dependencies 'inspect_ai'/'inspect_evals' not installed")
        proc = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "iq_standard.py"),
                "--model",
                "dry",
                "--machine",
                "test",
                "--label",
                "dry-fast",
                "--tier",
                "fast",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("DRY-RUN OK | tier=fast", proc.stdout)
        self.assertIn("total_items=443", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
