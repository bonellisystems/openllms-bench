"""Adversarial regressions for the local benchmark. No inference or downloads."""
import asyncio
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import httpx
import bench_concurrency as ladder
import mac_bench as mb
import mac_enterprise as ops
import mac_grading as grading
import mac_load as load
import mac_panels as panels
import quant_compare as qc
import quant_panels as qp


class DataQuality(unittest.TestCase):
    def test_cad_ratio_with_more_precision_than_the_key(self):
        # Flange diameter 22, thread diameter 6. The key stores 3.6667.
        self.assertEqual(grading.cad_grade({"target": 3.6667}, "3.66666667")["status"], "pass")
        self.assertEqual(grading.cad_grade({"target": 3.6667}, "3.6666")["status"], "wrong")

    def test_cad_rejects_python_number_separators(self):
        self.assertEqual(grading.cad_grade({"target": 10}, "1_0")["status"], "format")

    @unittest.skipUnless((Path("results/quant-cache") / qp.SOURCES["science"][1]).exists(),
                         "Requires the cached pinned science file")
    def test_no_omitted_figure_or_screen_to_holdout_leak(self):
        root = Path("results/quant-cache")
        if not all((root / sha).is_file() for _, sha in qp.SOURCES.values()):
            self.skipTest("Requires all four cached files")
        screen, holdout = [qp.prepare(name, root) for name in ("screen", "holdout")]
        for r in screen + holdout:
            if r["area"] == "science":
                with self.subTest(task=r["id"]):
                    self.assertNotRegex(r["prompt"], r"(?i)\b(?:as shown|figure|diagram)\b")
        self.assertEqual(len({r["prompt"] for r in screen + holdout}), 320)
        self.assertEqual(len({r["id"] for r in screen + holdout}), 320)
        self.assertEqual({r["area"] for r in screen}, {"finqa", "crux", "science", "bbeh"})
