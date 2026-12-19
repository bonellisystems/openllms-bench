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


class Integrity(unittest.TestCase):
    def make_run(self):
        items = qp.prepare("svg", Path("."))
        run = dict(schema=mb.VERSION, model="stub", pack="base", panel="svg",
                   panel_sha256=mb.digest(items), items=items, wall_s=2, grade_s=0,
                   config=dict(smoke=False, concurrency=8, engine="e", settings="s",
                               base_revision="a", machine="m", timeout_s=10,
                               request=dict(temperature=0, top_p=1, max_tokens=10)),
                   ids=[r["id"] for r in items], areas=["svg"] * 8,
                   rows=[dict(id=r["id"], seconds=1, status="review", answer="<svg/>",
                              finish="stop") for r in items])
        with tempfile.TemporaryDirectory() as td:
            mb.save(Path(td), run)
            return qc.read(Path(td)/"svg.json")

    def test_report_rejects_changed_answer_even_with_equal_summary(self):
        run = self.make_run()
        mb.validate(run)
        run["rows"][0]["answer"] = "different"
        with self.assertRaises(ValueError):
            mb.validate(run)

    def test_report_rejects_a_consistently_shortened_batch(self):
        run = self.make_run()
        for key in ("ids", "areas", "items", "rows"):
            run[key].pop()
        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
            mb.save(Path(td), run)
            mb.validate(run)

    def test_duplicate_input_is_not_a_repeat(self):
        run = self.make_run()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            qc.write(d/"svg.json", run)
            with self.assertRaises(ValueError):
                mb.report(SimpleNamespace(runs=[d, d], out=d/"report", cross_model=False))

    def test_previous_schema_cannot_be_dropped_from_a_report(self):
        run = self.make_run()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            qc.write(d/"svg.json", run)
            qc.write(d/"screen.json", {"schema": "openllms-mac/0", "panel": "screen"})
            with self.assertRaises(ValueError):
                mb.report(SimpleNamespace(runs=[d], out=d/"report", cross_model=False))

    def test_infrastructure_failure_cannot_be_ranked(self):
        run = dict(panel="screen", pack="p", model="m", wall_s=120,
                   rows=[dict(status="timeout", seconds=120)])
        self.assertEqual(mb.overview(run)["state"], "invalid")

    def test_smoke_cannot_silently_tag_full_panels(self):
        with self.assertRaises(ValueError):
            mb.select("smoke,holdout")
