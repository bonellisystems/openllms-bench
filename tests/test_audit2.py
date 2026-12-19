"""Second-pass measurement regressions. No real accounts, servers or model weights."""
import asyncio
import copy
import io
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
import mac_load as load
import mac_panels as mp
import quant_compare as qc
import quant_panels as qp


class SyntheticServices(unittest.TestCase):
    def test_sql_count_needs_one_integer_cell(self):
        service = ops.Service.__new__(ops.Service)
        service.url, service.headers, service.db = "", {}, "synthetic"
        rule = dict(query="SELECT COUNT(*) FROM demo", expected_value=1, comparison_type="equals")
        for cells in ([], [[1, 2]], [[1], [1]], [[True]], [{"cnt": "1"}], [[None]]):
            with self.subTest(cells=cells):
                response = httpx.Response(200, request=httpx.Request("POST", "http://invalid.local"),
                                          json={"data": cells})
                service.client = SimpleNamespace(post=lambda *a, **kw: response)
                with self.assertRaises(ValueError):
                    service.check(rule)

    def test_malformed_batch_cannot_partially_change_state(self):
        good = {"id": "one", "function": {"name": "write", "arguments": "{}"}}
        for bad in (good, {"function": good["function"]}, {"id": "two", "type": "other"}):
            with self.subTest(bad=bad):
                msg = {"tool_calls": [good, bad]}
                body = {"choices": [{"message": msg, "finish_reason": "tool_calls"}]}
                response = httpx.Response(200, request=httpx.Request("POST", "http://invalid.local"), json=body)
                client = SimpleNamespace(post=lambda *a, **kw: response)
                row = ops.agent(dict(id="1", prompt="", system=""), client,
                                SimpleNamespace(timeout=10, model="m", url=""), {},
                                [{"function": {"name": "write"}}],
                                lambda *_: self.fail("Tool ran before batch validation"))
                self.assertEqual(row["status"], "format")

    def test_pop_request_applies_to_enabled_seed(self):
        cache = Path("results/quant-cache")
        if not all((cache / mp.SOURCES[key][1]).exists()
                   for key in ("calendar", "email", "drive", "hybrid", "seeds")):
            self.skipTest("Optional cached enterprise data")
        task = next(t for t in mp.enterprise(cache) if t["id"].endswith("77dd7cbb"))
        self.assertNotIn("if its off", task["prompt"])
        self.assertIn("ALL my mails", task["prompt"])
