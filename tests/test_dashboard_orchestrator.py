"""Offline tests for dashboard/ stdlib server, 5-rig orchestrator locking, recovery, and OpSec exporter."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.exporter import export_wave_markdown, opsec_scan
from dashboard.server import DashboardServerHandle


class TestDashboardAndOrchestrator(unittest.TestCase):
    def test_cluster_locking_parallel_dispatch_and_queue_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gate = threading.Event()
            started: list[tuple[str, str]] = []
            started_lock = threading.Lock()

            def fake_exec(stage, rec, rig, run_dir, progress_file, cancel_ev, on_event):
                with started_lock:
                    started.append((rec["id"], rig["id"]))
                on_event({"stage": stage, "status": "running", "completed": 5, "total": 10, "score_pct": 50.0, "tps": 42.5})
                # Hold spark-4x and mac-studio until released so we can assert spark-1 stays queued.
                if rig["id"] in ("spark-4x", "mac-studio"):
                    gate.wait(timeout=5.0)
                art = run_dir / f"{stage}.json"
                if stage == "ifbench_all":
                    art.write_text(json.dumps({
                        "schema": "openllms-mac/5", "panel": "ifbench-all", "model": rec["model"], "pack": rec["pack"],
                        "summary": {"state": "scored", "attempts": 300, "pass_pct": 78.5, "strict_pct": 70.0},
                    }), encoding="utf-8")
                return 0, str(art), ""

            with DashboardServerHandle(
                rigs_path=tmp / "rigs.json",
                db_path=tmp / "state.db",
                runs_root=tmp / "runs",
                stage_executor=fake_exec,
            ) as base_url, httpx.Client(base_url=base_url, trust_env=False, timeout=10.0) as client:
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/api/presets").status_code, 200)

                # Launch spark-4x (locks spark-1..4) AND mac-studio (should run in parallel).
                r_cluster = client.post("/api/runs", json={"rig_id": "spark-4x", "model": "m-big", "pack": "BF16", "stages": ["ifbench_all"]})
                r_mac = client.post("/api/runs", json={"rig_id": "mac-studio", "model": "m-mac", "pack": "Q8", "stages": ["ifbench_all"]})
                self.assertEqual(r_cluster.status_code, 200)
                self.assertEqual(r_mac.status_code, 200)
                id_cluster = r_cluster.json()["run"]["id"]
                id_mac = r_mac.json()["run"]["id"]

                # Launch spark-1 (member of spark-4x -> MUST stay queued).
                r_s1 = client.post("/api/runs", json={"rig_id": "spark-1", "model": "m-small", "pack": "FP4", "stages": ["ifbench_all"]})
                self.assertEqual(r_s1.status_code, 200)
                id_s1 = r_s1.json()["run"]["id"]

                time.sleep(0.25)
                state_cluster = client.get(f"/api/runs/{id_cluster}").json()["run"]
                state_mac = client.get(f"/api/runs/{id_mac}").json()["run"]
                state_s1 = client.get(f"/api/runs/{id_s1}").json()["run"]
                self.assertEqual(state_cluster["status"], "running")
                self.assertEqual(state_mac["status"], "running")
                self.assertEqual(state_s1["status"], "queued")
                self.assertEqual(state_cluster["stage_progress"][0]["completed"], 5)

                # Release cluster & mac -> spark-1 must auto-dispatch and finish.
                gate.set()
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    s1 = client.get(f"/api/runs/{id_s1}").json()["run"]
                    if s1["status"] == "done":
                        break
                    time.sleep(0.05)

                self.assertEqual(client.get(f"/api/runs/{id_cluster}").json()["run"]["status"], "done")
                self.assertEqual(client.get(f"/api/runs/{id_mac}").json()["run"]["status"], "done")
                self.assertEqual(client.get(f"/api/runs/{id_s1}").json()["run"]["status"], "done")

                lb = client.get("/api/leaderboard?include_aa_ref=true").json()
                self.assertEqual(len(lb["rows"]), 3)
                self.assertIn("aa_reference", lb)

                cmp_res = client.get(f"/api/compare?ref={id_cluster}&cand={id_s1}").json()
                self.assertIn("ifbench_all", cmp_res["pillar_deltas"])
                self.assertEqual(cmp_res["pillar_deltas"]["ifbench_all"]["delta_pp"], 0.0)

                exp = client.get(f"/api/runs/{id_cluster}/export?format=retina_json")
                self.assertEqual(exp.status_code, 200)
                exp_data = exp.json()
                self.assertEqual(exp_data["card"]["schema"], "openllms-card/v3.1")
                self.assertEqual(exp_data["validation_errors"], [])
                self.assertEqual(exp_data["opsec_hit_count"], 0)

    def test_reject_raw_secret_in_rig_config_and_orphan_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_secret = "sk-" + "ant-" + "1234567890abcdef123456"
            with DashboardServerHandle(
                rigs_path=tmp / "rigs.json",
                db_path=tmp / "state.db",
                runs_root=tmp / "runs",
            ) as base_url, httpx.Client(base_url=base_url, trust_env=False, timeout=10.0) as client:
                bad = client.post("/api/rigs", json={
                    "id": "bad-rig",
                    "kind": "cloud_api",
                    "provider": "openai",
                    "api_key_env": fake_secret,
                })
                self.assertEqual(bad.status_code, 400)

                # Simulate orphaned running job with dead PID.
                orphan_db = tmp / "orphan.db"
                from dashboard.state import DashboardStore

                st = DashboardStore(orphan_db)
                try:
                    st.create_run({
                        "id": "orphan-1", "rig_id": "spark-1", "provider": "local", "auth_mode": "none",
                        "transport": "http-v1", "model": "m", "pack": "p", "stages": ["ifbench_all"],
                        "status": "running", "pid": 99999999, "run_dir": str(tmp),
                    })
                    recovered = st.reconcile_orphaned_runs()
                    self.assertIn("orphan-1", recovered)
                    self.assertEqual(st.get_run("orphan-1")["status"], "failed")
                finally:
                    st.close()

    def test_opsec_scrub_in_wave_export(self) -> None:
        fake_ip = "192." + "168.1.44"
        fake_win = "C:" + "\\Users\\alice\\bench"
        fake_unix = "/home" + "/bob/run"
        fake_tok = "sk-" + "ant-" + "1234567890abcdef"
        fake_node = "spark" + "1"
        dirty_run = {
            "id": "r1",
            "model": f"TestModel-{fake_node}",
            "pack": f"Host {fake_ip} {fake_win} {fake_unix} {fake_tok}",
            "wave": "w24",
            "transport": "http-v1",
            "summary": {
                "scorecard_summary": {"headroom_v3_composite": 61.2, "headroom_v3_deterministic_composite": 59.0, "continuity_v2_composite": 70.1},
                "pillars": {"ifbench_all": {"score_pct": 75.0}},
                "speed": {"c1_off_tps": {"Code": 120.0, "Prose": 80.0}},
            },
        }
        res = export_wave_markdown(dirty_run)
        self.assertEqual(res["opsec_hit_count"], 0)
        self.assertEqual(opsec_scan(res["markdown"]), [])
        self.assertNotIn(fake_ip, res["markdown"])
        self.assertNotIn("sk-" + "ant-", res["markdown"])
        self.assertNotIn("alice", res["markdown"])
        # Slowest -> fastest check: Prose (80) must appear before Code (120).
        self.assertLess(res["markdown"].index("**Prose**"), res["markdown"].index("**Code**"))


if __name__ == "__main__":
    unittest.main()
