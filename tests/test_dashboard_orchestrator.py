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

    def test_bulk_update_test_endpoint_and_write_only_dotenv(self) -> None:
        import os
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_key = "sk-" + "ant-" + "unit-test-secret-987654321"
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ANTHROPIC_API_KEY", None)
                with DashboardServerHandle(
                    rigs_path=tmp / "rigs.json",
                    dotenv_path=tmp / ".env",
                    db_path=tmp / "state.db",
                    runs_root=tmp / "runs",
                ) as base_url, httpx.Client(base_url=base_url, trust_env=False, timeout=10.0) as client:
                    # Bulk update spark-1 URL
                    bulk = client.post("/api/rigs/bulk", json={"rigs": [{"id": "spark-1", "base_url": "http://127.0.0.1:9991/v1", "label": "Spark One"}]})
                    self.assertEqual(bulk.status_code, 200)
                    rigs = client.get("/api/rigs").json()["rigs"]
                    s1 = next(r for r in rigs if r["id"] == "spark-1")
                    self.assertEqual(s1["base_url"], "http://127.0.0.1:9991/v1")
                    self.assertEqual(s1["label"], "Spark One")

                    # Test endpoint on unsaved cloud rig -> models MUST be empty (never default_model!)
                    tst = client.post("/api/rigs/test", json={
                        "id": "anthropic-api", "label": "Anthropic API", "kind": "cloud_api",
                        "provider": "anthropic", "auth_mode": "api_key", "api_key_env": "ANTHROPIC_API_KEY",
                        "default_model": "claude-opus-5-5",
                    })
                    self.assertEqual(tst.status_code, 200)
                    self.assertEqual(tst.json()["health"]["status"], "needs_key")
                    self.assertEqual(tst.json()["health"]["models"], [])

                    # Save API key via write-only /api/env -> never echoed back, flips health to configured
                    save = client.post("/api/env", json={"name": "ANTHROPIC_API_KEY", "value": fake_key})
                    self.assertEqual(save.status_code, 200)
                    self.assertNotIn(fake_key, save.text)
                    self.assertTrue(save.json()["vars"]["ANTHROPIC_API_KEY"]["is_set"])

                    get_env = client.get("/api/env")
                    self.assertNotIn(fake_key, get_env.text)
                    self.assertEqual(get_env.json()["vars"]["ANTHROPIC_API_KEY"]["source"], "dotenv")

                    tst2 = client.post("/api/rigs/test", json={
                        "id": "anthropic-api", "label": "Anthropic API", "kind": "cloud_api",
                        "provider": "anthropic", "auth_mode": "api_key", "api_key_env": "ANTHROPIC_API_KEY",
                    })
                    self.assertEqual(tst2.json()["health"]["status"], "configured")

                    # Clear API key -> flips back to needs_key
                    clr = client.post("/api/env", json={"name": "ANTHROPIC_API_KEY", "value": ""})
                    self.assertEqual(clr.status_code, 200)
                    self.assertFalse(clr.json()["vars"]["ANTHROPIC_API_KEY"]["is_set"])

                    # Custom rig api_key_env surfaces in GET /api/env, and empty-URL member returns cluster_member
                    client.post("/api/rigs/bulk", json={"rigs": [
                        {"id": "spark-1", "api_key_env": "MY_NODE_TOKEN"},
                        {"id": "spark-2", "base_url": ""},
                    ]})
                    env_custom = client.get("/api/env").json()["vars"]
                    self.assertIn("MY_NODE_TOKEN", env_custom)
                    self.assertFalse(env_custom["MY_NODE_TOKEN"]["is_set"])

                    from dashboard.config import probe_all_rigs
                    import asyncio
                    health_map = asyncio.run(probe_all_rigs(client.get("/api/rigs").json()["rigs"], timeout_s=0.5))
                    self.assertEqual(health_map["spark-2"]["status"], "cluster_member")
                    self.assertIn("spark-4x", health_map["spark-2"]["detail"])

    def test_security_csrf_content_type_logs_pid_batch_and_coalescing(self) -> None:
        import os
        from dashboard.orchestrator import _build_iq_command, build_stage_command
        from dashboard.state import pid_is_alive

        self.assertTrue(pid_is_alive(os.getpid()))
        self.assertFalse(pid_is_alive(99999999))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with DashboardServerHandle(
                rigs_path=tmp / "rigs.json",
                dotenv_path=tmp / ".env",
                db_path=tmp / "state.db",
                runs_root=tmp / "runs",
                stage_executor=lambda *a: (0, "", ""),
            ) as base_url, httpx.Client(base_url=base_url, trust_env=False, timeout=10.0) as client:
                # CSRF cross-origin rejected (403)
                r_csrf = client.post(
                    "/api/rigs",
                    headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
                    json={"id": "x"},
                )
                self.assertEqual(r_csrf.status_code, 403)

                # Non-JSON Content-Type rejected (415)
                r_ct = client.post(
                    "/api/rigs",
                    headers={"Content-Type": "text/plain"},
                    content='{"id":"x"}',
                )
                self.assertEqual(r_ct.status_code, 415)

                # Local-only stage rejected on cli-claude
                r_cli_bad = client.post("/api/runs", json={
                    "rig_id": "cli-claude", "model": "opus", "pack": "p", "stages": ["c1_5w"],
                })
                self.assertEqual(r_cli_bad.status_code, 400)

                # Atomic submit_batch rejects entire batch if one rig is incompatible
                r_batch_bad = client.post("/api/runs", json={
                    "rig_ids": ["spark-1", "cli-claude"], "model": "m", "pack": "p", "stages": ["concurrency_slo"],
                })
                self.assertEqual(r_batch_bad.status_code, 400)
                self.assertEqual(client.get("/api/runs").json()["runs"], [])

                # Create a valid run and verify read_logs path traversal -> 400
                r_ok = client.post("/api/runs", json={
                    "rig_id": "spark-1", "model": "m", "pack": "p", "stages": ["ifbench_all"],
                })
                self.assertEqual(r_ok.status_code, 200)
                run_id = r_ok.json()["run"]["id"]
                self.assertEqual(client.get(f"/api/runs/{run_id}/logs?stage=..%2Fsecret").status_code, 400)

            # Verify IQ coalescing command & standard_prefill --label
            rd = tmp / "cmd"
            rd.mkdir()
            pf = rd / "progress.jsonl"
            rig = {"id": "spark-1", "base_url": "http://127.0.0.1:8888/v1"}
            rec = {"model": "m", "pack": "Q8", "wave": "w9", "provider": "local", "auth_mode": "none", "options": {"effort": "low", "temperature": 0.0}}
            iq_cmd, _ = _build_iq_command("iq_subset", ["iq_bbeh", "iq_livebench"], rec, rig, rd, pf)
            self.assertIn("--only", iq_cmd)
            self.assertEqual(iq_cmd[iq_cmd.index("--only") + 1], "bbeh_extra_hard,livebench")
            pf_cmd, _ = build_stage_command("standard_prefill", rec, rig, rd, pf)
            self.assertIn("--label", pf_cmd)
            self.assertEqual(pf_cmd[pf_cmd.index("--label") + 1], "Q8-w9")

    def test_peak_slo_stage_pipelining_respects_resource_classes_and_solo_speed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            obs_lock = threading.Lock()
            active_now: set[str] = set()
            snapshots: list[tuple[str, float, float, set[str]]] = []
            max_phase2_concurrent = 0
            phase2_set = {"math_500", "global_mmlu_lite", "vials_vision", "mmmu_pro", "aa_lcr", "mlcr_aa"}
            solo_set = {"c1_5w", "tool_audit"}

            def fake_exec(stage, rec, rig, run_dir, progress_file, cancel_ev, on_event):
                nonlocal max_phase2_concurrent
                t_s = time.monotonic()
                with obs_lock:
                    active_now.add(stage)
                    snap = set(active_now)
                    if stage in phase2_set:
                        max_phase2_concurrent = max(max_phase2_concurrent, len(snap & phase2_set))
                time.sleep(0.12)
                t_e = time.monotonic()
                with obs_lock:
                    snapshots.append((stage, t_s, t_e, snap))
                    active_now.discard(stage)
                art = run_dir / f"{stage}.json"
                art.write_text(json.dumps({
                    "schema": "openllms-gambit/1.0",
                    "suite": stage,
                    "summary": {"state": "scored", "n": 1, "passed": 1, "errors": 0, "leaks": 0, "score_pct": 100.0},
                }), encoding="utf-8")
                return 0, str(art), ""

            with DashboardServerHandle(
                rigs_path=tmp / "rigs.json",
                db_path=tmp / "state.db",
                runs_root=tmp / "runs",
                stage_executor=fake_exec,
            ) as base_url, httpx.Client(base_url=base_url, trust_env=False, timeout=10.0) as client:
                r_upd = client.post("/api/rigs", json={
                    "id": "spark-4x",
                    "label": "Spark 4x Test",
                    "kind": "local_cluster",
                    "provider": "local",
                    "auth_mode": "none",
                    "base_url": "http://127.0.0.1:18888/v1",
                    "members": ["spark-1", "spark-2", "spark-3", "spark-4"],
                    "peak_slo_concurrency": 64,
                    "default_model": "m-test",
                })
                self.assertEqual(r_upd.status_code, 200)
                stages = ["math_500", "global_mmlu_lite", "vials_vision", "mmmu_pro", "aa_lcr", "mlcr_aa", "c1_5w", "tool_audit"]
                r_run = client.post("/api/runs", json={
                    "rig_id": "spark-4x", "model": "m-test", "pack": "Native", "stages": stages,
                    "options": {"judge_provider": "anthropic", "judge_model": "claude-haiku-4-5-20251001"},
                })
                self.assertEqual(r_run.status_code, 200, r_run.text)
                run_id = r_run.json()["run"]["id"]

                deadline = time.time() + 10.0
                run_doc = None
                while time.time() < deadline:
                    run_doc = client.get(f"/api/runs/{run_id}").json()["run"]
                    if run_doc["status"] in ("done", "failed", "cancelled"):
                        break
                    time.sleep(0.05)

                self.assertIsNotNone(run_doc)
                self.assertEqual(run_doc["status"], "done")
                self.assertEqual(len([s for s in run_doc["stage_progress"] if s["status"] == "done"]), 8)
                self.assertGreaterEqual(max_phase2_concurrent, 2)
                for st, _ts, _te, snap in snapshots:
                    self.assertFalse({"vials_vision", "mmmu_pro"}.issubset(snap), snap)
                    self.assertFalse({"aa_lcr", "mlcr_aa"}.issubset(snap), snap)
                    if st in solo_set:
                        self.assertEqual(snap, {st}, f"{st} overlapped with {snap}")
                max_p2_end = max(te for st, _ts, te, _snap in snapshots if st in phase2_set)
                min_solo_start = min(ts for st, ts, _te, _snap in snapshots if st in solo_set)
                self.assertGreaterEqual(min_solo_start, max_p2_end)
                tel = run_doc["summary"]["scorecard_summary"]["telemetry"]
                self.assertIsNotNone(tel.get("active_wall_s"))
                self.assertGreater(tel["active_wall_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
