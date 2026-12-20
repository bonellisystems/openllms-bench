"""Multi-rig parallel job orchestrator with automatic cluster locking and live progress ingestion."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from benchmarks.frontier_scorecard import (
    DETERMINISTIC_HEADROOM_PILLARS,
    FULL_HEADROOM_PILLARS,
    aggregate_artifacts,
)
from benchmarks.suites import GAMBIT_CATALOG
from benchmarks.provider_router import (
    default_auth_mode_for,
    is_cli_provider,
    is_cloud_or_strict_openai,
    redact_secrets,
    transport_for,
)
from dashboard.config import RigRegistry
from dashboard.state import DashboardStore, utc_now

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
DEFAULT_RUNS_ROOT = REPO_ROOT / "results" / "dashboard" / "runs"

_IQ_INDIVIDUAL: dict[str, tuple[str, str, str, int, str]] = {
    "iq_humaneval": ("HumanEval-164 Rush", "Coding & Terminal", "humaneval_rush", 164, "2"),
    "iq_apps": ("APPS-Competition (30)", "Coding & Terminal", "apps_competition", 30, "2"),
    "iq_aime": ("AIME 2025 + 2026 (60)", "Math & Science", "aime2025,aime2026", 60, "2"),
    "iq_gpqa": ("GPQA Diamond (198)", "Math & Science", "gpqa_diamond", 198, "2"),
    "iq_mmlu_pro": ("MMLU-Pro (200)", "General Reasoning", "mmlu_pro", 200, "2"),
    "iq_bfcl": ("BFCL v3 Tools (256)", "Agentic & Enterprise", "bfcl_v3", 256, "2"),
    "iq_ifeval": ("IFEval Strict (200)", "General Reasoning", "ifeval", 200, "2"),
    "iq_bbeh": ("BBEH Extra Hard (230)", "General Reasoning", "bbeh_extra_hard", 230, "2"),
    "iq_livebench": ("LiveBench (150)", "General Reasoning", "livebench", 150, "2"),
    "iq_musr": ("MuSR Deductive (150)", "General Reasoning", "musr_murder_mysteries,musr_object_placements,musr_team_allocation", 150, "2"),
}

STAGES: dict[str, dict[str, Any]] = {
    "iq_fast": {"label": "IQ Fast Gate (443)", "script": "iq_standard.py", "category": "intel", "family": "Suites & Quant", "provenance": "upstream_public", "modality": "text", "needs_inspect": True, "default_total": 443},
    "iq_v2": {"label": "Continuity IQ v2 (1,638)", "script": "iq_standard.py", "category": "intel", "family": "Suites & Quant", "provenance": "upstream_public", "modality": "text", "needs_inspect": True, "default_total": 1638},
    "iq_headroom": {"label": "IQ Headroom Slice (530)", "script": "iq_standard.py", "category": "intel", "family": "Suites & Quant", "provenance": "upstream_public", "modality": "text", "needs_inspect": True, "default_total": 530},
    **{
        k: {
            "label": lbl, "script": "iq_standard.py", "category": "intel",
            "family": fam, "provenance": "upstream_public", "modality": "text",
            "needs_inspect": True, "default_total": tot, "iq_only": only_arg, "iq_tier": tier_arg,
        }
        for k, (lbl, fam, only_arg, tot, tier_arg) in _IQ_INDIVIDUAL.items()
    },
    "quant_screen": {"label": "Paired Screen (64)", "script": "mac_bench.py", "category": "intel", "family": "Suites & Quant", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 64},
    "quant_holdout": {"label": "Paired Holdout (256)", "script": "mac_bench.py", "category": "intel", "family": "Suites & Quant", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 256},
    "ifbench_all": {"label": "IFBench (300)", "script": "mac_bench.py", "category": "intel", "family": "General Reasoning", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 300},
    "omniscience_all": {"label": "AA-Omniscience (300)", "script": "mac_bench.py", "category": "intel", "family": "General Reasoning", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 300},
    "benchcad": {"label": "BenchCAD QA (24)", "script": "mac_bench.py", "category": "intel", "family": "Visual Coding & 3D", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 24},
    "benchcad_all": {"label": "BenchCAD QA Full (2,400)", "script": "mac_bench.py", "category": "intel", "family": "Visual Coding & 3D", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 2400},
    "svg_visual": {"label": "Pelican & SVG Visual Coding (8)", "script": "mac_bench.py", "category": "intel", "family": "Visual Coding & 3D", "provenance": "open_reconstructed", "modality": "text", "needs_inspect": False, "default_total": 8},
    **{
        sid: {
            "label": meta["name"],
            "script": "full_gambit.py",
            "category": "gambit",
            "family": meta["family"],
            "provenance": meta["provenance"],
            "modality": meta["modality"],
            "needs_inspect": False,
            "default_total": meta["default_n"],
            "fast_total": meta["fast_n"],
            "aa_counterpart": meta.get("aa_counterpart", ""),
            "requires_hf_token": bool(meta.get("requires_hf_token")),
            "diagnostic_trait": bool(meta.get("diagnostic_trait")),
        }
        for sid, meta in GAMBIT_CATALOG.items()
    },
    "c1_5w": {"label": "Solo c=1 5-Workloads", "script": "c1_five_workloads.py", "category": "speed", "family": "Speed & Serving", "provenance": "serving", "modality": "text", "needs_inspect": False, "default_total": 45},
    "concurrency_slo": {"label": "Concurrency SLO Ladder", "script": "bench_concurrency.py", "category": "speed", "family": "Speed & Serving", "provenance": "serving", "modality": "text", "needs_inspect": False, "default_total": 8},
    "tool_audit": {"label": "Tool-Calling Audit", "script": "tool_audit.py", "category": "audit", "family": "Speed & Serving", "provenance": "serving", "modality": "text", "needs_inspect": False, "default_total": 7},
    "standard_prefill": {"label": "Prefill & Quality Bench", "script": "standard_bench.py", "category": "speed", "family": "Speed & Serving", "provenance": "serving", "modality": "text", "needs_inspect": False, "default_total": 9},
}

_ALL_GAMBIT_TEXT = [sid for sid, m in GAMBIT_CATALOG.items() if m["modality"] == "text" and not m.get("requires_hf_token")]
_ALL_GAMBIT_ALL = [sid for sid, m in GAMBIT_CATALOG.items() if not m.get("requires_hf_token")]

PRESETS: dict[str, dict[str, Any]] = {
    "full_gambit_all": {
        "label": "Full Gambit · ALL Zero-Docker (40+)",
        "description": "Every non-gated zero-Docker benchmark: IQ v2 + Holdout + IFBench + Omniscience + BenchCAD + SVG + all Upstream/Local-Sandbox/Open-RE suites + Speed & Audit",
        "stages": ["iq_v2", "quant_holdout", "ifbench_all", "omniscience_all", "benchcad", "svg_visual", *_ALL_GAMBIT_ALL, "c1_5w", "concurrency_slo", "tool_audit"],
    },
    "full_gambit_text": {
        "label": "Full Gambit · Text Only (Zero-Docker)",
        "description": "Full Gambit excluding Vision-only MMMU-Pro & VIALS-AA",
        "stages": ["iq_v2", "quant_holdout", "ifbench_all", "omniscience_all", "benchcad", "svg_visual", *_ALL_GAMBIT_TEXT, "c1_5w", "concurrency_slo", "tool_audit"],
    },
    "full_gambit_fast": {
        "label": "Full Gambit · Fast Sweep (All Families)",
        "description": "Rapid screening sweep across every single capability family (pair with Fast Mode)",
        "stages": ["iq_fast", "quant_screen", "ifbench_all", *_ALL_GAMBIT_TEXT, "tool_audit"],
    },
    "aa_full_coverage": {
        "label": "AA Full Taxonomy Coverage (Zero-Docker)",
        "description": "All Artificial Analysis-mapped Upstream Public + Local-Sandbox + Open-Reconstructed suites",
        "stages": ["iq_gpqa", "iq_mmlu_pro", "iq_aime", "ifbench_all", "omniscience_all", *_ALL_GAMBIT_ALL],
    },
    "tier1_fast_quant": {
        "label": "Tier 1 · Fast Quant Gate",
        "description": "IQ Fast (443) + Paired Screen (64) + IFBench (300) + Tool Audit (zero Docker)",
        "stages": ["iq_fast", "quant_screen", "ifbench_all", "tool_audit"],
    },
    "tier2_iq_v2": {
        "label": "Tier 2 · Continuity IQ v2",
        "description": "Full 10-pillar IQ v2 (1,638 items) via inspect_ai",
        "stages": ["iq_v2"],
    },
    "tier3_frontier_v3": {
        "label": "Tier 3 · Full Frontier IQ v3",
        "description": "IQ v2 (1,638) + Paired Holdout (256) + IFBench (300) + AA-Omniscience (300)",
        "stages": ["iq_v2", "quant_holdout", "ifbench_all", "omniscience_all"],
    },
    "headroom_only": {
        "label": "Headroom Anti-Saturation Suite",
        "description": "BBEH + LiveBench + MuSR + Holdout (256) + IFBench (300) + AA-Omniscience (300)",
        "stages": ["iq_headroom", "quant_holdout", "ifbench_all", "omniscience_all"],
    },
    "quant_paired": {
        "label": "Paired Quant Comparison",
        "description": "Screen (64) + Holdout (256) + IFBench (300) for McNemar A/B pack checks",
        "stages": ["quant_screen", "quant_holdout", "ifbench_all"],
    },
    "speed_wave": {
        "label": "Speed, SLO & Tool Audit",
        "description": "Solo c=1 5-Workloads + Concurrency SLO Ladder + Tool-Calling Audit",
        "stages": ["c1_5w", "concurrency_slo", "tool_audit"],
    },
}


def resolve_python_for(stage: str) -> str:
    """Prefer current interpreter; fall back to repo venv if inspect_ai is missing."""
    needs_inspect = bool(STAGES.get(stage, {}).get("needs_inspect"))
    if not needs_inspect:
        return sys.executable
    if importlib.util.find_spec("inspect_ai") is not None:
        return sys.executable
    candidates = (
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv" / "bin" / "python",
        REPO_ROOT / "results" / "independent" / "venv" / "Scripts" / "python.exe",
        REPO_ROOT / "results" / "independent" / "venv" / "bin" / "python",
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return sys.executable


class RigLockManager:
    """Tracks physical node locks (clusters lock all member nodes) and cloud/CLI concurrency caps."""

    def __init__(self, registry: RigRegistry) -> None:
        self.registry = registry
        self._lock = threading.Lock()
        self._node_owners: dict[str, str] = {}
        self._target_runs: dict[str, set[str]] = {}

    def _required_nodes(self, rig: dict[str, Any]) -> list[str]:
        kind = rig.get("kind", "local_rig")
        if kind == "local_cluster":
            return list(rig.get("members") or [rig["id"]])
        if kind == "local_rig":
            return [rig["id"]]
        return []

    def can_acquire(self, rig: dict[str, Any]) -> bool:
        with self._lock:
            return self._can_acquire_unlocked(rig)

    def _can_acquire_unlocked(self, rig: dict[str, Any]) -> bool:
        rid = rig["id"]
        nodes = self._required_nodes(rig)
        if nodes:
            return all(n not in self._node_owners for n in nodes)
        active = len(self._target_runs.get(rid, set()))
        cap = int(rig.get("max_concurrent_runs") or (1 if rig.get("kind") == "cli_headless" else 2))
        return active < cap

    def acquire(self, rig: dict[str, Any], run_id: str) -> bool:
        with self._lock:
            if not self._can_acquire_unlocked(rig):
                return False
            for n in self._required_nodes(rig):
                self._node_owners[n] = run_id
            self._target_runs.setdefault(rig["id"], set()).add(run_id)
            return True

    def release(self, rig_id: str, run_id: str) -> None:
        with self._lock:
            for n in [k for k, v in self._node_owners.items() if v == run_id]:
                del self._node_owners[n]
            if rig_id in self._target_runs:
                self._target_runs[rig_id].discard(run_id)
                if not self._target_runs[rig_id]:
                    del self._target_runs[rig_id]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "node_locks": dict(self._node_owners),
                "active_by_rig": {k: sorted(v) for k, v in self._target_runs.items()},
            }


def build_stage_command(
    stage: str,
    run_rec: dict[str, Any],
    rig: dict[str, Any],
    run_dir: Path,
    progress_file: Path,
) -> tuple[list[str], str]:
    """Construct the exact zero-Docker CLI command and expected JSON artifact path for a stage."""
    opts = run_rec.get("options") or {}
    py = resolve_python_for(stage)
    provider = run_rec["provider"]
    auth_mode = run_rec["auth_mode"]
    url = str(opts.get("url") or rig.get("base_url") or "")
    model = run_rec["model"]
    pack = run_rec["pack"]
    wave = run_rec.get("wave") or "wave"
    effort = str(opts.get("effort") or ("off" if provider == "local" else "default"))
    temperature = opts.get("temperature", 0.0)
    concurrency = int(opts.get("concurrency") or (2 if is_cli_provider(provider) else 16))
    api_key_env = str(opts.get("api_key_env") or rig.get("api_key_env") or "")
    token_cmd = str(opts.get("token_cmd") or rig.get("token_cmd") or "")

    if stage in ("iq_fast", "iq_v2", "iq_headroom") or stage in _IQ_INDIVIDUAL:
        if stage in _IQ_INDIVIDUAL:
            tier = _IQ_INDIVIDUAL[stage][4]
            only_arg = _IQ_INDIVIDUAL[stage][2]
        else:
            tier = "fast" if stage == "iq_fast" else "2"
            only_arg = "bbeh_extra_hard,livebench,musr_murder_mysteries,musr_object_placements,musr_team_allocation" if stage == "iq_headroom" else ""
        out_path = run_dir / f"{stage}.json"
        cmd = [
            py, str(BENCH_DIR / "iq_standard.py"),
            "--model", model,
            "--machine", rig["id"],
            "--label", f"{wave}-{stage}",
            "--pack", pack,
            "--engine", str(opts.get("engine") or f"{provider}:{rig['id']}"),
            "--effort", effort,
            "--concurrency", str(concurrency),
            "--tier", tier,
            "--provider", provider,
            "--auth-mode", auth_mode,
            "--log-dir", str(run_dir / f"{stage}-logs"),
            "--progress-file", str(progress_file),
            "--out", str(out_path),
        ]
        if effort not in ("", "default") and not is_cli_provider(provider):
            cmd.append("--send-effort")
        if temperature is not None:
            cmd.extend(["--temperature", str(temperature)])
        if url:
            cmd.extend(["--url", url])
        if api_key_env:
            cmd.extend(["--api-key-env", api_key_env])
        if token_cmd:
            cmd.extend(["--token-cmd", token_cmd])
        if only_arg:
            cmd.extend(["--only", only_arg])
        return cmd, str(out_path)

    if stage in ("quant_screen", "quant_holdout", "ifbench_all", "omniscience_all", "benchcad", "benchcad_all", "svg_visual"):
        suite_map = {
            "quant_screen": ("screen", "screen.json"),
            "quant_holdout": ("holdout", "holdout.json"),
            "ifbench_all": ("ifbench-all", "ifbench-all.json"),
            "omniscience_all": ("omniscience-all", "omniscience-all.json"),
            "benchcad": ("benchcad", "benchcad.json"),
            "benchcad_all": ("benchcad-all", "benchcad-all.json"),
            "svg_visual": ("svg", "svg.json"),
        }
        suite_name, json_name = suite_map[stage]
        out_dir = run_dir / f"mac_{stage}"
        cmd = [
            py, str(BENCH_DIR / "mac_bench.py"), "run",
            "--suite", suite_name,
            "--model", model,
            "--pack", pack,
            "--machine", rig["id"],
            "--engine", str(opts.get("engine") or f"{provider}:{rig['id']}"),
            "--base-revision", str(opts.get("base_revision") or wave),
            "--settings", str(opts.get("settings") or f"effort={effort},t={temperature}"),
            "--effort", effort,
            "--temperature", str(temperature if temperature is not None else 0.0),
            "--concurrency", str(concurrency),
            "--provider", provider,
            "--auth-mode", auth_mode,
            "--progress-file", str(progress_file),
            "--out", str(out_dir),
        ]
        if url:
            cmd.extend(["--url", url])
        if api_key_env:
            cmd.extend(["--api-key-env", api_key_env])
        if token_cmd:
            cmd.extend(["--token-cmd", token_cmd])
        if is_cloud_or_strict_openai(provider):
            cmd.append("--no-template-kwargs")
        return cmd, str(out_dir / json_name)

    if stage in GAMBIT_CATALOG:
        out_path = run_dir / f"{stage}.json"
        if is_cli_provider(provider):
            gambit_c = min(concurrency, 2)
        elif stage == "aa_lcr":
            gambit_c = 1
        elif GAMBIT_CATALOG[stage]["modality"] == "vision" and provider in ("local", "openai-compat"):
            gambit_c = 1
        else:
            gambit_c = min(max(1, concurrency), 16)
        cmd = [
            py, str(BENCH_DIR / "full_gambit.py"),
            "--suite", stage,
            "--model", model,
            "--provider", provider,
            "--auth-mode", auth_mode,
            "--effort", effort,
            "--temperature", str(temperature if temperature is not None else 0.0),
            "--concurrency", str(gambit_c),
            "--visuals-dir", str(run_dir / "visuals"),
            "--progress-file", str(progress_file),
            "--out", str(out_path),
        ]
        if url:
            cmd.extend(["--url", url])
        if api_key_env:
            cmd.extend(["--api-key-env", api_key_env])
        if token_cmd:
            cmd.extend(["--token-cmd", token_cmd])
        if opts.get("fast_mode"):
            cmd.append("--fast")
        if opts.get("judge_url") and opts.get("judge_model"):
            cmd.extend(["--judge-url", str(opts["judge_url"]), "--judge-model", str(opts["judge_model"])])
        if is_cloud_or_strict_openai(provider):
            cmd.append("--no-template-kwargs")
        return cmd, str(out_path)

    if stage == "c1_5w":
        out_path = run_dir / "c1_5w.json"
        cmd = [
            py, str(BENCH_DIR / "c1_five_workloads.py"),
            "--url", url,
            "--model", model,
            "--reps", str(opts.get("c1_reps") or 3),
            "--progress-file", str(progress_file),
            "--out", str(out_path),
        ]
        if is_cloud_or_strict_openai(provider):
            cmd.append("--no-template-kwargs")
        return cmd, str(out_path)

    if stage == "concurrency_slo":
        out_path = run_dir / "concurrency_slo.json"
        levels = str(opts.get("levels") or "1,2,4,8,16,32,64,128")
        cmd = [
            py, str(BENCH_DIR / "bench_concurrency.py"),
            "--backends", url,
            "--model", model,
            "--levels", levels,
            "--thinking", "off" if effort in ("", "default", "off") else effort,
            "--progress-file", str(progress_file),
            "--out", str(out_path),
        ]
        if is_cloud_or_strict_openai(provider):
            cmd.append("--no-template-kwargs")
        return cmd, str(out_path)

    if stage == "tool_audit":
        out_path = run_dir / "tool_audit.json"
        base_url = url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        cmd = [
            py, str(BENCH_DIR / "tool_audit.py"),
            "--url", base_url,
            "--model", model,
            "--label", f"{pack}-{wave}",
            "--progress-file", str(progress_file),
            "--out", str(out_path),
        ]
        if is_cloud_or_strict_openai(provider):
            cmd.extend(["--no-template-kwargs", "--skip-anthropic"])
        else:
            cmd.append("--thinking-both")
        return cmd, str(out_path)

    if stage == "standard_prefill":
        out_path = run_dir / "standard_bench.json"
        cmd = [
            py, str(BENCH_DIR / "standard_bench.py"),
            "--url", url,
            "--model", model,
            "--sections", "2,3,5",
            "--code-sandbox", "local",
            "--no-dashboard",
            "--out", str(out_path),
        ]
        if is_cloud_or_strict_openai(provider):
            cmd.append("--no-template-kwargs")
        return cmd, str(out_path)

    raise ValueError(f"Unknown stage {stage!r}")


def _read_json_safe(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def summarize_run_artifacts(run_rec: dict[str, Any], stage_artifacts: dict[str, str]) -> dict[str, Any]:
    """Aggregate all completed artifacts of a run into a unified Frontier IQ v3 scorecard summary."""
    iq_path = stage_artifacts.get("iq_v2") or stage_artifacts.get("iq_headroom") or stage_artifacts.get("iq_fast")
    ifbench_path = stage_artifacts.get("ifbench_all")
    omni_path = stage_artifacts.get("omniscience_judged") or stage_artifacts.get("omniscience_all")
    holdout_path = stage_artifacts.get("quant_holdout")
    c1_path = stage_artifacts.get("c1_5w")
    conc_path = stage_artifacts.get("concurrency_slo")
    ta_path = stage_artifacts.get("tool_audit")

    gambit_docs = {
        k: doc
        for k, path in stage_artifacts.items()
        if k in GAMBIT_CATALOG and path and (doc := _read_json_safe(path)) is not None
    }
    sc = aggregate_artifacts(
        model=run_rec["model"],
        pack=run_rec["pack"],
        machine=run_rec["rig_id"],
        wave=run_rec.get("wave") or "",
        provider=run_rec["provider"],
        auth_mode=run_rec["auth_mode"],
        transport=run_rec["transport"],
        is_frontier_baseline=bool(run_rec.get("is_frontier_baseline")),
        iq_doc=_read_json_safe(iq_path) if iq_path else None,
        ifbench_doc=_read_json_safe(ifbench_path) if ifbench_path else None,
        omniscience_doc=_read_json_safe(omni_path) if omni_path else None,
        holdout_doc=_read_json_safe(holdout_path) if holdout_path else None,
        c1_doc=_read_json_safe(c1_path) if c1_path else None,
        concurrency_doc=_read_json_safe(conc_path) if conc_path else None,
        tool_audit_doc=_read_json_safe(ta_path) if ta_path else None,
        gambit_docs=gambit_docs,
        receipt_paths={k: v for k, v in stage_artifacts.items() if v},
    )
    run_dir = Path(run_rec["run_dir"])
    if run_dir.is_dir():
        (run_dir / "frontier_scorecard.json").write_text(json.dumps(sc, indent=2) + "\n", encoding="utf-8")
    return {
        "scorecard_summary": sc["summary"],
        "pillars": sc["pillars"],
        "speed": sc["speed"],
        "receipt_paths": sc["receipt_paths"],
    }


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "nt":
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    except Exception:
        pass


StageExecutor = Callable[[str, dict[str, Any], dict[str, Any], Path, Path, threading.Event, Callable[[dict[str, Any]], None]], tuple[int, str, str]]


class Orchestrator:
    """Schedules parallel assessments across local rigs, clusters, cloud APIs, and CLIs."""

    def __init__(
        self,
        registry: RigRegistry,
        store: DashboardStore,
        *,
        runs_root: str | Path | None = None,
        stage_executor: StageExecutor | None = None,
    ) -> None:
        self.registry = registry
        self.store = store
        self.runs_root = Path(runs_root or DEFAULT_RUNS_ROOT)
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.locks = RigLockManager(registry)
        self._stage_executor = stage_executor
        self._state_lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_procs: dict[str, subprocess.Popen[str]] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []
        self.store.reconcile_orphaned_runs()

    def subscribe(self, cb: Callable[[dict[str, Any]], None]) -> None:
        with self._state_lock:
            self._subscribers.append(cb)

    def unsubscribe(self, cb: Callable[[dict[str, Any]], None]) -> None:
        with self._state_lock:
            if cb in self._subscribers:
                self._subscribers.remove(cb)

    def _broadcast(self, kind: str, payload: dict[str, Any], *, run_id: str | None = None, stage: str = "") -> None:
        ev_id = self.store.append_event(kind, payload, run_id=run_id, stage=stage)
        msg = {"id": ev_id, "kind": kind, "run_id": run_id, "stage": stage, "payload": payload, "ts": utc_now()}
        with self._state_lock:
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(msg)
            except Exception:
                pass

    def submit_run(self, spec: dict[str, Any]) -> dict[str, Any]:
        rig_id = str(spec.get("rig_id") or "").strip()
        rig = self.registry.get_rig(rig_id)
        if not rig:
            raise ValueError(f"Unknown rig_id {rig_id!r}")
        model = str(spec.get("model") or rig.get("default_model") or "").strip()
        if not model:
            raise ValueError("model is required")
        preset = str(spec.get("preset") or "")
        raw_stages = spec.get("stages")
        if raw_stages:
            stages = [str(s) for s in raw_stages]
        elif preset in PRESETS:
            stages = list(PRESETS[preset]["stages"])
        else:
            raise ValueError("Provide either a valid 'preset' or non-empty 'stages' list")
        unknown = [s for s in stages if s not in STAGES]
        if unknown:
            raise ValueError(f"Unknown stage(s): {unknown}")

        provider = str(spec.get("provider") or rig.get("provider") or "local")
        auth_mode = str(spec.get("auth_mode") or rig.get("auth_mode") or default_auth_mode_for(provider))
        transport = transport_for(provider, auth_mode)
        run_id = f"run-{uuid.uuid4().hex[:10]}"
        run_dir = self.runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        pack = str(spec.get("pack") or model).strip()
        wave = str(spec.get("wave") or "").strip()
        opts = dict(spec.get("options") or {})
        if rig.get("base_url") and not opts.get("url"):
            opts["url"] = rig["base_url"]
        if rig.get("api_key_env") and not opts.get("api_key_env"):
            opts["api_key_env"] = rig["api_key_env"]
        if rig.get("token_cmd") and not opts.get("token_cmd"):
            opts["token_cmd"] = rig["token_cmd"]
        if rig.get("cli_path") and not opts.get("cli_path"):
            opts["cli_path"] = rig["cli_path"]

        rec = self.store.create_run(
            {
                "id": run_id,
                "rig_id": rig_id,
                "provider": provider,
                "auth_mode": auth_mode,
                "transport": transport,
                "model": model,
                "pack": pack,
                "wave": wave,
                "preset": preset,
                "stages": stages,
                "status": "queued",
                "is_frontier_baseline": bool(spec.get("is_frontier_baseline")),
                "options": opts,
                "run_dir": str(run_dir),
            }
        )
        self._broadcast("run_queued", {"rig_id": rig_id, "model": model, "pack": pack, "stages": stages}, run_id=run_id)
        self.dispatch_pending()
        return self.store.get_run(run_id) or rec

    def submit_batch(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        rig_ids = spec.get("rig_ids")
        if not rig_ids:
            return [self.submit_run(spec)]
        created: list[dict[str, Any]] = []
        for rid in rig_ids:
            sub = dict(spec)
            sub.pop("rig_ids", None)
            sub["rig_id"] = rid
            models_map = spec.get("models_by_rig") or {}
            if isinstance(models_map, dict) and models_map.get(rid):
                sub["model"] = models_map[rid]
            created.append(self.submit_run(sub))
        return created

    def dispatch_pending(self) -> list[str]:
        dispatched: list[str] = []
        queued = self.store.list_runs(status="queued", limit=100)
        # FIFO order (list_runs returns newest first)
        for rec in reversed(queued):
            rid = rec["rig_id"]
            rig = self.registry.get_rig(rid)
            if not rig:
                self.store.update_run(rec["id"], status="failed", error=f"Rig {rid!r} removed", finished_at=utc_now())
                continue
            if not self.locks.acquire(rig, rec["id"]):
                continue
            cancel_ev = threading.Event()
            with self._state_lock:
                self._cancel_events[rec["id"]] = cancel_ev
            self.store.update_run(rec["id"], status="running", started_at=utc_now())
            t = threading.Thread(target=self._run_worker, args=(rec["id"], rig, cancel_ev), daemon=True)
            with self._state_lock:
                self._workers[rec["id"]] = t
            t.start()
            dispatched.append(rec["id"])
            self._broadcast("locks_updated", self.locks.snapshot(), run_id=rec["id"])
        return dispatched

    def cancel_run(self, run_id: str) -> dict[str, Any] | None:
        rec = self.store.get_run(run_id)
        if not rec:
            return None
        if rec["status"] == "queued":
            updated = self.store.update_run(run_id, status="cancelled", finished_at=utc_now(), error="Cancelled while queued")
            self._broadcast("run_cancelled", {"status": "cancelled"}, run_id=run_id)
            return updated
        if rec["status"] in ("running", "scoring"):
            with self._state_lock:
                ev = self._cancel_events.get(run_id)
                proc = self._active_procs.get(run_id)
            if ev is not None:
                ev.set()
            if proc is not None:
                _terminate_proc(proc)
            return self.store.get_run(run_id)
        return rec

    def _run_subprocess_stage(
        self,
        stage: str,
        rec: dict[str, Any],
        rig: dict[str, Any],
        run_dir: Path,
        progress_file: Path,
        cancel_ev: threading.Event,
        on_event: Callable[[dict[str, Any]], None],
    ) -> tuple[int, str, str]:
        cmd, artifact_path = build_stage_command(stage, rec, rig, run_dir, progress_file)
        log_path = run_dir / f"{stage}.log"
        # Record sanitized command header in log
        with log_path.open("a", encoding="utf-8") as log_fh:
            log_fh.write(f"$ {redact_secrets(' '.join(cmd))}\n")
            log_fh.flush()
            popen_kwargs: dict[str, Any] = {
                "cwd": str(REPO_ROOT),
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
                "text": True,
            }
            if rec["provider"] in ("local", "openai-compat"):
                env_name = str((rec.get("options") or {}).get("api_key_env") or rig.get("api_key_env") or "")
                tok = os.environ.get(env_name, "") if env_name else ""
                if tok:
                    child_env = os.environ.copy()
                    child_env["OPENLLMS_API_KEY"] = tok
                    child_env["OPENAI_API_KEY"] = tok
                    popen_kwargs["env"] = child_env
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kwargs)
            self.store.update_run(rec["id"], pid=proc.pid)
            with self._state_lock:
                self._active_procs[rec["id"]] = proc
            offset = progress_file.stat().st_size if progress_file.is_file() else 0
            try:
                while proc.poll() is None:
                    if cancel_ev.is_set():
                        _terminate_proc(proc)
                        return -1, artifact_path, "Cancelled by user"
                    offset = self._drain_progress_file(progress_file, offset, on_event)
                    time.sleep(0.4)
                offset = self._drain_progress_file(progress_file, offset, on_event)
                rc = proc.returncode or 0
                if rc == 0 and stage == "omniscience_all":
                    opts = rec.get("options") or {}
                    if opts.get("judge_model") and (opts.get("judge_url") or opts.get("judge_provider", "local") != "local"):
                        judged_dir = run_dir / "mac_omniscience_judged"
                        jcmd = [
                            resolve_python_for(stage),
                            str(BENCH_DIR / "mac_bench.py"),
                            "judge",
                            artifact_path,
                            "--judge-model", str(opts["judge_model"]),
                            "--judge-revision", str(opts.get("judge_revision") or "v1"),
                            "--provider", str(opts.get("judge_provider") or "local"),
                            "--out", str(judged_dir),
                        ]
                        if opts.get("judge_url"):
                            jcmd.extend(["--url", str(opts["judge_url"])])
                        if opts.get("judge_api_key_env"):
                            jcmd.extend(["--api-key-env", str(opts["judge_api_key_env"])])
                        jproc = subprocess.Popen(jcmd, cwd=str(REPO_ROOT), stdout=log_fh, stderr=subprocess.STDOUT, text=True)
                        jrc = jproc.wait()
                        if jrc == 0 and (judged_dir / "omniscience-all.json").is_file():
                            artifact_path = str(judged_dir / "omniscience-all.json")
                err_msg = "" if rc == 0 else f"Stage {stage} exited with code {rc}"
                return rc, artifact_path, err_msg
            finally:
                with self._state_lock:
                    self._active_procs.pop(rec["id"], None)

    @staticmethod
    def _drain_progress_file(path: Path, offset: int, on_event: Callable[[dict[str, Any]], None]) -> int:
        if not path.is_file():
            return offset
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(offset)
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                        if isinstance(ev, dict):
                            on_event(ev)
                    except ValueError:
                        pass
                return fh.tell()
        except OSError:
            return offset

    def _run_worker(self, run_id: str, rig: dict[str, Any], cancel_ev: threading.Event) -> None:
        stage_artifacts: dict[str, str] = {}
        final_status = "done"
        final_error = ""
        try:
            rec = self.store.get_run(run_id)
            if not rec:
                return
            run_dir = Path(rec["run_dir"])
            run_dir.mkdir(parents=True, exist_ok=True)
            progress_file = run_dir / "progress.jsonl"
            executor = self._stage_executor or self._run_subprocess_stage
            self._broadcast("run_started", {"rig_id": rig["id"], "model": rec["model"]}, run_id=run_id)

            for stage in rec["stages"]:
                if cancel_ev.is_set():
                    final_status = "cancelled"
                    final_error = "Cancelled by user"
                    break
                default_total = int(STAGES.get(stage, {}).get("default_total") or 0)
                self.store.upsert_stage(run_id, stage, status="running", total=default_total, message="Starting")
                self._broadcast("stage_progress", {"stage": stage, "status": "running", "completed": 0, "total": default_total}, run_id=run_id, stage=stage)

                def _on_ev(ev: dict[str, Any], st: str = stage) -> None:
                    self.store.upsert_stage(
                        run_id,
                        st,
                        status=str(ev.get("status") or "running"),
                        pillar=str(ev.get("pillar") or ""),
                        completed=int(ev.get("completed") or 0),
                        total=int(ev.get("total") or default_total),
                        score_pct=ev.get("score_pct"),
                        tps=ev.get("tps"),
                        leaks=int(ev.get("leaks") or 0),
                        errors=int(ev.get("errors") or 0),
                        message=redact_secrets(str(ev.get("message") or "")),
                    )
                    self._broadcast("stage_progress", {**ev, "stage": st}, run_id=run_id, stage=st)

                rc, art_path, err = executor(stage, rec, rig, run_dir, progress_file, cancel_ev, _on_ev)
                if cancel_ev.is_set() or rc == -1:
                    self.store.upsert_stage(run_id, stage, status="cancelled", message="Cancelled")
                    final_status = "cancelled"
                    final_error = "Cancelled by user"
                    break
                if rc != 0:
                    self.store.upsert_stage(run_id, stage, status="failed", errors=1, message=redact_secrets(err), artifact_path=art_path)
                    final_status = "failed"
                    final_error = redact_secrets(err)
                    break
                stage_artifacts[stage] = art_path
                cur_row = next((s for s in (self.store.get_run(run_id) or {}).get("stage_progress", []) if s["stage"] == stage), {})
                tot = max(int(cur_row.get("total") or 0), default_total)
                self.store.upsert_stage(
                    run_id,
                    stage,
                    status="done",
                    completed=tot,
                    total=tot,
                    artifact_path=art_path,
                    message="Completed",
                )
                self._broadcast("stage_done", {"stage": stage, "status": "done", "artifact_path": art_path}, run_id=run_id, stage=stage)

            # Aggregate whatever verified artifacts exist
            rec_now = self.store.get_run(run_id)
            if rec_now and stage_artifacts:
                summary = summarize_run_artifacts(rec_now, stage_artifacts)
                self.store.update_run(run_id, summary=summary)
        except Exception as exc:
            final_status = "failed"
            final_error = redact_secrets(f"{type(exc).__name__}: {exc}")
        finally:
            self.store.update_run(
                run_id,
                status=final_status,
                pid=None,
                error=final_error,
                finished_at=utc_now(),
            )
            self.locks.release(rig["id"], run_id)
            with self._state_lock:
                self._cancel_events.pop(run_id, None)
                self._workers.pop(run_id, None)
            self._broadcast("run_finished", {"status": final_status, "error": final_error, "locks": self.locks.snapshot()}, run_id=run_id)
            self.dispatch_pending()

    def import_existing_results(self, scan_dir: str | Path, *, allowed_roots: tuple[Path, ...] | None = None) -> list[dict[str, Any]]:
        """Scan saved benchmark JSON receipts safely inside repo results/ or machines/."""
        target = Path(scan_dir).resolve()
        roots = allowed_roots or ((REPO_ROOT / "results").resolve(), (REPO_ROOT / "machines").resolve())
        if not any(target == r or r in target.parents for r in roots):
            raise ValueError("Import path must stay inside results/ or machines/")
        if not target.is_dir():
            raise FileNotFoundError(f"Directory not found: {target}")

        imported: list[dict[str, Any]] = []
        existing_receipts = {
            json.dumps(r.get("summary", {}).get("receipt_paths", {}), sort_keys=True)
            for r in self.store.list_runs(limit=500)
        }
        for jf in sorted(target.rglob("*.json")):
            doc = _read_json_safe(jf)
            if not doc:
                continue
            schema = str(doc.get("schema") or "")
            if schema.startswith("openllms-frontier-scorecard/3."):
                rec_key = json.dumps(doc.get("receipt_paths") or {"scorecard": str(jf)}, sort_keys=True)
                if rec_key in existing_receipts:
                    continue
                existing_receipts.add(rec_key)
                run_id = f"imp-{uuid.uuid4().hex[:10]}"
                rec = self.store.create_run(
                    {
                        "id": run_id,
                        "rig_id": str(doc.get("machine") or "imported"),
                        "provider": str(doc.get("provider") or "local"),
                        "auth_mode": str(doc.get("auth_mode") or "none"),
                        "transport": str(doc.get("transport") or "http-v1"),
                        "model": str(doc.get("model") or "unknown"),
                        "pack": str(doc.get("pack") or doc.get("model") or "imported"),
                        "wave": str(doc.get("wave") or ""),
                        "preset": "imported",
                        "stages": [],
                        "status": "done",
                        "is_frontier_baseline": bool(doc.get("is_frontier_baseline")),
                        "summary": {
                            "scorecard_summary": doc.get("summary") or {},
                            "pillars": doc.get("pillars") or {},
                            "speed": doc.get("speed") or {},
                            "receipt_paths": doc.get("receipt_paths") or {"scorecard": str(jf)},
                        },
                        "run_dir": str(jf.parent),
                        "started_at": doc.get("started_at"),
                        "finished_at": doc.get("finished_at") or utc_now(),
                    }
                )
                imported.append(rec)
            elif schema.startswith("openllms-iq-standard/"):
                rp = {"iq_json": str(jf)}
                rec_key = json.dumps(rp, sort_keys=True)
                if rec_key in existing_receipts:
                    continue
                existing_receipts.add(rec_key)
                sc = aggregate_artifacts(iq_doc=doc, receipt_paths=rp)
                run_id = f"imp-{uuid.uuid4().hex[:10]}"
                rec = self.store.create_run(
                    {
                        "id": run_id,
                        "rig_id": str(sc.get("machine") or "imported"),
                        "provider": str(sc.get("provider") or "local"),
                        "auth_mode": str(sc.get("auth_mode") or "none"),
                        "transport": str(sc.get("transport") or "http-v1"),
                        "model": str(sc.get("model") or "unknown"),
                        "pack": str(sc.get("pack") or "imported"),
                        "wave": str(doc.get("label") or ""),
                        "preset": "imported_iq",
                        "stages": [],
                        "status": "done",
                        "summary": {
                            "scorecard_summary": sc["summary"],
                            "pillars": sc["pillars"],
                            "speed": sc["speed"],
                            "receipt_paths": rp,
                        },
                        "run_dir": str(jf.parent),
                        "started_at": doc.get("started_at"),
                        "finished_at": doc.get("finished_at") or utc_now(),
                    }
                )
                imported.append(rec)
        return imported

    def read_logs(self, run_id: str, stage: str = "", tail: int = 200) -> dict[str, Any]:
        rec = self.store.get_run(run_id)
        if not rec:
            raise FileNotFoundError(f"Unknown run {run_id!r}")
        run_dir = Path(rec["run_dir"])
        if stage:
            log_file = run_dir / f"{stage}.log"
            files = [log_file] if log_file.is_file() else []
        else:
            files = sorted(run_dir.glob("*.log"))
        out: dict[str, str] = {}
        for f in files:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            out[f.stem] = redact_secrets("\n".join(lines[-max(1, min(tail, 2000)):]))
        return {"run_id": run_id, "logs": out}


def build_leaderboard(store: DashboardStore) -> list[dict[str, Any]]:
    """Build normalized leaderboard rows for all runs with scored artifacts."""
    rows: list[dict[str, Any]] = []
    for r in store.list_runs(limit=500):
        summ = r.get("summary") or {}
        sc_sum = summ.get("scorecard_summary") or {}
        pillars = summ.get("pillars") or {}
        speed = summ.get("speed") or {}
        if not pillars and not speed and r["status"] != "done":
            continue
        rows.append(
            {
                "id": r["id"],
                "rig_id": r["rig_id"],
                "provider": r["provider"],
                "auth_mode": r["auth_mode"],
                "transport": r["transport"],
                "model": r["model"],
                "pack": r["pack"],
                "wave": r["wave"],
                "status": r["status"],
                "is_frontier_baseline": r["is_frontier_baseline"],
                "headroom_v3": sc_sum.get("headroom_v3_composite"),
                "headroom_det_5p": sc_sum.get("headroom_v3_deterministic_composite"),
                "continuity_v2": sc_sum.get("continuity_v2_composite"),
                "gambit_upstream": sc_sum.get("gambit_upstream_composite"),
                "gambit_recon": sc_sum.get("gambit_reconstructed_composite"),
                "family_scores": sc_sum.get("family_scores") or {},
                "det_pillars_scored": sc_sum.get("headroom_deterministic_pillars_scored", 0),
                "det_pillars_total": len(DETERMINISTIC_HEADROOM_PILLARS),
                "full_pillars_scored": sc_sum.get("headroom_full_pillars_scored", 0),
                "full_pillars_total": len(FULL_HEADROOM_PILLARS),
                "pillars": {
                    pid: {
                        "score_pct": p.get("score_pct"),
                        "strict_pct": p.get("strict_pct"),
                        "hallucination_pct": p.get("hallucination_pct"),
                        "accuracy_pct": p.get("accuracy_pct"),
                        "dsml_leaks": p.get("dsml_leaks"),
                        "n": p.get("n"),
                    }
                    for pid, p in pillars.items()
                    if isinstance(p, dict)
                },
                "dsml_leaks": sc_sum.get("dsml_leaks"),
                "solo_off_median_tps": speed.get("c1_off_median_tps"),
                "max_slo_concurrency": speed.get("max_slo_concurrency"),
                "max_slo_agg_tok_s": speed.get("max_slo_agg_tok_s"),
                "finished_at": r.get("finished_at") or r.get("created_at"),
            }
        )
    rows.sort(
        key=lambda x: (
            x["headroom_v3"] is not None,
            x["headroom_v3"] if x["headroom_v3"] is not None else -1.0,
            x["headroom_det_5p"] if x["headroom_det_5p"] is not None else -1.0,
            x["continuity_v2"] if x["continuity_v2"] is not None else -1.0,
        ),
        reverse=True,
    )
    return rows
