"""Multi-rig parallel job orchestrator with automatic cluster locking, IQ coalescing, and live progress ingestion."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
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
from benchmarks.provider_router import (
    AUTH_MODES,
    DEFAULT_API_KEY_ENVS,
    PROVIDERS,
    default_auth_mode_for,
    is_cli_provider,
    is_cloud_or_strict_openai,
    redact_secrets,
    transport_for,
)
from benchmarks.suites import GAMBIT_CATALOG
from dashboard.config import RigRegistry
from dashboard.state import DashboardStore, utc_now

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
DEFAULT_RUNS_ROOT = REPO_ROOT / "results" / "dashboard" / "runs"

_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_URL_USERINFO_RE = re.compile(r"(https?://)([^/\s:@]+):([^/\s@]+)@", re.IGNORECASE)
_CLOUD_SECRET_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "XAI_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENLLMS_BRIDGE_TOKEN",
)
_HF_SECRET_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")

_SOLO_SPEED_AND_AUDIT_STAGES = frozenset({"c1_5w", "concurrency_slo", "tool_audit", "standard_prefill"})
_STAGE_RESOURCE_CLASSES: dict[str, frozenset[str]] = {
    "vials_vision": frozenset({"vision"}),
    "mmmu_pro": frozenset({"vision"}),
    "screenspot_pro": frozenset({"vision"}),
    "browser_cua_re": frozenset({"vision", "browser"}),
    "aa_lcr": frozenset({"long_ctx"}),
    "mlcr_aa": frozenset({"long_ctx"}),
    "code2video_re": frozenset({"long_ctx"}),
    "voxel_worlds_re": frozenset({"browser", "long_ctx"}),
    "aa_3d_re": frozenset({"browser", "long_ctx"}),
    "cyan_spaceport_3d": frozenset({"browser", "long_ctx"}),
}
_PHASE2_PRIORITY: dict[str, int] = {
    "vials_vision": 1,
    "hle_diamond": 2,
    "ifbench_all": 3,
    "mmmu_pro": 4,
    "quant_holdout": 5,
    "livecode_local": 6,
    "aa_lcr": 7,
    "screenspot_pro": 8,
    "mlcr_aa": 9,
    "browser_cua_re": 10,
    "omniscience_all": 11,
    "aa_3d_re": 12,
    "voxel_worlds_re": 13,
    "code2video_re": 14,
    "math_500": 15,
    "healthbench": 16,
    "personality_bench_re": 17,
    "analyst_agent_re": 18,
    "automation_bench_re": 19,
    "calendar_bench_re": 20,
    "quant_screen": 21,
    "global_mmlu_lite": 22,
    "svg_visual": 23,
    "benchcad": 24,
    "cyan_spaceport_3d": 25,
}


def _merge_intervals_wall_s(intervals: list[tuple[float, float]]) -> float:
    clean = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not clean:
        return 0.0
    cur_s, cur_e = clean[0]
    total = 0.0
    for s, e in clean[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def _has_non_finite(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, list):
        return any(_has_non_finite(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_non_finite(v) for v in obj.values())
    return False


def _sanitize_non_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, list):
        return [_sanitize_non_finite(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v) for k, v in obj.items()}
    return obj


def _sanitize_cmd_str(cmd: list[str]) -> str:
    redacted: list[str] = []
    hide_next = False
    for tok in cmd:
        if hide_next:
            redacted.append("[REDACTED]")
            hide_next = False
            continue
        if tok in ("--token-cmd", "--api-key"):
            redacted.append(tok)
            hide_next = True
            continue
        if tok.startswith(("--token-cmd=", "--api-key=")):
            redacted.append(tok.split("=", 1)[0] + "=[REDACTED]")
            continue
        redacted.append(_URL_USERINFO_RE.sub(r"\1[REDACTED]@", redact_secrets(str(tok))))
    return " ".join(redacted)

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
_ALL_IQ_KEYS = list(_IQ_INDIVIDUAL.keys())
_FAST_IQ_KEYS = frozenset({"iq_humaneval", "iq_bfcl", "iq_bbeh", "iq_livebench"})
_FAST_IQ_TOTALS: dict[str, int] = {
    "iq_humaneval": 164,
    "iq_bfcl": 64,
    "iq_bbeh": 115,
    "iq_livebench": 100,
}
_LEGACY_STAGE_EXPANSION: dict[str, list[str]] = {
    "iq_v2": _ALL_IQ_KEYS,
    "iq_fast": ["iq_humaneval", "iq_bfcl", "iq_bbeh", "iq_livebench"],
    "iq_headroom": ["iq_bbeh", "iq_livebench", "iq_musr"],
    "benchcad_all": ["benchcad"],
}

# Strictly 47 atomic, zero-overlap stages (33 zero-Docker + 4 mac_bench Docker + 4 AA/SWE Docker + 6 Open-RE).
_DOCKER_MAC_STAGES: dict[str, dict[str, Any]] = {
    "mac_terminal": {
        "label": "Terminal-Bench (Docker · 3)", "script": "mac_bench.py", "category": "intel",
        "family": "Coding & Terminal", "provenance": "docker_sandbox_public", "modality": "text",
        "needs_inspect": False, "default_total": 3, "local_only": False,
        "requires_docker": True, "requires_tools": True, "mac_suite": "terminal", "mac_json": "terminal.json",
    },
    "mac_science": {
        "label": "Terminal-Bench-Science (Docker · 5)", "script": "mac_bench.py", "category": "intel",
        "family": "Math & Science", "provenance": "docker_sandbox_public", "modality": "text",
        "needs_inspect": False, "default_total": 5, "local_only": False,
        "requires_docker": True, "requires_tools": True, "mac_suite": "science", "mac_json": "science.json",
    },
    "mac_enterprise": {
        "label": "EnterpriseOps-Gym (Docker MCP · 12)", "script": "mac_bench.py", "category": "intel",
        "family": "Agentic & Enterprise", "provenance": "docker_sandbox_public", "modality": "text",
        "needs_inspect": False, "default_total": 12, "local_only": False,
        "requires_docker": True, "requires_tools": True, "mac_suite": "enterprise", "mac_json": "enterprise.json",
    },
    "mac_codeedit": {
        "label": "BenchCAD Edit-Bench (Docker 3D IoU · 10)", "script": "mac_bench.py", "category": "intel",
        "family": "Visual Coding & 3D", "provenance": "docker_sandbox_public", "modality": "text",
        "needs_inspect": False, "default_total": 10, "local_only": False,
        "requires_docker": True, "requires_tools": False, "mac_suite": "codeedit", "mac_json": "codeedit.json",
    },
}

STAGES: dict[str, dict[str, Any]] = {
    **{
        k: {
            "label": lbl, "script": "iq_standard.py", "category": "intel",
            "family": fam, "provenance": "upstream_public", "modality": "text",
            "needs_inspect": True, "default_total": tot, "iq_only": only_arg, "iq_tier": tier_arg,
            "requires_tools": (k == "iq_bfcl"),
            "local_only": False,
        }
        for k, (lbl, fam, only_arg, tot, tier_arg) in _IQ_INDIVIDUAL.items()
    },
    "quant_screen": {"label": "Paired Screen (64)", "script": "mac_bench.py", "category": "intel", "family": "Quant & General", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 64, "local_only": False},
    "quant_holdout": {"label": "Paired Holdout (256)", "script": "mac_bench.py", "category": "intel", "family": "Quant & General", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 256, "local_only": False},
    "ifbench_all": {"label": "IFBench (300)", "script": "mac_bench.py", "category": "intel", "family": "General Reasoning", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 300, "local_only": False},
    "omniscience_all": {"label": "AA-Omniscience (300)", "script": "mac_bench.py", "category": "intel", "family": "General Reasoning", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 300, "optional_judge": True, "local_only": False},
    "benchcad": {"label": "BenchCAD QA (24)", "script": "mac_bench.py", "category": "intel", "family": "Visual Coding & 3D", "provenance": "upstream_public", "modality": "text", "needs_inspect": False, "default_total": 24, "local_only": False},
    "svg_visual": {"label": "Pelican & SVG Visual Coding (8)", "script": "mac_bench.py", "category": "intel", "family": "Visual Coding & 3D", "provenance": "open_reconstructed", "modality": "text", "needs_inspect": False, "default_total": 8, "local_only": False},
    **_DOCKER_MAC_STAGES,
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
            "requires_docker": bool(meta.get("requires_docker")),
            "requires_tools": bool(meta.get("requires_tools")),
            "requires_judge": bool(meta.get("requires_judge")),
            "optional_judge": bool(meta.get("optional_judge")),
            "diagnostic_trait": bool(meta.get("diagnostic_trait")),
            "local_only": False,
        }
        for sid, meta in GAMBIT_CATALOG.items()
    },
    "c1_5w": {"label": "Solo c=1 5-Workloads", "script": "c1_five_workloads.py", "category": "speed", "family": "Speed & Serving", "provenance": "serving", "modality": "text", "needs_inspect": False, "default_total": 45, "local_only": True},
    "concurrency_slo": {"label": "Concurrency SLO Ladder", "script": "bench_concurrency.py", "category": "speed", "family": "Speed & Serving", "provenance": "serving", "modality": "text", "needs_inspect": False, "default_total": 8, "local_only": True},
    "tool_audit": {"label": "Tool-Calling Audit", "script": "tool_audit.py", "category": "audit", "family": "Speed & Serving", "provenance": "serving", "modality": "text", "needs_inspect": False, "default_total": 6, "local_only": True},
    "standard_prefill": {"label": "Prefill & Quality Bench", "script": "standard_bench.py", "category": "speed", "family": "Speed & Serving", "provenance": "serving", "modality": "text", "needs_inspect": False, "default_total": 9, "local_only": True},
}

_ALL_GAMBIT_ZERO_DOCKER_TEXT = [
    sid for sid, m in GAMBIT_CATALOG.items()
    if m["modality"] == "text" and not m.get("requires_hf_token") and not m.get("requires_docker")
]
_ALL_GAMBIT_ZERO_DOCKER_ALL = [
    sid for sid, m in GAMBIT_CATALOG.items()
    if not m.get("requires_hf_token") and not m.get("requires_docker")
]
_ALL_DOCKER_STAGES = [sid for sid, s in STAGES.items() if s.get("requires_docker")]

PRESETS: dict[str, dict[str, Any]] = {
    "full_gambit_all": {
        "label": "Full Gambit · Zero-Docker (All Verified)",
        "description": "All 10 IQ v2 pillars + Holdout + Screen + IFBench + Omniscience + BenchCAD + Pelican SVG + verified zero-Docker upstream/RE suites + Speed & Audit",
        "stages": [*_ALL_IQ_KEYS, "quant_screen", "quant_holdout", "ifbench_all", "omniscience_all", "benchcad", "svg_visual", *_ALL_GAMBIT_ZERO_DOCKER_ALL, "c1_5w", "concurrency_slo", "tool_audit"],
    },
    "full_gambit_with_docker": {
        "label": "Full Gambit · WITH Docker Containers (45 ungated)",
        "description": "Everything in Zero-Docker plus all 8 isolated Docker container benchmarks (Terminal-Bench, Science, EnterpriseOps-Gym, CodeEdit, GDPval, AA-Briefcase-Lite, ATLAS-Finance, SWE-bench Verified)",
        "stages": [*_ALL_IQ_KEYS, "quant_screen", "quant_holdout", "ifbench_all", "omniscience_all", "benchcad", "svg_visual", *_ALL_GAMBIT_ZERO_DOCKER_ALL, *_ALL_DOCKER_STAGES, "c1_5w", "concurrency_slo", "tool_audit"],
    },
    "docker_agentic_aa": {
        "label": "Docker · Agentic, Coding & Sandbox Suite (8)",
        "description": "All 8 Docker container suites: Terminal-Bench, Terminal-Bench-Science, EnterpriseOps-Gym, CodeEdit, GDPval, AA-Briefcase-Lite, ATLAS-Finance, SWE-bench Verified",
        "stages": list(_ALL_DOCKER_STAGES),
    },
    "computer_use_and_3d": {
        "label": "Computer Use & 3D Showcase (8)",
        "description": "ScreenSpot-Pro (180) + Browser CUA Gym (60) + Voxel Worlds 3D (8) + AA-3D Interactive Scenes (12) + Cyan Orbital Spaceport (1 visual check) + BenchCAD QA (24) + Pelican SVG (8) + Code2Video (12)",
        "stages": ["screenspot_pro", "browser_cua_re", "voxel_worlds_re", "aa_3d_re", "cyan_spaceport_3d", "benchcad", "svg_visual", "code2video_re"],
    },
    "full_gambit_text": {
        "label": "Full Gambit · Text Only (Cloud & Local, Zero-Docker)",
        "description": "All non-vision zero-Docker benchmarks (excludes MMMU-Pro, VIALS, Docker containers, and local serving scripts)",
        "stages": [*_ALL_IQ_KEYS, "quant_holdout", "ifbench_all", "omniscience_all", "benchcad", "svg_visual", *_ALL_GAMBIT_ZERO_DOCKER_TEXT],
    },
    "tier1_fast_quant": {
        "label": "Tier 1 · Fast Quant Gate",
        "description": "IQ Fast (HE, BFCL-64, BBEH-115, LiveBench-100) + Paired Screen (64) + IFBench (300) + Tool Audit",
        "iq_tier": "fast",
        "stages": ["iq_humaneval", "iq_bfcl", "iq_bbeh", "iq_livebench", "quant_screen", "ifbench_all", "tool_audit"],
    },
    "tier2_iq_v2": {
        "label": "Tier 2 · Continuity IQ v2 (10 Pillars)",
        "description": "Full 10-pillar IQ v2 (1,638 items) coalesced into one pipelined inspect_ai run",
        "stages": list(_ALL_IQ_KEYS),
    },
    "tier3_frontier_v3": {
        "label": "Tier 3 · Full Frontier IQ v3",
        "description": "All 10 IQ v2 pillars + Paired Holdout (256) + IFBench (300) + AA-Omniscience (300)",
        "stages": [*_ALL_IQ_KEYS, "quant_holdout", "ifbench_all", "omniscience_all"],
    },
    "headroom_only": {
        "label": "Headroom Anti-Saturation Suite",
        "description": "BBEH + LiveBench + MuSR + Holdout (256) + IFBench (300) + AA-Omniscience (300)",
        "stages": ["iq_bbeh", "iq_livebench", "iq_musr", "quant_holdout", "ifbench_all", "omniscience_all"],
    },
    "quant_paired": {
        "label": "Paired Quant Comparison",
        "description": "Screen (64) + Holdout (256) + IFBench (300) for McNemar A/B pack checks",
        "stages": ["quant_screen", "quant_holdout", "ifbench_all"],
    },
    "visual_coding": {
        "label": "Visual Coding Showcase (Pelican + Voxel + AA-3D + Spaceport + Code2Video)",
        "description": "Pelican & SVG Visual Coding (8) + Voxel Worlds 3D Showcase (8) + AA-3D Interactive Scenes RE (12) + Cyan Orbital Spaceport (1 visual check) + Code2Video RE (12)",
        "stages": ["svg_visual", "voxel_worlds_re", "aa_3d_re", "cyan_spaceport_3d", "code2video_re"],
    },
    "speed_wave": {
        "label": "Speed, SLO & Tool Audit (Local Only)",
        "description": "Solo c=1 5-Workloads + Concurrency SLO Ladder + Tool-Calling Audit",
        "stages": ["c1_5w", "concurrency_slo", "tool_audit"],
    },
}


def resolve_python_for(stage: str) -> str:
    """Prefer current interpreter; fall back to repo venv when needed."""
    needs_inspect = bool(STAGES.get(stage, {}).get("needs_inspect"))
    if needs_inspect and importlib.util.find_spec("inspect_ai") is not None:
        return sys.executable
    if not needs_inspect and importlib.util.find_spec("httpx") is not None and importlib.util.find_spec("pyarrow") is not None:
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
    """Tracks physical node locks (clusters lock all member nodes recursively) and cloud/CLI concurrency caps."""

    def __init__(self, registry: RigRegistry) -> None:
        self.registry = registry
        self._lock = threading.Lock()
        self._node_owners: dict[str, str] = {}
        self._target_runs: dict[str, set[str]] = {}

    def _required_nodes(self, rig: dict[str, Any]) -> list[str]:
        by_id = {str(r.get("id")): r for r in self.registry.list_rigs()}
        out: list[str] = []
        seen: set[str] = set()

        def _visit(node_id: str) -> None:
            if node_id in seen:
                return
            seen.add(node_id)
            node = by_id.get(node_id)
            if node and node.get("kind") == "local_cluster":
                for m in node.get("members") or []:
                    _visit(str(m))
            else:
                out.append(node_id)

        kind = rig.get("kind", "local_rig")
        if kind == "local_cluster":
            for m in rig.get("members") or [rig["id"]]:
                _visit(str(m))
            return out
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
            if run_id in self._target_runs.get(rig["id"], set()) or run_id in self._node_owners.values():
                return False
            nodes = self._required_nodes(rig)
            if nodes:
                if not all(n not in self._node_owners for n in nodes):
                    return False
                for n in nodes:
                    self._node_owners[n] = run_id
            else:
                active = len(self._target_runs.get(rig["id"], set()))
                cap = int(rig.get("max_concurrent_runs") or (1 if rig.get("kind") == "cli_headless" else 2))
                if active >= cap:
                    return False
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


def _normalize_stages_and_options(raw_stages: list[str], opts: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    expanded: list[str] = []
    clean_opts = dict(opts)
    seen: set[str] = set()
    for raw in raw_stages:
        s = str(raw).strip()
        if not s:
            continue
        if s == "iq_fast":
            clean_opts["_iq_fast_tier"] = True
        if s == "benchcad_all":
            clean_opts["_benchcad_all"] = True
        targets = _LEGACY_STAGE_EXPANSION.get(s, [s])
        for t in targets:
            if t not in seen:
                seen.add(t)
                expanded.append(t)
    # If full Tier-2 requested alongside legacy iq_fast, run full Tier 2
    if all(k in seen for k in _ALL_IQ_KEYS):
        clean_opts.pop("_iq_fast_tier", None)
    return expanded, clean_opts


def _build_iq_command(
    stage_key: str,
    iq_stages: list[str],
    run_rec: dict[str, Any],
    rig: dict[str, Any],
    run_dir: Path,
    progress_file: Path,
) -> tuple[list[str], str]:
    opts = run_rec.get("options") or {}
    py = resolve_python_for(iq_stages[0])
    provider = run_rec["provider"]
    auth_mode = run_rec["auth_mode"]
    url = str(opts.get("url") or rig.get("base_url") or "")
    model = run_rec["model"]
    pack = run_rec["pack"]
    wave = run_rec.get("wave") or "wave"
    effort = str(opts.get("effort") or "default")
    temperature = opts.get("temperature")
    concurrency = int(opts.get("concurrency") or (6 if provider == "cli-codex" else (2 if is_cli_provider(provider) else 16)))
    if provider in ("local", "openai-compat") and rig.get("peak_slo_concurrency"):
        from benchmarks.provider_router import resolve_local_peak_slo_concurrency
        concurrency = resolve_local_peak_slo_concurrency(
            provider, url, "iq", concurrency, peak_slo=int(rig["peak_slo_concurrency"]),
        )
    api_key_env = str(opts.get("api_key_env") or rig.get("api_key_env") or "")
    token_cmd = str(opts.get("token_cmd") or rig.get("token_cmd") or "")
    cli_path = str(opts.get("cli_path") or rig.get("cli_path") or "")

    is_fast_opt = bool(opts.get("_iq_fast_tier") or opts.get("iq_tier") == "fast")
    tier = "fast" if (is_fast_opt and set(iq_stages).issubset(_FAST_IQ_KEYS)) else "2"
    is_full_t2 = tier == "2" and set(_ALL_IQ_KEYS).issubset(set(iq_stages))
    is_full_fast = tier == "fast" and set(iq_stages) == set(_FAST_IQ_KEYS)
    only_tokens: list[str] = []
    if not is_full_t2 and not is_full_fast:
        for st in iq_stages:
            for tok in _IQ_INDIVIDUAL[st][2].split(","):
                if tier == "fast" and st == "iq_bfcl" and tok == "bfcl_v3":
                    tok = "bfcl_smoke"
                if tok and tok not in only_tokens:
                    only_tokens.append(tok)

    out_path = run_dir / f"{stage_key}.json"
    cmd = [
        py, str(BENCH_DIR / "iq_standard.py"),
        "--model", model,
        "--machine", rig["id"],
        "--label", f"{wave}-{stage_key}",
        "--pack", pack,
        "--engine", str(opts.get("engine") or f"{provider}:{rig['id']}"),
        "--effort", effort,
        "--concurrency", str(concurrency),
        "--tier", tier,
        "--provider", provider,
        "--auth-mode", auth_mode,
        "--log-dir", str(run_dir / f"{stage_key}-logs"),
        "--progress-file", str(progress_file),
        "--out", str(out_path),
    ]
    can_send_effort = effort not in ("", "default") and (
        provider == "local"
        or (provider in ("cli-claude", "cli-codex") and effort in ("minimal", "low", "medium", "high", "xhigh", "max", "ultra"))
        or (not is_cli_provider(provider) and effort not in ("off", "none"))
    )
    if can_send_effort:
        cmd.append("--send-effort")
    if temperature is not None and temperature != "":
        cmd.extend(["--temperature", str(temperature)])
    if url:
        cmd.extend(["--url", url])
    if api_key_env:
        cmd.extend(["--api-key-env", api_key_env])
    if token_cmd:
        cmd.extend(["--token-cmd", token_cmd])
    if cli_path:
        cmd.extend(["--cli-path", cli_path])
    if only_tokens:
        cmd.extend(["--only", ",".join(only_tokens)])
    return cmd, str(out_path)


_CLOUD_JUDGE_API_PROVIDERS = frozenset({"anthropic", "openai", "google", "xai", "openrouter"})


def _judge_configured(opts: dict[str, Any]) -> bool:
    j_url = str(opts.get("judge_url") or "").strip()
    j_model = str(opts.get("judge_model") or "").strip()
    j_prov = str(opts.get("judge_provider") or "").strip().lower()
    if not j_model:
        return False
    if j_prov and j_prov not in PROVIDERS:
        return False
    return bool(j_url or (j_prov and j_prov not in ("local", "openai-compat")))


def _judge_env_keys_and_ready(opts: dict[str, Any]) -> tuple[tuple[str, ...], bool]:
    j_prov = str(opts.get("judge_provider") or "").strip().lower()
    j_env = str(opts.get("judge_api_key_env") or "").strip()
    if j_env:
        return (j_env,), bool(os.environ.get(j_env, "").strip())
    if j_prov in _CLOUD_JUDGE_API_PROVIDERS:
        keys = tuple(DEFAULT_API_KEY_ENVS.get(j_prov, ()))
        return keys, any(os.environ.get(k, "").strip() for k in keys)
    return (), True


def _should_attach_gambit_judge(stage: str, opts: dict[str, Any], candidate_model: str = "") -> bool:
    meta = STAGES.get(stage) or GAMBIT_CATALOG.get(stage) or {}
    if not _judge_configured(opts):
        return False
    if candidate_model and str(opts.get("judge_model") or "").strip().lower() == candidate_model.strip().lower():
        return False
    _keys, ready = _judge_env_keys_and_ready(opts)
    if meta.get("requires_judge"):
        return True
    if meta.get("optional_judge"):
        return ready
    return False


def build_stage_command(
    stage: str,
    run_rec: dict[str, Any],
    rig: dict[str, Any],
    run_dir: Path,
    progress_file: Path,
    *,
    peak_slo_override: int | None = None,
) -> tuple[list[str], str]:
    """Construct the exact CLI command and expected JSON artifact path for a stage."""
    opts = run_rec.get("options") or {}
    py = resolve_python_for(stage)
    provider = run_rec["provider"]
    auth_mode = run_rec["auth_mode"]
    url = str(opts.get("url") or rig.get("base_url") or "")
    model = run_rec["model"]
    pack = run_rec["pack"]
    wave = run_rec.get("wave") or "wave"
    effort = str(opts.get("effort") or "default")
    temperature = opts.get("temperature")
    concurrency = int(opts.get("concurrency") or (6 if provider == "cli-codex" else (2 if is_cli_provider(provider) else 16)))
    api_key_env = str(opts.get("api_key_env") or rig.get("api_key_env") or "")
    token_cmd = str(opts.get("token_cmd") or rig.get("token_cmd") or "")
    cli_path = str(opts.get("cli_path") or rig.get("cli_path") or "")

    if stage in _IQ_INDIVIDUAL or stage in ("iq_fast", "iq_v2", "iq_headroom"):
        iq_list = _LEGACY_STAGE_EXPANSION.get(stage, [stage])
        return _build_iq_command(stage, iq_list, run_rec, rig, run_dir, progress_file)

    if stage in ("quant_screen", "quant_holdout", "ifbench_all", "omniscience_all", "benchcad", "benchcad_all", "svg_visual", *_DOCKER_MAC_STAGES.keys()):
        if stage in _DOCKER_MAC_STAGES:
            suite_name = _DOCKER_MAC_STAGES[stage]["mac_suite"]
            json_name = _DOCKER_MAC_STAGES[stage]["mac_json"]
            concurrency = 1
        elif stage == "benchcad" and opts.get("_benchcad_all"):
            suite_name, json_name = "benchcad-all", "benchcad-all.json"
        else:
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
        eff_peak_slo = int(peak_slo_override) if peak_slo_override else (int(rig["peak_slo_concurrency"]) if rig.get("peak_slo_concurrency") else 0)
        if stage not in _DOCKER_MAC_STAGES and provider in ("local", "openai-compat") and eff_peak_slo > 0:
            if peak_slo_override:
                concurrency = min(concurrency, eff_peak_slo)
            from benchmarks.provider_router import resolve_local_peak_slo_concurrency
            concurrency = resolve_local_peak_slo_concurrency(
                provider, url, "mac_bench", concurrency, peak_slo=eff_peak_slo,
            )
        out_dir = run_dir / f"mac_{stage}"
        has_temp = temperature is not None and temperature != ""
        temp_label = str(temperature) if has_temp else "default"
        cmd = [
            py, str(BENCH_DIR / "mac_bench.py"), "run",
            "--suite", suite_name,
            "--model", model,
            "--pack", pack,
            "--machine", rig["id"],
            "--engine", str(opts.get("engine") or f"{provider}:{rig['id']}"),
            "--base-revision", str(opts.get("base_revision") or wave),
            "--settings", str(opts.get("settings") or f"effort={effort},t={temp_label}"),
            "--effort", effort,
            "--concurrency", str(concurrency),
            "--provider", provider,
            "--auth-mode", ("api_key" if (auth_mode == "none" and api_key_env) else auth_mode),
            "--progress-file", str(progress_file),
            "--out", str(out_dir),
        ]
        if has_temp:
            cmd.extend(["--temperature", str(temperature)])
        if url:
            cmd.extend(["--url", url])
        if api_key_env:
            cmd.extend(["--api-key-env", api_key_env])
        if token_cmd:
            cmd.extend(["--token-cmd", token_cmd])
        if cli_path:
            cmd.extend(["--cli-path", cli_path])
        if is_cloud_or_strict_openai(provider):
            cmd.append("--no-template-kwargs")
        return cmd, str(out_dir / json_name)

    if stage in GAMBIT_CATALOG:
        out_path = run_dir / f"{stage}.json"
        eff_peak_slo = int(peak_slo_override) if peak_slo_override else (int(rig["peak_slo_concurrency"]) if rig.get("peak_slo_concurrency") else 0)
        if is_cli_provider(provider):
            gambit_c = min(concurrency, 8 if provider == "cli-codex" else 2)
        elif provider in ("local", "openai-compat") and eff_peak_slo > 0:
            if peak_slo_override:
                concurrency = min(concurrency, eff_peak_slo)
            from benchmarks.provider_router import resolve_local_peak_slo_concurrency
            gambit_c = resolve_local_peak_slo_concurrency(
                provider, url, stage, concurrency, peak_slo=eff_peak_slo,
            )
        elif stage in ("aa_lcr", "mlcr_aa") and (stage == "aa_lcr" or provider in ("local", "openai-compat")):
            gambit_c = 1
        elif GAMBIT_CATALOG[stage].get("requires_docker"):
            gambit_c = 1
        elif GAMBIT_CATALOG[stage]["modality"] == "vision" and provider in ("local", "openai-compat"):
            gambit_c = 1
        elif stage == "browser_cua_re":
            gambit_c = min(max(1, concurrency), 2)
        elif provider == "xai":
            gambit_c = min(max(1, concurrency), 3 if stage in ("hle_diamond", "aa_lcr", "mmmu_pro", "vials_vision", "livecode_local") else 4)
        elif provider in ("local", "openai-compat") and stage in ("code2video_re", "hle_diamond"):
            gambit_c = min(max(1, concurrency), 4)
        elif provider in ("local", "openai-compat") and stage == "livecode_local":
            gambit_c = min(max(1, concurrency), 6)
        else:
            gambit_c = min(max(1, concurrency), 16)
        has_temp = temperature is not None and temperature != ""
        cmd = [
            py, str(BENCH_DIR / "full_gambit.py"),
            "--suite", stage,
            "--model", model,
            "--provider", provider,
            "--auth-mode", auth_mode,
            "--effort", effort,
            "--concurrency", str(gambit_c),
            "--visuals-dir", str(run_dir / "visuals"),
            "--progress-file", str(progress_file),
            "--out", str(out_path),
        ]
        if has_temp:
            cmd.extend(["--temperature", str(temperature)])
        if url:
            cmd.extend(["--url", url])
        if api_key_env:
            cmd.extend(["--api-key-env", api_key_env])
        if token_cmd:
            cmd.extend(["--token-cmd", token_cmd])
        if cli_path:
            cmd.extend(["--cli-path", cli_path])
        if opts.get("fast_mode"):
            cmd.append("--fast")
        if _should_attach_gambit_judge(stage, opts, candidate_model=model):
            j_url = str(opts.get("judge_url") or "").strip()
            j_model = str(opts.get("judge_model") or "").strip()
            j_prov = str(opts.get("judge_provider") or "").strip().lower()
            cmd.extend(["--judge-model", j_model])
            if j_url:
                cmd.extend(["--judge-url", j_url])
            if j_prov:
                cmd.extend(["--judge-provider", j_prov])
            if opts.get("judge_api_key_env"):
                cmd.extend(["--judge-api-key-env", str(opts["judge_api_key_env"])])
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
        eff_low = effort.lower()
        thinking_arg = "off" if eff_low in ("", "default", "off", "none") else eff_low
        conc_max_tok = int(opts.get("concurrency_max_tokens") or (768 if thinking_arg != "off" else 256))
        cmd = [
            py, str(BENCH_DIR / "bench_concurrency.py"),
            "--backends", url,
            "--model", model,
            "--levels", levels,
            "--max-tokens", str(conc_max_tok),
            "--thinking", thinking_arg,
            "--progress-file", str(progress_file),
            "--out", str(out_path),
        ]
        if is_cloud_or_strict_openai(provider):
            cmd.extend(["--no-template-kwargs", "--no-reasoning-effort"])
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
            if not opts.get("enable_anthropic_audit"):
                cmd.append("--skip-anthropic")
        return cmd, str(out_path)

    if stage == "standard_prefill":
        out_path = run_dir / "standard_bench.json"
        cmd = [
            py, str(BENCH_DIR / "standard_bench.py"),
            "--url", url,
            "--model", model,
            "--label", f"{pack}-{wave}",
            "--sections", "2,3,5",
            "--code-sandbox", "local",
            "--no-dashboard",
            "--out", str(out_path),
        ]
        if is_cloud_or_strict_openai(provider):
            cmd.append("--no-template-kwargs")
        return cmd, str(out_path)

    raise ValueError(f"Unknown stage {stage!r}")


def _is_completed_gate_receipt(stage: str, art_doc: dict[str, Any] | None) -> tuple[bool, str]:
    """Recognize live compliance/speed gate receipts that finished cleanly but exited 1 on model failure."""
    if not isinstance(art_doc, dict) or not art_doc:
        return False, ""
    if stage == "tool_audit":
        summ = art_doc.get("summary")
        tests = art_doc.get("tests")
        if not isinstance(summ, dict) or not isinstance(tests, dict):
            return False, ""
        try:
            total = int(summ.get("total") or 0)
            passed = int(summ.get("passed") or 0)
        except (ValueError, TypeError):
            return False, ""
        if total <= 0:
            return False, ""

        def _saw_live_response(obj: Any) -> bool:
            if not isinstance(obj, dict):
                return False
            if obj.get("http") == 200:
                return True
            for k in ("turns", "n_chunks"):
                v = obj.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                    return True
            return any(_saw_live_response(v) for v in obj.values() if isinstance(v, dict))

        if passed > 0 or any(_saw_live_response(v) for v in tests.values()):
            return True, f"{passed}/{total} passed (gate failed)"
        return False, ""
    if stage == "c1_5w":
        workloads = art_doc.get("workloads")
        if not isinstance(workloads, dict):
            return False, ""
        for w in workloads.values():
            if not isinstance(w, dict):
                continue
            try:
                if int(w.get("valid_count") or 0) > 0:
                    return True, "Completed with compliance/leak gate failure"
            except (ValueError, TypeError):
                pass
            modes = w.get("modes")
            if isinstance(modes, dict):
                for m_obj in modes.values():
                    if not isinstance(m_obj, dict):
                        continue
                    runs = m_obj.get("runs")
                    if isinstance(runs, list) and any(isinstance(r, dict) and r.get("ok") is True for r in runs):
                        return True, "Completed with compliance/leak gate failure"
        return False, ""
    return False, ""


def _read_json_safe(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
        return _sanitize_non_finite(obj) if isinstance(obj, dict) else None
    except Exception:
        return None


def summarize_run_artifacts(
    run_rec: dict[str, Any],
    stage_artifacts: dict[str, str],
    *,
    active_wall_s: float | None = None,
) -> dict[str, Any]:
    """Aggregate all completed artifacts (including coalesced & individual iq_* stages) into Frontier IQ v3."""
    iq_docs: list[dict[str, Any]] = []
    seen_iq_paths: set[str] = set()
    for k in ("iq_v2", "iq_subset", "iq_headroom", "iq_fast", *_ALL_IQ_KEYS):
        p = stage_artifacts.get(k)
        if p and p not in seen_iq_paths:
            seen_iq_paths.add(p)
            doc = _read_json_safe(p)
            if doc is not None:
                iq_docs.append(doc)

    ifbench_path = stage_artifacts.get("ifbench_all")
    omni_path = stage_artifacts.get("omniscience_judged") or stage_artifacts.get("omniscience_all")
    holdout_path = stage_artifacts.get("quant_holdout")
    screen_path = stage_artifacts.get("quant_screen")
    benchcad_path = stage_artifacts.get("benchcad") or stage_artifacts.get("benchcad_all")
    svg_path = stage_artifacts.get("svg_visual")
    term_path = stage_artifacts.get("mac_terminal")
    sci_path = stage_artifacts.get("mac_science")
    ent_path = stage_artifacts.get("mac_enterprise")
    ce_path = stage_artifacts.get("mac_codeedit")
    prefill_path = stage_artifacts.get("standard_prefill")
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
        iq_docs=iq_docs or None,
        ifbench_doc=_read_json_safe(ifbench_path) if ifbench_path else None,
        omniscience_doc=_read_json_safe(omni_path) if omni_path else None,
        holdout_doc=_read_json_safe(holdout_path) if holdout_path else None,
        screen_doc=_read_json_safe(screen_path) if screen_path else None,
        benchcad_doc=_read_json_safe(benchcad_path) if benchcad_path else None,
        svg_doc=_read_json_safe(svg_path) if svg_path else None,
        terminal_doc=_read_json_safe(term_path) if term_path else None,
        science_doc=_read_json_safe(sci_path) if sci_path else None,
        enterprise_doc=_read_json_safe(ent_path) if ent_path else None,
        codeedit_doc=_read_json_safe(ce_path) if ce_path else None,
        prefill_doc=_read_json_safe(prefill_path) if prefill_path else None,
        c1_doc=_read_json_safe(c1_path) if c1_path else None,
        concurrency_doc=_read_json_safe(conc_path) if conc_path else None,
        tool_audit_doc=_read_json_safe(ta_path) if ta_path else None,
        gambit_docs=gambit_docs,
        receipt_paths={k: v for k, v in stage_artifacts.items() if v},
    )
    if active_wall_s is not None and math.isfinite(active_wall_s) and active_wall_s >= 0:
        sc.setdefault("summary", {}).setdefault("telemetry", {})["active_wall_s"] = round(float(active_wall_s), 2)
    run_dir = Path(run_rec["run_dir"])
    if run_dir.is_dir():
        (run_dir / "frontier_scorecard.json").write_text(
            json.dumps(_sanitize_non_finite(sc), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    resolved_rps = {k: str(Path(v).resolve()) for k, v in stage_artifacts.items() if v}
    return {
        "scorecard_summary": sc["summary"],
        "pillars": sc["pillars"],
        "speed": sc["speed"],
        "receipt_paths": resolved_rps,
    }


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=5, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass
            # Always force-kill remaining POSIX group members even if the leader exited first.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
    except Exception:
        pass


_IQ_PILLAR_TO_STAGE: dict[str, str] = {
    "humaneval_rush": "iq_humaneval",
    "apps_competition": "iq_apps",
    "aime2025": "iq_aime",
    "aime2026": "iq_aime",
    "gpqa_diamond": "iq_gpqa",
    "mmlu_pro": "iq_mmlu_pro",
    "bfcl_v3": "iq_bfcl",
    "bfcl_smoke": "iq_bfcl",
    "ifeval": "iq_ifeval",
    "bbeh_extra_hard": "iq_bbeh",
    "livebench": "iq_livebench",
    "musr_murder_mysteries": "iq_musr",
    "musr_object_placements": "iq_musr",
    "musr_team_allocation": "iq_musr",
}


def _sanitize_progress_event(ev: Any) -> dict[str, Any]:
    def _clean(obj: Any) -> Any:
        if isinstance(obj, str):
            return _URL_USERINFO_RE.sub(r"\1[REDACTED]@", redact_secrets(obj))
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, list):
            return [_clean(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        return obj

    if not isinstance(ev, dict):
        return {}
    cleaned = _clean(ev)
    if "message" in cleaned and cleaned["message"] is not None:
        cleaned["message"] = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", redact_secrets(str(cleaned["message"])))
    return cleaned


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
        self.runs_root = Path(runs_root or DEFAULT_RUNS_ROOT).resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.locks = RigLockManager(registry)
        self._stage_executor = stage_executor
        self._state_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._shutting_down = False
        self._started = False
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_procs: dict[str, set[subprocess.Popen[str]]] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []

    @staticmethod
    def _reap_run_containers(run_id: str) -> None:
        rid_lbl = str(run_id or "").strip()
        if not rid_lbl or not re.fullmatch(r"[A-Za-z0-9._-]+", rid_lbl):
            return
        try:
            ps_r = subprocess.run(
                ["docker", "ps", "-aq", "--filter", f"label=openllms.run_id={rid_lbl}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False,
            )
            cids = [ln.strip() for ln in (ps_r.stdout or "").splitlines() if ln.strip()]
            if cids:
                subprocess.run(["docker", "rm", "-f", *cids], capture_output=True, timeout=20, check=False)
        except Exception:
            pass

    def start(self) -> None:
        """Reconcile orphaned jobs & start dispatching queued runs (call only AFTER binding listener!)."""
        with self._state_lock:
            if self._started:
                return
            self._started = True
            self._shutting_down = False
        recovered = self.store.reconcile_orphaned_runs() or []
        for rid in recovered:
            self._reap_run_containers(str(rid))
        self.dispatch_pending()

    def shutdown(self, timeout_s: float = 10.0) -> None:
        """Disable dispatch, cancel active workers, terminate subprocesses, and join threads before DB close."""
        with self._dispatch_lock, self._state_lock:
            self._shutting_down = True
            evs = list(self._cancel_events.values())
            procs = [p for pset in self._active_procs.values() for p in pset]
            workers = list(self._workers.values())
        for ev in evs:
            ev.set()
        for proc in procs:
            _terminate_proc(proc)
        deadline = time.monotonic() + timeout_s
        for w in workers:
            rem = max(0.1, deadline - time.monotonic())
            w.join(timeout=rem)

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

    def _validate_run_spec(self, spec: dict[str, Any]) -> tuple[dict[str, Any], list[str], dict[str, Any], str, str, str]:
        rig_id = str(spec.get("rig_id") or "").strip()
        rig = self.registry.get_rig(rig_id)
        if not rig:
            raise ValueError(f"Unknown rig_id {rig_id!r}")
        model = str(spec.get("model") or rig.get("default_model") or "").strip()
        if not model:
            raise ValueError(f"model is required for rig {rig_id!r}")
        preset = str(spec.get("preset") or "")
        raw_stages = spec.get("stages")
        if raw_stages:
            stages_in = [str(s) for s in raw_stages]
        elif preset in PRESETS:
            stages_in = list(PRESETS[preset]["stages"])
        else:
            raise ValueError("Provide either a valid 'preset' or non-empty 'stages' list")
        opts = dict(spec.get("options") or {})
        stages, opts = _normalize_stages_and_options(stages_in, opts)
        if not stages:
            raise ValueError("No stages selected")
        unknown = [s for s in stages if s not in STAGES]
        if unknown:
            raise ValueError(f"Unknown stage(s): {unknown}")

        provider = str(spec.get("provider") or rig.get("provider") or "local")
        if provider not in PROVIDERS:
            raise ValueError(f"Invalid provider {provider!r}; expected one of {PROVIDERS}")
        auth_mode = str(spec.get("auth_mode") or rig.get("auth_mode") or default_auth_mode_for(provider))
        if auth_mode not in AUTH_MODES:
            raise ValueError(f"Invalid auth_mode {auth_mode!r}; expected one of {AUTH_MODES}")
        if _has_non_finite(opts):
            raise ValueError("options must not contain NaN or Infinity values")
        for env_field in ("api_key_env", "judge_api_key_env"):
            ev_name = str(opts.get(env_field) or "").strip()
            if ev_name and not _ENV_NAME_RE.match(ev_name):
                raise ValueError(f"Invalid {env_field} {ev_name!r}; pass an env var name (A-Z, 0-9, _), never a raw key")
        if is_cli_provider(provider) or rig.get("kind") == "cli_headless":
            bad_vis = [s for s in stages if STAGES[s].get("modality") == "vision"]
            if bad_vis:
                raise ValueError(f"Vision stage(s) {bad_vis} are not supported on CLI headless target {rig_id!r} ({provider})")
            bad_tools = [s for s in stages if STAGES[s].get("requires_tools")]
            if bad_tools:
                raise ValueError(f"Tool-calling stage(s) {bad_tools} are not supported on CLI headless target {rig_id!r} ({provider})")
        docker_stages = [s for s in stages if STAGES[s].get("requires_docker")]
        if docker_stages and self._stage_executor is None:
            from benchmarks.mac_enterprise import check_docker_daemon
            d_ok, d_info = check_docker_daemon()
            if not d_ok:
                raise ValueError(f"Docker stage(s) {docker_stages} require Docker Desktop to be running: {d_info}")
        judge_req_stages = [s for s in stages if STAGES[s].get("requires_judge")]
        if judge_req_stages:
            if not _judge_configured(opts):
                raise ValueError(
                    f"Judge-required stage(s) {judge_req_stages} require a configured judge "
                    "(judge_model + judge_url or cloud judge_provider)"
                )
            j_keys, j_ready = _judge_env_keys_and_ready(opts)
            if self._stage_executor is None and j_keys and not j_ready:
                raise ValueError(f"Judge-required stage(s) {judge_req_stages} require environment variable {j_keys[0]!r} to be set")
        hf_stages = [s for s in stages if STAGES[s].get("requires_hf_token")]
        if hf_stages and self._stage_executor is None:
            if not (os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()):
                raise ValueError(f"Gated stage(s) {hf_stages} require HF_TOKEN to be set in environment or API Keys (.env)")
        eff_url = str(opts.get("url") or rig.get("base_url") or "").strip()
        if is_cli_provider(provider) or not eff_url or provider not in ("local", "openai-compat"):
            bad_local = [s for s in stages if STAGES[s].get("local_only")]
            if bad_local:
                raise ValueError(f"Stage(s) {bad_local} require a local/openai-compat HTTP /v1 URL and cannot run on {rig_id!r} ({provider})")

        # Validate numeric launch options up front before persisting or acquiring locks.
        if opts.get("concurrency") not in (None, ""):
            try:
                c_val = int(opts["concurrency"])
            except (ValueError, TypeError) as exc:
                raise ValueError("options.concurrency must be an integer >= 1") from exc
            if c_val < 1:
                raise ValueError("options.concurrency must be >= 1")
            opts["concurrency"] = c_val
        if opts.get("temperature") not in (None, ""):
            try:
                t_val = float(opts["temperature"])
            except (ValueError, TypeError) as exc:
                raise ValueError("options.temperature must be a finite number") from exc
            if not math.isfinite(t_val):
                raise ValueError("options.temperature must be finite")
            opts["temperature"] = t_val
        if preset in PRESETS and PRESETS[preset].get("iq_tier") and "iq_tier" not in opts:
            preset_stages = list(PRESETS[preset].get("stages") or [])
            if not spec.get("stages") or (stages and set(stages).issubset(set(preset_stages))):
                opts["iq_tier"] = PRESETS[preset]["iq_tier"]

        opts["_rig_snapshot"] = {
            "members": list(rig.get("members") or []),
            "base_url": str(rig.get("base_url") or ""),
            "kind": str(rig.get("kind") or ""),
        }
        if rig.get("base_url") and not opts.get("url"):
            opts["url"] = rig["base_url"]
        if rig.get("api_key_env") and not opts.get("api_key_env"):
            opts["api_key_env"] = rig["api_key_env"]
        if rig.get("token_cmd") and not opts.get("token_cmd"):
            opts["token_cmd"] = rig["token_cmd"]
        if rig.get("cli_path") and not opts.get("cli_path"):
            opts["cli_path"] = rig["cli_path"]
        # Prevent accidental self-judging across all providers (auto-swap default Anthropic Haiku judge only).
        j_mdl = str(opts.get("judge_model") or "").strip()
        j_prov_low = str(opts.get("judge_provider") or "").strip().lower()
        if j_prov_low:
            opts["judge_provider"] = j_prov_low
        j_url_str = str(opts.get("judge_url") or "").strip()
        any_judged = (
            bool(judge_req_stages)
            or (_judge_configured(opts) and any(STAGES[s].get("optional_judge") for s in stages))
        )
        if j_mdl and any_judged and j_mdl.lower() == model.lower():
            if j_prov_low == "anthropic" and not j_url_str and j_mdl.lower() == "claude-haiku-5-5":
                opts["judge_model"] = "claude-haiku-4-5-20251001"
            else:
                raise ValueError(f"Judge model {j_mdl!r} cannot match candidate model {model!r} (self-judging is forbidden)")
        return rig, stages, opts, model, provider, auth_mode

    def _create_run_record(
        self,
        spec: dict[str, Any],
        rig: dict[str, Any],
        stages: list[str],
        opts: dict[str, Any],
        model: str,
        provider: str,
        auth_mode: str,
    ) -> dict[str, Any]:
        transport = transport_for(provider, auth_mode)
        run_id = f"run-{uuid.uuid4().hex[:10]}"
        run_dir = self.runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        pack = str(spec.get("pack") or model).strip()
        wave = str(spec.get("wave") or "").strip()
        rec = self.store.create_run(
            {
                "id": run_id,
                "rig_id": rig["id"],
                "provider": provider,
                "auth_mode": auth_mode,
                "transport": transport,
                "model": model,
                "pack": pack,
                "wave": wave,
                "preset": str(spec.get("preset") or ""),
                "stages": stages,
                "status": "queued",
                "is_frontier_baseline": bool(spec.get("is_frontier_baseline")),
                "options": opts,
                "run_dir": str(run_dir),
            }
        )
        self._broadcast("run_queued", {"rig_id": rig["id"], "model": model, "pack": pack, "stages": stages}, run_id=run_id)
        return rec

    def submit_run(self, spec: dict[str, Any]) -> dict[str, Any]:
        rig, stages, opts, model, provider, auth_mode = self._validate_run_spec(spec)
        rec = self._create_run_record(spec, rig, stages, opts, model, provider, auth_mode)
        self.dispatch_pending()
        return self.store.get_run(rec["id"]) or rec

    def submit_batch(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        rig_ids = spec.get("rig_ids")
        if not rig_ids:
            return [self.submit_run(spec)]
        # Validate ALL rig specs atomically before creating or dispatching ANY run!
        validated: list[tuple[dict[str, Any], dict[str, Any], list[str], dict[str, Any], str, str, str]] = []
        for rid in rig_ids:
            sub = dict(spec)
            sub.pop("rig_ids", None)
            sub["rig_id"] = rid
            models_map = spec.get("models_by_rig") or {}
            if isinstance(models_map, dict) and models_map.get(rid):
                sub["model"] = models_map[rid]
            rig, stages, opts, model, provider, auth_mode = self._validate_run_spec(sub)
            validated.append((sub, rig, stages, opts, model, provider, auth_mode))
        created = [self._create_run_record(*item) for item in validated]
        self.dispatch_pending()
        return [self.store.get_run(r["id"]) or r for r in created]

    def dispatch_pending(self) -> list[str]:
        dispatched: list[str] = []
        with self._dispatch_lock:
            if self._shutting_down:
                return []
            queued = self.store.list_queued_runs_fifo(limit=500)
            for rec in queued:
                if self._shutting_down:
                    break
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
                try:
                    claimed = self.store.claim_queued_run(rec["id"], utc_now())
                except Exception:
                    with self._state_lock:
                        self._cancel_events.pop(rec["id"], None)
                    self.locks.release(rig["id"], rec["id"])
                    raise
                if not claimed:
                    with self._state_lock:
                        self._cancel_events.pop(rec["id"], None)
                    self.locks.release(rig["id"], rec["id"])
                    continue
                t = threading.Thread(target=self._run_worker, args=(rec["id"], rig, cancel_ev), daemon=True)
                with self._state_lock:
                    self._workers[rec["id"]] = t
                try:
                    t.start()
                except Exception as exc:
                    with self._state_lock:
                        self._workers.pop(rec["id"], None)
                        self._cancel_events.pop(rec["id"], None)
                    self.locks.release(rig["id"], rec["id"])
                    self.store.update_run(rec["id"], status="failed", error=redact_secrets(str(exc)), finished_at=utc_now())
                    continue
                dispatched.append(rec["id"])
                self._broadcast("locks_updated", self.locks.snapshot(), run_id=rec["id"])
        return dispatched

    def cancel_run(self, run_id: str) -> dict[str, Any] | None:
        rec = self.store.get_run(run_id)
        if not rec:
            return None
        if rec["status"] == "queued":
            if self.store.cancel_queued_run(run_id, utc_now()):
                self._broadcast("run_cancelled", {"status": "cancelled"}, run_id=run_id)
                return self.store.get_run(run_id)
            rec = self.store.get_run(run_id)
            if not rec:
                return None
        if rec["status"] in ("running", "scoring"):
            with self._state_lock:
                ev = self._cancel_events.get(run_id)
                procs = list(self._active_procs.get(run_id) or ())
            if ev is not None:
                ev.set()
            for proc in procs:
                _terminate_proc(proc)
            return self.store.get_run(run_id)
        return rec

    def _build_child_env(
        self,
        rec: dict[str, Any],
        rig: dict[str, Any],
        *,
        override_provider: str = "",
        override_env_name: str = "",
        override_auth_mode: str = "",
        keep_env_names: tuple[str, ...] | list[str] = (),
        extra_env: dict[str, str] | None = None,
    ) -> dict[str, str]:
        child_env = os.environ.copy()
        is_override = bool(override_provider)
        provider = override_provider or rec["provider"]
        auth_mode = override_auth_mode or (
            ("none" if (override_provider in ("local", "openai-compat") and not override_env_name) else default_auth_mode_for(override_provider))
            if is_override
            else str(rec.get("auth_mode") or default_auth_mode_for(provider))
        )
        # Never fall back to candidate credentials when building a judge override environment!
        if is_override:
            env_name = str(override_env_name or "").strip()
        else:
            env_name = str((rec.get("options") or {}).get("api_key_env") or rig.get("api_key_env") or "").strip()
        keep_set = {str(x).strip() for x in keep_env_names if str(x or "").strip()}
        if env_name:
            keep_set.add(env_name)
        elif auth_mode == "api_key" and provider in _CLOUD_JUDGE_API_PROVIDERS:
            keep_set.update(DEFAULT_API_KEY_ENVS.get(provider, ()))

        # Resolve OPENLLMS_API_KEY solely from the active target's auth policy before scrubbing.
        if "OPENLLMS_API_KEY" in keep_set and os.environ.get("OPENLLMS_API_KEY"):
            # Judge override explicitly requested OPENLLMS_API_KEY: preserve it intact.
            child_env["OPENLLMS_API_KEY"] = os.environ["OPENLLMS_API_KEY"]
        elif provider in ("local", "openai-compat"):
            if env_name:
                tok = os.environ.get(env_name, "")
            elif auth_mode == "none":
                tok = ""
            elif not is_override:
                tok = os.environ.get("OPENLLMS_API_KEY", "")
            else:
                tok = ""
            if tok:
                child_env["OPENLLMS_API_KEY"] = tok
            else:
                child_env.pop("OPENLLMS_API_KEY", None)
        else:
            # Never leak ambient OPENLLMS_API_KEY to cloud APIs or CLI subscription targets.
            child_env.pop("OPENLLMS_API_KEY", None)

        # Tag child processes so detached Docker containers can be reaped cleanly on cancel/exit.
        child_env["OPENLLMS_RUN_ID"] = str(rec.get("id") or "")
        # Scrub all unrelated cloud/bridge secrets for EVERY provider (incl. cloud & cli-*).
        for secret_var in _CLOUD_SECRET_ENV_VARS:
            if secret_var not in keep_set:
                child_env.pop(secret_var, None)
        # Scrub Hugging Face tokens for EVERY provider unless explicitly authorized by stage (e.g. hle_diamond).
        for hf_var in _HF_SECRET_ENV_VARS:
            if hf_var not in keep_set:
                child_env.pop(hf_var, None)
        if extra_env:
            for k, v in extra_env.items():
                child_env[str(k)] = str(v)
        return child_env

    def _run_subprocess_cmd(
        self,
        cmd: list[str],
        artifact_path: str,
        rec: dict[str, Any],
        rig: dict[str, Any],
        log_path: Path,
        progress_file: Path,
        cancel_ev: threading.Event,
        on_event: Callable[[dict[str, Any]], None],
        *,
        stage_label: str,
        override_provider: str = "",
        override_env_name: str = "",
        override_auth_mode: str = "",
        keep_env_names: tuple[str, ...] | list[str] = (),
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        proc: subprocess.Popen[str] | None = None
        offset = progress_file.stat().st_size if progress_file.is_file() else 0
        with log_path.open("a", encoding="utf-8") as log_fh:
            log_fh.write(f"$ {_sanitize_cmd_str(cmd)}\n")
            log_fh.flush()
            popen_kwargs: dict[str, Any] = {
                "cwd": str(REPO_ROOT),
                "stdin": subprocess.DEVNULL,
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "env": self._build_child_env(
                    rec,
                    rig,
                    override_provider=override_provider,
                    override_env_name=override_env_name,
                    override_auth_mode=override_auth_mode,
                    keep_env_names=keep_env_names,
                    extra_env=extra_env,
                ),
            }
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kwargs)
            try:
                with self._state_lock:
                    self._active_procs.setdefault(rec["id"], set()).add(proc)
                self.store.update_run(rec["id"], pid=proc.pid)
                while proc.poll() is None:
                    if cancel_ev.is_set():
                        _terminate_proc(proc)
                        return -1, artifact_path, "Cancelled by user"
                    offset = self._drain_progress_file(progress_file, offset, on_event)
                    time.sleep(0.4)
                offset = self._drain_progress_file(progress_file, offset, on_event, allow_eof=True)
                if proc.returncode is None:
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
                rc = proc.returncode if proc.returncode is not None else -1
                return rc, artifact_path, ("" if rc == 0 else f"Stage {stage_label} exited with code {rc}")
            finally:
                if proc.poll() is None:
                    _terminate_proc(proc)
                with self._state_lock:
                    pset = self._active_procs.get(rec["id"])
                    if pset is not None:
                        pset.discard(proc)
                        if not pset:
                            self._active_procs.pop(rec["id"], None)
                if cancel_ev.is_set() or STAGES.get(stage_label, {}).get("requires_docker"):
                    rid_lbl = str(rec.get("id") or "").strip()
                    if rid_lbl and re.fullmatch(r"[A-Za-z0-9._-]+", rid_lbl):
                        try:
                            ps_r = subprocess.run(
                                ["docker", "ps", "-aq", "--filter", f"label=openllms.run_id={rid_lbl}"],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False,
                            )
                            cids = [ln.strip() for ln in (ps_r.stdout or "").splitlines() if ln.strip()]
                            if cids:
                                subprocess.run(
                                    ["docker", "rm", "-f", *cids],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False,
                                )
                        except Exception:
                            pass

    def _run_subprocess_stage(
        self,
        stage: str,
        rec: dict[str, Any],
        rig: dict[str, Any],
        run_dir: Path,
        progress_file: Path,
        cancel_ev: threading.Event,
        on_event: Callable[[dict[str, Any]], None],
        *,
        peak_slo_override: int | None = None,
    ) -> tuple[int, str, str]:
        stage_pf = run_dir / f"progress_{stage}.jsonl"
        opts = rec.get("options") or {}
        cmd, artifact_path = build_stage_command(
            stage, rec, rig, run_dir, stage_pf, peak_slo_override=peak_slo_override,
        )
        keep_list: list[str] = []
        cand_model = str(rec.get("model") or "")
        if stage in GAMBIT_CATALOG and _should_attach_gambit_judge(stage, opts, candidate_model=cand_model):
            j_keys, _ = _judge_env_keys_and_ready(opts)
            keep_list.extend(j_keys)
        if STAGES.get(stage, {}).get("requires_hf_token"):
            keep_list.extend(_HF_SECRET_ENV_VARS)
        keep_vars: tuple[str, ...] = tuple(dict.fromkeys(k for k in keep_list if k))
        sub_extra_env = {"OPENLLMS_PEAK_SLO_CONCURRENCY": str(int(peak_slo_override))} if peak_slo_override else None
        rc, art_path, err_msg = self._run_subprocess_cmd(
            cmd,
            artifact_path,
            rec,
            rig,
            run_dir / f"{stage}.log",
            stage_pf,
            cancel_ev,
            on_event,
            stage_label=stage,
            keep_env_names=keep_vars,
            extra_env=sub_extra_env,
        )
        if rc == 0 and stage == "omniscience_all" and _should_attach_gambit_judge("omniscience_all", opts, candidate_model=cand_model):
            j_model = str(opts.get("judge_model") or "").strip()
            j_url = str(opts.get("judge_url") or "").strip()
            j_prov = str(opts.get("judge_provider") or "").strip().lower() or ("openai-compat" if j_url else "local")
            if j_model and (j_url or j_prov != "local"):
                judged_dir = run_dir / "mac_omniscience_judged"
                j_env = str(opts.get("judge_api_key_env") or "").strip()
                j_auth = "none" if (j_prov in ("local", "openai-compat") and not j_env) else default_auth_mode_for(j_prov)
                jcmd = [
                    resolve_python_for(stage),
                    str(BENCH_DIR / "mac_bench.py"),
                    "judge",
                    art_path,
                    "--judge-model", j_model,
                    "--judge-revision", str(opts.get("judge_revision") or "v1"),
                    "--provider", j_prov,
                    "--auth-mode", j_auth,
                    "--out", str(judged_dir),
                ]
                if j_url:
                    jcmd.extend(["--url", j_url])
                if j_env:
                    jcmd.extend(["--api-key-env", j_env])
                if is_cloud_or_strict_openai(j_prov):
                    jcmd.append("--no-template-kwargs")
                j_pf = run_dir / "progress_omniscience_judge.jsonl"
                jrc, _, jerr = self._run_subprocess_cmd(
                    jcmd,
                    str(judged_dir / "omniscience-all.json"),
                    rec,
                    rig,
                    run_dir / "omniscience_judge.log",
                    j_pf,
                    cancel_ev,
                    on_event,
                    stage_label="omniscience_judge",
                    override_provider=j_prov,
                    override_env_name=j_env,
                    override_auth_mode=j_auth,
                )
                if jrc != 0:
                    return jrc, art_path, jerr or f"Judge exited {jrc}"
                judged_file = judged_dir / "omniscience-all.json"
                if not judged_file.is_file():
                    return 1, art_path, "Judge exited 0 without producing judged omniscience-all.json"
                art_path = str(judged_file)
        return rc, art_path, err_msg

    @staticmethod
    def _drain_progress_file(path: Path, offset: int, on_event: Callable[[dict[str, Any]], None], *, allow_eof: bool = False) -> int:
        if not path.is_file():
            return offset
        try:
            cur_sz = path.stat().st_size
            if cur_sz < offset:
                offset = 0
            with path.open("rb") as fh:
                fh.seek(offset)
                data = fh.read()
            if not data:
                return offset
            if allow_eof:
                complete = data.decode("utf-8", errors="replace")
                new_off = offset + len(data)
            else:
                last_nl = data.rfind(b"\n")
                if last_nl == -1:
                    return offset
                complete = data[: last_nl + 1].decode("utf-8", errors="replace")
                new_off = offset + last_nl + 1
            for line in complete.splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                    if isinstance(ev, dict):
                        on_event(ev)
                except ValueError:
                    pass
            return new_off
        except OSError:
            return offset

    def _stage_expected_total(self, stage: str, opts: dict[str, Any]) -> int:
        is_fast_iq = bool(opts.get("_iq_fast_tier") or opts.get("iq_tier") == "fast")
        if is_fast_iq and stage in _FAST_IQ_TOTALS:
            return _FAST_IQ_TOTALS[stage]
        meta = STAGES.get(stage) or {}
        if opts.get("fast_mode") and meta.get("fast_total"):
            return int(meta["fast_total"])
        return int(meta.get("default_total") or 0)

    @staticmethod
    def _extract_stage_artifact_metrics(stage: str, art_doc: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(art_doc, dict):
            return {}
        _MAX_INT = (1 << 63) - 1
        def _fin(v: Any) -> float | None:
            return float(v) if (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0) else None
        def _nint(v: Any) -> int:
            return min(_MAX_INT, int(v)) if (isinstance(v, int) and not isinstance(v, bool) and v >= 0) else 0
        if stage == "c1_5w" and isinstance(art_doc.get("workloads"), dict):
            wl = art_doc["workloads"]
            off_vals: list[float] = []
            wall_sum = 0.0
            in_sum = 0
            out_sum = 0
            leaks_sum = 0
            for wv in wl.values():
                if not isinstance(wv, dict):
                    continue
                leaks_sum += _nint(wv.get("leaks"))
                modes = wv.get("modes")
                if not isinstance(modes, dict):
                    continue
                off_m = modes.get("off")
                if isinstance(off_m, dict):
                    mt = _fin(off_m.get("median_tps"))
                    if mt is not None:
                        off_vals.append(mt)
                for mv in modes.values():
                    if not isinstance(mv, dict):
                        continue
                    for r in mv.get("runs") or []:
                        if isinstance(r, dict):
                            rw = _fin(r.get("wall_s"))
                            if rw is not None:
                                wall_sum += rw
                            in_sum += _nint(r.get("prompt_tokens"))
                            out_sum += _nint(r.get("completion_tokens"))
            import statistics as _stats
            med_tps = round(float(_stats.median(off_vals)), 2) if off_vals else None
            return {
                "wall_s": round(wall_sum, 2) if wall_sum > 0 else None,
                "prompt_tokens": in_sum,
                "completion_tokens": out_sum,
                "reasoning_tokens": 0,
                "tps": med_tps,
                "score_pct": None,
                "leaks": leaks_sum,
            }
        summ = art_doc.get("summary")
        if not isinstance(summ, dict):
            return {}
        wall = _fin(summ.get("wall_s") if summ.get("wall_s") is not None else summ.get("wall_clock_s"))
        in_t = _nint(summ.get("prompt_tokens") if summ.get("prompt_tokens") is not None else summ.get("input_tokens"))
        out_t = _nint(summ.get("completion_tokens") if summ.get("completion_tokens") is not None else summ.get("output_tokens"))
        reas_t = _nint(summ.get("reasoning_tokens"))
        leaks_v = _nint(summ.get("leaks"))
        tps_raw = summ.get("tps")
        if tps_raw is None:
            tps_raw = summ.get("wall_output_tps")
        if tps_raw is None:
            tps_raw = summ.get("overall_comp_tps")
        if tps_raw is None:
            tps_raw = summ.get("agg_completion_tps")
        if stage == "concurrency_slo":
            if tps_raw is None:
                tps_raw = summ.get("max_slo_agg_tok_s") or summ.get("peak_agg_tok_s")
            c_rows = art_doc.get("rows")
            if isinstance(c_rows, list) and c_rows:
                if wall is None:
                    rw_vals = [_fin(r.get("wall_s")) for r in c_rows if isinstance(r, dict)]
                    rw_sum = sum(v for v in rw_vals if v is not None)
                    wall = rw_sum if rw_sum > 0 else None
                if out_t == 0:
                    out_t = sum(_nint(r.get("total_tokens")) for r in c_rows if isinstance(r, dict))
        tps = _fin(tps_raw)
        sp_raw = summ.get("score_pct")
        if sp_raw is None:
            sp_raw = summ.get("pass_pct")
        if sp_raw is None:
            sp_raw = summ.get("composite_index")
        if sp_raw is None and isinstance(art_doc.get("pillars"), dict) and len(art_doc["pillars"]) == 1:
            sole_p = next(iter(art_doc["pillars"].values()))
            if isinstance(sole_p, dict):
                sp_raw = sole_p.get("score_pct")
        if sp_raw is None and stage == "svg_visual":
            srows = art_doc.get("rows")
            if isinstance(srows, list) and srows:
                valid_svg = sum(1 for r in srows if isinstance(r, dict) and r.get("status") == "review")
                sp_raw = 100.0 * valid_svg / len(srows)
        if sp_raw is None and stage == "tool_audit":
            p_cnt = summ.get("passed")
            t_cnt = summ.get("total")
            if isinstance(p_cnt, int) and not isinstance(p_cnt, bool) and isinstance(t_cnt, int) and not isinstance(t_cnt, bool) and t_cnt > 0:
                sp_raw = 100.0 * p_cnt / t_cnt
        sp = _fin(sp_raw)
        return {
            "wall_s": round(wall, 2) if wall is not None else None,
            "prompt_tokens": in_t,
            "completion_tokens": out_t,
            "reasoning_tokens": reas_t,
            "tps": round(tps, 2) if tps is not None else None,
            "score_pct": round(sp, 2) if sp is not None else None,
            "leaks": leaks_v,
        }

    def _run_worker(self, run_id: str, rig: dict[str, Any], cancel_ev: threading.Event) -> None:
        stage_artifacts: dict[str, str] = {}
        failed_stages: list[tuple[str, str]] = []
        stage_intervals: list[tuple[float, float]] = []
        results_lock = threading.Lock()
        final_status = "done"
        final_error = ""
        try:
            rec = self.store.get_run(run_id)
            if not rec:
                return
            opts = rec.get("options") or {}
            run_dir = Path(rec["run_dir"])
            run_dir.mkdir(parents=True, exist_ok=True)
            progress_file = run_dir / "progress.jsonl"
            executor = self._stage_executor or self._run_subprocess_stage
            self._broadcast("run_started", {"rig_id": rig["id"], "model": rec["model"]}, run_id=run_id)

            def _run_iq_coalesced(iq_stages_in_run: list[str]) -> None:
                group_key = "iq_v2" if set(_ALL_IQ_KEYS).issubset(set(iq_stages_in_run)) else "iq_subset"
                for st in iq_stages_in_run:
                    self.store.upsert_stage(run_id, st, status="running", total=self._stage_expected_total(st, opts), message=f"Running in coalesced {group_key}")
                group_pf = run_dir / f"progress_{group_key}.jsonl"
                cmd, art_path = _build_iq_command(group_key, iq_stages_in_run, rec, rig, run_dir, group_pf)

                def _on_iq_ev(ev: dict[str, Any], _gk: str = group_key, _iqs: list[str] = list(iq_stages_in_run)) -> None:
                    clean_ev = _sanitize_progress_event(ev)
                    pillar = str(clean_ev.get("pillar") or "")
                    mapped = _IQ_PILLAR_TO_STAGE.get(pillar)
                    target_st = mapped if (mapped and mapped in _iqs) else _gk
                    try:
                        comp = int(clean_ev.get("completed") or 0)
                        tot = int(clean_ev.get("total") or 0)
                        leaks_v = int(clean_ev.get("leaks") or 0)
                        errs_v = int(clean_ev.get("errors") or 0)
                    except (ValueError, TypeError):
                        comp = tot = leaks_v = errs_v = 0
                    if mapped and mapped in _iqs:
                        sp_v = clean_ev.get("score_pct")
                        tps_v = clean_ev.get("tps")
                        ws_v = clean_ev.get("wall_s")
                        sp_f = float(sp_v) if isinstance(sp_v, (int, float)) and not isinstance(sp_v, bool) and math.isfinite(sp_v) else None
                        tps_f = float(tps_v) if isinstance(tps_v, (int, float)) and not isinstance(tps_v, bool) and math.isfinite(tps_v) else None
                        ws_f = float(ws_v) if isinstance(ws_v, (int, float)) and not isinstance(ws_v, bool) and math.isfinite(ws_v) and ws_v >= 0 else None
                        try:
                            in_t_v = int(clean_ev.get("prompt_tokens") or 0)
                            out_t_v = int(clean_ev.get("completion_tokens") or 0)
                            reas_t_v = int(clean_ev.get("reasoning_tokens") or 0)
                        except (ValueError, TypeError):
                            in_t_v = out_t_v = reas_t_v = 0
                        eff_tot = self._stage_expected_total(target_st, opts) or tot
                        self.store.upsert_stage(
                            run_id, target_st, status="running", pillar=pillar,
                            completed=comp, total=eff_tot,
                            score_pct=sp_f,
                            tps=tps_f,
                            wall_s=ws_f,
                            prompt_tokens=in_t_v,
                            completion_tokens=out_t_v,
                            reasoning_tokens=reas_t_v,
                            leaks=0, errors=0, message=str(clean_ev.get("message") or ""),
                        )
                        self._broadcast("stage_progress", {**clean_ev, "stage": target_st, "total": eff_tot}, run_id=run_id, stage=target_st)

                t0_iq = time.monotonic()
                try:
                    rc, art_path, err = self._run_subprocess_cmd(
                        cmd, art_path, rec, rig, run_dir / f"{group_key}.log", group_pf, cancel_ev, _on_iq_ev, stage_label=group_key
                    )
                finally:
                    t1_iq = time.monotonic()
                    with results_lock:
                        stage_intervals.append((t0_iq, t1_iq))
                if cancel_ev.is_set():
                    for st in iq_stages_in_run:
                        self.store.upsert_stage(run_id, st, status="cancelled", message="Cancelled")
                    return
                art_doc = _read_json_safe(art_path)
                if not art_doc:
                    err_text = redact_secrets(err) if rc != 0 else f"Missing or empty artifact JSON: {art_path}"
                    for st in iq_stages_in_run:
                        self.store.upsert_stage(run_id, st, status="failed", score_pct=None, clear_score=True, errors=1, message=err_text, artifact_path=art_path)
                        self._broadcast(
                            "stage_done",
                            {"stage": st, "status": "failed", "score_pct": None, "artifact": Path(art_path).name, "message": err_text},
                            run_id=run_id, stage=st,
                        )
                    with results_lock:
                        failed_stages.append((group_key, err_text))
                    return
                with results_lock:
                    stage_artifacts[group_key] = art_path
                benches = art_doc.get("benchmarks") if isinstance(art_doc.get("benchmarks"), list) else []
                rows_by_stage: dict[str, list[dict[str, Any]]] = {st: [] for st in iq_stages_in_run}
                for b in benches:
                    if isinstance(b, dict):
                        mapped_st = _IQ_PILLAR_TO_STAGE.get(str(b.get("id") or ""))
                        if mapped_st and mapped_st in rows_by_stage:
                            rows_by_stage[mapped_st].append(b)
                iq_any_failed = False
                for st in iq_stages_in_run:
                    tot_st = self._stage_expected_total(st, opts)
                    srows = rows_by_stage.get(st) or []
                    if srows:
                        comp_st = sum(int(b.get("n_scored") or 0) for b in srows)
                        tot_meas = sum(int(b.get("n_target") or 0) for b in srows)
                        if tot_meas > 0:
                            tot_st = tot_meas
                        sc_pairs = [
                            (float(b["score_pct"]), max(1, int(b.get("n_scored") or b.get("n_target") or 1)))
                            for b in srows
                            if isinstance(b.get("score_pct"), (int, float)) and not isinstance(b.get("score_pct"), bool) and math.isfinite(b["score_pct"])
                        ]
                        sp_st = round(sum(s * w for s, w in sc_pairs) / sum(w for _, w in sc_pairs), 2) if sc_pairs else None
                        tps_vals = [
                            float(b["agg_completion_tps"])
                            for b in srows
                            if isinstance(b.get("agg_completion_tps"), (int, float)) and not isinstance(b.get("agg_completion_tps"), bool) and math.isfinite(b["agg_completion_tps"])
                        ]
                        tps_st = round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else None
                        wall_vals = [
                            float(b["wall_s"] if b.get("wall_s") is not None else b["wall_clock_s"])
                            for b in srows
                            if isinstance(b.get("wall_s") if b.get("wall_s") is not None else b.get("wall_clock_s"), (int, float))
                            and not isinstance(b.get("wall_s") if b.get("wall_s") is not None else b.get("wall_clock_s"), bool)
                            and math.isfinite(b.get("wall_s") if b.get("wall_s") is not None else b.get("wall_clock_s"))
                            and (b.get("wall_s") if b.get("wall_s") is not None else b.get("wall_clock_s")) >= 0
                        ]
                        wall_st = round(max(wall_vals), 2) if wall_vals else None
                        in_st = sum(int(b.get("prompt_tokens") or 0) for b in srows)
                        out_st = sum(int(b.get("completion_tokens") or 0) for b in srows)
                        reas_st = sum(int(b.get("reasoning_tokens") or 0) for b in srows)
                        leaks_st = sum(int(b.get("dsml_leaks") or 0) for b in srows)
                        errs_st = sum(int(b.get("sample_errors") or 0) for b in srows)
                        st_ok = (
                            all(str(b.get("status") or "") in ("success", "done", "complete") for b in srows)
                            and errs_st == 0
                            and comp_st >= tot_st
                        )
                        st_status = "done" if st_ok else "failed"
                        st_msg = "Completed" if st_ok else f"Incomplete ({comp_st}/{tot_st}, errors={errs_st})"
                    else:
                        comp_st, sp_st, tps_st, wall_st, in_st, out_st, reas_st, leaks_st, errs_st, st_status = 0, None, None, None, 0, 0, 0, 0, 1, "failed"
                        st_msg = redact_secrets(err) if err else f"Missing benchmark row for {st}"
                    self.store.upsert_stage(
                        run_id, st, status=st_status, completed=comp_st, total=tot_st,
                        score_pct=sp_st, clear_score=True, tps=tps_st, wall_s=wall_st,
                        prompt_tokens=in_st, completion_tokens=out_st, reasoning_tokens=reas_st,
                        leaks=leaks_st, errors=errs_st,
                        artifact_path=art_path, message=st_msg,
                    )
                    self._broadcast(
                        "stage_done",
                        {
                            "stage": st, "status": st_status, "artifact": Path(art_path).name,
                            "total": tot_st, "completed": comp_st, "score_pct": sp_st,
                            "tps": tps_st, "wall_s": wall_st,
                            "prompt_tokens": in_st, "completion_tokens": out_st, "reasoning_tokens": reas_st,
                            "message": st_msg,
                        },
                        run_id=run_id, stage=st,
                    )
                    if st_status != "done":
                        iq_any_failed = True
                        with results_lock:
                            failed_stages.append((st, f"{st}: {st_msg}"))
                if rc != 0 and not iq_any_failed:
                    with results_lock:
                        failed_stages.append((group_key, redact_secrets(err)))

            def _execute_stage(stage: str, *, peak_slo_override: int | None = None) -> None:
                if cancel_ev.is_set():
                    return
                default_total = self._stage_expected_total(stage, opts)
                self.store.upsert_stage(run_id, stage, status="running", total=default_total, message="Starting")
                self._broadcast("stage_progress", {"stage": stage, "status": "running", "completed": 0, "total": default_total}, run_id=run_id, stage=stage)

                def _on_ev(ev: dict[str, Any], st: str = stage, dtot: int = default_total) -> None:
                    clean_ev = _sanitize_progress_event(ev)
                    try:
                        comp = int(clean_ev.get("completed") or 0)
                        tot_raw = clean_ev.get("total")
                        tot_val = int(tot_raw) if tot_raw not in (None, "", 0) else dtot
                        leaks_v = int(clean_ev.get("leaks") or 0)
                        errs_v = int(clean_ev.get("errors") or 0)
                    except (ValueError, TypeError):
                        return
                    sp_v = clean_ev.get("score_pct") if isinstance(clean_ev.get("score_pct"), (int, float)) and not isinstance(clean_ev.get("score_pct"), bool) and math.isfinite(clean_ev.get("score_pct")) else None
                    tps_v = clean_ev.get("tps") if isinstance(clean_ev.get("tps"), (int, float)) and not isinstance(clean_ev.get("tps"), bool) and math.isfinite(clean_ev.get("tps")) else None
                    ws_v = clean_ev.get("wall_s") if isinstance(clean_ev.get("wall_s"), (int, float)) and not isinstance(clean_ev.get("wall_s"), bool) and math.isfinite(clean_ev.get("wall_s")) and clean_ev.get("wall_s") >= 0 else None
                    try:
                        in_t_v = int(clean_ev.get("prompt_tokens") or 0)
                        out_t_v = int(clean_ev.get("completion_tokens") or 0)
                        reas_t_v = int(clean_ev.get("reasoning_tokens") or 0)
                    except (ValueError, TypeError):
                        in_t_v = out_t_v = reas_t_v = 0
                    clean_ev.update({
                        "stage": st, "completed": comp, "total": tot_val, "score_pct": sp_v, "tps": tps_v,
                        "wall_s": ws_v, "prompt_tokens": in_t_v, "completion_tokens": out_t_v, "reasoning_tokens": reas_t_v,
                        "leaks": leaks_v, "errors": errs_v,
                    })
                    self.store.upsert_stage(
                        run_id, st,
                        status=str(clean_ev.get("status") or "running"),
                        pillar=str(clean_ev.get("pillar") or ""),
                        completed=comp, total=tot_val, score_pct=sp_v, tps=tps_v,
                        wall_s=ws_v, prompt_tokens=in_t_v, completion_tokens=out_t_v, reasoning_tokens=reas_t_v,
                        leaks=leaks_v, errors=errs_v, message=str(clean_ev.get("message") or ""),
                    )
                    self._broadcast("stage_progress", clean_ev, run_id=run_id, stage=st)

                t0_st = time.monotonic()
                try:
                    if self._stage_executor is None:
                        rc, art_path, err = self._run_subprocess_stage(
                            stage, rec, rig, run_dir, progress_file, cancel_ev, _on_ev,
                            peak_slo_override=peak_slo_override,
                        )
                    else:
                        rc, art_path, err = executor(stage, rec, rig, run_dir, progress_file, cancel_ev, _on_ev)
                finally:
                    t1_st = time.monotonic()
                    with results_lock:
                        stage_intervals.append((t0_st, t1_st))
                if cancel_ev.is_set():
                    self.store.upsert_stage(run_id, stage, status="cancelled", message="Cancelled")
                    return
                if rc != 0:
                    if rc == 1 and self._stage_executor is None:
                        art_doc = _read_json_safe(art_path)
                        is_gate_ok, gate_msg = _is_completed_gate_receipt(stage, art_doc)
                        if is_gate_ok:
                            with results_lock:
                                stage_artifacts[stage] = art_path
                            done_metrics = self._extract_stage_artifact_metrics(stage, art_doc)
                            cur_row = next((s for s in (self.store.get_run(run_id) or {}).get("stage_progress", []) if s["stage"] == stage), {})
                            comp_g = int(cur_row.get("completed") or 0)
                            tot_g = int(cur_row.get("total") or default_total)
                            score_g = done_metrics.get("score_pct") if done_metrics.get("score_pct") is not None else cur_row.get("score_pct")
                            tps_g = done_metrics.get("tps") if done_metrics.get("tps") is not None else cur_row.get("tps")
                            leaks_g = int(done_metrics.get("leaks") if done_metrics.get("leaks") is not None else (cur_row.get("leaks") or 0))
                            self.store.upsert_stage(
                                run_id, stage, status="done",
                                completed=comp_g, total=tot_g,
                                score_pct=score_g,
                                tps=tps_g,
                                leaks=leaks_g,
                                errors=0,
                                artifact_path=art_path,
                                message=gate_msg,
                            )
                            self._broadcast(
                                "stage_done",
                                {"stage": stage, "status": "done", "artifact": Path(art_path).name, "completed": comp_g, "total": tot_g, "score_pct": score_g, "message": gate_msg},
                                run_id=run_id, stage=stage,
                            )
                            return
                    err_text = redact_secrets(err)
                    self.store.upsert_stage(run_id, stage, status="failed", score_pct=None, clear_score=True, errors=1, message=err_text, artifact_path=art_path)
                    self._broadcast(
                        "stage_done",
                        {"stage": stage, "status": "failed", "score_pct": None, "artifact": Path(art_path).name if art_path else "", "message": err_text},
                        run_id=run_id, stage=stage,
                    )
                    with results_lock:
                        failed_stages.append((stage, err_text))
                    return
                if self._stage_executor is None:
                    done_doc = _read_json_safe(art_path)
                    if not done_doc:
                        err_text = f"Stage {stage} exited 0 without producing valid non-empty JSON artifact: {art_path}"
                        self.store.upsert_stage(run_id, stage, status="failed", score_pct=None, clear_score=True, errors=1, message=err_text, artifact_path=art_path)
                        self._broadcast(
                            "stage_done",
                            {"stage": stage, "status": "failed", "score_pct": None, "artifact": Path(art_path).name if art_path else "", "message": err_text},
                            run_id=run_id, stage=stage,
                        )
                        with results_lock:
                            failed_stages.append((stage, err_text))
                        return
                    done_metrics = self._extract_stage_artifact_metrics(stage, done_doc)
                    # Reject invalid/partial receipts exiting 0 so incomplete runs never masquerade as done.
                    d_summ = done_doc.get("summary") if isinstance(done_doc.get("summary"), dict) else None
                    d_state = str((d_summ or {}).get("state") or (d_summ or {}).get("suite_status") or "").lower()
                    d_errs = (d_summ or {}).get("errors") if isinstance((d_summ or {}).get("errors"), int) and not isinstance((d_summ or {}).get("errors"), bool) else (
                        (d_summ or {}).get("sample_errors") if isinstance((d_summ or {}).get("sample_errors"), int) and not isinstance((d_summ or {}).get("sample_errors"), bool) else 0
                    )
                    if stage == "c1_5w":
                        receipt_invalid = not (isinstance(done_doc.get("workloads"), dict) and bool(done_doc["workloads"]))
                    elif stage == "standard_prefill":
                        s2 = done_doc.get("section2_speed")
                        if not isinstance(s2, dict):
                            receipt_invalid = True
                        else:
                            receipt_invalid = False
                            for sec_key, sub_key in (("depths", "depths"), ("concurrency", "levels")):
                                sec_val = s2.get(sec_key)
                                if isinstance(sec_val, dict) and sec_val:
                                    items_ok = 0
                                    items_seen = 0
                                    for mv in sec_val.values():
                                        sub_list = mv.get(sub_key) if isinstance(mv, dict) else (mv if isinstance(mv, list) else None)
                                        if isinstance(sub_list, list):
                                            items_seen += len(sub_list)
                                            items_ok += sum(
                                                1 for it in sub_list
                                                if isinstance(it, dict) and (
                                                    it.get("ok") is True
                                                    or (isinstance(it.get("ok"), int) and not isinstance(it.get("ok"), bool) and it.get("ok") > 0)
                                                )
                                            )
                                    if items_seen > 0 and items_ok == 0:
                                        receipt_invalid = True
                                elif isinstance(sec_val, list) and sec_val:
                                    if sum(
                                        1 for it in sec_val
                                        if isinstance(it, dict) and (
                                            it.get("ok") is True
                                            or (isinstance(it.get("ok"), int) and not isinstance(it.get("ok"), bool) and it.get("ok") > 0)
                                        )
                                    ) == 0:
                                        receipt_invalid = True
                    else:
                        receipt_invalid = (
                            d_summ is None
                            or d_state in ("invalid", "failed", "incomplete", "partial")
                            or d_errs > 0
                        )
                    if receipt_invalid:
                        err_text = f"Stage {stage} receipt invalid (state={d_state or 'missing_summary'}, errors={d_errs})"
                        self.store.upsert_stage(
                            run_id, stage, status="failed",
                            score_pct=None, clear_score=True,
                            wall_s=done_metrics.get("wall_s"),
                            prompt_tokens=int(done_metrics.get("prompt_tokens") or 0),
                            completion_tokens=int(done_metrics.get("completion_tokens") or 0),
                            reasoning_tokens=int(done_metrics.get("reasoning_tokens") or 0),
                            errors=max(1, d_errs), message=err_text, artifact_path=art_path,
                        )
                        self._broadcast(
                            "stage_done",
                            {**done_metrics, "stage": stage, "status": "failed", "artifact": Path(art_path).name if art_path else "", "score_pct": None, "message": err_text},
                            run_id=run_id, stage=stage,
                        )
                        with results_lock:
                            failed_stages.append((stage, err_text))
                        return
                else:
                    done_metrics = {}
                with results_lock:
                    stage_artifacts[stage] = art_path
                cur_row = next((s for s in (self.store.get_run(run_id) or {}).get("stage_progress", []) if s["stage"] == stage), {})
                tot = int(cur_row.get("total") or default_total)
                self.store.upsert_stage(
                    run_id, stage, status="done", completed=tot, total=tot,
                    score_pct=done_metrics.get("score_pct"),
                    clear_score=(self._stage_executor is None),
                    tps=done_metrics.get("tps"),
                    wall_s=done_metrics.get("wall_s"),
                    prompt_tokens=int(done_metrics.get("prompt_tokens") or 0),
                    completion_tokens=int(done_metrics.get("completion_tokens") or 0),
                    reasoning_tokens=int(done_metrics.get("reasoning_tokens") or 0),
                    leaks=int(done_metrics.get("leaks") or 0),
                    errors=0,
                    artifact_path=art_path, message="Completed",
                )
                self._broadcast(
                    "stage_done",
                    {"stage": stage, "status": "done", "artifact": Path(art_path).name, "completed": tot, "total": tot, **done_metrics},
                    run_id=run_id, stage=stage,
                )

            rig_peak_slo = int(rig.get("peak_slo_concurrency") or 0) if rec["provider"] in ("local", "openai-compat") else 0
            stage_parallel = 2 if rig_peak_slo >= 32 else 1
            stage_peak_slo = min(32, rig_peak_slo // 2) if stage_parallel > 1 else None

            iq_stages_in_run = [s for s in rec["stages"] if s in _IQ_INDIVIDUAL]
            iq_coalesced_done = False

            if stage_parallel <= 1:
                for stage in rec["stages"]:
                    if cancel_ev.is_set():
                        break
                    if self._stage_executor is None and stage in _IQ_INDIVIDUAL and len(iq_stages_in_run) >= 2:
                        if iq_coalesced_done:
                            continue
                        iq_coalesced_done = True
                        _run_iq_coalesced(iq_stages_in_run)
                        if cancel_ev.is_set():
                            break
                        continue
                    _execute_stage(stage)
                    if cancel_ev.is_set():
                        break
            else:
                phase3_solo = [
                    s for s in rec["stages"]
                    if s not in _IQ_INDIVIDUAL
                    and (s in _SOLO_SPEED_AND_AUDIT_STAGES or STAGES.get(s, {}).get("requires_docker"))
                ]
                phase3_set = set(phase3_solo)
                phase2_pool = [s for s in rec["stages"] if s not in _IQ_INDIVIDUAL and s not in phase3_set]

                # Phase 1 (Solo): IQ block at full rig Peak SLO
                if iq_stages_in_run and not cancel_ev.is_set():
                    if self._stage_executor is None and len(iq_stages_in_run) >= 2:
                        _run_iq_coalesced(iq_stages_in_run)
                    else:
                        for st in iq_stages_in_run:
                            if cancel_ev.is_set():
                                break
                            _execute_stage(st, peak_slo_override=None)

                # Phase 2 (Dynamic Ready-Queue Pipelined Pool): non-IQ, non-speed/audit, non-Docker stages
                if phase2_pool and not cancel_ev.is_set():
                    if len(phase2_pool) == 1:
                        _execute_stage(phase2_pool[0], peak_slo_override=None)
                    else:
                        pending = sorted(phase2_pool, key=lambda s: (_PHASE2_PRIORITY.get(s, 100), phase2_pool.index(s)))
                        sched_cond = threading.Condition()
                        active_classes_map: dict[str, frozenset[str]] = {}

                        def _phase2_worker() -> None:
                            while not cancel_ev.is_set():
                                picked: str | None = None
                                with sched_cond:
                                    while not cancel_ev.is_set():
                                        if not pending:
                                            return
                                        used_classes: set[str] = set()
                                        for cls_set in active_classes_map.values():
                                            used_classes.update(cls_set)
                                        idx_pick = next(
                                            (
                                                i for i, cand in enumerate(pending)
                                                if not (_STAGE_RESOURCE_CLASSES.get(cand, frozenset()) & used_classes)
                                            ),
                                            None,
                                        )
                                        if idx_pick is not None:
                                            picked = pending.pop(idx_pick)
                                            active_classes_map[picked] = _STAGE_RESOURCE_CLASSES.get(picked, frozenset())
                                            break
                                        if not active_classes_map:
                                            picked = pending.pop(0)
                                            active_classes_map[picked] = _STAGE_RESOURCE_CLASSES.get(picked, frozenset())
                                            break
                                        sched_cond.wait(timeout=0.5)
                                if picked is None:
                                    return
                                try:
                                    _execute_stage(picked, peak_slo_override=stage_peak_slo)
                                except Exception as exc:
                                    err_text = redact_secrets(f"{type(exc).__name__}: {exc}")
                                    self.store.upsert_stage(run_id, picked, status="failed", score_pct=None, clear_score=True, errors=1, message=err_text)
                                    self._broadcast("stage_done", {"stage": picked, "status": "failed", "score_pct": None, "message": err_text}, run_id=run_id, stage=picked)
                                    with results_lock:
                                        failed_stages.append((picked, err_text))
                                finally:
                                    with sched_cond:
                                        active_classes_map.pop(picked, None)
                                        sched_cond.notify_all()

                        n_workers = min(stage_parallel, len(pending))
                        pool_threads = [threading.Thread(target=_phase2_worker, daemon=True) for _ in range(n_workers)]
                        for t in pool_threads:
                            t.start()
                        for t in pool_threads:
                            t.join()

                # Phase 3 (Strictly Solo): speed, compliance, and Docker stages on an idle cluster
                for st in phase3_solo:
                    if cancel_ev.is_set():
                        break
                    _execute_stage(st, peak_slo_override=None)

            if cancel_ev.is_set():
                final_status = "cancelled"
                final_error = "Cancelled by user"
                cur_after = self.store.get_run(run_id) or {}
                for sp in cur_after.get("stage_progress") or []:
                    if sp.get("status") == "queued":
                        self.store.upsert_stage(
                            run_id,
                            str(sp["stage"]),
                            status="cancelled",
                            message="Cancelled before start",
                        )
            elif failed_stages:
                final_status = "failed"
                final_error = f"{len(failed_stages)} stage(s) failed: " + "; ".join(m for _, m in failed_stages[:5])
            else:
                final_status = "done"
            rec_now = self.store.get_run(run_id)
            if rec_now and stage_artifacts and final_status != "cancelled":
                self.store.update_run(run_id, status="scoring")
                with results_lock:
                    merged_wall = _merge_intervals_wall_s(list(stage_intervals)) if stage_intervals else None
                summary = summarize_run_artifacts(rec_now, stage_artifacts, active_wall_s=merged_wall)
                if cancel_ev.is_set():
                    final_status = "cancelled"
                    final_error = "Cancelled during scoring"
                else:
                    self.store.update_run(run_id, summary=summary)
        except Exception as exc:
            final_status = "failed"
            final_error = redact_secrets(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                self.store.update_run(
                    run_id, status=final_status, pid=None, error=final_error, finished_at=utc_now(),
                )
            except Exception:
                pass
            self.locks.release(rig["id"], run_id)
            with self._state_lock:
                self._cancel_events.pop(run_id, None)
                self._workers.pop(run_id, None)
            try:
                self._broadcast("run_finished", {"status": final_status, "error": final_error, "locks": self.locks.snapshot()}, run_id=run_id)
            except Exception:
                pass
            if not self._shutting_down:
                try:
                    self.dispatch_pending()
                except Exception:
                    pass

    def import_existing_results(self, scan_dir: str | Path, *, allowed_roots: tuple[Path, ...] | None = None) -> list[dict[str, Any]]:
        """Scan saved benchmark JSON receipts safely inside repo results/ or machines/."""
        p_in = Path(scan_dir)
        target = (p_in if p_in.is_absolute() else (REPO_ROOT / p_in)).resolve()
        roots = allowed_roots or ((REPO_ROOT / "results").resolve(), (REPO_ROOT / "machines").resolve())
        if not any(target == r or r in target.parents for r in roots):
            raise ValueError("Import path must stay inside results/ or machines/")
        if not target.is_dir():
            raise FileNotFoundError(f"Directory not found: {target}")

        def _filter_receipt_paths(raw_rp: Any, fallback_file: Path) -> dict[str, str]:
            if not isinstance(raw_rp, dict):
                return {"scorecard": str(fallback_file)}
            safe: dict[str, str] = {}
            for k, v in raw_rp.items():
                if not isinstance(v, str) or not v.strip():
                    continue
                vp = Path(v)
                try:
                    if vp.is_absolute():
                        vres = vp.resolve()
                    else:
                        cand1 = (fallback_file.parent / vp).resolve()
                        cand2 = (REPO_ROOT / vp).resolve()
                        vres = cand1 if cand1.is_file() else (cand2 if cand2.is_file() else cand1)
                except OSError:
                    continue
                if any(vres == r or r in vres.parents for r in roots):
                    safe[str(k)] = str(vres)
            return safe or {"scorecard": str(fallback_file)}

        imported: list[dict[str, Any]] = []
        existing_receipts = self.store.list_all_receipt_keys()
        for jf in sorted(target.rglob("*.json")):
            if jf.is_symlink():
                continue
            try:
                jres = jf.resolve()
            except OSError:
                continue
            if not jres.is_relative_to(target):
                continue
            if jres.is_relative_to(self.runs_root):
                continue
            doc = _read_json_safe(jres)
            if not doc:
                continue
            schema = str(doc.get("schema") or "")
            if schema.startswith("openllms-frontier-scorecard/3."):
                if str(doc.get("status") or "").lower() in ("failed", "cancelled", "invalid"):
                    continue
                summ_doc = doc.get("summary") or {}
                if not isinstance(summ_doc, dict) or str(summ_doc.get("suite_status") or "").lower() == "failed":
                    continue
                rp = _filter_receipt_paths(doc.get("receipt_paths"), jres)
                rec_key = json.dumps(rp, sort_keys=True)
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
                            "scorecard_summary": summ_doc,
                            "pillars": doc.get("pillars") or {},
                            "speed": doc.get("speed") or {},
                            "receipt_paths": rp,
                        },
                        "run_dir": str(jres.parent),
                        "started_at": doc.get("started_at"),
                        "finished_at": doc.get("finished_at") or utc_now(),
                    }
                )
                imported.append(rec)
            elif schema.startswith("openllms-iq-standard/"):
                iq_sum = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
                if str(iq_sum.get("suite_status") or "").lower() == "failed":
                    continue
                rp = {"iq_json": str(jres)}
                rec_key = json.dumps(rp, sort_keys=True)
                if rec_key in existing_receipts:
                    continue
                sc = aggregate_artifacts(iq_doc=doc, receipt_paths=rp)
                if not sc.get("pillars") and not sc.get("speed"):
                    continue
                existing_receipts.add(rec_key)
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
                        "run_dir": str(jres.parent),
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
        run_dir = Path(rec["run_dir"]).resolve()
        if stage:
            if not re.fullmatch(r"[A-Za-z0-9._-]+", stage) or ".." in stage:
                raise ValueError(f"Invalid log stage name: {stage!r}")
            log_file = (run_dir / f"{stage}.log").resolve()
            if not log_file.is_relative_to(run_dir):
                raise ValueError(f"Log path outside run directory: {stage!r}")
            files = [log_file] if log_file.is_file() else []
        else:
            files = [
                f for f in sorted(run_dir.glob("*.log"))
                if not f.is_symlink() and f.resolve().is_relative_to(run_dir)
            ]
        out: dict[str, str] = {}
        for f in files:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            out[f.stem] = redact_secrets("\n".join(lines[-max(1, min(tail, 2000)):]))
        return {"run_id": run_id, "logs": out}


def build_leaderboard(store: DashboardStore) -> list[dict[str, Any]]:
    """Build normalized leaderboard rows for all runs with scored artifacts."""
    rows: list[dict[str, Any]] = []
    for r in store.list_runs(status="done", limit=500):
        summ = r.get("summary") or {}
        sc_sum = summ.get("scorecard_summary") or {}
        pillars = summ.get("pillars") or {}
        speed = summ.get("speed") or {}
        if not pillars and not speed:
            continue
        opts = r.get("options") or {}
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
                "effort": opts.get("effort"),
                "iq_tier": opts.get("iq_tier"),
                "fast_mode": bool(opts.get("fast_mode")),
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
                        "score_pct": None if (p.get("eligible") is False or p.get("fallback_failed")) else p.get("score_pct"),
                        "state": p.get("state"),
                        "strict_pct": p.get("strict_pct"),
                        "hallucination_pct": p.get("hallucination_pct"),
                        "accuracy_pct": p.get("accuracy_pct"),
                        "dsml_leaks": p.get("dsml_leaks"),
                        "refusals": p.get("refusals"),
                        "fallbacks": p.get("fallbacks"),
                        "fallback_models": p.get("fallback_models") or [],
                        "fallback_failed": bool(p.get("fallback_failed")),
                        "n": p.get("n"),
                        "wall_s": p.get("wall_s"),
                        "total_tokens": p.get("total_tokens"),
                        "tps": p.get("tps"),
                    }
                    for pid, p in pillars.items()
                    if isinstance(p, dict)
                },
                "telemetry": sc_sum.get("telemetry") or {},
                "dsml_leaks": sc_sum.get("dsml_leaks"),
                "total_refusals": sc_sum.get("total_refusals"),
                "total_fallbacks": sc_sum.get("total_fallbacks"),
                "fallback_models": sc_sum.get("fallback_models") or [],
                "solo_off_median_tps": speed.get("c1_off_median_tps"),
                "max_slo_concurrency": speed.get("max_slo_concurrency"),
                "max_slo_agg_tok_s": speed.get("max_slo_agg_tok_s"),
                "finished_at": r.get("finished_at") or r.get("created_at"),
            }
        )
    def _rank_num(val: Any) -> float:
        return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else -1.0

    rows.sort(
        key=lambda x: (
            isinstance(x["headroom_v3"], (int, float)) and not isinstance(x["headroom_v3"], bool),
            _rank_num(x["headroom_v3"]),
            _rank_num(x["headroom_det_5p"]),
            _rank_num(x["continuity_v2"]),
            _rank_num(x["gambit_upstream"]),
        ),
        reverse=True,
    )
    return rows
