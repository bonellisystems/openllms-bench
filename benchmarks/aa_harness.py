#!/usr/bin/env python3
"""Artificial Analysis open-harness planner, environment checker, and result normalizer.

Bridges openllms-bench with Artificial Analysis's published open-source evaluation harnesses
and public datasets without claiming leaderboard equivalence where upstream datasets or
judges remain private:
  - Harbor + mini-swe-agent : Terminal-Bench 4.1 (66 tasks, 500 steps, 3 repeats)
                              Terminal-Bench-Science 0.1 (70 tasks, 1,000 steps, 3 repeats)
  - ArtificialAnalysis/Stirrup : EnterpriseOps-Gym (oracle MCP tasks, 100 turns, 3 repeats)
                                 AA-Briefcase-Lite (public 5th demo scenario, 500 turns)
  - mac_bench.py (in-repo)  : AA-Omniscience-Public-v1.1 (300 public Qs) & IFBench (300/294 Qs)
  - ArtificialAnalysis/aa-agentperf-local : Multi-turn agentic serving speed & KV-cache replay

Standard library only. Never calls a model endpoint during `matrix`, `check`, `plan`, or `normalize`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any

SCHEMA_PLAN = "openllms-aa-harness-plan/1"
SCHEMA_SUMMARY = "openllms-aa-summary/1"
REPO_ROOT = Path(__file__).resolve().parent.parent

# Artificial Analysis Intelligence Index v5.1 constituent matrix (as of Dec 2026)
AA_V51_MATRIX: list[dict[str, Any]] = [
    {
        "id": "aa-briefcase-v1.1",
        "category": "Knowledge Work",
        "category_weight_pct": 25,
        "weight_pct": 15,
        "availability": "private",
        "tasks": 91,
        "repeats": 1,
        "max_steps": 500,
        "harness": "ArtificialAnalysis/Stirrup",
        "dataset": "private (public demo: ArtificialAnalysis/AA-Briefcase-Lite)",
        "scoring": "Crowd-BT Elo from 3-judge panels (rubric + analytical + presentation)",
        "local_target": "aa-briefcase-lite",
        "comparable_to_aa_v51": False,
        "note": "Official 91 tasks and pairwise Elo anchor pool are private; AA-Briefcase-Lite is demonstrative only.",
    },
    {
        "id": "automationbench-aa-1.5",
        "category": "Knowledge Work",
        "category_weight_pct": 25,
        "weight_pct": 5,
        "availability": "private",
        "tasks": 100,
        "repeats": 3,
        "max_steps": 50,
        "harness": "zapier/AutomationBench",
        "dataset": "private held-out set (public examples in zapier/AutomationBench)",
        "scoring": "Objective completion with guardrail-violation zeroing",
        "local_target": None,
        "comparable_to_aa_v51": False,
        "note": "Held-out 100-task evaluation set is private.",
    },
    {
        "id": "gdp-pdf-v1.1",
        "category": "Knowledge Work",
        "category_weight_pct": 25,
        "weight_pct": 5,
        "availability": "public_with_private_judge",
        "tasks": 100,
        "repeats": 5,
        "max_steps": 100,
        "harness": "ArtificialAnalysis/Stirrup",
        "dataset": "surgeai/GDP.pdf (https://github.com/surge-ai/gdp-pdf)",
        "scoring": "Agentic rubric judge (5x GPT-6 Luna medium majority), all-pass",
        "local_target": None,
        "comparable_to_aa_v51": False,
        "note": "Public dataset on Hugging Face/GitHub; AA parity requires proprietary 5x GPT-6 Luna agentic judge panel.",
    },
    {
        "id": "frontiercode-aa-2.0",
        "category": "Coding",
        "category_weight_pct": 25,
        "weight_pct": 15,
        "availability": "private",
        "tasks": 132,
        "repeats": 3,
        "max_steps": 500,
        "harness": "ArtificialAnalysis/Stirrup",
        "dataset": "private",
        "scoring": "Repository test suites + rubric judge with blocking checks",
        "local_target": None,
        "comparable_to_aa_v51": False,
        "note": "Private dataset and rubric checks (AA runs Stirrup with 500-step cap).",
    },
    {
        "id": "terminal-bench-4.1",
        "category": "Coding",
        "category_weight_pct": 25,
        "weight_pct": 10,
        "availability": "public",
        "tasks": 66,
        "repeats": 3,
        "max_steps": 500,
        "harness": "harbor + mini-swe-agent",
        "dataset": "https://github.com/harbor-framework/terminal-bench",
        "scoring": "Isolated verifier container test suite pass/fail, pass@1 over 3 repeats",
        "local_target": "terminal-bench-4.1",
        "comparable_to_aa_v51": True,
        "note": "Fully reproducible locally with Harbor, Docker, and mini-swe-agent at 500 steps x 3 repeats.",
    },
    {
        "id": "terminal-bench-science-0.1",
        "category": "Science",
        "category_weight_pct": 25,
        "weight_pct": 15,
        "availability": "public",
        "tasks": 70,
        "repeats": 3,
        "max_steps": 1000,
        "harness": "harbor + mini-swe-agent",
        "dataset": "https://github.com/harbor-framework/terminal-bench-science",
        "scoring": "Isolated verifier container test suite pass/fail, pass@1 over 3 repeats",
        "local_target": "terminal-bench-science-0.1",
        "comparable_to_aa_v51": True,
        "note": "Fully reproducible locally with Harbor, Docker, and mini-swe-agent at 1,000 steps x 3 repeats (30s command timeout).",
    },
    {
        "id": "frontierphysics",
        "category": "Science",
        "category_weight_pct": 25,
        "weight_pct": 10,
        "availability": "private",
        "tasks": 54,
        "repeats": 3,
        "max_steps": 750,
        "harness": "ArtificialAnalysis/Stirrup",
        "dataset": "private",
        "scoring": "Mean rubric quality from 3x GPT-6 Luna (xhigh) reviewers, verifier-gated",
        "local_target": None,
        "comparable_to_aa_v51": False,
        "note": "Private dataset and proprietary judge panel (AA runs Stirrup with 750-step cap).",
    },
    {
        "id": "aa-omniscience-v1.1",
        "category": "General",
        "category_weight_pct": 25,
        "weight_pct": 15,
        "availability": "partial_public",
        "tasks": 3000,
        "repeats": 1,
        "max_steps": 1,
        "harness": "mac_bench.py (omniscience-all)",
        "dataset": "ArtificialAnalysis/AA-Omniscience-Public-v1.1 (300 public of 3,000)",
        "scoring": "Accuracy (10%) + Non-Hallucination Rate (5%); Net Score = (C - I) / N",
        "local_target": "aa-omniscience-public",
        "comparable_to_aa_v51": False,
        "note": "Public release is 300/3,000 questions (10%) and AA uses GPT-5.6 Luna (medium) as answer matcher.",
    },
    {
        "id": "hle-diamond",
        "category": "General",
        "category_weight_pct": 25,
        "weight_pct": 10,
        "availability": "gated_public",
        "tasks": 1000,
        "repeats": 1,
        "max_steps": 1,
        "harness": "centerforaisafety/hle",
        "dataset": "cais/hle-diamond (500 reasoning + 500 knowledge; 272 multimodal)",
        "scoring": "Answer matcher (GPT-5.6 Luna medium), pass@1",
        "local_target": None,
        "comparable_to_aa_v51": False,
        "note": "Gated Hugging Face dataset; requires external judge model for AA parity.",
    },
]

STANDALONE_TARGETS: dict[str, dict[str, Any]] = {
    "terminal-bench-4.1": {
        "name": "Terminal-Bench 4.1 (Harbor + mini-swe-agent)",
        "in_aa_v51": True,
        "aa_weight_pct": 10,
        "harness": "harbor",
        "agent": "mini-swe-agent",
        "repo": "https://github.com/harbor-framework/terminal-bench",
        "tasks": 66,
        "default_repeats": 3,
        "max_steps": 500,
        "requires": ["harbor", "docker"],
        "install": "uv tool install harbor && uv pip install mini-swe-agent",
        "comparability_note": "AA-aligned when run across all 66 tasks x 3 repeats with mini-swe-agent (500 steps) and isolated verifier containers.",
    },
    "terminal-bench-science-0.1": {
        "name": "Terminal-Bench-Science 0.1 (Harbor + mini-swe-agent)",
        "in_aa_v51": True,
        "aa_weight_pct": 15,
        "harness": "harbor",
        "agent": "mini-swe-agent",
        "repo": "https://github.com/harbor-framework/terminal-bench-science",
        "tasks": 70,
        "default_repeats": 3,
        "max_steps": 1000,
        "requires": ["harbor", "docker"],
        "install": "uv tool install harbor && uv pip install mini-swe-agent",
        "comparability_note": "AA-aligned when run across all 70 tasks x 3 repeats with mini-swe-agent (1,000 steps, 30s shell timeout).",
    },
    "enterpriseops-gym": {
        "name": "EnterpriseOps-Gym (Stirrup + ServiceNow MCP Gym)",
        "in_aa_v51": False,
        "aa_weight_pct": 0,
        "harness": "stirrup",
        "agent": "stirrup",
        "repo": "https://github.com/ArtificialAnalysis/Stirrup",
        "dataset": "https://huggingface.co/datasets/ServiceNow-AI/EnterpriseOps-Gym",
        "tasks": 1117,
        "default_repeats": 3,
        "max_steps": 100,
        "requires": ["stirrup", "docker"],
        "install": "pip install stirrup && git clone https://github.com/ServiceNow/EnterpriseOps-Gym",
        "comparability_note": "Standalone AA eval; AA evaluates 1,117 oracle tasks x 3 repeats on Stirrup (100-turn cap). Some AA tasks are private.",
    },
    "aa-briefcase-lite": {
        "name": "AA-Briefcase-Lite (Stirrup public 5th scenario)",
        "in_aa_v51": False,
        "aa_weight_pct": 0,
        "harness": "stirrup",
        "agent": "stirrup",
        "repo": "https://github.com/ArtificialAnalysis/Stirrup",
        "dataset": "https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite",
        "tasks": 4,
        "default_repeats": 1,
        "max_steps": 500,
        "requires": ["stirrup", "docker"],
        "install": "pip install stirrup huggingface_hub",
        "comparability_note": "Demonstrative public scenario (4 tasks) only; does not contribute to official AA-Briefcase v1.1 Elo (91 private tasks).",
    },
    "aa-omniscience-public": {
        "name": "AA-Omniscience Public v1.1 (300 questions via mac_bench.py)",
        "in_aa_v51": True,
        "aa_weight_pct": 15,
        "harness": "mac_bench.py",
        "agent": "single-turn",
        "repo": "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1",
        "tasks": 300,
        "default_repeats": 1,
        "max_steps": 1,
        "requires": ["python"],
        "install": "pip install -r scripts/mac-requirements.txt",
        "comparability_note": "Public 300/3,000 sample (10% of AA-Omniscience v1.1); reports Accuracy, Hallucination Rate, Non-Hallucination Rate, and Net Score.",
    },
    "ifbench": {
        "name": "IFBench (300 local / 294 AA public single-turn constraints via mac_bench.py)",
        "in_aa_v51": False,
        "aa_weight_pct": 0,
        "harness": "mac_bench.py",
        "agent": "single-turn",
        "repo": "https://github.com/allenai/IFBench",
        "dataset": "https://huggingface.co/datasets/allenai/IFBench_test",
        "tasks": 300,
        "aa_tasks": 294,
        "local_tasks": 300,
        "default_repeats": 5,
        "max_steps": 1,
        "requires": ["python"],
        "install": "pip install -r scripts/mac-requirements.txt",
        "comparability_note": "Standalone AA eval (removed from II in v4.1). AA runs 294 questions x 5 repeats in official allenai/IFBench loose mode; local mac_bench ifbench-all runs 300.",
    },
    "aa-agentperf-local": {
        "name": "Artificial Analysis AgentPerf Local (multi-turn serving speed)",
        "in_aa_v51": False,
        "aa_weight_pct": 0,
        "harness": "agentperf-local",
        "agent": "replay",
        "repo": "https://github.com/ArtificialAnalysis/aa-agentperf-local",
        "tasks": None,
        "default_repeats": 1,
        "max_steps": None,
        "requires": ["agentperf-local"],
        "install": "git clone https://github.com/ArtificialAnalysis/aa-agentperf-local && pip install -e aa-agentperf-local",
        "comparability_note": "Serving throughput, TTFT, and KV-cache replay benchmark for local OpenAI-compatible servers.",
    },
}


def normalize_v1_url(url: str) -> str:
    try:
        from provider_router import normalize_v1_url as _norm
    except ImportError:
        from benchmarks.provider_router import normalize_v1_url as _norm
    return _norm(url)


def probe_environment() -> dict[str, Any]:
    """Check locally installed binaries and Python modules without invoking network or models."""
    def _has_mod(mod: str) -> bool:
        try:
            return importlib.util.find_spec(mod) is not None
        except Exception:
            return False

    tools = {
        "python": {"available": True, "path": sys.executable},
        "docker": {"available": bool(shutil.which("docker")), "path": shutil.which("docker")},
        "uv": {"available": bool(shutil.which("uv")), "path": shutil.which("uv")},
        "harbor": {"available": bool(shutil.which("harbor")), "path": shutil.which("harbor")},
        "mini-swe-agent": {
            "available": bool(shutil.which("mini") or shutil.which("mini-swe-agent") or _has_mod("minisweagent")),
            "path": shutil.which("mini") or shutil.which("mini-swe-agent"),
            "python_module": _has_mod("minisweagent"),
            "note": "Container-managed by Harbor during `harbor run` (host install optional).",
        },
        "stirrup": {
            "available": _has_mod("stirrup"),
            "path": None,
            "python_module": _has_mod("stirrup"),
            "execution_mode": "python_sdk",
            "note": "ArtificialAnalysis/Stirrup is a Python SDK (no CLI entry point).",
        },
        "agentperf-local": {
            "available": bool(shutil.which("agentperf-local") or _has_mod("agentperf_local")),
            "path": shutil.which("agentperf-local"),
            "python_module": _has_mod("agentperf_local"),
        },
        "mac_bench": {
            "available": (REPO_ROOT / "benchmarks" / "mac_bench.py").exists(),
            "path": str(REPO_ROOT / "benchmarks" / "mac_bench.py"),
        },
    }
    readiness = {}
    for tid, spec in STANDALONE_TARGETS.items():
        missing = [req for req in spec["requires"] if not tools.get(req, {}).get("available")]
        readiness[tid] = {
            "ready": len(missing) == 0,
            "missing": missing,
            "install": spec["install"],
        }
    return {"tools": tools, "targets": readiness}


def build_target_plan(
    target_id: str,
    *,
    url: str,
    model: str,
    out_dir: str,
    repeats: int | None = None,
    concurrency: int = 4,
    judge_url: str = "",
    judge_model: str = "",
    cache_dir: str = "results/quant-cache",
    pack: str = "",
    engine: str = "local-openai",
    base_revision: str = "unknown",
    settings: str = "default",
) -> dict[str, Any]:
    """Generate an exact, reproducible command plan for a single AA-aligned target."""
    if target_id not in STANDALONE_TARGETS:
        raise ValueError(f"Unknown target {target_id!r}; expected one of {sorted(STANDALONE_TARGETS)}")
    spec = STANDALONE_TARGETS[target_id]
    reps = repeats if repeats is not None else spec["default_repeats"]
    if reps is None or reps < 1:
        raise ValueError(f"repeats must be >= 1, got {reps!r}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency!r}")
    v1_url = normalize_v1_url(url)
    target_out = str(Path(out_dir) / target_id)
    py_exe = sys.executable
    eff_pack = pack or model

    env: dict[str, str] = {
        "OPENAI_API_BASE": v1_url,
        "OPENAI_BASE_URL": v1_url,
        "OPENAI_API_KEY_SOURCE": "env:OPENLLMS_API_KEY",
    }
    commands: list[list[str]] = []
    execution_mode = "cli"
    sdk_note: str | None = None

    if target_id == "terminal-bench-4.1":
        commands.append([
            "harbor", "run",
            "--dataset", "terminal-bench/terminal-bench@4.1.0",
            "--agent", "mini-swe-agent",
            "--model", f"openai/{model}",
            "--base-url", v1_url,
            "-k", str(reps),
            "--n-concurrent", str(concurrency),
            "--agent-kwarg", 'config={"agent":{"step_limit":500}}',
            "--jobs-dir", target_out,
        ])
    elif target_id == "terminal-bench-science-0.1":
        commands.append([
            "harbor", "run",
            "--dataset", "terminal-bench-science/terminal-bench-science@v0.1",
            "--agent", "mini-swe-agent",
            "--model", f"openai/{model}",
            "--base-url", v1_url,
            "-k", str(reps),
            "--n-concurrent", str(concurrency),
            "--agent-kwarg", 'config={"agent":{"step_limit":1000}}',
            "--jobs-dir", target_out,
        ])
    elif target_id == "enterpriseops-gym":
        execution_mode = "python_sdk"
        sdk_note = (
            "ArtificialAnalysis/Stirrup is a Python SDK without a CLI entry point (`python -m stirrup` does not exist). "
            "Invoke Stirrup programmatically against EnterpriseOps-Gym oracle MCP services with max_turns=100, repeats="
            f"{reps}, base_url={v1_url}, model={model}."
        )
    elif target_id == "aa-briefcase-lite":
        execution_mode = "python_sdk"
        sdk_note = (
            "ArtificialAnalysis/Stirrup is a Python SDK without a CLI entry point (`python -m stirrup` does not exist). "
            "Load ArtificialAnalysis/AA-Briefcase-Lite (4 public tasks) via Stirrup SDK with max_turns=500, "
            f"base_url={v1_url}, model={model}."
        )
    elif target_id == "aa-omniscience-public":
        run_cmd = [
            py_exe, str(REPO_ROOT / "benchmarks" / "mac_bench.py"), "run",
            "--suite", "omniscience-all",
            "--url", v1_url,
            "--model", model,
            "--pack", eff_pack,
            "--engine", engine,
            "--base-revision", base_revision,
            "--settings", settings,
            "--repeat", str(reps),
            "--cache", cache_dir,
            "--concurrency", str(concurrency),
            "--out", target_out,
        ]
        commands.append(run_cmd)
        if judge_url and judge_model:
            if reps == 1:
                commands.append([
                    py_exe, str(REPO_ROOT / "benchmarks" / "mac_bench.py"), "judge",
                    str(Path(target_out) / "omniscience-all.json"),
                    "--url", normalize_v1_url(judge_url),
                    "--judge-model", judge_model,
                    "--judge-revision", judge_model,
                    "--cache", cache_dir,
                    "--out", str(Path(target_out) / "judged"),
                ])
            else:
                for rep_idx in range(1, reps + 1):
                    commands.append([
                        py_exe, str(REPO_ROOT / "benchmarks" / "mac_bench.py"), "judge",
                        str(Path(target_out) / f"run-{rep_idx}" / "omniscience-all.json"),
                        "--url", normalize_v1_url(judge_url),
                        "--judge-model", judge_model,
                        "--judge-revision", judge_model,
                        "--cache", cache_dir,
                        "--out", str(Path(target_out) / "judged" / f"run-{rep_idx}"),
                    ])
    elif target_id == "ifbench":
        commands.append([
            py_exe, str(REPO_ROOT / "benchmarks" / "mac_bench.py"), "run",
            "--suite", "ifbench-all",
            "--url", v1_url,
            "--model", model,
            "--pack", eff_pack,
            "--engine", engine,
            "--base-revision", base_revision,
            "--settings", settings,
            "--repeat", str(reps),
            "--cache", cache_dir,
            "--concurrency", str(concurrency),
            "--out", target_out,
        ])
    elif target_id == "aa-agentperf-local":
        commands.append([
            "agentperf-local", "run",
            "--base-url", v1_url,
            "--model", model,
            "--output-dir", target_out,
        ])

    result: dict[str, Any] = {
        "target": target_id,
        "name": spec["name"],
        "in_aa_v51": spec["in_aa_v51"],
        "aa_weight_pct": spec["aa_weight_pct"],
        "harness": spec["harness"],
        "execution_mode": execution_mode,
        "repo": spec["repo"],
        "tasks": spec["tasks"],
        "repeats": reps,
        "max_steps": spec["max_steps"],
        "out_dir": target_out,
        "env": env,
        "commands": commands,
        "shell_commands": [" ".join(shlex.quote(tok) for tok in cmd) for cmd in commands],
        "install_if_missing": spec["install"],
        "comparability_note": spec["comparability_note"],
    }
    if sdk_note:
        result["sdk_note"] = sdk_note
    return result


def build_plan(
    targets: list[str],
    *,
    url: str,
    model: str,
    out_dir: str,
    repeats: int | None = None,
    concurrency: int = 4,
    judge_url: str = "",
    judge_model: str = "",
    cache_dir: str = "results/quant-cache",
    pack: str = "",
    engine: str = "local-openai",
    base_revision: str = "unknown",
    settings: str = "default",
) -> dict[str, Any]:
    if not targets:
        raise ValueError("Provide at least one target ID or 'all-open'")
    if repeats is not None and repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats!r}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency!r}")
    expanded_raw: list[str] = []
    for t in targets:
        if t == "all-open":
            expanded_raw.extend([
                "terminal-bench-4.1",
                "terminal-bench-science-0.1",
                "aa-omniscience-public",
                "ifbench",
                "enterpriseops-gym",
                "aa-agentperf-local",
            ])
        else:
            expanded_raw.append(t)
    expanded = list(dict.fromkeys(expanded_raw))

    env_probe = probe_environment()
    plans = [
        build_target_plan(
            tid,
            url=url,
            model=model,
            out_dir=out_dir,
            repeats=repeats,
            concurrency=concurrency,
            judge_url=judge_url,
            judge_model=judge_model,
            cache_dir=cache_dir,
            pack=pack,
            engine=engine,
            base_revision=base_revision,
            settings=settings,
        )
        for tid in expanded
    ]
    public_v51_weight = sum(p["aa_weight_pct"] for p in plans if p["in_aa_v51"] and p["target"] != "aa-omniscience-public")
    partial_v51_weight = sum(p["aa_weight_pct"] for p in plans if p["target"] == "aa-omniscience-public")
    return {
        "schema": SCHEMA_PLAN,
        "url": normalize_v1_url(url),
        "model": model,
        "out_dir": out_dir,
        "aa_v51_coverage": {
            "full_public_weight_pct": public_v51_weight,
            "partial_public_weight_pct": partial_v51_weight,
            "private_or_gated_unrun_weight_pct": max(0, 100 - public_v51_weight - partial_v51_weight),
            "official_aa_v51_index_computable": False,
            "reason": "45% of AA Intelligence Index v5.1 weight (AA-Briefcase 15%, FrontierCode 15%, FrontierPhysics 10%, AutomationBench 5%) is private/held-out.",
        },
        "environment": env_probe["targets"],
        "plans": plans,
    }


def _trial_passed(tr: dict[str, Any]) -> bool:
    reward = tr.get("reward")
    if reward is None and isinstance(tr.get("verifier_result"), dict):
        rewards = tr["verifier_result"].get("rewards")
        if isinstance(rewards, dict) and rewards:
            if "reward" in rewards:
                reward = rewards.get("reward")
            else:
                vals = list(rewards.values())
                if all(isinstance(v, (bool, int, float)) for v in vals):
                    def _sub_ok(v: Any) -> bool:
                        if isinstance(v, bool):
                            return v
                        fv = float(v)
                        return math.isfinite(fv) and fv >= 1.0
                    return all(_sub_ok(v) for v in vals)
                return False
    if isinstance(reward, bool):
        return reward
    if reward is not None:
        try:
            fv = float(reward)
        except (TypeError, ValueError):
            return False
        return math.isfinite(fv) and fv >= 1.0
    return tr.get("passed") is True or tr.get("status") == "pass"


def _normalize_harbor_result(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Unrecognized Harbor result JSON in {path}: root must be object")

    # 1. Real Harbor JobResult (`stats.evals.<key>`)
    stats = data.get("stats")
    if isinstance(stats, dict) and isinstance(stats.get("evals"), dict):
        evals = stats["evals"]
        total = 0
        errors = 0
        passed: int | None = 0
        pass_rate: float | None = None
        eval_names = list(evals.keys())
        stats_total = 0
        stats_errors = 0
        weighted_pass = 0.0
        scored_trials = 0
        for ds_stats in evals.values():
            if not isinstance(ds_stats, dict):
                continue
            nt = int(ds_stats.get("n_trials") or 0)
            ne = int(ds_stats.get("n_errors") or 0)
            stats_total += nt
            stats_errors += ne
            rate_val: float | None = None
            pak = ds_stats.get("pass_at_k")
            if isinstance(pak, dict) and ("1" in pak or 1 in pak):
                raw_p = pak.get("1", pak.get(1))
                if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool):
                    rate_val = float(raw_p)
            if rate_val is None and isinstance(ds_stats.get("metrics"), list):
                for m in ds_stats["metrics"]:
                    if not isinstance(m, dict):
                        continue
                    mname = str(m.get("name") or "").strip().lower()
                    if any(bad in mname for bad in ("error", "duration", "latency", "time", "cost", "token")):
                        continue
                    for mk in ("accuracy", "pass_at_1", "reward", "mean"):
                        if isinstance(m.get(mk), (int, float)) and not isinstance(m.get(mk), bool):
                            rate_val = float(m[mk])
                            break
                    if rate_val is not None:
                        break
            if rate_val is None and isinstance(ds_stats.get("reward_stats"), dict):
                r_map = ds_stats["reward_stats"].get("reward")
                if isinstance(r_map, dict) and r_map:
                    r_sum = 0.0
                    r_tot = 0
                    r_ok = True
                    for rk, r_ids in r_map.items():
                        if not isinstance(r_ids, list):
                            r_ok = False
                            break
                        try:
                            rv = float(rk)
                        except (TypeError, ValueError):
                            r_ok = False
                            break
                        if not math.isfinite(rv) or not (0.0 <= rv <= 1.0):
                            r_ok = False
                            break
                        r_sum += rv * len(r_ids)
                        r_tot += len(r_ids)
                    if r_ok and nt > 0 and r_tot == nt:
                        rate_val = r_sum / r_tot
            if rate_val is not None and (not math.isfinite(rate_val) or not (0.0 <= rate_val <= 1.0)):
                rate_val = None
            if rate_val is not None and nt > 0:
                weighted_pass += rate_val * nt
                scored_trials += nt

        trial_results = data.get("trial_results")
        if isinstance(trial_results, list) and trial_results:
            for tr in trial_results:
                if isinstance(tr, dict):
                    total += 1
                    if tr.get("exception_info"):
                        errors += 1
                    elif _trial_passed(tr):
                        passed += 1
            reconciled = (stats_total == 0 or stats_total == total) and (stats_errors == 0 or stats_errors == errors)
            if stats_errors > errors:
                errors = stats_errors
            pass_rate = round(100.0 * passed / total, 2) if (total > 0 and errors == 0 and reconciled) else None
        else:
            total = stats_total
            errors = stats_errors
            if total > 0 and scored_trials == total and errors == 0:
                pass_rate = round(100.0 * weighted_pass / total, 2)
                passed = int(round(weighted_pass)) if abs(weighted_pass - round(weighted_pass)) <= 1e-6 else None
            else:
                passed = None
                pass_rate = None
        return {
            "source_format": "harbor_job",
            "path": str(path),
            "benchmark": data.get("dataset") or (eval_names[0] if len(eval_names) == 1 else path.parent.name),
            "model": str(data.get("model") or ""),
            "n_trials": total,
            "n_errors": errors,
            "passed": passed,
            "pass_at_1_pct": pass_rate,
        }

    # 2. Single Harbor TrialResult (`verifier_result` or `exception_info`)
    if isinstance(data.get("verifier_result"), dict) or "exception_info" in data:
        ok = _trial_passed(data)
        has_err = bool(data.get("exception_info"))
        return {
            "source_format": "harbor_trial",
            "path": str(path),
            "benchmark": data.get("source") or data.get("dataset") or path.parent.name,
            "model": str(data.get("model") or ""),
            "n_trials": 1,
            "n_errors": 1 if has_err else 0,
            "passed": 1 if (ok and not has_err) else 0,
            "pass_at_1_pct": None if has_err else (100.0 if ok else 0.0),
        }

    # 3. Legacy flat list format (`trials` or `results`)
    trials = data.get("trials") or data.get("results")
    if isinstance(trials, list):
        passed = 0
        total = 0
        errors = 0
        for tr in trials:
            if not isinstance(tr, dict):
                continue
            total += 1
            if tr.get("exception_info") or tr.get("status") == "error":
                errors += 1
            elif _trial_passed(tr):
                passed += 1
        score = round(100.0 * passed / total, 2) if (total > 0 and errors == 0) else None
        return {
            "source_format": "harbor",
            "path": str(path),
            "benchmark": data.get("dataset") or path.parent.name,
            "model": str(data.get("model") or ""),
            "n_trials": total,
            "n_errors": errors,
            "passed": passed if errors == 0 else None,
            "pass_at_1_pct": score,
        }

    raise ValueError(f"Unrecognized Harbor result JSON schema in {path}")


def _normalize_mac_bench_result(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    panel = data.get("panel") or path.stem
    raw_rows = data.get("rows")
    rows = raw_rows if isinstance(raw_rows, list) else []
    bad_meta = (
        (isinstance(data.get("config"), dict) and data["config"].get("smoke") is True)
        or (isinstance(data.get("summary"), dict) and data["summary"].get("state") == "invalid")
        or (raw_rows is not None and not isinstance(raw_rows, list))
    )
    n = len(rows)
    errors = sum(1 for r in rows if r.get("status") == "error")
    invalid = sum(1 for r in rows if r.get("status") == "invalid")
    pending = sum(1 for r in rows if r.get("status") == "pending")
    review = sum(1 for r in rows if r.get("status") == "review")
    timeouts = sum(1 for r in rows if r.get("status") == "timeout")
    if panel.startswith("omniscience"):
        has_judge = isinstance(data.get("judge"), dict) and bool(data["judge"])
        correct = sum(1 for r in rows if r.get("status") in ("pass", "correct"))
        wrong = sum(1 for r in rows if r.get("status") == "wrong")
        unjudged = review
        budget_misses = sum(1 for r in rows if r.get("status") in ("cut", "timeout", "turn_limit", "case_timeout"))
        empty = sum(1 for r in rows if r.get("status") == "empty")
        can_score_acc = (
            (not bad_meta)
            and has_judge
            and unjudged == 0
            and errors == 0
            and invalid == 0
            and pending == 0
            and timeouts == 0
            and n > 0
        )
        all_judged_labels = can_score_acc and all(
            r.get("status") in ("pass", "correct", "wrong", "partial", "abstain") for r in rows
        )
        non_correct = n - correct
        halluc = (
            round(100.0 * wrong / non_correct, 2)
            if (all_judged_labels and non_correct > 0)
            else (0.0 if all_judged_labels else None)
        )
        return {
            "source_format": "mac_bench",
            "path": str(path),
            "benchmark": panel,
            "model": str(data.get("model") or ""),
            "pack": str(data.get("pack") or ""),
            "judged": has_judge,
            "n_tasks": n,
            "passed": correct if can_score_acc else None,
            "unjudged": unjudged,
            "errors": errors,
            "invalid": invalid,
            "timeouts": timeouts,
            "budget_misses": budget_misses,
            "empty": empty,
            "accuracy_pct": round(100.0 * correct / n, 2) if can_score_acc else None,
            "hallucination_pct": halluc,
            "non_hallucination_pct": round(100.0 - halluc, 2) if halluc is not None else None,
            "net_score_pct": round(100.0 * (correct - wrong) / n, 2) if all_judged_labels else None,
            "comparable_to_aa_v51": False,
            "note": "Public 300-question sample (10% of AA-Omniscience v1.1).",
        }
    passed = sum(1 for r in rows if r.get("status") == "pass")
    scorable = (
        (not bad_meta)
        and panel not in ("svg", "svg-load")
        and n > 0
        and errors == 0
        and invalid == 0
        and review == 0
        and pending == 0
        and timeouts == 0
    )
    return {
        "source_format": "mac_bench",
        "path": str(path),
        "benchmark": panel,
        "model": str(data.get("model") or ""),
        "pack": str(data.get("pack") or ""),
        "n_tasks": n,
        "passed": passed,
        "errors": errors,
        "invalid": invalid,
        "timeouts": timeouts,
        "pass_at_1_pct": round(100.0 * passed / n, 2) if scorable else None,
    }


def normalize_results(paths: list[Path]) -> dict[str, Any]:
    """Normalize Harbor and mac_bench JSON outputs into a single transparent summary."""
    entries: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp in seen_paths:
            raise ValueError(f"Duplicate input path: {p}")
        seen_paths.add(rp)
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {p}")
        schema_str = str(data.get("schema") or data.get("version") or "")
        if schema_str == SCHEMA_SUMMARY:
            raise ValueError(f"Refusing to re-normalize summary artifact: {p}")
        if schema_str.startswith("openllms-mac/"):
            entries.append(_normalize_mac_bench_result(p))
        else:
            entries.append(_normalize_harbor_result(p))
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for e in entries:
        key = (str(e["benchmark"]), str(e.get("model") or ""), str(e.get("pack") or ""))
        grouped.setdefault(key, []).append(e)
    pooled: dict[str, dict[str, Any]] = {}
    for (bname, mdl, pk), items in grouped.items():
        tot_n = sum(int(x.get("n_tasks", x.get("n_trials", 0)) or 0) for x in items)
        tot_pass = sum(int(x["passed"]) for x in items) if all(x.get("passed") is not None for x in items) else None
        tot_err = sum(
            int(x.get("errors", x.get("n_errors", 0)) or 0)
            + int(x.get("invalid", 0) or 0)
            + int(x.get("timeouts", 0) or 0)
            for x in items
        )
        rates = [
            float(x["pass_at_1_pct"]) if x.get("pass_at_1_pct") is not None else float(x["accuracy_pct"])
            for x in items
            if x.get("pass_at_1_pct") is not None or x.get("accuracy_pct") is not None
        ]
        pooled_pct: float | None = None
        if tot_n > 0 and tot_err == 0 and len(rates) == len(items):
            if tot_pass is not None:
                pooled_pct = round(100.0 * tot_pass / tot_n, 2)
            else:
                pooled_pct = round(
                    sum(r * int(x.get("n_tasks", x.get("n_trials", 0)) or 0) for r, x in zip(rates, items)) / tot_n,
                    2,
                )
        pool_key = bname if not (mdl or pk) else f"{bname}::{mdl or 'unknown'}::{pk or 'default'}"
        if pool_key in pooled:
            pool_key = f"{pool_key}#{len(pooled)}"
        rec: dict[str, Any] = {
            "benchmark": bname,
            "model": mdl or None,
            "pack": pk or None,
            "n_runs": len(items),
            "total_items": tot_n,
            "total_passed": tot_pass,
            "total_errors": tot_err,
            "pooled_pct": pooled_pct,
            "mean_run_pct": round(sum(rates) / len(rates), 2) if (rates and tot_err == 0 and len(rates) == len(items)) else None,
        }
        if bname.startswith("omniscience"):
            net_vals = [float(x["net_score_pct"]) for x in items if x.get("net_score_pct") is not None]
            hal_vals = [float(x["hallucination_pct"]) for x in items if x.get("hallucination_pct") is not None]
            if tot_err == 0 and len(net_vals) == len(items):
                rec["net_score_pct"] = round(sum(net_vals) / len(net_vals), 2)
            if tot_err == 0 and len(hal_vals) == len(items):
                rec["hallucination_pct"] = round(sum(hal_vals) / len(hal_vals), 2)
                rec["non_hallucination_pct"] = round(100.0 - rec["hallucination_pct"], 2)
        pooled[pool_key] = rec
    return {
        "schema": SCHEMA_SUMMARY,
        "official_aa_v51_index": None,
        "official_aa_v51_index_note": "Not computed: AA Intelligence Index v5.1 includes 45% private/held-out benchmark weight.",
        "results": entries,
        "pooled_by_benchmark": pooled,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Artificial Analysis open-harness planner & normalizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mat = sub.add_parser("matrix", help="Print the Artificial Analysis Intelligence Index v5.1 public/private coverage matrix")
    p_mat.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON instead of Markdown table")

    p_chk = sub.add_parser("check", help="Check local availability of Harbor, mini-swe-agent, Stirrup, Docker, and aa-agentperf-local")
    p_chk.add_argument("--json", action="store_true", dest="as_json")

    p_plan = sub.add_parser("plan", help="Emit reproducible AA-aligned harness commands without running inference")
    p_plan.add_argument("--target", default="all-open", help="Comma-separated target IDs or 'all-open'")
    p_plan.add_argument("--url", default="http://127.0.0.1:8000/v1")
    p_plan.add_argument("--model", required=True)
    p_plan.add_argument("--out-dir", default="results/aa-harness")
    p_plan.add_argument("--repeats", type=int, default=None)
    p_plan.add_argument("--concurrency", type=int, default=4)
    p_plan.add_argument("--judge-url", default="")
    p_plan.add_argument("--judge-model", default="")
    p_plan.add_argument("--pack", default="")
    p_plan.add_argument("--engine", default="local-openai")
    p_plan.add_argument("--base-revision", default="unknown")
    p_plan.add_argument("--settings", default="default")
    p_plan.add_argument("--cache", default="results/quant-cache")
    p_plan.add_argument("--out", default="", help="Optional JSON output path")

    p_norm = sub.add_parser("normalize", help="Normalize Harbor and mac_bench result JSON files into an openllms-aa-summary/1 report")
    p_norm.add_argument("inputs", nargs="+", help="One or more Harbor or mac_bench result JSON files")
    p_norm.add_argument("--out", default="", help="Optional JSON output path")

    args = ap.parse_args(argv)

    if args.cmd == "matrix":
        if args.as_json:
            print(json.dumps({"intelligence_index_v51": AA_V51_MATRIX, "targets": STANDALONE_TARGETS}, indent=2))
            return 0
        print("| Category | Evaluation | AA v5.1 Weight | Availability | Harness | Tasks x Repeats | Max Steps |")
        print("|---|---|---:|---|---|---|---|")
        for row in AA_V51_MATRIX:
            steps = str(row["max_steps"]) if row["max_steps"] is not None else "n/a"
            print(
                f"| {row['category']} | {row['id']} | {row['weight_pct']}% | {row['availability']} | "
                f"{row['harness']} | {row['tasks']} x {row['repeats']} | {steps} |"
            )
        pub_w = sum(r["weight_pct"] for r in AA_V51_MATRIX if r["availability"] == "public")
        part_w = sum(r["weight_pct"] for r in AA_V51_MATRIX if r["availability"] == "partial_public")
        gated_w = sum(r["weight_pct"] for r in AA_V51_MATRIX if r["availability"] in ("gated_public", "public_with_private_judge"))
        priv_w = sum(r["weight_pct"] for r in AA_V51_MATRIX if r["availability"] == "private")
        print(
            f"\nSummary: {pub_w}% full public, {part_w}% partial public (300/3000 sample), "
            f"{gated_w}% gated/private-judge, {priv_w}% private -> official AA Intelligence Index v5.1 cannot be reproduced locally."
        )
        return 0

    if args.cmd == "check":
        res = probe_environment()
        if args.as_json:
            print(json.dumps(res, indent=2))
            return 0
        print("=== Artificial Analysis Open-Harness Environment Check ===")
        for name, info in res["tools"].items():
            mark = "OK" if info["available"] else "MISSING"
            print(f"  [{mark:7s}] {name:20s} {info.get('path') or ''}")
        print("\n=== Target Readiness ===")
        for tid, info in res["targets"].items():
            if info["ready"]:
                print(f"  [READY  ] {tid}")
            else:
                print(f"  [NEEDS  ] {tid:28s} missing={','.join(info['missing'])}  install: {info['install']}")
        return 0

    if args.cmd == "plan":
        targets = [t.strip() for t in args.target.split(",") if t.strip()]
        plan = build_plan(
            targets,
            url=args.url,
            model=args.model,
            out_dir=args.out_dir,
            repeats=args.repeats,
            concurrency=args.concurrency,
            judge_url=args.judge_url,
            judge_model=args.judge_model,
            cache_dir=args.cache,
            pack=args.pack,
            engine=args.engine,
            base_revision=args.base_revision,
            settings=args.settings,
        )
        rendered = json.dumps(plan, indent=2) + "\n"
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
            print(f"Wrote plan: {out_p}")
        else:
            print(rendered, end="")
        return 0

    if args.cmd == "normalize":
        summary = normalize_results([Path(x) for x in args.inputs])
        rendered = json.dumps(summary, indent=2) + "\n"
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
            print(f"Wrote summary: {out_p}")
        else:
            print(rendered, end="")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
