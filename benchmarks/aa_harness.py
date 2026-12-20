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
        "max_steps": None,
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
        "availability": "gated_public",
        "tasks": 100,
        "repeats": 5,
        "max_steps": 100,
        "harness": "ArtificialAnalysis/Stirrup",
        "dataset": "Surge AI GDP.pdf v1.1 (https://surgehq.ai/benchmarks/gdp-pdf)",
        "scoring": "Agentic rubric judge (5x GPT-6 Luna medium majority), all-pass",
        "local_target": None,
        "comparable_to_aa_v51": False,
        "note": "Requires external Surge dataset access and proprietary agentic judge panel for AA parity.",
    },
    {
        "id": "frontiercode-aa-2.0",
        "category": "Coding",
        "category_weight_pct": 25,
        "weight_pct": 15,
        "availability": "private",
        "tasks": 132,
        "repeats": 3,
        "max_steps": None,
        "harness": "private",
        "dataset": "private",
        "scoring": "Repository test suites + rubric judge with blocking checks",
        "local_target": None,
        "comparable_to_aa_v51": False,
        "note": "Private dataset and rubric checks.",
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
        "max_steps": None,
        "harness": "private",
        "dataset": "private",
        "scoring": "Mean rubric quality from 3x GPT-6 Luna (xhigh) reviewers, verifier-gated",
        "local_target": None,
        "comparable_to_aa_v51": False,
        "note": "Private dataset and proprietary judge panel.",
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
        "tasks": 16,
        "default_repeats": 1,
        "max_steps": 500,
        "requires": ["stirrup", "docker"],
        "install": "pip install stirrup huggingface_hub",
        "comparability_note": "Demonstrative public scenario only; does not contribute to official AA-Briefcase v1.1 Elo (91 private tasks).",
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
        "name": "IFBench (300 public single-turn constraints via mac_bench.py)",
        "in_aa_v51": False,
        "aa_weight_pct": 0,
        "harness": "mac_bench.py",
        "agent": "single-turn",
        "repo": "https://github.com/allenai/IFBench",
        "dataset": "https://huggingface.co/datasets/allenai/IFBench_test",
        "tasks": 300,
        "default_repeats": 5,
        "max_steps": 1,
        "requires": ["python"],
        "install": "pip install -r scripts/mac-requirements.txt",
        "comparability_note": "Standalone AA eval (removed from II in v4.1). AA runs 294/300 prompts x 5 repeats in official allenai/IFBench loose mode.",
    },
    "aa-agentperf-local": {
        "name": "Artificial Analysis AgentPerf Local (multi-turn serving speed)",
        "in_aa_v51": False,
        "aa_weight_pct": 0,
        "harness": "aa-agentperf-local",
        "agent": "replay",
        "repo": "https://github.com/ArtificialAnalysis/aa-agentperf-local",
        "tasks": None,
        "default_repeats": 1,
        "max_steps": None,
        "requires": ["aa-agentperf-local"],
        "install": "git clone https://github.com/ArtificialAnalysis/aa-agentperf-local && pip install -e aa-agentperf-local",
        "comparability_note": "Serving throughput, TTFT, and KV-cache replay benchmark for local OpenAI-compatible servers.",
    },
}


def normalize_v1_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not u.endswith("/v1"):
        u = u + "/v1"
    return u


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
        },
        "stirrup": {
            "available": bool(shutil.which("stirrup") or _has_mod("stirrup")),
            "path": shutil.which("stirrup"),
            "python_module": _has_mod("stirrup"),
        },
        "aa-agentperf-local": {
            "available": bool(shutil.which("aa-agentperf-local") or shutil.which("aa-agentperf") or _has_mod("aa_agentperf")),
            "path": shutil.which("aa-agentperf-local") or shutil.which("aa-agentperf"),
            "python_module": _has_mod("aa_agentperf"),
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
) -> dict[str, Any]:
    """Generate an exact, reproducible command plan for a single AA-aligned target."""
    if target_id not in STANDALONE_TARGETS:
        raise ValueError(f"Unknown target {target_id!r}; expected one of {sorted(STANDALONE_TARGETS)}")
    spec = STANDALONE_TARGETS[target_id]
    reps = repeats if repeats is not None else spec["default_repeats"]
    v1_url = normalize_v1_url(url)
    target_out = str(Path(out_dir) / target_id)
    py_exe = sys.executable

    env: dict[str, str] = {
        "OPENAI_API_BASE": v1_url,
        "OPENAI_BASE_URL": v1_url,
        "OPENAI_API_KEY": "${OPENLLMS_API_KEY:-local}",
    }
    commands: list[list[str]] = []

    if target_id == "terminal-bench-4.1":
        commands.append([
            "harbor", "run",
            "--dataset", "terminal-bench@4.1",
            "--agent", "mini-swe-agent",
            "--model", f"openai/{model}",
            "--n-attempts", str(reps),
            "--n-concurrent", str(concurrency),
            "--agent-kwarg", "step_limit=500",
            "--jobs-dir", target_out,
        ])
    elif target_id == "terminal-bench-science-0.1":
        commands.append([
            "harbor", "run",
            "--dataset", "terminal-bench-science@0.1",
            "--agent", "mini-swe-agent",
            "--model", f"openai/{model}",
            "--n-attempts", str(reps),
            "--n-concurrent", str(concurrency),
            "--agent-kwarg", "step_limit=1000",
            "--jobs-dir", target_out,
        ])
    elif target_id == "enterpriseops-gym":
        commands.append([
            py_exe, "-m", "stirrup",
            "--benchmark", "enterpriseops-gym",
            "--mode", "oracle",
            "--base-url", v1_url,
            "--model", model,
            "--max-turns", "100",
            "--repeats", str(reps),
            "--concurrency", str(concurrency),
            "--out", target_out,
        ])
    elif target_id == "aa-briefcase-lite":
        commands.append([
            py_exe, "-m", "stirrup",
            "--dataset", "ArtificialAnalysis/AA-Briefcase-Lite",
            "--base-url", v1_url,
            "--model", model,
            "--max-turns", "500",
            "--out", target_out,
        ])
    elif target_id == "aa-omniscience-public":
        run_cmd = [
            py_exe, str(REPO_ROOT / "benchmarks" / "mac_bench.py"), "run",
            "--suite", "omniscience-all",
            "--url", v1_url,
            "--model", model,
            "--pack", model,
            "--cache", cache_dir,
            "--concurrency", str(concurrency),
            "--out", target_out,
        ]
        commands.append(run_cmd)
        if judge_url and judge_model:
            commands.append([
                py_exe, str(REPO_ROOT / "benchmarks" / "mac_bench.py"), "judge",
                "--url", normalize_v1_url(judge_url),
                "--judge-model", judge_model,
                "--judge-revision", judge_model,
                "--cache", cache_dir,
                "--run", str(Path(target_out) / "omniscience-all.json"),
                "--out", str(Path(target_out) / "judged"),
            ])
    elif target_id == "ifbench":
        for rep in range(1, reps + 1):
            rep_out = str(Path(target_out) / f"rep{rep}")
            commands.append([
                py_exe, str(REPO_ROOT / "benchmarks" / "mac_bench.py"), "run",
                "--suite", "ifbench-all",
                "--url", v1_url,
                "--model", model,
                "--pack", model,
                "--cache", cache_dir,
                "--concurrency", str(concurrency),
                "--out", rep_out,
            ])
    elif target_id == "aa-agentperf-local":
        commands.append([
            "aa-agentperf-local",
            "--base-url", v1_url,
            "--model", model,
            "--concurrency", str(concurrency),
            "--output-dir", target_out,
        ])

    return {
        "target": target_id,
        "name": spec["name"],
        "in_aa_v51": spec["in_aa_v51"],
        "aa_weight_pct": spec["aa_weight_pct"],
        "harness": spec["harness"],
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
) -> dict[str, Any]:
    if "all-open" in targets:
        expanded = [
            "terminal-bench-4.1",
            "terminal-bench-science-0.1",
            "aa-omniscience-public",
            "ifbench",
            "enterpriseops-gym",
            "aa-agentperf-local",
        ]
    else:
        expanded = targets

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


def _normalize_harbor_result(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    trials = data.get("trials") or data.get("results") or []
    passed = 0
    total = 0
    for tr in trials:
        if not isinstance(tr, dict):
            continue
        total += 1
        reward = tr.get("reward")
        if reward is None and isinstance(tr.get("verifier_result"), dict):
            rewards = tr["verifier_result"].get("rewards") or {}
            reward = rewards.get("reward")
        if reward is not None and float(reward) >= 1.0:
            passed += 1
        elif tr.get("passed") is True or tr.get("status") == "pass":
            passed += 1
    score = round(100.0 * passed / total, 2) if total > 0 else None
    return {
        "source_format": "harbor",
        "path": str(path),
        "benchmark": data.get("dataset") or path.parent.name,
        "n_trials": total,
        "passed": passed,
        "pass_at_1_pct": score,
    }


def _normalize_mac_bench_result(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    panel = data.get("panel") or path.stem
    rows = data.get("rows") or []
    n = len(rows)
    if panel.startswith("omniscience"):
        correct = sum(1 for r in rows if r.get("status") in ("pass", "correct"))
        wrong = sum(1 for r in rows if r.get("status") == "wrong")
        partial = sum(1 for r in rows if r.get("status") == "partial")
        abstain = sum(1 for r in rows if r.get("status") == "abstain")
        unjudged = n - (correct + wrong + partial + abstain)
        non_correct = wrong + partial + abstain
        halluc = round(100.0 * wrong / non_correct, 2) if (unjudged == 0 and non_correct > 0) else (0.0 if unjudged == 0 and n > 0 else None)
        return {
            "source_format": "mac_bench",
            "path": str(path),
            "benchmark": "aa-omniscience-public",
            "n_tasks": n,
            "unjudged": unjudged,
            "accuracy_pct": round(100.0 * correct / n, 2) if (unjudged == 0 and n > 0) else None,
            "hallucination_pct": halluc,
            "non_hallucination_pct": round(100.0 - halluc, 2) if halluc is not None else None,
            "net_score_pct": round(100.0 * (correct - wrong) / n, 2) if (unjudged == 0 and n > 0) else None,
            "comparable_to_aa_v51": False,
            "note": "Public 300-question sample (10% of AA-Omniscience v1.1).",
        }
    passed = sum(1 for r in rows if r.get("status") == "pass")
    return {
        "source_format": "mac_bench",
        "path": str(path),
        "benchmark": panel,
        "n_tasks": n,
        "passed": passed,
        "pass_at_1_pct": round(100.0 * passed / n, 2) if n > 0 else None,
    }


def normalize_results(paths: list[Path]) -> dict[str, Any]:
    """Normalize Harbor and mac_bench JSON outputs into a single transparent summary."""
    entries: list[dict[str, Any]] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        schema_str = str(data.get("schema") or data.get("version") or "")
        if schema_str.startswith("openllms-mac/"):
            entries.append(_normalize_mac_bench_result(p))
        else:
            entries.append(_normalize_harbor_result(p))
    return {
        "schema": SCHEMA_SUMMARY,
        "official_aa_v51_index": None,
        "official_aa_v51_index_note": "Not computed: AA Intelligence Index v5.1 includes 45% private/held-out benchmark weight.",
        "results": entries,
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
        gated_w = sum(r["weight_pct"] for r in AA_V51_MATRIX if r["availability"] == "gated_public")
        priv_w = sum(r["weight_pct"] for r in AA_V51_MATRIX if r["availability"] == "private")
        print(
            f"\nSummary: {pub_w}% full public, {part_w}% partial public (300/3000 sample), "
            f"{gated_w}% gated public, {priv_w}% private -> official AA Intelligence Index v5.1 cannot be reproduced locally."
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
