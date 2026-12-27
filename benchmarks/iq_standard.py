#!/usr/bin/env python3
"""OpenLLMs Intelligence Index v1 & v2 — Portable Multi-Machine IQ Standard Runner.

Powered by UK AISI `inspect_ai` + `inspect_evals` (peer-reviewed community graders,
zero Docker required by default (sandbox=local, optional --sandbox docker), zero LLM judge required, $0 deterministic scoring, runs identically
on macOS arm64 Mac Studio M5 Ultra and Linux aarch64 DGX Spark against any OpenAI /v1 server).

Tiers:
  --tier 0     (Kernel Sanity, 228 items):
               HumanEval-164 Rush + BFCL-64 stratified tool-calling & DSML-leak smoke.

  --tier fast  (Fast Wave Iteration Gate, 443 items, 4 pillars):
               1. HumanEval-164 Rush (164, sandbox=local)  — Coding + Rush wall-clock
               2. BFCL v3 Smoke (64 stratified)            — Tool calling + DSML leak guard
               3. BBEH Extra Hard (115 = 5x23 tasks)       — Hard reasoning
               4. LiveBench (100 stratified, 5 domains)    — Multi-domain evaluation

  --tier 1     (OpenLLMs IQ v1, 1,108 exact items, 7 pillars):
               HumanEval-164, APPS-Competition (30), AIME 2025+2026 (60),
               GPQA Diamond (198), MMLU-Pro (200), BFCL v3 (256), IFEval (200).

  --tier 2     (OpenLLMs Frontier IQ v2 — VulcanBench Replacement, 1,638 items, 10 pillars):
               All 7 Tier-1 pillars (1,108 items) PLUS:
               8.  BBEH Extra Hard (230 = 10x23 tasks)     — BIG-Bench Extra Hard ceiling
               9.  LiveBench (150 stratified, 5 domains)   — Rolling evaluation
               10. MuSR Deductive (150 = 3x50 domains)     — Long-narrative multi-step reasoning

Setup once per machine (Python 3.12+):
  ./scripts/setup.sh

Dry-run (verify all tasks, datasets, and scorers without calling any model):
  .venv/bin/python benchmarks/iq_standard.py --model dry --machine test --label dry --tier fast --dry-run
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure inspect_ai local sandbox finds `python` from the active venv first (do NOT resolve symlinks to /usr/bin!).
_VENV_BIN = str(Path(os.path.abspath(sys.executable)).parent)
os.environ["PATH"] = _VENV_BIN + os.pathsep + os.environ.get("PATH", "")

_MACOS_FORK_SITE = str(Path(__file__).resolve().parent / "_macos_fork_site")
_WIN_COMPAT_SITE = str(Path(__file__).resolve().parent / "_win_compat")


def _patch_windows_livebench_amps() -> None:
    """Replace LiveBench AMPS_Hard's unpicklable nested timeout worker on Windows."""
    if os.name != "nt":
        return
    if Path(_WIN_COMPAT_SITE).is_dir() and _WIN_COMPAT_SITE not in sys.path:
        sys.path.insert(0, _WIN_COMPAT_SITE)
    try:
        import _openllms_win_amps
        import livebench.process_results.math.AMPS_Hard.utils as _amps_utils

        _amps_utils.run_with_timeout = _openllms_win_amps.run_with_timeout
    except ImportError:
        pass


def _configure_windows_livebench_compat() -> None:
    """Enable narrow opt-in SIGALRM compatibility shim for LiveBench on Windows."""
    if os.name != "nt":
        return
    import signal

    os.environ["OPENLLMS_WIN_SIGALRM_SHIM"] = "1"
    if Path(_WIN_COMPAT_SITE).is_dir():
        if _WIN_COMPAT_SITE not in sys.path:
            sys.path.insert(0, _WIN_COMPAT_SITE)
        cur = os.environ.get("PYTHONPATH", "")
        parts = [p for p in cur.split(os.pathsep) if p] if cur else []
        if _WIN_COMPAT_SITE not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([_WIN_COMPAT_SITE, *parts])
    if not hasattr(signal, "SIGALRM"):
        fake_sigalrm = 14
        orig_signal = signal.signal

        def _win_signal(signalnum, handler):  # type: ignore[no-untyped-def]
            if signalnum == fake_sigalrm:
                return None
            return orig_signal(signalnum, handler)

        signal.SIGALRM = fake_sigalrm  # type: ignore[attr-defined]
        signal.alarm = lambda _seconds=0: 0  # type: ignore[attr-defined]
        signal.signal = _win_signal  # type: ignore[assignment]
    _patch_windows_livebench_amps()


def _configure_macos_fork() -> None:
    """Force multiprocessing 'fork' on macOS for LiveBench AMPS_Hard & child workers.

    macOS Python defaults to 'spawn', which crashes inside LiveBench's nested
    `run_with_timeout.<locals>.wrapper` closure and silently grades 100%-correct
    AMPS_Hard math answers as 0/N. Also prepends a tiny sitecustomize directory to
    PYTHONPATH so any inspect_ai / subprocess Python workers inherit 'fork'.
    """
    if sys.platform != "darwin":
        return
    os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    try:
        if multiprocessing.get_start_method(allow_none=True) != "fork":
            multiprocessing.set_start_method("fork", force=True)
    except RuntimeError:
        pass
    if Path(_MACOS_FORK_SITE).is_dir():
        cur = os.environ.get("PYTHONPATH", "")
        parts = [p for p in cur.split(os.pathsep) if p] if cur else []
        if _MACOS_FORK_SITE not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([_MACOS_FORK_SITE, *parts])


_configure_macos_fork()

SCHEMA_VERSION_V1 = "openllms-iq-standard/1.0"
SCHEMA_VERSION_V2 = "openllms-iq-standard/2.0"
FIXED_SEED = 20261202

MUSR_DOMAINS = (
    "murder_mysteries",
    "object_placements",
    "team_allocation",
)

BFCL_CATEGORIES = [
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "irrelevance",
]

DSML_LEAK_RE = re.compile(
    r"(?:<\s*[｜|]\s*DSML\s*[｜|]|<function_calls>|<tool_call>|</tool_call>|<invoke\s+name=)",
    re.IGNORECASE,
)


def _ensure_nltk() -> None:
    try:
        import nltk

        for pkg, path in (("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab")):
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(pkg, quiet=True)
        # Seed inspect_evals' livebench nltk_data cache from ~/nltk_data so NLTK 3.9+ pathsec
        # never fails with PermissionError on group-writable ~/.cache directories on Linux.
        home_tok = Path.home() / "nltk_data" / "tokenizers"
        lb_tok = Path.home() / ".cache" / "inspect_evals" / "livebench" / "nltk_data" / "tokenizers"
        for sub in ("punkt", "punkt_tab"):
            src = home_tok / sub
            dst = lb_tok / sub
            if src.exists() and not dst.exists():
                lb_tok.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)
    except Exception:
        pass


def _stratified_sample(samples: list[Any], key_fn, target_n: int, seed: int) -> list[Any]:
    """Deterministic proportional stratified subset with fixed seed."""
    if len(samples) <= target_n:
        return list(samples)
    groups: dict[str, list[Any]] = defaultdict(list)
    for s in samples:
        groups[str(key_fn(s))].append(s)
    rng = random.Random(seed)
    keys = sorted(groups.keys())
    for k in keys:
        groups[k].sort(key=lambda x: str(getattr(x, "id", "")))
        rng.shuffle(groups[k])

    # Round-robin pick so every group gets fair coverage, deterministic order.
    picked: list[Any] = []
    idx = {k: 0 for k in keys}
    while len(picked) < target_n:
        progressed = False
        for k in keys:
            if len(picked) >= target_n:
                break
            if idx[k] < len(groups[k]):
                picked.append(groups[k][idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    return picked


def _fixed_subset(samples: list[Any], target_n: int, seed: int) -> list[Any]:
    if len(samples) <= target_n:
        return list(samples)
    ordered = sorted(samples, key=lambda x: str(getattr(x, "id", "")))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered[:target_n]


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            t = getattr(item, "type", None) or (item.get("type") if isinstance(item, dict) else None)
            if t == "text":
                txt = getattr(item, "text", None) if not isinstance(item, dict) else item.get("text")
                if txt:
                    parts.append(str(txt))
        return "\n".join(parts)
    return ""


def _sample_score_fraction(sample: Any) -> float | None:
    """Return numeric score in [0.0, 1.0] if scored, or None when unscored/errored/aborted."""
    if getattr(sample, "error", None):
        return None
    out = getattr(sample, "output", None)
    choices = getattr(out, "choices", None) if out is not None else None
    sr = getattr(choices[0], "stop_reason", None) if choices else None
    if sr == "abort":
        return None
    scores = getattr(sample, "scores", None) or {}
    if not scores:
        return None
    first = next(iter(scores.values()))
    val = getattr(first, "value", None)
    if isinstance(val, dict):
        for key in ("prompt_level_strict", "prompt_strict_acc", "final_acc", "inst_level_strict"):
            if key in val:
                val = val[key]
                break
        else:
            return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)) and math.isfinite(val):
        return max(0.0, min(1.0, float(val)))
    if val == "C":
        return 1.0
    if val in ("I", "N"):
        return 0.0
    if val == "P":
        return 0.5
    return None


def _sample_is_correct(sample: Any) -> bool:
    frac = _sample_score_fraction(sample)
    return frac is not None and frac >= 1.0


def _merge_intervals_seconds(intervals: list[tuple[float, float]]) -> float:
    """Return total duration (s) of the disjoint union of valid (start, end) epoch intervals."""
    valid = [
        (float(a), float(b))
        for a, b in intervals
        if math.isfinite(a) and math.isfinite(b) and b > a
    ]
    if not valid:
        return 0.0
    valid.sort(key=lambda pair: pair[0])
    merged = 0.0
    cur_a, cur_b = valid[0]
    for a, b in valid[1:]:
        if a <= cur_b:
            if b > cur_b:
                cur_b = b
        else:
            merged += cur_b - cur_a
            cur_a, cur_b = a, b
    merged += cur_b - cur_a
    return merged


def _to_epoch_s(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.timestamp()
    if isinstance(val, str):
        try:
            return datetime.fromisoformat(val).timestamp()
        except ValueError:
            return None
    return None


def _inspect_log_telemetry(log: Any, expected_model: str = "") -> dict[str, Any]:
    """Scan all samples in an inspect EvalLog for tokens, leaks, empties, refusals, fallbacks, active wall & forensics."""
    try:
        from provider_router import models_match_requested
    except ImportError:
        from benchmarks.provider_router import models_match_requested
    prompt_tok = 0
    comp_tok = 0
    reasoning_tok = 0
    total_tok = 0
    dsml_leaks = 0
    dsml_leak_samples = 0
    empty_replies = 0
    truncations = 0
    token_limit_kills = 0
    aborted_unknown = 0
    refusals = 0
    fallbacks = 0
    fallback_models: set[str] = set()
    served_models: set[str] = set()
    sample_errors = 0
    n_samples = 0
    n_scored = 0
    non_cut_n = 0
    non_cut_ok = 0.0
    cut_n = 0
    cut_ok = 0.0
    cat_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    sample_intervals: list[tuple[float, float]] = []

    has_model_usage = bool(log.stats and getattr(log.stats, "model_usage", None))
    if has_model_usage:
        for usage in log.stats.model_usage.values():
            u_in = (
                int(getattr(usage, "input_tokens", 0) or 0)
                + int(getattr(usage, "input_tokens_cache_read", 0) or 0)
                + int(getattr(usage, "input_tokens_cache_write", 0) or 0)
            )
            u_out = int(getattr(usage, "output_tokens", 0) or 0)
            u_reas = int(getattr(usage, "reasoning_tokens", 0) or 0)
            u_tot = int(getattr(usage, "total_tokens", 0) or 0)
            if u_tot == 0:
                u_tot = u_in + u_out
            prompt_tok += u_in
            comp_tok += u_out
            reasoning_tok += u_reas
            total_tok += u_tot

    for sample in log.samples or []:
        n_samples += 1
        for ev in getattr(sample, "events", None) or []:
            if getattr(ev, "event", None) != "model" and type(ev).__name__ != "ModelEvent":
                continue
            ev_end = _to_epoch_s(getattr(ev, "completed", None))
            ev_start = _to_epoch_s(getattr(ev, "timestamp", None))
            if ev_end is None:
                continue
            wt = getattr(ev, "working_time", None)
            if isinstance(wt, (int, float)) and not isinstance(wt, bool) and math.isfinite(wt) and wt > 0:
                if ev_start is not None and ev_end >= ev_start:
                    dur = min(float(wt), ev_end - ev_start)
                else:
                    dur = float(wt)
                sample_intervals.append((ev_end - dur, ev_end))
            elif ev_start is not None and ev_end > ev_start:
                sample_intervals.append((ev_start, ev_end))
        has_err = bool(getattr(sample, "error", None))
        if has_err:
            sample_errors += 1
        out = getattr(sample, "output", None)
        out_model = str(getattr(out, "model", "") or "").strip() if out is not None else ""
        if out_model:
            served_models.add(out_model)
        is_fallback = bool(expected_model and out_model and not models_match_requested(expected_model, out_model))
        if is_fallback:
            fallbacks += 1
            fallback_models.add(out_model)
        choices = getattr(out, "choices", None) if out is not None else None
        sr = getattr(choices[0], "stop_reason", None) if choices else None
        sr_low = str(sr or "").strip().lower()
        lim = getattr(sample, "limit", None)
        is_lim_tok = lim is not None and str(getattr(lim, "type", "")) == "token"
        is_sr_trunc = sr_low in ("length", "max_tokens")
        is_sr_abort = sr_low in ("unknown", "abort")
        is_sr_refusal = sr_low in ("content_filter", "refusal")
        if is_sr_trunc:
            truncations += 1
        if is_sr_abort:
            aborted_unknown += 1
        if is_sr_refusal:
            refusals += 1
        if is_lim_tok:
            token_limit_kills += 1

        frac = 0.0 if (is_fallback or is_sr_refusal) else _sample_score_fraction(sample)
        if frac is not None:
            n_scored += 1
            if is_sr_trunc or is_lim_tok:
                cut_n += 1
                cut_ok += frac
            else:
                non_cut_n += 1
                non_cut_ok += frac

            meta = getattr(sample, "metadata", None) or {}
            cat_key = meta.get("category_name") or meta.get("subject") or meta.get("category") or meta.get("task") or meta.get("domain")
            if cat_key:
                cs = cat_stats[str(cat_key)]
                cs[0] += 1.0
                cs[1] += frac

        # Check assistant messages for DSML leaks and empty replies
        sample_leaked = False
        for msg in getattr(sample, "messages", None) or []:
            if getattr(msg, "role", None) != "assistant":
                continue
            txt = _extract_text_from_content(getattr(msg, "content", ""))
            tcs = getattr(msg, "tool_calls", None) or []
            if DSML_LEAK_RE.search(txt):
                dsml_leaks += 1
                sample_leaked = True
            if not txt.strip() and not tcs:
                empty_replies += 1
        if sample_leaked:
            dsml_leak_samples += 1

    breakdown = {
        k: {"n": int(v[0]), "correct": round(v[1], 2), "pct": round(100.0 * v[1] / v[0], 2)}
        for k, v in sorted(cat_stats.items())
        if v[0] > 0
    }
    forensics = {
        "non_truncated_n": non_cut_n,
        "non_truncated_correct": round(non_cut_ok, 2),
        "non_truncated_pct": round(100.0 * non_cut_ok / non_cut_n, 2) if non_cut_n > 0 else None,
        "truncated_n": cut_n,
        "truncated_correct": round(cut_ok, 2),
        "server_truncations": truncations,
        "aborted_or_unknown_stops": aborted_unknown,
        "harness_token_limit_kills": token_limit_kills,
    }

    return {
        "n_samples": n_samples,
        "n_scored": n_scored,
        "sample_errors": sample_errors,
        "has_model_usage": has_model_usage,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "reasoning_tokens": reasoning_tok,
        "total_tokens": total_tok,
        "dsml_leaks": dsml_leaks,
        "dsml_leak_samples": dsml_leak_samples,
        "empty_replies": empty_replies,
        "truncations": truncations,
        "aborted_unknown": aborted_unknown,
        "token_limit_kills": token_limit_kills,
        "refusals": refusals,
        "fallbacks": fallbacks,
        "fallback_models": sorted(fallback_models),
        "served_models": sorted(served_models),
        "active_wall_s": round(_merge_intervals_seconds(sample_intervals), 2) if sample_intervals else None,
        "active_intervals": sample_intervals,
        "forensics": forensics,
        "breakdown": breakdown,
    }


_NON_PROPORTION_SUFFIXES = ("_pct", "_count", "_n", "_s", "_ms", "_tokens")


def _scale_metric(key: str, val: float) -> float:
    fval = float(val)
    if 0.0 <= fval <= 1.0 and not key.endswith(_NON_PROPORTION_SUFFIXES):
        return round(fval * 100.0, 2)
    return round(fval, 2)


def _is_stderr_metric_key(key: str) -> bool:
    lk = key.lower()
    return lk == "stderr" or lk == "all2" or lk.endswith("_stderr") or lk.endswith(".stderr")


def _primary_metric(log: Any, preferred_keys: tuple[str, ...]) -> tuple[float | None, float | None, dict[str, Any]]:
    """Extract primary accuracy (0-100), matching scorer stderr (0-100), and raw metric map from EvalLog."""
    all_metrics: dict[str, float] = {}
    scorer_metrics: list[tuple[str, dict[str, float]]] = []
    if log.results and log.results.scores:
        for sc in log.results.scores:
            per_sc: dict[str, float] = {}
            for k, m in (sc.metrics or {}).items():
                val = getattr(m, "value", None)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                    scaled = _scale_metric(k, val)
                    if k not in all_metrics:
                        all_metrics[k] = scaled
                    all_metrics[f"{sc.name}.{k}"] = scaled
                    per_sc[k] = scaled
            scorer_metrics.append((str(sc.name), per_sc))

    acc = None
    acc_scorer: dict[str, float] | None = None
    for pk in preferred_keys:
        if _is_stderr_metric_key(pk):
            continue
        for _, per_sc in scorer_metrics:
            if pk in per_sc:
                cand = per_sc[pk]
                if 0.0 <= cand <= 100.0:
                    acc = cand
                    acc_scorer = per_sc
                    break
        if acc is not None:
            break
    # Pair stderr with the scorer that supplied acc before checking global keys.
    se = None
    stderr_keys = ("stderr", "final_stderr", "all2", "prompt_strict_stderr")
    if acc_scorer is not None:
        for sk in stderr_keys:
            if sk in acc_scorer:
                se = acc_scorer[sk]
                break
    if se is None and acc_scorer is None:
        for sk in stderr_keys:
            if sk in all_metrics:
                se = all_metrics[sk]
                break
    return acc, se, all_metrics


def _summarize_suite(
    benchmark_rows: list[dict[str, Any]],
    expected_pillars: list[str],
    expected_components: dict[str, list[str]] | None = None,
) -> tuple[dict[str, dict[str, Any]], float | None, str, list[str]]:
    """Aggregate pillar scores and enforce completeness gating on composite_index."""
    pillar_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    incomplete_reasons: list[str] = []

    for r in benchmark_rows:
        bid = r["id"]
        if r.get("status") != "success":
            incomplete_reasons.append(f"{bid}: status={r.get('status')}")
        sp = r.get("score_pct")
        score_ok = isinstance(sp, (int, float)) and not isinstance(sp, bool) and math.isfinite(sp) and (0.0 <= float(sp) <= 100.0)
        if not score_ok:
            incomplete_reasons.append(f"{bid}: invalid/missing score_pct")
        if int(r.get("sample_errors") or 0) > 0:
            incomplete_reasons.append(f"{bid}: sample_errors={r['sample_errors']}")
        if int(r.get("n_scored") or 0) != int(r.get("n_target") or 0):
            incomplete_reasons.append(f"{bid}: scored {r.get('n_scored')}/{r.get('n_target')}")
        if score_ok and int(r.get("n_scored") or 0) > 0:
            pillar_buckets[r["pillar_group"]].append(r)

    pillars: dict[str, dict[str, Any]] = {}
    pillar_scores: list[float] = []
    for pg, rows in pillar_buckets.items():
        tot_n = sum(int(r["n_scored"]) for r in rows)
        if tot_n <= 0:
            incomplete_reasons.append(f"{pg}: zero scored samples")
            continue
        w_score = round(sum(float(r["score_pct"]) * int(r["n_scored"]) for r in rows) / tot_n, 2)
        if not math.isfinite(w_score):
            incomplete_reasons.append(f"{pg}: non-finite score")
            continue
        present_ids = {r["id"] for r in rows}
        if expected_components and pg in expected_components:
            missing_c = sorted(set(expected_components[pg]) - present_ids)
            for mc in missing_c:
                incomplete_reasons.append(f"missing component in {pg}: {mc}")
        has_pipelined_shared_wall = any(r.get("pipelined") and not r.get("has_own_timing") for r in rows)
        row_intervals: list[tuple[datetime, datetime]] = []
        for r in rows:
            sa = r.get("started_at")
            fa = r.get("finished_at")
            if isinstance(sa, str) and isinstance(fa, str):
                try:
                    row_intervals.append((datetime.fromisoformat(sa), datetime.fromisoformat(fa)))
                except ValueError:
                    pass
        if len(row_intervals) == len(rows) and row_intervals:
            row_intervals.sort(key=lambda pair: pair[0])
            ca, cb = row_intervals[0]
            merged_w = 0.0
            for ra, rb in row_intervals[1:]:
                if ra <= cb:
                    if rb > cb:
                        cb = rb
                else:
                    merged_w += max(0.0, (cb - ca).total_seconds())
                    ca, cb = ra, rb
            merged_w += max(0.0, (cb - ca).total_seconds())
            pg_wall = round(merged_w, 2)
        elif has_pipelined_shared_wall:
            pg_wall = round(max(float(r["wall_clock_s"]) for r in rows), 2)
        else:
            pg_wall = round(sum(float(r["wall_clock_s"]) for r in rows), 2)
        pillars[pg] = {
            "pillar": rows[0]["pillar"],
            "score_pct": w_score,
            "n": tot_n,
            "wall_clock_s": pg_wall,
            "refusals": sum(int(r.get("refusals") or 0) for r in rows),
            "fallbacks": sum(int(r.get("fallbacks") or 0) for r in rows),
            "components": [r["id"] for r in rows],
        }
        pillar_scores.append(w_score)

    missing_pillars = sorted(set(expected_pillars) - set(pillars))
    for mp in missing_pillars:
        incomplete_reasons.append(f"missing pillar: {mp}")

    if incomplete_reasons or not pillar_scores:
        return pillars, None, "incomplete", incomplete_reasons
    composite = round(sum(pillar_scores) / len(pillar_scores), 2)
    return pillars, composite, "complete", []


def _build_tasks(tier: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Construct exact pinned deterministic inspect_evals Task objects."""
    from inspect_ai import Task
    from inspect_ai.dataset import MemoryDataset
    from inspect_ai.util import SandboxEnvironmentSpec
    from inspect_evals.bfcl import bfcl
    from inspect_evals.humaneval import humaneval

    def slice_task(task: Task, samples: list[Any], name: str) -> Task:
        return Task(
            dataset=MemoryDataset(samples=samples, name=name),
            setup=task.setup,
            solver=task.solver,
            cleanup=task.cleanup,
            scorer=task.scorer,
            metrics=task.metrics,
            config=task.config,
            sandbox=task.sandbox,
            epochs=task.epochs,
            approval=task.approval,
            message_limit=task.message_limit,
            token_limit=task.token_limit,
            time_limit=task.time_limit,
            working_limit=task.working_limit,
            metadata=task.metadata,
            version=task.version,
        )

    def build_bbeh_spec(target_n: int) -> dict[str, Any]:
        from inspect_evals.bbeh import bbeh_mini

        bb_full = bbeh_mini(seed=42)
        if target_n and target_n < len(bb_full.dataset):
            bb_sub = _stratified_sample(
                list(bb_full.dataset),
                key_fn=lambda s: (s.metadata or {}).get("task", "unknown"),
                target_n=target_n,
                seed=FIXED_SEED,
            )
            bb_task = slice_task(bb_full, bb_sub, f"bbeh_extra_hard_{len(bb_sub)}")
        else:
            bb_task = bb_full
        return {
            "id": "bbeh_extra_hard",
            "pillar": "Extra-Hard Reasoning",
            "name": f"BBEH Extra Hard ({len(bb_task.dataset)} stratified)",
            "task": bb_task,
            "n_target": len(bb_task.dataset),
            "sandbox": None,
            "preferred_metrics": ("accuracy", "harmonic_mean_across_tasks", "mean"),
            "is_rush": False,
        }

    def build_livebench_spec(target_n: int) -> dict[str, Any]:
        _configure_macos_fork()
        _configure_windows_livebench_compat()
        _ensure_nltk()
        try:
            from inspect_evals.livebench import livebench
            _patch_windows_livebench_amps()
            try:
                import livebench.process_results.math.AMPS_Hard.utils as _amps_u
                if not getattr(_amps_u.amps_hard_process_results, "_openllms_empty_guarded", False):
                    _orig_amps_pr = _amps_u.amps_hard_process_results

                    def _safe_amps_pr(ground_truth: str, llm_answer: str, debug: bool = False) -> int:
                        if not (llm_answer or "").strip():
                            return 0
                        return _orig_amps_pr(ground_truth, llm_answer, debug=debug)

                    _safe_amps_pr._openllms_empty_guarded = True  # type: ignore[attr-defined]
                    _amps_u.amps_hard_process_results = _safe_amps_pr
            except ImportError:
                pass
            lb_full = livebench()
        except (AssertionError, ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "LiveBench optional dependencies missing. Install with:\n"
                "  pip install --no-deps git+https://github.com/MattFisher/LiveBench.git@5af0134fb2e358bc4f2f9bc7f1a2a1efae741d52\n"
                "  pip install sympy lark levenshtein antlr4-python3-runtime==4.11.0 pylatexenc"
            ) from exc
        if target_n and target_n < len(lb_full.dataset):
            lb_sub = _stratified_sample(
                list(lb_full.dataset),
                key_fn=lambda s: (s.metadata or {}).get("category", "unknown"),
                target_n=target_n,
                seed=FIXED_SEED,
            )
            lb_task = slice_task(lb_full, lb_sub, f"livebench_{len(lb_sub)}")
        else:
            lb_task = lb_full
        if args.temperature is None and getattr(lb_task, "config", None) is not None:
            lb_cfg = lb_task.config
            if hasattr(lb_cfg, "model_copy"):
                lb_task.config = lb_cfg.model_copy(update={"temperature": None})
            else:
                lb_cfg.temperature = None
        return {
            "id": "livebench",
            "pillar": "LiveBench Contamination-Free",
            "name": f"LiveBench ({len(lb_task.dataset)} stratified)",
            "task": lb_task,
            "n_target": len(lb_task.dataset),
            "sandbox": None,
            "preferred_metrics": ("livebench", "accuracy", "mean"),
            "is_rush": False,
        }

    def build_musr_specs(total_n: int) -> list[dict[str, Any]]:
        from inspect_evals.musr import musr

        per_dom = max(1, total_n // len(MUSR_DOMAINS))
        out: list[dict[str, Any]] = []
        for dom in MUSR_DOMAINS:
            mu_full = musr(domain=dom, prompt_technique="cot", shuffle=False)
            mu_sub = _fixed_subset(list(mu_full.dataset), target_n=per_dom, seed=FIXED_SEED)
            mu_task = slice_task(mu_full, mu_sub, f"musr_{dom}_{len(mu_sub)}")
            out.append({
                "id": f"musr_{dom}",
                "pillar": "Multi-Step Deduction",
                "pillar_group": "musr_deductive",
                "name": f"MuSR {dom.replace('_', ' ').title()} ({len(mu_sub)})",
                "task": mu_task,
                "n_target": len(mu_sub),
                "sandbox": None,
                "preferred_metrics": ("accuracy", "mean"),
                "is_rush": False,
            })
        return out

    specs: list[dict[str, Any]] = []

    code_sandbox = getattr(args, "sandbox", "local") or "local"
    # 1. HumanEval-164 Rush (included across all tiers: 0, fast, 1, 2)
    he_task = humaneval(sandbox=code_sandbox)
    specs.append({
        "id": "humaneval_rush",
        "pillar": "Coding + Rush",
        "name": "HumanEval-164 Rush",
        "task": he_task,
        "n_target": len(he_task.dataset),
        "sandbox": code_sandbox,
        "preferred_metrics": ("accuracy", "pass_at_1", "mean"),
        "is_rush": True,
    })

    if tier in ("0", "fast"):
        bf_full = bfcl(categories=BFCL_CATEGORIES)
        bf_sub = _stratified_sample(
            list(bf_full.dataset),
            key_fn=lambda s: (s.metadata or {}).get("category_name", "unknown"),
            target_n=64,
            seed=FIXED_SEED,
        )
        specs.append({
            "id": "bfcl_smoke",
            "pillar": "Tool Calling",
            "name": "BFCL v3 Smoke (64 stratified)",
            "task": slice_task(bf_full, bf_sub, "bfcl_smoke_64"),
            "n_target": len(bf_sub),
            "sandbox": None,
            "preferred_metrics": ("all", "accuracy"),
            "is_rush": False,
        })
        if tier == "fast":
            specs.append(build_bbeh_spec(args.bbeh_n if args.bbeh_n is not None else 115))
            specs.append(build_livebench_spec(args.livebench_n if args.livebench_n is not None else 100))
        return specs

    from inspect_evals.aime2025 import aime2025
    from inspect_evals.aime2026 import aime2026
    from inspect_evals.apps import apps
    from inspect_evals.gpqa import gpqa_diamond
    from inspect_evals.ifeval import ifeval
    from inspect_evals.mmlu_pro import mmlu_pro

    # 2. APPS Competition (fixed 30, local sandbox by default; high output token_limit so thinking answers aren't wiped)
    apps_kwargs: dict[str, Any] = {
        "level": "competition",
        "token_limit": args.apps_token_limit,
    }
    if args.temperature is not None:
        apps_kwargs["temperature"] = args.temperature
    apps_full = apps(**apps_kwargs)
    apps_sub = _fixed_subset(list(apps_full.dataset), target_n=args.apps_n, seed=FIXED_SEED)
    apps_sliced = slice_task(apps_full, apps_sub, f"apps_comp_{len(apps_sub)}")
    if args.temperature is None and getattr(apps_sliced, "config", None) is not None:
        apps_cfg = apps_sliced.config
        if hasattr(apps_cfg, "model_copy"):
            apps_sliced.config = apps_cfg.model_copy(update={"temperature": None})
        else:
            apps_cfg.temperature = None
    if getattr(apps_sliced, "config", None) is not None:
        apps_cfg2 = apps_sliced.config
        eff_apps_max = max(int(args.max_tokens), int(args.apps_token_limit))
        if hasattr(apps_cfg2, "model_copy"):
            apps_sliced.config = apps_cfg2.model_copy(update={"max_tokens": eff_apps_max})
        else:
            apps_cfg2.max_tokens = eff_apps_max
    if code_sandbox == "docker" and apps_full.sandbox and getattr(apps_full.sandbox, "type", None) == "docker":
        apps_sliced.sandbox = apps_full.sandbox
    else:
        apps_sliced.sandbox = SandboxEnvironmentSpec(code_sandbox)
    # File-backed APPS scorer avoids Windows WinError 206 (>32,767-char `python -c` command line) on sample 3698.
    try:
        from inspect_ai.scorer import CORRECT as _APPS_OK, INCORRECT as _APPS_BAD, Score as _AppsScore, accuracy as _apps_acc, scorer as _apps_scorer_dec, stderr as _apps_stderr
        from inspect_ai.util import ExecResult as _AppsExecResult, sandbox as _apps_sandbox
        from inspect_evals.apps import apps as _apps_mod
        _verify_to = getattr(_apps_mod, "VERIFY_TIMEOUT", 120)
        _find_code = _apps_mod.find_code

        @_apps_scorer_dec(metrics=[_apps_acc(), _apps_stderr()])
        def _apps_file_verify():  # type: ignore[no-untyped-def]
            async def _score(state, target):  # type: ignore[no-untyped-def]
                raw_generated_code = state.output.completion
                generated_code = _find_code(raw_generated_code)
                code = generated_code + "\n\n# Test cases\n"
                cur_len = len(code)
                for tc in target.target:
                    tl = f"{tc}, {repr(tc[len('assert ') :])}\n"
                    if cur_len + len(tl) > 100_000:
                        break
                    code += tl
                    cur_len += len(tl)
                sb = _apps_sandbox()
                try:
                    await sb.write_file("_verify_apps.py", code)
                    result = await sb.exec(cmd=["python", "_verify_apps.py"], timeout=_verify_to)
                except TimeoutError:
                    result = _AppsExecResult(False, 1, "", "Verification timed out.")
                expl = f"Executed via _verify_apps.py\n{'All test cases passed.' if result.success else (result.stderr or 'Failed')}"
                return _AppsScore(value=_APPS_OK if result.success else _APPS_BAD, answer=raw_generated_code, explanation=expl)
            return _score

        apps_sliced.scorer = _apps_file_verify()
    except (ImportError, AttributeError):
        pass
    specs.append({
        "id": "apps_competition",
        "pillar": "Hard Coding",
        "name": f"APPS Competition ({len(apps_sub)})",
        "task": apps_sliced,
        "n_target": len(apps_sub),
        "sandbox": code_sandbox,
        "preferred_metrics": ("accuracy", "mean"),
        "is_rush": False,
    })

    # 3. AIME 2025 + AIME 2026 (full 30 + 30 = 60, combined into one pillar)
    a25 = aime2025()
    a26 = aime2026()
    specs.append({
        "id": "aime2025",
        "pillar": "Competition Math",
        "pillar_group": "aime_25_26",
        "name": "AIME 2025 (30)",
        "task": a25,
        "n_target": len(a25.dataset),
        "sandbox": None,
        "preferred_metrics": ("accuracy", "mean"),
        "is_rush": False,
    })
    specs.append({
        "id": "aime2026",
        "pillar": "Competition Math",
        "pillar_group": "aime_25_26",
        "name": "AIME 2026 (30)",
        "task": a26,
        "n_target": len(a26.dataset),
        "sandbox": None,
        "preferred_metrics": ("accuracy", "mean"),
        "is_rush": False,
    })

    # 4. GPQA Diamond (full 198, fixed shuffle_choices=42)
    gpqa_t = gpqa_diamond(cot=True, shuffle_choices=42)
    specs.append({
        "id": "gpqa_diamond",
        "pillar": "Graduate STEM",
        "name": "GPQA Diamond (198)",
        "task": gpqa_t,
        "n_target": len(gpqa_t.dataset),
        "sandbox": None,
        "preferred_metrics": ("accuracy", "mean"),
        "is_rush": False,
    })

    # 5. MMLU-Pro (fixed stratified 200 across all 14 subjects)
    mp_full = mmlu_pro(shuffle=False)
    mp_sub = _stratified_sample(
        list(mp_full.dataset),
        key_fn=lambda s: (s.metadata or {}).get("subject") or (s.metadata or {}).get("category") or "unknown",
        target_n=args.mmlu_n,
        seed=FIXED_SEED,
    )
    specs.append({
        "id": "mmlu_pro",
        "pillar": "Broad Knowledge",
        "name": f"MMLU-Pro ({len(mp_sub)} stratified)",
        "task": slice_task(mp_full, mp_sub, f"mmlu_pro_{len(mp_sub)}"),
        "n_target": len(mp_sub),
        "sandbox": None,
        "preferred_metrics": ("accuracy", "mean"),
        "is_rush": False,
    })

    # 6. BFCL v3 (fixed stratified 300 across all 8 tool-calling categories)
    bf_full = bfcl(categories=BFCL_CATEGORIES)
    bf_sub = _stratified_sample(
        list(bf_full.dataset),
        key_fn=lambda s: (s.metadata or {}).get("category_name", "unknown"),
        target_n=args.bfcl_n,
        seed=FIXED_SEED,
    )
    specs.append({
        "id": "bfcl_v3",
        "pillar": "Tool Calling",
        "name": f"BFCL v3 ({len(bf_sub)} stratified)",
        "task": slice_task(bf_full, bf_sub, f"bfcl_v3_{len(bf_sub)}"),
        "n_target": len(bf_sub),
        "sandbox": None,
        "preferred_metrics": ("all", "accuracy"),
        "is_rush": False,
    })

    # 7. IFEval (full 541)
    _ensure_nltk()
    if_full = ifeval()
    if args.ifeval_n and args.ifeval_n < len(if_full.dataset):
        if_sub = _fixed_subset(list(if_full.dataset), target_n=args.ifeval_n, seed=FIXED_SEED)
        if_task = slice_task(if_full, if_sub, f"ifeval_{len(if_sub)}")
    else:
        if_task = if_full
    specs.append({
        "id": "ifeval",
        "pillar": "Instruction Following",
        "name": f"IFEval ({len(if_task.dataset)})",
        "task": if_task,
        "n_target": len(if_task.dataset),
        "sandbox": None,
        "preferred_metrics": ("final_acc", "prompt_strict_acc", "accuracy"),
        "is_rush": False,
    })

    if tier == "2":
        # 8. BBEH Extra Hard (default 230 = 10x23 tasks, zero saturation)
        specs.append(build_bbeh_spec(args.bbeh_n if args.bbeh_n is not None else 230))
        # 9. LiveBench contamination-free multi-domain (default 150 stratified)
        specs.append(build_livebench_spec(args.livebench_n if args.livebench_n is not None else 150))
        # 10. MuSR long-narrative multi-step deductive reasoning (default 150 = 3x50 domains)
        specs.extend(build_musr_specs(args.musr_n if args.musr_n is not None else 150))

    return specs


def _sanitize_privacy(obj: Any) -> Any:
    if isinstance(obj, str):
        s = obj
        # Handle normal and repr-escaped backslashes, forward slashes, and spaces inside user/project paths.
        s = re.sub(
            r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\\\|\\|/)(?:Users|Documents and Settings)(?:\\\\|\\|/)[^\"'`|<>\r\n;,\)]+",
            "[LOCAL_PATH]",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\\\|\\|/)(?:[^\"'`|<>\r\n;,\)]+(?:\\\\|\\|/))*[^\"'`|<>\r\n;,\)\s]+",
            "[LOCAL_PATH]",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(r"/(?:Users|home)/[^/\s\"'`|<>]+", "~", s)
        return s
    if isinstance(obj, list):
        return [_sanitize_privacy(x) for x in obj]
    if isinstance(obj, dict):
        return {_sanitize_privacy(k) if isinstance(k, str) else k: _sanitize_privacy(v) for k, v in obj.items()}
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenLLMs Intelligence Index v1/v2 runner (UK AISI inspect_ai)")
    ap.add_argument("--url", default="", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8895/v1)")
    ap.add_argument("--model", required=True, help="Served model ID (e.g. DeepSeek-V4.1-Flash-1214)")
    ap.add_argument("--machine", required=True, help="Machine folder ID (e.g. mac-studio-m5-ultra or dgx-spark-4x)")
    ap.add_argument("--label", required=True, help="Unique run slug (e.g. ds1214-w1e-fast)")
    ap.add_argument("--pack", default="", help="Human-readable pack / quant label")
    ap.add_argument("--engine", default="", help="Engine & commit label")
    ap.add_argument("--effort", default="default", help="Reasoning effort label (e.g. off, low, high, max)")
    ap.add_argument("--send-effort", action="store_true", help="Send --effort as OpenAI reasoning_effort in GenerateConfig")
    ap.add_argument(
        "--sandbox",
        choices=("local", "docker"),
        default="local",
        help="Sandbox for code execution tasks (HumanEval, APPS). Default: local (zero Docker required).",
    )
    ap.add_argument(
        "--allow-unsafe-local-sandbox",
        action="store_true",
        help="Accepted for backwards compatibility (local is now the default).",
    )
    ap.add_argument(
        "--tier",
        choices=("0", "fast", "1", "2"),
        default="1",
        help="0=sanity (228), fast=wave gate (443: HE+BFCL+BBEH+LiveBench), 1=IQ v1 (1,108), 2=Frontier IQ v2 (1,638, VulcanBench replacement)",
    )
    ap.add_argument("--concurrency", type=int, default=32, help="Max concurrent OpenAI requests")
    ap.add_argument("--temperature", type=float, default=None, help="Override temperature (None = server card default)")
    ap.add_argument("--top-p", type=float, default=None, help="Override top_p (None = server card default)")
    ap.add_argument("--max-tokens", type=int, default=16384, help="Max completion tokens per request")
    ap.add_argument("--apps-token-limit", type=int, default=24576, help="inspect_evals.apps output token_limit (default: 24576)")
    ap.add_argument("--timeout", type=int, default=3600, help="Per-request / per-attempt HTTP timeout in seconds (default: 3600)")
    ap.add_argument(
        "--stream-idle-timeout",
        type=int,
        default=600,
        help="Max silence (s) between SSE chunks while streaming before retrying (default: 600; 0 disables)",
    )
    ap.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming (default: stream=True so active thinking completions never trip idle read timeouts)",
    )
    ap.add_argument("--api-key", default="", help="API key (empty = resolve via api_key_env / provider default)")
    ap.add_argument("--provider", default="local", help="Provider: local, openai, anthropic, google, xai, openrouter, openai-compat, cli-claude, cli-gemini, cli-codex, cli-custom")
    ap.add_argument("--auth-mode", default="", help="Auth mode: api_key, oauth_adc, bearer_oauth, cli_headless, none (empty = provider default)")
    ap.add_argument("--api-key-env", default="", help="Optional env var name containing API key or OAuth bearer token")
    ap.add_argument("--token-cmd", default="", help="Optional official CLI token helper command for OAuth bearer tokens")
    ap.add_argument("--cli-path", default="", help="Optional CLI executable override for cli-* providers")
    ap.add_argument("--cli-concurrency", type=int, default=2, help="Max concurrency cap when using cli-* loopback bridge (default: 2)")
    ap.add_argument("--progress-file", default="", help="Optional JSONL progress event path for live dashboard updates")
    ap.add_argument("--apps-n", type=int, default=30, help="APPS Competition sample count (default: 30)")
    ap.add_argument("--mmlu-n", type=int, default=200, help="MMLU-Pro stratified sample count (default: 200)")
    ap.add_argument("--bfcl-n", type=int, default=256, help="BFCL v3 stratified sample count (default: 256)")
    ap.add_argument("--ifeval-n", type=int, default=200, help="IFEval sample count (default: 200 fixed subset; 541=full)")
    ap.add_argument("--bbeh-n", type=int, default=None, help="BBEH Extra Hard stratified sample count (default: 115 fast, 230 tier 2; 460=full mini)")
    ap.add_argument("--livebench-n", type=int, default=None, help="LiveBench stratified sample count (default: 100 fast, 150 tier 2; 682=full)")
    ap.add_argument("--musr-n", type=int, default=None, help="MuSR total sample count across 3 domains (default: 150 = 3x50 in tier 2)")
    ap.add_argument("--only", default="", help="Optional comma-separated task IDs to run (e.g. humaneval_rush,bbeh_extra_hard,livebench)")
    ap.add_argument("--serial", action="store_true", help="Run benchmarks serially instead of pipelining non-Rush tasks")
    ap.add_argument("--dry-run", action="store_true", help="Construct & validate all tasks/datasets/scorers for --tier without running inference")
    ap.add_argument("--notes", default="", help="Optional run notes")
    ap.add_argument("--out", default="", help="Output JSON path (default: machines/<machine>/iq_standard/<label>.json)")
    ap.add_argument("--log-dir", default="", help="Directory for raw inspect .eval logs (default: temp dir)")
    ap.add_argument("--from-eval-dir", default="", help="Reparse existing inspect .eval logs in this directory instead of running")
    args = ap.parse_args()

    for _nf in ("apps_n", "mmlu_n", "bfcl_n", "ifeval_n", "bbeh_n", "livebench_n", "musr_n", "max_tokens", "apps_token_limit", "concurrency", "timeout", "cli_concurrency"):
        _nv = getattr(args, _nf, None)
        if _nv is not None and int(_nv) < 1:
            ap.error(f"--{_nf.replace('_', '-')} must be >= 1")
    if args.stream_idle_timeout < 0:
        ap.error("--stream-idle-timeout must be >= 0")
    if args.temperature is not None and (not math.isfinite(args.temperature) or not (0.0 <= args.temperature <= 2.0)):
        ap.error("--temperature must be finite and in [0.0, 2.0]")
    if args.top_p is not None and (not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0)):
        ap.error("--top-p must be finite and in (0.0, 1.0]")
    if not args.dry_run and not args.from_eval_dir and args.provider in ("local", "openai-compat") and not args.url:
        ap.error("--url is required for provider=%r unless --from-eval-dir or --dry-run is provided" % args.provider)
    try:
        from provider_router import default_auth_mode_for, is_cli_provider
    except ImportError:
        from benchmarks.provider_router import default_auth_mode_for, is_cli_provider
    args.auth_mode = args.auth_mode or default_auth_mode_for(args.provider)
    if args.provider == "cli-codex" and str(args.effort or "").strip().lower() in ("minimal", "low", "medium", "high", "xhigh", "max", "ultra"):
        args.send_effort = True
    effort_sent = bool(args.send_effort and args.effort not in ("", "default"))
    if not args.dry_run and not args.from_eval_dir and args.effort not in ("", "default") and not effort_sent:
        print(
            f"WARNING: --effort {args.effort!r} is metadata-only without --send-effort and will NOT be sent to the server.",
            file=sys.stderr,
        )

    from inspect_ai import eval as inspect_eval
    from inspect_ai.log import read_eval_log
    from inspect_ai.model import GenerateConfig, get_model

    if not args.dry_run and not args.from_eval_dir and str(args.effort or "").strip().lower() in ("high", "xhigh", "max"):
        if not any(a == "--max-tokens" or a.startswith("--max-tokens=") for a in sys.argv[1:]):
            try:
                from provider_router import is_local_endpoint, probe_model_max_len, resolve_api_key
            except ImportError:
                from benchmarks.provider_router import is_local_endpoint, probe_model_max_len, resolve_api_key
            high_ctx_ok = not is_local_endpoint(args.provider, args.url)
            if not high_ctx_ok and args.url:
                try:
                    _probe_key = resolve_api_key(args.provider, api_key=args.api_key, api_key_env=args.api_key_env, auth_mode=args.auth_mode)
                except Exception:
                    _probe_key = "local"
                high_ctx_ok = (probe_model_max_len(args.url, args.model, _probe_key) or 0) >= 131072
            if high_ctx_ok:
                args.max_tokens = max(int(args.max_tokens), 32768)
                if not any(a == "--apps-token-limit" or a.startswith("--apps-token-limit=") for a in sys.argv[1:]):
                    args.apps_token_limit = max(int(args.apps_token_limit), 32768)

    full_tier_specs = _build_tasks(args.tier, args)
    expected_pillars = sorted({s.get("pillar_group") or s["id"] for s in full_tier_specs})
    expected_components: dict[str, list[str]] = defaultdict(list)
    for s in full_tier_specs:
        expected_components[s.get("pillar_group") or s["id"]].append(s["id"])
    specs = full_tier_specs
    if args.only:
        known_ids = {s["id"] for s in full_tier_specs}
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        unknown_ids = sorted(wanted - known_ids)
        if unknown_ids:
            print(f"ERROR: --only contains unknown task ID(s) {unknown_ids} (valid: {sorted(known_ids)})", file=sys.stderr)
            return 2
        specs = [s for s in full_tier_specs if s["id"] in wanted]
        if not specs:
            print(f"ERROR: --only matched no tasks from {[s['id'] for s in full_tier_specs]}", file=sys.stderr)
            return 2
    if not args.dry_run and not args.from_eval_dir and is_cli_provider(args.provider):
        cli_bad_bfcl = [s["id"] for s in specs if s["id"] in ("bfcl_smoke", "bfcl_v3")]
        if cli_bad_bfcl:
            ap.error(f"Tool-calling task(s) {cli_bad_bfcl} are not supported on CLI provider {args.provider!r}")

    if args.dry_run:
        tot_n = sum(s["n_target"] for s in specs)
        uniq_pillars = sorted({s.get("pillar_group") or s["id"] for s in specs})
        print(
            f"DRY-RUN OK | tier={args.tier} | tasks={len(specs)} | pillars={len(uniq_pillars)} | total_items={tot_n}",
            flush=True,
        )
        for s in specs:
            print(
                f"  - {s['id']:22s} | pillar={s['pillar']:28s} | n={s['n_target']:4d} | "
                f"sandbox={str(s['sandbox']):5s} | group={s.get('pillar_group') or s['id']}",
                flush=True,
            )
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    out_path = Path(args.out) if args.out else (repo_root / "machines" / args.machine / "iq_standard" / f"{args.label}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results_by_id: dict[str, dict[str, Any]] = {}
    benchmark_rows: list[dict[str, Any]] = []
    forensics_by_id: dict[str, dict[str, Any]] = {}
    started_ts_list: list[datetime] = []
    finished_ts_list: list[datetime] = []
    active_intervals_all: list[tuple[float, float]] = []
    try:
        from progress_bus import ProgressEmitter
    except ImportError:
        from benchmarks.progress_bus import ProgressEmitter
    emitter = ProgressEmitter(args.progress_file)
    total_target_items = sum(int(s["n_target"]) for s in specs)
    provider_used = args.provider
    auth_mode_used = args.auth_mode
    transport_used = "http-v1"
    eff_concurrency = args.concurrency
    eff_stream_idle_timeout: int | None = None
    bridge_ctx = None

    def _ds_matches(bid: str, dn: str, n_target: int, lg: Any) -> bool:
        low = dn.lower()
        n_samp = len(getattr(lg, "samples", None) or [])
        if n_samp != n_target:
            return False
        if bid == "humaneval_rush":
            return "humaneval" in low
        if bid == "apps_competition":
            return low.startswith("apps_comp")
        if bid == "aime2025":
            return "aime25" in low or "aime2025" in low or "aime_2025" in low
        if bid == "aime2026":
            return "aime26" in low or "aime2026" in low or "aime_2026" in low
        if bid == "gpqa_diamond":
            return "gpqa" in low or "canary" in low
        if bid == "mmlu_pro":
            return low.startswith("mmlu_pro") or "mmlu-pro" in low or "/mmlu_pro" in low
        if bid == "bfcl_smoke":
            return low == "bfcl_smoke_64" or "bfcl" in low
        if bid == "bfcl_v3":
            return low.startswith("bfcl_v3") or ("bfcl" in low and "smoke" not in low)
        if bid == "ifeval":
            return low.startswith("ifeval") or low.endswith("/ifeval")
        if bid == "bbeh_extra_hard":
            return low.startswith("bbeh") or "/bbeh" in low
        if bid == "livebench":
            return low.startswith("livebench") or "/livebench" in low
        if bid == "musr_murder_mysteries":
            return low.startswith("musr_murder")
        if bid == "musr_object_placements":
            return low.startswith("musr_object")
        if bid == "musr_team_allocation":
            return low.startswith("musr_team")
        return False

    def _has_unique_sample_ids(lg: Any) -> bool:
        samples = getattr(lg, "samples", None) or []
        if not samples:
            return False
        seen: set[str] = set()
        for s in samples:
            sid = getattr(s, "id", None)
            if sid is None:
                return False
            key = str(sid).strip()
            if not key or key in seen:
                return False
            seen.add(key)
        return True

    def _eval_model_matches(lg: Any, expected_model: str) -> bool:
        ev_m = str(getattr(getattr(lg, "eval", None), "model", "") or "").strip()
        if not ev_m or not expected_model:
            return True
        return ev_m == expected_model or ev_m.endswith("/" + expected_model)

    def _match_eval_logs_to_specs(spec_list: list[dict[str, Any]], logs: list[Any]) -> list[tuple[dict[str, Any], Any]]:
        if len(logs) != len(spec_list):
            raise RuntimeError(f"Expected {len(spec_list)} eval logs, got {len(logs)}")
        used: set[int] = set()
        pairs: list[tuple[dict[str, Any], Any]] = []
        for sp in spec_list:
            hit_idx = None
            for i, lg in enumerate(logs):
                if i in used:
                    continue
                ds_n = str(getattr(getattr(getattr(lg, "eval", None), "dataset", None), "name", "") or "")
                t_n = str(getattr(getattr(lg, "eval", None), "task", "") or "")
                if _ds_matches(sp["id"], ds_n, sp["n_target"], lg) or _ds_matches(sp["id"], t_n, sp["n_target"], lg):
                    hit_idx = i
                    break
            if hit_idx is None:
                return list(zip(spec_list, logs, strict=True))
            used.add(hit_idx)
            pairs.append((sp, logs[hit_idx]))
        return pairs

    def record_result(spec: dict[str, Any], log: Any, wall_s: float, *, pipelined: bool = False) -> None:
        bid = spec["id"]
        acc, se, raw_metrics = _primary_metric(log, spec["preferred_metrics"])
        tel = _inspect_log_telemetry(log, expected_model=args.model)
        if tel.get("active_intervals"):
            active_intervals_all.extend(tel["active_intervals"])
        task_wall = wall_s
        has_own_timing = False
        row_started_at = None
        row_finished_at = None
        if getattr(log, "stats", None) and getattr(log.stats, "started_at", None) and getattr(log.stats, "completed_at", None):
            try:
                t_a = datetime.fromisoformat(str(log.stats.started_at))
                t_b = datetime.fromisoformat(str(log.stats.completed_at))
                started_ts_list.append(t_a)
                finished_ts_list.append(t_b)
                row_started_at = t_a.isoformat()
                row_finished_at = t_b.isoformat()
                delta = (t_b - t_a).total_seconds()
                if delta > 0:
                    task_wall = round(delta, 2)
                    has_own_timing = True
            except Exception:
                pass
        if isinstance(tel.get("active_wall_s"), (int, float)) and tel["active_wall_s"] > 0:
            task_wall = round(float(tel["active_wall_s"]), 2)
            has_own_timing = True
        agg_tps = (
            round(tel["completion_tokens"] / task_wall, 1)
            if tel["has_model_usage"] and task_wall > 0 and (not pipelined or has_own_timing)
            else None
        )
        n_scored = tel["n_scored"]
        fb_failed = int(tel.get("fallbacks") or 0) > 0
        eff_acc = None if fb_failed else acc
        row = {
            "id": bid,
            "pillar": spec["pillar"],
            "pillar_group": spec.get("pillar_group") or bid,
            "name": spec["name"],
            "status": "fallback_failed" if fb_failed else str(log.status),
            "n_target": spec["n_target"],
            "n_scored": n_scored,
            "n_samples": tel["n_samples"],
            "score_pct": eff_acc,
            "stderr_pct": se,
            "wall_clock_s": task_wall,
            "pipelined": pipelined,
            "has_own_timing": has_own_timing,
            "has_model_usage": tel["has_model_usage"],
            "started_at": row_started_at,
            "finished_at": row_finished_at,
            "agg_completion_tps": agg_tps,
            "prompt_tokens": tel["prompt_tokens"],
            "completion_tokens": tel["completion_tokens"],
            "reasoning_tokens": tel["reasoning_tokens"],
            "avg_completion_tokens": round(tel["completion_tokens"] / max(tel["n_samples"], 1), 1),
            "total_tokens": tel["total_tokens"],
            "dsml_leaks": tel["dsml_leaks"],
            "dsml_leak_samples": tel["dsml_leak_samples"],
            "empty_replies": tel["empty_replies"],
            "truncations": tel["truncations"],
            "token_limit_kills": tel["token_limit_kills"],
            "refusals": tel["refusals"],
            "fallbacks": tel["fallbacks"],
            "fallback_models": tel["fallback_models"],
            "fallback_failed": fb_failed,
            "sample_errors": tel["sample_errors"],
            "metrics": raw_metrics,
        }
        if fb_failed and acc is not None:
            row["raw_score_pct"] = acc
        if bid == "ifeval" and "prompt_strict_acc" in raw_metrics:
            row["prompt_strict_pct"] = raw_metrics["prompt_strict_acc"]
        if tel["breakdown"]:
            row["breakdown"] = tel["breakdown"]
        forensics_by_id[bid] = tel["forensics"]
        results_by_id[bid] = row
        benchmark_rows.append(row)
        tps_s = f"{agg_tps:.1f} comp tok/s" if agg_tps is not None else "n/a tok/s"
        print(
            f"<<< [{bid}] status={row['status']} score={acc}% (±{se}%) | "
            f"wall={task_wall:.1f}s ({tps_s}) | "
            f"tok={tel['total_tokens']:,} | leaks={tel['dsml_leaks']} empty={tel['empty_replies']} "
            f"cut={tel['truncations']} lim={tel['token_limit_kills']}",
            flush=True,
        )
        done_items_now = sum(int(r.get("n_scored") or 0) for r in benchmark_rows)
        if row["pillar_group"] in ("aime_25_26", "musr_deductive"):
            emit_comp = sum(int(r.get("n_scored") or 0) for r in benchmark_rows if r.get("pillar_group") == row["pillar_group"])
            emit_tot = sum(int(s["n_target"]) for s in specs if (s.get("pillar_group") or s["id"]) == row["pillar_group"])
            emitter.emit(
                "iq_standard",
                status="running",
                pillar=bid,
                completed=emit_comp,
                total=emit_tot,
                score_pct=acc,
                tps=agg_tps,
                leaks=sum(int(r.get("dsml_leaks") or 0) for r in benchmark_rows),
                errors=sum(int(r.get("sample_errors") or 0) for r in benchmark_rows),
                message=f"{bid}: {acc}% ({n_scored}/{spec['n_target']})",
            )
            return
        emitter.emit(
            "iq_standard",
            status="running",
            pillar=bid,
            completed=n_scored,
            total=spec["n_target"],
            score_pct=acc,
            tps=agg_tps,
            leaks=sum(int(r.get("dsml_leaks") or 0) for r in benchmark_rows),
            errors=sum(int(r.get("sample_errors") or 0) for r in benchmark_rows),
            message=f"{bid}: {acc}% ({n_scored}/{spec['n_target']})",
        )

    tmp_log_ctx = None
    suite_t0 = time.monotonic()
    started_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if args.from_eval_dir:
        eval_dir = Path(args.from_eval_dir)
        eval_files = sorted(eval_dir.glob("*.eval"))
        if not eval_files:
            print(f"ERROR: No .eval files found in {eval_dir}", file=sys.stderr)
            return 2
        candidates_by_ds: dict[str, list[tuple[float, Any]]] = defaultdict(list)
        for ef in eval_files:
            lg = read_eval_log(str(ef))
            ds_name = str(getattr(getattr(lg.eval, "dataset", None), "name", "") or "")
            candidates_by_ds[ds_name].append((ef.stat().st_mtime, lg))

        print(f"=== Reparsing {len(eval_files)} saved inspect .eval logs from {eval_dir} ===", flush=True)
        for spec in specs:
            matched: list[tuple[bool, float, Any]] = []
            for dn, items_lg in candidates_by_ds.items():
                for mtime, lg in items_lg:
                    if _ds_matches(spec["id"], dn, spec["n_target"], lg):
                        if not _eval_model_matches(lg, args.model):
                            print(
                                f"ERROR: Model mismatch in .eval log for {spec['id']}: "
                                f"expected {args.model!r}, got {getattr(getattr(lg, 'eval', None), 'model', None)!r}",
                                file=sys.stderr,
                            )
                            return 2
                        if not _has_unique_sample_ids(lg):
                            print(f"ERROR: Duplicate or missing sample IDs in .eval log for {spec['id']}", file=sys.stderr)
                            return 2
                        matched.append((str(lg.status) == "success", mtime, lg))
            if not matched:
                print(f"ERROR: Missing .eval log for {spec['id']} (available: {sorted(candidates_by_ds.keys())})", file=sys.stderr)
                return 2
            matched.sort(key=lambda t: (t[0], t[1]))
            record_result(spec, matched[-1][2], 0.0)
        if started_ts_list and finished_ts_list:
            t_min = min(started_ts_list)
            t_max = max(finished_ts_list)
            started_iso = t_min.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            finished_iso = t_max.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            # Merge overlapping intervals so idle gaps between separate runs are excluded.
            merged_s = _merge_intervals_seconds(active_intervals_all) if active_intervals_all else 0.0
            if merged_s <= 0:
                intervals = sorted(zip(started_ts_list, finished_ts_list), key=lambda pair: pair[0])
                cur_a, cur_b = intervals[0]
                for a, b in intervals[1:]:
                    if a <= cur_b:
                        if b > cur_b:
                            cur_b = b
                    else:
                        merged_s += max(0.0, (cur_b - cur_a).total_seconds())
                        cur_a, cur_b = a, b
                merged_s += max(0.0, (cur_b - cur_a).total_seconds())
            total_wall = round(merged_s, 2)
        else:
            finished_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            total_wall = round(sum(r["wall_clock_s"] for r in benchmark_rows), 2)
    else:
        import threading
        import zipfile
        try:
            from provider_router import apply_inspect_env, resolve_inspect_target
            from cli_provider_bridge import BridgeHandle
        except ImportError:
            from benchmarks.provider_router import apply_inspect_env, resolve_inspect_target
            from benchmarks.cli_provider_bridge import BridgeHandle

        if args.sandbox == "docker":
            os.environ.pop("INSPECT_EVAL_SANDBOX", None)

        target = resolve_inspect_target(
            args.provider,
            args.model,
            url=args.url,
            auth_mode=args.auth_mode,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            token_cmd=args.token_cmd,
        )
        transport_used = target["transport"]
        eff_concurrency = args.concurrency
        if args.provider == "local" and not target["needs_bridge"]:
            try:
                from provider_router import lookup_local_rig_peak_slo, resolve_local_peak_slo_concurrency
            except ImportError:
                from benchmarks.provider_router import lookup_local_rig_peak_slo, resolve_local_peak_slo_concurrency
            slo_cap = lookup_local_rig_peak_slo(target["base_url"])
            if slo_cap:
                eff_concurrency = resolve_local_peak_slo_concurrency("local", target["base_url"], "iq", eff_concurrency, peak_slo=slo_cap)
                print(f"Peak SLO concurrency active: c={eff_concurrency} (rig cap={slo_cap})", flush=True)
        use_stream = not args.no_stream
        eff_stream_idle_timeout = min(args.stream_idle_timeout, args.timeout) if (use_stream and args.stream_idle_timeout > 0) else None

        with contextlib.ExitStack() as run_stack:
            if target["needs_bridge"]:
                if target["bridge_mode"] == "cli-codex" and not any(a == "--cli-concurrency" or a.startswith("--cli-concurrency=") for a in sys.argv[1:]):
                    eff_concurrency = min(max(args.concurrency, 1), 12)
                else:
                    eff_concurrency = min(args.concurrency, max(1, args.cli_concurrency))
                bridge_ctx = BridgeHandle(
                    target["bridge_mode"],
                    default_model=args.model,
                    max_concurrency=eff_concurrency,
                    timeout_s=args.timeout,
                    cli_path=args.cli_path,
                    api_key_env=args.api_key_env,
                    auth_mode=args.auth_mode,
                    token_cmd=args.token_cmd,
                    upstream_url=args.url if target["bridge_mode"] in ("anthropic", "google-vertex") and args.url else "",
                )
                b_url, b_tok = bridge_ctx.start()
                run_stack.callback(bridge_ctx.stop)
                target["base_url"] = b_url
                target["api_key"] = b_tok
            apply_inspect_env(args.provider, target)

            gen_kwargs: dict[str, Any] = {
                "max_connections": eff_concurrency,
                "max_tokens": args.max_tokens,
                "timeout": args.timeout,
                "attempt_timeout": args.timeout,
            }
            if eff_stream_idle_timeout is not None:
                gen_kwargs["stream_idle_timeout"] = eff_stream_idle_timeout
            if args.temperature is not None:
                gen_kwargs["temperature"] = args.temperature
            if args.top_p is not None:
                gen_kwargs["top_p"] = args.top_p
            if args.send_effort and args.effort not in ("", "default"):
                effort_map = {"off": "none"}
                mapped_effort = effort_map.get(args.effort.lower(), args.effort)
                is_on = mapped_effort.lower() != "none"
                if args.provider == "local":
                    eb = dict(gen_kwargs.get("extra_body") or {})
                    eb["chat_template_kwargs"] = {"enable_thinking": is_on, "thinking": is_on}
                    if is_on:
                        try:
                            from provider_router import mlx_reasoning_budget_for_effort, probe_server_owned_by
                        except ImportError:
                            from benchmarks.provider_router import mlx_reasoning_budget_for_effort, probe_server_owned_by
                        if probe_server_owned_by(target.get("base_url", ""), args.model, target.get("api_key", "")) == "mlx-serve":
                            bud = mlx_reasoning_budget_for_effort(mapped_effort)
                            if bud is not None:
                                eb["reasoning_budget_tokens"] = bud
                    gen_kwargs["extra_body"] = eb
                    gen_kwargs["reasoning_effort"] = mapped_effort
                    effort_sent = True
                elif is_on:
                    gen_kwargs["reasoning_effort"] = mapped_effort
                    effort_sent = True
                else:
                    effort_sent = False
                    print(
                        f"WARNING: --send-effort --effort off is not forwarded as reasoning_effort='none' for provider={args.provider!r}; recording effort_sent=False.",
                        file=sys.stderr,
                    )

            try:
                gen_cfg = GenerateConfig(**gen_kwargs)
            except Exception:
                if "reasoning_effort" not in gen_kwargs:
                    raise
                eff_val = gen_kwargs.pop("reasoning_effort")
                eb = dict(gen_kwargs.get("extra_body") or {})
                eb["reasoning_effort"] = eff_val
                gen_kwargs["extra_body"] = eb
                gen_cfg = GenerateConfig(**gen_kwargs)

            model_spec = str(target["model_spec"])
            model_kwargs: dict[str, Any] = {"config": gen_cfg}
            if model_spec.startswith(("openai-api/", "openrouter/")):
                model_kwargs["stream"] = use_stream
                model_kwargs["client_timeout"] = float(args.timeout)
            elif model_spec.startswith("openai/"):
                model_kwargs["streaming"] = use_stream
                model_kwargs["client_timeout"] = float(args.timeout)
            elif model_spec.startswith(("anthropic/", "google/")):
                model_kwargs["streaming"] = use_stream
            else:
                model_kwargs["stream"] = use_stream
                model_kwargs["client_timeout"] = float(args.timeout)
            if target["base_url"]:
                model_kwargs["base_url"] = target["base_url"]
            if target["api_key"] and (target["model_spec"].startswith("openai-api/") or args.provider != "google" or args.auth_mode != "oauth_adc"):
                model_kwargs["api_key"] = target["api_key"]
            model_obj = get_model(target["model_spec"], **model_kwargs)

            if args.log_dir:
                log_dir = Path(args.log_dir)
                log_dir.mkdir(parents=True, exist_ok=True)
            else:
                tmp_log_ctx = run_stack.enter_context(tempfile.TemporaryDirectory(prefix="openllms-iq-"))
                log_dir = Path(tmp_log_ctx)

            existing_evals = {p.resolve() for p in log_dir.glob("*.eval")}

            base_url_disp = target["base_url"] or f"provider://{args.provider}"
            print(
                f"=== OpenLLMs Intelligence Index (Tier {args.tier}) ===\n"
                f"Model: {args.model} | Pack: {args.pack or args.label} | Machine: {args.machine}\n"
                f"Target: {base_url_disp} | Provider: {args.provider} | Transport: {transport_used} | "
                f"Concurrency: {eff_concurrency} | Temp: {args.temperature} | MaxTok: {args.max_tokens}\n"
                f"Benchmarks ({len(specs)}): {', '.join(s['id'] + '(' + str(s['n_target']) + ')' for s in specs)}",
                flush=True,
            )
            emitter.emit(
                "iq_standard",
                status="running",
                pillar="starting",
                completed=0,
                total=total_target_items,
                message=f"tier={args.tier} transport={transport_used} c={eff_concurrency}",
            )

            stop_poll = threading.Event()

            def _classify_eval_bid(ef_path: Path) -> str | None:
                try:
                    hdr = read_eval_log(str(ef_path), header_only=True)
                    ev = getattr(hdr, "eval", None)
                    ds_n = str(getattr(getattr(ev, "dataset", None), "name", "") or "").lower()
                    t_n = str(getattr(ev, "task", "") or "").lower()
                except Exception:
                    return None
                for key_text in (ds_n, t_n):
                    if not key_text:
                        continue
                    if "humaneval" in key_text:
                        return "humaneval_rush"
                    if "apps_comp" in key_text:
                        return "apps_competition"
                    if "aime25" in key_text or "aime2025" in key_text or "aime_2025" in key_text:
                        return "aime2025"
                    if "aime26" in key_text or "aime2026" in key_text or "aime_2026" in key_text:
                        return "aime2026"
                    if "gpqa" in key_text:
                        return "gpqa_diamond"
                    if "mmlu_pro" in key_text or "mmlu-pro" in key_text:
                        return "mmlu_pro"
                    if "bfcl" in key_text:
                        return "bfcl_smoke" if "smoke" in key_text else "bfcl_v3"
                    if "ifeval" in key_text:
                        return "ifeval"
                    if "bbeh" in key_text:
                        return "bbeh_extra_hard"
                    if "livebench" in key_text:
                        return "livebench"
                    if "musr_murder" in key_text:
                        return "musr_murder_mysteries"
                    if "musr_object" in key_text:
                        return "musr_object_placements"
                    if "musr_team" in key_text:
                        return "musr_team_allocation"
                return None

            def _poll_eval_progress() -> None:
                last_n = -1
                ef_to_bid: dict[Path, str | None] = {}
                last_stage_counts: dict[str, int] = {}
                group_buckets: dict[str, tuple[str, list[str], int]] = {}
                for sp in specs:
                    sid = sp["id"]
                    if sid in ("aime2025", "aime2026"):
                        rep, bkey = "aime2025", "aime"
                    elif sid.startswith("musr_"):
                        rep, bkey = "musr_murder_mysteries", "musr"
                    else:
                        rep, bkey = sid, sid
                    if bkey not in group_buckets:
                        group_buckets[bkey] = (rep, [sid], int(sp["n_target"]))
                    else:
                        _rep, sids, tot_b = group_buckets[bkey]
                        sids.append(sid)
                        group_buckets[bkey] = (_rep, sids, tot_b + int(sp["n_target"]))

                while not stop_poll.wait(3.0):
                    try:
                        n_done = 0
                        counts_by_bid: dict[str, int] = defaultdict(int)
                        for ef in log_dir.glob("*.eval"):
                            ef_res = ef.resolve()
                            if ef_res in existing_evals:
                                continue
                            if not zipfile.is_zipfile(ef):
                                continue
                            with zipfile.ZipFile(ef, "r") as zf:
                                cnt = sum(1 for nm in zf.namelist() if nm.startswith("samples/") and nm.endswith(".json"))
                            n_done += cnt
                            bid = ef_to_bid.get(ef_res)
                            if bid is None:
                                bid = _classify_eval_bid(ef)
                                ef_to_bid[ef_res] = bid
                            if bid:
                                counts_by_bid[bid] += cnt
                        for _bkey, (rep_pillar, sids, g_tot) in group_buckets.items():
                            g_comp = sum(counts_by_bid.get(s, 0) for s in sids)
                            if g_comp > last_stage_counts.get(rep_pillar, -1) and (g_comp > 0 or rep_pillar in counts_by_bid):
                                last_stage_counts[rep_pillar] = g_comp
                                shown = min(g_comp, g_tot)
                                emitter.emit(
                                    "iq_standard",
                                    status="running",
                                    pillar=rep_pillar,
                                    completed=shown,
                                    total=g_tot,
                                    message=f"{shown}/{g_tot} samples written",
                                )
                        if n_done > last_n:
                            last_n = n_done
                            emitter.emit(
                                "iq_standard",
                                status="running",
                                pillar="active",
                                completed=min(n_done, total_target_items),
                                total=total_target_items,
                                message=f"{n_done}/{total_target_items} samples written",
                            )
                    except Exception:
                        pass

            poll_thread = None
            if args.progress_file:
                poll_thread = threading.Thread(target=_poll_eval_progress, daemon=True)
                poll_thread.start()

            try:
                # Stage A: Run Rush tasks solo so HumanEval Rush wall-clock is completely uncontended
                rush_specs = [s for s in specs if s.get("is_rush")]
                other_specs = [s for s in specs if not s.get("is_rush")]

                for spec in rush_specs:
                    bid = spec["id"]
                    print(f"\n>>> [Stage A · {bid}] Running {spec['name']} solo (c={eff_concurrency}) ...", flush=True)
                    emitter.emit("iq_standard", status="running", pillar=bid, completed=0, total=total_target_items, message=f"Stage A: {bid}")
                    t0 = time.monotonic()
                    eval_kwargs: dict[str, Any] = {
                        "model": model_obj,
                        "display": "none",
                        "log_dir": str(log_dir),
                        "max_samples": eff_concurrency,
                        "max_connections": eff_concurrency,
                        "max_sandboxes": min(eff_concurrency, 64),
                        "epochs": 1,
                        "fail_on_error": False,
                        "retry_on_error": 2,
                    }
                    logs = inspect_eval(spec["task"], **eval_kwargs)
                    record_result(spec, logs[0], round(time.monotonic() - t0, 2))

                # Stage B: Pipeline all remaining tasks concurrently so GPU slots stay 100% saturated (no tail idle!)
                if other_specs:
                    if args.serial or len(other_specs) == 1:
                        for spec in other_specs:
                            bid = spec["id"]
                            print(f"\n>>> [{bid}] Running {spec['name']} (c={eff_concurrency}) ...", flush=True)
                            t0 = time.monotonic()
                            eval_kwargs = {
                                "model": model_obj,
                                "display": "none",
                                "log_dir": str(log_dir),
                                "max_samples": eff_concurrency,
                                "max_connections": eff_concurrency,
                                "max_sandboxes": min(eff_concurrency, 64),
                                "epochs": 1,
                                "fail_on_error": False,
                                "retry_on_error": 2,
                            }
                            logs = inspect_eval(spec["task"], **eval_kwargs)
                            record_result(spec, logs[0], round(time.monotonic() - t0, 2))
                    else:
                        print(
                            f"\n>>> [Stage B · Pipelined] Running {len(other_specs)} benchmarks concurrently "
                            f"(c={eff_concurrency}, max_tasks={len(other_specs)}): "
                            f"{', '.join(s['id'] + '(' + str(s['n_target']) + ')' for s in other_specs)} ...",
                            flush=True,
                        )
                        t0 = time.monotonic()
                        stage_kwargs: dict[str, Any] = {
                            "model": model_obj,
                            "display": "none",
                            "log_dir": str(log_dir),
                            "max_tasks": len(other_specs),
                            "max_samples": eff_concurrency,
                            "max_connections": eff_concurrency,
                            "max_sandboxes": min(eff_concurrency, 64),
                            "epochs": 1,
                            "fail_on_error": False,
                            "retry_on_error": 2,
                        }
                        logs = inspect_eval([s["task"] for s in other_specs], **stage_kwargs)
                        stage_wall = round(time.monotonic() - t0, 2)
                        for spec, log in _match_eval_logs_to_specs(other_specs, logs):
                            record_result(spec, log, stage_wall, pipelined=True)
            finally:
                stop_poll.set()
                if poll_thread is not None:
                    poll_thread.join(timeout=2.0)

        active_u = _merge_intervals_seconds(active_intervals_all) if active_intervals_all else 0.0
        total_wall = round(active_u, 2) if active_u > 0 else round(time.monotonic() - suite_t0, 2)
        finished_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Compute pillar-level scores and gate composite_index on FULL canonical tier completeness (never --only or altered sample counts!)
    _canonical_overrides = {
        "apps_n": 30, "mmlu_n": 200, "bfcl_n": 256, "ifeval_n": 200,
    }
    _tier_overrides_changed: list[str] = []
    if args.tier == "fast":
        if args.bbeh_n is not None and args.bbeh_n != 115:
            _tier_overrides_changed.append(f"bbeh_n={args.bbeh_n}")
        if args.livebench_n is not None and args.livebench_n != 100:
            _tier_overrides_changed.append(f"livebench_n={args.livebench_n}")
    elif args.tier == "2":
        if args.bbeh_n is not None and args.bbeh_n != 230:
            _tier_overrides_changed.append(f"bbeh_n={args.bbeh_n}")
        if args.livebench_n is not None and args.livebench_n != 150:
            _tier_overrides_changed.append(f"livebench_n={args.livebench_n}")
        if args.musr_n is not None and args.musr_n != 150:
            _tier_overrides_changed.append(f"musr_n={args.musr_n}")
    if args.tier in ("1", "2"):
        for _k, _exp in _canonical_overrides.items():
            if getattr(args, _k, _exp) != _exp:
                _tier_overrides_changed.append(f"{_k}={getattr(args, _k)}")

    if args.only:
        requested_pillars = sorted({s.get("pillar_group") or s["id"] for s in specs})
        requested_components: dict[str, list[str]] = defaultdict(list)
        for s in specs:
            requested_components[s.get("pillar_group") or s["id"]].append(s["id"])
        pillars, _, sub_status, sub_reasons = _summarize_suite(
            benchmark_rows, requested_pillars, expected_components=requested_components
        )
        composite = None
        if sub_status == "complete":
            suite_status = "partial_complete"
            incomplete_reasons = [f"partial: --only filter applied ({args.only})"]
        else:
            suite_status = "incomplete"
            incomplete_reasons = [f"partial: --only filter applied ({args.only})", *sub_reasons]
    elif _tier_overrides_changed:
        pillars, _, sub_status, sub_reasons = _summarize_suite(
            benchmark_rows, expected_pillars, expected_components=expected_components
        )
        composite = None
        override_note = f"custom sample counts: {', '.join(_tier_overrides_changed)}"
        if sub_status == "complete":
            suite_status = "partial_complete"
            incomplete_reasons = [override_note]
        else:
            suite_status = "incomplete"
            incomplete_reasons = [override_note, *sub_reasons]
    else:
        pillars, composite, suite_status, incomplete_reasons = _summarize_suite(
            benchmark_rows, expected_pillars, expected_components=expected_components
        )
    tot_scored = sum(r["n_scored"] for r in benchmark_rows)
    tot_samples = sum(r["n_samples"] for r in benchmark_rows)
    tot_prompt = sum(r["prompt_tokens"] for r in benchmark_rows)
    tot_comp = sum(r["completion_tokens"] for r in benchmark_rows)
    tot_reas = sum(r["reasoning_tokens"] for r in benchmark_rows)
    tot_tokens = sum(r["total_tokens"] for r in benchmark_rows)
    tot_leaks = sum(r["dsml_leaks"] for r in benchmark_rows)
    tot_leak_samples = sum(r["dsml_leak_samples"] for r in benchmark_rows)
    tot_empty = sum(r["empty_replies"] for r in benchmark_rows)
    tot_trunc = sum(r["truncations"] for r in benchmark_rows)
    tot_lim = sum(r["token_limit_kills"] for r in benchmark_rows)
    tot_refusals = sum(int(r.get("refusals") or 0) for r in benchmark_rows)
    tot_fallbacks = sum(int(r.get("fallbacks") or 0) for r in benchmark_rows)
    tot_fb_models = sorted({m for r in benchmark_rows for m in (r.get("fallback_models") or []) if m})
    tot_err = sum(r["sample_errors"] for r in benchmark_rows)

    he_row = results_by_id.get("humaneval_rush")
    rush_s = he_row["wall_clock_s"] if he_row else None
    rush_tps = he_row["agg_completion_tps"] if he_row else None
    rush_score = he_row["score_pct"] if he_row else None

    import importlib.metadata

    ia_ver = importlib.metadata.version("inspect-ai")
    ie_ver = importlib.metadata.version("inspect-evals")

    schema_ver = SCHEMA_VERSION_V1 if args.tier in ("0", "1") else SCHEMA_VERSION_V2
    tier_out: int | str = int(args.tier) if args.tier.isdigit() else args.tier
    payload = {
        "schema": schema_ver,
        "id": f"{args.machine}-{args.label}-t{args.tier}",
        "machine_id": args.machine,
        "date": finished_iso[:10],
        "started_at": started_iso,
        "finished_at": finished_iso,
        "tier": tier_out,
        "seed": FIXED_SEED,
        "model": args.model,
        "label": args.label,
        "pack": args.pack or args.label,
        "engine": args.engine or "local-openai",
        "effort": args.effort,
        "harness": f"inspect_ai {ia_ver} + inspect_evals {ie_ver}",
        "serving_config": (
            {"source": "from_eval_dir", "sandbox": None, "provider": provider_used, "auth_mode": auth_mode_used, "transport": transport_used}
            if args.from_eval_dir
            else {
                "provider": provider_used,
                "auth_mode": auth_mode_used,
                "transport": transport_used,
                "concurrency": eff_concurrency,
                "temperature": args.temperature if args.temperature is not None else "server-default",
                "top_p": args.top_p if args.top_p is not None else "server-default",
                "max_tokens": args.max_tokens,
                "timeout_s": args.timeout,
                "stream": not args.no_stream,
                "stream_idle_timeout_s": eff_stream_idle_timeout,
                "effort_requested": args.effort,
                "effort_sent": effort_sent,
                "sandbox": args.sandbox,
                "pipelined": (not args.serial) and len([s for s in specs if not s.get("is_rush")]) > 1,
            }
        ),
        "summary": {
            "suite_status": suite_status,
            "incomplete_reasons": incomplete_reasons,
            "composite_index": composite,
            "n_pillars": len(pillars),
            "expected_pillars": len(expected_pillars),
            "n_samples": tot_samples,
            "n_scored": tot_scored,
            "humaneval_rush_score_pct": rush_score,
            "humaneval_rush_wall_s": rush_s,
            "humaneval_rush_tps": rush_tps,
            "wall_clock_s": total_wall,
            "overall_comp_tps": (
                round(tot_comp / total_wall, 1)
                if total_wall > 0 and benchmark_rows and all(r.get("has_model_usage", True) for r in benchmark_rows)
                else None
            ),
            "prompt_tokens": tot_prompt,
            "completion_tokens": tot_comp,
            "reasoning_tokens": tot_reas,
            "avg_completion_tokens": round(tot_comp / max(tot_samples, 1), 1),
            "total_tokens": tot_tokens,
            "dsml_leaks": tot_leaks,
            "dsml_leak_samples": tot_leak_samples,
            "dsml_leak_rate_pct": round(100.0 * tot_leak_samples / max(tot_samples, 1), 3),
            "empty_replies": tot_empty,
            "truncations": tot_trunc,
            "token_limit_kills": tot_lim,
            "refusals": tot_refusals,
            "fallbacks": tot_fallbacks,
            "fallback_models": tot_fb_models,
            "sample_errors": tot_err,
        },
        "pillars": pillars,
        "benchmarks": benchmark_rows,
        "truncation_forensics": forensics_by_id,
        "notes": args.notes,
    }

    text = json.dumps(_sanitize_privacy(payload), indent=2, allow_nan=False) + "\n"
    out_path.write_text(text, encoding="utf-8")

    print("\n================ SUMMARY ================")
    print(f"Composite Intelligence Index (Tier {args.tier}): {composite} / 100 across {len(pillars)} pillars ({tot_scored} scored / {tot_samples} items)")
    if rush_s is not None:
        rush_tps_s = f"{rush_tps:.1f} comp tok/s" if rush_tps is not None else "n/a comp tok/s"
        print(f"HumanEval-164 Rush: {rush_score}% in {rush_s:.1f}s ({rush_tps_s})")
    print(
        f"Total Wall: {total_wall/60:.2f} min | Tokens: {tot_tokens:,} ({tot_comp:,} comp @ {payload['summary']['overall_comp_tps']} tok/s) | "
        f"DSML leaks: {tot_leaks} | Empty: {tot_empty} | Truncated: {tot_trunc} | TokenLimit: {tot_lim} | Errors: {tot_err}"
    )
    print(f"Wrote: {out_path}")

    emitter.emit(
        "iq_standard",
        status="done" if suite_status in ("complete", "partial_complete") else "failed",
        pillar="summary",
        completed=tot_scored,
        total=total_target_items,
        score_pct=composite,
        tps=payload["summary"]["overall_comp_tps"],
        leaks=tot_leaks,
        errors=tot_err,
        message=f"status={suite_status} composite={composite}",
    )
    if suite_status not in ("complete", "partial_complete"):
        print(f"ERROR: Suite incomplete ({len(incomplete_reasons)} issue(s)): {'; '.join(incomplete_reasons)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
