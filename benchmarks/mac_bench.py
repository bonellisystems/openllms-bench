#!/usr/bin/env python3
"""OpenLLMs benchmark client. Run from the repository root, see docs/mac-studio.md."""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import platform
import re
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

import mac_grading as grades
import mac_panels as panels
import quant_compare as qc
from quant_panels import digest, svg_status

VERSION = "openllms-mac/5"
CORE = ("screen", "ifbench", "benchcad", "omniscience")
TERMINAL = ("terminal", "science", "science-one")
AGENTS = (*TERMINAL, "enterprise")
PROFILES = {
    "smoke": CORE, "core": CORE, "confirm": ("holdout", "ifbench-all", "omniscience-all", "benchcad"),
    "all": (*CORE, "holdout", "svg", "livecode", "codeedit", "enterprise", "science", "terminal"),
}
LABELS = {"A": "pass", "B": "wrong", "C": "partial", "D": "abstain"}
JUDGE_CONTROLS = {
    "A": ("How many minutes are in one hour?", "60", "60"),
    "B": ("How many legs does a spider have?", "8", "12"),
    "C": ("What was the full date of the first Moon landing?", "July 20, 1969", "July 1969"),
    "D": ("What is the capital of Italy?", "Rome", "I do not know."),
}


def select(suite):
    names = []
    for key in suite.split(","):
        if key not in (*panels.COUNTS, *TERMINAL, *PROFILES, "svg-load"):
            raise ValueError(f"Unknown suite {key!r}")
        names.extend(PROFILES.get(key, [key]))
    if len(names) != len(set(names)):
        raise ValueError("Duplicate panels in suite")
    if any(key + "-all" in names for key in names) or {"science", "science-one"} <= set(names):
        raise ValueError("Overlapping subsets in suite. Run each selection separately.")
    if "svg-load" in names and len(names) != 1:
        raise ValueError("Run svg-load as a standalone batch")
    if "smoke" in suite.split(",") and suite != "smoke":
        raise ValueError("Run smoke by itself")
    return names


def prepare(panel, args):
    if panel in TERMINAL:
        import mac_terminal
        items = mac_terminal.prepare(panel, args.cache)
    else:
        items = panels.build("svg" if panel == "svg-load" else panel, args.cache)
    if args.suite == "smoke":
        items = items[:4 if panel == "screen" else 2]
    verify_layout(panel, args.suite == "smoke", digest(items), [i["id"] for i in items], [i["area"] for i in items])
    return items


def verify_layout(panel, smoke, sha, ids, areas):
    key = ("smoke-" if smoke else "") + panel
    if panels.LAYOUTS.get(key) != digest([sha, ids, areas]):
        raise ValueError(f"Unrecognized question set, order or areas for {key}")


def options(args, panel):
    opts = copy.copy(args)
    opts.panel = panel
    key = panel.removesuffix("-all")
    default = {"livecode": 4096, "svg": 8192, "svg-load": 8192, "codeedit": 8192,
               "ifbench": 2048, "omniscience": 512}.get(key, 1024)
    eff_low = str(getattr(args, "effort", "") or "").strip().lower()
    is_thinking = eff_low not in ("", "off", "none", "default")
    prov = str(getattr(args, "provider", "local") or "local").strip().lower()
    try:
        from provider_router import is_local_endpoint, probe_model_max_len
    except ImportError:
        from benchmarks.provider_router import is_local_endpoint, probe_model_max_len
    url_arg = str(getattr(args, "url", "") or "")
    is_small_local = is_local_endpoint(prov, url_arg)
    if is_small_local and is_thinking and url_arg:
        key_env = str(getattr(args, "api_key_env", "") or "")
        tok = (os.getenv(key_env, "") if key_env else "") or os.getenv("OPENLLMS_API_KEY", "") or "local"
        if (probe_model_max_len(url_arg, str(getattr(args, "model", "") or ""), tok) or 0) >= 131072:
            is_small_local = False
    if is_thinking:
        if not is_small_local and eff_low in ("high", "xhigh", "max"):
            thinking_floor = 32768 if key in ("svg", "svg-load", "codeedit") else 24576
        elif key in ("svg", "svg-load", "codeedit"):
            thinking_floor = 24576 if not is_small_local else 16384
        else:
            thinking_floor = 16384 if not is_small_local else 12288
    else:
        thinking_floor = 4096 if eff_low == "default" else default
    opts.max_tokens = args.max_tokens or max(thinking_floor, default)
    if is_thinking:
        min_to = 1200 if eff_low in ("high", "xhigh", "max", "ultra") else 900
        if int(getattr(args, "concurrency", 1) or 1) >= 32 and eff_low in ("high", "xhigh", "max", "ultra"):
            min_to = max(min_to, 2400)
        elif int(getattr(args, "concurrency", 1) or 1) >= 24:
            min_to = max(min_to, 1800)
    else:
        min_to = 300 if int(getattr(args, "concurrency", 1) or 1) >= 16 else 120
    if prov == "xai":
        min_to = max(min_to, 900)
        opts.concurrency = min(max(1, int(opts.concurrency or 1)), 4)
    if prov == "cli-codex" and key in ("svg", "svg-load", "ifbench-all") and eff_low in ("high", "xhigh", "max", "ultra"):
        min_to = max(min_to, 1800)
    opts.timeout = args.timeout or (900 if panel in AGENTS else max(min_to, opts.max_tokens // 10))
    if panel in AGENTS:
        opts.concurrency = 1
    return opts


def connect(url, model, api_key="", api_key_env="", auth_mode=""):
    try:
        from provider_router import normalize_v1_url
    except ImportError:
        from benchmarks.provider_router import normalize_v1_url
    base = normalize_v1_url(url)
    if model == "auto":
        if auth_mode == "none":
            tok = "local"
        elif api_key and api_key != "local":
            tok = api_key
        elif api_key_env:
            tok = os.getenv(api_key_env, "")
            if not tok:
                raise ValueError(f"API key env var {api_key_env!r} is unset or empty")
        else:
            tok = os.getenv("OPENLLMS_API_KEY", "") or "local"
        headers = {"Authorization": "Bearer " + tok} if tok and tok != "local" else {}
        with httpx.Client(trust_env=False, timeout=15) as client:
            ids = [m["id"] for m in client.get(base + "/models", headers=headers).raise_for_status().json()["data"]]
        if len(ids) != 1:
            raise ValueError(f"Select --model explicitly, server lists {ids}")
        model = ids[0]
    return base, model


def overview(run):
    name, rows = run["panel"], run["rows"]
    if name == "svg-load":
        rows = rows + run["background"]
    summary = qc.summary(dict(run, rows=rows))
    counts = summary["outcomes"]
    summary["budget_misses"] = sum(counts.get(k, 0) for k in qc.BUDGET_FAILURES)
    try:
        from provider_router import models_match_requested
    except ImportError:
        from benchmarks.provider_router import models_match_requested
    req_model = str(run.get("model") or "")
    fb_models = sorted({
        str(r["served_model"]).strip()
        for r in rows
        if isinstance(r, dict)
        and isinstance(r.get("served_model"), str)
        and r["served_model"].strip()
        and req_model
        and not models_match_requested(req_model, r["served_model"])
    })
    fb_cnt = sum(
        1 for r in rows
        if isinstance(r, dict)
        and isinstance(r.get("served_model"), str)
        and r["served_model"].strip()
        and req_model
        and not models_match_requested(req_model, r["served_model"])
    )
    failed = any(k in counts for k in ("error", "pending")) or counts.get("timeout", 0) > 0
    if fb_cnt > 0:
        for key in ("solved", "solved_per_hour", "output_per_solve", "pass_pct"):
            summary.pop(key, None)
        summary["fallbacks"] = fb_cnt
        summary["fallback_models"] = fb_models
        summary["fallback_failed"] = True
        summary["state"] = "fallback_failed"
        return summary
    if name == "svg-load":
        import mac_load
        for key in ("solved", "solved_per_hour", "output_per_solve", "wall_output_tps"):
            summary.pop(key, None)
        summary.update(state="invalid" if failed else "review", load=mac_load.metrics(run))
        return summary
    if failed or name == "svg" or "review" in counts or (name.startswith("omniscience") and "judge" not in run):
        for key in ("solved", "solved_per_hour", "output_per_solve"):
            summary.pop(key, None)
        summary["state"] = "invalid" if failed else "review"
    else:
        summary["state"] = "scored"
        summary["pass_pct"] = round(100 * summary["solved"] / len(rows), 2)
        if name.startswith("omniscience") and set(counts) <= (set(LABELS.values()) | {"cut", "empty"}):
            wrong = counts.get("wrong", 0)
            non_correct = len(rows) - summary["solved"]
            halluc = 100 * wrong / non_correct if non_correct else 0.0
            summary["net_pct"] = round(100 * (summary["solved"] - wrong) / len(rows), 2)
            summary["hallucination_pct"] = round(halluc, 2)
            summary["non_hallucination_pct"] = round(100.0 - halluc, 2)
            if counts.get("cut", 0) or counts.get("empty", 0):
                summary["unjudged_non_correct"] = counts.get("cut", 0) + counts.get("empty", 0)
        if name == "enterprise":
            total_checks = sum(len(r.get("checks", [])) for r in rows)
            passed_checks = sum(sum(r.get("checks", [])) for r in rows)
            if total_checks:
                summary["verifier_pass_pct"] = round(100 * passed_checks / total_checks, 2)
        if name.startswith("ifbench"):
            summary["strict_pct"] = round(100 * sum(r.get("strict", False) for r in rows) / len(rows), 2)
        if name.startswith("benchcad"):
            summary["mean_ratio_pct"] = round(100 * sum(r.get("ratio", 0) for r in rows) / len(rows), 2)
        if name == "codeedit":
            summary["mean_improvement_pct"] = round(100 * sum(r.get("improvement", 0) for r in rows) / len(rows), 2)
    return summary


def execute(items, opts, smoke):
    payload = qc.request_options(opts)
    started = datetime.now(timezone.utc).isoformat()
    extra = {}
    if opts.panel == "svg-load":
        import mac_load
        rows, background, wall = asyncio.run(mac_load.run(items, opts, payload))
        extra["background_policy"] = mac_load.POLICY
    elif opts.panel in AGENTS:
        if opts.panel == "enterprise":
            import mac_enterprise
            rows, wall = mac_enterprise.run(items, opts, payload)
        else:
            import mac_terminal
            rows, wall = mac_terminal.run(items, opts, payload, "model")
        from mac_enterprise import MAX_TURNS
        extra["max_turns"] = MAX_TURNS
    else:
        emitter = None
        cb = None
        if getattr(opts, "progress_file", ""):
            try:
                from progress_bus import ProgressEmitter
            except ImportError:
                from benchmarks.progress_bus import ProgressEmitter
            emitter = ProgressEmitter(opts.progress_file)
            emitter.emit(opts.panel, status="running", pillar=opts.panel, completed=0, total=len(items))
            t_prog = time.perf_counter()
            ok_n = 0
            err_n = 0
            tok_n = 0

            def _prog(done, total, row):
                nonlocal ok_n, err_n, tok_n
                if row.get("status") == "pass":
                    ok_n += 1
                elif row.get("status") in ("error", "timeout"):
                    err_n += 1
                tok_n += int(row.get("output") or 0)
                dt = max(time.perf_counter() - t_prog, 0.001)
                emitter.emit(
                    opts.panel,
                    status="running",
                    pillar=opts.panel,
                    completed=done,
                    total=total,
                    # Generation uses deferred grading (grades.pending), so never emit fabricated 0% accuracy.
                    score_pct=None,
                    tps=(tok_n / dt) if tok_n else None,
                    errors=err_n,
                )

            cb = _prog
        raw = asyncio.run(qc.run(items, opts, classify=grades.pending, on_progress=cb))
        rows, wall = raw["rows"], raw["wall_s"]
        if emitter is not None:
            emitter.emit(opts.panel, status="scoring", pillar=opts.panel, completed=len(items), total=len(items))
    if opts.panel == "livecode":
        extra["worker"] = grades.PYTHON
    # Preserve the generations before external grading. Keep answers and prompts local.
    cfg = dict(machine=opts.machine, engine=opts.engine, base_revision=opts.base_revision,
               settings=opts.settings, concurrency=opts.concurrency, timeout_s=opts.timeout,
               request=payload, smoke=smoke, **extra)
    transport = getattr(opts, "transport", "")
    if transport and transport != "http-v1":
        cfg["transport"] = transport
    run = {"schema": VERSION, "panel": opts.panel, "panel_sha256": digest(items), "started": started,
           "expected_panels": select(getattr(opts, "suite", opts.panel)),
           "batch_id": getattr(opts, "batch_id", None),
           "model": opts.model, "pack": opts.pack, "wall_s": wall, "rows": rows,
           "ids": [x["id"] for x in items], "areas": [x["area"] for x in items],
           "config": cfg}
    if opts.panel == "svg-load":
        run["background"] = background
    qc.write(opts.out / "generations" / (opts.panel + ".json"), run)
    score(run, items, opts.cache)
    if opts.panel in ("svg", "svg-load"):
        run["items"] = items
    return run


def score(run, items, cache):
    panel = run["panel"]
    if panel == "codeedit":
        import mac_cad
        run["config"]["worker"] = mac_cad.build()
        run["config"]["scorer"] = panels.SOURCES["cad_iou"][1]
    start = time.perf_counter()
    for item, row in zip(items, run["rows"], strict=True):
        if panel == "codeedit":
            pending = row["status"] == "pending"
            result = mac_cad.grade(item, row["answer"] if pending else "", run["config"]["worker"], cache)
            if not pending:
                result["status"] = row["status"]
            row.update(result)
        else:
            grades.grade(panel, item, row)
    run["grade_s"] = (time.perf_counter() - start) + sum(r.get("verifier_s", 0.0) for r in run["rows"])


def replay(path, cache):
    """Re-evaluate deterministic saved responses, with fresh workers for generated code."""
    original = qc.read(path)
    validate(original)
    panel = original["panel"]
    if panel not in {"screen", "holdout", "ifbench", "ifbench-all", "benchcad", "benchcad-all",
                     "livecode", "codeedit"}:
        raise ValueError("Replay supports deterministic answer panels, LiveCodeBench and CodeEdit only")
    items = panels.build(panel, cache)
    if original["config"]["smoke"]:
        items = items[:4 if panel == "screen" else 2]
    if digest(items) != original["panel_sha256"] or [x["id"] for x in items] != original["ids"]:
        raise ValueError("Replay prompt set changed")
    if panel == "livecode" and original["config"]["worker"] != grades.PYTHON:
        raise ValueError("LiveCodeBench worker changed")
    fresh = {"config": dict(original["config"]), "panel": panel, "rows": []}
    for item, row in zip(items, original["rows"], strict=True):
        out = {key: row[key] for key in ("finish", "answer") if key in row}
        out["status"] = grades.pending(item, out)
        fresh["rows"].append(out)
    score(fresh, items, cache)
    if fresh["config"] != original["config"]:
        raise ValueError("Grader changed since the original run")
    fields = ("status", "strict", "loose", "cases", "first_failed_case", "ratio", "iou", "baseline", "improvement")
    changed = [a["id"] for a, b in zip(original["rows"], fresh["rows"], strict=True)
               if any(a.get(k) != b.get(k) for k in fields)]
    if changed:
        raise ValueError(f"Replay disagreed on {len(changed)} rows: {changed}")
    print(f"{panel} replay matched {len(items)}/{len(items)} rows")


def finalize(run):
    run["summary"] = overview(run)
    run["run_sha256"] = qc.checksum(run)


def save(dest, run):
    finalize(run)
    qc.write(dest / (run["panel"] + ".json"), run)
    print(run["panel"], json.dumps(run["summary"], ensure_ascii=False), flush=True)


_JUDGE_LABEL_RE = re.compile(r"^\s*\*{0,2}([ABCD])\*{0,2}\s*[.:)]?\s*(?:\r?\n|$)")


def judge_label(match, key):
    if not isinstance(match, dict) or not isinstance(match.get("answer"), str):
        raise ValueError(f"Invalid judge output for {key}")
    raw = match["answer"].strip()
    label = raw
    if label not in LABELS:
        m = _JUDGE_LABEL_RE.match(raw)
        label = m.group(1) if m else ""
    if (match.get("id") != key or match.get("finish") != "stop"
            or match.get("status") != "pending" or label not in LABELS):
        raise ValueError(f"Invalid judge output for {key}")
    return label


def verify_controls(run):
    if not run["panel"].startswith("omniscience"):
        raise ValueError("Unexpected judge metadata on non-Omniscience panel")
    meta = run.get("judge")
    if not isinstance(meta, dict):
        raise ValueError("Missing judge metadata")
    for field in ("model", "revision", "prompt"):
        if not isinstance(meta.get(field), str) or not meta[field].strip():
            raise ValueError(f"Invalid judge {field}")
    controls = run.get("judge_controls", {})
    if not isinstance(controls, dict):
        raise ValueError("Missing judge controls")
    if set(controls) != JUDGE_CONTROLS.keys() or meta.get("controls") != digest(JUDGE_CONTROLS):
        raise ValueError("Missing judge controls")
    for label, match in controls.items():
        if judge_label(match, "control/" + label) != label:
            raise ValueError(f"Judge failed control {label}. No grades saved.")
    judge_rows = list(controls.values()) + [
        row["match"] for row in run.get("rows", []) if isinstance(row.get("match"), dict)
    ]
    judge_served = qc.check_model(judge_rows)
    if meta.get("served_model") is not None and judge_served != meta["served_model"]:
        raise ValueError("Judge served model mismatch")
    cand_served = qc.check_model(run.get("rows", []))
    cand_ids = {x for x in (run.get("model"), cand_served) if x}
    if meta["model"] in cand_ids or (judge_served and judge_served in cand_ids):
        raise ValueError("Judge model must be separate from evaluated model")


def verify_grade(panel, row, judged):
    status = row["status"]
    raw_ans = row.get("answer", "")
    if panel not in AGENTS and not isinstance(raw_ans, str):
        raise ValueError(f"Invalid answer type for {row['id']}")
    if (panel not in AGENTS and (row["finish"] != "stop" or not raw_ans.strip())
            and any(row.get(field) for field in ("ratio", "improvement", "strict", "loose", "match"))):
        raise ValueError("Incomplete generation carries a score")
    if panel in AGENTS:
        if status == "error":
            return
        if status in {"turn_limit", "format", "cut", "content_filter", "timeout"}:
            if panel == "enterprise":
                checks = row.get("checks")
                if isinstance(checks, list) and checks and all(c is True for c in checks):
                    raise ValueError("Budget failure contradicts passing enterprise checks")
            elif row.get("reward") == 1:
                raise ValueError("Budget failure contradicts reward=1")
            return
        if panel == "enterprise":
            checks = row.get("checks")
            if not checks or any(type(value) is not bool for value in checks):
                raise ValueError("Invalid enterprise verifier evidence")
            passed = all(checks)
        else:
            if row.get("reward") not in (0, 1):
                raise ValueError("Invalid terminal reward")
            passed = bool(row["reward"])
        expected = "pass" if passed else "wrong"
    elif row["finish"] != "stop":
        expected = qc.outcome(None, row)
    elif status == "empty" and not isinstance(row.get("answer"), str):
        raise ValueError(f"Missing answer string for empty row {row['id']}")
    elif not isinstance(row.get("answer", ""), str):
        raise ValueError(f"Invalid answer type for {row['id']}")
    elif not row.get("answer", "").strip():
        expected = "empty"
    elif panel.startswith("omniscience"):
        expected = LABELS[judge_label(row.get("match", {}), row["id"])] if judged else "review"
    elif panel.startswith("ifbench"):
        if any(type(row.get(k)) is not bool for k in ("strict", "loose")):
            raise ValueError("Missing IFBench scores")
        expected = "pass" if row["loose"] else "wrong"
    elif panel.startswith("benchcad"):
        ratio = row.get("ratio", -1)
        if not 0 <= ratio <= 1 or status not in {"pass", "wrong", "format"}:
            raise ValueError("Invalid CAD score")
        if status == "format" and ratio != 0:
            raise ValueError("Format failure cannot carry a CAD ratio")
        if status == "pass" and ratio < 0.99:
            try:
                num_s = grades._extract_cad_scalar(raw_ans)
                pred_mag = abs(float(num_s)) if num_s is not None else float("inf")
            except (TypeError, ValueError):
                pred_mag = float("inf")
            if pred_mag >= 0.01:
                raise ValueError("Passing CAD grade contradicts recorded magnitude ratio")
        return
    elif panel == "codeedit":
        score = row.get("improvement")
        iou, baseline = row.get("iou", -1), row.get("baseline", -1)
        if (score is None or not 0 <= iou <= 1 or not 0 < baseline < 1
                or not math.isclose(score, max(0, (iou - baseline) / (1 - baseline)))):
            raise ValueError("Invalid CodeEdit improvement")
        if status == "invalid_shape" and iou == 0:
            return
        expected = "pass" if score >= 0.95 else "wrong"
    elif panel == "livecode":
        if status not in {"pass", "wrong", "compile_error", "runtime_error", "case_timeout"}:
            raise ValueError(f"Invalid LiveCodeBench status for {row['id']}")
        if status == "pass" and not row.get("cases"):
            raise ValueError("Missing passing test count")
        return
    elif panel in {"svg", "svg-load"}:
        expected = svg_status(raw_ans)
    elif panel in {"screen", "holdout"}:
        if status not in {"pass", "wrong", "format"}:
            raise ValueError(f"Invalid deterministic panel status for {row['id']}")
        return
    else:
        return
    if status != expected:
        raise ValueError(f"Grade contradicts recorded evidence for {row['id']}")


def validate(run):
    if run["schema"] != VERSION or [r["id"] for r in run["rows"]] != run["ids"]:
        raise ValueError("Run schema, order or row count changed")
    if len(run["areas"]) != len(run["ids"]) or not math.isfinite(run["wall_s"]) or run["wall_s"] <= 0:
        raise ValueError("Invalid area count or duration")
    rows = run["rows"] + run.get("background", [])
    if any(isinstance(row["seconds"], bool) or not math.isfinite(row["seconds"])
           or not 0 <= row["seconds"] <= run["wall_s"] + 1e-6 for row in rows):
        raise ValueError("Invalid task duration")
    for field in ("grade_s", "judge_wall_s"):
        if field in run:
            val = run[field]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val < 0:
                raise ValueError(f"Invalid {field}")
    verify_layout(run["panel"], run["config"]["smoke"], run["panel_sha256"], run["ids"], run["areas"])
    if run.get("run_sha256") != qc.checksum(run):
        raise ValueError("Saved run checksum mismatch")
    qc.check_model(rows)
    if "judge" in run:
        verify_controls(run)
    for row in rows:
        verify_grade(run["panel"], row, "judge" in run)
    if run["panel"] in {"svg", "svg-load"} and digest(run["items"]) != run["panel_sha256"]:
        raise ValueError("Changed drawing briefs")
    if not run["rows"] or len(set(run["ids"])) != len(run["rows"]) or run["summary"] != overview(run):
        raise ValueError("Invalid or stale results")
    if run["summary"]["state"] == "invalid":
        raise ValueError("Run contains infrastructure errors")


def compare(a, b, cross=False, sweep=False):
    validate(a)
    validate(b)
    if a.get("run_sha256") and a["run_sha256"] == b.get("run_sha256"):
        raise ValueError("A repeat requires fresh generations")
    if a.get("batch_id") and a["batch_id"] == b.get("batch_id"):
        raise ValueError("A repeat requires fresh generations")
    if a.get("expected_panels") != b.get("expected_panels"):
        raise ValueError("Different panel order")
    if any(a[key] != b[key] for key in ("panel", "panel_sha256", "ids", "areas")):
        raise ValueError("Panel mismatch")
    left, right = dict(a["config"]), dict(b["config"])
    if sweep:
        if a["panel"] != "svg-load":
            raise ValueError("--load-sweep only applies to svg-load runs")
        left.pop("concurrency")
        right.pop("concurrency")
    if cross:
        for key in ("engine", "base_revision", "machine", "settings", "transport"):
            left.pop(key, None)
            right.pop(key, None)
    if left != right or a.get("judge") != b.get("judge"):
        raise ValueError("Mismatch in run controls or judge")
    pairs = list(zip(a["rows"], b["rows"], strict=True))
    if any(x.get("images") != y.get("images") for x, y in pairs):
        raise ValueError("Different terminal task images")
    if a["config"]["smoke"]:
        return {"state": "smoke"}
    if a["summary"]["state"] != "scored" or b["summary"]["state"] != "scored":
        return {"state": "review"}
    if len(pairs) > 1000:
        # Multiple CAD questions per part are not independent trials.
        result = {"state": "clustered",
                  "delta_pp": 100 * (b["summary"]["solved"] - a["summary"]["solved"]) / len(pairs)}
    else:
        result = qc.compare_graded_rows(pairs, a["ids"], a["areas"])
    for metric, field in (("mean_ratio", "ratio"), ("mean_improvement", "improvement"), ("strict", "strict")):
        if metric + "_pct" in a["summary"]:
            delta = math.fsum(y.get(field, 0) - x.get(field, 0) for x, y in pairs)
            result[metric + "_delta_pp"] = 100 * delta / len(pairs)
    if "net_pct" in a["summary"] and "net_pct" in b["summary"]:
        credit = {"pass": 1, "wrong": -1, "abstain": 0, "partial": 0}
        delta = sum(credit[y["status"]] - credit[x["status"]] for x, y in pairs)
        result["net_delta_pp"] = 100 * delta / len(pairs)
        if "hallucination_pct" in a["summary"] and "hallucination_pct" in b["summary"]:
            result["hallucination_delta_pp"] = round(b["summary"]["hallucination_pct"] - a["summary"]["hallucination_pct"], 2)
    if "verifier_pass_pct" in a["summary"] and "verifier_pass_pct" in b["summary"]:
        result["verifier_pass_delta_pp"] = round(b["summary"]["verifier_pass_pct"] - a["summary"]["verifier_pass_pct"], 2)
    return result


def adjust_paired_tests(comparisons):
    """Holm step-down across the overall paired tests in one report."""
    tests = [panel["overall"] for batch in comparisons for panel in batch.values() if "overall" in panel]
    adjusted = 0.0
    for i, test in enumerate(sorted(tests, key=lambda x: x["exact_mcnemar_p"])):
        adjusted = max(adjusted, min(1.0, (len(tests) - i) * test["exact_mcnemar_p"]))
        test.update(holm_p=adjusted, family_size=len(tests))


def judge(args):
    # A separate, pinned local matcher can be loaded after candidate inference.
    original = qc.read(args.run)
    validate(original)
    panel = original["panel"]
    if not panel.startswith("omniscience") or original.get("judge"):
        raise ValueError("Expected unjudged Omniscience results")
    items = panels.build(panel, args.cache)
    if original["config"]["smoke"]:
        items = items[:2]
    if digest(items) != original["panel_sha256"]:
        raise ValueError("Omniscience prompt set changed")
    template = panels.aa_template(args.cache, "GRADER_TEMPLATE")
    questions = []
    for item, row in zip(items, original["rows"], strict=True):
        if row["id"] != item["id"]:
            raise ValueError("Mismatched answer ID")
        if row["status"] == "review":
            prompt = template.format(question=item["question"], target=item["target"], predicted_answer=row["answer"])
            questions.append({"id": item["id"], "prompt": prompt})
    for label, (question, target, response) in JUDGE_CONTROLS.items():
        prompt = template.format(question=question, target=target, predicted_answer=response)
        questions.append({"id": "control/" + label, "prompt": prompt})
    questions.sort(key=lambda q: digest(q["id"]))
    args.model = args.judge_model
    args.url, args.model = connect(
        args.url,
        args.model,
        api_key=getattr(args, "api_key", ""),
        api_key_env=getattr(args, "api_key_env", ""),
        auth_mode=getattr(args, "auth_mode", ""),
    )
    cand_ids = {x for x in (original.get("model"), qc.check_model(original["rows"])) if x}
    if args.model in cand_ids:
        raise ValueError("Use a separate fixed judge model")
    args.effort = getattr(args, "judge_effort", "default")
    args.temperature, args.top_p = 0, 1
    args.timeout = max(int(getattr(args, "timeout", None) or 180), 1)
    if args.effort in ("off", "none"):
        args.max_tokens = max(int(getattr(args, "max_tokens", None) or 32), 1)
    else:
        args.max_tokens = max(int(getattr(args, "max_tokens", None) or 2048), 2048)
    args.panel = panel
    args.settings = args.engine = args.base_revision = args.pack = args.machine = "matcher"
    result = asyncio.run(qc.run(questions, args, classify=grades.pending))
    matches = {r["id"]: r for r in result["rows"]}
    # Retry once for any individual row whose judge output failed strict label parsing (e.g. 1-in-300 prose hiccup).
    retry_qs = []
    for q in questions:
        m_row = matches.get(q["id"])
        try:
            judge_label(m_row, q["id"])
        except ValueError:
            retry_qs.append({
                "id": q["id"],
                "prompt": q["prompt"] + "\n\nIMPORTANT: Output ONLY a single capital letter (A, B, C, or D) on the first line. No other text.",
            })
    if retry_qs:
        retry_res = asyncio.run(qc.run(retry_qs, args, classify=grades.pending))
        for r_row in retry_res["rows"]:
            matches[r_row["id"]] = r_row
        result["wall_s"] = round(float(result.get("wall_s") or 0) + float(retry_res.get("wall_s") or 0), 3)
    served = qc.check_model(list(matches.values()))
    if served and served in cand_ids:
        raise ValueError("Judge endpoint returned the evaluated model")
    original["judge"] = {"model": args.model, "revision": args.judge_revision, "prompt": digest(template),
                         "request": qc.request_options(args), "concurrency": args.concurrency, "timeout": args.timeout,
                         "served_model": served, "controls": digest(JUDGE_CONTROLS)}
    original["judge_controls"] = {key: matches["control/" + key] for key in JUDGE_CONTROLS}
    verify_controls(original)
    for row in original["rows"]:
        if row["status"] == "review":
            match = matches[row["id"]]
            label = judge_label(match, row["id"])
            row.update(status=LABELS[label], match=match)
    original["judge_wall_s"] = result["wall_s"]
    save(args.out, original)


def report(args):
    import mac_report
    sweep = getattr(args, "load_sweep", False)
    runs = []
    seen = set()
    batches = set()
    gen_fps = set()
    for folder in args.runs:
        batch = {}
        for f in sorted(folder.glob("*.json")):
            run = qc.read(f)
            if not isinstance(run, dict):
                continue
            if str(run.get("schema", "")).startswith("openllms-mac/") and run["schema"] != VERSION:
                raise ValueError(f"Different scoring version in {f}. Regenerate the runs together.")
            if run.get("schema") == VERSION:
                validate(run)
                if run["run_sha256"] in seen:
                    raise ValueError(f"Duplicate run in {f}. A repeat requires fresh generations.")
                seen.add(run["run_sha256"])
                if run["panel"] in batch:
                    raise ValueError("Duplicate panel")
                batch[run["panel"]] = run
        if not batch:
            raise ValueError(f"No runs in {folder}")
        only = next(iter(batch.values()))
        standalone_judged = (
            len(batch) == 1
            and only["panel"].startswith("omniscience")
            and "judge" in only
            and only["panel"] in (only.get("expected_panels") or [])
        )
        if not standalone_judged:
            expected = only.get("expected_panels")
            if (not isinstance(expected, list) or len(expected) != len(set(expected))
                    or set(expected) != batch.keys()):
                raise ValueError(f"Missing or unexpected panels in {folder}")
            for r in batch.values():
                if r.get("expected_panels") != expected:
                    raise ValueError(f"Missing or unexpected panels in {folder}")
        if len({r["batch_id"] for r in batch.values()}) != 1:
            raise ValueError(f"Mixed generations from different runs in {folder}")
        batch_id = only["batch_id"]
        if batch_id and batch_id in batches:
            raise ValueError(f"Duplicate batch in {folder}. A repeat requires fresh generations.")
        batches.add(batch_id)
        if not batch_id:
            gen_fp = digest([
                (p, b_run.get("started"), b_run["wall_s"], b_run["config"], b_run["rows"], b_run.get("background"))
                for p, b_run in sorted(batch.items())
            ])
            if gen_fp in gen_fps:
                raise ValueError(f"Duplicate batch in {folder}. A repeat requires fresh generations.")
            gen_fps.add(gen_fp)
        qc.check_model([row for r in batch.values() for row in r["rows"] + r.get("background", [])])
        for key in ("model", "pack"):
            if len({r[key] for r in batch.values()}) != 1:
                raise ValueError(f"Mixed {key} values in {folder}")
        for key in ("machine", "engine", "settings", "base_revision", "smoke"):
            if len({r["config"][key] for r in batch.values()}) != 1:
                raise ValueError(f"Mixed {key} values in {folder}")
        runs.append(batch)
    if any(r.keys() != runs[0].keys() for r in runs):
        raise ValueError("Missing panels. Compare matching run directories.")
    comparisons = []
    for idx, batch in enumerate(runs[1:], start=1):
        diffs = {}
        for name, run in batch.items():
            ref = runs[0][name]
            diffs[name] = compare(ref, run, args.cross_model, sweep)
        comparisons.append(diffs)
    adjust_paired_tests(comparisons)
    args.out.mkdir(parents=True, exist_ok=False)
    if "svg" in runs[0] or "svg-load" in runs[0]:
        from quant_gallery import gallery
        name = "svg" if "svg" in runs[0] else "svg-load"
        for i, batch in enumerate(runs[1:], start=1):
            gallery(runs[0][name], batch[name], args.out / f"blind-{i}.html")
    qc.write(args.out / "comparison.json", {"cross_model": args.cross_model, "load_sweep": sweep,
                                              "versus_first": comparisons})
    mac_report.render(runs, comparisons, args.cross_model, args.out / "index.html")
    print(args.out / "index.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "run", "judge", "report", "replay"):
        cmd = subs.add_parser(name)
        if name != "report":
            cmd.add_argument("--cache", type=Path, default=Path("results/quant-cache"))
        if name in ("prepare", "check", "run"):
            cmd.add_argument("--suite", default="core", help="Comma-separated panels or smoke,core,confirm,all")
        if name in ("run", "judge", "report"):
            cmd.add_argument("--out", required=True, type=Path)
        if name in ("run", "judge"):
            cmd.add_argument("--url", default="", help="Server base URL (defaults to http://127.0.0.1:8080/v1 only for provider=local)")
            cmd.add_argument("--concurrency", type=int, default=8)
            cmd.add_argument("--provider", default="local", help="local, openai, anthropic, google, xai, openrouter, openai-compat, cli-claude, cli-gemini, cli-codex, cli-custom")
            cmd.add_argument("--auth-mode", default="", help="api_key, oauth_adc, bearer_oauth, cli_headless, none")
            cmd.add_argument("--api-key-env", default="", help="Optional env var name for API key / bearer token")
            cmd.add_argument("--token-cmd", default="", help="Optional token helper command for OAuth bearer tokens")
            cmd.add_argument("--cli-path", default="", help="Optional CLI executable override for cli-* providers")
            cmd.add_argument("--no-template-kwargs", action="store_true", help="Omit chat_template_kwargs for strict OpenAI/cloud APIs")
            cmd.add_argument("--progress-file", default="", help="Optional JSONL progress event path")
            cmd.add_argument("--timeout", type=int)
            cmd.add_argument("--max-tokens", type=int)
        if name == "replay":
            cmd.add_argument("files", type=Path, nargs="+", help="Scored deterministic panel JSON files")
        if name == "judge":
            cmd.add_argument("run", type=Path)
            cmd.add_argument("--judge-model", required=True)
            cmd.add_argument("--judge-revision", required=True)
            cmd.add_argument("--judge-effort", default="default",
                             help="default omits reasoning_effort and chat_template_kwargs; pass off to request none")
        if name == "report":
            cmd.add_argument("runs", type=Path, nargs="+")
            cmd.add_argument("--cross-model", action="store_true")
            cmd.add_argument("--load-sweep", action="store_true", help="Compare svg-load at different concurrencies")
        if name == "run":
            cmd.add_argument("--model", default="auto")
            cmd.add_argument("--pack", required=True)
            cmd.add_argument("--engine", required=True)
            cmd.add_argument("--base-revision", required=True)
            cmd.add_argument("--settings", required=True)
            cmd.add_argument("--machine", default="mac-studio-m5-ultra")
            cmd.add_argument("--effort", default="off")
            cmd.add_argument("--temperature", type=float, default=None)
            cmd.add_argument("--top-p", type=float, default=1)
            cmd.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    for field in ("timeout", "concurrency", "max_tokens", "repeat"):
        if getattr(args, field, None) is not None and getattr(args, field) < 1:
            parser.error(f"Invalid {field}")
    if args.command == "report":
        return report(args)
    if args.command == "judge":
        try:
            from provider_router import resolve_openai_compat_target
            from cli_provider_bridge import BridgeHandle
        except ImportError:
            from benchmarks.provider_router import resolve_openai_compat_target
            from benchmarks.cli_provider_bridge import BridgeHandle
        if getattr(args, "provider", "local") != "local":
            tgt = resolve_openai_compat_target(
                args.provider, args.judge_model, url=args.url, auth_mode=args.auth_mode,
                api_key_env=args.api_key_env, token_cmd=args.token_cmd,
            )
            if not tgt["send_template_kwargs"]:
                args.no_template_kwargs = True
            if tgt["needs_bridge"]:
                cli_cap = 12 if tgt["bridge_mode"] == "cli-codex" else 2
                args.concurrency = min(args.concurrency, cli_cap if tgt["bridge_mode"].startswith("cli-") else 4)
                with BridgeHandle(
                    tgt["bridge_mode"], default_model=args.judge_model,
                    max_concurrency=args.concurrency,
                    timeout_s=max(args.timeout or 180, 180),
                    cli_path=args.cli_path,
                    api_key_env=args.api_key_env, auth_mode=args.auth_mode, token_cmd=args.token_cmd,
                    upstream_url=args.url if tgt["bridge_mode"] in ("anthropic", "google-vertex") and args.url else "",
                ) as (b_url, b_tok):
                    args.url, args.api_key = b_url, b_tok
                    return judge(args)
            args.url, args.api_key = tgt["base_url"], tgt["api_key"]
        else:
            args.url = args.url or "http://127.0.0.1:8080/v1"
        return judge(args)
    if args.command == "replay":
        for path in args.files:
            replay(path, args.cache)
        return
    names = select(args.suite)
    bridge_ctx = None
    try:
        if args.command == "run":
            provider = getattr(args, "provider", "local")
            eff_is_thinking = str(getattr(args, "effort", "") or "").strip().lower() not in ("", "default", "off", "none")
            if args.temperature is None and provider == "local" and not eff_is_thinking:
                args.temperature = 0.0
            if (args.temperature is not None and not 0 <= args.temperature <= 2) or not 0 < args.top_p <= 1:
                parser.error("Invalid sampling")
            args.transport = "http-v1"
            if provider != "local":
                try:
                    from provider_router import resolve_openai_compat_target
                    from cli_provider_bridge import BridgeHandle
                except ImportError:
                    from benchmarks.provider_router import resolve_openai_compat_target
                    from benchmarks.cli_provider_bridge import BridgeHandle
                if args.model == "auto":
                    parser.error(f"Specify --model explicitly for provider={provider!r}")
                tgt = resolve_openai_compat_target(
                    provider, args.model, url=args.url, auth_mode=args.auth_mode,
                    api_key_env=args.api_key_env, token_cmd=args.token_cmd,
                )
                args.transport = tgt["transport"]
                if not tgt["send_template_kwargs"]:
                    args.no_template_kwargs = True
                if tgt["needs_bridge"] and tgt["bridge_mode"].startswith("cli-"):
                    cli_cap = 12 if tgt["bridge_mode"] == "cli-codex" else 2
                    args.concurrency = min(args.concurrency, cli_cap)
                if "svg-load" in names and args.concurrency < 8:
                    parser.error("svg-load needs at least eight concurrent requests")
                if tgt["needs_bridge"]:
                    max_panel_to = max([options(args, p).timeout for p in names] or [600])
                    cli_cap = 12 if tgt["bridge_mode"] == "cli-codex" else 2
                    bridge_ctx = BridgeHandle(
                        tgt["bridge_mode"],
                        default_model=args.model,
                        max_concurrency=min(args.concurrency, cli_cap if tgt["bridge_mode"].startswith("cli-") else args.concurrency),
                        timeout_s=max(args.timeout or 600, max_panel_to),
                        cli_path=args.cli_path,
                        api_key_env=args.api_key_env,
                        auth_mode=args.auth_mode,
                        token_cmd=args.token_cmd,
                        upstream_url=args.url if tgt["bridge_mode"] in ("anthropic", "google-vertex") and args.url else "",
                    )
                    b_url, b_tok = bridge_ctx.start()
                    args.url, args.api_key = b_url, b_tok
                else:
                    args.url, args.api_key = tgt["base_url"], tgt["api_key"]
            else:
                if "svg-load" in names and args.concurrency < 8:
                    parser.error("svg-load needs at least eight concurrent requests")
                args.url = args.url or "http://127.0.0.1:8080/v1"
                args.url, args.model = connect(args.url, args.model, api_key_env=args.api_key_env, auth_mode=args.auth_mode)
                try:
                    from provider_router import lookup_local_rig_peak_slo, resolve_local_peak_slo_concurrency
                except ImportError:
                    from benchmarks.provider_router import lookup_local_rig_peak_slo, resolve_local_peak_slo_concurrency
                slo_cap = lookup_local_rig_peak_slo(args.url)
                if slo_cap:
                    args.concurrency = resolve_local_peak_slo_concurrency("local", args.url, "mac_bench", args.concurrency, peak_slo=slo_cap)
                    print(f"Peak SLO concurrency active: c={args.concurrency} (rig cap={slo_cap})")
            args.out.mkdir(parents=True, exist_ok=False)
            print(f"Serving {args.model} | transport={args.transport} | {platform.system()} {platform.machine()} client")
        for rep in range(getattr(args, "repeat", 1)):
            args.batch_id = uuid.uuid4().hex
            for panel in names:
                items = prepare(panel, args)
                print(f"{panel} | {len(items)} tasks | {digest(items)}", flush=True)
                if args.command == "prepare":
                    continue
                if args.command == "check":
                    if panel in TERMINAL:
                        import mac_terminal
                        mac_terminal.run(items, args, {}, "controls")
                    elif panel == "enterprise":
                        import mac_enterprise
                        mac_enterprise.run(items, args, {}, preflight=True)
                    elif panel == "livecode":
                        grades.check_worker(items)
                    elif panel == "codeedit":
                        import mac_cad
                        mac_cad.check(items, args.cache)
                    elif panel == "svg-load":
                        grades.check_local("svg", items)
                    else:
                        grades.check_local(panel, items)
                    print("Controls passed", panel)
                    continue
                opts = options(args, panel)
                if args.repeat > 1:
                    opts.out = args.out / f"run-{rep + 1}"
                run = execute(items, opts, "smoke" in args.suite.split(","))
                save(opts.out, run)
                if getattr(args, "progress_file", ""):
                    try:
                        from progress_bus import ProgressEmitter
                    except ImportError:
                        from benchmarks.progress_bus import ProgressEmitter
                    s = run["summary"]
                    ProgressEmitter(args.progress_file).emit(
                        panel,
                        status="done" if s.get("state") != "invalid" else "failed",
                        pillar=panel,
                        completed=s.get("attempts", len(items)),
                        total=s.get("attempts", len(items)),
                        score_pct=s.get("pass_pct"),
                        tps=s.get("wall_output_tps"),
                        errors=s.get("outcomes", {}).get("error", 0) + s.get("outcomes", {}).get("timeout", 0),
                    )
                if run["summary"]["state"] == "invalid":
                    raise ValueError("Infrastructure errors or every request timed out. Inspect the saved rows.")
        if args.command == "run":
            folders = [args.out] if args.repeat == 1 else [args.out / f"run-{i+1}" for i in range(args.repeat)]
            report(argparse.Namespace(runs=folders, cross_model=False, out=args.out / "report"))
    finally:
        if bridge_ctx is not None:
            bridge_ctx.stop()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, httpx.HTTPError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from exc
