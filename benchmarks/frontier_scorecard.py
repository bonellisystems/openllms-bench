#!/usr/bin/env python3
"""OpenLLMs Frontier IQ v3 Unified Scorecard Aggregator & Runner.

Schema: `openllms-frontier-scorecard/3.1`

Promotes the high-headroom, anti-saturation evaluations already in `openllms-bench`:
  - `IFBench (300)`            from `mac_bench.py` (`ifbench-all.json`, loose + strict)
  - `AA-Omniscience (300)`     from judged `mac_bench.py` (`omniscience-all.json`)
  - `Paired Holdout (256)`     from `mac_bench.py` or `quant_compare.py` (`holdout.json`)

Alongside the 10-pillar Continuity IQ v2 suite (`iq_standard.py --tier 2`):
  - `continuity_v2_composite`             : exact IQ v2 composite (gated strictly on complete Tier 2)
  - `headroom_v3_deterministic_composite` : 5-pillar zero-judge mean
                                            (BBEH, LiveBench, MuSR, IFBench-300, Holdout-256)
  - `headroom_v3_composite`               : 6-pillar full mean
                                            (5 deterministic + judged AA-Omniscience-300 index)
  - `paired_holdout_diff`                 : exact paired McNemar + Bonett-Price 95% CI vs reference
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from . import quant_compare as qc
    from .provider_router import default_auth_mode_for, redact_secrets, transport_for
    from .suites import GAMBIT_CATALOG
except ImportError:
    _BENCH_DIR = Path(__file__).resolve().parent
    if str(_BENCH_DIR) not in sys.path:
        sys.path.insert(0, str(_BENCH_DIR))
    import quant_compare as qc  # type: ignore
    from provider_router import default_auth_mode_for, redact_secrets, transport_for  # type: ignore
    from suites import GAMBIT_CATALOG  # type: ignore

SCHEMA_VERSION = "openllms-frontier-scorecard/3.1"

DETERMINISTIC_HEADROOM_PILLARS: tuple[str, ...] = (
    "bbeh_extra_hard",
    "livebench",
    "musr_deductive",
    "ifbench_all",
    "quant_holdout",
)
FULL_HEADROOM_PILLARS: tuple[str, ...] = (
    *DETERMINISTIC_HEADROOM_PILLARS,
    "omniscience_all",
)

PRESET_STAGES: dict[str, tuple[str, ...]] = {
    "full_v3": ("iq_v2", "holdout", "ifbench_all", "omniscience_all"),
    "headroom_only": ("iq_headroom", "holdout", "ifbench_all", "omniscience_all"),
    "fast_quant": ("iq_fast", "screen", "ifbench_all"),
}


def _read_json(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Receipt not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {p}")
    return data


def _finite_num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return round(f, 2) if math.isfinite(f) else None


def compute_aa_omniscience_index(accuracy_pct: float, non_hallucination_pct: float) -> float:
    """AA Intelligence Index v5.1 formula scaled 0-100: (10*acc + 5*(1-halluc)) / 15 * 100."""
    acc = float(accuracy_pct)
    non_halluc = float(non_hallucination_pct)
    if not (math.isfinite(acc) and math.isfinite(non_halluc)):
        raise ValueError(f"Non-finite Omniscience index inputs: acc={accuracy_pct!r}, non_halluc={non_hallucination_pct!r}")
    val = (2.0 / 3.0) * acc + (1.0 / 3.0) * non_halluc
    return round(max(0.0, min(100.0, val)), 2)


def _parse_iso_dt(val: Any) -> datetime | None:
    if not isinstance(val, str) or not val.strip():
        return None
    s = val.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _rel_receipt_path(raw: str | Path) -> str:
    s = str(raw).strip()
    if not s:
        return ""
    p = Path(s)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except Exception:
        return p.name


def _has_unique_row_ids(rows: list[Any]) -> bool:
    if not rows:
        return False
    seen: set[str] = set()
    for r in rows:
        if not isinstance(r, dict):
            return False
        raw_id = r.get("id")
        if raw_id is None:
            return False
        sid = str(raw_id).strip()
        if not sid or sid in seen:
            return False
        seen.add(sid)
    return True


def _extract_holdout_area_breakdown(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = doc.get("rows") or []
    items = doc.get("items") or []
    area_by_id: dict[str, str] = {}
    if isinstance(doc.get("ids"), list) and isinstance(doc.get("areas"), list) and len(doc["ids"]) == len(doc["areas"]):
        area_by_id = {str(k): str(v) for k, v in zip(doc["ids"], doc["areas"]) if k is not None}
    elif items:
        for it in items:
            if isinstance(it, dict) and it.get("id") is not None and "area" in it:
                area_by_id[str(it["id"])] = str(it["area"])
    buckets: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        if not isinstance(r, dict):
            continue
        rid = "" if r.get("id") is None else str(r.get("id"))
        area = area_by_id.get(rid, "unknown")
        buckets[area][0] += 1
        if r.get("status") == "pass":
            buckets[area][1] += 1
    return {
        k: {"n": v[0], "pass": v[1], "pct": round(100.0 * v[1] / v[0], 2)}
        for k, v in sorted(buckets.items())
        if v[0] > 0
    }


def _extract_holdout_metrics(doc: dict[str, Any]) -> dict[str, Any]:
    """Normalize either mac_bench holdout.json (openllms-mac/5) or quant_compare holdout.json (openllms-paired/5)."""
    schema = str(doc.get("schema") or "")
    rows = doc.get("rows")
    if not isinstance(rows, list):
        return {
            "source_schema": schema,
            "state": "invalid",
            "n": 0,
            "n_scored": 0,
            "solved": None,
            "score_pct": None,
            "wall_clock_s": _finite_num(doc.get("wall_s")),
            "areas": {},
            "error_count": 0,
        }
    total = len(rows)
    ids_ok = _has_unique_row_ids(rows)

    def _nn_int(v: Any) -> int | None:
        return v if (isinstance(v, int) and not isinstance(v, bool) and v >= 0) else None

    if schema.startswith("openllms-mac/"):
        raw_summ = doc.get("summary")
        summ = raw_summ if isinstance(raw_summ, dict) else None
        raw_counts = summ.get("outcomes") if summ is not None else None
        counts = raw_counts if isinstance(raw_counts, dict) else None
        state = str(summ.get("state") or "unknown") if summ is not None else "invalid"
        bad_counts = summ is None or counts is None
        if counts is not None:
            for k in ("error", "pending", "timeout"):
                v = counts.get(k)
                if v is not None:
                    iv = _nn_int(v)
                    if iv is None or iv > 0:
                        bad_counts = True
        row_bad = any(not isinstance(r, dict) or r.get("status") in ("error", "pending", "timeout") for r in rows)
        row_err_cnt = sum(1 for r in rows if isinstance(r, dict) and r.get("status") in ("error", "timeout"))
        sum_err_cnt = sum((_nn_int(counts.get(k)) or 0) for k in ("error", "timeout")) if counts is not None else 0
        err_count = max(sum_err_cnt, row_err_cnt)
        has_err = total == 0 or not ids_ok or bad_counts or row_bad
        solved = summ.get("solved") if summ is not None else None
        pass_pct = _finite_num(summ.get("pass_pct")) if summ is not None else None
        if total > 0 and not has_err and all(isinstance(r, dict) and isinstance(r.get("status"), str) for r in rows):
            recomp_pct = round(100.0 * sum(1 for r in rows if r["status"] == "pass") / total, 2)
            if pass_pct is not None and abs(pass_pct - recomp_pct) > 0.15:
                has_err = True
            elif pass_pct is None:
                pass_pct = recomp_pct
        elif pass_pct is None and isinstance(solved, int) and not isinstance(solved, bool) and total > 0:
            pass_pct = round(100.0 * solved / total, 2)
        eff_state = "invalid" if has_err else state
        return {
            "source_schema": schema,
            "state": eff_state,
            "n": total,
            "n_scored": total if eff_state == "scored" else 0,
            "solved": solved,
            "score_pct": pass_pct if eff_state == "scored" else None,
            "wall_clock_s": _finite_num(doc.get("wall_s")),
            "areas": _extract_holdout_area_breakdown(doc),
            "error_count": err_count,
        }
    if schema.startswith("openllms-paired/"):
        summ_err = False
        try:
            summ = qc.summary(doc) if rows else {}
        except Exception:
            summ = {}
            summ_err = True
        counts = summ.get("outcomes") if isinstance(summ.get("outcomes"), dict) else {}
        row_bad = any(not isinstance(r, dict) or r.get("status") in ("error", "pending", "timeout") for r in rows)
        row_err_cnt = sum(1 for r in rows if isinstance(r, dict) and r.get("status") in ("error", "timeout"))
        sum_err_cnt = sum((_nn_int(counts.get(k)) or 0) for k in ("error", "timeout"))
        err_count = max(sum_err_cnt, row_err_cnt)
        bad_counts = False
        for k in ("error", "pending", "timeout"):
            v = counts.get(k)
            if v is not None:
                iv = _nn_int(v)
                if iv is None or iv > 0:
                    bad_counts = True
        has_err = total == 0 or not ids_ok or summ_err or bad_counts or row_bad
        solved = summ.get("solved")
        pass_pct = round(100.0 * solved / total, 2) if (not has_err and isinstance(solved, int) and not isinstance(solved, bool) and total > 0) else None
        return {
            "source_schema": schema,
            "state": "invalid" if has_err else "scored",
            "n": total,
            "n_scored": total if not has_err else 0,
            "solved": solved,
            "score_pct": pass_pct,
            "wall_clock_s": _finite_num(doc.get("wall_s")),
            "areas": _extract_holdout_area_breakdown(doc),
            "error_count": err_count,
        }
    raise ValueError(f"Unrecognized holdout receipt schema: {schema!r}")


def _paired_holdout_diff(ref_doc: dict[str, Any], cand_doc: dict[str, Any]) -> dict[str, Any]:
    """Compute exact paired McNemar + Bonett-Price 95% CI across two holdout receipts."""
    if not isinstance(ref_doc, dict) or not isinstance(cand_doc, dict):
        raise ValueError("Holdout receipts must be JSON objects")
    for label, d in (("Reference", ref_doc), ("Candidate", cand_doc)):
        cfg = d.get("config")
        if isinstance(cfg, dict) and cfg.get("smoke") is True:
            raise ValueError(f"{label} holdout receipt is a smoke run and cannot be compared")
        summ = d.get("summary")
        if isinstance(summ, dict) and str(summ.get("state") or "").lower() in ("invalid", "review", "failed"):
            raise ValueError(f"{label} holdout receipt has non-scored state={summ.get('state')!r}")
    ref_rows = ref_doc.get("rows")
    cand_rows = cand_doc.get("rows")
    if not isinstance(ref_rows, list) or not isinstance(cand_rows, list):
        raise ValueError("Holdout receipts must contain list 'rows'")
    for label, rlist in (("Reference", ref_rows), ("Candidate", cand_rows)):
        if any(not isinstance(r, dict) or r.get("status") in ("error", "pending", "timeout") for r in rlist):
            raise ValueError(f"{label} holdout receipt contains error, pending, or timeout rows")
    if not _has_unique_row_ids(ref_rows):
        raise ValueError("Reference holdout receipt contains missing, blank, or duplicate item IDs")
    if not _has_unique_row_ids(cand_rows):
        raise ValueError("Candidate holdout receipt contains missing, blank, or duplicate item IDs")
    ref_ids = [str(r["id"]).strip() for r in ref_rows]
    cand_ids = [str(r["id"]).strip() for r in cand_rows]
    ref_by_id = {str(r["id"]).strip(): r for r in ref_rows}
    cand_by_id = {str(r["id"]).strip(): r for r in cand_rows}
    if not ref_ids or set(ref_ids) != set(cand_by_id.keys()):
        raise ValueError("Reference and candidate holdout receipts do not share identical item IDs")

    area_map: dict[str, str] = {}
    if isinstance(ref_doc.get("ids"), list) and isinstance(ref_doc.get("areas"), list) and len(ref_doc["ids"]) == len(ref_doc["areas"]):
        area_map = {str(k).strip(): str(v) for k, v in zip(ref_doc["ids"], ref_doc["areas"]) if k is not None}
    elif isinstance(ref_doc.get("items"), list):
        area_map = {
            str(it["id"]).strip(): str(it.get("area", "unknown"))
            for it in ref_doc["items"]
            if isinstance(it, dict) and it.get("id") is not None
        }

    pairs = [(ref_by_id[i], cand_by_id[i]) for i in ref_ids]
    groups = [area_map.get(i, "unknown") for i in ref_ids]
    diff = qc.compare_graded_rows(pairs, ref_ids, groups)
    diff["reference_pack"] = ref_doc.get("pack") or ref_doc.get("model")
    diff["candidate_pack"] = cand_doc.get("pack") or cand_doc.get("model")
    diff["cross_model"] = ref_doc.get("model") != cand_doc.get("model")
    return diff


def aggregate_artifacts(
    *,
    model: str = "",
    pack: str = "",
    machine: str = "",
    wave: str = "",
    provider: str = "",
    auth_mode: str = "",
    transport: str = "",
    is_frontier_baseline: bool = False,
    iq_doc: dict[str, Any] | None = None,
    iq_docs: list[dict[str, Any]] | None = None,
    ifbench_doc: dict[str, Any] | None = None,
    omniscience_doc: dict[str, Any] | None = None,
    holdout_doc: dict[str, Any] | None = None,
    screen_doc: dict[str, Any] | None = None,
    benchcad_doc: dict[str, Any] | None = None,
    svg_doc: dict[str, Any] | None = None,
    terminal_doc: dict[str, Any] | None = None,
    science_doc: dict[str, Any] | None = None,
    enterprise_doc: dict[str, Any] | None = None,
    codeedit_doc: dict[str, Any] | None = None,
    prefill_doc: dict[str, Any] | None = None,
    reference_holdout_doc: dict[str, Any] | None = None,
    c1_doc: dict[str, Any] | None = None,
    concurrency_doc: dict[str, Any] | None = None,
    tool_audit_doc: dict[str, Any] | None = None,
    gambit_docs: dict[str, dict[str, Any]] | None = None,
    receipt_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a strictly gated Frontier IQ v3 unified scorecard dictionary."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    incomplete_det: list[str] = []
    incomplete_full: list[str] = []
    incomplete_v2: list[str] = []

    all_iq_docs: list[dict[str, Any]] = []
    if iq_doc is not None:
        all_iq_docs.append(iq_doc)
    for d in (iq_docs or []):
        if isinstance(d, dict) and d not in all_iq_docs:
            all_iq_docs.append(d)

    pillars: dict[str, dict[str, Any]] = {}
    continuity_v2_composite: float | None = None
    iq_summary: dict[str, Any] = {}
    started_at: str | None = None
    finished_at: str | None = now_iso
    total_dsml_leaks = 0
    total_sample_errors = 0
    saw_leaks = False
    saw_errors = False

    # Reject cross-model, cross-pack, cross-machine, or cross-effort receipt mixing before aggregating.
    scored_sources = (
        *all_iq_docs, ifbench_doc, holdout_doc, omniscience_doc, screen_doc, benchcad_doc, svg_doc,
        terminal_doc, science_doc, enterprise_doc, codeedit_doc,
        *(gambit_docs or {}).values(),
    )
    all_sources = (*scored_sources, c1_doc, concurrency_doc, tool_audit_doc, prefill_doc)

    cand_models: set[str] = set()
    cand_packs: set[str] = set()
    cand_machines: set[str] = set()
    cand_efforts: set[str] = set()
    for src in all_sources:
        if not isinstance(src, dict):
            continue
        rm = str(src.get("model") or "").strip()
        if rm:
            cand_models.add(rm)
        rp = str(src.get("pack") or "").strip()
        if rp:
            cand_packs.add(rp)
        cfg = src.get("config") if isinstance(src.get("config"), dict) else {}
        rmach = str(src.get("machine_id") or cfg.get("machine") or "").strip()
        if rmach:
            cand_machines.add(rmach)
    for src in scored_sources:
        if not isinstance(src, dict):
            continue
        cfg = src.get("config") if isinstance(src.get("config"), dict) else {}
        req = cfg.get("request") if isinstance(cfg.get("request"), dict) else {}
        reff = str(src.get("effort") or cfg.get("effort") or "").strip().lower()
        if not reff and isinstance(req, dict) and req.get("reasoning_effort"):
            reff = str(req["reasoning_effort"]).strip().lower()
            if reff == "none":
                reff = "off"
        if reff and reff != "default":
            cand_efforts.add(reff)
    if len(cand_models) > 1:
        raise ValueError(f"Cannot aggregate receipts from multiple models: {sorted(cand_models)}")
    explicit_model = model.strip()
    if explicit_model and cand_models and cand_models != {explicit_model}:
        raise ValueError(f"Explicit model {explicit_model!r} mismatches receipt model(s): {sorted(cand_models)}")
    if len(cand_packs) > 1:
        raise ValueError(f"Cannot aggregate receipts from multiple packs: {sorted(cand_packs)}")
    if len(cand_machines) > 1:
        raise ValueError(f"Cannot aggregate receipts from multiple machines: {sorted(cand_machines)}")
    if len(cand_efforts) > 1:
        raise ValueError(f"Cannot aggregate receipts from multiple effort levels: {sorted(cand_efforts)}")

    # Infer provenance and earliest/latest timestamps from receipts when omitted
    started_dts: list[tuple[datetime, str]] = []
    finished_dts: list[tuple[datetime, str]] = []
    for src in all_sources:
        if not isinstance(src, dict):
            continue
        if not model and src.get("model"):
            model = str(src["model"])
        if not pack and src.get("pack"):
            pack = str(src["pack"])
        cfg = src.get("config") if isinstance(src.get("config"), dict) else {}
        if not machine:
            machine = str(src.get("machine_id") or cfg.get("machine") or "")
        sc_raw = src.get("serving_config")
        sc = {**cfg, **sc_raw} if isinstance(sc_raw, dict) else cfg
        if not provider and (sc.get("provider") or src.get("provider")):
            provider = str(sc.get("provider") or src.get("provider"))
        if not auth_mode and sc.get("auth_mode"):
            auth_mode = str(sc["auth_mode"])
        if not transport and (sc.get("transport") or src.get("transport")):
            transport = str(sc.get("transport") or src.get("transport"))
        s_raw = src.get("started_at") or src.get("started")
        s_dt = _parse_iso_dt(s_raw)
        if s_dt is not None and isinstance(s_raw, str):
            started_dts.append((s_dt, s_raw))
        f_raw = src.get("finished_at")
        f_dt = _parse_iso_dt(f_raw)
        if f_dt is not None and isinstance(f_raw, str):
            finished_dts.append((f_dt, f_raw))
    if started_dts:
        started_at = min(started_dts, key=lambda pair: pair[0])[1]
    if finished_dts:
        finished_at = max(finished_dts, key=lambda pair: pair[0])[1]

    def _nonneg_fin(val: Any) -> float | None:
        fv = _finite_num(val)
        return round(fv, 3) if (fv is not None and fv >= 0.0) else None

    def _nonneg_int_opt(val: Any) -> int | None:
        return val if (isinstance(val, int) and not isinstance(val, bool) and val >= 0) else None

    try:
        from .provider_router import models_match_requested
    except ImportError:
        from provider_router import models_match_requested  # type: ignore

    def _mac_refusal_fallback_meta(doc_obj: dict[str, Any]) -> dict[str, Any]:
        s_obj = doc_obj.get("summary") if isinstance(doc_obj.get("summary"), dict) else {}
        out_obj = s_obj.get("outcomes") if isinstance(s_obj.get("outcomes"), dict) else {}
        r_list = doc_obj.get("rows") if isinstance(doc_obj.get("rows"), list) else []
        ref_out = (_nonneg_int_opt(out_obj.get("content_filter")) or 0) + (_nonneg_int_opt(out_obj.get("refused")) or 0)
        ref_rows = sum(
            1 for r in r_list
            if isinstance(r, dict) and (r.get("status") in ("content_filter", "refused") or r.get("finish") == "content_filter")
        )
        refs = max(ref_out, ref_rows, _nonneg_int_opt(s_obj.get("refusals")) or 0)
        req_m = str(doc_obj.get("model") or model or "").strip()
        row_fb_m = {
            str(r["served_model"]).strip()
            for r in r_list
            if isinstance(r, dict)
            and isinstance(r.get("served_model"), str)
            and r["served_model"].strip()
            and req_m
            and not models_match_requested(req_m, r["served_model"])
        }
        row_fb_n = sum(
            1 for r in r_list
            if isinstance(r, dict)
            and isinstance(r.get("served_model"), str)
            and r["served_model"].strip()
            and req_m
            and not models_match_requested(req_m, r["served_model"])
        )
        sum_fb_n = _nonneg_int_opt(s_obj.get("fallbacks")) or 0
        sum_fb_m = {str(m).strip() for m in (s_obj.get("fallback_models") or []) if isinstance(m, str) and m.strip()}
        fbs = max(row_fb_n, sum_fb_n)
        fb_m = sorted(row_fb_m | sum_fb_m)
        fb_fail = bool(fbs > 0 or s_obj.get("state") == "fallback_failed" or s_obj.get("fallback_failed"))
        return {
            "refusals": refs,
            "fallbacks": fbs,
            "fallback_models": fb_m,
            "fallback_failed": fb_fail,
        }

    def _extract_doc_telemetry(summ: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        wall = _nonneg_fin(summ.get("wall_s"))
        if wall is None:
            wall = _nonneg_fin(summ.get("wall_clock_s"))
        in_t = _nonneg_int_opt(summ.get("prompt_tokens"))
        if in_t is None:
            in_t = _nonneg_int_opt(summ.get("input_tokens"))
        out_t = _nonneg_int_opt(summ.get("completion_tokens"))
        if out_t is None:
            out_t = _nonneg_int_opt(summ.get("output_tokens"))
        reas_t = _nonneg_int_opt(summ.get("reasoning_tokens"))
        tot_t = _nonneg_int_opt(summ.get("total_tokens"))
        if tot_t is None and (in_t is not None or out_t is not None):
            tot_t = (in_t or 0) + (out_t or 0)
        tps = _nonneg_fin(summ.get("tps"))
        if tps is None:
            tps = _nonneg_fin(summ.get("wall_output_tps"))
        if tps is None:
            tps = _nonneg_fin(summ.get("overall_comp_tps"))
        if tps is None:
            tps = _nonneg_fin(summ.get("agg_completion_tps"))
        med = _nonneg_fin(summ.get("median_item_s"))
        if med is None:
            med = _nonneg_fin(summ.get("median_s"))
        p95 = _nonneg_fin(summ.get("p95_item_s"))
        if p95 is None:
            p95 = _nonneg_fin(summ.get("p95_s"))
        turns = _nonneg_fin(summ.get("avg_turns"))
        for k, v in (
            ("wall_s", wall),
            ("prompt_tokens", in_t),
            ("completion_tokens", out_t),
            ("reasoning_tokens", reas_t),
            ("total_tokens", tot_t),
            ("tps", tps),
            ("median_s", med),
            ("p95_s", p95),
            ("avg_turns", turns),
        ):
            if v is not None:
                out[k] = v
        return out

    tel_wall = 0.0
    tel_in = 0
    tel_out = 0
    tel_reas = 0
    tel_tot = 0
    tel_tps_wall = 0.0
    tel_tps_out = 0
    saw_wall = saw_in = saw_out = saw_reas = saw_tot = False

    def _accum_tel(t_dict: dict[str, Any]) -> None:
        nonlocal tel_wall, tel_in, tel_out, tel_reas, tel_tot, tel_tps_wall, tel_tps_out
        nonlocal saw_wall, saw_in, saw_out, saw_reas, saw_tot
        if not t_dict:
            return
        w_v = t_dict.get("wall_s")
        o_v = t_dict.get("completion_tokens")
        i_v = t_dict.get("prompt_tokens")
        r_v = t_dict.get("reasoning_tokens")
        tot_v = t_dict.get("total_tokens")
        has_w = isinstance(w_v, (int, float)) and not isinstance(w_v, bool) and math.isfinite(w_v) and w_v >= 0
        has_o = isinstance(o_v, int) and not isinstance(o_v, bool) and o_v >= 0
        has_i = isinstance(i_v, int) and not isinstance(i_v, bool) and i_v >= 0
        has_r = isinstance(r_v, int) and not isinstance(r_v, bool) and r_v >= 0
        has_tot = isinstance(tot_v, int) and not isinstance(tot_v, bool) and tot_v >= 0
        if has_w:
            tel_wall += float(w_v)
            saw_wall = True
        if has_i:
            tel_in += i_v
            saw_in = True
        if has_o:
            tel_out += o_v
            saw_out = True
        if has_r:
            tel_reas += r_v
            saw_reas = True
        if has_tot:
            tel_tot += tot_v
            saw_tot = True
        # Only compute aggregate throughput from receipts reporting BOTH wall_s > 0 and completion_tokens!
        if has_w and has_o and float(w_v) > 0:
            tel_tps_wall += float(w_v)
            tel_tps_out += o_v

    # 1. Continuity IQ v2 + merged individual iq_* receipts
    if not all_iq_docs:
        incomplete_v2.append("iq_v2 receipt missing")
    else:
        for doc in all_iq_docs:
            raw_ds = doc.get("summary")
            if raw_ds is not None and not isinstance(raw_ds, dict):
                continue
            ds = dict(raw_ds or {})
            _accum_tel(_extract_doc_telemetry(ds))
            if isinstance(ds.get("dsml_leaks"), int) and not isinstance(ds.get("dsml_leaks"), bool):
                total_dsml_leaks += ds["dsml_leaks"]
                saw_leaks = True
            if isinstance(ds.get("sample_errors"), int) and not isinstance(ds.get("sample_errors"), bool):
                total_sample_errors += ds["sample_errors"]
                saw_errors = True
            if not iq_summary:
                iq_summary = ds
            else:
                for k in ("humaneval_rush_tps", "overall_comp_tps"):
                    if iq_summary.get(k) is None and ds.get(k) is not None:
                        iq_summary[k] = ds[k]

            tier = doc.get("tier")
            st = str(ds.get("suite_status") or "")
            iq_pillars = doc.get("pillars") or {}
            bench_rows = [b for b in (doc.get("benchmarks") or []) if isinstance(b, dict)]
            iq_benches = {str(b.get("id")): b for b in bench_rows}
            benches_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for b in bench_rows:
                benches_by_group[str(b.get("pillar_group") or b.get("id") or "")].append(b)
            any_bench_bad = any(
                b.get("status") not in (None, "success") or int(b.get("sample_errors") or 0) > 0
                for b in bench_rows
            )
            all_pillars_valid = bool(iq_pillars) and all(
                isinstance(pd, dict)
                and _finite_num(pd.get("score_pct")) is not None
                and 0.0 <= float(_finite_num(pd.get("score_pct"))) <= 100.0
                and int(pd.get("n") or 0) > 0
                for pd in iq_pillars.values()
            )
            is_full_t2 = (
                str(tier) == "2"
                and st == "complete"
                and all_pillars_valid
                and int(ds.get("sample_errors") or 0) == 0
                and not any_bench_bad
            )
            if is_full_t2 and continuity_v2_composite is None:
                cval = _finite_num(ds.get("composite_index"))
                if cval is not None and 0.0 <= cval <= 100.0:
                    continuity_v2_composite = cval

            is_fast_tier = str(tier) == "fast"
            for pid, pdata in iq_pillars.items():
                if not isinstance(pdata, dict):
                    continue
                if st == "failed":
                    continue
                matching_benches = benches_by_group.get(pid) or ([iq_benches[pid]] if pid in iq_benches else [])
                if any(
                    b.get("status") not in (None, "success") or int(b.get("sample_errors") or 0) > 0
                    for b in matching_benches
                ):
                    continue
                sc_val = _finite_num(pdata.get("score_pct"))
                n_items = int(pdata.get("n") or 0)
                if sc_val is None or not (0.0 <= sc_val <= 100.0) or n_items <= 0:
                    continue
                existing = pillars.get(pid)
                # Prefer larger/full-tier sample count and non-fast over fast subset on equal n
                if existing:
                    ex_n = int(existing.get("n") or 0)
                    if ex_n > n_items:
                        continue
                    if ex_n == n_items and (not existing.get("is_fast")) and is_fast_tier:
                        continue
                row_meta: dict[str, Any] = {
                    "pillar": pdata.get("pillar", pid),
                    "score_pct": sc_val,
                    "n": n_items,
                    "source": "iq_standard",
                    "state": "scored",
                    "is_fast": is_fast_tier,
                }
                if pid == "bfcl_v3" and "bfcl_v3" in iq_benches:
                    row_meta["dsml_leaks"] = int(iq_benches["bfcl_v3"].get("dsml_leaks") or 0)
                elif pid == "bfcl_smoke" and "bfcl_smoke" in iq_benches:
                    row_meta["dsml_leaks"] = int(iq_benches["bfcl_smoke"].get("dsml_leaks") or 0)
                if matching_benches:
                    mb_in = sum(_nonneg_int_opt(b.get("prompt_tokens")) or 0 for b in matching_benches)
                    mb_out = sum(_nonneg_int_opt(b.get("completion_tokens")) or 0 for b in matching_benches)
                    mb_reas = sum(_nonneg_int_opt(b.get("reasoning_tokens")) or 0 for b in matching_benches)
                    mb_refs = sum(_nonneg_int_opt(b.get("refusals")) or 0 for b in matching_benches)
                    mb_fbs = sum(_nonneg_int_opt(b.get("fallbacks")) or 0 for b in matching_benches)
                    mb_fb_models = sorted({
                        str(m).strip()
                        for b in matching_benches
                        for m in (b.get("fallback_models") or [])
                        if isinstance(m, str) and m.strip()
                    })
                    mb_walls = [
                        _nonneg_fin(b.get("wall_s") if b.get("wall_s") is not None else b.get("wall_clock_s"))
                        for b in matching_benches
                    ]
                    if mb_in > 0 or mb_out > 0:
                        row_meta["prompt_tokens"] = mb_in
                        row_meta["completion_tokens"] = mb_out
                        row_meta["reasoning_tokens"] = mb_reas
                        row_meta["total_tokens"] = mb_in + mb_out
                    if any(w is not None for w in mb_walls):
                        row_meta["wall_s"] = round(max(float(w) for w in mb_walls if w is not None), 2)
                    row_meta["refusals"] = mb_refs
                    row_meta["fallbacks"] = mb_fbs
                    if mb_fb_models:
                        row_meta["fallback_models"] = mb_fb_models
                    row_meta["fallback_failed"] = mb_fbs > 0
                else:
                    row_meta["refusals"] = _nonneg_int_opt(pdata.get("refusals")) or 0
                    row_meta["fallbacks"] = _nonneg_int_opt(pdata.get("fallbacks")) or 0
                    row_meta["fallback_failed"] = bool(row_meta["fallbacks"] > 0)
                pillars[pid] = row_meta

            for pid, grp_benches in benches_by_group.items():
                if not pid or pid in pillars:
                    continue
                grp_fbs = sum(_nonneg_int_opt(b.get("fallbacks")) or 0 for b in grp_benches)
                if grp_fbs > 0 or any(b.get("status") == "fallback_failed" or b.get("fallback_failed") for b in grp_benches):
                    grp_n = sum(_nonneg_int_opt(b.get("n_target") or b.get("n_samples")) or 0 for b in grp_benches)
                    grp_refs = sum(_nonneg_int_opt(b.get("refusals")) or 0 for b in grp_benches)
                    grp_fb_m = sorted({
                        str(m).strip()
                        for b in grp_benches
                        for m in (b.get("fallback_models") or [])
                        if isinstance(m, str) and m.strip()
                    })
                    pillars[pid] = {
                        "pillar": grp_benches[0].get("pillar", pid),
                        "score_pct": None,
                        "n": grp_n,
                        "source": "iq_standard",
                        "state": "fallback_failed",
                        "is_fast": is_fast_tier,
                        "eligible": False,
                        "refusals": grp_refs,
                        "fallbacks": grp_fbs,
                        "fallback_models": grp_fb_m,
                        "fallback_failed": True,
                    }

        if continuity_v2_composite is None:
            incomplete_v2.append("iq_v2 not complete Tier 2")

    # Enforce full Tier-2 item counts for headroom_v3_* pillars
    _headroom_iq_min = {"bbeh_extra_hard": 230, "livebench": 150, "musr_deductive": 150}
    for pid, min_n in _headroom_iq_min.items():
        pd = pillars.get(pid)
        if not pd or pd.get("fallback_failed") or pd.get("score_pct") is None:
            reason = f"{pid}: {'fallback_failed' if (pd and pd.get('fallback_failed')) else 'missing or unscored in iq receipt'}"
            incomplete_det.append(reason)
            incomplete_full.append(reason)
        elif pd.get("is_fast") or int(pd.get("n") or 0) < min_n:
            reason = f"{pid}: insufficient items ({pd.get('n')}/{min_n})"
            incomplete_det.append(reason)
            incomplete_full.append(reason)

    # 2. IFBench (300)
    if ifbench_doc is None:
        reason = "ifbench_all: receipt missing"
        incomplete_det.append(reason)
        incomplete_full.append(reason)
    elif not isinstance(ifbench_doc, dict) or (ifbench_doc.get("summary") is not None and not isinstance(ifbench_doc.get("summary"), dict)):
        reason = "ifbench_all: malformed receipt"
        incomplete_det.append(reason)
        incomplete_full.append(reason)
    else:
        summ = ifbench_doc.get("summary") or {}
        raw_ifb_outcomes = summ.get("outcomes")
        ifb_outcomes = raw_ifb_outcomes if isinstance(raw_ifb_outcomes, dict) else {}
        ifb_cfg = ifbench_doc.get("config") if isinstance(ifbench_doc.get("config"), dict) else {}
        ifb_panel = str(ifbench_doc.get("panel") or "")
        ifb_smoke = bool(ifb_cfg.get("smoke"))
        raw_ifb_to = ifb_outcomes.get("timeout")
        raw_ifb_err = ifb_outcomes.get("error")
        ifb_counts_ok = (
            (raw_ifb_outcomes is None or isinstance(raw_ifb_outcomes, dict))
            and (raw_ifb_to is None or (isinstance(raw_ifb_to, int) and not isinstance(raw_ifb_to, bool) and raw_ifb_to >= 0))
            and (raw_ifb_err is None or (isinstance(raw_ifb_err, int) and not isinstance(raw_ifb_err, bool) and raw_ifb_err >= 0))
        )
        ifb_timeouts = raw_ifb_to if (isinstance(raw_ifb_to, int) and not isinstance(raw_ifb_to, bool) and raw_ifb_to >= 0) else 0
        errs = raw_ifb_err if (isinstance(raw_ifb_err, int) and not isinstance(raw_ifb_err, bool) and raw_ifb_err >= 0) else 0
        state = str(summ.get("state") or "unknown")
        loose_pct = _finite_num(summ.get("pass_pct"))
        strict_pct = _finite_num(summ.get("strict_pct"))
        raw_ifb_att = summ.get("attempts")
        if isinstance(raw_ifb_att, int) and not isinstance(raw_ifb_att, bool) and raw_ifb_att > 0:
            n_att = raw_ifb_att
        elif raw_ifb_att is None and isinstance(ifbench_doc.get("rows"), list):
            n_att = len(ifbench_doc["rows"])
        else:
            n_att = 0
        if (not ifb_smoke) and (errs or ifb_timeouts):
            total_sample_errors += errs + ifb_timeouts
            saw_errors = True
        panel_ok = (not ifb_panel) or ifb_panel.startswith("ifbench")
        ifb_rf = _mac_refusal_fallback_meta(ifbench_doc)
        if ifb_rf["fallback_failed"] and panel_ok and n_att > 0:
            ifb_tel = _extract_doc_telemetry(summ)
            _accum_tel(ifb_tel)
            pillars["ifbench_all"] = {
                "pillar": "IFBench (300)",
                "score_pct": None,
                "strict_pct": None,
                "loose_pct": None,
                "n": n_att,
                "source": "mac_bench",
                "state": "fallback_failed",
                "eligible": False,
                **ifb_rf,
                **ifb_tel,
            }
            reason = f"ifbench_all: fallback_failed ({ifb_rf['fallbacks']} fallback responses)"
            incomplete_det.append(reason)
            incomplete_full.append(reason)
        elif state == "scored" and loose_pct is not None and 0.0 <= loose_pct <= 100.0 and n_att > 0:
            eligible_ifb = panel_ok and ifb_counts_ok and (not ifb_smoke) and n_att >= 300 and errs == 0 and ifb_timeouts == 0
            ifb_tel = _extract_doc_telemetry(summ)
            _accum_tel(ifb_tel)
            pillars["ifbench_all"] = {
                "pillar": "IFBench (300)",
                "score_pct": loose_pct,
                "strict_pct": strict_pct,
                "loose_pct": loose_pct,
                "n": n_att,
                "source": "mac_bench",
                "state": "scored" if eligible_ifb else "partial",
                "eligible": eligible_ifb,
                **ifb_rf,
                **ifb_tel,
            }
            if not eligible_ifb:
                reason = f"ifbench_all: ineligible (panel={ifb_panel!r}, n={n_att}/300, errors={errs}, timeouts={ifb_timeouts}, smoke={ifb_smoke})"
                incomplete_det.append(reason)
                incomplete_full.append(reason)
        else:
            reason = f"ifbench_all: state={state}"
            incomplete_det.append(reason)
            incomplete_full.append(reason)

    # 3. AA-Omniscience-Public (300)
    if omniscience_doc is None:
        incomplete_full.append("omniscience_all: receipt missing")
    elif not isinstance(omniscience_doc, dict) or (omniscience_doc.get("summary") is not None and not isinstance(omniscience_doc.get("summary"), dict)):
        incomplete_full.append("omniscience_all: malformed receipt")
    else:
        summ = omniscience_doc.get("summary") or {}
        raw_om_outcomes = summ.get("outcomes")
        omni_outcomes = raw_om_outcomes if isinstance(raw_om_outcomes, dict) else {}
        omni_cfg = omniscience_doc.get("config") if isinstance(omniscience_doc.get("config"), dict) else {}
        omni_panel = str(omniscience_doc.get("panel") or "")
        omni_smoke = bool(omni_cfg.get("smoke"))
        raw_om_to = omni_outcomes.get("timeout")
        raw_om_err = omni_outcomes.get("error")
        omni_counts_ok = (
            (raw_om_outcomes is None or isinstance(raw_om_outcomes, dict))
            and (raw_om_to is None or (isinstance(raw_om_to, int) and not isinstance(raw_om_to, bool) and raw_om_to >= 0))
            and (raw_om_err is None or (isinstance(raw_om_err, int) and not isinstance(raw_om_err, bool) and raw_om_err >= 0))
        )
        omni_timeouts = raw_om_to if (isinstance(raw_om_to, int) and not isinstance(raw_om_to, bool) and raw_om_to >= 0) else 0
        errs = raw_om_err if (isinstance(raw_om_err, int) and not isinstance(raw_om_err, bool) and raw_om_err >= 0) else 0
        state = str(summ.get("state") or "unknown")
        acc_pct = _finite_num(summ.get("pass_pct"))
        halluc_pct = _finite_num(summ.get("hallucination_pct"))
        non_halluc = _finite_num(summ.get("non_hallucination_pct"))
        if non_halluc is None and halluc_pct is not None:
            non_halluc = round(100.0 - halluc_pct, 2)
        net_pct = _finite_num(summ.get("net_pct"))
        raw_om_att = summ.get("attempts")
        if isinstance(raw_om_att, int) and not isinstance(raw_om_att, bool) and raw_om_att > 0:
            n_att = raw_om_att
        elif raw_om_att is None and isinstance(omniscience_doc.get("rows"), list):
            n_att = len(omniscience_doc["rows"])
        else:
            n_att = 0
        if (not omni_smoke) and (errs or omni_timeouts):
            total_sample_errors += errs + omni_timeouts
            saw_errors = True
        raw_judge_mdl = (omniscience_doc.get("judge") or {}).get("model") if isinstance(omniscience_doc.get("judge"), dict) else None
        judge_mdl = str(raw_judge_mdl).strip() if isinstance(raw_judge_mdl, str) else ""
        panel_ok = (not omni_panel) or omni_panel.startswith("omniscience")
        judge_distinct = bool(judge_mdl) and (not model or judge_mdl.casefold() != model.casefold())
        omni_rf = _mac_refusal_fallback_meta(omniscience_doc)
        if omni_rf["fallback_failed"] and panel_ok and n_att > 0:
            omni_tel = _extract_doc_telemetry(summ)
            _accum_tel(omni_tel)
            pillars["omniscience_all"] = {
                "pillar": "AA-Omniscience (300)",
                "score_pct": None,
                "accuracy_pct": None,
                "hallucination_pct": None,
                "non_hallucination_pct": None,
                "net_pct": None,
                "judge_model": judge_mdl or None,
                "n": n_att,
                "source": "mac_bench",
                "state": "fallback_failed",
                "eligible": False,
                **omni_rf,
                **omni_tel,
            }
            incomplete_full.append(f"omniscience_all: fallback_failed ({omni_rf['fallbacks']} fallback responses)")
        elif state == "scored" and acc_pct is not None and non_halluc is not None and 0.0 <= acc_pct <= 100.0 and 0.0 <= non_halluc <= 100.0 and n_att > 0:
            aa_idx = compute_aa_omniscience_index(acc_pct, non_halluc)
            eligible_omni = (
                panel_ok
                and omni_counts_ok
                and (not omni_smoke)
                and n_att >= 300
                and errs == 0
                and omni_timeouts == 0
                and judge_distinct
            )
            omni_tel = _extract_doc_telemetry(summ)
            _accum_tel(omni_tel)
            pillars["omniscience_all"] = {
                "pillar": "AA-Omniscience (300)",
                "score_pct": aa_idx,
                "accuracy_pct": acc_pct,
                "hallucination_pct": halluc_pct,
                "non_hallucination_pct": non_halluc,
                "net_pct": net_pct,
                "judge_model": judge_mdl or None,
                "n": n_att,
                "source": "mac_bench",
                "state": "scored" if eligible_omni else "partial",
                "eligible": eligible_omni,
                **omni_rf,
                **omni_tel,
            }
            if not eligible_omni:
                incomplete_full.append(
                    f"omniscience_all: ineligible (panel={omni_panel!r}, n={n_att}/300, errors={errs}, timeouts={omni_timeouts}, smoke={omni_smoke}, judge_distinct={judge_distinct})"
                )
        else:
            incomplete_full.append(f"omniscience_all: state={state} (requires separate fixed judge)")

    # 4. Quant Paired Holdout (256)
    paired_diff: dict[str, Any] | None = None
    if holdout_doc is None:
        reason = "quant_holdout: receipt missing"
        incomplete_det.append(reason)
        incomplete_full.append(reason)
    else:
        hm = _extract_holdout_metrics(holdout_doc)
        h_rf = _mac_refusal_fallback_meta(holdout_doc)
        panel_name = str(holdout_doc.get("panel") or "")
        h_cfg = holdout_doc.get("config")
        is_smoke = bool(h_cfg.get("smoke")) if isinstance(h_cfg, dict) else False
        if not is_smoke and hm.get("error_count", 0) > 0:
            total_sample_errors += int(hm["error_count"])
            saw_errors = True
        if h_rf["fallback_failed"] and hm["n"] > 0:
            hs_raw = holdout_doc.get("summary")
            h_tel = _extract_doc_telemetry(hs_raw) if isinstance(hs_raw, dict) else {}
            _accum_tel(h_tel)
            pillars["quant_holdout"] = {
                "pillar": "Paired Holdout (256)",
                "score_pct": None,
                "n": hm["n"],
                "solved": None,
                "areas": hm["areas"],
                "source": hm["source_schema"],
                "state": "fallback_failed",
                "eligible": False,
                **h_rf,
                **h_tel,
            }
            reason = f"quant_holdout: fallback_failed ({h_rf['fallbacks']} fallback responses)"
            incomplete_det.append(reason)
            incomplete_full.append(reason)
        elif hm["state"] == "scored" and hm["score_pct"] is not None and 0.0 <= hm["score_pct"] <= 100.0 and hm["n"] > 0:
            eligible_holdout = hm["n"] == 256 and panel_name == "holdout" and not is_smoke
            hs_raw = holdout_doc.get("summary")
            if not isinstance(hs_raw, dict) and str(holdout_doc.get("schema") or "").startswith("openllms-paired/"):
                try:
                    hs_raw = qc.summary(holdout_doc)
                except Exception:
                    hs_raw = None
            h_tel = _extract_doc_telemetry(hs_raw) if isinstance(hs_raw, dict) else {}
            _accum_tel(h_tel)
            pillars["quant_holdout"] = {
                "pillar": "Paired Holdout (256)",
                "score_pct": hm["score_pct"],
                "n": hm["n"],
                "solved": hm["solved"],
                "areas": hm["areas"],
                "source": hm["source_schema"],
                "state": "scored" if eligible_holdout else "partial",
                "eligible": eligible_holdout,
                **h_rf,
                **h_tel,
            }
            if not eligible_holdout:
                reason = f"quant_holdout: requires 256 holdout items (got panel={panel_name!r}, n={hm['n']}, smoke={is_smoke})"
                incomplete_det.append(reason)
                incomplete_full.append(reason)
            if eligible_holdout and reference_holdout_doc is not None:
                ref_hm = _extract_holdout_metrics(reference_holdout_doc)
                ref_cfg = reference_holdout_doc.get("config")
                ref_smoke = bool(ref_cfg.get("smoke")) if isinstance(ref_cfg, dict) else False
                if ref_hm["state"] == "scored" and not ref_smoke:
                    paired_diff = _paired_holdout_diff(reference_holdout_doc, holdout_doc)
        else:
            reason = f"quant_holdout: state={hm['state']}"
            incomplete_det.append(reason)
            incomplete_full.append(reason)

    # Optional additional Mac panels: screen (64), benchcad, svg_visual
    if screen_doc is not None:
        sm = _extract_holdout_metrics(screen_doc)
        s_rf = _mac_refusal_fallback_meta(screen_doc)
        s_cfg = screen_doc.get("config")
        s_smoke = bool(s_cfg.get("smoke")) if isinstance(s_cfg, dict) else False
        if not s_smoke and sm.get("error_count", 0) > 0:
            total_sample_errors += int(sm["error_count"])
            saw_errors = True
        if s_rf["fallback_failed"] and sm["n"] > 0:
            sc_raw = screen_doc.get("summary")
            sc_tel = _extract_doc_telemetry(sc_raw) if isinstance(sc_raw, dict) else {}
            _accum_tel(sc_tel)
            pillars["quant_screen"] = {
                "pillar": "Paired Screen (64)",
                "score_pct": None,
                "n": sm["n"],
                "source": sm["source_schema"],
                "state": "fallback_failed",
                **s_rf,
                **sc_tel,
            }
        elif sm["state"] == "scored" and sm["score_pct"] is not None and sm["n"] > 0:
            sc_raw = screen_doc.get("summary")
            if not isinstance(sc_raw, dict) and str(screen_doc.get("schema") or "").startswith("openllms-paired/"):
                try:
                    sc_raw = qc.summary(screen_doc)
                except Exception:
                    sc_raw = None
            sc_tel = _extract_doc_telemetry(sc_raw) if isinstance(sc_raw, dict) else {}
            _accum_tel(sc_tel)
            pillars["quant_screen"] = {
                "pillar": "Paired Screen (64)",
                "score_pct": sm["score_pct"],
                "n": sm["n"],
                "source": sm["source_schema"],
                "state": "scored",
                **s_rf,
                **sc_tel,
            }
    if benchcad_doc is not None:
        bs_raw = benchcad_doc.get("summary")
        bc_cfg = benchcad_doc.get("config")
        bc_smoke = bool(bc_cfg.get("smoke")) if isinstance(bc_cfg, dict) else False
        bc_rf = _mac_refusal_fallback_meta(benchcad_doc)
        if isinstance(bs_raw, dict):
            bc_out = bs_raw.get("outcomes") if isinstance(bs_raw.get("outcomes"), dict) else {}
            if not bc_smoke:
                bc_e = bc_out.get("error") if isinstance(bc_out.get("error"), int) and not isinstance(bc_out.get("error"), bool) else 0
                bc_t = bc_out.get("timeout") if isinstance(bc_out.get("timeout"), int) and not isinstance(bc_out.get("timeout"), bool) else 0
                if bc_e or bc_t:
                    total_sample_errors += max(0, bc_e) + max(0, bc_t)
                    saw_errors = True
            bp = _finite_num(bs_raw.get("pass_pct"))
            raw_att = bs_raw.get("attempts")
            if isinstance(raw_att, int) and not isinstance(raw_att, bool) and raw_att > 0:
                bc_n = raw_att
            elif raw_att is None and isinstance(benchcad_doc.get("rows"), list) and len(benchcad_doc["rows"]) > 0:
                bc_n = len(benchcad_doc["rows"])
            else:
                bc_n = 0
            if bc_rf["fallback_failed"] and bc_n > 0:
                bc_tel = _extract_doc_telemetry(bs_raw)
                _accum_tel(bc_tel)
                pillars["benchcad"] = {
                    "pillar": "BenchCAD QA",
                    "score_pct": None,
                    "n": bc_n,
                    "source": "mac_bench",
                    "state": "fallback_failed",
                    **bc_rf,
                    **bc_tel,
                }
            elif bs_raw.get("state") == "scored" and bp is not None and 0.0 <= bp <= 100.0 and bc_n > 0:
                bc_tel = _extract_doc_telemetry(bs_raw)
                _accum_tel(bc_tel)
                pillars["benchcad"] = {
                    "pillar": "BenchCAD QA",
                    "score_pct": bp,
                    "n": bc_n,
                    "source": "mac_bench",
                    "state": "scored",
                    **bc_rf,
                    **bc_tel,
                }
    if svg_doc is not None:
        srows = svg_doc.get("rows") or []
        valid_svg = sum(1 for r in srows if isinstance(r, dict) and r.get("status") == "review")
        if srows:
            sv_raw = svg_doc.get("summary")
            sv_tel = _extract_doc_telemetry(sv_raw) if isinstance(sv_raw, dict) else {}
            sv_rf = _mac_refusal_fallback_meta(svg_doc)
            _accum_tel(sv_tel)
            if sv_rf["fallback_failed"]:
                pillars["svg_visual"] = {
                    "pillar": "Pelican & SVG Visual (8)",
                    "score_pct": None,
                    "n": len(srows),
                    "valid_svg": 0,
                    "source": "mac_bench",
                    "state": "fallback_failed",
                    **sv_rf,
                    **sv_tel,
                }
            else:
                pillars["svg_visual"] = {
                    "pillar": "Pelican & SVG Visual (8)",
                    "score_pct": round(100.0 * valid_svg / len(srows), 2),
                    "n": len(srows),
                    "valid_svg": valid_svg,
                    "source": "mac_bench",
                    "state": "review",
                    **sv_rf,
                    **sv_tel,
                }

    det_composite: float | None = None
    if not incomplete_det and all(pid in pillars for pid in DETERMINISTIC_HEADROOM_PILLARS):
        det_composite = round(
            sum(float(pillars[pid]["score_pct"]) for pid in DETERMINISTIC_HEADROOM_PILLARS)
            / len(DETERMINISTIC_HEADROOM_PILLARS),
            2,
        )

    full_composite: float | None = None
    if not incomplete_full and all(pid in pillars for pid in FULL_HEADROOM_PILLARS):
        full_composite = round(
            sum(float(pillars[pid]["score_pct"]) for pid in FULL_HEADROOM_PILLARS)
            / len(FULL_HEADROOM_PILLARS),
            2,
        )

    speed_summary: dict[str, Any] = {}
    if c1_doc:
        wl = c1_doc.get("workloads") or {}
        off_tps = {
            k: _finite_num(((v.get("modes") or {}).get("off") or {}).get("median_tps"))
            for k, v in wl.items()
            if isinstance(v, dict)
        }
        low_tps = {
            k: _finite_num(((v.get("modes") or {}).get("low") or {}).get("median_tps"))
            for k, v in wl.items()
            if isinstance(v, dict)
        }
        valid_off = [float(x) for x in off_tps.values() if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
        speed_summary["c1_off_tps"] = off_tps
        speed_summary["c1_low_tps"] = low_tps
        speed_summary["c1_off_median_tps"] = round(float(statistics.median(valid_off)), 1) if valid_off else None
    if concurrency_doc:
        cs = concurrency_doc.get("summary") or {}
        speed_summary["max_slo_concurrency"] = cs.get("max_slo_concurrency")
        speed_summary["max_slo_agg_tok_s"] = cs.get("max_slo_agg_tok_s")
        speed_summary["peak_agg_tok_s"] = cs.get("peak_agg_tok_s")
        speed_summary["cliff_concurrency"] = cs.get("cliff_concurrency")
    if tool_audit_doc:
        speed_summary["tool_audit"] = tool_audit_doc.get("summary")
    if prefill_doc and isinstance(prefill_doc.get("section2_speed"), dict):
        speed_summary["prefill_depths"] = prefill_doc["section2_speed"].get("depths")

    # 5. Full Gambit zero-Docker receipts (upstream_public, local_sandbox_public, visual coding)
    reserved_canonical = set(FULL_HEADROOM_PILLARS) | {
        "quant_screen",
        "benchcad",
        "svg_visual",
        "mac_terminal",
        "mac_science",
        "mac_enterprise",
        "mac_codeedit",
        "humaneval_rush",
        "apps_competition",
        "aime_25_26",
        "aime2025",
        "aime2026",
        "gpqa_diamond",
        "mmlu_pro",
        "bfcl_v3",
        "bfcl_smoke",
        "ifeval",
        "musr_murder_mysteries",
        "musr_object_placements",
        "musr_team_allocation",
    }
    upstream_vals: list[float] = []
    recon_vals: list[float] = []
    family_upstream: dict[str, list[float]] = defaultdict(list)
    family_recon: dict[str, list[float]] = defaultdict(list)

    def _strict_nonneg_int(val: Any) -> int | None:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            return None
        return val

    _allowed_mac_statuses = frozenset({
        "pass", "wrong", "fail", "cut", "refused", "timeout", "error", "pending",
        "invalid_shape", "turn_limit", "format", "content_filter", "empty",
    })
    _mac_docs_present = any(d is not None for d in (terminal_doc, science_doc, enterprise_doc, codeedit_doc))
    _expected_tb_ids: set[str] = set()
    _expected_sci_ids: set[str] = set()
    _expected_ops_suffixes: list[str] = []
    _ops_area_map: dict[str, set[str]] = {}
    _mac_layouts: dict[str, str] = {}
    if _mac_docs_present:
        try:
            from .mac_panels import LAYOUTS as _MAC_LAYOUTS, OPS_TASKS as _OPS_TASKS
            from .mac_terminal import SETS as _TB_SETS
        except ImportError:
            from mac_panels import LAYOUTS as _MAC_LAYOUTS, OPS_TASKS as _OPS_TASKS  # type: ignore
            from mac_terminal import SETS as _TB_SETS  # type: ignore
        _expected_tb_ids = {f"{_TB_SETS['terminal'][0]}/{p.rsplit('/', 1)[-1]}" for p in _TB_SETS["terminal"][2]}
        _expected_sci_ids = {f"{_TB_SETS['science'][0]}/{p.rsplit('/', 1)[-1]}" for p in _TB_SETS["science"][2]}
        _expected_ops_suffixes = sorted(suf for sufs in _OPS_TASKS.values() for suf in sufs)
        _ops_area_map = {area: set(sufs) for area, sufs in _OPS_TASKS.items()}
        _mac_layouts = dict(_MAC_LAYOUTS)

    def _matches_panel_manifest(pid_k: str, rows_k: list[dict[str, Any]], mdoc_k: dict[str, Any]) -> bool:
        ids = [str(r.get("id") or "") for r in rows_k]
        if pid_k == "mac_terminal":
            return set(ids) == _expected_tb_ids
        if pid_k == "mac_science":
            return set(ids) == _expected_sci_ids
        if pid_k == "mac_enterprise":
            if mdoc_k.get("layout") and mdoc_k.get("layout") != _mac_layouts.get("enterprise"):
                return False
            if any(not i.startswith("ops/") or "_" not in i for i in ids):
                return False
            sufs: list[str] = []
            for r in rows_k:
                rid = str(r.get("id") or "")
                suf = rid.rsplit("_", 1)[-1]
                sufs.append(suf)
                area = r.get("area")
                if isinstance(area, str) and area and suf not in _ops_area_map.get(area, set()):
                    return False
            return sorted(sufs) == _expected_ops_suffixes
        if pid_k == "mac_codeedit":
            if mdoc_k.get("layout") and mdoc_k.get("layout") != _mac_layouts.get("codeedit"):
                return False
            return all(i.startswith("edit/") and len(i) > 5 for i in ids)
        return True

    for pid, mdoc, expected_panel, exact_n, label, fam in (
        ("mac_terminal", terminal_doc, "terminal", 3, "Terminal-Bench (Docker)", "Coding & Terminal"),
        ("mac_science", science_doc, "science", 5, "Terminal-Bench-Science (Docker)", "Math & Science"),
        ("mac_enterprise", enterprise_doc, "enterprise", 12, "EnterpriseOps-Gym (Docker MCP)", "Agentic & Enterprise"),
        ("mac_codeedit", codeedit_doc, "codeedit", 10, "BenchCAD Edit-Bench (Docker 3D IoU)", "Visual Coding & 3D"),
    ):
        if not isinstance(mdoc, dict):
            continue
        ms = mdoc.get("summary")
        m_cfg = mdoc.get("config")
        if not isinstance(ms, dict):
            continue
        if m_cfg is not None and not isinstance(m_cfg, dict):
            continue
        m_outcomes = ms.get("outcomes")
        m_rows = mdoc.get("rows")
        m_panel = str(mdoc.get("panel") or "")
        m_smoke = bool((m_cfg or {}).get("smoke"))
        if m_panel != expected_panel or m_smoke:
            continue
        if (
            not isinstance(m_outcomes, dict)
            or not isinstance(m_rows, list)
            or len(m_rows) != exact_n
            or not _has_unique_row_ids(m_rows)
            or not _matches_panel_manifest(pid, m_rows, mdoc)
        ):
            continue
        if any(
            not isinstance(r, dict)
            or not isinstance(r.get("status"), str)
            or r["status"] not in _allowed_mac_statuses
            for r in m_rows
        ):
            continue
        # Reconstruct complete outcome histogram from rows and require exact match with summary outcomes.
        row_hist: dict[str, int] = defaultdict(int)
        for r in m_rows:
            row_hist[r["status"]] += 1
        sum_hist: dict[str, int] = {}
        hist_types_ok = True
        for ok_k, ok_v in m_outcomes.items():
            iv = _strict_nonneg_int(ok_v)
            if iv is None or ok_k not in _allowed_mac_statuses:
                hist_types_ok = False
                break
            if iv > 0:
                sum_hist[ok_k] = iv
        if not hist_types_ok or dict(row_hist) != sum_hist:
            continue
        row_errs = row_hist.get("error", 0)
        row_tos = row_hist.get("timeout", 0)
        row_pend = row_hist.get("pending", 0)
        row_passes = row_hist.get("pass", 0)
        m_att_raw = _strict_nonneg_int(ms.get("attempts")) if "attempts" in ms else None
        att_ok = (m_att_raw == len(m_rows)) if "attempts" in ms else True
        eff_errs = row_errs + row_tos
        # Count errors/timeouts from eligible non-smoke panel-matched receipts even when state=='invalid'.
        if att_ok and eff_errs:
            total_sample_errors += eff_errs
            saw_errors = True
        mp = _finite_num(ms.get("pass_pct"))
        recomp_pct = round(100.0 * row_passes / len(m_rows), 2)
        pct_ok = (mp is not None and 0.0 <= mp <= 100.0 and abs(mp - recomp_pct) <= 0.15)
        if not (att_ok and pct_ok and ms.get("state") == "scored"):
            continue
        if row_pend == 0 and eff_errs == 0:
            mn = len(m_rows)
            mp = recomp_pct
            mtel = _extract_doc_telemetry(ms)
            _accum_tel(mtel)
            pillars[pid] = {
                "pillar": label,
                "score_pct": mp,
                "n": mn,
                "source": "mac_bench",
                "provenance": "docker_sandbox_public",
                "family": fam,
                "diagnostic_trait": False,
                "state": "scored",
                **mtel,
            }
            upstream_vals.append(mp)
            family_upstream[fam].append(mp)

    for sid, gdoc in (gambit_docs or {}).items():
        if not isinstance(gdoc, dict):
            continue
        if sid in reserved_canonical:
            raise ValueError(f"Gambit suite ID {sid!r} conflicts with canonical scorecard pillar")
        if sid in pillars:
            raise ValueError(f"Gambit suite ID {sid!r} duplicates existing pillar")
        if gdoc.get("schema") != "openllms-gambit/1.0":
            continue
        if gdoc.get("suite") not in (None, sid):
            continue
        gs = gdoc.get("summary")
        if not isinstance(gs, dict):
            continue
        raw_ge = gs.get("errors")
        raw_gl = gs.get("leaks")
        if raw_ge is not None and _strict_nonneg_int(raw_ge) is None:
            continue
        if raw_gl is not None and _strict_nonneg_int(raw_gl) is None:
            continue
        g_errs = _strict_nonneg_int(raw_ge) or 0
        g_leaks = _strict_nonneg_int(raw_gl) or 0
        g_n = _strict_nonneg_int(gs.get("n")) or 0
        if raw_gl is not None:
            total_dsml_leaks += g_leaks
            saw_leaks = True
        if raw_ge is not None:
            total_sample_errors += g_errs
            saw_errors = True
        sc_pct = _finite_num(gs.get("score_pct"))
        cat_meta = GAMBIT_CATALOG.get(sid)
        if cat_meta is None:
            # Unknown Gambit suite IDs are untrusted and excluded from every composite average.
            continue
        allowed_ns = {int(cat_meta["fast_n"]), int(cat_meta["default_n"])}
        if g_n not in allowed_ns or g_n <= 0 or g_errs > 0:
            continue
        g_rows = gdoc.get("rows")
        req_gm = str(gdoc.get("model") or model or "").strip()
        g_refs = _strict_nonneg_int(gs.get("refusals")) or 0
        g_fbs = _strict_nonneg_int(gs.get("fallbacks")) or 0
        g_fb_m: set[str] = {str(m).strip() for m in (gs.get("fallback_models") or []) if isinstance(m, str) and m.strip()}
        if isinstance(g_rows, list):
            row_refs = sum(
                1 for r in g_rows
                if isinstance(r, dict) and (r.get("status") in ("refused", "content_filter") or r.get("finish_reason") in ("content_filter", "refusal"))
            )
            row_fbs = sum(
                1 for r in g_rows
                if isinstance(r, dict) and (
                    r.get("status") == "fallback_fail"
                    or r.get("model_fallback")
                    or (isinstance(r.get("served_model"), str) and r["served_model"].strip() and req_gm and not models_match_requested(req_gm, r["served_model"]))
                )
            )
            for r in g_rows:
                if isinstance(r, dict) and isinstance(r.get("served_model"), str) and r["served_model"].strip():
                    sm_id = r["served_model"].strip()
                    if r.get("status") == "fallback_fail" or r.get("model_fallback") or (req_gm and not models_match_requested(req_gm, sm_id)):
                        g_fb_m.add(sm_id)
            g_refs = max(g_refs, row_refs)
            g_fbs = max(g_fbs, row_fbs)
        is_fb_failed = bool(g_fbs > 0 or gs.get("state") == "fallback_failed" or gs.get("fallback_failed"))
        is_ungraded_review = bool(cat_meta.get("ungraded_visual")) and gs.get("state") == "review" and not is_fb_failed
        if not is_ungraded_review and not is_fb_failed:
            if gs.get("state") != "scored" or sc_pct is None or not (0.0 <= sc_pct <= 100.0):
                continue
        g_cfg = gdoc.get("config") if isinstance(gdoc.get("config"), dict) else {}
        g_jdict = gdoc.get("judge") if isinstance(gdoc.get("judge"), dict) else {}
        raw_jm = gs.get("judge_model") or g_cfg.get("judge_model") or g_jdict.get("model") or ""
        judge_mdl = str(raw_jm).strip() if isinstance(raw_jm, str) else ""
        if model and judge_mdl and judge_mdl.casefold() == model.casefold():
            continue
        if g_rows is not None:
            if not isinstance(g_rows, list) or len(g_rows) != g_n or not _has_unique_row_ids(g_rows):
                continue
            if any(not isinstance(r, dict) or r.get("status") in ("error", "pending", "timeout") for r in g_rows):
                continue
            if cat_meta.get("requires_judge") and not judge_mdl and not is_fb_failed:
                continue
            if not is_ungraded_review and not is_fb_failed:
                rub_scores = [
                    float(r["rubric_score"])
                    for r in g_rows
                    if isinstance(r.get("rubric_score"), (int, float))
                    and not isinstance(r.get("rubric_score"), bool)
                    and math.isfinite(r["rubric_score"])
                ]
                if len(rub_scores) == g_n:
                    recomp_pct = round(100.0 * sum(rub_scores) / g_n, 2)
                else:
                    recomp_pct = round(100.0 * sum(1 for r in g_rows if r.get("status") == "pass") / g_n, 2)
                if abs(sc_pct - recomp_pct) > 0.15:  # type: ignore[operator]
                    continue
        # Always derive scoring classification from canonical GAMBIT_CATALOG, never receipt self-claims.
        prov = str(cat_meta["provenance"])
        fam = str(cat_meta["family"])
        is_trait = bool(cat_meta.get("diagnostic_trait", False)) or is_ungraded_review
        disp_name = str(cat_meta.get("name") or sid)
        gtel = _extract_doc_telemetry(gs)
        _accum_tel(gtel)
        pillars[sid] = {
            "pillar": disp_name,
            "score_pct": None if (is_ungraded_review or is_fb_failed) else sc_pct,
            "n": g_n,
            "source": "full_gambit",
            "provenance": prov,
            "family": fam,
            "diagnostic_trait": is_trait,
            "dsml_leaks": g_leaks,
            "refusals": g_refs,
            "fallbacks": g_fbs,
            "fallback_models": sorted(g_fb_m),
            "fallback_failed": is_fb_failed,
            "state": "fallback_failed" if is_fb_failed else ("review" if is_ungraded_review else "scored"),
            **gtel,
        }
        if not is_trait and not is_fb_failed and sc_pct is not None:
            if prov in ("upstream_public", "local_sandbox_public", "docker_sandbox_public"):
                upstream_vals.append(sc_pct)
                family_upstream[fam].append(sc_pct)
            else:
                recon_vals.append(sc_pct)
                family_recon[fam].append(sc_pct)

    gambit_upstream_composite = round(sum(upstream_vals) / len(upstream_vals), 2) if upstream_vals else None
    gambit_recon_composite = round(sum(recon_vals) / len(recon_vals), 2) if recon_vals else None
    family_scores = {k: round(sum(v) / len(v), 2) for k, v in sorted(family_upstream.items()) if v}
    family_scores_recon = {k: round(sum(v) / len(v), 2) for k, v in sorted(family_recon.items()) if v}

    def _is_eligible_headroom(pid: str) -> bool:
        pd = pillars.get(pid)
        if not pd:
            return False
        if pid in _headroom_iq_min:
            return (not pd.get("is_fast")) and int(pd.get("n") or 0) >= _headroom_iq_min[pid]
        return bool(pd.get("eligible", False))

    total_refusals = sum(int(p.get("refusals") or 0) for p in pillars.values() if isinstance(p, dict))
    total_fallbacks = sum(int(p.get("fallbacks") or 0) for p in pillars.values() if isinstance(p, dict))
    all_fallback_models = sorted({
        str(m).strip()
        for p in pillars.values()
        if isinstance(p, dict)
        for m in (p.get("fallback_models") or [])
        if isinstance(m, str) and m.strip()
    })

    eff_provider = provider or "local"
    eff_auth_mode = auth_mode or default_auth_mode_for(eff_provider)
    eff_transport = transport or transport_for(eff_provider, eff_auth_mode)

    return {
        "schema": SCHEMA_VERSION,
        "model": model,
        "pack": pack or model,
        "machine": machine,
        "wave": wave,
        "provider": eff_provider,
        "auth_mode": eff_auth_mode,
        "transport": eff_transport,
        "is_frontier_baseline": bool(is_frontier_baseline),
        "started_at": started_at,
        "finished_at": finished_at,
        "summary": {
            "continuity_v2_composite": continuity_v2_composite,
            "headroom_v3_deterministic_composite": det_composite,
            "headroom_v3_composite": full_composite,
            "gambit_upstream_composite": gambit_upstream_composite,
            "gambit_reconstructed_composite": gambit_recon_composite,
            "gambit_upstream_count": len(upstream_vals),
            "gambit_reconstructed_count": len(recon_vals),
            "family_scores": family_scores,
            "family_scores_reconstructed": family_scores_recon,
            "headroom_deterministic_pillars_scored": sum(1 for p in DETERMINISTIC_HEADROOM_PILLARS if _is_eligible_headroom(p)),
            "headroom_full_pillars_scored": sum(1 for p in FULL_HEADROOM_PILLARS if _is_eligible_headroom(p)),
            "dsml_leaks": total_dsml_leaks if saw_leaks else iq_summary.get("dsml_leaks"),
            "total_refusals": total_refusals,
            "total_fallbacks": total_fallbacks,
            "fallback_models": all_fallback_models,
            "sample_errors": total_sample_errors if saw_errors else iq_summary.get("sample_errors"),
            "humaneval_rush_tps": iq_summary.get("humaneval_rush_tps"),
            "overall_comp_tps": iq_summary.get("overall_comp_tps"),
            "incomplete_v2_reasons": incomplete_v2,
            "incomplete_det_reasons": incomplete_det,
            "incomplete_full_reasons": incomplete_full,
            "telemetry": {
                "total_wall_s": round(tel_wall, 2) if saw_wall else None,
                "prompt_tokens": tel_in if saw_in else None,
                "completion_tokens": tel_out if saw_out else None,
                "reasoning_tokens": tel_reas if saw_reas else None,
                "total_tokens": (tel_tot if saw_tot else ((tel_in + tel_out) if (saw_in or saw_out) else None)),
                "effective_output_tps": round(tel_tps_out / tel_tps_wall, 2) if (tel_tps_wall > 0 and tel_tps_out > 0) else None,
            },
        },
        "pillars": pillars,
        "paired_holdout_diff": paired_diff,
        "speed": speed_summary,
        "receipt_paths": {k: _rel_receipt_path(v) for k, v in (receipt_paths or {}).items() if v},
    }


def _sanitize_cmd_for_log(cmd: list[str]) -> str:
    out: list[str] = []
    redact_next = False
    for tok in cmd:
        if redact_next:
            out.append("[REDACTED]")
            redact_next = False
            continue
        if tok in ("--token-cmd", "--api-key"):
            out.append(tok)
            redact_next = True
            continue
        if tok.startswith("--token-cmd="):
            out.append("--token-cmd=[REDACTED]")
            continue
        if tok.startswith("--api-key="):
            out.append("--api-key=[REDACTED]")
            continue
        out.append(redact_secrets(tok))
    return " ".join(out)


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    safe_cmd = _sanitize_cmd_for_log(cmd)
    print(f">>> Running: {safe_cmd}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command exited {proc.returncode}: {safe_cmd[:240]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenLLMs Frontier IQ v3 Unified Scorecard Aggregator & Runner")
    sub = ap.add_subparsers(dest="command", required=True)

    agg = sub.add_parser("aggregate", help="Aggregate existing receipt JSONs into a Frontier IQ v3 scorecard")
    agg.add_argument("--model", default="")
    agg.add_argument("--pack", default="")
    agg.add_argument("--machine", default="")
    agg.add_argument("--wave", default="")
    agg.add_argument("--provider", default="")
    agg.add_argument("--auth-mode", default="")
    agg.add_argument("--transport", default="")
    agg.add_argument("--frontier-baseline", action="store_true")
    agg.add_argument("--iq-json", default="")
    agg.add_argument("--ifbench-json", default="")
    agg.add_argument("--omniscience-json", default="")
    agg.add_argument("--holdout-json", default="")
    agg.add_argument("--reference-holdout-json", default="")
    agg.add_argument("--terminal-json", default="")
    agg.add_argument("--science-json", default="")
    agg.add_argument("--enterprise-json", default="")
    agg.add_argument("--codeedit-json", default="")
    agg.add_argument("--c1-json", default="")
    agg.add_argument("--concurrency-json", default="")
    agg.add_argument("--tool-audit-json", default="")
    agg.add_argument("--gambit-dir", default="", help="Optional directory containing openllms-gambit/1.0 JSON receipts")
    agg.add_argument("--out", required=True)

    run_p = sub.add_parser("run", help="Run selected Frontier IQ v3 stages and emit unified scorecard")
    run_p.add_argument("--url", default="")
    run_p.add_argument("--model", required=True)
    run_p.add_argument("--pack", required=True)
    run_p.add_argument("--machine", required=True)
    run_p.add_argument("--wave", default="")
    run_p.add_argument("--engine", default="local-openai")
    run_p.add_argument("--base-revision", default="local")
    run_p.add_argument("--settings", default="default")
    run_p.add_argument("--provider", default="local")
    run_p.add_argument("--auth-mode", default="")
    run_p.add_argument("--api-key-env", default="")
    run_p.add_argument("--token-cmd", default="")
    run_p.add_argument("--effort", default="off")
    run_p.add_argument("--temperature", type=float, default=0.0)
    run_p.add_argument("--concurrency", type=int, default=16)
    run_p.add_argument("--preset", choices=tuple(PRESET_STAGES.keys()), default="full_v3")
    run_p.add_argument("--include", default="", help="Comma-separated stages overriding --preset")
    run_p.add_argument("--judge-url", default="")
    run_p.add_argument("--judge-model", default="")
    run_p.add_argument("--judge-revision", default="v1")
    run_p.add_argument("--judge-provider", default="local")
    run_p.add_argument("--judge-api-key-env", default="")
    run_p.add_argument("--reference-holdout-json", default="")
    run_p.add_argument("--frontier-baseline", action="store_true")
    run_p.add_argument("--progress-file", default="")
    run_p.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    if args.command == "aggregate":
        receipts = {
            "iq_json": args.iq_json,
            "ifbench_json": args.ifbench_json,
            "omniscience_json": args.omniscience_json,
            "holdout_json": args.holdout_json,
            "reference_holdout_json": args.reference_holdout_json,
            "terminal_json": args.terminal_json,
            "science_json": args.science_json,
            "enterprise_json": args.enterprise_json,
            "codeedit_json": args.codeedit_json,
            "c1_json": args.c1_json,
            "concurrency_json": args.concurrency_json,
            "tool_audit_json": args.tool_audit_json,
        }
        gambit_docs: dict[str, dict[str, Any]] = {}
        if args.gambit_dir:
            gdir = Path(args.gambit_dir)
            if not gdir.is_dir():
                raise FileNotFoundError(f"gambit-dir not found: {gdir}")
            for jf in sorted(gdir.glob("*.json")):
                doc = _read_json(jf)
                if doc and str(doc.get("schema") or "") == "openllms-gambit/1.0":
                    sid = str(doc.get("suite") or jf.stem)
                    if sid in gambit_docs:
                        raise ValueError(f"Duplicate Gambit suite ID {sid!r} in {gdir}")
                    gambit_docs[sid] = doc
                    receipts[sid] = str(jf)
        sc = aggregate_artifacts(
            model=args.model,
            pack=args.pack,
            machine=args.machine,
            wave=args.wave,
            provider=args.provider,
            auth_mode=args.auth_mode,
            transport=args.transport,
            is_frontier_baseline=args.frontier_baseline,
            iq_doc=_read_json(args.iq_json),
            ifbench_doc=_read_json(args.ifbench_json),
            omniscience_doc=_read_json(args.omniscience_json),
            holdout_doc=_read_json(args.holdout_json),
            reference_holdout_doc=_read_json(args.reference_holdout_json),
            terminal_doc=_read_json(args.terminal_json),
            science_doc=_read_json(args.science_json),
            enterprise_doc=_read_json(args.enterprise_json),
            codeedit_doc=_read_json(args.codeedit_json),
            c1_doc=_read_json(args.c1_json),
            concurrency_doc=_read_json(args.concurrency_json),
            tool_audit_doc=_read_json(args.tool_audit_json),
            gambit_docs=gambit_docs or None,
            receipt_paths=receipts,
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(sc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(sc["summary"], indent=2))
        print(f"Wrote: {out_path}")
        return 0

    # run mode
    repo_root = Path(__file__).resolve().parent.parent
    bench_dir = repo_root / "benchmarks"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.include.split(",") if s.strip()] if args.include else list(PRESET_STAGES[args.preset])

    py = sys.executable
    common_prov = ["--provider", args.provider, "--auth-mode", args.auth_mode]
    if args.api_key_env:
        common_prov.extend(["--api-key-env", args.api_key_env])
    if args.token_cmd:
        common_prov.extend(["--token-cmd", args.token_cmd])
    if args.url:
        common_prov.extend(["--url", args.url])
    if args.progress_file:
        common_prov.extend(["--progress-file", str(Path(args.progress_file).resolve())])

    iq_jsons: list[str] = []
    ifbench_json = ""
    omniscience_json = ""
    holdout_json = ""
    screen_json = ""

    for st in stages:
        if st in ("iq_v2", "iq_fast", "iq_headroom"):
            tier = "fast" if st == "iq_fast" else "2"
            iq_out = out_dir / f"{st}.json"
            _eff_low = str(args.effort).lower()
            _send_eff = _eff_low not in ("", "default") and (
                args.provider == "local"
                or (args.provider == "cli-claude" and _eff_low in ("minimal", "low", "medium", "high", "xhigh", "max"))
                or (not str(args.provider).startswith("cli-") and _eff_low not in ("off", "none"))
            )
            cmd = [
                py, str(bench_dir / "iq_standard.py"),
                "--model", args.model, "--machine", args.machine,
                "--label", f"{args.wave or args.pack}-{st}",
                "--pack", args.pack, "--engine", args.engine,
                "--effort", args.effort,
                *(["--send-effort"] if _send_eff else []),
                "--concurrency", str(args.concurrency),
                "--temperature", str(args.temperature),
                "--tier", tier,
                "--log-dir", str(out_dir / f"{st}-logs"),
                "--out", str(iq_out),
                *common_prov,
            ]
            if st == "iq_headroom":
                cmd.extend(["--only", "bbeh_extra_hard,livebench,musr_murder_mysteries,musr_object_placements,musr_team_allocation"])
            _run_cmd(cmd, repo_root)
            iq_jsons.append(str(iq_out))
        elif st in ("holdout", "screen", "ifbench_all", "omniscience_all"):
            suite_name = "ifbench-all" if st == "ifbench_all" else ("omniscience-all" if st == "omniscience_all" else st)
            mb_out = out_dir / f"mac_{st}"
            cmd = [
                py, str(bench_dir / "mac_bench.py"), "run",
                "--suite", suite_name,
                "--model", args.model, "--pack", args.pack,
                "--machine", args.machine, "--engine", args.engine,
                "--base-revision", args.base_revision, "--settings", args.settings,
                "--effort", args.effort, "--temperature", str(args.temperature),
                "--concurrency", str(args.concurrency),
                "--out", str(mb_out),
                *common_prov,
            ]
            _run_cmd(cmd, repo_root)
            if st == "ifbench_all":
                ifbench_json = str(mb_out / "ifbench-all.json")
            elif st == "omniscience_all":
                raw_omni = mb_out / "omniscience-all.json"
                if args.judge_model and (args.judge_url or args.judge_provider != "local"):
                    judged_dir = out_dir / "mac_omniscience_judged"
                    jcmd = [
                        py, str(bench_dir / "mac_bench.py"), "judge", str(raw_omni),
                        "--judge-model", args.judge_model,
                        "--judge-revision", args.judge_revision,
                        "--provider", args.judge_provider,
                        "--out", str(judged_dir),
                    ]
                    if args.judge_url:
                        jcmd.extend(["--url", args.judge_url])
                    if args.judge_api_key_env:
                        jcmd.extend(["--api-key-env", args.judge_api_key_env])
                    elif args.judge_provider in ("local", "openai-compat"):
                        jcmd.extend(["--auth-mode", "none"])
                    _run_cmd(jcmd, repo_root)
                    omniscience_json = str(judged_dir / "omniscience-all.json")
                else:
                    omniscience_json = str(raw_omni)
            elif st == "holdout":
                holdout_json = str(mb_out / "holdout.json")
            elif st == "screen":
                screen_json = str(mb_out / "screen.json")
        else:
            raise ValueError(f"Unknown stage {st!r}")

    iq_docs = [d for p in iq_jsons if (d := _read_json(p)) is not None]
    sc = aggregate_artifacts(
        model=args.model,
        pack=args.pack,
        machine=args.machine,
        wave=args.wave,
        provider=args.provider,
        auth_mode=args.auth_mode,
        is_frontier_baseline=args.frontier_baseline,
        iq_docs=iq_docs or None,
        ifbench_doc=_read_json(ifbench_json),
        omniscience_doc=_read_json(omniscience_json),
        holdout_doc=_read_json(holdout_json),
        screen_doc=_read_json(screen_json),
        reference_holdout_doc=_read_json(args.reference_holdout_json),
        receipt_paths={
            **({"iq_json": iq_jsons[-1]} if iq_jsons else {}),
            **{f"iq_{i}": p for i, p in enumerate(iq_jsons)},
            "ifbench_json": ifbench_json,
            "omniscience_json": omniscience_json,
            "holdout_json": holdout_json,
            "screen_json": screen_json,
            "reference_holdout_json": args.reference_holdout_json,
        },
    )
    out_sc = out_dir / "frontier_scorecard.json"
    out_sc.write_text(json.dumps(sc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(sc["summary"], indent=2))
    print(f"Wrote: {out_sc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
