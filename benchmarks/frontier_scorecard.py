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
except ImportError:
    _BENCH_DIR = Path(__file__).resolve().parent
    if str(_BENCH_DIR) not in sys.path:
        sys.path.insert(0, str(_BENCH_DIR))
    import quant_compare as qc  # type: ignore
    from provider_router import default_auth_mode_for, redact_secrets, transport_for  # type: ignore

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
    rows = doc.get("rows") or []
    total = len(rows)
    ids_ok = _has_unique_row_ids(rows)
    if schema.startswith("openllms-mac/"):
        summ = doc.get("summary") or {}
        counts = summ.get("outcomes") or {}
        state = str(summ.get("state") or "unknown")
        has_err = (
            total == 0
            or not ids_ok
            or int(counts.get("error") or 0) > 0
            or int(counts.get("pending") or 0) > 0
            or int(counts.get("timeout") or 0) > 0
        )
        eff_state = "invalid" if has_err else state
        solved = summ.get("solved")
        pass_pct = _finite_num(summ.get("pass_pct"))
        if pass_pct is None and isinstance(solved, int) and not isinstance(solved, bool) and total > 0:
            pass_pct = round(100.0 * solved / total, 2)
        return {
            "source_schema": schema,
            "state": eff_state,
            "n": total,
            "n_scored": total if eff_state == "scored" else 0,
            "solved": solved,
            "score_pct": pass_pct if eff_state == "scored" else None,
            "wall_clock_s": _finite_num(doc.get("wall_s")),
            "areas": _extract_holdout_area_breakdown(doc),
        }
    if schema.startswith("openllms-paired/"):
        summ = qc.summary(doc) if rows else {}
        counts = summ.get("outcomes") or {}
        has_err = (
            total == 0
            or not ids_ok
            or any(int(counts.get(k) or 0) > 0 for k in ("error", "pending", "timeout"))
        )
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
        }
    raise ValueError(f"Unrecognized holdout receipt schema: {schema!r}")


def _paired_holdout_diff(ref_doc: dict[str, Any], cand_doc: dict[str, Any]) -> dict[str, Any]:
    """Compute exact paired McNemar + Bonett-Price 95% CI across two holdout receipts."""
    ref_rows = ref_doc.get("rows") or []
    cand_rows = cand_doc.get("rows") or []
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
    scored_sources = (*all_iq_docs, ifbench_doc, holdout_doc, omniscience_doc, screen_doc, benchcad_doc, svg_doc, *(gambit_docs or {}).values())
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
        rmach = str(src.get("machine_id") or (src.get("config") or {}).get("machine") or "").strip()
        if rmach:
            cand_machines.add(rmach)
    for src in scored_sources:
        if not isinstance(src, dict):
            continue
        cfg = src.get("config") or {}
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
        if not machine:
            machine = str(src.get("machine_id") or (src.get("config") or {}).get("machine") or "")
        sc = src.get("serving_config") or src.get("config") or {}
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

    # 1. Continuity IQ v2 + merged individual iq_* receipts
    if not all_iq_docs:
        incomplete_v2.append("iq_v2 receipt missing")
    else:
        for doc in all_iq_docs:
            ds = dict(doc.get("summary") or {})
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
                pillars[pid] = row_meta

        if continuity_v2_composite is None:
            incomplete_v2.append("iq_v2 not complete Tier 2")

    # Enforce full Tier-2 item counts for headroom_v3_* pillars
    _headroom_iq_min = {"bbeh_extra_hard": 230, "livebench": 150, "musr_deductive": 150}
    for pid, min_n in _headroom_iq_min.items():
        pd = pillars.get(pid)
        if not pd:
            reason = f"{pid}: missing or unscored in iq receipt"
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
    else:
        summ = ifbench_doc.get("summary") or {}
        ifb_outcomes = summ.get("outcomes") or {}
        ifb_panel = str(ifbench_doc.get("panel") or "")
        ifb_smoke = bool((ifbench_doc.get("config") or {}).get("smoke"))
        ifb_timeouts = int(ifb_outcomes.get("timeout") or 0)
        state = str(summ.get("state") or "unknown")
        loose_pct = _finite_num(summ.get("pass_pct"))
        strict_pct = _finite_num(summ.get("strict_pct"))
        n_att = int(summ.get("attempts") or len(ifbench_doc.get("rows") or []))
        errs = int(ifb_outcomes.get("error") or 0)
        if errs:
            total_sample_errors += errs
            saw_errors = True
        panel_ok = (not ifb_panel) or ifb_panel.startswith("ifbench")
        if state == "scored" and loose_pct is not None and 0.0 <= loose_pct <= 100.0 and n_att > 0:
            eligible_ifb = panel_ok and (not ifb_smoke) and n_att >= 300 and errs == 0 and ifb_timeouts == 0
            pillars["ifbench_all"] = {
                "pillar": "IFBench (300)",
                "score_pct": loose_pct,
                "strict_pct": strict_pct,
                "loose_pct": loose_pct,
                "n": n_att,
                "source": "mac_bench",
                "state": "scored" if eligible_ifb else "partial",
                "eligible": eligible_ifb,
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
    else:
        summ = omniscience_doc.get("summary") or {}
        omni_outcomes = summ.get("outcomes") or {}
        omni_panel = str(omniscience_doc.get("panel") or "")
        omni_smoke = bool((omniscience_doc.get("config") or {}).get("smoke"))
        omni_timeouts = int(omni_outcomes.get("timeout") or 0)
        state = str(summ.get("state") or "unknown")
        acc_pct = _finite_num(summ.get("pass_pct"))
        halluc_pct = _finite_num(summ.get("hallucination_pct"))
        non_halluc = _finite_num(summ.get("non_hallucination_pct"))
        if non_halluc is None and halluc_pct is not None:
            non_halluc = round(100.0 - halluc_pct, 2)
        net_pct = _finite_num(summ.get("net_pct"))
        n_att = int(summ.get("attempts") or len(omniscience_doc.get("rows") or []))
        errs = int(omni_outcomes.get("error") or 0)
        if errs:
            total_sample_errors += errs
            saw_errors = True
        raw_judge_mdl = (omniscience_doc.get("judge") or {}).get("model") if isinstance(omniscience_doc.get("judge"), dict) else None
        judge_mdl = str(raw_judge_mdl).strip() if isinstance(raw_judge_mdl, str) else ""
        panel_ok = (not omni_panel) or omni_panel.startswith("omniscience")
        judge_distinct = bool(judge_mdl) and (not model or judge_mdl != model)
        if state == "scored" and acc_pct is not None and non_halluc is not None and 0.0 <= acc_pct <= 100.0 and 0.0 <= non_halluc <= 100.0 and n_att > 0:
            aa_idx = compute_aa_omniscience_index(acc_pct, non_halluc)
            eligible_omni = (
                panel_ok
                and (not omni_smoke)
                and n_att >= 300
                and errs == 0
                and omni_timeouts == 0
                and judge_distinct
            )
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
        panel_name = str(holdout_doc.get("panel") or "")
        is_smoke = bool((holdout_doc.get("config") or {}).get("smoke"))
        if hm["state"] == "scored" and hm["score_pct"] is not None and 0.0 <= hm["score_pct"] <= 100.0 and hm["n"] > 0:
            eligible_holdout = hm["n"] == 256 and panel_name == "holdout" and not is_smoke
            pillars["quant_holdout"] = {
                "pillar": "Paired Holdout (256)",
                "score_pct": hm["score_pct"],
                "n": hm["n"],
                "solved": hm["solved"],
                "areas": hm["areas"],
                "source": hm["source_schema"],
                "state": "scored" if eligible_holdout else "partial",
                "eligible": eligible_holdout,
            }
            if not eligible_holdout:
                reason = f"quant_holdout: requires 256 holdout items (got panel={panel_name!r}, n={hm['n']}, smoke={is_smoke})"
                incomplete_det.append(reason)
                incomplete_full.append(reason)
            if eligible_holdout and reference_holdout_doc is not None:
                ref_hm = _extract_holdout_metrics(reference_holdout_doc)
                ref_smoke = bool((reference_holdout_doc.get("config") or {}).get("smoke"))
                if ref_hm["state"] == "scored" and not ref_smoke:
                    paired_diff = _paired_holdout_diff(reference_holdout_doc, holdout_doc)
        else:
            reason = f"quant_holdout: state={hm['state']}"
            incomplete_det.append(reason)
            incomplete_full.append(reason)

    # Optional additional Mac panels: screen (64), benchcad, svg_visual
    if screen_doc is not None:
        sm = _extract_holdout_metrics(screen_doc)
        if sm["state"] == "scored" and sm["score_pct"] is not None and sm["n"] > 0:
            pillars["quant_screen"] = {
                "pillar": "Paired Screen (64)",
                "score_pct": sm["score_pct"],
                "n": sm["n"],
                "source": sm["source_schema"],
                "state": "scored",
            }
    if benchcad_doc is not None:
        bs = benchcad_doc.get("summary") or {}
        bp = _finite_num(bs.get("pass_pct"))
        if bs.get("state") == "scored" and bp is not None:
            pillars["benchcad"] = {
                "pillar": "BenchCAD QA",
                "score_pct": bp,
                "n": int(bs.get("attempts") or len(benchcad_doc.get("rows") or [])),
                "source": "mac_bench",
                "state": "scored",
            }
    if svg_doc is not None:
        srows = svg_doc.get("rows") or []
        valid_svg = sum(1 for r in srows if isinstance(r, dict) and r.get("status") == "review")
        if srows:
            pillars["svg_visual"] = {
                "pillar": "Pelican & SVG Visual (8)",
                "score_pct": round(100.0 * valid_svg / len(srows), 2),
                "n": len(srows),
                "valid_svg": valid_svg,
                "source": "mac_bench",
                "state": "review",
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
    for sid, gdoc in (gambit_docs or {}).items():
        if not isinstance(gdoc, dict):
            continue
        if sid in reserved_canonical:
            raise ValueError(f"Gambit suite ID {sid!r} conflicts with canonical scorecard pillar")
        if sid in pillars:
            raise ValueError(f"Gambit suite ID {sid!r} duplicates existing pillar")
        gs = gdoc.get("summary") or {}
        g_errs = int(gs.get("errors") or 0) if isinstance(gs.get("errors"), int) and not isinstance(gs.get("errors"), bool) else 0
        g_leaks = int(gs.get("leaks") or 0) if isinstance(gs.get("leaks"), int) and not isinstance(gs.get("leaks"), bool) else 0
        g_n = int(gs.get("n") or 0) if isinstance(gs.get("n"), int) and not isinstance(gs.get("n"), bool) else 0
        if isinstance(gs.get("leaks"), int) and not isinstance(gs.get("leaks"), bool):
            total_dsml_leaks += g_leaks
            saw_leaks = True
        if isinstance(gs.get("errors"), int) and not isinstance(gs.get("errors"), bool):
            total_sample_errors += g_errs
            saw_errors = True
        sc_pct = _finite_num(gs.get("score_pct"))
        if gs.get("state") != "scored" or sc_pct is None or not (0.0 <= sc_pct <= 100.0) or g_n <= 0 or g_errs > 0:
            continue
        prov = str(gdoc.get("provenance") or "open_reconstructed")
        fam = str(gdoc.get("family") or "Other")
        is_trait = bool(gdoc.get("diagnostic_trait"))
        pillars[sid] = {
            "pillar": gdoc.get("name") or sid,
            "score_pct": sc_pct,
            "n": g_n,
            "source": "full_gambit",
            "provenance": prov,
            "family": fam,
            "diagnostic_trait": is_trait,
            "dsml_leaks": g_leaks,
            "state": "scored",
        }
        if not is_trait:
            if prov in ("upstream_public", "local_sandbox_public"):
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
            "sample_errors": total_sample_errors if saw_errors else iq_summary.get("sample_errors"),
            "humaneval_rush_tps": iq_summary.get("humaneval_rush_tps"),
            "overall_comp_tps": iq_summary.get("overall_comp_tps"),
            "incomplete_v2_reasons": incomplete_v2,
            "incomplete_det_reasons": incomplete_det,
            "incomplete_full_reasons": incomplete_full,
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
            cmd = [
                py, str(bench_dir / "iq_standard.py"),
                "--model", args.model, "--machine", args.machine,
                "--label", f"{args.wave or args.pack}-{st}",
                "--pack", args.pack, "--engine", args.engine,
                "--effort", args.effort, "--send-effort",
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
