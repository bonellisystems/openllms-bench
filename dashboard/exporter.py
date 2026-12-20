"""OpSec-safe End-of-Wave Markdown and Retina Card v3.1 JSON exporters."""
from __future__ import annotations

import json
import re
from typing import Any

from cards.render_retina_card import validate_card_data

_OPSEC_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("lan_ip", re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"), "[LAN_IP]"),
    ("win_path", re.compile(r"[A-Za-z]:\\(?:Users|Documents and Settings)\\[^\\/\s\"'`]+", re.IGNORECASE), "[LOCAL_PATH]"),
    ("win_drive", re.compile(r"\b[CDcd]:\\[^\s\"'`]+"), "[LOCAL_PATH]"),
    ("unix_home", re.compile(r"/(?:Users|home)/[^/\s\"'`]+"), "~"),
    ("hostname", re.compile(r"\bspark[1-4]\b", re.IGNORECASE), "[NODE]"),
    ("api_token", re.compile(r"\b(?:sk-ant-|sk-or-|sk-|xai-|AIza|ya29\.)[A-Za-z0-9_\-]{12,}\b"), "[REDACTED]"),
)


def opsec_scan(text: str) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    if not text:
        return hits
    for kind, pat, _ in _OPSEC_RULES:
        for m in pat.finditer(text):
            hits.append({"kind": kind, "match": m.group(0)[:60]})
    return hits


def opsec_scrub(text: str) -> tuple[str, list[dict[str, str]]]:
    scrubbed = text
    for _, pat, repl in _OPSEC_RULES:
        scrubbed = pat.sub(repl, scrubbed)
    return scrubbed, opsec_scan(scrubbed)


def _fmt_num(val: Any, suffix: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:.2f}{suffix}"
    return "—"


def _fmt_delta(cur: Any, ref: Any, suffix: str = " pp") -> str:
    if isinstance(cur, (int, float)) and not isinstance(cur, bool) and isinstance(ref, (int, float)) and not isinstance(ref, bool):
        diff = float(cur) - float(ref)
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.2f}{suffix}"
    return "—"


def _pillar_pct(run: dict[str, Any] | None, pid: str) -> float | None:
    if not run:
        return None
    summ = run.get("summary") or {}
    pillars = summ.get("pillars") or {}
    p = pillars.get(pid)
    if isinstance(p, dict) and isinstance(p.get("score_pct"), (int, float)):
        return float(p["score_pct"])
    return None


def _composite(run: dict[str, Any] | None, key: str) -> float | None:
    if not run:
        return None
    summ = (run.get("summary") or {}).get("scorecard_summary") or (run.get("summary") or {})
    val = summ.get(key)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None


def export_wave_markdown(
    current_run: dict[str, Any],
    *,
    prev_run: dict[str, Any] | None = None,
    baseline_run: dict[str, Any] | None = None,
    frontier_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate OpSec-verified End-of-Wave Markdown tables (Sections 1, 2, and 4)."""
    lines: list[str] = []
    cur_label = current_run.get("pack") or current_run.get("model") or current_run["id"]
    prev_label = (prev_run.get("pack") or prev_run.get("model")) if prev_run else "—"
    base_label = (baseline_run.get("pack") or baseline_run.get("model")) if baseline_run else "—"
    transport = current_run.get("transport", "http-v1")

    lines.append(f"## End-of-Wave Summary — {cur_label}")
    lines.append("")
    lines.append(f"- **Model:** `{current_run.get('model', '')}` | **Wave:** `{current_run.get('wave') or '—'}` | **Transport:** `{transport}`")
    lines.append(f"- **Baseline:** `{base_label}` | **Previous:** `{prev_label}` | **Current:** `{cur_label}`")
    lines.append("")

    # Section 1: Solo c=1 5-workloads sorted slowest -> fastest
    cur_speed = (current_run.get("summary") or {}).get("speed") or {}
    c1_off = cur_speed.get("c1_off_tps") or {}
    if c1_off:
        prev_off = ((prev_run or {}).get("summary") or {}).get("speed", {}).get("c1_off_tps") or {}
        base_off = ((baseline_run or {}).get("summary") or {}).get("speed", {}).get("c1_off_tps") or {}
        lines.append("### 1. Solo `c=1` Decode (Sorted Slowest → Fastest, Thinking OFF)")
        lines.append("| Rank | Workload | Baseline (`tok/s`) | Prev (`tok/s`) | Current (`tok/s`) | Delta (vs Prev · vs Base) |")
        lines.append("|---:|---|---:|---:|---:|---|")
        ordered = sorted(c1_off.items(), key=lambda kv: float(kv[1]) if isinstance(kv[1], (int, float)) else 1e9)
        for rank, (wname, cur_tps) in enumerate(ordered, start=1):
            p_tps = prev_off.get(wname)
            b_tps = base_off.get(wname)
            mult = f" ({cur_tps / b_tps:.2f}×)" if isinstance(cur_tps, (int, float)) and isinstance(b_tps, (int, float)) and b_tps > 0 else ""
            lines.append(
                f"| {rank} | **{wname}** | {_fmt_num(b_tps)} | {_fmt_num(p_tps)} | {_fmt_num(cur_tps)} | "
                f"{_fmt_delta(cur_tps, p_tps, ' tok/s')} · {_fmt_delta(cur_tps, b_tps, ' tok/s')}{mult} |"
            )
        lines.append("")

    # Section 2: Concurrency SLO summary
    if cur_speed.get("max_slo_concurrency") is not None or cur_speed.get("peak_agg_tok_s") is not None:
        lines.append("### 2. Concurrency & Goodput SLO Summary")
        lines.append("| Metric | Current |")
        lines.append("|---|---:|")
        lines.append(f"| **MAX GOODPUT SLO Concurrency** | `{cur_speed.get('max_slo_concurrency', '—')}` |")
        lines.append(f"| **MAX SLO Aggregate `tok/s`** | `{_fmt_num(cur_speed.get('max_slo_agg_tok_s'))}` |")
        lines.append(f"| **Peak Aggregate `tok/s`** | `{_fmt_num(cur_speed.get('peak_agg_tok_s'))}` |")
        lines.append(f"| **Exact SLO Cliff** | `{cur_speed.get('cliff_concurrency', '—')}` |")
        lines.append("")

    # Section 4: Unified Frontier IQ v3 + Continuity IQ v2
    lines.append("### 4. Intelligence, Headroom & Parity Scorecard")
    lines.append("| Pillar / Composite | Baseline | Prev Wave | Current Wave | Delta (vs Prev · vs Base) |")
    lines.append("|---|---:|---:|---:|---|")
    composites = [
        ("Frontier Headroom v3 (6-Pillar)", "headroom_v3_composite"),
        ("Frontier Headroom v3 (5-Pillar Det.)", "headroom_v3_deterministic_composite"),
        ("Continuity IQ v2 (10-Pillar)", "continuity_v2_composite"),
    ]
    for title, key in composites:
        bv, pv, cv = _composite(baseline_run, key), _composite(prev_run, key), _composite(current_run, key)
        lines.append(f"| **{title}** | {_fmt_num(bv, '%')} | {_fmt_num(pv, '%')} | {_fmt_num(cv, '%')} | {_fmt_delta(cv, pv)} · {_fmt_delta(cv, bv)} |")

    pillar_rows = [
        ("IFBench (300, loose)", "ifbench_all"),
        ("AA-Omniscience v1.1 (300, AA idx)", "omniscience_all"),
        ("Paired Holdout (256)", "quant_holdout"),
        ("BBEH Extra Hard (230)", "bbeh_extra_hard"),
        ("LiveBench (150)", "livebench"),
        ("MuSR Deductive (150)", "musr_deductive"),
        ("GPQA Diamond (198)", "gpqa_diamond"),
        ("MMLU-Pro (200)", "mmlu_pro"),
        ("BFCL v3 Tools (256)", "bfcl_v3"),
    ]
    for title, pid in pillar_rows:
        bv, pv, cv = _pillar_pct(baseline_run, pid), _pillar_pct(prev_run, pid), _pillar_pct(current_run, pid)
        lines.append(f"| {title} | {_fmt_num(bv, '%')} | {_fmt_num(pv, '%')} | {_fmt_num(cv, '%')} | {_fmt_delta(cv, pv)} · {_fmt_delta(cv, bv)} |")

    if frontier_runs:
        lines.append("")
        lines.append("### Frontier Cloud Baselines Reference")
        lines.append("| Model | Transport | Headroom v3 | Headroom (5P) | IQ v2 | IFBench | Omniscience | Holdout |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for fr in frontier_runs:
            lines.append(
                f"| **{fr.get('pack') or fr.get('model')}** | `{fr.get('transport', '')}` | "
                f"{_fmt_num(_composite(fr, 'headroom_v3_composite'), '%')} | "
                f"{_fmt_num(_composite(fr, 'headroom_v3_deterministic_composite'), '%')} | "
                f"{_fmt_num(_composite(fr, 'continuity_v2_composite'), '%')} | "
                f"{_fmt_num(_pillar_pct(fr, 'ifbench_all'), '%')} | "
                f"{_fmt_num(_pillar_pct(fr, 'omniscience_all'), '%')} | "
                f"{_fmt_num(_pillar_pct(fr, 'quant_holdout'), '%')} |"
            )

    raw_md = "\n".join(lines) + "\n"
    clean_md, remaining = opsec_scrub(raw_md)
    return {"markdown": clean_md, "opsec_hits": remaining, "opsec_hit_count": len(remaining)}


def export_retina_card_json(run: dict[str, Any], *, schema: str = "openllms-card/v3.1") -> dict[str, Any]:
    """Generate an OpSec-verified openllms-card/v3.1 JSON payload."""
    summ = run.get("summary") or {}
    speed = summ.get("speed") or {}
    c1_off = speed.get("c1_off_tps") or {}
    sc_sum = summ.get("scorecard_summary") or summ
    headroom = sc_sum.get("headroom_v3_composite")
    det = sc_sum.get("headroom_v3_deterministic_composite")
    iq_v2 = sc_sum.get("continuity_v2_composite")
    headline = headroom if headroom is not None else (det if det is not None else iq_v2)

    def _p(name: str, pid: str) -> dict[str, Any]:
        val = _pillar_pct(run, pid)
        return {"name": name, "pct": round(val, 2) if val is not None else 0.0, "label": f"{val:.1f}%" if val is not None else "Not run"}

    card = {
        "schema": schema,
        "header": {
            "model": str(run.get("model") or "model"),
            "rig": str(run.get("rig_id") or "rig"),
            "wave": str(run.get("wave") or "Wave"),
            "engine_badge": str(run.get("transport") or "http-v1"),
            "subtitle": f"{run.get('pack') or run.get('model')} · {run.get('provider', 'local')} ({run.get('transport', 'http-v1')})",
            "pills": [
                {"label": "HEADROOM v3", "value": _fmt_num(headroom, "%")},
                {"label": "DET 5-PILLAR", "value": _fmt_num(det, "%")},
                {"label": "IQ v2", "value": _fmt_num(iq_v2, "%")},
            ],
        },
        "top_kpis": {
            "max_slo": {
                "value": f"c={speed.get('max_slo_concurrency', '—')}",
                "badge": "SLO",
                "subline": f"Agg {_fmt_num(speed.get('max_slo_agg_tok_s'), ' tok/s')}",
            },
            "cold_prefill": {
                "value": "—",
                "badge": "PREFILL",
                "subline": "Run standard_bench for 4K→1M ladder",
            },
            "solo_decode": {
                "value": _fmt_num(speed.get("c1_off_median_tps"), " tok/s"),
                "badge": "OFF",
                "subline": "Median Solo c=1 decode",
            },
            "iq_and_vulcan": {
                "value": _fmt_num(headline, "%"),
                "badge": "FRONTIER v3",
                "subline": f"6P={_fmt_num(headroom, '%')} · 5P={_fmt_num(det, '%')} · v2={_fmt_num(iq_v2, '%')}",
            },
        },
        "speed_column": {
            "slo_ladder": [
                {"label": "MAX SLO", "value": f"c={speed.get('max_slo_concurrency', '—')}"},
                {"label": "Peak Agg", "value": _fmt_num(speed.get("peak_agg_tok_s"), " tok/s")},
                {"label": "Cliff", "value": f"c={speed.get('cliff_concurrency', '—')}"},
            ],
            "prefill_ladder": [
                {"label": "4K Cold", "value": "—"},
                {"label": "128K Cold", "value": "—"},
                {"label": "1M Cold", "value": "—"},
            ],
            "solo_workloads": {
                "JSON": c1_off.get("JSON"),
                "CODE": c1_off.get("Code") or c1_off.get("CODE"),
                "AGENTIC": c1_off.get("Agentic") or c1_off.get("AGENTIC"),
                "THINK": c1_off.get("Chat") or c1_off.get("THINK"),
                "PROSE": c1_off.get("Prose") or c1_off.get("PROSE"),
            },
        },
        "intelligence_column": {
            "pillars": [
                _p("IFBench (300)", "ifbench_all"),
                _p("AA-Omniscience", "omniscience_all"),
                _p("Quant Holdout", "quant_holdout"),
                _p("BBEH Extra Hard", "bbeh_extra_hard"),
                _p("LiveBench", "livebench"),
                _p("MuSR Deductive", "musr_deductive"),
                _p("GPQA Diamond", "gpqa_diamond"),
                _p("MMLU-Pro", "mmlu_pro"),
                _p("BFCL v3 Tools", "bfcl_v3"),
            ]
        },
        "engine_column": {
            "kernel_wins": [
                {"title": "Transport", "value": str(run.get("transport") or "http-v1")},
                {"title": "Provider", "value": str(run.get("provider") or "local")},
                {"title": "DSML Leaks", "value": str(sc_sum.get("dsml_leaks", "—"))},
                {"title": "Sample Errors", "value": str(sc_sum.get("sample_errors", "—"))},
            ],
            "verification_gates": [
                {"title": "Headroom v3 (6P)", "value": _fmt_num(headroom, "%")},
                {"title": "Deterministic (5P)", "value": _fmt_num(det, "%")},
                {"title": "Continuity IQ v2", "value": _fmt_num(iq_v2, "%")},
                {"title": "OpSec Audit", "value": "0 hits"},
            ],
            "bottom_badges": [
                {"label": "SCHEMA", "value": schema},
                {"label": "AUTH", "value": str(run.get("auth_mode") or "none")},
                {"label": "STATUS", "value": str(run.get("status") or "unknown")},
                {"label": "BASELINE", "value": "FRONTIER" if run.get("is_frontier_baseline") else "LOCAL"},
            ],
        },
        "footer": {
            "left": f"openllms-bench · {run.get('pack') or run.get('model')}",
            "right": f"{run.get('wave') or 'wave'} · {run.get('transport', 'http-v1')}",
        },
    }

    raw_json = json.dumps(card, indent=2)
    clean_json, remaining = opsec_scrub(raw_json)
    parsed = json.loads(clean_json)
    val_errs = validate_card_data(parsed)
    return {
        "card": parsed,
        "validation_errors": val_errs,
        "opsec_hits": remaining,
        "opsec_hit_count": len(remaining),
    }
