"""OpSec-safe End-of-Wave Markdown and Retina Card v3.1 JSON exporters."""
from __future__ import annotations

import json
import math
import re
from typing import Any

from cards.render_retina_card import validate_card_data

_OPSEC_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # Run UNC (including IP hosts) and URL userinfo BEFORE lan_ip so brackets don't defeat UNC matching.
    ("url_creds", re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@", re.IGNORECASE), r"\1[REDACTED]@"),
    ("unc_path", re.compile(r"(?:\\\\|//)(?:\[LAN_IP\]|[A-Za-z0-9._-]+)(?:\\|/)[^\s\"'`|<>]+"), "[LOCAL_PATH]"),
    ("lan_ip", re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|169\.254\.\d{1,3}\.\d{1,3})\b"), "[LAN_IP]"),
    ("ipv6_local", re.compile(r"\b(?:fe80|fc[0-9a-f]{2}|fd[0-9a-f]{2}):[0-9a-f:]{2,39}\b", re.IGNORECASE), "[LAN_IP]"),
    # Match FULL Windows drive paths (both \ and /, allowing spaces inside segments before delimiters/extension).
    ("win_drive", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[/\\](?:[^\"'`|<>\r\n;,\)]+[/\\])*[^\"'`|<>\r\n;,\)\s]+", re.IGNORECASE), "[LOCAL_PATH]"),
    ("win_path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[/\\](?:Users|Documents and Settings)[/\\][^\"'`|<>\r\n;,\)]+", re.IGNORECASE), "[LOCAL_PATH]"),
    ("unix_home", re.compile(r"/(?:Users|home)/[^\s\"'`|<>]+"), "~"),
    ("mdns_tailscale", re.compile(r"\b[A-Za-z0-9._-]+\.(?:local|ts\.net)\b", re.IGNORECASE), "[NODE]"),
    ("hostname", re.compile(r"\bspark-?[1-4]\b", re.IGNORECASE), "[NODE]"),
    ("bearer_tok", re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]{12,}", re.IGNORECASE), r"\1[REDACTED]"),
    ("api_token", re.compile(r"\b(?:sk-ant-|sk-or-|sk-|xai-|AIza|ya29\.|hf_|ghp_|github_pat_|AKIA)[A-Za-z0-9_.\-]{12,}\b"), "[REDACTED]"),
)


def _md_cell(val: Any) -> str:
    return (
        str(val if val is not None else "")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("`", "'")
        .replace("\\", "\\\\")
        .replace("|", "\\|")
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


def _scrub_obj(obj: Any) -> Any:
    """Recursively scrub OpSec patterns inside JSON values without corrupting JSON escaping."""
    if isinstance(obj, str):
        cleaned, _ = opsec_scrub(obj)
        return cleaned
    if isinstance(obj, list):
        return [_scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {_scrub_obj(k): _scrub_obj(v) for k, v in obj.items()}
    return obj


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _fmt_num(val: Any, suffix: str = "") -> str:
    if _is_finite_num(val):
        return f"{float(val):.2f}{suffix}"
    return "—"


def _fmt_delta(cur: Any, ref: Any, suffix: str = " pp") -> str:
    if _is_finite_num(cur) and _is_finite_num(ref):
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
    if not isinstance(p, dict) or p.get("eligible") is False:
        return None
    if pid in ("bbeh_extra_hard", "livebench", "musr_deductive") and p.get("is_fast") is True:
        return None
    if _is_finite_num(p.get("score_pct")):
        return float(p["score_pct"])
    return None


def _composite(run: dict[str, Any] | None, key: str) -> float | None:
    if not run:
        return None
    summ = (run.get("summary") or {}).get("scorecard_summary") or (run.get("summary") or {})
    val = summ.get(key)
    return float(val) if _is_finite_num(val) else None


def _extract_prefill_entry(pf_depths: Any, labels: tuple[str, ...], depth_ints: tuple[int, ...]) -> dict[str, str] | None:
    """Parse both flat prefill_depths maps and nested standard_bench prefill formats."""
    if not isinstance(pf_depths, dict):
        return None
    # Nested standard_bench format: {"off": {"depths": [{"depth_requested": 4096, "ok": True, "cold": {...}}]}}
    for mode_key in ("off", "on"):
        mode_obj = pf_depths.get(mode_key)
        if isinstance(mode_obj, dict) and isinstance(mode_obj.get("depths"), list):
            for entry in mode_obj["depths"]:
                if not isinstance(entry, dict) or not entry.get("ok"):
                    continue
                d_req = entry.get("depth_requested")
                if d_req in depth_ints:
                    cold = entry.get("cold") if isinstance(entry.get("cold"), dict) else {}
                    ptps = cold.get("prefill_tps") if cold.get("prefill_tps") is not None else cold.get("prefill_tok_s")
                    if _is_finite_num(ptps):
                        ttft = cold.get("ttft_s")
                        ttft_s = f"{float(ttft):.2f}s" if _is_finite_num(ttft) else "—"
                        return {"tok_s": _fmt_num(ptps), "note": f"TTFT {ttft_s}"}
    # Flat format: {"4k": {"prefill_tok_s": ...}} or {"4096": 12345.0}
    for k in (*labels, *(str(d) for d in depth_ints)):
        entry = pf_depths.get(k)
        if isinstance(entry, dict):
            ptps = entry.get("prefill_tok_s") if entry.get("prefill_tok_s") is not None else entry.get("prefill_tps")
            if _is_finite_num(ptps):
                ttft = entry.get("ttft_s")
                ttft_s = f"{float(ttft):.2f}s" if _is_finite_num(ttft) else "—"
                return {"tok_s": _fmt_num(ptps), "note": f"TTFT {ttft_s}"}
        if _is_finite_num(entry):
            return {"tok_s": _fmt_num(entry), "note": "measured"}
    return None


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

    lines.append(f"## End-of-Wave Summary — {_md_cell(cur_label)}")
    lines.append("")
    lines.append(f"- **Model:** `{_md_cell(current_run.get('model', ''))}` | **Wave:** `{_md_cell(current_run.get('wave') or '—')}` | **Transport:** `{_md_cell(transport)}`")
    lines.append(f"- **Baseline:** `{_md_cell(base_label)}` | **Previous:** `{_md_cell(prev_label)}` | **Current:** `{_md_cell(cur_label)}`")
    lines.append("")

    cur_speed = (current_run.get("summary") or {}).get("speed") or {}
    c1_off = cur_speed.get("c1_off_tps") or {}
    if c1_off:
        prev_speed = ((prev_run or {}).get("summary") or {}).get("speed") or {}
        base_speed = ((baseline_run or {}).get("summary") or {}).get("speed") or {}
        prev_off = prev_speed.get("c1_off_tps") or {}
        base_off = base_speed.get("c1_off_tps") or {}
        lines.append("### 1. Solo `c=1` Decode (Sorted Slowest → Fastest, Thinking OFF)")
        lines.append("| Rank | Workload | Baseline (`tok/s`) | Prev (`tok/s`) | Current (`tok/s`) | Delta (vs Prev · vs Base) |")
        lines.append("|---:|---|---:|---:|---:|---|")
        ordered = sorted(c1_off.items(), key=lambda kv: float(kv[1]) if _is_finite_num(kv[1]) else 1e9)
        for rank, (wname, cur_tps) in enumerate(ordered, start=1):
            p_tps = prev_off.get(wname)
            b_tps = base_off.get(wname)
            mult = f" ({float(cur_tps) / float(b_tps):.2f}×)" if _is_finite_num(cur_tps) and _is_finite_num(b_tps) and float(b_tps) > 0 else ""
            lines.append(
                f"| {rank} | **{_md_cell(wname)}** | {_fmt_num(b_tps)} | {_fmt_num(p_tps)} | {_fmt_num(cur_tps)} | "
                f"{_fmt_delta(cur_tps, p_tps, ' tok/s')} · {_fmt_delta(cur_tps, b_tps, ' tok/s')}{mult} |"
            )
        lines.append("")

    max_slo_v = cur_speed.get("max_slo_concurrency")
    cliff_v = cur_speed.get("cliff_concurrency")
    if max_slo_v is not None or cur_speed.get("peak_agg_tok_s") is not None:
        lines.append("### 2. Concurrency & Goodput SLO Summary")
        lines.append("| Metric | Current |")
        lines.append("|---|---:|")
        lines.append(f"| **MAX GOODPUT SLO Concurrency** | `{max_slo_v if max_slo_v is not None else '—'}` |")
        lines.append(f"| **MAX SLO Aggregate `tok/s`** | `{_fmt_num(cur_speed.get('max_slo_agg_tok_s'))}` |")
        lines.append(f"| **Peak Aggregate `tok/s`** | `{_fmt_num(cur_speed.get('peak_agg_tok_s'))}` |")
        lines.append(f"| **Exact SLO Cliff** | `{cliff_v if cliff_v is not None else '—'}` |")
        lines.append("")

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
                f"| **{_md_cell(fr.get('pack') or fr.get('model'))}** | `{_md_cell(fr.get('transport', ''))}` | "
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
    """Generate an OpSec-verified openllms-card/v3.1 JSON payload matching render_retina_card.py."""
    summ = run.get("summary") or {}
    speed = summ.get("speed") or {}
    c1_off = speed.get("c1_off_tps") or {}
    sc_sum = summ.get("scorecard_summary") or summ
    headroom = sc_sum.get("headroom_v3_composite")
    det = sc_sum.get("headroom_v3_deterministic_composite")
    iq_v2 = sc_sum.get("continuity_v2_composite")
    if headroom is not None:
        headline, headline_badge = headroom, "HEADROOM v3"
    elif det is not None:
        headline, headline_badge = det, "DET 5-PILLAR"
    elif iq_v2 is not None:
        headline, headline_badge = iq_v2, "IQ v2"
    else:
        headline, headline_badge = None, "N/A"

    pf_depths = speed.get("prefill_depths") if isinstance(speed.get("prefill_depths"), dict) else {}

    def _pf_row(label: str, keys: tuple[str, ...], depth_ints: tuple[int, ...]) -> dict[str, str]:
        hit = _extract_prefill_entry(pf_depths, keys, depth_ints)
        if hit:
            return {"depth": label, **hit}
        return {"depth": label, "tok_s": "—", "note": "Run standard_prefill" if not pf_depths else "not measured"}

    pf_4k = _pf_row("4K Cold", ("4k", "4K"), (4096,))
    pf_128k = _pf_row("128K Cold", ("128k", "128K"), (131072,))
    pf_1m = _pf_row("1M Cold", ("1m", "1M"), (1024000, 1048576))

    def _p(name: str, pid: str) -> dict[str, Any]:
        val = _pillar_pct(run, pid)
        return {
            "name": name,
            "pct": round(val, 2) if val is not None else 0.0,
            "display_pct": f"{val:.1f}%" if val is not None else "Not run",
        }

    def _solo(k1: str, k2: str | None = None) -> str:
        val = c1_off.get(k1)
        if val is None and k2:
            val = c1_off.get(k2)
        return f"{float(val):.1f}" if _is_finite_num(val) else "—"

    max_slo_c = speed.get("max_slo_concurrency")
    cliff_c = speed.get("cliff_concurrency")
    dsml_leaks = sc_sum.get("dsml_leaks")
    sample_errors = sc_sum.get("sample_errors")
    hdr_model = str(run.get("model") or "").strip() or "model"
    hdr_rig = str(run.get("rig_id") or "").strip() or "rig"
    hdr_wave = str(run.get("wave") or "").strip() or "Wave"
    hdr_engine = str(run.get("transport") or "").strip() or "http-v1"
    hdr_pack = str(run.get("pack") or "").strip() or hdr_model
    hdr_prov = str(run.get("provider") or "").strip() or "local"
    card: dict[str, Any] = {
        "schema": schema,
        "header": {
            "model": hdr_model,
            "rig": hdr_rig,
            "wave": hdr_wave,
            "engine_badge": hdr_engine,
            "subtitle": f"{hdr_pack} · {hdr_prov} ({hdr_engine})",
            "pills": [
                {"label": "HEADROOM v3", "value": _fmt_num(headroom, "%")},
                {"label": "DET 5-PILLAR", "value": _fmt_num(det, "%")},
                {"label": "IQ v2", "value": _fmt_num(iq_v2, "%")},
            ],
        },
        "top_kpis": {
            "max_slo": {
                "value": f"c={max_slo_c if max_slo_c is not None else '—'}",
                "badge": "SLO",
                "subline": f"Agg {_fmt_num(speed.get('max_slo_agg_tok_s'), ' tok/s')}",
            },
            "cold_prefill": {
                "value": pf_128k["tok_s"] if pf_128k["tok_s"] != "—" else pf_4k["tok_s"],
                "badge": "PREFILL",
                "subline": "Measured 4K→1M ladder" if pf_depths else "Run standard_prefill for 4K→1M ladder",
            },
            "solo_decode": {
                "value": _fmt_num(speed.get("c1_off_median_tps"), " tok/s"),
                "badge": "OFF",
                "subline": "Median Solo c=1 decode",
            },
            "iq_and_vulcan": {
                "value": _fmt_num(headline, "%"),
                "badge": headline_badge,
                "subline": f"6P={_fmt_num(headroom, '%')} · 5P={_fmt_num(det, '%')} · v2={_fmt_num(iq_v2, '%')}",
            },
        },
        "speed_column": {
            "slo_ladder": [
                {
                    "conc": f"c={max_slo_c if max_slo_c is not None else '—'}",
                    "agg_tps": _fmt_num(speed.get("max_slo_agg_tok_s")),
                    "per_stream": "—",
                    "p95_ttft": "—",
                    "mem_or_kv": "—",
                    "status": "MAX SLO" if max_slo_c is not None else "—",
                },
                {
                    "conc": "PEAK",
                    "agg_tps": _fmt_num(speed.get("peak_agg_tok_s")),
                    "per_stream": "—",
                    "p95_ttft": "—",
                    "mem_or_kv": "—",
                    "status": "PEAK" if speed.get("peak_agg_tok_s") is not None else "—",
                },
                {
                    "conc": f"c={cliff_c if cliff_c is not None else '—'}",
                    "agg_tps": "—",
                    "per_stream": "—",
                    "p95_ttft": "—",
                    "mem_or_kv": "—",
                    "status": "CLIFF" if cliff_c is not None else "—",
                },
            ],
            "prefill_ladder": [pf_4k, pf_128k, pf_1m],
            "solo_workloads": {
                "JSON": _solo("JSON"),
                "CODE": _solo("Code", "CODE"),
                "AGENTIC": _solo("Agentic", "AGENTIC"),
                "THINK": _solo("Chat", "THINK"),
                "PROSE": _solo("Prose", "PROSE"),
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
                {"title": "Transport", "metric": str(run.get("transport") or "http-v1"), "detail": "Verified path"},
                {"title": "Provider", "metric": str(run.get("provider") or "local"), "detail": str(run.get("auth_mode") or "none")},
                {"title": "DSML Leaks", "metric": str(dsml_leaks if dsml_leaks is not None else "—"), "detail": "All receipts"},
                {"title": "Errors", "metric": str(sample_errors if sample_errors is not None else "—"), "detail": "All receipts"},
            ],
            "verification_gates": [
                {"label": "Headroom v3 (6P)", "value": _fmt_num(headroom, "%"), "tone": "green" if headroom is not None else "amber"},
                {"label": "Deterministic (5P)", "value": _fmt_num(det, "%"), "tone": "green" if det is not None else "amber"},
                {"label": "Continuity IQ v2", "value": _fmt_num(iq_v2, "%"), "tone": "green" if iq_v2 is not None else "amber"},
                {"label": "OpSec Audit", "value": "pending", "tone": "amber"},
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

    parsed = _scrub_obj(card)
    remaining = opsec_scan(json.dumps(parsed, indent=2))
    parsed["engine_column"]["verification_gates"][3] = {
        "label": "OpSec Audit",
        "value": f"{len(remaining)} hits",
        "tone": "green" if len(remaining) == 0 else "red",
    }
    val_errs = validate_card_data(parsed)
    return {
        "card": parsed,
        "validation_errors": val_errs,
        "opsec_hits": remaining,
        "opsec_hit_count": len(remaining),
    }
