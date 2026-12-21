#!/usr/bin/env python3
"""OpenLLMs Apples-to-Apples Retina Card Generator (`openllms-card/v2`).

Renders a canonical 2400x1200 (2:1 GitHub Social Preview & X Retina, < 1 MiB) PNG card
from a schema-validated JSON file so every rig (Mac Studio M5 Ultra, 1x/2x/4x DGX Spark,
RTX 5090, RTX 3090, etc.) produces a 100% apples-to-apples Intelligence + Speed card.

Requirements:
  - Playwright (Chromium) for HTML -> 2x Retina PNG rendering
  - Pillow (optional, used to guarantee < 1.0 MiB crisp PNG output)

Usage:
  python3 cards/render_retina_card.py --validate-only cards/examples/qwen4_4x_dgx_spark_w24.json
  python3 cards/render_retina_card.py cards/examples/qwen4_4x_dgx_spark_w24.json --out out.png
"""
from __future__ import annotations

import argparse
import html as H
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "openllms-card/v2"
SCHEMA_VERSION_V3 = "openllms-card/v3"
SCHEMA_VERSION_V3_1 = "openllms-card/v3.1"
SUPPORTED_SCHEMAS = (SCHEMA_VERSION, SCHEMA_VERSION_V3, SCHEMA_VERSION_V3_1)

# Exact mandatory order of the 9 Intelligence Pillar bars (openllms-card/v2: IQ v1 + VulcanBench)
CANONICAL_INTELLIGENCE_PILLARS: tuple[str, ...] = (
    "VulcanBench v4",
    "HumanEval-164",
    "AIME 2025",
    "AIME 2026",
    "IFEval Strict",
    "GPQA Diamond",
    "MMLU-Pro",
    "BFCL v3 Tools",
    "APPS-Competition",
)

# Exact mandatory order of the 9 non-saturated Frontier IQ v2 bars (openllms-card/v3: VulcanBench retired)
CANONICAL_INTELLIGENCE_PILLARS_V3: tuple[str, ...] = (
    "BBEH Extra Hard",
    "LiveBench",
    "MuSR Deductive",
    "AIME 25+26",
    "GPQA Diamond",
    "APPS-Competition",
    "IFEval Strict",
    "MMLU-Pro",
    "BFCL v3 Tools",
)

# Exact mandatory order of the 9 promoted Frontier IQ v3 bars (openllms-card/v3.1: IFBench + Omniscience + Holdout)
CANONICAL_INTELLIGENCE_PILLARS_V3_1: tuple[str, ...] = (
    "IFBench (300)",
    "AA-Omniscience",
    "Quant Holdout",
    "BBEH Extra Hard",
    "LiveBench",
    "MuSR Deductive",
    "GPQA Diamond",
    "MMLU-Pro",
    "BFCL v3 Tools",
)

# Exact mandatory 5 workloads for Solo c=1 Decode strip
CANONICAL_SOLO_WORKLOADS: tuple[str, ...] = (
    "JSON",
    "CODE",
    "AGENTIC",
    "THINK",
    "PROSE",
)

PILLAR_GRADIENTS: dict[str, str] = {
    "IFBench (300)": "linear-gradient(90deg,#06b6d4,#22d3ee,#818cf8)",
    "AA-Omniscience": "linear-gradient(90deg,#f59e0b,#fb7185,#ec4899)",
    "Quant Holdout": "linear-gradient(90deg,#10b981,#22d3ee,#3b82f6)",
    "VulcanBench v4": "linear-gradient(90deg,#10b981,#34d399,#22d3ee)",
    "BBEH Extra Hard": "linear-gradient(90deg,#f43f5e,#fb7185,#f59e0b)",
    "LiveBench": "linear-gradient(90deg,#10b981,#34d399,#22d3ee)",
    "MuSR Deductive": "linear-gradient(90deg,#3b82f6,#60a5fa,#818cf8)",
    "HumanEval-164": "linear-gradient(90deg,#06b6d4,#22d3ee,#34d399)",
    "AIME 2025": "linear-gradient(90deg,#f59e0b,#fbbf24,#fde047)",
    "AIME 2026": "linear-gradient(90deg,#f59e0b,#fb923c,#fbbf24)",
    "AIME 25+26": "linear-gradient(90deg,#f59e0b,#fbbf24,#fde047)",
    "IFEval Strict": "linear-gradient(90deg,#06b6d4,#38bdf8,#818cf8)",
    "GPQA Diamond": "linear-gradient(90deg,#8b5cf6,#a78bfa,#c084fc)",
    "MMLU-Pro": "linear-gradient(90deg,#6366f1,#818cf8,#38bdf8)",
    "BFCL v3 Tools": "linear-gradient(90deg,#14b8a6,#2dd4bf,#38bdf8)",
    "APPS-Competition": "linear-gradient(90deg,#ec4899,#f472b6,#c084fc)",
}


def _canonical_pillars_for(schema: str) -> tuple[str, ...]:
    if schema == SCHEMA_VERSION_V3_1:
        return CANONICAL_INTELLIGENCE_PILLARS_V3_1
    if schema == SCHEMA_VERSION_V3:
        return CANONICAL_INTELLIGENCE_PILLARS_V3
    return CANONICAL_INTELLIGENCE_PILLARS


def _check_dict_list(items: Any, name: str, errs: list[str], *, min_len: int | None = None, exact_len: int | None = None) -> None:
    if not isinstance(items, list):
        errs.append(f"{name} must be a list")
        return
    if exact_len is not None and len(items) != exact_len:
        errs.append(f"{name} must contain exactly {exact_len} objects")
    elif min_len is not None and len(items) < min_len:
        errs.append(f"{name} must have at least {min_len} rows")
    for idx, el in enumerate(items):
        if not isinstance(el, dict):
            errs.append(f"{name}[{idx}] must be an object")
            continue
        if "tone" in el and el["tone"] is not None and not isinstance(el["tone"], str):
            errs.append(f"{name}[{idx}].tone must be a string or null")


def validate_card_data(data: Any) -> list[str]:
    """Validate strict openllms-card/v2 or v3 apples-to-apples schema invariants."""
    if not isinstance(data, dict):
        return ["root JSON must be an object"]
    errs: list[str] = []
    schema = data.get("schema")
    if schema not in SUPPORTED_SCHEMAS:
        errs.append(f"schema must be one of {SUPPORTED_SCHEMAS!r}, got {schema!r}")

    # Header
    hdr = data.get("header")
    if not isinstance(hdr, dict):
        errs.append("missing 'header' object")
    else:
        for k in ("model", "rig", "wave", "engine_badge", "subtitle"):
            if not isinstance(hdr.get(k), str) or not hdr[k].strip():
                errs.append(f"header.{k} must be a non-empty string")
        _check_dict_list(hdr.get("pills"), "header.pills", errs, exact_len=3)

    # Mandatory 4 top KPI cards
    kpis = data.get("top_kpis")
    if not isinstance(kpis, dict):
        errs.append("missing 'top_kpis' object")
    else:
        for k in ("max_slo", "cold_prefill", "solo_decode", "iq_and_vulcan"):
            obj = kpis.get(k)
            if not isinstance(obj, dict):
                errs.append(f"top_kpis.{k} must be an object")
            else:
                for fld in ("value", "badge", "subline"):
                    if not isinstance(obj.get(fld), str) or not obj[fld].strip():
                        errs.append(f"top_kpis.{k}.{fld} must be a non-empty string")
                if "tone" in obj and obj["tone"] is not None and not isinstance(obj["tone"], str):
                    errs.append(f"top_kpis.{k}.tone must be a string or null")

    # Left column: SLO ladder, Prefill ladder, Solo c=1 5-workloads, Roofline
    speed = data.get("speed_column")
    if not isinstance(speed, dict):
        errs.append("missing 'speed_column' object")
    else:
        _check_dict_list(speed.get("slo_ladder"), "speed_column.slo_ladder", errs, min_len=3)
        _check_dict_list(speed.get("prefill_ladder"), "speed_column.prefill_ladder", errs, min_len=3)
        if "roofline" in speed and speed["roofline"] is not None:
            _check_dict_list(speed["roofline"], "speed_column.roofline", errs)
        solo = speed.get("solo_workloads")
        if not isinstance(solo, dict):
            errs.append("speed_column.solo_workloads must be a dict with keys JSON, CODE, AGENTIC, THINK, PROSE")
        else:
            for wk in CANONICAL_SOLO_WORKLOADS:
                if wk not in solo:
                    errs.append(f"speed_column.solo_workloads missing mandatory workload {wk!r}")

    # Center column: ALL 9 Intelligence pillars (NEVER omitted!)
    intel = data.get("intelligence_column")
    if not isinstance(intel, dict):
        errs.append("missing 'intelligence_column' object")
    else:
        if "modes" in intel and intel["modes"] is not None:
            _check_dict_list(intel["modes"], "intelligence_column.modes", errs)
        pillars = intel.get("pillars")
        if not isinstance(pillars, list):
            errs.append("intelligence_column.pillars must be a list of all 9 canonical pillars")
        else:
            _check_dict_list(pillars, "intelligence_column.pillars", errs)
            by_name = {}
            for p_idx, p in enumerate(pillars):
                if not isinstance(p, dict):
                    continue
                pname = p.get("name")
                if not isinstance(pname, str) or not pname.strip():
                    errs.append(f"intelligence_column.pillars[{p_idx}] missing non-empty string 'name'")
                    continue
                if pname in by_name:
                    errs.append(f"intelligence_column.pillars contains duplicate pillar {pname!r}")
                    continue
                by_name[pname] = p
            for req in _canonical_pillars_for(str(schema)):
                if req not in by_name:
                    errs.append(f"intelligence_column.pillars missing mandatory pillar {req!r}")
                else:
                    p = by_name[req]
                    raw_pct = p.get("pct")
                    if not isinstance(raw_pct, (int, float)) or isinstance(raw_pct, bool):
                        errs.append(f"pillar {req!r} missing numeric 'pct'")
                    else:
                        try:
                            f_pct = float(raw_pct)
                        except OverflowError:
                            f_pct = float("inf")
                        if not math.isfinite(f_pct) or not (0.0 <= f_pct <= 100.0):
                            errs.append(f"pillar {req!r} pct out of finite [0, 100]: {raw_pct}")
                        else:
                            disp = p.get("display_pct")
                            if isinstance(disp, str):
                                ds = disp.strip()
                                if f_pct > 0.0 and ds.lower() in ("not run", "—", "-", "n/a", "none"):
                                    errs.append(f"pillar {req!r} has pct={f_pct} but display_pct={disp!r}")
                                m_disp = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*%?", ds)
                                if m_disp and abs(float(m_disp.group(1)) - f_pct) > 1.0:
                                    errs.append(f"pillar {req!r} display_pct={disp!r} diverges from pct={f_pct}")

    # Right column: 4 Engine wins + verification gate + 4 bottom badges
    eng = data.get("engine_column")
    if not isinstance(eng, dict):
        errs.append("missing 'engine_column' object")
    else:
        _check_dict_list(eng.get("kernel_wins"), "engine_column.kernel_wins", errs, exact_len=4)
        _check_dict_list(eng.get("verification_gates"), "engine_column.verification_gates", errs, min_len=4)
        _check_dict_list(eng.get("bottom_badges"), "engine_column.bottom_badges", errs, exact_len=4)

    # Footer
    ftr = data.get("footer")
    if not isinstance(ftr, dict):
        errs.append("missing 'footer' object")
    else:
        for k in ("left", "right"):
            if not isinstance(ftr.get(k), str) or not ftr[k].strip():
                errs.append(f"footer.{k} must be a non-empty string")

    return errs


def _e(val: Any) -> str:
    return H.escape("" if val is None else str(val))


def _pill_cls(tone: Any) -> str:
    if tone is None or (isinstance(tone, str) and not tone.strip()):
        return "slate"
    t = (tone if isinstance(tone, str) else "cyan").strip().lower()
    return t if t in ("cyan", "green", "amber", "purple", "pink", "red", "slate") else "cyan"


def render_html(data: dict[str, Any]) -> str:
    """Render validated openllms-card/v2 JSON into crisp 1200x600 HTML (rendered at 2x = 2400x1200)."""
    hdr = data["header"]
    kpis = data["top_kpis"]
    spd = data["speed_column"]
    intel = data["intelligence_column"]
    eng = data["engine_column"]
    ftr = data["footer"]

    # Header 3 pills
    hdr_pills_html = []
    for p in hdr["pills"]:
        tone = _pill_cls(p.get("tone", "cyan"))
        hdr_pills_html.append(
            f'<div class="hpill tone-{tone}">'
            f'<div class="hpill-v">{_e(p.get("value", ""))}</div>'
            f'<div class="hpill-l">{_e(p.get("label", ""))}</div>'
            f"</div>"
        )

    is_v3 = data.get("schema") == SCHEMA_VERSION_V3
    is_v3_1 = data.get("schema") == SCHEMA_VERSION_V3_1
    # Top 4 KPIs (exact fixed order)
    kpi_defs = [
        ("max_slo", "MAX GOODPUT SLO", "green"),
        ("cold_prefill", "COLD PREFILL (4K → 1M)", "cyan"),
        ("solo_decode", "SOLO DECODE (C=1 · 5-WORKLOAD)", "purple"),
        (
            "iq_and_vulcan",
            "OPENLLMS FRONTIER IQ v3" if is_v3_1 else ("OPENLLMS FRONTIER IQ v2" if is_v3 else "OPENLLMS IQ v1 & VULCAN V4"),
            "amber",
        ),
    ]
    kpi_html = []
    for key, default_title, default_tone in kpi_defs:
        k = kpis[key]
        tone = _pill_cls(k.get("tone", default_tone))
        title = k.get("title") or default_title
        unit = f' <span class="kpi-unit">{_e(k["unit"])}</span>' if k.get("unit") else ""
        kpi_html.append(
            f'<div class="kpi tone-{tone}">'
            f'<div class="kpi-top">'
            f'<span class="kpi-title">{_e(title)}</span>'
            f'<span class="badge tone-{tone}">{_e(k.get("badge", ""))}</span>'
            f"</div>"
            f'<div class="kpi-val">{_e(k.get("value", ""))}{unit}</div>'
            f'<div class="kpi-sub">{_e(k.get("subline", ""))}</div>'
            f"</div>"
        )

    # Left Column: Goodput SLO Ladder
    slo_rows_html = []
    for row in spd["slo_ladder"][:7]:
        status = str(row.get("status") if row.get("status") is not None else "—")
        su = status.upper()
        st_cls = (
            "st-cliff" if ("CLIFF" in su or "FAIL" in su)
            else ("st-max" if "MAX" in su
            else ("st-peak" if "PEAK" in su
            else ("st-pass" if "PASS" in su else "st-muted")))
        )
        hi_cls = " row-cliff" if ("CLIFF" in su or "FAIL" in su) else (" row-max" if "MAX" in su else "")
        slo_rows_html.append(
            f'<tr class="{hi_cls}">'
            f'<td class="c-conc">{_e(row.get("conc", ""))}</td>'
            f'<td class="c-agg">{_e(row.get("agg_tps", ""))}</td>'
            f'<td class="c-per">{_e(row.get("per_stream", ""))}</td>'
            f'<td class="c-ttft">{_e(row.get("p95_ttft", ""))}</td>'
            f'<td class="c-mem">{_e(row.get("mem_or_kv", ""))}</td>'
            f'<td class="c-st {st_cls}">{_e(status)}</td>'
            f"</tr>"
        )

    # Left Column: Cold Prefill Ladder
    pf_rows_html = []
    for r in spd["prefill_ladder"][:5]:
        pf_rows_html.append(
            f'<div class="pf-row">'
            f'<span class="pf-d">{_e(r.get("depth", ""))}</span>'
            f'<span class="pf-tps">{_e(r.get("tok_s", ""))}</span>'
            f'<span class="pf-note">{_e(r.get("note", ""))}</span>'
            f"</div>"
        )

    # Left Column: Solo c=1 5-Workload Strip (exact canonical 5)
    solo_cells = []
    for wk in CANONICAL_SOLO_WORKLOADS:
        sv = spd["solo_workloads"][wk]
        if isinstance(sv, dict):
            val_s = sv.get("val", "—")
            sub_s = sv.get("sub", "")
        else:
            val_s = str(sv)
            sub_s = ""
        solo_cells.append(
            f'<div class="solo-box">'
            f'<div class="solo-k">{_e(wk)}</div>'
            f'<div class="solo-v">{_e(val_s)}</div>'
            f'<div class="solo-s">{_e(sub_s)}</div>'
            f"</div>"
        )

    # Left Column: Roofline & Platform Bonus Strip
    roof_items = spd.get("roofline") or []
    roof_html = []
    for rf in roof_items[:3]:
        roof_html.append(
            f'<div class="roof-box">'
            f'<div class="roof-k">{_e(rf.get("label", ""))}</div>'
            f'<div class="roof-v">{_e(rf.get("value", ""))}</div>'
            f'<div class="roof-s">{_e(rf.get("sub", ""))}</div>'
            f"</div>"
        )

    # Center Column: ALL 9 Canonical Intelligence Bars in EXACT order
    by_name = {p["name"]: p for p in intel["pillars"] if isinstance(p, dict) and isinstance(p.get("name"), str)}
    bars_html = []
    for pname in _canonical_pillars_for(str(data.get("schema", SCHEMA_VERSION))):
        p = by_name[pname]
        pct_raw = float(p["pct"])
        pct = max(0.0, min(100.0, pct_raw)) if math.isfinite(pct_raw) else 0.0
        pct_str = p.get("display_pct") or f"{pct:.2f}%"
        tag = p.get("tag", "")
        detail = p.get("detail", "")
        grad = PILLAR_GRADIENTS[pname]
        tag_html = f'<span class="ptag">{_e(tag)}</span>' if tag else ""
        bars_html.append(
            f'<div class="pbar">'
            f'<div class="pbar-hdr">'
            f'<span class="pbar-name">{_e(pname)}{tag_html}</span>'
            f'<span class="pbar-right"><span class="pbar-det">{_e(detail)}</span>'
            f'<span class="pbar-pct">{_e(pct_str)}</span></span>'
            f"</div>"
            f'<div class="pbar-track"><div class="pbar-fill" style="width:{pct:.2f}%;background:{grad};"></div></div>'
            f"</div>"
        )

    # Center Column: Mode / Pack Comparison Strip (transparent d=1 vs loop/best)
    mode_cards = []
    for m in (intel.get("modes") or [])[:4]:
        tone = _pill_cls(m.get("tone", "cyan"))
        mode_cards.append(
            f'<div class="mode-box tone-{tone}">'
            f'<div class="mode-k">{_e(m.get("label", ""))}</div>'
            f'<div class="mode-v">{_e(m.get("value", ""))}</div>'
            f'<div class="mode-s">{_e(m.get("sub", ""))}</div>'
            f"</div>"
        )

    # Center Column: Voxel Race Strip (optional but strongly encouraged)
    voxel = intel.get("voxel_race")
    voxel_html = ""
    if isinstance(voxel, dict) and (voxel.get("standard_8w") or voxel.get("mega")):
        bits = []
        if voxel.get("standard_8w"):
            bits.append(f'<span class="vx-k">VOXEL 8W:</span> {_e(voxel["standard_8w"])}')
        if voxel.get("mega"):
            bits.append(f'<span class="vx-k">MEGA SLO:</span> {_e(voxel["mega"])}')
        voxel_html = f'<div class="voxel-strip">{" &nbsp;·&nbsp; ".join(bits)}</div>'

    # Right Column: 4 Engine/Kernel Win Tiles
    wins_html = []
    for w in eng["kernel_wins"][:4]:
        tone = _pill_cls(w.get("tone", "cyan"))
        wins_html.append(
            f'<div class="win-box tone-{tone}">'
            f'<div class="win-t">{_e(w.get("title", ""))}</div>'
            f'<div class="win-m">{_e(w.get("metric", ""))}</div>'
            f'<div class="win-d">{_e(w.get("detail", ""))}</div>'
            f"</div>"
        )

    # Right Column: Verification Gates
    gates_html = []
    for g in eng["verification_gates"][:6]:
        tone = _pill_cls(g.get("tone", "slate"))
        gates_html.append(
            f'<div class="gate-row">'
            f'<span class="gate-k">{_e(g.get("label", ""))}</span>'
            f'<span class="gate-v tone-{tone}">{_e(g.get("value", ""))}</span>'
            f"</div>"
        )

    # Right Column: Platform-Specific Callout (optional 1-line note)
    plat_note = eng.get("platform_note") or ""
    plat_html = f'<div class="plat-note">{_e(plat_note)}</div>' if plat_note else ""

    # Right Column: 4 Bottom Summary Badges
    bot_html = []
    for b in eng["bottom_badges"][:4]:
        tone = _pill_cls(b.get("tone", "cyan"))
        bot_html.append(
            f'<div class="bbadge tone-{tone}">'
            f'<div class="bb-v">{_e(b.get("value", ""))}</div>'
            f'<div class="bb-l">{_e(b.get("label", ""))}</div>'
            f"</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px; height: 600px; overflow: hidden;
    background:
      radial-gradient(900px 420px at 14% -8%, rgba(34,211,238,0.13), transparent 60%),
      radial-gradient(760px 420px at 88% 108%, rgba(16,185,129,0.12), transparent 60%),
      radial-gradient(640px 320px at 52% 45%, rgba(99,102,241,0.08), transparent 65%),
      #070b14;
    color: #e6edf7;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    width: 1200px; height: 600px;
    padding: 12px 16px 9px 16px;
    display: flex; flex-direction: column; gap: 7px;
  }}
  .mono {{ font-family: ui-monospace, "Cascadia Code", "SF Mono", Consolas, monospace; font-variant-numeric: tabular-nums; }}

  /* Header */
  .hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
  .hdr-l {{ display: flex; flex-direction: column; gap: 2px; min-width: 0; }}
  .hdr-title-row {{ display: flex; align-items: center; gap: 8px; }}
  .hdr-title {{
    font-size: 19px; font-weight: 800; letter-spacing: 0.4px;
    background: linear-gradient(90deg, #f8fafc 0%, #67e8f9 55%, #6ee7b7 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    white-space: nowrap;
  }}
  .eng-pill {{
    font-size: 9px; font-weight: 800; letter-spacing: 0.6px;
    padding: 2.5px 8px; border-radius: 999px;
    background: linear-gradient(90deg, #06b6d4, #10b981);
    color: #041019; white-space: nowrap;
  }}
  .hdr-sub {{ font-size: 9.2px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .hdr-pills {{ display: flex; gap: 6px; flex-shrink: 0; }}
  .hpill {{
    padding: 4px 9px; border-radius: 8px;
    background: rgba(15,23,42,0.78); border: 1px solid rgba(56,189,248,0.32);
    text-align: center; min-width: 106px;
  }}
  .hpill.tone-green {{ border-color: rgba(52,211,153,0.42); }}
  .hpill.tone-amber {{ border-color: rgba(251,191,36,0.45); }}
  .hpill.tone-purple {{ border-color: rgba(167,139,250,0.42); }}
  .hpill.tone-pink {{ border-color: rgba(244,114,182,0.42); }}
  .hpill.tone-red {{ border-color: rgba(248,113,113,0.45); }}
  .hpill.tone-slate {{ border-color: rgba(148,163,184,0.34); }}
  .hpill-v {{ font-size: 10.5px; font-weight: 800; font-family: ui-monospace, Consolas, monospace; color: #f1f5f9; }}
  .hpill.tone-cyan .hpill-v {{ color: #67e8f9; }}
  .hpill.tone-green .hpill-v {{ color: #6ee7b7; }}
  .hpill.tone-amber .hpill-v {{ color: #fcd34d; }}
  .hpill.tone-purple .hpill-v {{ color: #c4b5fd; }}
  .hpill.tone-pink .hpill-v {{ color: #f9a8d4; }}
  .hpill.tone-red .hpill-v {{ color: #fca5a5; }}
  .hpill.tone-slate .hpill-v {{ color: #cbd5e1; }}
  .hpill-l {{ font-size: 7.4px; color: #94a3b8; letter-spacing: 0.35px; margin-top: 1px; text-transform: uppercase; }}

  /* Top 4 KPIs */
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
  .kpi {{
    background: rgba(13,20,36,0.86); border: 1px solid rgba(148,163,184,0.22);
    border-radius: 10px; padding: 7px 10px 6px 10px;
    display: flex; flex-direction: column; gap: 2px;
  }}
  .kpi.tone-green {{ border-color: rgba(52,211,153,0.38); }}
  .kpi.tone-cyan {{ border-color: rgba(56,189,248,0.38); }}
  .kpi.tone-purple {{ border-color: rgba(167,139,250,0.38); }}
  .kpi.tone-amber {{ border-color: rgba(251,191,36,0.42); }}
  .kpi.tone-pink {{ border-color: rgba(244,114,182,0.4); }}
  .kpi.tone-red {{ border-color: rgba(248,113,113,0.45); }}
  .kpi.tone-slate {{ border-color: rgba(148,163,184,0.34); }}
  .kpi-top {{ display: flex; justify-content: space-between; align-items: center; gap: 4px; }}
  .kpi-title {{ font-size: 8px; font-weight: 700; letter-spacing: 0.5px; color: #94a3b8; }}
  .badge {{
    font-size: 7.4px; font-weight: 800; padding: 1.5px 5.5px; border-radius: 999px;
    background: rgba(56,189,248,0.16); color: #67e8f9; border: 1px solid rgba(56,189,248,0.35);
    white-space: nowrap;
  }}
  .badge.tone-green {{ background: rgba(16,185,129,0.16); color: #6ee7b7; border-color: rgba(52,211,153,0.4); }}
  .badge.tone-amber {{ background: rgba(245,158,11,0.16); color: #fcd34d; border-color: rgba(251,191,36,0.4); }}
  .badge.tone-purple {{ background: rgba(139,92,246,0.16); color: #c4b5fd; border-color: rgba(167,139,250,0.4); }}
  .badge.tone-pink {{ background: rgba(236,72,153,0.16); color: #f9a8d4; border-color: rgba(244,114,182,0.4); }}
  .badge.tone-red {{ background: rgba(239,68,68,0.16); color: #fca5a5; border-color: rgba(248,113,113,0.45); }}
  .badge.tone-slate {{ background: rgba(148,163,184,0.16); color: #cbd5e1; border-color: rgba(148,163,184,0.38); }}
  .kpi-val {{
    font-size: 20px; font-weight: 800; line-height: 1.12;
    font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-variant-numeric: tabular-nums;
    color: #f8fafc;
  }}
  .kpi.tone-green .kpi-val {{ color: #6ee7b7; }}
  .kpi.tone-cyan .kpi-val {{ color: #67e8f9; }}
  .kpi.tone-purple .kpi-val {{ color: #c4b5fd; }}
  .kpi.tone-amber .kpi-val {{ color: #fcd34d; }}
  .kpi.tone-pink .kpi-val {{ color: #f9a8d4; }}
  .kpi.tone-red .kpi-val {{ color: #fca5a5; }}
  .kpi.tone-slate .kpi-val {{ color: #cbd5e1; }}
  .kpi-unit {{ font-size: 11px; font-weight: 700; color: #cbd5e1; }}
  .kpi-sub {{ font-size: 8.1px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  /* 3-Column Body */
  .cols {{ flex: 1; min-height: 0; display: grid; grid-template-columns: 1.06fr 1.04fr 0.94fr; gap: 8px; }}
  .panel {{
    background: rgba(11,18,32,0.84); border: 1px solid rgba(148,163,184,0.2);
    border-radius: 11px; padding: 8px 10px;
    display: flex; flex-direction: column; gap: 6px; min-height: 0; overflow: hidden;
  }}
  .phdr {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .ptitle {{ font-size: 9px; font-weight: 800; letter-spacing: 0.45px; color: #e2e8f0; display: flex; align-items: center; gap: 5px; white-space: nowrap; }}
  .dot {{ width: 6px; height: 6px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
  .dot-amber {{ background: #fbbf24; box-shadow: 0 0 6px #fbbf24; }}
  .dot-cyan {{ background: #22d3ee; box-shadow: 0 0 6px #22d3ee; }}
  .dot-green {{ background: #34d399; box-shadow: 0 0 6px #34d399; }}
  .psub {{ font-size: 7.7px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  /* Left Column: SLO Ladder Table */
  .slo-tbl {{ width: 100%; border-collapse: collapse; font-family: ui-monospace, Consolas, monospace; font-size: 8.4px; }}
  .slo-tbl th {{
    text-align: left; font-size: 7.2px; color: #64748b; font-weight: 700; letter-spacing: 0.4px;
    padding: 2px 4px 3px 4px; border-bottom: 1px solid rgba(148,163,184,0.16);
  }}
  .slo-tbl td {{ padding: 3px 4px; border-bottom: 1px solid rgba(148,163,184,0.08); white-space: nowrap; }}
  .slo-tbl tr.row-max {{ background: rgba(16,185,129,0.13); }}
  .slo-tbl tr.row-cliff {{ background: rgba(244,63,94,0.09); }}
  .c-conc {{ color: #e2e8f0; font-weight: 700; }}
  .c-agg {{ color: #67e8f9; font-weight: 700; text-align: right; }}
  .c-per {{ color: #cbd5e1; text-align: right; }}
  .c-ttft {{ color: #94a3b8; text-align: right; }}
  .c-mem {{ color: #94a3b8; text-align: right; font-size: 7.8px; }}
  .c-st {{ text-align: right; font-weight: 800; font-size: 7.6px; }}
  .st-pass {{ color: #34d399; }}
  .st-max {{ color: #fbbf24; }}
  .st-peak {{ color: #38bdf8; }}
  .st-cliff {{ color: #fb7185; }}
  .st-muted {{ color: #94a3b8; }}

  /* Left Column: Prefill Ladder */
  .sec-lbl {{ font-size: 7.6px; font-weight: 800; letter-spacing: 0.5px; color: #94a3b8; text-transform: uppercase; margin-top: 1px; }}
  .pf-list {{ display: flex; flex-direction: column; gap: 2.5px; }}
  .pf-row {{
    display: grid; grid-template-columns: 58px 82px 1fr; align-items: center; gap: 6px;
    background: rgba(15,23,42,0.72); border: 1px solid rgba(56,189,248,0.14);
    border-radius: 5px; padding: 2.5px 6px; font-family: ui-monospace, Consolas, monospace; font-size: 8.1px;
  }}
  .pf-d {{ color: #cbd5e1; font-weight: 700; }}
  .pf-tps {{ color: #67e8f9; font-weight: 800; }}
  .pf-note {{ color: #94a3b8; font-size: 7.6px; text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}

  /* Left Column: Solo c=1 5-Workload Strip */
  .solo-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; }}
  .solo-box {{
    background: rgba(15,23,42,0.82); border: 1px solid rgba(167,139,250,0.22);
    border-radius: 6px; padding: 3.5px 4px; text-align: center;
  }}
  .solo-k {{ font-size: 6.9px; font-weight: 800; color: #94a3b8; letter-spacing: 0.35px; }}
  .solo-v {{ font-size: 11px; font-weight: 800; font-family: ui-monospace, Consolas, monospace; color: #e2e8f0; margin-top: 1px; }}
  .solo-s {{ font-size: 6.8px; color: #64748b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  /* Left Column: Roofline */
  .roof-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; margin-top: auto; }}
  .roof-box {{
    background: rgba(15,23,42,0.75); border: 1px solid rgba(148,163,184,0.16);
    border-radius: 6px; padding: 4px 6px;
  }}
  .roof-k {{ font-size: 6.9px; font-weight: 700; color: #94a3b8; letter-spacing: 0.35px; text-transform: uppercase; }}
  .roof-v {{ font-size: 10.2px; font-weight: 800; font-family: ui-monospace, Consolas, monospace; color: #67e8f9; margin-top: 1px; }}
  .roof-s {{ font-size: 7.1px; color: #64748b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  /* Center Column: 9 Canonical Intelligence Bars */
  .pbars {{ display: flex; flex-direction: column; gap: 7.5px; margin-top: 2px; }}
  .pbar {{ display: flex; flex-direction: column; gap: 2.8px; }}
  .pbar-hdr {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }}
  .pbar-name {{ font-size: 8.9px; font-weight: 700; color: #f1f5f9; display: flex; align-items: center; gap: 4px; white-space: nowrap; }}
  .ptag {{
    font-size: 6.8px; font-weight: 800; padding: 1px 4.5px; border-radius: 4px;
    background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.28);
  }}
  .pbar-right {{ display: flex; align-items: baseline; gap: 6px; min-width: 0; }}
  .pbar-det {{ font-size: 7.6px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .pbar-pct {{ font-size: 9.8px; font-weight: 800; font-family: ui-monospace, Consolas, monospace; color: #f8fafc; min-width: 44px; text-align: right; }}
  .pbar-track {{ width: 100%; height: 5px; border-radius: 999px; background: rgba(30,41,59,0.92); overflow: hidden; }}
  .pbar-fill {{ height: 100%; border-radius: 999px; }}

  /* Center Column: Modes & Voxel Strip */
  .modes-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-top: auto; }}
  .mode-box {{
    background: rgba(15,23,42,0.82); border: 1px solid rgba(56,189,248,0.24);
    border-radius: 6px; padding: 4px 5px; text-align: center;
  }}
  .mode-box.tone-green {{ border-color: rgba(52,211,153,0.34); }}
  .mode-box.tone-amber {{ border-color: rgba(251,191,36,0.34); }}
  .mode-box.tone-purple {{ border-color: rgba(167,139,250,0.34); }}
  .mode-box.tone-pink {{ border-color: rgba(244,114,182,0.34); }}
  .mode-box.tone-red {{ border-color: rgba(248,113,113,0.38); }}
  .mode-box.tone-slate {{ border-color: rgba(148,163,184,0.32); }}
  .mode-k {{ font-size: 6.9px; font-weight: 800; color: #94a3b8; letter-spacing: 0.3px; }}
  .mode-v {{ font-size: 10.6px; font-weight: 800; font-family: ui-monospace, Consolas, monospace; color: #67e8f9; margin-top: 1px; }}
  .mode-box.tone-green .mode-v {{ color: #6ee7b7; }}
  .mode-box.tone-amber .mode-v {{ color: #fcd34d; }}
  .mode-box.tone-purple .mode-v {{ color: #c4b5fd; }}
  .mode-box.tone-pink .mode-v {{ color: #f9a8d4; }}
  .mode-box.tone-red .mode-v {{ color: #fca5a5; }}
  .mode-box.tone-slate .mode-v {{ color: #cbd5e1; }}
  .mode-s {{ font-size: 6.9px; color: #64748b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .voxel-strip {{
    background: rgba(15,23,42,0.84); border: 1px solid rgba(52,211,153,0.24);
    border-radius: 6px; padding: 3.5px 7px; font-family: ui-monospace, Consolas, monospace;
    font-size: 7.7px; color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .vx-k {{ color: #6ee7b7; font-weight: 800; }}

  /* Right Column: Engine Kernel Wins (2x2) */
  .wins-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; }}
  .win-box {{
    background: rgba(15,23,42,0.84); border: 1px solid rgba(56,189,248,0.24);
    border-radius: 7px; padding: 5.5px 7px; display: flex; flex-direction: column; gap: 1.5px;
  }}
  .win-box.tone-green {{ border-color: rgba(52,211,153,0.32); }}
  .win-box.tone-amber {{ border-color: rgba(251,191,36,0.32); }}
  .win-box.tone-purple {{ border-color: rgba(167,139,250,0.32); }}
  .win-box.tone-pink {{ border-color: rgba(244,114,182,0.32); }}
  .win-box.tone-red {{ border-color: rgba(248,113,113,0.36); }}
  .win-box.tone-slate {{ border-color: rgba(148,163,184,0.32); }}
  .win-t {{ font-size: 7.5px; font-weight: 800; letter-spacing: 0.4px; color: #67e8f9; text-transform: uppercase; }}
  .win-box.tone-green .win-t {{ color: #6ee7b7; }}
  .win-box.tone-amber .win-t {{ color: #fcd34d; }}
  .win-box.tone-purple .win-t {{ color: #c4b5fd; }}
  .win-box.tone-pink .win-t {{ color: #f9a8d4; }}
  .win-box.tone-red .win-t {{ color: #fca5a5; }}
  .win-box.tone-slate .win-t {{ color: #cbd5e1; }}
  .win-m {{ font-size: 10.6px; font-weight: 800; font-family: ui-monospace, Consolas, monospace; color: #f8fafc; }}
  .win-d {{ font-size: 7.3px; color: #94a3b8; line-height: 1.28; }}

  /* Right Column: Verification Gates */
  .gates {{ display: flex; flex-direction: column; gap: 3px; }}
  .gate-row {{
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
    background: rgba(15,23,42,0.75); border: 1px solid rgba(148,163,184,0.14);
    border-radius: 5px; padding: 3px 7px; font-size: 8px;
  }}
  .gate-k {{ color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .gate-v {{ font-family: ui-monospace, Consolas, monospace; font-weight: 800; color: #6ee7b7; white-space: nowrap; }}
  .gate-v.tone-cyan {{ color: #67e8f9; }}
  .gate-v.tone-amber {{ color: #fcd34d; }}
  .gate-v.tone-purple {{ color: #c4b5fd; }}
  .gate-v.tone-pink {{ color: #f9a8d4; }}
  .gate-v.tone-red {{ color: #fca5a5; }}
  .gate-v.tone-slate {{ color: #94a3b8; }}
  .plat-note {{ font-size: 7.5px; color: #94a3b8; line-height: 1.32; }}

  /* Right Column: 4 Bottom Badges */
  .bbadges {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; margin-top: auto; }}
  .bbadge {{
    background: rgba(15,23,42,0.88); border: 1px solid rgba(56,189,248,0.3);
    border-radius: 7px; padding: 4.5px 4px; text-align: center;
  }}
  .bbadge.tone-green {{ border-color: rgba(52,211,153,0.4); }}
  .bbadge.tone-amber {{ border-color: rgba(251,191,36,0.4); }}
  .bbadge.tone-purple {{ border-color: rgba(167,139,250,0.4); }}
  .bbadge.tone-pink {{ border-color: rgba(244,114,182,0.4); }}
  .bbadge.tone-red {{ border-color: rgba(248,113,113,0.45); }}
  .bbadge.tone-slate {{ border-color: rgba(148,163,184,0.34); }}
  .bb-v {{ font-size: 11px; font-weight: 800; font-family: ui-monospace, Consolas, monospace; color: #67e8f9; }}
  .bbadge.tone-green .bb-v {{ color: #6ee7b7; }}
  .bbadge.tone-amber .bb-v {{ color: #fcd34d; }}
  .bbadge.tone-purple .bb-v {{ color: #c4b5fd; }}
  .bbadge.tone-pink .bb-v {{ color: #f9a8d4; }}
  .bbadge.tone-red .bb-v {{ color: #fca5a5; }}
  .bbadge.tone-slate .bb-v {{ color: #cbd5e1; }}
  .bb-l {{ font-size: 6.7px; font-weight: 700; color: #94a3b8; letter-spacing: 0.35px; margin-top: 1px; text-transform: uppercase; }}

  /* Footer */
  .ftr {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 8.2px; color: #64748b; padding: 0 2px;
  }}
  .ftr-r {{ font-family: ui-monospace, Consolas, monospace; color: #6ee7b7; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div class="hdr-l">
      <div class="hdr-title-row">
        <div class="hdr-title">{_e(hdr["model"])} · {_e(hdr["rig"])} · {_e(hdr["wave"])}</div>
        <div class="eng-pill">{_e(hdr["engine_badge"])}</div>
      </div>
      <div class="hdr-sub">{_e(hdr["subtitle"])}</div>
    </div>
    <div class="hdr-pills">{"".join(hdr_pills_html)}</div>
  </div>

  <div class="kpis">{"".join(kpi_html)}</div>

  <div class="cols">
    <div class="panel">
      <div class="phdr">
        <div class="ptitle"><span class="dot dot-amber"></span>{_e(spd.get("title", "GOODPUT SLO & COLD PREFILL"))}</div>
        <div class="psub">{_e(spd.get("subtitle", "p95 < 2.0s & ≥ 15 t/s/u"))}</div>
      </div>
      <table class="slo-tbl">
        <thead><tr><th>CONC</th><th style="text-align:right">AGG T/S</th><th style="text-align:right">PER-STR</th><th style="text-align:right">P95 TTFT</th><th style="text-align:right">MEM / KV</th><th style="text-align:right">SLO</th></tr></thead>
        <tbody>{"".join(slo_rows_html)}</tbody>
      </table>
      <div class="sec-lbl">COLD PREFILL LADDER (4K → 1M)</div>
      <div class="pf-list">{"".join(pf_rows_html)}</div>
      <div class="sec-lbl">SOLO C=1 DECODE (5-WORKLOAD · TOK/S)</div>
      <div class="solo-grid">{"".join(solo_cells)}</div>
      <div class="roof-grid">{"".join(roof_html)}</div>
    </div>

    <div class="panel">
      <div class="phdr">
        <div class="ptitle"><span class="dot dot-cyan"></span>{_e(intel.get("title", "INTELLIGENCE CEILINGS (FRONTIER IQ v3)" if is_v3_1 else ("INTELLIGENCE CEILINGS (1,638 FRONTIER IQ v2)" if is_v3 else "INTELLIGENCE CEILINGS (1,108 IQ + 23 V4)")))}</div>
        <div class="psub">{_e(intel.get("subtitle", "Intelligence Pillars"))}</div>
      </div>
      <div class="pbars">{"".join(bars_html)}</div>
      {voxel_html}
      <div class="modes-grid">{"".join(mode_cards)}</div>
    </div>

    <div class="panel">
      <div class="phdr">
        <div class="ptitle"><span class="dot dot-green"></span>{_e(eng.get("title", "ENGINE STACK & VERIFICATION"))}</div>
        <div class="psub">{_e(eng.get("subtitle", "VERIFICATION GATE"))}</div>
      </div>
      <div class="wins-grid">{"".join(wins_html)}</div>
      <div class="sec-lbl">VERIFICATION &amp; FIDELITY GATE</div>
      <div class="gates">{"".join(gates_html)}</div>
      {plat_html}
      <div class="bbadges">{"".join(bot_html)}</div>
    </div>
  </div>

  <div class="ftr">
    <div>{_e(ftr["left"])}</div>
    <div class="ftr-r">{_e(ftr["right"])}</div>
  </div>
</div>
</body>
</html>
"""


def optimize_png_under_1mb(png_path: Path, max_bytes: int = 980_000) -> int:
    """Guarantee crisp PNG stays under 1 MiB (for fast GitHub social preview & X upload)."""
    sz = png_path.stat().st_size
    if sz <= max_bytes:
        return sz
    try:
        from PIL import Image
        with Image.open(png_path) as raw_im:
            im = raw_im.convert("RGBA")
        # Fast adaptive palette quantization keeps razor-sharp typography at ~350-550 KiB
        q = im.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        import tempfile
        fd, tmp_str = tempfile.mkstemp(dir=str(png_path.parent), prefix=".opt_", suffix=".png")
        os.close(fd)
        tmp_path = Path(tmp_str)
        try:
            q.save(tmp_path, format="PNG", optimize=True)
            new_sz = tmp_path.stat().st_size
            if new_sz < sz:
                tmp_path.replace(png_path)
                return new_sz
            return sz
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    except Exception:
        return sz


def render_png_from_html(html_str: str, out_png: Path, *, max_bytes: int = 980_000) -> Path:
    from playwright.sync_api import sync_playwright

    out_png.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--no-sandbox"])
        except Exception:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        ctx = browser.new_context(viewport={"width": 1200, "height": 600}, device_scale_factor=2)
        try:
            page = ctx.new_page()
            try:
                page.set_content(html_str, wait_until="load")
                page.screenshot(path=str(out_png), type="png")
            finally:
                page.close()
        finally:
            ctx.close()
            browser.close()
    final_sz = optimize_png_under_1mb(out_png, max_bytes=max_bytes)
    print(f"Rendered 2400x1200 Retina card: {out_png} ({final_sz / 1024:.1f} KiB)", flush=True)
    return out_png


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OpenLLMs Apples-to-Apples Retina Card Generator (openllms-card/v2 & v3)")
    ap.add_argument("card_json", help="Path to openllms-card/v2 or v3 JSON file")
    ap.add_argument("--out", default=None, help="Output PNG path (2400x1200, < 1 MiB)")
    ap.add_argument("--html-out", default=None, help="Optional HTML debug output path")
    ap.add_argument("--validate-only", action="store_true", help="Validate schema and exit without rendering")
    args = ap.parse_args(argv)

    data = json.loads(Path(args.card_json).read_text(encoding="utf-8"))
    errs = validate_card_data(data)
    if errs:
        print(f"SCHEMA VALIDATION FAILED ({len(errs)} error(s)):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 2
    print(f"SCHEMA OK ({data['schema']}): {data['header']['model']} · {data['header']['rig']} · {data['header']['wave']}")
    if args.validate_only:
        return 0

    html_str = render_html(data)
    if args.html_out:
        html_path = Path(args.html_out)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_str, encoding="utf-8")
    if not args.out:
        if args.html_out:
            return 0
        print("Pass --out <file.png> (or --validate-only / --html-out)", file=sys.stderr)
        return 2
    render_png_from_html(html_str, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
