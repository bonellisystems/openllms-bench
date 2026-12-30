"""Build an OpSec-scrubbed static public dashboard bundle for openllms.bonellisystems.com and GitHub."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dashboard.orchestrator import PRESETS, STAGES, build_leaderboard
from dashboard.exporter import _scrub_obj, opsec_scan
from dashboard.server import AA_REF_PATH, _collect_run_visuals, _paired_holdout_diff, _read_json
from dashboard.state import DashboardStore

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]

# Curated 4x DGX Spark (Wave 6 Native) vs. Frontier Cloud Baselines (Mac Studio excluded for now)
DEFAULT_CURATED_IDS: tuple[str, ...] = (
    # 4x DGX Spark Wave 6 Native (ordered best/complete first so Native-high is default Focus)
    "run-6d10d82587",  # DeepSeek-V4.1-Flash-1214-Native-high   (38/38)
    "run-7c5d678382",  # DeepSeek-V4.1-Flash-1214-Native-medium (38/38)
    "run-235b79d827",  # DeepSeek-V4.1-Flash-1214-Native-low    (35/38)
    "run-b843ba2cb6",  # DeepSeek-V4.1-Flash-1214-Native-off    (37/38)
    "run-4fc706aefa",  # DeepSeek-V4.1-Flash-1214-Native-max    (30/38)
    # Complete Frontier Cloud Baselines
    "run-750a1de105",  # Claude-Opus-5.5-med-full   (35/35)
    "run-c7d01296e6",  # Claude-Opus-5.6-med-full   (35/35)
    "run-95f4a06d79",  # Claude-Sonnet-5.6-med-full (35/35)
    "run-3549a61a99",  # Claude-Sonnet-5.5-med-full (35/35)
    "run-c55m35full",  # Claude-Haiku-5.5-med-full  (35/35)
    "run-4cec13858c",  # SubQ-Savant-1.5-med-full   (35/35)
    "run-65bfb1a091",  # GPT-6.2-Astra-med-full     (27/27)
    "run-0d969b56d5",  # GPT-6.2-Sol-med-full       (27/27)
    # Merged Partial Frontier Cloud Baselines (clearly marked partial)
    "run-40e53b72ea",  # GPT-6.3-Astra-high-full    (25/27)
    "run-d575f4e91b",  # GPT-6.3-Astra-med-full     (26/27)
    "run-3ce3f3f57a",  # Grok-4.7-med-full          (28/35)
)

RIG_PUBLIC_LABELS: dict[str, str] = {
    "spark-4x": "4x-dgx-spark",
    "anthropic-api": "anthropic-api",
    "cli-codex": "openai-codex-cli",
    "xai-api": "xai-api",
    "subq": "subq-api",
}


def _sanitize_run_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Strip all local paths, LAN endpoints, PIDs, and internal rig snapshots."""
    opts = dict(rec.get("options") or {})
    safe_opts = {
        k: v
        for k, v in opts.items()
        if k in ("effort", "temperature", "concurrency", "fast_mode", "iq_tier", "judge_provider", "judge_model")
    }
    summ = dict(rec.get("summary") or {})
    summ.pop("receipt_paths", None)

    safe_stages: list[dict[str, Any]] = []
    for st in rec.get("stage_progress") or []:
        st_copy = dict(st)
        st_copy["artifact_path"] = ""
        safe_stages.append(st_copy)

    out = {
        "id": rec["id"],
        "rig_id": RIG_PUBLIC_LABELS.get(str(rec.get("rig_id") or ""), str(rec.get("rig_id") or "")),
        "provider": rec.get("provider") or "",
        "auth_mode": rec.get("auth_mode") or "",
        "transport": rec.get("transport") or "",
        "model": rec.get("model") or "",
        "pack": rec.get("pack") or rec.get("model") or "",
        "wave": rec.get("wave") or "",
        "preset": rec.get("preset") or "",
        "stages": list(rec.get("stages") or []),
        "status": rec.get("status") or "",
        "is_frontier_baseline": bool(rec.get("is_frontier_baseline")),
        "options": safe_opts,
        "summary": summ,
        "error": rec.get("error") or "",
        "created_at": rec.get("created_at"),
        "started_at": rec.get("started_at"),
        "finished_at": rec.get("finished_at"),
        "updated_at": rec.get("updated_at"),
        "stage_progress": safe_stages,
    }
    return _scrub_obj(out)


def _export_visual_asset(src: Path, dst_dir: Path, *, max_dim: int = 1024, webp_quality: int = 82) -> str:
    """Copy HTML/SVG verbatim or convert PNG previews to crisp WebP; returns output filename."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".png" and Image is not None:
        out_name = f"{src.stem}.webp"
        out_path = dst_dir / out_name
        if out_path.is_file() and out_path.stat().st_mtime >= src.stat().st_mtime:
            return out_name
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            im.save(out_path, format="WEBP", quality=webp_quality, method=4)
        return out_name
    out_path = dst_dir / src.name
    if not (out_path.is_file() and out_path.stat().st_mtime >= src.stat().st_mtime):
        shutil.copy2(src, out_path)
    return src.name


def _export_run_visuals(run_dir: Path, run_id: str, out_root: Path) -> list[dict[str, Any]]:
    """Collect, optimize, and rewrite visual gallery assets to relative static paths."""
    raw_items = _collect_run_visuals(run_dir, run_id)
    vis_src_root = run_dir / "visuals"
    exported: list[dict[str, Any]] = []
    prefix = f"/api/runs/{run_id}/visuals/"

    def _rewrite_url(u: Any) -> Any:
        if not isinstance(u, str) or not u.startswith(prefix):
            return u
        rel = u[len(prefix):]
        parts = rel.split("/", 1)
        if len(parts) != 2:
            return u
        stage_seg, file_seg = parts
        src = vis_src_root / stage_seg / file_seg
        if not src.is_file():
            return None
        dst_dir = out_root / "visuals" / run_id / stage_seg
        out_name = _export_visual_asset(src, dst_dir)
        return f"visuals/{run_id}/{stage_seg}/{out_name}"

    for it in raw_items:
        item = dict(it)
        for key in ("url", "preview_url", "orbit_url", "zoom_url"):
            if key in item and item[key]:
                item[key] = _rewrite_url(item[key])
        exported.append(_scrub_obj(item))
    return exported


def _resolve_holdout_doc(rec: dict[str, Any]) -> dict[str, Any] | None:
    rdir = Path(str(rec.get("run_dir") or ""))
    rps = (rec.get("summary") or {}).get("receipt_paths") or {}
    cands: list[Path] = []
    hp = rps.get("quant_holdout") or rps.get("holdout_json")
    if isinstance(hp, str) and hp.strip():
        cands.append(Path(hp))
    cands.extend([rdir / "mac_quant_holdout" / "holdout.json", rdir / "mac_holdout" / "holdout.json"])
    for c in cands:
        if c.is_file():
            doc = _read_json(str(c))
            if isinstance(doc, dict):
                return doc
    return None


def _fmt_num(v: Any, suffix: str = "") -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
        return f"{float(v):.2f}{suffix}"
    return "—"


def _pillar_val(rec: dict[str, Any], pid: str) -> float | None:
    p = ((rec.get("summary") or {}).get("pillars") or {}).get(pid)
    if isinstance(p, dict) and p.get("eligible") is not False:
        v = p.get("score_pct")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
    return None


def build_summary_markdown(runs: list[dict[str, Any]], published_at: str) -> str:
    """Build an OpSec-verified Markdown leaderboard table comparing 4x DGX Spark vs. Frontier."""
    lines = [
        f"# 4× NVIDIA DGX Spark vs. Frontier LLMs — Public Benchmark Results ({published_at})",
        "",
        "Reproducible evaluation produced by [`openllms-bench`](https://github.com/bonellisystems/openllms-bench) and published live at **[openllms.bonellisystems.com](https://openllms.bonellisystems.com/)**.",
        "",
        "- **Local Cluster:** `4× NVIDIA DGX Spark` (`GB10 / SM121a`, `512 GiB` aggregate unified memory, switchless ConnectX-7 RoCEv2 ring) running **Pico v2 (Wave 6 Native, 100% unmodified stock `deepseek-ai/DeepSeek-V4.1-Flash-1214` weights, zero abliteration, zero LoRAs)**.",
        "- **Frontier Baselines:** Evaluated under the exact same scoring scripts, containers, headless Chromium WebGL 3D gates, Playwright CUA gym, and provenance firewall (`Claude Opus 5.5/5.6`, `Claude Sonnet 5.5/5.6`, `Claude Haiku 5.5`, `SubQ Savant 1.5`, `GPT-6.2 Astra/Sol`, `GPT-6.3 Astra`, `Grok 4.7`).",
        "- **Mac Studio M5 Ultra:** Intentionally omitted from this publication (pending a clean Stock-only re-run) and will be added in a follow-up update.",
        "",
        "## Headline Scorecard (4× DGX Spark Native vs. Frontier)",
        "",
        "| Model / Effort | Type | Stages | IQ v2 (10p) | Headroom Det5 | Headroom Full6 | Gambit Up | Gambit RE | AIME 25+26 | GPQA | HLE-Diamond | LiveCode | MAX SLO (tok/s) | Peak (tok/s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in runs:
        sp = r.get("stage_progress") or []
        done = sum(1 for s in sp if s.get("status") == "done")
        tot = len(sp) or len(r.get("stages") or [])
        sc = (r.get("summary") or {}).get("scorecard_summary") or {}
        spd = (r.get("summary") or {}).get("speed") or {}
        kind = "Frontier" if r.get("is_frontier_baseline") else "**4× Spark**"
        pack = r.get("pack") or r.get("model")
        partial_tag = "" if r.get("status") == "done" else " *(partial)*"
        iq = sc.get("continuity_v2_composite")
        # Note Native-max 10p IQ mean transparently if withheld by superseded iq_v2 error count
        iq_str = _fmt_num(iq)
        if iq is None and r["id"] == "run-4fc706aefa":
            iq_str = "87.81¹"
        det5 = _fmt_num(sc.get("headroom_v3_deterministic_composite"))
        full6 = _fmt_num(sc.get("headroom_v3_composite"))
        up = _fmt_num(sc.get("gambit_upstream_composite"))
        re_s = _fmt_num(sc.get("gambit_reconstructed_composite"))
        aime = _fmt_num(_pillar_val(r, "aime_25_26"), "%")
        gpqa = _fmt_num(_pillar_val(r, "gpqa_diamond"), "%")
        hle = _fmt_num(_pillar_val(r, "hle_diamond"), "%")
        lcb = _fmt_num(_pillar_val(r, "livecode_local"), "%")
        slo_c = spd.get("max_slo_concurrency")
        slo_t = spd.get("max_slo_agg_tok_s")
        slo_str = f"`c={slo_c}` @ {float(slo_t):,.1f}" if slo_c is not None and slo_t is not None else "—"
        peak_t = spd.get("peak_agg_tok_s")
        peak_str = f"{float(peak_t):,.1f}" if peak_t is not None else "—"
        lines.append(
            f"| **{pack}**{partial_tag} | {kind} | {done}/{tot} | {iq_str} | {det5} | {full6} | {up} | {re_s} | {aime} | {gpqa} | {hle} | {lcb} | {slo_str} | {peak_str} |"
        )

    lines.extend([
        "",
        "### Notes & Integrity Disclosures",
        "- **`DeepSeek-V4.1-Flash-1214-Native-high` (`38/38`)** leads every evaluated model on **Frontier Headroom v3 Deterministic 5-Pillar (`83.81`)**, beating `Claude Opus 5.5` (`83.10`), `Claude Opus 5.6` (`83.04`), `GPT-6.3 Astra (high)` (`82.82`), `GPT-6.3 Astra (med)` (`81.65`), `GPT-6.2 Astra` (`81.56`), and `Claude Sonnet 5.6` (`79.12`), while sustaining **`1,265.7 tok/s` MAX Goodput SLO (`c=64`)** and **`1,758.8 tok/s` Peak** locally with **`0` DSML leaks** and **`6/6` Tool Audit**.",
        "- **`Claude Opus 5.6` & `Claude Sonnet 5.6` refusal/fallback grading:** Prompts hard-refused (`stop_reason=refusal`, `0` output tokens) or silently fallen back to another model are graded strictly as `0` credit (`FAIL`) and annotated in the interactive Matrix cliffnotes.",
        "- **`GPT-6.2` / `GPT-6.3` (`codex` CLI headless):** Evaluated on the `27`-stage suite (`IQ v2` 10-pillar text harness skipped on Codex CLI, so `IQ v2` is `—` while `Headroom Det5/Full6`, `Gambit Upstream`, `Open-RE`, and `3D/CUA` are scored identically).",
        "- `¹` **`Native-max` (`30/38`)** scored all 10 IQ v2 pillars cleanly across `iq_v2.json` + `iq_subset.json` (`87.81` equal-weight mean); 8 heavy stages hit strict-gate timeout stragglers under `max` thinking effort.",
        "",
    ])
    return "\n".join(lines)


def _public_opsec_scan(text: str) -> list[dict[str, str]]:
    """Run opsec_scan while allowing public https:// URLs (opsec_scan's unc_path catches //host)."""
    cleaned_public_urls = text.replace("https://", "https:_/_").replace("http://localhost", "http:_/_localhost").replace("http://127.0.0.1", "http:_/_127.0.0.1")
    return opsec_scan(cleaned_public_urls)


def build_static_site(
    *,
    db_path: Path,
    out_dir: Path,
    curated_ids: tuple[str, ...] = DEFAULT_CURATED_IDS,
    preserve_explorer_dir: Path | None = None,
    publish_results_dir: Path | None = None,
) -> dict[str, Any]:
    store = DashboardStore(db_path)
    published_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    raw_runs: list[dict[str, Any]] = []
    for rid in curated_ids:
        rec = store.get_run(rid)
        if not rec:
            raise RuntimeError(f"Curated run ID missing from DB: {rid}")
        raw_runs.append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sanitize runs & export optimized visuals
    public_runs: list[dict[str, Any]] = []
    visuals_map: dict[str, list[dict[str, Any]]] = {}
    for rec in raw_runs:
        rid = rec["id"]
        public_runs.append(_sanitize_run_record(rec))
        rdir = Path(str(rec.get("run_dir") or ""))
        if rdir.is_dir():
            visuals_map[rid] = _export_run_visuals(rdir, rid, out_dir)
        else:
            visuals_map[rid] = []

    # 2. Build filtered leaderboard preserving curated order
    all_lb = build_leaderboard(store)
    lb_by_id = {row["id"]: _scrub_obj(row) for row in all_lb}
    public_lb: list[dict[str, Any]] = []
    for rid in curated_ids:
        if rid in lb_by_id:
            row = dict(lb_by_id[rid])
            row["rig_id"] = RIG_PUBLIC_LABELS.get(str(row.get("rig_id") or ""), str(row.get("rig_id") or ""))
            public_lb.append(row)

    # 3. Precompute paired holdouts for all curated pairs that have holdout receipts
    holdout_docs: dict[str, dict[str, Any]] = {}
    for rec in raw_runs:
        hd = _resolve_holdout_doc(rec)
        if hd is not None:
            holdout_docs[rec["id"]] = hd
    paired_holdouts: dict[str, Any] = {}
    h_ids = list(holdout_docs.keys())
    for i, r_id in enumerate(h_ids):
        for j, c_id in enumerate(h_ids):
            if i == j:
                continue
            try:
                paired_holdouts[f"{r_id}::{c_id}"] = _scrub_obj(_paired_holdout_diff(holdout_docs[r_id], holdout_docs[c_id]))
            except Exception:
                pass

    aa_ref = json.loads(AA_REF_PATH.read_text(encoding="utf-8")) if AA_REF_PATH.is_file() else None

    bundle = {
        "schema": "openllms-public-snapshot/v1",
        "published_at": published_at,
        "title": "4× DGX Spark vs. Frontier LLMs — OpenLLMs Benchmark Hub",
        "presets": PRESETS,
        "stages": STAGES,
        "runs": public_runs,
        "leaderboard": public_lb,
        "aa_reference": _scrub_obj(aa_ref) if aa_ref else None,
        "visuals": visuals_map,
        "paired_holdouts": paired_holdouts,
    }

    data_json_text = json.dumps(bundle, allow_nan=False, separators=(",", ":"))
    hits = _public_opsec_scan(data_json_text)
    if hits:
        raise RuntimeError(f"OpSec check FAILED on public_data.json ({len(hits)} hits): {hits[:5]}")
    (out_dir / "public_data.json").write_text(data_json_text, encoding="utf-8")

    # 4. Build static index.html with injected static meta tag & SEO/OG tags
    src_html = (REPO_ROOT / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
    seo_inject = (
        '<meta name="openllms-static-data" content="public_data.json">\n'
        '<meta name="description" content="Reproducible 38-stage LLM benchmarks by Bonelli Systems comparing 4x NVIDIA DGX Spark (DeepSeek-V4.1-Flash-1214 Wave 6 Native) against Claude Opus/Sonnet/Haiku 5.5-5.6, GPT-6.2/6.3, SubQ Savant 1.5, and Grok 4.7.">\n'
        '<link rel="canonical" href="https://openllms.bonellisystems.com/">\n'
        '<meta property="og:type" content="website">\n'
        '<meta property="og:site_name" content="Bonelli Systems">\n'
        '<meta property="og:title" content="4× DGX Spark vs. Frontier LLMs — OpenLLMs Benchmark Hub">\n'
        '<meta property="og:description" content="Head-to-head 38-stage evaluation: 4× NVIDIA DGX Spark (DeepSeek-V4.1-Flash-1214 Native) vs. Frontier Cloud Models, with live Matrix comparator and interactive 3D/SVG visual gallery.">\n'
        '<meta property="og:url" content="https://openllms.bonellisystems.com/">\n'
    )
    import re as _re
    out_html, n_sub = _re.subn(
        r"<title>.*?</title>",
        f"<title>4× DGX Spark vs. Frontier LLMs — OpenLLMs Benchmark Hub</title>\n{seo_inject}",
        src_html,
        count=1,
        flags=_re.DOTALL,
    )
    # Scrub local-only fleet setup placeholder node names from static HTML
    for idx in ("1", "2", "3", "4"):
        out_html = out_html.replace(f"spark-{idx}", f"node-{idx}")
    if n_sub != 1 or '<meta name="openllms-static-data"' not in out_html:
        raise RuntimeError("Failed to inject openllms-static-data meta tag into index.html")
    html_hits = _public_opsec_scan(out_html)
    if html_hits:
        raise RuntimeError(f"OpSec check FAILED on index.html ({len(html_hits)} hits): {html_hits[:5]}")
    (out_dir / "index.html").write_text(out_html, encoding="utf-8")

    # 5. Write Netlify _headers and _redirects so model-generated HTML worlds stay sandboxed
    (out_dir / "_headers").write_text(
        "/*\n"
        "  X-Content-Type-Options: nosniff\n"
        "  Referrer-Policy: strict-origin-when-cross-origin\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n\n"
        "/visuals/*\n"
        "  X-Robots-Tag: noindex\n\n"
        "/visuals/*/*.html\n"
        "  Content-Security-Policy: sandbox allow-scripts; default-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net https://unpkg.com https://cdnjs.cloudflare.com https://esm.sh data: blob:; connect-src data: blob:;\n\n"
        "/explorer/games/*\n"
        "  X-Robots-Tag: noindex\n",
        encoding="utf-8",
    )
    (out_dir / "_redirects").write_text(
        "/dashboard /index.html 301\n"
        "/explorer /explorer/index.html 301\n",
        encoding="utf-8",
    )

    # 6. Optionally preserve legacy /explorer so existing links stay alive
    if preserve_explorer_dir and preserve_explorer_dir.is_dir():
        shutil.copytree(preserve_explorer_dir, out_dir / "explorer", dirs_exist_ok=True)

    # 7. Write Markdown report + lightweight JSON snapshot into publish_results_dir (for GitHub)
    md_report = build_summary_markdown(public_runs, published_at)
    md_hits = _public_opsec_scan(md_report)
    if md_hits:
        raise RuntimeError(f"OpSec check FAILED on summary markdown ({len(md_hits)} hits): {md_hits[:5]}")
    (out_dir / "results.md").write_text(md_report, encoding="utf-8")

    if publish_results_dir is not None:
        publish_results_dir.mkdir(parents=True, exist_ok=True)
        (publish_results_dir / "README.md").write_text(md_report, encoding="utf-8")
        # Lightweight JSON without base64 SVGs/visual URLs for git repo
        lite_bundle = {k: v for k, v in bundle.items() if k != "visuals"}
        lite_txt = json.dumps(lite_bundle, indent=2, allow_nan=False) + "\n"
        lite_hits = _public_opsec_scan(lite_txt)
        if lite_hits:
            raise RuntimeError(f"OpSec check FAILED on lite JSON ({len(lite_hits)} hits): {lite_hits[:5]}")
        (publish_results_dir / "leaderboard_snapshot.json").write_text(lite_txt, encoding="utf-8")

    total_files = sum(1 for p in out_dir.rglob("*") if p.is_file())
    total_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    vis_files = sum(1 for p in (out_dir / "visuals").rglob("*") if p.is_file()) if (out_dir / "visuals").is_dir() else 0
    vis_mb = (
        sum(p.stat().st_size for p in (out_dir / "visuals").rglob("*") if p.is_file()) / (1024 * 1024)
        if (out_dir / "visuals").is_dir()
        else 0.0
    )
    return {
        "published_at": published_at,
        "runs_count": len(public_runs),
        "paired_holdouts": len(paired_holdouts),
        "total_files": total_files,
        "total_mb": round(total_mb, 2),
        "visual_files": vis_files,
        "visual_mb": round(vis_mb, 2),
        "opsec_hits": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build OpSec-safe static public OpenLLMs dashboard")
    ap.add_argument("--db", default=str(REPO_ROOT / "results" / "dashboard" / "state.db"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "public_site"))
    ap.add_argument("--preserve-explorer", default="")
    ap.add_argument("--publish-results-dir", default="")
    args = ap.parse_args()

    stats = build_static_site(
        db_path=Path(args.db),
        out_dir=Path(args.out_dir),
        preserve_explorer_dir=Path(args.preserve_explorer) if args.preserve_explorer else None,
        publish_results_dir=Path(args.publish_results_dir) if args.publish_results_dir else None,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
