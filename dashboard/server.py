#!/usr/bin/env python3
"""Zero-dependency stdlib HTTP server for the OpenLLMs Dashboard & 5-Rig HTTP /v1 Orchestrator.

Usage:
  python -m dashboard.server --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from benchmarks.frontier_scorecard import _paired_holdout_diff, _read_json
from benchmarks.quant_panels import extract_svg_markup, svg_status
from dashboard.config import (
    RigRegistry,
    get_env_status,
    load_dotenv_into_env,
    probe_all_rigs,
    probe_single_rig,
    set_env_var,
    validate_rig,
)
from dashboard.exporter import export_retina_card_json, export_wave_markdown
from dashboard.orchestrator import PRESETS, REPO_ROOT, STAGES, Orchestrator, build_leaderboard
from dashboard.state import DashboardStore

DASHBOARD_DIR = Path(__file__).resolve().parent
STATIC_INDEX = DASHBOARD_DIR / "static" / "index.html"
AA_REF_PATH = DASHBOARD_DIR / "aa_reference_2026_12_19.json"
DEFAULT_DB_PATH = DASHBOARD_DIR.parent / "results" / "dashboard" / "state.db"


class _DashboardState:
    def __init__(
        self,
        *,
        rigs_path: str | Path | None = None,
        dotenv_path: str | Path | None = None,
        db_path: str | Path | None = None,
        runs_root: str | Path | None = None,
        stage_executor: Any = None,
    ) -> None:
        self.dotenv_path = Path(dotenv_path) if dotenv_path else None
        load_dotenv_into_env(self.dotenv_path)
        self.registry = RigRegistry(rigs_path)
        self.store = DashboardStore(db_path or DEFAULT_DB_PATH)
        self.orchestrator = Orchestrator(
            self.registry, self.store, runs_root=runs_root, stage_executor=stage_executor
        )
        self.shutdown_event = threading.Event()


def _compare_runs(store: DashboardStore, ref: str, cand: str) -> tuple[int, dict[str, Any]]:
    r_doc = store.get_run(ref)
    c_doc = store.get_run(cand)
    if not r_doc or not c_doc:
        return 404, {"detail": "Reference or candidate run not found"}
    r_pillars = (r_doc.get("summary") or {}).get("pillars") or {}
    c_pillars = (c_doc.get("summary") or {}).get("pillars") or {}
    all_pids = sorted(set(r_pillars.keys()) | set(c_pillars.keys()))
    pillar_deltas: dict[str, Any] = {}
    for pid in all_pids:
        rp_d = r_pillars.get(pid) if isinstance(r_pillars.get(pid), dict) else {}
        cp_d = c_pillars.get(pid) if isinstance(c_pillars.get(pid), dict) else {}
        rv = None if rp_d.get("eligible") is False else rp_d.get("score_pct")
        cv = None if cp_d.get("eligible") is False else cp_d.get("score_pct")
        delta = (
            round(float(cv) - float(rv), 2)
            if isinstance(rv, (int, float)) and not isinstance(rv, bool) and isinstance(cv, (int, float)) and not isinstance(cv, bool)
            else None
        )
        pillar_deltas[pid] = {"reference": rv, "candidate": cv, "delta_pp": delta}

    def _resolve_holdout_path(doc: dict[str, Any]) -> Path | None:
        rps = (doc.get("summary") or {}).get("receipt_paths") or {}
        hp = rps.get("quant_holdout") or rps.get("holdout_json")
        rdir = Path(str(doc.get("run_dir") or "")) if doc.get("run_dir") else None
        allowed_roots = [(REPO_ROOT / "results").resolve(), (REPO_ROOT / "machines").resolve()]
        if rdir is not None:
            try:
                allowed_roots.append(rdir.resolve())
            except OSError:
                pass
        cands: list[Path] = []
        if isinstance(hp, str) and hp.strip():
            hp_p = Path(hp)
            if hp_p.is_absolute():
                cands.append(hp_p)
            else:
                if rdir is not None:
                    cands.append(rdir / hp_p)
                cands.append(REPO_ROOT / hp_p)
        if rdir is not None:
            cands.extend([rdir / "mac_quant_holdout" / "holdout.json", rdir / "mac_holdout" / "holdout.json"])
        for c in cands:
            try:
                res = c.resolve()
                if res.is_file() and any(res == rt or rt in res.parents for rt in allowed_roots):
                    return res
            except OSError:
                continue
        return None

    paired_holdout = None
    r_hp = _resolve_holdout_path(r_doc)
    c_hp = _resolve_holdout_path(c_doc)
    if r_hp is not None and c_hp is not None:
        try:
            paired_holdout = _paired_holdout_diff(_read_json(str(r_hp)), _read_json(str(c_hp)))  # type: ignore[arg-type]
        except Exception as exc:
            paired_holdout = {"error": str(exc)}

    r_opts = r_doc.get("options") or {}
    c_opts = c_doc.get("options") or {}
    return 200, {
        "reference": {
            "id": r_doc["id"], "model": r_doc["model"], "pack": r_doc["pack"], "transport": r_doc["transport"],
            "effort": r_opts.get("effort"), "iq_tier": r_opts.get("iq_tier"), "fast_mode": bool(r_opts.get("fast_mode")),
            "telemetry": ((r_doc.get("summary") or {}).get("scorecard_summary") or {}).get("telemetry") or {},
        },
        "candidate": {
            "id": c_doc["id"], "model": c_doc["model"], "pack": c_doc["pack"], "transport": c_doc["transport"],
            "effort": c_opts.get("effort"), "iq_tier": c_opts.get("iq_tier"), "fast_mode": bool(c_opts.get("fast_mode")),
            "telemetry": ((c_doc.get("summary") or {}).get("scorecard_summary") or {}).get("telemetry") or {},
        },
        "pillar_deltas": pillar_deltas,
        "paired_holdout": paired_holdout,
    }


def _collect_run_visuals(run_dir: Path, run_id: str) -> list[dict[str, Any]]:
    """Collect saved 3D/Voxel/Code2Video HTML worlds and validated Pelican/SVG drawings for a run."""
    items: list[dict[str, Any]] = []
    vis_root = run_dir / "visuals"
    if vis_root.is_dir():
        for stage_dir in sorted(p for p in vis_root.iterdir() if p.is_dir()):
            stage = stage_dir.name
            meta_by_id: dict[str, dict[str, Any]] = {}
            stage_json = run_dir / f"{stage}.json"
            if stage_json.is_file():
                try:
                    doc = json.loads(stage_json.read_text(encoding="utf-8"))
                    for r in doc.get("rows") or []:
                        if isinstance(r, dict) and r.get("id"):
                            meta_by_id[str(r["id"])] = r
                except Exception:
                    pass
            for html_file in sorted(stage_dir.glob("*.html")):
                vid = html_file.stem
                meta = meta_by_id.get(vid) or {}
                item: dict[str, Any] = {
                    "kind": "html_3d",
                    "stage": stage,
                    "id": vid,
                    "title": str(meta.get("title") or vid),
                    "theme": str(meta.get("theme") or ""),
                    "status": str(meta.get("status") or "saved"),
                    "completion_tokens": meta.get("completion_tokens"),
                    "render_fps": meta.get("render_fps"),
                    "orbit_diff": meta.get("orbit_diff"),
                    "visual_quality_pct": meta.get("visual_quality_pct"),
                    "url": f"/api/runs/{run_id}/visuals/{stage}/{html_file.name}",
                }
                for key, suffix in (("preview_url", "_hero.png"), ("orbit_url", "_orbit.png"), ("zoom_url", "_zoom.png")):
                    cand_png = stage_dir / f"{vid}{suffix}"
                    if cand_png.is_file():
                        item[key] = f"/api/runs/{run_id}/visuals/{stage}/{cand_png.name}"
                items.append(item)
            for png_file in sorted(stage_dir.glob("*_final.png")):
                vid = png_file.stem[:-6] if png_file.stem.endswith("_final") else png_file.stem
                meta = meta_by_id.get(vid) or {}
                items.append({
                    "kind": "screenshot",
                    "stage": stage,
                    "id": vid,
                    "title": str(meta.get("family") or vid),
                    "status": str(meta.get("status") or "saved"),
                    "completion_tokens": meta.get("completion_tokens"),
                    "preview_url": f"/api/runs/{run_id}/visuals/{stage}/{png_file.name}",
                    "url": f"/api/runs/{run_id}/visuals/{stage}/{png_file.name}",
                })

    for svg_json in (run_dir / "mac_svg_visual" / "svg.json", run_dir / "svg.json"):
        if not svg_json.is_file():
            continue
        try:
            doc = json.loads(svg_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        briefs = {
            str(it.get("id")): (str(it.get("prompt") or "").splitlines() or [str(it.get("id"))])[0]
            for it in (doc.get("items") or [])
            if isinstance(it, dict) and it.get("id")
        }
        for row in doc.get("rows") or []:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            rid = str(row["id"])
            ans = str(row.get("answer") or "")
            svg_markup = extract_svg_markup(ans)
            is_valid = bool(svg_markup) and svg_status(ans) == "review"
            entry: dict[str, Any] = {
                "kind": "svg",
                "stage": "svg_visual",
                "id": rid,
                "title": briefs.get(rid) or rid,
                "status": "review" if is_valid else str(row.get("status") or "invalid_svg"),
                "completion_tokens": row.get("output"),
                "seconds": row.get("seconds"),
                "svg_b64": base64.b64encode(svg_markup.encode("utf-8")).decode("ascii") if is_valid else None,
            }
            items.append(entry)
        break
    return items


def _make_handler(state: _DashboardState) -> type[BaseHTTPRequestHandler]:
    registry = state.registry
    store = state.store
    orch = state.orchestrator

    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, code: int, content_type: str, data: bytes, *, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            for hk, hv in (extra_headers or {}).items():
                self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(data)

        def _check_csrf(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip()
            if host_hdr:
                parsed_h = urlparse(f"http://{host_hdr}").hostname or ""
                if parsed_h.lower() not in ("127.0.0.1", "localhost", "::1"):
                    self.close_connection = True
                    self._send_json(403, {"detail": f"Invalid Host header rejected: {host_hdr}"})
                    return False
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                host = (urlparse(origin).hostname or "").lower()
                if host not in ("127.0.0.1", "localhost", "::1"):
                    self.close_connection = True
                    self._send_json(403, {"detail": f"Cross-origin request rejected: {origin}"})
                    return False
            return True

        def _read_json_body(self, *, require_json_ct: bool = False) -> dict[str, Any]:
            import math as _math

            def _reject_const(c: str) -> Any:
                raise ValueError(f"Non-finite JSON constant rejected: {c}")

            def _check_finite(x: Any) -> None:
                if isinstance(x, float) and not _math.isfinite(x):
                    raise ValueError("Non-finite float value rejected (NaN/Infinity)")
                if isinstance(x, list):
                    for item in x:
                        _check_finite(item)
                elif isinstance(x, dict):
                    for val in x.values():
                        _check_finite(val)

            length = int(self.headers.get("Content-Length") or "0")
            if length < 0 or length > 4 * 1024 * 1024:
                raise ValueError("Invalid Content-Length")
            if require_json_ct and length > 0:
                ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ct != "application/json":
                    raise PermissionError("Content-Type must be application/json")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_const)
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            _check_finite(obj)
            return obj

        def _handle_sse(self) -> None:
            self.close_connection = True
            q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
            resync_flag = threading.Event()

            def _cb(msg: dict[str, Any]) -> None:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    resync_flag.set()

            orch.subscribe(_cb)
            try:
                if hasattr(self, "connection") and self.connection is not None:
                    self.connection.settimeout(15.0)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                hello = json.dumps({"kind": "hello", "locks": orch.locks.snapshot()}, allow_nan=False)
                self.wfile.write(f"data: {hello}\n\n".encode("utf-8"))
                self.wfile.flush()
                while not state.shutdown_event.is_set():
                    if resync_flag.is_set():
                        resync_flag.clear()
                        self.wfile.write(b'data: {"kind": "resync"}\n\n')
                        self.wfile.flush()
                    try:
                        msg = q.get(timeout=1.0)
                        self.wfile.write(f"data: {json.dumps(msg, allow_nan=False)}\n\n".encode("utf-8"))
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError, ValueError):
                pass
            finally:
                orch.unsubscribe(_cb)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            def _q(name: str, default: str = "") -> str:
                vals = qs.get(name)
                return vals[0] if vals else default

            if path == "/":
                if not STATIC_INDEX.is_file():
                    self._send_json(404, {"detail": "Dashboard UI not found"})
                    return
                self._send_bytes(200, "text/html; charset=utf-8", STATIC_INDEX.read_bytes())
                return

            if path == "/api/presets":
                self._send_json(200, {"presets": PRESETS, "stages": STAGES})
                return

            if path == "/api/rigs":
                self._send_json(200, {"rigs": registry.list_rigs(), "locks": orch.locks.snapshot()})
                return

            if path == "/api/docker/status":
                from benchmarks.mac_enterprise import check_docker_daemon
                d_ok, d_info = check_docker_daemon(timeout_s=5.0)
                self._send_json(200, {"available": d_ok, "detail": d_info})
                return

            if path == "/api/env":
                extra = [str(r.get("api_key_env") or "") for r in registry.list_rigs() if r.get("api_key_env")]
                self._send_json(200, {"vars": get_env_status(state.dotenv_path, extra_vars=extra)})
                return

            if path == "/api/rigs/health":
                rigs = registry.list_rigs()
                health = asyncio.run(probe_all_rigs(rigs))
                self._send_json(200, {"health": health, "locks": orch.locks.snapshot()})
                return

            if path == "/api/runs":
                status = _q("status") or None
                try:
                    limit = max(1, min(500, int(_q("limit", "100"))))
                except ValueError:
                    self._send_json(400, {"detail": "Invalid limit"})
                    return
                runs = store.list_runs(status=status, limit=limit)
                if not status:
                    seen_ids = {r["id"] for r in runs}
                    active = [r for r in store.list_active_runs() if r["id"] not in seen_ids]
                    runs = active + runs
                self._send_json(200, {"runs": runs, "locks": orch.locks.snapshot()})
                return

            if path == "/api/leaderboard":
                inc_aa = _q("include_aa_ref").lower() in ("1", "true", "yes")
                out: dict[str, Any] = {"rows": build_leaderboard(store)}
                if inc_aa and AA_REF_PATH.is_file():
                    out["aa_reference"] = json.loads(AA_REF_PATH.read_text(encoding="utf-8"))
                self._send_json(200, out)
                return

            if path == "/api/compare":
                ref = _q("ref")
                cand = _q("cand")
                if not ref or not cand:
                    self._send_json(400, {"detail": "Both ref and cand query parameters are required"})
                    return
                code, body = _compare_runs(store, ref, cand)
                self._send_json(code, body)
                return

            if path == "/api/events":
                self._handle_sse()
                return

            parts = [unquote(p) for p in path.split("/") if p]
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "runs":
                rec = store.get_run(parts[2])
                if not rec:
                    self._send_json(404, {"detail": "Run not found"})
                    return
                self._send_json(200, {"run": rec})
                return

            if len(parts) == 4 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "logs":
                try:
                    tail = max(1, min(2000, int(_q("tail", "200"))))
                except ValueError:
                    self._send_json(400, {"detail": "Invalid tail"})
                    return
                try:
                    self._send_json(200, orch.read_logs(parts[2], stage=_q("stage"), tail=tail))
                except ValueError as exc:
                    self._send_json(400, {"detail": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(404, {"detail": str(exc)})
                return

            if len(parts) == 4 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "visuals":
                rec = store.get_run(parts[2])
                if not rec:
                    self._send_json(404, {"detail": "Run not found"})
                    return
                self._send_json(200, {"run_id": parts[2], "items": _collect_run_visuals(Path(rec["run_dir"]), parts[2])})
                return

            if len(parts) == 6 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "visuals":
                rec = store.get_run(parts[2])
                if not rec:
                    self._send_json(404, {"detail": "Run not found"})
                    return
                stage_seg, file_seg = parts[4], parts[5]
                if (
                    not re.fullmatch(r"[A-Za-z0-9._-]+", stage_seg)
                    or not re.fullmatch(r"[A-Za-z0-9._-]+", file_seg)
                    or ".." in stage_seg
                    or ".." in file_seg
                ):
                    self._send_json(400, {"detail": "Invalid visual path"})
                    return
                vis_root = (Path(rec["run_dir"]) / "visuals").resolve()
                target = (vis_root / stage_seg / file_seg).resolve()
                if not target.is_relative_to(vis_root):
                    self._send_json(400, {"detail": "Visual path outside run directory"})
                    return
                if target.suffix.lower() not in (".html", ".svg", ".png"):
                    self._send_json(400, {"detail": "Unsupported visual file type"})
                    return
                if not target.is_file():
                    self._send_json(404, {"detail": "Visual artifact not found"})
                    return
                if target.suffix.lower() == ".png":
                    self._send_bytes(
                        200,
                        "image/png",
                        target.read_bytes(),
                        extra_headers={
                            "Cache-Control": "no-store",
                            "X-Content-Type-Options": "nosniff",
                        },
                    )
                    return
                if target.suffix.lower() == ".html":
                    self._send_bytes(
                        200,
                        "text/html; charset=utf-8",
                        target.read_bytes(),
                        extra_headers={
                            "Content-Security-Policy": (
                                "sandbox allow-scripts; "
                                "default-src 'self' 'unsafe-inline' 'unsafe-eval' "
                                "https://cdn.jsdelivr.net https://unpkg.com https://cdnjs.cloudflare.com https://esm.sh data: blob:; "
                                "connect-src data: blob:;"
                            ),
                            "Cache-Control": "no-store",
                        },
                    )
                    return
                self._send_bytes(
                    200,
                    "image/svg+xml; charset=utf-8",
                    target.read_bytes(),
                    extra_headers={"Content-Security-Policy": "sandbox", "Cache-Control": "no-store"},
                )
                return

            if len(parts) == 4 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "export":
                rec = store.get_run(parts[2])
                if not rec:
                    self._send_json(404, {"detail": "Run not found"})
                    return
                if _q("format", "markdown") == "retina_json":
                    self._send_json(200, export_retina_card_json(rec))
                    return
                frontier = store.list_frontier_runs()
                self._send_json(200, export_wave_markdown(rec, frontier_runs=frontier))
                return

            self._send_json(404, {"detail": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_csrf():
                return
            path = urlparse(self.path).path.rstrip("/") or "/"
            try:
                body = self._read_json_body(require_json_ct=True)
            except PermissionError as exc:
                self.close_connection = True
                self._send_json(415, {"detail": str(exc)})
                return
            except ValueError as exc:
                self.close_connection = True
                self._send_json(400, {"detail": str(exc)})
                return

            if path == "/api/rigs":
                try:
                    saved = registry.upsert_rig(body)
                except (ValueError, TypeError) as exc:
                    self._send_json(400, {"detail": str(exc)})
                    return
                self._send_json(200, {"rig": saved})
                return

            if path == "/api/rigs/bulk":
                try:
                    saved_all = registry.upsert_many(body.get("rigs") or [])
                except (ValueError, TypeError) as exc:
                    self._send_json(400, {"detail": str(exc)})
                    return
                self._send_json(200, {"rigs": saved_all, "locks": orch.locks.snapshot()})
                return

            if path == "/api/rigs/test":
                try:
                    all_rigs = registry.list_rigs()
                    known = {str(r.get("id")) for r in all_rigs} | {str(body.get("id") or "").strip()}
                    clean = validate_rig(body, known_ids=known)
                except (ValueError, TypeError) as exc:
                    self._send_json(400, {"detail": str(exc)})
                    return
                member_of = [
                    str(r["id"]) for r in all_rigs
                    if r.get("kind") == "local_cluster" and clean["id"] in (r.get("members") or [])
                ]
                health = asyncio.run(probe_single_rig(clean, member_of_clusters=member_of or None))
                self._send_json(200, {"health": health})
                return

            if path == "/api/env":
                try:
                    extra = [str(r.get("api_key_env") or "") for r in registry.list_rigs() if r.get("api_key_env")]
                    updated = set_env_var(
                        state.dotenv_path,
                        str(body.get("name") or ""),
                        str(body.get("value") or ""),
                        extra_vars=extra,
                    )
                except (ValueError, TypeError) as exc:
                    self._send_json(400, {"detail": str(exc)})
                    return
                self._send_json(200, {"vars": updated})
                return

            if path == "/api/runs":
                try:
                    if body.get("rig_ids"):
                        created = orch.submit_batch(body)
                        self._send_json(200, {"runs": created, "locks": orch.locks.snapshot()})
                        return
                    created_one = orch.submit_run(body)
                    self._send_json(200, {"runs": [created_one], "run": created_one, "locks": orch.locks.snapshot()})
                except (ValueError, TypeError) as exc:
                    self._send_json(400, {"detail": str(exc)})
                return

            if path == "/api/export/wave":
                cur_id = str(body.get("current_id") or "")
                cur = store.get_run(cur_id)
                if not cur:
                    self._send_json(404, {"detail": "current_id run not found"})
                    return
                prev = store.get_run(str(body["prev_id"])) if body.get("prev_id") else None
                base = store.get_run(str(body["baseline_id"])) if body.get("baseline_id") else None
                frontier = store.list_frontier_runs()
                if body.get("format") == "retina_json":
                    self._send_json(200, export_retina_card_json(cur))
                    return
                self._send_json(200, export_wave_markdown(cur, prev_run=prev, baseline_run=base, frontier_runs=frontier))
                return

            if path == "/api/import":
                scan_dir = str(body.get("path") or "results")
                try:
                    imp = orch.import_existing_results(scan_dir)
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json(400, {"detail": str(exc)})
                    return
                self._send_json(200, {"imported_count": len(imp), "runs": imp})
                return

            parts = [unquote(p) for p in path.split("/") if p]
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "cancel":
                rec = orch.cancel_run(parts[2])
                if not rec:
                    self._send_json(404, {"detail": "Run not found"})
                    return
                self._send_json(200, {"run": rec, "locks": orch.locks.snapshot()})
                return

            self._send_json(404, {"detail": "Not found"})

        def do_PUT(self) -> None:  # noqa: N802
            if not self._check_csrf():
                return
            path = urlparse(self.path).path.rstrip("/") or "/"
            parts = [unquote(p) for p in path.split("/") if p]
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "rigs":
                try:
                    body = self._read_json_body(require_json_ct=True)
                    body["id"] = parts[2]
                    saved = registry.upsert_rig(body)
                except PermissionError as exc:
                    self.close_connection = True
                    self._send_json(415, {"detail": str(exc)})
                    return
                except ValueError as exc:
                    self.close_connection = True
                    self._send_json(400, {"detail": str(exc)})
                    return
                self._send_json(200, {"rig": saved})
                return
            self.close_connection = True
            self._send_json(404, {"detail": "Not found"})

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._check_csrf():
                return
            path = urlparse(self.path).path.rstrip("/") or "/"
            parts = [unquote(p) for p in path.split("/") if p]
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "rigs":
                try:
                    ok = registry.delete_rig(parts[2])
                except ValueError as exc:
                    self.close_connection = True
                    self._send_json(400, {"detail": str(exc)})
                    return
                if not ok:
                    self.close_connection = True
                    self._send_json(404, {"detail": "Rig not found"})
                    return
                self._send_json(200, {"deleted": parts[2]})
                return
            self.close_connection = True
            self._send_json(404, {"detail": "Not found"})

    return DashboardHandler


class _DashboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


class DashboardServerHandle:
    """In-process lifecycle handle for the stdlib OpenLLMs Dashboard HTTP server."""

    def __init__(
        self,
        *,
        rigs_path: str | Path | None = None,
        dotenv_path: str | Path | None = None,
        db_path: str | Path | None = None,
        runs_root: str | Path | None = None,
        stage_executor: Any = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.host = host
        self.port = port
        self._state = _DashboardState(
            rigs_path=rigs_path,
            dotenv_path=dotenv_path,
            db_path=db_path,
            runs_root=runs_root,
            stage_executor=stage_executor,
        )
        self.registry = self._state.registry
        self.store = self._state.store
        self.orchestrator = self._state.orchestrator
        self._server: _DashboardHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("Dashboard server has not been started")
        return f"http://{self.host}:{self._server.server_address[1]}"

    def start(self) -> str:
        self._server = _DashboardHTTPServer((self.host, self.port), _make_handler(self._state))
        # Reconcile/dispatch ONLY after socket bind succeeds so a duplicate instance cannot clobber live runs!
        self.orchestrator.start()
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        self._state.shutdown_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        # Drain/terminate active orchestrator workers BEFORE closing SQLite!
        self.orchestrator.shutdown()
        self.store.close()

    def __enter__(self) -> str:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenLLMs Visual Live Progress Dashboard Server (stdlib)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ap.add_argument("--rigs", default="", help="Optional custom rigs JSON path")
    ap.add_argument("--db", default="", help="Optional custom SQLite DB path")
    args = ap.parse_args()

    handle = DashboardServerHandle(
        rigs_path=args.rigs or None,
        db_path=args.db or None,
        host=args.host,
        port=args.port,
    )
    url = handle.start()
    print(f"OpenLLMs Dashboard listening on {url}", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        handle.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
