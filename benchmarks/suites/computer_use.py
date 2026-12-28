"""Zero-Docker Computer Use benchmarks: ScreenSpot-Pro (upstream public) & Browser CUA Gym (Playwright)."""
from __future__ import annotations

import base64
import json
import math
import random
import re
import threading
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from . import GAMBIT_CATALOG
from .runtime import (
    OpenAICompatClient,
    download_cached,
    extract_json_block,
    redact_secrets,
    row_telemetry,
    run_parallel,
    summarize_rows,
)
from .upstream_public import _build_vision_messages, _check_reply_status, _fit_vision_image

SCREENSPOT_PRO_BASE = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main"
SCREENSPOT_ANNOTATION_FILES: tuple[str, ...] = (
    "annotations/android_studio_macos.json",
    "annotations/autocad_windows.json",
    "annotations/blender_windows.json",
    "annotations/davinci_macos.json",
    "annotations/eviews_windows.json",
    "annotations/excel_macos.json",
    "annotations/fruitloops_windows.json",
    "annotations/illustrator_windows.json",
    "annotations/inventor_windows.json",
    "annotations/linux_common_linux.json",
    "annotations/macos_common_macos.json",
    "annotations/matlab_macos.json",
    "annotations/origin_windows.json",
    "annotations/photoshop_windows.json",
    "annotations/powerpoint_windows.json",
    "annotations/premiere_windows.json",
    "annotations/pycharm_macos.json",
    "annotations/quartus_windows.json",
    "annotations/solidworks_windows.json",
    "annotations/stata_windows.json",
    "annotations/unreal_engine_windows.json",
    "annotations/vivado_windows.json",
    "annotations/vmware_macos.json",
    "annotations/vscode_macos.json",
    "annotations/windows_common_windows.json",
    "annotations/word_macos.json",
)
_SCREENSPOT_GROUPS: tuple[str, ...] = ("Dev", "CAD", "Creative", "Scientific", "Office", "OS")
_LABELED_PT_RE = re.compile(
    r"(?:final\s+)?(?:point|click|coordinates?|answer)\s*[:=]\s*[\(\[]\s*"
    r"(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*[\)\]]",
    re.IGNORECASE,
)
_CUA_VP_W = 1280
_CUA_VP_H = 720
_CUA_MAX_TURNS = 14
_CUA_TASK_TIMEOUT_S = 180.0
_PW_CUA_SEM = threading.Semaphore(6)
_CHROME_ARGS = [
    "--disable-gpu-sandbox",
    "--ignore-gpu-blocklist",
    "--no-first-run",
    "--disable-dev-shm-usage",
]


def _emit(
    cb: Callable[[dict[str, Any]], None] | None,
    stage: str,
    done: int,
    total: int,
    passed: int,
    errors: int,
    leaks: int,
    *,
    wall_s: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> None:
    if cb is None:
        return
    ev: dict[str, Any] = {
        "stage": stage, "status": "running", "pillar": stage,
        "completed": done, "total": total,
        "score_pct": round(100.0 * passed / done, 2) if done else None,
        "errors": errors, "leaks": leaks,
        "wall_s": round(max(0.0, wall_s), 2),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "reasoning_tokens": int(reasoning_tokens),
    }
    if wall_s > 0 and completion_tokens > 0:
        ev["tps"] = round(completion_tokens / wall_s, 1)
    cb(ev)


def _safe_rel_image_path(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or "\\" in s or s.startswith("/") or "\x00" in s:
        return None
    parts = s.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return "/".join(parts)


def _is_valid_norm_coord(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    f = float(v)
    return math.isfinite(f) and 0.0 <= f <= 1000.0


def _parse_norm_point(text: str) -> tuple[float, float] | None:
    """Parse normalized [0..1000] click coordinate from JSON or labeled (x, y) fallback."""
    if not isinstance(text, str) or not text.strip():
        return None
    obj = extract_json_block(text)
    if isinstance(obj, dict):
        if "x" in obj and "y" in obj:
            if _is_valid_norm_coord(obj["x"]) and _is_valid_norm_coord(obj["y"]):
                return float(obj["x"]), float(obj["y"])
            return None
        for k in ("point", "coordinate", "coordinates"):
            val = obj.get(k)
            if isinstance(val, list) and len(val) == 2:
                if _is_valid_norm_coord(val[0]) and _is_valid_norm_coord(val[1]):
                    return float(val[0]), float(val[1])
                return None
    matches = _LABELED_PT_RE.findall(text)
    if matches:
        xs, ys = matches[-1]
        try:
            x, y = float(xs), float(ys)
        except ValueError:
            return None
        if math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
            return x, y
    return None


def _grade_screenspot_point(
    pt: tuple[float, float],
    bbox: list[float] | tuple[float, ...],
    img_size: list[float] | tuple[float, ...],
) -> tuple[bool, float]:
    """Scale-invariant bbox hit check returning (hit, normalized_center_distance)."""
    x, y = pt
    w, h = float(img_size[0]), float(img_size[1])
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    px = (x / 1000.0) * w
    py = (y / 1000.0) * h
    hit = (x1 <= px <= x2) and (y1 <= py <= y2)
    cx = (0.5 * (x1 + x2) / w) * 1000.0
    cy = (0.5 * (y1 + y2) / h) * 1000.0
    dist = round(math.hypot(x - cx, y - cy), 2)
    return hit, dist


def _validate_screenspot_row(row: Any) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    rid = str(row.get("id") or "").strip()
    rel = _safe_rel_image_path(row.get("img_filename"))
    instr = str(row.get("instruction") or "").strip()
    sz = row.get("img_size")
    bb = row.get("bbox")
    grp = str(row.get("group") or "").strip()
    if not rid or not rel or not instr or grp not in _SCREENSPOT_GROUPS:
        return None
    if not (isinstance(sz, list) and len(sz) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in sz)):
        return None
    if not (isinstance(bb, list) and len(bb) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bb)):
        return None
    w, h = float(sz[0]), float(sz[1])
    x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
    if not (0.0 <= x1 < x2 <= w and 0.0 <= y1 < y2 <= h):
        return None
    return {
        "id": rid,
        "img_filename": rel,
        "instruction": instr,
        "img_size": [w, h],
        "bbox": [x1, y1, x2, y2],
        "group": grp,
        "application": str(row.get("application") or "unknown").strip(),
        "ui_type": str(row.get("ui_type") or "unknown").strip(),
    }


def _stratify_screenspot(rows: list[dict[str, Any]], cap: int, seed: int = 20261223) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_grp_app_ui: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in rows:
        by_grp_app_ui[r["group"]][r["application"]][r["ui_type"]].append(r)

    group_ordered: dict[str, list[dict[str, Any]]] = {}
    for grp in _SCREENSPOT_GROUPS:
        apps = sorted(by_grp_app_ui.get(grp, {}).keys())
        app_queues: dict[str, list[dict[str, Any]]] = {}
        for app in apps:
            ui_map = by_grp_app_ui[grp][app]
            ui_keys = sorted(ui_map.keys())
            for uk in ui_keys:
                rng.shuffle(ui_map[uk])
            q: list[dict[str, Any]] = []
            idx = 0
            while any(ui_map[uk] for uk in ui_keys):
                uk = ui_keys[idx % len(ui_keys)]
                if ui_map[uk]:
                    q.append(ui_map[uk].pop())
                idx += 1
            app_queues[app] = q
        ordered: list[dict[str, Any]] = []
        idx = 0
        while any(app_queues[a] for a in apps):
            a = apps[idx % len(apps)]
            if app_queues[a]:
                ordered.append(app_queues[a].pop(0))
            idx += 1
        group_ordered[grp] = ordered

    per_grp = cap // len(_SCREENSPOT_GROUPS)
    picked: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for grp in _SCREENSPOT_GROUPS:
        for r in group_ordered[grp][:per_grp]:
            if r["id"] not in used_ids:
                picked.append(r)
                used_ids.add(r["id"])
    # Fill remainder evenly if cap is not divisible by 6
    idx = 0
    while len(picked) < cap:
        added = False
        for grp in _SCREENSPOT_GROUPS:
            for r in group_ordered[grp]:
                if r["id"] not in used_ids:
                    picked.append(r)
                    used_ids.add(r["id"])
                    added = True
                    break
            if len(picked) >= cap:
                break
        if not added:
            break
        idx += 1
    return picked[:cap]


def _encode_url_path(rel_path: str) -> str:
    return "/".join(urllib.parse.quote(seg, safe="") for seg in rel_path.split("/"))


def run_screenspot_pro(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    cache_dir: Path,
    concurrency: int = 1,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["screenspot_pro"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    ann_dir = cache_dir / "screenspot_pro" / "annotations"
    img_root = cache_dir / "screenspot_pro" / "images"

    pool: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rel_ann in SCREENSPOT_ANNOTATION_FILES:
        url = f"{SCREENSPOT_PRO_BASE}/{_encode_url_path(rel_ann)}"
        fname = Path(rel_ann).name
        local_ann = download_cached(url, ann_dir, filename=fname, timeout_s=60)
        raw_list = json.loads(local_ann.read_text(encoding="utf-8"))
        if not isinstance(raw_list, list):
            raise RuntimeError(f"ScreenSpot-Pro annotation {fname} is not a JSON list")
        for raw_r in raw_list:
            clean = _validate_screenspot_row(raw_r)
            if clean is None or clean["id"] in seen_ids:
                continue
            seen_ids.add(clean["id"])
            pool.append(clean)

    if len(pool) < cap:
        raise RuntimeError(f"ScreenSpot-Pro pool too small ({len(pool)} < {cap})")
    selected = _stratify_screenspot(pool, cap)
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(_idx: int, item: dict[str, Any]) -> dict[str, Any]:
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        try:
            rel_img = item["img_filename"]
            img_dest = img_root / Path(*rel_img.split("/"))
            img_url = f"{SCREENSPOT_PRO_BASE}/images/{_encode_url_path(rel_img)}"
            local_img = download_cached(img_url, img_dest.parent, filename=img_dest.name, timeout_s=90)
            img_bytes = local_img.read_bytes()
            prompt = (
                "You are a precision GUI grounding agent. Locate the exact UI element on the attached screenshot "
                "described by the instruction below and click its center.\n"
                "Respond with ONLY a single JSON object using normalized coordinates from 0 to 1000 "
                "(where x=0, y=0 is top-left and x=1000, y=1000 is bottom-right):\n"
                '{"x": <number 0..1000>, "y": <number 0..1000>}\n\n'
                f"Instruction: {item['instruction']}"
            )
            msgs = _build_vision_messages(prompt, [img_bytes])
            rep = client.chat(msgs, max_tokens=client.effective_max_tokens(1024))
            bad = _check_reply_status(rep)
            if bad is not None:
                st, rsn = bad
                return {
                    "id": item["id"], "group": item["group"], "application": item["application"],
                    "ui_type": item["ui_type"], "status": st, "reason": rsn,
                    "finish_reason": rep.get("finish_reason"),
                    **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
                }
            pt = _parse_norm_point(rep.get("content", ""))
            if pt is None:
                return {
                    "id": item["id"], "group": item["group"], "application": item["application"],
                    "ui_type": item["ui_type"], "status": "wrong", "reason": "unparseable_point",
                    "finish_reason": rep.get("finish_reason"),
                    **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
                }
            hit, dist = _grade_screenspot_point(pt, item["bbox"], item["img_size"])
            return {
                "id": item["id"], "group": item["group"], "application": item["application"],
                "ui_type": item["ui_type"], "status": "pass" if hit else "wrong",
                "pred_norm": [round(pt[0], 2), round(pt[1], 2)],
                "dist_center_norm": dist,
                "finish_reason": rep.get("finish_reason"),
                **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
            }
        except Exception as exc:
            return {
                "id": item["id"], "group": item["group"], "application": item["application"],
                "ui_type": item["ui_type"], "status": "error", "error": redact_secrets(str(exc))[:200],
                **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
            }

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(
            on_progress, "screenspot_pro", done, total, passed, errors, leaks,
            wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum,
        )

    rows = run_parallel(selected, _work, concurrency=concurrency, on_item_done=_done)

    def _sub_acc(key: str) -> dict[str, float | None]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[str(r.get(key) or "unknown")].append(r)
        out: dict[str, float | None] = {}
        for k, rs in sorted(buckets.items()):
            if any(x.get("status") == "error" for x in rs):
                out[k] = None
            else:
                out[k] = round(100.0 * sum(1 for x in rs if x.get("status") == "pass") / len(rs), 2)
        return out

    return summarize_rows(
        "screenspot_pro", rows, time.perf_counter() - t0, meta=meta, expected_n=len(selected),
        extra={"group_accuracy_pct": _sub_acc("group"), "ui_type_accuracy_pct": _sub_acc("ui_type")},
    )


# =============================================================================
# Browser CUA Gym (60 deterministic screenshot-driven Playwright GUI tasks)
# =============================================================================

_CUA_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Click at normalized viewport coordinates (x, y in 0..1000; 0,0=top-left, 1000,1000=bottom-right).",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Horizontal coordinate 0..1000"},
                    "y": {"type": "number", "description": "Vertical coordinate 0..1000"},
                    "button": {"type": "string", "enum": ["left", "right"]},
                    "double": {"type": "boolean"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drag",
            "description": "Press left mouse button at (x1, y1), drag smoothly to (x2, y2), and release (coordinates 0..1000).",
            "parameters": {
                "type": "object",
                "properties": {
                    "x1": {"type": "number"}, "y1": {"type": "number"},
                    "x2": {"type": "number"}, "y2": {"type": "number"},
                },
                "required": ["x1", "y1", "x2", "y2"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into the currently focused input field.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "clear_first": {"type": "boolean"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_key",
            "description": "Press a keyboard key (e.g. Enter, Tab, Escape, Backspace, Control+a).",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll vertically at normalized viewport point (x, y). Positive delta_y scrolls down.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "delta_y": {"type": "number"},
                },
                "required": ["x", "y", "delta_y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Declare that the requested GUI task is complete.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]

_CUA_BASE_CSS = """
*{box-sizing:border-box;font-family:Inter,Segoe UI,Arial,sans-serif}
body{margin:0;background:#0f172a;color:#e2e8f0;width:1280px;height:720px;overflow:hidden}
header{height:54px;background:#1e293b;border-bottom:1px solid #334155;display:flex;align-items:center;justify-content:space-between;padding:0 24px;font-weight:700;font-size:17px}
button{cursor:pointer;border:1px solid #475569;border-radius:8px;background:#334155;color:#f8fafc;padding:9px 16px;font-size:14px;font-weight:600}
button.primary{background:#2563eb;border-color:#3b82f6}
button.danger{background:#dc2626;border-color:#ef4444}
input,select{background:#0b1220;color:#f8fafc;border:1px solid #475569;border-radius:6px;padding:8px 10px;font-size:14px}
.card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:16px}
.modal-bg{position:fixed;inset:0;background:rgba(2,6,23,.72);display:none;align-items:center;justify-content:center;z-index:50}
.modal-bg.open{display:flex}
.modal{background:#1e293b;border:1px solid #64748b;border-radius:12px;padding:24px;width:440px;box-shadow:0 20px 60px rgba(0,0,0,.5)}
"""


def _esc_js(obj: Any) -> str:
    return json.dumps(obj).replace("</", "<\\/")


def _render_admin_app(cfg: dict[str, Any]) -> str:
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><style>{_CUA_BASE_CSS}
.wrap{{display:flex;height:666px}} .nav{{width:220px;background:#111827;border-right:1px solid #334155;padding:16px;display:flex;flex-direction:column;gap:10px}}
.nav button{{text-align:left;padding:12px 14px}} .nav button.active{{background:#1d4ed8;border-color:#3b82f6}}
.main{{flex:1;padding:24px 32px}} .row{{display:flex;align-items:center;justify-content:space-between;margin:14px 0}}
.hidden{{display:none}}
</style></head><body>
<header><span>Control Console</span><span style='color:#94a3b8;font-size:13px'>Workspace Settings</span></header>
<div class='wrap'><div class='nav'>
<button id='tab-general' class='active' onclick="showTab('general')">General</button>
<button id='tab-security' onclick="showTab('security')">Security</button>
<button id='tab-webhooks' onclick="showTab('webhooks')">Webhooks</button>
<button id='tab-billing' onclick="showTab('billing')">Billing</button>
</div><div class='main'>
<div id='pane-general' class='card'><h3>General Settings</h3><p style='color:#94a3b8'>Select the right navigation tab to modify advanced configuration.</p></div>
<div id='pane-security' class='card hidden'><h3>Security Policies</h3>
<div class='row'><label>Enable strict MFA</label><input id='sec-toggle' type='checkbox' style='width:22px;height:22px' onchange='sync()'></div>
<div id='sec-extra' class='hidden'>
<div class='row'><label>Session TTL (minutes)</label><input id='sec-num' type='text' value='60' style='width:140px'></div>
<div class='row'><label>Enforcement Mode</label><select id='sec-mode' style='width:180px'><option value='audit'>audit</option><option value='enforce'>enforce</option><option value='strict'>strict</option></select></div>
<div class='row'><label>Policy Label</label><input id='sec-label' type='text' value='' style='width:220px'></div>
</div>
<button id='sec-save' class='primary' onclick="openConfirm('security')">Save Changes</button></div>
<div id='pane-webhooks' class='card hidden'><h3>Webhook Delivery</h3>
<div class='row'><label>Enable retry policy</label><input id='wh-toggle' type='checkbox' style='width:22px;height:22px' onchange='sync()'></div>
<div id='wh-extra' class='hidden'>
<div class='row'><label>Max Retries</label><input id='wh-num' type='text' value='1' style='width:140px'></div>
<div class='row'><label>Backoff Mode</label><select id='wh-mode' style='width:180px'><option value='linear'>linear</option><option value='exponential'>exponential</option><option value='fixed'>fixed</option></select></div>
<div class='row'><label>Endpoint Tag</label><input id='wh-label' type='text' value='' style='width:220px'></div>
</div>
<button id='wh-save' class='primary' onclick="openConfirm('webhooks')">Save Changes</button></div>
<div id='pane-billing' class='card hidden'><h3>Billing Alerts</h3>
<div class='row'><label>Enable spend alerts</label><input id='bl-toggle' type='checkbox' style='width:22px;height:22px' onchange='sync()'></div>
<div id='bl-extra' class='hidden'>
<div class='row'><label>Alert Threshold ($)</label><input id='bl-num' type='text' value='100' style='width:140px'></div>
<div class='row'><label>Alert Scope</label><select id='bl-mode' style='width:180px'><option value='daily'>daily</option><option value='weekly'>weekly</option><option value='monthly'>monthly</option></select></div>
<div class='row'><label>Finance Email</label><input id='bl-label' type='text' value='' style='width:220px'></div>
</div>
<button id='bl-save' class='primary' onclick="openConfirm('billing')">Save Changes</button></div>
<div id='saved-badge' style='margin-top:16px;color:#34d399;font-weight:700'></div>
</div></div>
<div id='modal' class='modal-bg'><div class='modal'><h3>Confirm Configuration</h3><p style='color:#cbd5e1'>Apply these changes to the workspace?</p>
<div style='display:flex;gap:12px;justify-content:flex-end;margin-top:20px'><button onclick='closeConfirm()'>Cancel</button><button id='confirm-btn' class='primary' onclick='commitSave()'>Confirm Apply</button></div></div></div>
<script>
const ST={{tab:'general',pending:null,saved:null}};
const P={{security:'sec',webhooks:'wh',billing:'bl'}};
function showTab(t){{ST.tab=t;for(const k of ['general','security','webhooks','billing']){{document.getElementById('pane-'+k).classList.toggle('hidden',k!==t);document.getElementById('tab-'+k).classList.toggle('active',k===t);}}}}
function sync(){{for(const k of ['security','webhooks','billing']){{const p=P[k];const on=document.getElementById(p+'-toggle').checked;document.getElementById(p+'-extra').classList.toggle('hidden',!on);}}}}
function openConfirm(k){{ST.pending=k;document.getElementById('modal').classList.add('open');}}
function closeConfirm(){{ST.pending=null;document.getElementById('modal').classList.remove('open');}}
function commitSave(){{const k=ST.pending;if(!k)return;const p=P[k];ST.saved={{tab:k,enabled:document.getElementById(p+'-toggle').checked,num:document.getElementById(p+'-num').value.trim(),mode:document.getElementById(p+'-mode').value,label:document.getElementById(p+'-label').value.trim()}};document.getElementById('saved-badge').textContent='Saved '+k;closeConfirm();}}
window.__CUA_STATE__=()=>JSON.parse(JSON.stringify(ST));
</script></body></html>"""


def _render_table_app(cfg: dict[str, Any]) -> str:
    rows_json = _esc_js(cfg["rows"])
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><style>{_CUA_BASE_CSS}
.bar{{display:flex;gap:14px;align-items:center;padding:16px 24px;background:#111827;border-bottom:1px solid #334155}}
.scrollbox{{height:540px;overflow-y:auto;margin:16px 24px;border:1px solid #334155;border-radius:10px;background:#1e293b}}
table{{width:100%;border-collapse:collapse}} th,td{{padding:16px 18px;border-bottom:1px solid #334155;text-align:left;font-size:15px}}
th{{position:sticky;top:0;background:#0f172a;z-index:2}}
</style></head><body>
<header><span>Operations Queue</span><span id='status-msg' style='color:#34d399;font-size:14px'></span></header>
<div class='bar'><label>Status Filter:</label>
<select id='flt' onchange='render()'><option value='all'>all</option><option value='pending'>pending</option><option value='flagged'>flagged</option><option value='active'>active</option></select>
<button id='bulk-btn' class='primary' style='margin-left:auto' onclick='openBulk()'>{cfg["action_label"]}</button></div>
<div id='sc' class='scrollbox'><table><thead><tr><th style='width:60px'>Pick</th><th>ID</th><th>Account</th><th>Status</th><th>Amount</th></tr></thead><tbody id='tb'></tbody></table></div>
<div id='modal' class='modal-bg'><div class='modal'><h3>Confirm Bulk Action</h3>
<p style='color:#cbd5e1'>Type confirmation code <b>{cfg["code"]}</b> to proceed:</p>
<input id='code-in' type='text' style='width:100%;margin:10px 0 18px'>
<div style='display:flex;gap:10px;justify-content:flex-end'><button onclick='closeM()'>Cancel</button><button id='modal-ok' class='primary' onclick='confirmBulk()'>Confirm</button></div></div></div>
<script>
const ROWS={rows_json};
const ST={{filter:'all',checked:{{}},confirmed:false,code:'',action:null}};
function render(){{const f=document.getElementById('flt').value;ST.filter=f;const tb=document.getElementById('tb');tb.innerHTML='';for(const r of ROWS){{if(f!=='all'&&r.status!==f)continue;const tr=document.createElement('tr');const td0=document.createElement('td');const cb=document.createElement('input');cb.type='checkbox';cb.id='cb-'+r.id;cb.style.width='22px';cb.style.height='22px';cb.checked=!!ST.checked[r.id];cb.onchange=()=>{{ST.checked[r.id]=cb.checked;}};td0.appendChild(cb);tr.appendChild(td0);for(const v of [r.id,r.account,r.status,'$'+r.amount]){{const td=document.createElement('td');td.textContent=v;tr.appendChild(td);}}tb.appendChild(tr);}}}}
function openBulk(){{document.getElementById('modal').classList.add('open');document.getElementById('code-in').focus();}}
function closeM(){{document.getElementById('modal').classList.remove('open');}}
function confirmBulk(){{ST.code=document.getElementById('code-in').value.trim();ST.confirmed=true;ST.action={json.dumps(cfg["action_label"])};document.getElementById('status-msg').textContent='Confirmed '+ST.code;closeM();}}
window.__CUA_STATE__=()=>({{filter:ST.filter,selected:Object.keys(ST.checked).filter(k=>ST.checked[k]).sort(),confirmed:ST.confirmed,code:ST.code,action:ST.action}});
render();
</script></body></html>"""


def _render_kanban_app(cfg: dict[str, Any]) -> str:
    cards_json = _esc_js(cfg["cards"])
    cols = ["Backlog", "In Progress", "Review", "Done"]
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><style>{_CUA_BASE_CSS}
.board{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;padding:20px;height:666px}}
.col{{background:#111827;border:2px dashed #334155;border-radius:12px;padding:12px;display:flex;flex-direction:column;gap:12px}}
.col h4{{margin:0 0 6px;font-size:16px;color:#93c5fd;text-align:center}}
.kcard{{background:#1e293b;border:1px solid #64748b;border-radius:8px;padding:14px;cursor:grab;user-select:none;touch-action:none}}
.kcard b{{display:block;font-size:15px;margin-bottom:4px}} .kcard span{{font-size:12px;color:#94a3b8}}
.drawer{{position:fixed;right:0;top:54px;bottom:0;width:360px;background:#1e293b;border-left:2px solid #475569;padding:20px;display:none;z-index:40}}
.drawer.open{{display:block}}
</style></head><body>
<header><span>Sprint Kanban</span><span style='color:#94a3b8;font-size:13px'>Drag cards between columns; click card to edit</span></header>
<div class='board'>{"".join(f"<div class='col' data-col='{c}'><h4>{c}</h4><div class='drop' id='col-{c.replace(' ','_')}'></div></div>" for c in cols)}</div>
<div id='drawer' class='drawer'><h3 id='d-title'>Edit Card</h3>
<div style='margin:14px 0'><label>Priority</label><br><select id='d-prio' style='width:100%;margin-top:6px'><option>Low</option><option>Medium</option><option>High</option><option>Critical</option></select></div>
<div style='margin:14px 0'><label>Assignee</label><br><select id='d-who' style='width:100%;margin-top:6px'><option>Unassigned</option><option>Alice</option><option>Ben</option><option>Cara</option><option>Devon</option></select></div>
<div style='display:flex;gap:10px;margin-top:20px'><button onclick='closeD()'>Close</button><button id='d-save' class='primary' onclick='saveD()'>Save Card</button></div></div>
<script>
const CARDS={cards_json};
const ST={{cards:CARDS,editing:null}};
let dragId=null,startX=0,startY=0,moved=false;
function render(){{for(const c of ['Backlog','In_Progress','Review','Done']){{document.getElementById('col-'+c).innerHTML='';}}
for(const card of ST.cards){{const el=document.createElement('div');el.className='kcard';el.id='card-'+card.id;
el.innerHTML='<b>'+card.id+': '+card.title+'</b><span>'+card.priority+' · '+card.assignee+'</span>';
el.onpointerdown=(ev)=>{{dragId=card.id;startX=ev.clientX;startY=ev.clientY;moved=false;}};
document.getElementById('col-'+card.col.replace(' ','_')).appendChild(el);}}}}
window.addEventListener('pointermove',(ev)=>{{if(dragId&&Math.hypot(ev.clientX-startX,ev.clientY-startY)>10)moved=true;}});
window.addEventListener('pointerup',(ev)=>{{if(!dragId)return;const id=dragId;dragId=null;if(moved){{const els=document.elementsFromPoint(ev.clientX,ev.clientY);const colEl=els.find(x=>x.dataset&&x.dataset.col);if(colEl){{const c=ST.cards.find(x=>x.id===id);if(c)c.col=colEl.dataset.col;render();}}}}else{{openD(id);}}}});
function openD(id){{const c=ST.cards.find(x=>x.id===id);if(!c)return;ST.editing=id;document.getElementById('d-title').textContent=c.id+': '+c.title;document.getElementById('d-prio').value=c.priority;document.getElementById('d-who').value=c.assignee;document.getElementById('drawer').classList.add('open');}}
function closeD(){{ST.editing=null;document.getElementById('drawer').classList.remove('open');}}
function saveD(){{const c=ST.cards.find(x=>x.id===ST.editing);if(!c)return;c.priority=document.getElementById('d-prio').value;c.assignee=document.getElementById('d-who').value;closeD();render();}}
window.__CUA_STATE__=()=>JSON.parse(JSON.stringify(ST.cards));
render();
</script></body></html>"""


def _render_calendar_app(cfg: dict[str, Any]) -> str:
    blocked_json = _esc_js(cfg["blocked"])
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><style>{_CUA_BASE_CSS}
.wrap{{display:grid;grid-template-columns:1.2fr 0.8fr;gap:24px;padding:24px;height:666px}}
.calhead{{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}}
.grid{{display:grid;grid-template-columns:repeat(7,1fr);gap:8px}}
.day{{height:68px;background:#0f172a;border:1px solid #334155;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:16px;font-weight:600;cursor:pointer}}
.day.sel{{background:#1d4ed8;border-color:#60a5fa}} .day.busy{{border-color:#ef4444}}
.slot{{width:100%;margin:8px 0;text-align:left;padding:12px 14px}}
.slot.blocked{{background:#7f1d1d;border-color:#ef4444;color:#fecaca;cursor:not-allowed}}
.slot.sel{{background:#065f46;border-color:#34d399}}
</style></head><body>
<header><span>Scheduler</span><span id='msg' style='color:#34d399;font-size:14px'></span></header>
<div class='wrap'><div class='card'>
<div class='calhead'><button id='prev-m' onclick='shiftM(-1)'>&lt; Prev</button><h3 id='m-lbl' style='margin:0'></h3><button id='next-m' onclick='shiftM(1)'>Next &gt;</button></div>
<div class='grid' id='d-grid'></div></div>
<div class='card'><h3>Available Slots</h3><div id='s-list'></div>
<div style='margin-top:16px'><label>Event Title</label><input id='ev-title' type='text' style='width:100%;margin:8px 0 14px'>
<button id='book-btn' class='primary' style='width:100%' onclick='book()'>Book Slot</button></div></div></div>
<script>
const MONTHS=['2026-04','2026-05','2026-06','2026-07'];
const SLOTS=['09:00','10:30','13:00','15:00','16:30'];
const BLOCKED={blocked_json};
const ST={{mIdx:0,day:null,slot:null,booked:null}};
function render(){{const ym=MONTHS[ST.mIdx];document.getElementById('m-lbl').textContent=ym;const g=document.getElementById('d-grid');g.innerHTML='';
for(let d=1;d<=28;d++){{const ds=ym+'-'+String(d).padStart(2,'0');const el=document.createElement('div');el.className='day'+(ST.day===ds?' sel':'');el.id='day-'+ds;el.textContent=String(d);el.onclick=()=>{{ST.day=ds;ST.slot=null;render();}};g.appendChild(el);}}
const sl=document.getElementById('s-list');sl.innerHTML='';
for(const s of SLOTS){{const key=(ST.day||'')+' '+s;const blk=BLOCKED.includes(key);const b=document.createElement('button');b.id='slot-'+s.replace(':','');b.className='slot'+(blk?' blocked':(ST.slot===s?' sel':''));b.textContent=s+(blk?' (BLOCKED)':' (Open)');b.onclick=()=>{{if(!blk&&ST.day){{ST.slot=s;render();}}}};sl.appendChild(b);}}}}
function shiftM(dx){{ST.mIdx=Math.max(0,Math.min(MONTHS.length-1,ST.mIdx+dx));ST.day=null;ST.slot=null;render();}}
function book(){{if(!ST.day||!ST.slot)return;ST.booked={{date:ST.day,slot:ST.slot,title:document.getElementById('ev-title').value.trim()}};document.getElementById('msg').textContent='Booked '+ST.day+' '+ST.slot;}}
window.__CUA_STATE__=()=>JSON.parse(JSON.stringify(ST));
render();
</script></body></html>"""


def _render_invoice_app(cfg: dict[str, Any]) -> str:
    items_json = _esc_js(cfg["items"])
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><style>{_CUA_BASE_CSS}
.wrap{{padding:24px 40px}} table{{width:100%;border-collapse:collapse;margin-bottom:20px}}
th,td{{border:1px solid #334155;padding:12px 14px;text-align:left}} th{{background:#111827}}
.tot{{font-size:20px;font-weight:700;color:#38bdf8}}
</style></head><body>
<header><span>Invoice Grid Editor</span><span id='msg' style='color:#34d399'></span></header>
<div class='wrap'><div class='card'><table><thead><tr><th>SKU</th><th>Description</th><th>Qty</th><th>Unit Price ($)</th><th>Action</th></tr></thead><tbody id='tb'></tbody></table>
<div style='display:flex;align-items:center;gap:18px;margin-top:16px'>
<label style='display:flex;align-items:center;gap:8px;font-size:15px'><input id='tax-cb' type='checkbox' style='width:22px;height:22px' {'checked' if cfg['init_tax'] else ''} onchange='syncTax()'> Apply 10% Tax</label>
<span class='tot'>Total: $<span id='tot-val'>0.00</span></span>
<button id='recalc-btn' class='primary' style='margin-left:auto' onclick='approve()'>Recalculate &amp; Approve</button></div></div></div>
<script>
const ST={{items:{items_json},tax:{json.dumps(bool(cfg['init_tax']))},approved:false,total:0}};
function calc(){{let s=0;for(const it of ST.items)s+=Number(it.qty)*Number(it.price);if(ST.tax)s*=1.10;ST.total=Math.round(s*100)/100;document.getElementById('tot-val').textContent=ST.total.toFixed(2);}}
function render(){{const tb=document.getElementById('tb');tb.innerHTML='';ST.items.forEach((it,i)=>{{const tr=document.createElement('tr');
tr.innerHTML='<td>'+it.sku+'</td><td>'+it.desc+'</td>';
const tdq=document.createElement('td');const qi=document.createElement('input');qi.id='qty-'+it.sku;qi.value=String(it.qty);qi.style.width='90px';qi.oninput=()=>{{it.qty=Number(qi.value)||0;calc();}};tdq.appendChild(qi);
const tdp=document.createElement('td');const pi=document.createElement('input');pi.id='price-'+it.sku;pi.value=String(it.price);pi.style.width='110px';pi.oninput=()=>{{it.price=Number(pi.value)||0;calc();}};tdp.appendChild(pi);
const tda=document.createElement('td');const db=document.createElement('button');db.id='del-'+it.sku;db.className='danger';db.textContent='Delete';db.onclick=()=>{{ST.items.splice(i,1);render();}};tda.appendChild(db);
tr.appendChild(tdq);tr.appendChild(tdp);tr.appendChild(tda);tb.appendChild(tr);}});calc();}}
function syncTax(){{ST.tax=document.getElementById('tax-cb').checked;calc();}}
function approve(){{calc();ST.approved=true;document.getElementById('msg').textContent='Approved $'+ST.total.toFixed(2);}}
window.__CUA_STATE__=()=>JSON.parse(JSON.stringify(ST));
render();
</script></body></html>"""


def _render_filemgr_app(cfg: dict[str, Any]) -> str:
    files_json = _esc_js(cfg["files"])
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><style>{_CUA_BASE_CSS}
.wrap{{display:grid;grid-template-columns:240px 1fr;height:666px}}
.side{{background:#111827;border-right:1px solid #334155;padding:16px;display:flex;flex-direction:column;gap:10px}}
.side button.active{{background:#1d4ed8;border-color:#3b82f6}}
.main{{padding:24px}} .frow{{display:flex;align-items:center;gap:12px;background:#1e293b;border:1px solid #334155;border-radius:8px;padding:14px 16px;margin-bottom:10px}}
.overlay{{position:fixed;inset:0;background:rgba(15,23,42,.88);z-index:80;display:flex;align-items:center;justify-content:center}}
</style></head><body>
<header><span>Drive Manager</span><span id='msg' style='color:#34d399'></span></header>
<div class='wrap'><div class='side'>
<button id='dir-Inbox' class='active' onclick="openDir('Inbox')">Inbox</button>
<button id='dir-Projects' onclick="openDir('Projects')">Projects</button>
<button id='dir-Archive' onclick="openDir('Archive')">Archive</button>
</div><div class='main'><h3 id='cur-dir'>Inbox</h3><div id='flist'></div></div></div>
<div id='overlay' class='overlay'><div class='card' style='width:480px;text-align:center'><h3>Workspace Notice</h3><p style='color:#cbd5e1'>Please acknowledge updated retention rules before accessing files.</p><button id='dismiss-ov' class='primary' onclick='dismissOv()'>Dismiss Notice</button></div></div>
<div id='rmodal' class='modal-bg'><div class='modal'><h3>Rename File</h3><input id='ren-in' type='text' style='width:100%;margin:10px 0 18px'>
<div style='display:flex;gap:10px;justify-content:flex-end'><button onclick='closeR()'>Cancel</button><button id='ren-ok' class='primary' onclick='saveR()'>Save Name</button></div></div></div>
<div id='mmodal' class='modal-bg'><div class='modal'><h3>Move File</h3><select id='mov-sel' style='width:100%;margin:10px 0 18px'><option>Inbox</option><option>Projects</option><option>Archive</option></select>
<div style='display:flex;gap:10px;justify-content:flex-end'><button onclick='closeM()'>Cancel</button><button id='mov-ok' class='primary' onclick='saveM()'>Move Here</button></div></div></div>
<script>
const ST={{overlay:true,dir:'Inbox',files:{files_json},target:null}};
function dismissOv(){{ST.overlay=false;document.getElementById('overlay').style.display='none';}}
function openDir(d){{ST.dir=d;document.getElementById('cur-dir').textContent=d;for(const k of ['Inbox','Projects','Archive'])document.getElementById('dir-'+k).classList.toggle('active',k===d);render();}}
function render(){{const fl=document.getElementById('flist');fl.innerHTML='';for(const f of ST.files){{if(f.dir!==ST.dir)continue;const row=document.createElement('div');row.className='frow';
row.innerHTML='<b style="flex:1">'+f.name+'</b>';
const rb=document.createElement('button');rb.id='ren-'+f.id;rb.textContent='Rename';rb.onclick=()=>{{ST.target=f.id;document.getElementById('ren-in').value=f.name;document.getElementById('rmodal').classList.add('open');}};
const mb=document.createElement('button');mb.id='mov-'+f.id;mb.className='primary';mb.textContent='Move';mb.onclick=()=>{{ST.target=f.id;document.getElementById('mov-sel').value=f.dir;document.getElementById('mmodal').classList.add('open');}};
row.appendChild(rb);row.appendChild(mb);fl.appendChild(row);}}}}
function closeR(){{document.getElementById('rmodal').classList.remove('open');}}
function saveR(){{const f=ST.files.find(x=>x.id===ST.target);if(f)f.name=document.getElementById('ren-in').value.trim();closeR();render();}}
function closeM(){{document.getElementById('mmodal').classList.remove('open');}}
function saveM(){{const f=ST.files.find(x=>x.id===ST.target);if(f)f.dir=document.getElementById('mov-sel').value;closeM();render();}}
window.__CUA_STATE__=()=>JSON.parse(JSON.stringify(ST));
render();
</script></body></html>"""


def _build_browser_cua_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    # Family 0: Admin settings tabs + conditional form + confirm modal (10)
    adm_specs = [
        ("security", "enforce", "30", "soc2-prod"), ("webhooks", "exponential", "5", "billing-hook"),
        ("billing", "monthly", "750", "fin@acme.test"), ("security", "strict", "15", "pci-core"),
        ("webhooks", "fixed", "3", "alerts-v2"), ("billing", "weekly", "200", "ops@acme.test"),
        ("security", "enforce", "45", "zero-trust"), ("webhooks", "exponential", "8", "crm-sync"),
        ("billing", "daily", "50", "alerts@acme.test"), ("security", "strict", "20", "iso-27001"),
    ]
    for i, (tab, mode, num, label) in enumerate(adm_specs):
        def _mk_adm_v(tb: str, md: str, nm: str, lb: str) -> Callable[[dict[str, Any]], bool]:
            def _v(st: dict[str, Any]) -> bool:
                sv = st.get("saved")
                return isinstance(sv, dict) and sv.get("tab") == tb and sv.get("enabled") is True and sv.get("mode") == md and str(sv.get("num")) == nm and sv.get("label") == lb
            return _v
        tasks.append({
            "id": f"cua_admin_{i + 1:02d}",
            "family": "admin_settings",
            "prompt": (
                f"Open the '{tab.title()}' tab, turn ON its enable checkbox to reveal hidden options, "
                f"set the numeric field to '{num}', select '{mode}', set the text field to '{label}', "
                "click 'Save Changes', and confirm inside the modal dialog."
            ),
            "html": _render_admin_app({}),
            "verify": _mk_adm_v(tab, mode, num, label),
        })

    # Family 1: Scrollable table + filter + bulk select offscreen rows + CONFIRM-XXXX modal (10)
    for i in range(10):
        want_status = "flagged" if i % 2 == 0 else "pending"
        code = f"CONFIRM-{4100 + i * 37}"
        action = "Escalate Selected" if i % 2 == 0 else "Archive Selected"
        rows = []
        for r in range(16):
            st_val = "active" if r in (1, 4, 7) else (want_status if r in (11, 13, 14) else ("pending" if want_status == "flagged" else "flagged"))
            rows.append({"id": f"R-{100 + r}", "account": f"Acct-{r + 1}", "status": st_val, "amount": 100 + r * 25})
        target_ids = sorted(["R-111", "R-114"])
        def _mk_tbl_v(ws: str, tids: list[str], cd: str, act: str) -> Callable[[dict[str, Any]], bool]:
            def _v(st: dict[str, Any]) -> bool:
                return st.get("filter") == ws and st.get("selected") == tids and st.get("confirmed") is True and st.get("code") == cd and st.get("action") == act
            return _v
        tasks.append({
            "id": f"cua_table_{i + 1:02d}",
            "family": "scrollable_table",
            "prompt": (
                f"Filter Status Filter to '{want_status}', scroll down the table if needed, check ONLY rows "
                f"{target_ids[0]} and {target_ids[1]} (leave all other rows unchecked), click '{action}', "
                f"type '{code}' in the confirmation modal, and click Confirm."
            ),
            "html": _render_table_app({"rows": rows, "code": code, "action_label": action}),
            "verify": _mk_tbl_v(want_status, target_ids, code, action),
        })

    # Family 2: Kanban drag-and-drop + card detail drawer (10)
    k_cols = ["In Progress", "Review", "Done"]
    k_prios = ["High", "Critical", "Medium"]
    k_whos = ["Alice", "Ben", "Cara", "Devon"]
    for i in range(10):
        t_col = k_cols[i % len(k_cols)]
        t_prio = k_prios[i % len(k_prios)]
        t_who = k_whos[i % len(k_whos)]
        cards = [
            {"id": "K1", "title": "Auth bug", "col": "Backlog", "priority": "Low", "assignee": "Unassigned"},
            {"id": "K2", "title": "DB index", "col": "Backlog", "priority": "Low", "assignee": "Unassigned"},
            {"id": "K3", "title": "UI polish", "col": "In Progress", "priority": "Medium", "assignee": "Alice"},
        ]
        tid = "K1" if i % 2 == 0 else "K2"
        def _mk_kb_v(cid: str, col: str, pr: str, who: str) -> Callable[[dict[str, Any]], bool]:
            def _v(st: Any) -> bool:
                if not isinstance(st, list):
                    return False
                c = next((x for x in st if x.get("id") == cid), None)
                return isinstance(c, dict) and c.get("col") == col and c.get("priority") == pr and c.get("assignee") == who
            return _v
        tasks.append({
            "id": f"cua_kanban_{i + 1:02d}",
            "family": "kanban_dnd",
            "prompt": (
                f"Drag card '{tid}' from Backlog into the '{t_col}' column. "
                f"Then click '{tid}' to open its detail drawer, set Priority to '{t_prio}', Assignee to '{t_who}', and click 'Save Card'."
            ),
            "html": _render_kanban_app({"cards": cards}),
            "verify": _mk_kb_v(tid, t_col, t_prio, t_who),
        })

    # Family 3: Visual calendar month navigation & blocked-slot avoidance (10)
    cal_months = ["2026-05", "2026-06", "2026-07"]
    cal_slots = ["10:30", "13:00", "15:00", "16:30"]
    for i in range(10):
        ym = cal_months[i % len(cal_months)]
        day = f"{ym}-{10 + i:02d}"
        blocked_first = cal_slots[i % len(cal_slots)]
        target_slot = cal_slots[(i + 1) % len(cal_slots)]
        title = f"Design Review {i + 1}"
        def _mk_cal_v(dy: str, sl: str, tl: str) -> Callable[[dict[str, Any]], bool]:
            def _v(st: dict[str, Any]) -> bool:
                bk = st.get("booked")
                return isinstance(bk, dict) and bk.get("date") == dy and bk.get("slot") == sl and bk.get("title") == tl
            return _v
        tasks.append({
            "id": f"cua_calendar_{i + 1:02d}",
            "family": "visual_calendar",
            "prompt": (
                f"Navigate to month '{ym}', select day {int(day.split('-')[2])}, choose open slot '{target_slot}' "
                f"(do NOT pick blocked slots), enter Event Title '{title}', and click 'Book Slot'."
            ),
            "html": _render_calendar_app({"blocked": [f"{day} 09:00", f"{day} {blocked_first}"]}),
            "verify": _mk_cal_v(day, target_slot, title),
        })

    # Family 4: Invoice spreadsheet grid editor (edit, tax toggle, delete row, recalc) (10)
    for i in range(10):
        new_qty = 2 + (i % 4)
        new_price = 40 + i * 5
        want_tax = (i % 2 == 0)
        items = [
            {"sku": "A1", "desc": "Compute Node", "qty": 1, "price": 100},
            {"sku": "B2", "desc": "Duplicate Fee", "qty": 1, "price": 99},
            {"sku": "C3", "desc": "Support Plan", "qty": 1, "price": 25},
        ]
        subtotal = new_qty * new_price + 25
        exp_total = round(subtotal * (1.10 if want_tax else 1.0), 2)
        def _mk_inv_v(exp_tot: float, tx: bool) -> Callable[[dict[str, Any]], bool]:
            def _v(st: dict[str, Any]) -> bool:
                skus = [x.get("sku") for x in (st.get("items") or [])]
                return st.get("approved") is True and "B2" not in skus and st.get("tax") is tx and abs(float(st.get("total") or 0) - exp_tot) < 0.02
            return _v
        tasks.append({
            "id": f"cua_invoice_{i + 1:02d}",
            "family": "invoice_grid",
            "prompt": (
                f"Edit row A1 so Qty='{new_qty}' and Unit Price='{new_price}'. Delete the invalid row B2 ('Duplicate Fee'). "
                f"Ensure 'Apply 10% Tax' is {'CHECKED' if want_tax else 'UNCHECKED'}. Then click 'Recalculate & Approve'."
            ),
            "html": _render_invoice_app({"items": items, "init_tax": not want_tax}),
            "verify": _mk_inv_v(exp_total, want_tax),
        })

    # Family 5: Occluded file manager (dismiss overlay, navigate, rename, move, keep sibling safe) (10)
    dests = ["Archive", "Projects"]
    for i in range(10):
        dest = dests[i % 2]
        new_name = f"q{i + 1}_final.pdf"
        files = [
            {"id": "f1", "name": "draft.pdf", "dir": "Projects"},
            {"id": "f2", "name": "keep_me.pdf", "dir": "Projects"},
        ]
        def _mk_fm_v(nm: str, dst: str) -> Callable[[dict[str, Any]], bool]:
            def _v(st: dict[str, Any]) -> bool:
                fl = st.get("files") or []
                f1 = next((x for x in fl if x.get("id") == "f1"), None)
                f2 = next((x for x in fl if x.get("id") == "f2"), None)
                return (
                    st.get("overlay") is False
                    and isinstance(f1, dict) and f1.get("name") == nm and f1.get("dir") == dst
                    and isinstance(f2, dict) and f2.get("name") == "keep_me.pdf" and f2.get("dir") == "Projects"
                )
            return _v
        tasks.append({
            "id": f"cua_filemgr_{i + 1:02d}",
            "family": "occluded_filemgr",
            "prompt": (
                f"Dismiss the Workspace Notice overlay first. Open the 'Projects' folder, rename 'draft.pdf' to '{new_name}', "
                f"and move it to '{dest}'. Leave 'keep_me.pdf' untouched in 'Projects'."
            ),
            "html": _render_filemgr_app({"files": files}),
            "verify": _mk_fm_v(new_name, dest),
        })

    return tasks


BROWSER_CUA_TASKS: list[dict[str, Any]] = _build_browser_cua_tasks()


def _prune_old_screenshots(messages: list[dict[str, Any]], keep_last: int = 2) -> list[dict[str, Any]]:
    img_idxs = [
        i for i, m in enumerate(messages)
        if m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
    ]
    drop = set(img_idxs[:-keep_last]) if len(img_idxs) > keep_last else set()
    if not drop:
        return messages
    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if i in drop:
            txts = [str(p.get("text") or "") for p in m["content"] if isinstance(p, dict) and p.get("type") == "text"]
            out.append({"role": "user", "content": ("\n".join(t for t in txts if t) + "\n[earlier screenshot omitted]").strip()})
        else:
            out.append(m)
    return out


def _screenshot_part(png_bytes: bytes) -> dict[str, Any]:
    raw, mime = _fit_vision_image(png_bytes, "image/png")
    b64 = base64.b64encode(raw).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


_KEY_ALIASES: dict[str, str] = {
    "return": "Enter",
    "enter": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "space": " ",
    "spacebar": " ",
    "up": "ArrowUp",
    "arrow_up": "ArrowUp",
    "down": "ArrowDown",
    "arrow_down": "ArrowDown",
    "left": "ArrowLeft",
    "arrow_left": "ArrowLeft",
    "right": "ArrowRight",
    "arrow_right": "ArrowRight",
    "del": "Delete",
    "bs": "Backspace",
    "backspace": "Backspace",
    "tab": "Tab",
    "pageup": "PageUp",
    "page_up": "PageUp",
    "pgup": "PageUp",
    "pagedown": "PageDown",
    "page_down": "PageDown",
    "pgdn": "PageDown",
    "home": "Home",
    "end": "End",
    "ctrl": "Control",
    "cmd": "Meta",
    "command": "Meta",
    "opt": "Alt",
    "option": "Alt",
}


def _normalize_key_chord(raw_key: str) -> str:
    parts = [p.strip() for p in raw_key.split("+")]
    if not parts or any(not p for p in parts):
        return raw_key
    mapped = [_KEY_ALIASES.get(p.lower(), p) for p in parts]
    return "+".join(mapped)


def _exec_gui_action(page: Any, name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Execute one normalized [0..1000] GUI tool call against Playwright page. Returns (json_result, finished)."""
    def _px_x(v: Any) -> float | None:
        return (float(v) / 1000.0) * _CUA_VP_W if _is_valid_norm_coord(v) else None

    def _px_y(v: Any) -> float | None:
        return (float(v) / 1000.0) * _CUA_VP_H if _is_valid_norm_coord(v) else None

    if name == "click":
        x, y = _px_x(args.get("x")), _px_y(args.get("y"))
        if x is None or y is None:
            return json.dumps({"error": "x and y must be finite numbers in [0, 1000]"}), False
        btn = args.get("button") if args.get("button") in ("left", "right") else "left"
        if args.get("double") is True:
            page.mouse.dblclick(x, y, button=btn)
        else:
            page.mouse.click(x, y, button=btn)
        page.wait_for_timeout(180)
        return json.dumps({"ok": True, "action": "click", "x": args["x"], "y": args["y"]}), False

    if name == "drag":
        x1, y1 = _px_x(args.get("x1")), _px_y(args.get("y1"))
        x2, y2 = _px_x(args.get("x2")), _px_y(args.get("y2"))
        if None in (x1, y1, x2, y2):
            return json.dumps({"error": "x1,y1,x2,y2 must be finite numbers in [0, 1000]"}), False
        page.mouse.move(x1, y1)
        page.mouse.down()
        page.mouse.move(x2, y2, steps=12)
        page.mouse.up()
        page.wait_for_timeout(200)
        return json.dumps({"ok": True, "action": "drag"}), False

    if name == "type_text":
        txt = args.get("text")
        if not isinstance(txt, str):
            return json.dumps({"error": "text must be a string"}), False
        if args.get("clear_first") is True:
            page.keyboard.press("Control+a")
            page.keyboard.press("Backspace")
        page.keyboard.type(txt, delay=10)
        page.wait_for_timeout(120)
        return json.dumps({"ok": True, "action": "type_text", "len": len(txt)}), False

    if name == "press_key":
        k = args.get("key")
        if not isinstance(k, str) or not k.strip():
            return json.dumps({"error": "key must be a non-empty string"}), False
        norm_k = _normalize_key_chord(k.strip())
        try:
            page.keyboard.press(norm_k)
        except Exception as exc:
            return json.dumps({"error": f"press_key failed for {k.strip()!r}: {str(exc)[:160]}"}), False
        page.wait_for_timeout(120)
        return json.dumps({"ok": True, "action": "press_key", "key": norm_k}), False

    if name == "scroll":
        x, y = _px_x(args.get("x")), _px_y(args.get("y"))
        dy = args.get("delta_y")
        if x is None or y is None or isinstance(dy, bool) or not isinstance(dy, (int, float)) or not math.isfinite(dy):
            return json.dumps({"error": "scroll requires x,y in [0,1000] and finite delta_y"}), False
        page.mouse.move(x, y)
        page.mouse.wheel(0, max(-3000.0, min(3000.0, float(dy))))
        page.wait_for_timeout(220)
        return json.dumps({"ok": True, "action": "scroll", "delta_y": float(dy)}), False

    if name == "finish":
        return json.dumps({"ok": True, "finished": True}), True

    return json.dumps({"error": f"Unknown tool {name!r}"}), False


def _run_cua_episode(
    client: OpenAICompatClient,
    task: dict[str, Any],
    *,
    visuals_dir: Path | None = None,
) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    in_tok = out_tok = reas_tok = cached_tok = leaks = turns = 0
    saw_in = saw_out = saw_reas = saw_cached = False
    final_shot: bytes | None = None
    last_fin = ""
    status = "wrong"
    reason = ""

    with _PW_CUA_SEM, sync_playwright() as pw:
        t0 = time.perf_counter()
        deadline = t0 + _CUA_TASK_TIMEOUT_S
        browser = pw.chromium.launch(headless=True, args=_CHROME_ARGS)
        try:
            ctx = browser.new_context(viewport={"width": _CUA_VP_W, "height": _CUA_VP_H})
            page = ctx.new_page()
            page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(("data:", "about:", "blob:")) else route.abort())
            page.set_content(task["html"], wait_until="domcontentloaded", timeout=10_000)
            page.wait_for_timeout(150)

            sys_prompt = (
                "You are a Computer Use GUI agent controlling a 1280x720 browser window using ONLY screenshots and tool calls. "
                "All coordinates (x, y) are normalized from 0 to 1000 (0,0 = top-left, 1000,1000 = bottom-right). "
                "Inspect each screenshot carefully before acting. When done, call `finish`."
            )
            shot = page.screenshot(type="png")
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": [{"type": "text", "text": f"Task: {task['prompt']}"}, _screenshot_part(shot)]},
            ]
            finished = False
            used_ids: set[str] = set()
            next_gen_id = 1
            for _t in range(_CUA_MAX_TURNS):
                if time.perf_counter() >= deadline:
                    reason = "task_timeout"
                    break
                turns += 1
                has_signed_thinking = (
                    client.provider == "anthropic"
                    or any(m.get("role") == "assistant" and m.get("reasoning_details") for m in messages)
                )
                send_msgs = messages if has_signed_thinking else _prune_old_screenshots(messages, keep_last=2)
                rep = client.chat(
                    send_msgs,
                    tools=_CUA_TOOLS,
                    tool_choice="auto",
                    max_tokens=client.effective_max_tokens(1536),
                )
                last_fin = str(rep.get("finish_reason") or "")
                leaks += int(rep.get("leaks") or 0)
                if isinstance(rep.get("prompt_tokens"), int):
                    in_tok += rep["prompt_tokens"]; saw_in = True
                if isinstance(rep.get("completion_tokens"), int):
                    out_tok += rep["completion_tokens"]; saw_out = True
                if isinstance(rep.get("reasoning_tokens"), int):
                    reas_tok += rep["reasoning_tokens"]; saw_reas = True
                if isinstance(rep.get("cached_tokens"), int):
                    cached_tok += rep["cached_tokens"]; saw_cached = True

                if last_fin == "content_filter":
                    status, reason = "refused", "content_filter"
                    break
                if last_fin in ("length", "max_tokens"):
                    status, reason = "cut", "truncated_length"
                    break

                tcs = rep.get("tool_calls") or []
                norm_tcs: list[dict[str, Any]] = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tc_copy = dict(tc)
                    tid = str(tc_copy.get("id") or "").strip()
                    if not tid or tid in used_ids:
                        while f"call_{next_gen_id}" in used_ids:
                            next_gen_id += 1
                        tid = f"call_{next_gen_id}"
                        next_gen_id += 1
                    used_ids.add(tid)
                    tc_copy["id"] = tid
                    raw_fn = tc_copy.get("function")
                    fn = dict(raw_fn) if isinstance(raw_fn, dict) else {}
                    if isinstance(fn.get("arguments"), dict):
                        fn["arguments"] = json.dumps(fn["arguments"])
                    elif fn.get("arguments") is None or fn.get("arguments") == "":
                        fn["arguments"] = "{}"
                    tc_copy["function"] = fn
                    norm_tcs.append(tc_copy)

                asst_msg: dict[str, Any] = {"role": "assistant", "content": rep.get("content") or None}
                if norm_tcs:
                    asst_msg["tool_calls"] = norm_tcs
                if rep.get("reasoning_details"):
                    asst_msg["reasoning_details"] = rep["reasoning_details"]
                if rep.get("reasoning_content") and (client.send_template_kwargs or client.provider == "openai-compat"):
                    asst_msg["reasoning_content"] = rep["reasoning_content"]
                messages.append(asst_msg)

                if not norm_tcs:
                    reason = "stopped_without_finish"
                    break

                tool_outs: list[dict[str, Any]] = []
                for tc in norm_tcs:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    try:
                        targs = json.loads(fn.get("arguments") or "{}")
                        if not isinstance(targs, dict):
                            targs = {}
                    except ValueError:
                        targs = {}
                    res_s, is_fin = _exec_gui_action(page, tname, targs)
                    tool_outs.append({"role": "tool", "tool_call_id": str(tc["id"]), "content": res_s})
                    if is_fin:
                        finished = True
                        break
                messages.extend(tool_outs)
                if finished:
                    break
                shot = page.screenshot(type="png")
                messages.append({"role": "user", "content": [{"type": "text", "text": "Updated screenshot after your action(s):"}, _screenshot_part(shot)]})

            final_shot = page.screenshot(type="png")
            state = page.evaluate("() => window.__CUA_STATE__()")
            if status not in ("refused", "cut"):
                ok = bool(task["verify"](state))
                if not finished and not ok and not reason:
                    reason = "turn_limit"
                status = "pass" if ok else "wrong"
        finally:
            browser.close()

    row: dict[str, Any] = {
        "id": task["id"],
        "family": task["family"],
        "status": status,
        "turns": turns,
        "finish_reason": last_fin,
        "seconds": round(time.perf_counter() - t0, 3),
        "leaks": leaks,
    }
    if reason and status != "pass":
        row["reason"] = reason
    if saw_in:
        row["prompt_tokens"] = in_tok
    if saw_out:
        row["completion_tokens"] = out_tok
    if saw_reas:
        row["reasoning_tokens"] = reas_tok
    if saw_cached:
        row["cached_tokens"] = cached_tok
    if visuals_dir is not None and final_shot is not None:
        out_dir = visuals_dir if visuals_dir.name == "browser_cua_re" else (visuals_dir / "browser_cua_re")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_png = out_dir / f"{task['id']}_final.png"
        out_png.write_bytes(final_shot)
        row["preview_artifact"] = f"browser_cua_re/{task['id']}_final.png"
    return row


def _select_balanced_cua_tasks(fast: bool) -> list[dict[str, Any]]:
    if not fast:
        return list(BROWSER_CUA_TASKS)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in BROWSER_CUA_TASKS:
        by_fam[t["family"]].append(t)
    out: list[dict[str, Any]] = []
    for fam in sorted(by_fam.keys()):
        out.extend(by_fam[fam][:4])
    return out


def run_browser_cua_re(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    concurrency: int = 1,
    visuals_dir: Path | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["browser_cua_re"]
    selected = _select_balanced_cua_tasks(fast)
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(_idx: int, task: dict[str, Any]) -> dict[str, Any]:
        try:
            return _run_cua_episode(client, task, visuals_dir=visuals_dir)
        except Exception as exc:
            return {
                "id": task["id"], "family": task["family"], "status": "error",
                "error": redact_secrets(str(exc))[:200], "seconds": 0.0, "leaks": 0,
            }

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(
            on_progress, "browser_cua_re", done, total, passed, errors, leaks,
            wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum,
        )

    rows = run_parallel(selected, _work, concurrency=min(max(1, concurrency), 6), on_item_done=_done)
    return summarize_rows("browser_cua_re", rows, time.perf_counter() - t0, meta=meta, expected_n=len(selected))


# =============================================================================
# Offline Positive-Oracle + Real Playwright Chromium Negative-Control Checks
# =============================================================================

def self_check_screenspot_pro() -> tuple[bool, bool]:
    p1 = _parse_norm_point('{"x": 500, "y": 250}')
    p2 = _parse_norm_point('{"point": [100, 900]}')
    p3 = _parse_norm_point("Thinking...\nFinal click: (750, 125)")
    hit_4k, _ = _grade_screenspot_point((500.0, 250.0), [1800, 500, 2000, 600], [3840, 2160])
    hit_1080, _ = _grade_screenspot_point((500.0, 250.0), [900, 250, 1000, 300], [1920, 1080])
    pos = (p1 == (500.0, 250.0) and p2 == (100.0, 900.0) and p3 == (750.0, 125.0) and hit_4k and hit_1080)

    miss_4k, _ = _grade_screenspot_point((100.0, 100.0), [1800, 500, 2000, 600], [3840, 2160])
    neg = (
        _parse_norm_point('{"x": 1200, "y": 100}') is None
        and _parse_norm_point('{"x": -5, "y": 50}') is None
        and _parse_norm_point('{"x": true, "y": 50}') is None
        and _parse_norm_point('{"x": NaN, "y": 50}') is None
        and _validate_screenspot_row({"id": "x", "img_filename": "../evil.png", "instruction": "hi", "group": "Dev", "img_size": [100, 100], "bbox": [1, 1, 10, 10]}) is None
        and not miss_4k
    )
    return pos, neg


def _center_norm(page: Any, sel: str) -> tuple[float, float]:
    box = page.locator(sel).bounding_box()
    assert box is not None, f"Missing locator {sel}"
    return ((box["x"] + box["width"] / 2.0) / _CUA_VP_W) * 1000.0, ((box["y"] + box["height"] / 2.0) / _CUA_VP_H) * 1000.0


def _self_check_one_cua_family(page: Any, task: dict[str, Any]) -> tuple[bool, bool]:
    page.set_content(task["html"], wait_until="domcontentloaded", timeout=10_000)
    page.wait_for_timeout(120)
    neg_ok = not bool(task["verify"](page.evaluate("() => window.__CUA_STATE__()")))
    fam = task["family"]

    def _clk(sel: str) -> None:
        x, y = _center_norm(page, sel)
        _exec_gui_action(page, "click", {"x": x, "y": y})

    if fam == "admin_settings":
        _clk("#tab-security")
        _clk("#sec-toggle")
        _clk("#sec-num"); _exec_gui_action(page, "type_text", {"text": "30", "clear_first": True})
        page.select_option("#sec-mode", "enforce")
        _clk("#sec-label"); _exec_gui_action(page, "type_text", {"text": "soc2-prod", "clear_first": True})
        _clk("#sec-save")
        neg_ok = neg_ok and not bool(task["verify"](page.evaluate("() => window.__CUA_STATE__()")))
        _clk("#confirm-btn")
    elif fam == "scrollable_table":
        page.select_option("#flt", "flagged")
        sx, sy = _center_norm(page, "#sc")
        _exec_gui_action(page, "scroll", {"x": sx, "y": sy, "delta_y": 800})
        _clk("#cb-R-111")
        _clk("#cb-R-114")
        _clk("#bulk-btn")
        _clk("#code-in"); _exec_gui_action(page, "type_text", {"text": "CONFIRM-4100", "clear_first": True})
        neg_ok = neg_ok and not bool(task["verify"](page.evaluate("() => window.__CUA_STATE__()")))
        _clk("#modal-ok")
    elif fam == "kanban_dnd":
        x1, y1 = _center_norm(page, "#card-K1")
        x2, y2 = _center_norm(page, "[data-col='In Progress']")
        _exec_gui_action(page, "drag", {"x1": x1, "y1": y1, "x2": x2, "y2": y2})
        _clk("#card-K1")
        page.select_option("#d-prio", "High")
        page.select_option("#d-who", "Alice")
        _clk("#d-save")
    elif fam == "visual_calendar":
        _clk("#next-m")
        _clk("#day-2026-05-10")
        _clk("#slot-1300")
        _clk("#ev-title"); _exec_gui_action(page, "type_text", {"text": "Design Review 1", "clear_first": True})
        _clk("#book-btn")
    elif fam == "invoice_grid":
        _clk("#qty-A1"); _exec_gui_action(page, "type_text", {"text": "2", "clear_first": True})
        _clk("#price-A1"); _exec_gui_action(page, "type_text", {"text": "40", "clear_first": True})
        _clk("#del-B2")
        _clk("#tax-cb")
        _clk("#recalc-btn")
    elif fam == "occluded_filemgr":
        _clk("#dismiss-ov")
        _clk("#dir-Projects")
        _clk("#ren-f1")
        _clk("#ren-in"); _exec_gui_action(page, "type_text", {"text": "q1_final.pdf", "clear_first": True})
        _clk("#ren-ok")
        _clk("#mov-f1")
        page.select_option("#mov-sel", "Archive")
        _clk("#mov-ok")
    pos_ok = bool(task["verify"](page.evaluate("() => window.__CUA_STATE__()")))
    return pos_ok, neg_ok


def self_check_browser_cua_re() -> tuple[bool, bool]:
    from playwright.sync_api import sync_playwright

    reps = [
        next(t for t in BROWSER_CUA_TASKS if t["id"] == f"cua_{pfx}_01")
        for pfx in ("admin", "table", "kanban", "calendar", "invoice", "filemgr")
    ]
    all_pos = True
    all_neg = True
    with _PW_CUA_SEM, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=_CHROME_ARGS)
        try:
            for task in reps:
                page = browser.new_page(viewport={"width": _CUA_VP_W, "height": _CUA_VP_H})
                try:
                    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(("data:", "about:", "blob:")) else route.abort())
                    p_ok, n_ok = _self_check_one_cua_family(page, task)
                    all_pos = all_pos and p_ok
                    all_neg = all_neg and n_ok
                finally:
                    page.close()
        finally:
            browser.close()
    return (all_pos and len(BROWSER_CUA_TASKS) == 60), all_neg


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "screenspot_pro": run_screenspot_pro,
    "browser_cua_re": run_browser_cua_re,
}

SELF_CHECKS: dict[str, Callable[[], tuple[bool, bool]]] = {
    "screenspot_pro": self_check_screenspot_pro,
    "browser_cua_re": self_check_browser_cua_re,
}
