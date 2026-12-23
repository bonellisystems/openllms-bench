"""Interactive 3D Voxel World Showcase with real Three.js import & Node JS syntax checks."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from . import GAMBIT_CATALOG
from .open_re import _strip_js_comments_and_strings
from .runtime import OpenAICompatClient, extract_html_document, redact_secrets, row_telemetry, run_parallel, summarize_rows

_VOXEL_SUFFIX = (
    " Return a complete, self-contained single-file HTML document using Three.js WebGL "
    "(include a valid <script type=\"importmap\"> or CDN Three.js script tag, THREE.Scene, PerspectiveCamera, "
    "WebGLRenderer, directional and ambient lighting, voxel meshes built with BoxGeometry/InstancedMesh/BufferGeometry, "
    "interactive OrbitControls or mouse-drag camera controls, a requestAnimationFrame animation loop, "
    "a window resize handler, and a clean on-screen HUD title/controls overlay). "
    "Do NOT leave TODO/FIXME/PLACEHOLDER comments."
)

VOXEL_WORLD_TASKS: list[dict[str, Any]] = [
    {"id": "vox_floating_island", "title": "Floating Medieval Island", "theme": "medieval", "prompt": "Build an interactive 3D voxel Floating Medieval Island featuring a stone castle keep, voxel waterfall spilling off the cliff edge, pine trees, and layered floating rock strata." + _VOXEL_SUFFIX},
    {"id": "vox_cyberpunk_alley", "title": "Cyberpunk Neon Alley", "theme": "cyberpunk", "prompt": "Build an interactive 3D voxel Cyberpunk Neon Alley with emissive neon signs, wet reflective rainy street, towering voxel skyscrapers, and animated hovercars." + _VOXEL_SUFFIX},
    {"id": "vox_alpine_village", "title": "Alpine Ski Village", "theme": "alpine", "prompt": "Build an interactive 3D voxel Alpine Ski Village with snow-covered wooden chalets, warm glowing windows, evergreen voxel pines, mountains, and an animated ski lift." + _VOXEL_SUFFIX},
    {"id": "vox_coral_reef", "title": "Underwater Coral Reef", "theme": "underwater", "prompt": "Build an interactive 3D voxel Underwater Coral Reef with multi-color coral towers, swaying kelp stalks, animated voxel tropical fish, rising bubbles, and blue atmospheric fog." + _VOXEL_SUFFIX},
    {"id": "vox_ancient_temple", "title": "Ancient Jungle Temple Ruins", "theme": "temple", "prompt": "Build an interactive 3D voxel Ancient Jungle Temple Ruins featuring a stepped stone pyramid, hanging voxel vines, flickering torch lights, mossy plaza, and dense canopy." + _VOXEL_SUFFIX},
    {"id": "vox_desert_oasis", "title": "Desert Oasis Market", "theme": "desert", "prompt": "Build an interactive 3D voxel Desert Oasis Market with sculpted sand dunes, a shimmering water pool, voxel palm trees, colorful cloth market stalls, and warm sunset lighting." + _VOXEL_SUFFIX},
    {"id": "vox_space_hangar", "title": "Space Station Hangar", "theme": "scifi", "prompt": "Build an interactive 3D voxel Space Station Hangar with massive sci-fi bay doors opening to a starfield, a docked voxel starfighter, glowing landing pad lights, and cargo crates." + _VOXEL_SUFFIX},
    {"id": "vox_autumn_cabin", "title": "Autumn Forest Cabin", "theme": "autumn", "prompt": "Build an interactive 3D voxel Autumn Forest Cabin with a timber log cabin, smoking chimney, warm glowing windows, red/orange/gold voxel foliage trees, and a winding river bridge." + _VOXEL_SUFFIX},
]

_STUB_KW_RE = re.compile(r"\b(?:TODO|FIXME|PLACEHOLDER)\b", re.IGNORECASE)
_THREE_URL_RE = re.compile(r"(?:three(?:\.module)?(?:\.min)?\.js|https?://esm\.sh/three\b)", re.IGNORECASE)
_LEGACY_THREE_R150_RE = re.compile(r"three@0\.1[5-9]\d(?:\.\d+)?/examples/js/", re.IGNORECASE)
_BARE_THREE_IMPORT_RE = re.compile(r"\bfrom\s+['\"]three(?:/[^'\"]*)?['\"]|\bimport\s+['\"]three(?:/[^'\"]*)?['\"]")
_REQUIRED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Scene", re.compile(r"\bScene\b")),
    ("Camera", re.compile(r"\b(?:Perspective|Orthographic)Camera\b")),
    ("WebGLRenderer", re.compile(r"\bWebGLRenderer\b")),
    ("Light", re.compile(r"\b(?:Directional|Ambient|Hemisphere|Point|Spot)Light\b")),
    ("VoxelGeometry", re.compile(r"\b(?:BoxGeometry|InstancedMesh|BufferGeometry)\b")),
    ("Controls", re.compile(r"\b(?:OrbitControls|pointermove|mousemove)\b")),
    ("requestAnimationFrame", re.compile(r"\brequestAnimationFrame\b")),
    ("resize", re.compile(r"\bresize\b", re.IGNORECASE)),
)
_JS_MIME_TYPES = {
    "text/javascript", "application/javascript", "application/ecmascript", "text/ecmascript", "module",
}


class _VoxelHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.has_stub = False
        self.has_three_src = False
        self.has_legacy_three = False
        self.importmap_has_three = False
        self.scripts: list[tuple[str, str]] = []
        self._tpl_depth = 0
        self._in_script = False
        self._script_type = ""
        self._script_skip = False
        self._is_importmap = False
        self._script_buf: list[str] = []

    def handle_comment(self, data: str) -> None:
        if _STUB_KW_RE.search(data):
            self.has_stub = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        in_tpl = self._tpl_depth > 0
        if t == "template":
            self._tpl_depth += 1
            return
        if t == "script":
            stype = ad.get("type", "").strip().lower().split(";", 1)[0].strip()
            src = ad.get("src", "").strip()
            if src:
                if not in_tpl:
                    if _LEGACY_THREE_R150_RE.search(src):
                        self.has_legacy_three = True
                    if _THREE_URL_RE.search(src):
                        self.has_three_src = True
                self._in_script = True
                self._script_skip = True
                self._is_importmap = False
            elif stype == "importmap":
                self._in_script = True
                self._script_skip = in_tpl
                self._is_importmap = not in_tpl
                self._script_buf = []
            elif stype and stype not in _JS_MIME_TYPES:
                self._in_script = True
                self._script_skip = True
                self._is_importmap = False
            elif "nomodule" in ad and stype != "module":
                self._in_script = True
                self._script_skip = True
                self._is_importmap = False
            else:
                self._in_script = True
                self._script_type = stype
                self._script_skip = in_tpl
                self._is_importmap = False
                self._script_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "template" and self._tpl_depth > 0:
            self._tpl_depth -= 1
        elif t == "script" and self._in_script:
            body = "".join(self._script_buf)
            if self._is_importmap and body.strip():
                try:
                    im = json.loads(body)
                    imports = im.get("imports") if isinstance(im, dict) else None
                    if isinstance(imports, dict):
                        three_val = str(imports.get("three") or "")
                        if _LEGACY_THREE_R150_RE.search(three_val):
                            self.has_legacy_three = True
                        if three_val and _THREE_URL_RE.search(three_val):
                            self.importmap_has_three = True
                except ValueError:
                    pass
            elif not self._script_skip and body.strip():
                self.scripts.append((self._script_type, body))
            self._in_script = False
            self._script_skip = False
            self._is_importmap = False
            self._script_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_script and (not self._script_skip or self._is_importmap):
            self._script_buf.append(data)


_NODE_CLASSIC_SCRIPT_CHECK = (
    "const fs = require('fs'), vm = require('vm');"
    "const src = fs.readFileSync(process.argv[1], 'utf8');"
    "new vm.Script(src, { filename: process.argv[1] });"
)


def _check_js_syntax(scripts: list[tuple[str, str]], *, deadline: float | None = None) -> tuple[bool, str, bool]:
    """Return (ok, reason, is_infra_error)."""
    node_bin = shutil.which("node")
    if not node_bin:
        return False, "node_missing", True
    if len(scripts) > 16:
        return False, "too_many_scripts", False
    end_at = (time.monotonic() + 10.0) if deadline is None else deadline
    checked = 0
    for idx, (stype, body) in enumerate(scripts):
        if not body.strip():
            continue
        rem = end_at - time.monotonic()
        if rem <= 0.2:
            return False, f"js_syntax_timeout script#{idx}", True
        checked += 1
        suffix = ".mjs" if stype == "module" else ".js"
        fd, tmp_name = tempfile.mkstemp(suffix=suffix)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tf:
                tf.write(body)
            cmd = [node_bin, "--check", str(tmp_path)] if stype == "module" else [node_bin, "-e", _NODE_CLASSIC_SCRIPT_CHECK, str(tmp_path)]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=min(5.0, rem),
                check=False,
            )
            if proc.returncode != 0:
                err_txt = f"{proc.stderr or ''}\n{proc.stdout or ''}"
                if proc.returncode == 1 and re.search(r"\bSyntaxError\b", err_txt):
                    msg = (proc.stderr or proc.stdout or "syntax error").strip().splitlines()
                    first = (msg[0] if msg else "error").replace(str(tmp_path), f"<script#{idx}>")
                    return False, f"js_syntax_error script#{idx}: {first[:160]}", False
                return False, f"node_runtime_error script#{idx}", True
        except subprocess.TimeoutExpired:
            return False, f"js_syntax_timeout script#{idx}", True
        except OSError:
            return False, f"node_runtime_error script#{idx}", True
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    if checked == 0:
        return False, "empty_inline_script", False
    return True, "", False


def _check_voxel_world(text: str) -> tuple[bool, str]:
    ok, reason, _ = _check_voxel_world_detailed(text)
    return ok, reason


def _check_voxel_world_detailed(text: str) -> tuple[bool, str, bool]:
    """Deterministically verify single-file Three.js voxel HTML (HTMLParser + JS lexer + importmap check)."""
    deadline = time.monotonic() + 10.0
    html_doc = extract_html_document(text)
    low = html_doc.casefold()
    if len(html_doc) < 500 or "<html" not in low or "</html>" not in low:
        return False, "incomplete_html", False
    parser = _VoxelHTMLParser()
    parser.feed(html_doc)
    parser.close()
    if parser.has_stub:
        return False, "stub_comment", False
    if parser.has_legacy_three:
        return False, "legacy_three_r150_path", False
    if not parser.scripts:
        return False, "missing_inline_script", False
    code_parts: list[str] = []
    has_direct_three_mod = False
    uses_bare_three = False
    has_resize_str = False
    from .open_re import _JS_STR_TLS
    for stype, body in parser.scripts:
        if _LEGACY_THREE_R150_RE.search(body):
            return False, "legacy_three_r150_path", False
        if _BARE_THREE_IMPORT_RE.search(body):
            uses_bare_three = True
        if stype == "module" and _THREE_URL_RE.search(body):
            has_direct_three_mod = True
        code_only, comments = _strip_js_comments_and_strings(body)
        if any(_STUB_KW_RE.search(cm) for cm in comments):
            return False, "stub_comment", False
        if any(s.strip().lower() == "resize" for s in getattr(_JS_STR_TLS, "lits", ())):
            has_resize_str = True
        code_parts.append(code_only)
    if uses_bare_three and not parser.importmap_has_three:
        return False, "missing_three_importmap", False
    if not (parser.has_three_src or parser.importmap_has_three or has_direct_three_mod):
        return False, "missing_three_import", False
    exec_js = "\n".join(code_parts)
    for label, pat in _REQUIRED_PATTERNS:
        if label == "resize":
            if not (pat.search(exec_js) or (has_resize_str and re.search(r"\baddEventListener\s*\(", exec_js))):
                return False, "missing_resize", False
            continue
        if not pat.search(exec_js):
            return False, f"missing_{label.lower()}", False
    return _check_js_syntax(parser.scripts, deadline=deadline)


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
    if cb is not None:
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


def run_voxel_worlds_re(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    concurrency: int = 1,
    visuals_dir: Path | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["voxel_worlds_re"]
    selected = VOXEL_WORLD_TASKS[: (meta["fast_n"] if fast else len(VOXEL_WORLD_TASKS))]
    if visuals_dir is not None:
        vp = Path(visuals_dir)
        stage_vis_dir = vp if vp.name == "voxel_worlds_re" else (vp / "voxel_worlds_re")
    else:
        stage_vis_dir = None
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        out_html = (stage_vis_dir / f"{t['id']}.html") if stage_vis_dir is not None else None
        try:
            rep = client.chat(
                [{"role": "user", "content": t["prompt"]}],
                max_tokens=client.effective_max_tokens(16384),
            )
            fin = rep.get("finish_reason")
            if fin == "content_filter":
                if out_html is not None:
                    try:
                        out_html.unlink(missing_ok=True)
                    except OSError:
                        pass
                return {
                    "id": t["id"],
                    "title": t["title"],
                    "theme": t["theme"],
                    "status": "refused",
                    "reason": "content_filter",
                    "finish_reason": fin,
                    **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
                }
            html_doc = extract_html_document(rep["content"])
            ok, reason, is_infra = _check_voxel_world_detailed(html_doc)
            if fin in ("length", "max_tokens"):
                st = "cut"
                ok = False
            else:
                st = "pass" if ok else ("error" if is_infra else "wrong")
            row: dict[str, Any] = {
                "id": t["id"],
                "title": t["title"],
                "theme": t["theme"],
                "status": st,
                "finish_reason": fin,
                **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
            }
            if not ok and reason:
                row["reason"] = reason
            if out_html is not None:
                if ok:
                    stage_vis_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
                    tmp_p = stage_vis_dir / f".{t['id']}.{time.time_ns()}.tmp"  # type: ignore[operator]
                    try:
                        tmp_p.write_bytes(html_doc.encode("utf-8"))
                        tmp_p.replace(out_html)
                        row["artifact"] = f"voxel_worlds_re/{t['id']}.html"
                    finally:
                        try:
                            tmp_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                else:
                    try:
                        out_html.unlink(missing_ok=True)
                    except OSError:
                        row["artifact_cleanup_failed"] = True
            return row
        except Exception as exc:
            if out_html is not None:
                try:
                    out_html.unlink(missing_ok=True)
                except OSError:
                    pass
            return {
                "id": t["id"], "title": t["title"], "theme": t["theme"], "status": "error", "error": redact_secrets(str(exc))[:200],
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
            on_progress, "voxel_worlds_re", done, total, passed, errors, leaks,
            wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum,
        )

    rows = run_parallel(selected, _work, concurrency=concurrency, on_item_done=_done)
    return summarize_rows("voxel_worlds_re", rows, time.perf_counter() - t0, meta=meta, expected_n=len(selected))


def self_check_voxel_worlds_re() -> tuple[bool, bool]:
    oracle = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Voxel World</title>"
        "<script type='importmap'>{\"imports\":{\"three\":\"https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js\","
        "\"three/addons/\":\"https://cdn.jsdelivr.net/npm/three@0.169.0/examples/jsm/\"}}</script>"
        "</head><body><div id='hud'>Floating Medieval Island - drag to orbit</div>"
        "<script type='module'>import * as THREE from 'three';"
        "import { OrbitControls } from 'three/addons/controls/OrbitControls.js';"
        "const scene = new THREE.Scene();"
        "const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 500);"
        "const renderer = new THREE.WebGLRenderer({ antialias: true });"
        "renderer.setSize(window.innerWidth, window.innerHeight);"
        "document.body.appendChild(renderer.domElement);"
        "const sun = new THREE.DirectionalLight(0xffffff, 1.2);"
        "scene.add(sun); scene.add(new THREE.AmbientLight(0x404040));"
        "const geo = new THREE.BoxGeometry(1, 1, 1);"
        "const mat = new THREE.MeshStandardMaterial({ color: 0x44aa88 });"
        "const mesh = new THREE.InstancedMesh(geo, mat, 64);"
        "scene.add(mesh);"
        "const controls = new OrbitControls(camera, renderer.domElement);"
        "window.addEventListener('resize', () => { camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix(); renderer.setSize(window.innerWidth, window.innerHeight); });"
        "function animate() { requestAnimationFrame(animate); controls.update(); renderer.render(scene, camera); }"
        "animate();</script></body></html>"
    )
    pos_ok, _ = _check_voxel_world(oracle)
    neg_stub_ok, _ = _check_voxel_world(oracle.replace("animate();", "// TODO finish world\nanimate();"))
    neg_syntax_ok, neg_syntax_reason = _check_voxel_world(oracle.replace("renderer.render(scene, camera);", "renderer.render(scene, camera;);"))
    neg_legacy_ok, neg_legacy_reason = _check_voxel_world(oracle.replace("three@0.169.0/build/three.module.js", "three@0.160.0/examples/js/three.min.js"))
    commented_fake = (
        "<!DOCTYPE html><html><head><title>Fake</title>"
        "<!-- three.module.js Scene PerspectiveCamera WebGLRenderer DirectionalLight BoxGeometry OrbitControls requestAnimationFrame resize "
        + ("x" * 500) + " -->"
        "</head><body><script></script></body></html>"
    )
    neg_comment_ok, _ = _check_voxel_world(commented_fake)
    # Ensure legitimate identifier containing 'todo' (toDouble) is NOT falsely rejected!
    benign_ident_ok, _ = _check_voxel_world(oracle.replace("const mesh", "const toDouble = 2; const mesh"))
    pos = bool(pos_ok and benign_ident_ok)
    syntax_caught = (not neg_syntax_ok) and neg_syntax_reason.startswith("js_syntax_error")
    neg = bool((not neg_stub_ok) and syntax_caught and (not neg_legacy_ok) and neg_legacy_reason == "legacy_three_r150_path" and (not neg_comment_ok))
    return pos, neg


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "voxel_worlds_re": run_voxel_worlds_re,
}

SELF_CHECKS: dict[str, Callable[[], tuple[bool, bool]]] = {
    "voxel_worlds_re": self_check_voxel_worlds_re,
}
