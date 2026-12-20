"""Interactive 3D Voxel World Showcase with real Three.js import & Node JS syntax checks."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from . import GAMBIT_CATALOG
from .runtime import OpenAICompatClient, extract_html_document, run_parallel, summarize_rows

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

_STUB_COMMENT_RE = re.compile(
    r"//[^\n]*\b(?:TODO|FIXME|PLACEHOLDER)\b|<!--[^>]*\b(?:TODO|FIXME|PLACEHOLDER)\b",
    re.IGNORECASE,
)
_THREE_IMPORT_RE = re.compile(
    r"(?:three(?:\.min|\.module)?\.js|from\s+['\"]three['\"]|\"three\"\s*:)",
    re.IGNORECASE,
)
_LEGACY_THREE_R150_RE = re.compile(r"three@0\.1[5-9]\d(?:\.\d+)?/examples/js/", re.IGNORECASE)
_INLINE_SCRIPT_RE = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.IGNORECASE | re.DOTALL)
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


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _check_js_syntax(scripts: list[tuple[str, str]]) -> tuple[bool, str]:
    node_bin = shutil.which("node")
    if not node_bin:
        return False, "node_missing"
    checked = 0
    for idx, (attrs, body) in enumerate(scripts):
        if not body.strip():
            continue
        checked += 1
        is_module = bool(
            re.search(r"type\s*=\s*['\"]module['\"]", attrs, re.I)
            or re.search(r"^\s*import\s+", body, re.M)
        )
        suffix = ".mjs" if is_module else ".js"
        with tempfile.NamedTemporaryFile("w", suffix=suffix, encoding="utf-8", delete=False) as tf:
            tf.write(body)
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [node_bin, "--check", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0:
                msg = (proc.stderr or proc.stdout or "syntax error").strip().splitlines()
                return False, f"js_syntax_error script#{idx}: {(msg[0] if msg else 'error')[:160]}"
        except subprocess.TimeoutExpired:
            return False, f"js_syntax_timeout script#{idx}"
        finally:
            tmp_path.unlink(missing_ok=True)
    if checked == 0:
        return False, "empty_inline_script"
    return True, ""


def _check_voxel_world(text: str) -> tuple[bool, str]:
    """Deterministically verify single-file Three.js voxel HTML (comments stripped, executable script checked)."""
    html_doc = extract_html_document(text)
    low = html_doc.casefold()
    if len(html_doc) < 500 or "<html" not in low or "</html>" not in low:
        return False, "incomplete_html"
    if _STUB_COMMENT_RE.search(html_doc):
        return False, "stub_comment"
    # Strip HTML comments so commented-out code cannot satisfy structural checks.
    no_comments = _HTML_COMMENT_RE.sub("", html_doc)
    if not _THREE_IMPORT_RE.search(no_comments):
        return False, "missing_three_import"
    if _LEGACY_THREE_R150_RE.search(no_comments):
        return False, "legacy_three_r150_path"

    inline_scripts: list[tuple[str, str]] = []
    for m in _INLINE_SCRIPT_RE.finditer(no_comments):
        attrs = m.group("attrs") or ""
        if re.search(r"\bsrc\s*=", attrs, re.I):
            continue
        if re.search(r"type\s*=\s*['\"]importmap['\"]", attrs, re.I):
            continue
        body = m.group("body") or ""
        if body.strip():
            inline_scripts.append((attrs, body))
    if not inline_scripts:
        return False, "missing_inline_script"
    # Check required Three.js patterns strictly inside executable inline script bodies.
    exec_js = "\n".join(body for _, body in inline_scripts)
    for label, pat in _REQUIRED_PATTERNS:
        if not pat.search(exec_js):
            return False, f"missing_{label.lower()}"
    return _check_js_syntax(inline_scripts)


def _emit(cb: Callable[[dict[str, Any]], None] | None, stage: str, done: int, total: int, passed: int, errors: int, leaks: int) -> None:
    if cb is not None:
        cb({
            "stage": stage, "status": "running", "pillar": stage,
            "completed": done, "total": total,
            "score_pct": round(100.0 * passed / done, 2) if done else None,
            "errors": errors, "leaks": leaks,
        })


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
    stage_vis_dir = (Path(visuals_dir) / "voxel_worlds_re") if visuals_dir is not None else None
    t0 = time.perf_counter()
    passed = errors = leaks = 0

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        try:
            rep = client.chat(
                [{"role": "user", "content": t["prompt"]}],
                max_tokens=client.effective_max_tokens(4096),
            )
            html_doc = extract_html_document(rep["content"])
            ok, reason = _check_voxel_world(html_doc)
            row: dict[str, Any] = {
                "id": t["id"],
                "title": t["title"],
                "theme": t["theme"],
                "status": "pass" if ok else "wrong",
                "completion_tokens": rep["completion_tokens"],
                "leaks": rep["leaks"],
            }
            if not ok and reason:
                row["reason"] = reason
            if stage_vis_dir is not None and "<html" in html_doc.casefold():
                stage_vis_dir.mkdir(parents=True, exist_ok=True)
                (stage_vis_dir / f"{t['id']}.html").write_text(html_doc, encoding="utf-8")
                row["artifact"] = f"voxel_worlds_re/{t['id']}.html"
            return row
        except Exception as exc:
            return {"id": t["id"], "title": t["title"], "theme": t["theme"], "status": "error", "error": str(exc)[:200]}

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        _emit(on_progress, "voxel_worlds_re", done, total, passed, errors, leaks)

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
