"""Interactive 3D Voxel World Showcase with real Three.js import & Node JS syntax checks."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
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
_AA3D_GEO_RE = re.compile(
    r"\b(?:BoxGeometry|SphereGeometry|CylinderGeometry|ConeGeometry|TorusGeometry|TorusKnotGeometry|"
    r"PlaneGeometry|LatheGeometry|ExtrudeGeometry|TubeGeometry|CapsuleGeometry|DodecahedronGeometry|"
    r"IcosahedronGeometry|OctahedronGeometry|BufferGeometry|InstancedMesh|Mesh|Group)\b"
)
_THREE_ALLOWED_CDN_HOSTS = frozenset({
    "cdn.jsdelivr.net",
    "unpkg.com",
    "cdnjs.cloudflare.com",
    "esm.sh",
})
_RENDER_3D_SEM = threading.Semaphore(2)
_CHROME_3D_ARGS = [
    "--use-gl=angle",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--disable-gpu-sandbox",
    "--no-first-run",
    "--disable-dev-shm-usage",
]
_AA3D_JUDGE_SYSTEM = (
    "You are an expert 3D graphics evaluator grading screenshots of an interactive Three.js web scene. "
    "You will receive the brief plus rendered screenshots (hero, orbit-rotated, zoomed). "
    "Score each criterion strictly true/false based ONLY on what is visibly rendered in the screenshots. "
    "Return ONLY valid JSON: {\"criteria\": [bool, bool, bool, bool], \"notes\": \"short reason\"}."
)
_AA3D_JUDGE_CRITERIA = (
    "Core subject and required scene elements from the brief are visibly built and recognizable (not blank, generic placeholder boxes, or missing).",
    "Scene exhibits convincing 3D spatial depth, coherent proportions, and grounded placement (no wildly floating or collapsed mess).",
    "Lighting, materials, color contrast, and visual clarity produce a clean readable 3D composition.",
    "Orbit and zoom screenshots show distinct, working camera angles revealing consistent 3D geometry.",
)
_AA3D_SUFFIX = (
    " Return a complete, self-contained single-file HTML document using Three.js WebGL "
    "(include a valid <script type=\"importmap\"> or CDN Three.js script tag, THREE.Scene, PerspectiveCamera, "
    "WebGLRenderer, lights, detailed procedural geometry, OrbitControls or mouse-drag camera controls, scroll zoom, "
    "a requestAnimationFrame animation loop, a window resize handler, and a clean minimal HUD). "
    "Make NO outside fetch/API calls beyond loading Three.js. Do NOT leave TODO/FIXME/PLACEHOLDER comments."
)
AA_3D_TASKS: list[dict[str, Any]] = [
    {"id": "aa3d_trex_walk", "title": "Articulated T-Rex Skeleton Walk", "theme": "paleo", "prompt": "Create an anatomically accurate, fully articulated T. rex skeleton walking through a museum diorama.\nForm: skull with jaw, curved spine, ribcage, pelvis, hinged hind legs, counterbalancing tail, tiny forelimbs.\nAnimation: alternating bipedal gait cycle with head stabilization and tail sway.\nSimulation: smooth phase-coupled inverse-kinematic style leg swing.\nBehavior: continuous walking loop keeping planted feet near the ground plane.\nLook: warm museum spotlighting, bone-ivory material, dark slate plinth and ribs contrast.\nInteraction: OrbitControls drag orbit, scroll zoom, play/pause toggle.\nGrounding: feet grounded cleanly on a textured stone display floor." + _AA3D_SUFFIX},
    {"id": "aa3d_pinball", "title": "Playable 3D Pinball Table", "theme": "arcade", "prompt": "Create a playable 3D arcade pinball table with live ball motion.\nForm: angled cabinet, side rails, glass-look frame, glowing bumpers, slingshots, plunger lane, dual flippers.\nAnimation: rolling metallic ball, flashing bumper hits, swinging flippers.\nSimulation: gravity along the incline, rail/bumper restitution bounces, flipper impulses.\nBehavior: score counter increments on bumper contact and ball resets when drained.\nLook: vibrant retro-arcade neon accents, lit playfield decals via canvas textures, specular chrome ball.\nInteraction: OrbitControls plus keyboard/HUD buttons for Left/Right flippers and Launch.\nGrounding: table legs seated on an arcade floor plane." + _AA3D_SUFFIX},
    {"id": "aa3d_colosseum", "title": "Roman Colosseum Daylight", "theme": "architecture", "prompt": "Create a detailed miniature-to-scale 3D Roman Colosseum with dramatic daylight.\nForm: elliptical tiered facade with repeated arched bays, travertine walls, stepped seating bowl, arena floor, hypogeum ruins.\nAnimation: gently drifting clouds, subtle sun-angle/shadow sweep toggle, soaring tiny birds.\nSimulation: elliptical arch placement math with eroded broken outer rim section.\nBehavior: toggleable cutaway showing interior seating tiers vs full exterior.\nLook: warm Mediterranean sunlight, stone color variation, crisp directional shadows, sky dome gradient.\nInteraction: OrbitControls drag orbit, scroll zoom, day/golden-hour slider.\nGrounding: monument anchored on a cobblestone plaza with cypress trees." + _AA3D_SUFFIX},
    {"id": "aa3d_solar_orrery", "title": "Interactive Solar System Orrery", "theme": "astronomy", "prompt": "Create a brass-and-enamel mechanical solar system orrery with orbital rings.\nForm: central glowing Sun, brass gear rings, cantilevered arms, Mercury through Saturn with rings and orbiting Moon.\nAnimation: distinct Kepler-inspired orbital speeds and planetary axial spins.\nSimulation: hierarchical parent-child rotation transforms keeping arms connected.\nBehavior: clickable planet focus or speed selector changing simulation rate.\nLook: brushed brass metals, starfield backdrop, subtle emissive Sun glow, textured procedural planet spheres.\nInteraction: OrbitControls drag orbit, scroll zoom, speed slider.\nGrounding: weighted circular pedestal resting on a dark observatory table." + _AA3D_SUFFIX},
    {"id": "aa3d_suspension_bridge", "title": "Suspension Bridge Crossing", "theme": "engineering", "prompt": "Create a dramatic coastal suspension bridge with moving vehicles.\nForm: twin Art-Deco towers, parabolic main cables, vertical suspenders, multi-lane deck, anchorages.\nAnimation: cars with headlights/taillights crossing both directions, rippling bay water.\nSimulation: exact catenary/parabolic height formula connecting deck suspenders to main cables.\nBehavior: day/dusk lighting toggle illuminating bridge deck lamps and tower beacons.\nLook: painted steel towers, atmospheric sea haze, crisp cable silhouettes against sky.\nInteraction: OrbitControls drag orbit, scroll zoom, lighting toggle.\nGrounding: piers seated cleanly into water and abutment cliffs." + _AA3D_SUFFIX},
    {"id": "aa3d_storm_lighthouse", "title": "Coastal Storm Lighthouse", "theme": "maritime", "prompt": "Create a stormy coastal lighthouse with rotating beam and ocean waves.\nForm: rocky cliff island, striped masonry tower, gallery railing, glass lantern room, keeper's cottage.\nAnimation: sweeping Fresnel light beam, displaced ocean waves, rain streaks, bobbing buoy.\nSimulation: sinusoidal/multi-octave vertex wave animation with foam crests near rocks.\nBehavior: storm intensity toggle altering wave height and light fog density.\nLook: moody twilight sky, warm lantern beam cone, wet rock specular contrast.\nInteraction: OrbitControls drag orbit, scroll zoom, calm/storm toggle.\nGrounding: lighthouse foundation embedded firmly into the rock promontory." + _AA3D_SUFFIX},
    {"id": "aa3d_clockwork_obs", "title": "Steampunk Clockwork Observatory", "theme": "steampunk", "prompt": "Create an animated steampunk clockwork observatory with meshing brass gears.\nForm: domed brass observatory roof with slit, rotating refractor telescope, exterior interlocking toothed gears, copper pipes.\nAnimation: properly counter-rotating meshed gear train and slow telescope tracking sweep.\nSimulation: exact pitch-radius ratios so adjacent gear teeth turn inversely at matched tangential speed.\nBehavior: dome slit opens/closes via HUD toggle.\nLook: antique copper, oxidized patina, warm interior lamp glow, dark twilight backdrop.\nInteraction: OrbitControls drag orbit, scroll zoom, dome toggle.\nGrounding: octagonal stone base seated on a floating/terraced courtyard." + _AA3D_SUFFIX},
    {"id": "aa3d_abyssal_trench", "title": "Abyssal Hydrothermal Vent", "theme": "marine", "prompt": "Create a deep-sea hydrothermal vent ecosystem in 3D.\nForm: layered volcanic smoker chimneys, basalt seabed ridge, swaying tube worms, drifting jellyfish.\nAnimation: rising dark smoker plumes, pulsing bioluminescent jellyfish tentacles, slow fish cruise.\nSimulation: particle plume buoyancy with turbulence drift and gentle sway oscillators.\nBehavior: virtual submersible spotlight sweeps or toggles on/off.\nLook: deep indigo exponential fog, dramatic orange vent glow, cyan bioluminescent accents.\nInteraction: OrbitControls drag orbit, scroll zoom, spotlight toggle.\nGrounding: chimneys and rock boulders anchored cleanly into the seabed terrain." + _AA3D_SUFFIX},
    {"id": "aa3d_rube_goldberg", "title": "Kinetic Marble Run Contraption", "theme": "kinetic", "prompt": "Create a multi-stage kinetic marble run contraption.\nForm: wooden frame, spiral funnel ramp, tilted chute tracks, swinging seesaw lever, row of dominoes, bell goal.\nAnimation: glossy marble rolling smoothly through ramps, tipping seesaw, cascading domino wave.\nSimulation: parameterized piecewise path + synchronized trigger timing for domino topple.\nBehavior: auto-resetting loop plus Replay button.\nLook: warm birch wood, painted metal rails, soft studio shadows on bright cyclorama.\nInteraction: OrbitControls drag orbit, scroll zoom, replay button.\nGrounding: support pillars resting solidly on the base platform." + _AA3D_SUFFIX},
    {"id": "aa3d_zen_koi", "title": "Japanese Zen Koi Pond", "theme": "nature", "prompt": "Create a tranquil Japanese zen garden with animated koi pond.\nForm: arched wooden drum bridge, curved pond basin, stone lanterns, stepping stones, bamboo fence, maple tree.\nAnimation: undulating koi fish following smooth closed curves, floating lily pads, falling petals, water shimmer.\nSimulation: articulated multi-segment fish body wiggle aligned to path tangent.\nBehavior: lantern glow toggle for twilight mode.\nLook: mossy greens, autumn crimson maple canopy, translucent pond water over pebbles.\nInteraction: OrbitControls drag orbit, scroll zoom, day/lantern-night toggle.\nGrounding: bridge abutments, lanterns, and rocks grounded securely on pond banks." + _AA3D_SUFFIX},
    {"id": "aa3d_alpine_gondola", "title": "Alpine Ski Gondola Peak", "theme": "alpine", "prompt": "Create a snow-capped alpine mountain with a working cable-car gondola.\nForm: sculpted multi-peak terrain with snow/rock shading, timber summit station, base lodge, steel towers, twin cabins, pines.\nAnimation: gondolas traversing cables continuously between stations, gentle falling snow particles.\nSimulation: catenary cable interpolation keeping gondola cabins vertically plumb.\nBehavior: snow toggle and gondola speed control.\nLook: crisp winter sunlight, cool blue shadows, warm cabin/lodge windows.\nInteraction: OrbitControls drag orbit, scroll zoom, speed control.\nGrounding: lift towers and lodges embedded into the mountain slope." + _AA3D_SUFFIX},
    {"id": "aa3d_orbital_dock", "title": "Orbital Station Docking Bay", "theme": "scifi", "prompt": "Create a rotating orbital space station with an approaching shuttle.\nForm: counter-rotating centrifuge habitat ring, central truss spine, radiator arrays, solar wings, lit docking bay.\nAnimation: continuous centrifuge rotation, twinkling distant starfield, shuttle smooth docking approach loop.\nSimulation: thruster pulse glow synchronized with shuttle deceleration.\nBehavior: HUD toggle switching between Free Orbit and Approach View.\nLook: metallic white/titanium hull panels, crisp directional sunlight, glowing cyan bay guides.\nInteraction: OrbitControls drag orbit, scroll zoom, view toggle.\nGrounding: every solar wing, strut, and spoke solidly attached to the central hub." + _AA3D_SUFFIX},
]
CYAN_SPACEPORT_PROMPT: str = (
    'Build a highly detailed, interactive "Cyan Orbital Spaceport" in pure-code Three.js, '
    "featuring a progressive reveal opening and a continuous one-shot cinematic flythrough, "
    "with realistic hard-surface sci-fi visuals and film-grade camera work.\n\n"
    "1. Art Direction & Color Palette\n"
    "Use glacier cyan-white ceramic armor, dark teal-gray exposed space trusses, and crisp cyan "
    "neon light strips as the primary visual language, with warm interior light glowing through "
    'windows and concourses. Follow a "unified base, selective accents" approach: introduce '
    "restrained touches of industrial amber, vermilion, and warm yellow on shipping containers, "
    "gantry booms, service vehicles, shuttle tail fins, commercial awnings, and apartment balconies "
    "to balance the cool palette with lived-in industrial warmth. Give hard-surface components fine "
    "bevels, panel seams, exposed piping, louvered vents, and structural brackets for a "
    "precision-engineered industrial finish.\n\n"
    "2. Deep Space & Orbital Megastructures\n"
    "Set the backdrop with a single colossal golden ringed gas giant hanging low in the sky "
    "(procedural cloud bands, storms, and multi-layered fine rings) alongside a sweeping Milky Way "
    "band and starfield, keeping a clear visual hierarchy. Populate the upper sky with massive "
    "human-made orbital structures, surfaced with dense micro-window light arrays and fine armor "
    "plating to convey immense scale: a heavy truss space station with multiple giant solar array "
    "wings; a slowly rotating ring habitat station; a giant white segmented parabolic radio "
    "telescope; an orbital elevator with a counterweight station and a tether reaching into deep "
    "space, with climber cars traveling along the cable; an open-frame drydock mothership cradling "
    "a frigate in its belly; and a tilted giant ring stargate with warm-toned node pods and a cyan "
    "energy guide ring, accompanied by a solar-sail probe, an astronomical satellite formation, "
    "navigation beacon gates, and multi-lane spacecraft traffic.\n\n"
    "3. Ground Base & Outlying Platforms\n"
    "Center the layout on a chamfered main deck, connected by steel truss skybridges to surrounding "
    "outlying platforms into one continuous, walkable complex, with an illuminated under-deck keel "
    "engineering layer beneath. Core landmarks include a tall control tower to the north-central "
    "deck; a two-story streamlined terminal to the east with glass curtain walls, warm-toned "
    "banners, transparent glass jet bridges linking to parked shuttles, and an interior concourse "
    "with check-in islands, holographic flight displays, a café lounge, and travelers; plus "
    "taxiways, landing pads, waiting canopies, and ground-crew work zones across the central plaza "
    "and south edge. Surrounding districts include: to the north, an elevated maglev line with "
    "trains, a twin-tower arch bridge, and low-profile station halls framing the giant planet on "
    "the horizon; to the east, a supertall research spire with a second-level terrace, geodesic "
    "science domes, terraced residential towers with warm balconies and rooftop gardens, a data "
    "center, and a radio observatory array; to the west, a giant drydock arch housing a cruiser "
    "under maintenance, maintenance hangars, and a shipyard with gantry cranes, hull sections "
    "under construction, and scaffolding; to the south, a heavy-lift rocket launch complex "
    "featuring a tall launch vehicle and an exposed-truss umbilical tower with swing arms and "
    'venting cryogenic vapor, beside a colossal "SkyNet" electromagnetic launch array made of '
    "concentric steel rings and a crisscrossing cable mesh studded with glowing nodes that slowly "
    "counter-rotate, with a central spire projecting a soft cyan charging beam into the sky; and "
    "to the southwest and perimeter, a tall energy-research tower cluster, a fusion power station "
    "with steaming cooling towers, plus outer mooring buoys, floating cargo terminals, and "
    "container anchorages.\n\n"
    "4. Procedural Modeling & Rendering Notes\n"
    "Organize the code into clean modules (deck, terminal, control tower, outlying sectors, "
    "orbital megastructures, sky shader, traffic, and FX), sharing a unified material library and "
    "reusable hard-surface generators such as beveled boxes, flanged pipes, louvered vents, and "
    "canvas-textured signage. Use InstancedMesh for repeated elements like windows, railing posts, "
    "bolts, containers, and light nodes, and merge static geometry by material and spatial region "
    "to balance visual density with real-time frame rates. Combine MSAA, ambient occlusion (GTAO), "
    "and soft-threshold bloom in post-processing; enable mipmaps and anisotropic filtering on "
    "textures; and leave sensible depth offsets between layered window panes, light strips, and "
    "backing panels to keep the image stable and crisp during camera motion.\n\n"
    "5. Living Motion & Atmosphere\n"
    "Drive all animations from a shared global clock with calm, continuous mechanical pacing: "
    "counter-rotating SkyNet rings, spinning radars and cooling-tower fans, gantry trolleys "
    "traversing, cryogenic vapor and cooling-tower steam drifting, ships and maglev trains gliding "
    "along smooth routes, pedestrians strolling through plazas and skybridges, and ground vehicles "
    "following designated roads.\n\n"
    "6. Progressive Reveal Opening & One-Shot Camera\n"
    "Open with a fast spatial-wavefront progressive reveal implemented via a wavefront distance "
    "field injected into material shaders: the wave sweeps outward from the plaza across the ground "
    "base, orbital megastructures, golden gas giant, and Milky Way, transitioning through stages of "
    "self-drawing fine cyan-white wireframe, matte white clay geometry, grayscale textures, and "
    "full color and lighting, before settling seamlessly into normal scene rendering. Start the "
    "camera at a high vantage facing the golden gas giant and central plaza, pushing smoothly "
    "forward along that same sightline as the reveal unfolds, flowing directly into a continuous "
    "one-shot tour: diving into the central plaza, gliding straight down the taxiway through the "
    "terminal gate, glass jet bridge, and concourse, rising past the control tower, and settling on "
    "a high overlook that frames the stargate, rocket and SkyNet array, mothership, and tower "
    "cluster in a balanced three-part composition. Drive camera position, look-at target, and focal "
    "length with time-parameterized smooth continuous splines, matching velocity smoothly across "
    "the intro-to-tour transition and keeping a straight trajectory through enclosed corridors, "
    "delivering an upbeat, fluid, silent video."
)
_CYAN_SPACEPORT_PACKAGING: str = (
    "\n\nOutput the complete application as a single self-contained HTML file "
    '(loading Three.js and addons from a public CDN via <script type="importmap"> or ES module URLs) '
    "so it opens and runs directly in a browser."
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


def _check_3d_html_detailed(text: str, *, require_voxel_geo: bool = True) -> tuple[bool, str, bool]:
    """Deterministically verify single-file Three.js HTML (HTMLParser + JS lexer + importmap check)."""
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
        if label == "VoxelGeometry" and not require_voxel_geo:
            if not _AA3D_GEO_RE.search(exec_js):
                return False, "missing_geometry", False
            continue
        if label == "resize":
            if not (pat.search(exec_js) or (has_resize_str and re.search(r"\baddEventListener\s*\(", exec_js))):
                return False, "missing_resize", False
            continue
        if not pat.search(exec_js):
            return False, f"missing_{label.lower()}", False
    return _check_js_syntax(parser.scripts, deadline=deadline)


def _check_voxel_world_detailed(text: str) -> tuple[bool, str, bool]:
    return _check_3d_html_detailed(text, require_voxel_geo=True)


def _check_aa3d_world_detailed(text: str) -> tuple[bool, str, bool]:
    return _check_3d_html_detailed(text, require_voxel_geo=False)


def _image_entropy_and_nonbg(png_bytes: bytes) -> tuple[float, float]:
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = im.convert("RGB").resize((320, 180))
        pixels = list(rgb.getdata())
    if not pixels:
        return 0.0, 0.0
    hist = [0] * 768
    for r, g, b in pixels:
        hist[r] += 1
        hist[256 + g] += 1
        hist[512 + b] += 1
    total_ch = len(pixels) * 3
    entropy = 0.0
    for c in hist:
        if c > 0:
            p = c / total_ch
            entropy -= p * math.log2(p)
    # Estimate background color from the 4 corners and measure pixels differing perceptually
    corners = [pixels[0], pixels[319], pixels[179 * 320], pixels[179 * 320 + 319]]
    bg_r = sorted(c[0] for c in corners)[1]
    bg_g = sorted(c[1] for c in corners)[1]
    bg_b = sorted(c[2] for c in corners)[1]
    nonbg = sum(1 for r, g, b in pixels if (abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b)) > 24)
    return round(entropy, 3), round(nonbg / len(pixels), 4)


def _mean_abs_pixel_diff(png_a: bytes, png_b: bytes) -> float:
    from PIL import Image

    with Image.open(io.BytesIO(png_a)) as ia, Image.open(io.BytesIO(png_b)) as ib:
        pa = list(ia.convert("RGB").resize((320, 180)).getdata())
        pb = list(ib.convert("RGB").resize((320, 180)).getdata())
    if not pa or len(pa) != len(pb):
        return 0.0
    tot = 0
    for (r1, g1, b1), (r2, g2, b2) in zip(pa, pb):
        tot += abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2)
    return round(tot / (len(pa) * 3), 3)


def _fetch_cached_cdn(url: str, cache_dir: Path | None) -> tuple[bytes, str] | None:
    if cache_dir is not None:
        cdn_dir = cache_dir / "three_cdn"
        cdn_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()
        b_path = cdn_dir / f"{key}.bin"
        m_path = cdn_dir / f"{key}.ct"
        if b_path.is_file() and m_path.is_file():
            try:
                return b_path.read_bytes(), m_path.read_text(encoding="utf-8").strip() or "application/javascript"
            except OSError:
                pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "openllms-bench/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status != 200:
                return None
            data = resp.read(16 * 1024 * 1024 + 1)
            if len(data) > 16 * 1024 * 1024:
                return None
            ct = resp.headers.get("Content-Type") or "application/javascript"
    except Exception:
        return None
    if cache_dir is not None:
        try:
            cdn_dir = cache_dir / "three_cdn"
            key = hashlib.sha256(url.encode("utf-8")).hexdigest()
            (cdn_dir / f"{key}.bin").write_bytes(data)
            (cdn_dir / f"{key}.ct").write_text(ct, encoding="utf-8")
        except OSError:
            pass
    return data, ct


def _render_verify_3d_html(
    html_doc: str,
    *,
    out_dir: Path | None = None,
    stem: str = "scene",
    cache_dir: Path | None = None,
) -> tuple[bool, str, bool, dict[str, Any]]:
    """Open HTML in headless Chromium with WebGL, enforce zero errors/entropy/FPS/orbit-zoom, save 3 PNGs."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False, "playwright_unavailable", True, {}

    page_errors: list[str] = []
    console_errors: list[str] = []
    blocked_ext = 0
    metrics: dict[str, Any] = {}

    def _route_handler(route: Any) -> None:
        nonlocal blocked_ext
        u = route.request.url
        if u.startswith(("data:", "blob:", "about:")):
            route.continue_()
            return
        parsed = urllib.parse.urlparse(u)
        if parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in _THREE_ALLOWED_CDN_HOSTS:
            got = _fetch_cached_cdn(u, cache_dir)
            if got is not None:
                route.fulfill(status=200, content_type=got[1], body=got[0])
                return
            route.abort()
            return
        blocked_ext += 1
        route.abort()

    try:
        with _RENDER_3D_SEM, sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=_CHROME_3D_ARGS)
            try:
                ctx = browser.new_context(viewport={"width": 1280, "height": 720})
                page = ctx.new_page()
                page.on("pageerror", lambda err: page_errors.append(str(err)[:180]))

                def _on_console(msg: Any) -> None:
                    if msg.type == "error":
                        txt = str(msg.text or "")
                        if "favicon" not in txt.lower():
                            console_errors.append(txt[:180])

                page.on("console", _on_console)
                page.route("**/*", _route_handler)
                page.set_content(html_doc, wait_until="load", timeout=20_000)
                page.wait_for_timeout(450)

                canvas_box = page.evaluate(
                    "() => { const cs = Array.from(document.querySelectorAll('canvas'));"
                    " let best = null, area = 0;"
                    " for (const c of cs) { const r = c.getBoundingClientRect(); if (r.width * r.height > area) { area = r.width * r.height; best = {x:r.x,y:r.y,w:r.width,h:r.height}; } }"
                    " return best; }"
                )
                if not canvas_box or canvas_box["w"] < 320 or canvas_box["h"] < 240:
                    return False, "missing_or_tiny_canvas", False, {"blocked_external_requests": blocked_ext}

                # Measure live requestAnimationFrame loop count over ~1000ms
                raf_info = page.evaluate(
                    "() => new Promise(resolve => { let n = 0; const t0 = performance.now();"
                    " function step() { n++; if (performance.now() - t0 >= 1000) resolve({frames: n, ms: performance.now() - t0}); else requestAnimationFrame(step); }"
                    " requestAnimationFrame(step); })"
                )
                frames = int((raf_info or {}).get("frames") or 0)
                ms_elapsed = float((raf_info or {}).get("ms") or 1000.0)
                fps = round(frames * 1000.0 / max(ms_elapsed, 1.0), 1)
                metrics["render_fps"] = fps
                metrics["blocked_external_requests"] = blocked_ext

                hero_png = page.screenshot(type="png")
                entropy, nonbg = _image_entropy_and_nonbg(hero_png)
                metrics["entropy_bits"] = entropy
                metrics["nonbg_frac"] = nonbg

                cx = canvas_box["x"] + canvas_box["w"] * 0.5
                cy = canvas_box["y"] + canvas_box["h"] * 0.5
                page.mouse.move(cx, cy)
                page.mouse.down()
                page.mouse.move(cx - 220, cy - 80, steps=12)
                page.mouse.up()
                page.wait_for_timeout(400)
                orbit_png = page.screenshot(type="png")

                page.mouse.move(cx, cy)
                page.mouse.wheel(0, -360)
                page.wait_for_timeout(400)
                zoom_png = page.screenshot(type="png")

                orbit_diff = _mean_abs_pixel_diff(hero_png, orbit_png)
                zoom_diff = _mean_abs_pixel_diff(orbit_png, zoom_png)
                metrics["orbit_diff"] = orbit_diff
                metrics["zoom_diff"] = zoom_diff

                if out_dir is not None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f"{stem}_hero.png").write_bytes(hero_png)
                    (out_dir / f"{stem}_orbit.png").write_bytes(orbit_png)
                    (out_dir / f"{stem}_zoom.png").write_bytes(zoom_png)
                    metrics["hero_png"] = f"{stem}_hero.png"
                    metrics["orbit_png"] = f"{stem}_orbit.png"
                    metrics["zoom_png"] = f"{stem}_zoom.png"
            finally:
                browser.close()
    except Exception as exc:
        err_s = redact_secrets(str(exc))[:180]
        if "Executable doesn't exist" in err_s or "playwright" in err_s.lower():
            return False, "playwright_unavailable", True, metrics
        return False, f"render_error: {err_s}", True, metrics

    if blocked_ext > 0:
        return False, f"blocked_external_requests:{blocked_ext}", False, metrics
    if page_errors:
        return False, f"pageerror: {page_errors[0][:100]}", False, metrics
    if console_errors:
        return False, f"console_error: {console_errors[0][:100]}", False, metrics
    if frames < 3:
        return False, f"low_raf_frames:{frames}", False, metrics
    if entropy < 0.35 or nonbg < 0.01:
        return False, f"blank_or_low_entropy:{entropy}", False, metrics
    if max(orbit_diff, zoom_diff) < 0.8:
        return False, f"static_no_orbit_zoom:{orbit_diff}/{zoom_diff}", False, metrics
    return True, "", False, metrics


def _unlink_3d_artifacts(stage_dir: Path | None, stem: str) -> bool:
    if stage_dir is None:
        return False
    failed = False
    for name in (f"{stem}.html", f"{stem}_hero.png", f"{stem}_orbit.png", f"{stem}_zoom.png"):
        try:
            (stage_dir / name).unlink(missing_ok=True)
        except OSError:
            failed = True
    return failed


def _judge_aa3d_screenshots(
    judge_client: OpenAICompatClient,
    task: dict[str, Any],
    png_paths: list[Path],
) -> tuple[float, list[bool], str]:
    content_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Scene Brief:\n{task['prompt'].split('Return a complete')[0].strip()}\n\n"
                "Binary Criteria:\n"
                + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(_AA3D_JUDGE_CRITERIA))
            ),
        }
    ]
    for label, p in zip(("Hero view", "Orbit-rotated view", "Zoomed view"), png_paths):
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        content_parts.append({"type": "text", "text": f"[{label}]"})
        content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    rep = judge_client.chat(
        [{"role": "system", "content": _AA3D_JUDGE_SYSTEM}, {"role": "user", "content": content_parts}],
        max_tokens=judge_client.effective_max_tokens(512),
        temperature=0.0,
    )
    from .runtime import extract_json_block
    obj = extract_json_block(rep.get("content") or "")
    crits = obj.get("criteria") if isinstance(obj, dict) else None
    if not (isinstance(crits, list) and len(crits) == 4 and all(isinstance(x, bool) for x in crits)):
        raise RuntimeError("Invalid AA-3D judge rubric JSON response")
    notes = str(obj.get("notes") or "")[:240]
    score = round(sum(1 for x in crits if x) / 4.0, 4)
    return score, crits, notes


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
    cache_dir: Path | None = None,
    render_verify: bool = True,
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
                max_tokens=client.effective_max_tokens(32768),
            )
            fin = rep.get("finish_reason")
            if fin == "content_filter":
                _unlink_3d_artifacts(stage_vis_dir, t["id"])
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
            render_metrics: dict[str, Any] = {}
            if ok and fin not in ("length", "max_tokens") and render_verify:
                ok, reason, is_infra, render_metrics = _render_verify_3d_html(
                    html_doc,
                    out_dir=stage_vis_dir,
                    stem=t["id"],
                    cache_dir=cache_dir,
                )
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
            for mk in ("render_fps", "entropy_bits", "nonbg_frac", "orbit_diff", "zoom_diff", "blocked_external_requests"):
                if mk in render_metrics:
                    row[mk] = render_metrics[mk]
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
                    if render_metrics.get("hero_png"):
                        row["preview_artifact"] = f"voxel_worlds_re/{render_metrics['hero_png']}"
                        row["orbit_artifact"] = f"voxel_worlds_re/{render_metrics['orbit_png']}"
                        row["zoom_artifact"] = f"voxel_worlds_re/{render_metrics['zoom_png']}"
                else:
                    if _unlink_3d_artifacts(stage_vis_dir, t["id"]):
                        row["artifact_cleanup_failed"] = True
            return row
        except Exception as exc:
            _unlink_3d_artifacts(stage_vis_dir, t["id"])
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


def run_aa_3d_re(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    concurrency: int = 1,
    visuals_dir: Path | None = None,
    cache_dir: Path | None = None,
    judge_client: OpenAICompatClient | None = None,
    render_verify: bool = True,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    meta = GAMBIT_CATALOG["aa_3d_re"]
    selected = AA_3D_TASKS[: (meta["fast_n"] if fast else len(AA_3D_TASKS))]
    if visuals_dir is not None:
        vp = Path(visuals_dir)
        stage_vis_dir = vp if vp.name == "aa_3d_re" else (vp / "aa_3d_re")
    else:
        stage_vis_dir = None
    t0 = time.perf_counter()
    sum_score = 0.0
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0
    use_judge = judge_client is not None

    def _work(_idx: int, t: dict[str, Any]) -> dict[str, Any]:
        t_item = time.perf_counter()
        rep: dict[str, Any] = {}
        out_html = (stage_vis_dir / f"{t['id']}.html") if stage_vis_dir is not None else None
        try:
            rep = client.chat(
                [{"role": "user", "content": t["prompt"]}],
                max_tokens=client.effective_max_tokens(32768),
            )
            fin = rep.get("finish_reason")
            if fin == "content_filter":
                _unlink_3d_artifacts(stage_vis_dir, t["id"])
                row_cf: dict[str, Any] = {
                    "id": t["id"], "title": t["title"], "theme": t["theme"],
                    "status": "refused", "reason": "content_filter", "finish_reason": fin,
                    **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
                }
                if use_judge:
                    row_cf["rubric_score"] = 0.0
                return row_cf
            html_doc = extract_html_document(rep["content"])
            ok, reason, is_infra = _check_aa3d_world_detailed(html_doc)
            render_metrics: dict[str, Any] = {}
            png_dir = stage_vis_dir
            with tempfile.TemporaryDirectory(prefix="openllms-aa3d-") as td:
                eff_png_dir = png_dir if png_dir is not None else (Path(td) if use_judge else None)
                if ok and fin not in ("length", "max_tokens") and render_verify:
                    ok, reason, is_infra, render_metrics = _render_verify_3d_html(
                        html_doc,
                        out_dir=eff_png_dir,
                        stem=t["id"],
                        cache_dir=cache_dir,
                    )
                if fin in ("length", "max_tokens"):
                    st = "cut"
                    ok = False
                else:
                    st = "pass" if ok else ("error" if is_infra else "wrong")
                row: dict[str, Any] = {
                    "id": t["id"], "title": t["title"], "theme": t["theme"],
                    "status": st, "finish_reason": fin,
                    **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
                }
                for mk in ("render_fps", "entropy_bits", "nonbg_frac", "orbit_diff", "zoom_diff", "blocked_external_requests"):
                    if mk in render_metrics:
                        row[mk] = render_metrics[mk]
                if not ok and reason:
                    row["reason"] = reason
                if use_judge:
                    if ok and eff_png_dir is not None and render_metrics.get("hero_png"):
                        pngs = [
                            eff_png_dir / render_metrics["hero_png"],
                            eff_png_dir / render_metrics["orbit_png"],
                            eff_png_dir / render_metrics["zoom_png"],
                        ]
                        r_sc, crits, notes = _judge_aa3d_screenshots(judge_client, t, pngs)  # type: ignore[arg-type]
                        row["rubric_score"] = r_sc
                        row["visual_quality_pct"] = round(r_sc * 100.0, 2)
                        row["criteria"] = crits
                        row["judge_notes"] = notes
                        row["status"] = "pass" if r_sc >= 0.75 else "wrong"
                    else:
                        row["rubric_score"] = 0.0
                        row["visual_quality_pct"] = 0.0
                if out_html is not None:
                    if ok or (use_judge and row.get("visual_quality_pct", 0.0) > 0.0):
                        stage_vis_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
                        tmp_p = stage_vis_dir / f".{t['id']}.{time.time_ns()}.tmp"  # type: ignore[operator]
                        try:
                            tmp_p.write_bytes(html_doc.encode("utf-8"))
                            tmp_p.replace(out_html)
                            row["artifact"] = f"aa_3d_re/{t['id']}.html"
                        finally:
                            try:
                                tmp_p.unlink(missing_ok=True)
                            except OSError:
                                pass
                        if render_metrics.get("hero_png"):
                            row["preview_artifact"] = f"aa_3d_re/{render_metrics['hero_png']}"
                            row["orbit_artifact"] = f"aa_3d_re/{render_metrics['orbit_png']}"
                            row["zoom_artifact"] = f"aa_3d_re/{render_metrics['zoom_png']}"
                    else:
                        if _unlink_3d_artifacts(stage_vis_dir, t["id"]):
                            row["artifact_cleanup_failed"] = True
                return row
        except Exception as exc:
            _unlink_3d_artifacts(stage_vis_dir, t["id"])
            row_err: dict[str, Any] = {
                "id": t["id"], "title": t["title"], "theme": t["theme"], "status": "error", "error": redact_secrets(str(exc))[:200],
                **row_telemetry(rep, elapsed_s=time.perf_counter() - t_item),
            }
            if use_judge:
                row_err["rubric_score"] = 0.0
            return row_err

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal sum_score, passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        if use_judge and isinstance(row.get("rubric_score"), (int, float)):
            sum_score += float(row["rubric_score"])
        else:
            sum_score += float(row.get("status") == "pass")
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(
            on_progress, "aa_3d_re", done, total, int(round(sum_score)), errors, leaks,
            wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum,
        )

    rows = run_parallel(selected, _work, concurrency=min(max(1, concurrency), 12), on_item_done=_done)
    return summarize_rows(
        "aa_3d_re", rows, time.perf_counter() - t0, meta=meta, expected_n=len(selected),
        grading_mode="llm_judge" if use_judge else "deterministic",
        judge_model=judge_client.model if judge_client is not None else "",
        extra={"used_judge": use_judge, "render_verify": render_verify},
    )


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


_OFFLINE_WEBGL_CUBE_HTML = """<!DOCTYPE html><html><head><meta charset='utf-8'><style>html,body,canvas{margin:0;width:100%;height:100%;overflow:hidden;display:block;background:#0a1020}</style></head><body><canvas id='c' width='1280' height='720'></canvas><script>
const c=document.getElementById('c');const gl=c.getContext('webgl');
const vs=gl.createShader(gl.VERTEX_SHADER);
gl.shaderSource(vs,'attribute vec3 p;attribute vec3 col;uniform float rx,ry,zm;varying vec3 vc;void main(){float cy=cos(ry),sy=sin(ry),cx=cos(rx),sx=sin(rx);vec3 q=vec3(p.x*cy-p.z*sy,p.y,p.x*sy+p.z*cy);q=vec3(q.x,q.y*cx-q.z*sx,q.y*sx+q.z*cx);q.z+=zm;gl_Position=vec4(q.x*1.2,q.y*2.13,q.z*0.1,q.z);vc=col;}');
gl.compileShader(vs);
const fs=gl.createShader(gl.FRAGMENT_SHADER);
gl.shaderSource(fs,'precision mediump float;varying vec3 vc;void main(){gl_FragColor=vec4(vc,1.0);}');
gl.compileShader(fs);
const pr=gl.createProgram();gl.attachShader(pr,vs);gl.attachShader(pr,fs);gl.linkProgram(pr);gl.useProgram(pr);
const V=new Float32Array([
 -1,-1, 1, 1,0.2,0.2,  1,-1, 1, 1,0.2,0.2,  1, 1, 1, 1,0.5,0.1, -1,-1, 1, 1,0.2,0.2,  1, 1, 1, 1,0.5,0.1, -1, 1, 1, 1,0.5,0.1,
 -1,-1,-1, 0.2,0.8,1, -1, 1,-1, 0.2,0.8,1,  1, 1,-1, 0.2,0.5,1, -1,-1,-1, 0.2,0.8,1,  1, 1,-1, 0.2,0.5,1,  1,-1,-1, 0.2,0.5,1,
 -1, 1,-1, 0.3,1,0.4, -1, 1, 1, 0.3,1,0.4,  1, 1, 1, 0.8,1,0.2, -1, 1,-1, 0.3,1,0.4,  1, 1, 1, 0.8,1,0.2,  1, 1,-1, 0.8,1,0.2,
 -1,-1,-1, 1,0.8,0.2,  1,-1,-1, 1,0.8,0.2,  1,-1, 1, 1,0.3,0.9, -1,-1,-1, 1,0.8,0.2,  1,-1, 1, 1,0.3,0.9, -1,-1, 1, 1,0.3,0.9,
  1,-1,-1, 0.9,0.2,0.8, 1, 1,-1, 0.9,0.2,0.8, 1, 1, 1, 0.4,0.2,1, 1,-1,-1, 0.9,0.2,0.8, 1, 1, 1, 0.4,0.2,1, 1,-1, 1, 0.4,0.2,1,
 -1,-1,-1, 0.2,1,0.8, -1,-1, 1, 0.2,1,0.8, -1, 1, 1, 0.9,0.9,0.3, -1,-1,-1, 0.2,1,0.8, -1, 1, 1, 0.9,0.9,0.3, -1, 1,-1, 0.9,0.9,0.3
]);
const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.bufferData(gl.ARRAY_BUFFER,V,gl.STATIC_DRAW);
const ap=gl.getAttribLocation(pr,'p');gl.enableVertexAttribArray(ap);gl.vertexAttribPointer(ap,3,gl.FLOAT,false,24,0);
const ac=gl.getAttribLocation(pr,'col');gl.enableVertexAttribArray(ac);gl.vertexAttribPointer(ac,3,gl.FLOAT,false,24,12);
const urx=gl.getUniformLocation(pr,'rx'),ury=gl.getUniformLocation(pr,'ry'),uzm=gl.getUniformLocation(pr,'zm');
let rx=0.45,ry=0.6,zm=4.2,down=false,lx=0,ly=0;
c.addEventListener('pointerdown',e=>{down=true;lx=e.clientX;ly=e.clientY;});
window.addEventListener('pointerup',()=>down=false);
window.addEventListener('pointermove',e=>{if(!down)return;ry+=(e.clientX-lx)*0.012;rx+=(e.clientY-ly)*0.012;lx=e.clientX;ly=e.clientY;});
c.addEventListener('wheel',e=>{zm=Math.max(2.2,Math.min(8.0,zm+e.deltaY*0.002));});
gl.enable(gl.DEPTH_TEST);
function frame(){gl.clearColor(0.05,0.08,0.16,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.uniform1f(urx,rx);gl.uniform1f(ury,ry);gl.uniform1f(uzm,zm);gl.drawArrays(gl.TRIANGLES,0,36);requestAnimationFrame(frame);}
frame();
</script></body></html>"""


def self_check_aa_3d_re() -> tuple[bool, bool]:
    # Positive oracle: real offline WebGL colored 3D cube with drag-orbit & wheel-zoom
    ok_pos, r_pos, _, m_pos = _render_verify_3d_html(_OFFLINE_WEBGL_CUBE_HTML)
    pos = bool(len(AA_3D_TASKS) == 12 and ok_pos and not r_pos and m_pos.get("orbit_diff", 0.0) >= 0.8 and m_pos.get("entropy_bits", 0.0) >= 0.35)
    # Negative 1: solid black canvas
    black_html = "<!DOCTYPE html><html><body style='margin:0;background:#000'><canvas width='1280' height='720'></canvas><script>let f=0;function a(){f++;requestAnimationFrame(a);}a();</script></body></html>"
    ok_b, r_b, _, _ = _render_verify_3d_html(black_html)
    # Negative 2: uncaught ReferenceError
    err_html = "<!DOCTYPE html><html><body style='margin:0'><canvas id='c' width='1280' height='720'></canvas><script>const x=c.getContext('2d');x.fillStyle='#f00';x.fillRect(0,0,500,500);function a(){requestAnimationFrame(a);}a();doesNotExistBoom();</script></body></html>"
    ok_e, r_e, _, _ = _render_verify_3d_html(err_html)
    # Negative 3: colorful static canvas ignoring mouse drag & scroll
    stat_html = "<!DOCTYPE html><html><body style='margin:0'><canvas id='c' width='1280' height='720'></canvas><script>const x=c.getContext('2d');for(let i=0;i<12;i++){x.fillStyle='hsl('+(i*30)+',80%,50%)';x.fillRect(i*100,0,95,720);}function a(){requestAnimationFrame(a);}a();</script></body></html>"
    ok_s, r_s, _, _ = _render_verify_3d_html(stat_html)
    neg = (
        (not ok_b and r_b.startswith("blank_or_low_entropy"))
        and (not ok_e and r_e.startswith("pageerror"))
        and (not ok_s and r_s.startswith("static_no_orbit_zoom"))
    )
    return pos, neg


def _render_capture_showcase_3d_html(
    html_doc: str,
    *,
    out_dir: Path | None = None,
    stem: str = "cyan_orbital_spaceport",
    cache_dir: Path | None = None,
    reveal_wait_ms: int = 1800,
    mid_wait_ms: int = 3500,
    late_wait_ms: int = 3000,
) -> tuple[bool, str, bool, dict[str, Any]]:
    """Open HTML in headless Chromium with WebGL and ALWAYS save 3 progressive frames for visual inspection."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False, "playwright_unavailable", True, {}

    page_errors: list[str] = []
    console_errors: list[str] = []
    blocked_ext = 0
    metrics: dict[str, Any] = {}

    def _route_handler(route: Any) -> None:
        nonlocal blocked_ext
        u = route.request.url
        if u.startswith(("data:", "blob:", "about:")):
            route.continue_()
            return
        parsed = urllib.parse.urlparse(u)
        if parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in _THREE_ALLOWED_CDN_HOSTS:
            got = _fetch_cached_cdn(u, cache_dir)
            if got is not None:
                route.fulfill(status=200, content_type=got[1], body=got[0])
                return
            route.abort()
            return
        blocked_ext += 1
        route.abort()

    try:
        with _RENDER_3D_SEM, sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=_CHROME_3D_ARGS)
            try:
                ctx = browser.new_context(viewport={"width": 1280, "height": 720})
                page = ctx.new_page()
                page.on("pageerror", lambda err: page_errors.append(str(err)[:180]))

                def _on_console(msg: Any) -> None:
                    if msg.type == "error":
                        txt = str(msg.text or "")
                        if "favicon" not in txt.lower():
                            console_errors.append(txt[:180])

                page.on("console", _on_console)
                page.route("**/*", _route_handler)
                page.set_content(html_doc, wait_until="load", timeout=25_000)
                page.wait_for_timeout(max(200, int(reveal_wait_ms)))

                raf_info = page.evaluate(
                    "() => new Promise(resolve => { let n = 0; const t0 = performance.now();"
                    " function step() { n++; if (performance.now() - t0 >= 800) resolve({frames: n, ms: performance.now() - t0}); else requestAnimationFrame(step); }"
                    " requestAnimationFrame(step); })"
                )
                frames = int((raf_info or {}).get("frames") or 0)
                ms_elapsed = float((raf_info or {}).get("ms") or 800.0)
                metrics["render_fps"] = round(frames * 1000.0 / max(ms_elapsed, 1.0), 1)
                metrics["blocked_external_requests"] = blocked_ext

                hero_png = page.screenshot(type="png")
                entropy, nonbg = _image_entropy_and_nonbg(hero_png)
                metrics["entropy_bits"] = entropy
                metrics["nonbg_frac"] = nonbg

                page.wait_for_timeout(max(200, int(mid_wait_ms)))
                page.mouse.move(640, 360)
                page.mouse.down()
                page.mouse.move(480, 310, steps=10)
                page.mouse.up()
                page.wait_for_timeout(300)
                orbit_png = page.screenshot(type="png")

                page.wait_for_timeout(max(200, int(late_wait_ms)))
                page.mouse.move(640, 360)
                page.mouse.wheel(0, -320)
                page.wait_for_timeout(300)
                zoom_png = page.screenshot(type="png")

                metrics["orbit_diff"] = _mean_abs_pixel_diff(hero_png, orbit_png)
                metrics["zoom_diff"] = _mean_abs_pixel_diff(orbit_png, zoom_png)
                metrics["page_errors"] = page_errors[:5]
                metrics["console_errors"] = console_errors[:5]

                if out_dir is not None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f"{stem}_hero.png").write_bytes(hero_png)
                    (out_dir / f"{stem}_orbit.png").write_bytes(orbit_png)
                    (out_dir / f"{stem}_zoom.png").write_bytes(zoom_png)
                    metrics["hero_png"] = f"{stem}_hero.png"
                    metrics["orbit_png"] = f"{stem}_orbit.png"
                    metrics["zoom_png"] = f"{stem}_zoom.png"
            finally:
                browser.close()
    except Exception as exc:
        err_s = redact_secrets(str(exc))[:180]
        if "Executable doesn't exist" in err_s or "playwright" in err_s.lower():
            return False, "playwright_unavailable", True, metrics
        return False, f"render_error: {err_s}", False, metrics

    notes: list[str] = []
    if blocked_ext > 0:
        notes.append(f"blocked_external_requests:{blocked_ext}")
    if page_errors:
        notes.append(f"pageerror:{page_errors[0][:80]}")
    if console_errors:
        notes.append(f"console_error:{console_errors[0][:80]}")
    if frames < 3:
        notes.append(f"low_raf_frames:{frames}")
    if entropy < 0.35 or nonbg < 0.01:
        notes.append(f"blank_or_low_entropy:{entropy}")
    return (len(notes) == 0), "; ".join(notes), False, metrics


def run_cyan_spaceport_3d(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    concurrency: int = 1,
    visuals_dir: Path | None = None,
    cache_dir: Path | None = None,
    render_verify: bool = True,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Ungraded pure-code Three.js visual showcase ('Cyan Orbital Spaceport'). Always saves HTML & renders."""
    meta = GAMBIT_CATALOG["cyan_spaceport_3d"]
    stem = "cyan_orbital_spaceport"
    if visuals_dir is not None:
        vp = Path(visuals_dir)
        stage_vis_dir = vp if vp.name == "cyan_spaceport_3d" else (vp / "cyan_spaceport_3d")
    else:
        stage_vis_dir = None

    t0 = time.perf_counter()
    rep: dict[str, Any] = {}
    render_ok = False
    truncated = False
    try:
        rep = client.chat(
            [{"role": "user", "content": CYAN_SPACEPORT_PROMPT + _CYAN_SPACEPORT_PACKAGING}],
            max_tokens=client.effective_max_tokens(49152),
        )
        fin = rep.get("finish_reason")
        truncated = fin in ("length", "max_tokens")
        raw_content = str(rep.get("content") or "")
        html_doc = extract_html_document(raw_content)
        if not html_doc.strip() and re.search(r"<(?:!doctype\s+html|html)\b", raw_content, re.IGNORECASE):
            html_doc = raw_content.strip()
        has_html = bool(html_doc.strip())

        render_note = ""
        render_metrics: dict[str, Any] = {}
        is_infra = False
        if fin == "content_filter":
            status = "refused"
            render_note = "content_filter"
        else:
            if has_html and stage_vis_dir is not None:
                stage_vis_dir.mkdir(parents=True, exist_ok=True)
                out_html = stage_vis_dir / f"{stem}.html"
                tmp_p = stage_vis_dir / f".{stem}.{time.time_ns()}.tmp"
                try:
                    tmp_p.write_bytes(html_doc.encode("utf-8"))
                    tmp_p.replace(out_html)
                finally:
                    try:
                        tmp_p.unlink(missing_ok=True)
                    except OSError:
                        pass
            if has_html and render_verify:
                render_ok, render_note, is_infra, render_metrics = _render_capture_showcase_3d_html(
                    html_doc,
                    out_dir=stage_vis_dir,
                    stem=stem,
                    cache_dir=cache_dir,
                )
            elif not has_html:
                render_note = "no_html_output"
            status = "error" if is_infra else "review"

        row: dict[str, Any] = {
            "id": stem,
            "title": "Cyan Orbital Spaceport",
            "theme": "scifi_spaceport",
            "status": status,
            "finish_reason": fin,
            "truncated": truncated,
            "has_html": has_html,
            "render_ok": render_ok,
            **row_telemetry(rep, elapsed_s=time.perf_counter() - t0),
        }
        if render_note:
            row["render_note"] = render_note
        for mk in ("render_fps", "entropy_bits", "nonbg_frac", "orbit_diff", "zoom_diff", "blocked_external_requests", "page_errors", "console_errors"):
            if mk in render_metrics:
                row[mk] = render_metrics[mk]
        if has_html and stage_vis_dir is not None:
            row["artifact"] = f"cyan_spaceport_3d/{stem}.html"
        if render_metrics.get("hero_png"):
            row["preview_artifact"] = f"cyan_spaceport_3d/{render_metrics['hero_png']}"
            row["orbit_artifact"] = f"cyan_spaceport_3d/{render_metrics['orbit_png']}"
            row["zoom_artifact"] = f"cyan_spaceport_3d/{render_metrics['zoom_png']}"
    except Exception as exc:
        row = {
            "id": stem,
            "title": "Cyan Orbital Spaceport",
            "theme": "scifi_spaceport",
            "status": "error",
            "error": redact_secrets(str(exc))[:200],
            **row_telemetry(rep, elapsed_s=time.perf_counter() - t0),
        }

    wall_s = time.perf_counter() - t0
    if on_progress is not None:
        ev: dict[str, Any] = {
            "stage": "cyan_spaceport_3d",
            "status": "running",
            "pillar": "cyan_spaceport_3d",
            "completed": 1,
            "total": 1,
            "score_pct": None,
            "errors": int(row.get("status") == "error"),
            "leaks": int(row.get("leaks") or 0),
            "wall_s": round(max(0.0, wall_s), 2),
            "prompt_tokens": int(row.get("prompt_tokens") or 0),
            "completion_tokens": int(row.get("completion_tokens") or 0),
            "reasoning_tokens": int(row.get("reasoning_tokens") or 0),
        }
        if wall_s > 0 and ev["completion_tokens"] > 0:
            ev["tps"] = round(ev["completion_tokens"] / wall_s, 1)
        on_progress(ev)

    return summarize_rows(
        "cyan_spaceport_3d",
        [row],
        wall_s,
        meta=meta,
        expected_n=1,
        review_only=True,
        extra={
            "ungraded_visual_showcase": True,
            "render_ok": render_ok,
            "truncated": truncated,
        },
    )


def self_check_cyan_spaceport_3d() -> tuple[bool, bool]:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td)
        ok_pos, note_pos, infra_pos, m_pos = _render_capture_showcase_3d_html(
            _OFFLINE_WEBGL_CUBE_HTML,
            out_dir=out_p,
            stem="pos_cube",
            reveal_wait_ms=250,
            mid_wait_ms=250,
            late_wait_ms=250,
        )
        pos = bool(
            "Cyan Orbital Spaceport" in CYAN_SPACEPORT_PROMPT
            and "6. Progressive Reveal Opening & One-Shot Camera" in CYAN_SPACEPORT_PROMPT
            and ok_pos
            and not note_pos
            and not infra_pos
            and (out_p / "pos_cube_hero.png").is_file()
            and (out_p / "pos_cube_orbit.png").is_file()
            and (out_p / "pos_cube_zoom.png").is_file()
            and m_pos.get("entropy_bits", 0.0) >= 0.35
        )
        bad_html = "<!DOCTYPE html><html><body style='margin:0;background:#000'><canvas width='1280' height='720'></canvas><script>undefinedCrashCall();</script></body></html>"
        ok_neg, note_neg, infra_neg, _ = _render_capture_showcase_3d_html(
            bad_html,
            out_dir=out_p,
            stem="neg_bad",
            reveal_wait_ms=200,
            mid_wait_ms=200,
            late_wait_ms=200,
        )
        neg = bool(
            (not ok_neg)
            and (not infra_neg)
            and bool(note_neg)
            and (out_p / "neg_bad_hero.png").is_file()
            and (out_p / "neg_bad_orbit.png").is_file()
            and (out_p / "neg_bad_zoom.png").is_file()
        )
        return pos, neg


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "voxel_worlds_re": run_voxel_worlds_re,
    "aa_3d_re": run_aa_3d_re,
    "cyan_spaceport_3d": run_cyan_spaceport_3d,
}

SELF_CHECKS: dict[str, Callable[[], tuple[bool, bool]]] = {
    "voxel_worlds_re": self_check_voxel_worlds_re,
    "aa_3d_re": self_check_aa_3d_re,
    "cyan_spaceport_3d": self_check_cyan_spaceport_3d,
}
