"""Run generated CadQuery separately from the hidden STEP target and voxel scorer."""
from __future__ import annotations

import json
import os
import subprocess
import uuid
from functools import lru_cache

from mac_enterprise import check_docker_daemon, docker
from mac_grading import _extract_code
from mac_panels import asset

RECIPE = """FROM python@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libxrender1 libgomp1 libsm6 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir cadquery==2.8.0 trimesh==5.2.5
ENV OPENBLAS_NUM_THREADS=1 HOME=/tmp
RUN python -c "import cadquery,trimesh;print(cadquery.__version__)"
"""

# Both programs below run in disposable containers. Only the first gets the submission.
EXPORT = """
import base64, cadquery as cq, json, math, os, sys
from pathlib import Path

source = json.load(sys.stdin)
scope = {"show_object": lambda *args, **kwargs: None, "__name__": "__main__"}
dest = Path("/tmp/object.step")
output = os.dup(1)
_devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull, 1)
os.close(_devnull)
try:
    exec(compile(source, "submission.py", "exec"), scope)
    cq.exporters.export(scope["result"], str(dest))
    if not dest.is_file() or not 0 < dest.stat().st_size < 8_000_000:
        raise ValueError()
    result = base64.b64encode(dest.read_bytes()).decode()
except BaseException:
    result = None
with os.fdopen(output, 'w') as out:
    json.dump(result, out)
"""

# Prefix this code with the checksum-verified upstream scoring module inside the verifier.
VERIFY = """
import base64, cadquery as cq, json, math, os, sys
_out_fd = os.dup(1)
_devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull, 1)
os.close(_devnull)
data = json.load(sys.stdin)
def load(which):
    path = Path('/tmp/' + which + '.step')
    path.write_bytes(base64.b64decode(data[which], validate=True))
    shape = cq.importers.importStep(str(path))
    if not shape.solids().vals() or not shape.val().isValid():
        raise ValueError('invalid solid')
    view = path.with_suffix('.svg')
    cq.exporters.export(shape, str(view), opt={'width': 340, 'height': None, 'marginLeft': 16, 'marginTop': 16,
        'projectionDir': (1, -1, 0.8), 'showAxes': False, 'showHidden': False})
    return path, base64.b64encode(view.read_bytes()).decode()

target, preview = load('target')
if iou_step_vs_step(target, target) != 1:
    raise ValueError("Grader failed target self-comparison")
original, _ = load('original')
baseline = iou_step_vs_step(original, target)
if not math.isfinite(baseline) or not 0 < baseline < 1:
    raise ValueError("Original part failed calibration")
out = {'target_svg':preview, 'baseline':baseline, 'iou':0, 'improvement':0, 'status':'invalid_shape'}
if data['predicted']:
    try:
        prediction, drawing = load('predicted')
        iou = iou_step_vs_step(prediction, target)
        score = norm_iou(iou, baseline)
        if not (math.isfinite(iou) and math.isfinite(score)):
            raise ValueError("Non-finite IoU score")
    except Exception:
        pass
    else:
        out.update(predicted_svg=drawing, iou=iou, improvement=score,
                   status='pass' if score >= 0.95 else 'wrong')
with os.fdopen(_out_fd, 'w') as _out:
    json.dump(out, _out)
"""


def build():
    ok, info = check_docker_daemon()
    if not ok:
        raise RuntimeError(info)
    tag = "openllms-cad"
    subprocess.run(["docker", "build", "--provenance=false", "-q", "-t", tag, "-"],
                   input=RECIPE.encode(), timeout=1800, check=True)
    return docker("image", "inspect", "--format", "{{.Id}}", tag)


def worker(image, script, data):
    name = "openllms-" + uuid.uuid4().hex
    lbl_args = ["--label", f"openllms.run_id={os.environ['OPENLLMS_RUN_ID']}"] if os.environ.get("OPENLLMS_RUN_ID") else []
    cmd = ["docker", "run", "--rm", "-i", "--name", name, "--network=none", "--read-only",
           "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=128",
           "--user=65534:65534", "--memory=3g", "--cpus=2", "--tmpfs=/tmp:rw,noexec,size=128m",
           *lbl_args, image, "python", "-I", "-B", "-c", script]
    completed = False
    try:
        proc = subprocess.run(cmd, input=json.dumps(data).encode(), capture_output=True, timeout=90)
        completed = True
    except subprocess.TimeoutExpired:
        return {"_timed_out": True}
    finally:
        if not completed:
            try:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
    if proc.returncode == 125:
        raise RuntimeError("CAD worker failed: " + proc.stderr[-650:].decode(errors="replace"))
    if proc.returncode != 0:
        return None
    if not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except ValueError:
        return None


@lru_cache(maxsize=10)
def original_step(image, source):
    value = worker(image, EXPORT, source)
    if not value or isinstance(value, dict):
        raise ValueError("Original CAD program failed on this worker")
    return value


def grade(item, answer, image, cache):
    program = _extract_code(answer)
    predicted_raw = worker(image, EXPORT, program) if answer.strip() else None
    predicted = None if isinstance(predicted_raw, dict) else predicted_raw
    scorer = asset("cad_iou", cache).read_text("utf8")
    orig = original_step(image, item["original"])
    result = worker(image, scorer + "\n" + VERIFY, {"target": item["target"], "predicted": predicted,
                                                    "original": orig})
    if isinstance(result, dict) and result.get("_timed_out"):
        return {
            "baseline": item["baseline"],
            "iou": 0,
            "improvement": 0,
            "status": "timeout",
            "instruction": item["instruction"],
            "dataset_baseline": item["baseline"],
        }
    if result is None and predicted is not None:
        result = worker(image, scorer + "\n" + VERIFY, {"target": item["target"], "predicted": None,
                                                        "original": orig})
    if isinstance(result, dict) and result.get("_timed_out"):
        return {
            "baseline": item["baseline"],
            "iou": 0,
            "improvement": 0,
            "status": "timeout",
            "instruction": item["instruction"],
            "dataset_baseline": item["baseline"],
        }
    if result is None:
        raise RuntimeError("CAD verifier failed on target/original")
    return dict(result, instruction=item["instruction"], dataset_baseline=item["baseline"])


def check(items, cache):
    image = build()
    for item in items:
        result = grade(item, item["reference"], image, cache)
        print(item["id"], result["status"], result["improvement"], flush=True)
        if result["status"] != "pass":
            raise ValueError(f"CAD oracle failed for {item['id']}")
        control = grade(item, item["original"], image, cache)
        if control["status"] != "wrong" or control["improvement"] != 0:
            raise ValueError(f"Unchanged CAD program failed calibration for {item['id']}")
