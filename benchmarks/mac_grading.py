"""Prompt-level scores, separate semantic review and isolated LiveCodeBench checks."""
from __future__ import annotations

import copy
import json
import math
import random
import re
import subprocess
import uuid

import quant_compare as qc

PYTHON = "python@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
# Inputs only. Expected outputs stay outside this disposable container.
CHECKER = """
import json, resource, subprocess, sys, tempfile
data = json.load(sys.stdin)
try:
    compile(data['code'], '<submission>', 'exec')
except (SyntaxError, ValueError, RecursionError):
    print(json.dumps([['compile_error', '']]))
    sys.exit(0)
resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
results = []
for inp in data['inputs']:
    with tempfile.TemporaryFile() as out:
        try:
            p = subprocess.run([sys.executable, '-I', '-B', '-c', data['code']],
                               input=inp.encode(), stdout=out, stderr=subprocess.DEVNULL, timeout=4)
        except subprocess.TimeoutExpired:
            results.append(['case_timeout', ''])
            break
        if p.returncode:
            results.append(['runtime_error', ''])
            break
        out.seek(0)
        output = out.read(257)
        results.append(['ok', output.decode(errors='replace') if len(output) <= 256 else ''])
print(json.dumps(results))
"""


def code_grade(item, answer):
    block = re.fullmatch(r"\s*```(?:python3?|py)?\s*\n(.*?)\n```\s*", answer, re.S | re.I)
    program = block[1] if block else answer
    cases = item["target"]
    name = "openllms-" + uuid.uuid4().hex
    cmd = ["docker", "run", "--name", name, "--rm", "-i", "--network=none", "--read-only",
           "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=32",
           "--memory=512m", "--cpus=1", "--user=65534:65534", "--tmpfs=/tmp:rw,noexec,size=16m",
           PYTHON, "python", "-I", "-B", "-c", CHECKER]
    try:
        proc = subprocess.run(cmd, input=json.dumps({"code": program, "inputs": [c["input"] for c in cases]}),
                              capture_output=True, text=True, timeout=200)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        raise RuntimeError("LiveCodeBench worker exceeded its wall limit")
    if proc.returncode:
        raise RuntimeError("Docker grader failed: " + proc.stderr[-300:])
    results = json.loads(proc.stdout)
    for i, (case, result) in enumerate(zip(cases, results)):
        status, output = result
        if status in {"compile_error", "runtime_error", "case_timeout"}:
            return {"status": status, "first_failed_case": i}
        if status != "ok":
            raise ValueError("Unexpected worker status")
        if output.strip().casefold() != case["output"].strip().casefold():
            return {"status": "wrong", "first_failed_case": i}
    if len(cases) != len(results):
        raise ValueError("Missing LiveCodeBench results")
    return {"status": "pass", "cases": len(cases)}


def instruction_grade(item, answer):
    # Match AllenAI evaluation_lib.py at IF_REV. A different variant may satisfy each constraint.
    from ifbench.instructions_registry import INSTRUCTION_DICT
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    lines = answer.split("\n")
    trim = ["\n".join(part).strip() for part in (lines[1:], lines[:-1], lines[1:-1])]
    variants = [answer, answer.replace("*", ""), *trim, *(v.replace("*", "") for v in trim)]
    scores = []
    for loose in (False, True):
        random.seed(0)
        constraints = []
        for name, params in copy.deepcopy(item["target"]):
            instruction = INSTRUCTION_DICT[name](name)
            instruction.build_description(**{k: v for k, v in params.items() if v is not None})
            if "prompt" in (instruction.get_instruction_args() or {}):
                instruction.build_description(prompt=item["prompt"])
            constraints.append(any(v.strip() and instruction.check_following(v)
                                   for v in (variants if loose else [answer])))
        scores.append(all(constraints))
    return {"strict": scores[0], "loose": scores[1], "status": "pass" if scores[1] else "wrong"}


def cad_grade(item, response):
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", response.strip()):
        return {"ratio": 0, "status": "format"}
    pred = float(response.strip())
    if not math.isfinite(pred):
        return {"ratio": 0, "status": "format"}
    expected = float(item["target"])
    a, b = abs(pred), abs(expected)
    ratio = round(min(a, b) / max(a, b), 4) if b else float(a < 1e-6)
    # The release rounds numeric keys to at most four places. Keep the sign
    # for our local binary metric and the upstream magnitude ratio separately.
    correct = abs(pred - expected) <= 0.000050000001 if b else a < 1e-6
    return {"ratio": ratio, "status": "pass" if correct else "wrong"}


def pending(item, row):
    if row["finish"] != "stop":
        return qc.outcome(item, row)
    return "pending" if row["answer"].strip() else "empty"


def grade(panel, item, row):
    if row["status"] != "pending":
        return
    text = row["answer"]
    if panel.startswith("ifbench"):
        row.update(instruction_grade(item, text))
    elif panel.startswith("benchcad"):
        row.update(cad_grade(item, text))
    elif panel.startswith("omniscience"):
        row["status"] = "review"
    elif panel == "livecode":
        row.update(code_grade(item, text))
    else:
        row["status"] = qc.outcome(item, row)


def check_worker(items):
    task = next(x for x in items if x["id"] == "lcb/abc397_b")
    solution = ("s=input().strip()\n"
                "print((s[0]=='o') + (s[-1]=='i') + sum(a==b for a,b in zip(s,s[1:])))")
    for program, expected in ((solution, "pass"), ("print(0)", "wrong"), ("? ?", "compile_error")):
        if code_grade(task, program)["status"] != expected:
            raise ValueError("LiveCodeBench worker failed control")


def check_local(panel, items):
    for item in items:
        answer = json.dumps(item["target"]) if item["area"] == "crux" else str(item["target"])
        if panel.startswith("ifbench"):
            answer = "Test response."
        if panel == "svg":
            answer = '<svg xmlns="http://www.w3.org/2000/svg"><circle r="5"/></svg>'
        row = {"status": "pending", "answer": answer, "finish": "stop"}
        grade(panel, item, row)
        if panel.startswith("ifbench"):
            if not {"loose", "strict"} <= row.keys():
                raise ValueError("Missing instruction scores")
        elif panel == "svg" or panel.startswith("omniscience"):
            if row["status"] != "review":
                raise ValueError("Unexpected automatic grading")
        elif row["status"] != "pass":
            raise ValueError(f"Control failed for {item['id']}")
