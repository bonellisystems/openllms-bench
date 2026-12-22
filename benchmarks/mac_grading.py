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
import json, os, resource, signal, subprocess, sys, tempfile, time
out_fd = os.dup(1)
devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(devnull, 1)
os.close(devnull)
def emit(obj):
    raw = json.dumps(obj).encode()
    view = memoryview(raw)
    while view:
        n = os.write(out_fd, view)
        view = view[n:]
    os.close(out_fd)
def limit_child():
    resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
data = json.load(sys.stdin)
try:
    compile(data['code'], '<submission>', 'exec')
except (SyntaxError, ValueError, RecursionError):
    emit([['compile_error', '']])
    sys.exit(0)
deadline = time.monotonic() + 180.0
results = []
with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as sf:
    sf.write(data['code'])
    sol_path = sf.name
try:
    for inp in data['inputs']:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            results.append(['case_timeout', ''])
            break
        with tempfile.TemporaryFile() as fin, tempfile.TemporaryFile() as fout:
            fin.write(inp.encode())
            fin.seek(0)
            p = subprocess.Popen(
                [sys.executable, '-I', '-B', '-X', 'utf8', sol_path],
                stdin=fin, stdout=fout, stderr=subprocess.DEVNULL,
                start_new_session=True, close_fds=True, preexec_fn=limit_child,
            )
            try:
                rc = p.wait(timeout=min(4.0, remaining))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                results.append(['case_timeout', ''])
                break
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if rc:
                results.append(['runtime_error', ''])
                break
            fout.seek(0)
            output = fout.read(65537)
            results.append(['ok', output.decode(errors='replace') if len(output) <= 65536 else ''])
finally:
    try:
        os.unlink(sol_path)
    except OSError:
        pass
emit(results)
"""


def _parse_fenced_blocks(text):
    blocks = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^[ \t]*(`{3,})([^`]*)$", lines[i])
        if not m:
            i += 1
            continue
        fence_len = len(m.group(1))
        lang = m.group(2).strip()
        body = []
        i += 1
        closed = False
        while i < len(lines):
            if re.match(rf"^[ \t]*`{{{fence_len},}}[ \t]*$", lines[i]):
                closed = True
                i += 1
                break
            body.append(lines[i])
            i += 1
        if closed:
            blocks.append((lang, "\n".join(body)))
    return blocks


def _extract_code(answer):
    blocks = _parse_fenced_blocks(answer)
    py_blocks = [
        code for lang, code in blocks
        if lang and re.fullmatch(r"(?:python[\d.]*|py)", lang.split()[0], re.I)
    ]
    if py_blocks:
        return py_blocks[-1]
    untagged = [code for lang, code in blocks if not lang]
    return untagged[-1] if untagged else answer


def _norm_case_stdout(text):
    norm = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in norm.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def code_grade(item, answer):
    program = _extract_code(answer)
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
        return {"status": "case_timeout", "first_failed_case": -1, "wall_timeout": True}
    except OSError as exc:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        return {"status": "error", "first_failed_case": -1, "error": f"Docker unavailable: {exc}"[:200]}
    except BaseException:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        raise
    if proc.returncode in (134, 135, 136, 137, 139):
        return {"status": "runtime_error", "first_failed_case": -1}
    if proc.returncode == 125 or proc.returncode == 127:
        return {"status": "error", "first_failed_case": -1, "error": ("Docker grader failed: " + proc.stderr[-200:])}
    if proc.returncode:
        raise RuntimeError("Docker grader failed: " + proc.stderr[-300:])
    try:
        results = json.loads(proc.stdout)
    except ValueError:
        return {"status": "runtime_error", "first_failed_case": -1}
    if not isinstance(results, list):
        return {"status": "runtime_error", "first_failed_case": -1}
    for i, (case, result) in enumerate(zip(cases, results)):
        status, output = result
        if status in {"compile_error", "runtime_error", "case_timeout"}:
            return {"status": status, "first_failed_case": i}
        if status != "ok":
            raise ValueError("Unexpected worker status")
        if _norm_case_stdout(output) != _norm_case_stdout(case["output"]):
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
    py_state = random.getstate()
    try:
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
    finally:
        random.setstate(py_state)
    return {"strict": scores[0], "loose": scores[1], "status": "pass" if scores[1] else "wrong"}


_CAD_NUM_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _extract_cad_scalar(response: str) -> str | None:
    """Extract a single unambiguous scalar from bare, markdown-wrapped, or standalone final/first numeric lines."""
    raw = str(response or "").strip()
    if not raw:
        return None

    def _clean_single_num(tok: str) -> str | None:
        s = tok.strip()
        # Strip pure markdown bold/code/latex wrappers around a single number (e.g., **3.9364**, `0`, $1.5$, \boxed{4.2}).
        for _ in range(3):
            m_box = re.fullmatch(r"\\boxed\{([^{}]+)\}", s)
            if m_box:
                s = m_box.group(1).strip()
                continue
            m_wrap = re.fullmatch(r"(?:\*\*|__|`|\$)([^`*_$]+)(?:\*\*|__|`|\$)", s)
            if m_wrap:
                s = m_wrap.group(1).strip()
                continue
            break
        s = s.rstrip(".")
        if _CAD_NUM_RE.fullmatch(s):
            return s
        return None

    direct = _clean_single_num(raw)
    if direct is not None:
        return direct
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) >= 2:
        # Accept a standalone final numeric line (e.g. reasoning followed by "**0**") or bold first numeric line.
        last_num = _clean_single_num(lines[-1])
        if last_num is not None:
            return last_num
        first_num = _clean_single_num(lines[0])
        if first_num is not None:
            return first_num
    return None


def cad_grade(item, response):
    num_str = _extract_cad_scalar(response)
    if num_str is None:
        return {"ratio": 0, "status": "format"}
    pred = float(num_str)
    if not math.isfinite(pred):
        return {"ratio": 0, "status": "format"}
    expected = float(item["target"])
    a, b = abs(pred), abs(expected)
    ratio = round(min(a, b) / max(a, b), 4) if b else float(a < 1e-6)
    # The release rounds numeric keys to at most four places. Require matching sign on nonzero targets
    # and bound small-target tolerance so passing rows never violate the 0.99 ratio check unexpectedly.
    if b == 0:
        correct = a < 1e-6
    elif b < 0.01:
        tol = min(0.000050000001, 0.01 * b)
        correct = (pred * expected >= 0) and (abs(pred - expected) <= tol)
    else:
        correct = (pred * expected >= 0) and (abs(pred - expected) <= 0.000050000001)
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
