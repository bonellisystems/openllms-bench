"""Small pinned Terminal-Bench slices with offline Docker execution and separate tests."""
from __future__ import annotations

import io
import os
import subprocess
import tarfile
import time
import tomllib
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import httpx

try:
    from .mac_enterprise import agent, check_docker_daemon, docker
except ImportError:
    from mac_enterprise import agent, check_docker_daemon, docker

SETS = {
    "science": ("terminal-bench-science", "f81afac4f11048e77a15dfc8fb1dbfb897fea0ce", [
        "mathematical-sciences/statistics/symbolic-regression",
        "earth-sciences/geosciences/mendota-ice-phenology",
        "engineering-sciences/civil-engineering/rolling-shutter-oma",
        "life-sciences/neuroscience/foraging-cognitive-model",
        "physical-sciences/astronomy/variable-star-vetting",
    ]),
    "terminal": ("terminal-bench", "4070d6cef56a7d20cb5dc98d5e10ada88a6b9440", [
        "cargo-flight-dispatch", "music-harmony", "production-planning",
    ]),
}
TOOLS = [{"type": "function", "function": {
    "name": "shell", "description": "Run a command in the task container. Shell state resets. Files persist.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
}}]


def prepare(panel, cache):
    name, rev, paths = SETS[panel.removesuffix("-one")]
    repo = cache / name
    repo.mkdir(parents=True, exist_ok=True)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        ).strip()

    if not (repo / ".git").exists():
        if any(repo.iterdir()):
            raise ValueError("Expected empty task cache")
        git("init", "-q")
        git("config", "core.autocrlf", "false")
        git("sparse-checkout", "set", *("tasks/" + path for path in paths))
    if not (repo / "tasks").exists():
        git("fetch", "-q", "--depth=1", "--filter=blob:none", f"https://github.com/harbor-framework/{name}.git", rev)
        git("checkout", "-q", "--detach", rev)
    if git("rev-parse", "HEAD") != rev or git("status", "--porcelain", "--ignored", "--", "tasks"):
        raise ValueError(f"Modified task checkout at {repo}. Use a fresh --cache.")
    missing = ["tasks/" + path for path in paths if not (repo / "tasks" / path / "task.toml").is_file()]
    if missing:
        git("sparse-checkout", "add", *missing)
    items = []
    # The science controls include CPU work that exceeds one minute on a local host.
    command_s = 300 if panel.startswith("science") else 60
    for path in paths[:1] if panel.endswith("-one") else paths:
        task = repo / "tasks" / path
        for f in task.rglob("*"):
            if f.is_file() and f.stat().st_size < 180 and f.read_bytes().startswith(b"version https://git-lfs"):
                raise ValueError(f"Install Git LFS and materialize {f}")
        config = tomllib.loads((task / "task.toml").read_text("utf8"))
        if config["verifier"]["environment_mode"] != "separate":
            raise ValueError("Expected separate verifier")
        items.append({"id": name + "/" + task.name, "area": path.split("/")[0], "revision": rev,
                      "path": name + "/tasks/" + path, "prompt": (task / "instruction.md").read_text("utf8"),
                      "command_s": command_s,
                      "system": f"Solve the task inside the offline workspace using shell. Each command has {command_s}s. "
                                "When done, finish with a short final message. You have 24 turns."})
    return items


def build(task, folder):
    tag = "openllms-" + task.name + "-" + folder
    dockerfile = task / folder
    recipe = (dockerfile / "Dockerfile").read_bytes()
    if task.name == "music-harmony" and folder == "environment":
        # This upstream oracle normally pip-installs at runtime. Both sides stay offline.
        recipe += b"\nRUN pip install --no-cache-dir music21==7.3.3 pypdf==5.6.0\n"
    subprocess.run(["docker", "build", "--provenance=false", "-q", "-f", "-", "-t", tag, str(dockerfile)],
                   input=recipe, check=True, timeout=3600)
    return docker("image", "inspect", "--format", "{{.Id}}", tag)


@contextmanager
def isolated(image, config, verifier=False):
    env = config["environment"]
    name = "openllms-tb-" + uuid.uuid4().hex
    # RewardKit creates scratch directories owned by its unprivileged test users.
    perms = ["--cap-add=" + cap for cap in ("CHOWN", "SETUID", "SETGID", "DAC_OVERRIDE", "FOWNER")] if verifier else []
    lbl_args = ["--label", f"openllms.run_id={os.environ['OPENLLMS_RUN_ID']}"] if os.environ.get("OPENLLMS_RUN_ID") else []
    try:
        cid = docker("run", "-d", "--rm", "--name", name, "--network=none", "--security-opt=no-new-privileges",
                     "--cap-drop=ALL", *perms, "--pids-limit=256", "--cpus=" + str(env["cpus"]),
                     "--memory=" + str(env["memory_mb"]) + "m", *lbl_args, "--entrypoint=sleep", image, "7200")
        yield cid
    finally:
        try:
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=False)
        except Exception:
            pass


def transfer(work, verifier, path):
    # Only move declared regular artifacts. Never unpack model output onto the host.
    cmd = ["docker", "cp", work + ":" + path, "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as src:
        archive = src.stdout.read(32 * 1024 * 1024 + 1)
        if len(archive) > 32 * 1024 * 1024:
            src.kill()
            src.wait()
            return False
        if src.wait() != 0:
            err = src.stderr.read().decode(errors="replace").lower()
            if any(msg in err for msg in ("could not find", "not a directory", "no such file")):
                return False
            raise RuntimeError("Artifact transfer failed")
    root = PurePosixPath(path)
    entries = []
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            for entry in tar:
                rel = PurePosixPath(entry.name)
                if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] != root.name:
                    return False
                if entry.isdir():
                    continue
                if not entry.isfile() or entry.size > 32 * 1024 * 1024:
                    return False
                extracted = tar.extractfile(entry)
                if extracted is None:
                    return False
                payload = extracted.read(32 * 1024 * 1024 + 1)
                if len(payload) > 32 * 1024 * 1024:
                    return False
                entries.append((root.parent / rel, payload, bool(entry.mode & 0o111)))
    except (tarfile.TarError, OSError):
        return False
    if not entries:
        return False
    try:
        for dest, payload, executable in entries:
            docker("exec", verifier, "mkdir", "-p", str(dest.parent))
            subprocess.run(["docker", "exec", "-i", verifier, "tee", str(dest)],
                           input=payload, stdout=subprocess.DEVNULL, check=True)
            if executable:
                docker("exec", verifier, "chmod", "+x", str(dest))
    except (subprocess.SubprocessError, OSError):
        return False
    return True


SHELL_WRAPPER = (
    'f=$(mktemp /tmp/openllms_cmd.XXXXXX) || exit 1; '
    'exec 3>"$f" 4<"$f"; '
    'rm -f "$f"; '
    'timeout -k 2 "$1" bash -c -- "$2" >&3 2>&1; '
    'rc=$?; '
    'exec 3>&-; '
    'head -c 16000 <&4; '
    'rem=$(wc -c <&4 2>/dev/null | tr -d " \\t\\r\\n"); '
    'exec 4<&-; '
    'if [ "${rem:-0}" -gt 0 ]; then printf "\\n[output truncated: %s bytes total]\\n" "$((16000 + rem))"; fi; '
    'exit "$rc"'
)


def trial(item, args, client, payload, mode, images):
    task = args.cache / item["path"]
    config = tomllib.loads((task / "task.toml").read_text("utf8"))
    with isolated(images[0], config) as work, isolated(images[1], config, verifier=True) as verifier:
        row = {"id": item["id"], "status": "finished", "seconds": 0.0}

        def invoke(key, arguments, remaining):
            command = arguments.get("command")
            if not isinstance(command, str) or "\x00" in command:
                return {"error": "Expected a shell command"}
            sec = max(1, min(int(remaining), item["command_s"]))
            cmd_id = uuid.uuid4().hex
            cmd = ["docker", "exec", "-e", "OPENLLMS_CMD=" + cmd_id,
                   work, "bash", "-c", SHELL_WRAPPER, "_", str(sec), command]
            try:
                result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=sec + 10)
            except subprocess.TimeoutExpired:
                cleanup = (
                    'for p in /proc/[0-9]*; do '
                    'tr "\\0" "\\n" < "$p/environ" 2>/dev/null | grep -qx "OPENLLMS_CMD=$1" '
                    '&& kill -9 "${p#/proc/}" 2>/dev/null; done; true'
                )
                try:
                    subprocess.run(["docker", "exec", work, "bash", "-c", cleanup, "_", cmd_id],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
                except (subprocess.SubprocessError, OSError):
                    pass
                return {"exit": 124, "output": "[command timed out]"}
            output = result.stdout.decode(errors="replace")
            if result.returncode in (125, 126, 127) and result.stderr:
                output += result.stderr.decode(errors="replace")
            return {"exit": result.returncode, "output": output}

        agent_start = time.perf_counter()
        if mode == "oracle":
            docker("cp", str(task / "solution"), work + ":/solution")
            subprocess.run(["docker", "exec", work, "bash", "/solution/solve.sh"],
                           timeout=1800, stdout=subprocess.DEVNULL, check=True)
            agent_s = time.perf_counter() - agent_start
        elif mode == "model":
            row = agent(item, client, args, payload, TOOLS, invoke)
            agent_s = row["seconds"]
        else:
            agent_s = time.perf_counter() - agent_start

        if row["status"] == "error":
            row.update(reward=0.0, images=images, seconds=agent_s, verifier_s=0.0)
            return row

        verify_start = time.perf_counter()
        verifier_error = None
        reward = 0.0
        staged = False
        try:
            docker("exec", verifier, "mkdir", "-p", "/logs/verifier")
            row["artifacts"] = {path: transfer(work, verifier, path) for path in config["artifacts"]}
            staged = True
        except (subprocess.SubprocessError, OSError) as exc:
            if mode != "model":
                raise
            row["status"] = "error"
            reward = 0.0
            verifier_error = type(exc).__name__
        if staged:
            try:
                test = subprocess.run(["docker", "exec", verifier, "bash", "/tests/test.sh"],
                                      timeout=config["verifier"]["timeout_sec"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except subprocess.TimeoutExpired:
                if mode != "model":
                    raise
                reward = 0.0
                verifier_error = "TimeoutExpired"
            except (subprocess.SubprocessError, OSError) as exc:
                if mode != "model":
                    raise
                row["status"] = "error"
                reward = 0.0
                verifier_error = type(exc).__name__
            else:
                try:
                    reward = float(docker("exec", verifier, "cat", "/logs/verifier/reward.txt"))
                    if reward not in (0, 1):
                        raise ValueError("Expected binary verifier")
                    # This upstream test.sh explicitly exits 1 after writing a negative reward.
                    if not (task.name == "rolling-shutter-oma" and test.returncode == 1 and reward == 0):
                        test.check_returncode()
                except (subprocess.SubprocessError, ValueError, OSError) as exc:
                    if mode != "model":
                        raise
                    row["status"] = "error"
                    reward = 0.0
                    verifier_error = type(exc).__name__
        verifier_s = time.perf_counter() - verify_start
        if row["status"] == "finished":
            row["status"] = "pass" if reward else "wrong"
        elif row["status"] == "turn_limit" and reward == 1:
            row["status"] = "pass"
            row["hit_turn_limit"] = True
        row.update(reward=reward, images=images, seconds=agent_s, verifier_s=verifier_s)
        if verifier_error is not None:
            row["verifier_error"] = verifier_error
        return row


def run(items, args, payload, mode):
    ok, info = check_docker_daemon()
    if not ok:
        raise RuntimeError(info)
    rows, elapsed = [], 0.0
    with httpx.Client(trust_env=False, timeout=60) as client:
        for item in items:
            print("Building", item["id"], flush=True)
            images = [build(args.cache / item["path"], folder) for folder in ("environment", "tests")]
            modes = ["nop", "oracle"] if mode == "controls" else ["model"]
            for kind in modes:
                print(kind, item["id"], flush=True)
                row = trial(item, args, client, payload, kind, images)
                if kind != "model" and (row.get("verifier_error") or row["status"] == "error"
                                        or row["reward"] != int(kind == "oracle")):
                    raise ValueError(f"{item['id']} failed {kind} control")
                rows.append(row)
                elapsed += row["seconds"]
    return rows, elapsed
