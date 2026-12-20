"""Small pinned Terminal-Bench slices with offline Docker execution and separate tests."""
from __future__ import annotations

import io
import subprocess
import tarfile
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import httpx

from mac_enterprise import agent, docker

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
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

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
    # RewardKit creates scratch directories owned by its unprivileged test users.
    perms = ["--cap-add=" + cap for cap in ("CHOWN", "SETUID", "SETGID", "DAC_OVERRIDE", "FOWNER")] if verifier else []
    cid = docker("run", "-d", "--rm", "--network=none", "--security-opt=no-new-privileges",
                 "--cap-drop=ALL", *perms, "--pids-limit=256", "--cpus=" + str(env["cpus"]),
                 "--memory=" + str(env["memory_mb"]) + "m", "--entrypoint=sleep", image, "infinity")
    try:
        yield cid
    finally:
        subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL)


def transfer(work, verifier, path):
    # Only move declared regular artifacts. Never unpack model output onto the host.
    cmd = ["docker", "cp", work + ":" + path, "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as src:
        archive = src.stdout.read(32 * 1024 * 1024 + 1)
        if len(archive) > 32 * 1024 * 1024:
            src.kill()
            return False
        if src.wait() != 0:
            if "could not find" in src.stderr.read().decode().lower():
                return False
            raise RuntimeError("Artifact transfer failed")
    root = PurePosixPath(path)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for entry in tar:
            rel = PurePosixPath(entry.name)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] != root.name:
                return False
            if entry.isdir():
                continue
            if not entry.isfile() or entry.size > 32 * 1024 * 1024:
                return False
            dest = root.parent / rel
            docker("exec", verifier, "mkdir", "-p", str(dest.parent))
            subprocess.run(["docker", "exec", "-i", verifier, "tee", str(dest)],
                           input=tar.extractfile(entry).read(), stdout=subprocess.DEVNULL, check=True)
    return True


SHELL_WRAPPER = (
    'out=$(mktemp /tmp/openllms_cmd.XXXXXX); '
    'trap \'rm -f "$out"\' EXIT; '
    'timeout -k 2 "$1" bash -c "$2" >"$out" 2>&1; '
    'rc=$?; '
    'sz=$(wc -c < "$out" 2>/dev/null || echo 0); '
    'head -c 16000 "$out"; '
    'if [ "$sz" -gt 16000 ]; then printf "\\n[output truncated: %s bytes total]\\n" "$sz"; fi; '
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
            # Capture full output to a temp file inside the container so head never triggers SIGPIPE.
            sec = max(1, min(int(remaining), item["command_s"]))
            cmd = ["docker", "exec", work, "bash", "-c", SHELL_WRAPPER, "_", str(sec), command]
            try:
                result = subprocess.run(cmd, stdout=subprocess.PIPE, timeout=sec + 10)
            except subprocess.TimeoutExpired:
                return {"exit": 124, "output": "[command timed out]"}
            return {"exit": result.returncode, "output": result.stdout.decode(errors="replace")}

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

        verify_start = time.perf_counter()
        docker("exec", verifier, "mkdir", "-p", "/logs/verifier")
        row["artifacts"] = {path: transfer(work, verifier, path) for path in config["artifacts"]}
        test = subprocess.run(["docker", "exec", verifier, "bash", "/tests/test.sh"],
                              timeout=config["verifier"]["timeout_sec"], stdout=subprocess.DEVNULL)
        reward = float(docker("exec", verifier, "cat", "/logs/verifier/reward.txt"))
        verifier_s = time.perf_counter() - verify_start
        if reward not in (0, 1):
            raise ValueError("Expected binary verifier")
        # This upstream test.sh explicitly exits 1 after writing a negative reward.
        if not (task.name == "rolling-shutter-oma" and test.returncode == 1 and reward == 0):
            test.check_returncode()
        if row["status"] == "finished":
            row["status"] = "pass" if reward else "wrong"
        elif row["status"] == "turn_limit" and reward == 1:
            row["status"] = "pass"
            row["hit_turn_limit"] = True
        row.update(reward=reward, images=images, seconds=agent_s, verifier_s=verifier_s)
        return row


def run(items, args, payload, mode):
    rows, elapsed = [], 0.0
    with httpx.Client(trust_env=False, timeout=60) as client:
        for item in items:
            print("Building", item["id"], flush=True)
            images = [build(args.cache / item["path"], folder) for folder in ("environment", "tests")]
            modes = ["nop", "oracle"] if mode == "controls" else ["model"]
            for kind in modes:
                print(kind, item["id"], flush=True)
                row = trial(item, args, client, payload, kind, images)
                if kind != "model" and row["reward"] != int(kind == "oracle"):
                    raise ValueError(f"{item['id']} failed {kind} control")
                rows.append(row)
                elapsed += row["seconds"]
    return rows, elapsed
