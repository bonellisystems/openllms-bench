"""Hardened offline Docker workspace sandbox & upstream public AA Docker benchmark suites.

Covers three ungated upstream public Artificial Analysis / companion benchmarks:
  - gdpval_docker        (openai/gdpval: 220 real-world tasks, rubric_json weighted scoring)
  - aa_briefcase_lite    (ArtificialAnalysis/AA-Briefcase-Lite: 4 PE tasks, 63 checks.jsonl checks)
  - atlas_finance_docker (handshake-ai-research/ATLAS-Finance: 100 IB tasks, section-gated rubrics)

Security model:
  - No host bind-mounts of untrusted model workspace output.
  - Containers run offline (--network=none), --cap-drop=ALL, --security-opt=no-new-privileges,
    --pids-limit=256, bounded CPU/memory, and are force-removed on exit.
  - Output artifacts are pulled via `docker cp ... -` and inspected in-memory via tarfile,
    rejecting symlinks, hardlinks, device nodes, absolute paths, `..`, and oversized files.
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import math
import os
import posixpath
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import uuid
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from . import GAMBIT_CATALOG
from .runtime import (
    OpenAICompatClient,
    download_cached,
    judge_rubric_criteria,
    redact_secrets,
    row_telemetry,
    run_parallel,
    summarize_rows,
)


class DeliverableArchiveError(ValueError):
    """Raised when candidate-created /workspace/output violates size, path, or archive safety caps."""

WORKSPACE_DOCKERFILE = """FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \\
    bash coreutils ffmpeg poppler-utils libreoffice-core libreoffice-calc \\
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \\
    numpy==2.2.3 pandas==2.2.3 scipy==1.15.2 openpyxl==3.1.5 \\
    python-pptx==1.0.2 python-docx==1.2.0 pypdf==5.3.1 \\
    reportlab==4.3.1 matplotlib==3.10.0 pillow==11.1.0
RUN useradd -m -u 10001 -s /bin/bash sandbox \\
    && mkdir -p /workspace/input /workspace/output \\
    && chown -R 10001:10001 /workspace
WORKDIR /workspace
ENV OPENBLAS_NUM_THREADS=1 HOME=/tmp PYTHONDONTWRITEBYTECODE=1
"""
WORKSPACE_IMAGE_TAG = f"openllms-aa-workspace-{hashlib.sha256(WORKSPACE_DOCKERFILE.encode('utf-8')).hexdigest()[:12]}"

GDPVAL_PARQUET_URL = "https://huggingface.co/datasets/openai/gdpval/resolve/main/data/train-00000-of-00001.parquet"
BRIEFCASE_BASE_URL = "https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite/resolve/main"
ATLAS_BASE_URL = "https://huggingface.co/datasets/handshake-ai-research/ATLAS-Finance/resolve/main"
ATLAS_ENV_PACKS: dict[int, str] = {
    1: "env-packs/env01_ashcombe-partners.zip",
    2: "env-packs/env02_kestrel.zip",
    3: "env-packs/env03_alderwick.zip",
    4: "env-packs/env04_lydiancrest.zip",
    5: "env-packs/env05_rowansterne.zip",
    6: "env-packs/env06_mistralbridge.zip",
    7: "env-packs/env07_calderrowe.zip",
    8: "env-packs/env08_montfortkeene.zip",
    9: "env-packs/env09_rookhaven.zip",
    10: "env-packs/env10_keelstone.zip",
    11: "env-packs/env11_haldenbrooke.zip",
    12: "env-packs/env12_selwynhart.zip",
    13: "env-packs/env13_corvanreed.zip",
}

_MAX_TAR_BYTES = 128 * 1024 * 1024
_MAX_TAR_MEMBERS = 2048
_MAX_TAR_REGULAR_FILES = 256
_MAX_TAR_NAME_BYTES = 128 * 1024
_MAX_SINGLE_FILE_BYTES = 64 * 1024 * 1024
_MAX_TASK_STAGE_BYTES = 192 * 1024 * 1024
_MAX_GDPVAL_PARQUET_BYTES = 256 * 1024 * 1024
_MAX_META_JSONL_BYTES = 32 * 1024 * 1024
_MAX_ATLAS_ENV_ZIP_BYTES = 512 * 1024 * 1024
_MAX_OUTPUT_FILES = 64
_MAX_EXTRACT_DEADLINE_S = 90.0
_MAX_ZIP_DOC_BYTES = 64 * 1024 * 1024
_MAX_BUNDLE_CHARS = 60_000
_MAX_FILE_TEXT_CHARS = 18_000
_MAX_XLSX_TEXT_CHARS = 45_000
_MAX_SHELL_CMD_BYTES = 262_144
_MAX_SHELL_STDOUT_BYTES = 65_536
_MAX_SHELL_STDERR_BYTES = 16_384
_SAFE_SUBPROC_ENV_KEYS = (
    "PATH", "SYSTEMROOT", "COMSPEC", "WINDIR",
    "TEMP", "TMP", "HOME", "USERPROFILE", "LANG", "LC_ALL",
)
_ALLOWED_ASSET_HOSTS = frozenset({
    "huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
})
_MEDIA_EXTS = frozenset({".mp4", ".webm", ".wav", ".mp3", ".mov", ".m4a"})
_RECALC_XLSX_SCRIPT = (
    "import json, os, shutil, subprocess, tempfile, time, zipfile\n"
    "root = os.path.realpath('/workspace/output')\n"
    "deadline = time.monotonic() + 60.0\n"
    "seen_set = set()\n"
    "seen = []\n"
    "overflow = False\n"
    "walk_count = 0\n"
    "for cur, dirs, files in os.walk('/workspace/output', followlinks=False):\n"
    "    dirs.sort()\n"
    "    for fn in sorted(files):\n"
    "        walk_count += 1\n"
    "        if walk_count > 512:\n"
    "            overflow = True\n"
    "            break\n"
    "        if not fn.lower().endswith('.xlsx'):\n"
    "            continue\n"
    "        p = os.path.join(cur, fn)\n"
    "        if os.path.islink(p):\n"
    "            continue\n"
    "        rp = os.path.realpath(p)\n"
    "        if rp not in seen_set and rp.startswith(root + os.sep) and os.path.isfile(rp):\n"
    "            seen_set.add(rp)\n"
    "            if len(seen) < 10:\n"
    "                seen.append(rp)\n"
    "            else:\n"
    "                overflow = True\n"
    "    if overflow:\n"
    "        break\n"
    "_RECALC_XCU = (\n"
    "    '<?xml version=\"1.0\" encoding=\"UTF-8\"?>'\n"
    "    '<oor:items xmlns:oor=\"http://openoffice.org/2001/registry\" xmlns:xs=\"http://www.w3.org/2001/XMLSchema\">'\n"
    "    '<item oor:path=\"/org.openoffice.Office.Calc/Formula/Load\">'\n"
    "    '<prop oor:name=\"OOXMLRecalcMode\" oor:op=\"fuse\"><value>0</value></prop>'\n"
    "    '<prop oor:name=\"ODFRecalcMode\" oor:op=\"fuse\"><value>0</value></prop>'\n"
    "    '</item></oor:items>'\n"
    ")\n"
    "ok_list = []\n"
    "fail_list = []\n"
    "for p in seen:\n"
    "    rel = os.path.relpath(p, root).replace(os.sep, '/')\n"
    "    rem = deadline - time.monotonic()\n"
    "    if rem <= 1.0 or os.path.islink(p) or not zipfile.is_zipfile(p):\n"
    "        fail_list.append(rel)\n"
    "        continue\n"
    "    with tempfile.TemporaryDirectory(prefix='openllms_recalc_') as td:\n"
    "        base = os.path.basename(p)\n"
    "        home_d = os.path.join(td, 'home')\n"
    "        user_d = os.path.join(home_d, 'user')\n"
    "        out_d = os.path.join(td, 'out')\n"
    "        os.makedirs(user_d, exist_ok=True)\n"
    "        os.makedirs(out_d, exist_ok=True)\n"
    "        with open(os.path.join(user_d, 'registrymodifications.xcu'), 'w', encoding='utf-8') as xf:\n"
    "            xf.write(_RECALC_XCU)\n"
    "        env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': home_d}\n"
    "        try:\n"
    "            r = subprocess.run(['soffice', '--headless', '--nologo', '--nofirststartwizard', f'-env:UserInstallation=file://{home_d}', '--convert-to', 'xlsx', '--outdir', out_d, p], "
    "env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=min(30.0, rem), check=False)\n"
    "        except subprocess.TimeoutExpired:\n"
    "            fail_list.append(rel)\n"
    "            continue\n"
    "        cand = os.path.join(out_d, os.path.splitext(base)[0] + '.xlsx')\n"
    "        if r.returncode == 0 and os.path.isfile(cand) and os.path.getsize(cand) > 0 and zipfile.is_zipfile(cand):\n"
    "            if (not os.path.islink(p)) and os.path.realpath(p).startswith(root + os.sep):\n"
    "                tmp_dst = None\n"
    "                try:\n"
    "                    with tempfile.NamedTemporaryFile(dir=os.path.dirname(p) or '.', prefix='.recalc_', suffix='.tmp', delete=False) as tf:\n"
    "                        tmp_dst = tf.name\n"
    "                        with open(cand, 'rb') as sf:\n"
    "                            shutil.copyfileobj(sf, tf)\n"
    "                    os.replace(tmp_dst, p)\n"
    "                    tmp_dst = None\n"
    "                    ok_list.append(rel)\n"
    "                except OSError:\n"
    "                    fail_list.append(rel)\n"
    "                finally:\n"
    "                    if tmp_dst:\n"
    "                        try:\n"
    "                            os.unlink(tmp_dst)\n"
    "                        except OSError:\n"
    "                            pass\n"
    "            else:\n"
    "                fail_list.append(rel)\n"
    "        else:\n"
    "            fail_list.append(rel)\n"
    "print(json.dumps({'recalculated': ok_list, 'failed': fail_list, 'overflow': overflow})[:16384])\n"
)
_SHELL_WRAPPER = (
    'cmd_f=$(mktemp /tmp/openllms_cmd.XXXXXX) || exit 1; '
    'out_f=$(mktemp /tmp/openllms_ws.XXXXXX) || { rm -f "$cmd_f"; exit 1; }; '
    'trap \'rm -f "$cmd_f" "$out_f"\' EXIT; '
    'head -c 262145 > "$cmd_f"; '
    'csz=$(wc -c < "$cmd_f" 2>/dev/null | tr -d " \\t\\r\\n"); '
    'if [ "${csz:-0}" -gt 262144 ]; then printf "Command exceeds 256 KiB limit\\n"; exit 2; fi; '
    'timeout -k 2 "$1" bash "$cmd_f" > "$out_f" 2>&1; '
    'rc=$?; '
    'head -c 65536 "$out_f"; '
    'sz=$(wc -c < "$out_f" 2>/dev/null | tr -d " \\t\\r\\n"); '
    'if [ "${sz:-0}" -gt 65536 ]; then printf "\\n[output truncated: %s bytes total]\\n" "$sz"; fi; '
    'exit "$rc"'
)

WORKSPACE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Execute a bash command inside /workspace (offline Linux container with Python, pandas, openpyxl, python-pptx, python-docx, pypdf, reportlab, scipy, matplotlib, pillow, ffmpeg). Input files are in /workspace/input. Save final deliverables in /workspace/output.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_outputs",
            "description": "List regular files currently saved inside /workspace/output with byte sizes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _check_docker() -> tuple[bool, str]:
    try:
        from mac_enterprise import check_docker_daemon
    except ImportError:
        from benchmarks.mac_enterprise import check_docker_daemon
    return check_docker_daemon()


def _safe_rel_posix(raw_path: str) -> str | None:
    """Validate and normalize a relative POSIX path, rejecting absolute paths, drives, NTFS ADS colons, `..`, and NUL."""
    s = str(raw_path or "").replace("\\", "/").strip()
    if not s or "\x00" in s:
        return None
    if s.startswith("/") or re.match(r"^[A-Za-z]:", s):
        return None
    parts = [p for p in s.split("/") if p and p != "."]
    if not parts or any(p == ".." or ":" in p for p in parts):
        return None
    norm = posixpath.normpath("/".join(parts))
    if norm in ("", ".") or norm.startswith("/") or norm.startswith(".."):
        return None
    return norm


def _read_zip_member_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> bytes:
    """Read a zip entry in 64 KiB chunks enforcing real decompressed byte caps."""
    if max_bytes < 0:
        raise ValueError("Zip extraction limit exceeded")
    chunks: list[bytes] = []
    total = 0
    with zf.open(info, "r") as fh:
        while True:
            step = min(65_536, (max_bytes - total) + 1)
            buf = fh.read(step)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise ValueError(f"Zip entry {info.filename!r} exceeds real decompressed byte limit ({max_bytes} bytes)")
            chunks.append(buf)
    return b"".join(chunks)


def _check_host_doc_parsers() -> None:
    missing: list[str] = []
    for mod in ("openpyxl", "pptx", "docx", "pypdf"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(
            f"Missing required host document parser package(s) in current Python environment: {missing}. "
            "Install with: uv pip install openpyxl python-pptx python-docx pypdf"
        )


def _validate_zip_bytes(data: bytes, *, max_total_bytes: int = _MAX_ZIP_DOC_BYTES) -> None:
    """Validate untrusted OOXML (.xlsx/.pptx/.docx) archives against traversal, symlinks, and zip bombs."""
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        members = _safe_zip_members(zf, max_total_bytes=max_total_bytes, reject_symlinks=True)
        used = 0
        for info in members:
            rem = max_total_bytes - used
            payload = _read_zip_member_bounded(zf, info, rem)
            used += len(payload)


def _safe_zip_members(
    zf: zipfile.ZipFile,
    *,
    max_total_bytes: int = 256 * 1024 * 1024,
    reject_symlinks: bool = False,
) -> list[zipfile.ZipInfo]:
    """Return validated regular ZipInfo entries, rejecting path traversal, symlinks, and zip bombs."""
    total = 0
    out: list[zipfile.ZipInfo] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        # Unix symlink bit check (0o120000)
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            if reject_symlinks:
                raise ValueError(f"Symlink entry disallowed in archive: {info.filename!r}")
            continue
        rel = _safe_rel_posix(info.filename)
        if rel is None:
            raise ValueError(f"Unsafe path in zip archive: {info.filename!r}")
        total += max(0, int(info.file_size))
        if total > max_total_bytes:
            raise ValueError(f"Zip archive exceeds extraction limit ({max_total_bytes} bytes)")
        out.append(info)
    return out


def ensure_workspace_image(tag: str = WORKSPACE_IMAGE_TAG) -> str:
    ok, info = _check_docker()
    if not ok:
        raise RuntimeError(info)
    insp = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, check=False,
    )
    if insp.returncode == 0 and insp.stdout.strip():
        return insp.stdout.strip()
    subprocess.run(
        ["docker", "build", "--provenance=false", "-q", "-t", tag, "-"],
        input=WORKSPACE_DOCKERFILE.encode("utf-8"),
        timeout=1800,
        check=True,
    )
    insp2 = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, check=True,
    )
    return insp2.stdout.strip()


def _drain_stream_capped(stream: Any, cap_bytes: int, sink: dict[str, Any]) -> None:
    chunks: list[bytes] = []
    total = 0
    overflow = False
    err_msg = ""
    try:
        while True:
            rem = (cap_bytes + 1) - total
            if rem <= 0:
                overflow = True
                break
            buf = stream.read(min(65_536, rem))
            if not buf:
                break
            if len(buf) >= rem:
                chunks.append(buf[:rem])
                total += rem
                overflow = True
                break
            chunks.append(buf)
            total += len(buf)
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            stream.close()
        except Exception:
            pass
    sink["data"] = b"".join(chunks)
    sink["overflow"] = overflow
    sink["total"] = total
    sink["error"] = err_msg
    sink["done"] = True


def _docker_cp_tar(cid: str, container_path: str, *, max_bytes: int = _MAX_TAR_BYTES, timeout_s: float = 60.0) -> bytes:
    """Copy a directory tar stream from a container with concurrent stream draining, byte cap, and deadline."""
    proc = subprocess.Popen(
        ["docker", "cp", f"{cid}:{container_path}", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    out_sink: dict[str, Any] = {"data": b"", "overflow": False, "total": 0, "error": "", "done": False}
    err_sink: dict[str, Any] = {"data": b"", "overflow": False, "total": 0, "error": "", "done": False}
    t_out = threading.Thread(target=_drain_stream_capped, args=(proc.stdout, max_bytes, out_sink), daemon=True)
    t_err = threading.Thread(target=_drain_stream_capped, args=(proc.stderr, 16_384, err_sink), daemon=True)
    t_out.start()
    t_err.start()
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.wait(timeout=5)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        raise RuntimeError(f"docker cp timed out after {timeout_s:.0f}s") from exc
    t_out.join(timeout=5)
    t_err.join(timeout=5)
    if out_sink["overflow"] or len(out_sink["data"]) > max_bytes:
        proc.kill()
        proc.wait(timeout=5)
        raise DeliverableArchiveError(f"Output directory exceeded {max_bytes // (1024 * 1024)} MiB transfer cap")
    if t_out.is_alive() or t_err.is_alive() or not out_sink["done"] or not err_sink["done"] or out_sink["error"] or err_sink["error"]:
        raise RuntimeError(f"docker cp stream incomplete ({out_sink['error'] or err_sink['error'] or 'drain timeout'})")
    if rc != 0:
        err_txt = err_sink["data"].decode("utf-8", errors="replace").strip()[:200]
        raise RuntimeError(f"docker cp failed (rc={rc}): {err_txt}")
    return out_sink["data"]


def _docker_exec_tar(
    cid: str,
    parent_dir: str,
    target_name: str,
    *,
    max_bytes: int = _MAX_TAR_BYTES,
    timeout_s: float = 60.0,
) -> bytes:
    """Stream tar from inside the container mount namespace (sees --tmpfs /workspace mounts unlike docker cp)."""
    proc = subprocess.Popen(
        ["docker", "exec", cid, "tar", "-C", parent_dir, "-cf", "-", target_name],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    out_sink: dict[str, Any] = {"data": b"", "overflow": False, "total": 0, "error": "", "done": False}
    err_sink: dict[str, Any] = {"data": b"", "overflow": False, "total": 0, "error": "", "done": False}
    t_out = threading.Thread(target=_drain_stream_capped, args=(proc.stdout, max_bytes, out_sink), daemon=True)
    t_err = threading.Thread(target=_drain_stream_capped, args=(proc.stderr, 16_384, err_sink), daemon=True)
    t_out.start()
    t_err.start()
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.wait(timeout=5)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        raise RuntimeError(f"container tar extraction timed out after {timeout_s:.0f}s") from exc
    t_out.join(timeout=5)
    t_err.join(timeout=5)
    if out_sink["overflow"] or len(out_sink["data"]) > max_bytes:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        raise DeliverableArchiveError(f"Output directory exceeded {max_bytes // (1024 * 1024)} MiB transfer cap")
    if t_out.is_alive() or t_err.is_alive() or not out_sink["done"] or not err_sink["done"] or out_sink["error"] or err_sink["error"]:
        raise RuntimeError(f"container tar stream incomplete ({out_sink['error'] or err_sink['error'] or 'drain timeout'})")
    if rc != 0:
        err_full = err_sink["data"].decode("utf-8", errors="replace").strip()
        low_e = err_full.lower()
        err_txt = err_full[:200]
        if any(tok in low_e for tok in ("no such file", "cannot stat", "permission denied", "not found")):
            raise DeliverableArchiveError(f"Output directory missing or unreadable: {err_txt}")
        raise RuntimeError(f"container tar extraction failed (rc={rc}): {err_txt}")
    return out_sink["data"]


def _extract_tar_regular_files(
    archive: bytes,
    root_name: str,
    *,
    max_single_bytes: int = _MAX_SINGLE_FILE_BYTES,
    max_members: int = _MAX_TAR_MEMBERS,
    max_regular_files: int = _MAX_TAR_REGULAR_FILES,
    max_name_bytes: int = _MAX_TAR_NAME_BYTES,
) -> list[tuple[str, bytes]]:
    """Parse a tar byte stream in-memory and return ONLY canonical unique regular files rooted under `root_name`."""
    if len(archive) > _MAX_TAR_BYTES:
        raise DeliverableArchiveError(f"Container archive exceeds {_MAX_TAR_BYTES} bytes")
    entries: list[tuple[str, bytes]] = []
    seen_paths: set[str] = set()
    member_count = 0
    total_name_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for entry in tar:
            member_count += 1
            if member_count > max_members:
                raise DeliverableArchiveError(f"Container output exceeded {max_members} tar member limit")
            raw_name = entry.name
            if "\\" in raw_name:
                raise DeliverableArchiveError(f"Non-canonical backslash in container output path: {raw_name!r}")
            rel = PurePosixPath(raw_name)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts:
                continue
            if root_name and rel.parts[0] != root_name:
                continue
            if entry.isdir():
                continue
            # Reject symlinks, hardlinks, FIFOs, and devices.
            if not entry.isfile():
                continue
            if entry.size < 0 or entry.size > max_single_bytes:
                raise DeliverableArchiveError(f"Output file {raw_name!r} exceeds per-file byte limit ({max_single_bytes})")
            sub_parts = rel.parts[1:] if root_name else rel.parts
            if not sub_parts:
                continue
            if any(p != p.strip() for p in sub_parts):
                raise DeliverableArchiveError(f"Non-canonical whitespace in container output path: {raw_name!r}")
            joined = "/".join(sub_parts)
            safe_sub = _safe_rel_posix(joined)
            if safe_sub is None or safe_sub in seen_paths:
                raise DeliverableArchiveError(f"Duplicate or unsafe container output path: {raw_name!r}")
            if len(entries) >= max_regular_files:
                raise DeliverableArchiveError(f"Container output exceeded {max_regular_files} regular file limit")
            try:
                name_bytes = len(safe_sub.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise DeliverableArchiveError(f"Non-UTF-8 container output filename: {raw_name!r}") from exc
            total_name_bytes += name_bytes
            if total_name_bytes > max_name_bytes:
                raise DeliverableArchiveError(f"Container output filenames exceeded {max_name_bytes} bytes")
            fh = tar.extractfile(entry)
            if fh is None:
                continue
            payload = fh.read(max_single_bytes + 1)
            if len(payload) > max_single_bytes:
                raise DeliverableArchiveError(f"Output file {raw_name!r} exceeded per-file read limit ({max_single_bytes})")
            seen_paths.add(safe_sub)
            entries.append((safe_sub, payload))
    return entries


def extract_readable_text(
    rel_name: str,
    data: bytes,
    *,
    max_chars: int | None = None,
    recalc_verified: bool = True,
) -> str:
    """Extract readable text/formulas/slides from common deliverable formats for rubric judging."""
    ext = Path(rel_name).suffix.lower()
    eff_chars = (_MAX_XLSX_TEXT_CHARS if ext in (".xlsx", ".xlsm") else _MAX_FILE_TEXT_CHARS) if max_chars is None else int(max_chars)
    trunc_marker = "\n[...truncated...]"
    if ext in (".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".tex", ".srt", ".html", ".xml", ".py", ".sql", ".yaml", ".yml"):
        txt = data.decode("utf-8", errors="replace")
        if len(txt) > eff_chars:
            keep = max(0, eff_chars - len(trunc_marker))
            return txt[:keep] + trunc_marker
        return txt
    if ext in (".xlsx", ".xlsm"):
        try:
            _validate_zip_bytes(data)
            import openpyxl
            from openpyxl.utils import get_column_letter

            trust_cached = bool(recalc_verified) and ext == ".xlsx"
            wb_f = openpyxl.load_workbook(io.BytesIO(data), data_only=False, read_only=True)
            wb_v = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True) if trust_cached else None
            parts: list[str] = []
            used_chars = 0
            truncated = False
            if not trust_cached:
                note = "[NOTE: workbook not recalculated by LibreOffice; formula cached values omitted — formulas only]"
                parts.append(note)
                used_chars += len(note) + 1
            try:
                if len(wb_f.worksheets) > 16:
                    truncated = True
                for ws_f in wb_f.worksheets[:16]:
                    sname = ws_f.title
                    ws_v = (wb_v[sname] if sname in wb_v.sheetnames else None) if wb_v is not None else None
                    if ws_v is not None and not hasattr(ws_v, "iter_rows"):
                        ws_v = None
                    if (getattr(ws_f, "max_row", 0) or 0) > 150 or (getattr(ws_f, "max_column", 0) or 0) > 48:
                        truncated = True
                    hdr = f"[Sheet: {sname}]"
                    parts.append(hdr)
                    used_chars += len(hdr) + 1
                    rows_f = ws_f.iter_rows(max_row=150, max_col=48, values_only=False)
                    rows_v = ws_v.iter_rows(max_row=150, max_col=48, values_only=True) if ws_v is not None else ()
                    for r_idx, (row_f, row_v) in enumerate(itertools.zip_longest(rows_f, rows_v, fillvalue=()), start=1):
                        if not row_f:
                            continue
                        cells: list[str] = []
                        for c_idx, cell_f in enumerate(row_f):
                            fv = getattr(cell_f, "value", cell_f)
                            if hasattr(fv, "text") and isinstance(fv.text, str):
                                fv = fv.text
                            is_formula = getattr(cell_f, "data_type", None) == "f"
                            vv = row_v[c_idx] if (row_v and c_idx < len(row_v)) else None
                            if fv is None and vv is None:
                                continue
                            ref = f"{get_column_letter(c_idx + 1)}{r_idx}"
                            if is_formula:
                                if trust_cached:
                                    cells.append(f"{ref}:{fv} => {vv}")
                                else:
                                    cells.append(f"{ref}:{fv}")
                            else:
                                disp_v = fv if fv is not None else vv
                                if isinstance(disp_v, str) and (disp_v.startswith("=") or "|" in disp_v or "=>" in disp_v):
                                    cells.append(f"{ref}:{json.dumps(disp_v, ensure_ascii=False)} [literal]")
                                else:
                                    cells.append(f"{ref}:{disp_v}")
                        if cells:
                            line = f"R{r_idx}: " + " | ".join(cells)
                            parts.append(line)
                            used_chars += len(line) + 1
                            if used_chars >= eff_chars:
                                truncated = True
                                break
                    if truncated and used_chars >= eff_chars:
                        break
            finally:
                wb_f.close()
                if wb_v is not None:
                    wb_v.close()
            txt = "\n".join(parts)
            if truncated or len(txt) > eff_chars:
                keep = max(0, eff_chars - len(trunc_marker))
                return txt[:keep] + trunc_marker
            return txt
        except ImportError:
            raise
        except Exception as exc:
            return f"[XLSX parse error: {type(exc).__name__}] ({len(data)} bytes)"
    if ext == ".pptx":
        try:
            _validate_zip_bytes(data)
            from pptx import Presentation

            prs = Presentation(io.BytesIO(data))
            parts = []
            used_chars = 0
            truncated = False

            def _walk_shapes(shapes: Any, sink: list[str]) -> None:
                for shp in shapes:
                    if getattr(shp, "has_text_frame", False):
                        t = shp.text_frame.text.strip()
                        if t:
                            sink.append(t)
                    if getattr(shp, "has_table", False):
                        for row in shp.table.rows:
                            sink.append(" | ".join(c.text.strip() for c in row.cells))
                    sub = getattr(shp, "shapes", None)
                    if sub is not None:
                        _walk_shapes(sub, sink)

            for idx, slide in enumerate(prs.slides, start=1):
                s_lines = [f"[Slide {idx}]"]
                _walk_shapes(slide.shapes, s_lines)
                chunk = "\n".join(s_lines)
                parts.append(chunk)
                used_chars += len(chunk) + 2
                if used_chars >= eff_chars:
                    truncated = True
                    break
            txt = "\n\n".join(parts)
            if truncated or len(txt) > eff_chars:
                keep = max(0, eff_chars - len(trunc_marker))
                return txt[:keep] + trunc_marker
            return txt
        except ImportError:
            raise
        except Exception as exc:
            return f"[PPTX parse error: {type(exc).__name__}] ({len(data)} bytes)"
    if ext == ".docx":
        try:
            _validate_zip_bytes(data)
            from docx import Document

            doc = Document(io.BytesIO(data))
            lines: list[str] = []
            used_chars = 0
            truncated = False
            for p in doc.paragraphs:
                if p.text.strip():
                    lines.append(p.text)
                    used_chars += len(p.text) + 1
                    if used_chars >= eff_chars:
                        truncated = True
                        break
            if not truncated:
                for tbl in doc.tables:
                    for row in tbl.rows:
                        ln = " | ".join(c.text.strip() for c in row.cells)
                        lines.append(ln)
                        used_chars += len(ln) + 1
                        if used_chars >= eff_chars:
                            truncated = True
                            break
                    if truncated:
                        break
            txt = "\n".join(lines)
            if truncated or len(txt) > eff_chars:
                keep = max(0, eff_chars - len(trunc_marker))
                return txt[:keep] + trunc_marker
            return txt
        except ImportError:
            raise
        except Exception as exc:
            return f"[DOCX parse error: {type(exc).__name__}] ({len(data)} bytes)"
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            pages: list[str] = []
            used_chars = 0
            truncated = len(reader.pages) > 40
            for i, pg in enumerate(reader.pages[:40]):
                chunk = f"[Page {i + 1}]\n{pg.extract_text() or ''}"
                pages.append(chunk)
                used_chars += len(chunk) + 1
                if used_chars >= eff_chars:
                    truncated = True
                    break
            txt = "\n".join(pages)
            if truncated or len(txt) > eff_chars:
                keep = max(0, eff_chars - len(trunc_marker))
                return txt[:keep] + trunc_marker
            return txt
        except ImportError:
            raise
        except Exception as exc:
            return f"[PDF parse error: {type(exc).__name__}] ({len(data)} bytes)"
    return f"[Binary file {rel_name}: {len(data)} bytes, sha256={hashlib.sha256(data).hexdigest()[:12]}]"


_BINARY_DOC_EXTS = frozenset({".xlsx", ".xlsm", ".pptx", ".docx", ".pdf"})
_HOST_PARSE_WORKER = (
    "import pathlib, sys\n"
    "try:\n"
    "    import resource\n"
    "    lim = 1536 * 1024 * 1024\n"
    "    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))\n"
    "except Exception:\n"
    "    pass\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from benchmarks.suites.docker_sandbox import extract_readable_text\n"
    "p = pathlib.Path(sys.argv[2])\n"
    "recalc_ok = sys.argv[5] == '1'\n"
    "out = extract_readable_text(sys.argv[3], p.read_bytes(), max_chars=int(sys.argv[4]), recalc_verified=recalc_ok)\n"
    "sys.stdout.buffer.write(out.encode('utf-8', errors='replace'))\n"
)


def _scrubbed_parser_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in _SAFE_SUBPROC_ENV_KEYS if k in os.environ}
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _extract_readable_text_isolated_status(
    rel_name: str,
    data: bytes,
    *,
    max_chars: int,
    timeout_s: float = 20.0,
    recalc_verified: bool = True,
) -> tuple[str, str]:
    """Run binary document extraction in an isolated UTF-8 scrubbed child process, returning (text, status)."""
    ext = Path(rel_name).suffix.lower()
    if ext not in _BINARY_DOC_EXTS:
        txt = extract_readable_text(rel_name, data, max_chars=max_chars, recalc_verified=recalc_verified)
        return txt, ("truncated" if "[...truncated...]" in txt else "ok")
    repo_root = str(Path(__file__).resolve().parents[2])
    cap_bytes = max(4096, max_chars * 4 + 1024)
    with tempfile.TemporaryDirectory(prefix="openllms-doc-", ignore_cleanup_errors=True) as td:
        fp = Path(td) / ("doc" + ext)
        fp.write_bytes(data)
        proc = subprocess.Popen(
            [
                sys.executable, "-B", "-I", "-X", "utf8", "-c", _HOST_PARSE_WORKER,
                repo_root, str(fp), rel_name, str(max_chars), "1" if recalc_verified else "0",
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=_scrubbed_parser_env(),
        )
        assert proc.stdout is not None
        out_sink: dict[str, Any] = {"data": b"", "overflow": False, "total": 0, "error": "", "done": False}
        t_out = threading.Thread(target=_drain_stream_capped, args=(proc.stdout, cap_bytes, out_sink), daemon=True)
        t_out.start()
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            t_out.join(timeout=2)
            return f"[{ext.lstrip('.').upper()} parse timed out after {timeout_s:.0f}s]", "timeout"
        t_out.join(timeout=5)
        if t_out.is_alive() or not out_sink["done"] or out_sink["error"]:
            return f"[{ext.lstrip('.').upper()} parse worker stream error]", "worker_error"
        if rc != 0:
            return f"[{ext.lstrip('.').upper()} parse worker failed (rc={rc})]", "worker_error"
        raw_txt = out_sink["data"].decode("utf-8", errors="replace")
        if re.match(r"^\[(?:XLSX|PPTX|DOCX|PDF) parse error:", raw_txt):
            return raw_txt, "parse_error"
        trunc_marker = "\n[...truncated...]"
        if len(raw_txt) > max_chars:
            keep = max(0, max_chars - len(trunc_marker))
            return raw_txt[:keep] + trunc_marker, "truncated"
        return raw_txt, ("truncated" if "[...truncated...]" in raw_txt else "ok")


def _extract_readable_text_isolated(
    rel_name: str,
    data: bytes,
    *,
    max_chars: int,
    timeout_s: float = 20.0,
    recalc_verified: bool = True,
) -> str:
    txt, _st = _extract_readable_text_isolated_status(
        rel_name, data, max_chars=max_chars, timeout_s=timeout_s, recalc_verified=recalc_verified
    )
    return txt


class DockerWorkspace:
    """Isolated offline Docker container for multi-turn agentic document/code deliverables."""

    def __init__(self, image: str, *, memory: str = "4g", cpus: str = "2", lifetime_s: int = 7200) -> None:
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.lifetime_s = max(600, int(lifetime_s))
        self.name = f"openllms-ws-{uuid.uuid4().hex[:12]}"
        self.cid = ""
        self.last_malformed_files: set[str] = set()
        self._keep_pid = ""

    def __enter__(self) -> DockerWorkspace:
        lbl_args = ["--label", f"openllms.run_id={os.environ['OPENLLMS_RUN_ID']}"] if os.environ.get("OPENLLMS_RUN_ID") else []
        try:
            proc = subprocess.run(
                [
                    "docker", "run", "-d", "--rm", "--init", "--name", self.name,
                    "--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                    "--pids-limit=256", "--user", "10001:10001", "--read-only",
                    "--tmpfs", "/tmp:rw,nosuid,uid=10001,gid=10001,size=512m",
                    "--tmpfs", "/workspace:rw,nosuid,uid=10001,gid=10001,size=1024m",
                    f"--memory={self.memory}", f"--cpus={self.cpus}",
                    *lbl_args,
                    "--entrypoint=sleep", self.image, str(self.lifetime_s),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=True,
            )
            self.cid = proc.stdout.strip()
            subprocess.run(
                ["docker", "exec", self.cid, "mkdir", "-p", "/workspace/input", "/workspace/output"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=True,
            )
            kp = subprocess.run(
                [
                    "docker", "exec", self.cid, "sh", "-c",
                    'for p in /proc/[0-9]*; do pid=${p#/proc/}; [ "$pid" = "1" ] && continue; '
                    'if [ "$(cat "$p/comm" 2>/dev/null)" = "sleep" ]; then echo "$pid"; break; fi; done',
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False,
            )
            cand_pid = (kp.stdout or "").strip() if hasattr(kp, "stdout") else ""
            if cand_pid.isdigit():
                self._keep_pid = cand_pid
            elif self.cid:
                raise RuntimeError("Failed to determine container keepalive PID under --init")
        except BaseException:
            try:
                subprocess.run(
                    ["docker", "rm", "-f", self.name],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=False,
                )
            except Exception:
                pass
            raise
        return self

    def __exit__(self, *_: Any) -> None:
        try:
            subprocess.run(
                ["docker", "rm", "-f", self.name],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=False,
            )
        except Exception:
            pass

    def stage_files(self, files: list[tuple[str, bytes]], dest_root: str = "/workspace/input") -> None:
        """Stream regular files into container via tar-over-stdin (no host bind-mount, duplicate/conflict guarded)."""
        buf = io.BytesIO()
        seen_paths: set[str] = set()
        seen_dirs: set[str] = set()
        with tarfile.open(fileobj=buf, mode="w:") as tar:
            for rel_name, payload in files:
                clean = _safe_rel_posix(rel_name)
                if clean is None:
                    raise ValueError(f"Unsafe staging path: {rel_name!r}")
                if clean in seen_paths or clean in seen_dirs:
                    raise ValueError(f"Duplicate or conflicting staging path: {clean!r}")
                parts = clean.split("/")
                for i in range(1, len(parts)):
                    prefix = "/".join(parts[:i])
                    if prefix in seen_paths:
                        raise ValueError(f"File/directory staging path conflict: {clean!r} vs {prefix!r}")
                    seen_dirs.add(prefix)
                seen_paths.add(clean)
                info = tarfile.TarInfo(name=clean)
                info.size = len(payload)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(payload))
        subprocess.run(
            ["docker", "exec", self.cid, "mkdir", "-p", dest_root],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=True,
        )
        subprocess.run(
            ["docker", "exec", "-i", self.cid, "tar", "-xf", "-", "-C", dest_root],
            input=buf.getvalue(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120, check=True,
        )

    def exec_shell(self, command: str, *, timeout_s: int = 60) -> dict[str, Any]:
        if not isinstance(command, str) or "\x00" in command:
            return {"exit": 2, "output": "Invalid shell command"}
        cmd_bytes = command.encode("utf-8", errors="replace")
        if len(cmd_bytes) > _MAX_SHELL_CMD_BYTES:
            return {"exit": 2, "output": "Command exceeds 256 KiB limit"}
        sec = max(1, min(int(timeout_s), 180))
        cmd_id = uuid.uuid4().hex
        cmd = [
            "docker", "exec", "-i", "-w", "/workspace", "-e", f"OPENLLMS_CMD={cmd_id}",
            self.cid, "bash", "-c", _SHELL_WRAPPER, "_", str(sec),
        ]
        out_sink: dict[str, Any] = {"data": b"", "overflow": False, "total": 0}
        err_sink: dict[str, Any] = {"data": b"", "overflow": False, "total": 0}
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

        def _feed() -> None:
            try:
                proc.stdin.write(cmd_bytes)
                proc.stdin.close()
            except Exception:
                pass

        t_in = threading.Thread(target=_feed, daemon=True)
        t_out = threading.Thread(target=_drain_stream_capped, args=(proc.stdout, _MAX_SHELL_STDOUT_BYTES, out_sink), daemon=True)
        t_err = threading.Thread(target=_drain_stream_capped, args=(proc.stderr, _MAX_SHELL_STDERR_BYTES, err_sink), daemon=True)
        t_in.start()
        t_out.start()
        t_err.start()
        timed_out = False
        rc = 124
        try:
            rc = proc.wait(timeout=sec + 10)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait(timeout=5)
        finally:
            t_in.join(timeout=2)
            t_out.join(timeout=3)
            t_err.join(timeout=3)
            keep_case = f'1|{self._keep_pid}|"$$"|"$PPID"' if self._keep_pid else '1|"$$"|"$PPID"'
            cleanup = (
                'for p in /proc/[0-9]*; do '
                'pid=${p#/proc/}; '
                f'case "$pid" in {keep_case}) continue ;; esac; '
                'kill -9 "$pid" 2>/dev/null || true; '
                'done; true'
            )
            cp = subprocess.run(
                ["docker", "exec", self.cid, "bash", "-c", cleanup],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False,
            )
            if cp.returncode != 0:
                raise RuntimeError(f"Container process cleanup failed (rc={cp.returncode})")
        if timed_out:
            return {"exit": 124, "output": "[command timed out]"}
        out = out_sink["data"].decode("utf-8", errors="replace")
        if out_sink["overflow"]:
            out += "\n[output truncated at 64 KiB host cap]"
        if rc in (125, 126, 127) and err_sink["data"]:
            out += err_sink["data"].decode("utf-8", errors="replace")
        return {"exit": rc, "output": out}

    def list_outputs(self) -> list[dict[str, Any]]:
        res = self.exec_shell(
            "python3 -I -c \"import json,os,stat\n"
            "r='/workspace/output'\n"
            "items=[]\n"
            "for d,ds,fs in os.walk(r, followlinks=False):\n"
            "  ds.sort()\n"
            "  for f in sorted(fs):\n"
            "    fp=os.path.join(d,f)\n"
            "    try:\n"
            "      st=os.lstat(fp)\n"
            "    except OSError:\n"
            "      continue\n"
            "    if stat.S_ISREG(st.st_mode):\n"
            "      items.append({'path': os.path.relpath(fp,r).replace(os.sep,'/'), 'bytes': int(st.st_size)})\n"
            "items.sort(key=lambda x: x['path'])\n"
            "out=[]; sz=2; trunc=False\n"
            "for it in items:\n"
            "  ent=json.dumps(it)\n"
            "  if len(out)>=256 or sz+len(ent)+2>58000:\n"
            "    trunc=True; break\n"
            "  out.append(it); sz+=len(ent)+2\n"
            "print(json.dumps({'files': out, 'truncated': trunc}))\" 2>/dev/null",
            timeout_s=15,
        )
        if res.get("exit") != 0:
            return [{"path": f"[list_outputs_error exit={res.get('exit')}]", "bytes": 0}]
        try:
            raw = json.loads((res.get("output") or "").strip())
            if isinstance(raw, dict) and isinstance(raw.get("files"), list):
                out_l = [
                    {"path": clean, "bytes": int(item["bytes"])}
                    for item in raw["files"]
                    if isinstance(item, dict) and (clean := _safe_rel_posix(str(item.get("path") or ""))) is not None and isinstance(item.get("bytes"), int)
                ]
                if raw.get("truncated"):
                    out_l.append({"path": "[truncated]", "bytes": 0})
                return out_l
            if isinstance(raw, list):
                return [
                    {"path": clean, "bytes": int(item["bytes"])}
                    for item in raw
                    if isinstance(item, dict) and (clean := _safe_rel_posix(str(item.get("path") or ""))) is not None and isinstance(item.get("bytes"), int)
                ]
        except Exception:
            pass
        return []

    def recalc_spreadsheets(self) -> tuple[set[str], set[str]]:
        """Isolated in-container LibreOffice recalc for .xlsx files with internal timeout; returns (verified_ok, failed)."""
        if not self.cid:
            return set(), set()
        try:
            res = subprocess.run(
                [
                    "docker", "exec", "-w", "/tmp",
                    "-e", "HOME=/tmp/openllms_recalc_home",
                    self.cid, "timeout", "-k", "2", "65", "python3", "-I", "-c", _RECALC_XLSX_SCRIPT,
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=75, check=False,
            )
            if res.returncode == 0 and (res.stdout or "").strip():
                last_ln = res.stdout.strip().splitlines()[-1][:16_384]
                data = json.loads(last_ln)
                if isinstance(data, dict):
                    ok_s = {p for p in (_safe_rel_posix(str(x)) for x in (data.get("recalculated") or [])) if p}
                    fl_s = {p for p in (_safe_rel_posix(str(x)) for x in (data.get("failed") or [])) if p}
                    return ok_s, fl_s
        except Exception:
            pass
        return set(), set()

    def probe_media_metadata(self, rel_name: str, *, timeout_s: float = 15.0) -> str:
        """Best-effort in-container ffprobe summary with internal timeout, bounded stdout, and discarded stderr."""
        clean = _safe_rel_posix(rel_name)
        if not clean or not self.cid:
            return ""
        proc = None
        inner_to = str(max(1, int(timeout_s)))
        try:
            proc = subprocess.Popen(
                [
                    "docker", "exec", self.cid, "timeout", "-k", "2", inner_to, "ffprobe", "-v", "error",
                    "-show_entries", "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate",
                    "-of", "json", f"/workspace/output/{clean}",
                ],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            assert proc.stdout is not None
            sink: dict[str, Any] = {"data": b"", "overflow": False, "total": 0, "error": "", "done": False}
            t_out = threading.Thread(target=_drain_stream_capped, args=(proc.stdout, 4096, sink), daemon=True)
            t_out.start()
            rc = proc.wait(timeout=timeout_s)
            t_out.join(timeout=3)
            if rc == 0 and sink["done"] and not sink["error"] and sink["data"]:
                return sink["data"].decode("utf-8", errors="replace").strip()[:2000]
        except Exception:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
        return ""

    def extract_output_bundle(self, *, max_chars: int = _MAX_BUNDLE_CHARS) -> tuple[list[str], str]:
        """Safely tar /workspace/output inside mount namespace with fair multi-file JSONL & deadline caps."""
        self.last_malformed_files = set()
        recalc_ok, _recalc_failed = self.recalc_spreadsheets()
        archive = _docker_exec_tar(self.cid, "/workspace", "output", max_bytes=_MAX_TAR_BYTES, timeout_s=60.0)
        sorted_files = sorted(_extract_tar_regular_files(archive, root_name="output"), key=lambda kv: kv[0])
        # Exclude 0-byte files BEFORE allocating preview slots so empty files cannot crowd out real deliverables.
        nonempty_files = [(rel, p) for rel, p in sorted_files if len(p) > 0]
        empty_count = len(sorted_files) - len(nonempty_files)
        names = [rel for rel, _ in nonempty_files]
        if not nonempty_files:
            return [], ""
        parts: list[str] = []
        if empty_count:
            parts.append(json.dumps({"note": f"{empty_count} zero-byte file(s) ignored as empty deliverables"}, ensure_ascii=False))
        remaining_budget = max_chars - (len(parts[0]) + 1 if parts else 0)
        selected_files = nonempty_files[:_MAX_OUTPUT_FILES]
        remaining_files = len(selected_files)
        deadline = time.monotonic() + _MAX_EXTRACT_DEADLINE_S
        for rel_name, payload in selected_files:
            if remaining_budget <= 160 or time.monotonic() >= deadline:
                note = json.dumps({"note": f"{remaining_files} additional file(s) omitted due to extraction budget/deadline"}, ensure_ascii=False)
                if len(note) <= remaining_budget:
                    parts.append(note)
                break
            share = max(256, remaining_budget // max(1, remaining_files))
            body_budget = max(128, min(share, remaining_budget) - 96 - len(rel_name))
            rem_t = max(2.0, min(20.0, deadline - time.monotonic()))
            ext = Path(rel_name).suffix.lower()
            malformed = False
            if ext in _MEDIA_EXTS:
                meta = self.probe_media_metadata(rel_name, timeout_s=min(15.0, rem_t))
                body = f"[Media file sha256={hashlib.sha256(payload).hexdigest()[:12]}]"
                if meta:
                    body += f" ffprobe={json.dumps(meta)}"
            else:
                body, b_status = _extract_readable_text_isolated_status(
                    rel_name, payload, max_chars=body_budget, timeout_s=rem_t,
                    recalc_verified=(rel_name in recalc_ok),
                )
                if b_status in ("worker_error", "timeout"):
                    raise RuntimeError(f"Host extraction infrastructure failure on {rel_name!r}: {b_status}")
                if b_status == "parse_error":
                    malformed = True
                    self.last_malformed_files.add(rel_name)
                    body = f"[MALFORMED_DELIVERABLE_UNREADABLE] {body}"
            # Trim `body` BEFORE json.dumps so every emitted line stays valid JSONL (never mid-JSON cut).
            rec_obj: dict[str, Any] = {"file": rel_name, "bytes": len(payload), "content": body}
            if malformed:
                rec_obj["status"] = "malformed"
            chunk = json.dumps(rec_obj, ensure_ascii=False)
            max_line = min(remaining_budget, max(256, share))
            if len(chunk) > max_line:
                suffix = "\n[...truncated...]"
                # Binary-search largest prefix of `body` whose JSON-serialized record fits within `remaining_budget`.
                lo, hi = 0, len(body)
                best_chunk = ""
                while lo <= hi:
                    mid = (lo + hi) // 2
                    rec_try = dict(rec_obj, content=(body[:mid] + suffix) if mid < len(body) else body)
                    cand_s = json.dumps(rec_try, ensure_ascii=False)
                    if len(cand_s) <= max_line:
                        best_chunk = cand_s
                        lo = mid + 1
                    else:
                        hi = mid - 1
                chunk = best_chunk
            if chunk and len(chunk) + 1 <= remaining_budget:
                parts.append(chunk)
                remaining_budget -= len(chunk) + 1
            elif chunk and len(chunk) <= remaining_budget:
                parts.append(chunk)
                remaining_budget = 0
            remaining_files -= 1
        if len(nonempty_files) > _MAX_OUTPUT_FILES:
            tail_n = json.dumps({"note": f"{len(nonempty_files) - _MAX_OUTPUT_FILES} more output file(s) beyond {_MAX_OUTPUT_FILES}-file preview cap"}, ensure_ascii=False)
            if len(tail_n) <= remaining_budget:
                parts.append(tail_n)
        return names, "\n".join(parts)


def run_docker_workspace_agent(
    client: OpenAICompatClient,
    ws: DockerWorkspace,
    system_prompt: str,
    user_prompt: str,
    *,
    max_turns: int = 16,
) -> tuple[dict[str, Any], list[str], str]:
    def _dispatch(name: str, args: dict[str, Any]) -> str:
        if name == "shell":
            cmd_str = args.get("command")
            if not isinstance(cmd_str, str):
                return json.dumps({"error": "command must be a string"})
            return json.dumps(ws.exec_shell(cmd_str, timeout_s=60))
        if name == "list_outputs":
            return json.dumps({"files": ws.list_outputs()})
        return json.dumps({"error": f"Unknown tool: {name}"})

    loop_res = client.run_tool_loop(
        system_prompt,
        user_prompt,
        WORKSPACE_TOOLS,
        _dispatch,
        max_turns=max_turns,
        max_tokens=client.effective_max_tokens(4096),
    )
    try:
        out_names, bundle = ws.extract_output_bundle()
    except Exception as exc:
        # Preserve completed tool-loop telemetry & leak counts even when archive extraction rejects outputs.
        setattr(exc, "loop_res", loop_res)
        raise
    return loop_res, out_names, bundle


def _strict_finite_weight(val: Any, *, default: float | None = None) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError("Missing rubric weight")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid rubric weight: {val!r}")
    fw = float(val)
    if not math.isfinite(fw):
        raise ValueError(f"Non-finite rubric weight: {val!r}")
    return fw


def _validate_judge_flags(flags: Any, expected_len: int) -> list[bool]:
    if not isinstance(flags, list) or len(flags) != expected_len or any(type(f) is not bool for f in flags):
        raise RuntimeError(f"Judge returned invalid verdicts (expected {expected_len} literal booleans)")
    return flags


def _assert_distinct_judge(client: OpenAICompatClient, judge_client: OpenAICompatClient | None, suite_name: str) -> None:
    if judge_client is None:
        raise RuntimeError(f"{suite_name} requires a configured separate judge model (--judge-model / --judge-provider).")
    c_model = str(getattr(client, "model", "") or "").strip().lower()
    j_model = str(getattr(judge_client, "model", "") or "").strip().lower()
    if not c_model or not j_model:
        raise ValueError(f"{suite_name} requires non-empty candidate and judge model identifiers.")
    if judge_client is client or c_model == j_model:
        raise ValueError(f"{suite_name} forbids self-judging (judge model cannot match candidate model).")


def _format_candidate_bundle(out_names: list[str], bundle: str, final_text: str, *, header_note: str = "", max_total: int = _MAX_BUNDLE_CHARS + 10_000) -> str:
    preview = out_names[:40]
    head = json.dumps({
        "host_header_note": header_note,
        "output_file_count": len(out_names),
        "output_files_preview": preview,
        "omitted_file_names": max(0, len(out_names) - 40),
    }, ensure_ascii=False)
    tail = json.dumps({"unverified_assistant_final_message": str(final_text or "")[:4000]}, ensure_ascii=False)
    mid_cap = max(512, max_total - len(head) - len(tail) - 48)
    if len(bundle) <= mid_cap:
        trimmed_bundle = bundle
    else:
        kept: list[str] = []
        used = 0
        marker = "\n[...truncated...]"
        for ln in bundle.splitlines():
            if not ln.strip():
                continue
            sep = 1 if kept else 0
            if used + sep + len(ln) <= mid_cap:
                kept.append(ln)
                used += sep + len(ln)
                continue
            rem = mid_cap - used - sep
            if rem <= 64:
                break
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and isinstance(obj.get("content"), str):
                    shell = json.dumps({**obj, "content": marker}, ensure_ascii=False)
                    budget = rem - len(shell)
                    if budget > 0:
                        # Shrink content iteratively until JSON-escaped serialization fits rem.
                        raw_c = obj["content"][:budget]
                        while raw_c:
                            cand = json.dumps({**obj, "content": raw_c + marker}, ensure_ascii=False)
                            if len(cand) <= rem:
                                kept.append(cand)
                                used += sep + len(cand)
                                break
                            raw_c = raw_c[: max(0, len(raw_c) - max(16, len(cand) - rem))]
                        else:
                            if len(shell) <= rem:
                                kept.append(shell)
                                used += sep + len(shell)
            except ValueError:
                pass
            break
        trimmed_bundle = "\n".join(kept)
    return f"HOST_METADATA={head}\nEXTRACTED_FILES_JSONL:\n{trimmed_bundle}\nASSISTANT_CLAIM={tail}"


def _normalize_atlas_sections(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(sections, list):
        raise ValueError("ATLAS rubric sections must be a list")
    norm: list[dict[str, Any]] = []
    for sec in sections:
        if not isinstance(sec, dict):
            raise ValueError("ATLAS rubric section must be an object")
        raw_gates = sec.get("gates")
        raw_crits = sec.get("criteria")
        if raw_gates is not None and not isinstance(raw_gates, list):
            raise ValueError("ATLAS section 'gates' must be a list")
        if raw_crits is not None and not isinstance(raw_crits, list):
            raise ValueError("ATLAS section 'criteria' must be a list")
        gates: list[dict[str, Any]] = []
        for g in (raw_gates or []):
            if isinstance(g, dict):
                gates.append(g)
            elif isinstance(g, str):
                gates.append({"criterion": g})
            else:
                raise ValueError(f"Invalid ATLAS gate entry: {type(g).__name__}")
        crits: list[dict[str, Any]] = []
        for c in (raw_crits or []):
            if isinstance(c, dict):
                crits.append(c)
            elif isinstance(c, str):
                crits.append({"criterion": c, "weight": 1.0})
            else:
                raise ValueError(f"Invalid ATLAS criterion entry: {type(c).__name__}")
        norm.append({"name": str(sec.get("name") or "section"), "gates": gates, "criteria": crits})
    return norm


def _score_gdpval_raw(rubrics: list[dict[str, Any]], met_flags: list[bool]) -> float:
    if len(rubrics) != len(met_flags):
        raise ValueError("Rubric and verdict lengths must match")
    if any(type(m) is not bool for m in met_flags):
        raise ValueError("Verdicts must be literal booleans")
    weights = [_strict_finite_weight(r.get("score"), default=0.0) for r in rubrics]
    max_pos = sum(w for w in weights if w > 0.0)
    if not math.isfinite(max_pos) or max_pos <= 0.0:
        raise ValueError("GDPval rubric has no positive weight denominator")
    earned = sum(w for w, met in zip(weights, met_flags, strict=True) if met)
    if not math.isfinite(earned):
        raise ValueError("Non-finite GDPval score sum")
    return max(0.0, min(1.0, earned / max_pos))


def score_gdpval_rubrics(rubrics: list[dict[str, Any]], met_flags: list[bool]) -> float:
    """Weighted clipped score max(0, earned / sum_positive) matching GDPval rubric_json schema."""
    return round(_score_gdpval_raw(rubrics, met_flags), 4)


def _score_atlas_raw(sections: list[dict[str, Any]], met_flags: list[bool]) -> tuple[float, list[str]]:
    norm_secs = _normalize_atlas_sections(sections)
    flat_expected = sum(len(s["gates"]) + len(s["criteria"]) for s in norm_secs)
    if flat_expected != len(met_flags):
        raise ValueError(f"Expected {flat_expected} flags for ATLAS rubric, got {len(met_flags)}")
    if any(type(m) is not bool for m in met_flags):
        raise ValueError("Verdicts must be literal booleans")
    pos = 0
    total_w = 0.0
    earned_w = 0.0
    failed_gates: list[str] = []
    for sec in norm_secs:
        gates = sec["gates"]
        crits = sec["criteria"]
        g_flags = met_flags[pos : pos + len(gates)]
        pos += len(gates)
        c_flags = met_flags[pos : pos + len(crits)]
        pos += len(crits)
        gates_ok = all(g_flags)
        if not gates_ok:
            failed_gates.append(sec["name"])
        for c, ok in zip(crits, c_flags, strict=True):
            w = _strict_finite_weight(c.get("weight"), default=1.0)
            if w > 0.0:
                total_w += w
                if ok and gates_ok:
                    earned_w += w
            elif w < 0.0 and ok:
                earned_w += w
    if not math.isfinite(total_w) or not math.isfinite(earned_w) or total_w <= 0.0:
        raise ValueError("ATLAS rubric has no positive weight denominator")
    return max(0.0, min(1.0, earned_w / total_w)), failed_gates


def score_atlas_sections(sections: list[dict[str, Any]], met_flags: list[bool]) -> tuple[float, list[str]]:
    """Evaluate ATLAS-Finance section-gated rubrics (failing a gate zeroes positive criteria; penalties still apply)."""
    raw, fg = _score_atlas_raw(sections, met_flags)
    return round(raw, 4), fg


def _emit(
    cb: Callable[[dict[str, Any]], None] | None,
    stage: str,
    done: int,
    total: int,
    avg_pct: float | None,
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
            "score_pct": round(avg_pct, 2) if avg_pct is not None else None,
            "errors": errors, "leaks": leaks,
            "wall_s": round(max(0.0, wall_s), 2),
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "reasoning_tokens": int(reasoning_tokens),
        }
        if wall_s > 0 and completion_tokens > 0:
            ev["tps"] = round(completion_tokens / wall_s, 1)
        cb(ev)


def _download_hf_asset_bytes(url: str, cache_dir: Path, subdir: str, *, max_bytes: int = _MAX_SINGLE_FILE_BYTES) -> bytes:
    parsed = urllib.parse.urlparse(str(url or "").strip())
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme.lower() != "https"
        or host not in _ALLOWED_ASSET_HOSTS
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
    ):
        raise ValueError(f"Disallowed asset URL origin: {parsed.scheme}://{parsed.netloc}")
    safe_path = urllib.parse.quote(urllib.parse.unquote(parsed.path), safe="/:@!$&'()*+,;=-._~")
    clean_url = urllib.parse.urlunparse(("https", host, safe_path, parsed.params, parsed.query, ""))
    safe_hash = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:16]
    tail = Path(urllib.parse.unquote(parsed.path)).name or "file.bin"
    tail = re.sub(r"[^A-Za-z0-9._-]", "_", tail)[:64]
    p = download_cached(clean_url, cache_dir / "gambit" / subdir, filename=f"{safe_hash}_{tail}", max_bytes=max_bytes)
    sz = p.stat().st_size
    if sz > max_bytes:
        raise ValueError(f"Asset {tail!r} exceeds per-file limit ({sz} > {max_bytes} bytes)")
    return p.read_bytes()


def _expand_briefcase_dir(rel_dir: str, cache_dir: Path) -> list[str]:
    clean = _safe_rel_posix(rel_dir.rstrip("/"))
    if not clean:
        return []
    enc = "/".join(urllib.parse.quote(seg) for seg in clean.split("/"))
    tree_url = f"https://huggingface.co/api/datasets/ArtificialAnalysis/AA-Briefcase-Lite/tree/main/{enc}?recursive=true"
    safe_hash = hashlib.sha256(tree_url.encode("utf-8")).hexdigest()[:16]
    tp = download_cached(tree_url, cache_dir / "gambit" / "briefcase_trees", filename=f"tree_{safe_hash}.json", max_bytes=8 * 1024 * 1024)
    entries = json.loads(tp.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"Unexpected HF tree payload for {clean!r}")
    out: list[str] = []
    for ent in entries:
        if isinstance(ent, dict) and ent.get("type") == "file" and isinstance(ent.get("path"), str):
            cp = _safe_rel_posix(ent["path"])
            if cp:
                out.append(cp)
    return out


def _ws_lifetime_for(client: Any, max_turns: int) -> int:
    raw_to = getattr(client, "timeout_s", 600.0)
    req_to = float(raw_to) if (isinstance(raw_to, (int, float)) and not isinstance(raw_to, bool) and math.isfinite(raw_to)) else 600.0
    return max(7200, int(max_turns * max(600.0, req_to)) + 600)


def run_gdpval_docker(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    cache_dir: Path,
    judge_client: OpenAICompatClient | None = None,
    concurrency: int = 1,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    _assert_distinct_judge(client, judge_client, "gdpval_docker")
    _check_host_doc_parsers()
    meta = GAMBIT_CATALOG["gdpval_docker"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    image = ensure_workspace_image()
    parquet_path = download_cached(GDPVAL_PARQUET_URL, cache_dir / "gambit" / "gdpval", filename="gdpval_train.parquet", max_bytes=_MAX_GDPVAL_PARQUET_BYTES)
    all_rows = pq.read_table(parquet_path).to_pylist()
    by_sector: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        rub = json.loads(r["rubric_json"]) if isinstance(r.get("rubric_json"), str) else r.get("rubric_json")
        if not isinstance(rub, list) or not rub:
            continue
        r["_rubrics"] = rub
        by_sector[str(r.get("sector") or "General")].append(r)
    sectors = sorted(by_sector.keys())
    for sec in sectors:
        by_sector[sec].sort(key=lambda x: hashlib.sha256(f"gdpval:{x.get('task_id', '')}".encode()).hexdigest())
    items: list[dict[str, Any]] = []
    pos = {s: 0 for s in sectors}
    while len(items) < cap:
        progressed = False
        for sec in sectors:
            if len(items) >= cap:
                break
            if pos[sec] < len(by_sector[sec]):
                items.append(by_sector[sec][pos[sec]])
                pos[sec] += 1
                progressed = True
        if not progressed:
            break
    if len(items) < cap:
        raise RuntimeError(f"GDPval dataset insufficient: {len(items)}/{cap}")

    t0 = time.perf_counter()
    sum_score = 0.0
    errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0
    ws_lifetime = _ws_lifetime_for(client, 16)
    sys_prompt = (
        "You are an expert knowledge worker operating inside an offline Linux workspace. "
        "Reference files are located under /workspace/input. Write every requested deliverable file "
        "into /workspace/output using Python/shell tools, verify your output files exist, then summarize clearly."
    )

    def _work(idx: int, it: dict[str, Any]) -> dict[str, Any]:
        tid = str(it.get("task_id") or idx)
        t_item = time.perf_counter()
        loop_res: dict[str, Any] = {}
        try:
            ref_files = list(it.get("reference_files") or [])
            ref_urls = list(it.get("reference_file_urls") or [])
            if len(ref_files) != len(ref_urls):
                raise ValueError(f"GDPval task {tid} reference_files ({len(ref_files)}) != reference_file_urls ({len(ref_urls)})")
            staged: list[tuple[str, bytes]] = []
            used_paths: set[str] = set()
            total_b = 0
            for r_idx, (r_path, r_url) in enumerate(zip(ref_files, ref_urls, strict=True)):
                safe = _safe_rel_posix(str(r_path))
                if not safe:
                    raise ValueError(f"Unsafe GDPval reference path: {r_path!r}")
                base_safe = safe
                dedup_n = 1
                while safe in used_paths:
                    safe = f"{r_idx:02d}_{dedup_n}_{base_safe}"
                    dedup_n += 1
                used_paths.add(safe)
                blob = _download_hf_asset_bytes(str(r_url), cache_dir, "gdpval_refs")
                total_b += len(blob)
                if total_b > _MAX_TASK_STAGE_BYTES:
                    raise ValueError(f"GDPval task {tid} reference files exceed {_MAX_TASK_STAGE_BYTES} byte limit")
                staged.append((safe, blob))
            with DockerWorkspace(image, lifetime_s=ws_lifetime) as ws:
                if staged:
                    ws.stage_files(staged, "/workspace/input")
                file_listing = "\n".join(f"- /workspace/input/{p}" for p, _ in staged[:80]) or "(none)"
                if len(staged) > 80:
                    file_listing += f"\n- ... ({len(staged) - 80} more file(s))"
                prompt = f"{it['prompt']}\n\nInput files staged in container:\n{file_listing}\n\nSave deliverables into /workspace/output."
                loop_res, out_names, bundle = run_docker_workspace_agent(client, ws, sys_prompt, prompt, max_turns=16)
                malformed_set = set(getattr(ws, "last_malformed_files", ()) or ())
            if not out_names or (malformed_set and all(n in malformed_set for n in out_names)):
                return {
                    "id": tid,
                    "sector": str(it.get("sector") or ""),
                    "occupation": str(it.get("occupation") or ""),
                    "status": "wrong",
                    "reason": "all_outputs_malformed" if out_names else "missing_output_deliverables",
                    "rubric_score": 0.0,
                    "outputs": out_names if out_names else [],
                    "turns": loop_res["turns"],
                    **row_telemetry(loop_res, elapsed_s=time.perf_counter() - t_item),
                }
            candidate_txt = _format_candidate_bundle(out_names, bundle, loop_res.get("final_text", ""))
            rubrics = it["_rubrics"]
            norm_rubrics = [
                {"criterion": str(r.get("criterion") or ""), "score": _strict_finite_weight(r.get("score"), default=0.0)}
                for r in rubrics
            ]
            flags = _validate_judge_flags(
                judge_rubric_criteria(
                    [{"role": "user", "content": str(it["prompt"])[:8000]}],
                    candidate_txt,
                    norm_rubrics,
                    judge_client,
                ),
                len(norm_rubrics),
            )
            raw_score = _score_gdpval_raw(norm_rubrics, flags)
            r_score = round(raw_score, 4)
            return {
                "id": tid,
                "sector": str(it.get("sector") or ""),
                "occupation": str(it.get("occupation") or ""),
                "status": "pass" if raw_score >= 0.7 else "wrong",
                "rubric_score": r_score,
                "outputs": out_names,
                "turns": loop_res["turns"],
                **row_telemetry(loop_res, elapsed_s=time.perf_counter() - t_item),
            }
        except DeliverableArchiveError as exc:
            lr = getattr(exc, "loop_res", loop_res)
            return {
                "id": tid,
                "sector": str(it.get("sector") or ""),
                "occupation": str(it.get("occupation") or ""),
                "status": "wrong",
                "reason": "invalid_or_oversized_output_deliverables",
                "detail": redact_secrets(str(exc))[:160],
                "rubric_score": 0.0,
                "outputs": [],
                "turns": lr.get("turns"),
                **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
            }
        except Exception as exc:
            lr = getattr(exc, "loop_res", loop_res)
            return {
                "id": tid, "status": "error",
                "error": redact_secrets(str(exc))[:200],
                **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
            }

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal sum_score, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        if isinstance(row.get("rubric_score"), (int, float)):
            sum_score += float(row["rubric_score"])
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(
            on_progress, "gdpval_docker", done, total, (100.0 * sum_score / done) if done else None, errors, leaks,
            wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum,
        )

    rows = run_parallel(items, _work, concurrency=1, on_item_done=_done)
    return summarize_rows(
        "gdpval_docker", rows, time.perf_counter() - t0, meta=meta,
        expected_n=cap, grading_mode="llm_judge", judge_model=judge_client.model,
        extra={"used_judge": True, "scoring_formula": "gdpval_clipped_weighted_rubric"},
    )


def _match_briefcase_deliverables(norm_delivs: list[str], out_names: list[str]) -> tuple[list[str], dict[str, str]]:
    """Reserve ALL exact matches first, then resolve bare filenames (w/o '/') against remaining outputs."""
    matched_map: dict[str, str] = {}
    used_out: set[str] = set()
    out_set = set(out_names)
    for req in norm_delivs:
        if req in out_set and req not in used_out:
            matched_map[req] = req
            used_out.add(req)
    missing: list[str] = []
    for req in norm_delivs:
        if req in matched_map:
            continue
        if "/" not in req:
            cands = [p for p in out_names if p not in used_out and PurePosixPath(p).name == req]
            if len(cands) == 1:
                matched_map[req] = cands[0]
                used_out.add(cands[0])
                continue
        missing.append(req)
    return missing, matched_map


def run_aa_briefcase_lite(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    cache_dir: Path,
    judge_client: OpenAICompatClient | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    _assert_distinct_judge(client, judge_client, "aa_briefcase_lite")
    _check_host_doc_parsers()
    meta = GAMBIT_CATALOG["aa_briefcase_lite"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    image = ensure_workspace_image()

    tasks_p = download_cached(f"{BRIEFCASE_BASE_URL}/tasks.jsonl", cache_dir / "gambit" / "briefcase", filename="tasks.jsonl", max_bytes=_MAX_META_JSONL_BYTES)
    checks_p = download_cached(f"{BRIEFCASE_BASE_URL}/checks.jsonl", cache_dir / "gambit" / "briefcase", filename="checks.jsonl", max_bytes=_MAX_META_JSONL_BYTES)
    all_tasks = [json.loads(ln) for ln in tasks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    uniq_tasks: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    for t in all_tasks:
        tid_s = str(t.get("task_id") or "")
        if tid_s and tid_s not in seen_tids:
            seen_tids.add(tid_s)
            uniq_tasks.append(t)
    if len(uniq_tasks) < cap:
        raise RuntimeError(f"AA-Briefcase-Lite dataset insufficient: {len(uniq_tasks)}/{cap}")
    tasks = uniq_tasks[:cap]
    all_checks = [json.loads(ln) for ln in checks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    checks_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_pairwise = 0
    for ch in all_checks:
        stype = str(ch.get("scoring_type") or "binary").strip().lower()
        if stype != "binary":
            skipped_pairwise += 1
            continue
        checks_by_task[str(ch.get("task_id") or "")].append(ch)

    t0 = time.perf_counter()
    sum_score = 0.0
    errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0
    ws_lifetime = _ws_lifetime_for(client, 20)
    sys_prompt = (
        "You are an analyst completing a realistic private-equity due-diligence engagement inside an offline "
        "Linux workspace. Source files are under /workspace/input. Write every requested deliverable into "
        "/workspace/output and verify before concluding."
    )

    def _work(_idx: int, it: dict[str, Any]) -> dict[str, Any]:
        tid = str(it["task_id"])
        t_item = time.perf_counter()
        loop_res: dict[str, Any] = {}
        try:
            rel_sources: list[str] = []
            for key in ("task_md_path", "scenario_overview_path", "week_overview_path"):
                val = it.get(key)
                if isinstance(val, str) and val.strip():
                    rel_sources.append(val.strip())
            for list_key in ("shared_files", "week_files"):
                for val in (it.get(list_key) or []):
                    if isinstance(val, str) and val.strip():
                        rel_sources.append(val.strip())
            staged: list[tuple[str, bytes]] = []
            expanded_sources: list[str] = []
            seen_src: set[str] = set()
            for rel in rel_sources:
                if rel.endswith("/"):
                    for sub in _expand_briefcase_dir(rel, cache_dir):
                        if sub not in seen_src:
                            seen_src.add(sub)
                            expanded_sources.append(sub)
                else:
                    clean_one = _safe_rel_posix(rel)
                    if clean_one and clean_one not in seen_src:
                        seen_src.add(clean_one)
                        expanded_sources.append(clean_one)
            task_md = ""
            scenario_md = ""
            week_md = ""
            total_b = 0
            norm_task_md = _safe_rel_posix(str(it.get("task_md_path") or ""))
            norm_scen_md = _safe_rel_posix(str(it.get("scenario_overview_path") or ""))
            norm_week_md = _safe_rel_posix(str(it.get("week_overview_path") or ""))
            for clean in expanded_sources:
                encoded_url = f"{BRIEFCASE_BASE_URL}/" + "/".join(urllib.parse.quote(seg) for seg in clean.split("/"))
                raw_b = _download_hf_asset_bytes(encoded_url, cache_dir, "briefcase_files")
                total_b += len(raw_b)
                if total_b > _MAX_TASK_STAGE_BYTES:
                    raise ValueError(f"AA-Briefcase-Lite task {tid} source files exceed {_MAX_TASK_STAGE_BYTES} byte limit")
                staged.append((clean, raw_b))
                if clean == norm_task_md:
                    task_md = raw_b.decode("utf-8", errors="replace")
                elif clean == norm_scen_md:
                    scenario_md = raw_b.decode("utf-8", errors="replace")
                elif clean == norm_week_md:
                    week_md = raw_b.decode("utf-8", errors="replace")
            delivs = list(it.get("deliverable_filenames") or [])
            norm_delivs: list[str] = []
            for raw_d in delivs:
                nd = _safe_rel_posix(str(raw_d))
                if nd is None:
                    raise ValueError(f"Invalid Briefcase required deliverable path: {raw_d!r}")
                norm_delivs.append(nd)
            with DockerWorkspace(image, lifetime_s=ws_lifetime) as ws:
                ws.stage_files(staged, "/workspace/input")
                file_listing = "\n".join(f"- /workspace/input/{p}" for p, _ in staged[:80]) or "(none)"
                if len(staged) > 80:
                    file_listing += f"\n- ... ({len(staged) - 80} more file(s))"
                ctx_blocks: list[str] = []
                if scenario_md.strip():
                    ctx_blocks.append(f"## Scenario Overview\n{scenario_md.strip()[:12000]}")
                if week_md.strip():
                    ctx_blocks.append(f"## Week Overview\n{week_md.strip()[:12000]}")
                ctx_blocks.append(f"## Task Instructions\n{task_md.strip()}")
                prompt = (
                    "\n\n".join(ctx_blocks)
                    + f"\n\nRequired deliverable filename(s) to save inside /workspace/output: {delivs}\n"
                    + f"Staged source documents under /workspace/input:\n{file_listing}"
                )
                loop_res, out_names, bundle = run_docker_workspace_agent(client, ws, sys_prompt, prompt, max_turns=20)
                malformed_set = set(getattr(ws, "last_malformed_files", ()) or ())
            t_checks = checks_by_task.get(tid) or []
            if not t_checks:
                raise RuntimeError(f"AA-Briefcase-Lite task {tid} has zero binary checks in checks.jsonl")
            valid_out_names = [n for n in out_names if n not in malformed_set]
            missing_delivs, matched_map = _match_briefcase_deliverables(norm_delivs, valid_out_names)
            if not valid_out_names:
                return {
                    "id": tid,
                    "status": "wrong",
                    "reason": "malformed_or_missing_output_deliverables" if out_names else "missing_output_deliverables",
                    "rubric_score": 0.0,
                    "checks_passed": 0,
                    "checks_total": len(t_checks),
                    "outputs": out_names,
                    "missing_deliverables": missing_delivs,
                    "turns": loop_res["turns"],
                    **row_telemetry(loop_res, elapsed_s=time.perf_counter() - t_item),
                }
            rubrics = [
                {
                    "criterion": (
                        f"[{ch.get('check_id')}]"
                        + (f" (file: {ch.get('taskdoer_output_file')})" if ch.get("taskdoer_output_file") else "")
                        + f" {ch.get('check_description', '')} "
                        f"(PASS requires: {ch.get('score_1_criteria', '')}; FAIL if: {ch.get('score_0_criteria', '')})"
                    ),
                }
                for ch in t_checks
            ]
            missing_note = f"MISSING REQUIRED DELIVERABLES: {missing_delivs}\n\n" if missing_delivs else ""
            cand = _format_candidate_bundle(out_names, bundle, loop_res.get("final_text", ""), header_note=missing_note)
            flags = _validate_judge_flags(
                judge_rubric_criteria(
                    [{"role": "user", "content": task_md[:8000]}],
                    cand,
                    rubrics,
                    judge_client,
                ),
                len(rubrics),
            )
            if missing_delivs:
                miss_set = set(missing_delivs)
                miss_bases = {PurePosixPath(d).name for d in missing_delivs}
                matched_bases = {PurePosixPath(k).name for k in matched_map}
                eff_flags = []
                for ch, fl in zip(t_checks, flags, strict=True):
                    tf = _safe_rel_posix(str(ch.get("taskdoer_output_file") or ""))
                    if tf and (tf in miss_set or (PurePosixPath(tf).name in miss_bases and tf not in matched_map and PurePosixPath(tf).name not in matched_bases)):
                        eff_flags.append(False)
                    else:
                        eff_flags.append(fl)
                flags = eff_flags
            raw_score = sum(1 for f in flags if f) / len(flags)
            r_score = round(raw_score, 4)
            return {
                "id": tid,
                "status": "pass" if raw_score >= 0.7 and not missing_delivs else "wrong",
                "rubric_score": r_score,
                "checks_passed": sum(1 for f in flags if f),
                "checks_total": len(flags),
                "outputs": out_names,
                "missing_deliverables": missing_delivs,
                "turns": loop_res["turns"],
                **row_telemetry(loop_res, elapsed_s=time.perf_counter() - t_item),
            }
        except DeliverableArchiveError as exc:
            t_checks = checks_by_task.get(tid) or []
            lr = getattr(exc, "loop_res", loop_res)
            return {
                "id": tid,
                "status": "wrong",
                "reason": "invalid_or_oversized_output_deliverables",
                "detail": redact_secrets(str(exc))[:160],
                "rubric_score": 0.0,
                "checks_passed": 0,
                "checks_total": len(t_checks),
                "outputs": [],
                "turns": lr.get("turns"),
                **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
            }
        except Exception as exc:
            lr = getattr(exc, "loop_res", loop_res)
            return {
                "id": tid, "status": "error",
                "error": redact_secrets(str(exc))[:200],
                **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
            }

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal sum_score, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        if isinstance(row.get("rubric_score"), (int, float)):
            sum_score += float(row["rubric_score"])
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(
            on_progress, "aa_briefcase_lite", done, total, (100.0 * sum_score / done) if done else None, errors, leaks,
            wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum,
        )

    rows = run_parallel(tasks, _work, concurrency=1, on_item_done=_done)
    return summarize_rows(
        "aa_briefcase_lite", rows, time.perf_counter() - t0, meta=meta,
        expected_n=cap, grading_mode="llm_judge", judge_model=judge_client.model,
        extra={
            "used_judge": True,
            "scoring_formula": "aa_briefcase_lite_binary_checks_jsonl",
            "skipped_pairwise_checks": skipped_pairwise,
        },
    )


def _extract_atlas_task_files(zip_path: Path, slug: str, *, max_single_bytes: int = 20 * 1024 * 1024, max_total_bytes: int = 120 * 1024 * 1024) -> list[tuple[str, bytes]]:
    """Extract ONLY `<slug>/environment/...` input files from an ATLAS env-pack, never tests/rubrics."""
    if not slug or "/" in slug or "\\" in slug or ".." in slug:
        raise ValueError(f"Invalid ATLAS task slug: {slug!r}")
    marker_start = f"{slug}/environment/"
    marker_mid = f"/{slug}/environment/"
    forbidden_names = {"rubric.json", "judge_guidance.md", "test.sh"}
    staged: list[tuple[str, bytes]] = []
    seen_dests: set[str] = set()
    used = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in _safe_zip_members(zf, max_total_bytes=450 * 1024 * 1024):
            rel = _safe_rel_posix(info.filename)
            if not rel:
                continue
            low = rel.lower()
            if low.startswith("tests/") or "/tests/" in low or PurePosixPath(low).name in forbidden_names:
                continue
            sub_raw = ""
            if rel.startswith(marker_start):
                sub_raw = rel[len(marker_start):]
            elif marker_mid in rel:
                sub_raw = rel.split(marker_mid, 1)[1]
            else:
                continue
            if not (sub_raw.startswith("workspace/") or sub_raw.startswith("start-files/")):
                continue
            clean_sub = _safe_rel_posix(sub_raw)
            if not clean_sub:
                continue
            if clean_sub in seen_dests:
                raise ValueError(f"Duplicate normalized ATLAS staging path: {clean_sub!r}")
            rem = max_total_bytes - used
            cap = min(max_single_bytes, rem)
            if info.file_size > cap or rem <= 0:
                raise ValueError(f"ATLAS environment file {clean_sub!r} exceeds staging limit ({cap} bytes remaining)")
            payload = _read_zip_member_bounded(zf, info, cap)
            seen_dests.add(clean_sub)
            staged.append((clean_sub, payload))
            used += len(payload)
    if not staged:
        raise RuntimeError(f"ATLAS env-pack {zip_path.name} contained zero environment files for task {slug!r}")
    return staged


def run_atlas_finance_docker(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    cache_dir: Path,
    judge_client: OpenAICompatClient | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    _assert_distinct_judge(client, judge_client, "atlas_finance_docker")
    _check_host_doc_parsers()
    meta = GAMBIT_CATALOG["atlas_finance_docker"]
    cap = meta["fast_n"] if fast else meta["default_n"]
    image = ensure_workspace_image()

    tasks_p = download_cached(f"{ATLAS_BASE_URL}/tasks.jsonl", cache_dir / "gambit" / "atlas", filename="tasks.jsonl", max_bytes=_MAX_META_JSONL_BYTES)
    all_rows = [json.loads(ln) for ln in tasks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        env_num = int(r.get("env_num") or 0)
        if env_num not in ATLAS_ENV_PACKS:
            continue
        rub = json.loads(r["rubric_json"]) if isinstance(r.get("rubric_json"), str) else r.get("rubric_json")
        if not isinstance(rub, dict) or not isinstance(rub.get("sections"), list) or not rub["sections"]:
            continue
        r["_rubric_obj"] = rub
        r["_env_num"] = env_num
        by_fam[str(r.get("primary_family") or "Finance")].append(r)
    fams = sorted(by_fam.keys())
    for fam in fams:
        by_fam[fam].sort(key=lambda x: hashlib.sha256(f"atlas:{x.get('task_slug', '')}".encode()).hexdigest())
    items: list[dict[str, Any]] = []
    pos = {f: 0 for f in fams}
    while len(items) < cap:
        progressed = False
        for fam in fams:
            if len(items) >= cap:
                break
            if pos[fam] < len(by_fam[fam]):
                items.append(by_fam[fam][pos[fam]])
                pos[fam] += 1
                progressed = True
        if not progressed:
            break
    if len(items) < cap:
        raise RuntimeError(f"ATLAS-Finance dataset insufficient: {len(items)}/{cap}")

    t0 = time.perf_counter()
    sum_score = 0.0
    errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0
    ws_lifetime = _ws_lifetime_for(client, 20)
    sys_prompt = (
        "You are an investment banking analyst inside an offline Linux workspace. "
        "Review all source files staged in /workspace/input, build your live-formula Excel workbook "
        "(submitted_output.xlsx) and/or memo inside /workspace/output using openpyxl/python-docx/etc., "
        "verify formulas evaluate cleanly, and finish with a concise executive summary."
    )

    def _work(_idx: int, it: dict[str, Any]) -> dict[str, Any]:
        slug = str(it.get("task_slug") or _idx)
        t_item = time.perf_counter()
        loop_res: dict[str, Any] = {}
        try:
            env_rel = ATLAS_ENV_PACKS[it["_env_num"]]
            zip_url = f"{ATLAS_BASE_URL}/{env_rel}"
            zp = download_cached(zip_url, cache_dir / "gambit" / "atlas_envs", filename=Path(env_rel).name, max_bytes=_MAX_ATLAS_ENV_ZIP_BYTES)
            staged = _extract_atlas_task_files(zp, slug)
            with DockerWorkspace(image, memory="6g", lifetime_s=ws_lifetime) as ws:
                ws.stage_files(staged, "/workspace/input")
                file_listing = "\n".join(f"- /workspace/input/{p}" for p, _ in staged[:80])
                if len(staged) > 80:
                    file_listing += f"\n- ... ({len(staged) - 80} more file(s))"
                prompt = (
                    f"{it['instruction']}\n\n"
                    f"Input files staged under /workspace/input:\n{file_listing}\n\n"
                    f"Save your deliverable(s) (e.g. submitted_output.xlsx) into /workspace/output."
                )
                loop_res, out_names, bundle = run_docker_workspace_agent(client, ws, sys_prompt, prompt, max_turns=20)
                malformed_set = set(getattr(ws, "last_malformed_files", ()) or ())
            sections = _normalize_atlas_sections(it["_rubric_obj"]["sections"])
            if not out_names or (malformed_set and all(n in malformed_set for n in out_names)):
                return {
                    "id": slug,
                    "family": str(it.get("primary_family") or ""),
                    "env_num": it["_env_num"],
                    "status": "wrong",
                    "reason": "all_outputs_malformed" if out_names else "missing_output_deliverables",
                    "rubric_score": 0.0,
                    "failed_section_gates": [],
                    "outputs": out_names if out_names else [],
                    "turns": loop_res["turns"],
                    **row_telemetry(loop_res, elapsed_s=time.perf_counter() - t_item),
                }
            flat_rubrics: list[dict[str, Any]] = []
            for sec in sections:
                sname = sec["name"]
                for g in sec["gates"]:
                    flat_rubrics.append({"criterion": f"[SECTION GATE · {sname}] {g.get('criterion', '')}"})
                for c in sec["criteria"]:
                    flat_rubrics.append({"criterion": f"[{sname}] {c.get('criterion', '')}"})
            cand = _format_candidate_bundle(out_names, bundle, loop_res.get("final_text", ""))
            flags = _validate_judge_flags(
                judge_rubric_criteria(
                    [{"role": "user", "content": str(it["instruction"])[:8000]}],
                    cand,
                    flat_rubrics,
                    judge_client,
                ),
                len(flat_rubrics),
            )
            raw_score, failed_gates = _score_atlas_raw(sections, flags)
            r_score = round(raw_score, 4)
            return {
                "id": slug,
                "family": str(it.get("primary_family") or ""),
                "env_num": it["_env_num"],
                "status": "pass" if raw_score >= 0.7 else "wrong",
                "rubric_score": r_score,
                "failed_section_gates": failed_gates,
                "outputs": out_names,
                "turns": loop_res["turns"],
                **row_telemetry(loop_res, elapsed_s=time.perf_counter() - t_item),
            }
        except DeliverableArchiveError as exc:
            lr = getattr(exc, "loop_res", loop_res)
            return {
                "id": slug,
                "family": str(it.get("primary_family") or ""),
                "env_num": it["_env_num"],
                "status": "wrong",
                "reason": "invalid_or_oversized_output_deliverables",
                "detail": redact_secrets(str(exc))[:160],
                "rubric_score": 0.0,
                "failed_section_gates": [],
                "outputs": [],
                "turns": lr.get("turns"),
                **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
            }
        except Exception as exc:
            lr = getattr(exc, "loop_res", loop_res)
            return {
                "id": slug, "status": "error",
                "error": redact_secrets(str(exc))[:200],
                **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
            }

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal sum_score, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        if isinstance(row.get("rubric_score"), (int, float)):
            sum_score += float(row["rubric_score"])
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(
            on_progress, "atlas_finance_docker", done, total, (100.0 * sum_score / done) if done else None, errors, leaks,
            wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum,
        )

    rows = run_parallel(items, _work, concurrency=1, on_item_done=_done)
    return summarize_rows(
        "atlas_finance_docker", rows, time.perf_counter() - t0, meta=meta,
        expected_n=cap, grading_mode="llm_judge", judge_model=judge_client.model,
        extra={"used_judge": True, "scoring_formula": "atlas_finance_section_gated_weighted_rubric"},
    )


def self_check_docker_extractors() -> tuple[bool, bool]:
    """Offline oracle & negative-control checks for path traversal, tar filtering, and rubric formulas."""
    # Positive tar regular file + negative symlink/traversal rejection
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tar:
        good_b = b"col1,col2\n1,2\n"
        ti = tarfile.TarInfo("output/result.csv")
        ti.size = len(good_b)
        tar.addfile(ti, io.BytesIO(good_b))
        sym = tarfile.TarInfo("output/escape_link")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tar.addfile(sym)
        trav = tarfile.TarInfo("output/../evil.txt")
        trav.size = 3
        tar.addfile(trav, io.BytesIO(b"bad"))
    files = _extract_tar_regular_files(buf.getvalue(), root_name="output")
    pos_tar = len(files) == 1 and files[0][0] == "result.csv" and "col1,col2" in extract_readable_text(*files[0])
    neg_paths = _safe_rel_posix("../etc/passwd") is None and _safe_rel_posix("/abs/path") is None and _safe_rel_posix("C:/win") is None

    # GDPval rubric scoring (positive + negative clipping)
    g_rub = [{"score": 2}, {"score": 3}, {"score": -4}]
    pos_g = score_gdpval_rubrics(g_rub, [True, True, False]) == 1.0 and score_gdpval_rubrics(g_rub, [True, False, False]) == 0.4
    neg_g = score_gdpval_rubrics(g_rub, [False, False, True]) == 0.0

    # ATLAS section-gated scoring (failing gate zeroes positive criteria; negative penalties still deduct)
    secs = [
        {"name": "S1", "gates": [{"criterion": "g1"}], "criteria": [{"weight": 3}, {"weight": 1}]},
        {"name": "S2", "gates": [], "criteria": [{"weight": 2}]},
        {"name": "P", "gates": [], "criteria": [{"weight": -1.5}]},
    ]
    sc_ok, fg_ok = score_atlas_sections(secs, [True, True, True, True, False])
    sc_gate_fail, fg_fail = score_atlas_sections(secs, [False, True, True, True, True])
    pos_a = sc_ok == 1.0 and fg_ok == []
    neg_a = sc_gate_fail == round(0.5 / 6.0, 4) and fg_fail == ["S1"]
    # Real decompressed byte cap + symlink rejection in OOXML validator
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", b"A" * 10_000)
    zip_blocked = False
    try:
        _validate_zip_bytes(zbuf.getvalue(), max_total_bytes=1024)
    except ValueError:
        zip_blocked = True
    zsym = io.BytesIO()
    with zipfile.ZipFile(zsym, "w") as zf:
        si = zipfile.ZipInfo("link")
        si.external_attr = (0o120777 << 16)
        zf.writestr(si, "/etc/passwd")
    sym_blocked = False
    try:
        _validate_zip_bytes(zsym.getvalue(), max_total_bytes=4096)
    except ValueError:
        sym_blocked = True
    nan_blocked = False
    try:
        score_atlas_sections([{"name": "S", "gates": [], "criteria": [{"weight": float("nan")}]}], [True])
    except ValueError:
        nan_blocked = True
    return (pos_tar and pos_g and pos_a), (neg_paths and neg_g and neg_a and zip_blocked and sym_blocked and nan_blocked)


SWEBENCH_VERIFIED_PARQUET_URL = "https://huggingface.co/api/datasets/princeton-nlp/SWE-bench_Verified/parquet/default/test/0.parquet"
_SWEBENCH_MAX_TURNS = 24
_SWEBENCH_CMD_TIMEOUT_S = 60
_SWEBENCH_TEST_TIMEOUT_S = 300
_SWEBENCH_SHELL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a bash command inside /testbed with the repository conda environment active.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to run in /testbed"}},
                "required": ["command"],
            },
        },
    }
]


def _swebench_image_for(instance_id: str) -> str:
    slug = instance_id.replace("__", "_1776_").lower()
    if not re.fullmatch(r"[a-z0-9._-]+", slug):
        raise ValueError(f"Unsafe SWE-bench instance_id: {instance_id!r}")
    return f"swebench/sweb.eval.x86_64.{slug}:latest"


def _extract_patch_paths(patch_text: str) -> tuple[list[str], list[str]]:
    """Return (existing_paths_to_checkout, newly_added_paths_to_remove) from unified git diff."""
    existing: list[str] = []
    added: list[str] = []
    seen_ex: set[str] = set()
    seen_ad: set[str] = set()
    cur_old = ""
    cur_new_mode = False
    for raw_ln in (patch_text or "").splitlines():
        if raw_ln.startswith("diff --git "):
            cur_old = ""
            cur_new_mode = False
        elif raw_ln.startswith("new file mode "):
            cur_new_mode = True
        elif raw_ln.startswith("--- "):
            p = raw_ln[4:].strip().split("\t", 1)[0]
            if p.startswith("a/"):
                cur_old = p[2:]
            elif p == "/dev/null":
                cur_old = "/dev/null"
        elif raw_ln.startswith("+++ "):
            p = raw_ln[4:].strip().split("\t", 1)[0]
            if p.startswith("b/"):
                safe = _safe_rel_posix(p[2:])
                if safe:
                    if cur_new_mode or cur_old == "/dev/null":
                        if safe not in seen_ad:
                            seen_ad.add(safe)
                            added.append(safe)
                    else:
                        if safe not in seen_ex:
                            seen_ex.add(safe)
                            existing.append(safe)
            if cur_old and cur_old != "/dev/null":
                safe_old = _safe_rel_posix(cur_old)
                if safe_old and safe_old not in seen_ex and safe_old not in seen_ad:
                    seen_ex.add(safe_old)
                    existing.append(safe_old)
    return existing, added


def _build_swebench_test_cmd(
    repo: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    test_patch: str,
) -> str:
    ex_paths, ad_paths = _extract_patch_paths(test_patch)
    patch_files = [p for p in (*ex_paths, *ad_paths) if p.endswith(".py")]
    if repo == "django/django":
        labels: list[str] = []
        seen_lbl: set[str] = set()
        for tid in (*fail_to_pass, *pass_to_pass):
            m = re.search(r"\(([^)]+)\)", tid)
            if m:
                parts = m.group(1).strip().split(".")
                if len(parts) >= 2:
                    lbl = ".".join(parts[:-1])
                    if lbl not in seen_lbl:
                        seen_lbl.add(lbl)
                        labels.append(lbl)
        if not labels:
            for pf in patch_files:
                rel = pf[len("tests/"):] if pf.startswith("tests/") else pf
                lbl = rel[:-3].replace("/", ".")
                if lbl and lbl not in seen_lbl:
                    seen_lbl.add(lbl)
                    labels.append(lbl)
        return "./tests/runtests.py --verbosity 2 --parallel 1 " + " ".join(shlex.quote(x) for x in labels)
    if repo == "sympy/sympy":
        tfiles = patch_files or sorted({t.split("::", 1)[0] for t in (*fail_to_pass, *pass_to_pass) if ".py" in t})
        return "PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose " + " ".join(shlex.quote(x) for x in tfiles)
    tfiles = sorted({t.split("::", 1)[0] for t in (*fail_to_pass, *pass_to_pass) if "::" in t}) or patch_files
    return "pytest -rA --tb=short " + " ".join(shlex.quote(x) for x in tfiles)


def _parse_swebench_test_output(repo: str, output: str) -> dict[str, str]:
    status_map: dict[str, str] = {}
    lines = (output or "").splitlines()
    if repo == "django/django":
        pat_dj = re.compile(r"^(test_\S+\s+\([^)]+\))\s+\.\.\.\s+(ok|FAIL|ERROR|skipped.*|expected failure|unexpected success)\s*$")
        for ln in lines:
            m = pat_dj.match(ln.strip())
            if m:
                tid, st_raw = m.group(1), m.group(2)
                if st_raw == "ok":
                    status_map[tid] = "PASSED"
                elif st_raw == "expected failure":
                    status_map[tid] = "XFAIL"
                elif st_raw.startswith("skipped"):
                    status_map[tid] = "SKIPPED"
                else:
                    status_map[tid] = "FAILED"
        return status_map
    if repo == "sympy/sympy":
        pat_sy = re.compile(r"^(test_\S+)\s+(ok|F|E|s|f|X)\s*$")
        for ln in lines:
            m = pat_sy.match(ln.strip())
            if m:
                tid, code = m.group(1), m.group(2)
                status_map[tid] = {"ok": "PASSED", "f": "XFAIL", "s": "SKIPPED", "F": "FAILED", "E": "ERROR", "X": "FAILED"}[code]
        return status_map
    pat_pt = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+(\S+)")
    for ln in lines:
        m = pat_pt.match(ln.strip())
        if m:
            st, tid = m.group(1), m.group(2)
            status_map[tid] = "PASSED" if st == "PASSED" else st
    return status_map


def _evaluate_swebench_verdict(
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    status_map: dict[str, str],
) -> tuple[bool, str, dict[str, int]]:
    f2p_pass = sum(1 for t in fail_to_pass if status_map.get(t) == "PASSED")
    f2p_miss = sum(1 for t in fail_to_pass if t not in status_map)
    p2p_ok = sum(1 for t in pass_to_pass if status_map.get(t) in ("PASSED", "XFAIL"))
    p2p_bad = len(pass_to_pass) - p2p_ok
    counts = {
        "f2p_passed": f2p_pass,
        "f2p_total": len(fail_to_pass),
        "f2p_missing": f2p_miss,
        "p2p_passed": p2p_ok,
        "p2p_total": len(pass_to_pass),
        "p2p_regressed": p2p_bad,
    }
    if not fail_to_pass:
        return False, "empty_fail_to_pass", counts
    if f2p_pass != len(fail_to_pass):
        return False, f"f2p_failed:{f2p_pass}/{len(fail_to_pass)}", counts
    if p2p_bad > 0:
        return False, f"p2p_regressed:{p2p_bad}/{len(pass_to_pass)}", counts
    return True, "", counts


def _ensure_swebench_image(image_tag: str) -> None:
    chk = subprocess.run(["docker", "image", "inspect", image_tag], capture_output=True, text=True, timeout=20, check=False)
    if chk.returncode == 0:
        return
    pull = subprocess.run(["docker", "pull", image_tag], capture_output=True, text=True, timeout=600, check=False)
    if pull.returncode != 0:
        err = redact_secrets((pull.stderr or pull.stdout or "").strip())[:240]
        raise RuntimeError(f"Failed to pull Docker image {image_tag}: {err}")


def _stratify_swebench(rows: list[dict[str, Any]], cap: int, seed: int = 20261223) -> list[dict[str, Any]]:
    import random as _rnd

    rng = _rnd.Random(seed)
    by_repo_diff: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_repo_diff[str(r["repo"])][str(r.get("difficulty") or "unknown")].append(r)
    repos = sorted(by_repo_diff.keys())
    repo_q: dict[str, list[dict[str, Any]]] = {}
    for repo in repos:
        dmap = by_repo_diff[repo]
        diffs = sorted(dmap.keys())
        for d in diffs:
            rng.shuffle(dmap[d])
        q: list[dict[str, Any]] = []
        idx = 0
        while any(dmap[d] for d in diffs):
            d = diffs[idx % len(diffs)]
            if dmap[d]:
                q.append(dmap[d].pop())
            idx += 1
        repo_q[repo] = q
    picked: list[dict[str, Any]] = []
    idx = 0
    while len(picked) < cap and any(repo_q[r] for r in repos):
        r = repos[idx % len(repos)]
        if repo_q[r]:
            picked.append(repo_q[r].pop(0))
        idx += 1
    return picked[:cap]


def _docker_exec_swebench(cid: str, cmd: str, *, timeout_s: int = _SWEBENCH_CMD_TIMEOUT_S, stdin_text: str | None = None) -> dict[str, Any]:
    full_cmd = f"export PATH=/opt/miniconda3/envs/testbed/bin:$PATH; cd /testbed && {cmd}"
    argv = ["docker", "exec"]
    if stdin_text is not None:
        argv.append("-i")
    argv.extend([cid, "bash", "-lc", full_cmd])
    try:
        proc = subprocess.run(
            argv,
            input=stdin_text.encode("utf-8") if stdin_text is not None else None,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        out = (proc.stdout or b"").decode("utf-8", errors="replace")
        err = (proc.stderr or b"").decode("utf-8", errors="replace")
        comb = (out + ("\n" + err if err else "")).strip()
        if len(comb) > _MAX_SHELL_STDOUT_BYTES:
            comb = comb[:_MAX_SHELL_STDOUT_BYTES // 2] + "\n[...truncated...]\n" + comb[-(_MAX_SHELL_STDOUT_BYTES // 2):]
        return {"exit": proc.returncode, "output": comb}
    except subprocess.TimeoutExpired:
        return {"exit": 124, "output": f"[command timed out after {timeout_s}s]"}


def run_swebench_verified_docker(
    client: OpenAICompatClient,
    *,
    fast: bool = False,
    cache_dir: Path,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    **_: Any,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = GAMBIT_CATALOG["swebench_verified_docker"]
    ok_dk, dk_info = check_docker_daemon()
    if not ok_dk:
        raise RuntimeError(f"Docker daemon unavailable for swebench_verified_docker: {dk_info}")
    cap = meta["fast_n"] if fast else meta["default_n"]
    pq_path = download_cached(
        SWEBENCH_VERIFIED_PARQUET_URL,
        cache_dir / "swebench_verified",
        filename="test.parquet",
        timeout_s=120,
    )
    raw_rows = pq.read_table(pq_path).to_pylist()
    valid_pool: list[dict[str, Any]] = []
    for r in raw_rows:
        try:
            f2p = json.loads(r["FAIL_TO_PASS"]) if isinstance(r.get("FAIL_TO_PASS"), str) else list(r.get("FAIL_TO_PASS") or [])
            p2p = json.loads(r["PASS_TO_PASS"]) if isinstance(r.get("PASS_TO_PASS"), str) else list(r.get("PASS_TO_PASS") or [])
        except ValueError:
            continue
        if (
            isinstance(r.get("instance_id"), str) and r["instance_id"].strip()
            and isinstance(r.get("repo"), str) and r["repo"].strip()
            and isinstance(r.get("base_commit"), str) and r["base_commit"].strip()
            and isinstance(r.get("problem_statement"), str) and r["problem_statement"].strip()
            and isinstance(r.get("test_patch"), str) and r["test_patch"].strip()
            and isinstance(f2p, list) and len(f2p) > 0 and all(isinstance(x, str) for x in f2p)
            and isinstance(p2p, list) and all(isinstance(x, str) for x in p2p)
        ):
            clean = dict(r)
            clean["_f2p"] = f2p
            clean["_p2p"] = p2p
            valid_pool.append(clean)
    if len(valid_pool) < cap:
        raise RuntimeError(f"SWE-bench Verified pool too small ({len(valid_pool)} < {cap})")
    items = _stratify_swebench(valid_pool, cap)
    run_id_lbl = os.environ.get("OPENLLMS_RUN_ID", "").strip()
    t0 = time.perf_counter()
    passed = errors = leaks = in_tok_sum = out_tok_sum = reas_tok_sum = 0

    def _work(_idx: int, item: dict[str, Any]) -> dict[str, Any]:
        t_item = time.perf_counter()
        iid = item["instance_id"]
        repo = item["repo"]
        lr: dict[str, Any] = {}
        cid = ""
        try:
            image_tag = _swebench_image_for(iid)
            _ensure_swebench_image(image_tag)
            run_argv = [
                "docker", "run", "-d", "--rm",
                "--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--pids-limit=256", "--memory=8g", "--cpus=2",
                "--entrypoint", "sleep",
            ]
            if run_id_lbl and re.fullmatch(r"[A-Za-z0-9._-]+", run_id_lbl):
                run_argv.extend(["--label", f"openllms.run_id={run_id_lbl}"])
            run_argv.extend([image_tag, "3600"])
            sp = subprocess.run(run_argv, capture_output=True, text=True, timeout=60, check=False)
            if sp.returncode != 0 or not sp.stdout.strip():
                raise RuntimeError(f"docker run failed for {iid}: {redact_secrets(sp.stderr)[:200]}")
            cid = sp.stdout.strip().splitlines()[-1].strip()

            sys_prompt = (
                f"You are an expert software engineer solving a real issue in `{repo}` inside `/testbed`. "
                "Use `run_shell` to inspect the repository, edit the source files to fix the root cause cleanly, "
                "and run relevant tests before replying with a concise final summary. Do NOT modify test files."
            )
            user_prompt = (
                f"Repository: {repo}\nInstance: {iid}\n\n"
                f"Problem Statement:\n{item['problem_statement'].strip()}"
            )

            def _disp(name: str, args: dict[str, Any]) -> str:
                if name != "run_shell":
                    return json.dumps({"error": f"Unknown tool {name!r}"})
                cmd_s = args.get("command")
                if not isinstance(cmd_s, str) or not cmd_s.strip():
                    return json.dumps({"error": "command must be a non-empty string"})
                if len(cmd_s.encode("utf-8")) > _MAX_SHELL_CMD_BYTES:
                    return json.dumps({"error": "command too large"})
                return json.dumps(_docker_exec_swebench(cid, cmd_s))

            lr = client.run_tool_loop(
                sys_prompt, user_prompt, _SWEBENCH_SHELL_TOOLS, _disp,
                max_turns=_SWEBENCH_MAX_TURNS,
                max_tokens=client.effective_max_tokens(4096),
                deadline_s=900.0,
            )
            diff_res = _docker_exec_swebench(cid, "git diff")
            cand_patch = diff_res.get("output") or ""
            if not cand_patch.strip():
                return {
                    "id": iid, "repo": repo, "difficulty": item.get("difficulty"),
                    "status": "wrong", "reason": "empty_patch",
                    **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
                }
            # Restore test_patch target paths to HEAD so candidate cannot tamper with evaluation tests
            ex_paths, ad_paths = _extract_patch_paths(item["test_patch"])
            if ex_paths:
                _docker_exec_swebench(cid, "git checkout HEAD -- " + " ".join(shlex.quote(p) for p in ex_paths))
            if ad_paths:
                _docker_exec_swebench(cid, "rm -f " + " ".join(shlex.quote(p) for p in ad_paths))
            ap_res = _docker_exec_swebench(cid, "git apply -v -", stdin_text=item["test_patch"])
            if ap_res["exit"] != 0:
                return {
                    "id": iid, "repo": repo, "difficulty": item.get("difficulty"),
                    "status": "error", "error": f"test_patch_apply_failed: {ap_res['output'][:160]}",
                    **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
                }
            test_cmd = _build_swebench_test_cmd(repo, item["_f2p"], item["_p2p"], item["test_patch"])
            test_res = _docker_exec_swebench(cid, test_cmd, timeout_s=_SWEBENCH_TEST_TIMEOUT_S)
            status_map = _parse_swebench_test_output(repo, test_res.get("output") or "")
            ok, reason, counts = _evaluate_swebench_verdict(item["_f2p"], item["_p2p"], status_map)
            row: dict[str, Any] = {
                "id": iid, "repo": repo, "difficulty": item.get("difficulty"),
                "status": "pass" if ok else "wrong",
                **counts,
                **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
            }
            if reason:
                row["reason"] = reason
            return row
        except Exception as exc:
            return {
                "id": iid, "repo": repo, "difficulty": item.get("difficulty"),
                "status": "error", "error": redact_secrets(str(exc))[:200],
                **row_telemetry(lr, elapsed_s=time.perf_counter() - t_item),
            }
        finally:
            if cid:
                subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=20, check=False)

    def _done(done: int, total: int, row: dict[str, Any]) -> None:
        nonlocal passed, errors, leaks, in_tok_sum, out_tok_sum, reas_tok_sum
        passed += int(row.get("status") == "pass")
        errors += int(row.get("status") == "error")
        leaks += int(row.get("leaks") or 0)
        in_tok_sum += int(row.get("prompt_tokens") or 0)
        out_tok_sum += int(row.get("completion_tokens") or 0)
        reas_tok_sum += int(row.get("reasoning_tokens") or 0)
        _emit(
            on_progress, "swebench_verified_docker", done, total, passed, errors, leaks,
            wall_s=time.perf_counter() - t0, prompt_tokens=in_tok_sum, completion_tokens=out_tok_sum, reasoning_tokens=reas_tok_sum,
        )

    rows = run_parallel(items, _work, concurrency=1, on_item_done=_done)
    return summarize_rows("swebench_verified_docker", rows, time.perf_counter() - t0, meta=meta, expected_n=cap)


def self_check_swebench_verified_docker() -> tuple[bool, bool]:
    img = _swebench_image_for("astropy__astropy-12907")
    patch = (
        "diff --git a/tests/test_a.py b/tests/test_a.py\n"
        "--- a/tests/test_a.py\n+++ b/tests/test_a.py\n"
        "diff --git a/tests/test_new.py b/tests/test_new.py\n"
        "new file mode 100644\n--- /dev/null\n+++ b/tests/test_new.py\n"
    )
    ex, ad = _extract_patch_paths(patch)
    cmd_pt = _build_swebench_test_cmd("pytest-dev/pytest", ["testing/t.py::test_fix"], ["testing/t.py::test_keep"], patch)
    cmd_dj = _build_swebench_test_cmd("django/django", ["test_a (auth_tests.test_v.MyTests)"], [], patch)
    cmd_sy = _build_swebench_test_cmd("sympy/sympy", ["test_issue_1"], [], patch)

    smap_pt = _parse_swebench_test_output("pytest-dev/pytest", "PASSED testing/t.py::test_fix\nPASSED testing/t.py::test_keep\n")
    ok_pos, r_pos, _ = _evaluate_swebench_verdict(["testing/t.py::test_fix"], ["testing/t.py::test_keep"], smap_pt)
    smap_dj = _parse_swebench_test_output("django/django", "test_a (auth_tests.test_v.MyTests) ... ok\n")
    ok_dj, _, _ = _evaluate_swebench_verdict(["test_a (auth_tests.test_v.MyTests)"], [], smap_dj)
    smap_sy = _parse_swebench_test_output("sympy/sympy", "test_issue_1 ok\n")
    ok_sy, _, _ = _evaluate_swebench_verdict(["test_issue_1"], [], smap_sy)

    pos = (
        img == "swebench/sweb.eval.x86_64.astropy_1776_astropy-12907:latest"
        and ex == ["tests/test_a.py"] and ad == ["tests/test_new.py"]
        and cmd_pt.startswith("pytest -rA ") and "testing/t.py" in cmd_pt
        and cmd_dj.startswith("./tests/runtests.py ") and "auth_tests.test_v" in cmd_dj
        and "bin/test -C --verbose" in cmd_sy
        and ok_pos and not r_pos and ok_dj and ok_sy
    )
    ok_f2p_fail, _, _ = _evaluate_swebench_verdict(["t1"], ["t2"], {"t1": "FAILED", "t2": "PASSED"})
    ok_p2p_reg, _, _ = _evaluate_swebench_verdict(["t1"], ["t2"], {"t1": "PASSED", "t2": "FAILED"})
    ok_missing, _, _ = _evaluate_swebench_verdict(["t1"], [], {})
    neg = (not ok_f2p_fail) and (not ok_p2p_reg) and (not ok_missing)
    return pos, neg


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "gdpval_docker": run_gdpval_docker,
    "aa_briefcase_lite": run_aa_briefcase_lite,
    "atlas_finance_docker": run_atlas_finance_docker,
    "swebench_verified_docker": run_swebench_verified_docker,
}

SELF_CHECKS: dict[str, Callable[[], tuple[bool, bool]]] = {
    "docker_workspace_extractors": self_check_docker_extractors,
    "swebench_verified_docker": self_check_swebench_verified_docker,
}
