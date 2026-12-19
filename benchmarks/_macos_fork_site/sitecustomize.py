"""macOS multiprocessing fork hook for OpenLLMs IQ / LiveBench AMPS_Hard scoring.

Loaded automatically via PYTHONPATH when benchmarks/iq_standard.py spawns child
Python processes (e.g. inspect_ai workers or local sandboxes) on macOS so
LiveBench's nested `run_with_timeout.<locals>.wrapper` does not crash under the
macOS `spawn` default start method.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import multiprocessing
import os
import sys
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    try:
        multiprocessing.set_start_method("fork", force=True)
    except RuntimeError:
        pass

# Chain to any downstream sitecustomize.py on sys.path so user hooks still run.
_THIS_DIR = str(Path(__file__).resolve().parent)
for _entry in list(sys.path):
    if not _entry:
        continue
    try:
        if str(Path(_entry).resolve()) == _THIS_DIR:
            continue
    except OSError:
        continue
    _candidate = Path(_entry) / "sitecustomize.py"
    if _candidate.is_file():
        _spec = importlib.util.spec_from_file_location("_downstream_sitecustomize", _candidate)
        if _spec and _spec.loader:
            _mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
        break
