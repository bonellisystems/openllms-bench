"""macOS multiprocessing fork hook for OpenLLMs IQ / LiveBench AMPS_Hard scoring.

Loaded automatically via PYTHONPATH when benchmarks/iq_standard.py spawns child
Python processes (e.g. inspect_ai workers or local sandboxes) on macOS so
LiveBench's nested `run_with_timeout.<locals>.wrapper` does not crash under the
macOS `spawn` default start method.
"""

from __future__ import annotations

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

# Chain to any downstream sitecustomize.py or sitecustomize/__init__.py on sys.path.
_THIS_DIR = str(Path(__file__).resolve().parent)
for _entry in list(sys.path):
    if not _entry:
        continue
    try:
        if str(Path(_entry).resolve()) == _THIS_DIR:
            continue
    except OSError:
        continue
    _entry_path = Path(_entry)
    _candidate = _entry_path / "sitecustomize.py"
    _pkg_init = _entry_path / "sitecustomize" / "__init__.py"
    _target = _candidate if _candidate.is_file() else (_pkg_init if _pkg_init.is_file() else None)
    if _target is not None:
        _spec = importlib.util.spec_from_file_location("_downstream_sitecustomize", _target)
        if _spec and _spec.loader:
            _mod = importlib.util.module_from_spec(_spec)
            sys.modules["_downstream_sitecustomize"] = _mod
            _spec.loader.exec_module(_mod)
        break
