"""Opt-in Windows SIGALRM compatibility shim for LiveBench spawned workers.

Only activates when OPENLLMS_WIN_SIGALRM_SHIM=1 on Windows and signal.SIGALRM is absent.
LiveBench's compute_code_generation_metrics.check_correctness already enforces process
timeouts via multiprocessing.Process.join(timeout=...) and p.kill().
"""
from __future__ import annotations

import importlib.util
import os
import signal
import sys
from pathlib import Path

if os.name == "nt" and os.environ.get("OPENLLMS_WIN_SIGALRM_SHIM") == "1" and not hasattr(signal, "SIGALRM"):
    _FAKE_SIGALRM = 14
    _ORIG_SIGNAL = signal.signal

    def _win_signal(signalnum, handler):  # type: ignore[no-untyped-def]
        if signalnum == _FAKE_SIGALRM:
            return None
        return _ORIG_SIGNAL(signalnum, handler)

    signal.SIGALRM = _FAKE_SIGALRM  # type: ignore[attr-defined]
    signal.alarm = lambda _seconds=0: 0  # type: ignore[attr-defined]
    signal.signal = _win_signal  # type: ignore[assignment]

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
