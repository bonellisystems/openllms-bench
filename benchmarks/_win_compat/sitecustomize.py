"""Opt-in Windows SIGALRM compatibility shim for LiveBench spawned workers.

Only activates when OPENLLMS_WIN_SIGALRM_SHIM=1 on Windows and signal.SIGALRM is absent.
LiveBench's compute_code_generation_metrics.check_correctness already enforces process
timeouts via multiprocessing.Process.join(timeout=...) and p.kill().
"""
from __future__ import annotations

import os
import signal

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
