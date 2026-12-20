#!/usr/bin/env python3
"""Lightweight JSONL progress emitter for OpenLLMs benchmark runners.

Never raises on I/O errors so telemetry glitches cannot abort benchmark execution.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ProgressEmitter:
    """Thread-safe append-only JSONL progress event writer."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.path = None

    def emit(
        self,
        stage: str,
        *,
        status: str = "running",
        pillar: str = "",
        completed: int = 0,
        total: int = 0,
        score_pct: float | None = None,
        tps: float | None = None,
        leaks: int = 0,
        errors: int = 0,
        message: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.path is None:
            return
        event: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "stage": stage,
            "status": status,
            "pillar": pillar,
            "completed": int(completed),
            "total": int(total),
            "score_pct": round(float(score_pct), 2) if score_pct is not None else None,
            "tps": round(float(tps), 2) if tps is not None else None,
            "leaks": int(leaks),
            "errors": int(errors),
            "message": str(message)[:400] if message else "",
        }
        if extra:
            event["extra"] = extra
        line = json.dumps(event, separators=(",", ":")) + "\n"
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        except OSError:
            pass
