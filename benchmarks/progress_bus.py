#!/usr/bin/env python3
"""Lightweight JSONL progress emitter for OpenLLMs benchmark runners.

Never raises on I/O errors so telemetry glitches cannot abort benchmark execution.
"""
from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _safe_finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return round(f, 2) if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _clean_nested(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, list):
        return [_clean_nested(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _clean_nested(v) for k, v in obj.items()}
    return obj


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
        wall_s: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        leaks: int = 0,
        errors: int = 0,
        message: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.path is None:
            return
        try:
            event: dict[str, Any] = {
                "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "stage": str(stage),
                "status": str(status),
                "pillar": str(pillar),
                "completed": int(completed or 0),
                "total": int(total or 0),
                "score_pct": _safe_finite(score_pct),
                "tps": _safe_finite(tps),
                "wall_s": _safe_finite(wall_s),
                "prompt_tokens": max(0, int(prompt_tokens or 0)),
                "completion_tokens": max(0, int(completion_tokens or 0)),
                "reasoning_tokens": max(0, int(reasoning_tokens or 0)),
                "leaks": int(leaks or 0),
                "errors": int(errors or 0),
                "message": str(message)[:400] if message else "",
            }
            if extra:
                event["extra"] = _clean_nested(extra)
            line = json.dumps(event, separators=(",", ":"), allow_nan=False, default=str) + "\n"
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        except Exception:
            pass
