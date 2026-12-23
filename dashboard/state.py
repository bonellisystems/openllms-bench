"""Thread-safe SQLite WAL state store for OpenLLMs Dashboard runs, stages, and live events."""
from __future__ import annotations

import ctypes
import json
import math
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _json_dumps_safe(obj: Any) -> str:
    def _clean(x: Any) -> Any:
        if isinstance(x, float):
            return x if math.isfinite(x) else None
        if isinstance(x, list):
            return [_clean(i) for i in x]
        if isinstance(x, dict):
            return {k: _clean(v) for k, v in x.items()}
        return x

    return json.dumps(_clean(obj), allow_nan=False)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def pid_is_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            from ctypes import wintypes

            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            handle = k32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            try:
                code = wintypes.DWORD(0)
                if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


_SQLITE_MAX_INT = (1 << 63) - 1


def _clamp_sqlite_int(val: Any) -> int:
    try:
        iv = int(val or 0)
    except (ValueError, TypeError, OverflowError):
        return 0
    return max(0, min(_SQLITE_MAX_INT, iv))


class DashboardStore:
    """SQLite persistence layer with WAL journaling."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                rig_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                auth_mode TEXT NOT NULL,
                transport TEXT NOT NULL,
                model TEXT NOT NULL,
                pack TEXT NOT NULL,
                wave TEXT NOT NULL DEFAULT '',
                preset TEXT NOT NULL DEFAULT '',
                stages_json TEXT NOT NULL,
                status TEXT NOT NULL,
                pid INTEGER,
                is_frontier_baseline INTEGER NOT NULL DEFAULT 0,
                options_json TEXT NOT NULL DEFAULT '{}',
                summary_json TEXT NOT NULL DEFAULT '{}',
                run_dir TEXT NOT NULL,
                error TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS stage_runs (
                run_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
                pillar TEXT NOT NULL DEFAULT '',
                completed INTEGER NOT NULL DEFAULT 0,
                total INTEGER NOT NULL DEFAULT 0,
                score_pct REAL,
                tps REAL,
                wall_s REAL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                leaks INTEGER NOT NULL DEFAULT 0,
                errors INTEGER NOT NULL DEFAULT 0,
                message TEXT NOT NULL DEFAULT '',
                artifact_path TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, stage),
                FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT,
                stage TEXT NOT NULL DEFAULT '',
                kind TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                ts TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, id);
            CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
            """
        )
        # Migrate legacy state.db files missing telemetry columns without losing run history.
        existing_cols = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(stage_runs)").fetchall()}
        migrations = (
            ("wall_s", "ALTER TABLE stage_runs ADD COLUMN wall_s REAL"),
            ("prompt_tokens", "ALTER TABLE stage_runs ADD COLUMN prompt_tokens INTEGER NOT NULL DEFAULT 0"),
            ("completion_tokens", "ALTER TABLE stage_runs ADD COLUMN completion_tokens INTEGER NOT NULL DEFAULT 0"),
            ("reasoning_tokens", "ALTER TABLE stage_runs ADD COLUMN reasoning_tokens INTEGER NOT NULL DEFAULT 0"),
        )
        for col_name, ddl in migrations:
            if col_name not in existing_cols:
                self._conn.execute(ddl)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_run(self, row: sqlite3.Row, stages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            "id": row["id"],
            "rig_id": row["rig_id"],
            "provider": row["provider"],
            "auth_mode": row["auth_mode"],
            "transport": row["transport"],
            "model": row["model"],
            "pack": row["pack"],
            "wave": row["wave"],
            "preset": row["preset"],
            "stages": json.loads(row["stages_json"]),
            "status": row["status"],
            "pid": row["pid"],
            "is_frontier_baseline": bool(row["is_frontier_baseline"]),
            "options": json.loads(row["options_json"] or "{}"),
            "summary": json.loads(row["summary_json"] or "{}"),
            "run_dir": row["run_dir"],
            "error": row["error"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "updated_at": row["updated_at"],
            "stage_progress": stages if stages is not None else [],
        }

    def create_run(self, data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO runs (
                    id, rig_id, provider, auth_mode, transport, model, pack, wave, preset,
                    stages_json, status, pid, is_frontier_baseline, options_json, summary_json,
                    run_dir, error, created_at, started_at, finished_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["id"],
                    data["rig_id"],
                    data["provider"],
                    data["auth_mode"],
                    data["transport"],
                    data["model"],
                    data["pack"],
                    data.get("wave", ""),
                    data.get("preset", ""),
                    _json_dumps_safe(data["stages"]),
                    data.get("status", "queued"),
                    data.get("pid"),
                    1 if data.get("is_frontier_baseline") else 0,
                    _json_dumps_safe(data.get("options") or {}),
                    _json_dumps_safe(data.get("summary") or {}),
                    data["run_dir"],
                    data.get("error", ""),
                    data.get("created_at", now),
                    data.get("started_at"),
                    data.get("finished_at"),
                    now,
                ),
            )
            for st in data["stages"]:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO stage_runs (
                        run_id, stage, status, pillar, completed, total, score_pct, tps,
                        leaks, errors, message, artifact_path, updated_at
                    ) VALUES (?, ?, 'queued', '', 0, 0, NULL, NULL, 0, 0, '', '', ?)
                    """,
                    (data["id"], st, now),
                )
        return self.get_run(data["id"])  # type: ignore[return-value]

    def claim_queued_run(self, run_id: str, started_at: str) -> bool:
        """Atomically transition a queued run to running; returns True only for the single winning dispatcher."""
        now = utc_now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE runs SET status = 'running', started_at = ?, updated_at = ? WHERE id = ? AND status = 'queued'",
                (started_at, now, run_id),
            )
            return cur.rowcount == 1

    def cancel_queued_run(self, run_id: str, finished_at: str) -> bool:
        """Atomically cancel a run only if it is still queued."""
        now = utc_now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE runs SET status = 'cancelled', error = 'Cancelled while queued', finished_at = ?, updated_at = ? WHERE id = ? AND status = 'queued'",
                (finished_at, now, run_id),
            )
            return cur.rowcount == 1

    def update_run(self, run_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_run(run_id)
        col_map = {
            "status": "status",
            "pid": "pid",
            "error": "error",
            "started_at": "started_at",
            "finished_at": "finished_at",
            "summary": "summary_json",
            "options": "options_json",
            "is_frontier_baseline": "is_frontier_baseline",
        }
        sets: list[str] = ["updated_at = ?"]
        vals: list[Any] = [utc_now()]
        for k, v in fields.items():
            if k not in col_map:
                continue
            col = col_map[k]
            if col.endswith("_json"):
                v = _json_dumps_safe(v)
            elif col == "is_frontier_baseline":
                v = 1 if v else 0
            sets.append(f"{col} = ?")
            vals.append(v)
        vals.append(run_id)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id = ?", vals)
        return self.get_run(run_id)

    def upsert_stage(
        self,
        run_id: str,
        stage: str,
        *,
        status: str,
        pillar: str = "",
        completed: int = 0,
        total: int = 0,
        score_pct: float | None = None,
        clear_score: bool = False,
        tps: float | None = None,
        wall_s: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        leaks: int = 0,
        errors: int = 0,
        message: str = "",
        artifact_path: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        score_clause = "excluded.score_pct" if clear_score else "COALESCE(excluded.score_pct, stage_runs.score_pct)"
        leaks_clause = "excluded.leaks" if clear_score else "MAX(stage_runs.leaks, excluded.leaks)"
        errors_clause = "excluded.errors" if clear_score else "MAX(stage_runs.errors, excluded.errors)"
        with self._lock, self._conn:
            self._conn.execute(
                f"""
                INSERT INTO stage_runs (
                    run_id, stage, status, pillar, completed, total, score_pct, tps,
                    wall_s, prompt_tokens, completion_tokens, reasoning_tokens,
                    leaks, errors, message, artifact_path, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, stage) DO UPDATE SET
                    status=excluded.status,
                    pillar=CASE WHEN excluded.pillar != '' THEN excluded.pillar ELSE stage_runs.pillar END,
                    completed=CASE WHEN excluded.completed >= stage_runs.completed OR excluded.status='done' THEN excluded.completed ELSE stage_runs.completed END,
                    total=CASE WHEN excluded.total > 0 THEN excluded.total ELSE stage_runs.total END,
                    score_pct={score_clause},
                    tps=COALESCE(excluded.tps, stage_runs.tps),
                    wall_s=COALESCE(excluded.wall_s, stage_runs.wall_s),
                    prompt_tokens=MAX(stage_runs.prompt_tokens, excluded.prompt_tokens),
                    completion_tokens=MAX(stage_runs.completion_tokens, excluded.completion_tokens),
                    reasoning_tokens=MAX(stage_runs.reasoning_tokens, excluded.reasoning_tokens),
                    leaks={leaks_clause},
                    errors={errors_clause},
                    message=CASE WHEN excluded.message != '' THEN excluded.message ELSE stage_runs.message END,
                    artifact_path=CASE WHEN excluded.artifact_path != '' THEN excluded.artifact_path ELSE stage_runs.artifact_path END,
                    updated_at=excluded.updated_at
                """,
                (
                    run_id, stage, status, pillar, _clamp_sqlite_int(completed), _clamp_sqlite_int(total), score_pct, tps,
                    wall_s, _clamp_sqlite_int(prompt_tokens), _clamp_sqlite_int(completion_tokens), _clamp_sqlite_int(reasoning_tokens),
                    _clamp_sqlite_int(leaks), _clamp_sqlite_int(errors), message, artifact_path, now,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM stage_runs WHERE run_id = ? AND stage = ?",
                (run_id, stage),
            ).fetchone()
            return dict(row) if row else {}

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return None
            st_rows = self._conn.execute(
                "SELECT * FROM stage_runs WHERE run_id = ? ORDER BY rowid ASC",
                (run_id,),
            ).fetchall()
            return self._row_to_run(row, [dict(s) for s in st_rows])

    def list_runs(self, *, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM runs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            if not rows:
                return []
            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" for _ in ids)
            st_all = self._conn.execute(
                f"SELECT * FROM stage_runs WHERE run_id IN ({placeholders}) ORDER BY rowid ASC",
                ids,
            ).fetchall()
            by_run: dict[str, list[dict[str, Any]]] = {rid: [] for rid in ids}
            for s in st_all:
                by_run.setdefault(s["run_id"], []).append(dict(s))
            return [self._row_to_run(row, by_run.get(row["id"], [])) for row in rows]

    def list_queued_runs_fifo(self, limit: int = 500) -> list[dict[str, Any]]:
        """Return queued runs oldest-first so older jobs never starve behind >100 newer jobs."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE status = 'queued' ORDER BY created_at ASC, id ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_run(row, []) for row in rows]

    def list_active_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE status IN ('queued', 'running', 'scoring') ORDER BY created_at DESC"
            ).fetchall()
            if not rows:
                return []
            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" for _ in ids)
            st_all = self._conn.execute(
                f"SELECT * FROM stage_runs WHERE run_id IN ({placeholders}) ORDER BY rowid ASC",
                ids,
            ).fetchall()
            by_run: dict[str, list[dict[str, Any]]] = {rid: [] for rid in ids}
            for s in st_all:
                by_run.setdefault(s["run_id"], []).append(dict(s))
            return [self._row_to_run(row, by_run.get(row["id"], [])) for row in rows]

    def list_frontier_runs(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE is_frontier_baseline = 1 AND status = 'done' ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_run(row, []) for row in rows]

    def list_all_receipt_keys(self) -> set[str]:
        """Return canonical receipt_paths keys across ALL runs (no 500-row cap)."""
        keys: set[str] = set()
        with self._lock:
            rows = self._conn.execute("SELECT summary_json FROM runs").fetchall()
        for r in rows:
            try:
                summ = json.loads(r["summary_json"] or "{}")
            except ValueError:
                continue
            rp = summ.get("receipt_paths") if isinstance(summ, dict) else {}
            if not isinstance(rp, dict):
                rp = {}
            keys.add(json.dumps(rp, sort_keys=True))
        return keys

    def append_event(self, kind: str, payload: dict[str, Any], *, run_id: str | None = None, stage: str = "") -> int:
        now = utc_now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO events (run_id, stage, kind, payload_json, ts) VALUES (?, ?, ?, ?, ?)",
                (run_id, stage, kind, _json_dumps_safe(payload), now),
            )
            rowid = int(cur.lastrowid or 0)
            if rowid % 500 == 0:
                self._conn.execute(
                    "DELETE FROM events WHERE id <= ?",
                    (max(0, rowid - 5000),),
                )
            return rowid

    def list_events_since(self, last_id: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, run_id, stage, kind, payload_json, ts FROM events WHERE id > ? ORDER BY id ASC LIMIT ?",
                (last_id, limit),
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "run_id": r["run_id"],
                    "stage": r["stage"],
                    "kind": r["kind"],
                    "payload": json.loads(r["payload_json"]),
                    "ts": r["ts"],
                }
                for r in rows
            ]

    def reconcile_orphaned_runs(self) -> list[str]:
        """Mark all prior running/scoring rows failed on controller restart, flagging any still-alive PID."""
        now = utc_now()
        recovered: list[str] = []
        with self._lock, self._conn:
            rows = self._conn.execute(
                "SELECT id, pid FROM runs WHERE status IN ('running', 'scoring')"
            ).fetchall()
            for r in rows:
                pid = r["pid"]
                still_alive = isinstance(pid, int) and pid > 0 and pid_is_alive(pid)
                err_msg = (
                    f"Controller restarted while PID {pid} was still alive — verify process stopped"
                    if still_alive
                    else "Controller restarted while job was in flight"
                )
                self._conn.execute(
                    "UPDATE runs SET status = 'failed', pid = NULL, error = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                    (err_msg, now, now, r["id"]),
                )
                self._conn.execute(
                    "UPDATE stage_runs SET status = 'failed', message = 'Orphaned after restart', updated_at = ? WHERE run_id = ? AND status IN ('queued', 'running', 'scoring')",
                    (now, r["id"]),
                )
                recovered.append(str(r["id"]))
        return recovered
