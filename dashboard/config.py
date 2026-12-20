"""Rig, cluster, cloud API, and CLI target configuration & health probing."""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

import httpx

from benchmarks.provider_router import AUTH_MODES, PROVIDERS, normalize_v1_url

DASHBOARD_DIR = Path(__file__).resolve().parent
EXAMPLE_RIGS_PATH = DASHBOARD_DIR / "rigs.example.json"
DEFAULT_LOCAL_RIGS_PATH = DASHBOARD_DIR / "local_rigs.json"

VALID_KINDS = ("local_rig", "local_cluster", "cloud_api", "cli_headless")
_RIG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
_RAW_SECRET_RE = re.compile(r"\b(?:sk-ant-|sk-or-|sk-|xai-|AIza|ya29\.)[A-Za-z0-9_\-]{12,}\b")


def validate_rig(rig: dict[str, Any], known_ids: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(rig, dict):
        raise ValueError("Rig entry must be an object")
    rid = str(rig.get("id") or "").strip()
    if not _RIG_ID_RE.match(rid):
        raise ValueError(f"Invalid rig id {rid!r} (lowercase alphanumeric, ., _, -, max 48 chars)")
    kind = str(rig.get("kind") or "local_rig")
    if kind not in VALID_KINDS:
        raise ValueError(f"Invalid rig kind {kind!r}; expected one of {VALID_KINDS}")
    provider = str(rig.get("provider") or "local")
    if provider not in PROVIDERS:
        raise ValueError(f"Invalid provider {provider!r}; expected one of {PROVIDERS}")
    auth_mode = str(rig.get("auth_mode") or ("none" if provider == "local" else "api_key"))
    if auth_mode not in AUTH_MODES:
        raise ValueError(f"Invalid auth_mode {auth_mode!r}; expected one of {AUTH_MODES}")

    for field in ("base_url", "notes", "api_key_env", "token_cmd", "default_model", "label"):
        val = str(rig.get(field) or "")
        if _RAW_SECRET_RE.search(val):
            raise ValueError(f"Refusing to persist secret token in field {field!r}; store env var name in api_key_env instead.")
    if "api_key" in rig and rig["api_key"]:
        raise ValueError("Refusing to store raw 'api_key' in rigs config; use 'api_key_env' instead.")

    members = list(rig.get("members") or [])
    if kind == "local_cluster":
        if not members:
            raise ValueError(f"Cluster {rid!r} must specify non-empty 'members'")
        if known_ids is not None:
            missing = [m for m in members if m not in known_ids]
            if missing:
                raise ValueError(f"Cluster {rid!r} references unknown members: {missing}")

    max_conc = int(rig.get("max_concurrent_runs") or (1 if kind in ("local_rig", "local_cluster", "cli_headless") else 2))
    if max_conc < 1:
        raise ValueError("max_concurrent_runs must be >= 1")

    return {
        "id": rid,
        "label": str(rig.get("label") or rid),
        "kind": kind,
        "provider": provider,
        "auth_mode": auth_mode,
        "base_url": str(rig.get("base_url") or "").strip(),
        "members": members,
        "api_key_env": str(rig.get("api_key_env") or "").strip(),
        "token_cmd": str(rig.get("token_cmd") or "").strip(),
        "default_model": str(rig.get("default_model") or "").strip(),
        "max_concurrent_runs": max_conc,
        "notes": str(rig.get("notes") or "").strip(),
    }


class RigRegistry:
    """Thread-safe loader/persister for gitignored dashboard/local_rigs.json."""

    def __init__(self, path: str | Path | None = None) -> None:
        env_path = os.environ.get("OPENLLMS_RIGS_PATH")
        self.path = Path(path or env_path or DEFAULT_LOCAL_RIGS_PATH)
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if EXAMPLE_RIGS_PATH.is_file():
                self.path.write_text(EXAMPLE_RIGS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                self.path.write_text(json.dumps({"schema": "openllms-rigs/1.0", "rigs": []}, indent=2) + "\n", encoding="utf-8")

    def _read_raw(self) -> list[dict[str, Any]]:
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        rigs = doc.get("rigs") if isinstance(doc, dict) else []
        if not isinstance(rigs, list):
            raise ValueError("rigs config must contain a 'rigs' list")
        return rigs

    def _write_raw(self, rigs: list[dict[str, Any]]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"schema": "openllms-rigs/1.0", "rigs": rigs}, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def list_rigs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._read_raw()]

    def get_rig(self, rig_id: str) -> dict[str, Any] | None:
        for r in self.list_rigs():
            if r.get("id") == rig_id:
                return r
        return None

    def upsert_rig(self, rig: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            rigs = self._read_raw()
            rid = str(rig.get("id") or "").strip()
            known = {str(r.get("id")) for r in rigs} | {rid}
            clean = validate_rig(rig, known_ids=known)
            replaced = False
            for idx, cur in enumerate(rigs):
                if cur.get("id") == clean["id"]:
                    rigs[idx] = clean
                    replaced = True
                    break
            if not replaced:
                rigs.append(clean)
            self._write_raw(rigs)
            return clean

    def delete_rig(self, rig_id: str) -> bool:
        with self._lock:
            rigs = self._read_raw()
            new_rigs = [r for r in rigs if r.get("id") != rig_id]
            if len(new_rigs) == len(rigs):
                return False
            self._write_raw(new_rigs)
            return True


_CLI_BIN_MAP = {
    "cli-claude": "claude",
    "cli-gemini": "gemini",
    "cli-codex": "codex",
}


async def probe_single_rig(rig: dict[str, Any], timeout_s: float = 3.0) -> dict[str, Any]:
    """Non-invasive health check: HTTP /v1/models for local, env check for cloud, which() for CLI."""
    rid = rig["id"]
    kind = rig.get("kind", "local_rig")
    provider = rig.get("provider", "local")
    auth_mode = rig.get("auth_mode", "none")

    if kind == "cli_headless":
        bin_name = _CLI_BIN_MAP.get(provider)
        found = shutil.which(bin_name) if bin_name else None
        return {
            "id": rid,
            "status": "ready" if found else "missing_cli",
            "models": [rig["default_model"]] if rig.get("default_model") else [],
            "detail": f"binary={bin_name} found" if found else f"binary={bin_name or 'custom'} not found on PATH",
        }

    if kind == "cloud_api":
        if auth_mode == "oauth_adc":
            has_proj = bool(os.environ.get("GOOGLE_CLOUD_PROJECT"))
            has_gcloud = bool(shutil.which("gcloud"))
            ok = has_gcloud or has_proj
            return {
                "id": rid,
                "status": "configured" if ok else "needs_auth",
                "models": [rig["default_model"]] if rig.get("default_model") else [],
                "detail": f"oauth_adc gcloud={'yes' if has_gcloud else 'no'} project={'set' if has_proj else 'unset'}",
            }
        env_name = rig.get("api_key_env") or ""
        key_set = bool(env_name and os.environ.get(env_name))
        if not key_set and rig.get("token_cmd"):
            return {
                "id": rid,
                "status": "configured",
                "models": [rig["default_model"]] if rig.get("default_model") else [],
                "detail": "token_cmd configured",
            }
        return {
            "id": rid,
            "status": "configured" if key_set else "needs_key",
            "models": [rig["default_model"]] if rig.get("default_model") else [],
            "detail": f"{env_name}={'set' if key_set else 'unset'}" if env_name else "no api_key_env set",
        }

    # local_rig or local_cluster: probe HTTP /v1/models
    base_url = normalize_v1_url(rig.get("base_url") or "")
    if not base_url:
        return {"id": rid, "status": "unconfigured", "models": [], "detail": "No base_url set"}
    headers: dict[str, str] = {}
    if rig.get("api_key_env") and os.environ.get(rig["api_key_env"]):
        headers["Authorization"] = f"Bearer {os.environ[rig['api_key_env']]}"
    try:
        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as client:
            resp = await client.get(f"{base_url}/models", headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                ids = [str(m.get("id")) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
                return {
                    "id": rid,
                    "status": "online",
                    "models": ids,
                    "detail": f"{len(ids)} model(s) loaded",
                }
            return {"id": rid, "status": "degraded", "models": [], "detail": f"HTTP {resp.status_code}"}
    except Exception as exc:
        return {"id": rid, "status": "offline", "models": [], "detail": type(exc).__name__}


async def probe_all_rigs(rigs: list[dict[str, Any]], timeout_s: float = 3.0) -> dict[str, dict[str, Any]]:
    results = await asyncio.gather(*(probe_single_rig(r, timeout_s=timeout_s) for r in rigs))
    return {r["id"]: r for r in results}
