"""Rig, cluster, cloud API, CLI target configuration, write-only .env keys, and health probing."""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import httpx

from benchmarks.provider_router import AUTH_MODES, PROVIDERS, find_cli_binary, normalize_v1_url

DASHBOARD_DIR = Path(__file__).resolve().parent
EXAMPLE_RIGS_PATH = DASHBOARD_DIR / "rigs.example.json"
DEFAULT_LOCAL_RIGS_PATH = DASHBOARD_DIR / "local_rigs.json"
DEFAULT_DOTENV_PATH = DASHBOARD_DIR / ".env"

VALID_KINDS = ("local_rig", "local_cluster", "cloud_api", "cli_headless")
MANAGED_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "XAI_API_KEY",
    "OPENROUTER_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "OPENLLMS_API_KEY",
)
_PLACEHOLDER_URLS = frozenset(
    {
        "http://127.0.0.1:8080/v1",
        "http://127.0.0.1:8081/v1",
        "http://127.0.0.1:8082/v1",
        "http://127.0.0.1:8083/v1",
        "http://127.0.0.1:8084/v1",
        "http://127.0.0.1:8090/v1",
        "http://127.0.0.1:8091/v1",
        "http://127.0.0.1:8895/v1",
    }
)
_RIG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_RAW_SECRET_RE = re.compile(r"\b(?:sk-ant-|sk-or-|sk-|xai-|AIza|ya29\.|hf_|ghp_|github_pat_|AKIA)[A-Za-z0-9_.\-]{12,}\b")
_DOTENV_LOCK = threading.Lock()


def _parse_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def _write_dotenv(path: Path, values: dict[str, str]) -> None:
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{k}={v}" for k, v in sorted(values.items()) if v != ""]
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".env_", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(("\n".join(lines) + "\n") if lines else "")
        if os.name != "nt":
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_dotenv_into_env(path: str | Path | None = None) -> dict[str, str]:
    """Load key/value pairs from gitignored dashboard/.env without overriding existing process env vars."""
    p = Path(path or os.environ.get("OPENLLMS_DOTENV_PATH") or DEFAULT_DOTENV_PATH)
    loaded: dict[str, str] = {}
    with _DOTENV_LOCK:
        parsed = _parse_dotenv(p)
        for k, v in parsed.items():
            if v and not os.environ.get(k):
                os.environ[k] = v
                loaded[k] = "dotenv"
    return loaded


def get_env_status(path: str | Path | None = None, extra_vars: list[str] | tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    """Return ONLY set/unset status and source for managed + rig-referenced env vars (never secret values!)."""
    p = Path(path or os.environ.get("OPENLLMS_DOTENV_PATH") or DEFAULT_DOTENV_PATH)
    with _DOTENV_LOCK:
        file_vals = _parse_dotenv(p)
    names: list[str] = list(MANAGED_ENV_VARS)
    for ev in extra_vars:
        cand = str(ev or "").strip()
        if cand and _ENV_NAME_RE.match(cand) and cand not in names:
            names.append(cand)
    out: dict[str, dict[str, Any]] = {}
    for var in names:
        env_v = os.environ.get(var)
        file_v = file_vals.get(var)
        if env_v:
            src = "dotenv" if (file_v and env_v == file_v) else "process"
            out[var] = {"is_set": True, "source": src}
        elif file_v:
            out[var] = {"is_set": True, "source": "dotenv"}
        else:
            out[var] = {"is_set": False, "source": "unset"}
    return out


def set_env_var(path: str | Path | None, name: str, value: str, *, extra_vars: list[str] | tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    """Write or clear a managed or explicitly rig-referenced env var in gitignored dashboard/.env and live process env."""
    clean_name = (name or "").strip()
    allowed_extra = {str(ev or "").strip() for ev in extra_vars if str(ev or "").strip() and _ENV_NAME_RE.match(str(ev or "").strip())}
    if clean_name not in MANAGED_ENV_VARS and clean_name not in allowed_extra:
        raise ValueError(f"Unsupported env var name {name!r}; only managed or rig-referenced api_key_env names are allowed")
    clean_val = (value or "").strip()
    if "\n" in clean_val or "\r" in clean_val or "\x00" in clean_val:
        raise ValueError("Env var value must be a single line without NUL characters")
    p = Path(path or os.environ.get("OPENLLMS_DOTENV_PATH") or DEFAULT_DOTENV_PATH)
    with _DOTENV_LOCK:
        cur = _parse_dotenv(p)
        if clean_val:
            cur[clean_name] = clean_val
        else:
            cur.pop(clean_name, None)
        # Persist atomically BEFORE mutating live process env so disk errors never diverge state.
        _write_dotenv(p, cur)
        if clean_val:
            os.environ[clean_name] = clean_val
        else:
            os.environ.pop(clean_name, None)
    return get_env_status(p, extra_vars=extra_vars)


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

    for field in ("base_url", "notes", "api_key_env", "token_cmd", "default_model", "label", "cli_path"):
        val = str(rig.get(field) or "")
        if _RAW_SECRET_RE.search(val):
            raise ValueError(f"Refusing to persist secret token in field {field!r}; store env var name in api_key_env instead.")
    if "api_key" in rig and rig["api_key"]:
        raise ValueError("Refusing to store raw 'api_key' in rigs config; use 'api_key_env' instead.")

    api_key_env = str(rig.get("api_key_env") or "").strip()
    if api_key_env and not _ENV_NAME_RE.match(api_key_env):
        raise ValueError(f"Invalid api_key_env {api_key_env!r}; use uppercase A-Z, 0-9, _")

    members = list(rig.get("members") or [])
    if kind == "local_cluster":
        if not members:
            raise ValueError(f"Cluster {rid!r} must specify non-empty 'members'")
        if rid in members:
            raise ValueError(f"Cluster {rid!r} cannot list itself as a member")
        if known_ids is not None:
            missing = [m for m in members if m not in known_ids]
            if missing:
                raise ValueError(f"Cluster {rid!r} references unknown members: {missing}")

    raw_mc = rig.get("max_concurrent_runs")
    if raw_mc is None or raw_mc == "":
        max_conc = 1 if kind in ("local_rig", "local_cluster", "cli_headless") else 2
    else:
        max_conc = int(raw_mc)
    if max_conc < 1:
        raise ValueError("max_concurrent_runs must be >= 1")

    peak_raw = rig.get("peak_slo_concurrency")
    peak_slo_val: int | None = None
    if peak_raw not in (None, ""):
        if isinstance(peak_raw, bool):
            raise ValueError("peak_slo_concurrency must be an integer >= 1")
        try:
            peak_slo_val = int(peak_raw)
        except (ValueError, TypeError) as exc:
            raise ValueError("peak_slo_concurrency must be an integer >= 1") from exc
        if peak_slo_val < 1:
            raise ValueError("peak_slo_concurrency must be >= 1")

    out: dict[str, Any] = {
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
        "cli_path": str(rig.get("cli_path") or "").strip(),
        "max_concurrent_runs": max_conc,
        "notes": str(rig.get("notes") or "").strip(),
    }
    if peak_slo_val is not None:
        out["peak_slo_concurrency"] = peak_slo_val
    return out


def _validate_cluster_graph(rigs: list[dict[str, Any]]) -> None:
    by_id = {str(r.get("id")): r for r in rigs}
    for r in rigs:
        if r.get("kind") != "local_cluster":
            continue
        cid = str(r.get("id"))
        for m in r.get("members") or []:
            node = by_id.get(str(m))
            if not node or node.get("kind") not in ("local_rig", "local_cluster"):
                raise ValueError(f"Cluster {cid!r} member {m!r} must be a local_rig or local_cluster")
        visiting: set[str] = set()
        visited: set[str] = set()

        def _dfs(cur: str) -> None:
            if cur in visiting:
                raise ValueError(f"Cluster membership cycle detected involving {cur!r}")
            if cur in visited:
                return
            visiting.add(cur)
            node = by_id.get(cur)
            if node and node.get("kind") == "local_cluster":
                for nxt in node.get("members") or []:
                    _dfs(str(nxt))
            visiting.remove(cur)
            visited.add(cur)

        _dfs(cid)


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
            _validate_cluster_graph(rigs)
            self._write_raw(rigs)
            return clean

    def upsert_many(self, updates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not isinstance(updates, list):
            raise ValueError("'rigs' must be a list of rig update objects")
        with self._lock:
            rigs = self._read_raw()
            by_id = {str(r.get("id")): idx for idx, r in enumerate(rigs)}
            known = set(by_id.keys()) | {str(u.get("id") or "").strip() for u in updates if isinstance(u, dict)}
            for upd in updates:
                if not isinstance(upd, dict):
                    raise ValueError("Each rig update must be an object")
                rid = str(upd.get("id") or "").strip()
                if rid in by_id:
                    merged = dict(rigs[by_id[rid]])
                    merged.update(upd)
                    rigs[by_id[rid]] = validate_rig(merged, known_ids=known)
                else:
                    clean = validate_rig(upd, known_ids=known)
                    by_id[clean["id"]] = len(rigs)
                    rigs.append(clean)
            _validate_cluster_graph(rigs)
            self._write_raw(rigs)
            return [dict(r) for r in rigs]

    def delete_rig(self, rig_id: str) -> bool:
        with self._lock:
            rigs = self._read_raw()
            new_rigs = [r for r in rigs if r.get("id") != rig_id]
            if len(new_rigs) == len(rigs):
                return False
            for r in new_rigs:
                if r.get("kind") == "local_cluster" and rig_id in (r.get("members") or []):
                    remaining = [m for m in (r.get("members") or []) if m != rig_id]
                    if not remaining:
                        raise ValueError(f"Cannot delete {rig_id!r}: it is the last member of cluster {r.get('id')!r}")
                    r["members"] = remaining
            self._write_raw(new_rigs)
            return True


_CLI_BIN_MAP = {
    "cli-claude": "claude",
    "cli-gemini": "gemini",
    "cli-codex": "codex",
}


async def probe_single_rig(
    rig: dict[str, Any],
    timeout_s: float = 3.0,
    *,
    member_of_clusters: list[str] | None = None,
) -> dict[str, Any]:
    """Non-invasive health check: HTTP /v1/models for local, env check for cloud, find_cli_binary for CLI."""
    rid = rig["id"]
    kind = rig.get("kind", "local_rig")
    provider = rig.get("provider", "local")
    auth_mode = rig.get("auth_mode", "none")
    default_model = str(rig.get("default_model") or "")

    if kind == "cli_headless":
        bin_name = _CLI_BIN_MAP.get(provider, "")
        found = find_cli_binary(bin_name, override_path=str(rig.get("cli_path") or ""))
        bname = Path(found).name if found else ""
        return {
            "id": rid,
            "status": "ready" if found else "missing_cli",
            "models": [],
            "default_model": default_model,
            "binary_name": bname,
            "detail": f"Ready ({bname})" if found else f"{bin_name or 'CLI'} not found — click Edit to set CLI Path",
        }

    if kind == "cloud_api":
        if auth_mode == "oauth_adc":
            has_proj = bool(os.environ.get("GOOGLE_CLOUD_PROJECT"))
            has_gcloud = bool(find_cli_binary("gcloud"))
            ok = has_gcloud and has_proj
            return {
                "id": rid,
                "status": "configured" if ok else "needs_auth",
                "models": [],
                "default_model": default_model,
                "detail": f"gcloud={'yes' if has_gcloud else 'no'} · project={'set' if has_proj else 'unset'}",
            }
        env_name = str(rig.get("api_key_env") or "")
        key_set = bool(env_name and os.environ.get(env_name))
        if not key_set and rig.get("token_cmd"):
            return {
                "id": rid,
                "status": "configured",
                "models": [],
                "default_model": default_model,
                "detail": "token_cmd configured",
            }
        return {
            "id": rid,
            "status": "configured" if key_set else "needs_key",
            "models": [],
            "default_model": default_model,
            "detail": f"{env_name} set" if key_set else (f"{env_name} not set — configure in API Keys tab" if env_name else "No api_key_env set"),
        }

    # local_rig or local_cluster: probe HTTP /v1/models
    base_url = normalize_v1_url(rig.get("base_url") or "")
    if not base_url:
        if kind == "local_rig" and member_of_clusters:
            return {
                "id": rid,
                "status": "cluster_member",
                "models": [],
                "is_placeholder": False,
                "detail": f"Worker member of {', '.join(member_of_clusters)} (head-only API)",
            }
        return {"id": rid, "status": "unconfigured", "models": [], "is_placeholder": True, "detail": "No base_url set — click Edit to configure"}
    is_placeholder = base_url in _PLACEHOLDER_URLS
    headers: dict[str, str] = {}
    env_name = str(rig.get("api_key_env") or "")
    if env_name:
        tok = os.environ.get(env_name, "")
    elif auth_mode == "none":
        tok = ""
    else:
        tok = os.environ.get("OPENLLMS_API_KEY", "")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as client:
            resp = await client.get(f"{base_url}/models", headers=headers)
            if resp.status_code == 401 and "Authorization" not in headers:
                resp = await client.get(f"{base_url}/models", headers={"Authorization": "Bearer local"})
            if resp.status_code == 200:
                data = resp.json()
                ids = [str(m.get("id")) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
                return {
                    "id": rid,
                    "status": "online",
                    "models": ids,
                    "is_placeholder": False,
                    "detail": f"{len(ids)} model(s) loaded",
                }
            if resp.status_code == 401:
                return {
                    "id": rid,
                    "status": "needs_key",
                    "models": [],
                    "is_placeholder": is_placeholder,
                    "detail": f"HTTP 401 — set {env_name or 'Bearer token'} in API Keys tab",
                }
            return {"id": rid, "status": "degraded", "models": [], "is_placeholder": is_placeholder, "detail": f"HTTP {resp.status_code}"}
    except Exception as exc:
        detail = (
            "Placeholder URL — click Edit or Quick Setup to set your node's /v1 URL"
            if is_placeholder
            else f"Server unreachable ({type(exc).__name__})"
        )
        return {"id": rid, "status": "offline", "models": [], "is_placeholder": is_placeholder, "detail": detail}


async def probe_all_rigs(rigs: list[dict[str, Any]], timeout_s: float = 3.0) -> dict[str, dict[str, Any]]:
    member_map: dict[str, list[str]] = {}
    for r in rigs:
        if r.get("kind") == "local_cluster":
            for m in r.get("members") or []:
                member_map.setdefault(str(m), []).append(str(r["id"]))
    results = await asyncio.gather(
        *(probe_single_rig(r, timeout_s=timeout_s, member_of_clusters=member_map.get(r["id"])) for r in rigs)
    )
    return {r["id"]: r for r in results}
