#!/usr/bin/env python3
"""Unified provider, auth-mode, and secret-redaction router for OpenLLMs benchmarks.

Supports:
  - local          : OpenAI-compatible HTTP /v1 server (default; sends chat_template_kwargs)
  - openai         : Official OpenAI API (OPENAI_API_KEY)
  - anthropic      : Official Anthropic Messages API (ANTHROPIC_API_KEY)
  - google         : Google Gemini API (GEMINI_API_KEY / GOOGLE_API_KEY) or Vertex AI ADC OAuth
  - xai            : Official xAI API (XAI_API_KEY)
  - openrouter     : OpenRouter unified gateway (OPENROUTER_API_KEY)
  - openai-compat  : Custom OpenAI-compatible gateway URL with API key or bearer OAuth
  - cli-claude     : Official Claude Code headless CLI via loopback bridge
  - cli-gemini     : Official Gemini CLI headless mode via loopback bridge
  - cli-codex      : Official Codex CLI exec mode via loopback bridge
  - cli-custom     : Custom headless CLI argv template via loopback bridge
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from pathlib import Path
from typing import Any

PROVIDERS: tuple[str, ...] = (
    "local",
    "openai",
    "anthropic",
    "google",
    "xai",
    "openrouter",
    "openai-compat",
    "cli-claude",
    "cli-gemini",
    "cli-codex",
    "cli-custom",
)

CLI_PROVIDERS: tuple[str, ...] = ("cli-claude", "cli-gemini", "cli-codex", "cli-custom")

AUTH_MODES: tuple[str, ...] = ("api_key", "oauth_adc", "bearer_oauth", "cli_headless", "none")

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
    "xai": "https://api.x.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

DEFAULT_API_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "xai": ("XAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "openai-compat": ("OPENLLMS_API_KEY",),
    "local": ("OPENLLMS_API_KEY",),
}

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@", re.IGNORECASE),
    re.compile(r"((?:x-api-key|api[_-]?key)[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._\-~+/=]{8,}", re.IGNORECASE),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]{8,}", re.IGNORECASE),
    re.compile(r"([?&](?:api_?key|key|token)=)[^&\s\"']+", re.IGNORECASE),
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{12,}(?![A-Za-z0-9_\-])"),
    re.compile(r"\bsk-or-[A-Za-z0-9_\-]{12,}(?![A-Za-z0-9_\-])"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}(?![A-Za-z0-9_\-])"),
    re.compile(r"\bxai-[A-Za-z0-9_\-]{12,}(?![A-Za-z0-9_\-])"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}(?![0-9A-Za-z_\-])"),
    re.compile(r"\bya29\.[0-9A-Za-z_\-.]{16,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


def redact_secrets(text: str) -> str:
    """Redact API keys and bearer tokens from error messages and log text."""
    if not text:
        return text
    out = str(text)
    for pat in _SECRET_PATTERNS:
        if pat.groups:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def is_cli_provider(provider: str) -> bool:
    return provider in CLI_PROVIDERS


def is_cloud_or_strict_openai(provider: str) -> bool:
    """Return True for any non-local provider so vLLM/SGLang chat_template_kwargs are omitted."""
    return (provider or "local") != "local"


_MODEL_PROVIDER_PREFIX_RE = re.compile(
    r"^(?:openai-api/(?:[a-z0-9_-]+)/|anthropic/|openai/|google/|google-vertex/|xai/|openrouter/)",
    re.IGNORECASE,
)
_MODEL_EXPLICIT_ALIASES: dict[str, str] = {
    "subq-savant-latest": "subq-savant-1.5",
    "subq-snap-latest": "subq-snap-1.3",
}
_MODEL_SNAPSHOT_SUFFIX_RE = re.compile(r"-(?:20\d{2}-?\d{2}-?\d{2}|latest)$", re.IGNORECASE)


def normalize_model_identity(model_id: str) -> str:
    """Normalize provider routing prefixes and known explicit aliases on a model ID."""
    raw = str(model_id or "").strip().lower()
    if not raw:
        return ""
    stripped = _MODEL_PROVIDER_PREFIX_RE.sub("", raw)
    return _MODEL_EXPLICIT_ALIASES.get(stripped, stripped)


def models_match_requested(requested: str, served: str) -> bool:
    """Return False when a provider silently falls back to a different model/version (e.g. 5.6 -> 5.5)."""
    nr = normalize_model_identity(requested)
    ns = normalize_model_identity(served)
    if not nr or not ns:
        return True
    if nr == ns:
        return True
    nr_s = _MODEL_SNAPSHOT_SUFFIX_RE.sub("", nr)
    ns_s = _MODEL_SNAPSHOT_SUFFIX_RE.sub("", ns)
    nr_base = _MODEL_EXPLICIT_ALIASES.get(nr_s, nr_s)
    ns_base = _MODEL_EXPLICIT_ALIASES.get(ns_s, ns_s)
    return bool(nr_base and nr_base == ns_base)


_MODEL_INFO_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_MODEL_INFO_LOCK = threading.Lock()


def _probe_model_entry(base_url: str, model: str, api_key: str = "local", timeout_s: float = 3.0) -> dict[str, Any]:
    """Query GET /v1/models for max_model_len and owned_by with caching; safe on offline/error."""
    norm = normalize_v1_url(base_url)
    if not norm:
        return {"max_model_len": None, "owned_by": ""}
    cache_key = (norm, str(model or ""))
    with _MODEL_INFO_LOCK:
        if cache_key in _MODEL_INFO_CACHE:
            return dict(_MODEL_INFO_CACHE[cache_key])
    info: dict[str, Any] = {"max_model_len": None, "owned_by": ""}
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        req = urllib.request.Request(f"{norm}/models", headers=headers, method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, list) and data:
            chosen = next((item for item in data if isinstance(item, dict) and item.get("id") == model), None)
            if chosen is None and len(data) == 1 and isinstance(data[0], dict):
                chosen = data[0]
            if isinstance(chosen, dict):
                for key in ("max_model_len", "context_length", "max_context_length"):
                    val = chosen.get(key)
                    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                        info["max_model_len"] = val
                        break
                info["owned_by"] = str(chosen.get("owned_by") or "").strip().lower()
    except Exception:
        info = {"max_model_len": None, "owned_by": ""}
    with _MODEL_INFO_LOCK:
        _MODEL_INFO_CACHE[cache_key] = info
    return dict(info)


def probe_model_max_len(base_url: str, model: str, api_key: str = "local", timeout_s: float = 3.0) -> int | None:
    """Query GET /v1/models for max_model_len / context_length with caching; returns None on error."""
    val = _probe_model_entry(base_url, model, api_key=api_key, timeout_s=timeout_s).get("max_model_len")
    return val if isinstance(val, int) else None


def probe_server_owned_by(base_url: str, model: str, api_key: str = "local", timeout_s: float = 3.0) -> str:
    """Query GET /v1/models for lowercased owned_by (e.g. 'mlx-serve' or 'dsgb10') with caching."""
    return str(_probe_model_entry(base_url, model, api_key=api_key, timeout_s=timeout_s).get("owned_by") or "")


def mlx_reasoning_budget_for_effort(effort: str) -> int | None:
    """Send explicit unlimited (-1) reasoning_budget_tokens to mlx-serve for any thinking effort.

    Matches Pico v2 / DeepSeek-1214 (uncapped thinking per effort word) and avoids mlx-serve's
    finite-budget grammar fallback (fallback_thinking_off) and any server-side default cap.
    """
    eff = str(effort or "").strip().lower()
    if eff in ("low", "medium", "high", "xhigh", "max", "ultra"):
        return -1
    return None


def lookup_local_rig_peak_slo(base_url: str, *, rigs_path: Path | None = None) -> int | None:
    """Return configured peak_slo_concurrency for a local rig matching base_url, or env override."""
    env_raw = os.environ.get("OPENLLMS_PEAK_SLO_CONCURRENCY", "").strip()
    if env_raw:
        try:
            env_val = int(env_raw)
            if env_val > 0:
                return env_val
        except ValueError:
            pass
    if not (base_url or "").strip():
        return None
    if rigs_path is not None:
        p = Path(rigs_path)
    elif os.environ.get("OPENLLMS_RIGS_PATH", "").strip():
        p = Path(os.environ["OPENLLMS_RIGS_PATH"].strip())
    else:
        p = Path(__file__).resolve().parent.parent / "dashboard" / "local_rigs.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        rigs = doc.get("rigs") if isinstance(doc, dict) else []
        if not isinstance(rigs, list):
            return None
        target_norm = normalize_v1_url(base_url).lower()
        best: int | None = None
        for r in rigs:
            if not isinstance(r, dict):
                continue
            r_url = str(r.get("base_url") or "").strip()
            if not r_url:
                continue
            if normalize_v1_url(r_url).lower() != target_norm:
                continue
            raw_cap = r.get("peak_slo_concurrency")
            if isinstance(raw_cap, bool) or raw_cap in (None, ""):
                continue
            cap_val = int(raw_cap)
            if cap_val > 0 and (best is None or cap_val > best):
                best = cap_val
        return best
    except (OSError, ValueError, TypeError):
        return None


def resolve_local_peak_slo_concurrency(
    provider: str,
    base_url: str,
    stage: str,
    requested_concurrency: int,
    *,
    peak_slo: int | None = None,
) -> int:
    """Resolve slot-aware Peak SLO concurrency for high-capacity local rigs without hurting cloud/default caps."""
    req = max(1, int(requested_concurrency or 1))
    if not is_local_endpoint(provider, base_url):
        return req
    slo = peak_slo if peak_slo is not None else lookup_local_rig_peak_slo(base_url)
    if not slo or slo <= 0:
        return req
    st = (stage or "").strip().lower()
    if st in ("cyan_spaceport_3d",) or st.endswith("_docker") or st == "aa_briefcase_lite":
        return 1
    if st in ("math_500", "global_mmlu_lite"):
        return min(max(slo * 2, 32), 64) if slo >= 24 else min(slo, 32)
    if st in (
        "iq", "mac_bench", "screen", "holdout", "ifbench-all", "omniscience-all",
        "benchcad", "svg",
        "analyst_agent_re", "automation_bench_re", "calendar_bench_re",
    ):
        return min(slo, 64)
    if st in ("healthbench", "personality_bench_re"):
        return min(slo, 32)
    if st in ("hle_diamond", "livecode_local"):
        return min(slo, 40)
    if st in ("code2video_re", "voxel_worlds_re", "aa_3d_re"):
        return min(slo, 12)
    if st in ("mmmu_pro", "vials_vision", "screenspot_pro"):
        return min(slo, 24) if slo >= 32 else min(slo, 8)
    if st == "aa_lcr":
        return min(slo, 8) if slo >= 28 else min(slo, max(2, slo // 4))
    if st == "mlcr_aa":
        return min(slo, 10) if slo >= 28 else min(slo, max(4, slo // 3))
    if st == "browser_cua_re":
        return min(slo, 6)
    return min(slo, 64)


def is_local_endpoint(provider: str, url: str = "") -> bool:
    """Return True for local / LAN OpenAI-compatible servers, False for public cloud endpoints."""
    prov = (provider or "local").strip().lower()
    if prov == "local":
        return True
    if prov != "openai-compat":
        return False
    host = (urllib.parse.urlsplit(url or "").hostname or "").strip().lower()
    if not host or host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_private or ip.is_loopback or ip.is_link_local)
    except ValueError:
        return False


def default_auth_mode_for(provider: str) -> str:
    if is_cli_provider(provider):
        return "cli_headless"
    if provider == "local":
        return "none"
    return "api_key"


def transport_for(provider: str, auth_mode: str = "") -> str:
    p = provider or "local"
    am = auth_mode or default_auth_mode_for(p)
    if p == "local":
        return "http-v1"
    if is_cli_provider(p):
        return "cli-headless"
    if am == "oauth_adc":
        return "oauth-adc"
    if am == "bearer_oauth":
        return "oauth-bearer"
    return "api-native"


def normalize_v1_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urllib.parse.urlsplit(raw)
    path = parts.path.rstrip("/")
    for suffix in ("/chat/completions", "/messages"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    if not path:
        path = "/v1"
    elif not (re.search(r"/v\d+$", path) or path.endswith("/v1beta/openai") or path.endswith("/endpoints/openapi")):
        path += "/v1"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _fetch_token_via_cmd(token_cmd: str, timeout_s: int = 20) -> str:
    argv = shlex.split(token_cmd, posix=(os.name != "nt"))
    if os.name == "nt":
        argv = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'") else t for t in argv]
    if not argv:
        raise ValueError("Empty --token-cmd")
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Token command timed out after {timeout_s}s") from None
    except OSError as exc:
        raise RuntimeError(f"Token command failed to launch: {type(exc).__name__}") from None
    if proc.returncode != 0:
        # Never echo token-helper stdout into errors (could contain an opaque credential).
        err = redact_secrets((proc.stderr or "").strip())[:240]
        raise RuntimeError(f"Token command failed (rc={proc.returncode}): {err or 'no stderr'}")
    tok = (proc.stdout or "").strip().splitlines()
    if not tok or not tok[0].strip():
        raise RuntimeError("Token command returned empty stdout")
    return tok[0].strip()


def find_cli_binary(name: str, override_path: str = "") -> str | None:
    """Locate an official CLI binary across process PATH, live Windows Registry PATH, and standard dirs."""
    if override_path:
        expanded = os.path.expandvars(os.path.expanduser(override_path.strip()))
        p_exp = Path(expanded)
        if p_exp.is_file():
            return str(p_exp.resolve())
        found_ov = shutil.which(expanded)
        if found_ov:
            return found_ov
        return None
    if not name:
        return None
    direct = shutil.which(name)
    if direct:
        return direct

    extra_dirs: list[str] = []
    if sys.platform == "win32":
        try:
            import winreg

            for root_key, subkey in (
                (winreg.HKEY_CURRENT_USER, r"Environment"),
                (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            ):
                try:
                    with winreg.OpenKey(root_key, subkey) as key:
                        raw_path, _ = winreg.QueryValueEx(key, "Path")
                        if isinstance(raw_path, str):
                            for entry in raw_path.split(os.pathsep):
                                exp = os.path.expandvars(entry.strip())
                                if exp and exp not in extra_dirs:
                                    extra_dirs.append(exp)
                except OSError:
                    continue
        except ImportError:
            pass
        for raw_dir in (
            r"%LOCALAPPDATA%\Programs\OpenAI\Codex\bin",
            r"%APPDATA%\npm",
            r"%USERPROFILE%\.local\bin",
            r"%USERPROFILE%\.cargo\bin",
            r"%USERPROFILE%\.bun\bin",
            r"%LOCALAPPDATA%\Microsoft\WinGet\Links",
            r"%USERPROFILE%\scoop\shims",
        ):
            exp = os.path.expandvars(raw_dir)
            if exp and exp not in extra_dirs:
                extra_dirs.append(exp)
    else:
        for raw_dir in (
            "~/.local/bin",
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "~/.npm-global/bin",
            "~/.bun/bin",
            "~/.cargo/bin",
        ):
            exp = os.path.expanduser(raw_dir)
            if exp and exp not in extra_dirs:
                extra_dirs.append(exp)

    if extra_dirs:
        return shutil.which(name, path=os.pathsep.join(extra_dirs))
    return None


def _fetch_google_adc_token(timeout_s: int = 20) -> str:
    """Resolve Google Application Default Credentials OAuth access token via official SDK or gcloud CLI."""
    try:
        import google.auth  # type: ignore
        import google.auth.transport.requests  # type: ignore

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google.auth.transport.requests.Request())
        if creds.token:
            return str(creds.token)
    except Exception:
        pass

    gcloud = find_cli_binary("gcloud")
    if not gcloud:
        raise RuntimeError(
            "Google ADC OAuth unavailable: install google-auth or gcloud CLI and run "
            "'gcloud auth application-default login'."
        )
    proc = subprocess.run(
        [gcloud, "auth", "application-default", "print-access-token"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        shell=False,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        err = redact_secrets((proc.stderr or "").strip())[:240]
        raise RuntimeError(f"gcloud ADC token lookup failed (rc={proc.returncode}): {err}")
    return proc.stdout.strip().splitlines()[0].strip()


def resolve_api_key(
    provider: str,
    api_key: str = "",
    api_key_env: str = "",
    auth_mode: str = "",
    token_cmd: str = "",
) -> str:
    """Resolve an API key or OAuth bearer token without logging or leaking secrets."""
    p = provider or "local"
    am = auth_mode or default_auth_mode_for(p)
    if am not in AUTH_MODES:
        raise ValueError(f"Unsupported auth_mode {am!r}. Choose from {AUTH_MODES}.")
    if is_cli_provider(p):
        return api_key or "cli-bridge"
    if am == "none":
        if api_key_env:
            env_val = os.environ.get(api_key_env, "").strip()
            if env_val:
                return env_val
        if api_key and api_key != "local":
            return api_key
        # Explicitly unauthenticated mode never reads ambient OPENLLMS_API_KEY.
        return "local"
    if api_key and api_key not in ("", "local"):
        return api_key
    if am == "oauth_adc":
        if token_cmd:
            return _fetch_token_via_cmd(token_cmd)
        if api_key_env:
            env_val = os.environ.get(api_key_env, "").strip()
            if not env_val:
                raise ValueError(f"Environment variable {api_key_env!r} is not set for auth_mode='oauth_adc'")
            return env_val
        if p == "google":
            return _fetch_google_adc_token()
        raise ValueError("auth_mode='oauth_adc' is only built-in for provider='google' (or supply --token-cmd)")
    if am == "bearer_oauth":
        if token_cmd:
            return _fetch_token_via_cmd(token_cmd)
        if api_key_env:
            env_val = os.environ.get(api_key_env, "").strip()
            if not env_val:
                raise ValueError(f"Environment variable {api_key_env!r} is not set for auth_mode='bearer_oauth'")
            return env_val
        raise ValueError(
            f"Missing OAuth bearer token for provider={p!r}: set --api-key-env or supply --token-cmd"
        )
    # Standard api_key mode
    if api_key_env:
        val = os.environ.get(api_key_env, "").strip()
        if val:
            return val
        raise ValueError(f"Environment variable {api_key_env!r} is not set for provider={p!r}")
    for env_name in DEFAULT_API_KEY_ENVS.get(p, ()):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    if p == "local":
        return api_key or "local"
    expected = api_key_env or " or ".join(DEFAULT_API_KEY_ENVS.get(p, ("API_KEY",)))
    raise ValueError(f"Missing API key for provider={p!r}. Set {expected}.")


def resolve_openai_compat_target(
    provider: str,
    model: str,
    url: str = "",
    auth_mode: str = "",
    api_key: str = "",
    api_key_env: str = "",
    token_cmd: str = "",
    bridge_url: str = "",
    bridge_token: str = "",
) -> dict[str, Any]:
    """Resolve an OpenAI-compatible HTTP endpoint target for mac_bench / quant_compare."""
    p = provider or "local"
    if p not in PROVIDERS:
        raise ValueError(f"Unsupported provider {p!r}. Choose from {PROVIDERS}.")
    am = auth_mode or default_auth_mode_for(p)
    if am not in AUTH_MODES:
        raise ValueError(f"Unsupported auth_mode {am!r}. Choose from {AUTH_MODES}.")
    transport = transport_for(p, am)

    if is_cli_provider(p):
        if bridge_url:
            return {
                "base_url": normalize_v1_url(bridge_url),
                "api_key": bridge_token or "cli-bridge",
                "transport": "cli-headless",
                "needs_bridge": False,
                "bridge_mode": p,
                "send_template_kwargs": False,
            }
        return {
            "base_url": "",
            "api_key": "cli-bridge",
            "transport": "cli-headless",
            "needs_bridge": True,
            "bridge_mode": p,
            "send_template_kwargs": False,
        }

    if p == "anthropic":
        if bridge_url:
            return {
                "base_url": normalize_v1_url(bridge_url),
                "api_key": bridge_token or "anthropic-bridge",
                "transport": transport,
                "needs_bridge": False,
                "bridge_mode": "anthropic",
                "send_template_kwargs": False,
            }
        return {
            "base_url": normalize_v1_url(url) if url else DEFAULT_BASE_URLS["anthropic"],
            "api_key": "",
            "transport": transport,
            "needs_bridge": True,
            "bridge_mode": "anthropic",
            "send_template_kwargs": False,
        }

    if p == "google" and am == "oauth_adc":
        if bridge_url:
            return {
                "base_url": normalize_v1_url(bridge_url),
                "api_key": bridge_token or "vertex-bridge",
                "transport": "oauth-adc",
                "needs_bridge": False,
                "bridge_mode": "google-vertex",
                "send_template_kwargs": False,
            }
        return {
            "base_url": url or "",
            "api_key": "",
            "transport": "oauth-adc",
            "needs_bridge": True,
            "bridge_mode": "google-vertex",
            "send_template_kwargs": False,
        }

    if p in ("local", "openai-compat"):
        if not url:
            raise ValueError(f"--url is required for provider={p!r}")
        base_url = normalize_v1_url(url)
    else:
        base_url = normalize_v1_url(url) if url else DEFAULT_BASE_URLS[p]

    key = resolve_api_key(p, api_key=api_key, api_key_env=api_key_env, auth_mode=am, token_cmd=token_cmd)
    return {
        "base_url": base_url,
        "api_key": key,
        "transport": transport,
        "needs_bridge": False,
        "bridge_mode": "",
        "send_template_kwargs": not is_cloud_or_strict_openai(p),
    }


def resolve_inspect_target(
    provider: str,
    model: str,
    url: str = "",
    auth_mode: str = "",
    api_key: str = "",
    api_key_env: str = "",
    token_cmd: str = "",
    bridge_url: str = "",
    bridge_token: str = "",
) -> dict[str, Any]:
    """Resolve an inspect_ai get_model() spec for any local, cloud API, OAuth, or CLI target."""
    p = provider or "local"
    if p not in PROVIDERS:
        raise ValueError(f"Unsupported provider {p!r}. Choose from {PROVIDERS}.")
    am = auth_mode or default_auth_mode_for(p)
    if am not in AUTH_MODES:
        raise ValueError(f"Unsupported auth_mode {am!r}. Choose from {AUTH_MODES}.")
    transport = transport_for(p, am)

    if is_cli_provider(p):
        b_url = normalize_v1_url(bridge_url) if bridge_url else ""
        return {
            "model_spec": f"openai-api/local/{model}",
            "base_url": b_url,
            "api_key": bridge_token or "cli-bridge",
            "transport": "cli-headless",
            "needs_bridge": not bool(b_url),
            "bridge_mode": p,
            "send_template_kwargs": False,
        }

    if p == "local":
        if not url:
            raise ValueError("--url is required for provider='local'")
        eff_am = am if (auth_mode == "api_key" or token_cmd or api_key_env or am in ("bearer_oauth", "oauth_adc") or (api_key and api_key != "local")) else "none"
        key = resolve_api_key(p, api_key=api_key, api_key_env=api_key_env, auth_mode=eff_am, token_cmd=token_cmd)
        return {
            "model_spec": f"openai-api/local/{model}",
            "base_url": normalize_v1_url(url),
            "api_key": key,
            "transport": "http-v1",
            "needs_bridge": False,
            "bridge_mode": "",
            "send_template_kwargs": True,
        }

    if p == "openai-compat":
        if not url:
            raise ValueError("--url is required for provider='openai-compat'")
        key = resolve_api_key(p, api_key=api_key, api_key_env=api_key_env, auth_mode=am, token_cmd=token_cmd)
        return {
            "model_spec": f"openai-api/compat/{model}",
            "base_url": normalize_v1_url(url),
            "api_key": key,
            "transport": transport,
            "needs_bridge": False,
            "bridge_mode": "",
            "send_template_kwargs": False,
        }

    if p == "google" and am == "oauth_adc":
        # Inspect natively supports Vertex AI via ADC when GOOGLE_CLOUD_PROJECT is configured.
        if token_cmd or api_key_env:
            return {
                "model_spec": f"openai-api/google-vertex/{model}",
                "base_url": "",
                "api_key": "",
                "transport": "oauth-adc",
                "needs_bridge": True,
                "bridge_mode": "google-vertex",
                "send_template_kwargs": False,
            }
        key = api_key if (api_key and api_key != "local") else ""
        return {
            "model_spec": f"google/vertex/{model}",
            "base_url": normalize_v1_url(url) if url else "",
            "api_key": key,
            "transport": "oauth-adc",
            "needs_bridge": False,
            "bridge_mode": "",
            "send_template_kwargs": False,
        }

    key = resolve_api_key(p, api_key=api_key, api_key_env=api_key_env, auth_mode=am, token_cmd=token_cmd)
    if p == "xai":
        # Use openai-api/xai for broad inspect_ai version compatibility across xAI endpoints.
        return {
            "model_spec": f"openai-api/xai/{model}",
            "base_url": normalize_v1_url(url) if url else DEFAULT_BASE_URLS["xai"],
            "api_key": key,
            "transport": transport,
            "needs_bridge": False,
            "bridge_mode": "",
            "send_template_kwargs": False,
        }
    if p == "openrouter":
        return {
            "model_spec": f"openrouter/{model}",
            "base_url": normalize_v1_url(url) if url else DEFAULT_BASE_URLS["openrouter"],
            "api_key": key,
            "transport": transport,
            "needs_bridge": False,
            "bridge_mode": "",
            "send_template_kwargs": False,
        }
    return {
        "model_spec": f"{p}/{model}",
        "base_url": normalize_v1_url(url) if url else "",
        "api_key": key,
        "transport": transport,
        "needs_bridge": False,
        "bridge_mode": "",
        "send_template_kwargs": False,
    }


def apply_inspect_env(provider: str, target: dict[str, Any]) -> None:
    """Populate the exact environment variables expected by inspect_ai providers without logging values."""
    spec = str(target.get("model_spec") or "")
    key = str(target.get("api_key") or "")
    base_url = str(target.get("base_url") or "")
    if spec.startswith("openai-api/local/"):
        os.environ["LOCAL_BASE_URL"] = base_url
        os.environ["LOCAL_API_KEY"] = key or "local"
    elif spec.startswith("openai-api/compat/"):
        os.environ["COMPAT_BASE_URL"] = base_url
        os.environ["COMPAT_API_KEY"] = key
    elif spec.startswith("openai-api/xai/"):
        os.environ["XAI_BASE_URL"] = base_url or DEFAULT_BASE_URLS["xai"]
        if key:
            os.environ["XAI_API_KEY"] = key
    elif provider == "openai":
        if base_url:
            os.environ["OPENAI_BASE_URL"] = base_url
        if key and key != "local":
            os.environ["OPENAI_API_KEY"] = key
    elif provider == "anthropic":
        if base_url:
            clean_ant = base_url.rstrip("/")
            if clean_ant.endswith("/v1"):
                clean_ant = clean_ant[:-3]
            os.environ["ANTHROPIC_BASE_URL"] = clean_ant
        if key and key != "local":
            os.environ["ANTHROPIC_API_KEY"] = key
    elif provider == "google" and not spec.startswith("google/vertex/"):
        if key and key != "local":
            os.environ["GEMINI_API_KEY"] = key
            os.environ["GOOGLE_API_KEY"] = key
    elif provider == "openrouter":
        if base_url:
            os.environ["OPENROUTER_BASE_URL"] = base_url
        if key and key != "local":
            os.environ["OPENROUTER_API_KEY"] = key
