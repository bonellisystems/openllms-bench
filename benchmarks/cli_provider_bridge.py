#!/usr/bin/env python3
"""Sanctioned loopback-only OpenAI /v1 bridge for official vendor CLIs and non-OpenAI Cloud APIs.

Modes:
  - cli-claude    : Official `claude -p --output-format json --no-session-persistence --tools ""`
  - cli-gemini    : Official `gemini -p "" -m <model> -o json --approval-mode plan`
  - cli-codex     : Official `codex exec --model <model> --sandbox read-only --json -`
  - cli-custom    : User-supplied argv template list (no shell=True, prompt on stdin)
  - anthropic     : Official Anthropic Messages API (/v1/messages) -> OpenAI /v1/chat/completions
  - google-vertex : Google Vertex AI OpenAI-compatible endpoint with ADC OAuth bearer token

Security invariants:
  - Binds strictly to 127.0.0.1 or localhost (refuses any non-loopback host).
  - Requires a per-instance random bearer token on every request.
  - Feeds prompts exclusively over stdin to CLI subprocesses (never argv, never shell=True).
  - Returns HTTP 400 if tools/tool_choice are sent over cli-headless transport.
  - Never fabricates token counts: emits usage ONLY when upstream reports exact integers.
"""
from __future__ import annotations

import argparse
import email.utils
import json
import math
import os
import random
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit, urlunsplit

try:
    from .provider_router import find_cli_binary, redact_secrets, resolve_api_key
except ImportError:
    from provider_router import find_cli_binary, redact_secrets, resolve_api_key

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
VALID_MODES = ("cli-claude", "cli-gemini", "cli-codex", "cli-custom", "anthropic", "google-vertex")
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$")
_ANTHROPIC_ADAPTIVE_THINKING_RE = re.compile(
    r"claude-(?:(?:opus|sonnet|haiku|fable|mythos)-)?(?:(?:[5-9]|[1-9]\d)(?:[-.\s]|$)|4[-.](?:[7-9]|[1-9]\d)(?![0-9]))",
    re.IGNORECASE,
)
_ANTHROPIC_TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504, 529})
_CLI_MAX_STREAM_BYTES = 8 * 1024 * 1024
_ALL_CLOUD_KEYS = (
    "OPENLLMS_BRIDGE_TOKEN",
    "OPENLLMS_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "XAI_API_KEY",
    "OPENROUTER_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
)


def _extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts)
    return str(content)


def render_messages_for_cli(messages: list[dict[str, Any]], *, separate_system: bool = False) -> tuple[str, str]:
    """Render OpenAI chat messages into (system_prompt, stdin_prompt)."""
    sys_parts: list[str] = []
    convo_parts: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").lower()
        txt = _extract_text(m.get("content"))
        if role == "system":
            if txt.strip():
                sys_parts.append(txt.strip())
        elif role == "user":
            convo_parts.append(txt)
        elif role == "assistant":
            convo_parts.append(f"[Previous Assistant Reply]\n{txt}")
        else:
            convo_parts.append(f"[{role.capitalize()}]\n{txt}")

    system_text = "\n\n".join(sys_parts)
    if len(messages) == 1 and str(messages[0].get("role") or "").lower() == "user":
        return "", convo_parts[0] if convo_parts else ""
    if separate_system and len(system_text) <= 4000:
        if len(convo_parts) == 1:
            return system_text, convo_parts[0]
        return system_text, "\n\n".join(convo_parts)
    merged: list[str] = []
    if system_text:
        merged.append(f"[System Instructions]\n{system_text}")
    merged.extend(convo_parts)
    return "", "\n\n".join(merged)


def _int_or_none(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        return None
    return val


class _BridgeAuthError(ValueError):
    """Raised on explicit credential/authentication failure (maps to HTTP 401)."""


def _extract_usage_from_claude(obj: dict[str, Any]) -> dict[str, Any] | None:
    u = obj.get("usage")
    if not isinstance(u, dict):
        return None
    inp = _int_or_none(u.get("input_tokens"))
    out = _int_or_none(u.get("output_tokens"))
    if inp is None or out is None:
        return None
    cache_read = _int_or_none(u.get("cache_read_input_tokens")) or 0
    cache_create = _int_or_none(u.get("cache_creation_input_tokens")) or 0
    total_in = inp + cache_read + cache_create
    res: dict[str, Any] = {"prompt_tokens": total_in, "completion_tokens": out, "total_tokens": total_in + out}
    if cache_read > 0:
        res["prompt_tokens_details"] = {"cached_tokens": cache_read}
    return res


def _extract_usage_from_gemini(obj: dict[str, Any]) -> dict[str, Any] | None:
    stats = obj.get("stats")
    if not isinstance(stats, dict):
        return None
    models = stats.get("models")
    if not isinstance(models, dict):
        return None
    inp_sum = 0
    out_sum = 0
    th_sum = 0
    saw_any = False
    for m_stats in models.values():
        if not isinstance(m_stats, dict):
            continue
        toks = m_stats.get("tokens")
        if not isinstance(toks, dict):
            continue
        p = _int_or_none(toks.get("prompt"))
        c = _int_or_none(toks.get("candidates"))
        th = _int_or_none(toks.get("thoughts")) or 0
        if p is not None and c is not None:
            inp_sum += p
            out_sum += c + th
            th_sum += th
            saw_any = True
    if not saw_any:
        return None
    res: dict[str, Any] = {"prompt_tokens": inp_sum, "completion_tokens": out_sum, "total_tokens": inp_sum + out_sum}
    if th_sum > 0:
        res["completion_tokens_details"] = {"reasoning_tokens": th_sum}
    return res


def _parse_last_json_object(stdout: str) -> dict[str, Any] | None:
    raw = (stdout or "").strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    dec = json.JSONDecoder()
    last_dict: dict[str, Any] | None = None
    idx = 0
    n = len(raw)
    while idx < n:
        brace = raw.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = dec.raw_decode(raw, brace)
        except ValueError:
            idx = brace + 1
            continue
        if isinstance(obj, dict):
            last_dict = obj
        idx = end
    return last_dict


def _parse_claude_output(stdout: str) -> tuple[str, dict[str, int] | None, str | None]:
    raw = (stdout or "").strip()
    if not raw:
        return "", None, "Claude CLI returned empty stdout"
    obj = _parse_last_json_object(raw)
    if obj is not None:
        if obj.get("is_error"):
            return "", None, redact_secrets(str(obj.get("result") or obj.get("error") or "CLI error"))
        text = obj.get("result")
        if isinstance(text, str):
            return text, _extract_usage_from_claude(obj), None
        return "", None, "Claude CLI JSON output missing string 'result' field"
    return "", None, "Claude CLI returned non-JSON output"


def _parse_gemini_output(stdout: str) -> tuple[str, dict[str, int] | None, str | None]:
    raw = (stdout or "").strip()
    if not raw:
        return "", None, "Gemini CLI returned empty stdout"
    obj = _parse_last_json_object(raw)
    if obj is not None:
        if obj.get("error"):
            return "", None, redact_secrets(str(obj.get("error")))
        for k in ("response", "text", "result"):
            if isinstance(obj.get(k), str):
                return obj[k], _extract_usage_from_gemini(obj), None
        return "", None, "Gemini CLI JSON output missing 'response'/'text'/'result'"
    return raw, None, None


def _extract_cli_error_detail(mode: str, stdout_txt: str, stderr_txt: str) -> str:
    if mode == "cli-codex" and stdout_txt:
        for line in reversed(stdout_txt.splitlines()):
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                ev = json.loads(s)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            if ev.get("type") in ("error", "turn.failed"):
                err_val = ev.get("message")
                if not err_val:
                    raw_err = ev.get("error")
                    if isinstance(raw_err, dict):
                        err_val = raw_err.get("message") or json.dumps(raw_err)
                    else:
                        err_val = raw_err
                if err_val:
                    return redact_secrets(str(err_val).strip())[:400]
    filtered_lines = [
        ln for ln in (stderr_txt or "").splitlines()
        if "configured to ask a human for approval" not in ln.lower()
        and "runs non-interactively and immediately rejects approval requests" not in ln.lower()
    ]
    cleaned_err = "\n".join(filtered_lines).strip()
    if cleaned_err:
        return redact_secrets(cleaned_err[-400:])
    if (stdout_txt or "").strip():
        return redact_secrets(stdout_txt.strip()[-400:])
    return redact_secrets((stderr_txt or "").strip()[-400:])


def _parse_codex_output(stdout: str) -> tuple[str, dict[str, int] | None, str | None]:
    raw = (stdout or "").strip()
    if not raw:
        return "", None, "Codex CLI returned empty stdout"
    last_msg = ""
    usage: dict[str, int] | None = None
    saw_json = False
    saw_turn_completed = False
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        saw_json = True
        etype = ev.get("type")
        if etype == "item.completed":
            item = ev.get("item")
            if isinstance(item, dict) and item.get("type") in ("agent_message", "message"):
                if isinstance(item.get("text"), str):
                    last_msg = item["text"]
                elif isinstance(item.get("content"), list):
                    parts = [str(p.get("text") or "") for p in item["content"] if isinstance(p, dict) and p.get("type") in ("text", "output_text")]
                    if parts:
                        last_msg = "\n".join(parts)
        elif etype == "turn.completed":
            saw_turn_completed = True
            u = ev.get("usage")
            if isinstance(u, dict):
                inp = _int_or_none(u.get("input_tokens"))
                out = _int_or_none(u.get("output_tokens"))
                if inp is not None and out is not None:
                    usage = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}
                    cached = _int_or_none(u.get("cached_input_tokens"))
                    if cached is not None and cached > 0:
                        usage["prompt_tokens_details"] = {"cached_tokens": cached}
                    reas = _int_or_none(u.get("reasoning_output_tokens"))
                    if reas is not None and reas > 0:
                        usage["completion_tokens_details"] = {"reasoning_tokens": reas}
        elif etype in ("error", "turn.failed"):
            err_detail = ev.get("message") or ev.get("error") or "codex turn failed"
            return "", None, redact_secrets(str(err_detail))
        elif isinstance(ev.get("result"), str):
            last_msg = ev["result"]
    if saw_json:
        if not saw_turn_completed or not last_msg:
            return "", None, "Codex CLI JSONL stream incomplete (missing turn.completed or agent_message)"
        return last_msg, usage, None
    return "", None, "Codex CLI returned non-JSON output"


def _kill_proc_tree(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                if proc.poll() is None:
                    try:
                        proc.kill()
                    except OSError:
                        pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass
    except Exception:
        pass


def _build_cli_env(mode: str, api_key_env: str = "") -> dict[str, str]:
    env = os.environ.copy()
    keep = {api_key_env.strip()} if api_key_env and api_key_env.strip() else set()
    for var in _ALL_CLOUD_KEYS:
        if var not in keep:
            env.pop(var, None)
    return env


def _drain_stream_bounded(stream: Any, limit: int = _CLI_MAX_STREAM_BYTES) -> str:
    chunks: list[str] = []
    total = 0
    while True:
        part = stream.read(65536)
        if not part:
            break
        if total < limit:
            take = part[: limit - total]
            chunks.append(take)
            total += len(take)
    return "".join(chunks)


def build_cli_command(
    mode: str,
    model: str,
    *,
    system_prompt: str = "",
    effort: str = "",
    custom_cmd: list[str] | None = None,
    executable: str = "",
) -> list[str]:
    """Construct verified non-interactive argv list (never shell=True, never prompt in argv)."""
    if model and not _MODEL_NAME_RE.fullmatch(model):
        raise ValueError(f"Invalid CLI model identifier: {model!r}")
    if mode == "cli-claude":
        bin_path = find_cli_binary("claude", override_path=executable)
        if not bin_path:
            raise FileNotFoundError("Official 'claude' CLI binary not found on PATH.")
        cmd = [
            bin_path,
            "-p",
            "--output-format", "json",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--tools", "",
        ]
        if model:
            cmd.extend(["--model", model])
        if system_prompt and not system_prompt.startswith("-"):
            cmd.extend(["--system-prompt", system_prompt])
        if effort == "minimal":
            effort = "low"
        if effort and effort in ("low", "medium", "high", "xhigh", "max"):
            cmd.extend(["--effort", effort])
        return cmd

    if mode == "cli-gemini":
        bin_path = find_cli_binary("gemini", override_path=executable)
        if not bin_path:
            raise FileNotFoundError("Official 'gemini' CLI binary not found on PATH.")
        cmd = [bin_path, "-p", "", "-o", "json", "--approval-mode", "plan"]
        if model:
            cmd.extend(["-m", model])
        return cmd

    if mode == "cli-codex":
        bin_path = find_cli_binary("codex", override_path=executable)
        if not bin_path:
            raise FileNotFoundError("Official 'codex' CLI binary not found on PATH.")
        codex_workdir = os.path.join(tempfile.gettempdir(), "openllms_codex_sandbox")
        os.makedirs(codex_workdir, exist_ok=True)
        cmd = [
            bin_path,
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--sandbox", "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "--no-subagents",
            "-C", codex_workdir,
            "--json",
        ]
        if effort == "minimal":
            effort = "low"
        if effort in ("low", "medium", "high", "xhigh", "max", "ultra"):
            cmd.extend(["-c", f"model_reasoning_effort={effort}"])
        if model:
            cmd.extend(["-m", model])
        cmd.append("-")
        return cmd

    if mode == "cli-custom":
        if not custom_cmd or not isinstance(custom_cmd, list) or not all(isinstance(x, str) for x in custom_cmd):
            raise ValueError("cli-custom requires a non-empty list of argv strings.")
        return [tok.replace("{model}", model).replace("{effort}", effort or "") for tok in custom_cmd]

    raise ValueError(f"Unsupported CLI mode: {mode!r}")


def _make_openai_response(
    model: str,
    text: str,
    usage: dict[str, int] | None = None,
    finish_reason: str = "stop",
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning_content: str | None = None,
    reasoning_details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": text}
    if tool_calls:
        msg["tool_calls"] = tool_calls
        if finish_reason == "stop":
            finish_reason = "tool_calls"
    if reasoning_content:
        msg["reasoning_content"] = reasoning_content
    if reasoning_details:
        msg["reasoning_details"] = reasoning_details
    resp: dict[str, Any] = {
        "id": f"chatcmpl-bridge-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
    }
    if usage is not None:
        resp["usage"] = usage
    return resp


def _has_image_content(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


def _fit_anthropic_base64_image(media_type: str, b64: str, max_b64_bytes: int = 4_800_000) -> tuple[str, str]:
    """Downscale/re-encode oversized base64 images so Anthropic API accepts them."""
    eff_mime = media_type or "image/png"
    if len(b64) <= max_b64_bytes:
        return eff_mime, b64
    import base64
    import io
    from PIL import Image

    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as img:
        if img.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb = bg
        else:
            rgb = img.convert("RGB")
        for max_side, quality in ((2048, 85), (1536, 80), (1280, 75), (1024, 70), (768, 60)):
            work = rgb.copy()
            if max(work.size) > max_side:
                work.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=quality, optimize=True)
            new_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            if len(new_b64) <= max_b64_bytes:
                return "image/jpeg", new_b64
        return "image/jpeg", new_b64


def _openai_content_to_anthropic_blocks(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str) and part:
                blocks.append({"type": "text", "text": part})
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype == "text":
                    txt = str(part.get("text") or "")
                    if txt:
                        blocks.append({"type": "text", "text": txt})
                elif ptype == "image_url":
                    url = str((part.get("image_url") or {}).get("url") or "")
                    if url.startswith("data:") and ";base64," in url:
                        hdr, b64 = url[5:].split(";base64,", 1)
                        fit_mime, fit_b64 = _fit_anthropic_base64_image(hdr or "image/png", b64)
                        blocks.append({
                            "type": "image",
                            "source": {"type": "base64", "media_type": fit_mime, "data": fit_b64},
                        })
                    elif url.startswith("http"):
                        blocks.append({"type": "image", "source": {"type": "url", "url": url}})
    return blocks


def _write_sse_completion(
    handler: BaseHTTPRequestHandler,
    model: str,
    message: dict[str, Any],
    usage: dict[str, int] | None,
    transport: str,
    finish_reason: str = "stop",
) -> None:
    cid = f"chatcmpl-bridge-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("X-OpenLLMs-Transport", transport)
        handler.send_header("X-OpenLLMs-Synthetic-Stream", "true")
        handler.end_headers()

        delta: dict[str, Any] = {"role": "assistant"}
        if message.get("reasoning_content"):
            delta["reasoning_content"] = str(message["reasoning_content"])
        if message.get("reasoning_details"):
            delta["reasoning_details"] = message["reasoning_details"]
        if message.get("content") is not None:
            delta["content"] = str(message.get("content") or "")
        if message.get("tool_calls"):
            delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(message["tool_calls"])]
        first_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        end_chunk: dict[str, Any] = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        if usage is not None:
            end_chunk["usage"] = usage
        for obj in (first_chunk, end_chunk):
            handler.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        pass


class _BridgeState:
    def __init__(
        self,
        *,
        mode: str,
        token: str,
        default_model: str = "",
        max_concurrency: int = 2,
        timeout_s: int = 600,
        custom_cmd: list[str] | None = None,
        cli_path: str = "",
        api_key: str = "",
        api_key_env: str = "",
        auth_mode: str = "api_key",
        token_cmd: str = "",
        upstream_url: str = "",
        vertex_project: str = "",
        vertex_location: str = "",
    ) -> None:
        self.mode = mode
        self.token = token
        self.default_model = default_model
        self.sem = threading.Semaphore(max(1, int(max_concurrency)))
        self.timeout_s = max(10, int(timeout_s))
        self.custom_cmd = custom_cmd
        self.cli_path = cli_path
        self.api_key = api_key
        self.api_key_env = api_key_env
        self.auth_mode = auth_mode
        self.token_cmd = token_cmd
        self.upstream_url = upstream_url.rstrip("/")
        self.vertex_project = vertex_project or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self.vertex_location = (vertex_location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "").strip() or "global"
        self._adc_lock = threading.Lock()
        self._adc_token = ""
        self._adc_expiry = 0.0
        self._anth_tok_lock = threading.Lock()
        self._anth_tok = ""
        self._anth_tok_expiry = 0.0
        self.transport = "cli-headless" if mode.startswith("cli-") else ("oauth-adc" if mode == "google-vertex" else "api-native")

    def handle_cli(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if body.get("tools") or body.get("tool_choice") or body.get("functions"):
            return (
                400,
                {
                    "error": {
                        "message": "CLI headless transport does not support native OpenAI tool_calls schema; use API provider for tool-calling benchmarks.",
                        "type": "unsupported_transport_feature",
                    }
                },
            )
        model = str(body.get("model") or self.default_model or "")
        messages = body.get("messages") or []
        if not isinstance(messages, list):
            return 400, {"error": {"message": "messages must be a list", "type": "invalid_request_error"}}
        if _has_image_content(messages):
            return (
                400,
                {
                    "error": {
                        "message": "CLI headless transport does not support vision image_url inputs; use API provider.",
                        "type": "unsupported_transport_feature",
                    }
                },
            )
        effort = str(body.get("reasoning_effort") or "").lower()
        if effort == "none":
            effort = ""
        # Keep all prompt content (including system instructions) off argv on cli-claude.
        sep_sys = False
        sys_prompt, stdin_prompt = render_messages_for_cli(messages, separate_system=sep_sys)
        try:
            cmd = build_cli_command(
                self.mode,
                model,
                system_prompt=sys_prompt,
                effort=effort,
                custom_cmd=self.custom_cmd,
                executable=self.cli_path,
            )
        except (FileNotFoundError, ValueError) as exc:
            return 500, {"error": {"message": redact_secrets(str(exc)), "type": "cli_unavailable"}}

        with self.sem:
            proc: subprocess.Popen[str] | None = None
            out_box: list[str] = [""]
            err_box: list[str] = [""]
            try:
                popen_kw: dict[str, Any] = {
                    "stdin": subprocess.PIPE,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.PIPE,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "env": _build_cli_env(self.mode, api_key_env=self.api_key_env),
                    "shell": False,
                }
                if os.name != "nt":
                    popen_kw["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kw)

                def _write_stdin() -> None:
                    try:
                        if proc and proc.stdin:
                            proc.stdin.write(stdin_prompt)
                            proc.stdin.close()
                    except OSError:
                        pass

                def _read_out() -> None:
                    if proc and proc.stdout:
                        out_box[0] = _drain_stream_bounded(proc.stdout)

                def _read_err() -> None:
                    if proc and proc.stderr:
                        err_box[0] = _drain_stream_bounded(proc.stderr)

                t_in = threading.Thread(target=_write_stdin, daemon=True)
                t_out = threading.Thread(target=_read_out, daemon=True)
                t_err = threading.Thread(target=_read_err, daemon=True)
                t_in.start()
                t_out.start()
                t_err.start()
                try:
                    rc = proc.wait(timeout=self.timeout_s)
                except subprocess.TimeoutExpired:
                    _kill_proc_tree(proc)
                    t_in.join(timeout=1.0)
                    t_out.join(timeout=1.0)
                    t_err.join(timeout=1.0)
                    return 504, {"error": {"message": f"CLI timed out after {self.timeout_s}s", "type": "timeout"}}
                t_in.join(timeout=2.0)
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
            except OSError as exc:
                return 500, {"error": {"message": redact_secrets(str(exc)), "type": "cli_exec_error"}}
            finally:
                if proc is not None:
                    if proc.poll() is None:
                        _kill_proc_tree(proc)
                    for stream in (proc.stdin, proc.stdout, proc.stderr):
                        if stream is not None:
                            try:
                                stream.close()
                            except Exception:
                                pass

        stdout_txt, stderr_txt = out_box[0], err_box[0]
        if rc != 0:
            detail = _extract_cli_error_detail(self.mode, stdout_txt, stderr_txt)
            low = detail.lower()
            if any(tok in low for tok in ("usage limit", "rate limit", "quota exceeded")):
                return 429, {"error": {"message": f"CLI exited {rc}: {detail}", "type": "rate_limit_error"}}
            return 502, {"error": {"message": f"CLI exited {rc}: {detail}", "type": "cli_error"}}

        if self.mode == "cli-claude":
            text, usage, err = _parse_claude_output(stdout_txt)
        elif self.mode == "cli-gemini":
            text, usage, err = _parse_gemini_output(stdout_txt)
        elif self.mode == "cli-codex":
            text, usage, err = _parse_codex_output(stdout_txt)
        else:
            text, usage, err = (stdout_txt or "").strip(), None, None

        if err:
            return 502, {"error": {"message": err, "type": "cli_error"}}
        return 200, _make_openai_response(model or self.mode, text, usage=usage)

    def _get_anthropic_auth_key(self) -> str:
        if self.auth_mode in ("oauth_adc", "bearer_oauth"):
            with self._anth_tok_lock:
                if self._anth_tok and time.monotonic() < self._anth_tok_expiry:
                    return self._anth_tok
                try:
                    tok = resolve_api_key("anthropic", api_key=self.api_key, api_key_env=self.api_key_env, auth_mode=self.auth_mode, token_cmd=self.token_cmd)
                except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    raise _BridgeAuthError(str(exc)) from exc
                self._anth_tok = tok
                self._anth_tok_expiry = time.monotonic() + 2700.0
                return tok
        try:
            return resolve_api_key("anthropic", api_key=self.api_key, api_key_env=self.api_key_env, auth_mode=self.auth_mode, token_cmd=self.token_cmd)
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            raise _BridgeAuthError(str(exc)) from exc

    def _invalidate_anthropic_auth_key(self, failed_tok: str) -> None:
        with self._anth_tok_lock:
            if self._anth_tok == failed_tok:
                self._anth_tok = ""
                self._anth_tok_expiry = 0.0

    def handle_anthropic(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        model = str(body.get("model") or self.default_model)
        messages_in = body.get("messages")
        if messages_in is None:
            messages_in = []
        if not isinstance(messages_in, list):
            return 400, {"error": {"message": "messages must be a list", "type": "invalid_request_error"}}
        sys_parts: list[str] = []
        anth_msgs: list[dict[str, Any]] = []

        def _append_msg(role: str, blocks: list[dict[str, Any]]) -> None:
            if not blocks:
                return
            if anth_msgs and anth_msgs[-1]["role"] == role:
                prev = anth_msgs[-1]["content"]
                if isinstance(prev, list):
                    prev.extend(blocks)
                else:
                    anth_msgs[-1]["content"] = [{"type": "text", "text": str(prev)}, *blocks]
            else:
                anth_msgs.append({"role": role, "content": blocks})

        for m in messages_in:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").lower()
            if role in ("system", "developer"):
                txt = _extract_text(m.get("content"))
                if txt:
                    sys_parts.append(txt)
            elif role == "tool":
                _append_msg("user", [{
                    "type": "tool_result",
                    "tool_use_id": str(m.get("tool_call_id") or "call_0"),
                    "content": _extract_text(m.get("content")),
                }])
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                for rd in m.get("reasoning_details") or []:
                    if not isinstance(rd, dict):
                        continue
                    rtype = rd.get("type")
                    if rtype == "thinking" and isinstance(rd.get("thinking"), str):
                        blocks.append(dict(rd))
                    elif rtype == "redacted_thinking" and "data" in rd:
                        blocks.append(dict(rd))
                blocks.extend(_openai_content_to_anthropic_blocks(m.get("content")))
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        inp = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except (ValueError, TypeError):
                        return 400, {"error": {"message": f"Invalid JSON tool arguments for {fn.get('name')!r}", "type": "invalid_request_error"}}
                    if not isinstance(inp, dict):
                        return 400, {"error": {"message": f"Tool arguments for {fn.get('name')!r} must be a JSON object", "type": "invalid_request_error"}}
                    blocks.append({
                        "type": "tool_use",
                        "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                        "name": str(fn.get("name") or ""),
                        "input": inp,
                    })
                _append_msg("assistant", blocks)
            elif role == "user":
                _append_msg("user", _openai_content_to_anthropic_blocks(m.get("content")))
            else:
                return 400, {"error": {"message": f"Unsupported message role {role!r}", "type": "invalid_request_error"}}

        effort = str(body.get("reasoning_effort") or "").lower()
        thinking_on = effort in ("minimal", "low", "medium", "high", "xhigh", "max")

        raw_mt = body.get("max_tokens")
        raw_mct = body.get("max_completion_tokens")
        if raw_mt is not None and (isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt <= 0):
            return 400, {"error": {"message": "max_tokens must be a positive integer", "type": "invalid_request_error"}}
        if raw_mct is not None and (isinstance(raw_mct, bool) or not isinstance(raw_mct, int) or raw_mct <= 0):
            return 400, {"error": {"message": "max_completion_tokens must be a positive integer", "type": "invalid_request_error"}}
        if raw_mt is not None and raw_mct is not None and raw_mt != raw_mct:
            return 400, {"error": {"message": "Conflicting max_tokens and max_completion_tokens", "type": "invalid_request_error"}}
        default_max_tok = 16384 if thinking_on else 8192
        max_tok = raw_mct if raw_mct is not None else (raw_mt if raw_mt is not None else default_max_tok)
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tok,
            "messages": anth_msgs or [{"role": "user", "content": [{"type": "text", "text": ""}]}],
        }
        if sys_parts:
            payload["system"] = "\n\n".join(sys_parts)
        stop_val = body.get("stop")
        if isinstance(stop_val, str) and stop_val:
            payload["stop_sequences"] = [stop_val]
        elif isinstance(stop_val, list):
            stops = [s for s in stop_val if isinstance(s, str) and s]
            if stops:
                payload["stop_sequences"] = stops

        tc_opt = body.get("tool_choice")
        disable_parallel = body.get("parallel_tool_calls") is False
        forced_tool = False
        if body.get("tools"):
            anth_tools: list[dict[str, Any]] = []
            for t in body["tools"]:
                if isinstance(t, dict) and t.get("type") == "function":
                    fn = t.get("function") or {}
                    anth_tools.append({
                        "name": str(fn.get("name") or ""),
                        "description": str(fn.get("description") or ""),
                        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                    })
            if anth_tools:
                payload["tools"] = anth_tools
                if tc_opt == "none":
                    payload["tool_choice"] = {"type": "none"}
                elif tc_opt == "auto":
                    tc_obj: dict[str, Any] = {"type": "auto"}
                    if disable_parallel:
                        tc_obj["disable_parallel_tool_use"] = True
                    payload["tool_choice"] = tc_obj
                elif tc_opt == "required":
                    forced_tool = True
                    tc_obj = {"type": "any"}
                    if disable_parallel:
                        tc_obj["disable_parallel_tool_use"] = True
                    payload["tool_choice"] = tc_obj
                elif isinstance(tc_opt, dict) and (tc_opt.get("function") or {}).get("name"):
                    forced_tool = True
                    tc_obj = {"type": "tool", "name": str(tc_opt["function"]["name"])}
                    if disable_parallel:
                        tc_obj["disable_parallel_tool_use"] = True
                    payload["tool_choice"] = tc_obj
                elif disable_parallel:
                    payload["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}

        is_adaptive_claude = bool(_ANTHROPIC_ADAPTIVE_THINKING_RE.search(model))
        if thinking_on:
            if forced_tool:
                return 400, {"error": {"message": "Forced tool_choice ('required'/named) is incompatible with Anthropic extended thinking", "type": "invalid_request_error"}}
            if is_adaptive_claude:
                adaptive_effort = "low" if effort == "minimal" else effort
                payload["thinking"] = {"type": "adaptive"}
                payload["output_config"] = {"effort": adaptive_effort}
            else:
                budgets = {"minimal": 1024, "low": 2048, "medium": 4096, "high": 8192, "xhigh": 12288, "max": 16384}
                req_budget = budgets[effort]
                if max_tok <= 1024:
                    return 400, {"error": {"message": f"max_tokens={max_tok} is too small for extended thinking (requires > 1024)", "type": "invalid_request_error"}}
                reserve = 1024 if max_tok > 2048 else 512
                eff_budget = min(req_budget, max(1024, max_tok - reserve))
                payload["thinking"] = {"type": "enabled", "budget_tokens": eff_budget}
        elif effort == "none" and is_adaptive_claude:
            payload["thinking"] = {"type": "disabled"}
        elif body.get("temperature") is not None:
            raw_temp = body["temperature"]
            if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or not math.isfinite(float(raw_temp)):
                return 400, {"error": {"message": "temperature must be a finite number", "type": "invalid_request_error"}}
            if not is_adaptive_claude:
                payload["temperature"] = float(raw_temp)
        elif body.get("top_p") is not None:
            raw_tp = body["top_p"]
            if isinstance(raw_tp, bool) or not isinstance(raw_tp, (int, float)) or not math.isfinite(float(raw_tp)):
                return 400, {"error": {"message": "top_p must be a finite number", "type": "invalid_request_error"}}
            if not is_adaptive_claude:
                payload["top_p"] = float(raw_tp)

        base_ep = (self.upstream_url or "https://api.anthropic.com").rstrip("/")
        if base_ep.endswith("/v1/messages"):
            endpoint = base_ep
        else:
            if base_ep.endswith("/v1"):
                base_ep = base_ep[:-3]
            endpoint = base_ep + "/v1/messages"
        use_bearer = self.auth_mode in ("bearer_oauth", "oauth_adc")
        data: Any = None
        encoded = json.dumps(payload).encode("utf-8")
        deadline = time.monotonic() + float(self.timeout_s)
        auth_refreshed = False
        for attempt in range(4):
            key = self._get_anthropic_auth_key()
            auth_headers = {"Authorization": f"Bearer {key}"} if use_bearer else {"x-api-key": key}
            req = urllib.request.Request(
                endpoint,
                data=encoded,
                headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01", **auth_headers},
                method="POST",
            )
            if deadline - time.monotonic() <= 0.5:
                return 504, {"error": {"message": "Anthropic request timed out waiting for concurrency slot", "type": "timeout_error"}}
            try:
                with self.sem:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        return 504, {"error": {"message": "Anthropic request timed out waiting for concurrency slot", "type": "timeout_error"}}
                    with urllib.request.urlopen(req, timeout=max(1.0, remaining)) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                err_body = redact_secrets(exc.read().decode("utf-8", errors="replace")[:400])
                if exc.code == 401 and use_bearer and not auth_refreshed:
                    auth_refreshed = True
                    self._invalidate_anthropic_auth_key(key)
                    continue
                rem_after = deadline - time.monotonic()
                if exc.code in _ANTHROPIC_TRANSIENT_HTTP and attempt < 3 and rem_after > 2.0:
                    ra = (exc.headers.get("Retry-After", "") if exc.headers else "").strip()
                    wait_s = min(60.0, (2 ** attempt) + random.uniform(0.1, 0.9))
                    if ra:
                        try:
                            wait_s = max(0.5, float(ra))
                        except ValueError:
                            try:
                                wait_s = max(0.5, email.utils.parsedate_to_datetime(ra).timestamp() - time.time())
                            except Exception:
                                pass
                    wait_s = min(wait_s, 60.0, rem_after - 1.0)
                    if wait_s > 0:
                        time.sleep(wait_s)
                    continue
                return exc.code, {"error": {"message": err_body, "type": "upstream_http_error"}}
            except Exception as exc:
                return 502, {"error": {"message": redact_secrets(str(exc)), "type": "upstream_error"}}
        if not isinstance(data, dict):
            return 502, {"error": {"message": "Anthropic upstream returned non-object JSON", "type": "upstream_error"}}
        blocks = data.get("content") or []
        text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        thinking_txt = "".join(str(b.get("thinking") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "thinking") or None
        reasoning_details = [
            b for b in blocks if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking")
        ] or None
        stop = data.get("stop_reason")
        if stop in ("max_tokens", "model_context_window_exceeded", "pause_turn"):
            finish = "length"
            tool_calls = []
        else:
            tool_calls = [
                {
                    "id": str(b.get("id") or f"call_{i}"),
                    "type": "function",
                    "function": {"name": str(b.get("name") or ""), "arguments": json.dumps(b.get("input") or {})},
                }
                for i, b in enumerate(blocks)
                if isinstance(b, dict) and b.get("type") == "tool_use"
            ]
            finish = "tool_calls" if tool_calls else ("content_filter" if stop == "refusal" else "stop")
        usage_raw = data.get("usage")
        usage = None
        if isinstance(usage_raw, dict):
            inp = _int_or_none(usage_raw.get("input_tokens"))
            out = _int_or_none(usage_raw.get("output_tokens"))
            if inp is not None and out is not None:
                c_read = _int_or_none(usage_raw.get("cache_read_input_tokens")) or 0
                c_create = _int_or_none(usage_raw.get("cache_creation_input_tokens")) or 0
                total_in = inp + c_read + c_create
                usage = {"prompt_tokens": total_in, "completion_tokens": out, "total_tokens": total_in + out}
                if c_read > 0:
                    usage["prompt_tokens_details"] = {"cached_tokens": c_read}
        return 200, _make_openai_response(
            str(data.get("model") or model),
            text,
            usage=usage,
            finish_reason=finish,
            tool_calls=tool_calls or None,
            reasoning_content=thinking_txt,
            reasoning_details=reasoning_details,
        )

    def _invalidate_adc_token(self, failed_tok: str) -> None:
        with self._adc_lock:
            if self._adc_token == failed_tok:
                self._adc_token = ""
                self._adc_expiry = 0.0

    def _get_cached_adc_token(self) -> str:
        with self._adc_lock:
            now = time.monotonic()
            if self._adc_token and now < self._adc_expiry:
                return self._adc_token
            try:
                tok = resolve_api_key("google", api_key=self.api_key, api_key_env=self.api_key_env, auth_mode="oauth_adc", token_cmd=self.token_cmd)
            except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                raise _BridgeAuthError(str(exc)) from exc
            self._adc_token = tok
            self._adc_expiry = time.monotonic() + 2700.0
            return tok

    def handle_vertex(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.upstream_url:
            parts = urlsplit(self.upstream_url)
            up_path = parts.path.rstrip("/")
            if not up_path.endswith("/chat/completions"):
                up_path = f"{up_path}/chat/completions"
            endpoint = urlunsplit((parts.scheme, parts.netloc, up_path, parts.query, parts.fragment))
        else:
            if not self.vertex_project:
                return 400, {"error": {"message": "GOOGLE_CLOUD_PROJECT is required for Vertex AI OAuth proxy", "type": "config_error"}}
            host = "aiplatform.googleapis.com" if self.vertex_location == "global" else f"{self.vertex_location}-aiplatform.googleapis.com"
            endpoint = f"https://{host}/v1/projects/{self.vertex_project}/locations/{self.vertex_location}/endpoints/openapi/chat/completions"
        fwd = dict(body)
        fwd["stream"] = False
        fwd.pop("stream_options", None)
        fwd.pop("chat_template_kwargs", None)
        mdl = str(fwd.get("model") or self.default_model or "").strip()
        if not mdl:
            return 400, {"error": {"message": "model is required", "type": "invalid_request_error"}}
        fwd["model"] = mdl if "/" in mdl else f"google/{mdl}"
        encoded = json.dumps(fwd).encode("utf-8")
        deadline = time.monotonic() + float(self.timeout_s)
        for attempt in range(2):
            tok = self._get_cached_adc_token()
            req = urllib.request.Request(
                endpoint,
                data=encoded,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
                method="POST",
            )
            try:
                with self.sem:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        return 504, {"error": {"message": "Vertex request timed out waiting for concurrency slot", "type": "timeout_error"}}
                    with urllib.request.urlopen(req, timeout=max(1.0, remaining)) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                if not isinstance(data, dict):
                    return 502, {"error": {"message": "Vertex upstream returned non-object JSON", "type": "upstream_error"}}
                return 200, data
            except urllib.error.HTTPError as exc:
                err_body = redact_secrets(exc.read().decode("utf-8", errors="replace")[:400])
                if exc.code == 401 and attempt == 0:
                    self._invalidate_adc_token(tok)
                    continue
                return exc.code, {"error": {"message": err_body, "type": "upstream_http_error"}}
            except Exception as exc:
                return 502, {"error": {"message": redact_secrets(str(exc)), "type": "upstream_error"}}
        return 401, {"error": {"message": "Vertex authentication failed after token refresh", "type": "auth_error"}}


def _make_handler(state: _BridgeState) -> type[BaseHTTPRequestHandler]:
    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization") or ""
            expected = f"Bearer {state.token}"
            try:
                if auth.isascii() and expected.isascii() and secrets.compare_digest(auth, expected):
                    return True
            except TypeError:
                pass
            self._send_json(401, {"error": {"message": "Unauthorized bridge token", "type": "auth_error"}})
            return False

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-OpenLLMs-Transport", state.transport)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"ok": True, "mode": state.mode, "transport": state.transport})
                return
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                if not self._check_auth():
                    return
                mid = state.default_model or state.mode
                self._send_json(200, {"object": "list", "data": [{"id": mid, "object": "model", "owned_by": state.mode}]})
                return
            self._send_json(404, {"error": {"message": "Not found", "type": "not_found"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": "Not found", "type": "not_found"}})
                return
            if not self._check_auth():
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return

            stream = bool(body.get("stream"))
            try:
                if state.mode.startswith("cli-"):
                    code, resp = state.handle_cli(body)
                elif state.mode == "anthropic":
                    code, resp = state.handle_anthropic(body)
                elif state.mode == "google-vertex":
                    code, resp = state.handle_vertex(body)
                else:
                    code, resp = 500, {"error": {"message": f"Unsupported mode {state.mode!r}"}}
            except _BridgeAuthError as exc:
                code, resp = 401, {"error": {"message": redact_secrets(str(exc)), "type": "auth_error"}}
            except ValueError as exc:
                code, resp = 400, {"error": {"message": redact_secrets(str(exc)), "type": "bridge_config_error"}}
            except Exception as exc:
                code, resp = 500, {"error": {"message": redact_secrets(str(exc)), "type": "bridge_error"}}

            if code == 200 and stream:
                choices = resp.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    self._send_json(502, {"error": {"message": "Upstream returned empty or invalid choices for stream", "type": "upstream_error"}})
                    return
                choice = choices[0]
                msg = choice.get("message") or {}
                finish = str(choice.get("finish_reason") or "stop")
                _write_sse_completion(self, str(resp.get("model") or ""), msg, resp.get("usage"), state.transport, finish_reason=finish)
                return
            self._send_json(code, resp)

    return BridgeHandler


class _BridgeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True


class BridgeHandle:
    """In-process loopback bridge lifecycle manager."""

    def __init__(
        self,
        mode: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        default_model: str = "",
        max_concurrency: int = 2,
        timeout_s: int = 600,
        custom_cmd: list[str] | None = None,
        cli_path: str = "",
        api_key: str = "",
        api_key_env: str = "",
        auth_mode: str = "api_key",
        token_cmd: str = "",
        upstream_url: str = "",
        vertex_project: str = "",
        vertex_location: str = "",
    ) -> None:
        if host not in ALLOWED_LOOPBACK_HOSTS:
            raise ValueError(f"Refusing to bind bridge to non-loopback host {host!r}; only {sorted(ALLOWED_LOOPBACK_HOSTS)} allowed.")
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported bridge mode {mode!r}; expected one of {VALID_MODES}")
        self.host = host
        self.port = port
        self.token = os.environ.get("OPENLLMS_BRIDGE_TOKEN", "").strip() or secrets.token_urlsafe(24)
        self.state = _BridgeState(
            mode=mode,
            token=self.token,
            default_model=default_model,
            max_concurrency=max_concurrency,
            timeout_s=timeout_s,
            custom_cmd=custom_cmd,
            cli_path=cli_path,
            api_key=api_key,
            api_key_env=api_key_env,
            auth_mode=auth_mode,
            token_cmd=token_cmd,
            upstream_url=upstream_url,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("Bridge has not been started")
        actual_port = self._server.server_address[1]
        return f"http://{self.host}:{actual_port}/v1"

    def start(self) -> tuple[str, str]:
        self._server = _BridgeHTTPServer((self.host, self.port), _make_handler(self.state))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url, self.token

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> tuple[str, str]:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="Loopback OpenAI /v1 bridge for official CLIs and Cloud APIs")
    ap.add_argument("--mode", choices=VALID_MODES, required=True)
    ap.add_argument("--host", default="127.0.0.1", help="Loopback bind host only (127.0.0.1 or localhost)")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--model", default="")
    ap.add_argument("--max-concurrency", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--auth-mode", default="api_key")
    ap.add_argument("--token-cmd", default="")
    ap.add_argument("--upstream-url", default="")
    ap.add_argument("--vertex-project", default="")
    ap.add_argument("--vertex-location", default="")
    ap.add_argument("--custom-cmd-json", default="", help="JSON array argv template for cli-custom")
    args = ap.parse_args()

    custom_cmd = json.loads(args.custom_cmd_json) if args.custom_cmd_json else None
    handle = BridgeHandle(
        args.mode,
        host=args.host,
        port=args.port,
        default_model=args.model,
        max_concurrency=args.max_concurrency,
        timeout_s=args.timeout,
        custom_cmd=custom_cmd,
        api_key_env=args.api_key_env,
        auth_mode=args.auth_mode,
        token_cmd=args.token_cmd,
        upstream_url=args.upstream_url,
        vertex_project=args.vertex_project,
        vertex_location=args.vertex_location,
    )
    base_url, token = handle.start()
    print(json.dumps({"base_url": base_url, "mode": args.mode, "transport": handle.state.transport, "token_set": bool(token)}), flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        handle.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
