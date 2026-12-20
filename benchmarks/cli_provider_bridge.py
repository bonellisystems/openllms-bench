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
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

try:
    from .provider_router import find_cli_binary, redact_secrets, resolve_api_key
except ImportError:
    from provider_router import find_cli_binary, redact_secrets, resolve_api_key

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
VALID_MODES = ("cli-claude", "cli-gemini", "cli-codex", "cli-custom", "anthropic", "google-vertex")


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


def _extract_usage_from_claude(obj: dict[str, Any]) -> dict[str, int] | None:
    u = obj.get("usage")
    if not isinstance(u, dict):
        return None
    inp = _int_or_none(u.get("input_tokens"))
    out = _int_or_none(u.get("output_tokens"))
    if inp is None or out is None:
        return None
    return {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}


def _extract_usage_from_gemini(obj: dict[str, Any]) -> dict[str, int] | None:
    stats = obj.get("stats")
    if not isinstance(stats, dict):
        return None
    models = stats.get("models")
    if not isinstance(models, dict):
        return None
    inp_sum = 0
    out_sum = 0
    saw_any = False
    for m_stats in models.values():
        if not isinstance(m_stats, dict):
            continue
        toks = m_stats.get("tokens")
        if not isinstance(toks, dict):
            continue
        p = _int_or_none(toks.get("prompt"))
        c = _int_or_none(toks.get("candidates"))
        if p is not None and c is not None:
            inp_sum += p
            out_sum += c
            saw_any = True
    if not saw_any:
        return None
    return {"prompt_tokens": inp_sum, "completion_tokens": out_sum, "total_tokens": inp_sum + out_sum}


def _parse_claude_output(stdout: str) -> tuple[str, dict[str, int] | None, str | None]:
    raw = (stdout or "").strip()
    if not raw:
        return "", None, None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            if obj.get("is_error"):
                return "", None, redact_secrets(str(obj.get("result") or obj.get("error") or "CLI error"))
            text = obj.get("result")
            if isinstance(text, str):
                return text, _extract_usage_from_claude(obj), None
    except ValueError:
        pass
    return raw, None, None


def _parse_gemini_output(stdout: str) -> tuple[str, dict[str, int] | None, str | None]:
    raw = (stdout or "").strip()
    if not raw:
        return "", None, None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            if obj.get("error"):
                return "", None, redact_secrets(str(obj.get("error")))
            for k in ("response", "text", "result"):
                if isinstance(obj.get(k), str):
                    return obj[k], _extract_usage_from_gemini(obj), None
    except ValueError:
        pass
    return raw, None, None


def _parse_codex_output(stdout: str) -> tuple[str, dict[str, int] | None, str | None]:
    raw = (stdout or "").strip()
    if not raw:
        return "", None, None
    last_msg = ""
    usage: dict[str, int] | None = None
    saw_json = False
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
        if ev.get("type") == "item.completed":
            item = ev.get("item")
            if isinstance(item, dict) and item.get("type") in ("agent_message", "message"):
                if isinstance(item.get("text"), str):
                    last_msg = item["text"]
        elif ev.get("type") == "turn.completed":
            u = ev.get("usage")
            if isinstance(u, dict):
                inp = _int_or_none(u.get("input_tokens"))
                out = _int_or_none(u.get("output_tokens"))
                if inp is not None and out is not None:
                    usage = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}
        elif ev.get("type") == "error":
            return "", None, redact_secrets(str(ev.get("message") or ev.get("error") or "codex error"))
        elif isinstance(ev.get("result"), str):
            last_msg = ev["result"]
    if saw_json:
        return last_msg, usage, None
    return raw, None, None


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
        if system_prompt:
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
        cmd = [
            bin_path,
            "exec",
            "--sandbox", "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "--no-subagents",
            "--json",
        ]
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
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "id": f"chatcmpl-bridge-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        resp["usage"] = usage
    return resp


def _write_sse_completion(handler: BaseHTTPRequestHandler, model: str, text: str, usage: dict[str, int] | None, transport: str) -> None:
    cid = f"chatcmpl-bridge-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("X-OpenLLMs-Transport", transport)
    handler.end_headers()

    first_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }
    end_chunk: dict[str, Any] = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    if usage is not None:
        end_chunk["usage"] = usage
    for obj in (first_chunk, end_chunk):
        handler.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
    handler.wfile.write(b"data: [DONE]\n\n")
    handler.wfile.flush()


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
        vertex_location: str = "global",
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
        self.vertex_location = vertex_location or os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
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
        effort = str(body.get("reasoning_effort") or "").lower()
        if effort == "none":
            effort = ""
        sep_sys = self.mode == "cli-claude"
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
            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                    shell=False,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return 504, {"error": {"message": f"CLI timed out after {self.timeout_s}s", "type": "timeout"}}
            except OSError as exc:
                return 500, {"error": {"message": redact_secrets(str(exc)), "type": "cli_exec_error"}}

        if proc.returncode != 0:
            detail = redact_secrets((proc.stderr or proc.stdout or "").strip()[:400])
            return 502, {"error": {"message": f"CLI exited {proc.returncode}: {detail}", "type": "cli_error"}}

        if self.mode == "cli-claude":
            text, usage, err = _parse_claude_output(proc.stdout)
        elif self.mode == "cli-gemini":
            text, usage, err = _parse_gemini_output(proc.stdout)
        elif self.mode == "cli-codex":
            text, usage, err = _parse_codex_output(proc.stdout)
        else:
            text, usage, err = (proc.stdout or "").strip(), None, None

        if err:
            return 502, {"error": {"message": err, "type": "cli_error"}}
        return 200, _make_openai_response(model or self.mode, text, usage=usage)

    def handle_anthropic(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        key = resolve_api_key("anthropic", api_key=self.api_key, api_key_env=self.api_key_env, auth_mode=self.auth_mode, token_cmd=self.token_cmd)
        model = str(body.get("model") or self.default_model)
        messages_in = body.get("messages") or []
        sys_parts: list[str] = []
        anth_msgs: list[dict[str, Any]] = []
        for m in messages_in:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user")
            content = _extract_text(m.get("content"))
            if role == "system":
                if content:
                    sys_parts.append(content)
            else:
                anth_msgs.append({"role": "assistant" if role == "assistant" else "user", "content": content})
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": int(body.get("max_tokens") or 1024),
            "messages": anth_msgs or [{"role": "user", "content": ""}],
        }
        if sys_parts:
            payload["system"] = "\n\n".join(sys_parts)
        if body.get("temperature") is not None:
            payload["temperature"] = float(body["temperature"])
        if body.get("top_p") is not None and body.get("temperature") is None:
            payload["top_p"] = float(body["top_p"])
        endpoint = (self.upstream_url or "https://api.anthropic.com") + "/v1/messages"
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with self.sem, urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = redact_secrets(exc.read().decode("utf-8", errors="replace")[:400])
            return exc.code, {"error": {"message": err_body, "type": "upstream_http_error"}}
        except Exception as exc:
            return 502, {"error": {"message": redact_secrets(str(exc)), "type": "upstream_error"}}
        blocks = data.get("content") or []
        text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        stop = data.get("stop_reason")
        finish = "length" if stop == "max_tokens" else "stop"
        usage_raw = data.get("usage")
        usage = None
        if isinstance(usage_raw, dict):
            inp = _int_or_none(usage_raw.get("input_tokens"))
            out = _int_or_none(usage_raw.get("output_tokens"))
            if inp is not None and out is not None:
                usage = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}
        return 200, _make_openai_response(str(data.get("model") or model), text, usage=usage, finish_reason=finish)

    def handle_vertex(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        tok = resolve_api_key("google", api_key=self.api_key, api_key_env=self.api_key_env, auth_mode="oauth_adc", token_cmd=self.token_cmd)
        if self.upstream_url:
            endpoint = self.upstream_url + ("/chat/completions" if not self.upstream_url.endswith("/chat/completions") else "")
        else:
            if not self.vertex_project:
                return 400, {"error": {"message": "GOOGLE_CLOUD_PROJECT is required for Vertex AI OAuth proxy", "type": "config_error"}}
            host = "aiplatform.googleapis.com" if self.vertex_location == "global" else f"{self.vertex_location}-aiplatform.googleapis.com"
            endpoint = f"https://{host}/v1/projects/{self.vertex_project}/locations/{self.vertex_location}/endpoints/openapi/chat/completions"
        fwd = dict(body)
        fwd["stream"] = False
        fwd.pop("chat_template_kwargs", None)
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(fwd).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
            method="POST",
        )
        try:
            with self.sem, urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = redact_secrets(exc.read().decode("utf-8", errors="replace")[:400])
            return exc.code, {"error": {"message": err_body, "type": "upstream_http_error"}}
        except Exception as exc:
            return 502, {"error": {"message": redact_secrets(str(exc)), "type": "upstream_error"}}
        return 200, data


def _make_handler(state: _BridgeState) -> type[BaseHTTPRequestHandler]:
    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization") or ""
            expected = f"Bearer {state.token}"
            if secrets.compare_digest(auth, expected):
                return True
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
            if state.mode.startswith("cli-"):
                code, resp = state.handle_cli(body)
            elif state.mode == "anthropic":
                code, resp = state.handle_anthropic(body)
            elif state.mode == "google-vertex":
                code, resp = state.handle_vertex(body)
            else:
                code, resp = 500, {"error": {"message": f"Unsupported mode {state.mode!r}"}}

            if code == 200 and stream:
                choice = (resp.get("choices") or [{}])[0]
                text = str((choice.get("message") or {}).get("content") or "")
                _write_sse_completion(self, str(resp.get("model") or ""), text, resp.get("usage"), state.transport)
                return
            self._send_json(code, resp)

    return BridgeHandler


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
        vertex_location: str = "global",
    ) -> None:
        if host not in ALLOWED_LOOPBACK_HOSTS:
            raise ValueError(f"Refusing to bind bridge to non-loopback host {host!r}; only {sorted(ALLOWED_LOOPBACK_HOSTS)} allowed.")
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported bridge mode {mode!r}; expected one of {VALID_MODES}")
        self.host = host
        self.port = port
        self.token = secrets.token_urlsafe(24)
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
        self._server = ThreadingHTTPServer((self.host, self.port), _make_handler(self.state))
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
    ap.add_argument("--vertex-location", default="global")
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
