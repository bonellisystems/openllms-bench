#!/usr/bin/env python3
"""Transparent local OpenAI-compatible adapter proxy for DeepSeek-V4.1-Flash + VulcanBench.

Sits between VulcanBench (127.0.0.1:8896) and TensorFold (127.0.0.1:8895) so
VulcanBench's git checkout stays 100% clean (dirty: false) while fixing two
protocol mismatches between VulcanBench's OllamaProvider/native loop and
DeepSeek-V4.1-Flash:

1. Sampling: VulcanBench's OllamaProvider hardcodes temperature=0 (greedy),
   which triggers severe repetition loops on DeepSeek-V4.1-Flash at long context.
   When temperature==0 is received, this proxy strips it so TensorFold applies
   DeepSeek-V4.1's model-card sampling (temperature=1.0, top_p=1.0).

2. Interleaved reasoning_content: DeepSeek-V4.1-Flash's chat template expects
   previous assistant tool-call turns to carry their reasoning_content
   (drop_thinking = not has_tools), but VulcanBench's native loop drops it.
   This proxy caches each assistant turn's reasoning_content keyed by
   (conversation_hash, assistant_msg_index, tool_names) and re-attaches it
   identically on subsequent turns, preserving both chain-of-thought continuity
   and TensorFold's KV prompt-cache prefix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class ReasoningCache:
    """Thread-safe cache of assistant reasoning_content per conversation turn."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_turn: dict[tuple[str, int, tuple[str, ...]], str] = {}
        self._by_tc_id: dict[str, str] = {}
        self.stats = {
            "requests": 0,
            "temp_stripped": 0,
            "rc_saved": 0,
            "rc_injected": 0,
            "rc_missed": 0,
        }

    @staticmethod
    def conv_id(messages: list[dict[str, Any]]) -> str:
        """Stable identifier for one task run from its initial system+user messages."""
        h = hashlib.sha256()
        for m in messages[:2]:
            h.update(str(m.get("role", "")).encode("utf-8"))
            h.update(b"\0")
            c = m.get("content")
            if isinstance(c, str):
                h.update(c.encode("utf-8"))
            else:
                h.update(json.dumps(c, sort_keys=True, default=str).encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()[:16]

    @staticmethod
    def tool_names(msg: dict[str, Any]) -> tuple[str, ...]:
        tcs = msg.get("tool_calls") or []
        names: list[str] = []
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                names.append(str(fn["name"]))
            elif isinstance(tc, dict) and tc.get("name"):
                names.append(str(tc["name"]))
        return tuple(names)

    def inject(self, messages: list[dict[str, Any]]) -> tuple[str, int, int]:
        cid = self.conv_id(messages)
        injected = 0
        eligible = 0
        with self._lock:
            self.stats["requests"] += 1
            for idx, m in enumerate(messages):
                if m.get("role") != "assistant":
                    continue
                tcs = m.get("tool_calls")
                if not tcs:
                    continue
                eligible += 1
                if m.get("reasoning_content"):
                    continue
                names = self.tool_names(m)
                rc = self._by_turn.get((cid, idx, names))
                if rc is None:
                    # Fallback to unique tool_call id if present and non-generic
                    for tc in tcs:
                        tid = tc.get("id") if isinstance(tc, dict) else None
                        if isinstance(tid, str) and tid and not tid.startswith("call_0"):
                            rc = self._by_tc_id.get(tid)
                            if rc is not None:
                                break
                if rc is not None:
                    m["reasoning_content"] = rc
                    injected += 1
                    self.stats["rc_injected"] += 1
                else:
                    self.stats["rc_missed"] += 1
        return cid, injected, eligible

    def save(self, cid: str, assistant_idx: int, msg: dict[str, Any]) -> int:
        rc = msg.get("reasoning_content")
        tcs = msg.get("tool_calls")
        if not isinstance(rc, str) or not rc or not tcs:
            return 0
        names = self.tool_names(msg)
        with self._lock:
            self._by_turn[(cid, assistant_idx, names)] = rc
            for tc in tcs:
                tid = tc.get("id") if isinstance(tc, dict) else None
                if isinstance(tid, str) and tid and not tid.startswith("call_0"):
                    self._by_tc_id[tid] = rc
            self.stats["rc_saved"] += 1
        return len(rc)


def make_handler(
    upstream: str,
    cache: ReasoningCache,
    strip_zero_temp: bool,
    inject_rc: bool,
    timeout_s: float,
    reasoning_effort: str | None = None,
):
    upstream = upstream.rstrip("/")

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: ARG002
            pass

        def _send_json(self, code: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/proxy/stats":
                with cache._lock:
                    data = json.dumps(cache.stats).encode("utf-8")
                self._send_json(200, data)
                return
            url = f"{upstream}{self.path}"
            req = urllib.request.Request(url, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = resp.read()
                    ct = resp.headers.get("Content-Type", "application/json")
                    self._send_json(resp.status, body, ct)
            except urllib.error.HTTPError as e:
                self._send_json(e.code, e.read(), e.headers.get("Content-Type", "application/json"))
            except Exception as e:
                self._send_json(502, json.dumps({"error": str(e)}).encode("utf-8"))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            t0 = time.monotonic()

            if self.path.rstrip("/") != "/v1/chat/completions":
                url = f"{upstream}{self.path}"
                req = urllib.request.Request(
                    url,
                    data=raw,
                    headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        self._send_json(resp.status, resp.read(), resp.headers.get("Content-Type", "application/json"))
                except urllib.error.HTTPError as e:
                    self._send_json(e.code, e.read(), e.headers.get("Content-Type", "application/json"))
                except Exception as e:
                    self._send_json(502, json.dumps({"error": str(e)}).encode("utf-8"))
                return

            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, json.dumps({"error": f"invalid json: {e}"}).encode("utf-8"))
                return

            temp_stripped = False
            if strip_zero_temp and payload.get("temperature") == 0:
                del payload["temperature"]
                temp_stripped = True
                with cache._lock:
                    cache.stats["temp_stripped"] += 1

            if reasoning_effort and "reasoning_effort" not in payload:
                payload["reasoning_effort"] = reasoning_effort

            messages = payload.get("messages")
            cid = ""
            injected = 0
            eligible = 0
            assistant_idx = len(messages) if isinstance(messages, list) else -1
            if inject_rc and isinstance(messages, list):
                cid, injected, eligible = cache.inject(messages)

            fwd_bytes = json.dumps(payload).encode("utf-8")
            fwd_headers = {"Content-Type": "application/json"}
            auth = self.headers.get("Authorization")
            if auth:
                fwd_headers["Authorization"] = auth

            req = urllib.request.Request(
                f"{upstream}/v1/chat/completions",
                data=fwd_bytes,
                headers=fwd_headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    resp_bytes = resp.read()
                    status = resp.status
                    ct = resp.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                err_bytes = e.read()
                print(
                    f"[proxy] HTTP {e.code} cid={cid} idx={assistant_idx} dt={time.monotonic()-t0:.1f}s body={err_bytes[:200]!r}",
                    flush=True,
                )
                self._send_json(e.code, err_bytes, e.headers.get("Content-Type", "application/json"))
                return
            except Exception as e:
                print(f"[proxy] ERR cid={cid} idx={assistant_idx} dt={time.monotonic()-t0:.1f}s err={e}", flush=True)
                self._send_json(502, json.dumps({"error": str(e)}).encode("utf-8"))
                return

            saved_chars = 0
            usage = {}
            finish = ""
            ntools = 0
            try:
                resp_obj = json.loads(resp_bytes.decode("utf-8"))
                usage = resp_obj.get("usage") or {}
                choice = (resp_obj.get("choices") or [{}])[0]
                finish = choice.get("finish_reason", "")
                msg = choice.get("message") or {}
                ntools = len(msg.get("tool_calls") or [])
                if inject_rc and cid and assistant_idx >= 0:
                    saved_chars = cache.save(cid, assistant_idx, msg)
            except Exception as e:
                print(f"[proxy] parse_warn cid={cid}: {e}", flush=True)

            pt = usage.get("prompt_tokens", 0)
            ct_tok = usage.get("completion_tokens", 0)
            cached_tok = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            print(
                f"[proxy] cid={cid} idx={assistant_idx:3d} temp0_drop={int(temp_stripped)} "
                f"rc_inj={injected}/{eligible} rc_save={saved_chars} "
                f"pt={pt} cached={cached_tok} ct={ct_tok} tools={ntools} fin={finish} dt={time.monotonic()-t0:.1f}s",
                flush=True,
            )
            self._send_json(status, resp_bytes, ct)

    return ProxyHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash VulcanBench local proxy")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8896)
    ap.add_argument("--upstream", default="http://127.0.0.1:8895")
    ap.add_argument("--no-strip-zero-temp", action="store_true")
    ap.add_argument("--no-inject-rc", action="store_true")
    ap.add_argument("--reasoning-effort", default=None, help="Inject reasoning_effort (e.g. low, high, max) if absent")
    ap.add_argument("--timeout", type=float, default=1800.0)
    args = ap.parse_args()

    cache = ReasoningCache()
    handler = make_handler(
        args.upstream,
        cache,
        strip_zero_temp=not args.no_strip_zero_temp,
        inject_rc=not args.no_inject_rc,
        timeout_s=args.timeout,
        reasoning_effort=args.reasoning_effort,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[proxy] listening on http://{args.host}:{args.port} -> {args.upstream} "
        f"(strip_zero_temp={not args.no_strip_zero_temp}, inject_rc={not args.no_inject_rc}, "
        f"reasoning_effort={args.reasoning_effort})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
