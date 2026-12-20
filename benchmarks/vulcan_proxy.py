#!/usr/bin/env python3
"""Transparent local OpenAI-compatible adapter proxy for VulcanBench + Basalt Qwen4.

Sits between VulcanBench and qwen4_router.py / Basalt so VulcanBench's checkout stays
clean (dirty: false) while handling protocol alignment:
  1. Normalizes trailing '/v1' on --upstream and serves /v1/models cleanly.
  2. Strips leading 'ollama:' prefix from model IDs.
  3. Optionally strips forced temperature==0 (so Basalt applies Qwen4 thinking defaults)
     and injects --reasoning-effort (mapping 'extra-high' -> 'xhigh').
  4. Caches and re-injects assistant reasoning_content across multi-turn tool calls.
  5. Strictly OPT-IN lossless epoch-watermark context compaction (--compact-context,
     or per-request X-Qwen4-Compact-Context: 1 / "compact_context": true), OFF by
     default so standard benchmarks stay untouched.

Zero external dependencies beyond Python 3.10+ stdlib.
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
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from context_compaction import (  # noqa: E402
    CompactionConfig,
    CompactionTracker,
    assess_anti_thrash,
    assess_pre_exit_verification,
    build_anti_thrash_prompt,
    build_pre_exit_verification_prompt,
    extract_agent_behavioral_signals,
    is_anti_thrash_requested,
    is_compaction_requested,
    is_loop_guard_requested,
    is_pre_exit_verify_requested,
    sanitize_looping_reasoning,
    sanitize_messages_looping_reasoning,
)

_EFFORT_ALIASES = {
    "extra-high": "xhigh",
}
MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024


def normalize_upstream(upstream: str) -> str:
    u = upstream.strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


def normalize_effort(effort: str | None) -> str | None:
    if effort is None:
        return None
    key = effort.strip().lower()
    return _EFFORT_ALIASES.get(key, effort.strip())


def strip_ollama_prefix(model: Any) -> tuple[Any, bool]:
    if isinstance(model, str) and model.startswith("ollama:"):
        return model[len("ollama:") :], True
    return model, False


def is_zero_temp(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == 0.0


def _int_or_none(val: Any) -> int | None:
    return val if type(val) is int else None


def merge_usage_dicts(first: dict[str, Any] | None, second: dict[str, Any] | None) -> dict[str, Any]:
    """Sum token usage across an initial completion and a proxy-initiated second completion."""
    u1 = first if isinstance(first, dict) else {}
    u2 = second if isinstance(second, dict) else {}
    out: dict[str, Any] = {k: v for k, v in u1.items() if v is not None}
    for k, v in u2.items():
        if v is not None:
            out[k] = v
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v1 = _int_or_none(u1.get(k))
        v2 = _int_or_none(u2.get(k))
        if v1 is not None and v2 is not None:
            out[k] = v1 + v2
        elif v1 is not None:
            out[k] = v1
        elif v2 is not None:
            out[k] = v2
        else:
            out.pop(k, None)
    if _int_or_none(out.get("prompt_tokens")) is not None and _int_or_none(out.get("completion_tokens")) is not None:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    for det_key, sub_key in (
        ("prompt_tokens_details", "cached_tokens"),
        ("completion_tokens_details", "reasoning_tokens"),
    ):
        d1 = u1.get(det_key) if isinstance(u1.get(det_key), dict) else {}
        d2 = u2.get(det_key) if isinstance(u2.get(det_key), dict) else {}
        if d1 or d2:
            merged_det: dict[str, Any] = {k: v for k, v in d1.items() if v is not None}
            for k, v in d2.items():
                if v is not None:
                    merged_det[k] = v
            s1 = _int_or_none(d1.get(sub_key))
            s2 = _int_or_none(d2.get(sub_key))
            if s1 is not None or s2 is not None:
                merged_det[sub_key] = (s1 or 0) + (s2 or 0)
            else:
                merged_det.pop(sub_key, None)
            if merged_det:
                out[det_key] = merged_det
            else:
                out.pop(det_key, None)
    return out


class ReasoningCache:
    """Thread-safe cache of assistant reasoning_content per conversation turn."""

    def __init__(self, max_entries: int = 4096) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(16, int(max_entries))
        self._by_turn: OrderedDict[tuple[str, int, tuple[str, ...]], str] = OrderedDict()
        self._by_tc_id: OrderedDict[str, str] = OrderedDict()
        self._cid_tc_ids: dict[str, set[str]] = {}
        self.stats = {
            "requests": 0,
            "temp_stripped": 0,
            "temp_overridden": 0,
            "model_prefix_stripped": 0,
            "rc_saved": 0,
            "rc_injected": 0,
            "rc_missed": 0,
            "pre_exit_nudges": 0,
            "pre_exit_resumed": 0,
            "anti_thrash_redirects": 0,
            "anti_thrash_signals_seen": 0,
            "l4_oversized_outputs": 0,
            "loop_guard_sanitized": 0,
            "loop_guard_chars_saved": 0,
        }
        self._pre_exit_nudged: set[str] = set()
        self._anti_thrash_seen: dict[str, set[str]] = {}

    def snapshot_stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self.stats)

    def count_request(self) -> None:
        with self._lock:
            self.stats["requests"] += 1

    def try_claim_anti_thrash(self, cid: str, sig_key: str, *, max_per_conv: int = 3) -> bool:
        """Atomically claim a single L2 anti-thrash redirect for `(cid, sig_key)`, capped per conversation."""
        if not cid or not sig_key:
            return False
        with self._lock:
            self.stats["anti_thrash_signals_seen"] += 1
            seen = self._anti_thrash_seen.setdefault(cid, set())
            if sig_key in seen or len(seen) >= max_per_conv:
                return False
            seen.add(sig_key)
            self.stats["anti_thrash_redirects"] += 1
            return True

    def try_claim_pre_exit_nudge(self, cid: str) -> bool:
        """Atomically claim the single allowed pre-exit verification nudge for conversation `cid`."""
        if not cid:
            return False
        with self._lock:
            if cid in self._pre_exit_nudged:
                return False
            self._pre_exit_nudged.add(cid)
            self.stats["pre_exit_nudges"] += 1
            return True

    def refund_pre_exit_nudge(self, cid: str) -> None:
        if not cid:
            return
        with self._lock:
            if cid in self._pre_exit_nudged:
                self._pre_exit_nudged.discard(cid)
                self.stats["pre_exit_nudges"] = max(0, self.stats["pre_exit_nudges"] - 1)

    def mark_pre_exit_resumed(self) -> None:
        with self._lock:
            self.stats["pre_exit_resumed"] += 1

    def reset_conversation(self, cid: str, *, clear_cache: bool = True) -> None:
        """Clear per-conversation state when a fresh run begins with the same prompt."""
        if not cid:
            return
        with self._lock:
            self._pre_exit_nudged.discard(cid)
            self._anti_thrash_seen.pop(cid, None)
            if clear_cache:
                stale = [k for k in self._by_turn if k[0] == cid]
                for k in stale:
                    self._by_turn.pop(k, None)
                for tid in self._cid_tc_ids.pop(cid, set()):
                    self._by_tc_id.pop(tid, None)

    @staticmethod
    def conv_id(messages: list[dict[str, Any]], session_id: str | None = None) -> str:
        """Stable identifier for one task run from its optional session ID and all leading system/developer + first user messages."""
        h = hashlib.sha256()
        if session_id:
            h.update(b"sid:")
            h.update(str(session_id).encode("utf-8"))
            h.update(b"\0")
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", ""))
            if role not in ("system", "developer", "user"):
                break
            h.update(role.encode("utf-8"))
            h.update(b"\0")
            c = m.get("content")
            if isinstance(c, str):
                h.update(c.encode("utf-8"))
            else:
                h.update(json.dumps(c, sort_keys=True, default=str).encode("utf-8"))
            h.update(b"\0")
            if role == "user":
                break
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

    def inject(self, messages: list[dict[str, Any]], session_id: str | None = None) -> tuple[str, int, int]:
        cid = self.conv_id(messages, session_id=session_id)
        injected = 0
        eligible = 0
        with self._lock:
            self.stats["requests"] += 1
            for idx, m in enumerate(messages):
                if not isinstance(m, dict) or m.get("role") != "assistant":
                    continue
                tcs = m.get("tool_calls")
                if not tcs:
                    continue
                eligible += 1
                if m.get("reasoning_content"):
                    continue
                names = self.tool_names(m)
                key = (cid, idx, names)
                rc = self._by_turn.get(key)
                if rc is not None:
                    self._by_turn.move_to_end(key)
                else:
                    for tc in tcs:
                        tid = tc.get("id") if isinstance(tc, dict) else None
                        if isinstance(tid, str) and tid and not tid.startswith("call_0"):
                            rc = self._by_tc_id.get(tid)
                            if rc is not None:
                                self._by_tc_id.move_to_end(tid)
                                break
                if rc is not None:
                    m["reasoning_content"] = rc
                    injected += 1
                    self.stats["rc_injected"] += 1
                else:
                    self.stats["rc_missed"] += 1
        return cid, injected, eligible

    def save(self, cid: str, assistant_idx: int, msg: dict[str, Any], *, loop_guard: bool = False) -> int:
        rc = msg.get("reasoning_content")
        tcs = msg.get("tool_calls")
        if not isinstance(rc, str) or not rc or not tcs:
            return 0
        lg_saved = 0
        if loop_guard:
            clean_rc, did_san, info = sanitize_looping_reasoning(rc)
            if did_san:
                rc = clean_rc
                lg_saved = int(info.get("chars_saved", 0))
        names = self.tool_names(msg)
        turn_key = (cid, assistant_idx, names)
        with self._lock:
            self._by_turn[turn_key] = rc
            self._by_turn.move_to_end(turn_key)
            while len(self._by_turn) > self._max_entries:
                self._by_turn.popitem(last=False)
            cid_tids = self._cid_tc_ids.setdefault(cid, set())
            for tc in tcs:
                tid = tc.get("id") if isinstance(tc, dict) else None
                if isinstance(tid, str) and tid:
                    self._by_tc_id[tid] = rc
                    self._by_tc_id.move_to_end(tid)
                    cid_tids.add(tid)
                    while len(self._by_tc_id) > self._max_entries:
                        old_tid, _ = self._by_tc_id.popitem(last=False)
                        for tset in self._cid_tc_ids.values():
                            tset.discard(old_tid)
            self.stats["rc_saved"] += 1
            if lg_saved > 0:
                self.stats["loop_guard_sanitized"] += 1
                self.stats["loop_guard_chars_saved"] += lg_saved
        return len(rc)


def make_handler(
    upstream: str,
    cache: ReasoningCache,
    *,
    compactor: CompactionTracker | None = None,
    compact_default: bool = False,
    default_compact_cfg: CompactionConfig | None = None,
    verify_before_exit_default: bool = False,
    verify_min_turns: int = 8,
    verify_long_turns: int = 30,
    anti_thrash_default: bool = False,
    anti_thrash_max_redirects: int = 3,
    loop_guard_default: bool = False,
    strip_zero_temp: bool = False,
    inject_rc: bool = True,
    timeout_s: float = 1800.0,
    reasoning_effort: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    fallback_model: str = "qwen4-35b-a3b",
    upstream_model: str | None = None,
):
    upstream_base = normalize_upstream(upstream)
    eff_val = normalize_effort(reasoning_effort)
    tracker = compactor if compactor is not None else CompactionTracker()
    base_cfg = default_compact_cfg or CompactionConfig()

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(
            self,
            status: int,
            body_bytes: bytes,
            content_type: str = "application/json",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body_bytes)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            has_conn = bool(extra_headers and any(k.lower() == "connection" for k in extra_headers))
            if self.close_connection and not has_conn:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body_bytes)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    200,
                    json.dumps(
                        {
                            "status": "ok",
                            "upstream": upstream_base,
                            "compact_default": compact_default,
                            "evidence_pin_default": bool(base_cfg.enable_evidence_pin),
                            "verify_before_exit_default": verify_before_exit_default,
                            "anti_thrash_default": anti_thrash_default,
                            "loop_guard_default": bool(loop_guard_default or anti_thrash_default),
                            "stats": cache.snapshot_stats(),
                            "compaction_stats": tracker.snapshot_stats() if hasattr(tracker, "snapshot_stats") else dict(tracker.stats),
                        }
                    ).encode("utf-8"),
                )
                return
            if path in ("/v1/models", "/models"):
                try:
                    with urllib.request.urlopen(f"{upstream_base}/v1/models", timeout=15) as r:
                        self._send_json(r.status, r.read(), r.headers.get("Content-Type", "application/json"))
                        return
                except Exception:
                    fallback = {
                        "object": "list",
                        "data": [{"id": fallback_model, "object": "model", "owned_by": "local"}],
                    }
                    self._send_json(200, json.dumps(fallback).encode("utf-8"))
                    return
            self._send_json(404, json.dumps({"error": f"not found: {path}"}).encode("utf-8"))

        def do_POST(self) -> None:
            t0 = time.monotonic()
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self.close_connection = True
                self._send_json(404, json.dumps({"error": f"unsupported path: {path}"}).encode("utf-8"))
                return

            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                self.close_connection = True
                self._send_json(501, json.dumps({"error": "Transfer-Encoding: chunked is not supported"}).encode("utf-8"))
                return
            cl_raw = self.headers.get("Content-Length")
            try:
                clen = int(cl_raw) if cl_raw is not None else 0
            except ValueError:
                self.close_connection = True
                self._send_json(400, json.dumps({"error": "invalid Content-Length"}).encode("utf-8"))
                return
            if clen < 0:
                self.close_connection = True
                self._send_json(400, json.dumps({"error": "negative Content-Length"}).encode("utf-8"))
                return
            if clen > MAX_REQUEST_BODY_BYTES:
                self.close_connection = True
                self._send_json(413, json.dumps({"error": "request body too large"}).encode("utf-8"))
                return
            raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                return
            if not isinstance(payload, dict):
                self._send_json(400, json.dumps({"error": "JSON body must be an object"}).encode("utf-8"))
                return

            stripped_prefix = False
            if "model" in payload:
                new_model, stripped_prefix = strip_ollama_prefix(payload["model"])
                if stripped_prefix:
                    payload["model"] = new_model
                    with cache._lock:
                        cache.stats["model_prefix_stripped"] += 1
            if upstream_model:
                payload["model"] = upstream_model

            temp_stripped = False
            if strip_zero_temp and is_zero_temp(payload.get("temperature")):
                if temperature is not None:
                    payload["temperature"] = temperature
                    with cache._lock:
                        cache.stats["temp_overridden"] += 1
                else:
                    payload.pop("temperature", None)
                temp_stripped = True
                with cache._lock:
                    cache.stats["temp_stripped"] += 1
            elif temperature is not None and payload.get("temperature") is None:
                payload["temperature"] = temperature

            if isinstance(payload.get("reasoning_effort"), str):
                payload["reasoning_effort"] = normalize_effort(payload["reasoning_effort"])
            elif eff_val and payload.get("reasoning_effort") is None:
                payload["reasoning_effort"] = eff_val
            if top_p is not None and payload.get("top_p") is None:
                payload["top_p"] = top_p
            if top_k is not None and payload.get("top_k") is None:
                payload["top_k"] = top_k

            compact_override = payload.get("compact_context")
            compact_on, _ = is_compaction_requested(payload, self.headers, default_enabled=compact_default)
            verify_exit_on = is_pre_exit_verify_requested(
                payload, self.headers, default_enabled=verify_before_exit_default
            )
            anti_thrash_on = is_anti_thrash_requested(
                payload, self.headers, default_enabled=anti_thrash_default
            )
            loop_guard_on = is_loop_guard_requested(
                payload, self.headers, default_enabled=(loop_guard_default or anti_thrash_on)
            )
            if isinstance(compact_override, dict):
                eff_compact_cfg = CompactionConfig.from_override(compact_override, base=base_cfg)
            else:
                eff_compact_cfg = base_cfg
            payload.pop("compact_context", None)
            payload.pop("verify_before_exit", None)
            payload.pop("anti_thrash", None)
            payload.pop("loop_guard", None)

            messages = payload.get("messages")
            cid = ""
            injected = 0
            eligible = 0
            assistant_idx = len(messages) if isinstance(messages, list) else -1
            wm_idx = 0
            rc_wm_idx = 0
            comp_tools = 0
            comp_rc = 0
            saved_comp_chars = 0
            epoch_adv = False
            anti_thrash_tag = ""
            lg_in_saved = 0

            if isinstance(messages, list):
                session_id = self.headers.get("X-OpenLLMs-Session-Id") or None
                is_fresh_conv = not any(isinstance(m, dict) and m.get("role") == "assistant" for m in messages)
                cid_preview = cache.conv_id(messages, session_id=session_id)
                if is_fresh_conv:
                    cache.reset_conversation(cid_preview, clear_cache=bool(session_id))
                    if session_id and hasattr(tracker, "reset_conversation"):
                        tracker.reset_conversation(cid_preview)
                if inject_rc:
                    cid, injected, eligible = cache.inject(messages, session_id=session_id)
                else:
                    cache.count_request()
                    cid = cid_preview

                if loop_guard_on:
                    san_msgs, san_turns, lg_in_saved = sanitize_messages_looping_reasoning(messages)
                    if san_turns > 0:
                        messages = san_msgs
                        payload["messages"] = san_msgs
                        with cache._lock:
                            cache.stats["loop_guard_sanitized"] += san_turns
                            cache.stats["loop_guard_chars_saved"] += lg_in_saved

                if compact_on:
                    cres = tracker.compact(
                        messages,
                        eff_compact_cfg,
                        cid=cid,
                        tools=payload.get("tools"),
                    )
                    wm_idx = cres.watermark_idx
                    rc_wm_idx = cres.reasoning_watermark_idx
                    comp_tools = cres.tool_msgs_compacted
                    comp_rc = cres.reasoning_turns_compacted
                    saved_comp_chars = cres.chars_saved
                    epoch_adv = cres.epoch_advanced
                    if cres.compacted:
                        payload["messages"] = cres.messages

                # Opt-in L2 Anti-Thrash loop-control redirect (append-only, KV-hot, bounded per distinct signature)
                if anti_thrash_on and payload.get("tools"):
                    thrash = assess_anti_thrash(messages)
                    if thrash["should_redirect"] and cache.try_claim_anti_thrash(
                        cid, thrash["signature_key"], max_per_conv=anti_thrash_max_redirects
                    ):
                        out_msgs = list(payload.get("messages") or messages)
                        out_msgs.append({"role": "user", "content": build_anti_thrash_prompt(thrash)})
                        payload["messages"] = out_msgs
                        anti_thrash_tag = f" anti_thrash=1({','.join(thrash['reasons'])})"

            else:
                cache.count_request()

            fwd_bytes = json.dumps(payload).encode("utf-8")
            fwd_headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
            auth = self.headers.get("Authorization")
            if auth:
                fwd_headers["Authorization"] = auth

            req = urllib.request.Request(
                f"{upstream_base}/v1/chat/completions",
                data=fwd_bytes,
                headers=fwd_headers,
                method="POST",
            )
            if payload.get("stream"):
                headers_sent = False
                sse_buf = b""
                stream_rc: list[str] = []
                stream_tcs: dict[int, dict[str, Any]] = {}
                stream_finish = ""
                stream_usage: dict[str, Any] = {}
                try:
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        if resp.status in (204, 304):
                            self.send_response(resp.status)
                            self.end_headers()
                            return
                        ct = resp.headers.get("Content-Type", "text/event-stream")
                        ce = resp.headers.get("Content-Encoding")
                        self.send_response(resp.status)
                        self.send_header("Content-Type", ct)
                        if ce:
                            self.send_header("Content-Encoding", ce)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        headers_sent = True

                        def _consume_sse_line(raw_line: bytes) -> None:
                            nonlocal stream_finish, stream_usage
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data:"):
                                return
                            data_s = line[5:].strip()
                            if not data_s or data_s == "[DONE]":
                                return
                            try:
                                evt = json.loads(data_s)
                            except ValueError:
                                return
                            if not isinstance(evt, dict):
                                return
                            if isinstance(evt.get("usage"), dict):
                                stream_usage = evt["usage"]
                            choices = evt.get("choices") or []
                            if not choices or not isinstance(choices[0], dict):
                                return
                            ch = choices[0]
                            if ch.get("finish_reason"):
                                stream_finish = str(ch["finish_reason"])
                            delta = ch.get("delta")
                            if not isinstance(delta, dict):
                                return
                            r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                            if isinstance(r_piece, str) and r_piece:
                                stream_rc.append(r_piece)
                            tcs_raw = delta.get("tool_calls")
                            if not isinstance(tcs_raw, list):
                                return
                            for tc in tcs_raw:
                                if not isinstance(tc, dict):
                                    continue
                                raw_idx = tc.get("index")
                                idx = int(raw_idx) if type(raw_idx) is int and raw_idx >= 0 else 0
                                slot = stream_tcs.setdefault(
                                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                                )
                                if isinstance(tc.get("id"), str) and tc["id"]:
                                    slot["id"] = tc["id"]
                                fn = tc.get("function")
                                if not isinstance(fn, dict):
                                    continue
                                if isinstance(fn.get("name"), str):
                                    slot["function"]["name"] += fn["name"]
                                if isinstance(fn.get("arguments"), str):
                                    slot["function"]["arguments"] += fn["arguments"]

                        while True:
                            if hasattr(resp, "read1"):
                                chunk = resp.read1(4096)
                            else:
                                chunk = resp.readline()
                            if not chunk:
                                break
                            self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                            self.wfile.write(chunk)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                            sse_buf += chunk
                            while b"\n" in sse_buf:
                                raw_line, sse_buf = sse_buf.split(b"\n", 1)
                                try:
                                    _consume_sse_line(raw_line)
                                except Exception:
                                    pass
                        if sse_buf:
                            try:
                                _consume_sse_line(sse_buf)
                            except Exception:
                                pass
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    assembled_tcs = [stream_tcs[k] for k in sorted(stream_tcs)]
                    assembled_msg: dict[str, Any] = {}
                    if stream_rc:
                        assembled_msg["reasoning_content"] = "".join(stream_rc)
                    if assembled_tcs:
                        assembled_msg["tool_calls"] = assembled_tcs
                    saved_chars = 0
                    if inject_rc and cid and assistant_idx >= 0 and assembled_msg:
                        saved_chars = cache.save(cid, assistant_idx, assembled_msg, loop_guard=loop_guard_on)
                    pt = stream_usage.get("prompt_tokens", 0)
                    ct_tok = stream_usage.get("completion_tokens", 0)
                    ptd = stream_usage.get("prompt_tokens_details")
                    cached_tok = ptd.get("cached_tokens", 0) if isinstance(ptd, dict) else 0
                    print(
                        f"[proxy] stream=1 cid={cid} idx={assistant_idx:3d} prefix_drop={int(stripped_prefix)} "
                        f"temp0_drop={int(temp_stripped)} rc_inj={injected}/{eligible} rc_save={saved_chars} "
                        f"pt={pt} cached={cached_tok} ct={ct_tok} tools={len(assembled_tcs)} fin={stream_finish}"
                        f"{anti_thrash_tag} dt={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
                except urllib.error.HTTPError as e:
                    if headers_sent:
                        print(f"[proxy] stream_err_after_headers cid={cid}: HTTP {e.code}", flush=True)
                        self.close_connection = True
                        return
                    err_bytes = e.read()
                    ce = e.headers.get("Content-Encoding")
                    self._send_json(
                        e.code,
                        err_bytes,
                        e.headers.get("Content-Type", "application/json"),
                        extra_headers={"Content-Encoding": ce} if ce else None,
                    )
                except Exception as e:
                    if headers_sent:
                        print(f"[proxy] stream_err_after_headers cid={cid}: {e}", flush=True)
                        self.close_connection = True
                        return
                    self._send_json(502, json.dumps({"error": str(e)}).encode("utf-8"))
                return
            resp_ce = None
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    resp_bytes = resp.read()
                    status = resp.status
                    ct = resp.headers.get("Content-Type", "application/json")
                    resp_ce = resp.headers.get("Content-Encoding")
            except urllib.error.HTTPError as e:
                err_bytes = e.read()
                ce = e.headers.get("Content-Encoding")
                print(
                    f"[proxy] HTTP {e.code} cid={cid} idx={assistant_idx} dt={time.monotonic()-t0:.1f}s "
                    f"body={err_bytes[:200]!r}",
                    flush=True,
                )
                self._send_json(
                    e.code,
                    err_bytes,
                    e.headers.get("Content-Type", "application/json"),
                    extra_headers={"Content-Encoding": ce} if ce else None,
                )
                return
            except Exception as e:
                print(f"[proxy] ERR cid={cid} idx={assistant_idx} dt={time.monotonic()-t0:.1f}s err={e}", flush=True)
                self._send_json(502, json.dumps({"error": str(e)}).encode("utf-8"))
                return

            saved_chars = 0
            usage: dict[str, Any] = {}
            finish = ""
            ntools = 0
            pre_exit_tag = ""
            extra_resp_headers: dict[str, str] = {"Content-Encoding": resp_ce} if resp_ce else {}
            try:
                resp_obj = json.loads(resp_bytes.decode("utf-8"))
                usage = resp_obj.get("usage") or {}
                choice = (resp_obj.get("choices") or [{}])[0]
                finish = choice.get("finish_reason", "")
                msg = choice.get("message") or {}
                ntools = len(msg.get("tool_calls") or [])

                # Opt-in general pre-exit self-verification hook (max 1 KV-hot nudge per conversation)
                if (
                    verify_exit_on
                    and status == 200
                    and finish == "stop"
                    and ntools == 0
                    and isinstance(messages, list)
                    and payload.get("tools")
                ):
                    assessment = assess_pre_exit_verification(
                        messages,
                        min_tool_turns=verify_min_turns,
                        long_session_turns=verify_long_turns,
                    )
                    if assessment["should_nudge"] and cache.try_claim_pre_exit_nudge(cid):
                        nudge_payload = dict(payload)
                        nudge_msgs = list(payload.get("messages") or [])
                        draft_asst: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                        if isinstance(msg.get("reasoning_content"), str) and msg.get("reasoning_content"):
                            draft_asst["reasoning_content"] = msg["reasoning_content"]
                        nudge_msgs.append(draft_asst)
                        nudge_msgs.append({"role": "user", "content": build_pre_exit_verification_prompt(assessment)})
                        nudge_payload["messages"] = nudge_msgs
                        nudge_req = urllib.request.Request(
                            f"{upstream_base}/v1/chat/completions",
                            data=json.dumps(nudge_payload).encode("utf-8"),
                            headers=fwd_headers,
                            method="POST",
                        )
                        nudge_applied = False
                        try:
                            with urllib.request.urlopen(nudge_req, timeout=timeout_s) as nresp:
                                nbytes = nresp.read()
                                nstatus = nresp.status
                                nct = nresp.headers.get("Content-Type", "application/json")
                            if nstatus == 200:
                                nobj = json.loads(nbytes.decode("utf-8"))
                                nchoice = (nobj.get("choices") or [{}])[0]
                                nmsg = nchoice.get("message") or {}
                                n_tcs = nmsg.get("tool_calls") or []
                                n_txt = (nmsg.get("content") or "").strip()
                                if n_tcs or n_txt:
                                    merged_usage = merge_usage_dicts(usage, nobj.get("usage"))
                                    if merged_usage:
                                        nobj["usage"] = merged_usage
                                    resp_obj = nobj
                                    resp_bytes = json.dumps(resp_obj).encode("utf-8")
                                    ct = nct
                                    usage = merged_usage or usage
                                    choice = nchoice
                                    finish = choice.get("finish_reason", "")
                                    msg = nmsg
                                    ntools = len(n_tcs)
                                    extra_resp_headers["X-OpenLLMs-Proxy-Nudged"] = "1"
                                    extra_resp_headers.pop("Content-Encoding", None)
                                    nudge_applied = True
                                    if n_tcs:
                                        cache.mark_pre_exit_resumed()
                                    pre_exit_tag = f" pre_exit_nudge={'resumed' if n_tcs else 'confirmed'}({','.join(assessment['reasons'])})"
                        except Exception as ne:
                            print(f"[proxy] pre_exit_nudge_warn cid={cid}: {ne}", flush=True)
                        if not nudge_applied:
                            cache.refund_pre_exit_nudge(cid)

                if inject_rc and cid and assistant_idx >= 0:
                    saved_chars = cache.save(cid, assistant_idx, msg, loop_guard=loop_guard_on)
            except Exception as e:
                print(f"[proxy] parse_warn cid={cid}: {e}", flush=True)

            safe_usage = usage if isinstance(usage, dict) else {}
            pt = safe_usage.get("prompt_tokens", 0)
            ct_tok = safe_usage.get("completion_tokens", 0)
            ptd = safe_usage.get("prompt_tokens_details")
            cached_tok = ptd.get("cached_tokens", 0) if isinstance(ptd, dict) else 0
            comp_tag = (
                f" wm={wm_idx} rc_wm={rc_wm_idx} epoch={int(epoch_adv)} comp_t={comp_tools} comp_rc={comp_rc} saved={saved_comp_chars}"
                if compact_on
                else ""
            )
            lg_tag = f" lg_saved={lg_in_saved}" if lg_in_saved > 0 else ""
            print(
                f"[proxy] cid={cid} idx={assistant_idx:3d} prefix_drop={int(stripped_prefix)} "
                f"temp0_drop={int(temp_stripped)} rc_inj={injected}/{eligible} rc_save={saved_chars} "
                f"pt={pt} cached={cached_tok} ct={ct_tok} tools={ntools} fin={finish}"
                f"{comp_tag}{lg_tag}{anti_thrash_tag}{pre_exit_tag} dt={time.monotonic()-t0:.1f}s",
                flush=True,
            )
            self._send_json(status, resp_bytes, ct, extra_headers=extra_resp_headers or None)

    return ProxyHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="VulcanBench local OpenAI-compatible adapter proxy (+ opt-in compaction)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8896)
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument(
        "--strip-zero-temp",
        action="store_true",
        default=False,
        help="Opt-in: strip or replace temperature==0 (OFF by default so benchmark determinism is preserved)",
    )
    ap.add_argument(
        "--no-strip-zero-temp",
        dest="strip_zero_temp",
        action="store_false",
        help="Deprecated no-op alias (temperature==0 is already preserved by default)",
    )
    ap.add_argument("--no-inject-rc", action="store_true")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--fallback-model", default="qwen4-35b-a3b")
    ap.add_argument("--upstream-model", default=None, help="Optional explicit model ID override when forwarding directly to Basalt")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--compact-context", action="store_true", help="Opt-in lossless epoch-watermark context compaction")
    ap.add_argument("--compact-trigger-tokens", type=int, default=180_000)
    ap.add_argument("--compact-trigger-tool-msgs", type=int, default=80)
    ap.add_argument("--compact-keep-turns", type=int, default=25)
    ap.add_argument("--compact-keep-reasoning-turns", type=int, default=4)
    ap.add_argument("--compact-epoch-stride", type=int, default=12)
    ap.add_argument("--compact-max-emergency-tokens", type=int, default=450_000)
    ap.add_argument("--compact-max-tool-chars", type=int, default=1_200)
    ap.add_argument(
        "--evidence-pin",
        action="store_true",
        help="Opt-in L3 deterministic Evidence Pin attached at compaction watermark rollover (preserves KV prefix)",
    )
    ap.add_argument(
        "--anti-thrash",
        action="store_true",
        help="Opt-in L2 anti-thrash loop-control redirect on repeated failing signatures/duplicate spin calls (also enables --loop-guard)",
    )
    ap.add_argument("--anti-thrash-max-redirects", type=int, default=3)
    ap.add_argument(
        "--loop-guard",
        action="store_true",
        help="Opt-in deterministic repetition sanitizer on saved/historical reasoning_content so thinking loops are never re-injected verbatim",
    )
    ap.add_argument(
        "--verify-before-exit",
        action="store_true",
        help="Opt-in general pre-exit self-verification check (max 1 KV-hot nudge per conversation)",
    )
    ap.add_argument("--verify-min-turns", type=int, default=8)
    ap.add_argument("--verify-long-turns", type=int, default=30)
    args = ap.parse_args()

    cache = ReasoningCache()
    compactor = CompactionTracker()
    compact_cfg = CompactionConfig(
        trigger_tokens=args.compact_trigger_tokens,
        trigger_tool_msgs=args.compact_trigger_tool_msgs,
        keep_recent_turns=args.compact_keep_turns,
        keep_recent_reasoning_turns=args.compact_keep_reasoning_turns,
        epoch_stride=args.compact_epoch_stride,
        max_emergency_tokens=args.compact_max_emergency_tokens,
        max_old_tool_chars=args.compact_max_tool_chars,
        enable_evidence_pin=args.evidence_pin,
    )
    handler = make_handler(
        args.upstream,
        cache,
        compactor=compactor,
        compact_default=args.compact_context,
        default_compact_cfg=compact_cfg,
        verify_before_exit_default=args.verify_before_exit,
        verify_min_turns=args.verify_min_turns,
        verify_long_turns=args.verify_long_turns,
        anti_thrash_default=args.anti_thrash,
        anti_thrash_max_redirects=args.anti_thrash_max_redirects,
        loop_guard_default=args.loop_guard,
        strip_zero_temp=args.strip_zero_temp,
        inject_rc=not args.no_inject_rc,
        timeout_s=args.timeout,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        fallback_model=args.fallback_model,
        upstream_model=args.upstream_model,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    print(
        f"[proxy] listening on http://{args.host}:{args.port} -> {normalize_upstream(args.upstream)} "
        f"(strip_zero_temp={args.strip_zero_temp}, inject_rc={not args.no_inject_rc}, "
        f"reasoning_effort={normalize_effort(args.reasoning_effort)}, compact_context={args.compact_context}, "
        f"keep_rc_turns={args.compact_keep_reasoning_turns}, epoch_stride={args.compact_epoch_stride}, "
        f"emergency_toks={args.compact_max_emergency_tokens}, evidence_pin={args.evidence_pin}, "
        f"anti_thrash={args.anti_thrash}, loop_guard={bool(args.loop_guard or args.anti_thrash)}, "
        f"verify_before_exit={args.verify_before_exit})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
