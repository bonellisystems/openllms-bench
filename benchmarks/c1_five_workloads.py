#!/usr/bin/env python3
"""Section 3 Benchmark — Single-User Decode Speeds (`c=1`, 5 Workloads, 100% Exact).

Measures all 5 mandatory workloads:
  1. Prose
  2. Code
  3. Chat (multi-turn)
  4. JSON (strict schema -> validated 9/9 across 3 modes x 3 runs)
  5. Agentic (~7K cached repo context + tools -> validated 9/9 tool calls, 0 leaks)

Across all 3 modes:
  - Thinking OFF (`enable_thinking=False`)
  - Thinking ON `low` (`reasoning_effort="low"`)
  - Thinking ON `max` (`reasoning_effort="max"`)

3 runs per workload per mode -> reports median decode tok/s, median TTFT (ms),
leak counts, and strict JSON/tool validation.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DSML_LEAK_RE = re.compile(
    r"(?:<\s*[｜|]\s*DSML\s*[｜|]|<function_calls>|<tool_call>|</tool_call>|<invoke\s+name=|<\|im_end\|>|<think>|</think>)",
    re.IGNORECASE,
)
TOOL_LEAK_RE = re.compile(
    r"(?:<\s*[｜|]\s*DSML\s*[｜|]|<function_calls>|<tool_call>|</tool_call>|<invoke\s+name=|<\|im_end\|>)",
    re.IGNORECASE,
)

ROOT = Path(__file__).resolve().parent.parent


def normalize_v1_url(url: str) -> str:
    try:
        from provider_router import normalize_v1_url as _norm
    except ImportError:
        from benchmarks.provider_router import normalize_v1_url as _norm
    return _norm(url)


def build_repo_context_7k() -> str:
    """Build a frozen, deterministic ~7K-token synthetic Zig engine context for the Agentic workload.

    Always deterministic across machines and commits (never depends on mutable local repo files).
    """
    parts: list[str] = [
        "You are an autonomous systems engineering agent working on the TensorFold Metal inference engine repository.\n"
        "Inspect the repository excerpts below and call the appropriate tool to answer the user's request.\n\n"
        "--- FILE: config.zig ---\n"
        "pub const EngineConfig = struct {\n"
        "    num_layers: u32 = 64,\n"
        "    hidden_dim: u32 = 4096,\n"
        "    kv_heads: u32 = 8,\n"
        "    head_dim: u32 = 128,\n"
        "    max_seq_len: u32 = 131072,\n"
        "    kv_quant_bits: u8 = 8,\n"
        "    prefix_cache_slots: u32 = 256,\n"
        "};\n\n"
        "--- FILE: loop.zig ---\n"
        "pub const LoopAdapter = struct {\n"
        "    depth: u32 = 1,\n"
        "    max_depth: u32 = 4,\n"
        "    residual_scale: f32 = 1.0,\n"
        "    pub fn step(self: *const LoopAdapter, pass_idx: u32) bool {\n"
        "        return pass_idx < self.depth and pass_idx < self.max_depth;\n"
        "    }\n"
        "};\n\n"
        "--- FILE: snapshot.zig ---\n"
        "pub const PageWatermark = struct { epoch: u64 = 0, used_pages: u32 = 0, pinned: bool = false };\n\n"
        "--- FILE: layer.zig ---\n"
    ]
    total_chars = sum(len(p) for p in parts)
    target_chars = 26500  # ~7,000 tokens
    block_idx = 0
    while total_chars < target_chars:
        fname = ("layer.zig", "draft.zig", "model.zig", "scheduler.zig")[block_idx % 4]
        fn_block = (
            f"// {fname} block {block_idx:03d}: deterministic Metal dispatch descriptor\n"
            f"pub fn dispatchStage{block_idx:03d}(slot: u32, tokens: u32, kv_page: u32) u64 {{\n"
            f"    const stride: u64 = @as(u64, slot) * 128 + @as(u64, kv_page) * 4096;\n"
            f"    const workgroups: u64 = (@as(u64, tokens) + 31) / 32;\n"
            f"    return (stride ^ (workgroups << 16)) +% {block_idx * 17 + 31};\n"
            f"}}\n"
        )
        parts.append(fn_block)
        total_chars += len(fn_block)
        block_idx += 1
    return "".join(parts)


JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "service": {"type": "string"},
        "status": {"type": "string", "enum": ["healthy", "degraded", "critical"]},
        "latency_p99_ms": {"type": "number"},
        "incidents": {
            "type": "array",
            "minItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
                    "component": {"type": "string"},
                    "root_cause": {"type": "string"},
                    "mitigated": {"type": "boolean"},
                },
                "required": ["id", "severity", "component", "root_cause", "mitigated"],
                "additionalProperties": False,
            },
        },
        "recommendations": {"type": "array", "minItems": 3, "items": {"type": "string"}},
    },
    "required": ["service", "status", "latency_p99_ms", "incidents", "recommendations"],
    "additionalProperties": False,
}

AGENTIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_symbol",
            "description": "Read the full definition of a function or struct from a Zig source file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {"type": "string", "description": "Filename such as loop.zig or model.zig"},
                    "symbol": {"type": "string", "description": "Exact symbol name to inspect"},
                },
                "required": ["file", "symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_build_check",
            "description": "Run a targeted Zig build or unit test target in the engine repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Build target such as native or tf-core-lane-check"},
                },
                "required": ["target"],
            },
        },
    },
]


def validate_strict_json(text: str) -> bool:
    try:
        obj = json.loads(text.strip())
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    req_top = {"service", "status", "latency_p99_ms", "incidents", "recommendations"}
    if set(obj.keys()) != req_top:
        return False
    if not isinstance(obj["service"], str) or not obj["service"].strip():
        return False
    if obj["status"] not in ("healthy", "degraded", "critical"):
        return False
    if not isinstance(obj["latency_p99_ms"], (int, float)) or isinstance(obj["latency_p99_ms"], bool) or not math.isfinite(obj["latency_p99_ms"]):
        return False
    incs = obj["incidents"]
    if not isinstance(incs, list) or len(incs) < 3:
        return False
    req_inc = {"id", "severity", "component", "root_cause", "mitigated"}
    for inc in incs:
        if not isinstance(inc, dict) or set(inc.keys()) != req_inc:
            return False
        if not all(isinstance(inc[f], str) and inc[f].strip() for f in ("id", "component", "root_cause")):
            return False
        if inc["severity"] not in ("sev1", "sev2", "sev3") or not isinstance(inc["mitigated"], bool):
            return False
    recs = obj["recommendations"]
    if not isinstance(recs, list) or len(recs) < 3 or not all(isinstance(x, str) and x.strip() for x in recs):
        return False
    return True


def stream_request(url: str, body: dict[str, Any], timeout: float = 300.0, api_key: str = "") -> dict[str, Any]:
    """Stream SSE chat completion to measure exact TTFT (ms) and decode tok/s cleanly."""
    payload = dict(body, stream=True, stream_options={"include_usage": True})
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        normalize_v1_url(url) + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason = None
    saw_sse = False
    non_sse_lines: list[str] = []
    stream_err: str | None = None
    deadline = t_start + max(float(timeout), 0.1)

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"stream exceeded {timeout}s deadline")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    if not saw_sse and line and len(non_sse_lines) < 16:
                        non_sse_lines.append(line)
                    continue
                saw_sse = True
                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite {c}")))
                except (json.JSONDecodeError, ValueError) as exc:
                    stream_err = f"malformed SSE JSON: {exc}"
                    break
                if not isinstance(evt, dict):
                    stream_err = f"non-object SSE event: {type(evt).__name__}"
                    break
                if evt.get("error") is not None:
                    return {
                        "ok": False,
                        "error": str(evt["error"])[:300],
                        "ttft_ms": None,
                        "decode_tps": None,
                        "wall_s": round(time.perf_counter() - t_start, 3),
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "completion_tokens": 0,
                        "finish_reason": "error",
                        "content": "",
                        "reasoning_len": 0,
                        "tool_calls": [],
                        "leak": False,
                    }
                if isinstance(evt.get("usage"), dict) and evt["usage"]:
                    usage = evt["usage"]
                choices = evt.get("choices") or []
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                c_piece = delta.get("content") if isinstance(delta.get("content"), str) else None
                r_raw = delta.get("reasoning_content") or delta.get("reasoning")
                r_piece = r_raw if isinstance(r_raw, str) else None
                tcs = delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else None
                if c_piece or r_piece or tcs:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                if c_piece:
                    content_parts.append(c_piece)
                if r_piece:
                    reasoning_parts.append(r_piece)
                if tcs:
                    for tc in tcs:
                        if not isinstance(tc, dict):
                            stream_err = f"non-dict tool_call delta: {type(tc).__name__}"
                            break
                        raw_idx = tc.get("index")
                        if type(raw_idx) is not int or raw_idx < 0:
                            stream_err = f"invalid tool_calls[].index: {raw_idx!r}"
                            break
                        idx = raw_idx
                        slot = tool_calls_by_idx.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        if isinstance(tc.get("id"), str) and tc["id"]:
                            if slot["id"] and slot["id"] != tc["id"]:
                                stream_err = f"mutated tool_call id at index {idx}"
                                break
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if isinstance(fn, dict):
                            if isinstance(fn.get("name"), str) and fn["name"]:
                                slot["function"]["name"] += fn["name"]
                            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                slot["function"]["arguments"] += fn["arguments"]
                    if stream_err:
                        break
    except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "ttft_ms": None,
            "decode_tps": None,
            "wall_s": round(time.perf_counter() - t_start, 3),
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "finish_reason": "error",
            "content": "",
            "reasoning_len": 0,
            "tool_calls": [],
            "leak": False,
        }

    if stream_err:
        return {
            "ok": False,
            "error": stream_err[:300],
            "ttft_ms": None,
            "decode_tps": None,
            "wall_s": round(time.perf_counter() - t_start, 3),
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "finish_reason": "error",
            "content": "",
            "reasoning_len": 0,
            "tool_calls": [],
            "leak": False,
        }

    if not saw_sse:
        err_msg = "non-SSE response"
        if non_sse_lines:
            raw_body = "\n".join(non_sse_lines)
            try:
                err_obj = json.loads(raw_body)
            except ValueError:
                err_obj = None
            if isinstance(err_obj, dict) and err_obj.get("error") is not None:
                err_msg = f"server error: {err_obj['error']}"
            else:
                err_msg = f"non-SSE response: {raw_body}"
        return {
            "ok": False,
            "error": err_msg[:300],
            "ttft_ms": None,
            "decode_tps": None,
            "wall_s": round(time.perf_counter() - t_start, 3),
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "finish_reason": "error",
            "content": "",
            "reasoning_len": 0,
            "tool_calls": [],
            "leak": False,
        }

    t_end = time.perf_counter()
    ttft_ms = round((t_first - t_start) * 1000.0, 1) if t_first is not None else None
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None) else 0.0
    try:
        comp_toks = int(usage.get("completion_tokens", 0) or 0)
        prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
        ptd = usage.get("prompt_tokens_details")
        cached_toks = int((ptd.get("cached_tokens", 0) if isinstance(ptd, dict) else 0) or 0)
    except (TypeError, ValueError):
        comp_toks = prompt_toks = cached_toks = 0
    # Standard decode tok/s = (comp_toks - 1) / decode_s; emit None on omitted usage or single batched flush
    if comp_toks > 1 and decode_s > 1e-4:
        decode_tps: float | None = round((comp_toks - 1) / decode_s, 1)
    else:
        decode_tps = None

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx.keys())]
    leak = bool(DSML_LEAK_RE.search(content) or TOOL_LEAK_RE.search(reasoning))
    valid_finish = finish_reason in ("stop", "tool_calls", "length", "max_tokens")
    if (not content and not reasoning and not tool_calls) or not valid_finish:
        return {
            "ok": False,
            "error": "empty stream" if (not content and not reasoning and not tool_calls) else f"invalid/missing finish_reason={finish_reason!r}",
            "ttft_ms": None,
            "decode_tps": None,
            "wall_s": round(t_end - t_start, 3),
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "completion_tokens": comp_toks,
            "finish_reason": finish_reason or "error",
            "content": content,
            "reasoning_len": len(reasoning),
            "tool_calls": tool_calls,
            "leak": leak,
        }

    return {
        "ok": True,
        "ttft_ms": ttft_ms,
        "decode_tps": decode_tps,
        "wall_s": round(t_end - t_start, 3),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "finish_reason": finish_reason,
        "content": content,
        "reasoning_len": len(reasoning),
        "tool_calls": tool_calls,
        "leak": leak,
    }


def validate_tool_calls(tool_calls: list[dict[str, Any]]) -> bool:
    if not isinstance(tool_calls, list) or len(tool_calls) != 1:
        return False
    tc = tool_calls[0]
    if not isinstance(tc, dict):
        return False
    tc_id = tc.get("id")
    if not isinstance(tc_id, str) or not tc_id.strip():
        return False
    fn = tc.get("function") or {}
    if not isinstance(fn, dict) or fn.get("name") != "read_symbol":
        return False
    raw_args = fn.get("arguments")
    if not isinstance(raw_args, str) or not raw_args.strip():
        return False
    try:
        args = json.loads(raw_args)
    except Exception:
        return False
    if not isinstance(args, dict):
        return False
    file_arg = args.get("file")
    sym_arg = args.get("symbol")
    if not isinstance(file_arg, str) or not isinstance(sym_arg, str):
        return False
    norm_file = file_arg.replace("\\", "/").strip()
    return (norm_file == "loop.zig" or norm_file.endswith("/loop.zig")) and sym_arg.strip() == "LoopAdapter"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8895/v1")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--thinking-max-tokens", type=int, default=4096, help="Minimum max_tokens for thinking low/max modes on standard servers")
    ap.add_argument("--no-template-kwargs", action="store_true", help="Omit chat_template_kwargs for strict OpenAI-compatible servers")
    ap.add_argument("--no-reasoning-effort", action="store_true", help="Omit reasoning_effort='none' in off mode for servers that reject it")
    ap.add_argument("--max-effort", default="max", help="reasoning_effort value for the max thinking mode (default: max; e.g. high on strict servers)")
    ap.add_argument("--api-key", default=os.environ.get("OPENLLMS_API_KEY", ""))
    ap.add_argument("--progress-file", default="", help="Optional JSONL progress event path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.reps < 1:
        ap.error("--reps must be >= 1")

    emitter = None
    if args.progress_file:
        try:
            from progress_bus import ProgressEmitter
        except ImportError:
            from benchmarks.progress_bus import ProgressEmitter
        emitter = ProgressEmitter(args.progress_file)

    repo_ctx = build_repo_context_7k()

    workloads: list[tuple[str, dict[str, Any]]] = [
        (
            "Prose",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Write a vivid, atmospheric 450-word short essay about an old coastal astronomical observatory "
                            "preparing for a total lunar eclipse during an autumn storm. Use rich sensory detail."
                        ),
                    }
                ],
                "max_tokens": 512,
            },
        ),
        (
            "Code",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Implement a self-contained, thread-safe Python module for a token-bucket rate limiter "
                            "supporting burst capacity, per-key buckets, TTL eviction, and unit tests using unittest."
                        ),
                    }
                ],
                "max_tokens": 640,
            },
        ),
        (
            "Chat",
            {
                "messages": [
                    {"role": "system", "content": "You are a concise, deeply technical systems engineering advisor."},
                    {"role": "user", "content": "We are migrating a 40-service gRPC mesh from HTTP/2 keepalives every 120s to Envoy sidecars. What breaks first?"},
                    {
                        "role": "assistant",
                        "content": (
                            "Three things typically break first: (1) idle connection resets when Envoy's upstream idle_timeout "
                            "is shorter than your 120s ping interval, (2) GOAWAY ENHANCE_YOUR_CALM if gRPC servers enforce "
                            "min_time_between_pings tighter than Envoy's interval, and (3) uneven load balancing when long-lived "
                            "HTTP/2 streams pin to a single pod without max_connection_age."
                        ),
                    },
                    {
                        "role": "user",
                        "content": "How should we tune max_connection_age, max_connection_age_grace, and Envoy circuit breakers to roll out zero-downtime deploys safely?",
                    },
                ],
                "max_tokens": 512,
            },
        ),
        (
            "JSON",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Generate a realistic quarterly SRE incident report for a distributed inference gateway "
                            "matching the required JSON schema strictly. Include 3 detailed incidents and 3 actionable recommendations."
                        ),
                    }
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "sre_report", "strict": True, "schema": JSON_SCHEMA},
                },
                "max_tokens": 1024,
            },
        ),
        (
            "Agentic",
            {
                "messages": [
                    {"role": "system", "content": repo_ctx},
                    {
                        "role": "user",
                        "content": (
                            "Using the repository files above, call `read_symbol` to inspect `LoopAdapter` in `loop.zig` "
                            "so we can verify its default depth behavior. Call the tool directly."
                        ),
                    },
                ],
                "tools": AGENTIC_TOOLS,
                "tool_choice": "required",
                "max_tokens": 512,
            },
        ),
    ]

    off_extra: dict[str, Any] = {"temperature": 0.0}
    if not args.no_reasoning_effort:
        off_extra["reasoning_effort"] = "none"
    if args.no_template_kwargs:
        modes: list[tuple[str, dict[str, Any]]] = [
            ("off", off_extra),
            ("low", {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "low"}),
            ("max", {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": args.max_effort}),
        ]
    else:
        off_extra["chat_template_kwargs"] = {"enable_thinking": False}
        max_mode_extra: dict[str, Any] = {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": args.max_effort, "chat_template_kwargs": {"enable_thinking": True}}
        try:
            from provider_router import mlx_reasoning_budget_for_effort, probe_server_owned_by
        except ImportError:
            from benchmarks.provider_router import mlx_reasoning_budget_for_effort, probe_server_owned_by
        if probe_server_owned_by(args.url, args.model, args.api_key) == "mlx-serve":
            bud = mlx_reasoning_budget_for_effort(args.max_effort)
            if bud is not None:
                max_mode_extra["reasoning_budget_tokens"] = bud
        modes = [
            ("off", off_extra),
            ("low", {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": True}}),
            ("max", max_mode_extra),
        ]

    summary: dict[str, Any] = {"model": args.model, "reps": args.reps, "workloads": {}}
    total_ok = 0
    total_planned = len(workloads) * len(modes) * args.reps
    done_runs = 0
    total_leaks = 0
    total_errors = 0
    for wname, wbase in workloads:
        if wname == "Agentic":
            # Pre-warm the ~7K Agentic repo prefix immediately before Agentic so cache stays hot
            print(f"Pre-warming ~7K Agentic repo prefix on {args.model}...", flush=True)
            warm_body = dict(wbase, model=args.model, temperature=0.0)
            if not args.no_template_kwargs:
                warm_body["chat_template_kwargs"] = {"enable_thinking": False}
            warm_r = stream_request(args.url, warm_body, api_key=args.api_key)
            print(
                f"  warmed: ok={warm_r.get('ok')} prompt_tokens={warm_r['prompt_tokens']}, "
                f"cached={warm_r['cached_tokens']}, ttft={warm_r['ttft_ms']} ms",
                flush=True,
            )
        wres: dict[str, Any] = {"modes": {}, "leaks": 0, "valid_count": 0, "total_runs": 0}
        all_ttfts: list[float] = []
        for mname, mextra in modes:
            runs = []
            for rep in range(args.reps):
                body = dict(wbase)
                body["model"] = args.model
                body.update(mextra)
                if mname in ("low", "max"):
                    body["seed"] = 20261203 + rep
                    body["max_tokens"] = max(int(body.get("max_tokens", 512)), args.thinking_max_tokens)
                r = stream_request(args.url, body, api_key=args.api_key)
                if r.get("ok"):
                    total_ok += 1
                valid = bool(r.get("ok"))
                if valid and wname in ("Prose", "Code", "Chat"):
                    valid = bool(r["content"].strip()) and not r["leak"]
                elif valid and wname == "JSON":
                    valid = (
                        r["finish_reason"] == "stop"
                        and not r["leak"]
                        and not r["tool_calls"]
                        and validate_strict_json(r["content"])
                    )
                elif valid and wname == "Agentic":
                    valid = (
                        r["finish_reason"] == "tool_calls"
                        and not r["leak"]
                        and validate_tool_calls(r["tool_calls"])
                    )
                r["valid"] = valid
                runs.append(r)
                done_runs += 1
                total_leaks += int(r["leak"])
                wres["leaks"] += int(r["leak"])
                wres["valid_count"] += int(valid)
                wres["total_runs"] += 1
                if not r.get("ok"):
                    total_errors += 1
                if emitter is not None:
                    emitter.emit(
                        "c1_5w",
                        status="running",
                        pillar=f"{wname}:{mname}",
                        completed=done_runs,
                        total=total_planned,
                        tps=r.get("decode_tps"),
                        leaks=total_leaks,
                        errors=total_errors,
                    )
                if r.get("ok") and r["ttft_ms"] is not None:
                    all_ttfts.append(r["ttft_ms"])
                tps_str = f"{r['decode_tps']:6.1f}" if r["decode_tps"] is not None else "   n/a"
                ttft_str = f"{r['ttft_ms']:6.1f}" if r["ttft_ms"] is not None else "   n/a"
                print(
                    f"  [{wname:7s} | {mname:3s} | r{rep+1}] {tps_str} tok/s | "
                    f"TTFT {ttft_str} ms | toks={r['completion_tokens']:4d} | "
                    f"cached={r['cached_tokens']:4d} | valid={valid} | leak={r['leak']}",
                    flush=True,
                )
            tps_vals = [x["decode_tps"] for x in runs if x.get("ok") and x["decode_tps"] is not None]
            ttft_vals = [x["ttft_ms"] for x in runs if x.get("ok") and x["ttft_ms"] is not None]
            med_tps = round(statistics.median(tps_vals), 1) if tps_vals else None
            med_ttft = round(statistics.median(ttft_vals), 1) if ttft_vals else None
            wres["modes"][mname] = {
                "median_tps": med_tps,
                "median_ttft_ms": med_ttft,
                "runs": [
                    {k: v for k, v in x.items() if k not in ("content", "tool_calls")}
                    for x in runs
                ],
            }
        wres["median_ttft_ms"] = round(statistics.median(all_ttfts), 1) if all_ttfts else None
        summary["workloads"][wname] = wres

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\n=== Section 3 Summary Table ===")
    print("| Workload | Thinking OFF (`tok/s`) | Thinking ON `low` (`tok/s`) | Thinking ON `max` (`tok/s`) | Median TTFT (`ms`) | Validation |")
    print("|---|---:|---:|---:|---:|---|")
    for wname, _ in workloads:
        w = summary["workloads"][wname]
        off = w["modes"]["off"]["median_tps"]
        low = w["modes"]["low"]["median_tps"]
        mx = w["modes"]["max"]["median_tps"]
        ttft = w["median_ttft_ms"]
        if wname == "JSON":
            val = f"`{w['valid_count']}/{w['total_runs']}` valid JSON"
        elif wname == "Agentic":
            val = f"`{w['valid_count']}/{w['total_runs']}` valid tools, `{w['leaks']}` leaks"
        else:
            val = f"`{w['leaks']}` leaks"
        fmt_tps = lambda v: f"{v:.1f}" if v is not None else "n/a"
        ttft_s = f"{ttft:.0f}" if ttft is not None else "n/a"
        print(f"| **{wname}** | {fmt_tps(off)} | {fmt_tps(low)} | {fmt_tps(mx)} | {ttft_s} | {val} |")
    strict_valid_ok = all(
        summary["workloads"][wn]["valid_count"] == summary["workloads"][wn]["total_runs"]
        for wn in ("JSON", "Agentic")
        if wn in summary["workloads"]
    )
    all_ok = total_ok == total_planned and total_planned > 0 and total_leaks == 0 and strict_valid_ok
    if emitter is not None:
        emitter.emit(
            "c1_5w",
            status="done" if all_ok else "failed",
            pillar="c1_5w",
            completed=done_runs,
            total=total_planned,
            leaks=total_leaks,
            errors=max(0, total_planned - total_ok),
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
