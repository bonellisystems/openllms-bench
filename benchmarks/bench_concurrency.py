#!/usr/bin/env python3
"""OpenLLMs Goodput SLO & Concurrency Cliff Ladder Benchmark (`bench_concurrency.py`).

Measures simultaneous multi-stream decode throughput, per-stream goodput, and p50/p95 TTFT
across any OpenAI-compatible `/v1` endpoint (single box or multi-node router).

OpenLLMs Goodput SLO Pass Gate:
  - 0 errors (100% streams completed)
  - p95 TTFT < 2.00 s
  - mean per-stream wall throughput >= 15.0 tok/s/stream

Zero external dependencies beyond Python 3.10+ stdlib.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def percentile(vals: list[float], p: float) -> float | None:
    """Conservative nearest-rank percentile; returns None when empty."""
    if not vals:
        return None
    s = sorted(vals)
    return s[max(0, math.ceil(len(s) * (p / 100.0)) - 1)]


class StreamState:
    """One completion, with optional cumulative usage and a separate final usage event."""

    def __init__(self, max_tokens):
        self.max_tokens = max_tokens
        self.identity = {}
        self.finish = None
        self.usage = {}
        self.usage_at_finish = False
        self.last_count = 0
        self.has_visible_text = False
        self.has_reasoning_text = False
        self.has_text = False

    def accept(self, event):
        if event.get("error") is not None:
            raise ValueError("Stream reported an error")
        for key in ("id", "model"):
            value = event.get(key)
            if value is not None and (not isinstance(value, str) or self.identity.setdefault(key, value) != value):
                raise ValueError("Stream identity changed")
        usage = event.get("usage")
        if usage is None:
            usage = {}
        if not isinstance(usage, dict):
            raise ValueError("Invalid streaming usage")
        if "completion_tokens" in usage and usage["completion_tokens"] is not None:
            count = usage["completion_tokens"]
            previous = self.last_count
            details = usage.get("completion_tokens_details") or {}
            thought = details.get("reasoning_tokens") if isinstance(details, dict) else None
            if (type(count) is not int or not previous <= count <= self.max_tokens
                    or (thought is not None and (type(thought) is not int or not 0 <= thought <= count))
                    or (self.finish and self.usage_at_finish and previous != count)):
                raise ValueError("Inconsistent streaming token counts")
            self.usage = usage
            self.last_count = count
            if self.finish:
                self.usage_at_finish = True
        choices = event.get("choices") or []
        if not choices:
            return {}, False
        if self.finish or len(choices) != 1 or choices[0].get("index", 0) != 0:
            raise ValueError("Expected a single uninterrupted stream")
        choice = choices[0]
        delta = choice.get("delta") or {}
        if delta.get("tool_calls") or delta.get("function_call"):
            raise ValueError("Unexpected tool call")
        parts = [delta[k] for k in ("content", "reasoning", "reasoning_content") if delta.get(k) is not None]
        if any(not isinstance(part, str) for part in parts):
            raise ValueError("Non-text stream")
        vis = delta.get("content")
        if isinstance(vis, str) and vis.strip():
            self.has_visible_text = True
        for rk in ("reasoning", "reasoning_content"):
            rv = delta.get(rk)
            if isinstance(rv, str) and rv.strip():
                self.has_reasoning_text = True
        self.has_text = self.has_visible_text or self.has_reasoning_text
        finish = choice.get("finish_reason")
        if any(parts) and usage.get("completion_tokens") is None:
            # A previous usage event only covered the prefix up to that point (before this delta).
            self.usage = {}
        if finish is not None and usage.get("completion_tokens") is not None:
            self.usage_at_finish = True
        self.finish = finish
        if self.finish not in (None, "stop", "length", "max_tokens", "content_filter"):
            raise ValueError("Unsupported finish reason")
        return delta, any(parts)


def one_stream(
    url: str,
    model: str,
    idx: int,
    *,
    max_tok: int = 256,
    thinking: str = "off",
    temperature: float = 0.0,
    api_key: str = "openllms",
    no_template_kwargs: bool = False,
    no_reasoning_effort: bool = False,
    reasoning_budget_tokens: int | None = None,
    barrier: threading.Barrier | None = None,
) -> dict[str, Any]:
    prompt = (
        f"Write a clean, well-structured Python class implementing an AVL balanced binary search tree "
        f"with insert and search (variant #{idx}). Return only Python code."
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking == "off":
        if not no_reasoning_effort:
            payload["reasoning_effort"] = "none"
        if not no_template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        if not no_reasoning_effort:
            payload["reasoning_effort"] = thinking
        if not no_template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        if reasoning_budget_tokens is not None:
            payload["reasoning_budget_tokens"] = int(reasoning_budget_tokens)

    try:
        from provider_router import normalize_v1_url
    except ImportError:
        from benchmarks.provider_router import normalize_v1_url
    endpoint = f"{normalize_v1_url(url)}/chat/completions"
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    if barrier is not None:
        try:
            barrier.wait(timeout=30.0)
        except threading.BrokenBarrierError:
            pass
    t0 = time.perf_counter()
    deadline = t0 + 300.0
    ttft = None
    last_token = None
    stream = StreamState(max_tok)
    saw_sse = False
    non_sse_lines: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                if time.perf_counter() > deadline:
                    raise TimeoutError("stream exceeded 300s deadline")
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    if not saw_sse and line and len(non_sse_lines) < 16:
                        non_sse_lines.append(line)
                    continue
                saw_sse = True
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                _, emitted = stream.accept(json.loads(data))
                if emitted:
                    last_token = time.perf_counter() - t0
                    if ttft is None:
                        ttft = last_token
        if not saw_sse and non_sse_lines:
            raw_body = "\n".join(non_sse_lines)
            try:
                err_obj = json.loads(raw_body)
            except ValueError:
                err_obj = None
            if isinstance(err_obj, dict) and err_obj.get("error") is not None:
                raise ValueError(f"Server error: {err_obj['error']}")
            raise ValueError(f"Non-SSE response: {raw_body[:200]}")
        dt = time.perf_counter() - t0
        toks = stream.usage.get("completion_tokens")
        finish_reason = stream.finish
        valid_stop = (finish_reason == "stop" and stream.has_visible_text)
        valid_budget = (
            finish_reason in ("length", "max_tokens")
            and toks == max_tok
            and (stream.has_visible_text or (thinking != "off" and stream.has_reasoning_text))
        )
        if not toks or not (valid_stop or valid_budget):
            raise ValueError("Stream ended without visible output, valid stop, or full budget")
        return {
            "ok": True,
            "served_model": stream.identity.get("model"),
            "start": t0,
            "decode_s": last_token - ttft,
            "toks": toks,
            "ttft": ttft,
            "dt": dt,
            "finish_reason": finish_reason,
        }
    except Exception as e:
        return {
            "ok": False,
            "toks": 0,
            "ttft": 999.0,
            "dt": time.perf_counter() - t0,
            "finish_reason": "error",
            "err": str(e),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenLLMs Goodput SLO & Concurrency Cliff Ladder Benchmark")
    ap.add_argument("--url", "--backends", dest="backends", default="http://127.0.0.1:8080",
                    help="Endpoint URL or comma-separated backend URLs")
    ap.add_argument("--model", required=True, help="Served model ID")
    ap.add_argument("--levels", default="1,4,8,16,32,64,96,128,192,256,320,360,368,384",
                    help="Comma-separated concurrency levels")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--thinking", default="off", choices=["off", "minimal", "low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--no-template-kwargs", action="store_true", help="Omit chat_template_kwargs")
    ap.add_argument("--no-reasoning-effort", action="store_true", help="Omit reasoning_effort for strict non-reasoning endpoints")
    ap.add_argument("--warmup", type=int, default=0, help="Number of untimed warmup requests before sweep")
    ap.add_argument("--no-stop-on-all-error", dest="stop_on_all_error", action="store_false", default=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--slo-ttft-s", type=float, default=2.0)
    ap.add_argument("--slo-min-per-stream", type=float, default=15.0)
    ap.add_argument("--auth-mode", default="", help="api_key, oauth_adc, bearer_oauth, cli_headless, none")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--progress-file", default="", help="Optional JSONL progress event path")
    ap.add_argument("--out", default="results/concurrency_slo.json")
    args = ap.parse_args()

    eff_api_key = ""
    if args.auth_mode == "none":
        eff_api_key = ""
    elif args.api_key is not None:
        eff_api_key = args.api_key
    else:
        eff_api_key = os.environ.get("OPENLLMS_API_KEY", "")

    emitter = None
    if args.progress_file:
        try:
            from progress_bus import ProgressEmitter
        except ImportError:
            from benchmarks.progress_bus import ProgressEmitter
        emitter = ProgressEmitter(args.progress_file)

    backends = [u.strip() for u in args.backends.split(",") if u.strip()]
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    if (not levels or not backends or min(levels) < 1 or levels != sorted(set(levels))
            or args.max_tokens < 1 or args.warmup < 0
            or not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2
            or not math.isfinite(args.slo_ttft_s) or args.slo_ttft_s <= 0
            or not math.isfinite(args.slo_min_per_stream) or args.slo_min_per_stream <= 0):
        ap.error("Provide backends, increasing positive levels, positive token budget, nonnegative warmup, valid temperature, and positive finite SLO gates")

    if max(levels) >= 128:
        try:
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            want = max(levels) * 4 + 256
            if soft < want:
                target = want if hard == resource.RLIM_INFINITY else min(hard, want)
                if target > soft:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except Exception:
            pass

    mlx_bud: int | None = None
    if not args.no_template_kwargs and backends and args.thinking != "off":
        try:
            from provider_router import mlx_reasoning_budget_for_effort, probe_server_owned_by
        except ImportError:
            from benchmarks.provider_router import mlx_reasoning_budget_for_effort, probe_server_owned_by
        if probe_server_owned_by(backends[0], args.model, eff_api_key) == "mlx-serve":
            mlx_bud = mlx_reasoning_budget_for_effort(args.thinking)

    for w in range(args.warmup):
        one_stream(
            backends[w % len(backends)], args.model, -(w + 1),
            max_tok=min(64, args.max_tokens), thinking=args.thinking, temperature=args.temperature,
            api_key=eff_api_key, no_template_kwargs=args.no_template_kwargs,
            no_reasoning_effort=args.no_reasoning_effort,
            reasoning_budget_tokens=mlx_bud,
        )

    rows: list[dict[str, Any]] = []
    cum_errors = 0
    seen_served_models: set[str] = set()
    for level_idx, c in enumerate(levels, start=1):
        tasks = [(backends[i % len(backends)], i) for i in range(c)]
        barrier = threading.Barrier(c) if c > 1 else None
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            res = list(
                ex.map(
                    lambda x: one_stream(
                        x[0], args.model, x[1],
                        max_tok=args.max_tokens, thinking=args.thinking, temperature=args.temperature,
                        api_key=eff_api_key, no_template_kwargs=args.no_template_kwargs,
                        no_reasoning_effort=args.no_reasoning_effort,
                        reasoning_budget_tokens=mlx_bud,
                        barrier=barrier,
                    ),
                    tasks,
                )
            )
        wall = time.perf_counter() - t0
        ok_res = [r for r in res if r["ok"]]
        errs = len(res) - len(ok_res)
        end_stop = sum(1 for r in ok_res if r.get("finish_reason") == "stop" and r["toks"] < args.max_tokens)
        tot_tok = sum(r["toks"] for r in ok_res)
        agg = tot_tok / wall if wall > 0 else 0.0
        batch_agg_per_stream = agg / c if c > 0 else 0.0
        wall_rates = [r["toks"] / r["dt"] for r in ok_res if r["dt"] > 0]
        per_stream_wall = sum(wall_rates) / c if (c > 0 and wall_rates) else 0.0
        rates = [(r["toks"] - 1) / r["decode_s"] for r in ok_res if r["decode_s"] > 0 and r["toks"] > 1]
        per_stream_dec = sum(rates) / len(rates) if rates and len(rates) == c else None
        events = [(r["start"], 1) for r in ok_res] + [(r["start"] + r["dt"], -1) for r in ok_res]
        active = peak = 0
        for _, change in sorted(events, key=lambda x: (x[0], x[1])):
            active += change
            peak = max(peak, active)
        ttfts = [r["ttft"] for r in ok_res]
        p50 = percentile(ttfts, 50)
        p95 = percentile(ttfts, 95)
        models = sorted({r["served_model"] for r in ok_res if r.get("served_model")})
        seen_served_models.update(models)
        slo_ok = (errs == 0 and len(seen_served_models) <= 1 and peak == c and p95 is not None and p95 < args.slo_ttft_s
                  and per_stream_wall >= args.slo_min_per_stream)
        err_samples = sorted({str(r.get("err") or "")[:160] for r in res if not r["ok"] and r.get("err")})[:5]
        row = {
            "concurrency": c,
            "served_models": models,
            "peak_client_requests": peak,
            "ok": len(ok_res),
            "errors": errs,
            "end_stop": end_stop,
            "total_tokens": tot_tok,
            "wall_s": round(wall, 2),
            "agg_tok_s": round(agg, 1),
            "per_stream_wall_tok_s": round(per_stream_wall, 2),
            "batch_agg_per_stream_tok_s": round(batch_agg_per_stream, 2),
            "per_stream_dec_tok_s": round(per_stream_dec, 2) if per_stream_dec is not None else None,
            "p50_ttft_s": round(p50, 3) if p50 is not None else None,
            "p95_ttft_s": round(p95, 3) if p95 is not None else None,
            "slo_pass": slo_ok,
        }
        if err_samples:
            row["error_samples"] = err_samples
        rows.append(row)
        p50_s = f"{p50:5.2f}s" if p50 is not None else "  n/a "
        p95_s = f"{p95:5.2f}s" if p95 is not None else "  n/a "
        err_note = f" | err_sample={err_samples[0]!r}" if err_samples else ""
        print(
            f"c={c:3d} | ok={len(ok_res):3d}/{c:3d} err={errs} stop={end_stop} | "
            f"peak={peak} agg={agg:7.1f} tok/s | per_str={per_stream_wall:5.2f} tok/s | "
            f"p50={p50_s} p95={p95_s} | SLO={'PASS' if slo_ok else 'CLIFF/FAIL'}{err_note}",
            flush=True,
        )
        cum_errors += errs
        if emitter is not None:
            emitter.emit(
                "concurrency_slo",
                status="running",
                pillar=f"c={c}",
                completed=level_idx,
                total=len(levels),
                tps=agg,
                errors=cum_errors,
                message=f"c={c} SLO={'PASS' if slo_ok else 'FAIL'}",
            )
        if args.stop_on_all_error and len(ok_res) == 0:
            break

    passed = [r for r in rows if r["slo_pass"]]
    best_slo = max(passed, key=lambda r: r["concurrency"]) if passed else None
    peak_agg = max(rows, key=lambda r: r["agg_tok_s"]) if rows else None
    cliff = next((r["concurrency"] for r in rows if not r["slo_pass"]), None)
    summary = {
        "max_slo_concurrency": best_slo["concurrency"] if best_slo else 0,
        "max_slo_agg_tok_s": best_slo["agg_tok_s"] if best_slo else 0.0,
        "max_slo_per_stream_tok_s": best_slo["per_stream_wall_tok_s"] if best_slo else 0.0,
        "max_slo_p95_ttft_s": best_slo["p95_ttft_s"] if best_slo else None,
        "peak_agg_concurrency": peak_agg["concurrency"] if peak_agg else 0,
        "peak_agg_tok_s": peak_agg["agg_tok_s"] if peak_agg else 0.0,
        "cliff_concurrency": cliff,
        "passed_above_failure": [r["concurrency"] for r in passed if cliff and r["concurrency"] > cliff],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "schema": "openllms-concurrency-slo/2.4",
                "backends": backends,
                "model": args.model,
                "max_tokens": args.max_tokens,
                "thinking": args.thinking,
                "temperature": args.temperature,
                "slo_gate": {"p95_ttft_s_lt": args.slo_ttft_s, "per_stream_wall_ge": args.slo_min_per_stream},
                "summary": summary,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print(f"Summary: {json.dumps(summary)}", flush=True)
    print(f"Saved -> {out_path}", flush=True)
    total_ok = sum(r["ok"] for r in rows)
    if emitter is not None:
        emitter.emit(
            "concurrency_slo",
            status="done" if total_ok > 0 else "failed",
            pillar="concurrency_slo",
            completed=len(rows),
            total=len(levels),
            tps=summary["max_slo_agg_tok_s"] or summary["peak_agg_tok_s"],
            errors=sum(r["errors"] for r in rows),
            message=f"MAX SLO c={summary['max_slo_concurrency']}" if total_ok > 0 else "0 streams succeeded",
        )
    return 0 if total_ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
