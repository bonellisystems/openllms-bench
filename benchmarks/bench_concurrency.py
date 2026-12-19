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
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def one_stream(
    url: str,
    model: str,
    idx: int,
    *,
    max_tok: int = 256,
    thinking: str = "off",
    temperature: float = 0.0,
    api_key: str = "openllms",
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
        payload["reasoning_effort"] = "none"
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["reasoning_effort"] = thinking
        payload["chat_template_kwargs"] = {"enable_thinking": True}

    base = url.rstrip("/")
    endpoint = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key or 'openllms'}"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    last_token = None
    toks = 0
    finish_reason = ""
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                obj = json.loads(data)
                if obj.get("error"):
                    raise ValueError("Server reported a streaming error")
                if obj.get("usage") and "completion_tokens" in obj["usage"]:
                    toks = obj["usage"]["completion_tokens"]
                    if type(toks) is not int or not 0 <= toks <= max_tok:
                        raise ValueError("Invalid usage")
                ch = obj.get("choices") or []
                if ch:
                    if len(ch) != 1 or ch[0].get("index", 0) != 0:
                        raise ValueError("Expected one choice")
                    delta = ch[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        last_token = time.perf_counter() - t0
                        if ttft is None:
                            ttft = last_token
                    if ch[0].get("finish_reason"):
                        finish_reason = str(ch[0]["finish_reason"])
        dt = time.perf_counter() - t0
        if (ttft is None or not toks or not (finish_reason == "stop" or
                (finish_reason in ("length", "max_tokens") and toks == max_tok))):
            raise ValueError("Stream ended without a valid stop or a full budget")
        return {
            "ok": True,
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
    ap.add_argument("--thinking", default="off", choices=["off", "low", "high", "xhigh", "max"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--slo-ttft-s", type=float, default=2.0)
    ap.add_argument("--slo-min-per-stream", type=float, default=15.0)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "openllms"))
    ap.add_argument("--out", default="results/concurrency_slo.json")
    args = ap.parse_args()

    backends = [u.strip() for u in args.backends.split(",") if u.strip()]
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    if (not levels or not backends or min(levels) < 1 or levels != sorted(set(levels))
            or args.max_tokens < 1 or not 0 <= args.temperature <= 2):
        ap.error("Provide backends, increasing positive levels, a positive token budget and a valid temperature")

    rows: list[dict[str, Any]] = []
    for c in levels:
        tasks = [(backends[i % len(backends)], i) for i in range(c)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            res = list(
                ex.map(
                    lambda x: one_stream(
                        x[0], args.model, x[1],
                        max_tok=args.max_tokens, thinking=args.thinking, temperature=args.temperature,
                        api_key=args.api_key,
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
        per_stream_wall = agg / c if c > 0 else 0.0
        rates = [(r["toks"] - 1) / r["decode_s"] for r in ok_res if r["decode_s"] > 0 and r["toks"] > 1]
        per_stream_dec = sum(rates) / len(rates) if rates and len(rates) == c else None
        events = [(r["start"], 1) for r in ok_res] + [(r["start"] + r["dt"], -1) for r in ok_res]
        active = peak = 0
        for _, change in sorted(events):
            active += change
            peak = max(peak, active)
        ttfts = [r["ttft"] for r in ok_res]
        p50 = percentile(ttfts, 50)
        p95 = percentile(ttfts, 95)
        slo_ok = (errs == 0 and peak == c and p95 < args.slo_ttft_s and per_stream_wall >= args.slo_min_per_stream)
        row = {
            "concurrency": c,
            "peak_client_requests": peak,
            "ok": len(ok_res),
            "errors": errs,
            "end_stop": end_stop,
            "total_tokens": tot_tok,
            "wall_s": round(wall, 2),
            "agg_tok_s": round(agg, 1),
            "per_stream_wall_tok_s": round(per_stream_wall, 2),
            "per_stream_dec_tok_s": round(per_stream_dec, 2) if per_stream_dec is not None else None,
            "p50_ttft_s": round(p50, 3),
            "p95_ttft_s": round(p95, 3),
            "slo_pass": slo_ok,
        }
        rows.append(row)
        print(
            f"c={c:3d} | ok={len(ok_res):3d}/{c:3d} err={errs} stop={end_stop} | "
            f"peak={peak} agg={agg:7.1f} tok/s | per_str={per_stream_wall:5.2f} tok/s | "
            f"p50={p50:5.2f}s p95={p95:5.2f}s | SLO={'PASS' if slo_ok else 'CLIFF/FAIL'}",
            flush=True,
        )

    passed = [r for r in rows if r["slo_pass"]]
    best_slo = max(passed, key=lambda r: r["concurrency"]) if passed else None
    peak_agg = max(rows, key=lambda r: r["agg_tok_s"]) if rows else None
    cliff = next((r["concurrency"] for r in rows if best_slo and r["concurrency"] > best_slo["concurrency"] and not r["slo_pass"]), None)
    summary = {
        "max_slo_concurrency": best_slo["concurrency"] if best_slo else 0,
        "max_slo_agg_tok_s": best_slo["agg_tok_s"] if best_slo else 0.0,
        "max_slo_per_stream_tok_s": best_slo["per_stream_wall_tok_s"] if best_slo else 0.0,
        "max_slo_p95_ttft_s": best_slo["p95_ttft_s"] if best_slo else None,
        "peak_agg_concurrency": peak_agg["concurrency"] if peak_agg else 0,
        "peak_agg_tok_s": peak_agg["agg_tok_s"] if peak_agg else 0.0,
        "cliff_concurrency": cliff,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "schema": "openllms-concurrency-slo/2.1",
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
        ),
        encoding="utf-8",
    )
    print(f"Summary: {json.dumps(summary)}", flush=True)
    print(f"Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
