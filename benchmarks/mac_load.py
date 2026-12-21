"""Measure a single batch of SVG requests with eight fixed prompts for visual review."""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import time

import httpx

from bench_concurrency import StreamState, percentile
import quant_compare as qc

POLICY = "svg-accent-v1"


def batch(items, concurrency):
    if len(items) != 8 or concurrency < 8:
        raise ValueError("svg-load requires --concurrency of at least 8")
    anchors = {i * concurrency // 8: item for i, item in enumerate(items)}
    rows, background = [], 0
    for i in range(concurrency):
        if i in anchors:
            rows.append(anchors[i])
        else:
            brief = items[background % len(items)]
            background += 1
            color = f"#{(i * 2654435761) % (1 << 24):06x}"
            rows.append({"id": f"background/{i}", "area": "svg", "target": None,
                         "prompt": f"Use {color} as an accent color.\n" + brief["prompt"]})
    return rows


async def stream(client, url, body, start):
    content, ttft = [], None
    state = StreamState(body["max_tokens"])
    async with client.stream("POST", url, json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            if not data:
                continue
            delta, emitted = state.accept(json.loads(data))
            if ttft is None and emitted:
                ttft = time.perf_counter() - start
            content.append(delta.get("content") or "")
    reply = qc.parse_reply({"choices": [{"finish_reason": state.finish, "message": {"content": "".join(content)}}],
                            "usage": state.usage, **state.identity}, body["max_tokens"])
    return dict(reply, ttft_s=ttft)


async def run(items, opts, payload):
    requests = batch(items, opts.concurrency)
    payload.update(stream=True, stream_options={"include_usage": True})
    auth_mode = str(getattr(opts, "auth_mode", "") or "")
    api_key = str(getattr(opts, "api_key", "") or "")
    api_key_env = str(getattr(opts, "api_key_env", "") or "")
    if auth_mode == "none":
        tok = api_key if (api_key and api_key != "local") else ""
    elif api_key and api_key != "local":
        tok = api_key
    elif api_key_env:
        tok = os.environ.get(api_key_env, "")
    else:
        tok = os.environ.get("OPENLLMS_API_KEY", "")
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    limits = httpx.Limits(max_connections=len(requests), max_keepalive_connections=8)

    async def one(item):
        body = dict(payload, model=opts.model, messages=[{"role": "user", "content": item["prompt"]}])
        start = time.perf_counter()
        try:
            async with asyncio.timeout(opts.timeout):
                row = await stream(client, opts.url + "/chat/completions", body, start)
        except (TimeoutError, httpx.TimeoutException):
            row = {"finish": "timeout"}
        except httpx.HTTPStatusError as exc:
            row = {"finish": "error", "error": f"HTTP {exc.response.status_code}"}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
            row = {"finish": "error", "error": type(exc).__name__}
        row.update(id=item["id"], seconds=time.perf_counter() - start, offset_s=start - origin)
        row["status"] = qc.outcome(item, row)
        return row

    async with httpx.AsyncClient(headers=headers, limits=limits, timeout=opts.timeout, trust_env=False) as client:
        origin = time.perf_counter()
        rows = await asyncio.gather(*(one(item) for item in requests))
        elapsed = time.perf_counter() - origin
    anchors = [r for r in rows if r["id"].startswith("svg/")]
    background = [r for r in rows if r["id"].startswith("background/")]
    return anchors, background, elapsed


def metrics(run):
    rows = run["rows"] + run["background"]
    n = run["config"]["concurrency"]
    if len(rows) != n or len({r["id"] for r in rows}) != n:
        raise ValueError("Incomplete SVG batch")
    for r in rows:
        if (not 0 <= r["offset_s"] <= run["wall_s"]
                or not 0 <= r["seconds"] <= run["wall_s"] - r["offset_s"] + 1e-6
                or (r.get("ttft_s") is not None and not 0 <= r["ttft_s"] <= r["seconds"])):
            raise ValueError("Inconsistent stream timing")
    ttft = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    p95 = percentile(ttft, 95) if len(ttft) == n else None
    tokens = qc.total(rows, "output")
    per_stream_wall = tokens / run["wall_s"] / n if tokens is not None else None

    def _valid_output(row):
        return type(row.get("output")) is int and row["output"] > 0

    def _valid_seconds(row):
        sec = row.get("seconds")
        return isinstance(sec, (int, float)) and not isinstance(sec, bool) and sec > 0

    stream_rates = [r["output"] / r["seconds"] for r in rows if _valid_output(r) and _valid_seconds(r)]
    mean_stream = sum(stream_rates) / n if len(stream_rates) == n else None
    median_stream = statistics.median(stream_rates) if len(stream_rates) == n else None
    min_stream = min(stream_rates) if len(stream_rates) == n else None
    incomplete = sum(r["status"] != "review" or not _valid_output(r) for r in rows)
    events = [(r["offset_s"], 1) for r in rows] + [(r["offset_s"] + r["seconds"], -1) for r in rows]
    active = peak = 0
    for _, change in sorted(events, key=lambda x: (x[0], x[1])):
        active += change
        peak = max(active, peak)
    return {"streams": n, "peak_client_requests": peak, "incomplete": incomplete, "batch_output_tokens": tokens,
            "p95_ttft_s": round(p95, 4) if p95 is not None else None,
            "mean_stream_tps": round(mean_stream, 2) if mean_stream is not None else None,
            "median_stream_tps": round(median_stream, 2) if median_stream is not None else None,
            "min_stream_tps": round(min_stream, 2) if min_stream is not None else None,
            "per_stream_wall_tps": round(per_stream_wall, 2) if per_stream_wall is not None else None,
            "slo_pass": peak == n and incomplete == 0 and tokens is not None and p95 is not None and p95 < 2
                        and mean_stream is not None and mean_stream >= 15}
