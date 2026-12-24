#!/usr/bin/env python3
"""Run and compare matched, bounded local /v1 panels. See docs/quantization.md."""
from __future__ import annotations

import argparse
import asyncio
import collections
import email.utils
import json
import math
import os
import random
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from quant_panels import VERSION, digest, grade, prepare

# Freeze the complete selection, order, prompts and answer keys across machines.
PANELS = {
    "screen": "7bd29755da8864d90c79080da4050f1b50032d5f2857262c0d64b5a5b25f9554",
    "holdout": "3b1a04f05c0a1772ab59558d4e77c57911355f9038903221f11731d337bbe904",
    "svg": "2612c9033a53e770cc665e70b5ab56bff107eb6295a8ad3358fe4403465307e6",
}


def validate_panel(panel, items):
    if panel not in PANELS or digest(items) != PANELS[panel]:
        raise ValueError("Unrecognized or modified panel. Regenerate with prepare.")


def tokens(usage, name):
    value = usage.get(name)
    return value if type(value) is int and value >= 0 else None


BUDGET_FAILURES = {"cut", "timeout", "turn_limit", "case_timeout"}
_OPENAI_REASONING_RE = re.compile(r"^(?:o1|o3|o4|gpt-5(?!-chat)|gpt-6)", re.IGNORECASE)
_TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504, 529})


def usage_counts(usage, max_tokens=None):
    """Keep the grade but suppress impossible speed or efficiency measurements."""
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("completion_tokens_details")
    reasoning = tokens(details, "reasoning_tokens") if isinstance(details, dict) else None
    output = tokens(usage, "completion_tokens")
    if (not output or (max_tokens is not None and output > max_tokens)
            or (reasoning is not None and reasoning > output)):
        output = reasoning = None
    return dict(input=tokens(usage, "prompt_tokens") or None, output=output, reasoning=reasoning)


def parse_reply(data, max_tokens=None):
    choices = data["choices"]
    if data.get("error") is not None or len(choices) != 1 or choices[0].get("index", 0) != 0:
        raise ValueError("Expected exactly one choice")
    choice = choices[0]
    finish = choice["finish_reason"]
    if choice["message"].get("tool_calls") or choice["message"].get("function_call"):
        raise ValueError("Unexpected tool call in a text response")
    content = choice["message"].get("content")
    if content is None:
        content = ""
    if not isinstance(content, str) or finish not in ("stop", "length", "max_tokens", "content_filter"):
        raise ValueError("Unsupported reply")
    return {"finish": finish, "answer": content, "served_model": data.get("model"),
            **usage_counts(data.get("usage"), max_tokens)}


def check_model(rows):
    models = [row["served_model"] for row in rows if row.get("served_model") is not None]
    if any(not isinstance(m, str) or not m.strip() for m in models) or len(set(models)) > 1:
        raise ValueError("Inconsistent model IDs in server replies")
    return models[0] if models else None


def checksum(run):
    # Detect accidental changes. A checksum cannot authenticate a run.
    return digest({k: v for k, v in run.items() if k != "run_sha256"})


def outcome(item, row):
    finish = row["finish"]
    if finish == "stop":
        return grade(item, row["answer"])
    if finish in ("length", "max_tokens"):
        return "cut"
    if finish in ("content_filter", "timeout", "error"):
        return finish
    raise ValueError("Unknown finish reason")


def request_options(args):
    provider = getattr(args, "provider", "local")
    model = str(getattr(args, "model", "") or "")
    is_oai_reasoning = provider == "openai" and bool(_OPENAI_REASONING_RE.match(model))
    payload = {"stream": False}
    if is_oai_reasoning:
        payload["max_completion_tokens"] = args.max_tokens
    else:
        if args.temperature is not None:
            payload["temperature"] = args.temperature
        if args.top_p is not None:
            payload["top_p"] = args.top_p
        payload["max_tokens"] = args.max_tokens
    if args.effort != "default":
        no_tk = bool(getattr(args, "no_template_kwargs", False))
        if not (no_tk and args.effort == "off"):
            payload["reasoning_effort"] = "none" if args.effort == "off" else args.effort
        if not no_tk:
            payload["chat_template_kwargs"] = {"enable_thinking": args.effort != "off"}
            if args.effort not in ("off", "none"):
                url_arg = str(getattr(args, "url", "") or "")
                if url_arg:
                    try:
                        from provider_router import mlx_reasoning_budget_for_effort, probe_server_owned_by
                    except ImportError:
                        from benchmarks.provider_router import mlx_reasoning_budget_for_effort, probe_server_owned_by
                    tok = (
                        str(getattr(args, "api_key", "") or "")
                        or os.environ.get(str(getattr(args, "api_key_env", "") or ""), "")
                        or os.environ.get("OPENLLMS_API_KEY", "")
                        or "local"
                    )
                    if probe_server_owned_by(url_arg, model, tok) == "mlx-serve":
                        bud = mlx_reasoning_budget_for_effort(args.effort)
                        if bud is not None:
                            payload["reasoning_budget_tokens"] = bud
    return payload


async def run(items, args, *, classify=outcome, on_progress=None):
    payload = request_options(args)
    try:
        from provider_router import normalize_v1_url
    except ImportError:
        from benchmarks.provider_router import normalize_v1_url
    url = normalize_v1_url(args.url) + "/chat/completions"
    config = {"base_revision": args.base_revision, "engine": args.engine, "machine": args.machine,
              "settings": args.settings, "concurrency": args.concurrency, "timeout_s": args.timeout,
              "request": payload}
    limit = asyncio.Semaphore(args.concurrency)
    am = getattr(args, "auth_mode", "") or ("none" if getattr(args, "provider", "local") == "local" else "api_key")
    explicit_key = getattr(args, "api_key", None)
    key_env = getattr(args, "api_key_env", "")
    if am == "none":
        api_key = "local"
    elif explicit_key and explicit_key != "local":
        api_key = explicit_key
    elif key_env:
        env_val = os.environ.get(key_env, "")
        if not env_val:
            raise ValueError(f"Requested API key env var {key_env!r} is unset or empty")
        api_key = env_val
    elif am != "none":
        api_key = os.environ.get("OPENLLMS_API_KEY", "") or "local"
    else:
        api_key = "local"
    headers = {"Authorization": "Bearer " + api_key}
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    done_count = 0
    total_count = len(items)

    async def one(item):
        nonlocal done_count
        body = dict(payload, model=args.model, messages=[{"role": "user", "content": item["prompt"]}])
        max_attempts = 4 if args.timeout >= 15 else 1
        async with limit:
            start = time.perf_counter()
            deadline = time.monotonic() + args.timeout
            try:
                async with asyncio.timeout(args.timeout):
                    for attempt in range(max_attempts):
                        try:
                            response = await client.post(url, json=body)
                        except httpx.TimeoutException:
                            raise
                        except httpx.TransportError:
                            rem = deadline - time.monotonic()
                            if attempt + 1 >= max_attempts or rem <= 2.0:
                                raise
                            wait_s = min(60.0, (2 ** attempt) + random.uniform(0.1, 0.9), rem - 2.0)
                            if wait_s <= 0:
                                raise
                            await asyncio.sleep(wait_s)
                            continue
                        if response.status_code in _TRANSIENT_HTTP and attempt + 1 < max_attempts:
                            rem = deadline - time.monotonic()
                            if rem > 2.0:
                                ra = response.headers.get("Retry-After", "").strip()
                                wait_s = min(60.0, (2 ** attempt) + random.uniform(0.1, 0.9))
                                if ra:
                                    try:
                                        wait_s = max(0.5, float(ra))
                                    except ValueError:
                                        try:
                                            wait_s = max(0.5, email.utils.parsedate_to_datetime(ra).timestamp() - time.time())
                                        except Exception:
                                            pass
                                wait_s = min(wait_s, 60.0, rem - 2.0)
                                if wait_s > 0:
                                    await asyncio.sleep(wait_s)
                                    continue
                        response.raise_for_status()
                        row = parse_reply(response.json(), args.max_tokens)
                        break
            except (TimeoutError, httpx.TimeoutException):
                row = {"finish": "timeout"}
            except httpx.HTTPStatusError as exc:
                row = {"finish": "error", "error": f"HTTP {exc.response.status_code}"}
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
                row = {"finish": "error", "error": type(exc).__name__}
            row.update(id=item["id"], seconds=time.perf_counter() - start)
            row["status"] = classify(item, row)
            done_count += 1
            if on_progress is not None:
                try:
                    on_progress(done_count, total_count, row)
                except Exception:
                    pass
            return row

    async with httpx.AsyncClient(headers=headers, timeout=args.timeout, limits=limits, trust_env=False) as client:
        timestamp = datetime.now(timezone.utc).isoformat()
        start = time.perf_counter()
        rows = await asyncio.gather(*(one(item) for item in items))
        wall = time.perf_counter() - start
    result = {"schema": VERSION, "panel": args.panel, "items": items, "config": config,
              "pack": args.pack, "model": args.model, "started": timestamp, "wall_s": wall, "rows": rows}
    result["run_sha256"] = checksum(result)
    return result


def validate_run(result):
    if result["schema"] != VERSION:
        raise ValueError("Wrong scoring version")
    if result.get("run_sha256") != checksum(result):
        raise ValueError("Saved run checksum mismatch")
    validate_panel(result["panel"], result["items"])
    check_model(result["rows"])
    if not math.isfinite(result["wall_s"]) or result["wall_s"] <= 0:
        raise ValueError("Invalid run duration")
    for item, row in zip(result["items"], result["rows"], strict=True):
        if item["id"] != row["id"] or outcome(item, row) != row["status"]:
            raise ValueError("Item order or score does not match the saved response")
        if not math.isfinite(row["seconds"]) or not 0 <= row["seconds"] <= result["wall_s"]:
            raise ValueError("Invalid request duration")


def total(rows, key):
    if not rows or any(tokens(row, key) is None for row in rows):
        return None
    return sum(row[key] for row in rows)


def percentile(vals, p):
    """Conservative nearest-rank percentile; returns None when empty."""
    if not vals:
        return None
    s = sorted(vals)
    return s[max(0, math.ceil(len(s) * (p / 100.0)) - 1)]


def summary(result):
    rows, wall = result["rows"], result["wall_s"]
    counts = collections.Counter(row["status"] for row in rows)
    output = total(rows, "output")
    times = [row["seconds"] for row in rows]
    p95 = percentile(times, 95)
    metrics = {"pack": result["pack"], "model": result["model"], "attempts": len(rows),
               "outcomes": dict(counts), "wall_s": round(wall, 3),
               "median_s": round(statistics.median(times), 3),
               "p95_s": round(p95, 3) if p95 is not None else None,
               "input_tokens": total(rows, "input"), "output_tokens": output,
               "reasoning_tokens": total(rows, "reasoning"),
               "wall_output_tps": round(output / wall, 2) if output is not None else None}
    if result["panel"] != "svg":
        n = counts["pass"]
        metrics.update(solved=n, solved_per_hour=round(n * 3600 / wall, 2),
                       output_per_solve=round(output / n, 2) if output is not None and n else None)
    return metrics


def _binom_pmf(n, k, p):
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_c + k * math.log(p) + (n - k) * math.log(1.0 - p))


def loss_upper(n, losses):
    """One-sided 95% Clopper-Pearson upper limit for the fraction lost (iid model, overflow-safe)."""
    if losses >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(55):
        p = (lo + hi) / 2
        cdf = math.fsum(_binom_pmf(n, i, p) for i in range(losses + 1))
        if cdf < 0.05:
            hi = p
        else:
            lo = p
    return hi


def paired_delta_ci95_pp(n, gains, losses):
    """Bonett-Price adjusted Wald 95% CI for paired proportion difference (candidate - reference) in pp."""
    if n <= 0:
        return [0.0, 0.0]
    p10 = (losses + 1.0) / (n + 2.0)
    p01 = (gains + 1.0) / (n + 2.0)
    diff = p01 - p10
    se = math.sqrt(max(0.0, (p01 + p10 - diff * diff) / (n + 2.0)))
    z = 1.959963984540054
    lo = max(-100.0, 100.0 * (diff - z * se))
    hi = min(100.0, 100.0 * (diff + z * se))
    return [round(lo, 2), round(hi, 2)]


def paired(pairs):
    gains = sum(x["status"] != "pass" and y["status"] == "pass" for x, y in pairs)
    losses = sum(x["status"] == "pass" and y["status"] != "pass" for x, y in pairs)
    n, d = len(pairs), gains + losses
    # Exact two-sided McNemar test, conditional on the observed discordances.
    p = min(1.0, 2 * sum(math.comb(d, k) for k in range(min(gains, losses) + 1)) / 2**d)
    a, b = (sum(r[i]["status"] == "pass" for r in pairs) for i in (0, 1))
    return {"n": n, "reference_pass": a, "candidate_pass": b, "both_pass": a - losses,
            "neither_pass": n - a - gains, "gains": gains, "losses": losses,
            "delta_pp": 100 * (b - a) / n, "delta_ci95_pp": paired_delta_ci95_pp(n, gains, losses),
            "exact_mcnemar_p": p,
            "loss_rate_upper95_pct_iid": 100 * loss_upper(n, losses),
            "conditional_loss_pct": round(100 * losses / a, 2) if a else None,
            "floor_saturated": a == 0}


def compare(ref, cand):
    for result in (ref, cand):
        validate_run(result)
    if ref["run_sha256"] == cand["run_sha256"]:
        raise ValueError("A repeat requires fresh generations")
    if ref["panel"] != cand["panel"] or ref["config"] != cand["config"]:
        raise ValueError("Panel or controlled settings differ. Keep cross-stack results separate.")
    pairs = list(zip(ref["rows"], cand["rows"], strict=True))
    report = {"panel": ref["panel"], "panel_sha256": PANELS[ref["panel"]], "config": ref["config"],
              "reference": summary(ref), "candidate": summary(cand)}
    if any(row["status"] == "error" for pair in pairs for row in pair):
        raise ValueError("Infrastructure or response errors. Inspect run files and repeat the full panel.")
    if any(all(row["status"] == "timeout" for row in r["rows"]) for r in (ref, cand)):
        raise ValueError("Every request timed out for a run")
    if ref["panel"] == "svg":
        return report
    report.update(compare_graded_rows(pairs, [i["id"] for i in ref["items"]], [i["area"] for i in ref["items"]]))
    return report


def compare_graded_rows(pairs, ids, groups):
    report = {}
    areas = collections.defaultdict(list)
    shared = []
    changes = {}
    for key, area, (x, y) in zip(ids, groups, pairs, strict=True):
        areas[area].append((x, y))
        if x["status"] == y["status"] == "pass":
            shared.append((x, y))
        if x["status"] != y["status"]:
            changes[key] = [x["status"], y["status"]]
    report.update(overall=paired(pairs), by_area={k: paired(v) for k, v in areas.items()},
                  changes=changes, both_solved={"n": len(shared)})
    for i, name in enumerate(("reference", "candidate")):
        rows = [pair[i] for pair in shared]
        report["both_solved"][name] = {
            "output_tokens": total(rows, "output"),
            "median_s": round(statistics.median(r["seconds"] for r in rows), 3) if rows else None}
    report["budget_failures"] = any(row["status"] in BUDGET_FAILURES for pair in pairs for row in pair)
    report["budget_misses"] = {
        label: sum(pair[i]["status"] in BUDGET_FAILURES for pair in pairs)
        for i, label in enumerate(("reference", "candidate"))
    }
    return report


def read(path):
    return json.loads(path.read_text("utf-8"))


def write(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("panel", choices=PANELS)
    prep.add_argument("--cache", type=Path, default=Path("results/quant-cache"))
    prep.add_argument("--out", type=Path, required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("manifest", type=Path)
    for field in ("url", "model", "pack", "machine", "engine", "base-revision", "settings"):
        run_cmd.add_argument("--" + field, required=True)
    run_cmd.add_argument("--effort", default="default", help="default omits thinking controls")
    run_cmd.add_argument("--temperature", type=float, default=0.0)
    run_cmd.add_argument("--top-p", type=float, default=1.0)
    run_cmd.add_argument("--timeout", type=int, default=120)
    run_cmd.add_argument("--max-tokens", type=int, default=1024)
    run_cmd.add_argument("--concurrency", type=int, default=8)
    run_cmd.add_argument("--no-template-kwargs", action="store_true", help="Omit chat_template_kwargs for strict OpenAI/cloud APIs")
    run_cmd.add_argument("--auth-mode", default="", help="api_key, oauth_adc, bearer_oauth, cli_headless, none")
    run_cmd.add_argument("--api-key-env", default="", help="Optional env var name containing Bearer API key")
    run_cmd.add_argument("--progress-file", default="", help="Optional JSONL progress event path")
    run_cmd.add_argument("--out", type=Path, required=True)
    diff = sub.add_parser("compare")
    diff.add_argument("reference", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--out", type=Path)
    diff.add_argument("--gallery", type=Path, help="Blind HTML sheet for the svg panel")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error(f"Refusing to overwrite {args.out}")
    if args.command == "prepare":
        items = prepare(args.panel, args.cache)
        validate_panel(args.panel, items)
        write(args.out, {"schema": VERSION, "panel": args.panel, "items": items})
        print(f"{args.panel} | {len(items)} items | {PANELS[args.panel]}")
    elif args.command == "run":
        if (min(args.timeout, args.max_tokens, args.concurrency) <= 0
                or (args.temperature is not None and not 0 <= args.temperature <= 2)
                or not 0 < args.top_p <= 1):
            parser.error("Invalid budget, sampling or concurrency")
        spec = read(args.manifest)
        if spec["schema"] != VERSION:
            parser.error("Regenerate the panel for this version")
        args.panel = spec["panel"]
        validate_panel(args.panel, spec["items"])
        emitter = None
        cb = None
        if getattr(args, "progress_file", ""):
            try:
                from progress_bus import ProgressEmitter
            except ImportError:
                from benchmarks.progress_bus import ProgressEmitter
            emitter = ProgressEmitter(args.progress_file)
            emitter.emit(args.panel, status="running", pillar=args.panel, completed=0, total=len(spec["items"]))
            t_prog = time.monotonic()
            passed_so_far = 0
            err_so_far = 0
            tok_so_far = 0

            def _cb(done, total, row):
                nonlocal passed_so_far, err_so_far, tok_so_far
                if row.get("status") == "pass":
                    passed_so_far += 1
                elif row.get("status") in ("error", "timeout"):
                    err_so_far += 1
                tok_so_far += int(row.get("output") or 0)
                dt = max(time.monotonic() - t_prog, 0.001)
                emitter.emit(
                    args.panel,
                    status="running",
                    pillar=args.panel,
                    completed=done,
                    total=total,
                    score_pct=None if args.panel == "svg" else ((100.0 * passed_so_far / done) if done else None),
                    tps=(tok_so_far / dt) if tok_so_far else None,
                    errors=err_so_far,
                )

            cb = _cb
        result = asyncio.run(run(spec["items"], args, on_progress=cb))
        write(args.out, result)
        validate_run(result)
        s = summary(result)
        has_err = any(r["status"] == "error" for r in result["rows"])
        all_to = bool(result["rows"]) and all(r["status"] == "timeout" for r in result["rows"])
        fatal = has_err or all_to
        err_cnt = s["outcomes"].get("error", 0) + s["outcomes"].get("timeout", 0)
        if emitter is not None:
            emitter.emit(
                args.panel,
                status="failed" if fatal else "done",
                pillar=args.panel,
                completed=s["attempts"],
                total=s["attempts"],
                score_pct=(100.0 * s["solved"] / s["attempts"]) if (not fatal and "solved" in s and s["attempts"]) else None,
                tps=s.get("wall_output_tps"),
                errors=err_cnt,
            )
        print(json.dumps(s, indent=2))
        if has_err:
            parser.error(f"Infrastructure or response errors saved in {args.out}")
        if all_to:
            parser.error(f"All requests timed out. Inspect {args.out}")
    else:
        ref, cand = read(args.reference), read(args.candidate)
        report = compare(ref, cand)
        if args.gallery:
            if ref["panel"] != "svg":
                parser.error("Use --gallery only for the svg panel")
            if args.out and args.out.resolve() == args.gallery.resolve():
                parser.error("Use separate paths for --out and --gallery")
            from quant_gallery import gallery
            gallery(ref, cand, args.gallery)
        if args.out:
            write(args.out, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from exc
