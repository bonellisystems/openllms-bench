#!/usr/bin/env python3
"""Unified Full Gambit runner covering upstream public, Docker workspace, and clean-room Open-RE suites.

Usage:
  python benchmarks/full_gambit.py --list
  python benchmarks/full_gambit.py --check
  python benchmarks/full_gambit.py --suite math_500 --url http://HOST:PORT/v1 --model MODEL --out out.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

_BENCH_DIR = Path(__file__).resolve().parent
_ROOT = _BENCH_DIR.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from benchmarks.cli_provider_bridge import BridgeHandle
from benchmarks.progress_bus import ProgressEmitter
from benchmarks.provider_router import (
    PROVIDERS,
    default_auth_mode_for,
    is_cli_provider,
    is_local_endpoint,
    lookup_local_rig_peak_slo,
    redact_secrets,
    resolve_local_peak_slo_concurrency,
    resolve_api_key,
    resolve_openai_compat_target,
)
from benchmarks.suites import GAMBIT_CATALOG, get_self_checks, get_stage_runner, list_stages
from benchmarks.suites.runtime import OpenAICompatClient


def run_self_checks() -> int:
    checks = get_self_checks()
    failed = 0
    print(f"=== Full Gambit Oracle & Negative-Control Self-Check ({len(checks)} checks) ===")
    for sid, fn in sorted(checks.items()):
        try:
            pos, neg = fn()
            ok = bool(pos and neg)
            status = "PASS" if ok else "FAIL"
            print(f"  {sid:26s} | oracle={pos} | neg_ctrl={neg} | {status}")
        except Exception as exc:
            ok = False
            print(f"  {sid:26s} | ERROR: {redact_secrets(str(exc))[:160]} | FAIL")
        if not ok:
            failed += 1
    return 0 if failed == 0 else 1


def main() -> int:
    if os.name != "nt":
        def _sigterm_exit(_signum, _frame):  # type: ignore[no-untyped-def]
            raise SystemExit(143)
        try:
            signal.signal(signal.SIGTERM, _sigterm_exit)
        except (ValueError, OSError):
            pass
    ap = argparse.ArgumentParser(description="OpenLLMs Full Gambit Benchmark Runner")
    ap.add_argument("--list", action="store_true", help="List all Full Gambit benchmark stages and provenance")
    ap.add_argument("--check", action="store_true", help="Run positive oracle + negative control self-checks")
    ap.add_argument("--suite", default="", help="Single stage ID or comma-separated stage IDs")
    ap.add_argument("--url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--provider", default="local")
    ap.add_argument("--auth-mode", default="", help="Auth mode (empty = provider default)")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--token-cmd", default="")
    ap.add_argument("--cli-path", default="")
    ap.add_argument("--effort", default="default")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None, help="Explicit hard completion token cap (unset = suite default)")
    ap.add_argument("--concurrency", type=int, default=4, help="Parallel item concurrency for supported suites")
    ap.add_argument("--visuals-dir", default="", help="Directory to save generated HTML/3D/Voxel visual artifacts")
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--fast", action="store_true", help="Run capped fast subset per suite")
    ap.add_argument("--no-template-kwargs", action="store_true")
    ap.add_argument("--cache-dir", default="results/quant-cache")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--judge-model", default="")
    ap.add_argument("--judge-provider", default="", help="Provider for judge endpoint (default: openai-compat)")
    ap.add_argument("--judge-api-key-env", default="")
    ap.add_argument("--progress-file", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    if args.list:
        for st in list_stages():
            print(f"{st['id']:22s} | {st['provenance']:20s} | {st['family']:20s} | n={st['default_n']:3d} (fast={st['fast_n']:2d}) | {st['name']}")
        return 0

    if args.check:
        return run_self_checks()

    args.provider = str(args.provider or "local").strip().lower()
    args.model = str(args.model or "").strip()
    args.judge_provider = str(args.judge_provider or "").strip().lower()
    args.judge_model = str(args.judge_model or "").strip()
    args.judge_url = str(args.judge_url or "").strip()
    args.judge_api_key_env = str(args.judge_api_key_env or "").strip()
    if not args.suite or not args.model:
        ap.error("--suite and --model are required unless --list or --check is specified")
    raw_ids = [s.strip() for s in args.suite.split(",") if s.strip()]
    if not raw_ids:
        ap.error("--suite must contain at least one suite ID")
    if len(raw_ids) != len(set(raw_ids)):
        ap.error(f"Duplicate suite IDs in --suite: {raw_ids}")
    stage_ids = raw_ids
    unknown = [s for s in stage_ids if s not in GAMBIT_CATALOG]
    if unknown:
        ap.error(f"Unknown suite(s): {unknown}")
    if len(stage_ids) == 1 and not args.out and not args.out_dir:
        ap.error("--out (or --out-dir) is required")
    if len(stage_ids) > 1 and args.out:
        ap.error("Use --out-dir instead of --out when running multiple suites")
    if len(stage_ids) > 1 and not args.out_dir:
        ap.error("--out-dir is required when running multiple suites")
    if args.concurrency < 1 or args.timeout < 1:
        ap.error("--concurrency and --timeout must be >= 1")
    if args.max_tokens is not None and args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    eff_is_thinking = str(getattr(args, "effort", "") or "").strip().lower() not in ("", "default", "off", "none")
    eff_temp = 0.0 if (args.temperature is None and args.provider == "local" and not eff_is_thinking) else args.temperature
    if eff_temp is not None and (not math.isfinite(eff_temp) or not (0.0 <= eff_temp <= 2.0)):
        ap.error("--temperature must be finite and in [0.0, 2.0]")
    if bool(args.judge_url) != bool(args.judge_model) and (args.judge_provider in ("", "local", "openai-compat")):
        ap.error("Both --judge-url and --judge-model are required when configuring a local/openai-compat judge")
    if args.judge_url and not args.judge_model:
        ap.error("--judge-model is required when --judge-url is provided")
    if args.judge_provider and not args.judge_model:
        ap.error("--judge-model is required when --judge-provider is provided")
    if args.judge_api_key_env and not args.judge_model:
        ap.error("--judge-model is required when --judge-api-key-env is provided")
    if args.judge_api_key_env and not os.environ.get(args.judge_api_key_env, "").strip():
        ap.error(f"--judge-api-key-env {args.judge_api_key_env!r} is not set in environment")
    if args.judge_model and args.judge_model.strip().lower() == args.model.strip().lower():
        ap.error("Judge model cannot match candidate model (self-judging is forbidden)")
    if args.provider not in PROVIDERS:
        ap.error(f"Unsupported --provider {args.provider!r}")
    if is_cli_provider(args.provider):
        from benchmarks.provider_router import find_cli_binary
        _bin_name = {"cli-claude": "claude", "cli-gemini": "gemini", "cli-codex": "codex"}.get(args.provider, "")
        if not find_cli_binary(_bin_name, override_path=args.cli_path):
            ap.error(f"CLI binary not found for --provider {args.provider!r}")
    else:
        cand_auth = args.auth_mode or default_auth_mode_for(args.provider)
        if args.provider not in ("local", "openai-compat") or args.api_key_env:
            try:
                resolve_api_key(args.provider, api_key_env=args.api_key_env, auth_mode=cand_auth)
            except (ValueError, RuntimeError) as exc:
                ap.error(f"Credentials preflight failed for --provider {args.provider!r}: {redact_secrets(str(exc))}")
    if args.judge_model:
        j_pref_prov = args.judge_provider.strip() or ("openai-compat" if args.judge_url.strip() else "local")
        if j_pref_prov not in PROVIDERS:
            ap.error(f"Unsupported --judge-provider {j_pref_prov!r}")
        if not is_cli_provider(j_pref_prov):
            j_pref_auth = "none" if (j_pref_prov in ("local", "openai-compat") and not args.judge_api_key_env) else default_auth_mode_for(j_pref_prov)
            try:
                resolve_api_key(j_pref_prov, api_key_env=args.judge_api_key_env, auth_mode=j_pref_auth)
            except (ValueError, RuntimeError) as exc:
                ap.error(f"Judge credentials preflight failed for --judge-provider {j_pref_prov!r}: {redact_secrets(str(exc))}")
    if is_cli_provider(args.provider):
        bad_vis = [s for s in stage_ids if GAMBIT_CATALOG[s].get("modality") == "vision"]
        if bad_vis:
            ap.error(f"Vision suite(s) {bad_vis} are not supported on CLI provider {args.provider!r}")
        bad_tools = [s for s in stage_ids if GAMBIT_CATALOG[s].get("requires_tools")]
        if bad_tools:
            ap.error(f"Tool-calling suite(s) {bad_tools} are not supported on CLI provider {args.provider!r}")
    req_judge = [s for s in stage_ids if GAMBIT_CATALOG[s].get("requires_judge")]
    judge_ok = bool(
        args.judge_model.strip()
        and (
            args.judge_url.strip()
            or args.judge_provider.strip().lower() not in ("", "local", "openai-compat")
        )
    )
    if req_judge and not judge_ok:
        ap.error(f"Suite(s) {req_judge} require --judge-model and either --judge-url or a cloud --judge-provider")
    req_hf = [s for s in stage_ids if GAMBIT_CATALOG[s].get("requires_hf_token")]
    if req_hf and not (os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()):
        ap.error(f"Gated suite(s) {req_hf} require HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) in environment")
    req_docker = [s for s in stage_ids if GAMBIT_CATALOG[s].get("requires_docker")]
    if req_docker:
        from benchmarks.mac_enterprise import check_docker_daemon
        d_ok, d_info = check_docker_daemon()
        if not d_ok:
            ap.error(f"Docker suite(s) {req_docker} require Docker Desktop to be running: {d_info}")

    tgt = resolve_openai_compat_target(
        args.provider,
        args.model,
        url=args.url,
        auth_mode=args.auth_mode,
        api_key_env=args.api_key_env,
        token_cmd=args.token_cmd,
    )
    emitter = ProgressEmitter(args.progress_file)
    cache_dir = Path(args.cache_dir)

    eff_timeout = int(args.timeout)
    if (args.effort or "").lower() not in ("", "default", "off", "none"):
        eff_timeout = max(eff_timeout, 900)
    if any(s in stage_ids for s in ("aa_lcr", "mlcr_aa", "gdpval_docker", "aa_briefcase_lite", "atlas_finance_docker")):
        eff_timeout = max(eff_timeout, 600)
    if any(s in stage_ids for s in ("code2video_re", "vials_vision", "mmmu_pro", "healthbench", "livecode_local")):
        eff_timeout = max(eff_timeout, 480)
    if any(s in stage_ids for s in ("hle_diamond", "livecode_local")):
        if (args.effort or "").lower() in ("high", "xhigh", "max", "ultra"):
            eff_timeout = max(eff_timeout, 1800)
        else:
            eff_timeout = max(eff_timeout, 1200)
    if (args.provider or "").lower() == "xai":
        eff_timeout = max(eff_timeout, 900)
    if any(s in stage_ids for s in ("voxel_worlds_re", "aa_3d_re", "cyan_spaceport_3d", "code2video_re")):
        eff_timeout = max(eff_timeout, 1800)

    any_failed = False
    with contextlib.ExitStack() as stack:
        eff_concurrency = max(1, int(args.concurrency or 1))
        if tgt["needs_bridge"]:
            if tgt["bridge_mode"] == "cli-codex":
                if eff_concurrency == 2 and not any(s in stage_ids for s in ("aa_lcr", "mlcr_aa")):
                    eff_concurrency = 6
                eff_concurrency = min(eff_concurrency, 12)
                bridge_max_c = max(6, eff_concurrency)
            elif tgt["bridge_mode"].startswith("cli-"):
                eff_concurrency = min(eff_concurrency, 2)
                bridge_max_c = 2
            else:
                bridge_max_c = max(4, eff_concurrency)
            bridge_ctx = BridgeHandle(
                tgt["bridge_mode"],
                default_model=args.model,
                max_concurrency=bridge_max_c,
                timeout_s=eff_timeout,
                cli_path=args.cli_path,
                api_key_env=args.api_key_env,
                auth_mode=args.auth_mode or "api_key",
                token_cmd=args.token_cmd,
                upstream_url=args.url if tgt["bridge_mode"] in ("anthropic", "google-vertex") and args.url else "",
            )
            base_url, api_key = bridge_ctx.start()
            stack.callback(bridge_ctx.stop)
        else:
            base_url, api_key = tgt["base_url"], tgt["api_key"]

        local_peak_slo = lookup_local_rig_peak_slo(base_url) if is_local_endpoint(args.provider, base_url) else None
        if local_peak_slo:
            stage_concurrencies = {
                sid: resolve_local_peak_slo_concurrency(args.provider, base_url, sid, eff_concurrency, peak_slo=local_peak_slo)
                for sid in stage_ids
            }
            max_stage_c = max(stage_concurrencies.values())
            if any(
                s in stage_ids
                for s in (
                    "hle_diamond", "livecode_local", "code2video_re", "aa_3d_re",
                    "voxel_worlds_re", "vials_vision", "mmmu_pro", "screenspot_pro",
                    "aa_lcr", "mlcr_aa",
                )
            ):
                eff_timeout = max(eff_timeout, 1800)
            if (args.effort or "").lower() not in ("", "default", "off", "none") and "hle_diamond" in stage_ids:
                eff_timeout = max(eff_timeout, 4500)
            if (args.effort or "").lower() in ("high", "xhigh", "max", "ultra") and any(
                s in stage_ids for s in ("voxel_worlds_re", "aa_3d_re", "code2video_re", "hle_diamond", "livecode_local", "vials_vision", "mmmu_pro")
            ):
                eff_timeout = max(eff_timeout, 4500)
            elif (args.effort or "").lower() in ("high", "xhigh", "max", "ultra") and "math_500" in stage_ids:
                eff_timeout = max(eff_timeout, 2700)
        else:
            if (args.provider or "").lower() == "xai":
                if any(s in stage_ids for s in ("hle_diamond", "aa_lcr", "mmmu_pro", "vials_vision", "livecode_local")):
                    eff_concurrency = min(eff_concurrency, 3)
                else:
                    eff_concurrency = min(eff_concurrency, 4)
            elif is_local_endpoint(args.provider, base_url):
                if any(s in stage_ids for s in ("code2video_re", "hle_diamond")):
                    eff_concurrency = min(eff_concurrency, 4)
                elif "livecode_local" in stage_ids:
                    eff_concurrency = min(eff_concurrency, 6)
            stage_concurrencies = {sid: eff_concurrency for sid in stage_ids}
            max_stage_c = eff_concurrency

        judge_client = None
        if args.judge_model:
            j_prov = args.judge_provider or ("openai-compat" if args.judge_url else "local")
            j_tgt = resolve_openai_compat_target(
                j_prov,
                args.judge_model,
                url=args.judge_url,
                auth_mode="none" if (j_prov in ("local", "openai-compat") and not args.judge_api_key_env) else "",
                api_key_env=args.judge_api_key_env,
            )
            j_timeout = float(max(180, args.timeout))
            if j_tgt["needs_bridge"]:
                j_bridge = BridgeHandle(
                    j_tgt["bridge_mode"],
                    default_model=args.judge_model,
                    max_concurrency=2 if j_tgt["bridge_mode"].startswith("cli-") else max(4, max_stage_c),
                    timeout_s=int(j_timeout),
                    api_key_env=args.judge_api_key_env,
                    upstream_url=args.judge_url if j_tgt["bridge_mode"] in ("anthropic", "google-vertex") and args.judge_url else "",
                )
                j_base, j_key = j_bridge.start()
                stack.callback(j_bridge.stop)
            else:
                j_base, j_key = j_tgt["base_url"], j_tgt["api_key"]
            judge_client = stack.enter_context(
                OpenAICompatClient(
                    j_base,
                    args.judge_model,
                    api_key=j_key,
                    provider=j_prov,
                    effort="default",
                    timeout_s=j_timeout,
                    max_tokens=2048,
                    max_connections=max(64, max_stage_c),
                    no_template_kwargs=not j_tgt["send_template_kwargs"],
                )
            )

        client = stack.enter_context(
            OpenAICompatClient(
                base_url,
                args.model,
                api_key=api_key,
                provider=args.provider,
                timeout_s=float(eff_timeout),
                effort=args.effort,
                temperature=eff_temp,
                max_tokens=int(args.max_tokens) if args.max_tokens is not None else 2048,
                explicit_max_tokens=(args.max_tokens is not None),
                max_connections=max(64, max_stage_c),
                no_template_kwargs=args.no_template_kwargs or (not tgt["send_template_kwargs"]),
            )
        )
        for sid in stage_ids:
            meta = GAMBIT_CATALOG[sid]
            total_hint = meta["fast_n"] if args.fast else meta["default_n"]
            dest = Path(args.out) if (len(stage_ids) == 1 and args.out) else (Path(args.out_dir or ".") / f"{sid}.json")
            vis_dir = Path(args.visuals_dir) if args.visuals_dir else (dest.parent / "visuals" / dest.stem)
            last_completed = 0
            emitter.emit(sid, status="running", pillar=sid, completed=0, total=total_hint, message=f"Starting {meta['name']}")

            def _cb(ev: dict[str, Any], _s=sid) -> None:
                nonlocal last_completed
                last_completed = int(ev.get("completed") or 0)
                emitter.emit(
                    _s,
                    status=str(ev.get("status") or "running"),
                    pillar=str(ev.get("pillar") or _s),
                    completed=last_completed,
                    total=int(ev.get("total") or total_hint),
                    score_pct=ev.get("score_pct"),
                    tps=ev.get("tps"),
                    wall_s=ev.get("wall_s"),
                    prompt_tokens=int(ev.get("prompt_tokens") or 0),
                    completion_tokens=int(ev.get("completion_tokens") or 0),
                    reasoning_tokens=int(ev.get("reasoning_tokens") or 0),
                    leaks=int(ev.get("leaks") or 0),
                    errors=int(ev.get("errors") or 0),
                )

            try:
                runner = get_stage_runner(sid)
                result = runner(
                    client,
                    fast=args.fast,
                    cache_dir=cache_dir,
                    judge_client=judge_client,
                    concurrency=stage_concurrencies[sid],
                    visuals_dir=vis_dir,
                    on_progress=_cb,
                )
                result["model"] = args.model
                result["provider"] = args.provider
                result["transport"] = tgt["transport"]
                result["effort"] = args.effort
                result["config"] = {
                    "effort": args.effort,
                    "temperature": eff_temp,
                    "max_tokens": args.max_tokens,
                    "explicit_max_tokens": args.max_tokens is not None,
                    "fast": bool(args.fast),
                    "concurrency": stage_concurrencies[sid],
                    "timeout_s": eff_timeout,
                    "judge_provider": (args.judge_provider or ("openai-compat" if args.judge_url else "local")) if args.judge_model else "",
                    "judge_model": args.judge_model,
                }
                dest.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.stem}_", suffix=".tmp")
                replaced = False
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as tf:
                        tf.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
                    Path(tmp_name).replace(dest)
                    replaced = True
                finally:
                    if not replaced:
                        try:
                            Path(tmp_name).unlink(missing_ok=True)
                        except OSError:
                            pass
                s = result["summary"]
                ok_suite = s["state"] in ("scored", "review")
                if not ok_suite:
                    any_failed = True
                emitter.emit(
                    sid,
                    status="done" if ok_suite else "failed",
                    pillar=sid,
                    completed=s["n"],
                    total=max(total_hint, s["n"]),
                    score_pct=s["score_pct"],
                    tps=s["tps"],
                    wall_s=s.get("wall_s"),
                    prompt_tokens=int(s.get("prompt_tokens") or 0),
                    completion_tokens=int(s.get("completion_tokens") or 0),
                    reasoning_tokens=int(s.get("reasoning_tokens") or 0),
                    leaks=s["leaks"],
                    errors=s["errors"],
                    message=f"{s['passed']}/{s['n']} ({s['score_pct']}%)" if ok_suite else f"invalid ({s['errors']} errors)",
                )
                print(f"[{sid}] state={s['state']} score={s['score_pct']}% ({s['passed']}/{s['n']}, errors={s['errors']}) -> {dest}", flush=True)
            except Exception as exc:
                any_failed = True
                msg = redact_secrets(str(exc))
                emitter.emit(sid, status="failed", pillar=sid, completed=last_completed, total=total_hint, errors=1, message=msg[:240])
                print(f"[{sid}] FAILED: {msg}", file=sys.stderr, flush=True)
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
