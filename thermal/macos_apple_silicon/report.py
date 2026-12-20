#!/usr/bin/env python3
"""
Read-only thermal-cap analyzer and live status monitor for Apple Silicon Macs.
Standard library only. Saves only hw.model, machdep.cpu.brand_string, RAM GB, and sw_vers
(never serial number, hostname, or username).
"""

import argparse
import json
import math
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path


def sysctl_str(name: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
    except Exception:
        return "unknown"


def get_machine_info() -> dict:
    model = sysctl_str("hw.model")
    chip = sysctl_str("machdep.cpu.brand_string")
    mem_bytes = sysctl_str("hw.memsize")
    try:
        ram_gb = int(round(int(mem_bytes) / (1024 ** 3)))
    except Exception:
        ram_gb = 0
    try:
        os_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    except Exception:
        os_ver = "unknown"
    try:
        os_build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    except Exception:
        os_build = "unknown"
    return {
        "hw_model": model,
        "chip": chip,
        "ram_gb": ram_gb,
        "os_version": os_ver,
        "os_build": os_build,
    }


def pstate_num(name: str):
    m = re.match(r"^P(\d+)$", name.strip())
    return int(m.group(1)) if m else None


def percentile(vals, p: float):
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def hottest_hid_die(hid: dict):
    if not hid:
        return None
    # Prefer die/SOC/GPU/PMU temperature sensors if labeled; fall back to max across all HID temps.
    die_vals = []
    all_vals = []
    for k, v in hid.items():
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            continue
        all_vals.append(v)
        kl = k.lower()
        if any(tok in kl for tok in ("tdie", "die", "gpu", "soc", "mtr")):
            die_vals.append(v)
    if die_vals:
        return max(die_vals)
    return max(all_vals) if all_vals else None


def _num_ok(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def gpuph_busy_share(gpuph: dict):
    if not isinstance(gpuph, dict) or not gpuph:
        return None
    total = sum(v for v in gpuph.values() if _num_ok(v))
    if total <= 0:
        return None
    off = gpuph.get("OFF", 0)
    if not _num_ok(off):
        off = 0
    return max(0.0, min(1.0, 1.0 - (off / total)))


def cltm_capped_share(gpu_cltm: dict):
    if not isinstance(gpu_cltm, dict) or not gpu_cltm:
        return None
    total = 0.0
    no_cltm = 0.0
    for k, v in gpu_cltm.items():
        if not _num_ok(v):
            continue
        if k == "NO_CLTM":
            total += v
            no_cltm += v
        elif pstate_num(k) is not None:
            total += v
    if total <= 0:
        return None
    return max(0.0, min(1.0, 1.0 - (no_cltm / total)))


def deepest_cltm_state(gpu_cltm: dict):
    if not isinstance(gpu_cltm, dict) or not gpu_cltm:
        return None
    deepest = None
    for k, v in gpu_cltm.items():
        if k == "NO_CLTM" or not _num_ok(v) or v <= 0:
            continue
        n = pstate_num(k)
        if n is not None:
            if deepest is None or n < deepest:
                deepest = n
    return deepest


def highest_bst_state(bst: dict):
    if not isinstance(bst, dict) or not bst:
        return None
    highest = None
    for k, v in bst.items():
        if not _num_ok(v) or v <= 0:
            continue
        n = pstate_num(k)
        if n is not None:
            if highest is None or n > highest:
                highest = n
    return highest


def analyze_samples(samples: list, machine: dict) -> dict:
    has_cltm = any(isinstance(s.get("gpu_cltm"), dict) and len(s["gpu_cltm"]) > 0 for s in samples)
    has_gpuph = any(isinstance(s.get("gpuph"), dict) and len(s["gpuph"]) > 0 for s in samples)
    has_bst = any(isinstance(s.get("bstgpuph"), dict) and len(s["bstgpuph"]) > 0 for s in samples)
    has_gpu_w = any(isinstance(s.get("gpu_w"), (int, float)) for s in samples)

    # Decide load rule: >50 W if at least 3 samples (or >=1.5s) exceed 50 W, otherwise >50% GPUPH busy.
    over_50w_samples = [
        float(s.get("dt") or 0.5)
        for s in samples
        if _num_ok(s.get("gpu_w")) and s["gpu_w"] > 50.0
    ]
    ever_over_50w = len(over_50w_samples) >= 3 or sum(over_50w_samples) >= 1.5
    if ever_over_50w:
        load_rule = ">50 W"
    else:
        load_rule = ">50% busy"

    def is_under_load(s: dict) -> bool:
        if ever_over_50w:
            w = s.get("gpu_w")
            return _num_ok(w) and w > 50.0
        b = gpuph_busy_share(s.get("gpuph"))
        return b is not None and b > 0.50

    # Carry forward last SMC snapshot so every sample has nearest SMC values
    last_smc = {}
    enriched = []
    for s in samples:
        if isinstance(s.get("smc"), dict):
            last_smc = s["smc"]
        enriched.append((s, last_smc))

    # Find highest observed BSTGPUPH state across all samples
    global_highest_bst = None
    for s, _ in enriched:
        hb = highest_bst_state(s.get("bstgpuph"))
        if hb is not None and (global_highest_bst is None or hb > global_highest_bst):
            global_highest_bst = hb

    cap_onset_s = None
    tvs1_at_onset = None
    load_time_s = 0.0
    capped_time_s = 0.0
    has_cltm_under_load = False
    deepest_cltm = None

    busy_samples = 0
    top_bst_requested = 0

    w_before_cap = []
    w_while_capped = []
    w_all_load = []

    peak_fan_tgt = None
    peak_fan_act = None
    f0mx = None
    f1mx = None

    hottest_die = None
    max_tvdg = None
    max_tvs1 = None
    peak_tp = None
    pd0r_vals = []
    gpuph_busy_load = []

    for s, smc in enriched:
        raw_dt = s.get("dt")
        dt = float(raw_dt) if _num_ok(raw_dt) and raw_dt > 0 else 0.5

        die = hottest_hid_die(s.get("hid"))
        if die is not None and (hottest_die is None or die > hottest_die):
            hottest_die = die

        tp = s.get("thermal_pressure")
        if _num_ok(tp) and (peak_tp is None or tp > peak_tp):
            peak_tp = int(tp)

        if smc:
            for fk in ("F0Tg", "F1Tg"):
                v = smc.get(fk)
                if _num_ok(v) and (peak_fan_tgt is None or v > peak_fan_tgt):
                    peak_fan_tgt = v
            for fk in ("F0Ac", "F1Ac"):
                v = smc.get(fk)
                if _num_ok(v) and (peak_fan_act is None or v > peak_fan_act):
                    peak_fan_act = v
            if _num_ok(smc.get("F0Mx")) and smc["F0Mx"] > 0:
                f0mx = smc["F0Mx"]
            if _num_ok(smc.get("F1Mx")) and smc["F1Mx"] > 0:
                f1mx = smc["F1Mx"]
            if isinstance(smc.get("TVDG"), (int, float)) and not isinstance(smc.get("TVDG"), bool):
                if max_tvdg is None or smc["TVDG"] > max_tvdg:
                    max_tvdg = smc["TVDG"]
            if isinstance(smc.get("TVS1"), (int, float)) and not isinstance(smc.get("TVS1"), bool):
                if max_tvs1 is None or smc["TVS1"] > max_tvs1:
                    max_tvs1 = smc["TVS1"]

        if isinstance(s.get("smc"), dict) and _num_ok(s["smc"].get("PD0R")):
            pd0r_vals.append(s["smc"]["PD0R"])

        if not is_under_load(s):
            continue

        load_before_s = load_time_s
        load_time_s += dt

        b = gpuph_busy_share(s.get("gpuph"))
        if b is not None:
            gpuph_busy_load.append(b * 100.0)

        # Busy sample check for BSTGPUPH
        if isinstance(s.get("bstgpuph"), dict) and global_highest_bst is not None:
            busy_samples += 1
            top_key = f"P{global_highest_bst}"
            top_val = s["bstgpuph"].get(top_key, 0)
            if _num_ok(top_val) and top_val > 0:
                top_bst_requested += 1

        cshare = cltm_capped_share(s.get("gpu_cltm")) if has_cltm else None
        if cshare is not None:
            has_cltm_under_load = True
            capped_time_s += cshare * dt
            if cshare > 0.0 and cap_onset_s is None:
                cap_onset_s = max(0.0, load_before_s)
                if smc and isinstance(smc.get("TVS1"), (int, float)) and not isinstance(smc.get("TVS1"), bool):
                    tvs1_at_onset = smc["TVS1"]
            dc = deepest_cltm_state(s.get("gpu_cltm"))
            if dc is not None and (deepest_cltm is None or dc < deepest_cltm):
                deepest_cltm = dc

        w = s.get("gpu_w")
        if _num_ok(w):
            w_all_load.append(w)
            if cshare is not None and cshare > 0.0:
                w_while_capped.append(w)
            elif cap_onset_s is None:
                w_before_cap.append(w)

    pct_capped = (100.0 * capped_time_s / load_time_s) if (has_cltm_under_load and load_time_s > 0) else 0.0

    if not has_cltm or not has_cltm_under_load:
        verdict = "UNKNOWN"
    elif cap_onset_s is not None:
        verdict = "CAPPED"
    elif load_time_s < 240.0:
        verdict = "TOO SHORT"
    else:
        verdict = "NOT CAPPED"

    return {
        "machine": machine,
        "channels": {
            "GPU_Energy": has_gpu_w,
            "GPUPH": has_gpuph,
            "BSTGPUPH": has_bst,
            "GPU_CLTM": has_cltm,
        },
        "verdict": verdict,
        "load_time_s": load_time_s,
        "load_rule": load_rule,
        "cap_onset_s": cap_onset_s,
        "pct_capped": pct_capped,
        "deepest_cltm": f"P{deepest_cltm}" if deepest_cltm is not None else "NO_CLTM",
        "highest_bst": f"P{global_highest_bst}" if global_highest_bst is not None else "n/a",
        "top_bst_requested": top_bst_requested,
        "busy_samples": busy_samples,
        "gpu_w_p90_before_cap": percentile(w_before_cap, 90.0),
        "gpu_w_p90_while_capped": percentile(w_while_capped, 90.0),
        "gpu_w_mean_load": statistics.mean(w_all_load) if w_all_load else None,
        "gpu_w_p50_load": percentile(w_all_load, 50.0),
        "gpu_w_p90_load": percentile(w_all_load, 90.0),
        "gpu_busy_mean_pct": statistics.mean(gpuph_busy_load) if gpuph_busy_load else None,
        "peak_fan_tgt": peak_fan_tgt,
        "peak_fan_act": peak_fan_act,
        "f0mx": f0mx,
        "f1mx": f1mx,
        "hottest_die": hottest_die,
        "max_tvdg": max_tvdg,
        "max_tvs1": max_tvs1,
        "tvs1_at_onset": tvs1_at_onset,
        "peak_tp": peak_tp,
        "pd0r_median": statistics.median(pd0r_vals) if pd0r_vals else None,
        "pd0r_peak": max(pd0r_vals) if pd0r_vals else None,
        "sample_count": len(samples),
    }


def format_summary(res: dict) -> str:
    m = res["machine"]
    lines = []
    lines.append(
        f"Mac: {m['hw_model']} · {m['chip']} · {m['ram_gb']} GB · macOS {m['os_version']} ({m['os_build']})"
    )
    lines.append(f"Verdict: {res['verdict']}")
    lines.append(f"Load: {res['load_time_s']:.1f} s under load (rule: {res['load_rule']})")

    if res["cap_onset_s"] is not None:
        lines.append(
            f"Cap onset: {res['cap_onset_s']:.1f} s into load · capped {res['pct_capped']:.1f}% of load time"
        )
    else:
        lines.append(f"Cap onset: n/a · capped {res['pct_capped']:.1f}% of load time")

    lines.append(
        f"GPU states: deepest GPU_CLTM {res['deepest_cltm']} · highest BSTGPUPH {res['highest_bst']} · "
        f"top state requested in {res['top_bst_requested']} of {res['busy_samples']} busy samples"
    )

    wb = f"{res['gpu_w_p90_before_cap']:.1f} W" if res["gpu_w_p90_before_cap"] is not None else "n/a"
    wc = f"{res['gpu_w_p90_while_capped']:.1f} W" if res["gpu_w_p90_while_capped"] is not None else "n/a"
    lines.append(f"GPU power, 90th percentile: {wb} before cap · {wc} while capped")

    if res["peak_fan_tgt"] is not None and res["f0mx"]:
        pct = 100.0 * res["peak_fan_tgt"] / res["f0mx"]
        act = f"{res['peak_fan_act']:.0f} rpm" if res["peak_fan_act"] is not None else "n/a"
        lines.append(
            f"Fans: peak target {res['peak_fan_tgt']:.0f} rpm = {pct:.1f}% of F0Mx {res['f0mx']:.0f} rpm · peak actual {act}"
        )
    else:
        lines.append("Fans: n/a")

    die_s = f"{res['hottest_die']:.1f} °C" if res["hottest_die"] is not None else "n/a"
    tvdg_s = f"{res['max_tvdg']:.1f} °C" if res["max_tvdg"] is not None else "n/a"
    tvs1_s = f"{res['max_tvs1']:.1f} °C" if res["max_tvs1"] is not None else "n/a"
    onset_s = f"{res['tvs1_at_onset']:.1f} °C" if res["tvs1_at_onset"] is not None else "n/a"
    lines.append(f"Temps: hottest HID die {die_s} · TVDG {tvdg_s} · TVS1 {tvs1_s}, {onset_s} at onset")

    tp_s = str(res["peak_tp"]) if res["peak_tp"] is not None else "n/a"
    lines.append(f"Thermal pressure: peak {tp_s}")

    if res["pd0r_median"] is not None:
        lines.append(
            f"PD0R (undocumented, may be system power): median {res['pd0r_median']:.1f} W · peak {res['pd0r_peak']:.1f} W"
        )
    else:
        lines.append("PD0R (undocumented, may be system power): n/a")

    return "\n".join(lines)


def run_self_check(samples: list) -> bool:
    ok = True
    gpu_ws = [s["gpu_w"] for s in samples if isinstance(s.get("gpu_w"), (int, float))]
    f0mxs = [
        s["smc"]["F0Mx"]
        for s in samples
        if isinstance(s.get("smc"), dict) and isinstance(s["smc"].get("F0Mx"), (int, float))
    ]
    hid_cnt = max((len(s.get("hid") or {}) for s in samples), default=0)
    smc_cnt = max((len(s.get("smc") or {}) for s in samples), default=0)

    has_e = bool(gpu_ws)
    has_g = any(isinstance(s.get("gpuph"), dict) and s["gpuph"] for s in samples)
    has_b = any(isinstance(s.get("bstgpuph"), dict) and s["bstgpuph"] for s in samples)
    has_c = any(isinstance(s.get("gpu_cltm"), dict) and s["gpu_cltm"] for s in samples)

    print("=== Self-Check (Read-Only) ===")
    print(
        f"IOReport channels: GPU Energy={'FOUND' if has_e else 'MISSING'}, "
        f"GPUPH={'FOUND' if has_g else 'MISSING'}, "
        f"BSTGPUPH={'FOUND' if has_b else 'MISSING'}, "
        f"GPU_CLTM={'FOUND' if has_c else 'MISSING'}"
    )
    print(f"HID temperature sensors: {hid_cnt}")
    print(f"AppleSMC keys (flt T/P/F): {smc_cnt}")

    if gpu_ws:
        med_w = statistics.median(gpu_ws)
        print(f"Idle GPU power median: {med_w:.2f} W (expect < 15 W)")
        if med_w >= 15.0:
            print("WARNING: Idle GPU power >= 15 W — readings look wrong (or GPU is currently busy).")
            ok = False
    else:
        print("WARNING: GPU Energy channel missing — readings look wrong.")
        ok = False

    if f0mxs:
        mx = f0mxs[0]
        print(f"AppleSMC F0Mx: {mx:.1f} rpm (expect 1,000..10,000 rpm)")
        if not (1000.0 <= mx <= 10000.0):
            print("WARNING: F0Mx out of 1,000..10,000 rpm — readings look wrong.")
            ok = False
    else:
        print("INFO: F0Mx missing from AppleSMC (expected on fanless Macs).")

    # Print sample key presence for TVS1, TVDG, PD0R, F0Ac, F0Tg
    smc0 = next((s["smc"] for s in samples if isinstance(s.get("smc"), dict)), {})
    present = {k: smc0.get(k) for k in ("F0Ac", "F1Ac", "F0Tg", "F1Tg", "F0Mn", "F0Mx", "TVS1", "TVDG", "PD0R")}
    print("Key SMC snapshot:", ", ".join(f"{k}={v:.1f}" if isinstance(v, (int, float)) else f"{k}=n/a" for k, v in present.items()))
    return ok


def main():
    ap = argparse.ArgumentParser(description="Read-only Apple Silicon GPU thermal-cap report.")
    ap.add_argument("--jsonl", help="Path to existing JSONL file (or output path when --live is set)")
    ap.add_argument("--live", action="store_true", help="Read JSONL live from stdin, print 5s status lines, save to --jsonl")
    ap.add_argument("--duration", type=float, default=600.0, help="Max duration in seconds for --live (default 600)")
    ap.add_argument("--self-check", action="store_true", help="Run idle self-checks on samples")
    ap.add_argument("--summary-json", help="Optional path to write machine-readable summary JSON")
    args = ap.parse_args()

    machine = get_machine_info()
    samples = []

    if args.live:
        stop_flag = {"stop": False}

        def handle_sig(signum, frame):
            stop_flag["stop"] = True
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, handle_sig)
        signal.signal(signal.SIGTERM, handle_sig)

        if args.jsonl:
            Path(args.jsonl).parent.mkdir(parents=True, exist_ok=True)
        out_fp = open(args.jsonl, "w", encoding="utf-8") if args.jsonl else None
        if out_fp:
            out_fp.write(json.dumps({"machine": machine}) + "\n")
            out_fp.flush()

        t_start = time.monotonic()
        last_print = 0.0
        last_smc = {}

        try:
            for line in sys.stdin:
                if stop_flag["stop"]:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    s = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(s, dict) or "t" not in s:
                    continue
                samples.append(s)
                if out_fp:
                    out_fp.write(line + "\n")
                    out_fp.flush()
                if isinstance(s.get("smc"), dict):
                    last_smc = s["smc"]

                elapsed = time.monotonic() - t_start
                if elapsed - last_print >= 5.0:
                    last_print = elapsed
                    w = s.get("gpu_w")
                    w_str = f"{w:5.1f}W" if isinstance(w, (int, float)) else "  n/a"
                    die = hottest_hid_die(s.get("hid"))
                    die_str = f"{die:4.1f}C" if die is not None else " n/a"
                    tvs1 = last_smc.get("TVS1")
                    tvs1_str = f"{tvs1:4.1f}C" if isinstance(tvs1, (int, float)) else " n/a"
                    f_act = last_smc.get("F0Ac")
                    f_tgt = last_smc.get("F0Tg")
                    f_mx = last_smc.get("F0Mx")
                    fan_str = (
                        f"{f_act:.0f}/{f_tgt:.0f} (max {f_mx:.0f})"
                        if all(isinstance(x, (int, float)) for x in (f_act, f_tgt, f_mx))
                        else "n/a"
                    )
                    cs = cltm_capped_share(s.get("gpu_cltm"))
                    if cs is None:
                        cap_str = "CLTM=missing"
                    elif cs > 0.0:
                        dc = deepest_cltm_state(s.get("gpu_cltm"))
                        cap_str = f"CAPPING({cs*100:.0f}% P{dc})" if dc is not None else f"CAPPING({cs*100:.0f}%)"
                    else:
                        cap_str = "NO_CLTM"
                    print(
                        f"[{elapsed:5.0f}s] GPU={w_str} | die={die_str} | TVS1={tvs1_str} | fan={fan_str} | {cap_str}",
                        flush=True,
                    )

                if args.duration > 0 and elapsed >= args.duration:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if out_fp:
                out_fp.close()
    else:
        if not args.jsonl:
            ap.error("--jsonl is required unless --live is set")
        with open(args.jsonl, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                if "machine" in obj and "t" not in obj:
                    machine = obj["machine"]
                elif "t" in obj:
                    samples.append(obj)

    if args.self_check:
        ok = run_self_check(samples)
        sys.exit(0 if ok else 1)

    res = analyze_samples(samples, machine)
    print()
    print(format_summary(res))
    if res["gpu_w_mean_load"] is not None:
        busy_s = f"{res['gpu_busy_mean_pct']:.1f}%" if res["gpu_busy_mean_pct"] is not None else "n/a"
        print(
            f"[Extra silicon telemetry under load: mean={res['gpu_w_mean_load']:.1f} W, "
            f"p50={res['gpu_w_p50_load']:.1f} W, p90={res['gpu_w_p90_load']:.1f} W, mean GPUPH busy={busy_s}]"
        )
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
