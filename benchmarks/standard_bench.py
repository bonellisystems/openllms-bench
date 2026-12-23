#!/usr/bin/env python3
"""Standard local benchmark suite for Mac Studio M5 Ultra (512 GB unified memory).

Implements the full 5-part benchmarking standard across Thinking OFF and Thinking ON:
  1. Run Configuration (engine/version, model quant, KV quant, flags, sampling, prefix caching)
  2. Speed, Concurrency & Goodput (per-stream & agg tok/s from 1..N until OOM or <15 tok/s;
     Goodput SLO: TTFT < 2.0s AND per-stream decode > 15 tok/s; cold & prefix-cached prefill
     4K..1M; decode tok/s at each context depth; p50/p95/p99 TTFT and ITL)
  3. Reasoning / Thinking Overhead (Thinking ON vs OFF: TTFT vs Time to First Answer Token,
     avg thinking tokens, wall-clock time, paired quality delta on identical prompts)
  4. Hardware & Memory Limits (Peak GPU VRAM via IOAccelerator + RSS + swap at every
     concurrency & context-length step, exact OOM / ContextFull threshold, spill check)
  5. Accuracy & Quality (RULER multi-needle / aggregation / multi-hop QA 16K-256K;
     perplexity / KL-divergence vs baseline if logprobs available; JSON schema & tool-calling
     adherence at short vs long context ON vs OFF; real-world coding/reasoning spot check +
     4K-8K+ long-output repetition/degeneration check)

Standard library only. Writes JSON and Markdown reports.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

SANDBOX_PROFILE = (
    '(version 1)(allow default)(deny network*)(deny file-write*)'
    '(allow file-write* (subpath "{dir}"))(allow file-write-data (literal "/dev/null"))'
)


# ---------------------------------------------------------------------------
# System, hardware & GPU memory telemetry
# ---------------------------------------------------------------------------

def run_cmd(args, timeout=10):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return p.stdout.strip() if p.returncode == 0 else ""
    except Exception:
        return ""


_SEND_TEMPLATE_KWARGS = True
_CODE_SANDBOX_MODE = "auto"


def probe_gpu_mem():
    """Return GPU VRAM stats in bytes from IOAccelerator (macOS) or nvidia-smi (Linux)."""
    if sys.platform == "darwin":
        out = run_cmd(["ioreg", "-rc", "IOAccelerator"], timeout=5)
        in_use = None
        alloc = None
        util = None
        model = None
        m = re.search(r'"In use system memory"=(\d+)', out)
        if m:
            in_use = int(m.group(1))
        m = re.search(r'"Alloc system memory"=(\d+)', out)
        if m:
            alloc = int(m.group(1))
        m = re.search(r'"Device Utilization %"=(\d+)', out)
        if m:
            util = int(m.group(1))
        m = re.search(r'"model"\s*=\s*"([^"]+)"', out)
        if m:
            model = m.group(1)
        return {"in_use_bytes": in_use, "alloc_bytes": alloc, "util_pct": util, "gpu_model": model}
    if sys.platform.startswith("linux") and shutil.which("nvidia-smi"):
        out = run_cmd(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=5,
        )
        if out:
            used_tot = 0
            cap_tot = 0
            utils = []
            names = []
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                if parts[0]:
                    names.append(parts[0])
                try:
                    used_tot += int(float(parts[1]) * 1024 * 1024)
                    cap_tot += int(float(parts[2]) * 1024 * 1024)
                except ValueError:
                    pass
                try:
                    utils.append(int(float(parts[3])))
                except ValueError:
                    pass
            return {
                "in_use_bytes": used_tot or None,
                "alloc_bytes": cap_tot or None,
                "util_pct": max(utils) if utils else None,
                "gpu_model": names[0] if names else None,
            }
    return {"in_use_bytes": None, "alloc_bytes": None, "util_pct": None, "gpu_model": None}


def probe_swap_mb():
    if sys.platform == "darwin":
        out = run_cmd(["sysctl", "-n", "vm.swapusage"], timeout=5)
        m = re.search(r"used\s*=\s*([\d.]+)([MGT])", out)
        if not m:
            return None
        v = float(m.group(1))
        unit = m.group(2)
        return v * (1024.0 if unit == "G" else 1024.0 * 1024.0 if unit == "T" else 1.0)
    if sys.platform.startswith("linux"):
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
            mt = re.search(r"^SwapTotal:\s+(\d+)\s+kB", meminfo, re.M)
            mf = re.search(r"^SwapFree:\s+(\d+)\s+kB", meminfo, re.M)
            if mt and mf:
                return max(0.0, (int(mt.group(1)) - int(mf.group(1))) / 1024.0)
        except OSError:
            return None
    return None


def probe_proc_rss_bytes(pid):
    if not pid:
        return None
    out = run_cmd(["ps", "-o", "rss=", "-p", str(pid)], timeout=5)
    try:
        return int(out.strip()) * 1024
    except Exception:
        return None


def probe_hardware():
    if sys.platform == "darwin":
        chip = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem_bytes = int(run_cmd(["sysctl", "-n", "hw.memsize"]) or "0")
        macos = run_cmd(["sw_vers", "-productVersion"])
        build = run_cmd(["sw_vers", "-buildVersion"])
        disp = run_cmd(["system_profiler", "SPDisplaysDataType"], timeout=15)
        m_cores = re.search(r"Total Number of Cores:\s*(\d+)", disp)
        gpu_cores = int(m_cores.group(1)) if m_cores else None
        g = probe_gpu_mem()
        return {
            "chip": chip,
            "gpu_model": g.get("gpu_model") or chip,
            "gpu_cores": gpu_cores,
            "unified_memory_gib": round(mem_bytes / (1024 ** 3), 2) if mem_bytes else None,
            "macos_version": f"{macos} ({build})" if macos else "",
        }
    chip = platform.machine()
    mem_gib = None
    os_ver = platform.platform()
    if sys.platform.startswith("linux"):
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            mc = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
            if mc:
                chip = mc.group(1).strip()
        except OSError:
            pass
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            mm = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.M)
            if mm:
                mem_gib = round(int(mm.group(1)) / (1024.0 ** 2), 2)
        except OSError:
            pass
        try:
            osrel = Path("/etc/os-release").read_text(encoding="utf-8", errors="replace")
            mo = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', osrel, re.M)
            if mo:
                os_ver = mo.group(1).strip()
        except OSError:
            pass
    g = probe_gpu_mem()
    return {
        "chip": chip,
        "gpu_model": g.get("gpu_model") or chip,
        "gpu_cores": None,
        "unified_memory_gib": mem_gib,
        "os_version": os_ver,
    }


class MemMonitor:
    """Background sampler for peak GPU VRAM, server RSS, and swap during a step."""

    def __init__(self, pid=None, interval=0.35):
        self.pid = pid
        self.interval = interval
        self.stop_ev = threading.Event()
        self.peak_in_use = 0
        self.peak_alloc = 0
        self.peak_rss = 0
        self.swap_start = probe_swap_mb()
        self.swap_peak = self.swap_start
        self.samples = 0
        self._thread = None

    def _sample_once(self):
        g = probe_gpu_mem()
        if g["in_use_bytes"]:
            self.peak_in_use = max(self.peak_in_use, g["in_use_bytes"])
        if g["alloc_bytes"]:
            self.peak_alloc = max(self.peak_alloc, g["alloc_bytes"])
        rss = probe_proc_rss_bytes(self.pid)
        if rss:
            self.peak_rss = max(self.peak_rss, rss)
        sw = probe_swap_mb()
        if sw is not None:
            if self.swap_start is None:
                self.swap_start = sw
            self.swap_peak = sw if self.swap_peak is None else max(self.swap_peak, sw)
        self.samples += 1

    def _loop(self):
        while not self.stop_ev.is_set():
            self._sample_once()
            self.stop_ev.wait(self.interval)

    def __enter__(self):
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_ev.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._sample_once()

    def summary(self):
        gb = 1024 ** 3
        has_swap = self.swap_start is not None and self.swap_peak is not None
        return {
            "peak_gpu_in_use_gib": round(self.peak_in_use / gb, 2) if self.peak_in_use else None,
            "peak_gpu_alloc_gib": round(self.peak_alloc / gb, 2) if self.peak_alloc else None,
            "peak_rss_gib": round(self.peak_rss / gb, 2) if self.peak_rss else None,
            "swap_start_mb": round(self.swap_start, 1) if self.swap_start is not None else None,
            "swap_peak_mb": round(self.swap_peak, 1) if self.swap_peak is not None else None,
            "swap_delta_mb": round(max(0.0, self.swap_peak - self.swap_start), 1) if has_swap else None,
            "samples": self.samples,
        }


# ---------------------------------------------------------------------------
# Math / percentiles
# ---------------------------------------------------------------------------

def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return s[idx]


def normalize_v1_url(base_url):
    u = (base_url or "").strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions"):
        if u.endswith(suffix):
            u = u[:-len(suffix)]
            break
    if not u.endswith("/v1"):
        u = u + "/v1"
    return u


def stats_ms(vals_s):
    if not vals_s:
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None, "n": 0}
    ms = [v * 1000.0 for v in vals_s]
    return {
        "p50_ms": round(pct(ms, 50), 2),
        "p95_ms": round(pct(ms, 95), 2),
        "p99_ms": round(pct(ms, 99), 2),
        "mean_ms": round(sum(ms) / len(ms), 2),
        "n": len(ms),
    }


def sign_test_two_sided(a_wins, b_wins):
    n = a_wins + b_wins
    if n == 0:
        return 1.0
    k = min(a_wins, b_wins)
    if n > 500:
        log_n_fact = math.lgamma(n + 1)
        log_denom = n * math.log(2.0)
        log_terms = [
            log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
            for i in range(k + 1)
        ]
        m = max(log_terms)
        tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
        return min(1.0, 2.0 * tail)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


# ---------------------------------------------------------------------------
# Streaming OpenAI client with separate Thinking & Answer tracking
# ---------------------------------------------------------------------------

def stream_chat(
    base_url,
    model,
    messages,
    max_tokens,
    thinking=False,
    sampling=None,
    tools=None,
    tool_choice=None,
    response_format=None,
    logprobs=False,
    top_logprobs=None,
    timeout=3600,
    api_key=None,
    send_template_kwargs=None,
):
    use_tkw = _SEND_TEMPLATE_KWARGS if send_template_kwargs is None else bool(send_template_kwargs)
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if use_tkw:
        body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
    else:
        body["reasoning_effort"] = "high" if thinking else "none"
    if sampling:
        for k, v in sampling.items():
            if v is not None:
                body[k] = v
    else:
        body["temperature"] = 0
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if response_format is not None:
        body["response_format"] = response_format
    if logprobs:
        body["logprobs"] = True
        if top_logprobs is not None:
            body["top_logprobs"] = top_logprobs

    hdrs = {"Content-Type": "application/json"}
    if api_key is not None:
        key = api_key
    else:
        key = os.getenv("OPENLLMS_API_KEY") or ""
        if not key and "api.openai.com" in (base_url or "").lower():
            key = os.getenv("OPENAI_API_KEY") or ""
    if key:
        hdrs["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        normalize_v1_url(base_url) + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=hdrs,
    )

    t0 = time.perf_counter()
    first_tok_t = None
    first_ans_t = None
    last_tok_t = None
    chunk_times = []
    reasoning_parts = []
    content_parts = []
    tool_calls = {}
    lp_items = []
    finish_reason = None
    served_model = None
    usage = {}
    in_think_tag = False
    think_tag_buf = ""
    think_decided = False
    think_probe = ""

    saw_sse = False
    non_sse_lines = []
    deadline = t0 + max(float(timeout), 0.1)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            http_status = resp.status
            for raw in resp:
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"stream exceeded {timeout}s deadline")
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    if not saw_sse and line and len(non_sse_lines) < 16:
                        non_sse_lines.append(line)
                    continue
                saw_sse = True
                payload = line[5:].strip()
                if not payload:
                    continue
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                if isinstance(obj.get("model"), str) and obj["model"].strip():
                    served_model = obj["model"].strip()
                if obj.get("error") is not None:
                    return {
                        "ok": False,
                        "http_status": http_status,
                        "error": str(obj["error"])[:400],
                        "wall_s": time.perf_counter() - t0,
                    }
                if isinstance(obj.get("usage"), dict) and obj["usage"]:
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                lp = ch.get("logprobs")
                if lp and isinstance(lp, dict) and lp.get("content"):
                    lp_items.extend(lp["content"])
                delta = ch.get("delta") or {}
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_txt = delta.get("content") or ""
                tc_list = delta.get("tool_calls") or []

                has_tok = bool(r_txt or c_txt or tc_list)
                now = time.perf_counter()
                if has_tok:
                    if first_tok_t is None:
                        first_tok_t = now
                    chunk_times.append(now)
                    last_tok_t = now

                if r_txt:
                    reasoning_parts.append(r_txt)
                    think_decided = True
                if tc_list:
                    if first_ans_t is None:
                        first_ans_t = now
                    for tc in tc_list:
                        if not isinstance(tc, dict):
                            continue
                        raw_idx = tc.get("index")
                        if type(raw_idx) is int and raw_idx >= 0:
                            idx = raw_idx
                        else:
                            idx = max(tool_calls.keys(), default=-1) + 1
                        slot = tool_calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if isinstance(fn, dict):
                            if fn.get("name"):
                                slot["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]
                if c_txt:
                    # Handle inline <think>...</think> and prompt-prefilled bare </think> in BOTH ON/OFF modes.
                    if not think_decided and not reasoning_parts and not content_parts:
                        think_probe += c_txt
                        stripped = think_probe.lstrip()
                        if not stripped:
                            continue
                        if "</think>" in stripped and not stripped.startswith("<think>"):
                            pre, post = stripped.split("</think>", 1)
                            reasoning_parts.append(pre)
                            think_decided = True
                            think_probe = ""
                            if post.strip():
                                if first_ans_t is None:
                                    first_ans_t = now
                                content_parts.append(post)
                            continue
                        if stripped.startswith("<think>"):
                            in_think_tag = True
                            think_decided = True
                            c_txt = stripped
                            think_probe = ""
                        elif "<think>".startswith(stripped) or len(stripped) < 16:
                            continue
                        else:
                            think_decided = True
                            c_txt = think_probe
                            think_probe = ""
                    if in_think_tag:
                        think_tag_buf += c_txt
                        if "</think>" in think_tag_buf:
                            pre, post = think_tag_buf.split("</think>", 1)
                            pre = pre.replace("<think>", "", 1)
                            reasoning_parts.append(pre)
                            in_think_tag = False
                            think_tag_buf = ""
                            if post.strip():
                                if first_ans_t is None:
                                    first_ans_t = now
                                content_parts.append(post)
                    else:
                        if "</think>" in c_txt and not reasoning_parts:
                            pre, post = c_txt.split("</think>", 1)
                            reasoning_parts.append("".join(content_parts) + pre)
                            content_parts.clear()
                            if post.strip():
                                first_ans_t = now
                                content_parts.append(post)
                            else:
                                first_ans_t = None
                        else:
                            if first_ans_t is None and c_txt:
                                first_ans_t = now
                            content_parts.append(c_txt)
        t_end = time.perf_counter()
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        return {
            "ok": False,
            "http_status": e.code,
            "error": f"HTTP {e.code}: {err_body}",
            "wall_s": time.perf_counter() - t0,
        }
    except Exception as e:
        return {"ok": False, "http_status": None, "error": str(e)[:400], "wall_s": time.perf_counter() - t0}

    if think_probe:
        if "</think>" in think_probe:
            pre, post = think_probe.split("</think>", 1)
            reasoning_parts.append(pre.replace("<think>", "", 1))
            if post.strip():
                if first_ans_t is None and last_tok_t is not None:
                    first_ans_t = last_tok_t
                content_parts.append(post)
        else:
            if first_ans_t is None and last_tok_t is not None:
                first_ans_t = last_tok_t
            content_parts.append(think_probe)
    if in_think_tag and think_tag_buf:
        reasoning_parts.append(think_tag_buf.replace("<think>", "", 1))

    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)
    ordered_tc = [tool_calls[k] for k in sorted(tool_calls)]
    try:
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        ptd = usage.get("prompt_tokens_details")
        cached_tokens = int((ptd.get("cached_tokens") if isinstance(ptd, dict) else 0) or 0)
        ctd = usage.get("completion_tokens_details")
        rt_raw = ctd.get("reasoning_tokens") if isinstance(ctd, dict) else None
        reasoning_tokens = int(rt_raw) if (rt_raw is not None and not isinstance(rt_raw, bool)) else None
    except (TypeError, ValueError):
        prompt_tokens = completion_tokens = cached_tokens = 0
        reasoning_tokens = None

    if completion_tokens == 0:
        completion_tokens = max(len(chunk_times), 1 if (content_text or reasoning_text or ordered_tc) else 0)

    tc_chars = sum(
        len((tc.get("function") or {}).get("name") or "") + len((tc.get("function") or {}).get("arguments") or "")
        for tc in ordered_tc
    )
    ans_chars = len(content_text) + tc_chars
    # Estimate reasoning vs answer tokens when server omits completion_tokens_details or reports 0 with reasoning text.
    if reasoning_tokens is None or (reasoning_tokens == 0 and reasoning_text):
        if reasoning_text and ans_chars:
            r_share = len(reasoning_text) / max(len(reasoning_text) + ans_chars, 1)
            reasoning_tokens = int(round(completion_tokens * r_share))
        elif reasoning_text and not ans_chars:
            reasoning_tokens = completion_tokens
        else:
            reasoning_tokens = 0
    answer_tokens = max(0, completion_tokens - reasoning_tokens)

    ttft_s = (first_tok_t - t0) if first_tok_t is not None else None
    ttfat_s = (first_ans_t - t0) if first_ans_t is not None else None
    decode_s = (last_tok_t - first_tok_t) if (first_tok_t is not None and last_tok_t is not None) else 0.0
    wall_s = t_end - t0

    # Per-token ITL: when batched (>1.2 tok/chunk), emit normalized interval once without duplicating fake sub-samples.
    itls = []
    itl_batched = False
    if len(chunk_times) >= 2:
        toks_per_interval = max(completion_tokens - 1, 1) / float(len(chunk_times) - 1)
        itl_batched = toks_per_interval > 1.2
        for a, b in zip(chunk_times, chunk_times[1:]):
            dt = max(0.0, b - a)
            itls.append(dt / toks_per_interval if itl_batched else dt)

    decode_tps = (max(completion_tokens - 1, 1) / decode_s) if (decode_s > 1e-6 and completion_tokens > 1) else (
        completion_tokens / wall_s if (wall_s > 0 and completion_tokens <= 1) else None
    )
    prefill_tps = (prompt_tokens / ttft_s) if (ttft_s and ttft_s > 0 and prompt_tokens > 0) else None
    if not saw_sse and non_sse_lines:
        raw_body = "\n".join(non_sse_lines)
        try:
            err_obj = json.loads(raw_body)
        except ValueError:
            err_obj = None
        if isinstance(err_obj, dict) and err_obj.get("error") is not None:
            err_msg = f"server error: {err_obj['error']}"
        else:
            err_msg = f"non-SSE response: {raw_body}"
        return {"ok": False, "http_status": http_status, "error": err_msg[:400], "wall_s": wall_s}
    if saw_sse and not finish_reason and not (content_text or reasoning_text or ordered_tc):
        return {"ok": False, "http_status": http_status, "error": "truncated SSE stream without finish_reason or content", "wall_s": wall_s}
    if completion_tokens == 0 and not ordered_tc:
        return {"ok": False, "http_status": http_status, "error": "empty completion / context limit", "wall_s": wall_s}

    return {
        "ok": True,
        "http_status": http_status,
        "served_model": served_model,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_rate": round(cached_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": answer_tokens,
        "ttft_s": ttft_s,
        "ttfat_s": ttfat_s,
        "decode_s": decode_s,
        "wall_s": wall_s,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "itls_s": itls,
        "itl_batched": itl_batched,
        "finish_reason": finish_reason,
        "reasoning_text": reasoning_text,
        "content_text": content_text,
        "tool_calls": ordered_tc,
        "logprobs": lp_items,
    }


# ---------------------------------------------------------------------------
# Prompt builders (deterministic, varied, non-compressible haystacks)
# ---------------------------------------------------------------------------

NATO = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    "yankee", "zulu",
]

CONC_BASE_PROMPT = (
    "Write a well-structured Python module implementing an in-memory TTL LRU cache "
    "with O(1) get, put, and lazy expiration, plus a concise unit test suite using unittest."
)


def make_haystack(target_tokens, seed=1, nonce=None):
    """Build pseudo-code/log haystack of approximately `target_tokens` tokens (~2.75 chars/tok)."""
    rng = random.Random(seed)
    target_chars = int(target_tokens * 2.75)
    chunks = []
    if nonce:
        chunks.append(f"# session_nonce={nonce}\n")
    total = sum(len(c) for c in chunks)
    idx = 0
    while total < target_chars:
        words = " ".join(rng.choices(NATO, k=12))
        line = f"[rec-{idx:06d}] module_{rng.randint(10, 99)} metric={rng.randint(1000, 9999)} tags=({words})\n"
        chunks.append(line)
        total += len(line)
        idx += 1
    return chunks


# ---------------------------------------------------------------------------
# Section 1: Run Configuration
# ---------------------------------------------------------------------------

def collect_config(args):
    hw = probe_hardware()
    engine_git = {}
    if args.engine_bin:
        p = Path(args.engine_bin).resolve()
        for parent in [p.parent] + list(p.parents):
            if (parent / ".git").exists():
                engine_git = {
                    "repo": str(parent),
                    "branch": run_cmd(["git", "-C", str(parent), "rev-parse", "--abbrev-ref", "HEAD"]),
                    "commit": run_cmd(["git", "-C", str(parent), "rev-parse", "--short", "HEAD"]),
                    "dirty": bool(run_cmd(["git", "-C", str(parent), "status", "--porcelain"])),
                }
                break

    model_cfg = {}
    if args.model_dir and (Path(args.model_dir) / "config.json").exists():
        raw = json.loads((Path(args.model_dir) / "config.json").read_text())
        tc = raw.get("text_config", raw)
        q = raw.get("quantization") or tc.get("quantization") or {}
        # Summarize quantization cleanly without dumping 40,000 per-layer keys
        q_summary = {}
        if isinstance(q, dict):
            for k in ("bits", "group_size", "mode"):
                if k in q:
                    q_summary[k] = q[k]
            modes = set()
            for v in q.values():
                if isinstance(v, dict):
                    modes.add((v.get("mode", "affine"), v.get("bits"), v.get("group_size")))
            if modes:
                q_summary["per_tensor_variants"] = [
                    {"mode": m, "bits": b, "group_size": g} for (m, b, g) in sorted(modes, key=str)
                ]
        model_cfg = {
            "model_dir": args.model_dir,
            "model_type": tc.get("model_type") or raw.get("model_type"),
            "num_hidden_layers": tc.get("num_hidden_layers"),
            "hidden_size": tc.get("hidden_size"),
            "max_position_embeddings": tc.get("max_position_embeddings") or raw.get("max_position_embeddings"),
            "quantization": q_summary,
        }

    raw_cmd = run_cmd(["ps", "-o", "args=", "-p", str(args.server_pid)]) if args.server_pid else ""
    proc_cmd = re.sub(r"(--(?:api[-_]?key|token|auth[-_]?token|bearer)(?:\s+|=))(\S+)", r"\1[REDACTED]", raw_cmd, flags=re.IGNORECASE)
    proc_cmd = re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1[REDACTED]@", proc_cmd, flags=re.IGNORECASE)
    banner_lines = []
    if args.server_log and Path(args.server_log).exists():
        txt = Path(args.server_log).read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in txt[:80]:
            if any(k in ln for k in ("serving ", "prompt cache:", "wired", "DFlash", "wide", "int8", "MTP", "streams of", "kv")):
                banner_lines.append(ln)

    sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
    }
    _SECRET_ENV_SUBS = ("KEY", "TOKEN", "SECRET", "PASS", "CREDENTIAL", "AUTH")
    tf_env = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(("TF_", "GLM_", "DS_"))
        and not k.startswith("TF_VAR_")
        and not any(s in k.upper() for s in _SECRET_ENV_SUBS)
    }
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "label": args.label,
        "model": args.model,
        "url": re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1[REDACTED]@", str(args.url or "")),
        "hardware": hw,
        "engine_bin": Path(args.engine_bin).name if args.engine_bin else "",
        "engine_git": {**engine_git, "repo": Path(engine_git["repo"]).name} if engine_git.get("repo") else engine_git,
        "server_pid": args.server_pid,
        "server_cmdline": proc_cmd,
        "server_log": Path(args.server_log).name if args.server_log else "",
        "server_banner": banner_lines[:20],
        "kv_cache_quant": args.kv_quant,
        "speculative_flags": args.spec_flags,
        "prefix_cache_enabled": args.prefix_cache,
        "model_config": {**model_cfg, "model_dir": Path(model_cfg["model_dir"]).name} if model_cfg.get("model_dir") else model_cfg,
        "sampling": sampling,
        "env_overrides": tf_env,
        "send_template_kwargs": _SEND_TEMPLATE_KWARGS,
        "code_sandbox": _CODE_SANDBOX_MODE,
    }


# ---------------------------------------------------------------------------
# Section 2: Speed, Concurrency & Goodput + Context Depth Sweep
# ---------------------------------------------------------------------------

def run_concurrency_sweep(args, thinking, sampling):
    levels = [int(x) for x in args.conc.split(",") if x.strip()]
    max_toks = args.conc_tokens_on if thinking else args.conc_tokens_off
    results = []
    oom_or_limit = None
    auth_or_rate_limit = None

    for n in levels:
        nonce = f"c{n}_{'on' if thinking else 'off'}_{int(time.time())}"
        msgs_list = [
            [{"role": "user", "content": f"Variant {i} (run {nonce}). {CONC_BASE_PROMPT}"}]
            for i in range(n)
        ]

        def worker(idx):
            if args.stagger_ms > 0 and idx > 0:
                time.sleep(idx * args.stagger_ms / 1000.0)
            req_start = time.perf_counter()
            res = stream_chat(
                args.url, args.model, msgs_list[idx], max_toks,
                thinking=thinking, sampling=sampling, timeout=args.timeout,
            )
            res["_req_start"] = req_start
            res["_req_end"] = time.perf_counter()
            return res

        with MemMonitor(args.server_pid) as mm:
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n) as ex:
                rows = list(ex.map(worker, range(n)))
            fallback_wall = time.perf_counter() - t0
        mem = mm.summary()
        starts = [r["_req_start"] for r in rows if "_req_start" in r]
        ends = [r["_req_end"] for r in rows if "_req_end" in r]
        wall_s = (max(ends) - min(starts)) if starts and ends else fallback_wall

        ok = [r for r in rows if r.get("ok")]
        fail = [r for r in rows if not r.get("ok")]
        tot_toks = sum(r["completion_tokens"] for r in ok)
        agg_tps = tot_toks / wall_s if wall_s > 0 else 0.0
        batch_agg_per_stream = agg_tps / n if n > 0 else 0.0
        wall_rates = [
            r["completion_tokens"] / (r["_req_end"] - r["_req_start"])
            for r in ok
            if r.get("_req_end", 0.0) > r.get("_req_start", 0.0)
        ]
        per_stream_wall = sum(wall_rates) / n if (n > 0 and wall_rates) else 0.0
        per_stream = [r["decode_tps"] for r in ok if r.get("decode_tps") is not None]
        ttfts = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
        ttfats = [r["ttfat_s"] for r in ok if r["ttfat_s"] is not None]
        all_itls = [x for r in ok for x in r["itls_s"]]

        mean_ps = sum(per_stream) / len(per_stream) if per_stream else 0.0
        min_ps = min(per_stream) if per_stream else 0.0
        med_ps = pct(per_stream, 50) if per_stream else 0.0
        ttft_stats = stats_ms(ttfts)
        ttfat_stats = stats_ms(ttfats)
        itl_stats = stats_ms(all_itls)

        p95_ttft_s = (ttft_stats["p95_ms"] / 1000.0) if ttft_stats["p95_ms"] is not None else 999.0
        slo_pass_wall = (len(fail) == 0 and len(ok) == n and p95_ttft_s < 2.0 and per_stream_wall >= 15.0)
        slo_pass = (len(fail) == 0 and len(ok) == n and p95_ttft_s < 2.0 and mean_ps >= 15.0)
        slo_strict_pass = (len(fail) == 0 and len(ok) == n and (max(ttfts) if ttfts else 999.0) < 2.0 and min_ps >= 15.0)
        rps = len(ok) / wall_s if wall_s > 0 else 0.0

        rec = {
            "streams": n,
            "thinking": thinking,
            "max_tokens": max_toks,
            "ok": len(ok),
            "fail": len(fail),
            "errors": sorted({r.get("error", "")[:140] for r in fail})[:3],
            "wall_s": round(wall_s, 3),
            "total_tokens": tot_toks,
            "agg_tps": round(agg_tps, 2),
            "per_stream_wall_tps": round(per_stream_wall, 2),
            "batch_agg_per_stream_tps": round(batch_agg_per_stream, 2),
            "per_stream_mean_tps": round(mean_ps, 2),
            "per_stream_median_tps": round(med_ps, 2),
            "per_stream_min_tps": round(min_ps, 2),
            "requests_per_sec": round(rps, 4),
            "ttft": ttft_stats,
            "ttfat": ttfat_stats,
            "itl": itl_stats,
            "slo_pass_p95_wall": slo_pass_wall,
            "slo_pass_p95_mean": slo_pass,
            "slo_pass_max_min": slo_strict_pass,
            "memory": mem,
        }
        results.append(rec)

        print(
            f"[conc {'ON ' if thinking else 'OFF'} n={n:>3}] ok={len(ok)}/{n} agg={agg_tps:6.1f} tok/s "
            f"wall/str={per_stream_wall:5.1f} decode/str={mean_ps:5.1f} (min {min_ps:4.1f}) "
            f"TTFT p50/p95={ttft_stats['p50_ms']}/{ttft_stats['p95_ms']}ms "
            f"ITL p50/p95={itl_stats['p50_ms']}/{itl_stats['p95_ms']}ms VRAM={mem['peak_gpu_in_use_gib']}GiB "
            f"SLO={'PASS' if slo_pass_wall else 'FAIL'}",
            flush=True,
        )

        if len(fail) > 0:
            fail_statuses = {r.get("http_status") for r in fail}
            is_auth_or_rl = bool(fail_statuses) and fail_statuses.issubset({401, 403, 429})
            event_info = {
                "kind": "concurrency",
                "streams": n,
                "thinking": thinking,
                "fail": len(fail),
                "errors": rec["errors"],
                "memory": mem,
            }
            if is_auth_or_rl:
                auth_or_rate_limit = event_info
            else:
                oom_or_limit = event_info
            break
        if args.stop_on_degrade and n >= 16 and per_stream_wall < 15.0:
            break

    passing_recs = [r for r in results if r["slo_pass_p95_wall"]]
    best_goodput = None
    if passing_recs:
        top = max(passing_recs, key=lambda r: r["streams"])
        best_goodput = {
            "max_streams": top["streams"],
            "requests_per_sec": top["requests_per_sec"],
            "agg_tps": top["agg_tps"],
            "per_stream_wall_tps": top["per_stream_wall_tps"],
            "per_stream_mean_tps": top["per_stream_mean_tps"],
            "ttft_p95_ms": top["ttft"]["p95_ms"],
        }

    return {"levels": results, "goodput_slo_ttft2s_ps15": best_goodput, "oom_or_limit": oom_or_limit, "auth_or_rate_limit": auth_or_rate_limit}


def run_depth_sweep(args, thinking, sampling):
    raw_depths = args.depths_on if (thinking and args.depths_on) else args.depths
    depths = [int(x) for x in raw_depths.split(",") if x.strip()]
    results = []
    oom_threshold = None
    auth_or_rate_limit = None

    for d in depths:
        if args.max_context and d > args.max_context - 512:
            print(f"[depth {'ON ' if thinking else 'OFF'} d={d}] skipped (> max_context {args.max_context})", flush=True)
            continue

        nonce = f"depth_{d}_{'on' if thinking else 'off'}_{int(time.time())}"
        if d == 0:
            prefix = f"Session {nonce}. You are a concise software engineer."
            cold_msg = prefix + " Explain how a B-tree handles node splitting during insertion in detail."
            cached_msg = prefix + " Explain how a red-black tree maintains balance during insertion in detail."
        else:
            lines = make_haystack(max(d - 120, 256), seed=1000 + d, nonce=nonce)
            prefix = "Below is a system diagnostic log:\n" + "".join(lines)
            cold_msg = prefix + "\n\nSummarize the format of the log records above and explain how you would parse them in Python."
            cached_msg = prefix + "\n\nList three anomalies or edge cases to watch for when parsing logs like the ones above."

        # 1) Cold prefill + decode at depth d
        with MemMonitor(args.server_pid) as mm:
            r_cold = stream_chat(
                args.url, args.model, [{"role": "user", "content": cold_msg}],
                args.depth_decode_tokens, thinking=thinking, sampling=sampling, timeout=args.timeout,
            )
        mem_cold = mm.summary()

        if not r_cold.get("ok"):
            ev_info = {"depth_requested": d, "error": r_cold.get("error"), "memory": mem_cold}
            if r_cold.get("http_status") in (401, 403, 429):
                auth_or_rate_limit = ev_info
            else:
                oom_threshold = ev_info
            print(f"[depth {'ON ' if thinking else 'OFF'} d={d}] FAILED: {r_cold.get('error')}", flush=True)
            results.append({"depth_requested": d, "ok": False, "error": r_cold.get("error"), "memory": mem_cold})
            break

        # 2) Prefix-cached prefill immediately after (for d > 0)
        r_cached = None
        mem_cached = None
        if d > 0 and args.prefix_cache:
            with MemMonitor(args.server_pid) as mm2:
                r_cached = stream_chat(
                    args.url, args.model, [{"role": "user", "content": cached_msg}],
                    128, thinking=thinking, sampling=sampling, timeout=args.timeout,
                )
            mem_cached = mm2.summary()

        rec = {
            "depth_requested": d,
            "ok": True,
            "thinking": thinking,
            "cold": {
                "prompt_tokens": r_cold["prompt_tokens"],
                "cached_tokens": r_cold["cached_tokens"],
                "ttft_s": round(r_cold["ttft_s"], 4) if r_cold["ttft_s"] is not None else None,
                "ttfat_s": round(r_cold["ttfat_s"], 4) if r_cold["ttfat_s"] is not None else None,
                "prefill_tps": round(r_cold["prefill_tps"], 1) if r_cold["prefill_tps"] else None,
                "decode_tps": round(r_cold["decode_tps"], 2) if r_cold.get("decode_tps") is not None else None,
                "completion_tokens": r_cold["completion_tokens"],
                "itl": stats_ms(r_cold["itls_s"]),
                "memory": mem_cold,
            },
            "cached": None,
        }
        if r_cached and r_cached.get("ok"):
            rec["cached"] = {
                "ok": True,
                "prompt_tokens": r_cached["prompt_tokens"],
                "cached_tokens": r_cached["cached_tokens"],
                "cache_hit_rate": r_cached["cache_hit_rate"],
                "ttft_s": round(r_cached["ttft_s"], 4) if r_cached["ttft_s"] is not None else None,
                "effective_prefill_tps": round(r_cached["prefill_tps"], 1) if r_cached["prefill_tps"] else None,
                "decode_tps": round(r_cached["decode_tps"], 2) if r_cached.get("decode_tps") is not None else None,
                "speedup_vs_cold": round(r_cold["ttft_s"] / r_cached["ttft_s"], 2) if (r_cold["ttft_s"] and r_cached["ttft_s"]) else None,
                "memory": mem_cached,
            }
        elif r_cached:
            rec["cached"] = {"ok": False, "error": r_cached.get("error"), "memory": mem_cached}
            if oom_threshold is None:
                oom_threshold = {"depth_requested": d, "stage": "cached", "error": r_cached.get("error"), "memory": mem_cached}
        results.append(rec)

        c_str = ""
        if rec["cached"] and rec["cached"].get("ok"):
            c_str = f" | cached TTFT={rec['cached']['ttft_s']}s ({rec['cached']['effective_prefill_tps']} tok/s, hit={rec['cached']['cache_hit_rate']*100:.0f}%)"
        elif rec["cached"]:
            c_str = f" | cached FAILED: {rec['cached'].get('error')}"
        print(
            f"[depth {'ON ' if thinking else 'OFF'} d={d:>7}] prompt={rec['cold']['prompt_tokens']:>7} "
            f"cold_prefill={rec['cold']['prefill_tps']} tok/s (TTFT={rec['cold']['ttft_s']}s) "
            f"decode={rec['cold']['decode_tps']} tok/s VRAM={mem_cold['peak_gpu_in_use_gib']}GiB{c_str}",
            flush=True,
        )

    return {"depths": results, "oom_or_limit": oom_threshold, "auth_or_rate_limit": auth_or_rate_limit}


# ---------------------------------------------------------------------------
# Section 3: Reasoning / Thinking Overhead (Thinking ON vs OFF)
# ---------------------------------------------------------------------------

def load_mmlu_subset(n):
    p4k = DATA / "mmlu-pro-shuffled-4000.json"
    if not p4k.exists():
        return []
    rows = json.loads(p4k.read_text(encoding="utf-8"))[:n]
    return rows


def mmlu_prompt(r):
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(r["options"]))
    return (
        f"The following is a multiple-choice question about {r['category']}. Think step by step, "
        f"then finish with a line of the form \"Answer: X\", where X is the letter of the correct option.\n\n"
        f"Question: {r['question']}\n\nOptions:\n{opts}"
    )


def mmlu_grade(r, text):
    m = re.findall(
        r"(?:\*\*Answer:\*\*|\*\*Answer\*\*:|Answer:)\s*(?:\*\*)?[(\[]*([A-J])(?:\*\*)?(?:[)\].:,]|\s+-|\s*[–—]|\s+\(|\s*$)",
        text,
        re.M,
    )
    if m:
        got = m[-1]
    else:
        mb = re.findall(r"\\boxed\{\s*(?:\\text\{)?([A-J])\}?\s*\}", text)
        got = mb[-1] if mb else None
    return got == r["answer"], got, r["answer"]


def run_thinking_overhead(args, modes, sampling):
    if not _SEND_TEMPLATE_KWARGS and (True in modes and False in modes):
        print(
            "[think-overhead] INFO: --no-template-kwargs is set; toggling reasoning_effort=('high' vs 'none') instead.",
            file=sys.stderr,
        )
    solo_prompts = [
        "A store sells apples for $1.20 each or 5 for $5.00. What is the minimum cost to buy 23 apples? End with 'Answer: $<amount>'.",
        "Write a Python function `longest_increasing_subseq(nums)` that returns the length of the strictly longest increasing subsequence in O(n log n) time.",
        "Three switches outside a closed room control three incandescent bulbs inside. You may enter the room only once. How do you determine which switch controls which bulb?",
        "Prove whether 2^100 - 1 is divisible by 31. Show the modular arithmetic step by step.",
        "Explain the difference between a memory barrier, a mutex, and an atomic acquire-release load/store in concurrent systems.",
    ]

    solo = {}
    for mode_on in modes:
        key = "on" if mode_on else "off"
        rows = []
        max_toks = 4096 if mode_on else 1024
        for idx, pr in enumerate(solo_prompts):
            r = stream_chat(args.url, args.model, [{"role": "user", "content": pr}], max_toks, thinking=mode_on, sampling=sampling, timeout=args.timeout)
            rows.append({
                "idx": idx,
                "ok": r.get("ok"),
                "ttft_s": round(r["ttft_s"], 4) if r.get("ttft_s") is not None else None,
                "ttfat_s": round(r["ttfat_s"], 4) if r.get("ttfat_s") is not None else None,
                "wall_s": round(r["wall_s"], 3) if r.get("wall_s") is not None else None,
                "reasoning_tokens": r.get("reasoning_tokens", 0),
                "answer_tokens": r.get("answer_tokens", 0),
                "completion_tokens": r.get("completion_tokens", 0),
                "finish_reason": r.get("finish_reason"),
            })
        ok = [x for x in rows if x["ok"]]
        ttft_ok = [x["ttft_s"] for x in ok if x["ttft_s"] is not None]
        ttfat_ok = [x["ttfat_s"] for x in ok if x["ttfat_s"] is not None]
        solo[key] = {
            "error_count": len(rows) - len(ok),
            "mean_ttft_s": round(sum(ttft_ok) / len(ttft_ok), 4) if ttft_ok else None,
            "mean_ttfat_s": round(sum(ttfat_ok) / len(ttfat_ok), 4) if ttfat_ok else None,
            "mean_thinking_tokens": round(sum(x["reasoning_tokens"] for x in ok) / len(ok), 1) if ok else None,
            "mean_answer_tokens": round(sum(x["answer_tokens"] for x in ok) / len(ok), 1) if ok else None,
            "mean_wall_s": round(sum(x["wall_s"] for x in ok) / len(ok), 3) if ok else None,
            "items": rows,
        }
        print(
            f"[think-solo {'ON ' if mode_on else 'OFF'}] TTFT={solo[key]['mean_ttft_s']}s "
            f"TTFAT={solo[key]['mean_ttfat_s']}s think_tok={solo[key]['mean_thinking_tokens']} "
            f"ans_tok={solo[key]['mean_answer_tokens']} wall={solo[key]['mean_wall_s']}s",
            flush=True,
        )

    # Paired MMLU-Pro quality delta (Thinking ON vs OFF on exact same subset)
    mmlu_status = "disabled"
    items = []
    if args.quality_n > 0:
        items = load_mmlu_subset(args.quality_n)
        if not items:
            mmlu_status = "missing_dataset"
            print(f"[think-mmlu] WARNING: dataset missing at {DATA / 'mmlu-pro-shuffled-4000.json'}; skipping", flush=True)
        else:
            mmlu_status = "ok"
    mmlu_res = {}
    if items:
        for mode_on in modes:
            key = "on" if mode_on else "off"
            max_toks = 4096 if mode_on else 2048
            conc = min(args.quality_conc, len(items))

            def ask(item):
                r = stream_chat(
                    args.url, args.model, [{"role": "user", "content": mmlu_prompt(item)}],
                    max_toks, thinking=mode_on, sampling=sampling, timeout=args.timeout,
                )
                txt = (r.get("content_text") or "")
                ok, got, gold = mmlu_grade(item, txt) if r.get("ok") else (False, None, item["answer"])
                return {
                    "id": item["question_id"],
                    "ok_req": r.get("ok", False),
                    "correct": ok,
                    "got": got,
                    "gold": gold,
                    "finish": r.get("finish_reason"),
                    "ttft_s": r.get("ttft_s"),
                    "ttfat_s": r.get("ttfat_s"),
                    "wall_s": r.get("wall_s"),
                    "reasoning_tokens": r.get("reasoning_tokens", 0),
                    "answer_tokens": r.get("answer_tokens", 0),
                    "completion_tokens": r.get("completion_tokens", 0),
                }

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as ex:
                out = list(ex.map(ask, items))
            wall = time.perf_counter() - t0
            ok_out = [x for x in out if x["ok_req"]]
            error_count = len(out) - len(ok_out)
            correct = sum(1 for x in ok_out if x["correct"])
            cut = sum(1 for x in ok_out if x["finish"] == "length")
            mean_think = (sum(x["reasoning_tokens"] for x in ok_out) / len(ok_out)) if ok_out else None
            mean_ans = (sum(x["answer_tokens"] for x in ok_out) / len(ok_out)) if ok_out else None
            mean_wall = (sum(x["wall_s"] or 0.0 for x in ok_out) / len(ok_out)) if ok_out else None
            ttfats = [x["ttfat_s"] for x in ok_out if x["ttfat_s"] is not None]
            ttfts = [x["ttft_s"] for x in ok_out if x["ttft_s"] is not None]
            acc_pct = round(100.0 * correct / len(ok_out), 2) if ok_out else None
            mmlu_res[key] = {
                "n": len(ok_out),
                "attempted": len(out),
                "correct": correct,
                "error_count": error_count,
                "accuracy_pct": acc_pct,
                "cut_at_cap": cut,
                "wall_total_s": round(wall, 2),
                "mean_wall_per_q_s": round(mean_wall, 3) if mean_wall is not None else None,
                "mean_ttft_s": round(sum(ttfts) / len(ttfts), 4) if ttfts else None,
                "mean_ttfat_s": round(sum(ttfats) / len(ttfats), 4) if ttfats else None,
                "mean_thinking_tokens": round(mean_think, 1) if mean_think is not None else None,
                "mean_answer_tokens": round(mean_ans, 1) if mean_ans is not None else None,
                "per_id": {str(x["id"]): x["correct"] for x in ok_out},
            }
            acc_s = f"{acc_pct:.2f}%" if acc_pct is not None else "n/a"
            think_s = f"{mean_think:.0f}" if mean_think is not None else "n/a"
            ans_s = f"{mean_ans:.0f}" if mean_ans is not None else "n/a"
            print(
                f"[think-mmlu {'ON ' if mode_on else 'OFF'} n={len(ok_out)}/{len(out)}] acc={acc_s} "
                f"({correct}/{len(ok_out)}, err={error_count}, cut={cut}) think_tok={think_s} ans_tok={ans_s} "
                f"wall={wall:.1f}s",
                flush=True,
            )

        if "off" in mmlu_res and "on" in mmlu_res:
            off_m = mmlu_res["off"]["per_id"]
            on_m = mmlu_res["on"]["per_id"]
            common = sorted(set(off_m) & set(on_m))
            on_only = sum(1 for k in common if on_m[k] and not off_m[k])
            off_only = sum(1 for k in common if off_m[k] and not on_m[k])
            n_c = len(common)
            diff = (on_only - off_only) / n_c if n_c else 0.0
            var = ((on_only + off_only) / n_c - diff * diff) / n_c if n_c else 0.0
            se = math.sqrt(max(0.0, var))
            mmlu_res["paired_on_minus_off"] = {
                "n": n_c,
                "on_only": on_only,
                "off_only": off_only,
                "delta_pct": round(100.0 * diff, 2),
                "se_pct": round(100.0 * se, 2),
                "sign_test_p": round(sign_test_two_sided(on_only, off_only), 5),
            }

    return {"solo_prompts": solo, "mmlu_pro_status": mmlu_status, "mmlu_pro_subset": mmlu_res}


# ---------------------------------------------------------------------------
# Section 5: Accuracy & Quality (RULER, PPL/KL, JSON/Tools, Spot + 4K-8K)
# ---------------------------------------------------------------------------

def grade_ruler_multi_needle(txt_mn, needles):
    """Verify each needle key maps to its own passkey (rejects swapped key-value mappings)."""
    parsed = extract_json(txt_mn or "")
    if isinstance(parsed, dict):
        if not any(k in parsed for k, _ in needles) and len(parsed) == 1:
            inner = next(iter(parsed.values()))
            if isinstance(inner, dict):
                parsed = inner
        hits = sum(
            1 for k, v in needles
            if str(parsed.get(k, "")).strip() == str(v)
        )
        return hits, True
    hits = sum(
        1 for k, v in needles
        if re.search(rf"\b{re.escape(k)}\b[^,}}\n]{{0,24}}\b{re.escape(str(v))}\b", txt_mn or "")
    )
    return hits, False


def run_ruler(args, sampling):
    depths = [int(x) for x in args.ruler_depths.split(",") if x.strip()]
    results = []

    for d in depths:
        if args.max_context and d > args.max_context - 1024:
            continue
        nonce = f"ruler_{d}_{int(time.time())}"
        base_lines = make_haystack(max(d - 300, 512), seed=5000 + d, nonce=nonce)
        L = len(base_lines)

        # 5a: Multi-needle retrieval (4 keys at 15%, 40%, 65%, 85%)
        needles = [
            ("ORBIT_ALPHA", f"{1000000 + (d * 13 + 101) % 8999999}"),
            ("ORBIT_BRAVO", f"{1000000 + (d * 29 + 211) % 8999999}"),
            ("ORBIT_CHARLIE", f"{1000000 + (d * 47 + 307) % 8999999}"),
            ("ORBIT_DELTA", f"{1000000 + (d * 71 + 409) % 8999999}"),
        ]
        lines_mn = list(base_lines)
        for (k, v), frac in zip(needles, (0.15, 0.40, 0.65, 0.85)):
            pos = min(L - 1, max(1, int(L * frac)))
            lines_mn.insert(pos, f"[SECRET_RECORD] The passkey for {k} is {v}.\n")
        pr_mn = (
            "Read the log carefully and extract all four passkeys.\n\n"
            + "".join(lines_mn)
            + "\nReturn ONLY a JSON object mapping each key (ORBIT_ALPHA, ORBIT_BRAVO, ORBIT_CHARLIE, ORBIT_DELTA) to its 7-digit string value."
        )
        r_mn = stream_chat(args.url, args.model, [{"role": "user", "content": pr_mn}], 256, thinking=False, sampling=sampling, timeout=args.timeout)
        txt_mn = r_mn.get("content_text", "") if r_mn.get("ok") else ""
        hits_mn, parsed_json_mn = grade_ruler_multi_needle(txt_mn, needles) if r_mn.get("ok") else (0, False)
        mn_score = hits_mn / len(needles)

        # 5b: Aggregation (count exact occurrences of 3 unique markers)
        tags = [("ZIRCON_MARKER", 7), ("COBALT_MARKER", 11), ("QUARTZ_MARKER", 5)]
        rng = random.Random(6000 + d)
        lines_ag = list(base_lines)
        inserts = []
        for tag, cnt in tags:
            for j in range(cnt):
                inserts.append((rng.randint(1, L - 1), f"[AUDIT_EVENT] token={tag} seq={j}\n"))
        for pos, ln in sorted(inserts, reverse=True):
            lines_ag.insert(pos, ln)
        pr_ag = (
            "Count the exact number of occurrences of each audit token in the log below: "
            "ZIRCON_MARKER, COBALT_MARKER, and QUARTZ_MARKER.\n\n"
            + "".join(lines_ag)
            + "\nReply ONLY with a JSON object like {\"ZIRCON_MARKER\": N, \"COBALT_MARKER\": N, \"QUARTZ_MARKER\": N}."
        )
        r_ag = stream_chat(args.url, args.model, [{"role": "user", "content": pr_ag}], 256, thinking=False, sampling=sampling, timeout=args.timeout)
        txt_ag = r_ag.get("content_text", "") if r_ag.get("ok") else ""
        ag_exact = 0
        ag_near = 0
        parsed_raw = extract_json(txt_ag) if r_ag.get("ok") else None
        parsed = parsed_raw if isinstance(parsed_raw, dict) else {}
        for tag, cnt in tags:
            got = parsed.get(tag)
            val = None
            if type(got) is int:
                val = got
            elif isinstance(got, float) and math.isfinite(got) and got.is_integer():
                val = int(got)
            elif isinstance(got, str) and re.fullmatch(r"\d+", got.strip(), re.ASCII):
                val = int(got.strip())
            if val is not None:
                if val == cnt:
                    ag_exact += 1
                    ag_near += 1
                elif abs(val - cnt) <= 1:
                    ag_near += 1
        ag_score = ag_exact / len(tags)

        # 5c: Multi-hop QA / Variable tracking (4 chained facts across haystack + 2 distractor chains)
        city = f"Valdris-{d // 1024}"
        hops = [
            "MEMO_1: Project Helios is led by Engineer Mara Vance.",
            "MEMO_D1: Project Orion is led by Engineer Tomas Lind; archives go to Vault B-12 in Solstice-X.",
            "MEMO_2: Engineer Mara Vance transfers all archives to Vault K-94.",
            "MEMO_D2: Project Borealis is led by Engineer Priya Nair; archives go to Vault R-07 in Kestrel-Y.",
            "MEMO_3: Vault K-94 is physically located inside Observatory North.",
            f"MEMO_4: Observatory North sits in the city of {city}.",
        ]
        lines_qa = list(base_lines)
        for hop, frac in zip(hops, (0.15, 0.28, 0.42, 0.58, 0.72, 0.90)):
            pos = min(L - 1, max(1, int(L * frac)))
            lines_qa.insert(pos, f"[INTERNAL] {hop}\n")
        pr_qa = (
            "Read the log and answer the question using the memos embedded in it.\n\n"
            + "".join(lines_qa)
            + "\nQuestion: In which city are Project Helios's archives physically located? Reply with the exact city name."
        )
        r_qa = stream_chat(args.url, args.model, [{"role": "user", "content": pr_qa}], 128, thinking=False, sampling=sampling, timeout=args.timeout)
        txt_qa = r_qa.get("content_text", "") if r_qa.get("ok") else ""
        qa_match = bool(re.search(rf"\b{re.escape(city)}\b", txt_qa, re.I))
        qa_negated = bool(re.search(rf"\b(?:not|never|isn't|aren't|neither|no\s+longer)\b[^.\n]{{0,20}}\b{re.escape(city)}\b", txt_qa, re.I))
        qa_ok = bool(r_qa.get("ok")) and qa_match and not qa_negated

        all_ok = bool(r_mn.get("ok")) and bool(r_ag.get("ok")) and bool(r_qa.get("ok"))
        overall = round((mn_score + ag_score + (1.0 if qa_ok else 0.0)) / 3.0 * 100.0, 1) if all_ok else None
        rec = {
            "depth": d,
            "prompt_tokens_mn": r_mn.get("prompt_tokens"),
            "multi_needle": {
                "ok": bool(r_mn.get("ok")),
                "error": r_mn.get("error"),
                "hits": hits_mn if r_mn.get("ok") else None,
                "of": len(needles),
                "pct": round(mn_score * 100.0, 1) if r_mn.get("ok") else None,
            },
            "aggregation": {
                "ok": bool(r_ag.get("ok")),
                "error": r_ag.get("error"),
                "exact": ag_exact if r_ag.get("ok") else None,
                "within_1": ag_near if r_ag.get("ok") else None,
                "of": len(tags),
                "pct": round(ag_score * 100.0, 1) if r_ag.get("ok") else None,
                "parsed": parsed,
            },
            "multihop_qa": {
                "ok": bool(r_qa.get("ok")),
                "error": r_qa.get("error"),
                "pass": qa_ok if r_qa.get("ok") else None,
                "expected": city,
                "got": txt_qa.strip()[:120],
            },
            "overall_pct": overall,
        }
        results.append(rec)
        mn_s = f"{mn_score*100:.0f}%" if r_mn.get("ok") else "ERR"
        ov_s = f"{overall:.1f}%" if overall is not None else "ERR"
        print(
            f"[RULER d={d:>7}] MN={hits_mn}/4 ({mn_s}) AGG={ag_exact}/3 (near {ag_near}/3) "
            f"QA={'PASS' if qa_ok else ('ERR' if not r_qa.get('ok') else 'FAIL')} overall={ov_s}",
            flush=True,
        )
    return results


def _logsumexp(vals):
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def compute_top_k_kl(b_top, c_top):
    """Exact renormalized KL divergence D_KL(P || Q) over union support of top-k logprobs.

    Uses log-sum-exp stabilization in log-space so arbitrarily negative logprobs never underflow
    to 0.0. Returns None for empty inputs or any non-finite logprob value.
    """
    if not b_top or not c_top:
        return None
    b_vals = list(b_top.values())
    c_vals = list(c_top.values())
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in b_vals + c_vals):
        return None
    log_z_b = _logsumexp(b_vals)
    floor_lp = min(c_vals) - 2.0
    c_ext = dict(c_top)
    for tok in b_top:
        if tok not in c_ext:
            c_ext[tok] = floor_lp
    log_z_q = _logsumexp(list(c_ext.values()))
    kl = 0.0
    for tok, blp in b_top.items():
        log_p = blp - log_z_b
        log_q = c_ext[tok] - log_z_q
        p = math.exp(log_p)
        if p > 0.0:
            kl += p * (log_p - log_q)
    if not math.isfinite(kl):
        return None
    return max(0.0, kl)


def _extract_top_logprobs(pos):
    out = {}
    for t in (pos.get("top_logprobs") or []):
        if not isinstance(t, dict) or "token" not in t:
            continue
        lp = t.get("logprob")
        if lp is None or isinstance(lp, bool):
            continue
        try:
            f = float(lp)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out[t["token"]] = f
    return out


def compare_logprob_sequences(base_rows, cand_rows):
    """Compare logprobs only over token-aligned prefix positions (stops at first token divergence)."""
    kls = []
    agree = 0
    aligned_positions = 0
    diverged_passages = 0
    first_token_agree = 0
    n_passages = 0
    prefix_lengths = []
    if all("idx" in r for r in base_rows) and all("idx" in r for r in cand_rows):
        b_map = {r["idx"]: r for r in base_rows}
        c_map = {r["idx"]: r for r in cand_rows}
        pairs = [(b_map[k], c_map[k]) for k in sorted(set(b_map) & set(c_map))]
    else:
        pairs = list(zip(base_rows, cand_rows))
    for b_row, c_row in pairs:
        b_lps = b_row.get("logprobs") or []
        c_lps = c_row.get("logprobs") or []
        if not b_lps or not c_lps:
            continue
        n_passages += 1
        matched = 0
        for idx, (bp, cp) in enumerate(zip(b_lps, c_lps)):
            # At this index, all preceding tokens matched, so P(.|x_<i) and Q(.|x_<i) share identical prefix.
            aligned_positions += 1
            b_top = _extract_top_logprobs(bp)
            c_top = _extract_top_logprobs(cp)
            kl = compute_top_k_kl(b_top, c_top)
            if kl is not None:
                kls.append(kl)
            bt, ct = bp.get("token"), cp.get("token")
            if bt is not None and bt == ct:
                agree += 1
                matched += 1
                if idx == 0:
                    first_token_agree += 1
            else:
                # Prefixes diverge from the next position onward; do not compare mismatched contexts.
                diverged_passages += 1
                break
        prefix_lengths.append(matched)
    return {
        "aligned_positions": aligned_positions,
        "diverged_passages": diverged_passages,
        "mean_matched_prefix_tokens": round(sum(prefix_lengths) / len(prefix_lengths), 2) if prefix_lengths else None,
        "first_token_agree_rate": round(first_token_agree / n_passages, 4) if n_passages > 0 else None,
        "top1_agree_vs_baseline": round(agree / aligned_positions, 4) if aligned_positions > 0 else None,
        "kl_vs_baseline": round(sum(kls) / len(kls), 5) if kls else None,
    }


def run_ppl_kl(args, sampling):
    """Evaluate self-generation NLL & prefix-aligned top-k KL divergence via logprobs (if supported)."""
    if args.save_logprobs and args.baseline_logprobs:
        if Path(args.save_logprobs).resolve() == Path(args.baseline_logprobs).resolve():
            raise ValueError("--save-logprobs and --baseline-logprobs must be distinct paths")
    ppl_sampling = dict(sampling or {})
    ppl_sampling["temperature"] = 0.0
    passages = [
        "Continue this technical explanation accurately: In modern GPU architectures, warp-level matrix multiply-accumulate instructions",
        "Complete this Python implementation cleanly:\n```python\ndef dijkstra(graph, start):\n",
        "Derive the closed-form solution for the recurrence T(n) = 2T(n/2) + n log n using the Master Theorem.",
    ]
    rows = []
    supported = False
    nlls = []
    for idx, pr in enumerate(passages):
        r = stream_chat(
            args.url, args.model, [{"role": "user", "content": pr}], 128,
            thinking=False, sampling=ppl_sampling, logprobs=True, top_logprobs=5, timeout=args.timeout,
        )
        lps = r.get("logprobs") or []
        if lps:
            supported = True
            for item in lps:
                lp_v = item.get("logprob")
                if isinstance(lp_v, (int, float)) and not isinstance(lp_v, bool) and math.isfinite(lp_v):
                    nlls.append(-float(lp_v))
        rows.append({
            "idx": idx,
            "ok": r.get("ok"),
            "error": r.get("error"),
            "n_logprobs": len(lps),
            "logprobs": lps[:128],
            "text_sha": hashlib.sha256((r.get("content_text") or "").encode()).hexdigest()[:12],
        })

    out = {
        "supported": supported,
        "n_tokens": len(nlls),
        "self_mean_nll": None,
        "self_perplexity": None,
        "mean_nll": None,
        "perplexity": None,
        "kl_vs_baseline": None,
        "top1_agree_vs_baseline": None,
        "aligned_positions": 0,
        "diverged_passages": 0,
        "note": "self-generation NLL (not corpus perplexity); KL computed over token-aligned prefix positions only",
    }
    if supported and nlls:
        mean_nll = sum(nlls) / len(nlls)
        out["self_mean_nll"] = round(mean_nll, 5)
        out["self_perplexity"] = round(math.exp(min(mean_nll, 20.0)), 4)
        out["mean_nll"] = out["self_mean_nll"]
        out["perplexity"] = out["self_perplexity"]

    if args.save_logprobs:
        Path(args.save_logprobs).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_logprobs).write_text(json.dumps({"model": args.model, "label": args.label, "rows": rows}, allow_nan=False), encoding="utf-8")

    if supported and args.baseline_logprobs and Path(args.baseline_logprobs).exists():
        base = json.loads(Path(args.baseline_logprobs).read_text(encoding="utf-8"))
        cmp = compare_logprob_sequences(base.get("rows", []), rows)
        out.update(cmp)

    print(
        f"[ppl/kl] supported={supported} n={out['n_tokens']} self_ppl={out['self_perplexity']} "
        f"kl={out['kl_vs_baseline']} aligned={out['aligned_positions']} top1_agree={out['top1_agree_vs_baseline']}",
        flush=True,
    )
    return out


def validate_schema_1(obj):
    if not isinstance(obj, dict):
        return False
    req = {"service", "version", "replicas", "healthy", "endpoints"}
    if set(obj.keys()) != req:
        return False
    if not isinstance(obj["service"], str) or not obj["service"].strip():
        return False
    if not isinstance(obj["version"], str) or not obj["version"].strip():
        return False
    if (not isinstance(obj["replicas"], int) or isinstance(obj["replicas"], bool)
            or obj["replicas"] < 0 or not isinstance(obj["healthy"], bool)):
        return False
    if not isinstance(obj["endpoints"], list) or len(obj["endpoints"]) < 2:
        return False
    return all(
        isinstance(e, dict)
        and set(e.keys()) == {"path", "method"}
        and isinstance(e.get("path"), str)
        and bool(e["path"].strip())
        and e.get("method") in ("GET", "POST", "PUT", "DELETE")
        for e in obj["endpoints"]
    )


def validate_schema_2(obj):
    if not isinstance(obj, dict) or set(obj.keys()) != {"priority", "tags", "owner"}:
        return False
    if obj.get("priority") not in ("low", "medium", "high", "critical"):
        return False
    if not isinstance(obj.get("tags"), list) or not all(isinstance(t, str) and bool(t.strip()) for t in obj["tags"]):
        return False
    owner = obj.get("owner")
    return (
        isinstance(owner, dict)
        and set(owner.keys()) == {"name", "team"}
        and isinstance(owner.get("name"), str)
        and bool(owner["name"].strip())
        and isinstance(owner.get("team"), str)
        and bool(owner["team"].strip())
    )


def validate_schema_3(obj):
    if not isinstance(obj, dict) or set(obj.keys()) != {"currency", "items"}:
        return False
    if not isinstance(obj.get("items"), list) or len(obj["items"]) != 3:
        return False
    for it in obj["items"]:
        if not isinstance(it, dict) or set(it.keys()) != {"sku", "qty", "unit_price"}:
            return False
        if not isinstance(it.get("sku"), str) or not it["sku"].strip():
            return False
        if (
            not isinstance(it.get("qty"), int)
            or isinstance(it.get("qty"), bool)
            or it["qty"] < 0
            or not isinstance(it.get("unit_price"), (int, float))
            or isinstance(it.get("unit_price"), bool)
            or not math.isfinite(it["unit_price"])
            or it["unit_price"] < 0
        ):
            return False
    return isinstance(obj.get("currency"), str) and bool(re.fullmatch(r"[A-Z]{3}", obj["currency"], re.ASCII))


def _reject_non_finite_const(val):
    raise ValueError(f"Non-finite JSON constant: {val}")


def extract_json(text):
    text = (text or "").strip()
    m = re.search(r"```(?:json)?[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text, parse_constant=_reject_non_finite_const)
    except Exception:
        decoder = json.JSONDecoder(parse_constant=_reject_non_finite_const)
        pos = text.find("{")
        while pos != -1:
            try:
                obj, _ = decoder.raw_decode(text[pos:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
            pos = text.find("{", pos + 1)
    return None


def run_structured_and_tools(args, modes, sampling):
    schema_tasks = [
        (
            "service_manifest",
            'Return ONLY valid JSON (no markdown, no prose) matching: {"service": string, "version": string, "replicas": integer, "healthy": boolean, "endpoints": [{"path": string, "method": "GET"|"POST"|"PUT"|"DELETE"}, ... (at least 2 items)]}. Populate it for a billing API v2.4 with 3 healthy replicas.',
            validate_schema_1,
        ),
        (
            "incident_ticket",
            'Return ONLY valid JSON (no markdown, no prose) matching: {"priority": "low"|"medium"|"high"|"critical", "tags": [string, ...], "owner": {"name": string, "team": string}}. Populate it for a critical database failover incident owned by Elena Park on Core Storage.',
            validate_schema_2,
        ),
        (
            "invoice_lines",
            'Return ONLY valid JSON (no markdown, no prose) matching: {"currency": 3-letter ISO string, "items": [exactly 3 objects each with {"sku": string, "qty": integer, "unit_price": number}]}. Populate it in USD for 3 hardware parts.',
            validate_schema_3,
        ),
    ]

    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "units"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_metrics",
                "description": "Query a service latency metric over a window in minutes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "window_minutes": {"type": "integer"},
                    },
                    "required": ["service", "window_minutes"],
                },
            },
        },
    ]

    tool_tasks = [
        ("weather_tokyo", "What is the current weather in Tokyo in celsius? Call the appropriate tool.", "get_weather", lambda a: isinstance(a.get("city"), str) and "tokyo" in a["city"].lower() and a.get("units") == "celsius"),
        ("metrics_auth", "Check the latency metrics for the 'auth-gateway' service over the last 30 minutes using the tool.", "query_metrics", lambda a: isinstance(a.get("service"), str) and "auth" in a["service"].lower() and isinstance(a.get("window_minutes"), int) and not isinstance(a.get("window_minutes"), bool) and a["window_minutes"] == 30),
    ]

    # Probe native response_format grammar support once
    rf_probe = stream_chat(
        args.url, args.model, [{"role": "user", "content": 'Output {"ok": true}'}], 64,
        thinking=False, sampling=sampling,
        response_format={"type": "json_schema", "json_schema": {"name": "ping", "strict": True, "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}}},
        timeout=args.timeout,
    )
    rf_obj = extract_json(rf_probe.get("content_text", "")) if rf_probe.get("ok") else None
    native_grammar = bool(rf_probe.get("ok")) and rf_obj == {"ok": True}

    long_hay = "".join(make_haystack(15500, seed=777, nonce="struct_long"))
    results = {"native_json_schema_grammar": native_grammar, "native_grammar_note": None if native_grammar else rf_probe.get("error"), "matrix": {}}

    for mode_on in modes:
        for ctx_kind in ("short", "long"):
            if ctx_kind == "long" and args.max_context and args.max_context < 20000:
                continue
            key = f"{'on' if mode_on else 'off'}_{ctx_kind}"
            prefix = (f"Background logs (ignore unless relevant):\n{long_hay}\n\nNow follow this instruction strictly:\n") if ctx_kind == "long" else ""
            max_toks = 3072 if mode_on else 384

            j_pass = 0
            for name, pr, validator in schema_tasks:
                r = stream_chat(args.url, args.model, [{"role": "user", "content": prefix + pr}], max_toks, thinking=mode_on, sampling=sampling, timeout=args.timeout)
                obj = extract_json(r.get("content_text", "")) if r.get("ok") else None
                if obj is not None and validator(obj):
                    j_pass += 1

            t_pass = 0
            leak_re = re.compile(r"(?:<\s*[｜|]\s*DSML\s*[｜|]|<function_calls>|<tool_call>|</tool_call>|<invoke\s+name=|<\|im_end\|>)", re.I)
            for name, pr, exp_fn, arg_ok in tool_tasks:
                r = stream_chat(
                    args.url, args.model, [{"role": "user", "content": prefix + pr}], max_toks,
                    thinking=mode_on, sampling=sampling, tools=tools_spec, tool_choice="auto", timeout=args.timeout,
                )
                matched = False
                if r.get("ok"):
                    tcs = r.get("tool_calls") or []
                    leaked = bool(leak_re.search(r.get("content_text") or "") or leak_re.search(r.get("reasoning_text") or ""))
                    if (not leaked and r.get("finish_reason") == "tool_calls" and len(tcs) == 1):
                        tc = tcs[0]
                        fn = tc.get("function") or {}
                        tc_id = tc.get("id")
                        if isinstance(tc_id, str) and tc_id.strip() and fn.get("name") == exp_fn:
                            try:
                                a = json.loads(fn.get("arguments") or "")
                                if isinstance(a, dict) and arg_ok(a):
                                    matched = True
                            except Exception:
                                pass
                if matched:
                    t_pass += 1

            results["matrix"][key] = {
                "thinking": mode_on,
                "context": ctx_kind,
                "json_schema_pass": j_pass,
                "json_schema_total": len(schema_tasks),
                "json_schema_pct": round(100.0 * j_pass / len(schema_tasks), 1),
                "tool_call_pass": t_pass,
                "tool_call_total": len(tool_tasks),
                "tool_call_pct": round(100.0 * t_pass / len(tool_tasks), 1),
            }
            print(
                f"[struct/tool {key:>9}] JSON={j_pass}/{len(schema_tasks)} ({results['matrix'][key]['json_schema_pct']}%) "
                f"Tools={t_pass}/{len(tool_tasks)} ({results['matrix'][key]['tool_call_pct']}%)",
                flush=True,
            )
    return results


def _parse_fenced_blocks(text):
    blocks = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^[ \t]*(`{3,})([^`]*)$", lines[i])
        if not m:
            i += 1
            continue
        fence_len = len(m.group(1))
        lang = m.group(2).strip()
        body = []
        i += 1
        closed = False
        while i < len(lines):
            if re.match(rf"^[ \t]*`{{{fence_len},}}[ \t]*$", lines[i]):
                closed = True
                i += 1
                break
            body.append(lines[i])
            i += 1
        if closed:
            blocks.append((lang, "\n".join(body)))
    return blocks


def eval_python_sandbox(code_text, test_snippet, sandbox_mode="auto"):
    blocks = _parse_fenced_blocks(code_text)
    py_blocks = [
        blk for lang, blk in blocks
        if lang and re.fullmatch(r"(?:python[\d.]*|py)", lang.split()[0], re.I)
    ]
    untagged_blocks = [blk for lang, blk in blocks if not lang]
    cand_blocks = py_blocks or untagged_blocks
    code = cand_blocks[-1] if cand_blocks else code_text
    safe_env = {
        k: v for k, v in os.environ.items()
        if k in ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT", "LANG", "LC_ALL")
    }
    docker_env = dict(safe_env)
    for dk in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "XDG_RUNTIME_DIR"):
        if dk in os.environ:
            docker_env[dk] = os.environ[dk]
    d = os.path.realpath(tempfile.mkdtemp(prefix="stdbench-"))
    cname = None
    sentinel_tok = uuid.uuid4().hex
    sentinel_line = f"__OPENLLMS_PASS_{sentinel_tok}__"
    harness_src = (
        "import importlib.util, os, sys\n"
        "here = os.path.dirname(os.path.abspath(__file__))\n"
        "tok = sys.argv[1]\n"
        "spec = importlib.util.spec_from_file_location('submission_mod', os.path.join(here, 'sol.py'))\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "try:\n"
        "    spec.loader.exec_module(mod)\n"
        "except SystemExit:\n"
        "    pass\n"
        "ns = {k: v for k, v in vars(mod).items() if not k.startswith('__')}\n"
        "with open(os.path.join(here, '_tests.py'), 'r', encoding='utf-8') as _tf:\n"
        "    exec(compile(_tf.read(), '_tests.py', 'exec'), ns)\n"
        "print(f'__OPENLLMS_PASS_{tok}__', flush=True)\n"
    )

    def _check_proc(p):
        out_txt = (p.stdout or b"").decode(errors="replace")
        err_lines = (p.stderr or b"").decode(errors="replace").strip().splitlines()
        ok = p.returncode == 0 and sentinel_line in out_txt
        note = "" if ok else ((err_lines[-1][:120] if err_lines else "missing completion sentinel"))
        return ok, note

    def _run_local(hpath):
        p = subprocess.run([sys.executable, "-I", "-X", "utf8", hpath, sentinel_tok], cwd=d, env=safe_env, capture_output=True, timeout=10, stdin=subprocess.DEVNULL)
        return _check_proc(p)

    try:
        sol_path = os.path.join(d, "sol.py")
        tests_path = os.path.join(d, "_tests.py")
        harness_path = os.path.join(d, "_harness.py")
        Path(sol_path).write_text(code + "\n", encoding="utf-8")
        Path(tests_path).write_text(test_snippet + "\n", encoding="utf-8")
        Path(harness_path).write_text(harness_src, encoding="utf-8")
        if sandbox_mode == "local":
            return _run_local(harness_path)
        if sandbox_mode == "auto" and sys.platform == "darwin" and os.path.exists("/usr/bin/sandbox-exec"):
            cmd = ["/usr/bin/sandbox-exec", "-p", SANDBOX_PROFILE.format(dir=d), sys.executable, "-I", "-X", "utf8", harness_path, sentinel_tok]
            p = subprocess.run(cmd, cwd=d, env=safe_env, capture_output=True, timeout=10, stdin=subprocess.DEVNULL)
            return _check_proc(p)
        if shutil.which("docker"):
            cname = f"stdbench-{uuid.uuid4().hex}"
            mount_src = Path(d).as_posix() if os.name == "nt" else d
            docker_cmd = [
                "docker", "run", "--name", cname, "--rm", "--network=none", "--read-only",
                "--cap-drop=ALL", "--pids-limit=64", "--memory=512m",
                "-v", f"{mount_src}:/work:ro", "-w", "/work",
                "python:3.12-slim", "python", "-I", "-X", "utf8", "/work/_harness.py", sentinel_tok,
            ]
            p = subprocess.run(docker_cmd, env=docker_env, capture_output=True, timeout=20, stdin=subprocess.DEVNULL)
            stderr_lines = p.stderr.decode(errors="replace").strip().splitlines()
            low_err = "\n".join(stderr_lines).lower()
            docker_unavail = p.returncode in (125, 126, 127) and any(
                tok in low_err for tok in (
                    "cannot connect to the docker daemon",
                    "error during connect",
                    "permission denied",
                    "unable to find image",
                    "pull access denied",
                )
            )
            if docker_unavail:
                if sandbox_mode == "auto":
                    return _run_local(harness_path)
                return False, f"sandbox_unavailable: {(stderr_lines or ['docker unavailable'])[-1][:90]}"
            return _check_proc(p)
        if sandbox_mode == "auto":
            return _run_local(harness_path)
        return False, "sandbox_unavailable: docker not found"
    except subprocess.TimeoutExpired:
        if cname:
            subprocess.run(["docker", "rm", "-f", cname], env=docker_env, capture_output=True)
        return False, "timeout"
    except FileNotFoundError:
        return False, "sandbox_unavailable"
    except BaseException:
        if cname:
            subprocess.run(["docker", "rm", "-f", cname], env=docker_env, capture_output=True)
        raise
    finally:
        shutil.rmtree(d, ignore_errors=True)


def check_degeneration(text, *, allow_short=False):
    """Detect repetition loops / degeneration on long 4K-8K+ outputs."""
    words = re.findall(r"\S+", text)
    n_words = len(words)
    if n_words < 100 and not allow_short:
        return {"degenerate": True, "too_short": True, "reason": "too_short", "words": n_words, "repeat16_ratio": 0.0, "max_consec_line": 0, "tail_200_repeats": 0, "max_sub64_repeats": 0}

    # 16-word n-gram repeat fraction
    if n_words >= 16:
        ngrams16 = [tuple(words[i:i + 16]) for i in range(n_words - 15)]
        uniq16 = len(set(ngrams16))
        rep16 = 1.0 - (uniq16 / max(len(ngrams16), 1))
    else:
        rep16 = 0.0

    # Max consecutive identical non-empty alphanumeric lines (ignore ====/----/**** banners)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    max_consec = 1
    cur = 1
    for a, b in zip(lines, lines[1:]):
        if a == b and len(a) >= 4 and re.search(r"[A-Za-z0-9]", a):
            cur += 1
            max_consec = max(max_consec, cur)
        else:
            cur = 1

    # Trailing cycle check over expanded 4000-char tail (catches P > 500 loops)
    tail = text[-4000:]
    tail_chunk = text[-200:] if len(text) >= 200 else ""
    tail_reps = tail.count(tail_chunk) if tail_chunk.strip() else 0

    # 64-char repeated substring check inside the last 8000 chars
    sub_window = text[-8000:]
    max_sub64 = 0
    if len(sub_window) >= 256:
        counts = {}
        for i in range(0, len(sub_window) - 63, 16):
            chunk = sub_window[i:i + 64]
            if chunk.strip() and re.search(r"[A-Za-z0-9]", chunk):
                counts[chunk] = counts.get(chunk, 0) + 1
        if counts:
            max_sub64 = max(counts.values())

    degen = (rep16 > 0.35) or (max_consec >= 6) or (tail_reps >= 3) or (max_sub64 >= 4)
    out = {
        "degenerate": degen,
        "too_short": n_words < 100,
        "words": n_words,
        "repeat16_ratio": round(rep16, 4),
        "max_consec_line": max_consec,
        "tail_200_repeats": tail_reps,
        "max_sub64_repeats": max_sub64,
    }
    if allow_short and n_words < 100:
        out["reason"] = "loop" if degen else "ok"
    return out


def run_spot_and_long_output(args, modes, sampling):
    code_spots = [
        (
            "merge_intervals",
            "Write a Python function `merge_intervals(intervals)` that takes a list of `[start, end]` pairs and returns the merged sorted non-overlapping list. Reply in a single ```python code block.",
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []",
        ),
        (
            "min_edit_distance",
            "Write a Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein edit distance using O(min(len(a), len(b))) space. Reply in a single ```python code block.",
            "assert edit_distance('kitten', 'sitting') == 3\nassert edit_distance('', 'abc') == 3\nassert edit_distance('intention', 'execution') == 5",
        ),
        (
            "topo_sort_cycle",
            "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning a valid topological order of nodes 0..n-1 for directed edges (u, v), or returning `[]` if a cycle exists. Reply in a single ```python code block.",
            "o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\nassert len(o) == 4 and o.index(0) < o.index(1) < o.index(3) and o.index(0) < o.index(2) < o.index(3)\nassert topo_sort(3, [(0,1),(1,2),(2,0)]) == []",
        ),
    ]
    math_spots = [
        ("crt_mod", "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 2 (mod 7). End with 'Answer: <number>'.", "23"),
        ("comb_balls", "How many distinct ways are there to distribute 10 identical balls into 4 distinct boxes if each box must get at least 1 ball? End with 'Answer: <number>'.", "84"),
        ("eigen_trace", "A 3x3 matrix has eigenvalues 2, -5, and 7. What is the sum of its trace and its determinant? End with 'Answer: <number>'.", "-66"),
    ]

    long_prompt = (
        "Write an exhaustive, production-ready technical specification and complete multi-module Python reference "
        "implementation (including data structures, WAL storage engine, MVCC transaction manager, crash recovery, "
        "query planner, B+ tree index, and comprehensive test suite) for an embedded transactional key-value database. "
        "Do not abbreviate or use placeholders; write every method and section thoroughly."
    )

    out = {"spot_checks": {}, "long_output_degeneration": {}}
    for mode_on in modes:
        key = "on" if mode_on else "off"
        max_toks = 2048 if mode_on else 1024
        checks = []
        for name, pr, test_code in code_spots:
            r = stream_chat(args.url, args.model, [{"role": "user", "content": pr}], max_toks, thinking=mode_on, sampling=sampling, timeout=args.timeout)
            ok, err = eval_python_sandbox(r.get("content_text", ""), test_code, sandbox_mode=_CODE_SANDBOX_MODE) if r.get("ok") else (False, r.get("error", ""))
            checks.append({
                "name": name,
                "kind": "code",
                "pass": ok,
                "sandbox_unavailable": str(err).startswith("sandbox_unavailable"),
                "note": "" if ok else err,
            })
        for name, pr, gold in math_spots:
            r = stream_chat(args.url, args.model, [{"role": "user", "content": pr}], max_toks, thinking=mode_on, sampling=sampling, timeout=args.timeout)
            txt = r.get("content_text", "") if r.get("ok") else ""
            m = re.findall(r"(?:\*\*Answer:\*\*|\*\*Answer\*\*:|Answer:)\s*(?:\*\*)?(?<![\d.])(-?\d+)(?![\d.])", txt)
            got = m[-1] if m else None
            checks.append({"name": name, "kind": "reasoning", "pass": (got == gold), "got": got, "gold": gold})
        passed = sum(1 for c in checks if c["pass"])
        out["spot_checks"][key] = {"passed": passed, "total": len(checks), "items": checks}
        print(f"[spot {'ON ' if mode_on else 'OFF'}] {passed}/{len(checks)} passed", flush=True)

        # Long output degeneration test (4K-8K+ tokens)
        if args.long_out_tokens > 0:
            r_long = stream_chat(
                args.url, args.model, [{"role": "user", "content": long_prompt}],
                args.long_out_tokens, thinking=mode_on, sampling=sampling, timeout=args.timeout,
            )
            if r_long.get("ok"):
                c_txt = r_long.get("content_text") or ""
                r_txt = r_long.get("reasoning_text") or ""
                c_deg = check_degeneration(c_txt) if c_txt.strip() else None
                r_deg = check_degeneration(r_txt, allow_short=bool(c_txt.strip())) if r_txt.strip() else None
                if c_deg and r_deg:
                    if c_deg.get("reason") == "too_short" and (c_deg["words"] + r_deg["words"]) >= 100:
                        c_deg = check_degeneration(c_txt, allow_short=True)
                    deg = dict(c_deg)
                    deg["reasoning_degenerate"] = r_deg["degenerate"]
                    deg["degenerate"] = c_deg["degenerate"] or r_deg["degenerate"]
                    if r_deg["degenerate"] and not c_deg["degenerate"]:
                        deg["reason"] = "reasoning_loop"
                else:
                    deg = c_deg or r_deg or {"degenerate": True, "reason": "empty_output"}
            else:
                deg = {"degenerate": True, "reason": r_long.get("error")}
            tps_val = r_long.get("decode_tps")
            out["long_output_degeneration"][key] = {
                "target_max_tokens": args.long_out_tokens,
                "ok": r_long.get("ok"),
                "completion_tokens": r_long.get("completion_tokens", 0),
                "reasoning_tokens": r_long.get("reasoning_tokens", 0),
                "answer_tokens": r_long.get("answer_tokens", 0),
                "finish_reason": r_long.get("finish_reason"),
                "decode_tps": round(tps_val, 2) if isinstance(tps_val, (int, float)) else None,
                "wall_s": round(r_long.get("wall_s", 0.0), 2),
                **deg,
            }
            print(
                f"[long-out {'ON ' if mode_on else 'OFF'}] tokens={r_long.get('completion_tokens')} "
                f"finish={r_long.get('finish_reason')} rep16={deg.get('repeat16_ratio')} "
                f"max_line={deg.get('max_consec_line')} verdict={'DEGEN' if deg.get('degenerate') else 'PASS'}",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Markdown report renderer
# ---------------------------------------------------------------------------

def render_markdown(report):
    lines = []
    cfg = report["section1_config"]
    hw = cfg["hardware"]
    lines.append(f"# Standard Benchmark Report: `{cfg['label']}` ({cfg['model']})")
    lines.append("")
    lines.append("## 1. Run Configuration")
    lines.append(f"- **Timestamp**: {cfg['timestamp']}")
    lines.append(f"- **Device**: {hw.get('gpu_model')} ({hw.get('gpu_cores')}-core GPU, {hw.get('unified_memory_gib')} GiB unified memory, OS {hw.get('macos_version') or hw.get('os_version') or 'unknown'})")
    eg = cfg.get("engine_git") or {}
    lines.append(f"- **Engine**: `{cfg.get('engine_bin')}` (branch `{eg.get('branch', '?')}` @ `{eg.get('commit', '?')}`{' dirty' if eg.get('dirty') else ''})")
    mc = cfg.get("model_config") or {}
    lines.append(f"- **Model**: `{cfg['model']}` (`{mc.get('model_dir', '')}`, max_pos={mc.get('max_position_embeddings')}, quant={json.dumps(mc.get('quantization', {}))})")
    lines.append(f"- **KV Cache Quant**: {cfg.get('kv_cache_quant')} | **Speculative / Flags**: {cfg.get('speculative_flags')}")
    lines.append(f"- **Sampling**: `{json.dumps(cfg.get('sampling'))}` | **Prefix Caching**: {'ON' if cfg.get('prefix_cache_enabled') else 'OFF'}")
    if cfg.get("env_overrides"):
        lines.append(f"- **Env Overrides**: `{json.dumps(cfg['env_overrides'])}`")
    lines.append("")

    s2 = report.get("section2_speed") or {}
    if s2:
        lines.append("## 2. Speed, Concurrency & Goodput")
        for mode_key in ("off", "on"):
            c = (s2.get("concurrency") or {}).get(mode_key)
            if not c:
                continue
            lines.append(f"### Concurrency Sweep — Thinking {mode_key.upper()}")
            gp = c.get("goodput_slo_ttft2s_ps15")
            if gp:
                lines.append(f"- **Goodput (TTFT p95 < 2s & wall per-stream >= 15 tok/s)**: **{gp['max_streams']} streams**, **{gp['requests_per_sec']:.3f} req/s**, {gp['agg_tps']} agg tok/s ({gp.get('per_stream_wall_tps', gp['per_stream_mean_tps'])} wall / {gp['per_stream_mean_tps']} decode tok/s/stream, TTFT p95 {gp['ttft_p95_ms']} ms)")
            else:
                lines.append("- **Goodput (TTFT p95 < 2s & wall per-stream >= 15 tok/s)**: none met both SLOs")
            lines.append("")
            lines.append("| Streams | OK | Wall / Decode tok/s/str (min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for r in c["levels"]:
                tt = r["ttft"]
                it = r["itl"]
                slo_ok = r.get("slo_pass_p95_wall", r["slo_pass_p95_mean"])
                lines.append(
                    f"| {r['streams']} | {r['ok']}/{r['streams']} | {r.get('per_stream_wall_tps', r['per_stream_mean_tps'])} / {r['per_stream_mean_tps']} ({r['per_stream_min_tps']}) | "
                    f"**{r['agg_tps']}** | {r['requests_per_sec']:.3f} | {tt['p50_ms']} / {tt['p95_ms']} / {tt['p99_ms']} | "
                    f"{it['p50_ms']} / {it['p95_ms']} / {it['p99_ms']} | {r['memory']['peak_gpu_in_use_gib']} | {'PASS' if slo_ok else 'FAIL'} |"
                )
            lines.append("")

        for mode_key in ("off", "on"):
            d = (s2.get("depths") or {}).get(mode_key)
            if not d:
                continue
            lines.append(f"### Prefill & Decode by Context Depth — Thinking {mode_key.upper()}")
            lines.append("| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for r in d["depths"]:
                if not r.get("ok"):
                    lines.append(f"| {r['depth_requested']} | FAIL | — | — | — | — | — | — | {r['memory']['peak_gpu_in_use_gib']} ({(r.get('error') or '')[:40]}) |")
                    continue
                co = r["cold"]
                ca = r.get("cached") or {}
                hit_s = f"{ca['cache_hit_rate']*100:.0f}%" if "cache_hit_rate" in ca else "—"
                lines.append(
                    f"| {r['depth_requested']} | {co['prompt_tokens']} | {co['prefill_tps']} | {co['ttft_s']} | "
                    f"{ca.get('ttft_s', '—')} | {hit_s} | "
                    f"{co['decode_tps']} | {co['itl']['p50_ms']} / {co['itl']['p95_ms']} | {co['memory']['peak_gpu_in_use_gib']} |"
                )
            lines.append("")

    s3 = report.get("section3_thinking") or {}
    if s3:
        lines.append("## 3. Reasoning / Thinking Overhead (Thinking ON vs OFF)")
        solo = s3.get("solo_prompts") or {}
        if solo:
            lines.append("| Mode | Mean TTFT (s) | Mean Time to First Answer Token (s) | Mean Thinking Tok | Mean Answer Tok | Mean Wall (s) |")
            lines.append("|---|---|---|---|---|---|")
            for k in ("off", "on"):
                if k in solo:
                    v = solo[k]
                    lines.append(f"| Thinking {k.upper()} | {v['mean_ttft_s']} | {v['mean_ttfat_s']} | {v['mean_thinking_tokens']} | {v['mean_answer_tokens']} | {v['mean_wall_s']} |")
            lines.append("")
        mq = s3.get("mmlu_pro_subset") or {}
        if mq:
            lines.append("### Quality Delta on Identical MMLU-Pro Subset")
            for k in ("off", "on"):
                if k in mq:
                    v = mq[k]
                    acc_txt = f"**{v['accuracy_pct']:.2f}%**" if isinstance(v.get("accuracy_pct"), (int, float)) else "**n/a**"
                    lines.append(f"- **Thinking {k.upper()}** (n={v['n']}): {acc_txt} ({v['correct']}/{v['n']}, cut={v['cut_at_cap']}), avg think={v['mean_thinking_tokens']} tok, avg answer={v['mean_answer_tokens']} tok, avg wall={v['mean_wall_per_q_s']}s")
            if "paired_on_minus_off" in mq:
                p = mq["paired_on_minus_off"]
                lines.append(f"- **Paired delta (ON − OFF)**: **{p['delta_pct']:+.2f}% ± {p['se_pct']:.2f}%** (ON-only={p['on_only']}, OFF-only={p['off_only']}, two-sided sign test p={p['sign_test_p']})")
            lines.append("")

    s4 = report.get("section4_memory") or {}
    if s4:
        lines.append("## 4. Hardware & Memory Limits")
        lines.append(f"- **Peak GPU VRAM (In Use)**: {s4.get('peak_gpu_in_use_gib')} GiB (Alloc: {s4.get('peak_gpu_alloc_gib')} GiB)")
        lines.append(f"- **Peak Server RSS**: {s4.get('peak_rss_gib')} GiB")
        swap_val = s4.get("max_swap_delta_mb")
        swap_s = f"{swap_val} MiB (0 MiB = zero swap spill)" if swap_val is not None else "n/a (swap telemetry unavailable)"
        lines.append(f"- **Max Swap Delta**: {swap_s}")
        lines.append(f"- **OOM / Context Limit Hit**: `{json.dumps(s4.get('oom_events'))}`")
        lines.append("")

    s5 = report.get("section5_quality") or {}
    if s5:
        lines.append("## 5. Accuracy & Quality")
        if s5.get("ruler"):
            lines.append("### RULER Long-Context Recall")
            lines.append("| Depth | Multi-Needle (4) | Aggregation (3) | Multi-Hop QA | Overall |")
            lines.append("|---|---|---|---|---|")
            for r in s5["ruler"]:
                lines.append(
                    f"| {r['depth']} | {r['multi_needle']['hits']}/4 ({r['multi_needle']['pct']}%) | "
                    f"{r['aggregation']['exact']}/3 (near {r['aggregation']['within_1']}/3) | "
                    f"{'PASS' if r['multihop_qa']['pass'] else 'FAIL'} | **{r['overall_pct']}%** |"
                )
            lines.append("")
        if s5.get("ppl_kl"):
            pk = s5["ppl_kl"]
            lines.append(f"### Self-Generation NLL & Prefix-Aligned KL-Divergence: supported={pk['supported']}, self_PPL={pk.get('self_perplexity', pk['perplexity'])}, self_NLL={pk.get('self_mean_nll', pk['mean_nll'])}, KL_vs_base={pk['kl_vs_baseline']} (aligned={pk.get('aligned_positions')}), top1_agree={pk['top1_agree_vs_baseline']}")
            lines.append("")
        st = s5.get("structured_and_tools") or {}
        if st:
            lines.append(f"### Structured Output & Tool Calling (native grammar: {st.get('native_json_schema_grammar')})")
            lines.append("| Mode & Context | JSON Schema Adherence | Tool Calling Adherence |")
            lines.append("|---|---|---|")
            for k, v in (st.get("matrix") or {}).items():
                lines.append(f"| {k} | {v['json_schema_pass']}/{v['json_schema_total']} ({v['json_schema_pct']}%) | {v['tool_call_pass']}/{v['tool_call_total']} ({v['tool_call_pct']}%) |")
            lines.append("")
        sp = s5.get("spot_and_long") or {}
        if sp:
            lines.append("### Spot Checks & Long-Output (4K-8K+) Degeneration Check")
            for k, v in (sp.get("spot_checks") or {}).items():
                fails = [x["name"] for x in v["items"] if not x["pass"]]
                lines.append(f"- **Spot Checks (Thinking {k.upper()})**: {v['passed']}/{v['total']} passed" + (f" (failed: {', '.join(fails)})" if fails else ""))
            for k, v in (sp.get("long_output_degeneration") or {}).items():
                lines.append(
                    f"- **Long Output (Thinking {k.upper()}, cap {v['target_max_tokens']})**: "
                    f"{v['completion_tokens']} tok ({v['decode_tps']} tok/s, finish={v['finish_reason']}), "
                    f"16-gram repeat={v.get('repeat16_ratio')}, max_consec_line={v.get('max_consec_line')} -> "
                    f"**{'DEGENERATION' if v.get('degenerate') else 'PASS'}**"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def aggregate_memory(report):
    peaks_in = []
    peaks_alloc = []
    peaks_rss = []
    swap_d = []
    ooms = []

    def walk(obj):
        if isinstance(obj, dict):
            if "peak_gpu_in_use_gib" in obj:
                if obj["peak_gpu_in_use_gib"] is not None:
                    peaks_in.append(obj["peak_gpu_in_use_gib"])
                if obj.get("peak_gpu_alloc_gib") is not None:
                    peaks_alloc.append(obj["peak_gpu_alloc_gib"])
                if obj.get("peak_rss_gib") is not None:
                    peaks_rss.append(obj["peak_rss_gib"])
                if obj.get("swap_delta_mb") is not None:
                    swap_d.append(obj["swap_delta_mb"])
            if obj.get("oom_or_limit"):
                ooms.append(obj["oom_or_limit"])
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    # Scope memory aggregation strictly to telemetry sections so RULER model JSON cannot pollute peaks.
    if isinstance(report, dict) and any(k in report for k in ("section2_speed", "section3_thinking", "section5_quality")):
        walk(report.get("section2_speed"))
        walk(report.get("section3_thinking"))
    else:
        walk(report)
    return {
        "peak_gpu_in_use_gib": max(peaks_in) if peaks_in else None,
        "peak_gpu_alloc_gib": max(peaks_alloc) if peaks_alloc else None,
        "peak_rss_gib": max(peaks_rss) if peaks_rss else None,
        "max_swap_delta_mb": max(swap_d) if swap_d else None,
        "oom_events": ooms,
    }


def main():
    p = argparse.ArgumentParser(description="Standard 5-part local LLM benchmark suite")
    p.add_argument("--url", default="http://127.0.0.1:8895")
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--model-dir", default="")
    p.add_argument("--engine-bin", default="")
    p.add_argument("--server-log", default="")
    p.add_argument("--server-pid", type=int, default=0)
    p.add_argument("--kv-quant", default="BF16")
    p.add_argument("--spec-flags", default="default")
    p.add_argument("--prefix-cache", action="store_true", default=True)
    p.add_argument("--no-prefix-cache", dest="prefix_cache", action="store_false")
    p.add_argument("--modes", default="off,on", help="comma list of off,on")
    p.add_argument("--sections", default="1,2,3,4,5")
    p.add_argument("--conc", default="1,2,4,8,16,32,64")
    p.add_argument("--conc-tokens-off", type=int, default=512)
    p.add_argument("--conc-tokens-on", type=int, default=1024)
    p.add_argument("--stagger-ms", type=float, default=0.0)
    p.add_argument("--stop-on-degrade", action="store_true", default=False)
    p.add_argument("--depths", default="0,4096,8192,16384,32768,65536,131072,262144,524288,1024000")
    p.add_argument("--depths-on", default="0,4096,8192,16384,32768,65536", help="depths for Thinking ON (empty = same as --depths)")
    p.add_argument("--depth-decode-tokens", type=int, default=256)
    p.add_argument("--max-context", type=int, default=0, help="0 = no clamp")
    p.add_argument("--ruler-depths", default="16384,32768,65536,131072")
    p.add_argument("--quality-n", type=int, default=100, help="MMLU-Pro questions for Thinking ON vs OFF")
    p.add_argument("--quality-conc", type=int, default=16)
    p.add_argument("--long-out-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--save-logprobs", default="")
    p.add_argument("--baseline-logprobs", default="")
    p.add_argument("--api-key", default=os.getenv("OPENLLMS_API_KEY") or "")
    p.add_argument("--no-template-kwargs", action="store_true", help="Omit chat_template_kwargs for strict OpenAI-compatible servers")
    p.add_argument("--code-sandbox", choices=("auto", "docker", "local"), default="auto", help="Code spot-check sandbox: auto (sandbox-exec on macOS, docker then local on Linux), docker, or local")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--out", required=True)
    p.add_argument("--md", default="")
    p.add_argument("--no-dashboard", action="store_true", default=False, help="Skip auto-refreshing dashboard.html and DASHBOARD.md")
    args = p.parse_args()

    if not args.server_pid and (ROOT / "logs" / "server.pid").exists():
        try:
            args.server_pid = int((ROOT / "logs" / "server.pid").read_text().strip())
        except Exception:
            pass

    if args.api_key:
        os.environ["OPENLLMS_API_KEY"] = args.api_key
    else:
        os.environ.pop("OPENLLMS_API_KEY", None)
    global _SEND_TEMPLATE_KWARGS, _CODE_SANDBOX_MODE
    _SEND_TEMPLATE_KWARGS = not args.no_template_kwargs
    _CODE_SANDBOX_MODE = args.code_sandbox
    secs = {int(x) for x in args.sections.split(",") if x.strip()}
    modes = [m.strip().lower() == "on" for m in args.modes.split(",") if m.strip()]
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p}

    report = {"section1_config": collect_config(args)}

    if 2 in secs:
        s2 = {"concurrency": {}, "depths": {}}
        for mode_on in modes:
            k = "on" if mode_on else "off"
            s2["concurrency"][k] = run_concurrency_sweep(args, mode_on, sampling)
        for mode_on in modes:
            k = "on" if mode_on else "off"
            # Run depth sweep for Thinking OFF, and if ON requested, run up to 64k or full depths
            s2["depths"][k] = run_depth_sweep(args, mode_on, sampling)
        report["section2_speed"] = s2

    if 3 in secs:
        report["section3_thinking"] = run_thinking_overhead(args, modes, sampling)

    if 5 in secs:
        s5 = {}
        s5["ruler"] = run_ruler(args, sampling)
        s5["ppl_kl"] = run_ppl_kl(args, sampling)
        s5["structured_and_tools"] = run_structured_and_tools(args, modes, sampling)
        s5["spot_and_long"] = run_spot_and_long_output(args, modes, sampling)
        report["section5_quality"] = s5

    if 4 in secs:
        report["section4_memory"] = aggregate_memory(report)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote JSON report: {out_path}", flush=True)

    md_path = Path(args.md) if args.md else out_path.with_suffix(".md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote Markdown report: {md_path}", flush=True)

    if not args.no_dashboard and (ROOT / "build_dashboard.py").exists():
        try:
            subprocess.run([sys.executable, str(ROOT / "build_dashboard.py")], cwd=str(ROOT), check=True, timeout=30)
        except Exception as e:
            print(f"Warning: dashboard refresh failed: {e}", flush=True)

    # Fail loudly when zero requests succeeded across executed benchmark sections.
    ran_any_probe = False
    ok_total = 0
    s2r = report.get("section2_speed") or {}
    for sec_k, list_k in (("concurrency", "levels"), ("depths", "depths")):
        sec_d = s2r.get(sec_k) or {}
        if isinstance(sec_d, dict):
            for mv in sec_d.values():
                items = mv.get(list_k) if isinstance(mv, dict) else (mv if isinstance(mv, list) else None)
                if isinstance(items, list) and items:
                    ran_any_probe = True
                    ok_total += sum(1 for it in items if isinstance(it, dict) and (it.get("ok") is True or (isinstance(it.get("ok"), int) and not isinstance(it.get("ok"), bool) and it.get("ok") > 0)))
    s3r = report.get("section3_thinking") or {}
    for mv in (s3r.get("solo_prompts") or {}).values():
        if isinstance(mv, dict) and isinstance(mv.get("items"), list) and mv["items"]:
            ran_any_probe = True
            ok_total += sum(1 for it in mv["items"] if isinstance(it, dict) and it.get("ok"))
    for mv in (s3r.get("mmlu_pro_subset") or {}).values():
        if isinstance(mv, dict) and isinstance(mv.get("attempted"), int) and mv["attempted"] > 0:
            ran_any_probe = True
            ok_total += int(mv.get("n") or 0)
    s5r = report.get("section5_quality") or {}
    if isinstance(s5r.get("ruler"), list) and s5r["ruler"]:
        ran_any_probe = True
        for rr in s5r["ruler"]:
            if isinstance(rr, dict) and any(isinstance(rr.get(k), dict) and rr[k].get("ok") for k in ("multi_needle", "aggregation", "multihop_qa")):
                ok_total += 1
    st_mat = (s5r.get("structured_and_tools") or {}).get("matrix") or {}
    if isinstance(st_mat, dict) and st_mat:
        for mv in st_mat.values():
            if isinstance(mv, dict) and ((mv.get("json_schema_total") or 0) > 0 or (mv.get("tool_call_total") or 0) > 0):
                ran_any_probe = True
                ok_total += int(mv.get("json_schema_pass") or 0) + int(mv.get("tool_call_pass") or 0)
    sp_r = s5r.get("spot_and_long") or {}
    for mv in (sp_r.get("spot_checks") or {}).values():
        if isinstance(mv, dict) and (mv.get("total") or 0) > 0:
            ran_any_probe = True
            ok_total += int(mv.get("passed") or 0)
    for mv in (sp_r.get("long_output_degeneration") or {}).values():
        if isinstance(mv, dict):
            ran_any_probe = True
            if mv.get("ok"):
                ok_total += 1
    if ran_any_probe and ok_total == 0:
        print("ERROR: Zero requests succeeded across all executed benchmark sections.", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
