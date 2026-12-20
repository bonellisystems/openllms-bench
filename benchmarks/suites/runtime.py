#!/usr/bin/env python3
"""Shared zero-Docker runtime, sandbox, extraction, and grading helpers for Full Gambit suites."""
from __future__ import annotations

import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import httpx

try:
    from ..provider_router import is_cloud_or_strict_openai, redact_secrets
except ImportError:
    _BENCH = Path(__file__).resolve().parent.parent
    if str(_BENCH) not in sys.path:
        sys.path.insert(0, str(_BENCH))
    from provider_router import is_cloud_or_strict_openai, redact_secrets  # type: ignore

DSML_LEAK_RE = re.compile(
    r"(?:<\s*[｜|]\s*DSML\s*[｜|]|<function_calls>|<tool_call>|</tool_call>|<invoke\s+name=|<\|im_end\|>)",
    re.IGNORECASE,
)


def detect_dsml_leak(text: str) -> int:
    return len(DSML_LEAK_RE.findall(text or ""))


def extract_boxed(text: str) -> str:
    """Extract the last balanced \\boxed{...} expression, falling back to last answer line."""
    raw = str(text or "")
    idx = raw.rfind("\\boxed{")
    if idx != -1:
        pos = idx + len("\\boxed{")
        depth = 1
        out: list[str] = []
        while pos < len(raw) and depth > 0:
            ch = raw[pos]
            if ch == "{":
                depth += 1
                out.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    out.append(ch)
            else:
                out.append(ch)
            pos += 1
        if depth == 0:
            return "".join(out).strip()
    unbraced = re.findall(r"\\boxed\s+([^\s$.,;]+)", raw)
    if unbraced:
        return unbraced[-1].strip()
    matches = re.findall(r"(?:final\s+answer|answer)\s*(?:is\s+|[:=]\s*)([^\n]+)", raw, re.IGNORECASE)
    if matches:
        return matches[-1].strip().rstrip(".")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return lines[-1].strip().rstrip(".") if lines else ""


def _normalize_math(expr: str) -> str:
    s = str(expr or "").strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace(" ", "")
    s = s.replace("\u2212", "-").replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\^\{?\\circ\}?|°", "", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for _ in range(3):
        nxt = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if nxt == s:
            break
        s = nxt
    s = s.rstrip(".,;")
    return s


def _strip_matching_parens(s: str) -> str:
    t = s.strip()
    while len(t) >= 2 and t[0] == "(" and t[-1] == ")":
        depth = 0
        matched = True
        for i, ch in enumerate(t):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(t) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            t = t[1:-1].strip()
        else:
            break
    return t


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _try_parse_number(s: str) -> float | None:
    ns = _normalize_math(s)
    # Strip thousands-separator commas ONLY on non-tuple numbers (never "(1, 234)" or "3, 5, 7")!
    if not (ns.startswith("(") and ns.endswith(")")):
        ns = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", ns)
    if "," in ns:
        return None
    ns = _strip_matching_parens(ns)
    if not ns:
        return None
    if re.fullmatch(r"-?\d+(?:\.\d+)?%", ns):
        return float(ns[:-1]) / 100.0
    m_sqrt = re.fullmatch(r"([+-]?(?:\d+(?:\.\d+)?)?)\\sqrt\{(\d+(?:\.\d+)?)\}", ns)
    if m_sqrt:
        coeff_s, rad_s = m_sqrt.groups()
        coeff = -1.0 if coeff_s == "-" else (1.0 if coeff_s in ("", "+") else float(coeff_s))
        return coeff * math.sqrt(float(rad_s))
    m_pi = re.fullmatch(r"(-?)\(?\\pi\)?(?:/\(?(-?\d+(?:\.\d+)?)\)?)?", ns)
    if m_pi:
        sign = -1.0 if m_pi.group(1) == "-" else 1.0
        denom = float(m_pi.group(2)) if m_pi.group(2) else 1.0
        return (sign * math.pi / denom) if denom != 0 else None
    m_pi_mult = re.fullmatch(r"\(?(-?\d+(?:\.\d+)?)\*?\\pi\)?(?:/\(?(-?\d+(?:\.\d+)?)\)?)?", ns)
    if m_pi_mult:
        num = float(m_pi_mult.group(1))
        denom = float(m_pi_mult.group(2)) if m_pi_mult.group(2) else 1.0
        return (num * math.pi / denom) if denom != 0 else None
    m_frac = re.fullmatch(r"(-?)\(?(-?\d+)\)?/\(?(-?\d+)\)?", ns)
    if m_frac and int(m_frac.group(3)) != 0:
        sign = -1 if m_frac.group(1) == "-" else 1
        return float(sign * Fraction(int(m_frac.group(2)), int(m_frac.group(3))))
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", ns):
        val = float(ns)
        return val if math.isfinite(val) else None
    return None


def math_answers_match(pred: str, target: str, *, rel_tol: float = 1e-4, abs_tol: float = 1e-4) -> bool:
    p_norm = _normalize_math(pred)
    t_norm = _normalize_math(target)
    if not p_norm or not t_norm:
        return False
    if p_norm.casefold() == t_norm.casefold():
        return True
    p_num = _try_parse_number(pred)
    t_num = _try_parse_number(target)
    if p_num is not None and t_num is not None:
        return math.isclose(p_num, t_num, rel_tol=rel_tol, abs_tol=abs_tol)
    p_inner = _strip_matching_parens(p_norm)
    t_inner = _strip_matching_parens(t_norm)
    if "," in p_inner or "," in t_inner:
        p_parts = _split_top_level_commas(p_inner)
        t_parts = _split_top_level_commas(t_inner)
        if len(p_parts) >= 2 and len(p_parts) == len(t_parts):
            return all(math_answers_match(a, b, rel_tol=rel_tol, abs_tol=abs_tol) for a, b in zip(p_parts, t_parts))
        return False
    return False


def numbers_match(pred: Any, target: Any, *, rel_tol: float = 1e-3, abs_tol: float = 1e-4) -> bool:
    if isinstance(pred, bool) or isinstance(target, bool):
        return False
    try:
        pf = float(str(pred).replace(",", "").replace("$", "").replace("%", "").strip())
        tf = float(target)
    except (ValueError, TypeError):
        return False
    if not (math.isfinite(pf) and math.isfinite(tf)):
        return False
    return math.isclose(pf, tf, rel_tol=rel_tol, abs_tol=abs_tol)


def extract_mcq(text: str, letters: str = "ABCDEFGHIJ") -> str | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    allowed = re.escape(letters)
    if re.fullmatch(rf"\**\(?([{allowed}])\)?[\.\)]?\**", raw, re.IGNORECASE):
        return re.sub(r"[^A-Za-z]", "", raw).upper()
    boxed = extract_boxed(raw)
    if re.fullmatch(rf"[{allowed}]", boxed, re.IGNORECASE):
        return boxed.upper()
    matches = re.findall(
        rf"(?:final\s+answer|correct\s+(?:answer|option)|answer|choice|option|respuesta|r[eé]ponse|antwort|答案|答え|정답)"
        rf"\s*(?:(?:is|es|est|ist)\s+|[:=\-：]\s*)\**\(?([{allowed}])\)?\.?\**(?![A-Za-z0-9])",
        raw,
        re.IGNORECASE,
    )
    if matches:
        return matches[-1].upper()
    last_line = next((ln.strip() for ln in reversed(raw.splitlines()) if ln.strip()), "")
    m_end = re.fullmatch(rf"\**\(?([{allowed}])\)?[\.\):]?\**", last_line, re.IGNORECASE)
    if m_end:
        return m_end.group(1).upper()
    m_lead = re.match(rf"^\**([{allowed}])\.\s+\S", last_line, re.IGNORECASE)
    if m_lead:
        return m_lead.group(1).upper()
    return None


def extract_code_block(text: str, lang: str = "python") -> str:
    raw = str(text or "")
    lines = raw.splitlines()
    blocks: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        m = re.match(r"^[ \t]*(`{3,})([^`]*)$", lines[i])
        if not m:
            i += 1
            continue
        flen = len(m.group(1))
        tag = m.group(2).strip().lower()
        body: list[str] = []
        i += 1
        closed = False
        while i < len(lines):
            if re.match(rf"^[ \t]*`{{{flen},}}[ \t]*$", lines[i]):
                closed = True
                i += 1
                break
            body.append(lines[i])
            i += 1
        if closed:
            blocks.append((tag, "\n".join(body)))
    if lang == "python":
        tagged = [c for t, c in blocks if t and re.fullmatch(r"(?:python[\d.]*|py)", t.split()[0], re.I)]
        if tagged:
            return tagged[-1]
    elif lang:
        tagged = [c for t, c in blocks if t and t.split()[0].startswith(lang.lower())]
        if tagged:
            return tagged[-1]
    untagged = [c for t, c in blocks if not t]
    if untagged:
        return untagged[-1]
    if blocks:
        return blocks[-1][1]
    return raw


def extract_json_block(text: str) -> Any:
    """Extract the last valid JSON object/array from raw text or markdown code blocks."""
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        pass
    cand = extract_code_block(raw, lang="json")
    if cand and cand != raw:
        try:
            return json.loads(cand)
        except ValueError:
            pass
    dec = json.JSONDecoder()
    last_obj: Any = None
    found = False
    for m in re.finditer(r"[\{\[]", raw):
        try:
            obj, _ = dec.raw_decode(raw[m.start() :])
            if isinstance(obj, (dict, list)):
                last_obj = obj
                found = True
        except ValueError:
            continue
    return last_obj if found else None


def extract_html_document(text: str) -> str:
    """Extract a standalone HTML document from fenced (even unclosed) markdown or raw output."""
    raw = str(text or "")
    cand = extract_code_block(raw, lang="html")
    # Strip any unclosed opening/closing markdown fence lines left behind
    cleaned_lines = [ln for ln in cand.splitlines() if not re.match(r"^[ \t]*`{3,}[A-Za-z0-9_-]*[ \t]*$", ln)]
    cleaned = "\n".join(cleaned_lines).strip()
    low_c = cleaned.casefold()
    if "<html" in low_c:
        start = low_c.find("<!doctype html")
        if start == -1:
            start = low_c.find("<html")
        end = low_c.rfind("</html>")
        if start != -1 and end > start:
            return cleaned[start : end + len("</html>")].strip()
        return cleaned
    raw_lines = [ln for ln in raw.splitlines() if not re.match(r"^[ \t]*`{3,}[A-Za-z0-9_-]*[ \t]*$", ln)]
    raw_clean = "\n".join(raw_lines)
    low = raw_clean.casefold()
    start = low.find("<!doctype html")
    if start == -1:
        start = low.find("<html")
    end = low.rfind("</html>")
    if start != -1 and end > start:
        return raw_clean[start : end + len("</html>")].strip()
    return raw_clean.strip()


def run_parallel(
    items: list[Any],
    worker_fn: Callable[[int, Any], dict[str, Any]],
    *,
    concurrency: int = 1,
    on_item_done: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run worker_fn(idx_1based, item) concurrently while preserving deterministic input order."""
    total = len(items)
    if total == 0:
        return []
    eff_c = max(1, min(int(concurrency or 1), total))
    if eff_c == 1 or total == 1:
        rows: list[dict[str, Any]] = []
        for idx, it in enumerate(items, start=1):
            row = worker_fn(idx, it)
            rows.append(row)
            if on_item_done is not None:
                on_item_done(idx, total, row)
        return rows

    results: list[dict[str, Any] | None] = [None] * total
    done_lock = threading.Lock()
    done_count = 0

    def _run(pos: int, it: Any) -> tuple[int, dict[str, Any]]:
        return pos, worker_fn(pos + 1, it)

    with ThreadPoolExecutor(max_workers=eff_c) as pool:
        futs = [pool.submit(_run, pos, it) for pos, it in enumerate(items)]
        for fut in as_completed(futs):
            pos, row = fut.result()
            results[pos] = row
            with done_lock:
                done_count += 1
                if on_item_done is not None:
                    on_item_done(done_count, total, row)
    return [r if r is not None else {"status": "error", "error": "missing result"} for r in results]


def run_isolated_python(
    code: str,
    *,
    stdin: str = "",
    cwd: Path | None = None,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Run Python code in a disposable isolated subprocess (zero Docker)."""
    tmp_ctx = tempfile.TemporaryDirectory(prefix="openllms-py-") if cwd is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(cwd)  # type: ignore[arg-type]
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        compile(code, "<submission>", "exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        return {"ok": False, "status": "compile_error", "rc": -1, "stdout": "", "stderr": str(exc)[:400]}

    cmd = [sys.executable, "-I", "-B", "-c", code]
    popen_kwargs: dict[str, Any] = {
        "cwd": str(work_dir),
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            out, err = proc.communicate(input=stdin, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=5, check=False)
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            return {"ok": False, "status": "timeout", "rc": -9, "stdout": "", "stderr": f"Timed out after {timeout_s}s"}
        return {
            "ok": proc.returncode == 0,
            "status": "ok" if proc.returncode == 0 else "runtime_error",
            "rc": proc.returncode,
            "stdout": out[:65536],
            "stderr": err[:4096],
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def download_cached(url: str, cache_dir: Path, *, filename: str = "", bearer_token: str = "", timeout_s: int = 120) -> Path:
    """Download a public or token-gated URL into cache_dir safely with PID/TID temp files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = filename or re.sub(r"[^A-Za-z0-9._-]+", "_", url.split("?")[0].rsplit("/", 1)[-1]) or "asset"
    dest = cache_dir / name
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    headers = {"User-Agent": "openllms-bench/1.0"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_name(f"{dest.name}.part.{os.getpid()}.{threading.get_ident()}")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        tmp.replace(dest)
    except urllib.error.HTTPError as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise RuntimeError(f"HTTP {exc.code} downloading {url}") from exc
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dest


_OPENAI_REASONING_RE = re.compile(r"^(?:o1|o3|o4|gpt-5|gpt-6)", re.IGNORECASE)


class OpenAICompatClient:
    """HTTP /v1 chat-completions client usable across local, cloud API, and CLI bridge endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "local",
        provider: str = "local",
        timeout_s: float = 180.0,
        effort: str = "off",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        max_connections: int = 64,
        no_template_kwargs: bool = False,
    ) -> None:
        base = base_url.rstrip("/")
        if not (base.endswith("/v1") or base.endswith("/v1beta/openai") or base.endswith("/endpoints/openapi")):
            base += "/v1"
        self.base_url = base
        self.model = model
        self.api_key = api_key or "local"
        self.provider = provider or "local"
        self.timeout_s = float(timeout_s)
        self.effort = effort or "default"
        self.temperature = temperature
        self.max_tokens = int(max_tokens)
        self.send_template_kwargs = (not no_template_kwargs) and (not is_cloud_or_strict_openai(self.provider))
        mc = max(32, int(max_connections or 64))
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            timeout=self.timeout_s,
            limits=httpx.Limits(max_connections=mc, max_keepalive_connections=max(20, mc)),
            trust_env=False,
        )

    def effective_max_tokens(self, floor: int) -> int:
        base = max(self.max_tokens, int(floor))
        if (self.effort or "").lower() not in ("", "default", "off", "none"):
            base += 2048
        return base

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        eff_tok = self.max_tokens if max_tokens is None else int(max_tokens)
        eff_temp = self.temperature if temperature is None else temperature
        is_oai_reasoning = (
            self.provider == "openai"
            and bool(_OPENAI_REASONING_RE.match(self.model))
            and (self.effort or "").lower() not in ("off", "none")
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if is_oai_reasoning:
            payload["max_completion_tokens"] = eff_tok
        else:
            payload["max_tokens"] = eff_tok
            if eff_temp is not None:
                payload["temperature"] = eff_temp
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if self.send_template_kwargs and self.effort and self.effort != "default":
            is_on = self.effort.lower() not in ("off", "none")
            payload["chat_template_kwargs"] = {"enable_thinking": is_on, "thinking": is_on}
            payload["reasoning_effort"] = "none" if not is_on else self.effort
        elif self.effort and self.effort.lower() not in ("", "default", "off", "none"):
            payload["reasoning_effort"] = self.effort

        t0 = time.perf_counter()
        resp = None
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = self._client.post(f"{self.base_url}/chat/completions", json=payload, timeout=timeout_s or self.timeout_s)
                last_exc = None
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt == 3:
                    raise RuntimeError(f"Transport error after retries: {redact_secrets(str(exc))}") from exc
                time.sleep(min(60.0, (2 ** attempt) + random.uniform(0.1, 0.9)))
                continue
            if resp.status_code not in (429, 500, 502, 503, 504, 529) or attempt == 3:
                break
            ra = resp.headers.get("Retry-After", "").strip()
            try:
                wait_s = min(60.0, max(0.5, float(ra))) if ra else min(60.0, (2 ** attempt) + random.uniform(0.1, 0.9))
            except ValueError:
                wait_s = min(60.0, (2 ** attempt) + random.uniform(0.1, 0.9))
            time.sleep(wait_s)
        dt = time.perf_counter() - t0
        if last_exc is not None or resp is None:
            raise RuntimeError(f"Request failed: {last_exc}")
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {redact_secrets(resp.text[:300])}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError("Missing choices in chat response")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if content is None:
            content = ""
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return {
            "content": str(content),
            "tool_calls": list(msg.get("tool_calls") or []),
            "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning"),
            "finish_reason": choices[0].get("finish_reason"),
            "prompt_tokens": int(usage["prompt_tokens"]) if isinstance(usage.get("prompt_tokens"), int) else 0,
            "completion_tokens": int(usage["completion_tokens"]) if isinstance(usage.get("completion_tokens"), int) else 0,
            "seconds": round(dt, 3),
            "leaks": detect_dsml_leak(str(content)),
        }

    def run_tool_loop(
        self,
        system: str,
        user: str,
        tools: list[dict[str, Any]],
        dispatch_fn: Callable[[str, dict[str, Any]], str],
        *,
        max_turns: int = 12,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        total_out = 0
        total_in = 0
        total_s = 0.0
        leaks = 0
        calls_log: list[dict[str, Any]] = []
        final_text = ""

        for turn in range(max_turns):
            reply = self.chat(messages, tools=tools, max_tokens=max_tokens)
            total_out += reply["completion_tokens"]
            total_in += reply["prompt_tokens"]
            total_s += reply["seconds"]
            leaks += reply["leaks"]
            tcs = reply["tool_calls"]
            if not tcs:
                final_text = reply["content"]
                return {
                    "final_text": final_text,
                    "turns": turn + 1,
                    "calls": calls_log,
                    "completion_tokens": total_out,
                    "prompt_tokens": total_in,
                    "seconds": round(total_s, 3),
                    "leaks": leaks,
                    "turn_limit": False,
                }
            # Normalize every tool_call ID before appending assistant_msg so tool replies always match.
            norm_tcs: list[dict[str, Any]] = []
            for idx_tc, tc in enumerate(tcs, start=1):
                tc_copy = dict(tc)
                if not tc_copy.get("id"):
                    tc_copy["id"] = f"call_{len(calls_log) + idx_tc}"
                norm_tcs.append(tc_copy)

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": reply["content"] or None, "tool_calls": norm_tcs}
            if self.send_template_kwargs and reply.get("reasoning_content"):
                assistant_msg["reasoning_content"] = reply["reasoning_content"]
            messages.append(assistant_msg)

            for tc in norm_tcs:
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    parsed: dict[str, Any] | None = raw_args
                elif isinstance(raw_args, str):
                    try:
                        cand = json.loads(raw_args)
                        parsed = cand if isinstance(cand, dict) else None
                    except ValueError:
                        parsed = None
                else:
                    parsed = None
                if parsed is None:
                    result_str = json.dumps({"error": "Invalid JSON object in tool arguments"})
                else:
                    result_str = dispatch_fn(fname, parsed)
                calls_log.append({"name": fname, "args": parsed or {}, "result_preview": result_str[:240]})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc["id"]),
                        "content": str(result_str),
                    }
                )
        return {
            "final_text": final_text,
            "turns": max_turns,
            "calls": calls_log,
            "completion_tokens": total_out,
            "prompt_tokens": total_in,
            "seconds": round(total_s, 3),
            "leaks": leaks,
            "turn_limit": True,
        }


def judge_answer(
    question: str,
    target: str,
    predicted: str,
    judge_client: OpenAICompatClient,
    *,
    system_prompt: str = "",
) -> bool:
    """Use a fixed separate matcher LLM to decide equivalence (pass/fail)."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": (
            "Decide whether the candidate answer is mathematically or factually equivalent to the reference answer. "
            "Reply ONLY with YES or NO.\n\n"
            f"Question: {question}\n"
            f"Reference Answer: {target}\n"
            f"Candidate Answer: {predicted}\n"
        ),
    })
    res = judge_client.chat(messages, temperature=0.0, max_tokens=32)
    ans = res["content"].strip().upper()
    return ans.startswith("YES")


def summarize_rows(
    stage_id: str,
    rows: list[dict[str, Any]],
    wall_s: float,
    *,
    meta: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r.get("status") == "pass")
    errors = sum(1 for r in rows if r.get("status") == "error")
    scored_n = n - errors
    leaks = sum(int(r.get("leaks") or 0) for r in rows)
    out_tok = sum(int(r.get("completion_tokens") or 0) for r in rows)
    is_valid = n > 0 and errors == 0
    score_pct = round(100.0 * passed / n, 2) if is_valid else None
    tps = round(out_tok / wall_s, 2) if (out_tok > 0 and wall_s > 0) else None
    return {
        "schema": "openllms-gambit/1.0",
        "suite": stage_id,
        "name": meta["name"],
        "family": meta["family"],
        "provenance": meta["provenance"],
        "modality": meta["modality"],
        "aa_counterpart": meta.get("aa_counterpart", ""),
        "diagnostic_trait": bool(meta.get("diagnostic_trait", False)),
        "disclaimer": (
            "Clean-room zero-Docker visual coding suite with deterministic JS syntax verification."
            if meta["provenance"] == "open_reconstructed"
            else (
                "Upstream public tasks graded in an isolated local Python subprocess (zero Docker)."
                if meta["provenance"] == "local_sandbox_public"
                else "Upstream public dataset graded deterministically (zero Docker)."
            )
        ),
        "summary": {
            "n": n,
            "scored_n": scored_n,
            "passed": passed,
            "errors": errors,
            "leaks": leaks,
            "score_pct": score_pct,
            "wall_s": round(wall_s, 2),
            "completion_tokens": out_tok,
            "tps": tps,
            "state": "scored" if is_valid else "invalid",
        },
        "extra": extra or {},
        "rows": rows,
    }
