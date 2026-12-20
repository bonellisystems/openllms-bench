#!/usr/bin/env python3
"""Shared zero-Docker runtime, sandbox, extraction, and grading helpers for Full Gambit suites."""
from __future__ import annotations

import json
import math
import os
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
    """Extract the last balanced \\boxed{...} expression, falling back to last non-empty line."""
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
    m = re.search(r"(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return lines[-1].strip().rstrip(".") if lines else ""


def _normalize_math(expr: str) -> str:
    s = str(expr or "").strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace(" ", "")
    s = s.replace("\u2212", "-").replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.rstrip(".,;")
    return s


def _try_parse_number(s: str) -> float | None:
    ns = _normalize_math(s).replace(",", "").strip("()")
    if not ns:
        return None
    if re.fullmatch(r"-?\d+(?:\.\d+)?%", ns):
        return float(ns[:-1]) / 100.0
    m_frac = re.fullmatch(r"\(?(-?\d+)\)?/\(?(-?\d+)\)?", ns)
    if m_frac and int(m_frac.group(2)) != 0:
        return float(Fraction(int(m_frac.group(1)), int(m_frac.group(2))))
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
    # Exact single letter
    if re.fullmatch(rf"\(?([{allowed}])\)?\.?", raw, re.IGNORECASE):
        return re.sub(r"[^A-Za-z]", "", raw).upper()
    # Explicit Answer: X pattern
    matches = re.findall(
        rf"(?:final\s+answer|answer|choice)\s*(?:is)?\s*[:=\-]\s*\**\(?([{allowed}])\)?\**(?![A-Za-z0-9])",
        raw,
        re.IGNORECASE,
    )
    if matches:
        return matches[-1].upper()
    boxed = extract_boxed(raw)
    if re.fullmatch(rf"[{allowed}]", boxed, re.IGNORECASE):
        return boxed.upper()
    # Fallback last standalone letter on last line
    last_line = next((ln.strip() for ln in reversed(raw.splitlines()) if ln.strip()), "")
    m_end = re.fullmatch(rf"\**\(?([{allowed}])\)?[\.\)]?\**", last_line, re.IGNORECASE)
    if m_end:
        return m_end.group(1).upper()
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
    # Scan for outermost JSON object or array
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = raw.find(open_ch)
        end = raw.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except ValueError:
                continue
    return None


def extract_html_document(text: str) -> str:
    """Extract a standalone HTML document from fenced markdown or raw model output."""
    raw = str(text or "")
    cand = extract_code_block(raw, lang="html")
    if "<html" in cand.casefold():
        return cand.strip()
    low = raw.casefold()
    start = low.find("<!doctype html")
    if start == -1:
        start = low.find("<html")
    end = low.rfind("</html>")
    if start != -1 and end > start:
        return raw[start : end + len("</html>")].strip()
    return raw.strip()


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
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.communicate()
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


class SafeWorkspace:
    """Path-jailed temporary directory exposing safe file & Python tools to agent benchmarks."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, rel_path: str) -> Path:
        raw = str(rel_path or "").strip()
        if not raw:
            raise ValueError("Empty path")
        p = Path(raw)
        if p.is_absolute():
            raise ValueError(f"Absolute paths are forbidden: {raw!r}")
        full = (self.root / p).resolve()
        if not full.is_relative_to(self.root):
            raise ValueError(f"Path traversal blocked: {raw!r}")
        return full

    def write_file(self, rel_path: str, content: str) -> str:
        target = self.resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {rel_path} ({len(content)} chars)"

    def read_file(self, rel_path: str, max_chars: int = 32768) -> str:
        target = self.resolve(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        return target.read_text(encoding="utf-8", errors="replace")[:max_chars]

    def list_files(self, subdir: str = ".") -> list[str]:
        base = self.root if subdir in ("", ".") else self.resolve(subdir)
        if not base.exists():
            return []
        return sorted(
            str(p.relative_to(self.root)).replace("\\", "/")
            for p in base.rglob("*")
            if p.is_file()
        )

    def run_python(self, code: str, *, stdin: str = "", timeout_s: float = 8.0) -> dict[str, Any]:
        # Python -I excludes cwd from sys.path; explicitly expose only this jailed workspace directory.
        wrapped = "import sys as _sys\n_sys.path.insert(0, " + repr(str(self.root)) + ")\n" + code
        return run_isolated_python(wrapped, stdin=stdin, cwd=self.root, timeout_s=timeout_s)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List all relative file paths inside the task workspace.",
                    "parameters": {"type": "object", "properties": {"subdir": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a UTF-8 text file inside the task workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write a UTF-8 text file inside the task workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": "Execute a Python script inside the isolated workspace directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}, "stdin": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            },
        ]

    def dispatch_tool(self, name: str, args: dict[str, Any]) -> str:
        try:
            if name == "list_files":
                return json.dumps(self.list_files(str(args.get("subdir") or ".")))
            if name == "read_file":
                return self.read_file(str(args.get("path") or ""))
            if name == "write_file":
                return self.write_file(str(args.get("path") or ""), str(args.get("content") or ""))
            if name == "run_python":
                res = self.run_python(str(args.get("code") or ""), stdin=str(args.get("stdin") or ""))
                return json.dumps(res)
            return json.dumps({"error": f"Unknown tool: {name}"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})


def download_cached(url: str, cache_dir: Path, *, filename: str = "", bearer_token: str = "", timeout_s: int = 120) -> Path:
    """Download a public or token-gated URL into cache_dir safely."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = filename or re.sub(r"[^A-Za-z0-9._-]+", "_", url.split("?")[0].rsplit("/", 1)[-1]) or "asset"
    dest = cache_dir / name
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    headers = {"User-Agent": "openllms-bench/1.0"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_suffix(dest.suffix + ".part")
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


class OpenAICompatClient:
    """Simple HTTP /v1 chat-completions client usable across local, cloud API, and CLI bridge endpoints."""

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
        if not base.endswith("/v1") and not base.endswith("/v1beta/openai"):
            base += "/v1"
        self.base_url = base
        self.model = model
        self.api_key = api_key or "local"
        self.provider = provider or "local"
        self.timeout_s = float(timeout_s)
        self.effort = effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.send_template_kwargs = (not no_template_kwargs) and (not is_cloud_or_strict_openai(self.provider))
        mc = max(32, int(max_connections or 64))
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            timeout=self.timeout_s,
            limits=httpx.Limits(max_connections=mc, max_keepalive_connections=max(20, mc)),
            trust_env=False,
        )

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
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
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
        for attempt in range(4):
            resp = self._client.post(f"{self.base_url}/chat/completions", json=payload, timeout=timeout_s or self.timeout_s)
            if resp.status_code not in (429, 503) or attempt == 3:
                break
            ra = resp.headers.get("Retry-After", "").strip()
            try:
                wait_s = min(10.0, max(0.5, float(ra))) if ra else 1.5 * (attempt + 1)
            except ValueError:
                wait_s = 1.5 * (attempt + 1)
            time.sleep(wait_s)
        dt = time.perf_counter() - t0
        assert resp is not None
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
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": reply["content"] or None, "tool_calls": tcs}
            if reply.get("reasoning_content"):
                assistant_msg["reasoning_content"] = reply["reasoning_content"]
            messages.append(assistant_msg)
            for tc in tcs:
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except ValueError:
                    parsed = {}
                result_str = dispatch_fn(fname, parsed if isinstance(parsed, dict) else {})
                calls_log.append({"name": fname, "args": parsed, "result_preview": result_str[:240]})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{len(calls_log)}"),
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
) -> bool:
    """Use a fixed separate matcher LLM to decide equivalence (pass/fail)."""
    prompt = (
        "Decide whether the candidate answer is mathematically or factually equivalent to the reference answer. "
        "Reply ONLY with YES or NO.\n\n"
        f"Question: {question}\n"
        f"Reference Answer: {target}\n"
        f"Candidate Answer: {predicted}\n"
    )
    res = judge_client.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=16)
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
    leaks = sum(int(r.get("leaks") or 0) for r in rows)
    out_tok = sum(int(r.get("completion_tokens") or 0) for r in rows)
    score_pct = round(100.0 * passed / n, 2) if (n > 0 and errors < n) else None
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
            "Clean-room zero-Docker open reconstruction modeled on published methodology; NOT an official private benchmark score."
            if meta["provenance"] == "open_reconstructed"
            else (
                "Upstream public tasks graded in an isolated local Python/SQLite sandbox (zero Docker)."
                if meta["provenance"] == "local_sandbox_public"
                else "Upstream public dataset graded deterministically (zero Docker)."
            )
        ),
        "summary": {
            "n": n,
            "passed": passed,
            "errors": errors,
            "leaks": leaks,
            "score_pct": score_pct,
            "wall_s": round(wall_s, 2),
            "completion_tokens": out_tok,
            "tps": tps,
            "state": "invalid" if (n == 0 or errors == n) else "scored",
        },
        "extra": extra or {},
        "rows": rows,
    }
